//! Reading a table's rows for a `SELECT`.

use super::StatementContext;
use super::eval::{self, Inputs};
use super::group;
use super::order::Sorter;
use super::output::{self, Batches, MAX_RESULT_BYTES, ResultStream};
use super::parts::{Output, Parts, Query};
use super::profile::{self, Profile};
use super::ranges;
use super::tables::Tables;
use super::window::{Gathered, Lag, MAX_OFFSET, Source, Window};
use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::jit::layout::{Field, Layout};
use crate::jit::{self, CompiledQuery, Kept, Slot};
use crate::row::{DataType, Value, ValueRef};
use crate::storage::{ColumnRange, Key, Ranges, Scan};
use api::engine::v1::{self as proto, ErrorCode};
use language::functions::Functions;
use language::typed;
use proto::StatementResult;
use std::time::Instant;
use tokio::sync::mpsc;

/// Rows a part merges, and the compiled loop runs over, at a time.
pub(super) const SCAN_BATCH_ROWS: usize = 10_000;

/// Runs `select` and returns its result set, whole.
///
/// # Errors
/// `ResultTooLarge` as soon as the result passes `MAX_RESULT_BYTES`, so the scan stops there.
pub(super) async fn select(
    context: &StatementContext,
    select: &typed::Select,
) -> Result<proto::RowSet, ExecuteError> {
    let mut scan = RowScan::start(context, select).await?;
    let mut batches = Batches::unbounded(&scan.columns);
    while scan.next_batch(&mut batches).await? {
        if batches.size() > MAX_RESULT_BYTES {
            return Err(ExecuteError::result_too_large());
        }
    }
    scan.finish(&mut batches)?;
    let batch = batches.into_single().into_proto();
    Ok(proto::RowSet { schema: Some(output::schema(&scan.columns)), batch: Some(batch) })
}

/// Runs `select` and streams each batch to `tx` as it's ready, so only one is held at a time.
/// Group and sorted rows go at the end. Returns the stream, for its statistics to end it.
pub(super) async fn stream_select<'a>(
    context: &StatementContext,
    select: &typed::Select,
    tx: &'a mpsc::Sender<Result<StatementResult, ExecuteError>>,
) -> Result<ResultStream<'a>, ExecuteError> {
    let mut scan = RowScan::start(context, select).await?;
    let mut stream = ResultStream::new(tx, &scan.columns);
    let mut batches = Batches::streamed(&scan.columns);
    loop {
        let more = scan.next_batch(&mut batches).await?;
        if !more {
            scan.finish(&mut batches)?;
        }
        for batch in batches.take() {
            // The client has gone, so there's no one left to scan for.
            if !stream.push(batch).await {
                return Ok(stream);
            }
        }
        if !more {
            return Ok(stream);
        }
    }
}

/// The assembly `select` compiles to, without running it.
pub(super) fn explain(
    context: &StatementContext,
    select: &typed::Select,
) -> Result<String, ExecuteError> {
    let tables = Tables::of(select, context);
    let plan = Plan::new(&tables, select, &context.functions)?;
    // As in `RowScan::start`, off the async worker.
    let assembly = tokio::task::block_in_place(|| {
        let query = jit::assembly(&plan.query(&context.functions, tables.layout()))?;
        Ok(match plan.gather_query(&context.functions, tables.layout()) {
            Some(gather) => jit::assembly(&gather)? + "\n" + &query,
            None => query,
        })
    });
    assembly.map_err(|cause: String| ExecuteError::internal("compile", cause))
}

/// Runs `select` as `stream_select` does, output included, but returns where its time went instead
/// of its rows.
pub(super) async fn explain_analyze(
    context: &StatementContext,
    select: &typed::Select,
) -> Result<String, ExecuteError> {
    let total = Instant::now();
    let mut scan = RowScan::start(context, select).await?;
    // Each batch's rows are dropped once written, as a client would take them.
    let mut batches = Batches::streamed(&scan.columns);
    while scan.next_batch(&mut batches).await? {
        batches.take();
    }
    scan.finish(&mut batches)?;
    Ok(profile::report(&scan.profile, &scan.scan.reads(), total.elapsed()))
}

/// The keys of the rows `select`, a `SELECT` of a table's key columns in the key's order, returns,
/// as a `DELETE` takes them.
pub(super) async fn keys(
    context: &StatementContext,
    select: &typed::Select,
) -> Result<Vec<Key>, ExecuteError> {
    let mut scan = RowScan::start(context, select).await?;
    let mut batches = Batches::streamed(&scan.columns);
    let mut keys = Vec::new();
    while scan.next_batch(&mut batches).await? {
        for batch in batches.take() {
            keys.extend((0..batch.len()).map(|row| -> Key {
                batch.row(row).map(|key| key.expect("a key isn't NULL").into()).collect()
            }));
        }
    }
    Ok(keys)
}

/// Runs a `SELECT`'s compiled query over a scan of its tables.
struct RowScan {
    scan: Scan,
    parts: Parts,
    /// For aggregates, the row to compute from them.
    summary: Option<Summary>,
    /// As `Plan`'s.
    bodies: Bodies,
    sink: Sink,
    /// As `Plan`'s.
    columns: Vec<output::ResultColumn>,
    profile: Profile,
}

impl RowScan {
    async fn start(
        context: &StatementContext,
        select: &typed::Select,
    ) -> Result<Self, ExecuteError> {
        let mut profile = Profile::default();
        let tables = Tables::of(select, context);
        let plan = Plan::new(&tables, select, &context.functions)?;
        let query = plan.query(&context.functions, tables.layout());
        let gather = plan.gather_query(&context.functions, tables.layout());

        // Started first, so its first sstables are read while the query compiles.
        let starting = Instant::now();
        let scan = tables
            .scan(&gather.as_ref().unwrap_or(&query).reads(), &plan.ranges)
            .await
            .map_err(|e| ExecuteError::internal("select", e))?;
        profile.start = starting.elapsed();

        let compiling = Instant::now();
        // Compiling takes milliseconds of CPU, which would hold up the other requests on this async
        // worker.
        let (query, gather) = tokio::task::block_in_place(|| {
            std::thread::scope(|threads| {
                let gather = gather.as_ref().map(|gather| threads.spawn(|| jit::compile(gather)));
                let query = jit::compile(&query);
                let gather = gather.map(|gather| gather.join().expect("compiling doesn't panic"));
                Ok((query?, gather.transpose()?))
            })
        })
        .map_err(|cause: String| ExecuteError::internal("compile", cause))?;
        profile.compile = compiling.elapsed();

        let query = match query {
            CompiledQuery::Rows(query) => Query::Rows {
                query,
                columns: plan.columns.clone(),
                descending: plan.descending.clone(),
                limit: plan.limit,
            },
            CompiledQuery::Aggregates(query) => Query::Aggregates(query),
        };
        let window = plan.gather.zip(gather).map(|(gather, query)| gather.window(query));
        let sorter = (!plan.descending.is_empty())
            .then(|| Sorter::new(plan.descending, plan.limit, &plan.columns));
        Ok(RowScan {
            scan,
            parts: Parts::new(query, window),
            summary: plan.summary,
            bodies: plan.bodies,
            sink: Sink { sorter, remaining: plan.limit },
            columns: plan.columns,
            profile,
        })
    }

    /// Adds the next rows to `batches`, if it has any before the scan is done. Returns `false` once
    /// it is, or the result has all the rows a `LIMIT` lets it, so the rest of the table is never
    /// read.
    async fn next_batch(&mut self, batches: &mut Batches) -> Result<bool, ExecuteError> {
        let Some(batch) = self.parts.next(&mut self.scan, &mut self.profile).await? else {
            return Ok(false);
        };
        let batch = batch.first(self.sink.remaining);
        self.sink.remaining -= batch.len();
        batches.append(batch);
        Ok(self.sink.remaining > 0)
    }

    /// After the scan: adds the aggregate, group or sorted rows.
    fn finish(&mut self, batches: &mut Batches) -> Result<(), ExecuteError> {
        let finishing = Instant::now();
        match self.parts.finish() {
            Output::Rows { .. } => {}
            Output::Sorted { sorter, .. } => push_sorted(sorter, batches),
            Output::Aggregates(aggregates) => {
                let summary = self.summary.as_ref().expect("aggregates have a summary");
                for finished in aggregates.finish() {
                    if !self.sink.takes_more() {
                        break;
                    }
                    push_group(summary, &self.bodies, &mut self.sink, batches, &finished)?;
                }
                if let Some(sorter) = self.sink.sorter.take() {
                    push_sorted(sorter, batches);
                }
            }
        }
        self.profile.combine += finishing.elapsed();
        Ok(())
    }
}

/// Adds the rows of `sorter` to `batches`, sorted, up to the limit.
fn push_sorted(sorter: Sorter, batches: &mut Batches) {
    let rows = sorter.into_sorted();
    for row in 0..rows.len() {
        batches.push_row_of(&rows, row);
    }
}

/// Pushes the row of a group, from its keys and aggregates as the loop `finished` them.
fn push_group(
    summary: &Summary,
    bodies: &Bodies,
    sink: &mut Sink,
    batches: &mut Batches,
    finished: &[Option<Value>],
) -> Result<(), ExecuteError> {
    let mut row = summary.row(finished, bodies)?;
    let keys = row.split_off(summary.visible);
    sink.push(batches, row.iter().map(|value| value.as_ref().map(Value::as_ref)), keys);
    Ok(())
}

/// A `SELECT` resolved against its tables, ready to compile.
struct Plan {
    /// The types of its tables' columns, then of its lagged values.
    types: Vec<DataType>,
    /// The fields of a row of theirs.
    fields: Vec<Field>,
    /// Which of them is each column's flag.
    null_flags: Vec<Option<usize>>,
    filter: Option<jit::Expr>,
    /// For a `lag`, what's read of the tables instead: then the query reads that, and has no
    /// `filter` of its own.
    gather: Option<Gather>,
    /// What the `WHERE` can let through, which is all the scan reads.
    ranges: Ranges,
    output: jit::Output,
    /// For aggregates, the row to compute from them.
    summary: Option<Summary>,
    /// The bodies of the functions its values call that have one.
    bodies: Bodies,
    /// Whether each `ORDER BY` value sorts largest first; empty without one, or if the scan's
    /// order is already the one it asks for.
    descending: Vec<bool>,
    /// The result's columns, named as written, or as `AS` says.
    columns: Vec<output::ResultColumn>,
    /// The most rows the result may have.
    limit: usize,
}

impl Plan {
    /// The plan of `select` over `tables`, calling `functions`.
    fn new(
        tables: &Tables,
        select: &typed::Select,
        functions: &Functions,
    ) -> Result<Self, ExecuteError> {
        // The result's values, then what it's sorted by, each with what its name is in an error.
        let written = select.items.iter().map(|item| (&item.value, item.name.as_str()));
        let written = written.chain(select.order_by.iter().map(|order| (&order.value, "ORDER BY")));
        let grouped = select.group_by.is_some();
        let lags = select.lags.len();
        let null_flags = with_lags(&tables.null_flags(), lags, tables.fields().len());
        let nullable = null_flags.iter().map(Option::is_some);
        let mut slots = group::Slots::new(functions, nullable.collect());
        let mut planned = Vec::with_capacity(select.items.len() + select.order_by.len());
        for (value, name) in written {
            let (value, conditions) =
                if grouped { slots.place(value) } else { (group::row(value), Vec::new()) };
            planned.push((value, conditions, name));
        }
        let keys: Vec<jit::Expr> = select.group_by.iter().flatten().map(group::row).collect();
        let filter = select.filter.as_ref().map(group::row);
        let count = |count: &typed::WrittenExpr| (group::row(&count.expr), count.written.clone());
        let limit = select.limit.as_ref().map(count);
        let lagged: Vec<jit::Expr> =
            select.lags.iter().map(|lag| group::row(&lag.argument)).collect();
        let offsets: Vec<_> =
            select.lags.iter().map(|lag| lag.offset.as_ref().map(count)).collect();

        let slots = slots.all;
        let kept = slots.iter().filter_map(|slot| slot.kept.as_ref());
        let read =
            planned.iter().flat_map(|(value, conditions, _)| [value].into_iter().chain(conditions));
        let read = read
            .chain(&keys)
            .chain(&filter)
            .chain(
                slots.iter().flat_map(|slot| slot.aggregate.arguments.iter().chain(&slot.present)),
            )
            .chain(kept.flat_map(|kept| {
                [&kept.start, &kept.step].into_iter().chain(&kept.merge).chain(&kept.empty)
            }))
            .chain(&lagged)
            .chain(limit.iter().chain(offsets.iter().flatten()).map(|(count, _)| count));
        let bodies = eval::bodies(functions, read)?;

        let mut values = Vec::with_capacity(planned.len());
        let mut conditions = Vec::with_capacity(planned.len());
        for (value, of, name) in &planned {
            values.push(eval::fold(value, name, &bodies)?);
            conditions.push(fold_all(of, name, &bodies)?);
        }
        let columns: Vec<_> =
            select.items.iter().map(|item| output::column(&item.name, item.column_type)).collect();

        let filter =
            filter.as_ref().map(|filter| eval::fold(filter, "WHERE", &bodies)).transpose()?;
        let types = tables.types();
        let ranges = ranges::extract(filter.as_ref(), tables.key(), &types);
        let mut descending: Vec<bool> =
            select.order_by.iter().map(|order| order.descending).collect();
        if !grouped && in_key_order(&values[columns.len()..], &descending, tables.key(), &ranges) {
            values.truncate(columns.len());
            descending.clear();
        }

        let (output, summary) = if grouped {
            let slots = slots.iter().map(|slot| compiled_slot(slot, &bodies));
            let slots = slots.collect::<Result<_, _>>()?;
            let output = if keys.is_empty() {
                jit::Output::OneGroup(slots)
            } else {
                let folded = keys.iter().map(|key| eval::fold(key, "GROUP BY", &bodies));
                jit::Output::Groups { keys: folded.collect::<Result<_, _>>()?, slots }
            };
            let keys = keys.len();
            (output, Some(Summary { values, conditions, visible: columns.len(), keys }))
        } else {
            (jit::Output::Rows(values), None)
        };
        let limit = match &limit {
            Some((rows, written)) => row_count(rows, written, "a LIMIT", &bodies)?,
            None => usize::MAX,
        };
        // Clients ask for no rows to learn a table's columns, which shouldn't read any sstable.
        let ranges = if limit == 0 { Ranges::empty(types.len()) } else { ranges };
        let mut plan = Plan {
            fields: tables.fields(),
            null_flags,
            types,
            filter,
            gather: None,
            ranges,
            output,
            summary,
            bodies,
            descending,
            columns,
            limit,
        };
        if !lagged.is_empty() {
            plan.lag(tables, select, functions, &lagged, &offsets)?;
        }
        Ok(plan)
    }

    /// Makes the query read `tables` through a `Gather`, with `lagged`, each of `select.lags`'
    /// values, from as many rows before as `offsets` say, or 1.
    fn lag(
        &mut self,
        tables: &Tables,
        select: &typed::Select,
        functions: &Functions,
        lagged: &[jit::Expr],
        offsets: &[Option<(jit::Expr, String)>],
    ) -> Result<(), ExecuteError> {
        let lagged = fold_all(lagged, "lag", &self.bodies)?;
        let rows_back = |offset: &Option<(jit::Expr, String)>| match offset {
            Some((rows, written)) => row_count(rows, written, "a lag's rows", &self.bodies),
            None => Ok(1),
        };
        let offsets = offsets.iter().map(rows_back).collect::<Result<Vec<usize>, _>>()?;
        if let Some(offset) = offsets.iter().find(|&&offset| offset > MAX_OFFSET) {
            let message = format!("a lag can't go back {offset} rows, only up to {MAX_OFFSET}");
            return Err(ExecuteError::new(ErrorCode::Invalid, message));
        }
        let of_tables = self.fields.clone();
        let columns = self.types.len();
        let mut types = self.types.clone();
        types.extend(lagged.iter().map(|value| jit::column_type(value, &self.types)));
        // In the order `with_lags` says: columns, lags, the columns' flags, then the lags'.
        let (values, flags) = of_tables.split_at(columns);
        let mut fields = values.to_vec();
        fields.extend(lagged.iter().map(|value| field_of(value, &of_tables, &self.types)));
        fields.extend(flags);
        fields.extend(lagged.iter().map(|_| Field::of(DataType::Bool)));

        let mut gather = Gather {
            types: std::mem::replace(&mut self.types, types),
            fields: std::mem::replace(&mut self.fields, fields),
            null_flags: tables.null_flags(),
            filter: self.filter.take(),
            output: jit::Output::Rows(Vec::new()),
            gathered: Vec::new(),
            sources: Vec::new(),
            lags: Vec::new(),
        };
        let read = self.query(functions, None).reads();
        let mut sources = vec![Source::Unread; self.fields.len()];
        for c in (0..columns).filter(|&c| read[c]) {
            let i = gather.add(&column(c), functions);
            sources[c] = Source::Value(i);
            if let Some(flag) = self.null_flags[c] {
                sources[flag] = Source::Null(i);
            }
        }
        for (k, (value, &offset)) in lagged.iter().zip(&offsets).enumerate() {
            let partition = &tables.key()[..select.lags[k].partition];
            let partition = partition.iter().map(|&c| gather.add(&column(c), functions)).collect();
            let value = gather.add(value, functions);
            gather.lag(Lag { value, offset, partition });
            sources[columns + k] = Source::Lag(k);
            sources[columns + lagged.len() + flags.len() + k] = Source::LagNull(k);
        }
        gather.sources = sources;
        self.gather = Some(gather);
        Ok(())
    }

    /// The query, calling `functions`, over rows laid out as `input`, or over runs of columns if it's
    /// `None`.
    fn query<'a>(&'a self, functions: &'a Functions, input: Option<&'a Layout>) -> jit::Query<'a> {
        jit::Query {
            types: &self.types,
            fields: &self.fields,
            null_flags: &self.null_flags,
            // Gathered rows are columns.
            input: if self.gather.is_some() { None } else { input },
            filter: self.filter.as_ref(),
            output: &self.output,
            bodies: &self.bodies,
            functions,
        }
    }

    /// The query that gathers what this reads, if one does, over rows laid out as `query`'s.
    fn gather_query<'a>(
        &'a self,
        functions: &'a Functions,
        input: Option<&'a Layout>,
    ) -> Option<jit::Query<'a>> {
        let gather = self.gather.as_ref()?;
        Some(jit::Query {
            types: &gather.types,
            fields: &gather.fields,
            null_flags: &gather.null_flags,
            input,
            filter: gather.filter.as_ref(),
            output: &gather.output,
            bodies: &self.bodies,
            functions,
        })
    }
}

/// What a query with a `lag` reads of its tables (see `window`), by a query of its own.
struct Gather {
    /// As `Plan`'s, of the tables alone.
    types: Vec<DataType>,
    fields: Vec<Field>,
    null_flags: Vec<Option<usize>>,
    filter: Option<jit::Expr>,
    /// The values to gather of each row, as `Output::Rows`.
    output: jit::Output,
    /// As `Window`'s.
    gathered: Vec<Gathered>,
    sources: Vec<Source>,
    lags: Vec<Lag>,
}

impl Gather {
    /// The place of `value` among those gathered, adding it if it's new.
    fn add(&mut self, value: &jit::Expr, functions: &Functions) -> usize {
        let jit::Output::Rows(values) = &mut self.output else {
            unreachable!("it outputs rows");
        };
        if let Some(i) = values.iter().position(|other| other == value) {
            return i;
        }
        let nullable = value.can_be_null(functions, &|input| match input {
            jit::Input::Column(c) => self.null_flags[*c].is_some(),
            _ => false,
        });
        let field = field_of(value, &self.fields, &self.types);
        values.push(value.clone());
        self.gathered.push(Gathered { field, nullable, shared: false });
        self.gathered.len() - 1
    }

    /// Adds `lag`, which reads some of the values gathered.
    fn lag(&mut self, lag: Lag) {
        for &i in lag.partition.iter().chain([&lag.value]) {
            self.gathered[i].shared = true;
        }
        self.lags.push(lag);
    }

    /// What the parts need to gather with `query`, its own, compiled.
    fn window(self, query: CompiledQuery) -> Window {
        let CompiledQuery::Rows(query) = query else {
            unreachable!("it outputs rows");
        };
        Window {
            query,
            gathered: self.gathered,
            fields: self.sources,
            most: self.lags.iter().map(|lag| lag.offset).max().unwrap_or(0),
            lags: self.lags,
        }
    }
}

/// Column `c` of a row.
fn column(c: usize) -> jit::Expr {
    jit::Expr::Input(jit::Input::Column(c))
}

/// How `value`, of a row of `fields`, holds its value: a column as it does, and a computed one in the
/// default place of its type.
fn field_of(value: &jit::Expr, fields: &[Field], types: &[DataType]) -> Field {
    match value {
        jit::Expr::Input(jit::Input::Column(c)) => fields[*c],
        value => Field::of(jit::column_type(value, types)),
    }
}

/// Which field is each column's flag, where `null_flags` says so of a row of `fields` fields, and
/// `lags` more columns come after its own: then come its flags, and one for each of those.
fn with_lags(null_flags: &[Option<usize>], lags: usize, fields: usize) -> Vec<Option<usize>> {
    let of_columns = null_flags.iter().map(|flag| flag.map(|flag| flag + lags));
    of_columns.chain((0..lags).map(|k| Some(fields + lags + k))).collect()
}

/// The number of rows `rows`, a `U64` constant, written as `written`, comes to. `what` it's of, for
/// an error.
///
/// # Errors
/// If computing it fails, or it's `NULL`.
fn row_count(
    rows: &jit::Expr,
    written: &str,
    what: &str,
    bodies: &Bodies,
) -> Result<usize, ExecuteError> {
    match eval::constant(rows, written, bodies)? {
        Some(Value::U64(rows)) => Ok(usize::try_from(rows).unwrap_or(usize::MAX)),
        Some(_) => unreachable!("it's typed as a U64"),
        None => {
            Err(ExecuteError::new(ErrorCode::Invalid, format!("{written}: {what} can't be NULL")))
        }
    }
}

/// Whether rows in the order of their key columns, `key`, are already sorted by `values`, each
/// `descending` or not. A column that `ranges` fix to one value doesn't affect the order.
fn in_key_order(values: &[jit::Expr], descending: &[bool], key: &[usize], ranges: &Ranges) -> bool {
    let fixed = |c: usize| {
        // A lagged value's comes after the tables' columns.
        let range = ranges.columns.get(c);
        range.is_some_and(|ColumnRange { low, high }| low.is_some() && low == high)
    };
    let mut key = key.iter().filter(|&&c| !fixed(c));
    for (value, descending) in values.iter().zip(descending) {
        let jit::Expr::Input(jit::Input::Column(c)) = value else { return false };
        if fixed(*c) {
            continue;
        }
        match key.next() {
            Some(next) if next == c && !descending => {}
            Some(_) => return false,
            None => return true, // no two rows have the same key, so nothing is left to sort
        }
    }
    true
}

/// Each of `exprs`, folded (see `eval::fold`).
fn fold_all(
    exprs: &[jit::Expr],
    written: &str,
    bodies: &Bodies,
) -> Result<Vec<jit::Expr>, ExecuteError> {
    exprs.iter().map(|expr| eval::fold(expr, written, bodies)).collect()
}

/// `slot` with its constant parts computed: its arguments, what must be present, and a kept one's `START`, `STEP`,
/// `MERGE` and `EMPTY`.
///
/// # Errors
/// If computing one fails, naming the aggregate.
fn compiled_slot(slot: &Slot, bodies: &Bodies) -> Result<Slot, ExecuteError> {
    let name = &slot.aggregate.function;
    let mut aggregate = slot.aggregate.clone();
    for argument in &mut aggregate.arguments {
        *argument = eval::fold(argument, name, bodies)?;
    }
    let present = fold_all(&slot.present, name, bodies)?;
    let Some(kept) = &slot.kept else {
        return Ok(Slot { aggregate, present, kept: None });
    };
    let empty = match &kept.empty {
        Some(empty) => Some(eval::fold(empty, name, bodies)?),
        None => None,
    };
    let merge = kept.merge.as_ref().map(|merge| eval::fold(merge, name, bodies)).transpose()?;
    let kept = Kept {
        start: eval::fold(&kept.start, name, bodies)?,
        step: eval::fold(&kept.step, name, bodies)?,
        merge,
        empty,
    };
    Ok(Slot { aggregate, present, kept: Some(kept) })
}

/// How to compute a result row from a group's keys and aggregates. Computed by `eval`, not
/// compiled: there are few rows, and an aggregate of no rows is `NULL`.
struct Summary {
    /// The result's values, then what it's sorted by.
    values: Vec<jit::Expr>,
    /// For each of `values`, the conditions it's `NULL` unless each holds.
    conditions: Vec<Vec<jit::Expr>>,
    /// How many of `values` the result shows.
    visible: usize,
    /// How many keys a group has, before its slots' values.
    keys: usize,
}

impl Summary {
    /// The row of a group whose keys and aggregates the loop `finished` as `group`.
    ///
    /// # Errors
    /// If computing a value fails.
    fn row(
        &self,
        group: &[Option<Value>],
        bodies: &Bodies,
    ) -> Result<Vec<Option<Value>>, ExecuteError> {
        let (keys, slots) = group.split_at(self.keys);
        let inputs = Inputs { keys, slots, parameters: &[] };
        let mut row = Vec::with_capacity(self.values.len());
        for (value, conditions) in self.values.iter().zip(&self.conditions) {
            let mut holds = true;
            for condition in conditions {
                holds = eval::evaluate(condition, inputs, bodies)? == Some(Value::Bool(true));
                if !holds {
                    break;
                }
            }
            row.push(if holds { eval::evaluate(value, inputs, bodies)? } else { None });
        }
        Ok(row)
    }
}

/// Takes the rows of groups: straight into the batches, up to the `LIMIT`, or into the sorter for an
/// `ORDER BY`.
struct Sink {
    sorter: Option<Sorter>,
    /// How many more rows a `LIMIT` lets the result have. Rows to sort aren't counted: the sorter
    /// keeps to the limit itself.
    remaining: usize,
}

impl Sink {
    /// Whether to keep pushing rows. Always when sorting: a later row may sort first.
    fn takes_more(&self) -> bool {
        self.sorter.is_some() || self.remaining > 0
    }

    /// Adds a row of `values`, sorted by `keys` if there's an `ORDER BY`. Only while it
    /// `takes_more`.
    fn push<'v>(
        &mut self,
        batches: &mut Batches,
        values: impl IntoIterator<Item = Option<ValueRef<'v>>>,
        keys: impl IntoIterator<Item = Option<Value>>,
    ) {
        if let Some(sorter) = &mut self.sorter {
            sorter.push(keys, values);
        } else {
            debug_assert!(self.remaining > 0, "a row past the limit");
            batches.push(values);
            self.remaining -= 1;
        }
    }
}

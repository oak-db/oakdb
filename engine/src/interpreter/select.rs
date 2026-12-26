//! Reading a table's rows for a `SELECT`.

use super::StatementContext;
use super::eval::{self, Inputs};
use super::group;
use super::order::Sorter;
use super::output::{self, Batches, MAX_RESULT_BYTES, ResultStream};
use super::parts::{self, Parts};
use super::profile::{self, Profile};
use super::ranges;
use super::tables::Tables;
use super::window::{Frame, Gathered, Lag, MAX_ROWS, Rolling, Source, Window};
use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::jit::layout::{Field, Layout, RowFields};
use crate::jit::{self, AggregateQuery, Kept, Rolled, RollingQuery, RowQuery, Slot};
use crate::row::{DataType, Value, ValueRef};
use crate::storage::{ColumnRange, Key, Ranges, Scan};
use api::engine::v1::{self as proto, ErrorCode};
use language::functions::Functions;
use language::typed::{self, ValueInput, WindowFunction};
use proto::StatementResult;
use std::sync::Arc;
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
        let queries = plan.queries(&context.functions, tables.layout());
        let assembly = queries.iter().map(jit::Query::assembly).collect::<Result<Vec<_>, _>>()?;
        Ok(assembly.join("\n"))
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
        let (functions, input) = (&context.functions, tables.layout());

        // Started first, so its first sstables are read while the query compiles.
        let starting = Instant::now();
        let scan = tables
            .scan(&plan.queries(functions, input)[0].reads(), &plan.ranges)
            .await
            .map_err(|e| ExecuteError::internal("select", e))?;
        profile.start = starting.elapsed();

        let compiling = Instant::now();
        // Compiling takes milliseconds of CPU, which would hold up the other requests on this async
        // worker.
        let (query, window) = tokio::task::block_in_place(|| {
            std::thread::scope(|threads| {
                let window = plan
                    .gather
                    .as_ref()
                    .map(|gather| threads.spawn(|| gather.compile(&plan.bodies, functions, input)));
                let query = plan.compile(functions, input)?;
                let window = window.map(|window| window.join().expect("compiling doesn't panic"));
                Ok((query, window.transpose()?))
            })
        })
        .map_err(|cause: String| ExecuteError::internal("compile", cause))?;
        profile.compile = compiling.elapsed();

        let sorter = (!plan.descending.is_empty())
            .then(|| Sorter::new(plan.descending, plan.limit, &plan.columns));
        Ok(RowScan {
            scan,
            parts: Parts::new(query, window),
            summary: match plan.output {
                Output::Rows(_) => None,
                Output::Aggregates { summary, .. } => Some(summary),
            },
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
            parts::Output::Rows { .. } => {}
            parts::Output::Sorted { sorter, .. } => push_sorted(sorter, batches),
            parts::Output::Aggregates(aggregates) => {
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
    /// Those of a row of its tables, whose columns the values of its calls with an `OVER` come after.
    fields: RowFields,
    filter: Option<jit::Expr>,
    /// For a call with an `OVER`, what's read of the tables instead: then the query reads that, and has no
    /// `filter` of its own.
    gather: Option<Gather>,
    /// What the `WHERE` can let through, which is all the scan reads.
    ranges: Ranges,
    output: Output,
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

/// What a `Plan`'s query outputs.
enum Output {
    /// These values of each row.
    Rows(Vec<jit::Expr>),
    /// What `slots` come to for each group of rows with the same `keys`, or for all of them without
    /// keys. `summary` is the result's row to compute from them.
    Aggregates { keys: Vec<jit::Expr>, slots: Vec<Slot>, summary: Summary },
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
        let fields = tables.fields();
        // A call with an `OVER` can always be `NULL`.
        let nullable = (0..fields.columns().len())
            .map(|c| fields.is_nullable(c))
            .chain(select.windows.iter().map(|_| true));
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

        let slots = slots.all;
        let read =
            planned.iter().flat_map(|(value, conditions, _)| [value].into_iter().chain(conditions));
        let read = read
            .chain(&keys)
            .chain(&filter)
            .chain(slots.iter().flat_map(slot_values))
            .chain(limit.iter().map(|(count, _)| count));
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
        let types: Vec<DataType> = fields.columns().iter().map(|field| field.data_type).collect();
        let ranges = ranges::extract(filter.as_ref(), tables.key(), &types);
        let mut descending: Vec<bool> =
            select.order_by.iter().map(|order| order.descending).collect();
        if !grouped && in_key_order(&values[columns.len()..], &descending, tables.key(), &ranges) {
            values.truncate(columns.len());
            descending.clear();
        }

        let output = if grouped {
            let slots = slots.iter().map(|slot| compiled_slot(slot, &bodies));
            let slots = slots.collect::<Result<_, _>>()?;
            let keys = fold_all(&keys, "GROUP BY", &bodies)?;
            let summary = Summary { values, conditions, visible: columns.len(), keys: keys.len() };
            Output::Aggregates { keys, slots, summary }
        } else {
            Output::Rows(values)
        };
        let limit = match &limit {
            Some((rows, written)) => row_count(rows, written, "a LIMIT", &bodies)?,
            None => usize::MAX,
        };
        // Clients ask for no rows to learn a table's columns, which shouldn't read any sstable.
        let ranges = if limit == 0 { Ranges::empty(types.len()) } else { ranges };
        let mut plan = Plan {
            fields,
            filter,
            gather: None,
            ranges,
            output,
            bodies,
            descending,
            columns,
            limit,
        };
        if !select.windows.is_empty() {
            plan.window(tables, select, functions)?;
        }
        Ok(plan)
    }

    /// Makes the query read `tables` through a `Gather`, with the values of `select`'s calls with an
    /// `OVER`.
    fn window(
        &mut self,
        tables: &Tables,
        select: &typed::Select,
        functions: &Functions,
    ) -> Result<(), ExecuteError> {
        let columns = self.fields.columns().len();
        let mut gather = Gather {
            read: self.fields.clone(),
            filter: self.filter.take(),
            values: Vec::new(),
            fields: RowFields::default(),
            gathered: Vec::new(),
            sources: Vec::new(),
            lags: Vec::new(),
            rollings: Vec::new(),
        };
        let mut of_calls = Vec::with_capacity(select.windows.len());
        for call in &select.windows {
            let partition = &tables.key()[..call.partition];
            let partition =
                partition.iter().map(|&c| gather.add(&column(c), true, functions)).collect();
            of_calls.push(match &call.function {
                WindowFunction::Lag { argument, offset } => {
                    let offset = self.offset(offset.as_ref(), functions)?;
                    let value = self.of_row(argument, "lag", functions)?;
                    let value = gather.add(&value, true, functions);
                    gather.lags.push(Lag { value, offset, partition });
                    let k = gather.lags.len() - 1;
                    let field = gather.gathered[value].field;
                    (field, Source::Lag(k), Source::LagNull(k))
                }
                WindowFunction::Aggregate { aggregate, frame } => {
                    let frame = match *frame {
                        typed::Frame::Partition => Frame::Partition,
                        typed::Frame::Rows(before) => {
                            let before = usize::try_from(before).unwrap_or(usize::MAX);
                            Frame::Rows(at_most_max(before, "ROWS")?)
                        }
                        typed::Frame::Range { column: c, length } => {
                            Frame::Range { order: gather.add(&column(c), true, functions), length }
                        }
                    };
                    // It reads its arguments as they're gathered.
                    let mut aggregate = aggregate.clone();
                    for argument in &mut aggregate.arguments {
                        let value = self.of_row(argument, &aggregate.function, functions)?;
                        if !value.is_constant() {
                            // A partition's total is all that later parts need.
                            let shared = frame != Frame::Partition;
                            let i = gather.add(&value, shared, functions);
                            *argument = typed::Expr::Input(ValueInput::Column(i));
                        }
                    }
                    let field = Field::of(aggregate.signature.result);
                    let (rolling, value) = gather.roll(frame, partition, aggregate);
                    let (value, null) =
                        (Source::Rolled { rolling, value }, Source::RolledNull { rolling, value });
                    (field, value, null)
                }
            });
        }

        self.fields = with_calls(
            &self.fields,
            &of_calls.iter().map(|&(field, ..)| field).collect::<Vec<_>>(),
        );
        gather.sources = vec![Source::Unread; self.fields.all.len()];
        let read = self.query(functions, None).reads();
        for c in (0..columns).filter(|&c| read[c]) {
            let i = gather.add(&column(c), false, functions);
            gather.sources[c] = Source::Value(i);
            if let Some(flag) = self.fields.null_flags[c] {
                gather.sources[flag] = Source::Null(i);
            }
        }
        for (k, (_, value, null)) in of_calls.into_iter().enumerate() {
            gather.sources[columns + k] = value;
            gather.sources[self.fields.null_flags[columns + k].expect("a call has a flag")] = null;
        }
        gather.compute_rolled(functions, &mut self.bodies)?;
        self.gather = Some(gather);
        Ok(())
    }

    /// `value`, of a row, for `name`, with its constant parts computed. Adds the bodies it calls.
    fn of_row(
        &mut self,
        value: &typed::Expr<ValueInput>,
        name: &str,
        functions: &Functions,
    ) -> Result<jit::Expr, ExecuteError> {
        let value = group::row(value);
        eval::add_bodies(&value, functions, &mut self.bodies)?;
        eval::fold(&value, name, &self.bodies)
    }

    /// How many rows a `lag` goes back, as `offset` says, or 1.
    fn offset(
        &mut self,
        offset: Option<&typed::WrittenExpr>,
        functions: &Functions,
    ) -> Result<usize, ExecuteError> {
        let Some(offset) = offset else { return Ok(1) };
        let rows = self.of_row(&offset.expr, &offset.written, functions)?;
        at_most_max(row_count(&rows, &offset.written, "a lag's rows", &self.bodies)?, "a lag")
    }

    /// What the query reads: rows laid out as `input`, or runs of columns if it's `None`.
    fn source<'a>(
        &'a self,
        functions: &'a Functions,
        input: Option<&'a Layout>,
    ) -> jit::Source<'a> {
        jit::Source {
            fields: &self.fields,
            // Gathered rows are columns.
            input: if self.gather.is_some() { None } else { input },
            filter: self.filter.as_ref(),
            bodies: &self.bodies,
            functions,
        }
    }

    fn query<'a>(&'a self, functions: &'a Functions, input: Option<&'a Layout>) -> jit::Query<'a> {
        let output = match &self.output {
            Output::Rows(values) => jit::Output::Rows(values),
            Output::Aggregates { keys, slots, .. } => jit::Output::Aggregates { keys, slots },
        };
        jit::Query { source: self.source(functions, input), output }
    }

    /// Every query it runs, over tables whose rows are laid out as `input`: first the one that
    /// reads the tables.
    fn queries<'a>(
        &'a self,
        functions: &'a Functions,
        input: Option<&'a Layout>,
    ) -> Vec<jit::Query<'a>> {
        let gather = self.gather.iter();
        let mut queries: Vec<_> =
            gather.flat_map(|gather| gather.queries(&self.bodies, functions, input)).collect();
        queries.push(self.query(functions, input));
        queries
    }

    /// Compiles the query to run over each part, but not what a `Gather` runs before it.
    fn compile(
        &self,
        functions: &Functions,
        input: Option<&Layout>,
    ) -> Result<parts::Query, String> {
        let source = self.source(functions, input);
        Ok(match &self.output {
            Output::Rows(values) => parts::Query::Rows {
                query: Arc::new(RowQuery::compile(source, values)?),
                columns: self.columns.clone(),
                descending: self.descending.clone(),
                limit: self.limit,
            },
            Output::Aggregates { keys, slots, .. } => {
                parts::Query::Aggregates(Arc::new(AggregateQuery::compile(source, keys, slots)?))
            }
        })
    }
}

/// What a query with an `OVER` reads of its tables (see `window`), by a query of its own.
struct Gather {
    /// The tables' fields.
    read: RowFields,
    filter: Option<jit::Expr>,
    /// The values to gather of each row.
    values: Vec<jit::Expr>,
    /// Those values' fields, as `rollings` read them. Set by `Gather::compute_rolled`.
    fields: RowFields,
    /// As `Window`'s.
    gathered: Vec<Gathered>,
    sources: Vec<Source>,
    lags: Vec<Lag>,
    rollings: Vec<PlannedRolling>,
}

/// A `Rolling`, to compile.
struct PlannedRolling {
    frame: Frame,
    partition: Vec<usize>,
    /// Of the values gathered.
    aggregates: Vec<typed::Aggregate>,
    /// What `aggregates` are computed from, and each one's value. Set by `Gather::compute_rolled`.
    slots: Vec<Slot>,
    values: Vec<Rolled>,
}

impl Gather {
    /// The place of `value` among those gathered, adding it if it's new. `shared` is as `Gathered`'s.
    fn add(&mut self, value: &jit::Expr, shared: bool, functions: &Functions) -> usize {
        let i = self.values.iter().position(|other| other == value).unwrap_or_else(|| {
            let nullable = value.can_be_null(functions, &|input| match input {
                jit::Input::Column(c) => self.read.is_nullable(*c),
                _ => false,
            });
            let field = field_of(value, &self.read);
            self.values.push(value.clone());
            self.gathered.push(Gathered { field, nullable, shared: false });
            self.values.len() - 1
        });
        self.gathered[i].shared |= shared;
        i
    }

    /// The place among `rollings` of the one with these frames, adding it if it's new, and that of
    /// `aggregate`, of the values gathered, there.
    fn roll(
        &mut self,
        frame: Frame,
        partition: Vec<usize>,
        aggregate: typed::Aggregate,
    ) -> (usize, usize) {
        let mut rollings = self.rollings.iter();
        let same = |other: &PlannedRolling| other.frame == frame && other.partition == partition;
        let r = rollings.position(same).unwrap_or_else(|| {
            self.rollings.push(PlannedRolling {
                frame,
                partition,
                aggregates: Vec::new(),
                slots: Vec::new(),
                values: Vec::new(),
            });
            self.rollings.len() - 1
        });
        self.rollings[r].aggregates.push(aggregate);
        (r, self.rollings[r].aggregates.len() - 1)
    }

    /// Sets what `rollings` compute, once every value is gathered. Adds the bodies they call to
    /// `bodies`.
    fn compute_rolled(
        &mut self,
        functions: &Functions,
        bodies: &mut Bodies,
    ) -> Result<(), ExecuteError> {
        let nullable: Vec<bool> = self.gathered.iter().map(|gathered| gathered.nullable).collect();
        let flags = self.gathered.len()..;
        let fields = self.gathered.iter().map(|gathered| gathered.field);
        self.fields = RowFields {
            all: fields.chain(nullable.iter().map(|_| Field::of(DataType::Bool))).collect(),
            null_flags: nullable.iter().zip(flags).map(|(&null, f)| null.then_some(f)).collect(),
        };
        for rolling in &mut self.rollings {
            let mut slots = group::Slots::new(functions, nullable.clone());
            let placed: Vec<_> = rolling
                .aggregates
                .iter()
                .map(|aggregate| {
                    let read = ValueInput::Aggregate(Box::new(aggregate.clone()));
                    slots.place(&typed::Expr::Input(read))
                })
                .collect();
            let slots = slots.all;
            let of_values = placed.iter().flat_map(|(value, of)| [value].into_iter().chain(of));
            for expr in of_values.chain(slots.iter().flat_map(slot_values)) {
                eval::add_bodies(expr, functions, bodies)?;
            }
            rolling.slots =
                slots.iter().map(|slot| compiled_slot(slot, bodies)).collect::<Result<_, _>>()?;
            let values = placed.iter().zip(&rolling.aggregates).map(|((value, of), aggregate)| {
                Ok(Rolled {
                    value: eval::fold(value, &aggregate.function, bodies)?,
                    conditions: fold_all(of, &aggregate.function, bodies)?,
                    data_type: aggregate.signature.result,
                })
            });
            rolling.values = values.collect::<Result<_, ExecuteError>>()?;
        }
        Ok(())
    }

    /// The tables' rows, laid out as `input`, or runs of columns if it's `None`.
    fn rows<'a>(
        &'a self,
        bodies: &'a Bodies,
        functions: &'a Functions,
        input: Option<&'a Layout>,
    ) -> jit::Source<'a> {
        jit::Source { fields: &self.read, input, filter: self.filter.as_ref(), bodies, functions }
    }

    /// The rows gathered.
    fn gathered_rows<'a>(
        &'a self,
        bodies: &'a Bodies,
        functions: &'a Functions,
    ) -> jit::Source<'a> {
        jit::Source { fields: &self.fields, input: None, filter: None, bodies, functions }
    }

    /// The query that gathers, then one for each of its `rollings`.
    fn queries<'a>(
        &'a self,
        bodies: &'a Bodies,
        functions: &'a Functions,
        input: Option<&'a Layout>,
    ) -> Vec<jit::Query<'a>> {
        let source = self.rows(bodies, functions, input);
        let mut queries = vec![jit::Query { source, output: jit::Output::Rows(&self.values) }];
        for PlannedRolling { slots, values, .. } in &self.rollings {
            let source = self.gathered_rows(bodies, functions);
            queries.push(jit::Query { source, output: jit::Output::Rolling { slots, values } });
        }
        queries
    }

    /// Compiles `queries`, each in a thread, for the parts to gather with.
    fn compile(
        &self,
        bodies: &Bodies,
        functions: &Functions,
        input: Option<&Layout>,
    ) -> Result<Window, String> {
        std::thread::scope(|threads| {
            let compiling: Vec<_> = self
                .rollings
                .iter()
                .map(|PlannedRolling { slots, values, .. }| {
                    let source = self.gathered_rows(bodies, functions);
                    threads.spawn(move || RollingQuery::compile(source, slots, values))
                })
                .collect();
            let query = RowQuery::compile(self.rows(bodies, functions, input), &self.values)?;
            let mut rollings = Vec::with_capacity(self.rollings.len());
            for (rolling, compiling) in self.rollings.iter().zip(compiling) {
                let query = compiling.join().expect("compiling doesn't panic")?;
                rollings.push(Rolling {
                    query: Arc::new(query),
                    frame: rolling.frame,
                    partition: rolling.partition.clone(),
                    values: rolling.values.iter().map(|value| Field::of(value.data_type)).collect(),
                });
            }
            Ok(Window {
                query: Arc::new(query),
                gathered: self.gathered.clone(),
                fields: self.sources.clone(),
                lags: self.lags.clone(),
                rollings,
            })
        })
    }
}

/// Every value `slot` computes.
fn slot_values(slot: &Slot) -> impl Iterator<Item = &jit::Expr> {
    let kept = slot.kept.iter().flat_map(|kept| {
        [&kept.start, &kept.step].into_iter().chain(&kept.merge).chain(&kept.empty)
    });
    slot.aggregate.arguments.iter().chain(&slot.present).chain(kept)
}

/// `rows`, which `what` goes back.
///
/// # Errors
/// If they're more than are kept in memory.
fn at_most_max(rows: usize, what: &str) -> Result<usize, ExecuteError> {
    if rows > MAX_ROWS {
        let message = format!("{what} can't go back {rows} rows, only up to {MAX_ROWS}");
        return Err(ExecuteError::new(ErrorCode::Invalid, message));
    }
    Ok(rows)
}

/// Column `c` of a row.
fn column(c: usize) -> jit::Expr {
    jit::Expr::Input(jit::Input::Column(c))
}

/// How `value`, of a row of `fields`, holds its value: a column as it does, and a computed one in the
/// default place of its type.
fn field_of(value: &jit::Expr, fields: &RowFields) -> Field {
    match value {
        jit::Expr::Input(jit::Input::Column(c)) => fields.columns()[*c],
        value => Field::of(jit::value_type(value, fields)),
    }
}

/// `fields`, with those of the values of `calls` with an `OVER`: the columns, the calls, the columns'
/// flags, then one for each call.
fn with_calls(fields: &RowFields, calls: &[Field]) -> RowFields {
    let (columns, flags) = fields.all.split_at(fields.columns().len());
    let of_calls: Vec<Field> = calls.iter().map(|_| Field::of(DataType::Bool)).collect();
    let first = columns.len() + calls.len() + flags.len();
    let of_columns = fields.null_flags.iter().map(|flag| flag.map(|flag| flag + calls.len()));
    RowFields {
        all: [columns, calls, flags, &of_calls].concat(),
        null_flags: of_columns.chain((0..calls.len()).map(|k| Some(first + k))).collect(),
    }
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
        // The value of a call with an `OVER` comes after the tables' columns.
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

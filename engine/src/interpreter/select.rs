//! Reading a table's rows for a `SELECT`.

use super::eval::{self, Inputs};
use super::group;
use super::order::Sorter;
use super::output::{self, Batches, MAX_RESULT_BYTES, ResultStream};
use super::parts::{Output, Parts, Query};
use super::profile::{self, Profile};
use super::ranges;
use super::state::TableState;
use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::jit::layout::{self, Field, Layout};
use crate::jit::{self, CompiledQuery, Kept, Slot};
use crate::row::{DataType, Value, ValueRef};
use crate::storage::{ColumnRange, Key, MergedScan, Ranges, TableSchema};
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
    table_state: &TableState,
    select: &typed::Select,
    functions: &Functions,
) -> Result<proto::RowSet, ExecuteError> {
    let mut scan = RowScan::start(table_state, select, functions).await?;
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
    table_state: &TableState,
    select: &typed::Select,
    functions: &Functions,
    tx: &'a mpsc::Sender<Result<StatementResult, ExecuteError>>,
) -> Result<ResultStream<'a>, ExecuteError> {
    let mut scan = RowScan::start(table_state, select, functions).await?;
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
    table_state: &TableState,
    select: &typed::Select,
    functions: &Functions,
) -> Result<String, ExecuteError> {
    let plan = Plan::new(table_state, select, functions)?;
    let query = plan.query(functions, table_state.layout(), table_state.is_columnar());
    // As in `RowScan::start`, off the async worker.
    tokio::task::block_in_place(|| jit::assembly(&query))
        .map_err(|cause| ExecuteError::internal("compile", cause))
}

/// Runs `select` as `stream_select` does, output included, but returns where its time went instead
/// of its rows.
pub(super) async fn explain_analyze(
    table_state: &TableState,
    select: &typed::Select,
    functions: &Functions,
) -> Result<String, ExecuteError> {
    let total = Instant::now();
    let mut scan = RowScan::start(table_state, select, functions).await?;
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
    table_state: &TableState,
    select: &typed::Select,
    functions: &Functions,
) -> Result<Vec<Key>, ExecuteError> {
    let mut scan = RowScan::start(table_state, select, functions).await?;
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

/// Runs a `SELECT`'s compiled query over a table scan.
struct RowScan {
    scan: MergedScan,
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
        table_state: &TableState,
        select: &typed::Select,
        functions: &Functions,
    ) -> Result<Self, ExecuteError> {
        let mut profile = Profile::default();
        let plan = Plan::new(table_state, select, functions)?;
        let query = plan.query(functions, table_state.layout(), table_state.is_columnar());

        // Started first, so its first sstables are read while the query compiles.
        let starting = Instant::now();
        let scan = table_state
            .scan(&query.reads(), &plan.ranges)
            .await
            .map_err(|e| ExecuteError::internal("select", e))?;
        profile.start = starting.elapsed();

        let compiling = Instant::now();
        // Compiling takes milliseconds of CPU, which would hold up the other requests on this async
        // worker.
        let query = tokio::task::block_in_place(|| jit::compile(&query))
            .map_err(|cause| ExecuteError::internal("compile", cause))?;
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
        let sorter = (!plan.descending.is_empty())
            .then(|| Sorter::new(plan.descending, plan.limit, &plan.columns));
        Ok(RowScan {
            scan,
            parts: Parts::new(query),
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

/// A `SELECT` resolved against its table, ready to compile.
struct Plan {
    /// The table's column types.
    types: Vec<DataType>,
    /// The table's row fields.
    fields: Vec<Field>,
    /// Which of them is each column's flag.
    null_flags: Vec<Option<usize>>,
    filter: Option<jit::Expr>,
    /// What `filter` can let through, which is all the scan reads.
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
    /// The plan of `select` over `table_state`, calling `functions`.
    fn new(
        table_state: &TableState,
        select: &typed::Select,
        functions: &Functions,
    ) -> Result<Self, ExecuteError> {
        // The result's values, then what it's sorted by, each with what its name is in an error.
        let written = select.items.iter().map(|item| (&item.value, item.name.as_str()));
        let written = written.chain(select.order_by.iter().map(|order| (&order.value, "ORDER BY")));
        let grouped = select.group_by.is_some();
        let mut slots = group::Slots::default();
        let mut planned = Vec::with_capacity(select.items.len() + select.order_by.len());
        for (value, name) in written {
            let (value, conditions) = if grouped {
                slots.place(functions, value)
            } else {
                (group::row(value), Vec::new())
            };
            planned.push((value, conditions, name));
        }
        let keys: Vec<jit::Expr> = select.group_by.iter().flatten().map(group::row).collect();
        let filter = select.filter.as_ref().map(group::row);
        let limit = select.limit.as_ref().map(|limit| (group::row(&limit.expr), &limit.written));

        let slots = slots.slots;
        check_grouped(&keys, &slots, table_state.schema(), functions)?;
        let kept = slots.iter().filter_map(|slot| slot.kept.as_ref());
        let read =
            planned.iter().flat_map(|(value, conditions, _)| [value].into_iter().chain(conditions));
        let read = read
            .chain(&keys)
            .chain(&filter)
            .chain(slots.iter().flat_map(|slot| &slot.aggregate.arguments))
            .chain(kept.flat_map(|kept| {
                [&kept.start, &kept.step].into_iter().chain(&kept.merge).chain(&kept.empty)
            }))
            .chain(limit.iter().map(|(limit, _)| limit));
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
        let schema = table_state.schema();
        let types = schema.column_types();
        let ranges = ranges::extract(filter.as_ref(), schema.key(), &types);
        let mut descending: Vec<bool> =
            select.order_by.iter().map(|order| order.descending).collect();
        if !grouped && in_key_order(&values[columns.len()..], &descending, schema.key(), &ranges) {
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
            Some((rows, written)) => match eval::constant(rows, written, &bodies)? {
                Some(Value::U64(rows)) => usize::try_from(rows).unwrap_or(usize::MAX),
                Some(_) => unreachable!("a LIMIT is typed as a U64"),
                None => {
                    let message = format!("{written}: a LIMIT can't be NULL");
                    return Err(ExecuteError::new(ErrorCode::Invalid, message));
                }
            },
            None => usize::MAX,
        };
        // Clients ask for no rows to learn a table's columns, which shouldn't read any sstable.
        let ranges = if limit == 0 { Ranges::empty(types.len()) } else { ranges };
        Ok(Plan {
            fields: layout::fields(schema),
            null_flags: layout::null_flags(schema),
            types,
            filter,
            ranges,
            output,
            summary,
            bodies,
            descending,
            columns,
            limit,
        })
    }

    /// The query, calling `functions`, over rows laid out as `input`, or over runs of columns if
    /// `columnar`.
    fn query<'a>(
        &'a self,
        functions: &'a Functions,
        input: &'a Layout,
        columnar: bool,
    ) -> jit::Query<'a> {
        jit::Query {
            types: &self.types,
            fields: &self.fields,
            null_flags: &self.null_flags,
            input,
            columnar,
            filter: self.filter.as_ref(),
            output: &self.output,
            bodies: &self.bodies,
            functions,
        }
    }
}

/// Whether rows in the order of their key columns, `key`, are already sorted by `values`, each
/// `descending` or not. A column that `ranges` fix to one value doesn't affect the order.
fn in_key_order(values: &[jit::Expr], descending: &[bool], key: &[usize], ranges: &Ranges) -> bool {
    let fixed = |c: usize| {
        let ColumnRange { low, high } = &ranges.columns[c];
        low.is_some() && low == high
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

/// Checks that no group key of `keys`, nor argument of an aggregate of `slots`, can be `NULL`, in a
/// table of `schema`: groups can't keep one yet.
///
/// # Errors
/// If one can.
fn check_grouped(
    keys: &[jit::Expr],
    slots: &[Slot],
    schema: &TableSchema,
    functions: &Functions,
) -> Result<(), ExecuteError> {
    let nullable = |input: &jit::Input| match input {
        jit::Input::Column(c) => schema.columns()[*c].nullable,
        _ => false,
    };
    let unsupported = |what: &str| {
        let message = format!("{what} a value that can be NULL isn't supported yet");
        Err(ExecuteError::new(ErrorCode::Invalid, message))
    };
    if keys.iter().any(|key| key.can_be_null(functions, &nullable)) {
        return unsupported("GROUP BY of");
    }
    for Slot { aggregate, .. } in slots {
        if aggregate.arguments.iter().any(|value| value.can_be_null(functions, &nullable)) {
            return unsupported(&format!("{} of", aggregate.function));
        }
    }
    Ok(())
}

/// `slot` with its constant parts computed: its arguments, and a kept one's `START`, `STEP`,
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
    let Some(kept) = &slot.kept else {
        return Ok(Slot { aggregate, kept: None });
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
    Ok(Slot { aggregate, kept: Some(kept) })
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

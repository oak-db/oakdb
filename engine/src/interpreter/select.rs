//! Reading a table's rows for a `SELECT`.

use super::eval::{self, Inputs};
use super::group;
use super::key_range;
use super::order::Sorter;
use super::output::{self, Batches, MAX_RESULT_BYTES, ResultStream};
use super::profile::{self, Profile};
use super::state::TableState;
use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::jit::layout::{self, Field, Layout};
use crate::jit::{self, CompiledQuery, Output};
use crate::jit::{Kept, Slot};
use crate::row::{DataType, Value, ValueRef};
use crate::storage::{ColumnRange, Key, KeyRange, MergedScan};
use api::engine::v1 as proto;
use language::functions::Functions;
use language::typed;
use proto::StatementResult;
use std::time::Instant;
use tokio::sync::mpsc;

/// Rows a `SELECT` scans, and its compiled loop runs over, at a time.
const SCAN_BATCH_ROWS: usize = 10_000;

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
    let query = plan.query(table_state.layout(), table_state.is_columnar());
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
    let mut keys = Vec::new();
    while scan.run_next().await? {
        let CompiledQuery::Rows(query) = &scan.query else {
            unreachable!("a SELECT of key columns returns rows");
        };
        // SAFETY: the batch stays in the scan's blocks until its next `run_next`.
        for row in unsafe { query.rows() } {
            // SAFETY: as above.
            keys.push(unsafe { row.values() }.map(Value::from).collect());
        }
    }
    Ok(keys)
}

/// Runs a `SELECT`'s compiled query over a table scan, a batch at a time.
struct RowScan<'a> {
    scan: MergedScan<'a>,
    query: CompiledQuery,
    /// As `Plan`'s.
    summary: Option<Summary>,
    /// As `Plan`'s.
    bodies: Bodies,
    sink: Sink,
    /// As `Plan`'s.
    columns: Vec<output::ResultColumn>,
    profile: Profile,
}

impl<'a> RowScan<'a> {
    async fn start(
        table_state: &'a TableState,
        select: &typed::Select,
        functions: &Functions,
    ) -> Result<Self, ExecuteError> {
        let mut profile = Profile::default();
        let plan = Plan::new(table_state, select, functions)?;
        let compiling = Instant::now();
        let query = plan.query(table_state.layout(), table_state.is_columnar());
        let needed = query.reads();
        // Compiling takes milliseconds of CPU, which would hold up the other requests on this async
        // worker.
        let query = tokio::task::block_in_place(|| jit::compile(&query))
            .map_err(|cause| ExecuteError::internal("compile", cause))?;
        profile.compile = compiling.elapsed();

        let starting = Instant::now();
        let scan = table_state
            .scan(&needed, &plan.key_range, &plan.column_ranges)
            .await
            .map_err(|e| ExecuteError::internal("select", e))?;
        profile.start = starting.elapsed();
        let sorter = (!plan.descending.is_empty())
            .then(|| Sorter::new(plan.descending, plan.limit, &plan.columns));
        let sink = Sink { sorter, remaining: plan.limit };
        Ok(RowScan {
            scan,
            query,
            summary: plan.summary,
            bodies: plan.bodies,
            sink,
            columns: plan.columns,
            profile,
        })
    }

    /// Scans the next `SCAN_BATCH_ROWS` rows and runs the query over them: those that pass go to the
    /// sink, or into the aggregates. Returns `false` once the scan is done, or the result has all
    /// the rows a `LIMIT` lets it, so the rest of the table is never read.
    async fn next_batch(&mut self, batches: &mut Batches) -> Result<bool, ExecuteError> {
        if !self.run_next().await? {
            return Ok(false);
        }
        // Groups have their rows only once the scan is done.
        if let CompiledQuery::Rows(query) = &self.query {
            let outputting = Instant::now();
            let visible = self.columns.len();
            // SAFETY: the batch stays in the scan's blocks until its next `next_batch`.
            for row in unsafe { query.rows() } {
                if !self.sink.takes_more() {
                    break;
                }
                // SAFETY: as above.
                let (values, keys) = unsafe { (row.values(), row.values()) };
                let keys = keys.skip(visible).map(|key| Some(Value::from(key)));
                self.sink.push(batches, values.take(visible).map(Some), keys);
            }
            self.profile.output += outputting.elapsed();
        }
        Ok(!self.sink.limit_reached())
    }

    /// Scans the next `SCAN_BATCH_ROWS` rows and runs the query over them. Returns `false` once the
    /// scan is done, or the result has all the rows a `LIMIT` lets it.
    async fn run_next(&mut self) -> Result<bool, ExecuteError> {
        if self.sink.limit_reached() || !self.scan_next().await? {
            return Ok(false);
        }
        let (rows, scanned) = self.scan.batch();

        let running = Instant::now();
        // SAFETY: the scan's batch is of rows laid out as the table's blocks, or of its columns,
        // which the query was compiled to read.
        let passed = unsafe {
            match &mut self.query {
                CompiledQuery::Rows(query) => query.run(rows),
                CompiledQuery::OneGroup(query) => query.run(rows),
                CompiledQuery::Groups(query) => query.run(rows),
            }
        }?;
        self.profile.run += running.elapsed();
        self.profile.scanned += scanned;
        self.profile.passed += passed;
        Ok(true)
    }

    /// Moves the scan to its next batch, timing the merge. Returns `false` once the scan is done.
    async fn scan_next(&mut self) -> Result<bool, ExecuteError> {
        // Timed per batch rather than per row, so timing costs next to nothing.
        let scanning = Instant::now();
        let reading = self.scan.reads().total();
        let more = self
            .scan
            .next_batch(SCAN_BATCH_ROWS)
            .await
            .map_err(|e| ExecuteError::internal("select", e))?;
        // What the scan took, less reading sstables, which `Reads` accounts for.
        let read = self.scan.reads().total().saturating_sub(reading);
        self.profile.merge += scanning.elapsed().saturating_sub(read);
        Ok(more)
    }

    /// After the scan: adds the aggregate or group rows, then the sorted rows of an `ORDER BY`.
    fn finish(&mut self, batches: &mut Batches) -> Result<(), ExecuteError> {
        let outputting = Instant::now();
        match &self.query {
            CompiledQuery::Rows(_) => {}
            CompiledQuery::OneGroup(query) => {
                let summary = self.summary.as_ref().expect("a group has a summary");
                push_group(summary, &self.bodies, &mut self.sink, batches, &query.finish())?;
            }
            CompiledQuery::Groups(query) => {
                let summary = self.summary.as_ref().expect("groups have a summary");
                for finished in query.finish() {
                    if !self.sink.takes_more() {
                        break;
                    }
                    push_group(summary, &self.bodies, &mut self.sink, batches, &finished)?;
                }
            }
        }
        self.sink.finish(batches);
        self.profile.output += outputting.elapsed();
        Ok(())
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
    filter: Option<jit::Expr>,
    /// The keys `filter` can let through, which the scan reads.
    key_range: KeyRange,
    /// The values of each column `filter` can let through, by which the scan skips sstables.
    column_ranges: Vec<ColumnRange>,
    output: Output,
    /// For aggregates, the row to compute from them.
    summary: Option<Summary>,
    /// The bodies of the functions its values call that have one.
    bodies: Bodies,
    /// Whether each `ORDER BY` value sorts largest first; empty without one.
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
        let kept = slots.iter().filter_map(|slot| slot.kept.as_ref());
        let read =
            planned.iter().flat_map(|(value, conditions, _)| [value].into_iter().chain(conditions));
        let read = read
            .chain(&keys)
            .chain(&filter)
            .chain(slots.iter().flat_map(|slot| &slot.aggregate.arguments))
            .chain(kept.flat_map(|kept| [&kept.start, &kept.step].into_iter().chain(&kept.empty)))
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
        let (key_range, column_ranges) = key_range::extract(filter.as_ref(), schema.key(), &types);

        let (output, summary) = if grouped {
            let slots = slots.iter().map(|slot| compiled_slot(slot, &bodies));
            let slots = slots.collect::<Result<_, _>>()?;
            let output = if keys.is_empty() {
                Output::OneGroup(slots)
            } else {
                let folded = keys.iter().map(|key| eval::fold(key, "GROUP BY", &bodies));
                Output::Groups { keys: folded.collect::<Result<_, _>>()?, slots }
            };
            let keys = keys.len();
            (output, Some(Summary { values, conditions, visible: columns.len(), keys }))
        } else {
            (Output::Rows(values), None)
        };
        let limit = match &limit {
            Some((rows, written)) => {
                let Value::U64(rows) = eval::constant(rows, written, &bodies)? else {
                    unreachable!("a LIMIT is typed as a U64");
                };
                usize::try_from(rows).unwrap_or(usize::MAX)
            }
            None => usize::MAX,
        };
        Ok(Plan {
            fields: layout::fields(schema),
            types,
            filter,
            key_range,
            column_ranges,
            output,
            summary,
            bodies,
            descending: select.order_by.iter().map(|order| order.descending).collect(),
            columns,
            limit,
        })
    }

    /// The query over rows laid out as `input`, or over runs of columns if `columnar`.
    fn query<'a>(&'a self, input: &'a Layout, columnar: bool) -> jit::Query<'a> {
        jit::Query {
            types: &self.types,
            fields: &self.fields,
            input,
            columnar,
            filter: self.filter.as_ref(),
            output: &self.output,
            bodies: &self.bodies,
        }
    }
}

/// Each of `exprs`, folded (see `eval::fold`).
fn fold_all(
    exprs: &[jit::Expr],
    written: &str,
    bodies: &Bodies,
) -> Result<Vec<jit::Expr>, ExecuteError> {
    exprs.iter().map(|expr| eval::fold(expr, written, bodies)).collect()
}

/// `slot` with its constant parts computed: its arguments, and a kept one's `START`, `STEP` and
/// `EMPTY`.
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
        Some(empty) => Some(jit::Expr::Constant(eval::constant(empty, name, bodies)?)),
        None => None,
    };
    let kept = Kept {
        start: eval::fold(&kept.start, name, bodies)?,
        step: eval::fold(&kept.step, name, bodies)?,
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

/// Takes result rows: straight into the batches, up to the `LIMIT`, or into the sorter for an
/// `ORDER BY`.
struct Sink {
    sorter: Option<Sorter>,
    /// How many more rows a `LIMIT` lets the result have. Rows to sort aren't counted: the sorter
    /// keeps to the limit itself.
    remaining: usize,
}

impl Sink {
    /// Whether the result has all the rows a `LIMIT` lets it, so there's nothing more to scan for.
    fn limit_reached(&self) -> bool {
        self.remaining == 0
    }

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

    /// Once every row is in, adds the sorted rows to `batches`, up to the limit.
    fn finish(&mut self, batches: &mut Batches) {
        if let Some(sorter) = self.sorter.take() {
            let sorted = sorter.into_sorted();
            for row in 0..sorted.len() {
                batches.push_row_of(&sorted, row);
            }
        }
    }
}

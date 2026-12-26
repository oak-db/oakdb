//! Runs a `SELECT`: `plan` resolves it against its tables, `parts` runs what that compiles to, and
//! `summary` computes the rows of groups.

mod plan;
mod summary;

use super::StatementContext;
use super::order::Sorter;
use super::output::{self, Batches, MAX_RESULT_BYTES, ResultStream};
use super::parts::{self, Parts};
use super::profile::{self, Profile};
use super::tables::Tables;
use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::jit;
use crate::table::Scan;
use api::engine::v1 as proto;
use language::typed;
use plan::{Output, Plan};
use proto::StatementResult;
use std::time::Instant;
use storage::Key;
use summary::{Sink, Summary};
use tokio::sync::mpsc;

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
                    .map(|gather| threads.spawn(|| gather.compile(functions, input)));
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
            parts::Output::Sorted { sorter, .. } => sorter.push_into(batches),
            parts::Output::Aggregates(aggregates) => {
                let summary = self.summary.as_ref().expect("aggregates have a summary");
                for finished in aggregates.finish() {
                    if !self.sink.takes_more() {
                        break;
                    }
                    self.sink.push_group(batches, summary, &self.bodies, &finished)?;
                }
                if let Some(sorter) = self.sink.sorter.take() {
                    sorter.push_into(batches);
                }
            }
        }
        self.profile.combine += finishing.elapsed();
        Ok(())
    }
}

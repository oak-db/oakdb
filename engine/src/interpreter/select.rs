//! Runs a `SELECT`: `plan` resolves it against its tables, `parts` runs what that compiles to, and
//! `summary` computes the rows of groups.

mod plan;
mod summary;

use super::StatementContext;
use super::order::Sorter;
use super::output::{self, Batch, Batches, MAX_RESULT_BYTES, ResultStream};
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
use std::vec;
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
    let mut whole = Batch::new(&scan.columns);
    while let Some(batch) = scan.next().await? {
        whole.append(batch);
        if whole.is_larger_than(MAX_RESULT_BYTES) {
            return Err(ExecuteError::result_too_large());
        }
    }
    let schema = output::schema(&scan.columns);
    Ok(proto::RowSet { schema: Some(schema), batch: Some(whole.into_proto()) })
}

/// Runs `select` and streams each batch to `tx` as it's ready. Returns the stream, for its
/// statistics to end it.
pub(super) async fn stream_select<'a>(
    context: &StatementContext,
    select: &typed::Select,
    tx: &'a mpsc::Sender<Result<StatementResult, ExecuteError>>,
) -> Result<ResultStream<'a>, ExecuteError> {
    let mut scan = RowScan::start(context, select).await?;
    let mut stream = ResultStream::new(tx, &scan.columns);
    while let Some(batch) = scan.next().await? {
        // The client has gone, so there's no one left to scan for.
        if !stream.push(batch).await {
            break;
        }
    }
    Ok(stream)
}

/// The assembly `select` compiles to, without running it.
pub(super) fn explain(
    context: &StatementContext,
    select: &typed::Select,
) -> Result<String, ExecuteError> {
    let tables = Tables::of(select, context)?;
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
    // Each batch is dropped once it's ready, as a client would take it.
    while scan.next().await?.is_some() {}
    Ok(profile::report(&scan.profile, &scan.scan.reads(), total.elapsed()))
}

/// The keys of the rows `select`, a `SELECT` of a table's key columns in the key's order, returns,
/// as a `DELETE` takes them.
pub(super) async fn keys(
    context: &StatementContext,
    select: &typed::Select,
) -> Result<Vec<Key>, ExecuteError> {
    let mut scan = RowScan::start(context, select).await?;
    let mut keys = Vec::new();
    while let Some(batch) = scan.next().await? {
        for row in 0..batch.len() {
            let key: Key =
                batch.row(row).map(|value| value.expect("a key isn't NULL").into()).collect();
            keys.push(key);
        }
    }
    Ok(keys)
}

/// The rows of a running `SELECT`, a batch at a time. Some are ready as the tables are scanned, and
/// others only once every row has been read:
///
/// ```text
/// SELECT a FROM t               next: [rows of t], [more rows of t], ..., None
/// SELECT a FROM t ORDER BY b    next: [the first sorted rows], ..., None
/// SELECT sum(a) FROM t          next: [one row], None
/// ```
struct RowScan {
    scan: Scan,
    parts: Parts,
    /// For aggregates, the row to compute from them.
    summary: Option<Summary>,
    /// As `Plan`'s.
    bodies: Bodies,
    sink: Sink,
    /// The batches that were only ready after the scan, still to return; `None` until it's done.
    last: Option<vec::IntoIter<Batch>>,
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
        let tables = Tables::of(select, context)?;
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
            last: None,
            columns: plan.columns,
            profile,
        })
    }

    /// The next rows of the result; `None` once there are no more.
    async fn next(&mut self) -> Result<Option<Batch>, ExecuteError> {
        if let Some(last) = &mut self.last {
            return Ok(last.next());
        }
        if let Some(batch) = self.next_scanned().await? {
            return Ok(Some(batch));
        }
        let mut last = self.finish()?.into_iter();
        let batch = last.next();
        self.last = Some(last);
        Ok(batch)
    }

    /// The next rows that are ready before the scan is done. `None` once it is, or the result has
    /// all the rows a `LIMIT` lets it, so the rest of the table is never read.
    async fn next_scanned(&mut self) -> Result<Option<Batch>, ExecuteError> {
        if self.sink.remaining == 0 {
            return Ok(None);
        }
        let Some(batch) = self.parts.next(&mut self.scan, &mut self.profile).await? else {
            return Ok(None);
        };
        let batch = batch.first(self.sink.remaining);
        self.sink.remaining -= batch.len();
        Ok(Some(batch))
    }

    /// After the scan: the aggregate, group or sorted rows.
    fn finish(&mut self) -> Result<Vec<Batch>, ExecuteError> {
        let finishing = Instant::now();
        let mut batches = Batches::new(&self.columns);
        match self.parts.finish() {
            parts::Output::Rows { .. } => {}
            parts::Output::Sorted { sorter, .. } => sorter.push_into(&mut batches),
            parts::Output::Aggregates(aggregates) => {
                let summary = self.summary.as_ref().expect("aggregates have a summary");
                for finished in aggregates.finish() {
                    if !self.sink.takes_more() {
                        break;
                    }
                    self.sink.push_group(&mut batches, summary, &self.bodies, &finished)?;
                }
                if let Some(sorter) = self.sink.sorter.take() {
                    sorter.push_into(&mut batches);
                }
            }
        }
        let batches = batches.take();
        self.profile.combine += finishing.elapsed();
        Ok(batches)
    }
}

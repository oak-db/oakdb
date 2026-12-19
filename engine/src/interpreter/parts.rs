//! Running a query over a scan on every core: each of its parts in a task. What the parts come to is
//! taken in key order, so a query returns what it would on one core.

use super::order::Sorter;
use super::output::{Batch, Batches, ResultColumn};
use super::profile::{Profile, Ran};
use super::select::SCAN_BATCH_ROWS;
use crate::error::{EvaluationError, ExecuteError};
use crate::jit::{AggregateQuery, Aggregates, RowQuery, Rows};
use crate::row::Value;
use crate::storage::{MergedScan, Next, Part};
use std::collections::VecDeque;
use std::io;
use std::sync::Arc;
use std::time::Instant;
use tokio::runtime::Handle;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// What to run over each part.
pub(super) enum Query {
    /// At most `limit` rows of `columns`, sorted if there are any `descending` (see `Sorter`).
    Rows {
        query: Arc<RowQuery>,
        columns: Vec<ResultColumn>,
        descending: Vec<bool>,
        limit: usize,
    },
    Aggregates(Arc<AggregateQuery>),
}

/// What a query comes to over the rows it has run over.
pub(super) enum Output {
    /// Rows, sent in batches as they fill, until there are `remaining` more.
    Rows {
        rows: Rows,
        batches: Batches,
        remaining: usize,
    },
    Sorted {
        rows: Rows,
        sorter: Sorter,
    },
    Aggregates(Aggregates),
}

/// A query over the parts of its scan.
pub(super) struct Parts {
    query: Query,
    /// The parts started and not yet combined, in key order.
    started: VecDeque<PartTask>,
    /// The most parts to have started at once: for each core, one to run and one to follow it. Only
    /// one if an aggregate has no `MERGE`, and each then goes on from what the last one came to.
    most: usize,
    /// How many to have now. A `LIMIT` may only need the first, so it starts with one, and doubles
    /// with each one done.
    at_once: usize,
    /// Why the scan failed, which only matters once the parts before have run.
    failed: Option<io::Error>,
    /// What the parts before `started` come to; `None` if there are none, or a part goes on from it.
    combined: Option<Output>,
}

/// A task running a part, cancelled if it's dropped before it's done.
struct PartTask {
    /// The rows it outputs, and what it has run since the last ones. Once there's one waiting here,
    /// the task waits too, so a result doesn't pile up in memory.
    batches: mpsc::Receiver<(Batch, Ran)>,
    done: JoinHandle<Result<(Output, Ran), EvaluationError>>,
}

impl Drop for PartTask {
    fn drop(&mut self) {
        self.done.abort();
    }
}

impl Query {
    /// What it comes to over no rows.
    fn start(&self) -> Output {
        match self {
            Query::Aggregates(query) => Output::Aggregates(Aggregates::new(Arc::clone(query))),
            Query::Rows { query, columns, descending, limit } => {
                let rows = Rows::new(Arc::clone(query));
                if descending.is_empty() {
                    Output::Rows { rows, batches: Batches::streamed(columns), remaining: *limit }
                } else {
                    let sorter = Sorter::new(descending.clone(), *limit, columns);
                    Output::Sorted { rows, sorter }
                }
            }
        }
    }

    /// Whether parts can run at once, for what they come to to be combined after.
    fn merges(&self) -> bool {
        match self {
            Query::Rows { .. } => true,
            Query::Aggregates(query) => query.merges(),
        }
    }
}

impl Parts {
    pub(super) fn new(query: Query) -> Self {
        let most = if query.merges() { 2 * Handle::current().metrics().num_workers() } else { 1 };
        let may_stop = matches!(&query, Query::Rows { descending, limit, .. }
            if descending.is_empty() && *limit < usize::MAX);
        let at_once = if may_stop { 1 } else { most };
        Parts { query, started: VecDeque::new(), most, at_once, failed: None, combined: None }
    }

    /// The next rows, in key order, running the parts of `scan` meanwhile. `None` once there are
    /// none left; sorted rows and aggregates only come to something then (see `finish`).
    ///
    /// # Errors
    /// If an sstable can't be read, or computing a value fails.
    pub(super) async fn next(
        &mut self,
        scan: &mut MergedScan,
        profile: &mut Profile,
    ) -> Result<Option<Batch>, ExecuteError> {
        // Whether there may be another part to start, as far as is known.
        let mut more = self.failed.is_none();
        loop {
            let holding = !self.started.is_empty();
            let starts = more && self.started.len() < self.at_once;
            if !holding && !starts {
                return match self.failed.take() {
                    Some(e) => Err(ExecuteError::internal("select", e)),
                    None => Ok(None),
                };
            }
            let waiting = Instant::now();
            let first = self.started.front_mut();
            // Reading the next part's sstables doesn't hold up the rows of the first.
            let received = tokio::select! {
                biased;
                next = scan.next_part(holding), if starts => {
                    match next {
                        Ok(Next::Part(part)) => self.run(part),
                        // Once the first one is done, its blocks make room.
                        Ok(Next::NoRoom | Next::End) => more = false,
                        Err(e) => {
                            self.failed = Some(e);
                            more = false;
                        }
                    }
                    continue;
                }
                received = async { first?.batches.recv().await }, if holding => received,
            };
            if let Some((batch, ran)) = received {
                profile.part_wait += waiting.elapsed();
                profile.parts += ran;
                return Ok(Some(batch));
            }
            let mut first = self.started.pop_front().expect("the part just done");
            let done = (&mut first.done).await;
            let (output, ran) = done.map_err(|e| ExecuteError::internal("select", e))??;
            profile.part_wait += waiting.elapsed();
            profile.parts += ran;
            more = self.failed.is_none();
            self.at_once = (2 * self.at_once).min(self.most);

            let combining = Instant::now();
            match &mut self.combined {
                Some(combined) => combined.append(output)?,
                None => self.combined = Some(output),
            }
            profile.combine += combining.elapsed();
        }
    }

    /// Starts running `part`.
    fn run(&mut self, part: Part) {
        let before = if self.query.merges() { None } else { self.combined.take() };
        let output = before.unwrap_or_else(|| self.query.start());
        let (sender, batches) = mpsc::channel(1);
        let done = tokio::spawn(run(part, output, sender));
        self.started.push_back(PartTask { batches, done });
    }

    /// What the parts come to, once there are none left.
    pub(super) fn finish(&mut self) -> Output {
        self.combined.take().unwrap_or_else(|| self.query.start())
    }
}

impl Output {
    /// Adds what `later`, of the same query, comes to over rows that come after.
    fn append(&mut self, later: Output) -> Result<(), EvaluationError> {
        match (self, later) {
            // Each part's rows have been sent.
            (Output::Rows { .. }, Output::Rows { .. }) => {}
            (Output::Sorted { sorter, .. }, Output::Sorted { sorter: later, .. }) => {
                sorter.append(later);
            }
            (Output::Aggregates(aggregates), Output::Aggregates(later)) => {
                aggregates.merge(later)?;
            }
            _ => unreachable!("outputs of the same query"),
        }
        Ok(())
    }

    /// Runs the query over the last batch of `part`.
    fn run(&mut self, part: &Part, ran: &mut Ran) -> Result<(), EvaluationError> {
        let (batch, scanned) = part.batch();
        ran.scanned += scanned;
        let running = Instant::now();
        // SAFETY: the batch is of rows laid out as the table's blocks, or of its columns, which the
        // query was compiled to read.
        ran.passed += unsafe {
            match self {
                Output::Rows { rows, .. } | Output::Sorted { rows, .. } => rows.run(batch),
                Output::Aggregates(aggregates) => aggregates.run(batch),
            }
        }?;
        ran.run += running.elapsed();

        let outputting = Instant::now();
        // SAFETY: the rows' batch stays in the part's blocks, and isn't run over again meanwhile.
        unsafe {
            match self {
                Output::Rows { rows, batches, remaining } => {
                    for row in rows.rows().take(*remaining) {
                        batches.push(row.values().map(Some));
                        *remaining -= 1;
                    }
                }
                Output::Sorted { rows, sorter } => {
                    let visible = sorter.columns();
                    for row in rows.rows() {
                        let keys = row.values().skip(visible).map(|key| Some(Value::from(key)));
                        sorter.push(keys, row.values().take(visible).map(Some));
                    }
                }
                Output::Aggregates(_) => {}
            }
        }
        ran.output += outputting.elapsed();
        Ok(())
    }
}

/// Runs a query over the rows of `part`, adding to `output`, and sends the rows it outputs to
/// `sender`.
async fn run(
    mut part: Part,
    mut output: Output,
    sender: mpsc::Sender<(Batch, Ran)>,
) -> Result<(Output, Ran), EvaluationError> {
    let mut ran = Ran::default();
    loop {
        let merging = Instant::now();
        let full = matches!(output, Output::Rows { remaining: 0, .. });
        let more = !full && part.next_batch(SCAN_BATCH_ROWS);
        ran.merge += merging.elapsed();
        if more {
            output.run(&part, &mut ran)?;
        }
        if let Output::Rows { batches, .. } = &mut output {
            for batch in if more { batches.take_full() } else { batches.take() } {
                // This fails only once the query has been dropped, and this task with it.
                let _ = sender.send((batch, std::mem::take(&mut ran))).await;
            }
        }
        if !more {
            break;
        }
        // Lets other queries' tasks run in between.
        tokio::task::yield_now().await;
    }
    if let Output::Sorted { sorter, .. } = &mut output {
        let sorting = Instant::now();
        sorter.keep_first();
        ran.output += sorting.elapsed();
    }
    Ok((output, ran))
}

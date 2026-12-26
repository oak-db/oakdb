//! Calls with an `OVER`: `lag`, the values of earlier rows, and aggregates of them (see `rolling`),
//! for each row a part's filter lets through. `plan` works out what to gather for them.
//!
//! A part first runs its filter and gathers what's needed of the rows that pass as columns, one
//! after the other. A `lag` by 2 is then the same column read 2 rows earlier, so it's not copied:
//! only the flags that say where it's `NULL` are written, for the first rows of each partition.
//! The query's own compiled loop reads those columns as a batch of a columnar table's rows.
//!
//! The part's first rows need the last ones of the parts before. The parts share them, so they're in
//! memory once however many read them, and a batch ends where a `lag` goes on to the next part's.
//! Parts gather at once, and one with enough rows hands them on before it waits for earlier ones.

mod plan;
mod rolling;

use super::parts::SCAN_BATCH_ROWS;
use super::profile::Ran;
use crate::error::EvaluationError;
use crate::jit::layout::{self, Field, Place};
use crate::jit::{Batch, RowQuery, Rows};
use crate::storage::Part;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::oneshot;

pub(super) use plan::{Gather, GatherBuilder};
use rolling::{Rolling, Total};

/// The most rows a `lag` or a frame can go back: they're all in memory.
pub const MAX_ROWS: usize = 1_000_000;

/// What to gather of the rows, and how the query reads it.
pub(super) struct Window {
    /// Runs the `WHERE`, and outputs a value for each of `gathered`.
    pub query: Arc<RowQuery>,
    pub gathered: Vec<Gathered>,
    /// Each of the query's fields.
    pub fields: Vec<Source>,
    pub lags: Vec<Lag>,
    pub rollings: Vec<Rolling>,
}

/// A value gathered of each row.
#[derive(Clone, Copy)]
pub(super) struct Gathered {
    pub field: Field,
    pub nullable: bool,
    /// Whether later rows read it: a `lag`, an aggregate, or to know which partition a row is in.
    pub shared: bool,
}

/// Where a field of the query is: a gathered value, by its place in `Window::gathered`, a `lag`'s
/// by its place in `Window::lags`, value `value` of `Window::rollings[rolling]`, or its flag.
#[derive(Clone, Copy)]
pub(super) enum Source {
    Value(usize),
    Null(usize),
    Lag(usize),
    LagNull(usize),
    Rolled {
        rolling: usize,
        value: usize,
    },
    RolledNull {
        rolling: usize,
        value: usize,
    },
    /// The query doesn't read it.
    Unread,
}

#[derive(Clone)]
pub(super) struct Lag {
    /// Which of `Window::gathered` it gives.
    pub value: usize,
    pub offset: usize,
    /// Those that say which partition a row is in.
    pub partition: Vec<usize>,
}

/// A gathered value of each row, and whether it's `NULL`; no flags if it can't be.
#[derive(Default)]
struct Column {
    values: Vec<u8>,
    nulls: Vec<u8>,
    /// The text its strings point to.
    strings: Vec<Box<[u8]>>,
}

/// The rows a part gathered: a column for each of `Window::gathered`.
#[derive(Clone)]
struct Chunk {
    rows: usize,
    columns: Vec<Arc<Column>>,
}

// SAFETY: a column's pointers are to its own `strings`, which nothing writes.
unsafe impl Send for Column {}
// SAFETY: as above.
unsafe impl Sync for Column {}

/// What a part needs of the ones before it.
#[derive(Default)]
pub(super) struct Earlier {
    /// Their last rows, the earliest first: as many as its own reach, or a few more. They have only
    /// the columns that are `shared`.
    chunks: Vec<Chunk>,
    /// For each of `Window::rollings`, what `Rolling::carried` says.
    carried: Vec<Vec<u8>>,
}

/// A part's link with the parts next to it.
pub(super) struct Link {
    /// Where the rows of the parts before come from; `None` for the first part.
    pub before: Option<oneshot::Receiver<Earlier>>,
    pub after: oneshot::Sender<Earlier>,
}

/// The rows of a part, with the values of the calls with an `OVER`.
pub(super) struct Windowed {
    window: Arc<Window>,
    rows: Gathering,
    /// Each lag's flags, of the part's rows.
    nulls: Vec<Vec<u8>>,
    /// What each lag's rows before the table's first hold, for a batch; empty if there are none.
    missing: Vec<Vec<u8>>,
    /// The values of each of `Window::rollings`, of the part's rows.
    rolled: Vec<Vec<Column>>,
    /// No row's is set, for a batch.
    deleted: Vec<u8>,
    /// How many of the part's rows come before the next batch.
    next: usize,
    /// The last batch.
    pointers: Vec<*const u8>,
    len: usize,
}

// SAFETY: its pointers are to what it owns, and nothing else has them.
unsafe impl Send for Windowed {}
// SAFETY: as above; sharing them shares nothing that's written.
unsafe impl Sync for Windowed {}

/// The rows of a part after those it needs of earlier ones, numbered from the first.
struct Gathering {
    /// The part's own is the last.
    chunks: Vec<Chunk>,
    /// The number of each one's first row.
    starts: Vec<usize>,
}

impl Windowed {
    /// Gathers the rows of `part` that pass, then computes their values, once the rows before it are
    /// in.
    ///
    /// # Errors
    /// If computing a value fails.
    pub(super) async fn of(
        mut part: Part,
        window: Arc<Window>,
        link: Link,
        ran: &mut Ran,
    ) -> Result<Self, EvaluationError> {
        let own = gather(&mut part, &window, ran).await?;
        // The rows gathered hold their own text.
        drop(part);

        // The next part may not need to wait for the ones before this. Sending fails only if there's
        // none.
        let mut after = Some(link.after);
        let running = Instant::now();
        let alone = Gathering::of(vec![own.clone()]);
        let totals = window.rollings.iter().map(|rolling| rolling.total(&window, &alone));
        let totals = totals.collect::<Result<Vec<_>, _>>()?;
        if let Some(earlier) = window.earlier(&alone, &totals, None)?
            && let Some(after) = after.take()
        {
            let _ = after.send(earlier);
        }
        ran.run += running.elapsed();
        let mut before = match link.before {
            None => Earlier::default(),
            Some(before) => match before.await {
                Ok(earlier) => earlier,
                // The part before failed, so this one is about to be dropped.
                Err(_) => return std::future::pending().await,
            },
        };
        // The first part has nothing before it.
        before.carried.resize(window.rollings.len(), Vec::new());

        let lagging = Instant::now();
        let mut chunks = before.chunks;
        chunks.push(own);
        let rows = Gathering::of(chunks);
        if let Some(after) = after {
            let earlier = window.earlier(&rows, &totals, Some(&before.carried))?;
            let _ = after.send(earlier.expect("every row before is known"));
        }
        let nulls = window.lags.iter().map(|lag| lag.nulls(&window, &rows)).collect();
        let missing = window.lags.iter().map(|lag| {
            let any = rows.own_start() < lag.offset;
            let value = layout::no_value(window.gathered[lag.value].field);
            value.repeat(if any { SCAN_BATCH_ROWS.min(rows.own().rows) } else { 0 })
        });
        let missing = missing.collect();
        ran.merge += lagging.elapsed();
        let mut rolled = Vec::with_capacity(window.rollings.len());
        for (rolling, carried) in window.rollings.iter().zip(&before.carried) {
            let running = Instant::now();
            rolled.push(rolling.compute(&window, &rows, carried)?);
            ran.run += running.elapsed();
            tokio::task::yield_now().await;
        }
        Ok(Windowed {
            window,
            rows,
            nulls,
            missing,
            rolled,
            deleted: vec![0; SCAN_BATCH_ROWS],
            next: 0,
            pointers: Vec::new(),
            len: 0,
        })
    }

    /// Moves on to the next batch, of at most `SCAN_BATCH_ROWS` rows. Returns `false` once there are
    /// no more.
    pub(super) fn next_batch(&mut self) -> bool {
        let start = self.next;
        let Window { gathered, fields, lags, rollings, .. } = &*self.window;
        let (own, first) = (self.rows.own(), self.rows.own_start() + start);
        // It ends where a lag's rows go on to another chunk, as they aren't one array.
        let mut len = (own.rows - start).min(SCAN_BATCH_ROWS);
        let lagged: Vec<*const u8> = lags
            .iter()
            .zip(&self.missing)
            .map(|(lag, missing)| {
                let Some(row) = first.checked_sub(lag.offset) else {
                    len = len.min(lag.offset - first);
                    return missing.as_ptr();
                };
                let (chunk, row) = self.rows.find(row);
                len = len.min(chunk.rows - row);
                chunk.columns[lag.value].value(gathered[lag.value].field, row).as_ptr()
            })
            .collect();
        self.pointers.clear();
        self.pointers.push(self.deleted.as_ptr());
        self.pointers.extend(fields.iter().map(|&field| match field {
            Source::Value(i) => own.columns[i].value(gathered[i].field, start).as_ptr(),
            Source::Null(i) => own.columns[i].nulls[start..].as_ptr(),
            Source::Lag(k) => lagged[k],
            Source::LagNull(k) => self.nulls[k][start..].as_ptr(),
            Source::Rolled { rolling, value } => {
                let field = rollings[rolling].values[value];
                self.rolled[rolling][value].value(field, start).as_ptr()
            }
            Source::RolledNull { rolling, value } => {
                self.rolled[rolling][value].nulls[start..].as_ptr()
            }
            Source::Unread => std::ptr::null(),
        }));
        self.len = len;
        self.next += len;
        len > 0
    }

    /// The batch the last `next_batch` moved on to.
    pub(super) fn batch(&self) -> Batch<'_> {
        Batch::Columns { pointers: &self.pointers, len: self.len }
    }
}

/// Gathers the rows of `part` that pass.
///
/// # Errors
/// If computing a value fails.
async fn gather(part: &mut Part, window: &Window, ran: &mut Ran) -> Result<Chunk, EvaluationError> {
    let mut columns: Vec<Column> = window.gathered.iter().map(|_| Column::default()).collect();
    let mut query = Rows::new(Arc::clone(&window.query));
    let mut rows = 0;
    loop {
        let merging = Instant::now();
        let more = part.next_batch(SCAN_BATCH_ROWS);
        ran.merge += merging.elapsed();
        if !more {
            break;
        }
        let (batch, scanned) = part.batch();
        ran.scanned += scanned;
        let running = Instant::now();
        // SAFETY: the batch is of the tables' rows, which the query was compiled to read.
        rows += unsafe { query.run(batch) }?;
        ran.run += running.elapsed();
        let gathering = Instant::now();
        for (i, (column, gathered)) in columns.iter_mut().zip(&window.gathered).enumerate() {
            let start = column.values.len();
            // SAFETY: the batch is alive, and the query hasn't run again.
            unsafe { query.append_value(i, gathered.field, &mut column.values) };
            if gathered.nullable {
                query.append_nulls(i, &mut column.nulls);
            }
            if gathered.field.place == Place::Referenced {
                // SAFETY: as above.
                let text = unsafe { layout::copy_strings(&mut column.values[start..]) };
                column.strings.push(text);
            }
        }
        ran.merge += gathering.elapsed();
        // Lets other queries' tasks run in between.
        tokio::task::yield_now().await;
    }
    Ok(Chunk { rows, columns: columns.into_iter().map(Arc::new).collect() })
}

impl Window {
    /// What a part after `rows` needs of them. `totals` is each of `rollings`' `total`, and `carried`
    /// what they carried from the parts before, or `None` if `rows` are only the part's own: then this
    /// is `None` too if it needs any before them.
    ///
    /// # Errors
    /// If merging what the parts come to fails.
    fn earlier(
        &self,
        rows: &Gathering,
        totals: &[Option<Total>],
        carried: Option<&[Vec<u8>]>,
    ) -> Result<Option<Earlier>, EvaluationError> {
        // They may reach rows before all of these, unless there are none.
        let reached = |first: Option<usize>| first.or(carried.map(|_| 0));
        let mut first = rows.end();
        for lag in &self.lags {
            let Some(row) = reached(rows.end().checked_sub(lag.offset)) else { return Ok(None) };
            first = first.min(row);
        }
        let mut totalled = Vec::with_capacity(self.rollings.len());
        for (k, (rolling, own)) in self.rollings.iter().zip(totals).enumerate() {
            let Some(row) = reached(rolling.reaches(self, rows)) else { return Ok(None) };
            first = first.min(row);
            let before = carried.map(|carried| &carried[k][..]);
            let Some(total) = rolling.carried(self, rows, own.as_ref(), before)? else {
                return Ok(None);
            };
            totalled.push(total);
        }
        let ends = rows.starts.iter().skip(1).copied().chain([rows.end()]);
        let chunks = rows.chunks.iter().zip(ends);
        let chunks = chunks.filter(|&(chunk, end)| chunk.rows > 0 && end > first);
        let chunks = chunks.map(|(chunk, _)| self.shared(chunk)).collect();
        Ok(Some(Earlier { chunks, carried: totalled }))
    }

    /// `chunk` with only the columns that later rows read.
    fn shared(&self, chunk: &Chunk) -> Chunk {
        let columns = chunk.columns.iter().zip(&self.gathered);
        let columns =
            columns.map(
                |(column, gathered)| {
                    if gathered.shared { Arc::clone(column) } else { Arc::default() }
                },
            );
        Chunk { rows: chunk.rows, columns: columns.collect() }
    }
}

impl Column {
    /// The value of `row`, a `field`, and of those after it.
    fn value(&self, field: Field, row: usize) -> &[u8] {
        &self.values[row * layout::field_size(field)..]
    }
}

impl Gathering {
    /// The rows of `chunks`, of which the last is the part's own.
    fn of(chunks: Vec<Chunk>) -> Self {
        let mut rows = 0;
        let starts = chunks.iter().map(|chunk| {
            rows += chunk.rows;
            rows - chunk.rows
        });
        Gathering { starts: starts.collect(), chunks }
    }

    fn own(&self) -> &Chunk {
        self.chunks.last().expect("the part's own")
    }

    /// The number of the part's first row.
    fn own_start(&self) -> usize {
        *self.starts.last().expect("the part's own")
    }

    /// The number after the last row's.
    fn end(&self) -> usize {
        self.own_start() + self.own().rows
    }

    /// The first row, from `from`, of the partition of `row`, which `columns`, of `gathered`, say.
    fn partition_start(
        &self,
        gathered: &[Gathered],
        columns: &[usize],
        from: usize,
        row: usize,
    ) -> usize {
        rolling::first_where(from, row, |r| self.same(gathered, columns, r, row))
    }

    /// The first row, up to `end`, of the partition after that of `row`. They're in order, so it looks
    /// 1, 2, 4... rows ahead, then halves back.
    fn partition_end(
        &self,
        gathered: &[Gathered],
        columns: &[usize],
        row: usize,
        end: usize,
    ) -> usize {
        let same = |r| self.same(gathered, columns, row, r);
        let (mut last, mut step) = (row, 1);
        while last + step < end && same(last + step) {
            last += step;
            step *= 2;
        }
        rolling::first_where(last + 1, end.min(last + step), |r| !same(r))
    }

    /// The chunk that `row` is in, and its place there.
    fn find(&self, row: usize) -> (&Chunk, usize) {
        let i = self.starts.partition_point(|&start| start <= row) - 1;
        (&self.chunks[i], row - self.starts[i])
    }

    /// Whether rows `a` and `b` have the same values of `columns`, of `gathered`.
    fn same(&self, gathered: &[Gathered], columns: &[usize], a: usize, b: usize) -> bool {
        let (a, b) = (self.find(a), self.find(b));
        columns.iter().all(|&i| {
            let field = gathered[i].field;
            let size = layout::field_size(field);
            let [a, b] = [a, b].map(|(chunk, row)| &chunk.columns[i].value(field, row)[..size]);
            // SAFETY: the columns hold their strings' text.
            a == b
                || field.place == Place::Referenced
                    && unsafe { layout::read_ref(field, a) == layout::read_ref(field, b) }
        })
    }
}

impl Lag {
    /// Whether it's `NULL` for each of the part's own rows, of `rows`.
    fn nulls(&self, window: &Window, rows: &Gathering) -> Vec<u8> {
        let (first, end) = (rows.own_start(), rows.end());
        let mut nulls = vec![0; end - first];
        if window.gathered[self.value].nullable {
            let mut row = first.max(self.offset);
            while row < end {
                let (chunk, from) = rows.find(row - self.offset);
                let len = (chunk.rows - from).min(end - row);
                let of_value = &chunk.columns[self.value].nulls[from..][..len];
                nulls[row - first..][..len].copy_from_slice(of_value);
                row += len;
            }
        }
        // Each partition's first rows have none as far back.
        let mut start = first.saturating_sub(self.offset);
        while start < end {
            for row in start.max(first)..end.min(start + self.offset) {
                nulls[row - first] = 1;
            }
            start = rows.partition_end(&window.gathered, &self.partition, start, end);
        }
        nulls
    }
}

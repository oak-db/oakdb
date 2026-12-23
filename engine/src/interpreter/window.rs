//! `lag`: the values of earlier rows, for each row a part's filter lets through.
//!
//! A part first runs its filter and gathers what's needed of the rows that pass as columns, one
//! after the other. A `lag` by 2 is then the same column read 2 rows earlier, so it's not copied:
//! only the flags that say where it's `NULL` are written, for the first rows of each partition.
//! The query's own compiled loop reads those columns as a batch of a columnar table's rows.
//!
//! The part's first rows need the last ones of the parts before. The parts share them, so they're in
//! memory once however many read them, and a batch ends where a `lag` goes on to the next part's.
//! Parts gather at once, and one with enough rows hands them on before it waits for earlier ones.

use super::profile::Ran;
use super::select::SCAN_BATCH_ROWS;
use crate::error::EvaluationError;
use crate::jit::layout::{self, Field, Place};
use crate::jit::{Batch, RowQuery, Rows};
use crate::storage::Part;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::oneshot;

/// The most rows a `lag` can go back: they're all in memory.
pub(super) const MAX_OFFSET: usize = 1_000_000;

/// What to gather of the rows, and how the query reads it.
pub(super) struct Window {
    /// Runs the `WHERE`, and outputs a value for each of `gathered`.
    pub query: Arc<RowQuery>,
    pub gathered: Vec<Gathered>,
    /// Each of the query's fields.
    pub fields: Vec<Source>,
    pub lags: Vec<Lag>,
    /// The most rows any of `lags` goes back.
    pub most: usize,
}

/// A value gathered of each row.
#[derive(Clone, Copy)]
pub(super) struct Gathered {
    pub field: Field,
    pub nullable: bool,
    /// Whether later rows read it: a `lag`, or to know which partition a row is in.
    pub shared: bool,
}

/// Where a field of the query is: a gathered value, by its place in `Window::gathered`, a `lag`'s
/// by its place in `Window::lags`, or either's flag.
#[derive(Clone, Copy)]
pub(super) enum Source {
    Value(usize),
    Null(usize),
    Lag(usize),
    LagNull(usize),
    /// The query doesn't read it.
    Unread,
}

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

/// The rows gathered before a part, the earliest first: `Window::most` of them or a few more, unless
/// there aren't as many. They have only the columns that are `shared`.
#[derive(Default)]
pub(super) struct Earlier(Vec<Chunk>);

/// A part's link with the parts next to it.
pub(super) struct Link {
    /// Where the rows of the parts before come from; `None` for the first part.
    pub before: Option<oneshot::Receiver<Earlier>>,
    pub after: oneshot::Sender<Earlier>,
}

/// The rows of a part, with their lagged values.
pub(super) struct Windowed {
    window: Arc<Window>,
    rows: Gathering,
    /// Each lag's flags, of the part's rows.
    nulls: Vec<Vec<u8>>,
    /// What each lag's rows before the table's first hold, for a batch; empty if there are none.
    missing: Vec<Vec<u8>>,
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
    /// Gathers the rows of `part` that pass, then lags them, once the rows before it are in.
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
        if own.rows >= window.most
            && let Some(after) = after.take()
        {
            let _ = after.send(window.earlier(&[], &own));
        }
        let mut chunks = match link.before {
            None => Vec::new(),
            Some(before) => match before.await {
                Ok(Earlier(chunks)) => chunks,
                // The part before failed, so this one is about to be dropped.
                Err(_) => return std::future::pending().await,
            },
        };
        if let Some(after) = after {
            let _ = after.send(window.earlier(&chunks, &own));
        }

        let lagging = Instant::now();
        chunks.push(own);
        let rows = Gathering::of(chunks);
        let nulls = window.lags.iter().map(|lag| lag.nulls(&window, &rows)).collect();
        let missing = window.lags.iter().map(|lag| {
            let any = rows.own_start() < lag.offset;
            let value = layout::no_value(window.gathered[lag.value].field);
            value.repeat(if any { SCAN_BATCH_ROWS.min(rows.own().rows) } else { 0 })
        });
        let missing = missing.collect();
        ran.merge += lagging.elapsed();
        Ok(Windowed {
            window,
            rows,
            nulls,
            missing,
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
        let Window { gathered, fields, lags, .. } = &*self.window;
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
    /// The rows a part after `own` needs, of it and of `before`, the ones before it.
    fn earlier(&self, before: &[Chunk], own: &Chunk) -> Earlier {
        let columns = own.columns.iter().zip(&self.gathered);
        let shared = columns.map(
            |(column, gathered)| {
                if gathered.shared { Arc::clone(column) } else { Arc::default() }
            },
        );
        let own = Chunk { rows: own.rows, columns: shared.collect() };
        let mut rows = 0;
        let mut chunks: Vec<Chunk> = Vec::new();
        for chunk in std::iter::once(&own).chain(before.iter().rev()) {
            if rows >= self.most {
                break;
            }
            rows += chunk.rows;
            if chunk.rows > 0 {
                chunks.push(chunk.clone());
            }
        }
        chunks.reverse();
        Earlier(chunks)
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
        let (first, end) = (rows.own_start(), rows.own_start() + rows.own().rows);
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
            // The first row of the next one: they're in order, so look 1, 2, 4... rows ahead, then
            // halve back.
            let same = |row| rows.same(&window.gathered, &self.partition, start, row);
            let (mut last, mut step) = (start, 1);
            while last + step < end && same(last + step) {
                last += step;
                step *= 2;
            }
            let mut other = end.min(last + step);
            while other - last > 1 {
                let middle = last.midpoint(other);
                if same(middle) {
                    last = middle;
                } else {
                    other = middle;
                }
            }
            start = other;
        }
        nulls
    }
}

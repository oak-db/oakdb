//! `lag`: the values of earlier rows, for each row a part's filter lets through.
//!
//! A part first runs its filter and gathers what's needed of the rows that pass as columns, one
//! after the other. A `lag` by 2 is then the same column read 2 rows earlier, so it's not copied:
//! only the flags that say where it's `NULL` are written, for the first rows of each partition.
//! The query's own compiled loop reads those columns as a batch of a columnar table's rows.
//!
//! The part's first rows need the last ones of the part before, its `Tail`. Parts gather at once,
//! and a part with enough rows sends its tail before it waits for the other's.

use super::profile::Ran;
use super::select::SCAN_BATCH_ROWS;
use crate::error::EvaluationError;
use crate::jit::layout::{self, Field, Place};
use crate::jit::{Batch, RowQuery, Rows};
use crate::storage::Part;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::oneshot;

/// The most rows a `lag` can go back: a part keeps as many of the ones before it.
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
    /// Whether it's a string the loop computes, which lasts only until its next batch.
    pub computed: bool,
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
}

/// The last rows gathered before a part: `Window::most` of them, but the first ones hold nothing if
/// there aren't as many.
pub(super) struct Tail {
    columns: Vec<Column>,
    /// How many hold a row.
    rows: usize,
    /// The text its strings point to.
    strings: Vec<Box<[u8]>>,
}

/// A part's link with the parts next to it.
pub(super) struct Link {
    /// Where the tail of the part before comes from; `None` for the first part.
    pub before: Option<oneshot::Receiver<Tail>>,
    pub after: oneshot::Sender<Tail>,
}

/// The rows of a part, with their lagged values.
pub(super) struct Windowed {
    window: Arc<Window>,
    /// Holds the text that referenced strings point to.
    _part: Part,
    /// Each of `Window::gathered`: `Window::most` rows of the parts before, then the part's.
    columns: Vec<Column>,
    /// The text of those from the part before, and of computed ones.
    _strings: Vec<Box<[u8]>>,
    /// Each lag's flags, of the part's rows.
    nulls: Vec<Vec<u8>>,
    /// No row's is set, for a batch.
    deleted: Vec<u8>,
    /// How many rows the part has, and how many come before the next batch.
    rows: usize,
    next: usize,
    /// The last batch.
    pointers: Vec<*const u8>,
    len: usize,
}

// SAFETY: its pointers are to what it owns, and nothing else has them.
unsafe impl Send for Windowed {}
// SAFETY: as above; sharing them shares nothing that's written.
unsafe impl Sync for Windowed {}

impl Windowed {
    /// Gathers the rows of `part` that pass, then lags them, once the tail of the part before is in.
    ///
    /// # Errors
    /// If computing a value fails.
    pub(super) async fn of(
        mut part: Part,
        window: Arc<Window>,
        link: Link,
        ran: &mut Ran,
    ) -> Result<Self, EvaluationError> {
        let most = window.most;
        let empty = |gathered: &Gathered| Column {
            values: layout::no_value(gathered.field).repeat(most),
            nulls: vec![0; if gathered.nullable { most } else { 0 }],
        };
        let mut columns: Vec<Column> = window.gathered.iter().map(empty).collect();
        let mut strings = Vec::new();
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
                if gathered.computed {
                    // SAFETY: as above.
                    strings.push(unsafe { layout::copy_strings(&mut column.values[start..]) });
                }
            }
            ran.merge += gathering.elapsed();
            // Lets other queries' tasks run in between.
            tokio::task::yield_now().await;
        }

        // The next part may not need to wait for the one before this.
        let mut after = Some(link.after);
        if rows >= most {
            send_tail(&mut after, &window, &columns, rows, rows);
        }
        let mut real = 0;
        if let Some(before) = link.before {
            let Ok(before) = before.await else {
                // The part before failed, so this one is about to be dropped.
                return std::future::pending().await;
            };
            for (column, tail) in columns.iter_mut().zip(&before.columns) {
                column.values[..tail.values.len()].copy_from_slice(&tail.values);
                column.nulls[..tail.nulls.len()].copy_from_slice(&tail.nulls);
            }
            strings.extend(before.strings);
            real = before.rows;
        }
        send_tail(&mut after, &window, &columns, rows, real + rows);

        let lagging = Instant::now();
        let nulls = window.lags.iter().map(|lag| lag.nulls(&window, &columns, real, rows));
        let nulls = nulls.collect();
        ran.merge += lagging.elapsed();
        Ok(Windowed {
            window,
            _part: part,
            columns,
            _strings: strings,
            nulls,
            deleted: vec![0; SCAN_BATCH_ROWS],
            rows,
            next: 0,
            pointers: Vec::new(),
            len: 0,
        })
    }

    /// Moves on to the next batch, of at most `SCAN_BATCH_ROWS` rows. Returns `false` once there are
    /// no more.
    pub(super) fn next_batch(&mut self) -> bool {
        let start = self.next;
        self.len = (self.rows - start).min(SCAN_BATCH_ROWS);
        self.next += self.len;
        let Window { gathered, fields, lags, most, .. } = &*self.window;
        // Gathered value `i` of the row `back` rows before the batch's first.
        let value = |i: usize, back: usize| {
            let at = (most + start - back) * layout::field_size(gathered[i].field);
            self.columns[i].values[at..].as_ptr()
        };
        self.pointers.clear();
        self.pointers.push(self.deleted.as_ptr());
        self.pointers.extend(fields.iter().map(|&field| match field {
            Source::Value(i) => value(i, 0),
            Source::Null(i) => self.columns[i].nulls[most + start..].as_ptr(),
            Source::Lag(k) => value(lags[k].value, lags[k].offset),
            Source::LagNull(k) => self.nulls[k][start..].as_ptr(),
            Source::Unread => std::ptr::null(),
        }));
        self.len > 0
    }

    /// The batch the last `next_batch` moved on to.
    pub(super) fn batch(&self) -> Batch<'_> {
        Batch::Columns { pointers: &self.pointers, len: self.len }
    }
}

/// Sends the tail of `columns`, which end with a part's `rows`, unless it has been: `after` is then
/// `None`. The last `real` of all their rows hold one.
fn send_tail(
    after: &mut Option<oneshot::Sender<Tail>>,
    window: &Window,
    columns: &[Column],
    rows: usize,
    real: usize,
) {
    let Some(after) = after.take() else { return };
    let mut strings = Vec::new();
    let last = |(column, gathered): (&Column, &Gathered)| {
        let mut values = column.values[rows * layout::field_size(gathered.field)..].to_vec();
        if gathered.field.place == Place::Referenced {
            // SAFETY: the part, or its `strings`, holds the text.
            strings.push(unsafe { layout::copy_strings(&mut values) });
        }
        let nulls = if gathered.nullable { column.nulls[rows..].to_vec() } else { Vec::new() };
        Column { values, nulls }
    };
    let columns = columns.iter().zip(&window.gathered).map(last).collect();
    // This fails only if there's no part after.
    let _ = after.send(Tail { columns, rows: real.min(window.most), strings });
}

impl Lag {
    /// Whether it's `NULL` for each of a part's `rows`, which `columns` end with, after `real` rows
    /// of the parts before.
    fn nulls(&self, window: &Window, columns: &[Column], real: usize, rows: usize) -> Vec<u8> {
        let Window { gathered, most, .. } = window;
        let of_value = &columns[self.value].nulls;
        let mut nulls = if gathered[self.value].nullable {
            of_value[most - self.offset..][..rows].to_vec()
        } else {
            vec![0; rows]
        };
        let is_same = |a: usize, b: usize| {
            self.partition.iter().all(|&i| {
                let field = gathered[i].field;
                let size = layout::field_size(field);
                let bytes = |row: usize| &columns[i].values[row * size..][..size];
                // SAFETY: the strings' text is held as long as the columns.
                bytes(a) == bytes(b)
                    || field.place == Place::Referenced
                        && unsafe {
                            layout::read_ref(field, bytes(a)) == layout::read_ref(field, bytes(b))
                        }
            })
        };
        // Each partition's first rows have none as far back.
        let end = most + rows;
        let mut start = most - real;
        while start < end {
            for row in start.max(*most)..end.min(start + self.offset) {
                nulls[row - most] = 1;
            }
            // The first row of the next one: they're in order, so look 1, 2, 4... rows ahead, then
            // halve back.
            let (mut same, mut step) = (start, 1);
            while same + step < end && is_same(start, same + step) {
                same += step;
                step *= 2;
            }
            let mut other = end.min(same + step);
            while other - same > 1 {
                let middle = same.midpoint(other);
                if is_same(start, middle) {
                    same = middle;
                } else {
                    other = middle;
                }
            }
            start = other;
        }
        nulls
    }
}

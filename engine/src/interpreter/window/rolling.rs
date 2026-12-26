//! Aggregates with an `OVER`: of the rows from the start of a frame to each one. Here is where each
//! row's frame starts; `jit::rolling` computes the values.
//!
//! A part needs the rows before it that its first frames reach, as for a `lag`. A frame that starts
//! where the partition does may reach them all, so for those, a part hands the next one only what its
//! last partition comes to so far. It works that out before the ones before are done, then merges
//! what they came to, if they were of the same partition.

use super::{Column, Gathering, MAX_ROWS, Window};
use crate::error::EvaluationError;
use crate::jit::arena::Arena;
use crate::jit::{RollingQuery, Split};
use language::value::ValueRef;
use std::iter;
use std::ops::Range;
use std::sync::Arc;
use storage::layout::{self, Field, Place};

/// Aggregates of the same frames.
pub(in crate::interpreter) struct Rolling {
    pub query: Arc<RollingQuery>,
    pub frame: Frame,
    /// Which of `Window::gathered` say which partition a row is in.
    pub partition: Vec<usize>,
    /// The field of each of the query's values.
    pub values: Vec<Field>,
}

/// As `typed::Frame`, of the values gathered.
#[derive(Clone, Copy, PartialEq)]
pub(in crate::interpreter) enum Frame {
    Partition,
    Rows(usize),
    Range { order: usize, length: u64 },
}

/// What the rows of a partition come to so far.
pub(super) struct Total {
    /// Whether every row is of that partition, so it may go on from the part before.
    whole: bool,
    state: Vec<u8>,
}

impl Rolling {
    /// What `rows`' last partition comes to, of the part's own; `None` if it has none, or the frames
    /// don't start where partitions do.
    ///
    /// # Errors
    /// If computing a value fails.
    pub(super) fn total(
        &self,
        window: &Window,
        rows: &Gathering,
    ) -> Result<Option<Total>, EvaluationError> {
        let (first, end) = (rows.own_start(), rows.end());
        if self.frame != Frame::Partition || first == end {
            return Ok(None);
        }
        let start = rows.partition_start(&window.gathered, &self.partition, first, end - 1);
        let mut state = self.query.start();
        let columns = pointers(&rows.own().columns);
        // SAFETY: the query was compiled to read the values gathered.
        unsafe {
            self.query.add(
                &columns,
                start - first..end - first,
                &mut state,
                &mut Arena::default(),
            )?;
        }
        Ok(Some(Total { whole: start == first, state }))
    }

    /// What the last partition of `rows` comes to, for the next part. `own` is its `total`, and
    /// `before` what the parts before came to, empty if there are none, or `None` if that isn't known
    /// yet. Then this is `None` too if it depends on it.
    ///
    /// # Errors
    /// If merging them fails.
    pub(super) fn carried(
        &self,
        window: &Window,
        rows: &Gathering,
        own: Option<&Total>,
        before: Option<&[u8]>,
    ) -> Result<Option<Vec<u8>>, EvaluationError> {
        if self.frame != Frame::Partition {
            return Ok(Some(Vec::new()));
        }
        let Some(own) = own else {
            return Ok(before.map(<[u8]>::to_vec));
        };
        if !own.whole {
            return Ok(Some(own.state.clone()));
        }
        let Some(before) = before else {
            return Ok(None);
        };
        if !self.goes_on(window, rows) {
            return Ok(Some(own.state.clone()));
        }
        let mut state = before.to_vec();
        self.query.merge(&mut state, &own.state, &mut Arena::default())?;
        Ok(Some(state))
    }

    /// Whether the part's first own row is of the same partition as the one before it.
    fn goes_on(&self, window: &Window, rows: &Gathering) -> bool {
        let first = rows.own_start();
        first > 0 && rows.same(&window.gathered, &self.partition, first - 1, first)
    }

    /// Each value of each of the part's own rows, of `rows`. `before` is what the parts before came
    /// to (see `carried`).
    ///
    /// # Errors
    /// If computing a value fails, or a frame has too many rows.
    pub(super) fn compute(
        &self,
        window: &Window,
        rows: &Gathering,
        before: &[u8],
    ) -> Result<Vec<Column>, EvaluationError> {
        let (first, end) = (rows.own_start(), rows.end());
        let mut results: Vec<Column> = self
            .values
            .iter()
            .map(|&field| Column {
                values: layout::no_value(field).repeat(end - first),
                nulls: vec![1; end - first],
                strings: Vec::new(),
            })
            .collect();
        if first == end {
            return Ok(results);
        }
        let out: Vec<*mut u8> = results
            .iter_mut()
            .flat_map(|column| [column.values.as_mut_ptr(), column.nulls.as_mut_ptr()])
            .collect();
        let starts = self.starts(window, rows)?;
        let columns = pointers(&rows.own().columns);
        let mut arena = Arena::default();
        let mut suffixes = Vec::new();
        let mut forward = self.query.start();

        let mut row = first;
        let mut split = first;
        // The first partition's rows before are in what it carried.
        let mut carried = self.frame == Frame::Partition && self.goes_on(window, rows);
        if carried {
            forward.copy_from_slice(before);
            split = to_usize(starts[0]);
        }
        while row < end {
            if !std::mem::take(&mut carried) {
                split = row;
                forward.fill(0);
                self.suffixes(rows, to_usize(starts[row - first])..row, &mut suffixes, &mut arena)?;
            }
            let mut split = Split { row: split as u64, suffixes: &suffixes, forward: &mut forward };
            // SAFETY: the query was compiled to read the values gathered. The first row's frame starts
            // at the split, or in the suffixes, which go back to it.
            let next = unsafe {
                self.query.roll(
                    &columns,
                    row - first..end - first,
                    &starts,
                    &mut split,
                    &out,
                    &mut arena,
                )
            }?;
            row = first + next;
        }
        for (column, field) in results.iter_mut().zip(&self.values) {
            if field.place == Place::Referenced {
                // SAFETY: they point to the arena, or nowhere if there's no value.
                column.strings.push(unsafe { layout::copy_strings(&mut column.values) });
            }
        }
        Ok(results)
    }

    /// Computes the state of each of `of`, some of `rows`, and those after it, up to the last.
    fn suffixes(
        &self,
        rows: &Gathering,
        of: Range<usize>,
        suffixes: &mut Vec<u8>,
        arena: &mut Arena,
    ) -> Result<(), EvaluationError> {
        let size = self.query.state_size();
        suffixes.resize(of.len() * size, 0);
        let mut end = of.end;
        while end > of.start {
            let (chunk, last) = rows.find(end - 1);
            let start = of.start.max(end - 1 - last);
            let (out, later) =
                suffixes[(start - of.start) * size..].split_at_mut((end - start) * size);
            let later = (!later.is_empty()).then_some(&*later);
            let columns = pointers(&chunk.columns);
            // SAFETY: the query was compiled to read the values gathered, and those it reads are
            // shared.
            unsafe {
                self.query.suffixes(&columns, last + 1 - (end - start)..last + 1, later, out, arena)
            }?;
            end = start;
        }
        Ok(())
    }

    /// The number of the first row of the frame of each of the part's own rows, of `rows`.
    ///
    /// # Errors
    /// If a frame has too many rows to be in memory.
    fn starts(&self, window: &Window, rows: &Gathering) -> Result<Vec<u64>, EvaluationError> {
        let (first, end) = (rows.own_start(), rows.end());
        let mut starts = Vec::with_capacity(end - first);
        let mut row = first;
        let mut partition = rows.partition_start(&window.gathered, &self.partition, 0, first);
        while row < end {
            let next = rows.partition_end(&window.gathered, &self.partition, row, end);
            match self.frame {
                Frame::Partition => starts.extend(iter::repeat_n(partition as u64, next - row)),
                Frame::Rows(before) => {
                    starts.extend(
                        (row..next).map(|r| partition.max(r.saturating_sub(before)) as u64),
                    );
                }
                Frame::Range { order, length } => {
                    let start = range_start(window, rows, order, length, partition, row);
                    range_starts(window, rows, order, length, start, row..next, &mut starts)?;
                }
            }
            (row, partition) = (next, next);
        }
        Ok(starts)
    }

    /// The number of the first of `rows` that the frames of a part after them can reach; `None` if
    /// they may reach ones before.
    pub(super) fn reaches(&self, window: &Window, rows: &Gathering) -> Option<usize> {
        let end = rows.end();
        match self.frame {
            // Only to know whether the partition goes on.
            Frame::Partition => end.checked_sub(1),
            Frame::Rows(before) => end.checked_sub(before),
            Frame::Range { order, length } => {
                let last = end.checked_sub(1)?;
                let partition = rows.partition_start(&window.gathered, &self.partition, 0, last);
                let start = range_start(window, rows, order, length, partition, last);
                (start > 0).then_some(start)
            }
        }
    }
}

/// The first of `rows` from `partition` to `row` whose `order` is at most `length` less than `row`'s.
fn range_start(
    window: &Window,
    rows: &Gathering,
    order: usize,
    length: u64,
    partition: usize,
    row: usize,
) -> usize {
    let least = rows.integer(window, order, row) - i128::from(length);
    first_where(partition, row, |r| rows.integer(window, order, r) >= least)
}

/// Adds to `starts` the first row of the frame of each of `own`, rows of one partition: the first
/// whose `order` is at most `length` less than its own. `start` is the first one's.
///
/// # Errors
/// If a frame has too many rows to be in memory.
fn range_starts(
    window: &Window,
    rows: &Gathering,
    order: usize,
    length: u64,
    mut start: usize,
    own: Range<usize>,
    starts: &mut Vec<u64>,
) -> Result<(), EvaluationError> {
    for row in own {
        let least = rows.integer(window, order, row) - i128::from(length);
        while rows.integer(window, order, start) < least {
            start += 1;
        }
        if row - start > MAX_ROWS {
            return Err(EvaluationError::FrameTooLong);
        }
        starts.push(start as u64);
    }
    Ok(())
}

/// The first of `from..to` that `holds`, as every one after it does; `to` if there's none.
pub(super) fn first_where(from: usize, to: usize, holds: impl Fn(usize) -> bool) -> usize {
    let (mut from, mut to) = (from, to);
    while from < to {
        let middle = from.midpoint(to);
        if holds(middle) {
            to = middle;
        } else {
            from = middle + 1;
        }
    }
    from
}

impl Gathering {
    /// The number of `row`, a time, a duration or an integer in column `i`.
    fn integer(&self, window: &Window, i: usize, row: usize) -> i128 {
        let field = window.gathered[i].field;
        let (chunk, row) = self.find(row);
        // SAFETY: it's a value of the field, and not a string.
        match unsafe { layout::read_ref(field, chunk.columns[i].value(field, row)) } {
            ValueRef::I8(n) => n.into(),
            ValueRef::I16(n) => n.into(),
            ValueRef::I32(n) => n.into(),
            ValueRef::I64(n) | ValueRef::Duration(n) => n.into(),
            ValueRef::U8(n) => n.into(),
            ValueRef::U16(n) => n.into(),
            ValueRef::U32(n) => n.into(),
            ValueRef::U64(n) | ValueRef::Time { time: n, .. } => n.into(),
            _ => unreachable!("check passed only a RANGE of these"),
        }
    }
}

/// Where a `RollingQuery` reads `columns`: each one's values, then each one's flags.
fn pointers(columns: &[Arc<Column>]) -> Vec<*const u8> {
    let values = columns.iter().map(|column| column.values.as_ptr());
    values.chain(columns.iter().map(|column| column.nulls.as_ptr())).collect()
}

fn to_usize(row: u64) -> usize {
    usize::try_from(row).expect("a row in memory")
}

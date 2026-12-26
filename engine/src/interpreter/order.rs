//! Sorting a result's rows, for an `ORDER BY`.
//!
//! A scan returns rows in key order, so sorting any other way means holding them all. They're held
//! in a `Batch`, column by column, with their sort keys beside them.

use super::output::ResultColumn;
use super::output::{Batch, Batches};
use language::value::{Value, ValueRef};
use std::cmp::Ordering;

/// With a small `LIMIT`, how many rows to hold before dropping those past it.
const MIN_ROWS_HELD: usize = 4096;

/// A result's rows, to send sorted once they're all in.
pub(super) struct Sorter {
    /// Whether each value sorted by goes largest first.
    descending: Vec<bool>,
    /// The most rows the result may have: the first ones, sorted.
    limit: usize,
    /// Each row's values to sort by, one row's after the other.
    keys: Vec<Option<Value>>,
    rows: Batch,
}

impl Sorter {
    /// A sorter of rows of `columns`, by `descending.len()` keys, keeping at most `limit` rows.
    pub fn new(descending: Vec<bool>, limit: usize, columns: &[ResultColumn]) -> Self {
        Sorter { descending, limit, keys: Vec::new(), rows: Batch::new(columns) }
    }

    /// How many columns its rows have.
    pub fn columns(&self) -> usize {
        self.rows.width()
    }

    /// Adds a row of `values`, as `Batch::push` takes them, to sort by `keys`: one per value sorted
    /// by.
    pub fn push<'a>(
        &mut self,
        keys: impl IntoIterator<Item = Option<Value>>,
        values: impl IntoIterator<Item = Option<ValueRef<'a>>>,
    ) {
        self.keys.extend(keys);
        debug_assert_eq!(
            self.keys.len(),
            (self.rows.len() + 1) * self.descending.len(),
            "a key per value sorted by"
        );
        self.rows.push(values);
        // Dropping the rest only once there's twice the limit keeps the sorting to a constant
        // number of times per row.
        if self.rows.len() >= self.limit.saturating_mul(2).max(MIN_ROWS_HELD) {
            self.keep_first();
        }
    }

    /// Adds the rows of `later`, which tie after these.
    pub fn append(&mut self, mut later: Sorter) {
        self.keys.append(&mut later.keys);
        self.rows.append(later.rows);
        if self.rows.len() >= self.limit.saturating_mul(2).max(MIN_ROWS_HELD) {
            self.keep_first();
        }
    }

    /// The result's rows, sorted, up to the limit.
    fn into_sorted(mut self) -> Batch {
        self.keep_first();
        self.rows
    }

    /// Adds the rows to `batches`, sorted, up to the limit.
    pub fn push_into(self, batches: &mut Batches) {
        let rows = self.into_sorted();
        for row in 0..rows.len() {
            batches.push_row_of(&rows, row);
        }
    }

    /// The result's rows, sorted, up to the limit: each the index in `rows` of one. Rows that tie
    /// stay in the order they were added.
    fn order(&self) -> Vec<usize> {
        let width = self.descending.len();
        let keys = |row: usize| &self.keys[row * width..(row + 1) * width];
        let mut rows: Vec<usize> = (0..self.rows.len()).collect();
        // Takes rows sorted in stretches, as parts of a scan are, for little more than merging them.
        rows.sort_by(|&a, &b| self.compare(keys(a), keys(b)));
        rows.truncate(self.limit);
        rows
    }

    /// Drops the rows past the limit, which can't be in the result whatever is added. Those left
    /// are held sorted, so ones that tie with rows added later still come first.
    pub fn keep_first(&mut self) {
        let width = self.descending.len();
        let order = self.order();
        let mut keys = Vec::with_capacity(order.len() * width);
        let mut rows = self.rows.like();
        for row in order {
            keys.extend(self.keys[row * width..(row + 1) * width].iter_mut().map(Option::take));
            rows.push_row_of(&self.rows, row);
        }
        self.keys = keys;
        self.rows = rows;
    }

    /// How a row with keys `a` sorts against one with keys `b`: by the first value they differ in.
    /// A `NULL` counts as larger than any value, as in Postgres, so it sorts last unless
    /// descending.
    fn compare(&self, a: &[Option<Value>], b: &[Option<Value>]) -> Ordering {
        for ((a, b), &descending) in a.iter().zip(b).zip(&self.descending) {
            let ascending = match (a, b) {
                (Some(a), Some(b)) => a.cmp(b),
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
            };
            let ordering = if descending { ascending.reverse() } else { ascending };
            if ordering != Ordering::Equal {
                return ordering;
            }
        }
        Ordering::Equal
    }
}

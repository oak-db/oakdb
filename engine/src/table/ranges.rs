//! What a scan has to return, so it can skip the sstables and rows that hold none of it: a range
//! of keys, and a range of values for each column.

use language::value::Value;
use std::cmp::Ordering;

/// What a scan returns. Rows outside it may be skipped, but rows inside it may not be: the filter
/// still checks every row returned.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranges {
    pub keys: KeyRange,
    /// One per column of the table.
    pub columns: Vec<ColumnRange>,
}

impl Ranges {
    /// Everything, in a table of `n` columns.
    #[must_use]
    pub fn all(n: usize) -> Self {
        Ranges { keys: KeyRange::ALL, columns: vec![ColumnRange::default(); n] }
    }

    /// Nothing, in a table of `n` columns.
    #[must_use]
    pub fn empty(n: usize) -> Self {
        Ranges { keys: KeyRange::Empty, ..Ranges::all(n) }
    }

    /// What's in both.
    #[must_use]
    pub fn intersect(self, other: Ranges) -> Self {
        let n = self.columns.len();
        let columns = self.columns.into_iter().zip(other.columns).map(|(a, b)| a.intersect(b));
        // A column with no value in both means no row is.
        match columns.collect() {
            Some(columns) => Ranges { keys: self.keys.intersect(other.keys), columns },
            None => Ranges::empty(n),
        }
    }

    /// The least that holds what's in either.
    #[must_use]
    pub fn hull(self, other: Ranges) -> Self {
        if self.keys == KeyRange::Empty {
            return other;
        }
        if other.keys == KeyRange::Empty {
            return self;
        }
        let columns = self.columns.into_iter().zip(other.columns).map(|(a, b)| a.hull(b));
        Ranges { keys: self.keys.hull(other.keys), columns: columns.collect() }
    }
}

/// The keys a scan returns; it may skip any row outside them. It can be wider than the query's
/// filter, never narrower, since the filter still checks every row returned.
#[derive(Debug, Clone, PartialEq)]
pub enum KeyRange {
    /// No key: the filter is never true.
    Empty,
    /// The keys from `low` to `high`, both included. Each is a key's first columns, or fewer: `low`
    /// `('A')` is every key from `('A', anything)` on, and `high` `('A')` every key up to `('A',
    /// anything)`. Empty is no bound.
    Within { low: Vec<Value>, high: Vec<Value> },
}

impl KeyRange {
    /// Every key.
    pub const ALL: KeyRange = KeyRange::Within { low: Vec::new(), high: Vec::new() };

    /// The keys from `low` to `high` (`Empty` if `low` comes after `high`).
    #[must_use]
    pub fn within(low: Vec<Value>, high: Vec<Value>) -> Self {
        // Each bound stands for every key it starts, so they only conflict in the columns both have.
        if common(&low, &high) == Ordering::Greater {
            KeyRange::Empty
        } else {
            KeyRange::Within { low, high }
        }
    }

    /// The keys in both.
    #[must_use]
    pub fn intersect(self, other: KeyRange) -> Self {
        match (self, other) {
            (KeyRange::Empty, _) | (_, KeyRange::Empty) => KeyRange::Empty,
            (KeyRange::Within { low: a, high: b }, KeyRange::Within { low: c, high: d }) => {
                // The greater lower bound and the lesser upper bound.
                let low = if compare_low(&a, &c) == Ordering::Less { c } else { a };
                let high = if compare_high(&b, &d) == Ordering::Greater { d } else { b };
                KeyRange::within(low, high)
            }
        }
    }

    /// The least range holding the keys of either.
    #[must_use]
    pub fn hull(self, other: KeyRange) -> Self {
        match (self, other) {
            (KeyRange::Empty, range) | (range, KeyRange::Empty) => range,
            (KeyRange::Within { low: a, high: b }, KeyRange::Within { low: c, high: d }) => {
                // The lesser lower bound and the greater upper bound.
                let low = if compare_low(&a, &c) == Ordering::Greater { c } else { a };
                let high = if compare_high(&b, &d) == Ordering::Less { d } else { b };
                KeyRange::Within { low, high }
            }
        }
    }
}

/// How lower bounds `a` and `b` compare: a shorter one that ties starts before the longer, and an
/// empty one, no bound, before every other.
fn compare_low(a: &[Value], b: &[Value]) -> Ordering {
    a.cmp(b)
}

/// How upper bounds `a` and `b` compare: a shorter one that ties ends after the longer, and an empty
/// one, no bound, after every other.
fn compare_high(a: &[Value], b: &[Value]) -> Ordering {
    common(a, b).then(b.len().cmp(&a.len()))
}

/// How `a` and `b` compare in the columns both have.
fn common(a: &[Value], b: &[Value]) -> Ordering {
    let n = a.len().min(b.len());
    a[..n].cmp(&b[..n])
}

/// A column's values from `low` to `high`, both included; `None` is no bound.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ColumnRange {
    pub low: Option<Value>,
    pub high: Option<Value>,
}

impl ColumnRange {
    /// Whether it bounds the column at all.
    #[must_use]
    pub fn is_bounded(&self) -> bool {
        self.low.is_some() || self.high.is_some()
    }

    /// The values in both, or `None` if there are none.
    #[must_use]
    pub fn intersect(self, other: ColumnRange) -> Option<Self> {
        // `None` sorts first, so for `low` the greater one is the bound.
        let low = self.low.max(other.low);
        let high = match (self.high, other.high) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        match (&low, &high) {
            (Some(low), Some(high)) if low > high => None,
            _ => Some(ColumnRange { low, high }),
        }
    }

    /// The least range holding the values of either.
    #[must_use]
    pub fn hull(self, other: ColumnRange) -> Self {
        ColumnRange {
            low: self.low.min(other.low),
            high: self.high.zip(other.high).map(|(a, b)| a.max(b)),
        }
    }
}

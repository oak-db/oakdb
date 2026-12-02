//! The keys a scan has to return, so it can skip sstables and rows outside them.

use crate::row::Value;

/// The keys a scan returns; it may skip any row outside them. It can be wider than the query's
/// filter, never narrower, since the filter still checks every row returned.
#[derive(Debug, Clone, PartialEq)]
pub enum KeyRange {
    /// No key: the filter is never true.
    Empty,
    /// The keys from `low` to `high`, both included; `None` for no bound.
    Within { low: Option<Value>, high: Option<Value> },
}

impl KeyRange {
    /// Every key.
    pub const ALL: KeyRange = KeyRange::Within { low: None, high: None };

    /// The keys from `low` to `high` (`Empty` if `low` comes after `high`).
    #[must_use]
    pub fn within(low: Option<Value>, high: Option<Value>) -> Self {
        match (&low, &high) {
            (Some(low), Some(high)) if low > high => KeyRange::Empty,
            _ => KeyRange::Within { low, high },
        }
    }

    /// The keys in both.
    #[must_use]
    pub fn intersect(self, other: KeyRange) -> Self {
        match (self, other) {
            (KeyRange::Empty, _) | (_, KeyRange::Empty) => KeyRange::Empty,
            (KeyRange::Within { low: a, high: b }, KeyRange::Within { low: c, high: d }) => {
                // The greater lower bound and the lesser upper bound; `None` is no bound, so it
                // loses.
                let low = match (a, c) {
                    (Some(a), Some(c)) => Some(a.max(c)),
                    (a, c) => a.or(c),
                };
                let high = match (b, d) {
                    (Some(b), Some(d)) => Some(b.min(d)),
                    (b, d) => b.or(d),
                };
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
                // The lesser lower bound and the greater upper bound; `None` is no bound, so it
                // wins.
                let low = match (a, c) {
                    (Some(a), Some(c)) => Some(a.min(c)),
                    _ => None,
                };
                let high = match (b, d) {
                    (Some(b), Some(d)) => Some(b.max(d)),
                    _ => None,
                };
                KeyRange::Within { low, high }
            }
        }
    }

    /// Whether any key from `min` to `max` is in it.
    #[must_use]
    pub fn overlaps(&self, min: &Value, max: &Value) -> bool {
        match self {
            KeyRange::Empty => false,
            KeyRange::Within { low, high } => {
                low.as_ref().is_none_or(|low| max >= low)
                    && high.as_ref().is_none_or(|high| min <= high)
            }
        }
    }
}

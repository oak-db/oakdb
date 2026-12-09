//! An sstable's first and last keys, as the manifest keeps them, and how keys compare with them.
//!
//! A bound is a key's values, in the key's order. A long `TEXT` or `BLOB` is cut short, so a long
//! key doesn't make the manifest long: the cut value stands for any value that starts with it, and
//! the values after it are left out. A comparison with a bound can then tie where the keys
//! differ, never put them the wrong way round, so a scan may read an sstable it could have skipped,
//! never skip one it needs.

use crate::row::{Value, ValueRef};
use std::cmp::Ordering;

/// The most bytes a `TEXT` or `BLOB` in a bound keeps.
const MAX_CUT: usize = 64;

/// A key as the manifest keeps it (see the module's doc).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Bound {
    /// The key's values, in the key's order, up to and including a cut one.
    values: Vec<Value>,
    /// Whether the last of `values` was cut.
    cut: bool,
}

impl Bound {
    /// The bound of `key`, a key's values in the key's order.
    pub(super) fn of<'a>(key: impl IntoIterator<Item = ValueRef<'a>>) -> Bound {
        let mut values = Vec::new();
        for value in key {
            let (value, cut) = match value {
                ValueRef::Text(text) if text.len() > MAX_CUT => {
                    (Value::Text(text[..text.floor_char_boundary(MAX_CUT)].to_string()), true)
                }
                ValueRef::Blob(blob) if blob.len() > MAX_CUT => {
                    (Value::Blob(blob[..MAX_CUT].to_vec()), true)
                }
                value => (Value::from(value), false),
            };
            values.push(value);
            if cut {
                return Bound { values, cut: true };
            }
        }
        Bound { values, cut: false }
    }

    /// A bound as the manifest wrote it: `values`, the last of them `cut` or not.
    pub(super) fn from_parts(values: Vec<Value>, cut: bool) -> Bound {
        Bound { values, cut }
    }

    pub(super) fn values(&self) -> &[Value] {
        &self.values
    }

    pub(super) fn is_cut(&self) -> bool {
        self.cut
    }

    /// How the bound compares with `key`, a key's values in the key's order, or its first few:
    /// in the columns both have, `Equal` if they may be the same.
    pub(super) fn compare<'a>(&self, key: impl IntoIterator<Item = ValueRef<'a>>) -> Ordering {
        let last = self.values.len().saturating_sub(1);
        for (i, (bound, key)) in self.values.iter().zip(key).enumerate() {
            let ordering = match (bound, key) {
                // A cut value stands for every value that starts with it.
                (Value::Text(bound), ValueRef::Text(key)) if self.cut && i == last => {
                    starts(bound.as_bytes(), key.as_bytes())
                }
                (Value::Blob(bound), ValueRef::Blob(key)) if self.cut && i == last => {
                    starts(bound, key)
                }
                (bound, key) => bound.as_ref().cmp(&key),
            };
            if ordering.is_ne() {
                return ordering;
            }
        }
        Ordering::Equal
    }
}

/// How `bound`, a cut value, compares with `key`: `Equal` if `key` starts with it.
fn starts(bound: &[u8], key: &[u8]) -> Ordering {
    bound.cmp(&key[..key.len().min(bound.len())])
}

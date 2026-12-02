//! Which keys a `SELECT`'s filter can match, so its scan skips the sstables and the rows, that
//! hold none of them (see `storage::KeyRange`).
//!
//! Only comparisons of the key column with a constant count, joined by `AND` and `OR`; anything
//! else matches every key. The range may be wider than the filter, never narrower: `<` counts as
//! `<=`, and an `OR` covers everything between its two ranges. The filter still checks every row.

use crate::jit::{Expr, Input};
use crate::row::{DataType, Value};
use crate::storage::KeyRange;

/// The values of key column `key`, of type `key_type`, that `filter` can match; every value if
/// there's no filter. `filter` must already be folded (see `eval::fold`).
pub(super) fn extract(filter: Option<&Expr>, key: usize, key_type: DataType) -> KeyRange {
    match filter {
        Some(filter) => keys(filter, key, key_type),
        None => KeyRange::ALL,
    }
}

fn keys(expr: &Expr, key: usize, key_type: DataType) -> KeyRange {
    match expr {
        Expr::Constant(Value::Bool(false)) => KeyRange::Empty,
        Expr::Call { function, arguments, .. } => match (function.as_str(), arguments.as_slice()) {
            ("logical_and", [a, b]) => keys(a, key, key_type).intersect(keys(b, key, key_type)),
            ("logical_or", [a, b]) => keys(a, key, key_type).hull(keys(b, key, key_type)),
            (comparison, [left, right]) => {
                compared(comparison, left, right, key, key_type).unwrap_or(KeyRange::ALL)
            }
            _ => KeyRange::ALL,
        },
        _ => KeyRange::ALL,
    }
}

/// The keys `comparison(left, right)` lets through, if it compares the key column with a constant
/// of its type.
fn compared(
    comparison: &str,
    left: &Expr,
    right: &Expr,
    key: usize,
    key_type: DataType,
) -> Option<KeyRange> {
    let (value, key_first) = match (left, right) {
        (Expr::Input(Input::Column(c)), Expr::Constant(value)) if *c == key => (value, true),
        (Expr::Constant(value), Expr::Input(Input::Column(c))) if *c == key => (value, false),
        _ => return None,
    };
    if value.data_type() != key_type {
        return None;
    }
    let value = Some(value.clone());
    // `key < value` and `value > key` both bound the key from above.
    Some(match (comparison, key_first) {
        ("less_than" | "less_or_equal", true) | ("greater_than" | "greater_or_equal", false) => {
            KeyRange::within(None, value)
        }
        ("greater_than" | "greater_or_equal", true) | ("less_than" | "less_or_equal", false) => {
            KeyRange::within(value, None)
        }
        ("equal", _) => KeyRange::within(value.clone(), value),
        _ => return None,
    })
}

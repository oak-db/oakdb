//! Which keys a `SELECT`'s filter can match, so its scan skips the sstables and the rows, that
//! hold none of them (see `storage::KeyRange`).
//!
//! Only comparisons of key columns with constants count, joined by `AND` and `OR`; anything else
//! matches every key. Of a key `(symbol, ts)`, `symbol = 'A' AND ts > 10` matches from `('A', 10)`
//! to `('A', anything)`: each key column fixed by an `=` narrows the range to its value, and the
//! first that isn't may bound it. A comparison of a later column alone, as `ts > 10`, narrows
//! nothing, since the keys it matches are spread over every `symbol`.
//!
//! The range may be wider than the filter, never narrower: `<` counts as `<=`, and an `OR` covers
//! everything between its two ranges. The filter still checks every row.

use crate::jit::{Expr, Input};
use crate::row::{DataType, Value};
use crate::storage::KeyRange;

/// The keys, of key columns `key` of a table of column types `types`, that `filter` can match;
/// every key if there's no filter. `filter` must already be folded (see `eval::fold`).
pub(super) fn extract(filter: Option<&Expr>, key: &[usize], types: &[DataType]) -> KeyRange {
    match filter {
        Some(filter) => keys(filter, key, types),
        None => KeyRange::ALL,
    }
}

fn keys(expr: &Expr, key: &[usize], types: &[DataType]) -> KeyRange {
    match expr {
        Expr::Constant(Value::Bool(false)) => KeyRange::Empty,
        Expr::Call { function, arguments, .. } if function == "logical_or" => {
            let [a, b] = arguments.as_slice() else { return KeyRange::ALL };
            keys(a, key, types).hull(keys(b, key, types))
        }
        _ => {
            let mut conjuncts = Vec::new();
            and_parts(expr, &mut conjuncts);
            conjunction(&conjuncts, key, types)
        }
    }
}

/// The keys every one of `conjuncts` can match.
fn conjunction(conjuncts: &[&Expr], key: &[usize], types: &[DataType]) -> KeyRange {
    // An `OR`, or `false`, narrows the range on its own.
    let mut range = KeyRange::ALL;
    for part in conjuncts {
        match part {
            Expr::Constant(Value::Bool(false)) => return KeyRange::Empty,
            part if is_call(part, "logical_or") => range = range.intersect(keys(part, key, types)),
            _ => {}
        }
    }
    let mut prefix = Vec::with_capacity(key.len());
    for &c in key {
        let Some((low, high)) = column_bounds(conjuncts, c, types[c]) else {
            return KeyRange::Empty;
        };
        match (low, high) {
            (Some(low), Some(high)) if low == high => prefix.push(low),
            (low, high) => {
                let mut from = prefix.clone();
                from.extend(low);
                prefix.extend(high);
                return range.intersect(KeyRange::within(from, prefix));
            }
        }
    }
    range.intersect(KeyRange::within(prefix.clone(), prefix))
}

/// The least and greatest value of column `c`, of type `data_type`, that `conjuncts` all let
/// through, each `None` if unbounded; `None` if none does.
fn column_bounds(
    conjuncts: &[&Expr],
    c: usize,
    data_type: DataType,
) -> Option<(Option<Value>, Option<Value>)> {
    let (mut low, mut high): (Option<Value>, Option<Value>) = (None, None);
    for part in conjuncts {
        let Some((column, comparison, value, column_first)) = compared(part) else { continue };
        if column != c || value.data_type() != data_type {
            continue;
        }
        // `c < value` and `value > c` both bound `c` from above.
        let (raises, lowers) = match (comparison, column_first) {
            ("less_than" | "less_or_equal", true)
            | ("greater_than" | "greater_or_equal", false) => (false, true),
            ("greater_than" | "greater_or_equal", true)
            | ("less_than" | "less_or_equal", false) => (true, false),
            ("equal", _) => (true, true),
            _ => continue,
        };
        if raises && low.as_ref().is_none_or(|low| value > low) {
            low = Some(value.clone());
        }
        if lowers && high.as_ref().is_none_or(|high| value < high) {
            high = Some(value.clone());
        }
    }
    match (&low, &high) {
        (Some(low), Some(high)) if low > high => None,
        _ => Some((low, high)),
    }
}

/// The column, comparison, constant and whether the column comes first, of `expr` if it compares a
/// column with a constant.
fn compared(expr: &Expr) -> Option<(usize, &str, &Value, bool)> {
    let Expr::Call { function, arguments, .. } = expr else { return None };
    match arguments.as_slice() {
        [Expr::Input(Input::Column(c)), Expr::Constant(value)] => {
            Some((*c, function.as_str(), value, true))
        }
        [Expr::Constant(value), Expr::Input(Input::Column(c))] => {
            Some((*c, function.as_str(), value, false))
        }
        _ => None,
    }
}

/// Pushes the parts of `expr` that are joined by `AND`, or `expr` itself.
fn and_parts<'e>(expr: &'e Expr, parts: &mut Vec<&'e Expr>) {
    match expr {
        Expr::Call { function, arguments, .. } if function == "logical_and" => {
            for argument in arguments {
                and_parts(argument, parts);
            }
        }
        _ => parts.push(expr),
    }
}

fn is_call(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Call { function, .. } if function == name)
}

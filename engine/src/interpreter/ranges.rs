//! What a `SELECT`'s filter can match, so its scan can skip the sstables and rows that hold none of
//! it (see `table::Ranges`).
//!
//! Only comparisons of a column with a constant count, joined by `AND` and `OR`; anything else
//! matches everything, but a constant that keeps no row, `FALSE` or `NULL`. Every such comparison
//! narrows its column's range. The key range comes from the key's columns in order: each one fixed
//! by an `=` narrows it to that value, and the first one that isn't may bound it. So with a key
//! `(symbol, ts)`, `symbol = 'A' AND ts > 10` matches from `('A', 10)` to `('A', anything)`, but
//! `ts > 10` alone leaves the key range open.
//!
//! The ranges may be wider than the filter, never narrower: `<` counts as `<=`, and an `OR` covers
//! everything between its two sides.

use crate::jit::{Expr, Input};
use crate::table::{ColumnRange, KeyRange, Ranges};
use language::types::DataType;
use language::value::Value;

/// What `filter` can match in a table of column types `types`, keyed by columns `key`. `filter`
/// must already be folded (see `eval::fold`).
pub(super) fn extract(filter: Option<&Expr>, key: &[usize], types: &[DataType]) -> Ranges {
    match filter {
        Some(filter) => ranges(filter, key, types),
        None => Ranges::all(types.len()),
    }
}

fn ranges(expr: &Expr, key: &[usize], types: &[DataType]) -> Ranges {
    match expr {
        Expr::Constant(Value::Bool(false)) | Expr::Null(_) => Ranges::empty(types.len()),
        Expr::Call { function, arguments, .. } if function == "logical_or" => {
            let [a, b] = arguments.as_slice() else { return Ranges::all(types.len()) };
            ranges(a, key, types).hull(ranges(b, key, types))
        }
        _ => {
            let mut conjuncts = Vec::new();
            and_parts(expr, &mut conjuncts);
            conjunction(&conjuncts, key, types)
        }
    }
}

/// What every one of `conjuncts` can match.
fn conjunction(conjuncts: &[&Expr], key: &[usize], types: &[DataType]) -> Ranges {
    // What the comparisons let through of each column, and what the `OR`s let through.
    let mut columns = vec![ColumnRange::default(); types.len()];
    let mut of_ors = Ranges::all(types.len());
    for part in conjuncts {
        match part {
            Expr::Constant(Value::Bool(false)) | Expr::Null(_) => {
                return Ranges::empty(types.len());
            }
            part if is_call(part, "logical_or") => {
                of_ors = of_ors.intersect(ranges(part, key, types));
            }
            _ => {
                let Some((c, range)) = comparison(part, types) else { continue };
                let Some(both) = columns[c].clone().intersect(range) else {
                    return Ranges::empty(types.len());
                };
                columns[c] = both;
            }
        }
    }
    let keys = key_range(&columns, key);
    of_ors.intersect(Ranges { keys, columns })
}

/// The keys, of key columns `key`, whose columns' values may be in `columns`.
pub(super) fn key_range(columns: &[ColumnRange], key: &[usize]) -> KeyRange {
    let mut prefix = Vec::with_capacity(key.len());
    for &c in key {
        match &columns[c] {
            ColumnRange { low: Some(low), high: Some(high) } if low == high => {
                prefix.push(low.clone());
            }
            ColumnRange { low, high } => {
                let mut from = prefix.clone();
                from.extend(low.clone());
                prefix.extend(high.clone());
                return KeyRange::within(from, prefix);
            }
        }
    }
    KeyRange::within(prefix.clone(), prefix)
}

/// If `expr` compares a column with a constant of its type: the column, and the range of its
/// values that can pass.
fn comparison(expr: &Expr, types: &[DataType]) -> Option<(usize, ColumnRange)> {
    let Expr::Call { function, arguments, .. } = expr else { return None };
    let (c, value, column_first) = match arguments.as_slice() {
        [Expr::Input(Input::Column(c)), Expr::Constant(value)] => (*c, value, true),
        [Expr::Constant(value), Expr::Input(Input::Column(c))] => (*c, value, false),
        _ => return None,
    };
    if value.data_type() != types[c] {
        return None;
    }
    let bound = Some(value.clone());
    let range = match (function.as_str(), column_first) {
        ("equal", _) => ColumnRange { low: bound.clone(), high: bound },
        // `c < value` and `value > c` both bound `c` from above.
        ("less_than" | "less_or_equal", true) | ("greater_than" | "greater_or_equal", false) => {
            ColumnRange { low: None, high: bound }
        }
        ("greater_than" | "greater_or_equal", true) | ("less_than" | "less_or_equal", false) => {
            ColumnRange { low: bound, high: None }
        }
        _ => return None,
    };
    Some((c, range))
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

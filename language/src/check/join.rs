//! Checks an `ASOF JOIN`: which rows its `ON` matches.

use super::expr::{Table, resolved};
use crate::error::{Error, ErrorKind};
use crate::schema::TableSchema;
use crate::syntax::{self, ExprKind, Join};
use crate::typed;

/// Checks `join`, of `right` to `left`.
///
/// Both tables are read in key order, so what its `ON` compares must be the first columns of both
/// keys: those that must be equal, then the one that says which rows are before.
///
/// # Errors
/// If its `ON` isn't that.
pub(super) fn check<'t>(
    join: &Join<'t>,
    left: Table<'_, 't>,
    right: Table<'_, 't>,
) -> Result<typed::Join, Error<'t>> {
    let error = |text, message| Err(Error::new(ErrorKind::Invalid, text, message));
    let (a, b) = (left.reference.called(), right.reference.called());
    if a == b {
        let message = format!("both tables are called '{a}': name one with AS");
        return error(right.reference.name.text, message);
    }

    // The columns that must be equal, then the ones that say which rows are before.
    let (mut equal, mut before) = (Vec::new(), Vec::new());
    let mut parts = vec![resolved(&join.on, &[left, right])?];
    while let Some(part) = parts.pop() {
        let ExprKind::Call { function, arguments, .. } = &part.kind else {
            return error(part.text, format!("{part}: an ON compares {a}'s columns with {b}'s"));
        };
        if function == "logical_and" {
            parts.extend(arguments.iter().cloned());
            continue;
        }
        let columns = match &arguments[..] {
            [first, second] => {
                let columns =
                    |of_left, of_right| Some((column(of_left, left)?, column(of_right, right)?));
                let straight = columns(first, second).map(|(l, r)| (l, r, false));
                straight.or_else(|| columns(second, first).map(|(l, r)| (l, r, true)))
            }
            _ => None,
        };
        let Some((l, r, flipped)) = columns else {
            return error(part.text, format!("{part}: an ON compares {a}'s columns with {b}'s"));
        };
        let (l_type, r_type) =
            (left.schema.columns()[l].data_type(), right.schema.columns()[r].data_type());
        if l_type != r_type {
            return Err(Error::new(
                ErrorKind::TypeMismatch,
                part.text,
                format!("{part}: they're of different types, {l_type} and {r_type}"),
            ));
        }
        match (function.as_str(), flipped) {
            ("equal", _) => equal.push((l, r)),
            ("greater_or_equal", false) | ("less_or_equal", true) => before.push((l, r, false)),
            ("greater_than", false) | ("less_than", true) => before.push((l, r, true)),
            _ => {
                let message = format!(
                    "{part}: an ASOF JOIN finds {b}'s latest row before {a}'s, so compare them \
                     with =, and one with >= or >"
                );
                return error(part.text, message);
            }
        }
    }
    let &[(l, r, strict)] = &before[..] else {
        let message = format!(
            "{}: an ON has one >= or >, to say which of {b}'s rows are before {a}'s",
            join.on
        );
        return error(join.on.text, message);
    };

    let count = equal.len();
    let mut keys = left.schema.key().iter().zip(right.schema.key());
    let starts = keys.by_ref().take(count).filter(|&(&l, &r)| equal.contains(&(l, r))).count();
    if starts != count || keys.next() != Some((&l, &r)) {
        let message = format!(
            "{}: it must compare the first columns of both keys, the one with >= or > last, but \
             {a}'s key is {} and {b}'s is {}",
            join.on,
            key(left.schema),
            key(right.schema)
        );
        return error(join.on.text, message);
    }
    let table = right.reference.name.name.clone();
    Ok(typed::Join { table, equal: count, strict, left: join.left })
}

/// The index of the column of `table` that `expr`, resolved, is, if it's one.
fn column(expr: &syntax::Expr, table: Table) -> Option<usize> {
    let ExprKind::Qualified { qualifier, value } = &expr.kind else { return None };
    let ExprKind::Column(name) = &value.kind else { return None };
    if qualifier != table.reference.called() {
        return None;
    }
    table.schema.columns().iter().position(|column| column.name == *name)
}

/// A table's key, as a `CREATE TABLE` writes it.
fn key(schema: &TableSchema) -> String {
    let names: Vec<&str> =
        schema.key().iter().map(|&c| schema.columns()[c].name.as_str()).collect();
    format!("({})", names.join(", "))
}

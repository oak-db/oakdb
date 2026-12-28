//! Checks an `ASOF JOIN`: which rows its `ON` matches.

use super::expr::{Table, constant, fixed, is_constant, resolved};
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::syntax::{self, ExprKind};

/// An `ASOF JOIN`, checked. As `typed::Join`, its constants not typed yet.
pub(crate) struct Join<'t> {
    pub matched: Vec<Matched<'t>>,
    pub before: usize,
    pub strict: bool,
}

/// What a column of the joined table's key must be equal to. As `typed::Matched`.
pub(crate) enum Matched<'t> {
    Column(usize),
    Constant(syntax::Expr<'t>),
}

/// Checks `join`, of `right` to `left`, in a query of `filter`.
///
/// Both tables are read once, forwards, so the left's rows must come in the order of what they're
/// compared with. In `right`'s key, its first columns are each equal to a column of `left`'s key, or
/// to a constant, and the next one says which rows are before. In `left`'s key, the columns that
/// `filter` fixes come first, then those matched with `right`'s, in the same order, then the one
/// that says which rows are before.
///
/// So two series of a table with the key `(symbol, ts)` are joined as:
///
/// ```text
/// FROM bars AS a ASOF JOIN bars AS b ON b.symbol = 'MSFT' AND a.ts >= b.ts
/// WHERE a.symbol = 'AAPL'
/// ```
///
/// # Errors
/// If its `ON` isn't that.
pub(super) fn check<'t>(
    join: &syntax::Join<'t>,
    left: Table<'_, 't>,
    right: Table<'_, 't>,
    filter: Option<&syntax::Expr<'t>>,
    functions: &Functions,
) -> Result<Join<'t>, Error<'t>> {
    let error = |text, message| Err(Error::new(ErrorKind::Invalid, text, message));
    let (a, b) = (left.reference.called(), right.reference.called());
    if a == b {
        let message = format!("both tables are called '{a}': name one with AS");
        return error(right.reference.name.text, message);
    }

    // What the right's columns must be equal to, then the columns that say which rows are before.
    let (mut equal, mut before) = (Vec::new(), Vec::new());
    let mut parts = vec![resolved(&join.on, &[left, right], &[])?];
    while let Some(part) = parts.pop() {
        let ExprKind::Call { function, arguments, .. } = &part.kind else {
            return error(part.text, format!("{part}: an ON compares {a}'s columns with {b}'s"));
        };
        if function == "logical_and" {
            parts.extend(arguments.iter().cloned());
            continue;
        }
        if function == "equal"
            && let Some((column, value)) = equal_to_constant(arguments)
        {
            constant(value, functions)?;
            if let Some(r) = right.column(column) {
                equal.push((r, Matched::Constant(value.clone())));
                continue;
            }
            if left.column(column).is_some() {
                let message =
                    format!("{part}: the ON chooses {b}'s rows, so fix {column} in the WHERE");
                return error(part.text, message);
            }
        }
        let columns = match &arguments[..] {
            [first, second] => {
                let columns =
                    |of_left, of_right| Some((left.column(of_left)?, right.column(of_right)?));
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
            ("equal", _) => equal.push((r, Matched::Column(l))),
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

    let fixed = filter.map(|filter| fixed(filter, left)).unwrap_or_default();
    let matched = in_right_order(equal, r, left, right)
        .and_then(|matched| in_left_order(&matched, l, &fixed, left, right).map(|()| matched));
    match matched {
        Ok(matched) => Ok(Join { matched, before: l, strict }),
        Err(why) => error(join.on.text, format!("{}: {why}", join.on)),
    }
}

/// The column and the constant that `arguments`, of an `=`, compare, if they are.
fn equal_to_constant<'e, 't>(
    arguments: &'e [syntax::Expr<'t>],
) -> Option<(&'e syntax::Expr<'t>, &'e syntax::Expr<'t>)> {
    let [first, second] = arguments else { return None };
    match (is_constant(first), is_constant(second)) {
        (false, true) => Some((first, second)),
        (true, false) => Some((second, first)),
        _ => None,
    }
}

/// What each column of `right`'s key before `before` must be equal to, in the key's order. `equal`
/// has each with its column, in any order.
///
/// # Errors
/// Why, if they aren't the key's first columns, each once.
fn in_right_order<'t>(
    mut equal: Vec<(usize, Matched<'t>)>,
    before: usize,
    left: Table,
    right: Table,
) -> Result<Vec<Matched<'t>>, String> {
    let key = right.schema.key();
    let Some(end) = key.iter().position(|&c| c == before) else {
        return Err(not_the_keys(left, right));
    };
    let mut matched = Vec::with_capacity(end);
    for &c in &key[..end] {
        let Some(i) = equal.iter().position(|&(column, _)| column == c) else {
            return Err(format!(
                "{}'s key is {}, so {} must be equal to a constant or to one of {}'s columns",
                right.reference.called(),
                right.key(),
                right.named(c),
                left.reference.called()
            ));
        };
        matched.push(equal.swap_remove(i).1);
        if equal.iter().any(|&(column, _)| column == c) {
            return Err(format!("{} can only be equal to one value", right.named(c)));
        }
    }
    if equal.is_empty() { Ok(matched) } else { Err(not_the_keys(left, right)) }
}

/// Checks that `left`'s rows come in the order of what they're compared with: the columns
/// `matched`, then `before`. Its key's first columns may be `fixed` instead, as the scan then reads
/// only rows with those values. It would read others too if one before them weren't.
///
/// # Errors
/// Why, if they don't.
fn in_left_order(
    matched: &[Matched],
    before: usize,
    fixed: &[usize],
    left: Table,
    right: Table,
) -> Result<(), String> {
    let key = left.schema.key();
    let Some(end) = key.iter().position(|&c| c == before) else {
        return Err(not_the_keys(left, right));
    };
    let first = key[..end].iter().take_while(|c| fixed.contains(c)).count();
    let (first, rest) = key[..end].split_at(first);

    // A column that's fixed has one value, so it's in any order.
    let mut in_order = Vec::with_capacity(rest.len());
    for matched in matched {
        if let Matched::Column(c) = matched
            && !first.contains(c)
        {
            in_order.push(*c);
        }
    }
    if in_order == rest {
        return Ok(());
    }

    let (a, b) = (left.reference.called(), right.reference.called());
    let Some(&c) = rest.iter().find(|c| !in_order.contains(c)) else {
        return Err(not_the_keys(left, right));
    };
    let (column, key) = (left.named(c), left.key());
    Err(if fixed.contains(&c) {
        format!(
            "{a}'s key is {key}, so fixing {column} in the WHERE only counts if every column \
             before it is fixed too"
        )
    } else {
        format!(
            "{a}'s key is {key}, so {column} must be equal to one of {b}'s columns, or to a \
             constant in the WHERE"
        )
    })
}

/// Why an `ON` whose columns aren't those of the keys of `left` and `right` can't be.
fn not_the_keys(left: Table, right: Table) -> String {
    format!(
        "it must compare the first columns of both keys, the one with >= or > last, but {}'s key \
         is {} and {}'s is {}",
        left.reference.called(),
        left.key(),
        right.reference.called(),
        right.key()
    )
}

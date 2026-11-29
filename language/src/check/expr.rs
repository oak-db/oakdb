//! The checks of a value.

use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::schema::ColumnSchema;
use crate::syntax::{self, ExprKind};

/// Whether `expr` is a call of an aggregate.
pub(super) fn is_aggregate(expr: &syntax::Expr, functions: &Functions) -> bool {
    match &expr.kind {
        ExprKind::Call { function, .. } => functions.is_aggregate(function),
        _ => false,
    }
}

/// Whether `expr` has an aggregate in it.
pub(super) fn has_aggregate(expr: &syntax::Expr, functions: &Functions) -> bool {
    expr.walk().any(|part| is_aggregate(part, functions))
}

/// Checks `expr`, a `GROUP BY` or `ORDER BY` value, reads a column.
///
/// # Errors
/// If it doesn't: it would group every row together, or sort nothing.
pub(super) fn reads_rows<'t>(
    expr: &syntax::Expr<'t>,
    clause: &str,
    functions: &Functions,
) -> Result<(), Error<'t>> {
    if expr
        .walk()
        .any(|part| matches!(part.kind, ExprKind::Column(_)) || is_aggregate(part, functions))
    {
        return Ok(());
    }
    Err(Error::new(
        ErrorKind::Invalid,
        expr.text,
        format!("{clause} {expr}: it reads no column, so it's the same for every row"),
    ))
}

/// Checks `expr` is a constant: no column or aggregate in it.
///
/// # Errors
/// At the first column or aggregate in it.
pub(crate) fn constant<'t>(
    expr: &syntax::Expr<'t>,
    functions: &Functions,
) -> Result<(), Error<'t>> {
    no_side(expr)?;
    let read = expr
        .walk()
        .find(|part| matches!(part.kind, ExprKind::Column(_)) || is_aggregate(part, functions));
    if let Some(part) = read {
        return Err(Error::new(
            ErrorKind::Invalid,
            part.text,
            format!("{expr} must be a constant, so it can't read {part}"),
        ));
    }
    Ok(())
}

/// Checks `expr` has no `LEFT.` or `RIGHT.`, which only a `MERGE` has.
///
/// # Errors
/// At the first.
pub(super) fn no_side<'t>(expr: &syntax::Expr<'t>) -> Result<(), Error<'t>> {
    if let Some(part) = expr.walk().find(|part| matches!(part.kind, ExprKind::Side { .. })) {
        return Err(Error::new(
            ErrorKind::Invalid,
            part.text,
            format!("{part}: LEFT. and RIGHT. are only in an aggregate's MERGE"),
        ));
    }
    Ok(())
}

/// Checks every name in `expr` is one of `columns`, of the table `table`, and it has no side.
///
/// # Errors
/// At the first name that isn't.
pub(super) fn columns_exist<'t>(
    expr: &syntax::Expr<'t>,
    columns: &[ColumnSchema],
    table: &str,
) -> Result<(), Error<'t>> {
    no_side(expr)?;
    for part in expr.walk() {
        if let ExprKind::Column(name) = &part.kind
            && !columns.iter().any(|c| c.name == *name)
        {
            return Err(Error::new(
                ErrorKind::ColumnNotFound,
                part.text,
                format!("no such column '{name}' in table '{table}'"),
            ));
        }
    }
    Ok(())
}

/// Checks `expr`, a `WHERE` or `GROUP BY` value, has no aggregate.
///
/// # Errors
/// At the first aggregate in it.
pub(super) fn no_aggregate<'t>(
    expr: &syntax::Expr<'t>,
    functions: &Functions,
) -> Result<(), Error<'t>> {
    if let Some(part) = expr.walk().find(|part| is_aggregate(part, functions)) {
        return Err(Error::new(
            ErrorKind::Invalid,
            part.text,
            format!("{part}: an aggregate can't be in a WHERE or GROUP BY"),
        ));
    }
    Ok(())
}

/// Checks no aggregate in `expr` is inside another, as in `sum(sum(a))`.
///
/// # Errors
/// At the first aggregate inside another.
pub(super) fn no_nested_aggregate<'t>(
    expr: &syntax::Expr<'t>,
    functions: &Functions,
) -> Result<(), Error<'t>> {
    for aggregate in expr.walk().filter(|part| is_aggregate(part, functions)) {
        for inner in aggregate.operands().iter().flat_map(syntax::Expr::walk) {
            if is_aggregate(inner, functions) {
                return Err(Error::new(
                    ErrorKind::Invalid,
                    inner.text,
                    format!("{inner}: an aggregate can't be inside another aggregate"),
                ));
            }
        }
    }
    Ok(())
}

/// The first column `expr` reads outside its group's `keys` and aggregates, if any.
pub(super) fn uncovered<'e, 't>(
    expr: &'e syntax::Expr<'t>,
    keys: &[syntax::Expr<'t>],
    functions: &Functions,
) -> Option<&'e syntax::Expr<'t>> {
    match &expr.kind {
        _ if keys.contains(expr) || is_aggregate(expr, functions) => None,
        ExprKind::Column(_) => Some(expr),
        _ => expr.operands().iter().find_map(|operand| uncovered(operand, keys, functions)),
    }
}

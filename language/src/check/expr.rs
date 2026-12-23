//! The checks of a value.

use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::schema::TableSchema;
use crate::syntax::{self, ExprKind, TableReference};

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
    unqualified(expr)?;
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

/// Checks `expr` has no qualified name, as `t.price` or `LEFT.avg`: only a `SELECT` or a `DELETE`
/// has tables to name, and only a `MERGE` has sides.
///
/// # Errors
/// At the first.
pub(super) fn unqualified<'t>(expr: &syntax::Expr<'t>) -> Result<(), Error<'t>> {
    if let Some(part) = expr.walk().find(|part| matches!(part.kind, ExprKind::Qualified { .. })) {
        return Err(Error::new(
            ErrorKind::Invalid,
            part.text,
            format!("{part}: there's no table to read here, and only a MERGE has LEFT and RIGHT"),
        ));
    }
    Ok(())
}

/// A table a query reads.
#[derive(Clone, Copy)]
pub(crate) struct Table<'q, 't> {
    pub reference: &'q TableReference<'t>,
    pub schema: &'q TableSchema,
}

impl Table<'_, '_> {
    fn has(&self, column: &str) -> bool {
        self.schema.columns().iter().any(|c| c.name == column)
    }
}

/// `expr`, of a query of `tables`, with each column as `t.price`, by what the query calls its
/// table, so it's equal to the same column however it's written.
///
/// # Errors
/// At the first name that isn't a table's, or one of its columns, or that could be of either table.
pub(super) fn resolved<'t>(
    expr: &syntax::Expr<'t>,
    tables: &[Table<'_, 't>],
) -> Result<syntax::Expr<'t>, Error<'t>> {
    let error = |kind, message| Err(Error::new(kind, expr.text, message));
    let either = |names: &mut dyn Iterator<Item = &str>| {
        names.map(|name| format!("'{name}'")).collect::<Vec<_>>().join(" or ")
    };
    let kind = match &expr.kind {
        ExprKind::Qualified { qualifier, value } => {
            let Some(table) = tables.iter().find(|t| t.reference.called() == qualifier) else {
                let called = either(&mut tables.iter().map(|t| t.reference.called()));
                let message = format!("no table '{qualifier}' here, only {called}");
                return error(ErrorKind::TableNotFound, message);
            };
            if !matches!(value.kind, ExprKind::Column(_)) {
                let message = format!("{expr}: a table has columns, not functions");
                return error(ErrorKind::Invalid, message);
            }
            resolved(value, std::slice::from_ref(table))?.kind
        }
        ExprKind::Column(name) => {
            let mut with = tables.iter().filter(|table| table.has(name));
            match (with.next(), with.next()) {
                (Some(table), None) => ExprKind::Qualified {
                    qualifier: table.reference.called().to_string(),
                    value: Box::new(expr.clone()),
                },
                (Some(a), Some(b)) => {
                    let (a, b) = (a.reference.called(), b.reference.called());
                    let message =
                        format!("'{name}' is in both '{a}' and '{b}': say which, as in {a}.{name}");
                    return error(ErrorKind::Invalid, message);
                }
                (None, _) => {
                    let names = either(&mut tables.iter().map(|t| t.reference.name.name.as_str()));
                    let message = format!("no such column '{name}' in table {names}");
                    return error(ErrorKind::ColumnNotFound, message);
                }
            }
        }
        ExprKind::Call { function, types, arguments } => ExprKind::Call {
            function: function.clone(),
            types: types.clone(),
            arguments: arguments
                .iter()
                .map(|argument| resolved(argument, tables))
                .collect::<Result<_, _>>()?,
        },
        kind => kind.clone(),
    };
    Ok(syntax::Expr { kind, text: expr.text })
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

//! The checks of a value.

use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::schema::TableSchema;
use crate::syntax::{self, ExprKind, Name, OrderItem, Over, TableReference, Window, WindowSpec};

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

/// Whether `expr` reads no column, so it's the same for every row.
pub(super) fn is_constant(expr: &syntax::Expr) -> bool {
    !expr.walk().any(|part| matches!(part.kind, ExprKind::Column(_)))
}

/// Checks `expr` has no qualified name, as `t.price` or `LEFT.avg`: only a `SELECT` or a `DELETE`
/// has tables to name, and only a `MERGE` has sides. Nor an `OVER`: only a `SELECT` has rows in an
/// order.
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
    no_window(expr, "only a value of a SELECT has one")
}

/// Checks `expr` has no `OVER`. `why` says so in the error.
///
/// # Errors
/// At the first call with one.
pub(super) fn no_window<'t>(expr: &syntax::Expr<'t>, why: &str) -> Result<(), Error<'t>> {
    if let Some(part) = expr.walk().find(|part| matches!(part.kind, ExprKind::Over(_))) {
        let message = format!("{part}: it can't have an OVER here, {why}");
        return Err(Error::new(ErrorKind::Invalid, part.text, message));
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

    /// The index of its column that `expr`, resolved, is, if it's one.
    pub(super) fn column(self, expr: &syntax::Expr) -> Option<usize> {
        let ExprKind::Qualified { qualifier, value } = &expr.kind else { return None };
        let ExprKind::Column(name) = &value.kind else { return None };
        if qualifier != self.reference.called() {
            return None;
        }
        self.schema.columns().iter().position(|column| column.name == *name)
    }

    /// Its column `c`, as `t.price`.
    pub(super) fn named(self, c: usize) -> String {
        format!("{}.{}", self.reference.called(), self.schema.columns()[c].name)
    }

    /// Its key, as a `CREATE TABLE` writes it.
    pub(super) fn key(self) -> String {
        let columns = self.schema.columns();
        let names: Vec<&str> =
            self.schema.key().iter().map(|&c| columns[c].name.as_str()).collect();
        format!("({})", names.join(", "))
    }
}

/// The columns of `table` that `filter` fixes to one value, as `symbol = 'A' AND ...` does.
pub(super) fn fixed(filter: &syntax::Expr, table: Table) -> Vec<usize> {
    let mut fixed = Vec::new();
    let mut parts = vec![filter];
    while let Some(part) = parts.pop() {
        let ExprKind::Call { function, arguments, .. } = &part.kind else { continue };
        match (function.as_str(), &arguments[..]) {
            ("logical_and", arguments) => parts.extend(arguments),
            ("equal", [a, b]) => {
                fixed.extend(table.column(a).filter(|_| is_constant(b)));
                fixed.extend(table.column(b).filter(|_| is_constant(a)));
            }
            _ => {}
        }
    }
    fixed
}

/// `spec`, of a query of `tables`, with each column as `t.price`, and what it takes of one of
/// `windows` in place of its name (see `resolved`).
///
/// # Errors
/// As `resolved`.
pub(super) fn resolved_window<'t>(
    spec: &WindowSpec<'t>,
    tables: &[Table<'_, 't>],
    windows: &[(Name<'t>, WindowSpec<'t>)],
) -> Result<WindowSpec<'t>, Error<'t>> {
    if let Some(name) = &spec.base {
        let base = window_named(name, windows)?;
        if base.frame.is_some() && spec.frame.is_some() {
            let message = format!("the window '{}' already has a ROWS or a RANGE", name.name);
            return Err(Error::new(ErrorKind::Invalid, name.text, message));
        }
        let frame = spec.frame.clone().or_else(|| base.frame.clone());
        return Ok(WindowSpec { frame, text: spec.text, ..base.clone() });
    }
    let partition_by = spec.partition_by.iter().map(|value| resolved(value, tables, &[]));
    let order_by = spec.order_by.iter().map(|order| {
        Ok(OrderItem { expr: resolved(&order.expr, tables, &[])?, descending: order.descending })
    });
    Ok(WindowSpec {
        base: None,
        frame: spec.frame.clone(),
        partition_by: partition_by.collect::<Result<_, _>>()?,
        order_by: order_by.collect::<Result<_, _>>()?,
        text: spec.text,
    })
}

/// The window that `windows` call `name`.
///
/// # Errors
/// If there's none.
fn window_named<'w, 't>(
    name: &Name<'t>,
    windows: &'w [(Name<'t>, WindowSpec<'t>)],
) -> Result<&'w WindowSpec<'t>, Error<'t>> {
    let Some((_, spec)) = windows.iter().find(|(named, _)| named == name) else {
        let message = format!(
            "no window '{0}' here: name it, as in WINDOW {0} AS (PARTITION BY symbol ORDER BY ts)",
            name.name
        );
        return Err(Error::new(ErrorKind::Invalid, name.text, message));
    };
    Ok(spec)
}

/// `expr`, of a query of `tables`, with each column as `t.price`, by what the query calls its
/// table, and each window of an `OVER` in place of its name in `windows`, already resolved. So it's
/// equal to the same value however it's written.
///
/// # Errors
/// At the first name that isn't a table's, one of its columns, or a window's, or that could be of
/// either table.
pub(super) fn resolved<'t>(
    expr: &syntax::Expr<'t>,
    tables: &[Table<'_, 't>],
    windows: &[(Name<'t>, WindowSpec<'t>)],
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
            resolved(value, std::slice::from_ref(table), windows)?.kind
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
                .map(|argument| resolved(argument, tables, windows))
                .collect::<Result<_, _>>()?,
        },
        ExprKind::Over(over) => {
            let spec = match &over.window {
                Window::Spec(spec) => resolved_window(spec, tables, windows)?,
                Window::Named(name) => window_named(name, windows)?.clone(),
            };
            let arguments = over.arguments.iter().map(|value| resolved(value, tables, windows));
            ExprKind::Over(Box::new(Over {
                function: over.function.clone(),
                arguments: arguments.collect::<Result<_, _>>()?,
                window: Window::Spec(Box::new(spec)),
            }))
        }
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

/// The first column, or call with an `OVER`, that `expr` reads outside its group's `keys` and
/// aggregates, if any.
pub(super) fn uncovered<'e, 't>(
    expr: &'e syntax::Expr<'t>,
    keys: &[syntax::Expr<'t>],
    functions: &Functions,
) -> Option<&'e syntax::Expr<'t>> {
    match &expr.kind {
        _ if keys.contains(expr) || is_aggregate(expr, functions) => None,
        ExprKind::Column(_) | ExprKind::Over(_) => Some(expr),
        _ => expr.operands().iter().find_map(|operand| uncovered(operand, keys, functions)),
    }
}

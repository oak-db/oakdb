//! Checks the calls with an `OVER`, as `lag(price) OVER (PARTITION BY symbol ORDER BY ts)`.

use super::expr::{Table, is_aggregate, no_window};
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::syntax::{self, ExprKind, Over, Window, WindowSpec};

/// A `lag` call, checked.
pub(crate) struct Lag<'t> {
    /// All of it, `lag(price) OVER (...)`, as in the values that read it.
    pub call: syntax::Expr<'t>,
    /// As `typed::Lag`'s.
    pub partition: usize,
}

impl<'t> Lag<'t> {
    fn arguments(&self) -> &[syntax::Expr<'t>] {
        self.call.operands()
    }

    /// The value it gives of an earlier row.
    pub(crate) fn argument(&self) -> &syntax::Expr<'t> {
        &self.arguments()[0]
    }

    /// How many rows before, if it says.
    pub(crate) fn offset(&self) -> Option<&syntax::Expr<'t>> {
        self.arguments().get(1)
    }
}

/// Each call with an `OVER` in `values`, once, of a query of `table` and `filter`.
///
/// # Errors
/// If one isn't a `lag` over rows in the order of the table's key, or a `lag` has no `OVER`.
pub(super) fn lags<'a, 't: 'a>(
    values: impl Iterator<Item = &'a syntax::Expr<'t>>,
    filter: Option<&syntax::Expr<'t>>,
    table: Table<'_, 't>,
    functions: &Functions,
) -> Result<Vec<Lag<'t>>, Error<'t>> {
    let mut lags: Vec<Lag> = Vec::new();
    for part in values.flat_map(syntax::Expr::walk) {
        let error = |message| Err(Error::new(ErrorKind::Invalid, part.text, message));
        let over = match &part.kind {
            ExprKind::Over(over) => over,
            ExprKind::Call { function, .. }
                if function == "lag" && functions.overloads(function).is_none() =>
            {
                return error(format!(
                    "{part}: it needs an OVER, to say which row comes before, as in {part} OVER \
                     (PARTITION BY symbol ORDER BY ts)"
                ));
            }
            _ => continue,
        };
        let Over { function, arguments, window: Window::Spec(spec) } = &**over else {
            unreachable!("`resolved` puts a window in place of its name");
        };
        if function != "lag" {
            return error(format!("{function} can't have an OVER: only lag can"));
        }
        let (argument, offset) = match &arguments[..] {
            [argument] => (argument, None),
            [argument, offset] => (argument, Some(offset)),
            _ => {
                let message = "lag takes a value, and how many rows before, as in lag(price, 2)";
                return error(message.to_string());
            }
        };
        no_window(argument, "as it's inside another")?;
        if let Some(inner) = argument.walk().find(|inner| is_aggregate(inner, functions)) {
            let message = format!("{inner}: an aggregate can't be inside a lag, which reads rows");
            return Err(Error::new(ErrorKind::Invalid, inner.text, message));
        }
        let of_a_row = |part: &syntax::Expr| {
            matches!(part.kind, ExprKind::Column(_) | ExprKind::Over(_))
                || is_aggregate(part, functions)
        };
        if let Some(offset) = offset
            && offset.walk().any(of_a_row)
        {
            let message = format!("{offset}: how many rows before must be the same for every row");
            return Err(Error::new(ErrorKind::Invalid, offset.text, message));
        }
        if !lags.iter().any(|lag| lag.call == *part) {
            let partition = partition(spec, filter, table)?;
            lags.push(Lag { call: part.clone(), partition });
        }
    }
    Ok(lags)
}

/// How many of the first columns of `table`'s key say which partition of `spec` a row is in. The
/// next ones must be its order. A column that `filter` fixes to one value may be in either, or left
/// out.
///
/// # Errors
/// If rows in the order of the key aren't in the window's.
fn partition<'t>(
    spec: &WindowSpec<'t>,
    filter: Option<&syntax::Expr<'t>>,
    table: Table<'_, 't>,
) -> Result<usize, Error<'t>> {
    let error = |message| Err(Error::new(ErrorKind::Invalid, spec.text, message));
    if spec.order_by.is_empty() {
        let message = "an OVER needs an ORDER BY, to say which row comes before".to_string();
        return error(message);
    }
    if let Some(order) = spec.order_by.iter().find(|order| order.descending) {
        let message = format!("{}: an OVER can't be DESC yet", order.expr);
        return Err(Error::new(ErrorKind::Invalid, order.expr.text, message));
    }

    let fixed = filter.map(|filter| fixed(filter, table)).unwrap_or_default();
    let columns = |values: &mut dyn Iterator<Item = &syntax::Expr<'t>>| -> Option<Vec<usize>> {
        let columns = values.map(|value| table.column(value)).collect::<Option<Vec<usize>>>()?;
        Some(columns.into_iter().filter(|c| !fixed.contains(c)).collect())
    };
    let partition_by = columns(&mut spec.partition_by.iter());
    let order_by = columns(&mut spec.order_by.iter().map(|order| &order.expr));
    let key = table.schema.key();
    if let (Some(partition_by), Some(order_by)) = (partition_by, order_by) {
        let of_partition = |c: &&usize| partition_by.contains(c) || fixed.contains(c);
        let partition = key.iter().take_while(of_partition).count();
        let (first, rest) = key.split_at(partition);
        let mut rest = rest.iter().filter(|c| !fixed.contains(c));
        if partition_by.iter().all(|c| first.contains(c))
            && order_by.iter().all(|c| rest.next() == Some(c))
        {
            return Ok(partition);
        }
    }
    error(format!(
        "the PARTITION BY, then the ORDER BY, must be the first columns of {}'s key, {}",
        table.reference.called(),
        table.key()
    ))
}

/// The columns of `table` that `filter` fixes to one value, as `symbol = 'A' AND ...` does.
fn fixed(filter: &syntax::Expr, table: Table) -> Vec<usize> {
    let mut fixed = Vec::new();
    let mut parts = vec![filter];
    while let Some(part) = parts.pop() {
        let ExprKind::Call { function, arguments, .. } = &part.kind else { continue };
        match (function.as_str(), &arguments[..]) {
            ("logical_and", arguments) => parts.extend(arguments),
            ("equal", [a, b]) => {
                let is_constant = |expr: &syntax::Expr| {
                    !expr.walk().any(|part| matches!(part.kind, ExprKind::Column(_)))
                };
                fixed.extend(table.column(a).filter(|_| is_constant(b)));
                fixed.extend(table.column(b).filter(|_| is_constant(a)));
            }
            _ => {}
        }
    }
    fixed
}

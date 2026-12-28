//! Checks a `SELECT`, and so an `EXPLAIN` of one.

use super::expr::{
    Table, constant, has_aggregate, no_aggregate, no_nested_aggregate, no_window, reads_rows,
    resolved, resolved_window, uncovered,
};
use super::join::{self, Join, Matched};
use super::window::{self, WindowCall};
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::syntax::{self, ExprKind, Name, OrderItem, Projection, Query, SelectItem, WindowSpec};

/// A query's values, each column with its table (see `resolved`).
pub(crate) struct CheckedQuery<'t> {
    pub join: Option<Join<'t>>,
    /// Each call with an `OVER` in its values, once.
    pub windows: Vec<WindowCall<'t>>,
    /// With `*` as one item per column.
    pub items: Vec<SelectItem<'t>>,
    pub filter: Option<syntax::Expr<'t>>,
    /// The `GROUP BY`'s values; none for a `SELECT sum(x)` without one, which makes one group of
    /// every row. `None` if the rows aren't grouped.
    pub group_by: Option<Vec<syntax::Expr<'t>>>,
    pub order_by: Vec<OrderItem<'t>>,
}

/// Checks `query`, of `tables`: its own, then the one it joins, if any.
///
/// # Errors
/// At the first rule it breaks.
pub(crate) fn check<'t>(
    query: &Query<'t>,
    tables: &[Table<'_, 't>],
    functions: &Functions,
) -> Result<CheckedQuery<'t>, Error<'t>> {
    let mut named: Vec<(Name, WindowSpec)> = Vec::with_capacity(query.windows.len());
    for (name, spec) in &query.windows {
        if named.iter().any(|(other, _)| other == name) {
            let message = format!("two windows are called '{}'", name.name);
            return Err(Error::new(ErrorKind::Invalid, name.text, message));
        }
        let spec = resolved_window(spec, tables, &named)?;
        named.push((name.clone(), spec));
    }
    let resolved = |expr: &syntax::Expr<'t>| resolved(expr, tables, &named);
    let filter = query.filter.as_ref().map(resolved).transpose()?;
    let join = match (&query.join, tables) {
        (Some(join), [left, right]) => {
            Some(join::check(join, *left, *right, filter.as_ref(), functions)?)
        }
        _ => None,
    };

    // `SELECT *` has no `GROUP BY`.
    if let Projection::All(star) = &query.projection
        && !query.group_by.is_empty()
    {
        return Err(Error::new(
            ErrorKind::Invalid,
            *star,
            "can't group a SELECT *: name its values".to_string(),
        ));
    }

    // SELECT and ORDER BY values: aggregates allowed, but not nested.
    let mut items = items(&query.projection, tables, join.as_ref());
    for item in &mut items {
        item.expr = resolved(&item.expr)?;
        no_nested_aggregate(&item.expr, functions)?;
    }
    let mut order_by = query.order_by.clone();
    for order in &mut order_by {
        order.expr = resolved(&order.expr)?;
        no_nested_aggregate(&order.expr, functions)?;
        reads_rows(&order.expr, "ORDER BY", functions)?;
    }

    // WHERE and GROUP BY values are of a row: no aggregates.
    let mut group_by = query.group_by.clone();
    for key in &mut group_by {
        *key = resolved(key)?;
        no_aggregate(key, functions)?;
        reads_rows(key, "GROUP BY", functions)?;
    }
    if let Some(filter) = &filter {
        no_aggregate(filter, functions)?;
        no_window(filter, "as the WHERE chooses the rows it reads")?;
    }

    let values = items.iter().map(|item| &item.expr).chain(&group_by);
    let values = values.chain(order_by.iter().map(|order| &order.expr));
    let windows = window::calls(values, filter.as_ref(), tables[0], functions)?;

    // Grouped, it reads columns only through its `GROUP BY` values and aggregates.
    let grouped = !group_by.is_empty()
        || items.iter().any(|item| has_aggregate(&item.expr, functions))
        || order_by.iter().any(|order| has_aggregate(&order.expr, functions));
    if grouped {
        let values = items.iter().map(|item| &item.expr);
        let mut values = values.chain(order_by.iter().map(|order| &order.expr));
        if let Some(read) = values.find_map(|value| uncovered(value, &group_by, functions)) {
            let name = match &read.kind {
                ExprKind::Column(name) => name.clone(),
                _ => read.to_string(),
            };
            return Err(Error::new(
                ErrorKind::Invalid,
                read.text,
                format!(
                    "'{name}' must be in the GROUP BY or inside an aggregate, as the SELECT is \
                     grouped"
                ),
            ));
        }
    }

    if let Some(limit) = &query.limit {
        constant(limit, functions)?;
    }
    let group_by = grouped.then_some(group_by);
    Ok(CheckedQuery { join, windows, items, filter, group_by, order_by })
}

/// The items of `projection`, with `*` as one item per column of `tables`, but for those a `join`
/// makes equal to one of the first table's. One with a name the first table has too is named with its
/// table's, as `q.ts`. Each points at the `*`, for errors.
fn items<'t>(
    projection: &Projection<'t>,
    tables: &[Table<'_, 't>],
    join: Option<&Join<'t>>,
) -> Vec<SelectItem<'t>> {
    let star = match projection {
        Projection::All(star) => *star,
        Projection::Named(items) => return items.clone(),
    };
    let mut items: Vec<SelectItem> = Vec::new();
    for (i, table) in tables.iter().enumerate() {
        let matched = join.filter(|_| i > 0).map_or(&[][..], |join| &join.matched);
        let is_same = |c: usize| {
            let mut key = table.schema.key().iter().zip(matched);
            key.any(|(&k, matched)| k == c && matches!(matched, Matched::Column(_)))
        };
        for (c, column) in table.schema.columns().iter().enumerate() {
            if is_same(c) {
                continue;
            }
            let qualifier = table.reference.called().to_string();
            let named =
                |item: &SelectItem| item.alias.as_ref().is_some_and(|a| a.name == column.name);
            let name = if items.iter().any(named) {
                format!("{qualifier}.{}", column.name)
            } else {
                column.name.clone()
            };
            let value = ExprKind::Column(column.name.clone());
            let value = Box::new(syntax::Expr { kind: value, text: star });
            items.push(SelectItem {
                expr: syntax::Expr { kind: ExprKind::Qualified { qualifier, value }, text: star },
                alias: Some(Name { name, text: star }),
            });
        }
    }
    items
}

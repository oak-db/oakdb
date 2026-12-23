//! Checks a `SELECT`, and so an `EXPLAIN` of one.

use super::expr::{
    Table, constant, has_aggregate, no_aggregate, no_nested_aggregate, reads_rows, resolved,
    uncovered,
};
use super::join;
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::syntax::{self, ExprKind, Name, OrderItem, Projection, Query, SelectItem};
use crate::typed;

/// A query's values, each column with its table (see `resolved`), and whether it's grouped.
pub(crate) struct CheckedQuery<'t> {
    pub join: Option<typed::Join>,
    /// With `*` as one item per column.
    pub items: Vec<SelectItem<'t>>,
    pub filter: Option<syntax::Expr<'t>>,
    pub group_by: Vec<syntax::Expr<'t>>,
    pub order_by: Vec<OrderItem<'t>>,
    /// It has a `GROUP BY` or an aggregate.
    pub grouped: bool,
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
    let resolved = |expr: &syntax::Expr<'t>| resolved(expr, tables);
    let join = match (&query.join, tables) {
        (Some(join), [left, right]) => Some(join::check(join, *left, *right)?),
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
    let filter = query.filter.as_ref().map(resolved).transpose()?;
    if let Some(filter) = &filter {
        no_aggregate(filter, functions)?;
    }

    // Grouped, it reads columns only through its `GROUP BY` values and aggregates.
    let grouped = !group_by.is_empty()
        || items.iter().any(|item| has_aggregate(&item.expr, functions))
        || order_by.iter().any(|order| has_aggregate(&order.expr, functions));
    if grouped {
        let values = items.iter().map(|item| &item.expr);
        let mut values = values.chain(order_by.iter().map(|order| &order.expr));
        if let Some(column) = values.find_map(|value| uncovered(value, &group_by, functions))
            && let ExprKind::Column(name) = &column.kind
        {
            return Err(Error::new(
                ErrorKind::Invalid,
                column.text,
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
    Ok(CheckedQuery { join, items, filter, group_by, order_by, grouped })
}

/// The items of `projection`, with `*` as one item per column of `tables`, but for those a `join`
/// makes the same as the first table's. One with a name the first table has too is named with its
/// table's, as `q.ts`. Each points at the `*`, for errors.
fn items<'t>(
    projection: &Projection<'t>,
    tables: &[Table<'_, 't>],
    join: Option<&typed::Join>,
) -> Vec<SelectItem<'t>> {
    let star = match projection {
        Projection::All(star) => *star,
        Projection::Named(items) => return items.clone(),
    };
    let mut items: Vec<SelectItem> = Vec::new();
    for (i, table) in tables.iter().enumerate() {
        let same = if i == 0 { 0 } else { join.map_or(0, |join| join.equal) };
        for (c, column) in table.schema.columns().iter().enumerate() {
            if table.schema.key()[..same].contains(&c) {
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

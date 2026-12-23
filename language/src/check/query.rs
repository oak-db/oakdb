//! Checks a `SELECT`, and so an `EXPLAIN` of one.

use super::expr::{
    constant, has_aggregate, no_aggregate, no_nested_aggregate, reads_rows, resolved, uncovered,
};
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::schema::ColumnSchema;
use crate::syntax::{self, ExprKind, Name, OrderItem, Projection, Query, SelectItem};

/// A query's values, each column by its name alone, and whether it's grouped.
pub(crate) struct CheckedQuery<'t> {
    /// With `*` as one item per column.
    pub items: Vec<SelectItem<'t>>,
    pub filter: Option<syntax::Expr<'t>>,
    pub group_by: Vec<syntax::Expr<'t>>,
    pub order_by: Vec<OrderItem<'t>>,
    /// It has a `GROUP BY` or an aggregate.
    pub grouped: bool,
}

/// Checks `query`, from a table of `columns`.
///
/// # Errors
/// At the first rule it breaks.
pub(crate) fn check<'t>(
    query: &Query<'t>,
    columns: &[ColumnSchema],
    functions: &Functions,
) -> Result<CheckedQuery<'t>, Error<'t>> {
    let resolved = |expr: &syntax::Expr<'t>| resolved(expr, &query.table, columns);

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
    let mut items = items(&query.projection, columns);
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
    Ok(CheckedQuery { items, filter, group_by, order_by, grouped })
}

/// The items of `projection`, with `*` as one item per column of `columns`. Each points at the `*`,
/// for errors.
fn items<'t>(projection: &Projection<'t>, columns: &[ColumnSchema]) -> Vec<SelectItem<'t>> {
    match projection {
        Projection::All(star) => columns
            .iter()
            .map(|column| SelectItem {
                expr: syntax::Expr { kind: ExprKind::Column(column.name.clone()), text: *star },
                alias: Some(Name { name: column.name.clone(), text: *star }),
            })
            .collect(),
        Projection::Named(items) => items.clone(),
    }
}

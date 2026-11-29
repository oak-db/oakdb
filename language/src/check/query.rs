//! Checks a `SELECT`, and so an `EXPLAIN` of one.

use super::expr::{
    columns_exist, constant, has_aggregate, no_aggregate, no_nested_aggregate, reads_rows,
    uncovered,
};
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::schema::ColumnSchema;
use crate::syntax::{self, ExprKind, Name, Projection, Query, SelectItem};

/// The expanded items, and whether the query is grouped.
pub(crate) struct CheckedQuery<'t> {
    /// With `*` as one item per column.
    pub items: Vec<SelectItem<'t>>,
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
    let table = &query.table.name;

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
    let items = items(&query.projection, columns);
    for item in &items {
        columns_exist(&item.expr, columns, table)?;
        no_nested_aggregate(&item.expr, functions)?;
    }
    for order in &query.order_by {
        columns_exist(&order.expr, columns, table)?;
        no_nested_aggregate(&order.expr, functions)?;
        reads_rows(&order.expr, "ORDER BY", functions)?;
    }

    // WHERE and GROUP BY values are of a row: no aggregates.
    for key in &query.group_by {
        columns_exist(key, columns, table)?;
        no_aggregate(key, functions)?;
        reads_rows(key, "GROUP BY", functions)?;
    }
    if let Some(filter) = &query.filter {
        columns_exist(filter, columns, table)?;
        no_aggregate(filter, functions)?;
    }

    // Grouped, it reads columns only through its `GROUP BY` values and aggregates.
    let grouped = !query.group_by.is_empty()
        || items.iter().any(|item| has_aggregate(&item.expr, functions))
        || query.order_by.iter().any(|order| has_aggregate(&order.expr, functions));
    if grouped {
        let values = items.iter().map(|item| &item.expr);
        let mut values = values.chain(query.order_by.iter().map(|order| &order.expr));
        if let Some(column) = values.find_map(|value| uncovered(value, &query.group_by, functions))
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
    Ok(CheckedQuery { items, grouped })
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

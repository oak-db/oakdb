//! A `SELECT` resolved against its tables: what it reads of them, and what it computes from that.

use super::summary::Summary;
use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::interpreter::group::{Group, GroupBuilder};
use crate::interpreter::tables::Tables;
use crate::interpreter::window::{Gather, GatherBuilder};
use crate::interpreter::{eval, output, parts, ranges, row};
use crate::jit::{self, AggregateQuery, RowQuery, Slot};
use crate::table::{ColumnRange, Ranges};
use language::functions::Functions;
use language::typed::{self, ValueInput};
use language::types::DataType;
use std::sync::Arc;
use storage::row::{Layout, RowFields};

/// A `SELECT` resolved against its tables, ready to compile.
pub(super) struct Plan {
    /// Those of a row it reads: its tables', with the values of its calls with an `OVER`.
    fields: RowFields,
    filter: Option<jit::Expr>,
    /// For calls with an `OVER`, what's read of the tables: then the query reads that instead, and
    /// has no `filter` of its own.
    pub gather: Option<Gather>,
    /// What the `WHERE` can let through, which is all the scan reads.
    pub ranges: Ranges,
    pub output: Output,
    /// The bodies of the functions its values call that have one.
    pub bodies: Bodies,
    /// Whether each `ORDER BY` value sorts largest first; empty without one, or if the scan's
    /// order is already the one it asks for.
    pub descending: Vec<bool>,
    /// The result's columns, named as written, or as `AS` says.
    pub columns: Vec<output::ResultColumn>,
    /// The most rows the result may have.
    pub limit: usize,
}

/// What a `Plan`'s query outputs.
pub(super) enum Output {
    /// These values of each row.
    Rows(Vec<jit::Expr>),
    /// What `slots` come to for each group of rows with the same `keys`, or for all of them without
    /// keys. `summary` is the result's row to compute from them.
    Aggregates { keys: Vec<jit::Expr>, slots: Vec<Slot>, summary: Summary },
}

impl Output {
    fn of_query(&self) -> jit::Output<'_> {
        match self {
            Output::Rows(values) => jit::Output::Rows(values),
            Output::Aggregates { keys, slots, .. } => jit::Output::Aggregates { keys, slots },
        }
    }
}

impl Plan {
    /// The plan of `select` over `tables`, calling `functions`.
    pub(super) fn new(
        tables: &Tables,
        select: &typed::Select,
        functions: &Functions,
    ) -> Result<Self, ExecuteError> {
        let fields = tables.fields();
        let mut bodies = Bodies::default();
        let filter = match &select.filter {
            Some(filter) => {
                Some(eval::prepare(&row::expr(filter), "WHERE", functions, &mut bodies)?)
            }
            None => None,
        };
        let types: Vec<DataType> = fields.columns().iter().map(|field| field.data_type()).collect();
        let ranges = ranges::extract(filter.as_ref(), tables.key(), &types);

        let visible = select.items.len();
        let mut descending: Vec<bool> =
            select.order_by.iter().map(|order| order.descending).collect();
        let output = if let Some(group_by) = &select.group_by {
            // A call with an `OVER` can always be `NULL`.
            let nullable = (0..fields.columns().len())
                .map(|c| fields.is_nullable(c))
                .chain(select.windows.iter().map(|_| true));
            plan_groups(select, group_by, nullable.collect(), functions, &mut bodies)?
        } else {
            let mut values = plan_rows(select, functions, &mut bodies)?;
            if in_key_order(&values[visible..], &descending, tables.key(), &ranges) {
                values.truncate(visible);
                descending.clear();
            }
            Output::Rows(values)
        };
        let columns =
            select.items.iter().map(|item| output::column(&item.name, item.column_type)).collect();
        let limit = match &select.limit {
            Some(typed::WrittenExpr { expr, written }) => {
                let rows = eval::prepare(&row::expr(expr), written, functions, &mut bodies)?;
                eval::row_count(&rows, written, "a LIMIT", &bodies)?
            }
            None => usize::MAX,
        };
        // Clients ask for no rows to learn a table's columns, which shouldn't read any sstable.
        let ranges = if limit == 0 { Ranges::empty(types.len()) } else { ranges };
        let (fields, filter, gather) = if select.windows.is_empty() {
            (fields, filter, None)
        } else {
            let mut gather = GatherBuilder::new(fields, filter, functions, bodies.clone());
            for call in &select.windows {
                gather.add_call(call, tables.key())?;
            }
            let fields = gather.with_calls();
            let source = jit::Source {
                fields: &fields,
                input: None,
                filter: None,
                bodies: &bodies,
                functions,
            };
            let read = jit::Query { source, output: output.of_query() }.reads();
            let gather = gather.finish(&fields, &read)?;
            (fields, None, Some(gather))
        };
        Ok(Plan { fields, filter, gather, ranges, output, bodies, descending, columns, limit })
    }

    /// What the query reads: rows laid out as `input`, or runs of columns if it's `None`.
    fn source<'a>(
        &'a self,
        functions: &'a Functions,
        input: Option<&'a Layout>,
    ) -> jit::Source<'a> {
        jit::Source {
            fields: &self.fields,
            // Gathered rows are columns.
            input: if self.gather.is_some() { None } else { input },
            filter: self.filter.as_ref(),
            bodies: &self.bodies,
            functions,
        }
    }

    /// Every query it runs, over tables whose rows are laid out as `input`: first the one that
    /// reads the tables.
    pub(super) fn queries<'a>(
        &'a self,
        functions: &'a Functions,
        input: Option<&'a Layout>,
    ) -> Vec<jit::Query<'a>> {
        let mut queries = match &self.gather {
            Some(gather) => gather.queries(functions, input),
            None => Vec::new(),
        };
        let source = self.source(functions, input);
        queries.push(jit::Query { source, output: self.output.of_query() });
        queries
    }

    /// Compiles the query to run over each part, but not what a `Gather` runs before it.
    pub(super) fn compile(
        &self,
        functions: &Functions,
        input: Option<&Layout>,
    ) -> Result<parts::Query, String> {
        let source = self.source(functions, input);
        Ok(match &self.output {
            Output::Rows(values) => parts::Query::Rows {
                query: Arc::new(RowQuery::compile(source, values)?),
                columns: self.columns.clone(),
                descending: self.descending.clone(),
                limit: self.limit,
            },
            Output::Aggregates { keys, slots, .. } => {
                parts::Query::Aggregates(Arc::new(AggregateQuery::compile(source, keys, slots)?))
            }
        })
    }
}

/// The values `select`'s query computes: the result's, then what it's sorted by, each with its name
/// in an error.
fn written_values(
    select: &typed::Select,
) -> impl Iterator<Item = (&typed::Expr<ValueInput>, &str)> {
    let items = select.items.iter().map(|item| (&item.value, item.name.as_str()));
    items.chain(select.order_by.iter().map(|order| (&order.value, "ORDER BY")))
}

/// The values of each row of `select`, which doesn't group them. Adds the bodies they call.
fn plan_rows(
    select: &typed::Select,
    functions: &Functions,
    bodies: &mut Bodies,
) -> Result<Vec<jit::Expr>, ExecuteError> {
    let mut values = Vec::with_capacity(select.items.len() + select.order_by.len());
    for (value, name) in written_values(select) {
        values.push(eval::prepare(&row::expr(value), name, functions, bodies)?);
    }
    Ok(values)
}

/// What `select` outputs for each group of rows with the same `group_by`. Adds the bodies it calls.
///
/// - `nullable`: whether each column of a row can be `NULL`.
fn plan_groups(
    select: &typed::Select,
    group_by: &[typed::Expr<ValueInput>],
    nullable: Vec<bool>,
    functions: &Functions,
    bodies: &mut Bodies,
) -> Result<Output, ExecuteError> {
    let mut keys = Vec::with_capacity(group_by.len());
    for key in group_by {
        keys.push(eval::prepare(&row::expr(key), "GROUP BY", functions, bodies)?);
    }
    let mut group = GroupBuilder::new(functions, nullable, bodies);
    for (value, name) in written_values(select) {
        group.add(value, name)?;
    }
    let Group { slots, values } = group.finish()?;
    let summary = Summary { values, visible: select.items.len(), keys: keys.len() };
    Ok(Output::Aggregates { keys, slots, summary })
}

/// Whether rows in the order of their key columns, `key`, are already sorted by `values`, each
/// `descending` or not. A column that `ranges` fix to one value doesn't affect the order.
fn in_key_order(values: &[jit::Expr], descending: &[bool], key: &[usize], ranges: &Ranges) -> bool {
    let fixed = |c: usize| {
        // The value of a call with an `OVER` comes after the tables' columns.
        let range = ranges.columns.get(c);
        range.is_some_and(|ColumnRange { low, high }| low.is_some() && low == high)
    };
    let mut key = key.iter().filter(|&&c| !fixed(c));
    for (value, descending) in values.iter().zip(descending) {
        let jit::Expr::Input(jit::Input::Column(c)) = value else { return false };
        if fixed(*c) {
            continue;
        }
        match key.next() {
            Some(next) if next == c && !descending => {}
            Some(_) => return false,
            None => return true, // no two rows have the same key, so nothing is left to sort
        }
    }
    true
}

//! Analysing a statement: checking it follows the language's rules (see `check`), then typing its
//! values (see `typing`), into the `typed::Statement` the engine runs.

use crate::check;
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::schema::{ColumnSchema, TableSchema};
use crate::syntax::{self, ExprKind, Query, Text};
use crate::typed::{self, Expr, Item, ValueInput, WrittenExpr};
use crate::types::DataType;
use crate::typing::{self, LeafLookup};

/// The context a statement is analysed and executed in, which the engine must provide.
pub trait Context {
    /// The schema of the table `name`, if there's one.
    fn table(&self, name: &str) -> Option<&TableSchema>;

    /// Every function a statement can call.
    fn functions(&self) -> &Functions;
}

/// Checks and types `statement` in `context`.
///
/// # Errors
/// At the first rule it breaks (see `check`), or the first value of a type its use doesn't take.
pub fn statement<'t, C: Context>(
    statement: &syntax::Statement<'t>,
    context: &C,
) -> Result<typed::Statement, Error<'t>> {
    let functions = context.functions();
    Ok(match &statement.kind {
        syntax::StatementKind::Select(query) => typed::Statement::Select(select(query, context)?),
        syntax::StatementKind::Explain(query) => typed::Statement::Explain(select(query, context)?),
        syntax::StatementKind::ExplainAnalyze(query) => {
            typed::Statement::ExplainAnalyze(select(query, context)?)
        }
        syntax::StatementKind::Insert { table, columns, rows } => {
            let schema = check::table(context, table)?;
            let value_of = check::insert(table, schema, columns.as_deref(), rows, functions)?;
            // Types each row's values, in the table's column order: `value_of[i]` is where column
            // `i`'s value is in the row as written, which may list the columns in another order. One
            // it leaves out is `NULL`.
            let rows = rows
                .iter()
                .map(|row| {
                    schema
                        .columns()
                        .iter()
                        .zip(&value_of)
                        .map(|(column, &value)| {
                            let Some(value) = value else {
                                let expr = Expr::Null(column.data_type());
                                return Ok(WrittenExpr { expr, written: "NULL".to_string() });
                            };
                            // An error points at the column's name in the INSERT, or at the table.
                            let named =
                                columns.iter().flatten().find(|name| name.name == column.name);
                            let at = named.map_or(table.text, |name| name.text);
                            constant_of(&row[value], column, at, functions)
                        })
                        .collect()
                })
                .collect::<Result<_, _>>()?;
            typed::Statement::Insert { table: table.name.clone(), rows }
        }
        syntax::StatementKind::Delete { table, filter } => {
            typed::Statement::Delete(select(&delete_query(table, filter, context)?, context)?)
        }
        syntax::StatementKind::CreateTable { table, columns, key, storage, compression } => {
            check::no_table(context, table)?;
            let schema = check::schema(table, columns, key, *storage, *compression)?;
            typed::Statement::CreateTable { table: table.name.clone(), schema }
        }
        syntax::StatementKind::Flush { table } => {
            check::table(context, table)?;
            typed::Statement::Flush { table: table.name.clone() }
        }
        syntax::StatementKind::DropTable { table } => {
            check::table(context, table)?;
            typed::Statement::DropTable { table: table.name.clone() }
        }
        syntax::StatementKind::DescribeTable { table } => {
            check::table(context, table)?;
            typed::Statement::DescribeTable { table: table.name.clone() }
        }
        syntax::StatementKind::ShowTables => typed::Statement::ShowTables,
        syntax::StatementKind::ShowFunctions => {
            let mut functions: Vec<_> = functions
                .iter()
                .map(|(name, overloads)| (name.to_string(), overloads.clone()))
                .collect();
            functions.sort_by(|(a, _), (b, _)| a.cmp(b));
            typed::Statement::ShowFunctions { functions }
        }
        syntax::StatementKind::DescribeFunction { function } => {
            let Some(overloads) = functions.overloads(&function.name) else {
                return Err(Error::new(
                    ErrorKind::FunctionNotFound,
                    function.text,
                    format!("no such function '{}'", function.name),
                ));
            };
            typed::Statement::DescribeFunction { overloads: overloads.clone() }
        }
        syntax::StatementKind::CreateFunction { declaration } => typed::Statement::CreateFunction {
            name: declaration.name.name.clone(),
            overloads: functions.created(declaration)?,
        },
    })
}

/// Checks and types `query`, a `SELECT` from one of `context`'s tables.
///
/// # Errors
/// At the first rule it breaks, or the first value of a type its use doesn't take.
fn select<'t, C: Context>(query: &Query<'t>, context: &C) -> Result<typed::Select, Error<'t>> {
    let functions = context.functions();
    let mut tables = Vec::new();
    for reference in [&query.table].into_iter().chain(query.join.iter().map(|join| &join.table)) {
        tables.push(check::Table { reference, schema: check::table(context, &reference.name)? });
    }
    let checked = check::query(query, &tables, functions)?;
    let join = match (&query.join, &checked.join, &tables[..]) {
        (Some(written), Some(checked), [_, right]) => {
            Some(join(written, checked, right.schema, functions)?)
        }
        _ => None,
    };

    // A row's value reads its columns, which `check` left with their table's name: the first
    // table's, then the joined one's.
    let row = |expr: &syntax::Expr<'t>| -> LeafLookup<'t, ValueInput> {
        let ExprKind::Qualified { qualifier, value } = &expr.kind else { return Ok(None) };
        let ExprKind::Column(name) = &value.kind else { return Ok(None) };
        let columns = tables.iter().flat_map(|table| {
            table.schema.columns().iter().map(|column| (table.reference.called(), column))
        });
        let mut columns = columns.enumerate();
        let found = columns.find(|(_, (table, c))| table == qualifier && c.name == *name);
        Ok(found.map(|(i, (_, c))| (Expr::Input(ValueInput::Column(i)), c.data_type())))
    };
    let mut windows = Vec::with_capacity(checked.windows.len());
    let mut window_types = Vec::with_capacity(checked.windows.len());
    for call in &checked.windows {
        let (function, data_type) = window_function(&call.function, functions, &row)?;
        windows.push(typed::WindowCall { function, partition: call.partition });
        window_types.push(data_type);
    }
    // Past the `WHERE`, it reads them too, as the columns after its tables'.
    let columns: usize = tables.iter().map(|table| table.schema.columns().len()).sum();
    let row = |expr: &syntax::Expr<'t>| -> LeafLookup<'t, ValueInput> {
        match checked.windows.iter().position(|window| window.call == *expr) {
            Some(i) => Ok(Some((Expr::Input(ValueInput::Column(columns + i)), window_types[i]))),
            None => row(expr),
        }
    };
    let grouped = checked.group_by.is_some();
    let group_by = checked.group_by.unwrap_or_default();
    let mut keys = Vec::with_capacity(group_by.len());
    for key in &group_by {
        keys.push(typing::value(key, functions, &row)?);
    }
    // A group's value reads its keys, written as in the `GROUP BY`, and aggregates over it.
    let group = |expr: &syntax::Expr<'t>| -> LeafLookup<'t, ValueInput> {
        if let Some(i) = group_by.iter().position(|key| key == expr) {
            return Ok(Some((Expr::Input(ValueInput::Key(i)), keys[i].1)));
        }
        let aggregate = typing::aggregate(expr, functions, &row)?;
        Ok(aggregate
            .map(|(aggregate, t)| (Expr::Input(ValueInput::Aggregate(Box::new(aggregate))), t)))
    };
    let of_result: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, ValueInput> =
        if grouped { &group } else { &row };

    let mut items = Vec::with_capacity(checked.items.len());
    for item in &checked.items {
        let (value, column_type) = typing::value(&item.expr, functions, of_result)?;
        let name =
            item.alias.as_ref().map_or_else(|| item.expr.to_string(), |alias| alias.name.clone());
        items.push(Item { value, name, column_type });
    }
    let mut order_by = Vec::with_capacity(checked.order_by.len());
    for order in &checked.order_by {
        let (value, _) = typing::value(&order.expr, functions, of_result)?;
        order_by.push(typed::OrderItem { value, descending: order.descending });
    }

    let filter = match &checked.filter {
        Some(filter) => Some(typing::condition(filter, functions, &row)?),
        None => None,
    };

    let limit = query.limit.as_ref().map(|limit| row_count(limit, functions)).transpose()?;

    let table = query.table.name.name.clone();
    let group_by = grouped.then(|| keys.into_iter().map(|(key, _)| key).collect());
    Ok(typed::Select { table, join, windows, filter, group_by, items, order_by, limit })
}

/// Types `checked`, what `check` made of `written`, which joins a table of schema `right`.
///
/// # Errors
/// If a constant isn't of the type of the column it's compared with.
fn join<'t>(
    written: &syntax::Join<'t>,
    checked: &check::Join<'t>,
    right: &TableSchema,
    functions: &Functions,
) -> Result<typed::Join, Error<'t>> {
    let mut matched = Vec::with_capacity(checked.matched.len());
    for (&c, of_column) in right.key().iter().zip(&checked.matched) {
        matched.push(match of_column {
            check::Matched::Column(c) => typed::Matched::Column(*c),
            check::Matched::Constant(value) => {
                let data_type = right.columns()[c].data_type();
                let expr = typing::value_of(value, data_type, functions, &|_| Ok(None))?;
                typed::Matched::Constant(WrittenExpr { expr, written: value.to_string() })
            }
        });
    }
    Ok(typed::Join {
        table: written.table.name.name.clone(),
        matched,
        before: checked.before,
        strict: checked.strict,
        left: written.left,
    })
}

/// Types `function`, whose arguments' leaves `row` types.
///
/// # Errors
/// As `typing::value`, or if it's an aggregate without a `MERGE`.
fn window_function<'t>(
    function: &check::WindowFunction<'t>,
    functions: &Functions,
    row: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, ValueInput>,
) -> Result<(typed::WindowFunction, DataType), Error<'t>> {
    match function {
        check::WindowFunction::Lag { argument, offset } => {
            let (argument, data_type) = typing::value(argument, functions, row)?;
            let offset = offset.as_ref().map(|offset| row_count(offset, functions)).transpose()?;
            Ok((typed::WindowFunction::Lag { argument, offset }, data_type))
        }
        check::WindowFunction::Aggregate { call, frame } => {
            let (aggregate, data_type) = typing::aggregate(call, functions, row)?
                .expect("check passed only a lag or an aggregate");
            if !functions.merges(&aggregate) {
                let message = format!(
                    "{} can't have an OVER: only an aggregate with a MERGE can, as can those it's \
                     computed from",
                    aggregate.function
                );
                return Err(Error::new(ErrorKind::Invalid, call.text, message));
            }
            Ok((typed::WindowFunction::Aggregate { aggregate, frame: *frame }, data_type))
        }
    }
}

/// Types `expr`, a constant number of rows.
///
/// # Errors
/// If it isn't a `U64`.
fn row_count<'t>(expr: &syntax::Expr<'t>, functions: &Functions) -> Result<WrittenExpr, Error<'t>> {
    let count = typing::value_of(expr, DataType::U64, functions, &|_| Ok(None))?;
    Ok(WrittenExpr { expr: count, written: expr.to_string() })
}

/// The `SELECT` of a `DELETE`'s rows: of their key columns, in the key's order, where `filter`
/// holds.
///
/// # Errors
/// If there's no table `table`.
fn delete_query<'t, C: Context>(
    table: &syntax::Name<'t>,
    filter: &syntax::Expr<'t>,
    context: &C,
) -> Result<Query<'t>, Error<'t>> {
    let schema = check::table(context, table)?;
    let items = schema
        .key()
        .iter()
        .map(|&c| syntax::SelectItem {
            expr: syntax::Expr {
                kind: syntax::ExprKind::Column(schema.columns()[c].name.clone()),
                text: table.text,
            },
            alias: None,
        })
        .collect();
    Ok(Query {
        table: syntax::TableReference { name: table.clone(), alias: None },
        join: None,
        projection: syntax::Projection::Named(items),
        filter: Some(filter.clone()),
        group_by: Vec::new(),
        windows: Vec::new(),
        order_by: Vec::new(),
        limit: None,
    })
}

/// Types `expr`, a constant, as a value of `column`: `date('2024-01-15')` as its `TIME`, and `2 * 3`
/// in a `U8` column as a `U8`. An error labels `at`, where the column is written, with its
/// type.
///
/// # Errors
/// If it isn't of the column's type, or it's a string the column can't hold, or a `NULL` in one
/// that isn't nullable.
fn constant_of<'t>(
    expr: &syntax::Expr<'t>,
    column: &ColumnSchema,
    at: Text<'t>,
    functions: &Functions,
) -> Result<WrittenExpr, Error<'t>> {
    let of_column =
        |error: Error<'t>| error.add_label(at, format!("{}: {}", column.name, column.column_type));
    let typed =
        typing::value_of(expr, column.data_type(), functions, &|_| Ok(None)).map_err(of_column)?;
    // Check a literal now, so an error can point at it. A computed value is checked when it runs.
    match &typed {
        Expr::Constant(value) => column.check(Some(value), Some(expr.text)).map_err(of_column)?,
        Expr::Null(_) => column.check(None, Some(expr.text)).map_err(of_column)?,
        _ => {}
    }
    Ok(WrittenExpr { expr: typed, written: expr.to_string() })
}

mod direct_insert;
mod eval;
mod group;
mod key_range;
mod order;
mod output;
mod profile;
mod select;
mod show;
mod state;

pub use direct_insert::direct_insert;
pub use output::{MAX_RESULT_BYTES, ResultStream};
pub use state::EngineState;

use crate::error::ExecuteError;
use crate::storage::TableSchema;
use api::engine::v1::{self as proto, ErrorCode};
use language::functions::Functions;
use language::typed;
use language::{Context, syntax};
use proto::StatementResult;
use state::TableState;
use std::sync::Arc;
use tokio::sync::mpsc;

/// What a statement that ran comes to.
pub enum Outcome {
    /// It ran with no result set, writing `rows_affected` rows.
    Ran { rows_affected: u64 },
    /// A result set, whole.
    Rows(proto::RowSet),
    /// Text to show as it is, as `EXPLAIN`'s.
    Text(String),
}

impl Outcome {
    /// How many rows it wrote.
    pub fn rows_affected(&self) -> u64 {
        match self {
            Outcome::Ran { rows_affected } => *rows_affected,
            Outcome::Rows(_) | Outcome::Text(_) => 0,
        }
    }

    /// How many rows its result has.
    pub fn rows_returned(&self) -> u64 {
        match self {
            Outcome::Rows(rows) => rows.batch.as_ref().map_or(0, output::rows) as u64,
            Outcome::Ran { .. } | Outcome::Text(_) => 0,
        }
    }
}

/// Parses `input`, which must be exactly one statement.
///
/// # Errors
/// A syntax error, or not exactly one statement.
pub fn parse(input: &str) -> Result<syntax::Statement<'_>, ExecuteError> {
    let mut statements = language::parse_statements(syntax::Source::Input(input))?.into_iter();
    match (statements.next(), statements.next()) {
        (Some(statement), None) => Ok(statement),
        (None, _) => {
            Err(ExecuteError::new(ErrorCode::Syntax, "the request has no statement".to_string()))
        }
        (Some(_), Some(_)) => {
            Err(ExecuteError::new(ErrorCode::Invalid, "a request is one statement".to_string()))
        }
    }
}

/// The tables a statement names and the engine's functions, as of its analysis.
pub struct StatementContext {
    tables: Vec<Arc<TableState>>,
    functions: Arc<Functions>,
    /// Held by a `CREATE FUNCTION` until it has run, so no other one changes the functions
    /// meanwhile (see `EngineState::creating`).
    _creating: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl StatementContext {
    /// The table `name`, if the statement names it and it exists.
    fn find(&self, name: &str) -> Option<&TableState> {
        self.tables.iter().find(|table| table.name() == name).map(AsRef::as_ref)
    }

    /// The table `name`. The analysis checked it exists.
    fn table_state(&self, name: &str) -> &TableState {
        self.find(name).expect("the analysis found every table the statement names")
    }
}

impl Context for StatementContext {
    fn table(&self, name: &str) -> Option<&TableSchema> {
        Some(self.find(name)?.schema())
    }

    fn functions(&self) -> &Functions {
        &self.functions
    }
}

/// Analyses `statement` against the tables it names and the engine's functions now (see
/// `language::analyze`). Returns it with that context, to run in.
///
/// # Errors
/// Why the statement can't run, as the analysis tells.
pub async fn analyze(
    statement: &syntax::Statement<'_>,
    state: &EngineState,
) -> Result<(typed::Statement, StatementContext), ExecuteError> {
    let mut tables = Vec::new();
    for name in statement.tables() {
        // A missing table is left out, for the analysis to report.
        if let Ok(table) = state.get_table(name).await {
            tables.push(table);
        }
    }
    // Lock before reading the functions, so they don't change before this CREATE FUNCTION runs.
    let creating = match statement.kind {
        syntax::StatementKind::CreateFunction { .. } => Some(state.creating().await),
        _ => None,
    };
    let context = StatementContext { tables, functions: state.functions(), _creating: creating };
    let analysed = language::analyze(statement, &context)?;
    Ok((analysed, context))
}

/// Runs `statement` in the `context` `analyze` returned with it.
///
/// # Errors
/// Why the statement failed, or `ResultTooLarge` for a `SELECT` whose result is too large to send
/// whole.
pub async fn execute(
    statement: typed::Statement,
    context: &StatementContext,
    state: &EngineState,
) -> Result<Outcome, ExecuteError> {
    use typed::Statement;
    Ok(match statement {
        Statement::Insert { table, rows } => {
            let table = context.table_state(&table);
            Outcome::Ran { rows_affected: insert(table, &rows, &context.functions)? }
        }
        Statement::Delete { table, key } => {
            let table = context.table_state(&table);
            let key_column = &table.schema().columns()[table.schema().key_index()];
            let expr = group::row(&key.expr);
            let bodies = eval::bodies(&context.functions, [&expr])?;
            let key = eval::constant(&expr, &key.written, &bodies)?;
            key_column.check(&key, None)?;
            table.delete(key);
            Outcome::Ran { rows_affected: 1 }
        }
        Statement::Flush { table } => {
            let flushed = context.table_state(&table).flush().await;
            flushed.map_err(|e| ExecuteError::internal("flush", e))?;
            Outcome::Ran { rows_affected: 0 }
        }
        Statement::CreateTable { table, schema } => {
            state.create_table(table, schema).await?;
            Outcome::Ran { rows_affected: 0 }
        }
        Statement::DropTable { table } => {
            state.drop_table(&table).await?;
            Outcome::Ran { rows_affected: 0 }
        }
        Statement::Select(query) => {
            let table = context.table_state(&query.table);
            Outcome::Rows(select::select(table, &query, &context.functions).await?)
        }
        Statement::Explain(query) => {
            let table = context.table_state(&query.table);
            Outcome::Text(select::explain(table, &query, &context.functions)?)
        }
        Statement::ExplainAnalyze(query) => {
            let table = context.table_state(&query.table);
            Outcome::Text(select::explain_analyze(table, &query, &context.functions).await?)
        }
        Statement::ShowTables => Outcome::Rows(show::show_tables(state).await),
        Statement::DescribeTable { table } => {
            Outcome::Rows(show::describe_table(context.table_state(&table)))
        }
        Statement::ShowFunctions { functions } => Outcome::Rows(show::show_functions(&functions)),
        Statement::DescribeFunction { overloads } => {
            Outcome::Rows(show::describe_function(&overloads))
        }
        Statement::CreateFunction { name, overloads } => {
            state.add_function(name, overloads);
            Outcome::Ran { rows_affected: 0 }
        }
    })
}

/// Runs `query` in `context`, streaming its result to `tx` in batches as the scan produces them.
/// Returns the stream, so the caller can send its statistics last.
///
/// # Errors
/// Why the query failed, after whatever it had sent by then.
pub async fn stream_select<'a>(
    query: &typed::Select,
    context: &StatementContext,
    tx: &'a mpsc::Sender<Result<StatementResult, ExecuteError>>,
) -> Result<ResultStream<'a>, ExecuteError> {
    select::stream_select(context.table_state(&query.table), query, &context.functions, tx).await
}

/// Adds `rows`, each in the table's column order. Computes every row first, so a bad value inserts
/// nothing. Returns how many rows it added.
fn insert(
    table: &TableState,
    rows: &[Vec<typed::WrittenExpr>],
    functions: &Functions,
) -> Result<u64, ExecuteError> {
    let exprs: Vec<Vec<_>> = rows
        .iter()
        .map(|values| values.iter().map(|value| group::row(&value.expr)).collect())
        .collect();
    let bodies = eval::bodies(functions, exprs.iter().flatten())?;
    let columns = table.schema().columns();
    let mut computed = Vec::with_capacity(rows.len());
    for (values, exprs) in rows.iter().zip(&exprs) {
        let mut cells = Vec::with_capacity(columns.len());
        for ((column, value), expr) in columns.iter().zip(values).zip(exprs) {
            let constant = eval::constant(expr, &value.written, &bodies)?;
            column.check(&constant, None)?;
            cells.push(constant);
        }
        computed.push(cells);
    }
    let count = computed.len() as u64;
    table.insert(computed);
    Ok(count)
}

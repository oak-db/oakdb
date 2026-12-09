//! `SHOW` and `DESCRIBE`: the tables and functions there are.

use super::output::{self, column};
use super::state::{EngineState, TableState};
use crate::row::{DataType, Row, Value};
use api::engine::v1 as proto;
use language::functions::Overloads;

/// `SHOW TABLES`: one row per table, with how it's stored.
pub(super) async fn show_tables(state: &EngineState) -> proto::RowSet {
    let rows: Vec<Row> = state
        .tables()
        .await
        .into_iter()
        .map(|(name, storage)| Row(Box::new([Value::Text(name), Value::Text(storage.to_string())])))
        .collect();
    output::row_set(&text_columns(&["name", "storage"]), &rows)
}

/// `DESCRIBE TABLE`: one row per column, with its type, and whether it's the key or delta-encoded.
pub(super) fn describe_table(table_state: &TableState) -> proto::RowSet {
    let schema = table_state.schema();
    let columns = [
        column("name", DataType::Text),
        column("type", DataType::Text),
        column("key", DataType::Bool),
        column("delta", DataType::Bool),
    ];
    let rows: Vec<Row> = schema
        .columns()
        .iter()
        .enumerate()
        .map(|(i, c)| {
            Row(Box::new([
                Value::Text(c.name.clone()),
                Value::Text(c.column_type.to_string()),
                Value::Bool(i == schema.key_index()),
                Value::Bool(c.delta),
            ]))
        })
        .collect();
    output::row_set(&columns, &rows)
}

/// `SHOW FUNCTIONS`: one row per function, `functions` sorted by name: name, kind, source file and
/// its first declaration's doc.
pub(super) fn show_functions(functions: &[(String, Overloads)]) -> proto::RowSet {
    let rows: Vec<Row> = functions
        .iter()
        .map(|(name, overloads)| {
            Row(Box::new([
                Value::Text(name.clone()),
                Value::Text(overloads.kind().to_string()),
                Value::Text(overloads.origin().to_string()),
                Value::Text(overloads.descriptions()[0].doc.clone().unwrap_or_default()),
            ]))
        })
        .collect();
    output::row_set(&text_columns(&["name", "kind", "source", "doc"]), &rows)
}

/// `DESCRIBE FUNCTION`: one row per declaration of `overloads`: as written, its source file and
/// its doc.
pub(super) fn describe_function(overloads: &Overloads) -> proto::RowSet {
    let rows: Vec<Row> = overloads
        .descriptions()
        .into_iter()
        .map(|description| {
            Row(Box::new([
                Value::Text(description.text.clone()),
                Value::Text(overloads.origin().to_string()),
                Value::Text(description.doc.clone().unwrap_or_default()),
            ]))
        })
        .collect();
    output::row_set(&text_columns(&["declaration", "source", "doc"]), &rows)
}

/// A `TEXT` column of each of `names`.
fn text_columns(names: &[&str]) -> Vec<output::ResultColumn> {
    names.iter().map(|name| column(name, DataType::Text)).collect()
}

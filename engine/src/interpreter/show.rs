//! `SHOW` and `DESCRIBE`: the tables and functions there are.

use super::output::{self, column};
use super::state::{EngineState, TableState};
use crate::row::{DataType, Row, Value, ValueRef};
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

/// `DESCRIBE TABLE`: one row per column, with its type, and whether it's in the key or
/// delta-encoded; then a row of the key, as `KEY (symbol, ts)` writes it.
pub(super) fn describe_table(table_state: &TableState) -> proto::RowSet {
    let schema = table_state.schema();
    let columns = [
        column("name", DataType::Text),
        column("type", DataType::Text),
        column("key", DataType::Bool),
        column("delta", DataType::Bool),
    ];
    let mut batch = output::Batch::new(&columns);
    for (i, c) in schema.columns().iter().enumerate() {
        let column_type = c.column_type.to_string();
        batch.push([
            Some(ValueRef::Text(&c.name)),
            Some(ValueRef::Text(&column_type)),
            Some(ValueRef::Bool(schema.key().contains(&i))),
            Some(ValueRef::Bool(c.delta)),
        ]);
    }
    let key: Vec<&str> = schema.key().iter().map(|&c| schema.columns()[c].name.as_str()).collect();
    let key = format!("({})", key.join(", "));
    batch.push([Some(ValueRef::Text("KEY")), Some(ValueRef::Text(&key)), None, None]);
    proto::RowSet { schema: Some(output::schema(&columns)), batch: Some(batch.into_proto()) }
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

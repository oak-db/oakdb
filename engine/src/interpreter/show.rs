//! `SHOW` and `DESCRIBE`: the tables and functions there are.

use super::output::{self, column};
use super::state::{EngineState, TableState};
use crate::row::{DataType, Row, Value, ValueRef};
use crate::storage::Storage;
use api::engine::v1 as proto;
use language::functions::Overloads;

/// `SHOW TABLES`: one row per table, with how it's stored.
pub(super) async fn show_tables(state: &EngineState) -> proto::RowSet {
    let rows: Vec<Row> = state
        .tables()
        .await
        .into_iter()
        .map(|(name, storage)| text_row([name, storage.to_string()]))
        .collect();
    output::row_set(&text_columns(&["name", "storage"]), &rows)
}

/// `DESCRIBE TABLE`: one row per column, with its type, whether it's nullable or in the key,
/// and how it's stored. Then a row of the key, as `KEY (symbol, ts)` writes it, and one of the table's storage
/// and compression. A row table's columns are compressed together, so they have none of their own.
pub(super) fn describe_table(table_state: &TableState) -> proto::RowSet {
    let schema = table_state.schema();
    let columns = [
        column("name", DataType::Text),
        column("type", DataType::Text),
        column("nullable", DataType::Bool),
        column("key", DataType::Bool),
        column("codec", DataType::Text),
        column("compress", DataType::Text),
    ];
    let mut batch = output::Batch::new(&columns);
    let columnar = schema.storage() == Storage::Columnar;
    for (i, c) in schema.columns().iter().enumerate() {
        let column_type = c.column_type.to_string();
        let codecs: Vec<String> = c.codecs.iter().map(ToString::to_string).collect();
        let codecs = codecs.join(", ");
        let compression = c.compression.unwrap_or(schema.compression()).to_string();
        batch.push([
            Some(ValueRef::Text(&c.name)),
            Some(ValueRef::Text(&column_type)),
            Some(ValueRef::Bool(c.nullable)),
            Some(ValueRef::Bool(schema.key().contains(&i))),
            (!codecs.is_empty()).then_some(ValueRef::Text(&codecs)),
            columnar.then_some(ValueRef::Text(&compression)),
        ]);
    }
    let key: Vec<&str> = schema.key().iter().map(|&c| schema.columns()[c].name.as_str()).collect();
    let key = format!("({})", key.join(", "));
    batch.push([Some(ValueRef::Text("KEY")), Some(ValueRef::Text(&key)), None, None, None, None]);
    let storage = schema.storage().to_string();
    let compression = schema.compression().to_string();
    batch.push([
        Some(ValueRef::Text("TABLE")),
        Some(ValueRef::Text(&storage)),
        None,
        None,
        None,
        Some(ValueRef::Text(&compression)),
    ]);
    proto::RowSet { schema: Some(output::schema(&columns)), batch: Some(batch.into_proto()) }
}

/// `SHOW FUNCTIONS`: one row per function, `functions` sorted by name: name, kind, source file and
/// its first declaration's doc.
pub(super) fn show_functions(functions: &[(String, Overloads)]) -> proto::RowSet {
    let rows: Vec<Row> = functions
        .iter()
        .map(|(name, overloads)| {
            text_row([
                name.clone(),
                overloads.kind().to_string(),
                overloads.origin().to_string(),
                overloads.descriptions()[0].doc.clone().unwrap_or_default(),
            ])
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
            text_row([
                description.text.clone(),
                overloads.origin().to_string(),
                description.doc.clone().unwrap_or_default(),
            ])
        })
        .collect();
    output::row_set(&text_columns(&["declaration", "source", "doc"]), &rows)
}

/// A `TEXT` column of each of `names`.
fn text_columns(names: &[&str]) -> Vec<output::ResultColumn> {
    names.iter().map(|name| column(name, DataType::Text)).collect()
}

/// A row of `texts`.
fn text_row<const N: usize>(texts: [String; N]) -> Row {
    Row(Box::new(texts.map(|text| Some(Value::Text(text)))))
}

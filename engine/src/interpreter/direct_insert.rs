//! The `DirectInsert` RPC: an `INSERT` of a columnar batch, with no statement to parse.

use super::output::{rows, values_len};
use super::state::EngineState;
use crate::error::ExecuteError;
use crate::row::{DataType, Value};
use crate::storage::ColumnSchema;
use api::engine::v1::{self as proto, ErrorCode};
use proto::column::Values;

/// Adds `batch`'s rows to `table`. `schema` lists every table column once, in any order, and the
/// batch has one column per schema entry. 8- and 16-bit integers come as 32-bit ones. Returns how
/// many rows it added.
///
/// # Errors
/// If any row is bad; then none is added.
pub async fn direct_insert(
    table: &str,
    schema: Option<proto::Schema>,
    batch: Option<proto::Batch>,
    state: &EngineState,
) -> Result<u64, ExecuteError> {
    let given = schema.unwrap_or_default().columns;
    let batch = batch.unwrap_or_default();
    let count = rows(&batch);
    if given.len() != batch.columns.len() {
        return Err(ExecuteError::new(
            ErrorCode::ColumnMismatch,
            format!(
                "the schema has {} columns, but the batch has {}",
                given.len(),
                batch.columns.len()
            ),
        ));
    }

    let table_state = state.get_table(table).await?;
    let schema = table_state.schema();
    // Its names aren't written in a statement, so there's nowhere for an error to point at.
    let names = given.iter().map(|c| (c.name.as_str(), None));
    let order = schema.positions(table_state.name(), names, None)?;
    // Each of the table's columns' values, in the table's order.
    let mut cells: Vec<Vec<Value>> = vec![Vec::new(); schema.columns().len()];
    for ((given, column), &c) in given.iter().zip(batch.columns).zip(&order) {
        let table_column = &schema.columns()[c];
        if given.data_type() != Some(table_column.data_type()) {
            return Err(ExecuteError::new(
                ErrorCode::TypeMismatch,
                format!(
                    "column '{}' is {} in table '{}', but is given as another type",
                    given.name,
                    table_column.column_type,
                    table_state.name()
                ),
            ));
        }
        let values = values_of(&given.name, column)?;
        if values_len(&values) != count {
            return Err(ExecuteError::new(
                ErrorCode::Invalid,
                format!(
                    "column '{}' has {} values, but the first column has {count}",
                    given.name,
                    values_len(&values)
                ),
            ));
        }
        cells[c] = column_cells(values, table_column)?;
    }

    // Built a column at a time, so each column's values are only moved, never copied.
    let mut rows: Vec<Vec<Value>> = (0..count).map(|_| Vec::with_capacity(cells.len())).collect();
    for column in cells {
        for (row, cell) in rows.iter_mut().zip(column) {
            row.push(cell);
        }
    }
    table_state.insert(rows);
    Ok(count as u64)
}

/// The values of `column`, the request's column `name`.
fn values_of(name: &str, column: proto::Column) -> Result<Values, ExecuteError> {
    if !column.null_rows.is_empty() {
        return Err(ExecuteError::new(
            ErrorCode::ColumnNotNullable,
            format!("column '{name}' has a NULL, but isn't nullable"),
        ));
    }
    column.values.ok_or_else(|| {
        ExecuteError::new(ErrorCode::Invalid, format!("column '{name}' has no values"))
    })
}

/// `values` as the values of `column`, rejecting any it can't hold.
fn column_cells(values: Values, column: &ColumnSchema) -> Result<Vec<Value>, ExecuteError> {
    let (name, column_type) = (&column.name, column.data_type());
    // A 32-bit integer, as a value of the narrower column type.
    let narrowed = |value: i64, number_type: DataType| {
        let number = match number_type {
            DataType::I8 => i8::try_from(value).ok().map(Value::I8),
            DataType::I16 => i16::try_from(value).ok().map(Value::I16),
            DataType::I32 => i32::try_from(value).ok().map(Value::I32),
            DataType::U8 => u8::try_from(value).ok().map(Value::U8),
            DataType::U16 => u16::try_from(value).ok().map(Value::U16),
            DataType::U32 => u32::try_from(value).ok().map(Value::U32),
            _ => unreachable!("narrowed to a type of 32 bits or fewer"),
        };
        number.ok_or_else(|| {
            ExecuteError::new(
                ErrorCode::OutOfRange,
                format!("{value} is out of range for column '{name}' ({column_type})"),
            )
        })
    };
    match (values, column_type) {
        (Values::F64s(v), DataType::F64) => Ok(v.values.into_iter().map(Value::F64).collect()),
        (Values::F32s(v), DataType::F32) => Ok(v.values.into_iter().map(Value::F32).collect()),
        (Values::I32s(v), t @ (DataType::I8 | DataType::I16 | DataType::I32)) => {
            v.values.into_iter().map(|v| narrowed(v.into(), t)).collect()
        }
        (Values::U32s(v), t @ (DataType::U8 | DataType::U16 | DataType::U32)) => {
            v.values.into_iter().map(|v| narrowed(v.into(), t)).collect()
        }
        (Values::I64s(v), DataType::I64) => Ok(v.values.into_iter().map(Value::I64).collect()),
        (Values::U64s(v), DataType::U64) => Ok(v.values.into_iter().map(Value::U64).collect()),
        (Values::Bools(v), DataType::Bool) => Ok(v.values.into_iter().map(Value::Bool).collect()),
        (Values::U64s(v), DataType::Time(unit)) => {
            Ok(v.values.into_iter().map(|time| Value::Time { time, unit }).collect())
        }
        (Values::Strings(v), DataType::Text) => v
            .values
            .into_iter()
            .map(|text| {
                let value = Value::Text(text);
                column.check(&value, None)?;
                Ok(value)
            })
            .collect(),
        (Values::Bytes(v), DataType::Blob) => v
            .values
            .into_iter()
            .map(|blob| {
                let value = Value::Blob(blob);
                column.check(&value, None)?;
                Ok(value)
            })
            .collect(),
        (Values::Bytes(v), DataType::Uuid) => v
            .values
            .into_iter()
            .map(|bytes| match bytes.as_slice().try_into() {
                Ok(uuid) => Ok(Value::Uuid(u128::from_be_bytes(uuid))),
                Err(_) => Err(ExecuteError::new(
                    ErrorCode::OutOfRange,
                    format!("column '{name}' is a uuid, of 16 bytes: got {}", bytes.len()),
                )),
            })
            .collect(),
        (values, _) => Err(ExecuteError::new(
            ErrorCode::TypeMismatch,
            format!("column '{name}' is {column_type}, got {} values", kind(&values)),
        )),
    }
}

/// What kind of values these are, for messages.
fn kind(values: &Values) -> &'static str {
    match values {
        Values::F64s(_) => "f64",
        Values::F32s(_) => "f32",
        Values::I32s(_) => "32-bit signed",
        Values::U32s(_) => "32-bit unsigned",
        Values::I64s(_) => "i64",
        Values::U64s(_) => "u64",
        Values::Bools(_) => "bool",
        Values::Strings(_) => "string",
        Values::Bytes(_) => "bytes",
    }
}

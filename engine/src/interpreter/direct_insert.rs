//! The `DirectInsert` RPC: an `INSERT` of a columnar batch, with no statement to parse.

use super::output::{rows, values_len};
use super::state::EngineState;
use crate::error::ExecuteError;
use api::engine::v1::{self as proto, ErrorCode};
use language::schema::ColumnSchema;
use language::types::DataType;
use language::value::Value;
use proto::column::Values;

/// Adds `batch`'s rows to `table`. `schema` lists the table's columns, each once, in any order; a
/// nullable one left out is `NULL`. The batch has one column per schema entry. 8- and 16-bit
/// integers come as 32-bit ones. Returns how many rows it added.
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
    // Each of the table's columns' values, in the table's order; `None` for one left out.
    let mut cells: Vec<Option<Vec<Option<Value>>>> = vec![None; schema.columns().len()];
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
        let null_rows = column.null_rows;
        let values = column.values.ok_or_else(|| {
            let message = format!("column '{}' has no values", given.name);
            ExecuteError::new(ErrorCode::Invalid, message)
        })?;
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
        if !null_rows.is_empty() {
            table_column.check(None, None)?;
        }
        if !null_rows.is_sorted_by(|a, b| a < b)
            || null_rows.last().is_some_and(|&last| last as usize >= count)
        {
            return Err(ExecuteError::new(
                ErrorCode::Invalid,
                format!(
                    "column '{}' has null_rows that aren't ascending indexes of its rows",
                    given.name
                ),
            ));
        }
        cells[c] = Some(column_cells(values, &null_rows, table_column)?);
    }

    // Built a column at a time, so each column's values are only moved, never copied.
    let mut rows: Vec<Vec<Option<Value>>> =
        (0..count).map(|_| Vec::with_capacity(cells.len())).collect();
    for column in cells {
        match column {
            Some(column) => rows.iter_mut().zip(column).for_each(|(row, cell)| row.push(cell)),
            None => rows.iter_mut().for_each(|row| row.push(None)),
        }
    }
    table_state.insert(rows);
    Ok(count as u64)
}

/// `values` as the values of `column`, those at `null_rows` as `NULL`s, rejecting any other it can't
/// hold.
fn column_cells(
    values: Values,
    null_rows: &[u32],
    column: &ColumnSchema,
) -> Result<Vec<Option<Value>>, ExecuteError> {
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
    let time = |time, unit| Ok(Value::Time { time, unit });
    let checked = |value: Value| {
        column.check(Some(&value), None)?;
        Ok(value)
    };
    let uuid = |bytes: Vec<u8>| match bytes.as_slice().try_into() {
        Ok(uuid) => Ok(Value::Uuid(u128::from_be_bytes(uuid))),
        Err(_) => Err(ExecuteError::new(
            ErrorCode::OutOfRange,
            format!("column '{name}' is a uuid, of 16 bytes: got {}", bytes.len()),
        )),
    };
    match (values, column_type) {
        (Values::F64s(v), DataType::F64) => cells(v.values, null_rows, |v| Ok(Value::F64(v))),
        (Values::F32s(v), DataType::F32) => cells(v.values, null_rows, |v| Ok(Value::F32(v))),
        (Values::I32s(v), t @ (DataType::I8 | DataType::I16 | DataType::I32)) => {
            cells(v.values, null_rows, |v| narrowed(v.into(), t))
        }
        (Values::U32s(v), t @ (DataType::U8 | DataType::U16 | DataType::U32)) => {
            cells(v.values, null_rows, |v| narrowed(v.into(), t))
        }
        (Values::I64s(v), DataType::I64) => cells(v.values, null_rows, |v| Ok(Value::I64(v))),
        (Values::I64s(v), DataType::Duration) => {
            cells(v.values, null_rows, |v| Ok(Value::Duration(v)))
        }
        (Values::U64s(v), DataType::U64) => cells(v.values, null_rows, |v| Ok(Value::U64(v))),
        (Values::Bools(v), DataType::Bool) => cells(v.values, null_rows, |v| Ok(Value::Bool(v))),
        (Values::U64s(v), DataType::Time(unit)) => cells(v.values, null_rows, |v| time(v, unit)),
        (Values::Strings(v), DataType::Text) => {
            cells(v.values, null_rows, |v| checked(Value::Text(v)))
        }
        (Values::Bytes(v), DataType::Blob) => {
            cells(v.values, null_rows, |v| checked(Value::Blob(v)))
        }
        (Values::Bytes(v), DataType::Uuid) => cells(v.values, null_rows, uuid),
        (values, _) => Err(ExecuteError::new(
            ErrorCode::TypeMismatch,
            format!("column '{name}' is {column_type}, got {} values", kind(&values)),
        )),
    }
}

/// `cell` of each of `values`, but `None` for those at `null_rows`, ascending indexes.
fn cells<T>(
    values: Vec<T>,
    null_rows: &[u32],
    cell: impl Fn(T) -> Result<Value, ExecuteError>,
) -> Result<Vec<Option<Value>>, ExecuteError> {
    let mut null_rows = null_rows.iter().map(|&row| row as usize).peekable();
    let cells = values.into_iter().enumerate().map(|(row, value)| {
        if null_rows.next_if_eq(&row).is_some() { Ok(None) } else { cell(value).map(Some) }
    });
    cells.collect()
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

//! Checks an `INSERT`.

use super::expr::constant;
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::schema::TableSchema;
use crate::syntax::{self, Name};

/// Checks an `INSERT`: `columns` (the table's order if `None`) names each table column once, except
/// nullable ones, which it may leave out; each row has one value per column named, and every value
/// is constant. Returns, per table column, the index of its value in a row, if it's named.
///
/// # Errors
/// At the first check that fails.
pub(crate) fn check<'t>(
    table: &Name<'t>,
    schema: &TableSchema,
    columns: Option<&[Name<'t>]>,
    rows: &[Vec<syntax::Expr<'t>>],
    functions: &Functions,
) -> Result<Vec<Option<usize>>, Error<'t>> {
    let width = columns.map_or(schema.columns().len(), <[Name]>::len);

    let value_of = match columns {
        Some(names) => {
            let given = names.iter().map(|name| (name.name.as_str(), Some(name.text)));
            // A column that can't be left out is reported at the table name.
            let positions = schema.positions(&table.name, given, Some(table.text))?;
            // Invert: `value_of[column]` is the index of its value in a row.
            let mut value_of = vec![None; schema.columns().len()];
            for (value, &column) in positions.iter().enumerate() {
                value_of[column] = Some(value);
            }
            value_of
        }
        None => (0..width).map(Some).collect(),
    };

    for row in rows {
        if row.len() != width {
            let text = match (row.first(), row.last()) {
                (Some(first), Some(last)) => first.text.to(last.text),
                _ => table.text,
            };
            return Err(Error::new(
                ErrorKind::ColumnMismatch,
                text,
                match columns {
                    Some(_) => format!("the INSERT names {width} columns, got {}", row.len()),
                    None => {
                        format!("table '{}' has {width} columns, got {}", table.name, row.len())
                    }
                },
            ));
        }
        for value in row {
            constant(value, functions)?;
        }
    }
    Ok(value_of)
}

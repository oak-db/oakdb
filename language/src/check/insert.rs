//! Checks an `INSERT`.

use super::expr::constant;
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::schema::TableSchema;
use crate::syntax::{self, Name};

/// Checks an `INSERT`: `columns` (the table's order if `None`) names each table column once, each
/// row has one value per column, and every value is constant. Returns, per table column, the index
/// of its value in a row.
///
/// # Errors
/// At the first check that fails.
pub(crate) fn check<'t>(
    table: &Name<'t>,
    schema: &TableSchema,
    columns: Option<&[Name<'t>]>,
    rows: &[Vec<syntax::Expr<'t>>],
    functions: &Functions,
) -> Result<Vec<usize>, Error<'t>> {
    let width = schema.columns().len();

    let value_of = match columns {
        Some(names) => {
            let given = names.iter().map(|name| (name.name.as_str(), Some(name.text)));
            // A missing column is reported at the table name.
            let positions = schema.positions(&table.name, given, Some(table.text))?;
            // Invert: `value_of[column]` is the index of its value in a row.
            let mut value_of = vec![0; width];
            for (value, &column) in positions.iter().enumerate() {
                value_of[column] = value;
            }
            value_of
        }
        None => (0..width).collect(),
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
                format!("table '{}' has {width} columns, got {}", table.name, row.len()),
            ));
        }
        for value in row {
            constant(value, functions)?;
        }
    }
    Ok(value_of)
}

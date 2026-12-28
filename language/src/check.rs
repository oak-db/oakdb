//! The language's rules, which `analyze` checks before typing a statement:
//! - every table it names exists, except the one a `CREATE TABLE` makes, which mustn't;
//! - every name is a column of the table;
//! - an `INSERT` names each of the table's columns once, except nullable ones, which it may leave
//!   out, and gives each row one value per column it names;
//! - an `INSERT`'s, a `DELETE`'s and a `LIMIT`'s values are constant;
//! - a `CREATE TABLE`'s columns make a table (see `TableSchema::new`);
//! - in a `SELECT`, no aggregate is in the `WHERE` or `GROUP BY` or inside another, and a grouped
//!   one reads columns only through its `GROUP BY` values and aggregates;
//! - a `GROUP BY` or `ORDER BY` value reads a column;
//! - a call with an `OVER` is a `lag` or an aggregate, not in the `WHERE`, over rows in the order
//!   of the table's key (see `window`);
//! - an `ASOF JOIN` compares rows in the order of both tables' keys (see `join`).
//!
//! And a function's declaration (see `declaration` and `body`):
//! - its type variables and parameters have distinct names, and each type variable is declared
//!   and used;
//! - its body reads only its parameters, and aggregates as its kind says;
//! - an aggregate that keeps its own value reads it as its kind says: `START` the first row,
//!   `STEP` the row and aggregates' values before it, and `MERGE` only `LEFT.` and `RIGHT.`.

mod declaration;
mod expr;
mod insert;
mod join;
mod query;
mod window;

pub(crate) use declaration::{body, declaration};
pub(crate) use expr::Table;
pub(crate) use insert::check as insert;
pub(crate) use join::{Join, Matched};
pub(crate) use query::check as query;
pub(crate) use window::WindowFunction;

use crate::analyze::Context;
use crate::error::{Error, ErrorKind};
use crate::schema::{ColumnSchema, Compression, Storage, TableSchema};
use crate::syntax::Name;

/// The schema of the table `name`, which must be one of `context`'s.
///
/// # Errors
/// If there's no table `name`.
pub(crate) fn table<'c, 't>(
    context: &'c impl Context,
    name: &Name<'t>,
) -> Result<&'c TableSchema, Error<'t>> {
    context.table(&name.name).ok_or_else(|| {
        Error::new(ErrorKind::TableNotFound, name.text, format!("no such table '{}'", name.name))
    })
}

/// Checks there's no table `name` among `context`'s, for a `CREATE TABLE` to make it.
///
/// # Errors
/// If there's one.
pub(crate) fn no_table<'t>(context: &impl Context, name: &Name<'t>) -> Result<(), Error<'t>> {
    if context.table(&name.name).is_some() {
        return Err(Error::new(
            ErrorKind::TableAlreadyExists,
            name.text,
            format!("table '{}' already exists", name.name),
        ));
    }
    Ok(())
}

/// The schema a `CREATE TABLE` makes.
///
/// # Errors
/// If the columns don't make a table (see `TableSchema::new`), at the table's name.
pub(crate) fn schema<'t>(
    table: &Name<'t>,
    columns: &[ColumnSchema],
    key: &[Name<'t>],
    storage: Storage,
    compression: Compression,
) -> Result<TableSchema, Error<'t>> {
    let key: Vec<&str> = key.iter().map(|name| name.name.as_str()).collect();
    TableSchema::new(columns.to_vec(), &key, storage, compression)
        .map_err(|message| Error::new(ErrorKind::Invalid, table.text, message))
}

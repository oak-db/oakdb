//! What both formats, `rows` and `columns`, share to write the fields of their rows.
//!
//! A field is written as `layout` lays it out in memory, except a referenced one. Its bytes go to
//! the end of the section, its text, and the field says where they are:
//!
//! ```text
//! [where its bytes start in the text: u64][how many they are: u64]
//! ```

use crate::layout::{self, Field, Place};
use crate::{Entry, Record};
use language::schema::{Codecs, Packer, TableSchema};
use language::value::Value;
use std::io;
use std::mem::size_of;

/// A column, or a nullable one's flags, as a section holds it.
#[derive(Clone)]
pub(super) struct StoredColumn {
    /// Where its field starts in each of the section's rows.
    pub offset: usize,
    pub field: Field,
    pub codecs: Codecs,
}

/// Every field of a table of `schema`, whose columns have `codecs`, each at `offset(field)` in the
/// rows of its section.
pub(super) fn stored_columns(
    schema: &TableSchema,
    codecs: &[Codecs],
    offset: impl Fn(usize) -> usize,
) -> Vec<StoredColumn> {
    // The packer is for flags with a section of their own; among rows, it does nothing.
    let of_flags = Codecs { transforms: Vec::new(), packer: Some(Packer::Bitpack) };
    let mut columns = Vec::new();
    for (f, field) in layout::fields(schema).into_iter().enumerate() {
        // The flags come after the columns, so they're the fields past the end of `codecs`.
        let codecs = codecs.get(f).unwrap_or(&of_flags).clone();
        columns.push(StoredColumn { offset: offset(f), field, codecs });
    }
    columns
}

/// Calls `write(row, column, value)` for every value, `None` for a `NULL`. A tombstone only has its
/// key's, whose columns `key` lists, and is marked in `deleted`.
pub(super) fn write_entries(
    entries: &[Entry],
    key: &[usize],
    deleted: &mut [u8],
    mut write: impl FnMut(usize, usize, Option<&Value>),
) {
    for (i, (key_values, record)) in entries.iter().enumerate() {
        match record {
            Record::Present(row) => {
                for (c, value) in row.0.iter().enumerate() {
                    write(i, c, value.as_ref());
                }
            }
            Record::Tombstone => {
                deleted[i] = 1;
                for (&c, value) in key.iter().zip(key_values) {
                    write(i, c, Some(value));
                }
            }
        }
    }
}

/// Writes `value` at the start of `bytes`, as its `field`. A referenced one's bytes go to `text`.
pub(super) fn encode_field(value: &Value, field: Field, bytes: &mut [u8], text: &mut Vec<u8>) {
    let referenced = match (value, field.place) {
        (Value::Text(value), Place::Referenced) => value.as_bytes(),
        (Value::Blob(value), Place::Referenced) => value,
        _ => return layout::write(value, field, bytes),
    };
    write_reference(text.len(), referenced.len(), bytes);
    text.extend_from_slice(referenced);
}

/// Writes a referenced field whose `len` bytes start at `start` in the text.
#[inline]
pub(super) fn write_reference(start: usize, len: usize, bytes: &mut [u8]) {
    let (first, second) = bytes[..2 * size_of::<u64>()].split_at_mut(size_of::<u64>());
    first.copy_from_slice(&(start as u64).to_le_bytes());
    second.copy_from_slice(&(len as u64).to_le_bytes());
}

/// Where a referenced field's bytes start in the text, and how many they are.
#[inline]
pub(super) fn read_reference(bytes: &[u8]) -> (u64, u64) {
    let (first, second) = bytes[..2 * size_of::<u64>()].split_at(size_of::<u64>());
    let start = u64::from_le_bytes(first.try_into().expect("8 bytes"));
    let len = u64::from_le_bytes(second.try_into().expect("8 bytes"));
    (start, len)
}

/// Checks that every row of `entries` has a value for each of the table's `columns`.
///
/// # Errors
/// If a row doesn't.
pub(super) fn check_row_widths(entries: &[Entry], columns: usize) -> io::Result<()> {
    for (_, record) in entries {
        let Record::Present(row) = record else { continue };
        let values = row.0.len();
        if values != columns {
            return Err(io::Error::other(format!(
                "row has {values} values, but the table has {columns} columns"
            )));
        }
    }
    Ok(())
}

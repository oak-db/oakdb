//! What both formats, `rows` and `columns`, share to write the fields of their rows.
//!
//! A field is written as `row` lays it out in memory, except a referenced one. Its bytes go to
//! the end of the section, its text, and the field says where they are:
//!
//! ```text
//! [where its bytes start in the text: u64][how many they are: u32]
//! ```

use crate::row::RowFields;
use crate::row::field::{self, Field};
use crate::row::value;
use crate::{Entry, Record};
use language::schema::{Codecs, Packer, TableSchema};
use language::value::Value;
use std::io;
use std::mem::size_of;

/// How many bytes a referenced field takes.
pub(super) const REFERENCE_SIZE: usize = size_of::<u64>() + size_of::<u32>();

/// A column, or a nullable one's flags, as a section holds it.
#[derive(Clone)]
pub(super) struct StoredColumn {
    pub field: Field,
    pub codecs: Codecs,
}

/// Every field of a table of `schema`, whose columns have `codecs`.
pub(super) fn stored_columns(schema: &TableSchema, codecs: &[Codecs]) -> Vec<StoredColumn> {
    // The packer is for flags with a section of their own; among rows, it does nothing.
    let of_flags = Codecs { transforms: Vec::new(), packer: Some(Packer::Bitpack) };
    let mut columns = Vec::new();
    for (f, field) in RowFields::of(schema).all.into_iter().enumerate() {
        // The flags come after the columns, so they're the fields past the end of `codecs`.
        let codecs = codecs.get(f).unwrap_or(&of_flags).clone();
        columns.push(StoredColumn { field, codecs });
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
    if !field.is_reference() {
        return field::write(value.as_ref(), field, bytes);
    }
    let start = text.len();
    value::write(value.as_ref(), text);
    write_reference(start, text.len() - start, bytes);
}

/// Writes a referenced field whose `len` bytes start at `start` in the text.
#[inline]
pub(super) fn write_reference(start: usize, len: usize, bytes: &mut [u8]) {
    let len = u32::try_from(len).expect("a TEXT or BLOB has at most u32::MAX bytes");
    let (first, second) = bytes[..REFERENCE_SIZE].split_at_mut(size_of::<u64>());
    first.copy_from_slice(&(start as u64).to_le_bytes());
    second.copy_from_slice(&len.to_le_bytes());
}

/// Where a referenced field's bytes start in the text, and how many they are.
#[inline]
pub(super) fn read_reference(bytes: &[u8]) -> (u64, u32) {
    let (first, second) = bytes[..REFERENCE_SIZE].split_at(size_of::<u64>());
    let start = u64::from_le_bytes(first.try_into().expect("8 bytes"));
    let len = u32::from_le_bytes(second.try_into().expect("4 bytes"));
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

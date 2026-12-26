//! How values are written into an sstable, for both formats: rows (`rows`) and columns (`columns`).
//! `decoded` reads them back.

use crate::layout::{self, Field, Place};
use crate::{Entry, Record};
use language::value::Value;
use std::io;
use std::mem::size_of;

/// Checks that each of `entries`' rows has one value per column, of `columns`.
///
/// # Errors
/// If a row doesn't.
pub(super) fn check_row_widths(entries: &[Entry], columns: usize) -> io::Result<()> {
    for (_, record) in entries {
        if let Record::Present(values) = record
            && values.len() != columns
        {
            return Err(io::Error::other(format!(
                "row has {} values, but the table has {columns} columns",
                values.len()
            )));
        }
    }
    Ok(())
}

/// Calls `write(row, column, value)` for every value, `None` for a `NULL`. A tombstone writes only
/// its key columns, as `key` lists them, and is marked in `deleted`.
pub(super) fn write_entries(
    entries: &[Entry],
    key: &[usize],
    deleted: &mut [u8],
    mut write: impl FnMut(usize, usize, Option<&Value>),
) {
    for (i, (key_values, record)) in entries.iter().enumerate() {
        match record {
            Record::Present(values) => {
                for (c, value) in values.0.iter().enumerate() {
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

/// Writes `value` for disk, at the start of `bytes`, its `field`. A referenced value becomes the
/// offset of its bytes in `strings`, where the bytes are appended, and how many they are.
pub(super) fn encode_field(value: &Value, field: Field, bytes: &mut [u8], strings: &mut Vec<u8>) {
    match (value, field.place) {
        (Value::Text(text), Place::Referenced) => encode_reference(text.as_bytes(), bytes, strings),
        (Value::Blob(blob), Place::Referenced) => encode_reference(blob, bytes, strings),
        _ => layout::write(value, field, bytes),
    }
}

/// Writes a referenced `value` for disk (see `encode_field`).
fn encode_reference(value: &[u8], bytes: &mut [u8], strings: &mut Vec<u8>) {
    bytes[..size_of::<u64>()].copy_from_slice(&(strings.len() as u64).to_le_bytes());
    bytes[size_of::<u64>()..2 * size_of::<u64>()]
        .copy_from_slice(&(value.len() as u64).to_le_bytes());
    strings.extend_from_slice(value);
}

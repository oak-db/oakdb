//! How values are written into an sstable and checked when it's read back, for both formats: rows
//! (`rows`) and columns (`columns`).

use super::codecs::{StoredColumn, decode_values};
use super::{Entry, Record};
use crate::jit::layout::{self, Field, Place};
use crate::row::{self, DataType, Value};
use std::io;
use std::mem::size_of;

/// Why a file can't be read as an sstable: `what` is wrong with it.
pub(super) fn corrupt(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("corrupt sstable: {what}"))
}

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

/// Calls `write(row, column, value)` for every value, `None` for a `NULL`. A tombstone writes only its key columns, as
/// `key` lists them, and is marked in `deleted`.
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

/// Whether `check_field` has anything to check in `field`: a referenced field, or an inline `TEXT`
/// or `BLOB`.
fn needs_check(field: Field) -> bool {
    field.place == Place::Referenced || field.is_inline_bytes()
}

/// Checks a field read from disk, at the start of `bytes`, if `needs_check`. A referenced field is
/// two `u64`s: the offset of its bytes in `referenced`, and how many they are. It's pointed at its
/// bytes instead (see `jit::layout`). An inline `TEXT` or `BLOB` must be no longer than its field,
/// and a `TEXT`'s bytes must be UTF-8.
fn check_field(bytes: &mut [u8], field: Field, referenced: &[u8]) -> io::Result<()> {
    let is_text = field.data_type == DataType::Text;
    match field.place {
        Place::Inline(n) if field.is_inline_bytes() => {
            let len = u32::from_le_bytes(bytes[..row::INLINE_LEN].try_into().expect("a u32"));
            if len as usize > n - row::INLINE_LEN {
                return Err(corrupt("an inline value is longer than its field"));
            }
            if is_text {
                std::str::from_utf8(row::inline_bytes(&bytes[..n]))
                    .map_err(|_| corrupt("an inline TEXT isn't UTF-8"))?;
            }
        }
        Place::Inline(_) => {}
        Place::Referenced => {
            let start = u64::from_le_bytes(bytes[..8].try_into().expect("a u64"));
            let len = u64::from_le_bytes(bytes[8..16].try_into().expect("a u64"));
            let end = start.checked_add(len).filter(|&end| end <= referenced.len() as u64);
            let Some(end) = end else {
                return Err(corrupt("a referenced value is out of bounds"));
            };
            #[allow(clippy::cast_possible_truncation)] // `end` is within `referenced.len()`
            let (start, end) = (start as usize, end as usize);
            if is_text {
                std::str::from_utf8(&referenced[start..end])
                    .map_err(|_| corrupt("a string isn't UTF-8"))?;
            }
            let pointer = (referenced.as_ptr() as usize + start).to_le_bytes();
            bytes[..pointer.len()].copy_from_slice(&pointer);
        }
    }
    Ok(())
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

/// Decodes `rows` (structs of `size` bytes, of `columns`) read from disk, in place: undoes
/// `encode_values`, and checks each field, pointing a referenced one at its bytes in `referenced`.
/// Those must not move afterwards, or the pointers dangle.
///
/// # Errors
/// As `check_field`.
pub(super) fn decode_rows(
    rows: &mut [u8],
    size: usize,
    columns: &[StoredColumn],
    referenced: &[u8],
) -> io::Result<()> {
    decode_values(rows, size, columns);
    let checked: Vec<&StoredColumn> =
        columns.iter().filter(|column| needs_check(column.field)).collect();
    if !checked.is_empty() {
        for row in rows.chunks_exact_mut(size) {
            for column in &checked {
                check_field(&mut row[column.offset..], column.field, referenced)?;
            }
        }
    }
    Ok(())
}

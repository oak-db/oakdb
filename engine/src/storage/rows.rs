//! An sstable stored by row, for a `TABULAR` table: a block of rows, compressed whole.
//!
//! Decompressed, it's laid out the way compiled code reads rows, so a scan reads it in place (see
//! `block`):
//!
//! ```text
//! [rows: u64]
//! [row structs: rows * layout.size]   -- laid out by `jit::layout::row_layout`
//! [deleted: rows * u8]                -- 1 for a tombstone, whose key is all it holds
//! [strings]                           -- every TEXT's contents, back to back
//! ```
//!
//! A `DELTA` column stores each value as its difference from the previous row's; `decode` undoes
//! this. Steady values, as timestamps, become small repeating numbers that compress well.

use super::compression::compress;
use super::encoding::{
    check_field, check_row_widths, corrupt, encode_field, from_differences, needs_check,
    to_differences, write_entries,
};
use super::{Entry, TableSchema};
use crate::jit::layout::{self, Field, Layout};
use crate::row::Value;
use std::io;
use std::mem::size_of;

/// How many rows the block holds.
pub(super) const HEADER_LEN: usize = size_of::<u64>();

/// Where a decoded block of rows keeps its parts.
pub(super) struct Decoded {
    /// How many rows it holds, tombstones included.
    pub len: usize,
    /// Where its deleted flags start.
    pub deleted_at: usize,
}

/// `entries` as a header of their count, then their rows laid out as `layout`, then their deleted
/// flags, at the returned offset. `write(column, value, field)` writes each field.
pub(super) fn lay_out_rows(
    entries: &[Entry],
    layout: &Layout,
    key_index: usize,
    mut write: impl FnMut(usize, &Value, &mut [u8]),
) -> (Vec<u8>, usize) {
    let deleted_at = HEADER_LEN + entries.len() * layout.size;
    let mut bytes = vec![0; deleted_at + entries.len()];
    bytes[..HEADER_LEN].copy_from_slice(&(entries.len() as u64).to_le_bytes());
    let (rows, deleted) = bytes[HEADER_LEN..].split_at_mut(deleted_at - HEADER_LEN);
    write_entries(entries, key_index, deleted, |i, c, value| {
        write(c, value, &mut rows[i * layout.size + layout.offsets[c]..]);
    });
    (bytes, deleted_at)
}

/// Encodes `entries` (in key order) as a compressed block of rows of a table of `schema`, laid out
/// as `layout`.
///
/// # Errors
/// If a row doesn't have one value per column, or compressing fails.
pub(super) fn encode(
    entries: &[Entry],
    layout: &Layout,
    schema: &TableSchema,
) -> io::Result<Vec<u8>> {
    let fields = layout::fields(schema);
    check_row_widths(entries, fields.len())?;
    let mut strings = Vec::new();
    let (mut bytes, deleted_at) =
        lay_out_rows(entries, layout, schema.key_index(), |c, value, bytes| {
            encode_field(value, fields[c], bytes, &mut strings);
        });
    let deltas = delta_numbers(layout, &fields, &schema.delta_columns());
    to_differences(&mut bytes[HEADER_LEN..deleted_at], layout.size, &deltas);
    bytes.extend_from_slice(&strings);
    compress(&bytes)
}

/// Decodes a decompressed block of rows of a table of `schema`, laid out as `layout`, in place: it
/// undoes its deltas and checks each field that needs it, pointing a referenced one at its bytes.
/// `bytes` must not move afterwards, or those pointers dangle.
///
/// # Errors
/// If `bytes` isn't a block of rows laid out as `layout`, or a string in it is out of bounds or not
/// UTF-8.
pub(super) fn decode(
    bytes: &mut [u8],
    layout: &Layout,
    schema: &TableSchema,
) -> io::Result<Decoded> {
    let fields = layout::fields(schema);
    if bytes.len() < HEADER_LEN {
        return Err(corrupt("no header"));
    }
    let len = u64::from_le_bytes(bytes[..HEADER_LEN].try_into().expect("a u64"));
    let len = usize::try_from(len).map_err(|_| corrupt("too many rows"))?;
    let deleted_at = len
        .checked_mul(layout.size)
        .and_then(|rows| rows.checked_add(HEADER_LEN))
        .ok_or_else(|| corrupt("too many rows"))?;
    let strings_at = deleted_at.checked_add(len).ok_or_else(|| corrupt("too many rows"))?;
    if strings_at > bytes.len() {
        return Err(corrupt("truncated"));
    }

    let deltas = delta_numbers(layout, &fields, &schema.delta_columns());
    from_differences(&mut bytes[HEADER_LEN..deleted_at], layout.size, &deltas);

    let (rows, rest) = bytes[HEADER_LEN..].split_at_mut(deleted_at - HEADER_LEN);
    let strings = &rest[len..];
    let checked: Vec<(usize, Field)> = (0..fields.len())
        .filter(|&c| needs_check(fields[c]))
        .map(|c| (layout.offsets[c], fields[c]))
        .collect();
    if !checked.is_empty() {
        for row in rows.chunks_exact_mut(layout.size) {
            for &(offset, field) in &checked {
                check_field(&mut row[offset..], field, strings)?;
            }
        }
    }
    Ok(Decoded { len, deleted_at })
}

/// The (offset, width) in a row of each of `delta_columns`' fields.
fn delta_numbers(
    layout: &Layout,
    fields: &[Field],
    delta_columns: &[usize],
) -> Vec<(usize, usize)> {
    delta_columns.iter().map(|&c| (layout.offsets[c], layout::field_size(fields[c]))).collect()
}

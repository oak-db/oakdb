//! An sstable stored by row, for a `TABULAR` table: a block of rows, compressed whole, if it is.
//!
//! Before that, it's laid out the way compiled code reads rows, so a scan reads it in place (see
//! `block`):
//!
//! ```text
//! [rows: u64]
//! [row structs: rows * layout.size]   -- laid out by `jit::layout::row_layout`
//! [deleted: rows * u8]                -- 1 for a tombstone, whose key is all it holds
//! [strings]                           -- every TEXT's contents, back to back
//! ```
//!
//! A column's values are encoded by its codecs' transforms, in their fields, and `decode` undoes
//! them (see `codecs`). With `DELTA`, steady values, as timestamps, become small repeating numbers
//! that compress well. Where a string's bytes start is always stored as a difference, as it only
//! grows.

use super::codecs::{encode_values, stored_columns};
use super::encoding::{check_row_widths, corrupt, decode_rows, encode_field, write_entries};
use super::{Codec, Entry, TableSchema};
use crate::jit::layout::{self, Layout};
use crate::row::Value;
use std::io;
use std::mem::size_of;

/// How many rows the block holds.
pub(super) const HEADER_LEN: usize = size_of::<u64>();

/// `entries`, of a table of `schema`, as a header of their count, then their rows laid out as
/// `layout`, then their deleted flags, at the returned offset. `write(column, value, field)` writes
/// each column's field; a `NULL`'s repeats the previous row's, which compresses well.
pub(super) fn lay_out_rows(
    entries: &[Entry],
    layout: &Layout,
    schema: &TableSchema,
    mut write: impl FnMut(usize, &Value, &mut [u8]),
) -> (Vec<u8>, usize) {
    let (fields, null_flags) = (layout::fields(schema), layout::null_flags(schema));
    let deleted_at = HEADER_LEN + entries.len() * layout.size;
    let mut bytes = vec![0; deleted_at + entries.len()];
    bytes[..HEADER_LEN].copy_from_slice(&(entries.len() as u64).to_le_bytes());
    let (rows, deleted) = bytes[HEADER_LEN..].split_at_mut(deleted_at - HEADER_LEN);
    write_entries(entries, schema.key(), deleted, |i, c, value| {
        let (row, at) = (i * layout.size, layout.offsets[c]);
        if let Some(value) = value {
            write(c, value, &mut rows[row + at..]);
            return;
        }
        rows[row + layout.offsets[null_flags[c].expect("a NULL's column is nullable")]] = 1;
        if i > 0 {
            let previous = row - layout.size + at;
            rows.copy_within(previous..previous + layout::field_size(fields[c]), row + at);
        }
    });
    (bytes, deleted_at)
}

/// Encodes `entries` (in key order) as a block of rows of a table of `schema`, laid out as
/// `layout`, each column with its `codecs`, to compress.
///
/// # Errors
/// If a row doesn't have one value per column.
pub(super) fn encode(
    entries: &[Entry],
    layout: &Layout,
    schema: &TableSchema,
    codecs: &[Vec<Codec>],
) -> io::Result<Vec<u8>> {
    let fields = layout::fields(schema);
    check_row_widths(entries, schema.columns().len())?;
    let mut strings = Vec::new();
    let (mut bytes, deleted_at) = lay_out_rows(entries, layout, schema, |c, value, bytes| {
        encode_field(value, fields[c], bytes, &mut strings);
    });
    let rows = &mut bytes[HEADER_LEN..deleted_at];
    encode_values(rows, layout.size, &stored_columns(schema, codecs, |c| layout.offsets[c]));
    bytes.extend_from_slice(&strings);
    Ok(bytes)
}

/// Decodes a decompressed block of `len` rows of a table of `schema`, laid out as `layout`,
/// each column with its `codecs`, in place (see `decode_rows`). `bytes` must not move afterwards, or
/// the pointers to its strings dangle.
///
/// # Errors
/// If `bytes` isn't a block of `len` rows laid out as `layout`, or a string in it is out of bounds
/// or not UTF-8.
pub(super) fn decode(
    bytes: &mut [u8],
    len: usize,
    layout: &Layout,
    schema: &TableSchema,
    codecs: &[Vec<Codec>],
) -> io::Result<()> {
    let Some((header, rest)) = bytes.split_at_mut_checked(HEADER_LEN) else {
        return Err(corrupt("no header"));
    };
    if *header != (len as u64).to_le_bytes() {
        return Err(corrupt("it doesn't have as many rows as the manifest says"));
    }
    let split = len.checked_mul(layout.size).and_then(|at| rest.split_at_mut_checked(at));
    let (rows, rest) = split.ok_or_else(|| corrupt("it's missing rows"))?;
    let strings = rest.get(len..).ok_or_else(|| corrupt("it's missing deleted flags"))?;
    decode_rows(rows, layout.size, &stored_columns(schema, codecs, |c| layout.offsets[c]), strings)
}

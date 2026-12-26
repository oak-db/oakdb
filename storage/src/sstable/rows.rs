//! An sstable stored by row, for a `TABULAR` table: a block of rows, compressed whole, if it is.
//!
//! Before that, its rows are laid out as they are in memory, so they can be read in place:
//!
//! ```text
//! [rows: u64]
//! [row structs: rows * layout.size]   -- laid out by `layout::Layout`
//! [deleted: rows * u8]                -- 1 for a tombstone, whose key is all it holds
//! [strings]                           -- every TEXT's contents, back to back
//! ```
//!
//! A column's values are encoded by its codecs' transforms, in their fields, and `decode` undoes
//! them (see `transforms`). With `DELTA`, steady values, as timestamps, become small repeating
//! numbers that compress well. Where a string's bytes start is always stored as a difference, as it
//! only grows.

use super::fields::{decode_rows, encode_field, write_entries};
use super::transforms::{StoredColumn, encode_values, stored_columns};
use super::{Contents, Section, corrupt};
use crate::Entry;
use crate::layout::{self, Layout};
use language::schema::{Codecs, TableSchema};
use language::value::Value;
use std::io;
use std::mem::size_of;

/// How many rows the block holds.
pub const HEADER_LEN: usize = size_of::<u64>();

/// `entries`, of a table of `schema`, as a header of their count, then their rows laid out as
/// `layout`, then their deleted flags, at the returned offset. `write(column, value, field)` writes
/// each column's field; a `NULL`'s repeats the previous row's, which compresses well.
///
/// # Panics
/// If a row has a `NULL` in a column that isn't nullable.
pub fn lay_out(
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

/// What each section holds: the only one, every row.
pub(super) fn contents(schema: &TableSchema, codecs: &[Codecs]) -> [Contents; 1] {
    let layout = Layout::of(&layout::fields(schema));
    let columns = stored_columns(schema, codecs, |c| layout.offsets[c]);
    [Contents::Rows { columns, row_size: layout.size }]
}

/// `entries` as the sections of an sstable of a table of `schema`, each column with its `codecs`.
pub(super) fn sections(entries: &[Entry], schema: &TableSchema, codecs: &[Codecs]) -> Vec<Section> {
    let fields = layout::fields(schema);
    let mut text = Vec::new();
    let (values, _) = lay_out(entries, &Layout::of(&fields), schema, |c, value, bytes| {
        encode_field(value, fields[c], bytes, &mut text);
    });

    let [contents] = contents(schema, codecs);
    let (rows, compression) = (entries.len(), schema.compression());
    vec![Section { rows, values, text, contents, compression }]
}

/// Encodes a section of `len` rows, laid out as `values`, which refer to `text`, to compress. Also
/// returns its size.
pub(super) fn encode(
    mut values: Vec<u8>,
    text: &[u8],
    columns: &[StoredColumn],
    row_size: usize,
    len: usize,
) -> (Vec<u8>, usize) {
    encode_values(&mut values[HEADER_LEN..][..len * row_size], row_size, columns);
    values.extend_from_slice(text);
    let size = values.len();
    (values, size)
}

/// Decodes a section of `len` rows, structs of `row_size` bytes that hold `columns`, decompressed,
/// in place (see `decode_rows`).
///
/// # Errors
/// If it doesn't have `len` rows, or a string in it is out of bounds or not UTF-8.
pub(super) fn decode(
    mut bytes: Vec<u8>,
    columns: &[StoredColumn],
    row_size: usize,
    len: usize,
) -> io::Result<Vec<u8>> {
    let Some((header, rest)) = bytes.split_at_mut_checked(HEADER_LEN) else {
        return Err(corrupt("no header"));
    };
    if *header != (len as u64).to_le_bytes() {
        return Err(corrupt("it doesn't have as many rows as the manifest says"));
    }
    let split = len.checked_mul(row_size).and_then(|at| rest.split_at_mut_checked(at));
    let (rows, rest) = split.ok_or_else(|| corrupt("it's missing rows"))?;
    let text = rest.get(len..).ok_or_else(|| corrupt("it's missing deleted flags"))?;
    decode_rows(rows, row_size, columns, text)?;
    Ok(bytes)
}

/// The file of an sstable, of its `sections`, as they're stored: its only one.
pub(super) fn file(sections: Vec<Vec<u8>>) -> Vec<u8> {
    let [file] = sections.try_into().expect("a row sstable has a single section");
    file
}

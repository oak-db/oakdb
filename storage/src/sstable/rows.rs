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

use super::fields::{encode_field, write_entries};
use super::transforms::{StoredColumn, encode_values, stored_columns};
use super::{Contents, Decoded, Section, corrupt};
use crate::Entry;
use crate::layout::{self, Layout, RowFields};
use language::schema::{Codecs, TableSchema};
use language::value::Value;
use std::io;
use std::mem::size_of;
use std::ops::{Deref, Range};

/// How many rows the block holds.
const HEADER_LEN: usize = size_of::<u64>();

/// A block of rows to read, over the `bytes` of a decoded section or of a memtable's rows (see
/// `in_memory`).
pub struct Rows<B> {
    bytes: B,
    layout: Layout,
    /// Where the deleted flags are.
    deleted: Range<usize>,
}

impl<B: Deref<Target = [u8]>> Rows<B> {
    /// The `len` rows in `bytes`, laid out as `layout`.
    #[must_use]
    pub fn new(bytes: B, len: usize, layout: Layout) -> Self {
        let deleted_at = HEADER_LEN + len * layout.size;
        Rows { bytes, layout, deleted: deleted_at..deleted_at + len }
    }

    /// Where row `i` starts, valid while `bytes` are.
    #[must_use]
    #[inline]
    pub fn pointer(&self, i: usize) -> *const u8 {
        self.bytes[HEADER_LEN + i * self.layout.size..].as_ptr()
    }

    /// Field `f` of row `i`, of `size` bytes.
    #[must_use]
    #[inline]
    pub fn field(&self, i: usize, f: usize, size: usize) -> &[u8] {
        let at = HEADER_LEN + i * self.layout.size + self.layout.offsets[f];
        &self.bytes[at..at + size]
    }

    /// Each row's deleted flag, 1 for a tombstone.
    #[must_use]
    #[inline]
    pub fn deleted(&self) -> &[u8] {
        &self.bytes[self.deleted.clone()]
    }
}

/// `entries`, of a table of `schema`, as the bytes of a block of rows laid out as `layout`, to read
/// with `Rows`. Their referenced fields point into `entries`.
///
/// # Panics
/// If a row has a `NULL` in a column that isn't nullable.
#[must_use]
pub fn in_memory(entries: &[Entry], layout: &Layout, schema: &TableSchema) -> Vec<u8> {
    let fields = layout::fields(schema);
    lay_out(entries, layout, schema, |c, value, bytes| layout::write(value, fields[c], bytes))
}

/// `entries`, of a table of `schema`, as a header of their count, then their rows laid out as
/// `layout`, then their deleted flags. `write(column, value, field)` writes each column's field; a
/// `NULL`'s repeats the previous row's, which compresses well.
///
/// # Panics
/// If a row has a `NULL` in a column that isn't nullable.
fn lay_out(
    entries: &[Entry],
    layout: &Layout,
    schema: &TableSchema,
    mut write: impl FnMut(usize, &Value, &mut [u8]),
) -> Vec<u8> {
    let fields = RowFields::of(schema);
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
        rows[row + layout.offsets[fields.null_flags[c].expect("a NULL's column is nullable")]] = 1;
        if i > 0 {
            let previous = row - layout.size + at;
            rows.copy_within(previous..previous + layout::field_size(fields.all[c]), row + at);
        }
    });
    bytes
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
    let values = lay_out(entries, &Layout::of(&fields), schema, |c, value, bytes| {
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
/// in place (see `Decoded::new`).
///
/// # Errors
/// If it doesn't have `len` rows, or a string in it is out of bounds or not UTF-8.
pub(super) fn decode(
    bytes: Vec<u8>,
    columns: &[StoredColumn],
    row_size: usize,
    len: usize,
) -> io::Result<Decoded> {
    let Some((header, rest)) = bytes.split_at_checked(HEADER_LEN) else {
        return Err(corrupt("no header"));
    };
    if *header != (len as u64).to_le_bytes() {
        return Err(corrupt("it doesn't have as many rows as the manifest says"));
    }
    let rows_len = len.checked_mul(row_size).filter(|&rows_len| rows_len <= rest.len());
    let rows_len = rows_len.ok_or_else(|| corrupt("it's missing rows"))?;
    if rest.len() - rows_len < len {
        return Err(corrupt("it's missing deleted flags"));
    }
    let deleted_at = HEADER_LEN + rows_len;
    Decoded::new(bytes, HEADER_LEN..deleted_at, row_size, columns, deleted_at + len)
}

/// The file of an sstable, of its `sections`, as they're stored: its only one.
pub(super) fn file(sections: Vec<Vec<u8>>) -> Vec<u8> {
    let [file] = sections.try_into().expect("a row sstable has a single section");
    file
}

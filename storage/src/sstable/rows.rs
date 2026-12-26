//! The format of a `TABULAR` table's sstables: a single section with whole rows, compressed as the
//! table is.
//!
//! ```text
//! [rows: u64]
//! [row structs: rows * layout.size]   -- see `layout` and `fields`
//! [deleted: rows * u8]                -- 1 for a tombstone, which only has its key
//! [text]                              -- the bytes of every referenced value
//! ```
//!
//! Before it's compressed, each column goes through its transforms, in its fields (see
//! `transforms`). Packers are only for columns with a section of their own.

use super::fields::{StoredColumn, encode_field, stored_columns, write_entries};
use super::transforms::encode_values;
use super::{Contents, Decoded, Section, corrupt};
use crate::Entry;
use crate::layout::{self, Layout, RowFields};
use language::schema::{Codecs, TableSchema};
use language::value::Value;
use std::io;
use std::mem::size_of;
use std::ops::{Deref, Range};

/// The size of the header, which is how many rows there are.
const HEADER_LEN: usize = size_of::<u64>();

/// Rows to read in place, in the `bytes` of a decoded section or in those of `in_memory`.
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

/// `entries`, of a table of `schema`, as rows laid out as `layout`, to read with `Rows`. Referenced
/// fields point into `entries`.
///
/// # Panics
/// If a row has a `NULL` in a column that isn't nullable.
#[must_use]
pub fn in_memory(entries: &[Entry], layout: &Layout, schema: &TableSchema) -> Vec<u8> {
    let fields = layout::fields(schema);
    lay_out(entries, layout, schema, |c, value, bytes| layout::write(value, fields[c], bytes))
}

/// Lays out what `in_memory` returns, but `write(column, value, bytes)` writes each value, at the
/// start of `bytes`. A `NULL`'s field repeats the previous row's, which compresses well.
fn lay_out(
    entries: &[Entry],
    layout: &Layout,
    schema: &TableSchema,
    mut write: impl FnMut(usize, &Value, &mut [u8]),
) -> Vec<u8> {
    let fields = RowFields::of(schema);
    let rows_len = entries.len() * layout.size;
    let mut bytes = vec![0; HEADER_LEN + rows_len + entries.len()];
    let (header, rest) = bytes.split_at_mut(HEADER_LEN);
    header.copy_from_slice(&(entries.len() as u64).to_le_bytes());
    let (rows, deleted) = rest.split_at_mut(rows_len);
    write_entries(entries, schema.key(), deleted, |i, c, value| {
        let row = i * layout.size;
        let at = row + layout.offsets[c];
        if let Some(value) = value {
            write(c, value, &mut rows[at..]);
            return;
        }
        let flag = fields.null_flags[c].expect("a NULL's column is nullable");
        rows[row + layout.offsets[flag]] = 1;
        if i > 0 {
            let previous = at - layout.size;
            let size = layout::field_size(fields.all[c]);
            rows.copy_within(previous..previous + size, at);
        }
    });
    bytes
}

/// What the only section holds.
pub(super) fn contents(schema: &TableSchema, codecs: &[Codecs]) -> Contents {
    let layout = Layout::of(&layout::fields(schema));
    let columns = stored_columns(schema, codecs, |f| layout.offsets[f]);
    Contents::Rows { columns, row_size: layout.size }
}

/// `entries` as the only section of an sstable of a table of `schema`, each column with its
/// `codecs`.
pub(super) fn section(entries: &[Entry], schema: &TableSchema, codecs: &[Codecs]) -> Section {
    let fields = layout::fields(schema);
    let mut text = Vec::new();
    let values = lay_out(entries, &Layout::of(&fields), schema, |c, value, bytes| {
        encode_field(value, fields[c], bytes, &mut text);
    });
    Section {
        rows: entries.len(),
        values,
        text,
        contents: contents(schema, codecs),
        compression: schema.compression(),
    }
}

/// Encodes a section of `rows` rows, of `row_size` bytes each, made of its `values` and `text`.
/// Also returns its size.
pub(super) fn encode(
    mut values: Vec<u8>,
    text: &[u8],
    columns: &[StoredColumn],
    row_size: usize,
    rows: usize,
) -> (Vec<u8>, usize) {
    encode_values(&mut values[HEADER_LEN..HEADER_LEN + rows * row_size], row_size, columns);
    values.extend_from_slice(text);
    let size = values.len();
    (values, size)
}

/// Decodes a section of `rows` rows, of `row_size` bytes each.
///
/// # Errors
/// If it doesn't have that many, or has a value that `Decoded::new` rejects.
pub(super) fn decode(
    bytes: Vec<u8>,
    columns: &[StoredColumn],
    row_size: usize,
    rows: usize,
) -> io::Result<Decoded> {
    let Some((header, rest)) = bytes.split_at_checked(HEADER_LEN) else {
        return Err(corrupt("no header"));
    };
    if *header != (rows as u64).to_le_bytes() {
        return Err(corrupt("it doesn't have as many rows as the manifest says"));
    }
    let rows_len = match rows.checked_mul(row_size) {
        Some(len) if len <= rest.len() => len,
        _ => return Err(corrupt("it's missing rows")),
    };
    if rest.len() - rows_len < rows {
        return Err(corrupt("it's missing deleted flags"));
    }
    let deleted_at = HEADER_LEN + rows_len;
    Decoded::new(bytes, HEADER_LEN..deleted_at, row_size, columns, deleted_at + rows)
}

/// The file of an sstable: its only section.
pub(super) fn file(sections: Vec<Vec<u8>>) -> Vec<u8> {
    let [file] = sections.try_into().expect("a row sstable has a single section");
    file
}

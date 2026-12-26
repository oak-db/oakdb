//! The format of a `COLUMNAR` table's sstables: a section per column. Values of one column resemble
//! each other more than those of one row do, so they compress better, and a column can be read
//! without the others.
//!
//! ```text
//! [rows: u64][sections, without the deleted one: u64]
//! [each section's length in the file: u64]
//! [a section per column, compressed as the column is]
//!     [values: rows * field size]     -- see `layout` and `fields`
//!     [text]                          -- the bytes of a referenced column's values
//! [a section per nullable column, bit-packed, and compressed as the table is]
//!     [flags: rows * u8]              -- 1 for a NULL
//! [the deleted section, compressed as the table is]
//!     [deleted: rows * u8]            -- 1 for a tombstone, which only has its key
//! ```
//!
//! Before it's compressed, a column goes through its transforms (see `transforms`), and then
//! through its packer, if it has one, which writes the whole section in another shape (see
//! `packers`).

use super::fields::{StoredColumn, encode_field, stored_columns, write_entries};
use super::packers::{self, Values};
use super::transforms::encode_values;
use super::{Contents, Decoded, Section, corrupt};
use crate::Entry;
use crate::layout::{self, Place, RowFields};
use language::schema::{Codecs, TableSchema};
use language::value::Value;
use std::io;
use std::mem::{size_of, take};
use std::slice;

/// `entries`, of a table of `schema`, as the values of each field of `layout::fields`, and the
/// deleted flags. Referenced fields point into `entries`.
///
/// # Panics
/// If a row has a `NULL` in a column that isn't nullable.
#[must_use]
pub fn in_memory(entries: &[Entry], schema: &TableSchema) -> (Vec<Vec<u8>>, Vec<u8>) {
    let fields = layout::fields(schema);
    lay_out(entries, schema, |c, value, bytes| layout::write(value, fields[c], bytes))
}

/// Lays out what `in_memory` returns, but `write(column, value, bytes)` writes each value, at the
/// start of `bytes`. A `NULL`'s field repeats the previous row's, which compresses well.
fn lay_out(
    entries: &[Entry],
    schema: &TableSchema,
    mut write: impl FnMut(usize, &Value, &mut [u8]),
) -> (Vec<Vec<u8>>, Vec<u8>) {
    let fields = RowFields::of(schema);
    let sizes: Vec<usize> = fields.all.iter().map(|&field| layout::field_size(field)).collect();
    let mut sections: Vec<Vec<u8>> =
        sizes.iter().map(|size| vec![0; entries.len() * size]).collect();
    let mut deleted = vec![0; entries.len()];
    write_entries(entries, schema.key(), &mut deleted, |i, c, value| {
        let size = sizes[c];
        let at = i * size;
        if let Some(value) = value {
            write(c, value, &mut sections[c][at..]);
            return;
        }
        let flag = fields.null_flags[c].expect("a NULL's column is nullable");
        sections[flag][i] = 1;
        if i > 0 {
            sections[c].copy_within(at - size..at, at);
        }
    });
    (sections, deleted)
}

/// What each section holds, in the file's order.
pub(super) fn contents(schema: &TableSchema, codecs: &[Codecs]) -> Vec<Contents> {
    let mut contents = Vec::new();
    for column in stored_columns(schema, codecs, |_| 0) {
        contents.push(Contents::Column(column));
    }
    contents.push(Contents::Deleted);
    contents
}

/// `entries` as the sections of an sstable of a table of `schema`, each column with its `codecs`.
pub(super) fn sections(entries: &[Entry], schema: &TableSchema, codecs: &[Codecs]) -> Vec<Section> {
    let fields = layout::fields(schema);
    let mut texts = vec![Vec::new(); fields.len()];
    let (mut values, deleted) = lay_out(entries, schema, |c, value, bytes| {
        encode_field(value, fields[c], bytes, &mut texts[c]);
    });
    values.push(deleted);
    texts.push(Vec::new());

    let mut sections = Vec::with_capacity(values.len());
    for (i, contents) in contents(schema, codecs).into_iter().enumerate() {
        // The flags, whose sections come after the columns', are compressed as the table is.
        let own = schema.columns().get(i).and_then(|column| column.compression);
        sections.push(Section {
            rows: entries.len(),
            values: take(&mut values[i]),
            text: take(&mut texts[i]),
            contents,
            compression: own.unwrap_or(schema.compression()),
        });
    }
    sections
}

/// Encodes the section of a `column`, made of its `values` and `text`. Also returns the section's
/// size unpacked.
pub(super) fn encode(mut values: Vec<u8>, text: &[u8], column: &StoredColumn) -> (Vec<u8>, usize) {
    let width = layout::field_size(column.field);
    encode_values(&mut values, width, slice::from_ref(column));
    if let Some(packer) = column.codecs.packer {
        let referenced = column.field.place == Place::Referenced;
        let text = referenced.then_some(text);
        return packers::pack(packer, &Values { fields: &values, width, text });
    }
    values.extend_from_slice(text);
    let size = values.len();
    (values, size)
}

/// Decodes the section of a `column`, of `rows` rows and `size` bytes unpacked.
///
/// # Errors
/// If it's missing rows, or has a value that `Decoded::new` rejects.
pub(super) fn decode(
    mut bytes: Vec<u8>,
    column: &StoredColumn,
    rows: usize,
    size: usize,
) -> io::Result<Decoded> {
    let width = layout::field_size(column.field);
    if let Some(packer) = column.codecs.packer {
        let referenced = column.field.place == Place::Referenced;
        bytes = packers::unpack(packer, &bytes, rows, width, referenced, size)?;
    }
    let values_len = match rows.checked_mul(width) {
        Some(len) if len <= bytes.len() => len,
        _ => return Err(corrupt("a section is missing rows")),
    };
    Decoded::new(bytes, 0..values_len, width, slice::from_ref(column), values_len)
}

/// The file of an sstable of `rows` rows, made of its `sections`.
pub(super) fn file(rows: usize, sections: &[Vec<u8>]) -> Vec<u8> {
    let len = header_len(sections.len()) + sections.iter().map(Vec::len).sum::<usize>();
    let mut file = Vec::with_capacity(len);
    file.extend_from_slice(&(rows as u64).to_le_bytes());
    file.extend_from_slice(&(sections.len() as u64 - 1).to_le_bytes()); // without the deleted one
    for section in sections {
        file.extend_from_slice(&(section.len() as u64).to_le_bytes());
    }
    for section in sections {
        file.extend_from_slice(section);
    }
    file
}

/// How many bytes come before the first section of a file with `sections` of them.
pub(super) fn header_len(sections: usize) -> usize {
    (2 + sections) * size_of::<u64>()
}

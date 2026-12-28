//! The format of a `COLUMNAR` table's sstables: a section per column. Values of one column resemble
//! each other more than those of one row do, so they compress better, and a column can be read
//! without the others.
//!
//! ```text
//! [a section per column, compressed as the column is]
//!     [values: rows * field size]     -- see `row` and `fields`
//!     [text]                          -- the bytes of a referenced column's values
//! [a section per nullable column, bit-packed, and compressed as the table is]
//!     [flags: rows * u8]              -- 1 for a NULL
//! [the deleted section, compressed as the table is]
//!     [deleted: rows * u8]            -- 1 for a tombstone, which only has its key
//! ```
//!
//! The manifest says how long each section is, and so where it starts.
//!
//! Before it's compressed, a column goes through its transforms (see `transforms`), and then
//! through its packer, if it has one, which writes the whole section in another shape (see
//! `packers`).

use super::fields::{StoredColumn, encode_field, stored_columns, write_entries};
use super::packers::{self, Values};
use super::transforms::encode_values;
use super::{Decoded, Section, SectionFormat, corrupt};
use crate::Entry;
use crate::row::field::{self, Field};
use crate::row::{Layout, RowFields};
use language::schema::{Codecs, TableSchema};
use language::types::DataType;
use language::value::Value;
use std::io;
use std::slice;

/// Rows laid out as columns.
pub struct Columns {
    /// The values of each field of `RowFields`, one per row.
    pub fields: Vec<Vec<u8>>,
    /// Each row's deleted flag, 1 for a tombstone.
    pub deleted: Vec<u8>,
}

/// `entries`, of a table of `schema`, as columns. Referenced fields point into `entries`.
///
/// # Panics
/// If a row has a `NULL` in a column that isn't nullable.
#[must_use]
pub fn in_memory(entries: &[Entry], schema: &TableSchema) -> Columns {
    let fields = RowFields::of(schema).all;
    lay_out(entries, schema, |c, value, bytes| field::write(value.as_ref(), fields[c], bytes))
}

/// Lays out what `in_memory` returns, but `write(column, value, bytes)` writes each value, at the
/// start of `bytes`. A `NULL`'s field repeats the previous row's, which compresses well.
fn lay_out(
    entries: &[Entry],
    schema: &TableSchema,
    mut write: impl FnMut(usize, &Value, &mut [u8]),
) -> Columns {
    let row_fields = RowFields::of(schema);
    let sizes: Vec<usize> = row_fields.all.iter().map(|&field| field.size()).collect();
    let mut fields: Vec<Vec<u8>> = sizes.iter().map(|size| vec![0; entries.len() * size]).collect();
    let mut deleted = vec![0; entries.len()];
    write_entries(entries, schema.key(), &mut deleted, |i, c, value| {
        let size = sizes[c];
        let at = i * size;
        if let Some(value) = value {
            write(c, value, &mut fields[c][at..]);
            return;
        }
        let flag = row_fields.null_flags[c].expect("a NULL's column is nullable");
        fields[flag][i] = 1;
        if i > 0 {
            fields[c].copy_within(at - size..at, at);
        }
    });
    Columns { fields, deleted }
}

/// The format of each section, in the file's order.
pub(super) fn section_formats(schema: &TableSchema, codecs: &[Codecs]) -> Vec<SectionFormat> {
    let mut formats = Vec::new();
    for column in stored_columns(schema, codecs) {
        formats.push(SectionFormat::Column(column));
    }
    let deleted = StoredColumn { field: Field::from(DataType::Bool), codecs: Codecs::default() };
    formats.push(SectionFormat::Column(deleted));
    formats
}

/// `entries` as the sections of an sstable of a table of `schema`, each column with its `codecs`.
pub(super) fn sections(entries: &[Entry], schema: &TableSchema, codecs: &[Codecs]) -> Vec<Section> {
    let fields = RowFields::of(schema).all;
    let mut texts = vec![Vec::new(); fields.len()];
    let columns = lay_out(entries, schema, |c, value, bytes| {
        encode_field(value, fields[c], bytes, &mut texts[c]);
    });
    let mut contents = Vec::with_capacity(fields.len() + 1);
    for (mut values, text) in columns.fields.into_iter().zip(texts) {
        values.extend_from_slice(&text);
        contents.push(values);
    }
    contents.push(columns.deleted);

    let mut sections = Vec::with_capacity(contents.len());
    let formats = section_formats(schema, codecs);
    for (i, (bytes, format)) in contents.into_iter().zip(formats).enumerate() {
        // The flags, whose sections come after the columns', are compressed as the table is.
        let compression = schema.columns().get(i).and_then(|column| column.compression);
        let compression = compression.unwrap_or(schema.compression());
        sections.push(Section { row_count: entries.len(), bytes, format, compression });
    }
    sections
}

/// Encodes the section of a `column`, of `rows` rows. Also returns the section's size unpacked.
pub(super) fn encode(mut bytes: Vec<u8>, column: &StoredColumn, rows: usize) -> (Vec<u8>, usize) {
    let width = column.field.size();
    let (values, text) = bytes.split_at_mut(rows * width);
    encode_values(values, &Layout::of(&[column.field]), slice::from_ref(column));
    if let Some(packer) = column.codecs.packer {
        let referenced = column.field.is_reference();
        let text = referenced.then_some(&*text);
        return packers::pack(packer, &Values { fields: values, width, text });
    }
    let size = bytes.len();
    (bytes, size)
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
    let width = column.field.size();
    if let Some(packer) = column.codecs.packer {
        let referenced = column.field.is_reference();
        bytes = packers::unpack(packer, &bytes, rows, width, referenced, size)?;
    }
    let values_len = match rows.checked_mul(width) {
        Some(len) if len <= bytes.len() => len,
        _ => return Err(corrupt("a section is missing rows")),
    };
    let layout = Layout::of(&[column.field]);
    Decoded::new(bytes, 0..values_len, &layout, slice::from_ref(column), values_len)
}

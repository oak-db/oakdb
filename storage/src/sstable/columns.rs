//! An sstable stored by column, for a `COLUMNAR` table: each column's values together, and
//! encoded and compressed apart from the others'.
//!
//! Values of one column resemble each other more than those of one row do, so they compress better;
//! and a scan only fetches and decompresses the columns its query reads, by the sections' lengths,
//! which the manifest records too.
//!
//! ```text
//! [rows: u64][sections but the deleted one: u64]
//! [each section's stored length: (columns + nullable columns + 1) * u64]
//! [a section per column, compressed, if it is]
//!     [values: rows * field size]     -- each as in a row (see `layout`)
//!     [text]                          -- for a TEXT, its contents, back to back
//! [a section per nullable column, bit-packed, and compressed as the table is]
//!     [flags: rows * u8]              -- 1 for a NULL
//! [the deleted section, compressed as the table is]
//!     [deleted: rows * u8]            -- 1 for a tombstone, whose key is all it holds
//! ```
//!
//! Before compressing, a column's values are encoded by its transforms, as in a block of rows (see
//! `rows`), and then written by its packer, if it has one (see `packers`).

use super::fields::{decode_rows, encode_field, write_entries};
use super::packers::{self, Values};
use super::transforms::{StoredColumn, encode_values, stored_columns};
use super::{Contents, Section, corrupt};
use crate::Entry;
use crate::layout::{self, Place};
use language::schema::{Codecs, TableSchema};
use language::value::Value;
use std::io;
use std::mem::{size_of, take};

/// `entries`, of a table of `schema`, as a section per field of `layout::fields`, and their deleted
/// flags. `write(column, value, field)` writes each column's field; a `NULL`'s repeats the previous
/// row's, which compresses well.
///
/// # Panics
/// If a row has a `NULL` in a column that isn't nullable.
pub fn lay_out(
    entries: &[Entry],
    schema: &TableSchema,
    mut write: impl FnMut(usize, &Value, &mut [u8]),
) -> (Vec<Vec<u8>>, Vec<u8>) {
    let null_flags = layout::null_flags(schema);
    let sizes: Vec<usize> = layout::fields(schema).into_iter().map(layout::field_size).collect();
    let mut sections: Vec<Vec<u8>> =
        sizes.iter().map(|size| vec![0; entries.len() * size]).collect();
    let mut deleted = vec![0; entries.len()];
    write_entries(entries, schema.key(), &mut deleted, |i, c, value| {
        let (at, size) = (i * sizes[c], sizes[c]);
        if let Some(value) = value {
            write(c, value, &mut sections[c][at..]);
            return;
        }
        sections[null_flags[c].expect("a NULL's column is nullable")][i] = 1;
        if i > 0 {
            sections[c].copy_within(at - size..at, at);
        }
    });
    (sections, deleted)
}

/// What each section holds, in the file's order: a field, or the deleted flags in the last.
pub(super) fn contents(schema: &TableSchema, codecs: &[Codecs]) -> Vec<Contents> {
    let columns = stored_columns(schema, codecs, |_| 0);
    columns.into_iter().map(Contents::Column).chain([Contents::Deleted]).collect()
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
        // The flags, after the columns, are compressed as the table is.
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

/// Encodes a section of a `column`'s `values`, which refer to `text`, to compress. Also returns its
/// size unpacked (see `packers`).
pub(super) fn encode(mut values: Vec<u8>, text: &[u8], column: StoredColumn) -> (Vec<u8>, usize) {
    let width = layout::field_size(column.field);
    let packer = column.codecs.packer;
    let referenced = column.field.place == Place::Referenced;
    encode_values(&mut values, width, &[column]);
    if let Some(packer) = packer {
        let text = referenced.then_some(text);
        return packers::pack(packer, &Values { fields: &values, width, text });
    }
    values.extend_from_slice(text);
    let size = values.len();
    (values, size)
}

/// Decodes a section of `len` rows of a `column`, decompressed: unpacks it if it's packed (see
/// `packers`), to `size` bytes, and then decodes it in place (see `decode_rows`).
///
/// # Errors
/// If it's missing rows, or a string in it is out of bounds or not UTF-8.
pub(super) fn decode(
    bytes: Vec<u8>,
    column: StoredColumn,
    len: usize,
    size: usize,
) -> io::Result<Vec<u8>> {
    let width = layout::field_size(column.field);
    let mut bytes = match column.codecs.packer {
        Some(packer) => {
            let referenced = column.field.place == Place::Referenced;
            packers::unpack(packer, &bytes, len, width, referenced, size)?
        }
        None => bytes,
    };
    let split = len.checked_mul(width).and_then(|at| bytes.split_at_mut_checked(at));
    let (rows, text) = split.ok_or_else(|| corrupt("a section is missing rows"))?;
    decode_rows(rows, width, &[column], text)?;
    Ok(bytes)
}

/// The file of an sstable of `rows` rows, of its `sections`, as they're stored.
pub(super) fn file(rows: usize, sections: &[Vec<u8>]) -> Vec<u8> {
    let len = header_len(sections.len()) + sections.iter().map(Vec::len).sum::<usize>();
    let mut file = Vec::with_capacity(len);
    file.extend_from_slice(&(rows as u64).to_le_bytes());
    file.extend_from_slice(&(sections.len() as u64 - 1).to_le_bytes()); // all but the deleted one
    for section in sections {
        file.extend_from_slice(&(section.len() as u64).to_le_bytes());
    }
    for section in sections {
        file.extend_from_slice(section);
    }
    file
}

/// How many bytes come before the first of `sections` sections: how many rows and sections there
/// are, then each section's length.
pub(super) fn header_len(sections: usize) -> usize {
    (2 + sections) * size_of::<u64>()
}

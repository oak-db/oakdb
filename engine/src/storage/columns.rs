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
//!     [values: rows * field size]     -- each as in a row (see `jit::layout`)
//!     [text]                          -- for a TEXT, its contents, back to back
//! [a section per nullable column, bit-packed, and compressed as the table is]
//!     [flags: rows * u8]              -- 1 for a NULL
//! [the deleted section, compressed as the table is]
//!     [deleted: rows * u8]            -- 1 for a tombstone, whose key is all it holds
//! ```
//!
//! A column's values are encoded by its codecs before compressing, as in a block of rows (see
//! `rows`), and a `BYTE_SPLIT` one's bytes are then reordered (see `codecs`).

use super::codecs::{StoredColumn, encode_values, join_bytes, split_bytes, stored_columns};
use super::encoding::{check_row_widths, corrupt, decode_rows, encode_field, write_entries};
use super::packing::{self, Values};
use super::{Codec, Compression, Entry, TableSchema};
use crate::jit::layout::{self, Place};
use crate::row::Value;
use std::io;
use std::iter::repeat;
use std::mem::{size_of, size_of_val};
use std::ops::Range;

/// How many rows and sections the sstable holds.
const HEADER_LEN: usize = 2 * size_of::<u64>();

/// `entries`, of a table of `schema`, as a section per field of `layout::fields`, and their deleted
/// flags. `write(column, value, field)` writes each column's field; a `NULL`'s repeats the previous
/// row's, which compresses well.
pub(super) fn lay_out_columns(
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

/// A section of an sstable, laid out but not compressed.
pub(super) struct Section {
    /// Its values, as `lay_out_columns` lays them out.
    values: Vec<u8>,
    /// What its values refer to.
    text: Vec<u8>,
    /// Its column, or a nullable one's flags, unless it's the deleted section.
    column: Option<StoredColumn>,
    /// How to compress it.
    pub compression: Compression,
}

impl Section {
    /// The section encoded, to compress, and its size unpacked (see `packing`).
    pub fn encode(self) -> (Vec<u8>, usize) {
        let Section { values: mut bytes, text, column, .. } = self;
        if let Some(column) = column {
            let width = layout::field_size(column.field);
            let (byte_split, packer) = (column.byte_split(), column.packer());
            let referenced = column.field.place == Place::Referenced;
            encode_values(&mut bytes, width, &[column]);
            if byte_split {
                split_bytes(&mut bytes, width);
            }
            if let Some(packer) = packer {
                let text = referenced.then_some(&text[..]);
                return packing::pack(packer, &Values { fields: &bytes, width, text });
            }
        }
        bytes.extend_from_slice(&text);
        let size = bytes.len();
        (bytes, size)
    }
}

/// `entries` (in key order) as the sections of a columnar sstable of a table of `schema`, in the
/// file's order, each column with its `codecs`.
///
/// # Errors
/// If a row doesn't have one value per column.
pub(super) fn sections(
    entries: &[Entry],
    schema: &TableSchema,
    codecs: &[Vec<Codec>],
) -> io::Result<Vec<Section>> {
    let fields = layout::fields(schema);
    check_row_widths(entries, schema.columns().len())?;
    let mut texts = vec![Vec::new(); fields.len()];
    let (columns, deleted) = lay_out_columns(entries, schema, |c, value, bytes| {
        encode_field(value, fields[c], bytes, &mut texts[c]);
    });
    let compression = schema.compression();
    // The flags after the columns are compressed as the table is.
    let own = schema.columns().iter().map(|column| column.compression).chain(repeat(None));
    let stored = stored_columns(schema, codecs, |_| 0);
    let mut sections: Vec<Section> = columns
        .into_iter()
        .zip(texts)
        .zip(stored)
        .zip(own)
        .map(|(((values, text), stored), own)| Section {
            values,
            text,
            column: Some(stored),
            compression: own.unwrap_or(compression),
        })
        .collect();
    sections.push(Section { values: deleted, text: Vec::new(), column: None, compression });
    Ok(sections)
}

/// The file of a columnar sstable of `rows` rows, of its `sections`, as they're stored.
#[must_use]
pub(super) fn file(rows: usize, sections: &[Vec<u8>]) -> Vec<u8> {
    let lengths_len = sections.len() * size_of::<u64>();
    let mut file =
        Vec::with_capacity(HEADER_LEN + lengths_len + sections.iter().map(Vec::len).sum::<usize>());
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

/// Where each of `sections`, which ascend, sits in a file whose sections' lengths are `lengths`.
#[must_use]
pub(super) fn section_ranges(lengths: &[u64], sections: &[usize]) -> Vec<Range<u64>> {
    let first = (HEADER_LEN + size_of_val(lengths)) as u64;
    let range = |&i: &usize| {
        let at = first + lengths[..i].iter().sum::<u64>();
        at..at + lengths[i]
    };
    sections.iter().map(range).collect()
}

/// `ranges`, which ascend, merged where one ends where the next starts: the stretches of the file
/// to fetch, a request each.
#[must_use]
pub(super) fn coalesce<'a>(ranges: impl IntoIterator<Item = &'a Range<u64>>) -> Vec<Range<u64>> {
    let mut stretches: Vec<Range<u64>> = Vec::new();
    for range in ranges {
        match stretches.last_mut() {
            Some(stretch) if stretch.end == range.start => stretch.end = range.end,
            _ => stretches.push(range.clone()),
        }
    }
    stretches
}

/// Where each of `ranges` is in `stretches`, as `coalesce` made them of `ranges`: its stretch, and
/// its bytes there.
#[must_use]
pub(super) fn in_stretches(
    ranges: &[Range<u64>],
    stretches: &[Range<u64>],
) -> Vec<(usize, Range<usize>)> {
    ranges
        .iter()
        .map(|range| {
            // Each section is in the stretch that covers it.
            let s = stretches
                .iter()
                .position(|stretch| stretch.start <= range.start && range.end <= stretch.end);
            let s = s.expect("every section is in a stretch");
            let (from, to) = (range.start - stretches[s].start, range.end - stretches[s].start);
            #[allow(clippy::cast_possible_truncation)] // within the bytes fetched
            (s, from as usize..to as usize)
        })
        .collect()
}

/// Decodes a section of a columnar sstable of `len` rows, decompressed: a `column`'s, unpacked if
/// it's packed (see `packing`) and then decoded in place (see `decode_rows`), or the deleted one, if
/// it's `None`, which is only checked. It's `size` bytes once unpacked. What's returned must not
/// move afterwards, or the pointers to its strings dangle.
///
/// # Errors
/// If it's missing rows, the deleted one isn't a flag per row, or a string in it is out of bounds
/// or not UTF-8.
pub(super) fn decode(
    section: Vec<u8>,
    column: Option<StoredColumn>,
    len: usize,
    size: usize,
) -> io::Result<Vec<u8>> {
    let Some(column) = column else {
        if section.len() != len {
            return Err(corrupt("the deleted section isn't a flag per row"));
        }
        return Ok(section);
    };
    let width = layout::field_size(column.field);
    let mut section = match column.packer() {
        Some(packer) => {
            let referenced = column.field.place == Place::Referenced;
            packing::unpack(packer, &section, len, width, referenced, size)?
        }
        None => section,
    };
    let split = len.checked_mul(width).and_then(|at| section.split_at_mut_checked(at));
    let (rows, text) = split.ok_or_else(|| corrupt("a section is missing rows"))?;
    if column.byte_split() {
        join_bytes(rows, width);
    }
    decode_rows(rows, width, &[column], text)?;
    Ok(section)
}

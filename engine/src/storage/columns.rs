//! An sstable stored by column, for a `COLUMNAR` table: each column's values together and
//! compressed apart from the others'.
//!
//! Values of one column resemble each other more than those of one row do, so they compress better;
//! and a scan only fetches and decompresses the columns its query reads, by the sections' lengths,
//! which the manifest records too.
//!
//! ```text
//! [rows: u64][columns: u64]
//! [each section's compressed length: (columns + 1) * u64]
//! [a section per column, compressed]
//!     [values: rows * field size]     -- each as in a row (see `jit::layout`)
//!     [text]                          -- for a TEXT, its contents, back to back
//! [the deleted section, compressed]
//!     [deleted: rows * u8]            -- 1 for a tombstone, whose key is all it holds
//! ```
//!
//! A `DELTA` column's values are differences, as in a block of rows (see `rows`).

use super::compression::{compress, decompress};
use super::encoding::{
    check_field, check_row_widths, corrupt, encode_field, from_differences, needs_check,
    to_differences, write_entries,
};
use super::{Entry, TableSchema};
use crate::jit::layout::{self, Field};
use crate::row::Value;
use std::cmp::Ordering;
use std::io;
use std::mem::{size_of, size_of_val};
use std::ops::Range;

/// How many rows and columns the sstable holds.
const HEADER_LEN: usize = 2 * size_of::<u64>();

/// `entries` as a section per column of `fields`, and their deleted flags.
/// `write(column, value, field)` writes each field.
pub(super) fn lay_out_columns(
    entries: &[Entry],
    fields: &[Field],
    key_index: usize,
    mut write: impl FnMut(usize, &Value, &mut [u8]),
) -> (Vec<Vec<u8>>, Vec<u8>) {
    let sizes: Vec<usize> = fields.iter().map(|&field| layout::field_size(field)).collect();
    let mut sections: Vec<Vec<u8>> =
        sizes.iter().map(|size| vec![0; entries.len() * size]).collect();
    let mut deleted = vec![0; entries.len()];
    write_entries(entries, key_index, &mut deleted, |i, c, value| {
        write(c, value, &mut sections[c][i * sizes[c]..]);
    });
    (sections, deleted)
}

/// Encodes `entries` (in key order) as a columnar sstable of a table of `schema`. Also returns each
/// section's compressed length, for the manifest.
///
/// # Errors
/// If a row doesn't have one value per column, or compressing fails.
pub(super) fn encode(entries: &[Entry], schema: &TableSchema) -> io::Result<(Vec<u8>, Vec<u64>)> {
    let fields = layout::fields(schema);
    check_row_widths(entries, fields.len())?;
    let mut texts = vec![Vec::new(); fields.len()];
    let (columns, deleted) =
        lay_out_columns(entries, &fields, schema.key_index(), |c, value, bytes| {
            encode_field(value, fields[c], bytes, &mut texts[c]);
        });
    let delta_columns = schema.delta_columns();
    let mut sections = Vec::with_capacity(fields.len() + 1);
    for (c, (mut section, text)) in columns.into_iter().zip(texts).enumerate() {
        if delta_columns.contains(&c) {
            let size = layout::field_size(fields[c]);
            to_differences(&mut section, size, &[(0, size)]);
        }
        section.extend_from_slice(&text);
        sections.push(compress(&section)?);
    }
    sections.push(compress(&deleted)?);

    let lengths_len = sections.len() * size_of::<u64>();
    let mut file =
        Vec::with_capacity(HEADER_LEN + lengths_len + sections.iter().map(Vec::len).sum::<usize>());
    file.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    file.extend_from_slice(&(fields.len() as u64).to_le_bytes());
    for section in &sections {
        file.extend_from_slice(&(section.len() as u64).to_le_bytes());
    }
    for section in &sections {
        file.extend_from_slice(section);
    }
    Ok((file, sections.iter().map(|section| section.len() as u64).collect()))
}

/// A columnar sstable's sections, decompressed.
pub(super) struct Columns {
    /// How many rows it holds.
    pub len: usize,
    /// Each column's section, or `None` for one that wasn't read.
    pub sections: Vec<Option<Vec<u8>>>,
    /// The deleted section: a flag per row, 1 for a tombstone.
    pub deleted: Vec<u8>,
}

/// Where each of the sections needed, of a file whose sections' compressed lengths are `lengths`,
/// sits in the file: those of the columns `needed` marks, and the deleted section, which is the
/// last and always needed. There's a length for each of `needed`'s columns, then the deleted
/// section's.
#[must_use]
pub(super) fn section_ranges(lengths: &[u64], needed: &[bool]) -> Vec<(usize, Range<u64>)> {
    let deleted = lengths.len() - 1;
    let mut at = (HEADER_LEN + size_of_val(lengths)) as u64;
    let mut ranges = Vec::new();
    for (i, &length) in lengths.iter().enumerate() {
        if i == deleted || needed[i] {
            ranges.push((i, at..at + length));
        }
        at += length;
    }
    ranges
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

/// Each of `ranges`' sections, with its index, sliced out of `fetched`: the bytes of `stretches`,
/// as `coalesce` made them of `ranges`.
#[must_use]
pub(super) fn slice_sections<'a>(
    ranges: &[(usize, Range<u64>)],
    stretches: &[Range<u64>],
    fetched: &'a [Vec<u8>],
) -> Vec<(usize, &'a [u8])> {
    ranges
        .iter()
        .map(|(i, range)| {
            // Each section is in the stretch that covers it.
            let s = stretches
                .iter()
                .position(|stretch| stretch.start <= range.start && range.end <= stretch.end);
            let s = s.expect("every section is in a stretch");
            let (from, to) = (range.start - stretches[s].start, range.end - stretches[s].start);
            #[allow(clippy::cast_possible_truncation)] // within the bytes fetched
            (*i, &fetched[s][from as usize..to as usize])
        })
        .collect()
}

impl Columns {
    /// Decompresses `sections`, each with its index in the file, of a sstable of `len` rows and
    /// `columns` columns. The deleted section, the last, must be among them.
    ///
    /// # Errors
    /// If a section fails its checksum, or an index is past the deleted section's.
    pub(super) fn from_sections(
        len: usize,
        columns: usize,
        sections: &[(usize, &[u8])],
    ) -> io::Result<Columns> {
        let mut read = Columns { len, sections: vec![None; columns], deleted: Vec::new() };
        for &(i, compressed) in sections {
            let section = decompress(compressed)?;
            match i.cmp(&columns) {
                Ordering::Less => read.sections[i] = Some(section),
                Ordering::Equal => read.deleted = section,
                Ordering::Greater => return Err(corrupt("a section is past the deleted one")),
            }
        }
        Ok(read)
    }

    /// Checks the sections of a table of `schema`: each has its rows, and the key's was read. Undoes
    /// their deltas and points their strings at their text; sections never move again.
    ///
    /// # Errors
    /// If a section is missing rows, a string in one is out of bounds or not UTF-8, or the key's
    /// wasn't read.
    pub(super) fn check(&mut self, schema: &TableSchema) -> io::Result<()> {
        let fields = layout::fields(schema);
        if self.deleted.len() != self.len || self.sections.len() != fields.len() {
            return Err(corrupt("a section is missing rows"));
        }
        if self.sections[schema.key_index()].is_none() {
            return Err(io::Error::other("the key's section wasn't read"));
        }
        let delta_columns = schema.delta_columns();
        for (c, section) in self.sections.iter_mut().enumerate() {
            let Some(section) = section else {
                continue;
            };
            let size = layout::field_size(fields[c]);
            let fields_len = self.len.checked_mul(size).filter(|&len| len <= section.len());
            let (bytes, text) = section
                .split_at_mut(fields_len.ok_or_else(|| corrupt("a section is missing rows"))?);
            if delta_columns.contains(&c) {
                from_differences(bytes, size, &[(0, size)]);
            }
            if needs_check(fields[c]) {
                for field in bytes.chunks_exact_mut(size) {
                    check_field(field, fields[c], text)?;
                }
            }
        }
        Ok(())
    }

    /// How many bytes were decompressed.
    #[must_use]
    pub(super) fn decompressed(&self) -> usize {
        self.sections.iter().flatten().map(Vec::len).sum::<usize>() + self.deleted.len()
    }
}

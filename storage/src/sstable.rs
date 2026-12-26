//! How an sstable is written and read as bytes: a table's entries in, a file out, and back.
//!
//! A file is one or more sections, each encoded, compressed and checked apart from the others, so
//! they can be written and read at once. A row sstable is a single section (see `rows`); a columnar
//! one has a section per field, and one of its deleted flags (see `columns`).
//!
//! To write one, `lay_out` its entries, `store` each section, and `assemble` the file. To read one,
//! `locate` the sections to read, then `decompress` and `decode` each.

mod columns;
mod compression;
mod fields;
mod packers;
mod rows;
mod transforms;

pub use columns::lay_out as lay_out_columns;
pub use rows::{HEADER_LEN as ROWS_HEADER_LEN, lay_out as lay_out_rows};

use super::manifest::{SSTableEntry, SectionEntry};
use crate::{Entry, checksum, layout};
use compression::{compress, decompress};
use language::schema::{Codecs, Compression, Storage, TableSchema};
use std::io;
use std::ops::Range;
use transforms::StoredColumn;

// The formats' numbers on disk, which never change meaning: a new version of either format takes a
// fresh one. 0 and 1 were the first version of each.
const ROWS: u32 = 2;
const COLUMNS: u32 = 3;

/// The format an sstable is written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Rows,
    Columns,
}

impl Format {
    /// The one that new sstables of a table with `storage` are written in.
    #[must_use]
    pub fn of(storage: Storage) -> Format {
        match storage {
            Storage::Tabular => Format::Rows,
            Storage::Columnar => Format::Columns,
        }
    }

    pub(super) fn number(self) -> u32 {
        match self {
            Format::Rows => ROWS,
            Format::Columns => COLUMNS,
        }
    }

    pub(super) fn from_number(number: u32) -> Option<Format> {
        match number {
            ROWS => Some(Format::Rows),
            COLUMNS => Some(Format::Columns),
            _ => None,
        }
    }

    /// How many sections an sstable of a table of `schema` has.
    pub(super) fn section_count(self, schema: &TableSchema) -> usize {
        match self {
            Format::Rows => 1,
            Format::Columns => layout::fields(schema).len() + 1, // the deleted one
        }
    }

    /// What each section holds, in the file's order, its columns encoded with `codecs`.
    fn contents(self, schema: &TableSchema, codecs: &[Codecs]) -> Vec<Contents> {
        match self {
            Format::Rows => rows::contents(schema, codecs).into(),
            Format::Columns => columns::contents(schema, codecs),
        }
    }
}

/// What a section holds.
enum Contents {
    /// Whole rows, structs of `row_size` bytes, and their deleted flags.
    Rows { columns: Vec<StoredColumn>, row_size: usize },
    /// A column's values, or a nullable one's flags.
    Column(StoredColumn),
    /// The deleted flags of a columnar sstable.
    Deleted,
}

/// A section to write, laid out but not encoded.
pub struct Section {
    /// How many rows the sstable has.
    rows: usize,
    values: Vec<u8>,
    /// The bytes its referenced values are in.
    text: Vec<u8>,
    contents: Contents,
    compression: Compression,
}

/// `entries` (in key order) as the sections of an sstable of a table of `schema`, in the file's
/// order, each column with its `codecs`.
///
/// # Errors
/// If a row doesn't have one value per column.
pub fn lay_out(
    format: Format,
    entries: &[Entry],
    schema: &TableSchema,
    codecs: &[Codecs],
) -> io::Result<Vec<Section>> {
    fields::check_row_widths(entries, schema.columns().len())?;
    Ok(match format {
        Format::Rows => rows::sections(entries, schema, codecs),
        Format::Columns => columns::sections(entries, schema, codecs),
    })
}

impl Section {
    /// Its bytes as the file holds them, and what the manifest says of them. Slow: it encodes and
    /// compresses them.
    ///
    /// # Errors
    /// If they can't be compressed.
    pub fn store(self) -> io::Result<(Vec<u8>, SectionEntry)> {
        let compression = self.compression;
        let (bytes, size) = self.encode();
        let packed = bytes.len();
        let stored = compress(bytes, compression)?;
        let entry = SectionEntry {
            stored: stored.len() as u64,
            packed,
            size,
            compression,
            checksum: checksum::of(&stored),
        };
        Ok((stored, entry))
    }

    /// Its bytes to compress, and how many they are unpacked.
    fn encode(self) -> (Vec<u8>, usize) {
        let Section { rows, values, text, contents, .. } = self;
        match contents {
            Contents::Rows { columns, row_size } => {
                rows::encode(values, &text, &columns, row_size, rows)
            }
            Contents::Column(column) => columns::encode(values, &text, column),
            Contents::Deleted => {
                let size = values.len();
                (values, size)
            }
        }
    }
}

/// The file of an sstable of `rows` rows, of its `sections`, as `Section::store` returned them.
#[must_use]
pub fn assemble(format: Format, rows: usize, sections: Vec<Vec<u8>>) -> Vec<u8> {
    match format {
        Format::Rows => rows::file(sections),
        Format::Columns => columns::file(rows, &sections),
    }
}

/// A section to read from an sstable's file.
pub struct StoredSection {
    /// Where it is in the file.
    pub range: Range<u64>,
    /// How many rows the sstable has.
    rows: usize,
    contents: Contents,
    entry: SectionEntry,
}

/// The `wanted` sections, by their place in the file, of the sstable that `entry` lists, of a table
/// of `schema`. They're in the file's order.
#[must_use]
pub fn locate(entry: &SSTableEntry, schema: &TableSchema, wanted: &[usize]) -> Vec<StoredSection> {
    let mut start = match entry.format {
        Format::Rows => 0,
        Format::Columns => columns::header_len(entry.sections.len()) as u64,
    };
    let contents = entry.format.contents(schema, &entry.codecs);
    let mut located = Vec::with_capacity(wanted.len());
    for (i, (&section, contents)) in entry.sections.iter().zip(contents).enumerate() {
        let range = start..start + section.stored;
        start = range.end;
        if wanted.contains(&i) {
            located.push(StoredSection {
                range,
                rows: entry.entry_count,
                contents,
                entry: section,
            });
        }
    }
    located
}

impl StoredSection {
    /// Checks `stored`, its bytes in the file, and decompresses them, to `decode`.
    ///
    /// # Errors
    /// If they aren't the ones that were written.
    pub fn decompress(&self, stored: &[u8]) -> io::Result<Vec<u8>> {
        // Stands in for checking every value: `decode` only checks strings.
        if checksum::of(stored) != self.entry.checksum {
            return Err(corrupt("its checksum doesn't match"));
        }
        decompress(stored, self.entry.compression, self.entry.packed)
    }

    /// Decodes `bytes`, decompressed, into the values `lay_out_rows` or `lay_out_columns` lays out.
    /// What's returned must not move afterwards, or the pointers to its strings dangle.
    ///
    /// # Errors
    /// If they don't hold what the manifest says, or a string is out of bounds or not UTF-8.
    pub fn decode(self, bytes: Vec<u8>) -> io::Result<Vec<u8>> {
        let (rows, size) = (self.rows, self.entry.size);
        let decoded = match self.contents {
            Contents::Rows { columns, row_size } => rows::decode(bytes, &columns, row_size, rows)?,
            Contents::Column(column) => columns::decode(bytes, column, rows, size)?,
            Contents::Deleted => {
                if bytes.len() != rows {
                    return Err(corrupt("the deleted section isn't a flag per row"));
                }
                bytes
            }
        };
        if decoded.len() != size {
            return Err(corrupt("it doesn't have the size the manifest says"));
        }
        Ok(decoded)
    }
}

/// Why a file can't be read as an sstable: `what` is wrong with it.
fn corrupt(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("corrupt sstable: {what}"))
}

//! An sstable: a file with some of a table's rows, in key order.
//!
//! The file is its sections, one after the other. Each is encoded, compressed and checked apart
//! from the others, so they can be written and read in parallel, and a query only reads the ones
//! it needs:
//!
//! - A `TABULAR` table's file has a single section, with whole rows (see `rows`).
//! - A `COLUMNAR` one's has a section for each column, one for the flags of each nullable column,
//!   and one that says which rows are deleted (see `columns`).
//!
//! To write one, `lay_out` its entries, `store` each section, and `assemble` the file. To read one,
//! `locate` the sections to read, then `decompress` and `decode` each.

mod columns;
mod compression;
mod decoded;
mod fields;
mod numbers;
mod packers;
mod rows;
mod transforms;

pub use columns::{Columns, in_memory as columns_in_memory};
pub use decoded::Decoded;
pub use rows::{Rows, in_memory as rows_in_memory};

use crate::manifest::{SSTableEntry, SectionEntry};
use crate::row::{Layout, RowFields};
use crate::{Entry, checksum};
use compression::{compress, decompress};
use fields::StoredColumn;
use language::schema::{Codecs, Compression, Storage, TableSchema};
use std::io;
use std::ops::Range;

/// The format an sstable is written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Rows,
    Columns,
}

// The formats' numbers in the manifest. A new version of a format takes a new number, and none is
// used again: 0, 1 and 3 were earlier versions.
const ROWS: u32 = 2;
const COLUMNS: u32 = 4;

impl Format {
    /// The one for new sstables of a table with `storage`.
    #[must_use]
    pub fn of(storage: Storage) -> Format {
        match storage {
            Storage::Tabular => Format::Rows,
            Storage::Columnar => Format::Columns,
        }
    }

    /// Undoes `of`.
    pub(crate) fn storage(self) -> Storage {
        match self {
            Format::Rows => Storage::Tabular,
            Format::Columns => Storage::Columnar,
        }
    }

    pub(crate) fn number(self) -> u32 {
        match self {
            Format::Rows => ROWS,
            Format::Columns => COLUMNS,
        }
    }

    pub(crate) fn from_number(number: u32) -> Option<Format> {
        match number {
            ROWS => Some(Format::Rows),
            COLUMNS => Some(Format::Columns),
            _ => None,
        }
    }

    /// How many sections an sstable of a table of `schema` has.
    pub(crate) fn section_count(self, schema: &TableSchema) -> usize {
        match self {
            Format::Rows => 1,
            Format::Columns => RowFields::of(schema).all.len() + 1, // the deleted one
        }
    }

    /// The format of each section, in the file's order, when the columns have `codecs`.
    fn sections(self, schema: &TableSchema, codecs: &[Codecs]) -> Vec<SectionFormat> {
        match self {
            Format::Rows => vec![rows::section_format(schema, codecs)],
            Format::Columns => columns::section_formats(schema, codecs),
        }
    }
}

/// How to read a section's bytes, once decompressed. The manifest and the table's schema tell it.
enum SectionFormat {
    /// Whole rows, with a field for each of `columns`, then a flag for each row, 1 if it's deleted.
    Rows { columns: Vec<StoredColumn>, layout: Layout },
    /// A column's values, one after the other. The flags of a nullable column, and those of the
    /// deleted rows, are stored as a `BOOL` column.
    Column(StoredColumn),
}

/// A section to write, laid out but not encoded.
pub struct Section {
    /// How many rows it covers.
    row_count: usize,
    /// Its rows or values, as `format` says, then the bytes of the referenced ones.
    bytes: Vec<u8>,
    format: SectionFormat,
    compression: Compression,
}

/// The sections of a new sstable, in the order they go in the file.
///
/// - `entries`: the rows to write, sorted by key.
/// - `schema`: their table's.
/// - `codecs`: those of each column, in the table's order.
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
        Format::Rows => vec![rows::section(entries, schema, codecs)],
        Format::Columns => columns::sections(entries, schema, codecs),
    })
}

impl Section {
    /// Its bytes for the file, encoded and compressed, which is slow, and what the manifest says of
    /// them.
    ///
    /// # Errors
    /// If they can't be compressed.
    pub fn store(self) -> io::Result<(Vec<u8>, SectionEntry)> {
        let compression = self.compression;
        let (encoded, size) = self.encode();
        let packed = encoded.len();
        let stored = compress(encoded, compression)?;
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
        let Section { row_count, bytes, format, .. } = self;
        match format {
            SectionFormat::Rows { columns, layout } => {
                rows::encode(bytes, &columns, &layout, row_count)
            }
            SectionFormat::Column(column) => columns::encode(bytes, &column, row_count),
        }
    }
}

/// The file of an sstable, made of the bytes of its `sections`, in order.
#[must_use]
pub fn assemble(sections: Vec<Vec<u8>>) -> Vec<u8> {
    let len: usize = sections.iter().map(Vec::len).sum();
    let mut sections = sections.into_iter();
    // The others go after the first, so a file with a single section isn't copied.
    let mut file = sections.next().unwrap_or_default();
    file.reserve_exact(len - file.len());
    for section in sections {
        file.extend_from_slice(&section);
    }
    file
}

/// A section to read from an sstable's file.
pub struct StoredSection {
    /// Where it is in the file.
    pub range: Range<u64>,
    /// How many rows it covers.
    row_count: usize,
    format: SectionFormat,
    entry: SectionEntry,
}

/// The `wanted` sections, given by their place in the file, of the sstable that `entry` describes,
/// of a table of `schema`. They're returned in the file's order.
#[must_use]
pub fn locate(entry: &SSTableEntry, schema: &TableSchema, wanted: &[usize]) -> Vec<StoredSection> {
    let mut start = 0;
    let formats = entry.format.sections(schema, &entry.codecs);
    let mut located = Vec::with_capacity(wanted.len());
    for (i, (&section, format)) in entry.sections.iter().zip(formats).enumerate() {
        let range = start..start + section.stored;
        start = range.end;
        if wanted.contains(&i) {
            located.push(StoredSection {
                range,
                row_count: entry.entry_count,
                format,
                entry: section,
            });
        }
    }
    located
}

impl StoredSection {
    /// Checks and decompresses `stored`, its bytes in the file.
    ///
    /// # Errors
    /// If they aren't the ones that were written.
    pub fn decompress(&self, stored: &[u8]) -> io::Result<Vec<u8>> {
        // `decode` only checks strings, and trusts this for the other values.
        if checksum::of(stored) != self.entry.checksum {
            return Err(corrupt("its checksum doesn't match"));
        }
        decompress(stored, self.entry.compression, self.entry.packed)
    }

    /// Decodes `bytes`, which `decompress` returned. The result is laid out as `rows_in_memory` or
    /// `columns_in_memory` does it, followed by its text.
    ///
    /// # Errors
    /// If they don't hold what the manifest says, or a string is out of bounds or not UTF-8.
    pub fn decode(self, bytes: Vec<u8>) -> io::Result<Decoded> {
        let (row_count, size) = (self.row_count, self.entry.size);
        let decoded = match self.format {
            SectionFormat::Rows { columns, layout } => {
                rows::decode(bytes, &columns, &layout, row_count)?
            }
            SectionFormat::Column(column) => columns::decode(bytes, &column, row_count, size)?,
        };
        if decoded.len() != size {
            return Err(corrupt("it doesn't have the size the manifest says"));
        }
        Ok(decoded)
    }
}

/// The error of a damaged sstable: `what` is wrong with it.
fn corrupt(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("corrupt sstable: {what}"))
}

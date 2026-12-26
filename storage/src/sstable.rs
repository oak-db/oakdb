//! An sstable: a file with some of a table's rows, in key order. A `TABULAR` table's are written by
//! row (see `rows`), and a `COLUMNAR` one's by column (see `columns`).
//!
//! The file is made of sections, each encoded, compressed and checked apart from the others, so
//! they can be written and read in parallel, and only the ones needed are read.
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

pub use columns::in_memory as columns_in_memory;
pub use decoded::Decoded;
pub use rows::{Rows, in_memory as rows_in_memory};

use crate::manifest::{SSTableEntry, SectionEntry};
use crate::{Entry, checksum, layout};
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
// used again: 0 and 1 were the first versions.
const ROWS: u32 = 2;
const COLUMNS: u32 = 3;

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
            Format::Columns => layout::fields(schema).len() + 1, // the deleted one
        }
    }

    /// What each section holds, in the file's order, when the columns have `codecs`.
    fn contents(self, schema: &TableSchema, codecs: &[Codecs]) -> Vec<Contents> {
        match self {
            Format::Rows => vec![rows::contents(schema, codecs)],
            Format::Columns => columns::contents(schema, codecs),
        }
    }
}

/// What a section holds.
enum Contents {
    /// Whole rows, of `row_size` bytes each, and their deleted flags.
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
    /// The bytes of its referenced values.
    text: Vec<u8>,
    contents: Contents,
    compression: Compression,
}

/// Lays out `entries`, in key order, as the sections of an sstable of a table of `schema`, in the
/// file's order. `codecs` are each column's.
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
        let Section { rows, values, text, contents, .. } = self;
        match contents {
            Contents::Rows { columns, row_size } => {
                rows::encode(values, &text, &columns, row_size, rows)
            }
            Contents::Column(column) => columns::encode(values, &text, &column),
            Contents::Deleted => {
                let size = values.len();
                (values, size)
            }
        }
    }
}

/// The file of an sstable of `rows` rows, made of the bytes of its `sections`, in order.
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

/// The `wanted` sections, given by their place in the file, of the sstable that `entry` describes,
/// of a table of `schema`. They're returned in the file's order.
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
        let (rows, size) = (self.rows, self.entry.size);
        let decoded = match self.contents {
            Contents::Rows { columns, row_size } => rows::decode(bytes, &columns, row_size, rows)?,
            Contents::Column(column) => columns::decode(bytes, &column, rows, size)?,
            Contents::Deleted => {
                if bytes.len() != rows {
                    return Err(corrupt("the deleted section isn't a flag per row"));
                }
                Decoded::of_flags(bytes)
            }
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

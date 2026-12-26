//! A table's manifest: its schema, and its sstables, with what can be known of each without reading
//! it.
//!
//! ```text
//! [version: u32][checksum: u64]     -- see `format`
//! [storage: u8][compression]
//! [columns: u32][each column]
//! [key columns: u32][each one's place among the columns: u32]
//! [sstables: u32], then for each one:
//!     [object key][format: u32][rows: u64]
//!     [first key][last key]         -- see `key`
//!     [each column's min and max]   -- see `min_max`
//!     [each column's codecs]
//!     [sections: u32], then for each one:
//!         [stored: u64][packed: u64][size: u64][compression][checksum: u64]
//! ```

use crate::format::{Reader, Writer};
use crate::key::Bound;
use crate::min_max::{self, MinMax};
use crate::sstable::Format;
use language::schema::{Codecs, ColumnSchema, Compression, TableSchema};
use std::io;

/// The version `write` writes, and the only one `read` reads.
const CURRENT_MANIFEST_VERSION: u32 = 11;

/// What the manifest says of an sstable.
#[derive(Debug, Clone, PartialEq)]
pub struct SSTableEntry {
    /// Its object's key, relative to the table's own prefix.
    pub object_key: String,
    pub format: Format,
    /// How many rows it holds, tombstones included.
    pub entry_count: usize,
    pub first_key: Bound,
    pub last_key: Bound,
    /// Each column's; `None` for one without values.
    pub min_max: Vec<Option<MinMax>>,
    /// Each column's.
    pub codecs: Vec<Codecs>,
    /// In the file's order.
    pub sections: Vec<SectionEntry>,
}

/// What the manifest says of a section of an sstable. Its three sizes are in bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectionEntry {
    /// In the file.
    pub(crate) stored: u64,
    /// Decompressed, but still packed, if its column has a packer.
    pub(crate) packed: usize,
    /// In memory, decompressed and unpacked.
    pub(crate) size: usize,
    pub(crate) compression: Compression,
    /// Of its bytes in the file.
    pub(crate) checksum: u64,
}

impl SSTableEntry {
    /// The sections to read for the fields that `needed` marks, each as its place in the file and
    /// its size in memory. `needed` must mark the key's fields.
    #[must_use]
    pub fn sections_for(&self, needed: &[bool]) -> Vec<(usize, usize)> {
        let mut wanted = Vec::new();
        for (i, section) in self.sections.iter().enumerate() {
            let is_wanted = match self.format {
                Format::Rows => true,
                // The section after the fields' has the deleted flags, which are always needed.
                Format::Columns => needed.get(i).is_none_or(|&needed| needed),
            };
            if is_wanted {
                wanted.push((i, section.size));
            }
        }
        wanted
    }

    /// How many bytes `sections_for(needed)` take in memory.
    #[must_use]
    pub fn size(&self, needed: &[bool]) -> usize {
        self.sections_for(needed).iter().map(|(_, size)| size).sum()
    }
}

/// The bytes of the manifest of a table of `schema` that has `sstables`.
#[must_use]
pub fn write(schema: &TableSchema, sstables: &[SSTableEntry]) -> Vec<u8> {
    let mut writer = Writer::default();
    write_schema(&mut writer, schema);
    writer.len(sstables.len());
    for sstable in sstables {
        write_sstable(&mut writer, sstable);
    }
    writer.into_file(CURRENT_MANIFEST_VERSION)
}

/// The schema and the sstables in a manifest that `write` wrote.
///
/// # Errors
/// `InvalidData` if it's of another version, or is damaged.
pub fn read(bytes: &[u8]) -> io::Result<(TableSchema, Vec<SSTableEntry>)> {
    let mut reader = Reader::of_file("manifest", bytes, CURRENT_MANIFEST_VERSION)?;
    let schema = read_schema(&mut reader)?;
    let mut sstables = Vec::new();
    for _ in 0..reader.len()? {
        sstables.push(read_sstable(&mut reader, &schema)?);
    }
    reader.finish()?;
    Ok((schema, sstables))
}

fn write_schema(writer: &mut Writer, schema: &TableSchema) {
    writer.storage(schema.storage());
    writer.compression(schema.compression());
    writer.len(schema.columns().len());
    for column in schema.columns() {
        writer.column(column);
    }
    writer.len(schema.key().len());
    for &c in schema.key() {
        writer.len(c);
    }
}

fn read_schema(reader: &mut Reader) -> io::Result<TableSchema> {
    let storage = reader.storage()?;
    let compression = reader.compression()?;
    let mut columns = Vec::new();
    for _ in 0..reader.len()? {
        columns.push(reader.column()?);
    }
    let mut key = Vec::new();
    for _ in 0..reader.len()? {
        let Some(column) = columns.get(reader.len()?) else {
            return Err(reader.corrupt("its key isn't a column"));
        };
        key.push(column.name.clone());
    }
    let key: Vec<&str> = key.iter().map(String::as_str).collect();
    TableSchema::new(columns, &key, storage, compression)
        .map_err(|e| reader.corrupt(&format!("its schema is invalid: {e}")))
}

fn write_sstable(writer: &mut Writer, sstable: &SSTableEntry) {
    writer.string(&sstable.object_key);
    writer.u32(sstable.format.number());
    writer.size(sstable.entry_count);
    sstable.first_key.write(writer);
    sstable.last_key.write(writer);
    for min_max in &sstable.min_max {
        min_max::write(writer, min_max.as_ref());
    }
    for codecs in &sstable.codecs {
        writer.codecs(codecs);
    }
    writer.len(sstable.sections.len());
    for section in &sstable.sections {
        write_section(writer, section);
    }
}

/// Reads an sstable of a table of `schema`.
fn read_sstable(reader: &mut Reader, schema: &TableSchema) -> io::Result<SSTableEntry> {
    let types = schema.column_types();
    let key_types: Vec<_> = schema.key().iter().map(|&c| types[c]).collect();

    let object_key = reader.string()?;
    let number = reader.u32()?;
    let Some(format) = Format::from_number(number) else {
        return Err(reader.corrupt(&format!("no sstable format is {number}")));
    };
    let entry_count = reader.size()?;
    let first_key = Bound::read(reader, &key_types)?;
    let last_key = Bound::read(reader, &key_types)?;
    let mut min_max = Vec::with_capacity(types.len());
    for &data_type in &types {
        min_max.push(min_max::read(reader, data_type)?);
    }
    let mut codecs = Vec::with_capacity(types.len());
    for column in schema.columns() {
        let stored = ColumnSchema { codecs: reader.codecs()?, compression: None, ..column.clone() };
        if let Err(e) = stored.check_storage(format.storage()) {
            return Err(reader.corrupt(&format!("an sstable's codecs are invalid: {e}")));
        }
        codecs.push(stored.codecs);
    }
    let mut sections = Vec::new();
    for _ in 0..reader.len()? {
        sections.push(read_section(reader)?);
    }
    if sections.len() != format.section_count(schema) {
        return Err(reader.corrupt("an sstable doesn't have the sections of its format"));
    }
    Ok(SSTableEntry {
        object_key,
        format,
        entry_count,
        first_key,
        last_key,
        min_max,
        codecs,
        sections,
    })
}

fn write_section(writer: &mut Writer, section: &SectionEntry) {
    writer.u64(section.stored);
    writer.size(section.packed);
    writer.size(section.size);
    writer.compression(section.compression);
    writer.u64(section.checksum);
}

fn read_section(reader: &mut Reader) -> io::Result<SectionEntry> {
    Ok(SectionEntry {
        stored: reader.u64()?,
        packed: reader.size()?,
        size: reader.size()?,
        compression: reader.compression()?,
        checksum: reader.u64()?,
    })
}

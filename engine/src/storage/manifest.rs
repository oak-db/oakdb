//! A table's manifest: its schema, and the sstables it has, with what a scan needs to know of each
//! without reading it.

use super::format::{Reader, Writer};
use super::key::Bound;
use super::min_max::{self, MinMax};
use super::{Codec, Compression, Storage, TableSchema};
use std::io;

/// The manifest version this engine writes, and the only one it reads.
const CURRENT_MANIFEST_VERSION: u32 = 9;

// The formats an sstable can be in, recorded as its entry's `format_version`. Both formats share
// this one number space, and a number never changes meaning: a new version of either takes a fresh
// one. 0 and 1 were the first version of each.

/// Rows (see `block`).
pub(super) const ROWS_V1: u32 = 2;
/// Columns (see `columns`).
pub(super) const COLUMNS_V1: u32 = 3;

/// The manifest's record of one sstable.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct SSTableEntry {
    /// Its object's key, relative to the table's own prefix (e.g. `0.sst`).
    pub object_key: String,
    /// The format it was written in: `ROWS_V1` or `COLUMNS_V1`.
    pub format_version: u32,
    /// How many rows it holds, tombstones included.
    pub entry_count: u64,
    /// Its first and last keys, cut short (see `key::Bound`).
    pub first_key: Bound,
    pub last_key: Bound,
    /// Each column's least and greatest value (see `min_max`).
    pub min_max: Vec<Option<MinMax>>,
    /// When it was flushed.
    pub created_at_unix_ms: u128,
    /// Each column's codecs: the table's when it was flushed.
    pub codecs: Vec<Vec<Codec>>,
    /// Its sections, in the file's order; a row sstable is a single one.
    pub sections: Vec<SectionEntry>,
}

/// The manifest's record of a section of an sstable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SectionEntry {
    /// How many bytes it takes in the file, to fetch only the sections a scan needs.
    pub stored: u64,
    /// How many bytes it takes decompressed, still packed (see `packing`).
    pub packed: usize,
    /// How many bytes it takes in memory: unpacked, if it was packed.
    pub size: usize,
    pub compression: Compression,
    /// Of its bytes in the file.
    pub checksum: u64,
}

impl SSTableEntry {
    /// The sections to read for the columns `needed` marks, which include the key's, each with its
    /// decompressed size: those columns', and the deleted one, which is the last. A row sstable is
    /// read whole.
    pub(super) fn sections_for(&self, needed: &[bool]) -> Vec<(usize, usize)> {
        let sections = self.sections.iter().map(|section| section.size).enumerate();
        sections.filter(|&(i, _)| needed.get(i).is_none_or(|&needed| needed)).collect()
    }

    /// How many bytes reading it for the columns `needed` marks takes, decompressed.
    pub(super) fn size(&self, needed: &[bool]) -> usize {
        self.sections_for(needed).iter().map(|(_, size)| size).sum()
    }
}

/// The bytes of a manifest of a table of `schema` and its `sstables`: its version, its storage, its
/// compression, its columns, which ones make the key, then its sstables, each with its first and
/// last keys, its columns' min and max, its codecs and its sections.
pub(super) fn write(schema: &TableSchema, sstables: &[SSTableEntry]) -> Vec<u8> {
    let mut writer = Writer::default();
    writer.u32(CURRENT_MANIFEST_VERSION);
    writer.u8(match schema.storage() {
        Storage::Tabular => 0,
        Storage::Columnar => 1,
    });
    writer.compression(schema.compression());
    writer.len(schema.columns().len());
    for column in schema.columns() {
        writer.column(column);
    }
    writer.len(schema.key().len());
    for &c in schema.key() {
        writer.len(c);
    }
    writer.len(sstables.len());
    for sstable in sstables {
        writer.string(&sstable.object_key);
        writer.u32(sstable.format_version);
        writer.u64(sstable.entry_count);
        sstable.first_key.write(&mut writer);
        sstable.last_key.write(&mut writer);
        for min_max in &sstable.min_max {
            min_max::write(min_max.as_ref(), &mut writer);
        }
        writer.u128(sstable.created_at_unix_ms);
        for codecs in &sstable.codecs {
            writer.codecs(codecs);
        }
        writer.len(sstable.sections.len());
        for section in &sstable.sections {
            writer.u64(section.stored);
            writer.u64(section.packed as u64);
            writer.u64(section.size as u64);
            writer.compression(section.compression);
            writer.u64(section.checksum);
        }
    }
    writer.bytes
}

/// The schema and sstables of a manifest of `bytes`, as `write` wrote them.
///
/// # Errors
/// `InvalidData` if it's of a version this engine doesn't read, or isn't a manifest.
pub(super) fn read(bytes: &[u8]) -> io::Result<(TableSchema, Vec<SSTableEntry>)> {
    let mut reader = Reader::new("manifest", bytes);
    reader.version(CURRENT_MANIFEST_VERSION)?;
    let storage = match reader.u8()? {
        0 => Storage::Tabular,
        1 => Storage::Columnar,
        other => return Err(reader.corrupt(&format!("no storage is {other}"))),
    };
    let compression = reader.compression()?;
    let columns = (0..reader.len()?).map(|_| reader.column()).collect::<io::Result<Vec<_>>>()?;
    let key = (0..reader.len()?)
        .map(|_| {
            let c = reader.len()?;
            let column = columns.get(c).ok_or_else(|| reader.corrupt("its key isn't a column"))?;
            Ok(column.name.clone())
        })
        .collect::<io::Result<Vec<_>>>()?;
    let key: Vec<&str> = key.iter().map(String::as_str).collect();
    let schema = TableSchema::new(columns, &key, storage, compression)
        .map_err(|e| reader.corrupt(&format!("its schema is invalid: {e}")))?;
    let types = schema.column_types();
    let key_types: Vec<_> = schema.key().iter().map(|&c| types[c]).collect();
    let sstables = (0..reader.len()?)
        .map(|_| {
            Ok(SSTableEntry {
                object_key: reader.string()?,
                format_version: reader.u32()?,
                entry_count: reader.u64()?,
                first_key: Bound::read(&mut reader, &key_types)?,
                last_key: Bound::read(&mut reader, &key_types)?,
                min_max: types
                    .iter()
                    .map(|&data_type| min_max::read(&mut reader, data_type))
                    .collect::<io::Result<_>>()?,
                created_at_unix_ms: reader.u128()?,
                codecs: types.iter().map(|_| reader.codecs()).collect::<io::Result<_>>()?,
                sections: (0..reader.len()?)
                    .map(|_| {
                        Ok(SectionEntry {
                            stored: reader.u64()?,
                            packed: usize::try_from(reader.u64()?).map_err(io::Error::other)?,
                            size: usize::try_from(reader.u64()?).map_err(io::Error::other)?,
                            compression: reader.compression()?,
                            checksum: reader.u64()?,
                        })
                    })
                    .collect::<io::Result<_>>()?,
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    reader.finish()?;
    Ok((schema, sstables))
}

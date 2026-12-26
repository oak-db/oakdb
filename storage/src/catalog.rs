//! The catalog: the names of every table. Each table's schema is in its own manifest.
//!
//! ```text
//! [version: u32][checksum: u64]     -- see `format`
//! [tables: u32][each one's name]
//! ```

use crate::format::{Reader, Writer};
use std::collections::BTreeSet;
use std::io;

/// The version `write` writes, and the only one `read` reads.
const CURRENT_CATALOG_VERSION: u32 = 2;

/// The bytes of a catalog of `tables`.
#[must_use]
pub fn write(tables: &BTreeSet<String>) -> Vec<u8> {
    let mut writer = Writer::default();
    writer.len(tables.len());
    for name in tables {
        writer.string(name);
    }
    writer.into_file(CURRENT_CATALOG_VERSION)
}

/// The names of the tables in a catalog that `write` wrote.
///
/// # Errors
/// `InvalidData` if it's of another version, or is damaged.
pub fn read(bytes: &[u8]) -> io::Result<BTreeSet<String>> {
    let mut reader = Reader::of_file("catalog", bytes, CURRENT_CATALOG_VERSION)?;
    let mut tables = BTreeSet::new();
    for _ in 0..reader.len()? {
        tables.insert(reader.string()?);
    }
    reader.finish()?;
    Ok(tables)
}

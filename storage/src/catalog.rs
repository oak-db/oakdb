//! The catalog: the names of every table. Each one's schema is in its own manifest.

use super::format::{Reader, Writer};
use std::collections::BTreeSet;
use std::io;

/// The catalog version this engine writes, and the only one it reads.
const CURRENT_CATALOG_VERSION: u32 = 2;

/// The bytes of a catalog of `tables`: its version and checksum, then each name.
#[must_use]
pub fn write(tables: &BTreeSet<String>) -> Vec<u8> {
    let mut writer = Writer::default();
    writer.len(tables.len());
    for name in tables {
        writer.string(name);
    }
    writer.into_file(CURRENT_CATALOG_VERSION)
}

/// The names of a catalog of `bytes`, as `write` wrote them.
///
/// # Errors
/// `InvalidData` if it's of a version this engine doesn't read, or is damaged.
pub fn read(bytes: &[u8]) -> io::Result<BTreeSet<String>> {
    let mut reader = Reader::of_file("catalog", bytes, CURRENT_CATALOG_VERSION)?;
    let tables = (0..reader.len()?).map(|_| reader.string()).collect::<io::Result<_>>()?;
    reader.finish()?;
    Ok(tables)
}

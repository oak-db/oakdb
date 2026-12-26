//! The catalog: the names of every table. Each one's schema is in its own manifest.

use super::format::{Reader, Writer};
use std::collections::BTreeSet;
use std::io;

/// The catalog version this engine writes, and the only one it reads.
const CURRENT_CATALOG_VERSION: u32 = 1;

/// The bytes of a catalog of `tables`: its version, then each name.
#[must_use]
pub fn write(tables: &BTreeSet<String>) -> Vec<u8> {
    let mut writer = Writer::default();
    writer.u32(CURRENT_CATALOG_VERSION);
    writer.len(tables.len());
    for name in tables {
        writer.string(name);
    }
    writer.bytes
}

/// The names of a catalog of `bytes`, as `write` wrote them.
///
/// # Errors
/// `InvalidData` if it's of a version this engine doesn't read, or isn't a catalog.
pub fn read(bytes: &[u8]) -> io::Result<BTreeSet<String>> {
    let mut reader = Reader::new("catalog", bytes);
    reader.version(CURRENT_CATALOG_VERSION)?;
    let tables = (0..reader.len()?).map(|_| reader.string()).collect::<io::Result<_>>()?;
    reader.finish()?;
    Ok(tables)
}

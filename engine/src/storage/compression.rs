//! How sstables are compressed.

use std::io;

/// zstd's maximum level.
/// Decompression runs at about the same speed whatever level a file was compressed at.
const ZSTD_LEVEL: i32 = 22;

/// `bytes`, compressed, with a checksum. The checksum stands in for checking every value on read:
/// loading a block only checks its strings.
pub(super) fn compress(bytes: &[u8]) -> io::Result<Vec<u8>> {
    let mut compressor = zstd::bulk::Compressor::new(ZSTD_LEVEL)?;
    compressor.include_checksum(true)?;
    compressor.compress(bytes)
}

/// Undoes `compress`, verifying the checksum.
pub(super) fn decompress(compressed: &[u8]) -> io::Result<Vec<u8>> {
    zstd::decode_all(compressed)
}

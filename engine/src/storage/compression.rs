//! How sstables are compressed.

use super::encoding::corrupt;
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

/// Undoes `compress`, verifying the checksum. `size` is how many bytes were compressed.
///
/// # Errors
/// `InvalidData` if `compressed` is corrupt, or isn't of `size` bytes.
pub(super) fn decompress(compressed: &[u8], size: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|_| corrupt("there's no memory for its size"))?;
    zstd::bulk::Decompressor::new()?
        .decompress_to_buffer(compressed, &mut bytes)
        .map_err(|e| corrupt(&e.to_string()))?;
    if bytes.len() != size {
        return Err(corrupt("it doesn't have the size the manifest says"));
    }
    Ok(bytes)
}

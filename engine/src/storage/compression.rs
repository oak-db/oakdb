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

/// Undoes `compress`, verifying the checksum.
///
/// # Errors
/// `InvalidData` if `compressed` is corrupt.
pub(super) fn decompress(compressed: &[u8]) -> io::Result<Vec<u8>> {
    // zstd's header has the size, so the buffer is allocated once, no bigger than needed. Nothing has
    // checked the size yet: if it's corrupt, reserving it or decompressing fails.
    let size = zstd::zstd_safe::get_frame_content_size(compressed).ok().flatten().unwrap_or(0);
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(size).map_err(io::Error::other)?)
        .map_err(|_| corrupt("there's no memory for the size it gives"))?;
    zstd::bulk::Decompressor::new()?
        .decompress_to_buffer(compressed, &mut bytes)
        .map_err(|e| corrupt(&e.to_string()))?;
    Ok(bytes)
}

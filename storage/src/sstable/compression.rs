//! How sstables are compressed and checked.

use super::corrupt;
use crc_fast::CrcAlgorithm;
use language::schema::Compression;
use lz4::liblz4::{BlockChecksum, BlockMode, BlockSize, ContentChecksum};
use std::io::{self, Read, Write};

/// The checksum of `bytes`, as they're stored. It stands in for checking every value on read:
/// loading a block only checks its strings.
pub(super) fn checksum(bytes: &[u8]) -> u64 {
    crc_fast::checksum(CrcAlgorithm::Crc64Nvme, bytes)
}

/// `bytes`, compressed with `compression`.
pub(super) fn compress(bytes: Vec<u8>, compression: Compression) -> io::Result<Vec<u8>> {
    match compression {
        Compression::None => Ok(bytes),
        Compression::Lz4(level) => {
            // Its checksums are left out: `checksum` covers what's stored.
            let mut encoder = lz4::EncoderBuilder::new()
                .block_size(BlockSize::Max4MB)
                .block_mode(BlockMode::Linked)
                .checksum(ContentChecksum::NoChecksum)
                .block_checksum(BlockChecksum::NoBlockChecksum)
                .level(level.into())
                .build(Vec::new())?;
            encoder.write_all(&bytes)?;
            let (stored, finished) = encoder.finish();
            finished.map(|()| stored)
        }
        Compression::Zstd(level) => zstd::bulk::compress(&bytes, level.into()),
    }
}

/// Undoes `compress`. `size` is how many bytes were compressed.
///
/// # Errors
/// `InvalidData` if `stored` is corrupt, or isn't of `size` bytes.
pub(super) fn decompress(
    stored: &[u8],
    compression: Compression,
    size: usize,
) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|_| corrupt("there's no memory for its size"))?;
    let decompressed = match compression {
        Compression::None => {
            bytes.extend_from_slice(stored);
            stored.len()
        }
        Compression::Lz4(_) => {
            let decoder = lz4::Decoder::new(stored).map_err(|e| corrupt(&e.to_string()))?;
            // One byte past `size`, to tell a longer section from a whole one.
            let limit = size as u64 + 1;
            decoder.take(limit).read_to_end(&mut bytes).map_err(|e| corrupt(&e.to_string()))?
        }
        Compression::Zstd(_) => zstd::bulk::Decompressor::new()?
            .decompress_to_buffer(stored, &mut bytes)
            .map_err(|e| corrupt(&e.to_string()))?,
    };
    if decompressed != size {
        return Err(corrupt("it doesn't have the size the manifest says"));
    }
    Ok(bytes)
}

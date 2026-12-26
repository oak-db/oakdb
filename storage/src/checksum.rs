//! The checksum of everything written: each section of an sstable, a manifest, the catalog.

use crc_fast::CrcAlgorithm;

pub(crate) fn of(bytes: &[u8]) -> u64 {
    crc_fast::checksum(CrcAlgorithm::Crc64Nvme, bytes)
}

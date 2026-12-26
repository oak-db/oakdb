//! The checksum of what's written: an sstable's sections, a manifest, a catalog.

use crc_fast::CrcAlgorithm;

pub(super) fn of(bytes: &[u8]) -> u64 {
    crc_fast::checksum(CrcAlgorithm::Crc64Nvme, bytes)
}

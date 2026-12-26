//! How the catalog and a table's manifest are written: a version, the checksum of the rest, then the
//! rest. In it, integers are little-endian, a string and a list come after their length, a key's
//! bound is as `key::Bound::write` writes it, and a column as `types` writes it.

mod types;

use crate::checksum;
use std::io;

/// The bytes of a file being written, after its version and checksum.
#[derive(Default)]
pub(super) struct Writer {
    pub bytes: Vec<u8>,
}

impl Writer {
    pub(crate) fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// The length of a list, before its items.
    pub(crate) fn len(&mut self, len: usize) {
        self.u32(u32::try_from(len).expect("a list of fewer than 2^32 items"));
    }

    pub(crate) fn string(&mut self, text: &str) {
        self.u64(text.len() as u64);
        self.bytes.extend_from_slice(text.as_bytes());
    }

    /// The whole file, of `version`.
    pub(crate) fn into_file(self, version: u32) -> Vec<u8> {
        let mut file = Writer::default();
        file.u32(version);
        file.u64(checksum::of(&self.bytes));
        file.bytes.extend_from_slice(&self.bytes);
        file.bytes
    }
}

/// The bytes of a file being read, `file`, from the start; each read takes what it reads.
pub(super) struct Reader<'a> {
    file: &'static str,
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    /// Reads `bytes` as they are, for a part of a file that's checked elsewhere.
    pub(crate) fn new(file: &'static str, bytes: &'a [u8]) -> Self {
        Reader { file, bytes }
    }

    /// Reads the whole file `bytes`, as `Writer::into_file` returned it, from after its checksum.
    ///
    /// # Errors
    /// `InvalidData` if it isn't of version `expected`, the only one this engine reads, or its
    /// checksum doesn't match.
    pub(crate) fn of_file(file: &'static str, bytes: &'a [u8], expected: u32) -> io::Result<Self> {
        let mut reader = Reader::new(file, bytes);
        let version = reader.u32()?;
        if version != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported {file} version {version}; this engine reads version {expected}"
                ),
            ));
        }
        let checksum = reader.u64()?;
        if checksum::of(reader.bytes) != checksum {
            return Err(reader.corrupt("its checksum doesn't match"));
        }
        Ok(reader)
    }

    /// Why the file can't be read: `what` is wrong with it.
    pub(crate) fn corrupt(&self, what: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, format!("corrupt {}: {what}", self.file))
    }

    /// The next `len` bytes.
    pub(crate) fn take(&mut self, len: usize) -> io::Result<&'a [u8]> {
        if self.bytes.len() < len {
            return Err(self.corrupt("it ends early"));
        }
        let (taken, rest) = self.bytes.split_at(len);
        self.bytes = rest;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("N bytes"))
    }

    pub(crate) fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub(crate) fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// The length of a list, before its items.
    pub(crate) fn len(&mut self) -> io::Result<usize> {
        Ok(self.u32()? as usize)
    }

    pub(crate) fn string(&mut self) -> io::Result<String> {
        let len = usize::try_from(self.u64()?).map_err(|_| self.corrupt("a string is too long"))?;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| self.corrupt("a string isn't UTF-8"))
    }

    /// Checks the whole file was read.
    pub(crate) fn finish(self) -> io::Result<()> {
        if self.bytes.is_empty() { Ok(()) } else { Err(self.corrupt("it goes on past its end")) }
    }
}

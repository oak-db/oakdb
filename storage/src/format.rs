//! Writes and reads the values that make up the catalog and the manifests, one after another.
//! `types` adds the parts of a schema.
//!
//! ```text
//! [version: u32]
//! [checksum: u64]     -- of the rest
//! [the rest]          -- integers are little-endian; a string or a list comes after its length
//! ```

mod types;

use crate::checksum;
use std::io;

/// A file being written, without its version and checksum, which `into_file` adds.
#[derive(Default)]
pub(crate) struct Writer {
    pub bytes: Vec<u8>,
}

impl Writer {
    /// The whole file, of `version`.
    pub(crate) fn into_file(self, version: u32) -> Vec<u8> {
        let mut file = Writer::default();
        file.u32(version);
        file.u64(checksum::of(&self.bytes));
        file.bytes.extend_from_slice(&self.bytes);
        file.bytes
    }

    pub(crate) fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// The length of a list, or a place in one, as a `u32`.
    pub(crate) fn len(&mut self, len: usize) {
        self.u32(u32::try_from(len).expect("a list of fewer than 2^32 items"));
    }

    /// A number of rows or bytes, as a `u64`.
    pub(crate) fn size(&mut self, size: usize) {
        self.u64(size as u64);
    }

    /// Its length, a `u64`, then its UTF-8.
    pub(crate) fn string(&mut self, text: &str) {
        self.size(text.len());
        self.bytes.extend_from_slice(text.as_bytes());
    }
}

/// What's left to read of a file, or of a part of one. Each method takes what it reads.
pub(crate) struct Reader<'a> {
    /// What errors call the file.
    file: &'static str,
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    /// Reads `bytes`, the whole file that `Writer::into_file` returned, from after its checksum.
    ///
    /// # Errors
    /// `InvalidData` if it isn't of version `expected`, or its checksum doesn't match.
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

    /// Reads `bytes`, a part of a file whose checksum was already checked.
    pub(crate) fn new(file: &'static str, bytes: &'a [u8]) -> Self {
        Reader { file, bytes }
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

    pub(crate) fn len(&mut self) -> io::Result<usize> {
        Ok(self.u32()? as usize)
    }

    pub(crate) fn size(&mut self) -> io::Result<usize> {
        usize::try_from(self.u64()?).map_err(io::Error::other)
    }

    pub(crate) fn string(&mut self) -> io::Result<String> {
        let len = usize::try_from(self.u64()?).map_err(|_| self.corrupt("a string is too long"))?;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| self.corrupt("a string isn't UTF-8"))
    }

    /// Checks that nothing is left.
    pub(crate) fn finish(self) -> io::Result<()> {
        if self.bytes.is_empty() { Ok(()) } else { Err(self.corrupt("it goes on past its end")) }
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

    /// The next `N` bytes.
    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("N bytes"))
    }

    /// The error of a damaged file: `what` is wrong with it.
    pub(crate) fn corrupt(&self, what: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, format!("corrupt {}: {what}", self.file))
    }
}

//! How the catalog and a table's manifest are written: integers little-endian, a string after its
//! length, a list after its length, a key's bound as `key::Bound::write` writes it, and a column as
//! `types` writes it.

mod types;

use std::io;

/// The bytes of a file being written.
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

    pub(crate) fn u128(&mut self, value: u128) {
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
}

/// The bytes of a file being read, `file`, from the start; each read takes what it reads.
pub(super) struct Reader<'a> {
    file: &'static str,
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    pub(crate) fn new(file: &'static str, bytes: &'a [u8]) -> Self {
        Reader { file, bytes }
    }

    /// Why the file can't be read: `what` is wrong with it.
    pub(crate) fn corrupt(&self, what: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, format!("corrupt {}: {what}", self.file))
    }

    /// Reads the version, which must be `expected`: the only one this engine reads.
    ///
    /// # Errors
    /// `InvalidData` if it's another.
    pub(crate) fn version(&mut self, expected: u32) -> io::Result<()> {
        let version = self.u32()?;
        if version != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported {} version {version}; this engine reads version {expected}",
                    self.file
                ),
            ));
        }
        Ok(())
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

    pub(crate) fn u128(&mut self) -> io::Result<u128> {
        Ok(u128::from_le_bytes(self.array()?))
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

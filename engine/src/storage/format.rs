//! How the catalog and a table's manifest are written: integers little-endian, a string after its
//! length, a list after its length, a key's bound as `key::Bound::write` writes it, and a type by
//! the codes below. Part of the format, so a code never changes meaning.

use crate::row::{DataType, TimeUnit};
use crate::storage::{BytesType, Codecs, ColumnSchema, ColumnType, Compression, Packer, Transform};
use std::io;
use std::num::NonZeroU32;

// The codes of the types. A `TIME`'s is followed by its unit's. A column's `TEXT(n) INLINE`,
// `TEXT(n)`, `BLOB(n) INLINE` or `BLOB(n)` is followed by its `n`.
const I8: u8 = 0;
const I16: u8 = 1;
const I32: u8 = 2;
const I64: u8 = 3;
const U8: u8 = 4;
const U16: u8 = 5;
const U32: u8 = 6;
const U64: u8 = 7;
const F32: u8 = 8;
const F64: u8 = 9;
const BOOL: u8 = 10;
const TIME: u8 = 11;
const TEXT: u8 = 12;
const INLINE_TEXT: u8 = 13;
const LIMITED_TEXT: u8 = 14;
const BLOB: u8 = 15;
const INLINE_BLOB: u8 = 16;
const LIMITED_BLOB: u8 = 17;
const UUID: u8 = 18;
const DURATION: u8 = 19;

// The codes of a `TIME`'s units.
const DAYS: u8 = 0;
const HOURS: u8 = 1;
const MINUTES: u8 = 2;
const SECONDS: u8 = 3;
const MILLISECONDS: u8 = 4;
const MICROSECONDS: u8 = 5;
const NANOSECONDS: u8 = 6;

// The codes of the codecs: the transforms', then the packers'.
const DELTA: u8 = 0;
const ZIGZAG: u8 = 1;
const XOR: u8 = 2;
const BYTE_SPLIT: u8 = 3;
const RLE: u8 = 4;
const BITPACK: u8 = 5;
const DICTIONARY: u8 = 6;

// The codes of the compressions. LZ4's and zstd's are followed by their level.
const UNCOMPRESSED: u8 = 0;
const LZ4: u8 = 1;
const ZSTD: u8 = 2;

/// The bytes of a file being written.
#[derive(Default)]
pub(super) struct Writer {
    pub bytes: Vec<u8>,
}

impl Writer {
    pub fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    pub fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub fn u128(&mut self, value: u128) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// The length of a list, before its items.
    pub fn len(&mut self, len: usize) {
        self.u32(u32::try_from(len).expect("a list of fewer than 2^32 items"));
    }

    pub fn string(&mut self, text: &str) {
        self.u64(text.len() as u64);
        self.bytes.extend_from_slice(text.as_bytes());
    }

    /// How many codecs there are, then each one's code, the packer's last.
    pub fn codecs(&mut self, codecs: &Codecs) {
        self.len(codecs.transforms.len() + usize::from(codecs.packer.is_some()));
        for transform in &codecs.transforms {
            self.u8(match transform {
                Transform::Delta => DELTA,
                Transform::Zigzag => ZIGZAG,
                Transform::Xor => XOR,
            });
        }
        if let Some(packer) = codecs.packer {
            self.u8(match packer {
                Packer::ByteSplit => BYTE_SPLIT,
                Packer::Rle => RLE,
                Packer::Bitpack => BITPACK,
                Packer::Dictionary => DICTIONARY,
            });
        }
    }

    pub fn compression(&mut self, compression: Compression) {
        match compression {
            Compression::None => self.u8(UNCOMPRESSED),
            Compression::Lz4(level) => {
                self.u8(LZ4);
                self.u8(level);
            }
            Compression::Zstd(level) => {
                self.u8(ZSTD);
                self.u8(level);
            }
        }
    }

    fn column_type(&mut self, column_type: ColumnType) {
        match column_type {
            ColumnType::Normal(data_type) => self.data_type(data_type),
            ColumnType::Limited { bytes, limit, inline } => {
                self.u8(match (bytes, inline) {
                    (BytesType::Text, true) => INLINE_TEXT,
                    (BytesType::Text, false) => LIMITED_TEXT,
                    (BytesType::Blob, true) => INLINE_BLOB,
                    (BytesType::Blob, false) => LIMITED_BLOB,
                });
                self.u32(limit.get());
            }
        }
    }

    fn data_type(&mut self, data_type: DataType) {
        self.u8(match data_type {
            DataType::I8 => I8,
            DataType::I16 => I16,
            DataType::I32 => I32,
            DataType::I64 => I64,
            DataType::U8 => U8,
            DataType::U16 => U16,
            DataType::U32 => U32,
            DataType::U64 => U64,
            DataType::F32 => F32,
            DataType::F64 => F64,
            DataType::Bool => BOOL,
            DataType::Time(_) => TIME,
            DataType::Duration => DURATION,
            DataType::Uuid => UUID,
            DataType::Text => TEXT,
            DataType::Blob => BLOB,
        });
        if let DataType::Time(unit) = data_type {
            self.u8(match unit {
                TimeUnit::Days => DAYS,
                TimeUnit::Hours => HOURS,
                TimeUnit::Minutes => MINUTES,
                TimeUnit::Seconds => SECONDS,
                TimeUnit::Milliseconds => MILLISECONDS,
                TimeUnit::Microseconds => MICROSECONDS,
                TimeUnit::Nanoseconds => NANOSECONDS,
            });
        }
    }

    /// `column`'s name, type, whether it's nullable, its codecs, and its own compression, if it has
    /// one.
    pub fn column(&mut self, column: &ColumnSchema) {
        self.string(&column.name);
        self.column_type(column.column_type);
        self.u8(u8::from(column.nullable));
        self.codecs(&column.codecs);
        self.u8(u8::from(column.compression.is_some()));
        if let Some(compression) = column.compression {
            self.compression(compression);
        }
    }
}

/// The bytes of a file being read, `file`, from the start; each read takes what it reads.
pub(super) struct Reader<'a> {
    file: &'static str,
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn new(file: &'static str, bytes: &'a [u8]) -> Self {
        Reader { file, bytes }
    }

    /// Why the file can't be read: `what` is wrong with it.
    pub fn corrupt(&self, what: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, format!("corrupt {}: {what}", self.file))
    }

    /// Reads the version, which must be `expected`: the only one this engine reads.
    ///
    /// # Errors
    /// `InvalidData` if it's another.
    pub fn version(&mut self, expected: u32) -> io::Result<()> {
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
    pub fn take(&mut self, len: usize) -> io::Result<&'a [u8]> {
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

    pub fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    pub fn u128(&mut self) -> io::Result<u128> {
        Ok(u128::from_le_bytes(self.array()?))
    }

    /// The length of a list, before its items.
    pub fn len(&mut self) -> io::Result<usize> {
        Ok(self.u32()? as usize)
    }

    pub fn string(&mut self) -> io::Result<String> {
        let len = usize::try_from(self.u64()?).map_err(|_| self.corrupt("a string is too long"))?;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| self.corrupt("a string isn't UTF-8"))
    }

    pub fn codecs(&mut self) -> io::Result<Codecs> {
        let mut codecs = Codecs::default();
        for _ in 0..self.len()? {
            if codecs.packer.is_some() {
                return Err(self.corrupt("a codec comes after a packer"));
            }
            match self.u8()? {
                DELTA => codecs.transforms.push(Transform::Delta),
                ZIGZAG => codecs.transforms.push(Transform::Zigzag),
                XOR => codecs.transforms.push(Transform::Xor),
                BYTE_SPLIT => codecs.packer = Some(Packer::ByteSplit),
                RLE => codecs.packer = Some(Packer::Rle),
                BITPACK => codecs.packer = Some(Packer::Bitpack),
                DICTIONARY => codecs.packer = Some(Packer::Dictionary),
                code => return Err(self.corrupt(&format!("no codec is {code}"))),
            }
        }
        Ok(codecs)
    }

    pub fn compression(&mut self) -> io::Result<Compression> {
        Ok(match self.u8()? {
            UNCOMPRESSED => Compression::None,
            LZ4 => Compression::Lz4(self.u8()?),
            ZSTD => Compression::Zstd(self.u8()?),
            code => return Err(self.corrupt(&format!("no compression is {code}"))),
        })
    }

    fn column_type(&mut self) -> io::Result<ColumnType> {
        Ok(ColumnType::Normal(match self.u8()? {
            I8 => DataType::I8,
            I16 => DataType::I16,
            I32 => DataType::I32,
            I64 => DataType::I64,
            U8 => DataType::U8,
            U16 => DataType::U16,
            U32 => DataType::U32,
            U64 => DataType::U64,
            F32 => DataType::F32,
            F64 => DataType::F64,
            BOOL => DataType::Bool,
            TIME => DataType::Time(self.time_unit()?),
            DURATION => DataType::Duration,
            UUID => DataType::Uuid,
            TEXT => DataType::Text,
            BLOB => DataType::Blob,
            INLINE_TEXT => return self.limited(BytesType::Text, true),
            LIMITED_TEXT => return self.limited(BytesType::Text, false),
            INLINE_BLOB => return self.limited(BytesType::Blob, true),
            LIMITED_BLOB => return self.limited(BytesType::Blob, false),
            code => return Err(self.corrupt(&format!("no type is {code}"))),
        }))
    }

    /// The type of a limited column, whose limit comes next.
    fn limited(&mut self, bytes: BytesType, inline: bool) -> io::Result<ColumnType> {
        let limit =
            NonZeroU32::new(self.u32()?).ok_or_else(|| self.corrupt("a limit is 0 bytes"))?;
        Ok(ColumnType::Limited { bytes, limit, inline })
    }

    fn time_unit(&mut self) -> io::Result<TimeUnit> {
        Ok(match self.u8()? {
            DAYS => TimeUnit::Days,
            HOURS => TimeUnit::Hours,
            MINUTES => TimeUnit::Minutes,
            SECONDS => TimeUnit::Seconds,
            MILLISECONDS => TimeUnit::Milliseconds,
            MICROSECONDS => TimeUnit::Microseconds,
            NANOSECONDS => TimeUnit::Nanoseconds,
            code => return Err(self.corrupt(&format!("no unit is {code}"))),
        })
    }

    /// A column, as `Writer::column` wrote it.
    pub fn column(&mut self) -> io::Result<ColumnSchema> {
        let name = self.string()?;
        let column_type = self.column_type()?;
        let nullable = self.u8()? != 0;
        let codecs = self.codecs()?;
        let compression = if self.u8()? == 0 { None } else { Some(self.compression()?) };
        Ok(ColumnSchema { name, column_type, nullable, codecs, compression })
    }

    /// Checks the whole file was read.
    pub fn finish(self) -> io::Result<()> {
        if self.bytes.is_empty() { Ok(()) } else { Err(self.corrupt("it goes on past its end")) }
    }
}

//! Writes and reads the parts of a schema: its columns, their types and codecs, its compression and
//! its storage. Each choice is written as a one-byte code, whose meaning must never change.

use super::{Reader, Writer};
use language::schema::{Codecs, ColumnSchema, ColumnType, Compression, Packer, Storage, Transform};
use language::types::{DataType, TimeUnit};
use std::io;
use std::num::NonZeroU32;

// The types. `TIME` is followed by its unit, and an inline or limited type by its limit, a `u32`.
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

// The units of a `TIME`.
const DAYS: u8 = 0;
const HOURS: u8 = 1;
const MINUTES: u8 = 2;
const SECONDS: u8 = 3;
const MILLISECONDS: u8 = 4;
const MICROSECONDS: u8 = 5;
const NANOSECONDS: u8 = 6;

// The codecs: the transforms, then the packers.
const DELTA: u8 = 0;
const ZIGZAG: u8 = 1;
const XOR: u8 = 2;
const BYTE_SPLIT: u8 = 3;
const RLE: u8 = 4;
const BITPACK: u8 = 5;
const DICTIONARY: u8 = 6;

// The compressions. LZ4 and zstd are followed by their level, a `u8`.
const UNCOMPRESSED: u8 = 0;
const LZ4: u8 = 1;
const ZSTD: u8 = 2;

// The storages.
const TABULAR: u8 = 0;
const COLUMNAR: u8 = 1;

impl Writer {
    /// Its name, type, whether it's nullable, its codecs, and its own compression, if it has one.
    pub(crate) fn column(&mut self, column: &ColumnSchema) {
        self.string(&column.name);
        self.column_type(column.column_type);
        self.u8(u8::from(column.nullable));
        self.codecs(&column.codecs);
        self.u8(u8::from(column.compression.is_some()));
        if let Some(compression) = column.compression {
            self.compression(compression);
        }
    }

    fn column_type(&mut self, column_type: ColumnType) {
        match column_type {
            ColumnType::Normal(data_type) => self.data_type(data_type),
            ColumnType::Limited { data_type, limit, inline } => {
                self.u8(match (data_type, inline) {
                    (DataType::Text, true) => INLINE_TEXT,
                    (DataType::Text, false) => LIMITED_TEXT,
                    (DataType::Blob, true) => INLINE_BLOB,
                    (DataType::Blob, false) => LIMITED_BLOB,
                    _ => unreachable!("only a TEXT or a BLOB has a limit"),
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
            self.time_unit(unit);
        }
    }

    fn time_unit(&mut self, unit: TimeUnit) {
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

    /// How many codecs there are, then each one, the packer last.
    pub(crate) fn codecs(&mut self, codecs: &Codecs) {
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

    pub(crate) fn compression(&mut self, compression: Compression) {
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

    pub(crate) fn storage(&mut self, storage: Storage) {
        self.u8(match storage {
            Storage::Tabular => TABULAR,
            Storage::Columnar => COLUMNAR,
        });
    }
}

impl Reader<'_> {
    pub(crate) fn column(&mut self) -> io::Result<ColumnSchema> {
        let name = self.string()?;
        let column_type = self.column_type()?;
        let nullable = self.u8()? != 0;
        let codecs = self.codecs()?;
        let compression = if self.u8()? == 0 { None } else { Some(self.compression()?) };
        Ok(ColumnSchema { name, column_type, nullable, codecs, compression })
    }

    fn column_type(&mut self) -> io::Result<ColumnType> {
        let code = self.u8()?;
        let (data_type, inline) = match code {
            INLINE_TEXT => (DataType::Text, true),
            LIMITED_TEXT => (DataType::Text, false),
            INLINE_BLOB => (DataType::Blob, true),
            LIMITED_BLOB => (DataType::Blob, false),
            _ => return Ok(ColumnType::Normal(self.data_type(code)?)),
        };
        let limit =
            NonZeroU32::new(self.u32()?).ok_or_else(|| self.corrupt("a limit is 0 bytes"))?;
        Ok(ColumnType::Limited { data_type, limit, inline })
    }

    /// The type of `code`, which was already read.
    fn data_type(&mut self, code: u8) -> io::Result<DataType> {
        Ok(match code {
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
            code => return Err(self.corrupt(&format!("no type is {code}"))),
        })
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

    pub(crate) fn codecs(&mut self) -> io::Result<Codecs> {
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

    pub(crate) fn compression(&mut self) -> io::Result<Compression> {
        Ok(match self.u8()? {
            UNCOMPRESSED => Compression::None,
            LZ4 => Compression::Lz4(self.u8()?),
            ZSTD => Compression::Zstd(self.u8()?),
            code => return Err(self.corrupt(&format!("no compression is {code}"))),
        })
    }

    pub(crate) fn storage(&mut self) -> io::Result<Storage> {
        Ok(match self.u8()? {
            TABULAR => Storage::Tabular,
            COLUMNAR => Storage::Columnar,
            code => return Err(self.corrupt(&format!("no storage is {code}"))),
        })
    }
}

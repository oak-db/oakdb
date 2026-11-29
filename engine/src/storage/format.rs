//! How the catalog and a table's manifest are written: integers little-endian, a string after its
//! length in bytes, a list after its length, and a type and a value by the codes below. Part of the
//! format, so a code never changes meaning.

use crate::row::{self, DataType, TimeUnit, Value};
use crate::storage::{ColumnSchema, ColumnType};
use std::io;
use std::num::NonZeroU32;

/// Each number type, by its code: its place here.
const NUMBER_TYPES: [DataType; 10] = [
    DataType::I8,
    DataType::I16,
    DataType::I32,
    DataType::I64,
    DataType::U8,
    DataType::U16,
    DataType::U32,
    DataType::U64,
    DataType::F32,
    DataType::F64,
];

/// Each `TIME`'s unit, by its code: its place here.
const TIME_UNITS: [TimeUnit; 7] = [
    TimeUnit::Days,
    TimeUnit::Hours,
    TimeUnit::Minutes,
    TimeUnit::Seconds,
    TimeUnit::Milliseconds,
    TimeUnit::Microseconds,
    TimeUnit::Nanoseconds,
];

// The codes of the other types, after the number types'. A `TIME`'s is followed by its unit's. A
// column's `TEXT(n) INLINE` or `TEXT(n)` is followed by its `n`.
const BOOL: u8 = 10;
const TIME: u8 = 11;
const TEXT: u8 = 12;
const INLINE_TEXT: u8 = 13;
const LIMITED_TEXT: u8 = 14;

/// The code of `of`: its place in `codes`.
fn code<T: PartialEq + Copy>(codes: &[T], of: T) -> u8 {
    let place = codes.iter().position(|code| *code == of).expect("each one has a code");
    u8::try_from(place).expect("fewer than 256 codes")
}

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

    /// `column`'s name, type and whether it's `DELTA`.
    pub fn column(&mut self, column: &ColumnSchema) {
        self.string(&column.name);
        match column.column_type {
            ColumnType::LimitedText { limit, inline } => {
                self.u8(if inline { INLINE_TEXT } else { LIMITED_TEXT });
                self.u32(limit.get());
            }
            ColumnType::Normal(DataType::Bool) => self.u8(BOOL),
            ColumnType::Normal(DataType::Time(unit)) => {
                self.u8(TIME);
                self.u8(code(&TIME_UNITS, unit));
            }
            ColumnType::Normal(DataType::Text) => self.u8(TEXT),
            ColumnType::Normal(number_type) => self.u8(code(&NUMBER_TYPES, number_type)),
        }
        self.u8(u8::from(column.delta));
    }

    /// `value`, which `Reader::value` reads back knowing its type.
    pub fn value(&mut self, value: &Value) {
        row::append(value.as_ref(), &mut self.bytes);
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
    fn take(&mut self, len: usize) -> io::Result<&'a [u8]> {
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

    /// A column, as `Writer::column` wrote it.
    pub fn column(&mut self) -> io::Result<ColumnSchema> {
        let name = self.string()?;
        let column_type = match self.u8()? {
            code @ ..BOOL => ColumnType::Normal(NUMBER_TYPES[code as usize]),
            BOOL => ColumnType::Normal(DataType::Bool),
            TIME => {
                let code = self.u8()?;
                let unit = TIME_UNITS.get(code as usize);
                let unit = *unit.ok_or_else(|| self.corrupt(&format!("no unit is {code}")))?;
                ColumnType::Normal(DataType::Time(unit))
            }
            TEXT => ColumnType::Normal(DataType::Text),
            code @ (INLINE_TEXT | LIMITED_TEXT) => {
                let limit = NonZeroU32::new(self.u32()?)
                    .ok_or_else(|| self.corrupt("a TEXT's limit is 0 bytes"))?;
                ColumnType::LimitedText { limit, inline: code == INLINE_TEXT }
            }
            code => return Err(self.corrupt(&format!("no type is {code}"))),
        };
        Ok(ColumnSchema { name, column_type, delta: self.u8()? != 0 })
    }

    /// A value of `data_type`, as `Writer::value` wrote it.
    pub fn value(&mut self, data_type: DataType) -> io::Result<Value> {
        let value = row::read(data_type, &mut self.bytes);
        value
            .map(Value::from)
            .ok_or_else(|| self.corrupt(&format!("a {data_type} is cut short or invalid")))
    }

    /// Checks the whole file was read.
    pub fn finish(self) -> io::Result<()> {
        if self.bytes.is_empty() { Ok(()) } else { Err(self.corrupt("it goes on past its end")) }
    }
}

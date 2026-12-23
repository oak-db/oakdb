//! The types of the language's values.

use crate::value::Value;
use std::fmt;

/// The type of a column, expression or literal. Each has a matching `Value` variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Bool,
    Time(TimeUnit),
    /// In nanoseconds, as an `i64`.
    Duration,
    Uuid,
    Text,
    Blob,
}

impl DataType {
    #[must_use]
    pub fn is_number(self) -> bool {
        use DataType::{F32, F64, I8, I16, I32, I64, U8, U16, U32, U64};
        matches!(self, I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64 | F32 | F64)
    }

    #[must_use]
    pub fn is_time(self) -> bool {
        matches!(self, DataType::Time(_))
    }

    #[must_use]
    pub fn is_float(self) -> bool {
        matches!(self, DataType::F32 | DataType::F64)
    }

    /// Whether it has negative values: a signed integer, a float, or a `DURATION`.
    #[must_use]
    pub fn is_signed(self) -> bool {
        use DataType::{Duration, F32, F64, I8, I16, I32, I64};
        matches!(self, I8 | I16 | I32 | I64 | F32 | F64 | Duration)
    }

    /// Its size in bits, or `None` for a variable-sized type: `TEXT` or `BLOB`.
    #[must_use]
    pub fn bits(self) -> Option<u32> {
        match self {
            DataType::I8 | DataType::U8 | DataType::Bool => Some(8),
            DataType::I16 | DataType::U16 => Some(16),
            DataType::I32 | DataType::U32 | DataType::F32 => Some(32),
            DataType::I64
            | DataType::U64
            | DataType::F64
            | DataType::Time(_)
            | DataType::Duration => Some(64),
            DataType::Uuid => Some(128),
            DataType::Text | DataType::Blob => None,
        }
    }

    /// Its least value, or none for a string or bytes. For a float, that's the NaN with every bit set, the
    /// least in `total_cmp` order.
    #[must_use]
    pub fn min(self) -> Option<Value> {
        Some(match self {
            DataType::I8 => Value::I8(i8::MIN),
            DataType::I16 => Value::I16(i16::MIN),
            DataType::I32 => Value::I32(i32::MIN),
            DataType::I64 => Value::I64(i64::MIN),
            DataType::U8 => Value::U8(u8::MIN),
            DataType::U16 => Value::U16(u16::MIN),
            DataType::U32 => Value::U32(u32::MIN),
            DataType::U64 => Value::U64(u64::MIN),
            DataType::F32 => Value::F32(f32::from_bits(u32::MAX)),
            DataType::F64 => Value::F64(f64::from_bits(u64::MAX)),
            DataType::Bool => Value::Bool(false),
            DataType::Time(unit) => Value::Time { time: 0, unit },
            DataType::Duration => Value::Duration(i64::MIN),
            DataType::Uuid => Value::Uuid(u128::MIN),
            DataType::Text | DataType::Blob => return None,
        })
    }

    /// Its greatest value, or none for a string or bytes. For a float, that's the NaN with every bit set but
    /// the sign.
    #[must_use]
    pub fn max(self) -> Option<Value> {
        Some(match self {
            DataType::I8 => Value::I8(i8::MAX),
            DataType::I16 => Value::I16(i16::MAX),
            DataType::I32 => Value::I32(i32::MAX),
            DataType::I64 => Value::I64(i64::MAX),
            DataType::U8 => Value::U8(u8::MAX),
            DataType::U16 => Value::U16(u16::MAX),
            DataType::U32 => Value::U32(u32::MAX),
            DataType::U64 => Value::U64(u64::MAX),
            DataType::F32 => Value::F32(f32::from_bits(u32::MAX >> 1)),
            DataType::F64 => Value::F64(f64::from_bits(u64::MAX >> 1)),
            DataType::Bool => Value::Bool(true),
            DataType::Time(unit) => Value::Time { time: u64::MAX, unit },
            DataType::Duration => Value::Duration(i64::MAX),
            DataType::Uuid => Value::Uuid(u128::MAX),
            DataType::Text | DataType::Blob => return None,
        })
    }
}

impl fmt::Display for DataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataType::I8 => f.write_str("i8"),
            DataType::I16 => f.write_str("i16"),
            DataType::I32 => f.write_str("i32"),
            DataType::I64 => f.write_str("i64"),
            DataType::U8 => f.write_str("u8"),
            DataType::U16 => f.write_str("u16"),
            DataType::U32 => f.write_str("u32"),
            DataType::U64 => f.write_str("u64"),
            DataType::F32 => f.write_str("f32"),
            DataType::F64 => f.write_str("f64"),
            DataType::Bool => f.write_str("bool"),
            DataType::Time(unit) => write!(f, "time({unit})"),
            DataType::Duration => f.write_str("duration"),
            DataType::Uuid => f.write_str("uuid"),
            DataType::Text => f.write_str("text"),
            DataType::Blob => f.write_str("blob"),
        }
    }
}

/// A named set of types, which a type variable ranges over (e.g. `<T: number>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeSet {
    Signed,
    Unsigned,
    Integer,
    Float,
    Number,
    Time,
    String,
    Ordered,
    Any,
}

impl TypeSet {
    /// Its types. A declaration has one version per type, in this order. Typing keeps the first of
    /// versions that fit equally well (see `typing::pick`), and error messages list the versions in
    /// this order.
    #[must_use]
    pub fn types(self) -> &'static [DataType] {
        use DataType::{
            Blob, Bool, Duration, F32, F64, I8, I16, I32, I64, Text, Time, U8, U16, U32, U64, Uuid,
        };
        use TimeUnit::{Days, Hours, Microseconds, Milliseconds, Minutes, Nanoseconds, Seconds};
        match self {
            TypeSet::Signed => &[I8, I16, I32, I64],
            TypeSet::Unsigned => &[U8, U16, U32, U64],
            TypeSet::Integer => &[I8, I16, I32, I64, U8, U16, U32, U64],
            TypeSet::Float => &[F32, F64],
            TypeSet::Number => &[I8, I16, I32, I64, U8, U16, U32, U64, F32, F64],
            TypeSet::Time => &[
                Time(Days),
                Time(Hours),
                Time(Minutes),
                Time(Seconds),
                Time(Milliseconds),
                Time(Microseconds),
                Time(Nanoseconds),
            ],
            TypeSet::String => &[Text],
            TypeSet::Ordered | TypeSet::Any => &[
                I8,
                I16,
                I32,
                I64,
                U8,
                U16,
                U32,
                U64,
                F32,
                F64,
                Bool,
                Time(Days),
                Time(Hours),
                Time(Minutes),
                Time(Seconds),
                Time(Milliseconds),
                Time(Microseconds),
                Time(Nanoseconds),
                Duration,
                Uuid,
                Text,
                Blob,
            ],
        }
    }
}

/// The unit a `TIME` counts since 1970-01-01 00:00:00 UTC. Ordered coarsest first, so the finer of
/// two units is the greater.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TimeUnit {
    Days,
    Hours,
    Minutes,
    Seconds,
    Milliseconds,
    Microseconds,
    Nanoseconds,
}

impl TimeUnit {
    /// How many nanoseconds make one of this.
    #[must_use]
    pub fn nanoseconds(self) -> u64 {
        match self {
            TimeUnit::Days => 86_400_000_000_000,
            TimeUnit::Hours => 3_600_000_000_000,
            TimeUnit::Minutes => 60_000_000_000,
            TimeUnit::Seconds => 1_000_000_000,
            TimeUnit::Milliseconds => 1_000_000,
            TimeUnit::Microseconds => 1_000,
            TimeUnit::Nanoseconds => 1,
        }
    }

    /// How many of `finer` make one of this.
    #[must_use]
    pub fn in_units_of(self, finer: TimeUnit) -> u64 {
        self.nanoseconds() / finer.nanoseconds()
    }
}

impl fmt::Display for TimeUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            TimeUnit::Days => "d",
            TimeUnit::Hours => "h",
            TimeUnit::Minutes => "m",
            TimeUnit::Seconds => "s",
            TimeUnit::Milliseconds => "ms",
            TimeUnit::Microseconds => "us",
            TimeUnit::Nanoseconds => "ns",
        })
    }
}

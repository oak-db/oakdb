//! Values: one variant per `DataType`, with its type's parameters (a `TIME`'s unit).

use crate::types::{DataType, TimeUnit};
use std::cmp::Ordering;

/// A value of any `DataType`.
#[derive(Debug, Clone)]
pub enum Value {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
    Bool(bool),
    /// A count of `unit`s since 1970-01-01 00:00:00 UTC.
    Time {
        time: u64,
        unit: TimeUnit,
    },
    /// In nanoseconds.
    Duration(i64),
    Uuid(u128),
    Text(String),
    Blob(Vec<u8>),
}

/// A `Value` that borrows a variable-sized value (a `TEXT`'s string, a `BLOB`'s bytes) instead of
/// owning it.
#[derive(Debug, Clone, Copy)]
pub enum ValueRef<'a> {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Time { time: u64, unit: TimeUnit },
    Duration(i64),
    Uuid(u128),
    Text(&'a str),
    Blob(&'a [u8]),
}

impl Value {
    #[must_use]
    pub fn data_type(&self) -> DataType {
        self.as_ref().data_type()
    }

    #[must_use]
    pub fn as_ref(&self) -> ValueRef<'_> {
        match self {
            Value::I8(x) => ValueRef::I8(*x),
            Value::I16(x) => ValueRef::I16(*x),
            Value::I32(x) => ValueRef::I32(*x),
            Value::I64(x) => ValueRef::I64(*x),
            Value::U8(x) => ValueRef::U8(*x),
            Value::U16(x) => ValueRef::U16(*x),
            Value::U32(x) => ValueRef::U32(*x),
            Value::U64(x) => ValueRef::U64(*x),
            Value::F32(x) => ValueRef::F32(*x),
            Value::F64(x) => ValueRef::F64(*x),
            Value::Bool(x) => ValueRef::Bool(*x),
            Value::Time { time, unit } => ValueRef::Time { time: *time, unit: *unit },
            Value::Duration(x) => ValueRef::Duration(*x),
            Value::Uuid(x) => ValueRef::Uuid(*x),
            Value::Text(text) => ValueRef::Text(text),
            Value::Blob(bytes) => ValueRef::Blob(bytes),
        }
    }
}

impl ValueRef<'_> {
    #[must_use]
    pub fn data_type(self) -> DataType {
        match self {
            ValueRef::I8(_) => DataType::I8,
            ValueRef::I16(_) => DataType::I16,
            ValueRef::I32(_) => DataType::I32,
            ValueRef::I64(_) => DataType::I64,
            ValueRef::U8(_) => DataType::U8,
            ValueRef::U16(_) => DataType::U16,
            ValueRef::U32(_) => DataType::U32,
            ValueRef::U64(_) => DataType::U64,
            ValueRef::F32(_) => DataType::F32,
            ValueRef::F64(_) => DataType::F64,
            ValueRef::Bool(_) => DataType::Bool,
            ValueRef::Time { unit, .. } => DataType::Time(unit),
            ValueRef::Duration(_) => DataType::Duration,
            ValueRef::Uuid(_) => DataType::Uuid,
            ValueRef::Text(_) => DataType::Text,
            ValueRef::Blob(_) => DataType::Blob,
        }
    }
}

/// Compares as `ValueRef` does (see its `Ord`).
impl Ord for Value {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_ref().cmp(&other.as_ref())
    }
}

impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Value {}

/// Copies a borrowed value into an owned one. A variable-sized value, a `TEXT`'s string or a
/// `BLOB`'s bytes, is cloned.
impl From<ValueRef<'_>> for Value {
    fn from(value: ValueRef<'_>) -> Self {
        match value {
            ValueRef::I8(x) => Value::I8(x),
            ValueRef::I16(x) => Value::I16(x),
            ValueRef::I32(x) => Value::I32(x),
            ValueRef::I64(x) => Value::I64(x),
            ValueRef::U8(x) => Value::U8(x),
            ValueRef::U16(x) => Value::U16(x),
            ValueRef::U32(x) => Value::U32(x),
            ValueRef::U64(x) => Value::U64(x),
            ValueRef::F32(x) => Value::F32(x),
            ValueRef::F64(x) => Value::F64(x),
            ValueRef::Bool(x) => Value::Bool(x),
            ValueRef::Time { time, unit } => Value::Time { time, unit },
            ValueRef::Duration(x) => Value::Duration(x),
            ValueRef::Uuid(x) => Value::Uuid(x),
            ValueRef::Text(text) => Value::Text(text.to_string()),
            ValueRef::Blob(bytes) => Value::Blob(bytes.to_vec()),
        }
    }
}

/// Compares values of one type. Floats use `total_cmp`: negative NaNs, `-inf`, finite values
/// (`-0.0` before `0.0`), `inf`, positive NaNs.
///
/// # Panics
/// For values of different types, which are never compared.
impl Ord for ValueRef<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (ValueRef::I8(a), ValueRef::I8(b)) => a.cmp(b),
            (ValueRef::I16(a), ValueRef::I16(b)) => a.cmp(b),
            (ValueRef::I32(a), ValueRef::I32(b)) => a.cmp(b),
            (ValueRef::I64(a), ValueRef::I64(b))
            | (ValueRef::Duration(a), ValueRef::Duration(b)) => a.cmp(b),
            (ValueRef::U8(a), ValueRef::U8(b)) => a.cmp(b),
            (ValueRef::U16(a), ValueRef::U16(b)) => a.cmp(b),
            (ValueRef::U32(a), ValueRef::U32(b)) => a.cmp(b),
            (ValueRef::U64(a), ValueRef::U64(b)) => a.cmp(b),
            (ValueRef::F32(a), ValueRef::F32(b)) => a.total_cmp(b),
            (ValueRef::F64(a), ValueRef::F64(b)) => a.total_cmp(b),
            (ValueRef::Bool(a), ValueRef::Bool(b)) => a.cmp(b),
            (ValueRef::Time { time: a, unit: u }, ValueRef::Time { time: b, unit: v })
                if u == v =>
            {
                a.cmp(b)
            }
            (ValueRef::Uuid(a), ValueRef::Uuid(b)) => a.cmp(b),
            (ValueRef::Text(a), ValueRef::Text(b)) => a.cmp(b),
            (ValueRef::Blob(a), ValueRef::Blob(b)) => a.cmp(b),
            _ => panic!("compared a {} with a {}", self.data_type(), other.data_type()),
        }
    }
}

impl PartialOrd for ValueRef<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for ValueRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ValueRef<'_> {}

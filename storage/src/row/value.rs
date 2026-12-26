//! The bytes of a value.
//!
//! - A number: its bytes, little-endian.
//! - A `BOOL`: a byte, 0 or 1.
//! - A `TIME`: as a `u64`.
//! - A `DURATION`: as an `i64`.
//! - A `UUID`: as a `u128`.
//! - A `TEXT` or `BLOB`: its own bytes. Whoever writes them also keeps how many they are.

use language::types::DataType;
use language::value::ValueRef;
use std::io::Write;

/// How many bytes `value` has.
#[allow(clippy::missing_panics_doc)] // it can't
#[must_use]
#[inline]
pub fn size(value: ValueRef) -> usize {
    match value {
        ValueRef::Text(text) => text.len(),
        ValueRef::Blob(blob) => blob.len(),
        fixed => fixed.data_type().bits().expect("only a TEXT or a BLOB has no width") as usize / 8,
    }
}

/// Writes the bytes of `value` to `to`, a `Vec` or a slice.
///
/// # Panics
/// If a slice is shorter than `value`.
#[inline]
pub fn write(value: ValueRef, to: &mut impl Write) {
    let written = match value {
        ValueRef::I8(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::I16(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::I32(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::I64(x) | ValueRef::Duration(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::U8(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::U16(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::U32(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::U64(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::F32(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::F64(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::Bool(x) => to.write_all(&[u8::from(x)]),
        ValueRef::Time { time, .. } => to.write_all(&time.to_le_bytes()),
        ValueRef::Uuid(x) => to.write_all(&x.to_le_bytes()),
        ValueRef::Text(text) => to.write_all(text.as_bytes()),
        ValueRef::Blob(blob) => to.write_all(blob),
    };
    written.expect("room for the value");
}

/// The value of `data_type` that `bytes` are, as `write` wrote them. A `BOOL` is true unless it's 0.
///
/// # Panics
/// If `bytes` isn't as long as a value of `data_type`.
///
/// # Safety
/// A `TEXT`'s bytes must be UTF-8.
#[must_use]
#[inline]
pub unsafe fn from_bytes(data_type: DataType, bytes: &[u8]) -> ValueRef<'_> {
    macro_rules! read {
        ($primitive:ty) => {
            <$primitive>::from_le_bytes(bytes.try_into().expect("as long as its type"))
        };
    }
    match data_type {
        DataType::I8 => ValueRef::I8(read!(i8)),
        DataType::I16 => ValueRef::I16(read!(i16)),
        DataType::I32 => ValueRef::I32(read!(i32)),
        DataType::I64 => ValueRef::I64(read!(i64)),
        DataType::U8 => ValueRef::U8(read!(u8)),
        DataType::U16 => ValueRef::U16(read!(u16)),
        DataType::U32 => ValueRef::U32(read!(u32)),
        DataType::U64 => ValueRef::U64(read!(u64)),
        DataType::F32 => ValueRef::F32(read!(f32)),
        DataType::F64 => ValueRef::F64(read!(f64)),
        DataType::Bool => ValueRef::Bool(bytes[0] != 0),
        DataType::Time(unit) => ValueRef::Time { time: read!(u64), unit },
        DataType::Duration => ValueRef::Duration(read!(i64)),
        DataType::Uuid => ValueRef::Uuid(read!(u128)),
        // SAFETY: the caller promises the bytes are UTF-8.
        DataType::Text => ValueRef::Text(unsafe { std::str::from_utf8_unchecked(bytes) }),
        DataType::Blob => ValueRef::Blob(bytes),
    }
}

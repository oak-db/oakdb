//! A table's rows, and how a value is written as bytes, in one of two ways:
//!
//! ```text
//!                     in its field of a row          after other values
//!                     (`write_inline`)               (`append`)
//! a number            little-endian                  the same
//! a BOOL              a byte, 0 or 1                 the same
//! a TIME              its count, a `u64`             the same
//! a DURATION          its nanoseconds, an `i64`      the same
//! a UUID              a `u128`                       the same
//! a TEXT or a BLOB    [length: u32][bytes][`\0`s]    [length: u64][bytes]
//! ```

use language::types::DataType;
use language::value::{Value, ValueRef};

/// One table row's values, in the table's declared column order; `None` for a `NULL`.
#[derive(Debug, Clone, PartialEq)]
pub struct Row(pub Box<[Option<Value>]>);

/// How many bytes the length of an inline `TEXT` or `BLOB` takes, at the start of its field. The
/// value may have `\0`s of its own, so the padding can't tell where it ends.
pub const INLINE_LEN: usize = size_of::<u32>();

/// A `match` on `$value` with two arms. In the first, for a value of a fixed size, `$x` is its
/// number, of the Rust type it has. In the second, for a `TEXT` or `BLOB`, `$bytes` is its bytes.
macro_rules! match_value {
    ($value:expr, $x:ident => $fixed:expr, $bytes:ident => $text:expr) => {
        match $value {
            ValueRef::I8($x) => $fixed,
            ValueRef::I16($x) => $fixed,
            ValueRef::I32($x) => $fixed,
            ValueRef::I64($x) => $fixed,
            ValueRef::U8($x) => $fixed,
            ValueRef::U16($x) => $fixed,
            ValueRef::U32($x) => $fixed,
            ValueRef::U64($x) => $fixed,
            ValueRef::F32($x) => $fixed,
            ValueRef::F64($x) => $fixed,
            ValueRef::Bool($x) => {
                let $x = u8::from($x);
                $fixed
            }
            ValueRef::Time { time: $x, .. } => $fixed,
            ValueRef::Duration($x) => $fixed,
            ValueRef::Uuid($x) => $fixed,
            ValueRef::Text(text) => {
                let $bytes = text.as_bytes();
                $text
            }
            ValueRef::Blob($bytes) => $text,
        }
    };
}

/// Writes `value` into `field`, a whole field of a row.
///
/// # Panics
/// If `field` is shorter than `value`.
#[inline]
pub fn write_inline(value: ValueRef, field: &mut [u8]) {
    match_value!(value, x => {
        let bytes = x.to_le_bytes();
        field[..bytes.len()].copy_from_slice(&bytes);
    }, bytes => {
        let (len, rest) = field.split_at_mut(INLINE_LEN);
        len.copy_from_slice(&u32::try_from(bytes.len()).expect("a limit is a u32").to_le_bytes());
        let (written, padding) = rest.split_at_mut(bytes.len());
        written.copy_from_slice(bytes);
        padding.fill(0);
    });
}

/// The value of `data_type` that `write_inline` wrote into `field`. A `BOOL` is true unless it's 0.
///
/// # Panics
/// If `field` is shorter than a value of `data_type`, or than a `TEXT` or `BLOB` says it is.
///
/// # Safety
/// A `TEXT`'s bytes must be UTF-8.
#[must_use]
#[inline]
pub(crate) unsafe fn read_inline(data_type: DataType, field: &[u8]) -> ValueRef<'_> {
    macro_rules! read {
        ($primitive:ty) => {
            <$primitive>::from_le_bytes(
                field[..size_of::<$primitive>()]
                    .try_into()
                    .expect("a field is as long as its type"),
            )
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
        DataType::Bool => ValueRef::Bool(field[0] != 0),
        DataType::Time(unit) => ValueRef::Time { time: read!(u64), unit },
        DataType::Duration => ValueRef::Duration(read!(i64)),
        DataType::Uuid => ValueRef::Uuid(read!(u128)),
        DataType::Text => {
            // SAFETY: the caller promises the bytes are UTF-8.
            ValueRef::Text(unsafe { std::str::from_utf8_unchecked(inline_bytes(field)) })
        }
        DataType::Blob => ValueRef::Blob(inline_bytes(field)),
    }
}

/// The bytes of the inline `TEXT` or `BLOB` in `field`, without its length and padding.
///
/// # Panics
/// If the length is past the field's end.
#[must_use]
#[inline]
pub(crate) fn inline_bytes(field: &[u8]) -> &[u8] {
    let len = u32::from_le_bytes(field[..INLINE_LEN].try_into().expect("a u32"));
    &field[INLINE_LEN..INLINE_LEN + len as usize]
}

/// Appends `value` to `bytes`, for `read` to read back.
#[inline]
pub fn append(value: ValueRef, bytes: &mut Vec<u8>) {
    match_value!(value, x => bytes.extend_from_slice(&x.to_le_bytes()), text => {
        bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
        bytes.extend_from_slice(text);
    });
}

/// Reads the value of `data_type` that `append` wrote at the start of `bytes`, and moves `bytes`
/// past it. `None` if `bytes` ends early, a `BOOL` isn't 0 or 1, or a `TEXT` isn't UTF-8.
#[inline]
pub fn read<'a>(data_type: DataType, bytes: &mut &'a [u8]) -> Option<ValueRef<'a>> {
    let Some(bits) = data_type.bits() else {
        let len = bytes.split_off(..size_of::<u64>())?;
        let len = usize::try_from(u64::from_le_bytes(len.try_into().ok()?)).ok()?;
        let value = bytes.split_off(..len)?;
        return Some(match data_type {
            DataType::Blob => ValueRef::Blob(value),
            DataType::Text => ValueRef::Text(std::str::from_utf8(value).ok()?),
            fixed => unreachable!("a {fixed} has a width"),
        });
    };
    let field = bytes.split_off(..bits as usize / 8)?;
    if data_type == DataType::Bool && field[0] > 1 {
        return None;
    }
    // SAFETY: it isn't a `TEXT` or a `BLOB`.
    Some(unsafe { read_inline(data_type, field) })
}

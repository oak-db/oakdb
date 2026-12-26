//! A table's rows, and how values are written as bytes: in a field of a row, or one after another.

use language::types::DataType;
use language::value::{Value, ValueRef};

/// One table row's values, in the table's declared column order; `None` for a `NULL`.
#[derive(Debug, Clone, PartialEq)]
pub struct Row(pub Box<[Option<Value>]>);

impl Row {
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
}

/// An inline `TEXT`'s or `BLOB`'s field starts with its length, a little-endian `u32`, this many
/// bytes, before its bytes. Either can hold `\0`s, so they can't mark where it ends.
pub const INLINE_LEN: usize = size_of::<u32>();

/// Runs `$body` for a fixed-size `$value`, with `$x` bound to its primitive: the number, a `BOOL`
/// as a `u8`, a `TIME`'s count, a `DURATION`'s nanoseconds, or a `UUID`'s `u128`. For a `TEXT` or a
/// `BLOB`, runs `$string` with its bytes matched by `$bytes`.
macro_rules! with_primitive {
    ($value:expr, $x:ident => $body:expr, $bytes:pat => $string:expr) => {
        match $value {
            ValueRef::I8($x) => $body,
            ValueRef::I16($x) => $body,
            ValueRef::I32($x) => $body,
            ValueRef::I64($x) => $body,
            ValueRef::U8($x) => $body,
            ValueRef::U16($x) => $body,
            ValueRef::U32($x) => $body,
            ValueRef::U64($x) => $body,
            ValueRef::F32($x) => $body,
            ValueRef::F64($x) => $body,
            ValueRef::Bool($x) => {
                let $x = u8::from($x);
                $body
            }
            ValueRef::Time { time: $x, .. } => $body,
            ValueRef::Duration($x) => $body,
            ValueRef::Uuid($x) => $body,
            ValueRef::Text(text) => {
                let $bytes = text.as_bytes();
                $string
            }
            ValueRef::Blob($bytes) => $string,
        }
    };
}

/// Writes `value`'s bytes into `field`, which it fills: a number little-endian, a `BOOL` as 0 or 1,
/// a `TIME` as its count, and a `TEXT` or `BLOB` as its length (see `INLINE_LEN`), its bytes, then
/// `\0`s.
///
/// # Panics
/// If `field` is shorter than `value`.
#[inline]
pub fn write_inline(value: ValueRef, field: &mut [u8]) {
    with_primitive!(value, x => {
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

/// The value of `data_type` in `field`, as `write_inline` wrote it. Any byte but 0 is `true`, and a
/// `TEXT` or `BLOB` is as long as it says.
///
/// # Panics
/// If `field` is shorter than a value of `data_type`, or a `TEXT` or `BLOB` says it's longer.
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

/// An inline `TEXT`'s or `BLOB`'s bytes in `field`, as long as its length says (see `INLINE_LEN`).
///
/// # Panics
/// If the length is past the field's end.
#[must_use]
#[inline]
pub(crate) fn inline_bytes(field: &[u8]) -> &[u8] {
    let len = u32::from_le_bytes(field[..INLINE_LEN].try_into().expect("a u32"));
    &field[INLINE_LEN..INLINE_LEN + len as usize]
}

/// Appends `value` to `bytes`, so that values read back one after another: a number, `BOOL` or
/// `TIME` as `write_inline` writes it, and a `TEXT` or `BLOB` as its length in bytes, a `u64`, then
/// its bytes.
#[inline]
pub fn append(value: ValueRef, bytes: &mut Vec<u8>) {
    with_primitive!(value, x => bytes.extend_from_slice(&x.to_le_bytes()), value => {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value);
    });
}

/// Reads a value of `data_type` from the start of `bytes`, as `append` wrote it, and moves `bytes`
/// past it. `None` if `bytes` ends early, a `BOOL` isn't 0 or 1, or a `TEXT` isn't UTF-8.
#[inline]
pub fn read<'a>(data_type: DataType, bytes: &mut &'a [u8]) -> Option<ValueRef<'a>> {
    let mut take = |len: usize| {
        let (taken, rest) = bytes.split_at_checked(len)?;
        *bytes = rest;
        Some(taken)
    };
    let Some(bits) = data_type.bits() else {
        let len = u64::from_le_bytes(take(size_of::<u64>())?.try_into().ok()?);
        let value = take(usize::try_from(len).ok()?)?;
        return Some(match data_type {
            DataType::Blob => ValueRef::Blob(value),
            DataType::Text => ValueRef::Text(std::str::from_utf8(value).ok()?),
            fixed => unreachable!("a {fixed} has a width"),
        });
    };
    let field = take(bits as usize / 8)?;
    if data_type == DataType::Bool && field[0] > 1 {
        return None;
    }
    // SAFETY: it isn't a `TEXT` or a `BLOB`.
    Some(unsafe { read_inline(data_type, field) })
}

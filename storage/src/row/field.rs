//! A field of a row, which holds a column's value or points to it.
//!
//! - A `TEXT` or `BLOB`: a pointer to its bytes, then its length, in 4 bytes.
//! - An `INLINE` one: its length, in 4 bytes, then its bytes, then `\0`s up to its limit.
//! - Any other type: the value itself.
//!
//! In an sstable, there's an offset instead of the pointer (see `sstable::fields`).

use super::value;
use language::schema::ColumnType;
use language::types::DataType;
use language::value::ValueRef;

/// How many bytes the length of an inline `TEXT` or `BLOB` takes, at the start of its field. The
/// value may have `\0`s of its own, so the padding can't tell where it ends.
pub const INLINE_LEN: usize = size_of::<u32>();

// The parts of a referenced field, by where they start, and its size.
const REFERENCE_POINTER: usize = 0;
const REFERENCE_LEN: usize = size_of::<usize>();
const REFERENCE_SIZE: usize = REFERENCE_LEN + size_of::<u32>();

/// What a row has for one of its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    /// The value itself, in this many bytes.
    Inline(DataType, usize),
    /// Where the value's bytes are, and how many.
    Reference(DataType),
}

impl From<DataType> for Field {
    /// A field for any value of `data_type`: a reference if they don't all have the same size.
    #[inline]
    fn from(data_type: DataType) -> Self {
        match data_type.bits() {
            Some(bits) => Field::Inline(data_type, bits as usize / 8),
            None => Field::Reference(data_type),
        }
    }
}

impl From<ColumnType> for Field {
    /// As for its data type, except that an `INLINE` column's field has room for its longest value.
    fn from(column_type: ColumnType) -> Self {
        match column_type {
            ColumnType::Limited { data_type, limit, inline: true } => {
                Field::Inline(data_type, INLINE_LEN + limit.get() as usize)
            }
            _ => Field::from(column_type.data_type()),
        }
    }
}

impl Field {
    /// The type of its value.
    #[must_use]
    #[inline]
    pub fn data_type(self) -> DataType {
        match self {
            Field::Inline(data_type, _) | Field::Reference(data_type) => data_type,
        }
    }

    #[must_use]
    #[inline]
    pub fn is_reference(self) -> bool {
        matches!(self, Field::Reference(_))
    }

    /// Whether it's a `TEXT` or `BLOB` kept in the row, which starts with its length.
    #[must_use]
    #[inline]
    pub fn is_inline_bytes(self) -> bool {
        matches!(self, Field::Inline(data_type, _) if data_type.bits().is_none())
    }

    /// How many bytes it takes in a row.
    #[must_use]
    #[inline]
    pub fn size(self) -> usize {
        match self {
            Field::Inline(_, size) => size,
            Field::Reference(_) => REFERENCE_SIZE,
        }
    }

    /// What its offset must be a multiple of.
    pub(super) fn align(self) -> usize {
        match self {
            Field::Inline(_, size) if !self.is_inline_bytes() => size,
            Field::Inline(..) | Field::Reference(_) => 1,
        }
    }
}

/// Writes `value` at the start of `bytes`, as its `field`. A referenced one points at `value`.
///
/// # Panics
/// If `bytes` is shorter than `field`, or `field` than `value`.
#[inline]
pub fn write(value: ValueRef, field: Field, bytes: &mut [u8]) {
    match (field, value) {
        (Field::Inline(_, size), _) => write_inline(value, &mut bytes[..size]),
        (Field::Reference(_), ValueRef::Text(text)) => write_reference(text.as_bytes(), bytes),
        (Field::Reference(_), ValueRef::Blob(blob)) => write_reference(blob, bytes),
        (Field::Reference(_), _) => unreachable!("only a TEXT or a BLOB is referenced"),
    }
}

/// The value of `field` at the start of `bytes`, as `write` wrote it.
///
/// # Panics
/// If `bytes` is shorter than `field`.
///
/// # Safety
/// A referenced field must point at bytes that outlive `bytes`. A `TEXT`'s bytes must be UTF-8.
#[must_use]
#[inline]
pub unsafe fn read_ref(field: Field, bytes: &[u8]) -> ValueRef<'_> {
    let value = match field {
        Field::Inline(_, size) if field.is_inline_bytes() => inline_bytes(&bytes[..size]),
        Field::Inline(_, size) => &bytes[..size],
        // SAFETY: the caller promises the bytes outlive `bytes`.
        Field::Reference(_) => unsafe { read_reference(bytes) },
    };
    // SAFETY: the caller promises a `TEXT`'s bytes are UTF-8.
    unsafe { value::from_bytes(field.data_type(), value) }
}

/// Writes `value` into `bytes`, the whole of an inline field.
#[inline]
fn write_inline(value: ValueRef, mut bytes: &mut [u8]) {
    if value.data_type().bits().is_none() {
        let len = u32::try_from(value::size(value)).expect("a limit is a u32");
        value::write(ValueRef::U32(len), &mut bytes);
    }
    value::write(value, &mut bytes);
    // Each `write` moved `bytes` past what it wrote.
    bytes.fill(0);
}

/// The bytes of the `TEXT` or `BLOB` in `bytes`, the whole of an inline field.
///
/// # Panics
/// If its length is past the field's end.
#[inline]
pub(crate) fn inline_bytes(bytes: &[u8]) -> &[u8] {
    let len = u32::from_le_bytes(bytes[..INLINE_LEN].try_into().expect("a u32"));
    &bytes[INLINE_LEN..INLINE_LEN + len as usize]
}

/// Writes a referenced field that points at `value`.
#[inline]
fn write_reference(value: &[u8], bytes: &mut [u8]) {
    let pointer = value.as_ptr() as usize;
    let len = u32::try_from(value.len()).expect("a TEXT or BLOB has at most u32::MAX bytes");
    bytes[REFERENCE_POINTER..REFERENCE_LEN].copy_from_slice(&pointer.to_le_bytes());
    bytes[REFERENCE_LEN..REFERENCE_SIZE].copy_from_slice(&len.to_le_bytes());
}

/// The bytes that a referenced field points at. One of zeroes, as a `NULL` may have, has none.
///
/// # Safety
/// They must outlive `bytes`.
#[inline]
unsafe fn read_reference(bytes: &[u8]) -> &[u8] {
    let pointer = bytes[REFERENCE_POINTER..REFERENCE_LEN].try_into().expect("a usize");
    let pointer = usize::from_le_bytes(pointer) as *const u8;
    let len = bytes[REFERENCE_LEN..REFERENCE_SIZE].try_into().expect("a u32");
    let len = u32::from_le_bytes(len) as usize;
    if pointer.is_null() {
        return &[];
    }
    // SAFETY: the caller promises they're alive.
    unsafe { std::slice::from_raw_parts(pointer, len) }
}

/// Copies the bytes that `fields`, an array of references, point at, and points the fields at the
/// copy. It lets a column outlive what it was read from, as long as it keeps the copy.
///
/// # Safety
/// The bytes must still be alive.
#[must_use]
pub unsafe fn copy_referenced(fields: &mut [u8]) -> Box<[u8]> {
    let mut copy = Vec::new();
    let mut lens = Vec::with_capacity(fields.len() / REFERENCE_SIZE);
    for field in fields.chunks(REFERENCE_SIZE) {
        // SAFETY: the caller promises the bytes are alive.
        let value = unsafe { read_reference(field) };
        copy.extend_from_slice(value);
        lens.push(value.len());
    }

    // The copy doesn't move from here on, so the fields can point at it.
    let copy = copy.into_boxed_slice();
    let mut start = 0;
    for (field, len) in fields.chunks_mut(REFERENCE_SIZE).zip(lens) {
        write_reference(&copy[start..start + len], field);
        start += len;
    }
    copy
}

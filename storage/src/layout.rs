//! How a row is laid out, in memory and in an sstable: as a C struct with a field per column, then
//! a `BOOL` per nullable column, its flag, which is true if the column is `NULL`. The column's own
//! field then holds any value of its type.
//!
//! | Type                             | Field                                              |
//! |----------------------------------|----------------------------------------------------|
//! | a number, `BOOL`, `TIME`,        | the value, as `row::write_inline` writes it        |
//! | `DURATION`, `UUID`               |                                                    |
//! | `TEXT(n) INLINE`                 | the same: a `u32` with its length, then `n` bytes  |
//! | `BLOB(n) INLINE`                 |                                                    |
//! | any other `TEXT` or `BLOB`       | a pointer to its bytes, then a `u64` with how many |
//! |                                  | they are; on disk, another `u64` replaces the      |
//! |                                  | pointer (see `sstable::fields`)                    |
//!
//! `Layout` places the fields as C does, each at the next multiple of its alignment.

use crate::row;
use language::schema::{ColumnType, TableSchema};
use language::types::DataType;
use language::value::{Value, ValueRef};

/// A row's field: a value of `data_type`, kept in the row or pointed to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Field {
    pub data_type: DataType,
    pub place: Place,
}

/// Where a field's value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// In the row, in this many bytes.
    Inline(usize),
    /// Elsewhere: the row holds a pointer to its bytes, and how many they are.
    Referenced,
}

impl Field {
    /// A field of `data_type` in its default place: a `TEXT` or `BLOB` is referenced, and any other
    /// type is inline.
    #[must_use]
    #[inline]
    pub fn of(data_type: DataType) -> Self {
        let place = match data_type.bits() {
            Some(bits) => Place::Inline(bits as usize / 8),
            None => Place::Referenced,
        };
        Field { data_type, place }
    }

    /// Whether it's an inline `TEXT` or `BLOB`.
    #[must_use]
    #[inline]
    pub fn is_inline_bytes(self) -> bool {
        matches!((self.data_type, self.place), (DataType::Text | DataType::Blob, Place::Inline(_)))
    }
}

/// The fields of a row of `schema`'s table: its columns', then the flags of the nullable ones.
#[must_use]
pub fn fields(schema: &TableSchema) -> Vec<Field> {
    let mut fields = Vec::new();
    for column in schema.columns() {
        fields.push(match column.column_type {
            ColumnType::Limited { bytes, limit, inline: true } => Field {
                data_type: bytes.data_type(),
                place: Place::Inline(row::INLINE_LEN + limit.get() as usize),
            },
            column_type => Field::of(column_type.data_type()),
        });
    }
    for column in schema.columns() {
        if column.nullable {
            fields.push(Field::of(DataType::Bool));
        }
    }
    fields
}

/// Which field of a row is each value's flag, if the value is `nullable`. The flags come after all
/// the values.
#[must_use]
pub fn flags_after(nullable: impl ExactSizeIterator<Item = bool>) -> Vec<Option<usize>> {
    let mut next_flag = nullable.len();
    let mut flags = Vec::with_capacity(nullable.len());
    for nullable in nullable {
        if nullable {
            flags.push(Some(next_flag));
            next_flag += 1;
        } else {
            flags.push(None);
        }
    }
    flags
}

/// The fields of a row, and which of them are flags.
#[derive(Debug, Clone)]
pub struct RowFields {
    /// The columns', then the flags.
    pub all: Vec<Field>,
    /// Which of `all` is each column's flag; `None` for one that can't be `NULL`.
    pub null_flags: Vec<Option<usize>>,
}

impl RowFields {
    /// Those of a row of `schema`'s table.
    #[must_use]
    pub fn of(schema: &TableSchema) -> Self {
        let null_flags = flags_after(schema.columns().iter().map(|column| column.nullable));
        RowFields { all: fields(schema), null_flags }
    }

    /// The columns' own, in order.
    #[must_use]
    pub fn columns(&self) -> &[Field] {
        &self.all[..self.null_flags.len()]
    }

    #[must_use]
    pub fn data_type(&self, column: usize) -> DataType {
        self.columns()[column].data_type
    }

    #[must_use]
    pub fn is_nullable(&self, column: usize) -> bool {
        self.null_flags[column].is_some()
    }
}

/// Where each field of a row starts, and the row's size, in bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Layout {
    pub offsets: Vec<usize>,
    pub size: usize,
}

impl Layout {
    /// That of a row of `fields`, in order.
    #[must_use]
    pub fn of(fields: &[Field]) -> Self {
        let mut offsets = Vec::with_capacity(fields.len());
        let mut end: usize = 0;
        let mut largest_align = 1;
        for &field in fields {
            let align = field_align(field);
            let offset = end.next_multiple_of(align);
            offsets.push(offset);
            end = offset + field_size(field);
            largest_align = largest_align.max(align);
        }
        // So that the next row's fields are aligned too.
        Layout { offsets, size: end.next_multiple_of(largest_align) }
    }
}

/// How many bytes `field` takes.
#[must_use]
#[inline]
pub fn field_size(field: Field) -> usize {
    match field.place {
        Place::Inline(n) => n,
        Place::Referenced => REFERENCE_SIZE,
    }
}

/// What `field`'s offset must be a multiple of: its size, unless it's made of smaller parts.
fn field_align(field: Field) -> usize {
    match field.place {
        Place::Inline(_) if field.is_inline_bytes() => align_of::<u8>(),
        Place::Inline(n) => n,
        Place::Referenced => align_of::<usize>(),
    }
}

// The parts of a referenced field, by where they start, and its size.
const REFERENCE_POINTER: usize = 0;
const REFERENCE_LEN: usize = size_of::<usize>();
const REFERENCE_SIZE: usize = REFERENCE_LEN + size_of::<u64>();

/// Writes `value` at the start of `bytes`, as its `field`. A referenced one points at `value`.
#[inline]
pub(crate) fn write(value: &Value, field: Field, bytes: &mut [u8]) {
    match (field.place, value) {
        (Place::Inline(n), _) => row::write_inline(value.as_ref(), &mut bytes[..n]),
        (Place::Referenced, Value::Text(text)) => write_reference(text.as_bytes(), bytes),
        (Place::Referenced, Value::Blob(blob)) => write_reference(blob, bytes),
        (Place::Referenced, _) => unreachable!("only a TEXT or a BLOB is referenced"),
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
    match field.place {
        // SAFETY: the caller promises a `TEXT`'s bytes are UTF-8.
        Place::Inline(n) => unsafe { row::read_inline(field.data_type, &bytes[..n]) },
        Place::Referenced => {
            // SAFETY: the caller promises the bytes outlive `bytes`.
            let value = unsafe { read_reference(bytes) };
            match field.data_type {
                DataType::Blob => ValueRef::Blob(value),
                // SAFETY: the caller promises a `TEXT`'s bytes are UTF-8.
                DataType::Text => ValueRef::Text(unsafe { std::str::from_utf8_unchecked(value) }),
                fixed => unreachable!("a {fixed} is never referenced"),
            }
        }
    }
}

/// Writes a referenced field that points at `value`.
#[inline]
fn write_reference(value: &[u8], bytes: &mut [u8]) {
    let pointer = (value.as_ptr() as usize).to_le_bytes();
    bytes[REFERENCE_POINTER..REFERENCE_LEN].copy_from_slice(&pointer);
    bytes[REFERENCE_LEN..REFERENCE_SIZE].copy_from_slice(&value.len().to_le_bytes());
}

/// The bytes that a referenced field points at.
///
/// # Safety
/// They must outlive `bytes`.
#[inline]
unsafe fn read_reference(bytes: &[u8]) -> &[u8] {
    let pointer = word(bytes, REFERENCE_POINTER) as *const u8;
    let len = word(bytes, REFERENCE_LEN);
    // SAFETY: the caller promises they're alive.
    unsafe { std::slice::from_raw_parts(pointer, len) }
}

/// The `usize` at `at` in `bytes`.
#[inline]
fn word(bytes: &[u8], at: usize) -> usize {
    usize::from_le_bytes(bytes[at..at + size_of::<usize>()].try_into().expect("a word"))
}

/// A `field` without a value: zeroes, or an empty `TEXT` or `BLOB`.
#[must_use]
#[inline]
pub fn no_value(field: Field) -> Vec<u8> {
    let mut bytes = vec![0; field_size(field)];
    if field.place == Place::Referenced {
        write_reference(&[], &mut bytes);
    }
    bytes
}

/// Copies the bytes that `fields`, an array of referenced fields, point at, and points the fields
/// at the copy, which it returns.
///
/// # Safety
/// The bytes must still be alive. A null pointer is fine: it counts as no bytes.
#[must_use]
pub unsafe fn copy_strings(fields: &mut [u8]) -> Box<[u8]> {
    let mut copy = Vec::new();
    for field in fields.chunks(REFERENCE_SIZE) {
        if word(field, REFERENCE_POINTER) != 0 {
            // SAFETY: the caller promises the bytes are alive.
            copy.extend_from_slice(unsafe { read_reference(field) });
        }
    }
    // The copy doesn't move from here on, so the fields can point at it.
    let copy = copy.into_boxed_slice();
    let mut start = 0;
    for field in fields.chunks_mut(REFERENCE_SIZE) {
        let is_null = word(field, REFERENCE_POINTER) == 0;
        let len = if is_null { 0 } else { word(field, REFERENCE_LEN) };
        write_reference(&copy[start..start + len], field);
        start += len;
    }
    copy
}

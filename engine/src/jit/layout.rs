//! How rows sit in the batches the compiled loop reads and writes: as arrays of LLVM structs, one
//! field per column, then a `BOOL` per nullable column, its flag, true if the column is `NULL`. Then
//! the column's own field holds any value of its type.
//!
//! | Type                   | Field                                   |
//! |------------------------|-----------------------------------------|
//! | `I8`…`I64`, `U8`…`U64` | an integer of its width                 |
//! | `F32`, `F64`           | `float`, `double`                       |
//! | `TIME`, `DURATION`     | `i64`                                   |
//! | `BOOL`                 | `i8`, 0 or 1                            |
//! | `UUID`                 | `i128`                                  |
//! | `TEXT`                 | `{ ptr, i64 }`: its UTF-8, and length   |
//! | `TEXT(n) INLINE`       | `[4 + n x i8]`: its length, a `u32`,    |
//! |                        | its UTF-8, then `\0`s (see `INLINE_LEN`)|
//! | `BLOB`                 | `{ ptr, i64 }`: its bytes, and length   |
//! | `BLOB(n) INLINE`       | as `TEXT(n) INLINE`, with its bytes     |
//!
//! LLVM places the fields using the machine's data layout, and `Layout` records the offsets.
//! sstables store rows in this same layout, so a scan reads them in place (see `storage::block`). A
//! `TEXT` or `BLOB` field points into its source bytes, so it's only valid while they are.

use super::ir::{Ir, Module};
use super::machine::TargetMachine;
use crate::row::{self, DataType, Value, ValueRef};
use crate::storage::{ColumnSchema, ColumnType, TableSchema};
use llvm_sys::core::{LLVMArrayType2, LLVMCountStructElementTypes};
use llvm_sys::prelude::{LLVMModuleRef, LLVMTypeRef};
use llvm_sys::target::{LLVMABISizeOfType, LLVMGetModuleDataLayout, LLVMOffsetOfElement};

/// The offsets inside a referenced field, `{ ptr, i64 }`.
const REFERENCE_POINTER: usize = 0;
const REFERENCE_LEN: usize = size_of::<usize>();
/// The size of a referenced field.
const REFERENCE_SIZE: usize = REFERENCE_LEN + size_of::<u64>();

/// A row's field: a value of `data_type`, kept in the row or pointed to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Field {
    pub data_type: DataType,
    pub place: Place,
}

/// Where a field's value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// In the row, this many bytes. A `TEXT` or `BLOB` starts with its length (see
    /// `row::INLINE_LEN`) and is padded with `\0`s.
    Inline(usize),
    /// Elsewhere: the row holds `{ ptr, len }`, where the value's bytes start and how many they
    /// are.
    Referenced,
}

impl Field {
    /// A field of `data_type` in its default place: a `TEXT` or `BLOB` is referenced, any other
    /// type inline.
    #[must_use]
    pub fn of(data_type: DataType) -> Self {
        let place = match data_type.bits() {
            Some(bits) => Place::Inline(bits as usize / 8),
            None => Place::Referenced,
        };
        Field { data_type, place }
    }

    /// Whether it's an inline `TEXT` or `BLOB`, which is read in place rather than loaded.
    #[must_use]
    pub fn is_inline_bytes(self) -> bool {
        matches!((self.data_type, self.place), (DataType::Text | DataType::Blob, Place::Inline(_)))
    }
}

/// The fields of a row of `schema`'s table: its columns', then the flags of the nullable ones.
#[must_use]
pub fn fields(schema: &TableSchema) -> Vec<Field> {
    let field = |column: &ColumnSchema| match column.column_type {
        ColumnType::Limited { bytes, limit, inline: true } => Field {
            data_type: bytes.data_type(),
            place: Place::Inline(row::INLINE_LEN + limit.get() as usize),
        },
        column_type => Field::of(column_type.data_type()),
    };
    let flags = schema.columns().iter().filter(|column| column.nullable);
    let flags = flags.map(|_| Field::of(DataType::Bool));
    schema.columns().iter().map(field).chain(flags).collect()
}

/// Which of `fields(schema)` is each column's flag; `None` for one that isn't nullable.
#[must_use]
pub fn null_flags(schema: &TableSchema) -> Vec<Option<usize>> {
    flags_after(schema.columns().iter().map(|column| column.nullable))
}

/// Which field is the flag of each value of a row, where `nullable` says whether each has one, and
/// they come after the values' own.
pub(super) fn flags_after(nullable: impl ExactSizeIterator<Item = bool>) -> Vec<Option<usize>> {
    let mut flags = nullable.len()..;
    nullable.map(|nullable| if nullable { flags.next() } else { None }).collect()
}

/// The fields of a row: its columns', then the flags of those that can be `NULL`.
#[derive(Debug, Clone, Default)]
pub struct RowFields {
    pub all: Vec<Field>,
    /// Which of `all` is each column's flag; `None` for one that can't be `NULL`.
    pub null_flags: Vec<Option<usize>>,
}

impl RowFields {
    /// Those of a row of `schema`'s table.
    #[must_use]
    pub fn of(schema: &TableSchema) -> Self {
        RowFields { all: fields(schema), null_flags: null_flags(schema) }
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

/// Where each field of a row's struct starts, and the struct's size, in bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Layout {
    pub offsets: Vec<usize>,
    pub size: usize,
}

impl Layout {
    /// Where `module`'s data layout puts the fields of `struct_type`.
    pub(super) unsafe fn of(module: LLVMModuleRef, struct_type: LLVMTypeRef) -> Self {
        unsafe {
            let data = LLVMGetModuleDataLayout(module);
            let bytes = |n: u64| usize::try_from(n).expect("a struct fits in memory");
            let fields = LLVMCountStructElementTypes(struct_type);
            Layout {
                offsets: (0..fields)
                    .map(|f| bytes(LLVMOffsetOfElement(data, struct_type, f)))
                    .collect(),
                size: bytes(LLVMABISizeOfType(data, struct_type)),
            }
        }
    }
}

/// The LLVM type of `field`.
pub(super) unsafe fn field_type(ir: &Ir, field: Field) -> LLVMTypeRef {
    match (field.place, field.data_type) {
        (Place::Inline(n), DataType::Text | DataType::Blob) => unsafe {
            LLVMArrayType2(ir.i8, n as u64)
        },
        (_, data_type) => ir.type_of(data_type),
    }
}

/// How many bytes `field` takes: the size of its `field_type`.
#[must_use]
pub fn field_size(field: Field) -> usize {
    match field.place {
        Place::Inline(n) => n,
        Place::Referenced => REFERENCE_SIZE,
    }
}

/// The struct of a row of `fields`, in order.
pub(super) unsafe fn struct_type(ir: &Ir, fields: impl IntoIterator<Item = Field>) -> LLVMTypeRef {
    unsafe {
        let fields: Vec<LLVMTypeRef> = fields.into_iter().map(|f| field_type(ir, f)).collect();
        ir.struct_type(&fields)
    }
}

/// Writes `value` into `bytes`, the start of its `field` in a row.
pub fn write(value: &Value, field: Field, bytes: &mut [u8]) {
    match (field.place, value) {
        (Place::Inline(n), _) => row::write_inline(value.as_ref(), &mut bytes[..n]),
        (Place::Referenced, Value::Text(text)) => write_reference(text.as_bytes(), bytes),
        (Place::Referenced, Value::Blob(blob)) => write_reference(blob, bytes),
        (Place::Referenced, _) => unreachable!("only a TEXT or a BLOB is referenced"),
    }
}

/// Writes a referenced field into `bytes`, pointing at `value`.
fn write_reference(value: &[u8], bytes: &mut [u8]) {
    let pointer = (value.as_ptr() as usize).to_le_bytes();
    bytes[REFERENCE_POINTER..REFERENCE_LEN].copy_from_slice(&pointer);
    bytes[REFERENCE_LEN..REFERENCE_SIZE].copy_from_slice(&value.len().to_le_bytes());
}

/// What `field` holds where it has no value: zeroes, or an empty string.
#[must_use]
pub fn no_value(field: Field) -> Vec<u8> {
    let mut bytes = vec![0; field_size(field)];
    if field.place == Place::Referenced {
        write_reference(&[], &mut bytes);
    }
    bytes
}

/// Copies the text that `fields`, an array of referenced fields, point to, and points them at the
/// copy, which it returns.
///
/// # Safety
/// They must point at bytes that are still alive.
#[must_use]
pub unsafe fn copy_strings(fields: &mut [u8]) -> Box<[u8]> {
    /// The bytes that `field` points to.
    unsafe fn text(field: &[u8]) -> &[u8] {
        // A `NULL`'s may point nowhere.
        if field[REFERENCE_POINTER..REFERENCE_LEN] == [0; REFERENCE_LEN] {
            return &[];
        }
        // SAFETY: the caller vouches for them.
        match unsafe { read_ref(Field::of(DataType::Blob), field) } {
            ValueRef::Blob(bytes) => bytes,
            _ => unreachable!("read as a BLOB"),
        }
    }
    let mut copy = Vec::new();
    for field in fields.chunks(REFERENCE_SIZE) {
        // SAFETY: the caller vouches for the bytes.
        copy.extend_from_slice(unsafe { text(field) });
    }
    let copy = copy.into_boxed_slice();
    let mut rest = &*copy;
    for field in fields.chunks_mut(REFERENCE_SIZE) {
        // SAFETY: as above.
        let (copied, after) = rest.split_at(unsafe { text(field) }.len());
        write_reference(copied, field);
        rest = after;
    }
    copy
}

/// The value of `field` at the start of `bytes`, as `write` put it there, borrowing a string's
/// text rather than copying it.
///
/// # Panics
/// If `bytes` is shorter than `field`.
///
/// # Safety
/// A referenced field must point at bytes that outlive `bytes`. A `TEXT`'s bytes must be UTF-8.
#[must_use]
pub unsafe fn read_ref(field: Field, bytes: &[u8]) -> ValueRef<'_> {
    let word = |at: usize| -> [u8; size_of::<usize>()] {
        bytes[at..at + size_of::<usize>()].try_into().expect("a word")
    };
    match field.place {
        // SAFETY: the caller promises a `TEXT`'s bytes are UTF-8.
        Place::Inline(n) => unsafe { row::read_inline(field.data_type, &bytes[..n]) },
        // Its bytes are all its value, `\0`s included.
        Place::Referenced => {
            let pointer = usize::from_le_bytes(word(REFERENCE_POINTER)) as *const u8;
            let len = usize::from_le_bytes(word(REFERENCE_LEN));
            // SAFETY: the caller promises the bytes outlive `bytes`.
            let value = unsafe { std::slice::from_raw_parts(pointer, len) };
            match field.data_type {
                DataType::Blob => ValueRef::Blob(value),
                // SAFETY: the caller promises a `TEXT`'s bytes are UTF-8.
                DataType::Text => ValueRef::Text(unsafe { std::str::from_utf8_unchecked(value) }),
                fixed => unreachable!("a {fixed} is never referenced"),
            }
        }
    }
}

/// How a row of `fields` is laid out for the compiled loop, and so in an sstable.
///
/// # Errors
/// If LLVM fails.
pub fn row_layout(fields: &[Field]) -> Result<Layout, String> {
    let machine = TargetMachine::host()?;
    // SAFETY: the module is new, and dropped after the layout is read from it.
    unsafe {
        let module = Module::new(c"layout");
        machine.configure(module.module);
        let ir = Ir::new(module.context, module.module);
        Ok(Layout::of(module.module, struct_type(&ir, fields.iter().copied())))
    }
}

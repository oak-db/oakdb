//! How rows sit in the batches the compiled loop reads and writes: as arrays of LLVM structs, one
//! field per column.
//!
//! | Type                   | Field                                   |
//! |------------------------|-----------------------------------------|
//! | `I8`…`I64`, `U8`…`U64` | an integer of its width                 |
//! | `F32`, `F64`           | `float`, `double`                       |
//! | `TIME`                 | `i64`                                   |
//! | `BOOL`                 | `i8`, 0 or 1                            |
//! | `TEXT`                 | `{ ptr, i64 }`: its UTF-8, and length   |
//! | `TEXT(n) INLINE`       | `[n x i8]`: its UTF-8, then `\0`s       |
//!
//! LLVM places the fields using the machine's data layout, and `Layout` records the offsets.
//! sstables store rows in this same layout, so a scan reads them in place (see `storage::block`). A
//! `TEXT` field points into its source string, so it's only valid while that is.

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
    /// In the row, this many bytes. A `TEXT`'s UTF-8 is padded with `\0`s.
    Inline(usize),
    /// Elsewhere: the row holds `{ ptr, len }`, where the value's bytes start and how many they
    /// are.
    Referenced,
}

impl Field {
    /// A field of `data_type` in its default place: a `TEXT` is referenced, any other type inline.
    #[must_use]
    pub fn of(data_type: DataType) -> Self {
        let place = match data_type.bits() {
            Some(bits) => Place::Inline(bits as usize / 8),
            None => Place::Referenced,
        };
        Field { data_type, place }
    }

    /// How many bytes an inline `TEXT` takes; `None` for every other field.
    #[must_use]
    pub fn inline_text(self) -> Option<usize> {
        match (self.data_type, self.place) {
            (DataType::Text, Place::Inline(n)) => Some(n),
            _ => None,
        }
    }
}

/// The fields of a row of `schema`'s table.
#[must_use]
pub fn fields(schema: &TableSchema) -> Vec<Field> {
    let field = |column: &ColumnSchema| match column.column_type {
        ColumnType::LimitedText { limit, inline: true } => {
            Field { data_type: DataType::Text, place: Place::Inline(limit.get() as usize) }
        }
        column_type => Field::of(column_type.data_type()),
    };
    schema.columns().iter().map(field).collect()
}

/// Where each field of a row's struct starts, and the struct's size, in bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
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
        (Place::Inline(n), DataType::Text) => unsafe { LLVMArrayType2(ir.i8, n as u64) },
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
        (Place::Referenced, Value::Text(text)) => {
            let pointer = (text.as_ptr() as usize).to_le_bytes();
            bytes[REFERENCE_POINTER..REFERENCE_LEN].copy_from_slice(&pointer);
            bytes[REFERENCE_LEN..REFERENCE_SIZE].copy_from_slice(&text.len().to_le_bytes());
        }
        (Place::Referenced, _) => unreachable!("only a TEXT is referenced"),
    }
}

/// The value of `field` at the start of `bytes`, as `write` put it there, borrowing a string's
/// text rather than copying it.
///
/// # Panics
/// If `bytes` is shorter than `field`.
///
/// # Safety
/// A referenced field must point at bytes that outlive `bytes`. A `TEXT`'s bytes must be UTF-8, up
/// to its first `\0` if it's inline.
#[must_use]
pub unsafe fn read_ref(field: Field, bytes: &[u8]) -> ValueRef<'_> {
    let word = |at: usize| -> [u8; size_of::<usize>()] {
        bytes[at..at + size_of::<usize>()].try_into().expect("a word")
    };
    match field.place {
        // SAFETY: the caller promises a `TEXT`'s bytes are UTF-8.
        Place::Inline(n) => unsafe { row::read_inline(field.data_type, &bytes[..n]) },
        // Only a `TEXT` is referenced. Its bytes are all its text, `\0`s included.
        Place::Referenced => {
            let pointer = usize::from_le_bytes(word(REFERENCE_POINTER)) as *const u8;
            let len = usize::from_le_bytes(word(REFERENCE_LEN));
            // SAFETY: the caller promises the bytes outlive `bytes`, and are UTF-8.
            ValueRef::Text(unsafe {
                std::str::from_utf8_unchecked(std::slice::from_raw_parts(pointer, len))
            })
        }
    }
}

/// An inline `TEXT`'s text: its bytes up to the first `\0`.
#[must_use]
pub fn inline_text(field: &[u8]) -> &[u8] {
    let len = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    &field[..len]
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

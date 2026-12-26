//! The LLVM types of the fields and rows that `layout` describes, and where LLVM places a struct's
//! fields.

use super::ir::Ir;
use language::types::DataType;
use llvm_sys::core::{LLVMArrayType2, LLVMCountStructElementTypes};
use llvm_sys::prelude::{LLVMModuleRef, LLVMTypeRef};
use llvm_sys::target::{LLVMABISizeOfType, LLVMGetModuleDataLayout, LLVMOffsetOfElement};
use storage::layout::{Field, Layout, Place};

/// The struct of a row of `fields`, in order.
pub(super) unsafe fn struct_type(ir: &Ir, fields: impl IntoIterator<Item = Field>) -> LLVMTypeRef {
    unsafe {
        let fields: Vec<LLVMTypeRef> = fields.into_iter().map(|f| field_type(ir, f)).collect();
        ir.struct_type(&fields)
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

/// Where `module`'s data layout puts the fields of `struct_type`.
pub(super) unsafe fn layout_of(module: LLVMModuleRef, struct_type: LLVMTypeRef) -> Layout {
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

//! `bitwise_and`, `bitwise_or`, `bitwise_xor`, `shift_left` and `shift_right` of integers.
//!
//! A shift is by 0 to the type's bits minus 1; any other amount fails. Bits shifted out are
//! dropped, and `shift_right` keeps a signed integer's sign.

use super::number::{Integer, numbers};
use super::{Function, emit_binary, values_of};
use crate::error::EvaluationError;
use crate::jit::expr::{Argument, RowContext};
use crate::jit::ir::Ir;
use language::functions::Signature;
use language::types::DataType;
use language::value::Value;
use llvm_sys::LLVMIntPredicate;
use llvm_sys::prelude::LLVMValueRef;
use num_traits::{CheckedShl, CheckedShr};
use std::marker::PhantomData;

/// One function per row: `$operator` of two integers of `I`, compiled as `$emit`.
macro_rules! bitwise {
    ($($function:ident: $operator:tt, $emit:path;)*) => {$(
        pub(super) struct $function<I>(pub(super) PhantomData<I>);

        impl<I: Integer> Function for $function<I> {
            fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
                let [x, y] = numbers::<I>(arguments);
                Ok((x $operator y).value())
            }

            unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
                unsafe { emit_binary(row.ir, arguments, $emit) }
            }
        }
    )*};
}

bitwise! {
    BitwiseAnd: &, Ir::and;
    BitwiseOr: |, Ir::or;
    BitwiseXor: ^, Ir::xor;
}

/// `shift_left` of an integer of `I`, by one of `I`.
pub(super) struct ShiftLeft<I>(pub(super) PhantomData<I>);

impl<I: Integer> Function for ShiftLeft<I> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [x, by] = numbers::<I>(arguments);
        let shifted = by.to_u32().and_then(|by| CheckedShl::checked_shl(&x, by));
        shifted.map(I::value).ok_or(EvaluationError::OutOfRange)
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        unsafe {
            let [value, by] = values_of(arguments);
            row.ir.shl(value, emit_shift(row, I::TYPE, by))
        }
    }
}

/// `shift_right` of an integer of `I`, by one of `I`: a signed one keeps its sign.
pub(super) struct ShiftRight<I>(pub(super) PhantomData<I>);

impl<I: Integer> Function for ShiftRight<I> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [x, by] = numbers::<I>(arguments);
        let shifted = by.to_u32().and_then(|by| CheckedShr::checked_shr(&x, by));
        shifted.map(I::value).ok_or(EvaluationError::OutOfRange)
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        let ir = row.ir;
        unsafe {
            let [value, by] = values_of(arguments);
            let by = emit_shift(row, I::TYPE, by);
            if I::TYPE.is_signed() { ir.ashr(value, by) } else { ir.lshr(value, by) }
        }
    }
}

/// Emits the shift amount `by`, checked. LLVM has no result for a shift by the type's bits or more,
/// so that fails the row, which shifts by 0. Compared unsigned, a negative `by` is caught too.
unsafe fn emit_shift(row: &RowContext, number_type: DataType, by: LLVMValueRef) -> LLVMValueRef {
    let ir = row.ir;
    unsafe {
        let bits = number_type.bits().expect("an integer has a width");
        let bits = ir.const_integer(number_type, i64::from(bits));
        let out_of_range = ir.icmp(LLVMIntPredicate::LLVMIntUGE, by, bits);
        row.errors.raise(ir, EvaluationError::OutOfRange, out_of_range);
        ir.select(out_of_range, ir.const_integer(number_type, 0), by)
    }
}

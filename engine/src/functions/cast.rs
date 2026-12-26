//! The casts of a number to another number type, `cast::<i8>(a)` to `cast::<f64>(a)`, written
//! `(i8) a` to `(f64) a`. An integer that doesn't fit fails, a float to an integer drops its
//! fraction (toward 0, as in C), and a number to a float too large for it becomes infinite.

use super::number::Number;
use super::{Errors, Function, values_of};
use crate::error::EvaluationError;
use crate::jit::expr::{Argument, RowContext};
use crate::jit::ir::Ir;
use language::functions::Signature;
use language::types::DataType;
use language::value::Value;
use llvm_sys::prelude::LLVMValueRef;
use llvm_sys::{LLVMIntPredicate, LLVMOpcode, LLVMRealPredicate};
use std::cmp::Ordering;
use std::marker::PhantomData;

/// `cast` of a number to `T`.
pub(super) struct Cast<T>(pub(super) PhantomData<T>);

impl<T: Number> Function for Cast<T> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let cast = match arguments[0] {
            Value::I8(x) => num_traits::cast::<_, T>(x),
            Value::I16(x) => num_traits::cast(x),
            Value::I32(x) => num_traits::cast(x),
            Value::I64(x) => num_traits::cast(x),
            Value::U8(x) => num_traits::cast(x),
            Value::U16(x) => num_traits::cast(x),
            Value::U32(x) => num_traits::cast(x),
            Value::U64(x) => num_traits::cast(x),
            Value::F32(x) => num_traits::cast(x),
            Value::F64(x) => num_traits::cast(x),
            ref value => panic!("cast of {value:?}"),
        };
        cast.map(T::value).ok_or(EvaluationError::OutOfRange)
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef {
        unsafe {
            let [value] = values_of(arguments);
            let from = signature.parameters[0].data_type;
            emit_cast(row.ir, row.errors, from, T::TYPE, value)
        }
    }
}

/// Emits `value` cast from `from` to `to`, raising `OutOfRange` when an integer result doesn't fit.
pub(crate) unsafe fn emit_cast(
    ir: &Ir,
    errors: &Errors,
    from: DataType,
    to: DataType,
    value: LLVMValueRef,
) -> LLVMValueRef {
    let ty = ir.type_of(to);
    unsafe {
        match (from.is_float(), to.is_float()) {
            _ if from == to => value,
            (true, true) if to == DataType::F64 => ir.cast(LLVMOpcode::LLVMFPExt, value, ty),
            (true, true) => ir.cast(LLVMOpcode::LLVMFPTrunc, value, ty),
            (false, true) if from.is_signed() => ir.cast(LLVMOpcode::LLVMSIToFP, value, ty),
            (false, true) => ir.cast(LLVMOpcode::LLVMUIToFP, value, ty),
            (true, false) => emit_float_to_integer(ir, errors, from, to, value),
            (false, false) => emit_integer_cast(ir, errors, from, to, value),
        }
    }
}

/// Emits `value`, an integer of `from`, as one of `to`, raising it if it doesn't fit: it must come
/// back to itself, and keep its sign where only one of the types has negative values:
///
/// ```text
/// to result = (to) value;
/// bool fits = (from) result == value && (signs alike || value >= 0 && result >= 0);
/// ```
unsafe fn emit_integer_cast(
    ir: &Ir,
    errors: &Errors,
    from: DataType,
    to: DataType,
    value: LLVMValueRef,
) -> LLVMValueRef {
    let (from_type, to_type) = (ir.type_of(from), ir.type_of(to));
    unsafe {
        let (result, back) = match to.bits().cmp(&from.bits()) {
            Ordering::Greater => {
                let result = ir.extend(value, to_type, from.is_signed());
                (result, ir.cast(LLVMOpcode::LLVMTrunc, result, from_type))
            }
            Ordering::Less => {
                let result = ir.cast(LLVMOpcode::LLVMTrunc, value, to_type);
                (result, ir.extend(result, from_type, to.is_signed()))
            }
            Ordering::Equal => (value, value),
        };
        let mut fits = ir.icmp(LLVMIntPredicate::LLVMIntEQ, back, value);
        if from.is_signed() != to.is_signed() {
            let (signed, signed_type) = if from.is_signed() { (value, from) } else { (result, to) };
            let zero = ir.const_integer(signed_type, 0);
            let negative = ir.icmp(LLVMIntPredicate::LLVMIntSLT, signed, zero);
            fits = ir.and(fits, ir.not(negative));
        }
        errors.raise(ir, EvaluationError::OutOfRange, ir.not(fits));
        result
    }
}

/// Emits `value`, a float of `from`, as an integer of `to`, with its fraction dropped, raising one
/// out of `to`'s range. That's from its least value, `-2^(n-1)` for `n` bits or 0, to just under
/// `2^(n-1)` or `2^n`, which a float holds exactly:
///
/// ```text
/// whole = trunc(value);
/// bool fits = whole >= (signed ? -2^(n-1) : 0) && whole < (signed ? 2^(n-1) : 2^n);
/// to result = (to) (fits ? whole : 0);
/// ```
unsafe fn emit_float_to_integer(
    ir: &Ir,
    errors: &Errors,
    from: DataType,
    to: DataType,
    value: LLVMValueRef,
) -> LLVMValueRef {
    unsafe {
        let float_type = ir.type_of(from);
        let whole = ir.intrinsic(c"llvm.trunc", float_type, &[value]);
        let bound = |n: f64| ir.const_real(float_type, n);
        let bits = to.bits().expect("an integer has a width").cast_signed();
        let (least, greatest) = if to.is_signed() {
            (-2f64.powi(bits - 1), 2f64.powi(bits - 1))
        } else {
            (0.0, 2f64.powi(bits))
        };
        let above_least = ir.fcmp(LLVMRealPredicate::LLVMRealOGE, whole, bound(least));
        let below_greatest = ir.fcmp(LLVMRealPredicate::LLVMRealOLT, whole, bound(greatest));
        let fits = ir.and(above_least, below_greatest);
        errors.raise(ir, EvaluationError::OutOfRange, ir.not(fits));
        // A float out of range converts to poison, so a failed row converts 0.
        let value = ir.select(fits, whole, bound(0.0));
        let op = if to.is_signed() { LLVMOpcode::LLVMFPToSI } else { LLVMOpcode::LLVMFPToUI };
        ir.cast(op, value, ir.type_of(to))
    }
}

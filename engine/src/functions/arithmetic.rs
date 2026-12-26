//! `add`, `subtract`, `multiply`, `divide`, `remainder` and `negate` of numbers, and those of
//! `TIME`s and `DURATION`s.
//!
//! An integer result the type doesn't hold, or a division of an integer by 0, fails. Of floats,
//! it's IEEE arithmetic, which never fails: where there's no finite result, it's an infinity or a
//! NaN. What's left of a division has the sign of what's divided.

use super::number::{Number, numbers};
use super::{Errors, Function, values_of};
use crate::error::EvaluationError;
use crate::jit::expr::{Argument, RowContext};
use crate::jit::ir::Ir;
use language::functions::Signature;
use language::types::{DataType, TimeUnit};
use language::value::Value;
use llvm_sys::LLVMIntPredicate;
use llvm_sys::prelude::LLVMValueRef;
use std::ffi::CStr;
use std::marker::PhantomData;

/// `add` of two numbers of `N`.
pub(super) struct Add<N>(pub(super) PhantomData<N>);

impl<N: Number> Function for Add<N> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [x, y] = numbers::<N>(arguments);
        x.add(y).map(N::value)
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        unsafe { emit_arithmetic::<N>(row, arguments, Ir::fadd, ADD_WITH_OVERFLOW) }
    }
}

/// `subtract` of two numbers of `N`.
pub(super) struct Subtract<N>(pub(super) PhantomData<N>);

impl<N: Number> Function for Subtract<N> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [x, y] = numbers::<N>(arguments);
        x.subtract(y).map(N::value)
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        unsafe { emit_arithmetic::<N>(row, arguments, Ir::fsub, SUBTRACT_WITH_OVERFLOW) }
    }
}

/// `multiply` of two numbers of `N`.
pub(super) struct Multiply<N>(pub(super) PhantomData<N>);

impl<N: Number> Function for Multiply<N> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [x, y] = numbers::<N>(arguments);
        x.multiply(y).map(N::value)
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        unsafe { emit_arithmetic::<N>(row, arguments, Ir::fmul, MULTIPLY_WITH_OVERFLOW) }
    }
}

/// `divide` of two numbers of `N`.
pub(super) struct Divide<N>(pub(super) PhantomData<N>);

impl<N: Number> Function for Divide<N> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [x, y] = numbers::<N>(arguments);
        x.divide(y).map(N::value)
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        let (ir, errors, number_type) = (row.ir, row.errors, N::TYPE);
        unsafe {
            let [left, right] = values_of(arguments);
            if number_type.is_float() {
                return ir.fdiv(left, right);
            }
            let by_zero = emit_divides_by_zero(ir, errors, number_type, right);
            if !number_type.is_signed() {
                return ir.udiv(left, emit_divisor(ir, number_type, by_zero, right));
            }
            // The one quotient that doesn't fit: the most negative value has no positive.
            let most_negative = ir.icmp(
                LLVMIntPredicate::LLVMIntEQ,
                left,
                ir.constant(number_type.min().expect("a number's least").as_ref()),
            );
            let by_minus_one =
                ir.icmp(LLVMIntPredicate::LLVMIntEQ, right, ir.const_integer(number_type, -1));
            let overflows = ir.and(most_negative, by_minus_one);
            errors.raise(ir, EvaluationError::OutOfRange, overflows);
            ir.sdiv(left, emit_divisor(ir, number_type, ir.or(by_zero, overflows), right))
        }
    }
}

/// `remainder` of two numbers of `N`.
pub(super) struct Remainder<N>(pub(super) PhantomData<N>);

impl<N: Number> Function for Remainder<N> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [x, y] = numbers::<N>(arguments);
        x.remainder(y).map(N::value)
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        unsafe {
            let [left, right] = values_of(arguments);
            emit_remainder(row.ir, row.errors, N::TYPE, left, right)
        }
    }
}

/// `negate` of a number of `N`, a signed integer or a float.
pub(super) struct Negate<N>(pub(super) PhantomData<N>);

impl<N: Number> Function for Negate<N> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        N::of(&arguments[0]).negate().map(N::value)
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        unsafe {
            let [value] = values_of(arguments);
            emit_negate(row.ir, row.errors, N::TYPE, value)
        }
    }
}

/// A function of `I64`s, `F`, of `DURATION`s in place of some of them: their nanoseconds.
pub(super) struct OfDurations<F>(pub(super) F);

impl<F: Function> Function for OfDurations<F> {
    fn of(&self, signature: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let numbers: Vec<Value> = arguments
            .iter()
            .map(|value| match value {
                Value::Duration(nanoseconds) => Value::I64(*nanoseconds),
                value => value.clone(),
            })
            .collect();
        Ok(match self.0.of(signature, &numbers)? {
            Value::I64(n) if signature.result == DataType::Duration => Value::Duration(n),
            value => value,
        })
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef {
        unsafe { self.0.emit(row, signature, arguments) }
    }
}

/// `add` of a `TIME` and a `DURATION`: the `TIME` that much later.
pub(super) struct Later;

impl Function for Later {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Time { time, unit }, Value::Duration(offset)] = arguments else {
            panic!("add of {arguments:?}")
        };
        offset_time(*time, *unit, in_units(*offset, *unit)?, true)
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef {
        unsafe {
            let [time, offset] = values_of(arguments);
            let offset = emit_in_units(row.ir, row.errors, offset, time_unit(signature));
            emit_time_offset(row.ir, row.errors, true, time, offset)
        }
    }
}

/// `subtract` of a `DURATION` from a `TIME`: the `TIME` that much earlier.
pub(super) struct Earlier;

impl Function for Earlier {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Time { time, unit }, Value::Duration(offset)] = arguments else {
            panic!("subtract of {arguments:?}")
        };
        offset_time(*time, *unit, in_units(*offset, *unit)?, false)
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef {
        unsafe {
            let [time, offset] = values_of(arguments);
            let offset = emit_in_units(row.ir, row.errors, offset, time_unit(signature));
            emit_time_offset(row.ir, row.errors, false, time, offset)
        }
    }
}

/// `subtract` of two `TIME`s: the `DURATION` the first is after the second.
pub(super) struct Difference;

impl Function for Difference {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Time { time: left, unit }, Value::Time { time: right, .. }] = arguments else {
            panic!("subtract of {arguments:?}")
        };
        let units = i128::from(*left) - i128::from(*right);
        let difference = units * i128::from(unit.nanoseconds());
        let difference = i64::try_from(difference).map_err(|_| EvaluationError::OutOfRange)?;
        Ok(Value::Duration(difference))
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef {
        let (ir, errors) = (row.ir, row.errors);
        unsafe {
            let [left, right] = values_of(arguments);
            let units = emit_time_difference(ir, errors, left, right);
            match time_unit(signature).nanoseconds() {
                1 => units,
                per => {
                    let [multiply, _] = MULTIPLY_WITH_OVERFLOW;
                    emit_checked(ir, errors, multiply, DataType::I64, units, ir.const_i64(per))
                }
            }
        }
    }
}

/// The unit of `signature`'s `TIME`, its first parameter.
pub(super) fn time_unit(signature: &Signature) -> TimeUnit {
    let DataType::Time(unit) = signature.parameters[0].data_type else { panic!("not a TIME") };
    unit
}

/// How many `unit`s are in `nanoseconds`.
///
/// # Errors
/// `NotWhole` if they aren't a whole number of them.
pub(super) fn in_units(nanoseconds: i64, unit: TimeUnit) -> Result<i64, EvaluationError> {
    let per = unit.nanoseconds().cast_signed();
    if nanoseconds % per != 0 {
        return Err(EvaluationError::NotWhole);
    }
    Ok(nanoseconds / per)
}

/// Emits `in_units`.
pub(super) unsafe fn emit_in_units(
    ir: &Ir,
    errors: &Errors,
    nanoseconds: LLVMValueRef,
    unit: TimeUnit,
) -> LLVMValueRef {
    if unit == TimeUnit::Nanoseconds {
        return nanoseconds;
    }
    unsafe {
        let per = ir.const_i64(unit.nanoseconds());
        let left = ir.srem(nanoseconds, per);
        let is_part = ir.icmp(LLVMIntPredicate::LLVMIntNE, left, ir.const_i64(0));
        errors.raise(ir, EvaluationError::NotWhole, is_part);
        ir.sdiv(nanoseconds, per)
    }
}

/// The `TIME` `offset` `unit`s after `time`, of `unit`, if `later`, or before it. A negative offset
/// moves the other way.
fn offset_time(
    time: u64,
    unit: TimeUnit,
    offset: i64,
    later: bool,
) -> Result<Value, EvaluationError> {
    let moved = if later == (offset >= 0) {
        time.checked_add(offset.unsigned_abs())
    } else {
        time.checked_sub(offset.unsigned_abs())
    };
    moved.map(|time| Value::Time { time, unit }).ok_or(EvaluationError::OutOfRange)
}

// The intrinsics of an integer operation that also tell whether it overflowed: of signed integers,
// then of unsigned ones.
const ADD_WITH_OVERFLOW: [&CStr; 2] = [c"llvm.sadd.with.overflow", c"llvm.uadd.with.overflow"];
const SUBTRACT_WITH_OVERFLOW: [&CStr; 2] = [c"llvm.ssub.with.overflow", c"llvm.usub.with.overflow"];
const MULTIPLY_WITH_OVERFLOW: [&CStr; 2] = [c"llvm.smul.with.overflow", c"llvm.umul.with.overflow"];

/// Emits `float(left, right)` of floats of `N`, or of integers, the one of `intrinsics` of `N`'s
/// sign, raising a result the type doesn't hold.
unsafe fn emit_arithmetic<N: Number>(
    row: &RowContext,
    arguments: &[Argument],
    float: unsafe fn(&Ir, LLVMValueRef, LLVMValueRef) -> LLVMValueRef,
    [signed, unsigned]: [&CStr; 2],
) -> LLVMValueRef {
    let (ir, number_type) = (row.ir, N::TYPE);
    unsafe {
        let [left, right] = values_of(arguments);
        if number_type.is_float() {
            return float(ir, left, right);
        }
        let intrinsic = if number_type.is_signed() { signed } else { unsigned };
        emit_checked(ir, row.errors, intrinsic, number_type, left, right)
    }
}

/// Emits what's left of `left` divided by `right`, of `number_type`, with the sign of `left`.
unsafe fn emit_remainder(
    ir: &Ir,
    errors: &Errors,
    number_type: DataType,
    left: LLVMValueRef,
    right: LLVMValueRef,
) -> LLVMValueRef {
    unsafe {
        // Of floats, IEEE: what's left of a division by zero is a NaN.
        if number_type.is_float() {
            return ir.frem(left, right);
        }
        let by_zero = emit_divides_by_zero(ir, errors, number_type, right);
        if !number_type.is_signed() {
            return ir.urem(left, emit_divisor(ir, number_type, by_zero, right));
        }
        // The most negative value by -1 would trap the CPU too. By 1 instead, nothing is left,
        // which is what's left of anything divided by -1.
        let by_minus_one =
            ir.icmp(LLVMIntPredicate::LLVMIntEQ, right, ir.const_integer(number_type, -1));
        let by_one = ir.or(by_zero, by_minus_one);
        ir.srem(left, emit_divisor(ir, number_type, by_one, right))
    }
}

/// Emits whether the divisor `right`, an integer of `number_type`, is zero, raising a division by
/// zero for the row if it is.
unsafe fn emit_divides_by_zero(
    ir: &Ir,
    errors: &Errors,
    number_type: DataType,
    right: LLVMValueRef,
) -> LLVMValueRef {
    unsafe {
        let by_zero = ir.icmp(LLVMIntPredicate::LLVMIntEQ, right, ir.const_integer(number_type, 0));
        errors.raise(ir, EvaluationError::DivisionByZero, by_zero);
        by_zero
    }
}

/// Emits the integer divisor `right`, of `number_type`, or 1 where the `i1` `traps`: dividing by 0,
/// or the most negative value by -1, would trap the CPU, so a row that failed divides by 1 instead.
unsafe fn emit_divisor(
    ir: &Ir,
    number_type: DataType,
    traps: LLVMValueRef,
    right: LLVMValueRef,
) -> LLVMValueRef {
    unsafe { ir.select(traps, ir.const_integer(number_type, 1), right) }
}

/// Emits `time + offset` if `later`, or `time - offset`, for a `TIME` and an `i64` of its units. A
/// `TIME` is unsigned, so the result wraps around if it's out of range, which shows as it moving
/// the wrong way:
///
/// ```text
/// u64 result = time + offset;
/// bool failed = offset < 0 ? result > time : result < time;
/// ```
unsafe fn emit_time_offset(
    ir: &Ir,
    errors: &Errors,
    later: bool,
    time: LLVMValueRef,
    offset: LLVMValueRef,
) -> LLVMValueRef {
    unsafe {
        // Adding a negative offset moves earlier, as subtracting a positive one does.
        let (result, moves_earlier) = if later {
            (ir.add(time, offset), ir.icmp(LLVMIntPredicate::LLVMIntSLT, offset, ir.const_i64(0)))
        } else {
            (ir.sub(time, offset), ir.icmp(LLVMIntPredicate::LLVMIntSGT, offset, ir.const_i64(0)))
        };
        let is_later = ir.icmp(LLVMIntPredicate::LLVMIntUGT, result, time);
        let is_earlier = ir.icmp(LLVMIntPredicate::LLVMIntULT, result, time);
        errors.raise(
            ir,
            EvaluationError::OutOfRange,
            ir.select(moves_earlier, is_later, is_earlier),
        );
        result
    }
}

/// Emits `left - right` for two `TIME`s, in their units. The difference of two unsigned values fits
/// unless its sign comes out wrong:
///
/// ```text
/// i64 result = left - right;
/// bool failed = (left >= right) != (result >= 0);
/// ```
unsafe fn emit_time_difference(
    ir: &Ir,
    errors: &Errors,
    left: LLVMValueRef,
    right: LLVMValueRef,
) -> LLVMValueRef {
    unsafe {
        let result = ir.sub(left, right);
        let is_later = ir.icmp(LLVMIntPredicate::LLVMIntUGE, left, right);
        let is_positive = ir.icmp(LLVMIntPredicate::LLVMIntSGE, result, ir.const_i64(0));
        errors.raise(ir, EvaluationError::OutOfRange, ir.xor(is_later, is_positive));
        result
    }
}

/// Emits `-value` for a value of `value_type`, a signed integer or a float.
pub(super) unsafe fn emit_negate(
    ir: &Ir,
    errors: &Errors,
    value_type: DataType,
    value: LLVMValueRef,
) -> LLVMValueRef {
    unsafe {
        if value_type.is_float() {
            ir.fneg(value)
        } else {
            // The most negative value has no positive.
            let zero = ir.const_integer(value_type, 0);
            emit_checked(ir, errors, c"llvm.ssub.with.overflow", value_type, zero, value)
        }
    }
}

/// Emits the operation of the intrinsic `name` on integers of `number_type`, which also tells
/// whether its result overflowed.
pub(super) unsafe fn emit_checked(
    ir: &Ir,
    errors: &Errors,
    name: &CStr,
    number_type: DataType,
    left: LLVMValueRef,
    right: LLVMValueRef,
) -> LLVMValueRef {
    unsafe {
        let result = ir.intrinsic(name, ir.type_of(number_type), &[left, right]);
        errors.raise(ir, EvaluationError::OutOfRange, ir.extract_value(result, 1));
        ir.extract_value(result, 0)
    }
}

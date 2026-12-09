//! `hex` function: converts a BLOB or an integer into a text in hexadecimal format.

use super::Function;
use crate::error::EvaluationError;
use crate::jit::Expr;
use crate::jit::arena::MAX_VALUE;
use crate::jit::expr::{Emit, RowContext, emit_computed};
use crate::jit::ir::Ir;
use crate::row::Value;
use language::functions::Signature;
use llvm_sys::LLVMIntPredicate::{LLVMIntEQ, LLVMIntSLT};
use llvm_sys::core::{
    LLVMAddIncoming, LLVMAppendBasicBlockInContext, LLVMBuildCondBr, LLVMBuildPhi,
    LLVMGetBasicBlockParent, LLVMGetInsertBlock, LLVMPositionBuilderAtEnd,
};
use llvm_sys::prelude::LLVMValueRef;

/// The digits, by their value.
const DIGITS: &[u8; 16] = b"0123456789abcdef";

/// The longest hex text of an integer.
const LONGEST_INTEGER: u64 = 19;

/// `hex` of a BLOB.
pub(super) struct Hex;

impl Function for Hex {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Blob(blob)] = arguments else { panic!("hex of {arguments:?}") };
        if 2 + 2 * blob.len() > MAX_VALUE {
            return Err(EvaluationError::TooLarge);
        }
        let mut text = String::with_capacity(2 + 2 * blob.len());
        text.push_str("0x");
        for byte in blob {
            text.push(char::from(DIGITS[usize::from(byte >> 4)]));
            text.push(char::from(DIGITS[usize::from(byte & 0xf)]));
        }
        Ok(Value::Text(text))
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Expr]) -> LLVMValueRef {
        let [value] = arguments else { unreachable!("hex of one value") };
        let ir = row.ir;
        unsafe {
            let (bytes, len) = value.emit_string(row);
            let max = ir.add(ir.const_i64(2), ir.shl(len, ir.const_i64(1)));
            emit_computed(row, max, |text| {
                emit_prefix(ir, text, ir.const_i64(0));
                let digits = ir.constant_bytes(DIGITS);
                emit_counted(ir, len, |i| {
                    let byte = ir.extend(ir.load(ir.i8, ir.gep(ir.i8, bytes, i)), ir.i64, false);
                    let at = ir.add(ir.const_i64(2), ir.shl(i, ir.const_i64(1)));
                    let high = ir.lshr(byte, ir.const_i64(4));
                    let low = ir.and(byte, ir.const_i64(0xf));
                    emit_digit(ir, digits, high, text, at);
                    emit_digit(ir, digits, low, text, ir.add(at, ir.const_i64(1)));
                });
                max
            })
        }
    }
}

/// `hex` of an integer.
pub(super) struct HexInteger;

impl Function for HexInteger {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let n: i128 = match arguments {
            [Value::I8(n)] => (*n).into(),
            [Value::I16(n)] => (*n).into(),
            [Value::I32(n)] => (*n).into(),
            [Value::I64(n)] => (*n).into(),
            [Value::U8(n)] => (*n).into(),
            [Value::U16(n)] => (*n).into(),
            [Value::U32(n)] => (*n).into(),
            [Value::U64(n)] => (*n).into(),
            _ => panic!("hex of {arguments:?}"),
        };
        let sign = if n < 0 { "-" } else { "" };
        Ok(Value::Text(format!("{sign}0x{:x}", n.unsigned_abs())))
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Expr],
    ) -> LLVMValueRef {
        let [value] = arguments else { unreachable!("hex of one value") };
        let ir = row.ir;
        let number_type = signature.parameters[0].data_type;
        let signed = number_type.is_signed();
        unsafe {
            let n = value.emit(row);
            let n = if number_type.bits() == Some(64) { n } else { ir.extend(n, ir.i64, signed) };
            let negative = if signed {
                ir.icmp(LLVMIntSLT, n, ir.const_i64(0))
            } else {
                ir.const_int(ir.i1, 0)
            };
            // Wrapping, so the most negative `i64` is its magnitude as a `u64`.
            let magnitude = ir.select(negative, ir.sub(ir.const_i64(0), n), n);
            // Four bits a digit, and one digit for 0.
            let zeros = ir.intrinsic(c"llvm.ctlz", ir.i64, &[magnitude, ir.const_int(ir.i1, 0)]);
            let bits = ir.sub(ir.const_i64(64), zeros);
            let count = ir.lshr(ir.add(bits, ir.const_i64(3)), ir.const_i64(2));
            let is_zero = ir.icmp(LLVMIntEQ, magnitude, ir.const_i64(0));
            let count = ir.select(is_zero, ir.const_i64(1), count);
            emit_computed(row, ir.const_i64(LONGEST_INTEGER), |text| {
                // `-` first, which `0x` then writes over unless the number is negative.
                ir.store(ir.const_int(ir.i8, u64::from(b'-')), text);
                let start = ir.extend(negative, ir.i64, false);
                emit_prefix(ir, text, start);
                let digits = ir.constant_bytes(DIGITS);
                let first = ir.add(start, ir.const_i64(2));
                emit_counted(ir, count, |k| {
                    // The `k`-th digit from the most significant.
                    let place = ir.sub(ir.sub(count, ir.const_i64(1)), k);
                    let digit = ir
                        .and(ir.lshr(magnitude, ir.shl(place, ir.const_i64(2))), ir.const_i64(0xf));
                    emit_digit(ir, digits, digit, text, ir.add(first, k));
                });
                ir.add(first, count)
            })
        }
    }
}

/// Emits the store of `0x` at `text[at..]`.
unsafe fn emit_prefix(ir: &Ir, text: LLVMValueRef, at: LLVMValueRef) {
    unsafe {
        ir.store(ir.const_int(ir.i8, u64::from(b'0')), ir.gep(ir.i8, text, at));
        let after = ir.add(at, ir.const_i64(1));
        ir.store(ir.const_int(ir.i8, u64::from(b'x')), ir.gep(ir.i8, text, after));
    }
}

/// Emits the store of digit `value` at `text[at]`.
unsafe fn emit_digit(
    ir: &Ir,
    digits: LLVMValueRef,
    value: LLVMValueRef,
    text: LLVMValueRef,
    at: LLVMValueRef,
) {
    unsafe {
        let digit = ir.load(ir.i8, ir.gep(ir.i8, digits, value));
        ir.store(digit, ir.gep(ir.i8, text, at));
    }
}

/// Emits `for i in 0..n { body(i) }`; `body` must not branch.
unsafe fn emit_counted(ir: &Ir, n: LLVMValueRef, body: impl FnOnce(LLVMValueRef)) {
    unsafe {
        let before = LLVMGetInsertBlock(ir.builder);
        let function = LLVMGetBasicBlockParent(before);
        let looping = LLVMAppendBasicBlockInContext(ir.context, function, c"digits".as_ptr());
        let done = LLVMAppendBasicBlockInContext(ir.context, function, c"digits.done".as_ptr());
        LLVMBuildCondBr(ir.builder, ir.icmp(LLVMIntEQ, n, ir.const_i64(0)), done, looping);

        LLVMPositionBuilderAtEnd(ir.builder, looping);
        let i = LLVMBuildPhi(ir.builder, ir.i64, c"".as_ptr());
        body(i);
        let next = ir.add(i, ir.const_i64(1));
        LLVMBuildCondBr(ir.builder, ir.icmp(LLVMIntEQ, next, n), done, looping);
        let (mut values, mut blocks) = ([ir.const_i64(0), next], [before, looping]);
        LLVMAddIncoming(i, values.as_mut_ptr(), blocks.as_mut_ptr(), 2);

        LLVMPositionBuilderAtEnd(ir.builder, done);
    }
}

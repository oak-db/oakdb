//! `equal`, `not_equal`, `less_than`, `less_or_equal`, `greater_than` and `greater_or_equal` of
//! two values of one type, and `least` and `greatest` of one or more.
//!
//! Strings order by their bytes. Floats order as `f64::total_cmp` does: `-0.0` before `0.0`, and a
//! NaN equal to itself. Constants compare by `Value`'s order, which is the same, so one `of` covers
//! every type; compiled code is per type.

use super::{Function, values};
use crate::error::EvaluationError;
use crate::jit::expr::{Argument, RowContext};
use crate::jit::ir::Ir;
use crate::jit::{Expr, Input};
use language::functions::Signature;
use language::types::DataType;
use language::value::Value;
use llvm_sys::LLVMIntPredicate;
use llvm_sys::LLVMOpcode;
use llvm_sys::prelude::{LLVMTypeRef, LLVMValueRef};
use storage::layout::Place;
use storage::row::INLINE_LEN;

/// How two values compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Comparison {
    Equal,
    NotEqual,
    LessThan,
    LessOrEqual,
    GreaterThan,
    GreaterOrEqual,
}

/// One function per comparison: `$operator` of two values of one type, as a `BOOL`.
macro_rules! comparisons {
    ($($function:ident: $operator:tt;)*) => {$(
        #[doc = concat!("`", stringify!($operator), "` of two values of one type.")]
        pub(super) struct $function;

        impl Function for $function {
            fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
                Ok(Value::Bool(arguments[0] $operator arguments[1]))
            }

            unsafe fn emit(&self, row: &RowContext, signature: &Signature, arguments: &[Argument]) -> LLVMValueRef {
                let [left, right] = arguments else { unreachable!("two values") };
                let ir = row.ir;
                unsafe {
                    let value_type = signature.parameters[0].data_type;
                    let compared =
                        emit_comparison(row, Comparison::$function, value_type, left, right);
                    ir.extend(compared, ir.i8, false)
                }
            }
        }
    )*};
}

comparisons! {
    Equal: ==;
    NotEqual: !=;
    LessThan: <;
    LessOrEqual: <=;
    GreaterThan: >;
    GreaterOrEqual: >=;
}

/// `least` of one or more numbers or `TIME`s of one type.
pub(super) struct Least;

impl Function for Least {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        Ok(arguments.iter().min().expect("at least one value").clone())
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef {
        unsafe { emit_best(row, Comparison::LessThan, signature, arguments) }
    }
}

/// `greatest` of one or more numbers or `TIME`s of one type.
pub(super) struct Greatest;

impl Function for Greatest {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        Ok(arguments.iter().max().expect("at least one value").clone())
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef {
        unsafe { emit_best(row, Comparison::GreaterThan, signature, arguments) }
    }
}

/// Emits the one of `arguments` that `beats` every other, of numbers or of `TIME`s of `signature`'s
/// type.
unsafe fn emit_best(
    row: &RowContext,
    beats: Comparison,
    signature: &Signature,
    arguments: &[Argument],
) -> LLVMValueRef {
    let (ir, value_type) = (row.ir, signature.parameters[0].data_type);
    unsafe {
        let values = values(arguments);
        let [first, rest @ ..] = values.as_slice() else { unreachable!("of one value or more") };
        rest.iter().fold(*first, |best, &value| {
            ir.select(emit_compare(ir, beats, value_type, value, best), value, best)
        })
    }
}

/// Emits `comparison(left, right)` as an `i1`, for two values of `value_type`, or two strings.
unsafe fn emit_comparison(
    row: &RowContext,
    comparison: Comparison,
    value_type: DataType,
    left: &Argument,
    right: &Argument,
) -> LLVMValueRef {
    let ir = row.ir;
    unsafe {
        if !matches!(value_type, DataType::Text | DataType::Blob) {
            return emit_compare(ir, comparison, value_type, left.value, right.value);
        }
        let order = match emit_inline_order(row, left, right) {
            Some(order) => order,
            None => emit_string_order(ir, left.string(ir), right.string(ir)),
        };
        ir.icmp(int_predicate(comparison, true), order, ir.const_int(ir.i32, 0))
    }
}

/// Emits `comparison(left, right)` as an `i1`, for two values of `value_type` that aren't strings.
/// Integers compare by their sign (a `TIME` and a `BOOL` are unsigned), and floats through
/// `emit_ordered`.
pub(crate) unsafe fn emit_compare(
    ir: &Ir,
    comparison: Comparison,
    value_type: DataType,
    left: LLVMValueRef,
    right: LLVMValueRef,
) -> LLVMValueRef {
    unsafe {
        if value_type.is_float() {
            let (left, right) =
                (emit_ordered(ir, value_type, left), emit_ordered(ir, value_type, right));
            return ir.icmp(int_predicate(comparison, true), left, right);
        }
        ir.icmp(int_predicate(comparison, value_type.is_signed()), left, right)
    }
}

/// Emits how string `left` orders against `right` (each a pointer and a length), as an `i32` that's
/// negative, zero or positive, as `str`'s `Ord`: byte by byte, then the shorter string first.
///
/// ```text
/// int order = memcmp(left, right, min(left_len, right_len));
/// if (order == 0)
///     order = left_len < right_len ? -1 : left_len > right_len;
/// ```
unsafe fn emit_string_order(
    ir: &Ir,
    (left, left_len): (LLVMValueRef, LLVMValueRef),
    (right, right_len): (LLVMValueRef, LLVMValueRef),
) -> LLVMValueRef {
    unsafe {
        let is_shorter = ir.icmp(LLVMIntPredicate::LLVMIntULT, left_len, right_len);
        let is_longer = ir.icmp(LLVMIntPredicate::LLVMIntUGT, left_len, right_len);
        let common = ir.select(is_shorter, left_len, right_len);
        let (memcmp, memcmp_type) = memcmp(ir);
        let order = ir.call(memcmp_type, memcmp, &[left, right, common]);

        let int = |n: i32| ir.const_int(ir.i32, u64::from(n.cast_unsigned()));
        let by_length = ir.select(is_shorter, int(-1), ir.select(is_longer, int(1), int(0)));
        let is_tie = ir.icmp(LLVMIntPredicate::LLVMIntEQ, order, int(0));
        ir.select(is_tie, by_length, order)
    }
}

/// If `left` is an inline `TEXT` or `BLOB` column and `right` a constant that fits in it, emits how
/// they order, as an `i32` like `emit_string_order`'s, with a `memcmp` of the constant's length
/// `n`, which LLVM can inline:
///
/// ```text
/// int order = memcmp(field_bytes, constant, n);
/// if (order == 0)
///     order = len < n ? -1 : len > n;
/// ```
///
/// Past its length, the field is `\0`s (see `row::INLINE_LEN`), so reading `n` bytes stays in it,
/// and a field shorter than `n` sorts no later than the constant: before it if they differ there,
/// and by length if they don't.
unsafe fn emit_inline_order(
    row: &RowContext,
    left: &Argument,
    right: &Argument,
) -> Option<LLVMValueRef> {
    let (Expr::Input(Input::Column(c)), Expr::Constant(constant)) = (left.expr, right.expr) else {
        return None;
    };
    let constant = match constant {
        Value::Text(text) => text.as_bytes(),
        Value::Blob(blob) => blob,
        _ => return None,
    };
    let field = row.fields.all[*c];
    let Place::Inline(width) = field.place else { return None };
    if !field.is_inline_bytes() || constant.len() > width - INLINE_LEN {
        return None;
    }
    let ir = row.ir;
    unsafe {
        let (bytes, len) = left.string(ir);
        let n = ir.const_i64(constant.len() as u64);
        let (memcmp, memcmp_type) = memcmp(ir);
        let order = ir.call(memcmp_type, memcmp, &[bytes, right.string(ir).0, n]);
        let int = |n: i32| ir.const_int(ir.i32, u64::from(n.cast_unsigned()));
        let is_shorter = ir.icmp(LLVMIntPredicate::LLVMIntULT, len, n);
        let is_longer = ir.icmp(LLVMIntPredicate::LLVMIntUGT, len, n);
        let by_length = ir.select(is_shorter, int(-1), ir.select(is_longer, int(1), int(0)));
        let is_tie = ir.icmp(LLVMIntPredicate::LLVMIntEQ, order, int(0));
        Some(ir.select(is_tie, by_length, order))
    }
}

/// libc's `int memcmp(const void *, const void *, size_t)`.
unsafe fn memcmp(ir: &Ir) -> (LLVMValueRef, LLVMTypeRef) {
    unsafe { ir.libc(c"memcmp", ir.i32, &[ir.pointer, ir.pointer, ir.i64]) }
}

/// Emits float `value` as an integer of its width whose signed order is `f64::total_cmp`'s: `-0.0`
/// before `0.0`, and a NaN equal to itself. A negative float has every bit but the sign flipped:
///
/// ```text
/// int bits = (int) value;
/// int ordered = bits ^ ((unsigned) (bits >> (width - 1)) >> 1);
/// ```
unsafe fn emit_ordered(ir: &Ir, float_type: DataType, value: LLVMValueRef) -> LLVMValueRef {
    let (int_type, width) =
        if float_type == DataType::F32 { (DataType::I32, 32) } else { (DataType::I64, 64) };
    let int_type = ir.type_of(int_type);
    unsafe {
        let bits = ir.cast(LLVMOpcode::LLVMBitCast, value, int_type);
        let sign = ir.ashr(bits, ir.const_int(int_type, width - 1));
        let flips = ir.lshr(sign, ir.const_int(int_type, 1));
        ir.xor(bits, flips)
    }
}

/// The integer predicate of `comparison`, signed or unsigned.
fn int_predicate(comparison: Comparison, signed: bool) -> LLVMIntPredicate {
    match (comparison, signed) {
        (Comparison::LessThan, true) => LLVMIntPredicate::LLVMIntSLT,
        (Comparison::LessThan, false) => LLVMIntPredicate::LLVMIntULT,
        (Comparison::LessOrEqual, true) => LLVMIntPredicate::LLVMIntSLE,
        (Comparison::LessOrEqual, false) => LLVMIntPredicate::LLVMIntULE,
        (Comparison::GreaterThan, true) => LLVMIntPredicate::LLVMIntSGT,
        (Comparison::GreaterThan, false) => LLVMIntPredicate::LLVMIntUGT,
        (Comparison::GreaterOrEqual, true) => LLVMIntPredicate::LLVMIntSGE,
        (Comparison::GreaterOrEqual, false) => LLVMIntPredicate::LLVMIntUGE,
        (Comparison::Equal, _) => LLVMIntPredicate::LLVMIntEQ,
        (Comparison::NotEqual, _) => LLVMIntPredicate::LLVMIntNE,
    }
}

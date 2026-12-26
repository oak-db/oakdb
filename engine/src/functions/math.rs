//! `abs` of numbers, and the functions of floats: `sqrt`, `exp`, `ln`, `log2`, `log10`, `sin`,
//! `cos` and `tan` (of radians), `floor`, `ceil`, `round` (a half goes away from 0), `trunc`, and
//! `pow`.
//!
//! Of floats they never fail: where there's no finite result, it's an infinity or a NaN.

use super::arithmetic::emit_negate;
use super::number::{Float, Number};
use super::{Function, values, values_of};
use crate::error::EvaluationError;
use crate::jit::expr::{Argument, RowContext};
use language::functions::Signature;
use language::value::Value;
use llvm_sys::LLVMIntPredicate;
use llvm_sys::prelude::LLVMValueRef;
use std::ffi::CStr;
use std::marker::PhantomData;

/// `abs` of a number of `N`. Of an integer, it fails for the most negative value, which has no
/// positive.
pub(super) struct Abs<N>(pub(super) PhantomData<N>);

impl<N: Number> Function for Abs<N> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        N::of(&arguments[0]).abs().map(N::value)
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        let ir = row.ir;
        unsafe {
            let [value] = values_of(arguments);
            if N::TYPE.is_float() {
                return ir.intrinsic(c"llvm.fabs", ir.type_of(N::TYPE), &[value]);
            }
            if !N::TYPE.is_signed() {
                return value;
            }
            let is_negative =
                ir.icmp(LLVMIntPredicate::LLVMIntSLT, value, ir.const_integer(N::TYPE, 0));
            let negated = emit_negate(ir, row.errors, N::TYPE, value);
            ir.select(is_negative, negated, value)
        }
    }
}

/// `pow` of two floats of `F`: `a` to the power `b`.
pub(super) struct Pow<F>(pub(super) PhantomData<F>);

impl<F: Float> Function for Pow<F> {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        Ok(F::of(&arguments[0]).powf(F::of(&arguments[1])).value())
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        unsafe { emit_intrinsic::<F>(row, c"llvm.pow", arguments) }
    }
}

/// One function per row: Rust's `$method` of a float, compiled as `$intrinsic`.
macro_rules! of_float {
    ($($function:ident: $method:ident, $intrinsic:literal;)*) => {$(
        #[doc = concat!("`", stringify!($method), "` of a float of `F`.")]
        pub(super) struct $function<F>(pub(super) PhantomData<F>);

        impl<F: Float> Function for $function<F> {
            fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
                Ok(F::of(&arguments[0]).$method().value())
            }

            unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
                unsafe { emit_intrinsic::<F>(row, $intrinsic, arguments) }
            }
        }
    )*};
}

of_float! {
    Sqrt: sqrt, c"llvm.sqrt";
    Exp: exp, c"llvm.exp";
    Ln: ln, c"llvm.log";
    Log2: log2, c"llvm.log2";
    Log10: log10, c"llvm.log10";
    Sin: sin, c"llvm.sin";
    Cos: cos, c"llvm.cos";
    Tan: tan, c"llvm.tan";
    Floor: floor, c"llvm.floor";
    Ceil: ceil, c"llvm.ceil";
    Round: round, c"llvm.round";
    Trunc: trunc, c"llvm.trunc";
}

/// Emits the LLVM intrinsic `name` of `arguments`, floats of `F`, for the current row.
unsafe fn emit_intrinsic<F: Float>(
    row: &RowContext,
    name: &CStr,
    arguments: &[Argument],
) -> LLVMValueRef {
    let ir = row.ir;
    unsafe { ir.intrinsic(name, ir.type_of(F::TYPE), &values(arguments)) }
}

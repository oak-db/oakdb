//! `length`, a blob's length in bytes.

use super::Function;
use crate::error::EvaluationError;
use crate::jit::Expr;
use crate::jit::expr::Emit;
use crate::jit::expr::RowContext;
use crate::row::Value;
use language::functions::Signature;
use llvm_sys::prelude::LLVMValueRef;

/// `length` of a blob.
pub(super) struct Length;

impl Function for Length {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Blob(blob)] = arguments else { panic!("length of {arguments:?}") };
        let len = i64::try_from(blob.len()).expect("a blob fits in memory");
        Ok(Value::I64(len))
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Expr]) -> LLVMValueRef {
        let [value] = arguments else { unreachable!("length of one value") };
        unsafe { value.emit_string(row).1 }
    }
}

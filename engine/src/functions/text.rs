//! `strlen`, a string's length in bytes.

use super::Function;
use crate::error::EvaluationError;
use crate::jit::expr::{Argument, RowContext};
use language::functions::Signature;
use language::value::Value;
use llvm_sys::prelude::LLVMValueRef;

/// `strlen` of a string.
pub(super) struct Strlen;

impl Function for Strlen {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Text(text)] = arguments else { panic!("strlen of {arguments:?}") };
        let len = i64::try_from(text.len()).expect("a string fits in memory");
        Ok(Value::I64(len))
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        let [value] = arguments else { unreachable!("strlen of one value") };
        unsafe { value.string(row.ir).1 }
    }
}

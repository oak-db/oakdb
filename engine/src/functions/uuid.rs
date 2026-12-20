//! `uuid` of a text, a `UUID`.

use super::Function;
use crate::error::EvaluationError;
use crate::jit::Expr;
use crate::jit::expr::RowContext;
use crate::row::Value;
use language::functions::Signature;
use llvm_sys::prelude::LLVMValueRef;

/// `uuid` of a text.
pub(super) struct Uuid;

impl Function for Uuid {
    /// # Errors
    /// `NotAUuid` if the text isn't one.
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Text(written)] = arguments else { panic!("uuid of {arguments:?}") };
        language::uuid::parse(written).map(Value::Uuid).ok_or(EvaluationError::NotAUuid)
    }

    unsafe fn emit(&self, _: &RowContext, _: &Signature, _: &[Expr]) -> LLVMValueRef {
        unreachable!("uuid takes a constant, so it's computed before the loop (see `eval::fold`)")
    }
}

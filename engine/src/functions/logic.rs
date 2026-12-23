//! `logical_and`, `logical_or` and `logical_not` of `BOOL`s, which `AND`, `OR` and `NOT` call. Both
//! arguments are always computed: there's no short-circuit.

use super::{Function, emit_binary, values_of};
use crate::error::EvaluationError;
use crate::jit::expr::{Argument, RowContext};
use crate::jit::ir::Ir;
use crate::row::Value;
use language::functions::Signature;
use llvm_sys::prelude::LLVMValueRef;

/// `logical_and` of two `BOOL`s.
pub(super) struct And;

impl Function for And {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [left, right] = bools(arguments);
        Ok(Value::Bool(left && right))
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        unsafe { emit_binary(row.ir, arguments, Ir::and) }
    }
}

/// `logical_or` of two `BOOL`s.
pub(super) struct Or;

impl Function for Or {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [left, right] = bools(arguments);
        Ok(Value::Bool(left || right))
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        unsafe { emit_binary(row.ir, arguments, Ir::or) }
    }
}

/// `logical_not` of a `BOOL`.
pub(super) struct Not;

impl Function for Not {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Bool(value)] = arguments else { panic!("logical_not of {arguments:?}") };
        Ok(Value::Bool(!value))
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        let ir = row.ir;
        unsafe {
            let [value] = values_of(arguments);
            ir.xor(value, ir.const_int(ir.i8, 1))
        }
    }
}

/// The two `BOOL`s of `arguments`.
fn bools(arguments: &[Value]) -> [bool; 2] {
    let [Value::Bool(left), Value::Bool(right)] = arguments else {
        panic!("two BOOLs, not {arguments:?}")
    };
    [*left, *right]
}

//! `logical_and`, `logical_or` and `logical_not` of `BOOL`s, which `AND`, `OR` and `NOT` call, and
//! `is_null`, which `IS NULL` does; and `coalesce`. Every argument is always computed: there's no
//! short-circuit.
//!
//! `AND` is `FALSE` if either side is, even if the other is `NULL`, and `OR` likewise `TRUE`: the
//! value that decides it.

use super::{Function, emit_any_null, emit_binary, values_of};
use crate::error::EvaluationError;
use crate::jit::expr::{Argument, Emitted, RowContext};
use crate::jit::ir::Ir;
use language::functions::Signature;
use language::value::Value;
use llvm_sys::LLVMIntPredicate;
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

    fn of_nullable(
        &self,
        signature: &Signature,
        arguments: &[Option<Value>],
    ) -> Result<Option<Value>, EvaluationError> {
        of_unless_decided(self, signature, arguments, false)
    }

    unsafe fn emit_nullable(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> Emitted {
        unsafe { emit_unless_decided(self, row, signature, arguments, false) }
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

    fn of_nullable(
        &self,
        signature: &Signature,
        arguments: &[Option<Value>],
    ) -> Result<Option<Value>, EvaluationError> {
        of_unless_decided(self, signature, arguments, true)
    }

    unsafe fn emit_nullable(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> Emitted {
        unsafe { emit_unless_decided(self, row, signature, arguments, true) }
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

/// `is_null` of a value of any type.
pub(super) struct IsNull;

impl Function for IsNull {
    fn of(&self, _: &Signature, _: &[Value]) -> Result<Value, EvaluationError> {
        Ok(Value::Bool(false))
    }

    unsafe fn emit(&self, row: &RowContext, _: &Signature, _: &[Argument]) -> LLVMValueRef {
        unsafe { row.ir.const_int(row.ir.i8, 0) }
    }

    fn of_nullable(
        &self,
        _: &Signature,
        arguments: &[Option<Value>],
    ) -> Result<Option<Value>, EvaluationError> {
        Ok(Some(Value::Bool(arguments.contains(&None))))
    }

    unsafe fn emit_nullable(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> Emitted {
        let ir = row.ir;
        Emitted::present(unsafe {
            match emit_any_null(ir, arguments) {
                Some(null) => ir.extend(null, ir.i8, false),
                None => self.emit(row, signature, arguments),
            }
        })
    }
}

/// `coalesce` of one or more values of a type.
pub(super) struct Coalesce;

impl Function for Coalesce {
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        Ok(arguments[0].clone())
    }

    unsafe fn emit(&self, _: &RowContext, _: &Signature, arguments: &[Argument]) -> LLVMValueRef {
        arguments[0].value
    }

    fn of_nullable(
        &self,
        _: &Signature,
        arguments: &[Option<Value>],
    ) -> Result<Option<Value>, EvaluationError> {
        Ok(arguments.iter().flatten().next().cloned())
    }

    unsafe fn emit_nullable(
        &self,
        row: &RowContext,
        _: &Signature,
        arguments: &[Argument],
    ) -> Emitted {
        let ir = row.ir;
        let emitted = arguments.iter().map(|&Argument { value, null, .. }| Emitted { value, null });
        // From the last back: each is itself, or where it's `NULL`, what those after it come to.
        let coalesced = emitted.rev().reduce(|rest, first| {
            let Some(null) = first.null else { return first };
            unsafe {
                Emitted {
                    value: ir.select(null, rest.value, first.value),
                    null: rest.null.map(|rest| ir.and(null, rest)),
                }
            }
        });
        coalesced.expect("coalesce takes one value or more")
    }
}

/// `function`, an `AND` or an `OR`, of `arguments`: `decides` if either is, or `NULL` if either is.
fn of_unless_decided(
    function: &dyn Function,
    signature: &Signature,
    arguments: &[Option<Value>],
    decides: bool,
) -> Result<Option<Value>, EvaluationError> {
    if arguments.contains(&Some(Value::Bool(decides))) {
        return Ok(Some(Value::Bool(decides)));
    }
    match arguments {
        [Some(left), Some(right)] => {
            function.of(signature, &[left.clone(), right.clone()]).map(Some)
        }
        _ => Ok(None),
    }
}

/// Emits what `of_unless_decided` computes:
///
/// ```text
/// value = left op right;      // `decides`, if either is, whatever a NULL one holds
/// null = (left_null || right_null) && !(either is `decides`);
/// ```
unsafe fn emit_unless_decided(
    function: &dyn Function,
    row: &RowContext,
    signature: &Signature,
    arguments: &[Argument],
    decides: bool,
) -> Emitted {
    let ir = row.ir;
    unsafe {
        let value = function.emit(row, signature, arguments);
        let Some(mut null) = emit_any_null(ir, arguments) else {
            return Emitted::present(value);
        };
        for argument in arguments {
            let decides = ir.const_int(ir.i8, decides.into());
            let undecided = ir.icmp(LLVMIntPredicate::LLVMIntNE, argument.value, decides);
            // A `NULL` one decides nothing.
            let undecided = argument.null.map_or(undecided, |null| ir.or(undecided, null));
            null = ir.and(null, undecided);
        }
        Emitted { value, null: Some(null) }
    }
}

/// The two `BOOL`s of `arguments`.
fn bools(arguments: &[Value]) -> [bool; 2] {
    let [Value::Bool(left), Value::Bool(right)] = arguments else {
        panic!("two BOOLs, not {arguments:?}")
    };
    [*left, *right]
}

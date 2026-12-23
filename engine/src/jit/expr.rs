//! The row the loop is on, the values it computes from it, and the errors computing them raises.

use super::arena::{self, Arena};
use super::ir::Ir;
use super::layout::{self, Field};
use crate::error::EvaluationError;
use crate::functions::{self, Bodies};
use crate::jit::Expr;
use crate::jit::Input;
use crate::row::{DataType, INLINE_LEN, Value};
use language::functions::Signature;
use llvm_sys::core::{
    LLVMAddFunction, LLVMAddIncoming, LLVMAppendBasicBlockInContext, LLVMBuildBr, LLVMBuildCondBr,
    LLVMBuildPhi, LLVMBuildRet, LLVMConstNull, LLVMGetBasicBlockParent, LLVMGetInsertBlock,
    LLVMGetNamedFunction, LLVMGetParam, LLVMPositionBuilderAtEnd, LLVMSetLinkage,
};
use llvm_sys::prelude::{LLVMTypeRef, LLVMValueRef};
use llvm_sys::{LLVMIntPredicate, LLVMLinkage};
use std::ffi::CString;

/// The row the loop is on, and what emitting its values needs.
pub(crate) struct RowContext<'a> {
    pub ir: &'a Ir,
    pub column_types: &'a [DataType],
    /// How each column's field holds its value.
    pub fields: &'a [Field],
    pub access: RowAccess,
    /// Where computing the row's values raises its errors.
    pub errors: &'a Errors,
    /// In a `STEP`, each slot's value before the row, which `Slot(k)` reads.
    pub slots: &'a [LLVMValueRef],
    /// In a function's body, its parameters, which `Parameter(i)` reads.
    pub parameters: &'a [LLVMValueRef],
    /// The bodies of the functions the values call that have one.
    pub bodies: &'a Bodies,
    /// The loop's `Arena`.
    pub arena: LLVMValueRef,
}

/// Where a row's fields are.
#[derive(Clone)]
pub(crate) enum RowAccess {
    /// In a `struct row`, one field per column, at `row`.
    Struct { row_type: LLVMTypeRef, row: LLVMValueRef },
    /// In column arrays: `bases[c][i]`.
    Columns { bases: Vec<LLVMValueRef>, i: LLVMValueRef },
}

impl RowContext<'_> {
    /// Emits the address of column `c`'s field: `&row->c`, or `&c[i]`.
    pub unsafe fn address(&self, c: usize) -> LLVMValueRef {
        unsafe {
            match &self.access {
                RowAccess::Struct { row_type, row } => self.ir.struct_field(*row_type, *row, c),
                RowAccess::Columns { bases, i } => {
                    self.ir.gep(layout::field_type(self.ir, self.fields[c]), bases[c], *i)
                }
            }
        }
    }

    /// Emits the load of column `c`'s field. Not for an inline `TEXT` or `BLOB`, which is read in
    /// place through `address`.
    pub unsafe fn load(&self, c: usize) -> LLVMValueRef {
        debug_assert!(!self.fields[c].is_inline_bytes(), "an inline TEXT or BLOB is read in place");
        unsafe { self.ir.load(layout::field_type(self.ir, self.fields[c]), self.address(c)) }
    }
}

/// An argument of a call, emitted for the row the loop is on.
pub(crate) struct Argument<'a> {
    pub expr: &'a Expr,
    pub value: LLVMValueRef,
}

impl Argument<'_> {
    /// Where a `TEXT` or `BLOB` one's bytes start, and how many they are.
    pub unsafe fn string(&self, ir: &Ir) -> (LLVMValueRef, LLVMValueRef) {
        unsafe { (ir.extract_value(self.value, 0), ir.extract_value(self.value, 1)) }
    }
}

/// A value, compiled: emitted for the row the loop is on.
pub(crate) trait Emit {
    /// Emits the value for `row`, as the `layout::field_type` of its type's `Field::Value`.
    unsafe fn emit(&self, row: &RowContext) -> LLVMValueRef;
    /// Emits a `TEXT` or `BLOB` value for `row` as where its bytes start and how many they are.
    unsafe fn emit_string(&self, row: &RowContext) -> (LLVMValueRef, LLVMValueRef);
}

impl Emit for Expr {
    unsafe fn emit(&self, row: &RowContext) -> LLVMValueRef {
        let ir = row.ir;
        unsafe {
            match self {
                Expr::Input(Input::Column(c)) if row.fields[*c].is_inline_bytes() => {
                    let (pointer, len) = self.emit_string(row);
                    ir.string(pointer, len)
                }
                Expr::Input(Input::Column(c)) => row.load(*c),
                Expr::Input(Input::Slot(k)) => row.slots[*k],
                Expr::Input(Input::Parameter(i)) => row.parameters[*i],
                Expr::Input(Input::Key(_)) => {
                    unreachable!("a group's values are computed by eval")
                }
                Expr::Constant(Value::Text(_) | Value::Blob(_)) => {
                    let (pointer, len) = self.emit_string(row);
                    ir.string(pointer, len)
                }
                Expr::Constant(value) => ir.constant(value.as_ref()),
                Expr::Call { function, arguments, signature } => {
                    let arguments: Vec<Argument> = arguments
                        .iter()
                        .map(|expr| Argument { expr, value: expr.emit(row) })
                        .collect();
                    match row.bodies.get(function, signature) {
                        Some(body) => emit_call(row, function, signature, body, &arguments),
                        None => functions::native_of(function, signature)
                            .emit(row, signature, &arguments),
                    }
                }
            }
        }
    }

    unsafe fn emit_string(&self, row: &RowContext) -> (LLVMValueRef, LLVMValueRef) {
        let ir = row.ir;
        unsafe {
            match self {
                // An inline TEXT or BLOB starts with its length, a `u32` (see `row::INLINE_LEN`).
                Expr::Input(Input::Column(c)) if row.fields[*c].is_inline_bytes() => {
                    let len = ir.load(ir.i32, row.address(*c));
                    let bytes = ir.gep(ir.i8, row.address(*c), ir.const_i64(INLINE_LEN as u64));
                    (bytes, ir.extend(len, ir.i64, false))
                }
                Expr::Constant(Value::Text(text)) => {
                    (ir.constant_bytes(text.as_bytes()), ir.const_i64(text.len() as u64))
                }
                Expr::Constant(Value::Blob(blob)) => {
                    (ir.constant_bytes(blob), ir.const_i64(blob.len() as u64))
                }
                // A TEXT or BLOB field is `{ ptr, len }`.
                _ => {
                    let field = self.emit(row);
                    (ir.extract_value(field, 0), ir.extract_value(field, 1))
                }
            }
        }
    }
}

/// Emits a computed TEXT or BLOB of at most `max` bytes: `write(dest)` emits the bytes and returns
/// how many it wrote. Past the arena's limits, it raises `TooLarge` and is an empty string.
pub(crate) unsafe fn emit_computed(
    row: &RowContext,
    max: LLVMValueRef,
    write: impl FnOnce(LLVMValueRef) -> LLVMValueRef,
) -> LLVMValueRef {
    let ir = row.ir;
    unsafe {
        let reserve = arena::arena_reserve as unsafe extern "C" fn(*mut Arena, u64) -> *mut u8;
        let params = [ir.pointer, ir.i64];
        let dest = ir.call_native(reserve as usize, ir.pointer, &params, &[row.arena, max]);
        let over = ir.icmp(LLVMIntPredicate::LLVMIntEQ, dest, LLVMConstNull(ir.pointer));
        row.errors.raise(ir, EvaluationError::TooLarge, over);

        let reserved = LLVMGetInsertBlock(ir.builder);
        let function = LLVMGetBasicBlockParent(reserved);
        let writing = LLVMAppendBasicBlockInContext(ir.context, function, c"write".as_ptr());
        let computed = LLVMAppendBasicBlockInContext(ir.context, function, c"computed".as_ptr());
        LLVMBuildCondBr(ir.builder, over, computed, writing);

        LLVMPositionBuilderAtEnd(ir.builder, writing);
        let written = write(dest);
        let commit = arena::arena_commit as unsafe extern "C" fn(*mut Arena, u64);
        ir.call_native(commit as usize, ir.void, &params, &[row.arena, written]);
        // `write` may branch, so the bytes may be written by a later block than `writing`.
        let written_from = LLVMGetInsertBlock(ir.builder);
        LLVMBuildBr(ir.builder, computed);

        LLVMPositionBuilderAtEnd(ir.builder, computed);
        let pointer = LLVMBuildPhi(ir.builder, ir.pointer, c"".as_ptr());
        let mut pointers = [ir.constant_bytes(b""), dest];
        let mut from = [reserved, written_from];
        LLVMAddIncoming(pointer, pointers.as_mut_ptr(), from.as_mut_ptr(), 2);
        let len = LLVMBuildPhi(ir.builder, ir.i64, c"".as_ptr());
        let mut lens = [ir.const_i64(0), written];
        LLVMAddIncoming(len, lens.as_mut_ptr(), from.as_mut_ptr(), 2);
        ir.string(pointer, len)
    }
}

/// Emits a call of the function `function` of `signature`, whose body is `body`, with `arguments`.
/// The body is emitted once per module, as an internal function of the arguments, where to raise
/// errors, and the arena, which LLVM inlines where it pays.
unsafe fn emit_call(
    row: &RowContext,
    function: &str,
    signature: &Signature,
    body: &Expr,
    arguments: &[Argument],
) -> LLVMValueRef {
    let ir = row.ir;
    unsafe {
        let field_type = |data_type| layout::field_type(ir, Field::of(data_type));
        let parameters: Vec<LLVMTypeRef> = signature
            .parameters
            .iter()
            .map(|p| field_type(p.data_type))
            .chain([ir.pointer, ir.pointer])
            .collect();
        let function_type = ir.function_type(field_type(signature.result), &parameters);
        let name = CString::new(format!("{function}{signature:?}")).expect("a name has no NUL");
        let mut callee = LLVMGetNamedFunction(ir.module, name.as_ptr());
        if callee.is_null() {
            callee = LLVMAddFunction(ir.module, name.as_ptr(), function_type);
            LLVMSetLinkage(callee, LLVMLinkage::LLVMInternalLinkage);
            ir.add_attribute(callee, u32::MAX, c"inlinehint");
            let calling = LLVMGetInsertBlock(ir.builder);
            LLVMPositionBuilderAtEnd(
                ir.builder,
                LLVMAppendBasicBlockInContext(ir.context, callee, c"entry".as_ptr()),
            );
            let n = u32::try_from(signature.parameters.len()).expect("a function has few");
            let values: Vec<LLVMValueRef> = (0..n).map(|i| LLVMGetParam(callee, i)).collect();
            let errors = Errors { flags: LLVMGetParam(callee, n) };
            let in_body = RowContext {
                access: row.access.clone(),
                errors: &errors,
                slots: &[],
                parameters: &values,
                arena: LLVMGetParam(callee, n + 1),
                ..*row
            };
            LLVMBuildRet(ir.builder, body.emit(&in_body));
            LLVMPositionBuilderAtEnd(ir.builder, calling);
        }
        let mut values: Vec<LLVMValueRef> =
            arguments.iter().map(|argument| argument.value).collect();
        values.extend([row.errors.flags, row.arena]);
        ir.call(function_type, callee, &values)
    }
}

/// The type of each of `exprs`.
pub(super) fn value_types(exprs: &[Expr], column_types: &[DataType]) -> Vec<DataType> {
    exprs.iter().map(|expr| column_type(expr, column_types)).collect()
}

/// The type of `expr`, a row's value, of columns of `types`.
pub(super) fn column_type(expr: &Expr, types: &[DataType]) -> DataType {
    match expr {
        Expr::Constant(value) => value.data_type(),
        Expr::Call { signature, .. } => signature.result,
        Expr::Input(Input::Column(c)) => types[*c],
        Expr::Input(_) => unreachable!("only a row's value is typed by its columns"),
    }
}

/// Marks in `read` the columns `expr` is computed from.
pub(super) fn mark_columns(expr: &Expr, read: &mut [bool]) {
    match expr {
        Expr::Call { arguments, .. } => {
            for argument in arguments {
                mark_columns(argument, read);
            }
        }
        Expr::Input(Input::Column(c)) => read[*c] = true,
        Expr::Constant(_) | Expr::Input(_) => {}
    }
}

/// Bits of the loop's error flags.
const OUT_OF_RANGE: u64 = 1;
const DIVISION_BY_ZERO: u64 = 2;
const TOO_LARGE: u64 = 4;

/// Marks what the loop returns as error flags, not a row count; no batch has this many rows.
const FAILED: u64 = 1 << 63;

/// `error`'s flag.
fn flag(error: EvaluationError) -> u64 {
    match error {
        EvaluationError::OutOfRange => OUT_OF_RANGE,
        EvaluationError::DivisionByZero => DIVISION_BY_ZERO,
        EvaluationError::TooLarge => TOO_LARGE,
        EvaluationError::NotADate | EvaluationError::NotAUuid => {
            unreachable!("a date or a UUID is computed before the loop (see `fold`)")
        }
    }
}

/// The batch's error flags so far, in a local that LLVM keeps in a register. In a function's body,
/// the caller's local, which it's handed.
pub(crate) struct Errors {
    flags: LLVMValueRef,
}

impl Errors {
    /// Emits the local, with no error yet. For the loop's entry block.
    pub unsafe fn new(ir: &Ir) -> Self {
        unsafe {
            let flags = ir.alloca(ir.i64, c"errors");
            ir.store_local(ir.const_i64(0), flags);
            Errors { flags }
        }
    }

    /// Emits `if (failed) errors |= error`, for the `i1` `failed`.
    pub unsafe fn raise(&self, ir: &Ir, error: EvaluationError, failed: LLVMValueRef) {
        unsafe {
            let raised = ir.select(failed, ir.const_i64(flag(error)), ir.const_i64(0));
            let flags = ir.load_local(ir.i64, self.flags);
            ir.store_local(ir.or(flags, raised), self.flags);
        }
    }

    /// Emits what the loop returns: `passed`, or the errors if there are any.
    pub unsafe fn result(&self, ir: &Ir, passed: LLVMValueRef) -> LLVMValueRef {
        unsafe {
            let flags = ir.load_local(ir.i64, self.flags);
            let none = ir.icmp(LLVMIntPredicate::LLVMIntEQ, flags, ir.const_i64(0));
            let failed = ir.or(flags, ir.const_i64(FAILED));
            ir.select(none, passed, failed)
        }
    }
}

/// Reads what the loop returned, as `Errors::result` emitted it: how many rows passed.
///
/// # Errors
/// If computing the batch's values failed: a division by zero, a computed string too large, or a
/// result out of range.
pub(super) fn passed(result: u64) -> Result<usize, EvaluationError> {
    if result & FAILED == 0 {
        Ok(usize::try_from(result).expect("at most a batch's rows pass"))
    } else if result & DIVISION_BY_ZERO != 0 {
        Err(EvaluationError::DivisionByZero)
    } else if result & TOO_LARGE != 0 {
        Err(EvaluationError::TooLarge)
    } else {
        Err(EvaluationError::OutOfRange)
    }
}

//! The row the loop is on, the values it computes from it, and the errors computing them raises.

use super::arena::{self, Arena};
use super::ir::Ir;
use super::layout::{self, Field};
use crate::error::EvaluationError;
use crate::functions::{self, Bodies};
use crate::jit::{Expr, Input, Query};
use crate::row::{DataType, INLINE_LEN, Value};
use language::functions::{Functions, Signature};
use language::typed::call_can_be_null;
use llvm_sys::core::{
    LLVMAddFunction, LLVMAddIncoming, LLVMAppendBasicBlockInContext, LLVMBuildBr, LLVMBuildCondBr,
    LLVMBuildPhi, LLVMBuildRet, LLVMConstNull, LLVMGetBasicBlockParent, LLVMGetInsertBlock,
    LLVMGetNamedFunction, LLVMGetParam, LLVMGetUndef, LLVMPositionBuilderAtEnd, LLVMSetLinkage,
};
use llvm_sys::prelude::{LLVMTypeRef, LLVMValueRef};
use llvm_sys::{LLVMIntPredicate, LLVMLinkage};
use std::ffi::CString;

/// The row the loop is on, and what emitting its values needs.
pub(crate) struct RowContext<'a> {
    pub ir: &'a Ir,
    pub column_types: &'a [DataType],
    /// How each of a row's fields holds its value (see `layout::fields`).
    pub fields: &'a [Field],
    /// Which field is each column's flag (see `layout::null_flags`).
    pub null_flags: &'a [Option<usize>],
    pub access: RowAccess,
    /// Where computing the row's values raises its errors.
    pub errors: &'a Errors,
    /// What `Slot(k)` reads: in a `STEP`, each slot's value before the row.
    pub slots: &'a [Emitted],
    /// In a function's body, its parameters, which `Parameter(i)` reads.
    pub parameters: &'a [Emitted],
    /// The bodies of the functions the values call that have one.
    pub bodies: &'a Bodies,
    /// The functions they call.
    pub functions: &'a Functions,
    /// The loop's `Arena`.
    pub arena: LLVMValueRef,
}

/// Where a row's fields are.
#[derive(Clone)]
pub(crate) enum RowAccess {
    /// In a `struct row`, at `row`.
    Struct { row_type: LLVMTypeRef, row: LLVMValueRef },
    /// In an array per field: `bases[f][i]`.
    Columns { bases: Vec<LLVMValueRef>, i: LLVMValueRef },
}

impl<'a> RowContext<'a> {
    /// The row at `access` of `query`'s, with no slots or parameters.
    pub(super) fn of(
        ir: &'a Ir,
        query: &'a Query<'a>,
        access: RowAccess,
        errors: &'a Errors,
        arena: LLVMValueRef,
    ) -> Self {
        RowContext {
            ir,
            column_types: query.types,
            fields: query.fields,
            null_flags: query.null_flags,
            access,
            errors,
            slots: &[],
            parameters: &[],
            bodies: query.bodies,
            functions: query.functions,
            arena,
        }
    }

    /// Emits the address of field `f`: `&row->f`, or `&f[i]`.
    pub unsafe fn address(&self, f: usize) -> LLVMValueRef {
        unsafe {
            match &self.access {
                RowAccess::Struct { row_type, row } => self.ir.struct_field(*row_type, *row, f),
                RowAccess::Columns { bases, i } => {
                    self.ir.gep(layout::field_type(self.ir, self.fields[f]), bases[f], *i)
                }
            }
        }
    }

    /// Emits the load of field `f`. Not for an inline `TEXT` or `BLOB`, which is read in place
    /// through `address`.
    pub unsafe fn load(&self, f: usize) -> LLVMValueRef {
        debug_assert!(!self.fields[f].is_inline_bytes(), "an inline TEXT or BLOB is read in place");
        unsafe { self.ir.load(layout::field_type(self.ir, self.fields[f]), self.address(f)) }
    }

    /// Emits whether column `c` is `NULL`, an `i1`; `None` if it isn't nullable.
    unsafe fn emit_null(&self, c: usize) -> Option<LLVMValueRef> {
        let flag = self.null_flags[c]?;
        Some(unsafe { self.ir.is_true(self.load(flag)) })
    }
}

/// A value, emitted for the row the loop is on.
#[derive(Clone, Copy)]
pub(crate) struct Emitted {
    /// As the `layout::field_type` of its type's `Field::of`. If it's `NULL`, some value of its
    /// type, which is computed with all the same.
    pub value: LLVMValueRef,
    /// Whether it's `NULL`, an `i1`; `None` if it can't be.
    pub null: Option<LLVMValueRef>,
}

impl Emitted {
    /// `value`, which can't be `NULL`.
    pub fn present(value: LLVMValueRef) -> Self {
        Emitted { value, null: None }
    }

    /// Its value, which can't be `NULL`.
    ///
    /// # Panics
    /// If it can.
    pub fn expect_present(self) -> LLVMValueRef {
        assert!(self.null.is_none(), "this value can't be NULL");
        self.value
    }
}

/// An argument of a call, emitted for the row the loop is on.
pub(crate) struct Argument<'a> {
    pub expr: &'a Expr,
    /// As `Emitted`'s.
    pub value: LLVMValueRef,
    pub null: Option<LLVMValueRef>,
}

impl Argument<'_> {
    /// Where a `TEXT` or `BLOB` one's bytes start, and how many they are.
    pub unsafe fn string(&self, ir: &Ir) -> (LLVMValueRef, LLVMValueRef) {
        unsafe { (ir.extract_value(self.value, 0), ir.extract_value(self.value, 1)) }
    }
}

/// A value, compiled: emitted for the row the loop is on.
pub(crate) trait Emit {
    /// Emits the value for `row`.
    unsafe fn emit(&self, row: &RowContext) -> Emitted;
}

impl Emit for Expr {
    unsafe fn emit(&self, row: &RowContext) -> Emitted {
        let ir = row.ir;
        unsafe {
            Emitted::present(match self {
                Expr::Input(Input::Column(c)) => {
                    let value = if row.fields[*c].is_inline_bytes() {
                        // It starts with its length, a `u32` (see `row::INLINE_LEN`).
                        let len = ir.load(ir.i32, row.address(*c));
                        let at = ir.const_i64(INLINE_LEN as u64);
                        let bytes = ir.gep(ir.i8, row.address(*c), at);
                        ir.string(bytes, ir.extend(len, ir.i64, false))
                    } else {
                        row.load(*c)
                    };
                    return Emitted { value, null: row.emit_null(*c) };
                }
                Expr::Input(Input::Slot(k)) => return row.slots[*k],
                Expr::Input(Input::Parameter(i)) => return row.parameters[*i],
                Expr::Input(Input::Key(_)) => {
                    unreachable!("a group's values are computed by eval")
                }
                Expr::Constant(Value::Text(text)) => emit_constant_bytes(ir, text.as_bytes()),
                Expr::Constant(Value::Blob(blob)) => emit_constant_bytes(ir, blob),
                Expr::Constant(value) => ir.constant(value.as_ref()),
                Expr::Null(data_type) => {
                    let value = LLVMConstNull(ir.type_of(*data_type));
                    return Emitted { value, null: Some(ir.const_int(ir.i1, 1)) };
                }
                Expr::Call { function, arguments, signature } => {
                    let arguments: Vec<Argument> = arguments
                        .iter()
                        .map(|expr| {
                            let Emitted { value, null } = expr.emit(row);
                            Argument { expr, value, null }
                        })
                        .collect();
                    return match row.bodies.get(function, signature) {
                        Some(body) => emit_call(row, function, signature, body, &arguments),
                        None => functions::native_of(function, signature)
                            .emit_nullable(row, signature, &arguments),
                    };
                }
            })
        }
    }
}

/// Emits the store of `exprs` for `row` into the struct they're written in: the `j`th value as the
/// field at `field(j)`, and whether it's `NULL` as the field `null_flags` says, if it can be.
pub(super) unsafe fn emit_store(
    row: &RowContext,
    exprs: &[Expr],
    null_flags: &[Option<usize>],
    field: impl Fn(usize) -> LLVMValueRef,
) {
    let ir = row.ir;
    for (j, (expr, flag)) in exprs.iter().zip(null_flags).enumerate() {
        unsafe {
            let Emitted { value, null } = expr.emit(row);
            ir.store(value, field(j));
            if let Some(flag) = *flag {
                let null = null.unwrap_or(ir.const_int(ir.i1, 0));
                ir.store(ir.extend(null, ir.i8, false), field(flag));
            }
        }
    }
}

/// Emits a constant `TEXT` or `BLOB` of `bytes`.
unsafe fn emit_constant_bytes(ir: &Ir, bytes: &[u8]) -> LLVMValueRef {
    unsafe { ir.string(ir.constant_bytes(bytes), ir.const_i64(bytes.len() as u64)) }
}

/// Emits a computed TEXT or BLOB of at most `max` bytes: `write(dest)` emits the bytes and returns
/// how many it wrote. Past the arena's limits, it raises `TooLarge` and is an empty string, as it
/// is where `row.errors` ignores errors: a `NULL` one takes no room.
pub(crate) unsafe fn emit_computed(
    row: &RowContext,
    max: LLVMValueRef,
    write: impl FnOnce(LLVMValueRef) -> LLVMValueRef,
) -> LLVMValueRef {
    let ir = row.ir;
    unsafe {
        let reserve = arena::arena_reserve as unsafe extern "C" fn(*mut Arena, u64) -> *mut u8;
        let params = [ir.pointer, ir.i64];
        let ignored = row.errors.ignored;
        let max = ignored.map_or(max, |null| ir.select(null, ir.const_i64(0), max));
        let dest = ir.call_native(reserve as usize, ir.pointer, &params, &[row.arena, max]);
        let over = ir.icmp(LLVMIntPredicate::LLVMIntEQ, dest, LLVMConstNull(ir.pointer));
        row.errors.raise(ir, EvaluationError::TooLarge, over);
        let empty = ignored.map_or(over, |null| ir.or(over, null));

        let reserved = LLVMGetInsertBlock(ir.builder);
        let function = LLVMGetBasicBlockParent(reserved);
        let writing = LLVMAppendBasicBlockInContext(ir.context, function, c"write".as_ptr());
        let computed = LLVMAppendBasicBlockInContext(ir.context, function, c"computed".as_ptr());
        LLVMBuildCondBr(ir.builder, empty, computed, writing);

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
/// The body is emitted once per module for each choice of which arguments can be `NULL`, as an
/// internal function, which LLVM inlines where it pays. It takes the arguments, whether each that
/// can be `NULL` is, where to raise errors, and the arena; and returns its value, or that and
/// whether it's `NULL`, if it can be.
unsafe fn emit_call(
    row: &RowContext,
    function: &str,
    signature: &Signature,
    body: &Expr,
    arguments: &[Argument],
) -> Emitted {
    let ir = row.ir;
    let nulls: Vec<bool> = arguments.iter().map(|argument| argument.null.is_some()).collect();
    let can_be_null = call_can_be_null(function, signature, &nulls, row.functions);
    unsafe {
        let parameters: Vec<LLVMTypeRef> = signature
            .parameters
            .iter()
            .map(|p| ir.type_of(p.data_type))
            .chain(nulls.iter().filter(|&&null| null).map(|_| ir.i1))
            .chain([ir.pointer, ir.pointer])
            .collect();
        let value_type = ir.type_of(signature.result);
        let result_type =
            if can_be_null { ir.struct_type(&[value_type, ir.i1]) } else { value_type };
        let function_type = ir.function_type(result_type, &parameters);
        let name = CString::new(format!("{function}{signature:?}{nulls:?}"));
        let name = name.expect("a name has no NUL");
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
            let count = u32::try_from(parameters.len()).expect("a function has few parameters");
            let given: Vec<LLVMValueRef> = (0..count).map(|i| LLVMGetParam(callee, i)).collect();
            let (values, rest) = given.split_at(nulls.len());
            let (flags, rest) = rest.split_at(rest.len() - 2);
            let mut flags = flags.iter().copied();
            let parameters: Vec<Emitted> = values
                .iter()
                .zip(&nulls)
                .map(|(&value, &null)| Emitted {
                    value,
                    null: if null { flags.next() } else { None },
                })
                .collect();
            let errors = Errors { flags: rest[0], ignored: None };
            let in_body = RowContext {
                access: row.access.clone(),
                errors: &errors,
                slots: &[],
                parameters: &parameters,
                arena: rest[1],
                ..*row
            };
            let result = body.emit(&in_body);
            LLVMBuildRet(
                ir.builder,
                if can_be_null {
                    let null = result.null.unwrap_or(ir.const_int(ir.i1, 0));
                    let with_value = ir.insert_value(LLVMGetUndef(result_type), result.value, 0);
                    ir.insert_value(with_value, null, 1)
                } else {
                    result.expect_present()
                },
            );
            LLVMPositionBuilderAtEnd(ir.builder, calling);
        }
        let mut given: Vec<LLVMValueRef> =
            arguments.iter().map(|argument| argument.value).collect();
        given.extend(arguments.iter().filter_map(|argument| argument.null));
        given.extend([row.errors.flags, row.arena]);
        let result = ir.call(function_type, callee, &given);
        if can_be_null {
            Emitted { value: ir.extract_value(result, 0), null: Some(ir.extract_value(result, 1)) }
        } else {
            Emitted::present(result)
        }
    }
}

/// The type of each of `exprs`.
pub(super) fn value_types(exprs: &[Expr], column_types: &[DataType]) -> Vec<DataType> {
    exprs.iter().map(|expr| column_type(expr, column_types)).collect()
}

/// The type of `expr`, a row's value, of columns of `types`.
#[must_use]
pub fn column_type(expr: &Expr, types: &[DataType]) -> DataType {
    match expr {
        Expr::Constant(value) => value.data_type(),
        Expr::Null(data_type) => *data_type,
        Expr::Call { signature, .. } => signature.result,
        Expr::Input(Input::Column(c)) => types[*c],
        Expr::Input(_) => unreachable!("only a row's value is typed by its columns"),
    }
}

/// Marks in `read` the fields `expr` is computed from: its columns', and their flags, as
/// `null_flags` says.
pub(super) fn mark_fields(expr: &Expr, null_flags: &[Option<usize>], read: &mut [bool]) {
    match expr {
        Expr::Call { arguments, .. } => {
            for argument in arguments {
                mark_fields(argument, null_flags, read);
            }
        }
        Expr::Input(Input::Column(c)) => {
            read[*c] = true;
            if let Some(flag) = null_flags[*c] {
                read[flag] = true;
            }
        }
        Expr::Constant(_) | Expr::Null(_) | Expr::Input(_) => {}
    }
}

/// Bits of the loop's error flags.
const OUT_OF_RANGE: u64 = 1;
const DIVISION_BY_ZERO: u64 = 2;
const TOO_LARGE: u64 = 4;
const NOT_WHOLE: u64 = 8;
const NO_WIDTH: u64 = 16;

/// Marks what the loop returns as error flags, not a row count; no batch has this many rows.
const FAILED: u64 = 1 << 63;

/// `error`'s flag.
fn flag(error: EvaluationError) -> u64 {
    match error {
        EvaluationError::OutOfRange => OUT_OF_RANGE,
        EvaluationError::DivisionByZero => DIVISION_BY_ZERO,
        EvaluationError::TooLarge => TOO_LARGE,
        EvaluationError::NotWhole => NOT_WHOLE,
        EvaluationError::NoWidth => NO_WIDTH,
        EvaluationError::NotADate | EvaluationError::NotAUuid | EvaluationError::FrameTooLong => {
            unreachable!("the loop doesn't compute a date, a UUID or a frame")
        }
    }
}

/// The batch's error flags so far, in a local that LLVM keeps in a register. In a function's body,
/// the caller's local, which it's handed.
pub(crate) struct Errors {
    flags: LLVMValueRef,
    /// Where it's true, an `i1`, errors aren't raised.
    ignored: Option<LLVMValueRef>,
}

impl Errors {
    /// Emits the local, with no error yet. For the loop's entry block.
    pub unsafe fn new(ir: &Ir) -> Self {
        unsafe {
            let flags = ir.alloca(ir.i64, c"errors");
            ir.store_local(ir.const_i64(0), flags);
            Errors { flags, ignored: None }
        }
    }

    /// These, but ignoring any raised where `null`, an `i1`: for computing a value that's `NULL`
    /// there.
    pub fn unless(&self, null: LLVMValueRef) -> Self {
        Errors { flags: self.flags, ignored: Some(null) }
    }

    /// Emits `if (failed && !ignored) errors |= error`, for the `i1` `failed`.
    pub unsafe fn raise(&self, ir: &Ir, error: EvaluationError, failed: LLVMValueRef) {
        unsafe {
            let failed = self.ignored.map_or(failed, |ignored| ir.and(failed, ir.not(ignored)));
            let raised = ir.select(failed, ir.const_i64(flag(error)), ir.const_i64(0));
            let flags = ir.load_local(ir.i64, self.flags);
            ir.store_local(ir.or(flags, raised), self.flags);
        }
    }

    /// Emits `errors = 0`.
    pub unsafe fn clear(&self, ir: &Ir) {
        unsafe { ir.store_local(ir.const_i64(0), self.flags) };
    }

    /// Emits `if (!ignored) errors |= other`, for the `i1` `ignored`.
    pub unsafe fn add(&self, ir: &Ir, other: &Errors, ignored: LLVMValueRef) {
        unsafe {
            let added = ir.load_local(ir.i64, other.flags);
            let added = ir.select(ignored, ir.const_i64(0), added);
            let flags = ir.load_local(ir.i64, self.flags);
            ir.store_local(ir.or(flags, added), self.flags);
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
/// The first of these that computing the batch's values raised.
pub(super) fn passed(result: u64) -> Result<usize, EvaluationError> {
    if result & FAILED == 0 {
        Ok(usize::try_from(result).expect("at most a batch's rows pass"))
    } else if result & DIVISION_BY_ZERO != 0 {
        Err(EvaluationError::DivisionByZero)
    } else if result & TOO_LARGE != 0 {
        Err(EvaluationError::TooLarge)
    } else if result & NO_WIDTH != 0 {
        Err(EvaluationError::NoWidth)
    } else if result & NOT_WHOLE != 0 {
        Err(EvaluationError::NotWhole)
    } else {
        Err(EvaluationError::OutOfRange)
    }
}

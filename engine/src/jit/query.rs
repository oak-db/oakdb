//! The loop a query compiles to. It goes over pointers to `struct row`, whose fields are the source's,
//! so a batch can pick rows from wherever they sit, in any order. For rows, `out` is an array of
//! `struct out`, one field per output value, then a flag for each that can be `NULL`:
//!
//! ```text
//! u64 query(const struct row *const *rows, u64 len, struct out *restrict out, arena) {
//!     u64 k = 0;
//!     for (u64 i = 0; i < len; i++) {
//!         if (!filter(rows[i]))
//!             continue;
//!         for each output value v, as output field j:
//!             out[k].j = v(rows[i]);
//!         k++;
//!     }
//!     return k;
//! }
//! ```
//!
//! If a value fails, it returns the errors instead (see `expr::passed`).
//!
//! For aggregates of all the rows, `out` is one struct of accumulators, which the loop works on in
//! locals and stores back once:
//!
//! ```text
//!     struct state acc = *out;
//!     ... for each row that passes: update each field of acc ...
//!     *out = acc;
//! ```
//!
//! For groups, `out` is the groups, and the accumulators are those of the row's group, updated where
//! they are:
//!
//! ```text
//!     struct key key = { v(rows[i]) for each key value v, then a flag for each that can be NULL };
//!     struct state *acc = group(out, &key);
//!     ... update each field of *acc ...
//! ```
//!
//! If the source's `input` is `None`, it's the same loop over a run of rows held as columns, where
//! field `f` of row `i` is `f[i]`:
//!
//! ```text
//! u64 query(const void *const *columns, u64 len, struct out *restrict out, arena) {
//!     const u8 *deleted = columns[0];
//!     const f_type *f = columns[1 + f's index];
//!     ...
//!         if (deleted[i] || !filter(row i))
//!             continue;
//! ```

use super::aggregate;
use super::arena::Arena;
use super::expr::{Emit, emit_store, value_types};
use super::expr::{Emitted, Errors, RowAccess, RowContext};
use super::groups;
use super::ir::Ir;
use super::machine::TargetMachine;
use super::machine::take_message;
use super::rolling;
use super::structs;
use super::{Expr, Output, Query, Slot, Source};
use language::types::DataType;
use llvm_sys::LLVMIntPredicate;
use llvm_sys::analysis::{LLVMVerifierFailureAction, LLVMVerifyModule};
use llvm_sys::core::{
    LLVMAddFunction, LLVMAddIncoming, LLVMAppendBasicBlockInContext, LLVMBuildBr, LLVMBuildCondBr,
    LLVMBuildPhi, LLVMBuildRet, LLVMGetInsertBlock, LLVMGetParam, LLVMPositionBuilderAtEnd,
};
use llvm_sys::prelude::{
    LLVMBasicBlockRef, LLVMContextRef, LLVMModuleRef, LLVMTypeRef, LLVMValueRef,
};
use std::ffi::CStr;
use std::ptr;
use storage::layout::{Field, Layout, RowFields};

/// The compiled loop, as `build` emits it: over `input`, which is what `Batch` lists for the query's
/// kind of batch.
pub(super) type QueryFn =
    unsafe extern "C" fn(input: *const *const u8, len: u64, out: *mut u8, arena: *mut Arena) -> u64;

/// The compiled merge of two groups' accumulators, as `aggregate::emit_merge` emits it. Returns the
/// errors, if there are any, as the loop does.
pub(super) type MergeFn =
    unsafe extern "C" fn(left: *mut u8, right: *const u8, arena: *mut Arena) -> u64;

/// The names `build` gives the functions.
pub(super) const QUERY_SYMBOL: &CStr = c"query";
pub(super) const MERGE_SYMBOL: &CStr = c"merge";

/// The layouts of what the loop writes: `out`, and for groups the key.
pub(super) struct Layouts {
    /// The fields of `out`'s struct; for groups, of a group's accumulators.
    pub output: Layout,
    /// For groups, the fields of the key the loop hands `groups::group`.
    pub key: Option<Layout>,
    /// Whether there's a `MERGE_SYMBOL`.
    pub merges: bool,
}

/// Emits `query` into `module`, optimised for `machine`: the loop as `QUERY_SYMBOL`, or for
/// `Output::Rolling` the functions of `rolling`, and `MERGE_SYMBOL` if each aggregate has a `MERGE`.
/// Returns where they put what they write.
///
/// # Errors
/// If `module` lays out `struct row` unlike `query.source.input`, the generator built invalid IR, or
/// LLVM fails to optimise it.
pub(super) unsafe fn build(
    machine: &TargetMachine,
    context: LLVMContextRef,
    module: LLVMModuleRef,
    query: &Query,
) -> Result<Layouts, String> {
    unsafe {
        machine.configure(module);
        let ir = Ir::new(context, module);
        let source = &query.source;
        let row_type = structs::struct_type(&ir, source.fields.all.iter().copied());
        // The loop reads rows where `source.input` says they are.
        if source.input.is_some_and(|input| structs::layout_of(module, row_type) != *input) {
            return Err("the rows are laid out unlike the compiled query reads them".to_string());
        }
        let layouts = match query.output {
            Output::Rows(values) => {
                let out_type = values_type(&ir, source, values);
                emit_loop(&ir, source, row_type, &Target::Rows { values, out_type });
                Layouts { output: structs::layout_of(module, out_type), key: None, merges: false }
            }
            Output::Aggregates { keys, slots } => {
                let state_type = aggregate::state_type(&ir, slots, source.fields);
                let key_type = (!keys.is_empty()).then(|| values_type(&ir, source, keys));
                let target = match key_type {
                    None => Target::OneGroup { slots, state_type },
                    Some(key_type) => Target::Groups { keys, key_type, slots, state_type },
                };
                emit_loop(&ir, source, row_type, &target);
                Layouts {
                    output: structs::layout_of(module, state_type),
                    key: key_type.map(|key_type| structs::layout_of(module, key_type)),
                    merges: aggregate::emit_merge(&ir, source, slots, state_type),
                }
            }
            Output::Rolling { slots, values } => {
                let state_type = aggregate::state_type(&ir, slots, source.fields);
                rolling::emit(&ir, source, slots, values, state_type);
                Layouts {
                    output: structs::layout_of(module, state_type),
                    key: None,
                    merges: aggregate::emit_merge(&ir, source, slots, state_type),
                }
            }
        };
        verify(module)?;
        machine.optimise(module)?;
        Ok(layouts)
    }
}

/// What the loop does with the rows that pass, and the structs it writes.
enum Target<'a> {
    /// Writes `values` out, as a row each.
    Rows { values: &'a [Expr], out_type: LLVMTypeRef },
    /// Updates the one state there is.
    OneGroup { slots: &'a [Slot], state_type: LLVMTypeRef },
    /// Updates the state of the row's group, which `group` finds by its key.
    Groups { keys: &'a [Expr], key_type: LLVMTypeRef, slots: &'a [Slot], state_type: LLVMTypeRef },
}

/// Emits the loop over `source`'s rows, of `row_type`, as the function `QUERY_SYMBOL`.
unsafe fn emit_loop(ir: &Ir, source: &Source, row_type: LLVMTypeRef, target: &Target) {
    unsafe {
        let function_type = ir.function_type(ir.i64, &[ir.pointer, ir.i64, ir.pointer, ir.pointer]);
        let function = LLVMAddFunction(ir.module, QUERY_SYMBOL.as_ptr(), function_type);
        // `out` never overlaps the input, so mark it `noalias`: LLVM then doesn't load values again
        // after a store to it. Not for groups, whose accumulators come from `group`.
        if !matches!(target, Target::Groups { .. }) {
            ir.add_attribute(function, 3, c"noalias");
        }
        ir.add_attribute(function, 4, c"noalias");
        let (pointers, len, out) =
            (LLVMGetParam(function, 0), LLVMGetParam(function, 1), LLVMGetParam(function, 2));
        let arena = LLVMGetParam(function, 3);

        let block =
            |name: &CStr| LLVMAppendBasicBlockInContext(ir.context, function, name.as_ptr());
        let (entry, body, pass, next, exit) =
            (block(c"entry"), block(c"body"), block(c"pass"), block(c"next"), block(c"exit"));

        // entry: copy the accumulators into locals, which LLVM keeps in registers, and find the
        // columns; then skip the loop for an empty batch.
        LLVMPositionBuilderAtEnd(ir.builder, entry);
        let (mut locals, mut key) = (Vec::new(), None);
        match target {
            Target::Rows { .. } => {}
            Target::OneGroup { slots, state_type } => {
                locals = emit_locals(ir, slots, source.fields, *state_type, out);
            }
            Target::Groups { key_type, .. } => key = Some(ir.alloca(*key_type, c"key")),
        }
        // The filter also runs on deleted rows, whose errors don't count, so it has its own.
        let (errors, filter_errors) = (Errors::new(ir), Errors::new(ir));
        let columns = source.input.is_none().then(|| {
            let pointer = |n: usize| emit_pointer_at(ir, pointers, ir.const_i64(n as u64));
            (pointer(0), (0..source.fields.all.len()).map(|f| pointer(1 + f)).collect::<Vec<_>>())
        });
        let is_empty = ir.icmp(LLVMIntPredicate::LLVMIntEQ, len, ir.const_i64(0));
        LLVMBuildCondBr(ir.builder, is_empty, exit, body);

        // body: row `i`, with `k` rows written so far; test the filter.
        LLVMPositionBuilderAtEnd(ir.builder, body);
        let i = LLVMBuildPhi(ir.builder, ir.i64, c"i".as_ptr());
        let k = LLVMBuildPhi(ir.builder, ir.i64, c"k".as_ptr());
        let (access, is_deleted) = emit_row(ir, row_type, pointers, columns, i);
        let row = RowContext::of(ir, source, access, &errors, arena);
        let selected = match source.filter {
            None => ir.const_int(ir.i1, 1),
            // Only a row it's true of, not `NULL`.
            Some(filter) => {
                filter_errors.clear(ir);
                let tested =
                    RowContext { errors: &filter_errors, access: row.access.clone(), ..row };
                let Emitted { value, null } = filter.emit(&tested);
                let ignored = is_deleted.unwrap_or(ir.const_int(ir.i1, 0));
                errors.add(ir, &filter_errors, ignored);
                let is_true = ir.is_true(value);
                null.map_or(is_true, |null| ir.and(is_true, ir.not(null)))
            }
        };
        let keep = match is_deleted {
            None => selected,
            Some(is_deleted) => ir.and(selected, ir.not(is_deleted)),
        };
        // The filter may branch, so it can end in a later block than `body`.
        let tested = LLVMGetInsertBlock(ir.builder);
        LLVMBuildCondBr(ir.builder, keep, pass, next);

        // pass: copy the projected fields to `out[k]`, or update the accumulators: the locals, or
        // those of the row's group.
        LLVMPositionBuilderAtEnd(ir.builder, pass);
        match target {
            Target::Rows { values, out_type } => {
                let flags = source.output_flags(values);
                emit_store(&row, values, &flags, |f| ir.field(*out_type, out, k, f));
            }
            Target::OneGroup { slots, .. } => aggregate::emit_update(&row, slots, &locals),
            Target::Groups { keys, key_type, slots, state_type } => {
                let key = key.expect("the entry block has one for groups");
                let flags = source.output_flags(keys);
                emit_store(&row, keys, &flags, |f| ir.struct_field(*key_type, key, f));
                groups::emit_update(&row, out, key, *state_type, slots);
            }
        }
        // Updating aggregates branches, so the row may pass from a later block than `pass`.
        let passed_from = LLVMGetInsertBlock(ir.builder);
        let k_passed = ir.add(k, ir.const_i64(1));
        LLVMBuildBr(ir.builder, next);

        // next: advance to row `i + 1`, or stop after the last row.
        LLVMPositionBuilderAtEnd(ir.builder, next);
        let k_next = LLVMBuildPhi(ir.builder, ir.i64, c"".as_ptr());
        add_incoming(k_next, [(k, tested), (k_passed, passed_from)]);
        let i_next = ir.add(i, ir.const_i64(1));
        let done = ir.icmp(LLVMIntPredicate::LLVMIntEQ, i_next, len);
        LLVMBuildCondBr(ir.builder, done, exit, body);
        add_incoming(i, [(ir.const_i64(0), entry), (i_next, next)]);
        add_incoming(k, [(ir.const_i64(0), entry), (k_next, next)]);

        // exit: store the accumulators back; return the number of rows that passed, or the errors.
        LLVMPositionBuilderAtEnd(ir.builder, exit);
        let passed = LLVMBuildPhi(ir.builder, ir.i64, c"".as_ptr());
        add_incoming(passed, [(ir.const_i64(0), entry), (k_next, next)]);
        if let Target::OneGroup { state_type, .. } = target {
            for (j, &(local, ty)) in locals.iter().enumerate() {
                ir.store(ir.load_local(ty, local), ir.struct_field(*state_type, out, j));
            }
        }
        LLVMBuildRet(ir.builder, errors.result(ir, passed));
    }
}

/// Emits a local for each field of `slots`' state, over rows of `columns`, holding its
/// field of the struct of `state_type` at `out`, and its type. For the entry block.
unsafe fn emit_locals(
    ir: &Ir,
    slots: &[Slot],
    columns: &RowFields,
    state_type: LLVMTypeRef,
    out: LLVMValueRef,
) -> Vec<(LLVMValueRef, LLVMTypeRef)> {
    let types = unsafe { aggregate::field_types(ir, slots, columns) };
    let locals = types.into_iter().enumerate().map(|(j, ty)| unsafe {
        let local = ir.alloca(ty, c"");
        ir.store_local(ir.load(ty, ir.struct_field(state_type, out, j)), local);
        (local, ty)
    });
    locals.collect()
}

/// Emits where row `i`'s fields are: `rows[i]`, a `row_type` that `pointers` lists, or for a run of
/// `columns`, at `i` in each, unless it's deleted, which the `i1` returned with it says.
unsafe fn emit_row(
    ir: &Ir,
    row_type: LLVMTypeRef,
    pointers: LLVMValueRef,
    columns: Option<(LLVMValueRef, Vec<LLVMValueRef>)>,
    i: LLVMValueRef,
) -> (RowAccess, Option<LLVMValueRef>) {
    unsafe {
        match columns {
            // `rows[i]->c`
            None => (RowAccess::Struct { row_type, row: emit_pointer_at(ir, pointers, i) }, None),
            // `c[i]`, unless `deleted[i]`
            Some((deleted, bases)) => {
                let is_deleted = ir.is_true(ir.load(ir.i8, ir.gep(ir.i8, deleted, i)));
                (RowAccess::Columns { bases, i }, Some(is_deleted))
            }
        }
    }
}

/// Emits the load of `pointers[i]`.
pub(super) unsafe fn emit_pointer_at(
    ir: &Ir,
    pointers: LLVMValueRef,
    i: LLVMValueRef,
) -> LLVMValueRef {
    unsafe { ir.load(ir.pointer, ir.gep(ir.pointer, pointers, i)) }
}

/// Catches IR the generator built wrong as an error, before LLVM compiles it.
unsafe fn verify(module: LLVMModuleRef) -> Result<(), String> {
    let mut message = ptr::null_mut();
    unsafe {
        let broken = LLVMVerifyModule(
            module,
            LLVMVerifierFailureAction::LLVMReturnStatusAction,
            &raw mut message,
        );
        let text = take_message(message);
        if broken == 0 { Ok(()) } else { Err(format!("invalid IR: {text}")) }
    }
}

/// Adds the two incoming `(value, block)` pairs to `phi`.
unsafe fn add_incoming(phi: LLVMValueRef, incoming: [(LLVMValueRef, LLVMBasicBlockRef); 2]) {
    let [(a, a_block), (b, b_block)] = incoming;
    let (mut values, mut blocks) = ([a, b], [a_block, b_block]);
    unsafe { LLVMAddIncoming(phi, values.as_mut_ptr(), blocks.as_mut_ptr(), 2) };
}

/// The struct `values`, of `source`'s rows, are written in: a field for each, then a flag for each
/// that can be `NULL`.
unsafe fn values_type(ir: &Ir, source: &Source, values: &[Expr]) -> LLVMTypeRef {
    let flags = source.output_flags(values).into_iter().flatten().map(|_| DataType::Bool);
    let types = value_types(values, source.fields).into_iter().chain(flags);
    unsafe { structs::struct_type(ir, types.map(Field::of)) }
}

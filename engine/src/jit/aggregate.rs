//! The aggregates the loop keeps: each slot's accumulator, how a row updates it, and its result.
//! The accumulators sit in one struct, after a `seen` byte that's 0 until the first row, kept
//! across batches. A quantile's accumulator owns a `Vec<f64>`, which `release` frees.
//!
//! A kept slot (see `jit::Kept`) is its own value, updated in two branches:
//!
//! ```text
//! if (!seen) {
//!     each kept slot = its START, of the row;
//!     seen = 1;
//! } else {
//!     each kept slot = its STEP, of the row and every slot's value before it;
//! }
//! each native slot: its own update;
//! ```
//!
//! A branch, not a select: a `STEP` may fail on the first row, as dividing by `count() - 1`.
//!
//! Two groups' states merge into one with each kept slot's `MERGE`, compiled too (see
//! `emit_merge`), and each quantile's values one after the other.

use super::expr::{self, Emit, Errors, RowAccess, RowContext};
use super::ir::Ir;
use super::layout::{self, Field, Layout};
use super::query::MERGE_SYMBOL;
use crate::functions::{AggregateFunction, emit_cast, quantile_q};
use crate::jit::{Expr, Query, Slot};
use crate::row::{DataType, Value};
use llvm_sys::LLVMIntPredicate;
use llvm_sys::core::{
    LLVMAddFunction, LLVMAppendBasicBlockInContext, LLVMBuildBr, LLVMBuildCondBr, LLVMBuildRet,
    LLVMGetBasicBlockParent, LLVMGetInsertBlock, LLVMGetParam, LLVMPositionBuilderAtEnd,
};
use llvm_sys::prelude::{LLVMTypeRef, LLVMValueRef};

/// How a slot accumulates, by its aggregate and its arguments' types.
#[derive(Clone)]
pub(super) enum Accumulator {
    /// The slot's own value, a field of its type, and its value over no rows (see `jit::Kept`).
    Kept { data_type: DataType, empty: Option<Value> },
    /// Every row's value, of numbers of the type, as a double, to find the `q` quantile of once the
    /// group is done: a pointer to a `Vec<f64>` of them, null until the first (see `push_value`).
    Quantile { number_type: DataType, q: f64 },
}

impl Accumulator {
    /// How `slot` accumulates over columns of `column_types`.
    pub(super) fn of(slot: &Slot, column_types: &[DataType]) -> Self {
        let aggregate = &slot.aggregate;
        if let Some(kept) = &slot.kept {
            let empty = kept.empty.as_ref().map(|empty| match empty {
                Expr::Constant(value) => value.clone(),
                _ => unreachable!("an EMPTY is computed before it's compiled"),
            });
            return Accumulator::Kept { data_type: aggregate.signature.result, empty };
        }
        let number_type = expr::column_type(&aggregate.arguments[0], column_types);
        match AggregateFunction::of(aggregate) {
            AggregateFunction::Quantile => {
                Accumulator::Quantile { number_type, q: quantile_q(&aggregate.arguments) }
            }
        }
    }
}

/// The LLVM type of each field of `slots`' state, over columns of `column_types`: the `seen` byte,
/// then each slot's accumulator.
pub(super) unsafe fn field_types(
    ir: &Ir,
    slots: &[Slot],
    column_types: &[DataType],
) -> Vec<LLVMTypeRef> {
    let accumulators = slots.iter().map(|slot| match Accumulator::of(slot, column_types) {
        Accumulator::Kept { data_type, .. } => unsafe {
            layout::field_type(ir, Field::of(data_type))
        },
        Accumulator::Quantile { .. } => ir.pointer,
    });
    [ir.i8].into_iter().chain(accumulators).collect()
}

/// The struct of `slots`' state (see `field_types`).
pub(super) unsafe fn state_type(ir: &Ir, slots: &[Slot], column_types: &[DataType]) -> LLVMTypeRef {
    unsafe { ir.struct_type(&field_types(ir, slots, column_types)) }
}

/// Emits the update of `slots` with the current row, `row`. `fields` are where the state's fields
/// are, with their types, as `field_types`: the `seen` byte, then each slot's accumulator.
pub(super) unsafe fn emit_update(
    row: &RowContext,
    slots: &[Slot],
    fields: &[(LLVMValueRef, LLVMTypeRef)],
) {
    let ir = row.ir;
    let (seen, accumulators) = (fields[0].0, &fields[1..]);
    unsafe {
        let function = LLVMGetBasicBlockParent(LLVMGetInsertBlock(ir.builder));
        let block = |name: &std::ffi::CStr| {
            LLVMAppendBasicBlockInContext(ir.context, function, name.as_ptr())
        };
        let (first, later, kept) = (block(c"first"), block(c"later"), block(c"kept"));
        let is_first =
            ir.icmp(LLVMIntPredicate::LLVMIntEQ, ir.load(ir.i8, seen), ir.const_int(ir.i8, 0));
        LLVMBuildCondBr(ir.builder, is_first, first, later);

        // first: each kept slot starts, from the row alone.
        LLVMPositionBuilderAtEnd(ir.builder, first);
        for (slot, &(field, _)) in slots.iter().zip(accumulators) {
            if let Some(kept) = &slot.kept {
                ir.store(kept.start.emit(row).expect_present(), field);
            }
        }
        ir.store(ir.const_int(ir.i8, 1), seen);
        LLVMBuildBr(ir.builder, kept);

        // later: each kept slot steps, every step reading the values before the row.
        LLVMPositionBuilderAtEnd(ir.builder, later);
        let before: Vec<LLVMValueRef> =
            accumulators.iter().map(|&(field, ty)| ir.load(ty, field)).collect();
        let step_row = RowContext { slots: &before, access: row.access.clone(), ..*row };
        let after: Vec<Option<LLVMValueRef>> = slots
            .iter()
            .map(|slot| slot.kept.as_ref().map(|kept| kept.step.emit(&step_row).expect_present()))
            .collect();
        for (value, &(field, _)) in after.into_iter().zip(accumulators) {
            if let Some(value) = value {
                ir.store(value, field);
            }
        }
        LLVMBuildBr(ir.builder, kept);

        // kept: each native slot updates, on every row.
        LLVMPositionBuilderAtEnd(ir.builder, kept);
        for (slot, &(field, ty)) in slots.iter().zip(accumulators) {
            let accumulator = Accumulator::of(slot, row.column_types);
            if !matches!(accumulator, Accumulator::Kept { .. }) {
                let updated = emit_native(row, slot, &accumulator, ir.load(ty, field));
                ir.store(updated, field);
            }
        }
    }
}

/// Emits a native slot's update of its accumulator, the value `value`, with the current row.
/// Returns the updated accumulator.
unsafe fn emit_native(
    row: &RowContext,
    slot: &Slot,
    accumulator: &Accumulator,
    value: LLVMValueRef,
) -> LLVMValueRef {
    let ir = row.ir;
    unsafe {
        let argument = slot.aggregate.arguments[0].emit(row).expect_present();
        match *accumulator {
            Accumulator::Quantile { number_type, .. } => {
                let push = push_value as unsafe extern "C" fn(*mut Vec<f64>, f64) -> *mut Vec<f64>;
                let x = emit_cast(ir, row.errors, number_type, DataType::F64, argument);
                ir.call_native(push as usize, ir.pointer, &[ir.pointer, ir.double], &[value, x])
            }
            Accumulator::Kept { .. } => unreachable!("a kept slot steps in its own branch"),
        }
    }
}

/// Emits the function `MERGE_SYMBOL`, which updates the state `left`, of `slots`, to what it would
/// be had it gone on to the rows of `right`. Both have seen rows. It leaves native slots alone.
/// Returns whether it did: not if a kept slot has no `MERGE`.
///
/// ```text
/// u64 merge(struct state *left, const struct state *right, arena) {
///     each kept slot of *left = its MERGE, of every slot's value in both before it;
/// }
/// ```
pub(super) unsafe fn emit_merge(
    ir: &Ir,
    query: &Query,
    slots: &[Slot],
    state_type: LLVMTypeRef,
) -> bool {
    if slots.iter().any(|slot| slot.kept.as_ref().is_some_and(|kept| kept.merge.is_none())) {
        return false;
    }
    unsafe {
        let function_type = ir.function_type(ir.i64, &[ir.pointer, ir.pointer, ir.pointer]);
        let function = LLVMAddFunction(ir.module, MERGE_SYMBOL.as_ptr(), function_type);
        let (left, right) = (LLVMGetParam(function, 0), LLVMGetParam(function, 1));
        let entry = LLVMAppendBasicBlockInContext(ir.context, function, c"entry".as_ptr());
        LLVMPositionBuilderAtEnd(ir.builder, entry);
        let errors = Errors::new(ir);

        // `Slot(2 * k)` is the left's slot `k`, and `Slot(2 * k + 1)` the right's.
        let types = &field_types(ir, slots, query.types)[1..];
        let field = |state, k| ir.struct_field(state_type, state, 1 + k);
        let mut before = Vec::with_capacity(2 * slots.len());
        for (k, &ty) in types.iter().enumerate() {
            before.extend([ir.load(ty, field(left, k)), ir.load(ty, field(right, k))]);
        }
        let context = RowContext {
            ir,
            column_types: query.types,
            fields: query.fields,
            null_flags: query.null_flags,
            // A `MERGE` reads no row.
            access: RowAccess::Columns { bases: Vec::new(), i: ir.const_i64(0) },
            errors: &errors,
            slots: &before,
            parameters: &[],
            bodies: query.bodies,
            functions: query.functions,
            arena: LLVMGetParam(function, 2),
        };
        for (k, slot) in slots.iter().enumerate() {
            if let Some(merge) = slot.kept.as_ref().and_then(|kept| kept.merge.as_ref()) {
                ir.store(merge.emit(&context).expect_present(), field(left, k));
            }
        }
        LLVMBuildRet(ir.builder, errors.result(ir, ir.const_i64(0)));
    }
    true
}

/// Moves each quantile's values in `right` to the end of `left`'s, which leaves `right` with
/// none. Both are states laid out as `layout`, of a group that has rows.
///
/// # Safety
/// As `release`, for both.
pub(super) unsafe fn append_values(
    accumulators: &[Accumulator],
    layout: &Layout,
    left: &mut [u8],
    right: &mut [u8],
) {
    for (accumulator, &offset) in accumulators.iter().zip(&layout.offsets[1..]) {
        if let Accumulator::Quantile { .. } = accumulator {
            // SAFETY: a group with a row has values (see `push_value`), and nothing else uses them.
            unsafe {
                let (left, right) =
                    (quantile_values(&left[offset..]), quantile_values(&right[offset..]));
                (*left).append(&mut *right);
            }
        }
    }
}

/// Pushes `x` onto `values` and returns it; if `values` is null, makes a new list. The compiled loop
/// calls it at its address in this process.
///
/// # Safety
/// `values` must be null, or what an earlier call returned for the same accumulator that hasn't
/// been released since.
unsafe extern "C" fn push_value(values: *mut Vec<f64>, x: f64) -> *mut Vec<f64> {
    if values.is_null() {
        return Box::into_raw(Box::new(vec![x]));
    }
    // SAFETY: the caller vouches for it.
    unsafe { (*values).push(x) };
    values
}

/// Frees each quantile's values in `state`, laid out as `layout`, and sets its pointer back to
/// null.
///
/// # Safety
/// `state` must hold `accumulators` as the compiled loop updated them, or all zeros.
pub(super) unsafe fn release(accumulators: &[Accumulator], layout: &Layout, state: &mut [u8]) {
    for (accumulator, &offset) in accumulators.iter().zip(&layout.offsets[1..]) {
        if let Accumulator::Quantile { .. } = accumulator {
            let values = quantile_values(&state[offset..]);
            if !values.is_null() {
                // SAFETY: `push_value` made it, and only this frees it, leaving it null.
                drop(unsafe { Box::from_raw(values) });
                state[offset..offset + size_of::<usize>()].fill(0);
            }
        }
    }
}

/// The values a quantile's accumulator, at the start of `field`, points to.
fn quantile_values(field: &[u8]) -> *mut Vec<f64> {
    usize::from_le_bytes(field[..size_of::<usize>()].try_into().expect("a word")) as *mut Vec<f64>
}

/// What `accumulators` finish as, from `state`. With no rows, a kept slot is its `EMPTY`, and any
/// other `None`: SQL's `NULL`.
pub(super) fn finish(
    accumulators: &[Accumulator],
    layout: &Layout,
    state: &[u8],
) -> Vec<Option<Value>> {
    let seen = state[layout.offsets[0]] != 0;
    let fields = accumulators.iter().zip(&layout.offsets[1..]);
    fields.map(|(accumulator, &offset)| finish_one(accumulator, &state[offset..], seen)).collect()
}

/// What `accumulator`, at the start of `field`, finishes as, if the group has `seen` a row.
fn finish_one(accumulator: &Accumulator, field: &[u8], seen: bool) -> Option<Value> {
    Some(match accumulator {
        Accumulator::Kept { empty, .. } if !seen => return empty.clone(),
        _ if !seen => return None,
        // SAFETY: a kept value is never a string (see `check::body`).
        Accumulator::Kept { data_type, .. } => {
            Value::from(unsafe { layout::read_ref(Field::of(*data_type), field) })
        }
        // SAFETY: a group with a row has values (see `push_value`), which the accumulator owns
        // until it's released.
        Accumulator::Quantile { q, .. } if (0.0..=1.0).contains(q) => {
            Value::F64(quantile(unsafe { &*quantile_values(field) }, *q))
        }
        Accumulator::Quantile { .. } => return None,
    })
}

/// The `q` quantile of `values` (not empty). It interpolates between the two nearest ranks, like
/// `percentile_cont`, and ranks by `f64::total_cmp`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quantile(values: &[f64], q: f64) -> f64 {
    let mut values = values.to_vec();
    let rank = q * (values.len() - 1) as f64;
    // At most the last rank, as `q` is at most 1.
    let below = rank.floor() as usize;
    let (_, &mut low, above) = values.select_nth_unstable_by(below, f64::total_cmp);
    let fraction = rank - below as f64;
    match above.iter().copied().min_by(f64::total_cmp) {
        // Not `low + fraction * (high - low)`, which is NaN when both are the same infinity.
        Some(high) if fraction > 0.0 => low * (1.0 - fraction) + high * fraction,
        _ => low,
    }
}

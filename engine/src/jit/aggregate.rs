//! The aggregates the loop keeps: each slot's accumulator, how a row updates it, and its result.
//! The accumulators sit in one struct, kept across batches. A quantile's owns a `Vec<f64>`, which
//! `release` frees.
//!
//! Only rows where none of a slot's `present` is `NULL` count for it. The slots with the same
//! `present` form a set, so they've all counted the same rows, and a set has a `seen` byte, before
//! the accumulators, that's 0 until its first row. A slot only reads slots of its own set.
//!
//! A kept slot (see `jit::Kept`) is its own value, updated in two branches:
//!
//! ```text
//! for each set, if none of its `present` is NULL:
//!     if (!seen) {
//!         each kept slot = its START, of the row;
//!         seen = 1;
//!     } else {
//!         each kept slot = its STEP, of the row and every slot's value before it;
//!     }
//!     each native slot: its own update;
//! ```
//!
//! A branch, not a select: a `STEP` may fail on the first row, as dividing by `count() - 1`.
//!
//! Two groups' states merge into one with each kept slot's `MERGE`, compiled too (see
//! `emit_merge`), and each quantile's values one after the other.

use super::expr::{self, Emit, Emitted, Errors, RowAccess, RowContext};
use super::ir::Ir;
use super::query::MERGE_SYMBOL;
use super::structs;
use crate::functions::{AggregateFunction, emit_cast, quantile_q};
use crate::jit::{Expr, Slot, Source};
use language::types::DataType;
use language::value::Value;
use llvm_sys::LLVMIntPredicate;
use llvm_sys::core::{
    LLVMAddFunction, LLVMAppendBasicBlockInContext, LLVMBuildBr, LLVMBuildCondBr, LLVMBuildRet,
    LLVMGetBasicBlockParent, LLVMGetInsertBlock, LLVMGetParam, LLVMPositionBuilderAtEnd,
};
use llvm_sys::prelude::{LLVMTypeRef, LLVMValueRef};
use storage::row::field::{self, Field};
use storage::row::{Layout, RowFields};

/// A slot's accumulator, and which of the state's fields it and its set's `seen` byte are.
pub(super) struct Accumulator {
    kind: Kind,
    field: usize,
    seen: usize,
}

impl Accumulator {
    pub(super) fn is_quantile(&self) -> bool {
        matches!(self.kind, Kind::Quantile { .. })
    }
}

/// The accumulators of `slots`, over rows of `columns`.
pub(super) fn accumulators(slots: &[Slot], columns: &RowFields) -> Vec<Accumulator> {
    let sets = sets(slots);
    let of = slots.iter().enumerate().map(|(k, slot)| Accumulator {
        kind: Kind::of(slot, columns),
        field: sets.len() + k,
        seen: sets.iter().position(|set| set.slots.contains(&k)).expect("each slot is in a set"),
    });
    of.collect()
}

/// The slots that count the same rows: those where none of `present` is `NULL`.
struct Set<'a> {
    present: &'a [Expr],
    slots: Vec<usize>,
}

/// The sets of `slots`, in the order of their first slot; one of every row if there are no slots.
fn sets(slots: &[Slot]) -> Vec<Set<'_>> {
    let mut sets: Vec<Set> = Vec::new();
    for (k, slot) in slots.iter().enumerate() {
        match sets.iter_mut().find(|set| set.present == slot.present) {
            Some(set) => set.slots.push(k),
            None => sets.push(Set { present: &slot.present, slots: vec![k] }),
        }
    }
    if sets.is_empty() {
        sets.push(Set { present: &[], slots: Vec::new() });
    }
    sets
}

/// How a slot accumulates, by its aggregate and its arguments' types.
#[derive(Clone)]
enum Kind {
    /// The slot's own value, a field of its type, and its value over no rows (see `jit::Kept`).
    Kept { data_type: DataType, empty: Option<Value> },
    /// Every row's value, of numbers of the type, as a double, to find the `q` quantile of once the
    /// group is done: a pointer to a `Vec<f64>` of them, null until the first (see `push_value`).
    Quantile { number_type: DataType, q: f64 },
}

impl Kind {
    /// How `slot` accumulates over rows of `columns`.
    fn of(slot: &Slot, columns: &RowFields) -> Self {
        let aggregate = &slot.aggregate;
        if let Some(kept) = &slot.kept {
            let empty = kept.empty.as_ref().map(|empty| match empty {
                Expr::Constant(value) => value.clone(),
                _ => unreachable!("an EMPTY is computed before it's compiled"),
            });
            return Kind::Kept { data_type: aggregate.signature.result, empty };
        }
        let number_type = expr::value_type(&aggregate.arguments[0], columns);
        match AggregateFunction::of(aggregate) {
            AggregateFunction::Quantile => {
                Kind::Quantile { number_type, q: quantile_q(&aggregate.arguments) }
            }
        }
    }
}

/// The LLVM type of each field of `slots`' state, over rows of `columns`: each set's
/// `seen` byte, then each slot's accumulator.
pub(super) unsafe fn field_types(ir: &Ir, slots: &[Slot], columns: &RowFields) -> Vec<LLVMTypeRef> {
    let accumulators = slots.iter().map(|slot| match Kind::of(slot, columns) {
        Kind::Kept { data_type, .. } => unsafe { structs::field_type(ir, Field::from(data_type)) },
        Kind::Quantile { .. } => ir.pointer,
    });
    sets(slots).iter().map(|_| ir.i8).chain(accumulators).collect()
}

/// The struct of `slots`' state (see `field_types`).
pub(super) unsafe fn state_type(ir: &Ir, slots: &[Slot], columns: &RowFields) -> LLVMTypeRef {
    unsafe { ir.struct_type(&field_types(ir, slots, columns)) }
}

/// Emits the update of `slots` with the current row, `row`. `fields` are where the state's fields
/// are, with their types, as `field_types`.
pub(super) unsafe fn emit_update(
    row: &RowContext,
    slots: &[Slot],
    fields: &[(LLVMValueRef, LLVMTypeRef)],
) {
    let sets = sets(slots);
    let (seen, accumulators) = fields.split_at(sets.len());
    for (set, &(seen, _)) in sets.iter().zip(seen) {
        unsafe {
            let nulls = set.present.iter().filter_map(|value| value.emit(row).null);
            match nulls.reduce(|any, null| row.ir.or(any, null)) {
                None => emit_set_update(row, slots, set, seen, accumulators),
                Some(null) => emit_if(row.ir, row.ir.not(null), || {
                    emit_set_update(row, slots, set, seen, accumulators);
                }),
            }
        }
    }
}

/// Emits the update of `set`, of `slots`, with the current row, `row`, which counts for it. `seen`
/// is where its byte is, and `accumulators` where every slot's accumulator is, with its type.
unsafe fn emit_set_update(
    row: &RowContext,
    slots: &[Slot],
    set: &Set,
    seen: LLVMValueRef,
    accumulators: &[(LLVMValueRef, LLVMTypeRef)],
) {
    let ir = row.ir;
    // What a kept slot computes isn't `NULL` in a row that counts for it (see `Set`), so `null` is
    // left out.
    let in_set = || set.slots.iter().map(|&k| (&slots[k], accumulators[k]));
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
        for (slot, (field, _)) in in_set() {
            if let Some(kept) = &slot.kept {
                ir.store(kept.start.emit(row).value, field);
            }
        }
        ir.store(ir.const_int(ir.i8, 1), seen);
        LLVMBuildBr(ir.builder, kept);

        // later: each kept slot steps, every step reading the values before the row.
        LLVMPositionBuilderAtEnd(ir.builder, later);
        let before: Vec<Emitted> =
            accumulators.iter().map(|&(field, ty)| Emitted::present(ir.load(ty, field))).collect();
        let step_row = RowContext { slots: &before, access: row.access.clone(), ..*row };
        let after: Vec<Option<LLVMValueRef>> = in_set()
            .map(|(slot, _)| slot.kept.as_ref().map(|kept| kept.step.emit(&step_row).value))
            .collect();
        for (value, (_, (field, _))) in after.into_iter().zip(in_set()) {
            if let Some(value) = value {
                ir.store(value, field);
            }
        }
        LLVMBuildBr(ir.builder, kept);

        // kept: each native slot updates, on every row.
        LLVMPositionBuilderAtEnd(ir.builder, kept);
        for (slot, (field, ty)) in in_set() {
            let kind = Kind::of(slot, row.fields);
            if !matches!(kind, Kind::Kept { .. }) {
                let updated = emit_native(row, slot, &kind, ir.load(ty, field));
                ir.store(updated, field);
            }
        }
    }
}

/// Emits `if (condition) { then }`, for the `i1` `condition`.
pub(super) unsafe fn emit_if(ir: &Ir, condition: LLVMValueRef, then: impl FnOnce()) {
    unsafe {
        let function = LLVMGetBasicBlockParent(LLVMGetInsertBlock(ir.builder));
        let block = |name: &std::ffi::CStr| {
            LLVMAppendBasicBlockInContext(ir.context, function, name.as_ptr())
        };
        let (holds, after) = (block(c"holds"), block(c"after"));
        LLVMBuildCondBr(ir.builder, condition, holds, after);
        LLVMPositionBuilderAtEnd(ir.builder, holds);
        then();
        LLVMBuildBr(ir.builder, after);
        LLVMPositionBuilderAtEnd(ir.builder, after);
    }
}

/// Emits a native slot's update of its accumulator, the value `value`, with the current row.
/// Returns the updated accumulator.
unsafe fn emit_native(
    row: &RowContext,
    slot: &Slot,
    kind: &Kind,
    value: LLVMValueRef,
) -> LLVMValueRef {
    let ir = row.ir;
    unsafe {
        let argument = slot.aggregate.arguments[0].emit(row).value;
        match *kind {
            Kind::Quantile { number_type, .. } => {
                let push = push_value as unsafe extern "C" fn(*mut Vec<f64>, f64) -> *mut Vec<f64>;
                let x = emit_cast(ir, row.errors, number_type, DataType::F64, argument);
                ir.call_native(push as usize, ir.pointer, &[ir.pointer, ir.double], &[value, x])
            }
            Kind::Kept { .. } => unreachable!("a kept slot steps in its own branch"),
        }
    }
}

/// Emits the function `MERGE_SYMBOL`, which updates the state `left`, of `slots`, to what it would
/// be had it gone on to the rows of `right`. Both have seen rows, so a set that every row counts
/// for has too; any other is checked. It leaves native slots alone. Returns whether it did: not if
/// a kept slot has no `MERGE`.
///
/// ```text
/// u64 merge(struct state *left, const struct state *right, arena) {
///     for each set:
///         if (its `present` is empty || left->seen && right->seen)
///             each kept slot of *left = its MERGE, of every slot's value in both before it;
///         else if (right->seen)
///             each kept slot of *left, and its `seen` = those of *right;
/// }
/// ```
pub(super) unsafe fn emit_merge(
    ir: &Ir,
    source: &Source,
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

        // A `MERGE` reads no row.
        let access = RowAccess::Columns { bases: Vec::new(), i: ir.const_i64(0) };
        let context = RowContext::of(ir, source, access, &errors, LLVMGetParam(function, 2));
        let types = field_types(ir, slots, source.fields);
        let fields = |state| -> Vec<(LLVMValueRef, LLVMTypeRef)> {
            let fields = types.iter().enumerate();
            fields.map(|(f, &ty)| (ir.struct_field(state_type, state, f), ty)).collect()
        };
        emit_merge_into(&context, slots, &fields(left), &fields(right));
        LLVMBuildRet(ir.builder, errors.result(ir, ir.const_i64(0)));
    }
    true
}

/// Emits the update `emit_merge` does. `left` and `right` are where the states' fields are, with
/// their types, as `field_types`.
///
/// # Panics
/// If a kept slot has no `MERGE`.
pub(super) unsafe fn emit_merge_into(
    context: &RowContext,
    slots: &[Slot],
    left: &[(LLVMValueRef, LLVMTypeRef)],
    right: &[(LLVMValueRef, LLVMTypeRef)],
) {
    let ir = context.ir;
    let sets = sets(slots);
    let of_slots = left.iter().zip(right).skip(sets.len());
    unsafe {
        // `Slot(2 * k)` is the left's slot `k`, and `Slot(2 * k + 1)` the right's.
        let before: Vec<Emitted> = of_slots
            .flat_map(|(left, right)| [left, right])
            .map(|&(field, ty)| Emitted::present(ir.load(ty, field)))
            .collect();
        let context = RowContext { slots: &before, access: context.access.clone(), ..*context };
        let field = |k: usize| left[sets.len() + k].0;
        for (s, set) in sets.iter().enumerate() {
            let merges = set.slots.iter().filter_map(|&k| {
                let kept = slots[k].kept.as_ref()?;
                Some((k, kept.merge.as_ref().expect("each kept slot has a MERGE")))
            });
            let merge_all = || {
                for (k, merge) in merges.clone() {
                    ir.store(merge.emit(&context).expect_present(), field(k));
                }
            };
            if set.present.is_empty() {
                merge_all();
                continue;
            }
            let seen =
                |state: &[(LLVMValueRef, LLVMTypeRef)]| ir.is_true(ir.load(ir.i8, state[s].0));
            let (in_left, in_right) = (seen(left), seen(right));
            emit_if(ir, ir.and(in_left, in_right), merge_all);
            emit_if(ir, ir.and(ir.not(in_left), in_right), || {
                for (k, _) in merges.clone() {
                    ir.store(before[2 * k + 1].value, field(k));
                }
                ir.store(ir.const_int(ir.i8, 1), left[s].0);
            });
        }
    }
}

/// Emits what each of `slots` comes to, as `finish` does, over the rows of a state, which has some.
/// `fields` are where the state's fields are, with their types, as `field_types`.
///
/// # Panics
/// If one is a native.
pub(super) unsafe fn emit_values(
    row: &RowContext,
    slots: &[Slot],
    fields: &[(LLVMValueRef, LLVMTypeRef)],
) -> Vec<Emitted> {
    let ir = row.ir;
    let sets = sets(slots);
    let values = slots.iter().enumerate().map(|(k, slot)| unsafe {
        let kept = slot.kept.as_ref().expect("a native slot has no MERGE");
        let (field, ty) = fields[sets.len() + k];
        let value = ir.load(ty, field);
        let s = sets.iter().position(|set| set.slots.contains(&k)).expect("each slot is in a set");
        if sets[s].present.is_empty() {
            return Emitted::present(value);
        }
        let seen = ir.is_true(ir.load(ir.i8, fields[s].0));
        match &kept.empty {
            Some(empty) => {
                Emitted::present(ir.select(seen, value, empty.emit(row).expect_present()))
            }
            None => Emitted { value, null: Some(ir.not(seen)) },
        }
    });
    values.collect()
}

/// Whether `state`, of `accumulators` laid out as `layout`, has seen a row that counts for any.
pub(super) fn has_seen(accumulators: &[Accumulator], layout: &Layout, state: &[u8]) -> bool {
    accumulators.iter().any(|accumulator| state[layout.offsets[accumulator.seen]] != 0)
}

/// Moves each quantile's values in `right` to the end of `left`'s, which leaves `right` with
/// none. Both are states laid out as `layout`.
///
/// # Safety
/// As `release`, for both.
pub(super) unsafe fn append_values(
    accumulators: &[Accumulator],
    layout: &Layout,
    left: &mut [u8],
    right: &mut [u8],
) {
    for accumulator in accumulators.iter().filter(|accumulator| accumulator.is_quantile()) {
        let offset = layout.offsets[accumulator.field];
        let pointer = offset..offset + size_of::<usize>();
        let (into, values) = (quantile_values(&left[offset..]), quantile_values(&right[offset..]));
        if into.is_null() {
            left[pointer.clone()].swap_with_slice(&mut right[pointer]);
        } else if !values.is_null() {
            // SAFETY: neither is null, and nothing else uses them.
            unsafe { (*into).append(&mut *values) };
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
    for accumulator in accumulators.iter().filter(|accumulator| accumulator.is_quantile()) {
        let offset = layout.offsets[accumulator.field];
        let values = quantile_values(&state[offset..]);
        if !values.is_null() {
            // SAFETY: `push_value` made it, and only this frees it, leaving it null.
            drop(unsafe { Box::from_raw(values) });
            state[offset..offset + size_of::<usize>()].fill(0);
        }
    }
}

/// The values a quantile's accumulator, at the start of `field`, points to.
fn quantile_values(field: &[u8]) -> *mut Vec<f64> {
    usize::from_le_bytes(field[..size_of::<usize>()].try_into().expect("a word")) as *mut Vec<f64>
}

/// What `accumulators` finish as, from `state`. Over no rows that count for it, a kept slot is its
/// `EMPTY`, and any other `None`: SQL's `NULL`.
pub(super) fn finish(
    accumulators: &[Accumulator],
    layout: &Layout,
    state: &[u8],
) -> Vec<Option<Value>> {
    let finished = accumulators.iter().map(|accumulator| {
        let seen = state[layout.offsets[accumulator.seen]] != 0;
        finish_one(&accumulator.kind, &state[layout.offsets[accumulator.field]..], seen)
    });
    finished.collect()
}

/// What an accumulator of `kind`, at the start of `field`, finishes as, if it has `seen` a row.
fn finish_one(kind: &Kind, field: &[u8], seen: bool) -> Option<Value> {
    Some(match kind {
        Kind::Kept { empty, .. } if !seen => return empty.clone(),
        _ if !seen => return None,
        // SAFETY: a kept value is never a string (see `check::body`).
        Kind::Kept { data_type, .. } => {
            Value::from(unsafe { field::read_ref(Field::from(*data_type), field) })
        }
        // SAFETY: once it has seen a row, it has values (see `push_value`), which it owns
        // until it's released.
        Kind::Quantile { q, .. } if (0.0..=1.0).contains(q) => {
            Value::F64(quantile(unsafe { &*quantile_values(field) }, *q))
        }
        Kind::Quantile { .. } => return None,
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

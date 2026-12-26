//! Aggregates of the rows up to each one: from the start of its frame, which only moves on.
//!
//! No row is taken out of an aggregate: a `max` can't, and an `f64`'s sum would drift. Instead, a row
//! splits the frame in two, and both sides are at hand:
//!
//! ```text
//!     rows      a b c d e | f g h
//!     frame         [c d e | f g h]
//!     suffixes      c..e  d..e  e       computed at once, the last first, each by a MERGE
//!     forward       f..h                goes on a row at a time, by a STEP
//! ```
//!
//! A row's value is its frame's first suffix merged with the forward state. Once the start passes the
//! split, the current row is the new split: the suffixes are computed again, of the rows since the
//! last one. So each row takes one `STEP` and two `MERGE`s, however long the frame. A frame that
//! starts at the split, as one of a whole partition, needs only the forward state.

use super::aggregate;
use super::arena::Arena;
use super::expr::{Emit, Emitted, Errors, RowAccess, RowContext, passed};
use super::ir::Ir;
use super::orc::Jit;
use super::query::{MERGE_SYMBOL, MergeFn, emit_pointer_at};
use super::structs;
use super::{Output, Query, Rolled, Slot, Source};
use crate::error::EvaluationError;
use llvm_sys::LLVMIntPredicate;
use llvm_sys::core::{
    LLVMAddFunction, LLVMAppendBasicBlockInContext, LLVMBuildBr, LLVMBuildCondBr, LLVMBuildRet,
    LLVMConstNull, LLVMGetParam, LLVMPositionBuilderAtEnd,
};
use llvm_sys::prelude::{LLVMBasicBlockRef, LLVMTypeRef, LLVMValueRef};
use std::ffi::CStr;
use std::ops::Range;
use std::ptr;
use storage::row::field::Field;

/// The names `emit` gives the functions.
const ADD_SYMBOL: &CStr = c"add";
const SUFFIXES_SYMBOL: &CStr = c"suffixes";
const ROLL_SYMBOL: &CStr = c"roll";

type AddFn = unsafe extern "C" fn(
    columns: *const *const u8,
    from: u64,
    to: u64,
    state: *mut u8,
    arena: *mut Arena,
) -> u64;

type SuffixesFn = unsafe extern "C" fn(
    columns: *const *const u8,
    from: u64,
    to: u64,
    later: *const u8,
    suffixes: *mut u8,
    arena: *mut Arena,
) -> u64;

type RollFn = unsafe extern "C" fn(
    columns: *const *const u8,
    from: u64,
    to: u64,
    starts: *const u64,
    split: u64,
    suffixes_end: *const u8,
    forward: *mut u8,
    out: *const *mut u8,
    arena: *mut Arena,
) -> u64;

/// Aggregates of the rows up to each one, compiled. It runs over columns: an array for each of the
/// query's fields, in order. Those not read may dangle.
pub struct RollingQuery {
    add: AddFn,
    suffixes: SuffixesFn,
    roll: RollFn,
    merge: MergeFn,
    /// How many bytes a state takes.
    state_size: usize,
    /// Holds their code.
    _jit: Jit,
}

/// What `RollingQuery::roll` goes on from.
pub struct Split<'a> {
    /// The number of the first row that isn't in `suffixes`.
    pub row: u64,
    /// A state for each row before the split, of it and those after it, up to the split. As many as
    /// the frames reach.
    pub suffixes: &'a [u8],
    /// The state of the rows from the split on.
    pub forward: &'a mut [u8],
}

impl RollingQuery {
    /// Compiles `values`, of `slots`, over the rows of `source` up to each one. They're columns, and
    /// all kept: it has no filter. Each slot has a `MERGE`.
    ///
    /// # Errors
    /// If LLVM fails.
    pub fn compile(source: Source, slots: &[Slot], values: &[Rolled]) -> Result<Self, String> {
        let output = Output::Rolling { slots, values };
        let (jit, layouts) = Jit::load(&Query { source, output })?;
        // SAFETY: `emit` made each symbol a function of its type, and they live as long as the JIT.
        unsafe {
            Ok(RollingQuery {
                add: jit.function(ADD_SYMBOL)?,
                suffixes: jit.function(SUFFIXES_SYMBOL)?,
                roll: jit.function(ROLL_SYMBOL)?,
                merge: jit.function(MERGE_SYMBOL)?,
                state_size: layouts.output.size,
                _jit: jit,
            })
        }
    }

    /// The state of no rows, which only `add` and `roll` take.
    #[must_use]
    pub fn start(&self) -> Vec<u8> {
        vec![0; self.state_size]
    }

    #[must_use]
    pub fn state_size(&self) -> usize {
        self.state_size
    }

    /// Adds `rows` of `columns` to `state`.
    ///
    /// # Errors
    /// If computing a value fails.
    ///
    /// # Safety
    /// `columns` must be as the query's fields, and have `rows`.
    pub unsafe fn add(
        &self,
        columns: &[*const u8],
        rows: Range<usize>,
        state: &mut [u8],
        arena: &mut Arena,
    ) -> Result<(), EvaluationError> {
        assert_eq!(state.len(), self.state_size, "a state of this query");
        let (from, to) = (rows.start as u64, rows.end as u64);
        // SAFETY: the caller vouches for the columns.
        passed(unsafe { (self.add)(columns.as_ptr(), from, to, state.as_mut_ptr(), arena) })?;
        Ok(())
    }

    /// Adds to `left`, the state of some rows, those of `right`, which come after them.
    ///
    /// # Errors
    /// If computing a value fails.
    pub fn merge(
        &self,
        left: &mut [u8],
        right: &[u8],
        arena: &mut Arena,
    ) -> Result<(), EvaluationError> {
        assert!(left.len() == self.state_size && right.len() == self.state_size);
        // SAFETY: both are states of this query.
        passed(unsafe { (self.merge)(left.as_mut_ptr(), right.as_ptr(), arena) })?;
        Ok(())
    }

    /// Writes to `suffixes` a state for each of `rows` of `columns`, of it and those after it. They go
    /// on to the rows of `later`, if there's one.
    ///
    /// # Errors
    /// If computing a value fails.
    ///
    /// # Safety
    /// As `add`.
    pub unsafe fn suffixes(
        &self,
        columns: &[*const u8],
        rows: Range<usize>,
        later: Option<&[u8]>,
        suffixes: &mut [u8],
        arena: &mut Arena,
    ) -> Result<(), EvaluationError> {
        assert_eq!(suffixes.len(), rows.len() * self.state_size, "a state for each row");
        let later = later.map_or(ptr::null(), |later| {
            assert!(later.len() >= self.state_size, "a state of this query");
            later.as_ptr()
        });
        let (from, to) = (rows.start as u64, rows.end as u64);
        let out = suffixes.as_mut_ptr();
        // SAFETY: the caller vouches for the columns.
        passed(unsafe { (self.suffixes)(columns.as_ptr(), from, to, later, out, arena) })?;
        Ok(())
    }

    /// Goes on over `rows` of `columns`, writing each value to `out`: for each of the query's, where
    /// its array starts, then its flags'. It stops at the first row whose frame starts past the
    /// split, and returns it. `starts` has the number of each row's frame's first.
    ///
    /// # Errors
    /// If computing a value fails.
    ///
    /// # Safety
    /// As `add`. `starts` and `out` must have `rows` too, and the first of them must be of a frame that
    /// starts at the split or in its suffixes.
    pub unsafe fn roll(
        &self,
        columns: &[*const u8],
        rows: Range<usize>,
        starts: &[u64],
        split: &mut Split,
        out: &[*mut u8],
        arena: &mut Arena,
    ) -> Result<usize, EvaluationError> {
        assert_eq!(split.forward.len(), self.state_size, "a state of this query");
        // SAFETY: the caller vouches for the rest.
        passed(unsafe {
            (self.roll)(
                columns.as_ptr(),
                rows.start as u64,
                rows.end as u64,
                starts.as_ptr(),
                split.row,
                split.suffixes.as_ptr_range().end,
                split.forward.as_mut_ptr(),
                out.as_ptr(),
                arena,
            )
        })
    }
}

/// A state's fields, with their types (see `aggregate::field_types`).
type Fields = Vec<(LLVMValueRef, LLVMTypeRef)>;

/// A function that goes over rows, as it's emitted.
struct Rows<'a> {
    ir: &'a Ir,
    source: &'a Source<'a>,
    slots: &'a [Slot],
    state_type: LLVMTypeRef,
    function: LLVMValueRef,
    /// Where the function returns the row it's at, or its errors.
    exit: LLVMBasicBlockRef,
    /// The row it's at, a local.
    at: LLVMValueRef,
    bases: Vec<LLVMValueRef>,
    errors: Errors,
    arena: LLVMValueRef,
}

/// Emits the functions of a `RollingQuery` but `MERGE_SYMBOL`, for `values` of `slots`, whose states
/// are a `state_type`.
///
/// ```text
/// u64 add(columns, from, to, struct state *state, arena) {
///     for (i = from; i < to; i++)
///         update *state with row i;
/// }
/// u64 suffixes(columns, from, to, const struct state *later, struct state *suffixes, arena) {
///     for (i = to; i-- > from; later = &suffixes[i - from]) {
///         suffixes[i - from] = the state of row i;
///         if (later) merge(&suffixes[i - from], later);
///     }
/// }
/// u64 roll(columns, from, to, const u64 *starts, u64 split, const struct state *suffixes_end,
///          struct state *forward, void **out, arena) {
///     for (i = from; i < to && starts[i] <= split; i++) {
///         update *forward with row i;
///         struct state all = *forward;
///         if (starts[i] != split) {
///             all = suffixes_end[starts[i] - split];
///             merge(&all, forward);
///         }
///         for each value v, as j: out[2 * j][i] = v(all); out[2 * j + 1][i] = whether it's NULL;
///     }
///     return i;
/// }
/// ```
pub(super) unsafe fn emit(
    ir: &Ir,
    source: &Source,
    slots: &[Slot],
    values: &[Rolled],
    state_type: LLVMTypeRef,
) {
    unsafe {
        emit_add(ir, source, slots, state_type);
        emit_suffixes(ir, source, slots, state_type);
        emit_roll(ir, source, slots, values, state_type);
    }
}

unsafe fn emit_add(ir: &Ir, source: &Source, slots: &[Slot], state_type: LLVMTypeRef) {
    unsafe {
        let rows = Rows::start(ir, source, slots, state_type, ADD_SYMBOL, &[ir.pointer]);
        let (from, to, state) = (rows.parameter(1), rows.parameter(2), rows.parameter(3));
        let locals = rows.locals();
        rows.load(state, &locals);
        ir.store_local(from, rows.at);
        rows.emit_loop(
            |i| ir.icmp(LLVMIntPredicate::LLVMIntULT, i, to),
            |i| {
                aggregate::emit_update(&rows.row(i), slots, &locals);
                ir.store_local(ir.add(i, ir.const_i64(1)), rows.at);
            },
        );
        rows.store(&locals, state);
        rows.finish();
    }
}

unsafe fn emit_suffixes(ir: &Ir, source: &Source, slots: &[Slot], state_type: LLVMTypeRef) {
    unsafe {
        let parameters = [ir.pointer, ir.pointer];
        let rows = Rows::start(ir, source, slots, state_type, SUFFIXES_SYMBOL, &parameters);
        let (from, to) = (rows.parameter(1), rows.parameter(2));
        let (later, suffixes) = (rows.parameter(3), rows.parameter(4));
        // The address of the state after row `i`'s.
        let next = ir.alloca(ir.pointer, c"next");
        ir.store_local(later, next);
        let state = rows.locals();
        ir.store_local(to, rows.at);
        rows.emit_loop(
            |i| ir.icmp(LLVMIntPredicate::LLVMIntUGT, i, from),
            |i| {
                let i = ir.add(i, ir.const_i64(u64::MAX));
                for &(local, ty) in &state {
                    ir.store_local(LLVMConstNull(ty), local);
                }
                let row = rows.row(i);
                aggregate::emit_update(&row, slots, &state);
                let later = ir.load_local(ir.pointer, next);
                let none = ir.icmp(LLVMIntPredicate::LLVMIntEQ, later, LLVMConstNull(ir.pointer));
                aggregate::emit_if(ir, ir.not(none), || {
                    aggregate::emit_merge_into(&row, slots, &state, &rows.fields(later));
                });
                let to = ir.gep(state_type, suffixes, ir.sub(i, from));
                rows.store(&state, to);
                ir.store_local(to, next);
                ir.store_local(i, rows.at);
            },
        );
        rows.finish();
    }
}

unsafe fn emit_roll(
    ir: &Ir,
    source: &Source,
    slots: &[Slot],
    values: &[Rolled],
    state_type: LLVMTypeRef,
) {
    unsafe {
        let parameters = [ir.pointer, ir.i64, ir.pointer, ir.pointer, ir.pointer];
        let rows = Rows::start(ir, source, slots, state_type, ROLL_SYMBOL, &parameters);
        let (from, to) = (rows.parameter(1), rows.parameter(2));
        let (starts, split) = (rows.parameter(3), rows.parameter(4));
        let (suffixes_end, state, out) = (rows.parameter(5), rows.parameter(6), rows.parameter(7));
        let out: Vec<LLVMValueRef> = (0..2 * values.len())
            .map(|j| emit_pointer_at(ir, out, ir.const_i64(j as u64)))
            .collect();
        let (forward, all) = (rows.locals(), rows.locals());
        rows.load(state, &forward);
        ir.store_local(from, rows.at);
        rows.emit_loop(
            |i| ir.icmp(LLVMIntPredicate::LLVMIntULT, i, to),
            |i| {
                let start = ir.load(ir.i64, ir.gep(ir.i64, starts, i));
                let rolls = rows.block(c"rolls");
                let past = ir.icmp(LLVMIntPredicate::LLVMIntUGT, start, split);
                LLVMBuildCondBr(ir.builder, past, rows.exit, rolls);
                LLVMPositionBuilderAtEnd(ir.builder, rolls);

                let row = rows.row(i);
                aggregate::emit_update(&row, slots, &forward);
                for (&(from, ty), &(to, _)) in forward.iter().zip(&all) {
                    ir.store_local(ir.load_local(ty, from), to);
                }
                let before = ir.icmp(LLVMIntPredicate::LLVMIntNE, start, split);
                aggregate::emit_if(ir, before, || {
                    rows.load(ir.gep(state_type, suffixes_end, ir.sub(start, split)), &all);
                    aggregate::emit_merge_into(&row, slots, &all, &forward);
                });

                let of_slots = aggregate::emit_values(&row, slots, &all);
                let row = RowContext { slots: &of_slots, ..row };
                for (value, out) in values.iter().zip(out.chunks(2)) {
                    let ty = structs::field_type(ir, Field::from(value.data_type));
                    emit_value(&row, value, ir.gep(ty, out[0], i), ir.gep(ir.i8, out[1], i));
                }
                ir.store_local(ir.add(i, ir.const_i64(1)), rows.at);
            },
        );
        rows.store(&forward, state);
        rows.finish();
    }
}

/// Emits the store of `value`, which reads `row`'s slots, at `to`, and of whether it's `NULL` at
/// `flag`. Where one of its conditions doesn't hold, it isn't computed.
unsafe fn emit_value(row: &RowContext, value: &Rolled, to: LLVMValueRef, flag: LLVMValueRef) {
    let ir = row.ir;
    unsafe {
        let mut holds = ir.const_int(ir.i1, 1);
        for condition in &value.conditions {
            let Emitted { value, null } = condition.emit(row);
            holds = ir.and(holds, ir.is_true(value));
            if let Some(null) = null {
                holds = ir.and(holds, ir.not(null));
            }
        }
        ir.store(ir.const_int(ir.i8, 1), flag);
        aggregate::emit_if(ir, holds, || {
            let Emitted { value, null } = value.value.emit(row);
            ir.store(value, to);
            let null = null.unwrap_or(ir.const_int(ir.i1, 0));
            ir.store(ir.extend(null, ir.i8, false), flag);
        });
    }
}

impl<'a> Rows<'a> {
    /// Starts the function `symbol` in its entry block. Its parameters are the columns, two rows, those
    /// of the types `parameters`, and the arena.
    unsafe fn start(
        ir: &'a Ir,
        source: &'a Source<'a>,
        slots: &'a [Slot],
        state_type: LLVMTypeRef,
        symbol: &CStr,
        parameters: &[LLVMTypeRef],
    ) -> Self {
        let types: Vec<LLVMTypeRef> =
            [ir.pointer, ir.i64, ir.i64].iter().chain(parameters).copied().collect();
        unsafe {
            let types = [&types[..], &[ir.pointer]].concat();
            let function_type = ir.function_type(ir.i64, &types);
            let function = LLVMAddFunction(ir.module, symbol.as_ptr(), function_type);
            let block =
                |name: &CStr| LLVMAppendBasicBlockInContext(ir.context, function, name.as_ptr());
            let (entry, exit) = (block(c"entry"), block(c"exit"));
            LLVMPositionBuilderAtEnd(ir.builder, entry);
            let columns = LLVMGetParam(function, 0);
            let base = |f: usize| emit_pointer_at(ir, columns, ir.const_i64(f as u64));
            let arena = u32::try_from(types.len() - 1).expect("a function has few parameters");
            Rows {
                ir,
                source,
                slots,
                state_type,
                function,
                exit,
                at: ir.alloca(ir.i64, c"at"),
                bases: (0..source.fields.all.len()).map(base).collect(),
                errors: Errors::new(ir),
                arena: LLVMGetParam(function, arena),
            }
        }
    }

    unsafe fn parameter(&self, i: u32) -> LLVMValueRef {
        unsafe { LLVMGetParam(self.function, i) }
    }

    unsafe fn block(&self, name: &CStr) -> LLVMBasicBlockRef {
        unsafe { LLVMAppendBasicBlockInContext(self.ir.context, self.function, name.as_ptr()) }
    }

    /// Emits a loop that runs `body` while `more` holds, an `i1`, both of the row it's at. Goes on to
    /// emit at `exit`.
    unsafe fn emit_loop(
        &self,
        more: impl FnOnce(LLVMValueRef) -> LLVMValueRef,
        body: impl FnOnce(LLVMValueRef),
    ) {
        let ir = self.ir;
        unsafe {
            let (head, inside) = (self.block(c"head"), self.block(c"body"));
            LLVMBuildBr(ir.builder, head);
            LLVMPositionBuilderAtEnd(ir.builder, head);
            let i = ir.load_local(ir.i64, self.at);
            LLVMBuildCondBr(ir.builder, more(i), inside, self.exit);
            LLVMPositionBuilderAtEnd(ir.builder, inside);
            body(i);
            LLVMBuildBr(ir.builder, head);
            LLVMPositionBuilderAtEnd(ir.builder, self.exit);
        }
    }

    /// Emits the return of the row it's at, or the errors.
    unsafe fn finish(&self) {
        let ir = self.ir;
        unsafe {
            let at = ir.load_local(ir.i64, self.at);
            LLVMBuildRet(ir.builder, self.errors.result(ir, at));
        }
    }

    /// Row `i` of the columns.
    fn row(&self, i: LLVMValueRef) -> RowContext<'_> {
        let access = RowAccess::Columns { bases: self.bases.clone(), i };
        RowContext::of(self.ir, self.source, access, &self.errors, self.arena)
    }

    /// The fields of the state at `address`.
    unsafe fn fields(&self, address: LLVMValueRef) -> Fields {
        let types = unsafe { aggregate::field_types(self.ir, self.slots, self.source.fields) };
        let fields = types.into_iter().enumerate();
        fields
            .map(|(f, ty)| (unsafe { self.ir.struct_field(self.state_type, address, f) }, ty))
            .collect()
    }

    /// Emits a local for each field of a state, which LLVM keeps in registers. For the entry block.
    unsafe fn locals(&self) -> Fields {
        let types = unsafe { aggregate::field_types(self.ir, self.slots, self.source.fields) };
        types.into_iter().map(|ty| (unsafe { self.ir.alloca(ty, c"") }, ty)).collect()
    }

    /// Emits the copy of the state at `address` to `locals`.
    unsafe fn load(&self, address: LLVMValueRef, locals: &Fields) {
        unsafe {
            for ((from, ty), &(local, _)) in self.fields(address).into_iter().zip(locals) {
                self.ir.store_local(self.ir.load(ty, from), local);
            }
        }
    }

    /// Emits the copy of `locals` to the state at `address`.
    unsafe fn store(&self, locals: &Fields, address: LLVMValueRef) {
        unsafe {
            for ((to, ty), &(local, _)) in self.fields(address).into_iter().zip(locals) {
                self.ir.store(self.ir.load_local(ty, local), to);
            }
        }
    }
}

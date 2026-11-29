//! A query that aggregates the rows that pass per group: the rows for which its keys, some values
//! of a row, all come to the same.
//!
//! The compiled loop computes a row's keys and asks `group` here for its group's accumulators,
//! which it then updates in place as a query of aggregates does its own:
//!
//! ```text
//! struct key key = { v(rows[i]) for each key value v };
//! struct state *acc = group(groups, &key);
//! ... update each field of *acc ...
//! ```

use super::aggregate::{self, Accumulator};
use super::expr::RowContext;
use super::expr::{Emit, value_types};
use super::layout::{self, Field, Layout};
use super::orc::{Batch, Compiled};
use crate::error::EvaluationError;
use crate::jit::{Expr, Slot};
use crate::row::{self, DataType, Value, ValueRef};
use llvm_sys::prelude::{LLVMTypeRef, LLVMValueRef};
use std::slice;

/// A query compiled to aggregate the rows that pass per group, over every batch it runs on.
pub struct GroupQuery {
    compiled: Compiled,
    accumulators: Vec<Accumulator>,
    /// Boxed, as the compiled loop is handed its address.
    groups: Box<Groups>,
}

impl GroupQuery {
    /// The query `compiled` groups rows by `keys`, which it hands `group` laid out as `key_layout`,
    /// and keeps `slots` for each group, over columns of `column_types`.
    pub(super) fn new(
        compiled: Compiled,
        key_layout: Layout,
        keys: &[Expr],
        slots: &[Slot],
        column_types: &[DataType],
    ) -> Self {
        let accumulators: Vec<Accumulator> =
            slots.iter().map(|slot| Accumulator::of(slot, column_types)).collect();
        let initial_state = vec![0; compiled.output().size];
        let groups =
            Box::new(Groups::new(value_types(keys, column_types), key_layout, initial_state));
        GroupQuery { compiled, accumulators, groups }
    }

    /// Runs the query over `batch`'s rows, adding those that pass to their groups' aggregates.
    /// Returns how many passed.
    ///
    /// # Errors
    /// If computing a value failed on some row, which leaves the aggregates with nothing to
    /// finish as.
    ///
    /// # Safety
    /// `batch` must be as `Batch` says, for the query's input.
    pub unsafe fn run(&mut self, batch: Batch) -> Result<usize, EvaluationError> {
        let groups: *mut Groups = &raw mut *self.groups;
        // SAFETY: the caller vouches for the batch, and the loop only hands `groups` to `group`,
        // with keys laid out as it expects.
        unsafe { self.compiled.run(batch, groups.cast()) }
    }

    /// What each group finishes as, over every row that passed so far: its keys, then its
    /// aggregates. Groups come in the order of their first row, so they're in key order when
    /// grouping by the table's key.
    pub fn finish(&self) -> impl Iterator<Item = Vec<Option<Value>>> {
        let groups = &*self.groups;
        (0..groups.hashes.len()).map(move |g| {
            let mut values = decode(&groups.key_types, groups.key(g));
            values.extend(aggregate::finish(
                &self.accumulators,
                self.compiled.output(),
                groups.state(g),
            ));
            values
        })
    }
}

impl Drop for GroupQuery {
    fn drop(&mut self) {
        if !self.accumulators.iter().any(|a| matches!(a, Accumulator::Quantile { .. })) {
            return;
        }
        let layout = self.compiled.output();
        for g in 0..self.groups.hashes.len() {
            // SAFETY: each group's accumulators are as the loop left them, and released only here.
            unsafe { aggregate::release(&self.accumulators, layout, self.groups.state_mut(g)) };
        }
    }
}

/// A slot of `Groups::slots` that holds no group.
const EMPTY: usize = usize::MAX;

/// How many slots the hash table starts with.
const INITIAL_SLOTS: usize = 16;

/// The groups found so far, in the order their first rows came, and a hash table to find one by its
/// key. Nothing is allocated per group: a query may find one for nearly every row.
struct Groups {
    key_types: Vec<DataType>,
    /// How the loop lays out the key it hands `group`.
    key_layout: Layout,
    /// A new group's state, laid out as the query's output: zeros, as it has seen no row.
    initial_state: Vec<u8>,
    /// The hash table: a group's index or `EMPTY`, in the first free slot from its hash on. Always
    /// a power of two long, and at most half full.
    slots: Vec<usize>,
    /// The last row's group. Rows of one group often come in a row, and then find it without
    /// hashing.
    last: Option<usize>,
    /// Where a row's key is encoded.
    scratch: Vec<u8>,
    /// Each group's key as `encode` writes it, one after the other, and where each ends.
    keys: Vec<u8>,
    key_ends: Vec<usize>,
    /// Each group's key's hash.
    hashes: Vec<u64>,
    /// Each group's accumulators, one after the other.
    states: Vec<u8>,
}

impl Groups {
    /// No groups yet, of keys of `key_types` laid out as `key_layout`, each starting with the
    /// accumulators `initial_state`.
    fn new(key_types: Vec<DataType>, key_layout: Layout, initial_state: Vec<u8>) -> Self {
        Groups {
            key_types,
            key_layout,
            initial_state,
            slots: vec![EMPTY; INITIAL_SLOTS],
            last: None,
            scratch: Vec::new(),
            keys: Vec::new(),
            key_ends: Vec::new(),
            hashes: Vec::new(),
            states: Vec::new(),
        }
    }

    /// The key values in `key`, laid out as `key_layout`.
    ///
    /// # Safety
    /// `key` must be a key the compiled loop wrote for a row that's still alive.
    unsafe fn values<'a>(&'a self, key: &'a [u8]) -> impl Iterator<Item = ValueRef<'a>> {
        let fields = self.key_types.iter().zip(&self.key_layout.offsets);
        // SAFETY: a string in the key points into its row, or the query's constants.
        fields.map(move |(&key_type, &offset)| unsafe {
            layout::read_ref(Field::of(key_type), &key[offset..])
        })
    }

    /// Group `g`'s key, encoded.
    fn key(&self, g: usize) -> &[u8] {
        let start = if g == 0 { 0 } else { self.key_ends[g - 1] };
        &self.keys[start..self.key_ends[g]]
    }

    /// Group `g`'s accumulators.
    fn state(&self, g: usize) -> &[u8] {
        let size = self.initial_state.len();
        &self.states[g * size..(g + 1) * size]
    }

    /// Group `g`'s accumulators, to update.
    fn state_mut(&mut self, g: usize) -> &mut [u8] {
        let size = self.initial_state.len();
        &mut self.states[g * size..(g + 1) * size]
    }

    /// The group whose key encodes as `encoded`; a new one if there's none yet.
    fn find_or_start(&mut self, encoded: &[u8]) -> usize {
        let hash = hash(encoded);
        let mask = self.slots.len() - 1;
        let mut slot = slot_of(hash, mask);
        loop {
            let g = self.slots[slot];
            if g == EMPTY {
                break;
            }
            if self.hashes[g] == hash && self.key(g) == encoded {
                return g;
            }
            slot = (slot + 1) & mask;
        }
        let g = self.hashes.len();
        self.slots[slot] = g;
        self.keys.extend_from_slice(encoded);
        self.key_ends.push(self.keys.len());
        self.hashes.push(hash);
        self.states.extend_from_slice(&self.initial_state);
        if self.hashes.len() * 2 > self.slots.len() {
            self.grow();
        }
        g
    }

    /// Doubles the hash table, placing every group again.
    fn grow(&mut self) {
        self.slots = vec![EMPTY; self.slots.len() * 2];
        let mask = self.slots.len() - 1;
        for (g, &hash) in self.hashes.iter().enumerate() {
            let mut slot = slot_of(hash, mask);
            while self.slots[slot] != EMPTY {
                slot = (slot + 1) & mask;
            }
            self.slots[slot] = g;
        }
    }
}

/// The slot a probe for `hash` starts at, in a table of `mask + 1` slots. Only the hash's low bits
/// pick it, so they must be well mixed.
#[allow(clippy::cast_possible_truncation)]
fn slot_of(hash: u64, mask: usize) -> usize {
    hash as usize & mask
}

/// 64-bit FNV-1a's starting hash and its multiplier.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// A hash of `bytes`: FNV-1a, then mixed so its low bits depend on them all.
fn hash(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
    }
    hash ^ (hash >> 32)
}

/// The values of a key that `encode` wrote as `encoded`, of `key_types`.
fn decode(key_types: &[DataType], mut encoded: &[u8]) -> Vec<Option<Value>> {
    let mut values = Vec::with_capacity(key_types.len());
    for &key_type in key_types {
        let value = row::read(key_type, &mut encoded).expect("a key `encode` wrote");
        values.push(Some(value.into()));
    }
    values
}

/// Appends `values` to `encoded` so that two keys encode alike exactly if their values are equal,
/// which their structs' bytes don't tell: those have padding, and point to strings. A string
/// goes with its length, so no two lists of strings run together alike.
fn encode<'a>(values: impl Iterator<Item = ValueRef<'a>>, encoded: &mut Vec<u8>) {
    for value in values {
        row::append(value, encoded);
    }
}

/// The state of the group of `key`, started if it's new: its `seen` byte and accumulators. They stay there only until the next call, which may move them.
///
/// # Safety
/// `groups` must be a `GroupQuery`'s, used by nothing else meanwhile, and `key` a key laid out as
/// its `key_layout`, for a row that's still alive.
unsafe extern "C" fn group(groups: *mut Groups, key: *const u8) -> *mut u8 {
    // SAFETY: the caller vouches for both.
    let (groups, key) =
        unsafe { (&mut *groups, slice::from_raw_parts(key, (*groups).key_layout.size)) };
    // Borrowed out of `groups` while `values` reads it.
    let mut encoded = std::mem::take(&mut groups.scratch);
    encoded.clear();
    // SAFETY: the caller vouches for the key.
    encode(unsafe { groups.values(key) }, &mut encoded);
    let g = match groups.last {
        Some(last) if groups.key(last) == encoded.as_slice() => last,
        _ => groups.find_or_start(&encoded),
    };
    groups.scratch = encoded;
    groups.last = Some(g);
    groups.state_mut(g).as_mut_ptr()
}

/// Emits: store `keys` into the key struct of `key_type` at `key`, call `group` for the row's
/// state (a struct of `state_type`) in the `Groups` at `groups`, and update each slot in place.
pub(super) unsafe fn emit_update(
    row: &RowContext,
    groups: LLVMValueRef,
    key_type: LLVMTypeRef,
    key: LLVMValueRef,
    state_type: LLVMTypeRef,
    keys: &[Expr],
    slots: &[Slot],
) {
    let ir = row.ir;
    unsafe {
        for (j, value) in keys.iter().enumerate() {
            ir.store(value.emit(row), ir.struct_field(key_type, key, j));
        }
        let group = group as unsafe extern "C" fn(*mut Groups, *const u8) -> *mut u8;
        let state =
            ir.call_native(group as usize, ir.pointer, &[ir.pointer, ir.pointer], &[groups, key]);
        let types = aggregate::field_types(ir, slots, row.column_types);
        let fields: Vec<(LLVMValueRef, LLVMTypeRef)> = types
            .into_iter()
            .enumerate()
            .map(|(j, ty)| (ir.struct_field(state_type, state, j), ty))
            .collect();
        aggregate::emit_update(row, slots, &fields);
    }
}

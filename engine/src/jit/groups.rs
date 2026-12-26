//! A query that aggregates the rows that pass: per group, the rows for which its keys, some values
//! of a row, all come to the same; or all as one group.
//!
//! The compiled loop computes a row's keys and asks `group` here for its group's accumulators,
//! which it then updates in place as a query of aggregates does its own:
//!
//! ```text
//! struct key key = { v(rows[i]) for each key value v };
//! struct state *acc = group(groups, &key);
//! ... update each field of *acc ...
//! ```
//!
//! Without keys, every row is of one group, whose state the loop updates directly.

use super::aggregate::{self, Accumulator};
use super::arena::Arena;
use super::expr::{RowContext, value_types};
use super::orc::{Batch, Compiled};
use crate::error::EvaluationError;
use crate::jit::{Expr, Output, Query, Slot, Source};
use language::types::DataType;
use language::value::Value;
use llvm_sys::prelude::{LLVMTypeRef, LLVMValueRef};
use std::slice;
use std::sync::Arc;
use storage::row::Layout;
use storage::row::field::{self, Field};
use storage::row::value;

/// A query compiled to aggregate the rows that pass: per group, or all as one. Tasks may share it,
/// each with `Aggregates` of its own.
pub struct AggregateQuery {
    compiled: Compiled,
    accumulators: Vec<Accumulator>,
    /// `None` if every row is of one group.
    key: Option<Key>,
}

/// A group's key: some values, and how the loop lays them out for `group`.
#[derive(Clone, Default)]
pub(super) struct Key {
    pub types: Vec<DataType>,
    /// Which field is each value's flag, true if it's `NULL`; `None` if it can't be.
    pub null_flags: Vec<Option<usize>>,
    pub layout: Layout,
}

impl AggregateQuery {
    /// Compiles the aggregation of `source`'s rows into `slots`: of each group of rows for which
    /// `keys` come to the same, or of all of them if there are no keys.
    ///
    /// # Errors
    /// If LLVM fails.
    pub fn compile(source: Source, keys: &[Expr], slots: &[Slot]) -> Result<Self, String> {
        let output = Output::Aggregates { keys, slots };
        let (compiled, key_layout) = Compiled::new(&Query { source, output })?;
        let key = key_layout.map(|layout| Key {
            types: value_types(keys, source.fields),
            null_flags: source.output_fields(keys).null_flags,
            layout,
        });
        let accumulators = aggregate::accumulators(slots, source.fields);
        Ok(AggregateQuery { compiled, accumulators, key })
    }

    /// Whether what it aggregates can be merged: each of its aggregates has a `MERGE`.
    #[must_use]
    pub fn merges(&self) -> bool {
        self.compiled.merges()
    }
}

/// What a query has aggregated of the rows it has run over so far.
pub struct Aggregates {
    query: Arc<AggregateQuery>,
    /// Boxed, as the compiled loop is handed its address.
    groups: Box<Groups>,
    arena: Arena,
}

impl Aggregates {
    /// Those of `query` over no rows.
    #[must_use]
    pub fn new(query: Arc<AggregateQuery>) -> Self {
        let initial_state = vec![0; query.compiled.output().size];
        let groups = match &query.key {
            Some(key) => Groups::new(key.clone(), initial_state),
            None => Groups::one(initial_state),
        };
        Aggregates { query, groups: Box::new(groups), arena: Arena::default() }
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
        let out = if self.query.key.is_some() {
            let groups: *mut Groups = &raw mut *self.groups;
            groups.cast()
        } else {
            self.groups.state_mut(0).as_mut_ptr()
        };
        // SAFETY: the caller vouches for the batch. The loop only hands the groups to `group`, with
        // keys laid out as it expects, and without keys, writes to the one group's state.
        unsafe { self.query.compiled.run(batch, out, &mut self.arena) }
    }

    /// Adds `later`, what the same query aggregated of rows that come after these. Its new groups
    /// come after the others.
    ///
    /// # Errors
    /// As `run`.
    ///
    /// # Panics
    /// If the query's aggregates can't be merged (see `AggregateQuery::merges`).
    pub fn merge(&mut self, mut later: Aggregates) -> Result<(), EvaluationError> {
        let AggregateQuery { compiled, accumulators, .. } = &*self.query;
        let layout = compiled.output();
        for g in 0..later.groups.len() {
            let into = self.groups.find_or_start(later.groups.key(g), later.groups.hashes[g]);
            let (left, right) = (self.groups.state_mut(into), later.groups.state_mut(g));
            if !aggregate::has_seen(accumulators, layout, left) {
                // Nothing to merge with: it's the later one's, which has nothing to release then.
                left.swap_with_slice(right);
            } else if aggregate::has_seen(accumulators, layout, right) {
                // SAFETY: both are states of this query, as the loop left them, which have seen rows.
                unsafe {
                    compiled.merge(left.as_mut_ptr(), right.as_ptr(), &mut self.arena)?;
                    aggregate::append_values(accumulators, layout, left, right);
                }
            }
        }
        Ok(())
    }

    /// What each group finishes as, over every row that passed so far: its keys, then its
    /// aggregates. Groups come in the order of their first row, so they're in key order when
    /// grouping by the table's key.
    pub fn finish(&self) -> impl Iterator<Item = Vec<Option<Value>>> {
        let AggregateQuery { compiled, accumulators, .. } = &*self.query;
        (0..self.groups.len()).map(move |g| {
            let mut values = self.groups.key_values.decode(self.groups.key(g));
            values.extend(aggregate::finish(accumulators, compiled.output(), self.groups.state(g)));
            values
        })
    }
}

impl Drop for Aggregates {
    fn drop(&mut self) {
        let AggregateQuery { compiled, accumulators, .. } = &*self.query;
        if !accumulators.iter().any(Accumulator::is_quantile) {
            return;
        }
        for g in 0..self.groups.len() {
            // SAFETY: each group's accumulators are as the loop left them, and released only here.
            unsafe {
                aggregate::release(accumulators, compiled.output(), self.groups.state_mut(g));
            }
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
    /// The key it hands `group`, for each.
    key_values: Key,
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
    /// No groups yet, of keys as `key_values`, each starting with the accumulators
    /// `initial_state`.
    fn new(key_values: Key, initial_state: Vec<u8>) -> Self {
        Groups {
            key_values,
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

    /// The one group of a query without keys, with the accumulators `initial_state`.
    fn one(initial_state: Vec<u8>) -> Self {
        let mut groups = Groups::new(Key::default(), initial_state);
        groups.find_or_start(&[], hash(&[]));
        groups
    }

    /// How many groups there are.
    fn len(&self) -> usize {
        self.hashes.len()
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

    /// The group whose key encodes as `encoded`, of hash `hash`; a new one if there's none yet.
    fn find_or_start(&mut self, encoded: &[u8], hash: u64) -> usize {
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
        let g = self.len();
        self.slots[slot] = g;
        self.keys.extend_from_slice(encoded);
        self.key_ends.push(self.keys.len());
        self.hashes.push(hash);
        self.states.extend_from_slice(&self.initial_state);
        if self.len() * 2 > self.slots.len() {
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

impl Key {
    /// Appends to `encoded` the values of `key`, laid out as `layout`, so that two keys encode alike
    /// exactly if their values are equal, which their structs' bytes don't tell: those have padding,
    /// and point to strings. A string goes with its length, so no two lists of strings run together
    /// alike. One that can be `NULL` goes after a byte, 1 if it is, and then without a value.
    ///
    /// # Safety
    /// `key` must be a key the compiled loop wrote for a row that's still alive.
    unsafe fn encode(&self, key: &[u8], encoded: &mut Vec<u8>) {
        let offsets = &self.layout.offsets;
        for ((&key_type, &offset), flag) in self.types.iter().zip(offsets).zip(&self.null_flags) {
            if let Some(flag) = *flag {
                let null = key[offsets[flag]];
                encoded.push(null);
                if null != 0 {
                    continue;
                }
            }
            // SAFETY: a string in the key points into its row, or the query's constants.
            let value = unsafe { field::read_ref(Field::from(key_type), &key[offset..]) };
            if key_type.bits().is_none() {
                encoded.extend_from_slice(&value::size(value).to_le_bytes());
            }
            value::write(value, encoded);
        }
    }

    /// The values `encode` wrote as `encoded`; `None` for a `NULL`.
    fn decode(&self, mut encoded: &[u8]) -> Vec<Option<Value>> {
        let mut values = Vec::with_capacity(self.types.len());
        for (&key_type, flag) in self.types.iter().zip(&self.null_flags) {
            if flag.is_some() {
                let null = encoded[0] != 0;
                encoded = &encoded[1..];
                if null {
                    values.push(None);
                    continue;
                }
            }
            let size = if let Some(bits) = key_type.bits() {
                bits as usize / 8
            } else {
                let (size, rest) = encoded.split_first_chunk().expect("a string's length");
                encoded = rest;
                usize::from_le_bytes(*size)
            };
            let (value, rest) = encoded.split_at(size);
            encoded = rest;
            // SAFETY: `encode` wrote it, so a `TEXT` is UTF-8.
            values.push(Some(unsafe { value::from_bytes(key_type, value) }.into()));
        }
        values
    }
}

/// The state of the group of `key`, started if it's new: its `seen` bytes and
/// accumulators. They stay there only until the next call, which may move them.
///
/// # Safety
/// `groups` must be an `Aggregates`', used by nothing else meanwhile, and `key` a key laid out as
/// its `key_values`, for a row that's still alive.
unsafe extern "C" fn group(groups: *mut Groups, key: *const u8) -> *mut u8 {
    // SAFETY: the caller vouches for both.
    let (groups, key) =
        unsafe { (&mut *groups, slice::from_raw_parts(key, (*groups).key_values.layout.size)) };
    // Taken out of `groups`, which finding the key's group changes.
    let mut encoded = std::mem::take(&mut groups.scratch);
    encoded.clear();
    // SAFETY: the caller vouches for the key.
    unsafe { groups.key_values.encode(key, &mut encoded) };
    let g = match groups.last {
        Some(last) if groups.key(last) == encoded.as_slice() => last,
        _ => groups.find_or_start(&encoded, hash(&encoded)),
    };
    groups.scratch = encoded;
    groups.last = Some(g);
    groups.state_mut(g).as_mut_ptr()
}

/// Emits: call `group` with the row's key, stored at `key`, for its state (a struct of `state_type`)
/// in the `Groups` at `groups`, and update each slot in place.
pub(super) unsafe fn emit_update(
    row: &RowContext,
    groups: LLVMValueRef,
    key: LLVMValueRef,
    state_type: LLVMTypeRef,
    slots: &[Slot],
) {
    let ir = row.ir;
    unsafe {
        let group = group as unsafe extern "C" fn(*mut Groups, *const u8) -> *mut u8;
        let state =
            ir.call_native(group as usize, ir.pointer, &[ir.pointer, ir.pointer], &[groups, key]);
        let types = aggregate::field_types(ir, slots, row.fields);
        let fields: Vec<(LLVMValueRef, LLVMTypeRef)> = types
            .into_iter()
            .enumerate()
            .map(|(j, ty)| (ir.struct_field(state_type, state, j), ty))
            .collect();
        aggregate::emit_update(row, slots, &fields);
    }
}

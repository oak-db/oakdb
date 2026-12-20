//! The codecs: how a column's values are encoded to compress better, and decoded back, in place.

use super::{Codec, TableSchema};
use crate::jit::layout::{self, Field, Place};
use std::mem::size_of;

/// Where rows on disk, structs of some size, hold a column. A columnar sstable's section is rows of
/// a single column.
#[derive(Clone, Copy)]
pub(super) struct StoredColumn {
    /// Where in the row its field starts.
    pub offset: usize,
    pub field: Field,
    /// Whether it's a `DELTA` one: each value is stored as its difference from the previous row's.
    pub delta: bool,
}

/// Each column of a table of `schema`, stored at `offset(column)` in its rows, with its `codecs`.
pub(super) fn stored_columns(
    schema: &TableSchema,
    codecs: &[Vec<Codec>],
    offset: impl Fn(usize) -> usize,
) -> Vec<StoredColumn> {
    let fields = layout::fields(schema).into_iter().zip(codecs).enumerate();
    fields
        .map(|(c, (field, codecs))| StoredColumn {
            offset: offset(c),
            field,
            delta: codecs.contains(&Codec::Delta),
        })
        .collect()
}

/// Replaces the numbers of `columns` stored as differences (see `difference_numbers`) in `rows`
/// (structs of `size` bytes) with their differences from the previous row's. The first row keeps
/// its own.
pub(super) fn to_differences(rows: &mut [u8], size: usize, columns: &[StoredColumn]) {
    let numbers = difference_numbers(columns);
    each_number(rows, size, &numbers, |value, before| (value.wrapping_sub(before), value));
}

/// Undoes `to_differences`.
pub(super) fn from_differences(rows: &mut [u8], size: usize, columns: &[StoredColumn]) {
    each_number(rows, size, &difference_numbers(columns), |difference, before| {
        let value = difference.wrapping_add(before);
        (value, value)
    });
}

/// The (offset, width) in a row of each number of `columns` stored as differences: the `DELTA`
/// ones' values, and where each referenced value's bytes start.
fn difference_numbers(columns: &[StoredColumn]) -> Vec<(usize, usize)> {
    columns
        .iter()
        .filter_map(|column| match column.field.place {
            Place::Referenced => Some((column.offset, size_of::<u64>())),
            Place::Inline(width) => column.delta.then_some((column.offset, width)),
        })
        .collect()
}

/// For each of `numbers` (offset, width) of every row of `rows` (structs of `size` bytes), calls
/// `replace(value, previous)`, which returns the number's new bits and the `previous` for the next
/// row; the first row's `previous` is 0. Numbers are unsigned little-endian, so arithmetic wraps,
/// cut to the width. One pass over all rows, for the cache.
fn each_number(
    rows: &mut [u8],
    size: usize,
    numbers: &[(usize, usize)],
    replace: impl Fn(u64, u64) -> (u64, u64),
) {
    if numbers.is_empty() {
        return;
    }
    let mut before = vec![0; numbers.len()];
    for row in rows.chunks_exact_mut(size) {
        for (before, &(offset, width)) in before.iter_mut().zip(numbers) {
            let number = &mut row[offset..offset + width];
            let mut bytes = [0; 8];
            bytes[..width].copy_from_slice(number);
            let (replacement, value) = replace(u64::from_le_bytes(bytes), *before);
            number.copy_from_slice(&replacement.to_le_bytes()[..width]);
            *before = value;
        }
    }
}

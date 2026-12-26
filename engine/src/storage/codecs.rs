//! The codecs: how a column's values are encoded to compress better, and decoded back, in place.
//!
//! This file has the transforms, which rewrite each value in its field, in the column's order when
//! writing and backwards when reading. A columnar section's packer comes after them (see
//! `packing`).

use super::{Codecs, Packer, TableSchema, Transform};
use crate::jit::layout::{self, Field, Place};
use std::iter::repeat;
use std::mem::size_of;

/// Where rows on disk, structs of some size, hold a column. A columnar sstable's section is rows of
/// a single column.
#[derive(Clone)]
pub(super) struct StoredColumn {
    /// Where in the row its field starts.
    pub offset: usize,
    pub field: Field,
    pub codecs: Codecs,
}

/// Each field of a table of `schema`, stored at `offset(field)` in its rows: a column's with its
/// `codecs`, and a flag's bit-packed, where it has a section of its own.
pub(super) fn stored_columns(
    schema: &TableSchema,
    codecs: &[Codecs],
    offset: impl Fn(usize) -> usize,
) -> Vec<StoredColumn> {
    let of_flags = Codecs { transforms: Vec::new(), packer: Some(Packer::Bitpack) };
    let codecs = codecs.iter().cloned().chain(repeat(of_flags));
    let fields = layout::fields(schema).into_iter().zip(codecs).enumerate();
    fields.map(|(f, (field, codecs))| StoredColumn { offset: offset(f), field, codecs }).collect()
}

/// Encodes the values of `columns` in `rows` (structs of `size` bytes) with their transforms, and
/// where each referenced value's bytes start as its difference from the previous row's.
pub(super) fn encode_values(rows: &mut [u8], size: usize, columns: &[StoredColumn]) {
    let numbers = transformed(columns);
    each_number(rows, size, &numbers, |number, value, previous| {
        number.transforms.iter().zip(previous).fold(value, |value, (&transform, previous)| {
            apply(transform, value, previous, number.bits)
        })
    });
}

/// Undoes `encode_values`.
pub(super) fn decode_values(rows: &mut [u8], size: usize, columns: &[StoredColumn]) {
    let numbers = transformed(columns);
    each_number(rows, size, &numbers, |number, value, previous| {
        let steps = number.transforms.iter().zip(previous).rev();
        steps.fold(value, |value, (&transform, previous)| {
            undo(transform, value, previous, number.bits)
        })
    });
}

/// A number in each row that transforms rewrite.
struct Number {
    offset: usize,
    /// Its width, in bytes, at most 16.
    width: usize,
    bits: u32,
    transforms: Vec<Transform>,
}

/// The numbers of `columns` that transforms rewrite: the values of columns with any, and where each
/// referenced value's bytes start, as differences.
fn transformed(columns: &[StoredColumn]) -> Vec<Number> {
    columns
        .iter()
        .filter_map(|column| {
            let (width, transforms) = match column.field.place {
                // A packer needs the starts as they are, to read the values.
                Place::Referenced if column.codecs.packer.is_some() => return None,
                Place::Referenced => (size_of::<u64>(), vec![Transform::Delta]),
                Place::Inline(width) => (width, column.codecs.transforms.clone()),
            };
            #[allow(clippy::cast_possible_truncation)] // at most 16 bytes
            let bits = (width * 8) as u32;
            let number = Number { offset: column.offset, width, bits, transforms };
            (!number.transforms.is_empty()).then_some(number)
        })
        .collect()
}

/// Applies `transform` to `value`, of `bits` bits, and keeps it in `previous` for the next row.
fn apply(transform: Transform, value: u128, previous: &mut u128, bits: u32) -> u128 {
    let encoded = match transform {
        Transform::Delta => value.wrapping_sub(*previous),
        Transform::Xor => value ^ *previous,
        Transform::Zigzag => {
            // Sign-extended from its width, so the sign bit is the top one.
            let signed = (value.cast_signed() << (128 - bits)) >> (128 - bits);
            ((signed << 1) ^ (signed >> 127)).cast_unsigned()
        }
    };
    *previous = value;
    encoded & mask(bits)
}

/// Undoes `apply`.
fn undo(transform: Transform, encoded: u128, previous: &mut u128, bits: u32) -> u128 {
    let value = match transform {
        Transform::Delta => encoded.wrapping_add(*previous),
        Transform::Xor => encoded ^ *previous,
        Transform::Zigzag => (encoded >> 1) ^ 0u128.wrapping_sub(encoded & 1),
    } & mask(bits);
    *previous = value;
    value
}

/// The bits of a number of `bits` bits.
fn mask(bits: u32) -> u128 {
    u128::MAX >> (128 - bits)
}

/// For each of `numbers` in every row of `rows` (structs of `size` bytes), replaces its value with
/// `replace(number, value, previous)`, where `previous` are the values its transforms were given at
/// the previous row, from 0 at the first row. Numbers are unsigned little-endian. One pass over all
/// rows, for the cache.
fn each_number(
    rows: &mut [u8],
    size: usize,
    numbers: &[Number],
    replace: impl Fn(&Number, u128, &mut [u128]) -> u128,
) {
    if numbers.is_empty() {
        return;
    }
    let mut previous: Vec<Vec<u128>> =
        numbers.iter().map(|number| vec![0; number.transforms.len()]).collect();
    for row in rows.chunks_exact_mut(size) {
        for (number, previous) in numbers.iter().zip(&mut previous) {
            let field = &mut row[number.offset..number.offset + number.width];
            let mut bytes = [0; 16];
            bytes[..number.width].copy_from_slice(field);
            let value = replace(number, u128::from_le_bytes(bytes), previous);
            field.copy_from_slice(&value.to_le_bytes()[..number.width]);
        }
    }
}

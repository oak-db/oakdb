//! The codecs: how a column's values are encoded to compress better, and decoded back, in place.
//!
//! The transforms (`DELTA`, `ZIGZAG`, `XOR`) rewrite each value in its field, in the
//! column's order when writing and backwards when reading. `BYTE_SPLIT` then reorders a columnar
//! section's bytes.

use super::{Codec, TableSchema};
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
    pub codecs: Vec<Codec>,
}

impl StoredColumn {
    /// Whether its section's bytes are split (see `split_bytes`).
    pub fn byte_split(&self) -> bool {
        self.codecs.contains(&Codec::ByteSplit)
    }

    /// Its packer that rewrites its whole section, if it has one (see `packing`).
    pub fn packer(&self) -> Option<Codec> {
        let packers = [Codec::Rle, Codec::Bitpack, Codec::Dictionary];
        self.codecs.iter().copied().find(|codec| packers.contains(codec))
    }
}

/// Each field of a table of `schema`, stored at `offset(field)` in its rows: a column's with its
/// `codecs`, and a flag's bit-packed, where it has a section of its own.
pub(super) fn stored_columns(
    schema: &TableSchema,
    codecs: &[Vec<Codec>],
    offset: impl Fn(usize) -> usize,
) -> Vec<StoredColumn> {
    let codecs = codecs.iter().cloned().chain(repeat(vec![Codec::Bitpack]));
    let fields = layout::fields(schema).into_iter().zip(codecs).enumerate();
    fields.map(|(f, (field, codecs))| StoredColumn { offset: offset(f), field, codecs }).collect()
}

/// Encodes the values of `columns` in `rows` (structs of `size` bytes) with their transforms, and
/// where each referenced value's bytes start as its difference from the previous row's.
pub(super) fn encode_values(rows: &mut [u8], size: usize, columns: &[StoredColumn]) {
    let numbers = transformed(columns);
    each_number(rows, size, &numbers, |number, value, previous| {
        number
            .transforms
            .iter()
            .zip(previous)
            .fold(value, |value, (&codec, previous)| transform(codec, value, previous, number.bits))
    });
}

/// Undoes `encode_values`.
pub(super) fn decode_values(rows: &mut [u8], size: usize, columns: &[StoredColumn]) {
    let numbers = transformed(columns);
    each_number(rows, size, &numbers, |number, value, previous| {
        let steps = number.transforms.iter().zip(previous).rev();
        steps.fold(value, |value, (&codec, previous)| undo(codec, value, previous, number.bits))
    });
}

/// Rewrites `values`, each `width` bytes, as byte 0 of every value, then byte 1 of every value, and
/// so on.
pub(super) fn split_bytes(values: &mut [u8], width: usize) {
    let rows = values.len() / width;
    let copy = values.to_vec();
    for (i, value) in copy.chunks_exact(width).enumerate() {
        for (j, &byte) in value.iter().enumerate() {
            values[j * rows + i] = byte;
        }
    }
}

/// Undoes `split_bytes`.
pub(super) fn join_bytes(values: &mut [u8], width: usize) {
    let rows = values.len() / width;
    let copy = values.to_vec();
    for (i, value) in values.chunks_exact_mut(width).enumerate() {
        for (j, byte) in value.iter_mut().enumerate() {
            *byte = copy[j * rows + i];
        }
    }
}

/// A number in each row that transforms rewrite.
struct Number {
    offset: usize,
    /// Its width, in bytes, at most 16.
    width: usize,
    bits: u32,
    transforms: Vec<Codec>,
}

/// The numbers of `columns` that transforms rewrite: the values of columns with any, and where each
/// referenced value's bytes start, always as differences.
fn transformed(columns: &[StoredColumn]) -> Vec<Number> {
    columns
        .iter()
        .filter_map(|column| {
            let (width, transforms) = match column.field.place {
                // Unless a packer, which reads the values themselves, rewrites them.
                Place::Referenced if column.packer().is_some() => return None,
                Place::Referenced => (size_of::<u64>(), vec![Codec::Delta]),
                Place::Inline(width) => {
                    let transforms = column.codecs.iter().filter(|codec| !codec.is_packer());
                    (width, transforms.copied().collect())
                }
            };
            #[allow(clippy::cast_possible_truncation)] // at most 16 bytes
            let bits = (width * 8) as u32;
            let number = Number { offset: column.offset, width, bits, transforms };
            (!number.transforms.is_empty()).then_some(number)
        })
        .collect()
}

/// Applies `codec` to `value`, of `bits` bits, given and updating `previous`, the value it
/// was given at the previous row.
fn transform(codec: Codec, value: u128, previous: &mut u128, bits: u32) -> u128 {
    let encoded = match codec {
        Codec::Delta => value.wrapping_sub(*previous),
        Codec::Xor => value ^ *previous,
        Codec::Zigzag => {
            // Sign-extended from its width, so the sign bit is the top one.
            let signed = (value.cast_signed() << (128 - bits)) >> (128 - bits);
            ((signed << 1) ^ (signed >> 127)).cast_unsigned()
        }
        Codec::ByteSplit | Codec::Rle | Codec::Bitpack | Codec::Dictionary => value,
    };
    *previous = value;
    encoded & mask(bits)
}

/// Undoes `transform`.
fn undo(codec: Codec, encoded: u128, previous: &mut u128, bits: u32) -> u128 {
    let value = match codec {
        Codec::Delta => encoded.wrapping_add(*previous),
        Codec::Xor => encoded ^ *previous,
        Codec::Zigzag => (encoded >> 1) ^ 0u128.wrapping_sub(encoded & 1),
        Codec::ByteSplit | Codec::Rle | Codec::Bitpack | Codec::Dictionary => encoded,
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
/// the previous row, from 0 at the first row. Numbers are unsigned little-endian. One pass over all rows, for the cache.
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

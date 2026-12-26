//! The transforms: codecs that replace each value in its field with one that compresses better,
//! such as its difference from the previous row's. A column's transforms are applied in order when
//! writing, and undone from last to first when reading.
//!
//! Where a referenced value's bytes start only grows, so it's also written as a difference, unless
//! the column has a packer.

use super::fields::StoredColumn;
use super::numbers::{self, mask, signed};
use crate::layout::Place;
use language::schema::Transform;
use std::mem::size_of;

/// Encodes in place the values of `columns` in `rows`, of `row_size` bytes each.
pub(super) fn encode_values(rows: &mut [u8], row_size: usize, columns: &[StoredColumn]) {
    let mut numbers = transformed(columns);
    if numbers.is_empty() {
        return;
    }
    for row in rows.chunks_exact_mut(row_size) {
        for number in &mut numbers {
            let field = &mut row[number.offset..number.offset + number.width];
            let mut value = numbers::read(field);
            for step in &mut number.steps {
                value = apply(step, value, number.bits);
            }
            numbers::write(value, field);
        }
    }
}

/// Undoes `encode_values`.
pub(super) fn decode_values(rows: &mut [u8], row_size: usize, columns: &[StoredColumn]) {
    let mut numbers = transformed(columns);
    if numbers.is_empty() {
        return;
    }
    for row in rows.chunks_exact_mut(row_size) {
        for number in &mut numbers {
            let field = &mut row[number.offset..number.offset + number.width];
            let mut value = numbers::read(field);
            for step in number.steps.iter_mut().rev() {
                value = undo(step, value, number.bits);
            }
            numbers::write(value, field);
        }
    }
}

/// A number in each row that transforms replace.
struct Number {
    /// Where in the row it starts.
    offset: usize,
    /// In bytes, at most 16.
    width: usize,
    bits: u32,
    /// At least one.
    steps: Vec<Step>,
}

struct Step {
    transform: Transform,
    /// What the transform was applied to in the previous row; 0 in the first.
    previous: u128,
}

/// The numbers of `columns` to transform: the values of those with transforms, and where each
/// referenced value starts.
fn transformed(columns: &[StoredColumn]) -> Vec<Number> {
    let mut numbers = Vec::new();
    for column in columns {
        let (width, transforms) = match column.field.place {
            Place::Inline(width) => (width, column.codecs.transforms.as_slice()),
            // The packer runs next, and needs to know where the values are.
            Place::Referenced if column.codecs.packer.is_some() => continue,
            Place::Referenced => (size_of::<u64>(), [Transform::Delta].as_slice()),
        };
        if transforms.is_empty() {
            continue;
        }
        let bits = u32::try_from(width * 8).expect("at most 128 bits");
        let steps = transforms.iter().map(|&transform| Step { transform, previous: 0 }).collect();
        numbers.push(Number { offset: column.offset, width, bits, steps });
    }
    numbers
}

/// Applies `step` to `value`, of `bits` bits.
fn apply(step: &mut Step, value: u128, bits: u32) -> u128 {
    let encoded = match step.transform {
        Transform::Delta => value.wrapping_sub(step.previous),
        Transform::Xor => value ^ step.previous,
        // 0, -1, 1, -2, 2… become 0, 1, 2, 3, 4…
        Transform::Zigzag => {
            let value = signed(value, bits);
            ((value << 1) ^ (value >> 127)).cast_unsigned()
        }
    };
    step.previous = value;
    encoded & mask(bits)
}

/// Undoes `apply`.
fn undo(step: &mut Step, encoded: u128, bits: u32) -> u128 {
    let value = match step.transform {
        Transform::Delta => encoded.wrapping_add(step.previous),
        Transform::Xor => encoded ^ step.previous,
        Transform::Zigzag => (encoded >> 1) ^ 0u128.wrapping_sub(encoded & 1),
    };
    let value = value & mask(bits);
    step.previous = value;
    value
}

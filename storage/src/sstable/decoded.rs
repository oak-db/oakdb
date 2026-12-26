//! A section as it's read: decoded in place, its values checked, and its referenced fields pointing
//! at their bytes. It's the same for both formats, rows (`rows`) and columns (`columns`).

use super::corrupt;
use super::transforms::{StoredColumn, decode_values};
use crate::layout::{Field, Place};
use crate::row;
use language::types::DataType;
use std::io;
use std::ops::{Deref, Range};

/// A decoded section, whose referenced fields point into its own bytes. Moving it is fine, as they
/// stay where they are on the heap; nothing can change or take them.
pub struct Decoded(Vec<u8>);

impl Deref for Decoded {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl Decoded {
    /// Decodes `bytes` in place. At `rows` it has structs of `row_size` bytes that hold `columns`,
    /// and from `text` on, after them, the bytes of the referenced ones.
    ///
    /// # Errors
    /// As `check_field`.
    ///
    /// # Panics
    /// If `bytes` ends before `text`, or `rows` after it.
    pub(super) fn new(
        mut bytes: Vec<u8>,
        rows: Range<usize>,
        row_size: usize,
        columns: &[StoredColumn],
        text: usize,
    ) -> io::Result<Decoded> {
        let (before, text) = bytes.split_at_mut(text);
        let rows = &mut before[rows];
        decode_values(rows, row_size, columns);
        let checked: Vec<&StoredColumn> =
            columns.iter().filter(|column| needs_check(column.field)).collect();
        if !checked.is_empty() {
            for row in rows.chunks_exact_mut(row_size) {
                for column in &checked {
                    check_field(&mut row[column.offset..], column.field, text)?;
                }
            }
        }
        Ok(Decoded(bytes))
    }

    /// A section of deleted flags, which are stored as they're read.
    pub(super) fn of_flags(flags: Vec<u8>) -> Decoded {
        Decoded(flags)
    }
}

/// Whether `check_field` has anything to check in `field`: a referenced field, or an inline `TEXT`
/// or `BLOB`.
fn needs_check(field: Field) -> bool {
    field.place == Place::Referenced || field.is_inline_bytes()
}

/// Checks a field read from disk, at the start of `bytes`, if `needs_check`. A referenced field is
/// two `u64`s: the offset of its bytes in `referenced`, and how many they are. It's pointed at its
/// bytes instead (see `layout`). An inline `TEXT` or `BLOB` must be no longer than its field,
/// and a `TEXT`'s bytes must be UTF-8.
fn check_field(bytes: &mut [u8], field: Field, referenced: &[u8]) -> io::Result<()> {
    let is_text = field.data_type == DataType::Text;
    match field.place {
        Place::Inline(n) if field.is_inline_bytes() => {
            let len = u32::from_le_bytes(bytes[..row::INLINE_LEN].try_into().expect("a u32"));
            if len as usize > n - row::INLINE_LEN {
                return Err(corrupt("an inline value is longer than its field"));
            }
            if is_text {
                std::str::from_utf8(row::inline_bytes(&bytes[..n]))
                    .map_err(|_| corrupt("an inline TEXT isn't UTF-8"))?;
            }
        }
        Place::Inline(_) => {}
        Place::Referenced => {
            let start = u64::from_le_bytes(bytes[..8].try_into().expect("a u64"));
            let len = u64::from_le_bytes(bytes[8..16].try_into().expect("a u64"));
            let end = start.checked_add(len).filter(|&end| end <= referenced.len() as u64);
            let Some(end) = end else {
                return Err(corrupt("a referenced value is out of bounds"));
            };
            #[allow(clippy::cast_possible_truncation)] // `end` is within `referenced.len()`
            let (start, end) = (start as usize, end as usize);
            if is_text {
                std::str::from_utf8(&referenced[start..end])
                    .map_err(|_| corrupt("a string isn't UTF-8"))?;
            }
            let pointer = (referenced.as_ptr() as usize + start).to_le_bytes();
            bytes[..pointer.len()].copy_from_slice(&pointer);
        }
    }
    Ok(())
}

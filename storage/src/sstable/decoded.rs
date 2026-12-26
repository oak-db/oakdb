//! A decoded section, of either format, ready to be read in place: its transforms are undone, its
//! strings are checked, and its referenced fields point at their bytes.

use super::corrupt;
use super::fields::{StoredColumn, read_reference};
use super::transforms::decode_values;
use crate::layout::{Field, Place};
use crate::row;
use language::types::DataType;
use std::io;
use std::ops::{Deref, Range};

/// A section's bytes. The referenced fields point into them, which is safe because they can't be
/// changed or taken out, and don't move on the heap when the `Decoded` is moved.
pub struct Decoded(Vec<u8>);

impl Deref for Decoded {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl Decoded {
    /// Decodes `bytes` in place. Its rows, of `row_size` bytes each, are at `rows` and hold
    /// `columns`. The text starts at `text`, after the rows.
    ///
    /// # Errors
    /// If a string is out of bounds or not UTF-8.
    ///
    /// # Panics
    /// If `bytes` ends before `text`, or `rows` ends after it.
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

    /// A section of deleted flags, which need no decoding.
    pub(super) fn of_flags(flags: Vec<u8>) -> Decoded {
        Decoded(flags)
    }
}

/// Whether `check_field` has anything to do for `field`: it does for a `TEXT` or `BLOB`.
fn needs_check(field: Field) -> bool {
    field.place == Place::Referenced || field.is_inline_bytes()
}

/// Checks the `field` at the start of `bytes`: a `TEXT` or `BLOB` must be within its field or
/// `text`, and a `TEXT` must be UTF-8. Then points a referenced one at its bytes in `text`.
fn check_field(bytes: &mut [u8], field: Field, text: &[u8]) -> io::Result<()> {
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
            let (start, len) = read_reference(bytes);
            let end = match start.checked_add(len) {
                Some(end) if end <= text.len() as u64 => end,
                _ => return Err(corrupt("a referenced value is out of bounds")),
            };
            #[allow(clippy::cast_possible_truncation)] // both are within `text.len()`
            let (start, end) = (start as usize, end as usize);
            if is_text {
                std::str::from_utf8(&text[start..end])
                    .map_err(|_| corrupt("a string isn't UTF-8"))?;
            }
            // The length stays where it is, as `layout` puts it in the same place.
            let pointer = (text.as_ptr() as usize + start).to_le_bytes();
            bytes[..pointer.len()].copy_from_slice(&pointer);
        }
    }
    Ok(())
}

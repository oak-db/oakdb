//! A decoded section, of either format, ready to be read in place: its transforms are undone, its
//! strings are checked, and its referenced fields point at their bytes.

use super::corrupt;
use super::fields::{StoredColumn, read_reference};
use super::transforms::decode_values;
use crate::row::Layout;
use crate::row::field::{self, Field};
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
    /// Decodes `bytes` in place. Its rows are at `rows` and hold `columns`, laid out as `layout`. The
    /// text starts at `text`, after the rows.
    ///
    /// # Errors
    /// If a string is out of bounds or not UTF-8.
    ///
    /// # Panics
    /// If `bytes` ends before `text`, or `rows` ends after it.
    pub(super) fn new(
        mut bytes: Vec<u8>,
        rows: Range<usize>,
        layout: &Layout,
        columns: &[StoredColumn],
        text: usize,
    ) -> io::Result<Decoded> {
        let (before, text) = bytes.split_at_mut(text);
        let rows = &mut before[rows];
        decode_values(rows, layout, columns);

        let mut checked = Vec::new();
        for (column, &offset) in columns.iter().zip(&layout.offsets) {
            if needs_check(column.field) {
                checked.push((offset, column.field));
            }
        }
        if !checked.is_empty() {
            for row in rows.chunks_exact_mut(layout.size) {
                for &(offset, field) in &checked {
                    check_field(&mut row[offset..], field, text)?;
                }
            }
        }
        Ok(Decoded(bytes))
    }
}

/// Whether `check_field` has anything to do for `field`: it does for a `TEXT` or `BLOB`.
fn needs_check(field: Field) -> bool {
    field.data_type().bits().is_none()
}

/// Checks the `field` at the start of `bytes`: a `TEXT` or `BLOB` must be within its field or
/// `text`, and a `TEXT` must be UTF-8. Then points a referenced one at its bytes in `text`.
fn check_field(bytes: &mut [u8], field: Field, text: &[u8]) -> io::Result<()> {
    match field {
        Field::Inline(data_type, size) if field.is_inline_bytes() => {
            let len = u32::from_le_bytes(bytes[..field::INLINE_LEN].try_into().expect("a u32"));
            if len as usize > size - field::INLINE_LEN {
                return Err(corrupt("an inline value is longer than its field"));
            }
            if data_type == DataType::Text {
                std::str::from_utf8(field::inline_bytes(bytes))
                    .map_err(|_| corrupt("an inline TEXT isn't UTF-8"))?;
            }
        }
        Field::Inline(..) => {}
        Field::Reference(data_type) => {
            let (start, len) = read_reference(bytes);
            let end = match start.checked_add(len.into()) {
                Some(end) if end <= text.len() as u64 => end,
                _ => return Err(corrupt("a referenced value is out of bounds")),
            };
            #[allow(clippy::cast_possible_truncation)] // both are within `text.len()`
            let (start, end) = (start as usize, end as usize);
            if data_type == DataType::Text {
                std::str::from_utf8(&text[start..end])
                    .map_err(|_| corrupt("a string isn't UTF-8"))?;
            }
            // The length stays where it is, as `row` puts it in the same place.
            let pointer = (text.as_ptr() as usize + start).to_le_bytes();
            bytes[..pointer.len()].copy_from_slice(&pointer);
        }
    }
    Ok(())
}

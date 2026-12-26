//! The packers: codecs that write a column's whole section in another shape, smaller or easier to
//! compress. Each has a file of its own, with a `pack` and an `unpack`.
//!
//! They work on items, one per row: the row's field, or the bytes of a referenced `TEXT` or `BLOB`.
//! `RLE` and `DICTIONARY` write an item once for many rows. Unpacked, those rows point at the same
//! bytes, so the section also takes less memory.

mod bitpack;
mod byte_split;
mod dictionary;
mod rle;

use super::fields::{REFERENCE_SIZE, read_reference, write_reference};
use crate::format::Reader;
use language::schema::Packer;
use std::io;

/// Packs `values`. Also returns the size of the section unpacked.
pub(super) fn pack(packer: Packer, values: &Values) -> (Vec<u8>, usize) {
    let mut packing = Packing { bytes: Vec::new(), referenced: values.text.is_some(), text_len: 0 };
    match packer {
        Packer::ByteSplit => byte_split::pack(values, &mut packing),
        Packer::Rle => rle::pack(values, &mut packing),
        Packer::Bitpack => bitpack::pack(values, &mut packing),
        Packer::Dictionary => dictionary::pack(values, &mut packing),
    }
    (packing.bytes, values.fields.len() + packing.text_len)
}

/// Undoes `pack`: returns the section's `rows` fields, of `width` bytes each, then its text. The
/// manifest says they take `size` bytes, and whether they're `referenced` comes from the schema.
///
/// # Errors
/// If `bytes` isn't a section packed with `packer`.
pub(super) fn unpack(
    packer: Packer,
    bytes: &[u8],
    rows: usize,
    width: usize,
    referenced: bool,
    size: usize,
) -> io::Result<Vec<u8>> {
    let reader = Reader::new("sstable", bytes);
    let text_at = match rows.checked_mul(width) {
        Some(fields) if fields <= size => fields,
        _ => return Err(reader.corrupt("a section is smaller than its rows")),
    };
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(size).is_err() {
        return Err(reader.corrupt("there's no memory for it"));
    }
    bytes.resize(text_at, 0);
    let mut unpacking = Unpacking { reader, bytes, rows, width, text_at, size, referenced };
    match packer {
        Packer::ByteSplit => byte_split::unpack(&mut unpacking)?,
        Packer::Rle => rle::unpack(&mut unpacking)?,
        Packer::Bitpack => bitpack::unpack(&mut unpacking)?,
        Packer::Dictionary => dictionary::unpack(&mut unpacking)?,
    }
    unpacking.reader.finish()?;
    Ok(unpacking.bytes)
}

/// The values to pack, as a section has them without a packer.
pub(super) struct Values<'a> {
    /// A field of `width` bytes per row.
    pub fields: &'a [u8],
    pub width: usize,
    /// The bytes that the fields refer to, if they're referenced.
    pub text: Option<&'a [u8]>,
}

impl Values<'_> {
    fn rows(&self) -> usize {
        self.fields.len() / self.width
    }

    /// Row `i`'s item.
    fn item(&self, i: usize) -> &[u8] {
        let field = &self.fields[i * self.width..(i + 1) * self.width];
        let Some(text) = self.text else { return field };
        let (start, len) = read_reference(field);
        #[allow(clippy::cast_possible_truncation)] // within `text`, which is in memory
        let (start, len) = (start as usize, len as usize);
        &text[start..start + len]
    }
}

/// A section being packed.
struct Packing {
    bytes: Vec<u8>,
    /// Whether the items are the bytes of referenced values.
    referenced: bool,
    /// How many bytes of text the section has unpacked.
    text_len: usize,
}

impl Packing {
    /// Writes how many of something come next.
    fn count(&mut self, count: usize) {
        self.bytes.extend_from_slice(&(count as u64).to_le_bytes());
    }

    /// Writes an item, after its length if it's the bytes of a referenced value.
    fn item(&mut self, item: &[u8]) {
        if self.referenced {
            self.count(item.len());
            self.text_len += item.len();
        }
        self.bytes.extend_from_slice(item);
    }
}

/// A section being unpacked.
struct Unpacking<'a> {
    /// What's left of the packed section.
    reader: Reader<'a>,
    /// The section unpacked: its fields, which are zeroes until they're set, then its text so far.
    bytes: Vec<u8>,
    rows: usize,
    /// The size of a field.
    width: usize,
    /// Where the text starts in `bytes`.
    text_at: usize,
    /// How many bytes the section takes unpacked, as the manifest says.
    size: usize,
    referenced: bool,
}

impl Unpacking<'_> {
    /// Reads what `Packing::count` wrote.
    fn count(&mut self) -> io::Result<usize> {
        let count = self.reader.u64()?;
        usize::try_from(count).map_err(|_| self.reader.corrupt("a count is too large"))
    }

    /// Reads what `Packing::item` wrote, and returns the field of the rows that have it. The bytes
    /// of a referenced value are added to the text.
    fn item(&mut self) -> io::Result<Vec<u8>> {
        if !self.referenced {
            return Ok(self.reader.take(self.width)?.to_vec());
        }
        let len = self.count()?;
        let value = self.reader.take(len)?;
        if u32::try_from(len).is_err() {
            return Err(self.reader.corrupt("a value is too long"));
        }
        if self.bytes.len() + len > self.size {
            return Err(self.reader.corrupt("its text is longer than the manifest says"));
        }
        let start = self.bytes.len() - self.text_at;
        self.bytes.extend_from_slice(value);
        let mut field = vec![0; REFERENCE_SIZE];
        write_reference(start, len, &mut field);
        Ok(field)
    }

    /// Sets row `i`'s field.
    fn set(&mut self, i: usize, field: &[u8]) {
        self.bytes[i * self.width..(i + 1) * self.width].copy_from_slice(field);
    }
}

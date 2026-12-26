//! The packers: a column's section, its values and text, written in another shape, and unpacked back
//! into the one it has without them.
//!
//! Each works on a row's item: its field, or for a referenced `TEXT` or `BLOB`, its bytes. Unpacked,
//! rows with the same `TEXT` or `BLOB` point at the same bytes, so the section takes less memory.

use crate::format::Reader;
use language::schema::Packer;
use std::collections::HashMap;
use std::io;
use std::mem::size_of;

/// How many rows `BITPACK` packs together, each group with its own least value and width.
const GROUP: usize = 1024;

/// A column's values, as a section lays them out: `rows` fields of `width` bytes. A referenced one's
/// are where its bytes start in `text`, and how many they are.
pub(super) struct Values<'a> {
    pub fields: &'a [u8],
    pub width: usize,
    /// Its bytes, if it's a referenced `TEXT` or `BLOB`.
    pub text: Option<&'a [u8]>,
}

impl Values<'_> {
    fn rows(&self) -> usize {
        self.fields.len() / self.width
    }

    /// Row `i`'s item: its field, or a referenced value's bytes.
    fn item(&self, i: usize) -> &[u8] {
        let field = &self.fields[i * self.width..(i + 1) * self.width];
        match self.text {
            None => field,
            Some(text) => {
                #[allow(clippy::cast_possible_truncation)] // within `text`, which is in memory
                let number = |at: usize| u64_at(field, at) as usize;
                let start = number(0);
                &text[start..start + number(size_of::<u64>())]
            }
        }
    }
}

/// `values` packed with `packer`, and the size of the section unpacked.
pub(super) fn pack(packer: Packer, values: &Values) -> (Vec<u8>, usize) {
    let mut bytes = Vec::new();
    let text = match packer {
        Packer::ByteSplit => {
            split_bytes(values, &mut bytes);
            0
        }
        Packer::Rle => rle(values, &mut bytes),
        Packer::Bitpack => {
            bitpack(values, &mut bytes);
            0
        }
        Packer::Dictionary => dictionary(values, &mut bytes),
    };
    (bytes, values.fields.len() + text)
}

/// Undoes `pack`: `bytes` as a section of `rows` fields of `width` bytes, referenced ones if
/// `referenced`, then their text. It's `size` bytes, as the manifest says.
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
    let mut reader = Reader::new("sstable", bytes);
    let fields = rows.checked_mul(width).filter(|&fields| fields <= size);
    let fields = fields.ok_or_else(|| reader.corrupt("a section is smaller than its rows"))?;
    let mut section = Unpacking { bytes: Vec::new(), fields, width, size, referenced };
    section
        .bytes
        .try_reserve_exact(size)
        .map_err(|_| reader.corrupt("there's no memory for it"))?;
    section.bytes.resize(fields, 0);
    match packer {
        Packer::ByteSplit => join_bytes(&mut reader, &mut section, rows)?,
        Packer::Rle => unrle(&mut reader, &mut section, rows)?,
        Packer::Bitpack => unbitpack(&mut reader, &mut section, rows)?,
        Packer::Dictionary => undictionary(&mut reader, &mut section, rows)?,
    }
    reader.finish()?;
    Ok(section.bytes)
}

/// Byte 0 of every field, then byte 1 of every field, and so on.
fn split_bytes(values: &Values, packed: &mut Vec<u8>) {
    let rows = values.rows();
    packed.resize(values.fields.len(), 0);
    for (i, field) in values.fields.chunks_exact(values.width).enumerate() {
        for (j, &byte) in field.iter().enumerate() {
            packed[j * rows + i] = byte;
        }
    }
}

fn join_bytes(reader: &mut Reader, section: &mut Unpacking, rows: usize) -> io::Result<()> {
    let split = reader.take(section.fields)?;
    for (i, field) in section.bytes.chunks_exact_mut(section.width).enumerate() {
        for (j, byte) in field.iter_mut().enumerate() {
            *byte = split[j * rows + i];
        }
    }
    Ok(())
}

/// Each run of equal items: how many rows it has, then the item once.
fn rle(values: &Values, packed: &mut Vec<u8>) -> usize {
    let mut runs: Vec<(u32, &[u8])> = Vec::new();
    for i in 0..values.rows() {
        let item = values.item(i);
        match runs.last_mut() {
            Some((len, last)) if *last == item && *len < u32::MAX => *len += 1,
            _ => runs.push((1, item)),
        }
    }
    packed.extend_from_slice(&(runs.len() as u64).to_le_bytes());
    for (len, _) in &runs {
        packed.extend_from_slice(&len.to_le_bytes());
    }
    put_items(values, runs.iter().map(|(_, item)| *item), packed)
}

fn unrle(reader: &mut Reader, section: &mut Unpacking, rows: usize) -> io::Result<()> {
    let runs = count(reader)?;
    let lengths =
        reader.take(runs.checked_mul(4).ok_or_else(|| reader.corrupt("too many runs"))?)?;
    let mut row = 0;
    for len in lengths.chunks_exact(4) {
        let len = u32::from_le_bytes(len.try_into().expect("4 bytes")) as usize;
        let end = row + len;
        if end > rows {
            return Err(reader.corrupt("its runs have more rows than it"));
        }
        let item = section.item(reader)?;
        for i in row..end {
            section.set(i, &item);
        }
        row = end;
    }
    if row != rows {
        return Err(reader.corrupt("its runs have fewer rows than it"));
    }
    Ok(())
}

/// Each distinct item once, in the order they first appear, then each row's place in that list,
/// in 1, 2 or 4 bytes.
fn dictionary(values: &Values, packed: &mut Vec<u8>) -> usize {
    let mut distinct: HashMap<&[u8], u32> = HashMap::new();
    let mut items = Vec::new();
    let codes: Vec<u32> = (0..values.rows())
        .map(|i| {
            let item = values.item(i);
            *distinct.entry(item).or_insert_with(|| {
                items.push(item);
                u32::try_from(items.len() - 1).expect("fewer than 2^32 rows")
            })
        })
        .collect();
    packed.extend_from_slice(&(items.len() as u64).to_le_bytes());
    let text = put_items(values, items.iter().copied(), packed);
    let width = code_width(items.len());
    for code in codes {
        packed.extend_from_slice(&code.to_le_bytes()[..width]);
    }
    text
}

fn undictionary(reader: &mut Reader, section: &mut Unpacking, rows: usize) -> io::Result<()> {
    let len = count(reader)?;
    let items = (0..len).map(|_| section.item(reader)).collect::<io::Result<Vec<_>>>()?;
    let width = code_width(len);
    let codes = rows.checked_mul(width).ok_or_else(|| reader.corrupt("too many rows"))?;
    for (i, code) in reader.take(codes)?.chunks_exact(width).enumerate() {
        let mut bytes = [0; 4];
        bytes[..width].copy_from_slice(code);
        let item = items.get(u32::from_le_bytes(bytes) as usize);
        section.set(i, item.ok_or_else(|| reader.corrupt("a row's code has no value"))?);
    }
    Ok(())
}

/// How many bytes a code of a dictionary of `count` items takes.
fn code_width(count: usize) -> usize {
    if count <= 0x100 {
        1
    } else if count <= 0x1_0000 {
        2
    } else {
        4
    }
}

/// Groups of `GROUP` rows, each as its least value, how many bits its others take above it, then
/// those bits. The least value is the least as signed numbers or as unsigned ones, whichever leaves
/// the fewer bits, as the arithmetic wraps either way.
fn bitpack(values: &Values, packed: &mut Vec<u8>) {
    let width = values.width;
    let bits = u32::try_from(width * 8).expect("a number's width");
    let mask = u128::MAX >> (128 - bits);
    for group in values.fields.chunks(GROUP * width) {
        let numbers: Vec<u128> = group.chunks_exact(width).map(read).collect();
        let signed = |n: u128| (n.cast_signed() << (128 - bits)) >> (128 - bits);
        let (unsigned_min, unsigned_max) = min_max(numbers.iter().copied());
        let (signed_min, signed_max) = min_max(numbers.iter().map(|&n| signed(n)));
        let unsigned_range = unsigned_max - unsigned_min;
        let signed_range = signed_max.wrapping_sub(signed_min).cast_unsigned();
        let min = if signed_range < unsigned_range {
            signed_min.cast_unsigned() & mask
        } else {
            unsigned_min
        };
        let range = signed_range.min(unsigned_range);
        let used = 128 - range.leading_zeros();
        packed.extend_from_slice(&min.to_le_bytes()[..width]);
        packed.push(u8::try_from(used).expect("at most 64 bits"));
        let (mut pending, mut pending_bits) = (0u128, 0);
        for number in numbers {
            pending |= (number.wrapping_sub(min) & mask) << pending_bits;
            pending_bits += used;
            while pending_bits >= 8 {
                packed.push(pending.to_le_bytes()[0]);
                pending >>= 8;
                pending_bits -= 8;
            }
        }
        if pending_bits > 0 {
            packed.push(pending.to_le_bytes()[0]);
        }
    }
}

fn unbitpack(reader: &mut Reader, section: &mut Unpacking, rows: usize) -> io::Result<()> {
    let width = section.width;
    let bits = u32::try_from(width * 8).map_err(|_| reader.corrupt("a field is too wide"))?;
    let mask = u128::MAX >> (128 - bits);
    for start in (0..rows).step_by(GROUP) {
        let count = GROUP.min(rows - start);
        let min = read(reader.take(width)?);
        let used = u32::from(reader.u8()?);
        if used > bits.min(64) {
            return Err(reader.corrupt("a group's values are wider than their field"));
        }
        let bytes = reader.take((count * used as usize).div_ceil(8))?;
        let (mut pending, mut pending_bits, mut next) = (0u128, 0, bytes.iter());
        for i in start..start + count {
            while pending_bits < used {
                pending |=
                    u128::from(*next.next().expect("enough bytes for the group")) << pending_bits;
                pending_bits += 8;
            }
            let offset = if used == 0 { 0 } else { pending & (u128::MAX >> (128 - used)) };
            pending >>= used;
            pending_bits -= used;
            let number = min.wrapping_add(offset) & mask;
            section.bytes[i * width..(i + 1) * width]
                .copy_from_slice(&number.to_le_bytes()[..width]);
        }
    }
    Ok(())
}

/// The least and greatest of `numbers`.
fn min_max<T: Ord + Copy + Default>(numbers: impl Iterator<Item = T> + Clone) -> (T, T) {
    let min = numbers.clone().min().unwrap_or_default();
    (min, numbers.max().unwrap_or_default())
}

/// A count, written as a `u64`.
fn count(reader: &mut Reader) -> io::Result<usize> {
    let count = reader.u64()?;
    usize::try_from(count).map_err(|_| reader.corrupt("a count is too large"))
}

/// A little-endian number of up to 16 bytes.
fn read(bytes: &[u8]) -> u128 {
    let mut number = [0; 16];
    number[..bytes.len()].copy_from_slice(bytes);
    u128::from_le_bytes(number)
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + size_of::<u64>()].try_into().expect("8 bytes"))
}

/// Writes `items`: fields as they are, or a referenced value's length and then its bytes. Returns
/// how many bytes of text they take unpacked.
fn put_items<'a>(
    values: &Values,
    items: impl Iterator<Item = &'a [u8]>,
    packed: &mut Vec<u8>,
) -> usize {
    let mut text = 0;
    for item in items {
        if values.text.is_some() {
            packed.extend_from_slice(&(item.len() as u64).to_le_bytes());
            text += item.len();
        }
        packed.extend_from_slice(item);
    }
    text
}

/// A section being unpacked: its fields, then its text.
struct Unpacking {
    bytes: Vec<u8>,
    /// Where the text starts.
    fields: usize,
    width: usize,
    /// Its size, as the manifest says; it mustn't grow past it.
    size: usize,
    referenced: bool,
}

impl Unpacking {
    /// Reads an item, as `put_items` wrote it. A referenced value's bytes are added to the text, and
    /// it's returned as the field that points at them.
    fn item(&mut self, reader: &mut Reader) -> io::Result<Vec<u8>> {
        if !self.referenced {
            return Ok(reader.take(self.width)?.to_vec());
        }
        let len = count(reader)?;
        let bytes = reader.take(len)?;
        if self.bytes.len() + len > self.size {
            return Err(reader.corrupt("its text is longer than the manifest says"));
        }
        let start = self.bytes.len() - self.fields;
        self.bytes.extend_from_slice(bytes);
        let mut field = (start as u64).to_le_bytes().to_vec();
        field.extend_from_slice(&(len as u64).to_le_bytes());
        Ok(field)
    }

    /// Sets row `i`'s field to `field`.
    fn set(&mut self, i: usize, field: &[u8]) {
        self.bytes[i * self.width..(i + 1) * self.width].copy_from_slice(field);
    }
}

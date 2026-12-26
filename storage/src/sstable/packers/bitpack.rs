//! `BITPACK`: each number as how far it is above the least one near it, in as few bits as that
//! takes. The rows are packed in groups of `GROUP`, each with its own least number and width:
//!
//! ```text
//! [least: as wide as a field][bits per number: u8]
//! [each number minus the least, back to back, from the lowest bit of each byte up]
//! ```

use super::{Packing, Unpacking, Values};
use crate::sstable::numbers::{self, mask, signed};
use std::io;

/// How many rows a group has; the last one may have fewer.
const GROUP: usize = 1024;

pub(super) fn pack(values: &Values, packing: &mut Packing) {
    let width = values.width;
    let bits = u32::try_from(width * 8).expect("a number's width");
    let field_mask = mask(bits);
    for group in values.fields.chunks(GROUP * width) {
        let group: Vec<u128> = group.chunks_exact(width).map(numbers::read).collect();
        let (least, used) = least_and_bits(&group, bits);
        packing.bytes.extend_from_slice(&least.to_le_bytes()[..width]);
        packing.bytes.push(u8::try_from(used).expect("at most 64 bits"));
        // The low `pending_bits` of `pending` are still to write.
        let (mut pending, mut pending_bits) = (0u128, 0);
        for number in group {
            pending |= (number.wrapping_sub(least) & field_mask) << pending_bits;
            pending_bits += used;
            while pending_bits >= 8 {
                packing.bytes.push(pending.to_le_bytes()[0]);
                pending >>= 8;
                pending_bits -= 8;
            }
        }
        if pending_bits > 0 {
            packing.bytes.push(pending.to_le_bytes()[0]);
        }
    }
}

pub(super) fn unpack(unpacking: &mut Unpacking) -> io::Result<()> {
    let width = unpacking.width;
    let Ok(bits) = u32::try_from(width * 8) else {
        return Err(unpacking.reader.corrupt("a field is too wide"));
    };
    let field_mask = mask(bits);
    for start in (0..unpacking.rows).step_by(GROUP) {
        let end = unpacking.rows.min(start + GROUP);
        let least = numbers::read(unpacking.reader.take(width)?);
        let used = u32::from(unpacking.reader.u8()?);
        if used > bits.min(64) {
            return Err(unpacking.reader.corrupt("a group's values are wider than their field"));
        }
        let packed = unpacking.reader.take(((end - start) * used as usize).div_ceil(8))?;
        let mut packed = packed.iter();
        let used_mask = if used == 0 { 0 } else { mask(used) };
        // The low `pending_bits` of `pending` were read, but belong to the next numbers.
        let (mut pending, mut pending_bits) = (0u128, 0);
        for i in start..end {
            while pending_bits < used {
                let byte = *packed.next().expect("enough bytes for the group");
                pending |= u128::from(byte) << pending_bits;
                pending_bits += 8;
            }
            let number = least.wrapping_add(pending & used_mask) & field_mask;
            unpacking.set(i, &number.to_le_bytes()[..width]);
            pending >>= used;
            pending_bits -= used;
        }
    }
    Ok(())
}

/// The least number of a `group`, whose numbers have `bits` bits, and how many bits the others take
/// above it. It's the least as signed or as unsigned numbers, whichever takes fewer bits: adding
/// to it wraps around, so `unpack` needn't know which.
fn least_and_bits(group: &[u128], bits: u32) -> (u128, u32) {
    let (mut unsigned_min, mut unsigned_max) = (u128::MAX, 0);
    let (mut signed_min, mut signed_max) = (i128::MAX, i128::MIN);
    for &number in group {
        unsigned_min = unsigned_min.min(number);
        unsigned_max = unsigned_max.max(number);
        signed_min = signed_min.min(signed(number, bits));
        signed_max = signed_max.max(signed(number, bits));
    }
    let unsigned_range = unsigned_max - unsigned_min;
    let signed_range = signed_max.wrapping_sub(signed_min).cast_unsigned();
    if signed_range < unsigned_range {
        (signed_min.cast_unsigned() & mask(bits), 128 - signed_range.leading_zeros())
    } else {
        (unsigned_min, 128 - unsigned_range.leading_zeros())
    }
}

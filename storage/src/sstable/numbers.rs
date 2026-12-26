//! The little-endian numbers in the fields of an sstable, of up to 16 bytes. The codecs handle all
//! of them as a `u128`, whatever their type.

/// The number in `field`, which it fills.
#[inline]
pub(super) fn read(field: &[u8]) -> u128 {
    let mut bytes = [0; 16];
    bytes[..field.len()].copy_from_slice(field);
    u128::from_le_bytes(bytes)
}

/// Writes the low bytes of `number` into `field`, as many as it has.
#[inline]
pub(super) fn write(number: u128, field: &mut [u8]) {
    field.copy_from_slice(&number.to_le_bytes()[..field.len()]);
}

/// A number with its low `bits` bits set, at least 1.
#[inline]
pub(super) fn mask(bits: u32) -> u128 {
    u128::MAX >> (128 - bits)
}

/// The signed number whose low `bits` bits are `number`'s.
#[inline]
pub(super) fn signed(number: u128, bits: u32) -> i128 {
    (number.cast_signed() << (128 - bits)) >> (128 - bits)
}

//! Keys as bytes in the keys' order: comparing two keys' bytes gives what comparing the keys does.
//! The manifest stores each sstable's smallest and largest keys this way, cut short (see `bound`),
//! so a long key doesn't make the manifest long.
//!
//! | Type                   | Bytes                                                        |
//! |------------------------|--------------------------------------------------------------|
//! | unsigned, `TIME`       | big-endian                                                   |
//! | signed                 | big-endian, sign bit flipped                                 |
//! | float                  | its bits big-endian: positive, sign bit flipped; negative,   |
//! |                        | every bit flipped (the order of `total_cmp`)                 |
//! | `BOOL`                 | 0 or 1                                                       |
//! | `TEXT`                 | its UTF-8, as it is                                          |
//! | `BLOB`                 | its bytes, as they are                                       |
//!
//! A key is one column, so a `TEXT` or `BLOB` needs no end. A key of several columns would have to
//! end each but the last, so the next column's bytes don't read as more of it.

use crate::row::ValueRef;

/// The most bytes a bound keeps.
const MAX_BOUND: usize = 64;

/// `key`'s bytes cut to their first `MAX_BOUND`, as the manifest stores them. Cutting keeps order:
/// `a <= b` means `cut(a) <= cut(b)`. So no key comes before its sstable's smallest key cut, and
/// no key cut comes after its largest key cut.
pub(super) fn bound(key: ValueRef<'_>) -> Vec<u8> {
    cut(encode(key, &mut [0; 8])).to_vec()
}

/// The first `MAX_BOUND` of `bytes`.
fn cut(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes.len().min(MAX_BOUND)]
}

/// `key`'s bytes (see the module's doc): a number's written into `buffer`, which holds the widest
/// (8 bytes), and a `TEXT`'s or `BLOB`'s are its own, so encoding allocates nothing.
pub(super) fn encode<'a>(key: ValueRef<'a>, buffer: &'a mut [u8; 8]) -> &'a [u8] {
    macro_rules! put {
        ($big_endian:expr) => {{
            let big_endian = $big_endian;
            buffer[..big_endian.len()].copy_from_slice(&big_endian);
            &buffer[..big_endian.len()]
        }};
    }
    macro_rules! signed {
        ($x:expr, $unsigned:ty) => {
            put!(($x.cast_unsigned() ^ (1 << (<$unsigned>::BITS - 1))).to_be_bytes())
        };
    }
    macro_rules! float {
        ($x:expr, $unsigned:ty) => {{
            let bits = $x.to_bits();
            let sign: $unsigned = 1 << (<$unsigned>::BITS - 1);
            put!((if bits & sign == 0 { bits ^ sign } else { !bits }).to_be_bytes())
        }};
    }
    match key {
        ValueRef::U8(x) => put!(x.to_be_bytes()),
        ValueRef::U16(x) => put!(x.to_be_bytes()),
        ValueRef::U32(x) => put!(x.to_be_bytes()),
        ValueRef::U64(x) | ValueRef::Time { time: x, .. } => put!(x.to_be_bytes()),
        ValueRef::I8(x) => signed!(x, u8),
        ValueRef::I16(x) => signed!(x, u16),
        ValueRef::I32(x) => signed!(x, u32),
        ValueRef::I64(x) => signed!(x, u64),
        ValueRef::F32(x) => float!(x, u32),
        ValueRef::F64(x) => float!(x, u64),
        ValueRef::Bool(x) => put!([u8::from(x)]),
        ValueRef::Text(text) => text.as_bytes(),
        ValueRef::Blob(blob) => blob,
    }
}

//! `DICTIONARY`: each distinct item once, and each row as its item's place in that list, its code.
//!
//! ```text
//! [items: u64]
//! [each item]                             -- in the order they first appear
//! [each row's code: u8, u16 or u32]       -- the smallest that fits every code
//! ```
//!
//! For example, the rows `PT, ES, PT, PT` have the items `PT, ES` and the codes `0, 1, 0, 0`.

use super::{Packing, Unpacking, Values};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io;

pub(super) fn pack(values: &Values, packing: &mut Packing) {
    let mut items = Vec::new();
    let mut code_of: HashMap<&[u8], u32> = HashMap::new();
    let mut codes = Vec::with_capacity(values.rows());
    for i in 0..values.rows() {
        let item = values.item(i);
        let code = match code_of.entry(item) {
            Entry::Occupied(found) => *found.get(),
            Entry::Vacant(new) => {
                let code = u32::try_from(items.len()).expect("fewer than 2^32 rows");
                items.push(item);
                *new.insert(code)
            }
        };
        codes.push(code);
    }

    packing.count(items.len());
    for item in &items {
        packing.item(item);
    }
    let width = code_width(items.len());
    for code in codes {
        packing.bytes.extend_from_slice(&code.to_le_bytes()[..width]);
    }
}

pub(super) fn unpack(unpacking: &mut Unpacking) -> io::Result<()> {
    let count = unpacking.count()?;
    let mut items = Vec::new();
    for _ in 0..count {
        items.push(unpacking.item()?);
    }
    let width = code_width(count);
    let Some(codes) = unpacking.rows.checked_mul(width) else {
        return Err(unpacking.reader.corrupt("too many rows"));
    };
    let codes = unpacking.reader.take(codes)?;
    for (i, code) in codes.chunks_exact(width).enumerate() {
        let mut bytes = [0; 4];
        bytes[..width].copy_from_slice(code);
        let Some(item) = items.get(u32::from_le_bytes(bytes) as usize) else {
            return Err(unpacking.reader.corrupt("a row's code has no value"));
        };
        unpacking.set(i, item);
    }
    Ok(())
}

/// How many bytes a code takes in a dictionary of `items` items.
fn code_width(items: usize) -> usize {
    if items <= 0x100 {
        1
    } else if items <= 0x1_0000 {
        2
    } else {
        4
    }
}

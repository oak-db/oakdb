//! `RLE`: each run of rows with equal items, as the item once and how many rows have it.
//!
//! ```text
//! [runs: u64]
//! [each run's rows: u32]
//! [each run's item]
//! ```

use super::{Packing, Unpacking, Values};
use std::io;
use std::mem::size_of;

pub(super) fn pack(values: &Values, packing: &mut Packing) {
    let mut runs: Vec<(u32, &[u8])> = Vec::new();
    for i in 0..values.rows() {
        let item = values.item(i);
        match runs.last_mut() {
            Some((len, last)) if *last == item && *len < u32::MAX => *len += 1,
            _ => runs.push((1, item)),
        }
    }

    packing.count(runs.len());
    for (len, _) in &runs {
        packing.bytes.extend_from_slice(&len.to_le_bytes());
    }
    for (_, item) in &runs {
        packing.item(item);
    }
}

pub(super) fn unpack(unpacking: &mut Unpacking) -> io::Result<()> {
    let runs = unpacking.count()?;
    let Some(lengths) = runs.checked_mul(size_of::<u32>()) else {
        return Err(unpacking.reader.corrupt("too many runs"));
    };
    let lengths = unpacking.reader.take(lengths)?;
    let mut row = 0;
    for len in lengths.chunks_exact(size_of::<u32>()) {
        let len = u32::from_le_bytes(len.try_into().expect("4 bytes")) as usize;
        let end = row + len;
        if end > unpacking.rows {
            return Err(unpacking.reader.corrupt("its runs have more rows than it"));
        }
        let item = unpacking.item()?;
        for i in row..end {
            unpacking.set(i, &item);
        }
        row = end;
    }
    if row != unpacking.rows {
        return Err(unpacking.reader.corrupt("its runs have fewer rows than it"));
    }
    Ok(())
}

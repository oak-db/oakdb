//! `BYTE_SPLIT`: byte 0 of every field, then byte 1 of every field, and so on. The bytes in the
//! same place of similar numbers are often equal, and compress better together.

use super::{Packing, Unpacking, Values};
use std::io;

pub(super) fn pack(values: &Values, packing: &mut Packing) {
    let rows = values.rows();
    packing.bytes.resize(values.fields.len(), 0);
    for (i, field) in values.fields.chunks_exact(values.width).enumerate() {
        for (j, &byte) in field.iter().enumerate() {
            packing.bytes[j * rows + i] = byte;
        }
    }
}

pub(super) fn unpack(unpacking: &mut Unpacking) -> io::Result<()> {
    let rows = unpacking.rows;
    let split = unpacking.reader.take(unpacking.text_at)?;
    for (i, field) in unpacking.bytes.chunks_exact_mut(unpacking.width).enumerate() {
        for (j, byte) in field.iter_mut().enumerate() {
            *byte = split[j * rows + i];
        }
    }
    Ok(())
}

//! Each column's least and greatest value in an sstable, so a scan can skip sstables whose values
//! its filter can't match.
//!
//! Skipping must not bring back rows that a newer sstable replaced or deleted. Skipping by a key
//! column is always safe: a replacement or a tombstone has the same key as the row it hides, so
//! that row misses the filter too. This is why a key column's min and max count tombstones. Skipping
//! by any other column is safe only when no older sstable that's read may share a key with the
//! skipped one (see `scan::sources`).

use super::format::{Reader, Writer};
use super::key::Bound;
use super::{ColumnRange, Entry, Record, TableSchema};
use crate::row::{DataType, ValueRef};
use std::io;

/// A column's least and greatest value in an sstable, cut short like a key (see `key::Bound`).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct MinMax {
    min: Bound,
    max: Bound,
}

/// The min and max of each column of `entries`, in a table of `schema`. `NULL`s don't
/// count, as no range has one. A column has none if it holds no value, as a non-key column of an
/// sstable of only tombstones.
pub(super) fn of(entries: &[Entry], schema: &TableSchema) -> Vec<Option<MinMax>> {
    let mut found: Vec<Option<(ValueRef, ValueRef)>> = vec![None; schema.columns().len()];
    let mut add = |c: usize, value| {
        let (min, max) = found[c].get_or_insert((value, value));
        if value < *min {
            *min = value;
        } else if value > *max {
            *max = value;
        }
    };
    for (key, record) in entries {
        match record {
            Record::Present(row) => {
                for (c, value) in row.0.iter().enumerate() {
                    if let Some(value) = value {
                        add(c, value.as_ref());
                    }
                }
            }
            Record::Tombstone => {
                for (&c, value) in schema.key().iter().zip(key) {
                    add(c, value.as_ref());
                }
            }
        }
    }
    let min_max = |(min, max)| MinMax { min: Bound::of([min]), max: Bound::of([max]) };
    found.into_iter().map(|found| found.map(min_max)).collect()
}

/// Whether a column with `min_max` has no value in `range`.
pub(super) fn misses(min_max: Option<&MinMax>, range: &ColumnRange) -> bool {
    let Some(MinMax { min, max }) = min_max else {
        return range.is_bounded();
    };
    range.high.as_ref().is_some_and(|high| min.compare([high.as_ref()]).is_gt())
        || range.low.as_ref().is_some_and(|low| max.compare([low.as_ref()]).is_lt())
}

/// Writes a column's min and max for the manifest: a byte that's 1 if it has them, then them.
pub(super) fn write(min_max: Option<&MinMax>, writer: &mut Writer) {
    writer.u8(u8::from(min_max.is_some()));
    if let Some(MinMax { min, max }) = min_max {
        min.write(writer);
        max.write(writer);
    }
}

/// Reads what `write` wrote, for a column of `data_type`.
///
/// # Errors
/// `InvalidData` if it isn't that.
pub(super) fn read(reader: &mut Reader, data_type: DataType) -> io::Result<Option<MinMax>> {
    match reader.u8()? {
        0 => Ok(None),
        1 => Ok(Some(MinMax {
            min: Bound::read(reader, &[data_type])?,
            max: Bound::read(reader, &[data_type])?,
        })),
        other => Err(reader.corrupt(&format!("a column's min and max flag is {other}"))),
    }
}

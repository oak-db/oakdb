//! Each column's least and greatest value in an sstable, so a scan can skip an sstable whose values
//! a filter can't match.
//!
//! A newer sstable replaces and deletes rows of older ones, so skipping it could bring their old
//! versions back. A key column is safe: a row's replacement or tombstone has its key, so if the
//! newer sstable's values miss the filter, so does the row it hides. That's why a key column counts
//! tombstones too. Another column is only safe if no older sstable the scan reads holds any key the
//! skipped one may hold (see `scan::sources`).

use super::format::{Reader, Writer};
use super::key::Bound;
use super::{ColumnRange, Entry, Record, TableSchema};
use crate::row::{DataType, ValueRef};
use std::io;

/// A column's least and greatest value in an sstable, cut short as a key's are (see `key::Bound`).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ColumnStats {
    min: Bound,
    max: Bound,
}

impl ColumnStats {
    /// Each column's stats over `entries`, of a table of `schema`: `None` for a column with no
    /// value, as one that isn't a key column of an sstable of only tombstones.
    pub(super) fn of(entries: &[Entry], schema: &TableSchema) -> Vec<Option<ColumnStats>> {
        let mut extents: Vec<Option<(ValueRef, ValueRef)>> = vec![None; schema.columns().len()];
        let mut widen = |c: usize, value| {
            let extent = extents[c].get_or_insert((value, value));
            if value < extent.0 {
                extent.0 = value;
            } else if value > extent.1 {
                extent.1 = value;
            }
        };
        for (key, record) in entries {
            match record {
                Record::Present(row) => {
                    for (c, value) in row.0.iter().enumerate() {
                        widen(c, value.as_ref());
                    }
                }
                Record::Tombstone => {
                    for (&c, value) in schema.key().iter().zip(key) {
                        widen(c, value.as_ref());
                    }
                }
            }
        }
        let stats = |(min, max)| ColumnStats { min: Bound::of([min]), max: Bound::of([max]) };
        extents.into_iter().map(|extent| extent.map(stats)).collect()
    }

    /// Whether no value of a column of `stats` is in `range`, where `None` is a column with no
    /// value.
    pub(super) fn misses(stats: Option<&ColumnStats>, range: &ColumnRange) -> bool {
        let (low, high) = (range.low.as_ref(), range.high.as_ref());
        match stats {
            None => low.is_some() || high.is_some(),
            Some(stats) => {
                high.is_some_and(|high| stats.min.compare([high.as_ref()]).is_gt())
                    || low.is_some_and(|low| stats.max.compare([low.as_ref()]).is_lt())
            }
        }
    }

    /// Writes a column's stats for the manifest: a byte, 1 if it has them, then `min` and `max`.
    pub(super) fn write(stats: Option<&ColumnStats>, writer: &mut Writer) {
        writer.u8(u8::from(stats.is_some()));
        if let Some(stats) = stats {
            stats.min.write(writer);
            stats.max.write(writer);
        }
    }

    /// The stats of a column of `data_type` that `write` wrote.
    ///
    /// # Errors
    /// `InvalidData` if they aren't.
    pub(super) fn read(
        reader: &mut Reader,
        data_type: DataType,
    ) -> io::Result<Option<ColumnStats>> {
        Ok(match reader.u8()? {
            0 => None,
            1 => Some(ColumnStats {
                min: Bound::read(reader, &[data_type])?,
                max: Bound::read(reader, &[data_type])?,
            }),
            other => return Err(reader.corrupt(&format!("a column's stats flag is {other}"))),
        })
    }
}

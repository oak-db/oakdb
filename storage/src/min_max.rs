//! Each column's least and greatest value in an sstable. An sstable can be skipped when a filter
//! wants none of the values between them.
//!
//! ```text
//! [0: u8]                  -- the sstable has no value of the column
//! [1: u8][min][max]        -- each as `key` writes a bound
//! ```

use crate::format::{Reader, Writer};
use crate::key::Bound;
use crate::{Entry, Record};
use language::schema::TableSchema;
use language::types::DataType;
use language::value::{Value, ValueRef};
use std::io;

/// A column's least and greatest value in an sstable, cut short like a key (see `key`).
#[derive(Debug, Clone, PartialEq)]
pub struct MinMax {
    min: Bound,
    max: Bound,
}

impl MinMax {
    /// Whether the column has no value from `low` to `high`, both included; `None` is no limit.
    #[must_use]
    pub fn misses(&self, low: Option<&Value>, high: Option<&Value>) -> bool {
        high.is_some_and(|high| self.min.compare([high.as_ref()]).is_gt())
            || low.is_some_and(|low| self.max.compare([low.as_ref()]).is_lt())
    }
}

/// The min and max of each column of `entries`; `None` for a column without values. `NULL`s don't
/// count. A tombstone's key does, so that a filter on the key finds the tombstone.
#[must_use]
pub fn of(entries: &[Entry], schema: &TableSchema) -> Vec<Option<MinMax>> {
    let mut extremes: Vec<Option<Extremes>> = vec![None; schema.columns().len()];
    for (key, record) in entries {
        match record {
            Record::Present(row) => {
                for (c, value) in row.0.iter().enumerate() {
                    if let Some(value) = value {
                        widen(&mut extremes[c], value.as_ref());
                    }
                }
            }
            Record::Tombstone => {
                for (&c, value) in schema.key().iter().zip(key) {
                    widen(&mut extremes[c], value.as_ref());
                }
            }
        }
    }

    let mut min_max = Vec::with_capacity(extremes.len());
    for found in extremes {
        min_max
            .push(found.map(|(min, max)| MinMax { min: Bound::of([min]), max: Bound::of([max]) }));
    }
    min_max
}

/// The least and greatest of the values seen so far.
type Extremes<'a> = (ValueRef<'a>, ValueRef<'a>);

/// Widens `extremes` to include `value`.
fn widen<'a>(extremes: &mut Option<Extremes<'a>>, value: ValueRef<'a>) {
    let (min, max) = extremes.get_or_insert((value, value));
    if value < *min {
        *min = value;
    } else if value > *max {
        *max = value;
    }
}

pub(crate) fn write(writer: &mut Writer, min_max: Option<&MinMax>) {
    match min_max {
        None => writer.u8(0),
        Some(MinMax { min, max }) => {
            writer.u8(1);
            min.write(writer);
            max.write(writer);
        }
    }
}

/// Reads what `write` wrote for a column of `data_type`.
///
/// # Errors
/// `InvalidData` if it isn't that.
pub(crate) fn read(reader: &mut Reader, data_type: DataType) -> io::Result<Option<MinMax>> {
    match reader.u8()? {
        0 => Ok(None),
        1 => {
            let min = Bound::read(reader, &[data_type])?;
            let max = Bound::read(reader, &[data_type])?;
            Ok(Some(MinMax { min, max }))
        }
        other => Err(reader.corrupt(&format!("a column's min and max flag is {other}"))),
    }
}

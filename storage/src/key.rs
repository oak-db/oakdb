//! An sstable's first and last keys, as the manifest keeps them, and how keys compare with them.
//!
//! A bound is a key's values, in the key's order. A long `TEXT` or `BLOB` is cut short, so a long
//! key doesn't make the manifest long: the cut value stands for any value that starts with it, and
//! the values after it are left out. A comparison with a bound can then tie where the keys
//! differ, never put them the wrong way round, so a scan may read an sstable it could have skipped,
//! never skip one it needs.
//!
//! A column's least or greatest value in an sstable is kept the same way, as a bound of one value
//! (see `min_max`).

use super::format::{Reader, Writer};
use crate::row;
use language::types::DataType;
use language::value::{Value, ValueRef};
use std::cmp::Ordering;
use std::io;

/// The most bytes a `TEXT` or `BLOB` in a bound keeps.
const MAX_CUT: usize = 64;

/// The bit of a `TEXT`'s or `BLOB`'s length byte, in the manifest, that says it was cut.
const CUT: u8 = 0x80;

/// A key as the manifest keeps it (see the module's doc).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bound {
    /// The key's values, in the key's order, up to and including a cut one.
    values: Vec<Value>,
    /// Whether the last of `values` was cut.
    cut: bool,
}

impl Bound {
    /// The bound of `key`, a key's values in the key's order.
    pub fn of<'a>(key: impl IntoIterator<Item = ValueRef<'a>>) -> Bound {
        let mut values = Vec::new();
        for value in key {
            let (value, cut) = match value {
                ValueRef::Text(text) if text.len() > MAX_CUT => {
                    (Value::Text(text[..text.floor_char_boundary(MAX_CUT)].to_string()), true)
                }
                ValueRef::Blob(blob) if blob.len() > MAX_CUT => {
                    (Value::Blob(blob[..MAX_CUT].to_vec()), true)
                }
                value => (Value::from(value), false),
            };
            values.push(value);
            if cut {
                return Bound { values, cut: true };
            }
        }
        Bound { values, cut: false }
    }

    /// Its values for the key's first `n` columns, or fewer if one before was cut. No key it stands
    /// for comes before them.
    #[must_use]
    #[inline]
    pub fn prefix(&self, n: usize) -> &[Value] {
        &self.values[..n.min(self.values.len())]
    }

    /// Writes the bound for the manifest: its values in the key's order, up to a cut one. A number,
    /// `BOOL`, `TIME`, `DURATION` or `UUID` is its bytes, as `row::append` writes them. A `TEXT` or
    /// `BLOB` is a byte of its length, at most `MAX_CUT`, with `CUT` set if it was cut, then its
    /// bytes.
    pub(super) fn write(&self, writer: &mut Writer) {
        let last = self.values.len().saturating_sub(1);
        for (i, value) in self.values.iter().enumerate() {
            let cut = self.cut && i == last;
            match value.as_ref() {
                ValueRef::Text(text) => write_bytes(writer, text.as_bytes(), cut),
                ValueRef::Blob(blob) => write_bytes(writer, blob, cut),
                fixed => row::append(fixed, &mut writer.bytes),
            }
        }
    }

    /// The bound of a key of `key_types` that `write` wrote.
    ///
    /// # Errors
    /// `InvalidData` if it isn't one.
    pub(super) fn read(reader: &mut Reader, key_types: &[DataType]) -> io::Result<Bound> {
        let mut values = Vec::with_capacity(key_types.len());
        for &data_type in key_types {
            let Some(bits) = data_type.bits() else {
                let header = reader.u8()?;
                let bytes = reader.take(usize::from(header & !CUT))?.to_vec();
                values.push(match data_type {
                    DataType::Blob => Value::Blob(bytes),
                    DataType::Text => Value::Text(
                        String::from_utf8(bytes)
                            .map_err(|_| reader.corrupt("a bound's TEXT isn't UTF-8"))?,
                    ),
                    fixed => unreachable!("a {fixed} has a width"),
                });
                if header & CUT != 0 {
                    return Ok(Bound { values, cut: true });
                }
                continue;
            };
            let mut field = reader.take(bits as usize / 8)?;
            let value = row::read(data_type, &mut field)
                .ok_or_else(|| reader.corrupt("a bound's value is invalid"))?;
            values.push(Value::from(value));
        }
        Ok(Bound { values, cut: false })
    }

    /// How the bound compares with `key`, a key's values in the key's order, or its first few:
    /// in the columns both have, `Equal` if they may be the same.
    #[inline]
    pub fn compare<'a>(&self, key: impl IntoIterator<Item = ValueRef<'a>>) -> Ordering {
        let last = self.values.len().saturating_sub(1);
        for (i, (bound, key)) in self.values.iter().zip(key).enumerate() {
            let ordering = match (bound, key) {
                // A cut value stands for every value that starts with it.
                (Value::Text(bound), ValueRef::Text(key)) if self.cut && i == last => {
                    starts(bound.as_bytes(), key.as_bytes())
                }
                (Value::Blob(bound), ValueRef::Blob(key)) if self.cut && i == last => {
                    starts(bound, key)
                }
                (bound, key) => bound.as_ref().cmp(&key),
            };
            if ordering.is_ne() {
                return ordering;
            }
        }
        Ordering::Equal
    }

    /// Whether every key the bound stands for comes before every key `other` stands for.
    #[must_use]
    #[inline]
    pub fn before(&self, other: &Bound) -> bool {
        let is_cut = |bound: &Bound, i| bound.cut && i == bound.values.len() - 1;
        for (i, (a, b)) in self.values.iter().zip(&other.values).enumerate() {
            let cut = is_cut(self, i) || is_cut(other, i);
            let ordering = match (a, b) {
                // A cut value stands for every value that starts with it.
                (Value::Text(a), Value::Text(b)) if cut => common(a.as_bytes(), b.as_bytes()),
                (Value::Blob(a), Value::Blob(b)) if cut => common(a, b),
                (a, b) => a.cmp(b),
            };
            if ordering.is_ne() {
                return ordering.is_lt();
            }
            if cut {
                return false;
            }
        }
        false
    }
}

/// Writes `bytes`, at most `MAX_CUT`, after their length, with `CUT` set if they were `cut`.
fn write_bytes(writer: &mut Writer, bytes: &[u8], cut: bool) {
    let len = u8::try_from(bytes.len()).expect("at most `MAX_CUT` bytes");
    writer.u8(if cut { len | CUT } else { len });
    writer.bytes.extend_from_slice(bytes);
}

/// How `bound`, a cut value, compares with `key`: `Equal` if `key` starts with it.
#[inline]
fn starts(bound: &[u8], key: &[u8]) -> Ordering {
    bound.cmp(&key[..key.len().min(bound.len())])
}

/// How `a` and `b` compare in the bytes both have.
#[inline]
fn common(a: &[u8], b: &[u8]) -> Ordering {
    let n = a.len().min(b.len());
    a[..n].cmp(&b[..n])
}

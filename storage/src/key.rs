//! Keys cut short for the manifest: an sstable's first and last ones. A column's least and greatest
//! values are kept the same way, each as a key of one value (see `min_max`).
//!
//! A `TEXT` or `BLOB` over `MAX_CUT` bytes is cut, and the key's values after it are left out, so a
//! long key doesn't make the manifest long. The cut value stands for every value that starts with
//! it. So a comparison with a bound may find two different keys equal, but never puts them in the
//! wrong order: it's safe to skip an sstable because of it.
//!
//! ```text
//! a TEXT or BLOB:       [length: u8, with `CUT` set if it was cut][its bytes]
//! of any other type:    [the value, as `row::append` writes it]
//! ```

use crate::format::{Reader, Writer};
use crate::row;
use language::types::DataType;
use language::value::{Value, ValueRef};
use std::cmp::Ordering;
use std::io;

/// The most bytes of a `TEXT` or `BLOB` that a bound keeps.
const MAX_CUT: usize = 64;

/// The bit of the length byte that marks a cut value. `MAX_CUT` leaves it free.
const CUT: u8 = 0x80;

/// A key cut short.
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
            match value {
                ValueRef::Text(text) if text.len() > MAX_CUT => {
                    let end = text.floor_char_boundary(MAX_CUT);
                    values.push(Value::Text(text[..end].to_string()));
                    return Bound { values, cut: true };
                }
                ValueRef::Blob(blob) if blob.len() > MAX_CUT => {
                    values.push(Value::Blob(blob[..MAX_CUT].to_vec()));
                    return Bound { values, cut: true };
                }
                value => values.push(Value::from(value)),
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

    /// How the bound compares with `key`, which may be only a key's first values, in the columns
    /// both have. `Equal` means they may be the same key.
    #[inline]
    pub fn compare<'a>(&self, key: impl IntoIterator<Item = ValueRef<'a>>) -> Ordering {
        for (i, (bound, key)) in self.values.iter().zip(key).enumerate() {
            let ordering = match (bound, key) {
                (Value::Text(bound), ValueRef::Text(key)) if self.is_cut(i) => {
                    compare_cut(bound.as_bytes(), key.as_bytes())
                }
                (Value::Blob(bound), ValueRef::Blob(key)) if self.is_cut(i) => {
                    compare_cut(bound, key)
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
        for (i, (a, b)) in self.values.iter().zip(&other.values).enumerate() {
            let cut = self.is_cut(i) || other.is_cut(i);
            let ordering = match (a, b) {
                (Value::Text(a), Value::Text(b)) if cut => {
                    compare_shared(a.as_bytes(), b.as_bytes())
                }
                (Value::Blob(a), Value::Blob(b)) if cut => compare_shared(a, b),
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

    /// Whether value `i` was cut: only the last one can be.
    #[inline]
    fn is_cut(&self, i: usize) -> bool {
        self.cut && i + 1 == self.values.len()
    }

    pub(crate) fn write(&self, writer: &mut Writer) {
        for (i, value) in self.values.iter().enumerate() {
            match value.as_ref() {
                ValueRef::Text(text) => write_bytes(writer, text.as_bytes(), self.is_cut(i)),
                ValueRef::Blob(blob) => write_bytes(writer, blob, self.is_cut(i)),
                fixed => row::append(fixed, &mut writer.bytes),
            }
        }
    }

    /// Reads the bound of a key whose columns are of `key_types`.
    ///
    /// # Errors
    /// `InvalidData` if it isn't one.
    pub(crate) fn read(reader: &mut Reader, key_types: &[DataType]) -> io::Result<Bound> {
        let mut values = Vec::with_capacity(key_types.len());
        for &data_type in key_types {
            let (value, cut) = match data_type {
                DataType::Text => {
                    let (bytes, cut) = read_bytes(reader)?;
                    let text = String::from_utf8(bytes.to_vec())
                        .map_err(|_| reader.corrupt("a bound's TEXT isn't UTF-8"))?;
                    (Value::Text(text), cut)
                }
                DataType::Blob => {
                    let (bytes, cut) = read_bytes(reader)?;
                    (Value::Blob(bytes.to_vec()), cut)
                }
                fixed => (read_fixed(reader, fixed)?, false),
            };
            values.push(value);
            if cut {
                return Ok(Bound { values, cut: true });
            }
        }
        Ok(Bound { values, cut: false })
    }
}

/// How `cut`, a cut value, compares with `value`: `Equal` if `value` starts with it.
#[inline]
fn compare_cut(cut: &[u8], value: &[u8]) -> Ordering {
    cut.cmp(&value[..value.len().min(cut.len())])
}

/// How `a` and `b` compare in as many bytes as both have.
#[inline]
fn compare_shared(a: &[u8], b: &[u8]) -> Ordering {
    let shared = a.len().min(b.len());
    a[..shared].cmp(&b[..shared])
}

/// Writes a `TEXT`'s or `BLOB`'s `bytes`, at most `MAX_CUT`.
fn write_bytes(writer: &mut Writer, bytes: &[u8], cut: bool) {
    let len = u8::try_from(bytes.len()).expect("at most `MAX_CUT` bytes");
    writer.u8(if cut { len | CUT } else { len });
    writer.bytes.extend_from_slice(bytes);
}

/// Reads what `write_bytes` wrote: the bytes, and whether they were cut.
fn read_bytes<'a>(reader: &mut Reader<'a>) -> io::Result<(&'a [u8], bool)> {
    let header = reader.u8()?;
    let bytes = reader.take(usize::from(header & !CUT))?;
    Ok((bytes, header & CUT != 0))
}

/// Reads a value of any type but `TEXT` and `BLOB`, as `row::append` wrote it.
fn read_fixed(reader: &mut Reader, data_type: DataType) -> io::Result<Value> {
    let bits = data_type.bits().expect("only a TEXT or a BLOB has no width");
    let mut field = reader.take(bits as usize / 8)?;
    let value = row::read(data_type, &mut field)
        .ok_or_else(|| reader.corrupt("a bound's value is invalid"))?;
    Ok(Value::from(value))
}

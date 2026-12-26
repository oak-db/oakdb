//! A table's schema: its columns, which ones make the key, and how its rows are stored.

use crate::error::{Error, ErrorKind};
use crate::syntax::Text;
use crate::types::DataType;
use crate::value::Value;
use std::collections::HashSet;
use std::fmt;
use std::num::NonZeroU32;

/// The longest `TEXT`, in bytes, that an error about its length repeats.
const MAX_WRITTEN: usize = 60;

#[derive(Debug, Clone, PartialEq)]
pub struct TableSchema {
    columns: Vec<ColumnSchema>,
    /// The key's columns, as indices in `columns`, in the key's order: rows sort by the first,
    /// then the next where that ties, and so on.
    key: Vec<usize>,
    storage: Storage,
    compression: Compression,
}

impl TableSchema {
    /// The schema of `columns`, keyed by the columns named `key`, in that order.
    ///
    /// # Errors
    /// If there are no columns, a column name repeats, the key is empty, names a column twice, a
    /// nullable one, or one that isn't a column, or a column can't be stored as it says (see
    /// `check_storage`).
    pub fn new(
        columns: Vec<ColumnSchema>,
        key: &[&str],
        storage: Storage,
        compression: Compression,
    ) -> Result<Self, String> {
        if columns.is_empty() {
            return Err("a table must have at least one column".to_string());
        }
        let mut names = HashSet::new();
        if let Some(duplicate) = columns.iter().find(|c| !names.insert(&c.name)) {
            return Err(format!("duplicate column '{}'", duplicate.name));
        }
        if key.is_empty() {
            return Err("a key must have at least one column".to_string());
        }
        if let Some(column) = columns.iter().find(|c| c.nullable && key.contains(&c.name.as_str()))
        {
            return Err(format!("column '{}' is in the key, so it can't be nullable", column.name));
        }
        let mut seen = HashSet::new();
        if let Some(repeated) = key.iter().find(|&&name| !seen.insert(name)) {
            return Err(format!("column '{repeated}' is in the key twice"));
        }
        let key = key
            .iter()
            .map(|&name| {
                columns
                    .iter()
                    .position(|c| c.name == name)
                    .ok_or_else(|| format!("key '{name}' is not a column"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for column in &columns {
            column.check_storage(storage)?;
        }
        Ok(TableSchema { columns, key, storage, compression })
    }

    #[must_use]
    pub fn columns(&self) -> &[ColumnSchema] {
        &self.columns
    }

    #[must_use]
    pub fn key(&self) -> &[usize] {
        &self.key
    }

    #[must_use]
    pub fn storage(&self) -> Storage {
        self.storage
    }

    #[must_use]
    pub fn column_types(&self) -> Vec<DataType> {
        self.columns.iter().map(ColumnSchema::data_type).collect()
    }

    /// How the table's data is compressed, but for the columns that set their own.
    #[must_use]
    pub fn compression(&self) -> Compression {
        self.compression
    }

    /// The index of the column each of `names` names, each of `table`'s at most once. Only nullable
    /// ones may be left out.
    ///
    /// # Errors
    /// `ColumnNotFound` for a name of no column, or `ColumnMismatch` for a column named twice, at
    /// the name; or for one left out that isn't nullable, at `missing`.
    pub fn positions<'n, 't>(
        &self,
        table: &str,
        names: impl IntoIterator<Item = (&'n str, Option<Text<'t>>)>,
        missing: Option<Text<'t>>,
    ) -> Result<Vec<usize>, Error<'t>> {
        let mut given = vec![false; self.columns.len()];
        let mut positions = Vec::with_capacity(self.columns.len());
        for (name, at) in names {
            let Some(c) = self.columns.iter().position(|column| column.name == name) else {
                return Err(Error::new(
                    ErrorKind::ColumnNotFound,
                    at,
                    format!("no such column '{name}' in table '{table}'"),
                ));
            };
            if given[c] {
                return Err(Error::new(
                    ErrorKind::ColumnMismatch,
                    at,
                    format!("column '{name}' is given twice"),
                ));
            }
            given[c] = true;
            positions.push(c);
        }
        let mut columns = given.iter().zip(&self.columns);
        if let Some(c) = columns.position(|(&given, column)| !given && !column.nullable) {
            return Err(Error::new(
                ErrorKind::ColumnMismatch,
                missing,
                format!("column '{}' of table '{table}' isn't given", self.columns[c].name),
            ));
        }
        Ok(positions)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColumnSchema {
    pub name: String,
    pub column_type: ColumnType,
    /// Whether it can hold a `NULL`.
    pub nullable: bool,
    /// How its values are encoded on disk.
    pub codecs: Codecs,
    /// How it's compressed after that, if not as the table is.
    pub compression: Option<Compression>,
}

impl ColumnSchema {
    #[must_use]
    pub fn data_type(&self) -> DataType {
        self.column_type.data_type()
    }

    /// Checks that the column can be stored as it says, in a table of `storage`.
    ///
    /// # Errors
    /// If a codec doesn't take its type, a packer is in a row table, or the column has a
    /// compression of its own but is stored by row.
    pub fn check_storage(&self, storage: Storage) -> Result<(), String> {
        let name = &self.name;
        let data_type = self.data_type();
        let fixed = data_type.is_number() || data_type.is_time() || data_type == DataType::Duration;
        let wrong_type = |codec: &dyn fmt::Display, which: &str| {
            Err(format!(
                "column '{name}' is {}: only {which} column can be {codec}",
                self.column_type
            ))
        };
        for transform in &self.codecs.transforms {
            let (takes, which) = match transform {
                Transform::Delta | Transform::Zigzag => (fixed, "a number, TIME or DURATION"),
                Transform::Xor => (
                    fixed || matches!(data_type, DataType::Uuid | DataType::Bool),
                    "a number, TIME, DURATION, UUID or BOOL",
                ),
            };
            if !takes {
                return wrong_type(transform, which);
            }
        }
        if let Some(packer) = self.codecs.packer {
            let inline_bytes = matches!(self.column_type, ColumnType::Limited { inline: true, .. });
            let (takes, which) = match packer {
                Packer::ByteSplit => (
                    fixed || data_type == DataType::Uuid || inline_bytes,
                    "a number, TIME, DURATION, UUID or INLINE",
                ),
                Packer::Bitpack => (
                    (fixed && !data_type.is_float()) || data_type == DataType::Bool,
                    "an integer, TIME, DURATION or BOOL",
                ),
                Packer::Rle | Packer::Dictionary => (true, "any"),
            };
            if !takes {
                return wrong_type(&packer, which);
            }
            if storage == Storage::Tabular {
                return Err(format!(
                    "column '{name}' can't be {packer}: it changes how a column is laid out, so it \
                     needs a COLUMNAR table"
                ));
            }
        }
        if self.compression.is_some() && storage == Storage::Tabular {
            return Err(format!(
                "column '{name}' can't have its own COMPRESS: a TABULAR table's rows are compressed \
                 together"
            ));
        }
        Ok(())
    }

    /// Checks that the column can hold `value`, or a `NULL` if it's `None`, written at `at`.
    ///
    /// # Errors
    /// `ColumnNotNullable` if it's a `NULL` and the column isn't nullable, or `OutOfRange` if it's
    /// a string or bytes longer than the limit.
    pub fn check<'t>(&self, value: Option<&Value>, at: Option<Text<'t>>) -> Result<(), Error<'t>> {
        let Some(value) = value else {
            if self.nullable {
                return Ok(());
            }
            return Err(Error::new(
                ErrorKind::ColumnNotNullable,
                at,
                format!("column '{}' has a NULL, but isn't nullable", self.name),
            ));
        };
        let len = match value {
            Value::Text(text) => text.len(),
            Value::Blob(bytes) => bytes.len(),
            _ => return Ok(()),
        };
        let limit = match self.column_type {
            ColumnType::Limited { limit, .. } => limit.get(),
            ColumnType::Normal(_) => u32::MAX,
        };
        if len > limit as usize {
            let written = match value {
                Value::Text(text) if len <= MAX_WRITTEN => format!("'{text}'"),
                _ => format!("the {}", self.data_type().to_string().to_uppercase()),
            };
            return Err(Error::new(
                ErrorKind::OutOfRange,
                at,
                format!(
                    "{written} is {len} bytes, but column '{}' holds at most {limit}",
                    self.name
                ),
            ));
        }
        Ok(())
    }
}

/// A column's type: its `DataType`, and how the column stores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnType {
    /// A `DataType` as is, as `i64`, `time(ms)` or `text`. A `TEXT` or a `BLOB` has at most
    /// `u32::MAX` bytes, the greatest limit there is.
    Normal(DataType),
    /// A `TEXT` or a `BLOB` of at most `limit` bytes. An inline one is kept in the row, `limit`
    /// bytes wide; otherwise the row points to it.
    Limited { data_type: DataType, limit: NonZeroU32, inline: bool },
}

impl ColumnType {
    #[must_use]
    pub fn data_type(self) -> DataType {
        match self {
            ColumnType::Normal(data_type) | ColumnType::Limited { data_type, .. } => data_type,
        }
    }
}

/// As `CREATE TABLE` writes it, as `text(4) inline` or `blob(16)`.
impl fmt::Display for ColumnType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ColumnType::Normal(data_type) => write!(f, "{data_type}"),
            ColumnType::Limited { data_type, limit, inline } => {
                write!(f, "{data_type}({limit})")?;
                if *inline { f.write_str(" inline") } else { Ok(()) }
            }
        }
    }
}

/// How a column's values are encoded so that they compress better: by each transform, applied to what
/// the one before it made, and then by the packer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Codecs {
    pub transforms: Vec<Transform>,
    pub packer: Option<Packer>,
}

/// As `CREATE TABLE` writes them, as `DELTA, BITPACK`.
impl fmt::Display for Codecs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut names: Vec<String> = self.transforms.iter().map(ToString::to_string).collect();
        names.extend(self.packer.map(|packer| packer.to_string()));
        f.write_str(&names.join(", "))
    }
}

/// A codec that rewrites each value in its place, given the previous row's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transform {
    /// Each value as its difference from the previous row's.
    Delta,
    /// Signed values mapped so that small negative ones become small positive ones.
    Zigzag,
    /// Each value's bits XOR the previous row's.
    Xor,
}

/// As `CREATE TABLE` writes it.
impl fmt::Display for Transform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Transform::Delta => "DELTA",
            Transform::Zigzag => "ZIGZAG",
            Transform::Xor => "XOR",
        })
    }
}

/// A codec that writes a whole column in another shape, so only a columnar table can have one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packer {
    /// Byte 0 of every value, then byte 1 of every value, and so on.
    ByteSplit,
    /// Each run of equal values as the value once, and how many rows it has.
    Rle,
    /// Values in as few bits as their range needs, above their least, in groups of rows.
    Bitpack,
    /// Each distinct value once, and each row as its place in that list.
    Dictionary,
}

/// As `CREATE TABLE` writes it.
impl fmt::Display for Packer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Packer::ByteSplit => "BYTE_SPLIT",
            Packer::Rle => "RLE",
            Packer::Bitpack => "BITPACK",
            Packer::Dictionary => "DICTIONARY",
        })
    }
}

/// How data on disk is compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compression {
    #[default]
    None,
    /// At a level from 1 to `MAX_LZ4_LEVEL`: 1 is its fast mode, and the others are slower to
    /// compress, and smaller.
    Lz4(u8),
    /// At a level from 1 to `MAX_ZSTD_LEVEL`.
    Zstd(u8),
}

impl Compression {
    /// zstd's smallest and slowest to compress. Decompressing takes about the same at any level.
    pub const MAX_ZSTD_LEVEL: u8 = 22;
    pub const MAX_LZ4_LEVEL: u8 = 12;
}

/// As `CREATE TABLE` writes it.
impl fmt::Display for Compression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Compression::None => f.write_str("NONE"),
            Compression::Lz4(level) => write!(f, "LZ4({level})"),
            Compression::Zstd(level) => write!(f, "ZSTD({level})"),
        }
    }
}

/// How a table's sstables lay out its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// Row by row.
    Tabular,
    /// Column by column.
    Columnar,
}

impl fmt::Display for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Storage::Tabular => "tabular",
            Storage::Columnar => "columnar",
        })
    }
}

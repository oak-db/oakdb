//! A table's row, and where each of its values goes, in memory and in an sstable.
//!
//! A row has a field for each column, in order. After them, each nullable column has a flag (a
//! `BOOL` that says whether it's `NULL`). A row of `(id i32, price f64 NULLABLE, name TEXT)` is:
//!
//! ```text
//! 0..4      id
//! 4..8      unused: an `f64` must start at a multiple of 8
//! 8..16     price; if it's `NULL`, the previous row's, which compresses better than zeros
//! 16..32    name: where its text is, and its length (see `field`)
//! 32        whether price is `NULL`
//! 33..40    unused, so that the next row starts at a multiple of 8 too
//! ```
//!
//! The loop the engine compiles for each query reads rows laid out like this. It writes
//! the query's results and the keys of its groups the same way.

pub mod field;
pub mod value;

use field::Field;
use language::schema::TableSchema;
use language::types::DataType;
use language::value::Value;

/// One table row's values, in the table's declared column order; `None` for a `NULL`.
#[derive(Debug, Clone, PartialEq)]
pub struct Row(pub Box<[Option<Value>]>);

/// The fields of a row, and which of them are flags.
#[derive(Debug, Clone)]
pub struct RowFields {
    /// One for each column, then one for each flag.
    pub all: Vec<Field>,
    /// For each column, which of `all` is its flag; `None` if it can't be `NULL`.
    pub null_flags: Vec<Option<usize>>,
}

impl RowFields {
    /// Those of a row of `schema`'s table.
    #[must_use]
    pub fn of(schema: &TableSchema) -> Self {
        let columns = schema.columns().iter();
        RowFields::new(columns.map(|column| (Field::from(column.column_type), column.nullable)))
    }

    /// Those of a row of `values`, each with its field and whether it's nullable.
    #[must_use]
    pub fn new(values: impl IntoIterator<Item = (Field, bool)>) -> Self {
        let (mut all, nullable): (Vec<Field>, Vec<bool>) = values.into_iter().unzip();
        let mut null_flags = Vec::with_capacity(nullable.len());
        for is_nullable in nullable {
            if is_nullable {
                null_flags.push(Some(all.len()));
                all.push(Field::from(DataType::Bool));
            } else {
                null_flags.push(None);
            }
        }
        RowFields { all, null_flags }
    }

    /// The columns' own, in order.
    #[must_use]
    pub fn columns(&self) -> &[Field] {
        &self.all[..self.null_flags.len()]
    }

    #[must_use]
    pub fn data_type(&self, column: usize) -> DataType {
        self.columns()[column].data_type()
    }

    #[must_use]
    pub fn is_nullable(&self, column: usize) -> bool {
        self.null_flags[column].is_some()
    }
}

/// Where each field of a row starts, and the row's size, in bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Layout {
    pub offsets: Vec<usize>,
    pub size: usize,
}

impl Layout {
    /// Places `fields` one after another, each at the next offset it's allowed to start at.
    // TODO: reorder the fields, largest first, to leave fewer unused bytes between them. A `TABULAR`
    // table's rows would take less memory in the cache.
    #[must_use]
    pub fn of(fields: &[Field]) -> Self {
        let mut offsets = Vec::with_capacity(fields.len());
        let mut end: usize = 0;
        let mut largest_align = 1;
        for &field in fields {
            let align = field.align();
            let offset = end.next_multiple_of(align);
            offsets.push(offset);
            end = offset + field.size();
            largest_align = largest_align.max(align);
        }
        // So that the next row's fields are aligned too.
        Layout { offsets, size: end.next_multiple_of(largest_align) }
    }
}

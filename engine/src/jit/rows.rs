//! A query that outputs a row for each row that passes, and reading those rows back.

use super::arena::Arena;
use super::expr::value_types;
use super::orc::{Batch, Compiled};
use crate::error::EvaluationError;
use crate::jit::{Expr, Output, Query, Source};
use language::types::DataType;
use language::value::ValueRef;
use std::sync::Arc;
use storage::row::Layout;
use storage::row::field::{self, Field};

/// A query compiled to write out a row of values for each row that passes. Tasks may share it, each
/// with `Rows` of its own.
pub struct RowQuery {
    compiled: Compiled,
    /// The types of an output row's values.
    output_types: Vec<DataType>,
    /// Which field is each one's flag, true if it's `NULL`; `None` if it can't be.
    null_flags: Vec<Option<usize>>,
}

impl RowQuery {
    /// Compiles the output of `values` for each of `source`'s rows.
    ///
    /// # Errors
    /// If LLVM fails.
    pub fn compile(source: Source, values: &[Expr]) -> Result<Self, String> {
        let (compiled, _) = Compiled::new(&Query { source, output: Output::Rows(values) })?;
        Ok(RowQuery {
            compiled,
            output_types: value_types(values, source.fields),
            null_flags: source.output_fields(values).null_flags,
        })
    }
}

/// The rows a query outputs, a batch's at a time.
pub struct Rows {
    query: Arc<RowQuery>,
    /// The last batch's output rows, laid out as the query's output.
    out: Vec<u8>,
    /// How many of them passed.
    passed: usize,
    /// Their computed strings.
    arena: Arena,
}

impl Rows {
    /// Those of `query` over no rows.
    #[must_use]
    pub fn new(query: Arc<RowQuery>) -> Self {
        Rows { query, out: Vec::new(), passed: 0, arena: Arena::default() }
    }

    /// Runs the query over `batch`'s rows, in order, and returns how many passed. `rows()` then
    /// reads the rows it wrote.
    ///
    /// # Errors
    /// If computing a value failed on some row; `rows()` then has none.
    ///
    /// # Safety
    /// `batch` must be as `Batch` says, for the query's input.
    pub unsafe fn run(&mut self, batch: Batch) -> Result<usize, EvaluationError> {
        self.out.resize(batch.len() * self.query.compiled.output().size, 0);
        self.passed = 0;
        // SAFETY: the caller vouches for the batch, and `out` holds a row for each of its.
        self.passed =
            unsafe { self.query.compiled.run(batch, self.out.as_mut_ptr(), &mut self.arena)? };
        Ok(self.passed)
    }

    /// The rows the last `run` wrote, in order.
    ///
    /// # Safety
    /// The batch that `run` read must still be alive, and `run` not called again: a string field
    /// points into the row it was copied from, that row's text, or the arena for a computed one.
    pub unsafe fn rows(&self) -> impl Iterator<Item = OutRow<'_>> {
        let output = self.query.compiled.output();
        self.out.chunks(output.size).take(self.passed).map(|bytes| OutRow {
            bytes,
            layout: output,
            types: &self.query.output_types,
            null_flags: &self.query.null_flags,
        })
    }
}

impl Rows {
    /// Appends value `i` of each row that `rows()` has to `column`, an array of `field`s, which are
    /// of its type.
    ///
    /// # Safety
    /// As `rows`.
    pub unsafe fn append_value(&self, i: usize, field: Field, column: &mut Vec<u8>) {
        let output = self.query.compiled.output();
        let values =
            self.out.chunks(output.size).take(self.passed).map(|row| &row[output.offsets[i]..]);
        if field.is_inline_bytes() {
            // A row holds it as a reference.
            let size = field.size();
            for value in values {
                let start = column.len();
                column.resize(start + size, 0);
                // SAFETY: the caller vouches for the strings.
                let value = unsafe { field::read_ref(Field::from(field.data_type()), value) };
                field::write(value, field, &mut column[start..]);
            }
            return;
        }
        match field.size() {
            1 => append::<1>(values, column),
            2 => append::<2>(values, column),
            4 => append::<4>(values, column),
            8 => append::<8>(values, column),
            12 => append::<12>(values, column), // a reference
            16 => append::<16>(values, column),
            size => unreachable!("no field takes {size} bytes"),
        }
    }

    /// Appends whether value `i` of each row that `rows()` has is `NULL` to `column`, a byte each.
    ///
    /// # Panics
    /// If it can't be.
    pub fn append_nulls(&self, i: usize, column: &mut Vec<u8>) {
        let output = self.query.compiled.output();
        let flag = output.offsets[self.query.null_flags[i].expect("a nullable value")];
        append::<1>(self.out.chunks(output.size).take(self.passed).map(|row| &row[flag..]), column);
    }
}

/// Appends the first `N` bytes of each of `values` to `column`.
fn append<'a, const N: usize>(values: impl Iterator<Item = &'a [u8]>, column: &mut Vec<u8>) {
    column.extend(
        values.flat_map(|value| -> [u8; N] { value[..N].try_into().expect("a slice of N bytes") }),
    );
}

/// A row the compiled loop wrote, read in place.
pub struct OutRow<'a> {
    bytes: &'a [u8],
    layout: &'a Layout,
    types: &'a [DataType],
    null_flags: &'a [Option<usize>],
}

impl<'a> OutRow<'a> {
    /// The row's values, in order; `None` for a `NULL`.
    ///
    /// # Safety
    /// As `Rows::rows`: the batch the row was written from must still be alive, and `run` not
    /// called again.
    pub unsafe fn values(&self) -> impl Iterator<Item = Option<ValueRef<'a>>> {
        let (bytes, offsets) = (self.bytes, &self.layout.offsets);
        let fields = self.types.iter().zip(offsets).zip(self.null_flags);
        fields.map(move |((&column_type, &offset), flag)| {
            if flag.is_some_and(|flag| bytes[offsets[flag]] != 0) {
                return None;
            }
            // SAFETY: the caller vouches for the strings.
            Some(unsafe { field::read_ref(Field::from(column_type), &bytes[offset..]) })
        })
    }
}

//! A query that outputs a row for each row that passes, and reading those rows back.

use super::arena::Arena;
use super::expr::value_types;
use super::layout::{self, Field, Layout};
use super::orc::{Batch, Compiled};
use crate::error::EvaluationError;
use crate::jit::Expr;
use crate::row::{DataType, ValueRef};
use std::sync::Arc;

/// A query compiled to write out a row of values for each row that passes. Tasks may share it, each
/// with `Rows` of its own.
pub struct RowQuery {
    compiled: Compiled,
    /// The types of an output row's fields.
    output_types: Vec<DataType>,
}

impl RowQuery {
    /// The query `compiled` writes rows of `exprs`, over columns of `column_types`.
    pub(super) fn new(compiled: Compiled, exprs: &[Expr], column_types: &[DataType]) -> Self {
        RowQuery { compiled, output_types: value_types(exprs, column_types) }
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
        })
    }
}

/// A row the compiled loop wrote, read in place.
pub struct OutRow<'a> {
    bytes: &'a [u8],
    layout: &'a Layout,
    types: &'a [DataType],
}

impl<'a> OutRow<'a> {
    /// The row's values, in order.
    ///
    /// # Safety
    /// As `Rows::rows`: the batch the row was written from must still be alive, and `run` not
    /// called again.
    pub unsafe fn values(&self) -> impl Iterator<Item = ValueRef<'a>> {
        let (bytes, fields) = (self.bytes, self.types.iter().zip(&self.layout.offsets));
        // SAFETY: the caller vouches for the strings.
        fields.map(move |(&column_type, &offset)| unsafe {
            layout::read_ref(Field::of(column_type), &bytes[offset..])
        })
    }
}

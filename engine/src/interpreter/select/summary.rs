//! The rows of a query that aggregates: each computed from what the compiled loop kept of a group.

use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::interpreter::eval::{self, Inputs};
use crate::interpreter::order::Sorter;
use crate::interpreter::output::Batches;
use crate::jit;
use language::value::Value;

/// How to compute a result row from a group's keys and aggregates. Computed by `eval`, not
/// compiled: there are few rows, and an aggregate of no rows is `NULL`.
pub(super) struct Summary {
    /// The result's values, then what it's sorted by.
    pub values: Vec<jit::Expr>,
    /// For each of `values`, the conditions it's `NULL` unless each holds.
    pub conditions: Vec<Vec<jit::Expr>>,
    /// How many of `values` the result shows.
    pub visible: usize,
    /// How many keys a group has, before its slots' values.
    pub keys: usize,
}

impl Summary {
    /// The row of a group whose keys and aggregates the loop `finished` as `group`.
    ///
    /// # Errors
    /// If computing a value fails.
    fn row(
        &self,
        group: &[Option<Value>],
        bodies: &Bodies,
    ) -> Result<Vec<Option<Value>>, ExecuteError> {
        let (keys, slots) = group.split_at(self.keys);
        let inputs = Inputs { keys, slots, parameters: &[] };
        let mut row = Vec::with_capacity(self.values.len());
        for (value, conditions) in self.values.iter().zip(&self.conditions) {
            let mut holds = true;
            for condition in conditions {
                holds = eval::evaluate(condition, inputs, bodies)? == Some(Value::Bool(true));
                if !holds {
                    break;
                }
            }
            row.push(if holds { eval::evaluate(value, inputs, bodies)? } else { None });
        }
        Ok(row)
    }
}

/// Takes the rows of groups: straight into the batches, up to the `LIMIT`, or into the sorter for an
/// `ORDER BY`.
pub(super) struct Sink {
    pub sorter: Option<Sorter>,
    /// How many more rows a `LIMIT` lets the result have. Rows to sort aren't counted: the sorter
    /// keeps to the limit itself.
    pub remaining: usize,
}

impl Sink {
    /// Whether to keep pushing rows. Always when sorting: a later row may sort first.
    pub(super) fn takes_more(&self) -> bool {
        self.sorter.is_some() || self.remaining > 0
    }

    /// Adds the row `summary` computes of a group, whose keys and aggregates the loop `finished`.
    /// Only while it `takes_more`.
    ///
    /// # Errors
    /// If computing a value fails.
    pub(super) fn push_group(
        &mut self,
        batches: &mut Batches,
        summary: &Summary,
        bodies: &Bodies,
        finished: &[Option<Value>],
    ) -> Result<(), ExecuteError> {
        let mut row = summary.row(finished, bodies)?;
        let sorted_by = row.split_off(summary.visible);
        let values = row.iter().map(|value| value.as_ref().map(Value::as_ref));
        if let Some(sorter) = &mut self.sorter {
            sorter.push(sorted_by, values);
        } else {
            debug_assert!(self.remaining > 0, "a row past the limit");
            batches.push(values);
            self.remaining -= 1;
        }
        Ok(())
    }
}

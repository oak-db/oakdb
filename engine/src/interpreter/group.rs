//! The values of a group of rows, and the aggregates the group keeps to compute them.
//!
//! Each aggregate a group keeps has a slot, a place in the group's state, which a value reads as
//! `Slot(k)`. An aggregate whose body is made of others, as `stddev`'s, has none: a value that
//! calls it reads the slots of those its body comes to. So `stddev(x)` is
//!
//! ```text
//! value:      sqrt(Slot(0) / (f64) (Slot(1) - 1))
//! condition:  Slot(1) > 1                             -- the WHEN of covariance, which it calls
//! slots:      0 comoment(x, x)   1 count()   2 avg(x)
//! ```
//!
//! where the third is there because `comoment`'s `STEP` reads it. `variance(x)`, in the same query,
//! would read the same slots.

mod slots;

use super::{eval, row};
use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::jit::{self, Input, Slot};
use language::functions::{Body, Functions};
use language::typed::{self, Aggregate, ValueInput};
use slots::{Counted, Slots};

/// The values of a group of rows, and the slots they read, ready to compile.
pub(super) struct Group {
    pub slots: Vec<Slot>,
    /// In the order they were added.
    pub values: Vec<GroupValue>,
}

/// A value computed from a group's slots.
pub(super) struct GroupValue {
    pub value: jit::Expr,
    /// It's `NULL` unless each of these holds, as `count() > 1` for a `stddev`.
    pub conditions: Vec<jit::Expr>,
}

/// A `Group` being put together. For `SELECT avg(x), count() + 1`, where `x` can't be `NULL`:
///
/// ```text
/// add(avg(x))        value: Slot(0)
/// add(count() + 1)   value: Slot(1) + 1
/// finish()           slots: 0 avg(x)   1 count(), which avg(x) reads too
/// ```
pub(super) struct GroupBuilder<'a> {
    functions: &'a Functions,
    nullable: Vec<bool>,
    bodies: &'a mut Bodies,
    slots: Slots,
    values: Vec<GroupValue>,
}

impl<'a> GroupBuilder<'a> {
    /// A group with no values yet.
    ///
    /// - `functions`: those its values call.
    /// - `nullable`: whether each column of its rows can be `NULL`.
    /// - `bodies`: where to add the bodies of the functions its values and slots call.
    pub(super) fn new(
        functions: &'a Functions,
        nullable: Vec<bool>,
        bodies: &'a mut Bodies,
    ) -> Self {
        GroupBuilder { functions, nullable, bodies, slots: Slots::default(), values: Vec::new() }
    }

    /// Adds `value`, called `written` in an error.
    ///
    /// # Errors
    /// If computing a constant part of it fails.
    pub(super) fn add(
        &mut self,
        value: &typed::Expr<ValueInput>,
        written: &str,
    ) -> Result<(), ExecuteError> {
        let mut conditions = Vec::new();
        let value = value.map_inputs(&mut |read| match read {
            ValueInput::Aggregate(aggregate) => {
                let counted = Counted::new(aggregate, &self.nullable, self.functions);
                self.expand(counted, &mut conditions)
            }
            _ => row::expr(&typed::Expr::Input(read.clone())),
        });

        let value = eval::prepare(&value, written, self.functions, self.bodies)?;
        for condition in &mut conditions {
            *condition = eval::prepare(condition, written, self.functions, self.bodies)?;
        }
        self.values.push(GroupValue { value, conditions });
        Ok(())
    }

    /// The group, once every value is added.
    ///
    /// # Errors
    /// If computing a constant part of a slot fails.
    pub(super) fn finish(self) -> Result<Group, ExecuteError> {
        let slots = self.slots.build(self.functions, self.bodies)?;
        Ok(Group { slots, values: self.values })
    }

    /// The value of `counted`: its slot, or its body if that's made of other aggregates, whose
    /// `WHEN` is added to `conditions`.
    fn expand(&mut self, counted: Counted, conditions: &mut Vec<jit::Expr>) -> jit::Expr {
        let version = slots::version(self.functions, &counted.aggregate);
        let Some(Body::Aggregate { value, condition }) = &version.body else {
            return jit::Expr::Input(Input::Slot(self.slots.place(counted)));
        };
        let value = self.expand_body(value, &counted, conditions);
        if let Some(condition) = condition {
            let condition = self.expand_body(condition, &counted, conditions);
            if !conditions.contains(&condition) {
                conditions.push(condition);
            }
        }
        value
    }

    /// `body`, a part of `outer`'s, with each aggregate it calls expanded.
    fn expand_body(
        &mut self,
        body: &typed::Expr<Aggregate>,
        outer: &Counted,
        conditions: &mut Vec<jit::Expr>,
    ) -> jit::Expr {
        body.map_inputs(&mut |inner| {
            let inner = outer.called_in_body(inner, self.functions);
            self.expand(inner, conditions)
        })
    }
}

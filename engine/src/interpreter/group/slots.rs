//! The aggregates a group keeps, each once however often it's read, and the slot of each.
//!
//! `avg(x)` takes two slots, as its `STEP` also reads how many rows there were before:
//!
//! ```text
//! slot   aggregate   STEP, after each row
//! 0      avg(x)      Slot(0) + (x - Slot(0)) / (Slot(1) + 1)
//! 1      count()     Slot(1) + 1
//! ```

use crate::error::ExecuteError;
use crate::functions::Bodies;
use crate::interpreter::{eval, row};
use crate::jit::{self, Input, Kept, Slot};
use language::functions::{Body, Function, Functions};
use language::syntax::Side;
use language::typed::{self, Aggregate, StepInput, ValueInput};

/// A row's value, as typed.
type Value = typed::Expr<ValueInput>;

/// The aggregates a group keeps. The slot of each is its place here.
#[derive(Default)]
pub(super) struct Slots {
    counted: Vec<Counted>,
}

impl Slots {
    /// The slot of `counted`, added if it has none yet.
    pub(super) fn place(&mut self, counted: Counted) -> usize {
        if let Some(k) = self.counted.iter().position(|other| *other == counted) {
            return k;
        }
        self.counted.push(counted);
        self.counted.len() - 1
    }

    /// Every slot, with those that they read in turn. Adds to `bodies` those of the functions they
    /// call.
    ///
    /// # Errors
    /// If computing a constant part of one fails, naming its aggregate.
    pub(super) fn build(
        mut self,
        functions: &Functions,
        bodies: &mut Bodies,
    ) -> Result<Vec<Slot>, ExecuteError> {
        let mut slots = Vec::new();
        // Building a slot may place others after it, which the loop then gets to: `[avg(x)]` is
        // `[avg(x), count()]` once `avg(x)`'s slot is built, and `count()`'s is next.
        while let Some(counted) = self.counted.get(slots.len()).cloned() {
            slots.push(self.build_slot(&counted, functions, bodies)?);
        }
        Ok(slots)
    }

    /// The slot of `counted`, placing the aggregates its `STEP` and `MERGE` read.
    fn build_slot(
        &mut self,
        counted: &Counted,
        functions: &Functions,
        bodies: &mut Bodies,
    ) -> Result<Slot, ExecuteError> {
        let Counted { aggregate, present } = counted;
        let mut prepare =
            |expr: &jit::Expr| eval::prepare(expr, &aggregate.function, functions, bodies);

        let mut arguments = Vec::with_capacity(aggregate.arguments.len());
        for argument in &aggregate.arguments {
            arguments.push(prepare(&row::expr(argument))?);
        }
        let mut present_values = Vec::with_capacity(present.len());
        for value in present {
            present_values.push(prepare(&row::expr(value))?);
        }
        let mut slot = Slot {
            aggregate: jit::Aggregate {
                function: aggregate.function.clone(),
                arguments,
                signature: aggregate.signature.clone(),
            },
            present: present_values,
            kept: None,
        };
        let Some(Body::Accumulator { start, step, merge, empty }) =
            &version(functions, aggregate).body
        else {
            return Ok(slot);
        };

        let start = row::expr(&start.with_arguments(&aggregate.arguments));
        let step = step.map_inputs(&mut |read| match read {
            StepInput::Parameter(i) => row::expr(&aggregate.arguments[*i]),
            StepInput::Aggregate(inner) => {
                let k = self.place(counted.read_when_kept(inner));
                jit::Expr::Input(Input::Slot(k))
            }
        });
        let merge = merge.as_ref().map(|merge| {
            merge.map_inputs(&mut |read| {
                let k = self.place(counted.read_when_kept(&read.aggregate));
                // Both groups' slots, alternating (see `Kept::merge`). If `count()` is slot 1,
                // `LEFT.count() + RIGHT.count()` is `Slot(2) + Slot(3)`.
                jit::Expr::Input(Input::Slot(match read.side {
                    Side::Left => 2 * k,
                    Side::Right => 2 * k + 1,
                }))
            })
        });
        let empty = empty.as_ref().map(|empty| empty.map_inputs(&mut |never| match *never {}));

        slot.kept = Some(Kept {
            start: prepare(&start)?,
            step: prepare(&step)?,
            merge: merge.as_ref().map(&mut prepare).transpose()?,
            empty: empty.as_ref().map(&mut prepare).transpose()?,
        });
        Ok(slot)
    }
}

/// An aggregate, and which rows count for it. A row where an argument of a call is `NULL` doesn't,
/// nor for the aggregates the call's body reads. So a group can keep more than one `count()`, here
/// if `x` can be `NULL`:
///
/// ```text
/// call       what it keeps                            present
/// count()    count()                                  []
/// count(x)   count()                                  [x]
/// avg(x)     avg(x), and the same count() as count(x) [x]
/// ```
#[derive(Clone, PartialEq)]
pub(super) struct Counted {
    pub aggregate: Aggregate,
    /// Only rows where none of these is `NULL` count.
    present: Vec<Value>,
}

impl Counted {
    /// `aggregate`, called by a group's value, where `nullable` says whether each column can be
    /// `NULL`.
    pub(super) fn new(aggregate: &Aggregate, nullable: &[bool], functions: &Functions) -> Self {
        let can_be_null = |read: &ValueInput| match read {
            ValueInput::Column(c) => nullable[*c],
            _ => false,
        };
        let arguments = aggregate.arguments.iter();
        let present = arguments.filter(|value| value.can_be_null(functions, &can_be_null));
        Counted { aggregate: aggregate.clone(), present: present.cloned().collect() }
    }

    /// `inner`, called by this one's body, which is made of other aggregates. The rows are this
    /// one's, but for those where an argument is `NULL` though none of this one's is: in a body
    /// `avg(root(x))`, where `root` is `NULL` below 0, only rows with a `root(x)` count.
    pub(super) fn called_in_body(&self, inner: &Aggregate, functions: &Functions) -> Self {
        let mut present = self.present.clone();
        for argument in &inner.arguments {
            if !argument.can_be_null(functions, &|_| false) {
                continue;
            }
            let argument = argument.with_arguments(&self.aggregate.arguments);
            if !present.contains(&argument) {
                present.push(argument);
            }
        }
        Counted { aggregate: inner.with_arguments(&self.aggregate.arguments), present }
    }

    /// `inner`, read by this one's `STEP` or `MERGE`, as `count()` is by `avg(x)`'s. It's of the
    /// same rows, as compiled code needs.
    fn read_when_kept(&self, inner: &Aggregate) -> Self {
        Counted {
            aggregate: inner.with_arguments(&self.aggregate.arguments),
            present: self.present.clone(),
        }
    }
}

/// The version of its function that `aggregate` calls.
pub(super) fn version<'f>(functions: &'f Functions, aggregate: &Aggregate) -> &'f Function {
    let version = functions.version(&aggregate.function, &aggregate.signature);
    version.expect("a version of a function typing found")
}

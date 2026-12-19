//! How a group keeps its aggregates. A group's value reads aggregate calls, as typed; each becomes
//! a slot, a place in the group's state, which the value reads as `Slot(k)`:
//! - a computed aggregate is its body, expanded down to natives and kept aggregates, and its `WHEN`
//!   becomes one of the value's conditions;
//! - a kept aggregate's `STEP` reads other aggregates (`sum`'s reads `count()`), which get slots
//!   too, as do those its `MERGE` reads;
//! - an aggregate is kept once however often it's read: `stddev(x)` and `variance(x)` share
//!   `variance(x)`'s slots.

use crate::jit::{self, Input, Kept, Slot};
use language::functions::{Body, Function, Functions};
use language::syntax::Side;
use language::typed::{self, Aggregate, StepInput, ValueInput};

/// `expr`, a value that reads no aggregate, as the engine reads it.
pub(super) fn row(expr: &typed::Expr<ValueInput>) -> jit::Expr {
    expr.map_inputs(&mut |input| jit::Expr::Input(self::input(input)))
}

/// `input`, which isn't an aggregate, as the engine reads it.
fn input(input: &ValueInput) -> Input {
    match input {
        ValueInput::Column(c) => Input::Column(*c),
        ValueInput::Key(i) => Input::Key(*i),
        ValueInput::Parameter(i) => Input::Parameter(*i),
        ValueInput::Aggregate(_) => unreachable!("only a group's value reads an aggregate"),
    }
}

/// The aggregates a group keeps, each once.
#[derive(Default)]
pub(super) struct Slots {
    /// Each slot's aggregate, as typed, to find it again.
    aggregates: Vec<Aggregate>,
    pub slots: Vec<Slot>,
}

impl Slots {
    /// `value`, of a group, reading its aggregates' slots, and the conditions it's `NULL` unless
    /// each holds.
    pub(super) fn place(
        &mut self,
        functions: &Functions,
        value: &typed::Expr<ValueInput>,
    ) -> (jit::Expr, Vec<jit::Expr>) {
        let mut conditions = Vec::new();
        let value = value.map_inputs(&mut |read| match read {
            ValueInput::Aggregate(aggregate) => {
                self.aggregate(functions, aggregate, &mut conditions)
            }
            _ => jit::Expr::Input(input(read)),
        });
        (value, conditions)
    }

    /// `aggregate`'s value: a computed one's body, of its arguments, expanded in turn, with its
    /// condition added to `conditions`; any other's slot.
    fn aggregate(
        &mut self,
        functions: &Functions,
        aggregate: &Aggregate,
        conditions: &mut Vec<jit::Expr>,
    ) -> jit::Expr {
        let Some(Body::Aggregate { value, condition }) = &version(functions, aggregate).body else {
            return jit::Expr::Input(Input::Slot(self.slot(functions, aggregate)));
        };
        let mut expanded = |body: &typed::Expr<Aggregate>, conditions: &mut Vec<jit::Expr>| {
            body.map_inputs(&mut |inner| {
                self.aggregate(functions, &inner.with_arguments(&aggregate.arguments), conditions)
            })
        };
        let value = expanded(value, conditions);
        if let Some(condition) = condition {
            let condition = expanded(condition, conditions);
            if !conditions.contains(&condition) {
                conditions.push(condition);
            }
        }
        value
    }

    /// The index of `aggregate`'s slot, added if there's none yet, with the slots its `STEP` and
    /// `MERGE` read.
    fn slot(&mut self, functions: &Functions, aggregate: &Aggregate) -> usize {
        if let Some(k) = self.aggregates.iter().position(|kept| kept == aggregate) {
            return k;
        }
        // Added before the slots it reads, so that it finds its own value there.
        let k = self.slots.len();
        self.aggregates.push(aggregate.clone());
        let arguments: Vec<jit::Expr> = aggregate.arguments.iter().map(row).collect();
        self.slots.push(Slot {
            aggregate: jit::Aggregate {
                function: aggregate.function.clone(),
                arguments: arguments.clone(),
                signature: aggregate.signature.clone(),
            },
            kept: None,
        });
        if let Some(Body::Accumulator { start, step, merge, empty }) =
            &version(functions, aggregate).body
        {
            let step = step.map_inputs(&mut |input| match input {
                StepInput::Parameter(i) => arguments[*i].clone(),
                StepInput::Aggregate(inner) => {
                    let inner = inner.with_arguments(&aggregate.arguments);
                    jit::Expr::Input(Input::Slot(self.slot(functions, &inner)))
                }
            });
            let merge = merge.as_deref().map(|merge| {
                merge.map_inputs(&mut |input| {
                    let inner = input.aggregate.with_arguments(&aggregate.arguments);
                    let k = self.slot(functions, &inner);
                    jit::Expr::Input(Input::Slot(match input.side {
                        Side::Left => 2 * k,
                        Side::Right => 2 * k + 1,
                    }))
                })
            });
            let start = row(&start.with_arguments(&aggregate.arguments));
            let empty =
                empty.as_deref().map(|empty| empty.map_inputs(&mut |never| match *never {}));
            self.slots[k].kept = Some(Kept { start, step, merge, empty });
        }
        k
    }
}

/// The version `aggregate` calls.
fn version<'f>(functions: &'f Functions, aggregate: &Aggregate) -> &'f Function {
    let version = functions.version(&aggregate.function, &aggregate.signature);
    version.expect("a version of a function typing found")
}

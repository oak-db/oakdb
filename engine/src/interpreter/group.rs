//! How a group keeps its aggregates. A group's value reads aggregate calls, as typed; each becomes
//! a slot, a place in the group's state, which the value reads as `Slot(k)`:
//! - a computed aggregate is its body, expanded down to natives and kept aggregates, and its `WHEN`
//!   becomes one of the value's conditions;
//! - a kept aggregate's `STEP` reads other aggregates (`sum`'s reads `count()`), which get slots
//!   too, as do those its `MERGE` reads;
//! - an aggregate is kept once however often it's read: `stddev(x)` and `variance(x)` share
//!   `variance(x)`'s slots.
//!
//! A row where an argument of a call is `NULL` doesn't count for its aggregate, nor for those its
//! body reads: `avg(x)`'s `count()` counts only the rows with an `x`. So a slot also has the values
//! that must be present in a row for it to count, and `count()` has a slot for each choice of them.

use super::eval;
use crate::error::ExecuteError;
use crate::functions::Bodies;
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

/// A row's value, as typed.
type Value = typed::Expr<ValueInput>;

/// The aggregates a group keeps, each once.
pub(super) struct Slots<'a> {
    functions: &'a Functions,
    /// Whether each of the table's columns can be `NULL`.
    nullable: Vec<bool>,
    /// Each slot's aggregate and what must be present for it, as typed, to find it again.
    aggregates: Vec<(Aggregate, Vec<Value>)>,
    pub all: Vec<Slot>,
}

impl<'a> Slots<'a> {
    /// None yet, of calls of `functions` over a table whose columns can be `NULL` as `nullable`
    /// says.
    pub(super) fn new(functions: &'a Functions, nullable: Vec<bool>) -> Self {
        Slots { functions, nullable, aggregates: Vec::new(), all: Vec::new() }
    }

    /// `value`, of a group, reading its aggregates' slots, and the conditions it's `NULL` unless
    /// each holds.
    pub(super) fn place(&mut self, value: &Value) -> (jit::Expr, Vec<jit::Expr>) {
        let mut conditions = Vec::new();
        let value = value.map_inputs(&mut |read| match read {
            ValueInput::Aggregate(aggregate) => {
                let nullable = |input: &ValueInput| match input {
                    ValueInput::Column(c) => self.nullable[*c],
                    _ => false,
                };
                let present = nullable_of(self.functions, &aggregate.arguments, &nullable);
                self.aggregate(aggregate, &present.cloned().collect::<Vec<_>>(), &mut conditions)
            }
            _ => jit::Expr::Input(input(read)),
        });
        (value, conditions)
    }

    /// `aggregate`'s value, over the rows where none of `present` is `NULL`: a computed one's body,
    /// of its arguments, expanded in turn, with its condition added to `conditions`; any other's
    /// slot.
    fn aggregate(
        &mut self,
        aggregate: &Aggregate,
        present: &[Value],
        conditions: &mut Vec<jit::Expr>,
    ) -> jit::Expr {
        let functions = self.functions;
        let Some(Body::Aggregate { value, condition }) = &version(functions, aggregate).body else {
            return jit::Expr::Input(Input::Slot(self.slot(aggregate, present)));
        };
        let mut expanded = |body: &typed::Expr<Aggregate>, conditions: &mut Vec<jit::Expr>| {
            body.map_inputs(&mut |inner| {
                let present = present_for(functions, inner, aggregate, present);
                let inner = inner.with_arguments(&aggregate.arguments);
                self.aggregate(&inner, &present, conditions)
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

    /// The index of `aggregate`'s slot over the rows where none of `present` is `NULL`, added if
    /// there's none yet, with the slots its `STEP` and `MERGE` read, over the same rows.
    fn slot(&mut self, aggregate: &Aggregate, present: &[Value]) -> usize {
        let mut kept = self.aggregates.iter();
        if let Some(k) = kept.position(|(kept, of)| kept == aggregate && of == present) {
            return k;
        }
        // Added before the slots it reads, so that it finds its own value there.
        let k = self.all.len();
        self.aggregates.push((aggregate.clone(), present.to_vec()));
        let arguments: Vec<jit::Expr> = aggregate.arguments.iter().map(row).collect();
        self.all.push(Slot {
            aggregate: jit::Aggregate {
                function: aggregate.function.clone(),
                arguments: arguments.clone(),
                signature: aggregate.signature.clone(),
            },
            present: present.iter().map(row).collect(),
            kept: None,
        });
        if let Some(Body::Accumulator { start, step, merge, empty }) =
            &version(self.functions, aggregate).body
        {
            let step = step.map_inputs(&mut |input| match input {
                StepInput::Parameter(i) => arguments[*i].clone(),
                StepInput::Aggregate(inner) => {
                    let inner = inner.with_arguments(&aggregate.arguments);
                    jit::Expr::Input(Input::Slot(self.slot(&inner, present)))
                }
            });
            let merge = merge.as_deref().map(|merge| {
                merge.map_inputs(&mut |input| {
                    let inner = input.aggregate.with_arguments(&aggregate.arguments);
                    let k = self.slot(&inner, present);
                    jit::Expr::Input(Input::Slot(match input.side {
                        Side::Left => 2 * k,
                        Side::Right => 2 * k + 1,
                    }))
                })
            });
            let start = row(&start.with_arguments(&aggregate.arguments));
            let empty =
                empty.as_deref().map(|empty| empty.map_inputs(&mut |never| match *never {}));
            self.all[k].kept = Some(Kept { start, step, merge, empty });
        }
        k
    }
}

/// Those of `arguments` that can be `NULL`, where `nullable` says whether each value they read can
/// be.
fn nullable_of<'e>(
    functions: &Functions,
    arguments: &'e [Value],
    nullable: &impl Fn(&ValueInput) -> bool,
) -> impl Iterator<Item = &'e Value> {
    arguments.iter().filter(move |value| value.can_be_null(functions, nullable))
}

/// What can't be `NULL` in the rows `inner` is over, called in `outer`'s body: `present`, as for
/// `outer`, and `inner`'s arguments that can be `NULL` even where `outer`'s aren't.
fn present_for(
    functions: &Functions,
    inner: &Aggregate,
    outer: &Aggregate,
    present: &[Value],
) -> Vec<Value> {
    let mut present = present.to_vec();
    for value in nullable_of(functions, &inner.arguments, &|_| false) {
        let value = value.with_arguments(&outer.arguments);
        if !present.contains(&value) {
            present.push(value);
        }
    }
    present
}

/// The version `aggregate` calls.
fn version<'f>(functions: &'f Functions, aggregate: &Aggregate) -> &'f Function {
    let version = functions.version(&aggregate.function, &aggregate.signature);
    version.expect("a version of a function typing found")
}

/// Every value `slot` computes.
pub(super) fn slot_values(slot: &Slot) -> impl Iterator<Item = &jit::Expr> {
    let kept = slot.kept.iter().flat_map(|kept| {
        [&kept.start, &kept.step].into_iter().chain(&kept.merge).chain(&kept.empty)
    });
    slot.aggregate.arguments.iter().chain(&slot.present).chain(kept)
}

/// `slot` with the constant parts of every value it computes worked out.
///
/// # Errors
/// If computing one fails, naming the aggregate.
pub(super) fn fold_slot(slot: &Slot, bodies: &Bodies) -> Result<Slot, ExecuteError> {
    let name = &slot.aggregate.function;
    let mut aggregate = slot.aggregate.clone();
    for argument in &mut aggregate.arguments {
        *argument = eval::fold(argument, name, bodies)?;
    }
    let present = eval::fold_all(&slot.present, name, bodies)?;
    let Some(kept) = &slot.kept else {
        return Ok(Slot { aggregate, present, kept: None });
    };
    let empty = match &kept.empty {
        Some(empty) => Some(eval::fold(empty, name, bodies)?),
        None => None,
    };
    let merge = kept.merge.as_ref().map(|merge| eval::fold(merge, name, bodies)).transpose()?;
    let kept = Kept {
        start: eval::fold(&kept.start, name, bodies)?,
        step: eval::fold(&kept.step, name, bodies)?,
        merge,
        empty,
    };
    Ok(Slot { aggregate, present, kept: Some(kept) })
}

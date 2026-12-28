//! A value of a row, as typed, in the form the engine computes or compiles.

use crate::jit::{self, Input};
use language::typed::{self, ValueInput};

/// `value`, which reads no aggregate, as the engine reads it: `price * 2` is `Column(3) * 2`, if
/// `price` is the table's fourth column.
pub(super) fn expr(value: &typed::Expr<ValueInput>) -> jit::Expr {
    value.map_inputs(&mut |read| {
        jit::Expr::Input(match read {
            ValueInput::Column(c) => Input::Column(*c),
            ValueInput::Key(i) => Input::Key(*i),
            ValueInput::Parameter(i) => Input::Parameter(*i),
            ValueInput::Aggregate(_) => unreachable!("only a group's value reads an aggregate"),
        })
    })
}

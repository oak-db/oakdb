//! Computes values outside compiled code: group rows, the constants of an `INSERT`, a `DELETE` or a
//! `LIMIT`, and the constant parts of a query (see `fold`).

use super::row;
use crate::error::EvaluationError;
use crate::error::ExecuteError;
use crate::functions::{self, Bodies};
use crate::jit::Expr;
use crate::jit::Input;
use api::engine::v1::ErrorCode;
use language::functions::{Body, Function, Functions};
use language::value::Value;

/// What `evaluate` reads: a group's keys and slots, or a function body's parameters.
#[derive(Default, Clone, Copy)]
pub(super) struct Inputs<'a> {
    pub keys: &'a [Option<Value>],
    pub slots: &'a [Option<Value>],
    pub parameters: &'a [Option<Value>],
}

/// Computes `expr`, from `inputs`; `None` if it's `NULL`. Fails as compiled code does (see
/// `Function::of`).
pub(super) fn evaluate(
    expr: &Expr,
    inputs: Inputs,
    bodies: &Bodies,
) -> Result<Option<Value>, EvaluationError> {
    Ok(match expr {
        Expr::Input(Input::Key(i)) => inputs.keys[*i].clone(),
        Expr::Input(Input::Slot(k)) => inputs.slots[*k].clone(),
        Expr::Input(Input::Parameter(i)) => inputs.parameters[*i].clone(),
        Expr::Input(Input::Column(_)) => unreachable!("a row's values are compiled"),
        Expr::Constant(value) => Some(value.clone()),
        Expr::Null(_) => None,
        Expr::Call { function, arguments, signature } => {
            let arguments = arguments
                .iter()
                .map(|argument| evaluate(argument, inputs, bodies))
                .collect::<Result<Vec<_>, _>>()?;
            match bodies.get(function, signature) {
                Some(body) => {
                    evaluate(body, Inputs { parameters: &arguments, ..Inputs::default() }, bodies)?
                }
                None => {
                    functions::native_of(function, signature).of_nullable(signature, &arguments)?
                }
            }
        }
    })
}

/// Computes `expr`, a constant, as `written`; `None` if it's `NULL`.
///
/// # Errors
/// If computing it fails, naming `written`.
pub(super) fn constant(
    expr: &Expr,
    written: &str,
    bodies: &Bodies,
) -> Result<Option<Value>, ExecuteError> {
    evaluate(expr, Inputs::default(), bodies)
        .map_err(|e| ExecuteError::evaluation(e, format!("{written}: {e}")))
}

/// `expr`, written as `written`, ready to compile or evaluate: its constant parts are computed (see
/// `fold`), so `price * (1 + 2)` is `price * 3`. Adds the bodies of the `functions` it calls.
///
/// # Errors
/// If computing a constant part fails, naming `written`, or one of a body, naming its function.
pub(super) fn prepare(
    expr: &Expr,
    written: &str,
    functions: &Functions,
    bodies: &mut Bodies,
) -> Result<Expr, ExecuteError> {
    add_bodies(expr, functions, bodies)?;
    fold(expr, written, bodies)
}

/// Replaces each constant part of `expr`, written as `written`, with its value, computed once per
/// statement. So `now()` is the same on every row, and compiled code never computes it.
///
/// # Errors
/// If computing one fails, naming `written`.
fn fold(expr: &Expr, written: &str, bodies: &Bodies) -> Result<Expr, ExecuteError> {
    Ok(match expr {
        Expr::Constant(_) | Expr::Null(_) | Expr::Input(_) => expr.clone(),
        Expr::Call { signature, .. } if expr.is_constant() => {
            match constant(expr, written, bodies)? {
                Some(value) => Expr::Constant(value),
                None => Expr::Null(signature.result),
            }
        }
        Expr::Call { function, arguments, signature } => Expr::Call {
            function: function.clone(),
            arguments: arguments
                .iter()
                .map(|argument| fold(argument, written, bodies))
                .collect::<Result<_, _>>()?,
            signature: signature.clone(),
        },
    })
}

/// The bodies of the functions with one that `exprs` call, and that those call in turn, each
/// folded once (see `fold`), callees first.
///
/// # Errors
/// If folding a body fails, naming its function.
pub(super) fn bodies<'e>(
    functions: &Functions,
    exprs: impl IntoIterator<Item = &'e Expr>,
) -> Result<Bodies, ExecuteError> {
    let mut bodies = Bodies::default();
    for expr in exprs {
        add_bodies(expr, functions, &mut bodies)?;
    }
    Ok(bodies)
}

/// Adds to `bodies` those `expr` calls that it doesn't have yet (see `bodies`).
///
/// # Errors
/// As `bodies`.
fn add_bodies(expr: &Expr, functions: &Functions, bodies: &mut Bodies) -> Result<(), ExecuteError> {
    match expr {
        Expr::Constant(_) | Expr::Null(_) | Expr::Input(_) => {}
        Expr::Call { function, arguments, signature } => {
            for argument in arguments {
                add_bodies(argument, functions, bodies)?;
            }
            if let Some(Function { body: Some(Body::Function(body)), .. }) =
                functions.version(function, signature)
                && bodies.get(function, signature).is_none()
            {
                let body = row::expr(body);
                add_bodies(&body, functions, bodies)?;
                let folded = fold(&body, function, bodies)?;
                bodies.add(function, signature, folded);
            }
        }
    }
    Ok(())
}

/// Computes `expr`, as `constant`, where it can't be `NULL`. `what` it is, for an error.
///
/// # Errors
/// If computing it fails, or it's `NULL`.
pub(super) fn not_null(
    expr: &Expr,
    written: &str,
    what: &str,
    bodies: &Bodies,
) -> Result<Value, ExecuteError> {
    constant(expr, written, bodies)?.ok_or_else(|| {
        ExecuteError::new(ErrorCode::Invalid, format!("{written}: {what} can't be NULL"))
    })
}

/// The number of rows `rows`, a `U64` constant, written as `written`, comes to. `what` it's of, for
/// an error.
///
/// # Errors
/// If computing it fails, or it's `NULL`.
pub(super) fn row_count(
    rows: &Expr,
    written: &str,
    what: &str,
    bodies: &Bodies,
) -> Result<usize, ExecuteError> {
    match not_null(rows, written, what, bodies)? {
        Value::U64(rows) => Ok(usize::try_from(rows).unwrap_or(usize::MAX)),
        _ => unreachable!("it's typed as a U64"),
    }
}

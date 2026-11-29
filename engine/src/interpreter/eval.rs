//! Computes values outside compiled code: group rows, the constants of an `INSERT`, a `DELETE` or a
//! `LIMIT`, and the constant parts of a query (see `fold`).

use super::group;
use crate::error::EvaluationError;
use crate::error::ExecuteError;
use crate::functions::{self, Bodies};
use crate::jit::Expr;
use crate::jit::Input;
use crate::row::Value;
use language::functions::{Body, Function, Functions};

/// What `evaluate` reads: a group's keys and slots, or a function body's parameters.
#[derive(Default, Clone, Copy)]
pub(super) struct Inputs<'a> {
    pub keys: &'a [Option<Value>],
    pub slots: &'a [Option<Value>],
    pub parameters: &'a [Option<Value>],
}

/// Computes `expr`, from `inputs`. `NULL` if an input it reads is. Fails as compiled code does (see
/// `Function::of`).
pub(super) fn evaluate(
    expr: &Expr,
    inputs: Inputs,
    bodies: &Bodies,
) -> Result<Option<Value>, EvaluationError> {
    let value = match expr {
        Expr::Input(input) => {
            return Ok(match *input {
                Input::Key(i) => inputs.keys[i].clone(),
                Input::Slot(k) => inputs.slots[k].clone(),
                Input::Parameter(i) => inputs.parameters[i].clone(),
                Input::Column(_) => unreachable!("a row's values are compiled"),
            });
        }
        Expr::Constant(value) => value.clone(),
        Expr::Call { function, arguments, signature } => {
            let mut values = Vec::with_capacity(arguments.len());
            for argument in arguments {
                match evaluate(argument, inputs, bodies)? {
                    Some(value) => values.push(value),
                    None => return Ok(None),
                }
            }
            if let Some(body) = bodies.get(function, signature) {
                let values: Vec<Option<Value>> = values.into_iter().map(Some).collect();
                return evaluate(body, Inputs { parameters: &values, ..Inputs::default() }, bodies);
            }
            functions::native_of(function, signature).of(signature, &values)?
        }
    };
    Ok(Some(value))
}

/// Computes `expr`, a constant, as `written`.
///
/// # Errors
/// If computing it fails, naming `written`.
pub(super) fn constant(expr: &Expr, written: &str, bodies: &Bodies) -> Result<Value, ExecuteError> {
    let value = evaluate(expr, Inputs::default(), bodies)
        .map_err(|e| ExecuteError::evaluation(e, format!("{written}: {e}")))?;
    Ok(value.expect("a constant isn't NULL"))
}

/// Replaces each constant part of `expr`, written as `written`, with its value, computed once per
/// statement. So `now()` is the same on every row, and compiled code never computes it.
///
/// # Errors
/// If computing one fails, naming `written`.
pub(super) fn fold(expr: &Expr, written: &str, bodies: &Bodies) -> Result<Expr, ExecuteError> {
    Ok(match expr {
        Expr::Constant(_) | Expr::Input(_) => expr.clone(),
        _ if expr.is_constant() => Expr::Constant(constant(expr, written, bodies)?),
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
fn add_bodies(expr: &Expr, functions: &Functions, bodies: &mut Bodies) -> Result<(), ExecuteError> {
    match expr {
        Expr::Constant(_) | Expr::Input(_) => {}
        Expr::Call { function, arguments, signature } => {
            for argument in arguments {
                add_bodies(argument, functions, bodies)?;
            }
            if let Some(Function { body: Some(Body::Function(body)), .. }) =
                functions.version(function, signature)
                && bodies.get(function, signature).is_none()
            {
                let body = group::row(body);
                add_bodies(&body, functions, bodies)?;
                let folded = fold(&body, function, bodies)?;
                bodies.add(function, signature, folded);
            }
        }
    }
    Ok(())
}

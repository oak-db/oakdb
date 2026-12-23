//! The body of a function: `AGGREGATE stddev<N: number>(x N) -> f64 { sqrt(variance(x)) };`, or
//! one that keeps its own value, `AGGREGATE count() -> i64 { START 1 STEP count + 1 };`.
//!
//! A body is checked (see `check::body`), then typed once per signature, each part with its own
//! leaves (see `typing`). Its calls stay calls: the engine expands a computed aggregate into its body, and keeps
//! a kept aggregate's value in a slot, which it updates with its `START` and `STEP`.

use super::{Body, Functions, Kind, Signature};
use crate::error::{Error, ErrorKind};
use crate::syntax::{self, Declaration, Definition, ExprKind, Side};
use crate::typed::{Aggregate, Expr, MergeInput, StepInput, ValueInput};
use crate::types::DataType;
use crate::typing::{self, LeafLookup};

/// Types the body of `declaration`, already checked (see `check::body`), for `signature`; `None`
/// for a native.
///
/// # Errors
/// If it doesn't type. The error labels each type variable with its type in `signature`.
pub(super) fn typed<'t>(
    functions: &Functions,
    declaration: &Declaration<'t>,
    signature: &Signature,
) -> Result<Option<Body>, Error<'t>> {
    build(functions, declaration, signature).map_err(|e| {
        let generics = declaration.generics.iter().zip(&signature.types);
        generics.fold(e, |e, (generic, bound)| {
            e.add_label(generic.name.text, format!("{} = {bound}", generic.name.name))
        })
    })
}

/// Types the body of `declaration` for `signature`; `None` for a native. Each part's leaves are
/// only those `check::body` passed it.
fn build<'t>(
    functions: &Functions,
    declaration: &Declaration<'t>,
    signature: &Signature,
) -> Result<Option<Body>, Error<'t>> {
    let result = signature.result;
    let parameters = declaration.parameters.iter().zip(&signature.parameters);
    let names: Vec<(&str, DataType)> =
        parameters.map(|(parameter, of)| (parameter.name.name.as_str(), of.data_type)).collect();
    // A row's value, as a `FUNCTION`'s body, a `START`, or an aggregate's arguments, reads the
    // parameters.
    let row = |expr: &syntax::Expr<'t>| -> LeafLookup<'t, ValueInput> {
        Ok(typing::named(expr, &names, ValueInput::Parameter))
    };
    // In a `STEP` or a `MERGE`, the aggregate's name reads its own value.
    let own = Aggregate {
        function: declaration.name.name.clone(),
        arguments: (0..names.len()).map(|i| Expr::Input(ValueInput::Parameter(i))).collect(),
        signature: signature.clone(),
    };
    let is_own =
        |expr: &syntax::Expr| matches!(&expr.kind, ExprKind::Column(name) if *name == own.function);

    // An aggregate a `STEP` or a `MERGE` reads counts the same rows as the one declared, so none of
    // its arguments may be `NULL` in a row where the parameters aren't.
    let read_aggregate = |expr: &syntax::Expr<'t>| -> Result<Option<_>, Error<'t>> {
        let aggregate = typing::aggregate(expr, functions, &row)?;
        if let Some((Aggregate { function, signature, .. }, _)) = &aggregate {
            // Only those have a value before the row.
            let version = functions.version(function, signature).expect("typing chose it");
            if !matches!(version.body, Some(Body::Accumulator { .. })) {
                let message = format!(
                    "{expr}: a STEP or MERGE reads only aggregates declared with START and STEP, \
                     which {function} isn't"
                );
                return Err(Error::new(ErrorKind::Invalid, expr.text, message));
            }
        }
        if let Some((Aggregate { arguments, .. }, _)) = &aggregate
            && arguments.iter().any(|value| value.can_be_null(functions, &|_| false))
        {
            return Err(Error::new(
                ErrorKind::Invalid,
                expr.text,
                format!("{expr} is of a value that can be NULL, which an aggregate can't read"),
            ));
        }
        Ok(aggregate)
    };

    Ok(Some(match &declaration.definition {
        Definition::Native => return Ok(None),
        Definition::Computed { value, .. } if declaration.kind == Kind::Scalar => {
            Body::Function(typing::value_of(value, result, functions, &row)?)
        }
        // It reads aggregates.
        Definition::Computed { value, when } => {
            let leaf = |expr: &syntax::Expr<'t>| -> LeafLookup<'t, Aggregate> {
                let aggregate = typing::aggregate(expr, functions, &row)?;
                Ok(aggregate.map(|(aggregate, t)| (Expr::Input(aggregate), t)))
            };
            Body::Aggregate {
                value: typing::value_of(value, result, functions, &leaf)?,
                condition: when
                    .as_ref()
                    .map(|when| typing::condition(when, functions, &leaf))
                    .transpose()?,
            }
        }
        Definition::Kept { start, step, merge, empty } => {
            // It reads the parameters, of the row, and aggregates' values before it, its own
            // included.
            let of_step = |expr: &syntax::Expr<'t>| -> LeafLookup<'t, StepInput> {
                if is_own(expr) {
                    return Ok(Some((Expr::Input(StepInput::Aggregate(own.clone())), result)));
                }
                if let Some((aggregate, t)) = read_aggregate(expr)? {
                    return Ok(Some((Expr::Input(StepInput::Aggregate(aggregate)), t)));
                }
                Ok(typing::named(expr, &names, StepInput::Parameter))
            };
            // It reads only aggregates on a side, its own included.
            let of_merge = |expr: &syntax::Expr<'t>| -> LeafLookup<'t, MergeInput> {
                let ExprKind::Qualified { qualifier, value } = &expr.kind else { return Ok(None) };
                let side = Side::named(qualifier).expect("check passed only a side");
                let (aggregate, t) = if is_own(value) {
                    (own.clone(), result)
                } else {
                    read_aggregate(value)?.expect("check passed a side only of an aggregate")
                };
                Ok(Some((Expr::Input(MergeInput { side, aggregate }), t)))
            };
            Body::Accumulator {
                start: kept(start, result, functions, &row)?,
                step: kept(step, result, functions, &of_step)?,
                merge: merge
                    .as_ref()
                    .map(|merge| kept(merge, result, functions, &of_merge).map(Box::new))
                    .transpose()?,
                // A constant: it reads nothing.
                empty: empty
                    .as_ref()
                    .map(|empty| kept(empty, result, functions, &|_| Ok(None)).map(Box::new))
                    .transpose()?,
            }
        }
    }))
}

/// Types `expr`, a value an aggregate keeps, of type `result`.
///
/// # Errors
/// If it doesn't type, or can be `NULL`, which an aggregate can't keep.
fn kept<'t, R: Clone>(
    expr: &syntax::Expr<'t>,
    result: DataType,
    functions: &Functions,
    leaf: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, R>,
) -> Result<Expr<R>, Error<'t>> {
    let value = typing::value_of(expr, result, functions, leaf)?;
    if value.can_be_null(functions, &|_| false) {
        return Err(Error::new(
            ErrorKind::Invalid,
            expr.text,
            format!("{expr} can be NULL, which an aggregate can't keep"),
        ));
    }
    Ok(value)
}

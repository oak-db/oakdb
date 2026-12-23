//! A function's declaration: its names and type variables, and its body.

use super::expr::{constant, is_aggregate, no_nested_aggregate, uncovered, unqualified};
use crate::error::{Error, ErrorKind};
use crate::functions::{Body, Function, Functions};
use crate::syntax::{self, Declaration, Definition, ExprKind, Kind, Name, Side, TypeExpr};
use std::collections::HashSet;
use std::hash::Hash;

/// Checks `declaration`'s names and type variables.
///
/// # Errors
/// If two type variables or two parameters share a name, a type variable isn't declared, or one is
/// declared but unused.
pub(crate) fn declaration<'t>(declaration: &Declaration<'t>) -> Result<(), Error<'t>> {
    if let Some(generic) = repeated(&declaration.generics, |generic| &generic.name.name) {
        return Err(Error::new(
            ErrorKind::Invalid,
            generic.name.text,
            format!("two type variables are called {}", generic.name.name),
        ));
    }
    if let Some(parameter) = repeated(&declaration.parameters, |parameter| &parameter.name.name) {
        return Err(Error::new(
            ErrorKind::Invalid,
            parameter.name.text,
            format!("two parameters are called {}", parameter.name.name),
        ));
    }
    let types = declaration.parameters.iter().map(|p| &p.type_expr).chain([&declaration.result]);
    let variables: Vec<&Name> = types
        .filter_map(|type_expr| match type_expr {
            TypeExpr::Variable(name) => Some(name),
            TypeExpr::Type(_) => None,
        })
        .collect();
    let undeclared = variables
        .iter()
        .find(|name| !declaration.generics.iter().any(|generic| generic.name.name == name.name));
    if let Some(name) = undeclared {
        return Err(Error::new(
            ErrorKind::Invalid,
            name.text,
            format!(
                "no type or type variable is called {0}: declare it, as in {1}<{0}: number>",
                name.name, declaration.name.name
            ),
        ));
    }
    let unused = declaration
        .generics
        .iter()
        .map(|generic| &generic.name)
        .find(|variable| !variables.iter().any(|name| name.name == variable.name));
    if let Some(name) = unused {
        return Err(Error::new(
            ErrorKind::Invalid,
            name.text,
            format!("neither a parameter nor the result is of {}", name.name),
        ));
    }
    Ok(())
}

/// Checks the body of `declaration`, if it has one:
/// - every name in it is a parameter, or in a `STEP`, the aggregate's own value;
/// - its last parameter doesn't repeat, which a body can't read yet;
/// - no aggregate is inside another;
/// - `LEFT.` and `RIGHT.` are only in a `MERGE`;
/// - a `FUNCTION`'s calls no aggregate, and has no `WHEN`, `START` or `STEP`;
/// - a computed `AGGREGATE`'s reads its parameters only inside aggregates, and none is `CONST`;
/// - a kept `AGGREGATE`'s rules (see `kept`).
///
/// # Errors
/// At the first rule it breaks.
pub(crate) fn body<'t>(
    functions: &Functions,
    declaration: &Declaration<'t>,
) -> Result<(), Error<'t>> {
    if declaration.variadic {
        return Err(Error::new(
            ErrorKind::Invalid,
            declaration.name.text,
            "a function with a body can't repeat its last parameter yet".to_string(),
        ));
    }
    match &declaration.definition {
        Definition::Native => Ok(()),
        Definition::Computed { value, when } => {
            computed(functions, declaration, value)?;
            match when {
                Some(when) if declaration.kind == Kind::Scalar => Err(Error::new(
                    ErrorKind::Invalid,
                    when.text,
                    format!(
                        "WHEN makes a value NULL, which only an aggregate's can be: declare {} \
                         AGGREGATE",
                        declaration.name.name
                    ),
                )),
                Some(when) => computed(functions, declaration, when),
                None => Ok(()),
            }
        }
        Definition::Kept { start, step, merge, empty } => {
            kept(functions, declaration, start, step, merge.as_deref(), empty.as_deref())
        }
    }
}

/// Checks `expr`, a computed body's value or its `WHEN`'s condition.
fn computed<'t>(
    functions: &Functions,
    declaration: &Declaration<'t>,
    expr: &syntax::Expr<'t>,
) -> Result<(), Error<'t>> {
    let function = &declaration.name.name;
    if let Some(parameter) = declaration.parameters.iter().find(|p| p.constant) {
        return Err(Error::new(
            ErrorKind::Invalid,
            parameter.name.text,
            format!(
                "only an aggregate with START and STEP can have a CONST parameter yet, as {} is",
                parameter.name.name
            ),
        ));
    }
    names(declaration, expr, false)?;
    unqualified(expr)?;
    no_nested_aggregate(expr, functions)?;
    match declaration.kind {
        Kind::Aggregate => {
            if let Some(column) = uncovered(expr, &[], functions) {
                return Err(Error::new(
                    ErrorKind::Invalid,
                    column.text,
                    format!(
                        "{column} must be inside an aggregate, as {function} is one: it comes to \
                         a value per group, not per row"
                    ),
                ));
            }
        }
        Kind::Scalar => {
            if let Some(aggregate) = expr.walk().find(|part| is_aggregate(part, functions)) {
                return Err(Error::new(
                    ErrorKind::Invalid,
                    aggregate.text,
                    format!(
                        "{aggregate} is an aggregate, so {function} is one too: declare it \
                         AGGREGATE"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Checks a kept aggregate's body:
/// - it's an `AGGREGATE`, of a type of a fixed size: not a `TEXT`;
/// - no parameter has its name, so its name reads only its own value;
/// - its `START` reads no aggregate, nor its own value;
/// - its `STEP` reads aggregates' values only with arguments of the row;
/// - its `STEP` and `MERGE` read only aggregates declared with `START` and `STEP`, as only those
///   have a value before the row;
/// - its `MERGE` reads no row: every aggregate is on a side, `LEFT.` or `RIGHT.`, and the
///   parameters are only in their arguments;
/// - its `EMPTY` is a constant.
fn kept<'t>(
    functions: &Functions,
    declaration: &Declaration<'t>,
    start: &syntax::Expr<'t>,
    step: &syntax::Expr<'t>,
    merge: Option<&syntax::Expr<'t>>,
    empty: Option<&syntax::Expr<'t>>,
) -> Result<(), Error<'t>> {
    let function = &declaration.name.name;
    let invalid = |text, message| Err(Error::new(ErrorKind::Invalid, text, message));
    if declaration.kind == Kind::Scalar {
        return invalid(
            declaration.name.text,
            format!("{function} keeps its own value with START and STEP, so declare it AGGREGATE"),
        );
    }
    let types = match &declaration.result {
        TypeExpr::Type(data_type) => vec![*data_type],
        TypeExpr::Variable(name) => {
            let generic = declaration.generics.iter().find(|g| g.name.name == name.name);
            generic.map(|generic| generic.types.clone()).unwrap_or_default()
        }
    };
    if let Some(text) = types.iter().find(|t| t.bits().is_none()) {
        return invalid(
            declaration.signature,
            format!(
                "{function} keeps its own value, which can't be a {text}: it has no fixed size"
            ),
        );
    }
    if let Some(parameter) = declaration.parameters.iter().find(|p| p.name.name == *function) {
        return invalid(
            parameter.name.text,
            format!("{function}'s name reads its own value, so no parameter can have it"),
        );
    }

    if let Some(part) = start.walk().find(|part| {
        is_aggregate(part, functions)
            || matches!(&part.kind, ExprKind::Column(name) if name == function)
    }) {
        return invalid(
            part.text,
            format!(
                "{part}: START is {function}'s value after the group's first row, so it reads that \
                 row alone"
            ),
        );
    }
    names(declaration, start, false)?;
    unqualified(start)?;

    names(declaration, step, true)?;
    unqualified(step)?;
    no_nested_aggregate(step, functions)?;
    only_kept(step, functions)?;
    let aggregates = step.walk().filter(|part| is_aggregate(part, functions));
    if let Some(own) = aggregates
        .flat_map(syntax::Expr::walk)
        .find(|part| matches!(&part.kind, ExprKind::Column(name) if name == function))
    {
        return invalid(
            own.text,
            format!("{own} is {function}'s own value, which an aggregate's arguments can't read"),
        );
    }

    if let Some(merge) = merge {
        merged(functions, declaration, merge)?;
        only_kept(merge, functions)?;
    }
    if let Some(empty) = empty {
        constant(empty, functions)?;
    }
    Ok(())
}

/// Checks every aggregate `expr` reads is declared with `START` and `STEP`: each version that takes
/// as many arguments, as `count()` is but `count(x)` isn't.
fn only_kept<'t>(expr: &syntax::Expr<'t>, functions: &Functions) -> Result<(), Error<'t>> {
    let computed = expr.walk().find_map(|part| match &part.kind {
        ExprKind::Call { function, arguments, .. } if functions.is_aggregate(function) => {
            let takes = |version: &&Function| {
                let n = version.signature.parameters.len();
                arguments.len() == n || (version.signature.variadic && arguments.len() > n)
            };
            let mut versions = functions.get(function).iter().filter(takes);
            let kept =
                versions.all(|version| matches!(version.body, Some(Body::Accumulator { .. })));
            (!kept).then_some((part, function))
        }
        _ => None,
    });
    if let Some((part, function)) = computed {
        return Err(Error::new(
            ErrorKind::Invalid,
            part.text,
            format!(
                "{part}: a STEP or MERGE reads only aggregates declared with START and STEP, \
                 which {function} isn't"
            ),
        ));
    }
    Ok(())
}

/// Checks `expr`, part of a `MERGE`, reads no row: outside a side, it has no name and no aggregate.
fn merged<'t>(
    functions: &Functions,
    declaration: &Declaration<'t>,
    expr: &syntax::Expr<'t>,
) -> Result<(), Error<'t>> {
    let function = &declaration.name.name;
    let invalid = |message| Err(Error::new(ErrorKind::Invalid, expr.text, message));
    match &expr.kind {
        ExprKind::Qualified { qualifier, .. } if Side::named(qualifier).is_none() => {
            invalid(format!("{expr}: a MERGE reads only LEFT and RIGHT, not {qualifier}"))
        }
        ExprKind::Qualified { value, .. } => match &value.kind {
            ExprKind::Column(name) if name == function => Ok(()),
            ExprKind::Call { arguments, .. } if is_aggregate(value, functions) => {
                for argument in arguments {
                    names(declaration, argument, false)?;
                    unqualified(argument)?;
                }
                no_nested_aggregate(value, functions)
            }
            _ => invalid(format!(
                "{expr}: a side reads an aggregate on it, as LEFT.{function} or LEFT.count()"
            )),
        },
        ExprKind::Column(name) => invalid(format!(
            "{name}: a MERGE combines two groups, so it has no row to read: read {name} in an \
             aggregate on a side, as in LEFT.{function}"
        )),
        _ if is_aggregate(expr, functions) => invalid(format!(
            "{expr}: a MERGE combines two groups, so say which one's: LEFT.{expr} or RIGHT.{expr}"
        )),
        _ => expr.operands().iter().try_for_each(|operand| merged(functions, declaration, operand)),
    }
}

/// Checks every name in `expr` is one of `declaration`'s parameters, or if `own`, its own name.
fn names<'t>(
    declaration: &Declaration<'t>,
    expr: &syntax::Expr<'t>,
    own: bool,
) -> Result<(), Error<'t>> {
    let function = &declaration.name.name;
    for part in expr.walk() {
        if let ExprKind::Column(name) = &part.kind
            && !(own && name == function)
            && !declaration.parameters.iter().any(|p| p.name.name == *name)
        {
            return Err(Error::new(
                ErrorKind::ColumnNotFound,
                part.text,
                format!("{function} has no parameter called {name}"),
            ));
        }
    }
    Ok(())
}

/// The first of `items` whose `key` an earlier one's equals.
fn repeated<T, K: Eq + Hash>(
    items: impl IntoIterator<Item = T>,
    key: impl Fn(&T) -> K,
) -> Option<T> {
    let mut seen = HashSet::new();
    items.into_iter().find(|item| !seen.insert(key(item)))
}

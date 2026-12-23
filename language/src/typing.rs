//! Types a statement's values, after `check`: each becomes a `typed::Expr`. It checks that:
//! - each call has a version that takes its arguments' types (see `pick`);
//! - a `CONST` parameter's argument is a constant;
//! - a bare number, as `1`, fits the type it takes: that of what it's used with, else an `I64` (a
//!   `U64` if only that holds it) or an `F64` (see `literal`);
//! - a call whose versions differ in their result, as `now()` or `cast(x)`, is used where its type
//!   can be told, or names one: `now::<time(s)>()`;
//! - a `WHERE` or a `WHEN` is a `BOOL`, and a value written to a column or returned is of its type.
//!
//! How it works, in two passes:
//! 1. `resolve` walks the expression bottom up, and finds what each part *could* be, without
//!    choosing. A column is of its type, but a bare number (`1`: which integer type?) and a call
//!    of versions of different results (`cast(qty)`: to which type?) are still open: a
//!    `Resolved`. A call of open arguments is open too, as `cast(qty) + 1`.
//! 2. `Resolved::settle` walks it top down, from the type its use wants, if any, and chooses: in
//!    `price < cast(qty) + 1`, `<` takes `price`'s type, `F32`, on both sides, so the `+` is of
//!    `F32`s, and so are `cast(qty)` and `1`.
//!
//! Where several choices fit, each part keeps its own preference unless its use needs another
//! type (see `pick::Cost`): a bare number prefers its default type, as in `ts - 60`.
//!
//! It doesn't compute anything: `2 * 3` is a call, which the engine computes.
//!
//! A leaf is a part of an expression that this module doesn't type itself: what it means depends
//! on where the expression is used, so the caller types it. It may be a column, a parameter, a
//! group's key or an aggregate call. The walk stops at a leaf and doesn't look inside it, so a leaf
//! can have children of its own, as `sum(x)` or a key `a + b` does.
//!
//! Each entry point takes a `leaf` function, which `resolve` asks of each part, top down, "is this
//! a leaf here?" (see `LeafLookup`). Everything that isn't one is typed the same everywhere.

mod literal;
mod pick;

use crate::duration;
use crate::error::{Error, ErrorKind};
use crate::functions::Functions;
use crate::syntax::{self, ExprKind};
use crate::typed::{Aggregate, Expr, ValueInput};
use crate::types::DataType;
use crate::value::Value;
use literal::Literal;
use pick::Open;

/// A typed expression together with its type.
pub(crate) type Typed<R> = (Expr<R>, DataType);

/// A `leaf` function's answer to "is this part a leaf here?" (see the module's doc):
/// - `Ok(Some(typed))`: yes, and this is it, typed. The walk stops here;
/// - `Ok(None)`: no; type it like any other part, looking inside it;
/// - `Err(_)`: yes, but typing it failed, as an aggregate whose arguments don't fit it.
pub(crate) type LeafLookup<'t, R> = Result<Option<Typed<R>>, Error<'t>>;

/// Types `expr`, with nothing expected of its type. A bare number gets its default type.
///
/// # Errors
/// At a value of a type its use doesn't take, a number out of range, or a call whose type can't
/// be told.
pub(crate) fn value<'t, R: Clone>(
    expr: &syntax::Expr<'t>,
    functions: &Functions,
    leaf: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, R>,
) -> Result<Typed<R>, Error<'t>> {
    resolve(expr, functions, leaf)?.settle(expr, None)
}

/// Types `expr`, which must be of type `to`. A bare number becomes a `to`.
///
/// # Errors
/// As `value`, or if `expr` isn't a `to`.
pub(crate) fn value_of<'t, R: Clone>(
    expr: &syntax::Expr<'t>,
    to: DataType,
    functions: &Functions,
    leaf: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, R>,
) -> Result<Expr<R>, Error<'t>> {
    let (value, _) = resolve(expr, functions, leaf)?.settle(expr, Some(to))?;
    Ok(value)
}

/// Types `expr`, a `WHERE` or a `WHEN`, which must be a `BOOL`.
///
/// # Errors
/// As `value`, or if it isn't a `BOOL`.
pub(crate) fn condition<'t, R: Clone>(
    expr: &syntax::Expr<'t>,
    functions: &Functions,
    leaf: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, R>,
) -> Result<Expr<R>, Error<'t>> {
    if matches!(expr.kind, ExprKind::NullLiteral) {
        return Ok(Expr::Null(DataType::Bool));
    }
    let (value, value_type) = value(expr, functions, leaf)?;
    if value_type != DataType::Bool {
        return Err(Error::new(
            ErrorKind::TypeMismatch,
            expr.text,
            format!("{expr} ({value_type}) isn't a condition: only a BOOL value is one"),
        ));
    }
    Ok(value)
}

/// A helper for `leaf` functions: looks `expr` up by name.
///
/// `names` lists what can be named here, with their types: a table's columns, or a function's
/// parameters. `input` says what kind of input a position in that list is, as
/// `ValueInput::Column`. If `expr` is a bare name and it's at position `i` in `names`, it's read
/// as `input(i)`; otherwise it isn't a name here, and this is `None`.
///
/// So with `names` `[("ts", TIME(s)), ("price", F64)]` and `input` `ValueInput::Column`, `price`
/// is `(Expr::Input(ValueInput::Column(1)), F64)`.
pub(crate) fn named<R>(
    expr: &syntax::Expr,
    names: &[(&str, DataType)],
    input: fn(usize) -> R,
) -> Option<Typed<R>> {
    let ExprKind::Column(name) = &expr.kind else { return None };
    let i = names.iter().position(|(candidate, _)| candidate == name)?;
    let (_, data_type) = names[i];
    Some((Expr::Input(input(i)), data_type))
}

/// If `expr` is a call of an aggregate, types it: its arguments are typed per row, with `row`
/// typing their leaves, and it's the version they fit best (see `pick`). `None` if it isn't one.
///
/// # Errors
/// As `value`, or if versions with different results fit equally well (an aggregate is a leaf of
/// its use, of one type, so it can't wait for its use to choose).
pub(crate) fn aggregate<'t>(
    expr: &syntax::Expr<'t>,
    functions: &Functions,
    row: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, ValueInput>,
) -> Result<Option<(Aggregate, DataType)>, Error<'t>> {
    let ExprKind::Call { function, types, arguments } = &expr.kind else { return Ok(None) };
    if !functions.is_aggregate(function) {
        return Ok(None);
    }
    // The arguments are typed per row, with `row`: that's what makes an aggregate one.
    let resolved = resolve_all(arguments, functions, row)?;
    let open = pick::open(expr, function, types, resolved, functions)?;
    let (function, signature, arguments) = open.choose(expr, None)?;
    let result = signature.result;
    Ok(Some((Aggregate { function, arguments, signature }, result)))
}

/// A value whose type may still be open, until where it's used settles it (see `settle`).
#[derive(Clone)]
enum Resolved<R> {
    /// Of a known type.
    Typed(Expr<R>, DataType),
    /// A literal whose type comes from where it's used: for now, a bare number, as `1`.
    Literal(Literal),
    /// A bare `NULL`, of the type where it's used wants.
    Null,
    /// A call whose versions fit of more than one result type, as `cast(qty)`. Where it's used
    /// chooses one.
    Open(Open<R>),
}

/// Types `expr` and its parts, bottom up: a leaf as `leaf` says, and any other part the same
/// wherever it is.
fn resolve<'t, R: Clone>(
    expr: &syntax::Expr<'t>,
    functions: &Functions,
    leaf: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, R>,
) -> Result<Resolved<R>, Error<'t>> {
    if let Some((value, value_type)) = leaf(expr)? {
        return Ok(Resolved::Typed(value, value_type));
    }
    Ok(match &expr.kind {
        ExprKind::DecimalLiteral(digits) => {
            Resolved::Literal(Literal::Decimal(digits.as_str().into()))
        }
        ExprKind::FloatLiteral(digits) => Resolved::Literal(Literal::Float(digits.as_str().into())),
        ExprKind::BinaryLiteral(digits) => {
            Resolved::Literal(Literal::Binary(digits.as_str().into()))
        }
        ExprKind::OctalLiteral(digits) => Resolved::Literal(Literal::Octal(digits.as_str().into())),
        ExprKind::HexLiteral(digits) => Resolved::Literal(Literal::Hex(digits.as_str().into())),
        ExprKind::DurationLiteral { count, unit } => {
            let Some(nanoseconds) = duration::nanoseconds(count, *unit) else {
                let message =
                    format!("{expr} is out of range for a duration, of at most 292 years");
                return Err(Error::new(ErrorKind::OutOfRange, expr.text, message));
            };
            Resolved::Typed(Expr::Constant(Value::Duration(nanoseconds)), DataType::Duration)
        }
        ExprKind::StringLiteral(text) => {
            Resolved::Typed(Expr::Constant(Value::Text(text.clone())), DataType::Text)
        }
        ExprKind::BoolLiteral(b) => {
            Resolved::Typed(Expr::Constant(Value::Bool(*b)), DataType::Bool)
        }
        ExprKind::NullLiteral => Resolved::Null,
        ExprKind::Call { function, types, arguments } => {
            call(expr, function, types, arguments, functions, leaf)?
        }
        ExprKind::Column(_) | ExprKind::Qualified { .. } | ExprKind::Over(_) => {
            unreachable!("check passed {expr} only where it's a leaf")
        }
    })
}

/// `resolve` of each of `arguments`.
fn resolve_all<'t, R: Clone>(
    arguments: &[syntax::Expr<'t>],
    functions: &Functions,
    leaf: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, R>,
) -> Result<Vec<Resolved<R>>, Error<'t>> {
    arguments.iter().map(|argument| resolve(argument, functions, leaf)).collect()
}

/// Types a call, `function(arguments)` or `function::<types>(arguments)`, as far as its
/// arguments tell (see `pick`). If all the versions they fit are of one result, it's that one's;
/// otherwise it's `Open`, for its use to choose.
fn call<'t, R: Clone>(
    expr: &syntax::Expr<'t>,
    function: &str,
    types: &[DataType],
    arguments: &[syntax::Expr<'t>],
    functions: &Functions,
    leaf: &dyn Fn(&syntax::Expr<'t>) -> LeafLookup<'t, R>,
) -> Result<Resolved<R>, Error<'t>> {
    let resolved = resolve_all(arguments, functions, leaf)?;
    let open = pick::open(expr, function, types, resolved, functions)?;
    if let [result] = open.results()[..] {
        let (value, value_type) = Resolved::Open(open).settle(expr, Some(result))?;
        return Ok(Resolved::Typed(value, value_type));
    }
    Ok(Resolved::Open(open))
}

impl<R: Clone> Resolved<R> {
    /// Closes an open type, given `to`, the type where it's used wants, if it wants one:
    /// - `Typed` is already closed;
    /// - `Literal` becomes a `to`, or, with no `to`, its default type;
    /// - `Null` becomes a `to`;
    /// - `Open` chooses its version of result `to`, or, with no `to`, the one it prefers, and
    ///   settles its arguments as that version's parameters (see `Open::choose`).
    ///
    /// With a `to`, the result is always a `to`.
    ///
    /// # Errors
    /// If a bare number doesn't fit `to`, a bare `NULL` has no `to`, an `Open` has no version of `to` or can't tell which,
    /// or the value is of another type than `to`.
    fn settle<'t>(
        self,
        expr: &syntax::Expr<'t>,
        to: Option<DataType>,
    ) -> Result<Typed<R>, Error<'t>> {
        let (value, value_type) = match self {
            Resolved::Typed(value, value_type) => (value, value_type),
            Resolved::Literal(literal) => literal.typed(expr, to)?,
            Resolved::Null => match to {
                Some(to) => (Expr::Null(to), to),
                None => {
                    return Err(Error::new(
                        ErrorKind::TypeMismatch,
                        expr.text,
                        "nothing says which type this NULL is: cast it, as in (f64) NULL"
                            .to_string(),
                    ));
                }
            },
            Resolved::Open(open) => {
                let (function, signature, arguments) = open.choose(expr, to)?;
                let result = signature.result;
                (Expr::Call { function, arguments, signature }, result)
            }
        };
        match to {
            Some(to) if value_type != to => Err(mismatch(expr, value_type, to)),
            _ => Ok((value, value_type)),
        }
    }
}

/// The error for `expr`, of `value_type`, where a `to` is wanted. Between number types, it hints
/// at a cast, and from a number to a `DURATION`, at a unit.
fn mismatch<'t>(expr: &syntax::Expr<'t>, value_type: DataType, to: DataType) -> Error<'t> {
    let message = if to.is_number() && value_type.is_number() {
        format!("{expr} is {value_type}, not {to}: cast it, as in {}", cast_hint(expr, to))
    } else if to == DataType::Duration && value_type.is_number() {
        format!("{expr} is {value_type}, not {to}: write one with its unit, as in 5m")
    } else {
        format!("{expr} is {value_type}, not {to}")
    };
    Error::new(ErrorKind::TypeMismatch, expr.text, message)
}

/// How to write `expr` cast to `to`, for an error's hint: `(i64) x`, or `(i64) (a + b)`.
fn cast_hint(expr: &syntax::Expr, to: DataType) -> String {
    match expr.kind {
        ExprKind::Call { .. } => format!("({to}) ({expr})"),
        _ => format!("({to}) {expr}"),
    }
}

//! Choosing a call's version, in two steps (see the module's doc in `typing`):
//! - `open`, bottom up: the versions its arguments could fit, each with its `Cost`. It doesn't
//!   choose yet, as what the call is used with may still have to;
//! - `Open::choose`, top down: of those, the one of the result type its use wants, that costs
//!   least. It then settles each argument as that version's parameter.

use super::{Resolved, cast_hint};
use crate::error::{Error, ErrorKind};
use crate::functions::{Functions, Signature};
use crate::syntax::{self, ExprKind};
use crate::typed::Expr;
use crate::types::DataType;
use std::cmp::Reverse;

/// A call whose version isn't chosen yet: of more than one result type, what it's used with picks
/// one (see `choose`).
#[derive(Clone)]
pub(super) struct Open<R> {
    function: String,
    /// The versions its arguments could fit, each with how well (see `cost`). Never empty.
    versions: Vec<(Signature, Cost)>,
    arguments: Vec<Resolved<R>>,
}

/// How well a call's arguments fit a version: lower is better. Compared first by how many open
/// arguments it takes as a type they don't prefer, then by how far its bare numbers are from their
/// default types. So an open argument keeps its own preference unless its use needs another type.
pub(super) type Cost = (u32, u32);

/// The versions of `function`, a call of `arguments` written as `expr`, that `arguments` could
/// fit, unchosen. The turbofish `types` narrows them first.
///
/// # Errors
/// If there's no function `function`, no version of `types`, none takes as many arguments, or
/// the arguments fit none.
pub(super) fn open<'t, R: Clone>(
    expr: &syntax::Expr<'t>,
    function: &str,
    types: &[DataType],
    arguments: Vec<Resolved<R>>,
    functions: &Functions,
) -> Result<Open<R>, Error<'t>> {
    let versions = versions(expr, function, types, functions)?;
    let takes = |signature: &Signature| {
        let n = signature.parameters.len();
        if signature.variadic { arguments.len() >= n } else { arguments.len() == n }
    };
    if !versions.iter().any(takes) {
        return Err(not_as_many(expr, function, &versions[0], arguments.len()));
    }
    let shapes: Vec<Shape> = arguments.iter().map(Shape::of).collect();
    let fitting = |shapes: &[Shape]| -> Vec<(Signature, Cost)> {
        let fits = |signature: &Signature| Some((signature.clone(), cost(signature, shapes)?));
        versions.iter().filter(|signature| takes(signature)).filter_map(fits).collect()
    };
    let fitting_versions = fitting(&shapes);
    if fitting_versions.is_empty() {
        let syntax_arguments = call_arguments(expr);
        let fits = |shapes: &[Shape]| !fitting(shapes).is_empty();
        return Err(no_signature(expr, function, syntax_arguments, &shapes, fits));
    }
    Ok(Open { function: function.to_string(), versions: fitting_versions, arguments })
}

impl<R: Clone> Open<R> {
    /// Its result types, each once, in the order of its versions.
    pub(super) fn results(&self) -> Vec<DataType> {
        let mut results = Vec::new();
        for (signature, _) in &self.versions {
            if !results.contains(&signature.result) {
                results.push(signature.result);
            }
        }
        results
    }

    /// The types it prefers: the results of its versions of the least cost.
    fn preferred(&self) -> Vec<DataType> {
        let least = self.versions.iter().map(|(_, cost)| *cost).min();
        let mut preferred = Vec::new();
        for (signature, cost) in &self.versions {
            if Some(*cost) == least && !preferred.contains(&signature.result) {
                preferred.push(signature.result);
            }
        }
        preferred
    }

    /// How to name its version of the least cost, for an error's hint.
    fn hint(&self) -> String {
        let least = self.versions.iter().min_by_key(|(_, cost)| *cost).expect("a version");
        hint(&self.function, &least.0)
    }

    /// Chooses its version, the call `expr`, as `to` says: of the versions of result `to`, or of
    /// any if there's none, the one of the least cost. Then settles each argument as that
    /// version's parameter. Returns the function's name, the version, and the arguments.
    ///
    /// # Errors
    /// If no version is of result `to`, versions of different results cost the least (with no
    /// `to`), versions tie on an argument still open, or an argument doesn't settle.
    pub(super) fn choose<'t>(
        self,
        expr: &syntax::Expr<'t>,
        to: Option<DataType>,
    ) -> Result<(String, Signature, Vec<Expr<R>>), Error<'t>> {
        let of_to: Vec<&(Signature, Cost)> = self
            .versions
            .iter()
            .filter(|(signature, _)| to.is_none_or(|to| signature.result == to))
            .collect();
        if of_to.is_empty() {
            let to = to.expect("every version, with no `to`");
            return Err(not_of(expr, &self.results(), to, &self.hint()));
        }
        let least = of_to.iter().map(|(_, cost)| *cost).min().expect("a version of `to`");
        let best: Vec<&Signature> = of_to
            .iter()
            .filter(|(_, cost)| *cost == least)
            .map(|(signature, _)| signature)
            .collect();
        let mut results: Vec<DataType> = Vec::new();
        for signature in &best {
            if !results.contains(&signature.result) {
                results.push(signature.result);
            }
        }
        if results.len() > 1 {
            return Err(one_of(expr, &results, &hint(&self.function, best[0])));
        }
        // Versions of one result tie: the first, unless an argument is still open, as
        // `(time(s)) now()`, which could cast from any of `now`'s units.
        if best.len() > 1
            && let Some(open) = self.arguments.iter().find_map(|value| match value {
                Resolved::Open(open) => Some(open),
                _ => None,
            })
        {
            return Err(Error::new(
                ErrorKind::TypeMismatch,
                expr.text,
                format!(
                    "{expr}: can't tell which {} it is: say, as in {}(...)",
                    self.function,
                    open.hint()
                ),
            ));
        }
        let signature = best[0].clone();
        let syntax_arguments = call_arguments(expr);
        let mut arguments = Vec::with_capacity(self.arguments.len());
        for (i, (argument, value)) in syntax_arguments.iter().zip(self.arguments).enumerate() {
            let parameter = signature.parameter(i).expect("a parameter of each argument");
            let (value, _) = value.settle(argument, Some(parameter.data_type))?;
            if parameter.constant && !value.is_constant() {
                return Err(not_constant(expr, &self.function, argument));
            }
            arguments.push(value);
        }
        Ok((self.function, signature, arguments))
    }
}

/// The arguments of `expr`, a call.
fn call_arguments<'e, 't>(expr: &'e syntax::Expr<'t>) -> &'e [syntax::Expr<'t>] {
    match &expr.kind {
        ExprKind::Call { arguments, .. } => arguments,
        _ => unreachable!("only a call has versions"),
    }
}

/// The versions of `function` that the turbofish `types` names. They fix the first type variables:
/// `cast::<i64>` fixes `T` of `cast<T: number, N: number>`.
///
/// # Errors
/// If there's no function `function`, or no version of `types`.
fn versions<'t>(
    expr: &syntax::Expr<'t>,
    function: &str,
    types: &[DataType],
    functions: &Functions,
) -> Result<Vec<Signature>, Error<'t>> {
    let versions = functions.get(function);
    if versions.is_empty() {
        return Err(Error::new(
            ErrorKind::FunctionNotFound,
            expr.text,
            format!("unknown function '{function}'"),
        ));
    }
    let mut of_types = Vec::new();
    for version in versions {
        let bound = &version.signature.types;
        if types.len() > bound.len()
            || types.iter().zip(bound).any(|(written, bound)| written != bound)
        {
            continue;
        }
        of_types.push(version.signature.clone());
    }
    if of_types.is_empty() {
        let types: Vec<String> = types.iter().map(DataType::to_string).collect();
        return Err(Error::new(
            ErrorKind::TypeMismatch,
            expr.text,
            format!("{expr}: {function} has no version of <{}>", types.join(", ")),
        ));
    }
    Ok(of_types)
}

/// How to name `function`'s version of `signature`, as `now::<time(d)>`.
fn hint(function: &str, signature: &Signature) -> String {
    let types: Vec<String> = signature.types.iter().map(DataType::to_string).collect();
    format!("{function}::<{}>", types.join(", "))
}

/// The error for `expr`, which could be any of `types`: name one, as `hint` does.
fn one_of<'t>(expr: &syntax::Expr<'t>, types: &[DataType], hint: &str) -> Error<'t> {
    let types: Vec<String> = types.iter().map(DataType::to_string).collect();
    Error::new(
        ErrorKind::TypeMismatch,
        expr.text,
        format!("{expr} could be of {}: say which, as in {hint}(...)", types.join(", ")),
    )
}

/// The error for `expr`, which could be any of `types`, but must be a `to`.
fn not_of<'t>(expr: &syntax::Expr<'t>, types: &[DataType], to: DataType, hint: &str) -> Error<'t> {
    let types: Vec<String> = types.iter().map(DataType::to_string).collect();
    Error::new(
        ErrorKind::TypeMismatch,
        expr.text,
        format!("{expr} could be of {}, not {to}, as in {hint}(...)", types.join(", ")),
    )
}

/// The error for a call of `function` with `count` arguments, which no version takes. It names
/// how many the first, `signature`, takes.
fn not_as_many<'t>(
    expr: &syntax::Expr<'t>,
    function: &str,
    signature: &Signature,
    count: usize,
) -> Error<'t> {
    let takes = match signature.parameters.len() {
        0 => "no values".to_string(),
        1 => "one value".to_string(),
        n => format!("{n} values"),
    };
    let least = if signature.variadic { "at least " } else { "" };
    Error::new(
        ErrorKind::Invalid,
        expr.text,
        format!("{expr}: {function} takes {least}{takes}, not {count}"),
    )
}

/// What `cost` looks at in an argument.
#[derive(Clone)]
enum Shape {
    Typed(DataType),
    /// A bare number: its default type, whether it's whole, as a `TIME` must be, and whether it
    /// can be bytes, as a `BLOB` is.
    Literal {
        default: DataType,
        whole: bool,
        bytes: bool,
    },
    /// A bare `NULL`, which fits any type.
    Null,
    /// A call not chosen yet: the types it prefers, then any other it could be.
    Open {
        preferred: Vec<DataType>,
        others: Vec<DataType>,
    },
}

impl Shape {
    fn of<R: Clone>(value: &Resolved<R>) -> Self {
        match value {
            Resolved::Typed(_, value_type) => Shape::Typed(*value_type),
            Resolved::Literal(literal) => {
                let (default, whole) = (literal.default_type(), literal.is_whole());
                Shape::Literal { default, whole, bytes: literal.is_bytes() }
            }
            Resolved::Null => Shape::Null,
            Resolved::Open(open) => {
                let preferred = open.preferred();
                let others: Vec<DataType> =
                    open.results().into_iter().filter(|t| !preferred.contains(t)).collect();
                Shape::Open { preferred, others }
            }
        }
    }
}

/// How well `shapes` fit `signature` (see `Cost`), `None` if they don't fit:
/// - a typed argument fits only its own type;
/// - an open one fits each type it could be, but one it doesn't prefer counts against it;
/// - a bare number fits its default type best, then an `F64`, then any other number type, or a
///   `TIME` next to one, or, if it's whole, where the version returns that same `TIME`: so `1 + 1`
///   can be one, but `year(1000)` doesn't guess a unit. It's no `TIME` next to a `DURATION`, which
///   `ts - 60` likely means. In hex or binary, it also fits a `BLOB`.
///
/// So `sqrt(2)` takes an `F64`, `ts > 60` compares `TIME`s, and `price < cast(qty) + 1` adds as
/// `price`'s type.
fn cost(signature: &Signature, shapes: &[Shape]) -> Option<Cost> {
    let with_time = shapes.iter().any(|shape| match shape {
        Shape::Typed(t) => t.is_time(),
        Shape::Open { preferred, others } => preferred.iter().chain(others).any(|t| t.is_time()),
        Shape::Literal { .. } | Shape::Null => false,
    });
    let with_duration = signature.result == DataType::Duration
        || signature.parameters.iter().any(|p| p.data_type == DataType::Duration);
    let (mut overrides, mut distance) = (0, 0);
    for (i, shape) in shapes.iter().enumerate() {
        let to = signature.parameter(i)?.data_type;
        match shape {
            Shape::Typed(from) if *from == to => {}
            Shape::Null => {}
            Shape::Open { preferred, .. } if preferred.contains(&to) => {}
            Shape::Open { others, .. } if others.contains(&to) => overrides += 1,
            Shape::Literal { default, .. } if *default == to => {}
            Shape::Literal { .. } if to == DataType::F64 => distance += 1,
            Shape::Literal { whole, .. }
                if to.is_number()
                    || (to.is_time()
                        && !with_duration
                        && (with_time || (*whole && to == signature.result))) =>
            {
                distance += 2;
            }
            Shape::Literal { bytes: true, .. } if to == DataType::Blob => distance += 2,
            _ => return None,
        }
    }
    Some((overrides, distance))
}

/// The error for a call of `function` whose argument `shapes` fit no version. If casting some
/// typed numbers or TIMEs to one type would fit (see `fits`), it says so: to one of the arguments'
/// types, or an `I64`, or an `F64`. If a `DURATION` in place of its numbers would, it says that.
fn no_signature<'t>(
    expr: &syntax::Expr<'t>,
    function: &str,
    arguments: &[syntax::Expr<'t>],
    shapes: &[Shape],
    fits: impl Fn(&[Shape]) -> bool,
) -> Error<'t> {
    let written: Vec<String> = shapes
        .iter()
        .map(|shape| match shape {
            Shape::Typed(value_type) => value_type.to_string(),
            Shape::Literal { .. } => "a number".to_string(),
            Shape::Null => "NULL".to_string(),
            Shape::Open { preferred, others } => preferred
                .iter()
                .chain(others)
                .map(DataType::to_string)
                .collect::<Vec<_>>()
                .join(" | "),
        })
        .collect();
    let mut message = format!("{expr}: {function} doesn't take ({})", written.join(", "));
    let as_durations = shapes.iter().map(|shape| match shape {
        Shape::Literal { .. } => Shape::Typed(DataType::Duration),
        Shape::Typed(t) if t.is_number() => Shape::Typed(DataType::Duration),
        shape => shape.clone(),
    });
    if fits(&as_durations.collect::<Vec<_>>()) {
        message = format!("{message}: write a duration with its unit, as in 5m, or n * 1m");
        return Error::new(ErrorKind::TypeMismatch, expr.text, message);
    }
    // A number casts to a number, and a TIME to a TIME.
    let castable = |t: DataType| t.is_number() || t.is_time();
    let mut typed: Vec<DataType> = shapes
        .iter()
        .filter_map(|shape| match shape {
            Shape::Typed(t) if castable(*t) => Some(*t),
            _ => None,
        })
        .collect();
    // The finest unit first, which loses nothing.
    typed.sort_by_key(|t| match t {
        DataType::Time(unit) => Reverse(Some(*unit)),
        _ => Reverse(None),
    });
    for to in typed.iter().copied().chain([DataType::I64, DataType::F64]) {
        let cast: Vec<usize> = (0..shapes.len())
            .filter(|&i| {
                matches!(shapes[i], Shape::Typed(from)
                    if from != to && castable(from) && from.is_time() == to.is_time())
            })
            .collect();
        let mut as_cast = shapes.to_vec();
        for &i in &cast {
            as_cast[i] = Shape::Typed(to);
        }
        if let Some(&first) = cast.first()
            && fits(&as_cast)
        {
            let them = if cast.len() == 1 { "it" } else { "them" };
            message = format!("{message}: cast {them}, as in {}", cast_hint(&arguments[first], to));
            break;
        }
    }
    Error::new(ErrorKind::TypeMismatch, expr.text, message)
}

/// The error for `argument` of a call of `function`, which must be constant and isn't.
fn not_constant<'t>(
    expr: &syntax::Expr<'t>,
    function: &str,
    argument: &syntax::Expr<'t>,
) -> Error<'t> {
    Error::new(
        ErrorKind::Invalid,
        argument.text,
        format!(
            "{expr}: {argument} must be a constant, as {function} takes it once for the whole \
             query, not per row"
        ),
    )
}

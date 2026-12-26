//! The functions the engine computes itself, the natives the standard library's declarations of no
//! body name, and with them every function a statement can call, which `load` loads. Each family of
//! natives has a file, with a `Function` for each signature: how it's computed for a value that's
//! the same for every row, and how it's compiled into the loop for one that's computed from each
//! row. Both fail alike. What each takes and returns is the standard library's to say (see
//! `language::functions`).
//!
//! No result is ever wrong: one that doesn't fit its type, or a division by zero, fails the query,
//! as in Postgres. The loop doesn't stop at the row that failed, which would cost a branch per
//! operation. It flags the error in `Errors`, carries on with some value in the result's place, and
//! reports the flags instead of its count once the batch is done.
//!
//! A native is `NULL` if one of its arguments is, and then it doesn't fail, unless it says otherwise,
//! as `AND` does.

mod aggregate;
mod arithmetic;
mod bits;
mod blob;
mod calendar;
mod cast;
mod compare;
mod hex;
mod logic;
mod math;
mod number;
mod text;
mod uuid;

pub(crate) use aggregate::{AggregateFunction, quantile_q};
pub(crate) use cast::emit_cast;

use crate::error::EvaluationError;
use crate::jit::Expr;
use crate::jit::expr::{Argument, Emitted, Errors, RowContext};
use crate::jit::ir::Ir;
use arithmetic::OfDurations;
use language::functions::{Functions, Signature};
use language::syntax::Kind;
use language::types::DataType;
use language::value::Value;
use llvm_sys::prelude::LLVMValueRef;
use number::{by_float, by_integer, by_number};
use std::marker::PhantomData;

/// A signature of one of the engine's functions, as `Add<i8>` is `add` of two `I8`s: how it's
/// computed, and how it's compiled. Each is a value with no fields, so `native_of` hands out a
/// `&'static dyn Function` of it.
pub(crate) trait Function {
    /// It, of `arguments`, of `signature`'s parameters.
    ///
    /// # Errors
    /// As the compiled function fails.
    ///
    /// # Panics
    /// If `arguments` aren't of `signature`'s parameters.
    fn of(&self, signature: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError>;

    /// Emits it, of `arguments`, of `signature`'s parameters, for the current row, `row`.
    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef;

    /// As `of`, of `arguments` that may be `NULL`.
    ///
    /// # Errors
    /// As `of`, if none is.
    fn of_nullable(
        &self,
        signature: &Signature,
        arguments: &[Option<Value>],
    ) -> Result<Option<Value>, EvaluationError> {
        match arguments.iter().cloned().collect::<Option<Vec<Value>>>() {
            Some(arguments) => self.of(signature, &arguments).map(Some),
            None => Ok(None),
        }
    }

    /// As `emit`, of `arguments` that may be `NULL`.
    unsafe fn emit_nullable(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> Emitted {
        unsafe {
            let Some(null) = emit_any_null(row.ir, arguments) else {
                return Emitted::present(self.emit(row, signature, arguments));
            };
            let errors = row.errors.unless(null);
            let row = RowContext { errors: &errors, access: row.access.clone(), ..*row };
            Emitted { value: self.emit(&row, signature, arguments), null: Some(null) }
        }
    }
}

/// The engine's function `name` of `signature`: one for each signature the standard library
/// declares without a body, as `add<N: number>` is one for each number type.
fn native(name: &str, signature: &Signature) -> Option<&'static dyn Function> {
    use DataType::{Duration, I64, Time};
    let function: &'static dyn Function = match (name, types(signature).as_slice()) {
        ("add", [Time(_), Duration]) => &arithmetic::Later,
        ("subtract", [Time(_), Duration]) => &arithmetic::Earlier,
        ("subtract", [Time(_), Time(_)]) => &arithmetic::Difference,
        ("add", [Duration, Duration]) => &OfDurations(arithmetic::Add::<i64>(PhantomData)),
        ("subtract", [Duration, Duration]) => {
            &OfDurations(arithmetic::Subtract::<i64>(PhantomData))
        }
        ("multiply", [Duration, I64]) => &OfDurations(arithmetic::Multiply::<i64>(PhantomData)),
        ("divide", [Duration, I64 | Duration]) => {
            &OfDurations(arithmetic::Divide::<i64>(PhantomData))
        }
        ("negate", [Duration]) => &OfDurations(arithmetic::Negate::<i64>(PhantomData)),
        ("add", [t, _]) => by_number!(*t, arithmetic::Add)?,
        ("subtract", [t, _]) => by_number!(*t, arithmetic::Subtract)?,
        ("multiply", [t, _]) => by_number!(*t, arithmetic::Multiply)?,
        ("divide", [t, _]) => by_number!(*t, arithmetic::Divide)?,
        ("remainder", [t, _]) => by_number!(*t, arithmetic::Remainder)?,
        ("negate", [t]) => by_number!(*t, arithmetic::Negate)?,
        ("bitwise_and", [t, _]) => by_integer!(*t, bits::BitwiseAnd)?,
        ("bitwise_or", [t, _]) => by_integer!(*t, bits::BitwiseOr)?,
        ("bitwise_xor", [t, _]) => by_integer!(*t, bits::BitwiseXor)?,
        ("shift_left", [t, _]) => by_integer!(*t, bits::ShiftLeft)?,
        ("shift_right", [t, _]) => by_integer!(*t, bits::ShiftRight)?,
        ("abs", [t]) => by_number!(*t, math::Abs)?,
        ("sqrt", [t]) => by_float!(*t, math::Sqrt)?,
        ("exp", [t]) => by_float!(*t, math::Exp)?,
        ("ln", [t]) => by_float!(*t, math::Ln)?,
        ("log2", [t]) => by_float!(*t, math::Log2)?,
        ("log10", [t]) => by_float!(*t, math::Log10)?,
        ("sin", [t]) => by_float!(*t, math::Sin)?,
        ("cos", [t]) => by_float!(*t, math::Cos)?,
        ("tan", [t]) => by_float!(*t, math::Tan)?,
        ("floor", [t]) => by_float!(*t, math::Floor)?,
        ("ceil", [t]) => by_float!(*t, math::Ceil)?,
        ("round", [t]) => by_float!(*t, math::Round)?,
        ("trunc", [t]) => by_float!(*t, math::Trunc)?,
        ("pow", [t, _]) => by_float!(*t, math::Pow)?,
        ("equal", [_, _]) => &compare::Equal,
        ("not_equal", [_, _]) => &compare::NotEqual,
        ("less_than", [_, _]) => &compare::LessThan,
        ("less_or_equal", [_, _]) => &compare::LessOrEqual,
        ("greater_than", [_, _]) => &compare::GreaterThan,
        ("greater_or_equal", [_, _]) => &compare::GreaterOrEqual,
        ("least", [_]) => &compare::Least,
        ("greatest", [_]) => &compare::Greatest,
        ("logical_and", [_, _]) => &logic::And,
        ("logical_or", [_, _]) => &logic::Or,
        ("logical_not", [_]) => &logic::Not,
        ("is_null", [_]) => &logic::IsNull,
        ("coalesce", [_]) => &logic::Coalesce,
        ("strlen", [_]) => &text::Strlen,
        ("length", [_]) => &blob::Length,
        ("hex", [DataType::Blob]) => &hex::Hex,
        ("hex", [_]) => &hex::HexInteger,
        ("year", [Time(_)]) => &calendar::Year,
        ("month", [Time(_)]) => &calendar::Month,
        ("day", [Time(_)]) => &calendar::Day,
        ("hour", [Time(_)]) => &calendar::Hour,
        ("minute", [Time(_)]) => &calendar::Minute,
        ("second", [Time(_)]) => &calendar::Second,
        ("day_of_week", [Time(_)]) => &calendar::DayOfWeek,
        ("day_of_year", [Time(_)]) => &calendar::DayOfYear,
        ("bucket", [Time(_), _]) => &calendar::Bucket,
        ("now", []) => &calendar::Now,
        ("date", [_]) => &calendar::Date,
        ("uuid", [_]) => &uuid::Uuid,
        ("cast", [Time(_)]) => &calendar::Cast,
        ("cast", [_]) => by_number!(signature.result, cast::Cast)?,
        _ => return None,
    };
    Some(function)
}

/// The engine's function `name` of `signature`, which a call of it computes.
///
/// # Panics
/// If the engine has none, which `load` made sure it does for every signature the standard library
/// declares without a body.
pub(crate) fn native_of(name: &str, signature: &Signature) -> &'static dyn Function {
    native(name, signature).unwrap_or_else(|| panic!("the engine computes {name}"))
}

/// The bodies of the functions with one that a statement calls, each computed once for it (see
/// `eval::bodies`). A call of none of them is a native's.
#[derive(Clone, Default)]
pub(crate) struct Bodies(Vec<(String, Signature, Expr)>);

impl Bodies {
    /// The body of the function `name` of `signature`, if it has one.
    pub(crate) fn get(&self, name: &str, signature: &Signature) -> Option<&Expr> {
        let mut bodies = self.0.iter();
        let found = bodies.find(|(named, of, _)| named == name && of == signature);
        found.map(|(_, _, body)| body)
    }

    /// Adds the body of the function `name` of `signature`.
    pub(crate) fn add(&mut self, name: &str, signature: &Signature, body: Expr) {
        self.0.push((name.to_string(), signature.clone(), body));
    }
}

/// Loads the functions the engine starts with: the standard library's, of the engine's natives,
/// and each of `libraries`', a file's name and text, in order.
///
/// # Errors
/// If they don't load: the standard library declares a function of no body the engine doesn't
/// compute for one of its signatures, or doesn't declare an aggregate the engine has, which no
/// statement could call, or a file doesn't load (see `Functions::load`).
pub(crate) fn load(libraries: &[(String, String)]) -> Result<Functions, String> {
    let functions = Functions::load(libraries).map_err(|e| e.to_string())?;
    let versions = functions.iter().flat_map(|(name, overloads)| {
        overloads.versions().iter().map(move |version| (name, overloads.kind(), version))
    });
    for (name, kind, function) in versions.filter(|(_, _, function)| function.is_native()) {
        let computed = match kind {
            Kind::Aggregate => {
                AggregateFunction::ALL.iter().any(|aggregate| aggregate.name() == name)
            }
            Kind::Scalar => native(name, &function.signature).is_some(),
        };
        if !computed {
            let types: Vec<String> =
                types(&function.signature).iter().map(ToString::to_string).collect();
            return Err(format!(
                "the standard library declares {name} without a body, but the engine doesn't \
                 compute {name}({})",
                types.join(", ")
            ));
        }
    }
    for aggregate in AggregateFunction::ALL {
        let declared = functions.overloads(aggregate.name()).is_some_and(|overloads| {
            overloads.kind() == Kind::Aggregate
                && overloads.versions().iter().any(language::functions::Function::is_native)
        });
        if !declared {
            return Err(format!(
                "the standard library doesn't declare the aggregate {} without a body",
                aggregate.name()
            ));
        }
    }
    Ok(functions)
}

/// Emits whether any of `arguments` is `NULL`, an `i1`; `None` if none can be.
unsafe fn emit_any_null(ir: &Ir, arguments: &[Argument]) -> Option<LLVMValueRef> {
    let nulls = arguments.iter().filter_map(|argument| argument.null);
    nulls.reduce(|any, null| unsafe { ir.or(any, null) })
}

/// The values of `arguments`.
fn values(arguments: &[Argument]) -> Vec<LLVMValueRef> {
    arguments.iter().map(|argument| argument.value).collect()
}

/// The types of `signature`'s parameters, written once each, a repeated one too.
fn types(signature: &Signature) -> Vec<DataType> {
    signature.parameters.iter().map(|parameter| parameter.data_type).collect()
}

/// Emits `op` of the two `arguments`.
unsafe fn emit_binary(
    ir: &Ir,
    arguments: &[Argument],
    op: unsafe fn(&Ir, LLVMValueRef, LLVMValueRef) -> LLVMValueRef,
) -> LLVMValueRef {
    let [left, right] = values_of(arguments);
    unsafe { op(ir, left, right) }
}

/// The values of `arguments`, as many as `N`.
fn values_of<const N: usize>(arguments: &[Argument]) -> [LLVMValueRef; N] {
    values(arguments)
        .try_into()
        .unwrap_or_else(|values: Vec<_>| panic!("{N} values, not {}", values.len()))
}

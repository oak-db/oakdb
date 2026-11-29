//! Bare numbers, as `1` or `2.5`: written as literals, their type to come from where they're used.

use super::cast_hint;
use crate::error::{Error, ErrorKind};
use crate::syntax;
use crate::typed::Expr;
use crate::types::DataType;
use crate::value::Value;

/// A bare number, as written.
#[derive(Clone, Copy)]
pub(super) enum Literal {
    Integer(i128),
    /// One with a fraction.
    Float(f64),
}

impl Literal {
    /// The number `text`, written as a literal.
    pub(super) fn parse<'t>(expr: &syntax::Expr<'t>, text: &str) -> Result<Self, Error<'t>> {
        let literal = if text.contains('.') {
            text.parse().ok().filter(|value: &f64| value.is_finite()).map(Literal::Float)
        } else {
            text.parse().ok().map(Literal::Integer)
        };
        literal.ok_or_else(|| {
            Error::new(
                ErrorKind::OutOfRange,
                expr.text,
                format!("{text} is out of range for every number type"),
            )
        })
    }

    /// Whether it's a whole number, as a `TIME` must be.
    pub(super) fn is_whole(self) -> bool {
        matches!(self, Literal::Integer(_))
    }

    /// Its type with nothing to take one from.
    pub(super) fn default_type(self) -> DataType {
        match self {
            Literal::Integer(n) if i64::try_from(n).is_ok() => DataType::I64,
            Literal::Integer(_) => DataType::U64,
            Literal::Float(_) => DataType::F64,
        }
    }

    /// It as a `to` if that's a number type or `TIME`, else of its default type.
    pub(super) fn typed<'t, R>(
        self,
        expr: &syntax::Expr<'t>,
        to: Option<DataType>,
    ) -> Result<(Expr<R>, DataType), Error<'t>> {
        let to = match to {
            Some(to) if to.is_number() || to.is_time() => to,
            _ => self.default_type(),
        };
        let value = match (self, to) {
            (Literal::Integer(n), DataType::Time(unit)) => {
                let time = u64::try_from(n).map_err(|_| {
                    Error::new(
                        ErrorKind::OutOfRange,
                        expr.text,
                        format!("{expr} is out of range for TIME({unit})"),
                    )
                })?;
                Value::Time { time, unit }
            }
            (Literal::Float(_), DataType::Time(_)) => {
                return Err(Error::new(
                    ErrorKind::TypeMismatch,
                    expr.text,
                    format!("{expr} isn't a whole number, as a TIME is"),
                ));
            }
            _ => self.as_number(expr, to)?,
        };
        Ok((Expr::Constant(value), to))
    }

    /// It as a `number_type`. Only a whole number converts to an integer type.
    fn as_number<'t>(
        self,
        expr: &syntax::Expr<'t>,
        number_type: DataType,
    ) -> Result<Value, Error<'t>> {
        // As a float, rounded if no float holds it.
        #[allow(clippy::cast_precision_loss)]
        let float = match self {
            Literal::Integer(n) => n as f64,
            Literal::Float(x) => x,
        };
        let number = match self {
            _ if number_type == DataType::F64 => Some(Value::F64(float)),
            _ if number_type == DataType::F32 => {
                #[allow(clippy::cast_possible_truncation)]
                let narrowed = float as f32;
                // Out of range if it overflows an F32.
                narrowed.is_finite().then_some(Value::F32(narrowed))
            }
            Literal::Integer(n) => match number_type {
                DataType::I8 => i8::try_from(n).ok().map(Value::I8),
                DataType::I16 => i16::try_from(n).ok().map(Value::I16),
                DataType::I32 => i32::try_from(n).ok().map(Value::I32),
                DataType::I64 => i64::try_from(n).ok().map(Value::I64),
                DataType::U8 => u8::try_from(n).ok().map(Value::U8),
                DataType::U16 => u16::try_from(n).ok().map(Value::U16),
                DataType::U32 => u32::try_from(n).ok().map(Value::U32),
                DataType::U64 => u64::try_from(n).ok().map(Value::U64),
                _ => unreachable!("an integer type: the float types are taken above"),
            },
            Literal::Float(_) => {
                return Err(Error::new(
                    ErrorKind::TypeMismatch,
                    expr.text,
                    format!(
                        "{expr} isn't a whole number, as {number_type} is: cast it, as in {}",
                        cast_hint(expr, number_type)
                    ),
                ));
            }
        };
        number.ok_or_else(|| {
            Error::new(
                ErrorKind::OutOfRange,
                expr.text,
                format!("{expr} is out of range for {number_type}"),
            )
        })
    }
}

//! Bare number literals, as `1`, `2.5` or `0xFF`: their type comes from where they're used. Next
//! to a `BLOB`, a hex or binary one is bytes: `0x00FF` is two.

use super::cast_hint;
use crate::error::{Error, ErrorKind};
use crate::syntax;
use crate::typed::Expr;
use crate::types::DataType;
use crate::value::Value;

/// A bare number's digits, as written after its prefix, read once its type is known. Never
/// negative, as `-` is a call of `negate`.
#[derive(Clone)]
pub(super) enum Literal {
    Decimal(Box<str>),
    Float(Box<str>),
    Binary(Box<str>),
    Octal(Box<str>),
    Hex(Box<str>),
}

impl Literal {
    /// Its value, if it's whole and a `u64` holds it.
    fn value(&self) -> Option<u64> {
        let (digits, radix) = match self {
            Literal::Decimal(digits) => (digits, 10),
            Literal::Binary(digits) => (digits, 2),
            Literal::Octal(digits) => (digits, 8),
            Literal::Hex(digits) => (digits, 16),
            Literal::Float(_) => return None,
        };
        u64::from_str_radix(digits, radix).ok()
    }

    /// Its value as an `f64`
    fn as_f64(&self) -> Option<f64> {
        match self {
            Literal::Decimal(digits) | Literal::Float(digits) => digits.parse().ok(),
            #[allow(clippy::cast_precision_loss)]
            integer => integer.value().map(|n| n as f64),
        }
    }

    /// Whether it can be bytes: it's in hex or binary.
    pub(super) fn is_bytes(&self) -> bool {
        matches!(self, Literal::Hex(_) | Literal::Binary(_))
    }

    /// Its bytes, as a `BLOB`: in hex, two digits a byte, and in binary, eight.
    ///
    /// # Errors
    /// If it's in another base, or its digits don't make whole bytes.
    fn bytes<'t>(&self, expr: &syntax::Expr<'t>) -> Result<Vec<u8>, Error<'t>> {
        let (digits, radix, per_byte) = match self {
            Literal::Hex(digits) => (digits, 16, 2),
            Literal::Binary(digits) => (digits, 2, 8),
            _ => {
                return Err(Error::new(
                    ErrorKind::TypeMismatch,
                    expr.text,
                    format!("{expr} isn't bytes: write a BLOB in hex or binary, as 0x00ff"),
                ));
            }
        };
        if digits.len() % per_byte != 0 {
            return Err(Error::new(
                ErrorKind::TypeMismatch,
                expr.text,
                format!("{expr} isn't whole bytes: a BLOB takes {per_byte} of its digits a byte"),
            ));
        }
        let byte = |digits: &[u8]| {
            let digits = std::str::from_utf8(digits).expect("the lexer took ASCII digits");
            u8::from_str_radix(digits, radix).expect("a byte's digits")
        };
        Ok(digits.as_bytes().chunks(per_byte).map(byte).collect())
    }

    /// Whether it's a whole number, as a `TIME` must be.
    pub(super) fn is_whole(&self) -> bool {
        !matches!(self, Literal::Float(_))
    }

    /// Its type with nothing to take one from.
    pub(super) fn default_type(&self) -> DataType {
        if !self.is_whole() {
            return DataType::F64;
        }
        match self.value() {
            Some(n) if i64::try_from(n).is_ok() => DataType::I64,
            // Past an `I64`, a `U64`. Past a `U64` too, still a `U64`: typing it then says it's out
            // of range for one.
            _ => DataType::U64,
        }
    }

    /// It as a `to` if that's a number type, `TIME` or `BLOB`, else of its default type.
    pub(super) fn typed<'t, R>(
        self,
        expr: &syntax::Expr<'t>,
        to: Option<DataType>,
    ) -> Result<(Expr<R>, DataType), Error<'t>> {
        if to == Some(DataType::Blob) {
            return Ok((Expr::Constant(Value::Blob(self.bytes(expr)?)), DataType::Blob));
        }
        let to = match to {
            Some(to) if to.is_number() || to.is_time() => to,
            _ => self.default_type(),
        };
        let out_of_range = || {
            Error::new(ErrorKind::OutOfRange, expr.text, format!("{expr} is out of range for {to}"))
        };
        let value = match &self {
            literal if to.is_float() => {
                literal.as_f64().and_then(|x| as_float(x, to)).ok_or_else(out_of_range)?
            }
            Literal::Float(_) if to.is_time() => {
                return Err(Error::new(
                    ErrorKind::TypeMismatch,
                    expr.text,
                    format!("{expr} isn't a whole number, as a TIME is"),
                ));
            }
            Literal::Float(_) => {
                return Err(Error::new(
                    ErrorKind::TypeMismatch,
                    expr.text,
                    format!(
                        "{expr} isn't a whole number, as {to} is: cast it, as in {}",
                        cast_hint(expr, to)
                    ),
                ));
            }
            whole => {
                let n = whole.value().ok_or_else(out_of_range)?;
                match to {
                    DataType::Time(unit) => Value::Time { time: n, unit },
                    _ => as_number(n, to).ok_or_else(out_of_range)?,
                }
            }
        };
        Ok((Expr::Constant(value), to))
    }
}

/// Whole number `n` as integer type `number_type`, `None` if it doesn't hold it.
fn as_number(n: u64, number_type: DataType) -> Option<Value> {
    match number_type {
        DataType::I8 => i8::try_from(n).ok().map(Value::I8),
        DataType::I16 => i16::try_from(n).ok().map(Value::I16),
        DataType::I32 => i32::try_from(n).ok().map(Value::I32),
        DataType::I64 => i64::try_from(n).ok().map(Value::I64),
        DataType::U8 => u8::try_from(n).ok().map(Value::U8),
        DataType::U16 => u16::try_from(n).ok().map(Value::U16),
        DataType::U32 => u32::try_from(n).ok().map(Value::U32),
        DataType::U64 => Some(Value::U64(n)),
        _ => unreachable!("an integer type: a float type takes `Literal::as_f64`"),
    }
}

/// `x` as `number_type`, if it's a float type that holds it: a big enough `x` overflows to
/// infinity.
fn as_float(x: f64, number_type: DataType) -> Option<Value> {
    match number_type {
        DataType::F64 => x.is_finite().then_some(Value::F64(x)),
        DataType::F32 => {
            #[allow(clippy::cast_possible_truncation)]
            let narrowed = x as f32;
            narrowed.is_finite().then_some(Value::F32(narrowed))
        }
        _ => None,
    }
}

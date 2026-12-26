//! Rust primitives for the number types, so a numeric function is written once as a generic, as
//! `Add<N>`. Integer operations fail when the result doesn't fit; float ones are IEEE.

use crate::error::EvaluationError;
use language::types::DataType;
use language::value::Value;
use num_traits::{CheckedNeg, CheckedRem, CheckedShl, CheckedShr, NumCast, PrimInt};

/// The primitive of a number type.
pub(super) trait Number: Copy + NumCast {
    const TYPE: DataType;

    /// `value`, a number of this type.
    ///
    /// # Panics
    /// If it isn't.
    fn of(value: &Value) -> Self;

    fn value(self) -> Value;

    fn add(self, other: Self) -> Result<Self, EvaluationError>;
    fn subtract(self, other: Self) -> Result<Self, EvaluationError>;
    fn multiply(self, other: Self) -> Result<Self, EvaluationError>;
    fn divide(self, other: Self) -> Result<Self, EvaluationError>;
    /// What's left of `self` divided by `other`, with the sign of `self`.
    fn remainder(self, other: Self) -> Result<Self, EvaluationError>;
    fn negate(self) -> Result<Self, EvaluationError>;
    fn abs(self) -> Result<Self, EvaluationError>;
}

/// The two numbers of `arguments`, of `N`.
pub(super) fn numbers<N: Number>(arguments: &[Value]) -> [N; 2] {
    [N::of(&arguments[0]), N::of(&arguments[1])]
}

/// An integer type's primitive.
pub(super) trait Integer:
    Number + PrimInt + CheckedNeg + CheckedRem + CheckedShl + CheckedShr
{
}

impl<I: Number + PrimInt + CheckedNeg + CheckedRem + CheckedShl + CheckedShr> Integer for I {}

/// A float type's primitive.
pub(super) trait Float: Number + num_traits::Float {}

impl<F: Number + num_traits::Float> Float for F {}

/// `Number` of each integer primitive, of its variant of `Value` and `DataType`.
macro_rules! integer {
    ($($primitive:ty => $variant:ident),*) => {$(
        impl Number for $primitive {
            const TYPE: DataType = DataType::$variant;

            fn of(value: &Value) -> Self {
                let Value::$variant(x) = value else {
                    panic!("{value:?} isn't a {}", Self::TYPE)
                };
                *x
            }

            fn value(self) -> Value {
                Value::$variant(self)
            }

            fn add(self, other: Self) -> Result<Self, EvaluationError> {
                self.checked_add(other).ok_or(EvaluationError::OutOfRange)
            }

            fn subtract(self, other: Self) -> Result<Self, EvaluationError> {
                self.checked_sub(other).ok_or(EvaluationError::OutOfRange)
            }

            fn multiply(self, other: Self) -> Result<Self, EvaluationError> {
                self.checked_mul(other).ok_or(EvaluationError::OutOfRange)
            }

            fn divide(self, other: Self) -> Result<Self, EvaluationError> {
                if other == 0 {
                    return Err(EvaluationError::DivisionByZero);
                }
                self.checked_div(other).ok_or(EvaluationError::OutOfRange)
            }

            fn remainder(self, other: Self) -> Result<Self, EvaluationError> {
                if other == 0 {
                    return Err(EvaluationError::DivisionByZero);
                }
                // Nothing is left of the most negative value divided by -1, as in compiled code.
                Ok(self.checked_rem(other).unwrap_or(0))
            }

            fn negate(self) -> Result<Self, EvaluationError> {
                // The most negative value has no positive.
                CheckedNeg::checked_neg(&self).ok_or(EvaluationError::OutOfRange)
            }

            #[allow(unused_comparisons)] // An unsigned integer is never below 0.
            fn abs(self) -> Result<Self, EvaluationError> {
                if self < 0 { self.negate() } else { Ok(self) }
            }
        }
    )*};
}

integer!(i8 => I8, i16 => I16, i32 => I32, i64 => I64, u8 => U8, u16 => U16, u32 => U32, u64 => U64);

/// `Number` of each float primitive. Float arithmetic is IEEE: it never fails.
macro_rules! float {
    ($($primitive:ty => $variant:ident),*) => {$(
        impl Number for $primitive {
            const TYPE: DataType = DataType::$variant;

            fn of(value: &Value) -> Self {
                let Value::$variant(x) = value else {
                    panic!("{value:?} isn't a {}", Self::TYPE)
                };
                *x
            }

            fn value(self) -> Value {
                Value::$variant(self)
            }

            fn add(self, other: Self) -> Result<Self, EvaluationError> {
                Ok(self + other)
            }

            fn subtract(self, other: Self) -> Result<Self, EvaluationError> {
                Ok(self - other)
            }

            fn multiply(self, other: Self) -> Result<Self, EvaluationError> {
                Ok(self * other)
            }

            fn divide(self, other: Self) -> Result<Self, EvaluationError> {
                Ok(self / other)
            }

            fn remainder(self, other: Self) -> Result<Self, EvaluationError> {
                Ok(self % other)
            }

            fn negate(self) -> Result<Self, EvaluationError> {
                Ok(-self)
            }

            fn abs(self) -> Result<Self, EvaluationError> {
                Ok(<$primitive>::abs(self))
            }
        }
    )*};
}

float!(f32 => F32, f64 => F64);

/// The `Function` `$function<T>`, with `T` the primitive of `$number_type`; `None` if it isn't
/// a number type.
macro_rules! by_number {
    ($number_type:expr, $($function:ident)::+) => {
        match $number_type {
            number_type @ (DataType::F32 | DataType::F64) => by_float!(number_type, $($function)::+),
            number_type => by_integer!(number_type, $($function)::+),
        }
    };
}

/// The `Function` `$function<T>`, with `T` the primitive of `$number_type`; `None` if it isn't
/// an integer type.
macro_rules! by_integer {
    ($number_type:expr, $($function:ident)::+) => {
        match $number_type {
            DataType::I8 => Some(&$($function)::+::<i8>(PhantomData) as &'static dyn Function),
            DataType::I16 => Some(&$($function)::+::<i16>(PhantomData) as &'static dyn Function),
            DataType::I32 => Some(&$($function)::+::<i32>(PhantomData) as &'static dyn Function),
            DataType::I64 => Some(&$($function)::+::<i64>(PhantomData) as &'static dyn Function),
            DataType::U8 => Some(&$($function)::+::<u8>(PhantomData) as &'static dyn Function),
            DataType::U16 => Some(&$($function)::+::<u16>(PhantomData) as &'static dyn Function),
            DataType::U32 => Some(&$($function)::+::<u32>(PhantomData) as &'static dyn Function),
            DataType::U64 => Some(&$($function)::+::<u64>(PhantomData) as &'static dyn Function),
            _ => None,
        }
    };
}

/// The `Function` `$function<T>`, with `T` the primitive of `$number_type`; `None` if it isn't
/// a float type.
macro_rules! by_float {
    ($number_type:expr, $($function:ident)::+) => {
        match $number_type {
            DataType::F32 => Some(&$($function)::+::<f32>(PhantomData) as &'static dyn Function),
            DataType::F64 => Some(&$($function)::+::<f64>(PhantomData) as &'static dyn Function),
            _ => None,
        }
    };
}

pub(super) use {by_float, by_integer, by_number};

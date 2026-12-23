//! Why a statement or an insert failed, as the engine replies with it.

use crate::interpreter::{MAX_RESULT_BYTES, MAX_ROWS};
use crate::jit::arena::{MAX_BATCH, MAX_VALUE};
use api::engine::v1::{self as proto, ErrorCode};
use language::ErrorKind;
use std::fmt;

/// Why a statement failed, as the reply's `Error`.
#[derive(Debug)]
pub struct ExecuteError {
    pub code: ErrorCode,
    pub message: String,
}

impl ExecuteError {
    pub fn new(code: ErrorCode, message: String) -> Self {
        ExecuteError { code, message }
    }

    /// The engine's `operation` failed, not the statement, for `cause`.
    pub fn internal(operation: &str, cause: impl fmt::Display) -> Self {
        ExecuteError::new(ErrorCode::Internal, format!("{operation} failed: {cause}"))
    }

    /// The result is larger than `MAX_RESULT_BYTES`, so it has to be streamed instead.
    pub fn result_too_large() -> Self {
        ExecuteError::new(
            ErrorCode::ResultTooLarge,
            format!(
                "result is larger than {MAX_RESULT_BYTES} bytes; use ExecuteStatementStreaming to \
                 get it"
            ),
        )
    }

    /// The error for a failed evaluation, shown as `message`.
    pub fn evaluation(error: EvaluationError, message: String) -> Self {
        let code = match error {
            EvaluationError::OutOfRange => ErrorCode::OutOfRange,
            EvaluationError::DivisionByZero
            | EvaluationError::NotWhole
            | EvaluationError::NoWidth
            | EvaluationError::NotADate
            | EvaluationError::NotAUuid
            | EvaluationError::FrameTooLong
            | EvaluationError::TooLarge => ErrorCode::Invalid,
        };
        ExecuteError::new(code, message)
    }
}

/// Rendered, with its `^` and labels.
impl From<language::Error<'_>> for ExecuteError {
    fn from(error: language::Error<'_>) -> Self {
        let code = match error.kind {
            ErrorKind::Syntax | ErrorKind::Incomplete => ErrorCode::Syntax,
            ErrorKind::TableNotFound => ErrorCode::TableNotFound,
            ErrorKind::TableAlreadyExists => ErrorCode::TableAlreadyExists,
            ErrorKind::FunctionNotFound => ErrorCode::FunctionNotFound,
            ErrorKind::FunctionAlreadyExists => ErrorCode::FunctionAlreadyExists,
            ErrorKind::ColumnNotFound => ErrorCode::ColumnNotFound,
            ErrorKind::ColumnMismatch => ErrorCode::ColumnMismatch,
            ErrorKind::ColumnNotNullable => ErrorCode::ColumnNotNullable,
            ErrorKind::TypeMismatch => ErrorCode::TypeMismatch,
            ErrorKind::OutOfRange => ErrorCode::OutOfRange,
            ErrorKind::Invalid => ErrorCode::Invalid,
        };
        ExecuteError::new(code, error.to_string())
    }
}

impl From<EvaluationError> for ExecuteError {
    fn from(error: EvaluationError) -> Self {
        ExecuteError::evaluation(error, error.to_string())
    }
}

impl fmt::Display for ExecuteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ExecuteError {}

impl From<ExecuteError> for proto::Error {
    fn from(error: ExecuteError) -> Self {
        proto::Error { code: error.code.into(), message: error.message }
    }
}

/// Why computing a value failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationError {
    /// An integer divided by 0. A float divided by 0 is an infinity or a NaN instead.
    DivisionByZero,
    /// A result outside its type's range: an integer that overflowed, a float cast to an integer it
    /// doesn't fit, or a `TIME` before 0 or past the last one.
    OutOfRange,
    /// A `DURATION` that isn't whole in the unit of the `TIME` it's used with.
    NotWhole,
    /// `bucket`'s width isn't more than 0.
    NoWidth,
    /// `date`'s text isn't a date its `TIME`'s unit holds.
    NotADate,
    /// `uuid`'s text isn't a UUID.
    NotAUuid,
    /// A computed TEXT or BLOB passed the arena's limits.
    TooLarge,
    /// An `OVER`'s frame has more rows than fit in memory.
    FrameTooLong,
}

impl fmt::Display for EvaluationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvaluationError::DivisionByZero => write!(f, "division by zero"),
            EvaluationError::OutOfRange => write!(f, "a value is out of range for its type"),
            EvaluationError::NotWhole => write!(
                f,
                "a duration isn't whole in its TIME's unit, as 1h isn't for a TIME(d): cast the \
                 TIME to a finer one, as in (time(s)) ts"
            ),
            EvaluationError::FrameTooLong => {
                write!(f, "a RANGE can't go back more than {MAX_ROWS} rows")
            }
            EvaluationError::NoWidth => write!(f, "a bucket's width must be more than 0"),
            EvaluationError::TooLarge => write!(
                f,
                "the query's computed TEXT or BLOB values are too large: one may take {} MB, and those \
                 computed at once {} MB",
                MAX_VALUE >> 20,
                MAX_BATCH >> 20
            ),
            EvaluationError::NotAUuid => write!(
                f,
                "it isn't a UUID: one is written as 32 hex digits, with or without dashes"
            ),
            EvaluationError::NotADate => write!(
                f,
                "it isn't a date its TIME holds: one is written 'YYYY-MM-DD', 'YYYY-MM-DD HH:MM' \
                 or 'YYYY-MM-DD HH:MM:SS[.fraction]', from 1970, no finer than the TIME's unit"
            ),
        }
    }
}

impl std::error::Error for EvaluationError {}

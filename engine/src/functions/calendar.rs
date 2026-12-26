//! Functions of `TIME`s, in UTC: the parts `year`, `month` (1 to 12), `day` (1 to 31), `hour`,
//! `minute`, `second`, `day_of_week` (0 for Sunday) and `day_of_year` (1 to 366); `bucket`; `cast`
//! between units; `now`; and `date`. Each covers every unit, read from its signature.

use super::arithmetic::{emit_checked, emit_in_units, in_units, time_unit};
use super::{Function, values_of};
use crate::error::EvaluationError;
use crate::jit::expr::{Argument, RowContext};
use crate::jit::ir::Ir;
use language::functions::Signature;
use language::time::{LAST_DAY, civil_from_days, days_from_civil, split};
use language::types::{DataType, TimeUnit};
use language::value::Value;
use llvm_sys::LLVMIntPredicate;
use llvm_sys::prelude::LLVMValueRef;
use std::time::{SystemTime, UNIX_EPOCH};

/// A part of a `TIME`, as `emit_part` compiles it.
#[derive(Clone, Copy)]
enum Part {
    Year,
    Month,
    Day,
    Hour,
    Minute,
    Second,
    DayOfWeek,
    DayOfYear,
}

/// One function per part: `$part` of a `TIME`, as an `I64`.
macro_rules! parts {
    ($($function:ident: $part:ident;)*) => {$(
        #[doc = concat!("`", stringify!($part), "` of a `TIME`.")]
        pub(super) struct $function;

        impl Function for $function {
            fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
                let [Value::Time { time, unit }] = arguments else {
                    panic!("{} of {arguments:?}", stringify!($part))
                };
                // Even the last TIME's year is far below the largest I64.
                Ok(Value::I64($part(*time, *unit).cast_signed()))
            }

            unsafe fn emit(&self,
                row: &RowContext,
                signature: &Signature,
                arguments: &[Argument],
            ) -> LLVMValueRef {
                unsafe {
                    let [t] = values_of(arguments);
                    emit_part(row.ir, Part::$function, t, time_unit(signature))
                }
            }
        }
    )*};
}

parts! {
    Year: year;
    Month: month;
    Day: day;
    Hour: hour;
    Minute: minute;
    Second: second;
    DayOfWeek: day_of_week;
    DayOfYear: day_of_year;
}

/// The year of `time`, of `unit`: 1970 or later.
fn year(time: u64, unit: TimeUnit) -> u64 {
    civil_from_days(split(time, unit).0).0
}

/// The month of `time`, of `unit`: 1 to 12.
fn month(time: u64, unit: TimeUnit) -> u64 {
    civil_from_days(split(time, unit).0).1
}

/// The day of the month of `time`, of `unit`: 1 to 31.
fn day(time: u64, unit: TimeUnit) -> u64 {
    civil_from_days(split(time, unit).0).2
}

/// The hour of `time`, of `unit`: 0 to 23.
fn hour(time: u64, unit: TimeUnit) -> u64 {
    split(time, unit).1 / TimeUnit::Hours.nanoseconds()
}

/// The minute of `time`, of `unit`: 0 to 59.
fn minute(time: u64, unit: TimeUnit) -> u64 {
    split(time, unit).1 / TimeUnit::Minutes.nanoseconds() % 60
}

/// The second of `time`, of `unit`: 0 to 59.
fn second(time: u64, unit: TimeUnit) -> u64 {
    split(time, unit).1 / TimeUnit::Seconds.nanoseconds() % 60
}

/// The day of the week of `time`, of `unit`: 0 for Sunday to 6 for Saturday. Hinnant's
/// `weekday_from_days`: 1970-01-01 was a Thursday.
fn day_of_week(time: u64, unit: TimeUnit) -> u64 {
    (split(time, unit).0 + 4) % 7
}

/// The day of the year of `time`, of `unit`: 1 to 366.
fn day_of_year(time: u64, unit: TimeUnit) -> u64 {
    let days = split(time, unit).0;
    days - days_from_civil(civil_from_days(days).0, 1, 1) + 1
}

/// `bucket` of a `TIME` and a width, a `DURATION`.
pub(super) struct Bucket;

impl Function for Bucket {
    /// # Errors
    /// `NoWidth` for a width that isn't more than 0, and `NotWhole` for one that isn't whole in the
    /// `TIME`'s unit.
    fn of(&self, _: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Time { time, unit }, Value::Duration(width)] = arguments else {
            panic!("bucket of {arguments:?}")
        };
        if *width <= 0 {
            return Err(EvaluationError::NoWidth);
        }
        let width = in_units(*width, *unit)?.cast_unsigned();
        // Down to a multiple of `width`.
        Ok(Value::Time { time: time - time % width, unit: *unit })
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef {
        let ir = row.ir;
        unsafe {
            let [time, width] = values_of(arguments);
            let no_width = ir.icmp(LLVMIntPredicate::LLVMIntSLE, width, ir.const_i64(0));
            row.errors.raise(ir, EvaluationError::NoWidth, no_width);
            let width = emit_in_units(ir, row.errors, width, time_unit(signature));
            // Less than a unit is 0 of them, which would trap the CPU: a row that failed divides by
            // 1 instead.
            let is_zero = ir.icmp(LLVMIntPredicate::LLVMIntEQ, width, ir.const_i64(0));
            ir.sub(time, ir.urem(time, ir.select(is_zero, ir.const_i64(1), width)))
        }
    }
}

/// `cast` of a `TIME` to the result's unit. To a finer unit it multiplies, and fails past the last
/// `TIME`; to a coarser one it truncates.
pub(super) struct Cast;

impl Function for Cast {
    /// # Errors
    /// `OutOfRange` past the last `TIME`.
    fn of(&self, signature: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Time { time, unit: from }] = arguments else { panic!("cast of {arguments:?}") };
        let to = result_unit(signature);
        let time =
            if to >= *from { finer(*time, *from, to)? } else { time / to.in_units_of(*from) };
        Ok(Value::Time { time, unit: to })
    }

    unsafe fn emit(
        &self,
        row: &RowContext,
        signature: &Signature,
        arguments: &[Argument],
    ) -> LLVMValueRef {
        let (from, to) = (time_unit(signature), result_unit(signature));
        unsafe {
            let [t] = values_of(arguments);
            if to >= from {
                let factor = row.ir.const_i64(from.in_units_of(to));
                let multiply = c"llvm.umul.with.overflow";
                emit_checked(row.ir, row.errors, multiply, DataType::U64, t, factor)
            } else {
                row.ir.udiv(t, row.ir.const_i64(to.in_units_of(from)))
            }
        }
    }
}

/// `now`: the time now, in the result's unit, truncated. Computed once per statement (see
/// `eval::fold`).
pub(super) struct Now;

impl Function for Now {
    /// # Panics
    /// If the clock is set before 1970, or past the last `TIME(ns)`.
    fn of(&self, signature: &Signature, _: &[Value]) -> Result<Value, EvaluationError> {
        let unit = result_unit(signature);
        let now =
            SystemTime::now().duration_since(UNIX_EPOCH).expect("the clock is set after 1970");
        let now = u64::try_from(now.as_nanos()).expect("the clock is set before the last TIME(ns)");
        Ok(Value::Time { time: now / unit.nanoseconds(), unit })
    }

    unsafe fn emit(&self, _: &RowContext, _: &Signature, _: &[Argument]) -> LLVMValueRef {
        unreachable!("now() is computed before the loop (see `eval::fold`)")
    }
}

/// `date` of a text, a `TIME` of its signature's unit.
pub(super) struct Date;

impl Function for Date {
    /// # Errors
    /// `NotADate` if the text isn't a date, or is more precise than the unit; `OutOfRange` past
    /// the last `TIME`.
    fn of(&self, signature: &Signature, arguments: &[Value]) -> Result<Value, EvaluationError> {
        let [Value::Text(written)] = arguments else { panic!("date of {arguments:?}") };
        let unit = result_unit(signature);
        let (time, written_unit) =
            language::time::parse(written).ok_or(EvaluationError::NotADate)?;
        let time = if unit >= written_unit {
            finer(time, written_unit, unit)?
        } else {
            let per = unit.in_units_of(written_unit);
            if !time.is_multiple_of(per) {
                return Err(EvaluationError::NotADate);
            }
            time / per
        };
        Ok(Value::Time { time, unit })
    }

    unsafe fn emit(&self, _: &RowContext, _: &Signature, _: &[Argument]) -> LLVMValueRef {
        unreachable!("date takes a constant, so it's computed before the loop (see `eval::fold`)")
    }
}

/// The unit of `signature`'s result, a `TIME`.
fn result_unit(signature: &Signature) -> TimeUnit {
    let DataType::Time(unit) = signature.result else { panic!("not a TIME") };
    unit
}

/// Emits `part` of the `TIME` `time`, of `unit`, as an `I64`: the part functions above, compiled.
unsafe fn emit_part(ir: &Ir, part: Part, time: LLVMValueRef, unit: TimeUnit) -> LLVMValueRef {
    unsafe {
        let n = |n: u64| ir.const_i64(n);
        let (add, sub, mul) = (|x, y| ir.add(x, y), |x, y| ir.sub(x, y), |x, y| ir.mul(x, y));
        let (div, rem) = (|x, y| ir.udiv(x, y), |x, y| ir.urem(x, y));

        // `language::time::split`.
        let per_day = n(TimeUnit::Days.in_units_of(unit));
        let days = div(time, per_day);
        let days =
            ir.select(ir.icmp(LLVMIntPredicate::LLVMIntULT, days, n(LAST_DAY)), days, n(LAST_DAY));
        let nanoseconds = mul(rem(time, per_day), n(unit.nanoseconds()));
        match part {
            Part::Second => rem(div(nanoseconds, n(TimeUnit::Seconds.nanoseconds())), n(60)),
            Part::Minute => rem(div(nanoseconds, n(TimeUnit::Minutes.nanoseconds())), n(60)),
            Part::Hour => div(nanoseconds, n(TimeUnit::Hours.nanoseconds())),
            // Hinnant's `weekday_from_days`: 1970-01-01 was a Thursday.
            Part::DayOfWeek => rem(add(days, n(4)), n(7)),
            Part::Year => emit_civil_from_days(ir, days).year,
            Part::Month => emit_civil_from_days(ir, days).month,
            Part::Day => emit_civil_from_days(ir, days).day,
            Part::DayOfYear => {
                let year = emit_civil_from_days(ir, days).year;
                add(sub(days, emit_days_from_civil(ir, year, 1, 1)), n(1))
            }
        }
    }
}

/// A date the loop computed, each an `i64`.
struct Civil {
    year: LLVMValueRef,
    month: LLVMValueRef,
    day: LLVMValueRef,
}

/// Emits the date `days` after 1970-01-01, by Hinnant's `civil_from_days`.
unsafe fn emit_civil_from_days(ir: &Ir, days: LLVMValueRef) -> Civil {
    unsafe {
        let n = |n: u64| ir.const_i64(n);
        let (add, sub, mul) = (|x, y| ir.add(x, y), |x, y| ir.sub(x, y), |x, y| ir.mul(x, y));
        let div = |x, y| ir.udiv(x, y);
        let z = add(days, n(719_468));
        let era = div(z, n(146_097));
        let doe = sub(z, mul(era, n(146_097)));
        let yoe = div(
            sub(add(sub(doe, div(doe, n(1460))), div(doe, n(36_524))), div(doe, n(146_096))),
            n(365),
        );
        let y = add(yoe, mul(era, n(400)));
        let doy = sub(doe, sub(add(mul(n(365), yoe), div(yoe, n(4))), div(yoe, n(100))));
        let mp = div(add(mul(n(5), doy), n(2)), n(153));
        let day = add(sub(doy, div(add(mul(n(153), mp), n(2)), n(5))), n(1));
        let is_before_10 = ir.icmp(LLVMIntPredicate::LLVMIntULT, mp, n(10));
        let month = ir.select(is_before_10, add(mp, n(3)), sub(mp, n(9)));
        let is_before_march = ir.icmp(LLVMIntPredicate::LLVMIntULE, month, n(2));
        let year = add(y, ir.extend(is_before_march, ir.i64, false));
        Civil { year, month, day }
    }
}

/// Emits `language::time`'s `days_from_civil` of `year`, a value, and the month `m` and day `d`.
unsafe fn emit_days_from_civil(ir: &Ir, year: LLVMValueRef, m: u64, d: u64) -> LLVMValueRef {
    unsafe {
        let n = |n: u64| ir.const_i64(n);
        let (add, sub, mul) = (|x, y| ir.add(x, y), |x, y| ir.sub(x, y), |x, y| ir.mul(x, y));
        let div = |x, y| ir.udiv(x, y);
        let y = sub(year, n(u64::from(m <= 2)));
        let era = div(y, n(400));
        let yoe = sub(y, mul(era, n(400)));
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
        let doe = add(sub(add(mul(yoe, n(365)), div(yoe, n(4))), div(yoe, n(100))), n(doy));
        sub(add(mul(era, n(146_097)), doe), n(719_468))
    }
}

/// `time`, of `from`, in `to`, a finer unit.
///
/// # Errors
/// `OutOfRange` past the last `TIME`.
fn finer(time: u64, from: TimeUnit, to: TimeUnit) -> Result<u64, EvaluationError> {
    time.checked_mul(from.in_units_of(to)).ok_or(EvaluationError::OutOfRange)
}

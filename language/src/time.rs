//! How a `TIME` is written as a date, in UTC: `parse` reads one, and `format` writes one. The
//! engine's calendar functions, such as `year`, use the same day and date conversions.
//!
//! Day and date conversions follow Howard Hinnant's algorithms
//! (<https://howardhinnant.github.io/date_algorithms.html>), with his names, so they can be checked
//! line by line. They're unsigned, since no `TIME` is before 1970.

use crate::types::TimeUnit;

/// The last day a `TIME(s)` can hold. Later days are taken as it, here and in compiled code.
pub const LAST_DAY: u64 = u64::MAX / 86_400;

/// The year of `LAST_DAY`.
const LAST_YEAR: u64 = civil_from_days(LAST_DAY).0;

/// The day `time`, of `unit`, is in, as days since 1970-01-01, and how many nanoseconds into it.
#[must_use]
pub fn split(time: u64, unit: TimeUnit) -> (u64, u64) {
    let per_day = TimeUnit::Days.in_units_of(unit);
    ((time / per_day).min(LAST_DAY), time % per_day * unit.nanoseconds())
}

/// Parses `YYYY-MM-DD`, `YYYY-MM-DD HH:MM` or `YYYY-MM-DD HH:MM:SS[.fraction]`, in UTC. A
/// fraction has up to 9 digits, and the `TIME` comes in the coarsest unit that holds it: seconds
/// with no fraction, milliseconds for up to 3 digits, and so on. `None` if it isn't a date from
/// 1970 up to the last `TIME`.
#[must_use]
pub fn parse(text: &str) -> Option<(u64, TimeUnit)> {
    use TimeUnit::{Microseconds, Milliseconds, Nanoseconds, Seconds};
    let (date, clock) = text.split_once(' ').unwrap_or((text, "00:00"));
    let (clock, fraction) = match clock.split_once('.') {
        Some((clock, fraction)) => (clock, Some(fraction)),
        None => (clock, None),
    };
    let [year, month, day] = numbers(date, '-')?;
    let [hour, minute, second] = match (numbers(clock, ':'), fraction) {
        (Some([hour, minute]), None) => [hour, minute, 0],
        _ => numbers(clock, ':')?,
    };
    let (fraction, digits) = match fraction {
        None => (0, 0),
        Some(fraction) if fraction.len() <= 9 => (number(fraction)?, fraction.len()),
        Some(_) => return None,
    };
    if !(1970..=LAST_YEAR).contains(&year)
        || !(1..=12).contains(&month)
        || !(1..=last_day_of_month(year, month)).contains(&day)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return None;
    }
    // 1 to 3 digits count milliseconds, 4 to 6 microseconds, and 7 to 9 nanoseconds.
    let unit = [Seconds, Milliseconds, Microseconds, Nanoseconds][digits.div_ceil(3)];
    // Padded with zeros on the right to the unit's digits: `.25` is 250 milliseconds.
    let fraction = fraction * Seconds.in_units_of(unit) / 10_u64.pow(digits.try_into().ok()?);
    days_from_civil(year, month, day)
        .checked_mul(86_400)?
        .checked_add(hour * 3_600 + minute * 60 + second)?
        .checked_mul(Seconds.in_units_of(unit))?
        .checked_add(fraction)
        .map(|time| (time, unit))
}

/// The `N` numbers of `text` between `separator`s; `None` if it isn't `N` of them.
fn numbers<const N: usize>(text: &str, separator: char) -> Option<[u64; N]> {
    let fields: [&str; N] = text.split(separator).collect::<Vec<_>>().try_into().ok()?;
    let mut numbers = [0; N];
    for (number_of, field) in numbers.iter_mut().zip(fields) {
        *number_of = number(field)?;
    }
    Some(numbers)
}

/// The digits `text` as a number; `None` if it isn't one, or doesn't fit in a `u64`.
fn number(text: &str) -> Option<u64> {
    // `parse` takes a leading `+` too.
    if !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// `time`, of `unit`, as `parse` reads it, down to the unit: `2024-01-15` for days, `2024-01-15
/// 09:30` for hours and minutes, `2024-01-15 09:30:00` for seconds, and `2024-01-15 09:30:00.250`
/// for milliseconds.
#[must_use]
pub fn format(time: u64, unit: TimeUnit) -> String {
    let (days, nanoseconds) = split(time, unit);
    let (year, month, day) = civil_from_days(days);
    let seconds = nanoseconds / TimeUnit::Seconds.nanoseconds();
    let (hour, minute, second) = (seconds / 3_600, seconds / 60 % 60, seconds % 60);
    let date = format!("{year:04}-{month:02}-{day:02}");
    match unit {
        TimeUnit::Days => date,
        TimeUnit::Hours | TimeUnit::Minutes => format!("{date} {hour:02}:{minute:02}"),
        TimeUnit::Seconds => format!("{date} {hour:02}:{minute:02}:{second:02}"),
        TimeUnit::Milliseconds | TimeUnit::Microseconds | TimeUnit::Nanoseconds => {
            let digits = TimeUnit::Seconds.in_units_of(unit).ilog10() as usize;
            let fraction = nanoseconds % TimeUnit::Seconds.nanoseconds() / unit.nanoseconds();
            format!("{date} {hour:02}:{minute:02}:{second:02}.{fraction:0digits$}")
        }
    }
}

/// The year, month and day `z` days after 1970-01-01: Hinnant's `civil_from_days`.
#[must_use]
pub const fn civil_from_days(z: u64) -> (u64, u64, u64) {
    let z = z + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (y + (m <= 2) as u64, m, d)
}

/// The days from 1970-01-01 to `y`-`m`-`d`: Hinnant's `days_from_civil`.
#[must_use]
pub const fn days_from_civil(y: u64, m: u64, d: u64) -> u64 {
    let y = y - (m <= 2) as u64;
    let era = y / 400;
    let yoe = y - era * 400; // [0, 399]
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// The last day of the month `m`, 1 to 12, of the year `y`: Hinnant's `last_day_of_month`, with
/// his `is_leap`.
fn last_day_of_month(y: u64, m: u64) -> u64 {
    match m {
        2 if y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400)) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

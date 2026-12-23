//! `DURATION`s: a count of nanoseconds, written with a unit, as `5m`.

use crate::types::TimeUnit;

/// Every unit, the longest first.
const UNITS: [TimeUnit; 7] = [
    TimeUnit::Days,
    TimeUnit::Hours,
    TimeUnit::Minutes,
    TimeUnit::Seconds,
    TimeUnit::Milliseconds,
    TimeUnit::Microseconds,
    TimeUnit::Nanoseconds,
];

/// The unit written as `name`, in any case.
pub(crate) fn unit(name: &str) -> Option<TimeUnit> {
    UNITS.into_iter().find(|unit| unit.to_string().eq_ignore_ascii_case(name))
}

/// The nanoseconds of `count` `unit`s, its digits; `None` if a `DURATION` doesn't hold them.
pub(crate) fn nanoseconds(count: &str, unit: TimeUnit) -> Option<i64> {
    let nanoseconds = count.parse::<u64>().ok()?.checked_mul(unit.nanoseconds())?;
    i64::try_from(nanoseconds).ok()
}

/// `nanoseconds` in as many units as it needs: `1h30m`, `1s250ms`, `-5m`, or `0s`.
#[must_use]
pub fn format(nanoseconds: i64) -> String {
    if nanoseconds == 0 {
        return "0s".to_string();
    }
    let mut text = if nanoseconds < 0 { "-".to_string() } else { String::new() };
    let mut left = nanoseconds.unsigned_abs();
    for unit in UNITS {
        let count = left / unit.nanoseconds();
        left %= unit.nanoseconds();
        if count > 0 {
            text += &count.to_string();
            text += &unit.to_string();
        }
    }
    text
}

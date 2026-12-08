// SPDX-License-Identifier: AGPL-3.0-only
//! How long an entry may stand on an old read after errors.
//!
//! A repository that fails to read (deleted, a 404 for a pinned one, a tree that does not answer) keeps its entry of the
//! last catalog, so a night's error does not take a model away. Left alone that would keep a deleted repository for good,
//! so the first day of the failure goes into the entry (`failing_since`), a day the repository reads well clears it, and an
//! entry that has failed for [`KEPT_DAYS`] days is dropped. The state is the entry's own because the catalog file is the
//! only thing a run hands to the next; the app ignores the field.

use std::time::{SystemTime, UNIX_EPOCH};

/// An entry is dropped when its failures began this many days ago.
pub const KEPT_DAYS: i64 = 7;

/// Days since 1970-01-01 of a civil date (proleptic Gregorian).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The civil date of a day number.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

/// The day number of `YYYY-MM-DD`, or `None` when it is not a real date.
pub fn day_number(day: &str) -> Option<i64> {
    let b = day.as_bytes();
    if b.len() != 10
        || b[4] != b'-'
        || b[7] != b'-'
        || !day.bytes().enumerate().all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
    {
        return None;
    }
    let (y, m, d) = (day[0..4].parse::<i64>().ok()?, day[5..7].parse::<i64>().ok()?, day[8..10].parse::<i64>().ok()?);
    let n = days_from_civil(y, m, d);
    (civil_from_days(n) == (y, m, d)).then_some(n)
}

/// The day number written as `YYYY-MM-DD`.
pub fn day_text(days: i64) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Today in UTC, as `YYYY-MM-DD`.
pub fn today() -> String {
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    day_text((seconds / 86_400) as i64)
}

/// What to do with an entry whose repository failed to read today: `Some(since)` keeps it, with the day its failures began
/// (`since` when it is a real day not after `today`, else today); `None` drops it, its failures being [`KEPT_DAYS`] old.
pub fn keep_after_error(since: Option<&str>, today: &str) -> Option<String> {
    let now = day_number(today)?;
    let began = since.and_then(day_number).filter(|began| *began <= now).unwrap_or(now);
    (now - began < KEPT_DAYS).then(|| day_text(began))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn days_are_counted_from_the_calendar() {
        assert_eq!(day_number("1970-01-01"), Some(0));
        assert_eq!(day_number("2000-03-01"), Some(11_017));
        assert_eq!(day_number("2026-12-05").map(day_text).as_deref(), Some("2026-12-05"));
        assert_eq!(day_number("2026-12-05").unwrap() - day_number("2026-11-28").unwrap(), 7);
        assert_eq!(day_number("2024-02-29").map(|n| n + 1).map(day_text).as_deref(), Some("2024-03-01"), "a leap year");
        for bad in ["", "2026-13-01", "2026-02-30", "2026-2-3", "26-12-05", "2026/12/05", "2026-12-0x", "+026-12-05"] {
            assert_eq!(day_number(bad), None, "{bad}");
        }
        assert_eq!(today().len(), 10);
        assert!(day_number(&today()).is_some());
    }

    #[test]
    fn an_entry_is_kept_for_a_week_of_failures_and_then_dropped() {
        assert_eq!(
            keep_after_error(None, "2026-12-05").as_deref(),
            Some("2026-12-05"),
            "the first failure starts the count"
        );
        assert_eq!(
            keep_after_error(Some("2026-12-01"), "2026-12-05").as_deref(),
            Some("2026-12-01"),
            "the day it began is kept"
        );
        assert_eq!(keep_after_error(Some("2026-11-29"), "2026-12-05").as_deref(), Some("2026-11-29"), "six days");
        assert_eq!(keep_after_error(Some("2026-11-28"), "2026-12-05"), None, "seven days");
        assert_eq!(keep_after_error(Some("2026-01-01"), "2026-12-05"), None);
    }

    #[test]
    fn a_day_that_cannot_be_right_starts_the_count_again() {
        assert_eq!(keep_after_error(Some("garbage"), "2026-12-05").as_deref(), Some("2026-12-05"));
        assert_eq!(keep_after_error(Some("2027-01-01"), "2026-12-05").as_deref(), Some("2026-12-05"), "a day to come");
    }
}

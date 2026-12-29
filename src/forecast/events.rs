//! Calendar events as forecasting inputs.

use crate::error::{Result, StatError};
use crate::linalg::Matrix;

/// The column value of a step not near an event: far outside any event's
/// days, so trees split it off.
pub const NOT_NEAR: f64 = 1e6;

/// Days since 1970-01-01 of a calendar date (proleptic Gregorian), for
/// step dates and event dates.
pub fn civil_day(year: i64, month: u32, day: u32) -> i64 {
    // Howard Hinnant's days_from_civil.
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The year, month and day of the month of a [`civil_day`].
pub fn civil_date(day: i64) -> (i64, u32, u32) {
    // Howard Hinnant's civil_from_days.
    let z = day.saturating_add(719_468);
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month as u32, (doy - (153 * mp + 2) / 5 + 1) as u32)
}

/// Days that move a series, such as a holiday or a sale, whose effect
/// starts `before` days ahead of the nearest date and lasts `after` days
/// past it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    /// A name for the column.
    pub name: String,
    /// The event's dates, as [`civil_day`]s.
    pub days: Vec<i64>,
    /// Days before a date that count.
    pub before: i64,
    /// Days after a date that count.
    pub after: i64,
}

impl Event {
    /// An event on the same month and day of each year from `first` to
    /// `last`.
    pub fn annual(
        name: &str,
        month: u32,
        day: u32,
        first: i64,
        last: i64,
        before: i64,
        after: i64,
    ) -> Self {
        Self {
            name: name.to_string(),
            days: (first..=last).map(|y| civil_day(y, month, day)).collect(),
            before,
            after,
        }
    }

    /// Idul Fitri (1 Syawal) in Indonesia, 2015 to 2030, from two weeks
    /// before to a week after (mimir's dates: the government's to 2026,
    /// expected dates after, which the moon sighting can move by a day).
    pub fn lebaran() -> Self {
        let dates = [
            (2015, 7, 17),
            (2016, 7, 6),
            (2017, 6, 25),
            (2018, 6, 15),
            (2019, 6, 5),
            (2020, 5, 24),
            (2021, 5, 13),
            (2022, 5, 2),
            (2023, 4, 22),
            (2024, 4, 10),
            (2025, 3, 31),
            (2026, 3, 21),
            (2027, 3, 10),
            (2028, 2, 27),
            (2029, 2, 15),
            (2030, 2, 5),
        ];
        Self {
            name: "lebaran".to_string(),
            days: dates.iter().map(|&(y, m, d)| civil_day(y, m, d)).collect(),
            before: 14,
            after: 7,
        }
    }

    /// Harbolnas, Indonesia's national online shopping day (12 December),
    /// 2012 to 2040, from 3 days before to 1 after.
    pub fn harbolnas() -> Self {
        Self::annual("harbolnas", 12, 12, 2012, 2040, 3, 1)
    }
}

/// One column per event for the steps on `days` ([`civil_day`]s): the
/// days from the event's nearest date (negative before it) when within its
/// window, [`NOT_NEAR`] otherwise. Give the columns as the inputs of
/// past steps and of the steps to forecast.
pub fn event_columns(days: &[i64], events: &[Event]) -> Result<Matrix> {
    if events.iter().any(|e| e.before < 0 || e.after < 0) {
        return Err(StatError::InvalidParameter("event windows must be >= 0"));
    }
    let mut out = Matrix::try_zeros(days.len(), events.len())?;
    for (i, &day) in days.iter().enumerate() {
        for (j, e) in events.iter().enumerate() {
            let mut best: Option<i64> = None;
            for &d in &e.days {
                let off = day - d;
                if off < -e.before || off > e.after {
                    continue;
                }
                if best.is_none_or(|b| off.abs() < b.abs()) {
                    best = Some(off);
                }
            }
            out[(i, j)] = best.map_or(NOT_NEAR, |b| b as f64);
        }
    }
    Ok(out)
}

//! Steps of the calendar.

use super::events::{civil_date, civil_day, Event};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{check_finite, check_len, try_vec};

/// Days and steps farther from 1970 than this are taken to be this far.
const FAR: i64 = 1 << 40;

/// What the values of a series are added up over.
///
/// The steps of each are numbered one after another, with 1970-01-01 in step
/// 0, and days are [`civil_day`]s.
///
/// ```
/// use ferrostat::forecast::{civil_day, Period};
///
/// let q = Period::Quarter.step(civil_day(2026, 8, 17));
/// assert_eq!(Period::Quarter.first_day(q), civil_day(2026, 7, 1));
/// assert_eq!(Period::Quarter.days(q), 92);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Period {
    /// A day.
    Day,
    /// Seven days from a Monday on.
    Week,
    /// A month.
    Month,
    /// Three months, from January, April, July or October on.
    Quarter,
    /// Six months, from January or July on.
    HalfYear,
    /// A year.
    Year,
}

impl Period {
    /// Every period, from the shortest on.
    pub const ALL: [Self; 6] = [
        Self::Day,
        Self::Week,
        Self::Month,
        Self::Quarter,
        Self::HalfYear,
        Self::Year,
    ];

    /// Its months, or none if it is one of days.
    fn months(self) -> Option<i64> {
        match self {
            Self::Day | Self::Week => None,
            Self::Month => Some(1),
            Self::Quarter => Some(3),
            Self::HalfYear => Some(6),
            Self::Year => Some(12),
        }
    }

    /// The step that `day` is in.
    pub fn step(self, day: i64) -> i64 {
        let day = day.clamp(-FAR, FAR);
        match self.months() {
            Some(months) => {
                let (year, month, _) = civil_date(day);
                ((year - 1970) * 12 + i64::from(month) - 1).div_euclid(months)
            }
            // The first of January 1970 was a Thursday.
            None if self == Self::Week => (day + 3).div_euclid(7),
            None => day,
        }
    }

    /// The first day of a step.
    pub fn first_day(self, step: i64) -> i64 {
        let step = step.clamp(-FAR, FAR);
        match self.months() {
            Some(months) => {
                let month = step * months;
                let of_year = month.rem_euclid(12) as u32;
                civil_day(1970 + month.div_euclid(12), of_year + 1, 1)
            }
            None if self == Self::Week => step * 7 - 3,
            None => step,
        }
    }

    /// The days in a step.
    pub fn days(self, step: i64) -> i64 {
        self.first_day(step.saturating_add(1)) - self.first_day(step)
    }

    /// The steps after which a series usually repeats itself, to give to a
    /// forecaster: a week of days, or a year of the others. A year is a step of
    /// its own, and so has no season (0).
    pub fn season(self) -> usize {
        match self {
            Self::Day => 7,
            Self::Week => 52,
            Self::Month => 12,
            Self::Quarter => 4,
            Self::HalfYear => 2,
            Self::Year => 0,
        }
    }

    /// The period that `days`, in any order, are usually apart by: the nearest
    /// to the median gap between different ones. `None` for fewer than two.
    pub fn between(days: &[i64]) -> Result<Option<Self>> {
        let mut all = try_vec(days.len(), 0)?;
        all.copy_from_slice(days);
        all.sort_unstable();
        all.dedup();
        let mut gaps = try_vec(all.len().saturating_sub(1), 0.0)?;
        for (gap, w) in gaps.iter_mut().zip(all.windows(2)) {
            *gap = w[1] as f64 - w[0] as f64;
        }
        gaps.sort_unstable_by(f64::total_cmp);
        let Some(gap) = gaps.get(gaps.len() / 2) else {
            return Ok(None);
        };
        let far = |p: &Self| {
            let days = match p.months() {
                Some(m) => m as f64 * 365.2425 / 12.0,
                None if *p == Self::Week => 7.0,
                None => 1.0,
            };
            (gap / days).ln().abs()
        };
        Ok(Self::ALL
            .into_iter()
            .min_by(|a, b| far(a).total_cmp(&far(b))))
    }

    /// The sum of the `values` of each step, given the day of each value, and
    /// the number of the first step.
    ///
    /// Only steps that lie wholly in the days `from` up to, but without, `to`
    /// count: one that has just begun, or whose start was not recorded, would
    /// look like a fall in sales. Steps without a value are 0.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] unless there is a day for each value,
    /// and an error if a value isn't finite.
    pub fn totals(
        self,
        days: &[i64],
        values: &[f64],
        from: i64,
        to: i64,
    ) -> Result<(i64, Vec<f64>)> {
        check_len(days.len(), values.len())?;
        check_finite(values)?;
        let mut first = self.step(from);
        if self.first_day(first) < from {
            first += 1;
        }
        let n = usize::try_from(self.step(to) - first).unwrap_or(0);
        let mut sums = try_vec(n, 0.0)?;
        for (day, v) in days.iter().zip(values) {
            let at = usize::try_from(self.step(*day) - first);
            if let Some(sum) = at.ok().and_then(|at| sums.get_mut(at)) {
                *sum += v;
            }
        }
        Ok((first, sums))
    }
}

/// One column per event for `n` steps from `first` on: how much of it falls in
/// the step, 1 for all the days that count for one of its dates.
///
/// [`event_columns`](super::event_columns) says how far a day is from an event;
/// this is for longer steps, among which some events move about. Lebaran comes
/// eleven days earlier each year, so that its sales are now in one month and now
/// in the one before, which no season tells. Give the columns as the inputs of
/// past steps and of those to forecast.
pub fn event_shares(period: Period, first: i64, n: usize, events: &[Event]) -> Result<Matrix> {
    if events.iter().any(|e| e.before < 0 || e.after < 0) {
        return Err(StatError::InvalidParameter("event windows must be >= 0"));
    }
    let mut out = Matrix::try_zeros(n, events.len())?;
    let (mut step, mut start) = (first, period.first_day(first));
    for i in 0..n {
        step = step.saturating_add(1);
        let next = period.first_day(step);
        for (j, e) in events.iter().enumerate() {
            let within = |day: &i64| {
                let from = day.saturating_sub(e.before).max(start);
                let to = day.saturating_add(e.after).min(next - 1);
                to.saturating_sub(from).saturating_add(1).max(0) as f64
            };
            let all = e.before as f64 + e.after as f64 + 1.0;
            out[(i, j)] = e.days.iter().map(within).sum::<f64>() / all;
        }
        start = next;
    }
    Ok(out)
}

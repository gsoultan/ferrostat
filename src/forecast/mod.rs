//! Forecasting series measured at equal steps, such as daily sales of each
//! store.
//!
//! | Item | What it does |
//! |---|---|
//! | [`HoltWinters`] | damped-trend exponential smoothing with an additive season, tuned on its one-step errors |
//! | [`Croston`] | intermittent demand (many zero steps): Syntetos–Boylan corrected Croston or Teunter–Syntetos–Babai |
//! | [`GlobalForecaster`] | one gradient-boosted model over the recent values of many series at once, with known-ahead inputs |
//! | [`Event`], [`event_columns`], [`event_shares`] | days around holidays and sales (Lebaran, Harbolnas, any annual date) as inputs |
//! | [`Period`] | days, weeks, months, quarters, half years and years as steps: their numbers, first days, seasons and totals |
//! | [`Hierarchy`] | sums of series (stores in regions) and reconciliation: bottom-up, OLS, structural WLS, MinT |
//!
//! Each series is scaled by the mean absolute size of its values, so
//! errors are comparable across series. Series must be finite.
//!
//! ```
//! use ferrostat::forecast::HoltWinters;
//!
//! let series: Vec<f64> = (0..48).map(|t| 10.0 + 0.5 * t as f64 + [3.0, -1.0, -2.0, 0.0][t % 4]).collect();
//! let m = HoltWinters::new().season(4).fit(&series).unwrap();
//! let next = m.forecast(4).unwrap();
//! assert!((next[0] - (10.0 + 0.5 * 48.0 + 3.0)).abs() < 0.5);
//! ```

mod croston;
mod events;
mod global;
mod hierarchy;
mod period;
mod smoothing;

pub use croston::{Croston, CrostonMethod, FittedCroston};
pub use events::{civil_date, civil_day, event_columns, Event, NOT_NEAR};
pub use global::{FittedGlobalForecaster, GlobalForecaster};
pub use hierarchy::{Hierarchy, Reconciliation};
pub use period::{event_shares, Period};
pub use smoothing::{FittedHoltWinters, HoltWinters};

use crate::error::{Result, StatError};

/// The mean absolute value of `s`, or 1 when it is 0.
pub(crate) fn scale(s: &[f64]) -> f64 {
    if s.is_empty() {
        return 1.0;
    }
    let m = s.iter().map(|v| v.abs()).sum::<f64>() / s.len() as f64;
    if m > 0.0 && m.is_finite() {
        m
    } else {
        1.0
    }
}

/// Checks that a series is finite.
pub(crate) fn check_series(s: &[f64]) -> Result<()> {
    for &v in s {
        if v.is_nan() {
            return Err(StatError::NaNInput);
        }
        if !v.is_finite() {
            return Err(StatError::InvalidParameter("series values must be finite"));
        }
    }
    Ok(())
}

/// The default held-out steps: a tenth of `n`, between 1 and the season
/// or 14.
pub(crate) fn default_holdout(n: usize, season: usize) -> usize {
    (n / 10).min(season.max(14)).max(1)
}

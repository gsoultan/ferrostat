//! Descriptive statistics.
//!
//! Every function takes a plain `&[f64]`, rejects empty input and `NaN`
//! with an error, and never mutates its input (functions that need sorted
//! data sort a copy).
//!
//! "Sample" statistics divide by `n − 1` (Bessel's correction); the
//! `p`-prefixed variants ([`pvariance`], [`pstd_dev`]) are the population
//! versions dividing by `n`.

mod central;
mod correlation;
mod frequency;
mod online;
mod quantile;
mod shape;
mod spread;
mod summary;

pub use central::{
    geometric_mean, harmonic_mean, mean, median, median_grouped, median_high, median_low, mode,
    multimode, sum, trimmed_mean, weighted_mean,
};
pub use correlation::{
    correlation, correlation_matrix, covariance, covariance_matrix, kendall_tau, linear_regression,
    linear_regression_through_origin, pearson, rank, spearman, LinearFit,
};
pub use frequency::{
    cumulative_frequency, entropy, frequency_table, histogram, BinRule, Histogram,
};
pub use online::OnlineStats;
pub use quantile::{
    percentile_rank, quantile, quantile_cuts, quantile_with, quantiles, CutMethod, PercentileKind,
    QuantileMethod,
};
pub use shape::{kurtosis, kurtosis_with, moment, raw_moment, skewness, skewness_with, zscores};
pub use spread::{
    coefficient_of_variation, iqr, max, median_abs_deviation, min, pstd_dev, pvariance, range, sem,
    std_dev, variance,
};
pub use summary::{describe, Summary};

/// Returns a sorted copy of `data` (which must already be NaN-free).
pub(crate) fn sorted(data: &[f64]) -> Vec<f64> {
    let mut v = data.to_vec();
    v.sort_by(f64::total_cmp);
    v
}

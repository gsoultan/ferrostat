//! Descriptive statistics.
//!
//! Every function takes a plain `&[f64]`, rejects empty input and `NaN`
//! with an error, and never mutates its input.
//!
//! ## Performance
//!
//! - Reductions (means, variance, moments, correlation) never allocate.
//!   They run a few vectorizable passes with several independent
//!   accumulators, and detect `NaN` inside those passes rather than with a
//!   separate scan.
//! - Order statistics (median, quantiles, IQR, MAD, trimmed mean) use
//!   `O(n)` partial selection instead of a full sort. They work on a copy of
//!   the input; copies of up to 512 values live on the stack, so small
//!   windows never touch the heap. For zero copies, use the `*_in_place`
//!   forms on a buffer you own, or the `*_sorted` forms on data that is
//!   already sorted (`O(1)`).
//! - [`OnlineStats`] updates in constant memory, and
//!   [`OnlineStats::extend_from_slice`] adds whole batches at kernel speed.
//!
//! "Sample" statistics divide by `n − 1` (Bessel's correction); the
//! `p`-prefixed variants ([`pvariance`], [`pstd_dev`]) are the population
//! versions dividing by `n`.

// Order statistics and reductions here sit on hot paths: index only through
// `get`, iterators and pattern matching, so out-of-bounds access cannot
// panic.
#![deny(clippy::indexing_slicing)]

mod central;
mod correlation;
mod frequency;
pub(crate) mod kernels;
mod online;
mod quantile;
mod shape;
mod spread;
mod summary;

pub use central::{
    geometric_mean, harmonic_mean, mean, median, median_grouped, median_high, median_in_place,
    median_low, median_sorted, mode, multimode, sum, trimmed_mean, weighted_mean,
};
pub use correlation::{
    correlation, correlation_matrix, covariance, covariance_matrix, kendall_tau, linear_regression,
    linear_regression_through_origin, pearson, rank, rank_into, spearman, LinearFit,
};
pub use frequency::{
    cumulative_frequency, entropy, frequency_table, histogram, BinRule, Histogram, MAX_AUTO_BINS,
};
pub use online::OnlineStats;
pub use quantile::{
    percentile_rank, quantile, quantile_cuts, quantile_in_place, quantile_sorted, quantile_with,
    quantiles, quantiles_in_place, quantiles_sorted, CutMethod, PercentileKind, QuantileMethod,
};
pub use shape::{
    kurtosis, kurtosis_with, moment, raw_moment, skewness, skewness_with, zscores, zscores_into,
};
pub use spread::{
    coefficient_of_variation, iqr, max, median_abs_deviation, min, pstd_dev, pvariance, range, sem,
    std_dev, variance,
};
pub use summary::{describe, describe_in_place, Summary};

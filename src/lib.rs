//! # ferrostat
//!
//! Statistics and machine learning for Rust, written from scratch, with one
//! dependency (looma, for multi-core loops).
//!
//! ferrostat aims to cover what a standard statistics library offers (in the
//! spirit of SciPy's `stats` module and R's base `stats` package), plus core
//! machine learning, as a native Rust crate. See `SPEC.md` in the repository
//! for the full scope and milestones.
//!
//! ## What's in v0.1
//!
//! - [`linalg`]: a dense [`Matrix`](linalg::Matrix) with LU, Cholesky,
//!   Householder QR and symmetric (Jacobi) eigendecomposition.
//! - [`random`]: a seedable xoshiro256** generator with normal, gamma and
//!   beta sampling, shuffling and sampling without replacement.
//! - [`special`]: gamma, log-gamma, digamma, beta, the regularized
//!   incomplete gamma and beta functions and their inverses, erf, erfc and
//!   their inverses, factorials and binomial coefficients.
//! - [`numeric`]: root finding, adaptive quadrature, and minimization
//!   (Brent, Nelder–Mead, BFGS, Newton).
//! - [`descriptive`]: means, medians, modes, spread, all nine quantile
//!   definitions, moments, correlation, frequency tables, histograms,
//!   entropy, a one-call [`describe`](descriptive::describe) summary, and
//!   the streaming [`OnlineStats`](descriptive::OnlineStats).
//! - [`distributions`]: Normal, Student t, χ², F, Gamma, Beta,
//!   Exponential, Uniform, LogNormal, Binomial and Poisson behind shared
//!   [`Continuous`](distributions::Continuous) and
//!   [`Discrete`](distributions::Discrete) traits (pdf, cdf, sf, ppf, isf,
//!   moments, entropy, sampling and fitting).
//! - [`hypothesis`]: t-tests with confidence intervals, one-way ANOVA,
//!   χ² tests, Mann–Whitney U, Wilcoxon signed-rank, Kolmogorov–Smirnov and
//!   Shapiro–Wilk, matching `scipy.stats`.
//! - [`density`]: kernel density estimation with nine kernels and Scott /
//!   Silverman bandwidths.
//! - [`resampling`]: bootstrap confidence intervals (percentile, basic,
//!   BCa), permutation tests (two-sample, paired, correlation) and the
//!   jackknife, allocation-free with a reusable workspace and reproducible
//!   per-resample random streams.
//!
//! - [`ml`]: linear and logistic regression (L1/L2), naive Bayes, k-NN and
//!   k-means, multi-core on looma, with allocation-free prediction.
//! - [`metrics`] and [`preprocessing`]: scores for classifiers and
//!   regressors; scalers, splits and cross-validation folds.
//!
//! Together with [`descriptive`] this covers everything in Python's
//! `statistics` module (`NormalDist` is
//! [`distributions::Normal`], `kde` is [`density::Kde`]); see
//! `docs/PYTHON_PARITY.md` for the full comparison with `scipy.stats` and
//! `statsmodels`.
//!
//! ## Design rules
//!
//! - **No panics on bad input.** Fallible functions return
//!   [`Result<T, StatError>`](StatError). Operator overloads on
//!   [`Matrix`](linalg::Matrix) are the one documented exception, mirroring
//!   `std`; use the `try_*`/`matmul` methods for the fallible forms.
//! - **NaN is rejected, not propagated.** Data containing `NaN` gives
//!   [`StatError::NaNInput`]. Special functions that take a single number
//!   behave like `f64` methods and return `NaN` outside their domain.
//! - **Plain inputs.** Functions take `&[f64]`, so they work with whatever
//!   the application already has.
//! - **Reproducible randomness.** Anything random takes an explicit
//!   [`Rng`](random::Rng), so the same seed gives the same result.
//! - **Checked against exact references.** The test suite compares results
//!   with values computed at 512 bits by ferrostat's own arbitrary-precision
//!   arithmetic (the `bigfloat` feature) and rounded once to `f64`. The
//!   generator is pure Rust (`examples/gen_reference`); no Python or other
//!   tool is involved.
//!
//! ## Example
//!
//! ```
//! use ferrostat::prelude::*;
//!
//! let latency = [12.1, 15.3, 11.8, 40.2, 13.0];
//! let summary = describe(&latency).unwrap();
//! assert_eq!(summary.count, 5);
//! let p90 = quantile(&latency, 0.9).unwrap();
//! assert!(p90 > 15.3);
//!
//! let mut online = OnlineStats::new();
//! for x in latency {
//!     online.push(x).unwrap();
//! }
//! assert!((online.mean() - summary.mean).abs() < 1e-12);
//! ```

// `unsafe` is denied everywhere except the few kernel modules that opt in
// with `#![allow(unsafe_code)]`: SIMD kernels today (`tensor::gemm`,
// `tensor::gemm64`, `tensor::conv`, `tensor::qkernel`, `tensor::strips`,
// `tensor::tiles`, `engine::eval`, `ml::tree::simd`), numbers that start on a
// cache line (`tensor::aligned`), file mappings (`map`) and the drivers of GPUs
// (`engine::gpu`: its `mem`, `cu` and `metal`, and the trait they share).
// Each such module documents why it needs it, checks
// bounds at its safe boundary and carries a `// SAFETY:` note on every
// block.
#![deny(unsafe_code)]

mod alternative;
pub mod audio;
pub mod automl;
#[cfg(feature = "bigfloat")]
pub mod bigfloat;
pub mod codec;
pub mod data;
pub mod density;
pub mod descriptive;
pub mod distributions;
mod eft;
pub mod engine;
mod error;
pub mod forecast;
pub mod hypothesis;
pub mod linalg;
pub mod llm;
pub mod map;
pub mod metrics;
pub mod ml;
pub mod model;
pub mod nn;
pub mod numeric;
pub mod parquet;
pub mod preprocessing;
pub mod random;
pub mod recommend;
pub mod resampling;
pub mod rl;
pub mod rules;
pub mod special;
pub mod survival;
pub mod tensor;
pub mod text;
pub mod train;
pub mod vision;
pub mod watch;

pub use alternative::Alternative;
pub use error::{Result, StatError};

/// The most commonly used items, for `use ferrostat::prelude::*`.
pub mod prelude {
    pub use crate::descriptive::{
        correlation, covariance, describe, kurtosis, mean, median, quantile, quantile_with,
        skewness, std_dev, variance, OnlineStats, QuantileMethod, Summary,
    };
    pub use crate::distributions::{Continuous, Discrete};
    pub use crate::error::{Result, StatError};
    pub use crate::linalg::Matrix;
    pub use crate::ml::{Predict, PredictProba, Transform};
    pub use crate::random::Rng;
}

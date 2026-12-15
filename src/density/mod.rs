//! Kernel density estimation.
//!
//! [`Kde`] smooths a sample into a continuous density, like Python's
//! `statistics.kde` (with `cumulative=True` as [`Kde::cdf`]) and
//! `statistics.kde_random` (as [`Kde::sample`]), with the same nine
//! kernels. [`scott_bandwidth`] and [`silverman_bandwidth`] pick `h` the
//! way `scipy.stats.gaussian_kde` does.
//!
//! ```
//! use ferrostat::density::{Kde, Kernel};
//!
//! let sample = [-2.1, -1.3, -0.4, 1.9, 5.1, 6.2];
//! let kde = Kde::new(&sample, 1.5, Kernel::Normal).unwrap();
//! assert!((kde.pdf(2.5) - 0.06193585517784234).abs() < 1e-15);
//! ```

// Evaluated in hot loops: index only through `get`, iterators and
// pattern matching, so out-of-bounds access cannot panic.
#![deny(clippy::indexing_slicing)]

use std::f64::consts::{FRAC_2_PI, PI, SQRT_2};

use crate::distributions::check_len;
use crate::distributions::normal::std_normal_ppf;
use crate::error::{check_data, invalid, Result};
use crate::random::Rng;
use crate::special::erfc;

/// A smoothing kernel. The compact kernels are zero outside `[−1, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kernel {
    /// The Gaussian kernel (Python's `normal`/`gauss`).
    #[default]
    Normal,
    /// The logistic kernel `1 / (2 + e^t + e^−t)`.
    Logistic,
    /// The sigmoid kernel `(2/π) / (e^t + e^−t)`.
    Sigmoid,
    /// The uniform kernel on `[−1, 1]` (Python's `rectangular`/`uniform`).
    Rectangular,
    /// The triangular kernel `1 − |t|`.
    Triangular,
    /// The Epanechnikov kernel `3/4 (1 − t²)` (Python's `parabolic`).
    Parabolic,
    /// The biweight kernel `15/16 (1 − t²)²` (Python's `quartic`).
    Quartic,
    /// The triweight kernel `35/32 (1 − t²)³`.
    Triweight,
    /// The cosine kernel `π/4 cos(πt/2)`.
    Cosine,
}

impl Kernel {
    /// All nine kernels.
    pub const ALL: [Kernel; 9] = [
        Kernel::Normal,
        Kernel::Logistic,
        Kernel::Sigmoid,
        Kernel::Rectangular,
        Kernel::Triangular,
        Kernel::Parabolic,
        Kernel::Quartic,
        Kernel::Triweight,
        Kernel::Cosine,
    ];

    /// Looks a kernel up by any of the names Python's `statistics.kde`
    /// accepts (`"normal"`, `"gauss"`, `"epanechnikov"`, …).
    pub fn from_name(name: &str) -> Option<Kernel> {
        Some(match name {
            "normal" | "gauss" => Kernel::Normal,
            "logistic" => Kernel::Logistic,
            "sigmoid" => Kernel::Sigmoid,
            "rectangular" | "uniform" => Kernel::Rectangular,
            "triangular" => Kernel::Triangular,
            "parabolic" | "epanechnikov" => Kernel::Parabolic,
            "quartic" | "biweight" => Kernel::Quartic,
            "triweight" => Kernel::Triweight,
            "cosine" => Kernel::Cosine,
            _ => return None,
        })
    }

    /// `true` for kernels that vanish outside `[−1, 1]`.
    pub fn is_compact(self) -> bool {
        !matches!(self, Kernel::Normal | Kernel::Logistic | Kernel::Sigmoid)
    }

    /// The kernel density `K(t)`.
    pub fn pdf(self, t: f64) -> f64 {
        if self.is_compact() && !(-1.0..=1.0).contains(&t) {
            return 0.0;
        }
        self.raw_pdf(t)
    }

    /// The density formula without the support check. [`Kde`] calls this
    /// only for points it has already found within `h`, which (like
    /// Python) counts a point exactly `h` away even when rounding puts `t`
    /// a hair outside `[−1, 1]`.
    fn raw_pdf(self, t: f64) -> f64 {
        match self {
            Kernel::Normal => (-0.5 * t * t).exp() / (2.0 * PI).sqrt(),
            Kernel::Logistic => 0.5 / (1.0 + t.cosh()),
            Kernel::Sigmoid => (1.0 / PI) / t.cosh(),
            Kernel::Rectangular => 0.5,
            Kernel::Triangular => 1.0 - t.abs(),
            Kernel::Parabolic => 0.75 * (1.0 - t * t),
            Kernel::Quartic => 15.0 / 16.0 * (1.0 - t * t).powi(2),
            Kernel::Triweight => 35.0 / 32.0 * (1.0 - t * t).powi(3),
            Kernel::Cosine => PI / 4.0 * (PI / 2.0 * t).cos(),
        }
    }

    /// The kernel CDF `W(t) = ∫ K`.
    pub fn cdf(self, t: f64) -> f64 {
        if self.is_compact() {
            if t <= -1.0 {
                return 0.0;
            }
            if t >= 1.0 {
                return 1.0;
            }
        }
        self.raw_cdf(t)
    }

    /// The CDF formula without the support check (see [`Kernel::raw_pdf`]).
    fn raw_cdf(self, t: f64) -> f64 {
        match self {
            Kernel::Normal => 0.5 * erfc(-t / SQRT_2),
            Kernel::Logistic => 1.0 - 1.0 / (1.0 + t.exp()),
            Kernel::Sigmoid => FRAC_2_PI * t.exp().atan(),
            Kernel::Rectangular => 0.5 * t + 0.5,
            Kernel::Triangular => {
                if t < 0.0 {
                    0.5 * (1.0 + t).powi(2)
                } else {
                    1.0 - 0.5 * (1.0 - t).powi(2)
                }
            }
            Kernel::Parabolic => -0.25 * t.powi(3) + 0.75 * t + 0.5,
            Kernel::Quartic => {
                3.0 / 16.0 * t.powi(5) - 5.0 / 8.0 * t.powi(3) + 15.0 / 16.0 * t + 0.5
            }
            Kernel::Triweight => {
                35.0 / 32.0 * (-t.powi(7) / 7.0 + 0.6 * t.powi(5) - t.powi(3) + t) + 0.5
            }
            Kernel::Cosine => 0.5 * (PI / 2.0 * t).sin() + 0.5,
        }
    }

    /// The kernel quantile function `W⁻¹(p)`, for `p` in `[0, 1]`.
    pub fn ppf(self, p: f64) -> f64 {
        if !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        match self {
            Kernel::Normal => std_normal_ppf(p),
            Kernel::Logistic => (p / (1.0 - p)).ln(),
            Kernel::Sigmoid => (p * PI / 2.0).tan().ln(),
            Kernel::Rectangular => 2.0 * p - 1.0,
            Kernel::Triangular => {
                if p < 0.5 {
                    (2.0 * p).sqrt() - 1.0
                } else {
                    1.0 - (2.0 - 2.0 * p).sqrt()
                }
            }
            Kernel::Parabolic => 2.0 * (((2.0 * p - 1.0).acos() + PI) / 3.0).cos(),
            Kernel::Cosine => 2.0 * (2.0 * p - 1.0).asin() / PI,
            Kernel::Quartic | Kernel::Triweight => self.bisect_ppf(p),
        }
    }

    /// Inverts a compact kernel's CDF by bisection on `[−1, 1]`.
    fn bisect_ppf(self, p: f64) -> f64 {
        let (mut lo, mut hi) = (-1.0_f64, 1.0_f64);
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if self.cdf(mid) < p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

/// A kernel density estimate built from a sample.
#[derive(Debug, Clone, PartialEq)]
pub struct Kde {
    data: Vec<f64>,
    h: f64,
    kernel: Kernel,
}

impl Kde {
    /// Builds a density estimate from `data` with bandwidth `h > 0`.
    /// The data is copied and sorted, so compact kernels only visit the
    /// points within `h` of each query.
    pub fn new(data: &[f64], h: f64, kernel: Kernel) -> Result<Self> {
        check_data(data)?;
        if data.iter().any(|x| x.is_infinite()) {
            return Err(invalid("kde data must be finite"));
        }
        if !(h > 0.0) || !h.is_finite() {
            return Err(invalid("bandwidth must be finite and > 0"));
        }
        let mut data = data.to_vec();
        data.sort_by(f64::total_cmp);
        Ok(Self { data, h, kernel })
    }

    /// Like [`new`](Kde::new) with a Gaussian kernel and the bandwidth from
    /// [`scott_bandwidth`], which is what `scipy.stats.gaussian_kde` does
    /// by default.
    pub fn gaussian(data: &[f64]) -> Result<Self> {
        Self::new(data, scott_bandwidth(data)?, Kernel::Normal)
    }

    /// The bandwidth.
    pub fn bandwidth(&self) -> f64 {
        self.h
    }

    /// The kernel.
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// The sorted sample.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// The index range of points within `h` of `x` (all points for
    /// non-compact kernels).
    fn window(&self, x: f64) -> (usize, usize) {
        if !self.kernel.is_compact() {
            return (0, self.data.len());
        }
        let lo = self.data.partition_point(|&d| d < x - self.h);
        let hi = self.data.partition_point(|&d| d <= x + self.h);
        (lo, hi)
    }

    /// The estimated density at `x`.
    pub fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.window(x);
        let k = self.kernel;
        let s: f64 = self
            .data
            .get(lo..hi)
            .unwrap_or_default()
            .iter()
            .map(|&d| k.raw_pdf((x - d) / self.h))
            .sum();
        s / (self.data.len() as f64 * self.h)
    }

    /// The estimated cumulative distribution at `x` (Python's
    /// `kde(..., cumulative=True)`).
    pub fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.window(x);
        let k = self.kernel;
        // Points below the window contribute 1 each, points above 0.
        let s: f64 = lo as f64
            + self
                .data
                .get(lo..hi)
                .unwrap_or_default()
                .iter()
                .map(|&d| k.raw_cdf((x - d) / self.h))
                .sum::<f64>();
        s / self.data.len() as f64
    }

    /// One draw from the estimated density (Python's `kde_random`): a
    /// random data point plus `h` times a kernel draw.
    pub fn sample(&self, rng: &mut Rng) -> f64 {
        let i = rng.index(self.data.len()).unwrap_or(0);
        let point = self.data.get(i).copied().unwrap_or(f64::NAN);
        point + self.h * self.kernel.ppf(rng.next_f64())
    }

    /// Fills `out` with draws, without allocating.
    pub fn fill(&self, rng: &mut Rng, out: &mut [f64]) {
        for x in out {
            *x = self.sample(rng);
        }
    }
}

/// Scott's rule `h = σ̂ · n^(−1/5)` (σ̂ the sample standard deviation), the
/// default of `scipy.stats.gaussian_kde`. Needs two values that are not all
/// equal.
pub fn scott_bandwidth(data: &[f64]) -> Result<f64> {
    rule_of_thumb(data, |n| n.powf(-0.2))
}

/// Silverman's rule `h = σ̂ · (3n/4)^(−1/5)`, as
/// `gaussian_kde(bw_method="silverman")`.
pub fn silverman_bandwidth(data: &[f64]) -> Result<f64> {
    rule_of_thumb(data, |n| (n * 0.75).powf(-0.2))
}

fn rule_of_thumb(data: &[f64], factor: impl Fn(f64) -> f64) -> Result<f64> {
    check_len(data, 2)?;
    let sd = crate::descriptive::std_dev(data)?;
    if !(sd > 0.0) {
        return Err(invalid("bandwidth rule needs data that are not all equal"));
    }
    Ok(sd * factor(data.len() as f64))
}

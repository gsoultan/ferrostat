//! Hypothesis tests in the style of `scipy.stats`.
//!
//! | Test | Function | SciPy |
//! |---|---|---|
//! | One-sample t | [`ttest_1samp`] | `ttest_1samp` |
//! | Two-sample t (Student, Welch) | [`ttest_ind`] | `ttest_ind(equal_var=)` |
//! | Paired t | [`ttest_rel`] | `ttest_rel` |
//! | One-way ANOVA | [`f_oneway`] | `f_oneway` |
//! | χ² goodness of fit | [`chisquare`] | `chisquare` |
//! | χ² test of independence | [`chi2_contingency`] | `chi2_contingency` |
//! | Mann–Whitney U | [`mannwhitneyu`] | `mannwhitneyu` |
//! | Wilcoxon signed-rank | [`wilcoxon`], [`wilcoxon_paired`] | `wilcoxon` |
//! | Kolmogorov–Smirnov, one sample | [`ks_1samp`] | `ks_1samp` / `kstest` |
//! | Kolmogorov–Smirnov, two samples | [`ks_2samp`] | `ks_2samp` |
//! | Shapiro–Wilk | [`shapiro`] | `shapiro` |
//! | Two-way ANOVA (Type I / II / III) | [`anova_twoway`] | statsmodels `anova_lm` |
//! | Tukey HSD, Games–Howell | [`tukey_hsd`] | `tukey_hsd` |
//! | Kruskal–Wallis H | [`kruskal`] | `kruskal` |
//! | Friedman | [`friedmanchisquare`] | `friedmanchisquare` |
//! | Fisher's exact (2×2, r×c) | [`fisher_exact`], [`fisher_exact_rxc`] | `fisher_exact` |
//! | McNemar | [`mcnemar`] | statsmodels `mcnemar` |
//! | Odds ratio (conditional, sample) with intervals | [`odds_ratio`] | `contingency.odds_ratio` |
//! | Exact binomial, proportion intervals | [`binomtest`] | `binomtest` |
//! | Anderson–Darling | [`anderson`] | `anderson(method="interpolate")` |
//! | D'Agostino skewness / kurtosis / omnibus | [`skewtest`], [`kurtosistest`], [`normaltest`] | same |
//! | Jarque–Bera | [`jarque_bera`] | `jarque_bera` |
//! | Bartlett, Levene (Brown–Forsythe), Fligner–Killeen | [`bartlett`], [`levene`], [`fligner`] | same |
//! | Bonferroni, Holm, Benjamini–Hochberg / –Yekutieli | [`adjust_pvalues`] | `false_discovery_control`, `multipletests` |
//!
//! Every test returns its statistic and p-value; the t-tests also give the
//! estimate, its standard error and a confidence interval. Tests with a
//! direction take an [`Alternative`], and the rank and KS tests take a
//! [`Method`] that picks an exact or asymptotic p-value with SciPy's
//! `"auto"` rules by default. The results match SciPy to about 1e-12 (see
//! `tests/hypothesis.rs`); the tests added later are checked against
//! 512-bit references instead (`tests/hypothesis_extra.rs`).
//!
//! ## Performance
//!
//! - The t-tests, ANOVA and [`chisquare`] are a few vectorizable passes
//!   over the data and never allocate.
//! - Tests that sort or rank ([`mannwhitneyu`], [`wilcoxon`], the KS tests,
//!   [`shapiro`]) and [`chi2_contingency`] need scratch memory. The plain
//!   functions use a stack buffer when the scratch fits in 512 values and
//!   the heap beyond that. Each has a `*_with` form that takes a
//!   [`Workspace`]: keep one around and repeated tests never allocate
//!   once it has grown to the largest size needed.
//! - Exact null distributions are computed only up to the observed
//!   statistic (the smaller tail), so an exact Mann–Whitney or Wilcoxon
//!   p-value costs `O(m · k)` for tail size `k`, not the full distribution.
//!
//! ```
//! use ferrostat::hypothesis::{ttest_ind, Alternative, Variances};
//!
//! let a = [5.1, 4.9, 5.6, 5.8, 6.0, 5.3];
//! let b = [6.2, 6.8, 6.1, 7.0, 6.5, 6.9];
//! let t = ttest_ind(&a, &b, Variances::Unequal, Alternative::TwoSided).unwrap();
//! assert!(t.p_value < 0.001);
//! let (lo, hi) = t.confidence_interval(0.95).unwrap();
//! assert!(lo < t.estimate && t.estimate < hi && hi < 0.0);
//! ```

// Hot paths: index only through `get`, iterators and pattern matching, so
// out-of-bounds access cannot panic.
#![deny(clippy::indexing_slicing)]
// Casts between integer types here act on sample sizes and ranks, which
// are bounded by slice lengths (at most `isize::MAX`).
#![allow(clippy::cast_possible_wrap)]

mod anderson;
mod anova;
mod binom;
mod chi2;
mod fisher;
mod fisher_rxc;
mod kolmogorov;
mod kruskal;
mod ks;
mod mcnemar;
mod multitest;
mod normality;
mod rank;
mod shapiro;
mod ttest;
mod tukey;
mod twoway;
mod variance;

pub use crate::alternative::Alternative;
pub use anderson::{anderson, anderson_with, Anderson, AndersonDist};
pub use anova::{f_oneway, Anova};
pub use binom::{binomtest, BinomTest, ProportionCi};
pub use chi2::{chi2_contingency, chi2_contingency_with, chisquare, expected_freq, ChiSquareTest};
pub use fisher::{fisher_exact, odds_ratio, FisherExact, OddsRatio, OddsRatioKind, Table2x2};
pub use fisher_rxc::{fisher_exact_rxc, fisher_exact_rxc_with};
pub use kolmogorov::{kolmogorov_sf, kolmogorov_smirnov_sf, smirnov_sf};
pub use kruskal::{friedmanchisquare, friedmanchisquare_with, kruskal, kruskal_with};
pub use ks::{ks_1samp, ks_1samp_with, ks_2samp, ks_2samp_with, KsTest};
pub use mcnemar::{mcnemar, McNemarMethod, McNemarTest};
pub use multitest::{adjust_pvalues, adjust_pvalues_with, PAdjust};
pub use normality::{jarque_bera, kurtosistest, normaltest, skewtest, ZTest};
pub use rank::{
    mannwhitneyu, mannwhitneyu_with, wilcoxon, wilcoxon_paired, wilcoxon_paired_with,
    wilcoxon_with, RankTest,
};
pub use shapiro::{shapiro, shapiro_with, Shapiro};
pub use ttest::{ttest_1samp, ttest_ind, ttest_rel, TTest, Variances};
pub use tukey::{tukey_hsd, tukey_hsd_with, TukeyPair};
pub use twoway::{anova_twoway, anova_twoway_with, AnovaRow, SumSquares, TwoWayAnova};
pub use variance::{bartlett, fligner, fligner_with, levene, levene_with, Center, FTest};

use crate::special::erfc;

/// How a test computes its p-value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Method {
    /// SciPy's `"auto"`: exact when the sample is small enough for the
    /// exact distribution to be cheap and valid, asymptotic otherwise. Each
    /// test documents its rule.
    #[default]
    Auto,
    /// The exact null distribution.
    Exact,
    /// A large-sample approximation (normal, or Kolmogorov's limit).
    Asymptotic,
}

/// Largest number of inner-loop steps an exact p-value may take. When
/// [`Method::Exact`] is requested on samples so large that the exact
/// distribution would cost more (tens of milliseconds), the test falls back to
/// the asymptotic p-value and reports [`Method::Asymptotic`], so hostile
/// sizes cannot stall a caller. [`Method::Auto`] never gets near it.
pub(crate) const EXACT_WORK_MAX: u64 = 1 << 26;

/// Reusable scratch memory for the tests that sort or rank.
///
/// The buffer grows to the largest size a test asks for and is kept, so a
/// loop that runs many tests through one workspace allocates only on its
/// first, largest calls. [`Workspace::with_capacity`] preallocates.
///
/// ```
/// use ferrostat::hypothesis::{mannwhitneyu_with, Alternative, Method, Workspace};
///
/// let mut ws = Workspace::with_capacity(64);
/// let x = [1.1, 2.3, 0.4, 3.3, 2.0];
/// let y = [4.1, 5.0, 3.9, 6.2, 4.4];
/// let r = mannwhitneyu_with(&x, &y, Alternative::TwoSided, Method::Auto, &mut ws).unwrap();
/// assert_eq!(r.statistic, 0.0);
/// ```
#[derive(Debug, Clone, Default)]
pub struct Workspace {
    buf: Vec<f64>,
}

impl Workspace {
    /// An empty workspace; it allocates when a test first needs memory.
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// A workspace with room for `n` values already allocated.
    pub fn with_capacity(n: usize) -> Self {
        Self { buf: vec![0.0; n] }
    }

    /// The number of `f64` values the workspace holds without growing.
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }
}

/// A source of scratch slices: a [`Workspace`] or a stack buffer with heap
/// fallback.
pub(crate) trait Scratch {
    /// A slice of exactly `len` values (contents unspecified).
    fn slice(&mut self, len: usize) -> &mut [f64];
}

impl Scratch for Workspace {
    fn slice(&mut self, len: usize) -> &mut [f64] {
        if self.buf.len() < len {
            self.buf.resize(len, 0.0);
        }
        self.buf.get_mut(..len).unwrap_or_default()
    }
}

/// Values held on the stack by [`StackScratch`].
const STACK_LEN: usize = 512;

/// 4 KiB on the stack, falling back to a heap workspace for larger needs.
pub(crate) struct StackScratch {
    stack: [f64; STACK_LEN],
    heap: Workspace,
}

impl StackScratch {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            stack: [0.0; STACK_LEN],
            heap: Workspace::new(),
        }
    }
}

impl Scratch for StackScratch {
    #[inline]
    fn slice(&mut self, len: usize) -> &mut [f64] {
        if len <= STACK_LEN {
            self.stack.get_mut(..len).unwrap_or_default()
        } else {
            self.heap.slice(len)
        }
    }
}

/// `P(Z > z)` for a standard normal `Z`, accurate in the far tail.
#[inline]
pub(crate) fn norm_sf(z: f64) -> f64 {
    0.5 * erfc(z * std::f64::consts::FRAC_1_SQRT_2)
}

/// A p-value from a symmetric continuous null distribution, as SciPy's
/// `_get_pvalue`: the lower tail, the upper tail, or twice the upper tail
/// of `|stat|`.
#[inline]
pub(crate) fn symmetric_p(stat: f64, alt: Alternative, sf: impl Fn(f64) -> f64) -> f64 {
    let p = match alt {
        Alternative::Less => sf(-stat),
        Alternative::Greater => sf(stat),
        Alternative::TwoSided => 2.0 * sf(stat.abs()),
    };
    clamp_p(p)
}

/// Clamps to `[0, 1]`, keeping `NaN`.
#[inline]
pub(crate) fn clamp_p(p: f64) -> f64 {
    if p.is_nan() {
        p
    } else {
        p.clamp(0.0, 1.0)
    }
}

/// Requires a confidence level strictly inside `(0, 1)`.
#[inline]
pub(crate) fn check_confidence(level: f64) -> crate::Result<f64> {
    if level > 0.0 && level < 1.0 {
        Ok(level)
    } else {
        Err(crate::error::invalid("confidence level must be in (0, 1)"))
    }
}

/// Sorts NaN-free values ascending.
#[inline]
pub(crate) fn sort(buf: &mut [f64]) {
    buf.sort_unstable_by(f64::total_cmp);
}

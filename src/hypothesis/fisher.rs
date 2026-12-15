//! Fisher's exact test and the odds ratio of a 2×2 table.
//!
//! Both rest on the (noncentral) hypergeometric distribution of the top-left
//! cell given the margins. Its probabilities are built from the term ratios
//! `p(x + 1)/p(x)`, walking out from the mode and normalising by the sum,
//! so they keep full relative precision in both tails without the
//! cancellation of differences of `ln Γ`. Weights carry a separate binary
//! exponent, so tails far below `f64::MIN_POSITIVE` relative to the mode
//! neither underflow nor lose digits before the final scaling.

use super::{check_confidence, clamp_p, Alternative};
use crate::error::{invalid, Result, StatError};
use crate::numeric::brent;
use crate::special::ln_binomial;

/// A 2×2 contingency table `[[a, b], [c, d]]` of counts.
pub type Table2x2 = [[u64; 2]; 2];

/// The result of [`fisher_exact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FisherExact {
    /// The sample odds ratio `a·d / (b·c)`: `∞` when `b·c = 0`, `NaN` when a
    /// row or column of the table is empty (as SciPy).
    pub statistic: f64,
    /// The exact p-value for the chosen alternative.
    pub p_value: f64,
}

/// Which estimate of the odds ratio [`odds_ratio`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OddsRatioKind {
    /// The conditional maximum-likelihood estimate (SciPy's default): the
    /// odds ratio `ω` of Fisher's noncentral hypergeometric distribution
    /// whose mean is the observed `a`. Its interval is Fisher's exact
    /// conditional interval.
    #[default]
    Conditional,
    /// The sample (unconditional) estimate `a·d / (b·c)`, with the Woolf
    /// (log-normal) interval.
    Sample,
}

/// An odds ratio estimate from [`odds_ratio`]; it remembers the table so
/// it can give confidence intervals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OddsRatio {
    /// The estimate; `NaN` when a row or column of the table is empty.
    pub statistic: f64,
    /// Which estimate this is.
    pub kind: OddsRatioKind,
    table: Table2x2,
}

/// Largest table total. Counts up to `2⁵³` are exact in `f64`.
const TOTAL_MAX: u64 = 1 << 53;

/// SciPy's relative tolerance for "as probable as the observed table".
const TIE_RTOL: f64 = 1e-14;

/// Longest exact walk between two support points; beyond it a weight
/// comes from `ln Γ` differences instead (only for tables with millions
/// of counts, where the mode and the observed cell are that far apart).
const WALK_MAX: u64 = 1 << 24;

/// Most terms summed for one tail. Tails are summed until the next term is
/// below `2⁻⁶⁰` of the sum, which takes about `9σ` terms, so this only
/// binds for totals above about `10¹⁵`.
const SUM_MAX: u64 = 1 << 28;

/// Validates a table: totals fit, and returns whether a row or column is
/// empty.
fn check_table(t: &Table2x2) -> Result<bool> {
    let [[a, b], [c, d]] = *t;
    let total = a
        .checked_add(b)
        .and_then(|s| s.checked_add(c))
        .and_then(|s| s.checked_add(d))
        .filter(|&s| s <= TOTAL_MAX)
        .ok_or(invalid("table total must be at most 2^53"))?;
    let _ = total;
    Ok(a + b == 0 || c + d == 0 || a + c == 0 || b + d == 0)
}

/// The sample odds ratio, as SciPy's `_sample_odds_ratio`.
fn sample_odds_ratio(t: &Table2x2) -> f64 {
    let [[a, b], [c, d]] = *t;
    if c > 0 && b > 0 {
        (a as f64 * d as f64) / (c as f64 * b as f64)
    } else if a == 0 || d == 0 {
        f64::NAN
    } else {
        f64::INFINITY
    }
}

// ---------------------------------------------------------------------------
// Scaled weights
// ---------------------------------------------------------------------------

/// `m · 2^e`, so long products of ratios neither underflow nor overflow.
#[derive(Debug, Clone, Copy)]
struct Scaled {
    m: f64,
    e: i64,
}

impl Scaled {
    const ONE: Self = Self { m: 1.0, e: 0 };

    #[inline]
    fn mul(mut self, r: f64) -> Self {
        self.m *= r;
        if !(self.m > 2f64.powi(-500) && self.m < 2f64.powi(500)) && self.m > 0.0 {
            let (m, e) = frexp(self.m);
            self.m = m;
            self.e += i64::from(e);
        }
        self
    }

    /// From a natural logarithm.
    fn from_ln(l: f64) -> Self {
        if !l.is_finite() {
            return Self {
                m: if l > 0.0 { f64::INFINITY } else { 0.0 },
                e: 0,
            };
        }
        let e = (l / std::f64::consts::LN_2).floor();
        Self {
            m: (l - e * std::f64::consts::LN_2).exp(),
            e: e as i64,
        }
    }

    /// `self · s` as an `f64`, scaling only once so subnormal results keep
    /// what precision they can.
    fn to_f64_times(self, s: f64) -> f64 {
        ldexp(self.m * s, self.e)
    }

    /// `self / other` as an `f64`.
    fn ratio(self, other: Self) -> f64 {
        ldexp(self.m / other.m, self.e - other.e)
    }
}

/// Splits `x > 0` (finite) into `m · 2^e` with `m` in `[0.5, 1)`.
pub(super) fn frexp(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        // Subnormal: normalise first.
        let (m, e) = frexp(x * 2f64.powi(64));
        return (m, e - 64);
    }
    let m = f64::from_bits((bits & !(0x7ff << 52)) | (1022 << 52));
    (m, exp - 1022)
}

/// `x · 2^e`, correct across the subnormal range.
pub(super) fn ldexp(mut x: f64, e: i64) -> f64 {
    let mut e = e.clamp(-3000, 3000) as i32;
    while e > 1000 {
        x *= 2f64.powi(1000);
        e -= 1000;
    }
    while e < -1000 {
        x *= 2f64.powi(-1000);
        e += 1000;
    }
    // Split so an intermediate never rounds twice in the subnormal range.
    if e < -1000 + 53 {
        x * 2f64.powi(e + 600) * 2f64.powi(-600)
    } else {
        x * 2f64.powi(e)
    }
}

// ---------------------------------------------------------------------------
// The (noncentral) hypergeometric distribution of the top-left cell
// ---------------------------------------------------------------------------

/// Fisher's noncentral hypergeometric distribution of `a` given the row
/// total `r1`, column total `c1` and grand total; `ω = 1` is the ordinary
/// hypergeometric.
#[derive(Debug, Clone, Copy)]
struct Hyper {
    lo: u64,
    hi: u64,
    r1: u64,
    c1: u64,
    total: u64,
    omega: f64,
    mode: u64,
}

impl Hyper {
    fn new(t: &Table2x2, omega: f64) -> Self {
        let [[a, b], [c, d]] = *t;
        let (r1, c1, total) = (a + b, a + c, a + b + c + d);
        let lo = (r1 + c1).saturating_sub(total);
        let hi = r1.min(c1);
        let mut h = Self {
            lo,
            hi,
            r1,
            c1,
            total,
            omega,
            mode: lo,
        };
        h.mode = if omega == 1.0 {
            // floor((r1 + 1)(c1 + 1)/(total + 2)), as SciPy.
            let m = (u128::from(r1) + 1) * (u128::from(c1) + 1) / (u128::from(total) + 2);
            (m as u64).clamp(lo, hi)
        } else {
            // The first x whose successor is less probable.
            crate::distributions::first_true(lo, hi, |x| h.ratio(x) < 1.0)
        };
        h
    }

    /// `p(x + 1) / p(x)` for `lo <= x < hi`.
    #[inline]
    fn ratio(&self, x: u64) -> f64 {
        let xf = x as f64;
        let num = (self.r1 - x) as f64 * (self.c1 - x) as f64;
        // total − r1 − c1 + x + 1 >= 1 on the support.
        let d = (self.total + x + 1 - self.r1 - self.c1) as f64;
        self.omega * num / ((xf + 1.0) * d)
    }

    /// `ln` of the unnormalised weight `C(r1, x) C(total − r1, c1 − x) ωˣ`.
    fn ln_weight(&self, x: u64) -> f64 {
        ln_binomial(self.r1, x)
            + ln_binomial(self.total - self.r1, self.c1 - x)
            + x as f64 * self.omega.ln()
    }

    /// The weight of `to` relative to the weight of `from`.
    fn walk(&self, from: u64, to: u64) -> Scaled {
        if from.abs_diff(to) > WALK_MAX {
            return Scaled::from_ln(self.ln_weight(to) - self.ln_weight(from));
        }
        let mut w = Scaled::ONE;
        if to > from {
            for x in from..to {
                w = w.mul(self.ratio(x));
            }
        } else {
            for x in to..from {
                w = w.mul(1.0 / self.ratio(x));
            }
        }
        w
    }

    /// `Σ w(x)/w(x0)` over `x <= x0` (`up = false`) or `x >= x0`
    /// (`up = true`), for an `x0` on the far side of the mode, so the terms
    /// decrease. Also returns `Σ x · w(x)/w(x0)` for the mean.
    fn sum_out(&self, x0: u64, up: bool) -> (f64, f64) {
        let (mut sum, mut first) = (0.0, 0.0);
        let mut term = 1.0;
        let mut x = x0;
        let mut steps = 0u64;
        loop {
            sum += term;
            first += term * x as f64;
            steps += 1;
            if term <= sum * 2f64.powi(-60) || steps > SUM_MAX {
                break;
            }
            if up {
                if x >= self.hi {
                    break;
                }
                term *= self.ratio(x);
                x += 1;
            } else {
                if x <= self.lo {
                    break;
                }
                x -= 1;
                term /= self.ratio(x);
            }
        }
        (sum, first)
    }

    /// The normalising constant `Σ w(x)/w(mode)` and `Σ x · w(x)/w(mode)`.
    fn total_weight(&self) -> (f64, f64) {
        let (mut z, mut zx) = self.sum_out(self.mode, false);
        if self.mode < self.hi {
            let r = self.ratio(self.mode);
            let (s, sx) = self.sum_out(self.mode + 1, true);
            z += r * s;
            zx += r * sx;
        }
        (z, zx)
    }

    /// `P(X = x)`.
    #[cfg(test)]
    fn pmf(&self, x: u64, z: f64) -> f64 {
        if x < self.lo || x > self.hi {
            return 0.0;
        }
        self.walk(self.mode, x).to_f64_times(1.0 / z)
    }

    /// `P(X <= x)` (`upper = false`) or `P(X >= x)` (`upper = true`),
    /// accurate in the far tail.
    fn tail(&self, x: u64, upper: bool, z: f64) -> f64 {
        if upper {
            if x <= self.lo {
                return 1.0;
            }
            if x > self.hi {
                return 0.0;
            }
            if x > self.mode {
                let s = self.sum_out(x, true).0;
                self.walk(self.mode, x).to_f64_times(s / z)
            } else {
                1.0 - self.tail(x - 1, false, z)
            }
        } else {
            if x >= self.hi {
                return 1.0;
            }
            if x < self.lo {
                return 0.0;
            }
            if x < self.mode {
                let s = self.sum_out(x, false).0;
                self.walk(self.mode, x).to_f64_times(s / z)
            } else {
                1.0 - self.tail(x + 1, true, z)
            }
        }
    }

    /// The mean `E[X]`.
    fn mean(&self) -> f64 {
        let (z, zx) = self.total_weight();
        zx / z
    }
}

// ---------------------------------------------------------------------------
// Fisher's exact test
// ---------------------------------------------------------------------------

/// Fisher's exact test for a 2×2 table (SciPy's `fisher_exact`).
///
/// `table` is `[[a, b], [c, d]]`. The p-value comes from the hypergeometric
/// distribution of `a` given the margins: [`Alternative::Less`] is
/// `P(X <= a)` (odds ratio below 1), [`Alternative::Greater`] is
/// `P(X >= a)`, and [`Alternative::TwoSided`] sums the probabilities of
/// every table no more probable than the observed one (with SciPy's
/// relative tolerance `1e-14` for ties). The statistic is the sample odds
/// ratio; see [`odds_ratio`] for the conditional estimate and confidence
/// intervals. A table with an empty row or column gives statistic `NaN`
/// and p-value 1, as SciPy.
///
/// The total must be at most `2⁵³`. The p-value is accurate to a few ulps
/// relative even when it is far below `1e-300`, and costs `O(σ)` steps
/// for the hypergeometric standard deviation `σ` (a few hundred for
/// tables with tens of thousands of counts); no allocation.
///
/// ```
/// use ferrostat::hypothesis::{fisher_exact, Alternative};
///
/// let r = fisher_exact([[8, 2], [1, 5]], Alternative::TwoSided).unwrap();
/// assert_eq!(r.statistic, 20.0);
/// assert!((r.p_value - 0.034965034965034975).abs() < 1e-16);
/// ```
pub fn fisher_exact(table: Table2x2, alternative: Alternative) -> Result<FisherExact> {
    if check_table(&table)? {
        return Ok(FisherExact {
            statistic: f64::NAN,
            p_value: 1.0,
        });
    }
    let statistic = sample_odds_ratio(&table);
    let h = Hyper::new(&table, 1.0);
    let (z, _) = h.total_weight();
    let x = table[0][0];
    let p = match alternative {
        Alternative::Less => h.tail(x, false, z),
        Alternative::Greater => h.tail(x, true, z),
        Alternative::TwoSided => two_sided(&h, x, z),
    };
    Ok(FisherExact {
        statistic,
        p_value: clamp_p(p),
    })
}

/// SciPy's two-sided p-value: the tail beyond `x`, plus the tail on the
/// other side of the mode from the first table no more probable than `x`.
fn two_sided(h: &Hyper, x: u64, z: f64) -> f64 {
    let m = h.mode;
    let w_x = h.walk(m, x);
    // w(mode) = 1, so `w_x` relative to the mode is the probability ratio.
    let rel = w_x.to_f64_times(1.0);
    if (1.0 - rel).abs() <= TIE_RTOL * rel.max(1.0) {
        return 1.0;
    }
    let cut = |w: Scaled| w.ratio(w_x) <= 1.0 + TIE_RTOL;
    if x < m {
        let lower = h.tail(x, false, z);
        // First y > m with p(y) <= p(x)(1 + tol).
        let y = other_side(h, m, true, &cut);
        lower + y.map_or(0.0, |y| h.tail(y, true, z))
    } else {
        let upper = h.tail(x, true, z);
        let y = other_side(h, m, false, &cut);
        upper + y.map_or(0.0, |y| h.tail(y, false, z))
    }
}

/// The first point past the mode (upward or downward) whose weight passes
/// `cut`, or `None` if no point does.
fn other_side(h: &Hyper, m: u64, up: bool, cut: &impl Fn(Scaled) -> bool) -> Option<u64> {
    let end = if up { h.hi } else { h.lo };
    if !cut(h.walk(m, end)) {
        return None;
    }
    if m.abs_diff(end) <= WALK_MAX {
        // Walk out from the mode: weights fall monotonically.
        let mut w = Scaled::ONE;
        let mut y = m;
        while y != end {
            if up {
                w = w.mul(h.ratio(y));
                y += 1;
            } else {
                y -= 1;
                w = w.mul(1.0 / h.ratio(y));
            }
            if cut(w) {
                return Some(y);
            }
        }
        return Some(end);
    }
    // Huge support: binary search on the weight.
    let (lo, hi) = if up { (m, end) } else { (end, m) };
    let pred = |y: u64| {
        let passes = cut(h.walk(m, y));
        if up {
            passes
        } else {
            !passes
        }
    };
    let first = crate::distributions::first_true(lo, hi, pred);
    Some(if up {
        first
    } else {
        first.saturating_sub(1).max(lo)
    })
}

// ---------------------------------------------------------------------------
// Odds ratio
// ---------------------------------------------------------------------------

/// The odds ratio of a 2×2 table (SciPy's `contingency.odds_ratio`).
///
/// [`OddsRatioKind::Conditional`] solves for the `ω` of Fisher's noncentral
/// hypergeometric distribution whose mean is `a` (0 or `∞` when `a` is at
/// an end of its support); [`OddsRatioKind::Sample`] is `a·d / (b·c)`. A
/// table with an empty row or column gives `NaN`. Use
/// [`OddsRatio::confidence_interval`] for an interval.
///
/// ```
/// use ferrostat::hypothesis::{odds_ratio, Alternative, OddsRatioKind};
///
/// let r = odds_ratio([[8, 2], [1, 5]], OddsRatioKind::Conditional).unwrap();
/// assert!((r.statistic - 15.465819716921).abs() < 1e-9);
/// let (lo, hi) = r.confidence_interval(0.95, Alternative::TwoSided).unwrap();
/// assert!((lo - 1.00884920794).abs() < 1e-9 && (hi - 1059.63949508).abs() < 1e-6);
/// ```
pub fn odds_ratio(table: Table2x2, kind: OddsRatioKind) -> Result<OddsRatio> {
    let statistic = if check_table(&table)? {
        f64::NAN
    } else {
        match kind {
            OddsRatioKind::Sample => sample_odds_ratio(&table),
            OddsRatioKind::Conditional => conditional_mle(&table)?,
        }
    };
    Ok(OddsRatio {
        statistic,
        kind,
        table,
    })
}

impl OddsRatio {
    /// The table the estimate came from.
    pub fn table(&self) -> Table2x2 {
        self.table
    }

    /// A confidence interval for the odds ratio at `level` in `(0, 1)`.
    ///
    /// For [`OddsRatioKind::Conditional`] these are Fisher's exact
    /// conditional limits: the lower limit is the `ω` with
    /// `P_ω(X >= a) = α` and the upper the `ω` with `P_ω(X <= a) = α`, where
    /// `α = (1 − level)/2` for a two-sided interval. [`Alternative::Less`]
    /// gives `(0, upper)` and [`Alternative::Greater`] `(lower, ∞)` with
    /// `α = 1 − level`. For [`OddsRatioKind::Sample`] it is Woolf's interval
    /// `exp(ln OR ± z·√(1/a + 1/b + 1/c + 1/d))`. A table with an empty row
    /// or column gives `(0, ∞)`.
    pub fn confidence_interval(&self, level: f64, alternative: Alternative) -> Result<(f64, f64)> {
        let level = check_confidence(level)?;
        if check_table(&self.table)? {
            return Ok((0.0, f64::INFINITY));
        }
        match self.kind {
            OddsRatioKind::Conditional => conditional_ci(&self.table, level, alternative),
            OddsRatioKind::Sample => Ok(sample_ci(&self.table, level, alternative)),
        }
    }
}

/// Doublings of `ω` tried when bracketing a root: `ω` up to `2^±1000`.
const BRACKET_STEPS: u32 = 1000;

/// `exp` of a bracketed root in `t = ln ω` of a function increasing in `t`,
/// found by doubling `ω` from 1 as SciPy's `_solve`, then Brent's method
/// to machine precision.
fn solve_log_omega(mut f: impl FnMut(f64) -> f64) -> Result<f64> {
    let step = std::f64::consts::LN_2;
    let v0 = f(0.0);
    if v0 == 0.0 {
        return Ok(1.0);
    }
    let (mut lo, mut hi) = (0.0f64, 0.0f64);
    let mut found = false;
    for _ in 0..BRACKET_STEPS {
        if v0 > 0.0 {
            hi = lo;
            lo -= step;
            if f(lo) <= 0.0 {
                found = true;
                break;
            }
        } else {
            lo = hi;
            hi += step;
            if f(hi) >= 0.0 {
                found = true;
                break;
            }
        }
    }
    if !found {
        return Err(StatError::NoConvergence {
            algorithm: "odds ratio bracketing",
            iterations: BRACKET_STEPS as usize,
        });
    }
    let t = brent(&mut f, lo, hi, 1e-15)?;
    Ok(t.exp())
}

/// The conditional maximum-likelihood odds ratio.
fn conditional_mle(t: &Table2x2) -> Result<f64> {
    let h = Hyper::new(t, 1.0);
    let x = t[0][0];
    if x == h.lo {
        return Ok(0.0);
    }
    if x == h.hi {
        return Ok(f64::INFINITY);
    }
    let target = x as f64;
    solve_log_omega(|lw| Hyper::new(t, lw.exp()).mean() - target)
}

/// Fisher's exact conditional confidence limits.
fn conditional_ci(t: &Table2x2, level: f64, alt: Alternative) -> Result<(f64, f64)> {
    let x = t[0][0];
    let alpha = match alt {
        Alternative::TwoSided => 0.5 * (1.0 - level),
        _ => 1.0 - level,
    };
    let ln_alpha = alpha.ln();
    let sample = sample_odds_ratio(t);
    // Root-find on ln(tail) − ln(α): well scaled across the tail's range.
    let lower = || -> Result<f64> {
        if sample == 0.0 {
            return Ok(0.0);
        }
        solve_log_omega(|lw| {
            let h = Hyper::new(t, lw.exp());
            let (z, _) = h.total_weight();
            h.tail(x, true, z).max(f64::MIN_POSITIVE).ln() - ln_alpha
        })
    };
    let upper = || -> Result<f64> {
        if sample == f64::INFINITY {
            return Ok(f64::INFINITY);
        }
        solve_log_omega(|lw| {
            let h = Hyper::new(t, lw.exp());
            let (z, _) = h.total_weight();
            ln_alpha - h.tail(x, false, z).max(f64::MIN_POSITIVE).ln()
        })
    };
    Ok(match alt {
        Alternative::TwoSided => (lower()?, upper()?),
        Alternative::Less => (0.0, upper()?),
        Alternative::Greater => (lower()?, f64::INFINITY),
    })
}

/// Woolf's log-normal interval for the sample odds ratio.
fn sample_ci(t: &Table2x2, level: f64, alt: Alternative) -> (f64, f64) {
    use crate::distributions::normal::std_normal_ppf;
    let or = sample_odds_ratio(t);
    let ln_or = or.ln();
    let se = t
        .iter()
        .flatten()
        .map(|&v| 1.0 / v as f64)
        .sum::<f64>()
        .sqrt();
    match alt {
        Alternative::Less => (0.0, (ln_or + std_normal_ppf(level) * se).exp()),
        Alternative::Greater => ((ln_or - std_normal_ppf(level) * se).exp(), f64::INFINITY),
        Alternative::TwoSided => {
            let z = std_normal_ppf(0.5 * level + 0.5);
            ((ln_or - z * se).exp(), (ln_or + z * se).exp())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_helpers() {
        assert_eq!(frexp(8.0), (0.5, 4));
        assert_eq!(ldexp(0.5, 4), 8.0);
        assert_eq!(ldexp(1.0, -1074), f64::from_bits(1));
        let s = Scaled::from_ln(-1000.0);
        assert!((s.to_f64_times(1.0) - 0.0).abs() < 1e-300);
        let w = Scaled::ONE.mul(1e-200).mul(1e-200).mul(1e300).mul(1e100);
        assert!((w.to_f64_times(1.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn hypergeometric_sums_to_one() {
        let h = Hyper::new(&[[8, 2], [1, 5]], 1.0);
        let (z, _) = h.total_weight();
        let total: f64 = (h.lo..=h.hi).map(|x| h.pmf(x, z)).sum();
        assert!((total - 1.0).abs() < 1e-15);
        assert!((h.tail(h.lo, true, z) - 1.0).abs() < 1e-15);
    }
}

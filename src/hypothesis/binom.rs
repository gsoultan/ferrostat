//! The exact binomial test and confidence intervals for a proportion.

use super::{check_confidence, clamp_p, Alternative};
use crate::distributions::normal::std_normal_ppf;
use crate::distributions::{Binomial, Discrete};
use crate::error::{invalid, Result};
use crate::special::beta_inc_inv;

/// The result of [`binomtest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinomTest {
    /// The estimated proportion `k / n`.
    pub statistic: f64,
    /// The exact p-value for the chosen alternative.
    pub p_value: f64,
    /// Successes.
    pub k: u64,
    /// Trials.
    pub n: u64,
    /// The alternative the test was run for (it also shapes
    /// [`BinomTest::proportion_ci`]).
    pub alternative: Alternative,
}

/// How [`BinomTest::proportion_ci`] builds the interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ProportionCi {
    /// Clopper–Pearson, from the binomial tails (SciPy's default): never
    /// covers less than the nominal level.
    #[default]
    Exact,
    /// Wilson's score interval.
    Wilson,
    /// Wilson's score interval with continuity correction.
    WilsonCc,
}

/// SciPy's relative tolerance for "as probable as the observed count".
const RERR: f64 = 1.0 + 1e-7;

/// Exact binomial test of `H₀: the success probability is p` (SciPy's
/// `binomtest`) for `k` successes in `n >= 1` trials.
///
/// [`Alternative::Less`] is `P(X <= k)`, [`Alternative::Greater`] is
/// `P(X >= k)`, and the two-sided p-value adds the probabilities of every
/// count no more likely than `k` (relative tolerance `1e-7`, as SciPy). The
/// tails come from the regularized incomplete beta function, so tiny
/// p-values keep their relative precision. No allocation.
///
/// ```
/// use ferrostat::hypothesis::{binomtest, Alternative, ProportionCi};
///
/// let r = binomtest(3, 15, 0.1, Alternative::Greater).unwrap();
/// assert!((r.p_value - 0.18406106910639106).abs() < 1e-15);
/// let (lo, hi) = r.proportion_ci(0.95, ProportionCi::Exact).unwrap();
/// assert!((lo - 0.05684686759024693).abs() < 1e-14 && hi == 1.0);
/// ```
pub fn binomtest(k: u64, n: u64, p: f64, alternative: Alternative) -> Result<BinomTest> {
    if n == 0 {
        return Err(invalid("binomtest needs n >= 1"));
    }
    if k > n {
        return Err(invalid("binomtest needs k <= n"));
    }
    let b = Binomial::new(n, p)?;
    // P(X >= k).
    let upper = |k: u64| if k == 0 { 1.0 } else { b.sf(k - 1) };
    let p_value = match alternative {
        Alternative::Less => b.cdf(k),
        Alternative::Greater => upper(k),
        Alternative::TwoSided => {
            let d = b.pmf(k);
            let pn = p * n as f64;
            if (k as f64) < pn {
                // Last i in [ceil(pn), n] with pmf(i) >= d·rerr: the far tail
                // starts after it.
                let ix = search(|x| -b.pmf(x), -d * RERR, pn.ceil() as i64, n as i64);
                let ix = ix.max(0) as u64;
                let y = n.saturating_sub(ix) + u64::from(d * RERR == b.pmf(ix));
                b.cdf(k) + if y > n { 1.0 } else { upper(n - y + 1) }
            } else {
                // Last i in [0, floor(pn)] with pmf(i) <= d·rerr.
                let ix = search(|x| b.pmf(x), d * RERR, 0, pn.floor() as i64);
                let lower = if ix < 0 { 0.0 } else { b.cdf(ix as u64) };
                lower + upper(k)
            }
        }
    };
    Ok(BinomTest {
        statistic: k as f64 / n as f64,
        p_value: clamp_p(p_value.min(1.0)),
        k,
        n,
        alternative,
    })
}

/// SciPy's `_binary_search_for_binom_tst`: for `a` ascending on `[lo, hi]`,
/// the index `i` with `a(i) <= d < a(i + 1)` (may be `lo − 1`).
fn search(a: impl Fn(u64) -> f64, d: f64, mut lo: i64, mut hi: i64) -> i64 {
    let at = |x: i64| a(x.max(0) as u64);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let v = at(mid);
        if v < d {
            lo = mid + 1;
        } else if v > d {
            hi = mid - 1;
        } else {
            lo = mid;
            hi = mid;
        }
    }
    if at(lo) <= d {
        lo
    } else {
        lo - 1
    }
}

impl BinomTest {
    /// A confidence interval for the success probability at `level` in
    /// `(0, 1)`, one-sided when the test was (SciPy's
    /// `BinomTestResult.proportion_ci`).
    pub fn proportion_ci(&self, level: f64, method: ProportionCi) -> Result<(f64, f64)> {
        let level = check_confidence(level)?;
        let (k, n) = (self.k, self.n);
        let alt = self.alternative;
        let alpha = match alt {
            Alternative::TwoSided => 0.5 * (1.0 - level),
            _ => 1.0 - level,
        };
        let (kf, nf) = (k as f64, n as f64);
        match method {
            ProportionCi::Exact => {
                let lo = if k == 0 || alt == Alternative::Less {
                    0.0
                } else {
                    beta_inc_inv(kf, nf - kf + 1.0, alpha)?
                };
                let hi = if k == n || alt == Alternative::Greater {
                    1.0
                } else {
                    1.0 - beta_inc_inv(nf - kf, kf + 1.0, alpha)?
                };
                Ok((lo, hi))
            }
            ProportionCi::Wilson | ProportionCi::WilsonCc => {
                let z = std_normal_ppf(match alt {
                    Alternative::TwoSided => 0.5 + 0.5 * level,
                    _ => level,
                });
                let p = kf / nf;
                let q = 1.0 - p;
                let z2 = z * z;
                let denom = 2.0 * (nf + z2);
                let center = (2.0 * nf * p + z2) / denom;
                let (dlo, dhi) = if method == ProportionCi::WilsonCc {
                    (
                        (1.0 + z * (z2 - 2.0 - 1.0 / nf + 4.0 * p * (nf * q + 1.0)).sqrt()) / denom,
                        (1.0 + z * (z2 + 2.0 - 1.0 / nf + 4.0 * p * (nf * q - 1.0)).sqrt()) / denom,
                    )
                } else {
                    let d = z / denom * (4.0 * nf * p * q + z2).sqrt();
                    (d, d)
                };
                let lo = if k == 0 || alt == Alternative::Less {
                    0.0
                } else {
                    center - dlo
                };
                let hi = if k == n || alt == Alternative::Greater {
                    1.0
                } else {
                    center + dhi
                };
                Ok((lo, hi))
            }
        }
    }
}

//! Quantiles and percentile ranks.

use super::kernels;
use crate::error::{check_data, invalid, Result, StatError};

/// The nine sample quantile definitions of Hyndman and Fan (1996), numbered
/// as R's `quantile(type = …)`. NumPy's `method=` names are given for each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantileMethod {
    /// Type 1, inverse of the empirical CDF (NumPy `inverted_cdf`).
    InvertedCdf,
    /// Type 2, like type 1 but averaging at discontinuities
    /// (NumPy `averaged_inverted_cdf`).
    AveragedInvertedCdf,
    /// Type 3, nearest even order statistic (NumPy `closest_observation`).
    ClosestObservation,
    /// Type 4, linear interpolation of the empirical CDF
    /// (NumPy `interpolated_inverted_cdf`).
    InterpolatedInvertedCdf,
    /// Type 5, piecewise linear with knots at the midpoints (NumPy `hazen`).
    Hazen,
    /// Type 6, `p(k) = k / (n + 1)` (NumPy `weibull`; Minitab, SPSS).
    Weibull,
    /// Type 7, `p(k) = (k − 1) / (n − 1)`. The default in R and NumPy
    /// (NumPy `linear`).
    #[default]
    Linear,
    /// Type 8, approximately median-unbiased; recommended by Hyndman and Fan
    /// (NumPy `median_unbiased`).
    MedianUnbiased,
    /// Type 9, approximately unbiased for normal data
    /// (NumPy `normal_unbiased`).
    NormalUnbiased,
}

impl QuantileMethod {
    /// All nine methods, in R's type order 1 to 9.
    pub const ALL: [QuantileMethod; 9] = [
        Self::InvertedCdf,
        Self::AveragedInvertedCdf,
        Self::ClosestObservation,
        Self::InterpolatedInvertedCdf,
        Self::Hazen,
        Self::Weibull,
        Self::Linear,
        Self::MedianUnbiased,
        Self::NormalUnbiased,
    ];

    /// The method for R's `type` number (1 to 9).
    pub fn from_r_type(t: u8) -> Option<Self> {
        Self::ALL.get(usize::from(t).checked_sub(1)?).copied()
    }
}

/// How a quantile is formed from the order statistics at `lo` and `hi`
/// (0-based ranks, `hi` is `lo` or `lo + 1`).
#[derive(Debug, Clone, Copy)]
enum Interp {
    /// Exactly the value at `lo`.
    Lo,
    /// Exactly the value at `hi`.
    Hi,
    /// `(1 − g)·x[lo] + g·x[hi]` (the discrete methods' averaging form).
    Mix(f64),
    /// `x[lo] + g·(x[hi] − x[lo])` (the continuous methods' form).
    Lerp(f64),
}

/// Which order statistics a quantile needs, and how to combine them.
#[derive(Debug, Clone, Copy)]
struct Plan {
    lo: usize,
    hi: usize,
    interp: Interp,
}

impl Plan {
    /// Plans the `p`-quantile of `n >= 1` values.
    fn new(n: usize, p: f64, method: QuantileMethod) -> Self {
        use QuantileMethod::*;
        let nf = n as f64;
        let last = n.saturating_sub(1);
        // 0-based rank of the 1-based order statistic x(k), clamped to the data.
        let rank = |k: f64| -> usize {
            if k < 1.0 {
                0
            } else if k >= nf {
                last
            } else {
                // 1 <= k < n here, so the cast is exact and in range.
                (k as usize).saturating_sub(1)
            }
        };
        match method {
            InvertedCdf | AveragedInvertedCdf | ClosestObservation => {
                let m = if method == ClosestObservation {
                    -0.5
                } else {
                    0.0
                };
                let np = nf * p + m;
                let j = np.floor();
                let g = np - j;
                let gamma = match method {
                    InvertedCdf => {
                        if g > 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    AveragedInvertedCdf => {
                        if g > 0.0 {
                            1.0
                        } else {
                            0.5
                        }
                    }
                    _ => {
                        if g == 0.0 && (j as i64) % 2 == 0 {
                            0.0
                        } else {
                            1.0
                        }
                    }
                };
                let interp = if gamma == 0.0 {
                    Interp::Lo
                } else if gamma == 1.0 {
                    Interp::Hi
                } else {
                    Interp::Mix(gamma)
                };
                Self {
                    lo: rank(j),
                    hi: rank(j + 1.0),
                    interp,
                }
            }
            _ => {
                // Continuous types: Q(p) = x(j) + g (x(j+1) − x(j)), j = floor(h),
                // with h = n p + m computed as in R.
                let (alpha, beta) = match method {
                    InterpolatedInvertedCdf => (0.0, 1.0),
                    Hazen => (0.5, 0.5),
                    Weibull => (0.0, 0.0),
                    Linear => (1.0, 1.0),
                    MedianUnbiased => (1.0 / 3.0, 1.0 / 3.0),
                    _ => (3.0 / 8.0, 3.0 / 8.0),
                };
                let h = alpha + p * (nf + 1.0 - alpha - beta);
                let j = h.floor();
                // Snap tiny floating-point noise to avoid off-by-one interpolation.
                let g = h - j;
                let g = if g < 4.0 * f64::EPSILON { 0.0 } else { g };
                Self {
                    lo: rank(j),
                    hi: rank(j + 1.0),
                    interp: if g == 0.0 {
                        Interp::Lo
                    } else {
                        Interp::Lerp(g)
                    },
                }
            }
        }
    }

    /// Combines the two order statistics.
    #[inline]
    fn combine(self, lo: f64, hi: f64) -> f64 {
        if lo == hi {
            // Exact, and avoids `0.5·x + 0.5·x` underflowing for subnormals.
            return lo;
        }
        match self.interp {
            Interp::Lo => lo,
            Interp::Hi => hi,
            Interp::Mix(g) => (1.0 - g) * lo + g * hi,
            Interp::Lerp(g) => {
                let span = hi - lo;
                if span.is_finite() {
                    lo + g * span
                } else {
                    // The span overflows (e.g. −1e308 to 1e308): use the
                    // convex form, which cannot.
                    (1.0 - g) * lo + g * hi
                }
            }
        }
    }

    /// Evaluates the plan on sorted data.
    #[inline]
    fn on_sorted(self, s: &[f64]) -> Option<f64> {
        let lo = s.get(self.lo).copied()?;
        let hi = s.get(self.hi).copied()?;
        Some(self.combine(lo, hi))
    }

    /// Evaluates the plan by partial selection in `buf`. `placed` is the
    /// rank most recently put in its sorted position by an earlier call (so
    /// several quantiles of one buffer share work); it is updated.
    fn on_buffer(self, buf: &mut [f64], placed: &mut Option<usize>) -> Option<f64> {
        match self.interp {
            Interp::Lo => select_rank(buf, placed, self.lo),
            Interp::Hi => select_rank(buf, placed, self.hi),
            Interp::Mix(_) | Interp::Lerp(_) => {
                let lo = select_rank(buf, placed, self.lo)?;
                let hi = if self.hi == self.lo {
                    lo
                } else {
                    // Everything after `lo` is >= it, so the next order
                    // statistic is simply the smallest of those.
                    kernels::min_of(buf.get(self.lo + 1..)?)?
                };
                Some(self.combine(lo, hi))
            }
        }
    }
}

/// Puts the value of rank `r` in place and returns it.
///
/// Invariant kept between calls: if `placed == Some(p)`, then `buf[p]` holds
/// the rank-`p` value and `buf[..p]` the `p` smallest values. So a later
/// rank above `p` only needs to partition `buf[p + 1..]`, and one below `p`
/// only `buf[..p]`.
fn select_rank(buf: &mut [f64], placed: &mut Option<usize>, r: usize) -> Option<f64> {
    match *placed {
        Some(p) if p == r => buf.get(r).copied(),
        Some(p) if r < p => kernels::select_from(buf.get_mut(..p)?, 0, r),
        Some(p) => {
            let v = kernels::select_from(buf, p + 1, r)?;
            *placed = Some(r);
            Some(v)
        }
        None => {
            let v = kernels::select_from(buf, 0, r)?;
            *placed = Some(r);
            Some(v)
        }
    }
}

fn check_p(p: f64) -> Result<()> {
    if p.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(0.0..=1.0).contains(&p) {
        return Err(invalid("quantile probability must be in [0, 1]"));
    }
    Ok(())
}

/// Validates data that is claimed to be sorted: non-empty, and NaN-free at
/// both ends. Sorting puts NaN at an end (positive NaN last, negative NaN
/// first, as `f64::total_cmp` orders them), so for genuinely sorted data
/// this O(1) check finds any NaN.
fn check_sorted(sorted: &[f64]) -> Result<()> {
    match (sorted.first(), sorted.last()) {
        (Some(a), Some(b)) if a.is_nan() || b.is_nan() => Err(StatError::NaNInput),
        (Some(_), Some(_)) => Ok(()),
        _ => Err(StatError::EmptyInput),
    }
}

/// Above this many probabilities, [`quantiles_in_place`] sorts once instead
/// of selecting each order statistic.
const SELECT_MAX_PS: usize = 12;

/// The `p`-quantile (`p` in `[0, 1]`) with the default method,
/// [`QuantileMethod::Linear`] (R type 7, NumPy's default).
///
/// Runs in `O(n)` expected time by partial selection. Inputs of up to 512
/// values are copied to the stack, larger ones to one heap buffer; use
/// [`quantile_in_place`] or [`quantile_sorted`] to avoid the copy.
///
/// ```
/// use ferrostat::descriptive::quantile;
/// assert_eq!(quantile(&[1.0, 2.0, 3.0, 4.0], 0.5).unwrap(), 2.5);
/// ```
pub fn quantile(data: &[f64], p: f64) -> Result<f64> {
    quantile_with(data, p, QuantileMethod::Linear)
}

/// The `p`-quantile with a chosen definition. See [`quantile`] for cost.
pub fn quantile_with(data: &[f64], p: f64, method: QuantileMethod) -> Result<f64> {
    check_data(data)?;
    check_p(p)?;
    kernels::with_scratch(data, |buf| select_quantile(buf, p, method))
}

/// The `p`-quantile of `buf`, reordering `buf` instead of copying it.
///
/// This is the allocation-free form of [`quantile_with`] for callers that
/// own a scratch buffer. Runs in `O(n)` expected time. Afterwards `buf`
/// holds the same values in an unspecified order.
///
/// ```
/// use ferrostat::descriptive::{quantile_in_place, QuantileMethod};
/// let mut window = [5.0, 1.0, 4.0, 2.0, 3.0];
/// let p50 = quantile_in_place(&mut window, 0.5, QuantileMethod::Linear).unwrap();
/// assert_eq!(p50, 3.0);
/// ```
pub fn quantile_in_place(buf: &mut [f64], p: f64, method: QuantileMethod) -> Result<f64> {
    check_data(buf)?;
    check_p(p)?;
    select_quantile(buf, p, method)
}

fn select_quantile(buf: &mut [f64], p: f64, method: QuantileMethod) -> Result<f64> {
    Plan::new(buf.len(), p, method)
        .on_buffer(buf, &mut None)
        .ok_or(StatError::EmptyInput)
}

/// The `p`-quantile of data already sorted in ascending order, in `O(1)`.
///
/// Only the two ends are checked for NaN (sorting moves NaN to an end), so
/// this never scans the data. If `sorted` is not actually sorted the result
/// is meaningless, but the call still never panics.
///
/// ```
/// use ferrostat::descriptive::{quantile_sorted, QuantileMethod};
/// let sorted = [1.0, 2.0, 3.0, 4.0];
/// assert_eq!(quantile_sorted(&sorted, 0.5, QuantileMethod::Linear).unwrap(), 2.5);
/// ```
pub fn quantile_sorted(sorted: &[f64], p: f64, method: QuantileMethod) -> Result<f64> {
    check_sorted(sorted)?;
    check_p(p)?;
    Plan::new(sorted.len(), p, method)
        .on_sorted(sorted)
        .ok_or(StatError::EmptyInput)
}

/// Several quantiles at once, sharing the work between them.
pub fn quantiles(data: &[f64], ps: &[f64], method: QuantileMethod) -> Result<Vec<f64>> {
    check_data(data)?;
    for &p in ps {
        check_p(p)?;
    }
    let mut out = vec![0.0; ps.len()];
    kernels::with_scratch(data, |buf| fill_quantiles(buf, ps, method, &mut out))?;
    Ok(out)
}

/// Several quantiles of `buf` written to `out` (one per entry of `ps`),
/// reordering `buf` instead of copying it. Allocation-free.
///
/// A handful of probabilities are answered by successive partial
/// selections, each partitioning only what earlier ones left unsorted;
/// for many probabilities `buf` is sorted once instead.
pub fn quantiles_in_place(
    buf: &mut [f64],
    ps: &[f64],
    method: QuantileMethod,
    out: &mut [f64],
) -> Result<()> {
    check_data(buf)?;
    if out.len() != ps.len() {
        return Err(StatError::DimensionMismatch {
            expected: ps.len(),
            found: out.len(),
        });
    }
    for &p in ps {
        check_p(p)?;
    }
    fill_quantiles(buf, ps, method, out)
}

fn fill_quantiles(
    buf: &mut [f64],
    ps: &[f64],
    method: QuantileMethod,
    out: &mut [f64],
) -> Result<()> {
    let n = buf.len();
    if ps.len() > SELECT_MAX_PS {
        kernels::sort(buf);
        for (o, &p) in out.iter_mut().zip(ps) {
            *o = Plan::new(n, p, method)
                .on_sorted(buf)
                .ok_or(StatError::EmptyInput)?;
        }
    } else {
        let mut placed = None;
        for (o, &p) in out.iter_mut().zip(ps) {
            *o = Plan::new(n, p, method)
                .on_buffer(buf, &mut placed)
                .ok_or(StatError::EmptyInput)?;
        }
    }
    Ok(())
}

/// Several quantiles of already-sorted data written to `out`, in `O(1)`
/// per quantile. See [`quantile_sorted`] for the checks performed.
pub fn quantiles_sorted(
    sorted: &[f64],
    ps: &[f64],
    method: QuantileMethod,
    out: &mut [f64],
) -> Result<()> {
    check_sorted(sorted)?;
    if out.len() != ps.len() {
        return Err(StatError::DimensionMismatch {
            expected: ps.len(),
            found: out.len(),
        });
    }
    for (o, &p) in out.iter_mut().zip(ps) {
        check_p(p)?;
        *o = Plan::new(sorted.len(), p, method)
            .on_sorted(sorted)
            .ok_or(StatError::EmptyInput)?;
    }
    Ok(())
}

/// How [`percentile_rank`] treats values equal to the score, matching
/// SciPy's `percentileofscore(kind=…)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PercentileKind {
    /// Average of `Weak` and `Strict`, with ties counted at their mean rank
    /// (SciPy's default).
    #[default]
    Rank,
    /// Percentage of values `<=` the score (the empirical CDF).
    Weak,
    /// Percentage of values `<` the score.
    Strict,
    /// Mean of `Weak` and `Strict`.
    Mean,
}

/// The percentile rank of `score` within `data`, from 0 to 100.
///
/// One branch-free pass over the data; no allocation.
pub fn percentile_rank(data: &[f64], score: f64, kind: PercentileKind) -> Result<f64> {
    if data.is_empty() {
        return Err(StatError::EmptyInput);
    }
    if score.is_nan() {
        return Err(StatError::NaNInput);
    }
    let (mut lt, mut le, mut nan) = (0usize, 0usize, false);
    for &x in data {
        lt += usize::from(x < score);
        le += usize::from(x <= score);
        nan |= x.is_nan();
    }
    if nan {
        return Err(StatError::NaNInput);
    }
    let n = data.len() as f64;
    let (left, right) = (lt as f64, le as f64);
    Ok(match kind {
        PercentileKind::Rank => {
            let plus1 = if right > left { 1.0 } else { 0.0 };
            (left + right + plus1) * 50.0 / n
        }
        PercentileKind::Weak => right / n * 100.0,
        PercentileKind::Strict => left / n * 100.0,
        PercentileKind::Mean => (left + right) / n * 50.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_linear() {
        let d = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(quantile(&d, 0.25).unwrap(), 2.0);
        assert_eq!(quantile(&d, 0.0).unwrap(), 1.0);
        assert_eq!(quantile(&d, 1.0).unwrap(), 5.0);
        assert!(quantile(&d, 1.5).is_err());
        assert_eq!(QuantileMethod::from_r_type(7), Some(QuantileMethod::Linear));
        assert_eq!(QuantileMethod::from_r_type(0), None);
    }

    #[test]
    fn percentile_ranks() {
        // SciPy docs: percentileofscore([1, 2, 3, 3, 4], 3, kind=...)
        let d = [1.0, 2.0, 3.0, 3.0, 4.0];
        assert_eq!(
            percentile_rank(&d, 3.0, PercentileKind::Rank).unwrap(),
            70.0
        );
        assert_eq!(
            percentile_rank(&d, 3.0, PercentileKind::Weak).unwrap(),
            80.0
        );
        assert_eq!(
            percentile_rank(&d, 3.0, PercentileKind::Strict).unwrap(),
            40.0
        );
        assert_eq!(
            percentile_rank(&d, 3.0, PercentileKind::Mean).unwrap(),
            60.0
        );
    }
}

/// How [`quantile_cuts`] places its cut points, matching the `method`
/// argument of Python's `statistics.quantiles`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CutMethod {
    /// Treats the data as a sample from a larger population, so cut points
    /// can fall outside the observed range (`method='exclusive'`, the
    /// Python default; close to R type 6).
    #[default]
    Exclusive,
    /// Treats the data as the whole population, so the minimum and
    /// maximum are the 0th and 100th percentiles (`method='inclusive'`;
    /// R type 7).
    Inclusive,
}

/// Divides `data` into `n` groups of equal probability and returns the
/// `n − 1` cut points, exactly as Python's `statistics.quantiles(data, n=n,
/// method=...)` does. `n = 4` gives quartiles, `n = 100` percentiles.
pub fn quantile_cuts(data: &[f64], n: usize, method: CutMethod) -> Result<Vec<f64>> {
    if n < 1 {
        return Err(invalid("quantile_cuts needs n >= 1"));
    }
    check_data(data)?;
    let cuts = n - 1;
    let mut out = Vec::new();
    out.try_reserve_exact(cuts)
        .map_err(|_| invalid("quantile_cuts: n is too large to allocate"))?;
    kernels::with_scratch(data, |s| -> Result<()> {
        kernels::sort(s);
        let ld = s.len();
        let at = |i: u128| -> f64 {
            usize::try_from(i)
                .ok()
                .and_then(|i| s.get(i).copied())
                .unwrap_or(f64::NAN)
        };
        if ld == 1 {
            out.resize(cuts, at(0));
            return Ok(());
        }
        let nf = n as f64;
        // Exact integer arithmetic as Python does, in u128/i128 so that no
        // product can overflow.
        let n_u = n as u128;
        match method {
            CutMethod::Inclusive => {
                let m = (ld - 1) as u128;
                for i in 1..n_u {
                    // j < m because i < n, so j + 1 is in bounds.
                    let (j, delta) = ((i * m) / n_u, ((i * m) % n_u) as f64);
                    out.push((at(j) * (nf - delta) + at(j + 1) * delta) / nf);
                }
            }
            CutMethod::Exclusive => {
                let m = (ld + 1) as i128;
                let n_i = n as i128;
                for i in 1..n_i {
                    // Python's clamping, which extrapolates beyond the data
                    // at the extremes.
                    let j = (i * m / n_i).clamp(1, ld as i128 - 1);
                    let delta = (i * m - j * n_i) as f64;
                    let j = j as u128;
                    out.push((at(j - 1) * (nf - delta) + at(j) * delta) / nf);
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

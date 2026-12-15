//! Measures of central tendency.

use super::kernels;
use crate::error::{check_data, check_same_len, invalid, Result, StatError};

/// Sum with compensated (Kahan–Babuška–Neumaier) summation, which stays
/// accurate when adding many values of very different magnitudes.
///
/// Uses several independent accumulators, so it runs close to the speed of
/// a naive sum. NaN is propagated, as with `f64` addition.
#[inline]
pub fn sum(data: &[f64]) -> f64 {
    kernels::csum_map(data, |x| x)
}

/// Arithmetic mean.
///
/// Two passes over the data (a compensated sum, then a refinement step that
/// removes the rounding of the division), with NaN detected in the first
/// pass rather than by a separate scan. No allocation.
///
/// ```
/// assert_eq!(ferrostat::descriptive::mean(&[1.0, 2.0, 3.0, 4.0]).unwrap(), 2.5);
/// ```
#[inline]
pub fn mean(data: &[f64]) -> Result<f64> {
    kernels::checked_mean(data)
}

/// Mean weighted by `weights`. Weights must be non-negative and not all zero.
pub fn weighted_mean(data: &[f64], weights: &[f64]) -> Result<f64> {
    if data.is_empty() || weights.is_empty() {
        return Err(StatError::EmptyInput);
    }
    check_same_len(data, weights)?;
    // One branch-free validation pass over the weights.
    let bad_weight = weights
        .iter()
        .fold(false, |bad, &w| bad | !(0.0..f64::INFINITY).contains(&w));
    if bad_weight {
        if kernels::has_nan(weights) {
            return Err(StatError::NaNInput);
        }
        return Err(invalid("weights must be finite and non-negative"));
    }
    let (total, weighted) = kernels::csum_zip2(weights, data, |w, _| w, |w, x| w * x);
    if !weighted.is_finite() && kernels::has_nan(data) {
        return Err(StatError::NaNInput);
    }
    if total <= 0.0 {
        return Err(invalid("weights must not all be zero"));
    }
    Ok(weighted / total)
}

/// Geometric mean, `exp(mean(ln x))`. All values must be positive.
pub fn geometric_mean(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(invalid("geometric mean needs all values > 0"));
    }
    let n = data.len() as f64;
    let s = kernels::csum_map(data, f64::ln);
    if s.is_finite() {
        return Ok((s / n).exp());
    }
    // An infinite value: ln(inf) = inf.
    Ok((kernels::sum_map(data, f64::ln) / n).exp())
}

/// Harmonic mean, `n / Σ(1/x)`. All values must be positive.
pub fn harmonic_mean(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(invalid("harmonic mean needs all values > 0"));
    }
    Ok(data.len() as f64 / kernels::csum_map(data, |x| 1.0 / x))
}

/// Mean after removing `proportion` of the values from each end (the
/// number cut from each end is `floor(proportion · n)`, as in SciPy's
/// `trim_mean`). `proportion` must be in `[0, 0.5)`.
///
/// Runs in `O(n)` expected time by partial selection (no full sort).
pub fn trimmed_mean(data: &[f64], proportion: f64) -> Result<f64> {
    check_data(data)?;
    if !(0.0..0.5).contains(&proportion) {
        return Err(invalid("trim proportion must be in [0, 0.5)"));
    }
    let n = data.len();
    let k = (proportion * n as f64).floor() as usize;
    if k == 0 {
        return mean(data);
    }
    kernels::with_scratch(data, |buf| {
        // Partition so buf[k..n-k] holds exactly the middle values.
        kernels::select_from(buf, 0, k).ok_or(StatError::EmptyInput)?;
        kernels::select_from(buf, k + 1, n - k - 1).ok_or(StatError::EmptyInput)?;
        mean(buf.get(k..n - k).unwrap_or_default())
    })
}

/// Median: the middle value, or the mean of the two middle values.
///
/// Runs in `O(n)` expected time by partial selection. Inputs of up to 512
/// values are copied to the stack, larger ones to one heap buffer; use
/// [`median_in_place`] or [`median_sorted`] to avoid the copy.
pub fn median(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    kernels::with_scratch(data, select_median)
}

/// The median of `buf`, reordering `buf` instead of copying it.
/// Allocation-free; `O(n)` expected time.
///
/// ```
/// let mut window = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0];
/// assert_eq!(ferrostat::descriptive::median_in_place(&mut window).unwrap(), 3.5);
/// ```
pub fn median_in_place(buf: &mut [f64]) -> Result<f64> {
    check_data(buf)?;
    select_median(buf)
}

/// The median of data already sorted in ascending order, in `O(1)`.
///
/// Only the two ends are checked for NaN (sorting moves NaN to an end). If
/// `sorted` is not actually sorted the result is meaningless, but the call
/// still never panics.
pub fn median_sorted(sorted: &[f64]) -> Result<f64> {
    match (sorted.first(), sorted.last()) {
        (Some(a), Some(b)) if a.is_nan() || b.is_nan() => return Err(StatError::NaNInput),
        (None, _) | (_, None) => return Err(StatError::EmptyInput),
        _ => {}
    }
    let n = sorted.len();
    let hi = sorted.get(n / 2).copied().ok_or(StatError::EmptyInput)?;
    if n % 2 == 1 {
        return Ok(hi);
    }
    let lo = sorted
        .get(n / 2 - 1)
        .copied()
        .ok_or(StatError::EmptyInput)?;
    Ok(midpoint(lo, hi))
}

/// `(a + b) / 2` without overflow for large finite values (and exact when
/// `a == b`, where halving each subnormal would underflow).
#[inline]
fn midpoint(a: f64, b: f64) -> f64 {
    if a == b {
        a
    } else {
        0.5 * a + 0.5 * b
    }
}

/// Median of a non-empty, NaN-free buffer by selection.
fn select_median(buf: &mut [f64]) -> Result<f64> {
    let n = buf.len();
    let hi = kernels::select_from(buf, 0, n / 2).ok_or(StatError::EmptyInput)?;
    if n % 2 == 1 {
        return Ok(hi);
    }
    // buf[..n/2] now holds the n/2 smallest values; the lower middle value
    // is the largest of them.
    let lo = buf
        .get(..n / 2)
        .unwrap_or_default()
        .iter()
        .fold(f64::NEG_INFINITY, |m, &x| if x > m { x } else { m });
    Ok(midpoint(lo, hi))
}

/// Low median: the smaller of the two middle values when `n` is even.
pub fn median_low(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    let k = (data.len() - 1) / 2;
    kernels::with_scratch(data, |buf| kernels::select_from(buf, 0, k)).ok_or(StatError::EmptyInput)
}

/// High median: the larger of the two middle values when `n` is even.
pub fn median_high(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    let k = data.len() / 2;
    kernels::with_scratch(data, |buf| kernels::select_from(buf, 0, k)).ok_or(StatError::EmptyInput)
}

/// Median of grouped continuous data, interpolated within the median class
/// of width `interval` (as Python's `statistics.median_grouped`).
pub fn median_grouped(data: &[f64], interval: f64) -> Result<f64> {
    check_data(data)?;
    if !(interval > 0.0) || !interval.is_finite() {
        return Err(invalid("interval must be > 0"));
    }
    let n = data.len();
    let x = median_high(data)?;
    // Values below the median class, and inside it, counted in one pass.
    let (mut below, mut upto) = (0usize, 0usize);
    for &v in data {
        below += usize::from(v < x);
        upto += usize::from(v <= x);
    }
    let lower = x - interval / 2.0;
    let cf = below as f64;
    let f = (upto - below) as f64;
    Ok(lower + interval * (n as f64 / 2.0 - cf) / f)
}

/// Walks the runs of equal values in sorted data, calling `f(value, count)`.
fn for_each_run(sorted: &[f64], mut f: impl FnMut(f64, usize)) {
    let mut iter = sorted.iter().copied();
    let Some(mut current) = iter.next() else {
        return;
    };
    let mut count = 1usize;
    for x in iter {
        if x == current {
            count += 1;
        } else {
            f(current, count);
            current = x;
            count = 1;
        }
    }
    f(current, count);
}

/// All values tied for the highest count, in increasing order.
pub fn multimode(data: &[f64]) -> Result<Vec<f64>> {
    check_data(data)?;
    kernels::with_scratch(data, |buf| {
        kernels::sort(buf);
        let mut best = 0usize;
        let mut modes = Vec::new();
        for_each_run(buf, |v, count| {
            if count > best {
                best = count;
                modes.clear();
            }
            if count == best {
                modes.push(v);
            }
        });
        Ok(modes)
    })
}

/// The most common value. When several values tie, the smallest is
/// returned (as in SciPy's `stats.mode`); use [`multimode`] to get all.
pub fn mode(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    kernels::with_scratch(data, |buf| {
        kernels::sort(buf);
        let mut best: Option<(f64, usize)> = None;
        for_each_run(buf, |v, count| {
            if best.is_none_or(|(_, c)| count > c) {
                best = Some((v, count));
            }
        });
        best.map(|(v, _)| v).ok_or(StatError::EmptyInput)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn means() {
        let d = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(mean(&d).unwrap(), 3.75);
        assert!((geometric_mean(&d).unwrap() - 64f64.powf(0.25) * 1.0).abs() < 1e-12);
        assert!((harmonic_mean(&d).unwrap() - 4.0 / 1.875).abs() < 1e-12);
        assert_eq!(weighted_mean(&[1.0, 3.0], &[3.0, 1.0]).unwrap(), 1.5);
        assert!(mean(&[]).is_err());
        assert_eq!(mean(&[1.0, f64::NAN]).unwrap_err(), StatError::NaNInput);
        assert!(geometric_mean(&[1.0, 0.0]).is_err());
    }

    #[test]
    fn compensated_sum() {
        let d = [1e16, 1.0, -1e16];
        assert_eq!(sum(&d), 1.0);
    }

    #[test]
    fn medians_and_modes() {
        let d = [5.0, 1.0, 3.0, 2.0];
        assert_eq!(median(&d).unwrap(), 2.5);
        assert_eq!(median_low(&d).unwrap(), 2.0);
        assert_eq!(median_high(&d).unwrap(), 3.0);
        // Python: statistics.median_grouped([1, 2, 2, 3, 4, 4, 4, 4, 4, 5]) == 3.7
        let g = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0, 4.0, 5.0];
        assert!((median_grouped(&g, 1.0).unwrap() - 3.7).abs() < 1e-12);
        assert_eq!(mode(&[1.0, 2.0, 2.0, 3.0, 3.0]).unwrap(), 2.0);
        assert_eq!(
            multimode(&[1.0, 2.0, 2.0, 3.0, 3.0]).unwrap(),
            vec![2.0, 3.0]
        );
    }
}

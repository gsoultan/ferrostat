//! Measures of central tendency.

use super::sorted;
use crate::error::{check_data, check_same_len, invalid, Result, StatError};

/// Sum with Neumaier compensated summation, which stays accurate when
/// adding many values of very different magnitudes.
pub fn sum(data: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut c = 0.0;
    for &x in data {
        let t = s + x;
        if s.abs() >= x.abs() {
            c += (s - t) + x;
        } else {
            c += (x - t) + s;
        }
        s = t;
    }
    s + c
}

/// Arithmetic mean.
///
/// ```
/// assert_eq!(ferrostat::descriptive::mean(&[1.0, 2.0, 3.0, 4.0]).unwrap(), 2.5);
/// ```
pub fn mean(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    let n = data.len() as f64;
    let m = sum(data) / n;
    // One refinement pass removes the remaining rounding error.
    let correction = data.iter().map(|x| x - m).sum::<f64>() / n;
    Ok(m + correction)
}

/// Mean weighted by `weights`. Weights must be non-negative and not all zero.
pub fn weighted_mean(data: &[f64], weights: &[f64]) -> Result<f64> {
    check_data(data)?;
    check_data(weights)?;
    check_same_len(data, weights)?;
    if weights.iter().any(|w| *w < 0.0 || !w.is_finite()) {
        return Err(invalid("weights must be finite and non-negative"));
    }
    let total = sum(weights);
    if total <= 0.0 {
        return Err(invalid("weights must not all be zero"));
    }
    let products: Vec<f64> = data.iter().zip(weights).map(|(x, w)| x * w).collect();
    Ok(sum(&products) / total)
}

/// Geometric mean, `exp(mean(ln x))`. All values must be positive.
pub fn geometric_mean(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(invalid("geometric mean needs all values > 0"));
    }
    let logs: Vec<f64> = data.iter().map(|x| x.ln()).collect();
    Ok(mean(&logs)?.exp())
}

/// Harmonic mean, `n / Σ(1/x)`. All values must be positive.
pub fn harmonic_mean(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(invalid("harmonic mean needs all values > 0"));
    }
    let inv: Vec<f64> = data.iter().map(|x| 1.0 / x).collect();
    Ok(data.len() as f64 / sum(&inv))
}

/// Mean after removing `proportion` of the values from each end (the
/// number cut from each end is `floor(proportion · n)`, as in SciPy's
/// `trim_mean`). `proportion` must be in `[0, 0.5)`.
pub fn trimmed_mean(data: &[f64], proportion: f64) -> Result<f64> {
    check_data(data)?;
    if !(0.0..0.5).contains(&proportion) {
        return Err(invalid("trim proportion must be in [0, 0.5)"));
    }
    let s = sorted(data);
    let k = (proportion * s.len() as f64).floor() as usize;
    mean(&s[k..s.len() - k])
}

/// Median: the middle value, or the mean of the two middle values.
pub fn median(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    let s = sorted(data);
    let n = s.len();
    Ok(if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    })
}

/// Low median: the smaller of the two middle values when `n` is even.
pub fn median_low(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    let s = sorted(data);
    let n = s.len();
    Ok(if n % 2 == 1 { s[n / 2] } else { s[n / 2 - 1] })
}

/// High median: the larger of the two middle values when `n` is even.
pub fn median_high(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    let s = sorted(data);
    Ok(s[s.len() / 2])
}

/// Median of grouped continuous data, interpolated within the median class
/// of width `interval` (as Python's `statistics.median_grouped`).
pub fn median_grouped(data: &[f64], interval: f64) -> Result<f64> {
    check_data(data)?;
    if !(interval > 0.0) || !interval.is_finite() {
        return Err(invalid("interval must be > 0"));
    }
    let s = sorted(data);
    let n = s.len();
    let x = s[n / 2];
    let i = s.partition_point(|&v| v < x);
    let j = s.partition_point(|&v| v <= x);
    let lower = x - interval / 2.0;
    let cf = i as f64;
    let f = (j - i) as f64;
    Ok(lower + interval * (n as f64 / 2.0 - cf) / f)
}

/// All values tied for the highest count, in increasing order.
pub fn multimode(data: &[f64]) -> Result<Vec<f64>> {
    check_data(data)?;
    let s = sorted(data);
    let mut best = 0usize;
    let mut modes = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let mut j = i;
        while j < s.len() && s[j] == s[i] {
            j += 1;
        }
        let count = j - i;
        if count > best {
            best = count;
            modes.clear();
        }
        if count == best {
            modes.push(s[i]);
        }
        i = j;
    }
    Ok(modes)
}

/// The most common value. When several values tie, the smallest is
/// returned (as in SciPy's `stats.mode`); use [`multimode`] to get all.
pub fn mode(data: &[f64]) -> Result<f64> {
    multimode(data)?
        .first()
        .copied()
        .ok_or(StatError::EmptyInput)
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

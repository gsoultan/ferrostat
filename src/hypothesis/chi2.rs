//! Pearson's χ² tests: goodness of fit and independence.

use super::{Scratch, StackScratch, Workspace};
use crate::distributions::{ChiSquared, Continuous};
use crate::error::{invalid, Result, StatError};
use crate::linalg::Matrix;

/// The result of a χ² test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChiSquareTest {
    /// Pearson's χ² statistic `Σ (observed − expected)² / expected`.
    pub statistic: f64,
    /// `P(χ² >= statistic)` under the null hypothesis.
    pub p_value: f64,
    /// Degrees of freedom of the reference χ² distribution.
    pub df: f64,
}

/// Relative tolerance on `Σ observed = Σ expected`, as SciPy (`√ε`).
const SUM_RTOL: f64 = 1.490_116_119_384_765_6e-8;

/// χ² goodness-of-fit test (SciPy's `chisquare`).
///
/// `observed` are category counts (non-negative and finite; they need not
/// be integers). `expected` are the frequencies under the null hypothesis
/// (positive and finite, with the same total as `observed` to a relative
/// `1.5e-8`, as SciPy checks); `None` means all categories are equally
/// likely. `ddof` reduces the degrees of freedom `k − 1` for parameters
/// estimated from the data, and `k − 1 − ddof` must be at least 1.
/// One pass, no allocation.
///
/// ```
/// use ferrostat::hypothesis::chisquare;
///
/// let r = chisquare(&[16.0, 18.0, 16.0, 14.0, 12.0, 12.0], None, 0).unwrap();
/// assert!((r.statistic - 2.0).abs() < 1e-12);
/// assert!((r.p_value - 0.8491450360846096).abs() < 1e-12);
/// ```
pub fn chisquare(observed: &[f64], expected: Option<&[f64]>, ddof: usize) -> Result<ChiSquareTest> {
    let k = observed.len();
    if k == 0 {
        return Err(StatError::EmptyInput);
    }
    let df = k
        .checked_sub(1 + ddof)
        .filter(|&d| d >= 1)
        .ok_or(invalid("k - 1 - ddof must be at least 1"))? as f64;
    let mut total_obs = 0.0;
    for &o in observed {
        if o.is_nan() {
            return Err(StatError::NaNInput);
        }
        if !(o >= 0.0 && o.is_finite()) {
            return Err(invalid("observed counts must be finite and >= 0"));
        }
        total_obs += o;
    }
    let statistic = match expected {
        None => {
            let e = total_obs / k as f64;
            if !(e > 0.0) {
                return Err(invalid("observed counts must not all be 0"));
            }
            observed.iter().map(|&o| (o - e) * (o - e)).sum::<f64>() / e
        }
        Some(exp) => {
            if exp.len() != k {
                return Err(StatError::DimensionMismatch {
                    expected: k,
                    found: exp.len(),
                });
            }
            let mut total_exp = 0.0;
            let mut stat = 0.0;
            for (&o, &e) in observed.iter().zip(exp) {
                if e.is_nan() {
                    return Err(StatError::NaNInput);
                }
                if !(e > 0.0 && e.is_finite()) {
                    return Err(invalid("expected frequencies must be finite and > 0"));
                }
                total_exp += e;
                stat += (o - e) * (o - e) / e;
            }
            let diff = (total_obs - total_exp).abs();
            if diff > SUM_RTOL * total_obs.max(total_exp) {
                return Err(invalid("observed and expected must have the same sum"));
            }
            stat
        }
    };
    Ok(ChiSquareTest {
        statistic,
        p_value: ChiSquared::new(df)?.sf(statistic),
        df,
    })
}

/// Validates a contingency table and returns its grand total.
fn table_total(table: &Matrix) -> Result<f64> {
    let (r, c) = table.shape();
    if r == 0 || c == 0 {
        return Err(StatError::EmptyInput);
    }
    let mut total = 0.0;
    for &v in table.as_slice() {
        if v.is_nan() {
            return Err(StatError::NaNInput);
        }
        if !(v >= 0.0 && v.is_finite()) {
            return Err(invalid("table entries must be finite and >= 0"));
        }
        total += v;
    }
    Ok(total)
}

/// The expected frequencies of a contingency table under independence,
/// `row_total · column_total / grand_total` (SciPy's
/// `contingency.expected_freq`). Allocates the result.
pub fn expected_freq(table: &Matrix) -> Result<Matrix> {
    let total = table_total(table)?;
    let (r, c) = table.shape();
    let mut col = vec![0.0; c];
    for i in 0..r {
        for (s, &v) in col.iter_mut().zip(table.row(i)) {
            *s += v;
        }
    }
    let mut out = Matrix::try_zeros(r, c)?;
    for i in 0..r {
        let row_sum: f64 = table.row(i).iter().sum();
        for (e, &cs) in out.row_mut(i).iter_mut().zip(&col) {
            *e = row_sum * cs / total;
        }
    }
    Ok(out)
}

/// χ² test of independence for a contingency table (SciPy's
/// `chi2_contingency`, Pearson statistic).
///
/// `table` holds non-negative finite counts; every row and column must
/// have a positive total. The degrees of freedom are `(r − 1)(c − 1)`.
/// With `correction` (SciPy's default `True`) Yates' continuity correction
/// is applied when the degrees of freedom are 1, as SciPy does. A table
/// with 0 degrees of freedom (one row or one column) gives statistic 0 and
/// p-value 1.
///
/// Needs `cols` values of scratch: on the stack up to 512 columns,
/// otherwise see [`chi2_contingency_with`].
///
/// ```
/// use ferrostat::hypothesis::chi2_contingency;
/// use ferrostat::linalg::Matrix;
///
/// let t = Matrix::from_rows(&[vec![10.0, 10.0, 20.0], vec![20.0, 20.0, 20.0]]).unwrap();
/// let r = chi2_contingency(&t, true).unwrap();
/// assert!((r.statistic - 2.7777777777777777).abs() < 1e-12);
/// assert_eq!(r.df, 2.0);
/// ```
pub fn chi2_contingency(table: &Matrix, correction: bool) -> Result<ChiSquareTest> {
    contingency(table, correction, &mut StackScratch::new())
}

/// [`chi2_contingency`] using `ws` for scratch: no allocation once `ws`
/// holds `cols` values.
pub fn chi2_contingency_with(
    table: &Matrix,
    correction: bool,
    ws: &mut Workspace,
) -> Result<ChiSquareTest> {
    contingency(table, correction, ws)
}

fn contingency(
    table: &Matrix,
    correction: bool,
    scratch: &mut impl Scratch,
) -> Result<ChiSquareTest> {
    let total = table_total(table)?;
    let (r, c) = table.shape();
    let col = scratch.slice(c);
    col.fill(0.0);
    for i in 0..r {
        for (s, &v) in col.iter_mut().zip(table.row(i)) {
            *s += v;
        }
    }
    let mut zero_margin = col.iter().any(|&s| s <= 0.0);
    let df = ((r - 1) * (c - 1)) as f64;
    let yates = correction && (r - 1) * (c - 1) == 1;
    let mut statistic = 0.0;
    for i in 0..r {
        let row = table.row(i);
        let row_sum: f64 = row.iter().sum();
        zero_margin |= row_sum <= 0.0;
        for (&o, &cs) in row.iter().zip(col.iter()) {
            let e = row_sum * cs / total;
            let mut d = o - e;
            if yates {
                // Move each observation toward its expectation by up to 1/2.
                d = d.signum() * (d.abs() - 0.5).max(0.0);
            }
            statistic += d * d / e;
        }
    }
    if zero_margin {
        return Err(invalid(
            "every row and column of the table must have a positive total",
        ));
    }
    if df == 0.0 {
        return Ok(ChiSquareTest {
            statistic: 0.0,
            p_value: 1.0,
            df,
        });
    }
    Ok(ChiSquareTest {
        statistic,
        p_value: ChiSquared::new(df)?.sf(statistic),
        df,
    })
}

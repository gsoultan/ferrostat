//! Adjusting p-values for multiple comparisons.

use super::{Scratch, StackScratch, Workspace};
use crate::error::{invalid, Result, StatError};

/// How [`adjust_pvalues`] corrects for multiple comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PAdjust {
    /// Bonferroni: `min(1, m·p)`; controls the family-wise error rate.
    Bonferroni,
    /// Holm's step-down Bonferroni: controls the family-wise error rate and
    /// is never less powerful than Bonferroni.
    Holm,
    /// Benjamini–Hochberg: controls the false discovery rate for
    /// independent or positively dependent tests (SciPy's
    /// `false_discovery_control(method="bh")`, the default).
    #[default]
    BenjaminiHochberg,
    /// Benjamini–Yekutieli: controls the false discovery rate under any
    /// dependence (`method="by"`).
    BenjaminiYekutieli,
}

/// Adjusts `ps` for multiple comparisons, writing the adjusted p-values to
/// `out` in the same order (SciPy's `false_discovery_control`, statsmodels'
/// `multipletests`, R's `p.adjust`).
///
/// Every p-value must be in `[0, 1]`; `out` must be as long as `ps`.
/// Bonferroni is one pass; the other methods sort, using `m` values of
/// scratch (on the stack up to 512, see [`adjust_pvalues_with`]).
///
/// ```
/// use ferrostat::hypothesis::{adjust_pvalues, PAdjust};
///
/// let ps = [0.01, 0.04, 0.03, 0.005];
/// let mut out = [0.0; 4];
/// adjust_pvalues(&ps, PAdjust::BenjaminiHochberg, &mut out).unwrap();
/// let want = [0.02, 0.04, 0.04, 0.02];
/// assert!(out.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-15));
/// adjust_pvalues(&ps, PAdjust::Holm, &mut out).unwrap();
/// let want = [0.03, 0.06, 0.06, 0.02];
/// assert!(out.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-15));
/// ```
pub fn adjust_pvalues(ps: &[f64], method: PAdjust, out: &mut [f64]) -> Result<()> {
    adjust(ps, method, out, &mut StackScratch::new())
}

/// [`adjust_pvalues`] using `ws` for scratch: no allocation once `ws` holds
/// `m` values.
pub fn adjust_pvalues_with(
    ps: &[f64],
    method: PAdjust,
    out: &mut [f64],
    ws: &mut Workspace,
) -> Result<()> {
    adjust(ps, method, out, ws)
}

fn adjust(ps: &[f64], method: PAdjust, out: &mut [f64], scratch: &mut impl Scratch) -> Result<()> {
    let m = ps.len();
    if out.len() != m {
        return Err(StatError::DimensionMismatch {
            expected: m,
            found: out.len(),
        });
    }
    for &p in ps {
        if p.is_nan() {
            return Err(StatError::NaNInput);
        }
        if !(0.0..=1.0).contains(&p) {
            return Err(invalid("p-values must be in [0, 1]"));
        }
    }
    let mf = m as f64;
    if method == PAdjust::Bonferroni {
        for (o, &p) in out.iter_mut().zip(ps) {
            *o = (p * mf).min(1.0);
        }
        return Ok(());
    }
    if m <= 1 {
        out.copy_from_slice(ps);
        return Ok(());
    }
    // Indices sorted by p-value (stored as f64, exact below 2^53).
    let order = scratch.slice(m);
    for (i, o) in order.iter_mut().enumerate() {
        *o = i as f64;
    }
    let p_at = |i: f64| ps.get(i as usize).copied().unwrap_or(0.0);
    order.sort_unstable_by(|&a, &b| p_at(a).total_cmp(&p_at(b)).then(a.total_cmp(&b)));
    match method {
        PAdjust::Holm => {
            // Step down: max over j <= i of (m − j) p₍ⱼ₎ (0-based).
            let mut run = 0.0f64;
            for (j, &i) in order.iter().enumerate() {
                run = run.max(((mf - j as f64) * p_at(i)).min(1.0));
                if let Some(o) = out.get_mut(i as usize) {
                    *o = run;
                }
            }
        }
        _ => {
            let c = if method == PAdjust::BenjaminiYekutieli {
                (1..=m).map(|i| 1.0 / i as f64).sum::<f64>()
            } else {
                1.0
            };
            // Step up: min over j >= i of m/(j+1) · p₍ⱼ₎ · c.
            let mut run = f64::INFINITY;
            for (j, &i) in order.iter().enumerate().rev() {
                run = run.min(p_at(i) * (mf / (j as f64 + 1.0)) * c);
                if let Some(o) = out.get_mut(i as usize) {
                    *o = run.clamp(0.0, 1.0);
                }
            }
        }
    }
    Ok(())
}

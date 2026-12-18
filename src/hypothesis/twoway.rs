//! Two-way analysis of variance.

use super::{Scratch, StackScratch, Workspace};
use crate::distributions::{Continuous, FisherF};
use crate::error::{invalid, Result, StatError};

/// How [`anova_twoway`] attributes sums of squares when the design is
/// unbalanced. For balanced designs (equal counts in every cell) all types
/// agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SumSquares {
    /// Sequential: factor A, then B adjusted for A, then the interaction
    /// (statsmodels `anova_lm(typ=1)`, R's `anova`). Depends on the order of
    /// the factors.
    TypeI,
    /// Each main effect adjusted for the other main effect, the interaction
    /// adjusted for both (statsmodels `anova_lm(typ=2)`, R's `car::Anova`).
    #[default]
    TypeII,
    /// Each term adjusted for every other term, interaction included, with
    /// sum-to-zero contrasts (statsmodels `anova_lm(typ=3)` on
    /// `C(a, Sum) * C(b, Sum)`, R's `car::Anova(type = 3)` with
    /// `contr.sum`). With interaction, a main effect tests the unweighted
    /// marginal means (Yates' weighted squares of means); without it, this
    /// is Type II.
    TypeIII,
}

/// One line of an ANOVA table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnovaRow {
    /// Sum of squares.
    pub sum_sq: f64,
    /// Degrees of freedom.
    pub df: f64,
    /// Mean square, `sum_sq / df`.
    pub mean_sq: f64,
    /// F statistic against the residual mean square (`NaN` on the residual
    /// line).
    pub statistic: f64,
    /// `P(F >= statistic)` (`NaN` on the residual line).
    pub p_value: f64,
}

/// The result of a two-way ANOVA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoWayAnova {
    /// Main effect of the first factor.
    pub factor_a: AnovaRow,
    /// Main effect of the second factor.
    pub factor_b: AnovaRow,
    /// The A×B interaction, when the model includes it.
    pub interaction: Option<AnovaRow>,
    /// Residual (within-cell) variation.
    pub residual: AnovaRow,
}

/// Most cells (`levels(A) × levels(B)`) of a model without interaction.
/// With interaction every cell needs data, so cells never exceed `n`.
const CELLS_MAX: usize = 1 << 22;

/// Two-way ANOVA of `y` on two categorical factors (statsmodels
/// `anova_lm(ols("y ~ C(a) * C(b)"))`, or `C(a) + C(b)` without
/// `interaction`).
///
/// `a[i]` and `b[i]` are the levels (`0, 1, 2, …`) of observation `y[i]`;
/// every level from 0 up to the largest must occur. With `interaction`
/// every cell `(a, b)` needs at least one observation; without it, the
/// design must be connected (otherwise the main effects are not
/// estimable and the result is [`StatError::SingularMatrix`]). There must
/// be residual degrees of freedom left. Unbalanced designs are fine; `ss`
/// picks Type I, II or III sums of squares.
///
/// The sums of squares are computed as squared distances between nested
/// least-squares fits on the cell means, never as differences of residual
/// sums, so effects that are small next to the noise keep their digits.
/// The additive fit solves a `(L − 1)²` system for the factor with fewer
/// levels `L`.
///
/// Scratch: `3·cells + 5·(La + Lb) + (L − 1)²` values; up to 512 live on the
/// stack, see [`anova_twoway_with`]. Models without interaction allow up to
/// `2²²` cells.
///
/// ```
/// use ferrostat::hypothesis::{anova_twoway, SumSquares};
///
/// // 2 × 3 design, 2 replicates per cell.
/// let y = [4.0, 5.0, 6.0, 6.5, 8.0, 9.5, 5.0, 5.5, 7.0, 8.0, 10.0, 12.0];
/// let a = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
/// let b = [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2];
/// let r = anova_twoway(&y, &a, &b, true, SumSquares::TypeII).unwrap();
/// assert_eq!(r.factor_b.df, 2.0);
/// assert!(r.factor_b.p_value < 0.001);
/// assert_eq!(r.residual.df, 6.0);
/// ```
pub fn anova_twoway(
    y: &[f64],
    a: &[usize],
    b: &[usize],
    interaction: bool,
    ss: SumSquares,
) -> Result<TwoWayAnova> {
    twoway(y, a, b, interaction, ss, &mut StackScratch::new())
}

/// [`anova_twoway`] using `ws` for scratch: no allocation once `ws` has
/// grown to the size needed.
pub fn anova_twoway_with(
    y: &[f64],
    a: &[usize],
    b: &[usize],
    interaction: bool,
    ss: SumSquares,
    ws: &mut Workspace,
) -> Result<TwoWayAnova> {
    twoway(y, a, b, interaction, ss, ws)
}

/// Number of levels, `max + 1`, or an error.
fn levels(f: &[usize], n: usize) -> Result<usize> {
    let max = f.iter().copied().max().unwrap_or(0);
    if max >= n {
        return Err(invalid(
            "factor levels must be 0, 1, ..., with each level used",
        ));
    }
    Ok(max + 1)
}

#[allow(clippy::too_many_lines)]
fn twoway(
    y: &[f64],
    a: &[usize],
    b: &[usize],
    interaction: bool,
    ss: SumSquares,
    scratch: &mut impl Scratch,
) -> Result<TwoWayAnova> {
    let n = y.len();
    crate::error::check_data(y)?;
    if y.iter().any(|v| !v.is_finite()) {
        return Err(invalid("data must be finite"));
    }
    for f in [a, b] {
        if f.len() != n {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: f.len(),
            });
        }
    }
    let (la, lb) = (levels(a, n)?, levels(b, n)?);
    let cells = la
        .checked_mul(lb)
        .filter(|&c| c <= CELLS_MAX || (interaction && c <= n))
        .ok_or(invalid("too many factor-level combinations"))?;
    if la < 2 || lb < 2 {
        return Err(invalid("each factor needs at least 2 levels"));
    }
    // Eliminate the factor with more levels; solve for the other's effects.
    let q = la.min(lb) - 1;
    let len = 3 * cells + 5 * (la + lb) + q * q;
    let buf = scratch.slice(len);
    let (count, rest) = buf.split_at_mut(cells);
    let (mean, rest) = rest.split_at_mut(cells);
    let (corr, rest) = rest.split_at_mut(cells);
    let (na, rest) = rest.split_at_mut(la);
    let (ma, rest) = rest.split_at_mut(la);
    let (nb, rest) = rest.split_at_mut(lb);
    let (mb, rest) = rest.split_at_mut(lb);
    let (ua, rest) = rest.split_at_mut(la);
    let (wa, rest) = rest.split_at_mut(la);
    let (ub, rest) = rest.split_at_mut(lb);
    let (wb, rest) = rest.split_at_mut(lb);
    let (beta, rest) = rest.split_at_mut(la.max(lb));
    let (_, chol) = rest.split_at_mut(la + lb - la.max(lb));
    count.fill(0.0);
    mean.fill(0.0);
    corr.fill(0.0);
    let cell = |i: usize, j: usize| i * lb + j;
    // Work with `y − y₀`: sums of squares are shift-invariant, and data with
    // a large common offset (say 10⁶ ± 0.01) then lose no digits to the
    // rounding of cell means; the subtraction is exact for values within a
    // factor 2 of `y₀`.
    let pivot = y.first().copied().unwrap_or(0.0);
    // Pass 1: cell sums.
    for ((&v, &i), &j) in y.iter().zip(a).zip(b) {
        let c = cell(i, j);
        if let (Some(k), Some(s)) = (count.get_mut(c), mean.get_mut(c)) {
            *k += 1.0;
            *s += v - pivot;
        }
    }
    for (s, &k) in mean.iter_mut().zip(count.iter()) {
        if k > 0.0 {
            *s /= k;
        }
    }
    // Pass 2: corrected cell means and the within-cell sum of squares.
    for ((&v, &i), &j) in y.iter().zip(a).zip(b) {
        let c = cell(i, j);
        if let (Some(m), Some(d)) = (mean.get(c), corr.get_mut(c)) {
            *d += (v - pivot) - m;
        }
    }
    for ((m, d), &k) in mean.iter_mut().zip(corr.iter_mut()).zip(count.iter()) {
        if k > 0.0 {
            *m += *d / k;
        }
        *d = 0.0;
    }
    let mut ss_within = 0.0;
    for ((&v, &i), &j) in y.iter().zip(a).zip(b) {
        let d = (v - pivot) - mean.get(cell(i, j)).copied().unwrap_or(0.0);
        ss_within += d * d;
    }
    // Marginal counts and (weighted) marginal means.
    na.fill(0.0);
    ma.fill(0.0);
    nb.fill(0.0);
    mb.fill(0.0);
    let mut empty_cells = false;
    for i in 0..la {
        for j in 0..lb {
            let c = cell(i, j);
            let k = count.get(c).copied().unwrap_or(0.0);
            let m = mean.get(c).copied().unwrap_or(0.0);
            empty_cells |= k == 0.0;
            if let (Some(x), Some(s)) = (na.get_mut(i), ma.get_mut(i)) {
                *x += k;
                *s += k * m;
            }
            if let (Some(x), Some(s)) = (nb.get_mut(j), mb.get_mut(j)) {
                *x += k;
                *s += k * m;
            }
        }
    }
    if na.iter().chain(nb.iter()).any(|&k| k == 0.0) {
        return Err(invalid(
            "factor levels must be 0, 1, ..., with each level used",
        ));
    }
    if interaction && empty_cells {
        return Err(invalid("a model with interaction needs data in every cell"));
    }
    for (s, &k) in ma.iter_mut().zip(na.iter()) {
        *s /= k;
    }
    for (s, &k) in mb.iter_mut().zip(nb.iter()) {
        *s /= k;
    }
    let nf = n as f64;
    let grand = ma.iter().zip(na.iter()).map(|(&m, &k)| m * k).sum::<f64>() / nf;

    // Additive fit ŷᵢⱼ = μᵢ + βⱼ. Eliminate the factor with more levels
    // ("rows" r, `lr` levels) and solve the reduced normal equations for the
    // other ("columns" c, `lc` levels, β₀ = 0):
    //   Σₖ [n₊ⱼ δⱼₖ − Σᵣ nᵣⱼ nᵣₖ / nᵣ₊] βₖ = Σᵣ nᵣⱼ (ȳᵣⱼ − ȳᵣ₊).
    let swap = lb > la;
    let (lr, lc) = if swap { (lb, la) } else { (la, lb) };
    let n_rc = |r: usize, c: usize| -> f64 {
        let idx = if swap { cell(c, r) } else { cell(r, c) };
        count.get(idx).copied().unwrap_or(0.0)
    };
    let y_rc = |r: usize, c: usize| -> f64 {
        let idx = if swap { cell(c, r) } else { cell(r, c) };
        mean.get(idx).copied().unwrap_or(0.0)
    };
    let (n_r, m_r, n_c): (&[f64], &[f64], &[f64]) = if swap { (nb, mb, na) } else { (na, ma, nb) };
    for j in 1..lc {
        for k in 1..=j {
            let mut v = if j == k {
                n_c.get(j).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            for r in 0..lr {
                v -= n_rc(r, j) * n_rc(r, k) / n_r.get(r).copied().unwrap_or(1.0);
            }
            if let Some(e) = chol.get_mut((j - 1) * q + (k - 1)) {
                *e = v;
            }
        }
        let rhs: f64 = (0..lr)
            .map(|r| n_rc(r, j) * (y_rc(r, j) - m_r.get(r).copied().unwrap_or(0.0)))
            .sum();
        if let Some(e) = beta.get_mut(j) {
            *e = rhs;
        }
    }
    if let Some(e) = beta.get_mut(0) {
        *e = 0.0;
    }
    cholesky_solve(chol, q, beta.get_mut(1..lc).unwrap_or_default())?;
    // μᵣ = ȳᵣ₊ − Σⱼ nᵣⱼ βⱼ / nᵣ₊, stored over the row means.
    let mu = |r: usize| -> f64 {
        let s: f64 = (1..lc)
            .map(|j| n_rc(r, j) * beta.get(j).copied().unwrap_or(0.0))
            .sum();
        m_r.get(r).copied().unwrap_or(0.0) - s / n_r.get(r).copied().unwrap_or(1.0)
    };
    // Sums of squares as distances between nested fits.
    let (mut ss_a_seq, mut ss_a_adj, mut ss_b_adj, mut ss_ab) = (0.0, 0.0, 0.0, 0.0);
    for r in 0..lr {
        let mu_r = mu(r);
        for c in 0..lc {
            let k = n_rc(r, c);
            if k == 0.0 {
                continue;
            }
            let fit = mu_r + beta.get(c).copied().unwrap_or(0.0);
            let (i, j) = if swap { (c, r) } else { (r, c) };
            let ya = ma.get(i).copied().unwrap_or(0.0);
            let yb = mb.get(j).copied().unwrap_or(0.0);
            ss_a_adj += k * (fit - yb) * (fit - yb); // A | B
            ss_b_adj += k * (fit - ya) * (fit - ya); // B | A
            let d = y_rc(r, c) - fit;
            ss_ab += k * d * d;
        }
    }
    for (&m, &k) in ma.iter().zip(na.iter()) {
        ss_a_seq += k * (m - grand) * (m - grand);
    }
    let (ss_a, ss_b) = match ss {
        SumSquares::TypeI => (ss_a_seq, ss_b_adj),
        SumSquares::TypeIII if interaction => {
            // Unweighted marginal means ūᵢ = Σⱼ ȳᵢⱼ / Lb with weights
            // wᵢ = 1 / Σⱼ (1/nᵢⱼ); SS = Lb² Σᵢ wᵢ (ūᵢ − ū_w)².
            ua.fill(0.0);
            wa.fill(0.0);
            ub.fill(0.0);
            wb.fill(0.0);
            for i in 0..la {
                for j in 0..lb {
                    let c = cell(i, j);
                    let m = mean.get(c).copied().unwrap_or(0.0);
                    let h = 1.0 / count.get(c).copied().unwrap_or(1.0);
                    if let (Some(u), Some(w)) = (ua.get_mut(i), wa.get_mut(i)) {
                        *u += m;
                        *w += h;
                    }
                    if let (Some(u), Some(w)) = (ub.get_mut(j), wb.get_mut(j)) {
                        *u += m;
                        *w += h;
                    }
                }
            }
            (
                weighted_squares_of_means(ua, wa, lb as f64),
                weighted_squares_of_means(ub, wb, la as f64),
            )
        }
        SumSquares::TypeII | SumSquares::TypeIII => (ss_a_adj, ss_b_adj),
    };
    let (df_a, df_b) = ((la - 1) as f64, (lb - 1) as f64);
    let (ss_resid, df_resid, ab) = if interaction {
        let df_ab = df_a * df_b;
        (ss_within, nf - (la * lb) as f64, Some((ss_ab, df_ab)))
    } else {
        (ss_within + ss_ab, nf - (la + lb - 1) as f64, None)
    };
    if !(df_resid >= 1.0) {
        return Err(StatError::NotEnoughData {
            needed: n + 1,
            got: n,
        });
    }
    let ms_resid = ss_resid / df_resid;
    let row = |s: f64, df: f64| -> Result<AnovaRow> {
        let ms = s / df;
        let f = ms / ms_resid;
        let p = if f.is_nan() {
            f64::NAN
        } else {
            FisherF::new(df, df_resid)?.sf(f)
        };
        Ok(AnovaRow {
            sum_sq: s,
            df,
            mean_sq: ms,
            statistic: f,
            p_value: p,
        })
    };
    Ok(TwoWayAnova {
        factor_a: row(ss_a, df_a)?,
        factor_b: row(ss_b, df_b)?,
        interaction: match ab {
            Some((s, df)) => Some(row(s, df)?),
            None => None,
        },
        residual: AnovaRow {
            sum_sq: ss_resid,
            df: df_resid,
            mean_sq: ms_resid,
            statistic: f64::NAN,
            p_value: f64::NAN,
        },
    })
}

/// `L² Σᵢ wᵢ (ūᵢ − ū_w)²` for the cell-mean sums `sums` (each over `L`
/// cells) and the `Σ 1/n` in `inv_w`, which are overwritten.
fn weighted_squares_of_means(sums: &mut [f64], inv_w: &mut [f64], l: f64) -> f64 {
    let (mut sw, mut swu) = (0.0, 0.0);
    for (u, w) in sums.iter_mut().zip(inv_w.iter_mut()) {
        *u /= l;
        *w = 1.0 / *w;
        sw += *w;
        swu += *w * *u;
    }
    let center = swu / sw;
    l * l
        * sums
            .iter()
            .zip(inv_w.iter())
            .map(|(&u, &w)| w * (u - center) * (u - center))
            .sum::<f64>()
}

/// Solves `C x = rhs` in place for the symmetric positive-definite `q × q`
/// matrix whose lower triangle is in `c` (row-major), overwriting `c` with
/// its Cholesky factor and `rhs` with `x`.
fn cholesky_solve(c: &mut [f64], q: usize, rhs: &mut [f64]) -> Result<()> {
    let at = |i: usize, j: usize| i * q + j;
    let scale = (0..q)
        .map(|i| c.get(at(i, i)).copied().unwrap_or(0.0).abs())
        .fold(0.0, f64::max);
    for j in 0..q {
        let mut d = c.get(at(j, j)).copied().unwrap_or(0.0);
        for k in 0..j {
            let l = c.get(at(j, k)).copied().unwrap_or(0.0);
            d -= l * l;
        }
        if !(d > 1e-12 * scale) {
            return Err(StatError::SingularMatrix);
        }
        let d = d.sqrt();
        if let Some(e) = c.get_mut(at(j, j)) {
            *e = d;
        }
        for i in j + 1..q {
            let mut v = c.get(at(i, j)).copied().unwrap_or(0.0);
            for k in 0..j {
                v -= c.get(at(i, k)).copied().unwrap_or(0.0)
                    * c.get(at(j, k)).copied().unwrap_or(0.0);
            }
            if let Some(e) = c.get_mut(at(i, j)) {
                *e = v / d;
            }
        }
    }
    // Forward then back substitution.
    for i in 0..q {
        let mut v = rhs.get(i).copied().unwrap_or(0.0);
        for k in 0..i {
            v -= c.get(at(i, k)).copied().unwrap_or(0.0) * rhs.get(k).copied().unwrap_or(0.0);
        }
        if let Some(e) = rhs.get_mut(i) {
            *e = v / c.get(at(i, i)).copied().unwrap_or(1.0);
        }
    }
    for i in (0..q).rev() {
        let mut v = rhs.get(i).copied().unwrap_or(0.0);
        for k in i + 1..q {
            v -= c.get(at(k, i)).copied().unwrap_or(0.0) * rhs.get(k).copied().unwrap_or(0.0);
        }
        if let Some(e) = rhs.get_mut(i) {
            *e = v / c.get(at(i, i)).copied().unwrap_or(1.0);
        }
    }
    Ok(())
}

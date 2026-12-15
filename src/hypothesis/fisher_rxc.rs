//! Fisher's exact test for r×c contingency tables (Freeman–Halton).

use super::fisher::frexp;
use super::{FisherExact, Scratch, StackScratch, Workspace};
use std::f64::consts::LN_2;

use crate::eft::two_sum;
use crate::error::{invalid, Result, StatError};
use crate::special::ln_gamma;

/// Most tables [`fisher_exact_rxc`] enumerates before giving up.
const TABLES_MAX: u64 = 1 << 25;

/// Largest `n` whose `1/n!` is tabulated.
const FACT_TABLE: u64 = 1 << 16;

/// Relative tolerance under which a table counts as no more likely than the
/// observed one (R's `fisher.test` uses the same `1 + 10⁻⁷`), so that
/// tables of equal probability are never split by rounding.
const TIE_RTOL: f64 = 1e-7;

/// Below this the running weight mantissa is renormalized.
const RENORM: f64 = 1.0 / (1u64 << 60) as f64;

/// Fisher's exact test of independence for an r×c table (the
/// Freeman–Halton extension; SciPy's `fisher_exact` on a larger table with
/// an exhaustive `PermutationMethod`, R's `fisher.test`).
///
/// `table` holds the counts row by row, `cols` per row. Every table with
/// the observed margins is enumerated; the p-value is the total
/// probability of the tables no more likely than the observed one (within
/// a relative `10⁻⁷`), and the statistic is the probability of the observed
/// table itself, as SciPy reports.
///
/// Empty rows and columns are ignored. A table with a single non-empty row
/// or column (or no counts) gives statistic and p-value 1. Fails on a
/// ragged table, a total above `2⁵³`, or margins that allow more than
/// `2²⁵` tables (the exact test then takes too long; use
/// [`chi2_contingency`](super::chi2_contingency)).
///
/// The cost is proportional to the number of tables with the observed
/// margins. Probabilities are products of exactly scaled `1/n!` terms (no
/// logarithms), good to about `N·ε` relative.
///
/// Scratch: `2·(m + 1) + 5·(r − 1)(c − 1) + r + c + 2` values for the largest
/// cell bound `m = min(max row sum, max column sum, 2¹⁶)`; up to 512 live on
/// the stack, see [`fisher_exact_rxc_with`]. Counts above `2¹⁶` take their
/// factorials from `ln Γ`, good to about 1e-13 relative.
///
/// ```
/// use ferrostat::hypothesis::fisher_exact_rxc;
///
/// let t = fisher_exact_rxc(&[3, 1, 0, 1, 2, 4, 0, 3, 2], 3).unwrap();
/// assert!((t.p_value - 0.111_222_111_222_111_2).abs() < 1e-12);
/// ```
pub fn fisher_exact_rxc(table: &[u64], cols: usize) -> Result<FisherExact> {
    rxc(table, cols, &mut StackScratch::new())
}

/// [`fisher_exact_rxc`] using `ws` for scratch: no allocation once `ws` has
/// grown to the size needed.
pub fn fisher_exact_rxc_with(
    table: &[u64],
    cols: usize,
    ws: &mut Workspace,
) -> Result<FisherExact> {
    rxc(table, cols, ws)
}

/// `m · 2^e` with `m` kept away from underflow.
#[derive(Clone, Copy)]
struct Weight {
    m: f64,
    e: i64,
}

impl Weight {
    #[inline]
    fn times(mut self, m: f64, e: f64) -> Self {
        self.m *= m;
        self.e += e as i64;
        if self.m < RENORM {
            let (m, e) = frexp(self.m);
            self.m = m;
            self.e += i64::from(e);
        }
        self
    }
}

/// `2^d` for `d <= 1023`, built from the bits (0 below the subnormal range).
#[inline]
fn pow2(d: i64) -> f64 {
    if d >= -1022 {
        f64::from_bits(((d + 1023) as u64) << 52)
    } else if d >= -1074 {
        f64::from_bits(1u64 << (d + 1074))
    } else {
        0.0
    }
}

#[allow(clippy::too_many_lines)]
fn rxc(table: &[u64], cols: usize, scratch: &mut impl Scratch) -> Result<FisherExact> {
    if cols == 0 || table.is_empty() || !table.len().is_multiple_of(cols) {
        return Err(invalid("table must be a non-empty rows × cols array"));
    }
    let rows_all = table.len() / cols;
    let mut total: u64 = 0;
    for &v in table {
        total = total
            .checked_add(v)
            .filter(|&t| t <= 1 << 53)
            .ok_or(invalid("table total must be at most 2^53"))?;
    }
    let row_sum = |i: usize| -> u64 { table.iter().skip(i * cols).take(cols).sum() };
    let col_sum = |j: usize| -> u64 { table.iter().skip(j).step_by(cols).sum() };
    let r = (0..rows_all).filter(|&i| row_sum(i) > 0).count();
    let c = (0..cols).filter(|&j| col_sum(j) > 0).count();
    if r < 2 || c < 2 {
        return Ok(FisherExact {
            statistic: 1.0,
            p_value: 1.0,
        });
    }
    let max_row = (0..rows_all).map(row_sum).max().unwrap_or(0);
    let max_col = (0..cols).map(col_sum).max().unwrap_or(0);
    // 1/n! is tabulated up to `m`; larger counts (which leave few
    // tables) use ln Γ.
    let m = max_row.min(max_col).min(FACT_TABLE) as usize;
    let k_free = (r - 1) * (c - 1);
    let len = 2 * (m + 1) + 5 * k_free + r + c + 2;
    let buf = scratch.slice(len);
    let (inv_m, rest) = buf.split_at_mut(m + 1);
    let (inv_e, rest) = rest.split_at_mut(m + 1);
    let (rowrem, rest) = rest.split_at_mut(r);
    let (csum, rest) = rest.split_at_mut(c);
    let (val, rest) = rest.split_at_mut(k_free);
    let (hi, rest) = rest.split_at_mut(k_free);
    let (left, rest) = rest.split_at_mut(k_free);
    let (wm, we) = rest.split_at_mut(k_free + 1);

    // 1/n! as an exactly scaled mantissa in [½, 1) and a binary exponent.
    let (mut f, mut fe) = (1.0f64, 0i64);
    for (n, (mm, ee)) in inv_m.iter_mut().zip(inv_e.iter_mut()).enumerate() {
        if n > 0 {
            f /= n as f64;
        }
        let (x, e) = frexp(f);
        f = x;
        fe += i64::from(e);
        *mm = f;
        *ee = fe as f64;
    }
    let invf = |n: f64| -> (f64, f64) {
        let i = n as usize;
        match (inv_m.get(i), inv_e.get(i)) {
            (Some(&a), Some(&b)) => (a, b),
            _ => {
                // −ln n! = e·ln 2 + ln(mantissa), mantissa in [½, 1).
                let l = -ln_gamma(n + 1.0);
                let e = (l / LN_2).floor() + 1.0;
                ((l - e * LN_2).exp(), e)
            }
        }
    };
    for (dst, i) in rowrem
        .iter_mut()
        .zip((0..rows_all).filter(|&i| row_sum(i) > 0))
    {
        *dst = row_sum(i) as f64;
    }
    for (dst, j) in csum.iter_mut().zip((0..cols).filter(|&j| col_sum(j) > 0)) {
        *dst = col_sum(j) as f64;
    }
    // Weight Π 1/nᵢⱼ! of the observed table.
    let mut obs = Weight { m: 1.0, e: 0 };
    for &v in table {
        let (a, b) = invf(v as f64);
        obs = obs.times(a, b);
    }
    let (m_obs, e_obs) = (obs.m, obs.e);
    let cut = m_obs * (1.0 + TIE_RTOL);

    // Depth-first enumeration of the free cells, column by column; the last
    // row of each column and the whole last column follow from the margins.
    let rr = r - 1;
    let cell_row = |k: usize| k % rr;
    // (all tables, tables no more likely), each with its rounding error.
    let mut sums = (0.0f64, 0.0f64);
    let mut errs = (0.0f64, 0.0f64);
    let mut base = e_obs;
    let mut count: u64 = 0;
    if let (Some(a), Some(b)) = (wm.get_mut(0), we.get_mut(0)) {
        *a = 1.0;
        *b = 0.0;
    }
    // Sets cell k to `val[k]` and updates the running weight and margins.
    macro_rules! apply {
        ($k:expr) => {{
            let k = $k;
            let i = cell_row(k);
            let v = val.get(k).copied().unwrap_or(0.0);
            if let Some(x) = rowrem.get_mut(i) {
                *x -= v;
            }
            let w = Weight {
                m: wm.get(k).copied().unwrap_or(0.0),
                e: we.get(k).copied().unwrap_or(0.0) as i64,
            };
            let (a, b) = invf(v);
            let mut w = w.times(a, b);
            if i + 1 == rr {
                let d = left.get(k).copied().unwrap_or(0.0) - v;
                if let Some(x) = rowrem.get_mut(rr) {
                    *x -= d;
                }
                let (a, b) = invf(d);
                w = w.times(a, b);
            }
            if let (Some(a), Some(b)) = (wm.get_mut(k + 1), we.get_mut(k + 1)) {
                *a = w.m;
                *b = w.e as f64;
            }
        }};
    }
    macro_rules! undo {
        ($k:expr) => {{
            let k = $k;
            let i = cell_row(k);
            let v = val.get(k).copied().unwrap_or(0.0);
            if let Some(x) = rowrem.get_mut(i) {
                *x += v;
            }
            if i + 1 == rr {
                let d = left.get(k).copied().unwrap_or(0.0) - v;
                if let Some(x) = rowrem.get_mut(rr) {
                    *x += d;
                }
            }
        }};
    }
    macro_rules! enter {
        ($k:expr) => {{
            let k = $k;
            let i = cell_row(k);
            let colleft = if i == 0 {
                csum.get(k / rr).copied().unwrap_or(0.0)
            } else {
                left.get(k - 1).copied().unwrap_or(0.0) - val.get(k - 1).copied().unwrap_or(0.0)
            };
            let below: f64 = rowrem.iter().skip(i + 1).sum();
            let lo = (colleft - below).max(0.0);
            let h = rowrem.get(i).copied().unwrap_or(0.0).min(colleft);
            if let (Some(a), Some(b), Some(c)) = (left.get_mut(k), val.get_mut(k), hi.get_mut(k)) {
                *a = colleft;
                *b = lo;
                *c = h;
            }
            apply!(k);
        }};
    }
    let mut k = 0usize;
    enter!(0);
    'outer: loop {
        if k + 1 < k_free {
            k += 1;
            enter!(k);
            continue;
        }
        // A complete table: the last column is what the rows have left.
        count += 1;
        if count > TABLES_MAX {
            return Err(invalid(
                "too many tables with these margins for an exact test",
            ));
        }
        let mut w = Weight {
            m: wm.get(k_free).copied().unwrap_or(0.0),
            e: we.get(k_free).copied().unwrap_or(0.0) as i64,
        };
        for &x in rowrem.iter() {
            let (a, b) = invf(x);
            w = w.times(a, b);
        }
        if w.e - base > 900 {
            let s = pow2(base - w.e);
            sums = (sums.0 * s, sums.1 * s);
            errs = (errs.0 * s, errs.1 * s);
            base = w.e;
        }
        let rel = w.m * pow2(w.e - base);
        let (s, e) = two_sum(sums.0, rel);
        sums.0 = s;
        errs.0 += e;
        let d = w.e - e_obs;
        if d < 1023 && w.m * pow2(d) <= cut {
            let (s, e) = two_sum(sums.1, rel);
            sums.1 = s;
            errs.1 += e;
        }
        // Next table: advance the deepest cell that still has room.
        loop {
            undo!(k);
            let next = val.get(k).copied().unwrap_or(0.0) + 1.0;
            if next <= hi.get(k).copied().unwrap_or(-1.0) {
                if let Some(x) = val.get_mut(k) {
                    *x = next;
                }
                apply!(k);
                break;
            }
            if k == 0 {
                break 'outer;
            }
            k -= 1;
        }
    }
    let sums = (sums.0 + errs.0, sums.1 + errs.1);
    if !(sums.0 > 0.0) {
        return Err(StatError::NoConvergence {
            algorithm: "Fisher exact enumeration",
            iterations: 0,
        });
    }
    let statistic = (m_obs * pow2(e_obs - base) / sums.0).min(1.0);
    let p_value = (sums.1 / sums.0).min(1.0);
    Ok(FisherExact { statistic, p_value })
}

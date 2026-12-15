//! Rank tests: Mann–Whitney U and the Wilcoxon signed-rank test.

use super::{
    clamp_p, norm_sf, sort, symmetric_p, Alternative, Method, Scratch, StackScratch, Workspace,
    EXACT_WORK_MAX,
};
use crate::error::{check_same_len, Result, StatError};

/// The result of a rank test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankTest {
    /// The test statistic (see each test for its definition).
    pub statistic: f64,
    /// The p-value for the chosen alternative.
    pub p_value: f64,
    /// How the p-value was computed: [`Method::Exact`] or
    /// [`Method::Asymptotic`] (never [`Method::Auto`]).
    pub method: Method,
    /// The standardized statistic used by the normal approximation, or
    /// `NaN` when the p-value is exact.
    pub z: f64,
}

/// Requires a non-empty, NaN-free sample.
fn check(data: &[f64]) -> Result<()> {
    crate::error::check_data(data)
}

// ---------------------------------------------------------------------------
// Mann–Whitney U
// ---------------------------------------------------------------------------

/// Mann–Whitney U test (Wilcoxon rank-sum test) of `H₀: x and y come from
/// the same distribution` (SciPy's `mannwhitneyu`).
///
/// The statistic is `U₁`, the U statistic of `x`: the number of pairs
/// `(xᵢ, yⱼ)` with `xᵢ > yⱼ`, ties counting one half. [`Alternative::Less`]
/// means `x` tends to be smaller than `y`.
///
/// [`Method::Auto`] follows SciPy: exact when one sample has at most 8
/// values and there are no ties, otherwise the normal approximation with
/// tie correction and continuity correction. The exact p-value never
/// corrects for ties (as in SciPy); it is computed only as far into the
/// distribution as the observed statistic, in `O(min(n₁, n₂) · k)`.
///
/// Scratch: `n₁ + n₂` values for the ranks, plus up to `n₁n₂/2 + 1` for an
/// exact p-value; up to 512 values live on the stack, see
/// [`mannwhitneyu_with`] for zero allocation on larger inputs.
///
/// ```
/// use ferrostat::hypothesis::{mannwhitneyu, Alternative, Method};
///
/// let x = [19.0, 22.0, 16.0, 29.0, 24.0];
/// let y = [20.0, 11.0, 17.0, 12.0];
/// let r = mannwhitneyu(&x, &y, Alternative::TwoSided, Method::Auto).unwrap();
/// assert_eq!(r.statistic, 17.0);
/// assert!((r.p_value - 0.1111111111111111).abs() < 1e-15);
/// ```
pub fn mannwhitneyu(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: Method,
) -> Result<RankTest> {
    mwu(x, y, alternative, method, &mut StackScratch::new())
}

/// [`mannwhitneyu`] using `ws` for scratch: no allocation once `ws` has
/// grown to the size needed.
pub fn mannwhitneyu_with(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: Method,
    ws: &mut Workspace,
) -> Result<RankTest> {
    mwu(x, y, alternative, method, ws)
}

/// Rank sum of the first sample and the tie term `Σ (t³ − t)`, by merging
/// the two sorted samples.
fn rank_sum(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let (mut i, mut j) = (0usize, 0usize);
    let mut start = 0.0f64; // values already ranked
    let (mut r1, mut ties) = (0.0, 0.0);
    loop {
        let v = match (xs.get(i), ys.get(j)) {
            (Some(&a), Some(&b)) => {
                if a <= b {
                    a
                } else {
                    b
                }
            }
            (Some(&a), None) => a,
            (None, Some(&b)) => b,
            (None, None) => break,
        };
        let cx = xs
            .get(i..)
            .map_or(0, |s| s.iter().take_while(|&&a| a == v).count());
        let cy = ys
            .get(j..)
            .map_or(0, |s| s.iter().take_while(|&&b| b == v).count());
        i += cx;
        j += cy;
        let t = (cx + cy) as f64;
        r1 += cx as f64 * (start + (t + 1.0) / 2.0);
        ties += t * t * t - t;
        start += t;
    }
    (r1, ties)
}

fn mwu(
    x: &[f64],
    y: &[f64],
    alt: Alternative,
    method: Method,
    scratch: &mut impl Scratch,
) -> Result<RankTest> {
    check(x)?;
    check(y)?;
    let (n1, n2) = (x.len(), y.len());
    let (r1, tie_term) = {
        let buf = scratch.slice(n1 + n2);
        let (xs, ys) = buf.split_at_mut(n1);
        xs.copy_from_slice(x);
        ys.copy_from_slice(y);
        sort(xs);
        sort(ys);
        rank_sum(xs, ys)
    };
    let (f1, f2) = (n1 as f64, n2 as f64);
    let u1 = r1 - f1 * (f1 + 1.0) / 2.0;
    let u2 = f1 * f2 - u1;
    let method = match method {
        Method::Auto if (n1 > 8 && n2 > 8) || tie_term > 0.0 => Method::Asymptotic,
        Method::Auto => Method::Exact,
        m => m,
    };
    let (u, factor) = match alt {
        Alternative::Greater => (u1, 1.0),
        Alternative::Less => (u2, 1.0),
        Alternative::TwoSided => (u1.max(u2), 2.0),
    };
    // SciPy truncates a tied (half-integer) U to an integer.
    let k = u.max(0.0).floor() as u64;
    let method =
        if method == Method::Exact && mwu_exact_work(k, n1 as u64, n2 as u64) > EXACT_WORK_MAX {
            Method::Asymptotic
        } else {
            method
        };
    if method == Method::Exact {
        let p = mwu_sf(k, n1 as u64, n2 as u64, scratch) * factor;
        return Ok(RankTest {
            statistic: u1,
            p_value: clamp_p(p),
            method,
            z: f64::NAN,
        });
    }
    let n = f1 + f2;
    let mu = f1 * f2 / 2.0;
    let s = (f1 * f2 / 12.0 * ((n + 1.0) - tie_term / (n * (n - 1.0)))).sqrt();
    let mut num = u1 - mu;
    // Continuity correction, toward larger p-values.
    let sign = match alt {
        Alternative::Greater => 1.0,
        Alternative::Less => -1.0,
        Alternative::TwoSided => signum0(num),
    };
    num -= 0.5 * sign;
    let z = num / s;
    Ok(RankTest {
        statistic: u1,
        p_value: symmetric_p(z, alt, norm_sf),
        method,
        z,
    })
}

/// `sign(x)` with `sign(0) = 0`, as NumPy.
fn signum0(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Inner-loop steps [`mwu_sf`] takes for statistic `k`.
fn mwu_exact_work(k: u64, n1: u64, n2: u64) -> u64 {
    let total = n1.saturating_mul(n2);
    let tail = k.min(total.saturating_sub(k));
    n1.min(n2).saturating_mul(tail.saturating_add(1))
}

/// `P(U >= k)` under the null hypothesis, exact.
fn mwu_sf(k: u64, n1: u64, n2: u64, scratch: &mut impl Scratch) -> f64 {
    let (m, n) = (n1.min(n2), n1.max(n2));
    let total = m.saturating_mul(n);
    if k == 0 {
        return 1.0;
    }
    if k > total {
        return 0.0;
    }
    let kc = total - k;
    if k < kc {
        // P(U >= k) = 1 − P(U <= k − 1), with k on the small side.
        1.0 - mwu_cdf_small(k - 1, m, n, scratch)
    } else {
        // P(U >= k) = P(U <= n1·n2 − k) by symmetry.
        mwu_cdf_small(kc, m, n, scratch)
    }
}

/// `P(U <= kmax)` for `kmax <= m·n/2`, from the generating function
/// `∏_{i=1}^{m} (1 − q^{n+i}) / (1 − q^i)` truncated after `q^kmax`. Each
/// factor is applied in turn and the coefficients are rescaled by
/// `i/(n+i)` so they stay probabilities (no overflow for any sizes).
fn mwu_cdf_small(kmax: u64, m: u64, n: u64, scratch: &mut impl Scratch) -> f64 {
    let Ok(kmax) = usize::try_from(kmax) else {
        return f64::NAN;
    };
    let c = scratch.slice(kmax + 1);
    c.fill(0.0);
    if let Some(c0) = c.first_mut() {
        *c0 = 1.0;
    }
    let len = c.len();
    for i in 1..=m {
        let up = usize::try_from(n + i).unwrap_or(usize::MAX);
        let down = usize::try_from(i).unwrap_or(usize::MAX);
        // × (1 − q^{n+i}): descending blocks [lo, top) read old values
        // from [lo − up, top − up), entirely below the block.
        let mut top = len;
        while top > up {
            let lo = top.saturating_sub(up).max(up);
            let (left, right) = c.split_at_mut(lo);
            if let (Some(dst), Some(src)) = (right.get_mut(..top - lo), left.get(lo - up..top - up))
            {
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d -= v;
                }
            }
            top = lo;
        }
        // ÷ (1 − q^i): prefix sums with stride i, in ascending blocks
        // [lo, lo + i) that read the already-updated block below.
        let mut lo = down;
        while lo < len {
            let hi = (lo + down).min(len);
            let (left, right) = c.split_at_mut(lo);
            if let (Some(dst), Some(src)) =
                (right.get_mut(..hi - lo), left.get(lo - down..hi - down))
            {
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d += v;
                }
            }
            lo = hi;
        }
        let scale = i as f64 / (n + i) as f64;
        for v in c.iter_mut() {
            *v *= scale;
        }
    }
    c.iter().sum::<f64>().clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Wilcoxon signed-rank
// ---------------------------------------------------------------------------

/// Largest sample (zeros included) for which [`Method::Auto`] uses an
/// exact p-value.
const WILCOXON_AUTO_EXACT: usize = 50;
/// Largest sample for which ties or zeros still get an exact p-value, by
/// enumerating all sign flips (SciPy's permutation test, `2ⁿ <= 9999`).
const WILCOXON_ENUMERATE: usize = 13;

/// Wilcoxon signed-rank test of `H₀: the differences d are symmetric about
/// zero` (SciPy's `wilcoxon(d)`, with `zero_method="wilcox"`).
///
/// Zero differences are dropped. The statistic is `T⁺`, the sum of the
/// ranks of the positive differences, for one-sided alternatives, and
/// `min(T⁺, T⁻)` for the two-sided test, as SciPy reports.
/// [`Alternative::Greater`] means the differences tend to be positive.
///
/// [`Method::Auto`] follows SciPy: with at most 50 values, the exact
/// distribution when there are no ties or zeros, an exact enumeration of
/// all `2ⁿ` sign flips when there are and `n <= 13`, and otherwise the
/// normal approximation with tie correction (no continuity correction,
/// SciPy's default).
///
/// Scratch: `n` values, plus up to `n(n+1)/4 + 1` for an exact p-value.
///
/// ```
/// use ferrostat::hypothesis::{wilcoxon, Alternative, Method};
///
/// let d = [6.0, 8.0, 14.0, 16.0, 23.0, 24.0, 28.0, 29.0, 41.0, -48.0, 49.0, 56.0, 60.0, -67.0, 75.0];
/// let r = wilcoxon(&d, Alternative::Greater, Method::Auto).unwrap();
/// assert_eq!(r.statistic, 96.0);
/// assert!((r.p_value - 0.0206298828125).abs() < 1e-15);
/// ```
pub fn wilcoxon(d: &[f64], alternative: Alternative, method: Method) -> Result<RankTest> {
    signed_rank(Diffs::One(d), alternative, method, &mut StackScratch::new())
}

/// [`wilcoxon`] using `ws` for scratch.
pub fn wilcoxon_with(
    d: &[f64],
    alternative: Alternative,
    method: Method,
    ws: &mut Workspace,
) -> Result<RankTest> {
    signed_rank(Diffs::One(d), alternative, method, ws)
}

/// Wilcoxon signed-rank test on the paired differences `x − y` (SciPy's
/// `wilcoxon(x, y)`). See [`wilcoxon`].
pub fn wilcoxon_paired(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: Method,
) -> Result<RankTest> {
    signed_rank(
        Diffs::Two(x, y),
        alternative,
        method,
        &mut StackScratch::new(),
    )
}

/// [`wilcoxon_paired`] using `ws` for scratch.
pub fn wilcoxon_paired_with(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: Method,
    ws: &mut Workspace,
) -> Result<RankTest> {
    signed_rank(Diffs::Two(x, y), alternative, method, ws)
}

#[derive(Clone, Copy)]
enum Diffs<'a> {
    One(&'a [f64]),
    Two(&'a [f64], &'a [f64]),
}

fn signed_rank(
    diffs: Diffs<'_>,
    alt: Alternative,
    method: Method,
    scratch: &mut impl Scratch,
) -> Result<RankTest> {
    let len = match diffs {
        Diffs::One(d) => {
            check(d)?;
            d.len()
        }
        Diffs::Two(x, y) => {
            check_same_len(x, y)?;
            check(x)?;
            check(y)?;
            x.len()
        }
    };
    // Nonzero differences, sorted by magnitude.
    let buf = scratch.slice(len);
    let mut n = 0usize;
    let mut push = |v: f64| -> Result<()> {
        if v.is_nan() {
            // ∞ − ∞
            return Err(StatError::InvalidParameter("differences must not be NaN"));
        }
        if v != 0.0 {
            if let Some(slot) = buf.get_mut(n) {
                *slot = v;
            }
            n += 1;
        }
        Ok(())
    };
    match diffs {
        Diffs::One(d) => d.iter().try_for_each(|&v| push(v))?,
        Diffs::Two(x, y) => x.iter().zip(y).try_for_each(|(&a, &b)| push(a - b))?,
    }
    let zeros = len - n;
    if n == 0 {
        return Err(StatError::InvalidParameter("all differences are zero"));
    }
    let nz = buf.get_mut(..n).unwrap_or_default();
    nz.sort_unstable_by(|a, b| a.abs().total_cmp(&b.abs()));

    // Ranks of |d|, with ties averaged.
    let mut r_plus = 0.0;
    let mut tie_term = 0.0;
    let mut start = 0usize;
    // Doubled ranks of every value, kept for the enumeration (n <= 13).
    let mut twice_ranks = [0u32; WILCOXON_ENUMERATE];
    let mut twice_plus = 0u32;
    for group in nz.chunk_by(|a, b| a.abs() == b.abs()) {
        let t = group.len();
        let twice_avg = 2 * start + t + 1; // 2 × average 1-based rank
        let pos = group.iter().filter(|&&v| v > 0.0).count();
        r_plus += pos as f64 * twice_avg as f64 / 2.0;
        let tf = t as f64;
        tie_term += tf * tf * tf - tf;
        if n <= WILCOXON_ENUMERATE {
            for k in start..start + t {
                if let Some(r) = twice_ranks.get_mut(k) {
                    *r = twice_avg as u32;
                }
            }
            twice_plus += (pos * twice_avg) as u32;
        }
        start += t;
    }
    let nf = n as f64;
    let total = nf * (nf + 1.0) / 2.0;
    let r_minus = total - r_plus;
    let statistic = if alt == Alternative::TwoSided {
        r_plus.min(r_minus)
    } else {
        r_plus
    };
    let has_ties = tie_term > 0.0;

    enum How {
        Exact,
        Enumerate,
        Normal,
    }
    let how = match method {
        Method::Asymptotic => How::Normal,
        Method::Exact
            if (n as u64).saturating_mul((n as u64 * (n as u64 + 1)) / 4 + 1) > EXACT_WORK_MAX =>
        {
            How::Normal
        }
        Method::Exact => How::Exact,
        Method::Auto if len > WILCOXON_AUTO_EXACT => How::Normal,
        Method::Auto if !has_ties && zeros == 0 => How::Exact,
        Method::Auto if len <= WILCOXON_ENUMERATE => How::Enumerate,
        Method::Auto => How::Normal,
    };
    let p_value = match how {
        How::Exact => {
            let n = n as u64;
            let tot = (n * (n + 1) / 2) as i64;
            // P(T <= ⌈T⁺⌉) and P(T >= ⌊T⁺⌋) = P(T <= total − ⌊T⁺⌋)
            let (lower, upper) = signed_rank_cdf2(
                n,
                r_plus.ceil() as i64,
                tot - r_plus.floor() as i64,
                scratch,
            );
            let p = match alt {
                Alternative::Less => lower,
                Alternative::Greater => upper,
                Alternative::TwoSided => 2.0 * lower.min(upper),
            };
            clamp_p(p)
        }
        How::Enumerate => {
            let ranks = twice_ranks.get(..n).unwrap_or_default();
            let (le, ge) = enumerate_signs(ranks, twice_plus);
            let p = match alt {
                Alternative::Less => le,
                Alternative::Greater => ge,
                Alternative::TwoSided => 2.0 * le.min(ge),
            };
            clamp_p(p)
        }
        How::Normal => {
            let mn = nf * (nf + 1.0) * 0.25;
            let se = ((nf * (nf + 1.0) * (2.0 * nf + 1.0) - tie_term / 2.0) / 24.0).sqrt();
            let z = (r_plus - mn) / se;
            return Ok(RankTest {
                statistic,
                p_value: symmetric_p(z, alt, norm_sf),
                method: Method::Asymptotic,
                z: if alt == Alternative::TwoSided {
                    -z.abs()
                } else {
                    z
                },
            });
        }
    };
    Ok(RankTest {
        statistic,
        p_value,
        method: Method::Exact,
        z: f64::NAN,
    })
}

/// Tail coefficients kept on the stack: `n(n+1)/4 + 1` for `n = 50`.
const SIGNED_RANK_STACK: usize = 640;

/// How a CDF query is answered from the small tail of the distribution.
#[derive(Clone, Copy)]
enum Tail {
    /// The probability is this constant.
    Const(f64),
    /// `P(T <= j)` with `j` on the small side.
    Lower(usize),
    /// `1 − P(T <= j)` with `j` on the small side.
    Complement(usize),
}

impl Tail {
    /// Maps `P(T <= k)` to a query on the smaller tail, using the symmetry
    /// `P(T <= k) = 1 − P(T <= total − k − 1)`.
    fn of(k: i64, total: i64) -> Self {
        if k < 0 {
            Tail::Const(0.0)
        } else if k >= total {
            Tail::Const(1.0)
        } else if 2 * k <= total {
            Tail::Lower(k as usize)
        } else {
            Tail::Complement((total - k - 1) as usize)
        }
    }

    fn index(self) -> Option<usize> {
        match self {
            Tail::Const(_) => None,
            Tail::Lower(j) | Tail::Complement(j) => Some(j),
        }
    }

    fn eval(self, pmf: &[f64]) -> f64 {
        let head = |j: usize| pmf.iter().take(j + 1).sum::<f64>();
        match self {
            Tail::Const(c) => c,
            Tail::Lower(j) => head(j).clamp(0.0, 1.0),
            Tail::Complement(j) => (1.0 - head(j)).clamp(0.0, 1.0),
        }
    }
}

/// `(P(T⁺ <= a), P(T⁺ <= b))` for the signed-rank statistic of `n` untied
/// values, exact. Builds the subset-sum distribution of `{1, …, n}` once,
/// only up to the larger small-tail index the two queries need.
fn signed_rank_cdf2(n: u64, a: i64, b: i64, scratch: &mut impl Scratch) -> (f64, f64) {
    let total = (n * (n + 1) / 2) as i64;
    let (ta, tb) = (Tail::of(a, total), Tail::of(b, total));
    let Some(kmax) = ta.index().max(tb.index()) else {
        return (ta.eval(&[]), tb.eval(&[]));
    };
    // Up to n = 50 (the automatic exact limit) the tail fits on the stack.
    let mut local = [0.0f64; SIGNED_RANK_STACK];
    let c = if kmax < SIGNED_RANK_STACK {
        local.get_mut(..=kmax).unwrap_or_default()
    } else {
        scratch.slice(kmax + 1)
    };
    signed_rank_pmf(n, c);
    (ta.eval(c), tb.eval(c))
}

/// Fills `c` with `P(T⁺ = d)` for `d < c.len()`.
///
/// Counts subsets of `{1, …, i}` by sum, adding one value at a time:
/// `c ← c + q^i·c`. The counts are integers (exact in `f64` up to 2⁵³ and
/// correctly rounded beyond), scaled by `2⁻ⁿ` at the end; past `n = 1000`
/// each step halves instead, so nothing overflows.
fn signed_rank_pmf(n: u64, c: &mut [f64]) {
    c.fill(0.0);
    if let Some(c0) = c.first_mut() {
        *c0 = 1.0;
    }
    let len = c.len();
    let halve = n > 1000;
    for i in 1..=n as usize {
        // Descending blocks [lo, top) read from [lo − i, top − i), which
        // lies entirely below the block and is not yet updated: each block
        // is a straight vectorizable add.
        let mut top = len;
        while top > i {
            let lo = top.saturating_sub(i).max(i);
            let (left, right) = c.split_at_mut(lo);
            if let (Some(dst), Some(src)) = (right.get_mut(..top - lo), left.get(lo - i..top - i)) {
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d += v;
                }
            }
            top = lo;
        }
        if halve {
            for v in c.iter_mut() {
                *v *= 0.5;
            }
        }
    }
    if !halve {
        let scale = 0.5f64.powi(n as i32);
        for v in c.iter_mut() {
            *v *= scale;
        }
    }
}

/// Enumerates all `2ⁿ` sign assignments of the (doubled) ranks and returns
/// `(P(T <= t), P(T >= t))` for the observed doubled statistic `t`.
fn enumerate_signs(twice_ranks: &[u32], t: u32) -> (f64, f64) {
    // Distribution of the doubled T⁺: at most n(n+1) = 182 for n = 13.
    const MAX: usize = WILCOXON_ENUMERATE * (WILCOXON_ENUMERATE + 1) + 1;
    let mut dist = [0.0f64; MAX];
    if let Some(d0) = dist.first_mut() {
        *d0 = 1.0;
    }
    let mut hi = 0usize;
    for &r in twice_ranks {
        let r = r as usize;
        for s in (0..=hi).rev() {
            let v = dist.get(s).copied().unwrap_or(0.0);
            if let Some(slot) = dist.get_mut(s + r) {
                *slot += v;
            }
        }
        hi = (hi + r).min(MAX - 1);
    }
    let count: f64 = dist.iter().sum();
    let t = t as usize;
    let le: f64 = dist.iter().take(t + 1).sum();
    let ge: f64 = dist.iter().skip(t).sum();
    (le / count, ge / count)
}

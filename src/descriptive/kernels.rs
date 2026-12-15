//! Allocation-free, branch-light reduction kernels shared by the
//! descriptive statistics.
//!
//! The loops keep [`LANES`] independent accumulators so the CPU can overlap
//! the floating-point additions (and the compiler can use SIMD registers),
//! instead of waiting on one long dependency chain. Every kernel reads its
//! input once and never allocates.

use crate::error::{Result, StatError};

/// Independent accumulators for kernels that carry several sums at once
/// (more would spill registers).
const LANES: usize = 4;

/// Independent accumulators for the single compensated sum, whose TwoSum
/// step has a long dependency chain and so benefits from more lanes.
const SUM_LANES: usize = 8;

/// Knuth's branch-free TwoSum: returns `(s, e)` with `s = fl(a + b)` and
/// `a + b = s + e` exactly.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bp = s - a;
    let e = (a - (s - bp)) + (b - bp);
    (s, e)
}

/// A compensated (Kahan–Babuška–Neumaier) running sum spread over
/// `N` lanes.
#[derive(Clone, Copy)]
pub(crate) struct CompensatedSum<const N: usize> {
    sum: [f64; N],
    comp: [f64; N],
}

impl<const N: usize> CompensatedSum<N> {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            sum: [0.0; N],
            comp: [0.0; N],
        }
    }

    #[inline(always)]
    fn add_lanes(&mut self, xs: [f64; N]) {
        for ((s, c), x) in self.sum.iter_mut().zip(self.comp.iter_mut()).zip(xs) {
            let (t, e) = two_sum(*s, x);
            *s = t;
            *c += e;
        }
    }

    #[inline(always)]
    fn add(&mut self, x: f64) {
        if let (Some(s), Some(c)) = (self.sum.first_mut(), self.comp.first_mut()) {
            let (t, e) = two_sum(*s, x);
            *s = t;
            *c += e;
        }
    }

    /// Combines the lanes into one correctly compensated total.
    #[inline(always)]
    pub(crate) fn total(&self) -> f64 {
        let mut s = 0.0;
        let mut c = 0.0;
        for (&x, &e) in self.sum.iter().zip(&self.comp) {
            let (t, err) = two_sum(s, x);
            s = t;
            c += err + e;
        }
        s + c
    }
}

/// Compensated sum of `f(x)` over `data`.
#[inline(always)]
pub(crate) fn csum_map(data: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    let mut acc = CompensatedSum::<SUM_LANES>::new();
    let (chunks, rest) = data.as_chunks::<SUM_LANES>();
    for c in chunks {
        acc.add_lanes(c.map(&f));
    }
    for &x in rest {
        acc.add(f(x));
    }
    acc.total()
}

/// Compensated sums of `f(a, b)` and `g(a, b)` over two equal-length slices
/// (extra elements of the longer slice are ignored).
#[inline(always)]
pub(crate) fn csum_zip2(
    a: &[f64],
    b: &[f64],
    f: impl Fn(f64, f64) -> f64,
    g: impl Fn(f64, f64) -> f64,
) -> (f64, f64) {
    let n = a.len().min(b.len());
    let a = a.get(..n).unwrap_or_default();
    let b = b.get(..n).unwrap_or_default();
    let mut acc_f = CompensatedSum::<LANES>::new();
    let mut acc_g = CompensatedSum::<LANES>::new();
    let (ca, ra) = a.as_chunks::<LANES>();
    let (cb, rb) = b.as_chunks::<LANES>();
    for (x, y) in ca.iter().zip(cb) {
        let mut fx = [0.0; LANES];
        let mut gx = [0.0; LANES];
        for (((fo, go), &xa), &yb) in fx.iter_mut().zip(&mut gx).zip(x).zip(y) {
            *fo = f(xa, yb);
            *go = g(xa, yb);
        }
        acc_f.add_lanes(fx);
        acc_g.add_lanes(gx);
    }
    for (&x, &y) in ra.iter().zip(rb) {
        acc_f.add(f(x, y));
        acc_g.add(g(x, y));
    }
    (acc_f.total(), acc_g.total())
}

/// Plain (uncompensated) multi-lane sum of `f(x)`. Used for sums of
/// non-negative terms, where compensation buys little accuracy.
#[inline(always)]
pub(crate) fn sum_map(data: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    let mut acc = [0.0; SUM_LANES];
    let (chunks, rest) = data.as_chunks::<SUM_LANES>();
    for c in chunks {
        for (a, &x) in acc.iter_mut().zip(c) {
            *a += f(x);
        }
    }
    let mut tail = 0.0;
    for &x in rest {
        tail += f(x);
    }
    fold(acc, tail)
}

/// Adds up the lanes pairwise, then the scalar tail.
#[inline(always)]
fn fold<const N: usize>(a: [f64; N], tail: f64) -> f64 {
    a.into_iter().sum::<f64>() + tail
}

/// True if any value is NaN.
#[inline]
pub(crate) fn has_nan(data: &[f64]) -> bool {
    data.iter().any(|x| x.is_nan())
}

/// The mean of `data`, validating it in the same pass.
///
/// A NaN anywhere makes the running sum NaN, so a finite sum proves the
/// data is NaN-free without a separate scan. Only a non-finite sum (from
/// NaN, infinities or overflow) takes the slow path that tells them apart.
///
/// The compensated sum is followed by one refinement pass,
/// `m += Σ(x − m) / n`, which removes the rounding left by the final
/// division. Among other things this makes the mean of constant data equal
/// that constant exactly, so the variance of constant data is exactly 0.
#[inline]
pub(crate) fn checked_mean(data: &[f64]) -> Result<f64> {
    if data.is_empty() {
        return Err(StatError::EmptyInput);
    }
    let n = data.len() as f64;
    let s = csum_map(data, |x| x);
    if s.is_finite() {
        let m = s / n;
        let correction = sum_map(data, |x| x - m) / n;
        return Ok(if correction.is_finite() {
            m + correction
        } else {
            m
        });
    }
    if has_nan(data) {
        return Err(StatError::NaNInput);
    }
    // Infinite values (or overflow): fall back to scaled plain arithmetic,
    // which gives ±inf for one-sided infinities and NaN for inf − inf.
    Ok(sum_map(data, |x| x / n))
}

/// Central sums `(Σd², Σd)` with `d = x − m`. The second term is the
/// rounding residue used by the corrected two-pass variance.
#[inline]
pub(crate) fn central_sums2(data: &[f64], m: f64) -> (f64, f64) {
    let mut s1 = [0.0; LANES];
    let mut s2 = [0.0; LANES];
    let (chunks, rest) = data.as_chunks::<LANES>();
    for c in chunks {
        for ((a1, a2), &x) in s1.iter_mut().zip(&mut s2).zip(c) {
            let d = x - m;
            *a1 += d;
            *a2 += d * d;
        }
    }
    let (mut t1, mut t2) = (0.0, 0.0);
    for &x in rest {
        let d = x - m;
        t1 += d;
        t2 += d * d;
    }
    (fold(s2, t2), fold(s1, t1))
}

/// `[Σdx², Σdy², Σdx·dy]` with `dx = x − mx`, `dy = y − my`, in one pass.
#[inline]
pub(crate) fn cross_sums(x: &[f64], y: &[f64], mx: f64, my: f64) -> [f64; 3] {
    let mut sxx = [0.0; LANES];
    let mut syy = [0.0; LANES];
    let mut sxy = [0.0; LANES];
    let (cx, rx) = x.as_chunks::<LANES>();
    let (cy, ry) = y.as_chunks::<LANES>();
    for (a, b) in cx.iter().zip(cy) {
        for ((((ax, ay), axy), &u), &v) in sxx.iter_mut().zip(&mut syy).zip(&mut sxy).zip(a).zip(b)
        {
            let (dx, dy) = (u - mx, v - my);
            *ax += dx * dx;
            *ay += dy * dy;
            *axy += dx * dy;
        }
    }
    let (mut tx, mut ty, mut txy) = (0.0, 0.0, 0.0);
    for (&u, &v) in rx.iter().zip(ry) {
        let (dx, dy) = (u - mx, v - my);
        tx += dx * dx;
        ty += dy * dy;
        txy += dx * dy;
    }
    [fold(sxx, tx), fold(syy, ty), fold(sxy, txy)]
}

/// Central moment sums `[Σd, Σd², Σd³, Σd⁴]` with `d = x − m`, in one
/// pass.
#[inline]
pub(crate) fn central_sums(data: &[f64], m: f64) -> [f64; 4] {
    let mut s1 = [0.0; LANES];
    let mut s2 = [0.0; LANES];
    let mut s3 = [0.0; LANES];
    let mut s4 = [0.0; LANES];
    let (chunks, rest) = data.as_chunks::<LANES>();
    for c in chunks {
        for ((((a1, a2), a3), a4), &x) in
            s1.iter_mut().zip(&mut s2).zip(&mut s3).zip(&mut s4).zip(c)
        {
            let d = x - m;
            let d2 = d * d;
            *a1 += d;
            *a2 += d2;
            *a3 += d2 * d;
            *a4 += d2 * d2;
        }
    }
    let (mut t1, mut t2, mut t3, mut t4) = (0.0, 0.0, 0.0, 0.0);
    for &x in rest {
        let d = x - m;
        let d2 = d * d;
        t1 += d;
        t2 += d2;
        t3 += d2 * d;
        t4 += d2 * d2;
    }
    [fold(s1, t1), fold(s2, t2), fold(s3, t3), fold(s4, t4)]
}

/// The mean and the sum of squared deviations from it (corrected two-pass
/// algorithm, far more accurate than `E[x²] − E[x]²`).
#[inline]
pub(crate) fn mean_and_ssd(data: &[f64]) -> Result<(f64, f64)> {
    let m = checked_mean(data)?;
    let (ss, comp) = central_sums2(data, m);
    Ok((m, ss - comp * comp / data.len() as f64))
}

/// Inputs this long or shorter use a stack buffer in [`with_scratch`].
pub(crate) const STACK_SCRATCH: usize = 512;

/// Runs `f` on a scratch copy of `data`. Inputs of up to
/// [`STACK_SCRATCH`] values (4 KiB) are copied to the stack, so order
/// statistics on small windows, the common case for latency percentiles,
/// never touch the heap.
#[inline]
pub(crate) fn with_scratch<R>(data: &[f64], f: impl FnOnce(&mut [f64]) -> R) -> R {
    if data.len() <= STACK_SCRATCH {
        let mut storage = [0.0; STACK_SCRATCH];
        if let Some(slot) = storage.get_mut(..data.len()) {
            slot.copy_from_slice(data);
            return f(slot);
        }
    }
    let mut v = data.to_vec();
    f(&mut v)
}

/// Fails with `EmptyInput` if `data` is empty, and with `NotEnoughData` if
/// it has fewer than `n` values (or `NaNInput` if those few contain NaN).
/// Does not scan longer inputs for NaN: the kernels detect it as they go.
#[inline]
pub(crate) fn require_len(data: &[f64], n: usize) -> Result<()> {
    if data.is_empty() {
        return Err(StatError::EmptyInput);
    }
    if data.len() < n {
        if has_nan(data) {
            return Err(StatError::NaNInput);
        }
        return Err(StatError::NotEnoughData {
            needed: n,
            got: data.len(),
        });
    }
    Ok(())
}

/// `(min, max)` of `data`, failing on empty input or NaN, in one pass.
#[inline]
pub(crate) fn checked_min_max(data: &[f64]) -> Result<(f64, f64)> {
    let (&first, rest) = data.split_first().ok_or(StatError::EmptyInput)?;
    let (lo, hi, nan) = rest
        .iter()
        .fold((first, first, first.is_nan()), |(lo, hi, nan), &x| {
            (
                if x < lo { x } else { lo },
                if x > hi { x } else { hi },
                nan | x.is_nan(),
            )
        });
    if nan {
        return Err(StatError::NaNInput);
    }
    Ok((lo, hi))
}

/// Sorts NaN-free data ascending (unstable sort; equal floats are
/// interchangeable).
#[inline]
pub(crate) fn sort(buf: &mut [f64]) {
    buf.sort_unstable_by(f64::total_cmp);
}

/// Smallest value of a non-empty slice, or `None` if empty.
#[inline]
pub(crate) fn min_of(data: &[f64]) -> Option<f64> {
    let (&first, rest) = data.split_first()?;
    Some(rest.iter().fold(first, |m, &x| if x < m { x } else { m }))
}

/// Puts the value of rank `k` (0-based, ascending) at `buf[k]`, assuming
/// `buf[..from]` already holds the `from` smallest values. Returns the
/// value, or `None` if `k` is out of range or `k < from`.
#[inline]
pub(crate) fn select_from(buf: &mut [f64], from: usize, k: usize) -> Option<f64> {
    let tail = buf.get_mut(from..)?;
    let idx = k.checked_sub(from)?;
    if idx >= tail.len() {
        return None;
    }
    let (_, v, _) = tail.select_nth_unstable_by(idx, f64::total_cmp);
    Some(*v)
}

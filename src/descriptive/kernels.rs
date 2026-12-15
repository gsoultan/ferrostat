//! Allocation-free, branch-light reduction kernels shared by the
//! descriptive statistics.
//!
//! The loops keep [`LANES`] independent accumulators so the CPU can overlap
//! the floating-point additions (and the compiler can use SIMD registers),
//! instead of waiting on one long dependency chain. Every kernel reads its
//! input once and never allocates.

use crate::eft::{fast_two_sum, two_prod, two_sum};
use crate::error::{Result, StatError};

/// Independent accumulators for kernels that carry several sums at once
/// (more would spill registers).
const LANES: usize = 4;

/// Independent accumulators for the single compensated sum, whose TwoSum
/// step has a long dependency chain and so benefits from more lanes.
const SUM_LANES: usize = 8;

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

    /// The total as an unevaluated sum `hi + lo` (a double-double), which
    /// keeps the bits that rounding `hi` to `f64` would drop.
    #[inline(always)]
    pub(crate) fn total_dd(&self) -> (f64, f64) {
        let mut s = 0.0;
        let mut c = 0.0;
        for (&x, &e) in self.sum.iter().zip(&self.comp) {
            let (t, err) = two_sum(s, x);
            s = t;
            c += err + e;
        }
        fast_two_sum(s, c)
    }
}

/// A mean held to about 106 bits as `hi + lo`. Deviations `x − mean` are
/// formed as `(x − hi) − lo`, so they are not biased by the rounding of
/// the mean to `f64`: with data such as `1e12 + small noise`, that rounding
/// alone is comparable to the spread and would wreck higher moments.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Center {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

impl Center {
    #[inline(always)]
    pub(crate) fn dev(self, x: f64) -> f64 {
        (x - self.hi) - self.lo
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

/// `f` applied lane by lane to two chunks.
#[inline(always)]
fn map_pairs<const K: usize>(
    x: &[f64; LANES],
    y: &[f64; LANES],
    f: &impl Fn(f64, f64) -> [f64; K],
) -> [[f64; K]; LANES] {
    let mut vals = [[0.0; K]; LANES];
    for ((v, &u), &w) in vals.iter_mut().zip(x).zip(y) {
        *v = f(u, w);
    }
    vals
}

/// Lane-major values regrouped by component.
#[inline(always)]
fn transpose<const K: usize>(m: &[[f64; K]; LANES]) -> [[f64; LANES]; K] {
    let mut out = [[0.0; LANES]; K];
    for (l, row) in m.iter().enumerate() {
        for (o, &v) in out.iter_mut().zip(row) {
            if let Some(slot) = o.get_mut(l) {
                *slot = v;
            }
        }
    }
    out
}

/// Adds lane-major values into lane-major partial sums.
#[inline(always)]
fn add_into<const K: usize>(part: &mut [[f64; K]; LANES], vals: &[[f64; K]; LANES]) {
    for (pl, vl) in part.iter_mut().zip(vals) {
        for (p, &v) in pl.iter_mut().zip(vl) {
            *p += v;
        }
    }
}

/// `K` compensated sums of the components of `f(a, b)` over two
/// equal-length slices, in one pass.
#[inline(always)]
pub(crate) fn csum_multi_zip<const K: usize>(
    a: &[f64],
    b: &[f64],
    f: impl Fn(f64, f64) -> [f64; K],
) -> [f64; K] {
    let n = a.len().min(b.len());
    let a = a.get(..n).unwrap_or_default();
    let b = b.get(..n).unwrap_or_default();
    let mut acc = [CompensatedSum::<LANES>::new(); K];
    let (ca, ra) = a.as_chunks::<LANES>();
    let (cb, rb) = b.as_chunks::<LANES>();
    for (x, y) in ca.iter().zip(cb) {
        let vals = map_pairs(x, y, &f);
        for (acc_k, lanes) in acc.iter_mut().zip(transpose(&vals)) {
            acc_k.add_lanes(lanes);
        }
    }
    for (&u, &v) in ra.iter().zip(rb) {
        for (acc_k, w) in acc.iter_mut().zip(f(u, v)) {
            acc_k.add(w);
        }
    }
    acc.map(|a| a.total())
}

/// Chunks of `LANES` values summed plainly before each compensated step.
const BLOCK_CHUNKS: usize = 16;

/// `K` blocked sums of the components of `f(x)` over `data`, in one pass.
///
/// Each block of `LANES × BLOCK_CHUNKS` values is summed plainly in
/// `LANES` independent lanes (so every lane adds only `BLOCK_CHUNKS`
/// terms), and the block totals go into a compensated accumulator. The
/// rounding error therefore stays at a few ulps however long the data is,
/// at almost the cost of a plain sum. Plain lane sums, by contrast, lose
/// about `√(n / LANES)` ulps.
#[inline(always)]
pub(crate) fn bsum_multi<const K: usize>(data: &[f64], f: impl Fn(f64) -> [f64; K]) -> [f64; K] {
    let mut acc = [CompensatedSum::<LANES>::new(); K];
    let (chunks, rest) = data.as_chunks::<LANES>();
    for block in chunks.chunks(BLOCK_CHUNKS) {
        let mut part = [[0.0; K]; LANES];
        for c in block {
            add_into(&mut part, &c.map(&f));
        }
        for (a, p) in acc.iter_mut().zip(transpose(&part)) {
            a.add_lanes(p);
        }
    }
    for &x in rest {
        for (a, v) in acc.iter_mut().zip(f(x)) {
            a.add(v);
        }
    }
    acc.map(|a| a.total())
}

/// The two-slice form of [`bsum_multi`].
#[inline(always)]
pub(crate) fn bsum_multi_zip<const K: usize>(
    a: &[f64],
    b: &[f64],
    f: impl Fn(f64, f64) -> [f64; K],
) -> [f64; K] {
    let n = a.len().min(b.len());
    let a = a.get(..n).unwrap_or_default();
    let b = b.get(..n).unwrap_or_default();
    let mut acc = [CompensatedSum::<LANES>::new(); K];
    let (ca, ra) = a.as_chunks::<LANES>();
    let (cb, rb) = b.as_chunks::<LANES>();
    for (ba, bb) in ca.chunks(BLOCK_CHUNKS).zip(cb.chunks(BLOCK_CHUNKS)) {
        let mut part = [[0.0; K]; LANES];
        for (x, y) in ba.iter().zip(bb) {
            add_into(&mut part, &map_pairs(x, y, &f));
        }
        for (acc_k, p) in acc.iter_mut().zip(transpose(&part)) {
            acc_k.add_lanes(p);
        }
    }
    for (&u, &v) in ra.iter().zip(rb) {
        for (acc_k, w) in acc.iter_mut().zip(f(u, v)) {
            acc_k.add(w);
        }
    }
    acc.map(|a| a.total())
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

/// The mean of `data` as a double-double [`Center`], validating the data
/// in the same pass.
///
/// A NaN anywhere makes the running sum NaN, so a finite sum proves the
/// data is NaN-free without a separate scan. Only a non-finite sum (from
/// NaN, infinities or overflow) takes the slow path that tells them apart.
///
/// The compensated sum is kept as `S = Sh + Sl` and divided by `n` in
/// double-double arithmetic, so `hi` is the correctly rounded mean (in all
/// but pathological cases) and `lo` the rest. The mean of constant data is
/// that constant exactly, so the variance of constant data is exactly 0.
#[inline]
pub(crate) fn checked_center(data: &[f64]) -> Result<Center> {
    if data.is_empty() {
        return Err(StatError::EmptyInput);
    }
    let n = data.len() as f64;
    let mut acc = CompensatedSum::<SUM_LANES>::new();
    let (chunks, rest) = data.as_chunks::<SUM_LANES>();
    for c in chunks {
        acc.add_lanes(*c);
    }
    for &x in rest {
        acc.add(x);
    }
    let (sh, sl) = acc.total_dd();
    if sh.is_finite() {
        let hi = sh / n;
        let (p, e) = two_prod(hi, n);
        // Sh − p is exact (Sterbenz); the remainder over n is the low part.
        let lo = (((sh - p) - e) + sl) / n;
        let (hi, lo) = fast_two_sum(hi, lo);
        return Ok(Center { hi, lo });
    }
    if has_nan(data) {
        return Err(StatError::NaNInput);
    }
    // Infinite values (or overflow): fall back to scaled plain arithmetic,
    // which gives ±inf for one-sided infinities and NaN for inf − inf.
    Ok(Center {
        hi: sum_map(data, |x| x / n),
        lo: 0.0,
    })
}

/// The mean of `data`, correctly rounded in all but pathological cases.
#[inline]
pub(crate) fn checked_mean(data: &[f64]) -> Result<f64> {
    Ok(checked_center(data)?.hi)
}

/// Central sums `(Σd², Σd)` with `d = x − c`, both compensated. The
/// second term is (nearly) zero; it is kept for the corrected two-pass
/// formula `Σd² − (Σd)²/n`, which absorbs whatever is left of it.
#[inline]
pub(crate) fn central_sums2(data: &[f64], c: Center) -> (f64, f64) {
    let [s2] = bsum_multi(data, |x| {
        let d = c.dev(x);
        [d * d]
    });
    (s2, 0.0)
}

/// `[Σdx², Σdy², Σdx·dy]` with `dx = x − cx`, `dy = y − cy`, in one
/// compensated pass.
#[inline]
pub(crate) fn cross_sums(x: &[f64], y: &[f64], cx: Center, cy: Center) -> [f64; 3] {
    bsum_multi_zip(x, y, |u, v| {
        let (dx, dy) = (cx.dev(u), cy.dev(v));
        [dx * dx, dy * dy, dx * dy]
    })
}

/// Central sums `[Σd, Σd², Σd³, Σd⁴]` with `d = x − c`, in one
/// compensated pass.
#[inline]
pub(crate) fn central_sums(data: &[f64], c: Center) -> [f64; 4] {
    // Written out (rather than via `bsum_multi`) so the four lane arrays
    // stay in registers.
    let mut acc = [CompensatedSum::<LANES>::new(); 4];
    let (chunks, rest) = data.as_chunks::<LANES>();
    for block in chunks.chunks(2 * BLOCK_CHUNKS) {
        let (mut s1, mut s2, mut s3, mut s4) =
            ([0.0; LANES], [0.0; LANES], [0.0; LANES], [0.0; LANES]);
        for ch in block {
            for ((((a1, a2), a3), a4), &x) in
                s1.iter_mut().zip(&mut s2).zip(&mut s3).zip(&mut s4).zip(ch)
            {
                let d = c.dev(x);
                let d2 = d * d;
                *a1 += d;
                *a2 += d2;
                *a3 += d2 * d;
                *a4 += d2 * d2;
            }
        }
        for (a, p) in acc.iter_mut().zip([s1, s2, s3, s4]) {
            a.add_lanes(p);
        }
    }
    for &x in rest {
        let d = c.dev(x);
        let d2 = d * d;
        for (a, v) in acc.iter_mut().zip([d, d2, d2 * d, d2 * d2]) {
            a.add(v);
        }
    }
    acc.map(|a| a.total())
}

/// The mean and the sum of squared deviations from it.
#[inline]
pub(crate) fn mean_and_ssd(data: &[f64]) -> Result<(f64, f64)> {
    let c = checked_center(data)?;
    let (ss, comp) = central_sums2(data, c);
    Ok((c.hi, ss - comp * comp / data.len() as f64))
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

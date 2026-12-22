//! Attention without the matrix of its scores.
//!
//! A tile of scores, a few queries by a few keys, is computed, turned into
//! weights and multiplied into the result at once. The softmax of a row
//! runs over its tiles: the sum so far is kept relative to the largest
//! score so far, and scaled when that grows. The logarithm of each row's
//! sum is kept, from which the backward pass finds the weights of any tile
//! again.
//!
//! The queries that read one head of keys are the rows of one problem. How
//! the work is split depends on the shapes alone.

use super::eval::{max, simd, Job};
use super::half::unpack_wide;
use super::view::{Runs, View};
use super::whole::{scratch, NARROW, SUMS};
use crate::error::{Result, StatError};
use crate::tensor::gemm::{gemm, Mat};
use std::ops::Range;

/// The options of an attention.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Attn {
    /// Multiplies the products of queries and keys.
    pub(super) scale: f32,
    /// Query `i` sees the keys up to `i` plus this.
    pub(super) causal: Option<i64>,
    /// Keys and values are 16-bit floats, `bfloat16` if true.
    pub(super) half: Option<bool>,
}

/// Keys or values, which start `off` elements into `data`: 32-bit floats,
/// or packed halves that are widened a tile at a time.
#[derive(Clone, Copy)]
pub(super) struct Kept<'a> {
    pub(super) data: &'a [f32],
    pub(super) off: usize,
    pub(super) half: Option<bool>,
}

impl<'a> Kept<'a> {
    /// `n` rows of `width` elements from `row` on, in place or in `w`.
    fn rows(&self, width: usize, row: usize, n: usize, w: &'a mut [f32]) -> Mat<'a> {
        let from = self.off + row * width;
        match self.half {
            None => Mat {
                off: from,
                ..Mat::rows(self.data, width)
            },
            Some(brain) => {
                unpack_wide(brain, self.data, from, &mut w[..n * width]);
                Mat::rows(w, width)
            }
        }
    }
}

/// Queries of a tile, and keys.
const ROWS: usize = 112;
const KEYS: usize = 128;
/// Up to this many queries are one tile with all keys, whose products run
/// over the keys in place.
const FEW: usize = 8;
/// The parts that few problems are split into, together.
const PARTS: usize = 16;

/// The sizes of an attention: `heads` problems (over the whole batch) of
/// `rows` queries, `group` heads of `q` each, and `k` keys, with `d`
/// features and `dv` of the values.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sizes {
    pub(super) heads: usize,
    group: usize,
    q: usize,
    pub(super) k: usize,
    pub(super) d: usize,
    pub(super) dv: usize,
}

impl Sizes {
    /// Of queries `[b…, h, q, d]`, keys `[b…, hk, k, d]` and values
    /// `[b…, hk, k, dv]`, where `hk` divides `h`.
    pub(super) fn new(q: &[usize], k: &[usize], v: &[usize]) -> Result<Self> {
        let r = q.len();
        if r < 3 || k.len() != r || v.len() != r || k[..r - 1] != v[..r - 1] {
            return Err(StatError::InvalidParameter(
                "attention takes queries, keys and values of matching shapes",
            ));
        }
        let (h, hk) = (q[r - 3], k[r - 3]);
        if q[..r - 3] != k[..r - 3] || q[r - 1] != k[r - 1] || hk == 0 || h % hk != 0 {
            return Err(StatError::InvalidParameter(
                "attention takes queries, keys and values of matching shapes",
            ));
        }
        Ok(Self {
            heads: k[..r - 2].iter().product(),
            group: h / hk,
            q: q[r - 2],
            k: k[r - 2],
            d: q[r - 1],
            dv: v[r - 1],
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.group * self.q
    }

    /// The keys that a row sees, as far as causality goes.
    fn sees(&self, a: &Attn, row: usize) -> usize {
        let Some(c) = a.causal else { return self.k };
        let last = i64::try_from(row % self.q)
            .unwrap_or(i64::MAX)
            .saturating_add(c)
            .saturating_add(1);
        usize::try_from(last).unwrap_or(0).min(self.k)
    }
}

/// What is added to the scores: `[b…, h, q, k]`, read in place.
#[derive(Clone, Copy)]
pub(super) struct Mask<'a> {
    pub(super) data: &'a [f32],
    pub(super) view: &'a View,
}

impl Mask<'_> {
    /// The place of a row's first key, and the step to the next.
    fn row(&self, row: usize) -> (usize, isize) {
        let r = self.view.shape.rank();
        let mut lead = *self.view;
        lead.shape = super::view::Dims::empty();
        for i in 0..r - 1 {
            lead.shape.push(self.view.shape[i]);
        }
        (Runs::new(&lead, row).next(1).0, self.view.strides[r - 1])
    }

    /// Adds keys `from..` of a row to `x`.
    fn add(&self, row: usize, from: usize, x: &mut [f32]) {
        let (at, step) = self.row(row);
        let at = at.wrapping_add_signed(from.cast_signed() * step);
        match step {
            1 => simd(AddTo(x, &self.data[at..at + x.len()])),
            0 => {
                let m = self.data[at];
                x.iter_mut().for_each(|x| *x += m);
            }
            _ => {
                for (i, x) in x.iter_mut().enumerate() {
                    *x += self.data[at.wrapping_add_signed(i.cast_signed() * step)];
                }
            }
        }
    }

    /// One more than the last of the first `n` keys that a row sees.
    fn extent(&self, row: usize, mut n: usize) -> usize {
        let (at, step) = self.row(row);
        while n > 0
            && self.data[at.wrapping_add_signed((n - 1).cast_signed() * step)] == f32::NEG_INFINITY
        {
            n -= 1;
        }
        n
    }
}

struct AddTo<'a>(&'a mut [f32], &'a [f32]);
impl Job for AddTo<'_> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        for (o, &x) in self.0.iter_mut().zip(self.1) {
            *o += x;
        }
    }
}

/// `x · s`.
struct Scale<'a>(&'a mut [f32], f32);
impl Job for Scale<'_> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        for x in self.0.iter_mut() {
            *x *= self.1;
        }
    }
}

/// The largest element, `−∞` for none. NaNs are passed over, unless there
/// is nothing else than them and `−∞`.
struct Largest<'a>(&'a [f32]);
impl Job for Largest<'_> {
    type Out = f32;
    #[inline(always)]
    fn run(self) -> f32 {
        let up = |a: f32, b: f32| if b > a { b } else { a };
        // Two rows of accumulators, so that they wait less for each other.
        let mut m = [[f32::NEG_INFINITY; 16]; 2];
        let (blocks, rest) = self.0.as_chunks::<32>();
        for b in blocks {
            let (lo, hi) = b.split_at(16);
            for (m, &x) in m[0].iter_mut().zip(lo) {
                *m = up(*m, x);
            }
            for (m, &x) in m[1].iter_mut().zip(hi) {
                *m = up(*m, x);
            }
        }
        let rest = rest.iter().fold(f32::NEG_INFINITY, |m, &x| up(m, x));
        let m = m.as_flattened().iter().fold(rest, |m, &x| up(m, x));
        if m == f32::NEG_INFINITY && self.0.iter().any(|x| x.is_nan()) {
            return f32::NAN;
        }
        m
    }
}

/// `e^x` for `x ≤ 88`, by the polynomial of Cephes, and 0 below the
/// normal numbers.
#[inline(always)]
fn exp(x: f32) -> f32 {
    const SHIFT: f32 = 12_582_912.0; // 1.5·2^23
    let y = if x < -87.336_54 { -87.336_54 } else { x };
    let k = y * std::f32::consts::LOG2_E + SHIFT;
    let scale = f32::from_bits((k.to_bits() << 23).wrapping_add(1.0f32.to_bits()));
    let k = k - SHIFT;
    let r = y - k * 0.693_359_4 + k * 2.121_944_4e-4;
    let mut p = 1.987_569_1e-4;
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        0.5,
        1.0,
        1.0,
    ] {
        p = p * r + c;
    }
    if x < -87.336_54 {
        0.0
    } else {
        p * scale
    }
}

/// Makes each `x` `e^(x − shift)`, and returns their sum.
struct Weights<'a>(&'a mut [f32], f32);
impl Job for Weights<'_> {
    type Out = f64;
    #[inline(always)]
    fn run(self) -> f64 {
        let Self(x, shift) = self;
        let mut sum = [0.0f64; 16];
        let (blocks, rest) = x.as_chunks_mut::<16>();
        for b in blocks {
            for x in b.iter_mut() {
                *x = exp(*x - shift);
            }
            for (s, &x) in sum.iter_mut().zip(&*b) {
                *s += f64::from(x);
            }
        }
        for x in rest {
            *x = exp(*x - shift);
            sum[0] += f64::from(*x);
        }
        sum.iter().sum()
    }
}

/// `p · (d − mean)`.
struct Slope<'a>(&'a mut [f32], &'a [f32], f32);
impl Job for Slope<'_> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        for (p, &d) in self.0.iter_mut().zip(self.1) {
            *p *= d - self.2;
        }
    }
}

fn at(data: &[f32], width: usize, row: usize) -> Mat<'_> {
    Mat {
        off: row * width,
        ..Mat::rows(data, width)
    }
}

/// `out` gets the results, `[b…, h, q, dv]`, and then the logarithms of
/// the sums, `[b…, h, q]`.
pub(super) fn forward(
    a: &Attn,
    s: &Sizes,
    q: &[f32],
    kv: [Kept<'_>; 2],
    mask: Option<Mask<'_>>,
    out: &mut [f32],
) -> Result<()> {
    let rows = s.rows();
    let (o, lse) = out.split_at_mut(s.heads * rows * s.dv);
    let units = rows.div_ceil(ROWS);
    // Where the rows of a unit start.
    let first = |u: usize| u / units * rows + (u % units * ROWS).min(rows);
    let work = rows
        .saturating_mul(s.k)
        .saturating_mul(s.d + s.dv)
        .saturating_mul(s.heads);
    let f = |u: usize, o: &mut [f32], l: &mut [f32]| unit(a, s, q, kv, mask, first(u), o, l);
    let split = work >= 1 << 16 && looma::current_num_threads() > 1;
    share(0..s.heads * units, o, lse, [s.dv, 1], &first, split, &f)
}

/// Runs units on the pool, each with its rows of two outputs.
fn share(
    units: Range<usize>,
    a: &mut [f32],
    b: &mut [f32],
    width: [usize; 2],
    first: &(impl Fn(usize) -> usize + Sync),
    split: bool,
    f: &(impl Fn(usize, &mut [f32], &mut [f32]) -> Result<()> + Sync),
) -> Result<()> {
    if units.len() == 1 {
        return f(units.start, a, b);
    }
    let mid = units.start + units.len() / 2;
    let rows = first(mid) - first(units.start);
    let ((a0, a1), (b0, b1)) = (
        a.split_at_mut(rows * width[0]),
        b.split_at_mut(rows * width[1]),
    );
    let mut left = || share(units.start..mid, a0, b0, width, first, split, f);
    let mut right = || share(mid..units.end, a1, b1, width, first, split, f);
    if split {
        let (l, r) = looma::join(left, right);
        l.and(r)
    } else {
        left().and(right())
    }
}

/// The rows from `row0` on, counted over all problems, that `o` holds.
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn unit(
    a: &Attn,
    s: &Sizes,
    q: &[f32],
    [k, v]: [Kept<'_>; 2],
    mask: Option<Mask<'_>>,
    row0: usize,
    o: &mut [f32],
    lse: &mut [f32],
) -> Result<()> {
    let rows = lse.len();
    let head = row0 / s.rows();
    let local = row0 % s.rows();
    // Keys that no row sees are left out.
    let mut n = (0..rows).map(|r| s.sees(a, local + r)).max().unwrap_or(0);
    if let (Some(m), true) = (mask, rows <= FEW) {
        n = (0..rows).map(|r| m.extent(row0 + r, n)).max().unwrap_or(0);
    }
    let wide = if rows <= FEW { n.max(1) } else { KEYS };
    let q = at(q, s.d, row0);
    let room = if a.half.is_some() {
        wide.min(n) * s.d.max(s.dv)
    } else {
        0
    };
    o.fill(0.0);
    let mut top = [f32::NEG_INFINITY; ROWS];
    let mut sum = [0.0f64; ROWS];
    scratch(&NARROW, rows * wide + room, |w| -> Result<()> {
        let (w, room) = w.split_at_mut(rows * wide);
        for lo in (0..n).step_by(wide) {
            let keys = wide.min(n - lo);
            if (0..rows).all(|r| s.sees(a, local + r) <= lo) {
                continue;
            }
            let k = k.rows(s.d, head * s.k + lo, keys, room);
            gemm(q, k.t(), w, keys, [rows, s.d, keys], false, true)?;
            for (r, x) in w.chunks_exact_mut(keys).enumerate().take(rows) {
                scores(a, s, mask, row0 + r, lo, x);
                let m = max(top[r], simd(Largest(x)));
                if m == f32::NEG_INFINITY {
                    x.fill(0.0);
                    continue;
                }
                let part = simd(Weights(x, m));
                if m != top[r] {
                    let e = (f64::from(top[r]) - f64::from(m)).exp();
                    if sum[r] > 0.0 {
                        simd(Scale(&mut o[r * s.dv..(r + 1) * s.dv], e as f32));
                    }
                    sum[r] *= e;
                    top[r] = m;
                }
                sum[r] += part;
            }
            let v = v.rows(s.dv, head * s.k + lo, keys, room);
            gemm(
                Mat::rows(w, keys),
                v,
                o,
                s.dv,
                [rows, keys, s.dv],
                true,
                true,
            )?;
        }
        Ok(())
    })??;
    for (r, l) in lse.iter_mut().enumerate() {
        let o = &mut o[r * s.dv..(r + 1) * s.dv];
        if sum[r] == 0.0 {
            o.fill(0.0);
            *l = f32::NEG_INFINITY;
        } else {
            simd(Scale(o, (1.0 / sum[r]) as f32));
            *l = (f64::from(top[r]) + sum[r].ln()) as f32;
        }
    }
    Ok(())
}

/// Scales the products of a row with the keys from `lo` on, adds the mask,
/// and hides what causality hides.
fn scores(a: &Attn, s: &Sizes, mask: Option<Mask<'_>>, row: usize, lo: usize, x: &mut [f32]) {
    simd(Scale(x, a.scale));
    if let Some(m) = mask {
        m.add(row, lo, x);
    }
    let seen = s.sees(a, row % s.rows()).saturating_sub(lo).min(x.len());
    x[seen..].fill(f32::NEG_INFINITY);
}

/// `out` gets the gradients of the queries, the keys and the values, from
/// the results `o`, the logarithms `lse` and the gradient `g` of `o`.
pub(super) fn backward(
    a: &Attn,
    s: &Sizes,
    qkv: [&[f32]; 3],
    olg: [&[f32]; 3],
    mask: Option<Mask<'_>>,
    out: &mut [f32],
) -> Result<()> {
    let rows = s.rows();
    let (dq, rest) = out.split_at_mut(s.heads * rows * s.d);
    let (dk, dv) = rest.split_at_mut(s.heads * s.k * s.d);
    let blocks = s.k.div_ceil(KEYS).max(1);
    let parts = PARTS.div_ceil(s.heads.max(1)).min(blocks);
    let per = blocks.div_ceil(parts) * KEYS;
    let first = |u: usize| u / parts * s.k + (u % parts * per).min(s.k);
    let work = rows.saturating_mul(s.k).saturating_mul(2 * (s.d + s.dv));
    let split = work.saturating_mul(s.heads) >= 1 << 16 && looma::current_num_threads() > 1;
    let size = rows * s.d;
    let f = |u: usize, dq: &mut [f32], dk: &mut [f32], dv: &mut [f32]| {
        part(a, s, qkv, olg, mask, first(u), [dq, dk, dv])
    };
    let units = 0..s.heads * parts;
    if parts == 1 {
        return share3(units, [dq, dk, dv], [size, s.d, s.dv], &first, split, &f);
    }
    // Each part has a sum of its own for the queries.
    scratch(&SUMS, s.heads * parts * size, |w| {
        share3(units, [w, dk, dv], [size, s.d, s.dv], &first, split, &f)?;
        let w = &*w;
        crate::ml::par::rows(dq, size, size * parts, |first, blk| {
            for (h, o) in blk.chunks_exact_mut(size).enumerate() {
                let w = &w[(first + h) * parts * size..][..parts * size];
                o.copy_from_slice(&w[..size]);
                for w in w.chunks_exact(size).skip(1) {
                    simd(AddTo(o, w));
                }
            }
        });
        Ok(())
    })?
}

/// [`share`] with a third output, of `width[0]` elements for each unit.
fn share3(
    units: Range<usize>,
    [a, b, c]: [&mut [f32]; 3],
    width: [usize; 3],
    first: &(impl Fn(usize) -> usize + Sync),
    split: bool,
    f: &(impl Fn(usize, &mut [f32], &mut [f32], &mut [f32]) -> Result<()> + Sync),
) -> Result<()> {
    if units.len() <= 1 {
        return if units.is_empty() {
            Ok(())
        } else {
            f(units.start, a, b, c)
        };
    }
    let mid = units.start + units.len() / 2;
    let keys = first(mid) - first(units.start);
    let (a0, a1) = a.split_at_mut((mid - units.start) * width[0]);
    let (b0, b1) = b.split_at_mut(keys * width[1]);
    let (c0, c1) = c.split_at_mut(keys * width[2]);
    let mut left = || share3(units.start..mid, [a0, b0, c0], width, first, split, f);
    let mut right = || share3(mid..units.end, [a1, b1, c1], width, first, split, f);
    if split {
        let (l, r) = looma::join(left, right);
        l.and(r)
    } else {
        left().and(right())
    }
}

/// The gradients of the keys from `key0` on, counted over all problems,
/// that `dk` holds, and their part of the queries' gradient.
#[allow(clippy::cast_possible_truncation)]
fn part(
    a: &Attn,
    s: &Sizes,
    [q, k, v]: [&[f32]; 3],
    [o, lse, g]: [&[f32]; 3],
    mask: Option<Mask<'_>>,
    key0: usize,
    [dq, dk, dv]: [&mut [f32]; 3],
) -> Result<()> {
    dq.fill(0.0);
    dk.fill(0.0);
    dv.fill(0.0);
    let (keys, rows) = (dk.len() / s.d.max(1), s.rows());
    if keys == 0 || rows == 0 {
        return Ok(());
    }
    let (head, lo0) = (key0 / s.k, key0 % s.k);
    scratch(&NARROW, 2 * ROWS * KEYS, |w| -> Result<()> {
        let (w, d) = w.split_at_mut(ROWS * KEYS);
        for r0 in (0..rows).step_by(ROWS) {
            let m = ROWS.min(rows - r0);
            let row0 = head * rows + r0;
            // The part of the softmax's slope that a row's weights share.
            let mut mean = [0.0f32; ROWS];
            for (r, x) in mean.iter_mut().enumerate().take(m) {
                let at = (row0 + r) * s.dv;
                let pairs = o[at..at + s.dv].iter().zip(&g[at..at + s.dv]);
                *x = pairs
                    .map(|(&o, &g)| f64::from(o) * f64::from(g))
                    .sum::<f64>() as f32;
            }
            let last = (0..m).map(|r| s.sees(a, r0 + r)).max().unwrap_or(0);
            let (q, g) = (at(q, s.d, row0), at(g, s.dv, row0));
            for c in (0..keys).step_by(KEYS) {
                let n = KEYS.min(keys - c);
                let lo = lo0 + c;
                if lo >= last {
                    break;
                }
                let k = at(k, s.d, head * s.k + lo);
                let v = at(v, s.dv, head * s.k + lo);
                gemm(q, k.t(), w, n, [m, s.d, n], false, true)?;
                for (r, x) in w.chunks_exact_mut(n).enumerate().take(m) {
                    let l = lse[row0 + r];
                    if l == f32::NEG_INFINITY {
                        x.fill(0.0);
                        continue;
                    }
                    scores(a, s, mask, row0 + r, lo, x);
                    simd(Weights(x, l));
                }
                let (dkc, dvc) = (&mut dk[c * s.d..], &mut dv[c * s.dv..]);
                gemm(Mat::rows(w, n).t(), g, dvc, s.dv, [n, m, s.dv], true, true)?;
                gemm(g, v.t(), d, n, [m, s.dv, n], false, true)?;
                for ((x, d), &mean) in w.chunks_exact_mut(n).zip(d.chunks_exact(n)).zip(&mean[..m])
                {
                    simd(Slope(x, d, mean));
                }
                gemm(Mat::rows(w, n).t(), q, dkc, s.d, [n, m, s.d], true, true)?;
                gemm(
                    Mat::rows(w, n),
                    k,
                    &mut dq[r0 * s.d..],
                    s.d,
                    [m, n, s.d],
                    true,
                    true,
                )?;
            }
        }
        Ok(())
    })??;
    simd(Scale(dq, a.scale));
    simd(Scale(dk, a.scale));
    Ok(())
}

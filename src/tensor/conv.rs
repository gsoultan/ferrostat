//! `f32` convolutions in one to three dimensions, their gradients, and
//! maximum pooling.
//!
//! A convolution is a matrix product of its weights with the windows of
//! its image. The kernels here never store the windows of more than a
//! panel at a time: each panel of the product's right side is copied
//! straight from the image, in cache, and used at once. Windows of 3×3
//! with stride and dilation 1 and enough channels take Winograd's
//! F(2×2, 3×3) instead, with 2.25 times fewer multiplications (Lavin and
//! Gray, 2016).
//!
//! No result depends on the number of threads: where threads add up parts
//! of a sum, the sizes alone say how many parts there are.
//!
//! This is one of the few modules allowed `unsafe`: Winograd's transforms
//! are compiled for the vectors the CPU has, and its threads write
//! disjoint tiles of one output.
#![allow(unsafe_code)]

use super::gemm::{dots, each, kern, pack, tile, with_scratch, Kern, Mat, Out, PACK_A, PACK_B};
use crate::error::{Result, StatError};
use crate::ml::par::block_range;
use looma::prelude::*;
use std::ops::Range;

/// Compiles functions for the vectors the CPU has, picked at run time.
macro_rules! simd {
    ($($(#[$doc:meta])* $v:vis fn $name:ident $(<$s:ident>)? ($($arg:ident: $ty:ty),* $(,)?) $body:block)*) => {$(
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        $v fn $name($($arg: $ty),*) {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn go $(<$s: Simd>)? ($($arg: $ty),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx512($($arg: $ty),*) { simd!(@go go [$($s)?] x86::Avx512, $($arg),*) }
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx2($($arg: $ty),*) { simd!(@go go [$($s)?] x86::Avx2, $($arg),*) }
                if std::arch::is_x86_feature_detected!("avx512f") {
                    // SAFETY: the CPU has the features.
                    return unsafe { avx512($($arg),*) };
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    if std::arch::is_x86_feature_detected!("fma") {
                        // SAFETY: the CPU has the features.
                        return unsafe { avx2($($arg),*) };
                    }
                }
            }
            simd!(@go go [$($s)?] Plain, $($arg),*)
        }
    )*};
    (@go $go:ident [] $s:path, $($arg:ident),*) => { $go($($arg),*) };
    (@go $go:ident [$g:ident] $s:path, $($arg:ident),*) => { $go::<$s>($($arg),*) };
}

mod depth;
#[cfg(target_arch = "x86_64")]
mod pool;
mod winograd;

/// The geometry of a convolution of `n` images of `g` groups of `c`
/// channels into `m` channels per group. Fewer than three spatial
/// dimensions are leading ones of size 1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Conv {
    pub(crate) n: usize,
    pub(crate) g: usize,
    pub(crate) c: usize,
    pub(crate) m: usize,
    /// The window, and its stride, dilation and the padding before the
    /// image.
    pub(crate) k: [usize; 3],
    pub(crate) stride: [usize; 3],
    pub(crate) dil: [usize; 3],
    pub(crate) pad: [usize; 3],
    /// The image and the window positions.
    pub(crate) i: [usize; 3],
    pub(crate) o: [usize; 3],
}

/// What a [`Conv`] computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pass {
    /// The output, of the image and the weights.
    Forward,
    /// The image's gradient, of the output's and the weights.
    Image,
    /// The weights' gradient, of the image and the output's gradient.
    Weights,
    /// The largest element of every window of the image.
    Largest,
    /// The gradient of [`Pass::Largest`], of the image and the output's.
    LargestImage,
}

/// Runs `pass` on `a` and `b` into `out`.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if the lengths do not fit or there is
/// no memory for scratch.
pub(crate) fn run(pass: Pass, cv: &Conv, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    match pass {
        Pass::Forward => forward(cv, a, b, out),
        Pass::Image => image_grad(cv, a, b, out),
        Pass::Weights => weight_grad(cv, a, b, out),
        Pass::Largest => max_pool(cv, a, out),
        Pass::LargestImage => max_pool_grad(cv, a, b, out),
    }
}

const MISFIT: StatError = StatError::InvalidParameter("the sizes of a convolution do not fit");

fn product(d: &[usize]) -> Result<usize> {
    d.iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n <= isize::MAX as usize / 8)
        .ok_or(MISFIT)
}

impl Conv {
    /// Whether a window reaches past the image on any side: before it, or
    /// only after it, as an even stride over an odd window can.
    fn padded(&self) -> bool {
        (0..3).any(|d| {
            let last = self.o[d].saturating_sub(1).saturating_mul(self.stride[d]);
            let reach = (self.k[d].saturating_sub(1)).saturating_mul(self.dil[d]);
            self.pad[d] > 0 || last.saturating_add(reach) >= self.i[d]
        })
    }

    /// The sizes of the image, the weights and the output.
    fn check(&self, x: usize, w: usize, y: usize) -> Result<()> {
        let Self { n, g, c, m, .. } = *self;
        let [k0, k1, k2] = self.k;
        let [i0, i1, i2] = self.i;
        let [o0, o1, o2] = self.o;
        let small = self
            .k
            .iter()
            .chain(&self.stride)
            .chain(&self.dil)
            .chain(&self.pad)
            .all(|&v| v <= i32::MAX as usize);
        if small
            && !self.stride.contains(&0)
            && x == product(&[n, g, c, i0, i1, i2])?
            && w == product(&[g, m, c, k0, k1, k2])?
            && y == product(&[n, g, m, o0, o1, o2])?
        {
            Ok(())
        } else {
            Err(MISFIT)
        }
    }

    /// The elements of a window of one channel.
    fn taps(&self) -> usize {
        self.k.iter().product()
    }

    fn image(&self) -> usize {
        self.i.iter().product()
    }

    fn positions(&self) -> usize {
        self.o.iter().product()
    }

    /// The convolution that computes the gradient with respect to this
    /// one's image, for a stride of 1: of the output's gradient with the
    /// weights reversed.
    fn reversed(&self) -> Option<Self> {
        let mut pad = [0; 3];
        for (d, p) in pad.iter_mut().enumerate() {
            *p = (self.dil[d] * (self.k[d] - 1)).checked_sub(self.pad[d])?;
        }
        (self.stride == [1; 3]).then_some(Self {
            c: self.m,
            m: self.c,
            i: self.o,
            o: self.i,
            pad,
            ..*self
        })
    }

    /// Whether Winograd's algorithm applies and pays: few channels would
    /// leave most of a panel empty.
    fn winograd(&self) -> bool {
        self.k == [1, 3, 3]
            && self.stride == [1; 3]
            && self.dil[1..] == [1, 1]
            && self.pad[0] == 0
            && self.i[0] == 1
            && self.o[0] == 1
            && self.c >= 8
            && self.m >= 8
    }
}

/// Runs of window positions `j0..j0 + n` that are adjacent in the last
/// dimension: calls `f(at, len, position)`.
fn runs(o: &[usize; 3], j0: usize, n: usize, mut f: impl FnMut(usize, usize, [usize; 3])) {
    let (mut p, mut at) = ([j0 / o[2] / o[1], j0 / o[2] % o[1], j0 % o[2]], 0);
    while at < n {
        let len = (o[2] - p[2]).min(n - at);
        f(at, len, p);
        at += len;
        p[2] = 0;
        p[1] += 1;
        if p[1] == o[1] {
            p = [p[0] + 1, 0, 0];
        }
    }
}

/// Where the element that window offset `k` reads at position `o` lies
/// along dimension `d`, if inside the image or not.
#[inline]
fn reach(cv: &Conv, d: usize, o: usize, k: usize) -> isize {
    (o * cv.stride[d] + k * cv.dil[d]).cast_signed() - cv.pad[d].cast_signed()
}

/// The positions, of `len` from `from` in steps of `s`, below `size` and
/// not negative.
#[inline]
fn inside(from: isize, s: usize, len: usize, size: usize) -> Range<usize> {
    let lo = if from >= 0 {
        0
    } else {
        from.unsigned_abs().div_ceil(s)
    };
    let hi = (size.cast_signed() - from)
        .max(0)
        .unsigned_abs()
        .div_ceil(s);
    let hi = hi.min(len);
    lo.min(hi)..hi
}

/// Visits the image elements under window elements `rows` (channel by
/// channel) at positions `j0..j0 + n`: calls `f(row, at, src, len, step)`
/// for each run of them, whose places are `at..at + len` in the row and
/// `src`, `src + step`, … in an image of all channels.
#[inline]
fn visit(
    cv: &Conv,
    rows: Range<usize>,
    j0: usize,
    n: usize,
    mut f: impl FnMut(usize, usize, usize, usize, usize),
) {
    let (taps, plane) = (cv.taps(), cv.image());
    let s = cv.stride[2];
    runs(&cv.o, j0, n, |at, len, p| {
        for r in rows.clone() {
            let (c, t) = (r / taps, r % taps);
            let k = [t / cv.k[2] / cv.k[1], t / cv.k[2] % cv.k[1], t % cv.k[2]];
            let (d, h) = (reach(cv, 0, p[0], k[0]), reach(cv, 1, p[1], k[1]));
            if d < 0 || h < 0 || d.unsigned_abs() >= cv.i[0] || h.unsigned_abs() >= cv.i[1] {
                continue;
            }
            let w = reach(cv, 2, p[2], k[2]);
            let i = inside(w, s, len, cv.i[2]);
            if i.is_empty() {
                continue;
            }
            let line = c * plane + (d.unsigned_abs() * cv.i[1] + h.unsigned_abs()) * cv.i[2];
            let src = line + w.wrapping_add_unsigned(i.start * s).unsigned_abs();
            f(r - rows.start, at + i.start, src, i.len(), s);
        }
    });
}

/// The windows of `n·g·c` planes, `[…, i]`, as `[…, k, o]`, with `fill` in
/// the padding. `m` must be 1.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if the lengths do not fit.
pub(crate) fn unfold(cv: &Conv, x: &[f32], fill: f32, out: &mut [f32]) -> Result<()> {
    let (plane, whole) = planes(cv, x.len(), out.len())?;
    if out.is_empty() {
        return Ok(());
    }
    let oo = cv.positions();
    let one = |(u, dst): (usize, &mut [f32])| {
        if cv.padded() {
            dst.fill(fill);
        }
        let x = &x[u * plane..][..plane];
        visit(cv, 0..cv.taps(), 0, oo, |r, at, src, len, step| {
            let d = &mut dst[r * oo + at..][..len];
            for (d, &s) in d.iter_mut().zip(x[src..].iter().step_by(step)) {
                *d = s;
            }
        });
    };
    share(out, whole, whole, one);
    Ok(())
}

/// The adjoint of [`unfold`]: adds up `[…, k, o]` into `[…, i]`.
///
/// # Errors
///
/// As [`unfold`].
pub(crate) fn fold(cv: &Conv, w: &[f32], out: &mut [f32]) -> Result<()> {
    let (plane, whole) = planes(cv, out.len(), w.len())?;
    if out.is_empty() {
        return Ok(());
    }
    let oo = cv.positions();
    share(out, plane, whole, |(u, dst)| {
        dst.fill(0.0);
        if whole == 0 {
            return;
        }
        let w = &w[u * whole..][..whole];
        visit(cv, 0..cv.taps(), 0, oo, |r, at, to, len, step| {
            let s = &w[r * oo + at..][..len];
            for (d, &s) in dst[to..].iter_mut().step_by(step).zip(s) {
                *d += s;
            }
        });
    });
    Ok(())
}

/// The sizes of a plane and of its windows, for `n·g·c` of each.
fn planes(cv: &Conv, x: usize, w: usize) -> Result<(usize, usize)> {
    let all = Conv {
        g: 1,
        c: 1,
        m: 1,
        n: product(&[cv.n, cv.g, cv.c])?,
        ..*cv
    };
    let taps = product(&cv.k)?;
    let oo = product(&cv.o)?;
    let windows = product(&[taps, oo])?;
    all.check(x, taps, product(&[all.n, oo])?)?;
    if w != product(&[all.n, windows])? {
        return Err(MISFIT);
    }
    Ok((cv.image(), windows))
}

/// Calls `f` on every `size` elements of `out`, in parallel if there is
/// enough to do, `work` per part.
fn share(out: &mut [f32], size: usize, work: usize, f: impl Fn((usize, &mut [f32])) + Sync) {
    if (out.len() / size).saturating_mul(work) >= 1 << 15 {
        // Small parts go to a thread several at a time.
        let some = (1 << 13) / work.max(1) + 1;
        let f = &f;
        out.par_chunks_mut(some * size)
            .enumerate()
            .for_each(|(i, o)| {
                let parts = o.chunks_mut(size).enumerate();
                parts.for_each(|(k, o)| f((i * some + k, o)));
            });
    } else {
        out.chunks_mut(size).enumerate().for_each(f);
    }
}

/// A key that orders as the floats do: a NaN above all, and both zeros
/// equal.
#[inline(always)]
fn key(x: f32) -> i32 {
    let b = x.to_bits().cast_signed();
    let b = if b == i32::MIN { 0 } else { b };
    // Of either sign: the NaN that processors make is negative.
    let b = if x.is_nan() { b & i32::MAX } else { b };
    b ^ ((b >> 31) & i32::MAX)
}

/// Undoes [`key`].
#[inline(always)]
fn unkey(k: i32) -> f32 {
    f32::from_bits((k ^ ((k >> 31) & i32::MAX)).cast_unsigned())
}

simd! {
    /// Raises the keys `best` to those of `x[from]`, `x[from + step]`, …
    fn raise(best: &mut [f32], x: &[f32], step: usize) {
        let put = |b: &mut f32, x: f32| {
            let (k, x) = (b.to_bits().cast_signed(), key(x));
            *b = f32::from_bits(if x > k { x } else { k }.cast_unsigned());
        };
        match step {
            1 => best.iter_mut().zip(x).for_each(|(b, &x)| put(b, x)),
            2 => best.iter_mut().zip(x.chunks(2)).for_each(|(b, x)| put(b, x[0])),
            _ => best.iter_mut().zip(x.iter().step_by(step)).for_each(|(b, &x)| put(b, x)),
        }
    }

    /// [`raise`], keeping in `arg` where each came from: `x[0]` is at
    /// `from`.
    fn raise_arg(best: &mut [f32], arg: &mut [f32], x: &[f32], step: usize, from: usize) {
        for (i, (b, a)) in best.iter_mut().zip(arg.iter_mut()).enumerate() {
            let (k, x) = (b.to_bits().cast_signed(), key(x[i * step]));
            let more = x > k;
            *b = f32::from_bits(if more { x } else { k }.cast_unsigned());
            *a = f32::from_bits(if more { (from + i * step) as u32 } else { a.to_bits() });
        }
    }
}

/// Whether the windows are the 2×2 squares side by side.
fn squares(cv: &Conv) -> bool {
    cv.i[0] == 1
        && cv.k == [1, 2, 2]
        && cv.stride[1..] == [2, 2]
        && cv.dil[1..] == [1, 1]
        && cv.pad == [0; 3]
        && cv.o == [1, cv.i[1] / 2, cv.i[2] / 2]
}

/// Squares side by side that are done at once.
const SQUARES: usize = 8;

/// The first `N` elements of `x`, with zeros past its end.
#[inline(always)]
fn front<const N: usize>(x: &[f32]) -> [f32; N] {
    if let Some(x) = x.first_chunk() {
        return *x;
    }
    let mut o = [0.0; N];
    o.iter_mut().zip(x).for_each(|(o, &x)| *o = x);
    o
}

/// Writes `v` to `o`, as far as that goes.
#[inline(always)]
fn put<const N: usize>(o: &mut [f32], v: [f32; N]) {
    if let Some(o) = o.first_chunk_mut() {
        *o = v;
        return;
    }
    o.iter_mut().zip(v).for_each(|(o, v)| *o = v);
}

simd! {
    /// The largest of each 2×2 square of the rows of `w` in `x`, `ow` of
    /// them side by side.
    fn square_max(x: &[f32], w: usize, ow: usize, out: &mut [f32]) {
        for (x, out) in x.chunks_exact(2 * w).zip(out.chunks_exact_mut(ow)) {
            let (a, b) = x.split_at(w);
            for (i, o) in out.chunks_mut(SQUARES).enumerate() {
                let at = i * 2 * SQUARES;
                let a: [f32; 2 * SQUARES] = front(&a[at..]);
                let b: [f32; 2 * SQUARES] = front(&b[at..]);
                let k: [i32; 2 * SQUARES] = std::array::from_fn(|i| key(a[i]).max(key(b[i])));
                let v: [f32; SQUARES] = std::array::from_fn(|i| unkey(k[2 * i].max(k[2 * i + 1])));
                put(o, v);
            }
        }
    }

    /// Gives the first largest of each square its `d`, and the rest 0.
    fn square_grad(x: &[f32], w: usize, ow: usize, d: &[f32], out: &mut [f32]) {
        const N: usize = 2 * SQUARES;
        for ((x, d), out) in x
            .chunks_exact(2 * w)
            .zip(d.chunks_exact(ow))
            .zip(out.chunks_exact_mut(2 * w))
        {
            let (a, b) = x.split_at(w);
            let (oa, ob) = out.split_at_mut(w);
            for (i, d) in d.chunks(SQUARES).enumerate() {
                let (at, end) = (i * N, i * N + 2 * d.len());
                let (a, b): ([f32; N], [f32; N]) = (front(&a[at..end]), front(&b[at..end]));
                let d: [f32; SQUARES] = front(d);
                let (a, b) = (a.map(key), b.map(key));
                // Each with its neighbour in the square: `i ^ 1`.
                let na: [i32; N] = std::array::from_fn(|i| a[i ^ 1]);
                let nb: [i32; N] = std::array::from_fn(|i| b[i ^ 1]);
                let d: [f32; N] = std::array::from_fn(|i| 0.0 + d[i / 2]);
                let give = |yes: bool, d: f32| if yes { d } else { 0.0 };
                // The right one of a pair must be larger than the left.
                let left: [bool; N] = std::array::from_fn(|i| i & 1 == 0);
                let va: [f32; N] = std::array::from_fn(|i| {
                    let (p, q) = (a[i].max(na[i]), b[i].max(nb[i]));
                    give((p >= q) & ((a[i] > na[i]) | (a[i] == na[i]) & left[i]), d[i])
                });
                let vb: [f32; N] = std::array::from_fn(|i| {
                    let (p, q) = (a[i].max(na[i]), b[i].max(nb[i]));
                    give((q > p) & ((b[i] > nb[i]) | (b[i] == nb[i]) & left[i]), d[i])
                });
                put(&mut oa[at..end], va);
                put(&mut ob[at..end], vb);
            }
            oa[2 * ow..].fill(0.0);
            ob[2 * ow..].fill(0.0);
        }
    }
}

/// The largest element of every window of the planes, `[…, o]`. The
/// padding holds none; a NaN wins.
///
/// # Errors
///
/// As [`unfold`].
pub(crate) fn max_pool(cv: &Conv, x: &[f32], out: &mut [f32]) -> Result<()> {
    let oo = cv.positions();
    let (plane, whole) = planes(cv, x.len(), out.len().saturating_mul(cv.taps()))?;
    if out.is_empty() {
        return Ok(());
    }
    if squares(cv) {
        share(out, oo, whole, |(u, o)| {
            let x = &x[u * plane..][..plane];
            #[cfg(target_arch = "x86_64")]
            if pool::max(x, [cv.o[1], cv.i[2], cv.o[2]], o) {
                return;
            }
            square_max(x, cv.i[2], cv.o[2], o);
        });
        return Ok(());
    }
    share(out, oo, whole, |(u, best)| {
        best.fill(f32::from_bits(1 << 31)); // the least key
        let x = &x[u * plane..][..plane];
        visit(cv, 0..cv.taps(), 0, oo, |_, at, src, len, step| {
            raise(
                &mut best[at..at + len],
                &x[src..src + (len - 1) * step + 1],
                step,
            );
        });
        for b in best {
            let k = b.to_bits().cast_signed();
            *b = unkey(k.max(key(f32::NEG_INFINITY)));
        }
    });
    Ok(())
}

/// Finds the first largest element of every window of plane `x`: `arg`
/// gets its place in the plane as integer bits.
fn largest(cv: &Conv, x: &[f32], best: &mut [f32], arg: &mut [f32]) {
    best.fill(f32::from_bits(1 << 31));
    arg.fill(0.0);
    visit(cv, 0..cv.taps(), 0, arg.len(), |_, at, src, len, step| {
        raise_arg(
            &mut best[at..at + len],
            &mut arg[at..at + len],
            &x[src..src + (len - 1) * step + 1],
            step,
            src,
        );
    });
}

/// Where the first largest element of every window lies in its plane, as
/// integers.
///
/// # Errors
///
/// As [`max_pool`], and if a plane is too large for 32-bit places.
pub(crate) fn pool_places(cv: &Conv, x: &[f32], out: &mut [f32]) -> Result<()> {
    let oo = cv.positions();
    let (plane, whole) = planes(cv, x.len(), out.len().saturating_mul(cv.taps()))?;
    if plane > i32::MAX as usize {
        return Err(MISFIT);
    }
    if out.is_empty() {
        return Ok(());
    }
    let failed = Failed::default();
    share(out, oo, whole, |(u, arg)| {
        failed.note(with_scratch(&PACK_B, oo, |best| {
            largest(cv, &x[u * plane..][..plane], best, arg);
        }));
    });
    failed.done()
}

/// The gradient of [`max_pool`] with respect to `x`, given that of its
/// result: each window's goes to its first largest element.
///
/// # Errors
///
/// As [`pool_places`].
pub(crate) fn max_pool_grad(cv: &Conv, x: &[f32], dy: &[f32], out: &mut [f32]) -> Result<()> {
    let oo = cv.positions();
    let (plane, whole) = planes(cv, x.len(), dy.len().saturating_mul(cv.taps()))?;
    if plane > i32::MAX as usize || out.len() != x.len() {
        return Err(MISFIT);
    }
    if out.is_empty() {
        return Ok(());
    }
    if squares(cv) {
        share(out, plane, whole, |(u, o)| {
            let (w, ow) = (cv.i[2], cv.o[2]);
            let (x, d) = (&x[u * plane..][..plane], &dy[u * oo..][..oo]);
            o[cv.o[1] * 2 * w..].fill(0.0);
            #[cfg(target_arch = "x86_64")]
            if pool::grad(x, [cv.o[1], w, ow], d, o) {
                return;
            }
            square_grad(x, w, ow, d, o);
        });
        return Ok(());
    }
    let failed = Failed::default();
    share(out, plane, whole, |(u, dst)| {
        dst.fill(0.0);
        failed.note(with_scratch(&PACK_B, 2 * oo, |s| {
            let (best, arg) = s.split_at_mut(oo);
            largest(cv, &x[u * plane..][..plane], best, arg);
            for (a, &d) in arg.iter().zip(&dy[u * oo..]) {
                dst[a.to_bits() as usize] += d;
            }
        }));
    });
    failed.done()
}

/// Copies windows: element `(r, j)` of the product's right side to
/// `dst[r·width + j]`, zero in the padding and past column `n`.
fn windows(
    cv: &Conv,
    img: &[f32],
    rows: Range<usize>,
    j0: usize,
    n: usize,
    width: usize,
    dst: &mut [f32],
) {
    if n < width || cv.padded() {
        dst[..rows.len() * width].fill(0.0);
    }
    visit(cv, rows, j0, n, |r, at, src, len, step| {
        let d = &mut dst[r * width + at..][..len];
        if step == 1 {
            let s = &img[src..src + len];
            if let (Ok(d), Ok(s)) = (
                <&mut [f32; 32]>::try_from(&mut *d),
                <&[f32; 32]>::try_from(s),
            ) {
                *d = *s;
            } else if len < 16 {
                for (d, &s) in d.iter_mut().zip(s) {
                    *d = s;
                }
            } else {
                d.copy_from_slice(s);
            }
        } else {
            for (d, &s) in d.iter_mut().zip(img[src..].iter().step_by(step)) {
                *d = s;
            }
        }
    });
}

/// The error of a task that found no memory.
#[derive(Default)]
struct Failed(std::sync::atomic::AtomicBool);

impl Failed {
    fn note<T>(&self, r: Result<T>) {
        if r.is_err() {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    fn done(self) -> Result<()> {
        if self.0.into_inner() {
            Err(StatError::InvalidParameter("out of memory"))
        } else {
            Ok(())
        }
    }
}

/// Multiply-adds worth a task of their own.
const TASK: usize = 1 << 17;

/// The tasks that `work` multiply-adds are worth: one, or enough to share
/// evenly between the threads.
fn tasks(work: usize) -> usize {
    let threads = looma::current_num_threads();
    if threads <= 1 {
        return 1;
    }
    (threads * 4).min(work / TASK).max(1)
}

/// `out[n, g, m, o] = Σ w[g, m, c, k] · x[n, g, c, o·stride + k·dil − pad]`.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if the lengths do not fit or there is
/// no memory for the panels.
pub(crate) fn forward(cv: &Conv, x: &[f32], w: &[f32], out: &mut [f32]) -> Result<()> {
    cv.check(x.len(), w.len(), out.len())?;
    convolve(cv, x, w, false, out)
}

/// The gradient with respect to the image, `[n, g, c, i]`, of a
/// convolution whose output has the gradient `dy`.
///
/// # Errors
///
/// As [`forward`].
pub(crate) fn image_grad(cv: &Conv, dy: &[f32], w: &[f32], out: &mut [f32]) -> Result<()> {
    cv.check(out.len(), w.len(), dy.len())?;
    if out.is_empty() {
        return Ok(());
    }
    if dy.is_empty() || w.is_empty() {
        out.fill(0.0);
        return Ok(());
    }
    match cv.reversed() {
        Some(r) => convolve(&r, dy, w, true, out),
        None => spread(cv, dy, w, out),
    }
}

/// [`forward`], or with `flip` for weights stored `[g, c, m, k]`, their
/// windows reversed.
fn convolve(cv: &Conv, x: &[f32], w: &[f32], flip: bool, out: &mut [f32]) -> Result<()> {
    if out.is_empty() {
        return Ok(());
    }
    if x.is_empty() || w.is_empty() {
        out.fill(0.0);
        return Ok(());
    }
    if cv.winograd() {
        return winograd::forward(kern(), cv, x, w, flip, out);
    }
    if let Some(f) = depth::Frame::of(cv) {
        return depth::forward(cv, &f, x, w, flip, out);
    }
    let g = kern();
    let (taps, oo) = (cv.taps(), cv.positions());
    let ck = cv.c * taps;
    let (panels, size) = (cv.m.div_ceil(g.mr), g.mr * ck);
    let failed = Failed::default();
    with_scratch(&PACK_A, cv.g * panels * size, |wp| {
        // The weights as panels of `mr` output channels.
        let one = |(q, dst): (usize, &mut [f32])| {
            let (grp, m0) = (q / panels, q % panels * g.mr);
            let m = g.mr.min(cv.m - m0);
            if flip {
                dst.fill(0.0);
                for (p, step) in dst.chunks_exact_mut(g.mr).enumerate() {
                    let (c, k) = (p / taps, taps - 1 - p % taps);
                    let from = ((grp * cv.c + c) * cv.m + m0) * taps + k;
                    for (d, &s) in step.iter_mut().zip(w[from..].iter().step_by(taps)).take(m) {
                        *d = s;
                    }
                }
            } else {
                let a = Mat {
                    off: (grp * cv.m + m0) * ck,
                    ..Mat::rows(w, ck)
                };
                pack(dst, a, m, ck, g.mr);
            }
        };
        if w.len() >= 1 << 14 {
            wp.par_chunks_mut(size).enumerate().for_each(one);
        } else {
            wp.chunks_mut(size).enumerate().for_each(one);
        }
        let wp: &[f32] = wp;
        // Images and groups, and then blocks of output channels if there
        // are too few of those.
        let units = cv.n * cv.g;
        let work = units.saturating_mul(cv.m).saturating_mul(ck * oo);
        let blocks = tasks(work).div_ceil(units).min(panels);
        let step = panels.div_ceil(blocks);
        let img = cv.c * cv.image();
        let task = |u: usize, p0: usize, dst: &mut [f32]| {
            let x = &x[u * img..][..img];
            let grp = &wp[u % cv.g * panels * size..][..panels * size];
            let rows = dst.len() / oo;
            failed.note(with_scratch(&PACK_B, g.nr * g.kc.min(ck), |bp| {
                for j0 in (0..oo).step_by(g.nr) {
                    let n = g.nr.min(oo - j0);
                    for k0 in (0..ck).step_by(g.kc) {
                        let kc = g.kc.min(ck - k0);
                        windows(cv, x, k0..k0 + kc, j0, n, g.nr, bp);
                        for (p, c) in dst.chunks_mut(g.mr * oo).enumerate() {
                            let a = &grp[(p0 + p) * size + k0 * g.mr..];
                            let m = g.mr.min(rows - p * g.mr);
                            tile(g, a, bp, kc, &mut c[j0..], oo, [m, n], k0 > 0);
                        }
                    }
                }
            }));
        };
        let whole = cv.m * oo;
        if tasks(work) == 1 {
            for (u, dst) in out.chunks_exact_mut(whole).enumerate() {
                task(u, 0, dst);
            }
        } else if blocks == 1 {
            out.par_chunks_mut(whole)
                .enumerate()
                .for_each(|(u, dst)| task(u, 0, dst));
        } else {
            for (u, dst) in out.chunks_exact_mut(whole).enumerate() {
                dst.par_chunks_mut(step * g.mr * oo)
                    .enumerate()
                    .for_each(|(b, dst)| task(u, b * step, dst));
            }
        }
    })?;
    failed.done()
}

/// [`image_grad`] for any stride: products of the transposed weights with
/// the output's gradient, added up where windows overlap.
fn spread(cv: &Conv, dy: &[f32], w: &[f32], out: &mut [f32]) -> Result<()> {
    if let Some(f) = depth::Frame::of(cv) {
        return depth::image_grad(cv, &f, dy, w, out);
    }
    let g = kern();
    let (taps, oo, plane) = (cv.taps(), cv.positions(), cv.image());
    let ck = cv.c * taps;
    let units = cv.n * cv.g;
    let work = units.saturating_mul(cv.m).saturating_mul(ck * oo);
    // Images and groups, and then blocks of the image's channels.
    let blocks = tasks(work).div_ceil(units).min(cv.c);
    let step = cv.c.div_ceil(blocks);
    let failed = Failed::default();
    let task = |u: usize, c0: usize, dst: &mut [f32]| {
        let dy = &dy[u * cv.m * oo..][..cv.m * oo];
        let grp = u % cv.g;
        let rows = dst.len() / plane * taps;
        let panels = rows.div_ceil(g.mr);
        dst.fill(0.0);
        let kc = g.kc.min(cv.m);
        let (na, nb, nt) = (panels * g.mr * kc, g.nr * kc, panels * g.mr * g.nr);
        let blk = 8.min(oo.div_ceil(g.nr));
        failed.note(with_scratch(&PACK_B, na + (nb + nt) * blk, |s| {
            let (ap, s) = s.split_at_mut(na);
            let (bp, t) = s.split_at_mut(nb * blk);
            for j0 in (0..oo).step_by(g.nr * blk) {
                let cols = (g.nr * blk).min(oo - j0);
                for m0 in (0..cv.m).step_by(g.kc) {
                    let kc = g.kc.min(cv.m - m0);
                    let b = Mat {
                        off: m0 * oo + j0,
                        ..Mat::rows(dy, oo)
                    };
                    pack(bp, b.t(), cols, kc, g.nr);
                    if j0 == 0 || cv.m > g.kc {
                        let a = Mat {
                            off: (grp * cv.m + m0) * ck + c0 * taps,
                            ..Mat::rows(w, ck)
                        };
                        pack(ap, a.t(), rows, kc, g.mr);
                    }
                    for (q, t) in t.chunks_mut(nt).enumerate().take(cols.div_ceil(g.nr)) {
                        for (p, c) in t.chunks_mut(g.mr * g.nr).enumerate() {
                            let (a, b) = (&ap[p * g.mr * kc..], &bp[q * g.nr * kc..]);
                            tile(g, a, b, kc, c, g.nr, [g.mr, g.nr], m0 > 0);
                        }
                    }
                }
                for (q, t) in t.chunks(nt).enumerate().take(cols.div_ceil(g.nr)) {
                    let j = j0 + q * g.nr;
                    visit(cv, 0..rows, j, g.nr.min(oo - j), |r, at, to, len, step| {
                        let s = &t[r * g.nr + at..][..len];
                        if step == 1 {
                            for (d, &s) in dst[to..to + len].iter_mut().zip(s) {
                                *d += s;
                            }
                        } else {
                            for (d, &s) in dst[to..].iter_mut().step_by(step).zip(s) {
                                *d += s;
                            }
                        }
                    });
                }
            }
        }));
    };
    let whole = cv.c * plane;
    if tasks(work) == 1 {
        for (u, dst) in out.chunks_exact_mut(whole).enumerate() {
            task(u, 0, dst);
        }
    } else if blocks == 1 {
        out.par_chunks_mut(whole)
            .enumerate()
            .for_each(|(u, dst)| task(u, 0, dst));
    } else {
        for (u, dst) in out.chunks_exact_mut(whole).enumerate() {
            dst.par_chunks_mut(step * plane)
                .enumerate()
                .for_each(|(b, dst)| task(u, b * step, dst));
        }
    }
    failed.done()
}

/// The most parts a weight gradient is summed in, and the most elements
/// they hold together.
const PARTS: usize = 16;
const PARTS_SIZE: usize = 1 << 23;

/// How many parts to sum a weight gradient of `n` images in, where each
/// part takes `size` elements.
fn parts(cv: &Conv, size: usize) -> usize {
    let work = (cv.n * cv.g * cv.m * cv.c * cv.taps()).saturating_mul(cv.positions());
    PARTS
        .min(cv.n)
        .min(work >> 21)
        .min(PARTS_SIZE / size.max(1))
        .max(1)
}

/// The gradient with respect to the weights, `[g, m, c, k]`, of a
/// convolution whose output has the gradient `dy`.
///
/// # Errors
///
/// As [`forward`].
pub(crate) fn weight_grad(cv: &Conv, x: &[f32], dy: &[f32], out: &mut [f32]) -> Result<()> {
    cv.check(x.len(), out.len(), dy.len())?;
    if out.is_empty() {
        return Ok(());
    }
    if x.is_empty() || dy.is_empty() {
        out.fill(0.0);
        return Ok(());
    }
    if cv.winograd() {
        return winograd::weight_grad(kern(), cv, x, dy, out);
    }
    if let Some(f) = depth::Frame::of(cv) {
        return depth::weight_grad(cv, &f, x, dy, out);
    }
    let g = kern();
    let (oo, ck, img) = (cv.positions(), cv.c * cv.taps(), cv.c * cv.image());
    if 2 * ck < g.nr && oo >= NARROW {
        return narrow_weight_grad(cv, x, dy, out);
    }
    let (mp, jp) = (cv.m.div_ceil(g.mr), ck.div_ceil(g.nr));
    // Sums as tiles of `mr` output channels by `nr` window elements, those
    // of a panel of window elements together.
    let (cell, line) = (g.mr * g.nr, mp * g.mr * g.nr);
    let size = cv.g * jp * line;
    let parts = parts(cv, size);
    let work = (cv.n * cv.g * cv.m * ck).saturating_mul(oo);
    let split = tasks(work).div_ceil(parts).min(cv.g * jp);
    let step = (cv.g * jp).div_ceil(split);
    let failed = Failed::default();
    with_scratch(&PACK_A, parts * size, |sums| {
        let task = |part: usize, q0: usize, acc: &mut [f32]| {
            let items = block_range(part, cv.n, parts);
            let kc = g.kc.min(oo);
            let (na, nb) = (mp * g.mr * kc, g.nr * kc);
            failed.note(with_scratch(&PACK_B, na + 2 * nb, |s| {
                let (ap, s) = s.split_at_mut(na);
                let (bp, t) = s.split_at_mut(nb);
                let first = items.start;
                for n in items {
                    for j0 in (0..oo).step_by(g.kc) {
                        let kc = g.kc.min(oo - j0);
                        let mut packed = usize::MAX;
                        for (q, acc) in acc.chunks_mut(line).enumerate() {
                            let (grp, q) = ((q0 + q) / jp, (q0 + q) % jp);
                            let u = n * cv.g + grp;
                            if packed != grp {
                                let a = Mat {
                                    off: u * cv.m * oo + j0,
                                    ..Mat::rows(dy, oo)
                                };
                                pack(ap, a, cv.m, kc, g.mr);
                                packed = grp;
                            }
                            let r = q * g.nr..ck.min((q + 1) * g.nr);
                            let rows = r.len();
                            windows(cv, &x[u * img..][..img], r, j0, kc, kc, t);
                            pack(bp, Mat::rows(t, kc), rows, kc, g.nr);
                            for (a, c) in ap.chunks(g.mr * kc).zip(acc.chunks_mut(cell)) {
                                let acc = n > first || j0 > 0;
                                tile(g, a, bp, kc, c, g.nr, [g.mr, g.nr], acc);
                            }
                        }
                    }
                }
            }));
        };
        split_parts(sums, size, line, step, parts * split > 1, &task);
        add_parts(sums, size);
        let sums: &[f32] = sums;
        out.par_chunks_mut(ck).enumerate().for_each(|(r, row)| {
            let (grp, m) = (r / cv.m, r % cv.m);
            for (q, row) in row.chunks_mut(g.nr).enumerate() {
                let at = (grp * jp + q) * line + m * g.nr;
                row.copy_from_slice(&sums[at..at + row.len()]);
            }
        });
    })?;
    failed.done()
}

/// The fewest window positions worth dot products over them.
const NARROW: usize = 32;
/// Positions a dot product covers at a time, to stay in cache.
const REACH: usize = 1 << 11;

/// [`weight_grad`] for windows of few elements, which would leave most of a
/// panel empty: dot products of the gradient's rows, as they lie, with rows
/// of the windows.
fn narrow_weight_grad(cv: &Conv, x: &[f32], dy: &[f32], out: &mut [f32]) -> Result<()> {
    let (oo, ck, img) = (cv.positions(), cv.c * cv.taps(), cv.c * cv.image());
    let line = cv.m * ck;
    let size = cv.g * line;
    let parts = parts(cv, size);
    let work = (cv.n * size).saturating_mul(oo);
    let split = tasks(work).div_ceil(parts).min(cv.g);
    let step = cv.g.div_ceil(split);
    let failed = Failed::default();
    with_scratch(&PACK_A, parts * size, |sums| {
        let task = |part: usize, g0: usize, acc: &mut [f32]| {
            acc.fill(0.0);
            let width = oo.min(REACH);
            failed.note(with_scratch(&PACK_B, ck * width, |t| {
                for n in block_range(part, cv.n, parts) {
                    for (grp, acc) in acc.chunks_mut(line).enumerate() {
                        let u = n * cv.g + g0 + grp;
                        for j0 in (0..oo).step_by(REACH) {
                            let len = REACH.min(oo - j0);
                            windows(cv, &x[u * img..][..img], 0..ck, j0, len, len, t);
                            for (m, row) in acc.chunks_mut(ck).enumerate() {
                                let d = &dy[(u * cv.m + m) * oo + j0..][..len];
                                for (q, row) in row.chunks_mut(4).enumerate() {
                                    let y = [0, 1, 2, 3].map(|i| {
                                        let r = 4 * q + i.min(row.len() - 1);
                                        &t[r * len..][..len]
                                    });
                                    for (o, v) in row.iter_mut().zip(dots(d, y, 0)) {
                                        *o += v;
                                    }
                                }
                            }
                        }
                    }
                }
            }));
        };
        split_parts(sums, size, line, step, parts * split > 1, &task);
        add_parts(sums, size);
        out.copy_from_slice(&sums[..size]);
    })?;
    failed.done()
}

/// Calls `f(part, first line, lines)` for blocks of `step` of the lines,
/// `line` elements each, of every part.
fn split_parts(
    sums: &mut [f32],
    size: usize,
    line: usize,
    step: usize,
    parallel: bool,
    f: &(impl Fn(usize, usize, &mut [f32]) + Sync),
) {
    if parallel {
        sums.par_chunks_mut(size).enumerate().for_each(|(p, s)| {
            s.par_chunks_mut(step * line)
                .enumerate()
                .for_each(|(b, s)| f(p, b * step, s));
        });
    } else {
        for (p, s) in sums.chunks_mut(size).enumerate() {
            f(p, 0, s);
        }
    }
}

/// Adds the parts after the first, in order, to the first.
fn add_parts(sums: &mut [f32], size: usize) {
    let (first, rest) = sums.split_at_mut(size);
    if rest.is_empty() {
        return;
    }
    let rest: &[f32] = rest;
    first
        .par_chunks_mut(1 << 13)
        .enumerate()
        .for_each(|(b, d)| {
            for part in rest.chunks_exact(size) {
                for (d, &s) in d.iter_mut().zip(&part[b << 13..]) {
                    *d += s;
                }
            }
        });
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::random::Rng;

    /// Calls `f(x, w, y)` with the places of every product of the
    /// definition.
    fn define(cv: &Conv, mut f: impl FnMut(usize, usize, usize)) {
        let (taps, plane, oo) = (cv.taps(), cv.image(), cv.positions());
        for u in 0..cv.n * cv.g {
            for m in 0..cv.m {
                for o in 0..oo {
                    let p = [o / cv.o[2] / cv.o[1], o / cv.o[2] % cv.o[1], o % cv.o[2]];
                    for c in 0..cv.c {
                        for t in 0..taps {
                            let k = [t / cv.k[2] / cv.k[1], t / cv.k[2] % cv.k[1], t % cv.k[2]];
                            let i: [isize; 3] = std::array::from_fn(|d| reach(cv, d, p[d], k[d]));
                            if (0..3).any(|d| i[d] < 0 || i[d] >= cv.i[d].cast_signed()) {
                                continue;
                            }
                            let i = i.map(isize::unsigned_abs);
                            f(
                                (u * cv.c + c) * plane + (i[0] * cv.i[1] + i[1]) * cv.i[2] + i[2],
                                ((u % cv.g * cv.m + m) * cv.c + c) * taps + t,
                                (u * cv.m + m) * oo + o,
                            );
                        }
                    }
                }
            }
        }
    }

    fn check(cv: &Conv, rng: &mut Rng) {
        // Small integers: every sum, Winograd's too, is exact.
        let mut ints = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| (rng.next_u64() % 9) as f32 - 4.0)
                .collect()
        };
        let x = ints(cv.n * cv.g * cv.c * cv.image());
        let w = ints(cv.g * cv.m * cv.c * cv.taps());
        let dy = ints(cv.n * cv.g * cv.m * cv.positions());
        let (mut y0, mut x0, mut w0) = (
            vec![0.0f32; dy.len()],
            vec![0.0f32; x.len()],
            vec![0.0f32; w.len()],
        );
        define(cv, |i, k, o| {
            y0[o] += x[i] * w[k];
            x0[i] += dy[o] * w[k];
            w0[k] += dy[o] * x[i];
        });
        let nan = |n: usize| vec![f32::NAN; n];
        let (mut y1, mut x1, mut w1) = (nan(dy.len()), nan(x.len()), nan(w.len()));
        forward(cv, &x, &w, &mut y1).unwrap();
        image_grad(cv, &dy, &w, &mut x1).unwrap();
        weight_grad(cv, &x, &dy, &mut w1).unwrap();
        assert!(y0 == y1, "forward {cv:?}");
        assert!(x0 == x1, "image {cv:?}");
        assert!(w0 == w1, "weights {cv:?}");
        // The kernel of CPUs without vectors, whose panels are narrower.
        let g = &super::super::gemm::PORTABLE;
        if cv.winograd() {
            y1.fill(f32::NAN);
            w1.fill(f32::NAN);
            winograd::forward(g, cv, &x, &w, false, &mut y1).unwrap();
            winograd::weight_grad(g, cv, &x, &dy, &mut w1).unwrap();
            assert!(y0 == y1, "portable forward {cv:?}");
            assert!(w0 == w1, "portable weights {cv:?}");
        }
        if let Some(r) = cv.reversed().filter(Conv::winograd) {
            x1.fill(f32::NAN);
            winograd::forward(g, &r, &dy, &w, true, &mut x1).unwrap();
            assert!(x0 == x1, "portable image {cv:?}");
        }
    }

    #[test]
    fn kernels_match_the_definition() {
        let mut rng = Rng::seed_from_u64(11);
        // The definition is slow where the compiler does not optimize.
        let slow = cfg!(debug_assertions);
        for case in 0..if slow { 24 } else { 400 } {
            let mut r = |n: usize| (rng.next_u64() % n as u64) as usize;
            let wino = case % 2 == 0;
            let dims = if wino { 2 } else { 1 + r(3) };
            let mut cv = Conv {
                n: 1 + r(4),
                g: 1 + r(3),
                c: 1 + r(if wino { 40 } else { 5 }),
                m: 1 + r(if wino { 40 } else { 9 }),
                k: [1; 3],
                stride: [1; 3],
                dil: [1; 3],
                pad: [0; 3],
                i: [1; 3],
                o: [1; 3],
            };
            for d in 3 - dims..3 {
                if wino {
                    cv.k[d] = 3;
                    cv.pad[d] = r(3);
                } else {
                    cv.k[d] = 1 + r(4);
                    cv.stride[d] = 1 + r(3);
                    cv.dil[d] = 1 + r(2);
                    cv.pad[d] = r(3);
                }
                let span = cv.dil[d] * (cv.k[d] - 1) + 1;
                let most = if dims == 3 { 7 } else { 24 };
                cv.i[d] = span.saturating_sub(2 * cv.pad[d]).max(1) + r(most);
                // The padding after the image need not be that before it.
                let after = if r(2) == 0 { cv.pad[d] } else { 2 * r(3) };
                let room = (cv.i[d] + cv.pad[d] + after).max(span) - span;
                cv.o[d] = room / cv.stride[d] + 1;
            }
            check(&cv, &mut rng);
        }
        // Enough work to run in parallel, in blocks of every kind.
        let base = Conv {
            n: 1,
            g: 1,
            c: 70,
            m: 90,
            k: [1, 3, 3],
            stride: [1; 3],
            dil: [1; 3],
            pad: [0, 1, 1],
            i: [1, 31, 40],
            o: [1, 31, 40],
        };
        for cv in [
            base,
            // Padding only after the image, as ONNX's SAME_UPPER gives.
            Conv {
                n: 4,
                g: 4,
                c: 2,
                m: 2,
                stride: [1, 2, 2],
                pad: [0; 3],
                i: [1, 16, 16],
                o: [1, 8, 8],
                ..base
            },
            Conv { n: 9, ..base },
            Conv {
                n: 2,
                c: 500,
                m: 20,
                i: [1, 7, 7],
                o: [1, 7, 7],
                ..base
            },
            Conv {
                stride: [1, 2, 2],
                o: [1, 16, 20],
                ..base
            },
            Conv {
                n: 6,
                m: 5,
                stride: [1, 2, 2],
                o: [1, 16, 20],
                ..base
            },
            Conv {
                n: 20,
                c: 3,
                dil: [1, 2, 1],
                o: [1, 29, 40],
                ..base
            },
        ] {
            if slow && cv.n * cv.c > 100 {
                continue;
            }
            check(&cv, &mut rng);
        }
    }

    #[test]
    fn one_channel_by_itself_matches_the_definition() {
        let mut rng = Rng::seed_from_u64(7);
        let slow = cfg!(debug_assertions);
        for _ in 0..if slow { 60 } else { 600 } {
            let mut r = |n: usize| (rng.next_u64() % n as u64) as usize;
            let dims = 1 + r(3);
            let mut cv = Conv {
                n: 1 + r(3),
                g: 1 + r(6),
                c: 1,
                m: 1,
                k: [1; 3],
                stride: [1; 3],
                dil: [1; 3],
                pad: [0; 3],
                i: [1; 3],
                o: [1; 3],
            };
            for d in 3 - dims..3 {
                cv.k[d] = 1 + r(if dims == 3 { 3 } else { 7 });
                cv.stride[d] = 1 + r(4);
                cv.dil[d] = 1 + r(3);
                let span = cv.dil[d] * (cv.k[d] - 1) + 1;
                cv.pad[d] = r(span + 1);
                cv.i[d] = 1 + r(if d == 2 { 40 } else { 9 });
                // Windows need not reach the end of the image.
                let room = cv.i[d] + cv.pad[d] + r(span + 1);
                cv.o[d] = room.saturating_sub(span) / cv.stride[d] + 1;
            }
            assert!(depth::Frame::of(&cv).is_some(), "{cv:?}");
            check(&cv, &mut rng);
        }
        // Enough work to run in parallel.
        let base = Conv {
            n: 5,
            g: 24,
            c: 1,
            m: 1,
            k: [1, 3, 3],
            stride: [1; 3],
            dil: [1; 3],
            pad: [0, 1, 1],
            i: [1, 48, 47],
            o: [1, 48, 47],
        };
        let half = Conv {
            stride: [1, 2, 2],
            o: [1, 24, 24],
            ..base
        };
        // So much padding that it would take more memory than the images do.
        let far = Conv {
            stride: [1, 900, 900],
            pad: [0, 3000, 3000],
            o: [1, 7, 7],
            ..base
        };
        assert!(depth::Frame::of(&far).is_none());
        for cv in [base, half, far] {
            check(&cv, &mut rng);
        }
    }

    #[test]
    fn windows_and_pools_match_the_definition() {
        let mut rng = Rng::seed_from_u64(5);
        for case in 0..300 {
            let mut r = |n: usize| (rng.next_u64() % n as u64) as usize;
            let mut cv = Conv {
                n: 1 + r(5),
                g: 1,
                c: 1 + r(3),
                m: 1,
                k: [1; 3],
                stride: [1; 3],
                dil: [1; 3],
                pad: [0; 3],
                i: [1; 3],
                o: [1; 3],
            };
            for d in 3 - (1 + r(3))..3 {
                cv.k[d] = 1 + r(4);
                cv.stride[d] = 1 + r(3);
                cv.dil[d] = 1 + r(2);
                cv.pad[d] = r(cv.k[d] / 2 + 1);
                let span = cv.dil[d] * (cv.k[d] - 1) + 1;
                cv.i[d] = span + r(9);
                let after = if r(2) == 0 { cv.pad[d] } else { r(span) };
                cv.o[d] = (cv.i[d] + cv.pad[d] + after - span) / cv.stride[d] + 1;
            }
            // The squares side by side have kernels of their own.
            let square = case % 3 == 0;
            if square {
                (cv.k, cv.stride) = ([1, 2, 2], [1, 2, 2]);
                (cv.dil, cv.pad) = ([1; 3], [0; 3]);
                cv.i = [1, 2 + r(9), 2 + r(70)];
                cv.o = [1, cv.i[1] / 2, cv.i[2] / 2];
            }
            let units = Conv {
                n: cv.n * cv.c,
                c: 1,
                ..cv
            };
            let (taps, plane, oo) = (cv.taps(), cv.image(), cv.positions());
            let mut x: Vec<f32> = (0..units.n * plane).map(|_| r(7) as f32 - 3.0).collect();
            if case % 9 == 0 {
                x[0] = f32::NAN;
            }
            if square {
                let odd = [f32::NAN, -f32::NAN, -0.0, f32::NEG_INFINITY, f32::INFINITY];
                for x in &mut x {
                    if r(4) == 0 {
                        *x = odd[r(5)];
                    }
                }
            }
            let dy: Vec<f32> = (0..units.n * oo).map(|_| r(7) as f32 - 3.0).collect();
            let dw: Vec<f32> = (0..units.n * oo * taps)
                .map(|_| r(7) as f32 - 3.0)
                .collect();
            let mut u0 = vec![9.0f32; units.n * taps * oo];
            let mut f0 = vec![0.0f32; x.len()];
            let mut m0 = vec![f32::NEG_INFINITY; dy.len()];
            let mut p0 = vec![0usize; dy.len()];
            // With one weight for all images, `define` visits every window.
            define(&units, |i, k, o| {
                let at = o / oo * oo * taps + k * oo + o % oo;
                u0[at] = x[i];
                f0[i] += dw[at];
                if x[i] > m0[o] || x[i].is_nan() && !m0[o].is_nan() {
                    (m0[o], p0[o]) = (x[i], i % plane);
                }
            });
            let mut g0 = vec![0.0f32; x.len()];
            for (o, &p) in p0.iter().enumerate() {
                g0[o / oo * plane + p] += dy[o];
            }
            let same = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .all(|(a, b)| a == b || a.is_nan() && b.is_nan())
            };
            let (mut u1, mut f1) = (vec![1.0; u0.len()], vec![1.0; x.len()]);
            unfold(&cv, &x, 9.0, &mut u1).unwrap();
            fold(&cv, &dw, &mut f1).unwrap();
            assert!(same(&u0, &u1) && f0 == f1, "{cv:?}");
            let (mut m1, mut p1, mut g1) = (dy.clone(), dy.clone(), x.clone());
            max_pool(&cv, &x, &mut m1).unwrap();
            pool_places(&cv, &x, &mut p1).unwrap();
            max_pool_grad(&cv, &x, &dy, &mut g1).unwrap();
            assert!(same(&m0, &m1), "{cv:?}");
            assert!(p0.iter().zip(&p1).all(|(&a, b)| a == b.to_bits() as usize));
            assert_eq!(g0, g1, "{cv:?}");
            if square && cv.c * cv.n > 0 {
                // The portable kernels, plane by plane.
                let (w, ow, used) = (cv.i[2], cv.o[2], 2 * cv.o[1] * cv.i[2]);
                for u in 0..units.n {
                    let (x, d) = (&x[u * plane..][..plane], &dy[u * oo..][..oo]);
                    let (mut m, mut g) = (vec![1.0; oo], vec![1.0; plane]);
                    square_max(x, w, ow, &mut m);
                    square_grad(x, w, ow, d, &mut g);
                    let bits = |a: &[f32]| a.iter().map(|a| a.to_bits() << 1).collect::<Vec<_>>();
                    assert!(same(&m, &m1[u * oo..][..oo]), "{cv:?}");
                    assert_eq!(bits(&g[..used]), bits(&g1[u * plane..][..used]), "{cv:?}");
                }
            }
            assert!(unfold(&cv, &x[1..], 0.0, &mut u1).is_err());
            assert!(max_pool(&cv, &x, &mut m1[1..]).is_err());
        }
    }

    #[test]
    fn sizes_that_do_not_fit_are_refused() {
        let cv = Conv {
            n: 1,
            g: 1,
            c: 1,
            m: 1,
            k: [1, 1, 3],
            stride: [1; 3],
            dil: [1; 3],
            pad: [0; 3],
            i: [1, 1, 5],
            o: [1, 1, 3],
        };
        let (x, w, mut y) = ([1.0; 5], [1.0; 3], [0.0; 3]);
        forward(&cv, &x, &w, &mut y).unwrap();
        assert_eq!(y, [3.0; 3]);
        assert!(forward(&cv, &x[1..], &w, &mut y).is_err());
        assert!(forward(&cv, &x, &w[1..], &mut y).is_err());
        assert!(forward(&cv, &x, &w, &mut y[1..]).is_err());
        let zero = Conv {
            stride: [1, 1, 0],
            ..cv
        };
        assert!(forward(&zero, &x, &w, &mut y).is_err());
        let huge = Conv {
            n: usize::MAX,
            ..cv
        };
        assert!(forward(&huge, &x, &w, &mut y).is_err());
    }
}

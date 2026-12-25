//! Kernels of the CPU backend that read whole tensors: running sums and
//! maxima, sorts, segments, Fourier transforms, linear algebra and
//! samplers. Each writes one output from inputs that are contiguous.
//!
//! How the work is split depends on the shapes alone, so the results do
//! not depend on the number of threads.

use super::attn::{self, Attn, Kept, Mask, Sizes};
use super::eval::{max, simd, Job};
use super::view::{Dims, View};
use super::{backend::philox, gomath};
use crate::audio::fft::{Complex, Fft};
use crate::error::{Result, StatError};
use crate::ml::par;
use crate::tensor::dense;
use crate::tensor::tape::sample::gamma_sample_grad;
use std::cell::Cell;
use std::f64::consts::{LN_2, LOG2_E, PI};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::LocalKey;

/// What a scan keeps while it runs along a line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Cum {
    Sum,
    Max,
    /// The position of the running maximum, the latest of equal ones.
    Place,
    LogSumExp,
}

/// A kernel of this module.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Whole {
    /// `x → y`, along `axis`, from its end if `back`.
    Cum {
        how: Cum,
        int: bool,
        axis: u8,
        back: bool,
    },
    /// `(y, g) → z` with `z_i = g_i + z_{i−1}·e^−|y_i − y_{i−1}|`, or from
    /// the end if `back`: the derivatives of a scan of logarithms.
    Decay {
        axis: u8,
        back: bool,
    },
    /// The positions of the sorted elements of each row; as many as the
    /// output's rows are long.
    Order {
        down: bool,
        int: bool,
    },
    /// `(x, offsets, list, …)`: output row `s` combines the rows
    /// `list[offsets[s]..offsets[s + 1]]` of `x`.
    Segment {
        max: bool,
        int: bool,
    },
    /// The unscaled transform along the second to last dimension; the last
    /// holds real and imaginary parts.
    Fft {
        inverse: bool,
    },
    Cholesky,
    /// `(a, b) → x` with `a·x = b`.
    TriSolve {
        upper: bool,
        unit: bool,
    },
    /// The packed factors, the permutation as floats, and its sign.
    Lu,
    /// `q` and `r`.
    Qr,
    /// `u`, `s` and `vᵀ`.
    Svd,
    /// The eigenvalues and the eigenvectors.
    Eigh,
    /// A sample for each parameter.
    Gamma,
    Poisson,
    /// `(α, sample) → ∂sample/∂α`.
    GammaGrad,
    /// `(q, k, v[, mask]) → (result, log-sum-exp of the scores)`.
    Attention(Attn),
    /// `(q, k, v, result, lse, g[, mask]) → (dq, dk, dv)`.
    AttentionGrad(Attn),
}

impl Whole {
    /// A number for everything but the options of an attention.
    pub(super) fn key(self) -> u32 {
        let flags = |a: bool, b: bool| u32::from(a) | u32::from(b) << 1;
        let (kind, rest) = match self {
            Whole::Cum {
                how,
                int,
                axis,
                back,
            } => (
                0,
                flags(int, back) | u32::from(axis) << 2 | (how as u32) << 8,
            ),
            Whole::Decay { axis, back } => (1, flags(back, false) | u32::from(axis) << 2),
            Whole::Order { down, int } => (2, flags(down, int)),
            Whole::Segment { max, int } => (3, flags(max, int)),
            Whole::Fft { inverse } => (4, flags(inverse, false)),
            Whole::Cholesky => (5, 0),
            Whole::TriSolve { upper, unit } => (6, flags(upper, unit)),
            Whole::Lu => (7, 0),
            Whole::Qr => (8, 0),
            Whole::Svd => (9, 0),
            Whole::Eigh => (10, 0),
            Whole::Gamma => (11, 0),
            Whole::Poisson => (12, 0),
            Whole::GammaGrad => (13, 0),
            Whole::Attention(_) => (14, 0),
            Whole::AttentionGrad(_) => (15, 0),
        };
        kind << 16 | rest
    }

    /// How many of a node's `n` sources the kernel reads: a segment's
    /// others are for its gradient.
    pub(super) fn inputs(self, n: usize) -> usize {
        if let Whole::Segment { .. } = self {
            n.min(3)
        } else {
            n
        }
    }

    /// The input that is read in place whatever its strides.
    pub(super) fn mask(self) -> Option<usize> {
        match self {
            Whole::Attention(_) => Some(3),
            Whole::AttentionGrad(_) => Some(6),
            _ => None,
        }
    }
}

const INDEX: StatError = StatError::InvalidParameter("index out of range");
const MEMORY: StatError = StatError::InvalidParameter("out of memory");
const SHORT: StatError = StatError::InvalidParameter("kernel input missing");

/// The inputs of a kernel: their elements and shapes.
pub(super) struct Inputs<'a, F: Fn(usize) -> Result<(&'a [f32], &'a View)>> {
    pub(super) at: F,
    pub(super) n: usize,
}

impl<'a, F: Fn(usize) -> Result<(&'a [f32], &'a View)>> Inputs<'a, F> {
    fn get(&self, i: usize) -> Result<(&'a [f32], &'a Dims)> {
        let (d, v) = (self.at)(i)?;
        let end = v.offset.checked_add(v.shape.numel()).ok_or(SHORT)?;
        Ok((d.get(v.offset..end).ok_or(SHORT)?, &v.shape))
    }

    /// Input `i`, which may be packed halves.
    fn kept(&self, i: usize, half: Option<bool>) -> Result<(Kept<'a>, &'a Dims)> {
        let (data, v) = (self.at)(i)?;
        let end = v.offset.checked_add(v.shape.numel()).ok_or(SHORT)?;
        let words = if half.is_some() { end.div_ceil(2) } else { end };
        let data = data.get(..words).ok_or(SHORT)?;
        let off = v.offset;
        Ok((Kept { data, off, half }, &v.shape))
    }

    /// Input `i`, if there is one, with the strides it has.
    fn mask(&self, i: usize) -> Result<Option<Mask<'a>>> {
        if i >= self.n {
            return Ok(None);
        }
        let (data, view) = (self.at)(i)?;
        Ok(Some(Mask { data, view }))
    }
}

/// Runs `k` over `out`, whose elements fill `shape`.
pub(super) fn run<'a>(
    k: &Whole,
    seed: u64,
    fft: Option<&Fft>,
    shape: &Dims,
    ins: &Inputs<'a, impl Fn(usize) -> Result<(&'a [f32], &'a View)>>,
    out: &mut [f32],
) -> Result<()> {
    let (x, sx) = ins.get(0)?;
    match *k {
        Whole::Cum {
            how,
            int,
            axis,
            back,
        } => {
            let l = Lines::new(sx, axis, back);
            match (how, int) {
                (Cum::Sum, false) => scan::<Sum>(x, l, out),
                (Cum::Sum, true) => scan::<SumI>(x, l, out),
                (Cum::Max, false) => scan::<Max>(x, l, out),
                (Cum::Max, true) => scan::<MaxI>(x, l, out),
                (Cum::Place, false) => scan::<Place>(x, l, out),
                (Cum::Place, true) => scan::<PlaceI>(x, l, out),
                (Cum::LogSumExp, _) => scan::<LogSumExp>(x, l, out),
            }
        }
        Whole::Decay { axis, back } => {
            decay(x, ins.get(1)?.0, Lines::new(sx, axis, back), out);
            Ok(())
        }
        Whole::Order { down, int } => {
            let r = sx.rank();
            order(x, sx[r - 1], shape[r - 1], down, int, out)
        }
        Whole::Segment { max, int } => {
            let (offsets, list) = (ins.get(1)?.0, ins.get(2)?.0);
            segment(x, sx[0], offsets, list, max, int, shape[0], out)
        }
        Whole::Fft { inverse } => {
            let f = fft.ok_or(SHORT)?;
            transform(f, inverse, x, out)
        }
        Whole::Cholesky => cholesky(x, last(sx), out),
        Whole::TriSolve { upper, unit } => {
            let (b, sb) = ins.get(1)?;
            tri_solve(x, b, last(sx), last(sb), upper, unit, out)
        }
        Whole::Lu => lu(x, last(sx), out),
        Whole::Qr => qr(x, sx[sx.rank() - 2], last(sx), out),
        Whole::Svd => svd(x, sx[sx.rank() - 2], last(sx), out),
        Whole::Eigh => eigh(x, last(sx), out),
        Whole::Gamma => {
            sample(out, |i| {
                // Never 0, but NaN stays NaN.
                let (v, least) = (
                    gamma(f64::from(x[i]), seed, i),
                    f64::from(f32::MIN_POSITIVE),
                );
                if v < least {
                    least
                } else {
                    v
                }
            });
            Ok(())
        }
        Whole::Poisson => {
            sample(out, |i| poisson(f64::from(x[i]), seed, i));
            Ok(())
        }
        Whole::GammaGrad => {
            let z = ins.get(1)?.0;
            sample(out, |i| gamma_grad(f64::from(x[i]), f64::from(z[i])));
            Ok(())
        }
        Whole::Attention(a) => {
            let ((k, sk), (v, sv)) = (ins.kept(1, a.half)?, ins.kept(2, a.half)?);
            let g = Sizes::new(sx.as_slice(), sk.as_slice(), sv.as_slice())?;
            attn::forward(&a, &g, x, [k, v], ins.mask(3)?, out)
        }
        Whole::AttentionGrad(a) => {
            let ((k, sk), (v, sv)) = (ins.get(1)?, ins.get(2)?);
            let g = Sizes::new(sx.as_slice(), sk.as_slice(), sv.as_slice())?;
            let rest = [ins.get(3)?.0, ins.get(4)?.0, ins.get(5)?.0];
            attn::backward(&a, &g, [x, k, v], rest, ins.mask(6)?, out)
        }
    }
}

fn last(d: &Dims) -> usize {
    d.as_slice().last().copied().unwrap_or(1)
}

// --- Scratch ---

thread_local! {
    static WIDE: Cell<Vec<f64>> = const { Cell::new(Vec::new()) };
    static KEYS: Cell<Vec<u64>> = const { Cell::new(Vec::new()) };
    /// For attention: a tile, and the parts of a gradient.
    pub(super) static NARROW: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    pub(super) static SUMS: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    static WAVES: Cell<Vec<Complex>> = const { Cell::new(Vec::new()) };
}

/// Calls `f` with `n` elements of the thread's scratch, which grows once.
/// A nested call finds it taken and gets memory of its own.
pub(super) fn scratch<T: Copy + Default, R>(
    cell: &'static LocalKey<Cell<Vec<T>>>,
    n: usize,
    f: impl FnOnce(&mut [T]) -> R,
) -> Result<R> {
    let mut v = cell.with(Cell::take);
    if v.len() < n {
        if v.try_reserve_exact(n - v.len()).is_err() {
            return Err(MEMORY);
        }
        v.resize(n, T::default());
    }
    let r = f(&mut v[..n]);
    cell.with(|c| c.set(v));
    Ok(r)
}

/// [`par::rows`] whose blocks can fail.
fn rows<T: Send>(
    out: &mut [T],
    width: usize,
    work: usize,
    f: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    let failed = AtomicBool::new(false);
    par::rows(out, width, work, |first, blk| {
        if f(first, blk).is_err() {
            failed.store(true, Ordering::Relaxed);
        }
    });
    if failed.into_inner() {
        Err(MEMORY)
    } else {
        Ok(())
    }
}

// --- Scans ---

/// `outer` blocks of `n` rows of `inner` lines each.
#[derive(Clone, Copy)]
struct Lines {
    n: usize,
    inner: usize,
    back: bool,
}

impl Lines {
    fn new(s: &Dims, axis: u8, back: bool) -> Self {
        let a = usize::from(axis);
        Self {
            n: s[a],
            inner: s.as_slice()[a + 1..].iter().product(),
            back,
        }
    }
}

/// A running combination.
trait Scan {
    /// The state after some elements.
    type S: Copy + Send + Sync;
    const START: Self::S;
    /// About how many simple operations a step is.
    const COST: usize;
    fn step(s: Self::S, x: f32, at: usize) -> Self::S;
    fn done(s: Self::S) -> f32;
    /// The state after the elements of `a` and then those of `b`.
    fn join(a: Self::S, b: Self::S) -> Self::S;
    fn save(s: Self::S) -> [f64; 2];
    fn load(s: [f64; 2]) -> Self::S;
}

struct Sum;
struct SumI;
struct Max;
struct MaxI;
struct Place;
struct PlaceI;
struct LogSumExp;

#[inline(always)]
fn int(x: f32) -> i32 {
    x.to_bits().cast_signed()
}

#[inline(always)]
fn bits(x: i32) -> f32 {
    f32::from_bits(x.cast_unsigned())
}

#[allow(clippy::cast_possible_truncation)]
impl Scan for Sum {
    type S = f64;
    const START: f64 = 0.0;
    const COST: usize = 2;
    #[inline(always)]
    fn step(s: f64, x: f32, _: usize) -> f64 {
        s + f64::from(x)
    }
    #[inline(always)]
    fn done(s: f64) -> f32 {
        s as f32
    }
    #[inline(always)]
    fn join(a: f64, b: f64) -> f64 {
        a + b
    }
    fn save(s: f64) -> [f64; 2] {
        [s, 0.0]
    }
    fn load(s: [f64; 2]) -> f64 {
        s[0]
    }
}

#[allow(clippy::cast_possible_truncation)]
impl Scan for SumI {
    type S = i32;
    const START: i32 = 0;
    const COST: usize = 1;
    #[inline(always)]
    fn step(s: i32, x: f32, _: usize) -> i32 {
        s.wrapping_add(int(x))
    }
    #[inline(always)]
    fn done(s: i32) -> f32 {
        bits(s)
    }
    #[inline(always)]
    fn join(a: i32, b: i32) -> i32 {
        a.wrapping_add(b)
    }
    fn save(s: i32) -> [f64; 2] {
        [f64::from(s), 0.0]
    }
    fn load(s: [f64; 2]) -> i32 {
        s[0] as i32
    }
}

#[allow(clippy::cast_possible_truncation)]
impl Scan for Max {
    type S = f32;
    const START: f32 = f32::NEG_INFINITY;
    const COST: usize = 2;
    #[inline(always)]
    fn step(s: f32, x: f32, _: usize) -> f32 {
        max(s, x)
    }
    #[inline(always)]
    fn done(s: f32) -> f32 {
        s
    }
    #[inline(always)]
    fn join(a: f32, b: f32) -> f32 {
        max(a, b)
    }
    fn save(s: f32) -> [f64; 2] {
        [f64::from(s), 0.0]
    }
    fn load(s: [f64; 2]) -> f32 {
        s[0] as f32
    }
}

#[allow(clippy::cast_possible_truncation)]
impl Scan for MaxI {
    type S = i32;
    const START: i32 = i32::MIN;
    const COST: usize = 1;
    #[inline(always)]
    fn step(s: i32, x: f32, _: usize) -> i32 {
        s.max(int(x))
    }
    #[inline(always)]
    fn done(s: i32) -> f32 {
        bits(s)
    }
    #[inline(always)]
    fn join(a: i32, b: i32) -> i32 {
        a.max(b)
    }
    fn save(s: i32) -> [f64; 2] {
        [f64::from(s), 0.0]
    }
    fn load(s: [f64; 2]) -> i32 {
        s[0] as i32
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)]
impl Scan for Place {
    type S = (f32, u32);
    const START: (f32, u32) = (f32::NEG_INFINITY, 0);
    const COST: usize = 3;
    #[inline(always)]
    fn step(s: (f32, u32), x: f32, at: usize) -> (f32, u32) {
        Self::join(s, (x, at as u32))
    }
    #[inline(always)]
    fn done(s: (f32, u32)) -> f32 {
        f32::from_bits(s.1)
    }
    #[inline(always)]
    fn join(a: (f32, u32), b: (f32, u32)) -> (f32, u32) {
        if b.0 >= a.0 || b.0.is_nan() {
            b
        } else {
            a
        }
    }
    fn save(s: (f32, u32)) -> [f64; 2] {
        [f64::from(s.0), f64::from(s.1)]
    }
    fn load(s: [f64; 2]) -> (f32, u32) {
        (s[0] as f32, s[1] as u32)
    }
}

#[allow(clippy::cast_possible_truncation)]
impl Scan for PlaceI {
    type S = (i32, u32);
    const START: (i32, u32) = (i32::MIN, 0);
    const COST: usize = 2;
    #[inline(always)]
    fn step(s: (i32, u32), x: f32, at: usize) -> (i32, u32) {
        Self::join(s, (int(x), at as u32))
    }
    #[inline(always)]
    fn done(s: (i32, u32)) -> f32 {
        f32::from_bits(s.1)
    }
    #[inline(always)]
    fn join(a: (i32, u32), b: (i32, u32)) -> (i32, u32) {
        if b.0 >= a.0 {
            b
        } else {
            a
        }
    }
    fn save(s: (i32, u32)) -> [f64; 2] {
        [f64::from(s.0), f64::from(s.1)]
    }
    fn load(s: [f64; 2]) -> (i32, u32) {
        (s[0] as i32, s[1] as u32)
    }
}

/// `e^−d` for `d ≥ 0`, to about 1e−15, 0 below the normal numbers.
#[inline(always)]
fn exp_neg(d: f64) -> f64 {
    const SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5·2^52
    const LN2_HI: f64 = 0.693_147_180_369_123_8;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let y = if d > 708.0 { -708.0 } else { -d };
    let k = y * LOG2_E + SHIFT;
    let scale = f64::from_bits((k.to_bits() << 52).wrapping_add(1.0f64.to_bits()));
    let k = k - SHIFT;
    let r = y - k * LN2_HI - k * LN2_LO;
    let mut p = 1.0 / 479_001_600.0;
    for c in [
        1.0 / 39_916_800.0,
        1.0 / 3_628_800.0,
        1.0 / 362_880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = p * r + c;
    }
    p * scale
}

/// `ln s` for a finite `s ≥ 1`, to about 1e−14; NaN for NaN.
#[inline(always)]
#[allow(clippy::cast_precision_loss)]
fn ln_up(s: f64) -> f64 {
    // s = m·2^k with m in [√½, √2).
    let b = s.to_bits().wrapping_sub(0x3FE6_A09E_667F_3BCD);
    let k = b >> 52;
    // The exponent as a float, without a conversion of integers.
    let e = f64::from_bits(k | 4_503_599_627_370_496.0f64.to_bits()) - 4_503_599_627_370_496.0;
    let m = f64::from_bits(s.to_bits().wrapping_sub(k << 52));
    let f = (m - 1.0) / (m + 1.0);
    let q = f * f;
    let mut p = 1.0 / 19.0;
    for c in [
        1.0 / 17.0,
        1.0 / 15.0,
        1.0 / 13.0,
        1.0 / 11.0,
        1.0 / 9.0,
        1.0 / 7.0,
        1.0 / 5.0,
        1.0 / 3.0,
        1.0,
    ] {
        p = p * q + c;
    }
    let l = 2.0 * f * p + e * LN_2;
    if s.is_nan() {
        s
    } else {
        l
    }
}

/// The largest element `m` so far, and `Σ e^(x − m)`.
#[allow(clippy::cast_possible_truncation)]
impl Scan for LogSumExp {
    type S = (f64, f64);
    const START: (f64, f64) = (f64::NEG_INFINITY, 0.0);
    const COST: usize = 40;
    #[inline(always)]
    fn step(s: (f64, f64), x: f32, _: usize) -> (f64, f64) {
        Self::join(s, (f64::from(x), 1.0))
    }
    #[inline(always)]
    fn done(s: (f64, f64)) -> f32 {
        (s.0 + ln_up(s.1)) as f32
    }
    #[inline(always)]
    fn join(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let d = b.0 - a.0;
        // Equal infinities have no difference, but no distance either.
        let d = if a.0 == b.0 { 0.0 } else { d };
        let e = exp_neg(d.abs());
        let (up, down) = (a.1 * e + b.1, a.1 + b.1 * e);
        let s = if d > 0.0 { up } else { down };
        let m = if d > 0.0 { b.0 } else { a.0 };
        if d.is_nan() {
            (f64::NAN, 1.0)
        } else {
            (m, s)
        }
    }
    fn save(s: (f64, f64)) -> [f64; 2] {
        [s.0, s.1]
    }
    fn load(s: [f64; 2]) -> (f64, f64) {
        (s[0], s[1])
    }
}

/// Lines scanned side by side.
const SIDE: usize = 256;
/// Lines of a last dimension scanned at once.
const PACK: usize = 8;
/// From this length on, lines are scanned one after the other.
const LONG: usize = 64;
/// From this cost on, a step is worth more than the wait for the one before.
const DEAR: usize = 8;
/// The segments of a scan with too few lines to share.
const SEGMENTS: usize = 16;
/// From this many lines on, the rows of a block are shared instead.
const WIDE_ROW: usize = 1 << 14;

/// Scans `inner` lines over the rows `r` of a block, which starts at row
/// `r.start` of `x` and, if given, `out`.
struct Block<'a, F: Scan> {
    x: &'a [f32],
    out: Option<&'a mut [f32]>,
    inner: usize,
    back: bool,
    /// The place of the first row along the line.
    first: usize,
    states: &'a mut [F::S],
}

impl<F: Scan> Job for Block<'_, F> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        match self.inner {
            1 => return self.line(),
            2 => return self.rows::<2>(),
            3 => return self.rows::<3>(),
            4 => return self.rows::<4>(),
            8 => return self.rows::<8>(),
            16 => return self.rows::<16>(),
            _ => {}
        }
        let Self {
            x,
            mut out,
            inner,
            back,
            first,
            states,
        } = self;
        let n = x.len() / inner;
        for r in 0..n {
            let r = if back { n - 1 - r } else { r };
            let at = first + r;
            let x = &x[r * inner..(r + 1) * inner];
            for (s, &x) in states.iter_mut().zip(x) {
                *s = F::step(*s, x, at);
            }
            if let Some(o) = &mut out {
                for (o, s) in o[r * inner..(r + 1) * inner].iter_mut().zip(&*states) {
                    *o = F::done(*s);
                }
            }
        }
    }
}

impl<F: Scan> Block<'_, F> {
    /// Rows of `N` elements.
    #[inline(always)]
    fn rows<const N: usize>(self) {
        let Some(states) = self.states.first_chunk_mut::<N>() else {
            return;
        };
        let mut s = *states;
        let x = self.x.as_chunks::<N>().0;
        let n = x.len();
        let mut out = self.out.map(|o| o.as_chunks_mut::<N>().0);
        for r in 0..n {
            let r = if self.back { n - 1 - r } else { r };
            for (s, &x) in s.iter_mut().zip(&x[r]) {
                *s = F::step(*s, x, self.first + r);
            }
            if let Some(o) = &mut out {
                for (o, s) in o[r].iter_mut().zip(&s) {
                    *o = F::done(*s);
                }
            }
        }
        *states = s;
    }

    /// One line of adjacent elements.
    #[inline(always)]
    fn line(self) {
        let Some(state) = self.states.first_mut() else {
            return;
        };
        *state = match self.out {
            Some(o) if self.back => line::<F, true>(self.x, o, self.first, *state),
            Some(o) => line::<F, false>(self.x, o, self.first, *state),
            None if self.back => fold::<F, true>(self.x, self.first, *state),
            None => fold::<F, false>(self.x, self.first, *state),
        };
    }
}

/// Elements of a line combined at once.
const GROUP: usize = 8;

/// The states of the elements of a group on their own, in scan order.
#[inline(always)]
fn group<F: Scan, const BACK: bool>(x: &[f32; GROUP], at: usize) -> [F::S; GROUP] {
    let mut t = [F::START; GROUP];
    for (i, t) in t.iter_mut().enumerate() {
        let i = if BACK { GROUP - 1 - i } else { i };
        *t = F::step(F::START, x[i], at + i);
    }
    t
}

/// Scans a line from the state `s` and returns the state after it. A group
/// is scanned by itself in three rounds, so that groups only wait for the
/// one before them, not every element for the last.
#[inline(always)]
fn line<F: Scan, const BACK: bool>(x: &[f32], out: &mut [f32], first: usize, s: F::S) -> F::S {
    let mut s = s;
    if F::COST >= DEAR {
        let n = x.len().min(out.len());
        for i in 0..n {
            let i = if BACK { n - 1 - i } else { i };
            s = F::step(s, x[i], first + i);
            out[i] = F::done(s);
        }
        return s;
    }
    let (xs, xt) = x.as_chunks::<GROUP>();
    let (os, ot) = out.as_chunks_mut::<GROUP>();
    let n = xs.len().min(os.len());
    let tail = |s: &mut F::S, ot: &mut [f32]| {
        let m = xt.len().min(ot.len());
        for i in 0..m {
            let i = if BACK { m - 1 - i } else { i };
            *s = F::step(*s, xt[i], first + n * GROUP + i);
            ot[i] = F::done(*s);
        }
    };
    if BACK {
        tail(&mut s, ot);
    }
    for k in 0..n {
        let k = if BACK { n - 1 - k } else { k };
        let mut t = group::<F, BACK>(&xs[k], first + k * GROUP);
        let u = t;
        for i in 1..GROUP {
            t[i] = F::join(u[i - 1], u[i]);
        }
        let u = t;
        for i in 2..GROUP {
            t[i] = F::join(u[i - 2], u[i]);
        }
        let u = t;
        for i in 4..GROUP {
            t[i] = F::join(u[i - 4], u[i]);
        }
        for t in &mut t {
            *t = F::join(s, *t);
        }
        s = t[GROUP - 1];
        for (i, t) in t.iter().enumerate() {
            let i = if BACK { GROUP - 1 - i } else { i };
            os[k][i] = F::done(*t);
        }
    }
    if !BACK {
        tail(&mut s, ot);
    }
    s
}

/// The state after a line that starts from `s`.
#[inline(always)]
fn fold<F: Scan, const BACK: bool>(x: &[f32], first: usize, s: F::S) -> F::S {
    let mut s = s;
    let (xs, xt) = x.as_chunks::<GROUP>();
    let n = xs.len();
    let tail = |s: &mut F::S| {
        for i in 0..xt.len() {
            let i = if BACK { xt.len() - 1 - i } else { i };
            *s = F::step(*s, xt[i], first + n * GROUP + i);
        }
    };
    if BACK {
        tail(&mut s);
    }
    for k in 0..n {
        let k = if BACK { n - 1 - k } else { k };
        let t = group::<F, BACK>(&xs[k], first + k * GROUP);
        let mut a = [F::START; 4];
        for (i, a) in a.iter_mut().enumerate() {
            *a = F::join(t[2 * i], t[2 * i + 1]);
        }
        s = F::join(s, F::join(F::join(a[0], a[1]), F::join(a[2], a[3])));
    }
    if !BACK {
        tail(&mut s);
    }
    s
}

/// Scans whole lines of `n` adjacent elements, some at a time.
struct Adjacent<'a, F: Scan> {
    x: &'a [f32],
    out: &'a mut [f32],
    n: usize,
    back: bool,
    _f: std::marker::PhantomData<F>,
}

impl<F: Scan> Job for Adjacent<'_, F> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        let Self {
            x, out, n, back, ..
        } = self;
        for (x, out) in x.chunks(n * PACK).zip(out.chunks_mut(n * PACK)) {
            if x.len() < n * PACK || (n >= LONG && F::COST < DEAR) {
                for (x, out) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
                    if back {
                        line::<F, true>(x, out, 0, F::START);
                    } else {
                        line::<F, false>(x, out, 0, F::START);
                    }
                }
                continue;
            }
            let mut s = [F::START; PACK];
            for i in 0..n {
                let i = if back { n - 1 - i } else { i };
                let mut v = [0.0f32; PACK];
                for (l, v) in v.iter_mut().enumerate() {
                    *v = x[l * n + i];
                }
                for (s, &v) in s.iter_mut().zip(&v) {
                    *s = F::step(*s, v, i);
                }
                for (v, s) in v.iter_mut().zip(&s) {
                    *v = F::done(*s);
                }
                for (l, v) in v.iter().enumerate() {
                    out[l * n + i] = *v;
                }
            }
        }
    }
}

/// Scans the block of rows `x` from the states `s`, a strip of lines at a
/// time.
fn strips<F: Scan>(x: &[f32], out: &mut [f32], l: Lines, first: usize, s: &[[f64; 2]]) {
    let mut states = [F::START; SIDE];
    if l.inner <= SIDE {
        let st = &mut states[..l.inner];
        for (o, &s) in st.iter_mut().zip(s) {
            *o = F::load(s);
        }
        simd(Block::<F> {
            x,
            out: Some(out),
            inner: l.inner,
            back: l.back,
            first,
            states: st,
        });
        return;
    }
    let n = x.len() / l.inner;
    for lo in (0..l.inner).step_by(SIDE) {
        let hi = (lo + SIDE).min(l.inner);
        let st = &mut states[..hi - lo];
        st.fill(F::START);
        if !s.is_empty() {
            for (o, &s) in st.iter_mut().zip(&s[lo..hi]) {
                *o = F::load(s);
            }
        }
        for r in 0..n {
            let r = if l.back { n - 1 - r } else { r };
            let row = r * l.inner + lo..r * l.inner + hi;
            simd(Block::<F> {
                x: &x[row.clone()],
                out: Some(&mut out[row]),
                inner: hi - lo,
                back: false,
                first: first + r,
                states: st,
            });
        }
    }
}

fn scan<F: Scan>(x: &[f32], l: Lines, out: &mut [f32]) -> Result<()> {
    let block = l.n * l.inner;
    let outer = out.len() / block;
    if outer >= SEGMENTS || block < 1 << 15 || l.n < 2 * SEGMENTS {
        if l.inner >= WIDE_ROW && outer < SEGMENTS {
            return wide::<F>(x, l, out);
        }
        par::rows(out, block, block * F::COST, |first, blk| {
            let x = &x[first * block..first * block + blk.len()];
            if l.inner == 1 {
                simd(Adjacent::<F> {
                    x,
                    out: blk,
                    n: l.n,
                    back: l.back,
                    _f: std::marker::PhantomData,
                });
                return;
            }
            for (x, o) in x.chunks_exact(block).zip(blk.chunks_exact_mut(block)) {
                strips::<F>(x, o, l, 0, &[]);
            }
        });
        return Ok(());
    }
    if l.inner >= WIDE_ROW {
        return wide::<F>(x, l, out);
    }
    // Few long lines: combine all segments but the last, carry the results
    // over, and scan every segment from what comes before it.
    let per = l.n.div_ceil(SEGMENTS);
    let segs = l.n.div_ceil(per);
    let place = |k: usize| if l.back { segs - 1 - k } else { k };
    scratch(&WIDE, segs * l.inner * 2, |c| {
        let c = c.as_chunks_mut::<2>().0;
        for (x, out) in x.chunks_exact(block).zip(out.chunks_exact_mut(block)) {
            par::rows(c, l.inner, per * l.inner * F::COST, |first, blk| {
                for (k, c) in blk.chunks_exact_mut(l.inner).enumerate() {
                    let g = place(first + k);
                    let rows = g * per..((g + 1) * per).min(l.n);
                    totals::<F>(
                        &x[rows.start * l.inner..rows.end * l.inner],
                        l,
                        rows.start,
                        c,
                    );
                }
            });
            // c[k] becomes the state before segment k in scan order.
            for j in 0..l.inner {
                let mut s = F::START;
                for k in 0..segs {
                    let t = F::load(c[k * l.inner + j]);
                    c[k * l.inner + j] = F::save(s);
                    s = if k == 0 { t } else { F::join(s, t) };
                }
            }
            let c = &*c;
            par::rows(out, per * l.inner, per * l.inner * F::COST, |first, blk| {
                for (k, o) in blk.chunks_mut(per * l.inner).enumerate() {
                    let g = first + k;
                    let k = place(g);
                    let at = g * per * l.inner;
                    let s = &c[k * l.inner..(k + 1) * l.inner];
                    strips::<F>(&x[at..at + o.len()], o, l, g * per, s);
                }
            });
        }
    })
}

/// The states after each line of a segment.
fn totals<F: Scan>(x: &[f32], l: Lines, first: usize, c: &mut [[f64; 2]]) {
    let mut states = [F::START; SIDE];
    if l.inner <= SIDE {
        let st = &mut states[..l.inner];
        simd(Block::<F> {
            x,
            out: None,
            inner: l.inner,
            back: l.back,
            first,
            states: st,
        });
        for (c, &s) in c.iter_mut().zip(&*st) {
            *c = F::save(s);
        }
        return;
    }
    let n = x.len() / l.inner;
    for (k, c) in c.chunks_mut(SIDE).enumerate() {
        let lo = k * SIDE;
        let st = &mut states[..c.len()];
        st.fill(F::START);
        for r in 0..n {
            let r = if l.back { n - 1 - r } else { r };
            simd(Block::<F> {
                x: &x[r * l.inner + lo..r * l.inner + lo + st.len()],
                out: None,
                inner: st.len(),
                back: false,
                first: first + r,
                states: st,
            });
        }
        for (c, &s) in c.iter_mut().zip(&*st) {
            *c = F::save(s);
        }
    }
}

/// Scans rows of many lines one after the other, sharing each.
fn wide<F: Scan>(x: &[f32], l: Lines, out: &mut [f32]) -> Result<()> {
    let block = l.n * l.inner;
    const PART: usize = 1 << 12;
    scratch(&WIDE, l.inner * 2, |c| {
        let c = c.as_chunks_mut::<2>().0;
        for (x, out) in x.chunks_exact(block).zip(out.chunks_exact_mut(block)) {
            c.fill(F::save(F::START));
            for r in 0..l.n {
                let r = if l.back { l.n - 1 - r } else { r };
                let (x, out) = (
                    &x[r * l.inner..(r + 1) * l.inner],
                    &mut out[r * l.inner..(r + 1) * l.inner],
                );
                split_pair(
                    c,
                    out,
                    PART,
                    &|at, c, o| {
                        let mut states = [F::START; SIDE];
                        for ((c, o), x) in c
                            .chunks_mut(SIDE)
                            .zip(o.chunks_mut(SIDE))
                            .zip(x[at..].chunks(SIDE))
                        {
                            let st = &mut states[..c.len()];
                            for (s, &c) in st.iter_mut().zip(&*c) {
                                *s = F::load(c);
                            }
                            let n = st.len();
                            simd(Block::<F> {
                                x: &x[..n],
                                out: Some(o),
                                inner: n,
                                back: false,
                                first: r,
                                states: st,
                            });
                            for (c, &s) in c.iter_mut().zip(&*st) {
                                *c = F::save(s);
                            }
                        }
                    },
                    0,
                );
            }
        }
    })
}

/// Halves two slices of one length together down to `part` elements.
fn split_pair<A: Send, B: Send>(
    a: &mut [A],
    b: &mut [B],
    part: usize,
    f: &(impl Fn(usize, &mut [A], &mut [B]) + Sync),
    at: usize,
) {
    if a.len() <= part || looma::current_num_threads() <= 1 {
        return f(at, a, b);
    }
    let mid = (a.len() / 2).next_multiple_of(SIDE).min(a.len());
    let ((a0, a1), (b0, b1)) = (a.split_at_mut(mid), b.split_at_mut(mid));
    looma::join(
        || split_pair(a0, b0, part, f, at),
        || split_pair(a1, b1, part, f, at + mid),
    );
}

#[allow(clippy::cast_possible_truncation)]
fn decay(y: &[f32], g: &[f32], l: Lines, out: &mut [f32]) {
    struct Run<'a> {
        y: &'a [f32],
        g: &'a [f32],
        out: &'a mut [f32],
        l: Lines,
    }
    impl Job for Run<'_> {
        type Out = ();
        #[inline(always)]
        fn run(self) {
            let Self { y, g, out, l } = self;
            for lo in (0..l.inner).step_by(SIDE) {
                let w = SIDE.min(l.inner - lo);
                let mut z = [0.0f64; SIDE];
                let mut before = if l.back { (l.n - 1) * l.inner } else { 0 } + lo;
                for r in 0..l.n {
                    let r = if l.back { l.n - 1 - r } else { r };
                    let at = r * l.inner + lo;
                    let (y0, y1) = (&y[before..before + w], &y[at..at + w]);
                    let it = z.iter_mut().zip(y0).zip(y1).zip(&g[at..at + w]);
                    for ((((z, &a), &b), &g), o) in it.zip(&mut out[at..at + w]) {
                        let d = (f64::from(a) - f64::from(b)).abs();
                        let e = exp_neg(if a == b { 0.0 } else { d });
                        let e = if d.is_nan() && a != b { f64::NAN } else { e };
                        *z = f64::from(g) + *z * e;
                        *o = *z as f32;
                    }
                    before = at;
                }
            }
        }
    }
    let block = l.n * l.inner;
    par::rows(out, block, block * 32, |first, blk| {
        for (i, o) in blk.chunks_exact_mut(block).enumerate() {
            let at = (first + i) * block;
            simd(Run {
                y: &y[at..at + block],
                g: &g[at..at + block],
                out: o,
                l,
            });
        }
    });
}

// --- Sorting ---

/// A number that orders floats: NaN last, and the zeros equal.
#[inline(always)]
fn rank(x: f32) -> u32 {
    let b = (x + 0.0).to_bits();
    let r = if b >> 31 == 1 { !b } else { b | 1 << 31 };
    if x.is_nan() {
        u32::MAX
    } else {
        r
    }
}

#[inline(always)]
fn key(x: f32, i: usize, down: bool, int: bool) -> u64 {
    let r = if int { x.to_bits() ^ 1 << 31 } else { rank(x) };
    u64::from(if down { !r } else { r }) << 32 | i as u64
}

/// The keys of `x`, whose places start at `at`.
struct Keys<'a> {
    x: &'a [f32],
    at: usize,
    down: bool,
    int: bool,
    out: &'a mut [u64],
}

impl Job for Keys<'_> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        let Self {
            x, at, down, int, ..
        } = self;
        for (i, (o, &x)) in self.out.iter_mut().zip(x).enumerate() {
            *o = key(x, at + i, down, int);
        }
    }
}

/// Rows from this length on are sorted by several threads.
const SPLIT_SORT: usize = 1 << 15;

#[allow(clippy::cast_possible_truncation)]
fn order(x: &[f32], n: usize, k: usize, down: bool, int: bool, out: &mut [f32]) -> Result<()> {
    if u32::try_from(n).is_err() {
        return Err(INDEX);
    }
    let few = k < n && k <= n / 4;
    let work = if few { n } else { n * 16 };
    let line = |x: &[f32], o: &mut [f32], split: bool| {
        // The best so far and the ones not looked at yet, or all.
        let have = if few { 2 * k + SIDE } else { n };
        scratch(&KEYS, 2 * have, |s| {
            let (a, b) = s.split_at_mut(have);
            if few {
                best(x, k, down, int, a);
                a[..k].sort_unstable();
            } else {
                let all = |at: usize, a: &mut [u64], _: &mut [u64]| {
                    simd(Keys {
                        x: &x[at..at + a.len()],
                        at,
                        down,
                        int,
                        out: a,
                    });
                };
                if split && n >= SPLIT_SORT {
                    split_pair(a, b, SPLIT_SORT / 4, &all, 0);
                    sort_split(a, b);
                } else {
                    all(0, a, b);
                    sort(a, b);
                }
            }
            for (o, &a) in o.iter_mut().zip(&a[..k]) {
                *o = f32::from_bits(a as u32);
            }
        })
    };
    let lines = out.len() / k;
    if lines < looma::current_num_threads() && !few {
        for (x, o) in x.chunks_exact(n).zip(out.chunks_exact_mut(k)) {
            line(x, o, true)?;
        }
        return Ok(());
    }
    rows(out, k, work, |first, blk| {
        for (x, o) in x[first * n..].chunks_exact(n).zip(blk.chunks_exact_mut(k)) {
            line(x, o, false)?;
        }
        Ok(())
    })
}

/// Leaves the `k` smallest keys of `x` in front of `a`, which holds
/// `2k + SIDE`, in any order.
fn best(x: &[f32], k: usize, down: bool, int: bool, a: &mut [u64]) {
    /// Appends the keys below a limit.
    struct Below<'a> {
        x: &'a [f32],
        at: usize,
        limit: u64,
        down: bool,
        int: bool,
        out: &'a mut [u64],
        len: &'a mut usize,
    }
    impl Job for Below<'_> {
        type Out = ();
        #[inline(always)]
        fn run(self) {
            let mut ks = [0u64; SIDE];
            let ks = &mut ks[..self.x.len()];
            let mut any = false;
            for (i, (o, &x)) in ks.iter_mut().zip(self.x).enumerate() {
                *o = key(x, self.at + i, self.down, self.int);
            }
            for &k in &*ks {
                any |= k < self.limit;
            }
            if any {
                let mut n = *self.len;
                for &k in &*ks {
                    self.out[n] = k;
                    n += usize::from(k < self.limit);
                }
                *self.len = n;
            }
        }
    }
    let (mut len, mut limit) = (0, u64::MAX);
    for (i, x) in x.chunks(SIDE).enumerate() {
        simd(Below {
            x,
            at: i * SIDE,
            limit,
            down,
            int,
            out: a,
            len: &mut len,
        });
        if len >= 2 * k {
            a[..len].select_nth_unstable(k - 1);
            limit = a[k - 1];
            len = k;
        }
    }
    if len > k {
        a[..len].select_nth_unstable(k - 1);
    }
}

/// Sorts keys whose low halves ascend: only the high ones are looked at.
fn sort(a: &mut [u64], b: &mut [u64]) {
    const BITS: u32 = 11;
    const SIZE: usize = 1 << BITS;
    if a.len() < 1 << 11 {
        a.sort_unstable();
        return;
    }
    let digit = |k: u64, p: usize| (k >> (32 + BITS * p as u32)) as usize & (SIZE - 1);
    let mut count = [[0u32; SIZE]; 3];
    for &k in &*a {
        for (p, c) in count.iter_mut().enumerate() {
            c[digit(k, p)] += 1;
        }
    }
    let (mut from, mut to) = (&mut *a, &mut *b);
    let mut passes = 0;
    for (p, c) in count.iter_mut().enumerate() {
        if c[digit(from[0], p)] as usize == from.len() {
            continue;
        }
        let mut at = 0;
        for c in c.iter_mut() {
            at += std::mem::replace(c, at);
        }
        for &k in &*from {
            let c = &mut c[digit(k, p)];
            to[*c as usize] = k;
            *c += 1;
        }
        std::mem::swap(&mut from, &mut to);
        passes += 1;
    }
    if passes % 2 == 1 {
        a.copy_from_slice(b);
    }
}

/// [`sort`] by halves on several threads.
fn sort_split(a: &mut [u64], b: &mut [u64]) {
    let n = a.len();
    if n <= SPLIT_SORT || looma::current_num_threads() <= 1 {
        return sort(a, b);
    }
    {
        let ((a0, a1), (b0, b1)) = (a.split_at_mut(n / 2), b.split_at_mut(n / 2));
        looma::join(|| sort_split(a0, b0), || sort_split(a1, b1));
    }
    merge(&a[..n / 2], &a[n / 2..], b);
    split_pair(a, b, SPLIT_SORT, &|_, a, b| a.copy_from_slice(b), 0);
}

fn merge(a: &[u64], b: &[u64], out: &mut [u64]) {
    if out.len() > SPLIT_SORT {
        let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
        let i = long.len() / 2;
        let j = short.partition_point(|&k| k < long[i]);
        let (o0, o1) = out.split_at_mut(i + j);
        looma::join(
            || merge(&long[..i], &short[..j], o0),
            || merge(&long[i..], &short[j..], o1),
        );
        return;
    }
    let (mut i, mut j) = (0, 0);
    for o in out {
        // Without a branch: which side is next is a coin toss.
        let (x, y) = (
            a.get(i).copied().unwrap_or(u64::MAX),
            b.get(j).copied().unwrap_or(u64::MAX),
        );
        let left = x <= y;
        *o = if left { x } else { y };
        i += usize::from(left);
        j += usize::from(!left);
    }
}

// --- Segments ---

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn segment(
    x: &[f32],
    limit: usize,
    offsets: &[f32],
    list: &[f32],
    is_max: bool,
    is_int: bool,
    n: usize,
    out: &mut [f32],
) -> Result<()> {
    let at = |s: usize| offsets[s].to_bits() as usize;
    let mut before = 0;
    for s in 0..=n {
        if at(s) < before || at(s) > list.len() {
            return Err(INDEX);
        }
        before = at(s);
    }
    if list.iter().any(|r| r.to_bits() as usize >= limit) {
        return Err(INDEX);
    }
    let w = out.len() / n;
    let row = |j: usize| {
        let r = list[j].to_bits() as usize;
        &x[r * w..(r + 1) * w]
    };
    let work = (list.len() / n + 1) * w * 2;
    par::rows(out, w, work, |first, blk| {
        let mut acc = [0.0f64; SIDE];
        for (i, o) in blk.chunks_exact_mut(w).enumerate() {
            let js = at(first + i)..at(first + i + 1);
            if js.is_empty() {
                o.fill(0.0);
                continue;
            }
            if js.len() == 1 {
                o.copy_from_slice(row(js.start));
                continue;
            }
            if is_int || is_max {
                o.copy_from_slice(row(js.start));
                for j in js.start + 1..js.end {
                    for (o, &x) in o.iter_mut().zip(row(j)) {
                        *o = match (is_max, is_int) {
                            (true, false) => max(*o, x),
                            (true, true) => bits(int(*o).max(int(x))),
                            _ => bits(int(*o).wrapping_add(int(x))),
                        };
                    }
                }
                continue;
            }
            for (c, o) in o.chunks_mut(SIDE).enumerate() {
                let acc = &mut acc[..o.len()];
                acc.fill(0.0);
                for j in js.clone() {
                    for (a, &x) in acc.iter_mut().zip(&row(j)[c * SIDE..]) {
                        *a += f64::from(x);
                    }
                }
                for (o, &a) in o.iter_mut().zip(&*acc) {
                    *o = a as f32;
                }
            }
        }
    });
    Ok(())
}

// --- Fourier transforms ---

#[allow(clippy::cast_possible_truncation)]
fn transform(f: &Fft, inverse: bool, x: &[f32], out: &mut [f32]) -> Result<()> {
    let n = f.len();
    let sign = if inverse { -1.0 } else { 1.0 };
    rows(out, 2 * n, n * 32, |first, blk| {
        scratch(&WAVES, n + f.scratch_len(), |w| {
            let (z, w) = w.split_at_mut(n);
            for (i, o) in blk.chunks_exact_mut(2 * n).enumerate() {
                let x = &x[(first + i) * 2 * n..][..2 * n];
                // The inverse is the transform of the conjugate's conjugate.
                for (z, x) in z.iter_mut().zip(x.as_chunks::<2>().0) {
                    *z = Complex::new(f64::from(x[0]), sign * f64::from(x[1]));
                }
                f.forward(z, w)?;
                for (o, z) in o.as_chunks_mut::<2>().0.iter_mut().zip(&*z) {
                    *o = [z.re as f32, (sign * z.im) as f32];
                }
            }
            Ok(())
        })?
    })
}

// --- Linear algebra, in f64, rounded once ---

/// Runs `f` on `per` elements of scratch for each of `n` matrices, and
/// then `store` on each in turn. `f` says whether it succeeded.
fn each(
    n: usize,
    per: usize,
    work: usize,
    f: impl Fn(usize, &mut [f64], bool) -> bool + Sync,
    mut store: impl FnMut(usize, &[f64]),
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let all = n.checked_mul(per).ok_or(MEMORY)?;
    let failed = AtomicBool::new(false);
    scratch(&WIDE, all, |w| {
        dense::matrices(w, per, work, |i, w, par| {
            if !f(i, w, par) {
                failed.store(true, Ordering::Relaxed);
            }
        });
        for (i, w) in w.chunks_exact(per).enumerate() {
            store(i, w);
        }
    })?;
    if failed.into_inner() {
        return Err(StatError::SingularMatrix);
    }
    Ok(())
}

struct Widen<'a>(&'a mut [f64], &'a [f32]);
struct Narrow<'a>(&'a mut [f32], &'a [f64]);

impl Job for Widen<'_> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        for (o, &x) in self.0.iter_mut().zip(self.1) {
            *o = f64::from(x);
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
impl Job for Narrow<'_> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        for (o, &x) in self.0.iter_mut().zip(self.1) {
            *o = x as f32;
        }
    }
}

/// Elements converted at once.
const SPAN: usize = 1 << 13;

fn widen(o: &mut [f64], x: &[f32]) {
    let n = o.len().min(x.len());
    par::rows(&mut o[..n], SPAN, SPAN, |i, o| {
        simd(Widen(o, &x[i * SPAN..]));
    });
}

fn narrow(o: &mut [f32], x: &[f64]) {
    let n = o.len().min(x.len());
    par::rows(&mut o[..n], SPAN, SPAN, |i, o| {
        simd(Narrow(o, &x[i * SPAN..]));
    });
}

fn cholesky(x: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
    let q = n * n;
    each(
        x.len() / q,
        q,
        n * q / 3,
        |i, w, par| {
            widen(w, &x[i * q..(i + 1) * q]);
            dense::cholesky(w, n, par).is_ok()
        },
        |i, w| narrow(&mut out[i * q..(i + 1) * q], w),
    )
    .map_err(|e| match e {
        StatError::SingularMatrix => StatError::NotPositiveDefinite,
        e => e,
    })
}

fn tri_solve(
    a: &[f32],
    b: &[f32],
    n: usize,
    k: usize,
    upper: bool,
    unit: bool,
    out: &mut [f32],
) -> Result<()> {
    let (q, m) = (n * n, n * k);
    each(
        b.len() / m,
        q + m,
        q * k,
        |i, w, par| {
            let (t, x) = w.split_at_mut(q);
            widen(t, &a[i * q..(i + 1) * q]);
            widen(x, &b[i * m..(i + 1) * m]);
            if unit {
                t.iter_mut().step_by(n + 1).for_each(|d| *d = 1.0);
            }
            dense::tri_solve(t, n, x, k, upper, false, par).is_ok()
        },
        |i, w| narrow(&mut out[i * m..(i + 1) * m], &w[q..]),
    )
}

fn lu(x: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
    let q = n * n;
    let b = x.len() / q;
    let (f, rest) = out.split_at_mut(b * q);
    let (p, s) = rest.split_at_mut(b * n);
    each(
        b,
        q + n + 1,
        n * q,
        |i, w, par| {
            let (l, rest) = w.split_at_mut(q);
            let (p, s) = rest.split_at_mut(n);
            widen(l, &x[i * q..(i + 1) * q]);
            s[0] = dense::lu(l, n, p, par);
            true
        },
        |i, w| {
            narrow(&mut f[i * q..(i + 1) * q], w);
            narrow(&mut p[i * n..(i + 1) * n], &w[q..]);
            narrow(&mut s[i..=i], &w[q + n..]);
        },
    )
}

/// The side of the tiles in which a matrix is transposed.
const TILE: usize = 16;

/// Writes the transpose of the `m × n` matrix `x`.
fn flipped(o: &mut [f64], x: &[f32], m: usize, n: usize) {
    turn(o, x, m, n, f64::from);
}

/// Writes the transpose of the `k × m` matrix `x`.
#[allow(clippy::cast_possible_truncation)]
fn unflipped(o: &mut [f32], x: &[f64], m: usize, k: usize) {
    turn(o, x, k, m, |x| x as f32);
}

/// Writes the transpose of the `m × n` matrix `x`, tile by tile.
fn turn<A: Copy + Sync, B: Send>(
    o: &mut [B],
    x: &[A],
    m: usize,
    n: usize,
    f: impl Fn(A) -> B + Sync,
) {
    if m == 0 || n == 0 {
        return;
    }
    par::rows(&mut o[..n * m], m, 2 * m, |first, o| {
        for (t, o) in o.chunks_mut(TILE * m).enumerate() {
            let j0 = first + t * TILE;
            for i0 in (0..m).step_by(TILE) {
                for (j, o) in o.chunks_exact_mut(m).enumerate() {
                    let o = &mut o[i0..(i0 + TILE).min(m)];
                    let x = x[i0 * n + j0 + j..].iter().step_by(n);
                    for (o, &x) in o.iter_mut().zip(x) {
                        *o = f(x);
                    }
                }
            }
        }
    });
}

fn qr(x: &[f32], m: usize, n: usize, out: &mut [f32]) -> Result<()> {
    let (q, k) = (m * n, m.min(n));
    let b = x.len() / q;
    let (o, r) = out.split_at_mut(b * m * k);
    each(
        b,
        k * m + k * n + q + k,
        4 * q * k,
        |i, w, par| {
            let (qt, rest) = w.split_at_mut(k * m);
            let (r, rest) = rest.split_at_mut(k * n);
            let (at, tau) = rest.split_at_mut(q);
            flipped(at, &x[i * q..(i + 1) * q], m, n);
            dense::qr(at, m, n, qt, r, tau, par);
            true
        },
        |i, w| {
            unflipped(&mut o[i * m * k..(i + 1) * m * k], w, m, k);
            narrow(&mut r[i * k * n..(i + 1) * k * n], &w[k * m..]);
        },
    )
}

fn svd(x: &[f32], m: usize, n: usize, out: &mut [f32]) -> Result<()> {
    let (q, k, l) = (m * n, m.min(n), m.max(n));
    let b = x.len() / q;
    let (u, rest) = out.split_at_mut(b * m * k);
    let (s, vt) = rest.split_at_mut(b * k);
    each(
        b,
        // The singular values, both kinds of vectors as rows, the matrix.
        k + k * l + k * k + q + k,
        20 * q * k,
        |i, w, par| {
            let (s, rest) = w.split_at_mut(k);
            let (long, rest) = rest.split_at_mut(k * l);
            let (short, rest) = rest.split_at_mut(k * k);
            let (at, rest) = rest.split_at_mut(q);
            let e = rest;
            let x = &x[i * q..(i + 1) * q];
            if m >= n {
                flipped(at, x, m, n);
            } else {
                widen(at, x);
            }
            dense::svd_tall(at, l, k, s, long, short, e, par);
            // The left vectors have a positive leading element.
            for (a, b) in long.chunks_exact_mut(l).zip(short.chunks_exact_mut(k)) {
                let (left, right) = if m >= n { (a, b) } else { (b, a) };
                if dense::lead_positive_row(left) {
                    right.iter_mut().for_each(|x| *x = -*x);
                }
            }
            true
        },
        |i, w| {
            narrow(&mut s[i * k..(i + 1) * k], w);
            let (long, short) = w[k..].split_at(k * l);
            let (ut, v) = if m >= n { (long, short) } else { (short, long) };
            unflipped(&mut u[i * m * k..(i + 1) * m * k], ut, m, k);
            narrow(&mut vt[i * k * n..(i + 1) * k * n], v);
        },
    )
}

fn eigh(x: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
    let q = n * n;
    let b = x.len() / q;
    let (o, v) = out.split_at_mut(b * n);
    each(
        b,
        2 * q + 2 * n,
        10 * n * q,
        |i, w, par| {
            let (l, rest) = w.split_at_mut(n);
            let (vt, rest) = rest.split_at_mut(q);
            let (a, e) = rest.split_at_mut(q);
            widen(a, &x[i * q..(i + 1) * q]);
            dense::eigh(a, n, l, vt, e, par);
            true
        },
        |i, w| {
            narrow(&mut o[i * n..(i + 1) * n], w);
            unflipped(&mut v[i * q..(i + 1) * q], &w[n..], n, n);
        },
    )
}

// --- Samplers ---

#[allow(clippy::cast_possible_truncation)]
fn sample(out: &mut [f32], f: impl Fn(usize) -> f64 + Sync) {
    par::rows(out, 1, 100, |first, blk| {
        for (i, o) in blk.iter_mut().enumerate() {
            *o = f(first + i) as f32;
        }
    });
}

/// Tells the streams of the samplers apart.
const GAMMA: u32 = 0x6761_6D6D;
const POISSON: u32 = 0x706F_6973;
/// The rejection loops accept more than half of their draws: they never
/// get here.
const MAX_DRAWS: u32 = 1 << 12;

/// A uniform number in `(0, 1)`.
fn open(w: u32) -> f64 {
    (f64::from(w) + 0.5) / 4_294_967_296.0
}

/// Gamma(α, 1) by Marsaglia and Tsang's method (2000), as mimir draws it.
fn gamma(alpha: f64, seed: u64, i: usize) -> f64 {
    if !(alpha > 0.0) {
        return f64::NAN;
    }
    if alpha.is_infinite() {
        return alpha;
    }
    let draw = |j: u32| philox(seed, i as u64, [j, GAMMA]);
    let (mut a, mut boost) = (alpha, 1.0);
    if alpha < 1.0 {
        a += 1.0;
        boost = (gomath::ln(open(draw(0)[3])) / alpha).exp();
    }
    let d = a - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    for j in 0..MAX_DRAWS {
        let w = draw(j);
        let z = (-2.0 * gomath::ln(open(w[0]))).sqrt() * gomath::sin_cos(2.0 * PI * open(w[1])).1;
        let v = 1.0 + c * z;
        if v <= 0.0 {
            continue;
        }
        let v = v * v * v;
        let (u, z2) = (open(w[2]), z * z);
        if u < 1.0 - 0.0331 * z2 * z2 || gomath::ln(u) < 0.5 * z2 + d * (1.0 - v + gomath::ln(v)) {
            return d * v * boost;
        }
    }
    d * boost
}

/// Poisson(λ): products of uniforms below 10, and Hörmann's transformed
/// rejection (1993) from there on, as mimir draws it.
fn poisson(rate: f64, seed: u64, i: usize) -> f64 {
    if rate == 0.0 {
        return 0.0;
    }
    if !(rate > 0.0) {
        return f64::NAN;
    }
    if rate.is_infinite() {
        return rate;
    }
    let draw = |j: u32| philox(seed, i as u64, [j, POISSON]);
    if rate < 10.0 {
        let (limit, mut p) = ((-rate).exp(), 1.0);
        for j in 0..MAX_DRAWS {
            for (l, w) in (0u32..).zip(draw(j)) {
                p *= open(w);
                if p <= limit {
                    return f64::from(4 * j + l);
                }
            }
        }
        return rate.floor();
    }
    let (root, ln_rate) = (rate.sqrt(), gomath::ln(rate));
    let b = 0.931 + 2.53 * root;
    let a = -0.059 + 0.02483 * b;
    let inv = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    for j in 0..MAX_DRAWS {
        let w = draw(j);
        let (u, v) = (open(w[0]) - 0.5, open(w[1]));
        let us = 0.5 - u.abs();
        let k = ((2.0 * a / us + b) * u + rate + 0.43).floor();
        if us >= 0.07 && v <= vr {
            return k;
        }
        if k < 0.0 || us < 0.013 && v > us {
            continue;
        }
        if gomath::ln(v) + gomath::ln(inv) - gomath::ln(a / (us * us) + b)
            <= -rate + k * ln_rate - crate::special::ln_gamma(k + 1.0)
        {
            return k;
        }
    }
    rate.floor()
}

/// The derivative with respect to `α` of a sample `x` of Gamma(α, 1)
/// that keeps its quantile. Above `α = 1e5` it is that of the
/// Wilson-Hilferty approximation, which is closer than `f32` there.
fn gamma_grad(alpha: f64, x: f64) -> f64 {
    if !(alpha > 0.0) || !(x >= 0.0) || alpha.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return 0.0;
    }
    if alpha > 1e5 {
        let s = 1.0 / (9.0 * alpha);
        let z = ((x / alpha).cbrt() - 1.0 + s) / s.sqrt();
        let r = 1.0 - s + z * s.sqrt();
        return r * r * r + 3.0 * alpha * r * r * (s / alpha - z * s.sqrt() / (2.0 * alpha));
    }
    gamma_sample_grad(alpha, x)
}

//! `f64` matrix products and vector loops for the blocked factorizations.
//!
//! [`mul`] is the BLIS design of [`gemm`](super::gemm) in `f64`. [`View`]
//! and [`Block`] are matrices inside a larger one: a block can be split
//! into disjoint ones, so that a factorization updates one part of a
//! matrix by the product of two others without a copy.
//!
//! This is one of the few modules allowed `unsafe`: blocks of one matrix
//! interleave in memory, so they are pointers with bounds, and the kernels
//! load and store vectors through pointers. A [`View`] or a [`Block`] is
//! only made from a slice that holds it, or from part of another.
#![allow(unsafe_code)]

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::gemm::tile_kernel;
use looma::prelude::*;
use std::cell::Cell;
use std::marker::PhantomData;
use std::ops::Range;

/// A matrix to read: element `(i, j)` is `p[i·rs + j·cs]`.
#[derive(Clone, Copy)]
pub(super) struct View<'a> {
    p: *const f64,
    rows: usize,
    cols: usize,
    rs: usize,
    cs: usize,
    life: PhantomData<&'a f64>,
}
// SAFETY: a view is a shared borrow of the elements it covers.
unsafe impl Send for View<'_> {}
// SAFETY: as above.
unsafe impl Sync for View<'_> {}

impl<'a> View<'a> {
    /// The first `rows` rows of `cols` elements.
    pub(super) fn of(data: &'a [f64], rows: usize, cols: usize) -> Self {
        let data = &data[..rows * cols];
        Self {
            p: data.as_ptr(),
            rows,
            cols,
            rs: cols,
            cs: 1,
            life: PhantomData,
        }
    }

    pub(super) fn t(self) -> Self {
        Self {
            rows: self.cols,
            cols: self.rows,
            rs: self.cs,
            cs: self.rs,
            ..self
        }
    }

    /// The given rows and columns.
    pub(super) fn part(self, r: Range<usize>, c: Range<usize>) -> Self {
        assert!(r.start <= r.end && r.end <= self.rows && c.start <= c.end && c.end <= self.cols);
        Self {
            p: self.p.wrapping_add(r.start * self.rs + c.start * self.cs),
            rows: r.len(),
            cols: c.len(),
            ..self
        }
    }

    #[inline(always)]
    pub(super) fn at(&self, i: usize, j: usize) -> f64 {
        assert!(i < self.rows && j < self.cols);
        // SAFETY: the element lies in the view, whose elements are borrowed.
        unsafe { *self.p.add(i * self.rs + j * self.cs) }
    }

    /// The number of rows.
    pub(super) fn rows_len(&self) -> usize {
        self.rows
    }

    /// Row `i`, whose elements must be adjacent.
    #[inline(always)]
    pub(super) fn line(&self, i: usize) -> &'a [f64] {
        assert!(i < self.rows && (self.cs == 1 || self.cols <= 1));
        // SAFETY: the row lies in the view.
        unsafe { std::slice::from_raw_parts(self.p.add(i * self.rs), self.cols) }
    }
}

/// A matrix to write, whose rows are adjacent elements `ld` apart. It
/// borrows its own elements only, not those between its rows.
pub(super) struct Block<'a> {
    p: *mut f64,
    pub(super) rows: usize,
    pub(super) cols: usize,
    ld: usize,
    life: PhantomData<&'a mut f64>,
}
// SAFETY: a block is a mutable borrow of the elements it covers, which no
// other block covers.
unsafe impl Send for Block<'_> {}
// SAFETY: shared, it only gives out shared borrows.
unsafe impl Sync for Block<'_> {}

impl<'a> Block<'a> {
    /// The first `rows` rows of `cols` elements.
    pub(super) fn of(data: &'a mut [f64], rows: usize, cols: usize) -> Self {
        let data = &mut data[..rows * cols];
        Self {
            p: data.as_mut_ptr(),
            rows,
            cols,
            ld: cols,
            life: PhantomData,
        }
    }

    /// The same block for a shorter time.
    pub(super) fn by(&mut self) -> Block<'_> {
        Block { ..*self }
    }

    pub(super) fn view(&self) -> View<'_> {
        View {
            p: self.p,
            rows: self.rows,
            cols: self.cols,
            rs: self.ld,
            cs: 1,
            life: PhantomData,
        }
    }

    /// The first `i` rows and the others.
    pub(super) fn split_rows(self, i: usize) -> (Self, Self) {
        assert!(i <= self.rows);
        let rest = Self {
            p: self.p.wrapping_add(i * self.ld),
            rows: self.rows - i,
            ..self
        };
        (Self { rows: i, ..self }, rest)
    }

    /// The first `j` columns and the others.
    pub(super) fn split_cols(self, j: usize) -> (Self, Self) {
        assert!(j <= self.cols);
        let rest = Self {
            p: self.p.wrapping_add(j),
            cols: self.cols - j,
            ..self
        };
        (Self { cols: j, ..self }, rest)
    }

    /// The rows from `i` and the columns from `j` on.
    pub(super) fn from(self, i: usize, j: usize) -> Self {
        self.split_rows(i).1.split_cols(j).1
    }

    #[inline(always)]
    pub(super) fn row(&self, i: usize) -> &[f64] {
        assert!(i < self.rows);
        // SAFETY: the row lies in the block, which is borrowed.
        unsafe { std::slice::from_raw_parts(self.p.add(i * self.ld), self.cols) }
    }

    #[inline(always)]
    pub(super) fn row_mut(&mut self, i: usize) -> &mut [f64] {
        assert!(i < self.rows);
        // SAFETY: the row lies in the block, which is borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.p.add(i * self.ld), self.cols) }
    }

    /// Row `i` to write and row `j` to read.
    #[inline(always)]
    pub(super) fn pair(&mut self, i: usize, j: usize) -> (&mut [f64], &[f64]) {
        assert!(i < self.rows && j < self.rows && i != j);
        // SAFETY: both rows lie in the block, and rows do not overlap.
        unsafe {
            (
                std::slice::from_raw_parts_mut(self.p.add(i * self.ld), self.cols),
                std::slice::from_raw_parts(self.p.add(j * self.ld), self.cols),
            )
        }
    }

    pub(super) fn swap_rows(&mut self, i: usize, j: usize) {
        if i == j {
            return;
        }
        assert!(i < self.rows && j < self.rows);
        // SAFETY: as in `pair`.
        let (a, b) = unsafe {
            (
                std::slice::from_raw_parts_mut(self.p.add(i * self.ld), self.cols),
                std::slice::from_raw_parts_mut(self.p.add(j * self.ld), self.cols),
            )
        };
        a.swap_with_slice(b);
    }
}

// --- Vector loops ---

/// A loop to compile for each kind of CPU, with fused multiply-adds if
/// `FMA`. `run` must be `#[inline(always)]`.
pub(super) trait Loop {
    type Out;
    fn run<const FMA: bool>(self) -> Self::Out;
}

/// Runs `l` with the vector units the CPU has.
#[inline]
pub(super) fn simd<L: Loop>(l: L) -> L::Out {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn avx2<L: Loop>(l: L) -> L::Out {
            l.run::<true>()
        }
        #[target_feature(enable = "avx2,fma,avx512f,avx512dq,avx512vl")]
        fn avx512<L: Loop>(l: L) -> L::Out {
            l.run::<true>()
        }
        use std::arch::is_x86_feature_detected as has;
        if has!("avx2") && has!("fma") {
            if has!("avx512f") && has!("avx512dq") && has!("avx512vl") {
                // SAFETY: the CPU has the features.
                return unsafe { avx512(l) };
            }
            // SAFETY: the CPU has the features.
            return unsafe { avx2(l) };
        }
        l.run::<false>()
    }
    // Every 64-bit ARM fuses.
    #[cfg(not(target_arch = "x86_64"))]
    l.run::<{ cfg!(target_arch = "aarch64") }>()
}

/// `a·b + c`.
#[inline(always)]
pub(super) fn fma<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

const V: usize = 8;

/// The scalar products of `y` with the rows `x`.
#[inline(always)]
pub(super) fn dots<const FMA: bool, const N: usize>(x: [&[f64]; N], y: &[f64]) -> [f64; N] {
    let n = y.len();
    let x = x.map(|x| &x[..n]);
    // Two sums each, so that a multiply-add need not wait for the last.
    let mut s = [[[0.0; V]; 2]; N];
    let whole = n - n % (2 * V);
    let mut at = 0;
    while at < whole {
        let y: &[f64; 2 * V] = y[at..].first_chunk().unwrap_or(&[0.0; 2 * V]);
        for (s, x) in s.iter_mut().zip(x) {
            let x: &[f64; 2 * V] = x[at..].first_chunk().unwrap_or(&[0.0; 2 * V]);
            for (h, s) in s.iter_mut().enumerate() {
                for (l, s) in s.iter_mut().enumerate() {
                    *s = fma::<FMA>(x[h * V + l], y[h * V + l], *s);
                }
            }
        }
        at += 2 * V;
    }
    let mut out = [0.0; N];
    for ((o, s), x) in out.iter_mut().zip(&s).zip(x) {
        let mut t = [0.0; V];
        for (l, t) in t.iter_mut().enumerate() {
            *t = s[0][l] + s[1][l];
        }
        let mut r = (t[0] + t[4]) + (t[1] + t[5]) + ((t[2] + t[6]) + (t[3] + t[7]));
        for (x, y) in x[whole..].iter().zip(&y[whole..]) {
            r = fma::<FMA>(*x, *y, r);
        }
        *o = r;
    }
    out
}

/// `y += Σ a·x` over the rows `x`.
#[inline(always)]
pub(super) fn axpys<const FMA: bool, const N: usize>(a: [f64; N], x: [&[f64]; N], y: &mut [f64]) {
    let n = y.len();
    let x = x.map(|x| &x[..n]);
    for (i, y) in y.iter_mut().enumerate() {
        let mut v = *y;
        for (a, x) in a.iter().zip(&x) {
            v = fma::<FMA>(*a, x[i], v);
        }
        *y = v;
    }
}

struct Dot<'a>(&'a [f64], &'a [f64]);
impl Loop for Dot<'_> {
    type Out = f64;
    #[inline(always)]
    fn run<const FMA: bool>(self) -> f64 {
        dots::<FMA, 1>([self.0], self.1)[0]
    }
}

pub(super) fn dot(x: &[f64], y: &[f64]) -> f64 {
    simd(Dot(x, y))
}

struct Axpy<'a>(f64, &'a [f64], &'a mut [f64]);
impl Loop for Axpy<'_> {
    type Out = ();
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        axpys::<FMA, 1>([self.0], [self.1], self.2);
    }
}

pub(super) fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    simd(Axpy(a, x, y));
}

// --- Products ---

struct Kern {
    mr: usize,
    nr: usize,
    kc: usize,
    mc: usize,
    nc: usize,
    tile: unsafe fn(usize, *const f64, *const f64, *mut f64, usize, bool),
}

const MAX_TILE: usize = 14 * 16;

static PORTABLE: Kern = Kern {
    mr: 4,
    nr: 4,
    kc: 192,
    mc: 96,
    nc: 2048,
    tile: tile_portable,
};
#[cfg(target_arch = "x86_64")]
static AVX2: Kern = Kern {
    mr: 6,
    nr: 8,
    kc: 256,
    mc: 96,
    nc: 2048,
    tile: x86::tile_avx2,
};
#[cfg(target_arch = "x86_64")]
static AVX512: Kern = Kern {
    mr: 14,
    nr: 16,
    kc: 256,
    mc: 168,
    nc: 2048,
    tile: x86::tile_avx512,
};
#[cfg(target_arch = "aarch64")]
static NEON: Kern = Kern {
    mr: 6,
    nr: 8,
    kc: 256,
    mc: 96,
    nc: 2048,
    tile: arm::tile_neon,
};

fn kern() -> &'static Kern {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        if has!("avx512f") {
            return &AVX512;
        }
        if has!("avx2") && has!("fma") {
            return &AVX2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return &NEON;
    }
    &PORTABLE
}

/// # Safety
///
/// `a` and `b` must hold `kc` steps of 4 elements, and `c` 4 rows of 4,
/// `ldc` apart.
unsafe fn tile_portable(
    kc: usize,
    a: *const f64,
    b: *const f64,
    c: *mut f64,
    ldc: usize,
    acc: bool,
) {
    let mut r = [[0.0f64; 4]; 4];
    for p in 0..kc {
        // SAFETY: the caller's contract.
        let (x, y) = unsafe {
            (
                &*a.add(p * 4).cast::<[f64; 4]>(),
                &*b.add(p * 4).cast::<[f64; 4]>(),
            )
        };
        for (r, &x) in r.iter_mut().zip(x) {
            for (r, &y) in r.iter_mut().zip(y) {
                *r += x * y;
            }
        }
    }
    for (i, r) in r.iter().enumerate() {
        // SAFETY: the caller's contract.
        let row = unsafe { &mut *c.add(i * ldc).cast::<[f64; 4]>() };
        for (o, &r) in row.iter_mut().zip(r) {
            *o = if acc { *o + r } else { r };
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::tile_kernel;
    use std::arch::x86_64::*;

    tile_kernel!(f64, tile_avx512, "avx512f", 14 x 2 of 8, _mm512_setzero_pd(), _mm512_loadu_pd, _mm512_set1_pd,
        |r, x, y| _mm512_fmadd_pd(x, y, r), _mm512_add_pd, _mm512_storeu_pd);
    tile_kernel!(f64, tile_avx2, "avx2,fma", 6 x 2 of 4, _mm256_setzero_pd(), _mm256_loadu_pd, _mm256_set1_pd,
        |r, x, y| _mm256_fmadd_pd(x, y, r), _mm256_add_pd, _mm256_storeu_pd);
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::tile_kernel;
    use std::arch::aarch64::*;

    tile_kernel!(f64, tile_neon, "neon", 6 x 4 of 2, vdupq_n_f64(0.0), vld1q_f64, vdupq_n_f64,
        |r, x, y| vfmaq_f64(r, x, y), vaddq_f64, vst1q_f64);
}

/// Memory aligned to a cache line, for panels.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f64; 8]);

thread_local! {
    static PACK_A: Cell<Vec<Line>> = const { Cell::new(Vec::new()) };
    static PACK_B: Cell<Vec<Line>> = const { Cell::new(Vec::new()) };
}

/// Calls `f` with `n` elements of the thread's scratch, which grows once,
/// or with `None` if there is no memory. A nested call finds it taken and
/// gets memory of its own.
fn with_scratch<R>(
    cell: &'static std::thread::LocalKey<Cell<Vec<Line>>>,
    n: usize,
    f: impl FnOnce(Option<&mut [f64]>) -> R,
) -> R {
    let mut v = cell.with(Cell::take);
    let lines = n.div_ceil(8);
    if v.len() < lines {
        let more = lines - v.len();
        if v.try_reserve_exact(more).is_err() {
            return f(None);
        }
        v.resize(lines, Line([0.0; 8]));
    }
    // SAFETY: a `Line` is 8 floats without padding, and `n` of them lie
    // in the first `lines`.
    let s = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<f64>(), n) };
    let r = f(Some(s));
    cell.with(|c| c.set(v));
    r
}

struct Pack<'a> {
    dst: &'a mut [f64],
    a: View<'a>,
    mr: usize,
    neg: bool,
}
impl Loop for Pack<'_> {
    type Out = ();
    /// Packs `a` into panels of `mr` rows, zeros past the last, with all
    /// signs flipped if `neg`.
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let Pack { dst, a, mr, neg } = self;
        let kc = a.cols;
        let sign = if neg { -1.0 } else { 1.0 };
        for (q, panel) in dst
            .chunks_exact_mut(mr * kc)
            .enumerate()
            .take(a.rows.div_ceil(mr))
        {
            let i0 = q * mr;
            let part = a.part(i0..(i0 + mr).min(a.rows), 0..kc);
            if part.rows < mr {
                panel.fill(0.0);
            }
            if a.rs == 1 {
                let t = part.t();
                for (p, step) in panel.chunks_exact_mut(mr).enumerate() {
                    for (d, x) in step.iter_mut().zip(t.line(p)) {
                        *d = sign * x;
                    }
                }
            } else if a.cs == 1 {
                // Blocks of columns keep the panel's lines in cache.
                for (b, block) in panel.chunks_mut(mr * 8).enumerate() {
                    for r in 0..part.rows {
                        let x = &part.line(r)[b * 8..];
                        for (d, x) in block[r..].iter_mut().step_by(mr).zip(x) {
                            *d = sign * x;
                        }
                    }
                }
            } else {
                for r in 0..part.rows {
                    for (p, d) in panel[r..].iter_mut().step_by(mr).enumerate() {
                        *d = sign * part.at(r, p);
                    }
                }
            }
        }
    }
}

/// Multiply-adds worth a task of their own.
const TASK: usize = 1 << 17;
/// The most multiply-adds computed without packing.
const SMALL: usize = 1 << 11;

struct Plain<'a>(bool, View<'a>, View<'a>, Block<'a>);
impl Loop for Plain<'_> {
    type Out = ();
    /// Adds the product, or subtracts it, without packing.
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let Plain(neg, a, b, mut c) = self;
        let sign = if neg { -1.0 } else { 1.0 };
        for i in 0..c.rows {
            let row = c.row_mut(i);
            if b.cs == 1 {
                for p in 0..b.rows {
                    axpys::<FMA, 1>([sign * a.at(i, p)], [b.line(p)], row);
                }
            } else {
                for (j, o) in row.iter_mut().enumerate() {
                    let mut s = 0.0;
                    for p in 0..b.rows {
                        s = fma::<FMA>(a.at(i, p), b.at(p, j), s);
                    }
                    *o += sign * s;
                }
            }
        }
    }
}

/// `c += a·b`, or `c -= a·b` if `neg`, or without the old `c` unless
/// `acc`; in parallel if `par`. How the work is split changes no element.
pub(super) fn mul(neg: bool, a: View<'_>, b: View<'_>, mut c: Block<'_>, acc: bool, par: bool) {
    let (m, k, n) = (c.rows, a.cols, c.cols);
    assert!(a.rows == m && b.rows == k && b.cols == n);
    if m == 0 || n == 0 {
        return;
    }
    let work = m * k * n;
    if work <= SMALL || k == 0 {
        if !acc {
            (0..m).for_each(|i| c.row_mut(i).fill(0.0));
        }
        simd(Plain(neg, a, b, c));
        return;
    }
    let threads = if par {
        looma::current_num_threads().min(work / TASK).max(1)
    } else {
        1
    };
    let g = kern();
    let mut j0 = 0;
    while n > j0 {
        let nc = g.nc.min(n - j0);
        let panels = nc.div_ceil(g.nr);
        let mut k0 = 0;
        while k > k0 {
            let kc = g.kc.min(k - k0);
            let size = g.nr * kc;
            let acc = acc || k0 > 0;
            let (a, b) = (
                a.part(0..m, k0..k0 + kc),
                b.part(k0..k0 + kc, j0..j0 + nc).t(),
            );
            let c = c.by().split_cols(j0).1.split_cols(nc).0;
            with_scratch(&PACK_B, panels * size, |bp| {
                let Some(bp) = bp else {
                    slow(neg, a, b.t(), c, acc);
                    return;
                };
                let one = |q: usize, dst: &mut [f64]| {
                    let a = b.part(q * g.nr..((q + 1) * g.nr).min(nc), 0..kc);
                    simd(Pack {
                        dst,
                        a,
                        mr: g.nr,
                        neg: false,
                    });
                };
                if threads > 1 && panels * size >= 1 << 14 {
                    bp.par_chunks_mut(size)
                        .enumerate()
                        .for_each(|(q, p)| one(q, p));
                } else {
                    bp.chunks_mut(size).enumerate().for_each(|(q, p)| one(q, p));
                }
                let rows = m
                    .div_ceil(threads * if threads > 1 { 2 } else { 1 })
                    .next_multiple_of(g.mr)
                    .min(g.mc);
                let job = Product {
                    g,
                    neg,
                    acc,
                    bp,
                    rows,
                    // Wide enough that the rows' packing pays.
                    width: if threads > 1 {
                        (nc.div_ceil(threads)).next_multiple_of(g.nr).max(8 * g.nr)
                    } else {
                        nc
                    },
                };
                if threads > 1 {
                    // The other threads may take all the work this time, but
                    // not the next.
                    let room = rows.min(m).next_multiple_of(g.mr) * kc;
                    with_scratch(&PACK_A, room, |_| ());
                }
                job.go(a, c, 0, threads > 1);
            });
            k0 += kc;
        }
        j0 += nc;
    }
}

/// The product when there is no memory to pack it.
fn slow(neg: bool, a: View<'_>, b: View<'_>, mut c: Block<'_>, acc: bool) {
    if !acc {
        (0..c.rows).for_each(|i| c.row_mut(i).fill(0.0));
    }
    simd(Plain(neg, a, b, c));
}

struct Product<'a> {
    g: &'static Kern,
    neg: bool,
    acc: bool,
    bp: &'a [f64],
    rows: usize,
    width: usize,
}

impl Product<'_> {
    /// Halves the output, down to a block of rows, or if there are too few
    /// of these, of columns.
    fn go(&self, a: View<'_>, c: Block<'_>, first: usize, par: bool) {
        let g = self.g;
        if c.rows > self.rows {
            let h = c.rows.div_ceil(self.rows) / 2 * self.rows;
            let (m, k) = (c.rows, a.cols);
            let (u, d) = c.split_rows(h);
            let (au, ad) = (a.part(0..h, 0..k), a.part(h..m, 0..k));
            if par {
                looma::join(
                    || self.go(au, u, first, true),
                    || self.go(ad, d, first, true),
                );
            } else {
                self.go(au, u, first, false);
                self.go(ad, d, first, false);
            }
            return;
        }
        if par && c.cols > self.width && c.rows * a.cols * c.cols > 2 * TASK {
            let h = (c.cols / 2).next_multiple_of(g.nr);
            let (l, r) = c.split_cols(h);
            looma::join(
                || self.go(a, l, first, true),
                || self.go(a, r, first + h / g.nr, true),
            );
            return;
        }
        let kc = a.cols;
        with_scratch(&PACK_A, c.rows.next_multiple_of(g.mr) * kc, |ap| {
            if let Some(ap) = ap {
                simd(Pack {
                    dst: ap,
                    a,
                    mr: g.mr,
                    neg: self.neg,
                });
                self.block(ap, kc, c, first);
            } else {
                self.unpacked(a, c, first);
            }
        });
    }

    /// The product of the packed `ap` and the panels of `b` from `first`.
    fn block(&self, ap: &[f64], kc: usize, mut c: Block<'_>, first: usize) {
        let g = self.g;
        let mut tmp = [0.0f64; MAX_TILE];
        for q in 0..c.cols.div_ceil(g.nr) {
            let b = &self.bp[(first + q) * g.nr * kc..][..g.nr * kc];
            let n = g.nr.min(c.cols - q * g.nr);
            for (p, a) in ap.chunks_exact(g.mr * kc).enumerate() {
                let m = g.mr.min(c.rows - p * g.mr);
                if m == g.mr && n == g.nr {
                    let at = c.p.wrapping_add(p * g.mr * c.ld + q * g.nr);
                    // SAFETY: the panels hold `kc` steps each, by the
                    // slicing above, and the block `m` rows of `n` here.
                    unsafe { (g.tile)(kc, a.as_ptr(), b.as_ptr(), at, c.ld, self.acc) };
                    continue;
                }
                // SAFETY: as above, and `tmp` holds the largest tile.
                unsafe {
                    (g.tile)(kc, a.as_ptr(), b.as_ptr(), tmp.as_mut_ptr(), g.nr, false);
                }
                for (i, t) in tmp.chunks_exact(g.nr).enumerate().take(m) {
                    let row = &mut c.row_mut(p * g.mr + i)[q * g.nr..][..n];
                    for (o, &t) in row.iter_mut().zip(t) {
                        *o = if self.acc { *o + t } else { t };
                    }
                }
            }
        }
    }

    /// As [`block`](Self::block), but `a` is not packed.
    fn unpacked(&self, a: View<'_>, mut c: Block<'_>, first: usize) {
        let (nr, kc) = (self.g.nr, a.cols);
        let sign = if self.neg { -1.0 } else { 1.0 };
        for i in 0..c.rows {
            for (j, o) in c.row_mut(i).iter_mut().enumerate() {
                let b = &self.bp[(first + j / nr) * nr * kc..][..nr * kc];
                let s: f64 = (0..kc).map(|p| a.at(i, p) * b[p * nr + j % nr]).sum();
                *o = if self.acc { *o + sign * s } else { sign * s };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_of_every_size_match_the_definition() {
        let v = |n: usize, s: usize| -> Vec<f64> {
            (0..n).map(|i| ((i * 7 + s) % 13) as f64 - 6.0).collect()
        };
        for (m, k, n) in [
            (1, 1, 1),
            (3, 5, 2),
            (15, 17, 33),
            (14, 300, 16),
            (100, 32, 101),
            (200, 270, 130),
            (31, 64, 500),
        ] {
            for case in 0..16 {
                let (neg, acc) = (case & 1 == 1, case & 2 == 2);
                let (ta, tb) = (case & 4 == 4, case & 8 == 8);
                let (a, b) = (v(m * k, 1), v(k * n, 2));
                let va = if ta {
                    View::of(&a, k, m).t()
                } else {
                    View::of(&a, m, k)
                };
                let vb = if tb {
                    View::of(&b, n, k).t()
                } else {
                    View::of(&b, k, n)
                };
                // Inside a larger matrix, whose edges must stay.
                let mut c = v((m + 2) * (n + 3), 3);
                let old = c.clone();
                let block = Block::of(&mut c, m + 2, n + 3);
                let block = block.from(1, 2).split_rows(m).0.split_cols(n).0;
                mul(neg, va, vb, block, acc, case % 3 != 0);
                for i in 0..m + 2 {
                    for j in 0..n + 3 {
                        let at = i * (n + 3) + j;
                        let mut w = old[at];
                        if (1..=m).contains(&i) && (2..n + 2).contains(&j) {
                            let s: f64 = (0..k).map(|p| va.at(i - 1, p) * vb.at(p, j - 2)).sum();
                            let s = if neg { -s } else { s };
                            w = if acc { w + s } else { s };
                        }
                        assert_eq!(c[at].to_bits(), (w + 0.0).to_bits(), "{m} {k} {n} {case}");
                    }
                }
            }
        }
    }

    #[test]
    fn loops_match_the_definition() {
        for n in [0, 1, 7, 16, 47, 200] {
            let x: Vec<f64> = (0..n).map(|i| (i % 7) as f64 - 3.0).collect();
            let y: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
            let want: f64 = x.iter().zip(&y).map(|(x, y)| x * y).sum();
            assert!((dot(&x, &y) - want).abs() < 1e-12);
            let mut z = y.clone();
            axpy(2.0, &x, &mut z);
            assert!((0..n).all(|i| (z[i] - y[i] - 2.0 * x[i]).abs() < 1e-12));
        }
    }
}

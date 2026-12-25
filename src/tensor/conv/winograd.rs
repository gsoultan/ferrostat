//! Winograd's F(2×2, 3×3): each 2×2 tile of the output takes 16 products
//! of a transformed 4×4 tile of the image with the transformed 3×3
//! weights, instead of 36. Over the channels these are 16 matrix products,
//! which the kernels of [`gemm`](super::super::gemm) compute.
//!
//! In one dimension, with tiles `d` of the image and weights `g`:
//!
//! ```text
//! Bᵀd = (d0 − d2, d1 + d2, d2 − d1, d1 − d3)
//! G g = (g0, (g0 + g1 + g2)/2, (g0 − g1 + g2)/2, g2)
//! Aᵀm = (m0 + m1 + m2, m1 − m2 − m3)
//! ```

use super::{
    add_parts, block_range, each, pack, parts, split_parts, tasks, tile, with_scratch, Conv,
    Failed, Kern, Mat, Out, Result, PACK_A, PACK_B,
};
use looma::prelude::*;

/// Lanes the transforms work on at a time.
const L: usize = 16;
type V = [f32; L];

/// Elements a block's transformed tiles may take, to stay in cache.
const BLOCK: usize = 1 << 17;
/// Elements between the 16 matrices, so that they do not fall on the same
/// cache sets.
const SKEW: usize = 16;

/// Vectors of [`L`] elements.
///
/// The methods of the SIMD ones must run on a CPU that has the features;
/// they are only named by the functions of [`simd!`], which check.
trait Simd: Copy {
    type V: Copy;
    /// Elements `i..i + L` of `s`.
    fn at(s: &[f32], i: usize) -> Self::V;
    fn put(s: &mut [f32], i: usize, v: Self::V);
    fn add(a: Self::V, b: Self::V) -> Self::V;
    fn sub(a: Self::V, b: Self::V) -> Self::V;
    /// The elements at even and at odd places of `s[i..i + 2·L]`.
    fn halves(s: &[f32], i: usize) -> [Self::V; 2];
    /// Undoes `halves`.
    fn join(s: &mut [f32], i: usize, v: [Self::V; 2]);
}

#[derive(Clone, Copy)]
struct Plain;

impl Simd for Plain {
    type V = V;
    #[inline(always)]
    fn at(s: &[f32], i: usize) -> V {
        let mut v = [0.0; L];
        v.copy_from_slice(&s[i..i + L]);
        v
    }
    #[inline(always)]
    fn put(s: &mut [f32], i: usize, v: V) {
        s[i..i + L].copy_from_slice(&v);
    }
    #[inline(always)]
    fn add(a: V, b: V) -> V {
        std::array::from_fn(|i| a[i] + b[i])
    }
    #[inline(always)]
    fn sub(a: V, b: V) -> V {
        std::array::from_fn(|i| a[i] - b[i])
    }
    #[inline(always)]
    fn halves(s: &[f32], i: usize) -> [V; 2] {
        let s = &s[i..i + 2 * L];
        [
            std::array::from_fn(|i| s[2 * i]),
            std::array::from_fn(|i| s[2 * i + 1]),
        ]
    }
    #[inline(always)]
    fn join(s: &mut [f32], i: usize, [a, b]: [V; 2]) {
        for (j, s) in s[i..i + 2 * L]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            *s = [a[j], b[j]];
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Simd, L};
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(super) struct Avx512;

    impl Simd for Avx512 {
        type V = __m512;
        #[inline(always)]
        fn at(s: &[f32], i: usize) -> __m512 {
            // SAFETY: the slice holds 16 elements; the CPU has AVX-512, as
            // the trait asks. So below.
            unsafe { _mm512_loadu_ps(s[i..i + L].as_ptr()) }
        }
        #[inline(always)]
        fn put(s: &mut [f32], i: usize, v: __m512) {
            // SAFETY: as above.
            unsafe { _mm512_storeu_ps(s[i..i + L].as_mut_ptr(), v) }
        }
        #[inline(always)]
        fn add(a: __m512, b: __m512) -> __m512 {
            // SAFETY: as above.
            unsafe { _mm512_add_ps(a, b) }
        }
        #[inline(always)]
        fn sub(a: __m512, b: __m512) -> __m512 {
            // SAFETY: as above.
            unsafe { _mm512_sub_ps(a, b) }
        }
        #[inline(always)]
        fn halves(s: &[f32], i: usize) -> [__m512; 2] {
            let (a, b) = (Self::at(s, i), Self::at(s, i + L));
            // SAFETY: as above.
            unsafe {
                let even =
                    _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
                let odd =
                    _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
                [
                    _mm512_permutex2var_ps(a, even, b),
                    _mm512_permutex2var_ps(a, odd, b),
                ]
            }
        }
        #[inline(always)]
        fn join(s: &mut [f32], i: usize, [a, b]: [__m512; 2]) {
            // SAFETY: as above.
            let (l, h) = unsafe {
                let lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
                let hi =
                    _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
                (
                    _mm512_permutex2var_ps(a, lo, b),
                    _mm512_permutex2var_ps(a, hi, b),
                )
            };
            Self::put(s, i, l);
            Self::put(s, i + L, h);
        }
    }

    #[derive(Clone, Copy)]
    pub(super) struct Avx2;

    impl Simd for Avx2 {
        type V = [__m256; 2];
        #[inline(always)]
        fn at(s: &[f32], i: usize) -> [__m256; 2] {
            let s = &s[i..i + L];
            // SAFETY: the slice holds 16 elements; the CPU has AVX2, as the
            // trait asks. So below.
            unsafe {
                [
                    _mm256_loadu_ps(s.as_ptr()),
                    _mm256_loadu_ps(s[8..].as_ptr()),
                ]
            }
        }
        #[inline(always)]
        fn put(s: &mut [f32], i: usize, v: [__m256; 2]) {
            let s = &mut s[i..i + L];
            // SAFETY: as above.
            unsafe {
                _mm256_storeu_ps(s.as_mut_ptr(), v[0]);
                _mm256_storeu_ps(s[8..].as_mut_ptr(), v[1]);
            }
        }
        #[inline(always)]
        fn add(a: [__m256; 2], b: [__m256; 2]) -> [__m256; 2] {
            // SAFETY: as above.
            unsafe { [_mm256_add_ps(a[0], b[0]), _mm256_add_ps(a[1], b[1])] }
        }
        #[inline(always)]
        fn sub(a: [__m256; 2], b: [__m256; 2]) -> [__m256; 2] {
            // SAFETY: as above.
            unsafe { [_mm256_sub_ps(a[0], b[0]), _mm256_sub_ps(a[1], b[1])] }
        }
        #[inline(always)]
        fn halves(s: &[f32], i: usize) -> [[__m256; 2]; 2] {
            let (a, b) = (Self::at(s, i), Self::at(s, i + L));
            // SAFETY: as above.
            let split = |v: [__m256; 2]| unsafe {
                let e = _mm256_shuffle_ps::<0x88>(v[0], v[1]);
                let o = _mm256_shuffle_ps::<0xdd>(v[0], v[1]);
                [e, o].map(|v| _mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(_mm256_castps_pd(v))))
            };
            let (a, b) = (split(a), split(b));
            [[a[0], b[0]], [a[1], b[1]]]
        }
        #[inline(always)]
        fn join(s: &mut [f32], i: usize, [a, b]: [[__m256; 2]; 2]) {
            for h in 0..2 {
                // SAFETY: as above.
                let v = unsafe {
                    let (l, u) = (
                        _mm256_unpacklo_ps(a[h], b[h]),
                        _mm256_unpackhi_ps(a[h], b[h]),
                    );
                    [
                        _mm256_permute2f128_ps::<0x20>(l, u),
                        _mm256_permute2f128_ps::<0x31>(l, u),
                    ]
                };
                Self::put(s, i + h * L, v);
            }
        }
    }
}

/// Copies `s` to the start of `d`, in vectors that overlap at the end.
#[inline(always)]
fn copy<S: Simd>(d: &mut [f32], s: &[f32]) {
    let n = s.len();
    let d = &mut d[..n];
    if n >= L {
        for i in (0..n - L).step_by(L) {
            S::put(d, i, S::at(s, i));
        }
        S::put(d, n - L, S::at(s, n - L));
    } else {
        for (d, &s) in d.iter_mut().zip(s) {
            *d = s;
        }
    }
}

/// Copies rows `y0..y0 + rows` and columns `x0..x0 + cols` of a plane of
/// `[h, w]`, zero outside it, one after another.
#[inline(always)]
fn patch<S: Simd>(
    plane: &[f32],
    [h, w]: [usize; 2],
    [y0, x0]: [isize; 2],
    [rows, cols]: [usize; 2],
    dst: &mut [f32],
) {
    let dst = &mut dst[..rows * cols];
    let lo = (-x0).max(0).unsigned_abs().min(cols);
    let hi = (w.cast_signed() - x0)
        .clamp(0, cols.cast_signed())
        .unsigned_abs()
        .max(lo);
    let end = y0 + rows.cast_signed();
    if y0 < 0 || end > h.cast_signed() || lo > 0 || hi < cols {
        dst.fill(0.0);
    }
    if lo == hi {
        return;
    }
    for y in y0.max(0)..end.min(h.cast_signed()) {
        let from = y.unsigned_abs() * w + (x0 + lo.cast_signed()).unsigned_abs();
        let to = (y - y0).unsigned_abs() * cols + lo;
        copy::<S>(&mut dst[to..], &plane[from..from + (hi - lo)]);
    }
}

/// `Bᵀ` times the four elements of a column of a tile, from `at` on.
#[inline(always)]
fn lines_of<S: Simd>(x: &[f32], rs: usize, at: usize) -> [S::V; 4] {
    let (a, b) = (S::at(x, at), S::at(x, at + rs));
    let (c, d) = (S::at(x, at + 2 * rs), S::at(x, at + 3 * rs));
    [S::sub(a, c), S::add(b, c), S::sub(c, b), S::sub(b, d)]
}

/// `A` times the two elements of a column of the output's gradient.
#[inline(always)]
fn halves_of<S: Simd>(x: &[f32], rs: usize, at: usize) -> [S::V; 4] {
    let (a, b) = (S::at(x, at), S::at(x, at + rs));
    [a, S::add(a, b), S::sub(a, b), S::sub(S::sub(b, b), b)]
}

/// Where transformed tiles go: element `(ch, s)` of matrix `ξ` at
/// `ξ·xs + s/nr·pan + ch·nr + s%nr`. Rows may be overwritten past their
/// end by a vector, so channels are written in order, and panels are
/// [`spare`] channels longer than they need to be.
#[derive(Clone, Copy)]
struct Lay {
    xs: usize,
    nr: usize,
    pan: usize,
}

/// Channels of `nr` elements that hold what a vector writes past the last.
fn spare(nr: usize) -> usize {
    (L - 1).div_ceil(nr)
}

simd! {
    /// Transforms the image tiles of tile rows `r0..r1` of channel `ch` in
    /// `plane` into slots `s0..`. In `tmp`, sums of one kind of all the
    /// lines lie together, even lines apart from odd ones, so that short
    /// rows of tiles fill vectors together.
    fn image_tiles<S>(plane: &[f32], cv: &Conv, r0: usize, r1: usize, tw: usize, tmp: &mut [f32], v: &mut [f32], lay: Lay, ch: usize, s0: usize) {
        let (rows, cols) = (r1 - r0, 2 * tw + 2);
        let size = (rows + 1) * tw + 2 * L;
        let (sums, img) = tmp.split_at_mut(8 * size);
        let from = [
            (2 * r0).cast_signed() - cv.pad[1].cast_signed(),
            -cv.pad[2].cast_signed(),
        ];
        patch::<S>(plane, [cv.i[1], cv.i[2]], from, [2 * rows + 2, cols], img);
        for y in 0..2 * rows + 2 {
            let to = (y & 1) * 4 * size + y / 2 * tw;
            for t in (0..tw).step_by(L) {
                let p = &img[y * cols + 2 * t..];
                let ([e, o], [e1, o1]) = (S::halves(p, 0), S::halves(p, 2));
                S::put(sums, to + t, S::sub(e, e1));
                S::put(sums, to + size + t, S::add(o, e1));
                S::put(sums, to + 2 * size + t, S::sub(e1, o));
                S::put(sums, to + 3 * size + t, S::sub(o, o1));
            }
        }
        let (even, odd) = sums.split_at(4 * size);
        for x in 0..4 {
            let (e, o) = (&even[x * size..][..size], &odd[x * size..][..size]);
            let mut i = 0;
            while i < rows * tw {
                let s = s0 + i;
                let to = s / lay.nr * lay.pan + ch * lay.nr + s % lay.nr;
                // The next row of tiles starts two lines on.
                let (y0, y1, y2, y3) = (S::at(e, i), S::at(o, i), S::at(e, i + tw), S::at(o, i + tw));
                S::put(v, x * lay.xs + to, S::sub(y0, y2));
                S::put(v, (4 + x) * lay.xs + to, S::add(y1, y2));
                S::put(v, (8 + x) * lay.xs + to, S::sub(y2, y1));
                S::put(v, (12 + x) * lay.xs + to, S::sub(y1, y3));
                i += L.min(lay.nr - s % lay.nr);
            }
        }
    }

    /// Transforms a row of `tw` tiles of the image, whose pixels hold `w`
    /// channels each, `rs` elements from one line to the next: element
    /// `(t, c)` of matrix `ξ` at `v[ξ·xs + t·w + c]`. Vectors run past the
    /// last pixel and tile where `w` is less than one.
    fn image_channels<S>(x: &[f32], rs: usize, w: usize, tw: usize, v: &mut [f32], xs: usize) {
        for k in (0..w).step_by(L) {
            // Tiles share two columns.
            let (mut c0, mut c1) = (lines_of::<S>(x, rs, k), lines_of::<S>(x, rs, w + k));
            for t in 0..tw {
                let at = (2 * t + 2) * w + k;
                let (c2, c3) = (lines_of::<S>(x, rs, at), lines_of::<S>(x, rs, at + w));
                for y in 0..4 {
                    let to = 4 * y * xs + t * w + k;
                    S::put(v, to, S::sub(c0[y], c2[y]));
                    S::put(v, to + xs, S::add(c1[y], c2[y]));
                    S::put(v, to + 2 * xs, S::sub(c2[y], c1[y]));
                    S::put(v, to + 3 * xs, S::sub(c1[y], c3[y]));
                }
                (c0, c1) = (c2, c3);
            }
        }
    }

    /// The adjoint of the output transform: the tiles of the output's
    /// gradient, as [`image_channels`].
    fn grad_channels<S>(x: &[f32], rs: usize, w: usize, tw: usize, v: &mut [f32], xs: usize) {
        for k in (0..w).step_by(L) {
            for t in 0..tw {
                let at = 2 * t * w + k;
                let (c0, c1) = (halves_of::<S>(x, rs, at), halves_of::<S>(x, rs, at + w));
                for y in 0..4 {
                    let (a, b) = (c0[y], c1[y]);
                    let to = 4 * y * xs + t * w + k;
                    S::put(v, to, a);
                    S::put(v, to + xs, S::add(a, b));
                    S::put(v, to + 2 * xs, S::sub(a, b));
                    S::put(v, to + 3 * xs, S::sub(S::sub(b, b), b));
                }
            }
        }
    }

    /// Transforms the products of `rows` rows of `tw` tiles, element `t` of
    /// matrix `ξ` at `m[ξ·ms + t]`, into rows of `ow` of the output, which
    /// may end after an odd number of them.
    fn output_tiles<S>(m: &[f32], ms: usize, tw: usize, tmp: &mut [f32], out: &mut [f32], ow: usize) {
        let rows = out.len().div_ceil(2 * ow);
        let size = rows * tw + L;
        let sums = &mut tmp[..4 * size];
        for i in (0..rows * tw).step_by(L) {
            // No closure here: one may not be compiled for the vectors.
            let none = S::at(m, i);
            let (mut top, mut low) = ([none; 4], [none; 4]);
            for x in 0..4 {
                let at = x * ms + i;
                let (a, b) = (S::at(m, at), S::at(m, at + 4 * ms));
                let (c, d) = (S::at(m, at + 8 * ms), S::at(m, at + 12 * ms));
                top[x] = S::add(S::add(a, b), c);
                low[x] = S::sub(S::sub(b, c), d);
            }
            for (y, [a, b, c, d]) in [top, low].into_iter().enumerate() {
                S::put(sums, 2 * y * size + i, S::add(S::add(a, b), c));
                S::put(sums, (2 * y + 1) * size + i, S::sub(S::sub(b, c), d));
            }
        }
        for (y, line) in out.chunks_exact_mut(ow).enumerate() {
            let e = 2 * (y & 1) * size + y / 2 * tw;
            for t in (0..tw).step_by(L) {
                let v = [S::at(sums, e + t), S::at(sums, e + size + t)];
                let line = &mut line[2 * t..];
                if line.len() >= 2 * L {
                    S::join(line, 0, v);
                } else {
                    let mut both = [0.0f32; 2 * L];
                    S::join(&mut both, 0, v);
                    copy::<S>(line, &both[..line.len()]);
                }
            }
        }
    }

    /// Transforms the weights of up to 16 output channels and one input
    /// channel: `g[k]` holds window element `k` of each.
    fn weight_panel(g: &[V; 9], u: &mut [f32], us: usize, mr: usize) {
        let mut t = [[[0.0f32; L]; 3]; 4];
        for x in 0..3 {
            let (a, b, c) = (&g[x], &g[3 + x], &g[6 + x]);
            t[0][x] = *a;
            t[1][x] = std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 2.0);
            t[2][x] = std::array::from_fn(|i| (a[i] - b[i] + c[i]) / 2.0);
            t[3][x] = *c;
        }
        for (y, t) in t.iter().enumerate() {
            let [a, b, c] = t;
            let all: [V; 4] = [
                *a,
                std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 2.0),
                std::array::from_fn(|i| (a[i] - b[i] + c[i]) / 2.0),
                *c,
            ];
            for (x, v) in all.iter().enumerate() {
                u[(4 * y + x) * us..][..mr].copy_from_slice(&v[..mr]);
            }
        }
    }
}

/// Elements of scratch the transforms of `rows` rows of `tw` tiles take.
fn temporary(rows: usize, tw: usize) -> usize {
    // Reads and writes run up to two vectors past a line.
    8 * ((rows + 1) * tw + 2 * L) + (2 * rows + 2) * (2 * tw + 2) + 2 * L + 2
}

/// The rows of tiles of all images, split into blocks.
struct Blocks {
    th: usize,
    tw: usize,
    rows: usize,
    count: usize,
}

fn blocks(cv: &Conv, count: usize) -> Blocks {
    let (th, tw) = (cv.o[1].div_ceil(2), cv.o[2].div_ceil(2));
    let rows = cv.n * th;
    Blocks {
        th,
        tw,
        rows,
        count: count.clamp(1, rows),
    }
}

impl Blocks {
    /// The most rows of a block.
    fn most(&self) -> usize {
        self.rows.div_ceil(self.count)
    }

    /// Calls `f(image, r0, r1, first slot)` for the tile rows of block `b`.
    fn each(&self, b: usize, mut f: impl FnMut(usize, usize, usize, usize)) -> usize {
        let r = block_range(b, self.rows, self.count);
        let mut at = r.start;
        while at < r.end {
            let (n, r0) = (at / self.th, at % self.th);
            let len = (self.th - r0).min(r.end - at);
            f(n, r0, r0 + len, (at - r.start) * self.tw);
            at += len;
        }
        r.len() * self.tw
    }
}

/// The convolution, or with `flip` one of weights stored `[g, c, m, k]`,
/// their windows reversed.
pub(super) fn forward(
    g: &Kern,
    cv: &Conv,
    x: &[f32],
    w: &[f32],
    flip: bool,
    out: &mut [f32],
) -> Result<()> {
    let panels = cv.m.div_ceil(g.mr);
    // Matrix ξ of a group, as panels of `mr` output channels.
    let us = panels * cv.c * g.mr + SKEW;
    let failed = Failed::default();
    let tiles = cv.o[1].div_ceil(2) * cv.o[2].div_ceil(2) * cv.n;
    let work = 16 * cv.g * cv.m * cv.c * tiles;
    let want = tasks(work).div_ceil(2 * cv.g);
    let most = (BLOCK / (8 * (cv.c + cv.m))).max(2 * g.nr);
    let b = blocks(cv, want.max(tiles.div_ceil(most)).min(tiles.div_ceil(g.nr)));
    // Blocks of output channels too where there are few tiles.
    let across = want.div_ceil(b.count).min(panels);
    with_scratch(&PACK_A, cv.g * 16 * us, |u| {
        let one = |(grp, u): (usize, &mut [f32])| weights(cv, w, flip, g, grp, u, us);
        u.par_chunks_mut(16 * us).enumerate().for_each(one);
        let u: &[f32] = u;
        let out = Out(out.as_mut_ptr());
        let units = b.count * cv.g * across;
        let task = |t: usize| {
            let (blk, grp, q) = (t / across / cv.g, t / across % cv.g, t % across);
            let p = block_range(q, panels, across);
            let slots = (b.most() * b.tw).next_multiple_of(g.nr);
            let xs = slots / g.nr * (g.kc.min(cv.c) + spare(g.nr)) * g.nr + SKEW;
            let chans = p.len() * g.mr;
            let ms = chans * slots + SKEW;
            let nt = temporary(b.most(), b.tw);
            with_scratch(&PACK_B, 16 * xs + 16 * ms + nt, |s| {
                let (v, s) = s.split_at_mut(16 * xs);
                let (m, tmp) = s.split_at_mut(16 * ms);
                block(
                    cv,
                    x,
                    g,
                    &b,
                    blk,
                    grp,
                    &u[grp * 16 * us..],
                    us,
                    p,
                    v,
                    xs,
                    m,
                    ms,
                    tmp,
                    out,
                );
            })
        };
        if units > 1 && tasks(work) > 1 {
            failed.note(each(0, units, &task));
        } else {
            failed.note((0..units).try_for_each(task));
        }
    })?;
    failed.done()
}

/// The transformed weights of group `grp`: element `(o, i)` of matrix `ξ`
/// at `ξ·us + (o/mr·c + i)·mr + o%mr`.
fn weights(cv: &Conv, w: &[f32], flip: bool, g: &Kern, grp: usize, u: &mut [f32], us: usize) {
    for m0 in (0..cv.m).step_by(g.mr) {
        let rows = g.mr.min(cv.m - m0);
        for c in 0..cv.c {
            let mut t = [[0.0f32; L]; 9];
            for i in 0..rows {
                let from = if flip {
                    ((grp * cv.c + c) * cv.m + m0 + i) * 9
                } else {
                    ((grp * cv.m + m0 + i) * cv.c + c) * 9
                };
                for (k, &v) in w[from..from + 9].iter().enumerate() {
                    t[if flip { 8 - k } else { k }][i] = v;
                }
            }
            weight_panel(&t, &mut u[(m0 * cv.c) + c * g.mr..], us, g.mr);
        }
    }
}

/// Computes output channel panels `p` of group `grp` for block `blk`.
#[allow(clippy::too_many_arguments)]
fn block(
    cv: &Conv,
    x: &[f32],
    g: &Kern,
    b: &Blocks,
    blk: usize,
    grp: usize,
    u: &[f32],
    us: usize,
    p: std::ops::Range<usize>,
    v: &mut [f32],
    xs: usize,
    m: &mut [f32],
    ms: usize,
    tmp: &mut [f32],
    out: Out,
) {
    let plane = cv.i[1] * cv.i[2];
    let mut pad = 0;
    for k0 in (0..cv.c).step_by(g.kc) {
        let kc = g.kc.min(cv.c - k0);
        let lay = Lay {
            xs,
            nr: g.nr,
            pan: (kc + spare(g.nr)) * g.nr,
        };
        // Channel by channel, as `Lay` asks.
        for c in 0..kc {
            let used = b.each(blk, |n, r0, r1, s0| {
                let img = &x[((n * cv.g + grp) * cv.c + k0 + c) * plane..][..plane];
                image_tiles(img, cv, r0, r1, b.tw, tmp, v, lay, c, s0);
            });
            pad = used.next_multiple_of(g.nr);
        }
        for xi in 0..16 {
            for q in 0..pad / g.nr {
                let bp = &v[xi * xs + q * lay.pan..][..kc * g.nr];
                for (i, o) in p.clone().enumerate() {
                    let ap = &u[xi * us + (o * cv.c + k0) * g.mr..];
                    let c = &mut m[xi * ms + i * g.mr * pad + q * g.nr..];
                    tile(g, ap, bp, kc, c, pad, [g.mr, g.nr], k0 > 0);
                }
            }
        }
    }
    let (oh, ow) = (cv.o[1], cv.o[2]);
    for o in p.start * g.mr..(p.end * g.mr).min(cv.m) {
        let row = (o - p.start * g.mr) * pad;
        b.each(blk, |n, r0, r1, s0| {
            let at = ((n * cv.g + grp) * cv.m + o) * oh * ow;
            let lines = 2 * r0..oh.min(2 * r1);
            // SAFETY: rows of a plane of the output, whose length
            // `Conv::check` compared. Each group, output channel and row of
            // tiles is of one task.
            let out = unsafe {
                std::slice::from_raw_parts_mut(out.at(at + lines.start * ow), lines.len() * ow)
            };
            output_tiles(&m[row + s0..], ms, b.tw, tmp, out, ow);
        });
    }
}

/// Panels of transformed tiles, `w` channels each: element `(t, c)` of
/// matrix `ξ` of panel `q` at `ξ·xs + q·pan + t·w + c`.
#[derive(Clone, Copy)]
struct Panels {
    w: usize,
    pan: usize,
    xs: usize,
}

impl Panels {
    fn new(w: usize, count: usize, tiles: usize) -> Self {
        // The last tile's vector may run past it.
        let pan = (tiles * w + L).next_multiple_of(L);
        Self {
            w,
            pan,
            xs: count * pan + SKEW,
        }
    }
}

/// The planes of an image or of the output's gradient, and what one row of
/// tiles reads of them.
struct Planes<'a> {
    data: &'a [f32],
    /// Channels of a group.
    c: usize,
    size: [usize; 2],
    pad: [usize; 2],
    /// Lines and columns a tile reads past its own two.
    more: usize,
    turn: fn(&[f32], usize, usize, usize, &mut [f32], usize),
}

impl Planes<'_> {
    /// Elements of scratch [`Planes::fill`] takes for `rows` rows of `tw`
    /// tiles in panels of `w` channels.
    fn scratch(&self, rows: usize, tw: usize, w: usize) -> usize {
        let lines = 2 * rows + self.more;
        lines * (self.size[1] + 2 * tw + self.more) * w + 2 * L
    }

    /// Transforms the tiles of block `blk` of channels `c` of group `grp`
    /// of `g`, the first the start of a panel, into `v`. Returns how many
    /// tiles there are.
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &self,
        b: &Blocks,
        blk: usize,
        [grp, g]: [usize; 2],
        c: std::ops::Range<usize>,
        v: &mut [f32],
        lay: Panels,
        tmp: &mut [f32],
    ) -> usize {
        let ([h, wide], w, tw) = (self.size, lay.w, b.tw);
        let cols = 2 * tw + self.more;
        b.each(blk, |n, r0, r1, s0| {
            // The lines read, `top` of them above the image.
            let lines = 2 * (r1 - r0) + self.more;
            let y0 = (2 * r0).saturating_sub(self.pad[0]);
            let top = self.pad[0].saturating_sub(2 * r0).min(lines);
            let held = h.saturating_sub(y0).min(lines - top);
            let left = self.pad[1].min(cols);
            let whole = held == lines && left == 0 && cols == wide;
            let span = held * wide * w;
            for (q, i) in c.clone().step_by(w).enumerate() {
                let (src, patch) = tmp.split_at_mut(if whole { span + L } else { span });
                let rows = w.min(c.end - i);
                let at = ((n * g + grp) * self.c + i) * h * wide + y0 * wide;
                if held > 0 {
                    let planes = Mat {
                        off: at,
                        ..Mat::rows(self.data, h * wide)
                    };
                    pack(&mut src[..span], planes, rows, held * wide, w);
                }
                let from: &[f32] = if whole {
                    src
                } else {
                    let patch = &mut patch[..lines * cols * w + L];
                    patch.fill(0.0);
                    let len = wide.min(cols - left) * w;
                    for y in 0..held {
                        let to = ((top + y) * cols + left) * w;
                        patch[to..to + len].copy_from_slice(&src[y * wide * w..][..len]);
                    }
                    patch
                };
                for r in 0..r1 - r0 {
                    let to = q * lay.pan + (s0 + r * tw) * w;
                    let from = &from[2 * r * cols * w..];
                    (self.turn)(from, cols * w, w, tw, &mut v[to..], lay.xs);
                }
            }
        })
    }
}

pub(super) fn weight_grad(
    g: &Kern,
    cv: &Conv,
    x: &[f32],
    dy: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (mp, cp) = (cv.m.div_ceil(g.mr), cv.c.div_ceil(g.nr));
    let (cell, line) = (g.mr * g.nr, 16 * mp * g.mr * g.nr);
    // The transformed sums, by group, panel of image channels, matrix and
    // panel of output channels.
    let size = cv.g * cp * line;
    let parts = parts(cv, size);
    let tiles = cv.o[1].div_ceil(2) * cv.o[2].div_ceil(2) * cv.n;
    let work = 16 * cv.g * cv.m * cv.c * tiles;
    let split = tasks(work).div_ceil(parts).min(cv.g * cp);
    let step = (cv.g * cp).div_ceil(split);
    let most = (BLOCK / (8 * (cv.c + cv.m))).max(64).min(g.kc);
    let b = blocks(cv, tiles.div_ceil(most).max(parts));
    let image = Planes {
        data: x,
        c: cv.c,
        size: [cv.i[1], cv.i[2]],
        pad: [cv.pad[1], cv.pad[2]],
        more: 2,
        turn: image_channels,
    };
    let grad = Planes {
        data: dy,
        c: cv.m,
        size: [cv.o[1], cv.o[2]],
        pad: [0, 0],
        more: 0,
        turn: grad_channels,
    };
    let failed = Failed::default();
    with_scratch(&PACK_A, parts * size, |sums| {
        let task = |part: usize, q0: usize, acc: &mut [f32]| {
            let slots = b.most() * b.tw;
            let bs = Panels::new(g.nr, cp.min(acc.len() / line), slots);
            let gs = Panels::new(g.mr, mp, slots);
            let nt = image
                .scratch(b.most(), b.tw, g.nr)
                .max(grad.scratch(b.most(), b.tw, g.mr));
            failed.note(with_scratch(&PACK_B, 16 * (bs.xs + gs.xs) + nt, |s| {
                let (v, s) = s.split_at_mut(16 * bs.xs);
                let (d, tmp) = s.split_at_mut(16 * gs.xs);
                let mut first = true;
                for blk in block_range(part, b.count, parts) {
                    // Runs of panels that lie in one group.
                    let (mut q, end) = (q0, q0 + acc.len() / line);
                    while q < end {
                        let grp = q / cp;
                        let to = end.min((grp + 1) * cp);
                        let c0 = q % cp * g.nr;
                        let c1 = (c0 + (to - q) * g.nr).min(cv.c);
                        image.fill(&b, blk, [grp, cv.g], c0..c1, v, bs, tmp);
                        let tiles = grad.fill(&b, blk, [grp, cv.g], 0..cv.m, d, gs, tmp);
                        for xi in 0..16 {
                            for i in 0..to - q {
                                let bp = &v[xi * bs.xs + i * bs.pan..];
                                let acc = &mut acc[(q - q0 + i) * line + xi * mp * cell..];
                                for (p, c) in acc.chunks_mut(cell).take(mp).enumerate() {
                                    let ap = &d[xi * gs.xs + p * gs.pan..];
                                    tile(g, ap, bp, tiles, c, g.nr, [g.mr, g.nr], !first);
                                }
                            }
                        }
                        q = to;
                    }
                    first = false;
                }
            }));
        };
        split_parts(sums, size, line, step, parts * split > 1, &task);
        add_parts(sums, size);
        let sums: &[f32] = sums;
        out.par_chunks_mut(cv.c * 9)
            .enumerate()
            .for_each(|(r, row)| {
                let (grp, o) = (r / cv.m, r % cv.m);
                for (c, w) in row.as_chunks_mut::<9>().0.iter_mut().enumerate() {
                    let base = (grp * cp + c / g.nr) * line + o * g.nr + c % g.nr;
                    let d: [[f32; 4]; 4] = std::array::from_fn(|y| {
                        std::array::from_fn(|x| sums[base + (4 * y + x) * mp * cell])
                    });
                    // Gᵀ d G.
                    let t: [[f32; 4]; 3] = [
                        std::array::from_fn(|x| d[0][x] + (d[1][x] + d[2][x]) / 2.0),
                        std::array::from_fn(|x| (d[1][x] - d[2][x]) / 2.0),
                        std::array::from_fn(|x| (d[1][x] + d[2][x]) / 2.0 + d[3][x]),
                    ];
                    for (w, t) in w.as_chunks_mut::<3>().0.iter_mut().zip(&t) {
                        w[0] = t[0] + (t[1] + t[2]) / 2.0;
                        w[1] = (t[1] - t[2]) / 2.0;
                        w[2] = (t[1] + t[2]) / 2.0 + t[3];
                    }
                }
            });
    })?;
    failed.done()
}

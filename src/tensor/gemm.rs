//! `f32` matrix products by the BLIS design.
//!
//! Slices of `a` and `b`, [`Kern::kc`] deep, are packed into contiguous
//! panels, `mr` rows of `a` and `nr` columns of `b` each, and a kernel
//! computes one `mr × nr` tile of the output per pair of panels while its
//! sums stay in registers. Packing reads any strides, so a transposed
//! operand costs what a plain one does. The kernels are written for
//! AVX-512, AVX2 with FMA and NEON, and picked at run time.
//!
//! How the output is split between threads changes no element's sum, so a
//! result does not depend on the number of threads. It does depend on the
//! CPU in its last bits: the SIMD kernels round once per multiply and add,
//! the portable one twice.
//!
//! This is one of the few modules allowed `unsafe`: the kernels load and
//! store vectors through pointers, and threads write disjoint tiles of one
//! output. [`gemm`] checks that every element it will touch lies in the
//! slices it was given, before anything else.
#![allow(unsafe_code)]

use crate::error::{Result, StatError};
use looma::prelude::*;
use std::cell::Cell;

/// A strided matrix: element `(i, j)` is `data[off + i·rs + j·cs]`.
#[derive(Clone, Copy)]
pub(crate) struct Mat<'a> {
    pub(crate) data: &'a [f32],
    pub(crate) off: usize,
    pub(crate) rs: isize,
    pub(crate) cs: isize,
}

impl<'a> Mat<'a> {
    /// Rows of `cols` adjacent elements.
    pub(crate) fn rows(data: &'a [f32], cols: usize) -> Self {
        Self {
            data,
            off: 0,
            rs: cols.cast_signed(),
            cs: 1,
        }
    }

    pub(crate) fn t(self) -> Self {
        Self {
            rs: self.cs,
            cs: self.rs,
            ..self
        }
    }

    fn holds(&self, m: usize, n: usize) -> bool {
        let reach = |len: usize, s: isize| (len.cast_signed() - 1).checked_mul(s);
        let (Some(a), Some(b)) = (reach(m, self.rs), reach(n, self.cs)) else {
            return false;
        };
        let Ok(off) = isize::try_from(self.off) else {
            return false;
        };
        let lo = off
            .checked_add(a.min(0))
            .and_then(|v| v.checked_add(b.min(0)));
        let hi = off
            .checked_add(a.max(0))
            .and_then(|v| v.checked_add(b.max(0)));
        matches!((lo, hi), (Some(lo), Some(hi)) if lo >= 0 && hi < self.data.len().cast_signed())
    }

    /// The matrix from element `(i, j)` on.
    #[inline]
    fn from(&self, i: usize, j: usize) -> Self {
        let d = i
            .cast_signed()
            .wrapping_mul(self.rs)
            .wrapping_add(j.cast_signed().wrapping_mul(self.cs));
        Self {
            off: self.off.wrapping_add_signed(d),
            ..*self
        }
    }
}

/// Computes a tile: `c (+)= a · b` for panels `kc` deep.
type Tile = unsafe fn(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool);

/// A kernel and the block sizes that suit it.
pub(super) struct Kern {
    pub(super) mr: usize,
    pub(super) nr: usize,
    pub(super) kc: usize,
    mc: usize,
    nc: usize,
    tile: Tile,
}

const MAX_TILE: usize = 14 * 32;

pub(super) static PORTABLE: Kern = Kern {
    mr: 4,
    nr: 8,
    kc: 256,
    mc: 128,
    nc: 2048,
    tile: tile_portable,
};
#[cfg(target_arch = "x86_64")]
static AVX2: Kern = Kern {
    mr: 6,
    nr: 16,
    kc: 256,
    mc: 144,
    nc: 4080,
    tile: tile_avx2,
};
#[cfg(target_arch = "x86_64")]
static AVX512: Kern = Kern {
    mr: 14,
    nr: 32,
    kc: 384,
    mc: 280,
    nc: 4096,
    tile: tile_avx512,
};
#[cfg(target_arch = "aarch64")]
static NEON: Kern = Kern {
    mr: 6,
    nr: 16,
    kc: 256,
    mc: 144,
    nc: 4080,
    tile: tile_neon,
};

#[inline]
pub(super) fn kern() -> &'static Kern {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return &AVX512;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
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
/// `a` and `b` must hold `kc` steps of 4 and 8 elements, and `c` 4 rows
/// of 8, `ldc` apart.
unsafe fn tile_portable(
    kc: usize,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
    acc: bool,
) {
    let mut r = [[0.0f32; 8]; 4];
    for p in 0..kc {
        // SAFETY: the caller's contract.
        let (x, y) = unsafe {
            (
                &*a.add(p * 4).cast::<[f32; 4]>(),
                &*b.add(p * 8).cast::<[f32; 8]>(),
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
        let row = unsafe { &mut *c.add(i * ldc).cast::<[f32; 8]>() };
        for (o, &r) in row.iter_mut().zip(r) {
            *o = if acc { *o + r } else { r };
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! tile_kernel {
    ($t:ty, $name:ident, $feat:literal, $mr:literal x $regs:literal of $lanes:literal,
     $zero:expr, $load:path, $splat:path, $fma:expr, $add:path, $store:path) => {
        /// # Safety
        ///
        /// The CPU must have the features, `a` and `b` must hold `kc`
        /// steps of a panel, and `c` the rows of a tile, `ldc` apart.
        #[target_feature(enable = $feat)]
        pub(super) unsafe fn $name(
            kc: usize,
            a: *const $t,
            b: *const $t,
            c: *mut $t,
            ldc: usize,
            acc: bool,
        ) {
            // SAFETY: the caller's contract covers every access: `a` and
            // `b` are read below `kc` steps, `c` within its rows.
            unsafe {
                let mut r = [[$zero; $regs]; $mr];
                for p in 0..kc {
                    let mut y = [$zero; $regs];
                    for (j, y) in y.iter_mut().enumerate() {
                        *y = $load(b.add(p * $regs * $lanes + j * $lanes));
                    }
                    for (i, r) in r.iter_mut().enumerate() {
                        let x = $splat(*a.add(p * $mr + i));
                        for (r, &y) in r.iter_mut().zip(&y) {
                            *r = $fma(*r, x, y);
                        }
                    }
                }
                for (i, r) in r.iter().enumerate() {
                    for (j, &r) in r.iter().enumerate() {
                        let o = c.add(i * ldc + j * $lanes);
                        $store(o, if acc { $add($load(o), r) } else { r });
                    }
                }
            }
        }
    };
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) use tile_kernel;

/// A kernel that takes the rows of one operand from where they lie.
#[cfg(target_arch = "x86_64")]
macro_rules! stream_kernel {
    ($name:ident, $feat:literal, $mr:literal of $lanes:literal,
     $zero:expr, $load:path, $splat:path, $fma:expr, $store:path, $soon:path) => {
        /// The products of rows of `w`, `rs` elements apart, with a panel
        /// `x` of `kc` steps, each into a row of `r`. Asks for the rows after
        /// those if `next`.
        ///
        /// # Safety
        ///
        /// The CPU must have the features, `w` must hold the rows, `kc`
        /// elements each, `x` its steps of `V` vectors and `r` as many rows
        /// of them.
        #[target_feature(enable = $feat)]
        pub(super) unsafe fn $name<const V: usize>(
            kc: usize,
            w: *const f32,
            rs: usize,
            x: *const f32,
            r: *mut f32,
            next: bool,
        ) {
            let mut t = [[$zero; V]; $mr];
            for p0 in (0..kc).step_by(16) {
                if next {
                    for i in 0..$mr {
                        $soon(w.wrapping_add(i * rs + p0), $mr * rs);
                    }
                }
                for p in p0..kc.min(p0 + 16) {
                    // SAFETY: the caller's contract covers every access: each
                    // is below `kc` steps, and in the rows there are.
                    unsafe {
                        let mut y = [$zero; V];
                        for (j, y) in y.iter_mut().enumerate() {
                            *y = $load(x.add((p * V + j) * $lanes));
                        }
                        for (i, t) in t.iter_mut().enumerate() {
                            let x = $splat(*w.add(i * rs + p));
                            for (t, &y) in t.iter_mut().zip(&y) {
                                *t = $fma(*t, x, y);
                            }
                        }
                    }
                }
            }
            for (i, t) in t.iter().enumerate() {
                for (j, &t) in t.iter().enumerate() {
                    // SAFETY: as above.
                    unsafe { $store(r.add((i * V + j) * $lanes), t) };
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    tile_kernel!(f32, tile_avx512, "avx512f", 14 x 2 of 16, _mm512_setzero_ps(), _mm512_loadu_ps, _mm512_set1_ps,
        |r, x, y| _mm512_fmadd_ps(x, y, r), _mm512_add_ps, _mm512_storeu_ps);
    tile_kernel!(f32, tile_avx2, "avx2,fma", 6 x 2 of 8, _mm256_setzero_ps(), _mm256_loadu_ps, _mm256_set1_ps,
        |r, x, y| _mm256_fmadd_ps(x, y, r), _mm256_add_ps, _mm256_storeu_ps);

    /// # Safety
    ///
    /// The CPU must have the feature, `a` hold `rows × kc` elements,
    /// adjacent along its rows, and `panel` `kc` steps of `mr ≥ rows`.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn flip16(
        panel: &mut [f32],
        a: super::Mat<'_>,
        rows: usize,
        kc: usize,
        mr: usize,
    ) -> usize {
        let blocks = kc / 16;
        for r0 in (0..rows).step_by(16) {
            let lanes = (rows - r0).min(16);
            let keep: __mmask16 = if lanes == 16 {
                u16::MAX
            } else {
                (1 << lanes) - 1
            };
            for b in 0..blocks {
                let mut r = [_mm512_setzero_ps(); 16];
                for (i, r) in r.iter_mut().enumerate().take(lanes) {
                    let o = a.from(r0 + i, b * 16).off;
                    // SAFETY: columns `16b..16b + 16` of a row of `a`.
                    *r = unsafe { _mm512_loadu_ps(a.data.as_ptr().add(o)) };
                }
                let r = turned(r);
                for (i, &r) in r.iter().enumerate() {
                    // SAFETY: lanes `r0..r0 + lanes`, below `mr`, of step
                    // `16b + i`; the mask leaves out the rest.
                    unsafe {
                        _mm512_mask_storeu_ps(
                            panel.as_mut_ptr().add((b * 16 + i) * mr + r0),
                            keep,
                            r,
                        );
                    }
                }
            }
        }
        blocks * 16
    }

    /// # Safety
    ///
    /// As [`flip16`].
    #[target_feature(enable = "avx,avx2")]
    pub(super) unsafe fn flip8(
        panel: &mut [f32],
        a: super::Mat<'_>,
        rows: usize,
        kc: usize,
        mr: usize,
    ) -> usize {
        let blocks = kc / 8;
        for r0 in (0..rows).step_by(8) {
            let lanes = (rows - r0).min(8);
            let on: [i32; 8] = std::array::from_fn(|i| -i32::from(i < lanes));
            // SAFETY: `on` holds eight integers.
            let keep = unsafe { _mm256_loadu_si256(on.as_ptr().cast()) };
            for b in 0..blocks {
                let mut r = [_mm256_setzero_ps(); 8];
                for (i, r) in r.iter_mut().enumerate().take(lanes) {
                    let o = a.from(r0 + i, b * 8).off;
                    // SAFETY: columns `8b..8b + 8` of a row of `a`.
                    *r = unsafe { _mm256_loadu_ps(a.data.as_ptr().add(o)) };
                }
                let mut t = r;
                for i in 0..4 {
                    t[2 * i] = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]);
                    t[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]);
                }
                for i in 0..2 {
                    r[4 * i] = _mm256_shuffle_ps::<0x44>(t[4 * i], t[4 * i + 2]);
                    r[4 * i + 1] = _mm256_shuffle_ps::<0xee>(t[4 * i], t[4 * i + 2]);
                    r[4 * i + 2] = _mm256_shuffle_ps::<0x44>(t[4 * i + 1], t[4 * i + 3]);
                    r[4 * i + 3] = _mm256_shuffle_ps::<0xee>(t[4 * i + 1], t[4 * i + 3]);
                }
                for i in 0..4 {
                    t[i] = _mm256_permute2f128_ps::<0x20>(r[i], r[4 + i]);
                    t[4 + i] = _mm256_permute2f128_ps::<0x31>(r[i], r[4 + i]);
                }
                for (i, &t) in t.iter().enumerate() {
                    // SAFETY: lanes `r0..r0 + lanes`, below `mr`, of step
                    // `8b + i`; the mask leaves out the rest.
                    unsafe {
                        _mm256_maskstore_ps(panel.as_mut_ptr().add((b * 8 + i) * mr + r0), keep, t);
                    }
                }
            }
        }
        blocks * 8
    }

    /// The columns of the matrix whose rows are `r`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn turned(mut r: [__m512; 16]) -> [__m512; 16] {
        let mut t = r;
        for i in 0..8 {
            t[2 * i] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]);
            t[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]);
        }
        for i in 0..4 {
            let q =
                [t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]].map(|v| _mm512_castps_pd(v));
            r[4 * i] = _mm512_castpd_ps(_mm512_unpacklo_pd(q[0], q[2]));
            r[4 * i + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(q[0], q[2]));
            r[4 * i + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(q[1], q[3]));
            r[4 * i + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(q[1], q[3]));
        }
        for i in 0..4 {
            t[i] = _mm512_shuffle_f32x4::<0x88>(r[i], r[4 + i]);
            t[4 + i] = _mm512_shuffle_f32x4::<0xdd>(r[i], r[4 + i]);
            t[8 + i] = _mm512_shuffle_f32x4::<0x88>(r[8 + i], r[12 + i]);
            t[12 + i] = _mm512_shuffle_f32x4::<0xdd>(r[8 + i], r[12 + i]);
        }
        for i in 0..4 {
            r[i] = _mm512_shuffle_f32x4::<0x88>(t[i], t[8 + i]);
            r[4 + i] = _mm512_shuffle_f32x4::<0x88>(t[4 + i], t[12 + i]);
            r[8 + i] = _mm512_shuffle_f32x4::<0xdd>(t[i], t[8 + i]);
            r[12 + i] = _mm512_shuffle_f32x4::<0xdd>(t[4 + i], t[12 + i]);
        }
        r
    }

    /// `R` rows of a product, `V` vectors wide, from both matrices where they
    /// lie: steps of `a` are `acs` apart and its rows `ars`, steps of `b`
    /// `brs`. The last vector has the columns in `keep`.
    ///
    /// # Safety
    ///
    /// The CPU must have the feature, `a` hold `R` rows of `k` steps, `b` `k`
    /// steps and `c` `R` rows, `ldc` apart, of those columns.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn in_place16<const R: usize, const V: usize>(
        k: usize,
        a: *const f32,
        [ars, acs]: [isize; 2],
        b: *const f32,
        brs: usize,
        c: *mut f32,
        ldc: usize,
        keep: __mmask16,
        acc: bool,
    ) {
        let mut t = [[_mm512_setzero_ps(); V]; R];
        let mask = |j: usize| if j + 1 == V { keep } else { u16::MAX };
        for p in 0..k {
            // SAFETY: the caller's contract covers step `p` of each; the mask
            // leaves out columns past the last.
            unsafe {
                let mut y = [_mm512_setzero_ps(); V];
                for (j, y) in y.iter_mut().enumerate() {
                    *y = _mm512_maskz_loadu_ps(mask(j), b.add(p * brs + j * 16));
                }
                let a = a.wrapping_offset(p.cast_signed() * acs);
                for (i, t) in t.iter_mut().enumerate() {
                    let x = _mm512_set1_ps(*a.wrapping_offset(i.cast_signed() * ars));
                    for (t, &y) in t.iter_mut().zip(&y) {
                        *t = _mm512_fmadd_ps(x, y, *t);
                    }
                }
            }
        }
        for (i, t) in t.iter().enumerate() {
            for (j, &t) in t.iter().enumerate() {
                // SAFETY: as above.
                unsafe {
                    let o = c.add(i * ldc + j * 16);
                    let t = if acc {
                        _mm512_add_ps(_mm512_maskz_loadu_ps(mask(j), o), t)
                    } else {
                        t
                    };
                    _mm512_mask_storeu_ps(o, mask(j), t);
                }
            }
        }
    }

    stream_kernel!(stream_avx512, "avx512f", 14 of 16, _mm512_setzero_ps(), _mm512_loadu_ps, _mm512_set1_ps,
        |r, x, y| _mm512_fmadd_ps(x, y, r), _mm512_storeu_ps, soon);
    stream_kernel!(stream_avx2, "avx2,fma", 6 of 8, _mm256_setzero_ps(), _mm256_loadu_ps, _mm256_set1_ps,
        |r, x, y| _mm256_fmadd_ps(x, y, r), _mm256_storeu_ps, soon);

    /// Writes the first `cols` of 14 rows `r` of 16 as columns to `rows`
    /// rows at `c`, `ldc` apart, or adds them.
    ///
    /// # Safety
    ///
    /// The CPU must have the feature, `r` must hold those rows, `step`
    /// elements apart, and `c` be valid for the rows; at most 16 rows and 14
    /// columns.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn put16(
        r: *const f32,
        step: usize,
        c: *mut f32,
        ldc: usize,
        [rows, cols]: [usize; 2],
        acc: bool,
    ) {
        let mut v = [_mm512_setzero_ps(); 16];
        for (i, v) in v.iter_mut().enumerate().take(cols) {
            // SAFETY: the caller's contract.
            *v = unsafe { _mm512_loadu_ps(r.add(i * step)) };
        }
        let keep: __mmask16 = (1 << cols) - 1;
        for (i, &v) in turned(v).iter().enumerate().take(rows) {
            // SAFETY: the caller's contract; the mask leaves out columns past
            // the last.
            unsafe {
                let o = c.add(i * ldc);
                let v = if acc {
                    _mm512_add_ps(_mm512_maskz_loadu_ps(keep, o), v)
                } else {
                    v
                };
                _mm512_mask_storeu_ps(o, keep, v);
            }
        }
    }

    /// The sums of the lanes of each, the high half onto the low one until
    /// one is left.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn sums8(v: [__m256; 4]) -> [f32; 4] {
        let mut q = [_mm_setzero_ps(); 4];
        for (q, v) in q.iter_mut().zip(v) {
            *q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        }
        let [a, b, c, d] = q;
        let (ab, ba) = (_mm_unpacklo_ps(a, b), _mm_unpackhi_ps(a, b));
        let (cd, dc) = (_mm_unpacklo_ps(c, d), _mm_unpackhi_ps(c, d));
        let (ab, cd) = (_mm_add_ps(ab, ba), _mm_add_ps(cd, dc));
        let s = _mm_add_ps(_mm_movelh_ps(ab, cd), _mm_movehl_ps(cd, ab));
        let mut o = [0.0; 4];
        // SAFETY: `o` holds one vector.
        unsafe { _mm_storeu_ps(o.as_mut_ptr(), s) };
        o
    }

    /// As [`sums8`].
    #[inline]
    #[target_feature(enable = "avx512f,avx2,fma")]
    fn sums16(v: [__m512; 4]) -> [f32; 4] {
        let mut h = [_mm256_setzero_ps(); 4];
        for (h, v) in h.iter_mut().zip(v) {
            let high = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)));
            *h = _mm256_add_ps(_mm512_castps512_ps256(v), high);
        }
        sums8(h)
    }

    /// Asks for the memory `ahead` elements after `p`, which need not be any.
    #[inline(always)]
    fn soon(p: *const f32, ahead: usize) {
        // SAFETY: a prefetch reads nothing and never faults.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(ahead).cast()) };
    }

    /// The products of each `y`, in turn, with each `x`, over the length
    /// of the first `x`, which all have. Asks for what lies `ahead` elements
    /// after the `y`, unless that is 0.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) fn dots16(x: [&[f32]; 4], y: [&[f32]; 4], ahead: usize) -> [[f32; 4]; 4] {
        let n = x[0].len();
        let (x, y) = (x.map(|x| &x[..n]), y.map(|y| &y[..n]));
        let mut r = [[_mm512_setzero_ps(); 4]; 4];
        let mut step = |a: [__m512; 4], b: [__m512; 4]| {
            for (r, b) in r.iter_mut().zip(b) {
                for (r, a) in r.iter_mut().zip(a) {
                    *r = _mm512_fmadd_ps(a, b, *r);
                }
            }
        };
        // SAFETY: `at + 16` is at most the length of every slice.
        let load = |s: &[f32], at: usize| unsafe { _mm512_loadu_ps(s.as_ptr().add(at)) };
        for p in 0..n / 16 {
            if ahead > 0 {
                y.iter().for_each(|y| soon(y[16 * p..].as_ptr(), ahead));
            }
            step(x.map(|x| load(x, 16 * p)), y.map(|y| load(y, 16 * p)));
        }
        let at = n / 16 * 16;
        if at < n {
            let part = |s: &[f32]| {
                let mut l = [0.0f32; 16];
                l[..n - at].copy_from_slice(&s[at..]);
                load(&l, 0)
            };
            step(x.map(part), y.map(part));
        }
        r.map(|r| sums16(r))
    }

    macro_rules! dots {
        ($name:ident, $feat:literal, $lanes:literal, $zero:expr, $load:path, $fma:path, $add:path, $sum:path) => {
            /// `x` times each `y`, over `x`'s length, which every `y` has.
            /// Asks for what lies `ahead` elements after the `y`, unless
            /// that is 0.
            #[target_feature(enable = $feat)]
            pub(super) fn $name(x: &[f32], y: [&[f32]; 4], ahead: usize) -> [f32; 4] {
                let y = y.map(|y| &y[..x.len()]);
                let mut r = [[$zero; 2]; 4];
                let steps = x.len() / (2 * $lanes);
                for p in 0..steps {
                    for h in 0..2 {
                        let at = (2 * p + h) * $lanes;
                        if ahead > 0 {
                            y.iter().for_each(|y| soon(y[at..].as_ptr(), ahead));
                        }
                        // SAFETY: `at + lanes` is at most the length of `x`
                        // and of every `y`.
                        unsafe {
                            let v = $load(x.as_ptr().add(at));
                            for (r, y) in r.iter_mut().zip(&y) {
                                r[h] = $fma(v, $load(y.as_ptr().add(at)), r[h]);
                            }
                        }
                    }
                }
                // The rest, a vector at a time, the last one with zeros past
                // the end; then halves onto halves.
                let tail = steps * 2 * $lanes;
                let mut v = [$zero; 4];
                for (v, r) in v.iter_mut().zip(&r) {
                    *v = $add(r[0], r[1]);
                }
                for at in (tail..x.len()).step_by($lanes) {
                    let left = x.len() - at;
                    if left >= $lanes {
                        // SAFETY: as above.
                        unsafe {
                            let x = $load(x.as_ptr().add(at));
                            for (v, y) in v.iter_mut().zip(&y) {
                                *v = $fma(x, $load(y.as_ptr().add(at)), *v);
                            }
                        }
                    } else {
                        let mut l = [[0.0f32; $lanes]; 5];
                        l[0][..left].copy_from_slice(&x[at..]);
                        for (l, y) in l[1..].iter_mut().zip(&y) {
                            l[..left].copy_from_slice(&y[at..]);
                        }
                        // SAFETY: each holds one vector.
                        unsafe {
                            let x = $load(l[0].as_ptr());
                            for (v, y) in v.iter_mut().zip(&l[1..]) {
                                *v = $fma(x, $load(y.as_ptr()), *v);
                            }
                        }
                    }
                }
                $sum(v)
            }
        };
    }
    dots!(
        dots_avx512,
        "avx512f,avx2,fma",
        16,
        _mm512_setzero_ps(),
        _mm512_loadu_ps,
        _mm512_fmadd_ps,
        _mm512_add_ps,
        sums16
    );
    dots!(
        dots_avx2,
        "avx2,fma",
        8,
        _mm256_setzero_ps(),
        _mm256_loadu_ps,
        _mm256_fmadd_ps,
        _mm256_add_ps,
        sums8
    );
}
#[cfg(target_arch = "x86_64")]
use x86::{dots_avx2, dots_avx512, in_place16, stream_avx2, stream_avx512, tile_avx2, tile_avx512};

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    tile_kernel!(f32, tile_neon, "neon", 6 x 4 of 4, vdupq_n_f32(0.0), vld1q_f32, vdupq_n_f32,
        |r, x, y| vfmaq_f32(r, x, y), vaddq_f32, vst1q_f32);
}
#[cfg(target_arch = "aarch64")]
use arm::tile_neon;

/// Memory aligned to a cache line, for panels.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(super) struct Line([f32; 16]);

thread_local! {
    pub(super) static PACK_A: Cell<Vec<Line>> = const { Cell::new(Vec::new()) };
    pub(super) static PACK_B: Cell<Vec<Line>> = const { Cell::new(Vec::new()) };
}

/// Calls `f` with `n` elements of the thread's scratch, which grows once.
/// A nested call finds it taken and gets memory of its own.
pub(super) fn with_scratch<R>(
    cell: &'static std::thread::LocalKey<Cell<Vec<Line>>>,
    n: usize,
    f: impl FnOnce(&mut [f32]) -> R,
) -> Result<R> {
    let mut v = cell.with(Cell::take);
    let lines = n.div_ceil(16);
    if v.len() < lines {
        let more = lines - v.len();
        if v.try_reserve_exact(more).is_err() {
            return Err(StatError::InvalidParameter("out of memory"));
        }
        v.resize(lines, Line([0.0; 16]));
    }
    // SAFETY: a `Line` is 16 floats without padding, and `n` of them lie
    // in the first `lines`.
    let s = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<f32>(), n) };
    let r = f(s);
    cell.with(|c| c.set(v));
    Ok(r)
}

/// Transposes as many whole vectors of the first `rows` rows of `a`, whose
/// elements are adjacent, into `panel` as it can, and returns how many of
/// the `kc` columns it did.
fn flip(panel: &mut [f32], a: Mat<'_>, rows: usize, kc: usize, mr: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        // Every row must hold its `kc` elements, and the panel its steps.
        let fits = rows > 0 && rows <= mr && a.holds(rows, kc) && panel.len() >= mr * kc;
        if fits && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has the feature, and the sizes are checked.
            return unsafe { x86::flip16(panel, a, rows, kc, mr) };
        }
        if fits && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: as above.
            return unsafe { x86::flip8(panel, a, rows, kc, mr) };
        }
    }
    let _ = (panel, a, rows, kc, mr);
    0
}

/// Packs `m × kc` elements of `a` into panels of `mr` rows, zeros past
/// the last.
pub(super) fn pack(dst: &mut [f32], a: Mat<'_>, m: usize, kc: usize, mr: usize) {
    for (q, panel) in dst
        .chunks_exact_mut(mr * kc)
        .enumerate()
        .take(m.div_ceil(mr))
    {
        let i0 = q * mr;
        let rows = mr.min(m - i0);
        let a = a.from(i0, 0);
        if rows < mr {
            panel.fill(0.0);
        }
        if a.rs == 1 {
            let mut o = a.off;
            for step in panel.chunks_exact_mut(mr) {
                step[..rows].copy_from_slice(&a.data[o..o + rows]);
                o = o.wrapping_add_signed(a.cs);
            }
        } else if a.cs == 1 {
            let done = flip(panel, a, rows, kc, mr);
            // Blocks of columns keep the panel's lines in cache.
            for (b, part) in panel[done * mr..].chunks_mut(mr * 16).enumerate() {
                let len = part.len() / mr;
                for r in 0..rows {
                    let o = a.off.wrapping_add_signed(r.cast_signed() * a.rs) + done + b * 16;
                    for (d, &x) in part[r..].iter_mut().step_by(mr).zip(&a.data[o..o + len]) {
                        *d = x;
                    }
                }
            }
        } else {
            for r in 0..rows {
                let mut o = a.off.wrapping_add_signed(r.cast_signed() * a.rs);
                for d in panel[r..].iter_mut().step_by(mr) {
                    *d = a.data[o];
                    o = o.wrapping_add_signed(a.cs);
                }
            }
        }
    }
}

/// An output that threads write disjoint parts of.
#[derive(Clone, Copy)]
pub(super) struct Out(pub(super) *mut f32);
// SAFETY: `gemm` gives each task its own rows and columns of the output,
// which it borrows mutably for as long as the tasks run.
unsafe impl Send for Out {}
// SAFETY: as above.
unsafe impl Sync for Out {}

impl Out {
    pub(super) fn at(self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}

/// Multiply-adds worth a task of their own.
const TASK: usize = 1 << 18;
/// The most rows computed one by one.
const FEW: usize = 4;
/// The most rows computed as dot products, and the most, past those, for
/// which it takes less time to read the other matrix where it lies than to
/// pack it.
const DOTS: usize = 10;
#[cfg(target_arch = "x86_64")]
const LOW: usize = 160;
/// Multiply-adds worth a task where a matrix streams from memory once for
/// few rows, so that each takes longer.
const STREAM: usize = 1 << 16;
/// The steps of dot products between which rows stay in the first cache.
const DEEP: usize = 1024;
/// The most multiply-adds computed without packing.
const SMALL: usize = 1 << 12;

/// `c (+)= a · b`: `a` is `m × k`, `b` is `k × n`, and row `i` of `c` is
/// `c[i·ldc..][..n]`. In parallel unless `serial`.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if an operand does not hold its
/// elements, or if there is no memory for the panels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm(
    a: Mat<'_>,
    b: Mat<'_>,
    c: &mut [f32],
    ldc: usize,
    [m, k, n]: [usize; 3],
    acc: bool,
    serial: bool,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let end = (m - 1).checked_mul(ldc).and_then(|v| v.checked_add(n));
    if ldc < n || end.is_none_or(|e| e > c.len()) || k > 0 && !(a.holds(m, k) && b.holds(k, n)) {
        return Err(StatError::InvalidParameter(
            "a matrix does not lie in its memory",
        ));
    }
    if k == 0 {
        if !acc {
            for row in c.chunks_mut(ldc) {
                row[..n].fill(0.0);
            }
        }
        return Ok(());
    }
    if ldc == 1 && m > 1 {
        // A column is a row of the transposed product.
        return gemm(b.t(), a.t(), c, m, [1, k, m], acc, serial);
    }
    let work = m.saturating_mul(k).saturating_mul(n);
    let threads = if serial {
        1
    } else {
        looma::current_num_threads().min(work / TASK).max(1)
    };
    if m <= DOTS && a.cs == 1 && b.rs == 1 && k >= 16 {
        let threads = if serial {
            1
        } else {
            looma::current_num_threads().min(work / STREAM).max(1)
        };
        return by_dots(a, b, Out(c.as_mut_ptr()), ldc, [m, k, n], acc, threads);
    }
    #[cfg(target_arch = "x86_64")]
    if m > FEW
        && k.saturating_mul(n) <= NEAR
        && k <= DEEP
        && (b.cs == 1 && b.rs > 0 || b.rs == 1 && b.cs > 0)
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        return in_place(a, b, Out(c.as_mut_ptr()), ldc, [m, k, n], acc, threads);
    }
    #[cfg(target_arch = "x86_64")]
    if m <= LOW && b.rs == 1 && b.cs > 0 && k >= 16 && streams() {
        let wide = std::arch::is_x86_feature_detected!("avx512f");
        let out = Out(c.as_mut_ptr());
        return by_rows(wide, a, b, out, ldc, [m, k, n], acc, threads);
    }
    if m <= FEW || work <= SMALL {
        // Too few rows to pay for packing `b`.
        for (i, row) in c.chunks_mut(ldc).enumerate().take(m) {
            row_times(a.from(i, 0), b, &mut row[..n], k, acc, serial)?;
        }
        return Ok(());
    }
    let g = kern();
    let out = Out(c.as_mut_ptr());
    for j0 in (0..n).step_by(g.nc) {
        let nc = g.nc.min(n - j0);
        let panels = nc.div_ceil(g.nr);
        for k0 in (0..k).step_by(g.kc) {
            let kc = g.kc.min(k - k0);
            let size = g.nr * kc;
            let acc = acc || k0 > 0;
            with_scratch(&PACK_B, panels * size, |bp| {
                // `b`'s panels are those of `bᵀ`'s rows.
                let bt = b.from(k0, j0).t();
                let one = |q: usize, p: &mut [f32]| {
                    pack(p, bt.from(q * g.nr, 0), g.nr.min(nc - q * g.nr), kc, g.nr)
                };
                if threads > 1 && panels * size >= 1 << 15 {
                    bp.par_chunks_mut(size)
                        .enumerate()
                        .for_each(|(q, p)| one(q, p));
                } else {
                    bp.chunks_mut(size).enumerate().for_each(|(q, p)| one(q, p));
                }
                let bp: &[f32] = bp;
                let a = a.from(0, k0);
                // Blocks of rows, and of columns where rows are too few.
                let rows = m
                    .div_ceil(threads * if threads > 1 { 8 } else { 1 })
                    .next_multiple_of(g.mr)
                    .min(g.mc);
                let down = m.div_ceil(rows);
                let across = if down >= threads {
                    1
                } else {
                    threads.div_ceil(down).min(panels)
                };
                let task = |t: usize| -> Result<()> {
                    let (i0, q) = (t / across * rows, t % across);
                    let mc = rows.min(m - i0);
                    let r = crate::ml::par::block_range(q, panels, across);
                    with_scratch(&PACK_A, mc.next_multiple_of(g.mr) * kc, |ap| {
                        pack(ap, a.from(i0, 0), mc, kc, g.mr);
                        block(g, ap, bp, kc, mc, r, nc, out.at(i0 * ldc + j0), ldc, acc);
                    })
                };
                let tasks = down * across;
                if threads > 1 && tasks > 1 {
                    // The other threads may take all the work this time, but
                    // not the next.
                    let room = rows.min(m).next_multiple_of(g.mr) * kc;
                    with_scratch(&PACK_A, room, |_| ())?;
                    each(0, tasks, &task)
                } else {
                    (0..tasks).try_for_each(task)
                }
            })??;
        }
    }
    Ok(())
}

/// The most elements of a second matrix that [`in_place`] multiplies by: they
/// stay in a core's own cache.
#[cfg(target_arch = "x86_64")]
const NEAR: usize = 1 << 15;

/// The bytes of a second matrix's columns that stay in the fastest cache
/// while rows go by.
#[cfg(target_arch = "x86_64")]
const FAST: usize = 1 << 15;

/// [`gemm`] by a second matrix small enough to stay in cache, with AVX-512:
/// neither is packed, but for a second one whose rows aren't adjacent.
///
/// Every element adds up its products in order, whatever the threads.
#[cfg(target_arch = "x86_64")]
fn in_place(
    a: Mat<'_>,
    b: Mat<'_>,
    out: Out,
    ldc: usize,
    [m, k, n]: [usize; 3],
    acc: bool,
    threads: usize,
) -> Result<()> {
    // Four vectors abreast read a row's element once for all of them, but
    // two leave the most steps in the fastest cache.
    let wide = if k * 64 * 4 <= FAST { 64 } else { 32 };
    let strips = n.div_ceil(wide);
    let packed = b.cs != 1;
    let size = if packed { strips * wide * k } else { 0 };
    with_scratch(&PACK_B, size, |bp| {
        if packed {
            for (q, panel) in bp.chunks_exact_mut(wide * k).enumerate() {
                let cols = wide.min(n - q * wide);
                pack(panel, b.from(0, q * wide).t(), cols, k, wide);
            }
        }
        let bp: &[f32] = bp;
        let rows = |from: usize, to: usize| {
            for q in 0..strips {
                let j = q * wide;
                let cols = wide.min(n - j);
                let (y, brs) = if packed {
                    (&bp[j * k..], wide)
                } else {
                    (&b.data[b.from(0, j).off..], b.rs.unsigned_abs())
                };
                let last = (cols - 1) % 16 + 1;
                let keep = u16::MAX >> (16 - last);
                macro_rules! down {
                    ($v:literal: $($r:literal)*) => {{
                        let mut i = from;
                        $(while to - i >= $r {
                            let x = &a.data[a.from(i, 0).off..];
                            // SAFETY: the CPU has the feature, and `gemm`
                            // checked that the matrices hold rows `i..i + r`,
                            // all steps and these columns; rows of the output
                            // are no other task's.
                            unsafe {
                                in_place16::<$r, $v>(
                                    k,
                                    x.as_ptr(),
                                    [a.rs, a.cs],
                                    y.as_ptr(),
                                    brs,
                                    out.at(i * ldc + j),
                                    ldc,
                                    keep,
                                    acc,
                                );
                            }
                            i += $r;
                        })*
                    }};
                }
                match cols.div_ceil(16) {
                    1 => down!(1: 14 8 4 2 1),
                    2 => down!(2: 14 8 4 2 1),
                    3 => down!(3: 9 4 2 1),
                    _ => down!(4: 6 4 2 1),
                }
            }
        };
        if threads > 1 {
            // Whole tiles to a task, of any width.
            let tasks = (threads * 4).min(m.div_ceil(42));
            each(0, tasks, &|t| {
                let r = crate::ml::par::block_range(t, m.div_ceil(42), tasks);
                rows(r.start * 42, m.min(r.end * 42));
                Ok(())
            })
        } else {
            rows(0, m);
            Ok(())
        }
    })?
}

/// [`gemm`] of rows of `a` with columns of `b` whose elements are adjacent,
/// by dot products, without packing: `b` streams from memory once.
fn by_dots(
    a: Mat<'_>,
    b: Mat<'_>,
    out: Out,
    ldc: usize,
    [m, k, n]: [usize; 3],
    acc: bool,
    threads: usize,
) -> Result<()> {
    // Groups of four columns stream together, and stay in cache for every
    // row of `a`.
    let groups = n.div_ceil(4);
    let tasks = if threads > 1 {
        groups.min(threads * 4)
    } else {
        1
    };
    each(0, tasks, &|t| {
        for g in crate::ml::par::block_range(t, groups, tasks) {
            let cols = 4.min(n - 4 * g);
            for p in (0..k).step_by(DEEP) {
                let len = DEEP.min(k - p);
                let x = |i: usize| &a.data[a.from(i, p).off..][..len];
                let y: [&[f32]; 4] = std::array::from_fn(|j| {
                    &b.data[b.from(p, 4 * g + j.min(cols - 1)).off..][..len]
                });
                let put = |i: usize, j: usize, d: f32| {
                    let o = out.at(i * ldc + 4 * g + j);
                    // SAFETY: `gemm` checked that the output holds row `i`
                    // and this column, which no other task has.
                    unsafe { *o = if acc || p > 0 { *o + d } else { d } };
                };
                // The first rows ask for the next group on their way.
                let next = 4 * b.cs.unsigned_abs();
                let mut i = 0;
                while i + 4 <= m {
                    let ahead = if i == 0 { next } else { 0 };
                    let d = dots4([x(i), x(i + 1), x(i + 2), x(i + 3)], y, ahead);
                    for (j, d) in d.iter().enumerate().take(cols) {
                        for (r, &d) in d.iter().enumerate() {
                            put(i + r, j, d);
                        }
                    }
                    i += 4;
                }
                for i in i..m {
                    let ahead = if i == 0 { next } else { 0 };
                    let d = dots(x(i), y, ahead);
                    for (j, &d) in d.iter().enumerate().take(cols) {
                        put(i, j, d);
                    }
                }
            }
        }
        Ok(())
    })
}

/// Whether [`by_rows`] can run.
#[cfg(target_arch = "x86_64")]
fn streams() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// The steps that [`by_rows`] takes at once.
#[cfg(target_arch = "x86_64")]
const LONG: usize = 384;

/// Rows packed for the kernels of [`by_rows`]: panels of two vectors a step,
/// the last one of one if that holds the rest.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Panels {
    wide: bool,
    m: usize,
    /// Elements in a step of all.
    size: usize,
}

#[cfg(target_arch = "x86_64")]
impl Panels {
    fn new(wide: bool, m: usize) -> Self {
        let half = if wide { 16 } else { 8 };
        let size = m.next_multiple_of(half);
        Self { wide, m, size }
    }

    /// Rows of the other operand in a group, and rows in a panel.
    fn tile(self) -> (usize, usize) {
        if self.wide {
            (14, 32)
        } else {
            (6, 16)
        }
    }

    /// Packs `kc` steps of the rows of `a`.
    fn fill(self, dst: &mut [f32], a: Mat<'_>, kc: usize, parallel: bool) {
        let nr = self.tile().1;
        let one = |(q, p): (usize, &mut [f32])| {
            let rows = nr.min(self.m - q * nr);
            pack(p, a.from(q * nr, 0), rows, kc, p.len() / kc);
        };
        if parallel && dst.len() >= 1 << 15 {
            dst.par_chunks_mut(nr * kc).enumerate().for_each(one);
        } else {
            dst.chunks_mut(nr * kc).enumerate().for_each(one);
        }
    }
}

/// [`gemm`] where the elements of each column of `b` are adjacent, as those
/// of a layer's weights are: packs `a` alone, which is much smaller, and
/// reads `b` where it lies.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn by_rows(
    wide: bool,
    a: Mat<'_>,
    b: Mat<'_>,
    out: Out,
    ldc: usize,
    [m, k, n]: [usize; 3],
    acc: bool,
    threads: usize,
) -> Result<()> {
    let panels = Panels::new(wide, m);
    let (mr, rs) = (panels.tile().0, b.cs.unsigned_abs());
    let groups = n.div_ceil(mr);
    let tasks = if threads > 1 {
        groups.min(threads * 4)
    } else {
        1
    };
    for k0 in (0..k).step_by(LONG) {
        let kc = LONG.min(k - k0);
        let acc = acc || k0 > 0;
        with_scratch(&PACK_A, panels.size * kc, |ap| {
            panels.fill(ap, a.from(0, k0), kc, threads > 1);
            let ap: &[f32] = ap;
            each(0, tasks, &|t| {
                for g in crate::ml::par::block_range(t, groups, tasks) {
                    let j = g * mr;
                    let cols = mr.min(n - j);
                    let at = out.at(j);
                    let w = b.from(k0, j).off;
                    if cols == mr {
                        let w = &b.data[w..w + (mr - 1) * rs + kc];
                        // SAFETY: `gemm` checked that the output holds these
                        // columns of every row, which no other task has.
                        unsafe { group(panels, w, rs, ap, kc, at, ldc, cols, acc) };
                        continue;
                    }
                    // Fewer rows than the kernel takes, and nothing after.
                    with_scratch(&PACK_B, mr * kc, |s| {
                        s.fill(0.0);
                        for (r, s) in s.chunks_exact_mut(kc).enumerate().take(cols) {
                            s.copy_from_slice(&b.data[w + r * rs..][..kc]);
                        }
                        // SAFETY: as above.
                        unsafe { group(panels, s, kc, ap, kc, at, ldc, cols, acc) };
                    })?;
                }
                Ok(())
            })
        })??;
    }
    Ok(())
}

/// `out = x · Wᵀ`, `[m, k] · [n, k]ᵀ`, of weights that `decode` writes from
/// the row given on: a few rows at a time, which stay in the cache. Returns
/// false, having done nothing, where another way takes less time.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] without memory for the panels.
pub(super) fn decoded(
    x: &[f32],
    [m, k, n]: [usize; 3],
    decode: &(impl Fn(usize, &mut [f32]) + Sync),
    out: &mut [f32],
) -> Result<bool> {
    #[cfg(target_arch = "x86_64")]
    if m > DOTS && k >= 16 && streams() {
        if x.len() < m * k || out.len() < m * n {
            return Err(StatError::InvalidParameter(
                "a matrix does not lie in its memory",
            ));
        }
        let panels = Panels::new(std::arch::is_x86_feature_detected!("avx512f"), m);
        let mr = panels.tile().0;
        let (groups, threads) = (n.div_ceil(mr), looma::current_num_threads());
        let tasks = if threads > 1 && m * k * n > STREAM {
            groups.min(threads * 4)
        } else {
            1
        };
        let to = Out(out.as_mut_ptr());
        with_scratch(&PACK_A, panels.size * k, |ap| {
            for k0 in (0..k).step_by(LONG) {
                let kc = LONG.min(k - k0);
                let part = &mut ap[panels.size * k0..panels.size * (k0 + kc)];
                panels.fill(part, Mat::rows(x, k).from(0, k0), kc, tasks > 1);
            }
            let ap: &[f32] = ap;
            each(0, tasks, &|t| {
                for g in crate::ml::par::block_range(t, groups, tasks) {
                    let j = g * mr;
                    let cols = mr.min(n - j);
                    with_scratch(&PACK_B, mr * k, |w| {
                        decode(j, &mut w[..cols * k]);
                        w[cols * k..].fill(0.0);
                        for k0 in (0..k).step_by(LONG) {
                            let kc = LONG.min(k - k0);
                            let part = &ap[panels.size * k0..panels.size * (k0 + kc)];
                            // SAFETY: the output holds these columns of every
                            // row, which no other task has.
                            unsafe {
                                group(panels, &w[k0..], k, part, kc, to.at(j), n, cols, k0 > 0);
                            }
                        }
                    })?;
                }
                Ok(())
            })
        })??;
        return Ok(true);
    }
    let _ = (x, m, k, n, decode, out);
    Ok(false)
}

/// The products of a group of rows of `w`, `rs` elements apart, with every
/// panel of `ap`, `kc` steps of each, as `cols` columns of the output at `c`.
///
/// # Safety
///
/// `c` must be valid for as many rows as are packed, `ldc` elements apart,
/// of `cols` elements each, which no other thread touches.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn group(
    panels: Panels,
    w: &[f32],
    rs: usize,
    ap: &[f32],
    kc: usize,
    c: *mut f32,
    ldc: usize,
    cols: usize,
    acc: bool,
) {
    let ((mr, nr), wide) = (panels.tile(), panels.wide);
    let mut tmp = [Line([0.0; 16]); 28];
    let r = tmp.as_mut_ptr().cast::<f32>();
    let w = &w[..(mr - 1) * rs + kc];
    for (q, x) in ap[..panels.size * kc].chunks(nr * kc).enumerate() {
        let (i, step, next) = (q * nr, x.len() / kc, q == 0);
        let rows = step.min(panels.m - i);
        let (w, x) = (w.as_ptr(), x.as_ptr());
        // SAFETY: `streams` found the CPU's features, and who made `panels`
        // those of AVX-512. `w` holds the kernel's rows and `x` a panel of
        // one or two vectors a step, by the slices above; `tmp` holds the
        // largest tile. The rows and columns of `c` are the caller's.
        unsafe {
            match (wide, step == nr) {
                (true, true) => stream_avx512::<2>(kc, w, rs, x, r, next),
                (true, false) => stream_avx512::<1>(kc, w, rs, x, r, next),
                (false, true) => stream_avx2::<2>(kc, w, rs, x, r, next),
                (false, false) => stream_avx2::<1>(kc, w, rs, x, r, next),
            }
            if wide {
                for v in (0..rows).step_by(16) {
                    let at = c.wrapping_add((i + v) * ldc);
                    x86::put16(r.add(v), step, at, ldc, [16.min(rows - v), cols], acc);
                }
                continue;
            }
            for h in 0..rows {
                for j in 0..cols {
                    let (o, d) = (c.wrapping_add((i + h) * ldc + j), *r.add(j * step + h));
                    *o = if acc { *o + d } else { d };
                }
            }
        }
    }
}

/// Runs tasks `lo..hi` on the pool.
pub(super) fn each(lo: usize, hi: usize, f: &(impl Fn(usize) -> Result<()> + Sync)) -> Result<()> {
    if hi - lo == 1 {
        return f(lo);
    }
    let mid = lo + (hi - lo) / 2;
    let (a, b) = looma::join(|| each(lo, mid, f), || each(mid, hi, f));
    a.and(b)
}

/// The product of a packed block of `mc` rows and the panels `cols` of
/// `b`, whose last ends at column `nc`, into the output at `c`.
#[allow(clippy::too_many_arguments)]
fn block(
    g: &Kern,
    ap: &[f32],
    bp: &[f32],
    kc: usize,
    mc: usize,
    cols: std::ops::Range<usize>,
    nc: usize,
    c: *mut f32,
    ldc: usize,
    acc: bool,
) {
    let mut tmp = [0.0f32; MAX_TILE];
    for q in cols {
        let b = &bp[q * g.nr * kc..(q + 1) * g.nr * kc];
        let n = g.nr.min(nc - q * g.nr);
        for (p, a) in ap.chunks_exact(g.mr * kc).enumerate() {
            let m = g.mr.min(mc - p * g.mr);
            let at = c.wrapping_add(p * g.mr * ldc + q * g.nr);
            // SAFETY: the panels hold `kc` steps each, by the slicing
            // above. `gemm` checked that the output holds `m` rows of `n`
            // here, and gave this task alone these rows and columns; a
            // tile that would reach past them goes to `tmp` first.
            unsafe {
                if m == g.mr && n == g.nr {
                    (g.tile)(kc, a.as_ptr(), b.as_ptr(), at, ldc, acc);
                    continue;
                }
                (g.tile)(kc, a.as_ptr(), b.as_ptr(), tmp.as_mut_ptr(), g.nr, false);
                for (i, t) in tmp.chunks_exact(g.nr).enumerate().take(m) {
                    let row = std::slice::from_raw_parts_mut(at.wrapping_add(i * ldc), n);
                    for (o, &t) in row.iter_mut().zip(t) {
                        *o = if acc { *o + t } else { t };
                    }
                }
            }
        }
    }
}

/// `c (+)= a · b` for one panel of each, `kc` deep: the first `m` rows of
/// `n` elements, `ldc` apart.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn tile(
    g: &Kern,
    a: &[f32],
    b: &[f32],
    kc: usize,
    c: &mut [f32],
    ldc: usize,
    [m, n]: [usize; 2],
    acc: bool,
) {
    let (a, b) = (&a[..g.mr * kc], &b[..g.nr * kc]);
    let c = &mut c[..(m - 1) * ldc + n];
    if m == g.mr && n == g.nr && ldc >= n {
        // SAFETY: the panels hold `kc` steps and `c` the tile's rows, by
        // the slicing above.
        unsafe { (g.tile)(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc, acc) };
        return;
    }
    let mut tmp = [0.0f32; MAX_TILE];
    // SAFETY: as above; `tmp` holds the largest tile.
    unsafe {
        (g.tile)(kc, a.as_ptr(), b.as_ptr(), tmp.as_mut_ptr(), g.nr, false);
    }
    for (row, t) in c.chunks_mut(ldc).zip(tmp.chunks_exact(g.nr)).take(m) {
        for (o, &t) in row[..n].iter_mut().zip(t) {
            *o = if acc { *o + t } else { t };
        }
    }
}

/// `x` times each `y`. What lies `ahead` elements after those, unless that
/// is 0, comes next.
#[inline]
pub(super) fn dots(x: &[f32], y: [&[f32]; 4], ahead: usize) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has the features.
            return unsafe { dots_avx512(x, y, ahead) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the CPU has the features.
            return unsafe { dots_avx2(x, y, ahead) };
        }
    }
    let _ = ahead;
    y.map(|y| super::kernels::dot(x, y))
}

/// The products of each `y`, in turn, with each `x`: see [`dots`].
#[inline]
pub(super) fn dots4(x: [&[f32]; 4], y: [&[f32]; 4], ahead: usize) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: the CPU has the features.
        return unsafe { x86::dots16(x, y, ahead) };
    }
    let d = x.map(|x| dots(x, y, ahead));
    std::array::from_fn(|r| std::array::from_fn(|i| d[i][r]))
}

/// `c (+)= a · b` for the one row at the start of `a`.
fn row_times(
    a: Mat<'_>,
    b: Mat<'_>,
    c: &mut [f32],
    k: usize,
    acc: bool,
    serial: bool,
) -> Result<()> {
    let n = c.len();
    let parts = (k * n / TASK).min(16).min(k / 64);
    if b.cs == 1 && n > 1 && parts > 1 {
        // Each part adds up its own rows of `b`, which then stream through
        // memory in order, and the parts' sums are added in order. The
        // sizes alone say how many there are, so that the result does not
        // depend on the threads.
        return with_scratch(&PACK_B, parts * n, |sums| {
            let part = |(q, s): (usize, &mut [f32])| {
                let r = crate::ml::par::block_range(q, k, parts);
                row_part(a.from(0, r.start), b.from(r.start, 0), s, r.len(), false);
            };
            if serial {
                sums.chunks_mut(n).enumerate().for_each(part);
            } else {
                sums.par_chunks_mut(n).enumerate().for_each(part);
            }
            if !acc {
                c.fill(0.0);
            }
            for s in sums.chunks_exact(n) {
                for (o, &x) in c.iter_mut().zip(s) {
                    *o += x;
                }
            }
        });
    }
    let grain = if serial {
        usize::MAX
    } else {
        (TASK / k).next_multiple_of(64)
    };
    fn go(a: Mat<'_>, b: Mat<'_>, c: &mut [f32], k: usize, acc: bool, grain: usize) {
        if c.len() > grain && looma::current_num_threads() > 1 {
            let mid = (c.len() / 2).next_multiple_of(64).min(c.len());
            let (l, r) = c.split_at_mut(mid);
            if !r.is_empty() {
                looma::join(
                    || go(a, b, l, k, acc, grain),
                    || go(a, b.from(0, mid), r, k, acc, grain),
                );
                return;
            }
            return row_part(a, b, l, k, acc);
        }
        row_part(a, b, c, k, acc);
    }
    go(a, b, c, k, acc, grain);
    Ok(())
}

fn row_part(a: Mat<'_>, b: Mat<'_>, c: &mut [f32], k: usize, acc: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has the features.
            return unsafe { row_avx512(a, b, c, k, acc) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the CPU has the features.
            return unsafe { row_avx2(a, b, c, k, acc) };
        }
    }
    row_with(a, b, c, k, acc, |x, y, z| x * y + z);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
fn row_avx512(a: Mat<'_>, b: Mat<'_>, c: &mut [f32], k: usize, acc: bool) {
    row_with(a, b, c, k, acc, f32::mul_add);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn row_avx2(a: Mat<'_>, b: Mat<'_>, c: &mut [f32], k: usize, acc: bool) {
    row_with(a, b, c, k, acc, f32::mul_add);
}

#[inline(always)]
fn row_with(
    a: Mat<'_>,
    b: Mat<'_>,
    c: &mut [f32],
    k: usize,
    acc: bool,
    fma: impl Fn(f32, f32, f32) -> f32,
) {
    let x = |p: usize| a.data[a.off.wrapping_add_signed(p.cast_signed() * a.cs)];
    let n = c.len();
    if b.rs == 1 && b.cs != 1 {
        for (j, o) in c.iter_mut().enumerate() {
            let y = &b.data[b.from(0, j).off..][..k];
            let mut s = [0.0f32; 32];
            let mut p = 0;
            if a.cs == 1 {
                let x = &a.data[a.off..a.off + k];
                for (x, y) in x.as_chunks::<32>().0.iter().zip(y.as_chunks::<32>().0) {
                    for ((s, &x), &y) in s.iter_mut().zip(x).zip(y) {
                        *s = fma(x, y, *s);
                    }
                }
                p = k / 32 * 32;
            }
            for (i, &y) in y.iter().enumerate().skip(p) {
                s[i % 32] = fma(x(i), y, s[i % 32]);
            }
            for h in [16, 8, 4, 2, 1] {
                for i in 0..h {
                    s[i] += s[i + h];
                }
            }
            *o = if acc { *o + s[0] } else { s[0] };
        }
        return;
    }
    if !acc {
        c.fill(0.0);
    }
    if b.cs != 1 {
        for (j, o) in c.iter_mut().enumerate() {
            let col = b.from(0, j);
            for p in 0..k {
                *o = fma(x(p), col.data[col.from(p, 0).off], *o);
            }
        }
        return;
    }
    // Eight rows of `b` at a time, over columns that stay in cache.
    for (q, c) in c.chunks_mut(4096).enumerate() {
        let row = |p: usize| &b.data[b.from(p, q * 4096).off..][..c_len(q, n)];
        let mut p = 0;
        while p + 8 <= k {
            let [r0, r1, r2, r3, r4, r5, r6, r7] = std::array::from_fn(|i| row(p + i));
            let v: [f32; 8] = std::array::from_fn(|i| x(p + i));
            for (j, o) in c.iter_mut().enumerate() {
                let mut s = *o;
                s = fma(v[0], r0[j], s);
                s = fma(v[1], r1[j], s);
                s = fma(v[2], r2[j], s);
                s = fma(v[3], r3[j], s);
                s = fma(v[4], r4[j], s);
                s = fma(v[5], r5[j], s);
                s = fma(v[6], r6[j], s);
                *o = fma(v[7], r7[j], s);
            }
            p += 8;
        }
        while p < k {
            let (v, r) = (x(p), row(p));
            for (o, &y) in c.iter_mut().zip(r) {
                *o = fma(v, y, *o);
            }
            p += 1;
        }
    }
}

#[inline(always)]
fn c_len(q: usize, n: usize) -> usize {
    (n - q * 4096).min(4096)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::random::Rng;

    /// Every kernel this CPU has, on every shape of edge.
    #[test]
    fn tiles_match_the_definition() {
        let mut kerns = vec![&PORTABLE];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("fma") {
                kerns.push(&AVX2);
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                kerns.push(&AVX512);
            }
        }
        #[cfg(target_arch = "aarch64")]
        kerns.push(&NEON);
        for g in kerns {
            for kc in [1, 2, 7, 300] {
                let a: Vec<f32> = (0..g.mr * kc).map(|i| (i % 7) as f32 - 3.0).collect();
                let b: Vec<f32> = (0..g.nr * kc).map(|i| (i % 5) as f32 - 2.0).collect();
                for acc in [false, true] {
                    let ldc = g.nr + 3;
                    let mut c = vec![0.5f32; g.mr * ldc];
                    // SAFETY: the panels and the tile have their sizes.
                    unsafe { (g.tile)(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc, acc) };
                    for i in 0..g.mr {
                        for j in 0..ldc {
                            let s: f32 = (0..kc)
                                .map(|p| a[p * g.mr + i] * b[p * g.nr + j.min(g.nr - 1)])
                                .sum();
                            let want = if j >= g.nr {
                                0.5
                            } else if acc {
                                s + 0.5
                            } else {
                                s
                            };
                            assert_eq!(c[i * ldc + j], want);
                        }
                    }
                }
            }
        }
    }

    /// Every way to multiply by columns of adjacent elements.
    #[test]
    fn weights_are_read_where_they_lie() {
        let mut rng = Rng::seed_from_u64(3);
        let mut draw = |n: usize| -> Vec<f32> {
            // Whole numbers, whose sums are exact in any order.
            (0..n)
                .map(|_| (rng.next_f64() * 17.0).floor() as f32 - 8.0)
                .collect()
        };
        for (k, n) in [(16, 1), (17, 5), (400, 29), (1100, 30), (64, 100)] {
            let gap = k + 3;
            let w = draw(gap * n + 7);
            for m in [1, 3, 5, 11, 16, 17, 33, 50, 65] {
                let x = draw(m * k);
                let b = Mat {
                    data: &w,
                    off: 7,
                    rs: 1,
                    cs: gap.cast_signed(),
                };
                let ldc = n + 2;
                for acc in [false, true] {
                    let start = vec![2.0f32; m * ldc];
                    let mut want = start.clone();
                    for i in 0..m {
                        for j in 0..n {
                            let y = &w[7 + j * gap..][..k];
                            let s: f32 = x[i * k..][..k].iter().zip(y).map(|(a, b)| a * b).sum();
                            want[i * ldc + j] = if acc { 2.0 + s } else { s };
                        }
                    }
                    let a = Mat::rows(&x, k);
                    let mut c = start.clone();
                    gemm(a, b, &mut c, ldc, [m, k, n], acc, false).unwrap();
                    assert!(c == want, "{m} {k} {n}");
                    let mut c = start.clone();
                    by_dots(a, b, Out(c.as_mut_ptr()), ldc, [m, k, n], acc, 4).unwrap();
                    assert!(c == want, "dots {m} {k} {n}");
                    #[cfg(target_arch = "x86_64")]
                    for wide in [false, true] {
                        if streams() && (!wide || std::arch::is_x86_feature_detected!("avx512f")) {
                            for threads in [1, 4] {
                                let mut c = start.clone();
                                let out = Out(c.as_mut_ptr());
                                by_rows(wide, a, b, out, ldc, [m, k, n], acc, threads).unwrap();
                                assert!(c == want, "{wide} {m} {k} {n}");
                            }
                        }
                    }
                }
                let tight: Vec<f32> = (0..n)
                    .flat_map(|j| w[7 + j * gap..][..k].to_vec())
                    .collect();
                let decode =
                    |r: usize, y: &mut [f32]| y.copy_from_slice(&tight[r * k..][..y.len()]);
                let mut c = vec![0.0f32; m * n];
                if decoded(&x, [m, k, n], &decode, &mut c).unwrap() {
                    let mut want = vec![0.0f32; m * n];
                    let b = Mat::rows(&tight, k).t();
                    gemm(Mat::rows(&x, k), b, &mut want, n, [m, k, n], false, true).unwrap();
                    assert!(c == want, "decoded {m} {k} {n}");
                }
            }
        }
    }

    #[test]
    fn packing_transposes() {
        let a: Vec<f32> = (0..40 * 100).map(|i| i as f32).collect();
        for (rows, kc, mr) in [
            (14, 100, 14),
            (32, 33, 32),
            (3, 47, 6),
            (16, 16, 16),
            (9, 90, 14),
        ] {
            let m = Mat {
                off: 5,
                ..Mat::rows(&a, 100)
            };
            let kc = kc.min(95);
            let (mut p, mut q) = (vec![-1.0; mr * kc], vec![-1.0; mr * kc]);
            pack(&mut p, m, rows, kc, mr);
            for j in 0..kc {
                for i in 0..mr {
                    q[j * mr + i] = if i < rows { a[5 + i * 100 + j] } else { 0.0 };
                }
            }
            assert_eq!(p, q);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut p = q.clone();
                p.fill(0.0);
                // SAFETY: the CPU has the feature and the sizes are right.
                let done = unsafe { x86::flip8(&mut p, m, rows, kc, mr) };
                assert_eq!(p[..done * mr], q[..done * mr]);
            }
        }
    }

    #[test]
    fn products_match_the_definition_in_any_layout() {
        let mut rng = Rng::seed_from_u64(3);
        let mut sizes = vec![
            [1, 1, 1],
            [1, 700, 900],
            [2, 9, 5000],
            [900, 700, 1],
            [3, 1, 9],
            [500, 3, 2],
            [15, 800, 33],
            [300, 400, 200],
            [5, 390, 4200],
        ];
        for _ in 0..60 {
            sizes.push(std::array::from_fn(|_| 1 + (rng.next_u64() % 70) as usize));
        }
        for [m, k, n] in sizes {
            // Small integers: sums are exact in every order.
            let mut ints = |len: usize| -> Vec<f32> {
                (0..len)
                    .map(|_| (rng.next_u64() % 9) as f32 - 4.0)
                    .collect()
            };
            let (a, b, c0) = (ints(m * k), ints(k * n), ints(m * (n + 2)));
            let flip = |v: &[f32], r: usize, c: usize| -> Vec<f32> {
                (0..r * c).map(|i| v[i % r * c + i / r]).collect()
            };
            let (at, bt) = (flip(&a, m, k), flip(&b, k, n));
            let mut want = vec![0.0f32; m * n];
            for i in 0..m {
                for p in 0..k {
                    for j in 0..n {
                        want[i * n + j] += a[i * k + p] * b[p * n + j];
                    }
                }
            }
            for way in 0..8 {
                let x = if way & 1 == 0 {
                    Mat::rows(&a, k)
                } else {
                    Mat::rows(&at, m).t()
                };
                let y = if way & 2 == 0 {
                    Mat::rows(&b, n)
                } else {
                    Mat::rows(&bt, k).t()
                };
                let acc = way & 4 != 0;
                let mut c = c0.clone();
                gemm(x, y, &mut c, n + 2, [m, k, n], acc, way == 5).unwrap();
                for i in 0..m {
                    for j in 0..n + 2 {
                        let old = c0[i * (n + 2) + j];
                        let w = if j >= n {
                            old
                        } else {
                            want[i * n + j] + if acc { old } else { 0.0 }
                        };
                        assert_eq!(c[i * (n + 2) + j], w, "{m}x{k}x{n} way {way} at {i},{j}");
                    }
                }
            }
        }
    }

    #[test]
    fn reversed_and_out_of_range() {
        let a: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let r = Mat {
            data: &a,
            off: 11,
            rs: -4,
            cs: -1,
        };
        let id = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let mut c = [0.0; 12];
        gemm(r, Mat::rows(&id, 4), &mut c, 4, [3, 4, 4], false, false).unwrap();
        assert!(c.iter().zip(a.iter().rev()).all(|(x, y)| x == y));
        assert!(gemm(
            Mat { off: 10, ..r },
            Mat::rows(&id, 4),
            &mut c,
            4,
            [3, 4, 4],
            false,
            false
        )
        .is_err());
        assert!(gemm(
            r,
            Mat::rows(&id[1..], 4),
            &mut c,
            4,
            [3, 4, 4],
            false,
            false
        )
        .is_err());
        assert!(gemm(
            r,
            Mat::rows(&id, 4),
            &mut c[1..],
            4,
            [3, 4, 4],
            false,
            false
        )
        .is_err());
        assert!(gemm(r, Mat::rows(&id, 4), &mut c, 3, [3, 4, 4], false, false).is_err());
    }
}

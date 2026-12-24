//! The kernels for CPUs with AVX-512 VNNI: rows of weights by a few rows
//! of activations, and four rows of weights by tiles of sixteen rows of
//! activations.
//!
//! No kernel holds a closure: one may not be compiled for the vectors.

use super::super::quant::grown;
use super::{f16, f32_at, scale_min_k4, QType, QUAD, TILE};
use crate::error::{Result, StatError};
use looma::prelude::*;
use std::arch::x86_64::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// How many products of four rows ahead of their use weights are asked
/// for. They are read once per product, in short rows, which the CPU does
/// not foresee well across pages.
const AHEAD: usize = 4;

/// Asks for the cache line `ahead` bytes after the start of `w`.
#[inline]
#[target_feature(enable = "avx512f")]
fn soon(w: &[u8], ahead: usize) {
    // It does not fault, whatever the address.
    _mm_prefetch::<_MM_HINT_T0>(w.as_ptr().wrapping_add(ahead).cast());
}

/// Four rows' blocks of 32 weights, plus 128, and their scales.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
struct Quad8 {
    q: [[u8; 32]; QUAD],
    d: [f32; QUAD],
}

impl Default for Quad8 {
    fn default() -> Self {
        Self {
            q: [[128; 32]; QUAD],
            d: [0.0; QUAD],
        }
    }
}

/// Four rows' super-blocks of 256 weights: their quants as bytes, the
/// scale of each group of them, the mins, and the floats that scale both.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
struct QuadK {
    q: [[u8; 256]; QUAD],
    scale: [[i32; 16]; QUAD],
    min: [[i32; 8]; QUAD],
    d: [f32; QUAD],
    dmin: [f32; QUAD],
}

impl Default for QuadK {
    fn default() -> Self {
        Self {
            q: [[0; 256]; QUAD],
            scale: [[0; 16]; QUAD],
            min: [[0; 8]; QUAD],
            d: [0.0; QUAD],
            dmin: [0.0; QUAD],
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn load32(b: &[u8; 32]) -> __m256i {
    // SAFETY: `b` points to 32 readable bytes; the load is unaligned.
    unsafe { _mm256_loadu_si256(b.as_ptr().cast()) }
}

/// The 32 bytes of `b` from `at`. With `at` known at compile time the
/// bounds check folds away; so below.
#[inline]
#[target_feature(enable = "avx512f")]
fn at32<const N: usize>(b: &[u8; N], at: usize) -> __m256i {
    match b[at..at + 32].first_chunk::<32>() {
        Some(c) => load32(c),
        None => _mm256_setzero_si256(),
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn at64<const N: usize>(b: &[u8; N], at: usize) -> __m512i {
    match b[at..at + 64].first_chunk::<64>() {
        // SAFETY: `c` points to 64 readable bytes; the load is unaligned.
        Some(c) => unsafe { _mm512_loadu_si512(c.as_ptr().cast()) },
        None => _mm512_setzero_si512(),
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn put32(b: &mut [u8; 256], at: usize, v: __m256i) {
    if let Some(c) = b[at..at + 32].first_chunk_mut::<32>() {
        // SAFETY: `c` points to 32 writable bytes; the store is unaligned.
        unsafe { _mm256_storeu_si256(c.as_mut_ptr().cast(), v) };
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn loadf(a: &[f32; TILE]) -> __m512 {
    // SAFETY: `a` points to 16 readable floats; the load is unaligned.
    unsafe { _mm512_loadu_ps(a.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn storef(a: &mut [f32; TILE], v: __m512) {
    // SAFETY: `a` points to 16 writable floats; the store is unaligned.
    unsafe { _mm512_storeu_ps(a.as_mut_ptr(), v) };
}

/// Four weights, broadcast to every row of a tile.
#[inline]
#[target_feature(enable = "avx512f")]
fn four<const N: usize>(w: &[u8; N], at: usize) -> __m512i {
    _mm512_set1_epi32(u32::from_le_bytes([w[at], w[at + 1], w[at + 2], w[at + 3]]).cast_signed())
}

/// `lo` and `hi` in the halves of a register.
#[inline]
#[target_feature(enable = "avx512f")]
fn both(lo: __m256i, hi: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// The 128 quants of half a `Q6_K` super-block: two registers.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn quants6(w: &[u8; 210], half: usize) -> [__m512i; 2] {
    let low = _mm512_set1_epi8(0x0f);
    let top = _mm512_set1_epi8(0x30);
    let l = at64(w, 64 * half);
    let h = at32(w, 128 + 32 * half);
    let h0 = both(_mm256_slli_epi16::<4>(h), _mm256_slli_epi16::<2>(h));
    let h1 = both(h, _mm256_srli_epi16::<2>(h));
    [
        _mm512_or_si512(_mm512_and_si512(l, low), _mm512_and_si512(h0, top)),
        _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16::<4>(l), low),
            _mm512_and_si512(h1, top),
        ),
    ]
}

/// The quants of 64 values of `Q4_K`: 32 in the low halves of the bytes,
/// then 32 in the high ones.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn quants4(w: &[u8; 144], j: usize) -> __m512i {
    let v = at32(w, 16 + 32 * j);
    _mm512_and_si512(both(v, _mm256_srli_epi16::<4>(v)), _mm512_set1_epi8(0x0f))
}

/// The scales, and the mins, of the eight groups of a `Q4_K` super-block,
/// a byte each.
#[inline]
fn scales4(w: &[u8; 144]) -> [u64; 2] {
    let u = |at: usize| u32::from_le_bytes([w[at], w[at + 1], w[at + 2], w[at + 3]]);
    let (a, b, c) = (u(4), u(8), u(12));
    let low = |v: u32| u64::from(v & 0x3f3f_3f3f);
    let high = |v: u32, top: u32| u64::from((v & 0x0f0f_0f0f) | ((top >> 6 & 0x0303_0303) << 4));
    [low(a) | high(c, a) << 32, low(b) | high(c >> 4, b) << 32]
}

/// Adds to `acc`, two sums per row, the products of a row of `Q4_K`
/// weights with rows of activations `xstride` bytes apart.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
pub(super) fn row4(w: &[u8], act: &[u8], xstride: usize, acc: &mut [f32]) {
    let index = {
        let mut i = [_mm512_setzero_si512(); 4];
        for (j, i) in (0i16..).zip(&mut i) {
            let (a, b) = (_mm256_set1_epi16(2 * j), _mm256_set1_epi16(2 * j + 1));
            *i = both(a, b);
        }
        i
    };
    for (b, wb) in w.as_chunks::<144>().0.iter().enumerate() {
        for at in [0, 64, 128] {
            soon(wb, 2 * AHEAD * w.len() + at);
        }
        let (d, dmin) = (f16(wb), f16(&wb[2..]));
        let [scales, mins] = scales4(wb);
        let scales =
            _mm512_castsi128_si512(_mm_cvtepu8_epi16(_mm_cvtsi64_si128(scales.cast_signed())));
        let mins = _mm_cvtsi64_si128(mins.cast_signed());
        // Each min applies to two sums of 16 quants.
        let mins = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mins, mins));
        let mut q = [_mm512_setzero_si512(); 4];
        let mut sc = [_mm512_setzero_si512(); 4];
        for j in 0..4 {
            q[j] = quants4(wb, j);
            sc[j] = _mm512_permutexvar_epi16(index[j], scales);
        }
        for (x, a) in act
            .chunks_exact(xstride)
            .zip(acc.as_chunks_mut::<2>().0.iter_mut())
        {
            let Some(x) = x[292 * b..].first_chunk::<292>() else {
                return;
            };
            let mut sum = _mm512_setzero_si512();
            for j in 0..4 {
                let p = _mm512_maddubs_epi16(q[j], at64(x, 4 + 64 * j));
                sum = _mm512_dpwssd_epi32(sum, p, sc[j]);
            }
            let summ = _mm512_castsi256_si512(_mm256_madd_epi16(mins, at32(x, 260)));
            let xd = f32_at(x);
            #[allow(clippy::cast_precision_loss)]
            {
                a[0] += (d * xd) * _mm512_reduce_add_epi32(sum) as f32;
                a[1] += (dmin * xd)
                    * _mm512_reduce_add_epi32(_mm512_zextsi256_si512(_mm512_castsi512_si256(summ)))
                        as f32;
            }
        }
    }
}

/// [`row4`] for `Q6_K`, with one sum per row.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
pub(super) fn row6(w: &[u8], act: &[u8], xstride: usize, acc: &mut [f32]) {
    let index = {
        let mut i = [_mm512_setzero_si512(); 4];
        for (j, i) in (0i64..).zip(&mut i) {
            // Eight words of each of four scales.
            const ONES: i64 = 0x0001_0001_0001_0001;
            let g = 4 * j;
            let (a, b, c, d) = (g * ONES, (g + 1) * ONES, (g + 2) * ONES, (g + 3) * ONES);
            *i = _mm512_setr_epi64(a, a, b, b, c, c, d, d);
        }
        i
    };
    for (b, wb) in w.as_chunks::<210>().0.iter().enumerate() {
        let d = f16(&wb[208..]);
        let ([q0, q1], [q2, q3]) = (quants6(wb, 0), quants6(wb, 1));
        let q = [q0, q1, q2, q3];
        // The scales end the block's bytes but for the float.
        let scales = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(at32(wb, 176)));
        let wide = _mm512_castsi256_si512(scales);
        let mut sc = [_mm512_setzero_si512(); 4];
        for (s, i) in sc.iter_mut().zip(&index) {
            *s = _mm512_permutexvar_epi16(*i, wide);
        }
        // 32·scale per group of 16, for the offset of the quants.
        let off = _mm256_slli_epi16::<5>(scales);
        for (x, a) in act.chunks_exact(xstride).zip(acc.iter_mut()) {
            let Some(x) = x[292 * b..].first_chunk::<292>() else {
                return;
            };
            let mut sum = _mm512_setzero_si512();
            for j in 0..4 {
                let p = _mm512_maddubs_epi16(q[j], at64(x, 4 + 64 * j));
                sum = _mm512_dpwssd_epi32(sum, p, sc[j]);
            }
            let less = _mm512_zextsi256_si512(_mm256_madd_epi16(off, at32(x, 260)));
            let s = _mm512_reduce_add_epi32(_mm512_sub_epi32(sum, less));
            #[allow(clippy::cast_precision_loss)]
            {
                *a += (d * f32_at(x)) * s as f32;
            }
        }
    }
}

/// Sets `out[r]` to the four sums of each of four rows of `Q8_0` weights,
/// `ws` bytes apart, with one row of activations. Each block's sums wait
/// for the last one's, so that four rows at once keep the CPU busy.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
pub(super) fn rows8(w: &[u8], ws: usize, x: &[u8], out: &mut [f32; TILE]) {
    let spread = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let (a, b) = (
        w[..ws].as_chunks::<34>().0,
        w[ws..2 * ws].as_chunks::<34>().0,
    );
    let (c, d) = (
        w[2 * ws..3 * ws].as_chunks::<34>().0,
        w[3 * ws..4 * ws].as_chunks::<34>().0,
    );
    let mut acc = _mm512_setzero_ps();
    for ((((a, b), c), d), x) in a.iter().zip(b).zip(c).zip(d).zip(x.as_chunks::<36>().0) {
        let xq = _mm512_broadcast_i64x4(at32(x, 4));
        for w in [a, b, c, d] {
            soon(w, AHEAD * ws);
        }
        let (w0, w1) = (both(at32(a, 2), at32(b, 2)), both(at32(c, 2), at32(d, 2)));
        // |w| times x with w's sign.
        let none = _mm512_setzero_si512();
        let x0 = _mm512_mask_sub_epi8(xq, _mm512_movepi8_mask(w0), none, xq);
        let x1 = _mm512_mask_sub_epi8(xq, _mm512_movepi8_mask(w1), none, xq);
        let s0 = _mm512_dpbusd_epi32(none, _mm512_abs_epi8(w0), x0);
        let s1 = _mm512_dpbusd_epi32(none, _mm512_abs_epi8(w1), x1);
        // Value p goes to lane p/4 mod 4 of its row's four.
        let s = _mm512_add_epi32(
            _mm512_shuffle_i64x2::<0b10_00_10_00>(s0, s1),
            _mm512_shuffle_i64x2::<0b11_01_11_01>(s0, s1),
        );
        let ds = _mm_mul_ps(
            _mm_setr_ps(f16(a), f16(b), f16(c), f16(d)),
            _mm_set1_ps(f32_at(x)),
        );
        let ds = _mm512_permutexvar_ps(spread, _mm512_castps128_ps512(ds));
        acc = _mm512_add_ps(acc, _mm512_mul_ps(ds, _mm512_cvtepi32_ps(s)));
    }
    storef(out, acc);
}

/// Unpacks row `r` of a panel of `Q8_0` weights.
#[target_feature(enable = "avx512f")]
fn unpack8(w: &[u8], r: usize, dst: &mut [Quad8]) {
    let flip = _mm256_set1_epi8(-128);
    for (w, dst) in w.as_chunks::<34>().0.iter().zip(dst) {
        let v = _mm256_xor_si256(at32(w, 2), flip);
        // SAFETY: a row of the quad holds 32 writable bytes.
        unsafe { _mm256_storeu_si256(dst.q[r].as_mut_ptr().cast(), v) };
        dst.d[r] = f16(w);
    }
}

/// Unpacks row `r` of a panel of `qt` weights.
#[target_feature(enable = "avx2,avx512f,avx512bw")]
fn unpack_k(qt: QType, w: &[u8], r: usize, dst: &mut [QuadK]) {
    if qt == QType::Q4K {
        for (w, dst) in w.as_chunks::<144>().0.iter().zip(dst) {
            for j in 0..4 {
                let q = quants4(w, j);
                put32(&mut dst.q[r], 64 * j, _mm512_castsi512_si256(q));
                put32(
                    &mut dst.q[r],
                    64 * j + 32,
                    _mm512_extracti64x4_epi64::<1>(q),
                );
            }
            for j in 0..8 {
                let (s, m) = scale_min_k4(j, &w[4..16]);
                dst.scale[r][j] = i32::from(s);
                dst.min[r][j] = i32::from(m);
            }
            (dst.d[r], dst.dmin[r]) = (f16(w), f16(&w[2..]));
        }
    } else {
        for (w, dst) in w.as_chunks::<210>().0.iter().zip(dst) {
            for h in 0..2 {
                let [a, b] = quants6(w, h);
                for (i, v) in [a, b].into_iter().enumerate() {
                    let at = 128 * h + 64 * i;
                    put32(&mut dst.q[r], at, _mm512_castsi512_si256(v));
                    put32(&mut dst.q[r], at + 32, _mm512_extracti64x4_epi64::<1>(v));
                }
            }
            for (s, &b) in dst.scale[r].iter_mut().zip(&w[192..208]) {
                *s = i32::from(b.cast_signed()) & 0xffff;
            }
            dst.d[r] = f16(&w[208..]);
        }
    }
}

/// Adds to `acc[lane][r]` the products of four rows of `Q8_0` weights with
/// a tile of activations.
#[target_feature(enable = "avx2,avx512f,avx512vnni")]
fn quad8(w: &[Quad8], x: &[u8], acc: &mut [[[f32; TILE]; QUAD]]) {
    for (w, x) in w.iter().zip(x.as_chunks::<{ 64 * 13 }>().0) {
        let xd = _mm512_castsi512_ps(at64(x, 64 * 12));
        let mut d = [xd; QUAD];
        for r in 0..QUAD {
            d[r] = _mm512_mul_ps(_mm512_set1_ps(w.d[r]), xd);
        }
        for (l, acc) in acc.iter_mut().enumerate().take(4) {
            let (x0, x1) = (at64(x, 64 * l), at64(x, 64 * (l + 4)));
            let less = at64(x, 64 * (8 + l));
            for r in 0..QUAD {
                let s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), four(&w.q[r], 4 * l), x0);
                let s = _mm512_dpbusd_epi32(s, four(&w.q[r], 4 * l + 16), x1);
                let s = _mm512_cvtepi32_ps(_mm512_sub_epi32(s, less));
                let v = _mm512_add_ps(loadf(&acc[r]), _mm512_mul_ps(d[r], s));
                storef(&mut acc[r], v);
            }
        }
    }
}

/// [`quad8`] for `Q4_K`: sums, then what the mins take away.
#[target_feature(enable = "avx2,avx512f,avx512vnni")]
fn quad4(w: &[QuadK], x: &[u8], acc: &mut [[[f32; TILE]; QUAD]]) {
    let [plus, minus] = acc else { return };
    for (w, x) in w.iter().zip(x.as_chunks::<{ 64 * 73 }>().0) {
        let none = _mm512_setzero_si512();
        let (mut sums, mut less) = ([none; QUAD], [none; QUAD]);
        for j in 0..8 {
            // Two sums, as 32 products may not fit 16 bits.
            let (mut s, mut t) = ([none; QUAD], [none; QUAD]);
            for g in 0..4 {
                let at = 32 * j + 8 * g;
                let (x0, x1) = (at64(x, 16 * at), at64(x, 16 * at + 64));
                for r in 0..QUAD {
                    s[r] = _mm512_dpbusd_epi32(s[r], four(&w.q[r], at), x0);
                }
                for r in 0..QUAD {
                    t[r] = _mm512_dpbusd_epi32(t[r], four(&w.q[r], at + 4), x1);
                }
            }
            let of = at64(x, 64 * (64 + j));
            for r in 0..QUAD {
                let scale = _mm512_set1_epi32(w.scale[r][j]);
                sums[r] = _mm512_dpwssd_epi32(sums[r], s[r], scale);
                sums[r] = _mm512_dpwssd_epi32(sums[r], t[r], scale);
                less[r] = _mm512_dpwssd_epi32(less[r], of, _mm512_set1_epi32(w.min[r][j]));
            }
        }
        let xd = _mm512_castsi512_ps(at64(x, 64 * 72));
        for r in 0..QUAD {
            let v = _mm512_mul_ps(_mm512_set1_ps(w.d[r]), xd);
            let v = _mm512_mul_ps(v, _mm512_cvtepi32_ps(sums[r]));
            let v = _mm512_add_ps(loadf(&plus[r]), v);
            storef(&mut plus[r], v);
            let v = _mm512_mul_ps(_mm512_set1_ps(w.dmin[r]), xd);
            let v = _mm512_mul_ps(v, _mm512_cvtepi32_ps(less[r]));
            let v = _mm512_add_ps(loadf(&minus[r]), v);
            storef(&mut minus[r], v);
        }
    }
}

/// [`quad8`] for `Q6_K`, with one sum.
#[target_feature(enable = "avx2,avx512f,avx512vnni")]
fn quad6(w: &[QuadK], x: &[u8], acc: &mut [[[f32; TILE]; QUAD]]) {
    let [acc] = acc else { return };
    for (w, x) in w.iter().zip(x.as_chunks::<{ 64 * 97 }>().0) {
        let none = _mm512_setzero_si512();
        let mut sums = [none; QUAD];
        for e in 0..16 {
            // Eight products less 32 times their activations (the quants
            // are 32 more than their values) fit 16 bits.
            for h in 0..2 {
                let at = 16 * e + 8 * h;
                let (x0, x1) = (at64(x, 16 * at), at64(x, 16 * at + 64));
                let less = at64(x, 64 * (64 + 2 * e + h));
                for r in 0..QUAD {
                    let s = _mm512_dpbusd_epi32(none, four(&w.q[r], at), x0);
                    let s = _mm512_dpbusd_epi32(s, four(&w.q[r], at + 4), x1);
                    let s = _mm512_sub_epi32(s, less);
                    sums[r] = _mm512_dpwssd_epi32(sums[r], s, _mm512_set1_epi32(w.scale[r][e]));
                }
            }
        }
        let xd = _mm512_castsi512_ps(at64(x, 64 * 96));
        for r in 0..QUAD {
            let v = _mm512_mul_ps(_mm512_set1_ps(w.d[r]), xd);
            let v = _mm512_mul_ps(v, _mm512_cvtepi32_ps(sums[r]));
            let v = _mm512_add_ps(loadf(&acc[r]), v);
            storef(&mut acc[r], v);
        }
    }
}

/// Rows of weights unpacked at a time: the blocks of [`Slab::BLOCKS`] of
/// them stay in the second level of cache.
const PANEL: usize = 64;

/// What a kernel of four rows of weights works on: unpacked blocks, as
/// many of which are done at a time as leave a tile's activations in the
/// first level of cache.
trait Slab: Copy + Default + 'static {
    const BLOCKS: usize;
    fn unpack(qt: QType, w: &[u8], r: usize, dst: &mut [Self]);
    fn run(qt: QType, w: &[Self], x: &[u8], acc: &mut [[[f32; TILE]; QUAD]]);
    fn scratch() -> &'static std::thread::LocalKey<Cell<Scratch<Self>>>;
}

/// A thread's unpacked weights and float sums, which grow once.
type Scratch<S> = (Vec<S>, Vec<[[f32; TILE]; QUAD]>);

thread_local! {
    static PANEL8: Cell<Scratch<Quad8>> = const { Cell::new((Vec::new(), Vec::new())) };
    static PANELK: Cell<Scratch<QuadK>> = const { Cell::new((Vec::new(), Vec::new())) };
}

impl Slab for Quad8 {
    const BLOCKS: usize = 32;
    fn unpack(_: QType, w: &[u8], r: usize, dst: &mut [Self]) {
        // SAFETY: `product` checked the CPU; so below.
        unsafe { unpack8(w, r, dst) }
    }
    fn run(_: QType, w: &[Self], x: &[u8], acc: &mut [[[f32; TILE]; QUAD]]) {
        // SAFETY: as above.
        unsafe { quad8(w, x, acc) }
    }
    fn scratch() -> &'static std::thread::LocalKey<Cell<Scratch<Self>>> {
        &PANEL8
    }
}

impl Slab for QuadK {
    const BLOCKS: usize = 4;
    fn unpack(qt: QType, w: &[u8], r: usize, dst: &mut [Self]) {
        // SAFETY: as above.
        unsafe { unpack_k(qt, w, r, dst) }
    }
    fn run(qt: QType, w: &[Self], x: &[u8], acc: &mut [[[f32; TILE]; QUAD]]) {
        // SAFETY: as above.
        unsafe {
            if qt == QType::Q4K {
                quad4(w, x, acc);
            } else {
                quad6(w, x, acc);
            }
        }
    }
    fn scratch() -> &'static std::thread::LocalKey<Cell<Scratch<Self>>> {
        &PANELK
    }
}

/// Sets `out`, `[rows of weights, m]`, to the products of the weights `w`,
/// `ws` bytes and `nb` blocks a row, with tiles of `m` rows of activations
/// (see [`super::repack`]). Without [`super::has_tiles`] it does nothing.
pub(in crate::tensor) fn product(
    qt: QType,
    w: &[u8],
    [ws, nb]: [usize; 2],
    tiles: &[u8],
    m: usize,
    out: &mut [f32],
) -> Result<()> {
    if !super::has_tiles() {
        return Err(StatError::InvalidParameter("the CPU lacks AVX-512 VNNI"));
    }
    match qt {
        QType::Q8_0 => panels::<Quad8>(qt, w, [ws, nb], tiles, m, out),
        QType::Q4K | QType::Q6K => panels::<QuadK>(qt, w, [ws, nb], tiles, m, out),
    }
}

fn panels<S: Slab>(
    qt: QType,
    w: &[u8],
    [ws, nb]: [usize; 2],
    tiles: &[u8],
    m: usize,
    out: &mut [f32],
) -> Result<()> {
    let n = out.len() / m;
    let threads = looma::current_num_threads();
    let rows = (n / (4 * threads)).clamp(1, PANEL).next_multiple_of(QUAD);
    let failed = AtomicBool::new(false);
    let one = |(p, out): (usize, &mut [f32])| {
        let mut s = S::scratch().take();
        if panel(qt, &w[p * rows * ws..], [ws, nb], tiles, m, out, &mut s).is_err() {
            failed.store(true, Relaxed);
        }
        S::scratch().set(s);
    };
    if threads > 1 && m * n * nb * qt.block_size() > 1 << 18 {
        // The other threads may take all the work this time, but not the next.
        let mut s = S::scratch().take();
        let room = make_room(qt, rows.min(n), nb, m, &mut s);
        S::scratch().set(s);
        room?;
        out.par_chunks_mut(rows * m).enumerate().for_each(one);
    } else {
        out.chunks_mut(rows * m).enumerate().for_each(one);
    }
    if failed.into_inner() {
        return Err(StatError::InvalidParameter("out of memory"));
    }
    Ok(())
}

/// Grows the scratch to what a panel of `rows` rows takes.
fn make_room<S: Slab>(
    qt: QType,
    rows: usize,
    nb: usize,
    m: usize,
    (quads, sums): &mut Scratch<S>,
) -> Result<()> {
    let count = rows.div_ceil(QUAD);
    grown(quads, count * nb)?;
    grown(sums, count * m.div_ceil(TILE) * super::lanes(qt))
}

/// One panel of [`panels`].
fn panel<S: Slab>(
    qt: QType,
    w: &[u8],
    [ws, nb]: [usize; 2],
    tiles: &[u8],
    m: usize,
    out: &mut [f32],
    s: &mut Scratch<S>,
) -> Result<()> {
    let rows = out.len() / m;
    let (count, nt, lanes) = (rows.div_ceil(QUAD), m.div_ceil(TILE), super::lanes(qt));
    make_room(qt, rows, nb, m, s)?;
    let (quads, sums) = s;
    let quads = &mut quads[..count * nb];
    let sums = &mut sums[..count * nt * lanes];
    if rows < count * QUAD {
        quads[(count - 1) * nb..].fill(S::default());
    }
    for (r, w) in w.chunks_exact(ws).enumerate().take(rows) {
        S::unpack(qt, w, r % QUAD, &mut quads[r / QUAD * nb..][..nb]);
    }
    sums.fill([[0.0; TILE]; QUAD]);
    let tb = super::tile_block_bytes(qt);
    for b0 in (0..nb).step_by(S::BLOCKS) {
        let len = S::BLOCKS.min(nb - b0);
        for t in 0..nt {
            let x = &tiles[(t * nb + b0) * tb..][..len * tb];
            for (q, quad) in quads.chunks_exact(nb).enumerate() {
                let acc = &mut sums[(q * nt + t) * lanes..][..lanes];
                S::run(qt, &quad[b0..b0 + len], x, acc);
            }
        }
    }
    for (r, row) in out.chunks_exact_mut(m).enumerate() {
        let sums = &sums[r / QUAD * nt * lanes..][..nt * lanes];
        for (row, s) in row.chunks_mut(TILE).zip(sums.chunks_exact(lanes)) {
            let r = r % QUAD;
            match s {
                [a, b, c, d] => {
                    for (i, o) in row.iter_mut().enumerate() {
                        *o = (a[r][i] + c[r][i]) + (b[r][i] + d[r][i]);
                    }
                }
                [a, b] => {
                    for (i, o) in row.iter_mut().enumerate() {
                        *o = a[r][i] - b[r][i];
                    }
                }
                _ => row.copy_from_slice(&s[0][r][..row.len()]),
            }
        }
    }
    Ok(())
}

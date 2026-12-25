//! Kernels of products by block-quantized weights.
//!
//! A kernel multiplies one row of weights by a tile of rows of int8
//! activations, block by block: the weights' block is unpacked once and
//! reused for every row of the tile. For each row it adds to `lanes`
//! float accumulators (4 for Q8_0, 2 for Q4_K, 1 for Q6_K) exactly the
//! terms mimir's `qdotQ8_0Go`, `qdotQ4KGo` and `qdotQ6KGo` add, in their
//! order: integer sums are exact in any order, and each float operation is
//! the same one, so every kernel here agrees with mimir bit for bit.
//!
//! This is one of the few modules allowed `unsafe`: the AVX2 kernels
//! need it to load vectors from slices and to be called after the CPU
//! check. Every load goes through a helper that takes a fixed-size array
//! reference, so no pointer leaves its bounds.
#![allow(unsafe_code)]
// Block sizes are named by their dtype's layout; slices of them read
// more plainly than arrays here.
#![allow(clippy::chunks_exact_to_as_chunks)]

use super::half::F16;
use super::quant::QType;

/// Float accumulators per row of activations.
pub(super) const fn lanes(qt: QType) -> usize {
    match qt {
        QType::Q8_0 => 4,
        QType::Q4K => 2,
        QType::Q6K => 1,
    }
}

/// The product from a row's accumulators, as mimir combines them.
#[inline]
pub(super) fn combine(qt: QType, a: &[f32]) -> f32 {
    match qt {
        QType::Q8_0 => (a[0] + a[2]) + (a[1] + a[3]),
        QType::Q4K => a[0] - a[1],
        QType::Q6K => a[0],
    }
}

/// Whether the AVX2 kernels can run here.
#[inline]
pub(super) fn has_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Decodes the whole blocks of `b` to `y`, if the CPU has the vectors.
pub(super) fn decode(qt: QType, y: &mut [f32], b: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") && has_simd() {
            // SAFETY: the CPU has the features.
            unsafe { decode::wide(qt, y, b) };
            return true;
        }
        if has_simd() {
            // SAFETY: the CPU has the feature.
            unsafe { decode::avx2(qt, y, b) };
            return true;
        }
    }
    let _ = (qt, y, b);
    false
}

/// Adds to `acc` (`lanes` values per row, zeroed by the caller) the
/// products of the weights `w`, one row of blocks of `qt`, with the rows
/// of activations in `act`, `xstride` bytes each.
#[inline]
pub(super) fn row(qt: QType, simd: bool, w: &[u8], act: &[u8], xstride: usize, acc: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: `simd` is only true when `has_simd` found AVX2 on this
        // CPU, which is all the callee requires.
        unsafe { avx2::row(qt, w, act, xstride, acc) };
        return;
    }
    let _ = simd;
    portable(qt, w, act, xstride, acc);
}

#[inline]
fn le16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline]
fn f16(b: &[u8]) -> f32 {
    F16(le16(b)).to_f32()
}

#[inline]
fn f32_at(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn i16_at(b: &[u8]) -> i32 {
    i32::from(i16::from_le_bytes([b[0], b[1]]))
}

/// The 6-bit scale and min of sub-block `j` from the twelve bytes `s`, as
/// ggml's `get_scale_min_k4`.
#[inline(always)]
pub(super) fn scale_min_k4(j: usize, s: &[u8]) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        (
            (s[j + 4] & 0xf) | ((s[j - 4] >> 6) << 4),
            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
        )
    }
}

/// Quant `l` of group `k` (0..4) of a Q6_K half super-block.
#[inline]
pub(super) fn q6(ql: &[u8], qh: &[u8], k: usize, l: usize) -> i32 {
    let mut lo = ql[l + 32 * (k & 1)];
    if k >= 2 {
        lo >>= 4;
    }
    i32::from((lo & 0xf) | (((qh[l] >> (2 * k)) & 3) << 4))
}

#[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
fn portable(qt: QType, w: &[u8], act: &[u8], xstride: usize, acc: &mut [f32]) {
    let n = lanes(qt);
    match qt {
        QType::Q8_0 => {
            for (b, wb) in w.chunks_exact(34).enumerate() {
                let d = f16(wb);
                for (x, a) in act.chunks_exact(xstride).zip(acc.chunks_exact_mut(n)) {
                    let xb = &x[36 * b..36 * b + 36];
                    let mut s = [0i32; 4];
                    for (p, (&u, &v)) in wb[2..].iter().zip(&xb[4..]).enumerate() {
                        s[p / 4 % 4] += i32::from(u as i8) * i32::from(v as i8);
                    }
                    let dd = d * f32_at(xb);
                    for (o, &v) in a.iter_mut().zip(&s) {
                        *o += dd * v as f32;
                    }
                }
            }
        }
        QType::Q4K => {
            for (b, wb) in w.chunks_exact(144).enumerate() {
                let (d, dmin, scales) = (f16(wb), f16(&wb[2..]), &wb[4..16]);
                for (x, a) in act.chunks_exact(xstride).zip(acc.chunks_exact_mut(n)) {
                    let xb = &x[292 * b..292 * b + 292];
                    let (xq, sums) = (&xb[4..260], &xb[260..292]);
                    let (mut sumi, mut summ) = (0i32, 0i32);
                    for j in 0..4 {
                        let q = &wb[16 + 32 * j..48 + 32 * j];
                        let (mut lo, mut hi) = (0i32, 0i32);
                        for (l, &v) in q.iter().enumerate() {
                            lo += i32::from(v & 0xf) * i32::from(xq[64 * j + l] as i8);
                            hi += i32::from(v >> 4) * i32::from(xq[64 * j + 32 + l] as i8);
                        }
                        let (sc0, m0) = scale_min_k4(2 * j, scales);
                        let (sc1, m1) = scale_min_k4(2 * j + 1, scales);
                        sumi = sumi.wrapping_add(i32::from(sc0) * lo + i32::from(sc1) * hi);
                        summ = summ.wrapping_add(
                            i32::from(m0) * (i16_at(&sums[8 * j..]) + i16_at(&sums[8 * j + 2..]))
                                + i32::from(m1)
                                    * (i16_at(&sums[8 * j + 4..]) + i16_at(&sums[8 * j + 6..])),
                        );
                    }
                    let xd = f32_at(xb);
                    a[0] += (d * xd) * sumi as f32;
                    a[1] += (dmin * xd) * summ as f32;
                }
            }
        }
        QType::Q6K => {
            for (b, wb) in w.chunks_exact(210).enumerate() {
                let d = f16(&wb[208..]);
                for (x, a) in act.chunks_exact(xstride).zip(acc.chunks_exact_mut(n)) {
                    let xb = &x[292 * b..292 * b + 292];
                    let (xq, sums) = (&xb[4..260], &xb[260..292]);
                    let mut sumi = 0i32;
                    for g in 0..16 {
                        let (h, k, l0) = (g / 8, g % 8 / 2, 16 * (g % 2));
                        let (ql, qh) = (&wb[64 * h..], &wb[128 + 32 * h..]);
                        let mut s = 0i32;
                        for l in l0..l0 + 16 {
                            s += q6(ql, qh, k, l) * i32::from(xq[128 * h + 32 * k + l] as i8);
                        }
                        let sc = i32::from(wb[192 + g] as i8);
                        sumi = sumi
                            .wrapping_add(sc.wrapping_mul(s))
                            .wrapping_sub((32 * sc).wrapping_mul(i16_at(&sums[2 * g..])));
                    }
                    a[0] += (d * f32_at(xb)) * sumi as f32;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod decode {
    use super::{f16, scale_min_k4, QType};
    use std::arch::x86_64::*;

    /// Writes `s·q − m`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn put_avx2(y: &mut [f32; 32], q: __m256i, s: [f32; 2], m: f32) {
        let m = _mm256_set1_ps(m);
        let halves = [_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q)];
        for ((y, q), s) in y.as_chunks_mut::<16>().0.iter_mut().zip(halves).zip(s) {
            let s = _mm256_set1_ps(s);
            let eight = [q, _mm_unpackhi_epi64(q, q)];
            for (y, q) in y.as_chunks_mut::<8>().0.iter_mut().zip(eight) {
                let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                let v = _mm256_sub_ps(_mm256_mul_ps(s, v), m);
                // SAFETY: `y` points to eight writable floats.
                unsafe { _mm256_storeu_ps(y.as_mut_ptr(), v) };
            }
        }
    }

    /// The same.
    #[inline]
    #[target_feature(enable = "avx2,avx512f")]
    fn put_wide(y: &mut [f32; 32], q: __m256i, s: [f32; 2], m: f32) {
        let m = _mm512_set1_ps(m);
        let halves = [_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q)];
        for ((y, q), s) in y.as_chunks_mut::<16>().0.iter_mut().zip(halves).zip(s) {
            let v = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q));
            let v = _mm512_sub_ps(_mm512_mul_ps(_mm512_set1_ps(s), v), m);
            // SAFETY: `y` points to 16 writable floats.
            unsafe { _mm512_storeu_ps(y.as_mut_ptr(), v) };
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(b: &[u8; 32]) -> __m256i {
        // SAFETY: `b` points to 32 readable bytes; the load is unaligned.
        unsafe { _mm256_loadu_si256(b.as_ptr().cast()) }
    }

    macro_rules! decoders {
        ($($name:ident, $put:ident, $features:literal;)*) => {$(
            #[target_feature(enable = $features)]
            pub(super) fn $name(qt: QType, y: &mut [f32], b: &[u8]) {
                let low = _mm256_set1_epi8(0x0f);
                match qt {
                    QType::Q8_0 => {
                        for (y, b) in y.as_chunks_mut().0.iter_mut().zip(b.as_chunks::<34>().0) {
                            if let Some(q) = b.last_chunk() {
                                $put(y, load(q), [f16(b); 2], 0.0);
                            }
                        }
                    }
                    QType::Q4K => {
                        for (y, b) in y.as_chunks_mut::<256>().0.iter_mut().zip(b.as_chunks::<144>().0) {
                            let (d, dmin) = (f16(b), f16(&b[2..]));
                            let (y, _) = y.as_chunks_mut::<32>();
                            let (y, _) = y.as_chunks_mut::<2>();
                            for (j, ([lo, hi], q)) in y.iter_mut().zip(b[16..].as_chunks().0).enumerate() {
                                let q = load(q);
                                let (s, m) = scale_min_k4(2 * j, &b[4..16]);
                                let (s, m) = (d * f32::from(s), dmin * f32::from(m));
                                $put(lo, _mm256_and_si256(q, low), [s; 2], m);
                                let (s, m) = scale_min_k4(2 * j + 1, &b[4..16]);
                                let (s, m) = (d * f32::from(s), dmin * f32::from(m));
                                let q = _mm256_and_si256(_mm256_srli_epi16::<4>(q), low);
                                $put(hi, q, [s; 2], m);
                            }
                        }
                    }
                    QType::Q6K => {
                        let (two, bias) = (_mm256_set1_epi8(0x30), _mm256_set1_epi8(32));
                        for (y, b) in y.as_chunks_mut::<256>().0.iter_mut().zip(b.as_chunks::<210>().0) {
                            let d = f16(&b[208..]);
                            let scales = b[192..208].as_chunks::<2>().0;
                            let (ql, qh) = (b[..128].as_chunks::<32>().0, b[128..192].as_chunks().0);
                            for (j, (y, s)) in y.as_chunks_mut().0.iter_mut().zip(scales).enumerate() {
                                // Four runs of 32 share the high bits.
                                let l = load(&ql[j / 4 * 2 + j % 2]);
                                let h = load(&qh[j / 4]);
                                let (l, h) = match j % 4 {
                                    0 => (l, _mm256_slli_epi16::<4>(h)),
                                    1 => (l, _mm256_slli_epi16::<2>(h)),
                                    2 => (_mm256_srli_epi16::<4>(l), h),
                                    _ => (_mm256_srli_epi16::<4>(l), _mm256_srli_epi16::<2>(h)),
                                };
                                let q = _mm256_or_si256(_mm256_and_si256(l, low), _mm256_and_si256(h, two));
                                let s = s.map(|s| d * f32::from(s.cast_signed()));
                                $put(y, _mm256_sub_epi8(q, bias), s, 0.0);
                            }
                        }
                    }
                }
            }
        )*};
    }

    decoders! {
        avx2, put_avx2, "avx2";
        wide, put_wide, "avx2,avx512f";
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{f16, f32_at, scale_min_k4, QType};
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_abs_epi8, _mm256_add_epi32, _mm256_and_si256,
        _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_or_si256, _mm256_set1_epi16,
        _mm256_set1_epi8, _mm256_set_m128i, _mm256_setzero_si256, _mm256_sign_epi8,
        _mm256_slli_epi16, _mm256_srli_epi16, _mm_add_epi32, _mm_add_ps, _mm_cvtepi32_ps,
        _mm_cvtsi128_si32, _mm_loadu_ps, _mm_loadu_si128, _mm_mul_ps, _mm_set1_epi16, _mm_set1_ps,
        _mm_shuffle_epi32, _mm_storeu_ps,
    };

    /// Loads 32 bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(b: &[u8; 32]) -> __m256i {
        // SAFETY: `b` points to 32 readable bytes; the load is unaligned.
        unsafe { _mm256_loadu_si256(b.as_ptr().cast()) }
    }

    /// Loads 16 bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load16(b: &[u8; 16]) -> __m128i {
        // SAFETY: `b` points to 16 readable bytes; the load is unaligned.
        unsafe { _mm_loadu_si128(b.as_ptr().cast()) }
    }

    /// The 32 bytes of `b` from `at`. The slice index checks the bounds.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn at(b: &[u8], at: usize) -> __m256i {
        match b[at..at + 32].first_chunk::<32>() {
            Some(c) => load(c),
            None => _mm256_setzero_si256(),
        }
    }

    /// The 16 bytes of `b` from `at`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn at16(b: &[u8], at: usize) -> __m128i {
        match b[at..at + 16].first_chunk::<16>() {
            Some(c) => load16(c),
            None => _mm256_castsi256_si128(_mm256_setzero_si256()),
        }
    }

    /// The wrapping sum of the eight int32 of `v`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b00_00_11_10>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b00_00_00_01>(s));
        _mm_cvtsi128_si32(s)
    }

    /// See [`super::row`].
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
    pub(super) fn row(qt: QType, w: &[u8], act: &[u8], xstride: usize, acc: &mut [f32]) {
        match qt {
            QType::Q8_0 => {
                let ones = _mm256_set1_epi16(1);
                for (b, wb) in w.chunks_exact(34).enumerate() {
                    let d = f16(wb);
                    let wq = at(wb, 2);
                    let aw = _mm256_abs_epi8(wq);
                    for (x, a) in act.chunks_exact(xstride).zip(acc.chunks_exact_mut(4)) {
                        let xb = &x[36 * b..36 * b + 36];
                        // |w|·(x with w's sign): pairs fit int16, since
                        // activations stay within ±127.
                        let p = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(at(xb, 4), wq));
                        let p = _mm256_madd_epi16(p, ones);
                        // Eight sums of four values; value p goes to lane
                        // p/4 mod 4, so the halves fold together.
                        let s = _mm_add_epi32(
                            _mm256_castsi256_si128(p),
                            _mm256_extracti128_si256::<1>(p),
                        );
                        let dd = _mm_set1_ps(d * f32_at(xb));
                        let Some(a) = a.first_chunk_mut::<4>() else {
                            return;
                        };
                        // SAFETY: `a` points to four floats, readable and
                        // writable; the load and the store are unaligned.
                        unsafe {
                            let v = _mm_add_ps(
                                _mm_loadu_ps(a.as_ptr()),
                                _mm_mul_ps(dd, _mm_cvtepi32_ps(s)),
                            );
                            _mm_storeu_ps(a.as_mut_ptr(), v);
                        }
                    }
                }
            }
            QType::Q4K => {
                let low = _mm256_set1_epi8(0x0f);
                for (b, wb) in w.chunks_exact(144).enumerate() {
                    let (d, dmin, scales) = (f16(wb), f16(&wb[2..]), &wb[4..16]);
                    let mut q = [_mm256_setzero_si256(); 8];
                    let mut sc = [_mm256_setzero_si256(); 8];
                    let mut mins = [0u8; 32];
                    for j in 0..4 {
                        let v = at(wb, 16 + 32 * j);
                        q[2 * j] = _mm256_and_si256(v, low);
                        q[2 * j + 1] = _mm256_and_si256(_mm256_srli_epi16::<4>(v), low);
                    }
                    for j in 0..8 {
                        let (s, m) = scale_min_k4(j, scales);
                        sc[j] = _mm256_set1_epi16(i16::from(s));
                        // Each min applies to two sums of 16 quants.
                        mins[4 * j] = m;
                        mins[4 * j + 2] = m;
                    }
                    let mins = load(&mins);
                    for (x, a) in act.chunks_exact(xstride).zip(acc.chunks_exact_mut(2)) {
                        let xb = &x[292 * b..292 * b + 292];
                        let mut sumi = _mm256_setzero_si256();
                        for j in 0..8 {
                            let p = _mm256_maddubs_epi16(q[j], at(xb, 4 + 32 * j));
                            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, sc[j]));
                        }
                        let summ = _mm256_madd_epi16(mins, at(xb, 260));
                        let xd = f32_at(xb);
                        a[0] += (d * xd) * hsum(sumi) as f32;
                        a[1] += (dmin * xd) * hsum(summ) as f32;
                    }
                }
            }
            QType::Q6K => {
                let low = _mm256_set1_epi8(0x0f);
                let two = _mm256_set1_epi8(0x03);
                for (b, wb) in w.chunks_exact(210).enumerate() {
                    let d = f16(&wb[208..]);
                    let mut q = [_mm256_setzero_si256(); 8];
                    let mut sc = [_mm256_setzero_si256(); 8];
                    for h in 0..2 {
                        let (l0, l1, hi) =
                            (at(wb, 64 * h), at(wb, 64 * h + 32), at(wb, 128 + 32 * h));
                        let top = |v: __m256i| _mm256_slli_epi16::<4>(_mm256_and_si256(v, two));
                        q[4 * h] = _mm256_or_si256(_mm256_and_si256(l0, low), top(hi));
                        q[4 * h + 1] = _mm256_or_si256(
                            _mm256_and_si256(l1, low),
                            top(_mm256_srli_epi16::<2>(hi)),
                        );
                        q[4 * h + 2] = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(l0), low),
                            top(_mm256_srli_epi16::<4>(hi)),
                        );
                        q[4 * h + 3] = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(l1), low),
                            top(_mm256_srli_epi16::<6>(hi)),
                        );
                    }
                    for (g, s) in sc.iter_mut().enumerate() {
                        // Values 0..16 of the group take scale 2g, the
                        // rest scale 2g+1.
                        *s = _mm256_set_m128i(
                            _mm_set1_epi16(i16::from(wb[192 + 2 * g + 1] as i8)),
                            _mm_set1_epi16(i16::from(wb[192 + 2 * g] as i8)),
                        );
                    }
                    // 32·scale per group of 16, for the offset of the quants.
                    let off = _mm256_slli_epi16::<5>(_mm256_cvtepi8_epi16(at16(wb, 192)));
                    for (x, a) in act.chunks_exact(xstride).zip(acc.chunks_exact_mut(1)) {
                        let xb = &x[292 * b..292 * b + 292];
                        let mut sumi = _mm256_setzero_si256();
                        for g in 0..8 {
                            let p = _mm256_maddubs_epi16(q[g], at(xb, 4 + 32 * g));
                            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, sc[g]));
                        }
                        let corr = _mm256_madd_epi16(off, at(xb, 260));
                        let s = hsum(sumi).wrapping_sub(hsum(corr));
                        a[0] += (d * f32_at(xb)) * s as f32;
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) mod wide;

/// Rows of weights the AVX-512 kernels multiply at once.
pub(super) const QUAD: usize = 4;
/// Rows of activations per tile of the AVX-512 kernels.
pub(super) const TILE: usize = 16;

/// Whether the AVX-512 VNNI tile kernels can run here.
#[inline]
pub(super) fn has_tiles() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Groups of four quants, and of sums, per block of a tile.
const fn tile_parts(qt: QType) -> (usize, usize) {
    match qt {
        QType::Q8_0 => (8, 4),
        QType::Q4K => (64, 8),
        QType::Q6K => (64, 32),
    }
}

/// Bytes of one block of a tile: sixteen rows' quants interleaved in
/// groups of four, then their sums as int32, then their scales.
pub(super) const fn tile_block_bytes(qt: QType) -> usize {
    let (g, s) = tile_parts(qt);
    64 * (g + s + 1)
}

/// Interleaves up to sixteen rows of quantized activations (`act`,
/// `xstride` bytes each, `nb` blocks) into a tile at `dst`:
///
/// - group `g` of a block holds quants `4g..4g+4` of each row in turn, so
///   one instruction multiplies four weights by all sixteen rows;
/// - the sums are what each row's result is corrected by: for Q8_0, 128
///   times the sum of the quants of each float lane (the weights are
///   multiplied as unsigned, 128 more than their values); for Q4_K the
///   sum of each sub-block of 32; for Q6_K 32 times the sum of each
///   eight quants (the weights are multiplied as their quants, 32 more
///   than their values);
/// - the scales are each row's float scale.
///
/// Rows past the end of `act` are zero.
#[allow(clippy::cast_possible_wrap)]
pub(super) fn repack(qt: QType, act: &[u8], xstride: usize, nb: usize, dst: &mut [u8]) {
    let (groups, nsums) = tile_parts(qt);
    let tb = tile_block_bytes(qt);
    let (abs, abb) = match qt {
        QType::Q8_0 => (32, 36),
        QType::Q4K | QType::Q6K => (256, 292),
    };
    dst.fill(0);
    for (r, x) in act.chunks_exact(xstride).enumerate().take(TILE) {
        for b in 0..nb {
            let xb = &x[abb * b..abb * (b + 1)];
            let out = &mut dst[tb * b..tb * (b + 1)];
            let q = &xb[4..4 + abs];
            for g in 0..groups {
                out[64 * g + 4 * r..64 * g + 4 * r + 4].copy_from_slice(&q[4 * g..4 * g + 4]);
            }
            let sums = &mut out[64 * groups..64 * (groups + nsums)];
            for e in 0..nsums {
                let v: i32 = match qt {
                    QType::Q8_0 => {
                        let lane = |g: usize| {
                            q[4 * g..4 * g + 4]
                                .iter()
                                .map(|&c| i32::from(c as i8))
                                .sum::<i32>()
                        };
                        128 * (lane(e) + lane(e + 4))
                    }
                    QType::Q4K => i16_at(&xb[260 + 4 * e..]) + i16_at(&xb[262 + 4 * e..]),
                    QType::Q6K => {
                        32 * q[8 * e..8 * e + 8]
                            .iter()
                            .map(|&c| i32::from(c as i8))
                            .sum::<i32>()
                    }
                };
                sums[64 * e + 4 * r..64 * e + 4 * r + 4].copy_from_slice(&v.to_le_bytes());
            }
            out[64 * (groups + nsums) + 4 * r..64 * (groups + nsums) + 4 * r + 4]
                .copy_from_slice(&xb[..4]);
        }
    }
}

/// Adds to `acc` what [`row`] does, for four rows of weights `ws` bytes
/// apart, `[4, rows of activations, lanes]`. Requires [`has_tiles`].
#[inline]
pub(super) fn quad_rows(
    qt: QType,
    w: &[u8],
    ws: usize,
    act: &[u8],
    xstride: usize,
    acc: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_tiles() {
        let width = acc.len() / QUAD;
        if qt == QType::Q8_0 {
            for (i, x) in act.chunks_exact(xstride).enumerate() {
                let mut out = [0.0; TILE];
                // SAFETY: `has_tiles` found what the kernels need on this
                // CPU; so below.
                unsafe { wide::rows8(w, ws, x, &mut out) };
                for (acc, out) in acc.chunks_exact_mut(width).zip(out.chunks_exact(4)) {
                    for (a, o) in acc[4 * i..4 * i + 4].iter_mut().zip(out) {
                        *a += o;
                    }
                }
            }
            return;
        }
        for (w, acc) in w.chunks_exact(ws).zip(acc.chunks_exact_mut(width)) {
            // SAFETY: as above.
            unsafe {
                if qt == QType::Q4K {
                    wide::row4(w, act, xstride, acc);
                } else {
                    wide::row6(w, act, xstride, acc);
                }
            }
        }
        return;
    }
    let width = acc.len() / QUAD;
    for (w, acc) in w.chunks_exact(ws).zip(acc.chunks_exact_mut(width)) {
        row(qt, has_simd(), w, act, xstride, acc);
    }
}

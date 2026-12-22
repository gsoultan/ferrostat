//! Pooling over 2×2 squares side by side, for CPUs with AVX-512.

use std::arch::x86_64::*;

/// Whether the kernels run here and planes of `h` pairs of lines of `w`
/// elements, with `ow` squares side by side, lie in slices of these
/// lengths.
fn fits(x: usize, squares: usize, [h, w, ow]: [usize; 3]) -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && 2 * ow <= w
        && h.checked_mul(2 * w).is_some_and(|n| n <= x)
        && h.checked_mul(ow).is_some_and(|n| n <= squares)
}

/// Sets `out` to the largest of each square of `h` pairs of lines. Returns
/// whether it could.
pub(super) fn max(x: &[f32], [h, w, ow]: [usize; 3], out: &mut [f32]) -> bool {
    if !fits(x.len(), out.len(), [h, w, ow]) {
        return false;
    }
    // SAFETY: `fits` checked the CPU and the lengths.
    unsafe { largest(x.as_ptr(), [h, w, ow], out.as_mut_ptr()) };
    true
}

/// Sets the pairs of lines of `out` to 0 but for the first largest element
/// of each square, which gets the square's of `d`. Returns whether it
/// could.
pub(super) fn grad(x: &[f32], [h, w, ow]: [usize; 3], d: &[f32], out: &mut [f32]) -> bool {
    if out.len() < x.len() || !fits(x.len(), d.len(), [h, w, ow]) {
        return false;
    }
    // SAFETY: as above; `out` is as long as `x`.
    unsafe { give(x.as_ptr(), [h, w, ow], d.as_ptr(), out.as_mut_ptr()) };
    true
}

/// The masks of the first `n` squares: of 16, and of the 32 elements of a
/// line they lie on.
#[inline]
const fn masks(n: usize) -> (__mmask16, [__mmask16; 2]) {
    if n >= 16 {
        return (!0, [!0; 2]);
    }
    let wide = (1u32 << (2 * n)) - 1;
    ((1 << n) - 1, [wide as u16, (wide >> 16) as u16])
}

/// The elements at even and at odd places of the 32 from `x` on that `k`
/// names, zero for the rest.
///
/// # Safety
///
/// The elements `k` names must be readable.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn halves(x: *const f32, k: [__mmask16; 2]) -> [__m512; 2] {
    let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    // SAFETY: masked loads read what the caller vouches for.
    let (a, b) = unsafe {
        (
            _mm512_maskz_loadu_ps(k[0], x),
            _mm512_maskz_loadu_ps(k[1], x.wrapping_add(16)),
        )
    };
    [
        _mm512_permutex2var_ps(a, even, b),
        _mm512_permutex2var_ps(a, odd, b),
    ]
}

/// The largest of each square, 0 rather than −0; NaN where one is.
#[inline]
#[target_feature(enable = "avx512f")]
fn top(a: [__m512; 2], b: [__m512; 2]) -> __m512 {
    let m = _mm512_max_ps(_mm512_max_ps(a[0], a[1]), _mm512_max_ps(b[0], b[1]));
    let nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a[0], a[1])
        | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(b[0], b[1]);
    let m = _mm512_mask_blend_ps(nan, m, _mm512_set1_ps(f32::NAN));
    _mm512_add_ps(m, _mm512_setzero_ps())
}

/// # Safety
///
/// `x` must hold `2·h` lines of `w ≥ 2·ow` elements, `out` `h` of `ow`.
#[target_feature(enable = "avx512f")]
unsafe fn largest(x: *const f32, [h, w, ow]: [usize; 3], out: *mut f32) {
    for y in 0..h {
        for t in (0..ow).step_by(16) {
            let (k, wide) = masks(ow - t);
            let line = x.wrapping_add(2 * y * w + 2 * t);
            // SAFETY: the masks name squares below `ow` of line `y < h`,
            // whose elements lie in both lines of the pair.
            unsafe {
                let m = top(halves(line, wide), halves(line.wrapping_add(w), wide));
                _mm512_mask_storeu_ps(out.wrapping_add(y * ow + t), k, m);
            }
        }
    }
}

/// # Safety
///
/// As [`largest`], with `d` for its output and `out` as long as `x`.
#[target_feature(enable = "avx512f")]
unsafe fn give(x: *const f32, [h, w, ow]: [usize; 3], d: *const f32, out: *mut f32) {
    let low = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    let high = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    for y in 0..h {
        for t in (0..ow).step_by(16) {
            let (k, wide) = masks(ow - t);
            let at = 2 * y * w + 2 * t;
            // SAFETY: as in `largest`.
            let (a, b, d) = unsafe {
                (
                    halves(x.wrapping_add(at), wide),
                    halves(x.wrapping_add(at + w), wide),
                    _mm512_maskz_loadu_ps(k, d.wrapping_add(y * ow + t)),
                )
            };
            let d = _mm512_add_ps(d, _mm512_setzero_ps());
            let m = top(a, b);
            // Not less than the largest: that, or a NaN.
            let mut left: __mmask16 = !0;
            let mut o = [_mm512_setzero_ps(); 4];
            for (o, v) in o.iter_mut().zip([a[0], a[1], b[0], b[1]]) {
                let is = _mm512_mask_cmp_ps_mask::<_CMP_EQ_OQ>(left, v, m)
                    | _mm512_mask_cmp_ps_mask::<_CMP_UNORD_Q>(left, v, v);
                *o = _mm512_maskz_mov_ps(is, d);
                left &= !is;
            }
            for (i, o) in [[o[0], o[1]], [o[2], o[3]]].into_iter().enumerate() {
                let to = out.wrapping_add(at + i * w);
                let (l, u) = (
                    _mm512_permutex2var_ps(o[0], low, o[1]),
                    _mm512_permutex2var_ps(o[0], high, o[1]),
                );
                // SAFETY: as above.
                unsafe {
                    _mm512_mask_storeu_ps(to, wide[0], l);
                    _mm512_mask_storeu_ps(to.wrapping_add(16), wide[1], u);
                }
            }
        }
        if w > 2 * ow {
            for i in 0..2 {
                // SAFETY: the last element of a line of `out`.
                unsafe {
                    let rest = out.wrapping_add((2 * y + i) * w + 2 * ow);
                    std::slice::from_raw_parts_mut(rest, w - 2 * ow).fill(0.0);
                }
            }
        }
    }
}

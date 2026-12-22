//! The 16-bit float types: how their elements lie in the engine's 32-bit
//! buffers, and the conversions, which are mimir's bit for bit.
//!
//! Element `i` is the low half of word `i / 2` for an even `i` and the
//! high half for an odd one, so a buffer's bytes are those of a
//! little-endian array of 16-bit numbers.

use super::graph::DType;
use super::view::{Runs, View};

/// The 32-bit words that `n` elements take.
pub(super) fn words(t: DType, n: usize) -> usize {
    match t {
        DType::BF16 | DType::F16 => n.div_ceil(2),
        DType::Quant(q) => q.bytes(n).unwrap_or(0).div_ceil(4),
        _ => n,
    }
}

/// How the bits of a half type stand for floats.
pub(super) trait Half {
    /// The value of the element in the low 16 bits of `h`.
    fn wide(h: u32) -> f32;
    /// The element nearest to `x`, ties to even.
    fn near(x: f32) -> u32;
}

/// The top half of a 32-bit float: 8 bits of exponent, 7 of fraction.
pub(super) struct Brain;
/// IEEE 754 binary16: 5 bits of exponent, 10 of fraction.
pub(super) struct Ieee;

impl Half for Brain {
    #[inline(always)]
    fn wide(h: u32) -> f32 {
        f32::from_bits(h << 16)
    }

    #[inline(always)]
    fn near(x: f32) -> u32 {
        let b = x.to_bits();
        // One less than half of the dropped range rounds up only above the
        // middle; the lowest kept bit then breaks ties towards even.
        let r = b.wrapping_add(0x7FFF + (b >> 16 & 1)) >> 16;
        if x.is_nan() {
            b >> 16 | 0x40
        } else {
            r
        }
    }
}

impl Half for Ieee {
    #[inline(always)]
    fn wide(h: u32) -> f32 {
        let m = h & 0x7FFF;
        // The exponent's bias is off by 112; a product corrects it, and
        // normalizes the subnormal numbers.
        let v = (f32::from_bits(m << 13) * f32::from_bits((127 + 112) << 23)).to_bits();
        let v = if m >= 0x7C00 {
            0x7F80_0000 | m << 13
        } else {
            v
        };
        f32::from_bits((h & 0x8000) << 16 | v)
    }

    #[inline(always)]
    fn near(x: f32) -> u32 {
        let b = x.to_bits();
        let (sign, m) = (b >> 16 & 0x8000, b & 0x7FFF_FFFF);
        let r = m.wrapping_add(0xFFF + (m >> 13 & 1)) >> 13;
        let normal = r.wrapping_sub(112 << 10).min(0x7C00);
        // Adding ½ lets the sum round to a multiple of 2⁻²⁴, the unit of
        // the subnormal numbers.
        let small = (f32::from_bits(m) + 0.5)
            .to_bits()
            .wrapping_sub(0.5f32.to_bits());
        let v = if m < 113 << 23 { small } else { normal };
        let v = if m > 0x7F80_0000 {
            0x7E00 | m >> 13 & 0x1FF
        } else {
            v
        };
        sign | v
    }
}

/// Element `i` of packed halves.
#[inline(always)]
pub(super) fn at(d: &[f32], i: usize) -> u32 {
    d[i / 2].to_bits() >> (16 * (i & 1)) & 0xFFFF
}

/// [`super::eval::load`] from packed halves.
#[inline(always)]
pub(super) fn load<H: Half>(d: &[f32], v: &View, i: usize, dst: &mut [f32]) {
    let mut runs = Runs::new(v, i);
    let mut done = 0;
    while done < dst.len() {
        let (off, step, len) = runs.next(dst.len() - done);
        let out = &mut dst[done..done + len];
        match step {
            1 => unpack::<H>(d, off, out),
            0 => out.fill(H::wide(at(d, off))),
            _ => {
                let mut o = off;
                for v in out {
                    *v = H::wide(at(d, o));
                    o = o.wrapping_add_signed(step);
                }
            }
        }
        done += len;
    }
}

/// The elements of `d` from `off` on.
#[inline(always)]
pub(super) fn unpack<H: Half>(d: &[f32], off: usize, out: &mut [f32]) {
    let (mut off, mut out) = (off, out);
    if off & 1 == 1 {
        let Some((first, rest)) = out.split_first_mut() else {
            return;
        };
        *first = H::wide(at(d, off));
        (off, out) = (off + 1, rest);
    }
    let (pairs, rest) = out.as_chunks_mut::<2>();
    let d = &d[off / 2..];
    for (o, w) in pairs.iter_mut().zip(d) {
        let w = w.to_bits();
        *o = [H::wide(w & 0xFFFF), H::wide(w >> 16)];
    }
    if let ([o], Some(w)) = (rest, d.get(pairs.len())) {
        *o = H::wide(w.to_bits() & 0xFFFF);
    }
}

/// [`unpack`] with the vector units the CPU has.
pub(super) fn unpack_wide(brain: bool, d: &[f32], off: usize, out: &mut [f32]) {
    struct Unpack<'a>(bool, &'a [f32], usize, &'a mut [f32]);
    impl super::Job for Unpack<'_> {
        type Out = ();
        #[inline(always)]
        fn run(self) {
            if self.0 {
                unpack::<Brain>(self.1, self.2, self.3);
            } else {
                unpack::<Ieee>(self.1, self.2, self.3);
            }
        }
    }
    super::simd(Unpack(brain, d, off, out));
}

/// Copies `n` packed halves of `src` from `from` on over those of `out` from
/// `to` on. Both ranges must lie in their buffers.
pub(super) fn copy(out: &mut [f32], to: usize, src: &[f32], from: usize, n: usize) {
    if (to | from) & 1 == 0 {
        let w = n / 2;
        out[to / 2..to / 2 + w].copy_from_slice(&src[from / 2..from / 2 + w]);
        if n & 1 == 0 {
            return;
        }
        put(out, to + n - 1, at(src, from + n - 1));
        return;
    }
    for i in 0..n {
        put(out, to + i, at(src, from + i));
    }
}

/// Sets element `i` of packed halves.
#[inline(always)]
fn put(d: &mut [f32], i: usize, h: u32) {
    let s = 16 * (i & 1);
    let w = d[i / 2].to_bits() & !(0xFFFF << s) | h << s;
    d[i / 2] = f32::from_bits(w);
}

/// Writes the elements nearest to `x` from the first of `out` on.
#[inline(always)]
pub(super) fn pack<H: Half>(out: &mut [f32], x: &[f32]) {
    let (pairs, rest) = x.as_chunks::<2>();
    for (o, x) in out.iter_mut().zip(pairs) {
        *o = f32::from_bits(H::near(x[0]) | H::near(x[1]) << 16);
    }
    if let ([x], Some(o)) = (rest, out.get_mut(pairs.len())) {
        *o = f32::from_bits(H::near(*x));
    }
}

/// `x` rounded to the nearest element, as a 32-bit float.
#[inline(always)]
pub(super) fn round<H: Half>(x: f32) -> f32 {
    H::wide(H::near(x))
}

/// `x` as an `f32` rounded to odd: cut short, with the last bit set if
/// anything was cut. Rounding that to a type of at most 22 bits gives the
/// value nearest to `x`.
#[inline(always)]
#[allow(clippy::cast_possible_truncation)]
pub(super) fn odd(x: f64) -> f32 {
    let near = x as f32;
    let b = near.to_bits();
    // One toward zero if it was rounded away from it.
    let b = b - u32::from(f64::from(near).abs() > x.abs());
    f32::from_bits(b | u32::from(f64::from(near) != x && !x.is_nan()))
}

/// The nearest multiple of `2^(e - bits)` for `x` in `2^e..2^(e+1)`, ties
/// to even, where `e` is at least `low`, and at most `most`.
#[inline(always)]
fn tiny(x: f32, bits: i32, low: i32, most: f32) -> f32 {
    let e = ((x.to_bits() >> 23 & 0xFF).cast_signed() - 127).max(low);
    // Adding 1.5·2²³ units leaves a whole number of them.
    let unit = f32::from_bits(((e - bits + 127).max(1)).cast_unsigned() << 23);
    let big = 12_582_912.0 * unit;
    let r = (x.abs() + big) - big;
    let r = if r > most { most } else { r };
    r.copysign(x)
}

/// The nearest FP8 E4M3, which has no infinity.
#[inline(always)]
pub(super) fn e4m3(x: f32) -> f32 {
    let y = tiny(x.clamp(-512.0, 512.0), 3, -6, 448.0);
    if x.is_nan() {
        x
    } else {
        y
    }
}

/// The bits of an FP8 E4M3.
#[inline(always)]
pub(super) fn e4m3_bits(x: f32) -> u32 {
    let (sign, m) = (x.to_bits() >> 24 & 0x80, x.to_bits() & 0x7FFF_FFFF);
    let normal = (m >> 20).wrapping_sub(120 << 3);
    // A multiple of 2⁻⁹ in the lowest bits of the sum.
    let small = (f32::from_bits(m) + 16_384.0).to_bits() & 7;
    let v = if m < 121 << 23 { small } else { normal };
    sign | if x.is_nan() { 0x7F } else { v & 0x7F }
}

/// The FP8 E4M3 of the lowest 8 bits.
#[inline(always)]
pub(super) fn of_e4m3(b: u32) -> f32 {
    let m = b & 0x7F;
    // The product corrects the bias and normalizes subnormal numbers.
    let v = f32::from_bits(m << 20) * f32::from_bits((127 + 120) << 23);
    let v = if m == 0x7F { f32::NAN } else { v };
    f32::from_bits((b & 0x80) << 24 | v.to_bits())
}

/// The nearest FP8 E5M2.
#[inline(always)]
pub(super) fn e5m2(x: f32) -> f32 {
    let y = tiny(x.clamp(-65_536.0, 65_536.0), 2, -14, 57_344.0);
    if x.is_nan() || x.is_infinite() {
        x
    } else {
        y
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn bits_of_small_floats() {
        for b in 0..256u32 {
            let x = super::of_e4m3(b);
            let want = mim::f8_e4m3_to_f32(b as u8);
            assert_eq!(x.to_bits(), want.to_bits(), "{b}");
            assert_eq!(super::e4m3_bits(x), b);
        }
    }

    use super::*;

    /// mimir's `f16ToF32`.
    fn wide(h: u32) -> f32 {
        let (sign, exp, mant) = ((h & 0x8000) << 16, h >> 10 & 0x1F, h & 0x3FF);
        f32::from_bits(match (exp, mant) {
            (0, 0) => sign,
            (0, _) => {
                let shift = mant.leading_zeros() - 21;
                sign | (113 - shift) << 23 | (mant << shift & 0x3FF) << 13
            }
            (0x1F, _) => sign | 0x7F80_0000 | mant << 13,
            _ => sign | (exp + 112) << 23 | mant << 13,
        })
    }

    /// mimir's `f32ToF16`.
    fn near(f: f32) -> u32 {
        let half_even = |h: u32, m: u32, shift: u32| {
            let (rest, half) = (m & ((1 << shift) - 1), 1 << (shift - 1));
            h + u32::from(rest > half || rest == half && h & 1 == 1)
        };
        let b = f.to_bits();
        let (sign, b) = (b >> 16 & 0x8000, b & 0x7FFF_FFFF);
        if b > 0x7F80_0000 {
            return sign | 0x7E00 | b >> 13 & 0x1FF;
        }
        let (exp, mant) = ((b >> 23).cast_signed() - 127, b & 0x7F_FFFF);
        match exp {
            16.. => sign | 0x7C00,
            -14..=15 => sign | half_even((exp + 15).cast_unsigned() << 10 | mant >> 13, mant, 13),
            -25..=-15 => {
                let (m, shift) = (mant | 0x80_0000, (-exp - 1).cast_unsigned());
                sign | half_even(m >> shift, m, shift)
            }
            _ => sign,
        }
    }

    #[test]
    fn conversions_are_those_of_mimir() {
        for h in 0..=0xFFFF {
            assert_eq!(Ieee::wide(h).to_bits(), wide(h).to_bits(), "{h:x}");
            assert_eq!(Brain::wide(h).to_bits(), h << 16);
            if !Ieee::wide(h).is_nan() {
                assert_eq!(Ieee::near(Ieee::wide(h)), h);
                assert_eq!(Brain::near(Brain::wide(h)), h.min(0xFFFF), "{h:x}");
            }
        }
        // Every exponent, with fractions at, above and below the middles.
        for top in 0..=0xFFFFu32 {
            for low in [0, 1, 0xFFF, 0x1000, 0x1001, 0x7FFF, 0x8000, 0x8001, 0xFFFF] {
                let x = f32::from_bits(top << 16 | low);
                assert_eq!(Ieee::near(x), near(x), "{:x}", x.to_bits());
                let b = x.to_bits();
                let want = if x.is_nan() {
                    b >> 16 | 0x40
                } else {
                    (b + 0x7FFF + (b >> 16 & 1)) >> 16
                };
                assert_eq!(Brain::near(x), want);
            }
        }
    }
}

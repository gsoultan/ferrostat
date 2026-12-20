//! Half-precision storage types: [`Bf16`] and [`F16`].
//!
//! As in mimir, the half types are storage: values are widened to `f32`
//! exactly, computed in `f32`, and rounded back to the nearest half value,
//! ties to even. A NaN stays a NaN (quiet), and a value too large becomes
//! an infinity of its sign. The bulk conversions run in parallel and never
//! allocate.

use crate::error::{Result, StatError};
use crate::ml::par;

/// bfloat16: the top 16 bits of an IEEE 754 binary32 (8 exponent bits, 7
/// fraction bits). The `u16` holds the bit pattern.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Bf16(pub u16);

/// IEEE 754 binary16 (5 exponent bits, 10 fraction bits). The `u16` holds
/// the bit pattern.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct F16(pub u16);

impl Bf16 {
    /// `f`, rounded to the nearest bfloat16, ties to even.
    #[must_use]
    #[inline]
    pub fn from_f32(f: f32) -> Self {
        let b = f.to_bits();
        if b & 0x7fff_ffff > 0x7f80_0000 {
            // A NaN keeps its sign and top payload bits, made quiet.
            return Self((b >> 16) as u16 | 0x0040);
        }
        // Adding one less than half the dropped range rounds up only above
        // the midpoint; the lowest kept bit then breaks ties towards even.
        let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
        Self((r >> 16) as u16)
    }

    /// The value as an `f32` (exact).
    #[must_use]
    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }
}

impl F16 {
    /// `f`, rounded to the nearest binary16, ties to even. Values past the
    /// largest binary16 (65504) round to an infinity, values below half
    /// the smallest subnormal to a zero of `f`'s sign.
    #[must_use]
    #[inline]
    pub fn from_f32(f: f32) -> Self {
        let b = f.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let b = b & 0x7fff_ffff;
        if b > 0x7f80_0000 {
            return Self(sign | 0x7e00 | ((b >> 13) & 0x1ff) as u16);
        }
        let exp = (b >> 23).cast_signed() - 127;
        let mant = b & 0x7f_ffff;
        if exp > 15 {
            return Self(sign | 0x7c00);
        }
        if exp >= -14 {
            let h = (exp + 15).cast_unsigned() << 10 | mant >> 13;
            return Self(sign | round_half_even(h, mant, 13) as u16);
        }
        if exp >= -25 {
            // A subnormal, a multiple of 2^-24: f = m · 2^(exp-23).
            let m = mant | 0x80_0000;
            let shift = (-exp - 1).cast_unsigned();
            return Self(sign | round_half_even(m >> shift, m, shift) as u16);
        }
        Self(sign)
    }

    /// The value as an `f32` (exact).
    #[must_use]
    #[inline]
    pub fn to_f32(self) -> f32 {
        let h = u32::from(self.0);
        let sign = (h & 0x8000) << 16;
        let exp = (h >> 10) & 0x1f;
        let mant = h & 0x3ff;
        match exp {
            0 if mant == 0 => f32::from_bits(sign),
            0 => {
                // mant · 2^-24: move its leading bit to the hidden bit.
                let shift = mant.leading_zeros() - 21;
                let m = (mant << shift) & 0x3ff;
                f32::from_bits(sign | (113 - shift) << 23 | m << 13)
            }
            0x1f => f32::from_bits(sign | 0x7f80_0000 | mant << 13),
            _ => f32::from_bits(sign | (exp + 112) << 23 | mant << 13),
        }
    }
}

#[inline]
fn round_half_even(h: u32, m: u32, shift: u32) -> u32 {
    let rest = m & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    if rest > half || (rest == half && h & 1 == 1) {
        h + 1
    } else {
        h
    }
}

impl From<f32> for Bf16 {
    fn from(f: f32) -> Self {
        Self::from_f32(f)
    }
}

impl From<Bf16> for f32 {
    fn from(h: Bf16) -> Self {
        h.to_f32()
    }
}

impl From<f32> for F16 {
    fn from(f: f32) -> Self {
        Self::from_f32(f)
    }
}

impl From<F16> for f32 {
    fn from(h: F16) -> Self {
        h.to_f32()
    }
}

/// Values converted per parallel block, at least.
const GRAIN: usize = 1 << 14;

fn check(a: usize, b: usize) -> Result<()> {
    if a == b {
        Ok(())
    } else {
        Err(StatError::DimensionMismatch {
            expected: a,
            found: b,
        })
    }
}

fn map<A: Copy + Sync, B: Send>(src: &[A], dst: &mut [B], f: impl Fn(A) -> B + Sync) -> Result<()> {
    check(src.len(), dst.len())?;
    let width = GRAIN.min(dst.len().max(1));
    // Whole blocks of `width` go out in parallel; the tail runs here.
    let whole = dst.len() / width * width;
    let (head, tail) = dst.split_at_mut(whole);
    par::rows(head, width, width, |first, block| {
        let s = &src[first * width..first * width + block.len()];
        for (o, &v) in block.iter_mut().zip(s) {
            *o = f(v);
        }
    });
    for (o, &v) in tail.iter_mut().zip(&src[whole..]) {
        *o = f(v);
    }
    Ok(())
}

/// Rounds `src` to bfloat16 into `dst` (same length).
///
/// # Errors
///
/// [`StatError::DimensionMismatch`] if the lengths differ.
pub fn to_bf16(src: &[f32], dst: &mut [Bf16]) -> Result<()> {
    map(src, dst, Bf16::from_f32)
}

/// Widens bfloat16 `src` into `dst` (same length).
///
/// # Errors
///
/// [`StatError::DimensionMismatch`] if the lengths differ.
pub fn from_bf16(src: &[Bf16], dst: &mut [f32]) -> Result<()> {
    map(src, dst, Bf16::to_f32)
}

/// Rounds `src` to binary16 into `dst` (same length).
///
/// # Errors
///
/// [`StatError::DimensionMismatch`] if the lengths differ.
pub fn to_f16(src: &[f32], dst: &mut [F16]) -> Result<()> {
    map(src, dst, F16::from_f32)
}

/// Widens binary16 `src` into `dst` (same length).
///
/// # Errors
///
/// [`StatError::DimensionMismatch`] if the lengths differ.
pub fn from_f16(src: &[F16], dst: &mut [f32]) -> Result<()> {
    map(src, dst, F16::to_f32)
}

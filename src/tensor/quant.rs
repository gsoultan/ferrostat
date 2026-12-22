//! Block-quantized weights in ggml's layouts, as mimir stores and
//! multiplies them: [`QType::Q8_0`], [`QType::Q4K`] and [`QType::Q6K`].
//!
//! - [`quantize`] encodes `f32` values as ggml's reference quantizers do
//!   (`quantize_row_q8_0_ref`, `quantize_row_q4_K_ref`,
//!   `quantize_row_q6_K_ref`), bit for bit with mimir.
//! - [`dequantize`] decodes them as ggml's `dequantize_row_*` functions.
//! - [`qmatmul`] computes `x · Wᵀ` like llama.cpp and mimir: each row of
//!   `x` is rounded to int8 blocks, dot products of quants run in integer
//!   arithmetic, and the scales apply once per block in a fixed order, so
//!   results equal mimir's to the bit on every machine and thread count.
//!   It runs in parallel over rows of `W` and allocates nothing once its
//!   [`QScratch`] has grown.

#![allow(clippy::chunks_exact_to_as_chunks)]

use super::half::F16;
use super::qkernel::{self, q6, scale_min_k4};
use crate::error::{Result, StatError};
use crate::ml::par;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// A block-quantized element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QType {
    /// Blocks of 32: a binary16 scale `d`, then 32 int8 quants `q`; a value
    /// is `d·q` (34 bytes).
    Q8_0,
    /// Super-blocks of 256: binary16 `d` and `dmin`, twelve bytes of eight
    /// 6-bit scales and mins, 128 bytes of 4-bit quants; a value is
    /// `d·sc·q − dmin·m` (144 bytes).
    Q4K,
    /// Super-blocks of 256: 128 bytes of the low 4 bits of the quants, 64
    /// of the high 2 bits, sixteen int8 scales and a binary16 `d`; a value
    /// is `d·sc·(q − 32)` (210 bytes).
    Q6K,
}

impl QType {
    /// Values per block.
    #[must_use]
    pub const fn block_size(self) -> usize {
        match self {
            Self::Q8_0 => 32,
            Self::Q4K | Self::Q6K => 256,
        }
    }

    /// Bytes per block.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    /// The bytes holding `n` values, or `None` if `n` is not a whole number
    /// of blocks or the size overflows.
    #[must_use]
    pub const fn bytes(self, n: usize) -> Option<usize> {
        if !n.is_multiple_of(self.block_size()) {
            return None;
        }
        (n / self.block_size()).checked_mul(self.block_bytes())
    }

    /// The name ggml gives it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4K => "q4_K",
            Self::Q6K => "q6_K",
        }
    }

    /// Values and bytes per block of the int8 activations a product by
    /// this type quantizes `x` to.
    const fn act_block(self) -> (usize, usize) {
        match self {
            Self::Q8_0 => (32, 36),
            Self::Q4K | Self::Q6K => (256, 292),
        }
    }
}

fn size_of(qt: QType, n: usize, bytes: usize) -> Result<()> {
    match qt.bytes(n) {
        None => Err(StatError::InvalidParameter(
            "quantized length must be a whole number of blocks",
        )),
        Some(b) if b != bytes => Err(StatError::DimensionMismatch {
            expected: b,
            found: bytes,
        }),
        Some(_) => Ok(()),
    }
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
fn put_f16(b: &mut [u8], f: f32) {
    b[..2].copy_from_slice(&F16::from_f32(f).0.to_le_bytes());
}

#[inline]
fn half(f: f32) -> f32 {
    F16::from_f32(f).to_f32()
}

/// Rounds to the nearest integer, ties to even, as Go's `math.RoundToEven`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn nearest(x: f32) -> i32 {
    f64::from(x).round_ties_even() as i32
}

/// Blocks per parallel task, at least.
const BLOCK_GRAIN: usize = 64;

/// Encodes `src` as `qt` into `dst`, which must hold exactly
/// [`QType::bytes`]`(src.len())` bytes. Runs in parallel over blocks.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if `src.len()` is not a whole number of
/// blocks; [`StatError::DimensionMismatch`] if `dst` has the wrong size.
pub fn quantize(qt: QType, src: &[f32], dst: &mut [u8]) -> Result<()> {
    size_of(qt, src.len(), dst.len())?;
    let (bs, bb) = (qt.block_size(), qt.block_bytes());
    par::rows(dst, bb, bs * 40, |first, out| {
        for (i, blk) in out.chunks_exact_mut(bb).enumerate() {
            let x = &src[(first + i) * bs..(first + i + 1) * bs];
            match qt {
                QType::Q8_0 => q8_0(x, blk),
                QType::Q4K => q4k(x, blk),
                QType::Q6K => q6k(x, blk),
            }
        }
    });
    Ok(())
}

/// Decodes `src`, blocks of `qt`, into `dst`.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if `dst.len()` is not a whole number of
/// blocks; [`StatError::DimensionMismatch`] if `src` has the wrong size.
pub fn dequantize(qt: QType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    size_of(qt, dst.len(), src.len())?;
    let (bs, bb) = (qt.block_size(), qt.block_bytes());
    let width = bs * BLOCK_GRAIN.min((dst.len() / bs).max(1));
    let whole = dst.len() / width * width;
    let (head, tail) = dst.split_at_mut(whole);
    let one = |out: &mut [f32], from: usize| {
        dequant_row(qt, out, &src[from * bb..]);
    };
    par::rows(head, width, width, |first, out| {
        one(out, first * width / bs)
    });
    one(tail, whole / bs);
    Ok(())
}

/// Element `i` of the values `src` holds as `qt`, or `None` past the end.
#[must_use]
pub fn dequantize_at(qt: QType, src: &[u8], i: usize) -> Option<f32> {
    let (bs, bb) = (qt.block_size(), qt.block_bytes());
    let b = src.get(i / bs * bb..(i / bs + 1) * bb)?;
    let j = i % bs;
    Some(match qt {
        #[allow(clippy::cast_possible_wrap)]
        QType::Q8_0 => f32::from(b[2 + j] as i8) * f16(b),
        QType::Q4K => {
            let (d, dmin) = (f16(b), f16(&b[2..]));
            let (sub, l) = (j / 32, j % 32);
            let (sc, m) = scale_min_k4(sub, &b[4..16]);
            let mut v = b[16 + 32 * (sub / 2) + l];
            if sub % 2 == 1 {
                v >>= 4;
            }
            d * f32::from(sc) * f32::from(v & 0xf) - dmin * f32::from(m)
        }
        QType::Q6K => {
            let (n, k, l) = (j / 128, j % 128 / 32, j % 32);
            #[allow(clippy::cast_possible_wrap)]
            let s = f16(&b[208..]) * f32::from(b[192 + 8 * n + l / 16 + 2 * k] as i8);
            s * (q6(&b[64 * n..], &b[128 + 32 * n..], k, l) - 32) as f32
        }
    })
}

/// Decodes the whole blocks `b` of a row.
fn dequant_row(qt: QType, y: &mut [f32], b: &[u8]) {
    let blocks = y.chunks_exact_mut(qt.block_size());
    for (y, b) in blocks.zip(b.chunks_exact(qt.block_bytes())) {
        crate::engine::wide(
            #[inline(always)]
            || dequant_block(qt, y, b),
        );
    }
}

#[inline(always)]
fn dequant_block(qt: QType, y: &mut [f32], b: &[u8]) {
    match qt {
        QType::Q8_0 => {
            let d = f16(b);
            for (o, &q) in y.iter_mut().zip(&b[2..34]) {
                *o = f32::from(q.cast_signed()) * d;
            }
        }
        QType::Q4K => {
            let (d, dmin) = (f16(b), f16(&b[2..]));
            let (scales, qs) = (&b[4..16], &b[16..144]);
            let part = |j: usize| {
                let (sc, m) = scale_min_k4(j, scales);
                (d * f32::from(sc), dmin * f32::from(m))
            };
            let (y, _) = y.as_chunks_mut::<32>();
            let (y, _) = y.as_chunks_mut::<2>();
            for (j, ([lo, hi], q)) in y.iter_mut().zip(qs.as_chunks::<32>().0).enumerate() {
                let ((d1, m1), (d2, m2)) = (part(2 * j), part(2 * j + 1));
                for (a, &v) in lo.iter_mut().zip(q) {
                    *a = d1 * f32::from(v & 0xf) - m1;
                }
                for (c, &v) in hi.iter_mut().zip(q) {
                    *c = d2 * f32::from(v >> 4) - m2;
                }
            }
        }
        QType::Q6K => {
            let d = f16(&b[208..]);
            for (j, y) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                // Four runs of 32 share the high bits of 32 bytes.
                let (n, k) = (j / 4, j % 4);
                let lo = &b[64 * n + 32 * (k % 2)..][..32];
                let hi = &b[128 + 32 * n..][..32];
                let (down, up) = (4 * (k / 2), 2 * k);
                for h in 0..2 {
                    let s = d * f32::from(b[192 + 8 * n + 2 * k + h].cast_signed());
                    let r = 16 * h..16 * h + 16;
                    for ((o, &l), &u) in y[r.clone()].iter_mut().zip(&lo[r.clone()]).zip(&hi[r]) {
                        let q = (l >> down & 0xf) | (u >> up & 3) << 4;
                        *o = s * f32::from(q.wrapping_sub(32).cast_signed());
                    }
                }
            }
        }
    }
}

/// ggml's `quantize_row_q8_0_ref` for one block (C `roundf`, half away
/// from zero).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn q8_0(x: &[f32], dst: &mut [u8]) {
    let amax = x
        .iter()
        .fold(0.0f32, |a, &v| if v.abs() > a { v.abs() } else { a });
    let d = amax / 127.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    put_f16(dst, d);
    for (o, &v) in dst[2..34].iter_mut().zip(x) {
        *o = ((v * id).round() as i32) as i8 as u8;
    }
}

/// ggml's `quantize_row_q4_K_ref` for one super-block.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn q4k(x: &[f32], dst: &mut [u8]) {
    let mut l = [0u8; 32];
    let mut aux = [0u8; 32];
    let mut ls = [0u8; 256];
    let mut w = [0f32; 32];
    let mut scales = [0f32; 8];
    let mut mins = [0f32; 8];
    let (mut max_scale, mut max_min) = (0f32, 0f32);
    for j in 0..8 {
        let sub = &x[32 * j..32 * j + 32];
        let sum2: f32 = sub.iter().fold(0.0, |s, &v| s + v * v);
        let av = (sum2 / 32.0).sqrt();
        for (wi, &v) in w.iter_mut().zip(sub) {
            *wi = av + v.abs();
        }
        let (s, m) = qkx2(sub, &w, &mut l, &mut aux);
        scales[j] = s;
        mins[j] = m;
        ls[32 * j..32 * j + 32].copy_from_slice(&l);
        max_scale = go_max(max_scale, s);
        max_min = go_max(max_min, m);
    }
    let inv_scale = if max_scale > 0.0 {
        63.0 / max_scale
    } else {
        0.0
    };
    let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    {
        let sc = &mut dst[4..16];
        sc.fill(0);
        for j in 0..8 {
            let s = nearest(inv_scale * scales[j]).min(63) as u8;
            let m = nearest(inv_min * mins[j]).min(63) as u8;
            if j < 4 {
                sc[j] = s;
                sc[j + 4] = m;
            } else {
                sc[j + 4] = (s & 0xf) | ((m & 0xf) << 4);
                sc[j - 4] |= (s >> 4) << 6;
                sc[j] |= (m >> 4) << 6;
            }
        }
    }
    put_f16(&mut dst[0..], max_scale / 63.0);
    put_f16(&mut dst[2..], max_min / 63.0);
    let (d, dmin) = (half(max_scale / 63.0), half(max_min / 63.0));
    for j in 0..8 {
        let (s, m) = scale_min_k4(j, &dst[4..16]);
        let dj = d * f32::from(s);
        if dj == 0.0 {
            continue;
        }
        let dm = dmin * f32::from(m);
        for i in 0..32 {
            ls[32 * j + i] = nearest((x[32 * j + i] + dm) / dj).clamp(0, 15) as u8;
        }
    }
    let qs = &mut dst[16..144];
    for j in (0..256).step_by(64) {
        for i in 0..32 {
            qs[j / 2 + i] = ls[j + i] | (ls[j + i + 32] << 4);
        }
    }
}

/// Go's `max` for floats: NaN if either is NaN, and +0 above −0.
#[inline]
fn go_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b || (a == b && a.is_sign_positive()) {
        a
    } else {
        b
    }
}

/// Go's `min` for floats: NaN if either is NaN, and −0 below +0.
#[inline]
fn go_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a < b || (a == b && a.is_sign_negative()) {
        a
    } else {
        b
    }
}

/// ggml's `make_qkx2_quants` with nmax 15, rmin −1, rdelta 0.1 and 20
/// steps: fits `x ≈ scale·l + min`, `min ≤ 0`. Returns the scale and
/// `−min`, the quants in `l`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn qkx2(x: &[f32], w: &[f32], l: &mut [u8; 32], aux: &mut [u8; 32]) -> (f32, f32) {
    const NMAX: f32 = 15.0;
    let (mut lo, mut hi) = (x[0], x[0]);
    let (mut sum_w, mut sum_x) = (0f32, 0f32);
    for (&v, &wi) in x.iter().zip(w) {
        lo = go_min(lo, v);
        hi = go_max(hi, v);
        sum_w += wi;
        sum_x += wi * v;
    }
    lo = go_min(lo, 0.0);
    if hi == lo {
        l.fill(0);
        return (0.0, -lo);
    }
    let quant = |iscale: f32, lo: f32, l: &mut [u8; 32]| {
        for (q, &v) in l.iter_mut().zip(x) {
            *q = nearest(iscale * (v - lo)).clamp(0, 15) as u8;
        }
    };
    let err_of = |scale: f32, lo: f32, l: &[u8; 32]| {
        let mut e = 0f32;
        for i in 0..32 {
            let d = scale * f32::from(l[i]) + lo - x[i];
            e += w[i] * d * d;
        }
        e
    };
    let iscale = NMAX / (hi - lo);
    let mut scale = 1.0 / iscale;
    quant(iscale, lo, l);
    let mut best = err_of(scale, lo, l);
    for is in 0..=20u8 {
        let iscale = (-1.0 + 0.1 * f32::from(is) + NMAX) / (hi - lo);
        quant(iscale, lo, aux);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0f32, 0f32, 0f32);
        for i in 0..32 {
            let q = f32::from(aux[i]);
            sum_l += w[i] * q;
            sum_l2 += w[i] * q * q;
            sum_xl += w[i] * q * x[i];
        }
        let det = sum_w * sum_l2 - sum_l * sum_l;
        if det <= 0.0 {
            continue;
        }
        let mut s = (sum_w * sum_xl - sum_x * sum_l) / det;
        let mut m = (sum_l2 * sum_x - sum_l * sum_xl) / det;
        if m > 0.0 {
            m = 0.0;
            s = sum_xl / sum_l2;
        }
        let e = err_of(s, m, aux);
        if e < best {
            l.copy_from_slice(aux);
            best = e;
            scale = s;
            lo = m;
        }
    }
    (scale, -lo)
}

/// ggml's `quantize_row_q6_K_ref` for one super-block.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn q6k(x: &[f32], dst: &mut [u8]) {
    let mut l = [0i32; 256];
    let mut scales = [0f32; 16];
    let (mut max_scale, mut max_abs) = (0f32, 0f32);
    for ib in 0..16 {
        let s = qx(&x[16 * ib..16 * ib + 16], &mut l[16 * ib..16 * ib + 16]);
        scales[ib] = s;
        if s.abs() > max_abs {
            max_abs = s.abs();
            max_scale = s;
        }
    }
    dst.fill(0);
    if max_abs < 1e-15 {
        return;
    }
    let iscale = -128.0 / max_scale;
    put_f16(&mut dst[208..], 1.0 / iscale);
    let d = half(1.0 / iscale);
    for ib in 0..16 {
        dst[192 + ib] = nearest(iscale * scales[ib]).min(127) as i8 as u8;
    }
    for j in 0..16 {
        #[allow(clippy::cast_possible_wrap)]
        let dj = d * f32::from(dst[192 + j] as i8);
        if dj == 0.0 {
            continue;
        }
        for i in 0..16 {
            l[16 * j + i] = nearest(x[16 * j + i] / dj).clamp(-32, 31) + 32;
        }
    }
    let (ql, rest) = dst.split_at_mut(128);
    let qh = &mut rest[..64];
    for (h, j) in [0usize, 128].into_iter().enumerate() {
        let (ql, qh) = (&mut ql[64 * h..], &mut qh[32 * h..]);
        for i in 0..32 {
            let (q1, q2, q3, q4) = (l[j + i], l[j + i + 32], l[j + i + 64], l[j + i + 96]);
            ql[i] = ((q1 & 0xf) | ((q3 & 0xf) << 4)) as u8;
            ql[i + 32] = ((q2 & 0xf) | ((q4 & 0xf) << 4)) as u8;
            qh[i] = ((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6)) as u8;
        }
    }
}

/// ggml's `make_qx_quants` with nmax 32 and rmse_type 1: fits `x ≈
/// scale·l`, `l` in [−32, 31], weighting each value by its square.
/// Returns the scale, `l + 32` in `l`.
fn qx(x: &[f32], l: &mut [i32]) -> f32 {
    const NMAX: i32 = 32;
    let (mut hi, mut amax) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            hi = v;
        }
    }
    if amax < 1e-15 {
        l.fill(0);
        return 0.0;
    }
    let sums = |iscale: f32| {
        let (mut slx, mut sl2) = (0f32, 0f32);
        for &v in x {
            #[allow(clippy::cast_precision_loss)]
            let q = nearest(iscale * v).clamp(-NMAX, NMAX - 1) as f32;
            let w = v * v;
            slx += w * v * q;
            sl2 += w * q * q;
        }
        (slx, sl2)
    };
    let set = |iscale: f32, l: &mut [i32]| {
        for (o, &v) in l.iter_mut().zip(x) {
            *o = NMAX + nearest(iscale * v).clamp(-NMAX, NMAX - 1);
        }
    };
    #[allow(clippy::cast_precision_loss)]
    let iscale = -(NMAX as f32) / hi;
    set(iscale, l);
    let (slx, sl2) = sums(iscale);
    let mut scale = if sl2 == 0.0 { 0.0 } else { slx / sl2 };
    let mut best = scale * slx;
    for is in -9i8..=9 {
        if is == 0 {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let iscale = -(NMAX as f32 + 0.1 * f32::from(is)) / hi;
        let (slx, sl2) = sums(iscale);
        if sl2 > 0.0 && slx * slx > best * sl2 {
            set(iscale, l);
            scale = slx / sl2;
            best = scale * slx;
        }
    }
    scale
}

/// A matrix of `rows × cols` block-quantized weights, row-major, each row
/// a whole number of blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct QMatrix {
    qt: QType,
    rows: usize,
    cols: usize,
    data: Vec<u8>,
}

impl QMatrix {
    /// Quantizes the row-major `rows × cols` matrix `w`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if `w.len() != rows·cols`;
    /// [`StatError::InvalidParameter`] if `cols` is not a whole number of
    /// blocks.
    pub fn quantize(qt: QType, w: &[f32], rows: usize, cols: usize) -> Result<Self> {
        let n = rows
            .checked_mul(cols)
            .ok_or(StatError::InvalidParameter("matrix size overflows"))?;
        if w.len() != n {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: w.len(),
            });
        }
        if !cols.is_multiple_of(qt.block_size()) {
            return Err(StatError::InvalidParameter(
                "quantized rows must be a whole number of blocks",
            ));
        }
        let bytes = qt
            .bytes(n)
            .ok_or(StatError::InvalidParameter("matrix size overflows"))?;
        let mut data = vec![0u8; bytes];
        quantize(qt, w, &mut data)?;
        Ok(Self {
            qt,
            rows,
            cols,
            data,
        })
    }

    /// Wraps already-quantized bytes, such as a tensor read from a model
    /// file.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `cols` is not a whole number of
    /// blocks; [`StatError::DimensionMismatch`] if `data` has the wrong
    /// size.
    pub fn from_bytes(qt: QType, rows: usize, cols: usize, data: Vec<u8>) -> Result<Self> {
        if !cols.is_multiple_of(qt.block_size()) {
            return Err(StatError::InvalidParameter(
                "quantized rows must be a whole number of blocks",
            ));
        }
        let n = rows
            .checked_mul(cols)
            .ok_or(StatError::InvalidParameter("matrix size overflows"))?;
        size_of(qt, n, data.len())?;
        Ok(Self {
            qt,
            rows,
            cols,
            data,
        })
    }

    /// The element type.
    #[must_use]
    pub const fn qtype(&self) -> QType {
        self.qt
    }

    /// Rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// The quantized bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    fn row_bytes(&self) -> usize {
        self.cols / self.qt.block_size() * self.qt.block_bytes()
    }

    /// Decodes row `r` into `dst` (length `cols`), as an embedding lookup
    /// from quantized weights does.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `r` is out of range;
    /// [`StatError::DimensionMismatch`] if `dst.len() != cols`.
    pub fn row_into(&self, r: usize, dst: &mut [f32]) -> Result<()> {
        if r >= self.rows {
            return Err(StatError::InvalidParameter("row index out of range"));
        }
        let rb = self.row_bytes();
        dequantize(self.qt, &self.data[r * rb..(r + 1) * rb], dst)
    }

    /// Decodes the whole matrix into `dst` (length `rows·cols`).
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if `dst` has the wrong length.
    pub fn dequantize_into(&self, dst: &mut [f32]) -> Result<()> {
        dequantize(self.qt, &self.data, dst)
    }
}

/// A [`QMatrix`] whose bytes lie elsewhere.
#[derive(Clone, Copy)]
pub(crate) struct QRef<'a> {
    pub(crate) qt: QType,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: &'a [u8],
}

impl QRef<'_> {
    fn row_bytes(&self) -> usize {
        self.cols / self.qt.block_size() * self.qt.block_bytes()
    }
}

/// Scratch for [`qmatmul`]: the quantized rows of `x` and the partial sums
/// of every product. Reuse one across calls so that
/// they allocate nothing.
#[derive(Clone, Debug, Default)]
pub struct QScratch {
    act: Vec<u8>,
    sums: Vec<f32>,
    tiles: Vec<u8>,
}

impl QScratch {
    /// Empty scratch; it grows on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Rounds the values of `x` to int8 blocks of `bs` at `dst` as mimir's
/// `quantizeRow`: scale `amax/127`, quants rounded ties to even; K-quant
/// blocks also store the sum of each 16 quants. A block with a NaN or an
/// infinity gets the scale NaN.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quantize_row(dst: &mut [u8], x: &[f32], bs: usize, sums: bool) {
    let stride = 4 + bs + if sums { 32 } else { 0 };
    for (v, out) in x.chunks_exact(bs).zip(dst.chunks_exact_mut(stride)) {
        // Every length is a multiple of 16: lanes that vectors hold.
        let (mut most, mut big) = ([0f32; 16], [0u32; 16]);
        for v in v.as_chunks::<16>().0 {
            for ((m, b), &f) in most.iter_mut().zip(&mut big).zip(v) {
                let a = f.abs();
                *b |= u32::from(a.to_bits() >= 0x7f80_0000);
                *m = if a > *m { a } else { *m };
            }
        }
        let finite = big.iter().all(|&b| b == 0);
        let amax = most.iter().fold(0f32, |m, &a| if a > m { a } else { m });
        let (head, rest) = out.split_at_mut(4);
        let (q, s) = rest.split_at_mut(bs);
        let d = if !finite {
            q.fill(0);
            f32::NAN
        } else if amax == 0.0 {
            q.fill(0);
            0.0
        } else {
            let id = 127.0 / amax;
            for (q, v) in q
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(v.as_chunks::<16>().0)
            {
                let mut r = [0i32; 16];
                for (r, &f) in r.iter_mut().zip(v) {
                    // `id` is infinite for the smallest of scales.
                    let i = round_even(f * id).clamp(-127, 127);
                    *r = if f == 0.0 { 0 } else { i };
                }
                for (q, r) in q.iter_mut().zip(r) {
                    *q = r as u8;
                }
            }
            amax / 127.0
        };
        head.copy_from_slice(&d.to_le_bytes());
        if sums {
            for (g, pair) in s.chunks_exact_mut(2).enumerate() {
                #[allow(clippy::cast_possible_wrap)]
                let t: i32 = q[16 * g..16 * g + 16]
                    .iter()
                    .map(|&c| i32::from(c as i8))
                    .sum();
                pair[0] = t as u8;
                pair[1] = (t >> 8) as u8;
            }
        }
    }
}

/// `f` rounded to the nearest integer, ties to even, as mimir's
/// `roundEven`, for |f| ≤ 2²²: the sum's low bits are the integer.
#[inline]
const fn round_even(f: f32) -> i32 {
    const MAGIC: f32 = 12_582_912.0; // 1.5·2²³
    (f + MAGIC)
        .to_bits()
        .wrapping_sub(MAGIC.to_bits())
        .cast_signed()
}

/// `out = x · Wᵀ`: `x` is `m × w.cols()` row-major, `out` is
/// `m × w.rows()`. Matches mimir's `QMatMul` bit for bit.
///
/// # Errors
///
/// [`StatError::DimensionMismatch`] if the lengths do not fit.
pub fn qmatmul(
    x: &[f32],
    m: usize,
    w: &QMatrix,
    out: &mut [f32],
    scratch: &mut QScratch,
) -> Result<()> {
    let w = QRef {
        qt: w.qt,
        rows: w.rows,
        cols: w.cols,
        data: &w.data,
    };
    multiply(x, m, &w, out, scratch)
}

/// `v` with at least `n` elements.
pub(super) fn grown<T: Copy + Default>(v: &mut Vec<T>, n: usize) -> Result<()> {
    if v.len() < n {
        v.try_reserve_exact(n - v.len())
            .map_err(|_| StatError::InvalidParameter("out of memory"))?;
        v.resize(n, T::default());
    }
    Ok(())
}

/// Checks the sizes of a product, and returns whether there is anything to
/// compute.
fn fits(x: &[f32], m: usize, w: &QRef<'_>, out: &mut [f32]) -> Result<bool> {
    if !w.cols.is_multiple_of(w.qt.block_size()) {
        return Err(StatError::InvalidParameter(
            "quantized rows must be a whole number of blocks",
        ));
    }
    if w.rows.checked_mul(w.row_bytes()) != Some(w.data.len()) {
        return Err(StatError::InvalidParameter("matrix size overflows"));
    }
    let (n, k) = (w.rows, w.cols);
    let xn = m
        .checked_mul(k)
        .ok_or(StatError::InvalidParameter("matrix size overflows"))?;
    if x.len() != xn {
        return Err(StatError::DimensionMismatch {
            expected: xn,
            found: x.len(),
        });
    }
    let on = m
        .checked_mul(n)
        .ok_or(StatError::InvalidParameter("matrix size overflows"))?;
    if out.len() != on {
        return Err(StatError::DimensionMismatch {
            expected: on,
            found: out.len(),
        });
    }
    if k == 0 {
        out.fill(0.0);
    }
    Ok(on > 0 && k > 0)
}

/// The rows of weights that are decoded at a time.
const DECODED: usize = 4;

thread_local! {
    static ROWS: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

/// `out = x · Wᵀ` with the exact values that `w` stands for. They are
/// decoded a few rows at a time, which then lie in the cache.
pub(crate) fn exact(
    x: &[f32],
    m: usize,
    w: &QRef<'_>,
    out: &mut [f32],
    scratch: &mut QScratch,
) -> Result<()> {
    if !fits(x, m, w, out)? {
        return Ok(());
    }
    let (n, k, stride) = (w.rows, w.cols, w.row_bytes());
    if m > 1 {
        grown(&mut scratch.sums, n * m)?;
    }
    let failed = AtomicBool::new(false);
    let run = |first: usize, block: &mut [f32]| {
        let mut v = ROWS.with(Cell::take);
        if grown(&mut v, DECODED * k).is_err() {
            failed.store(true, Ordering::Relaxed);
            return;
        }
        for (t, sums) in block.chunks_mut(DECODED * m).enumerate() {
            let at = first + t * DECODED;
            let rows = sums.len() / m;
            let v = &mut v[..DECODED * k];
            for (y, b) in v
                .chunks_exact_mut(k)
                .zip(w.data[at * stride..].chunks_exact(stride))
            {
                dequant_row(w.qt, y, b);
            }
            let row = |i: usize| &v[i.min(rows - 1) * k..][..k];
            let y = [row(0), row(1), row(2), row(3)];
            for (i, x) in x.chunks_exact(k).enumerate() {
                for (r, d) in super::gemm::dots(x, y).into_iter().take(rows).enumerate() {
                    sums[r * m + i] = d;
                }
            }
        }
        ROWS.with(|c| c.set(v));
    };
    let work = (m + 2) * k * DECODED;
    let quads = |to: &mut [f32]| {
        par::rows(to, DECODED * m, work, |first, block| {
            run(first * DECODED, block)
        });
    };
    if m == 1 {
        quads(out);
    } else {
        let sums = &mut scratch.sums[..n * m];
        quads(sums);
        let sums = &scratch.sums[..n * m];
        par::rows(out, n, n, |first, block| {
            for (t, row) in block.chunks_exact_mut(n).enumerate() {
                for (o, s) in row.iter_mut().zip(sums.chunks_exact(m)) {
                    *o = s[first + t];
                }
            }
        });
    }
    if failed.into_inner() {
        return Err(StatError::InvalidParameter("out of memory"));
    }
    Ok(())
}

/// [`qmatmul`] by borrowed weights.
pub(crate) fn multiply(
    x: &[f32],
    m: usize,
    w: &QRef<'_>,
    out: &mut [f32],
    scratch: &mut QScratch,
) -> Result<()> {
    if !fits(x, m, w, out)? {
        return Ok(());
    }
    let (n, k) = (w.rows, w.cols);
    let qt = w.qt;
    let (abs, abb) = qt.act_block();
    let xstride = k / abs * abb;
    let QScratch {
        act,
        sums: scratch_sums,
        tiles: scratch_tiles,
    } = scratch;
    grown(act, m * xstride)?;
    let act = &mut act[..m * xstride];
    par::rows(act, xstride, k * 2, |first, rows| {
        for (i, dst) in rows.chunks_exact_mut(xstride).enumerate() {
            let r = first + i;
            quantize_row(dst, &x[r * k..(r + 1) * k], abs, abs == 256);
        }
    });
    let act = &act[..m * xstride];
    let wstride = w.row_bytes();
    let wide = qkernel::has_tiles();
    if m >= TILE_MIN_ROWS && wide {
        return tiled(w, act, m, xstride, out, scratch_tiles, scratch_sums);
    }
    let simd = qkernel::has_simd();
    let lanes = qkernel::lanes(qt);
    // Rows of W go to workers. Each multiplies its rows by every row of x,
    // in tiles of x that stay in cache, into `lanes` sums per product.
    let tile = ((256 << 10) / xstride).max(4);
    let width = m * lanes;
    grown(scratch_sums, n * width)?;
    let sums = &mut scratch_sums[..n * width];
    par::rows(sums, width, m * k / 8, |first, block| {
        block.fill(0.0);
        let mut first = first;
        if wide {
            // Four rows of W at a time.
            let mut quads = block.chunks_exact_mut(4 * width);
            for acc in &mut quads {
                let wr = &w.data[first * wstride..(first + 4) * wstride];
                qkernel::quad_rows(qt, wr, wstride, act, xstride, acc);
                first += 4;
            }
        }
        let done = if wide {
            block.len() / (4 * width) * 4
        } else {
            0
        };
        for (t, acc) in block[done * width..].chunks_exact_mut(width).enumerate() {
            let j = first + t;
            let wr = &w.data[j * wstride..(j + 1) * wstride];
            for (a, x) in acc.chunks_mut(tile * lanes).zip(act.chunks(tile * xstride)) {
                qkernel::row(qt, simd, wr, x, xstride, a);
            }
        }
    });
    let sums = &scratch_sums[..n * width];
    par::rows(out, n, n, |first, block| {
        for (t, row) in block.chunks_exact_mut(n).enumerate() {
            let i = first + t;
            for (j, o) in row.iter_mut().enumerate() {
                let at = (j * m + i) * lanes;
                *o = qkernel::combine(qt, &sums[at..at + lanes]);
            }
        }
    });
    Ok(())
}

/// The fewest rows of `x` a product runs in tiles of sixteen for, where
/// the CPU has the kernels: below it, repacking costs more than it saves.
const TILE_MIN_ROWS: usize = 8;

/// `x · Wᵀ` in tiles of sixteen rows of activations and
/// four of weights; the same sums as the row kernels, bit for bit.
fn tiled(
    w: &QRef<'_>,
    act: &[u8],
    m: usize,
    xstride: usize,
    out: &mut [f32],
    tiles: &mut Vec<u8>,
    sums: &mut Vec<f32>,
) -> Result<()> {
    let (qt, n) = (w.qt, w.rows);
    let nb = w.cols / qt.block_size();
    let wstride = w.row_bytes();
    let tile_bytes = nb * qkernel::tile_block_bytes(qt);
    let nt = m.div_ceil(qkernel::TILE);
    // The kernels read the tiles 64 bytes at a time: start them on a
    // cache line so that no load straddles two.
    grown(tiles, nt * tile_bytes + 64)?;
    let skew = (64 - tiles.as_ptr() as usize % 64) % 64;
    let tiles = &mut tiles[skew..skew + nt * tile_bytes];
    par::rows(tiles, tile_bytes, tile_bytes, |first, block| {
        for (t, dst) in block.chunks_exact_mut(tile_bytes).enumerate() {
            let from = (first + t) * qkernel::TILE * xstride;
            qkernel::repack(qt, &act[from..], xstride, nb, dst);
        }
    });
    let tiles = &tiles[..];
    grown(sums, n * m)?;
    let sums = &mut sums[..n * m];
    #[cfg(target_arch = "x86_64")]
    qkernel::wide::product(qt, w.data, [wstride, nb], tiles, m, sums)?;
    let _ = (wstride, &tiles);
    let sums = &sums[..];
    // Rows of the output that share the sums' cache lines together.
    let work = qkernel::TILE * n;
    par::rows(out, work, work, |first, block| {
        for (t, rows) in block.chunks_mut(work).enumerate() {
            let i0 = (first + t) * qkernel::TILE;
            for (j, s) in sums.chunks_exact(m).enumerate() {
                for (row, s) in rows.chunks_exact_mut(n).zip(&s[i0..]) {
                    row[j] = *s;
                }
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::cast_precision_loss)]
    use super::*;

    fn values(seed: u32, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / 16_777_216.0 * 4.0 - 2.0
            })
            .collect()
    }

    /// Every kernel (portable, AVX2 rows, AVX-512 tiles) gives the same
    /// bits, for row counts on both sides of every tile boundary.
    #[test]
    fn kernels_agree_bit_for_bit() {
        let (n, k) = (19, 768);
        for qt in [QType::Q8_0, QType::Q4K, QType::Q6K] {
            let q = QMatrix::quantize(qt, &values(3, n * k), n, k).unwrap();
            let (abs, abb) = qt.act_block();
            let xstride = k / abs * abb;
            let lanes = qkernel::lanes(qt);
            let mut scratch = QScratch::new();
            for m in [1usize, 2, 7, 8, 15, 16, 17, 33, 70] {
                let x = values(5 + m as u32, m * k);
                let mut out = vec![0.0f32; m * n];
                qmatmul(&x, m, &q, &mut out, &mut scratch).unwrap();
                let mut act = vec![0u8; m * xstride];
                for (dst, row) in act.chunks_exact_mut(xstride).zip(x.chunks_exact(k)) {
                    quantize_row(dst, row, abs, abs == 256);
                }
                for simd in [false, qkernel::has_simd()] {
                    for j in 0..n {
                        let mut acc = vec![0.0f32; m * lanes];
                        let wr = &q.data[j * q.row_bytes()..(j + 1) * q.row_bytes()];
                        qkernel::row(qt, simd, wr, &act, xstride, &mut acc);
                        for i in 0..m {
                            let want = qkernel::combine(qt, &acc[i * lanes..(i + 1) * lanes]);
                            assert_eq!(
                                out[i * n + j].to_bits(),
                                want.to_bits(),
                                "{qt:?} m {m} simd {simd} ({i}, {j})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tiny_activations_round_to_the_nearest() {
        let mut x = [0.0f32; 32];
        (x[3], x[4], x[5]) = (1e-40, -1e-40, -0.0);
        let mut b = [1u8; 36];
        quantize_row(&mut b, &x, 32, false);
        assert_eq!(b[4..10], [0, 0, 0, 127, 129, 0]);
        // Ties go to even, and a NaN or an infinity spoils the block.
        x = [0.0; 32];
        (x[0], x[1], x[2], x[3]) = (127.0, 2.5, 3.5, -0.5);
        quantize_row(&mut b, &x, 32, false);
        assert_eq!(b[4..8], [127, 2, 4, 0]);
        for bad in [f32::NAN, f32::NEG_INFINITY] {
            x[31] = bad;
            quantize_row(&mut b, &x, 32, false);
            assert!(f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_nan());
            assert!(b[4..].iter().all(|&q| q == 0));
        }
    }

    /// Weights at the extremes of every field, as a foreign file may hold.
    #[test]
    fn extreme_blocks_agree() {
        for qt in [QType::Q8_0, QType::Q4K, QType::Q6K] {
            let (n, k) = (4, 512);
            let bytes = qt.bytes(n * k).unwrap();
            for fill in [0x00u8, 0xff, 0x80, 0x7f] {
                let mut data = vec![fill; bytes];
                // A finite scale, so that products are comparable numbers.
                for b in data.chunks_exact_mut(qt.block_bytes()) {
                    let at = if qt == QType::Q6K { 208 } else { 0 };
                    b[at..at + 2].copy_from_slice(&F16::from_f32(0.25).0.to_le_bytes());
                    if qt == QType::Q4K {
                        b[2..4].copy_from_slice(&F16::from_f32(0.5).0.to_le_bytes());
                    }
                }
                let q = QMatrix::from_bytes(qt, n, k, data).unwrap();
                let (abs, abb) = qt.act_block();
                let xstride = k / abs * abb;
                let lanes = qkernel::lanes(qt);
                let mut scratch = QScratch::new();
                for m in [1usize, 20] {
                    let mut x = values(9, m * k);
                    x[0] = 1e30;
                    x[k - 1] = -1e30;
                    let mut out = vec![0.0f32; m * n];
                    qmatmul(&x, m, &q, &mut out, &mut scratch).unwrap();
                    let mut act = vec![0u8; m * xstride];
                    for (dst, row) in act.chunks_exact_mut(xstride).zip(x.chunks_exact(k)) {
                        quantize_row(dst, row, abs, abs == 256);
                    }
                    for j in 0..n {
                        let mut acc = vec![0.0f32; m * lanes];
                        let wr = &q.data[j * q.row_bytes()..(j + 1) * q.row_bytes()];
                        qkernel::row(qt, false, wr, &act, xstride, &mut acc);
                        for i in 0..m {
                            let want = qkernel::combine(qt, &acc[i * lanes..(i + 1) * lanes]);
                            assert_eq!(
                                out[i * n + j].to_bits(),
                                want.to_bits(),
                                "{qt:?} fill {fill:#x} m {m}"
                            );
                        }
                    }
                }
            }
        }
    }
}

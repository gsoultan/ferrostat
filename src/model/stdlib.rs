//! The composites of the format's standard library, on the engine's own
//! operations. Floats are computed in 32 bits, as the library says for
//! those of fewer.

use super::load::{is_float, Axis, Kind, Rope};
use super::run::{Args, Build};
use super::{bad, load};
use crate::engine::{Attention, DType, Dims, EOp, Lazy, MAX_RANK};
use crate::error::{Result, StatError};
use crate::tensor::quant::QType;
use mim::DType as Type;

/// Axis `a`, which may count from the end, of `r`.
fn axis(a: Axis, r: usize) -> Result<usize> {
    let r = r.cast_signed() as i64;
    let a = if a < 0 { a.saturating_add(r) } else { a };
    match usize::try_from(a) {
        Ok(i) if a < r => Ok(i),
        _ => bad("a composite has an axis that is not there"),
    }
}

/// The axes a composite reduces, and the shape with those of size 1.
struct Over {
    axes: [usize; MAX_RANK],
    n: usize,
    keep: Dims,
    /// The elements reduced to one.
    count: usize,
}

impl Over {
    fn new(s: Dims, list: impl Iterator<Item = Result<usize>>) -> Result<Self> {
        let mut o = Self {
            axes: [0; MAX_RANK],
            n: 0,
            keep: s,
            count: 1,
        };
        for a in list {
            let a = a?;
            if o.list().contains(&a) || o.n >= MAX_RANK {
                return bad("a reduction names an axis twice");
            }
            (o.axes[o.n], o.n) = (a, o.n + 1);
            o.count = o.count.saturating_mul(s[a]);
            o.keep.set(a, 1);
        }
        Ok(o)
    }

    /// The axes from `a` on.
    fn tail(s: Dims, a: usize) -> Result<Self> {
        Self::new(s, (a..s.rank()).map(Ok))
    }

    fn list(&self) -> &[usize] {
        &self.axes[..self.n]
    }
}

const FIT: StatError = StatError::BadModel("the inputs of a composite do not fit each other");

impl Build<'_> {
    /// A float operand in 32 bits.
    fn f32(&mut self, a: &Args, i: usize) -> Result<Lazy> {
        if i >= a.n || !is_float(a.of[i]) {
            return bad("a composite takes floats");
        }
        self.g.cast(a.at[i], DType::F32)
    }

    pub(super) fn composite(&mut self, k: &Kind, a: &Args) -> Result<Lazy> {
        match k {
            Kind::MatMul => self.matmul(a),
            Kind::Linear => {
                if !is_float(a.of[1]) {
                    return bad("a composite takes floats");
                }
                let x = self.f32(a, 0)?;
                let y = self.g.matmul_exact(x, a.at[1])?;
                self.bias(y, a)
            }
            Kind::DequantMatMul(block) => {
                let x = self.f32(a, 0)?;
                let mut w = a.at[1];
                // The engine rounds activations in blocks of the weights'.
                let need = match self.g.dtype(w)? {
                    DType::Quant(QType::Q8_0) => 32,
                    DType::Quant(_) => 256,
                    _ => 0,
                };
                let y = if need == 0 {
                    w = self.f32(a, 1)?;
                    self.g.matmul_t(x, w)?
                } else if block.is_some_and(|b| b >= need) {
                    self.g.matmul_t(x, w)?
                } else {
                    self.g.matmul_exact(x, w)?
                };
                self.bias(y, a)
            }
            Kind::Conv2d {
                strides,
                dilations,
                pads,
                groups,
            } => {
                let (x, w) = (self.f32(a, 0)?, self.f32(a, 1)?);
                let b = if a.n > 2 { Some(self.f32(a, 2)?) } else { None };
                self.g.conv2(x, w, b, *strides, *dilations, *pads, *groups)
            }
            Kind::Unary(op) => {
                let x = self.f32(a, 0)?;
                self.g.fast(*op, x)
            }
            Kind::Rsqrt => {
                let x = self.f32(a, 0)?;
                self.rsqrt(x)
            }
            Kind::Glu(op) => {
                let (x, y) = (self.f32(a, 0)?, self.f32(a, 1)?);
                let x = self.g.fast(*op, x)?;
                self.g.mul(x, y)
            }
            Kind::Softmax(log, at) => {
                let x = self.f32(a, 0)?;
                let at = axis(*at, self.dims(x)?.rank())?;
                if self.dims(x)?.numel() == 0 {
                    return Ok(x);
                }
                if *log {
                    self.g.log_softmax(x, at)
                } else {
                    self.g.softmax(x, at)
                }
            }
            Kind::LayerNorm(at, eps) => {
                let x = self.f32(a, 0)?;
                let s = self.dims(x)?;
                let at = axis(*at, s.rank())?;
                let o = Over::tail(s, at)?;
                let m = self.mean(x, &o)?;
                let d = self.g.sub(x, m)?;
                let v = self.g.mul(d, d)?;
                let v = self.mean(v, &o)?;
                let v = self.g.add_scalar(v, *eps as f32)?;
                let r = self.rsqrt(v)?;
                let y = self.g.mul(d, r)?;
                let y = self.tailed(y, a, 1, at, false)?;
                self.tailed(y, a, 2, at, true)
            }
            Kind::RmsNorm(at, eps) => {
                let x = self.f32(a, 0)?;
                let s = self.dims(x)?;
                let at = axis(*at, s.rank())?;
                let o = Over::tail(s, at)?;
                let v = self.g.mul(x, x)?;
                let v = self.mean(v, &o)?;
                let v = self.g.add_scalar(v, *eps as f32)?;
                let r = self.rsqrt(v)?;
                let y = self.g.mul(x, r)?;
                self.tailed(y, a, 1, at, false)
            }
            Kind::Mean(axes) => {
                let x = self.f32(a, 0)?;
                let s = self.dims(x)?;
                let o = Over::new(s, axes.iter().map(|&a| axis(a, s.rank())))?;
                self.mean(x, &o)
            }
            Kind::Variance(axes, correction) => {
                let x = self.f32(a, 0)?;
                let s = self.dims(x)?;
                let o = Over::new(s, axes.iter().map(|&a| axis(a, s.rank())))?;
                let m = self.mean(x, &o)?;
                let d = self.g.sub(x, m)?;
                let v = self.g.mul(d, d)?;
                let v = self.total(v, &o)?;
                let n = self
                    .g
                    .scalar((o.count as f64 - *correction as f64) as f32)?;
                self.g.div(v, n)
            }
            Kind::CumSum {
                axis: at,
                reverse,
                exclusive,
            } => self.cumsum(a, *at, *reverse, *exclusive),
            Kind::Rope(r) => self.rope(a, r),
            Kind::Attention {
                v2,
                scale,
                causal,
                heads,
                softcap,
            } => {
                if !v2 && (a.of[1] != a.of[0] || a.of[2] != a.of[0]) {
                    return bad("attention.v1 takes one type");
                }
                self.attention(a, *scale, *causal, *heads, *softcap)
            }
            Kind::Embedding => {
                if self.dims(a.at[0])?.rank() != 2 {
                    return bad("an embedding table is a matrix");
                }
                self.take(a.at[0], 0, a.at[1])
            }
            Kind::ArgSort(at, down) => {
                let x = self.order(a.at[0], a.of[0])?;
                let at = axis(*at, self.dims(x)?.rank())?;
                self.g.argsort(x, at, *down)
            }
            _ => Err(StatError::Unsupported("an operation")),
        }
    }

    pub(super) fn top_k(
        &mut self,
        a: &Args,
        k: usize,
        at: Axis,
        largest: bool,
    ) -> Result<(Lazy, Lazy)> {
        let (x, of) = (a.at[0], a.of[0]);
        let s = self.dims(x)?;
        let at = axis(at, s.rank())?;
        if k == 0 {
            let mut s = s;
            s.set(at, 0);
            let from = [0; MAX_RANK];
            let v = self.g.shrink(x, &from[..s.rank()], s.as_slice())?;
            return Ok((v, self.g.full_i32(0, s.as_slice())?));
        }
        let x = self.order(x, of)?;
        let (v, i) = self.g.topk(x, k, at, largest)?;
        Ok((self.order(v, of)?, i))
    }

    fn matmul(&mut self, a: &Args) -> Result<Lazy> {
        if is_float(a.of[0]) {
            let (x, y) = (self.f32(a, 0)?, self.f32(a, 1)?);
            return self.g.matmul(x, y);
        }
        if a.of[0] != a.of[1] || a.of[0] == Type::BOOL {
            return bad("the operands of an operation have different types");
        }
        // Integers: the products summed.
        let (x, y) = (a.at[0], a.at[1]);
        let (s, t) = (self.dims(x)?, self.dims(y)?);
        let (r, q) = (s.rank(), t.rank());
        if r < 2 || q < 2 || r >= MAX_RANK || q >= MAX_RANK || s[r - 1] != t[q - 2] {
            return Err(FIT);
        }
        let mut d = Vec::with_capacity(r + 1);
        d.extend_from_slice(&s.as_slice()[..r - 1]);
        d.extend_from_slice(&[1, s[r - 1]]);
        let x = self.g.reshape(x, &d)?;
        let y = self.g.transpose(y)?;
        d.clear();
        d.extend_from_slice(&t.as_slice()[..q - 2]);
        d.extend_from_slice(&[1, t[q - 1], t[q - 2]]);
        let y = self.g.reshape(y, &d)?;
        let p = self.g.mul(x, y)?;
        let last = self.dims(p)?.rank() - 1;
        let p = self.g.sum(p, &[last])?;
        self.fit(p, a.of[0])
    }

    /// `y` plus the third operand, `[n]`, along its last axis.
    fn bias(&mut self, y: Lazy, a: &Args) -> Result<Lazy> {
        if a.n < 3 {
            return Ok(y);
        }
        let b = self.f32(a, 2)?;
        let (s, r) = (self.dims(b)?, self.dims(y)?);
        if s.rank() != 1 || r.rank() == 0 || s[0] != r[r.rank() - 1] {
            return Err(FIT);
        }
        self.g.add(y, b)
    }

    fn rsqrt(&mut self, x: Lazy) -> Result<Lazy> {
        let r = self.g.sqrt(x)?;
        self.g.recip(r)
    }

    fn total(&mut self, x: Lazy, o: &Over) -> Result<Lazy> {
        if o.n == 0 {
            return Ok(x);
        }
        let t = self.g.sum(x, o.list())?;
        self.g.reshape(t, o.keep.as_slice())
    }

    fn mean(&mut self, x: Lazy, o: &Over) -> Result<Lazy> {
        if o.n == 0 {
            return Ok(x);
        }
        let t = self.g.mean(x, o.list())?;
        self.g.reshape(t, o.keep.as_slice())
    }

    /// `y` times operand `i`, or plus it, if there is one: it has the shape
    /// of the axes of `y` from `at` on.
    fn tailed(&mut self, y: Lazy, a: &Args, i: usize, at: usize, plus: bool) -> Result<Lazy> {
        if i >= a.n {
            return Ok(y);
        }
        let p = self.f32(a, i)?;
        if self.dims(p)?.as_slice() != &self.dims(y)?.as_slice()[at..] {
            return Err(FIT);
        }
        if plus {
            self.g.add(y, p)
        } else {
            self.g.mul(y, p)
        }
    }

    fn cumsum(&mut self, a: &Args, at: Axis, reverse: bool, exclusive: bool) -> Result<Lazy> {
        let float = is_float(a.of[0]);
        let mut x = if float { self.f32(a, 0)? } else { a.at[0] };
        let s = self.dims(x)?;
        let at = axis(at, s.rank())?;
        if s.numel() == 0 {
            return Ok(x);
        }
        if reverse {
            x = self.g.flip(x, &[at])?;
        }
        if exclusive {
            // Shifted by one: each sum is of the elements before.
            let mut pads = [0; 2 * MAX_RANK];
            pads[2 * at] = 1;
            let of = if float { Type::F32 } else { a.of[0] };
            x = self.pad(x, of, &pads[..2 * s.rank()], 0.0)?;
            let from = [0; MAX_RANK];
            x = self.g.shrink(x, &from[..s.rank()], s.as_slice())?;
        }
        let mut y = self.g.cumsum(x, at)?;
        if reverse {
            y = self.g.flip(y, &[at])?;
        }
        if float {
            Ok(y)
        } else {
            self.fit(y, a.of[0])
        }
    }

    fn rope(&mut self, a: &Args, r: &Rope) -> Result<Lazy> {
        let x = self.f32(a, 0)?;
        let (s, p) = (self.dims(x)?, self.dims(a.at[1])?);
        if s.rank() != 4 || p.rank() != 2 || p[1] != s[2] || p[0] != 1 && p[0] != s[0] {
            return Err(FIT);
        }
        let (b, h, t, d) = (s[0], s[1], s[2], s[3]);
        let rd = match r.dims {
            None => d,
            Some(n) => usize::try_from(n).map_err(|_| FIT)?,
        };
        if rd == 0 || rd % 2 != 0 || rd > d {
            return bad("the rotated dimensions of rope do not fit");
        }
        let half = rd / 2;
        let (freq, ms) = frequencies(r, rd);
        let mut f = self.g.data(&freq, &[1, 1, 1, half])?;
        if a.n > 2 {
            if self.dims(a.at[2])?.as_slice() != [half] {
                return Err(FIT);
            }
            let by = self.f32(a, 2)?;
            f = self.g.div(f, by)?;
        }
        let pos = if is_float(a.of[1]) {
            self.f32(a, 1)?
        } else {
            self.g.map_to(EOp::ToF, a.at[1], DType::F32)?
        };
        let pos = self.g.reshape(pos, &[p[0], 1, t, 1])?;
        let angle = self.g.mul(pos, f)?;
        let mut cos = self.g.fast(EOp::Cos, angle)?;
        let mut sin = self.g.fast(EOp::Sin, angle)?;
        if ms != 1.0 {
            cos = self.g.mul_scalar(cos, ms as f32)?;
            sin = self.g.mul_scalar(sin, ms as f32)?;
        }
        let whole = x;
        let x = self.g.shrink(x, &[0; 4], &[b, h, t, rd])?;
        let (x1, x2) = if r.interleaved {
            let x = self.g.reshape(x, &[b, h, t, half, 2])?;
            let (from, one) = ([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1]], [b, h, t, half, 1]);
            let x1 = self.g.shrink(x, &from[0], &one)?;
            let x2 = self.g.shrink(x, &from[1], &one)?;
            let s = [b, h, t, half];
            (self.g.reshape(x1, &s)?, self.g.reshape(x2, &s)?)
        } else {
            let s = [b, h, t, half];
            (
                self.g.shrink(x, &[0; 4], &s)?,
                self.g.shrink(x, &[0, 0, 0, half], &s)?,
            )
        };
        let (c1, s2) = (self.g.mul(x1, cos)?, self.g.mul(x2, sin)?);
        let y1 = self.g.sub(c1, s2)?;
        let (c2, s1) = (self.g.mul(x2, cos)?, self.g.mul(x1, sin)?);
        let y2 = self.g.add(c2, s1)?;
        let rest = if rd < d {
            Some(self.g.shrink(whole, &[0, 0, 0, rd], &[b, h, t, d - rd])?)
        } else {
            None
        };
        if r.interleaved {
            let s = [b, h, t, half, 1];
            let (y1, y2) = (self.g.reshape(y1, &s)?, self.g.reshape(y2, &s)?);
            let y = self.g.cat(&[y1, y2], 4)?;
            let y = self.g.reshape(y, &[b, h, t, rd])?;
            return match rest {
                Some(rest) => self.g.cat(&[y, rest], 3),
                None => Ok(y),
            };
        }
        match rest {
            Some(rest) => self.g.cat(&[y1, y2, rest], 3),
            None => self.g.cat(&[y1, y2], 3),
        }
    }

    fn attention(
        &mut self,
        a: &Args,
        scale: Option<f64>,
        causal: bool,
        heads: Option<i64>,
        softcap: f64,
    ) -> Result<Lazy> {
        if a.of[1..3].iter().any(|&t| !is_float(t)) {
            return bad("a composite takes floats");
        }
        let q = self.f32(a, 0)?;
        let (s, k, v) = (self.dims(q)?, self.dims(a.at[1])?, self.dims(a.at[2])?);
        if [s, k, v].iter().any(|s| s.rank() != 4) {
            return Err(FIT);
        }
        let hk = heads.unwrap_or(s[1].cast_signed() as i64);
        if usize::try_from(hk) != Ok(k[1]) || k[1] == 0 || s[1] % k[1] != 0 {
            return Err(FIT);
        }
        let scale = scale.unwrap_or_else(|| 1.0 / (s[3] as f64).sqrt());
        let mask = if a.n > 3 {
            let of = a.of[3];
            if of != Type::BOOL && !is_float(of) || self.dims(a.at[3])?.rank() != 4 {
                return Err(FIT);
            }
            Some(a.at[3])
        } else {
            None
        };
        let offset = k[2].cast_signed() as i64 - s[2].cast_signed() as i64;
        if softcap > 0.0 || a.n > 4 {
            return self.capped(a, q, mask, scale, softcap, causal.then_some(offset));
        }
        if s.numel() == 0 || v.numel() == 0 {
            return self.g.full(0.0, &[s[0], s[1], s[2], v[3]]);
        }
        let how = Attention {
            mask,
            causal: causal.then_some(offset),
            scale: Some(scale as f32),
        };
        self.g.attention(q, a.at[1], a.at[2], how)
    }

    /// Attention as the composite spells it out, for the soft cap and the
    /// sinks.
    fn capped(
        &mut self,
        a: &Args,
        q: Lazy,
        mask: Option<Lazy>,
        scale: f64,
        softcap: f64,
        causal: Option<i64>,
    ) -> Result<Lazy> {
        let (k, v) = (self.f32(a, 1)?, self.f32(a, 2)?);
        let (s, ks, vs) = (self.dims(q)?, self.dims(k)?, self.dims(v)?);
        let (b, hq, tq, hk, tk) = (s[0], s[1], s[2], ks[1], ks[2]);
        if ks[0] != b || vs[0] != b || ks[3] != s[3] || (vs[1], vs[2]) != (hk, tk) {
            return Err(FIT);
        }
        let each = |x: &mut Self, t: Lazy, d: usize| -> Result<Lazy> {
            let t = x.g.reshape(t, &[b, hk, 1, tk, d])?;
            let t = x.g.expand(t, &[b, hk, hq / hk, tk, d])?;
            x.g.reshape(t, &[b, hq, tk, d])
        };
        let (k, v) = (each(self, k, s[3])?, each(self, v, vs[3])?);
        let mut p = self.g.matmul_t(q, k)?;
        p = self.g.mul_scalar(p, scale as f32)?;
        if softcap > 0.0 {
            p = self.g.mul_scalar(p, (1.0 / softcap) as f32)?;
            p = self.g.fast(EOp::Tanh, p)?;
            p = self.g.mul_scalar(p, softcap as f32)?;
        }
        let (none, zero) = (self.g.scalar(f32::NEG_INFINITY)?, self.g.scalar(0.0)?);
        if let Some(m) = mask {
            let m = if a.of[3] == Type::BOOL {
                self.g.select(m, zero, none)?
            } else {
                self.g.cast(m, DType::F32)?
            };
            p = self.g.add(p, m)?;
        }
        if let Some(offset) = causal {
            let count = |n: usize| (0..n).map(load::position).collect::<Result<Vec<i32>>>();
            let (i, j) = (count(tq)?, count(tk)?);
            let i = self.g.data_i32(&i, &[1, 1, tq, 1])?;
            let j = self.g.data_i32(&j, &[1, 1, 1, tk])?;
            let offset = i32::try_from(offset).map_err(|_| StatError::MemoryBudget)?;
            let offset = self.g.full_i32(offset, &[])?;
            let last = self.g.add(i, offset)?;
            let hidden = self.g.less(last, j)?;
            let m = self.g.select(hidden, none, zero)?;
            p = self.g.add(p, m)?;
        }
        if a.n > 4 {
            let z = self.f32(a, 4)?;
            if self.dims(z)?.as_slice() != [hq] {
                return Err(FIT);
            }
            let z = self.g.reshape(z, &[1, hq, 1, 1])?;
            let one = [b, hq, tq, 1];
            let m = self.g.max(p, &[3])?;
            let m = self.g.reshape(m, &one)?;
            let m = self.g.maximum(m, z)?;
            let e = self.g.sub(p, m)?;
            let e = self.g.fast(EOp::Exp, e)?;
            let sum = self.g.sum(e, &[3])?;
            let sum = self.g.reshape(sum, &one)?;
            let z = self.g.sub(z, m)?;
            let z = self.g.fast(EOp::Exp, z)?;
            let sum = self.g.add(sum, z)?;
            p = self.g.div(e, sum)?;
        } else {
            p = self.g.softmax(p, 3)?;
        }
        self.g.matmul(p, v)
    }
}

/// The frequencies of `rd / 2` pairs and what multiplies sine and cosine.
fn frequencies(r: &Rope, rd: usize) -> (Vec<f32>, f64) {
    let n = rd as f64;
    let mut f: Vec<f64> = (0..rd / 2)
        .map(|i| r.theta.powf(-2.0 * i as f64 / n))
        .collect();
    let mut ms = r.attn;
    if r.yarn != 1.0 {
        let at = |turns: f64| {
            let c = r.original as f64 / (turns * std::f64::consts::TAU);
            n * c.ln() / (2.0 * r.theta.ln())
        };
        let lo = at(r.fast).floor().max(0.0);
        let mut hi = at(r.slow).ceil().min(n - 1.0);
        if lo == hi {
            hi += 0.001;
        }
        for (i, f) in f.iter_mut().enumerate() {
            let ramp = ((i as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
            *f = *f / r.yarn * ramp + *f * (1.0 - ramp);
        }
        ms *= r.yarn_scale.unwrap_or_else(|| 0.1 * r.yarn.ln() + 1.0);
    }
    (f.iter().map(|f| (f * r.scale) as f32).collect(), ms)
}

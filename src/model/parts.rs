//! What the networks read from files share: hyperparameters, weights and
//! layers on the engine.

use super::{file_error, stored};
use crate::engine::{Attention, DType, EOp, Engine, Lazy};
use crate::error::{Result, StatError};
use crate::map::Map;
use mim::{MetadataView, ValueRef};
use std::ops::RangeInclusive;

fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::BadModel(what))
}

/// A number of the metadata, as an integer.
pub(crate) fn whole(v: ValueRef<'_>) -> Option<i64> {
    match v {
        ValueRef::Int(n) => Some(n),
        ValueRef::Uint(n) => i64::try_from(n).ok(),
        _ => None,
    }
}

/// The hyperparameters under an architecture's prefix.
pub(crate) struct Keys<'a> {
    md: MetadataView<'a>,
    prefix: &'a str,
    key: String,
}

impl<'a> Keys<'a> {
    pub(crate) fn new(md: MetadataView<'a>, prefix: &'a str) -> Self {
        let key = String::new();
        Self { md, prefix, key }
    }

    pub(crate) fn get(&mut self, key: &str) -> Option<ValueRef<'a>> {
        self.key.clear();
        for s in [self.prefix, ".", key] {
            self.key.push_str(s);
        }
        self.md.get(&self.key)
    }

    /// An integer in `range`. Without a default the file must have it.
    pub(crate) fn int(
        &mut self,
        key: &str,
        default: Option<usize>,
        range: RangeInclusive<i64>,
    ) -> Result<usize> {
        let Some(v) = self.get(key) else {
            return default.ok_or(StatError::BadModel(
                "a hyperparameter of the model is missing",
            ));
        };
        let n = whole(v).filter(|n| range.contains(n));
        n.and_then(|n| usize::try_from(n).ok())
            .ok_or(StatError::BadModel(
                "a hyperparameter of the model is out of range",
            ))
    }

    /// A positive number.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn float(&mut self, key: &str, default: f64) -> Result<f64> {
        let x = match self.get(key) {
            None => return Ok(default),
            Some(ValueRef::Float(x)) => x,
            Some(v) => whole(v).map_or(-1.0, |n| n as f64),
        };
        if x > 0.0 && x.is_finite() {
            Ok(x)
        } else {
            bad("a hyperparameter of the model is out of range")
        }
    }
}

/// A weight on the engine, of 32-bit floats or 16-bit ones in the file.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Weight {
    t: Lazy,
    half: bool,
}

impl Weight {
    /// Its values in 32 bits.
    pub(crate) fn wide(self, g: &mut Engine) -> Result<Lazy> {
        if self.half {
            g.cast(self.t, DType::F32)
        } else {
            Ok(self.t)
        }
    }

    /// `x · wᵀ`.
    pub(crate) fn product(self, g: &mut Engine, x: Lazy) -> Result<Lazy> {
        if self.half {
            g.matmul_exact(x, self.t)
        } else {
            g.matmul_t(x, self.t)
        }
    }

    /// Its rows `ids`, in 32 bits.
    pub(crate) fn rows(self, g: &mut Engine, ids: Lazy) -> Result<Lazy> {
        let x = g.take(self.t, 0, ids)?;
        if self.half {
            g.cast(x, DType::F32)
        } else {
            Ok(x)
        }
    }
}

/// `x · wᵀ + b`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Linear {
    w: Weight,
    b: Option<Weight>,
}

impl Linear {
    pub(crate) fn run(&self, g: &mut Engine, x: Lazy) -> Result<Lazy> {
        let y = self.w.product(g, x)?;
        match self.b {
            Some(b) => {
                let b = b.wide(g)?;
                g.add(y, b)
            }
            None => Ok(y),
        }
    }
}

/// A layer normalization over the last axis.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Norm {
    w: Weight,
    b: Weight,
    eps: f32,
}

impl Norm {
    pub(crate) fn run(&self, g: &mut Engine, x: Lazy) -> Result<Lazy> {
        let mut s = g.shape(x)?;
        let last = s.rank() - 1;
        s.set(last, 1);
        let mean = |g: &mut Engine, x: Lazy| {
            let m = g.mean(x, &[last])?;
            g.reshape(m, s.as_slice())
        };
        let m = mean(g, x)?;
        let d = g.sub(x, m)?;
        let v = g.mul(d, d)?;
        let v = mean(g, v)?;
        let v = g.add_scalar(v, self.eps)?;
        let r = g.sqrt(v)?;
        let r = g.recip(r)?;
        let y = g.mul(d, r)?;
        let (w, b) = (self.w.wide(g)?, self.b.wide(g)?);
        let y = g.mul(y, w)?;
        g.add(y, b)
    }
}

/// The weights of a file, put on an engine by name.
pub(crate) struct Weights<'a> {
    map: &'a Map,
    pub(crate) f: mim::File<'a>,
}

impl<'a> Weights<'a> {
    pub(crate) fn new(map: &'a Map) -> Result<Self> {
        let f = mim::File::parse(map.bytes()).map_err(file_error)?;
        Ok(Self { map, f })
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.f.tensor(name).is_some()
    }

    /// The dimensions of a tensor.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn dims(&self, name: &str) -> Option<Vec<usize>> {
        let t = self.f.tensor(name)?;
        Some(t.shape.dims().iter().map(|&d| d as usize).collect())
    }

    /// The weight `name`, which has to be of that shape. Floats of 32 and
    /// 16 bits are read where they are; others are decoded.
    pub(crate) fn get(&self, g: &mut Engine, name: &str, shape: &[usize]) -> Result<Weight> {
        self.shaped(g, name, shape, shape)
    }

    /// The weight `name` of the shape `stored_as`, as one of `shape`, which
    /// has as many elements.
    pub(crate) fn shaped(
        &self,
        g: &mut Engine,
        name: &str,
        stored_as: &[usize],
        shape: &[usize],
    ) -> Result<Weight> {
        let t = self.f.tensor(name);
        let t = t.ok_or(StatError::BadModel("a weight of the model is missing"))?;
        let mut s = stored(self.map, &self.f, &t)?;
        if s.shape != stored_as || s.numel() != shape.iter().product() {
            return bad("a weight of the model has another shape");
        }
        s.shape.clear();
        s.shape.extend_from_slice(shape);
        if s.dtype == DType::I32 {
            return bad("a weight of the model has another type");
        }
        let half = matches!(s.dtype, DType::F16 | DType::BF16);
        if half || s.dtype == DType::F32 {
            let t = s.leaf(g)?;
            return Ok(Weight { t, half });
        }
        let mut v: Vec<f32> = Vec::new();
        v.try_reserve_exact(s.numel())
            .map_err(|_| StatError::MemoryBudget)?;
        v.resize(s.numel(), 0.0);
        let threads = looma::current_num_threads();
        mim::dequantize_par(t.dtype, self.f.tensor_data(&t), &mut v, threads)
            .map_err(file_error)?;
        let t = g.mapped(&Map::from_words(v), 0, DType::F32, shape)?;
        Ok(Weight { t, half })
    }

    /// The value of a weight of one element.
    pub(crate) fn scalar(&self, name: &str) -> Result<f32> {
        let mut g = Engine::new();
        let dims = self.dims(name).unwrap_or_default();
        let w = self.shaped(&mut g, name, &dims, &[1])?;
        let w = w.wide(&mut g)?;
        g.realize(&[w])?;
        Ok(g.read(w)?[0])
    }

    /// The layer whose weight is `name.weight`, `[out, in]`, and whose bias
    /// is `name.bias`.
    pub(crate) fn linear(
        &self,
        g: &mut Engine,
        name: &str,
        [out, inp]: [usize; 2],
        bias: bool,
    ) -> Result<Linear> {
        let w = self.get(g, &format!("{name}.weight"), &[out, inp])?;
        let b = if bias {
            Some(self.get(g, &format!("{name}.bias"), &[out])?)
        } else {
            None
        };
        Ok(Linear { w, b })
    }

    /// The norm of `name.weight` and `name.bias`.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn norm(&self, g: &mut Engine, name: &str, dim: usize, eps: f64) -> Result<Norm> {
        Ok(Norm {
            w: self.get(g, &format!("{name}.weight"), &[dim])?,
            b: self.get(g, &format!("{name}.bias"), &[dim])?,
            eps: eps as f32,
        })
    }
}

/// The products of an attention, whose queries, keys and values are each
/// made on their own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Heads {
    pub(crate) q: Linear,
    pub(crate) k: Linear,
    pub(crate) v: Linear,
    pub(crate) out: Linear,
    pub(crate) count: usize,
}

impl Heads {
    /// The heads' queries, keys or values of `x`, by one of the products.
    pub(crate) fn part(&self, g: &mut Engine, of: &Linear, x: Lazy) -> Result<Lazy> {
        let y = of.run(g, x)?;
        split(g, y, self.count)
    }

    /// What the queries `q` get of the values `v` at the keys `k`.
    pub(crate) fn see(&self, g: &mut Engine, [q, k, v]: [Lazy; 3], how: Attention) -> Result<Lazy> {
        let a = g.attention(q, k, v, how)?;
        let a = join(g, a)?;
        self.out.run(g, a)
    }

    /// Attention of `x` to itself.
    pub(crate) fn run(&self, g: &mut Engine, x: Lazy, how: Attention) -> Result<Lazy> {
        let q = self.part(g, &self.q, x)?;
        let k = self.part(g, &self.k, x)?;
        let v = self.part(g, &self.v, x)?;
        self.see(g, [q, k, v], how)
    }
}

/// The exact GELU, `x · Φ(x)`.
pub(crate) fn gelu(g: &mut Engine, x: Lazy) -> Result<Lazy> {
    g.fast(EOp::Gelu, x)
}

/// `[n, s, heads · size]` as `[n, heads, s, size]`.
pub(crate) fn split(g: &mut Engine, x: Lazy, heads: usize) -> Result<Lazy> {
    let s = g.shape(x)?;
    let x = g.reshape(x, &[s[0], s[1], heads, s[2] / heads.max(1)])?;
    g.permute(x, &[0, 2, 1, 3])
}

/// `[n, heads, s, size]` as `[n, s, heads · size]`.
pub(crate) fn join(g: &mut Engine, x: Lazy) -> Result<Lazy> {
    let s = g.shape(x)?;
    let x = g.permute(x, &[0, 2, 1, 3])?;
    g.reshape(x, &[s[0], s[2], s[1] * s[3]])
}

/// Rotates the first `half` pairs of features of `x`, `[batch, heads,
/// positions, size]`, by angles of `[positions, half]`. The first of each
/// pair come first in the result, wherever they lie in `x`: attention is
/// the same in any order. Pairs are two neighbors, or `half` apart.
pub(crate) fn rotate(
    g: &mut Engine,
    x: Lazy,
    [cos, sin]: [Lazy; 2],
    half: usize,
    neighbors: bool,
) -> Result<Lazy> {
    if half == 0 {
        return Ok(x);
    }
    let s = g.shape(x)?;
    let shape = [s[0], s[1], s[2], half];
    let part = |g: &mut Engine, from: usize, n: usize| {
        g.shrink(x, &[0, 0, 0, from], &[s[0], s[1], s[2], n])
    };
    let (a, b) = if neighbors {
        let y = part(g, 0, 2 * half)?;
        let y = g.reshape(y, &[s[0], s[1], s[2], half, 2])?;
        let one = [s[0], s[1], s[2], half, 1];
        let a = g.shrink(y, &[0; 5], &one)?;
        let b = g.shrink(y, &[0, 0, 0, 0, 1], &one)?;
        (g.reshape(a, &shape)?, g.reshape(b, &shape)?)
    } else {
        (part(g, 0, half)?, part(g, half, half)?)
    };
    let (ac, bs) = (g.mul(a, cos)?, g.mul(b, sin)?);
    let (bc, as_) = (g.mul(b, cos)?, g.mul(a, sin)?);
    let (y, z) = (g.sub(ac, bs)?, g.add(bc, as_)?);
    if 2 * half == s[3] {
        return g.cat(&[y, z], 3);
    }
    let rest = part(g, 2 * half, s[3] - 2 * half)?;
    g.cat(&[y, z, rest], 3)
}

/// Writes `v` at a length of 1 to `out`.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn unit(v: &[f32], out: &mut [f32]) {
    let s: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let s = if s > 0.0 { s.sqrt() } else { 1.0 };
    for (o, &x) in out.iter_mut().zip(v) {
        *o = (f64::from(x) / s) as f32;
    }
}

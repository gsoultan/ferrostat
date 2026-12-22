//! Slices along a dimension at given positions, powers, integer
//! operations, functions that round once, and steps recorded to run again.

use super::eval::EOp;
use super::graph::{bad, DType, Engine, Lazy, Op, NONE};
use super::half::{self, Brain, Ieee};
use super::plan::Recording;
use super::view::{Dims, MAX_RANK};
use crate::error::{Result, StatError};

/// A step of an engine that can run again: see [`Engine::record_step`].
#[derive(Default)]
pub(crate) struct Tape(Recording);

impl std::fmt::Debug for Tape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Tape")
    }
}

impl Engine {
    /// The sizes before, along and after `axis`, and the shape with the
    /// axis replaced by the dimensions of `idx`.
    fn sliced(&self, t: Lazy, axis: usize, idx: Lazy) -> Result<([usize; 3], Dims)> {
        let (s, i) = (self.at(t)?.shape, self.at(idx)?);
        if i.dtype != DType::I32 {
            return bad("indices must be integers");
        }
        if axis >= s.rank() {
            return bad("the tensor does not have the dimension");
        }
        let (lead, rest) = s.as_slice().split_at(axis);
        let mut d = [0; 2 * MAX_RANK];
        let mut r = 0;
        for &x in lead.iter().chain(i.shape.as_slice()).chain(&rest[1..]) {
            d[r] = x;
            r += 1;
        }
        let sizes = [
            lead.iter().product(),
            rest[0],
            rest[1..].iter().product::<usize>(),
        ];
        Ok((sizes, Dims::new(&d[..r])?))
    }

    /// The slices of `t` along `axis` at the positions `idx`, whose
    /// dimensions replace the axis, like `numpy.take`. A position out of
    /// range reads the nearest end.
    ///
    /// ```
    /// use ferrostat::engine::Engine;
    ///
    /// # fn main() -> ferrostat::Result<()> {
    /// let mut g = Engine::new();
    /// let table = g.data(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2])?;
    /// let at = g.data_i32(&[2, 0], &[2])?;
    /// let rows = g.take(table, 0, at)?;
    /// g.realize(&[rows])?;
    /// assert_eq!(g.read(rows)?, &[5.0, 6.0, 1.0, 2.0]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `idx` is not of integers, the
    /// result has too many dimensions, or the axis is not one of `t` or is
    /// empty.
    pub fn take(&mut self, t: Lazy, axis: usize, idx: Lazy) -> Result<Lazy> {
        let ([_, n, _], shape) = self.sliced(t, axis, idx)?;
        if n == 0 && shape.numel() > 0 {
            return bad("an empty dimension has no slices");
        }
        let dtype = match self.at(t)?.dtype {
            DType::Quant(_) => DType::F32,
            d => d,
        };
        self.push(Op::Take(axis as u8), dtype, shape, &[t, idx])
    }

    /// `t` with its slices along `axis` at the positions `idx` replaced by
    /// those of `src`, which has the shape of `take(t, axis, idx)`. Of
    /// several for one position the last stays; one out of range writes
    /// the nearest end.
    ///
    /// [`assign`](Engine::assign)ed to `t`, it writes only those slices.
    ///
    /// # Errors
    ///
    /// As [`take`](Engine::take), and [`StatError::DimensionMismatch`] if
    /// `src` has another shape.
    pub fn put(&mut self, t: Lazy, axis: usize, idx: Lazy, src: Lazy) -> Result<Lazy> {
        let ([_, n, _], shape) = self.sliced(t, axis, idx)?;
        let (to, s) = (*self.at(t)?, *self.at(src)?);
        if s.shape != shape {
            return Err(StatError::DimensionMismatch {
                expected: shape.numel(),
                found: s.shape.numel(),
            });
        }
        if s.dtype != to.dtype {
            return bad("the operands have different types");
        }
        if n == 0 && shape.numel() > 0 {
            return bad("an empty dimension has no slices");
        }
        if shape.numel() == 0 {
            return Ok(t);
        }
        self.push(Op::Put(axis as u8), to.dtype, to.shape, &[t, idx, src])
    }

    /// The gradient `g` of `take(t, axis, idx)` for `t`.
    pub(super) fn take_back(&mut self, t: Lazy, axis: usize, idx: Lazy, g: Lazy) -> Result<Lazy> {
        let ([pre, n, post], _) = self.sliced(t, axis, idx)?;
        let s = self.at(t)?.shape;
        let k = self.at(idx)?.shape.numel();
        let (zero, top) = (self.full_i32(0, &[])?, n.saturating_sub(1));
        let top = self.full_i32(i32::try_from(top).unwrap_or(i32::MAX), &[])?;
        let i = self.maximum(idx, zero)?;
        let i = self.minimum(i, top)?;
        let i = self.reshape(i, &[1, k, 1])?;
        let i = self.expand(i, &[pre, k, post])?;
        let g = self.wide(g)?;
        let g = self.reshape(g, &[pre, k, post])?;
        let z = self.full(0.0, &[pre, n, post])?;
        let d = self.scatter_add(z, 1, i, g)?;
        self.reshape(d, s.as_slice())
    }

    /// `aᵇ`, as IEEE 754 defines it but that a NaN always wins, within
    /// 0.501 units in the last place.
    ///
    /// # Errors
    ///
    /// As [`add`](Engine::add), and for integers.
    pub fn pow(&mut self, a: Lazy, b: Lazy) -> Result<Lazy> {
        self.binary(EOp::Pow, a, b)
    }

    /// `t` rounded toward zero.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn trunc(&mut self, t: Lazy) -> Result<Lazy> {
        self.unary(EOp::Trunc, t)
    }

    /// A function of [`crate::tensor::fast`] of the floats `t`.
    pub(crate) fn fast(&mut self, op: EOp, t: Lazy) -> Result<Lazy> {
        self.unary(op, t)
    }

    /// The derivative of `op` at `x`, where it is `y`.
    pub(super) fn fast_slope(&mut self, op: EOp, x: Lazy, y: Lazy) -> Result<Lazy> {
        match op {
            EOp::Exp => Ok(y),
            EOp::Ln => self.recip(x),
            EOp::Tanh => {
                let s = self.mul(y, y)?;
                self.one_minus(s)
            }
            EOp::Sigmoid => {
                let o = self.one_minus(y)?;
                self.mul(y, o)
            }
            EOp::Silu => {
                // s·(1 + x − y)
                let s = self.fast(EOp::Sigmoid, x)?;
                let d = self.sub(x, y)?;
                let d = self.add_scalar(d, 1.0)?;
                self.mul(s, d)
            }
            EOp::GeluTanh => self.gelu_slope(x),
            EOp::Gelu | EOp::FastErf => {
                let scale = if op == EOp::Gelu { -0.5 } else { -1.0 };
                let q = self.mul(x, x)?;
                let q = self.mul_scalar(q, scale)?;
                let e = self.fast(EOp::Exp, q)?;
                if op == EOp::FastErf {
                    return self.mul_scalar(e, std::f32::consts::FRAC_2_SQRT_PI);
                }
                // Φ(x) + x·φ(x)
                let p = self.mul_scalar(x, std::f32::consts::FRAC_1_SQRT_2)?;
                let p = self.fast(EOp::FastErf, p)?;
                let p = self.add_scalar(p, 1.0)?;
                let p = self.mul_scalar(p, 0.5)?;
                let e = self.mul(x, e)?;
                let e = self.mul_scalar(e, 0.398_942_3)?;
                self.add(p, e)
            }
            _ => bad("the operation has no derivative"),
        }
    }

    /// A tensor of zeros that has memory, and so can be written.
    pub(crate) fn zeroed(&mut self, dtype: DType, shape: &[usize]) -> Result<Lazy> {
        let s = Dims::new(shape)?;
        let t = self.leaf(dtype, s.numel(), shape)?;
        self.fill_zero(t)?;
        Ok(t)
    }

    /// One repeated value, rounded once to a float of `dtype` but held in
    /// 32 bits, or to an integer.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn rounded(&mut self, v: f64, dtype: DType, shape: &[usize]) -> Result<Lazy> {
        let v = match dtype {
            DType::BF16 => half::round::<Brain>(half::odd(v)),
            DType::F16 => half::round::<Ieee>(half::odd(v)),
            DType::I32 => return self.full_i32(v as i32, shape),
            _ => v as f32,
        };
        self.full(v, shape)
    }

    /// An elementwise operation of one operand whose result has a type of
    /// its own.
    pub(crate) fn map_to(&mut self, op: EOp, t: Lazy, dtype: DType) -> Result<Lazy> {
        let s = self.at(t)?.shape;
        self.push(Op::Elem(op), dtype, s, &[t])
    }

    /// An elementwise operation of two operands of one type.
    pub(crate) fn both(&mut self, op: EOp, a: Lazy, b: Lazy) -> Result<Lazy> {
        self.binary(op, a, b)
    }

    /// Whether `t` has memory.
    pub(crate) fn is_real(&self, t: Lazy) -> Result<bool> {
        Ok(self.at(t)?.buf != NONE)
    }

    /// Whether `a` is `b` under another name.
    pub(crate) fn same(&self, a: Lazy, b: Lazy) -> bool {
        self.g.real(a.i) == self.g.real(b.i)
    }

    /// A copy of `t` in memory of its own once realized.
    pub(crate) fn copied(&mut self, t: Lazy) -> Result<Lazy> {
        let n = *self.at(t)?;
        self.push(Op::Reshape, n.dtype, n.shape, &[t])
    }

    fn assigned(&mut self) -> Vec<(u32, u32)> {
        std::mem::take(&mut self.assigns)
    }

    /// As [`realize`](Engine::realize), but an assigned value may be
    /// computed over the old one though a kernel after it can fail: after
    /// an error the values of the assigned tensors are unspecified.
    pub(crate) fn realize_over(&mut self, targets: &[Lazy]) -> Result<()> {
        for &t in targets {
            self.at(t)?;
        }
        let assigns = self.assigned();
        let (g, pool) = (&mut self.g, &mut self.pool);
        let r = (self.plans).realize(g, pool, &self.backend, targets, &assigns, true);
        self.assigns = assigns;
        self.assigns.clear();
        r
    }

    /// As [`realize_over`](Engine::realize_over), and returns the step.
    /// While its tensors are not released, [`replay`](Engine::replay)
    /// computes them again from what the tensors they were computed from
    /// then hold.
    pub(crate) fn record_step(&mut self, targets: &[Lazy]) -> Result<Tape> {
        for &t in targets {
            self.at(t)?;
        }
        let assigns = self.assigned();
        let (g, pool) = (&mut self.g, &mut self.pool);
        let r = (self.plans).record(g, pool, &self.backend, targets, &assigns, true);
        r.map(Tape)
    }

    /// Runs a recorded step again.
    pub(crate) fn replay(&mut self, t: &Tape) -> Result<()> {
        (self.plans).replay(&mut self.g, &mut self.pool, &self.backend, &t.0)
    }
}

macro_rules! ints {
    ($($(#[$doc:meta])* $name:ident = $op:ident;)*) => {
        impl Engine {
            $($(#[$doc])*
            ///
            /// # Errors
            ///
            /// [`StatError::InvalidParameter`] unless both hold integers,
            /// and [`StatError::DimensionMismatch`] if the shapes do not
            /// broadcast.
            pub fn $name(&mut self, a: Lazy, b: Lazy) -> Result<Lazy> {
                if self.at(a)?.dtype != DType::I32 || self.at(b)?.dtype != DType::I32 {
                    return bad("the operation takes integers");
                }
                self.binary(EOp::$op, a, b)
            })*
        }
    };
}

ints! {
    /// The integer quotient `a / b` toward zero, and 0 for a `b` of 0.
    idiv = DivZ;
    /// What [`idiv`](Engine::idiv) leaves of `a`, and 0 for a `b` of 0.
    imod = RemZ;
    /// The bits set in both `a` and `b`.
    bit_and = And;
    /// The bits set in `a` or `b`.
    bit_or = Or;
    /// The bits set in one of `a` and `b`.
    bit_xor = Xor;
    /// `a << b`, or 0 for a `b` not in `0..32`.
    shift_left = Shl;
    /// `a >> b`, filled with the sign, and only the sign for a `b` not in
    /// `0..32`.
    shift_right = Shr;
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::cast_precision_loss)]
    use super::*;

    #[test]
    fn slices_are_read_and_written_in_every_type() {
        let mut g = Engine::new();
        let v: Vec<f32> = (0..60).map(|i| i as f32 * 0.5 - 7.0).collect();
        let idx = [2, -4, 1, 9, 2];
        let at = [2usize, 0, 1, 2, 2];
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            for (axis, shape) in [(0, [3, 4, 5]), (1, [4, 3, 5]), (2, [4, 5, 3])] {
                let m = g.mark();
                let t = g.data_as(&v, dtype, &shape).unwrap();
                let i = g.data_i32(&idx, &[5, 1]).unwrap();
                let y = g.take(t, axis, i).unwrap();
                let up = g.mul_scalar(y, 2.0).unwrap();
                let w = g.put(t, axis, i, up).unwrap();
                g.realize(&[y, w]).unwrap();
                let n: usize = g.shape(y).unwrap().numel();
                let (mut a, mut b) = (vec![0.0; n], vec![0.0; 60]);
                g.read_floats(y, &mut a).unwrap();
                g.read_floats(w, &mut b).unwrap();
                let pre: usize = shape[..axis].iter().product();
                let post: usize = shape[axis + 1..].iter().product();
                let mut want = v.clone();
                for p in 0..pre {
                    for (j, &k) in at.iter().enumerate() {
                        for q in 0..post {
                            let x = v[(p * 3 + k) * post + q];
                            assert_eq!(a[(p * 5 + j) * post + q], x);
                            want[(p * 3 + k) * post + q] = 2.0 * x;
                        }
                    }
                }
                assert_eq!(b, want, "{dtype:?} {axis}");
                g.release(m).unwrap();
            }
        }
    }

    #[test]
    fn a_recorded_step_writes_a_cache_in_place() {
        let mut g = Engine::new();
        let cache = g.data(&[0.0; 12], &[4, 3]).unwrap();
        let pos = g.data_i32(&[0], &[1]).unwrap();
        let row = g.data(&[1.0, 2.0, 3.0], &[1, 3]).unwrap();
        let next = g.put(cache, 0, pos, row).unwrap();
        let sum = g.matmul_t(next, row).unwrap();
        g.assign(cache, next).unwrap();
        let old = g.read(cache).unwrap().as_ptr();
        let step = g.record_step(&[sum]).unwrap();
        for i in 1..4 {
            g.set_i32(pos, &[i]).unwrap();
            let x = i as f32;
            g.set(row, &[x, x, x]).unwrap();
            g.replay(&step).unwrap();
        }
        assert_eq!(g.read(cache).unwrap().as_ptr(), old);
        let want = [1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0];
        assert_eq!(g.read(cache).unwrap(), &want);
        assert_eq!(g.read(sum).unwrap(), &[18.0, 9.0, 18.0, 27.0]);
    }

    #[test]
    fn gradients_are_those_of_finite_differences() {
        let v = [0.7f32, 1.3, 2.1, 0.4, 1.9, 0.9];
        let ops: [fn(&mut Engine, Lazy) -> Result<Lazy>; 12] = [
            |g, x| {
                let i = g.data_i32(&[2, 0, 2], &[3])?;
                let y = g.take(x, 1, i)?;
                g.mul(y, y)
            },
            |g, x| {
                let i = g.data_i32(&[2, 0], &[2])?;
                let s = g.shrink(x, &[0, 1], &[2, 2])?;
                let s = g.mul(s, s)?;
                g.put(x, 1, i, s)
            },
            |g, x| {
                let y = g.flip(x, &[1])?;
                g.pow(x, y)
            },
            |g, x| g.fast(EOp::Exp, x),
            |g, x| g.fast(EOp::Ln, x),
            |g, x| g.fast(EOp::Tanh, x),
            |g, x| g.fast(EOp::Sigmoid, x),
            |g, x| g.fast(EOp::Silu, x),
            |g, x| g.fast(EOp::GeluTanh, x),
            |g, x| g.fast(EOp::Gelu, x),
            |g, x| g.fast(EOp::FastErf, x),
            |g, x| {
                let y = g.trunc(x)?;
                let y = g.detach(y)?;
                g.mul(x, y)
            },
        ];
        for (k, f) in ops.iter().enumerate() {
            let mut g = Engine::new();
            let x = g.data(&v, &[2, 3]).unwrap();
            let mut loss = |v: &[f32]| {
                g.set(x, v).unwrap();
                let y = f(&mut g, x).unwrap();
                let w = g.data(&[1.0, -2.0, 0.5], &[1, 3]).unwrap();
                let y = g.mul(y, w).unwrap();
                let l = g.sum(y, &[]).unwrap();
                let d = g.grad(l, &[x]).unwrap()[0];
                g.realize(&[l, d]).unwrap();
                (
                    f64::from(g.read(l).unwrap()[0]),
                    g.read(d).unwrap().to_vec(),
                )
            };
            let grad = loss(&v).1;
            for i in 0..6 {
                let (mut a, mut b) = (v, v);
                a[i] += 1e-2;
                b[i] -= 1e-2;
                let want = (loss(&a).0 - loss(&b).0) / f64::from(a[i] - b[i]);
                let got = f64::from(grad[i]);
                assert!(
                    (want - got).abs() < 2e-3 * (1.0 + want.abs()),
                    "{k} {i}: {got} {want}"
                );
            }
        }
    }

    #[test]
    fn integers_divide_and_shift_without_traps() {
        let mut g = Engine::new();
        let a = g
            .data_i32(&[i32::MIN, -7, 7, 2_147_483_647, 5, -9], &[6])
            .unwrap();
        let b = g.data_i32(&[-1, 2, -2, 3, 0, 33], &[6]).unwrap();
        let ys = [
            g.idiv(a, b).unwrap(),
            g.imod(a, b).unwrap(),
            g.shift_left(a, b).unwrap(),
            g.shift_right(a, b).unwrap(),
        ];
        g.realize(&ys).unwrap();
        let want = [
            [i32::MIN, -3, -3, 715_827_882, 0, 0],
            [0, -1, 1, 1, 0, -9],
            [0, -28, 0, -8, 5, 0],
            [-1, -2, 0, 268_435_455, 5, -1],
        ];
        for (y, w) in ys.into_iter().zip(want) {
            let mut o = [0; 6];
            g.read_i32(y, &mut o).unwrap();
            assert_eq!(o, w);
        }
        let f = g.scalar(1.0).unwrap();
        assert!(g.idiv(f, f).is_err());
    }
}

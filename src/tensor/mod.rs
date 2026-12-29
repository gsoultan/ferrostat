//! N-dimensional tensors and reverse-mode automatic differentiation, the
//! base of ferrostat's neural networks (mimir's `tensor` package, PyTorch's
//! `torch.Tensor` and `torch.autograd`).
//!
//! A [`Tensor`] is a dense row-major array of `f32` or `f64` with up to
//! [`MAX_DIMS`] dimensions. Computation runs on a [`Tape`]: every operation
//! computes its result at once and records how, so [`Tape::backward`] can
//! apply the chain rule in reverse. Parameters live on the tape across
//! steps; [`Tape::reset`] drops the rest and keeps every buffer in a pool,
//! so a training loop with fixed shapes allocates nothing after its first few
//! steps.
//!
//! ```
//! use ferrostat::tensor::{Tape, Tensor};
//!
//! let mut tape = Tape::<f64>::new();
//! let w = tape.param(Tensor::from_vec(&[2, 1], vec![0.5, -1.0]).unwrap()).unwrap();
//! let x = tape.input(&Tensor::from_vec(&[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap()).unwrap();
//! let y = tape.matmul(x, w).unwrap();
//! let loss = tape.sum_all(y).unwrap();
//! tape.backward(loss).unwrap();
//! // d(Σ x·w)/dw = column sums of x.
//! assert_eq!(tape.grad(w).unwrap(), &[9.0, 12.0]);
//! ```
//!
//! Operations broadcast like NumPy. Large element-wise loops, matrix
//! products, convolutions and reductions run on all cores (looma), and
//! every result is the same, bit for bit, on any number of threads.

pub(crate) mod aligned;
pub(crate) mod conv;
pub(crate) mod dense;
mod dual;
pub(crate) mod fast;
pub(crate) mod gemm;
mod gemm64;
pub mod half;
pub(crate) mod kernels;
mod qkernel;
pub mod quant;
pub(crate) mod strips;
pub(crate) mod tape;
pub(crate) mod tiles;
mod transform;

pub use dual::Dual;
pub use half::{Bf16, F16};
pub use quant::{QMatrix, QScratch, QType};
pub use tape::{CheckpointFn, Conv1d, Conv2d, Conv3d, Pool2d, Tape, Var};
pub use transform::{hessian, hvp, jacobian, jacobian_fwd, jvp, vjp};

use crate::error::{Result, StatError};
use crate::random::Rng;
use std::fmt::Debug;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// The most dimensions a tensor may have.
pub const MAX_DIMS: usize = 6;

/// A floating-point element type: `f32` (the usual choice for networks)
/// or `f64` (for exact gradient checks).
pub trait Float:
    Copy
    + Send
    + Sync
    + Default
    + PartialOrd
    + Debug
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Sum
{
    /// 0.
    const ZERO: Self;
    /// 1.
    const ONE: Self;
    /// −∞.
    const NEG_INFINITY: Self;
    /// The type's machine epsilon.
    const EPSILON: Self;
    /// The smallest positive normal number of the type.
    const MIN_POSITIVE: Self;
    /// Whether values carry a tangent ([`Dual`]): operations that compute
    /// through `f64` refuse them rather than drop it.
    const DUAL: bool = false;
    /// The nearest value to `v`.
    fn from_f64(v: f64) -> Self;
    /// The value as `f64` (exact).
    fn to_f64(self) -> f64;
    /// `eˣ`.
    fn exp(self) -> Self;
    /// `eˣ − 1`.
    fn exp_m1(self) -> Self;
    /// `ln x`.
    fn ln(self) -> Self;
    /// `ln(1 + x)`.
    fn ln_1p(self) -> Self;
    /// `√x`.
    fn sqrt(self) -> Self;
    /// `tanh x`.
    fn tanh(self) -> Self;
    /// `sin x`.
    fn sin(self) -> Self;
    /// `cos x`.
    fn cos(self) -> Self;
    /// `|x|`.
    fn abs(self) -> Self;
    /// `xʸ`.
    fn powf(self, y: Self) -> Self;
    /// The larger of two values (`NaN`-ignoring, as `f64::max`).
    fn max(self, other: Self) -> Self;
    /// The smaller of two values.
    fn min(self, other: Self) -> Self;
    /// `true` for `NaN`.
    fn is_nan(self) -> bool;
    /// `true` for a finite value.
    fn is_finite(self) -> bool;
    /// `f(x)` for a scalar function on `f64` with derivative `df`: the
    /// value through `f64`, and for a [`Dual`] the tangent by the chain
    /// rule.
    fn lift(self, f: fn(f64) -> f64, df: fn(f64) -> f64) -> Self {
        let _ = df;
        Self::from_f64(f(self.to_f64()))
    }
    /// `erf x`, from ferrostat's `f64` erf.
    fn erf(self) -> Self {
        Self::from_f64(crate::special::erf(self.to_f64()))
    }
    /// `σ(x) = 1 / (1 + e⁻ˣ)`.
    #[doc(hidden)]
    #[inline(always)]
    fn sigmoid(self) -> Self {
        if self >= Self::ZERO {
            Self::ONE / (Self::ONE + (-self).exp())
        } else {
            let e = self.exp();
            e / (Self::ONE + e)
        }
    }
    /// `x σ(x)`.
    #[doc(hidden)]
    #[inline(always)]
    fn silu(self) -> Self {
        self * self.sigmoid()
    }
    /// The normal distribution function at `x`.
    #[doc(hidden)]
    #[inline(always)]
    fn normal_cdf(self) -> Self {
        let t = self * Self::from_f64(std::f64::consts::FRAC_1_SQRT_2);
        Self::from_f64(0.5) * (Self::ONE + t.erf())
    }
    /// `x Φ(x)`.
    #[doc(hidden)]
    #[inline(always)]
    fn gelu(self) -> Self {
        self * self.normal_cdf()
    }
    /// The derivative of `x Φ(x)`.
    #[doc(hidden)]
    #[inline(always)]
    fn gelu_slope(self) -> Self {
        let e = (-(self * self) * Self::from_f64(0.5)).exp();
        self.normal_cdf() + self * Self::from_f64(0.398_942_280_401_432_7) * e
    }
    /// Whether [`product`](Float::product) computes anything.
    #[doc(hidden)]
    const FAST: bool = false;
    /// `c (+)= op(a) · op(b)` by SIMD kernels, `op` transposing where
    /// `flip` says so; `m × k × n` are the sizes of the product. Says
    /// whether it did.
    #[doc(hidden)]
    fn product(
        a: &[Self],
        b: &[Self],
        flip: [bool; 2],
        c: &mut [Self],
        size: [usize; 3],
        acc: bool,
        serial: bool,
    ) -> bool {
        let _ = (a, b, flip, c, size, acc, serial);
        false
    }
    /// Runs a convolution or max pooling by SIMD kernels, overwriting
    /// `out`. Says whether it did.
    #[doc(hidden)]
    fn slide(pass: conv::Pass, cv: &conv::Conv, a: &[Self], b: &[Self], out: &mut [Self]) -> bool {
        let _ = (pass, cv, a, b, out);
        false
    }
}

macro_rules! float_impl {
    ($t:ty $(, $extra:item)*) => {
        impl Float for $t {
            $($extra)*
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const NEG_INFINITY: Self = <$t>::NEG_INFINITY;
            const EPSILON: Self = <$t>::EPSILON;
            const MIN_POSITIVE: Self = <$t>::MIN_POSITIVE;
            #[inline(always)]
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn exp_m1(self) -> Self {
                <$t>::exp_m1(self)
            }
            #[inline(always)]
            fn ln(self) -> Self {
                <$t>::ln(self)
            }
            #[inline(always)]
            fn ln_1p(self) -> Self {
                <$t>::ln_1p(self)
            }
            #[inline(always)]
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            #[inline(always)]
            fn sin(self) -> Self {
                <$t>::sin(self)
            }
            #[inline(always)]
            fn cos(self) -> Self {
                <$t>::cos(self)
            }
            #[inline(always)]
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
            #[inline(always)]
            fn powf(self, y: Self) -> Self {
                <$t>::powf(self, y)
            }
            #[inline(always)]
            fn max(self, other: Self) -> Self {
                <$t>::max(self, other)
            }
            #[inline(always)]
            fn min(self, other: Self) -> Self {
                <$t>::min(self, other)
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }
        }
    };
}
float_impl!(
    f32,
    #[inline(always)]
    fn exp(self) -> Self {
        fast::exp(self)
    },
    #[inline(always)]
    fn tanh(self) -> Self {
        fast::tanh(self)
    },
    #[inline(always)]
    fn erf(self) -> Self {
        fast::erf(self)
    },
    #[inline(always)]
    fn sigmoid(self) -> Self {
        fast::sigmoid(self)
    },
    #[inline(always)]
    fn silu(self) -> Self {
        fast::silu(self)
    },
    #[inline(always)]
    fn gelu(self) -> Self {
        fast::gelu(self)
    },
    #[inline(always)]
    fn gelu_slope(self) -> Self {
        fast::gelu_slope(self)
    },
    const FAST: bool = true;,
    fn product(
        a: &[f32],
        b: &[f32],
        flip: [bool; 2],
        c: &mut [f32],
        [m, k, n]: [usize; 3],
        acc: bool,
        serial: bool,
    ) -> bool {
        use gemm::Mat;
        let a = if flip[0] {
            Mat::rows(a, m).t()
        } else {
            Mat::rows(a, k)
        };
        let b = if flip[1] {
            Mat::rows(b, k).t()
        } else {
            Mat::rows(b, n)
        };
        gemm::gemm(a, b, c, n, [m, k, n], acc, serial).is_ok()
    },
    fn slide(pass: conv::Pass, cv: &conv::Conv, a: &[f32], b: &[f32], out: &mut [f32]) -> bool {
        conv::run(pass, cv, a, b, out).is_ok()
    }
);
float_impl!(
    f64,
    #[inline]
    fn exp(self) -> Self {
        f64::exp(self)
    },
    #[inline]
    fn tanh(self) -> Self {
        f64::tanh(self)
    }
);

/// A tensor's dimensions: at most [`MAX_DIMS`], stored inline (`Copy`,
/// never allocates). A shape with no dimensions holds one scalar.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Shape {
    dims: [usize; MAX_DIMS],
    ndim: usize,
}

impl Debug for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.dims().fmt(f)
    }
}

impl Shape {
    /// The shape with these dimensions; fails past [`MAX_DIMS`] or when
    /// the element count overflows.
    pub fn new(dims: &[usize]) -> Result<Self> {
        if dims.len() > MAX_DIMS {
            return Err(StatError::InvalidParameter(
                "tensors have at most 6 dimensions",
            ));
        }
        let mut s = Shape {
            dims: [1; MAX_DIMS],
            ndim: dims.len(),
        };
        let mut n: usize = 1;
        for (d, &v) in s.dims.iter_mut().zip(dims) {
            *d = v;
            n = n
                .checked_mul(v)
                .ok_or(StatError::InvalidParameter("tensor too large"))?;
        }
        Ok(s)
    }

    /// The dimensions.
    pub fn dims(&self) -> &[usize] {
        &self.dims[..self.ndim]
    }

    /// The number of dimensions.
    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// The number of elements.
    pub fn numel(&self) -> usize {
        self.dims().iter().product()
    }

    /// Dimension `axis`, if it exists.
    pub fn dim(&self, axis: usize) -> Option<usize> {
        self.dims().get(axis).copied()
    }

    /// Row-major strides.
    pub(crate) fn strides(&self) -> [usize; MAX_DIMS] {
        let mut st = [0; MAX_DIMS];
        let mut s = 1;
        for i in (0..self.ndim).rev() {
            st[i] = s;
            s *= self.dims[i];
        }
        st
    }

    /// The shape both broadcast to (NumPy rules).
    pub fn broadcast(&self, other: &Shape) -> Result<Shape> {
        let n = self.ndim.max(other.ndim);
        let mut out = [1; MAX_DIMS];
        for (i, o) in out.iter_mut().enumerate().take(n) {
            let a = self.dim_from_right(n - 1 - i);
            let b = other.dim_from_right(n - 1 - i);
            *o = if a == b || b == 1 {
                a
            } else if a == 1 {
                b
            } else {
                return Err(StatError::DimensionMismatch {
                    expected: a,
                    found: b,
                });
            };
        }
        Shape::new(&out[..n])
    }

    /// The `k`-th dimension counted from the last (0 = last), 1 past the
    /// first.
    fn dim_from_right(&self, k: usize) -> usize {
        if k < self.ndim {
            self.dims[self.ndim - 1 - k]
        } else {
            1
        }
    }

    /// `(outer, n, inner)`: the products of the dimensions before, at and
    /// after `axis`.
    pub(crate) fn split_at_axis(&self, axis: usize) -> (usize, usize, usize) {
        let d = self.dims();
        let outer = d[..axis].iter().product();
        let inner = d[axis + 1..].iter().product();
        (outer, d[axis], inner)
    }

    /// This shape with dimension `axis` replaced by `v` (or removed when
    /// `v` is `None`).
    pub(crate) fn with_axis(&self, axis: usize, v: Option<usize>) -> Result<Shape> {
        let mut dims = [0; MAX_DIMS];
        let mut n = 0;
        for (i, &d) in self.dims().iter().enumerate() {
            if i == axis {
                if let Some(v) = v {
                    dims[n] = v;
                    n += 1;
                }
            } else {
                dims[n] = d;
                n += 1;
            }
        }
        Shape::new(&dims[..n])
    }
}

/// A dense row-major array of `T` (by default `f32`).
#[derive(Clone, PartialEq)]
pub struct Tensor<T: Float = f32> {
    shape: Shape,
    data: Vec<T>,
}

impl<T: Float> Debug for Tensor<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor{:?} ", self.shape)?;
        let show = self.data.len().min(8);
        f.debug_list().entries(&self.data[..show]).finish()?;
        if show < self.data.len() {
            write!(f, " …")?;
        }
        Ok(())
    }
}

impl<T: Float> Tensor<T> {
    /// The values its buffer has room for.
    pub(crate) fn capacity(&self) -> usize {
        self.data.capacity()
    }

    /// A tensor of `dims` filled with `v`.
    pub fn full(dims: &[usize], v: T) -> Result<Self> {
        let shape = Shape::new(dims)?;
        Ok(Self {
            shape,
            data: crate::ml::try_vec(shape.numel(), v)?,
        })
    }

    /// Zeros.
    pub fn zeros(dims: &[usize]) -> Result<Self> {
        Self::full(dims, T::ZERO)
    }

    /// Ones.
    pub fn ones(dims: &[usize]) -> Result<Self> {
        Self::full(dims, T::ONE)
    }

    /// A scalar (no dimensions).
    pub fn scalar(v: T) -> Self {
        Self {
            shape: Shape::default(),
            data: vec![v],
        }
    }

    /// A tensor over `data`, whose length must be the product of `dims`.
    pub fn from_vec(dims: &[usize], data: Vec<T>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        if shape.numel() != data.len() {
            return Err(StatError::DimensionMismatch {
                expected: shape.numel(),
                found: data.len(),
            });
        }
        Ok(Self { shape, data })
    }

    /// `0, 1, …, n − 1`.
    pub fn arange(n: usize) -> Result<Self> {
        let mut t = Self::zeros(&[n])?;
        for (i, v) in t.data.iter_mut().enumerate() {
            *v = T::from_f64(i as f64);
        }
        Ok(t)
    }

    /// Standard normal draws.
    pub fn randn(dims: &[usize], rng: &mut Rng) -> Result<Self> {
        let mut t = Self::zeros(dims)?;
        for v in &mut t.data {
            *v = T::from_f64(rng.standard_normal());
        }
        Ok(t)
    }

    /// Uniform draws from `[low, high)`.
    pub fn rand(dims: &[usize], low: f64, high: f64, rng: &mut Rng) -> Result<Self> {
        if !(low < high) || !low.is_finite() || !high.is_finite() {
            return Err(StatError::InvalidParameter("rand needs finite low < high"));
        }
        let mut t = Self::zeros(dims)?;
        for v in &mut t.data {
            *v = T::from_f64(low + (high - low) * rng.next_f64());
        }
        Ok(t)
    }

    /// The shape.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// The dimensions.
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// The number of elements.
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// The elements, row-major.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// The elements, mutable.
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// The elements, consuming the tensor.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// The element at a multi-index, if it is in range.
    pub fn get(&self, index: &[usize]) -> Option<T> {
        if index.len() != self.shape.ndim() {
            return None;
        }
        let st = self.shape.strides();
        let mut off = 0;
        for (i, (&ix, &d)) in index.iter().zip(self.dims()).enumerate() {
            if ix >= d {
                return None;
            }
            off += ix * st[i];
        }
        self.data.get(off).copied()
    }

    /// The single value of a one-element tensor.
    pub fn item(&self) -> Result<T> {
        match self.data.as_slice() {
            [v] => Ok(*v),
            _ => Err(StatError::InvalidParameter(
                "item needs a one-element tensor",
            )),
        }
    }

    /// The same elements with new dimensions (same count).
    pub fn reshape(mut self, dims: &[usize]) -> Result<Self> {
        let shape = Shape::new(dims)?;
        if shape.numel() != self.data.len() {
            return Err(StatError::DimensionMismatch {
                expected: self.data.len(),
                found: shape.numel(),
            });
        }
        self.shape = shape;
        Ok(self)
    }

    /// The elements converted to another float type.
    pub fn cast<U: Float>(&self) -> Tensor<U> {
        Tensor {
            shape: self.shape,
            data: self.data.iter().map(|v| U::from_f64(v.to_f64())).collect(),
        }
    }

    pub(crate) fn from_parts(shape: Shape, data: Vec<T>) -> Self {
        Self { shape, data }
    }

    pub(crate) fn into_parts(self) -> (Shape, Vec<T>) {
        (self.shape, self.data)
    }
}

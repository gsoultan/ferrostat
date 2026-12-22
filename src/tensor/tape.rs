//! The tape: eager operations recorded for reverse-mode differentiation.

mod conv;
mod fft;
mod graph;
mod index;
mod linalg;
pub(crate) mod sample;
mod transform;

pub use conv::{Conv1d, Conv3d};
pub use transform::CheckpointFn;

use super::kernels::{self as k, ConvGeom};
use super::{Float, Shape, Tensor, MAX_DIMS};
use crate::error::{Result, StatError};

/// A value on a [`Tape`]: an index, valid until the tape is reset (or for
/// good, for a parameter).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Var(usize);

impl Var {
    /// The position on the tape.
    pub fn index(self) -> usize {
        self.0
    }

    pub(crate) const fn from_index(i: usize) -> Self {
        Self(i)
    }
}

/// Settings of a 2-D convolution: stride, zero padding and dilation, each
/// `(rows, columns)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2d {
    /// Step between windows.
    pub stride: (usize, usize),
    /// Zeros added on each side.
    pub padding: (usize, usize),
    /// Spacing between kernel taps.
    pub dilation: (usize, usize),
    /// Channel groups: input and output channels are split into this many
    /// groups, each convolved on its own (`groups = channels` is a
    /// depthwise convolution).
    pub groups: usize,
}

impl Default for Conv2d {
    fn default() -> Self {
        Self {
            stride: (1, 1),
            padding: (0, 0),
            dilation: (1, 1),
            groups: 1,
        }
    }
}

impl Conv2d {
    /// Stride `s` and padding `p` on both axes.
    pub fn new(stride: usize, padding: usize) -> Self {
        Self {
            stride: (stride, stride),
            padding: (padding, padding),
            ..Self::default()
        }
    }

    /// The same, in `groups` channel groups.
    pub fn groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }
}

/// Settings of 2-D pooling: window, stride and padding, each `(rows,
/// columns)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pool2d {
    /// The window.
    pub kernel: (usize, usize),
    /// Step between windows.
    pub stride: (usize, usize),
    /// Padding on each side (ignored by max pooling, counted as zeros by
    /// average pooling).
    pub padding: (usize, usize),
}

impl Pool2d {
    /// A `k × k` window moving by `k`, no padding.
    pub fn new(k: usize) -> Self {
        Self {
            kernel: (k, k),
            stride: (k, k),
            padding: (0, 0),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Unary<T> {
    Neg,
    Abs,
    Exp,
    Expm1,
    Ln,
    Ln1p,
    Sqrt,
    Recip,
    Sin,
    Cos,
    Tanh,
    Sigmoid,
    Relu,
    Gelu,
    Silu,
    Erf,
    Square,
    Softplus,
    Pow(T),
    Scale(T),
    Shift(T),
    LeakyRelu(T),
    Exp2,
    Log2,
    Lgamma,
    Digamma,
    Erfinv,
}

/// Expands `$call!(variant)` for the variant of `$u`, so each kernel is
/// compiled for one operation (no per-element branch on the operation).
macro_rules! each_unary {
    ($u:expr, $call:ident) => {
        match $u {
            Unary::Neg => $call!(Unary::Neg),
            Unary::Abs => $call!(Unary::Abs),
            Unary::Exp => $call!(Unary::Exp),
            Unary::Expm1 => $call!(Unary::Expm1),
            Unary::Ln => $call!(Unary::Ln),
            Unary::Ln1p => $call!(Unary::Ln1p),
            Unary::Sqrt => $call!(Unary::Sqrt),
            Unary::Recip => $call!(Unary::Recip),
            Unary::Sin => $call!(Unary::Sin),
            Unary::Cos => $call!(Unary::Cos),
            Unary::Tanh => $call!(Unary::Tanh),
            Unary::Sigmoid => $call!(Unary::Sigmoid),
            Unary::Relu => $call!(Unary::Relu),
            Unary::Gelu => $call!(Unary::Gelu),
            Unary::Silu => $call!(Unary::Silu),
            Unary::Erf => $call!(Unary::Erf),
            Unary::Square => $call!(Unary::Square),
            Unary::Softplus => $call!(Unary::Softplus),
            Unary::Pow(c) => $call!(Unary::Pow(c)),
            Unary::Scale(c) => $call!(Unary::Scale(c)),
            Unary::Shift(c) => $call!(Unary::Shift(c)),
            Unary::LeakyRelu(c) => $call!(Unary::LeakyRelu(c)),
            Unary::Exp2 => $call!(Unary::Exp2),
            Unary::Log2 => $call!(Unary::Log2),
            Unary::Lgamma => $call!(Unary::Lgamma),
            Unary::Digamma => $call!(Unary::Digamma),
            Unary::Erfinv => $call!(Unary::Erfinv),
        }
    };
}

/// As [`each_unary`], for binary operations.
macro_rules! each_binary {
    ($op:expr, $call:ident) => {
        match $op {
            Binary::Add => $call!(Binary::Add),
            Binary::Sub => $call!(Binary::Sub),
            Binary::Mul => $call!(Binary::Mul),
            Binary::Div => $call!(Binary::Div),
            Binary::Maximum => $call!(Binary::Maximum),
            Binary::Minimum => $call!(Binary::Minimum),
            Binary::Pow => $call!(Binary::Pow),
            Binary::Fmod => $call!(Binary::Fmod),
            Binary::Equal => $call!(Binary::Equal),
            Binary::Less => $call!(Binary::Less),
            Binary::Greater => $call!(Binary::Greater),
        }
    };
}

#[derive(Debug, Clone, Copy)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
    Pow,
    Fmod,
    Equal,
    Less,
    Greater,
}

#[derive(Debug, Clone, Copy)]
enum Op<T: Float> {
    Leaf,
    Unary(Unary<T>, usize),
    Binary(Binary, usize, usize),
    MatMul(usize, usize),
    Sum(usize, usize),
    Mean(usize, usize),
    Max(usize, usize),
    LogSumExp(usize, usize),
    SumAll(usize),
    MeanAll(usize),
    Softmax(usize, usize),
    LogSoftmax(usize, usize),
    Copy(usize),
    Permute(usize, [usize; MAX_DIMS]),
    Expand(usize),
    Narrow {
        a: usize,
        axis: usize,
        start: usize,
    },
    Cat {
        links: usize,
        len: usize,
        axis: usize,
    },
    IndexSelect {
        table: usize,
        ids: usize,
    },
    CrossEntropy {
        logits: usize,
        ids: usize,
    },
    LayerNorm(usize, T),
    BatchNorm {
        x: usize,
        gamma: usize,
        beta: usize,
        /// Offset of the per-channel means and inverse deviations in
        /// `consts`.
        at: usize,
        train: bool,
    },
    Conv2d(usize, usize, Conv2d),
    ConvT(usize, usize, Conv2d),
    MaxPool(usize, usize),
    AvgPool(usize, Pool2d),
    /// Element `o` is element `ids[at + o]` of `a`.
    Gather {
        a: usize,
        at: usize,
    },
    /// A copy of `a` with element `o` of `src` written (or added) at
    /// `ids[at + o]`.
    Scatter {
        a: usize,
        src: usize,
        at: usize,
        add: bool,
    },
    /// `x` where `c` is not 0, else `y`.
    Where {
        c: usize,
        x: usize,
        y: usize,
    },
    CumSum(usize, usize),
    LogCumSumExp(usize, usize),
    Var(usize, usize),
    Min(usize, usize),
    Conv3d(usize, usize, Conv3d),
    /// Gamma samples drawn for the shapes in `.0`.
    Gamma(usize),
    /// `A⁻¹·B`, with `A`'s LU factors at `at` in the store.
    Solve {
        a: usize,
        b: usize,
        at: usize,
    },
    TriSolve {
        a: usize,
        b: usize,
        upper: bool,
    },
    Cholesky(usize),
    Inv(usize),
    /// Determinants, with `A`'s LU factors at `at` in the store.
    Det {
        a: usize,
        at: usize,
    },
    /// A factorization's packed results.
    Decomp {
        a: usize,
        kind: linalg::Decomp,
    },
    /// The values `start..` of the packed `src`.
    Part {
        src: usize,
        start: usize,
    },
    /// A Fourier transform along complex (or, for `rfft`, real) `axis`.
    Fft {
        a: usize,
        axis: usize,
        kind: fft::FftKind,
    },
    /// `f` of the `n` inputs listed at `at` in `ids`, recomputed for the
    /// gradient.
    Checkpoint {
        f: transform::CheckpointFn<T>,
        at: usize,
        n: usize,
    },
    /// Edge messages summed into target rows; edges at `at` in `ids`,
    /// `w` `usize::MAX` for unit weights.
    Aggregate {
        x: usize,
        w: usize,
        at: usize,
        e: usize,
        heads: usize,
    },
    /// Edge values summed into target rows.
    SegmentSum {
        v: usize,
        at: usize,
        e: usize,
    },
}

#[derive(Debug, Clone)]
struct Node<T: Float> {
    value: Tensor<T>,
    grad: Option<Vec<T>>,
    op: Op<T>,
    needs_grad: bool,
}

/// A record of computations for reverse-mode differentiation.
///
/// Parameters ([`Tape::param`]) stay on the tape for good; everything
/// else is dropped by [`Tape::reset`], which keeps the buffers for reuse.
/// Gradients of parameters add up over calls of [`Tape::backward`] until
/// [`Tape::zero_grad`].
#[derive(Debug, Clone)]
pub struct Tape<T: Float = f32> {
    nodes: Vec<Node<T>>,
    n_params: usize,
    pool: Vec<Vec<T>>,
    /// Inputs of `cat`s.
    links: Vec<usize>,
    /// Indices of `index_select`s and `cross_entropy`s, and the positions
    /// of pooling maxima.
    ids: Vec<usize>,
    /// Per-channel statistics of batch norms.
    consts: Vec<T>,
    /// `f64` values kept for backward (factorizations), dropped by
    /// `reset`.
    store: Vec<f64>,
    /// `f64` scratch for the linear algebra kernels.
    wide: Vec<f64>,
    /// Values collected by `vmap` and `scan`.
    batch: Vec<Var>,
    /// The tape checkpointed functions run on.
    sub: Option<Box<Tape<T>>>,
    /// The most bytes that buffers may take, `usize::MAX` for any.
    budget: usize,
    /// The values that all buffers had room for at the last reset, and
    /// those of the buffers made since, while there is a budget.
    held: usize,
}

impl<T: Float> Default for Tape<T> {
    fn default() -> Self {
        Self::new()
    }
}

fn bad(msg: &'static str) -> StatError {
    StatError::InvalidParameter(msg)
}

/// An error for a [`Dual`](super::Dual) element type in an operation that
/// computes through `f64` and would drop the tangent.
fn no_dual<T: Float>() -> Result<()> {
    if T::DUAL {
        return Err(bad(
            "this operation does not carry dual tangents (forward mode)",
        ));
    }
    Ok(())
}

fn mismatch(expected: usize, found: usize) -> StatError {
    StatError::DimensionMismatch { expected, found }
}

fn sigmoid<T: Float>(x: T) -> T {
    if x >= T::ZERO {
        T::ONE / (T::ONE + (-x).exp())
    } else {
        let e = x.exp();
        e / (T::ONE + e)
    }
}

/// ψ(x) with mimir's (and PyTorch's) values at the poles: −∞ at +0, +∞
/// at −0, NaN at the negative integers.
fn digamma(x: f64) -> f64 {
    if x == 0.0 {
        return if x.is_sign_positive() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    crate::special::digamma(x)
}

/// erf⁻¹(x): ±∞ at ±1, NaN outside [−1, 1].
fn erfinv(x: f64) -> f64 {
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    crate::special::erf_inv(x).unwrap_or(f64::NAN)
}

/// `1/√(2π)`.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

impl<T: Float> Unary<T> {
    fn apply(self, x: T) -> T {
        let half = T::from_f64(0.5);
        match self {
            Unary::Neg => -x,
            Unary::Abs => x.abs(),
            Unary::Exp => x.exp(),
            Unary::Expm1 => x.exp_m1(),
            Unary::Ln => x.ln(),
            Unary::Ln1p => x.ln_1p(),
            Unary::Sqrt => x.sqrt(),
            Unary::Recip => T::ONE / x,
            Unary::Sin => x.sin(),
            Unary::Cos => x.cos(),
            Unary::Tanh => x.tanh(),
            Unary::Sigmoid => sigmoid(x),
            Unary::Relu => {
                if x > T::ZERO {
                    x
                } else {
                    T::ZERO
                }
            }
            Unary::Gelu => {
                half * x * (T::ONE + (x * T::from_f64(std::f64::consts::FRAC_1_SQRT_2)).erf())
            }
            Unary::Silu => x * sigmoid(x),
            Unary::Erf => x.erf(),
            Unary::Square => x * x,
            Unary::Softplus => x.max(T::ZERO) + (-x.abs()).exp().ln_1p(),
            Unary::Pow(p) => x.powf(p),
            Unary::Scale(c) => x * c,
            Unary::Shift(c) => x + c,
            Unary::LeakyRelu(a) => {
                if x > T::ZERO {
                    x
                } else {
                    a * x
                }
            }
            Unary::Exp2 => x.lift(f64::exp2, |x| x.exp2() * std::f64::consts::LN_2),
            Unary::Log2 => x.lift(f64::log2, |x| 1.0 / (x * std::f64::consts::LN_2)),
            Unary::Lgamma => x.lift(crate::special::ln_gamma, digamma),
            Unary::Digamma => x.lift(digamma, crate::special::trigamma),
            Unary::Erfinv => x.lift(erfinv, |x| {
                let y = erfinv(x);
                0.5 * std::f64::consts::PI.sqrt() * (y * y).exp()
            }),
        }
    }

    /// `dy · f′(x)` given `x` and `y = f(x)`.
    fn back(self, x: T, y: T, dy: T) -> T {
        let one = T::ONE;
        let two = T::from_f64(2.0);
        let d = match self {
            Unary::Neg => -one,
            Unary::Abs => {
                if x > T::ZERO {
                    one
                } else if x < T::ZERO {
                    -one
                } else {
                    T::ZERO
                }
            }
            Unary::Exp => y,
            Unary::Expm1 => y + one,
            Unary::Ln => one / x,
            Unary::Ln1p => one / (one + x),
            Unary::Sqrt => T::from_f64(0.5) / y,
            Unary::Recip => -(y * y),
            Unary::Sin => x.cos(),
            Unary::Cos => -x.sin(),
            Unary::Tanh => one - y * y,
            Unary::Sigmoid => y * (one - y),
            Unary::Relu => {
                if x > T::ZERO {
                    one
                } else {
                    T::ZERO
                }
            }
            Unary::Gelu => {
                let cdf = T::from_f64(0.5)
                    * (one + (x * T::from_f64(std::f64::consts::FRAC_1_SQRT_2)).erf());
                cdf + x * T::from_f64(INV_SQRT_2PI) * (-(x * x) / two).exp()
            }
            Unary::Silu => {
                let s = sigmoid(x);
                s + x * s * (one - s)
            }
            Unary::Erf => T::from_f64(std::f64::consts::FRAC_2_SQRT_PI) * (-(x * x)).exp(),
            Unary::Square => two * x,
            Unary::Softplus => sigmoid(x),
            Unary::Pow(p) => p * x.powf(p - one),
            Unary::Scale(c) => c,
            Unary::Shift(_) => one,
            Unary::LeakyRelu(a) => {
                if x > T::ZERO {
                    one
                } else {
                    a
                }
            }
            Unary::Exp2 => y * T::from_f64(std::f64::consts::LN_2),
            Unary::Log2 => one / (x * T::from_f64(std::f64::consts::LN_2)),
            Unary::Lgamma => x.lift(digamma, crate::special::trigamma),
            // A dual's tangent here would need the tetragamma function:
            // `digamma` refuses duals.
            Unary::Digamma => T::from_f64(crate::special::trigamma(x.to_f64())),
            Unary::Erfinv => T::from_f64(0.5 * std::f64::consts::PI.sqrt()) * (y * y).exp(),
        };
        dy * d
    }
}

impl Binary {
    fn apply<T: Float>(self, a: T, b: T) -> T {
        match self {
            Binary::Add => a + b,
            Binary::Sub => a - b,
            Binary::Mul => a * b,
            Binary::Div => a / b,
            Binary::Maximum => {
                if a >= b || a.is_nan() {
                    a
                } else {
                    b
                }
            }
            Binary::Minimum => {
                if a <= b || a.is_nan() {
                    a
                } else {
                    b
                }
            }
            Binary::Pow => a.powf(b),
            // fmod is exact, so the f64 remainder is the T one.
            Binary::Fmod => T::from_f64(a.to_f64() % b.to_f64()),
            Binary::Equal => flag(a == b),
            Binary::Less => flag(a < b),
            Binary::Greater => flag(a > b),
        }
    }
}

/// 1 or 0.
fn flag<T: Float>(on: bool) -> T {
    if on {
        T::ONE
    } else {
        T::ZERO
    }
}

/// The geometry of a convolution or pooling window over `c × h × w`.
fn geom(
    c: usize,
    h: usize,
    w: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    pad: (usize, usize),
    dilation: (usize, usize),
) -> Result<ConvGeom> {
    if kernel.0 == 0 || kernel.1 == 0 || stride.0 == 0 || stride.1 == 0 {
        return Err(bad("kernel and stride must be at least 1"));
    }
    if dilation.0 == 0 || dilation.1 == 0 {
        return Err(bad("dilation must be at least 1"));
    }
    let span = |n: usize, k: usize, s: usize, p: usize, d: usize| -> Result<usize> {
        let reach = d * (k - 1) + 1;
        let full = n + 2 * p;
        if full < reach {
            return Err(bad("the window is larger than the padded input"));
        }
        Ok((full - reach) / s + 1)
    };
    Ok(ConvGeom {
        c,
        h,
        w,
        kh: kernel.0,
        kw: kernel.1,
        stride,
        pad,
        dilation,
        oh: span(h, kernel.0, stride.0, pad.0, dilation.0)?,
        ow: span(w, kernel.1, stride.1, pad.1, dilation.1)?,
    })
}

/// `(n, c, h, w)` of a 4-D shape.
fn nchw(s: &Shape) -> Result<(usize, usize, usize, usize)> {
    match *s.dims() {
        [n, c, h, w] => Ok((n, c, h, w)),
        _ => Err(bad(
            "expected a 4-D (batch, channels, height, width) tensor",
        )),
    }
}

/// The batch part of a matrix product: `(batch shape, a's batch strides,
/// b's batch strides, m, k, n)`.
pub(super) struct MatMulDims {
    batch: Shape,
    sa: [usize; MAX_DIMS],
    sb: [usize; MAX_DIMS],
    m: usize,
    k: usize,
    n: usize,
    /// Whether `a` and `b` have the full batch (no broadcasting).
    full: (bool, bool),
}

impl MatMulDims {
    fn new(a: &Shape, b: &Shape) -> Result<Self> {
        let (da, db) = (a.dims(), b.dims());
        if da.len() < 2 || db.len() < 2 {
            return Err(bad("matmul needs tensors of at least 2 dimensions"));
        }
        let (m, ka) = (da[da.len() - 2], da[da.len() - 1]);
        let (kb, n) = (db[db.len() - 2], db[db.len() - 1]);
        if ka != kb {
            return Err(mismatch(ka, kb));
        }
        let ba = Shape::new(&da[..da.len() - 2])?;
        let bb = Shape::new(&db[..db.len() - 2])?;
        let batch = ba.broadcast(&bb)?;
        let strides = |s: &Shape, block: usize| {
            let mut r = [0; MAX_DIMS];
            let off = batch.ndim() - s.ndim();
            let st = s.strides();
            for i in 0..s.ndim() {
                if s.dims()[i] != 1 {
                    r[off + i] = st[i] * block;
                }
            }
            r
        };
        Ok(Self {
            sa: strides(&ba, m * ka),
            sb: strides(&bb, ka * n),
            full: (ba.numel() == batch.numel(), bb.numel() == batch.numel()),
            batch,
            m,
            k: ka,
            n,
        })
    }

    fn out_shape(&self) -> Result<Shape> {
        let mut d = [0; MAX_DIMS];
        let nb = self.batch.ndim();
        if nb + 2 > MAX_DIMS {
            return Err(bad("tensors have at most 6 dimensions"));
        }
        d[..nb].copy_from_slice(self.batch.dims());
        d[nb] = self.m;
        d[nb + 1] = self.n;
        Shape::new(&d[..nb + 2])
    }

    /// Offsets of batch `i` into `a` and `b`.
    fn offsets(&self, i: usize) -> (usize, usize) {
        let (mut r, mut oa, mut ob) = (i, 0, 0);
        for d in (0..self.batch.ndim()).rev() {
            let len = self.batch.dims()[d];
            let j = r % len;
            r /= len;
            oa += j * self.sa[d];
            ob += j * self.sb[d];
        }
        (oa, ob)
    }
}

impl<T: Float> Tape<T> {
    /// An empty tape.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            n_params: 0,
            pool: Vec::new(),
            links: Vec::new(),
            ids: Vec::new(),
            consts: Vec::new(),
            store: Vec::new(),
            wide: Vec::new(),
            batch: Vec::new(),
            sub: None,
            budget: usize::MAX,
            held: 0,
        }
    }

    /// A zeroed buffer of `n` values, from the pool when one is free.
    fn take(&mut self, n: usize) -> Result<Vec<T>> {
        let mut best: Option<(usize, usize)> = None;
        for (i, b) in self.pool.iter().enumerate() {
            let c = b.capacity();
            if c >= n && best.is_none_or(|(_, bc)| c < bc) {
                best = Some((i, c));
            }
        }
        let mut v = match best {
            Some((i, _)) => self.pool.swap_remove(i),
            None => {
                if self.budget != usize::MAX {
                    self.make_room(n)?;
                }
                let mut v = Vec::new();
                v.try_reserve_exact(n)
                    .map_err(|_| bad("allocation too large"))?;
                v
            }
        };
        v.clear();
        v.resize(n, T::ZERO);
        Ok(v)
    }

    /// Frees buffers of the pool, all too small for `n` values, until
    /// another of that size is within the budget.
    fn make_room(&mut self, n: usize) -> Result<()> {
        let limit = self.budget / std::mem::size_of::<T>();
        while self.held.saturating_add(n) > limit {
            let Some(b) = self.pool.pop() else {
                return Err(StatError::MemoryBudget);
            };
            self.held = self.held.saturating_sub(b.capacity());
        }
        self.held += n;
        Ok(())
    }

    /// The number of values there is room for in all buffers.
    fn count(&self) -> usize {
        let node = |n: &Node<T>| n.value.capacity() + n.grad.as_ref().map_or(0, Vec::capacity);
        self.pool.iter().map(Vec::capacity).sum::<usize>()
            + self.nodes.iter().map(node).sum::<usize>()
    }

    /// The bytes that the values and gradients on the tape and the buffers
    /// it keeps for others take.
    pub fn memory(&self) -> usize {
        self.count() * std::mem::size_of::<T>()
    }

    /// Limits [`memory`](Self::memory) to `bytes`, or not. What needs more
    /// is a [`StatError::MemoryBudget`], after which
    /// [`reset`](Self::reset) makes the tape usable again. The tapes of
    /// checkpointed functions do not count, nor do values that are put on
    /// this one before the next reset.
    pub fn set_memory_budget(&mut self, bytes: Option<usize>) {
        self.budget = bytes.unwrap_or(usize::MAX);
        self.held = self.count();
    }

    /// The limit that [`set_memory_budget`](Self::set_memory_budget) set.
    pub fn memory_budget(&self) -> Option<usize> {
        (self.budget != usize::MAX).then_some(self.budget)
    }

    /// Frees the buffers that are kept for later values.
    pub fn trim(&mut self) {
        self.pool = Vec::new();
        self.held = self.count();
    }

    /// A buffer of `n` values whose contents are left as they were (for
    /// outputs a kernel overwrites in full: skips a pass over memory).
    fn take_dirty(&mut self, n: usize) -> Result<Vec<T>> {
        let mut best: Option<(usize, usize)> = None;
        for (i, b) in self.pool.iter().enumerate() {
            let c = b.capacity();
            if c >= n && best.is_none_or(|(_, bc)| c < bc) {
                best = Some((i, c));
            }
        }
        match best {
            Some((i, _)) => {
                let mut v = self.pool.swap_remove(i);
                if v.len() >= n {
                    v.truncate(n);
                } else {
                    v.resize(n, T::ZERO);
                }
                Ok(v)
            }
            None => self.take(n),
        }
    }

    fn give(&mut self, v: Vec<T>) {
        if v.capacity() > 0 {
            self.pool.push(v);
        }
    }

    fn node(&self, v: Var) -> Result<&Node<T>> {
        self.nodes.get(v.0).ok_or(bad("variable not on this tape"))
    }

    fn shape_of(&self, v: Var) -> Result<Shape> {
        Ok(self.node(v)?.value.shape())
    }

    fn data(&self, i: usize) -> &[T] {
        self.nodes[i].value.data()
    }

    fn push(&mut self, shape: Shape, data: Vec<T>, op: Op<T>, needs_grad: bool) -> Var {
        self.nodes.push(Node {
            value: Tensor::from_parts(shape, data),
            grad: None,
            op,
            needs_grad,
        });
        Var(self.nodes.len() - 1)
    }

    // ----- leaves --------------------------------------------------------

    /// Adds a trainable parameter, which stays on the tape across
    /// [`reset`](Self::reset)s. Parameters must be added before any other
    /// value (or right after a reset).
    pub fn param(&mut self, t: Tensor<T>) -> Result<Var> {
        if self.nodes.len() != self.n_params {
            return Err(bad("add parameters before other values (or after reset)"));
        }
        let (shape, data) = t.into_parts();
        let v = self.push(shape, data, Op::Leaf, true);
        self.n_params += 1;
        Ok(v)
    }

    /// An input (no gradient), copied into a pooled buffer.
    pub fn input(&mut self, t: &Tensor<T>) -> Result<Var> {
        self.input_slice(t.dims(), t.data())
    }

    /// An input from raw values with dimensions `dims`.
    pub fn input_slice(&mut self, dims: &[usize], data: &[T]) -> Result<Var> {
        let shape = Shape::new(dims)?;
        if shape.numel() != data.len() {
            return Err(mismatch(shape.numel(), data.len()));
        }
        let mut buf = self.take_dirty(data.len())?;
        buf.copy_from_slice(data);
        Ok(self.push(shape, buf, Op::Leaf, false))
    }

    /// An input made of rows `rows` (along the first dimension) of `t`,
    /// gathered into a pooled buffer: a mini-batch without allocating.
    pub fn input_rows(&mut self, t: &Tensor<T>, rows: &[usize]) -> Result<Var> {
        let s = t.shape();
        if s.ndim() == 0 {
            return Err(bad("input_rows needs at least one dimension"));
        }
        let (_, n, width) = s.split_at_axis(0);
        if rows.iter().any(|&r| r >= n) {
            return Err(bad("row index out of range"));
        }
        let so = s.with_axis(0, Some(rows.len()))?;
        let mut buf = self.take_dirty(so.numel())?;
        for (o, &r) in buf.chunks_exact_mut(width.max(1)).zip(rows) {
            o.copy_from_slice(&t.data()[r * width..(r + 1) * width]);
        }
        Ok(self.push(so, buf, Op::Leaf, false))
    }

    /// An input of dimensions `dims` whose value at flat position `i` is
    /// `f(i)`, written straight into a pooled buffer (masks and constants
    /// without allocating).
    pub fn input_fn(&mut self, dims: &[usize], mut f: impl FnMut(usize) -> T) -> Result<Var> {
        let shape = Shape::new(dims)?;
        let mut buf = self.take_dirty(shape.numel())?;
        for (i, v) in buf.iter_mut().enumerate() {
            *v = f(i);
        }
        Ok(self.push(shape, buf, Op::Leaf, false))
    }

    /// A leaf that is not a parameter (dropped by `reset`), with or
    /// without a gradient.
    pub fn leaf(&mut self, t: Tensor<T>, requires_grad: bool) -> Var {
        let (shape, data) = t.into_parts();
        self.push(shape, data, Op::Leaf, requires_grad)
    }

    /// A copy of `a` that gradients do not flow through.
    pub fn detach(&mut self, a: Var) -> Result<Var> {
        let shape = self.shape_of(a)?;
        let mut buf = self.take_dirty(shape.numel())?;
        buf.copy_from_slice(self.data(a.0));
        Ok(self.push(shape, buf, Op::Leaf, false))
    }

    /// Freezes (`false`) or unfreezes a parameter.
    pub fn set_trainable(&mut self, p: Var, on: bool) -> Result<()> {
        if p.0 >= self.n_params {
            return Err(bad("not a parameter"));
        }
        self.nodes[p.0].needs_grad = on;
        Ok(())
    }

    // ----- access --------------------------------------------------------

    /// The value of `v`.
    pub fn value(&self, v: Var) -> Result<&Tensor<T>> {
        Ok(&self.node(v)?.value)
    }

    /// The gradient of `v` (same layout as its value) after `backward`:
    /// kept for leaves (parameters, inputs made with `leaf`), dropped for
    /// intermediate values.
    pub fn grad(&self, v: Var) -> Option<&[T]> {
        self.nodes.get(v.0)?.grad.as_deref()
    }

    /// Whether gradients flow into `v` (it depends on a parameter or a
    /// leaf that requires a gradient).
    pub fn requires_grad(&self, v: Var) -> bool {
        self.nodes.get(v.0).is_some_and(|n| n.needs_grad)
    }

    /// The parameters, in the order they were added.
    pub fn params(&self) -> impl Iterator<Item = Var> {
        (0..self.n_params).map(Var)
    }

    /// The number of parameters.
    pub fn n_params(&self) -> usize {
        self.n_params
    }

    /// A parameter's values (mutable) and gradient, for optimizers.
    pub fn param_mut(&mut self, p: Var) -> Result<(&mut [T], Option<&[T]>)> {
        if p.0 >= self.n_params {
            return Err(bad("not a parameter"));
        }
        let node = &mut self.nodes[p.0];
        Ok((node.value.data_mut(), node.grad.as_deref()))
    }

    /// Whether `p` is a parameter (trainable or frozen).
    pub fn is_param(&self, p: Var) -> bool {
        p.0 < self.n_params
    }

    /// Whether `p` is a parameter whose gradient is kept.
    pub fn is_trainable(&self, p: Var) -> bool {
        p.0 < self.n_params && self.nodes[p.0].needs_grad
    }

    /// Sets every parameter's gradient to zero (keeping the buffers).
    pub fn zero_grad(&mut self) {
        for n in &mut self.nodes[..self.n_params] {
            if let Some(g) = &mut n.grad {
                g.iter_mut().for_each(|v| *v = T::ZERO);
            }
        }
    }

    /// Adds `g` to the gradient of parameter `p`.
    pub(crate) fn add_grad(&mut self, p: Var, g: &[T]) -> Result<()> {
        if !self.is_trainable(p) || g.len() != self.data(p.0).len() {
            return Err(bad("a gradient that is not of this parameter"));
        }
        if let Some(cur) = &mut self.nodes[p.0].grad {
            for (c, v) in cur.iter_mut().zip(g) {
                *c += *v;
            }
            return Ok(());
        }
        let mut buf = self.take_dirty(g.len())?;
        buf.copy_from_slice(g);
        self.nodes[p.0].grad = Some(buf);
        Ok(())
    }

    /// Drops every gradient, parameters' too, keeping the buffers (before
    /// another `backward_with` on the same values).
    pub fn clear_grads(&mut self) {
        for n in &mut self.nodes {
            if let Some(g) = n.grad.take() {
                self.pool.push(g);
            }
        }
    }

    /// Drops every value, parameters included, keeping all buffers.
    fn clear_all(&mut self) {
        self.n_params = 0;
        self.reset();
    }

    /// A leaf from raw values, with a gradient if `requires_grad`.
    fn leaf_slice(&mut self, shape: Shape, data: &[T], requires_grad: bool) -> Result<Var> {
        let mut buf = self.take_dirty(data.len())?;
        buf.copy_from_slice(data);
        Ok(self.push(shape, buf, Op::Leaf, requires_grad))
    }

    /// Drops every value but the parameters, keeping all buffers for
    /// reuse.
    pub fn reset(&mut self) {
        let pool = &mut self.pool;
        for n in self.nodes.drain(self.n_params..) {
            let (_, data) = n.value.into_parts();
            pool.push(data);
            if let Some(g) = n.grad {
                pool.push(g);
            }
        }
        self.links.clear();
        self.ids.clear();
        self.consts.clear();
        self.store.clear();
        if self.budget != usize::MAX {
            self.held = self.count();
        }
    }

    /// The number of values on the tape.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the tape holds nothing.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    // ----- element-wise --------------------------------------------------

    fn unary(&mut self, a: Var, u: Unary<T>) -> Result<Var> {
        let shape = self.shape_of(a)?;
        let mut out = self.take_dirty(shape.numel())?;
        let x = self.data(a.0);
        macro_rules! fwd {
            ($v:expr) => {
                k::map(x, &mut out, move |x| ($v).apply(x))
            };
        }
        each_unary!(u, fwd);
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(shape, out, Op::Unary(u, a.0), ng))
    }

    /// `−a`.
    pub fn neg(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Neg)
    }
    /// `|a|` (gradient 0 at 0).
    pub fn abs(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Abs)
    }
    /// `eᵃ`.
    pub fn exp(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Exp)
    }
    /// `eᵃ − 1`.
    pub fn expm1(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Expm1)
    }
    /// `ln a`.
    pub fn ln(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Ln)
    }
    /// `ln(1 + a)`.
    pub fn ln1p(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Ln1p)
    }
    /// `√a`.
    pub fn sqrt(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Sqrt)
    }
    /// `1/a`.
    pub fn recip(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Recip)
    }
    /// `sin a`.
    pub fn sin(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Sin)
    }
    /// `cos a`.
    pub fn cos(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Cos)
    }
    /// `tanh a`.
    pub fn tanh(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Tanh)
    }
    /// The logistic sigmoid.
    pub fn sigmoid(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Sigmoid)
    }
    /// `max(a, 0)` (gradient 0 at 0).
    pub fn relu(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Relu)
    }
    /// `a` for `a > 0`, else `slope · a`.
    pub fn leaky_relu(&mut self, a: Var, slope: T) -> Result<Var> {
        self.unary(a, Unary::LeakyRelu(slope))
    }
    /// The exact GELU `a Φ(a)`.
    pub fn gelu(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Gelu)
    }
    /// SiLU (swish) `a σ(a)`.
    pub fn silu(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Silu)
    }
    /// `erf a`.
    pub fn erf(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Erf)
    }
    /// `a²`.
    pub fn square(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Square)
    }
    /// `ln(1 + eᵃ)`, without overflow.
    pub fn softplus(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Softplus)
    }
    /// `aᵖ` for a constant `p`.
    pub fn powf(&mut self, a: Var, p: T) -> Result<Var> {
        self.unary(a, Unary::Pow(p))
    }
    /// `c · a`.
    pub fn scale(&mut self, a: Var, c: T) -> Result<Var> {
        self.unary(a, Unary::Scale(c))
    }
    /// `a + c`.
    pub fn shift(&mut self, a: Var, c: T) -> Result<Var> {
        self.unary(a, Unary::Shift(c))
    }
    /// `2ᵃ`.
    pub fn exp2(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Exp2)
    }
    /// `log₂ a`.
    pub fn log2(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Log2)
    }
    /// `ln |Γ(a)|`, `+∞` at zero and the negative integers (PyTorch's
    /// `lgamma`); its gradient is ψ.
    pub fn lgamma(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Lgamma)
    }
    /// ψ(a), the derivative of `ln Γ`: −∞ at +0, NaN at the negative
    /// integers (PyTorch's `digamma`); its gradient is the trigamma
    /// function.
    pub fn digamma(&mut self, a: Var) -> Result<Var> {
        no_dual::<T>()?;
        self.unary(a, Unary::Digamma)
    }
    /// erf⁻¹(a): ±∞ at ±1, NaN outside [−1, 1] (PyTorch's `erfinv`).
    pub fn erfinv(&mut self, a: Var) -> Result<Var> {
        self.unary(a, Unary::Erfinv)
    }

    fn binary(&mut self, a: Var, b: Var, op: Binary) -> Result<Var> {
        let (sa, sb) = (self.shape_of(a)?, self.shape_of(b)?);
        let so = sa.broadcast(&sb)?;
        let mut out = self.take_dirty(so.numel())?;
        let (x, y) = (self.data(a.0), self.data(b.0));
        macro_rules! fwd {
            ($v:expr) => {
                k::broadcast(x, &sa, y, &sb, &mut out, &so, |p, q| ($v).apply(p, q))
            };
        }
        each_binary!(op, fwd);
        let cmp = matches!(op, Binary::Equal | Binary::Less | Binary::Greater);
        let ng = !cmp && (self.nodes[a.0].needs_grad || self.nodes[b.0].needs_grad);
        Ok(self.push(so, out, Op::Binary(op, a.0, b.0), ng))
    }

    /// `a + b`, broadcasting.
    pub fn add(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Add)
    }
    /// `a − b`, broadcasting.
    pub fn sub(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Sub)
    }
    /// `a · b` element-wise, broadcasting.
    pub fn mul(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Mul)
    }
    /// `a / b`, broadcasting.
    pub fn div(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Div)
    }
    /// The larger of `a` and `b` (ties give the gradient to `a`).
    pub fn maximum(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Maximum)
    }
    /// The smaller of `a` and `b` (ties give the gradient to `a`).
    pub fn minimum(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Minimum)
    }
    /// `aᵇ`, broadcasting.
    pub fn pow(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Pow)
    }
    /// The remainder of `a / b` with the sign of `a` (C's `fmod`,
    /// PyTorch's `fmod`), broadcasting; NaN where `b` is 0.
    pub fn fmod(&mut self, a: Var, b: Var) -> Result<Var> {
        no_dual::<T>()?;
        self.binary(a, b, Binary::Fmod)
    }
    /// 1 where `a = b`, else 0 (no gradient), broadcasting.
    pub fn equal(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Equal)
    }
    /// 1 where `a < b`, else 0 (no gradient), broadcasting.
    pub fn less(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Less)
    }
    /// 1 where `a > b`, else 0 (no gradient), broadcasting.
    pub fn greater(&mut self, a: Var, b: Var) -> Result<Var> {
        self.binary(a, b, Binary::Greater)
    }

    // ----- products ------------------------------------------------------

    /// The matrix product over the last two dimensions, broadcasting the
    /// leading (batch) dimensions: `[…, m, k] · […, k, n] → […, m, n]`.
    pub fn matmul(&mut self, a: Var, b: Var) -> Result<Var> {
        let (sa, sb) = (self.shape_of(a)?, self.shape_of(b)?);
        let md = MatMulDims::new(&sa, &sb)?;
        let so = md.out_shape()?;
        let mut out = self.take_dirty(so.numel())?;
        let (m, kk, n) = (md.m, md.k, md.n);
        let nb = md.batch.numel();
        let (da, db) = (self.data(a.0), self.data(b.0));
        if nb == 1 {
            k::gemm(da, db, &mut out, kk, n, false);
        } else {
            crate::ml::par::rows(&mut out, m * n, 2 * m * kk * n, |first, block| {
                for (r, c) in block.chunks_exact_mut((m * n).max(1)).enumerate() {
                    let (oa, ob) = md.offsets(first + r);
                    k::gemm_serial(&da[oa..oa + m * kk], &db[ob..ob + kk * n], c, kk, n, false);
                }
            });
        }
        let ng = self.nodes[a.0].needs_grad || self.nodes[b.0].needs_grad;
        Ok(self.push(so, out, Op::MatMul(a.0, b.0), ng))
    }

    // ----- reductions ----------------------------------------------------

    fn check_axis(&self, a: Var, axis: usize) -> Result<Shape> {
        let s = self.shape_of(a)?;
        if axis >= s.ndim() {
            return Err(bad("axis out of range"));
        }
        Ok(s)
    }

    fn reduce(&mut self, a: Var, axis: usize, keepdim: bool, op: Op<T>) -> Result<Var> {
        let s = self.check_axis(a, axis)?;
        let (outer, n, inner) = s.split_at_axis(axis);
        let so = s.with_axis(axis, keepdim.then_some(1))?;
        let mut out = self.take_dirty(outer * inner)?;
        let x = self.data(a.0);
        match op {
            Op::Sum(..) | Op::Mean(..) => {
                k::sum_axis(x, outer, n, inner, &mut out);
                if matches!(op, Op::Mean(..)) {
                    let inv = T::ONE / T::from_f64(n as f64);
                    out.iter_mut().for_each(|v| *v *= inv);
                }
            }
            Op::Max(..) => k::max_axis(x, n, inner, &mut out),
            _ => {
                // log Σ exp, shifted by the maximum.
                k::max_axis(x, n, inner, &mut out);
                for o in 0..outer {
                    for i in 0..inner {
                        let m = out[o * inner + i];
                        let shift = if m.is_finite() { m } else { T::ZERO };
                        let mut acc = T::ZERO;
                        for j in 0..n {
                            acc += (x[(o * n + j) * inner + i] - shift).exp();
                        }
                        out[o * inner + i] = acc.ln() + shift;
                    }
                }
            }
        }
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(so, out, op, ng))
    }

    /// The sum along `axis` (kept with size 1 when `keepdim`).
    pub fn sum(&mut self, a: Var, axis: usize, keepdim: bool) -> Result<Var> {
        self.reduce(a, axis, keepdim, Op::Sum(a.0, axis))
    }
    /// The mean along `axis`.
    pub fn mean(&mut self, a: Var, axis: usize, keepdim: bool) -> Result<Var> {
        self.reduce(a, axis, keepdim, Op::Mean(a.0, axis))
    }
    /// The maximum along `axis` (the gradient goes to the first maximum).
    pub fn max(&mut self, a: Var, axis: usize, keepdim: bool) -> Result<Var> {
        self.reduce(a, axis, keepdim, Op::Max(a.0, axis))
    }
    /// `ln Σ eᵃ` along `axis`, without overflow.
    pub fn logsumexp(&mut self, a: Var, axis: usize, keepdim: bool) -> Result<Var> {
        self.reduce(a, axis, keepdim, Op::LogSumExp(a.0, axis))
    }

    /// The sum of every element (a scalar).
    pub fn sum_all(&mut self, a: Var) -> Result<Var> {
        self.total(a, false)
    }
    /// The mean of every element (a scalar).
    pub fn mean_all(&mut self, a: Var) -> Result<Var> {
        self.total(a, true)
    }

    fn total(&mut self, a: Var, mean: bool) -> Result<Var> {
        let s = self.shape_of(a)?;
        let mut out = self.take_dirty(1)?;
        let x = self.data(a.0);
        // Fixed blocks summed in order: the same on any thread count.
        const B: usize = 1 << 14;
        let mut acc = T::ZERO;
        for c in x.chunks(B) {
            acc += k::sum(c);
        }
        if mean {
            acc /= T::from_f64(s.numel().max(1) as f64);
        }
        out[0] = acc;
        let ng = self.nodes[a.0].needs_grad;
        let op = if mean {
            Op::MeanAll(a.0)
        } else {
            Op::SumAll(a.0)
        };
        Ok(self.push(Shape::default(), out, op, ng))
    }

    /// Softmax along `axis`.
    pub fn softmax(&mut self, a: Var, axis: usize) -> Result<Var> {
        self.soft(a, axis, false)
    }
    /// Log-softmax along `axis`.
    pub fn log_softmax(&mut self, a: Var, axis: usize) -> Result<Var> {
        self.soft(a, axis, true)
    }

    fn soft(&mut self, a: Var, axis: usize, log: bool) -> Result<Var> {
        let s = self.check_axis(a, axis)?;
        let (_, n, inner) = s.split_at_axis(axis);
        let mut out = self.take_dirty(s.numel())?;
        k::softmax(self.data(a.0), n, inner, &mut out, log);
        let ng = self.nodes[a.0].needs_grad;
        let op = if log {
            Op::LogSoftmax(a.0, axis)
        } else {
            Op::Softmax(a.0, axis)
        };
        Ok(self.push(s, out, op, ng))
    }

    // ----- shapes --------------------------------------------------------

    /// The same values with new dimensions (same count).
    pub fn reshape(&mut self, a: Var, dims: &[usize]) -> Result<Var> {
        let s = self.shape_of(a)?;
        let so = Shape::new(dims)?;
        if so.numel() != s.numel() {
            return Err(mismatch(s.numel(), so.numel()));
        }
        let mut out = self.take_dirty(s.numel())?;
        out.copy_from_slice(self.data(a.0));
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(so, out, Op::Copy(a.0), ng))
    }

    /// Reorders the dimensions: dimension `i` of the result is dimension
    /// `perm[i]` of `a`.
    pub fn permute(&mut self, a: Var, perm: &[usize]) -> Result<Var> {
        let s = self.shape_of(a)?;
        let n = s.ndim();
        if perm.len() != n {
            return Err(mismatch(n, perm.len()));
        }
        let mut seen = [false; MAX_DIMS];
        let mut p = [0; MAX_DIMS];
        let mut dims = [0; MAX_DIMS];
        for (i, &d) in perm.iter().enumerate() {
            if d >= n || seen[d] {
                return Err(bad("perm must be a permutation of the axes"));
            }
            seen[d] = true;
            p[i] = d;
            dims[i] = s.dims()[d];
        }
        let so = Shape::new(&dims[..n])?;
        let mut out = self.take_dirty(s.numel())?;
        k::permute(self.data(a.0), &s, &p[..n], &mut out);
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(so, out, Op::Permute(a.0, p), ng))
    }

    /// Swaps two dimensions.
    pub fn transpose(&mut self, a: Var, d0: usize, d1: usize) -> Result<Var> {
        let n = self.shape_of(a)?.ndim();
        if d0 >= n || d1 >= n {
            return Err(bad("axis out of range"));
        }
        let mut p = [0; MAX_DIMS];
        for (i, v) in p.iter_mut().enumerate().take(n) {
            *v = i;
        }
        p.swap(d0, d1);
        self.permute(a, &p[..n])
    }

    /// `a` broadcast to `dims` (copied).
    pub fn expand(&mut self, a: Var, dims: &[usize]) -> Result<Var> {
        let s = self.shape_of(a)?;
        let so = Shape::new(dims)?;
        if s.broadcast(&so)? != so {
            return Err(bad("cannot expand to a smaller shape"));
        }
        let mut out = self.take_dirty(so.numel())?;
        let one = [T::ZERO];
        k::broadcast(
            self.data(a.0),
            &s,
            &one,
            &Shape::default(),
            &mut out,
            &so,
            |x, _| x,
        );
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(so, out, Op::Expand(a.0), ng))
    }

    /// Elements `start..start + len` along `axis`.
    pub fn narrow(&mut self, a: Var, axis: usize, start: usize, len: usize) -> Result<Var> {
        let s = self.check_axis(a, axis)?;
        let (outer, n, inner) = s.split_at_axis(axis);
        if start.checked_add(len).is_none_or(|e| e > n) {
            return Err(bad("narrow range out of bounds"));
        }
        let so = s.with_axis(axis, Some(len))?;
        let mut out = self.take_dirty(so.numel())?;
        let x = self.data(a.0);
        for o in 0..outer {
            out[o * len * inner..(o + 1) * len * inner]
                .copy_from_slice(&x[(o * n + start) * inner..(o * n + start + len) * inner]);
        }
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(
            so,
            out,
            Op::Narrow {
                a: a.0,
                axis,
                start,
            },
            ng,
        ))
    }

    /// Joins tensors along `axis` (other dimensions must match).
    pub fn cat(&mut self, parts: &[Var], axis: usize) -> Result<Var> {
        let first = *parts.first().ok_or(StatError::EmptyInput)?;
        let s0 = self.check_axis(first, axis)?;
        let mut total = 0usize;
        let mut ng = false;
        for &p in parts {
            let s = self.shape_of(p)?;
            if s.ndim() != s0.ndim()
                || s.dims()
                    .iter()
                    .zip(s0.dims())
                    .enumerate()
                    .any(|(i, (a, b))| i != axis && a != b)
            {
                return Err(bad("cat needs equal shapes off the joined axis"));
            }
            total += s.dims()[axis];
            ng |= self.nodes[p.0].needs_grad;
        }
        let so = s0.with_axis(axis, Some(total))?;
        let (outer, _, inner) = so.split_at_axis(axis);
        let mut out = self.take_dirty(so.numel())?;
        let mut at = 0;
        for &p in parts {
            let len = self.nodes[p.0].value.dims()[axis];
            let x = self.data(p.0);
            for o in 0..outer {
                out[(o * total + at) * inner..(o * total + at + len) * inner]
                    .copy_from_slice(&x[o * len * inner..(o + 1) * len * inner]);
            }
            at += len;
        }
        let links = self.links.len();
        self.links.extend(parts.iter().map(|p| p.0));
        Ok(self.push(
            so,
            out,
            Op::Cat {
                links,
                len: parts.len(),
                axis,
            },
            ng,
        ))
    }

    /// Rows `ids` of `table` (first dimension), as an embedding lookup:
    /// `[v, …] → [ids.len(), …]`.
    pub fn index_select(&mut self, table: Var, ids: &[usize]) -> Result<Var> {
        let s = self.shape_of(table)?;
        if s.ndim() == 0 {
            return Err(bad("index_select needs at least one dimension"));
        }
        let (_, v, row) = s.split_at_axis(0);
        if ids.iter().any(|&i| i >= v) {
            return Err(bad("index out of range"));
        }
        let so = s.with_axis(0, Some(ids.len()))?;
        let mut out = self.take_dirty(so.numel())?;
        let x = self.data(table.0);
        for (o, &i) in out.chunks_exact_mut(row.max(1)).zip(ids) {
            o.copy_from_slice(&x[i * row..(i + 1) * row]);
        }
        let at = self.ids.len();
        self.ids.push(ids.len());
        self.ids.extend_from_slice(ids);
        let ng = self.nodes[table.0].needs_grad;
        Ok(self.push(
            so,
            out,
            Op::IndexSelect {
                table: table.0,
                ids: at,
            },
            ng,
        ))
    }

    /// The mean cross-entropy of `logits` (`[n, classes]`) against class
    /// indices `targets` (fused log-softmax and negative log-likelihood).
    pub fn cross_entropy(&mut self, logits: Var, targets: &[usize]) -> Result<Var> {
        let s = self.shape_of(logits)?;
        let (n, c) = match *s.dims() {
            [n, c] => (n, c),
            _ => return Err(bad("cross_entropy needs [n, classes] logits")),
        };
        if targets.len() != n {
            return Err(mismatch(n, targets.len()));
        }
        if n == 0 {
            return Err(StatError::EmptyInput);
        }
        if targets.iter().any(|&t| t >= c) {
            return Err(bad("target class out of range"));
        }
        let x = self.data(logits.0);
        let mut loss = T::ZERO;
        for (row, &t) in x.chunks_exact(c).zip(targets) {
            let m = row.iter().copied().fold(T::NEG_INFINITY, T::max);
            let shift = if m.is_finite() { m } else { T::ZERO };
            let s: T = row.iter().map(|&v| (v - shift).exp()).sum();
            loss += s.ln() + shift - row[t];
        }
        let mut out = self.take_dirty(1)?;
        out[0] = loss / T::from_f64(n as f64);
        let at = self.ids.len();
        self.ids.push(n);
        self.ids.extend_from_slice(targets);
        let ng = self.nodes[logits.0].needs_grad;
        Ok(self.push(
            Shape::default(),
            out,
            Op::CrossEntropy {
                logits: logits.0,
                ids: at,
            },
            ng,
        ))
    }

    /// Normalizes over the last dimension to mean 0 and variance 1
    /// (biased), with `eps` added to the variance (layer normalization
    /// without the affine part).
    pub fn layer_norm(&mut self, a: Var, eps: T) -> Result<Var> {
        let s = self.shape_of(a)?;
        let d = *s.dims().last().ok_or(bad("layer_norm needs a dimension"))?;
        if d == 0 {
            return Err(StatError::EmptyInput);
        }
        let mut out = self.take_dirty(s.numel())?;
        let x = self.data(a.0);
        let inv_d = T::ONE / T::from_f64(d as f64);
        crate::ml::par::rows(&mut out, d, 8 * d, |first, block| {
            for (r, o) in block.chunks_exact_mut(d).enumerate() {
                let row = &x[(first + r) * d..(first + r + 1) * d];
                let mu = k::sum(row) * inv_d;
                let var = row.iter().map(|&v| (v - mu) * (v - mu)).sum::<T>() * inv_d;
                let inv = T::ONE / (var + eps).sqrt();
                for (y, &v) in o.iter_mut().zip(row) {
                    *y = (v - mu) * inv;
                }
            }
        });
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(s, out, Op::LayerNorm(a.0, eps), ng))
    }

    /// Batch normalization of `x` (`[n, c, …]`) per channel, with scale
    /// `gamma` and shift `beta` (`c` values each, any shape), fused into
    /// one operation. With `fixed = Some((mean, var))` it normalizes by
    /// those (evaluation); otherwise by the batch's own mean and biased
    /// variance (training), which it writes to `batch` (`2c` values:
    /// means, then variances) for running averages.
    pub fn batch_norm(
        &mut self,
        x: Var,
        gamma: Var,
        beta: Var,
        eps: f64,
        fixed: Option<(&[f64], &[f64])>,
        batch: &mut [f64],
    ) -> Result<Var> {
        no_dual::<T>()?;
        let s = self.shape_of(x)?;
        let (n, c) = match *s.dims() {
            [n, c, ..] => (n, c),
            _ => return Err(bad("batch_norm needs [n, c, …]")),
        };
        if self.shape_of(gamma)?.numel() != c || self.shape_of(beta)?.numel() != c {
            return Err(mismatch(c, self.shape_of(gamma)?.numel()));
        }
        if !(eps >= 0.0 && eps.is_finite()) {
            return Err(bad("eps must be finite and >= 0"));
        }
        let sp = s.numel().checked_div(n * c).unwrap_or(0);
        let count = n * sp;
        let train = fixed.is_none();
        if train && count < 2 {
            return Err(StatError::NotEnoughData {
                needed: 2,
                got: count,
            });
        }
        if let Some((m, v)) = fixed {
            if m.len() != c || v.len() != c {
                return Err(mismatch(c, m.len()));
            }
        } else if batch.len() < 2 * c {
            return Err(mismatch(2 * c, batch.len()));
        }
        let at = self.consts.len();
        self.consts.resize(at + 2 * c, T::ZERO);
        {
            let xd = self.nodes[x.0].value.data();
            let stats = &mut self.consts[at..at + 2 * c];
            let (means, invs) = stats.split_at_mut(c);
            match fixed {
                Some((m, v)) => {
                    for ch in 0..c {
                        means[ch] = T::from_f64(m[ch]);
                        invs[ch] = T::from_f64(1.0 / (v[ch] + eps).sqrt());
                    }
                }
                None => {
                    // Per-channel two-pass mean and variance, in f64.
                    let inv_n = 1.0 / count as f64;
                    for ch in 0..c {
                        let mut sum = 0.0;
                        for b in 0..n {
                            let r = (b * c + ch) * sp;
                            sum += xd[r..r + sp].iter().map(|v| v.to_f64()).sum::<f64>();
                        }
                        let mu = sum * inv_n;
                        let mut ss = 0.0;
                        for b in 0..n {
                            let r = (b * c + ch) * sp;
                            ss += xd[r..r + sp]
                                .iter()
                                .map(|v| (v.to_f64() - mu).powi(2))
                                .sum::<f64>();
                        }
                        let var = ss * inv_n;
                        batch[ch] = mu;
                        batch[c + ch] = var;
                        means[ch] = T::from_f64(mu);
                        invs[ch] = T::from_f64(1.0 / (var + eps).sqrt());
                    }
                }
            }
        }
        let mut out = self.take_dirty(s.numel())?;
        {
            let xd = self.nodes[x.0].value.data();
            let (g, b) = (
                self.nodes[gamma.0].value.data(),
                self.nodes[beta.0].value.data(),
            );
            let st = &self.consts[at..at + 2 * c];
            crate::ml::par::rows(&mut out, sp.max(1), 2 * sp, |first, block| {
                for (r, o) in block.chunks_exact_mut(sp.max(1)).enumerate() {
                    let row = first + r;
                    let ch = row % c;
                    let (mu, inv) = (st[ch], st[c + ch]);
                    let (sc, sh) = (g[ch] * inv, b[ch] - g[ch] * inv * mu);
                    for (y, &v) in o.iter_mut().zip(&xd[row * sp..(row + 1) * sp]) {
                        *y = v * sc + sh;
                    }
                }
            });
        }
        let ng = self.nodes[x.0].needs_grad
            || self.nodes[gamma.0].needs_grad
            || self.nodes[beta.0].needs_grad;
        Ok(self.push(
            s,
            out,
            Op::BatchNorm {
                x: x.0,
                gamma: gamma.0,
                beta: beta.0,
                at,
                train,
            },
            ng,
        ))
    }

    // ----- convolution and pooling ---------------------------------------

    /// 2-D convolution (cross-correlation, as PyTorch's `conv2d`) of `x`
    /// (`[n, c, h, w]`) with kernels `w` (`[out, c / groups, kh, kw]`).
    pub fn conv2d(&mut self, x: Var, w: Var, p: Conv2d) -> Result<Var> {
        let (n, c, h, wd) = nchw(&self.shape_of(x)?)?;
        let (o, cw, kh, kw) = nchw(&self.shape_of(w)?)?;
        let gr = p.groups;
        if gr == 0 || c % gr != 0 || o % gr != 0 {
            return Err(bad("groups must divide the input and output channels"));
        }
        let cg = c / gr;
        if cw != cg {
            return Err(mismatch(cg, cw));
        }
        let og = o / gr;
        let g = geom(cg, h, wd, (kh, kw), p.stride, p.padding, p.dilation)?;
        let (ckk, ohw, ghw) = (cg * kh * kw, g.oh * g.ow, cg * h * wd);
        let so = Shape::new(&[n, o, g.oh, g.ow])?;
        let mut out = self.take_dirty(so.numel())?;
        let mut cols = self.take_dirty(ckk * ohw)?;
        let (xd, wdat) = (self.data(x.0), self.data(w.0));
        for b in 0..n {
            for gi in 0..gr {
                let xi = (b * gr + gi) * ghw;
                k::im2col(&xd[xi..xi + ghw], &g, &mut cols);
                let oi = (b * o + gi * og) * ohw;
                k::gemm(
                    &wdat[gi * og * ckk..(gi + 1) * og * ckk],
                    &cols,
                    &mut out[oi..oi + og * ohw],
                    ckk,
                    ohw,
                    false,
                );
            }
        }
        self.give(cols);
        let ng = self.nodes[x.0].needs_grad || self.nodes[w.0].needs_grad;
        Ok(self.push(so, out, Op::Conv2d(x.0, w.0, p), ng))
    }

    /// Transposed 2-D convolution (PyTorch's `conv_transpose2d`, the
    /// adjoint of [`conv2d`](Self::conv2d)) of `x` (`[n, in, h, w]`) with
    /// kernels `w` (`[in, out, kh, kw]`): the output is `(h − 1)·stride −
    /// 2·padding + dilation·(kh − 1) + 1 + extra` high (likewise wide),
    /// `extra` below the stride. Groups must be 1.
    pub fn conv_transpose2d(
        &mut self,
        x: Var,
        w: Var,
        p: Conv2d,
        extra: (usize, usize),
    ) -> Result<Var> {
        let (n, c, h, wd) = nchw(&self.shape_of(x)?)?;
        let (ci, o, kh, kw) = nchw(&self.shape_of(w)?)?;
        if p.groups != 1 {
            return Err(bad("transposed convolution supports one group"));
        }
        if ci != c {
            return Err(mismatch(c, ci));
        }
        if h == 0 || wd == 0 || p.stride.0 == 0 || p.stride.1 == 0 {
            return Err(bad("empty input or zero stride"));
        }
        if extra.0 >= p.stride.0.max(p.dilation.0) || extra.1 >= p.stride.1.max(p.dilation.1) {
            return Err(bad("extra output size must be below the stride"));
        }
        let size = |n: usize, k: usize, s: usize, pd: usize, d: usize, e: usize| -> Result<usize> {
            ((n - 1) * s + d * (k.max(1) - 1) + 1 + e)
                .checked_sub(2 * pd)
                .filter(|&v| v > 0)
                .ok_or(bad("padding larger than the output"))
        };
        let oh = size(h, kh, p.stride.0, p.padding.0, p.dilation.0, extra.0)?;
        let ow = size(wd, kw, p.stride.1, p.padding.1, p.dilation.1, extra.1)?;
        let g = geom(o, oh, ow, (kh, kw), p.stride, p.padding, p.dilation)?;
        if g.oh != h || g.ow != wd {
            return Err(bad("inconsistent transposed convolution geometry"));
        }
        let (okk, hw, ohw) = (o * kh * kw, h * wd, oh * ow);
        let so = Shape::new(&[n, o, oh, ow])?;
        let mut out = self.take(so.numel())?;
        let mut cols = self.take_dirty(okk * hw)?;
        let (xd, wdat) = (self.data(x.0), self.data(w.0));
        for b in 0..n {
            // cols = Wᵀ · x_b, then scattered into the output image.
            k::gemm_tn(
                wdat,
                &xd[b * c * hw..(b + 1) * c * hw],
                &mut cols,
                c,
                okk,
                hw,
                false,
                false,
                &mut [],
            );
            k::col2im(&cols, &g, &mut out[b * o * ohw..(b + 1) * o * ohw]);
        }
        self.give(cols);
        let ng = self.nodes[x.0].needs_grad || self.nodes[w.0].needs_grad;
        Ok(self.push(so, out, Op::ConvT(x.0, w.0, p), ng))
    }

    /// Max pooling over `[n, c, h, w]` (padding never wins).
    pub fn max_pool2d(&mut self, x: Var, p: Pool2d) -> Result<Var> {
        self.pool2d(x, p, true)
    }

    /// Average pooling over `[n, c, h, w]` (padding counts as zeros).
    pub fn avg_pool2d(&mut self, x: Var, p: Pool2d) -> Result<Var> {
        self.pool2d(x, p, false)
    }

    fn pool2d(&mut self, x: Var, p: Pool2d, max: bool) -> Result<Var> {
        let (n, c, h, w) = nchw(&self.shape_of(x)?)?;
        let g = geom(c, h, w, p.kernel, p.stride, p.padding, (1, 1))?;
        let so = Shape::new(&[n, c, g.oh, g.ow])?;
        let mut out = self.take_dirty(so.numel())?;
        let at = self.ids.len();
        if max {
            self.ids.resize(at + so.numel(), usize::MAX);
        }
        let (ids, nodes) = (&mut self.ids, &self.nodes);
        let arg: &mut [usize] = if max { &mut ids[at..] } else { &mut [] };
        k::pool(nodes[x.0].value.data(), n * c, &g, &mut out, arg, max);
        let ng = self.nodes[x.0].needs_grad;
        let op = if max {
            Op::MaxPool(x.0, at)
        } else {
            Op::AvgPool(x.0, p)
        };
        Ok(self.push(so, out, op, ng))
    }

    // ----- backward ------------------------------------------------------

    /// Adds `g` to the gradient of node `i`.
    fn acc(&mut self, i: usize, g: Vec<T>) {
        if !self.nodes[i].needs_grad {
            self.give(g);
            return;
        }
        match &mut self.nodes[i].grad {
            Some(cur) => {
                for (c, v) in cur.iter_mut().zip(&g) {
                    *c += *v;
                }
                self.give(g);
            }
            slot @ None => *slot = Some(g),
        }
    }

    /// Back-propagates from `loss`: adds `∂(Σ loss)/∂v` to the gradient
    /// of every leaf `v` that needs one (`loss` is usually a scalar; for a
    /// larger tensor this is the gradient of its sum).
    pub fn backward(&mut self, loss: Var) -> Result<()> {
        self.backward_seeded(loss, None)
    }

    /// Back-propagates from `y` with gradient `seed` (shaped like `y`):
    /// every leaf's gradient grows by the vector-Jacobian product
    /// `seedᵀ·∂y/∂leaf` (PyTorch's `y.backward(seed)`).
    pub fn backward_with(&mut self, y: Var, seed: &[T]) -> Result<()> {
        self.backward_seeded(y, Some(seed))
    }

    fn backward_seeded(&mut self, loss: Var, seed: Option<&[T]>) -> Result<()> {
        let s = self.shape_of(loss)?;
        if !self.nodes[loss.0].needs_grad {
            return Err(bad("the loss does not depend on anything trainable"));
        }
        if seed.is_some_and(|g| g.len() != s.numel()) {
            return Err(mismatch(s.numel(), seed.map_or(0, <[T]>::len)));
        }
        let mut buf = self.take_dirty(s.numel())?;
        match seed {
            Some(g) => buf.copy_from_slice(g),
            None => buf.iter_mut().for_each(|v| *v = T::ONE),
        }
        self.acc(loss.0, buf);
        for i in (0..=loss.0).rev() {
            if !self.nodes[i].needs_grad || matches!(self.nodes[i].op, Op::Leaf) {
                continue;
            }
            let Some(dy) = self.nodes[i].grad.take() else {
                continue;
            };
            let r = self.back(i, &dy);
            self.give(dy);
            r?;
        }
        Ok(())
    }

    fn ng(&self, i: usize) -> bool {
        self.nodes[i].needs_grad
    }

    fn shape(&self, i: usize) -> Shape {
        self.nodes[i].value.shape()
    }

    /// The gradients of node `i`'s inputs, given its gradient `dy`.
    fn back(&mut self, i: usize, dy: &[T]) -> Result<()> {
        let so = self.shape(i);
        match self.nodes[i].op {
            Op::Leaf => {}
            Op::Unary(u, a) => {
                let mut g = self.take_dirty(dy.len())?;
                // Most derivatives need only x or only y: one stream less.
                let (x, y) = (self.data(a), self.data(i));
                macro_rules! from_y {
                    ($v:expr) => {
                        k::zip_map(y, dy, &mut g, move |y, d| ($v).back(T::ZERO, y, d))
                    };
                }
                macro_rules! from_d {
                    ($v:expr) => {
                        k::map(dy, &mut g, move |d| ($v).back(T::ZERO, T::ZERO, d))
                    };
                }
                macro_rules! from_x {
                    ($v:expr) => {
                        k::zip_map(x, dy, &mut g, move |x, d| ($v).back(x, T::ZERO, d))
                    };
                }
                match u {
                    Unary::Exp
                    | Unary::Expm1
                    | Unary::Sqrt
                    | Unary::Recip
                    | Unary::Tanh
                    | Unary::Sigmoid
                    | Unary::Exp2
                    | Unary::Erfinv => each_unary!(u, from_y),
                    Unary::Neg | Unary::Scale(_) | Unary::Shift(_) => each_unary!(u, from_d),
                    _ => each_unary!(u, from_x),
                }
                self.acc(a, g);
            }
            Op::Binary(op, a, b) => self.back_binary(op, a, b, i, so, dy)?,
            Op::MatMul(a, b) => self.back_matmul(a, b, dy)?,
            Op::Sum(a, axis) | Op::Mean(a, axis) | Op::Max(a, axis) | Op::LogSumExp(a, axis) => {
                let sa = self.shape(a);
                let (outer, n, inner) = sa.split_at_axis(axis);
                let mut g = self.take_dirty(sa.numel())?;
                let (x, y) = (self.data(a), self.data(i));
                let op = self.nodes[i].op;
                let scale = match op {
                    Op::Mean(..) => T::ONE / T::from_f64(n as f64),
                    _ => T::ONE,
                };
                for o in 0..outer {
                    for j in 0..inner {
                        let d = dy[o * inner + j];
                        let yv = y[o * inner + j];
                        let mut first = true;
                        for t in 0..n {
                            let at = (o * n + t) * inner + j;
                            g[at] = match op {
                                Op::Max(..) => {
                                    let hit =
                                        first && (x[at] == yv || (yv.is_nan() && x[at].is_nan()));
                                    if hit {
                                        first = false;
                                        d
                                    } else {
                                        T::ZERO
                                    }
                                }
                                Op::LogSumExp(..) => d * (x[at] - yv).exp(),
                                _ => d * scale,
                            };
                        }
                    }
                }
                self.acc(a, g);
            }
            Op::SumAll(a) | Op::MeanAll(a) => {
                let n = self.shape(a).numel();
                let d = match self.nodes[i].op {
                    Op::MeanAll(_) => dy[0] / T::from_f64(n.max(1) as f64),
                    _ => dy[0],
                };
                let mut g = self.take_dirty(n)?;
                g.iter_mut().for_each(|v| *v = d);
                self.acc(a, g);
            }
            Op::Softmax(a, axis) | Op::LogSoftmax(a, axis) => {
                let log = matches!(self.nodes[i].op, Op::LogSoftmax(..));
                let (outer, n, inner) = so.split_at_axis(axis);
                let mut g = self.take_dirty(so.numel())?;
                let y = self.data(i);
                for o in 0..outer {
                    for j in 0..inner {
                        let at = |t: usize| (o * n + t) * inner + j;
                        if log {
                            let s: T = (0..n).map(|t| dy[at(t)]).sum();
                            for t in 0..n {
                                g[at(t)] = dy[at(t)] - y[at(t)].exp() * s;
                            }
                        } else {
                            let s: T = (0..n).map(|t| dy[at(t)] * y[at(t)]).sum();
                            for t in 0..n {
                                g[at(t)] = y[at(t)] * (dy[at(t)] - s);
                            }
                        }
                    }
                }
                self.acc(a, g);
            }
            Op::Copy(a) => {
                let mut g = self.take_dirty(dy.len())?;
                g.copy_from_slice(dy);
                self.acc(a, g);
            }
            Op::Permute(a, p) => {
                let n = so.ndim();
                let mut inv = [0; MAX_DIMS];
                for (t, &d) in p.iter().enumerate().take(n) {
                    inv[d] = t;
                }
                let mut g = self.take_dirty(dy.len())?;
                k::permute(dy, &so, &inv[..n], &mut g);
                self.acc(a, g);
            }
            Op::Expand(a) => {
                let sa = self.shape(a);
                let mut g = self.take_dirty(sa.numel())?;
                k::reduce_to(dy, &so, &mut g, &sa);
                self.acc(a, g);
            }
            Op::Narrow { a, axis, start } => {
                let sa = self.shape(a);
                let (outer, n, inner) = sa.split_at_axis(axis);
                let len = so.dims()[axis];
                let mut g = self.take(sa.numel())?;
                for o in 0..outer {
                    g[(o * n + start) * inner..(o * n + start + len) * inner]
                        .copy_from_slice(&dy[o * len * inner..(o + 1) * len * inner]);
                }
                self.acc(a, g);
            }
            Op::Cat { links, len, axis } => {
                let (outer, total, inner) = so.split_at_axis(axis);
                let mut at = 0;
                for li in links..links + len {
                    let p = self.links[li];
                    // A stacked part has no `axis`: its length there is 1.
                    let plen = self
                        .shape(p)
                        .numel()
                        .checked_div(outer * inner)
                        .unwrap_or(0);
                    if self.ng(p) {
                        let mut g = self.take_dirty(outer * plen * inner)?;
                        for o in 0..outer {
                            g[o * plen * inner..(o + 1) * plen * inner].copy_from_slice(
                                &dy[(o * total + at) * inner..(o * total + at + plen) * inner],
                            );
                        }
                        self.acc(p, g);
                    }
                    at += plen;
                }
            }
            Op::IndexSelect { table, ids } => {
                let st = self.shape(table);
                let row = st.split_at_axis(0).2;
                let mut g = self.take(st.numel())?;
                let count = self.ids[ids];
                for (r, &t) in self.ids[ids + 1..ids + 1 + count].iter().enumerate() {
                    for (o, &v) in g[t * row..(t + 1) * row].iter_mut().zip(&dy[r * row..]) {
                        *o += v;
                    }
                }
                self.acc(table, g);
            }
            Op::CrossEntropy { logits, ids } => {
                let sl = self.shape(logits);
                let c = sl.dims()[1];
                let n = self.ids[ids];
                let mut g = self.take_dirty(sl.numel())?;
                let scale = dy[0] / T::from_f64(n as f64);
                let x = self.data(logits);
                for (r, (gr, row)) in g.chunks_exact_mut(c).zip(x.chunks_exact(c)).enumerate() {
                    let m = row.iter().copied().fold(T::NEG_INFINITY, T::max);
                    let shift = if m.is_finite() { m } else { T::ZERO };
                    let s: T = row.iter().map(|&v| (v - shift).exp()).sum();
                    for (o, &v) in gr.iter_mut().zip(row) {
                        *o = (v - shift).exp() / s * scale;
                    }
                    let t = self.ids[ids + 1 + r];
                    gr[t] -= scale;
                }
                self.acc(logits, g);
            }
            Op::LayerNorm(a, eps) => {
                let d = *so.dims().last().unwrap_or(&1);
                let mut g = self.take_dirty(so.numel())?;
                let (x, y) = (self.data(a), self.data(i));
                let inv_d = T::ONE / T::from_f64(d as f64);
                crate::ml::par::rows(&mut g, d, 10 * d, |first, block| {
                    for (r, gr) in block.chunks_exact_mut(d).enumerate() {
                        let at = (first + r) * d;
                        let (xr, yr, dr) = (&x[at..at + d], &y[at..at + d], &dy[at..at + d]);
                        let mu = k::sum(xr) * inv_d;
                        let var = xr.iter().map(|&v| (v - mu) * (v - mu)).sum::<T>() * inv_d;
                        let inv = T::ONE / (var + eps).sqrt();
                        let md = k::sum(dr) * inv_d;
                        let mdy = k::dot(dr, yr) * inv_d;
                        for ((o, &dv), &yv) in gr.iter_mut().zip(dr).zip(yr) {
                            *o = inv * (dv - md - yv * mdy);
                        }
                    }
                });
                self.acc(a, g);
            }
            Op::BatchNorm {
                x,
                gamma,
                beta,
                at,
                train,
            } => {
                let sx = self.shape(x);
                let (n, c) = match *sx.dims() {
                    [n, c, ..] => (n, c),
                    _ => return Err(bad("batch_norm needs [n, c, …]")),
                };
                let sp = sx.numel().checked_div(n * c).unwrap_or(0);
                let count = (n * sp) as f64;
                // Per channel: Σdy and Σdy·x̂.
                let mut sums = self.take(2 * c)?;
                {
                    let xd = self.data(x);
                    let st = &self.consts[at..at + 2 * c];
                    for ch in 0..c {
                        let (mu, inv) = (st[ch], st[c + ch]);
                        let (mut sd, mut sdx) = (0.0f64, 0.0f64);
                        for b in 0..n {
                            let r = (b * c + ch) * sp;
                            for (&d, &v) in dy[r..r + sp].iter().zip(&xd[r..r + sp]) {
                                let d = d.to_f64();
                                sd += d;
                                sdx += d * ((v - mu) * inv).to_f64();
                            }
                        }
                        sums[ch] = T::from_f64(sd);
                        sums[c + ch] = T::from_f64(sdx);
                    }
                }
                if self.ng(gamma) {
                    let mut g = self.take_dirty(c)?;
                    g.copy_from_slice(&sums[c..2 * c]);
                    self.acc(gamma, g);
                }
                if self.ng(beta) {
                    let mut g = self.take_dirty(c)?;
                    g.copy_from_slice(&sums[..c]);
                    self.acc(beta, g);
                }
                if self.ng(x) {
                    let mut g = self.take_dirty(sx.numel())?;
                    {
                        let xd = self.data(x);
                        let gm = self.data(gamma);
                        let st = &self.consts[at..at + 2 * c];
                        let inv_n = T::from_f64(1.0 / count);
                        let sums = &sums;
                        crate::ml::par::rows(&mut g, sp.max(1), 4 * sp, |first, block| {
                            for (r, o) in block.chunks_exact_mut(sp.max(1)).enumerate() {
                                let row = first + r;
                                let ch = row % c;
                                let (mu, inv) = (st[ch], st[c + ch]);
                                let gi = gm[ch] * inv;
                                let span = row * sp..(row + 1) * sp;
                                if train {
                                    let (md, mdx) = (sums[ch] * inv_n, sums[c + ch] * inv_n);
                                    for ((o, &d), &v) in
                                        o.iter_mut().zip(&dy[span.clone()]).zip(&xd[span])
                                    {
                                        *o = gi * (d - md - (v - mu) * inv * mdx);
                                    }
                                } else {
                                    for (o, &d) in o.iter_mut().zip(&dy[span]) {
                                        *o = gi * d;
                                    }
                                }
                            }
                        });
                    }
                    self.acc(x, g);
                }
                self.give(sums);
            }
            Op::Conv2d(x, w, p) => self.back_conv(x, w, p, so, dy)?,
            Op::ConvT(x, w, p) => self.back_conv_t(x, w, p, so, dy)?,
            Op::MaxPool(x, at) => {
                let sx = self.shape(x);
                let mut g = self.take(sx.numel())?;
                for (o, &d) in dy.iter().enumerate() {
                    let src = self.ids[at + o];
                    if let Some(v) = g.get_mut(src) {
                        *v += d;
                    }
                }
                self.acc(x, g);
            }
            Op::AvgPool(x, p) => {
                let sx = self.shape(x);
                let (n, c, h, w) = nchw(&sx)?;
                let geo = geom(c, h, w, p.kernel, p.stride, p.padding, (1, 1))?;
                let mut g = self.take(sx.numel())?;
                k::avg_pool_back(dy, n * c, &geo, &mut g);
                self.acc(x, g);
            }
            op => self.back_more(op, i, so, dy)?,
        }
        Ok(())
    }

    fn back_binary(
        &mut self,
        op: Binary,
        a: usize,
        b: usize,
        i: usize,
        so: Shape,
        dy: &[T],
    ) -> Result<()> {
        let (sa, sb) = (self.shape(a), self.shape(b));
        for (side, target, st) in [(0, a, sa), (1, b, sb)] {
            if !self.ng(target) {
                continue;
            }
            // The gradient at the output's shape, then summed down.
            let mut full = self.take_dirty(so.numel())?;
            let mut tmp = self.take_dirty(so.numel())?;
            {
                let (xa, xb, y) = (self.data(a), self.data(b), self.data(i));
                match (op, side) {
                    (Binary::Add, _) | (Binary::Sub, 0) => full.copy_from_slice(dy),
                    (Binary::Sub, _) => k::map(dy, &mut full, |d| -d),
                    (Binary::Mul, 0) => {
                        k::broadcast(dy, &so, xb, &sb, &mut full, &so, |d, v| d * v)
                    }
                    (Binary::Mul, _) => {
                        k::broadcast(dy, &so, xa, &sa, &mut full, &so, |d, v| d * v)
                    }
                    (Binary::Div, 0) => {
                        k::broadcast(dy, &so, xb, &sb, &mut full, &so, |d, v| d / v)
                    }
                    (Binary::Div, _) => {
                        k::zip_map(dy, y, &mut tmp, |d, yv| d * yv);
                        k::broadcast(&tmp, &so, xb, &sb, &mut full, &so, |t, v| -t / v);
                    }
                    (Binary::Maximum | Binary::Minimum, _) => {
                        // Which side won, per output element.
                        k::broadcast(xa, &sa, xb, &sb, &mut tmp, &so, |u, v| {
                            let a_wins = match op {
                                Binary::Maximum => u >= v || u.is_nan(),
                                _ => u <= v || u.is_nan(),
                            };
                            if a_wins == (side == 0) {
                                T::ONE
                            } else {
                                T::ZERO
                            }
                        });
                        k::zip_map(dy, &tmp, &mut full, |d, m| d * m);
                    }
                    (Binary::Pow, 0) => {
                        k::broadcast(xa, &sa, xb, &sb, &mut tmp, &so, |u, v| {
                            v * u.powf(v - T::ONE)
                        });
                        k::zip_map(dy, &tmp, &mut full, |d, m| d * m);
                    }
                    (Binary::Pow, _) => {
                        k::broadcast(xa, &sa, xb, &sb, &mut tmp, &so, |u, _| u.ln());
                        k::zip3_map(dy, y, &tmp, &mut full, |d, yv, l| d * yv * l);
                    }
                    (Binary::Fmod, 0) => full.copy_from_slice(dy),
                    (Binary::Fmod, _) => {
                        // a − trunc(a/b)·b: −trunc(a/b) with respect to b.
                        // The quotient from the exact remainder: u / v itself
                        // can round up to the next whole number.
                        k::broadcast(xa, &sa, xb, &sb, &mut tmp, &so, |u, v| {
                            let (u, v) = (u.to_f64(), v.to_f64());
                            T::from_f64(-((u - u % v) / v).round())
                        });
                        k::zip_map(dy, &tmp, &mut full, |d, m| d * m);
                    }
                    (Binary::Equal | Binary::Less | Binary::Greater, _) => {
                        full.iter_mut().for_each(|v| *v = T::ZERO);
                    }
                }
            }
            self.give(tmp);
            if st == so {
                self.acc(target, full);
            } else {
                let mut g = self.take_dirty(st.numel())?;
                k::reduce_to(&full, &so, &mut g, &st);
                self.give(full);
                self.acc(target, g);
            }
        }
        Ok(())
    }

    fn back_matmul(&mut self, a: usize, b: usize, dy: &[T]) -> Result<()> {
        let (sa, sb) = (self.shape(a), self.shape(b));
        let md = MatMulDims::new(&sa, &sb)?;
        let (m, kk, n) = (md.m, md.k, md.n);
        let nb = md.batch.numel();
        if self.ng(a) {
            // Broadcast batches add into shared blocks of dA.
            let mut g = if nb == 1 || md.full.0 {
                self.take_dirty(sa.numel())?
            } else {
                self.take(sa.numel())?
            };
            let mut sc = self.take_dirty(if nb == 1 {
                k::nt_scratch::<T>(n, kk)
            } else {
                0
            })?;
            let db = self.data(b);
            if nb == 1 {
                k::gemm_nt(dy, db, &mut g, n, kk, false, false, &mut sc);
            } else if md.full.0 {
                // Every batch has its own block of dA: in parallel.
                crate::ml::par::rows(&mut g, m * kk, 2 * m * kk * n, |first, block| {
                    for (r, ga) in block.chunks_exact_mut((m * kk).max(1)).enumerate() {
                        let bi = first + r;
                        let (_, ob) = md.offsets(bi);
                        let dyb = &dy[bi * m * n..(bi + 1) * m * n];
                        k::gemm_nt(dyb, &db[ob..ob + kk * n], ga, n, kk, false, true, &mut []);
                    }
                });
            } else {
                for bi in 0..nb {
                    let (oa, ob) = md.offsets(bi);
                    let dyb = &dy[bi * m * n..(bi + 1) * m * n];
                    let ga = &mut g[oa..oa + m * kk];
                    k::gemm_nt(dyb, &db[ob..ob + kk * n], ga, n, kk, true, false, &mut []);
                }
            }
            self.give(sc);
            self.acc(a, g);
        }
        if self.ng(b) {
            let mut g = if nb == 1 || md.full.1 {
                self.take_dirty(sb.numel())?
            } else {
                self.take(sb.numel())?
            };
            let mut sc = self.take_dirty(if nb == 1 {
                k::tn_scratch::<T>(m, kk, n)
            } else {
                0
            })?;
            let da = self.data(a);
            if nb == 1 {
                k::gemm_tn(da, dy, &mut g, m, kk, n, false, false, &mut sc);
            } else if md.full.1 {
                crate::ml::par::rows(&mut g, kk * n, 2 * m * kk * n, |first, block| {
                    for (r, gb) in block.chunks_exact_mut((kk * n).max(1)).enumerate() {
                        let bi = first + r;
                        let (oa, _) = md.offsets(bi);
                        let dyb = &dy[bi * m * n..(bi + 1) * m * n];
                        k::gemm_tn(
                            &da[oa..oa + m * kk],
                            dyb,
                            gb,
                            m,
                            kk,
                            n,
                            false,
                            true,
                            &mut [],
                        );
                    }
                });
            } else {
                for bi in 0..nb {
                    let (oa, ob) = md.offsets(bi);
                    let dyb = &dy[bi * m * n..(bi + 1) * m * n];
                    let gb = &mut g[ob..ob + kk * n];
                    k::gemm_tn(
                        &da[oa..oa + m * kk],
                        dyb,
                        gb,
                        m,
                        kk,
                        n,
                        true,
                        false,
                        &mut [],
                    );
                }
            }
            self.give(sc);
            self.acc(b, g);
        }
        Ok(())
    }

    fn back_conv(&mut self, x: usize, w: usize, p: Conv2d, so: Shape, dy: &[T]) -> Result<()> {
        let (n, c, h, wd) = nchw(&self.shape(x))?;
        let (o, cg, kh, kw) = nchw(&self.shape(w))?;
        let gr = p.groups.max(1);
        let og = o / gr;
        let g = geom(cg, h, wd, (kh, kw), p.stride, p.padding, p.dilation)?;
        let (ckk, ohw, ghw) = (cg * kh * kw, g.oh * g.ow, cg * h * wd);
        debug_assert_eq!(so.numel(), n * o * ohw);
        debug_assert_eq!(c, cg * gr);
        let mut cols = self.take_dirty(ckk * ohw)?;
        let mut gw = if self.ng(w) {
            Some(self.take(o * ckk)?)
        } else {
            None
        };
        let mut gx = if self.ng(x) {
            Some(self.take(n * c * h * wd)?)
        } else {
            None
        };
        // Both products run as plain row-major GEMMs (register-blocked):
        // dW_g += dY_g · colsᵀ with colsᵀ formed once per image, and
        // dcols = W_gᵀ · dY_g with W_gᵀ formed once per call.
        let mut cols_t = if gw.is_some() {
            self.take_dirty(ckk * ohw)?
        } else {
            Vec::new()
        };
        let mut w_t = if gx.is_some() {
            self.take_dirty(o * ckk)?
        } else {
            Vec::new()
        };
        if gx.is_some() {
            let wd_ = self.nodes[w].value.data();
            for gi in 0..gr {
                let (src, dst) = (
                    &wd_[gi * og * ckk..(gi + 1) * og * ckk],
                    &mut w_t[gi * og * ckk..(gi + 1) * og * ckk],
                );
                for r in 0..og {
                    for q in 0..ckk {
                        dst[q * og + r] = src[r * ckk + q];
                    }
                }
            }
        }
        for b in 0..n {
            for gi in 0..gr {
                let dyb = &dy[(b * o + gi * og) * ohw..(b * o + (gi + 1) * og) * ohw];
                let xi = (b * gr + gi) * ghw;
                let wr = gi * og * ckk..(gi + 1) * og * ckk;
                if let Some(gw) = &mut gw {
                    k::im2col(&self.nodes[x].value.data()[xi..xi + ghw], &g, &mut cols);
                    k::transpose(&cols, ckk, ohw, &mut cols_t);
                    k::gemm(dyb, &cols_t, &mut gw[wr.clone()], ohw, ckk, true);
                }
                if let Some(gx) = &mut gx {
                    k::gemm(&w_t[wr], dyb, &mut cols, og, ohw, false);
                    k::col2im(&cols, &g, &mut gx[xi..xi + ghw]);
                }
            }
        }
        self.give(cols);
        self.give(cols_t);
        self.give(w_t);
        if let Some(gw) = gw {
            self.acc(w, gw);
        }
        if let Some(gx) = gx {
            self.acc(x, gx);
        }
        Ok(())
    }

    fn back_conv_t(&mut self, x: usize, w: usize, p: Conv2d, so: Shape, dy: &[T]) -> Result<()> {
        let (n, c, h, wd) = nchw(&self.shape(x))?;
        let (_, o, kh, kw) = nchw(&self.shape(w))?;
        let (oh, ow) = match *so.dims() {
            [_, _, a, b] => (a, b),
            _ => return Err(bad("transposed convolution output must be 4-D")),
        };
        let g = geom(o, oh, ow, (kh, kw), p.stride, p.padding, p.dilation)?;
        let (okk, hw, ohw) = (o * kh * kw, h * wd, oh * ow);
        let mut cols = self.take_dirty(okk * hw)?;
        let mut gw = if self.ng(w) {
            Some(self.take(c * okk)?)
        } else {
            None
        };
        let mut gx = if self.ng(x) {
            Some(self.take_dirty(n * c * hw)?)
        } else {
            None
        };
        for b in 0..n {
            k::im2col(&dy[b * o * ohw..(b + 1) * o * ohw], &g, &mut cols);
            if let Some(gw) = &mut gw {
                // dW += x_b · colsᵀ.
                k::gemm_nt(
                    &self.nodes[x].value.data()[b * c * hw..(b + 1) * c * hw],
                    &cols,
                    gw,
                    hw,
                    okk,
                    true,
                    false,
                    &mut [],
                );
            }
            if let Some(gx) = &mut gx {
                // dx_b = W · cols.
                k::gemm(
                    self.nodes[w].value.data(),
                    &cols,
                    &mut gx[b * c * hw..(b + 1) * c * hw],
                    okk,
                    hw,
                    false,
                );
            }
        }
        self.give(cols);
        if let Some(gw) = gw {
            self.acc(w, gw);
        }
        if let Some(gx) = gx {
            self.acc(x, gx);
        }
        Ok(())
    }
}

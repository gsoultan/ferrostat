//! Neural networks on the [`tensor`](crate::tensor) tape: layers, losses,
//! optimizers, learning-rate schedules and checkpoints (mimir's `nn`,
//! `nn/loss`, `optim` and `train`; PyTorch's `torch.nn` and `torch.optim`).
//!
//! Layers register their parameters on a [`Tape`] when built, so build
//! every layer before computing anything (or right after
//! [`Tape::reset`]). Each training step then resets the tape, runs the
//! forward pass, calls [`Tape::backward`] and an [`optim::Optimizer`]
//! step; with fixed shapes nothing is allocated after the first step.
//!
//! ```
//! use ferrostat::nn::{optim::Optimizer, Activation, Linear, Module, Sequential};
//! use ferrostat::random::Rng;
//! use ferrostat::tensor::{Tape, Tensor};
//!
//! let mut rng = Rng::seed_from_u64(1);
//! let mut tape = Tape::<f32>::new();
//! let mut net = Sequential::new()
//!     .add(Linear::new(&mut tape, 2, 16, &mut rng).unwrap())
//!     .add(Activation::Tanh)
//!     .add(Linear::new(&mut tape, 16, 2, &mut rng).unwrap());
//! let mut opt = Optimizer::adam(0.05);
//! // XOR.
//! let x = Tensor::from_vec(&[4, 2], vec![0., 0., 0., 1., 1., 0., 1., 1.]).unwrap();
//! let y = [0, 1, 1, 0];
//! for _ in 0..300 {
//!     tape.reset();
//!     let xv = tape.input(&x).unwrap();
//!     let logits = net.forward(&mut tape, xv).unwrap();
//!     let loss = tape.cross_entropy(logits, &y).unwrap();
//!     tape.zero_grad();
//!     tape.backward(loss).unwrap();
//!     opt.step(&mut tape).unwrap();
//! }
//! tape.reset();
//! let xv = tape.input(&x).unwrap();
//! let logits = net.forward(&mut tape, xv).unwrap();
//! let p = tape.value(logits).unwrap().data();
//! let pred: Vec<usize> = p.chunks(2).map(|r| usize::from(r[1] > r[0])).collect();
//! assert_eq!(pred, y);
//! ```

pub mod attention;
pub mod checkpoint;
pub mod layers;
pub mod loss;
pub mod optim;
pub mod rnn;

pub use attention::{MultiheadAttention, TransformerBlock};
pub use layers::{
    Conv1dLayer, Conv3dLayer, ConvTranspose1dLayer, GatConv, GcnConv, Graph, GroupNorm, Lora,
    SageConv, Upsample,
};
pub use rnn::{Cell, Recurrent};

use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::{Conv2d as ConvSpec, Float, Pool2d, Shape, Tape, Tensor, Var};

/// A layer or network.
pub trait Module<T: Float> {
    /// Computes the output for `x`.
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var>;
    /// The parameters it owns, in a fixed order.
    fn params(&self) -> Vec<Var> {
        Vec::new()
    }
    /// Training (dropout on, batch statistics) or evaluation mode.
    fn set_training(&mut self, _on: bool) {}
    /// Calls `f` with everything besides parameters that training changes,
    /// in a fixed order, so that it can be saved and restored. A layer made
    /// of others passes `f` on to them.
    fn states(&mut self, _f: &mut dyn FnMut(LayerState<'_>)) {}
    /// Whether [`forward`](Self::forward) keeps no hold of its result, so
    /// that the next layer may take over its memory.
    #[doc(hidden)]
    fn lets_go(&self) -> bool {
        false
    }
    /// As [`forward`](Self::forward), for an `x` that nobody else uses.
    #[doc(hidden)]
    fn forward_own(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.forward(tape, x)
    }
}

/// Something that a layer keeps besides its parameters and that training
/// changes; see [`Module::states`].
#[derive(Debug)]
#[non_exhaustive]
pub enum LayerState<'a> {
    /// A batch normalization, which has running averages.
    BatchNorm(&'a mut BatchNorm),
    /// A generator of random numbers, for dropout.
    Random(&'a mut Rng),
}

/// `U(−b, b)` values for a new parameter.
pub(crate) fn uniform<T: Float>(dims: &[usize], bound: f64, rng: &mut Rng) -> Result<Tensor<T>> {
    let mut t = Tensor::zeros(dims)?;
    for v in t.data_mut() {
        *v = T::from_f64(bound * (2.0 * rng.next_f64() - 1.0));
    }
    Ok(t)
}

fn check_dim(name: &'static str, v: usize) -> Result<usize> {
    if v == 0 {
        return Err(StatError::InvalidParameter(name));
    }
    Ok(v)
}

/// The last dimension of `x`, which must equal `want`.
pub(crate) fn last_dim<T: Float>(tape: &Tape<T>, x: Var, want: usize) -> Result<Shape> {
    let s = tape.value(x)?.shape();
    match s.dims().last() {
        Some(&d) if d == want => Ok(s),
        Some(&d) => Err(StatError::DimensionMismatch {
            expected: want,
            found: d,
        }),
        None => Err(StatError::InvalidParameter(
            "expected at least one dimension",
        )),
    }
}

/// A fully connected layer `y = x W + b`, with `W` stored `[in, out]`
/// (PyTorch stores `[out, in]`: transpose to load its weights). Inputs
/// may have any leading dimensions.
#[derive(Debug, Clone)]
pub struct Linear {
    /// `[in, out]`.
    pub weight: Var,
    /// `[out]`, if any.
    pub bias: Option<Var>,
    inp: usize,
    out: usize,
}

impl Linear {
    /// A layer with bias, initialized as PyTorch does: every value from
    /// `U(−1/√in, 1/√in)`.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::with_bias(tape, inp, out, true, rng)
    }

    /// A layer with or without bias.
    pub fn with_bias<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        bias: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        check_dim("in must be at least 1", inp)?;
        check_dim("out must be at least 1", out)?;
        let bound = 1.0 / (inp as f64).sqrt();
        let weight = tape.param(uniform(&[inp, out], bound, rng)?)?;
        let bias = if bias {
            Some(tape.param(uniform(&[out], bound, rng)?)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            inp,
            out,
        })
    }
}

impl<T: Float> Module<T> for Linear {
    fn lets_go(&self) -> bool {
        true
    }
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let shape = last_dim(tape, x, self.inp)?;
        let nd = shape.ndim();
        let rows = shape.numel() / self.inp;
        // One 2-D product over all leading dimensions.
        let flat = if nd == 2 {
            x
        } else {
            tape.reshape(x, &[rows, self.inp])?
        };
        let mut y = tape.matmul(flat, self.weight)?;
        if let Some(b) = self.bias {
            y = tape.add_own(y, b)?;
        }
        if nd != 2 {
            let so = shape.with_axis(nd - 1, Some(self.out))?;
            y = tape.reshape_own(y, so.dims())?;
        }
        Ok(y)
    }
    fn params(&self) -> Vec<Var> {
        std::iter::once(self.weight).chain(self.bias).collect()
    }
}

/// A 2-D convolution layer over `[n, c, h, w]` with kernels `[out, c, kh,
/// kw]` and a bias per output channel.
#[derive(Debug, Clone)]
pub struct Conv2dLayer {
    /// `[out, in, kh, kw]`.
    pub weight: Var,
    /// `[out, 1, 1]`, if any.
    pub bias: Option<Var>,
    /// Stride, padding and dilation.
    pub spec: ConvSpec,
}

impl Conv2dLayer {
    /// `inp → out` channels with a `k × k` kernel, stride 1, no padding;
    /// PyTorch's initialization (`U(−1/√fan_in, 1/√fan_in)`).
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        k: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::with_spec(tape, inp, out, (k, k), ConvSpec::default(), true, rng)
    }

    /// Full control: kernel size, stride/padding/dilation and bias.
    pub fn with_spec<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        kernel: (usize, usize),
        spec: ConvSpec,
        bias: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        check_dim("channels must be at least 1", inp)?;
        check_dim("channels must be at least 1", out)?;
        let groups = spec.groups;
        if groups == 0 || !inp.is_multiple_of(groups) || !out.is_multiple_of(groups) {
            return Err(StatError::InvalidParameter(
                "groups must divide both channel counts",
            ));
        }
        let fan = inp / groups * kernel.0 * kernel.1;
        check_dim("kernel must be at least 1", fan)?;
        let bound = 1.0 / (fan as f64).sqrt();
        let weight = tape.param(uniform(
            &[out, inp / groups, kernel.0, kernel.1],
            bound,
            rng,
        )?)?;
        let bias = if bias {
            Some(tape.param(uniform(&[out, 1, 1], bound, rng)?)?)
        } else {
            None
        };
        Ok(Self { weight, bias, spec })
    }
}

impl<T: Float> Module<T> for Conv2dLayer {
    fn lets_go(&self) -> bool {
        true
    }
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let y = tape.conv2d(x, self.weight, self.spec)?;
        match self.bias {
            Some(b) => tape.add_own(y, b),
            None => Ok(y),
        }
    }
    fn params(&self) -> Vec<Var> {
        std::iter::once(self.weight).chain(self.bias).collect()
    }
}

/// A transposed 2-D convolution layer (`ConvTranspose2d`) over `[n, c, h,
/// w]` with kernels `[in, out, kh, kw]` and a bias per output channel:
/// upsampling with learned filters.
#[derive(Debug, Clone)]
pub struct ConvTranspose2dLayer {
    /// `[in, out, kh, kw]`.
    pub weight: Var,
    /// `[out, 1, 1]`, if any.
    pub bias: Option<Var>,
    /// Stride, padding and dilation (one group).
    pub spec: ConvSpec,
    /// Extra output rows and columns (below the stride).
    pub extra: (usize, usize),
}

impl ConvTranspose2dLayer {
    /// `inp → out` channels with a `k × k` kernel and stride `stride`
    /// (`k = stride = 2` doubles the size); PyTorch's initialization.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        k: usize,
        stride: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        check_dim("channels must be at least 1", inp)?;
        check_dim("channels must be at least 1", out)?;
        check_dim("kernel must be at least 1", k)?;
        // PyTorch's fan-in for a transposed kernel is out · k · k.
        let bound = 1.0 / ((out * k * k) as f64).sqrt();
        Ok(Self {
            weight: tape.param(uniform(&[inp, out, k, k], bound, rng)?)?,
            bias: Some(tape.param(uniform(&[out, 1, 1], bound, rng)?)?),
            spec: ConvSpec::new(stride, 0),
            extra: (0, 0),
        })
    }
}

impl<T: Float> Module<T> for ConvTranspose2dLayer {
    fn lets_go(&self) -> bool {
        true
    }
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let y = tape.conv_transpose2d(x, self.weight, self.spec, self.extra)?;
        match self.bias {
            Some(b) => tape.add_own(y, b),
            None => Ok(y),
        }
    }
    fn params(&self) -> Vec<Var> {
        std::iter::once(self.weight).chain(self.bias).collect()
    }
}

/// A lookup table of `num` vectors of size `dim`, initialized `N(0, 1)`.
/// Its input is not a tensor but the indices: see
/// [`Embedding::lookup`].
#[derive(Debug, Clone)]
pub struct Embedding {
    /// `[num, dim]`.
    pub weight: Var,
}

impl Embedding {
    /// A table of `num` rows of `dim`.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        num: usize,
        dim: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        check_dim("num must be at least 1", num)?;
        check_dim("dim must be at least 1", dim)?;
        Ok(Self {
            weight: tape.param(Tensor::randn(&[num, dim], rng)?)?,
        })
    }

    /// The rows for `ids`, shaped `[ids.len(), dim]` (reshape for
    /// batches).
    pub fn lookup<T: Float>(&self, tape: &mut Tape<T>, ids: &[usize]) -> Result<Var> {
        tape.index_select(self.weight, ids)
    }
}

/// Layer normalization over the last dimension with a learned scale and
/// shift (PyTorch's `LayerNorm`, eps 1e-5).
#[derive(Debug, Clone)]
pub struct LayerNorm {
    /// Scale, `[dim]`, initially 1.
    pub gamma: Var,
    /// Shift, `[dim]`, initially 0.
    pub beta: Var,
    dim: usize,
    eps: f64,
}

impl LayerNorm {
    /// Over a last dimension of `dim`.
    pub fn new<T: Float>(tape: &mut Tape<T>, dim: usize) -> Result<Self> {
        check_dim("dim must be at least 1", dim)?;
        Ok(Self {
            gamma: tape.param(Tensor::ones(&[dim])?)?,
            beta: tape.param(Tensor::zeros(&[dim])?)?,
            dim,
            eps: 1e-5,
        })
    }

    /// Sets the epsilon added to the variance.
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }
}

impl<T: Float> Module<T> for LayerNorm {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        last_dim(tape, x, self.dim)?;
        let n = tape.layer_norm(x, T::from_f64(self.eps))?;
        let s = tape.mul(n, self.gamma)?;
        tape.add(s, self.beta)
    }
    fn params(&self) -> Vec<Var> {
        vec![self.gamma, self.beta]
    }
}

/// Root-mean-square normalization over the last dimension with a learned
/// scale (as in Llama): `x / √(mean(x²) + eps) · γ`.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    /// Scale, `[dim]`, initially 1.
    pub gamma: Var,
    dim: usize,
    eps: f64,
}

impl RmsNorm {
    /// Over a last dimension of `dim`, eps 1e-6.
    pub fn new<T: Float>(tape: &mut Tape<T>, dim: usize) -> Result<Self> {
        check_dim("dim must be at least 1", dim)?;
        Ok(Self {
            gamma: tape.param(Tensor::ones(&[dim])?)?,
            dim,
            eps: 1e-6,
        })
    }
}

impl<T: Float> Module<T> for RmsNorm {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let nd = last_dim(tape, x, self.dim)?.ndim();
        let sq = tape.square(x)?;
        let ms = tape.mean(sq, nd - 1, true)?;
        let ms = tape.shift(ms, T::from_f64(self.eps))?;
        let r = tape.sqrt(ms)?;
        let n = tape.div(x, r)?;
        tape.mul(n, self.gamma)
    }
    fn params(&self) -> Vec<Var> {
        vec![self.gamma]
    }
}

/// Batch normalization over `[n, c]` or `[n, c, h, w]` (per channel):
/// batch statistics while training, running averages (momentum 0.1, the
/// variance unbiased) when evaluating, as PyTorch's `BatchNorm1d/2d`.
#[derive(Debug, Clone)]
pub struct BatchNorm {
    /// Scale, `[c]`-shaped for broadcasting, initially 1.
    pub gamma: Var,
    /// Shift, initially 0.
    pub beta: Var,
    running_mean: Vec<f64>,
    running_var: Vec<f64>,
    batch: Vec<f64>,
    c: usize,
    spatial: bool,
    eps: f64,
    momentum: f64,
    training: bool,
}

impl BatchNorm {
    /// For `[n, c]` inputs.
    pub fn new_1d<T: Float>(tape: &mut Tape<T>, c: usize) -> Result<Self> {
        Self::make(tape, c, false)
    }

    /// For `[n, c, h, w]` inputs.
    pub fn new_2d<T: Float>(tape: &mut Tape<T>, c: usize) -> Result<Self> {
        Self::make(tape, c, true)
    }

    fn make<T: Float>(tape: &mut Tape<T>, c: usize, spatial: bool) -> Result<Self> {
        check_dim("channels must be at least 1", c)?;
        let dims: &[usize] = if spatial { &[c, 1, 1] } else { &[c] };
        Ok(Self {
            gamma: tape.param(Tensor::ones(dims)?)?,
            beta: tape.param(Tensor::zeros(dims)?)?,
            running_mean: vec![0.0; c],
            running_var: vec![1.0; c],
            batch: vec![0.0; 2 * c],
            c,
            spatial,
            eps: 1e-5,
            momentum: 0.1,
            training: true,
        })
    }

    /// The running mean and (unbiased) variance per channel.
    pub fn running(&self) -> (&[f64], &[f64]) {
        (&self.running_mean, &self.running_var)
    }

    /// The running mean and variance per channel, to set them.
    pub fn running_mut(&mut self) -> (&mut [f64], &mut [f64]) {
        (&mut self.running_mean, &mut self.running_var)
    }

    /// The share of each batch in the running averages, 0.1 if not set.
    pub fn momentum(&self) -> f64 {
        self.momentum
    }

    /// Sets the share of each batch in the running averages. With `1/k` for
    /// the `k`-th batch they become plain averages.
    pub fn set_momentum(&mut self, momentum: f64) {
        self.momentum = momentum;
    }
}

impl<T: Float> Module<T> for BatchNorm {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let shape = tape.value(x)?.shape();
        let dims = shape.dims();
        let ok = if self.spatial {
            dims.len() == 4 && dims[1] == self.c
        } else {
            dims.len() == 2 && dims[1] == self.c
        };
        if !ok {
            return Err(StatError::InvalidParameter(
                "batch norm needs [n, c] (1d) or [n, c, h, w] (2d) with its channel count",
            ));
        }
        let count: usize = dims[0] * dims.get(2..).map_or(1, |r| r.iter().product());
        if !self.training {
            let fixed = Some((&self.running_mean[..], &self.running_var[..]));
            return tape.batch_norm(x, self.gamma, self.beta, self.eps, fixed, &mut []);
        }
        let y = tape.batch_norm(x, self.gamma, self.beta, self.eps, None, &mut self.batch)?;
        // Running statistics (the variance unbiased), outside the graph.
        let unbias = count as f64 / (count - 1) as f64;
        let mo = self.momentum;
        let (bm, bv) = self.batch.split_at(self.c);
        for (((rm, rv), &m), &v) in self
            .running_mean
            .iter_mut()
            .zip(&mut self.running_var)
            .zip(bm)
            .zip(bv)
        {
            *rm = (1.0 - mo) * *rm + mo * m;
            *rv = (1.0 - mo) * *rv + mo * v * unbias;
        }
        Ok(y)
    }
    fn params(&self) -> Vec<Var> {
        vec![self.gamma, self.beta]
    }
    fn set_training(&mut self, on: bool) {
        self.training = on;
    }
    fn states(&mut self, f: &mut dyn FnMut(LayerState<'_>)) {
        f(LayerState::BatchNorm(self));
    }
}

/// Inverted dropout: while training, zeroes each value with probability
/// `p` and scales the rest by `1/(1 − p)`; the identity when evaluating.
#[derive(Debug, Clone)]
pub struct Dropout {
    p: f64,
    rng: Rng,
    training: bool,
}

impl Dropout {
    /// Dropout with probability `p` in `[0, 1)`, its masks drawn from
    /// `seed`.
    pub fn new(p: f64, seed: u64) -> Result<Self> {
        if !(0.0..1.0).contains(&p) {
            return Err(StatError::InvalidParameter("dropout p must be in [0, 1)"));
        }
        Ok(Self {
            p,
            rng: Rng::seed_from_u64(seed),
            training: true,
        })
    }
}

impl<T: Float> Module<T> for Dropout {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        if !self.training || self.p == 0.0 {
            return Ok(x);
        }
        let shape = tape.value(x)?.shape();
        let keep = T::from_f64(1.0 / (1.0 - self.p));
        let (p, rng) = (self.p, &mut self.rng);
        let mv = tape.input_fn(shape.dims(), |_| {
            if rng.next_f64() < p {
                T::ZERO
            } else {
                keep
            }
        })?;
        tape.mul(x, mv)
    }
    fn set_training(&mut self, on: bool) {
        self.training = on;
    }
    fn states(&mut self, f: &mut dyn FnMut(LayerState<'_>)) {
        f(LayerState::Random(&mut self.rng));
    }
}

/// An activation function as a layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `max(x, 0)`.
    Relu,
    /// `min(max(x, 0), 6)` (MobileNet).
    Relu6,
    /// `x` or `slope · x` below 0.
    LeakyRelu(f64),
    /// Exact GELU.
    Gelu,
    /// `x σ(x)`.
    Silu,
    /// `tanh x`.
    Tanh,
    /// `σ(x)`.
    Sigmoid,
    /// `ln(1 + eˣ)`.
    Softplus,
    /// Softmax over the last dimension.
    Softmax,
    /// Log-softmax over the last dimension.
    LogSoftmax,
    /// `[n, …] → [n, rest]`.
    Flatten,
    /// Max pooling over `[n, c, h, w]`.
    MaxPool(Pool2d),
    /// Average pooling over `[n, c, h, w]`.
    AvgPool(Pool2d),
    /// The mean over the spatial dimensions: `[n, c, h, w] → [n, c]`.
    GlobalAvgPool,
}

impl<T: Float> Module<T> for Activation {
    fn lets_go(&self) -> bool {
        true
    }
    fn forward_own(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        match *self {
            Activation::Relu => tape.relu_own(x),
            Activation::Tanh => tape.tanh_own(x),
            Activation::Sigmoid => tape.sigmoid_own(x),
            Activation::Flatten => {
                let [n, rest] = flat(tape.value(x)?.shape())?;
                tape.reshape_own(x, &[n, rest])
            }
            _ => self.forward(tape, x),
        }
    }
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let last = || -> Result<usize> {
            let n = tape.value(x)?.dims().len();
            n.checked_sub(1).ok_or(StatError::InvalidParameter(
                "expected at least one dimension",
            ))
        };
        match *self {
            Activation::Relu => tape.relu(x),
            Activation::Relu6 => {
                let r = tape.relu(x)?;
                let six = tape.input_fn(&[], |_| T::from_f64(6.0))?;
                tape.minimum(r, six)
            }
            Activation::LeakyRelu(s) => tape.leaky_relu(x, T::from_f64(s)),
            Activation::Gelu => tape.gelu(x),
            Activation::Silu => tape.silu(x),
            Activation::Tanh => tape.tanh(x),
            Activation::Sigmoid => tape.sigmoid(x),
            Activation::Softplus => tape.softplus(x),
            Activation::Softmax => {
                let a = last()?;
                tape.softmax(x, a)
            }
            Activation::LogSoftmax => {
                let a = last()?;
                tape.log_softmax(x, a)
            }
            Activation::Flatten => {
                let [n, rest] = flat(tape.value(x)?.shape())?;
                tape.reshape(x, &[n, rest])
            }
            Activation::MaxPool(p) => tape.max_pool2d(x, p),
            Activation::AvgPool(p) => tape.avg_pool2d(x, p),
            Activation::GlobalAvgPool => {
                let m = tape.mean(x, 3, false)?;
                tape.mean(m, 2, false)
            }
        }
    }
}

/// The sizes of `[n, …]` as `[n, rest]`.
fn flat(s: Shape) -> Result<[usize; 2]> {
    let n = *s
        .dims()
        .first()
        .ok_or(StatError::InvalidParameter("nothing to flatten"))?;
    Ok([n, s.numel().checked_div(n).unwrap_or(0)])
}

/// Layers applied in order.
pub struct Sequential<T: Float> {
    layers: Vec<Box<dyn Module<T> + Send>>,
}

impl<T: Float> Default for Sequential<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Float> std::fmt::Debug for Sequential<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sequential({} layers)", self.layers.len())
    }
}

impl<T: Float> Sequential<T> {
    /// No layers.
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Appends a layer.
    #[allow(clippy::should_implement_trait)]
    pub fn add(mut self, layer: impl Module<T> + Send + 'static) -> Self {
        self.layers.push(Box::new(layer));
        self
    }

    fn run(&mut self, tape: &mut Tape<T>, mut x: Var, mut own: bool) -> Result<Var> {
        for l in &mut self.layers {
            x = if own {
                l.forward_own(tape, x)?
            } else {
                l.forward(tape, x)?
            };
            own = l.lets_go();
        }
        Ok(x)
    }

    /// The number of layers.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether there are no layers.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl<T: Float> Module<T> for Sequential<T> {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.run(tape, x, false)
    }
    fn lets_go(&self) -> bool {
        self.layers.last().is_some_and(|l| l.lets_go())
    }
    fn forward_own(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.run(tape, x, true)
    }
    fn params(&self) -> Vec<Var> {
        self.layers.iter().flat_map(|l| l.params()).collect()
    }
    fn set_training(&mut self, on: bool) {
        for l in &mut self.layers {
            l.set_training(on);
        }
    }
    fn states(&mut self, f: &mut dyn FnMut(LayerState<'_>)) {
        for l in &mut self.layers {
            l.states(f);
        }
    }
}

/// A random order of `0..n` for one epoch of mini-batches (take
/// `chunks(batch)` of it and pass each to [`Tape::input_rows`]).
pub fn shuffled(n: usize, rng: &mut Rng) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut v);
    v
}

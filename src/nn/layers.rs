//! More layers (mimir parity): 1-D and 3-D convolutions, the transposed
//! 1-D convolution, group normalization, nearest upsampling, LoRA on a
//! linear layer, and the graph layers GCN, GraphSAGE and GAT (PyTorch
//! Geometric's `GCNConv`, `SAGEConv` and `GATConv`) over a [`Graph`].

use super::{check_dim, last_dim, uniform, Linear, Module};
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::{Conv1d, Conv3d, Float, Tape, Tensor, Var};

fn bad(msg: &'static str) -> StatError {
    StatError::InvalidParameter(msg)
}

/// A 1-D convolution layer over `[n, c, l]` with kernels `[out, c/groups,
/// k]` and a bias per output channel.
#[derive(Debug, Clone)]
pub struct Conv1dLayer {
    /// `[out, in/groups, k]`.
    pub weight: Var,
    /// `[out, 1]`, if any.
    pub bias: Option<Var>,
    /// Stride, padding, dilation and groups.
    pub spec: Conv1d,
}

impl Conv1dLayer {
    /// `inp → out` channels with a kernel of `k`, stride 1, no padding;
    /// PyTorch's initialization (`U(−1/√fan_in, 1/√fan_in)`).
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        k: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::with_spec(tape, inp, out, k, Conv1d::default(), true, rng)
    }

    /// Full control: kernel size, settings and bias.
    pub fn with_spec<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        k: usize,
        spec: Conv1d,
        bias: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        let fan = conv_fan(inp, out, spec.groups, k)?;
        let bound = 1.0 / (fan as f64).sqrt();
        let weight = tape.param(uniform(&[out, inp / spec.groups, k], bound, rng)?)?;
        let bias = if bias {
            Some(tape.param(uniform(&[out, 1], bound, rng)?)?)
        } else {
            None
        };
        Ok(Self { weight, bias, spec })
    }
}

/// Checks channel counts and groups; returns the fan-in.
fn conv_fan(inp: usize, out: usize, groups: usize, kernel: usize) -> Result<usize> {
    check_dim("channels must be at least 1", inp)?;
    check_dim("channels must be at least 1", out)?;
    if groups == 0 || !inp.is_multiple_of(groups) || !out.is_multiple_of(groups) {
        return Err(bad("groups must divide both channel counts"));
    }
    check_dim("kernel must be at least 1", inp / groups * kernel)
}

impl<T: Float> Module<T> for Conv1dLayer {
    fn lets_go(&self) -> bool {
        true
    }
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let y = tape.conv1d(x, self.weight, self.spec)?;
        match self.bias {
            Some(b) => tape.add_own(y, b),
            None => Ok(y),
        }
    }
    fn params(&self) -> Vec<Var> {
        std::iter::once(self.weight).chain(self.bias).collect()
    }
}

/// A transposed 1-D convolution layer over `[n, c, l]` with kernels `[in,
/// out, k]` and a bias per output channel.
#[derive(Debug, Clone)]
pub struct ConvTranspose1dLayer {
    /// `[in, out, k]`.
    pub weight: Var,
    /// `[out, 1]`, if any.
    pub bias: Option<Var>,
    /// Stride, padding and dilation (one group).
    pub spec: Conv1d,
    /// Extra output positions (below the stride).
    pub extra: usize,
}

impl ConvTranspose1dLayer {
    /// `inp → out` channels with a kernel of `k` and stride `stride`;
    /// PyTorch's initialization.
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
        let bound = 1.0 / ((out * k) as f64).sqrt();
        Ok(Self {
            weight: tape.param(uniform(&[inp, out, k], bound, rng)?)?,
            bias: Some(tape.param(uniform(&[out, 1], bound, rng)?)?),
            spec: Conv1d::new(stride, 0),
            extra: 0,
        })
    }
}

impl<T: Float> Module<T> for ConvTranspose1dLayer {
    fn lets_go(&self) -> bool {
        true
    }
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let y = tape.conv_transpose1d(x, self.weight, self.spec, self.extra)?;
        match self.bias {
            Some(b) => tape.add_own(y, b),
            None => Ok(y),
        }
    }
    fn params(&self) -> Vec<Var> {
        std::iter::once(self.weight).chain(self.bias).collect()
    }
}

/// A 3-D convolution layer over `[n, c, d, h, w]` with kernels `[out,
/// c/groups, kd, kh, kw]` and a bias per output channel.
#[derive(Debug, Clone)]
pub struct Conv3dLayer {
    /// `[out, in/groups, kd, kh, kw]`.
    pub weight: Var,
    /// `[out, 1, 1, 1]`, if any.
    pub bias: Option<Var>,
    /// Stride, padding, dilation and groups.
    pub spec: Conv3d,
}

impl Conv3dLayer {
    /// `inp → out` channels with a `k × k × k` kernel, stride 1, no
    /// padding; PyTorch's initialization.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        k: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::with_spec(tape, inp, out, (k, k, k), Conv3d::default(), true, rng)
    }

    /// Full control: kernel size, settings and bias.
    pub fn with_spec<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        kernel: (usize, usize, usize),
        spec: Conv3d,
        bias: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        let fan = conv_fan(inp, out, spec.groups, kernel.0 * kernel.1 * kernel.2)?;
        let bound = 1.0 / (fan as f64).sqrt();
        let weight = tape.param(uniform(
            &[out, inp / spec.groups, kernel.0, kernel.1, kernel.2],
            bound,
            rng,
        )?)?;
        let bias = if bias {
            Some(tape.param(uniform(&[out, 1, 1, 1], bound, rng)?)?)
        } else {
            None
        };
        Ok(Self { weight, bias, spec })
    }
}

impl<T: Float> Module<T> for Conv3dLayer {
    fn lets_go(&self) -> bool {
        true
    }
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let y = tape.conv3d(x, self.weight, self.spec)?;
        match self.bias {
            Some(b) => tape.add_own(y, b),
            None => Ok(y),
        }
    }
    fn params(&self) -> Vec<Var> {
        std::iter::once(self.weight).chain(self.bias).collect()
    }
}

/// Group normalization over `[n, c, …]` (PyTorch's `GroupNorm`): the
/// channels split into groups, each example's group normalized to mean 0
/// and variance 1 (biased) over its channels and positions, then scaled
/// and shifted per channel. One group is layer norm over channels and
/// positions; `c` groups is instance norm.
#[derive(Debug, Clone)]
pub struct GroupNorm {
    /// The number of groups.
    pub groups: usize,
    /// `[c]` scale, if affine.
    pub weight: Option<Var>,
    /// `[c]` shift, if affine.
    pub bias: Option<Var>,
    /// Added to the variance.
    pub eps: f64,
    channels: usize,
}

impl GroupNorm {
    /// `groups` groups of `channels` channels, scale 1, shift 0, eps 1e−5.
    pub fn new<T: Float>(tape: &mut Tape<T>, groups: usize, channels: usize) -> Result<Self> {
        check_dim("groups must be at least 1", groups)?;
        if !channels.is_multiple_of(groups) || channels == 0 {
            return Err(bad("groups must divide the channels"));
        }
        let weight = Some(tape.param(Tensor::from_vec(&[channels], vec![T::ONE; channels])?)?);
        let bias = Some(tape.param(Tensor::zeros(&[channels])?)?);
        Ok(Self {
            groups,
            weight,
            bias,
            eps: 1e-5,
            channels,
        })
    }
}

impl<T: Float> Module<T> for GroupNorm {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let s = tape.value(x)?.shape();
        let d = s.dims();
        if d.len() < 2 || d[1] != self.channels {
            return Err(bad("group norm input must be [n, channels, …]"));
        }
        let n = d[0];
        let rest = s.numel().checked_div(n * self.groups).unwrap_or(0);
        let xr = tape.reshape(x, &[n, self.groups, rest])?;
        let m = tape.mean(xr, 2, true)?;
        let dv = tape.sub(xr, m)?;
        let sq = tape.mul(dv, dv)?;
        let v = tape.mean(sq, 2, true)?;
        let v = tape.shift(v, T::from_f64(self.eps))?;
        let sd = tape.sqrt(v)?;
        let y = tape.div(dv, sd)?;
        let mut y = tape.reshape(y, d)?;
        // Per-channel affine, broadcast as [c, 1, …].
        let mut cd = [1usize; 6];
        cd[0] = self.channels;
        let cd = &cd[..d.len() - 1];
        if let Some(w) = self.weight {
            let w = tape.reshape(w, cd)?;
            y = tape.mul(y, w)?;
        }
        if let Some(b) = self.bias {
            let b = tape.reshape(b, cd)?;
            y = tape.add(y, b)?;
        }
        Ok(y)
    }
    fn params(&self) -> Vec<Var> {
        self.weight.into_iter().chain(self.bias).collect()
    }
}

/// Nearest-neighbour upsampling of `[n, c, h, w]` by a whole `factor`
/// along both spatial dimensions (PyTorch's `Upsample(mode = "nearest")`).
#[derive(Debug, Clone, Copy)]
pub struct Upsample {
    /// The scale factor, at least 1.
    pub factor: usize,
}

impl<T: Float> Module<T> for Upsample {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let s = tape.value(x)?.shape();
        let [n, c, h, w] = *s.dims() else {
            return Err(bad("upsample input must be [n, c, h, w]"));
        };
        let f = check_dim("upsample factor must be at least 1", self.factor)?;
        if f == 1 {
            return Ok(x);
        }
        let r = tape.reshape(x, &[n, c, h, 1, w, 1])?;
        let z = tape.input_fn(&[1, 1, 1, f, 1, f], |_| T::ZERO)?;
        let e = tape.add(r, z)?;
        tape.reshape(e, &[n, c, h * f, w * f])
    }
}

/// LoRA on a linear layer (Hu et al.; mimir's and PEFT's `LoRA`): the
/// base layer frozen, plus a trainable low-rank update `x·A·B·(α/r)`, `A`
/// `[in, r]` drawn as PEFT does and `B` `[r, out]` zero, so training starts
/// from the base model.
#[derive(Debug, Clone)]
pub struct Lora {
    /// The frozen layer.
    pub base: Linear,
    /// `[in, r]`.
    pub a: Var,
    /// `[r, out]`.
    pub b: Var,
    /// `α / r`.
    pub scale: f64,
    inp: usize,
    out: usize,
}

impl Lora {
    /// Wraps `base` (its parameters frozen) with a rank-`rank` update
    /// scaled by `alpha / rank`.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        base: Linear,
        rank: usize,
        alpha: f64,
        rng: &mut Rng,
    ) -> Result<Self> {
        check_dim("rank must be at least 1", rank)?;
        let (inp, out) = {
            let w = tape.value(base.weight)?;
            (w.dims()[0], w.dims()[1])
        };
        tape.set_trainable(base.weight, false)?;
        if let Some(b) = base.bias {
            tape.set_trainable(b, false)?;
        }
        // PEFT: A from kaiming_uniform(a = √5), bound 1/√in.
        let a = tape.param(uniform(&[inp, rank], 1.0 / (inp as f64).sqrt(), rng)?)?;
        let b = tape.param(Tensor::zeros(&[rank, out])?)?;
        Ok(Self {
            base,
            a,
            b,
            scale: alpha / rank as f64,
            inp,
            out,
        })
    }

    /// Folds the update into the base weight (`W += A·B·α/r`) and zeroes
    /// `B`, so the layer computes the same with no extra product.
    pub fn merge<T: Float>(&self, tape: &mut Tape<T>) -> Result<()> {
        let r = tape.value(self.a)?.dims()[1];
        let a = tape.value(self.a)?.data().to_vec();
        let b = tape.value(self.b)?.data().to_vec();
        let sc = T::from_f64(self.scale);
        let (w, _) = tape.param_mut(self.base.weight)?;
        for i in 0..self.inp {
            for j in 0..self.out {
                let mut acc = T::ZERO;
                for k in 0..r {
                    acc += a[i * r + k] * b[k * self.out + j];
                }
                w[i * self.out + j] += sc * acc;
            }
        }
        let (bv, _) = tape.param_mut(self.b)?;
        bv.iter_mut().for_each(|v| *v = T::ZERO);
        Ok(())
    }
}

impl<T: Float> Module<T> for Lora {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let y = self.base.forward(tape, x)?;
        let shape = last_dim(tape, x, self.inp)?;
        let rows = shape.numel() / self.inp;
        let flat = tape.reshape(x, &[rows, self.inp])?;
        let xa = tape.matmul(flat, self.a)?;
        let d = tape.matmul(xa, self.b)?;
        let d = tape.scale(d, T::from_f64(self.scale))?;
        let d = tape.reshape(d, tape.value(y)?.shape().dims())?;
        tape.add(y, d)
    }
    fn params(&self) -> Vec<Var> {
        vec![self.a, self.b]
    }
}

/// A directed graph of `nodes` nodes and edges `src[e] → dst[e]`, with
/// the coefficients graph layers need computed once.
#[derive(Debug, Clone)]
pub struct Graph {
    nodes: usize,
    src: Vec<usize>,
    dst: Vec<usize>,
    /// The edges without self loops plus one loop per node.
    loop_src: Vec<usize>,
    loop_dst: Vec<usize>,
    /// GCN's `1/√(d_src·d_dst)` per loop edge (in-degrees with loops).
    gcn: Vec<f64>,
    /// `1/in-degree(dst)` per edge, for mean aggregation.
    mean: Vec<f64>,
}

impl Graph {
    /// A graph of `nodes` nodes; every edge's ends must be below `nodes`.
    pub fn new(nodes: usize, src: &[usize], dst: &[usize]) -> Result<Self> {
        if src.len() != dst.len() {
            return Err(bad("as many edge sources as targets"));
        }
        if src.iter().chain(dst).any(|&v| v >= nodes) {
            return Err(bad("edge node out of range"));
        }
        let mut loop_src = Vec::with_capacity(src.len() + nodes);
        let mut loop_dst = Vec::with_capacity(src.len() + nodes);
        for (&s, &d) in src.iter().zip(dst) {
            if s != d {
                loop_src.push(s);
                loop_dst.push(d);
            }
        }
        loop_src.extend(0..nodes);
        loop_dst.extend(0..nodes);
        let mut deg = vec![0usize; nodes];
        for &d in &loop_dst {
            deg[d] += 1;
        }
        let norm: Vec<f64> = deg
            .iter()
            .map(|&d| 1.0 / (d.max(1) as f64).sqrt())
            .collect();
        let gcn = loop_src
            .iter()
            .zip(&loop_dst)
            .map(|(&s, &d)| norm[s] * norm[d])
            .collect();
        let mut indeg = vec![0usize; nodes];
        for &d in dst {
            indeg[d] += 1;
        }
        let mean = dst.iter().map(|&d| 1.0 / indeg[d] as f64).collect();
        Ok(Self {
            nodes,
            src: src.to_vec(),
            dst: dst.to_vec(),
            loop_src,
            loop_dst,
            gcn,
            mean,
        })
    }

    /// The number of nodes.
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// The number of edges.
    pub fn edges(&self) -> usize {
        self.src.len()
    }
}

/// Glorot-uniform values, `U(±√(6/(fan_in + fan_out)))`.
fn glorot<T: Float>(
    dims: &[usize],
    fan_in: usize,
    fan_out: usize,
    rng: &mut Rng,
) -> Result<Tensor<T>> {
    uniform(dims, (6.0 / (fan_in + fan_out) as f64).sqrt(), rng)
}

fn node_features<T: Float>(tape: &Tape<T>, g: &Graph, x: Var, want: usize) -> Result<()> {
    match *tape.value(x)?.dims() {
        [n, f] if n == g.nodes && f == want => Ok(()),
        _ => Err(bad("node features must be [nodes, in]")),
    }
}

/// The graph convolution of Kipf and Welling (PyG's `GCNConv`):
/// `D^−½ (A + I) D^−½ · x·W + b`, self loops added and `D` the in-degrees
/// with them.
#[derive(Debug, Clone)]
pub struct GcnConv {
    /// `[in, out]`.
    pub weight: Var,
    /// `[out]`, if any.
    pub bias: Option<Var>,
    inp: usize,
}

impl GcnConv {
    /// `inp → out` features, Glorot weights and a zero bias (PyG's
    /// defaults).
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        check_dim("in must be at least 1", inp)?;
        check_dim("out must be at least 1", out)?;
        Ok(Self {
            weight: tape.param(glorot(&[inp, out], inp, out, rng)?)?,
            bias: Some(tape.param(Tensor::zeros(&[out])?)?),
            inp,
        })
    }

    /// Maps node features `[nodes, in]` over `g` to `[nodes, out]`.
    pub fn convolve<T: Float>(&self, tape: &mut Tape<T>, g: &Graph, x: Var) -> Result<Var> {
        node_features(tape, g, x, self.inp)?;
        let h = tape.matmul(x, self.weight)?;
        let w = tape.input_fn(&[g.loop_src.len(), 1], |e| T::from_f64(g.gcn[e]))?;
        let y = tape.aggregate(h, Some(w), &g.loop_src, &g.loop_dst, g.nodes)?;
        match self.bias {
            Some(b) => tape.add(y, b),
            None => Ok(y),
        }
    }

    /// The parameters.
    pub fn params(&self) -> Vec<Var> {
        std::iter::once(self.weight).chain(self.bias).collect()
    }
}

/// GraphSAGE with the mean aggregator (PyG's `SAGEConv`): `mean_j(x_j)·W_l
/// + b + x_i·W_r` over the in-neighbours `j` of each node `i`.
#[derive(Debug, Clone)]
pub struct SageConv {
    /// Maps the neighbours' mean, with the bias.
    pub neighbors: Linear,
    /// Maps the node's own features, without a bias.
    pub root: Linear,
    inp: usize,
}

impl SageConv {
    /// `inp → out` features, `Linear`'s initialization.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Ok(Self {
            neighbors: Linear::new(tape, inp, out, rng)?,
            root: Linear::with_bias(tape, inp, out, false, rng)?,
            inp,
        })
    }

    /// Maps node features `[nodes, in]` over `g` to `[nodes, out]`.
    pub fn convolve<T: Float>(&mut self, tape: &mut Tape<T>, g: &Graph, x: Var) -> Result<Var> {
        node_features(tape, g, x, self.inp)?;
        let w = tape.input_fn(&[g.src.len(), 1], |e| T::from_f64(g.mean[e]))?;
        let m = tape.aggregate(x, Some(w), &g.src, &g.dst, g.nodes)?;
        let a = self.neighbors.forward(tape, m)?;
        let b = self.root.forward(tape, x)?;
        tape.add(a, b)
    }

    /// The parameters.
    pub fn params(&self) -> Vec<Var> {
        let mut p = <Linear as Module<f32>>::params(&self.neighbors);
        p.extend(<Linear as Module<f32>>::params(&self.root));
        p
    }
}

/// The graph attention layer of Veličković et al. (PyG's `GATConv`): each
/// head maps `h = x·W`, scores each edge `j → i` (self loops added) by
/// `LeakyReLU(a_src·h_j + a_dst·h_i)`, softmaxes the scores over the edges
/// into each node and sums the neighbours' `h` weighted by them; heads
/// concatenated (or averaged), then the bias added.
#[derive(Debug, Clone)]
pub struct GatConv {
    /// `[in, heads·out]`.
    pub weight: Var,
    /// `[1, heads, out]`.
    pub att_src: Var,
    /// `[1, heads, out]`.
    pub att_dst: Var,
    /// `[heads·out]` (concatenated) or `[out]` (averaged), if any.
    pub bias: Option<Var>,
    /// The scores' LeakyReLU slope (0.2).
    pub slope: f64,
    heads: usize,
    out: usize,
    inp: usize,
    concat: bool,
    shift: Vec<f64>,
}

impl GatConv {
    /// `inp → out` features per head, `heads` heads concatenated (or
    /// averaged unless `concat`), Glorot weights, zero bias, slope 0.2.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        heads: usize,
        concat: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        check_dim("in must be at least 1", inp)?;
        check_dim("out must be at least 1", out)?;
        check_dim("heads must be at least 1", heads)?;
        let nb = if concat { heads * out } else { out };
        Ok(Self {
            weight: tape.param(glorot(&[inp, heads * out], inp, heads * out, rng)?)?,
            att_src: tape.param(glorot(&[1, heads, out], heads, out, rng)?)?,
            att_dst: tape.param(glorot(&[1, heads, out], heads, out, rng)?)?,
            bias: Some(tape.param(Tensor::zeros(&[nb])?)?),
            slope: 0.2,
            heads,
            out,
            inp,
            concat,
            shift: Vec::new(),
        })
    }

    /// Maps node features `[nodes, in]` over `g` to `[nodes, heads·out]`
    /// (or `[nodes, out]` averaged).
    pub fn convolve<T: Float>(&mut self, tape: &mut Tape<T>, g: &Graph, x: Var) -> Result<Var> {
        node_features(tape, g, x, self.inp)?;
        let (n, hd, c) = (g.nodes, self.heads, self.out);
        let (src, dst) = (&g.loop_src, &g.loop_dst);
        let h = tape.matmul(x, self.weight)?;
        let h3 = tape.reshape(h, &[n, hd, c])?;
        let ps = tape.mul(h3, self.att_src)?;
        let a_s = tape.sum(ps, 2, false)?;
        let pd = tape.mul(h3, self.att_dst)?;
        let a_d = tape.sum(pd, 2, false)?;
        let es = tape.index_select(a_s, src)?;
        let ed = tape.index_select(a_d, dst)?;
        let sc = tape.add(es, ed)?;
        let sc = tape.leaky_relu(sc, T::from_f64(self.slope))?;
        // The softmax over each node's incoming edges, shifted by their
        // largest score: the shift cancels, so it carries no gradient.
        self.shift.clear();
        self.shift.resize(n * hd, f64::NEG_INFINITY);
        {
            let v = tape.value(sc)?.data();
            for (k, &d) in dst.iter().enumerate() {
                for j in 0..hd {
                    let m = &mut self.shift[d * hd + j];
                    *m = m.max(v[k * hd + j].to_f64());
                }
            }
        }
        let shift = &self.shift;
        let sh = tape.input_fn(&[src.len(), hd], |i| {
            T::from_f64(shift[dst[i / hd] * hd + i % hd])
        })?;
        let z = tape.sub(sc, sh)?;
        let ex = tape.exp(z)?;
        let den = tape.segment_sum(ex, dst, n)?;
        let de = tape.index_select(den, dst)?;
        let alpha = tape.div(ex, de)?;
        let mut y = tape.aggregate(h, Some(alpha), src, dst, n)?;
        if !self.concat && hd > 1 {
            let y3 = tape.reshape(y, &[n, hd, c])?;
            y = tape.mean(y3, 1, false)?;
        }
        match self.bias {
            Some(b) => tape.add(y, b),
            None => Ok(y),
        }
    }

    /// The parameters.
    pub fn params(&self) -> Vec<Var> {
        [self.weight, self.att_src, self.att_dst]
            .into_iter()
            .chain(self.bias)
            .collect()
    }
}

//! Large language models (mimir's `llm`): decoder-only transformers of the
//! Llama family, built and trained natively.
//!
//! [`LlmConfig`] describes the architectures mimir runs: Llama 1 to 3
//! (grouped-query attention, RoPE on interleaved pairs or on halves,
//! linear RoPE scaling), Qwen 2 (biased query, key and value projections),
//! Qwen 3 (each query and key head normalized), and Gemma 2 and 3 (scaled
//! embeddings, tanh-GELU, norms after attention and the MLP, sliding-window
//! local layers with their own RoPE base, soft-capped scores and logits).
//!
//! [`Llm`] keeps its weights as parameters of a [`Tape`]: [`Llm::logits`],
//! [`Llm::loss`] and [`Llm::score`] run whole sequences at once and train
//! by [`Tape::backward`]; [`Decoder`] runs one token at a time with key and
//! value caches, reading the same weights, without allocating; [`Sampler`]
//! draws the next token (greedy, temperature, top-k, top-p).
//!
//! Fine-tuning is LoRA: [`Llm::add_lora`] puts a trainable low-rank pair
//! next to the chosen projections of every block and freezes the rest;
//! [`Llm::save_adapters`] writes the pairs alone, and [`Llm::merge_lora`]
//! folds them into the weights.
//!
//! [`Pretrained`] is a language model of a `.mim` file, such as one
//! converted from GGUF, whose weights stay in the file and in its types,
//! quantized or not: it generates, scores, and fine-tunes with LoRA.
//!
//! ```
//! use ferrostat::llm::{Decoder, Llm, LlmConfig, Sampler};
//! use ferrostat::random::Rng;
//! use ferrostat::tensor::Tape;
//!
//! let cfg = LlmConfig::tiny(64);
//! let mut tape = Tape::<f32>::new();
//! let mut llm = Llm::new(&mut tape, cfg, &mut Rng::seed_from_u64(1)).unwrap();
//! let text = [1, 5, 9, 2, 7, 3];
//! let loss = llm.loss(&mut tape, &text, 1, None).unwrap();
//! tape.backward(loss).unwrap();
//!
//! let mut dec = Decoder::new(&llm, 32).unwrap();
//! let mut sampler = Sampler::new(0.8, 40, 0.95, 7).unwrap();
//! let mut out = Vec::new();
//! dec.generate(&tape, &llm, &text, 10, &mut sampler, None, &mut out).unwrap();
//! assert_eq!(out.len(), 10);
//! ```

mod adapt;
mod decode;
mod net;
mod pretrained;

pub use decode::{Decoder, Sampler};
pub use net::Arch;
pub use pretrained::{Pretrained, Score};

use crate::error::{Result, StatError};
use crate::nn::checkpoint::{load_params, save_params};
use crate::random::Rng;
use crate::tensor::{Float, Tape, Tensor, Var};
use std::io::{Read, Write};

/// The hyperparameters of a decoder. The fields after `eps` default to
/// "off" (0 or `false`) for architectures without them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LlmConfig {
    /// Tokens in the vocabulary.
    pub vocab: usize,
    /// Positions the model runs over (the RoPE tables' length).
    pub context: usize,
    /// Width of the residual stream.
    pub embed: usize,
    /// Features of the gated MLP.
    pub hidden: usize,
    /// Decoder blocks.
    pub layers: usize,
    /// Query heads.
    pub heads: usize,
    /// Key and value heads (grouped-query attention when below `heads`).
    pub kv_heads: usize,
    /// Features of each head.
    pub head_dim: usize,
    /// Leading features of each head that RoPE rotates (even).
    pub rope_dim: usize,
    /// RoPE base of the global layers.
    pub rope_base: f64,
    /// Linear RoPE scaling: positions are divided by it (1: none).
    pub rope_scale: f64,
    /// RMSNorm epsilon.
    pub eps: f64,
    /// RoPE rotates interleaved pairs `(2i, 2i+1)` (llama.cpp's Llama
    /// layout) rather than halves `(i, i + rope_dim/2)` (Hugging Face's).
    pub rope_interleaved: bool,
    /// The output head shares the embedding's weights.
    pub tied: bool,
    /// The query, key and value projections have biases (Qwen 2).
    pub qkv_bias: bool,
    /// Each query and key head is RMS-normalized before RoPE (Qwen 3,
    /// Gemma 3).
    pub head_norms: bool,
    /// Gemma: embeddings scaled by √embed, tanh-GELU in the MLP, and
    /// RMSNorms after attention and after the MLP.
    pub gemma: bool,
    /// Sliding window of the local layers (0: none).
    pub window: usize,
    /// Every `local_every`-th layer is global, the others local (Gemma 2:
    /// 2, Gemma 3: 6).
    pub local_every: usize,
    /// RoPE base of the local layers, never scaled (0: `rope_base`).
    pub local_base: f64,
    /// Scale of the attention scores (0: 1/√head_dim).
    pub attn_scale: f64,
    /// Attention scores are capped at ±c by c·tanh(x/c) (0: no cap).
    pub attn_softcap: f64,
    /// Logits are capped the same way (0: no cap).
    pub final_softcap: f64,
}

impl LlmConfig {
    /// A Llama-style decoder of the given shape: RoPE on halves at base
    /// 10 000, eps 1e-5, untied head, every other option off.
    #[allow(clippy::too_many_arguments)]
    pub fn llama(
        vocab: usize,
        context: usize,
        embed: usize,
        hidden: usize,
        layers: usize,
        heads: usize,
        kv_heads: usize,
    ) -> Self {
        let head_dim = embed.checked_div(heads).unwrap_or(0);
        Self {
            vocab,
            context,
            embed,
            hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            rope_dim: head_dim,
            rope_base: 10_000.0,
            rope_scale: 1.0,
            eps: 1e-5,
            rope_interleaved: false,
            tied: false,
            qkv_bias: false,
            head_norms: false,
            gemma: false,
            window: 0,
            local_every: 0,
            local_base: 0.0,
            attn_scale: 0.0,
            attn_softcap: 0.0,
            final_softcap: 0.0,
        }
    }

    /// Llama 2 7B: 32 layers of 4096 features, 32 heads, an MLP of 11008,
    /// 32 000 tokens, 4096 positions.
    pub fn llama2_7b() -> Self {
        Self::llama(32_000, 4096, 4096, 11_008, 32, 32, 32)
    }

    /// Llama 3 8B: 32 layers of 4096 features, 32 query and 8 key-value
    /// heads, an MLP of 14336, 128 256 tokens, 8192 positions, RoPE base
    /// 500 000.
    pub fn llama3_8b() -> Self {
        Self {
            rope_base: 500_000.0,
            ..Self::llama(128_256, 8192, 4096, 14_336, 32, 32, 8)
        }
    }

    /// A small model for tests and examples over `vocab` tokens: 2 layers
    /// of 32 features, 4 query and 2 key-value heads, an MLP of 64, 128
    /// positions, tied head.
    pub fn tiny(vocab: usize) -> Self {
        Self {
            tied: true,
            ..Self::llama(vocab, 128, 32, 64, 2, 4, 2)
        }
    }

    /// Whether layer `l` attends to a sliding window only.
    pub fn is_local(&self, l: usize) -> bool {
        self.window > 0 && self.local_every > 0 && l % self.local_every < self.local_every - 1
    }

    /// The number of parameters of a model of this shape.
    pub fn param_count(&self) -> usize {
        let (e, q, kv) = (
            self.embed,
            self.heads * self.head_dim,
            self.kv_heads * self.head_dim,
        );
        let mut block = e * q * 2 + e * kv * 2 + 3 * e * self.hidden + 2 * e;
        if self.qkv_bias {
            block += q + 2 * kv;
        }
        if self.head_norms {
            block += 2 * self.head_dim;
        }
        if self.gemma {
            block += 2 * e;
        }
        let head = if self.tied { 0 } else { self.vocab * e };
        self.vocab * e + self.layers * block + e + head
    }

    fn check(&self) -> Result<()> {
        let fine = |x: f64| x.is_finite() && x >= 0.0;
        if self.vocab == 0
            || self.context == 0
            || self.embed == 0
            || self.hidden == 0
            || self.layers == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || !self.heads.is_multiple_of(self.kv_heads)
            || self.rope_dim > self.head_dim
            || !self.rope_dim.is_multiple_of(2)
            || !(self.rope_base > 1.0 && self.rope_base.is_finite())
            || !(self.rope_scale > 0.0 && self.rope_scale.is_finite())
            || !(self.eps > 0.0 && self.eps.is_finite())
            || !(fine(self.local_base) && fine(self.attn_scale))
            || !(fine(self.attn_softcap) && fine(self.final_softcap))
            || self.local_base > 0.0 && self.local_base <= 1.0
        {
            return Err(StatError::InvalidParameter("invalid LLM configuration"));
        }
        Ok(())
    }

    fn scale(&self) -> f64 {
        if self.attn_scale > 0.0 {
            self.attn_scale
        } else {
            1.0 / (self.head_dim as f64).sqrt()
        }
    }
}

/// The projections of a block, in the order of their fields, as
/// [`LoraConfig::targets`] names them.
pub const PROJECTIONS: [&str; 7] = ["q", "k", "v", "o", "gate", "up", "down"];

/// Which projections [`Llm::add_lora`] adapts and how.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoraConfig {
    /// Rank of every pair.
    pub rank: usize,
    /// The pairs are scaled by `alpha / rank`.
    pub alpha: f64,
    /// Whether each of [`PROJECTIONS`] gets a pair.
    pub targets: [bool; 7],
    /// Seeds the pairs' starting `A`.
    pub seed: u64,
}

impl Default for LoraConfig {
    /// Rank 8, alpha 16, the attention projections (q, k, v, o).
    fn default() -> Self {
        Self {
            rank: 8,
            alpha: 16.0,
            targets: [true, true, true, true, false, false, false],
            seed: 0,
        }
    }
}

impl LoraConfig {
    fn check(&self) -> Result<()> {
        if self.rank == 0
            || !(self.alpha > 0.0 && self.alpha.is_finite())
            || !self.targets.contains(&true)
        {
            return Err(StatError::InvalidParameter("invalid LoRA configuration"));
        }
        Ok(())
    }
}

/// A low-rank pair next to a projection: `y += (x·A)·B · scale`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Lora {
    /// `[in, rank]`, from U(±1/√in).
    pub a: Var,
    /// `[rank, out]`, initially 0.
    pub b: Var,
    pub rank: usize,
    pub scale: f64,
}

/// A projection `x·W + bias`, with an optional LoRA pair.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Proj {
    /// `[in, out]`.
    pub w: Var,
    pub bias: Option<Var>,
    pub lora: Option<Lora>,
    pub inp: usize,
    pub out: usize,
}

/// One decoder block.
#[derive(Debug, Clone)]
pub(crate) struct Block {
    pub attn_norm: Var,
    /// Q, K, V, O, gate, up, down: the order of [`PROJECTIONS`].
    pub proj: [Proj; 7],
    pub q_norm: Option<Var>,
    pub k_norm: Option<Var>,
    pub post_attn_norm: Option<Var>,
    pub mlp_norm: Var,
    pub post_mlp_norm: Option<Var>,
}

/// RoPE angles for every position: `cos` and `sin` of `[context, rope_dim/2]`.
#[derive(Debug, Clone)]
pub(crate) struct Rope {
    pub cos: Vec<f64>,
    pub sin: Vec<f64>,
}

impl Rope {
    fn new(c: &LlmConfig, base: f64, scale: f64) -> Self {
        let half = c.rope_dim / 2;
        let n = c.context * half;
        let (mut cos, mut sin) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for p in 0..c.context {
            let pos = p as f64 / scale;
            for i in 0..half {
                let inv = base.powf(-((2 * i) as f64) / c.rope_dim as f64);
                let (s, co) = (pos * inv).sin_cos();
                cos.push(co);
                sin.push(s);
            }
        }
        Self { cos, sin }
    }
}

/// A decoder-only language model whose weights are parameters of a tape.
/// Every weight matrix is `[in, out]`; transpose PyTorch's `[out, in]` to
/// load one.
#[derive(Debug, Clone)]
pub struct Llm {
    cfg: LlmConfig,
    /// `[vocab, embed]`.
    embed: Var,
    blocks: Vec<Block>,
    norm: Var,
    /// `[embed, vocab]`, unless tied to `embed`.
    output: Option<Var>,
    rope: Rope,
    /// The local layers' RoPE when it turns otherwise than the global one.
    local_rope: Option<Rope>,
    ids: Vec<usize>,
    rows: Vec<usize>,
    targets: Vec<usize>,
}

impl Llm {
    /// A model of shape `cfg` with fresh weights, as Hugging Face
    /// initializes them: N(0, 0.02) for embeddings and projections, zero
    /// biases, norms of 1. Create it on a tape that holds only parameters.
    pub fn new<T: Float>(tape: &mut Tape<T>, cfg: LlmConfig, rng: &mut Rng) -> Result<Self> {
        cfg.check()?;
        let c = cfg;
        let mut normal = |tape: &mut Tape<T>, dims: &[usize]| -> Result<Var> {
            let mut t = Tensor::<T>::randn(dims, rng)?;
            let s = T::from_f64(0.02);
            t.data_mut().iter_mut().for_each(|v| *v *= s);
            tape.param(t)
        };
        let embed = normal(tape, &[c.vocab, c.embed])?;
        let (q, kv) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let mut blocks = Vec::with_capacity(c.layers);
        for _ in 0..c.layers {
            let attn_norm = tape.param(Tensor::ones(&[c.embed])?)?;
            let mut proj =
                |tape: &mut Tape<T>, inp: usize, out: usize, bias: bool| -> Result<Proj> {
                    let w = normal(tape, &[inp, out])?;
                    let bias = if bias {
                        Some(tape.param(Tensor::zeros(&[out])?)?)
                    } else {
                        None
                    };
                    Ok(Proj {
                        w,
                        bias,
                        lora: None,
                        inp,
                        out,
                    })
                };
            let pq = proj(tape, c.embed, q, c.qkv_bias)?;
            let pk = proj(tape, c.embed, kv, c.qkv_bias)?;
            let pv = proj(tape, c.embed, kv, c.qkv_bias)?;
            let po = proj(tape, q, c.embed, false)?;
            let (q_norm, k_norm) = if c.head_norms {
                (
                    Some(tape.param(Tensor::ones(&[c.head_dim])?)?),
                    Some(tape.param(Tensor::ones(&[c.head_dim])?)?),
                )
            } else {
                (None, None)
            };
            let post_attn_norm = if c.gemma {
                Some(tape.param(Tensor::ones(&[c.embed])?)?)
            } else {
                None
            };
            let mlp_norm = tape.param(Tensor::ones(&[c.embed])?)?;
            let gate = proj(tape, c.embed, c.hidden, false)?;
            let up = proj(tape, c.embed, c.hidden, false)?;
            let down = proj(tape, c.hidden, c.embed, false)?;
            let post_mlp_norm = if c.gemma {
                Some(tape.param(Tensor::ones(&[c.embed])?)?)
            } else {
                None
            };
            blocks.push(Block {
                attn_norm,
                proj: [pq, pk, pv, po, gate, up, down],
                q_norm,
                k_norm,
                post_attn_norm,
                mlp_norm,
                post_mlp_norm,
            });
        }
        let norm = tape.param(Tensor::ones(&[c.embed])?)?;
        let output = if c.tied {
            None
        } else {
            Some(normal(tape, &[c.embed, c.vocab])?)
        };
        let rope = Rope::new(&c, c.rope_base, c.rope_scale);
        let local_base = if c.local_base > 0.0 {
            c.local_base
        } else {
            c.rope_base
        };
        let local_rope = (c.window > 0 && (local_base != c.rope_base || c.rope_scale != 1.0))
            .then(|| Rope::new(&c, local_base, 1.0));
        Ok(Self {
            cfg: c,
            embed,
            blocks,
            norm,
            output,
            rope,
            local_rope,
            ids: Vec::new(),
            rows: Vec::new(),
            targets: Vec::new(),
        })
    }

    /// The model's shape.
    pub fn config(&self) -> &LlmConfig {
        &self.cfg
    }

    /// The base model's parameters, each once, in a fixed order: the
    /// embedding; per block its attention norm, the q, k, v and o weights
    /// (each followed by its bias, if any), the head norms, the norm after
    /// attention, the MLP norm, the gate, up and down weights and the norm
    /// after the MLP; then the final norm and the output head, unless tied.
    /// LoRA pairs are left out (see [`adapters`](Self::adapters)).
    pub fn params(&self) -> Vec<Var> {
        let mut ps = vec![self.embed];
        for b in &self.blocks {
            ps.push(b.attn_norm);
            for p in &b.proj[..4] {
                ps.push(p.w);
                ps.extend(p.bias);
            }
            ps.extend(b.q_norm);
            ps.extend(b.k_norm);
            ps.extend(b.post_attn_norm);
            ps.push(b.mlp_norm);
            for p in &b.proj[4..] {
                ps.push(p.w);
                ps.extend(p.bias);
            }
            ps.extend(b.post_mlp_norm);
        }
        ps.push(self.norm);
        ps.extend(self.output);
        ps
    }

    fn rope_of(&self, l: usize) -> &Rope {
        match &self.local_rope {
            Some(r) if self.cfg.is_local(l) => r,
            _ => &self.rope,
        }
    }

    // ----- LoRA ----------------------------------------------------------

    /// Puts a trainable pair of `cfg`'s rank next to the targeted
    /// projections of every block and freezes every base weight. A fresh
    /// pair changes nothing until it trains. Call it on a tape that holds
    /// only parameters (right after [`new`](Self::new) or after
    /// [`Tape::reset`]); a model takes pairs once.
    pub fn add_lora<T: Float>(&mut self, tape: &mut Tape<T>, cfg: LoraConfig) -> Result<()> {
        cfg.check()?;
        if self.has_lora() {
            return Err(StatError::InvalidParameter(
                "the model already has LoRA pairs",
            ));
        }
        let mut rng = Rng::seed_from_u64(cfg.seed);
        let scale = cfg.alpha / cfg.rank as f64;
        let mut made = Vec::new();
        for b in &mut self.blocks {
            for (p, &on) in b.proj.iter_mut().zip(&cfg.targets) {
                if !on {
                    continue;
                }
                let bound = 1.0 / (p.inp as f64).sqrt();
                let a = tape.param(crate::nn::uniform(&[p.inp, cfg.rank], bound, &mut rng)?)?;
                let bb = tape.param(Tensor::zeros(&[cfg.rank, p.out])?)?;
                made.push(a);
                p.lora = Some(Lora {
                    a,
                    b: bb,
                    rank: cfg.rank,
                    scale,
                });
            }
        }
        for p in self.params() {
            tape.set_trainable(p, false)?;
        }
        Ok(())
    }

    /// Whether the model has LoRA pairs.
    pub fn has_lora(&self) -> bool {
        self.blocks
            .iter()
            .any(|b| b.proj.iter().any(|p| p.lora.is_some()))
    }

    fn max_rank(&self) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| b.proj.iter().filter_map(|p| p.lora.map(|l| l.rank)))
            .max()
            .unwrap_or(0)
    }

    /// The pairs' parameters, `A` then `B` of each, block by block in the
    /// order of [`PROJECTIONS`].
    pub fn adapters(&self) -> Vec<Var> {
        let mut ps = Vec::new();
        for b in &self.blocks {
            for l in b.proj.iter().filter_map(|p| p.lora) {
                ps.push(l.a);
                ps.push(l.b);
            }
        }
        ps
    }

    /// Writes the pairs alone (a few kilobytes to megabytes next to the
    /// base), in [`save_params`]'s format.
    pub fn save_adapters<T: Float, W: Write>(&self, tape: &Tape<T>, w: &mut W) -> Result<()> {
        if !self.has_lora() {
            return Err(StatError::InvalidParameter("the model has no LoRA pairs"));
        }
        save_params(tape, &self.adapters(), w)
    }

    /// Reads pairs written by [`save_adapters`](Self::save_adapters) into
    /// this model's pairs, which must have the same targets and rank.
    pub fn load_adapters<T: Float, R: Read>(&self, tape: &mut Tape<T>, r: &mut R) -> Result<()> {
        if !self.has_lora() {
            return Err(StatError::InvalidParameter("the model has no LoRA pairs"));
        }
        load_params(tape, &self.adapters(), r)
    }

    /// Folds every pair into the weight it adapts, `W += A·B · scale`, and
    /// takes the pairs away: the model computes what it computed with
    /// them, without their extra products. The base weights stay frozen;
    /// see [`Tape::set_trainable`] to train them.
    pub fn merge_lora<T: Float>(&mut self, tape: &mut Tape<T>) -> Result<()> {
        if !self.has_lora() {
            return Err(StatError::InvalidParameter("the model has no LoRA pairs"));
        }
        let mut delta: Vec<T> = Vec::new();
        for b in &mut self.blocks {
            for p in &mut b.proj {
                let Some(l) = p.lora.take() else { continue };
                delta.clear();
                delta.resize(p.inp * p.out, T::ZERO);
                {
                    let a = tape.value(l.a)?.data();
                    let bm = tape.value(l.b)?.data();
                    let s = T::from_f64(l.scale);
                    for (row, ar) in delta.chunks_exact_mut(p.out).zip(a.chunks_exact(l.rank)) {
                        for (&av, br) in ar.iter().zip(bm.chunks_exact(p.out)) {
                            let f = av * s;
                            for (d, &bv) in row.iter_mut().zip(br) {
                                *d += f * bv;
                            }
                        }
                    }
                }
                let (w, _) = tape.param_mut(p.w)?;
                for (wv, &d) in w.iter_mut().zip(&delta) {
                    *wv += d;
                }
            }
        }
        Ok(())
    }

    // ----- the forward pass on the tape ----------------------------------

    fn check_tokens(&mut self, tokens: &[u32], batch: usize) -> Result<usize> {
        if batch == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(batch) {
            return Err(StatError::InvalidParameter(
                "tokens must hold batch rows of equal length",
            ));
        }
        let s = tokens.len() / batch;
        if s > self.cfg.context {
            return Err(StatError::InvalidParameter(
                "sequence longer than the context",
            ));
        }
        self.ids.clear();
        for &t in tokens {
            let t = t as usize;
            if t >= self.cfg.vocab {
                return Err(StatError::InvalidParameter("token out of the vocabulary"));
            }
            self.ids.push(t);
        }
        Ok(s)
    }

    /// The output of the final norm for every position of `tokens`
    /// (`batch` rows of equal length, row-major, at positions 0 onward),
    /// `[batch · seq, embed]`. Pad rows at their end: attention is causal,
    /// so padding never changes the tokens before it.
    pub fn hidden<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        tokens: &[u32],
        batch: usize,
    ) -> Result<Var> {
        let s = self.check_tokens(tokens, batch)?;
        let c = self.cfg;
        let n = batch * s;
        let mut x = tape.index_select(self.embed, &self.ids)?;
        if c.gemma {
            x = tape.scale(x, T::from_f64((c.embed as f64).sqrt()))?;
        }
        let half = c.rope_dim / 2;
        let rope_in = |tape: &mut Tape<T>, r: &Rope| -> Result<(Var, Var)> {
            let dims: &[usize] = if c.rope_interleaved {
                &[s, half, 1]
            } else {
                &[s, half]
            };
            let co = tape.input_fn(dims, |i| T::from_f64(r.cos[i]))?;
            let si = tape.input_fn(dims, |i| T::from_f64(r.sin[i]))?;
            Ok((co, si))
        };
        let mask = |tape: &mut Tape<T>, window: usize| {
            tape.input_fn(&[s, s], |i| {
                let (p, j) = (i / s, i % s);
                if j > p || window > 0 && p - j >= window {
                    T::NEG_INFINITY
                } else {
                    T::ZERO
                }
            })
        };
        let (gcos, gsin) = if half > 0 {
            rope_in(tape, &self.rope)?
        } else {
            (x, x)
        };
        let lrope = match &self.local_rope {
            Some(r) if half > 0 => Some(rope_in(tape, r)?),
            _ => None,
        };
        let gmask = mask(tape, 0)?;
        let lmask = if c.window > 0 && c.window < s && (0..c.layers).any(|l| c.is_local(l)) {
            Some(mask(tape, c.window)?)
        } else {
            None
        };
        let (h, kvh, d) = (c.heads, c.kv_heads, c.head_dim);
        let rep = h / kvh;
        let scale = T::from_f64(c.scale());
        for l in 0..c.layers {
            let b = &self.blocks[l];
            let local = c.is_local(l);
            let (co, si) = match lrope {
                Some(r) if local => r,
                _ => (gcos, gsin),
            };
            let hn = rms(tape, x, b.attn_norm, c.eps)?;
            let mut q = proj(tape, &b.proj[0], hn)?;
            let mut k = proj(tape, &b.proj[1], hn)?;
            let v = proj(tape, &b.proj[2], hn)?;
            if let (Some(qn), Some(kn)) = (b.q_norm, b.k_norm) {
                q = tape.reshape(q, &[n, h, d])?;
                q = rms(tape, q, qn, c.eps)?;
                k = tape.reshape(k, &[n, kvh, d])?;
                k = rms(tape, k, kn, c.eps)?;
            }
            // [b, s, kvh, rep, d] → [b, kvh, rep, s, d]
            let q = tape.reshape(q, &[batch, s, kvh, rep, d])?;
            let q = tape.permute(q, &[0, 2, 3, 1, 4])?;
            let k = tape.reshape(k, &[batch, s, kvh, 1, d])?;
            let k = tape.permute(k, &[0, 2, 3, 1, 4])?;
            let v = tape.reshape(v, &[batch, s, kvh, 1, d])?;
            let v = tape.permute(v, &[0, 2, 3, 1, 4])?;
            let (q, k) = if half > 0 {
                (
                    rotate(tape, q, co, si, &c, [batch, kvh, rep, s])?,
                    rotate(tape, k, co, si, &c, [batch, kvh, 1, s])?,
                )
            } else {
                (q, k)
            };
            let kt = tape.transpose(k, 3, 4)?;
            let sc = tape.matmul(q, kt)?;
            let mut sc = tape.scale(sc, scale)?;
            if c.attn_softcap > 0.0 {
                sc = softcap(tape, sc, c.attn_softcap)?;
            }
            let m = match lmask {
                Some(m) if local => m,
                _ => gmask,
            };
            let sc = tape.add(sc, m)?;
            let a = tape.softmax(sc, 4)?;
            let ctx = tape.matmul(a, v)?;
            let ctx = tape.permute(ctx, &[0, 3, 1, 2, 4])?;
            let ctx = tape.reshape(ctx, &[n, h * d])?;
            let mut o = proj(tape, &b.proj[3], ctx)?;
            if let Some(pn) = b.post_attn_norm {
                o = rms(tape, o, pn, c.eps)?;
            }
            x = tape.add(x, o)?;
            let hn = rms(tape, x, b.mlp_norm, c.eps)?;
            let g = proj(tape, &b.proj[4], hn)?;
            let g = if c.gemma {
                gelu_tanh(tape, g)?
            } else {
                tape.silu(g)?
            };
            let u = proj(tape, &b.proj[5], hn)?;
            let gu = tape.mul(g, u)?;
            let mut f = proj(tape, &b.proj[6], gu)?;
            if let Some(pn) = b.post_mlp_norm {
                f = rms(tape, f, pn, c.eps)?;
            }
            x = tape.add(x, f)?;
        }
        rms(tape, x, self.norm, c.eps)
    }

    /// The logits of rows `h` of [`hidden`](Self::hidden), `[rows, vocab]`.
    pub fn head<T: Float>(&self, tape: &mut Tape<T>, h: Var) -> Result<Var> {
        let logits = match self.output {
            Some(w) => tape.matmul(h, w)?,
            None => {
                let wt = tape.transpose(self.embed, 0, 1)?;
                tape.matmul(h, wt)?
            }
        };
        if self.cfg.final_softcap > 0.0 {
            softcap(tape, logits, self.cfg.final_softcap)
        } else {
            Ok(logits)
        }
    }

    /// The logits of every position of `tokens` (`batch` rows of equal
    /// length), `[batch · seq, vocab]`.
    pub fn logits<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        tokens: &[u32],
        batch: usize,
    ) -> Result<Var> {
        let h = self.hidden(tape, tokens, batch)?;
        self.head(tape, h)
    }

    /// Picks the positions whose next token is learned: those before a
    /// token whose `learn` flag is set (every token but each row's first
    /// when `learn` is `None`).
    fn pick(&mut self, tokens: &[u32], batch: usize, learn: Option<&[bool]>) -> Result<()> {
        let s = tokens.len() / batch.max(1);
        if let Some(l) = learn {
            if l.len() != tokens.len() {
                return Err(StatError::DimensionMismatch {
                    expected: tokens.len(),
                    found: l.len(),
                });
            }
        }
        self.rows.clear();
        self.targets.clear();
        for r in 0..batch {
            for j in 0..s.saturating_sub(1) {
                let at = r * s + j + 1;
                if learn.is_none_or(|l| l[at]) {
                    self.rows.push(at - 1);
                    self.targets.push(tokens[at] as usize);
                }
            }
        }
        if self.rows.is_empty() {
            return Err(StatError::InvalidParameter("no token to learn"));
        }
        Ok(())
    }

    /// The mean cross-entropy of the model's prediction of each token whose
    /// `learn` flag is set (every token but each row's first when `None`)
    /// from the tokens before it: causal language modeling, ready for
    /// [`Tape::backward`]. A fine-tune on chats learns only the answers
    /// this way. Only the learned positions run through the head.
    pub fn loss<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        tokens: &[u32],
        batch: usize,
        learn: Option<&[bool]>,
    ) -> Result<Var> {
        let h = self.hidden(tape, tokens, batch)?;
        self.pick(tokens, batch, learn)?;
        let hs = tape.index_select(h, &self.rows)?;
        let logits = self.head(tape, hs)?;
        tape.cross_entropy(logits, &self.targets)
    }

    /// How well the model predicts the learned tokens (as in
    /// [`loss`](Self::loss)): the mean cross-entropy, how many are its
    /// likeliest next token, and how many there are.
    pub fn score<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        tokens: &[u32],
        batch: usize,
        learn: Option<&[bool]>,
    ) -> Result<(f64, usize, usize)> {
        let h = self.hidden(tape, tokens, batch)?;
        self.pick(tokens, batch, learn)?;
        let hs = tape.index_select(h, &self.rows)?;
        let logits = self.head(tape, hs)?;
        let loss = tape.cross_entropy(logits, &self.targets)?;
        let v = self.cfg.vocab;
        let x = tape.value(logits)?.data();
        let right = x
            .chunks_exact(v)
            .zip(&self.targets)
            .filter(|(row, &t)| decode::argmax(row) == t)
            .count();
        Ok((
            tape.value(loss)?.item()?.to_f64(),
            right,
            self.targets.len(),
        ))
    }
}

/// `x · W + bias` over the last dimension of a `[rows, in]` input, plus
/// the LoRA pair's `(x·A)·B · scale`.
fn proj<T: Float>(tape: &mut Tape<T>, p: &Proj, x: Var) -> Result<Var> {
    let mut y = tape.matmul(x, p.w)?;
    if let Some(b) = p.bias {
        y = tape.add(y, b)?;
    }
    if let Some(l) = p.lora {
        let t = tape.matmul(x, l.a)?;
        let t = tape.matmul(t, l.b)?;
        let t = tape.scale(t, T::from_f64(l.scale))?;
        y = tape.add(y, t)?;
    }
    Ok(y)
}

/// RMSNorm over the last dimension: `x / √(mean(x²) + eps) · γ`.
fn rms<T: Float>(tape: &mut Tape<T>, x: Var, gamma: Var, eps: f64) -> Result<Var> {
    let nd = tape.value(x)?.dims().len();
    let sq = tape.square(x)?;
    let ms = tape.mean(sq, nd - 1, true)?;
    let ms = tape.shift(ms, T::from_f64(eps))?;
    let r = tape.sqrt(ms)?;
    let r = tape.recip(r)?;
    let y = tape.mul(x, r)?;
    tape.mul(y, gamma)
}

/// `c · tanh(x / c)`.
fn softcap<T: Float>(tape: &mut Tape<T>, x: Var, c: f64) -> Result<Var> {
    let y = tape.scale(x, T::from_f64(1.0 / c))?;
    let y = tape.tanh(y)?;
    tape.scale(y, T::from_f64(c))
}

/// GELU in its tanh form, `x/2 · (1 + tanh(√(2/π) · (x + 0.044715 x³)))`.
fn gelu_tanh<T: Float>(tape: &mut Tape<T>, x: Var) -> Result<Var> {
    let x3 = tape.powf(x, T::from_f64(3.0))?;
    let x3 = tape.scale(x3, T::from_f64(0.044_715))?;
    let inner = tape.add(x, x3)?;
    let inner = tape.scale(inner, T::from_f64((2.0 / std::f64::consts::PI).sqrt()))?;
    let t = tape.tanh(inner)?;
    let t = tape.shift(t, T::ONE)?;
    let y = tape.mul(x, t)?;
    tape.scale(y, T::from_f64(0.5))
}

/// Rotates the first `rope_dim` features of `x` (`[lead.., s, head_dim]`)
/// by the angles `cos`, `sin`.
fn rotate<T: Float>(
    tape: &mut Tape<T>,
    x: Var,
    cos: Var,
    sin: Var,
    c: &LlmConfig,
    lead: [usize; 4],
) -> Result<Var> {
    let (r, d) = (c.rope_dim, c.head_dim);
    let half = r / 2;
    let xr = if r < d { tape.narrow(x, 4, 0, r)? } else { x };
    let rotated = if c.rope_interleaved {
        let [b0, b1, b2, s] = lead;
        let p = tape.reshape(xr, &[b0 * b1 * b2, s, half, 2])?;
        let even = tape.narrow(p, 3, 0, 1)?;
        let odd = tape.narrow(p, 3, 1, 1)?;
        let (ec, es) = (tape.mul(even, cos)?, tape.mul(even, sin)?);
        let (oc, os) = (tape.mul(odd, cos)?, tape.mul(odd, sin)?);
        let ne = tape.sub(ec, os)?;
        let no = tape.add(oc, es)?;
        let y = tape.cat(&[ne, no], 3)?;
        tape.reshape(y, &[b0, b1, b2, s, r])?
    } else {
        let x1 = tape.narrow(xr, 4, 0, half)?;
        let x2 = tape.narrow(xr, 4, half, half)?;
        let (c1, s1) = (tape.mul(x1, cos)?, tape.mul(x1, sin)?);
        let (c2, s2) = (tape.mul(x2, cos)?, tape.mul(x2, sin)?);
        let n1 = tape.sub(c1, s2)?;
        let n2 = tape.add(c2, s1)?;
        tape.cat(&[n1, n2], 4)?
    };
    if r < d {
        let rest = tape.narrow(x, 4, r, d - r)?;
        tape.cat(&[rotated, rest], 4)
    } else {
        Ok(rotated)
    }
}

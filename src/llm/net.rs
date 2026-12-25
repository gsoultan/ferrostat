//! The weights of a language model in a file, and its graph.

use super::LlmConfig;
use crate::engine::{Attention, DType, Dims, Engine, Lazy};
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::model::{file_error, stored, Stored};
use crate::tensor::Var;
use mim::{MetadataView, ValueRef};

/// The architectures [`Pretrained`](super::Pretrained) runs, as
/// `general.architecture` names them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arch {
    /// Llama 1 to 3, Mistral, SmolLM and others in their layout.
    Llama,
    /// Qwen 2 and 2.5.
    Qwen2,
    /// Qwen 3.
    Qwen3,
    /// Gemma 2.
    Gemma2,
    /// Gemma 3.
    Gemma3,
    /// Phi 3, 3.5 and 4.
    Phi3,
}

impl Arch {
    const ALL: [Self; 6] = [
        Self::Llama,
        Self::Qwen2,
        Self::Qwen3,
        Self::Gemma2,
        Self::Gemma3,
        Self::Phi3,
    ];

    /// The name that files give it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::Phi3 => "phi3",
        }
    }
}

/// The names of a block's projections in a file, `blk.N.<name>.weight`, in
/// the order of [`PROJECTIONS`](super::PROJECTIONS).
pub(super) const NAMES: [&str; 7] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// Limits on what a file may ask for.
const MOST_LAYERS: usize = 1 << 10;
const MOST: i64 = 1 << 20;

pub(super) const FIT: StatError =
    StatError::BadModel("the hyperparameters of a language model do not fit together");

fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::BadModel(what))
}

/// The hyperparameters under an architecture's prefix.
struct Keys<'a> {
    md: MetadataView<'a>,
    arch: Arch,
    key: String,
}

impl<'a> Keys<'a> {
    fn get(&mut self, key: &str) -> Option<ValueRef<'a>> {
        self.key.clear();
        self.key.push_str(self.arch.name());
        self.key.push('.');
        self.key.push_str(key);
        self.md.get(&self.key)
    }

    fn int(&mut self, key: &str, default: Option<usize>) -> Result<usize> {
        let n = match self.get(key) {
            None => {
                return default.ok_or(StatError::BadModel(
                    "a hyperparameter of the language model is missing",
                ))
            }
            Some(ValueRef::Int(n)) => n,
            Some(ValueRef::Uint(n)) => i64::try_from(n).unwrap_or(-1),
            Some(_) => -1,
        };
        if (1..=MOST).contains(&n) {
            Ok(n as usize)
        } else {
            bad("a hyperparameter of the language model is out of range")
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn float(&mut self, key: &str, default: f64) -> Result<f64> {
        let x = match self.get(key) {
            None => return Ok(default),
            Some(ValueRef::Float(x)) => x,
            Some(ValueRef::Int(n)) => n as f64,
            Some(ValueRef::Uint(n)) => n as f64,
            Some(_) => -1.0,
        };
        if x > 0.0 && x.is_finite() {
            Ok(x)
        } else {
            bad("a hyperparameter of the language model is out of range")
        }
    }
}

/// Reads the shape of a model, and what multiplies its rotated features.
#[allow(clippy::cast_precision_loss)]
fn config(md: MetadataView<'_>, arch: Arch) -> Result<(LlmConfig, f64)> {
    let k = &mut Keys {
        md,
        arch,
        key: String::new(),
    };
    let (embed, heads) = (
        k.int("embedding_length", None)?,
        k.int("attention.head_count", None)?,
    );
    let mut c = LlmConfig::llama(
        1,
        k.int("context_length", Some(2048))?,
        embed,
        k.int("feed_forward_length", None)?,
        k.int("block_count", None)?,
        heads,
        k.int("attention.head_count_kv", Some(heads))?,
    );
    c.rope_base = k.float("rope.freq_base", 10_000.0)?;
    c.eps = k.float("attention.layer_norm_rms_epsilon", 1e-5)?;
    c.head_dim = k.int("attention.key_length", Some(c.head_dim))?;
    c.rope_dim = k.int("rope.dimension_count", Some(c.head_dim))?;
    c.rope_interleaved = arch == Arch::Llama;
    c.qkv_bias = arch == Arch::Qwen2;
    c.head_norms = matches!(arch, Arch::Qwen3 | Arch::Gemma3);
    c.gemma = matches!(arch, Arch::Gemma2 | Arch::Gemma3);
    // llama.cpp reads a missing type of scaling as linear, by a factor of 1
    // unless the file gives one. Phi 3's is in the factors of its pairs.
    let scaling = match k.get("rope.scaling.type") {
        None => "",
        Some(ValueRef::String(s)) => s,
        Some(_) => "?",
    };
    match scaling {
        "" | "linear" => {
            let old = k.float("rope.scale_linear", 1.0)?;
            c.rope_scale = k.float("rope.scaling.factor", old)?;
        }
        "none" => {}
        "longrope" if arch == Arch::Phi3 => {}
        _ => return Err(StatError::Unsupported("another scaling of the rotation")),
    }
    let turn = k.float("rope.scaling.attn_factor", 1.0)?;
    if c.gemma {
        // As llama.cpp: 1/√(head size), but for the models of 27 billion
        // parameters, which it knows by their number of layers.
        let two = arch == Arch::Gemma2;
        let wide = c.layers == if two { 46 } else { 62 };
        let of = if wide { embed / heads } else { c.head_dim };
        c.attn_scale = 1.0 / (of as f64).sqrt();
        (c.local_every, c.local_base) = if two { (2, c.rope_base) } else { (6, 10_000.0) };
        if two {
            c.window = 4096;
            c.attn_softcap = k.float("attn_logit_softcapping", 0.0)?;
        }
        c.final_softcap = k.float("final_logit_softcapping", 0.0)?;
        c.window = k.int("attention.sliding_window", Some(c.window))?;
        c.local_every = k.int("attention.sliding_window_pattern", Some(c.local_every))?;
        c.local_base = k.float("rope.freq_base_swa", c.local_base)?;
        if c.window == 0 {
            (c.local_every, c.local_base) = (0, 0.0);
        }
    }
    if k.int("attention.value_length", Some(c.head_dim))? != c.head_dim || c.layers > MOST_LAYERS {
        return Err(FIT);
    }
    c.check().map_err(|_| FIT)?;
    Ok((c, turn))
}

/// A tensor of the model: what it holds, and where the engine reads it.
#[derive(Clone, Debug)]
pub(super) struct Weight {
    pub(super) name: String,
    pub(super) s: Stored,
    /// It is no longer what the file holds.
    pub(super) changed: bool,
    pub(super) t: Lazy,
}

/// A low-rank pair next to a projection, on the tape of the pairs and on
/// the engine: `a` of `[rank, in]` and `b` of `[out, rank]`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pair {
    pub(super) a: Var,
    pub(super) b: Var,
    pub(super) on: [Lazy; 2],
    pub(super) scale: f64,
}

#[derive(Clone, Debug)]
pub(super) struct Linear {
    pub(super) w: Weight,
    bias: Option<Weight>,
    pub(super) pair: Option<Pair>,
}

#[derive(Clone, Debug)]
pub(super) struct Layer {
    attn_norm: Weight,
    mlp_norm: Weight,
    /// In the order of [`NAMES`].
    pub(super) proj: [Linear; 7],
    q_norm: Option<Weight>,
    k_norm: Option<Weight>,
    post_attn: Option<Weight>,
    post_mlp: Option<Weight>,
}

/// A model's shape and weights.
#[derive(Clone, Debug)]
pub(super) struct Net {
    pub(super) cfg: LlmConfig,
    pub(super) arch: Arch,
    /// The inverse frequency of each pair of features, for the global
    /// blocks and, if they turn otherwise, the local ones.
    freqs: Vec<f64>,
    local: Option<Vec<f64>>,
    /// Multiplies the rotated features of the global blocks.
    turn: f64,
    pub(super) embed: Weight,
    pub(super) layers: Vec<Layer>,
    norm: Weight,
    /// None where the embedding is the output's weight too.
    pub(super) output: Option<Weight>,
}

/// The cosines and sines of a block's rotation, `[positions, pairs]`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Turn {
    pub(super) cos: Lazy,
    pub(super) sin: Lazy,
}

/// Which keys the queries see.
#[derive(Clone, Copy, Debug)]
pub(super) enum Sees {
    /// Those of the same sequence up to their own.
    Causal,
    /// Those that a mask leaves.
    Masked(Lazy),
}

/// The caches of a block, and the positions that it writes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Held {
    pub(super) k: Lazy,
    pub(super) v: Lazy,
    pub(super) at: Lazy,
}

/// What the blocks of a pass share: the rotations and what is seen, in
/// global blocks and in local ones.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pass {
    pub(super) turn: [Turn; 2],
    pub(super) sees: [Sees; 2],
}

impl Net {
    /// Reads the model in the file `map`, on the engine `g`.
    pub(super) fn new(map: &Map, g: &mut Engine) -> Result<Self> {
        let f = mim::File::parse(map.bytes()).map_err(file_error)?;
        let md = f.metadata().map_err(file_error)?;
        let name = md.get_str("general.architecture").unwrap_or("");
        let arch = Arch::ALL.into_iter().find(|a| a.name() == name);
        let arch = arch.ok_or(StatError::Unsupported("another architecture"))?;
        let (mut c, turn) = config(md, arch)?;
        if arch == Arch::Phi3 && f.tensor("blk.0.attn_qkv.weight").is_some() {
            return Err(StatError::Unsupported("Phi 3 with fused projections"));
        }
        let get = |name: String, shape: &[usize], g: &mut Engine| -> Result<Weight> {
            let t = f.tensor(&name);
            let t = t.ok_or(StatError::BadModel("a weight of the model is missing"))?;
            let s = stored(map, &f, &t)?;
            if s.shape != shape {
                return bad("a weight of the model has another shape");
            }
            if s.dtype == DType::I32 {
                return bad("a weight of the model has another type");
            }
            let t = s.leaf(g)?;
            let changed = false;
            Ok(Weight {
                name,
                s,
                changed,
                t,
            })
        };
        let table = f.tensor("token_embd.weight").map(|t| t.shape);
        c.vocab = match table.as_ref().map(mim::Shape::dims) {
            Some(&[n, _]) if (1..=1 << 30).contains(&n) => n as usize,
            _ => return bad("the model has no table of embeddings"),
        };
        let e = c.embed;
        let embed = get("token_embd.weight".into(), &[c.vocab, e], g)?;
        let norm = get("output_norm.weight".into(), &[e], g)?;
        c.tied = f.tensor("output.weight").is_none();
        let output = if c.tied {
            None
        } else {
            Some(get("output.weight".into(), &[c.vocab, e], g)?)
        };
        let (q, kv) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let sizes = [
            [q, e],
            [kv, e],
            [kv, e],
            [e, q],
            [c.hidden, e],
            [c.hidden, e],
            [e, c.hidden],
        ];
        let mut layers = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let named = |name: &str| format!("blk.{l}.{name}");
            let linear = |i: usize, g: &mut Engine| -> Result<Linear> {
                let w = get(named(NAMES[i]) + ".weight", &sizes[i], g)?;
                let bias = if c.qkv_bias && i < 3 {
                    Some(get(named(NAMES[i]) + ".bias", &sizes[i][..1], g)?)
                } else {
                    None
                };
                let pair = None;
                Ok(Linear { w, bias, pair })
            };
            let some = |on: bool, name: &str, n: usize, g: &mut Engine| {
                on.then(|| get(named(name), &[n], g)).transpose()
            };
            layers.push(Layer {
                attn_norm: get(named("attn_norm.weight"), &[e], g)?,
                mlp_norm: get(named("ffn_norm.weight"), &[e], g)?,
                proj: [
                    linear(0, g)?,
                    linear(1, g)?,
                    linear(2, g)?,
                    linear(3, g)?,
                    linear(4, g)?,
                    linear(5, g)?,
                    linear(6, g)?,
                ],
                q_norm: some(c.head_norms, "attn_q_norm.weight", c.head_dim, g)?,
                k_norm: some(c.head_norms, "attn_k_norm.weight", c.head_dim, g)?,
                post_attn: some(c.gemma, "post_attention_norm.weight", e, g)?,
                post_mlp: some(c.gemma, "post_ffw_norm.weight", e, g)?,
            });
        }
        let mut freqs = inverse(c.rope_dim, c.rope_base);
        freqs.iter_mut().for_each(|f| *f /= c.rope_scale);
        let factors = f.tensor("rope_freqs.weight");
        if let Some(t) = &factors {
            // A divisor of each pair's frequency.
            let s = stored(map, &f, t)?;
            let (b, _) = s.bytes()?.as_chunks::<4>();
            if s.shape != [freqs.len()] || s.dtype != DType::F32 {
                return bad("the factors of the rotation have another shape");
            }
            for (f, b) in freqs.iter_mut().zip(b) {
                let x = f32::from_le_bytes(*b);
                if !(x > 0.0 && x.is_finite()) {
                    return bad("a factor of the rotation is out of range");
                }
                *f /= f64::from(x);
            }
        }
        // The local blocks turn at a base of their own, unscaled.
        let own =
            c.local_base != c.rope_base || c.rope_scale != 1.0 || factors.is_some() || turn != 1.0;
        let local = (c.window > 0 && own).then(|| inverse(c.rope_dim, c.local_base));
        Ok(Self {
            cfg: c,
            arch,
            freqs,
            local,
            turn,
            embed,
            layers,
            norm,
            output,
        })
    }

    /// Calls `f` with each weight.
    pub(super) fn each(&mut self, mut f: impl FnMut(&mut Weight) -> Result<()>) -> Result<()> {
        f(&mut self.embed)?;
        f(&mut self.norm)?;
        if let Some(w) = &mut self.output {
            f(w)?;
        }
        for l in &mut self.layers {
            f(&mut l.attn_norm)?;
            f(&mut l.mlp_norm)?;
            for p in &mut l.proj {
                f(&mut p.w)?;
                if let Some(w) = &mut p.bias {
                    f(w)?;
                }
            }
            let rest = [
                &mut l.q_norm,
                &mut l.k_norm,
                &mut l.post_attn,
                &mut l.post_mlp,
            ];
            for w in rest.into_iter().flatten() {
                f(w)?;
            }
        }
        Ok(())
    }

    /// Whether local blocks turn otherwise than global ones.
    pub(super) fn two_turns(&self) -> bool {
        self.local.is_some()
    }

    /// Writes the cosines and sines of `n` positions from `first` on, of
    /// the global blocks or the local ones.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub(super) fn angles(
        &self,
        local: bool,
        first: usize,
        n: usize,
        cos: &mut Vec<f32>,
        sin: &mut Vec<f32>,
    ) {
        let (freqs, turn) = match &self.local {
            Some(f) if local => (f, 1.0),
            _ => (&self.freqs, self.turn),
        };
        cos.clear();
        sin.clear();
        for p in first..first + n {
            for f in freqs {
                let (s, c) = (p as f64 * f).sin_cos();
                cos.push((c * turn) as f32);
                sin.push((s * turn) as f32);
            }
        }
    }

    /// The embeddings of `ids`, `[n]`, as `[batch, n / batch, embed]`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub(super) fn embedded(&self, g: &mut Engine, ids: Lazy, shape: [usize; 2]) -> Result<Lazy> {
        let x = g.take(self.embed.t, 0, ids)?;
        let x = g.cast(x, DType::F32)?;
        let x = g.reshape(x, &[shape[0], shape[1], self.cfg.embed])?;
        if self.cfg.gemma {
            return g.mul_scalar(x, (self.cfg.embed as f64).sqrt() as f32);
        }
        Ok(x)
    }

    /// Block `l` of `x`, `[batch, positions, embed]`.
    pub(super) fn block(
        &self,
        g: &mut Engine,
        l: usize,
        x: Lazy,
        p: &Pass,
        held: Option<Held>,
    ) -> Result<Lazy> {
        let (c, b) = (&self.cfg, &self.layers[l]);
        let s = g.shape(x)?;
        let (n, t) = (s[0], s[1]);
        let kind = usize::from(c.is_local(l));
        let h = self.rms(g, x, &b.attn_norm)?;
        let heads = |g: &mut Engine, i: usize, count: usize, norm: Option<&Weight>| {
            let y = linear(g, h, &b.proj[i])?;
            let y = g.reshape(y, &[n, t, count, c.head_dim])?;
            let y = match norm {
                Some(w) => self.rms(g, y, w)?,
                None => y,
            };
            g.permute(y, &[0, 2, 1, 3])
        };
        let q = heads(g, 0, c.heads, b.q_norm.as_ref())?;
        let k = heads(g, 1, c.kv_heads, b.k_norm.as_ref())?;
        let mut v = heads(g, 2, c.kv_heads, None)?;
        let q = self.rotate(g, q, p.turn[kind])?;
        let mut k = self.rotate(g, k, p.turn[kind])?;
        if let Some(held) = held {
            for (new, old) in [(&mut k, held.k), (&mut v, held.v)] {
                *new = g.put(old, 2, held.at, *new)?;
                g.assign(old, *new)?;
            }
        }
        let a = self.attend(g, [q, k, v], p.sees[kind])?;
        let a = g.permute(a, &[0, 2, 1, 3])?;
        let a = g.reshape(a, &[n, t, c.heads * c.head_dim])?;
        let mut o = linear(g, a, &b.proj[3])?;
        if let Some(w) = &b.post_attn {
            o = self.rms(g, o, w)?;
        }
        let x = g.add(x, o)?;
        let h = self.rms(g, x, &b.mlp_norm)?;
        let gate = linear(g, h, &b.proj[4])?;
        let gate = if c.gemma {
            g.gelu(gate)?
        } else {
            g.silu(gate)?
        };
        let up = linear(g, h, &b.proj[5])?;
        let y = g.mul(gate, up)?;
        let mut y = linear(g, y, &b.proj[6])?;
        if let Some(w) = &b.post_mlp {
            y = self.rms(g, y, w)?;
        }
        g.add(x, y)
    }

    /// The final norm of the last block's output.
    pub(super) fn normed(&self, g: &mut Engine, x: Lazy) -> Result<Lazy> {
        self.rms(g, x, &self.norm)
    }

    /// The logits of what [`normed`](Self::normed) gives.
    pub(super) fn head(&self, g: &mut Engine, h: Lazy) -> Result<Lazy> {
        let w = self.output.as_ref().unwrap_or(&self.embed);
        let y = product(g, h, w)?;
        capped(g, y, self.cfg.final_softcap)
    }

    /// `x` divided by the root of the mean of its squares, times `w`.
    #[allow(clippy::cast_possible_truncation)]
    fn rms(&self, g: &mut Engine, x: Lazy, w: &Weight) -> Result<Lazy> {
        let mut s = g.shape(x)?;
        let last = s.rank() - 1;
        let xx = g.mul(x, x)?;
        let m = g.mean(xx, &[last])?;
        s.set(last, 1);
        let m = g.reshape(m, s.as_slice())?;
        let m = g.add_scalar(m, self.cfg.eps as f32)?;
        let m = g.sqrt(m)?;
        let m = g.recip(m)?;
        let y = g.mul(x, m)?;
        let w = g.cast(w.t, DType::F32)?;
        g.mul(y, w)
    }

    /// Rotates the pairs of features of `x`, `[batch, heads, positions,
    /// head_dim]`. The first of each pair come first in the result,
    /// wherever they lie in `x`: attention is the same in any order.
    fn rotate(&self, g: &mut Engine, x: Lazy, t: Turn) -> Result<Lazy> {
        let c = &self.cfg;
        let half = c.rope_dim / 2;
        if half == 0 {
            return Ok(x);
        }
        let s = g.shape(x)?;
        let shape = [s[0], s[1], s[2], half];
        let part = |g: &mut Engine, from: usize, n: usize| {
            g.shrink(x, &[0, 0, 0, from], &[s[0], s[1], s[2], n])
        };
        let (a, b) = if c.rope_interleaved {
            let y = part(g, 0, 2 * half)?;
            let y = g.reshape(y, &[s[0], s[1], s[2], half, 2])?;
            let one = [s[0], s[1], s[2], half, 1];
            let a = g.shrink(y, &[0; 5], &one)?;
            let b = g.shrink(y, &[0, 0, 0, 0, 1], &one)?;
            (g.reshape(a, &shape)?, g.reshape(b, &shape)?)
        } else {
            (part(g, 0, half)?, part(g, half, half)?)
        };
        let (ac, bs) = (g.mul(a, t.cos)?, g.mul(b, t.sin)?);
        let (bc, as_) = (g.mul(b, t.cos)?, g.mul(a, t.sin)?);
        let (y, z) = (g.sub(ac, bs)?, g.add(bc, as_)?);
        if c.rope_dim == c.head_dim {
            return g.cat(&[y, z], 3);
        }
        let rest = part(g, c.rope_dim, c.head_dim - c.rope_dim)?;
        g.cat(&[y, z, rest], 3)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn attend(&self, g: &mut Engine, qkv: [Lazy; 3], sees: Sees) -> Result<Lazy> {
        let [q, k, v] = qkv;
        let scale = self.cfg.scale() as f32;
        let cap = self.cfg.attn_softcap;
        let (causal, mask) = match sees {
            Sees::Causal => (Some(0), None),
            Sees::Masked(m) => (None, Some(m)),
        };
        if cap == 0.0 {
            let how = Attention {
                mask,
                causal,
                scale: Some(scale),
            };
            return g.attention_kept(q, k, v, how);
        }
        // The cap goes between the scores and the softmax.
        let (sq, sk) = (g.shape(q)?, g.shape(k)?);
        let each = |g: &mut Engine, t: Lazy, s: Dims| -> Result<Lazy> {
            let t = g.cast(t, DType::F32)?;
            let t = g.reshape(t, &[s[0], s[1], 1, s[2], s[3]])?;
            let t = g.expand(t, &[s[0], s[1], sq[1] / s[1], s[2], s[3]])?;
            g.reshape(t, &[s[0], sq[1], s[2], s[3]])
        };
        let (k, v) = (each(g, k, sk)?, each(g, v, sk)?);
        let kt = g.transpose(k)?;
        let p = g.matmul(q, kt)?;
        let p = g.mul_scalar(p, scale)?;
        let mut p = capped(g, p, cap)?;
        let Some(m) = mask else {
            return bad("a capped attention needs a mask");
        };
        p = g.add(p, m)?;
        let p = g.softmax(p, 3)?;
        g.matmul(p, v)
    }
}

/// `x · wᵀ`, by the kernel of the weights' type.
fn product(g: &mut Engine, x: Lazy, w: &Weight) -> Result<Lazy> {
    match w.s.dtype {
        DType::F16 | DType::BF16 => g.matmul_exact(x, w.t),
        _ => g.matmul_t(x, w.t),
    }
}

/// A projection of `x`, with its bias and its pair.
#[allow(clippy::cast_possible_truncation)]
fn linear(g: &mut Engine, x: Lazy, l: &Linear) -> Result<Lazy> {
    let mut y = product(g, x, &l.w)?;
    if let Some(b) = &l.bias {
        let b = g.cast(b.t, DType::F32)?;
        y = g.add(y, b)?;
    }
    if let Some(p) = &l.pair {
        let d = g.matmul_t(x, p.on[0])?;
        let mut d = g.matmul_t(d, p.on[1])?;
        if p.scale != 1.0 {
            d = g.mul_scalar(d, p.scale as f32)?;
        }
        y = g.add(y, d)?;
    }
    Ok(y)
}

/// `cap · tanh(x / cap)`, or `x` if `cap` is 0.
#[allow(clippy::cast_possible_truncation)]
fn capped(g: &mut Engine, x: Lazy, cap: f64) -> Result<Lazy> {
    if cap == 0.0 {
        return Ok(x);
    }
    let x = g.mul_scalar(x, (1.0 / cap) as f32)?;
    let x = g.tanh(x)?;
    g.mul_scalar(x, cap as f32)
}

/// `base^(-2i/dim)` for each pair of `dim` features.
#[allow(clippy::cast_precision_loss)]
fn inverse(dim: usize, base: f64) -> Vec<f64> {
    (0..dim / 2)
        .map(|i| base.powf(-((2 * i) as f64) / dim as f64))
        .collect()
}

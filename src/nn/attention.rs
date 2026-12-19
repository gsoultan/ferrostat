//! Multi-head attention and the transformer encoder block (PyTorch's
//! `MultiheadAttention` and `TransformerEncoderLayer`, batch first).

use super::{Activation, Dropout, LayerNorm, Linear, Module};
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::{Float, Tape, Var};

/// Scaled dot-product attention over `heads` heads of `embed / heads`
/// features each, with input and output projections.
#[derive(Debug, Clone)]
pub struct MultiheadAttention {
    /// Query projection.
    pub q: Linear,
    /// Key projection.
    pub k: Linear,
    /// Value projection.
    pub v: Linear,
    /// Output projection.
    pub out: Linear,
    embed: usize,
    heads: usize,
    causal: bool,
}

impl MultiheadAttention {
    /// `heads` heads over `embed` features (`embed` divisible by
    /// `heads`).
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        embed: usize,
        heads: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        if heads == 0 || embed == 0 || !embed.is_multiple_of(heads) {
            return Err(StatError::InvalidParameter(
                "embed must be a positive multiple of heads",
            ));
        }
        Ok(Self {
            q: Linear::new(tape, embed, embed, rng)?,
            k: Linear::new(tape, embed, embed, rng)?,
            v: Linear::new(tape, embed, embed, rng)?,
            out: Linear::new(tape, embed, embed, rng)?,
            embed,
            heads,
            causal: false,
        })
    }

    /// Masks each position from attending to later ones (self-attention
    /// in a decoder or language model).
    pub fn causal(mut self, on: bool) -> Self {
        self.causal = on;
        self
    }

    /// Attention of queries `x` (`[batch, tq, embed]`) over keys and
    /// values `ctx` (`[batch, tk, embed]`).
    pub fn attend<T: Float>(&mut self, tape: &mut Tape<T>, x: Var, ctx: Var) -> Result<Var> {
        self.attend_masked(tape, x, ctx, None)
    }

    /// As [`attend`](Self::attend), hiding the keys whose entry of `keep`
    /// (`batch · tk` flags, row-major) is false, such as padding. Every
    /// query needs at least one key kept.
    pub fn attend_masked<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
        ctx: Var,
        keep: Option<&[bool]>,
    ) -> Result<Var> {
        let (b, tq) = self.bt(tape, x)?;
        let (bk, tk) = self.bt(tape, ctx)?;
        if b != bk {
            return Err(StatError::DimensionMismatch {
                expected: b,
                found: bk,
            });
        }
        let (h, dh) = (self.heads, self.embed / self.heads);
        let q = self.q.forward(tape, x)?;
        let q = tape.reshape(q, &[b, tq, h, dh])?;
        let q = tape.permute(q, &[0, 2, 1, 3])?;
        let k = self.k.forward(tape, ctx)?;
        let k = tape.reshape(k, &[b, tk, h, dh])?;
        let k = tape.permute(k, &[0, 2, 3, 1])?;
        let v = self.v.forward(tape, ctx)?;
        let v = tape.reshape(v, &[b, tk, h, dh])?;
        let v = tape.permute(v, &[0, 2, 1, 3])?;
        let s = tape.matmul(q, k)?;
        let mut s = tape.scale(s, T::from_f64(1.0 / (dh as f64).sqrt()))?;
        if self.causal {
            // Query i sees keys up to i + (tk − tq), so that a query block
            // at the end of a longer context lines up with its last keys.
            let off = tk.saturating_sub(tq);
            let m = tape.input_fn(&[tq, tk], |i| {
                if i % tk > i / tk + off {
                    T::NEG_INFINITY
                } else {
                    T::ZERO
                }
            })?;
            s = tape.add(s, m)?;
        }
        if let Some(keep) = keep {
            if keep.len() != b * tk {
                return Err(StatError::DimensionMismatch {
                    expected: b * tk,
                    found: keep.len(),
                });
            }
            if keep.chunks(tk).any(|r| !r.contains(&true)) {
                return Err(StatError::InvalidParameter(
                    "every row must keep at least one key",
                ));
            }
            let m = tape.input_fn(&[b, 1, 1, tk], |i| {
                if keep.get(i).copied().unwrap_or(false) {
                    T::ZERO
                } else {
                    T::NEG_INFINITY
                }
            })?;
            s = tape.add(s, m)?;
        }
        let a = tape.softmax(s, 3)?;
        let c = tape.matmul(a, v)?;
        let c = tape.permute(c, &[0, 2, 1, 3])?;
        let c = tape.reshape(c, &[b, tq, self.embed])?;
        self.out.forward(tape, c)
    }

    fn bt<T: Float>(&self, tape: &Tape<T>, x: Var) -> Result<(usize, usize)> {
        match *tape.value(x)?.dims() {
            [b, t, e] if e == self.embed => {
                if b == 0 || t == 0 {
                    Err(StatError::EmptyInput)
                } else {
                    Ok((b, t))
                }
            }
            [_, _, e] => Err(StatError::DimensionMismatch {
                expected: self.embed,
                found: e,
            }),
            _ => Err(StatError::InvalidParameter(
                "attention input must be [batch, time, embed]",
            )),
        }
    }
}

impl<T: Float> Module<T> for MultiheadAttention {
    /// Self-attention.
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.attend(tape, x, x)
    }
    fn params(&self) -> Vec<Var> {
        [&self.q, &self.k, &self.v, &self.out]
            .iter()
            .flat_map(|l| <Linear as Module<T>>::params(l))
            .collect()
    }
}

/// A transformer encoder block: self-attention and a two-layer
/// feed-forward network, each with a residual connection and layer
/// normalization, after (PyTorch's default) or before (`norm_first`).
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    /// Self-attention.
    pub attn: MultiheadAttention,
    /// Norm around attention.
    pub norm1: LayerNorm,
    /// Norm around the feed-forward network.
    pub norm2: LayerNorm,
    /// Feed-forward input layer.
    pub ff1: Linear,
    /// Feed-forward output layer.
    pub ff2: Linear,
    act: Activation,
    norm_first: bool,
    dropout: Option<Dropout>,
}

impl TransformerBlock {
    /// `heads` heads over `embed` features and a hidden feed-forward
    /// width `ff`; ReLU, post-norm, no dropout.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        embed: usize,
        heads: usize,
        ff: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Ok(Self {
            attn: MultiheadAttention::new(tape, embed, heads, rng)?,
            norm1: LayerNorm::new(tape, embed)?,
            norm2: LayerNorm::new(tape, embed)?,
            ff1: Linear::new(tape, embed, ff, rng)?,
            ff2: Linear::new(tape, ff, embed, rng)?,
            act: Activation::Relu,
            norm_first: false,
            dropout: None,
        })
    }

    /// Normalizes before each sub-layer (pre-norm, as GPT-2 and most
    /// language models).
    pub fn norm_first(mut self, on: bool) -> Self {
        self.norm_first = on;
        self
    }

    /// Sets both layer norms' epsilon (1e-5 by default; ViT uses 1e-6).
    pub fn eps(mut self, eps: f64) -> Self {
        self.norm1 = self.norm1.eps(eps);
        self.norm2 = self.norm2.eps(eps);
        self
    }

    /// Masks attention to later positions.
    pub fn causal(mut self, on: bool) -> Self {
        self.attn = self.attn.causal(on);
        self
    }

    /// The feed-forward activation (ReLU by default; GELU is common).
    pub fn activation(mut self, act: Activation) -> Self {
        self.act = act;
        self
    }

    /// Dropout with probability `p` on each sub-layer's output while
    /// training.
    pub fn dropout(mut self, p: f64, seed: u64) -> Result<Self> {
        self.dropout = Some(Dropout::new(p, seed)?);
        Ok(self)
    }

    fn drop<T: Float>(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        match &mut self.dropout {
            Some(d) => d.forward(tape, x),
            None => Ok(x),
        }
    }

    fn ff<T: Float>(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let h = self.ff1.forward(tape, x)?;
        let h = self.act.forward(tape, h)?;
        let h = self.ff2.forward(tape, h)?;
        self.drop(tape, h)
    }
}

impl TransformerBlock {
    /// The block with attention hidden from keys whose `keep` flag
    /// (`batch · time`) is false, such as padding.
    pub fn forward_masked<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
        keep: Option<&[bool]>,
    ) -> Result<Var> {
        if self.norm_first {
            let n = self.norm1.forward(tape, x)?;
            let a = self.attn.attend_masked(tape, n, n, keep)?;
            let a = self.drop(tape, a)?;
            let x = tape.add(x, a)?;
            let n = self.norm2.forward(tape, x)?;
            let f = self.ff(tape, n)?;
            tape.add(x, f)
        } else {
            let a = self.attn.attend_masked(tape, x, x, keep)?;
            let a = self.drop(tape, a)?;
            let s = tape.add(x, a)?;
            let x = self.norm1.forward(tape, s)?;
            let f = self.ff(tape, x)?;
            let s = tape.add(x, f)?;
            self.norm2.forward(tape, s)
        }
    }
}

impl<T: Float> Module<T> for TransformerBlock {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.forward_masked(tape, x, None)
    }
    fn params(&self) -> Vec<Var> {
        let mut p = <MultiheadAttention as Module<T>>::params(&self.attn);
        p.extend(<LayerNorm as Module<T>>::params(&self.norm1));
        p.extend(<LayerNorm as Module<T>>::params(&self.norm2));
        p.extend(<Linear as Module<T>>::params(&self.ff1));
        p.extend(<Linear as Module<T>>::params(&self.ff2));
        p
    }
    fn set_training(&mut self, on: bool) {
        if let Some(d) = &mut self.dropout {
            <Dropout as Module<T>>::set_training(d, on);
        }
    }
}

//! Text (mimir's `text`): BERT's WordPiece tokenizer and a BERT encoder
//! with a classifier.
//!
//! ```
//! use ferrostat::text::{build_vocab, Bert, BertConfig, Tokenizer};
//! use ferrostat::tensor::Tape;
//! use ferrostat::random::Rng;
//!
//! let texts = ["where is my order?", "the order arrived late"];
//! let tok = Tokenizer::new(&build_vocab(&texts, 200).unwrap());
//! let ids = tok.encode("Where is my order?", 16);
//! assert_eq!(tok.decode(&ids), "where is my order ?");
//! let mut tape = Tape::<f32>::new();
//! let mut bert = Bert::new(&mut tape, BertConfig::TINY, tok.len(), 3, &mut Rng::seed_from_u64(1)).unwrap();
//! let logits = bert.logits(&mut tape, &ids, 1).unwrap();
//! assert_eq!(tape.value(logits).unwrap().dims(), &[1, 3]);
//! ```

pub(crate) mod bpe;
mod embed;
pub mod tokenizer;
mod unicode;
mod unigram;

pub use embed::{chance, Encoder, EncoderArch, EncoderConfig, Pooling};

pub use tokenizer::{build_vocab, Tokenizer, CLS, MASK, PAD, SEP, UNK};
pub use unigram::Unigram;

use crate::error::{Result, StatError};
use crate::nn::{Activation, Dropout, Embedding, LayerNorm, Linear, Module, TransformerBlock};
use crate::random::Rng;
use crate::tensor::{Float, Tape, Var};

/// The shape of a BERT.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BertConfig {
    /// Each token's vector.
    pub dim: usize,
    /// Encoder layers.
    pub depth: usize,
    /// Attention heads (divide `dim`).
    pub heads: usize,
    /// Feed-forward width, usually `4 · dim`.
    pub hidden: usize,
    /// The most tokens a text may have.
    pub max_len: usize,
    /// Segment types (2 for sentence pairs).
    pub types: usize,
    /// Dropout on embeddings, sub-layer outputs and the pooled vector.
    pub dropout: f64,
    /// Layer-norm epsilon (1e-12).
    pub eps: f64,
}

impl BertConfig {
    /// BERT-base (Devlin et al. 2019): 768 wide, 12 layers of 12 heads,
    /// 512 tokens; 109 482 240 parameters with its 30 522-token
    /// vocabulary.
    pub const BASE: Self = Self {
        dim: 768,
        depth: 12,
        heads: 12,
        hidden: 3072,
        max_len: 512,
        types: 2,
        dropout: 0.1,
        eps: 1e-12,
    };
    /// BERT-mini (Turc et al. 2019): 256 wide, 4 layers of 4 heads.
    pub const MINI: Self = Self {
        dim: 256,
        depth: 4,
        heads: 4,
        hidden: 1024,
        ..Self::BASE
    };
    /// BERT-tiny: 128 wide, 2 layers of 2 heads; trains from scratch on a
    /// few thousand texts.
    pub const TINY: Self = Self {
        dim: 128,
        depth: 2,
        heads: 2,
        hidden: 512,
        ..Self::BASE
    };
}

/// A BERT encoder over token ids with a pooler and a classifier: word,
/// position and segment embeddings (drawn from N(0, 0.02²)), post-norm
/// GELU encoder layers, the `[CLS]` vector through a tanh pooler, then a
/// linear head. Padding (`pad_id`) is hidden from attention.
#[derive(Debug, Clone)]
pub struct Bert {
    words: Embedding,
    positions: Embedding,
    types: Embedding,
    norm: LayerNorm,
    drop: Option<Dropout>,
    layers: Vec<TransformerBlock>,
    pooler: Linear,
    head: Linear,
    /// The id of `[PAD]` (0 in BERT's vocabularies and [`build_vocab`]'s).
    pub pad_id: u32,
    cfg: BertConfig,
    ids: Vec<usize>,
    pos: Vec<usize>,
    segs: Vec<usize>,
    keep: Vec<bool>,
}

impl Bert {
    /// A BERT of shape `cfg` over `vocab` tokens with a head for
    /// `classes` classes.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        cfg: BertConfig,
        vocab: usize,
        classes: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let c = cfg;
        if c.dim == 0
            || c.heads == 0
            || !c.dim.is_multiple_of(c.heads)
            || c.depth == 0
            || c.hidden == 0
            || c.max_len == 0
            || vocab == 0
            || classes == 0
            || !(0.0..1.0).contains(&c.dropout)
        {
            return Err(StatError::InvalidParameter("invalid BERT configuration"));
        }
        let eps = if c.eps > 0.0 { c.eps } else { 1e-12 };
        let words = Embedding::new(tape, vocab, c.dim, rng)?;
        let positions = Embedding::new(tape, c.max_len, c.dim, rng)?;
        let types = Embedding::new(tape, c.types.max(1), c.dim, rng)?;
        for e in [&words, &positions, &types] {
            tape.param_mut(e.weight)?
                .0
                .iter_mut()
                .for_each(|v| *v *= T::from_f64(0.02));
        }
        let norm = LayerNorm::new(tape, c.dim)?.eps(eps);
        let mut layers = Vec::with_capacity(c.depth);
        for _ in 0..c.depth {
            let mut l = TransformerBlock::new(tape, c.dim, c.heads, c.hidden, rng)?
                .activation(Activation::Gelu)
                .eps(eps);
            if c.dropout > 0.0 {
                l = l.dropout(c.dropout, rng.next_u64())?;
            }
            layers.push(l);
        }
        let drop = if c.dropout > 0.0 {
            Some(Dropout::new(c.dropout, rng.next_u64())?)
        } else {
            None
        };
        Ok(Self {
            words,
            positions,
            types,
            norm,
            drop,
            layers,
            pooler: Linear::new(tape, c.dim, c.dim, rng)?,
            head: Linear::new(tape, c.dim, classes, rng)?,
            pad_id: 0,
            cfg: c,
            ids: Vec::new(),
            pos: Vec::new(),
            segs: Vec::new(),
            keep: Vec::new(),
        })
    }

    /// The vector width.
    pub fn width(&self) -> usize {
        self.cfg.dim
    }

    /// Each token's vector, `[batch, seq, dim]`, for `ids` (`batch` rows
    /// of equal length, row-major) and optional segment ids.
    pub fn encode<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        ids: &[u32],
        batch: usize,
        segments: Option<&[u32]>,
    ) -> Result<Var> {
        if batch == 0 || ids.is_empty() || !ids.len().is_multiple_of(batch) {
            return Err(StatError::InvalidParameter(
                "ids must hold batch rows of equal length",
            ));
        }
        let s = ids.len() / batch;
        if s > self.cfg.max_len {
            return Err(StatError::InvalidParameter("text longer than max_len"));
        }
        self.ids.clear();
        self.ids.extend(ids.iter().map(|&i| i as usize));
        self.pos.clear();
        for _ in 0..batch {
            self.pos.extend(0..s);
        }
        self.segs.clear();
        match segments {
            Some(g) if g.len() == ids.len() => self.segs.extend(g.iter().map(|&i| i as usize)),
            Some(g) => {
                return Err(StatError::DimensionMismatch {
                    expected: ids.len(),
                    found: g.len(),
                })
            }
            None => self.segs.resize(ids.len(), 0),
        }
        self.keep.clear();
        self.keep.extend(ids.iter().map(|&i| i != self.pad_id));
        // A row of nothing but padding still attends to its first token.
        for row in self.keep.chunks_mut(s) {
            if !row.contains(&true) {
                if let Some(f) = row.first_mut() {
                    *f = true;
                }
            }
        }
        let w = self.words.lookup(tape, &self.ids)?;
        let p = self.positions.lookup(tape, &self.pos)?;
        let t = self.types.lookup(tape, &self.segs)?;
        let z = tape.add(w, p)?;
        let z = tape.add(z, t)?;
        let z = tape.reshape(z, &[batch, s, self.cfg.dim])?;
        let mut z = self.norm.forward(tape, z)?;
        if let Some(d) = &mut self.drop {
            z = d.forward(tape, z)?;
        }
        for l in &mut self.layers {
            z = l.forward_masked(tape, z, Some(&self.keep))?;
        }
        Ok(z)
    }

    /// The pooled `[CLS]` vector, `[batch, dim]`.
    pub fn features<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        ids: &[u32],
        batch: usize,
    ) -> Result<Var> {
        let z = self.encode(tape, ids, batch, None)?;
        let cls = tape.narrow(z, 1, 0, 1)?;
        let cls = tape.reshape(cls, &[batch, self.cfg.dim])?;
        let p = self.pooler.forward(tape, cls)?;
        tape.tanh(p)
    }

    /// Class logits, `[batch, classes]`.
    pub fn logits<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        ids: &[u32],
        batch: usize,
    ) -> Result<Var> {
        let mut f = self.features(tape, ids, batch)?;
        if let Some(d) = &mut self.drop {
            f = d.forward(tape, f)?;
        }
        self.head.forward(tape, f)
    }

    /// Replaces the head (call on a tape holding only parameters); the
    /// old head is frozen.
    pub fn set_head<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        classes: usize,
        rng: &mut Rng,
    ) -> Result<()> {
        let old = <Linear as Module<T>>::params(&self.head);
        self.head = Linear::new(tape, self.cfg.dim, classes, rng)?;
        for p in old {
            tape.set_trainable(p, false)?;
        }
        Ok(())
    }

    /// The head's parameters.
    pub fn head_params<T: Float>(&self) -> Vec<Var> {
        <Linear as Module<T>>::params(&self.head)
    }

    /// Dropout on (training) or off.
    pub fn set_training<T: Float>(&mut self, on: bool) {
        if let Some(d) = &mut self.drop {
            <Dropout as Module<T>>::set_training(d, on);
        }
        for l in &mut self.layers {
            <TransformerBlock as Module<T>>::set_training(l, on);
        }
    }
}

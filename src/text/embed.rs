//! Text encoders made for search, read from `.mim` files.

use super::{Tokenizer, Unigram, CLS, PAD, SEP};
use crate::engine::{Attention, DType, EOp, Engine, Lazy, Mark, Tape};
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::model::parts::{
    gelu, join, rotate, split, unit, whole, Keys, Linear, Norm, Weight, Weights,
};
use mim::{MetadataView, ValueRef};
use std::path::Path;

/// How many texts run at once.
const BATCH: usize = 16;
/// Lengths are rounded up to a multiple of this, so that fewer shapes of
/// steps are recorded.
const ROUND: usize = 8;
/// Recorded steps to keep, and the memory that they may take before they
/// are dropped.
const STEPS: usize = 48;
const ROOM: usize = 512 << 20;

fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::BadModel(what))
}

/// How the vectors of a text's tokens become one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pooling {
    /// Their mean.
    Mean,
    /// That of the first token.
    First,
    /// A re-ranker's: a score of a pair of texts, not a vector.
    Rank,
}

/// The architectures of encoders.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EncoderArch {
    /// BERT and XLM-RoBERTa.
    Bert,
    /// Nomic BERT, which turns positions rather than adding them.
    NomicBert,
}

/// The shape of an [`Encoder`].
#[derive(Clone, PartialEq, Debug)]
pub struct EncoderConfig {
    /// The architecture.
    pub arch: EncoderArch,
    /// Features of each token's vector.
    pub dim: usize,
    /// Layers.
    pub layers: usize,
    /// Heads of attention.
    pub heads: usize,
    /// Features between the two products of a feed-forward layer.
    pub hidden: usize,
    /// The most tokens that a text may have.
    pub context: usize,
    /// Types of tokens: 2 for BERT, 1 for XLM-RoBERTa, or none.
    pub types: usize,
    /// The first position's id.
    pub position_offset: usize,
    /// Added to the variance in layer normalizations.
    pub eps: f64,
    /// How tokens' vectors become one.
    pub pooling: Pooling,
    /// The base of the rotation's frequencies.
    pub rope_base: f64,
    /// Text put before queries.
    pub query_prompt: String,
    /// Text put before documents.
    pub document_prompt: String,
}

impl EncoderConfig {
    fn read(md: MetadataView<'_>) -> Result<Self> {
        let name = md.get_str("general.architecture").unwrap_or("");
        let arch = match name {
            "bert" => EncoderArch::Bert,
            "nomic-bert" => EncoderArch::NomicBert,
            _ => return Err(StatError::Unsupported("another architecture")),
        };
        let nomic = arch == EncoderArch::NomicBert;
        let k = &mut Keys::new(md, name);
        let c = Self {
            arch,
            dim: k.int("embedding_length", None, 1..=1 << 16)?,
            layers: k.int("block_count", None, 1..=1 << 8)?,
            heads: k.int("attention.head_count", None, 1..=1 << 16)?,
            hidden: k.int("feed_forward_length", None, 1..=1 << 18)?,
            context: k.int("context_length", Some(512), 4..=1 << 16)?,
            types: k.int("token_type_count", Some(2), 0..=1 << 10)?,
            position_offset: k.int("position_offset", Some(0), 0..=1 << 10)?,
            eps: k.float("attention.layer_norm_epsilon", 1e-12)?,
            pooling: match k.int("pooling_type", Some(2 - usize::from(nomic)), 1..=4)? {
                1 => Pooling::Mean,
                2 => Pooling::First,
                4 => Pooling::Rank,
                _ => return bad("a pooling of an unknown type"),
            },
            rope_base: k.float("rope.freq_base", 1000.0)?,
            query_prompt: text(k, "query_prompt"),
            document_prompt: text(k, "document_prompt"),
        };
        let fits =
            c.dim.is_multiple_of(c.heads) && !(nomic && !(c.dim / c.heads).is_multiple_of(2));
        if !fits || c.eps >= 1.0 || c.rope_base <= 1.0 {
            return bad("the hyperparameters of an encoder do not fit together");
        }
        Ok(c)
    }
}

fn text(k: &mut Keys<'_>, key: &str) -> String {
    match k.get(key) {
        Some(ValueRef::String(s)) => s.to_owned(),
        _ => String::new(),
    }
}

/// The tokenizer of a file, and the ids of the tokens around a text.
#[derive(Clone, Debug)]
struct Pieces {
    kind: Kind,
    size: usize,
    cls: u32,
    sep: u32,
    pad: u32,
}

#[derive(Clone, Debug)]
enum Kind {
    Word(Tokenizer),
    Unigram(Unigram),
}

impl Pieces {
    fn read(md: MetadataView<'_>) -> Result<Self> {
        let Some(ValueRef::Strings(all)) = md.get("tokenizer.ggml.tokens") else {
            return bad("the file has no tokens");
        };
        let tokens: Vec<&str> = all.iter().collect();
        let size = tokens.len();
        if size == 0 || size != all.len() || u32::try_from(size).is_err() {
            return bad("the file has no tokens");
        }
        let id = |key: &str, default: Option<u32>| -> Result<u32> {
            let Some(v) = md.get(&format!("tokenizer.ggml.{key}")) else {
                return default.ok_or(StatError::BadModel("a special token is missing"));
            };
            let n = whole(v).and_then(|n| u32::try_from(n).ok());
            n.filter(|&n| (n as usize) < size)
                .ok_or(StatError::BadModel("a special token is no token"))
        };
        match md.get_str("tokenizer.ggml.model").unwrap_or("") {
            "bert" => {
                let lower = md.get("tokenizer.ggml.lowercase");
                let t = Tokenizer::new(&tokens).cased(lower == Some(ValueRef::Bool(false)));
                if t.len() != size {
                    return bad("the vocabulary lacks a special token, or has one twice");
                }
                Ok(Self {
                    cls: id("cls_token_id", Some(t.id(CLS)))?,
                    sep: id("seperator_token_id", Some(t.id(SEP)))?,
                    pad: id("padding_token_id", Some(t.id(PAD)))?,
                    kind: Kind::Word(t),
                    size,
                })
            }
            "t5" => {
                let scores: Vec<f64> = match md.get("tokenizer.ggml.scores") {
                    Some(ValueRef::Floats(s)) => s.floats().collect(),
                    _ => return bad("the file has no scores of its tokens"),
                };
                let special: Vec<u32> = ["cls", "seperator", "padding", "mask", "bos", "eos"]
                    .iter()
                    .filter_map(|k| id(&format!("{k}_token_id"), None).ok())
                    .collect();
                let t = Unigram::new(&tokens, &scores, id("unknown_token_id", None)?, &special)
                    .map_err(|_| StatError::BadModel("the scores do not fit the tokens"))?;
                let bare = md.get("tokenizer.ggml.add_space_prefix") == Some(ValueRef::Bool(false));
                Ok(Self {
                    cls: id("cls_token_id", None)?,
                    sep: id("seperator_token_id", None)?,
                    pad: id("padding_token_id", None)?,
                    kind: Kind::Unigram(t.space_first(!bare)),
                    size,
                })
            }
            _ => Err(StatError::Unsupported("another tokenizer")),
        }
    }

    /// Appends the first `most` ids of the tokens of `s`.
    fn encode(&self, s: &str, most: usize, out: &mut Vec<u32>) {
        match &self.kind {
            Kind::Word(t) => t.each_id(s, most, &mut |i| out.push(i)),
            Kind::Unigram(t) => t.encode_into(s, most, out),
        }
    }

    /// Whether two separators stand between a pair, as RoBERTa's.
    fn double(&self) -> bool {
        matches!(self.kind, Kind::Unigram(_))
    }
}

/// The products of an attention.
#[derive(Clone, Copy, Debug)]
enum Heads {
    /// Of queries, keys and values.
    Each([Linear; 3]),
    /// Of all three at once.
    Fused(Linear),
}

/// A layer that normalizes after each of its halves.
#[derive(Clone, Copy, Debug)]
struct Layer {
    heads: Heads,
    out: Linear,
    norm: [Norm; 2],
    up: Linear,
    gate: Option<Linear>,
    down: Linear,
}

#[derive(Debug)]
struct Net {
    words: Weight,
    positions: Option<Weight>,
    types: Option<Weight>,
    norm: Norm,
    layers: Vec<Layer>,
    /// A re-ranker's head.
    score: Option<[Linear; 2]>,
}

impl Net {
    fn new(map: &Map, g: &mut Engine, c: &EncoderConfig, tokens: usize) -> Result<Self> {
        let w = Weights::new(map)?;
        // The weights may be under the model's name, as they are in a
        // checkpoint of a classifier.
        const WORDS: &str = "embeddings.word_embeddings.weight";
        let prefix = w.f.tensors().find_map(|t| {
            let i = t.name.find(WORDS)?;
            Some(t.name[..i].to_owned())
        });
        let prefix = prefix.unwrap_or_default();
        let (p, d) = (&prefix, c.dim);
        let name = format!("{p}{WORDS}");
        let rows = match w.dims(&name).as_deref() {
            Some(&[n, _]) if n >= tokens => n,
            _ => return bad("the table of embeddings does not fit the tokens"),
        };
        let words = w.get(g, &name, &[rows, d])?;
        let types = if c.types > 0 {
            let name = format!("{p}embeddings.token_type_embeddings.weight");
            Some(w.get(g, &name, &[c.types, d])?)
        } else {
            None
        };
        let (positions, norm);
        let mut layers = Vec::with_capacity(c.layers);
        if c.arch == EncoderArch::Bert {
            let name = format!("{p}embeddings.position_embeddings.weight");
            positions = Some(w.get(g, &name, &[c.context + c.position_offset, d])?);
            norm = w.norm(g, &format!("{p}embeddings.LayerNorm"), d, c.eps)?;
            for i in 0..c.layers {
                let at = |s: &str| format!("{p}encoder.layer.{i}.{s}");
                let mut one = |s: &str, shape| w.linear(g, &at(s), shape, true);
                layers.push(Layer {
                    heads: Heads::Each([
                        one("attention.self.query", [d, d])?,
                        one("attention.self.key", [d, d])?,
                        one("attention.self.value", [d, d])?,
                    ]),
                    out: one("attention.output.dense", [d, d])?,
                    up: one("intermediate.dense", [c.hidden, d])?,
                    down: one("output.dense", [d, c.hidden])?,
                    gate: None,
                    norm: [
                        w.norm(g, &at("attention.output.LayerNorm"), d, c.eps)?,
                        w.norm(g, &at("output.LayerNorm"), d, c.eps)?,
                    ],
                });
            }
        } else {
            positions = None;
            norm = w.norm(g, &format!("{p}emb_ln"), d, c.eps)?;
            for i in 0..c.layers {
                let at = |s: &str| format!("{p}encoder.layers.{i}.{s}");
                let mut one = |s: &str, shape| w.linear(g, &at(s), shape, false);
                layers.push(Layer {
                    heads: Heads::Fused(one("attn.Wqkv", [3 * d, d])?),
                    out: one("attn.out_proj", [d, d])?,
                    up: one("mlp.fc11", [c.hidden, d])?,
                    gate: Some(one("mlp.fc12", [c.hidden, d])?),
                    down: one("mlp.fc2", [d, c.hidden])?,
                    norm: [
                        w.norm(g, &at("norm1"), d, c.eps)?,
                        w.norm(g, &at("norm2"), d, c.eps)?,
                    ],
                });
            }
        }
        let score = if c.pooling != Pooling::Rank {
            None
        } else if w.has("classifier.out_proj.weight") {
            Some([
                w.linear(g, "classifier.dense", [d, d], true)?,
                w.linear(g, "classifier.out_proj", [1, d], true)?,
            ])
        } else {
            Some([
                w.linear(g, &format!("{p}pooler.dense"), [d, d], true)?,
                w.linear(g, "classifier", [1, d], true)?,
            ])
        };
        Ok(Self {
            words,
            positions,
            types,
            norm,
            layers,
            score,
        })
    }

    fn layer(
        &self,
        g: &mut Engine,
        l: &Layer,
        x: Lazy,
        heads: usize,
        mask: Lazy,
        turn: Option<[Lazy; 2]>,
    ) -> Result<Lazy> {
        let s = g.shape(x)?;
        let [mut q, mut k, v] = match &l.heads {
            Heads::Each(p) => [p[0].run(g, x)?, p[1].run(g, x)?, p[2].run(g, x)?],
            Heads::Fused(p) => {
                let y = p.run(g, x)?;
                let part =
                    |g: &mut Engine, i: usize| g.shrink(y, &[0, 0, i * s[2]], &[s[0], s[1], s[2]]);
                [part(g, 0)?, part(g, 1)?, part(g, 2)?]
            }
        };
        (q, k) = (split(g, q, heads)?, split(g, k, heads)?);
        let v = split(g, v, heads)?;
        if let Some(t) = turn {
            let half = s[2] / heads / 2;
            q = rotate(g, q, t, half, false)?;
            k = rotate(g, k, t, half, false)?;
        }
        let how = Attention {
            mask: Some(mask),
            ..Attention::default()
        };
        let a = g.attention(q, k, v, how)?;
        let a = join(g, a)?;
        let a = l.out.run(g, a)?;
        let x = g.add(x, a)?;
        let x = l.norm[0].run(g, x)?;
        let h = l.up.run(g, x)?;
        let h = match &l.gate {
            Some(gate) => {
                let y = gate.run(g, x)?;
                let y = g.fast(EOp::Silu, y)?;
                g.mul(h, y)?
            }
            None => gelu(g, h)?,
        };
        let h = l.down.run(g, h)?;
        let x = g.add(x, h)?;
        l.norm[1].run(g, x)
    }
}

/// A recorded run of `n` texts of `s` tokens, and its inputs.
#[derive(Debug)]
struct Step {
    shape: [usize; 2],
    ids: Lazy,
    types: Option<Lazy>,
    places: Option<Lazy>,
    mask: Lazy,
    share: Option<Lazy>,
    out: Lazy,
    tape: Tape,
}

/// The tokens of a text or a pair, in the list of all.
#[derive(Clone, Copy, Debug)]
struct Row {
    from: usize,
    len: usize,
    /// Where the second text of a pair starts.
    second: usize,
}

/// Buffers used again.
#[derive(Debug, Default)]
struct Buffers {
    text: String,
    tokens: Vec<u32>,
    pair: [Vec<u32>; 2],
    rows: Vec<Row>,
    order: Vec<u32>,
    ids: Vec<i32>,
    types: Vec<i32>,
    places: Vec<i32>,
    mask: Vec<f32>,
    share: Vec<f32>,
}

/// A text encoder made for search: an embedding model, which turns a text
/// into a vector whose dot product with another's says how alike their
/// meanings are (BGE, E5, GTE, MiniLM, Nomic Embed), or a re-ranker, which
/// reads a question and a passage together and scores how well one answers
/// the other (the MS MARCO cross-encoders, BGE Reranker).
///
/// mimir's `mim-import` writes such files from Hugging Face checkpoints.
/// Texts run in batches of like lengths, whatever their order. Once it has
/// run with as many texts of such lengths, it allocates nothing.
///
/// ```no_run
/// use ferrostat::text::Encoder;
///
/// # fn main() -> ferrostat::Result<()> {
/// let mut m = Encoder::open("bge-small.mim")?;
/// let q = m.embed_queries(&["where is my order?"])?;
/// let d = m.embed_documents(&["Orders arrive in three days.", "Pay by card."])?;
/// let score = |d: &[f32]| q.iter().zip(d).map(|(a, b)| a * b).sum::<f32>();
/// println!("{:?}", d.chunks_exact(m.width()).map(score).collect::<Vec<_>>());
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Encoder {
    file: Map,
    cfg: EncoderConfig,
    pieces: Pieces,
    net: Net,
    g: Engine,
    /// The end of the weights in the engine.
    base: Mark,
    steps: Vec<Step>,
    buf: Buffers,
}

impl Encoder {
    /// The encoder of the file at `path`, read into memory.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the file cannot be read, and as
    /// [`from_map`](Self::from_map).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_map(Map::read(path)?)
    }

    /// The encoder of a file in memory. Weights of 32-bit and 16-bit floats
    /// are read where they are; others are decoded.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the file is damaged or lacks something,
    /// and [`StatError::Unsupported`] if it is of another kind of model.
    pub fn from_map(map: Map) -> Result<Self> {
        let f = mim::File::parse(map.bytes()).map_err(crate::model::file_error)?;
        let md = f.metadata().map_err(crate::model::file_error)?;
        let cfg = EncoderConfig::read(md)?;
        let pieces = Pieces::read(md)?;
        let mut g = Engine::new();
        let net = Net::new(&map, &mut g, &cfg, pieces.size)?;
        Ok(Self {
            file: map,
            cfg,
            pieces,
            net,
            base: g.mark(),
            g,
            steps: Vec::new(),
            buf: Buffers::default(),
        })
    }

    /// Another encoder of the same file in memory, for another thread.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    pub fn fork(&self) -> Result<Self> {
        let mut m = Self::from_map(self.file.clone())?;
        m.cfg = self.cfg.clone();
        Ok(m)
    }

    /// The encoder's shape.
    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        &self.cfg
    }

    /// Changes how an embedding model's token vectors become one, where the
    /// file has it wrong.
    ///
    /// # Errors
    ///
    /// [`StatError::Unsupported`] for a re-ranker, or to make one.
    pub fn set_pooling(&mut self, p: Pooling) -> Result<()> {
        if self.reranks() || p == Pooling::Rank {
            return Err(StatError::Unsupported("another pooling of a re-ranker"));
        }
        self.cfg.pooling = p;
        self.clear()
    }

    /// Whether it scores pairs of texts and does not embed them.
    #[must_use]
    pub fn reranks(&self) -> bool {
        self.cfg.pooling == Pooling::Rank
    }

    /// The length of an embedding.
    #[must_use]
    pub fn width(&self) -> usize {
        self.cfg.dim
    }

    /// The number of tokens of `text`, without the special ones. An encoder
    /// reads up to [`context`](EncoderConfig::context) of them, special
    /// ones included.
    #[must_use]
    pub fn tokens(&self, text: &str) -> usize {
        let mut ids = Vec::new();
        self.pieces.encode(text, usize::MAX, &mut ids);
        ids.len()
    }

    /// The embeddings of texts to search with, each after the model's
    /// query prompt: see [`embed_into`](Self::embed_into).
    ///
    /// # Errors
    ///
    /// As [`embed_into`](Self::embed_into).
    pub fn embed_queries<S: AsRef<str>>(&mut self, texts: &[S]) -> Result<Vec<f32>> {
        let prompt = self.cfg.query_prompt.clone();
        self.embed(texts, &prompt)
    }

    /// The embeddings of texts to search for, each after the model's
    /// document prompt: see [`embed_into`](Self::embed_into).
    ///
    /// # Errors
    ///
    /// As [`embed_into`](Self::embed_into).
    pub fn embed_documents<S: AsRef<str>>(&mut self, texts: &[S]) -> Result<Vec<f32>> {
        let prompt = self.cfg.document_prompt.clone();
        self.embed(texts, &prompt)
    }

    /// The embeddings of `texts`, each after `prompt`: see
    /// [`embed_into`](Self::embed_into).
    ///
    /// # Errors
    ///
    /// As [`embed_into`](Self::embed_into).
    pub fn embed<S: AsRef<str>>(&mut self, texts: &[S], prompt: &str) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.embed_into(texts, prompt, &mut out)?;
        Ok(out)
    }

    /// Writes the embeddings of `texts`, each after `prompt`, to `out`,
    /// `[texts, width]`. Each is of length 1. What of a text is past the
    /// model's context is left out.
    ///
    /// # Errors
    ///
    /// [`StatError::Unsupported`] for a re-ranker.
    pub fn embed_into<S: AsRef<str>>(
        &mut self,
        texts: &[S],
        prompt: &str,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        if self.reranks() {
            return Err(StatError::Unsupported("embeddings of a re-ranker"));
        }
        let (b, p) = (&mut self.buf, &self.pieces);
        b.tokens.clear();
        b.rows.clear();
        for t in texts {
            let from = b.tokens.len();
            b.tokens.push(p.cls);
            let most = self.cfg.context - 2;
            if prompt.is_empty() {
                p.encode(t.as_ref(), most, &mut b.tokens);
            } else {
                b.text.clear();
                b.text.push_str(prompt);
                b.text.push_str(t.as_ref());
                p.encode(&b.text, most, &mut b.tokens);
            }
            b.tokens.push(p.sep);
            let len = b.tokens.len() - from;
            let second = len;
            b.rows.push(Row { from, len, second });
        }
        let d = self.cfg.dim;
        let size = texts.len().checked_mul(d).ok_or(StatError::MemoryBudget)?;
        out.clear();
        out.resize(size, 0.0);
        self.run(d, &mut |i, v| unit(v, &mut out[i * d..(i + 1) * d]))
    }

    /// How well each of `passages` answers `query`: the higher the better.
    /// These are logits, which [`chance`] maps to between 0 and 1.
    ///
    /// # Errors
    ///
    /// [`StatError::Unsupported`] unless the model is a re-ranker.
    pub fn rank<S: AsRef<str>>(&mut self, query: &str, passages: &[S]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.rank_into(query, passages, &mut out)?;
        Ok(out)
    }

    /// As [`rank`](Self::rank), writing the scores to `out`.
    ///
    /// # Errors
    ///
    /// As [`rank`](Self::rank).
    pub fn rank_into<S: AsRef<str>>(
        &mut self,
        query: &str,
        passages: &[S],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        if !self.reranks() {
            return Err(StatError::Unsupported("scores of an embedding model"));
        }
        let (buf, p) = (&mut self.buf, &self.pieces);
        let most = self.cfg.context - 3 - usize::from(p.double());
        let [a, b] = &mut buf.pair;
        a.clear();
        // Tokens past those that would fit alone are cut in any case.
        p.encode(query, usize::MAX, a);
        buf.tokens.clear();
        buf.rows.clear();
        for t in passages {
            b.clear();
            p.encode(t.as_ref(), usize::MAX, b);
            let (na, nb) = fit(a.len(), b.len(), most);
            let from = buf.tokens.len();
            let v = &mut buf.tokens;
            v.push(p.cls);
            v.extend_from_slice(&a[..na]);
            v.push(p.sep);
            if p.double() {
                v.push(p.sep);
            }
            let second = v.len() - from;
            v.extend_from_slice(&b[..nb]);
            v.push(p.sep);
            let len = v.len() - from;
            buf.rows.push(Row { from, len, second });
        }
        out.clear();
        out.resize(passages.len(), 0.0);
        self.run(1, &mut |i, v| out[i] = v[0])
    }

    /// Runs all rows, and gives each one's result of `width` numbers.
    #[allow(clippy::cast_possible_truncation)]
    fn run(&mut self, width: usize, give: &mut dyn FnMut(usize, &[f32])) -> Result<()> {
        let n = self.buf.rows.len();
        if u32::try_from(n).is_err() {
            return Err(StatError::MemoryBudget);
        }
        // Texts of like lengths together, so that little is padded.
        let mut order = std::mem::take(&mut self.buf.order);
        order.clear();
        order.extend(0..n as u32);
        let rows = &self.buf.rows;
        order.sort_unstable_by_key(|&i| (rows[i as usize].len, i));
        let mut r = Ok(());
        for part in order.chunks(BATCH) {
            r = self.batch(part).and_then(|out| {
                let y = self.g.read(out)?;
                for (&i, y) in part.iter().zip(y.chunks_exact(width)) {
                    give(i as usize, y);
                }
                Ok(())
            });
            if r.is_err() {
                break;
            }
        }
        self.buf.order = order;
        r
    }

    /// Runs the rows `part` at once.
    #[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
    fn batch(&mut self, part: &[u32]) -> Result<Lazy> {
        let row = |b: &Buffers, i: &u32| b.rows[*i as usize];
        let longest = part.iter().map(|i| row(&self.buf, i).len).max();
        let s = longest.unwrap_or(1).next_multiple_of(ROUND);
        let shape = [part.len(), s.min(self.cfg.context)];
        let s = shape[1];
        let i = match self.steps.iter().position(|t| t.shape == shape) {
            Some(i) => i,
            None => {
                if self.steps.len() >= STEPS || self.g.memory() > ROOM {
                    self.clear()?;
                }
                let mark = self.g.mark();
                match self.record(shape) {
                    Ok(t) => self.steps.push(t),
                    Err(e) => {
                        self.g.release(mark)?;
                        return Err(e);
                    }
                }
                self.steps.len() - 1
            }
        };
        let (b, first) = (&mut self.buf, self.cfg.position_offset as i32);
        for v in [&mut b.ids, &mut b.types, &mut b.places] {
            v.clear();
        }
        b.mask.clear();
        b.share.clear();
        for i in part {
            let r = b.rows[*i as usize];
            let t = &b.tokens[r.from..r.from + r.len];
            let end = b.ids.len() + s;
            b.ids.extend(t.iter().map(|&t| t as i32));
            b.ids.resize(end, self.pieces.pad as i32);
            b.places.extend((0..r.len as i32).map(|j| first + j));
            b.places.resize(end, (first - 1).max(0));
            b.types.resize(end - s + r.second, 0);
            b.types
                .resize(end - s + r.len, i32::from(self.cfg.types > 1));
            b.types.resize(end, 0);
            b.mask.resize(end - s + r.len, 0.0);
            b.mask.resize(end, f32::NEG_INFINITY);
            b.share.resize(end - s + r.len, 1.0 / r.len as f32);
            b.share.resize(end, 0.0);
        }
        let t = &self.steps[i];
        self.g.set_i32(t.ids, &b.ids)?;
        if let Some(v) = t.types {
            self.g.set_i32(v, &b.types)?;
        }
        if let Some(v) = t.places {
            self.g.set_i32(v, &b.places)?;
        }
        self.g.set(t.mask, &b.mask)?;
        if let Some(v) = t.share {
            self.g.set(v, &b.share)?;
        }
        self.g.replay(&t.tape)?;
        Ok(t.out)
    }

    fn clear(&mut self) -> Result<()> {
        self.steps.clear();
        self.g.release(self.base)?;
        self.g.trim();
        Ok(())
    }

    /// Builds and runs a step of `n` texts of `s` tokens, and records it.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn record(&mut self, [n, s]: [usize; 2]) -> Result<Step> {
        let (g, net, c) = (&mut self.g, &self.net, &self.cfg);
        let ids = g.zeroed(DType::I32, &[n * s])?;
        let mask = g.zeroed(DType::F32, &[n, 1, 1, s])?;
        let mut x = net.words.rows(g, ids)?;
        let mut more = |g: &mut Engine, table: &Option<Weight>| -> Result<Option<Lazy>> {
            let Some(w) = table else {
                return Ok(None);
            };
            let ids = g.zeroed(DType::I32, &[n * s])?;
            let y = w.rows(g, ids)?;
            x = g.add(x, y)?;
            Ok(Some(ids))
        };
        let types = more(g, &net.types)?;
        let places = more(g, &net.positions)?;
        let mut x = g.reshape(x, &[n, s, c.dim])?;
        x = net.norm.run(g, x)?;
        let turn = if c.arch == EncoderArch::NomicBert {
            let half = c.dim / c.heads / 2;
            let angle = |i: usize| {
                let f = c
                    .rope_base
                    .powf(-((2 * (i % half)) as f64) / (2 * half) as f64);
                (i / half) as f64 * f
            };
            let cos: Vec<f32> = (0..s * half).map(|i| angle(i).cos() as f32).collect();
            let sin: Vec<f32> = (0..s * half).map(|i| angle(i).sin() as f32).collect();
            Some([g.data(&cos, &[s, half])?, g.data(&sin, &[s, half])?])
        } else {
            None
        };
        for l in &net.layers {
            x = net.layer(g, l, x, c.heads, mask, turn)?;
        }
        let mut share = None;
        let y = if c.pooling == Pooling::Mean {
            let w = g.zeroed(DType::F32, &[n, s, 1])?;
            share = Some(w);
            let y = g.mul(x, w)?;
            g.sum(y, &[1])?
        } else {
            let y = g.shrink(x, &[0, 0, 0], &[n, 1, c.dim])?;
            g.reshape(y, &[n, c.dim])?
        };
        let y = match &net.score {
            Some([pool, score]) => {
                let y = pool.run(g, y)?;
                let y = g.fast(EOp::Tanh, y)?;
                score.run(g, y)?
            }
            None => y,
        };
        let size = g.shape(y)?.numel();
        let out = g.reshape(y, &[size])?;
        let tape = g.record_step(&[out])?;
        Ok(Step {
            shape: [n, s],
            ids,
            types,
            places,
            mask,
            share,
            out,
            tape,
        })
    }
}

/// How many of `a` and `b` tokens to keep of a pair, cutting the longer one
/// first until `most` are left.
fn fit(a: usize, b: usize, most: usize) -> (usize, usize) {
    if a + b <= most {
        return (a, b);
    }
    // Both down to a level, the second being the shorter by one if they
    // meet at an odd number.
    let half = most / 2;
    if a <= half {
        (a, most - a)
    } else if b <= half {
        (most - b, b)
    } else {
        (most - half, half)
    }
}

/// Maps a re-ranker's score to a chance between 0 and 1.
#[must_use]
pub fn chance(score: f32) -> f32 {
    1.0 / (1.0 + (-score).exp())
}

#[cfg(test)]
mod tests {
    use super::fit;

    /// mimir's loop, a token at a time.
    fn slow(mut a: usize, mut b: usize, most: usize) -> (usize, usize) {
        while a + b > most {
            if a > b {
                a -= 1;
            } else {
                b -= 1;
            }
        }
        (a, b)
    }

    #[test]
    fn pairs_are_cut_as_one_token_at_a_time() {
        for a in 0..40 {
            for b in 0..40 {
                for most in 0..45 {
                    assert_eq!(fit(a, b, most), slow(a, b, most), "{a} {b} {most}");
                }
            }
        }
    }
}

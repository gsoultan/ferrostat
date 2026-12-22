//! Language models read from files, on the lazy engine.

use super::adapt::Pairs;
use super::net::{Arch, Held, Net, Pass, Sees, Turn};
use super::{LlmConfig, Sampler};
use crate::engine::{DType, Engine, Lazy, Mark, Tape};
use crate::error::{Result, StatError};
use crate::map::Map;
use std::path::Path;

/// Tokens of a prompt that run at once, at most. Fewer run in powers of
/// two, so that there are few shapes of steps to record.
const CHUNK: usize = 64;
/// Predicted positions whose logits are computed at once by
/// [`Pretrained::score`].
const ROWS: usize = 128;

const VOCAB: StatError = StatError::InvalidParameter("token out of the vocabulary");

/// The caches of a model, and the steps recorded for them.
#[derive(Debug)]
struct Cache {
    capacity: usize,
    len: usize,
    kv: Vec<[Lazy; 2]>,
    steps: Vec<Step>,
    /// The logits of the last step.
    out: Option<Lazy>,
}

/// A recorded step of `n` tokens, and its inputs.
#[derive(Debug)]
struct Step {
    n: usize,
    /// It reads embeddings, not tokens.
    plain: bool,
    /// It gives the logits of every token, not of the last alone.
    all: bool,
    input: Lazy,
    at: Lazy,
    turn: [Turn; 2],
    mask: [Lazy; 2],
    out: Lazy,
    tape: Tape,
}

/// What a model reads: tokens, or vectors in the place of theirs.
#[derive(Clone, Copy)]
enum Input<'a> {
    Tokens(&'a [u32]),
    /// `[positions, embed]`, and `embed`.
    Vectors(&'a [f32], usize),
}

impl<'a> Input<'a> {
    fn len(self) -> usize {
        match self {
            Self::Tokens(t) => t.len(),
            Self::Vectors(x, e) => x.len() / e.max(1),
        }
    }

    fn split_at(self, n: usize) -> [Self; 2] {
        match self {
            Self::Tokens(t) => {
                let (a, b) = t.split_at(n);
                [Self::Tokens(a), Self::Tokens(b)]
            }
            Self::Vectors(x, e) => {
                let (a, b) = x.split_at(n * e);
                [Self::Vectors(a, e), Self::Vectors(b, e)]
            }
        }
    }
}

/// How well a model predicts tokens, as [`Pretrained::score`] finds it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Score {
    /// The mean cross-entropy, in nats.
    pub loss: f64,
    /// How many of the tokens were the model's likeliest.
    pub right: usize,
    /// How many tokens were predicted.
    pub total: usize,
}

/// A language model of a `.mim` file with its weights in the types of the
/// file, quantized or not, which are read where the file lies in memory.
///
/// [`feed`](Self::feed) runs tokens with key and value caches, for
/// generation. [`hidden`](Self::hidden), [`score`](Self::score) and
/// [`embedding`](Self::embedding) run whole sequences at once.
/// [`add_lora`](Self::add_lora) and [`backward`](Self::backward) fine-tune
/// it through the frozen weights.
///
/// ```no_run
/// use ferrostat::llm::{Pretrained, Sampler};
///
/// # fn main() -> ferrostat::Result<()> {
/// let mut llm = Pretrained::open("model.mim")?;
/// llm.start(2048)?;
/// let mut sampler = Sampler::new(0.7, 40, 0.95, 1)?;
/// let mut out = Vec::new();
/// llm.generate(&[1, 5, 9], 100, &mut sampler, None, &mut out)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Pretrained {
    pub(super) file: Map,
    pub(super) net: Net,
    pub(super) g: Engine,
    /// The end of the weights in the engine.
    base: Mark,
    pub(super) pairs: Pairs,
    cache: Option<Cache>,
    /// Weights, and the inputs of blocks, are kept in 16 bits.
    pub(super) half: bool,
    recompute: bool,
    ids: Vec<i32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    mask: Vec<f32>,
}

impl Pretrained {
    /// The model of the file at `path`, read into memory.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the file cannot be read, and as
    /// [`from_map`](Self::from_map).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_map(Map::read(path)?)
    }

    /// The model of a file in memory. One mapped by [`Map::open`] is read
    /// page by page as its weights are first used, and shared with other
    /// processes.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the file is damaged or lacks a weight,
    /// and [`StatError::Unsupported`] for another architecture than those
    /// of [`Arch`].
    pub fn from_map(map: Map) -> Result<Self> {
        let mut g = Engine::new();
        let net = Net::new(&map, &mut g)?;
        Ok(Self::with(map, net, g, Pairs::default()))
    }

    fn with(file: Map, net: Net, g: Engine, pairs: Pairs) -> Self {
        Self {
            file,
            net,
            base: g.mark(),
            g,
            pairs,
            cache: None,
            half: false,
            recompute: false,
            ids: Vec::new(),
            cos: Vec::new(),
            sin: Vec::new(),
            mask: Vec::new(),
        }
    }

    /// Another model that shares this one's weights, with a copy of its
    /// pairs and without its caches: for a second conversation, on this
    /// thread or another.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    pub fn fork(&self) -> Result<Self> {
        let net = self.net.clone();
        let mut m = Self::with(
            self.file.clone(),
            net,
            self.g.beside(),
            self.pairs.duplicate()?,
        );
        (m.half, m.recompute) = (self.half, self.recompute);
        m.rebuild()?;
        Ok(m)
    }

    /// Puts the weights and the pairs, which have changed, on an engine
    /// anew. The caches are gone.
    pub(super) fn rebuild(&mut self) -> Result<()> {
        let mut g = self.g.beside();
        self.cache = None;
        self.net.each(|w| {
            w.t = w.s.leaf(&mut g)?;
            Ok(())
        })?;
        self.pairs.place(&mut self.net, &mut g)?;
        self.base = g.mark();
        self.g = g;
        Ok(())
    }

    /// The model's shape.
    #[must_use]
    pub fn config(&self) -> &LlmConfig {
        &self.net.cfg
    }

    /// The model's architecture.
    #[must_use]
    pub fn arch(&self) -> Arch {
        self.net.arch
    }

    /// The checked file, for its metadata.
    ///
    /// # Errors
    ///
    /// None in practice: the file was read before.
    pub fn file(&self) -> Result<mim::File<'_>> {
        mim::File::parse(self.file.bytes()).map_err(crate::model::file_error)
    }

    /// The bytes of memory that the model takes, besides the weights that
    /// it reads in the file.
    #[must_use]
    pub fn memory(&self) -> usize {
        self.g.memory()
    }

    // ----- one token after another ---------------------------------------

    /// Starts a text of up to `capacity` tokens: allocates the caches, or
    /// empties those of the same capacity.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for no capacity, and
    /// [`StatError::MemoryBudget`] without memory.
    pub fn start(&mut self, capacity: usize) -> Result<()> {
        if capacity == 0 || i32::try_from(capacity).is_err() {
            return Err(StatError::InvalidParameter("a cache of no positions"));
        }
        if let Some(c) = &mut self.cache {
            if c.capacity == capacity {
                c.len = 0;
                return Ok(());
            }
        }
        self.cache = None;
        self.g.release(self.base)?;
        self.g.trim();
        let c = self.net.cfg;
        let shape = [1, c.kv_heads, capacity, c.head_dim];
        let mut kv = Vec::with_capacity(c.layers);
        for _ in 0..c.layers {
            let new = |g: &mut Engine| g.zeroed(DType::F32, &shape);
            kv.push([new(&mut self.g)?, new(&mut self.g)?]);
        }
        self.cache = Some(Cache {
            capacity,
            len: 0,
            kv,
            steps: Vec::new(),
            out: None,
        });
        Ok(())
    }

    /// The number of tokens that the caches hold at most: that of the last
    /// [`start`](Self::start), or 0 before one.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.capacity)
    }

    /// The number of tokens fed since the [`start`](Self::start).
    #[must_use]
    pub fn position(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.len)
    }

    /// Forgets the tokens from the `len`th on, to go on otherwise.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if fewer were fed.
    pub fn rewind(&mut self, len: usize) -> Result<()> {
        match &mut self.cache {
            Some(c) if len <= c.len => {
                c.len = len;
                Ok(())
            }
            _ => Err(StatError::InvalidParameter("fewer tokens were fed")),
        }
    }

    /// Runs `tokens` after those fed before, and returns the logits of the
    /// token after them, `[vocab]`. Once it has run with a number of
    /// tokens, it allocates nothing.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without tokens,
    /// [`StatError::InvalidParameter`] before a [`start`](Self::start),
    /// past its capacity or for a token that is not in the vocabulary: the
    /// caches are then as before. If the engine fails, the text has to
    /// start again.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.check(tokens)?;
        let out = self.advance(Input::Tokens(tokens), None)?;
        self.g.read(out)
    }

    /// As [`feed`](Self::feed), of vectors in the place of the embeddings
    /// of tokens, `[positions, embed]`: a picture's in a vision-language
    /// model. See [`embed_tokens`](Self::embed_tokens).
    ///
    /// # Errors
    ///
    /// As [`feed`](Self::feed), and [`StatError::DimensionMismatch`] unless
    /// `x` holds whole vectors.
    pub fn feed_vectors(&mut self, x: &[f32]) -> Result<&[f32]> {
        self.positions(x)?;
        let out = self.advance(Input::Vectors(x, self.net.cfg.embed), None)?;
        self.g.read(out)
    }

    /// As [`feed`](Self::feed), and appends to `out` the logits after each
    /// of the tokens, `[tokens, vocab]`.
    ///
    /// # Errors
    ///
    /// As [`feed`](Self::feed).
    pub fn feed_all(&mut self, tokens: &[u32], out: &mut Vec<f32>) -> Result<()> {
        self.check(tokens)?;
        self.advance(Input::Tokens(tokens), Some(out)).map(|_| ())
    }

    /// How many vectors `x` holds.
    fn positions(&self, x: &[f32]) -> Result<usize> {
        let e = self.net.cfg.embed;
        if x.is_empty() {
            return Err(StatError::EmptyInput);
        }
        if !x.len().is_multiple_of(e) {
            return Err(StatError::DimensionMismatch {
                expected: x.len().next_multiple_of(e),
                found: x.len(),
            });
        }
        Ok(x.len() / e)
    }

    fn advance(&mut self, input: Input<'_>, mut all: Option<&mut Vec<f32>>) -> Result<Lazy> {
        let c = self.cache.as_ref();
        let c = c.ok_or(StatError::InvalidParameter("start a text first"))?;
        if input.len() > c.capacity - c.len {
            return Err(StatError::InvalidParameter("the caches are too small"));
        }
        self.sync()?;
        let mut rest = input;
        loop {
            let n = CHUNK.min(1 << rest.len().ilog2());
            let [now, later] = rest.split_at(n);
            let r = self.step(now, all.is_some());
            let Some(c) = &mut self.cache else {
                return Err(StatError::EmptyInput);
            };
            let out = match r {
                Ok(t) => t,
                Err(e) => {
                    // The caches may have been written in part.
                    c.len = 0;
                    return Err(e);
                }
            };
            c.len += n;
            c.out = Some(out);
            if let Some(v) = &mut all {
                v.extend_from_slice(self.g.read(out)?);
            }
            if later.len() == 0 {
                return Ok(out);
            }
            rest = later;
        }
    }

    fn check(&self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(StatError::EmptyInput);
        }
        let v = self.net.cfg.vocab;
        if tokens.iter().any(|&t| t as usize >= v) {
            return Err(VOCAB);
        }
        Ok(())
    }

    /// Runs one step at the caches' position: what differs from the last
    /// of its shape is all in its inputs.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn step(&mut self, input: Input<'_>, all: bool) -> Result<Lazy> {
        let Some(c) = &mut self.cache else {
            return Err(StatError::EmptyInput);
        };
        let n = input.len();
        let plain = matches!(input, Input::Vectors(..));
        let same = |s: &Step| s.n == n && s.all == all && s.plain == plain;
        let i = if let Some(i) = c.steps.iter().position(same) {
            i
        } else {
            let mark = self.g.mark();
            match record(&self.net, &mut self.g, c, n, [all, plain]) {
                Ok(s) => c.steps.push(s),
                Err(e) => {
                    self.g.release(mark)?;
                    return Err(e);
                }
            }
            c.steps.len() - 1
        };
        let s = &c.steps[i];
        match input {
            Input::Tokens(t) => {
                self.ids.clear();
                self.ids.extend(t.iter().map(|&t| t as i32));
                self.g.set_i32(s.input, &self.ids)?;
            }
            Input::Vectors(x, _) => self.g.set(s.input, x)?,
        }
        self.ids.clear();
        self.ids.extend((c.len..c.len + n).map(|p| p as i32));
        self.g.set_i32(s.at, &self.ids)?;
        let kinds = if s.turn[0].cos == s.turn[1].cos { 1 } else { 2 };
        for (k, t) in s.turn.iter().enumerate().take(kinds) {
            self.net
                .angles(k == 1, c.len, n, &mut self.cos, &mut self.sin);
            self.g.set(t.cos, &self.cos)?;
            self.g.set(t.sin, &self.sin)?;
        }
        let kinds = if s.mask[0] == s.mask[1] { 1 } else { 2 };
        for (k, &m) in s.mask.iter().enumerate().take(kinds) {
            let window = if k == 1 { self.net.cfg.window } else { 0 };
            hide(&mut self.mask, c.len, n, c.capacity, window);
            self.g.set(m, &self.mask)?;
        }
        self.g.replay(&s.tape)?;
        Ok(s.out)
    }

    /// Runs `prompt`, then draws up to `most` tokens with `sampler`, each
    /// fed back in, appending them to `out` and stopping after `stop` if it
    /// is drawn.
    ///
    /// # Errors
    ///
    /// As [`feed`](Self::feed), and before running anything if the caches
    /// cannot hold it all.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        most: usize,
        sampler: &mut Sampler,
        stop: Option<u32>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let room = self.cache.as_ref().map_or(0, |c| c.capacity - c.len);
        if prompt.len().saturating_add(most.saturating_sub(1)) > room {
            return Err(StatError::InvalidParameter("the caches are too small"));
        }
        self.feed(prompt)?;
        for i in 0..most {
            let last = self.cache.as_ref().and_then(|c| c.out);
            let last = last.ok_or(StatError::EmptyInput)?;
            let t = sampler.sample(self.g.read(last)?)?;
            let t = u32::try_from(t).map_err(|_| VOCAB)?;
            out.push(t);
            if Some(t) == stop {
                break;
            }
            if i + 1 < most {
                self.feed(&[t])?;
            }
        }
        Ok(())
    }

    // ----- whole sequences -----------------------------------------------

    /// Keeps the inputs of the blocks alone in [`backward`](Self::backward)
    /// and computes each block again on the way back, for about a third
    /// more time and a fraction of the memory.
    pub fn set_recompute(&mut self, on: bool) {
        self.recompute = on;
    }

    /// Before the engine reads the pairs: writes there what an optimizer
    /// changed.
    fn sync(&mut self) -> Result<()> {
        self.pairs.sync(&self.net, &mut self.g)
    }

    /// Runs `f` on a graph that is gone afterwards.
    pub(super) fn briefly<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.sync()?;
        let mark = self.g.mark();
        let r = f(self);
        let done = self.g.release(mark);
        r.and_then(|r| done.map(|()| r))
    }

    /// The rotations and masks of `n` positions from the first on.
    fn pass(&mut self, n: usize) -> Result<Pass> {
        let c = self.net.cfg;
        let half = c.rope_dim / 2;
        let turn = |m: &mut Self, local: bool| -> Result<Turn> {
            m.net.angles(local, 0, n, &mut m.cos, &mut m.sin);
            Ok(Turn {
                cos: m.g.data(&m.cos, &[n, half])?,
                sin: m.g.data(&m.sin, &[n, half])?,
            })
        };
        let global = turn(self, false)?;
        let local = if self.net.two_turns() {
            turn(self, true)?
        } else {
            global
        };
        let mut sees = [Sees::Causal; 2];
        for (k, s) in sees.iter_mut().enumerate() {
            let window = if k == 1 && c.window < n { c.window } else { 0 };
            if window > 0 || c.attn_softcap > 0.0 {
                hide(&mut self.mask, 0, n, n, window);
                *s = Sees::Masked(self.g.data(&self.mask, &[1, 1, n, n])?);
            }
        }
        Ok(Pass {
            turn: [global, local],
            sees,
        })
    }

    #[allow(clippy::cast_possible_wrap)]
    fn embedded(&mut self, tokens: impl Iterator<Item = u32>, shape: [usize; 2]) -> Result<Lazy> {
        self.ids.clear();
        self.ids.extend(tokens.map(|t| t as i32));
        let ids = self.g.data_i32(&self.ids, &[self.ids.len()])?;
        self.net.embedded(&mut self.g, ids, shape)
    }

    /// The output of block `l`, in 16 bits if the model keeps it so.
    fn block(&mut self, l: usize, x: Lazy, p: &Pass) -> Result<Lazy> {
        let x = self.g.cast(x, DType::F32)?;
        let y = self.net.block(&mut self.g, l, x, p, None)?;
        if self.half {
            self.g.cast(y, DType::BF16)
        } else {
            Ok(y)
        }
    }

    /// The graph of all blocks and the final norm.
    fn whole(&mut self, tokens: impl Iterator<Item = u32>, shape: [usize; 2]) -> Result<Lazy> {
        let x = self.embedded(tokens, shape)?;
        self.through(x, shape[1])
    }

    /// [`whole`](Self::whole) from the embeddings of `n` positions on.
    fn through(&mut self, mut x: Lazy, n: usize) -> Result<Lazy> {
        let p = self.pass(n)?;
        for l in 0..self.net.layers.len() {
            x = self.block(l, x, &p)?;
        }
        let x = self.g.cast(x, DType::F32)?;
        self.net.normed(&mut self.g, x)
    }

    /// The output of the last block after the final norm for `batch`
    /// sequences of equal length, `[batch, length, embed]`: what the output
    /// projection turns into logits. A position sees those before it, so a
    /// sequence padded at its end gives at its real positions what it gives
    /// alone.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without tokens, and
    /// [`StatError::InvalidParameter`] for sequences that are not of one
    /// length or a token that is not in the vocabulary.
    pub fn hidden(&mut self, tokens: &[u32], batch: usize) -> Result<Vec<f32>> {
        self.check(tokens)?;
        if batch == 0 || !tokens.len().is_multiple_of(batch) {
            return Err(StatError::InvalidParameter(
                "tokens must hold batch rows of equal length",
            ));
        }
        let shape = [batch, tokens.len() / batch];
        self.briefly(|m| {
            let h = m.whole(tokens.iter().copied(), shape)?;
            m.g.realize(&[h])?;
            Ok(m.g.read(h)?.to_vec())
        })
    }

    /// Appends the embeddings of `tokens`, `[tokens, embed]`, to `out`, as
    /// the first block reads them.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without tokens, and
    /// [`StatError::InvalidParameter`] for one that is not in the
    /// vocabulary.
    pub fn embed_tokens(&mut self, tokens: &[u32], out: &mut Vec<f32>) -> Result<()> {
        self.check(tokens)?;
        self.briefly(|m| {
            let x = m.embedded(tokens.iter().copied(), [1, tokens.len()])?;
            m.g.realize(&[x])?;
            out.extend_from_slice(m.g.read(x)?);
            Ok(())
        })
    }

    /// The rows of `batch` equal parts of `x`.
    fn rows_of(&self, x: &[f32], batch: usize) -> Result<[usize; 3]> {
        let n = self.positions(x)?;
        if batch == 0 || !n.is_multiple_of(batch) {
            return Err(StatError::InvalidParameter(
                "vectors must hold batch rows of equal length",
            ));
        }
        Ok([batch, n / batch, self.net.cfg.embed])
    }

    /// As [`hidden`](Self::hidden), of vectors in the place of the
    /// embeddings of tokens, `[batch, length, embed]`.
    ///
    /// # Errors
    ///
    /// As [`hidden`](Self::hidden), and [`StatError::DimensionMismatch`]
    /// unless `x` holds whole vectors.
    pub fn hidden_vectors(&mut self, x: &[f32], batch: usize) -> Result<Vec<f32>> {
        let shape = self.rows_of(x, batch)?;
        self.briefly(|m| {
            let x = m.g.data(x, &shape)?;
            let h = m.through(x, shape[1])?;
            m.g.realize(&[h])?;
            Ok(m.g.read(h)?.to_vec())
        })
    }

    /// The logits of outputs of [`hidden`](Self::hidden), `[n, embed]`, as
    /// `[n, vocab]`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] unless they are of whole positions.
    pub fn head(&mut self, hidden: &[f32]) -> Result<Vec<f32>> {
        let e = self.net.cfg.embed;
        if !hidden.len().is_multiple_of(e) {
            return Err(StatError::DimensionMismatch {
                expected: e,
                found: hidden.len() % e,
            });
        }
        if hidden.is_empty() {
            return Ok(Vec::new());
        }
        self.briefly(|m| {
            let h = m.g.data(hidden, &[hidden.len() / e, e])?;
            let y = m.net.head(&mut m.g, h)?;
            m.g.realize(&[y])?;
            Ok(m.g.read(y)?.to_vec())
        })
    }

    /// An embedding of a text: the mean of its [`hidden`](Self::hidden)
    /// outputs, scaled to length 1, `[embed]`.
    ///
    /// # Errors
    ///
    /// As [`hidden`](Self::hidden).
    #[allow(clippy::cast_possible_truncation)]
    pub fn embedding(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(tokens)?;
        self.briefly(|m| {
            let h = m.whole(tokens.iter().copied(), [1, tokens.len()])?;
            let h = m.g.mean(h, &[0, 1])?;
            m.g.realize(&[h])?;
            let mut v = m.g.read(h)?.to_vec();
            let sum: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            if sum > 0.0 {
                let inv = (1.0 / sum.sqrt()) as f32;
                v.iter_mut().for_each(|x| *x *= inv);
            }
            Ok(v)
        })
    }

    /// How well the model predicts the tokens of `texts`, which may differ
    /// in length, from the tokens before each. `learn` says for each token
    /// whether it counts, as the answers of a chat do; the first of a text
    /// never does.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] if no token counts,
    /// [`StatError::DimensionMismatch`] if `learn` does not fit, and
    /// [`StatError::InvalidParameter`] for a token that is not in the
    /// vocabulary.
    #[allow(clippy::cast_precision_loss)]
    pub fn score(&mut self, texts: &[&[u32]], learn: &[&[bool]]) -> Result<Score> {
        let b = self.batch(texts, learn)?;
        self.briefly(|m| {
            let e = m.net.cfg.embed;
            let h = m.whole(b.tokens(texts), [texts.len(), b.width])?;
            let h = m.g.reshape(h, &[texts.len() * b.width, e])?;
            let i = m.g.data_i32(&b.at, &[b.at.len()])?;
            let h = m.g.take(h, 0, i)?;
            m.g.realize(&[h])?;
            let (mut sum, mut right) = (0.0, 0);
            for (r, next) in b.next.chunks(ROWS).enumerate() {
                let mark = m.g.mark();
                let h = m.g.shrink(h, &[r * ROWS, 0], &[next.len(), e])?;
                let y = m.net.head(&mut m.g, h)?;
                let t = m.g.data_i32(next, &[next.len()])?;
                let l = m.g.cross_entropy(y, t)?;
                m.g.realize(&[y, l])?;
                sum += f64::from(m.g.read(l)?[0]) * next.len() as f64;
                let rows = m.g.read(y)?.chunks_exact(m.net.cfg.vocab);
                right += rows
                    .zip(next)
                    .filter(|(row, &t)| super::decode::argmax(row) == t as usize)
                    .count();
                m.g.release(mark)?;
            }
            let total = b.next.len();
            Ok(Score {
                loss: sum / total as f64,
                right,
                total,
            })
        })
    }

    fn batch(&self, texts: &[&[u32]], learn: &[&[bool]]) -> Result<Batch> {
        if texts.len() != learn.len() {
            return Err(StatError::DimensionMismatch {
                expected: texts.len(),
                found: learn.len(),
            });
        }
        let width = texts.iter().map(|t| t.len()).max().unwrap_or(0);
        let width = width.saturating_sub(1);
        let mut b = Batch {
            width,
            at: Vec::new(),
            next: Vec::new(),
        };
        let many = i32::try_from(texts.len().saturating_mul(width));
        many.map_err(|_| StatError::MemoryBudget)?;
        for (r, (t, l)) in texts.iter().zip(learn).enumerate() {
            if t.len() != l.len() {
                return Err(StatError::DimensionMismatch {
                    expected: t.len(),
                    found: l.len(),
                });
            }
            if !t.is_empty() {
                self.check(t)?;
            }
            for (j, (&t, _)) in t.iter().zip(*l).enumerate().skip(1).filter(|x| *x.1 .1) {
                // Both fit: `many` does, and the vocabulary is smaller.
                b.at.push(i32::try_from(r * width + j - 1).unwrap_or(0));
                b.next.push(i32::try_from(t).map_err(|_| VOCAB)?);
            }
        }
        if b.next.is_empty() {
            return Err(StatError::EmptyInput);
        }
        Ok(b)
    }

    /// The loss of the tokens that count, the mean of their cross-entropy
    /// as [`score`](Self::score) gives it, and adds its gradient to that of
    /// each pair of [`add_lora`](Self::add_lora) on
    /// [`adapters`](Self::adapters).
    ///
    /// # Errors
    ///
    /// As [`score`](Self::score), and [`StatError::InvalidParameter`]
    /// without pairs.
    pub fn backward(&mut self, texts: &[&[u32]], learn: &[&[bool]]) -> Result<f64> {
        if self.pairs.is_empty() {
            return Err(StatError::InvalidParameter("the model has no LoRA pairs"));
        }
        let b = self.batch(texts, learn)?;
        self.briefly(|m| {
            if m.recompute {
                let shape = [texts.len(), b.width];
                let first = |m: &mut Self| m.embedded(b.tokens(texts), shape);
                return m.backward_by_blocks(first, shape, &b, None);
            }
            let h = m.whole(b.tokens(texts), [texts.len(), b.width])?;
            let loss = m.loss(h, &b)?;
            let (at, params) = m.pairs.on(&m.net, None);
            let grads = m.g.grad(loss, &params)?;
            m.finish(&[loss], &at, &grads, None)?;
            Ok(f64::from(m.g.read(loss)?[0]))
        })
    }

    /// The loss after vectors in the place of the embeddings of tokens,
    /// `[batch, length, embed]`: the mean cross-entropy of the tokens that
    /// `next` has for the positions, `[batch, length]`, each the one after
    /// its position. With `grad`, writes the gradient of the vectors there,
    /// for what made them to learn, and adds that of each LoRA pair as
    /// [`backward`](Self::backward) does.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] if `next` has no token,
    /// [`StatError::DimensionMismatch`] if a length does not fit, and
    /// [`StatError::InvalidParameter`] for a token that is not in the
    /// vocabulary.
    pub fn loss_vectors(
        &mut self,
        x: &[f32],
        batch: usize,
        next: &[Option<u32>],
        grad: Option<&mut Vec<f32>>,
    ) -> Result<f64> {
        let shape = self.rows_of(x, batch)?;
        let n = shape[0] * shape[1];
        if next.len() != n {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: next.len(),
            });
        }
        i32::try_from(n).map_err(|_| StatError::MemoryBudget)?;
        let mut b = Batch {
            width: shape[1],
            at: Vec::new(),
            next: Vec::new(),
        };
        for (i, &t) in next.iter().enumerate() {
            if let Some(t) = t {
                self.check(&[t])?;
                b.at.push(i32::try_from(i).unwrap_or(0));
                b.next.push(i32::try_from(t).map_err(|_| VOCAB)?);
            }
        }
        if b.next.is_empty() {
            return Err(StatError::EmptyInput);
        }
        self.briefly(|m| {
            let Some(grad) = grad else {
                let x = m.g.data(x, &shape)?;
                let h = m.through(x, shape[1])?;
                let loss = m.loss(h, &b)?;
                m.g.realize(&[loss])?;
                return Ok(f64::from(m.g.read(loss)?[0]));
            };
            if m.recompute {
                let first = |m: &mut Self| m.g.data(x, &shape);
                return m.backward_by_blocks(first, [shape[0], shape[1]], &b, Some(grad));
            }
            let x = m.g.data(x, &shape)?;
            let h = m.through(x, shape[1])?;
            let loss = m.loss(h, &b)?;
            let (at, mut params) = m.pairs.on(&m.net, None);
            params.push(x);
            let mut grads = m.g.grad(loss, &params)?;
            let dx = grads.pop().ok_or(StatError::EmptyInput)?;
            m.finish(&[dx, loss], &at, &grads, None)?;
            grad.clear();
            grad.extend_from_slice(m.g.read(dx)?);
            Ok(f64::from(m.g.read(loss)?[0]))
        })
    }

    /// The loss of `h`, the outputs of the final norm.
    fn loss(&mut self, h: Lazy, b: &Batch) -> Result<Lazy> {
        let s = self.g.shape(h)?;
        let h = self.g.reshape(h, &[s[0] * s[1], s[2]])?;
        let i = self.g.data_i32(&b.at, &[b.at.len()])?;
        let h = self.g.take(h, 0, i)?;
        let y = self.net.head(&mut self.g, h)?;
        let t = self.g.data_i32(&b.next, &[b.next.len()])?;
        self.g.cross_entropy(y, t)
    }

    /// Computes `with` and the gradients, and adds those to the pairs'.
    fn finish(
        &mut self,
        with: &[Lazy],
        at: &[crate::tensor::Var],
        grads: &[Lazy],
        keep: Option<(Lazy, Lazy)>,
    ) -> Result<()> {
        let mut all = grads.to_vec();
        all.extend_from_slice(with);
        if let Some((to, from)) = keep {
            self.g.assign(to, from)?;
        }
        self.g.realize(&all)?;
        for (&p, &d) in at.iter().zip(grads) {
            self.pairs.tape.add_grad(p, self.g.read(d)?)?;
        }
        Ok(())
    }

    /// [`backward`](Self::backward) that holds the inputs of all blocks,
    /// and what one block computes. `first` makes the embeddings, whose
    /// gradient goes to `grad`.
    fn backward_by_blocks(
        &mut self,
        first: impl FnOnce(&mut Self) -> Result<Lazy>,
        shape: [usize; 2],
        b: &Batch,
        grad: Option<&mut Vec<f32>>,
    ) -> Result<f64> {
        let dims = [shape[0], shape[1], self.net.cfg.embed];
        let p = self.pass(b.width)?;
        let kind = if self.half { DType::BF16 } else { DType::F32 };
        let layers = self.net.layers.len();
        let mut xs = Vec::with_capacity(layers + 1);
        xs.push(self.g.zeroed(DType::F32, &dims)?);
        for _ in 0..layers {
            xs.push(self.g.zeroed(kind, &dims)?);
        }
        let back = self.g.zeroed(DType::F32, &dims)?;
        let mut first = Some(first);
        for l in 0..=layers {
            let mark = self.g.mark();
            let y = match first.take() {
                Some(f) => f(self)?,
                None => self.block(l - 1, xs[l - 1], &p)?,
            };
            self.g.assign(xs[l], y)?;
            self.g.realize(&[])?;
            self.g.release(mark)?;
        }
        let mark = self.g.mark();
        let x = self.g.cast(xs[layers], DType::F32)?;
        let h = self.net.normed(&mut self.g, x)?;
        let loss = self.loss(h, b)?;
        let d = self.g.grad(loss, &[x])?;
        self.finish(&[loss], &[], &[], Some((back, d[0])))?;
        let value = f64::from(self.g.read(loss)?[0]);
        self.g.release(mark)?;
        for l in (0..layers).rev() {
            let mark = self.g.mark();
            let x = self.g.cast(xs[l], DType::F32)?;
            let y = self.block(l, x, &p)?;
            let y = self.g.cast(y, DType::F32)?;
            let y = self.g.mul(y, back)?;
            let sum = self.g.sum(y, &[])?;
            let (at, mut params) = self.pairs.on(&self.net, Some(l));
            params.push(x);
            let mut grads = self.g.grad(sum, &params)?;
            let d = grads.pop().map(|d| (back, d));
            self.finish(&[sum], &at, &grads, d)?;
            self.g.release(mark)?;
        }
        if let Some(grad) = grad {
            grad.clear();
            grad.extend_from_slice(self.g.read(back)?);
        }
        Ok(value)
    }
}

/// Texts as one batch, padded at their ends: the positions whose next
/// token counts, over all rows, and those tokens.
struct Batch {
    width: usize,
    at: Vec<i32>,
    next: Vec<i32>,
}

impl Batch {
    /// The tokens of all rows, but for the last of the longest text.
    fn tokens<'a>(&self, texts: &'a [&[u32]]) -> impl Iterator<Item = u32> + 'a {
        let width = self.width;
        texts
            .iter()
            .flat_map(move |t| t.iter().copied().chain(std::iter::repeat(0)).take(width))
    }
}

/// Writes the mask of `n` queries from position `past` on over `keys` keys:
/// 0 for those up to its own, of the last `window` alone if that is not 0,
/// and −∞ for the rest.
fn hide(mask: &mut Vec<f32>, past: usize, n: usize, keys: usize, window: usize) {
    mask.clear();
    for p in past..past + n {
        let row = mask.len();
        mask.resize(row + keys, f32::NEG_INFINITY);
        let from = if window > 0 {
            (p + 1).saturating_sub(window)
        } else {
            0
        };
        mask[row + from..=row + p].fill(0.0);
    }
}

/// Builds and runs a step of `n` tokens, at the caches' position though it
/// writes nothing that counts there, and records it.
fn record(net: &Net, g: &mut Engine, c: &Cache, n: usize, [all, plain]: [bool; 2]) -> Result<Step> {
    let cfg = &net.cfg;
    let half = cfg.rope_dim / 2;
    let input = if plain {
        g.zeroed(DType::F32, &[1, n, cfg.embed])?
    } else {
        g.zeroed(DType::I32, &[n])?
    };
    let at = g.zeroed(DType::I32, &[n])?;
    // Until the inputs are set, the positions are all the next one, which
    // is free.
    let next = i32::try_from(c.len).map_err(|_| StatError::MemoryBudget)?;
    g.set_i32(at, &vec![next; n])?;
    let turn = |g: &mut Engine| -> Result<Turn> {
        Ok(Turn {
            cos: g.zeroed(DType::F32, &[n, half])?,
            sin: g.zeroed(DType::F32, &[n, half])?,
        })
    };
    let global = turn(g)?;
    let local = if net.two_turns() { turn(g)? } else { global };
    let shape = [1, 1, n, c.capacity];
    let mask = g.zeroed(DType::F32, &shape)?;
    let near = if cfg.window > 0 && cfg.window < c.capacity {
        g.zeroed(DType::F32, &shape)?
    } else {
        mask
    };
    let pass = Pass {
        turn: [global, local],
        sees: [Sees::Masked(mask), Sees::Masked(near)],
    };
    let mut x = if plain {
        input
    } else {
        net.embedded(g, input, [1, n])?
    };
    for (l, &[k, v]) in c.kv.iter().enumerate() {
        x = net.block(g, l, x, &pass, Some(Held { k, v, at }))?;
    }
    let rows = if all { n } else { 1 };
    let x = g.shrink(x, &[0, n - rows, 0], &[1, rows, cfg.embed])?;
    let h = net.normed(g, x)?;
    let y = net.head(g, h)?;
    let out = g.reshape(y, &[rows * cfg.vocab])?;
    let tape = g.record_step(&[out])?;
    Ok(Step {
        n,
        plain,
        all,
        input,
        at,
        turn: [global, local],
        mask: [mask, near],
        out,
        tape,
    })
}

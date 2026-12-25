//! Questions about pictures, answered by CLIP and a language model.

use super::{Clip, Image};
use crate::engine::{DType, Engine, Lazy, Tape as Steps};
use crate::error::{Result, StatError};
use crate::llm::{LoraConfig, Pretrained, Sampler};
use crate::map::Map;
use crate::model::parts::{Keys, Weights};
use crate::model::{file_error, written};
use crate::nn::optim::Optimizer;
use crate::random::Rng;
use crate::tensor::{Tape, Tensor, Var};
use mim::{Metadata, SectionKind, Value};
use std::path::Path;

/// Patches that go through the projector at once, at most. Fewer go in
/// powers of two, so that there are few shapes of steps to record.
const CHUNK: usize = 256;
/// The caches of a text hold a multiple of so many tokens, so that texts
/// of about one length share them.
const ROOM: usize = 64;
/// Losses whose mean [`Vlm::train`] returns.
const LAST: usize = 10;
/// The kind of file that holds a projector.
const KIND: &str = "vlm-projector";
/// The names of the projector's weights in a file.
const NAMES: [&str; 4] = ["In.Weight", "In.Bias", "Out.Weight", "Out.Bias"];

/// The tokenizer of a language model.
pub trait TextCodec {
    /// Appends the ids of a text's tokens to `out`.
    fn encode_into(&self, text: &str, out: &mut Vec<u32>);
    /// Appends the text of tokens to `out`.
    fn decode_into(&self, ids: &[u32], out: &mut String);
}

/// How a [`Vlm`] sees pictures and writes answers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VlmConfig {
    /// How many layers before CLIP's last the patches' vectors come from.
    /// LLaVA reads the layer before the last, 1.
    pub skip: usize,
    /// Cuts a picture into so many columns of square tiles, and as many
    /// rows as its shape needs, each seen at CLIP's full size after a view
    /// of the whole. 2 or 3 reads a document's print that one view blurs,
    /// for as many times more positions in the language model. 0 sees the
    /// whole alone.
    pub tiles: usize,
    /// The most rows of tiles of a tall picture; 0 means twice the columns.
    pub max_rows: usize,
    /// The most tokens of an answer; 0 means 64.
    pub max_answer: usize,
    /// The token that ends an answer.
    pub eos: u32,
}

/// A picture's vectors, as [`Vlm::see_into`] gives them, a question asked
/// of it and the answer.
#[derive(Clone, Copy, Debug)]
pub struct Lesson<'a> {
    /// The vectors of what the model sees of the picture.
    pub seen: &'a [f32],
    /// The question.
    pub question: &'a str,
    /// Its answer.
    pub answer: &'a str,
}

/// A picture, a question asked of it and the answer, to learn from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Example<'a> {
    /// The picture. Examples of the same pixels in memory share what the
    /// model sees.
    pub image: Image<'a>,
    /// The question.
    pub question: String,
    /// Its answer.
    pub answer: String,
}

/// How [`Vlm::train`] learns.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct VlmTraining {
    /// Steps of the optimizer (200).
    pub steps: usize,
    /// Examples of each step (4).
    pub batch: usize,
    /// The learning rate of `AdamW`, without weight decay (1e-3).
    pub lr: f64,
    /// Also trains LoRA pairs of this kind on the language model, or those
    /// that it has. Without it a model without pairs learns with the
    /// projector alone.
    pub lora: Option<LoraConfig>,
    /// Orders the examples.
    pub seed: u64,
}

impl Default for VlmTraining {
    fn default() -> Self {
        Self {
            steps: 200,
            batch: 4,
            lr: 1e-3,
            lora: None,
            seed: 0,
        }
    }
}

/// The question that [`Vlm::fields`] asks for a field, such as "invoice
/// number" or "total".
#[must_use]
pub fn field_question(field: &str) -> String {
    format!("What is the {}?", field.trim())
}

/// An example for each field of a document, given as its name and its value
/// as a person read it.
#[must_use]
pub fn field_examples<'a>(image: Image<'a>, fields: &[(&str, &str)]) -> Vec<Example<'a>> {
    fields
        .iter()
        .map(|(name, value)| Example {
            image,
            question: field_question(name),
            answer: (*value).to_owned(),
        })
        .collect()
}

/// A recorded step of the projector for `n` patches.
#[derive(Debug)]
struct Step {
    n: usize,
    input: Lazy,
    out: Lazy,
    tape: Steps,
}

/// Makes embeddings of a language model from patches' vectors: two linear
/// layers with a GELU between them, as LLaVA 1.5's.
#[derive(Debug)]
struct Projector {
    /// The lengths of a patch's vector and of an embedding.
    dims: [usize; 2],
    params: Tape<f32>,
    at: [Var; 4],
    g: Engine,
    on: [Lazy; 4],
    steps: Vec<Step>,
    /// The engine's weights are older than `params`.
    stale: bool,
}

impl Projector {
    fn shapes([v, e]: [usize; 2]) -> [Vec<usize>; 4] {
        [vec![e, v], vec![e], vec![e, e], vec![e]]
    }

    fn new(dims: [usize; 2], weights: [Tensor<f32>; 4]) -> Result<Self> {
        let mut params = Tape::new();
        let mut g = Engine::new();
        let [a, b, c, d] = weights;
        let mut put = |t: Tensor<f32>| -> Result<(Var, Lazy)> {
            let on = g.data(t.data(), t.dims())?;
            Ok((params.param(t)?, on))
        };
        let (a, b, c, d) = (put(a)?, put(b)?, put(c)?, put(d)?);
        Ok(Self {
            dims,
            params,
            at: [a.0, b.0, c.0, d.0],
            on: [a.1, b.1, c.1, d.1],
            g,
            steps: Vec::new(),
            stale: false,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn draw(dims: [usize; 2], seed: u64) -> Result<Self> {
        let mut rng = Rng::seed_from_u64(seed);
        let [a, b, c, d] = Self::shapes(dims);
        let mut new = |s: &[usize], inputs: usize| {
            crate::nn::uniform(s, 1.0 / (inputs as f64).sqrt(), &mut rng)
        };
        let [v, e] = dims;
        Self::new(dims, [new(&a, v)?, new(&b, v)?, new(&c, e)?, new(&d, e)?])
    }

    fn sync(&mut self) -> Result<()> {
        if self.stale {
            for (v, t) in self.at.into_iter().zip(self.on) {
                self.g.set(t, self.params.value(v)?.data())?;
            }
            self.stale = false;
        }
        Ok(())
    }

    /// The graph of `[n, patch]` to `[n, embed]`.
    fn graph(&mut self, x: Lazy) -> Result<Lazy> {
        let [a, b, c, d] = self.on;
        let y = self.g.matmul_t(x, a)?;
        let y = self.g.add(y, b)?;
        let y = self.g.gelu(y)?;
        let y = self.g.matmul_t(y, c)?;
        self.g.add(y, d)
    }

    fn step(&mut self, n: usize) -> Result<usize> {
        if let Some(i) = self.steps.iter().position(|s| s.n == n) {
            return Ok(i);
        }
        let mark = self.g.mark();
        let mut record = || -> Result<Step> {
            let input = self.g.zeroed(DType::F32, &[n, self.dims[0]])?;
            let out = self.graph(input)?;
            let tape = self.g.record_step(&[out])?;
            Ok(Step {
                n,
                input,
                out,
                tape,
            })
        };
        match record() {
            Ok(s) => self.steps.push(s),
            Err(e) => {
                self.g.release(mark)?;
                return Err(e);
            }
        }
        Ok(self.steps.len() - 1)
    }

    /// Appends the embeddings of patches to `out`.
    fn run(&mut self, mut seen: &[f32], out: &mut Vec<f32>) -> Result<()> {
        self.sync()?;
        let v = self.dims[0];
        while !seen.is_empty() {
            let n = CHUNK.min(1 << (seen.len() / v).max(1).ilog2());
            let (now, later) = seen.split_at((n * v).min(seen.len()));
            let i = self.step(n)?;
            let s = &self.steps[i];
            self.g.set(s.input, now)?;
            self.g.replay(&s.tape)?;
            out.extend_from_slice(self.g.read(s.out)?);
            seen = later;
        }
        Ok(())
    }

    /// Adds the gradient of the weights, given that of the embeddings of
    /// `seen`.
    fn learn(&mut self, seen: &[f32], grad: &[f32]) -> Result<()> {
        self.sync()?;
        let [v, e] = self.dims;
        let mark = self.g.mark();
        let mut back = || -> Result<()> {
            let x = self.g.data(seen, &[seen.len() / v, v])?;
            let y = self.graph(x)?;
            let d = self.g.data(grad, &[grad.len() / e, e])?;
            let y = self.g.mul(y, d)?;
            let sum = self.g.sum(y, &[])?;
            let grads = self.g.grad(sum, &self.on)?;
            self.g.realize(&grads)?;
            for (p, d) in self.at.into_iter().zip(grads) {
                self.params.add_grad(p, self.g.read(d)?)?;
            }
            Ok(())
        };
        let r = back();
        let done = self.g.release(mark);
        r.and(done)
    }
}

#[derive(Debug, Default)]
struct Buffers {
    square: Vec<u8>,
    pixels: Vec<f32>,
    seen: Vec<f32>,
    projected: Vec<f32>,
    words: String,
    prompt: Vec<u32>,
    answer: Vec<u32>,
}

/// A small vision-language model: it answers questions about a picture, and
/// reads the fields of a scanned document, such as the number, the date and
/// the total of an invoice, by asking for each.
///
/// It joins two models as LLaVA does. [`Clip`] sees a picture as a grid of
/// patches, a projector turns each patch's vector into an embedding of a
/// language model's, and the [`Pretrained`] language model reads those
/// before the question and writes the answer.
///
/// [`train`](Self::train) teaches it from examples: the projector learns,
/// and LoRA pairs on the language model if asked, while the weights of the
/// two models stay as they are. [`save`](Self::save) keeps the projector,
/// and [`Pretrained::save_adapter`] the pairs. The files are mimir's.
///
/// Once it has seen a picture and answered a question of such sizes,
/// [`see_into`](Self::see_into) and [`ask_into`](Self::ask_into) allocate
/// nothing.
///
/// ```no_run
/// use ferrostat::llm::Pretrained;
/// use ferrostat::vision::{Clip, Image, TextCodec, Vlm};
///
/// # struct Words;
/// # impl TextCodec for Words {
/// #     fn encode_into(&self, _: &str, _: &mut Vec<u32>) {}
/// #     fn decode_into(&self, _: &[u32], _: &mut String) {}
/// # }
/// # fn main() -> ferrostat::Result<()> {
/// # let (words, rgb, width, height) = (Words, vec![0u8; 3 * 640 * 900], 640, 900);
/// let (clip, llm) = (Clip::open("clip.mim")?, Pretrained::open("llm.mim")?);
/// let mut m = Vlm::open("projector.mim", clip, llm, words)?;
/// let page = Image::new(&rgb, width, height)?;
/// println!("{:?}", m.fields(&page, &["invoice number", "total"])?);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Vlm<T> {
    vision: Clip,
    lm: Pretrained,
    words: T,
    cfg: VlmConfig,
    projector: Projector,
    greedy: Sampler,
    buf: Buffers,
}

impl<T: TextCodec> Vlm<T> {
    /// Joins two models by a fresh projector, drawn from `seed`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `cfg` does not fit the models.
    pub fn new(vision: Clip, lm: Pretrained, words: T, cfg: VlmConfig, seed: u64) -> Result<Self> {
        let dims = [vision.config().vision.dim, lm.config().embed];
        let projector = Projector::draw(dims, seed)?;
        Self::with(vision, lm, words, cfg, projector)
    }

    fn with(
        vision: Clip,
        lm: Pretrained,
        words: T,
        cfg: VlmConfig,
        projector: Projector,
    ) -> Result<Self> {
        let mut m = Self {
            vision,
            lm,
            words,
            cfg,
            projector,
            greedy: Sampler::greedy(),
            buf: Buffers::default(),
        };
        m.set_config(cfg)?;
        Ok(m)
    }

    /// Joins two models by the projector of the file at `path`, which
    /// [`save`](Self::save) or mimir wrote.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the file is damaged or its projector does
    /// not fit the models, [`StatError::Unsupported`] if it is of another
    /// kind, and [`StatError::InvalidParameter`] if it cannot be read.
    pub fn open(path: impl AsRef<Path>, vision: Clip, lm: Pretrained, words: T) -> Result<Self> {
        let map = Map::read(path)?;
        let w = Weights::new(&map)?;
        let md = w.f.metadata().map_err(file_error)?;
        if md.get_str("general.architecture") != Some(KIND) {
            return Err(StatError::Unsupported("the file holds no projector"));
        }
        let mut k = Keys::new(md, "vlm");
        let mut int = |key: &str| k.int(key, Some(0), 0..=i64::from(i32::MAX));
        let cfg = VlmConfig {
            skip: int("skip")?,
            tiles: int("tiles")?,
            max_rows: int("max_rows")?,
            max_answer: int("max_answer")?,
            eos: u32::try_from(int("eos")?).unwrap_or(u32::MAX),
        };
        let dims = [vision.config().vision.dim, lm.config().embed];
        let mut g = Engine::new();
        let mut read = |i: usize, s: &[usize]| -> Result<Tensor<f32>> {
            let t = w.get(&mut g, NAMES[i], s)?.wide(&mut g)?;
            g.realize(&[t])?;
            Tensor::from_vec(s, g.read(t)?.to_vec())
        };
        let [a, b, c, d] = Projector::shapes(dims);
        let weights = [read(0, &a)?, read(1, &b)?, read(2, &c)?, read(3, &d)?];
        Self::with(vision, lm, words, cfg, Projector::new(dims, weights)?)
    }

    /// Writes the projector and the configuration as a file that
    /// [`open`](Self::open) and mimir read. The language model's pairs are
    /// saved apart, by [`Pretrained::save_adapter`].
    ///
    /// # Errors
    ///
    /// [`StatError::Io`] if writing fails.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let c = &self.cfg;
        let mut md = Metadata::new();
        md.insert("general.architecture", Value::String(KIND.to_owned()));
        for (key, n) in [
            ("vlm.skip", c.skip),
            ("vlm.tiles", c.tiles),
            ("vlm.max_rows", c.max_rows),
            ("vlm.max_answer", c.max_answer),
            ("vlm.eos", c.eos as usize),
        ] {
            md.insert(key, Value::Int(i64::try_from(n).unwrap_or(i64::MAX)));
        }
        let md = md.encode().map_err(file_error)?;
        let mut all = Vec::with_capacity(NAMES.len());
        for (&name, &v) in NAMES.iter().zip(&self.projector.at) {
            let v = self.projector.params.value(v)?;
            let bytes: Vec<u8> = v.data().iter().flat_map(|x| x.to_le_bytes()).collect();
            let shape: Vec<u64> = v.dims().iter().map(|&d| d as u64).collect();
            all.push((name, shape, bytes));
        }
        let mut w = mim::Writer::new();
        for (name, shape, bytes) in &all {
            w.add_tensor(name, mim::DType::F32, shape, bytes)
                .map_err(file_error)?;
        }
        w.add_section(SectionKind::METADATA, false, &md)
            .map_err(file_error)?;
        w.write_file(path).map_err(written)
    }

    /// How the model sees and answers.
    #[must_use]
    pub fn config(&self) -> &VlmConfig {
        &self.cfg
    }

    /// Changes how the model sees and answers.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if CLIP has no more layers than
    /// `skip`, or the vocabulary has no `eos`: nothing is then changed.
    pub fn set_config(&mut self, cfg: VlmConfig) -> Result<()> {
        if cfg.skip >= self.vision.config().vision.layers {
            return Err(StatError::InvalidParameter("no layer of CLIP is left"));
        }
        if cfg.eos as usize >= self.lm.config().vocab {
            return Err(StatError::InvalidParameter("token out of the vocabulary"));
        }
        self.cfg = cfg;
        Ok(())
    }

    /// The language model.
    #[must_use]
    pub fn lm(&self) -> &Pretrained {
        &self.lm
    }

    /// The language model, to give it an adapter or other weights.
    pub fn lm_mut(&mut self) -> &mut Pretrained {
        &mut self.lm
    }

    /// The projector's parameters with their gradients: the weight,
    /// `[embed, patch]`, and the bias of the first layer, then those of the
    /// second, `[embed, embed]`.
    #[must_use]
    pub fn projector(&self) -> &Tape<f32> {
        &self.projector.params
    }

    /// [`projector`](Self::projector) to step with an [`Optimizer`].
    pub fn projector_mut(&mut self) -> &mut Tape<f32> {
        self.projector.stale = true;
        &mut self.projector.params
    }

    /// Writes the vectors of what the model sees of a picture to `out`,
    /// `[patches, patch]`: those of the whole picture, then those of its
    /// tiles row by row, each on a white square so that nothing is cut off.
    /// A picture that is asked or learned from many times is seen once.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    pub fn see_into(&mut self, image: &Image<'_>, out: &mut Vec<f32>) -> Result<()> {
        let (w, h) = (image.width(), image.height());
        let size = 3 * self.vision.config().image_size.pow(2);
        let b = &mut self.buf;
        b.pixels.clear();
        let vision = &mut self.vision;
        let mut view = |at: [usize; 2], size_of: [usize; 2]| -> Result<()> {
            let side = image.square(at, size_of, &mut b.square)?;
            let from = b.pixels.len();
            let more = b.pixels.try_reserve(size);
            more.map_err(|_| StatError::MemoryBudget)?;
            b.pixels.resize(from + size, 0.0);
            let square = Image::new(&b.square, side, side)?;
            vision.prepare_one(&square, &mut b.pixels[from..])
        };
        view([0, 0], [w, h])?;
        if self.cfg.tiles > 0 {
            // More columns than pixels are as many as there are pixels.
            let cols = self.cfg.tiles.min(w);
            let mut side = w.div_ceil(self.cfg.tiles);
            let mut rows = h.div_ceil(side);
            let most = match self.cfg.max_rows {
                0 => self.cfg.tiles.saturating_mul(2),
                n => n,
            };
            if rows > most {
                rows = most;
                side = side.max(h.div_ceil(rows));
            }
            for y in (0..rows).map(|r| r * side).take_while(|&y| y < h) {
                for x in (0..cols).map(|c| c * side).take_while(|&x| x < w) {
                    view([x, y], [side, side])?;
                }
            }
        }
        vision.patches_into(&b.pixels, self.cfg.skip, out)
    }

    /// The number of patches in `seen`.
    fn patches(&self, seen: &[f32]) -> Result<usize> {
        let v = self.projector.dims[0];
        if seen.is_empty() {
            return Err(StatError::EmptyInput);
        }
        if !seen.len().is_multiple_of(v) {
            return Err(StatError::DimensionMismatch {
                expected: seen.len().next_multiple_of(v),
                found: seen.len(),
            });
        }
        Ok(seen.len() / v)
    }

    fn most(&self) -> usize {
        match self.cfg.max_answer {
            0 => 64,
            n => n,
        }
    }

    /// The tokens between a picture and an answer.
    fn prompt(&mut self, question: &str) {
        let b = &mut self.buf;
        b.words.clear();
        for s in ["\nQuestion: ", question.trim(), "\nAnswer:"] {
            b.words.push_str(s);
        }
        b.prompt.clear();
        self.words.encode_into(&b.words, &mut b.prompt);
    }

    /// Runs what was seen of a picture through the language model, whose
    /// caches then have room for `more` tokens.
    fn show(&mut self, seen: &[f32], more: usize) -> Result<()> {
        let need = self.patches(seen)?.saturating_add(more);
        let has = self.lm.capacity();
        // Every step reads the whole caches, so none are much too large.
        let fits = has >= need && has <= need.saturating_add(need / 2 + 2 * ROOM);
        let room = if fits {
            has
        } else {
            need.checked_next_multiple_of(ROOM).unwrap_or(need)
        };
        self.lm.start(room)?;
        self.buf.projected.clear();
        self.projector.run(seen, &mut self.buf.projected)?;
        self.lm.feed_vectors(&self.buf.projected)?;
        Ok(())
    }

    /// Appends the answer after the picture and `buf.prompt` to `out`.
    fn answer(&mut self, out: &mut String) -> Result<()> {
        let (most, eos) = (self.most(), self.cfg.eos);
        let b = &mut self.buf;
        b.answer.clear();
        let g = &mut self.greedy;
        self.lm
            .generate(&b.prompt, most, g, Some(eos), &mut b.answer)?;
        if b.answer.last() == Some(&eos) {
            b.answer.pop();
        }
        b.words.clear();
        self.words.decode_into(&b.answer, &mut b.words);
        out.push_str(b.words.trim());
        Ok(())
    }

    /// The answer to a question about a picture that
    /// [`see_into`](Self::see_into) saw: see [`ask_into`](Self::ask_into).
    ///
    /// # Errors
    ///
    /// As [`ask_into`](Self::ask_into).
    pub fn ask(&mut self, seen: &[f32], question: &str) -> Result<String> {
        let mut out = String::new();
        self.ask_into(seen, question, &mut out)?;
        Ok(out)
    }

    /// Appends the answer to a question about a picture that
    /// [`see_into`](Self::see_into) saw to `out`: the likeliest token each
    /// time, up to the one that ends it or `max_answer` of them.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] unless `seen` holds whole patches,
    /// [`StatError::InvalidParameter`] if the tokenizer gives a token that
    /// is not in the vocabulary, and [`StatError::MemoryBudget`] without
    /// memory.
    pub fn ask_into(&mut self, seen: &[f32], question: &str, out: &mut String) -> Result<()> {
        self.prompt(question);
        self.show(seen, self.buf.prompt.len().saturating_add(self.most()))?;
        self.answer(out)
    }

    /// The values of the named fields of a document, in their order, asking
    /// [`field_question`] of each. The language model reads the picture
    /// once for all of them. A model learns them from [`field_examples`].
    ///
    /// # Errors
    ///
    /// As [`ask_into`](Self::ask_into).
    pub fn fields<S: AsRef<str>>(&mut self, page: &Image<'_>, names: &[S]) -> Result<Vec<String>> {
        let mut seen = std::mem::take(&mut self.buf.seen);
        let r = self
            .see_into(page, &mut seen)
            .and_then(|()| self.fields_of(&seen, names));
        self.buf.seen = seen;
        r
    }

    fn fields_of<S: AsRef<str>>(&mut self, seen: &[f32], names: &[S]) -> Result<Vec<String>> {
        let questions: Vec<String> = names.iter().map(|n| field_question(n.as_ref())).collect();
        let mut longest = 0;
        for q in &questions {
            self.prompt(q);
            longest = longest.max(self.buf.prompt.len());
        }
        let mut out = Vec::with_capacity(names.len());
        for (i, q) in questions.iter().enumerate() {
            if i == 0 {
                self.show(seen, longest.saturating_add(self.most()))?;
            } else {
                self.lm.rewind(self.patches(seen)?)?;
            }
            self.prompt(q);
            let mut s = String::new();
            self.answer(&mut s)?;
            out.push(s);
        }
        Ok(out)
    }

    /// The mean cross-entropy of the tokens of the answers, the end of each
    /// included.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without lessons, and as
    /// [`ask_into`](Self::ask_into).
    pub fn loss(&mut self, lessons: &[Lesson<'_>]) -> Result<f64> {
        self.study(lessons, false)
    }

    /// The [`loss`](Self::loss), and adds its gradient to that of each
    /// parameter of the [`projector`](Self::projector) and of the language
    /// model's [`adapters`](Pretrained::adapters).
    ///
    /// # Errors
    ///
    /// As [`loss`](Self::loss).
    pub fn backward(&mut self, lessons: &[Lesson<'_>]) -> Result<f64> {
        self.study(lessons, true)
    }

    fn study(&mut self, lessons: &[Lesson<'_>], learn: bool) -> Result<f64> {
        let e = self.projector.dims[1];
        // The tokens of all lessons, and where the parts of each end: the
        // picture, the question and the answer, counted from its start.
        let (mut tokens, mut parts, mut seen) = (Vec::new(), Vec::new(), Vec::new());
        for l in lessons {
            let n = self.patches(l.seen)?;
            seen.extend_from_slice(l.seen);
            self.prompt(l.question);
            let b = &mut self.buf;
            let asked = n + b.prompt.len();
            tokens.extend_from_slice(&b.prompt);
            b.words.clear();
            b.words.push(' ');
            b.words.push_str(l.answer.trim());
            b.answer.clear();
            self.words.encode_into(&b.words, &mut b.answer);
            b.answer.push(self.cfg.eos);
            tokens.extend_from_slice(&b.answer);
            parts.push([n, asked, asked + b.answer.len()]);
        }
        let longest = parts.iter().map(|p| p[2]).max();
        // The last token has none after it to predict.
        let width = longest.ok_or(StatError::EmptyInput)? - 1;
        self.buf.projected.clear();
        self.projector.run(&seen, &mut self.buf.projected)?;
        let mut embedded = Vec::new();
        self.lm.embed_tokens(&tokens, &mut embedded)?;
        let size = width
            .checked_mul(lessons.len())
            .ok_or(StatError::MemoryBudget)?;
        let mut x = Vec::new();
        let all = size.checked_mul(e).ok_or(StatError::MemoryBudget)?;
        x.try_reserve_exact(all)
            .map_err(|_| StatError::MemoryBudget)?;
        x.resize(all, 0.0f32);
        let mut next = vec![None; size];
        let (mut patches, mut at) = (0, 0);
        for (i, &[n, asked, end]) in parts.iter().enumerate() {
            let row = &mut x[i * width * e..][..width * e];
            row[..n * e].copy_from_slice(&self.buf.projected[patches * e..][..n * e]);
            let words = (end - n).min(width - n);
            row[n * e..][..words * e].copy_from_slice(&embedded[at * e..][..words * e]);
            // The position before each token of the answer predicts it.
            for j in asked..end {
                next[i * width + j - 1] = Some(tokens[at + j - n]);
            }
            patches += n;
            at += end - n;
        }
        if !learn {
            return self.lm.loss_vectors(&x, lessons.len(), &next, None);
        }
        let mut grad = Vec::new();
        let loss = self
            .lm
            .loss_vectors(&x, lessons.len(), &next, Some(&mut grad))?;
        let mut of_patches = Vec::with_capacity(patches * e);
        for (i, p) in parts.iter().enumerate() {
            of_patches.extend_from_slice(&grad[i * width * e..][..p[0] * e]);
        }
        self.projector.learn(&seen, &of_patches)?;
        Ok(loss)
    }

    /// Teaches the model the answers of examples, and returns the mean loss
    /// of the last ten steps. Each picture is seen once. `progress` gets
    /// the number and the loss of each step, and ends the training by
    /// returning `false`.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without examples,
    /// [`StatError::InvalidParameter`] for no steps or no examples in each,
    /// and as [`loss`](Self::loss).
    #[allow(clippy::cast_precision_loss)]
    pub fn train(
        &mut self,
        examples: &[Example<'_>],
        how: &VlmTraining,
        mut progress: impl FnMut(usize, f64) -> bool,
    ) -> Result<f64> {
        if examples.is_empty() {
            return Err(StatError::EmptyInput);
        }
        if how.steps == 0 || how.batch == 0 || !(how.lr > 0.0 && how.lr.is_finite()) {
            return Err(StatError::InvalidParameter(
                "training takes steps, examples and a learning rate",
            ));
        }
        if let Some(l) = how.lora {
            if self.lm.adapters().n_params() == 0 {
                self.lm.add_lora(l)?;
            }
        }
        let mut seen: Vec<Vec<f32>> = Vec::new();
        let mut of = Vec::with_capacity(examples.len());
        for (i, x) in examples.iter().enumerate() {
            // Fields of one document share its pixels.
            let same = |y: &Example<'_>| {
                std::ptr::eq(y.image.pixels(), x.image.pixels())
                    && y.image.width() == x.image.width()
            };
            of.push(match examples[..i].iter().position(same) {
                Some(j) => of[j],
                None => {
                    let mut v = Vec::new();
                    self.see_into(&x.image, &mut v)?;
                    seen.push(v);
                    seen.len() - 1
                }
            });
        }
        let new = || Optimizer::<f32>::adamw(how.lr).weight_decay(0.0);
        let (mut of_projector, mut of_pairs) = (new(), new());
        let mut rng = Rng::seed_from_u64(how.seed);
        let mut order = rng.permutation(examples.len());
        let mut at = 0;
        let mut last = [0.0; LAST];
        let mut done = 0;
        let mut lessons = Vec::new();
        self.projector.params.zero_grad();
        self.lm.adapters_mut().zero_grad();
        for step in 0..how.steps {
            lessons.clear();
            for _ in 0..how.batch.min(examples.len()) {
                if at == order.len() {
                    rng.shuffle(&mut order);
                    at = 0;
                }
                let x = &examples[order[at]];
                lessons.push(Lesson {
                    seen: &seen[of[order[at]]],
                    question: &x.question,
                    answer: &x.answer,
                });
                at += 1;
            }
            let loss = self.backward(&lessons)?;
            of_projector.step(self.projector_mut())?;
            self.projector.params.zero_grad();
            if self.lm.adapters().n_params() > 0 {
                let pairs = self.lm.adapters_mut();
                of_pairs.step(pairs)?;
                pairs.zero_grad();
            }
            last[step % LAST] = loss;
            done = step + 1;
            if !progress(step, loss) {
                break;
            }
        }
        let n = done.min(LAST);
        Ok(last[..n].iter().sum::<f64>() / n as f64)
    }

    /// Another model that shares the weights of this one's two, with copies
    /// of the projector and of the pairs, for another thread.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    pub fn fork(&self) -> Result<Self>
    where
        T: Clone,
    {
        let p = &self.projector;
        let copy = |v: Var| p.params.value(v).cloned();
        let [a, b, c, d] = p.at;
        let weights = [copy(a)?, copy(b)?, copy(c)?, copy(d)?];
        Self::with(
            self.vision.fork()?,
            self.lm.fork()?,
            self.words.clone(),
            self.cfg,
            Projector::new(p.dims, weights)?,
        )
    }
}

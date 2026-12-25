//! CLIP, read from `.mim` files: pictures and texts in one space.

use super::image::{Eye, Image};
use crate::engine::{Attention, DType, EOp, Engine, Lazy, Mark, Tape};
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::model::parts::{gelu, unit, whole, Heads, Keys, Linear, Norm, Weight, Weights};
use crate::text::bpe::Bpe;
use mim::{MetadataView, ValueRef};
use std::path::Path;

/// How many pictures, and texts, run at once.
const PICTURES: usize = 8;
const TEXTS: usize = 16;
/// Lengths of texts are rounded up to a multiple of this.
const ROUND: usize = 8;
/// Recorded steps to keep, and the memory that they may take before they
/// are dropped.
const STEPS: usize = 32;
const ROOM: usize = 1 << 30;

fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::BadModel(what))
}

/// The shape of one of a [`Clip`]'s two encoders.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Tower {
    /// Features of each position's vector.
    pub dim: usize,
    /// Layers.
    pub layers: usize,
    /// Heads of attention.
    pub heads: usize,
    /// Features between the two products of a feed-forward layer.
    pub hidden: usize,
    /// Added to the variance in layer normalizations.
    pub eps: f64,
    /// The activation is `x · sigmoid(1.702x)`, OpenAI's, and not GELU.
    pub quick_gelu: bool,
}

/// The shape of a [`Clip`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ClipConfig {
    /// The encoder of pictures.
    pub vision: Tower,
    /// The encoder of texts.
    pub text: Tower,
    /// The length of an embedding.
    pub width: usize,
    /// Tokens in the vocabulary.
    pub vocab: usize,
    /// The most tokens of a text, those around it included.
    pub context: usize,
    /// The side of the square that the encoder sees.
    pub image_size: usize,
    /// The side of a patch of it.
    pub patch_size: usize,
    /// What a picture's shorter side is resized to before the square is
    /// cut out of its middle.
    pub resize: usize,
    /// The mean and the deviation of red, green and blue.
    pub mean: [f64; 3],
    /// See [`mean`](Self::mean).
    pub std: [f64; 3],
}

impl Tower {
    fn read(k: &mut Keys<'_>, name: &str) -> Result<Self> {
        let at = |s: &str| format!("{name}.{s}");
        let quick_gelu = match k.get(&at("activation")) {
            None | Some(ValueRef::String("" | "quick_gelu")) => true,
            Some(ValueRef::String("gelu")) => false,
            _ => return Err(StatError::Unsupported("another activation")),
        };
        let t = Self {
            dim: k.int(&at("embedding_length"), None, 1..=1 << 16)?,
            layers: k.int(&at("block_count"), None, 1..=1 << 8)?,
            heads: k.int(&at("head_count"), None, 1..=1 << 16)?,
            hidden: k.int(&at("feed_forward_length"), None, 1..=1 << 18)?,
            eps: k.float(&at("layer_norm_epsilon"), 1e-5)?,
            quick_gelu,
        };
        if !t.dim.is_multiple_of(t.heads) || t.eps >= 1.0 {
            return bad("the hyperparameters of an encoder do not fit together");
        }
        Ok(t)
    }
}

impl ClipConfig {
    fn read(md: MetadataView<'_>) -> Result<Self> {
        if md.get_str("general.architecture") != Some("clip") {
            return Err(StatError::Unsupported("another architecture than CLIP's"));
        }
        let k = &mut Keys::new(md, "clip");
        let image_size = k.int("vision.image_size", Some(224), 1..=4096)?;
        let mut colors = |key: &str, default: [f64; 3]| match k.get(key) {
            Some(ValueRef::Floats(v)) if v.len() == 3 => {
                let mut out = default;
                out.iter_mut().zip(v.floats()).for_each(|(o, x)| *o = x);
                out
            }
            _ => default,
        };
        let mean = colors("image.mean", [0.481_454_66, 0.457_827_5, 0.408_210_73]);
        let std = colors("image.std", [0.268_629_54, 0.261_302_58, 0.275_777_11]);
        let c = Self {
            vision: Tower::read(k, "vision")?,
            text: Tower::read(k, "text")?,
            width: k.int("projection_dim", None, 1..=1 << 16)?,
            vocab: k.int("text.vocab_size", None, 1..=1 << 24)?,
            context: k.int("text.context_length", Some(77), 3..=1 << 12)?,
            image_size,
            patch_size: k.int("vision.patch_size", None, 1..=4096)?,
            resize: k.int("image.resize", Some(image_size), 1..=4096)?,
            mean,
            std,
        };
        let colored =
            mean.iter().all(|m| m.is_finite()) && std.iter().all(|s| *s > 0.0 && s.is_finite());
        if image_size % c.patch_size != 0 || c.resize < image_size || !colored {
            return bad("the hyperparameters of the pictures do not fit together");
        }
        Ok(c)
    }

    /// Patches in a picture.
    #[must_use]
    pub fn patches(&self) -> usize {
        let side = self.image_size / self.patch_size.max(1);
        side * side
    }

    /// Numbers in a prepared picture.
    fn pixels(&self) -> usize {
        3 * self.image_size * self.image_size
    }
}

/// A layer that normalizes before each of its halves.
#[derive(Debug)]
struct Layer {
    norm: [Norm; 2],
    heads: Heads,
    up: Linear,
    down: Linear,
}

impl Tower {
    fn stack(&self, w: &Weights<'_>, g: &mut Engine, prefix: &str) -> Result<Vec<Layer>> {
        let d = self.dim;
        let layer = |i: usize| {
            let at = |s: &str| format!("{prefix}.encoder.layers.{i}.{s}");
            let norm = [
                w.norm(g, &at("layer_norm1"), d, self.eps)?,
                w.norm(g, &at("layer_norm2"), d, self.eps)?,
            ];
            let mut one = |s: &str, shape| w.linear(g, &at(s), shape, true);
            Ok(Layer {
                norm,
                heads: Heads {
                    q: one("self_attn.q_proj", [d, d])?,
                    k: one("self_attn.k_proj", [d, d])?,
                    v: one("self_attn.v_proj", [d, d])?,
                    out: one("self_attn.out_proj", [d, d])?,
                    count: self.heads,
                },
                up: one("mlp.fc1", [self.hidden, d])?,
                down: one("mlp.fc2", [d, self.hidden])?,
            })
        };
        (0..self.layers).map(layer).collect()
    }

    fn run(&self, g: &mut Engine, layers: &[Layer], mut x: Lazy, how: Attention) -> Result<Lazy> {
        for l in layers {
            let h = l.norm[0].run(g, x)?;
            let h = l.heads.run(g, h, how)?;
            x = g.add(x, h)?;
            let h = l.norm[1].run(g, x)?;
            let h = l.up.run(g, h)?;
            let h = if self.quick_gelu {
                let s = g.mul_scalar(h, 1.702)?;
                let s = g.fast(EOp::Sigmoid, s)?;
                g.mul(h, s)?
            } else {
                gelu(g, h)?
            };
            let h = l.down.run(g, h)?;
            x = g.add(x, h)?;
        }
        Ok(x)
    }
}

#[derive(Debug)]
struct Net {
    patch: Weight,
    class: Weight,
    places: Weight,
    before: Norm,
    vision: Vec<Layer>,
    after: Norm,
    to_shared: Linear,
    words: Weight,
    word_places: Weight,
    text: Vec<Layer>,
    last: Norm,
    text_to_shared: Linear,
}

impl Net {
    fn new(w: &Weights<'_>, g: &mut Engine, c: &ClipConfig) -> Result<Self> {
        let (v, t, p) = (&c.vision, &c.text, c.patch_size);
        let e = "vision_model.embeddings";
        let te = "text_model.embeddings";
        Ok(Self {
            // A convolution whose patches do not overlap is a product.
            patch: w.shaped(
                g,
                &format!("{e}.patch_embedding.weight"),
                &[v.dim, 3, p, p],
                &[v.dim, 3 * p * p],
            )?,
            class: w.shaped(g, &format!("{e}.class_embedding"), &[v.dim], &[1, 1, v.dim])?,
            places: w.get(
                g,
                &format!("{e}.position_embedding.weight"),
                &[1 + c.patches(), v.dim],
            )?,
            before: w.norm(g, "vision_model.pre_layrnorm", v.dim, v.eps)?,
            vision: v.stack(w, g, "vision_model")?,
            after: w.norm(g, "vision_model.post_layernorm", v.dim, v.eps)?,
            to_shared: w.linear(g, "visual_projection", [c.width, v.dim], false)?,
            words: w.get(
                g,
                &format!("{te}.token_embedding.weight"),
                &[c.vocab, t.dim],
            )?,
            word_places: w.get(
                g,
                &format!("{te}.position_embedding.weight"),
                &[c.context, t.dim],
            )?,
            text: t.stack(w, g, "text_model")?,
            last: w.norm(g, "text_model.final_layer_norm", t.dim, t.eps)?,
            text_to_shared: w.linear(g, "text_projection", [c.width, t.dim], false)?,
        })
    }
}

/// The tokenizer of a file, and the ids of the tokens around a text.
#[derive(Clone, Debug)]
struct Words {
    bpe: Bpe,
    first: u32,
    last: u32,
}

impl Words {
    fn read(md: MetadataView<'_>, vocab: usize) -> Result<Self> {
        if md.get_str("tokenizer.ggml.model") != Some("clip") {
            return Err(StatError::Unsupported("another tokenizer than CLIP's"));
        }
        let list = |key: &str| -> Result<Vec<&str>> {
            match md.get(key) {
                Some(ValueRef::Strings(v)) if !v.is_empty() => Ok(v.iter().collect()),
                _ => bad("the file has no tokens or no merges"),
            }
        };
        let tokens = list("tokenizer.ggml.tokens")?;
        if tokens.len() != vocab {
            return bad("the tokens do not fit the vocabulary");
        }
        let id = |key: &str| -> Result<u32> {
            let n = md.get(key).and_then(whole);
            let n = n.and_then(|n| u32::try_from(n).ok());
            n.filter(|&n| (n as usize) < vocab)
                .ok_or(StatError::BadModel("a special token is no token"))
        };
        Ok(Self {
            bpe: Bpe::new(&tokens, &list("tokenizer.ggml.merges")?)?,
            first: id("tokenizer.ggml.bos_token_id")?,
            last: id("tokenizer.ggml.eos_token_id")?,
        })
    }
}

/// What a recorded step computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// The embeddings of that many pictures.
    Pictures(usize),
    /// The features of that many pictures' patches after some layers.
    Patches(usize, usize),
    /// The embeddings of that many texts of a length.
    Texts(usize, usize),
}

#[derive(Debug)]
struct Step {
    kind: Kind,
    input: Lazy,
    ends: Option<Lazy>,
    out: Lazy,
    tape: Tape,
}

/// Buffers used again.
#[derive(Debug, Default)]
struct Buffers {
    pixels: Vec<f32>,
    tokens: Vec<u32>,
    rows: Vec<[usize; 2]>,
    order: Vec<u32>,
    ids: Vec<i32>,
    ends: Vec<i32>,
}

/// CLIP: an encoder of pictures and one of texts, whose vectors are close
/// where the text describes the picture. It finds pictures by words, and
/// sorts them into classes that are given as texts.
///
/// mimir's `mim-import` writes such files from Hugging Face checkpoints.
/// Pictures are prepared to the bit as Hugging Face with Pillow 11 prepares
/// them. Once it has run with as many pictures and texts of such lengths,
/// it allocates nothing.
///
/// ```no_run
/// use ferrostat::vision::{Clip, Image};
///
/// # fn main() -> ferrostat::Result<()> {
/// # let (rgb, width, height) = (vec![0u8; 3 * 640 * 480], 640, 480);
/// let mut m = Clip::open("clip-vit-base-patch32.mim")?;
/// let picture = m.embed_images(&[Image::new(&rgb, width, height)?])?;
/// let texts = m.embed_texts(&["a photo of a cat", "a photo of a dog"])?;
/// let mut chances = Vec::new();
/// m.scores_into(&picture, &texts, &mut chances)?;
/// println!("{chances:?}");
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Clip {
    file: Map,
    cfg: ClipConfig,
    words: Words,
    net: Net,
    scale: f64,
    eye: Eye,
    g: Engine,
    /// The end of the weights in the engine.
    base: Mark,
    steps: Vec<Step>,
    buf: Buffers,
}

impl Clip {
    /// The model of the file at `path`, read into memory.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the file cannot be read, and as
    /// [`from_map`](Self::from_map).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_map(Map::read(path)?)
    }

    /// The model of a file in memory. Weights of 32-bit and 16-bit floats
    /// are read where they are; others are decoded.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the file is damaged or lacks something,
    /// and [`StatError::Unsupported`] if it is of another kind of model.
    pub fn from_map(map: Map) -> Result<Self> {
        let w = Weights::new(&map)?;
        let md = w.f.metadata().map_err(crate::model::file_error)?;
        let cfg = ClipConfig::read(md)?;
        let words = Words::read(md, cfg.vocab)?;
        let mut g = Engine::new();
        let net = Net::new(&w, &mut g, &cfg)?;
        // Held to 100, as in its training.
        let scale = f64::from(w.scalar("logit_scale")?).min(100f64.ln()).exp();
        if !scale.is_finite() {
            return bad("the scale of the scores is out of range");
        }
        Ok(Self {
            file: map,
            eye: Eye::new(cfg.resize, cfg.image_size, cfg.mean, cfg.std),
            cfg,
            words,
            net,
            scale,
            base: g.mark(),
            g,
            steps: Vec::new(),
            buf: Buffers::default(),
        })
    }

    /// Another model of the same file in memory, for another thread.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    pub fn fork(&self) -> Result<Self> {
        Self::from_map(self.file.clone())
    }

    /// The model's shape.
    #[must_use]
    pub fn config(&self) -> &ClipConfig {
        &self.cfg
    }

    /// The length of an embedding.
    #[must_use]
    pub fn width(&self) -> usize {
        self.cfg.width
    }

    /// What the similarity of a picture and a text is multiplied by before
    /// the softmax over the texts.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The ids of a text's tokens as the encoder reads them, the first and
    /// the last one of each text included.
    #[must_use]
    pub fn tokens(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.words.encode(text, self.cfg.context, &mut out);
        out
    }

    /// Writes what the encoder sees of each picture to `out`, `[pictures,
    /// 3, image_size, image_size]`: the shorter side resized by a bicubic
    /// filter, the middle square, each color less its mean and divided by
    /// its deviation.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    pub fn prepare_into(&mut self, images: &[Image<'_>], out: &mut Vec<f32>) -> Result<()> {
        let n = self.cfg.pixels();
        let size = images.len().checked_mul(n);
        let size = size.ok_or(StatError::MemoryBudget)?;
        out.clear();
        out.try_reserve(size).map_err(|_| StatError::MemoryBudget)?;
        out.resize(size, 0.0);
        for (img, out) in images.iter().zip(out.chunks_exact_mut(n)) {
            self.eye.see(img, out)?;
        }
        Ok(())
    }

    /// Writes what the encoder sees of a picture to `out`, `[3, image_size,
    /// image_size]`.
    pub(super) fn prepare_one(&mut self, image: &Image<'_>, out: &mut [f32]) -> Result<()> {
        self.eye.see(image, out)
    }

    /// The embeddings of pictures: see
    /// [`embed_images_into`](Self::embed_images_into).
    ///
    /// # Errors
    ///
    /// As [`embed_images_into`](Self::embed_images_into).
    pub fn embed_images(&mut self, images: &[Image<'_>]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.embed_images_into(images, &mut out)?;
        Ok(out)
    }

    /// Writes the embeddings of pictures to `out`, `[pictures, width]`, each
    /// of length 1.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    pub fn embed_images_into(&mut self, images: &[Image<'_>], out: &mut Vec<f32>) -> Result<()> {
        out.clear();
        let mut pixels = std::mem::take(&mut self.buf.pixels);
        let mut r = Ok(());
        for part in images.chunks(PICTURES) {
            r = self
                .prepare_into(part, &mut pixels)
                .and_then(|()| self.pictures(&pixels, out));
            if r.is_err() {
                break;
            }
        }
        self.buf.pixels = pixels;
        r
    }

    /// Writes the embeddings of prepared pictures, as
    /// [`prepare_into`](Self::prepare_into) gives them, to `out`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] unless `pixels` holds whole
    /// pictures.
    pub fn embed_pixels_into(&mut self, pixels: &[f32], out: &mut Vec<f32>) -> Result<()> {
        out.clear();
        self.whole(pixels)?;
        for part in pixels.chunks(PICTURES * self.cfg.pixels()) {
            self.pictures(part, out)?;
        }
        Ok(())
    }

    fn whole(&self, pixels: &[f32]) -> Result<()> {
        let n = self.cfg.pixels();
        if pixels.len().is_multiple_of(n) {
            return Ok(());
        }
        Err(StatError::DimensionMismatch {
            expected: pixels.len().next_multiple_of(n),
            found: pixels.len(),
        })
    }

    fn pictures(&mut self, pixels: &[f32], out: &mut Vec<f32>) -> Result<()> {
        let n = pixels.len() / self.cfg.pixels();
        let i = self.step(Kind::Pictures(n))?;
        let s = &self.steps[i];
        self.g.set(s.input, pixels)?;
        self.g.replay(&s.tape)?;
        let d = self.cfg.width;
        for v in self.g.read(s.out)?.chunks_exact(d) {
            let at = out.len();
            out.resize(at + d, 0.0);
            unit(v, &mut out[at..]);
        }
        Ok(())
    }

    /// Writes the vectors of prepared pictures' patches, as they are `skip`
    /// layers before the encoder's end, to `out`, `[pictures, patches,
    /// vision.dim]`. Vision-language models read these.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if there are no more layers than
    /// `skip`, and [`StatError::DimensionMismatch`] unless `pixels` holds
    /// whole pictures.
    pub fn patches_into(&mut self, pixels: &[f32], skip: usize, out: &mut Vec<f32>) -> Result<()> {
        out.clear();
        self.whole(pixels)?;
        let layers = self.cfg.vision.layers.saturating_sub(skip);
        if layers == 0 {
            return Err(StatError::InvalidParameter("no layer is left"));
        }
        for part in pixels.chunks(PICTURES * self.cfg.pixels()) {
            let n = part.len() / self.cfg.pixels();
            let i = self.step(Kind::Patches(n, layers))?;
            let s = &self.steps[i];
            self.g.set(s.input, part)?;
            self.g.replay(&s.tape)?;
            out.extend_from_slice(self.g.read(s.out)?);
        }
        Ok(())
    }

    /// The embeddings of texts: see
    /// [`embed_texts_into`](Self::embed_texts_into).
    ///
    /// # Errors
    ///
    /// As [`embed_texts_into`](Self::embed_texts_into).
    pub fn embed_texts<S: AsRef<str>>(&mut self, texts: &[S]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.embed_texts_into(texts, &mut out)?;
        Ok(out)
    }

    /// Writes the embeddings of texts to `out`, `[texts, width]`, each of
    /// length 1. What of a text is past the model's context is left out.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn embed_texts_into<S: AsRef<str>>(
        &mut self,
        texts: &[S],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let (b, d) = (&mut self.buf, self.cfg.width);
        let size = texts.len().checked_mul(d).ok_or(StatError::MemoryBudget)?;
        if u32::try_from(texts.len()).is_err() {
            return Err(StatError::MemoryBudget);
        }
        b.tokens.clear();
        b.rows.clear();
        for t in texts {
            let from = b.tokens.len();
            self.words
                .encode(t.as_ref(), self.cfg.context, &mut b.tokens);
            b.rows.push([from, b.tokens.len() - from]);
        }
        out.clear();
        out.resize(size, 0.0);
        let mut order = std::mem::take(&mut b.order);
        order.clear();
        order.extend(0..texts.len() as u32);
        let rows = &b.rows;
        order.sort_unstable_by_key(|&i| (rows[i as usize][1], i));
        let mut r = Ok(());
        for part in order.chunks(TEXTS) {
            r = self.texts(part, out);
            if r.is_err() {
                break;
            }
        }
        self.buf.order = order;
        r
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn texts(&mut self, part: &[u32], out: &mut [f32]) -> Result<()> {
        let longest = part.iter().map(|&i| self.buf.rows[i as usize][1]).max();
        let s = longest.unwrap_or(1).next_multiple_of(ROUND);
        let s = s.min(self.cfg.context);
        let i = self.step(Kind::Texts(part.len(), s))?;
        let b = &mut self.buf;
        b.ids.clear();
        b.ends.clear();
        for (k, &i) in part.iter().enumerate() {
            let [from, len] = b.rows[i as usize];
            // No token sees those after it, so any will do for the rest.
            b.ids
                .extend(b.tokens[from..from + len].iter().map(|&t| t as i32));
            b.ids.resize((k + 1) * s, self.words.last as i32);
            b.ends.push((k * s + len - 1) as i32);
        }
        let step = &self.steps[i];
        self.g.set_i32(step.input, &b.ids)?;
        if let Some(e) = step.ends {
            self.g.set_i32(e, &b.ends)?;
        }
        self.g.replay(&step.tape)?;
        let d = self.cfg.width;
        let y = self.g.read(step.out)?.chunks_exact(d);
        for (&i, y) in part.iter().zip(y) {
            unit(y, &mut out[i as usize * d..][..d]);
        }
        Ok(())
    }

    /// Writes the chance of each text for each picture to `out`, `[pictures,
    /// texts]`, given their embeddings: the softmax over the texts of
    /// [`scale`](Self::scale) times the similarities.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] unless both hold whole embeddings.
    pub fn scores_into(&self, pictures: &[f32], texts: &[f32], out: &mut Vec<f64>) -> Result<()> {
        let d = self.cfg.width;
        for v in [pictures, texts] {
            if v.len() % d != 0 {
                return Err(StatError::DimensionMismatch {
                    expected: v.len().next_multiple_of(d),
                    found: v.len(),
                });
            }
        }
        out.clear();
        for p in pictures.chunks_exact(d) {
            let at = out.len();
            let mut top = f64::NEG_INFINITY;
            for t in texts.chunks_exact(d) {
                let pairs = p.iter().zip(t);
                let s: f64 = pairs.map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                let s = self.scale * s;
                top = top.max(s);
                out.push(s);
            }
            let row = &mut out[at..];
            row.iter_mut().for_each(|s| *s = (*s - top).exp());
            let sum: f64 = row.iter().sum();
            row.iter_mut().for_each(|s| *s /= sum);
        }
        Ok(())
    }

    /// The place of the recorded step of a kind, recorded now if need be.
    fn step(&mut self, kind: Kind) -> Result<usize> {
        if let Some(i) = self.steps.iter().position(|s| s.kind == kind) {
            return Ok(i);
        }
        if self.steps.len() >= STEPS || self.g.memory() > ROOM {
            self.steps.clear();
            self.g.release(self.base)?;
            self.g.trim();
        }
        let mark = self.g.mark();
        match self.record(kind) {
            Ok(s) => self.steps.push(s),
            Err(e) => {
                self.g.release(mark)?;
                return Err(e);
            }
        }
        Ok(self.steps.len() - 1)
    }

    fn record(&mut self, kind: Kind) -> Result<Step> {
        let (g, net, c) = (&mut self.g, &self.net, &self.cfg);
        let (input, mut ends) = match kind {
            Kind::Pictures(n) | Kind::Patches(n, _) => {
                let s = c.image_size;
                (g.zeroed(DType::F32, &[n, 3, s, s])?, None)
            }
            Kind::Texts(n, s) => (g.zeroed(DType::I32, &[n * s])?, None),
        };
        let y = match kind {
            Kind::Pictures(n) => {
                let x = net.seen(g, c, input, n)?;
                let x = c.vision.run(g, &net.vision, x, Attention::default())?;
                let d = c.vision.dim;
                let x = g.shrink(x, &[0, 0, 0], &[n, 1, d])?;
                let x = g.reshape(x, &[n, d])?;
                let x = net.after.run(g, x)?;
                net.to_shared.run(g, x)?
            }
            Kind::Patches(n, layers) => {
                let x = net.seen(g, c, input, n)?;
                let layers = &net.vision[..layers];
                let x = c.vision.run(g, layers, x, Attention::default())?;
                g.shrink(x, &[0, 1, 0], &[n, c.patches(), c.vision.dim])?
            }
            Kind::Texts(n, s) => {
                let d = c.text.dim;
                let x = net.words.rows(g, input)?;
                let x = g.reshape(x, &[n, s, d])?;
                let p = net.word_places.wide(g)?;
                let p = g.shrink(p, &[0, 0], &[s, d])?;
                let x = g.add(x, p)?;
                let causal = Attention {
                    causal: Some(0),
                    ..Attention::default()
                };
                let x = c.text.run(g, &net.text, x, causal)?;
                let x = g.reshape(x, &[n * s, d])?;
                let e = g.zeroed(DType::I32, &[n])?;
                ends = Some(e);
                let x = g.take(x, 0, e)?;
                let x = net.last.run(g, x)?;
                net.text_to_shared.run(g, x)?
            }
        };
        let size = g.shape(y)?.numel();
        let out = g.reshape(y, &[size])?;
        let tape = g.record_step(&[out])?;
        Ok(Step {
            kind,
            input,
            ends,
            out,
            tape,
        })
    }
}

impl Net {
    /// The class's place and the patches of `n` prepared pictures, as the
    /// first layer gets them.
    fn seen(&self, g: &mut Engine, c: &ClipConfig, pixels: Lazy, n: usize) -> Result<Lazy> {
        let (p, d) = (c.patch_size, c.vision.dim);
        let side = c.image_size / p;
        let x = g.reshape(pixels, &[n, 3, side, p, side, p])?;
        let x = g.permute(x, &[0, 2, 4, 1, 3, 5])?;
        let x = g.reshape(x, &[n, side * side, 3 * p * p])?;
        let x = self.patch.product(g, x)?;
        let class = self.class.wide(g)?;
        let class = g.expand(class, &[n, 1, d])?;
        let x = g.cat(&[class, x], 1)?;
        let places = self.places.wide(g)?;
        let x = g.add(x, places)?;
        self.before.run(g, x)
    }
}

impl Words {
    /// Appends the tokens of `text` between the first and the last one, at
    /// most `context` in all.
    fn encode(&self, text: &str, context: usize, out: &mut Vec<u32>) {
        out.push(self.first);
        self.bpe.encode_into(text, context - 2, out);
        out.push(self.last);
    }
}

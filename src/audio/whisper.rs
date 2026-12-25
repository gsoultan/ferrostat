//! OpenAI's Whisper, read from `.mim` files: speech into text.

use super::{Mel, MelSpectrogram};
use crate::engine::{Attention, DType, Engine, Lazy, Mark, Tape, Window};
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::model::parts::{gelu, Heads, Keys, Linear, Norm, Weight, Weights};
use crate::text::bpe::byte_of;
use mim::{MetadataView, ValueRef};
use std::path::Path;

/// Tokens that run at once, at most.
const CHUNK: usize = 64;
/// OpenAI's thresholds: a window whose first token is likely to be the one
/// for no speech, and of whose text the model is unsure, holds none.
const NO_SPEECH: f64 = 0.6;
const UNSURE: f64 = -1.0;
/// A window whose root mean square is less is not listened to.
const SILENCE: f64 = 1e-4;
/// A run of tokens repeated that often ends a window, and the longest run
/// that is looked for.
const REPEATS: usize = 4;
const LONGEST: usize = 16;

fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::BadModel(what))
}

/// The shape of a [`Whisper`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WhisperConfig {
    /// Tokens in the vocabulary.
    pub vocab: usize,
    /// Features of each position's vector.
    pub dim: usize,
    /// Bands of the spectrogram: 80, or 128 for the third large model.
    pub mels: usize,
    /// Positions of the encoder: 1500 for 30 seconds.
    pub audio_context: usize,
    /// Positions of the decoder: 448.
    pub text_context: usize,
    /// Layers of the encoder and of the decoder.
    pub layers: [usize; 2],
    /// Heads of attention, likewise.
    pub heads: [usize; 2],
    /// Features between the two products of a feed-forward layer, likewise.
    pub hidden: [usize; 2],
    /// Samples a second: 16 000.
    pub rate: usize,
    /// Samples of each frame's Fourier transform: 400.
    pub fft: usize,
    /// Samples between frames: 160.
    pub hop: usize,
    /// Seconds of a window: 30.
    pub seconds: usize,
}

impl WhisperConfig {
    fn read(md: MetadataView<'_>) -> Result<Self> {
        if md.get_str("general.architecture") != Some("whisper") {
            return Err(StatError::Unsupported(
                "another architecture than Whisper's",
            ));
        }
        let k = &mut Keys::new(md, "whisper");
        let mut both = |key: &str, most: i64| -> Result<[usize; 2]> {
            Ok([
                k.int(&format!("encoder.{key}"), None, 1..=most)?,
                k.int(&format!("decoder.{key}"), None, 1..=most)?,
            ])
        };
        let (layers, heads) = (both("block_count", 1 << 8)?, both("head_count", 1 << 16)?);
        let hidden = both("feed_forward_length", 1 << 18)?;
        let c = Self {
            vocab: k.int("vocab_size", None, 1..=1 << 24)?,
            dim: k.int("embedding_length", None, 1..=1 << 16)?,
            mels: k.int("mel_bins", Some(80), 1..=1024)?,
            audio_context: k.int("encoder.context_length", Some(1500), 1..=1 << 20)?,
            text_context: k.int("decoder.context_length", Some(448), 8..=1 << 16)?,
            layers,
            heads,
            hidden,
            rate: k.int("sample_rate", Some(16_000), 1..=1 << 20)?,
            fft: k.int("fft_length", Some(400), 2..=1 << 16)?,
            hop: k.int("hop_length", Some(160), 1..=1 << 16)?,
            seconds: k.int("chunk_length", Some(30), 1..=600)?,
        };
        let split = heads.iter().all(|h| c.dim.is_multiple_of(*h));
        if !split || c.hop > c.fft || 2 * c.audio_context != c.frames() {
            return bad("the hyperparameters of a Whisper model do not fit together");
        }
        Ok(c)
    }

    /// Samples in a window.
    #[must_use]
    pub fn samples(&self) -> usize {
        self.seconds * self.rate
    }

    /// Frames of a window's spectrogram.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.samples() / self.hop.max(1)
    }
}

/// The mel filters of Whisper's feature extractor, `[bins, mels]`: triangles
/// on Slaney's scale from 0 to half the rate, each of an area of 1, as
/// librosa has them.
#[allow(clippy::cast_precision_loss)]
fn filters(c: &WhisperConfig) -> Vec<f64> {
    let step = 6.4f64.ln() / 27.0;
    let mel = |hz: f64| {
        if hz < 1000.0 {
            3.0 * hz / 200.0
        } else {
            15.0 + (hz / 1000.0).ln() / step
        }
    };
    let hertz = |m: f64| {
        if m < 15.0 {
            200.0 * m / 3.0
        } else {
            1000.0 * (step * (m - 15.0)).exp()
        }
    };
    let bins = c.fft / 2 + 1;
    let top = mel(c.rate as f64 / 2.0);
    let at = |i: usize| hertz(top * i as f64 / (c.mels + 1) as f64);
    let mut out = vec![0.0; bins * c.mels];
    for k in 0..c.mels {
        let (a, b, z) = (at(k), at(k + 1), at(k + 2));
        for i in 0..bins {
            let f = (c.rate / 2) as f64 * i as f64 / (bins - 1) as f64;
            let (up, down) = ((f - a) / (b - a), (z - f) / (z - b));
            out[i * c.mels + k] = up.min(down).max(0.0) * 2.0 / (z - a);
        }
    }
    out
}

/// The tokens of a file, and those that say what to do.
#[derive(Clone, Debug)]
struct Words {
    /// What each token of text stands for, end to end.
    bytes: Vec<u8>,
    ends: Vec<u32>,
    eos: u32,
    start: u32,
    transcribe: Option<u32>,
    translate: Option<u32>,
    no_times: u32,
    no_speech: Option<u32>,
    languages: Vec<(String, u32)>,
    /// Never written, and not written first.
    never: Vec<u32>,
    not_first: Vec<u32>,
}

impl Words {
    #[allow(clippy::cast_possible_truncation)]
    fn read(md: MetadataView<'_>, vocab: usize) -> Result<Self> {
        if md.get_str("tokenizer.ggml.model") != Some("gpt2") {
            return Err(StatError::Unsupported("another tokenizer than Whisper's"));
        }
        let tokens: Vec<&str> = match md.get("tokenizer.ggml.tokens") {
            Some(ValueRef::Strings(v)) => v.iter().collect(),
            _ => return bad("the file has no tokens"),
        };
        let kinds: Vec<i64> = match md.get("tokenizer.ggml.token_type") {
            Some(ValueRef::Ints(v)) => v.ints().collect(),
            _ => return bad("the file has no types of its tokens"),
        };
        if tokens.len() != vocab || kinds.len() != vocab {
            return bad("the tokens do not fit the vocabulary");
        }
        let special = |i: usize| kinds[i] == 3;
        let find = |s: &str| {
            let i = (0..vocab).find(|&i| special(i) && tokens[i] == s);
            i.map(|i| i as u32)
        };
        let need = |s: &str| find(s).ok_or(StatError::BadModel("a special token is missing"));
        let (eos, start) = (need("<|endoftext|>")?, need("<|startoftranscript|>")?);
        let translate = find("<|translate|>");
        // The languages are the tokens between those two.
        let between = start as usize + 1..translate.unwrap_or(0) as usize;
        let languages = between
            .filter(|&i| special(i))
            .filter_map(|i| {
                let code = tokens[i].strip_prefix("<|")?.strip_suffix("|>")?;
                Some((code.to_owned(), i as u32))
            })
            .collect();
        let list = |key: &str| -> Vec<u32> {
            let Some(ValueRef::Ints(v)) = md.get(key) else {
                return Vec::new();
            };
            let ids = v.ints().filter_map(|i| u32::try_from(i).ok());
            ids.filter(|&i| (i as usize) < vocab).collect()
        };
        let (mut bytes, mut ends) = (Vec::new(), Vec::with_capacity(eos as usize));
        for (i, t) in tokens.iter().enumerate().take(eos as usize) {
            for c in t.chars().filter(|_| !special(i)) {
                match byte_of(c) {
                    Some(b) => bytes.push(b),
                    None => bytes.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                }
            }
            ends.push(u32::try_from(bytes.len()).map_err(|_| StatError::MemoryBudget)?);
        }
        Ok(Self {
            bytes,
            ends,
            eos,
            start,
            transcribe: find("<|transcribe|>"),
            translate,
            no_times: need("<|notimestamps|>")?,
            no_speech: find("<|nospeech|>").or_else(|| find("<|nocaptions|>")),
            languages,
            never: list("whisper.suppress_tokens"),
            not_first: list("whisper.begin_suppress_tokens"),
        })
    }

    /// The text of tokens, without the special ones.
    fn text(&self, ids: &[u32], bytes: &mut Vec<u8>) -> String {
        bytes.clear();
        for &i in ids {
            let i = i as usize;
            let Some(&end) = self.ends.get(i) else {
                continue;
            };
            let from = i.checked_sub(1).map_or(0, |i| self.ends[i]);
            bytes.extend_from_slice(&self.bytes[from as usize..end as usize]);
        }
        String::from_utf8_lossy(bytes).trim().to_owned()
    }

    /// Bars the tokens that may not be written: those of the file's lists,
    /// and every special one but the end.
    fn bar(&self, logits: &mut [f32], first: bool) {
        let end = self.eos as usize;
        let last = logits[end];
        logits[end..].fill(f32::NEG_INFINITY);
        logits[end] = last;
        let more: &[u32] = if first { &self.not_first } else { &[] };
        for &i in self.never.iter().chain(more) {
            logits[i as usize] = f32::NEG_INFINITY;
        }
    }
}

/// A layer that normalizes before each of its parts.
#[derive(Debug)]
struct Layer {
    norm: Norm,
    heads: Heads,
    /// The decoder's look at the sound.
    cross: Option<(Norm, Heads)>,
    mlp_norm: Norm,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn read(
        w: &Weights<'_>,
        g: &mut Engine,
        prefix: &str,
        d: usize,
        count: usize,
        hidden: usize,
        cross: bool,
    ) -> Result<Self> {
        let norm = |g: &mut Engine, s: &str| w.norm(g, &format!("{prefix}.{s}"), d, 1e-5);
        let heads = |g: &mut Engine, s: &str| -> Result<Heads> {
            let mut one = |p: &str, bias| w.linear(g, &format!("{prefix}.{s}.{p}"), [d, d], bias);
            Ok(Heads {
                q: one("q_proj", true)?,
                k: one("k_proj", false)?,
                v: one("v_proj", true)?,
                out: one("out_proj", true)?,
                count,
            })
        };
        Ok(Self {
            norm: norm(g, "self_attn_layer_norm")?,
            heads: heads(g, "self_attn")?,
            cross: if cross {
                Some((
                    norm(g, "encoder_attn_layer_norm")?,
                    heads(g, "encoder_attn")?,
                ))
            } else {
                None
            },
            mlp_norm: norm(g, "final_layer_norm")?,
            up: w.linear(g, &format!("{prefix}.fc1"), [hidden, d], true)?,
            down: w.linear(g, &format!("{prefix}.fc2"), [d, hidden], true)?,
        })
    }

    fn mlp(&self, g: &mut Engine, x: Lazy) -> Result<Lazy> {
        let h = self.mlp_norm.run(g, x)?;
        let h = self.up.run(g, h)?;
        let h = gelu(g, h)?;
        let h = self.down.run(g, h)?;
        g.add(x, h)
    }
}

#[derive(Debug)]
struct Net {
    conv: [[Weight; 2]; 2],
    places: Weight,
    encoder: Vec<Layer>,
    heard: Norm,
    words: Weight,
    word_places: Weight,
    decoder: Vec<Layer>,
    last: Norm,
}

impl Net {
    fn new(w: &Weights<'_>, g: &mut Engine, c: &WhisperConfig) -> Result<Self> {
        let d = c.dim;
        let mut conv = |name: &str, from: usize| -> Result<[Weight; 2]> {
            Ok([
                w.get(g, &format!("{name}.weight"), &[d, from, 3])?,
                w.get(g, &format!("{name}.bias"), &[d])?,
            ])
        };
        let conv = [
            conv("model.encoder.conv1", c.mels)?,
            conv("model.encoder.conv2", d)?,
        ];
        let mut stack = |i: usize, side: &str| -> Result<Vec<Layer>> {
            let one = |l: usize| {
                let p = format!("model.{side}.layers.{l}");
                Layer::read(w, g, &p, d, c.heads[i], c.hidden[i], i == 1)
            };
            (0..c.layers[i]).map(one).collect()
        };
        let (encoder, decoder) = (stack(0, "encoder")?, stack(1, "decoder")?);
        let table = |g: &mut Engine, name: &str, n: usize| w.get(g, name, &[n, d]);
        Ok(Self {
            conv,
            places: table(g, "model.encoder.embed_positions.weight", c.audio_context)?,
            encoder,
            heard: w.norm(g, "model.encoder.layer_norm", d, 1e-5)?,
            words: table(g, "model.decoder.embed_tokens.weight", c.vocab)?,
            word_places: table(g, "model.decoder.embed_positions.weight", c.text_context)?,
            decoder,
            last: w.norm(g, "model.decoder.layer_norm", d, 1e-5)?,
        })
    }
}

/// The recorded encoder: from a spectrogram to the sound's features, and
/// its keys and values in each layer of the decoder.
#[derive(Debug)]
struct Ear {
    mel: Lazy,
    out: Lazy,
    seen: Vec<[Lazy; 2]>,
    /// The decoder's own keys and values.
    kept: Vec<[Lazy; 2]>,
    tape: Tape,
}

/// The recorded decoder of `n` tokens.
#[derive(Debug)]
struct Step {
    n: usize,
    ids: Lazy,
    at: Lazy,
    mask: Lazy,
    out: Lazy,
    tape: Tape,
}

/// How [`Whisper::transcribe`] listens.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Speech<'a> {
    /// The code of the language spoken, such as "en" or "de". Without one
    /// it is found from the first window with speech.
    pub language: Option<&'a str>,
    /// Writes an English translation and not what is said. For multilingual
    /// models.
    pub translate: bool,
    /// The most tokens for each window; 0 stands for half the decoder's
    /// context, 224, as OpenAI's.
    pub max_tokens: usize,
}

/// The text of one window of a sound.
#[derive(Clone, PartialEq, Debug)]
pub struct Segment {
    /// When it starts, in seconds.
    pub start: f64,
    /// When it ends.
    pub end: f64,
    /// What is said.
    pub text: String,
}

/// What [`Whisper::transcribe`] heard.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Transcript {
    /// The code of the language, given or found; empty if nothing was
    /// said.
    pub language: String,
    /// The windows with speech.
    pub segments: Vec<Segment>,
}

impl Transcript {
    /// All that was said.
    #[must_use]
    pub fn text(&self) -> String {
        let all: Vec<&str> = self.segments.iter().map(|s| s.text.as_str()).collect();
        all.join(" ")
    }
}

/// OpenAI's Whisper, which turns speech into text: tiny to large,
/// English-only or multilingual.
///
/// mimir's `mim-import` writes such files from Hugging Face checkpoints.
/// Sound of any length is cut into windows of 30 seconds. Once it has
/// transcribed a window, listening and decoding allocate nothing: only the
/// text that is returned is new.
///
/// ```no_run
/// use ferrostat::audio::{Clip, Speech, Whisper};
///
/// # fn main() -> ferrostat::Result<()> {
/// let mut m = Whisper::open("whisper-base.mim")?;
/// let wav = std::fs::read("talk.wav").unwrap_or_default();
/// let clip = Clip::read_wav(&wav)?.resample(16_000)?;
/// let said = m.transcribe(&clip.samples, &Speech::default())?;
/// println!("{}: {}", said.language, said.text());
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Whisper {
    file: Map,
    cfg: WhisperConfig,
    words: Words,
    multilingual: bool,
    net: Net,
    mel: MelSpectrogram,
    g: Engine,
    /// The end of the weights in the engine.
    base: Mark,
    ear: Option<Ear>,
    steps: Vec<Step>,
    /// A window was heard, and that many tokens written since.
    heard: bool,
    len: usize,
    window: Vec<f32>,
    seen: Vec<f32>,
    ids: Vec<i32>,
    mask: Vec<f32>,
    logits: Vec<f32>,
    written: Vec<u32>,
    bytes: Vec<u8>,
}

impl Whisper {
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
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_map(map: Map) -> Result<Self> {
        let w = Weights::new(&map)?;
        let md = w.f.metadata().map_err(crate::model::file_error)?;
        let cfg = WhisperConfig::read(md)?;
        let words = Words::read(md, cfg.vocab)?;
        let multilingual = match md.get("whisper.multilingual") {
            Some(ValueRef::Bool(b)) => b,
            // As OpenAI's code tells.
            _ => cfg.vocab >= 51_865,
        };
        let mel = Mel {
            fft: cfg.fft,
            hop: cfg.hop,
            mels: cfg.mels,
            ..Mel::new(cfg.rate as u32)
        };
        let log = |p: f64| p.max(1e-10).log10();
        let mel = MelSpectrogram::with(mel, &filters(&cfg), log)?;
        let mut g = Engine::new();
        let net = Net::new(&w, &mut g, &cfg)?;
        Ok(Self {
            multilingual: multilingual && !words.languages.is_empty(),
            file: map,
            cfg,
            words,
            net,
            mel,
            base: g.mark(),
            g,
            ear: None,
            steps: Vec::new(),
            heard: false,
            len: 0,
            window: Vec::new(),
            seen: Vec::new(),
            ids: Vec::new(),
            mask: Vec::new(),
            logits: Vec::new(),
            written: Vec::new(),
            bytes: Vec::new(),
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
    pub fn config(&self) -> &WhisperConfig {
        &self.cfg
    }

    /// Whether it knows other languages than English, and translates.
    #[must_use]
    pub fn multilingual(&self) -> bool {
        self.multilingual
    }

    /// The codes of the languages that it knows.
    #[must_use]
    pub fn languages(&self) -> Vec<&str> {
        if !self.multilingual {
            return vec!["en"];
        }
        self.words.languages.iter().map(|l| l.0.as_str()).collect()
    }

    // ----- one window ----------------------------------------------------

    /// Writes the spectrogram of a window of samples to `out`, `[mels,
    /// frames]`, as Whisper's feature extractor computes it: of fewer
    /// samples than a window has, as if silence followed.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for more samples than
    /// [`samples`](WhisperConfig::samples), and [`StatError::NaNInput`] if
    /// one is no number.
    #[allow(clippy::cast_possible_truncation)]
    pub fn spectrogram_into(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<()> {
        let (c, x) = (&self.cfg, &mut self.window);
        if samples.len() > c.samples() {
            return Err(StatError::InvalidParameter("more samples than a window's"));
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(StatError::NaNInput);
        }
        x.clear();
        x.extend_from_slice(samples);
        x.resize(c.samples(), 0.0);
        // The last frame, past the window's end, is left out.
        let (m, n) = (c.mels, c.frames());
        let rows = &self.mel.by_frame(x)?[..m * n];
        let top = rows.iter().fold(f64::NEG_INFINITY, |t, &v| t.max(v));
        out.clear();
        out.resize(m * n, 0.0);
        for (f, row) in rows.chunks_exact(m).enumerate() {
            for (k, &v) in row.iter().enumerate() {
                out[k * n + f] = ((v.max(top - 8.0) + 4.0) / 4.0) as f32;
            }
        }
        Ok(())
    }

    /// Listens to a window of samples, for the text that
    /// [`feed`](Self::feed) goes on with, and returns the encoder's
    /// features, `[audio_context, dim]`.
    ///
    /// # Errors
    ///
    /// As [`spectrogram_into`](Self::spectrogram_into).
    pub fn hear(&mut self, samples: &[f32]) -> Result<&[f32]> {
        self.heard = false;
        self.len = 0;
        let mut seen = std::mem::take(&mut self.seen);
        let r = self.spectrogram_into(samples, &mut seen);
        self.seen = seen;
        r?;
        if self.ear.is_none() {
            self.g.release(self.base)?;
            self.steps.clear();
            self.ear = Some(self.record_ear()?);
        }
        let Some(ear) = &self.ear else {
            return Err(StatError::EmptyInput);
        };
        self.g.set(ear.mel, &self.seen)?;
        self.g.replay(&ear.tape)?;
        self.heard = true;
        self.g.read(ear.out)
    }

    fn record_ear(&mut self) -> Result<Ear> {
        let (g, net, c) = (&mut self.g, &self.net, &self.cfg);
        let d = c.dim;
        let mel = g.zeroed(DType::F32, &[c.mels, c.frames()])?;
        let mut kept = Vec::with_capacity(c.layers[1]);
        for _ in 0..c.layers[1] {
            let shape = [1, c.heads[1], c.text_context, d / c.heads[1]];
            kept.push([g.zeroed(DType::F32, &shape)?, g.zeroed(DType::F32, &shape)?]);
        }
        let mut x = g.reshape(mel, &[1, c.mels, c.frames()])?;
        for (i, &[w, b]) in net.conv.iter().enumerate() {
            let how = Window {
                stride: i + 1,
                padding: 1,
                ..Window::default()
            };
            let (w, b) = (w.wide(g)?, b.wide(g)?);
            x = g.conv(x, w, Some(b), how)?;
            x = gelu(g, x)?;
        }
        let x = g.permute(x, &[0, 2, 1])?;
        let places = net.places.wide(g)?;
        let mut x = g.add(x, places)?;
        for l in &net.encoder {
            let h = l.norm.run(g, x)?;
            let h = l.heads.run(g, h, Attention::default())?;
            x = g.add(x, h)?;
            x = l.mlp(g, x)?;
        }
        let x = net.heard.run(g, x)?;
        let mut seen = Vec::with_capacity(net.decoder.len());
        for (_, h) in net.decoder.iter().filter_map(|l| l.cross.as_ref()) {
            seen.push([h.part(g, &h.k, x)?, h.part(g, &h.v, x)?]);
        }
        let out = g.reshape(x, &[c.audio_context * d])?;
        let mut all = vec![out];
        // Each in memory of its own, in the order in which it is read.
        for t in seen.iter_mut().flatten() {
            *t = g.copied(*t)?;
            all.push(*t);
        }
        let tape = g.record_step(&all)?;
        Ok(Ear {
            mel,
            out,
            seen,
            kept,
            tape,
        })
    }

    /// The tokens written since the window was heard.
    #[must_use]
    pub fn position(&self) -> usize {
        self.len
    }

    /// Runs `tokens` after those fed since the last [`hear`](Self::hear),
    /// and returns the logits of the token after them, `[vocab]`.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without tokens, and
    /// [`StatError::InvalidParameter`] before a window is heard, past the
    /// decoder's context or for a token that is not in the vocabulary.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() {
            return Err(StatError::EmptyInput);
        }
        if tokens.iter().any(|&t| t as usize >= self.cfg.vocab) {
            return Err(StatError::InvalidParameter("token out of the vocabulary"));
        }
        if !self.heard {
            return Err(StatError::InvalidParameter("hear a window first"));
        }
        if tokens.len() > self.cfg.text_context - self.len {
            return Err(StatError::InvalidParameter(
                "more tokens than the context holds",
            ));
        }
        let mut rest = tokens;
        loop {
            // Powers of two, so that there are few steps to record.
            let n = CHUNK.min(1 << rest.len().ilog2());
            let (now, later) = rest.split_at(n);
            let out = self.step(now)?;
            self.len += n;
            if later.is_empty() {
                return self.g.read(out);
            }
            rest = later;
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn step(&mut self, tokens: &[u32]) -> Result<Lazy> {
        let (n, all) = (tokens.len(), self.cfg.text_context);
        let i = if let Some(i) = self.steps.iter().position(|s| s.n == n) {
            i
        } else {
            let mark = self.g.mark();
            match self.record(n) {
                Ok(s) => self.steps.push(s),
                Err(e) => {
                    self.g.release(mark)?;
                    return Err(e);
                }
            }
            self.steps.len() - 1
        };
        let s = &self.steps[i];
        self.ids.clear();
        self.ids.extend(tokens.iter().map(|&t| t as i32));
        self.g.set_i32(s.ids, &self.ids)?;
        self.ids.clear();
        self.ids.extend((self.len..self.len + n).map(|p| p as i32));
        self.g.set_i32(s.at, &self.ids)?;
        self.mask.clear();
        for p in self.len..self.len + n {
            let row = self.mask.len();
            self.mask.resize(row + p + 1, 0.0);
            self.mask.resize(row + all, f32::NEG_INFINITY);
        }
        self.g.set(s.mask, &self.mask)?;
        self.g.replay(&s.tape)?;
        Ok(s.out)
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn record(&mut self, n: usize) -> Result<Step> {
        let (g, net, c) = (&mut self.g, &self.net, &self.cfg);
        let Some(ear) = &self.ear else {
            return Err(StatError::EmptyInput);
        };
        let ids = g.zeroed(DType::I32, &[n])?;
        let at = g.zeroed(DType::I32, &[n])?;
        // Until the inputs are set, the positions are all the next one,
        // which is free.
        g.set_i32(at, &vec![self.len as i32; n])?;
        let mask = g.zeroed(DType::F32, &[1, 1, n, c.text_context])?;
        let how = Attention {
            mask: Some(mask),
            ..Attention::default()
        };
        let x = net.words.rows(g, ids)?;
        let p = net.word_places.rows(g, at)?;
        let x = g.add(x, p)?;
        let mut x = g.reshape(x, &[1, n, c.dim])?;
        for ((l, kept), &[ck, cv]) in net.decoder.iter().zip(&ear.kept).zip(&ear.seen) {
            let h = l.norm.run(g, x)?;
            let a = &l.heads;
            let q = a.part(g, &a.q, h)?;
            let (mut k, mut v) = (a.part(g, &a.k, h)?, a.part(g, &a.v, h)?);
            for (new, old) in [(&mut k, kept[0]), (&mut v, kept[1])] {
                *new = g.put(old, 2, at, *new)?;
                g.assign(old, *new)?;
            }
            let h = a.see(g, [q, k, v], how)?;
            x = g.add(x, h)?;
            if let Some((norm, a)) = &l.cross {
                let h = norm.run(g, x)?;
                let q = a.part(g, &a.q, h)?;
                let h = a.see(g, [q, ck, cv], Attention::default())?;
                x = g.add(x, h)?;
            }
            x = l.mlp(g, x)?;
        }
        let x = g.shrink(x, &[0, n - 1, 0], &[1, 1, c.dim])?;
        let x = net.last.run(g, x)?;
        let y = net.words.product(g, x)?;
        let out = g.reshape(y, &[c.vocab])?;
        let tape = g.record_step(&[out])?;
        Ok(Step {
            n,
            ids,
            at,
            mask,
            out,
            tape,
        })
    }

    // ----- whole sounds --------------------------------------------------

    /// Writes down what is said in `samples`, of one channel at the model's
    /// [`rate`](WhisperConfig::rate), window by window: the likeliest token
    /// each time.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a language that the model does
    /// not know, [`StatError::Unsupported`] to translate with an
    /// English-only model, and [`StatError::NaNInput`] if a sample is no
    /// number.
    pub fn transcribe(&mut self, samples: &[f32], how: &Speech<'_>) -> Result<Transcript> {
        self.transcribe_with(samples, how, &mut |_, _| true)
    }

    /// As [`transcribe`](Self::transcribe), and calls `each` after every
    /// window with the number of windows done and of all. Where it returns
    /// false, the transcript ends.
    ///
    /// # Errors
    ///
    /// As [`transcribe`](Self::transcribe).
    #[allow(clippy::cast_precision_loss)]
    pub fn transcribe_with(
        &mut self,
        samples: &[f32],
        how: &Speech<'_>,
        each: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Transcript> {
        let mut said = Transcript::default();
        let mut language = None;
        if let Some(code) = how.language {
            let known = &self.words.languages;
            let unknown = StatError::InvalidParameter("a language that the model does not know");
            if self.multilingual {
                let i = known.iter().position(|l| l.0 == code);
                language = Some(i.ok_or(unknown)?);
            } else if code != "en" {
                return Err(unknown);
            }
            code.clone_into(&mut said.language);
        }
        if how.translate && !(self.multilingual && self.words.translate.is_some()) {
            return Err(StatError::Unsupported(
                "translation by an English-only model",
            ));
        }
        if !self.multilingual {
            "en".clone_into(&mut said.language);
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(StatError::NaNInput);
        }
        let most = match how.max_tokens {
            0 => self.cfg.text_context / 2,
            n => n,
        };
        let (size, rate) = (self.cfg.samples(), self.cfg.rate as f64);
        let all = samples.len().div_ceil(size).max(1);
        for w in 0..all {
            let from = w * size;
            let part = &samples[from..samples.len().min(from + size)];
            if loudness(part) >= SILENCE {
                let spoken = self.write(part, &mut language, how.translate, most)?;
                if let Some(i) = language.filter(|_| said.language.is_empty()) {
                    said.language.clone_from(&self.words.languages[i].0);
                }
                if spoken {
                    let text = self.words.text(&self.written, &mut self.bytes);
                    if !text.is_empty() {
                        said.segments.push(Segment {
                            start: from as f64 / rate,
                            end: (from + part.len()) as f64 / rate,
                            text,
                        });
                    }
                }
            }
            if !each(w + 1, all) {
                break;
            }
        }
        Ok(said)
    }

    /// Writes the tokens of a window to `written`, and finds its language
    /// if it is not known. Returns whether there is speech in it.
    fn write(
        &mut self,
        samples: &[f32],
        language: &mut Option<usize>,
        translate: bool,
        most: usize,
    ) -> Result<bool> {
        self.hear(samples)?;
        let start = [self.words.start];
        self.next(&start)?;
        let mut prompt = [0; 3];
        let mut n = 0;
        let mut push = |t: u32| {
            prompt[n] = t;
            n += 1;
        };
        let words = &self.words;
        if self.multilingual {
            let i = language.unwrap_or_else(|| {
                let of = |i: usize| self.logits[words.languages[i].1 as usize];
                let better = |a, b| if of(b) > of(a) { b } else { a };
                (0..words.languages.len()).reduce(better).unwrap_or(0)
            });
            *language = Some(i);
            push(words.languages[i].1);
            let task = if translate {
                words.translate
            } else {
                words.transcribe
            };
            if let Some(t) = task {
                push(t);
            }
        }
        push(words.no_times);
        let silent = words
            .no_speech
            .map_or(0.0, |t| chance(&self.logits, t).exp());
        self.next(&prompt[..n])?;
        let most = most.min(self.cfg.text_context - self.len);
        let mut out = std::mem::take(&mut self.written);
        out.clear();
        let mut sure = 0.0;
        let mut r = Ok(());
        while out.len() < most {
            self.words.bar(&mut self.logits, out.is_empty());
            let next = likeliest(&self.logits);
            sure += chance(&self.logits, next);
            if next == self.words.eos {
                break;
            }
            out.push(next);
            let again = repeated(&out);
            if again > 0 {
                out.truncate(out.len() - again);
                break;
            }
            if out.len() < most {
                r = self.next(&[next]);
                if r.is_err() {
                    break;
                }
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let sure = sure / (out.len() + 1) as f64;
        self.written = out;
        r?;
        Ok(silent <= NO_SPEECH || sure >= UNSURE)
    }

    /// Feeds `tokens` and keeps the logits, to bar tokens in them.
    fn next(&mut self, tokens: &[u32]) -> Result<()> {
        let mut kept = std::mem::take(&mut self.logits);
        let r = self.feed(tokens).map(|y| {
            kept.clear();
            kept.extend_from_slice(y);
        });
        self.logits = kept;
        r
    }
}

#[allow(clippy::cast_precision_loss)]
fn loudness(x: &[f32]) -> f64 {
    let s: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (s / x.len().max(1) as f64).sqrt()
}

/// The first of the greatest numbers.
#[allow(clippy::cast_possible_truncation)]
fn likeliest(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

/// The logarithm of the softmax of `x` at `i`.
fn chance(x: &[f32], i: u32) -> f64 {
    let top = f64::from(x[likeliest(x) as usize]);
    let sum: f64 = x.iter().map(|&v| (f64::from(v) - top).exp()).sum();
    f64::from(x[i as usize]) - top - sum.ln()
}

/// How many tokens to drop from the end of `out` if it ends in a run of
/// tokens repeated [`REPEATS`] times, as a decoder caught in a loop writes:
/// all but the first copy.
fn repeated(out: &[u32]) -> usize {
    for n in 1..=LONGEST.min(out.len() / REPEATS) {
        let end = &out[out.len() - n * REPEATS..];
        if end[n..] == end[..end.len() - n] {
            return n * (REPEATS - 1);
        }
    }
    0
}

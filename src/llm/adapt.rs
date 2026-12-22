//! Changing a language model of a file: LoRA pairs, merging them,
//! quantizing, and saving.

use super::net::{Net, Pair, Weight, NAMES};
use super::{LoraConfig, Pretrained};
use crate::engine::{DType, Engine, Lazy};
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::model::{file_error, stored, Stored};
use crate::random::Rng;
use crate::tensor::{quant, QType, Tape, Tensor, Var};
use mim::{Metadata, SectionKind, Value, ValueRef};
use std::path::Path;

const NONE: StatError = StatError::InvalidParameter("the model has no LoRA pairs");
const TAKEN: StatError = StatError::InvalidParameter("the model already has LoRA pairs");

fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::BadModel(what))
}

/// The LoRA pairs of a model, as parameters of a tape of their own.
#[derive(Debug, Default)]
pub(super) struct Pairs {
    pub(super) tape: Tape<f32>,
    alpha: f64,
    /// The engine's copies are older than the tape's.
    stale: bool,
}

impl Pairs {
    pub(super) fn is_empty(&self) -> bool {
        self.tape.n_params() == 0
    }

    /// A copy, whose parameters go by the same names.
    pub(super) fn duplicate(&self) -> Result<Self> {
        let mut tape = Tape::new();
        for p in self.tape.params() {
            tape.param(self.tape.value(p)?.clone())?;
        }
        let (alpha, stale) = (self.alpha, false);
        Ok(Self { tape, alpha, stale })
    }

    /// Puts the pairs on a new engine.
    pub(super) fn place(&mut self, net: &mut Net, g: &mut Engine) -> Result<()> {
        for p in net.layers.iter_mut().flat_map(|l| &mut l.proj) {
            if let Some(p) = &mut p.pair {
                for (v, t) in [p.a, p.b].into_iter().zip(&mut p.on) {
                    let v = self.tape.value(v)?;
                    *t = g.data(v.data(), v.dims())?;
                }
            }
        }
        self.stale = false;
        Ok(())
    }

    /// Writes what has changed on the tape to the engine.
    pub(super) fn sync(&mut self, net: &Net, g: &mut Engine) -> Result<()> {
        if self.stale {
            for p in net.layers.iter().flat_map(|l| &l.proj) {
                if let Some(p) = &p.pair {
                    for (v, t) in [p.a, p.b].into_iter().zip(p.on) {
                        g.set(t, self.tape.value(v)?.data())?;
                    }
                }
            }
            self.stale = false;
        }
        Ok(())
    }

    /// The parameters of all blocks or of one, on the tape and the engine.
    pub(super) fn on(&self, net: &Net, layer: Option<usize>) -> (Vec<Var>, Vec<Lazy>) {
        let (mut at, mut on) = (Vec::new(), Vec::new());
        for (i, l) in net.layers.iter().enumerate() {
            if layer.is_none_or(|x| x == i) {
                for p in l.proj.iter().filter_map(|p| p.pair) {
                    at.extend([p.a, p.b]);
                    on.extend(p.on);
                }
            }
        }
        (at, on)
    }
}

/// `v` as the elements of a weight of type `to`, in memory of its own.
fn packed(v: Vec<f32>, to: DType, shape: &[usize]) -> Result<Stored> {
    let map = match to {
        DType::F32 => Map::from_words(v),
        DType::Quant(q) => {
            let size = q.bytes(v.len()).ok_or(StatError::MemoryBudget)?;
            let mut b = Vec::new();
            b.try_reserve_exact(size)
                .map_err(|_| StatError::MemoryBudget)?;
            b.resize(size, 0);
            quant::quantize(q, &v, &mut b)?;
            Map::from_bytes(&b)?
        }
        _ => {
            let mut g = Engine::new();
            let t = g.data_as(&v, to, &[v.len()])?;
            Map::from_words(g.words_of(t)?.to_vec())
        }
    };
    Ok(Stored {
        map,
        at: 0,
        dtype: to,
        shape: shape.to_vec(),
    })
}

impl Pretrained {
    /// The parameters of the pairs, A of `[rank, in]` then B of `[out,
    /// rank]` for each, block by block in the order of
    /// [`PROJECTIONS`](super::PROJECTIONS), with their gradients.
    #[must_use]
    pub fn adapters(&self) -> &Tape<f32> {
        &self.pairs.tape
    }

    /// [`adapters`](Self::adapters) to step with an
    /// [`Optimizer`](crate::nn::optim::Optimizer).
    pub fn adapters_mut(&mut self) -> &mut Tape<f32> {
        self.pairs.stale = true;
        &mut self.pairs.tape
    }

    fn give(&mut self, at: [usize; 2], a: Tensor<f32>, b: Tensor<f32>, scale: f64) -> Result<()> {
        let (a, b) = (self.pairs.tape.param(a)?, self.pairs.tape.param(b)?);
        let l = &mut self.net.layers[at[0]].proj[at[1]];
        let on = [l.w.t; 2];
        l.pair = Some(Pair { a, b, on, scale });
        Ok(())
    }

    /// Puts a trainable pair next to the projections that `cfg` targets in
    /// every block: `y += alpha / rank · (x · Aᵀ) · Bᵀ`. The weights stay
    /// as they are. A fresh pair changes nothing until it trains. A text
    /// that was started has to start again.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for an empty configuration, or if
    /// the model has pairs.
    #[allow(clippy::cast_precision_loss)]
    pub fn add_lora(&mut self, cfg: LoraConfig) -> Result<()> {
        cfg.check()?;
        if !self.pairs.is_empty() {
            return Err(TAKEN);
        }
        let mut rng = Rng::seed_from_u64(cfg.seed);
        let r = cfg.rank;
        for l in 0..self.net.layers.len() {
            for i in (0..NAMES.len()).filter(|&i| cfg.targets[i]) {
                let s = &self.net.layers[l].proj[i].w.s.shape;
                let (out, inp) = (s[0], s[1]);
                let bound = 1.0 / (inp as f64).sqrt();
                let a = crate::nn::uniform(&[r, inp], bound, &mut rng)?;
                let b = Tensor::zeros(&[out, r])?;
                self.give([l, i], a, b, cfg.alpha / r as f64)?;
            }
        }
        self.pairs.alpha = cfg.alpha;
        self.rebuild()
    }

    /// Writes the pairs alone as an adapter file of the format, a few
    /// megabytes next to a model of gigabytes. `base`, the lowercase hex
    /// SHA-256 of the model's file, keeps the adapter from being applied to
    /// another, and `name` names it: either may be empty.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] without pairs or for a `base` of
    /// another form, and [`StatError::Io`] if writing fails.
    pub fn save_adapter(&self, path: impl AsRef<Path>, base: &str, name: &str) -> Result<()> {
        if self.pairs.is_empty() {
            return Err(NONE);
        }
        let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        if !base.is_empty() && (base.len() != 64 || !base.bytes().all(hex)) {
            return Err(StatError::InvalidParameter(
                "a SHA-256 is 64 lowercase hexadecimal digits",
            ));
        }
        let mut md = Metadata::new();
        let text = |s: &str| Value::String(s.to_owned());
        md.insert("general.type", text("adapter"));
        md.insert("adapter.type", text("lora"));
        md.insert("adapter.lora.alpha", Value::Float(self.pairs.alpha));
        md.insert("general.architecture", text(self.arch().name()));
        if !base.is_empty() {
            md.insert("adapter.base.sha256", text(base));
        }
        if !name.is_empty() {
            md.insert("general.name", text(name));
        }
        let md = md.encode().map_err(file_error)?;
        let mut all = Vec::new();
        for l in self.net.layers.iter().flat_map(|l| &l.proj) {
            if let Some(p) = &l.pair {
                for (v, end) in [(p.a, ".lora_a"), (p.b, ".lora_b")] {
                    let v = self.pairs.tape.value(v)?;
                    let b: Vec<u8> = v.data().iter().flat_map(|x| x.to_le_bytes()).collect();
                    let s = [v.dims()[0] as u64, v.dims()[1] as u64];
                    all.push((l.w.name.clone() + end, s, b));
                }
            }
        }
        let mut w = mim::Writer::new();
        for (name, s, b) in &all {
            w.add_tensor(name, mim::DType::F32, s, b)
                .map_err(file_error)?;
        }
        w.add_section(SectionKind::METADATA, false, &md)
            .map_err(file_error)?;
        w.write_file(path).map_err(written)
    }

    /// Puts the pairs of an adapter file on the model, to run it with them
    /// or to train them further. If it fails, the model is as before. A
    /// text that was started has to start again.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the file is not an adapter of weights
    /// that the model has, [`StatError::InvalidParameter`] if the model has
    /// pairs or the file cannot be read.
    #[allow(clippy::cast_precision_loss)]
    pub fn load_adapter(&mut self, path: impl AsRef<Path>) -> Result<()> {
        if !self.pairs.is_empty() {
            return Err(TAKEN);
        }
        let map = Map::read(path)?;
        let f = mim::File::parse(map.bytes()).map_err(file_error)?;
        let md = f.metadata().map_err(file_error)?;
        if md.get_str("general.type") != Some("adapter")
            || md.get_str("adapter.type") != Some("lora")
            || f.section(SectionKind::GRAPH).is_some()
        {
            return bad("the file is not a LoRA adapter");
        }
        // Families share names, and at times shapes, of weights.
        let family = md.get_str("general.architecture");
        if family.is_some_and(|a| a != self.arch().name()) {
            return bad("the adapter is of a model of another family");
        }
        let alpha = match md.get("adapter.lora.alpha") {
            Some(ValueRef::Float(x)) => x,
            Some(ValueRef::Int(n)) => n as f64,
            Some(ValueRef::Uint(n)) => n as f64,
            _ => 0.0,
        };
        if !(alpha > 0.0 && alpha.is_finite()) {
            return bad("the adapter has no scale");
        }
        let floats = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let t = f.tensor(name);
            let t = t.ok_or(StatError::BadModel("half of a LoRA pair is missing"))?;
            let s = stored(&map, &f, &t)?;
            if !s.dtype.is_float() || s.shape.len() != 2 || s.numel() == 0 {
                return bad("a LoRA pair is of two matrices of floats");
            }
            let mut g = Engine::new();
            let t = s.leaf(&mut g)?;
            let mut v = vec![0.0; s.numel()];
            g.read_floats(t, &mut v)?;
            Ok((v, s.shape))
        };
        let mut found = Vec::new();
        for (l, layer) in self.net.layers.iter().enumerate() {
            for (i, p) in layer.proj.iter().enumerate() {
                let name = p.w.name.as_str();
                let (la, lb) = (format!("{name}.lora_a"), format!("{name}.lora_b"));
                if f.tensor(&la).is_none() && f.tensor(&lb).is_none() {
                    continue;
                }
                let ((a, sa), (b, sb)) = (floats(&la)?, floats(&lb)?);
                if sa[0] != sb[1] || [sb[0], sa[1]] != p.w.s.shape[..] {
                    return bad("a LoRA pair does not fit the weight that it adapts");
                }
                found.push(([l, i], Tensor::from_vec(&sa, a)?, Tensor::from_vec(&sb, b)?));
            }
        }
        if found.is_empty() || found.len() * 2 != f.num_tensors() {
            return bad("the adapter is of weights that the model does not have");
        }
        for (at, a, b) in found {
            let r = a.dims()[0] as f64;
            self.give(at, a, b, alpha / r)?;
        }
        self.pairs.alpha = alpha;
        self.rebuild()
    }

    /// The elements of a weight, by an engine of its own.
    fn floats_of(w: &Weight, plus: Option<(&[f32], &[f32], f64)>) -> Result<Vec<f32>> {
        let mut g = Engine::new();
        let mut t = w.s.leaf(&mut g)?;
        if w.s.dtype != DType::F32 {
            t = g.cast(t, DType::F32)?;
        }
        if let Some((a, b, scale)) = plus {
            let (out, inp) = (w.s.shape[0], w.s.shape[1]);
            let r = a.len() / inp.max(1);
            let (a, b) = (g.data(a, &[r, inp])?, g.data(b, &[out, r])?);
            let d = g.matmul(b, a)?;
            #[allow(clippy::cast_possible_truncation)]
            let d = g.mul_scalar(d, scale as f32)?;
            t = g.add(t, d)?;
        }
        g.realize(&[t])?;
        Ok(g.read(t)?.to_vec())
    }

    /// Folds the pairs into the weights that they adapt, `W + alpha / rank
    /// · B · A`, and takes them away: the model computes what it did with
    /// them, without their products, and [`save`](Self::save)s as a whole.
    /// Each weight keeps its type: a quantized one is quantized again,
    /// which costs about one more rounding. If it fails, the model is as
    /// before.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] without pairs, and
    /// [`StatError::MemoryBudget`] without memory.
    pub fn merge_lora(&mut self) -> Result<()> {
        if self.pairs.is_empty() {
            return Err(NONE);
        }
        let mut new = Vec::new();
        for l in self.net.layers.iter().flat_map(|l| &l.proj) {
            if let Some(p) = &l.pair {
                let (a, b) = (self.pairs.tape.value(p.a)?, self.pairs.tape.value(p.b)?);
                let v = Self::floats_of(&l.w, Some((a.data(), b.data(), p.scale)))?;
                new.push(packed(v, l.w.s.dtype, &l.w.s.shape)?);
            }
        }
        let mut new = new.into_iter();
        for l in self.net.layers.iter_mut().flat_map(|l| &mut l.proj) {
            if l.pair.take().is_some() {
                if let Some(s) = new.next() {
                    (l.w.s, l.w.changed) = (s, true);
                }
            }
        }
        self.pairs = Pairs::default();
        self.rebuild()
    }

    /// Gives each matrix of weights that `to` names a type the elements in
    /// that type.
    fn retype(&mut self, to: impl Fn(&Weight, bool) -> Option<DType>) -> Result<()> {
        let mut new = Vec::new();
        let mut at = |w: &Weight, outer: bool| -> Result<()> {
            let s = match to(w, outer).filter(|&d| d != w.s.dtype) {
                Some(d) => Some(packed(Self::floats_of(w, None)?, d, &w.s.shape)?),
                None => None,
            };
            new.push(s);
            Ok(())
        };
        at(&self.net.embed, true)?;
        for p in self.net.layers.iter().flat_map(|l| &l.proj) {
            at(&p.w, false)?;
        }
        if let Some(w) = &self.net.output {
            at(w, true)?;
        }
        let mut new = new.into_iter();
        let all = std::iter::once(&mut self.net.embed)
            .chain(
                self.net
                    .layers
                    .iter_mut()
                    .flat_map(|l| l.proj.iter_mut().map(|p| &mut p.w)),
            )
            .chain(&mut self.net.output);
        for w in all {
            if let Some(Some(s)) = new.next() {
                (w.s, w.changed) = (s, true);
            }
        }
        self.rebuild()
    }

    /// Keeps the float weights in fewer bits: those of the blocks'
    /// projections as `to`, and the embedding and the output projection,
    /// which few bits hurt more, as `Q8_0`. A projection whose rows are not
    /// whole blocks of `to` is `Q8_0` too. Weights that are quantized stay
    /// as they are. A text that was started has to start again.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] while the model has pairs, or for
    /// rows that are not whole blocks of 32, and
    /// [`StatError::MemoryBudget`] without memory.
    pub fn quantize(&mut self, to: QType) -> Result<()> {
        if !self.pairs.is_empty() {
            return Err(StatError::InvalidParameter("merge the LoRA pairs first"));
        }
        self.retype(|w, outer| {
            let whole = w.s.shape[1].is_multiple_of(to.block_size());
            let q = if outer || !whole { QType::Q8_0 } else { to };
            w.s.dtype.is_float().then_some(DType::Quant(q))
        })?;
        self.half = false;
        Ok(())
    }

    /// Decodes the matrices of weights to 32-bit floats, whose products are
    /// exact where those of quantized weights round. A text that was
    /// started has to start again.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    pub fn dequantize(&mut self) -> Result<()> {
        self.retype(|_, _| Some(DType::F32))?;
        self.half = false;
        Ok(())
    }

    /// Keeps the float weights as `bfloat16`, in half the memory of 32-bit
    /// ones, and what blocks hand to each other in
    /// [`backward`](Self::backward), or both in 32 bits again. Products
    /// and the pairs stay in 32 bits, and so do the norms and biases. What
    /// a weight lost to 16 bits stays lost. A text that was started has to
    /// start again.
    ///
    /// # Errors
    ///
    /// [`StatError::MemoryBudget`] without memory.
    pub fn set_half(&mut self, on: bool) -> Result<()> {
        let to = if on { DType::BF16 } else { DType::F32 };
        self.retype(|w, _| w.s.dtype.is_float().then_some(to))?;
        self.half = on;
        Ok(())
    }

    /// Writes the model as a file that [`open`](Self::open) reads: the
    /// file it came from, with its metadata and the rest of what it holds,
    /// and the weights that changed in the place of the old ones. The graph
    /// is kept if no weight has another type than before; training state
    /// and signatures are not.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] while the model has pairs, and
    /// [`StatError::Io`] if writing fails: the old file, if there was one,
    /// is then as before.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        if !self.pairs.is_empty() {
            return Err(StatError::InvalidParameter("merge the LoRA pairs first"));
        }
        let f = self.file()?;
        let mut changed = std::collections::BTreeMap::new();
        let weights = std::iter::once(&self.net.embed)
            .chain(self.net.layers.iter().flat_map(|l| &l.proj).map(|p| &p.w))
            .chain(&self.net.output);
        for w in weights.filter(|w| w.changed) {
            changed.insert(w.name.as_str(), &w.s);
        }
        let mut out = mim::Writer::new();
        let mut same = true;
        let infos: Vec<_> = f.tensors().collect();
        for t in &infos {
            let (of, data) = match changed.get(t.name) {
                Some(s) => (s.file_type(), s.bytes()?),
                None => (t.dtype, f.tensor_data(t)),
            };
            same &= of == t.dtype;
            out.add_tensor(t.name, of, t.shape.dims(), data)
                .map_err(file_error)?;
        }
        for s in f.sections().iter() {
            let gone = [
                SectionKind::WEIGHTS,
                SectionKind::TRAINING,
                SectionKind::SIGNATURE,
                SectionKind::REPACK_CACHE,
            ];
            if gone.contains(&s.kind) || s.kind == SectionKind::GRAPH && !same {
                continue;
            }
            out.add_section(s.kind, s.required(), f.section_bytes(&s))
                .map_err(file_error)?;
        }
        out.write_file(path).map_err(written)
    }
}

/// The error of writing a file.
#[allow(clippy::needless_pass_by_value)]
fn written(e: mim::Error) -> StatError {
    match e.code() {
        mim::Code::Io => StatError::Io(std::io::ErrorKind::Other),
        _ => file_error(e),
    }
}

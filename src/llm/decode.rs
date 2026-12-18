//! Token-by-token decoding with key and value caches, and sampling.

use super::{Llm, Proj};
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::{Float, Tape};

/// Output columns each parallel task of a matrix-vector product computes.
const COLS: usize = 64;

/// Runs an [`Llm`] one token at a time, keeping every block's keys and
/// values, so each new token costs one pass over the weights. It reads
/// the weights from the model's tape and allocates nothing after
/// [`new`](Self::new).
#[derive(Debug, Clone)]
pub struct Decoder<T: Float = f32> {
    cfg: super::LlmConfig,
    cap: usize,
    len: usize,
    /// `[layers, kv_heads, cap, head_dim]`.
    keys: Vec<T>,
    values: Vec<T>,
    x: Vec<T>,
    h: Vec<T>,
    q: Vec<T>,
    k: Vec<T>,
    v: Vec<T>,
    ctx: Vec<T>,
    o: Vec<T>,
    g: Vec<T>,
    u: Vec<T>,
    att: Vec<T>,
    low: Vec<T>,
    logits: Vec<T>,
}

impl<T: Float> Decoder<T> {
    /// Caches for up to `capacity` positions (at most the model's context).
    pub fn new(llm: &Llm, capacity: usize) -> Result<Self> {
        let c = llm.cfg;
        if capacity == 0 || capacity > c.context {
            return Err(StatError::InvalidParameter(
                "capacity must be between 1 and the context",
            ));
        }
        let kv = c.kv_heads * c.head_dim;
        let cache = c.layers * kv * capacity;
        let rank = llm.max_rank();
        let z = |n: usize| vec![T::ZERO; n];
        Ok(Self {
            cfg: c,
            cap: capacity,
            len: 0,
            keys: z(cache),
            values: z(cache),
            x: z(c.embed),
            h: z(c.embed),
            q: z(c.heads * c.head_dim),
            k: z(kv),
            v: z(kv),
            ctx: z(c.heads * c.head_dim),
            o: z(c.embed),
            g: z(c.hidden),
            u: z(c.hidden),
            att: z(capacity),
            low: z(rank),
            logits: z(c.vocab),
        })
    }

    /// Positions held.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no position is held.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Positions the caches can hold.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Forgets every position, to start a new text.
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// The logits of the last token run, `[vocab]`.
    pub fn logits(&self) -> &[T] {
        &self.logits
    }

    /// Runs `token` at the next position and returns the logits of the
    /// token after it, `[vocab]`.
    pub fn step(&mut self, tape: &Tape<T>, llm: &Llm, token: u32) -> Result<&[T]> {
        let c = llm.cfg;
        if self.cfg != c || self.low.len() < llm.max_rank() {
            return Err(StatError::InvalidParameter(
                "decoder made for another model",
            ));
        }
        if self.len >= self.cap {
            return Err(StatError::InvalidParameter("decoder caches are full"));
        }
        let t = token as usize;
        if t >= c.vocab {
            return Err(StatError::InvalidParameter("token out of the vocabulary"));
        }
        let pos = self.len;
        let e = c.embed;
        let emb = tape.value(llm.embed)?.data();
        self.x.copy_from_slice(&emb[t * e..(t + 1) * e]);
        if c.gemma {
            let s = T::from_f64((e as f64).sqrt());
            self.x.iter_mut().for_each(|v| *v *= s);
        }
        let (hn, kvh, d) = (c.heads, c.kv_heads, c.head_dim);
        let rep = hn / kvh;
        let scale = T::from_f64(c.scale());
        let cap = self.cap;
        for (l, b) in llm.blocks.iter().enumerate() {
            rms_into(&self.x, tape.value(b.attn_norm)?.data(), c.eps, &mut self.h);
            gemv(tape, &b.proj[0], &self.h, &mut self.q, &mut self.low)?;
            gemv(tape, &b.proj[1], &self.h, &mut self.k, &mut self.low)?;
            gemv(tape, &b.proj[2], &self.h, &mut self.v, &mut self.low)?;
            if let (Some(qn), Some(kn)) = (b.q_norm, b.k_norm) {
                let (qn, kn) = (tape.value(qn)?.data(), tape.value(kn)?.data());
                for head in self.q.chunks_exact_mut(d) {
                    rms_in_place(head, qn, c.eps);
                }
                for head in self.k.chunks_exact_mut(d) {
                    rms_in_place(head, kn, c.eps);
                }
            }
            let rope = llm.rope_of(l);
            let half = c.rope_dim / 2;
            if half > 0 {
                let (co, si) = (
                    &rope.cos[pos * half..(pos + 1) * half],
                    &rope.sin[pos * half..(pos + 1) * half],
                );
                for head in self.q.chunks_exact_mut(d).chain(self.k.chunks_exact_mut(d)) {
                    rotate(head, co, si, half, c.rope_interleaved);
                }
            }
            let base = l * kvh * cap * d;
            for (j, (kh, vh)) in self
                .k
                .chunks_exact(d)
                .zip(self.v.chunks_exact(d))
                .enumerate()
            {
                let at = base + (j * cap + pos) * d;
                self.keys[at..at + d].copy_from_slice(kh);
                self.values[at..at + d].copy_from_slice(vh);
            }
            let lo = if c.is_local(l) {
                (pos + 1).saturating_sub(c.window)
            } else {
                0
            };
            let att = &mut self.att[lo..=pos];
            for (head, (qh, out)) in self
                .q
                .chunks_exact(d)
                .zip(self.ctx.chunks_exact_mut(d))
                .enumerate()
            {
                let kb = base + (head / rep) * cap * d;
                let mut top = T::NEG_INFINITY;
                for (j, a) in (lo..=pos).zip(att.iter_mut()) {
                    let kr = &self.keys[kb + j * d..kb + (j + 1) * d];
                    let mut s = T::ZERO;
                    for (&x, &y) in qh.iter().zip(kr) {
                        s += x * y;
                    }
                    s *= scale;
                    if c.attn_softcap > 0.0 {
                        let cap_ = T::from_f64(c.attn_softcap);
                        s = (s * T::from_f64(1.0 / c.attn_softcap)).tanh() * cap_;
                    }
                    *a = s;
                    top = top.max(s);
                }
                let mut sum = T::ZERO;
                for a in att.iter_mut() {
                    *a = (*a - top).exp();
                    sum += *a;
                }
                let inv = T::ONE / sum;
                out.iter_mut().for_each(|v| *v = T::ZERO);
                for (j, &a) in (lo..=pos).zip(att.iter()) {
                    let w = a * inv;
                    let vr = &self.values[kb + j * d..kb + (j + 1) * d];
                    for (o, &y) in out.iter_mut().zip(vr) {
                        *o += w * y;
                    }
                }
            }
            gemv(tape, &b.proj[3], &self.ctx, &mut self.o, &mut self.low)?;
            if let Some(pn) = b.post_attn_norm {
                rms_in_place(&mut self.o, tape.value(pn)?.data(), c.eps);
            }
            for (x, &o) in self.x.iter_mut().zip(&self.o) {
                *x += o;
            }
            rms_into(&self.x, tape.value(b.mlp_norm)?.data(), c.eps, &mut self.h);
            gemv(tape, &b.proj[4], &self.h, &mut self.g, &mut self.low)?;
            gemv(tape, &b.proj[5], &self.h, &mut self.u, &mut self.low)?;
            for (g, &u) in self.g.iter_mut().zip(&self.u) {
                let a = if c.gemma {
                    gelu_tanh(*g)
                } else {
                    *g / (T::ONE + (-*g).exp())
                };
                *g = a * u;
            }
            gemv(tape, &b.proj[6], &self.g, &mut self.o, &mut self.low)?;
            if let Some(pn) = b.post_mlp_norm {
                rms_in_place(&mut self.o, tape.value(pn)?.data(), c.eps);
            }
            for (x, &o) in self.x.iter_mut().zip(&self.o) {
                *x += o;
            }
        }
        rms_into(&self.x, tape.value(llm.norm)?.data(), c.eps, &mut self.h);
        let h = &self.h;
        match llm.output {
            Some(w) => mat_vec(h, tape.value(w)?.data(), &mut self.logits),
            None => {
                // Each logit is the dot product with an embedding row.
                crate::ml::par::rows(&mut self.logits, COLS, COLS * e, |first, blk| {
                    for (i, out) in blk.iter_mut().enumerate() {
                        let row = &emb[(first * COLS + i) * e..(first * COLS + i + 1) * e];
                        let mut s = T::ZERO;
                        for (&a, &b) in h.iter().zip(row) {
                            s += a * b;
                        }
                        *out = s;
                    }
                });
            }
        }
        if c.final_softcap > 0.0 {
            let (cp, inv) = (
                T::from_f64(c.final_softcap),
                T::from_f64(1.0 / c.final_softcap),
            );
            self.logits
                .iter_mut()
                .for_each(|v| *v = (*v * inv).tanh() * cp);
        }
        self.len += 1;
        Ok(&self.logits)
    }

    /// Runs `prompt` from the positions held, then draws up to `max_new`
    /// tokens with `sampler`, each fed back in, appending them to `out`
    /// and stopping after `stop` if it is drawn. Fails before running
    /// anything if the caches cannot hold it all.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        tape: &Tape<T>,
        llm: &Llm,
        prompt: &[u32],
        max_new: usize,
        sampler: &mut Sampler,
        stop: Option<u32>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        if prompt.is_empty() {
            return Err(StatError::EmptyInput);
        }
        if self.len + prompt.len() + max_new.saturating_sub(1) > self.cap {
            return Err(StatError::InvalidParameter("decoder caches too small"));
        }
        for &t in prompt {
            self.step(tape, llm, t)?;
        }
        for i in 0..max_new {
            let t = sampler.sample(&self.logits)?;
            let t =
                u32::try_from(t).map_err(|_| StatError::InvalidParameter("token id too large"))?;
            out.push(t);
            if Some(t) == stop {
                break;
            }
            if i + 1 < max_new {
                self.step(tape, llm, t)?;
            }
        }
        Ok(())
    }
}

/// `y = x · W (+ bias) (+ (x·A)·B · scale)` for a projection.
fn gemv<T: Float>(tape: &Tape<T>, p: &Proj, x: &[T], y: &mut [T], low: &mut [T]) -> Result<()> {
    mat_vec(x, tape.value(p.w)?.data(), y);
    if let Some(b) = p.bias {
        for (v, &bv) in y.iter_mut().zip(tape.value(b)?.data()) {
            *v += bv;
        }
    }
    if let Some(l) = p.lora {
        let (a, bm) = (tape.value(l.a)?.data(), tape.value(l.b)?.data());
        let t = &mut low[..l.rank];
        t.iter_mut().for_each(|v| *v = T::ZERO);
        for (&xv, ar) in x.iter().zip(a.chunks_exact(l.rank)) {
            for (tv, &av) in t.iter_mut().zip(ar) {
                *tv += xv * av;
            }
        }
        let s = T::from_f64(l.scale);
        let out = y.len();
        for (&tv, br) in t.iter().zip(bm.chunks_exact(out)) {
            let f = tv * s;
            for (v, &bv) in y.iter_mut().zip(br) {
                *v += f * bv;
            }
        }
    }
    Ok(())
}

/// `y = x · W` for `W` of `[x.len(), y.len()]`, row-major; blocks of
/// output columns in parallel. Each output sums over `x` in order.
fn mat_vec<T: Float>(x: &[T], w: &[T], y: &mut [T]) {
    let out = y.len();
    crate::ml::par::rows(y, COLS, COLS * x.len(), |first, blk| {
        let c0 = first * COLS;
        let n = blk.len();
        blk.iter_mut().for_each(|v| *v = T::ZERO);
        for (&xv, row) in x.iter().zip(w.chunks_exact(out)) {
            for (v, &wv) in blk.iter_mut().zip(&row[c0..c0 + n]) {
                *v += xv * wv;
            }
        }
    });
}

/// `out = x / √(mean(x²) + eps) · γ`.
fn rms_into<T: Float>(x: &[T], gamma: &[T], eps: f64, out: &mut [T]) {
    let r = rms_factor(x, eps);
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(gamma) {
        *o = v * r * g;
    }
}

fn rms_in_place<T: Float>(x: &mut [T], gamma: &[T], eps: f64) {
    let r = rms_factor(x, eps);
    for (v, &g) in x.iter_mut().zip(gamma) {
        *v = *v * r * g;
    }
}

fn rms_factor<T: Float>(x: &[T], eps: f64) -> T {
    let mut s = T::ZERO;
    for &v in x {
        s += v * v;
    }
    let ms = s * (T::ONE / T::from_f64(x.len() as f64)) + T::from_f64(eps);
    T::ONE / ms.sqrt()
}

/// Rotates the first `2·half` features of one head.
fn rotate<T: Float>(head: &mut [T], cos: &[f64], sin: &[f64], half: usize, interleaved: bool) {
    for i in 0..half {
        let (co, si) = (T::from_f64(cos[i]), T::from_f64(sin[i]));
        let (a, b) = if interleaved {
            (2 * i, 2 * i + 1)
        } else {
            (i, i + half)
        };
        let (x1, x2) = (head[a], head[b]);
        head[a] = x1 * co - x2 * si;
        head[b] = x2 * co + x1 * si;
    }
}

fn gelu_tanh<T: Float>(x: T) -> T {
    let k = T::from_f64((2.0 / std::f64::consts::PI).sqrt());
    let inner = (x + T::from_f64(0.044_715) * (x * x * x)) * k;
    T::from_f64(0.5) * (x * (T::ONE + inner.tanh()))
}

/// The index of the first largest value (NaNs skipped; 0 if none).
pub(crate) fn argmax<T: Float>(x: &[T]) -> usize {
    let mut best = 0;
    let mut top = T::NEG_INFINITY;
    let mut seen = false;
    for (i, &v) in x.iter().enumerate() {
        if !v.is_nan() && (!seen || v > top) {
            best = i;
            top = v;
            seen = true;
        }
    }
    best
}

/// Draws the next token from logits: the likeliest at temperature 0 (or
/// with `top_k` 1); otherwise from the softmax of the logits divided by
/// the temperature, kept to the `top_k` likeliest tokens (0: all) and then
/// to the likeliest whose probabilities add up to `top_p` (nucleus
/// sampling; 0 or 1: all). Ties rank the lower id first. It allocates
/// only on its first draw.
#[derive(Debug, Clone)]
pub struct Sampler {
    temperature: f64,
    top_k: usize,
    top_p: f64,
    rng: Rng,
    idx: Vec<usize>,
    probs: Vec<f64>,
}

impl Sampler {
    /// A sampler seeded with `seed`.
    pub fn new(temperature: f64, top_k: usize, top_p: f64, seed: u64) -> Result<Self> {
        if !(temperature >= 0.0 && temperature.is_finite()) || !(0.0..=1.0).contains(&top_p) {
            return Err(StatError::InvalidParameter(
                "temperature must be ≥ 0 and top_p in [0, 1]",
            ));
        }
        Ok(Self {
            temperature,
            top_k,
            top_p,
            rng: Rng::seed_from_u64(seed),
            idx: Vec::new(),
            probs: Vec::new(),
        })
    }

    /// Always the likeliest token.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            rng: Rng::seed_from_u64(0),
            idx: Vec::new(),
            probs: Vec::new(),
        }
    }

    /// The probabilities the next draw from `logits` follows, written to
    /// `out` (`[vocab]`, zero outside the kept tokens).
    pub fn probabilities_into<T: Float>(&mut self, logits: &[T], out: &mut [f64]) -> Result<()> {
        if out.len() != logits.len() {
            return Err(StatError::DimensionMismatch {
                expected: logits.len(),
                found: out.len(),
            });
        }
        out.iter_mut().for_each(|v| *v = 0.0);
        if self.is_greedy() {
            check(logits)?;
            out[argmax(logits)] = 1.0;
            return Ok(());
        }
        let sum = self.weigh(logits)?;
        for (&i, &p) in self.idx.iter().zip(&self.probs) {
            out[i] = p / sum;
        }
        Ok(())
    }

    /// A token id drawn from `logits`, `[vocab]`.
    pub fn sample<T: Float>(&mut self, logits: &[T]) -> Result<usize> {
        if self.is_greedy() {
            check(logits)?;
            return Ok(argmax(logits));
        }
        let sum = self.weigh(logits)?;
        let mut r = self.rng.next_f64() * sum;
        for (&i, &p) in self.idx.iter().zip(&self.probs) {
            r -= p;
            if r < 0.0 {
                return Ok(i);
            }
        }
        Ok(self.idx.last().copied().unwrap_or(0))
    }

    fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }

    /// Fills `idx` with the candidates, likeliest first, and `probs` with
    /// their unnormalized weights; returns their sum.
    fn weigh<T: Float>(&mut self, logits: &[T]) -> Result<f64> {
        check(logits)?;
        let top = logits[argmax(logits)].to_f64();
        if top == f64::INFINITY {
            // One or more infinite logits take all the mass.
            self.idx.clear();
            self.probs.clear();
            for (i, v) in logits.iter().enumerate() {
                if v.to_f64() == f64::INFINITY {
                    self.idx.push(i);
                    self.probs.push(1.0);
                }
            }
            return Ok(self.idx.len() as f64);
        }
        self.candidates(logits);
        self.probs.clear();
        let mut sum = 0.0;
        for &i in &self.idx {
            let p = ((logits[i].to_f64() - top) / self.temperature).exp();
            self.probs.push(p);
            sum += p;
        }
        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut acc = 0.0;
            for (j, &p) in self.probs.iter().enumerate() {
                acc += p;
                if acc >= self.top_p * sum {
                    self.idx.truncate(j + 1);
                    self.probs.truncate(j + 1);
                    sum = acc;
                    break;
                }
            }
        }
        Ok(sum)
    }

    /// The `top_k` largest logits' ids (all when 0), largest first.
    fn candidates<T: Float>(&mut self, logits: &[T]) {
        let before = |a: usize, b: usize| logits[a] > logits[b] || logits[a] == logits[b] && a < b;
        let idx = &mut self.idx;
        idx.clear();
        let k = self.top_k;
        if k == 0 || k >= logits.len() {
            idx.extend(0..logits.len());
        } else {
            // The k best so far in a heap whose root is the worst of them.
            for i in 0..logits.len() {
                if idx.len() < k {
                    idx.push(i);
                    let mut j = idx.len() - 1;
                    while j > 0 && before(idx[(j - 1) / 2], idx[j]) {
                        idx.swap(j, (j - 1) / 2);
                        j = (j - 1) / 2;
                    }
                    continue;
                }
                if !before(i, idx[0]) {
                    continue;
                }
                idx[0] = i;
                let mut j = 0;
                loop {
                    let (mut w, l, r) = (j, 2 * j + 1, 2 * j + 2);
                    if l < k && before(idx[w], idx[l]) {
                        w = l;
                    }
                    if r < k && before(idx[w], idx[r]) {
                        w = r;
                    }
                    if w == j {
                        break;
                    }
                    idx.swap(j, w);
                    j = w;
                }
            }
        }
        idx.sort_unstable_by(|&a, &b| {
            if before(a, b) {
                std::cmp::Ordering::Less
            } else if a == b {
                std::cmp::Ordering::Equal
            } else {
                std::cmp::Ordering::Greater
            }
        });
    }
}

fn check<T: Float>(logits: &[T]) -> Result<()> {
    if logits.is_empty() {
        return Err(StatError::EmptyInput);
    }
    if logits.iter().any(|v| v.is_nan()) {
        return Err(StatError::NaNInput);
    }
    if logits.iter().all(|v| v.to_f64() == f64::NEG_INFINITY) {
        return Err(StatError::InvalidParameter("every logit is −∞"));
    }
    Ok(())
}

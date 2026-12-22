//! Audio (mimir's `audio`, torchaudio's transforms): WAV files in and out,
//! band-limited resampling, spectrograms, mel spectrograms and MFCCs, and
//! a convolutional network that classifies sounds from their log mel
//! spectrogram.
//!
//! ```
//! use ferrostat::audio::{AudioClassifier, Clip, Mel};
//! use ferrostat::tensor::Tape;
//! use ferrostat::random::Rng;
//!
//! // A 440 Hz tone, written as WAV and read back.
//! let tone: Vec<f32> = (0..8000).map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 8000.0).sin() * 0.5).collect();
//! let wav = Clip::new(tone, 8000).unwrap().to_wav();
//! let clip = Clip::read_wav(&wav).unwrap().resample(16000).unwrap().fit(16000);
//! assert_eq!((clip.samples.len(), clip.rate), (16000, 16000));
//!
//! let mut tape = Tape::<f32>::new();
//! let mut net = AudioClassifier::new(&mut tape, 3, Mel::new(16000), 0.125, &mut Rng::seed_from_u64(1)).unwrap();
//! let logits = net.forward(&mut tape, &clip.samples, 1).unwrap();
//! assert_eq!(tape.value(logits).unwrap().dims(), &[1, 3]);
//! ```

pub mod fft;
mod whisper;

pub use fft::{Complex, Fft, RealFft};
pub use whisper::{Segment, Speech, Transcript, Whisper, WhisperConfig};

use std::cell::RefCell;

use crate::error::{Result, StatError};
use crate::ml::par;
use crate::nn::{Activation, Module};
use crate::random::Rng;
use crate::tensor::{Float, Pool2d, Tape, Var};
use crate::vision::{ConvBn, Head};

fn bad_wav() -> StatError {
    StatError::InvalidParameter("not a PCM or float WAV file")
}

/// Sound: `samples` between −1 and 1, `rate` of them a second, one
/// channel.
#[derive(Debug, Clone, PartialEq)]
pub struct Clip {
    /// The samples.
    pub samples: Vec<f32>,
    /// Samples a second.
    pub rate: u32,
}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

impl Clip {
    /// A clip of `samples` at `rate` (at least 1) samples a second.
    pub fn new(samples: Vec<f32>, rate: u32) -> Result<Self> {
        if rate == 0 {
            return Err(StatError::InvalidParameter(
                "the sample rate must be at least 1",
            ));
        }
        Ok(Self { samples, rate })
    }

    /// The length in seconds.
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.rate.max(1))
    }

    /// Reads a WAV file of 8, 16, 24 or 32-bit integer or 32 or 64-bit
    /// float samples (`WAVE_FORMAT_EXTENSIBLE` too), averaging its
    /// channels into one. Malformed files give an error, never a panic.
    pub fn read_wav(b: &[u8]) -> Result<Self> {
        if b.len() < 12 || b.get(..4) != Some(b"RIFF") || b.get(8..12) != Some(b"WAVE") {
            return Err(bad_wav());
        }
        let (mut format, mut channels, mut bits, mut rate) = (0u16, 0usize, 0usize, 0u32);
        let mut data: Option<&[u8]> = None;
        let mut p = 12usize;
        while let (Some(id), Some(size)) = (b.get(p..p + 4), u32_at(b, p + 4)) {
            let size = size as usize;
            let start = p + 8;
            let body = b
                .get(start..start.saturating_add(size).min(b.len()))
                .unwrap_or(&[]);
            match id {
                b"fmt " => {
                    if body.len() < 16 {
                        return Err(bad_wav());
                    }
                    format = u16_at(body, 0).ok_or_else(bad_wav)?;
                    channels = usize::from(u16_at(body, 2).ok_or_else(bad_wav)?);
                    rate = u32_at(body, 4).ok_or_else(bad_wav)?;
                    bits = usize::from(u16_at(body, 14).ok_or_else(bad_wav)?);
                    if format == 0xFFFE {
                        if let Some(f) = u16_at(body, 24) {
                            format = f;
                        }
                    }
                }
                b"data" => data = Some(body),
                _ => {}
            }
            p = match start
                .checked_add(size)
                .and_then(|e| e.checked_add(size % 2))
            {
                Some(e) => e,
                None => break,
            };
        }
        let data = data.ok_or_else(bad_wav)?;
        let width = bits / 8;
        let ok = match format {
            1 => (1..=4).contains(&width),
            3 => width == 4 || width == 8,
            _ => false,
        };
        if channels == 0 || rate == 0 || !ok {
            return Err(bad_wav());
        }
        let frame = width * channels;
        let frames = data.len() / frame;
        let inv = 1.0 / channels as f64;
        let mut samples = Vec::with_capacity(frames);
        for f in data.chunks_exact(frame) {
            let mut sum = 0.0;
            for s in f.chunks_exact(width) {
                sum += match (format, s) {
                    (3, &[a, b, c, d]) => f64::from(f32::from_le_bytes([a, b, c, d])),
                    (3, &[a, b, c, d, e, g, h, i]) => f64::from_le_bytes([a, b, c, d, e, g, h, i]),
                    (_, &[a]) => (f64::from(a) - 128.0) / 128.0,
                    (_, &[a, b]) => f64::from(i16::from_le_bytes([a, b])) / 32768.0,
                    (_, &[a, b, c]) => {
                        f64::from(i32::from_le_bytes([0, a, b, c]) >> 8) / 8_388_608.0
                    }
                    (_, &[a, b, c, d]) => {
                        f64::from(i32::from_le_bytes([a, b, c, d])) / 2_147_483_648.0
                    }
                    _ => 0.0,
                };
            }
            samples.push((sum * inv) as f32);
        }
        Ok(Self { samples, rate })
    }

    /// The clip as a 16-bit mono WAV file.
    pub fn to_wav(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(44 + 2 * self.samples.len());
        self.write_wav(&mut out);
        out
    }

    /// Appends the clip as a 16-bit mono WAV file to `out` (samples
    /// clamped to [−1, 1], NaN written as 0).
    pub fn write_wav(&self, out: &mut Vec<u8>) {
        let n = u32::try_from(self.samples.len().min((u32::MAX as usize - 36) / 2)).unwrap_or(0);
        let rate = self.rate;
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + 2 * n).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&rate.wrapping_mul(2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(2 * n).to_le_bytes());
        out.reserve(2 * n as usize);
        for &s in &self.samples[..n as usize] {
            let v = if s.is_nan() {
                0.0
            } else {
                f64::from(s.clamp(-1.0, 1.0))
            };
            out.extend_from_slice(&((v * 32767.0).round() as i16).to_le_bytes());
        }
    }

    /// The clip at `rate` samples a second by band-limited (Hann-windowed
    /// sinc, 16 taps a side at the cutoff) interpolation, so lowering the
    /// rate does not fold high frequencies into low ones.
    pub fn resample(&self, rate: u32) -> Result<Self> {
        let mut out = Vec::new();
        self.resample_into(rate, &mut out)?;
        Ok(Self { samples: out, rate })
    }

    /// [`resample`](Self::resample) into `out` (replaced), in parallel.
    pub fn resample_into(&self, rate: u32, out: &mut Vec<f32>) -> Result<()> {
        if rate == 0 || self.rate == 0 {
            return Err(StatError::InvalidParameter(
                "the sample rate must be at least 1",
            ));
        }
        out.clear();
        if rate == self.rate || self.samples.is_empty() {
            out.extend_from_slice(&self.samples);
            return Ok(());
        }
        let ratio = f64::from(rate) / f64::from(self.rate);
        let cutoff = ratio.min(1.0);
        const HALF: f64 = 16.0;
        let reach = HALF / cutoff;
        let len = self.samples.len();
        let n = (len as f64 * ratio).floor() as usize;
        out.resize(n, 0.0);
        let x = &self.samples;
        let taps = (2.0 * reach) as usize + 2;
        let pi = std::f64::consts::PI;
        // The sinc's and the window's angles fall by fixed steps from tap
        // to tap: rotate instead of calling sin and cos for each.
        let (s1, c1) = (pi * cutoff).sin_cos();
        let (s2, c2) = (pi / reach).sin_cos();
        par::rows(out, 1, taps, |first, block| {
            for (o, v) in block.iter_mut().enumerate() {
                let t = (first + o) as f64 / ratio;
                let lo = (t - reach).ceil().max(0.0) as usize;
                let hi = ((t + reach).floor() as usize).min(len - 1);
                let d0 = t - lo as f64;
                let (mut sa, mut ca) = (pi * cutoff * d0).sin_cos();
                let (mut sb, mut cb) = (pi * d0 / reach).sin_cos();
                let (mut s, mut wsum) = (0.0, 0.0);
                for (m, &xj) in x[lo..=hi.max(lo)].iter().enumerate() {
                    let x = (d0 - m as f64) * cutoff;
                    let sinc = if x.abs() < 1e-9 { 1.0 } else { sa / (pi * x) };
                    let w = sinc * cutoff * (0.5 + 0.5 * cb);
                    s += w * f64::from(xj);
                    wsum += w;
                    (sa, ca) = (sa * c1 - ca * s1, ca * c1 + sa * s1);
                    (sb, cb) = (sb * c2 - cb * s2, cb * c2 + sb * s2);
                }
                if wsum != 0.0 {
                    s /= wsum;
                }
                *v = s as f32;
            }
        });
        Ok(())
    }

    /// The clip cut or padded with silence to `n` samples, centred, so
    /// clips of different lengths batch together.
    pub fn fit(&self, n: usize) -> Self {
        let mut out = vec![0.0; n];
        self.fit_into(&mut out);
        Self {
            samples: out,
            rate: self.rate,
        }
    }

    /// [`fit`](Self::fit) into `out`, whose length is the target.
    pub fn fit_into(&self, out: &mut [f32]) {
        let (n, len) = (out.len(), self.samples.len());
        out.fill(0.0);
        if len >= n {
            let s = (len - n) / 2;
            out.copy_from_slice(&self.samples[s..s + n]);
        } else {
            let s = (n - len) / 2;
            out[s..s + len].copy_from_slice(&self.samples);
        }
    }
}

/// Spectrogram settings (torchaudio's `n_fft`, `hop_length`, `n_mels`,
/// `f_min`, `f_max`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mel {
    /// Samples a second (16 000).
    pub rate: u32,
    /// Samples in each frame's Fourier transform (400: 25 ms at 16 kHz).
    pub fft: usize,
    /// Samples between frames (`fft / 4`: 10 ms at 16 kHz).
    pub hop: usize,
    /// Mel bands (64).
    pub mels: usize,
    /// The lowest band edge in hertz (0).
    pub fmin: f64,
    /// The highest band edge in hertz (`rate / 2`).
    pub fmax: f64,
}

impl Default for Mel {
    fn default() -> Self {
        Self::new(16_000)
    }
}

impl Mel {
    /// mimir's defaults at `rate` samples a second.
    pub fn new(rate: u32) -> Self {
        Self {
            rate,
            fft: 400,
            hop: 100,
            mels: 64,
            fmin: 0.0,
            fmax: f64::from(rate) / 2.0,
        }
    }

    fn check(&self) -> Result<()> {
        if self.rate == 0 || self.fft == 0 || self.hop == 0 || self.mels == 0 {
            return Err(StatError::InvalidParameter(
                "rate, fft, hop and mels must be at least 1",
            ));
        }
        if !(self.fmin >= 0.0 && self.fmin < self.fmax && self.fmax.is_finite()) {
            return Err(StatError::InvalidParameter("need 0 ≤ fmin < fmax"));
        }
        Ok(())
    }

    /// Frequency bins, `fft / 2 + 1`.
    pub fn bins(&self) -> usize {
        self.fft / 2 + 1
    }

    /// Frames of a clip of `n` samples, padded by `fft / 2` at each end
    /// (torchaudio's `center=True`).
    pub fn frames(&self, n: usize) -> usize {
        let padded = n + 2 * (self.fft / 2);
        match padded.checked_sub(self.fft) {
            Some(d) => 1 + d / self.hop.max(1),
            None => 0,
        }
    }
}

/// Per-thread buffers for frames and their transforms.
#[derive(Default)]
struct Scratch {
    frame: Vec<f64>,
    spectrum: Vec<Complex>,
    fft: Vec<Complex>,
    power: Vec<f64>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Runs `f` with this thread's scratch (a fresh one if it is in use).
fn with_scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    SCRATCH.with(|s| match s.try_borrow_mut() {
        Ok(mut g) => f(&mut g),
        Err(_) => f(&mut Scratch::default()),
    })
}

/// The power spectrogram (torchaudio's `Spectrogram` with power 2, a
/// periodic Hann window, centred frames with reflect padding).
#[derive(Debug, Clone)]
pub struct Spectrogram {
    cfg: Mel,
    fft: RealFft,
    window: Vec<f64>,
}

impl Spectrogram {
    /// The spectrogram of settings `cfg`.
    pub fn new(cfg: Mel) -> Result<Self> {
        cfg.check()?;
        let n = cfg.fft;
        let window = (0..n)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
            .collect();
        Ok(Self {
            cfg,
            fft: RealFft::new(n)?,
            window,
        })
    }

    /// The settings.
    pub fn config(&self) -> Mel {
        self.cfg
    }

    fn check(&self, x: &[f32], batch: usize) -> Result<(usize, usize)> {
        if batch == 0 || x.is_empty() || !x.len().is_multiple_of(batch) {
            return Err(StatError::InvalidParameter(
                "waves must hold batch clips of equal length",
            ));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(StatError::NaNInput);
        }
        let t = x.len() / batch;
        Ok((t, self.cfg.frames(t)))
    }

    /// Frame `f`'s power spectrum of `clip` into `sc.power`.
    fn frame_power(&self, clip: &[f32], f: usize, sc: &mut Scratch) {
        let (n, t) = (self.cfg.fft, clip.len());
        let pad = n / 2;
        let start = f * self.cfg.hop;
        self.make_room(sc);
        if start >= pad && start - pad + n <= t {
            // Inside the clip: no padding to work out.
            let src = &clip[start - pad..start - pad + n];
            if src.iter().all(|&x| x == 0.0) {
                sc.power.fill(0.0);
                return;
            }
            for ((v, &w), &x) in sc.frame.iter_mut().zip(&self.window).zip(src) {
                *v = f64::from(x) * w;
            }
        } else {
            self.fill_padded(clip, start, &mut sc.frame);
        }
        if self
            .fft
            .forward(&sc.frame, &mut sc.spectrum, &mut sc.fft)
            .is_ok()
        {
            for (p, z) in sc.power.iter_mut().zip(&sc.spectrum) {
                *p = z.norm_sqr();
            }
        }
    }

    fn make_room(&self, sc: &mut Scratch) {
        sc.frame.resize(self.cfg.fft, 0.0);
        sc.spectrum.resize(self.fft.bins(), Complex::default());
        sc.fft.resize(self.fft.scratch_len(), Complex::default());
        sc.power.resize(self.fft.bins(), 0.0);
    }

    /// A frame that runs past an end of the clip, padded.
    fn fill_padded(&self, clip: &[f32], start: usize, frame: &mut [f64]) {
        let (n, t) = (self.cfg.fft, clip.len());
        let pad = n / 2;
        for (i, (v, &w)) in frame.iter_mut().zip(&self.window).enumerate() {
            // Reflect padding without repeating the edge; zeros when the
            // clip is no longer than the padding (as mimir).
            let k = start + i; // position in the padded clip
            let src = if t > pad {
                if k < pad {
                    Some(pad - k)
                } else if k - pad < t {
                    Some(k - pad)
                } else {
                    (2 * (t - 1)).checked_sub(k - pad)
                }
            } else {
                k.checked_sub(pad).filter(|&j| j < t)
            };
            *v = src.map_or(0.0, |s| f64::from(clip[s]) * w);
        }
    }

    /// The spectrogram of `batch` clips `x` into `out`, `[batch, bins,
    /// frames]`, clips in parallel.
    pub fn forward_into<T: Float>(&self, x: &[f32], batch: usize, out: &mut [T]) -> Result<()> {
        let (t, frames) = self.check(x, batch)?;
        let bins = self.cfg.bins();
        if out.len() != batch * bins * frames {
            return Err(StatError::DimensionMismatch {
                expected: batch * bins * frames,
                found: out.len(),
            });
        }
        // The other threads may take all the work this time, but not the next.
        with_scratch(|sc| self.make_room(sc));
        par::rows(out, bins * frames, bins * frames * 16, |first, block| {
            with_scratch(|sc| {
                for (c, o) in block.chunks_mut(bins * frames).enumerate() {
                    let clip = &x[(first + c) * t..(first + c + 1) * t];
                    for f in 0..frames {
                        self.frame_power(clip, f, sc);
                        for (b, &p) in sc.power.iter().enumerate() {
                            o[b * frames + f] = T::from_f64(p);
                        }
                    }
                }
            });
        });
        Ok(())
    }
}

/// The HTK mel scale.
fn mel_of(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn hz_of(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

/// Point `i` of `n` evenly spaced from `a` to `b`, computed as
/// `torch.linspace` does (from the nearer end), so filters match
/// torchaudio's to the last bit.
fn linspace(a: f64, b: f64, n: usize, i: usize) -> f64 {
    if n <= 1 {
        return a;
    }
    let step = (b - a) / (n - 1) as f64;
    if i < n / 2 {
        a + step * i as f64
    } else {
        b - step * (n - 1 - i) as f64
    }
}

/// The triangular mel filters, `[bins, mels]` (torchaudio's
/// `melscale_fbanks` with the HTK scale and no normalization).
pub fn filterbank(cfg: Mel) -> Result<Vec<f64>> {
    cfg.check()?;
    let (bins, mels) = (cfg.bins(), cfg.mels);
    let (lo, hi) = (mel_of(cfg.fmin), mel_of(cfg.fmax));
    let pts: Vec<f64> = (0..mels + 2)
        .map(|i| hz_of(linspace(lo, hi, mels + 2, i)))
        .collect();
    let mut out = vec![0.0; bins * mels];
    let top = f64::from(cfg.rate / 2);
    for b in 0..bins {
        let f = linspace(0.0, top, bins, b);
        for k in 0..mels {
            let down = (f - pts[k]) / (pts[k + 1] - pts[k]);
            let up = (pts[k + 2] - f) / (pts[k + 2] - pts[k + 1]);
            out[b * mels + k] = down.min(up).max(0.0);
        }
    }
    Ok(out)
}

/// The log mel spectrogram: `ln(mel power + 1e-6)` (torchaudio's
/// `MelSpectrogram` then a log), `[batch, mels, frames]`.
#[derive(Debug, Clone)]
pub struct MelSpectrogram {
    spec: Spectrogram,
    /// Each band's first bin, then its weights, packed.
    first: Vec<usize>,
    at: Vec<usize>,
    weights: Vec<f64>,
    log: fn(f64) -> f64,
    /// Frame-major log mel rows of the last batch.
    rows: Vec<f64>,
}

impl MelSpectrogram {
    /// The log mel spectrogram of settings `cfg`.
    pub fn new(cfg: Mel) -> Result<Self> {
        Self::with(cfg, &filterbank(cfg)?, |p| (p + 1e-6).ln())
    }

    /// One of other filters, `[bins, mels]`, and another logarithm.
    pub(crate) fn with(cfg: Mel, fb: &[f64], log: fn(f64) -> f64) -> Result<Self> {
        let spec = Spectrogram::new(cfg)?;
        let (bins, mels) = (cfg.bins(), cfg.mels);
        let (mut first, mut at, mut weights) = (
            Vec::with_capacity(mels),
            Vec::with_capacity(mels + 1),
            Vec::new(),
        );
        for k in 0..mels {
            let nz: Vec<usize> = (0..bins).filter(|&b| fb[b * mels + k] != 0.0).collect();
            let (a, z) = (
                nz.first().copied().unwrap_or(0),
                nz.last().map_or(0, |&l| l + 1),
            );
            first.push(a);
            at.push(weights.len());
            weights.extend((a..z.max(a)).map(|b| fb[b * mels + k]));
        }
        at.push(weights.len());
        Ok(Self {
            spec,
            first,
            at,
            weights,
            log,
            rows: Vec::new(),
        })
    }

    /// The settings.
    pub fn config(&self) -> Mel {
        self.spec.cfg
    }

    /// Fills `self.rows` with frame-major log mel rows, `[batch · frames,
    /// mels]`, all frames in parallel; returns the frame count.
    fn compute(&mut self, x: &[f32], batch: usize) -> Result<usize> {
        let (t, frames) = self.spec.check(x, batch)?;
        let mels = self.spec.cfg.mels;
        self.rows.resize(batch * frames * mels, 0.0);
        let (spec, first, at, weights) = (&self.spec, &self.first, &self.at, &self.weights);
        let log = self.log;
        let work = spec.cfg.fft * 8;
        // The other threads may take all the work this time, but not the next.
        with_scratch(|sc| spec.make_room(sc));
        par::rows(&mut self.rows, mels, work, |row0, block| {
            with_scratch(|sc| {
                for (r, o) in block.chunks_mut(mels).enumerate() {
                    let (c, f) = ((row0 + r) / frames, (row0 + r) % frames);
                    spec.frame_power(&x[c * t..(c + 1) * t], f, sc);
                    for (k, v) in o.iter_mut().enumerate() {
                        let a = first[k];
                        let w = &weights[at[k]..at[k + 1]];
                        let s: f64 = w
                            .iter()
                            .zip(&sc.power[a..a + w.len()])
                            .map(|(w, p)| w * p)
                            .sum();
                        *v = log(s);
                    }
                }
            });
        });
        Ok(frames)
    }

    /// The log mel spectrogram of one clip, `[frames, mels]`.
    pub(crate) fn by_frame(&mut self, x: &[f32]) -> Result<&[f64]> {
        self.compute(x, 1)?;
        Ok(&self.rows)
    }

    /// The log mel spectrogram of `batch` clips `x` into `out`, `[batch,
    /// mels, frames]`; allocates nothing once warm.
    pub fn forward_into<T: Float>(&mut self, x: &[f32], batch: usize, out: &mut [T]) -> Result<()> {
        let (_, frames) = self.spec.check(x, batch)?;
        let mels = self.spec.cfg.mels;
        if out.len() != batch * mels * frames {
            return Err(StatError::DimensionMismatch {
                expected: batch * mels * frames,
                found: out.len(),
            });
        }
        self.compute(x, batch)?;
        let rows = &self.rows;
        par::rows(out, mels * frames, mels * frames, |first, block| {
            for (c, o) in block.chunks_mut(mels * frames).enumerate() {
                let src = &rows[(first + c) * frames * mels..(first + c + 1) * frames * mels];
                for (f, r) in src.chunks_exact(mels).enumerate() {
                    for (k, &v) in r.iter().enumerate() {
                        o[k * frames + f] = T::from_f64(v);
                    }
                }
            }
        });
        Ok(())
    }
}

/// Mel-frequency cepstral coefficients: the orthonormal DCT-II along the
/// bands of a log mel spectrogram (as torchaudio's `MFCC`, which takes it
/// of decibels; mimir takes it of the natural log, as here).
#[derive(Debug, Clone)]
pub struct Mfcc {
    mels: usize,
    n: usize,
    dct: Vec<f64>,
}

impl Mfcc {
    /// The first `n` coefficients of `mels` bands (`1 ≤ n ≤ mels`).
    pub fn new(mels: usize, n: usize) -> Result<Self> {
        if n == 0 || n > mels {
            return Err(StatError::InvalidParameter("need 1 ≤ coefficients ≤ mels"));
        }
        let mut dct = vec![0.0; n * mels];
        for k in 0..n {
            let scale = if k == 0 {
                (1.0 / mels as f64).sqrt()
            } else {
                (2.0 / mels as f64).sqrt()
            };
            for j in 0..mels {
                dct[k * mels + j] = scale
                    * (std::f64::consts::PI / mels as f64 * (j as f64 + 0.5) * k as f64).cos();
            }
        }
        Ok(Self { mels, n, dct })
    }

    /// The coefficients of `log_mel` (`[batch, mels, frames]`) into
    /// `out` (`[batch, n, frames]`), clips in parallel.
    pub fn forward_into<T: Float>(&self, log_mel: &[T], batch: usize, out: &mut [T]) -> Result<()> {
        if batch == 0 || !log_mel.len().is_multiple_of(batch * self.mels) || log_mel.is_empty() {
            return Err(StatError::InvalidParameter(
                "log_mel must be [batch, mels, frames]",
            ));
        }
        let frames = log_mel.len() / (batch * self.mels);
        if out.len() != batch * self.n * frames {
            return Err(StatError::DimensionMismatch {
                expected: batch * self.n * frames,
                found: out.len(),
            });
        }
        let (mels, n) = (self.mels, self.n);
        par::rows(out, frames, mels * 2, |first, block| {
            for (r, o) in block.chunks_mut(frames).enumerate() {
                let (c, k) = ((first + r) / n, (first + r) % n);
                let src = &log_mel[c * mels * frames..(c + 1) * mels * frames];
                o.fill(T::ZERO);
                for (j, row) in src.chunks_exact(frames).enumerate() {
                    let w = T::from_f64(self.dct[k * mels + j]);
                    for (v, &x) in o.iter_mut().zip(row) {
                        *v += w * x;
                    }
                }
            }
        });
        Ok(())
    }
}

/// A sound classifier on log mel spectrograms (PANNs and keyword-spotting
/// CNNs): each clip's spectrogram normalized to mean 0 and spread 1, four
/// blocks of two 3×3 convolutions with batch norm and ReLU, each block
/// halving both axes by average pooling while they allow, a global
/// average, dropout 0.2 and a linear head. 64, 128, 256 and 512 channels
/// at width 1 (4.7 million parameters).
#[derive(Debug, Clone)]
pub struct AudioClassifier {
    mel: MelSpectrogram,
    blocks: Vec<(ConvBn, ConvBn)>,
    head: Head,
    width: usize,
}

impl AudioClassifier {
    /// A classifier of `classes` sounds over spectrogram `mel`, its
    /// channels scaled by `width` (0.25 learns from a few hundred clips).
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        classes: usize,
        mel: Mel,
        width: f64,
        rng: &mut Rng,
    ) -> Result<Self> {
        if classes == 0 || !(width > 0.0 && width.is_finite()) {
            return Err(StatError::InvalidParameter(
                "need classes ≥ 1 and width > 0",
            ));
        }
        let mel = MelSpectrogram::new(mel)?;
        let mut blocks = Vec::with_capacity(4);
        let mut inp = 1;
        for i in 0..4 {
            let out = (((64usize << i) as f64 * width) as usize).max(4);
            blocks.push((
                ConvBn::new(tape, inp, out, 3, 1, 1, Some(Activation::Relu), rng)?,
                ConvBn::new(tape, out, out, 3, 1, 1, Some(Activation::Relu), rng)?,
            ));
            inp = out;
        }
        Ok(Self {
            mel,
            blocks,
            head: Head::new(tape, inp, classes, 0.2, rng)?,
            width: inp,
        })
    }

    /// The feature width.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The spectrogram settings.
    pub fn mel(&self) -> Mel {
        self.mel.config()
    }

    /// Each clip's normalized log mel spectrogram, `[batch, 1, mels,
    /// frames]`, as a tape input.
    pub fn spectrogram<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        waves: &[f32],
        batch: usize,
    ) -> Result<Var> {
        let frames = self.mel.compute(waves, batch)?;
        let mels = self.mel.config().mels;
        let per = mels * frames;
        let rows = &mut self.mel.rows;
        // Per-clip mean 0 and spread 1, so loudness and microphone matter
        // less.
        par::rows(rows, per, per * 2, |_, block| {
            for clip in block.chunks_mut(per) {
                let mean = clip.iter().sum::<f64>() / per as f64;
                let var = clip.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / per as f64;
                let inv = 1.0 / (var + 1e-5).sqrt();
                clip.iter_mut().for_each(|v| *v = (*v - mean) * inv);
            }
        });
        let rows = &self.mel.rows;
        tape.input_fn(&[batch, 1, mels, frames], |i| {
            let (c, rest) = (i / per, i % per);
            let (k, f) = (rest / frames, rest % frames);
            T::from_f64(rows[(c * frames + f) * mels + k])
        })
    }

    /// Feature vectors, `[batch, width]`, of `batch` clips `waves` of equal
    /// length.
    pub fn features<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        waves: &[f32],
        batch: usize,
    ) -> Result<Var> {
        let mut z = self.spectrogram(tape, waves, batch)?;
        for (a, b) in &mut self.blocks {
            z = a.forward(tape, z)?;
            z = b.forward(tape, z)?;
            let d = tape.value(z)?.dims();
            if d.len() == 4 && d[2] >= 2 && d[3] >= 2 {
                z = tape.avg_pool2d(z, Pool2d::new(2))?;
            }
        }
        let m = tape.mean(z, 3, false)?;
        tape.mean(m, 2, false)
    }

    /// Class logits, `[batch, classes]`.
    pub fn forward<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        waves: &[f32],
        batch: usize,
    ) -> Result<Var> {
        let f = self.features(tape, waves, batch)?;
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
        let old = self.head.params::<T>();
        self.head = Head::new(tape, self.width, classes, 0.2, rng)?;
        for p in old {
            tape.set_trainable(p, false)?;
        }
        Ok(())
    }

    /// The head's parameters.
    pub fn head_params<T: Float>(&self) -> Vec<Var> {
        self.head.params::<T>()
    }

    /// Batch norm and dropout in training (true) or evaluation mode.
    pub fn set_training<T: Float>(&mut self, on: bool) {
        for (a, b) in &mut self.blocks {
            <ConvBn as Module<T>>::set_training(a, on);
            <ConvBn as Module<T>>::set_training(b, on);
        }
        self.head.set_training::<T>(on);
    }
}

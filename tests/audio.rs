//! Audio: the FFT against a direct DFT, WAV files against scipy's,
//! spectrograms, mel filters, log mels and MFCCs against numpy
//! re-implementations of torchaudio, resampling against mimir's formula,
//! malformed files, and a classifier that learns to tell sounds apart.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::approx_constant,
    clippy::excessive_precision
)]

use ferrostat::audio::{
    filterbank, AudioClassifier, Clip, Complex, Fft, Mel, MelSpectrogram, Mfcc, RealFft,
    Spectrogram,
};
use ferrostat::nn::optim::Optimizer;
use ferrostat::random::Rng;
use ferrostat::tensor::Tape;

include!("reference/audio.rs");
include!("reference/wav.rs");

fn dft(x: &[Complex]) -> Vec<Complex> {
    let n = x.len();
    (0..n)
        .map(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (j, z) in x.iter().enumerate() {
                // (j·k) mod n keeps the angle exact.
                let a = -2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
                let (s, c) = a.sin_cos();
                re += z.re * c - z.im * s;
                im += z.re * s + z.im * c;
            }
            Complex::new(re, im)
        })
        .collect()
}

#[test]
fn fft_matches_the_direct_transform() {
    let mut rng = Rng::seed_from_u64(1);
    let sizes: Vec<usize> = (1..=64)
        .chain([96, 100, 127, 128, 210, 243, 400, 625, 1009, 1024, 2310])
        .collect();
    for n in sizes {
        let x: Vec<Complex> = (0..n)
            .map(|_| Complex::new(rng.standard_normal(), rng.standard_normal()))
            .collect();
        let want = dft(&x);
        let f = Fft::new(n).unwrap();
        let mut s = vec![Complex::default(); f.scratch_len()];
        let mut y = x.clone();
        f.forward(&mut y, &mut s).unwrap();
        let scale = (n as f64).sqrt() * 1e-13 * (n as f64).log2().max(1.0);
        for (k, (a, b)) in y.iter().zip(&want).enumerate() {
            assert!(
                (a.re - b.re).abs() < scale && (a.im - b.im).abs() < scale,
                "n {n} k {k}: {a:?} vs {b:?}"
            );
        }
        f.inverse(&mut y, &mut s).unwrap();
        for (a, b) in y.iter().zip(&x) {
            assert!(
                (a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12,
                "inverse n {n}"
            );
        }
        // The real transform agrees with the complex one.
        let r: Vec<f64> = x.iter().map(|z| z.re).collect();
        let want = dft(&r.iter().map(|&v| Complex::new(v, 0.0)).collect::<Vec<_>>());
        let rf = RealFft::new(n).unwrap();
        let mut out = vec![Complex::default(); rf.bins()];
        let mut s = vec![Complex::default(); rf.scratch_len()];
        rf.forward(&r, &mut out, &mut s).unwrap();
        for (k, (a, b)) in out.iter().zip(&want).enumerate() {
            assert!(
                (a.re - b.re).abs() < scale && (a.im - b.im).abs() < scale,
                "real n {n} k {k}"
            );
        }
    }
    assert!(Fft::new(0).is_err());
    assert!(RealFft::new(0).is_err());
    let f = Fft::new(8).unwrap();
    let mut s = vec![Complex::default(); 8];
    assert!(f.forward(&mut [Complex::default(); 7], &mut s).is_err());
    assert!(f
        .forward(&mut [Complex::default(); 8], &mut s[..4])
        .is_err());
    let rf = RealFft::new(8).unwrap();
    let mut s = vec![Complex::default(); rf.scratch_len()];
    assert!(rf
        .forward(&[0.0; 8], &mut [Complex::default(); 4], &mut s)
        .is_err());
    assert!(rf
        .forward(&[0.0; 7], &mut [Complex::default(); 5], &mut s)
        .is_err());
}

#[test]
fn wav_files_match_scipy() {
    let c = Clip::read_wav(INT16_MONO).unwrap();
    assert_eq!(c.rate, 16000);
    let want =
        [0.0, 16384.0, -16384.0, 32767.0, -32767.0, 8192.0].map(|v: f64| (v / 32768.0) as f32);
    assert_eq!(c.samples, want);
    // Our writer gives scipy's bytes for the same 16-bit samples.
    let src = Clip::new(vec![0.0, 0.5, -0.5, 1.0, -1.0, 0.25], 16000).unwrap();
    assert_eq!(src.to_wav(), INT16_MONO);
    let c = Clip::read_wav(INT16_STEREO).unwrap();
    assert_eq!(
        (c.rate, c.samples.clone()),
        (22050, vec![0.25, 0.5, -0.25, -1.0 / 65536.0])
    );
    let c = Clip::read_wav(UINT8_MONO).unwrap();
    assert_eq!(c.samples, [0.0, 0.5, -0.5, 127.0 / 128.0, -1.0]);
    let c = Clip::read_wav(INT32_MONO).unwrap();
    assert_eq!(
        (c.rate, c.samples.clone()),
        (48000, vec![0.0, 0.5, -0.5, -1.0])
    );
    let c = Clip::read_wav(FLOAT32_MONO).unwrap();
    assert_eq!(c.samples, [0.1, -0.75, 0.5]);
    let c = Clip::read_wav(FLOAT64_STEREO).unwrap();
    assert_eq!(c.samples, [0.2, -0.25]);
    assert!((c.seconds() - 2.0 / 44100.0).abs() < 1e-15);
    // 24-bit, WAVE_FORMAT_EXTENSIBLE, with an odd-sized chunk first.
    let mut b = b"RIFF\0\0\0\0WAVE".to_vec();
    b.extend_from_slice(b"junk\x03\0\0\0abc\0");
    b.extend_from_slice(b"fmt \x28\0\0\0");
    b.extend_from_slice(&0xFFFEu16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&8000u32.to_le_bytes());
    b.extend_from_slice(&24000u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.extend_from_slice(&[22, 0, 24, 0, 0, 0, 0, 0, 1, 0]);
    b.extend_from_slice(&[0; 14]);
    b.extend_from_slice(b"data\x09\0\0\0");
    b.extend_from_slice(&[0, 0, 0x40, 0, 0, 0xC0, 0xFF, 0xFF, 0xFF]);
    let c = Clip::read_wav(&b).unwrap();
    assert_eq!(c.samples, [0.5, -0.5, -1.0 / 8_388_608.0]);
    // Round trip within 16-bit precision, out-of-range clamped, NaN to 0.
    let mut rng = Rng::seed_from_u64(2);
    let s: Vec<f32> = (0..1000)
        .map(|_| (rng.next_f64() * 2.4 - 1.2) as f32)
        .chain([f32::NAN])
        .collect();
    let back = Clip::read_wav(&Clip::new(s.clone(), 11025).unwrap().to_wav()).unwrap();
    assert_eq!(back.rate, 11025);
    for (a, b) in s.iter().zip(&back.samples) {
        let want = if a.is_nan() { 0.0 } else { a.clamp(-1.0, 1.0) };
        // Written as round(v·32767), read as n/32768.
        assert!((want - b).abs() <= 1.5 / 32767.0, "{a} {b}");
    }
}

#[test]
fn malformed_wav_files_give_errors_not_panics() {
    assert!(Clip::read_wav(b"").is_err());
    assert!(Clip::read_wav(b"RIFF\0\0\0\0WAVX").is_err());
    assert!(Clip::read_wav(b"RIFF\0\0\0\0WAVE").is_err());
    assert!(Clip::new(vec![], 0).is_err());
    // A chunk claiming 4 GB, a fmt chunk too short, unsupported formats.
    let mut b = b"RIFF\0\0\0\0WAVEfmt \xff\xff\xff\xff".to_vec();
    b.extend_from_slice(&[1, 0, 1, 0]);
    assert!(Clip::read_wav(&b).is_err());
    let mut alaw = INT16_MONO.to_vec();
    alaw[20] = 6;
    assert!(Clip::read_wav(&alaw).is_err());
    let mut odd = FLOAT32_MONO.to_vec();
    odd[34] = 16; // 16-bit float
    assert!(Clip::read_wav(&odd).is_err());
    // Every truncation and many random corruptions of valid files.
    let mut rng = Rng::seed_from_u64(3);
    for file in [
        INT16_MONO,
        INT16_STEREO,
        UINT8_MONO,
        INT32_MONO,
        FLOAT32_MONO,
        FLOAT64_STEREO,
    ] {
        for n in 0..file.len() {
            let _ = Clip::read_wav(&file[..n]);
        }
        for _ in 0..2000 {
            let mut f = file.to_vec();
            for _ in 0..1 + rng.next_u64() % 4 {
                let i = (rng.next_u64() % f.len() as u64) as usize;
                f[i] = rng.next_u64() as u8;
            }
            if let Ok(c) = Clip::read_wav(&f) {
                assert!(c.rate > 0);
            }
        }
    }
}

fn signal(n: usize, rate: f64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let i = i as f64;
            let v = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * i / rate).sin()
                + 0.25 * (2.0 * std::f64::consts::PI * 3000.0 * i / rate + 1.0).sin()
                + 0.1 * (((i * 7919.0) % 1000.0) / 500.0 - 1.0);
            v as f32
        })
        .collect()
}

fn close(got: &[f64], want: &[f64], rel: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what} length");
    let peak = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= rel * b.abs().max(peak * 1e-6),
            "{what}[{i}]: {a} vs {b}"
        );
    }
}

#[test]
fn features_match_torchaudio() {
    let x = signal(1600, 16000.0);
    let cfg = Mel::new(16000);
    assert_eq!(cfg.frames(1600), SPEC_FRAMES);
    let spec = Spectrogram::new(cfg).unwrap();
    let mut s = vec![0.0f64; 201 * SPEC_FRAMES];
    spec.forward_into(&x, 1, &mut s).unwrap();
    let got: Vec<f64> = s.iter().step_by(7).copied().collect();
    close(&got, &SPEC_EVERY_7, 1e-9, "spectrogram");
    // An odd FFT over an odd length, two clips at once.
    let cfg2 = Mel {
        rate: 22050,
        fft: 255,
        hop: 64,
        mels: 20,
        fmin: 80.0,
        fmax: 7000.0,
    };
    assert_eq!(cfg2.frames(999), SPEC2_FRAMES);
    let two: Vec<f32> = x[..999].iter().chain(&x[..999]).copied().collect();
    let mut s2 = vec![0.0f64; 2 * 128 * SPEC2_FRAMES];
    Spectrogram::new(cfg2)
        .unwrap()
        .forward_into(&two, 2, &mut s2)
        .unwrap();
    let half = 128 * SPEC2_FRAMES;
    assert_eq!(s2[..half], s2[half..]);
    let got: Vec<f64> = s2[..half].iter().step_by(5).copied().collect();
    close(&got, &SPEC2_EVERY_5, 1e-9, "odd spectrogram");
    let fb = filterbank(cfg).unwrap();
    let got: Vec<f64> = fb.iter().step_by(3).copied().collect();
    // Filters are at most 1; near a triangle's edge a one-ulp difference
    // in a band edge (powf against numpy's power) shows, so compare
    // absolutely.
    for (got, want) in [
        (got, FBANK_EVERY_3.to_vec()),
        (filterbank(cfg2).unwrap(), FBANK2.to_vec()),
    ] {
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-13, "filterbank {a} vs {b}");
        }
    }
    let mut mel = MelSpectrogram::new(cfg).unwrap();
    let mut m = vec![0.0f64; 64 * SPEC_FRAMES];
    mel.forward_into(&x, 1, &mut m).unwrap();
    close(&m, &LOG_MEL, 1e-9, "log mel");
    let mut c = vec![0.0f64; 13 * SPEC_FRAMES];
    Mfcc::new(64, 13)
        .unwrap()
        .forward_into(&m, 1, &mut c)
        .unwrap();
    close(&c, &MFCC13, 1e-9, "mfcc");
    // f32 output agrees too.
    let mut m32 = vec![0.0f32; 64 * SPEC_FRAMES];
    mel.forward_into(&x, 1, &mut m32).unwrap();
    for (a, b) in m32.iter().zip(&LOG_MEL) {
        assert!((f64::from(*a) - b).abs() < 1e-5 * b.abs().max(1.0));
    }
    // Errors.
    assert!(spec.forward_into(&x, 1, &mut s[1..]).is_err());
    assert!(spec.forward_into::<f64>(&x[..1599], 2, &mut []).is_err());
    assert!(spec.forward_into::<f64>(&[], 1, &mut []).is_err());
    let mut nan = x.clone();
    nan[5] = f32::NAN;
    assert!(matches!(
        mel.forward_into(&nan, 1, &mut m),
        Err(ferrostat::StatError::NaNInput)
    ));
    assert!(Mfcc::new(64, 65).is_err() && Mfcc::new(64, 0).is_err());
    assert!(Spectrogram::new(Mel { fft: 0, ..cfg }).is_err());
    assert!(Spectrogram::new(Mel {
        fmin: 9000.0,
        ..cfg
    })
    .is_err());
    assert!(Spectrogram::new(Mel {
        fmax: f64::NAN,
        ..cfg
    })
    .is_err());
    // A clip shorter than the padding is zero-padded (as mimir).
    let mut tiny = vec![0.0f64; 201 * cfg.frames(50)];
    spec.forward_into(&x[..50], 1, &mut tiny).unwrap();
    assert!(tiny.iter().all(|v| v.is_finite()));
}

#[test]
fn resampling_matches_mimir() {
    let x = Clip::new(signal(1600, 16000.0), 16000).unwrap();
    let d = x.resample(8000).unwrap();
    assert_eq!(d.rate, 8000);
    for (i, (a, b)) in d.samples.iter().zip(&RESAMPLE_8K).enumerate() {
        assert!((a - b).abs() < 2e-7, "8k[{i}] {a} {b}");
    }
    assert_eq!(d.samples.len(), RESAMPLE_8K.len());
    let short = Clip::new(x.samples[..500].to_vec(), 16000).unwrap();
    let u = short.resample(44100).unwrap();
    assert_eq!(u.samples.len(), RESAMPLE_44K.len());
    for (i, (a, b)) in u.samples.iter().zip(&RESAMPLE_44K).enumerate() {
        assert!((a - b).abs() < 2e-7, "44k[{i}] {a} {b}");
    }
    // Same rate copies; empty stays empty; rate 0 is an error.
    assert_eq!(x.resample(16000).unwrap(), x);
    assert!(Clip::new(vec![], 8000)
        .unwrap()
        .resample(16000)
        .unwrap()
        .samples
        .is_empty());
    assert!(x.resample(0).is_err());
    // Lowering the rate removes what can no longer be represented: a 6 kHz
    // tone at 16 kHz is all but gone at 8 kHz; a 1 kHz tone survives.
    let tone = |f: f64| {
        Clip::new(
            (0..16000)
                .map(|i| (2.0 * std::f64::consts::PI * f * f64::from(i) / 16000.0).sin() as f32)
                .collect(),
            16000,
        )
        .unwrap()
    };
    let rms = |c: &Clip| {
        (c.samples[400..c.samples.len() - 400]
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            / (c.samples.len() - 800) as f64)
            .sqrt()
    };
    let hi = tone(6000.0).resample(8000).unwrap();
    let lo = tone(1000.0).resample(8000).unwrap();
    assert!(rms(&hi) < 0.01, "6 kHz leaked: {}", rms(&hi));
    assert!((rms(&lo) - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01);
    // Fit centres and pads.
    let c = Clip::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], 10).unwrap();
    assert_eq!(c.fit(3).samples, [2.0, 3.0, 4.0]);
    assert_eq!(c.fit(8).samples, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0]);
    assert!(c.fit(0).samples.is_empty());
}

/// Half-second sounds of three kinds, each with a random pitch, loudness,
/// phase and noise: a rising chirp, a falling chirp and a pulsed tone.
fn sounds(n: usize, rng: &mut Rng) -> (Vec<f32>, Vec<usize>) {
    let len = 4000;
    let mut x = Vec::with_capacity(n * len);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let class = (rng.next_u64() % 3) as usize;
        let f0 = 300.0 + 1500.0 * rng.next_f64();
        let amp = 0.1 + 0.8 * rng.next_f64();
        let phase = rng.next_f64() * 6.28;
        let mut ph = phase;
        for i in 0..len {
            let t = i as f64 / len as f64;
            let f = match class {
                0 => f0 * (1.0 + 1.5 * t),
                1 => f0 * (2.5 - 1.5 * t),
                _ => f0,
            };
            ph += 2.0 * std::f64::consts::PI * f / 8000.0;
            let gate = if class == 2 && (i / 400) % 2 == 1 {
                0.0
            } else {
                1.0
            };
            x.push((amp * gate * ph.sin() + 0.05 * rng.standard_normal()) as f32);
        }
        y.push(class);
    }
    (x, y)
}

#[test]
fn a_classifier_tells_sounds_apart() {
    // Parameter count at full width: convolutions without bias, two batch
    // norms a block, then the head (mimir: 4.7 million).
    let mut t = Tape::<f32>::new();
    AudioClassifier::new(&mut t, 10, Mel::new(16000), 1.0, &mut Rng::seed_from_u64(1)).unwrap();
    let mut want = 0;
    let mut inp = 1;
    for c in [64, 128, 256, 512] {
        want += inp * c * 9 + c * c * 9 + 4 * c;
        inp = c;
    }
    want += 512 * 10 + 10;
    let got: usize = t.params().map(|p| t.value(p).unwrap().numel()).sum();
    assert_eq!(got, want);
    assert_eq!(want, 4_691_274);

    let mut rng = Rng::seed_from_u64(5);
    let (x, y) = sounds(600, &mut rng);
    let len = 4000;
    let mut t = Tape::<f32>::new();
    let mel = Mel {
        mels: 32,
        fft: 256,
        hop: 128,
        ..Mel::new(8000)
    };
    let mut net = AudioClassifier::new(&mut t, 3, mel, 0.125, &mut rng).unwrap();
    assert_eq!(net.width(), 64);
    let mut opt = Optimizer::adam(3e-3);
    let (mut xb, mut yb) = (Vec::new(), Vec::new());
    for _ in 0..4 {
        let order = ferrostat::nn::shuffled(600, &mut rng);
        for batch in order.chunks(32) {
            xb.clear();
            yb.clear();
            for &i in batch {
                xb.extend_from_slice(&x[i * len..(i + 1) * len]);
                yb.push(y[i]);
            }
            t.reset();
            let z = net.forward(&mut t, &xb, batch.len()).unwrap();
            let l = t.cross_entropy(z, &yb).unwrap();
            t.zero_grad();
            t.backward(l).unwrap();
            opt.step(&mut t).unwrap();
        }
    }
    net.set_training::<f32>(false);
    let (xt, yt) = sounds(200, &mut rng);
    t.reset();
    let z = net.forward(&mut t, &xt, 200).unwrap();
    let p = t.value(z).unwrap().data();
    let acc = p
        .chunks(3)
        .zip(&yt)
        .filter(|(r, &c)| {
            let best = (0..3).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
            best == c
        })
        .count() as f64
        / 200.0;
    assert!(acc > 0.95, "accuracy {acc}");
    // Head replacement for transfer learning.
    t.reset();
    net.set_head(&mut t, 5, &mut rng).unwrap();
    assert_eq!(net.head_params::<f32>().len(), 2);
    let z = net.forward(&mut t, &xt[..2 * len], 2).unwrap();
    assert_eq!(t.value(z).unwrap().dims(), &[2, 5]);
    assert!(net.forward(&mut t, &xt[..len + 1], 2).is_err());
    assert!(AudioClassifier::new(&mut t, 0, mel, 1.0, &mut rng).is_err());
}

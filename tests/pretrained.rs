//! Language models of files: the logits of six families against float64
//! references checked against llama.cpp, decoding against whole passes,
//! LoRA against finite differences, and files that were changed.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::llm::{LoraConfig, Pretrained, Sampler};
use ferrostat::nn::optim::Optimizer;
use ferrostat::tensor::QType;
use std::path::PathBuf;

const FAMILIES: [&str; 6] = ["llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3"];

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/llm")
        .join(name)
}

fn open(family: &str) -> Pretrained {
    Pretrained::open(path(&format!("{family}-exact.mim"))).unwrap()
}

struct Oracle {
    prompt: Vec<u32>,
    greedy: Vec<u32>,
    prompt_logits: Vec<f32>,
    greedy_logits: Vec<f32>,
    /// How far llama.cpp's logits are from these.
    slack: f32,
}

fn oracle(family: &str) -> Oracle {
    let b = std::fs::read(path("oracle.mim")).unwrap();
    let f = mim::File::parse(&b).unwrap();
    let words = |k: &str| -> Vec<u32> {
        let t = f.tensor(&format!("{family}|{k}")).unwrap();
        let (w, _) = f.tensor_data(&t).as_chunks::<4>();
        w.iter().map(|&w| u32::from_le_bytes(w)).collect()
    };
    let floats = |k: &str| words(k).into_iter().map(f32::from_bits).collect();
    Oracle {
        prompt: words("prompt"),
        greedy: words("greedy"),
        prompt_logits: floats("prompt_logits"),
        greedy_logits: floats("greedy_logits"),
        slack: words("slack").into_iter().map(f32::from_bits).sum(),
    }
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, |m, d| if d > m || d.is_nan() { d } else { m })
}

fn argmax(v: &[f32]) -> u32 {
    let best = v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.unwrap().0 as u32
}

/// The logits after the prompt, fed in the parts given, and after each
/// token of the continuation.
fn decode(m: &mut Pretrained, o: &Oracle, parts: &[usize]) -> Vec<f32> {
    m.start(o.prompt.len() + o.greedy.len()).unwrap();
    let (mut rest, mut out) = (&o.prompt[..], Vec::new());
    for &n in parts {
        m.feed(&rest[..n]).unwrap();
        rest = &rest[n..];
    }
    out.extend_from_slice(m.feed(rest).unwrap());
    for &t in &o.greedy[..o.greedy.len() - 1] {
        out.extend_from_slice(m.feed(&[t]).unwrap());
    }
    out
}

#[test]
fn logits_are_the_references() {
    for family in FAMILIES {
        let o = oracle(family);
        let mut m = open(family);
        let v = m.config().vocab;
        m.dequantize().unwrap();
        let h = m.hidden(&o.prompt, 1).unwrap();
        let y = m.head(&h).unwrap();
        let d = worst(&y, &o.prompt_logits);
        assert!(d < 4e-5, "{family}: a whole pass is off by {d}");
        let ones = vec![1; o.prompt.len() - 1];
        for parts in [&[][..], &ones, &[2, 3]] {
            let y = decode(&mut m, &o, parts);
            let d = worst(&y, &o.greedy_logits);
            assert!(d < 4e-5, "{family}: decoding is off by {d}");
            for (y, &t) in y.chunks_exact(v).zip(&o.greedy) {
                assert_eq!(argmax(y), t, "{family}");
            }
        }
        let mut all = Vec::new();
        m.start(o.prompt.len()).unwrap();
        m.feed_all(&o.prompt, &mut all).unwrap();
        assert!(worst(&all, &o.prompt_logits) < 4e-5, "{family}");
        // Generation picks the reference's tokens.
        m.start(o.prompt.len() + o.greedy.len()).unwrap();
        let mut out = Vec::new();
        m.generate(
            &o.prompt,
            o.greedy.len(),
            &mut Sampler::greedy(),
            None,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, o.greedy, "{family}");
    }
}

#[test]
fn quantized_logits_are_as_near_as_llama_cpps() {
    for family in FAMILIES {
        let o = oracle(family);
        let mut m = open(family);
        let h = m.hidden(&o.prompt, 1).unwrap();
        let y = m.head(&h).unwrap();
        let steps = decode(&mut m, &o, &[]);
        let d = worst(&y, &o.prompt_logits).max(worst(&steps, &o.greedy_logits));
        assert!(d <= 1.5 * o.slack, "{family}: off by {d}, {}", o.slack);
        // The same to the bit again, from a rewound cache, and on a fork.
        m.rewind(3).unwrap();
        let again = m.feed(&o.prompt[3..]).unwrap().to_vec();
        assert_eq!(again.len(), m.config().vocab);
        let mut twin = m.fork().unwrap();
        let other = std::thread::scope(|s| {
            let t = s.spawn(|| decode(&mut twin, &o, &[]));
            let mine = decode(&mut m, &o, &[]);
            assert_eq!(mine, steps, "{family}");
            t.join().unwrap()
        });
        assert_eq!(other, steps, "{family}");
    }
}

fn texts() -> ([Vec<u32>; 3], [Vec<bool>; 3]) {
    let t = [
        (1..20).map(|i| i * 7 % 90 + 3).collect::<Vec<u32>>(),
        vec![5, 9, 11, 40, 2],
        (1..12).map(|i| i * 13 % 90 + 3).collect(),
    ];
    let l = [
        (0..19).map(|i| i % 3 != 1).collect::<Vec<bool>>(),
        vec![true; 5],
        (0..11).map(|i| i > 5).collect(),
    ];
    (t, l)
}

#[test]
fn padding_changes_nothing_and_scores_are_the_logits() {
    for family in FAMILIES {
        let mut m = open(family);
        m.dequantize().unwrap();
        let (t, l) = texts();
        let refs: Vec<&[u32]> = t.iter().map(Vec::as_slice).collect();
        let learn: Vec<&[bool]> = l.iter().map(Vec::as_slice).collect();
        let s = m.score(&refs, &learn).unwrap();
        let v = m.config().vocab;
        let (mut sum, mut right, mut total) = (0.0, 0, 0);
        for (t, l) in t.iter().zip(&l) {
            let h = m.hidden(t, 1).unwrap();
            let y = m.head(&h).unwrap();
            for (j, row) in y.chunks_exact(v).enumerate().take(t.len() - 1) {
                if l[j + 1] {
                    let e: f64 = row.iter().map(|&x| f64::from(x).exp()).sum();
                    sum += e.ln() - f64::from(row[t[j + 1] as usize]);
                    right += usize::from(argmax(row) == t[j + 1]);
                    total += 1;
                }
            }
        }
        assert_eq!((s.right, s.total), (right, total), "{family}");
        let loss = sum / total as f64;
        assert!((s.loss - loss).abs() < 1e-5, "{family}: {} {loss}", s.loss);
        let e = m.embedding(&t[1]).unwrap();
        let norm: f32 = e.iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 1e-5);
    }
}

#[test]
fn pairs_learn_through_frozen_weights() {
    for family in FAMILIES {
        let mut m = open(family);
        let (t, l) = texts();
        let refs: Vec<&[u32]> = t.iter().map(Vec::as_slice).collect();
        let learn: Vec<&[bool]> = l.iter().map(Vec::as_slice).collect();
        let before = m.score(&refs, &learn).unwrap();
        assert!(m.backward(&refs, &learn).is_err());
        let cfg = LoraConfig {
            rank: 2,
            alpha: 4.0,
            targets: [true; 7],
            seed: 3,
        };
        m.add_lora(cfg).unwrap();
        assert!(m.add_lora(cfg).is_err());
        // Fresh pairs change nothing.
        assert_eq!(m.score(&refs, &learn).unwrap(), before, "{family}");
        let mut opt = Optimizer::adamw(1e-2);
        let mut last = 0.0;
        for _ in 0..8 {
            last = m.backward(&refs, &learn).unwrap();
            opt.step(m.adapters_mut()).unwrap();
            m.adapters_mut().zero_grad();
        }
        assert!(last < before.loss * 0.9, "{family}: {last} {}", before.loss);
        // Holding the inputs of blocks alone gives the same gradients.
        let whole = m.backward(&refs, &learn).unwrap();
        let grads: Vec<Vec<f32>> = m
            .adapters()
            .params()
            .map(|p| m.adapters().grad(p).unwrap().to_vec())
            .collect();
        m.adapters_mut().zero_grad();
        m.set_recompute(true);
        let parts = m.backward(&refs, &learn).unwrap();
        assert!((whole - parts).abs() < 1e-6, "{family}: {whole} {parts}");
        for (p, g) in m.adapters().params().zip(&grads) {
            let size = g.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let d = worst(m.adapters().grad(p).unwrap(), g);
            assert!(d <= 1e-4 * size, "{family}: {d} of {size}");
        }
        m.adapters_mut().zero_grad();
        // Saved, and put on a model anew.
        let s = m.score(&refs, &learn).unwrap();
        let file = std::env::temp_dir().join(format!("ferrostat-{family}-adapter.mim"));
        m.save_adapter(&file, "", "a test").unwrap();
        let mut n = open(family);
        n.load_adapter(&file).unwrap();
        assert_eq!(n.score(&refs, &learn).unwrap(), s, "{family}");
        std::fs::remove_file(&file).unwrap();
        // Another family's weights can have the same names and shapes.
        let other = if family == "llama" { "gemma3" } else { "llama" };
        assert!(n.save_adapter(&file, "0F", "").is_err());
        n.save_adapter(&file, &"0f".repeat(32), "").unwrap();
        assert!(open(other).load_adapter(&file).is_err());
        std::fs::remove_file(&file).unwrap();
    }
}

#[test]
fn gradients_are_the_slopes_of_the_loss() {
    for family in FAMILIES {
        let mut m = open(family);
        m.dequantize().unwrap();
        let (t, l) = texts();
        let refs: Vec<&[u32]> = t.iter().map(Vec::as_slice).collect();
        let learn: Vec<&[bool]> = l.iter().map(Vec::as_slice).collect();
        m.add_lora(LoraConfig {
            rank: 2,
            alpha: 2.0,
            targets: [true; 7],
            seed: 5,
        })
        .unwrap();
        // Away from zero, where the gradient of A is not all zeros.
        let params: Vec<_> = m.adapters().params().collect();
        for (i, &p) in params.iter().enumerate() {
            let (v, _) = m.adapters_mut().param_mut(p).unwrap();
            for (j, v) in v.iter_mut().enumerate() {
                *v += ((i * 31 + j * 17) % 19) as f32 * 0.002 - 0.018;
            }
        }
        m.backward(&refs, &learn).unwrap();
        // Along the gradient itself, all parameters at once.
        let grads: Vec<Vec<f32>> = params
            .iter()
            .map(|&p| m.adapters().grad(p).unwrap().to_vec())
            .collect();
        let square: f64 = grads.iter().flatten().map(|&g| f64::from(g).powi(2)).sum();
        let step = 0.02 / square.sqrt();
        let mut at = |by: f64| {
            for (&p, g) in params.iter().zip(&grads) {
                let (v, _) = m.adapters_mut().param_mut(p).unwrap();
                for (v, &g) in v.iter_mut().zip(g) {
                    *v += (by * step * f64::from(g)) as f32;
                }
            }
            m.score(&refs, &learn).unwrap().loss
        };
        let up = at(1.0);
        let down = at(-2.0);
        let slope = (up - down) / (2.0 * step);
        assert!(
            (slope / square - 1.0).abs() < 5e-3,
            "{family}: {slope} {square}"
        );
    }
}

#[test]
fn merged_and_quantized_models_save_whole() {
    for family in ["llama", "qwen2", "gemma3"] {
        let mut m = open(family);
        m.dequantize().unwrap();
        let (t, l) = texts();
        let refs: Vec<&[u32]> = t.iter().map(Vec::as_slice).collect();
        let learn: Vec<&[bool]> = l.iter().map(Vec::as_slice).collect();
        m.add_lora(LoraConfig::default()).unwrap();
        let mut opt = Optimizer::adamw(1e-2);
        for _ in 0..3 {
            m.backward(&refs, &learn).unwrap();
            opt.step(m.adapters_mut()).unwrap();
            m.adapters_mut().zero_grad();
        }
        let file = std::env::temp_dir().join(format!("ferrostat-{family}-merged.mim"));
        assert!(m.save(&file).is_err());
        let apart = m.score(&refs, &learn).unwrap();
        m.merge_lora().unwrap();
        let merged = m.score(&refs, &learn).unwrap();
        assert!((apart.loss - merged.loss).abs() < 1e-5, "{family}");
        m.save(&file).unwrap();
        let mut n = Pretrained::open(&file).unwrap();
        assert_eq!(n.score(&refs, &learn).unwrap(), merged, "{family}");
        assert!(n.file().unwrap().graph().is_err());
        // In 16 bits, and then in 8.
        n.set_half(true).unwrap();
        let half = n.score(&refs, &learn).unwrap();
        assert!((half.loss - merged.loss).abs() < 0.05, "{family}");
        n.quantize(QType::Q8_0).unwrap();
        let q = n.score(&refs, &learn).unwrap();
        assert!((q.loss - merged.loss).abs() < 0.1, "{family}: {q:?}");
        n.save(&file).unwrap();
        let mut n = Pretrained::open(&file).unwrap();
        assert_eq!(n.score(&refs, &learn).unwrap(), q, "{family}");
        std::fs::remove_file(&file).unwrap();
    }
}

#[test]
fn wrong_uses_are_errors() {
    let mut m = open("llama");
    assert!(m.feed(&[1]).is_err());
    assert!(m.start(0).is_err());
    m.start(4).unwrap();
    assert!(m.feed(&[]).is_err());
    assert!(m.feed(&[1_000_000]).is_err());
    assert!(m.feed(&[1, 2, 3, 4, 5]).is_err());
    assert_eq!(m.position(), 0);
    m.feed(&[1, 2, 3]).unwrap();
    assert!(m.rewind(4).is_err());
    assert!(m.feed(&[1, 2]).is_err());
    m.feed(&[4]).unwrap();
    assert!(m.hidden(&[1, 2, 3], 2).is_err());
    assert!(m.head(&[0.0; 3]).is_err());
    assert!(m.score(&[&[1, 2]], &[]).is_err());
    assert!(m.score(&[&[1, 2]], &[&[true, false]]).is_err());
    assert!(m.merge_lora().is_err());
    assert!(m.save_adapter("/nonexistent/x", "", "").is_err());
    assert!(m.load_adapter(path("llama-exact.mim")).is_err());
    assert!(Pretrained::open(path("oracle.mim")).is_err());
}

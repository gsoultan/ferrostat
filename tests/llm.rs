//! LLMs: logits against an independent numpy implementation of the
//! Hugging Face Llama, Qwen 2 and Gemma forward passes, the KV-cache
//! decoder against the full forward pass, parameter counts of published
//! models, gradients against finite differences, learning, LoRA (no-op
//! when fresh, merge, save and load) and the sampler's distribution.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::excessive_precision
)]

use ferrostat::llm::{Decoder, Llm, LlmConfig, LoraConfig, Sampler};
use ferrostat::nn::optim::Optimizer;
use ferrostat::random::Rng;
use ferrostat::tensor::{Float, Tape};

include!("reference/llm.rs");

const B: usize = 2;
const S: usize = 7;

fn llama() -> LlmConfig {
    LlmConfig {
        rope_scale: 2.0,
        ..LlmConfig::llama(50, 16, 16, 24, 2, 4, 2)
    }
}

fn qwen2() -> LlmConfig {
    LlmConfig {
        heads: 2,
        kv_heads: 1,
        head_dim: 8,
        rope_dim: 4,
        rope_interleaved: true,
        qkv_bias: true,
        tied: true,
        rope_base: 1000.0,
        eps: 1e-6,
        ..LlmConfig::llama(50, 16, 16, 24, 2, 4, 2)
    }
}

fn gemma() -> LlmConfig {
    LlmConfig {
        gemma: true,
        head_norms: true,
        window: 3,
        local_every: 2,
        local_base: 1000.0,
        attn_scale: 0.3,
        attn_softcap: 5.0,
        final_softcap: 3.0,
        tied: true,
        rope_scale: 1.5,
        ..LlmConfig::llama(50, 16, 16, 24, 3, 4, 2)
    }
}

fn tokens(vocab: usize) -> Vec<u32> {
    (0..B)
        .flat_map(|b| (0..S).map(move |j| ((7 * b + 3 * j * j + 1) % vocab) as u32))
        .collect()
}

/// The weights the reference uses: parameter p, element i is
/// base + 0.08·sin(0.37·i + 1.1·p + 0.3), base 1 for norms, 0 otherwise.
fn fill<T: Float>(tape: &mut Tape<T>, llm: &Llm) {
    for (p, v) in llm.params().into_iter().enumerate() {
        let one_d = tape.value(v).unwrap().dims().len() == 1;
        let (w, _) = tape.param_mut(v).unwrap();
        for (i, x) in w.iter_mut().enumerate() {
            let base = if one_d { x.to_f64() } else { 0.0 };
            *x = T::from_f64(base + 0.08 * (0.37 * i as f64 + 1.1 * p as f64 + 0.3).sin());
        }
    }
}

fn model<T: Float>(cfg: LlmConfig) -> (Tape<T>, Llm) {
    let mut tape = Tape::<T>::new();
    let llm = Llm::new(&mut tape, cfg, &mut Rng::seed_from_u64(3)).unwrap();
    fill(&mut tape, &llm);
    (tape, llm)
}

#[test]
fn parameter_counts_match_published_models() {
    assert_eq!(LlmConfig::llama2_7b().param_count(), 6_738_415_616);
    assert_eq!(LlmConfig::llama3_8b().param_count(), 8_030_261_248);
    for cfg in [llama(), qwen2(), gemma(), LlmConfig::tiny(100)] {
        let mut tape = Tape::<f32>::new();
        let llm = Llm::new(&mut tape, cfg, &mut Rng::seed_from_u64(1)).unwrap();
        let n: usize = llm
            .params()
            .iter()
            .map(|&p| tape.value(p).unwrap().numel())
            .sum();
        assert_eq!(n, cfg.param_count());
        let all: usize = tape.params().map(|p| tape.value(p).unwrap().numel()).sum();
        assert_eq!(all, n);
    }
}

#[test]
fn logits_match_the_reference_implementation() {
    for (cfg, want) in [
        (llama(), &LLAMA[..]),
        (qwen2(), &QWEN2[..]),
        (gemma(), &GEMMA[..]),
    ] {
        let (mut tape, mut llm) = model::<f64>(cfg);
        let z = llm.logits(&mut tape, &tokens(cfg.vocab), B).unwrap();
        let got = tape.value(z).unwrap();
        assert_eq!(got.dims(), &[B * S, cfg.vocab]);
        for (g, w) in got.data().iter().zip(want) {
            assert!(
                (g - w).abs() < 1e-12 * (1.0 + w.abs()),
                "{g} vs {w} ({cfg:?})"
            );
        }
    }
}

#[test]
fn the_decoder_matches_the_full_forward_pass() {
    for cfg in [llama(), qwen2(), gemma()] {
        let (mut tape, mut llm) = model::<f64>(cfg);
        let toks = tokens(cfg.vocab);
        let z = llm.logits(&mut tape, &toks, B).unwrap();
        let full = tape.value(z).unwrap().data().to_vec();
        let mut dec = Decoder::<f64>::new(&llm, 16).unwrap();
        for b in 0..B {
            dec.reset();
            for j in 0..S {
                let got = dec.step(&tape, &llm, toks[b * S + j]).unwrap();
                let want = &full[(b * S + j) * cfg.vocab..(b * S + j + 1) * cfg.vocab];
                for (g, w) in got.iter().zip(want) {
                    assert!((g - w).abs() < 1e-12, "{g} vs {w} at {b},{j} ({cfg:?})");
                }
            }
        }
        // In single precision too.
        let (mut tape, mut llm) = model::<f32>(cfg);
        let z = llm.logits(&mut tape, &toks[..S], 1).unwrap();
        let full = tape.value(z).unwrap().data().to_vec();
        let mut dec = Decoder::<f32>::new(&llm, 8).unwrap();
        for j in 0..S {
            let got = dec.step(&tape, &llm, toks[j]).unwrap();
            for (g, w) in got.iter().zip(&full[j * cfg.vocab..(j + 1) * cfg.vocab]) {
                assert!((g - w).abs() < 1e-5, "{g} vs {w}");
            }
        }
    }
}

#[test]
fn gradients_match_finite_differences() {
    for cfg in [llama(), gemma(), qwen2()] {
        let (mut tape, mut llm) = model::<f64>(cfg);
        let toks = tokens(cfg.vocab);
        let learn: Vec<bool> = (0..toks.len()).map(|i| i % 3 != 1).collect();
        let loss = llm.loss(&mut tape, &toks, B, Some(&learn)).unwrap();
        tape.zero_grad();
        tape.backward(loss).unwrap();
        let params = llm.params();
        let picks: Vec<(usize, usize)> = (0..params.len())
            .step_by(2)
            .map(|p| (p, (p * 7 + 3) % tape.value(params[p]).unwrap().numel()))
            .collect();
        let grads: Vec<f64> = picks
            .iter()
            .map(|&(p, i)| tape.grad(params[p]).unwrap()[i])
            .collect();
        for (&(p, i), g) in picks.iter().zip(grads) {
            let mut at = |delta: f64, tape: &mut Tape<f64>| {
                tape.param_mut(params[p]).unwrap().0[i] += delta;
                tape.reset();
                let l = llm.loss(tape, &toks, B, Some(&learn)).unwrap();
                tape.value(l).unwrap().item().unwrap()
            };
            // Central differences at h and h/2, extrapolated (Richardson):
            // the error falls as h⁴.
            let mut central = |h: f64| {
                let up = at(h, &mut tape);
                let down = at(-2.0 * h, &mut tape);
                at(h, &mut tape);
                (up - down) / (2.0 * h)
            };
            let (d1, d2) = (central(2e-5), central(1e-5));
            let num = (4.0 * d2 - d1) / 3.0;
            assert!(
                (num - g).abs() < 1e-8 * (1.0 + g.abs()),
                "param {p}[{i}]: {num} vs {g}"
            );
        }
    }
}

#[test]
fn padding_and_learn_masks_leave_other_tokens_alone() {
    let (mut tape, mut llm) = model::<f64>(llama());
    let short = [3u32, 9, 4, 17, 8];
    let (l1, r1, n1) = llm.score(&mut tape, &short, 1, None).unwrap();
    tape.reset();
    // The same text padded at the end, the padding not learned.
    let padded = [3u32, 9, 4, 17, 8, 0, 0];
    let learn = [true, true, true, true, true, false, false];
    let (l2, r2, n2) = llm.score(&mut tape, &padded, 1, Some(&learn)).unwrap();
    assert_eq!((r1, n1), (r2, n2));
    assert_eq!(n1, 4);
    assert!((l1 - l2).abs() < 1e-14);
}

#[test]
fn a_tiny_model_learns_a_sequence_and_generates_it() {
    let cfg = LlmConfig::tiny(32);
    let mut tape = Tape::<f32>::new();
    let mut llm = Llm::new(&mut tape, cfg, &mut Rng::seed_from_u64(5)).unwrap();
    // Next token is (5·t + 3) mod 32, from varied starts.
    let seqs: Vec<u32> = (0..8)
        .flat_map(|s| {
            let mut t = (s * 4) as u32;
            (0..16).map(move |_| {
                let v = t;
                t = (5 * t + 3) % 32;
                v
            })
        })
        .collect();
    let mut opt = Optimizer::adamw(3e-3);
    let mut last = f64::INFINITY;
    for _ in 0..300 {
        tape.reset();
        let l = llm.loss(&mut tape, &seqs, 8, None).unwrap();
        last = tape.value(l).unwrap().item().unwrap().into();
        tape.zero_grad();
        tape.backward(l).unwrap();
        opt.step(&mut tape).unwrap();
    }
    assert!(last < 0.05, "loss {last}");
    let mut dec = Decoder::new(&llm, 40).unwrap();
    let mut out = Vec::new();
    dec.generate(
        &tape,
        &llm,
        &[7, 6],
        12,
        &mut Sampler::greedy(),
        None,
        &mut out,
    )
    .unwrap();
    assert_eq!(out.len(), 12);
    let mut t = 6;
    for &g in &out {
        t = (5 * t + 3) % 32;
        assert_eq!(g, t);
    }
    // Stops at the stop token.
    dec.reset();
    out.clear();
    dec.generate(
        &tape,
        &llm,
        &[7, 6],
        20,
        &mut Sampler::greedy(),
        Some(1),
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [1]);
}

#[test]
fn lora_starts_as_a_no_op_trains_alone_and_merges() {
    let cfg = llama();
    let toks = tokens(cfg.vocab);
    let (mut tape, mut llm) = model::<f64>(cfg);
    let z = llm.logits(&mut tape, &toks, B).unwrap();
    let before = tape.value(z).unwrap().data().to_vec();
    tape.reset();
    let lcfg = LoraConfig {
        rank: 2,
        alpha: 4.0,
        targets: [true, false, true, true, false, true, false],
        seed: 9,
    };
    llm.add_lora(&mut tape, lcfg).unwrap();
    assert!(llm.add_lora(&mut tape, lcfg).is_err());
    assert_eq!(llm.adapters().len(), 2 * 4 * cfg.layers);
    let z = llm.logits(&mut tape, &toks, B).unwrap();
    assert_eq!(tape.value(z).unwrap().data(), &before[..]);
    let base: Vec<Vec<f64>> = llm
        .params()
        .iter()
        .map(|&p| tape.value(p).unwrap().data().to_vec())
        .collect();
    // Gradients through the frozen weights match finite differences.
    tape.reset();
    let l = llm.loss(&mut tape, &toks, B, None).unwrap();
    tape.zero_grad();
    tape.backward(l).unwrap();
    for &p in &llm.params() {
        assert!(tape.grad(p).is_none());
    }
    let a = llm.adapters();
    let g = tape.grad(a[1]).unwrap()[1];
    let mut at = |delta: f64, tape: &mut Tape<f64>| {
        tape.param_mut(a[1]).unwrap().0[1] += delta;
        tape.reset();
        let l = llm.loss(tape, &toks, B, None).unwrap();
        tape.value(l).unwrap().item().unwrap()
    };
    let (up, down) = (at(1e-5, &mut tape), at(-2e-5, &mut tape));
    at(1e-5, &mut tape);
    assert!(((up - down) / 2e-5 - g).abs() < 1e-8 * (1.0 + g.abs()));
    // Training moves only the pairs, and lowers the loss.
    let mut opt = Optimizer::adamw(1e-2);
    let mut losses = Vec::new();
    for _ in 0..30 {
        tape.reset();
        let l = llm.loss(&mut tape, &toks, B, None).unwrap();
        losses.push(tape.value(l).unwrap().item().unwrap());
        tape.zero_grad();
        tape.backward(l).unwrap();
        opt.step(&mut tape).unwrap();
    }
    assert!(losses[29] < losses[0] - 0.3, "{losses:?}");
    for (&p, b) in llm.params().iter().zip(&base) {
        assert_eq!(tape.value(p).unwrap().data(), &b[..]);
    }
    tape.reset();
    let z = llm.logits(&mut tape, &toks, B).unwrap();
    let tuned = tape.value(z).unwrap().data().to_vec();
    assert!(tuned.iter().zip(&before).any(|(a, b)| (a - b).abs() > 1e-3));
    // The decoder applies the pairs too.
    let mut dec = Decoder::<f64>::new(&llm, 8).unwrap();
    for j in 0..S {
        let got = dec.step(&tape, &llm, toks[j]).unwrap();
        for (g, w) in got.iter().zip(&tuned[j * cfg.vocab..(j + 1) * cfg.vocab]) {
            assert!((g - w).abs() < 1e-12);
        }
    }
    // Saved pairs load into a fresh copy of the base.
    let mut file = Vec::new();
    llm.save_adapters(&tape, &mut file).unwrap();
    let (mut tape2, mut llm2) = model::<f64>(cfg);
    llm2.add_lora(&mut tape2, lcfg).unwrap();
    llm2.load_adapters(&mut tape2, &mut file.as_slice())
        .unwrap();
    let z = llm2.logits(&mut tape2, &toks, B).unwrap();
    assert_eq!(tape2.value(z).unwrap().data(), &tuned[..]);
    assert!(llm2
        .load_adapters(&mut tape2, &mut &file[..file.len() - 1])
        .is_err());
    // Merging folds the pairs in.
    llm2.merge_lora(&mut tape2).unwrap();
    assert!(!llm2.has_lora());
    assert!(llm2.merge_lora(&mut tape2).is_err());
    tape2.reset();
    let z = llm2.logits(&mut tape2, &toks, B).unwrap();
    for (g, w) in tape2.value(z).unwrap().data().iter().zip(&tuned) {
        assert!((g - w).abs() < 1e-12);
    }
}

fn softmax(x: &[f64], t: f64) -> Vec<f64> {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| ((v - m) / t).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

#[test]
fn the_sampler_follows_the_kept_softmax() {
    let logits = [1.0f64, 3.0, 2.5, -1.0, 3.0, 0.0, 2.0, -0.5];
    // Greedy: the first of the largest.
    assert_eq!(Sampler::greedy().sample(&logits).unwrap(), 1);
    assert_eq!(
        Sampler::new(0.0, 0, 1.0, 1)
            .unwrap()
            .sample(&logits)
            .unwrap(),
        1
    );
    assert_eq!(
        Sampler::new(1.0, 1, 1.0, 1)
            .unwrap()
            .sample(&logits)
            .unwrap(),
        1
    );
    let mut p = [0.0; 8];
    // All tokens at temperature 0.7.
    let mut s = Sampler::new(0.7, 0, 1.0, 1).unwrap();
    s.probabilities_into(&logits, &mut p).unwrap();
    for (a, b) in p.iter().zip(softmax(&logits, 0.7)) {
        assert!((a - b).abs() < 1e-15);
    }
    // Top 3: ids 1, 4 (tied, lower id first) and 2.
    let mut s = Sampler::new(0.7, 3, 1.0, 1).unwrap();
    s.probabilities_into(&logits, &mut p).unwrap();
    let kept = softmax(&[3.0, 2.5, 3.0], 0.7);
    let want = [0.0, kept[0], kept[1], 0.0, kept[2], 0.0, 0.0, 0.0];
    for (a, b) in p.iter().zip(want) {
        assert!((a - b).abs() < 1e-15);
    }
    // Nucleus: the smallest set of likeliest tokens reaching top_p.
    let full = softmax(&logits, 1.0);
    let mut order: Vec<usize> = (0..8).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let mut acc = 0.0;
    let mut n = 0;
    for &i in &order {
        acc += full[i];
        n += 1;
        if acc >= 0.8 {
            break;
        }
    }
    let mut s = Sampler::new(1.0, 0, 0.8, 1).unwrap();
    s.probabilities_into(&logits, &mut p).unwrap();
    assert_eq!(p.iter().filter(|&&v| v > 0.0).count(), n);
    for &i in &order[..n] {
        assert!((p[i] - full[i] / acc).abs() < 1e-14);
    }
    // Draws follow it.
    let mut s = Sampler::new(1.3, 5, 0.95, 42).unwrap();
    s.probabilities_into(&logits, &mut p).unwrap();
    let mut counts = [0usize; 8];
    let draws = 200_000;
    for _ in 0..draws {
        counts[s.sample(&logits).unwrap()] += 1;
    }
    for (c, q) in counts.iter().zip(p) {
        let f = *c as f64 / draws as f64;
        assert!(
            (f - q).abs() < 4.0 * (q * (1.0 - q) / draws as f64).sqrt() + 1e-12,
            "{f} vs {q}"
        );
    }
    // Same seed, same draws.
    let mut a = Sampler::new(1.0, 0, 1.0, 7).unwrap();
    let mut b = Sampler::new(1.0, 0, 1.0, 7).unwrap();
    for _ in 0..100 {
        assert_eq!(a.sample(&logits).unwrap(), b.sample(&logits).unwrap());
    }
    // Bad input.
    assert!(s.sample(&[1.0, f64::NAN]).is_err());
    assert!(s.sample(&[f64::NEG_INFINITY; 3]).is_err());
    assert!(s.sample::<f64>(&[]).is_err());
    assert_eq!(s.sample(&[0.0, f64::INFINITY, 1.0]).unwrap(), 1);
    assert!(Sampler::new(-1.0, 0, 1.0, 1).is_err());
    assert!(Sampler::new(1.0, 0, 1.5, 1).is_err());
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let (mut tape, mut llm) = model::<f64>(llama());
    assert!(llm.logits(&mut tape, &[1, 2, 50], 1).is_err());
    assert!(llm.logits(&mut tape, &[1, 2, 3], 2).is_err());
    assert!(llm.logits(&mut tape, &[], 1).is_err());
    assert!(llm.logits(&mut tape, &[1; 17], 1).is_err());
    assert!(llm.loss(&mut tape, &[1], 1, None).is_err());
    assert!(llm.loss(&mut tape, &[1, 2], 1, Some(&[true])).is_err());
    assert!(llm
        .loss(&mut tape, &[1, 2], 1, Some(&[true, false]))
        .is_err());
    assert!(llm.save_adapters(&tape, &mut Vec::new()).is_err());
    assert!(llm.merge_lora(&mut tape).is_err());
    let mut dec = Decoder::<f64>::new(&llm, 2).unwrap();
    assert!(Decoder::<f64>::new(&llm, 17).is_err());
    assert!(Decoder::<f64>::new(&llm, 0).is_err());
    assert!(dec.step(&tape, &llm, 50).is_err());
    dec.step(&tape, &llm, 1).unwrap();
    dec.step(&tape, &llm, 1).unwrap();
    assert!(dec.step(&tape, &llm, 1).is_err());
    dec.reset();
    let mut out = Vec::new();
    assert!(dec
        .generate(
            &tape,
            &llm,
            &[1, 2],
            2,
            &mut Sampler::greedy(),
            None,
            &mut out
        )
        .is_err());
    assert!(out.is_empty());
    let other = Llm::new(&mut Tape::<f64>::new(), qwen2(), &mut Rng::seed_from_u64(1)).unwrap();
    assert!(Decoder::<f64>::new(&other, 4)
        .unwrap()
        .step(&tape, &llm, 1)
        .is_err());
    for bad in [
        LlmConfig {
            kv_heads: 3,
            ..llama()
        },
        LlmConfig {
            rope_dim: 3,
            ..llama()
        },
        LlmConfig {
            rope_dim: 6,
            ..llama()
        },
        LlmConfig {
            rope_base: 1.0,
            ..llama()
        },
        LlmConfig {
            eps: 0.0,
            ..llama()
        },
        LlmConfig {
            vocab: 0,
            ..llama()
        },
        LlmConfig {
            attn_softcap: f64::NAN,
            ..llama()
        },
    ] {
        assert!(Llm::new(&mut Tape::<f64>::new(), bad, &mut Rng::seed_from_u64(1)).is_err());
    }
    assert!(llm
        .add_lora(
            &mut tape,
            LoraConfig {
                rank: 0,
                ..LoraConfig::default()
            }
        )
        .is_err());
}

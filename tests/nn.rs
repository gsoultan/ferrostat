//! Neural networks: optimizers against PyTorch's update rules (numpy
//! re-implementations, 30 steps, f64), layers against direct loops,
//! every layer and loss gradient against central differences, schedules
//! against mimir's formulas, checkpoints, and a 100 000-row training run.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::excessive_precision,
    clippy::too_many_lines
)]

use ferrostat::nn::optim::{schedule, Optimizer};
use ferrostat::nn::{
    checkpoint, loss, Activation, BatchNorm, Cell, Conv2dLayer, Dropout, Embedding, LayerNorm,
    Linear, Module, MultiheadAttention, Recurrent, RmsNorm, Sequential, TransformerBlock,
};
use ferrostat::random::Rng;
use ferrostat::tensor::{Conv2d, Float, Tape, Tensor, Var};
use ferrostat::StatError;

include!("reference/nn_optim.rs");

fn randn(dims: &[usize], seed: u64) -> Tensor<f64> {
    Tensor::randn(dims, &mut Rng::seed_from_u64(seed)).unwrap()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

fn optimizer(name: &str) -> Optimizer<f64> {
    match name {
        "sgd" => Optimizer::sgd(0.05),
        "sgd_mom" => Optimizer::sgd(0.05)
            .momentum(0.9)
            .dampening(0.1)
            .weight_decay(0.01),
        "sgd_nest" => Optimizer::sgd(0.05).momentum(0.9).nesterov(true),
        "adam" => Optimizer::adam(0.05).weight_decay(0.01),
        "adamw" => Optimizer::adamw(0.05),
        "rmsprop" => Optimizer::rmsprop(0.01),
        "rmsprop_mom" => Optimizer::rmsprop(0.01).momentum(0.5),
        "adagrad" => Optimizer::adagrad(0.1).lr_decay(0.01),
        "adadelta" => Optimizer::adadelta(1.0),
        "adamax" => Optimizer::adamax(0.02),
        "nadam" => Optimizer::nadam(0.02),
        "radam" => Optimizer::radam(0.05),
        "lion" => Optimizer::lion(0.01).weight_decay(0.1),
        "adam_clip" => Optimizer::adam(0.05).clip_grad_norm(0.5),
        _ => panic!("{name}"),
    }
}

#[test]
fn optimizers_match_pytorch_update_rules() {
    for (name, want) in EXPECTED {
        let mut tape = Tape::<f64>::new();
        let w = tape
            .param(Tensor::from_vec(&[5], W.to_vec()).unwrap())
            .unwrap();
        let mut opt = optimizer(name);
        for _ in 0..30 {
            tape.reset();
            let c = tape.input_slice(&[5], &C).unwrap();
            let d = tape.input_slice(&[5], &D).unwrap();
            // Σ c·w + ½ Σ d·w²
            let lin = tape.mul(c, w).unwrap();
            let sq = tape.square(w).unwrap();
            let q = tape.mul(sq, d).unwrap();
            let q = tape.scale(q, 0.5).unwrap();
            let s = tape.add(lin, q).unwrap();
            let l = tape.sum_all(s).unwrap();
            tape.zero_grad();
            tape.backward(l).unwrap();
            opt.step(&mut tape).unwrap();
        }
        let got = tape.value(w).unwrap().data();
        for (g, e) in got.iter().zip(want) {
            assert!(close(*g, *e, 1e-12), "{name}: {got:?} vs {want:?}");
        }
        assert_eq!(opt.steps(), 30);
    }
}

#[test]
fn optimizers_skip_frozen_parameters_and_validate() {
    let mut tape = Tape::<f64>::new();
    let a = tape.param(Tensor::ones(&[3]).unwrap()).unwrap();
    let b = tape.param(Tensor::ones(&[3]).unwrap()).unwrap();
    tape.set_trainable(b, false).unwrap();
    let s = tape.add(a, b).unwrap();
    let l = tape.sum_all(s).unwrap();
    tape.backward(l).unwrap();
    let mut opt = Optimizer::sgd(0.5);
    opt.step(&mut tape).unwrap();
    assert_eq!(tape.value(a).unwrap().data(), &[0.5; 3]);
    assert_eq!(tape.value(b).unwrap().data(), &[1.0; 3]);
    for bad in [
        Optimizer::<f64>::sgd(-1.0),
        Optimizer::adam(f64::NAN),
        Optimizer::adam(0.1).betas(1.0, 0.9),
        Optimizer::sgd(0.1).nesterov(true),
        Optimizer::adam(0.1).clip_grad_norm(0.0),
    ] {
        let mut o = bad;
        assert!(matches!(
            o.step(&mut tape),
            Err(StatError::InvalidParameter(_))
        ));
    }
}

#[test]
fn schedules_follow_mimir() {
    assert!(close(schedule::step_decay(1.0, 3, 0.5, 7), 0.25, 1e-15));
    assert!(close(schedule::cosine(1.0, 0.0, 10, 5), 0.5, 1e-15));
    assert!(close(schedule::cosine(1.0, 0.1, 10, 10), 0.1, 1e-15));
    assert!(close(schedule::cosine(1.0, 0.1, 10, 99), 0.1, 1e-15));
    assert!(close(schedule::warmup(1.0, 0.1, 5, 0), 0.1, 1e-15));
    assert!(close(schedule::warmup(1.0, 0.1, 5, 2), 0.46, 1e-15));
    assert!(close(schedule::warmup(1.0, 0.1, 5, 9), 1.0, 1e-15));
    assert!(close(
        schedule::exponential(2.0, 0.9, 3),
        2.0 * 0.729,
        1e-15
    ));
    assert!(close(schedule::polynomial(1.0, 4, 2.0, 1), 0.5625, 1e-15));
    assert_eq!(schedule::polynomial(1.0, 4, 2.0, 8), 0.0);
    // One cycle over 10 epochs, 30% warm: up = 2.
    assert!(close(schedule::one_cycle(1.0, 10, 0.3, 0), 0.04, 1e-15));
    assert!(close(schedule::one_cycle(1.0, 10, 0.3, 1), 0.52, 1e-15));
    assert!(close(schedule::one_cycle(1.0, 10, 0.3, 2), 1.0, 1e-15));
    assert!(close(schedule::one_cycle(1.0, 10, 0.3, 9), 4e-6, 1e-15));
    let e5 = 4e-6 + (1.0 - 4e-6) * (1.0 + (std::f64::consts::PI * 3.0 / 7.0).cos()) / 2.0;
    assert!(close(schedule::one_cycle(1.0, 10, 0.3, 5), e5, 1e-15));
}

/// Checks the gradient of every parameter (up to 24 entries each) of
/// the scalar that `forward` builds against central differences.
#[track_caller]
fn check_grads(name: &str, tape: &mut Tape<f64>, forward: &mut dyn FnMut(&mut Tape<f64>) -> Var) {
    tape.reset();
    let l = forward(tape);
    tape.zero_grad();
    tape.backward(l).unwrap();
    let ps: Vec<Var> = tape.params().collect();
    let analytic: Vec<Vec<f64>> = ps
        .iter()
        .map(|&p| {
            tape.grad(p)
                .map(<[f64]>::to_vec)
                .unwrap_or_else(|| vec![0.0; tape.value(p).unwrap().numel()])
        })
        .collect();
    let mut eval = |tape: &mut Tape<f64>| {
        tape.reset();
        let l = forward(tape);
        tape.value(l).unwrap().item().unwrap()
    };
    for (pi, &p) in ps.iter().enumerate() {
        let n = tape.value(p).unwrap().numel();
        let stride = n.div_ceil(24).max(1);
        for e in (0..n).step_by(stride) {
            let x = tape.param_mut(p).unwrap().0[e];
            let h = 1e-6 * x.abs().max(1.0);
            tape.param_mut(p).unwrap().0[e] = x + h;
            let lp = eval(tape);
            tape.param_mut(p).unwrap().0[e] = x - h;
            let lm = eval(tape);
            tape.param_mut(p).unwrap().0[e] = x;
            let numeric = (lp - lm) / (2.0 * h);
            let got = analytic[pi][e];
            assert!(
                (got - numeric).abs() <= 1e-6 * numeric.abs().max(1.0),
                "{name}: param {pi} element {e}: analytic {got}, numeric {numeric}"
            );
        }
    }
}

/// `Σ r ⊙ y` with fixed random `r`, a scalar that depends on every output.
fn probe(tape: &mut Tape<f64>, y: Var) -> Var {
    let dims = tape.value(y).unwrap().dims().to_vec();
    let r = tape.input(&randn(&dims, 4242)).unwrap();
    let p = tape.mul(y, r).unwrap();
    tape.sum_all(p).unwrap()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Direct loops: one recurrent layer over `x` (`[b, t, d]`).
fn recurrent_reference(cell: Cell, x: &Tensor<f64>, w: [&[f64]; 4], hid: usize) -> Vec<f64> {
    let (b, t, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let gates = match cell {
        Cell::Rnn => 1,
        Cell::Gru => 3,
        Cell::Lstm => 4,
    };
    let g = gates * hid;
    let [w_ih, w_hh, b_ih, b_hh] = w;
    let mut out = vec![0.0; b * t * hid];
    for bi in 0..b {
        let mut h = vec![0.0; hid];
        let mut c = vec![0.0; hid];
        for s in 0..t {
            let xs = &x.data()[(bi * t + s) * d..(bi * t + s + 1) * d];
            let mut xa = b_ih.to_vec();
            let mut ha = b_hh.to_vec();
            for j in 0..g {
                for k in 0..d {
                    xa[j] += xs[k] * w_ih[k * g + j];
                }
                for k in 0..hid {
                    ha[j] += h[k] * w_hh[k * g + j];
                }
            }
            let mut nh = vec![0.0; hid];
            for j in 0..hid {
                nh[j] = match cell {
                    Cell::Rnn => (xa[j] + ha[j]).tanh(),
                    Cell::Lstm => {
                        let a = |q: usize| xa[q * hid + j] + ha[q * hid + j];
                        let (i, f, gg, o) =
                            (sigmoid(a(0)), sigmoid(a(1)), a(2).tanh(), sigmoid(a(3)));
                        c[j] = f * c[j] + i * gg;
                        o * c[j].tanh()
                    }
                    Cell::Gru => {
                        let r = sigmoid(xa[j] + ha[j]);
                        let z = sigmoid(xa[hid + j] + ha[hid + j]);
                        let n = (xa[2 * hid + j] + r * ha[2 * hid + j]).tanh();
                        (1.0 - z) * n + z * h[j]
                    }
                };
            }
            h = nh;
            out[(bi * t + s) * hid..(bi * t + s + 1) * hid].copy_from_slice(&h);
        }
    }
    out
}

#[test]
fn recurrent_layers_match_direct_loops_and_differentiate() {
    for cell in [Cell::Rnn, Cell::Lstm, Cell::Gru] {
        let mut rng = Rng::seed_from_u64(7);
        let mut tape = Tape::<f64>::new();
        let mut layer = Recurrent::new(&mut tape, cell, 3, 4, 1, &mut rng).unwrap();
        let x = randn(&[2, 5, 3], 11);
        tape.reset();
        let xv = tape.input(&x).unwrap();
        let (y, h, c) = layer.forward_full(&mut tape, xv).unwrap();
        let ps = <Recurrent as Module<f64>>::params(&layer);
        let w: Vec<Vec<f64>> = ps
            .iter()
            .map(|&p| tape.value(p).unwrap().data().to_vec())
            .collect();
        let want = recurrent_reference(cell, &x, [&w[0], &w[1], &w[2], &w[3]], 4);
        let got = tape.value(y).unwrap().data();
        assert_eq!(tape.value(y).unwrap().dims(), &[2, 5, 4]);
        for (g, e) in got.iter().zip(&want) {
            assert!(close(*g, *e, 1e-13), "{cell:?}: {g} vs {e}");
        }
        // The last hidden state is the last output step.
        let hv = tape.value(h).unwrap().data();
        assert_eq!(hv[..4], got[16..20]);
        assert_eq!(c.is_some(), cell == Cell::Lstm);
        check_grads(&format!("{cell:?}"), &mut tape, &mut |t| {
            let xv = t.input(&x).unwrap();
            let y = layer.forward(t, xv).unwrap();
            probe(t, y)
        });
    }
    // Two stacked layers differentiate too.
    let mut rng = Rng::seed_from_u64(8);
    let mut tape = Tape::<f64>::new();
    let mut lstm = Recurrent::new(&mut tape, Cell::Lstm, 2, 3, 2, &mut rng).unwrap();
    let x = randn(&[2, 4, 2], 12);
    check_grads("lstm x2", &mut tape, &mut |t| {
        let xv = t.input(&x).unwrap();
        let y = lstm.forward(t, xv).unwrap();
        probe(t, y)
    });
}

/// Direct loops: multi-head self-attention.
fn attention_reference(
    x: &[f64],
    b: usize,
    t: usize,
    e: usize,
    heads: usize,
    w: &[Vec<f64>],
    causal: bool,
) -> Vec<f64> {
    let lin = |inp: &[f64], wi: &[f64], bi: &[f64]| -> Vec<f64> {
        let rows = inp.len() / e;
        let mut o = vec![0.0; rows * e];
        for r in 0..rows {
            for j in 0..e {
                o[r * e + j] = bi[j] + (0..e).map(|k| inp[r * e + k] * wi[k * e + j]).sum::<f64>();
            }
        }
        o
    };
    let q = lin(x, &w[0], &w[1]);
    let k = lin(x, &w[2], &w[3]);
    let v = lin(x, &w[4], &w[5]);
    let dh = e / heads;
    let mut ctx = vec![0.0; b * t * e];
    for bi in 0..b {
        for h in 0..heads {
            for i in 0..t {
                let mut s: Vec<f64> = (0..t)
                    .map(|j| {
                        if causal && j > i {
                            f64::NEG_INFINITY
                        } else {
                            (0..dh)
                                .map(|d| {
                                    q[(bi * t + i) * e + h * dh + d]
                                        * k[(bi * t + j) * e + h * dh + d]
                                })
                                .sum::<f64>()
                                / (dh as f64).sqrt()
                        }
                    })
                    .collect();
                let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = s.iter().map(|v| (v - m).exp()).sum();
                for v in &mut s {
                    *v = (*v - m).exp() / z;
                }
                for d in 0..dh {
                    ctx[(bi * t + i) * e + h * dh + d] = (0..t)
                        .map(|j| s[j] * v[(bi * t + j) * e + h * dh + d])
                        .sum();
                }
            }
        }
    }
    lin(&ctx, &w[6], &w[7])
}

#[test]
fn attention_matches_direct_loops_masks_and_differentiates() {
    for causal in [false, true] {
        let mut rng = Rng::seed_from_u64(3);
        let mut tape = Tape::<f64>::new();
        let mut mha = MultiheadAttention::new(&mut tape, 6, 2, &mut rng)
            .unwrap()
            .causal(causal);
        let x = randn(&[2, 4, 6], 21);
        tape.reset();
        let xv = tape.input(&x).unwrap();
        let y = mha.forward(&mut tape, xv).unwrap();
        let w: Vec<Vec<f64>> = <MultiheadAttention as Module<f64>>::params(&mha)
            .iter()
            .map(|&p| tape.value(p).unwrap().data().to_vec())
            .collect();
        let want = attention_reference(x.data(), 2, 4, 6, 2, &w, causal);
        for (g, e) in tape.value(y).unwrap().data().iter().zip(&want) {
            assert!(close(*g, *e, 1e-13), "causal {causal}: {g} vs {e}");
        }
        check_grads("attention", &mut tape, &mut |t| {
            let xv = t.input(&x).unwrap();
            let y = mha.forward(t, xv).unwrap();
            probe(t, y)
        });
    }
    // Causal: changing the last token leaves earlier outputs alone.
    let mut rng = Rng::seed_from_u64(4);
    let mut tape = Tape::<f64>::new();
    let mut block = TransformerBlock::new(&mut tape, 8, 2, 16, &mut rng)
        .unwrap()
        .causal(true)
        .norm_first(true);
    let x = randn(&[1, 5, 8], 22);
    let mut x2 = x.clone();
    for v in &mut x2.data_mut()[32..] {
        *v += 1.0;
    }
    let run = |tape: &mut Tape<f64>, block: &mut TransformerBlock, x: &Tensor<f64>| {
        tape.reset();
        let xv = tape.input(x).unwrap();
        let y = block.forward(tape, xv).unwrap();
        tape.value(y).unwrap().data().to_vec()
    };
    let (a, b) = (
        run(&mut tape, &mut block, &x),
        run(&mut tape, &mut block, &x2),
    );
    assert_eq!(a[..32], b[..32]);
    assert_ne!(a[32..], b[32..]);
    for norm_first in [false, true] {
        let mut rng = Rng::seed_from_u64(5);
        let mut tape = Tape::<f64>::new();
        let mut block = TransformerBlock::new(&mut tape, 4, 2, 8, &mut rng)
            .unwrap()
            .norm_first(norm_first)
            .activation(Activation::Gelu);
        let x = randn(&[2, 3, 4], 23);
        check_grads("transformer", &mut tape, &mut |t| {
            let xv = t.input(&x).unwrap();
            let y = block.forward(t, xv).unwrap();
            probe(t, y)
        });
    }
    let mut tape = Tape::<f64>::new();
    assert!(MultiheadAttention::new(&mut tape, 6, 4, &mut Rng::seed_from_u64(1)).is_err());
}

#[test]
fn layers_match_definitions_and_differentiate() {
    let mut rng = Rng::seed_from_u64(9);
    let mut tape = Tape::<f64>::new();
    let mut lin = Linear::new(&mut tape, 3, 2, &mut rng).unwrap();
    let mut ln = LayerNorm::new(&mut tape, 2).unwrap();
    let mut rms = RmsNorm::new(&mut tape, 2).unwrap();
    let x = randn(&[2, 2, 3], 31);
    tape.reset();
    let xv = tape.input(&x).unwrap();
    let y = lin.forward(&mut tape, xv).unwrap();
    assert_eq!(tape.value(y).unwrap().dims(), &[2, 2, 2]);
    let w = tape.value(lin.weight).unwrap().data().to_vec();
    let bias = tape.value(lin.bias.unwrap()).unwrap().data().to_vec();
    for r in 0..4 {
        for j in 0..2 {
            let e = bias[j]
                + (0..3)
                    .map(|k| x.data()[r * 3 + k] * w[k * 2 + j])
                    .sum::<f64>();
            assert!(close(tape.value(y).unwrap().data()[r * 2 + j], e, 1e-15));
        }
    }
    // PyTorch's initialization bound.
    assert!(w.iter().all(|v| v.abs() <= 1.0 / 3f64.sqrt()));
    let yr = rms.forward(&mut tape, y).unwrap();
    let yv = tape.value(y).unwrap().data().to_vec();
    for (r, o) in yv.chunks(2).zip(tape.value(yr).unwrap().data().chunks(2)) {
        let s = ((r[0] * r[0] + r[1] * r[1]) / 2.0 + 1e-6).sqrt();
        assert!(close(o[0], r[0] / s, 1e-15) && close(o[1], r[1] / s, 1e-15));
    }
    check_grads("linear+norms", &mut tape, &mut |t| {
        let xv = t.input(&x).unwrap();
        let y = lin.forward(t, xv).unwrap();
        let y = Activation::Tanh.forward(t, y).unwrap();
        let a = ln.forward(t, y).unwrap();
        let b = rms.forward(t, y).unwrap();
        let s = t.add(a, b).unwrap();
        probe(t, s)
    });

    // Batch norm: batch statistics while training, running ones after.
    let mut tape = Tape::<f64>::new();
    let mut bn = BatchNorm::new_1d(&mut tape, 3).unwrap();
    let x = randn(&[5, 3], 32);
    tape.reset();
    let xv = tape.input(&x).unwrap();
    let y = bn.forward(&mut tape, xv).unwrap();
    for c in 0..3 {
        let col: Vec<f64> = (0..5).map(|r| x.data()[r * 3 + c]).collect();
        let m = col.iter().sum::<f64>() / 5.0;
        let v = col.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / 5.0;
        for r in 0..5 {
            let e = (col[r] - m) / (v + 1e-5).sqrt();
            assert!(close(tape.value(y).unwrap().data()[r * 3 + c], e, 1e-14));
        }
        let (rm, rv) = bn.running();
        assert!(close(rm[c], 0.1 * m, 1e-15));
        assert!(close(rv[c], 0.9 + 0.1 * v * 5.0 / 4.0, 1e-15));
    }
    <BatchNorm as Module<f64>>::set_training(&mut bn, false);
    tape.reset();
    let xv = tape.input(&x).unwrap();
    let y = bn.forward(&mut tape, xv).unwrap();
    let (rm, rv) = (bn.running().0.to_vec(), bn.running().1.to_vec());
    for r in 0..5 {
        for c in 0..3 {
            let e = (x.data()[r * 3 + c] - rm[c]) / (rv[c] + 1e-5).sqrt();
            assert!(close(tape.value(y).unwrap().data()[r * 3 + c], e, 1e-15));
        }
    }
    <BatchNorm as Module<f64>>::set_training(&mut bn, true);
    let mut tape2 = Tape::<f64>::new();
    let mut bn2 = BatchNorm::new_2d(&mut tape2, 2).unwrap();
    let mut conv = Conv2dLayer::new(&mut tape2, 2, 2, 3, &mut Rng::seed_from_u64(2)).unwrap();
    let img = randn(&[2, 2, 5, 5], 33);
    check_grads("conv+batchnorm2d+pool", &mut tape2, &mut |t| {
        let xv = t.input(&img).unwrap();
        let y = bn2.forward(t, xv).unwrap();
        let y = conv.forward(t, y).unwrap();
        let y = Activation::GlobalAvgPool.forward(t, y).unwrap();
        probe(t, y)
    });
    check_grads("batchnorm1d", &mut tape, &mut |t| {
        let xv = t.input(&x).unwrap();
        let y = bn.forward(t, xv).unwrap();
        probe(t, y)
    });

    // Embedding rows and their gradients.
    let mut tape = Tape::<f64>::new();
    let emb = Embedding::new(&mut tape, 5, 3, &mut Rng::seed_from_u64(1)).unwrap();
    tape.reset();
    let v = emb.lookup(&mut tape, &[4, 0, 4]).unwrap();
    let table = tape.value(emb.weight).unwrap().data().to_vec();
    assert_eq!(tape.value(v).unwrap().data()[..3], table[12..15]);
    check_grads("embedding", &mut tape, &mut |t| {
        let v = emb.lookup(t, &[4, 0, 4, 2]).unwrap();
        probe(t, v)
    });

    // Dropout: scaled mask while training, identity when evaluating.
    let mut tape = Tape::<f64>::new();
    let mut d = Dropout::new(0.25, 1).unwrap();
    let x = Tensor::<f64>::ones(&[10_000]).unwrap();
    let xv = tape.input(&x).unwrap();
    let y = d.forward(&mut tape, xv).unwrap();
    let vals = tape.value(y).unwrap().data();
    assert!(vals.iter().all(|&v| v == 0.0 || close(v, 4.0 / 3.0, 1e-15)));
    let kept = vals.iter().filter(|&&v| v > 0.0).count() as f64 / 10_000.0;
    assert!((kept - 0.75).abs() < 0.02, "{kept}");
    <Dropout as Module<f64>>::set_training(&mut d, false);
    assert_eq!(d.forward(&mut tape, xv).unwrap(), xv);
    assert!(Dropout::new(1.0, 1).is_err());

    // Errors.
    let mut tape = Tape::<f64>::new();
    let mut lin = Linear::new(&mut tape, 3, 2, &mut Rng::seed_from_u64(1)).unwrap();
    let xv = tape.input(&randn(&[2, 4], 1)).unwrap();
    assert!(matches!(
        lin.forward(&mut tape, xv),
        Err(StatError::DimensionMismatch { .. })
    ));
    assert!(Linear::new(&mut tape, 0, 2, &mut Rng::seed_from_u64(1)).is_err());
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// A convolution and its batch norm for images of 3 channels.
fn normed<T: Float>(tape: &mut Tape<T>, seed: u64) -> (Conv2dLayer, BatchNorm) {
    let mut rng = Rng::seed_from_u64(seed);
    let spec = Conv2d {
        padding: (1, 1),
        ..Conv2d::default()
    };
    let conv = Conv2dLayer::with_spec(tape, 3, 3, (3, 3), spec, false, &mut rng).unwrap();
    (conv, BatchNorm::new_2d(tape, 3).unwrap())
}

#[test]
fn an_activation_can_take_the_place_of_what_batch_norm_gave_it() {
    let x = randn(&[4, 3, 6, 7], 5);
    let all = [
        Activation::Relu,
        Activation::Relu6,
        Activation::Tanh,
        Activation::Sigmoid,
    ];
    for act in all {
        let run = |own: bool| {
            let mut tape = Tape::<f64>::new();
            let (mut conv, mut norm) = normed(&mut tape, 2);
            let xv = tape.input(&x).unwrap();
            let y = conv.forward(&mut tape, xv).unwrap();
            let y = norm.forward(&mut tape, y).unwrap();
            let mut act = act;
            let y = if own {
                act.forward_own(&mut tape, y).unwrap()
            } else {
                act.forward(&mut tape, y).unwrap()
            };
            let held = tape.memory();
            let l = probe(&mut tape, y);
            tape.backward(l).unwrap();
            let values = tape.value(y).unwrap().data().to_vec();
            let grads = tape.params().map(|p| tape.grad(p).unwrap().to_vec());
            (values, grads.collect::<Vec<_>>(), held)
        };
        let (kept, own) = (run(false), run(true));
        assert_eq!((kept.0, kept.1), (own.0, own.1), "{act:?}");
        // One of the values that lie on the tape is gone: of the image, what
        // the convolution and the norm made of it, and the activation's.
        assert_eq!(kept.2 - own.2, x.numel() * size_of::<f64>(), "{act:?}");
    }
}

#[test]
fn a_network_can_answer_in_the_room_of_a_few_of_its_steps() {
    let x = Tensor::<f32>::randn(&[2, 3, 16, 16], &mut Rng::seed_from_u64(6)).unwrap();
    let mut tape = Tape::<f32>::new();
    let mut net: Vec<_> = (0..12).map(|i| normed(&mut tape, i)).collect();
    for (_, norm) in &mut net {
        <BatchNorm as Module<f32>>::set_training(norm, false);
    }
    let all: usize = {
        let of = |p: Var| tape.value(p).unwrap().numel();
        tape.params().map(of).sum()
    };
    let mut answer = |tape: &mut Tape<f32>, keep: bool| {
        tape.reset();
        let mut y = tape.input(&x).unwrap();
        for (conv, norm) in &mut net {
            y = conv.forward(tape, y).unwrap();
            y = norm.forward(tape, y).unwrap();
            if keep {
                y = tape.keep(y).unwrap();
            }
        }
        tape.value(y).unwrap().data().to_vec()
    };
    let few = answer(&mut tape, true);
    let of_values = tape.memory() - all * size_of::<f32>();
    assert_eq!(of_values, 3 * x.numel() * size_of::<f32>());
    assert_eq!(few, answer(&mut tape, false));
    assert_eq!(tape.len(), 12 * 3 + 1 + 12 * 2);

    // As much does when there is a limit, and a parameter stays where it is.
    tape.set_memory_budget(Some(of_values + all * size_of::<f32>()));
    tape.reset();
    tape.trim();
    assert_eq!(few, answer(&mut tape, true));
    let p = tape.params().next().unwrap();
    assert_eq!(tape.keep(p).unwrap(), p);
    assert_eq!(tape.len(), 12 * 3);
    // What another value has taken the place of is not there to keep.
    let y = tape.input(&x).unwrap();
    let y = net[0].1.forward(&mut tape, y).unwrap();
    let z = Activation::Relu.forward_own(&mut tape, y).unwrap();
    assert!(tape.keep(y).is_err());
    assert!(tape.keep(z).is_ok());
    assert!(tape.keep(z).is_err());
}

#[test]
fn losses_match_closed_forms_and_differentiate() {
    let n = 6;
    let xs = randn(&[n], 41);
    let ys = randn(&[n], 42);
    let x = xs.data().to_vec();
    let y = ys.data().to_vec();
    let bits: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let signs: Vec<f64> = (0..n)
        .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let probs: Vec<f64> = x.iter().map(|&v| sigmoid(v)).collect();
    let pos: Vec<f64> = x.iter().map(|&v| v.abs() + 0.3).collect();
    let mean = |f: &dyn Fn(usize) -> f64| (0..n).map(f).sum::<f64>() / n as f64;
    let mut tape = Tape::<f64>::new();
    let a = tape.param(xs.clone()).unwrap();
    let b = tape.param(ys.clone()).unwrap();
    type L = Box<dyn Fn(&mut Tape<f64>, Var, Var) -> Var>;
    let inp = |t: &mut Tape<f64>, v: &[f64]| t.input_slice(&[v.len()], v).unwrap();
    let cases: Vec<(&str, f64, L)> = vec![
        (
            "mse",
            mean(&|i| (x[i] - y[i]).powi(2)),
            Box::new(|t, a, b| loss::mse(t, a, b).unwrap()),
        ),
        (
            "l1",
            mean(&|i| (x[i] - y[i]).abs()),
            Box::new(|t, a, b| loss::l1(t, a, b).unwrap()),
        ),
        (
            "huber",
            mean(&|i| {
                let d = (x[i] - y[i]).abs();
                if d < 0.7 {
                    0.5 * d * d
                } else {
                    0.7 * (d - 0.35)
                }
            }),
            Box::new(|t, a, b| loss::huber(t, a, b, 0.7).unwrap()),
        ),
        (
            "smooth_l1",
            mean(&|i| {
                let d = (x[i] - y[i]).abs();
                if d < 0.7 {
                    0.5 * d * d / 0.7
                } else {
                    d - 0.35
                }
            }),
            Box::new(|t, a, b| loss::smooth_l1(t, a, b, 0.7).unwrap()),
        ),
        (
            "bce_with_logits",
            mean(&|i| softplus(x[i]) - x[i] * bits[i]),
            Box::new({
                let bits = bits.clone();
                move |t, a, _| {
                    let yv = inp(t, &bits);
                    loss::bce_with_logits(t, a, yv).unwrap()
                }
            }),
        ),
        (
            "bce",
            mean(&|i| -(bits[i] * probs[i].ln() + (1.0 - bits[i]) * (1.0 - probs[i]).ln())),
            Box::new({
                let bits = bits.clone();
                move |t, a, _| {
                    let p = t.sigmoid(a).unwrap();
                    let yv = inp(t, &bits);
                    loss::bce(t, p, yv).unwrap()
                }
            }),
        ),
        (
            "poisson_nll",
            mean(&|i| x[i].exp() - pos[i] * x[i]),
            Box::new({
                let pos = pos.clone();
                move |t, a, _| {
                    let yv = inp(t, &pos);
                    loss::poisson_nll(t, a, yv).unwrap()
                }
            }),
        ),
        (
            "gaussian_nll",
            mean(&|i| 0.5 * (pos[i].ln() + (y[i] - x[i]).powi(2) / pos[i])),
            Box::new({
                let pos = pos.clone();
                move |t, a, b| {
                    let v = inp(t, &pos);
                    loss::gaussian_nll(t, a, v, b, 1e-6).unwrap()
                }
            }),
        ),
        (
            "hinge",
            mean(&|i| (1.0 - signs[i] * x[i]).max(0.0)),
            Box::new({
                let signs = signs.clone();
                move |t, a, _| {
                    let yv = inp(t, &signs);
                    loss::hinge(t, a, yv).unwrap()
                }
            }),
        ),
        (
            "focal",
            mean(&|i| {
                let p = probs[i];
                let ce = softplus(x[i]) - x[i] * bits[i];
                let pt = p * bits[i] + (1.0 - p) * (1.0 - bits[i]);
                let at = 0.25 * bits[i] + 0.75 * (1.0 - bits[i]);
                at * ce * (1.0 - pt).powi(2)
            }),
            Box::new({
                let bits = bits.clone();
                move |t, a, _| {
                    let yv = inp(t, &bits);
                    loss::focal(t, a, yv, 0.25, 2.0).unwrap()
                }
            }),
        ),
        (
            "margin_ranking",
            mean(&|i| (-signs[i] * (x[i] - y[i]) + 0.1).max(0.0)),
            Box::new({
                let signs = signs.clone();
                move |t, a, b| {
                    let yv = inp(t, &signs);
                    loss::margin_ranking(t, a, b, yv, 0.1).unwrap()
                }
            }),
        ),
        (
            "dice",
            {
                let inter: f64 = (0..n).map(|i| probs[i] * bits[i]).sum();
                1.0 - (2.0 * inter + 1.0)
                    / (probs.iter().sum::<f64>() + bits.iter().sum::<f64>() + 1.0)
            },
            Box::new({
                let bits = bits.clone();
                move |t, a, _| {
                    let p = t.sigmoid(a).unwrap();
                    let yv = inp(t, &bits);
                    loss::dice(t, p, yv, 1.0).unwrap()
                }
            }),
        ),
    ];
    for (name, want, f) in &cases {
        tape.reset();
        let l = f(&mut tape, a, b);
        let got = tape.value(l).unwrap().item().unwrap();
        assert!(close(got, *want, 1e-14), "{name}: {got} vs {want}");
        check_grads(name, &mut tape, &mut |t| f(t, a, b));
    }

    // Classification losses on [3, 4] logits.
    let logits = randn(&[3, 4], 43);
    let targets = [2, 0, 3];
    let mut tape = Tape::<f64>::new();
    let z = tape.param(logits.clone()).unwrap();
    let lsm: Vec<Vec<f64>> = logits
        .data()
        .chunks(4)
        .map(|r| {
            let m = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let s: f64 = r.iter().map(|v| (v - m).exp()).sum();
            r.iter().map(|v| v - m - s.ln()).collect()
        })
        .collect();
    let ce = |eps: f64| -> f64 {
        (0..3)
            .map(|i| {
                (0..4)
                    .map(|c| {
                        let w = if c == targets[i] {
                            1.0 - eps + eps / 4.0
                        } else {
                            eps / 4.0
                        };
                        -w * lsm[i][c]
                    })
                    .sum::<f64>()
            })
            .sum::<f64>()
            / 3.0
    };
    for eps in [0.0, 0.1] {
        tape.reset();
        let l = loss::cross_entropy(&mut tape, z, &targets, eps).unwrap();
        assert!(close(
            tape.value(l).unwrap().item().unwrap(),
            ce(eps),
            1e-14
        ));
        check_grads("cross_entropy", &mut tape, &mut |t| {
            loss::cross_entropy(t, z, &targets, eps).unwrap()
        });
    }
    tape.reset();
    let lp = tape.log_softmax(z, 1).unwrap();
    let l = loss::nll(&mut tape, lp, &targets).unwrap();
    assert!(close(
        tape.value(l).unwrap().item().unwrap(),
        ce(0.0),
        1e-14
    ));
    // KL(p ‖ q) with p a fixed distribution (one zero entry).
    let p: [f64; 12] = [0.5, 0.0, 0.25, 0.25, 0.1, 0.2, 0.3, 0.4, 1.0, 0.0, 0.0, 0.0];
    let kl: f64 = (0..12)
        .filter(|&i| p[i] > 0.0)
        .map(|i| p[i] * (p[i].ln() - lsm[i / 4][i % 4]))
        .sum::<f64>()
        / 3.0;
    tape.reset();
    let lp = tape.log_softmax(z, 1).unwrap();
    let pv = tape.input_slice(&[3, 4], &p).unwrap();
    let l = loss::kl_div(&mut tape, lp, pv).unwrap();
    assert!(close(tape.value(l).unwrap().item().unwrap(), kl, 1e-14));
    check_grads("kl_div", &mut tape, &mut |t| {
        let lp = t.log_softmax(z, 1).unwrap();
        let pv = t.input_slice(&[3, 4], &p).unwrap();
        loss::kl_div(t, lp, pv).unwrap()
    });

    // Embedding losses on [3, 4] rows.
    let (ra, rp, rn) = (randn(&[3, 4], 44), randn(&[3, 4], 45), randn(&[3, 4], 46));
    let dist = |u: &[f64], v: &[f64]| {
        u.iter()
            .zip(v)
            .map(|(a, b)| (a - b + 1e-6).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let trip: f64 = (0..3)
        .map(|i| {
            let s = i * 4..i * 4 + 4;
            (dist(&ra.data()[s.clone()], &rp.data()[s.clone()])
                - dist(&ra.data()[s.clone()], &rn.data()[s])
                + 1.0)
                .max(0.0)
        })
        .sum::<f64>()
        / 3.0;
    let lab = [1i8, -1, -1];
    let cosl: f64 = (0..3)
        .map(|i| {
            let (u, v) = (&ra.data()[i * 4..i * 4 + 4], &rp.data()[i * 4..i * 4 + 4]);
            let dot: f64 = u.iter().zip(v).map(|(a, b)| a * b).sum();
            let c = dot
                / ((u.iter().map(|a| a * a).sum::<f64>() + 1e-12)
                    * (v.iter().map(|a| a * a).sum::<f64>() + 1e-12))
                    .sqrt();
            if lab[i] == 1 {
                1.0 - c
            } else {
                (c + 0.2).max(0.0)
            }
        })
        .sum::<f64>()
        / 3.0;
    let mut tape = Tape::<f64>::new();
    let (va, vp, vn) = (
        tape.param(ra).unwrap(),
        tape.param(rp).unwrap(),
        tape.param(rn).unwrap(),
    );
    let l = loss::triplet(&mut tape, va, vp, vn, 1.0).unwrap();
    assert!(close(tape.value(l).unwrap().item().unwrap(), trip, 1e-14));
    tape.reset();
    let l = loss::cosine_embedding(&mut tape, va, vp, &lab, -0.2).unwrap();
    assert!(close(tape.value(l).unwrap().item().unwrap(), cosl, 1e-14));
    check_grads("triplet+cosine", &mut tape, &mut |t| {
        let a = loss::triplet(t, va, vp, vn, 1.0).unwrap();
        let b = loss::cosine_embedding(t, va, vp, &lab, -0.2).unwrap();
        t.add(a, b).unwrap()
    });

    // Errors.
    let mut tape = Tape::<f64>::new();
    let a = tape.input(&randn(&[3], 1)).unwrap();
    let b = tape.input(&randn(&[4], 1)).unwrap();
    assert!(loss::mse(&mut tape, a, b).is_err());
    assert!(loss::huber(&mut tape, a, a, 0.0).is_err());
    let z = tape.input(&randn(&[2, 3], 1)).unwrap();
    assert!(loss::cross_entropy(&mut tape, z, &[0, 3], 0.0).is_err());
    assert!(loss::cross_entropy(&mut tape, z, &[0, 1], 1.5).is_err());
    assert!(loss::cosine_embedding(&mut tape, z, z, &[1, 0], 0.0).is_err());
}

#[test]
fn checkpoints_round_trip_and_reject_damage() {
    let build = |seed: u64| {
        let mut rng = Rng::seed_from_u64(seed);
        let mut tape = Tape::<f32>::new();
        let net: Sequential<f32> = Sequential::new()
            .add(Linear::new(&mut tape, 4, 8, &mut rng).unwrap())
            .add(Activation::Relu)
            .add(Linear::new(&mut tape, 8, 3, &mut rng).unwrap());
        (tape, net)
    };
    let (src, _) = build(1);
    let mut bytes = Vec::new();
    checkpoint::save(&src, &mut bytes).unwrap();
    let (mut dst, _) = build(2);
    checkpoint::load(&mut dst, &mut bytes.as_slice()).unwrap();
    for (p, q) in src.params().zip(dst.params()) {
        assert_eq!(src.value(p).unwrap().data(), dst.value(q).unwrap().data());
    }
    let fresh = || build(3).0;
    // Truncated, foreign, wrong count, wrong shape, NaN, other width.
    assert!(checkpoint::load(&mut fresh(), &mut &bytes[..bytes.len() - 1]).is_err());
    let mut bad = bytes.clone();
    bad[0] = b'X';
    assert!(checkpoint::load(&mut fresh(), &mut bad.as_slice()).is_err());
    let mut bad = bytes.clone();
    bad[9] = 9;
    assert!(checkpoint::load(&mut fresh(), &mut bad.as_slice()).is_err());
    let mut bad = bytes.clone();
    bad[18] = 5; // first dimension of the first weight
    assert!(checkpoint::load(&mut fresh(), &mut bad.as_slice()).is_err());
    let mut bad = bytes.clone();
    bad[18] = u8::MAX; // a huge dimension is rejected, never allocated
    bad[25] = u8::MAX;
    assert!(checkpoint::load(&mut fresh(), &mut bad.as_slice()).is_err());
    let mut bad = bytes.clone();
    let at = 8 + 1 + 8 + 1 + 16;
    bad[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(
        checkpoint::load(&mut fresh(), &mut bad.as_slice()),
        Err(StatError::NaNInput)
    );
    let mut t64 = Tape::<f64>::new();
    let _ = Linear::new(&mut t64, 4, 8, &mut Rng::seed_from_u64(1)).unwrap();
    assert!(checkpoint::load(&mut t64, &mut bytes.as_slice()).is_err());
    assert!(checkpoint::load(&mut fresh(), &mut &[][..]).is_err());
}

#[test]
fn mlp_trains_on_100k_rows() {
    // 120 000 rows of 8 features; the class is a nonlinear function of them.
    let (n, d) = (120_000, 8);
    let mut rng = Rng::seed_from_u64(2026);
    let x = Tensor::<f32>::randn(&[n, d], &mut rng).unwrap();
    let y: Vec<usize> = x
        .data()
        .chunks(d)
        .map(|r| usize::from(r[0] * r[0] + r[1] * r[1] + 0.5 * r[2] * r[3] > 1.3))
        .collect();
    let train = 100_000;
    let mut tape = Tape::<f32>::new();
    let mut net = Sequential::new()
        .add(Linear::new(&mut tape, d, 64, &mut rng).unwrap())
        .add(Activation::Relu)
        .add(Linear::new(&mut tape, 64, 64, &mut rng).unwrap())
        .add(Activation::Relu)
        .add(Linear::new(&mut tape, 64, 2, &mut rng).unwrap());
    let mut opt = Optimizer::adam(3e-3);
    let mut targets = Vec::with_capacity(256);
    let epochs = 4;
    for epoch in 0..epochs {
        opt.set_lr(schedule::cosine(3e-3, 1e-4, epochs, epoch));
        let order = ferrostat::nn::shuffled(train, &mut rng);
        for batch in order.chunks(256) {
            tape.reset();
            targets.clear();
            targets.extend(batch.iter().map(|&i| y[i]));
            let xb = tape.input_rows(&x, batch).unwrap();
            let logits = net.forward(&mut tape, xb).unwrap();
            let l = tape.cross_entropy(logits, &targets).unwrap();
            tape.zero_grad();
            tape.backward(l).unwrap();
            opt.step(&mut tape).unwrap();
        }
    }
    let test: Vec<usize> = (train..n).collect();
    tape.reset();
    let xb = tape.input_rows(&x, &test).unwrap();
    let logits = net.forward(&mut tape, xb).unwrap();
    let p = tape.value(logits).unwrap().data();
    let correct = p
        .chunks(2)
        .zip(&y[train..])
        .filter(|(r, &t)| usize::from(r[1] > r[0]) == t)
        .count();
    let acc = correct as f64 / (n - train) as f64;
    assert!(acc > 0.97, "held-out accuracy {acc}");
}

#[test]
fn lstm_learns_a_sequence_task() {
    // Is the running sum of the sequence positive at the end?
    let (n, t) = (4096, 12);
    let mut rng = Rng::seed_from_u64(5);
    let x = Tensor::<f32>::randn(&[n, t, 1], &mut rng).unwrap();
    let y: Vec<usize> = x
        .data()
        .chunks(t)
        .map(|s| usize::from(s.iter().sum::<f32>() > 0.0))
        .collect();
    let mut tape = Tape::<f32>::new();
    let mut lstm = Recurrent::new(&mut tape, Cell::Lstm, 1, 16, 1, &mut rng).unwrap();
    let mut head = Linear::new(&mut tape, 16, 2, &mut rng).unwrap();
    let mut opt = Optimizer::adam(1e-2);
    let mut tb = Vec::new();
    for _ in 0..6 {
        let order = ferrostat::nn::shuffled(n, &mut rng);
        for batch in order.chunks(128) {
            tape.reset();
            tb.clear();
            tb.extend(batch.iter().map(|&i| y[i]));
            let xb = tape.input_rows(&x, batch).unwrap();
            let (_, h, _) = lstm.forward_full(&mut tape, xb).unwrap();
            let z = head.forward(&mut tape, h).unwrap();
            let l = tape.cross_entropy(z, &tb).unwrap();
            tape.zero_grad();
            tape.backward(l).unwrap();
            opt.step(&mut tape).unwrap();
        }
    }
    let xt = Tensor::<f32>::randn(&[1000, t, 1], &mut rng).unwrap();
    let yt: Vec<usize> = xt
        .data()
        .chunks(t)
        .map(|s| usize::from(s.iter().sum::<f32>() > 0.0))
        .collect();
    tape.reset();
    let xv = tape.input(&xt).unwrap();
    let (_, h, _) = lstm.forward_full(&mut tape, xv).unwrap();
    let z = head.forward(&mut tape, h).unwrap();
    let p = tape.value(z).unwrap().data();
    let acc = p
        .chunks(2)
        .zip(&yt)
        .filter(|(r, &c)| usize::from(r[1] > r[0]) == c)
        .count() as f64
        / 1000.0;
    assert!(acc > 0.93, "accuracy {acc}");
}

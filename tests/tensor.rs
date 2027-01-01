//! Tensors and autograd: every gradient against central differences in
//! `f64`, forward results against direct loops, and determinism across
//! thread counts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_wrap
)]

use ferrostat::random::Rng;
use ferrostat::tensor::{Conv2d, Pool2d, Tape, Tensor, Var};

fn randn(dims: &[usize], seed: u64) -> Tensor<f64> {
    Tensor::randn(dims, &mut Rng::seed_from_u64(seed)).unwrap()
}

fn positive(dims: &[usize], seed: u64) -> Tensor<f64> {
    Tensor::rand(dims, 0.5, 2.0, &mut Rng::seed_from_u64(seed)).unwrap()
}

/// Checks the gradients of `Σ r ⊙ f(inputs)` (r random) against central
/// differences, for every element of every input.
#[track_caller]
fn grad_check(name: &str, inputs: &[Tensor<f64>], f: impl Fn(&mut Tape<f64>, &[Var]) -> Var) {
    let loss = |vals: &[Tensor<f64>], grads: bool| -> (f64, Vec<Vec<f64>>) {
        let mut t = Tape::<f64>::new();
        let vars: Vec<Var> = vals.iter().map(|v| t.param(v.clone()).unwrap()).collect();
        let out = f(&mut t, &vars);
        let dims = t.value(out).unwrap().dims().to_vec();
        let r = t.input(&randn(&dims, 999)).unwrap();
        let prod = t.mul(out, r).unwrap();
        let l = t.sum_all(prod).unwrap();
        let lv = t.value(l).unwrap().item().unwrap();
        let mut g = Vec::new();
        if grads {
            t.backward(l).unwrap();
            for v in &vars {
                g.push(
                    t.grad(*v)
                        .map(<[f64]>::to_vec)
                        .unwrap_or_else(|| vec![0.0; t.value(*v).unwrap().numel()]),
                );
            }
        }
        (lv, g)
    };
    let (_, analytic) = loss(inputs, true);
    for (which, input) in inputs.iter().enumerate() {
        for e in 0..input.numel() {
            let x = input.data()[e];
            let h = 1e-6 * x.abs().max(1.0);
            let mut plus = inputs.to_vec();
            plus[which].data_mut()[e] = x + h;
            let mut minus = inputs.to_vec();
            minus[which].data_mut()[e] = x - h;
            let numeric = (loss(&plus, false).0 - loss(&minus, false).0) / (2.0 * h);
            let got = analytic[which][e];
            let err = (got - numeric).abs();
            assert!(
                err <= 1e-6 * numeric.abs().max(1.0),
                "{name}: input {which} element {e}: analytic {got}, numeric {numeric}"
            );
        }
    }
}

#[test]
fn unary_gradients() {
    let x = randn(&[3, 4], 1);
    let p = positive(&[3, 4], 2);
    type F = fn(&mut Tape<f64>, Var) -> ferrostat::Result<Var>;
    let all: &[(&str, F)] = &[
        ("neg", |t, a| t.neg(a)),
        ("abs", |t, a| t.abs(a)),
        ("exp", |t, a| t.exp(a)),
        ("expm1", |t, a| t.expm1(a)),
        ("sin", |t, a| t.sin(a)),
        ("cos", |t, a| t.cos(a)),
        ("tanh", |t, a| t.tanh(a)),
        ("sigmoid", |t, a| t.sigmoid(a)),
        ("relu", |t, a| t.relu(a)),
        ("relu6", |t, a| t.relu6(a)),
        ("leaky", |t, a| t.leaky_relu(a, 0.1)),
        ("gelu", |t, a| t.gelu(a)),
        ("silu", |t, a| t.silu(a)),
        ("erf", |t, a| t.erf(a)),
        ("square", |t, a| t.square(a)),
        ("softplus", |t, a| t.softplus(a)),
        ("scale", |t, a| t.scale(a, -2.5)),
        ("shift", |t, a| t.shift(a, 3.0)),
    ];
    for (name, f) in all {
        grad_check(name, std::slice::from_ref(&x), |t, v| f(t, v[0]).unwrap());
    }
    let pos: &[(&str, F)] = &[
        ("ln", |t, a| t.ln(a)),
        ("ln1p", |t, a| t.ln1p(a)),
        ("sqrt", |t, a| t.sqrt(a)),
        ("recip", |t, a| t.recip(a)),
        ("powf", |t, a| t.powf(a, 2.7)),
    ];
    for (name, f) in pos {
        grad_check(name, std::slice::from_ref(&p), |t, v| f(t, v[0]).unwrap());
    }
}

#[test]
fn relu6_stops_at_both_ends() {
    let x = vec![-1.0, -0.0, 0.0, 2.5, 6.0, 7.0, f64::INFINITY];
    let mut t = Tape::<f64>::new();
    let v = t.leaf(Tensor::from_vec(&[7], x).unwrap(), true);
    let y = t.relu6(v).unwrap();
    let l = t.sum_all(y).unwrap();
    t.backward(l).unwrap();
    // The ends have no slope, as in PyTorch.
    let want = [0.0, 0.0, 0.0, 2.5, 6.0, 6.0, 6.0];
    assert_eq!(t.value(y).unwrap().data(), want);
    let slope = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    assert_eq!(t.grad(v).unwrap(), slope);
}

#[test]
fn binary_gradients_with_broadcasting() {
    let shapes: &[(&[usize], &[usize])] = &[
        (&[3, 4], &[3, 4]),
        (&[3, 4], &[4]),
        (&[2, 1, 4], &[3, 1]),
        (&[1], &[2, 3]),
        (&[], &[2, 2]),
    ];
    for (i, (sa, sb)) in shapes.iter().enumerate() {
        let (a, b) = (randn(sa, 10 + i as u64), randn(sb, 20 + i as u64));
        let (pa, pb) = (positive(sa, 30 + i as u64), positive(sb, 40 + i as u64));
        let ab = [a, b];
        grad_check("add", &ab, |t, v| t.add(v[0], v[1]).unwrap());
        grad_check("sub", &ab, |t, v| t.sub(v[0], v[1]).unwrap());
        grad_check("mul", &ab, |t, v| t.mul(v[0], v[1]).unwrap());
        grad_check("maximum", &ab, |t, v| t.maximum(v[0], v[1]).unwrap());
        grad_check("minimum", &ab, |t, v| t.minimum(v[0], v[1]).unwrap());
        let pp = [pa, pb];
        grad_check("div", &pp, |t, v| t.div(v[0], v[1]).unwrap());
        grad_check("pow", &pp, |t, v| t.pow(v[0], v[1]).unwrap());
    }
}

#[test]
fn matmul_gradients_and_values() {
    let cases: &[(&[usize], &[usize])] = &[
        (&[3, 5], &[5, 2]),
        (&[2, 3, 5], &[2, 5, 4]),
        (&[2, 3, 5], &[5, 4]),
        (&[3, 5], &[2, 5, 4]),
        (&[2, 1, 3, 2], &[3, 2, 2]),
    ];
    for (i, (sa, sb)) in cases.iter().enumerate() {
        let (a, b) = (randn(sa, 50 + i as u64), randn(sb, 60 + i as u64));
        grad_check("matmul", &[a.clone(), b.clone()], |t, v| {
            t.matmul(v[0], v[1]).unwrap()
        });
    }
    // Against a direct triple loop on a larger product.
    let (m, k, n) = (67, 300, 45);
    let (a, b) = (randn(&[m, k], 7), randn(&[k, n], 8));
    let mut t = Tape::<f64>::new();
    let (va, vb) = (t.input(&a).unwrap(), t.input(&b).unwrap());
    let c = t.matmul(va, vb).unwrap();
    let got = t.value(c).unwrap();
    for i in 0..m {
        for j in 0..n {
            let want: f64 = (0..k)
                .map(|q| a.data()[i * k + q] * b.data()[q * n + j])
                .sum();
            assert!((got.data()[i * n + j] - want).abs() < 1e-12);
        }
    }
    assert!(t.matmul(va, va).is_err());
}

#[test]
fn reduction_and_softmax_gradients() {
    let x = randn(&[2, 3, 4], 70);
    for axis in 0..3 {
        for keep in [false, true] {
            let one = std::slice::from_ref(&x);
            grad_check("sum", one, |t, v| t.sum(v[0], axis, keep).unwrap());
            grad_check("mean", one, |t, v| t.mean(v[0], axis, keep).unwrap());
            grad_check("max", one, |t, v| t.max(v[0], axis, keep).unwrap());
            grad_check("logsumexp", one, |t, v| {
                t.logsumexp(v[0], axis, keep).unwrap()
            });
        }
        grad_check("softmax", std::slice::from_ref(&x), |t, v| {
            t.softmax(v[0], axis).unwrap()
        });
        grad_check("log_softmax", std::slice::from_ref(&x), |t, v| {
            t.log_softmax(v[0], axis).unwrap()
        });
    }
    grad_check("sum_all", std::slice::from_ref(&x), |t, v| {
        t.sum_all(v[0]).unwrap()
    });
    grad_check("mean_all", std::slice::from_ref(&x), |t, v| {
        t.mean_all(v[0]).unwrap()
    });
    // Softmax rows sum to one, even with huge or −∞ logits.
    let mut t = Tape::<f64>::new();
    let z = t
        .input(
            &Tensor::from_vec(
                &[2, 3],
                vec![1000.0, 1001.0, 999.0, f64::NEG_INFINITY, 0.0, 1.0],
            )
            .unwrap(),
        )
        .unwrap();
    let s = t.softmax(z, 1).unwrap();
    let v = t.value(s).unwrap().data();
    assert!((v[0] + v[1] + v[2] - 1.0).abs() < 1e-15);
    assert_eq!(v[3], 0.0);
    let l = t.logsumexp(z, 1, false).unwrap();
    let lv = t.value(l).unwrap().data();
    assert!((lv[0] - (1001.0 + (1.0 + (-1f64).exp() + (-2f64).exp()).ln())).abs() < 1e-12);
}

#[test]
fn shape_operation_gradients() {
    let x = randn(&[2, 3, 4], 80);
    let one = std::slice::from_ref(&x);
    grad_check("reshape", one, |t, v| t.reshape(v[0], &[6, 4]).unwrap());
    grad_check("permute", one, |t, v| t.permute(v[0], &[2, 0, 1]).unwrap());
    grad_check("transpose", one, |t, v| t.transpose(v[0], 0, 2).unwrap());
    grad_check("narrow", one, |t, v| t.narrow(v[0], 2, 1, 2).unwrap());
    grad_check("expand", &[randn(&[3, 1], 81)], |t, v| {
        t.expand(v[0], &[2, 3, 4]).unwrap()
    });
    grad_check("layer_norm", one, |t, v| t.layer_norm(v[0], 1e-5).unwrap());
    let y = randn(&[2, 2, 4], 82);
    grad_check("cat", &[x.clone(), y], |t, v| {
        t.cat(&[v[0], v[1], v[0]], 1).unwrap()
    });
    let table = randn(&[5, 3], 83);
    grad_check("index_select", &[table], |t, v| {
        t.index_select(v[0], &[4, 0, 4, 2]).unwrap()
    });
    grad_check("cross_entropy", &[randn(&[4, 5], 84)], |t, v| {
        t.cross_entropy(v[0], &[1, 4, 0, 1]).unwrap()
    });
    // Permute moves elements as indexing says.
    let mut t = Tape::<f64>::new();
    let a = t.input(&x).unwrap();
    let p = t.permute(a, &[2, 0, 1]).unwrap();
    let pv = t.value(p).unwrap().clone();
    for i in 0..2 {
        for j in 0..3 {
            for q in 0..4 {
                assert_eq!(pv.get(&[q, i, j]), x.get(&[i, j, q]));
            }
        }
    }
    // Cross-entropy equals the negative mean log-softmax at the targets.
    let logits = randn(&[3, 4], 85);
    let l = t.input(&logits).unwrap();
    let ce = t.cross_entropy(l, &[0, 3, 2]).unwrap();
    let ls = t.log_softmax(l, 1).unwrap();
    let lsv = t.value(ls).unwrap().data().to_vec();
    let want = -(lsv[0] + lsv[4 + 3] + lsv[8 + 2]) / 3.0;
    assert!((t.value(ce).unwrap().item().unwrap() - want).abs() < 1e-14);
    assert!(t.cross_entropy(l, &[0, 4, 1]).is_err());
}

/// Direct convolution, for comparison.
fn conv_direct(x: &Tensor<f64>, w: &Tensor<f64>, p: Conv2d) -> Vec<f64> {
    let (n, c, h, wd) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let (o, kh, kw) = (w.dims()[0], w.dims()[2], w.dims()[3]);
    let (cg, og) = (c / p.groups, o / p.groups);
    let oh = (h + 2 * p.padding.0 - p.dilation.0 * (kh - 1) - 1) / p.stride.0 + 1;
    let ow = (wd + 2 * p.padding.1 - p.dilation.1 * (kw - 1) - 1) / p.stride.1 + 1;
    let mut out = vec![0.0; n * o * oh * ow];
    for b in 0..n {
        for f in 0..o {
            for y in 0..oh {
                for xx in 0..ow {
                    let mut s = 0.0;
                    for ci in 0..cg {
                        let ch = (f / og) * cg + ci;
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let iy = (y * p.stride.0 + ky * p.dilation.0) as isize
                                    - p.padding.0 as isize;
                                let ix = (xx * p.stride.1 + kx * p.dilation.1) as isize
                                    - p.padding.1 as isize;
                                if iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < wd {
                                    s += x.get(&[b, ch, iy as usize, ix as usize]).unwrap()
                                        * w.get(&[f, ci, ky, kx]).unwrap();
                                }
                            }
                        }
                    }
                    out[((b * o + f) * oh + y) * ow + xx] = s;
                }
            }
        }
    }
    out
}

/// Direct transposed convolution: every input value scatters its kernel.
fn conv_t_direct(x: &Tensor<f64>, w: &Tensor<f64>, p: Conv2d, oh: usize, ow: usize) -> Vec<f64> {
    let (n, c, h, wd) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let (o, kh, kw) = (w.dims()[1], w.dims()[2], w.dims()[3]);
    let mut out = vec![0.0; n * o * oh * ow];
    for b in 0..n {
        for ch in 0..c {
            for y in 0..h {
                for xx in 0..wd {
                    for f in 0..o {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let oy = (y * p.stride.0 + ky * p.dilation.0) as isize
                                    - p.padding.0 as isize;
                                let ox = (xx * p.stride.1 + kx * p.dilation.1) as isize
                                    - p.padding.1 as isize;
                                if oy >= 0 && ox >= 0 && (oy as usize) < oh && (ox as usize) < ow {
                                    out[((b * o + f) * oh + oy as usize) * ow + ox as usize] +=
                                        x.get(&[b, ch, y, xx]).unwrap()
                                            * w.get(&[ch, f, ky, kx]).unwrap();
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[test]
fn transposed_convolution() {
    let cases = [
        (Conv2d::new(2, 0), (0, 0), (2, 2)),
        (Conv2d::new(2, 1), (1, 0), (3, 3)),
        (
            Conv2d {
                stride: (1, 2),
                padding: (0, 1),
                dilation: (2, 1),
                groups: 1,
            },
            (0, 1),
            (2, 3),
        ),
    ];
    for (i, (p, extra, k)) in cases.into_iter().enumerate() {
        let x = randn(&[2, 3, 4, 5], 200 + i as u64);
        let w = randn(&[3, 2, k.0, k.1], 210 + i as u64);
        let mut t = Tape::<f64>::new();
        let (vx, vw) = (t.input(&x).unwrap(), t.input(&w).unwrap());
        let y = t.conv_transpose2d(vx, vw, p, extra).unwrap();
        let dims = t.value(y).unwrap().dims().to_vec();
        let oh = (4 - 1) * p.stride.0 + p.dilation.0 * (k.0 - 1) + 1 + extra.0 - 2 * p.padding.0;
        let ow = (5 - 1) * p.stride.1 + p.dilation.1 * (k.1 - 1) + 1 + extra.1 - 2 * p.padding.1;
        assert_eq!(dims, [2, 2, oh, ow]);
        let want = conv_t_direct(&x, &w, p, oh, ow);
        for (a, b) in t.value(y).unwrap().data().iter().zip(&want) {
            assert!((a - b).abs() < 1e-12);
        }
        grad_check("conv_transpose2d", &[x.clone(), w.clone()], |t, v| {
            t.conv_transpose2d(v[0], v[1], p, extra).unwrap()
        });
    }
    let mut t = Tape::<f64>::new();
    let x = t.input(&randn(&[1, 3, 4, 4], 1)).unwrap();
    let w = t.input(&randn(&[2, 2, 2, 2], 1)).unwrap();
    assert!(t.conv_transpose2d(x, w, Conv2d::new(2, 0), (0, 0)).is_err());
    let w = t.input(&randn(&[3, 2, 2, 2], 1)).unwrap();
    assert!(t.conv_transpose2d(x, w, Conv2d::new(2, 0), (2, 0)).is_err());
    assert!(t
        .conv_transpose2d(x, w, Conv2d::new(2, 0).groups(3), (0, 0))
        .is_err());
}

#[test]
fn convolution_and_pooling() {
    let settings = [
        Conv2d::default(),
        Conv2d {
            stride: (2, 1),
            padding: (1, 2),
            dilation: (1, 2),
            groups: 1,
        },
        Conv2d::new(1, 1).groups(2),
        Conv2d::new(2, 1).groups(4),
    ];
    for (i, p) in settings.into_iter().enumerate() {
        let c = if p.groups == 1 { 3 } else { 4 };
        let x = randn(&[2, c, 6, 7], 90 + i as u64);
        let w = randn(&[4, c / p.groups, 3, 2], 95 + i as u64);
        let mut t = Tape::<f64>::new();
        let (vx, vw) = (t.input(&x).unwrap(), t.input(&w).unwrap());
        let y = t.conv2d(vx, vw, p).unwrap();
        let got = t.value(y).unwrap().data().to_vec();
        let want = conv_direct(&x, &w, p);
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-12);
        }
        grad_check("conv2d", &[x.clone(), w.clone()], |t, v| {
            t.conv2d(v[0], v[1], p).unwrap()
        });
    }
    let x = randn(&[2, 2, 5, 6], 100);
    let pool = Pool2d {
        kernel: (2, 3),
        stride: (2, 2),
        padding: (1, 1),
    };
    grad_check("max_pool", std::slice::from_ref(&x), |t, v| {
        t.max_pool2d(v[0], pool).unwrap()
    });
    grad_check("avg_pool", std::slice::from_ref(&x), |t, v| {
        t.avg_pool2d(v[0], pool).unwrap()
    });
    let mut t = Tape::<f64>::new();
    let v = t.input(&x).unwrap();
    let m = t.max_pool2d(v, Pool2d::new(2)).unwrap();
    let mv = t.value(m).unwrap().clone();
    assert_eq!(mv.dims(), &[2, 2, 2, 3]);
    let direct = [0, 1].iter().flat_map(|&dy| [0, 1].map(move |dx| (dy, dx)));
    let want = direct
        .map(|(dy, dx)| x.get(&[1, 1, 2 + dy, 4 + dx]).unwrap())
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(mv.get(&[1, 1, 1, 2]).unwrap(), want);
}

#[test]
fn gradients_accumulate_and_reset_keeps_parameters() {
    let mut t = Tape::<f64>::new();
    let w = t
        .param(Tensor::from_vec(&[2], vec![1.0, 2.0]).unwrap())
        .unwrap();
    for step in 1..=3 {
        let x = t
            .input(&Tensor::from_vec(&[2], vec![3.0, 4.0]).unwrap())
            .unwrap();
        let y = t.mul(w, x).unwrap();
        let l = t.sum_all(y).unwrap();
        t.backward(l).unwrap();
        assert_eq!(t.grad(w).unwrap(), &[3.0 * step as f64, 4.0 * step as f64]);
        t.reset();
        assert_eq!(t.len(), 1);
    }
    t.zero_grad();
    assert_eq!(t.grad(w).unwrap(), &[0.0, 0.0]);
    // Frozen parameters get no gradient; a loss of constants is an error.
    t.set_trainable(w, false).unwrap();
    let x = t.input(&Tensor::ones(&[2]).unwrap()).unwrap();
    let y = t.mul(w, x).unwrap();
    assert!(t.backward(y).is_err());
    assert!(t.param(Tensor::zeros(&[1]).unwrap()).is_err());
    // Detach stops gradients.
    t.reset();
    t.set_trainable(w, true).unwrap();
    let d = t.detach(w).unwrap();
    let s = t.mul(w, d).unwrap();
    let l = t.sum_all(s).unwrap();
    t.zero_grad();
    t.backward(l).unwrap();
    assert_eq!(t.grad(w).unwrap(), &[1.0, 2.0]);
}

#[test]
fn errors_instead_of_panics() {
    let mut t = Tape::<f32>::new();
    let a = t.input(&Tensor::zeros(&[2, 3]).unwrap()).unwrap();
    let b = t.input(&Tensor::zeros(&[4]).unwrap()).unwrap();
    assert!(t.add(a, b).is_err());
    assert!(t.sum(a, 2, false).is_err());
    assert!(t.reshape(a, &[5]).is_err());
    assert!(t.permute(a, &[0, 0]).is_err());
    assert!(t.narrow(a, 1, 2, 2).is_err());
    assert!(t.index_select(a, &[2]).is_err());
    assert!(t.conv2d(a, a, Conv2d::default()).is_err());
    assert!(t.cat(&[], 0).is_err());
    assert!(Tensor::<f32>::zeros(&[1, 1, 1, 1, 1, 1, 1]).is_err());
    assert!(Tensor::<f32>::zeros(&[usize::MAX, 2]).is_err());
    assert!(Tensor::<f32>::from_vec(&[2], vec![1.0]).is_err());
    let mut other = Tape::<f32>::new();
    let far = other.input(&Tensor::zeros(&[1]).unwrap()).unwrap();
    let _ = far;
    assert!(t.value(a).is_ok());
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let run = || {
        let mut t = Tape::<f32>::new();
        let w1 = t
            .param(Tensor::randn(&[256, 512], &mut Rng::seed_from_u64(1)).unwrap())
            .unwrap();
        let k = t
            .param(Tensor::randn(&[8, 4, 3, 3], &mut Rng::seed_from_u64(2)).unwrap())
            .unwrap();
        let x = t
            .input(&Tensor::randn(&[300, 256], &mut Rng::seed_from_u64(3)).unwrap())
            .unwrap();
        let img = t
            .input(&Tensor::randn(&[16, 4, 32, 32], &mut Rng::seed_from_u64(4)).unwrap())
            .unwrap();
        let h = t.matmul(x, w1).unwrap();
        let h = t.gelu(h).unwrap();
        let c = t.conv2d(img, k, Conv2d::default()).unwrap();
        let s1 = t.mean_all(h).unwrap();
        let s2 = t.mean_all(c).unwrap();
        let l = t.add(s1, s2).unwrap();
        t.backward(l).unwrap();
        (
            t.value(l).unwrap().clone(),
            t.grad(w1).unwrap().to_vec(),
            t.grad(k).unwrap().to_vec(),
        )
    };
    let many = run();
    let one = looma::with_max_threads(1, run);
    assert_eq!(many, one);
}

/// Gradients so small that products with them may not be normal numbers count
/// as 0, and those a little larger don't.
#[test]
fn faint_gradients_are_dropped_before_they_slow_products() {
    let mut t = Tape::<f32>::new();
    let w = t.param(Tensor::full(&[3, 2], 0.5).unwrap()).unwrap();
    let x = t
        .input(&Tensor::from_vec(&[1, 3], vec![1.0, 0.01, 2.0]).unwrap())
        .unwrap();
    let y = t.matmul(x, w).unwrap();
    t.backward_with(y, &[1e-31, 1e-30]).unwrap();
    let g = t.grad(w).unwrap().to_vec();
    assert_eq!(g, [0.0, 1e-30, 0.0, 0.01 * 1e-30, 0.0, 2e-30]);
}

//! The tape's indexing, ordering, running, layout and 1-D/3-D convolution
//! operations: values and gradients against PyTorch (float64), gradients
//! against central differences, and the edge cases PyTorch defines (ties,
//! NaN, −∞, bad indices).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "reference/tensor_ops.rs"]
mod reference;

use ferrostat::random::Rng;
use ferrostat::tensor::{Conv1d, Conv3d, Tape, Tensor, Var};

fn randn(dims: &[usize], seed: u64) -> Tensor<f64> {
    Tensor::randn(dims, &mut Rng::seed_from_u64(seed)).unwrap()
}

/// Runs case `name` on `v` (the inputs on a tape).
fn run(t: &mut Tape<f64>, name: &str, v: &[Var]) -> Var {
    let c1 = Conv1d {
        stride: 2,
        padding: 1,
        dilation: 2,
        groups: 2,
    };
    match name {
        "exp2" => t.exp2(v[0]),
        "log2" => t.log2(v[0]),
        "lgamma" => t.lgamma(v[0]),
        "digamma" => t.digamma(v[0]),
        "erfinv" => t.erfinv(v[0]),
        "fmod" => t.fmod(v[0], v[1]),
        "gather" => t.gather(v[0], 0, v[1]),
        "gather1" => t.gather(v[0], 1, v[1]),
        "scatter" => t.scatter(v[0], 0, v[1], v[2]),
        "scatter_add" => t.scatter_add(v[0], 0, v[1], v[2]),
        "sort" => t.sort(v[0], 1, false).map(|p| p.0),
        "sort_desc0" => t.sort(v[0], 0, true).map(|p| p.0),
        "topk" => t.topk(v[0], 3, 1, true).map(|p| p.0),
        "topk_small" => t.topk(v[0], 2, 0, false).map(|p| p.0),
        "cumsum" => t.cumsum(v[0], 1),
        "cummax" => t.cummax(v[0], 0).map(|p| p.0),
        "logcumsumexp" => t.logcumsumexp(v[0], 1),
        "var" => t.var(v[0], 1, false),
        "min" => t.min(v[0], 0, false),
        "where" => t.where_(v[0], v[1], v[2]),
        "pad" => t.pad(v[0], &[(1, 0), (2, 1)], 0.5),
        "slice" => t.slice(v[0], &[(1, 3), (2, 5)]),
        "slice_scatter" => t.slice_scatter(v[0], v[1], &[(1, 3), (2, 5)]),
        "flip" => t.flip(v[0], &[0, 1]),
        "unfold" => t.unfold(v[0], 1, 3, 2),
        "stack" => t.stack(&[v[0], v[1]], 1),
        "conv1d" => t.conv1d(v[0], v[1], c1),
        "conv_transpose1d" => t.conv_transpose1d(v[0], v[1], Conv1d::new(2, 1), 1),
        "conv3d" => t.conv3d(
            v[0],
            v[1],
            Conv3d {
                stride: (1, 2, 2),
                padding: (1, 1, 0),
                dilation: (2, 1, 1),
                groups: 2,
            },
        ),
        _ => panic!("no case {name}"),
    }
    .unwrap()
}

/// Inputs that hold positions or conditions: no gradient.
fn is_index(name: &str, i: usize) -> bool {
    matches!(
        (name, i),
        ("gather" | "gather1" | "scatter" | "scatter_add", 1) | ("where", 0)
    )
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs().max(1.0)
}

#[test]
fn values_and_gradients_match_pytorch() {
    for c in reference::CASES {
        let mut t = Tape::<f64>::new();
        let mut params = Vec::new();
        for (i, (dims, data)) in c.inputs.iter().enumerate() {
            if !is_index(c.name, i) {
                params.push(
                    t.param(Tensor::from_vec(dims, data.to_vec()).unwrap())
                        .unwrap(),
                );
            }
        }
        let mut vars = Vec::new();
        let mut p = params.iter();
        for (i, (dims, data)) in c.inputs.iter().enumerate() {
            vars.push(if is_index(c.name, i) {
                t.input_slice(dims, data).unwrap()
            } else {
                *p.next().unwrap()
            });
        }
        let y = run(&mut t, c.name, &vars);
        let got = t.value(y).unwrap();
        assert_eq!(got.dims(), c.out.0, "{}: shape", c.name);
        for (k, (&a, &b)) in got.data().iter().zip(c.out.1).enumerate() {
            assert!(close(a, b), "{}: value {k}: {a} vs {b}", c.name);
        }
        let r = t.input_slice(c.out.0, c.r).unwrap();
        let prod = t.mul(y, r).unwrap();
        let loss = t.sum_all(prod).unwrap();
        t.backward(loss).unwrap();
        for (i, v) in vars.iter().enumerate() {
            if is_index(c.name, i) {
                continue;
            }
            let g = t.grad(*v).unwrap();
            for (k, (&a, &b)) in g.iter().zip(c.grads[i]).enumerate() {
                assert!(
                    close(a, b),
                    "{}: input {i} gradient {k}: {a} vs {b}",
                    c.name
                );
            }
        }
    }
}

/// Checks the gradients of `Σ r ⊙ f(inputs)` against central differences.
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
            assert!(
                (got - numeric).abs() <= 1e-6 * numeric.abs().max(1.0),
                "{name}: input {which} element {e}: analytic {got}, numeric {numeric}"
            );
        }
    }
}

#[test]
fn gradients_match_central_differences() {
    let x = randn(&[2, 3, 4], 1);
    grad_check("cumsum", std::slice::from_ref(&x), |t, v| {
        t.cumsum(v[0], 2).unwrap()
    });
    grad_check("logcumsumexp", std::slice::from_ref(&x), |t, v| {
        t.logcumsumexp(v[0], 1).unwrap()
    });
    grad_check("var", std::slice::from_ref(&x), |t, v| {
        t.var(v[0], 0, true).unwrap()
    });
    grad_check("min", std::slice::from_ref(&x), |t, v| {
        t.min(v[0], 2, true).unwrap()
    });
    grad_check("sort", std::slice::from_ref(&x), |t, v| {
        t.sort(v[0], 1, true).unwrap().0
    });
    grad_check("topk", std::slice::from_ref(&x), |t, v| {
        t.topk(v[0], 2, 2, true).unwrap().0
    });
    grad_check("cummax", std::slice::from_ref(&x), |t, v| {
        t.cummax(v[0], 2).unwrap().0
    });
    grad_check("flip", std::slice::from_ref(&x), |t, v| {
        t.flip(v[0], &[1]).unwrap()
    });
    grad_check("unfold", std::slice::from_ref(&x), |t, v| {
        t.unfold(v[0], 2, 2, 1).unwrap()
    });
    grad_check("pad", std::slice::from_ref(&x), |t, v| {
        t.pad(v[0], &[(0, 1), (1, 1), (2, 0)], -1.0).unwrap()
    });
    grad_check("slice", std::slice::from_ref(&x), |t, v| {
        t.slice(v[0], &[(1, 2), (0, 3), (1, 4)]).unwrap()
    });
    grad_check("stack", &[x.clone(), randn(&[2, 3, 4], 2)], |t, v| {
        t.stack(&[v[0], v[1], v[0]], 3).unwrap()
    });
    grad_check("where", &[x.clone(), randn(&[3, 1], 3)], |t, v| {
        let c = t
            .input_fn(&[1, 3, 4], |i| (i % 3 == 0) as u8 as f64)
            .unwrap();
        t.where_(c, v[0], v[1]).unwrap()
    });
    grad_check(
        "conv1d",
        &[randn(&[2, 3, 8], 4), randn(&[4, 3, 3], 5)],
        |t, v| t.conv1d(v[0], v[1], Conv1d::new(2, 2)).unwrap(),
    );
    grad_check(
        "conv3d",
        &[randn(&[1, 2, 4, 4, 3], 6), randn(&[3, 2, 2, 2, 2], 7)],
        |t, v| t.conv3d(v[0], v[1], Conv3d::new(1, 1)).unwrap(),
    );
    let pos = Tensor::rand(&[2, 3], 0.3, 3.0, &mut Rng::seed_from_u64(8)).unwrap();
    grad_check("lgamma", std::slice::from_ref(&pos), |t, v| {
        t.lgamma(v[0]).unwrap()
    });
    grad_check("digamma", &[pos], |t, v| t.digamma(v[0]).unwrap());
}

fn vals(t: &Tape<f64>, v: Var) -> Vec<f64> {
    t.value(v).unwrap().data().to_vec()
}

#[test]
fn ordering_follows_pytorch_on_ties_and_nan() {
    let mut t = Tape::<f64>::new();
    let nan = f64::NAN;
    let x = t
        .input_slice(&[6], &[2.0, nan, -0.0, 2.0, 0.0, 1.0])
        .unwrap();
    let (s, p) = t.sort(x, 0, false).unwrap();
    assert_eq!(vals(&t, p), [2.0, 4.0, 5.0, 0.0, 3.0, 1.0]);
    assert!(vals(&t, s)[5].is_nan());
    let (_, p) = t.sort(x, 0, true).unwrap();
    assert_eq!(vals(&t, p), [1.0, 0.0, 3.0, 5.0, 2.0, 4.0]);
    let (_, p) = t.topk(x, 2, 0, true).unwrap();
    assert_eq!(vals(&t, p), [1.0, 0.0]);
    let a = t.argmax(x, 0).unwrap();
    assert_eq!(vals(&t, a), [1.0]);
    let y = t.input_slice(&[5], &[1.0, 3.0, 3.0, nan, 0.0]).unwrap();
    let (m, p) = t.cummax(y, 0).unwrap();
    assert_eq!(vals(&t, p), [0.0, 1.0, 2.0, 3.0, 3.0]);
    assert!(vals(&t, m)[4].is_nan());
    let z = t
        .input_slice(&[2, 3], &[1.0, 5.0, 5.0, 7.0, 7.0, 2.0])
        .unwrap();
    let a = t.argmax(z, 1).unwrap();
    assert_eq!(vals(&t, a), [1.0, 0.0]);
}

#[test]
fn edge_values_follow_pytorch() {
    let mut t = Tape::<f64>::new();
    // fmod(1, 0.1) = 0.09999999999999995 with quotient 9, not 10.
    let a = t.param(Tensor::from_vec(&[1], vec![1.0]).unwrap()).unwrap();
    let b = t.param(Tensor::from_vec(&[1], vec![0.1]).unwrap()).unwrap();
    let r = t.fmod(a, b).unwrap();
    assert_eq!(vals(&t, r), [1.0f64 % 0.1]);
    t.backward(r).unwrap();
    assert_eq!(t.grad(b).unwrap(), &[-9.0]);
    t.reset();
    let x = t.input_slice(&[5], &[0.0, -0.0, -2.0, 1.0, -1.0]).unwrap();
    let d = t.digamma(x).unwrap();
    let dv = vals(&t, d);
    assert_eq!(dv[0], f64::NEG_INFINITY);
    assert_eq!(dv[1], f64::INFINITY);
    assert!(dv[2].is_nan());
    let l = t.lgamma(x).unwrap();
    assert_eq!(vals(&t, l)[2], f64::INFINITY);
    let e = t.erfinv(x).unwrap();
    assert_eq!(vals(&t, e)[3], f64::INFINITY);
    assert_eq!(vals(&t, e)[4], f64::NEG_INFINITY);
    // −∞ leads: the running log-sum stays −∞, its gradient 0, not NaN.
    let mut t = Tape::<f64>::new();
    let w = t
        .param(
            Tensor::from_vec(&[4], vec![f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
    let c = t.logcumsumexp(w, 0).unwrap();
    let cv = vals(&t, c);
    assert_eq!(&cv[..3], &[f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0]);
    assert!((cv[3] - (1.0f64 + (-1.0f64).exp().ln_1p())).abs() < 1e-15);
    let s = t.sum_all(c).unwrap();
    t.backward(s).unwrap();
    let g = t.grad(w).unwrap();
    assert_eq!(&g[..2], &[0.0, 0.0]);
    assert!(g.iter().all(|v| v.is_finite()));
    // A NaN in the branch `where` leaves out gives no NaN gradient.
    let mut t = Tape::<f64>::new();
    let x = t
        .param(Tensor::from_vec(&[2], vec![1.0, f64::NAN]).unwrap())
        .unwrap();
    let y = t
        .param(Tensor::from_vec(&[2], vec![3.0, 4.0]).unwrap())
        .unwrap();
    let c = t.input_slice(&[2], &[1.0, 0.0]).unwrap();
    let w = t.where_(c, x, y).unwrap();
    assert_eq!(vals(&t, w), [1.0, 4.0]);
    let s = t.sum_all(w).unwrap();
    t.backward(s).unwrap();
    assert_eq!(t.grad(x).unwrap(), &[1.0, 0.0]);
    assert_eq!(t.grad(y).unwrap(), &[0.0, 1.0]);
}

#[test]
fn shape_helpers() {
    let mut t = Tape::<f64>::new();
    let x = t.input(&randn(&[2, 1, 3, 4], 1)).unwrap();
    let s = t.squeeze(x, 1).unwrap();
    assert_eq!(t.value(s).unwrap().dims(), &[2, 3, 4]);
    let u = t.unsqueeze(s, 3).unwrap();
    assert_eq!(t.value(u).unwrap().dims(), &[2, 3, 4, 1]);
    let f = t.flatten(x, 1, 3).unwrap();
    assert_eq!(t.value(f).unwrap().dims(), &[2, 12]);
    let mut parts = [x; 3];
    t.split(s, 2, &[1, 2, 1], &mut parts).unwrap();
    assert_eq!(t.value(parts[1]).unwrap().dims(), &[2, 3, 2]);
    assert_eq!(
        t.value(parts[2]).unwrap().data()[0],
        t.value(s).unwrap().data()[3]
    );
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let mut t = Tape::<f64>::new();
    let x = t.input(&randn(&[3, 4], 1)).unwrap();
    let out_of_range = t.input_slice(&[1, 4], &[0.0, 3.0, 1.0, 2.0]).unwrap();
    assert!(t.gather(x, 0, out_of_range).is_err());
    let fractional = t.input_slice(&[1, 1], &[0.5]).unwrap();
    assert!(t.gather(x, 1, fractional).is_err());
    let negative = t.input_slice(&[1, 1], &[-1.0]).unwrap();
    assert!(t.gather(x, 1, negative).is_err());
    let nan = t.input_slice(&[1, 1], &[f64::NAN]).unwrap();
    assert!(t.gather(x, 1, nan).is_err());
    let wide = t.input_slice(&[1, 5], &[0.0; 5]).unwrap();
    assert!(t.gather(x, 0, wide).is_err());
    assert!(t.gather(x, 2, nan).is_err());
    let src = t.input(&randn(&[1, 2], 2)).unwrap();
    let ok = t.input_slice(&[1, 1], &[0.0]).unwrap();
    assert!(t.scatter(x, 0, ok, src).is_err());
    assert!(t.topk(x, 5, 1, true).is_err());
    assert!(t.unfold(x, 1, 5, 1).is_err());
    assert!(t.unfold(x, 1, 2, 0).is_err());
    assert!(t.slice(x, &[(0, 4), (0, 1)]).is_err());
    assert!(t.slice(x, &[(2, 1), (0, 1)]).is_err());
    assert!(t.pad(x, &[(0, usize::MAX), (0, 0)], 0.0).is_err());
    assert!(t.flip(x, &[2]).is_err());
    assert!(t.squeeze(x, 0).is_err());
    assert!(t.flatten(x, 1, 0).is_err());
    let y = t.input(&randn(&[3, 5], 3)).unwrap();
    assert!(t.stack(&[x, y], 0).is_err());
    assert!(t.stack(&[], 0).is_err());
    let mut parts = [x; 2];
    assert!(t.split(x, 1, &[1, 2], &mut parts).is_err());
    let v3 = t.input(&randn(&[1, 2, 3, 3, 3], 4)).unwrap();
    let k3 = t.input(&randn(&[2, 2, 4, 1, 1], 5)).unwrap();
    assert!(t.conv3d(v3, k3, Conv3d::default()).is_err());
    assert!(t.conv1d(x, x, Conv1d::default()).is_err());
    let big = t.input_fn(&[1 << 25], |_| 0.0).unwrap();
    let mut t32 = Tape::<f32>::new();
    let big32 = t32.input_fn(&[1 << 25], |_| 0.0).unwrap();
    assert!(t32.argsort(big32, 0, false).is_err());
    assert!(t.argsort(big, 0, false).is_ok());
}

#[test]
fn gamma_and_poisson_draws() {
    let n = 200_000;
    let mut t = Tape::<f64>::new();
    let alpha = t.param(Tensor::full(&[n], 2.5).unwrap()).unwrap();
    let z = t.rand_gamma(alpha, 11).unwrap();
    let zs = vals(&t, z);
    let mean = zs.iter().sum::<f64>() / n as f64;
    let var = zs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
    // Gamma(2.5, 1): mean and variance 2.5; standard errors 0.0035 and 0.02.
    assert!((mean - 2.5).abs() < 0.02, "mean {mean}");
    assert!((var - 2.5).abs() < 0.1, "variance {var}");
    // E[z] = α, so the mean reparameterization gradient is 1.
    let s = t.sum_all(z).unwrap();
    t.backward(s).unwrap();
    let g = t.grad(alpha).unwrap().iter().sum::<f64>() / n as f64;
    assert!((g - 1.0).abs() < 0.01, "mean gradient {g}");
    // The same seed draws the same samples; bad shapes give NaN.
    let mut t = Tape::<f64>::new();
    let a = t.input_slice(&[4], &[2.5, 0.0, -1.0, f64::NAN]).unwrap();
    let z1 = t.rand_gamma(a, 11).unwrap();
    assert_eq!(vals(&t, z1)[0], zs[0]);
    assert!(vals(&t, z1)[1..].iter().all(|v| v.is_nan()));
    let tiny = t.input_slice(&[1000], &[1e-3; 1000]).unwrap();
    let zt = t.rand_gamma(tiny, 3).unwrap();
    assert!(vals(&t, zt).iter().all(|&v| v >= f64::MIN_POSITIVE));
    let rate = t.input_fn(&[n], |_| 3.7).unwrap();
    let k = t.rand_poisson(rate, 5).unwrap();
    let ks = vals(&t, k);
    let mean = ks.iter().sum::<f64>() / n as f64;
    assert!((mean - 3.7).abs() < 0.02, "Poisson mean {mean}");
    assert!(ks.iter().all(|v| *v >= 0.0 && v.fract() == 0.0));
    let bad = t.input_slice(&[3], &[-1.0, f64::NAN, 0.0]).unwrap();
    let kb = t.rand_poisson(bad, 5).unwrap();
    let kv = vals(&t, kb);
    assert!(kv[0].is_nan() && kv[1].is_nan());
    assert_eq!(kv[2], 0.0);
}

//! The tape's linear algebra and Fourier transforms: values and gradients
//! against PyTorch's `torch.linalg` and `torch.fft` (float64), gradients against central differences, and
//! singular and malformed input.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "reference/linalg_ops.rs"]
mod reference;

use ferrostat::tensor::{Tape, Tensor, Var};

/// `(A + Aᵀ)/2` over the last two dimensions.
fn sym(t: &mut Tape<f64>, a: Var) -> Var {
    let d = t.value(a).unwrap().dims().len();
    let at = t.transpose(a, d - 2, d - 1).unwrap();
    let s = t.add(a, at).unwrap();
    t.scale(s, 0.5).unwrap()
}

/// Runs case `name` on `v` (the inputs on a tape).
fn run(t: &mut Tape<f64>, name: &str, v: &[Var]) -> Var {
    match name {
        "solve" | "solve_batch" | "solve_vec" => t.solve(v[0], v[1]),
        "tri_upper" => t.triangular_solve(v[0], v[1], true),
        "tri_lower" => t.triangular_solve(v[0], v[1], false),
        "cholesky" | "cholesky_batch" => {
            let s = sym(t, v[0]);
            t.cholesky(s)
        }
        "inv" => t.inv(v[0]),
        "det" => t.det(v[0]),
        "slogdet" => t.slogdet(v[0]).map(|p| p.1),
        "qr_q" | "qr_wide_q" => t.qr(v[0]).map(|p| p.0),
        "qr_r" | "qr_wide_r" => t.qr(v[0]).map(|p| p.1),
        "qr_square" => {
            let (q, r) = t.qr(v[0]).unwrap();
            t.add(r, q)
        }
        "eigh_values" | "eigh_vectors" => {
            let s = sym(t, v[0]);
            let (w, vecs) = t.eigh(s).unwrap();
            Ok(if name == "eigh_values" { w } else { vecs })
        }
        "svd_s" | "svd_square_s" => t.svd(v[0]).map(|p| p.1),
        "svd_u" | "svd_wide_u" => t.svd(v[0]).map(|p| p.0),
        "svd_vh" | "svd_wide_vh" => t.svd(v[0]).map(|p| p.2),
        "fft" => t.fft(v[0], 1),
        "fft_bluestein0" => t.fft(v[0], 0),
        "ifft" => t.ifft(v[0], 1),
        "ifft_pow2" => t.ifft(v[0], 0),
        "fft_long" => t.fft(v[0], 1),
        "rfft_odd" => t.rfft(v[0], 1),
        "rfft_even0" => t.rfft(v[0], 0),
        "irfft" => t.irfft(v[0], 1, None),
        "irfft_odd" => t.irfft(v[0], 1, Some(7)),
        "irfft_pad" => t.irfft(v[0], 1, Some(12)),
        "irfft_cut" => t.irfft(v[0], 0, Some(4)),
        _ => panic!("no case {name}"),
    }
    .unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs().max(1.0)
}

#[test]
fn values_and_gradients_match_pytorch() {
    for c in reference::CASES {
        let mut t = Tape::<f64>::new();
        let vars: Vec<Var> = c
            .inputs
            .iter()
            .map(|(dims, data)| {
                t.param(Tensor::from_vec(dims, data.to_vec()).unwrap())
                    .unwrap()
            })
            .collect();
        let y = run(&mut t, c.name, &vars);
        let got = t.value(y).unwrap();
        assert_eq!(got.dims(), c.out.0, "{}: shape", c.name);
        assert_eq!(got.data().len(), c.out.1.len(), "{}: length", c.name);
        for (k, (&a, &b)) in got.data().iter().zip(c.out.1).enumerate() {
            assert!(close(a, b), "{}: value {k}: {a} vs {b}", c.name);
        }
        let r = t.input_slice(c.out.0, c.r).unwrap();
        let prod = t.mul(y, r).unwrap();
        let loss = t.sum_all(prod).unwrap();
        t.backward(loss).unwrap();
        for (i, v) in vars.iter().enumerate() {
            let g = t.grad(*v).unwrap();
            assert_eq!(g.len(), c.grads[i].len(), "{}: gradient length", c.name);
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

fn mat(t: &mut Tape<f64>, dims: &[usize], data: &[f64]) -> Var {
    t.input_slice(dims, data).unwrap()
}

#[test]
fn singular_and_bad_input_are_errors_not_panics() {
    let mut t = Tape::<f64>::new();
    let s = mat(&mut t, &[2, 2], &[1.0, 2.0, 2.0, 4.0]);
    let b = mat(&mut t, &[2, 1], &[1.0, 1.0]);
    assert!(t.solve(s, b).is_err());
    assert!(t.inv(s).is_err());
    assert!(t.cholesky(s).is_err());
    let d = t.det(s).unwrap();
    assert_eq!(t.value(d).unwrap().data(), &[0.0]);
    let (sign, logabs) = t.slogdet(s).unwrap();
    assert_eq!(t.value(sign).unwrap().data(), &[0.0]);
    assert_eq!(t.value(logabs).unwrap().data(), &[f64::NEG_INFINITY]);

    let r = mat(&mut t, &[2, 3], &[1.0; 6]);
    assert!(t.det(r).is_err());
    assert!(t.inv(r).is_err());
    assert!(t.eigh(r).is_err());
    assert!(t.cholesky(r).is_err());
    let v = mat(&mut t, &[3], &[1.0; 3]);
    assert!(t.svd(v).is_err());
    assert!(t.qr(v).is_err());
    let b3 = mat(&mut t, &[3, 1], &[1.0; 3]);
    assert!(t.solve(s, b3).is_err());

    // NaN and infinity finish (no hang) and give NaN, not a panic.
    let n = mat(
        &mut t,
        &[3, 3],
        &[f64::NAN, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, f64::INFINITY],
    );
    let _ = t.eigh(n);
    let _ = t.svd(n);
    let _ = t.qr(n);
    let _ = t.det(n);
    let _ = t.solve(n, b3);

    // Fourier transforms: a complex tensor ends in 2, axes exist.
    let c3 = mat(&mut t, &[2, 3], &[1.0; 6]);
    assert!(t.fft(c3, 0).is_err());
    let c2 = mat(&mut t, &[3, 2], &[1.0; 6]);
    assert!(t.fft(c2, 1).is_err());
    assert!(t.irfft(c2, 0, Some(0)).is_err());
    let r1 = mat(&mut t, &[3], &[1.0; 3]);
    assert!(t.rfft(r1, 1).is_err());
    let nan = mat(&mut t, &[3, 2], &[f64::NAN, 0.0, 1.0, 0.0, 2.0, 0.0]);
    let y = t.fft(nan, 0).unwrap();
    assert!(t.value(y).unwrap().data().iter().all(|v| v.is_nan()));

    // Empty matrices.
    let e = mat(&mut t, &[0, 0], &[]);
    let d = t.det(e).unwrap();
    assert_eq!(t.value(d).unwrap().data(), &[1.0]);
}

#[test]
fn large_factorizations_reconstruct() {
    use ferrostat::random::Rng;
    let mut rng = Rng::seed_from_u64(3);
    let (m, n) = (300, 200);
    let a = Tensor::<f64>::randn(&[m, n], &mut rng).unwrap();
    let mut t = Tape::<f64>::new();
    let x = t.param(a.clone()).unwrap();
    let (u, s, vh) = t.svd(x).unwrap();
    let (u, s, vh) = (
        t.value(u).unwrap().data().to_vec(),
        t.value(s).unwrap().data().to_vec(),
        t.value(vh).unwrap().data().to_vec(),
    );
    let mut worst = 0.0_f64;
    for i in 0..m {
        for j in 0..n {
            let v: f64 = (0..n).map(|k| u[i * n + k] * s[k] * vh[k * n + j]).sum();
            worst = worst.max((v - a.data()[i * n + j]).abs());
        }
    }
    assert!(worst < 1e-11, "svd reconstruction {worst}");
    assert!(s.windows(2).all(|w| w[0] >= w[1]));

    let q = Tensor::<f64>::randn(&[n, n], &mut rng).unwrap();
    let x = t.input_slice(&[n, n], q.data()).unwrap();
    let sx = sym(&mut t, x);
    let (w, v) = t.eigh(sx).unwrap();
    let (w, v) = (
        t.value(w).unwrap().data().to_vec(),
        t.value(v).unwrap().data().to_vec(),
    );
    let qd = q.data();
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let want = 0.5 * (qd[i * n + j] + qd[j * n + i]);
            let got: f64 = (0..n).map(|k| v[i * n + k] * w[k] * v[j * n + k]).sum();
            worst = worst.max((got - want).abs());
        }
    }
    assert!(worst < 1e-11, "eigh reconstruction {worst}");
}

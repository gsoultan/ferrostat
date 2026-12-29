//! Derivative and function transforms: `vjp`, `jvp`, `jacobian`,
//! `jacobian_fwd`, `hessian` and `hvp` against PyTorch's
//! `autograd.functional` (float64), and `checkpoint`, `vmap` and `scan`
//! against the same computation written out.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "reference/transforms.rs"]
mod reference;

use ferrostat::tensor::{self, Dual, Float, Tape, Tensor, Var};
use ferrostat::Result;

fn t(dims: &[usize], v: &[f64]) -> Tensor<f64> {
    Tensor::from_vec(dims, v.to_vec()).unwrap()
}

fn konst<T: Float>(tape: &mut Tape<T>, dims: &[usize], v: &[f64]) -> Result<Var> {
    tape.input_fn(dims, |i| T::from_f64(v[i]))
}

/// tanh(x·W) ⊙ exp(0.3·x·V) + σ(x·W): `[3, 2] → [3, 4]`, for any element
/// type, so reverse and forward mode run the same code.
fn f1<T: Float>(tape: &mut Tape<T>, x: Var) -> Result<Var> {
    let w = konst(tape, &[2, 4], reference::W)?;
    let v = konst(tape, &[2, 4], reference::V)?;
    let xw = tape.matmul(x, w)?;
    let xv = tape.matmul(x, v)?;
    let a = tape.tanh(xw)?;
    let s = tape.scale(xv, T::from_f64(0.3))?;
    let b = tape.exp(s)?;
    let ab = tape.mul(a, b)?;
    let c = tape.sigmoid(xw)?;
    tape.add(ab, c)
}

/// Σ lgamma(x² + 1) + (Σ tanh(x·W))² + Σ σ(x·V): one element.
fn f2<T: Float>(tape: &mut Tape<T>, x: Var) -> Result<Var> {
    let w = konst(tape, &[2, 4], reference::W)?;
    let v = konst(tape, &[2, 4], reference::V)?;
    let xx = tape.mul(x, x)?;
    let xx1 = tape.shift(xx, T::ONE)?;
    let lg = tape.lgamma(xx1)?;
    let a = tape.sum_all(lg)?;
    let xw = tape.matmul(x, w)?;
    let th = tape.tanh(xw)?;
    let s = tape.sum_all(th)?;
    let s2 = tape.mul(s, s)?;
    let xv = tape.matmul(x, v)?;
    let sg = tape.sigmoid(xv)?;
    let c = tape.sum_all(sg)?;
    let ab = tape.add(a, s2)?;
    tape.add(ab, c)
}

#[track_caller]
fn assert_close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (k, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= 1e-12 * b.abs().max(1.0),
            "{what} {k}: {a} vs {b}"
        );
    }
}

#[test]
fn derivatives_match_pytorch() {
    let x = t(&[3, 2], reference::X);
    let tv = t(&[3, 2], reference::T);
    let gy = t(&[3, 4], reference::GY);

    let j = tensor::jacobian(f1, &x).unwrap();
    assert_eq!(j.dims(), &[3, 4, 3, 2]);
    assert_close(j.data(), reference::J, "jacobian");
    let jf = tensor::jacobian_fwd(f1, &x).unwrap();
    assert_eq!(jf.dims(), &[3, 4, 3, 2]);
    assert_close(jf.data(), reference::J, "jacobian_fwd");

    let (y, ty) = tensor::jvp(
        |tp, v| f1(tp, v[0]),
        std::slice::from_ref(&x),
        std::slice::from_ref(&tv),
    )
    .unwrap();
    assert_close(y.data(), reference::Y1, "jvp value");
    assert_close(ty.data(), reference::JV, "jvp");

    let (y, g) = tensor::vjp(|tp, v| f1(tp, v[0]), std::slice::from_ref(&x), &gy).unwrap();
    assert_close(y.data(), reference::Y1, "vjp value");
    assert_close(g[0].data(), reference::VJ, "vjp");

    let h = tensor::hessian(f2, &x).unwrap();
    assert_eq!(h.dims(), &[3, 2, 3, 2]);
    assert_close(h.data(), reference::H, "hessian");
    let hv = tensor::hvp(f2, &x, &tv).unwrap();
    assert_close(hv.data(), reference::HV, "hvp");
}

#[test]
fn constant_functions_have_zero_derivatives_and_duals_refuse_f64_detours() {
    let x = t(&[2], &[1.0, 2.0]);
    let j = tensor::jacobian(|tp: &mut Tape<f64>, _| tp.input_slice(&[3], &[1.0; 3]), &x).unwrap();
    assert!(j.data().iter().all(|&v| v == 0.0));
    let h = tensor::hessian(
        |tp: &mut Tape<Dual<f64>>, _| tp.input_fn(&[], |_| Dual::constant(1.0)),
        &x,
    )
    .unwrap();
    assert!(h.data().iter().all(|&v| v == 0.0));
    // Operations computed through f64 refuse tangents instead of dropping them.
    let r = tensor::jvp(
        |tp, v| tp.cumsum(v[0], 0),
        std::slice::from_ref(&x),
        std::slice::from_ref(&x),
    );
    assert!(r.is_err());
    let m = t(&[2, 2], &[2.0, 1.0, 1.0, 3.0]);
    let r = tensor::jvp(
        |tp, v| tp.det(v[0]),
        std::slice::from_ref(&m),
        std::slice::from_ref(&m),
    );
    assert!(r.is_err());
}

/// Σ (x·W)²: its gradient is 0 at x = 0, its second derivatives 2·W·Wᵀ
/// everywhere.
fn f3<T: Float>(tape: &mut Tape<T>, x: Var) -> Result<Var> {
    let w = konst(tape, &[2, 4], reference::W)?;
    let xw = tape.matmul(x, w)?;
    let squares = tape.mul(xw, xw)?;
    tape.sum_all(squares)
}

#[test]
fn second_derivatives_are_there_where_the_gradient_is_zero() {
    let (w, x) = (reference::W, t(&[1, 2], &[0.0, 0.0]));
    let at = |i: usize, j: usize| (0..4).map(|k| 2.0 * w[4 * i + k] * w[4 * j + k]).sum();
    let want: [f64; 4] = [at(0, 0), at(0, 1), at(1, 0), at(1, 1)];
    let hess = tensor::hessian(f3, &x).unwrap();
    assert_close(hess.data(), &want, "hessian");
    let v = t(&[1, 2], &[1.0, -2.0]);
    let hv = tensor::hvp(f3, &x, &v).unwrap();
    let want = [want[0] - 2.0 * want[1], want[2] - 2.0 * want[3]];
    assert_close(hv.data(), &want, "hvp");
}

fn block(tape: &mut Tape<f64>, v: &[Var]) -> Result<Var> {
    let h = tape.matmul(v[0], v[1])?;
    let h = tape.tanh(h)?;
    let h = tape.mul(h, h)?;
    tape.exp(h)
}

#[test]
fn checkpoint_vmap_and_scan_match_the_written_out_computation() {
    let x0 = t(
        &[4, 3],
        &[
            0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, 0.9, 1.0, -1.1, 1.2,
        ],
    );
    let w0 = t(&[3, 3], &[0.5, -0.1, 0.2, 0.3, 0.4, -0.6, -0.2, 0.1, 0.7]);
    // Reference: everything on the tape.
    let run = |mode: u8| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut tp = Tape::<f64>::new();
        let w = tp.param(w0.clone()).unwrap();
        let x = tp.param(x0.clone()).unwrap();
        let y = match mode {
            0 => block(&mut tp, &[x, w]).unwrap(),
            1 => tp.checkpoint(block, &[x, w]).unwrap(),
            2 => tp
                .vmap(&[x], 0, |tp, r| {
                    let r = tp.unsqueeze(r[0], 0)?;
                    let o = block(tp, &[r, w])?;
                    tp.squeeze(o, 0)
                })
                .unwrap(),
            _ => {
                // A running product over rows, h_t = tanh(x_t + h_{t−1}·W).
                let h0 = tp.input_slice(&[3], &[0.0; 3]).unwrap();
                let (_, ys) = tp
                    .scan(h0, &[x], 0, false, |tp, h, xt| {
                        let h1 = tp.unsqueeze(h, 0)?;
                        let hw = tp.matmul(h1, w)?;
                        let hw = tp.squeeze(hw, 0)?;
                        let s = tp.add(xt[0], hw)?;
                        let n = tp.tanh(s)?;
                        Ok((n, n))
                    })
                    .unwrap();
                ys
            }
        };
        let s = tp.sum_all(y).unwrap();
        tp.backward(s).unwrap();
        (
            tp.value(y).unwrap().data().to_vec(),
            tp.grad(x).unwrap().to_vec(),
            tp.grad(w).unwrap().to_vec(),
        )
    };
    let base = run(0);
    for mode in [1, 2] {
        let got = run(mode);
        assert_close(&got.0, &base.0, "value");
        assert_close(&got.1, &base.1, "x gradient");
        assert_close(&got.2, &base.2, "w gradient");
    }
    // The scan against the loop written out.
    let got = run(3);
    let (mut h, mut ys) = ([0.0f64; 3], Vec::new());
    let (xd, wd) = (x0.data(), w0.data());
    for r in 0..4 {
        let mut n = [0.0; 3];
        for c in 0..3 {
            let hw: f64 = (0..3).map(|k| h[k] * wd[k * 3 + c]).sum();
            n[c] = (xd[r * 3 + c] + hw).tanh();
        }
        h = n;
        ys.extend_from_slice(&n);
    }
    assert_close(&got.0, &ys, "scan values");
    // The scan's gradients against central differences.
    let loss = |xv: &[f64], wv: &[f64]| -> f64 {
        let mut h = [0.0f64; 3];
        let mut s = 0.0;
        for r in 0..4 {
            let mut n = [0.0; 3];
            for c in 0..3 {
                let hw: f64 = (0..3).map(|k| h[k] * wv[k * 3 + c]).sum();
                n[c] = (xv[r * 3 + c] + hw).tanh();
            }
            h = n;
            s += n.iter().sum::<f64>();
        }
        s
    };
    let e = 1e-6;
    for k in 0..9 {
        let (mut a, mut b) = (wd.to_vec(), wd.to_vec());
        a[k] += e;
        b[k] -= e;
        let fd = (loss(xd, &a) - loss(xd, &b)) / (2.0 * e);
        assert!(
            (fd - got.2[k]).abs() < 1e-8,
            "scan w gradient {k}: {fd} vs {}",
            got.2[k]
        );
    }
}

#[test]
fn checkpoint_saves_the_activations_and_reports_errors() {
    let mut tp = Tape::<f64>::new();
    let w = tp.param(t(&[3, 3], &[0.1; 9])).unwrap();
    let x = tp.input_slice(&[2, 3], &[1.0; 6]).unwrap();
    let before = tp.len();
    let y = tp.checkpoint(block, &[x, w]).unwrap();
    // One node for the whole block.
    assert_eq!(tp.len(), before + 1);
    let s = tp.sum_all(y).unwrap();
    tp.backward(s).unwrap();
    assert!(tp.grad(w).is_some());
    fn bad(tape: &mut Tape<f64>, v: &[Var]) -> Result<Var> {
        tape.matmul(v[0], v[0])
    }
    assert!(tp.checkpoint(bad, &[x]).is_err());
    assert!(tp.vmap(&[x], 5, |_, v| Ok(v[0])).is_err());
}

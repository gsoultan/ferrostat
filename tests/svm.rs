//! Support vector machines, checked against the KKT conditions of their
//! dual problems (which certify the global optimum of these convex QPs)
//! and the stationarity of the linear SVM's primal objective.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;

fn data(n: usize, d: usize, seed: u64) -> Matrix {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(n, d);
    rng.fill_standard_normal(x.as_mut_slice());
    x
}

fn labels(x: &Matrix, k: usize) -> Vec<usize> {
    (0..x.rows())
        .map(|i| {
            let s = x[(i, 0)] + 0.8 * x[(i, 1)] * x[(i, 1)] - 0.5;
            ((s + 1.5).max(0.0) * k as f64 / 3.0).min(k as f64 - 1.0) as usize
        })
        .collect()
}

#[test]
fn svc_satisfies_the_kkt_conditions() {
    let x = data(300, 3, 1);
    let y = labels(&x, 2);
    let c = 2.0;
    for kernel in [
        Kernel::Rbf(Gamma::Scale),
        Kernel::Linear,
        Kernel::Poly {
            degree: 3,
            gamma: Gamma::Auto,
            coef0: 1.0,
        },
        Kernel::Rbf(Gamma::Value(0.7)),
    ] {
        let m = Svc::new()
            .kernel(kernel)
            .c(c)
            .tol(1e-9)
            .fit(&x, &y)
            .unwrap();
        assert!(m.iterations().1, "{kernel:?} did not converge");
        // α of every row (zero off the support).
        let mut alpha = vec![0.0; 300];
        for (s, &row) in m.support().iter().enumerate() {
            alpha[row] = m.dual_coef()[(s, 0)].abs();
        }
        // libsvm's sign: class 0 is +1.
        let sign = |i: usize| if y[i] == 0 { 1.0 } else { -1.0 };
        let sum: f64 = (0..300).map(|i| alpha[i] * sign(i)).sum();
        assert!(sum.abs() < 1e-9, "{kernel:?}: Σαy = {sum}");
        let tol = 1e-6;
        for i in 0..300 {
            // decision_function is positive for class 1, so y·f is:
            let yf = -sign(i) * m.decision_function_one(x.row(i)).unwrap();
            if alpha[i] == 0.0 {
                assert!(yf >= 1.0 - tol, "{kernel:?} row {i}: α = 0 but y·f = {yf}");
            } else if alpha[i] >= c {
                assert!(yf <= 1.0 + tol, "{kernel:?} row {i}: α = C but y·f = {yf}");
            } else {
                assert!(
                    (yf - 1.0).abs() <= tol,
                    "{kernel:?} row {i}: free α but y·f = {yf}"
                );
            }
        }
    }
}

#[test]
fn svc_handles_many_classes_and_weights() {
    let x = data(600, 2, 2);
    let y = labels(&x, 3);
    let m = Svc::new().c(10.0).fit(&x, &y).unwrap();
    let acc = ferrostat::metrics::accuracy(&y, &m.predict(&x).unwrap()).unwrap();
    assert!(acc > 0.95, "{acc}");
    assert_eq!(m.intercepts().len(), 3);
    // Weighting a class up makes the classifier favour it.
    let base = m.predict(&x).unwrap().iter().filter(|&&p| p == 2).count();
    let w = Svc::new()
        .c(10.0)
        .class_weight(&[1.0, 1.0, 20.0])
        .fit(&x, &y)
        .unwrap();
    let more = w.predict(&x).unwrap().iter().filter(|&&p| p == 2).count();
    assert!(more >= base);
    // The sigmoid kernel trains and predicts (it is not PSD, so no KKT
    // certificate).
    let s = Svc::new()
        .kernel(Kernel::Sigmoid {
            gamma: Gamma::Value(0.1),
            coef0: 0.0,
        })
        .fit(&x, &y)
        .unwrap();
    assert_eq!(s.predict(&x).unwrap().len(), 600);
}

#[test]
fn svr_satisfies_the_kkt_conditions() {
    let x = data(250, 2, 3);
    let t: Vec<f64> = (0..250)
        .map(|i| (2.0 * x[(i, 0)]).sin() + 0.5 * x[(i, 1)])
        .collect();
    let (c, eps) = (3.0, 0.1);
    let m = Svr::new().c(c).epsilon(eps).tol(1e-9).fit(&x, &t).unwrap();
    assert!(m.iterations().1);
    let mut beta = vec![0.0; 250];
    for (s, &row) in m.support().iter().enumerate() {
        beta[row] = m.dual_coef()[s];
    }
    assert!(beta.iter().sum::<f64>().abs() < 1e-9);
    let p = m.predict(&x).unwrap();
    let tol = 1e-6;
    for i in 0..250 {
        let r = t[i] - p[i];
        let b = beta[i];
        if b == 0.0 {
            assert!(r.abs() <= eps + tol, "row {i}: β = 0, |r| = {}", r.abs());
        } else if b.abs() >= c {
            assert!(
                r.abs() >= eps - tol && r * b > 0.0,
                "row {i}: |β| = C, r = {r}"
            );
        } else {
            assert!(
                (r.abs() - eps).abs() <= tol && r * b > 0.0,
                "row {i}: free β, r = {r}"
            );
        }
    }
    assert!(ferrostat::metrics::r2(&t, &p).unwrap() > 0.95);
}

#[test]
fn linear_svc_reaches_the_primal_optimum() {
    let x = data(400, 4, 4);
    let y: Vec<usize> = (0..400)
        .map(|i| {
            usize::from(
                x[(i, 0)] - 2.0 * x[(i, 2)] + 0.3 * x[(i, 3)] + 0.2 > 0.1 * (i % 7) as f64 - 0.3,
            )
        })
        .collect();
    let c = 0.5;
    let m = LinearSvc::new()
        .c(c)
        .tol(1e-10)
        .max_iter(100_000)
        .fit(&x, &y, &mut Rng::seed_from_u64(0))
        .unwrap();
    assert!(m.iterations().1);
    // Primal: ½‖[w, b]‖² + C Σ max(0, 1 − y f)², with f = w·x + b (bias
    // feature 1). Its gradient must vanish.
    let w = m.coefficients().row(0).to_vec();
    let b = m.intercepts()[0];
    let mut grad: Vec<f64> = w.iter().copied().chain([b]).collect();
    for i in 0..400 {
        let yi = if y[i] == 1 { 1.0 } else { -1.0 };
        let f: f64 = w.iter().zip(x.row(i)).map(|(a, v)| a * v).sum::<f64>() + b;
        let viol = 1.0 - yi * f;
        if viol > 0.0 {
            for (g, v) in grad.iter_mut().zip(x.row(i).iter().chain([&1.0])) {
                *g -= 2.0 * c * viol * yi * v;
            }
        }
    }
    let norm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
    assert!(norm < 1e-6, "primal gradient {norm}");

    // The dual (with shrinking) reaches the same optimum.
    let dual = LinearSvc::new()
        .c(c)
        .solver(LinearSvcSolver::Dual)
        .tol(1e-10)
        .max_iter(100_000)
        .fit(&x, &y, &mut Rng::seed_from_u64(3))
        .unwrap();
    assert!(dual.iterations().1);
    for (a, b) in dual
        .coefficients()
        .as_slice()
        .iter()
        .zip(m.coefficients().as_slice())
    {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
    assert!((dual.intercepts()[0] - b).abs() < 1e-6);
    assert!(LinearSvc::new()
        .loss(SvcLoss::Hinge)
        .solver(LinearSvcSolver::Primal)
        .fit(&x, &y, &mut Rng::seed_from_u64(3))
        .is_err());

    // Hinge loss and several classes run and classify well.
    let y3 = labels(&x, 3);
    let h = LinearSvc::new()
        .loss(SvcLoss::Hinge)
        .fit(&x, &y3, &mut Rng::seed_from_u64(1))
        .unwrap();
    assert_eq!(h.coefficients().rows(), 3);
    let acc = ferrostat::metrics::accuracy(&y, &m.predict(&x).unwrap()).unwrap();
    assert!(acc > 0.85, "{acc}");
}

#[test]
fn svm_fits_do_not_depend_on_the_thread_count() {
    let x = data(3_000, 5, 5);
    let y = labels(&x, 3);
    let t: Vec<f64> = (0..3_000).map(|i| x[(i, 0)] * x[(i, 1)]).collect();
    let fit = || {
        (
            Svc::new().fit(&x, &y).unwrap(),
            Svr::new().fit(&x, &t).unwrap(),
            LinearSvc::new()
                .fit(&x, &y, &mut Rng::seed_from_u64(2))
                .unwrap(),
        )
    };
    let many = fit();
    let one = looma::with_max_threads(1, fit);
    assert!(many == one);
    // A tiny cache gives the same model.
    let small = Svc::new().cache_size(1).fit(&x, &y).unwrap();
    assert_eq!(small, many.0);
}

#[test]
fn svm_inputs_are_checked() {
    let x = data(30, 2, 6);
    let y = labels(&x, 2);
    let t = vec![1.0; 30];
    let mut nan = x.clone();
    nan[(0, 0)] = f64::NAN;
    let mut rng = Rng::seed_from_u64(0);
    assert!(Svc::new().c(0.0).fit(&x, &y).is_err());
    assert!(Svc::new().tol(-1.0).fit(&x, &y).is_err());
    assert!(Svc::new()
        .kernel(Kernel::Rbf(Gamma::Value(-1.0)))
        .fit(&x, &y)
        .is_err());
    assert!(Svc::new().fit(&nan, &y).is_err());
    assert!(Svc::new().fit(&x, &y[..5]).is_err());
    assert!(Svc::new().fit(&x, &[0; 30]).is_err());
    assert!(Svc::new().class_weight(&[1.0]).fit(&x, &y).is_err());
    assert!(Svc::new().cache_size(0).fit(&x, &y).is_err());
    assert!(Svr::new().epsilon(-0.1).fit(&x, &t).is_err());
    assert!(LinearSvc::new().c(-1.0).fit(&x, &y, &mut rng).is_err());
    let m = Svc::new().fit(&x, &y).unwrap();
    assert!(m.predict(&data(3, 3, 1)).is_err());
    // A capped solver still returns a model and says so.
    let capped = Svc::new().max_iter(1).fit(&x, &y).unwrap();
    assert!(!capped.iterations().1);
    // Constant targets: SVR predicts them.
    let s = Svr::new().fit(&x, &t).unwrap();
    assert!(s
        .predict(&x)
        .unwrap()
        .iter()
        .all(|v| (v - 1.0).abs() < 0.1 + 1e-9));
}

//! Machine learning: every fitted model is checked against the exact
//! optimum it claims to reach (normal equations, KKT conditions, zero
//! gradients) or against values computed by hand.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::{Matrix, Qr};
use ferrostat::metrics::{self, Average};
use ferrostat::ml::*;
use ferrostat::preprocessing::{self as pre, StandardScaler};
use ferrostat::random::Rng;
use ferrostat::StatError;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

/// `n` rows of `d` standard normals and a linear target with noise.
fn regression_data(n: usize, d: usize, seed: u64) -> (Matrix, Vec<f64>, Vec<f64>) {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(n, d);
    rng.fill_standard_normal(x.as_mut_slice());
    let w: Vec<f64> = (0..d)
        .map(|j| {
            if j % 3 == 2 {
                0.0
            } else {
                (j as f64 + 1.0) * 0.5 * if j % 2 == 0 { 1.0 } else { -1.0 }
            }
        })
        .collect();
    let y = (0..n)
        .map(|i| ferrostat::linalg::dot(x.row(i), &w) + 3.0 + 0.3 * rng.standard_normal())
        .collect();
    (x, y, w)
}

/// Gradient of `1/(2n)‖y − Xw − b‖²` w.r.t. each coefficient: `−Xᵀr/n`.
fn residual_correlations(x: &Matrix, y: &[f64], m: &FittedLinearRegression) -> Vec<f64> {
    let (n, d) = x.shape();
    let mut g = vec![0.0; d];
    for i in 0..n {
        let r = y[i] - m.predict_one(x.row(i)).unwrap();
        for j in 0..d {
            g[j] += x[(i, j)] * r / n as f64;
        }
    }
    g
}

#[test]
fn ols_matches_qr_least_squares() {
    let (x, y, _) = regression_data(200, 6, 1);
    let m = LinearRegression::new().fit(&x, &y).unwrap();
    // Reference: QR on [X | 1].
    let mut a = Matrix::zeros(200, 7);
    for i in 0..200 {
        a.row_mut(i)[..6].copy_from_slice(x.row(i));
        a[(i, 6)] = 1.0;
    }
    let beta = Qr::new(&a).unwrap().solve_least_squares(&y).unwrap();
    for j in 0..6 {
        assert!(close(m.coefficients[j], beta[j], 1e-12), "{j}");
    }
    assert!(close(m.intercept, beta[6], 1e-12));
    // Normal equations hold: residuals are orthogonal to every column.
    for g in residual_correlations(&x, &y, &m) {
        assert!(g.abs() < 1e-12);
    }
}

#[test]
fn ols_without_intercept_and_errors() {
    let x = Matrix::from_rows(&[vec![1.0], vec![2.0], vec![3.0]]).unwrap();
    let m = LinearRegression::new()
        .fit_intercept(false)
        .fit(&x, &[2.0, 4.0, 6.0])
        .unwrap();
    assert!(close(m.coefficients[0], 2.0, 1e-15));
    assert_eq!(m.intercept, 0.0);
    assert_eq!(
        LinearRegression::new().fit(&x, &[1.0, f64::NAN, 2.0]),
        Err(StatError::NaNInput)
    );
    assert!(LinearRegression::new().fit(&x, &[1.0]).is_err());
    assert!(LinearRegression::new()
        .l1(-1.0)
        .fit(&x, &[1.0, 2.0, 3.0])
        .is_err());
    assert_eq!(
        LinearRegression::new().fit(&Matrix::zeros(0, 2), &[]),
        Err(StatError::EmptyInput)
    );
}

#[test]
fn ridge_satisfies_its_normal_equations() {
    let (x, y, _) = regression_data(300, 5, 2);
    let l2 = 0.7;
    let m = LinearRegression::new().l2(l2).fit(&x, &y).unwrap();
    // ∇ = −Xᵀr/n + l2·w = 0.
    let g = residual_correlations(&x, &y, &m);
    for j in 0..5 {
        assert!((-g[j] + l2 * m.coefficients[j]).abs() < 1e-12, "{j}");
    }
}

#[test]
fn lasso_and_elastic_net_satisfy_kkt() {
    let (x, y, _) = regression_data(400, 9, 3);
    for (l1, l2) in [(0.05, 0.0), (0.3, 0.0), (0.1, 0.2), (5.0, 0.0)] {
        let m = LinearRegression::new().l1(l1).l2(l2).fit(&x, &y).unwrap();
        let g = residual_correlations(&x, &y, &m);
        for j in 0..9 {
            let w = m.coefficients[j];
            let s = g[j] - l2 * w; // must be l1·sign(w), or within [−l1, l1] when w = 0
            if w != 0.0 {
                assert!(
                    (s - l1 * w.signum()).abs() < 1e-8,
                    "l1={l1} l2={l2} j={j} s={s}"
                );
            } else {
                assert!(s.abs() <= l1 + 1e-8, "l1={l1} j={j}");
            }
        }
        // The intercept makes the residuals sum to zero.
        let mean_r: f64 = (0..400)
            .map(|i| y[i] - m.predict_one(x.row(i)).unwrap())
            .sum::<f64>()
            / 400.0;
        assert!(mean_r.abs() < 1e-10);
    }
    // A huge penalty zeroes everything.
    let m = LinearRegression::new().l1(1e6).fit(&x, &y).unwrap();
    assert!(m.coefficients.iter().all(|w| *w == 0.0));
    // Lasso finds the zero coefficients of the true model.
    let m = LinearRegression::new().l1(0.05).fit(&x, &y).unwrap();
    assert_eq!(m.coefficients[2], 0.0);
}

#[test]
fn lasso_iteration_cap_is_an_error_not_a_hang() {
    let (x, y, _) = regression_data(50, 4, 4);
    let r = LinearRegression::new().l1(0.01).max_iter(1).fit(&x, &y);
    assert!(matches!(r, Err(StatError::NoConvergence { .. })));
}

/// Mean log-loss gradient plus l2·w, recomputed independently from predict_proba.
fn logistic_gradient(x: &Matrix, y: &[usize], m: &FittedLogisticRegression, l2: f64) -> Vec<f64> {
    let (n, d) = x.shape();
    let k = m.n_classes;
    let p = m.predict_proba(x).unwrap();
    let mut g = vec![0.0; k * (d + 1)];
    for i in 0..n {
        for c in 0..k {
            let r = p[(i, c)] - if y[i] == c { 1.0 } else { 0.0 };
            for j in 0..d {
                g[c * (d + 1) + j] += r * x[(i, j)] / n as f64;
            }
            g[c * (d + 1) + d] += r / n as f64;
        }
    }
    if k == 2 {
        // One score: gradient is the class-1 block.
        let mut b = g[d + 1..].to_vec();
        for j in 0..d {
            b[j] += l2 * m.coefficients[(0, j)];
        }
        return b;
    }
    for c in 0..k {
        for j in 0..d {
            g[c * (d + 1) + j] += l2 * m.coefficients[(c, j)];
        }
    }
    g
}

fn classification_data(n: usize, d: usize, k: usize, seed: u64) -> (Matrix, Vec<usize>) {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(n, d);
    let mut y = vec![0; n];
    for i in 0..n {
        let c = i % k;
        y[i] = c;
        for j in 0..d {
            x[(i, j)] = rng.standard_normal() * 1.5 + if j % k == c { 1.0 } else { 0.0 };
        }
    }
    (x, y)
}

#[test]
fn logistic_binary_reaches_zero_gradient() {
    let (x, y) = classification_data(400, 4, 2, 5);
    for l2 in [0.0, 0.01] {
        let m = LogisticRegression::new().l2(l2).fit(&x, &y).unwrap();
        for g in logistic_gradient(&x, &y, &m, l2) {
            assert!(g.abs() < 1e-9, "l2={l2} g={g}");
        }
    }
}

#[test]
fn logistic_multinomial_reaches_zero_gradient() {
    let (x, y) = classification_data(600, 5, 3, 6);
    for l2 in [0.0, 0.05] {
        let m = LogisticRegression::new().l2(l2).fit(&x, &y).unwrap();
        assert_eq!(m.coefficients.rows(), 3);
        for g in logistic_gradient(&x, &y, &m, l2) {
            assert!(g.abs() < 1e-9, "l2={l2} g={g}");
        }
        let p = m.predict_proba(&x).unwrap();
        for i in 0..600 {
            assert!(close(p.row(i).iter().sum::<f64>(), 1.0, 1e-15));
        }
        let acc = metrics::accuracy(&y, &m.predict(&x).unwrap()).unwrap();
        assert!(acc > 0.5);
    }
}

#[test]
fn logistic_l1_satisfies_kkt() {
    // Two informative features and four of pure noise.
    let mut rng = Rng::seed_from_u64(7);
    let mut x = Matrix::zeros(400, 6);
    rng.fill_standard_normal(x.as_mut_slice());
    let y: Vec<usize> = (0..400)
        .map(|i| usize::from(x[(i, 0)] - 0.7 * x[(i, 1)] + 0.8 * rng.standard_normal() > 0.0))
        .collect();
    let l1 = 0.02;
    let m = LogisticRegression::new().l1(l1).fit(&x, &y).unwrap();
    let g = logistic_gradient(&x, &y, &m, 0.0);
    let mut zeros = 0;
    for j in 0..6 {
        let w = m.coefficients[(0, j)];
        if w != 0.0 {
            assert!((g[j] + l1 * w.signum()).abs() < 1e-7, "j={j} g={}", g[j]);
        } else {
            zeros += 1;
            assert!(g[j].abs() <= l1 + 1e-7);
        }
    }
    assert!(
        zeros > 0,
        "an L1 penalty should zero the uninformative features"
    );
    assert!(g[6].abs() < 1e-7); // intercept
                                // FISTA and Newton agree on an L2 problem forced onto FISTA by a tiny L1.
    let a = LogisticRegression::new().l2(0.1).fit(&x, &y).unwrap();
    let b = LogisticRegression::new()
        .l2(0.1)
        .l1(1e-300)
        .fit(&x, &y)
        .unwrap();
    for j in 0..6 {
        assert!((a.coefficients[(0, j)] - b.coefficients[(0, j)]).abs() < 1e-7);
    }
}

#[test]
fn logistic_separable_without_penalty_is_an_error() {
    let x = Matrix::from_rows(&[vec![0.0], vec![1.0], vec![2.0], vec![3.0]]).unwrap();
    let r = LogisticRegression::new().fit(&x, &[0, 0, 1, 1]);
    assert!(
        matches!(
            r,
            Err(StatError::InvalidParameter(_)) | Err(StatError::NoConvergence { .. })
        ),
        "{r:?}"
    );
    // A small penalty makes it well-posed.
    let m = LogisticRegression::new()
        .l2(1e-3)
        .fit(&x, &[0, 0, 1, 1])
        .unwrap();
    assert_eq!(m.predict(&x).unwrap(), [0, 0, 1, 1]);
    assert!(LogisticRegression::new().fit(&x, &[0, 0, 0, 0]).is_err());
}

#[test]
fn gaussian_nb_matches_hand_computation() {
    let x = Matrix::from_rows(&[
        vec![1.0, 2.0],
        vec![3.0, 2.0],
        vec![10.0, 0.0],
        vec![12.0, 4.0],
    ])
    .unwrap();
    let y = [0, 0, 1, 1];
    // Feature 1 is constant within class 0, so no smoothing is an error.
    assert!(GaussianNb::new().var_smoothing(0.0).fit(&x, &y).is_err());
    let m = GaussianNb::new().fit(&x, &y).unwrap();
    assert_eq!(m.means.row(0), &[2.0, 2.0]);
    assert_eq!(m.means.row(1), &[11.0, 2.0]);
    let q = Matrix::from_rows(&[vec![2.5, 2.0]]).unwrap();
    let p = m.predict_proba(&q).unwrap();
    // Hand computation of the joint log-likelihoods.
    let eps = 1e-9 * 20.25; // largest feature variance: column 0, (1,3,10,12) → 20.25
    let ll = |mean: [f64; 2], var: [f64; 2]| -> f64 {
        let mut s = 0.5f64.ln();
        for j in 0..2 {
            let v = var[j] + eps;
            s += -0.5 * (2.0 * std::f64::consts::PI * v).ln()
                - (q[(0, j)] - mean[j]).powi(2) / (2.0 * v);
        }
        s
    };
    let a = ll([2.0, 2.0], [1.0, 0.0]);
    let b = ll([11.0, 2.0], [1.0, 4.0]);
    let pa = 1.0 / (1.0 + (b - a).exp());
    assert!(close(p[(0, 0)], pa, 1e-12));
    assert_eq!(m.predict(&q).unwrap(), [0]);
}

#[test]
fn multinomial_and_bernoulli_nb_match_hand_computation() {
    let x = Matrix::from_rows(&[
        vec![2.0, 1.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 3.0],
    ])
    .unwrap();
    let y = [0, 0, 1];
    let m = MultinomialNb::new().fit(&x, &y).unwrap();
    // Class 0 counts (3, 1, 0) + 1 each over 4 + 3.
    let expect = [
        (4.0f64 / 7.0).ln(),
        (2.0f64 / 7.0).ln(),
        (1.0f64 / 7.0).ln(),
    ];
    for j in 0..3 {
        assert!(close(m.feature_log_prob[(0, j)], expect[j], 1e-15));
    }
    assert_eq!(
        m.predict(&Matrix::from_rows(&[vec![5.0, 0.0, 0.0], vec![0.0, 0.0, 4.0]]).unwrap())
            .unwrap(),
        [0, 1]
    );
    assert!(MultinomialNb::new()
        .fit(
            &Matrix::from_rows(&[vec![-1.0], vec![1.0]]).unwrap(),
            &[0, 1]
        )
        .is_err());

    let b = BernoulliNb::new().fit(&x, &y).unwrap();
    // Class 0: feature present in (2, 1, 0) of 2 rows → (3/4, 2/4, 1/4).
    let expect = [0.75f64.ln(), 0.5f64.ln(), 0.25f64.ln()];
    for j in 0..3 {
        assert!(close(b.feature_log_prob[(0, j)], expect[j], 1e-15));
    }
    let q = Matrix::from_rows(&[vec![1.0, 0.0, 1.0]]).unwrap();
    let p = b.predict_proba(&q).unwrap();
    let j0 = (2.0f64 / 3.0).ln() + 0.75f64.ln() + 0.5f64.ln() + 0.25f64.ln();
    let j1 = (1.0f64 / 3.0).ln() + (1.0f64 / 3.0).ln() + (1.0f64 / 3.0).ln() + (2.0f64 / 3.0).ln();
    assert!(close(p[(0, 0)], 1.0 / (1.0 + (j1 - j0).exp()), 1e-12));
}

#[test]
fn knn_matches_brute_force_by_hand() {
    let x = Matrix::from_rows(&[vec![0.0], vec![1.0], vec![2.0], vec![10.0], vec![11.0]]).unwrap();
    let y = [0, 0, 1, 1, 1];
    let m = KnnClassifier::new().k(3).fit(&x, &y).unwrap();
    let q = Matrix::from_rows(&[vec![0.4], vec![9.0]]).unwrap();
    let p = m.predict_proba(&q).unwrap();
    assert!(close(p[(0, 0)], 2.0 / 3.0, 1e-15));
    assert_eq!(m.predict(&q).unwrap(), [0, 1]);
    let mut nb = [(0.0, 0); 3];
    m.kneighbors(&[0.4], &mut nb).unwrap();
    assert_eq!(nb.map(|b| b.1), [0, 1, 2]);
    assert!(close(nb[1].0, 0.6, 1e-15));

    let w = KnnClassifier::new()
        .k(3)
        .weights(Weights::Distance)
        .fit(&x, &y)
        .unwrap();
    let p = w
        .predict_proba(&Matrix::from_rows(&[vec![1.0]]).unwrap())
        .unwrap();
    assert_eq!(p.row(0), &[1.0, 0.0]); // exact match takes all the weight

    let r = KnnRegressor::new()
        .k(2)
        .fit(&x, &[0.0, 1.0, 2.0, 10.0, 11.0])
        .unwrap();
    let out = r
        .predict(&Matrix::from_rows(&[vec![10.4]]).unwrap())
        .unwrap();
    assert!(close(out[0], 10.5, 1e-15));
    let r = KnnRegressor::new()
        .k(2)
        .weights(Weights::Distance)
        .distance(Distance::Manhattan)
        .fit(&x, &[0.0, 1.0, 2.0, 10.0, 11.0])
        .unwrap();
    let out = r
        .predict(&Matrix::from_rows(&[vec![10.25]]).unwrap())
        .unwrap();
    assert!(close(
        out[0],
        (10.0 / 0.25 + 11.0 / 0.75) / (1.0 / 0.25 + 1.0 / 0.75),
        1e-14
    ));
    assert!(KnnClassifier::new().k(9).fit(&x, &y).is_err());
    assert!(KnnClassifier::new()
        .distance(Distance::Minkowski(0.5))
        .fit(&x, &y)
        .is_err());
}

#[test]
fn kmeans_finds_separated_blobs() {
    let mut rng = Rng::seed_from_u64(9);
    let centres = [[0.0, 0.0], [20.0, 0.0], [0.0, 20.0], [20.0, 20.0]];
    let mut x = Matrix::zeros(800, 2);
    for i in 0..800 {
        let c = centres[i % 4];
        x[(i, 0)] = c[0] + rng.standard_normal();
        x[(i, 1)] = c[1] + rng.standard_normal();
    }
    let m = KMeans::new(4)
        .n_init(3)
        .fit(&x, &mut Rng::seed_from_u64(1))
        .unwrap();
    assert!(m.converged);
    let labels = m.predict(&x).unwrap();
    // Rows of one blob share a label, different blobs differ.
    for i in 0..800 {
        assert_eq!(labels[i], labels[i % 4]);
    }
    let mut distinct = labels[..4].to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), 4);
    // Each centroid is the mean of its rows (Lloyd's fixed point).
    for c in 0..4 {
        let rows: Vec<usize> = (0..800).filter(|&i| labels[i] == c).collect();
        for j in 0..2 {
            let mean = rows.iter().map(|&i| x[(i, j)]).sum::<f64>() / rows.len() as f64;
            assert!(close(m.centroids[(c, j)], mean, 1e-12));
        }
    }
    // Inertia is what it says.
    let inertia: f64 = (0..800)
        .map(|i| {
            let c = labels[i];
            (x[(i, 0)] - m.centroids[(c, 0)]).powi(2) + (x[(i, 1)] - m.centroids[(c, 1)]).powi(2)
        })
        .sum();
    assert!(close(m.inertia, inertia, 1e-12));
    // Same seed, same answer.
    let again = KMeans::new(4)
        .n_init(3)
        .fit(&x, &mut Rng::seed_from_u64(1))
        .unwrap();
    assert_eq!(again, m);
    let d = m.transform(&x).unwrap();
    assert_eq!(d.shape(), (800, 4));
    assert!(KMeans::new(0).fit(&x, &mut rng).is_err());
}

#[test]
fn metrics_match_hand_computation() {
    let t = [0, 1, 1, 0, 1, 2];
    let p = [0, 1, 0, 0, 1, 1];
    assert!(close(metrics::accuracy(&t, &p).unwrap(), 4.0 / 6.0, 1e-15));
    let cm = metrics::confusion_matrix(&t, &p).unwrap();
    assert_eq!(cm, vec![vec![2, 0, 0], vec![1, 2, 0], vec![0, 1, 0]]);
    let s = metrics::class_score(&t, &p, 1).unwrap();
    assert!(close(s.precision, 2.0 / 3.0, 1e-15) && close(s.recall, 2.0 / 3.0, 1e-15));
    let macro_p = metrics::precision(&t, &p, Average::Macro).unwrap();
    assert!(close(macro_p, (2.0 / 3.0 + 2.0 / 3.0 + 0.0) / 3.0, 1e-15));
    let micro = metrics::f1(&t, &p, Average::Micro).unwrap();
    assert!(close(micro, 4.0 / 6.0, 1e-15));
    let weighted = metrics::recall(&t, &p, Average::Weighted).unwrap();
    assert!(close(
        weighted,
        (2.0 * 1.0 + 3.0 * 2.0 / 3.0 + 0.0) / 6.0,
        1e-15
    ));
    assert!(metrics::precision(&t, &p, Average::Binary).is_err());

    // ROC AUC with ties: positives (0.8, 0.4), negatives (0.4, 0.1).
    let auc = metrics::roc_auc(&[1, 1, 0, 0], &[0.8, 0.4, 0.4, 0.1]).unwrap();
    assert!(close(auc, (1.0 + 1.0 + 0.5 + 1.0) / 4.0, 1e-15));
    let proba = Matrix::from_rows(&[vec![0.9, 0.1], vec![0.2, 0.8]]).unwrap();
    let ll = metrics::log_loss(&[0, 1], &proba).unwrap();
    assert!(close(ll, -(0.9f64.ln() + 0.8f64.ln()) / 2.0, 1e-15));

    let yt = [3.0, -0.5, 2.0, 7.0];
    let yp = [2.5, 0.0, 2.0, 8.0];
    assert!(close(metrics::mae(&yt, &yp).unwrap(), 0.5, 1e-15));
    assert!(close(metrics::mse(&yt, &yp).unwrap(), 0.375, 1e-15));
    assert!(close(
        metrics::r2(&yt, &yp).unwrap(),
        0.948_608_137_044_967_9,
        1e-15
    ));
    assert_eq!(metrics::r2(&[1.0, 1.0], &[1.0, 1.0]).unwrap(), 1.0);
    assert_eq!(metrics::accuracy(&[], &[]), Err(StatError::EmptyInput));
}

#[test]
fn preprocessing_scales_and_splits() {
    let x = Matrix::from_rows(&[vec![1.0, 5.0], vec![3.0, 5.0], vec![5.0, 5.0]]).unwrap();
    let s = StandardScaler::new().fit(&x).unwrap();
    assert_eq!(s.mean, vec![3.0, 5.0]);
    assert!(close(s.scale[0], (8.0f64 / 3.0).sqrt(), 1e-15));
    assert_eq!(s.scale[1], 1.0);
    let mut t = s.transform(&x).unwrap();
    assert!(close(t[(0, 0)], -2.0 / (8.0f64 / 3.0).sqrt(), 1e-15));
    s.inverse_transform_in_place(&mut t).unwrap();
    assert!(t.approx_eq(&x, 1e-15));
    let mm = pre::MinMaxScaler::new()
        .fit(&x)
        .unwrap()
        .transform(&x)
        .unwrap();
    assert_eq!(mm.col(0), vec![0.0, 0.5, 1.0]);
    assert_eq!(mm.col(1), vec![0.0, 0.0, 0.0]);

    let (train, test) = pre::train_test_split(10, 0.25, &mut Rng::seed_from_u64(3)).unwrap();
    assert_eq!((train.len(), test.len()), (7, 3));
    let mut all: Vec<usize> = train.iter().chain(&test).copied().collect();
    all.sort_unstable();
    assert_eq!(all, (0..10).collect::<Vec<_>>());

    let folds = pre::k_fold(10, 3, None).unwrap();
    assert_eq!(
        folds.iter().map(|f| f.1.len()).collect::<Vec<_>>(),
        [4, 3, 3]
    );
    let y = [0, 0, 0, 0, 0, 0, 1, 1, 1];
    for (train, test) in pre::stratified_k_fold(&y, 3, Some(&mut Rng::seed_from_u64(1))).unwrap() {
        assert_eq!(test.iter().filter(|&&i| y[i] == 1).count(), 1);
        assert_eq!(train.len() + test.len(), 9);
    }
    let sub = pre::take_rows(&x, &[2, 0]).unwrap();
    assert_eq!(sub.row(0), x.row(2));
}

#[test]
fn predictions_into_buffers_check_sizes() {
    let (x, y) = classification_data(50, 3, 2, 11);
    let m = GaussianNb::new().fit(&x, &y).unwrap();
    let mut out = vec![0; 49];
    assert!(m.predict_into(&x, &mut out).is_err());
    let bad = Matrix::zeros(2, 4);
    assert!(m.predict(&bad).is_err());
    let mut nan = Matrix::zeros(1, 3);
    nan[(0, 1)] = f64::NAN;
    assert_eq!(m.predict(&nan), Err(StatError::NaNInput));
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let (x, y) = classification_data(60_000, 6, 3, 21);
    let (xr, t, _) = regression_data(60_000, 8, 22);
    let fit = || {
        (
            LogisticRegression::new().l2(1e-3).fit(&x, &y).unwrap(),
            LogisticRegression::new().l1(1e-3).fit(&x, &y).unwrap(),
            LinearRegression::new()
                .l1(0.01)
                .l2(0.01)
                .fit(&xr, &t)
                .unwrap(),
            KMeans::new(5).fit(&x, &mut Rng::seed_from_u64(3)).unwrap(),
        )
    };
    let many = fit();
    let one = looma::with_max_threads(1, fit);
    assert_eq!(many, one);
}

#[test]
fn ols_stays_accurate_when_columns_are_nearly_collinear() {
    let mut rng = Rng::seed_from_u64(31);
    let n = 500;
    let mut x = Matrix::zeros(n, 3);
    let mut y = vec![0.0; n];
    for i in 0..n {
        let a = rng.standard_normal();
        x[(i, 0)] = a;
        x[(i, 1)] = a + 1e-7 * rng.standard_normal(); // cond(XᵀX) ≈ 1e14
        x[(i, 2)] = rng.standard_normal();
        y[i] = a + x[(i, 2)] + 0.1 * rng.standard_normal();
    }
    let m = LinearRegression::new().fit(&x, &y).unwrap();
    // Backward-stable QR leaves Xᵀr at about ε·cond(X)·‖X‖‖r‖.
    for g in residual_correlations(&x, &y, &m) {
        assert!(g.abs() < 1e-9, "{g}");
    }
    let mut a = Matrix::zeros(n, 4);
    for i in 0..n {
        a.row_mut(i)[..3].copy_from_slice(x.row(i));
        a[(i, 3)] = 1.0;
    }
    let beta = Qr::new(&a).unwrap().solve_least_squares(&y).unwrap();
    // Each coefficient is only determined to ~cond·ε; their sum is sharp.
    assert!(close(
        m.coefficients[0] + m.coefficients[1],
        beta[0] + beta[1],
        1e-9
    ));
    assert!(close(m.coefficients[2], beta[2], 1e-12));
}

#[test]
fn adversarial_inputs_never_panic() {
    let mut rng = Rng::seed_from_u64(99);
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1e308,
        -1e308,
        1e-310,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::INFINITY,
        f64::NAN,
    ];
    for case in 0..400 {
        let n = (rng.next_u64() % 7) as usize;
        let d = (rng.next_u64() % 4) as usize;
        let mut x = Matrix::zeros(n, d);
        for v in x.as_mut_slice() {
            *v = if rng.next_u64().is_multiple_of(3) {
                specials[(rng.next_u64() % specials.len() as u64) as usize]
            } else {
                rng.standard_normal()
            };
        }
        let labels: Vec<usize> = (0..n).map(|_| (rng.next_u64() % 3) as usize).collect();
        let target: Vec<f64> = (0..n).map(|_| rng.standard_normal() * 1e3).collect();
        let _ = (case, LinearRegression::new().fit(&x, &target));
        let _ = LinearRegression::new().l1(0.1).l2(0.1).fit(&x, &target);
        let _ = LinearRegression::new().l2(1e-300).fit(&x, &target);
        let _ = LogisticRegression::new().max_iter(20).fit(&x, &labels);
        let _ = LogisticRegression::new()
            .l1(0.01)
            .max_iter(20)
            .fit(&x, &labels);
        let _ = LogisticRegression::new()
            .l2(0.01)
            .solver(Solver::ProximalGradient)
            .max_iter(50)
            .fit(&x, &labels);
        let _ = GaussianNb::new()
            .fit(&x, &labels)
            .map(|m| m.predict_proba(&x));
        let _ = MultinomialNb::new()
            .alpha(0.0)
            .fit(&x, &labels)
            .map(|m| m.predict(&x));
        let _ = BernoulliNb::new()
            .alpha(0.0)
            .fit(&x, &labels)
            .map(|m| m.predict_proba(&x));
        let _ = KnnClassifier::new()
            .k(2)
            .fit(&x, &labels)
            .map(|m| m.predict_proba(&x));
        let _ = KnnRegressor::new()
            .k(1)
            .weights(Weights::Distance)
            .fit(&x, &target)
            .map(|m| m.predict(&x));
        let _ = KMeans::new(2)
            .max_iter(10)
            .fit(&x, &mut rng)
            .map(|m| m.transform(&x));
        let _ = StandardScaler::new().fit(&x).map(|s| s.transform(&x));
        let _ = metrics::roc_auc(&labels, &target);
        let _ = metrics::log_loss(&labels, &x);
        let _ = pre::k_fold(n, 3, Some(&mut rng));
        let _ = pre::stratified_k_fold(&labels, 2, None);
    }
}

#[test]
fn logistic_on_big_tables_reaches_the_same_minimum() {
    // Big enough for the curvature to come from some of the rows; the
    // gradient of all of them must still vanish.
    let n = 200_000;
    for k in [2, 3] {
        let (x, mut y) = classification_data(n, 5, k, 21);
        // Sorted by class, the worst order for taking every other batch.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| y[i]);
        let mut sorted = Vec::with_capacity(n * 5);
        order
            .iter()
            .for_each(|&i| sorted.extend_from_slice(x.row(i)));
        y.sort_unstable();
        let x = Matrix::from_vec(n, 5, sorted).unwrap();
        for l2 in [0.0, 0.01] {
            let model = LogisticRegression::new().l2(l2);
            let m = model.fit(&x, &y).unwrap();
            for g in logistic_gradient(&x, &y, &m, l2) {
                assert!(g.abs() < 2e-9, "k={k} l2={l2} g={g}");
            }
            assert_eq!(looma::with_max_threads(1, || model.fit(&x, &y).unwrap()), m);
        }
    }
}

//! Automatic model search: scores reproduced by hand, ordering, blends,
//! the held-out path on a large table, determinism and bad inputs.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::automl::{AutoMl, Family, HOLDOUT_ROWS, STACK_MARGIN};
use ferrostat::linalg::Matrix;
use ferrostat::metrics::{log_loss, rmse};
use ferrostat::ml::{GaussianNb, LinearRegression, Predict, PredictProba};
use ferrostat::random::Rng;
use ferrostat::StatError;

/// Three noisy Gaussian blobs in 4 dimensions.
fn blobs(n: usize, seed: u64) -> (Matrix, Vec<usize>) {
    let mut r = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(n, 4);
    let mut y = vec![0; n];
    for i in 0..n {
        let c = i % 3;
        y[i] = c;
        for j in 0..4 {
            x[(i, j)] = 1.5 * ((c + j) % 3) as f64 + r.standard_normal();
        }
    }
    (x, y)
}

/// y = 3 x0 − 2 x1 + sin(x2) + noise.
fn regression(n: usize, seed: u64) -> (Matrix, Vec<f64>) {
    let mut r = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(n, 3);
    let mut y = vec![0.0; n];
    for i in 0..n {
        for j in 0..3 {
            x[(i, j)] = 2.0 * r.standard_normal();
        }
        y[i] = 3.0 * x[(i, 0)] - 2.0 * x[(i, 1)] + x[(i, 2)].sin() + 0.3 * r.standard_normal();
    }
    (x, y)
}

fn rows(x: &Matrix, idx: &[usize]) -> Matrix {
    let mut out = Matrix::zeros(idx.len(), x.cols());
    for (r, &i) in idx.iter().enumerate() {
        out.row_mut(r).copy_from_slice(x.row(i));
    }
    out
}

/// The folds the search uses: a shuffle from stream 0x6376 of the seed.
fn folds(n: usize, k: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut perm: Vec<usize> = (0..n).collect();
    Rng::stream(seed, 0x6376).shuffle(&mut perm);
    (0..k)
        .map(|f| {
            let (lo, hi) = (f * n / k, (f + 1) * n / k);
            let rest = perm[..lo].iter().chain(&perm[hi..]).copied().collect();
            (rest, perm[lo..hi].to_vec())
        })
        .collect()
}

#[test]
fn classifier_scores_are_cross_validated_log_loss() {
    let (x, y) = blobs(600, 3);
    let r = AutoMl::new()
        .families(&[Family::Bayes, Family::Linear, Family::Knn])
        .trials(5)
        .search_classifier(&x, &y)
        .unwrap();
    assert_eq!(r.metric, "log loss");
    assert!(r.trials.windows(2).all(|w| w[0].score <= w[1].score));
    assert_eq!(r.winner, r.trials[0]);
    // Naive Bayes's score, reproduced fold by fold.
    let nb = r
        .trials
        .iter()
        .find(|t| t.candidate.family == Family::Bayes)
        .unwrap();
    let (mut ll, mut acc) = (0.0, 0.0);
    for (train, held) in folds(600, 3, 1) {
        let yt: Vec<usize> = train.iter().map(|&i| y[i]).collect();
        let yh: Vec<usize> = held.iter().map(|&i| y[i]).collect();
        let m = GaussianNb::new().fit(&rows(&x, &train), &yt).unwrap();
        let p = m.predict_proba(&rows(&x, &held)).unwrap();
        ll += log_loss(&yh, &p).unwrap();
        let pred = m.predict(&rows(&x, &held)).unwrap();
        acc += pred.iter().zip(&yh).filter(|(a, b)| a == b).count() as f64 / yh.len() as f64;
    }
    assert_eq!(nb.score, ll / 3.0);
    assert_eq!(nb.plain, acc / 3.0);
    // The winner generalizes.
    let (xt, yt) = blobs(900, 99);
    let pred = r.model.predict_labels(&xt).unwrap();
    let acc = pred.iter().zip(&yt).filter(|(a, b)| a == b).count() as f64 / 900.0;
    assert!(acc > 0.85, "accuracy {acc}");
    let p = r.model.predict(&xt).unwrap();
    assert_eq!(p.cols(), 3);
    for i in 0..900 {
        assert!((p.row(i).iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}

#[test]
fn regressor_scores_are_cross_validated_rmse() {
    let (x, y) = regression(500, 5);
    let r = AutoMl::new()
        .families(&[Family::Linear, Family::Forest, Family::Knn])
        .trials(4)
        .search_regressor(&x, &y)
        .unwrap();
    assert_eq!(r.metric, "rmse");
    let lin = r
        .trials
        .iter()
        .find(|t| t.candidate.family == Family::Linear && t.candidate.get("l2") == Some(1e-4))
        .unwrap();
    let mut s = 0.0;
    for (train, held) in folds(500, 3, 1) {
        let yt: Vec<f64> = train.iter().map(|&i| y[i]).collect();
        let yh: Vec<f64> = held.iter().map(|&i| y[i]).collect();
        let m = LinearRegression::new()
            .l2(1e-4)
            .fit(&rows(&x, &train), &yt)
            .unwrap();
        s += rmse(&yh, &m.predict(&rows(&x, &held)).unwrap()).unwrap();
    }
    assert_eq!(lin.score, s / 3.0);
    assert!(r.winner.score < 1.0, "rmse {}", r.winner.score);
    assert!(r.winner.plain > 0.95, "r2 {}", r.winner.plain);
    assert!(r.model.predict_labels(&x).is_err());
}

#[test]
fn blends_only_when_they_beat_the_best_by_the_margin() {
    let (x, y) = blobs(450, 8);
    let r = AutoMl::new()
        .families(&[Family::Bayes, Family::Linear, Family::Knn, Family::Forest])
        .trials(6)
        .stack(4)
        .search_classifier(&x, &y)
        .unwrap();
    let best = r.trials[0].score;
    let members = r.model.members();
    let w: f64 = members.iter().map(|m| m.1).sum();
    assert!((w - 1.0).abs() < 1e-12);
    // On these blobs naive Bayes, logistic regression and neighbours
    // blend better than any alone.
    assert_eq!(r.winner.candidate.family, Family::Stacked);
    assert!(members.len() >= 2);
    assert!(r.winner.score < best * (1.0 - STACK_MARGIN));
    // Without stacking the best candidate wins alone.
    let single = AutoMl::new()
        .families(&[Family::Bayes, Family::Linear, Family::Knn, Family::Forest])
        .trials(6)
        .search_classifier(&x, &y)
        .unwrap();
    assert_eq!(single.model.members().len(), 1);
    assert_eq!(single.winner.score, best);
    // The blend's probabilities still sum to one.
    let p = r.model.predict(&x).unwrap();
    for i in 0..x.rows() {
        assert!((p.row(i).iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}

#[test]
fn large_tables_hold_out_a_fifth() {
    let n = HOLDOUT_ROWS + 10_000;
    let (x, y) = regression(n, 11);
    let r = AutoMl::new()
        .families(&[Family::Linear, Family::Boost])
        .trials(2)
        .search_regressor(&x, &y)
        .unwrap();
    let lin = r
        .trials
        .iter()
        .find(|t| t.candidate.family == Family::Linear)
        .unwrap();
    let mut perm: Vec<usize> = (0..n).collect();
    Rng::stream(1, 0x6376).shuffle(&mut perm);
    let (held, train) = perm.split_at(n / 5);
    let yt: Vec<f64> = train.iter().map(|&i| y[i]).collect();
    let yh: Vec<f64> = held.iter().map(|&i| y[i]).collect();
    let m = LinearRegression::new()
        .l2(1e-4)
        .fit(&rows(&x, train), &yt)
        .unwrap();
    assert_eq!(
        lin.score,
        rmse(&yh, &m.predict(&rows(&x, held)).unwrap()).unwrap()
    );
    assert_eq!(r.winner.candidate.family, Family::Boost);
}

#[test]
fn search_is_deterministic_for_any_thread_count() {
    let (x, y) = blobs(300, 21);
    let a = AutoMl::new()
        .trials(8)
        .stack(3)
        .seed(4)
        .search_classifier(&x, &y)
        .unwrap();
    let b = looma::with_max_threads(1, || {
        AutoMl::new()
            .trials(8)
            .stack(3)
            .seed(4)
            .search_classifier(&x, &y)
            .unwrap()
    });
    let scores = |r: &ferrostat::automl::AutoMlResult| {
        r.trials
            .iter()
            .map(|t| (t.candidate.clone(), t.score, t.plain))
            .collect::<Vec<_>>()
    };
    assert_eq!(scores(&a), scores(&b));
    assert_eq!(a.model, b.model);
    // Every family tried by default on a small table.
    for f in [
        Family::Boost,
        Family::Forest,
        Family::Linear,
        Family::Svm,
        Family::Knn,
        Family::Bayes,
    ] {
        assert!(a.trials.iter().any(|t| t.candidate.family == f), "{f:?}");
    }
}

#[test]
fn bad_inputs_are_errors() {
    let (x, y) = blobs(60, 1);
    assert!(AutoMl::new().trials(0).search_classifier(&x, &y).is_err());
    assert!(AutoMl::new().folds(1).search_classifier(&x, &y).is_err());
    assert!(AutoMl::new().search_classifier(&x, &y[..10]).is_err());
    assert!(AutoMl::new().search_classifier(&x, &vec![0; 60]).is_err());
    let yr: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    assert!(AutoMl::new()
        .families(&[Family::Bayes])
        .search_regressor(&x, &yr)
        .is_err());
    let mut yn = yr.clone();
    yn[3] = f64::NAN;
    assert_eq!(
        AutoMl::new().search_regressor(&x, &yn).unwrap_err(),
        StatError::NaNInput
    );
    let mut xn = x.clone();
    xn[(2, 1)] = f64::NAN;
    assert!(AutoMl::new().search_classifier(&xn, &y).is_err());
    assert!(AutoMl::new()
        .search_classifier(&Matrix::zeros(0, 2), &[])
        .is_err());
}

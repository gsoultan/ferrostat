//! Boosted trees whose levels each ask one question: that they learn less of
//! the noise, when a model gets them, and what they take and refuse.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use ferrostat::StatError;

/// Rows of ten columns in [0, 1), of which five count, and what they come to:
/// Friedman's first function, with noise.
fn friedman(n: usize, seed: u64, noise: f64) -> (Matrix, Vec<f64>) {
    let mut r = Rng::seed_from_u64(seed);
    let x: Vec<f64> = (0..n * 10).map(|_| r.next_f64()).collect();
    let y = (x.as_chunks::<10>().0.iter())
        .map(|x| {
            10.0 * (std::f64::consts::PI * x[0] * x[1]).sin()
                + 20.0 * (x[2] - 0.5).powi(2)
                + 10.0 * x[3]
                + 5.0 * x[4]
                + noise * r.standard_normal()
        })
        .collect();
    (Matrix::from_vec(n, 10, x).unwrap(), y)
}

fn squares(p: &[f64], y: &[f64]) -> f64 {
    p.iter().zip(y).map(|(p, y)| (p - y).powi(2)).sum::<f64>() / y.len() as f64
}

fn fit(m: &GradientBoostingRegressor, x: &Matrix, y: &[f64]) -> FittedGradientBoostingRegressor {
    m.fit(x, y, &mut Rng::seed_from_u64(0)).unwrap()
}

#[test]
fn symmetric_trees_learn_less_of_the_noise() {
    // What the rows would be without noise tells how far off a model is.
    let (xt, yt) = friedman(5_000, 2, 0.0);
    for n in [2_000, 20_000] {
        let (x, y) = friedman(n, 1, 5.0);
        let m = GradientBoostingRegressor::new(300)
            .learning_rate(0.1)
            .linear_leaves(false);
        let error = |on: bool| {
            let m = fit(&m.clone().symmetric(on), &x, &y);
            squares(&m.predict(&xt).unwrap(), &yt)
        };
        let (level, free) = (error(true), error(false));
        assert!(level < 0.8 * free, "{n} rows: {level}, free {free}");
    }
}

#[test]
fn long_models_have_symmetric_trees_and_short_ones_what_predicts_best() {
    let (x, y) = friedman(3_000, 1, 2.0);
    let m = GradientBoostingRegressor::new(200).learning_rate(0.1);
    assert!(fit(&m, &x, &y) == fit(&m.clone().symmetric(true), &x, &y));
    assert!(fit(&m, &x, &y) != fit(&m.clone().symmetric(false), &x, &y));

    // Shorter ones get one of the four kinds, as good as the best or nearly.
    let (xt, yt) = friedman(5_000, 2, 0.0);
    let m = GradientBoostingRegressor::new(60).learning_rate(0.1);
    let error = |m: &GradientBoostingRegressor| {
        let m = fit(m, &x, &y);
        (squares(&m.predict(&xt).unwrap(), &yt), m)
    };
    let (own, model) = error(&m);
    let kinds: Vec<_> = [false, true]
        .into_iter()
        .map(|on| error(&m.clone().symmetric(on)))
        .collect();
    let best = kinds.iter().fold(f64::INFINITY, |a, k| a.min(k.0));
    assert!(kinds.iter().any(|k| k.1 == model));
    assert!(own <= 1.05 * best, "{own}, best {best}");

    // Too few rounds for a trial: trees as they were.
    let m = GradientBoostingRegressor::new(20);
    assert!(fit(&m, &x, &y) == fit(&m.clone().symmetric(false), &x, &y));
}

/// A number, a column with a value missing in every third row, which tells
/// too, and a category of 12 whose amounts are in no order; one column
/// means nothing.
fn mixed(n: usize, seed: u64) -> (Matrix, Vec<f64>) {
    let mut r = Rng::seed_from_u64(seed);
    let mut x = Vec::with_capacity(n * 4);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b, c) = (r.standard_normal(), r.standard_normal(), i * 7 % 12);
        let hole = r.next_f64() < 1.0 / 3.0;
        x.extend([a, if hole { f64::NAN } else { b }, c as f64, r.next_f64()]);
        let part = f64::from([3, 0, 5, 1, 4, 1, 5, 0, 2, 6, 5, 3][c]);
        y.push(a.abs() + if hole { 4.0 } else { b } + part);
    }
    (Matrix::from_vec(n, 4, x).unwrap(), y)
}

#[test]
fn symmetric_trees_split_on_categories_and_missing_values() {
    let ((x, y), (xt, yt)) = (mixed(20_000, 1), mixed(4_000, 2));
    let m = GradientBoostingRegressor::new(200)
        .learning_rate(0.2)
        .categorical(&[Category::codes(2)])
        .symmetric(true);
    let m = fit(&m, &x, &y);
    let error = squares(&m.predict(&xt).unwrap(), &yt);
    assert!(error < 0.02, "{error}");
    let share = m.feature_importances();
    assert!(
        share[3] < 0.01 && share[..3].iter().all(|&s| s > 0.02),
        "{share:?}"
    );
    // A category that no row had is as good as missing.
    assert!(m.predict_one(&[0.0, 0.0, 77.0, 0.5]).unwrap().is_finite());

    let c: Vec<usize> = y
        .iter()
        .map(|&y| (y.max(0.0) as usize / 4).min(2))
        .collect();
    let ct: Vec<usize> = yt
        .iter()
        .map(|&y| (y.max(0.0) as usize / 4).min(2))
        .collect();
    for one in [false, true] {
        let m = GradientBoostingClassifier::new(150)
            .learning_rate(0.2)
            .categorical(&[Category::codes(2)])
            .multi_output_tree(one)
            .symmetric(true)
            .fit(&x, &c, &mut Rng::seed_from_u64(0))
            .unwrap();
        let p = m.predict(&xt).unwrap();
        let right = p.iter().zip(&ct).filter(|(p, y)| p == y).count();
        assert!(right > 3_800, "one tree {one}: {right} of 4000 right");
    }
}

#[test]
fn symmetric_trees_take_every_loss_and_keep_rules() {
    let (x, y) = friedman(6_000, 1, 1.0);
    let (xt, yt) = friedman(3_000, 2, 0.0);
    let spread = {
        let mean = yt.iter().sum::<f64>() / yt.len() as f64;
        squares(&vec![mean; yt.len()], &yt)
    };
    let up: Vec<f64> = y.iter().map(|y| y.max(0.1)).collect();
    let m = GradientBoostingRegressor::new(120)
        .learning_rate(0.2)
        .symmetric(true);
    for loss in [
        Loss::AbsoluteError,
        Loss::Quantile(0.5),
        Loss::Poisson,
        Loss::Gamma,
        Loss::Tweedie(1.5),
    ] {
        let m = fit(&m.clone().loss(loss), &x, &up);
        let error = squares(&m.predict(&xt).unwrap(), &yt);
        assert!(error < 0.1 * spread, "{loss:?}: {error} of {spread}");
    }
    // The fourth column only adds.
    let m = fit(&m.monotone(&[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]), &x, &y);
    let mut row = xt.row(0).to_vec();
    let mut last = f64::NEG_INFINITY;
    for i in 0..=100 {
        row[3] = f64::from(i) / 100.0;
        let p = m.predict_one(&row).unwrap();
        assert!(p >= last, "{p} after {last} at {i}");
        last = p;
    }
}

#[test]
fn symmetric_trees_are_the_same_on_any_number_of_threads() {
    let (x, y) = mixed(40_000, 3);
    for loss in [Loss::SquaredError, Loss::AbsoluteError] {
        let m = GradientBoostingRegressor::new(60)
            .loss(loss)
            .categorical(&[Category::codes(2)])
            .subsample(0.7)
            .colsample_bytree(0.8)
            .symmetric(true);
        assert!(fit(&m, &x, &y) == looma::with_max_threads(1, || fit(&m, &x, &y)));
    }
}

#[test]
fn symmetric_trees_refuse_what_they_cannot_do_and_take_odd_tables() {
    let (x, y) = friedman(300, 1, 1.0);
    let m = GradientBoostingRegressor::new(5).symmetric(true);
    for m in [
        m.clone().max_leaves(8),
        m.clone().colsample_bylevel(0.5),
        m.clone().colsample_bynode(0.5),
    ] {
        assert!(matches!(
            m.fit(&x, &y, &mut Rng::seed_from_u64(0)),
            Err(StatError::InvalidParameter(_))
        ));
        // Unless asked for, they give way to those settings.
        fit(&m.symmetric(false), &x, &y);
    }
    let long = GradientBoostingRegressor::new(100).max_leaves(8);
    fit(&long, &x, &y);

    // One row, one value everywhere, amounts too uneven for whole numbers,
    // and columns that hold nothing.
    let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
    assert_eq!(fit(&m, &one, &[3.0]).predict_one(&[0.0]), Ok(3.0));
    let same = Matrix::from_vec(300, 10, vec![2.0; 3_000]).unwrap();
    assert!(fit(&m, &same, &y)
        .predict_one(&[2.0; 10])
        .unwrap()
        .is_finite());
    let mut far = y.clone();
    far[7] = 1e18;
    assert!(fit(&m, &x, &far)
        .predict(&x)
        .unwrap()
        .iter()
        .all(|p| p.is_finite()));
    let none = Matrix::from_vec(300, 2, vec![f64::NAN; 600]).unwrap();
    assert!(fit(&m, &none, &y)
        .predict(&none)
        .unwrap()
        .iter()
        .all(|p| p.is_finite()));
}

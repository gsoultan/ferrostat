//! Trees with missing values (NaN) and columns of categories: splits
//! checked against exhaustive search, boosting against XGBoost itself, and
//! XGBoost's `colsample_bylevel`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;

include!("reference/xgboost_train.rs");

fn matrix(rows: &[Vec<f64>]) -> Matrix {
    Matrix::from_rows(rows).unwrap()
}

/// The summed squared error of `y` around its mean.
fn sse(y: &[f64]) -> f64 {
    if y.is_empty() {
        return 0.0;
    }
    let m = y.iter().sum::<f64>() / y.len() as f64;
    y.iter().map(|v| (v - m) * (v - m)).sum()
}

/// The training squared error of a fitted model.
fn fitted_sse(p: &[f64], y: &[f64]) -> f64 {
    p.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum()
}

#[test]
fn a_category_split_is_the_best_of_every_set() {
    let mut rng = Rng::seed_from_u64(3);
    for trial in 0..30 {
        let k = 2 + (trial % 7);
        let n = 120;
        let effect: Vec<f64> = (0..k).map(|_| rng.standard_normal() * 3.0).collect();
        let mut rows = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let c = rng.below(k as u64).unwrap() as usize;
            let missing = rng.next_f64() < 0.1;
            rows.push(vec![if missing { f64::NAN } else { c as f64 }]);
            y.push(if missing { 1.0 } else { effect[c] } + rng.standard_normal());
        }
        let x = matrix(&rows);
        let m = DecisionTreeRegressor::new()
            .max_depth(1)
            .categorical(&[Category::codes(0)])
            .fit(&x, &y)
            .unwrap();
        let got = fitted_sse(&m.predict(&x).unwrap(), &y);
        // Every set of categories, with the missing rows on either side.
        let mut best = sse(&y);
        for mask in 0u32..1 << k {
            for miss_left in [false, true] {
                let (mut l, mut r) = (Vec::new(), Vec::new());
                for (row, &t) in rows.iter().zip(&y) {
                    let left = if row[0].is_nan() {
                        miss_left
                    } else {
                        mask >> row[0] as u32 & 1 == 1
                    };
                    if left {
                        l.push(t);
                    } else {
                        r.push(t);
                    }
                }
                if !l.is_empty() && !r.is_empty() {
                    best = best.min(sse(&l) + sse(&r));
                }
            }
        }
        assert!(
            (got - best).abs() <= 1e-9 * (1.0 + best),
            "k={k}: {got} vs {best}"
        );
    }
}

#[test]
fn a_threshold_split_sends_missing_values_to_the_better_side() {
    let mut rng = Rng::seed_from_u64(9);
    for _ in 0..30 {
        let n = 80;
        let mut rows = Vec::new();
        let mut y = Vec::new();
        let shift = rng.standard_normal() * 4.0;
        for _ in 0..n {
            let v = (rng.standard_normal() * 10.0).round();
            let missing = rng.next_f64() < 0.25;
            rows.push(vec![if missing { f64::NAN } else { v }]);
            y.push(if missing { shift } else { v / 4.0 } + rng.standard_normal());
        }
        let x = matrix(&rows);
        let m = DecisionTreeRegressor::new()
            .max_depth(1)
            .fit(&x, &y)
            .unwrap();
        let got = fitted_sse(&m.predict(&x).unwrap(), &y);
        let mut vals: Vec<f64> = rows.iter().map(|r| r[0]).filter(|v| !v.is_nan()).collect();
        vals.sort_by(f64::total_cmp);
        vals.dedup();
        let mut best = sse(&y);
        // Every threshold (and "every value left"), missing either side.
        for &t in vals.iter() {
            for miss_left in [false, true] {
                let (mut l, mut r) = (Vec::new(), Vec::new());
                for (row, &v) in rows.iter().zip(&y) {
                    let left = if row[0].is_nan() {
                        miss_left
                    } else {
                        row[0] <= t
                    };
                    if left {
                        l.push(v);
                    } else {
                        r.push(v);
                    }
                }
                if !l.is_empty() && !r.is_empty() {
                    best = best.min(sse(&l) + sse(&r));
                }
            }
        }
        assert!((got - best).abs() <= 1e-9 * (1.0 + best), "{got} vs {best}");
        // A row missing the feature goes where the training rows went.
        let mut probe = vec![f64::NAN];
        let p = m.predict_one(&probe).unwrap();
        let at = rows.iter().position(|r| r[0].is_nan()).unwrap();
        assert_eq!(p, m.predict_one(&rows[at]).unwrap());
        probe[0] = 0.0;
        assert!(m.predict_one(&probe).is_ok());
    }
}

#[test]
fn boosting_with_missing_values_matches_xgboost() {
    let x = matrix(&TRAIN_X.iter().map(|r| r.to_vec()).collect::<Vec<_>>());
    let mut rng = Rng::seed_from_u64(0);
    let m = GradientBoostingRegressor::new(10)
        .linear_leaves(false)
        .max_depth(3)
        .fit(&x, &REG_Y, &mut rng)
        .unwrap();
    for (i, (p, w)) in m.predict(&x).unwrap().iter().zip(&REG_MARGIN).enumerate() {
        assert!(
            (p - w).abs() < 2e-5 * (1.0 + w.abs()),
            "row {i}: {p} vs {w}"
        );
    }
    let yb: Vec<usize> = BIN_Y.iter().map(|&v| v as usize).collect();
    let c = GradientBoostingClassifier::new(10)
        .linear_leaves(false)
        .max_depth(3)
        .fit(&x, &yb, &mut rng)
        .unwrap();
    let p = c.predict_proba(&x).unwrap();
    for (i, w) in BIN_MARGIN.iter().enumerate() {
        let margin = (p[(i, 1)] / p[(i, 0)]).ln();
        assert!(
            (margin - w).abs() < 2e-5 * (1.0 + w.abs()),
            "row {i}: {margin} vs {w}"
        );
    }
}

#[test]
fn one_hot_runs_grow_as_their_codes_do() {
    let mut rng = Rng::seed_from_u64(4);
    let n = 300;
    let (mut coded, mut hot, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let c = rng.below(5).unwrap() as usize;
        let a = rng.standard_normal();
        let missing = rng.next_f64() < 0.1;
        coded.push(vec![a, if missing { f64::NAN } else { c as f64 }]);
        let mut h = vec![a, 0.0, 0.0, 0.0, 0.0, 0.0];
        if !missing {
            h[1 + c] = 1.0;
        }
        hot.push(h);
        y.push(a + [0.0, 3.0, -1.0, 3.0, 2.0][c] + rng.standard_normal() * 0.1);
    }
    let (xc, xh) = (matrix(&coded), matrix(&hot));
    let a = GradientBoostingRegressor::new(20)
        .categorical(&[Category::codes(1)])
        .fit(&xc, &y, &mut Rng::seed_from_u64(1))
        .unwrap();
    let b = GradientBoostingRegressor::new(20)
        .categorical(&[Category::one_hot(1, 5)])
        .fit(&xh, &y, &mut Rng::seed_from_u64(1))
        .unwrap();
    assert_eq!(a.predict(&xc).unwrap(), b.predict(&xh).unwrap());
    // The categories help: a model without them fits worse in as many rounds.
    let plain = GradientBoostingRegressor::new(3)
        .max_depth(1)
        .fit(&xc, &y, &mut Rng::seed_from_u64(1))
        .unwrap();
    let cat = GradientBoostingRegressor::new(3)
        .max_depth(1)
        .categorical(&[Category::codes(1)])
        .fit(&xc, &y, &mut Rng::seed_from_u64(1))
        .unwrap();
    assert!(
        fitted_sse(&cat.predict(&xc).unwrap(), &y) < fitted_sse(&plain.predict(&xc).unwrap(), &y)
    );
    // Forests and classifiers take categories too.
    let labels: Vec<usize> = y.iter().map(|&v| usize::from(v > 1.0)).collect();
    let f = RandomForestClassifier::new(10)
        .categorical(&[Category::one_hot(1, 5)])
        .fit(&xh, &labels, &mut Rng::seed_from_u64(2))
        .unwrap();
    let acc = f
        .predict(&xh)
        .unwrap()
        .iter()
        .zip(&labels)
        .filter(|(a, b)| a == b)
        .count() as f64
        / n as f64;
    assert!(acc > 0.9, "{acc}");
}

#[test]
fn bad_categories_are_refused() {
    let x = matrix(&[vec![0.0, 1.5], vec![1.0, 2.0], vec![0.0, 3.0]]);
    let y = [1.0, 2.0, 3.0];
    let fit =
        |cats: &[Category], x: &Matrix| DecisionTreeRegressor::new().categorical(cats).fit(x, &y);
    assert!(fit(&[Category::codes(1)], &x).is_err()); // 1.5 is no code
    assert!(fit(&[Category::codes(2)], &x).is_err()); // past the last column
    assert!(fit(&[Category::one_hot(0, 3)], &x).is_err()); // too wide
    assert!(fit(&[Category::codes(0), Category::one_hot(0, 2)], &x).is_err()); // twice
    let big = matrix(&[vec![255.0], vec![0.0]]);
    assert!(DecisionTreeRegressor::new()
        .categorical(&[Category::codes(0)])
        .fit(&big, &[1.0, 2.0])
        .is_err());
    assert!(fit(&[Category::codes(0)], &x).is_ok());
    let inf = matrix(&[vec![f64::INFINITY], vec![0.0]]);
    assert!(DecisionTreeRegressor::new().fit(&inf, &[1.0, 2.0]).is_err());
}

#[test]
fn colsample_bylevel_draws_features_per_depth() {
    let mut rng = Rng::seed_from_u64(8);
    let rows: Vec<Vec<f64>> = (0..400)
        .map(|_| (0..8).map(|_| rng.standard_normal()).collect())
        .collect();
    let y: Vec<f64> = rows.iter().map(|r| r.iter().sum::<f64>()).collect();
    let x = matrix(&rows);
    let fit = |f: f64, seed: u64| {
        GradientBoostingRegressor::new(15)
            .colsample_bylevel(f)
            .fit(&x, &y, &mut Rng::seed_from_u64(seed))
            .unwrap()
            .predict(&x)
            .unwrap()
    };
    let base = GradientBoostingRegressor::new(15)
        .fit(&x, &y, &mut Rng::seed_from_u64(1))
        .unwrap()
        .predict(&x)
        .unwrap();
    assert_eq!(fit(1.0, 1), base);
    let a = fit(0.25, 1);
    assert_eq!(a, fit(0.25, 1));
    assert_ne!(a, base);
    assert_ne!(a, fit(0.25, 2));
    assert!(fitted_sse(&a, &y) < 0.5 * sse(&y));
    assert!(GradientBoostingRegressor::new(2)
        .colsample_bylevel(0.0)
        .fit(&x, &y, &mut rng)
        .is_err());
    // With by-node sampling on top of it.
    let b = GradientBoostingRegressor::new(15)
        .colsample_bylevel(0.5)
        .colsample_bynode(0.5)
        .fit(&x, &y, &mut Rng::seed_from_u64(1))
        .unwrap();
    assert!(fitted_sse(&b.predict(&x).unwrap(), &y) < 0.5 * sse(&y));
}

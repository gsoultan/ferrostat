//! Trees and tree ensembles: decision trees are checked split for split
//! against a direct, exact CART written here; boosting against XGBoost's
//! closed-form leaf values; forests and boosting for determinism across
//! thread counts; and every model against invalid input.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_arguments
)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use ferrostat::StatError;

// ---------------------------------------------------------------------------
// A plain exact CART: every midpoint of every feature at every node, the
// first feature and lowest threshold on ties, depth-first.

enum RefNode {
    Leaf(Vec<f64>),
    Split(usize, f64, Box<RefNode>, Box<RefNode>),
}

impl RefNode {
    fn predict(&self, row: &[f64]) -> &[f64] {
        match self {
            RefNode::Leaf(v) => v,
            RefNode::Split(f, t, l, r) => {
                if row[*f] <= *t {
                    l.predict(row)
                } else {
                    r.predict(row)
                }
            }
        }
    }
    fn leaves(&self) -> usize {
        match self {
            RefNode::Leaf(_) => 1,
            RefNode::Split(_, _, l, r) => l.leaves() + r.leaves(),
        }
    }
}

/// Node statistics as the library sums them: `[n, per-class counts]` for
/// classification, `[n, Σ(y−ȳ), Σ(y−ȳ)²]` for regression.
fn ref_stats(rows: &[usize], s: &dyn Fn(usize) -> Vec<f64>) -> Vec<f64> {
    let mut t = s(rows[0]);
    t.iter_mut().for_each(|v| *v = 0.0);
    for &i in rows {
        for (a, b) in t.iter_mut().zip(s(i)) {
            *a += b;
        }
    }
    t
}

fn ref_grow(
    x: &Matrix,
    rows: Vec<usize>,
    depth: usize,
    max_depth: usize,
    stat: &dyn Fn(usize) -> Vec<f64>,
    score: &dyn Fn(&[f64]) -> f64,
    pure: &dyn Fn(&[f64]) -> bool,
    leaf: &dyn Fn(&[f64]) -> Vec<f64>,
) -> RefNode {
    let total = ref_stats(&rows, stat);
    if depth >= max_depth || rows.len() < 2 || pure(&total) {
        return RefNode::Leaf(leaf(&total));
    }
    let parent = score(&total);
    let mut best: Option<(f64, usize, f64)> = None;
    for f in 0..x.cols() {
        let mut vals: Vec<f64> = rows.iter().map(|&i| x[(i, f)]).collect();
        vals.sort_by(f64::total_cmp);
        vals.dedup();
        let mut feat_best: Option<(f64, f64)> = None;
        for w in vals.windows(2) {
            let t = w[0] + (w[1] - w[0]) * 0.5;
            let left: Vec<usize> = rows.iter().copied().filter(|&i| x[(i, f)] <= t).collect();
            let right: Vec<usize> = rows.iter().copied().filter(|&i| x[(i, f)] > t).collect();
            let gain = score(&ref_stats(&left, stat)) + score(&ref_stats(&right, stat)) - parent;
            if feat_best.is_none_or(|b| gain > b.0) {
                feat_best = Some((gain, t));
            }
        }
        if let Some((g, t)) = feat_best {
            if best.is_none_or(|b| g > b.0) {
                best = Some((g, f, t));
            }
        }
    }
    let Some((_, f, t)) = best else {
        return RefNode::Leaf(leaf(&total));
    };
    let (l, r): (Vec<usize>, Vec<usize>) = rows.iter().partition(|&&i| x[(i, f)] <= t);
    RefNode::Split(
        f,
        t,
        Box::new(ref_grow(
            x,
            l,
            depth + 1,
            max_depth,
            stat,
            score,
            pure,
            leaf,
        )),
        Box::new(ref_grow(
            x,
            r,
            depth + 1,
            max_depth,
            stat,
            score,
            pure,
            leaf,
        )),
    )
}

fn data(n: usize, d: usize, seed: u64) -> Matrix {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(n, d);
    rng.fill_standard_normal(x.as_mut_slice());
    x
}

fn classes(x: &Matrix, k: usize) -> Vec<usize> {
    (0..x.rows())
        .map(|i| {
            let s = x[(i, 0)] + 0.7 * x[(i, 1)] * x[(i, 2)] - 0.4 * x[(i, 3)];
            ((s + 2.0).max(0.0) * k as f64 / 4.0).min(k as f64 - 1.0) as usize
        })
        .collect()
}

#[test]
fn classification_tree_matches_exact_cart() {
    // 200 rows: every feature has fewer distinct values than bins, so the
    // binned tree must equal exact CART.
    let x = data(200, 5, 1);
    let k = 3;
    let y = classes(&x, k);
    let queries = data(500, 5, 2);
    for (crit, depth) in [
        (ClassCriterion::Gini, usize::MAX),
        (ClassCriterion::Gini, 4),
        (ClassCriterion::Entropy, usize::MAX),
    ] {
        let stat = |i: usize| {
            let mut s = vec![0.0; 1 + k];
            s[0] = 1.0;
            s[1 + y[i]] = 1.0;
            s
        };
        let score = |s: &[f64]| -> f64 {
            match crit {
                ClassCriterion::Gini => s[1..].iter().map(|c| c * c).sum::<f64>() / s[0],
                ClassCriterion::Entropy => s[1..]
                    .iter()
                    .filter(|&&c| c > 0.0)
                    .map(|&c| c * (c / s[0]).log2())
                    .sum(),
            }
        };
        let pure = |s: &[f64]| s[1..].iter().any(|&c| c >= s[0]);
        let leaf = |s: &[f64]| s[1..].iter().map(|c| c / s[0]).collect::<Vec<_>>();
        let reference = ref_grow(
            &x,
            (0..200).collect(),
            0,
            depth,
            &stat,
            &score,
            &pure,
            &leaf,
        );

        let mut m = DecisionTreeClassifier::new().criterion(crit);
        if depth != usize::MAX {
            m = m.max_depth(depth);
        }
        let fitted = m.fit(&x, &y).unwrap();
        assert_eq!(
            fitted.n_leaves(),
            reference.leaves(),
            "{crit:?} depth {depth}"
        );
        let proba = fitted.predict_proba(&queries).unwrap();
        for i in 0..queries.rows() {
            assert_eq!(
                proba.row(i),
                reference.predict(queries.row(i)),
                "{crit:?} row {i}"
            );
        }
        if depth == usize::MAX {
            assert_eq!(
                fitted.predict(&x).unwrap(),
                y,
                "fully grown tree fits its data"
            );
        }
        let imp: f64 = fitted.feature_importances().iter().sum();
        assert!((imp - 1.0).abs() < 1e-12);
    }
}

#[test]
fn regression_tree_matches_exact_cart() {
    let x = data(150, 4, 3);
    let y: Vec<f64> = (0..150)
        .map(|i| (x[(i, 0)] * 2.0).sin() + x[(i, 1)] * x[(i, 2)] + 100.0)
        .collect();
    let mean = y.iter().sum::<f64>() / 150.0;
    let mean = mean + y.iter().map(|v| v - mean).sum::<f64>() / 150.0;
    let stat = |i: usize| {
        let c = y[i] - mean;
        vec![1.0, c, c * c]
    };
    let score = |s: &[f64]| s[1] * s[1] / s[0];
    let pure = |s: &[f64]| s[2] - s[1] * s[1] / s[0] <= 1e-13 * s[2];
    let leaf = |s: &[f64]| vec![mean + s[1] / s[0]];
    let queries = data(400, 4, 4);
    for depth in [1, 3, 5] {
        let reference = ref_grow(
            &x,
            (0..150).collect(),
            0,
            depth,
            &stat,
            &score,
            &pure,
            &leaf,
        );
        let fitted = DecisionTreeRegressor::new()
            .max_depth(depth)
            .fit(&x, &y)
            .unwrap();
        assert_eq!(fitted.n_leaves(), reference.leaves(), "depth {depth}");
        let p = fitted.predict(&queries).unwrap();
        for i in 0..queries.rows() {
            let r = reference.predict(queries.row(i))[0];
            assert!(
                (p[i] - r).abs() <= 1e-12 * r.abs(),
                "depth {depth} row {i}: {} vs {r}",
                p[i]
            );
        }
    }
    // Fully grown on distinct rows: the training targets come back.
    let full = DecisionTreeRegressor::new().fit(&x, &y).unwrap();
    for (p, t) in full.predict(&x).unwrap().iter().zip(&y) {
        assert!((p - t).abs() <= 1e-12 * t.abs());
    }
}

#[test]
fn tree_limits_are_respected() {
    let x = data(2_000, 6, 5);
    let y = classes(&x, 4);
    let m = DecisionTreeClassifier::new()
        .max_leaves(10)
        .min_samples_leaf(20)
        .fit(&x, &y)
        .unwrap();
    assert!(m.n_leaves() <= 10);
    let m = DecisionTreeClassifier::new()
        .max_depth(3)
        .fit(&x, &y)
        .unwrap();
    assert!(m.depth() <= 3 && m.n_leaves() <= 8);
    // min_samples_leaf: a fully grown tree with leaves of ≥ 50 rows has at
    // most n / 50 leaves.
    let m = DecisionTreeClassifier::new()
        .min_samples_leaf(50)
        .fit(&x, &y)
        .unwrap();
    assert!(m.n_leaves() <= 40);
    // Coarse bins still give a valid tree.
    let m = DecisionTreeClassifier::new()
        .max_bins(4)
        .fit(&x, &y)
        .unwrap();
    assert!(m.n_leaves() >= 2);
}

#[test]
fn random_forest_learns_and_is_deterministic() {
    let x = data(3_000, 8, 6);
    let y = classes(&x, 3);
    let (xt, yt) = (data(1_000, 8, 7), classes(&data(1_000, 8, 7), 3));
    let fit = || {
        RandomForestClassifier::new(40)
            .fit(&x, &y, &mut Rng::seed_from_u64(9))
            .unwrap()
    };
    let rf = fit();
    let one = looma::with_max_threads(1, fit);
    assert_eq!(rf, one, "forest depends on the thread count");
    let acc = ferrostat::metrics::accuracy(&yt, &rf.predict(&xt).unwrap()).unwrap();
    let tree = DecisionTreeClassifier::new().fit(&x, &y).unwrap();
    let tree_acc = ferrostat::metrics::accuracy(&yt, &tree.predict(&xt).unwrap()).unwrap();
    assert!(
        acc > 0.8 && acc > tree_acc,
        "forest {acc} vs tree {tree_acc}"
    );
    let p = rf.predict_proba(&xt).unwrap();
    for i in 0..xt.rows() {
        assert!((p.row(i).iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    let t: Vec<f64> = (0..3_000)
        .map(|i| x[(i, 0)] * 2.0 + x[(i, 1)].abs())
        .collect();
    let rfr = RandomForestRegressor::new(30)
        .max_features(MaxFeatures::Fraction(0.5))
        .fit(&x, &t, &mut Rng::seed_from_u64(1))
        .unwrap();
    let pred = rfr.predict(&xt).unwrap();
    let truth: Vec<f64> = (0..1_000)
        .map(|i| xt[(i, 0)] * 2.0 + xt[(i, 1)].abs())
        .collect();
    assert!(ferrostat::metrics::r2(&truth, &pred).unwrap() > 0.9);
}

#[test]
fn boosting_matches_closed_form_leaves() {
    // One feature, two groups. With depth 1 the tree splits between the
    // groups, and XGBoost's leaf value is −T_α(G)/(H + λ), with G and H the
    // sums of gradients (f − y) and Hessians (1) at the base score ȳ.
    let x = Matrix::from_rows(&(0..10).map(|i| vec![i as f64]).collect::<Vec<_>>()).unwrap();
    let y = [1.0, 2.0, 1.5, 1.0, 2.5, 8.0, 9.0, 7.5, 8.5, 9.5];
    let (lambda, alpha, eta) = (2.0, 0.5, 0.7);
    let m = GradientBoostingRegressor::new(1)
        .linear_leaves(false)
        .max_depth(1)
        .lambda(lambda)
        .alpha(alpha)
        .learning_rate(eta)
        .fit(&x, &y, &mut Rng::seed_from_u64(0))
        .unwrap();
    let base = y.iter().sum::<f64>() / 10.0;
    let leaf = |ys: &[f64]| {
        let g: f64 = ys.iter().map(|v| base - v).sum();
        let t = g.signum() * (g.abs() - alpha).max(0.0);
        -t / (ys.len() as f64 + lambda)
    };
    let (wl, wr) = (leaf(&y[..5]), leaf(&y[5..]));
    let p = m.predict(&x).unwrap();
    for i in 0..10 {
        let want = base + eta * if i < 5 { wl } else { wr };
        assert!((p[i] - want).abs() < 1e-12, "{i}: {} vs {want}", p[i]);
    }

    // With λ = 0, one round at rate 1 is a regression stump.
    let x = data(300, 3, 8);
    let t: Vec<f64> = (0..300).map(|i| x[(i, 1)].powi(3) + x[(i, 2)]).collect();
    let gb = GradientBoostingRegressor::new(1)
        .linear_leaves(false)
        .max_depth(1)
        .lambda(0.0)
        .learning_rate(1.0)
        .fit(&x, &t, &mut Rng::seed_from_u64(0))
        .unwrap();
    let stump = DecisionTreeRegressor::new()
        .max_depth(1)
        .fit(&x, &t)
        .unwrap();
    for (a, b) in gb
        .predict(&x)
        .unwrap()
        .iter()
        .zip(stump.predict(&x).unwrap())
    {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
}

#[test]
fn boosting_classifies_and_respects_its_settings() {
    let x = data(4_000, 6, 10);
    let y2: Vec<usize> = classes(&x, 2);
    let y3 = classes(&x, 3);
    let xt = data(1_000, 6, 11);
    let (yt2, yt3) = (classes(&xt, 2), classes(&xt, 3));
    let mut rng = Rng::seed_from_u64(3);
    let b = GradientBoostingClassifier::new(100)
        .learning_rate(0.2)
        .max_depth(4)
        .fit(&x, &y2, &mut rng)
        .unwrap();
    let m = GradientBoostingClassifier::new(100)
        .learning_rate(0.2)
        .max_depth(4)
        .subsample(0.8)
        .colsample_bytree(0.8)
        .colsample_bynode(0.8)
        .fit(&x, &y3, &mut rng)
        .unwrap();
    let acc2 = ferrostat::metrics::accuracy(&yt2, &b.predict(&xt).unwrap()).unwrap();
    let acc3 = ferrostat::metrics::accuracy(&yt3, &m.predict(&xt).unwrap()).unwrap();
    assert!(acc2 > 0.9 && acc3 > 0.85, "{acc2} {acc3}");
    let p = m.predict_proba(&xt).unwrap();
    for i in 0..xt.rows() {
        assert!((p.row(i).iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    // Early stopping keeps fewer rounds on noisy labels.
    let noisy: Vec<usize> = y2
        .iter()
        .enumerate()
        .map(|(i, &c)| if i % 4 == 0 { 1 - c } else { c })
        .collect();
    let es = GradientBoostingClassifier::new(500)
        .early_stopping(10)
        .fit_with_validation(&x, &noisy, &xt, &yt2, &mut rng)
        .unwrap();
    assert!(es.n_rounds() < 500, "{}", es.n_rounds());

    // Monotone: predictions never fall as feature 0 rises.
    let t: Vec<f64> = (0..4_000)
        .map(|i| (3.0 * x[(i, 0)]).sin() + x[(i, 0)] + x[(i, 1)])
        .collect();
    let mono = GradientBoostingRegressor::new(60)
        .monotone(&[1, 0, 0, 0, 0, 0])
        .fit(&x, &t, &mut rng)
        .unwrap();
    for base in 0..20 {
        let mut row = xt.row(base).to_vec();
        let mut last = f64::NEG_INFINITY;
        for s in 0..200 {
            row[0] = -4.0 + s as f64 * 0.04;
            let v = mono.predict_one(&row).unwrap();
            assert!(v >= last - 1e-12, "fell at {}", row[0]);
            last = v;
        }
    }
}

#[test]
fn boosting_losses_fit_their_targets() {
    let x = data(5_000, 4, 12);
    let mut rng = Rng::seed_from_u64(5);
    // Quantile 0.9: about 90% of training targets fall at or below.
    let t: Vec<f64> = (0..5_000)
        .map(|i| x[(i, 0)] + rng.standard_normal() * (1.0 + x[(i, 1)].abs()))
        .collect();
    let q = GradientBoostingRegressor::new(100)
        .loss(Loss::Quantile(0.9))
        .learning_rate(0.1)
        .max_depth(3)
        .fit(&x, &t, &mut rng)
        .unwrap();
    let p = q.predict(&x).unwrap();
    let cover = p.iter().zip(&t).filter(|(p, t)| t <= p).count() as f64 / 5_000.0;
    assert!((cover - 0.9).abs() < 0.03, "coverage {cover}");

    // Poisson counts: positive predictions close to the true rate.
    let rate: Vec<f64> = (0..5_000).map(|i| (0.5 * x[(i, 0)] + 0.3).exp()).collect();
    let counts: Vec<f64> = rate
        .iter()
        .map(|&r| {
            // Knuth's Poisson sampler.
            let (l, mut k, mut p) = ((-r).exp(), 0.0, 1.0);
            loop {
                p *= rng.next_f64();
                if p <= l {
                    break k;
                }
                k += 1.0;
            }
        })
        .collect();
    for loss in [Loss::Poisson, Loss::Tweedie(1.5)] {
        let m = GradientBoostingRegressor::new(200)
            .loss(loss)
            .learning_rate(0.1)
            .max_depth(3)
            .fit(&x, &counts, &mut rng)
            .unwrap();
        let p = m.predict(&x).unwrap();
        assert!(p.iter().all(|&v| v > 0.0));
        let err = p
            .iter()
            .zip(&rate)
            .map(|(a, b)| (a / b).ln().abs())
            .sum::<f64>()
            / 5_000.0;
        assert!(err < 0.15, "{loss:?}: mean log error {err}");
    }
    let pos: Vec<f64> = rate
        .iter()
        .map(|r| r * (1.0 + 0.1 * rng.standard_normal().abs()))
        .collect();
    let g = GradientBoostingRegressor::new(100)
        .loss(Loss::Gamma)
        .fit(&x, &pos, &mut rng)
        .unwrap();
    assert!(g.predict(&x).unwrap().iter().all(|&v| v > 0.0));
    let a = GradientBoostingRegressor::new(50)
        .loss(Loss::AbsoluteError)
        .fit(&x, &t, &mut rng)
        .unwrap();
    let pa = a.predict(&x).unwrap();
    let below = pa.iter().zip(&t).filter(|(p, t)| t <= p).count() as f64 / 5_000.0;
    assert!((below - 0.5).abs() < 0.05, "median coverage {below}");
}

#[test]
fn isolation_forest_flags_outliers() {
    let mut x = data(2_000, 3, 13);
    for i in 0..20 {
        for j in 0..3 {
            x[(i, j)] = 8.0 + i as f64; // far from the normal cloud
        }
    }
    let m = IsolationForest::new(200)
        .fit(&x, &mut Rng::seed_from_u64(1))
        .unwrap();
    let flags = m.predict(&x).unwrap();
    assert!(flags[..20].iter().all(|&f| f));
    let mut s = vec![0.0; 2_000];
    m.score_samples_into(&x, &mut s).unwrap();
    assert!(s.iter().all(|&v| (-1.0..0.0).contains(&v)));
    let worst_normal = s[20..].iter().copied().fold(f64::INFINITY, f64::min);
    assert!(s[..20].iter().all(|&v| v < worst_normal + 0.05));

    let c = IsolationForest::new(100)
        .contamination(0.05)
        .fit(&x, &mut Rng::seed_from_u64(2))
        .unwrap();
    let share = c.predict(&x).unwrap().iter().filter(|&&f| f).count() as f64 / 2_000.0;
    assert!((share - 0.05).abs() < 0.005, "{share}");
    let one = looma::with_max_threads(1, || {
        IsolationForest::new(100)
            .contamination(0.05)
            .fit(&x, &mut Rng::seed_from_u64(2))
            .unwrap()
    });
    assert_eq!(c, one);
}

#[test]
fn big_fits_do_not_depend_on_the_thread_count() {
    let x = data(60_000, 10, 14);
    let y = classes(&x, 3);
    let t: Vec<f64> = (0..60_000)
        .map(|i| x[(i, 0)] * x[(i, 1)] + x[(i, 2)])
        .collect();
    let fit = || {
        let mut rng = Rng::seed_from_u64(4);
        (
            GradientBoostingClassifier::new(10)
                .subsample(0.7)
                .colsample_bynode(0.6)
                .fit(&x, &y, &mut rng)
                .unwrap(),
            GradientBoostingRegressor::new(10)
                .max_leaves(31)
                .max_depth(12)
                .fit(&x, &t, &mut rng)
                .unwrap(),
            DecisionTreeRegressor::new()
                .max_depth(10)
                .fit(&x, &t)
                .unwrap(),
            RandomForestRegressor::new(4)
                .max_depth(8)
                .fit(&x, &t, &mut rng)
                .unwrap(),
        )
    };
    let many = fit();
    let one = looma::with_max_threads(1, fit);
    assert!(many == one, "fits differ between 1 thread and many");
}

#[test]
fn tree_inputs_are_checked() {
    let x = data(50, 3, 15);
    let y: Vec<usize> = (0..50).map(|i| i % 2).collect();
    let t: Vec<f64> = (0..50).map(|i| i as f64).collect();
    let mut rng = Rng::seed_from_u64(0);
    let mut nan = x.clone();
    nan[(3, 1)] = f64::NAN;
    let mut inf = x.clone();
    inf[(3, 1)] = f64::INFINITY;
    let empty = Matrix::zeros(0, 3);

    // NaN in a feature is a missing value; ±∞ is refused.
    assert!(DecisionTreeClassifier::new().fit(&nan, &y).is_ok());
    assert!(DecisionTreeClassifier::new().fit(&inf, &y).is_err());
    assert!(DecisionTreeRegressor::new().fit(&inf, &t).is_err());
    assert_eq!(
        DecisionTreeRegressor::new().fit(&empty, &[]),
        Err(StatError::EmptyInput)
    );
    assert!(DecisionTreeClassifier::new().fit(&x, &y[..10]).is_err());
    assert!(DecisionTreeClassifier::new().fit(&x, &vec![0; 50]).is_err());
    assert!(DecisionTreeClassifier::new()
        .max_bins(1)
        .fit(&x, &y)
        .is_err());
    assert!(DecisionTreeClassifier::new()
        .max_bins(257)
        .fit(&x, &y)
        .is_err());
    assert!(DecisionTreeClassifier::new()
        .min_samples_leaf(0)
        .fit(&x, &y)
        .is_err());
    assert!(DecisionTreeClassifier::new()
        .max_leaves(1)
        .fit(&x, &y)
        .is_err());
    assert!(DecisionTreeClassifier::new()
        .max_features(MaxFeatures::Fraction(1.5))
        .fit(&x, &y)
        .is_err());
    assert!(RandomForestClassifier::new(0)
        .fit(&x, &y, &mut rng)
        .is_err());
    let mut tn = t.clone();
    tn[0] = f64::NAN;
    assert_eq!(
        RandomForestRegressor::new(3).fit(&x, &tn, &mut rng),
        Err(StatError::NaNInput)
    );
    assert!(GradientBoostingRegressor::new(0)
        .fit(&x, &t, &mut rng)
        .is_err());
    assert!(GradientBoostingRegressor::new(5)
        .learning_rate(0.0)
        .fit(&x, &t, &mut rng)
        .is_err());
    assert!(GradientBoostingRegressor::new(5)
        .subsample(0.0)
        .fit(&x, &t, &mut rng)
        .is_err());
    assert!(GradientBoostingRegressor::new(5)
        .monotone(&[1])
        .fit(&x, &t, &mut rng)
        .is_err());
    assert!(GradientBoostingRegressor::new(5)
        .monotone(&[2, 0, 0])
        .fit(&x, &t, &mut rng)
        .is_err());
    assert!(GradientBoostingRegressor::new(5)
        .loss(Loss::Quantile(1.0))
        .fit(&x, &t, &mut rng)
        .is_err());
    assert!(GradientBoostingRegressor::new(5)
        .loss(Loss::Tweedie(2.5))
        .fit(&x, &t, &mut rng)
        .is_err());
    let neg: Vec<f64> = t.iter().map(|v| v - 10.0).collect();
    assert!(GradientBoostingRegressor::new(5)
        .loss(Loss::Poisson)
        .fit(&x, &neg, &mut rng)
        .is_err());
    assert!(GradientBoostingRegressor::new(5)
        .loss(Loss::Gamma)
        .fit(&x, &t, &mut rng)
        .is_err()); // has a 0
    assert!(GradientBoostingClassifier::new(5)
        .pos_weight(-1.0)
        .fit(&x, &y, &mut rng)
        .is_err());
    assert!(IsolationForest::new(0).fit(&x, &mut rng).is_err());
    assert!(IsolationForest::new(5)
        .contamination(0.7)
        .fit(&x, &mut rng)
        .is_err());

    // Prediction checks shapes and values.
    let m = DecisionTreeClassifier::new().fit(&x, &y).unwrap();
    assert!(m.predict(&data(5, 2, 1)).is_err());
    assert!(m.predict(&nan).is_ok());
    assert!(m.predict(&inf).is_err());
    let mut out = vec![0usize; 3];
    assert!(m.predict_into(&x, &mut out).is_err());
    let mut proba = Matrix::zeros(50, 3);
    assert!(m.predict_proba_into(&x, &mut proba).is_err());

    // Degenerate but valid data: constant features, one row, huge values.
    let constant = Matrix::filled(30, 2, 4.0);
    let yc: Vec<usize> = (0..30).map(|i| i % 2).collect();
    let m = DecisionTreeClassifier::new().fit(&constant, &yc).unwrap();
    assert_eq!(m.n_leaves(), 1);
    let one = Matrix::from_rows(&[vec![1.0, 2.0]]).unwrap();
    let r = DecisionTreeRegressor::new().fit(&one, &[5.0]).unwrap();
    assert_eq!(r.predict(&one).unwrap(), [5.0]);
    let huge =
        Matrix::from_rows(&[vec![-1e308], vec![1e308], vec![f64::MAX], vec![-f64::MAX]]).unwrap();
    let r = DecisionTreeRegressor::new()
        .fit(&huge, &[1.0, 2.0, 3.0, 4.0])
        .unwrap();
    assert_eq!(r.predict(&huge).unwrap(), [1.0, 2.0, 3.0, 4.0]);
    let g = GradientBoostingRegressor::new(5).fit(&huge, &[1e300, -1e300, 0.0, 1.0], &mut rng);
    if let Ok(g) = g {
        assert!(g.predict(&huge).unwrap().iter().all(|v| v.is_finite()));
    }
    let iso = IsolationForest::new(10).fit(&constant, &mut rng).unwrap();
    assert!(iso.predict(&constant).unwrap().iter().all(|&f| !f));
}

/// Splits rows `0..n` into two shares by parity.
fn halves(x: &Matrix, n: usize) -> (Matrix, Matrix) {
    let rows = |odd: usize| {
        let r: Vec<Vec<f64>> = (0..n)
            .filter(|i| i % 2 == odd)
            .map(|i| x.row(i).to_vec())
            .collect();
        Matrix::from_rows(&r).unwrap()
    };
    (rows(0), rows(1))
}

#[test]
fn merged_models_answer_with_the_weighted_mean() {
    let n = 600;
    let x = data(n, 5, 31);
    let (xa, xb) = halves(&x, n);
    let y: Vec<f64> = (0..n).map(|i| x[(i, 0)] * 2.0 + x[(i, 1)].sin()).collect();
    let ya: Vec<f64> = y.iter().step_by(2).copied().collect();
    let yb: Vec<f64> = y.iter().skip(1).step_by(2).copied().collect();
    let c = classes(&x, 3);
    let ca: Vec<usize> = c.iter().step_by(2).copied().collect();
    let cb: Vec<usize> = c.iter().skip(1).step_by(2).copied().collect();
    let w = [1.0, 3.0];
    let mix = |a: f64, b: f64| 0.25 * a + 0.75 * b;
    let mut rng = Rng::seed_from_u64(2);

    // Forests: 10 trees and 25 trees.
    let fa = RandomForestRegressor::new(10)
        .fit(&xa, &ya, &mut rng)
        .unwrap();
    let fb = RandomForestRegressor::new(25)
        .fit(&xb, &yb, &mut rng)
        .unwrap();
    let m = FittedRandomForestRegressor::merge(&[&fa, &fb], Some(&w)).unwrap();
    let (pa, pb, pm) = (
        fa.predict(&x).unwrap(),
        fb.predict(&x).unwrap(),
        m.predict(&x).unwrap(),
    );
    for i in 0..n {
        assert!((pm[i] - mix(pa[i], pb[i])).abs() < 1e-12);
    }
    let s: f64 = m.feature_importances().iter().sum();
    assert!((s - 1.0).abs() < 1e-12);
    let one = FittedRandomForestRegressor::merge(&[&fa], None).unwrap();
    assert_eq!(one.predict(&x).unwrap(), pa);

    let ga = RandomForestClassifier::new(10)
        .fit(&xa, &ca, &mut rng)
        .unwrap();
    let gb = RandomForestClassifier::new(15)
        .fit(&xb, &cb, &mut rng)
        .unwrap();
    let m = FittedRandomForestClassifier::merge(&[&ga, &gb], Some(&w)).unwrap();
    let (qa, qb, qm) = (
        ga.predict_proba(&x).unwrap(),
        gb.predict_proba(&x).unwrap(),
        m.predict_proba(&x).unwrap(),
    );
    for (i, ((a, b), q)) in qa
        .as_slice()
        .iter()
        .zip(qb.as_slice())
        .zip(qm.as_slice())
        .enumerate()
    {
        assert!((q - mix(*a, *b)).abs() < 1e-12, "{i}");
    }

    // Boosting: the raw scores average.
    let ba = GradientBoostingRegressor::new(20)
        .fit(&xa, &ya, &mut rng)
        .unwrap();
    let bb = GradientBoostingRegressor::new(35)
        .fit(&xb, &yb, &mut rng)
        .unwrap();
    let m = FittedGradientBoostingRegressor::merge(&[&ba, &bb], Some(&w)).unwrap();
    assert_eq!(m.n_rounds(), 55);
    let (pa, pb, pm) = (
        ba.predict(&x).unwrap(),
        bb.predict(&x).unwrap(),
        m.predict(&x).unwrap(),
    );
    for i in 0..n {
        assert!((pm[i] - mix(pa[i], pb[i])).abs() < 1e-10);
    }
    let counts: Vec<f64> = y.iter().map(|v| v.abs().round()).collect();
    let ka: Vec<f64> = counts.iter().step_by(2).copied().collect();
    let kb: Vec<f64> = counts.iter().skip(1).step_by(2).copied().collect();
    let pa_ = GradientBoostingRegressor::new(15)
        .loss(Loss::Poisson)
        .fit(&xa, &ka, &mut rng)
        .unwrap();
    let pb_ = GradientBoostingRegressor::new(15)
        .loss(Loss::Poisson)
        .fit(&xb, &kb, &mut rng)
        .unwrap();
    let m = FittedGradientBoostingRegressor::merge(&[&pa_, &pb_], Some(&w)).unwrap();
    let (pa, pb, pm) = (
        pa_.predict(&x).unwrap(),
        pb_.predict(&x).unwrap(),
        m.predict(&x).unwrap(),
    );
    for i in 0..n {
        let want = mix(pa[i].ln(), pb[i].ln()).exp();
        assert!((pm[i] - want).abs() < 1e-10 * want.max(1.0));
    }
    assert!(FittedGradientBoostingRegressor::merge(&[&ba, &pa_], None).is_err());

    let ca_ = GradientBoostingClassifier::new(10)
        .fit(&xa, &ca, &mut rng)
        .unwrap();
    let cb_ = GradientBoostingClassifier::new(12)
        .fit(&xb, &cb, &mut rng)
        .unwrap();
    let m = FittedGradientBoostingClassifier::merge(&[&ca_, &cb_], None).unwrap();
    let qm = m.predict_proba(&x).unwrap();
    let mut la = [0.0; 3];
    let mut lb = [0.0; 3];
    for i in 0..n {
        ca_.predict_proba_one(x.row(i), &mut la).unwrap();
        cb_.predict_proba_one(x.row(i), &mut lb).unwrap();
        // Softmax of the mean score is the normalized geometric mean.
        let g: Vec<f64> = la.iter().zip(&lb).map(|(a, b)| (a * b).sqrt()).collect();
        let s: f64 = g.iter().sum();
        for k in 0..3 {
            assert!((qm[(i, k)] - g[k] / s).abs() < 1e-10);
        }
    }

    // Bad merges.
    let narrow = RandomForestRegressor::new(3)
        .fit(
            &Matrix::from_rows(&[vec![0.0], vec![1.0]]).unwrap(),
            &[0.0, 1.0],
            &mut rng,
        )
        .unwrap();
    assert!(FittedRandomForestRegressor::merge(&[&fa, &narrow], None).is_err());
    assert!(FittedRandomForestRegressor::merge(&[], None).is_err());
    assert!(FittedRandomForestRegressor::merge(&[&fa, &fb], Some(&[1.0])).is_err());
    assert!(FittedRandomForestRegressor::merge(&[&fa, &fb], Some(&[1.0, -1.0])).is_err());
    assert!(FittedRandomForestRegressor::merge(&[&fa, &fb], Some(&[0.0, 0.0])).is_err());
    assert!(FittedRandomForestRegressor::merge(&[&fa, &fb], Some(&[f64::NAN, 1.0])).is_err());
}

#[test]
fn merged_linear_models_average_their_weights() {
    let n = 400;
    let x = data(n, 4, 9);
    let (xa, xb) = halves(&x, n);
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 * x[(i, 0)] - x[(i, 2)] + 0.3 + 0.1 * x[(i, 3)].sin())
        .collect();
    let ya: Vec<f64> = y.iter().step_by(2).copied().collect();
    let yb: Vec<f64> = y.iter().skip(1).step_by(2).copied().collect();
    let a = LinearRegression::new().fit(&xa, &ya).unwrap();
    let b = LinearRegression::new().fit(&xb, &yb).unwrap();
    let m = FittedLinearRegression::merge(&[&a, &b], Some(&[2.0, 2.0])).unwrap();
    for j in 0..4 {
        assert!((m.coefficients[j] - 0.5 * (a.coefficients[j] + b.coefficients[j])).abs() < 1e-15);
    }
    assert!((m.intercept - 0.5 * (a.intercept + b.intercept)).abs() < 1e-15);
    let c = classes(&x, 3);
    let ca: Vec<usize> = c.iter().step_by(2).copied().collect();
    let cb: Vec<usize> = c.iter().skip(1).step_by(2).copied().collect();
    let la = LogisticRegression::new().fit(&xa, &ca).unwrap();
    let lb = LogisticRegression::new().fit(&xb, &cb).unwrap();
    let m = FittedLogisticRegression::merge(&[&la, &lb], Some(&[1.0, 3.0])).unwrap();
    for ((o, a), b) in m
        .coefficients
        .as_slice()
        .iter()
        .zip(la.coefficients.as_slice())
        .zip(lb.coefficients.as_slice())
    {
        assert!((o - (0.25 * a + 0.75 * b)).abs() < 1e-14);
    }
    assert_eq!(m.n_classes, 3);
    let two = LogisticRegression::new()
        .fit(&xa, &ca.iter().map(|&k| k.min(1)).collect::<Vec<_>>())
        .unwrap();
    assert!(FittedLogisticRegression::merge(&[&la, &two], None).is_err());
    let narrow = LinearRegression::new()
        .fit(
            &Matrix::from_rows(&[vec![0.0], vec![1.0], vec![2.0]]).unwrap(),
            &[0.0, 1.0, 2.0],
        )
        .unwrap();
    assert!(FittedLinearRegression::merge(&[&a, &narrow], None).is_err());
}

/// An in-process group of threads: each sum waits for every member, then
/// adds the members' vectors in rank order, so all get the same sums.
struct Hub {
    slots: std::sync::Mutex<Vec<Vec<f64>>>,
    barrier: std::sync::Barrier,
    fail_after: usize,
    calls: std::sync::atomic::AtomicUsize,
}

struct Member {
    rank: usize,
    hub: std::sync::Arc<Hub>,
}

impl Group for Member {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.hub.slots.lock().unwrap().len()
    }
    fn sum(&self, v: &mut [f64]) -> ferrostat::Result<()> {
        let call = self
            .hub
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if call / self.hub.slots.lock().unwrap().len() >= self.hub.fail_after {
            return Err(StatError::InvalidParameter("link down"));
        }
        self.hub.slots.lock().unwrap()[self.rank] = v.to_vec();
        self.hub.barrier.wait();
        {
            let slots = self.hub.slots.lock().unwrap();
            for (i, o) in v.iter_mut().enumerate() {
                *o = slots.iter().map(|s| s[i]).fold(0.0, |a, b| a + b);
            }
        }
        self.hub.barrier.wait();
        Ok(())
    }
}

/// Runs `f` on each of `size` members at once, each with its share.
fn in_group<T: Send>(size: usize, fail_after: usize, f: impl Fn(&Member) -> T + Sync) -> Vec<T> {
    let hub = std::sync::Arc::new(Hub {
        slots: std::sync::Mutex::new(vec![Vec::new(); size]),
        barrier: std::sync::Barrier::new(size),
        fail_after,
        calls: std::sync::atomic::AtomicUsize::new(0),
    });
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..size)
            .map(|rank| {
                let m = Member {
                    rank,
                    hub: hub.clone(),
                };
                let f = &f;
                s.spawn(move || f(&m))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn share(x: &Matrix, rank: usize, size: usize) -> Matrix {
    let rows: Vec<Vec<f64>> = (0..x.rows())
        .filter(|i| i % size == rank)
        .map(|i| x.row(i).to_vec())
        .collect();
    Matrix::from_rows(&rows).unwrap()
}

fn share_of<T: Copy>(y: &[T], rank: usize, size: usize) -> Vec<T> {
    y.iter()
        .enumerate()
        .filter(|(i, _)| i % size == rank)
        .map(|(_, &v)| v)
        .collect()
}

#[test]
fn a_group_boosts_the_model_one_process_boosts() {
    let n = 4000;
    let mut rng = Rng::seed_from_u64(77);
    // Whole-number features with 50 values each, all in every share, so
    // member 0's bins are the table's.
    let data: Vec<f64> = (0..n * 4).map(|_| rng.below(50).unwrap() as f64).collect();
    let x = Matrix::from_vec(n, 4, data).unwrap();
    let y: Vec<f64> = (0..n)
        .map(|i| (x[(i, 0)] / 10.0).sin() * 3.0 + x[(i, 1)] * 0.1 - (x[(i, 2)] > 25.0) as u8 as f64)
        .collect();
    let model = GradientBoostingRegressor::new(15)
        .linear_leaves(false)
        .max_depth(4);
    let alone = model.fit(&x, &y, &mut Rng::seed_from_u64(1)).unwrap();
    let want = alone.predict(&x).unwrap();

    // A group of one is the very same fit.
    let one = in_group(1, usize::MAX, |m| {
        model
            .fit_shared(&x, &y, None, m, &mut Rng::seed_from_u64(1))
            .unwrap()
    });
    assert_eq!(one[0].predict(&x).unwrap(), want);

    for size in [2, 4] {
        let ms = in_group(size, usize::MAX, |m| {
            let (xs, ys) = (share(&x, m.rank, size), share_of(&y, m.rank, size));
            model
                .fit_shared(&xs, &ys, None, m, &mut Rng::seed_from_u64(1))
                .unwrap()
        });
        for m in &ms[1..] {
            assert_eq!(m, &ms[0]);
        }
        assert_eq!(ms[0].n_rounds(), 15);
        let got = ms[0].predict(&x).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-9, "{size}: {g} vs {w}");
        }
    }

    // Classes, column sampling and early stopping on validation shares.
    let c = classes(&data_like(&x), 3);
    let (xv, cv) = (share(&x, 0, 5), share_of(&c, 0, 5));
    let clf = GradientBoostingClassifier::new(40)
        .linear_leaves(false)
        .max_depth(3)
        .early_stopping(3);
    let alone = clf
        .fit_with_validation(&x, &c, &xv, &cv, &mut Rng::seed_from_u64(4))
        .unwrap();
    let fit_group = |clf: &GradientBoostingClassifier| {
        in_group(3, usize::MAX, |m| {
            let (xs, cs) = (share(&x, m.rank, 3), share_of(&c, m.rank, 3));
            let (xvs, cvs) = (share(&xv, m.rank, 3), share_of(&cv, m.rank, 3));
            clf.fit_shared(&xs, &cs, Some((&xvs, &cvs)), m, &mut Rng::seed_from_u64(4))
                .unwrap()
        })
    };
    let ms = fit_group(&clf);
    for m in &ms[1..] {
        assert_eq!(m, &ms[0]);
    }
    assert_eq!(ms[0].n_classes(), 3);
    assert_eq!(ms[0].n_rounds(), alone.n_rounds());
    let (pa, pg) = (
        alone.predict_proba(&x).unwrap(),
        ms[0].predict_proba(&x).unwrap(),
    );
    for (a, g) in pa.as_slice().iter().zip(pg.as_slice()) {
        assert!((a - g).abs() < 1e-9, "{a} vs {g}");
    }
    // Columns drawn per node come from a stream all members share.
    let ms = fit_group(&clf.clone().colsample_bynode(0.5).subsample(0.8));
    for m in &ms[1..] {
        assert_eq!(m, &ms[0]);
    }
    let acc = ms[0]
        .predict(&x)
        .unwrap()
        .iter()
        .zip(&c)
        .filter(|(a, b)| a == b)
        .count();
    assert!(acc as f64 > 0.8 * n as f64, "{acc}");

    // Refusals and failures end the fit with an error, never a hang.
    let q = GradientBoostingRegressor::new(3).loss(Loss::Quantile(0.5));
    let r = in_group(2, usize::MAX, |m| {
        q.fit_shared(
            &share(&x, m.rank, 2),
            &share_of(&y, m.rank, 2),
            None,
            m,
            &mut Rng::seed_from_u64(1),
        )
        .is_err()
    });
    assert_eq!(r, [true, true]);
    let r = in_group(2, 5, |m| {
        model
            .fit_shared(
                &share(&x, m.rank, 2),
                &share_of(&y, m.rank, 2),
                None,
                m,
                &mut Rng::seed_from_u64(1),
            )
            .is_err()
    });
    assert_eq!(r, [true, true]);
}

/// `x` scaled to the spread `classes` expects.
fn data_like(x: &Matrix) -> Matrix {
    let mut z = x.clone();
    z.as_mut_slice()
        .iter_mut()
        .for_each(|v| *v = (*v - 24.5) / 14.4);
    z
}

#[test]
fn a_group_shares_missing_values_and_categories() {
    let n = 3000;
    let mut rng = Rng::seed_from_u64(31);
    let mut x = Matrix::zeros(n, 3);
    for i in 0..n {
        x[(i, 0)] = rng.below(40).unwrap() as f64;
        // Only member 1 (odd rows) has missing values, and category 5.
        x[(i, 1)] = if i % 2 == 1 && i % 7 == 0 {
            f64::NAN
        } else {
            rng.below(30).unwrap() as f64
        };
        x[(i, 2)] = if i % 2 == 1 && i % 11 == 0 {
            5.0
        } else {
            rng.below(5).unwrap() as f64
        };
    }
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let c = [0.0, 2.0, -1.0, 2.0, 0.5, 4.0][x[(i, 2)] as usize];
            x[(i, 0)] * 0.1
                + if x[(i, 1)].is_nan() {
                    3.0
                } else {
                    x[(i, 1)] * 0.05
                }
                + c
        })
        .collect();
    let model = GradientBoostingRegressor::new(12)
        .linear_leaves(false)
        .max_depth(4)
        .categorical(&[Category::codes(2)]);
    let want = model
        .fit(&x, &y, &mut Rng::seed_from_u64(1))
        .unwrap()
        .predict(&x)
        .unwrap();
    let ms = in_group(2, usize::MAX, |m| {
        let (xs, ys) = (share(&x, m.rank, 2), share_of(&y, m.rank, 2));
        model
            .fit_shared(&xs, &ys, None, m, &mut Rng::seed_from_u64(1))
            .unwrap()
    });
    assert_eq!(ms[0], ms[1]);
    for (g, w) in ms[0].predict(&x).unwrap().iter().zip(&want) {
        assert!((g - w).abs() < 1e-9, "{g} vs {w}");
    }
}

#[test]
fn multi_output_trees_classify_like_one_tree_per_class() {
    let x = data(4_000, 6, 20);
    let y = classes(&x, 3);
    let xt = data(1_000, 6, 21);
    let yt = classes(&xt, 3);
    let per_class = GradientBoostingClassifier::new(80)
        .learning_rate(0.2)
        .max_depth(4)
        .fit(&x, &y, &mut Rng::seed_from_u64(5))
        .unwrap();
    let vector = GradientBoostingClassifier::new(80)
        .learning_rate(0.2)
        .max_depth(4)
        .multi_output_tree(true)
        .fit(&x, &y, &mut Rng::seed_from_u64(5))
        .unwrap();
    let a = ferrostat::metrics::accuracy(&yt, &per_class.predict(&xt).unwrap()).unwrap();
    let b = ferrostat::metrics::accuracy(&yt, &vector.predict(&xt).unwrap()).unwrap();
    assert!(b > 0.85 && (a - b).abs() < 0.03, "{a} {b}");
    assert_eq!(vector.n_rounds(), 80);

    // Probabilities sum to 1, and a row alone answers as in a batch.
    let p = vector.predict_proba(&xt).unwrap();
    let labels = vector.predict(&xt).unwrap();
    let mut one = [0.0; 3];
    for i in 0..xt.rows() {
        assert!((p.row(i).iter().sum::<f64>() - 1.0).abs() < 1e-12);
        vector.predict_proba_one(xt.row(i), &mut one).unwrap();
        assert_eq!(one.as_slice(), p.row(i));
        let top = (0..3).max_by(|&j, &k| one[j].total_cmp(&one[k])).unwrap();
        assert_eq!(labels[i], top);
    }

    // The same seed grows the same model.
    let again = GradientBoostingClassifier::new(80)
        .learning_rate(0.2)
        .max_depth(4)
        .multi_output_tree(true)
        .fit(&x, &y, &mut Rng::seed_from_u64(5))
        .unwrap();
    assert_eq!(again.predict_proba(&xt).unwrap(), p);

    // Subsampled rows and columns, and early stopping, work as before.
    let es = GradientBoostingClassifier::new(400)
        .learning_rate(0.3)
        .subsample(0.7)
        .colsample_bynode(0.8)
        .multi_output_tree(true)
        .early_stopping(5)
        .fit_with_validation(&x, &y, &xt, &yt, &mut Rng::seed_from_u64(6))
        .unwrap();
    assert!(es.n_rounds() < 400, "{}", es.n_rounds());
    let c = ferrostat::metrics::accuracy(&yt, &es.predict(&xt).unwrap()).unwrap();
    assert!(c > 0.85, "{c}");

    // Merging the two strategies is refused; merging two vector models is
    // their mean.
    assert!(FittedGradientBoostingClassifier::merge(&[&per_class, &vector], None).is_err());
    let m = FittedGradientBoostingClassifier::merge(&[&vector, &again], None).unwrap();
    let pm = m.predict_proba(&xt).unwrap();
    for i in 0..xt.rows() {
        for j in 0..3 {
            assert!((pm[(i, j)] - p[(i, j)]).abs() < 1e-9);
        }
    }

    // Monotone rules need one tree per class.
    assert!(GradientBoostingClassifier::new(5)
        .monotone(&[1, 0, 0, 0, 0, 0])
        .multi_output_tree(true)
        .fit(&x, &y, &mut Rng::seed_from_u64(7))
        .is_err());

    // Two classes grow one tree per round either way: the setting changes
    // nothing.
    let y2 = classes(&x, 2);
    let two = |on: bool| {
        GradientBoostingClassifier::new(20)
            .multi_output_tree(on)
            .fit(&x, &y2, &mut Rng::seed_from_u64(8))
            .unwrap()
            .predict_proba(&xt)
            .unwrap()
    };
    assert_eq!(two(true), two(false));
}

#[test]
fn multi_output_trees_split_on_categories_and_missing_values() {
    let mut x = data(3_000, 4, 30);
    for i in 0..x.rows() {
        x[(i, 3)] = ((x[(i, 3)] * 5.0).abs() as usize % 6) as f64;
        if i % 9 == 0 {
            x[(i, 1)] = f64::NAN;
        }
    }
    let y: Vec<usize> = (0..x.rows())
        .map(|i| match x[(i, 3)] as usize {
            0 | 1 => 0,
            2 | 3 => 1,
            _ => 2,
        })
        .collect();
    let m = GradientBoostingClassifier::new(30)
        .categorical(&[Category::codes(3)])
        .multi_output_tree(true)
        .fit(&x, &y, &mut Rng::seed_from_u64(9))
        .unwrap();
    let acc = ferrostat::metrics::accuracy(&y, &m.predict(&x).unwrap()).unwrap();
    assert!(acc > 0.99, "{acc}");
}

/// Rows with uneven targets: steps, an interaction, a category's effect and
/// some values missing.
fn mixed(n: usize, seed: u64) -> (Matrix, Vec<f64>) {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Vec::with_capacity(n * 6);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let mut r: Vec<f64> = (0..5).map(|_| rng.standard_normal()).collect();
        let c = (rng.next_f64() * 12.0).floor();
        let mut t = r[0] + if r[1] > 0.3 { 2.0 } else { 0.0 } + r[2] * r[3];
        t += [0.0, 3.0, -1.0, 0.5][c as usize % 4];
        if rng.next_f64() < 0.1 {
            r[4] = f64::NAN;
            t += 1.5;
        }
        y.push(t + 0.3 * rng.standard_normal());
        x.extend(r);
        x.push(c);
    }
    (Matrix::from_vec(n, 6, x).unwrap(), y)
}

fn mse(p: &[f64], y: &[f64]) -> f64 {
    p.iter().zip(y).map(|(p, y)| (p - y).powi(2)).sum::<f64>() / y.len() as f64
}

#[test]
fn splits_chosen_on_a_sample_predict_like_those_of_all_rows() {
    let (x, y) = mixed(80_000, 11);
    let (xt, yt) = mixed(20_000, 12);
    let cats = [Category::codes(5)];
    let model = |rows: usize| {
        GradientBoostingRegressor::new(40)
            .max_depth(5)
            .categorical(&cats)
            .split_rows(rows)
            .fit(&x, &y, &mut Rng::seed_from_u64(1))
            .unwrap()
    };
    let all = mse(&model(usize::MAX).predict(&xt).unwrap(), &yt);
    let some = model(1);
    let sampled = mse(&some.predict(&xt).unwrap(), &yt);
    let mean = yt.iter().sum::<f64>() / yt.len() as f64;
    let var = mse(&vec![mean; yt.len()], &yt);
    assert!(all < 0.12 * var, "{all} of {var}");
    assert!(sampled < 1.25 * all, "{sampled} against {all}");
}

#[test]
fn sampled_classes_do_not_depend_on_the_thread_count() {
    let (x, t) = mixed(70_000, 13);
    let y: Vec<usize> = t
        .iter()
        .map(|&t| if t < 0.0 { 0 } else { 1 + usize::from(t > 2.0) })
        .collect();
    let (xt, tt) = mixed(10_000, 14);
    for multi in [false, true] {
        let fit = |rows: usize| {
            GradientBoostingClassifier::new(25)
                .max_depth(4)
                .multi_output_tree(multi)
                .split_rows(rows)
                .fit(&x, &y, &mut Rng::seed_from_u64(2))
                .unwrap()
        };
        let right = |m: &FittedGradientBoostingClassifier| {
            let p = m.predict(&xt).unwrap();
            p.iter()
                .zip(&tt)
                .filter(|&(&p, &t)| p == if t < 0.0 { 0 } else { 1 + usize::from(t > 2.0) })
                .count() as f64
                / tt.len() as f64
        };
        let (all, sampled) = (fit(usize::MAX), fit(1));
        assert!(right(&all) > 0.75, "{}", right(&all));
        // Over many tables the two are level; one table's differ by up to
        // 0.02 either way.
        assert!(
            right(&sampled) > right(&all) - 0.025,
            "{} {}",
            right(&sampled),
            right(&all)
        );
        for rows in [1, usize::MAX] {
            let one = looma::with_max_threads(1, || fit(rows));
            let three = looma::with_max_threads(3, || fit(rows));
            assert_eq!(
                one.predict_proba(&xt).unwrap().as_slice(),
                three.predict_proba(&xt).unwrap().as_slice()
            );
        }
    }
}

#[test]
fn trees_of_all_rows_do_not_depend_on_how_levels_are_cut() {
    // Big nodes at the top, small ones side by side below, with and
    // without a limit on leaves, on more threads than nodes and fewer.
    let (x, y) = mixed(90_000, 16);
    let cats = [Category::codes(5)];
    for leaves in [None, Some(60)] {
        let fit = |threads: usize| {
            looma::with_max_threads(threads, || {
                let mut m = GradientBoostingRegressor::new(6)
                    .max_depth(9)
                    .categorical(&cats)
                    .monotone(&[1, 0, 0, 0, 0, 0]);
                if let Some(leaves) = leaves {
                    m = m.max_leaves(leaves);
                }
                m.fit(&x, &y, &mut Rng::seed_from_u64(5)).unwrap()
            })
        };
        let one = fit(1);
        for threads in [2, 3, 4] {
            assert!(fit(threads) == one, "{threads} threads, {leaves:?}");
        }
    }
}

fn average(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn forests_grow_the_trees_a_single_tree_grows() {
    // Without a bootstrap and with every feature at every split, a forest's
    // trees, grown from packed rows, are the tree grown on its own as long as
    // both see every value. With more rows than bins the forest makes its bins
    // anew further down, and its trees come close.
    let cats = [Category::codes(5)];
    for (n, leaf) in [(300, 1), (4000, 5), (30_000, 40)] {
        let (x, y) = mixed(n, 21);
        let near = |a: &[f64], b: &[f64]| {
            let far = a.iter().zip(b).filter(|(a, b)| (*a - *b).abs() > 1e-9);
            // Splits that gain the same may be told apart by rounding.
            assert!(n > 300 || far.count() * 100 <= a.len(), "{n} rows");
        };
        // Mean squared errors of the tree alone and of the forest. A better
        // split may still leave worse ones further down.
        let closer = |one: f64, many: f64| {
            assert!(
                (many - one).abs() <= 0.1 * one,
                "{n} rows: {many} for {one}"
            );
        };
        let error = |p: &[f64]| {
            average(
                &p.iter()
                    .zip(&y)
                    .map(|(p, y)| (p - y).powi(2))
                    .collect::<Vec<_>>(),
            )
        };
        let one = DecisionTreeRegressor::new()
            .categorical(&cats)
            .max_depth(9)
            .min_samples_leaf(leaf)
            .fit(&x, &y)
            .unwrap();
        let many = RandomForestRegressor::new(4)
            .categorical(&cats)
            .max_depth(9)
            .min_samples_leaf(leaf)
            .bootstrap(false)
            .fit(&x, &y, &mut Rng::seed_from_u64(1))
            .unwrap();
        let (one, many) = (one.predict(&x).unwrap(), many.predict(&x).unwrap());
        near(&one, &many);
        closer(error(&one), error(&many));
        for k in [2, 3, 6, 12] {
            let c: Vec<usize> = y
                .iter()
                .map(|&v| ((v + 3.0).max(0.0) as usize).min(k - 1))
                .collect();
            for kind in [ClassCriterion::Gini, ClassCriterion::Entropy] {
                let one = DecisionTreeClassifier::new()
                    .criterion(kind)
                    .categorical(&cats)
                    .max_depth(7)
                    .min_samples_leaf(leaf)
                    .fit(&x, &c)
                    .unwrap();
                let many = RandomForestClassifier::new(5)
                    .criterion(kind)
                    .categorical(&cats)
                    .max_depth(7)
                    .min_samples_leaf(leaf)
                    .max_features(MaxFeatures::All)
                    .bootstrap(false)
                    .fit(&x, &c, &mut Rng::seed_from_u64(1))
                    .unwrap();
                let (one, many) = (
                    one.predict_proba(&x).unwrap(),
                    many.predict_proba(&x).unwrap(),
                );
                near(one.as_slice(), many.as_slice());
                let error = |p: &Matrix| {
                    let one = |i: usize| {
                        (0..p.cols())
                            .map(|j| (p[(i, j)] - f64::from(u8::from(c[i] == j))).powi(2))
                            .sum::<f64>()
                    };
                    (0..n).map(one).sum::<f64>() / n as f64
                };
                closer(error(&one), error(&many));
            }
        }
    }
}

#[test]
fn forests_choose_what_predicts_the_rows_left_out() {
    // Column 0 tells much, with noise, and the others little: the fewer a
    // split looks at, the more trees differ, and the worse each is.
    let (x, y) = mixed(3000, 31);
    let (xt, yt) = mixed(3000, 32);
    let c: Vec<usize> = y.iter().map(|&v| usize::from(v > 1.0)).collect();
    let ct: Vec<usize> = yt.iter().map(|&v| usize::from(v > 1.0)).collect();
    let fit = |m: RandomForestRegressor| m.fit(&x, &y, &mut Rng::seed_from_u64(6)).unwrap();
    let auto = fit(RandomForestRegressor::new(40));
    // What was chosen is one of these, grown the same.
    let sizes = [6, 4, 2];
    let strengths = [0.0, 1.0, 3.0, 10.0, 30.0];
    let mut same = 0;
    let mut errors = Vec::new();
    for size in sizes {
        for strength in strengths {
            let m = RandomForestRegressor::new(40)
                .max_features(MaxFeatures::Count(size))
                .shrinkage(strength);
            let m = fit(m);
            same += usize::from(m == auto);
            errors.push(mse(&m.predict(&xt).unwrap(), &yt));
        }
    }
    assert_eq!(same, 1);
    let best = errors.iter().fold(f64::INFINITY, |a, e| a.min(*e));
    let chosen = mse(&auto.predict(&xt).unwrap(), &yt);
    assert!(chosen < 1.02 * best, "{chosen} {errors:?}");
    // The same for classes, whose log loss gains most.
    let fit = |m: RandomForestClassifier| m.fit(&x, &c, &mut Rng::seed_from_u64(6)).unwrap();
    let loss = |m: &FittedRandomForestClassifier| {
        let p = m.predict_proba(&xt).unwrap();
        let one = |(i, &c): (usize, &usize)| -p[(i, c)].max(1e-15).ln();
        ct.iter().enumerate().map(one).sum::<f64>() / ct.len() as f64
    };
    let auto = fit(RandomForestClassifier::new(40));
    let plain = RandomForestClassifier::new(40)
        .max_features(MaxFeatures::Sqrt)
        .shrinkage(0.0);
    assert!(loss(&auto) < loss(&fit(plain)), "{}", loss(&auto));
    for threads in [1, 3] {
        assert!(looma::with_max_threads(threads, || fit(RandomForestClassifier::new(40))) == auto);
    }
    // Without rows left out there is nothing to go by.
    let all = |m: RandomForestRegressor| m.bootstrap(false).max_depth(4);
    let m = RandomForestRegressor::new(40);
    let fit = |m: RandomForestRegressor| m.fit(&x, &y, &mut Rng::seed_from_u64(6)).unwrap();
    assert!(fit(all(m.clone())) == fit(all(m.max_features(MaxFeatures::All).shrinkage(0.0))));
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let m = RandomForestRegressor::new(4).shrinkage(bad);
        assert!(m.fit(&x, &y, &mut Rng::seed_from_u64(6)).is_err());
    }
}

#[test]
fn big_forests_do_not_depend_on_the_thread_count() {
    // Enough rows for a tree's branches to grow side by side.
    let (x, y) = mixed(135_000, 22);
    let c: Vec<usize> = y.iter().map(|&v| usize::from(v > 1.0)).collect();
    let cats = [Category::codes(5)];
    let fit = || {
        let mut rng = Rng::seed_from_u64(6);
        (
            RandomForestRegressor::new(4)
                .categorical(&cats)
                .max_depth(4)
                .bootstrap(false)
                .fit(&x, &y, &mut rng)
                .unwrap(),
            RandomForestClassifier::new(5)
                .categorical(&cats)
                .max_depth(6)
                .bootstrap(false)
                .fit(&x, &c, &mut rng)
                .unwrap(),
        )
    };
    let one = looma::with_max_threads(1, fit);
    assert!(fit() == one);
    assert!(looma::with_max_threads(3, fit) == one);
    let p = one.1.predict(&x).unwrap();
    let right = p.iter().zip(&c).filter(|(p, c)| p == c).count();
    assert!(right as f64 > 0.8 * c.len() as f64, "{right}");
}

#[test]
fn odd_forests_fit() {
    let mut rng = Rng::seed_from_u64(7);
    // One row, equal targets, one value a column, more columns than a
    // record holds.
    let one = Matrix::from_vec(1, 2, vec![1.0, 2.0]).unwrap();
    let m = RandomForestRegressor::new(4)
        .fit(&one, &[3.0], &mut rng)
        .unwrap();
    assert!((m.predict(&one).unwrap()[0] - 3.0).abs() < 1e-12);
    let same = Matrix::from_vec(50, 2, vec![4.0; 100]).unwrap();
    let y: Vec<f64> = (0..50).map(f64::from).collect();
    let m = RandomForestRegressor::new(4)
        .bootstrap(false)
        .fit(&same, &y, &mut rng)
        .unwrap();
    assert!((m.predict(&same).unwrap()[0] - 24.5).abs() < 1e-9);
    for d in [7, 115, 116, 117, 200] {
        let x = data(400, d, 23);
        let y: Vec<f64> = (0..400).map(|i| 1e6 + x[(i, 0)]).collect();
        let m = RandomForestRegressor::new(8).fit(&x, &y, &mut rng).unwrap();
        assert!(mse(&m.predict(&x).unwrap(), &y) < 0.3, "{d}");
        let c: Vec<usize> = (0..400).map(|i| usize::from(x[(i, 0)] > 0.0)).collect();
        let m = RandomForestClassifier::new(8)
            .max_features(MaxFeatures::All)
            .fit(&x, &c, &mut rng)
            .unwrap();
        let p = m.predict(&x).unwrap();
        assert!(
            p.iter().zip(&c).filter(|(p, c)| p == c).count() > 390,
            "{d}"
        );
    }
}

#[test]
fn sampled_losses_with_a_link_and_monotone_rules_hold() {
    for loss in [Loss::Poisson, Loss::Gamma, Loss::Tweedie(1.5)] {
        // One table's errors are up to 1.4 times apart either way.
        let mut worse = 0.0;
        for seed in 15..21 {
            let (x, t) = mixed(40_000, seed);
            let y: Vec<f64> = t.iter().map(|t| (0.4 * t).exp()).collect();
            let fit = |rows: usize| {
                GradientBoostingRegressor::new(40)
                    .loss(loss)
                    .max_depth(4)
                    .split_rows(rows)
                    .monotone(&[1, 0, 0, 0, 0, 0])
                    .fit(&x, &y, &mut Rng::seed_from_u64(3))
                    .unwrap()
            };
            let (all, some) = (fit(usize::MAX), fit(1));
            let (a, s) = (
                mse(&all.predict(&x).unwrap(), &y),
                mse(&some.predict(&x).unwrap(), &y),
            );
            worse += (s / a).ln() / 6.0;
            // Raising feature 0 never lowers a prediction.
            let up = |by: f64| {
                let mut rows = x.as_slice()[..6 * 2000].to_vec();
                rows.iter_mut().step_by(6).for_each(|v| *v += by);
                some.predict(&Matrix::from_vec(2000, 6, rows).unwrap())
                    .unwrap()
            };
            let (low, high) = (up(0.0), up(0.7));
            assert!(low.iter().zip(&high).all(|(l, h)| h >= l), "{loss:?}");
        }
        assert!(worse < 1.15f64.ln(), "{loss:?}: {worse}");
    }
}

#[test]
fn targets_too_uneven_for_whole_numbers_still_fit() {
    // One row a million times the others would round them all to nothing.
    let n = 30_000;
    let x = data(n, 4, 16);
    let mut y: Vec<f64> = (0..n)
        .map(|i| if x[(i, 0)] > 0.5 { 1.0 } else { 0.0 })
        .collect();
    for (top, rows) in [(1e7, 1), (1e7, usize::MAX), (1e200, 1)] {
        y[17] = top;
        let m = GradientBoostingRegressor::new(20)
            .max_depth(4)
            .split_rows(rows)
            .fit(&x, &y, &mut Rng::seed_from_u64(4))
            .unwrap();
        assert!(m.predict(&x).unwrap().iter().all(|p| p.is_finite()));
    }
    assert!(matches!(
        GradientBoostingRegressor::new(5)
            .split_rows(0)
            .fit(&x, &y, &mut Rng::seed_from_u64(4)),
        Err(StatError::InvalidParameter(_))
    ));
}

/// Rows of four numbers and a smooth function of them, the last missing in
/// one row of ten.
fn smooth(n: usize, seed: u64) -> (Matrix, Vec<f64>) {
    let mut r = Rng::seed_from_u64(seed);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let mut v: [f64; 4] = std::array::from_fn(|_| r.standard_normal());
        let hole = r.next_f64() < 0.1;
        y.push(2.0 * v[0] + v[1] * v[1] + if hole { 3.0 } else { v[3] });
        if hole {
            v[3] = f64::NAN;
        }
        x.extend(v);
    }
    (Matrix::from_vec(n, 4, x).unwrap(), y)
}

fn squares(p: &[f64], y: &[f64]) -> f64 {
    p.iter().zip(y).map(|(p, y)| (p - y).powi(2)).sum::<f64>() / y.len() as f64
}

#[test]
fn linear_leaves_fit_a_line_with_one_split() {
    // The best split halves the rows, and both leaves have the same line.
    let x = Matrix::from_vec(200, 1, (0..200).map(f64::from).collect()).unwrap();
    let y: Vec<f64> = (0..200).map(|i| 5.0 - 0.25 * f64::from(i)).collect();
    let m = GradientBoostingRegressor::new(1)
        .max_depth(1)
        .learning_rate(1.0)
        .lambda(0.0)
        .linear_leaves(true)
        .fit(&x, &y, &mut Rng::seed_from_u64(0))
        .unwrap();
    for (p, y) in m.predict(&x).unwrap().iter().zip(&y) {
        assert!((p - y).abs() < 1e-4, "{p}, not {y}");
    }
    // It goes on flat past the rows it was fitted on.
    assert_eq!(m.predict_one(&[1e9]), m.predict_one(&[199.0]));
    assert_eq!(m.predict_one(&[-1e9]), m.predict_one(&[0.0]));
    assert!(m.predict_one(&[f64::NAN]).is_ok_and(f64::is_finite));
}

#[test]
fn linear_leaves_predict_smooth_targets_better() {
    let (xt, yt) = smooth(5_000, 2);
    // Exact sums for small tables, whole numbers for large ones.
    for n in [4_000, 30_000] {
        let (x, y) = smooth(n, 1);
        let m = GradientBoostingRegressor::new(40).max_depth(4);
        let error = |m: GradientBoostingRegressor| {
            let m = m.fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
            squares(&m.predict(&xt).unwrap(), &yt)
        };
        let (line, flat) = (
            error(m.clone().linear_leaves(true)),
            error(m.linear_leaves(false)),
        );
        assert!(line < 0.5 * flat, "{n} rows: {line}, flat {flat}");
    }
}

#[test]
fn linear_leaves_classify_on_samples_and_stop_early() {
    let ((x, y), (xt, yt)) = (smooth(40_000, 1), smooth(5_000, 2));
    let class = |y: &[f64], k: usize| -> Vec<usize> {
        y.iter().map(|v| (v.max(0.0) as usize).min(k - 1)).collect()
    };
    for k in [2, 3] {
        let (c, ct) = (class(&y, k), class(&yt, k));
        let m = GradientBoostingClassifier::new(20)
            .max_depth(3)
            .split_rows(8_192);
        let wrong = |m: GradientBoostingClassifier| {
            let m = m.fit(&x, &c, &mut Rng::seed_from_u64(0)).unwrap();
            let p = m.predict(&xt).unwrap();
            p.iter().zip(&ct).filter(|(p, y)| p != y).count()
        };
        let (line, flat) = (
            wrong(m.clone().linear_leaves(true)),
            wrong(m.linear_leaves(false)),
        );
        assert!(line < flat, "{k} classes: {line} wrong, flat {flat}");
    }
    let m = GradientBoostingRegressor::new(500)
        .linear_leaves(true)
        .early_stopping(3)
        .fit_with_validation(&x, &y, &xt, &yt, &mut Rng::seed_from_u64(0))
        .unwrap();
    assert!(m.n_rounds() < 500);
}

#[test]
fn linear_leaves_do_not_depend_on_the_thread_count_and_merge() {
    let (x, y) = smooth(40_000, 3);
    let up: Vec<f64> = y.iter().map(|v| v.abs() + 0.1).collect();
    for loss in [Loss::SquaredError, Loss::Gamma] {
        let fit = || {
            GradientBoostingRegressor::new(5)
                .loss(loss)
                .split_rows(65_536)
                .linear_leaves(true)
                .fit(&x, &up, &mut Rng::seed_from_u64(0))
                .unwrap()
        };
        let m = fit();
        assert!(m == looma::with_max_threads(1, fit));
        let two = FittedGradientBoostingRegressor::merge(&[&m, &m], None).unwrap();
        let (a, b) = (m.predict(&x).unwrap(), two.predict(&x).unwrap());
        assert!(a
            .iter()
            .zip(&b)
            .all(|(a, b)| (a - b).abs() < 1e-9 * a.abs().max(1.0)));
    }
}

#[test]
fn linear_leaves_take_hard_tables() {
    // Copies of a column, a constant, an empty one, far values, two rows a
    // leaf, and no penalty.
    let mut r = Rng::seed_from_u64(5);
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..300 {
        let v = r.standard_normal();
        x.extend([v, v, 1.0, f64::NAN, 1e15 * v, 1.6e9 + f64::from(i)]);
        y.push(v * 1e6 + f64::from(i));
    }
    let x = Matrix::from_vec(300, 6, x).unwrap();
    let m = GradientBoostingRegressor::new(30)
        .lambda(0.0)
        .min_child_weight(0.0)
        .linear_leaves(true)
        .fit(&x, &y, &mut Rng::seed_from_u64(0))
        .unwrap();
    let top = y.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(m.predict(&x).unwrap().iter().all(|p| p.abs() < 2.0 * top));

    let m = GradientBoostingRegressor::new(2).linear_leaves(true);
    for m in [
        m.clone().loss(Loss::AbsoluteError),
        m.clone().monotone(&[1, 0, 0, 0, 0, 0]),
    ] {
        assert!(matches!(
            m.fit(&x, &y, &mut Rng::seed_from_u64(0)),
            Err(StatError::InvalidParameter(_))
        ));
    }
}

#[test]
fn linear_leaves_see_no_lines_in_rounding() {
    // Quarters as the sine and cosine of a turn, where that of half a turn is
    // 1e-16, not 0. A line that told the first and third quarter apart by it
    // would be wild in the second, of which there are rows for small values of
    // the last column only.
    let quarter = |t: usize| {
        let a = 2.0 * std::f64::consts::PI * t as f64 / 4.0;
        (a.sin(), a.cos())
    };
    let truth = |sin: f64, cos: f64, v: f64| 1.0 + v + 0.3 * sin + 0.2 * cos;
    for seed in 0..10 {
        let mut r = Rng::seed_from_u64(seed);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for t in 0..200 {
            let (sin, cos) = quarter(t % 4);
            let v = r.next_f64() * if t % 4 == 1 { 0.4 } else { 1.0 };
            x.extend([sin, cos, v]);
            y.push(truth(sin, cos, v) + 0.05 * r.standard_normal());
        }
        let x = Matrix::from_vec(200, 3, x).unwrap();
        let m = GradientBoostingRegressor::new(100)
            .linear_leaves(true)
            .fit(&x, &y, &mut Rng::seed_from_u64(seed))
            .unwrap();
        for t in 0..400 {
            let ((sin, cos), v) = (quarter(t % 4), r.next_f64());
            let p = m.predict_one(&[sin, cos, v]).unwrap();
            let off = (p - truth(sin, cos, v)).abs();
            assert!(off < 1.0, "seed {seed}: {off} off");
        }
    }
}

#[test]
fn steps_that_leave_one_class_far_behind_are_kept_short() {
    // One row in 200 or so is of the second class, nearly all where the
    // first column is large.
    let truth = |x: &[f64]| 1.0 / (1.0 + (7.0 - 2.5 * x[0] - x[1]).exp());
    let table = |n: usize, seed: u64| {
        let mut r = Rng::seed_from_u64(seed);
        let x: Vec<f64> = (0..n * 3).map(|_| r.standard_normal()).collect();
        let y: Vec<usize> = (x.as_chunks::<3>().0.iter())
            .map(|x| usize::from(r.next_f64() < truth(x)))
            .collect();
        (Matrix::from_vec(n, 3, x).unwrap(), y)
    };
    let (x, y) = table(60_000, 1);
    let (xt, _) = table(20_000, 2);
    for lines in [false, true] {
        let m = GradientBoostingClassifier::new(60)
            .max_depth(4)
            .symmetric(false)
            .linear_leaves(lines);
        let error = |m: GradientBoostingClassifier| {
            let m = m.fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
            let p = m.predict_proba(&xt).unwrap();
            let off = |i: usize| (p[(i, 1)] - truth(xt.row(i))).powi(2);
            (0..xt.rows()).map(off).sum::<f64>()
        };
        let (short, free) = (error(m.clone()), error(m.max_delta_step(0.0)));
        // With lines the first of them goes most of the way.
        let most = if lines { 1.05 } else { 0.9 };
        assert!(short < most * free, "lines {lines}: {short}, not {free}");
    }
}

#[test]
fn boosting_finds_a_feature_that_only_flips_others() {
    // Column 4's sign picks which of two columns counts, so that splitting
    // on it gains nothing by itself.
    let table = |n: usize, seed: u64, holes: bool| {
        let mut rng = Rng::seed_from_u64(seed);
        let mut x: Vec<f64> = (0..n * 8).map(|_| rng.standard_normal()).collect();
        let mut y = Vec::new();
        for (i, r) in x.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            y.push(r[0] + if r[4] > 0.0 { r[2] } else { -r[6] });
            // The column that shows by itself, and one that means nothing.
            if holes && i % 50 == 0 {
                (r[0], r[7]) = (f64::NAN, f64::NAN);
            }
        }
        (Matrix::from_vec(n, 8, x).unwrap(), y)
    };
    for (holes, lines, most) in [
        (false, false, 0.05),
        (false, true, 0.01),
        (true, true, 0.05),
    ] {
        let ((x, y), (xt, yt)) = (table(40_000, 1, holes), table(5_000, 2, holes));
        let m = GradientBoostingRegressor::new(50)
            .max_depth(4)
            .linear_leaves(lines)
            .fit(&x, &y, &mut Rng::seed_from_u64(0))
            .unwrap();
        let error = squares(&m.predict(&xt).unwrap(), &yt);
        assert!(error < most, "lines {lines}, holes {holes}: {error}");
        let share = m.feature_importances();
        assert!(share[4] > 5.0 * share[5], "{share:?}");
    }
}

#[test]
fn the_first_trees_have_lines_unless_set() {
    let ((x, y), (xt, yt)) = (smooth(6_000, 1), smooth(4_000, 2));
    let m = GradientBoostingRegressor::new(60).max_depth(4);
    let fit = |m: &GradientBoostingRegressor| m.fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
    let error = |m| squares(&fit(m).predict(&xt).unwrap(), &yt);
    let (first, none) = (error(&m), error(&m.clone().linear_leaves(false)));
    assert!(first < 0.6 * none, "{first}, without lines {none}");
    // Settings that leave no room for lines go without.
    for m in [
        m.clone().loss(Loss::AbsoluteError),
        m.clone().monotone(&vec![1; x.cols()]),
    ] {
        assert!(fit(&m) == fit(&m.clone().linear_leaves(false)));
    }
}

#[test]
fn lines_do_no_harm_where_targets_jump() {
    let table = |n: usize, seed: u64| {
        let mut r = Rng::seed_from_u64(seed);
        let x: Vec<f64> = (0..n * 6).map(|_| r.standard_normal()).collect();
        let y: Vec<f64> = (x.as_chunks::<6>().0.iter())
            .map(|x| (x[0] * 2.0).floor() + if x[1] > 1.5 { 5.0 } else { 0.0 })
            .map(|y| y + 0.5 * r.standard_normal())
            .collect();
        (Matrix::from_vec(n, 6, x).unwrap(), y)
    };
    let ((x, y), (xt, yt)) = (table(30_000, 1), table(20_000, 2));
    let m = GradientBoostingRegressor::new(80).max_depth(5);
    let error = |m: GradientBoostingRegressor| {
        let m = m.fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
        squares(&m.predict(&xt).unwrap(), &yt)
    };
    let (first, none) = (error(m.clone()), error(m.linear_leaves(false)));
    assert!(first < 1.01 * none, "{first}, without lines {none}");
}

#[test]
fn the_first_line_leaves_categories_and_wild_amounts_alone() {
    // Codes in an order that means nothing, missing values, counts whose
    // logarithm bends, and more columns than the line takes.
    let table = |n: usize, seed: u64| {
        let mut r = Rng::seed_from_u64(seed);
        let mut x: Vec<f64> = (0..n * 80).map(|_| r.standard_normal()).collect();
        let mut y = Vec::new();
        for (i, r) in x.as_chunks_mut::<80>().0.iter_mut().enumerate() {
            r[1] = (i % 5) as f64;
            let shift = [0.0, 2.0, -1.0, 1.5, 0.5][i % 5];
            y.push((r[0] * r[0] + shift + 0.2 * r[2]).exp().min(1e4).round());
            if i % 9 == 0 {
                r[2] = f64::NAN;
            }
        }
        (Matrix::from_vec(n, 80, x).unwrap(), y)
    };
    let ((x, y), (xt, yt)) = (table(8_000, 1), table(4_000, 2));
    let m = GradientBoostingRegressor::new(60)
        .loss(Loss::Poisson)
        .categorical(&[Category::codes(1)]);
    let loss = |m: GradientBoostingRegressor| {
        let m = m.fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
        let p = m.predict(&xt).unwrap();
        assert!(p.iter().all(|p| p.is_finite() && *p >= 0.0));
        (p.iter().zip(&yt).map(|(p, y)| p - y * p.max(1e-9).ln())).sum::<f64>()
    };
    let (first, none) = (loss(m.clone()), loss(m.linear_leaves(false)));
    assert!(
        first < none + 0.02 * none.abs(),
        "{first}, without lines {none}"
    );
}

#[test]
fn importances_count_what_the_first_line_gains() {
    let (x, y) = smooth(20_000, 1);
    let m = GradientBoostingRegressor::new(60).max_depth(4);
    let share = |m: GradientBoostingRegressor| {
        let m = m.fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
        m.feature_importances().to_vec()
    };
    let (first, none) = (share(m.clone()), share(m.linear_leaves(false)));
    for (a, b) in first.iter().zip(&none) {
        assert!((a - b).abs() < 0.1, "{first:?}, without lines {none:?}");
    }
}

#[test]
fn many_rows_and_one_get_the_same_predictions() {
    // Missing values that go left, right or split off alone, categories,
    // shallow and deep trees, wide tables, and any number of rows.
    let mut r = Rng::seed_from_u64(9);
    for (d, depth) in [(3, 2), (5, 6), (40, 12), (700, 5)] {
        for holes in [0.0, 0.02, 0.4] {
            for codes in [false, true] {
                let n = 1_500;
                let mut x = Vec::with_capacity(n * d);
                let mut y = Vec::with_capacity(n);
                for i in 0..n {
                    let mut row: Vec<f64> = (0..d).map(|_| r.standard_normal()).collect();
                    row[1] = (i % 7) as f64;
                    let mut t = row[0] + if i % 7 == 3 { 2.0 } else { 0.0 } + row[2].abs();
                    for (f, v) in row.iter_mut().enumerate() {
                        if r.next_f64() < holes {
                            t += if f == 0 { 3.0 } else { -0.5 / d as f64 };
                            *v = f64::NAN;
                        }
                    }
                    x.extend(row);
                    y.push(t);
                }
                let x = Matrix::from_vec(n, d, x).unwrap();
                let mut m = GradientBoostingRegressor::new(12).max_depth(depth);
                let mut forest = RandomForestRegressor::new(5).max_depth(depth);
                if codes {
                    m = m.categorical(&[Category::codes(1)]);
                    forest = forest.categorical(&[Category::codes(1)]);
                }
                let m = m.fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
                let forest = forest.fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
                for rows in [1, 15, 63, 64, 65, n] {
                    let part =
                        Matrix::from_vec(rows, d, x.as_slice()[..rows * d].to_vec()).unwrap();
                    let (a, b) = (m.predict(&part).unwrap(), forest.predict(&part).unwrap());
                    for i in 0..rows {
                        let (one, two) = (m.predict_one(x.row(i)), forest.predict_one(x.row(i)));
                        let near = |a: f64, b: f64| (a - b).abs() < 1e-9 * b.abs().max(1.0);
                        assert!(near(a[i], one.unwrap()), "row {i} of {rows}, {d} columns");
                        assert!(near(b[i], two.unwrap()), "row {i} of {rows}, {d} columns");
                    }
                }
            }
        }
    }
}

#[test]
fn lines_for_counts_never_run_away() {
    // One value in 400 is far out, and all of those share a bin; and where
    // the mean is low, all counts are 0. Lines fitted to the bins' means could
    // say anything of values between those.
    let mut r = Rng::seed_from_u64(3);
    let n = 40_000;
    let mut row = || {
        let far = r.next_f64() < 0.0025;
        let a = if far {
            4.0 + 40.0 * r.next_f64().powi(4)
        } else {
            r.standard_normal()
        };
        [a, r.standard_normal()]
    };
    let x: Vec<f64> = (0..n).flat_map(|_| row()).collect();
    let mean = |v: &[f64]| (0.5 * v[0].min(4.0) + 0.3 * v[1].sin()).exp();
    let y: Vec<f64> = x.chunks(2).map(|v| mean(v).round()).collect();
    let x = Matrix::from_vec(n, 2, x).unwrap();
    for lines in [Some(true), None] {
        let mut m = GradientBoostingRegressor::new(100).loss(Loss::Poisson);
        if let Some(lines) = lines {
            m = m.linear_leaves(lines);
        }
        let p = m.fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
        let p = p.predict(&x).unwrap();
        let worst = (0..n).map(|i| p[i] / mean(x.row(i))).fold(0.0, f64::max);
        assert!(worst < 4.0, "{lines:?}: {worst} times too high");
    }
}

#[test]
fn any_number_of_categories_can_be_split_on() {
    // One more than fills a word of bits, where only the last category counts.
    for k in [2usize, 64, 65, 128, 129, 192, 193, 255] {
        for n in [1_500, 12_000] {
            let x: Vec<f64> = (0..n).map(|i| (i * 7 % k) as f64).collect();
            let y: Vec<f64> = (x.iter())
                .map(|&c| if c == (k - 1) as f64 { 5.0 } else { 1.0 })
                .collect();
            let x = Matrix::from_vec(n, 1, x).unwrap();
            let cats = [Category::codes(0)];
            let rng = &mut Rng::seed_from_u64(1);
            let t = DecisionTreeRegressor::new().categorical(&cats);
            let t = t.fit(&x, &y).unwrap().predict(&x).unwrap();
            assert!(t.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-9), "{k}");
            for even in [false, true] {
                let m = GradientBoostingRegressor::new(60).learning_rate(0.3);
                let m = m.categorical(&cats).symmetric(even).min_child_weight(0.0);
                let p = m.fit(&x, &y, rng).unwrap().predict(&x).unwrap();
                let worst = p.iter().zip(&y).map(|(a, b)| (a - b).abs());
                let worst = worst.fold(0.0, f64::max);
                assert!(worst < 0.5, "{k} of {n}, {even}: {worst}");
            }
        }
    }
}

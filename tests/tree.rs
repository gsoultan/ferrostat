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

    assert_eq!(
        DecisionTreeClassifier::new().fit(&nan, &y),
        Err(StatError::NaNInput)
    );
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
    assert_eq!(m.predict(&nan), Err(StatError::NaNInput));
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

//! ALS against its normal equations and objective; Apriori against brute
//! force.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::random::Rng;
use ferrostat::recommend::Als;
use ferrostat::rules::Apriori;
use std::collections::BTreeMap;

/// Events of `nu` users and `ni` items in two taste groups, some repeated.
fn events(nu: usize, ni: usize, seed: u64) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut rng = Rng::seed_from_u64(seed);
    let (mut u, mut i, mut v) = (vec![], vec![], vec![]);
    for user in 0..nu {
        for _ in 0..8 {
            let group = user % 2;
            let item = 2 * rng.below((ni / 2) as u64).unwrap() as usize + group;
            u.push(user);
            i.push(item);
            v.push(1.0 + rng.below(3).unwrap() as f64);
        }
    }
    (u, i, v)
}

/// The dense user × item matrix of summed values, and which pairs exist.
fn dense(nu: usize, ni: usize, u: &[usize], i: &[usize], v: &[f64]) -> (Vec<f64>, Vec<bool>) {
    let mut r = vec![0.0; nu * ni];
    let mut has = vec![false; nu * ni];
    for ((&a, &b), &c) in u.iter().zip(i).zip(v) {
        r[a * ni + b] += c;
        has[a * ni + b] = true;
    }
    (r, has)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The implicit objective Σ c (p − x·y)² + λ(Σ‖x‖² + Σ‖y‖²) over every pair.
fn implicit_objective(x: &Matrix, y: &Matrix, r: &[f64], alpha: f64, l2: f64) -> f64 {
    let ni = y.rows();
    let mut s = 0.0;
    for a in 0..x.rows() {
        for b in 0..ni {
            let v = r[a * ni + b];
            let c = 1.0 + alpha * v;
            let p = if v > 0.0 { 1.0 } else { 0.0 };
            let e = p - dot(x.row(a), y.row(b));
            s += c * e * e;
        }
    }
    s + l2 * (dot(x.as_slice(), x.as_slice()) + dot(y.as_slice(), y.as_slice()))
}

#[test]
fn implicit_als_solves_its_normal_equations_and_descends() {
    let (nu, ni, k) = (40, 30, 5);
    let (u, i, v) = events(nu, ni, 1);
    let (r, _) = dense(nu, ni, &u, &i, &v);
    let (alpha, l2) = (10.0, 0.1);
    let mut last = f64::INFINITY;
    for iters in 1..=6 {
        let m = Als::new(k)
            .iterations(iters)
            .fit(nu, ni, &u, &i, &v, &mut Rng::seed_from_u64(5))
            .unwrap();
        let obj = implicit_objective(m.user_factors(), m.item_factors(), &r, alpha, l2);
        assert!(obj <= last * (1.0 + 1e-12), "{iters}: {obj} > {last}");
        last = obj;
    }
    // The last half-step leaves every item row at its exact least-squares
    // solution: (XᵀCX + λI) y = XᵀCp, built densely here.
    let m = Als::new(k)
        .fit(nu, ni, &u, &i, &v, &mut Rng::seed_from_u64(5))
        .unwrap();
    let (x, y) = (m.user_factors(), m.item_factors());
    for b in 0..ni {
        let mut a = Matrix::zeros(k, k);
        let mut rhs = vec![0.0; k];
        for usr in 0..nu {
            let val = r[usr * ni + b];
            let c = 1.0 + alpha * val;
            let p = if val > 0.0 { 1.0 } else { 0.0 };
            for s in 0..k {
                rhs[s] += c * p * x[(usr, s)];
                for t in 0..k {
                    a[(s, t)] += c * x[(usr, s)] * x[(usr, t)];
                }
            }
        }
        for s in 0..k {
            a[(s, s)] += l2;
        }
        let res: Vec<f64> = (0..k).map(|s| dot(a.row(s), y.row(b)) - rhs[s]).collect();
        let norm = dot(&res, &res).sqrt();
        assert!(
            norm < 1e-10 * (1.0 + dot(&rhs, &rhs).sqrt()),
            "item {b}: {norm}"
        );
    }
    // Tastes come out: users recommend items of their own group.
    for usr in 0..nu {
        let top = m.recommend(usr, 3, &[]).unwrap();
        assert!(
            top.iter().all(|&it| it % 2 == usr % 2),
            "user {usr}: {top:?}"
        );
    }
    // Similar items: the brute-force cosine ranking.
    let cos = |a: usize, b: usize| {
        let (p, q) = (y.row(a), y.row(b));
        dot(p, q) / ((dot(p, p).sqrt() + 1e-12) * (dot(q, q).sqrt() + 1e-12))
    };
    let mut order: Vec<usize> = (1..ni).collect();
    order.sort_by(|&p, &q| cos(0, q).total_cmp(&cos(0, p)).then(p.cmp(&q)));
    assert_eq!(m.similar(0, 5).unwrap(), &order[..5]);
}

#[test]
fn ratings_als_solves_weighted_lambda_equations() {
    let (nu, ni, k) = (30, 20, 4);
    let (u, i, v) = events(nu, ni, 2);
    let (r, has) = dense(nu, ni, &u, &i, &v);
    let l2 = 0.05;
    let m = Als::new(k)
        .ratings(true)
        .l2(l2)
        .fit(nu, ni, &u, &i, &v, &mut Rng::seed_from_u64(3))
        .unwrap();
    // The mean is over distinct pairs (duplicates summed first).
    let pairs: Vec<f64> = (0..nu * ni).filter(|&p| has[p]).map(|p| r[p]).collect();
    let mean = pairs.iter().sum::<f64>() / pairs.len() as f64;
    assert!((m.mean() - mean).abs() < 1e-12);
    let (x, y) = (m.user_factors(), m.item_factors());
    for b in 0..ni {
        let raters: Vec<usize> = (0..nu).filter(|&a| has[a * ni + b]).collect();
        if raters.is_empty() {
            assert!(y.row(b).iter().all(|&v| v == 0.0));
            continue;
        }
        let mut a = Matrix::zeros(k, k);
        let mut rhs = vec![0.0; k];
        for &usr in &raters {
            for s in 0..k {
                rhs[s] += (r[usr * ni + b] - mean) * x[(usr, s)];
                for t in 0..k {
                    a[(s, t)] += x[(usr, s)] * x[(usr, t)];
                }
            }
        }
        for s in 0..k {
            a[(s, s)] += l2 * raters.len() as f64;
        }
        for s in 0..k {
            let res = dot(a.row(s), y.row(b)) - rhs[s];
            assert!(res.abs() < 1e-10, "item {b}: {res}");
        }
    }
}

#[test]
fn als_is_deterministic_merges_duplicates_and_checks_input() {
    let (u, i, v) = events(500, 200, 3);
    let fit = || {
        Als::new(16)
            .fit(500, 200, &u, &i, &v, &mut Rng::seed_from_u64(1))
            .unwrap()
    };
    let many = fit();
    assert!(many == looma::with_max_threads(1, fit));
    // Two events of a pair equal one with their sum.
    let a = Als::new(3)
        .fit(
            2,
            2,
            &[0, 0, 1],
            &[1, 1, 0],
            &[1.0, 2.0, 1.0],
            &mut Rng::seed_from_u64(1),
        )
        .unwrap();
    let b = Als::new(3)
        .fit(
            2,
            2,
            &[0, 1],
            &[1, 0],
            &[3.0, 1.0],
            &mut Rng::seed_from_u64(1),
        )
        .unwrap();
    assert_eq!(a, b);
    // Recommendation order: ties to the lower item, skip respected.
    let mut scores = vec![0.0; 200];
    let mut out = [0usize; 10];
    let got = many
        .recommend_into(7, &[3, 5], &mut scores, &mut out)
        .unwrap();
    assert_eq!(got, 10);
    let mut order: Vec<usize> = (0..200).filter(|&it| it != 3 && it != 5).collect();
    order.sort_by(|&p, &q| {
        many.score(7, q)
            .unwrap()
            .total_cmp(&many.score(7, p).unwrap())
            .then(p.cmp(&q))
    });
    assert_eq!(&out[..], &order[..10]);
    let hr = many.hit_rate(&u, &i, &[0, 1], &[i[0], i[8]], 10).unwrap();
    assert!((0.0..=1.0).contains(&hr));
    let mut rng = Rng::seed_from_u64(0);
    assert!(Als::new(0).fit(2, 2, &[0], &[0], &[1.0], &mut rng).is_err());
    assert!(Als::new(2).fit(2, 2, &[2], &[0], &[1.0], &mut rng).is_err());
    assert!(Als::new(2)
        .fit(2, 2, &[0], &[0], &[-1.0], &mut rng)
        .is_err());
    assert!(Als::new(2)
        .fit(2, 2, &[0], &[0], &[f64::NAN], &mut rng)
        .is_err());
    assert!(Als::new(2)
        .fit(2, 2, &[0, 1], &[0], &[1.0], &mut rng)
        .is_err());
    assert!(many.score(500, 0).is_err());
}

/// Every itemset of up to `max_len` items with its count, by brute force.
fn brute_sets(baskets: &[Vec<u32>], universe: u32, max_len: usize) -> BTreeMap<Vec<u32>, usize> {
    let mut out = BTreeMap::new();
    let sets: Vec<Vec<u32>> = baskets
        .iter()
        .map(|b| {
            let mut s = b.clone();
            s.sort_unstable();
            s.dedup();
            s
        })
        .collect();
    for mask in 1u32..(1 << universe) {
        let set: Vec<u32> = (0..universe).filter(|&i| mask >> i & 1 == 1).collect();
        if set.len() > max_len {
            continue;
        }
        let c = sets
            .iter()
            .filter(|b| set.iter().all(|i| b.contains(i)))
            .count();
        out.insert(set, c);
    }
    out
}

#[test]
fn apriori_matches_brute_force() {
    let mut rng = Rng::seed_from_u64(11);
    let universe = 12;
    for trial in 0..6 {
        let baskets: Vec<Vec<u32>> = (0..400)
            .map(|_| {
                let len = 1 + rng.below(7).unwrap() as usize;
                // Skewed items, with repeats inside a basket.
                (0..len)
                    .map(|_| {
                        (rng.below(universe as u64).unwrap() * rng.below(universe as u64).unwrap()
                            / universe as u64) as u32
                    })
                    .collect()
            })
            .collect();
        let (support, confidence, max_len) = (0.02 + 0.01 * trial as f64, 0.3, 2 + trial % 3);
        let mined = Apriori::new()
            .min_support(support)
            .min_confidence(confidence)
            .max_len(max_len)
            .fit(&baskets)
            .unwrap();
        let all = brute_sets(&baskets, universe, max_len);
        let min_count = ((support * 400.0 + 0.999_999) as usize).max(1);
        let frequent: BTreeMap<Vec<u32>, usize> = all
            .iter()
            .filter(|(_, &c)| c >= min_count)
            .map(|(s, &c)| (s.clone(), c))
            .collect();
        let got: BTreeMap<Vec<u32>, usize> = mined.itemsets().iter().cloned().collect();
        assert_eq!(got, frequent, "trial {trial}");
        // Rules, brute force.
        let mut expect = vec![];
        for (set, &c) in &frequent {
            if set.len() < 2 {
                continue;
            }
            for (x, &then) in set.iter().enumerate() {
                let ante: Vec<u32> = set
                    .iter()
                    .enumerate()
                    .filter(|&(p, _)| p != x)
                    .map(|(_, &v)| v)
                    .collect();
                let conf = c as f64 / frequent[&ante] as f64;
                if conf >= confidence {
                    let lift = conf / (frequent[&vec![then]] as f64 / 400.0);
                    expect.push((ante, then, c, conf, lift));
                }
            }
        }
        assert_eq!(mined.rules().len(), expect.len());
        for r in mined.rules() {
            let e = expect
                .iter()
                .find(|e| e.0 == r.antecedent && e.1 == r.consequent)
                .unwrap();
            assert_eq!((r.count, r.confidence, r.lift), (e.2, e.3, e.4));
            assert_eq!(r.support, e.2 as f64 / 400.0);
        }
        assert!(mined.rules().windows(2).all(|w| w[0].lift >= w[1].lift));
    }
    let empty: [&[u32]; 0] = [];
    assert!(Apriori::new().fit(&empty).is_err());
    assert!(Apriori::new().min_support(0.0).fit(&[[1u32]]).is_err());
    assert!(Apriori::new().max_len(1).fit(&[[1u32]]).is_err());
    let top = Apriori::new()
        .min_support(0.5)
        .min_confidence(0.0)
        .top(1)
        .fit(&[[1u32, 2], [1, 2]])
        .unwrap();
    assert_eq!(top.rules().len(), 1);
}

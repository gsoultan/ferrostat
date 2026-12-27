//! Models trained by a group whose members each hold a share of the rows.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::cast_precision_loss)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use std::net::{SocketAddr, TcpListener};
use std::time::Duration;

/// Runs `f` at each of `size` members, linked by TCP.
fn group<T: Send>(size: usize, f: impl Fn(&TcpGroup) -> T + Sync) -> Vec<T> {
    let held: Vec<_> = (0..size)
        .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
        .collect();
    let at: Vec<SocketAddr> = held.iter().map(|l| l.local_addr().unwrap()).collect();
    drop(held);
    std::thread::scope(|s| {
        let all: Vec<_> = (0..size)
            .map(|rank| {
                let (at, f) = (&at, &f);
                s.spawn(move || f(&TcpGroup::join(rank, at, Duration::from_secs(60)).unwrap()))
            })
            .collect();
        all.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

/// Rows of 6 columns, and a target with a product and a flip in it.
fn table(n: usize, seed: u64) -> (Matrix, Vec<f64>) {
    let mut rng = Rng::seed_from_u64(seed);
    let x: Vec<f64> = (0..n * 6).map(|_| rng.standard_normal()).collect();
    let y = (x.as_chunks::<6>().0.iter())
        .map(|r| r[0] + r[1] * r[2] + if r[3] > 0.0 { r[4] } else { -r[4] })
        .collect();
    (Matrix::from_vec(n, 6, x).unwrap(), y)
}

/// The shares are not equally large.
fn share<T: Copy>(x: &Matrix, y: &[T], g: &TcpGroup) -> (Matrix, Vec<T>) {
    let (n, d) = x.shape();
    let end = |r: usize| n * r * (r + 1) / (g.size() * (g.size() + 1));
    let rows = end(g.rank())..end(g.rank() + 1);
    let part = x.as_slice()[rows.start * d..rows.end * d].to_vec();
    (
        Matrix::from_vec(rows.len(), d, part).unwrap(),
        y[rows].to_vec(),
    )
}

fn off(p: &[f64], y: &[f64]) -> f64 {
    p.iter().zip(y).map(|(p, y)| (p - y).powi(2)).sum::<f64>() / y.len() as f64
}

#[test]
fn a_group_boosts_large_tables_as_well_as_one_process() {
    let ((x, y), (xt, yt)) = (table(60_000, 1), table(5_000, 2));
    let plain = GradientBoostingRegressor::new(30).max_depth(5);
    let rng = || Rng::seed_from_u64(3);
    for m in [
        plain.clone(),
        plain.clone().linear_leaves(true),
        plain.clone().linear_leaves(false),
        plain.clone().split_rows(20_000).linear_leaves(false),
        plain.clone().split_rows(20_000).linear_leaves(true),
        plain.max_leaves(20),
    ] {
        let alone = m.fit(&x, &y, &mut rng()).unwrap();
        let alone = off(&alone.predict(&xt).unwrap(), &yt);
        for size in [1, 3] {
            let all = group(size, |g| {
                let (x, y) = share(&x, &y, g);
                m.fit_shared(&x, &y, None, g, &mut rng()).unwrap()
            });
            assert!(all.iter().all(|m| *m == all[0]));
            let error = off(&all[0].predict(&xt).unwrap(), &yt);
            assert!(error < 1.15 * alone, "{m:?}: {error}, alone {alone}");
        }
    }
}

#[test]
fn a_group_boosts_classes_missing_values_and_categories() {
    let (mut x, y) = table(40_000, 4);
    for i in 0..x.rows() {
        let r = x.row_mut(i);
        r[5] = (r[5] * 2.0).abs().floor().min(4.0);
        if i % 7 == 0 {
            r[0] = f64::NAN;
        }
    }
    for k in [2, 3] {
        let c: Vec<usize> = (y.iter())
            .map(|v| ((v + 1.0).max(0.0) as usize).min(k - 1))
            .collect();
        let m = GradientBoostingClassifier::new(15)
            .max_depth(4)
            .categorical(&[Category::codes(5)]);
        for m in [m.clone(), m.split_rows(10_000)] {
            let right = |m: &FittedGradientBoostingClassifier| {
                let p = m.predict(&x).unwrap();
                p.iter().zip(&c).filter(|(a, b)| a == b).count()
            };
            let alone = right(&m.fit(&x, &c, &mut Rng::seed_from_u64(5)).unwrap());
            let all = group(4, |g| {
                let (x, c) = share(&x, &c, g);
                m.fit_shared(&x, &c, None, g, &mut Rng::seed_from_u64(5))
                    .unwrap()
            });
            assert!(all.iter().all(|m| *m == all[0]));
            let together = right(&all[0]);
            assert!(together + 400 > alone, "{together}, alone {alone}");
        }
    }
}

#[test]
fn a_member_may_have_none_of_a_nodes_rows() {
    // Sorted by the feature that matters: each member has its own end.
    let n = 30_000;
    let x: Vec<f64> = (0..n * 2)
        .map(|i| {
            if i % 2 == 0 {
                (i / 2) as f64
            } else {
                (i % 13) as f64
            }
        })
        .collect();
    let y: Vec<f64> = (0..n).map(|i| (i / 3_000) as f64).collect();
    let x = Matrix::from_vec(n, 2, x).unwrap();
    for lines in [false, true] {
        let all = group(3, |g| {
            let (x, y) = share(&x, &y, g);
            GradientBoostingRegressor::new(40)
                .max_depth(4)
                .linear_leaves(lines)
                .fit_shared(&x, &y, None, g, &mut Rng::seed_from_u64(0))
                .unwrap()
        });
        assert!(all.iter().all(|m| *m == all[0]));
        let error = off(&all[0].predict(&x).unwrap(), &y);
        assert!(error < 0.01, "{error}");
    }
}

#[test]
fn a_group_trains_networks_as_well_as_one_process() {
    let ((x, y), (xt, yt)) = (table(12_000, 6), table(4_000, 7));
    let m = MlpRegressor::new().networks(4).hidden_layers(&[32, 32]);
    let alone = m.fit(&x, &y, &mut Rng::seed_from_u64(8)).unwrap();
    let alone = off(&alone.predict(&xt).unwrap(), &yt);
    for size in [1, 2, 3] {
        // Members' own seeds don't matter: the first's hold.
        let all = group(size, |g| {
            let (x, y) = share(&x, &y, g);
            let mut rng = Rng::seed_from_u64(8 + g.rank() as u64);
            let m = m.fit_shared(&x, &y, g, &mut rng).unwrap();
            m.predict(&xt).unwrap()
        });
        assert!(all.iter().all(|p| *p == all[0]));
        let error = off(&all[0], &yt);
        assert!(error < 1.3 * alone, "{size}: {error}, alone {alone}");
    }

    let class = |y: &[f64]| y.iter().map(|&v| usize::from(v > 0.5)).collect::<Vec<_>>();
    let (c, ct) = (class(&y), class(&yt));
    let all = group(2, |g| {
        let (x, c) = share(&x, &c, g);
        let m = MlpClassifier::new().networks(3).hidden_layers(&[32, 32]);
        let m = m.fit_shared(&x, &c, g, &mut Rng::seed_from_u64(9)).unwrap();
        m.predict(&xt).unwrap()
    });
    assert_eq!(all[0], all[1]);
    let wrong = all[0].iter().zip(&ct).filter(|(a, b)| a != b).count();
    assert!(wrong < 200, "{wrong} of 4000");
}

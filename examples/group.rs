//! Trains one model across processes, each with its share of the rows of
//! `against_mimir`'s tables, linked by TCP.
//!
//! ```text
//! cargo run --release --example against_mimir -- make DIR
//! cargo run --release --example group -- DIR MEMBERS [TABLE,TABLE...]
//! ```
//!
//! The members run on this machine and share its cores out evenly. Every
//! line is the library, the table, the model, the seconds from when all
//! have their rows to when the last has the model, and the error against
//! the truth, as in `against_mimir`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::cast_precision_loss)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use std::net::{SocketAddr, TcpListener};
use std::process::Command;
use std::time::{Duration, Instant};

const TABLES: &str = "friedman,additive,interaction,steps,heavy_noise,counts,two_classes,\
                      rare_class,three_classes";

struct Table {
    kind: usize,
    x: Matrix,
    y: Vec<f64>,
    test: Matrix,
    truth: Vec<f64>,
}

/// Member `rank`'s share of the table at `path`, and all test rows.
fn read(path: &str, rank: usize, size: usize) -> Table {
    let bytes = std::fs::read(path).expect("make the tables first");
    let (words, _) = bytes.as_chunks::<4>();
    let head = |i: usize| u32::from_le_bytes(words[i]) as usize;
    let (n, test, d, kind) = (head(0), head(1), head(2), head(3));
    let some = |from: usize, len: usize| -> Vec<f64> {
        (words[4 + from..][..len].iter())
            .map(|w| f64::from(f32::from_le_bytes(*w)))
            .collect()
    };
    let (from, to) = (n * rank / size, n * (rank + 1) / size);
    let (m, cells) = (to - from, (n + test) * d);
    Table {
        kind,
        x: Matrix::from_vec(m, d, some(from * d, m * d)).unwrap(),
        test: Matrix::from_vec(test, d, some(n * d, test * d)).unwrap(),
        y: some(cells + from, m),
        truth: some(cells + n + test, words.len() - 4 - cells - n - test),
    }
}

/// Trains and answers the test rows.
fn run(model: &str, t: &Table, g: &TcpGroup) -> (f64, Vec<f64>) {
    let rng = &mut Rng::seed_from_u64(1);
    let lines = model == "boosted_trees_lines";
    let start = Instant::now();
    let done = |g: &TcpGroup| {
        g.sum(&mut [0.0]).unwrap();
        start.elapsed().as_secs_f64()
    };
    if t.kind < 2 {
        let p: Box<dyn Predict<Output = f64>> = if model == "neural_net" {
            let m = MlpRegressor::new().counts(t.kind == 1);
            Box::new(m.fit_shared(&t.x, &t.y, g, rng).unwrap())
        } else {
            let mut m = GradientBoostingRegressor::new(100)
                .max_depth(6)
                .learning_rate(0.1)
                .loss([Loss::SquaredError, Loss::Poisson][t.kind]);
            if lines {
                m = m.linear_leaves(true);
            }
            Box::new(m.fit_shared(&t.x, &t.y, None, g, rng).unwrap())
        };
        return (done(g), p.predict(&t.test).unwrap());
    }
    let y: Vec<usize> = t.y.iter().map(|&v| v as usize).collect();
    let p: Box<dyn PredictProba> = if model == "neural_net" {
        Box::new(MlpClassifier::new().fit_shared(&t.x, &y, g, rng).unwrap())
    } else {
        let mut m = GradientBoostingClassifier::new(100)
            .max_depth(6)
            .learning_rate(0.1);
        if lines {
            m = m.linear_leaves(true);
        }
        Box::new(m.fit_shared(&t.x, &y, None, g, rng).unwrap())
    };
    let secs = done(g);
    (secs, p.predict_proba(&t.test).unwrap().as_slice().to_vec())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a[0] == "member" {
        let rank: usize = a[2].parse().unwrap();
        looma::ThreadPoolBuilder::new()
            .num_threads(a[3].parse().unwrap())
            .build_global()
            .unwrap();
        let at: Vec<SocketAddr> = a[5..].iter().map(|v| v.parse().unwrap()).collect();
        let g = TcpGroup::join(rank, &at, Duration::from_secs(120)).unwrap();
        for table in a[4].split(',') {
            let t = read(&format!("{}/{table}.bin", a[1]), rank, at.len());
            for model in ["boosted_trees", "boosted_trees_lines", "neural_net"] {
                g.sum(&mut [0.0]).unwrap();
                let (secs, p) = run(model, &t, &g);
                if rank > 0 {
                    continue;
                }
                assert_eq!(p.len(), t.truth.len());
                let off = p.iter().zip(&t.truth).map(|(p, t)| (p - t).powi(2));
                let error = off.sum::<f64>() / p.len() as f64;
                println!("ferrostat\t{table}\t{model}\t{secs:.3}\t{error:.6}");
            }
        }
        return;
    }
    let size: usize = a[1].parse().expect("how many members");
    let held: Vec<_> = (0..size)
        .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
        .collect();
    let at: Vec<String> = (held.iter())
        .map(|l| l.local_addr().unwrap().to_string())
        .collect();
    drop(held);
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let members: Vec<_> = (0..size)
        .map(|rank| {
            Command::new(std::env::current_exe().unwrap())
                .args(["member", &a[0], &rank.to_string()])
                .arg((cores / size).max(1).to_string())
                .arg(a.get(2).map_or(TABLES, String::as_str))
                .args(&at)
                .spawn()
                .unwrap()
        })
        .collect();
    for mut m in members {
        assert!(m.wait().unwrap().success());
    }
}

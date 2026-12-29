//! Boosted trees on the real tables that `benches/mimir/real.py` makes:
//!
//! `cargo run --release --example real_tables -- DIR [rounds=N] [rate=R] [patience=N]`
//!
//! or, with `model=forest`, random forests of 100 trees, and with
//! `model=networks` networks, both as they come. The settings and the lines
//! written are those of `real.py run`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::{
    Category, GradientBoostingClassifier, GradientBoostingRegressor, MlpClassifier, MlpRegressor,
    Predict, PredictProba, RandomForestClassifier, RandomForestRegressor,
};
use ferrostat::random::Rng;
use std::time::Instant;

/// Processor seconds of this process (Linux).
fn cpu() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let f: Vec<&str> = stat.rsplit(") ").next().unwrap_or("").split(' ').collect();
    let of = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    (of(11) + of(12)) / 100.0
}

/// The rows of `x`, `d` numbers each, with a column of ones and zeros for each
/// of the `codes[j]` codes of column `j`, unless that is 1.
fn spread(x: &[f64], codes: &[usize]) -> Matrix {
    let d = codes.len();
    let wide: usize = codes.iter().sum();
    let mut v = Vec::with_capacity(x.len() / d * wide);
    for row in x.chunks_exact(d) {
        for (&x, &k) in row.iter().zip(codes) {
            if k == 1 {
                v.push(x);
            } else {
                v.extend((0..k).map(|c| f64::from(u8::from(x as usize == c))));
            }
        }
    }
    Matrix::from_vec(x.len() / d, wide, v).unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let set = |key: &str, or: f64| {
        let of = |a: &String| a.strip_prefix(key)?.strip_prefix('=')?.parse().ok();
        args[1..].iter().find_map(of).unwrap_or(or)
    };
    let (rounds, rate) = (set("rounds", 2000.0) as usize, set("rate", 0.1));
    let patience = set("patience", 50.0) as usize;
    let model = args[1..].iter().find_map(|a| a.strip_prefix("model="));
    let model = model.unwrap_or("trees");
    let name = match model {
        "trees" => "ferrostat".to_owned(),
        _ => format!("ferrostat {model}"),
    };
    let mut files: Vec<_> = (std::fs::read_dir(&args[0]).unwrap())
        .map(|f| f.unwrap().path())
        .filter(|f| f.extension().is_some_and(|e| e == "bin"))
        .collect();
    files.sort();
    for file in files {
        let bytes = std::fs::read(&file).unwrap();
        let words = bytes.as_chunks::<8>().0;
        let count = |i: usize| i64::from_le_bytes(words[i]) as usize;
        let [n, d, a, b, two] = [0, 1, 2, 3, 4].map(count);
        let v: Vec<f64> = (words[5 + d..].iter())
            .map(|w| f64::from_le_bytes(*w))
            .collect();
        let (x, y) = v.split_at(n * d);
        let part = |i: usize, j: usize| Matrix::from_vec(j - i, d, x[i * d..j * d].to_vec());
        let (train, stop, test) = (
            part(0, a).unwrap(),
            part(a, b).unwrap(),
            part(b, n).unwrap(),
        );
        // Codes above 255 are amounts to ferrostat.
        let most = |j: usize| x.iter().skip(j).step_by(d).fold(0.0f64, |m, v| m.max(*v));
        let categories: Vec<Category> = (0..d)
            .filter(|&j| count(5 + j) == 1 && most(j) < 255.0)
            .map(Category::codes)
            .collect();
        let mut rng = Rng::seed_from_u64(1);
        let (t, c, wanted) = (Instant::now(), cpu(), &y[b..]);
        let mean = |sum: f64| sum / wanted.len() as f64;
        // Forests and networks learn from the rows to stop by too. Networks get
        // categories as columns of ones and zeros.
        let codes: Vec<usize> = (0..d)
            .map(|j| match most(j) as usize + 1 {
                k @ 3..=100 if model == "networks" && count(5 + j) == 1 => k,
                _ => 1,
            })
            .collect();
        let (all, test) = if model == "trees" {
            (None, test)
        } else {
            (
                Some(spread(&x[..b * d], &codes)),
                spread(&x[b * d..], &codes),
            )
        };
        let (kind, error, trees) = if two == 1 {
            let class = |y: &[f64]| y.iter().map(|v| *v as usize).collect::<Vec<_>>();
            let (p, trees) = match (&all, model) {
                (Some(x), "forest") => {
                    let m = RandomForestClassifier::new(100);
                    let m = m.fit(x, &class(&y[..b]), &mut rng).unwrap();
                    (m.predict_proba(&test), m.n_trees())
                }
                (Some(x), _) => {
                    let m = MlpClassifier::new().fit(x, &class(&y[..b]), &mut rng);
                    let m = m.unwrap();
                    (m.predict_proba(&test), m.epochs().0)
                }
                _ => {
                    let (own, stopping) = (class(&y[..a]), class(&y[a..b]));
                    let m = GradientBoostingClassifier::new(rounds)
                        .learning_rate(rate)
                        .early_stopping(patience)
                        .categorical(&categories)
                        .fit_with_validation(&train, &own, &stop, &stopping, &mut rng)
                        .unwrap();
                    (m.predict_proba(&test), m.n_rounds())
                }
            };
            let p = p.unwrap();
            let loss = |(i, y): (usize, &f64)| -p.row(i)[usize::from(*y > 0.5)].max(1e-15).ln();
            let sum = wanted.iter().enumerate().map(loss).sum();
            ("classes", mean(sum), trees)
        } else {
            let (p, trees) = match (&all, model) {
                (Some(x), "forest") => {
                    let m = RandomForestRegressor::new(100);
                    let m = m.fit(x, &y[..b], &mut rng).unwrap();
                    (m.predict(&test), m.n_trees())
                }
                (Some(x), _) => {
                    let m = MlpRegressor::new().fit(x, &y[..b], &mut rng).unwrap();
                    (m.predict(&test), m.epochs().0)
                }
                _ => {
                    let m = GradientBoostingRegressor::new(rounds)
                        .learning_rate(rate)
                        .early_stopping(patience)
                        .categorical(&categories)
                        .fit_with_validation(&train, &y[..a], &stop, &y[a..b], &mut rng)
                        .unwrap();
                    (m.predict(&test), m.n_rounds())
                }
            };
            let p = p.unwrap();
            let sum = wanted.iter().zip(&p).map(|(y, p)| (y - p).powi(2)).sum();
            ("amounts", mean(sum).sqrt(), trees)
        };
        println!(
            "{}\t{kind}\t{name}\t{error:.6}\t{:.2}\t{:.2}\t{trees}",
            file.file_stem().unwrap().to_string_lossy(),
            t.elapsed().as_secs_f64(),
            cpu() - c,
        );
    }
}

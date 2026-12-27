//! Classic classifiers on the tables of `against_mimir make`, as
//! `benches/mimir/classify.py` and `classify.go` run them in other libraries.
//! `classify DIR [MODEL ...]` prints the library, the table, the model, the
//! rows, the fastest of three fits, the seconds to predict, the mean squared
//! error of the probabilities (`-` for a model without them) and the percentage
//! of 10,000 unseen rows whose class is not the likeliest one.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use std::time::Instant;

const TEST: usize = 10_000;

fn largest(p: &[f64]) -> usize {
    (0..p.len()).fold(0, |b, j| if p[j] > p[b] { j } else { b })
}

/// Fits three times and predicts.
fn report<M>(
    (table, model, rows, k): (&str, &str, usize, usize),
    truth: &[f64],
    fit: impl Fn() -> M,
    proba: impl Fn(&M) -> Option<Matrix>,
    predict: impl Fn(&M) -> Vec<usize>,
) {
    let (mut best, mut last) = (f64::INFINITY, None);
    for _ in 0..3 {
        let start = Instant::now();
        last = Some(fit());
        best = best.min(start.elapsed().as_secs_f64());
    }
    let m = last.unwrap();
    let start = Instant::now();
    let p = proba(&m);
    let labels = match &p {
        Some(p) => p.as_slice().chunks(k).map(largest).collect(),
        None => predict(&m),
    };
    let secs = start.elapsed().as_secs_f64();
    let wrong = (labels.iter().zip(truth.chunks(k)))
        .filter(|(l, t)| **l != largest(t))
        .count();
    let error = p.map_or("-".into(), |p| {
        let sum: f64 = p
            .as_slice()
            .iter()
            .zip(truth)
            .map(|(p, t)| (p - t).powi(2))
            .sum();
        format!("{:.6}", sum / truth.len() as f64)
    });
    let wrong = 100.0 * wrong as f64 / TEST as f64;
    println!("ferrostat\t{table}\t{model}\t{rows}\t{best:.3}\t{secs:.3}\t{error}\t{wrong:.2}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    for table in ["two_classes", "three_classes"] {
        let bytes = std::fs::read(format!("{}/{table}.bin", args[0])).expect("run `make` first");
        let (words, _) = bytes.as_chunks::<4>();
        let head: Vec<usize> = (words[..4].iter())
            .map(|w| u32::from_le_bytes(*w) as usize)
            .collect();
        let v: Vec<f64> = (words[4..].iter())
            .map(|w| f64::from(f32::from_le_bytes(*w)))
            .collect();
        let (n, test, d, k) = (head[0], head[1], head[2], head[3]);
        let (x, rest) = v.split_at((n + test) * d);
        let (y, truth) = rest.split_at(n + test);
        let truth = &truth[..TEST * k];
        let xt = Matrix::from_vec(TEST, d, x[n * d..(n + TEST) * d].to_vec()).unwrap();
        let some = |rows: usize| {
            let rows = rows.min(n);
            let y: Vec<usize> = y[..rows].iter().map(|&v| v as usize).collect();
            (
                Matrix::from_vec(rows, d, x[..rows * d].to_vec()).unwrap(),
                y,
            )
        };
        let rng = || Rng::seed_from_u64(1);
        let wanted = |model: &str| args.len() < 2 || args[1..].iter().any(|a| a == model);
        macro_rules! run {
            ($model:literal, $rows:expr, $proba:expr, |$x:ident, $y:ident| $fit:expr) => {
                if wanted($model) {
                    let ($x, $y) = &some($rows);
                    let what = (table, $model, $x.rows(), k);
                    report(
                        what,
                        truth,
                        || $fit.unwrap(),
                        $proba,
                        |m| m.predict(&xt).unwrap(),
                    );
                }
            };
        }
        run!("logistic", n, |m| m.predict_proba(&xt).ok(), |x, y| {
            LogisticRegression::new().fit(x, y)
        });
        run!("naive_bayes", n, |m| m.predict_proba(&xt).ok(), |x, y| {
            GaussianNb::new().fit(x, y)
        });
        run!("random_forest", n, |m| m.predict_proba(&xt).ok(), |x, y| {
            RandomForestClassifier::new(50)
                .max_depth(12)
                .fit(x, y, &mut rng())
        });
        run!(
            "neighbors",
            100_000,
            |m| m.predict_proba(&xt).ok(),
            |x, y| { KnnClassifier::new().k(50).fit(x, y) }
        );
        run!("linear_svm", n, |_| None, |x, y| LinearSvc::new().fit(
            x,
            y,
            &mut rng()
        ));
        run!("svm", 20_000, |_| None, |x, y| Svc::new().fit(x, y));
    }
}

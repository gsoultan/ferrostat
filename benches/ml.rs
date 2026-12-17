//! Benchmarks for the machine learning estimators on big tables: one
//! million rows of 20 features in release builds (`cargo bench --bench ml`),
//! ten thousand under `cargo test --benches` (debug smoke test).

use std::hint::black_box;

mod harness;

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use harness::Bencher;

const ROWS: usize = if cfg!(debug_assertions) {
    10_000
} else {
    1_000_000
};
const FEATURES: usize = 20;

fn table(seed: u64) -> (Matrix, Vec<usize>, Vec<f64>) {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(ROWS, FEATURES);
    rng.fill_standard_normal(x.as_mut_slice());
    let mut labels = vec![0; ROWS];
    let mut target = vec![0.0; ROWS];
    for i in 0..ROWS {
        let row = x.row(i);
        let s = row[0] - 0.5 * row[1] + 0.25 * row[2] + 0.5 * rng.standard_normal();
        labels[i] = if s < -0.5 {
            0
        } else if s < 0.5 {
            1
        } else {
            2
        };
        target[i] = 2.0 * row[0] - row[3] + 0.1 * rng.standard_normal();
    }
    (x, labels, target)
}

fn main() {
    let mut b = Bencher::from_args();
    let (x, y, t) = table(1);
    let binary: Vec<usize> = y.iter().map(|&c| usize::from(c == 2)).collect();
    let rows = ROWS as u64;

    b.group("fit");
    b.run("linear_ols", rows, || {
        LinearRegression::new().fit(black_box(&x), &t)
    });
    b.run("linear_elastic_net", rows, || {
        LinearRegression::new()
            .l1(0.01)
            .l2(0.01)
            .fit(black_box(&x), &t)
    });
    b.run("logistic_binary_l2", rows, || {
        LogisticRegression::new()
            .l2(1e-4)
            .fit(black_box(&x), &binary)
    });
    b.run("logistic_multinomial_l2", rows, || {
        LogisticRegression::new().l2(1e-4).fit(black_box(&x), &y)
    });
    b.run("logistic_binary_l1", rows, || {
        LogisticRegression::new()
            .l1(1e-3)
            .fit(black_box(&x), &binary)
    });
    b.run("gaussian_nb", rows, || {
        GaussianNb::new().fit(black_box(&x), &y)
    });
    b.run("kmeans_8", rows, || {
        KMeans::new(8).fit(black_box(&x), &mut Rng::seed_from_u64(2))
    });

    b.group("predict");
    let lin = LinearRegression::new().fit(&x, &t).ok();
    let log = LogisticRegression::new().l2(1e-4).fit(&x, &y).ok();
    let gnb = GaussianNb::new().fit(&x, &y).ok();
    let km = KMeans::new(8).fit(&x, &mut Rng::seed_from_u64(2)).ok();
    let mut values = vec![0.0; ROWS];
    let mut labels = vec![0usize; ROWS];
    let mut proba = Matrix::zeros(ROWS, 3);
    if let (Some(lin), Some(log), Some(gnb), Some(km)) = (lin, log, gnb, km) {
        b.run("linear", rows, || {
            lin.predict_into(black_box(&x), &mut values)
        });
        b.run("logistic_proba", rows, || {
            log.predict_proba_into(black_box(&x), &mut proba)
        });
        b.run("gaussian_nb", rows, || {
            gnb.predict_into(black_box(&x), &mut labels)
        });
        b.run("kmeans", rows, || {
            km.predict_into(black_box(&x), &mut labels)
        });
    }
    // k-NN compares every query with every training row: 50 000 × 10 000.
    let train = Matrix::from_vec(
        10_000.min(ROWS),
        FEATURES,
        x.as_slice()[..10_000.min(ROWS) * FEATURES].to_vec(),
    );
    let queries = 50_000.min(ROWS);
    let q = Matrix::from_vec(
        queries,
        FEATURES,
        x.as_slice()[..queries * FEATURES].to_vec(),
    );
    if let (Ok(train), Ok(q)) = (train, q) {
        if let Ok(knn) = KnnClassifier::new().k(10).fit(&train, &y[..train.rows()]) {
            let mut out = vec![0usize; q.rows()];
            b.run("knn_10", q.rows() as u64, || {
                knn.predict_into(black_box(&q), &mut out)
            });
        }
    }
}

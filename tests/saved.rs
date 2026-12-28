//! Trained models as `.mim` files: the graph answers as the model does, and
//! so does the model read again.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::map::Map;
use ferrostat::ml::*;
use ferrostat::model::{Feed, Model};
use ferrostat::random::Rng;

const COLUMNS: usize = 6;

/// Rows that 32-bit floats hold exactly: four amounts, codes of nine
/// categories, and whether a row is of a second kind. With `gaps`, some
/// amounts and codes are missing.
fn rows(n: usize, seed: u64, gaps: bool) -> Matrix {
    let mut rng = Rng::seed_from_u64(seed);
    let mut v = Vec::with_capacity(n * COLUMNS);
    for _ in 0..n {
        for _ in 0..4 {
            v.push(f64::from((rng.next_f64() * 4.0 - 2.0) as f32));
        }
        v.push((rng.next_f64() * 9.0).floor());
        v.push(f64::from(u8::from(rng.next_f64() < 0.4)));
        if gaps {
            let from = v.len() - COLUMNS;
            for v in &mut v[from..from + 5] {
                if rng.next_f64() < 0.1 {
                    *v = f64::NAN;
                }
            }
        }
    }
    Matrix::from_vec(n, COLUMNS, v).unwrap()
}

fn score(r: &[f64]) -> f64 {
    let or = |v: f64| if v.is_nan() { 0.3 } else { v };
    let c = if r[4].is_nan() {
        0.0
    } else {
        (r[4] * 1.7).sin()
    };
    2.0 * or(r[0]) + (3.0 * or(r[1])).sin() + or(r[2]) * or(r[3]) + 2.0 * c + r[5]
}

fn values(x: &Matrix) -> Vec<f64> {
    (0..x.rows()).map(|i| score(x.row(i))).collect()
}

fn classes(x: &Matrix, k: usize) -> Vec<usize> {
    let class = |v: f64| ((v + 3.0) / 6.0 * k as f64).clamp(0.0, k as f64 - 1.0) as usize;
    values(x).into_iter().map(class).collect()
}

fn model(m: &impl Export) -> Model {
    Model::from_map(Map::from_bytes(&m.to_mim().unwrap()).unwrap()).unwrap()
}

/// What the graph's output called `name` says of the rows.
fn run(m: &Model, x: &Matrix, name: &str) -> Vec<f64> {
    let rows: Vec<f32> = x.as_slice().iter().map(|&v| v as f32).collect();
    let mut s = m.session().unwrap();
    s.run(&[("input", Feed::Floats(&rows, &[x.rows(), x.cols()]))])
        .unwrap();
    s.floats(name)
        .unwrap()
        .iter()
        .map(|&v| f64::from(v))
        .collect()
}

fn near(a: &[f64], b: &[f64], by: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= by * b.abs().max(1.0),
            "{what}: {i}: {a} for {b}"
        );
    }
}

fn regressor<M: Export + Restore + Predict<Output = f64>>(m: &M, x: &Matrix, what: &str) {
    let file = model(m);
    let want = m.predict(x).unwrap();
    near(&run(&file, x, "output"), &want, 2e-5, what);
    // One row, too.
    let one = Matrix::from_vec(1, x.cols(), x.row(3).to_vec()).unwrap();
    near(&run(&file, &one, "output"), &want[3..4], 2e-5, what);
    let again = M::restore(&file).unwrap();
    near(&again.predict(x).unwrap(), &want, 2e-6, what);
}

fn classifier<M: Export + Restore + PredictProba>(m: &M, x: &Matrix, what: &str) {
    let file = model(m);
    let want = m.predict_proba(x).unwrap();
    near(&run(&file, x, "probabilities"), want.as_slice(), 1e-5, what);
    // The softmax of the first output says the same.
    let mut p = run(&file, x, "output");
    for p in p.chunks_exact_mut(want.cols()) {
        let most = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        p.iter_mut().for_each(|v| *v = (*v - most).exp());
        let sum: f64 = p.iter().sum();
        p.iter_mut().for_each(|v| *v /= sum);
    }
    near(&p, want.as_slice(), 1e-5, what);
    let again = M::restore(&file).unwrap();
    assert_eq!(again.n_classes(), m.n_classes());
    let p = again.predict_proba(x).unwrap();
    near(p.as_slice(), want.as_slice(), 2e-6, what);
}

#[test]
fn linear_models() {
    let x = rows(400, 1, false);
    let m = LinearRegression::new().fit(&x, &values(&x)).unwrap();
    regressor(&m, &x, "linear");
    for k in [2, 3] {
        let m = LogisticRegression::new().fit(&x, &classes(&x, k)).unwrap();
        classifier(&m, &x, "logistic");
    }
}

#[test]
fn single_trees_and_forests() {
    let cats = [Category::codes(4), Category::one_hot(5, 1)];
    for gaps in [false, true] {
        let (x, more) = (rows(1500, 2, gaps), rows(500, 3, gaps));
        let (y, c) = (values(&x), classes(&x, 3));
        let m = DecisionTreeRegressor::new().categorical(&cats).fit(&x, &y);
        regressor(&m.unwrap(), &more, "tree");
        let m = DecisionTreeClassifier::new().categorical(&cats).fit(&x, &c);
        classifier(&m.unwrap(), &more, "tree of classes");
        let mut rng = Rng::seed_from_u64(4);
        let m = RandomForestRegressor::new(20).fit(&x, &y, &mut rng);
        regressor(&m.unwrap(), &more, "forest");
        let m = RandomForestClassifier::new(20).categorical(&cats);
        classifier(
            &m.fit(&x, &c, &mut rng).unwrap(),
            &more,
            "forest of classes",
        );
    }
}

#[test]
fn boosted_trees() {
    for gaps in [false, true] {
        let (x, more) = (rows(3000, 5, gaps), rows(700, 6, gaps));
        let y = values(&x);
        for lines in [true, false] {
            for cats in [&[][..], &[Category::codes(4)]] {
                let mut rng = Rng::seed_from_u64(7);
                let m = GradientBoostingRegressor::new(40)
                    .linear_leaves(lines)
                    .categorical(cats);
                let m = m.fit(&x, &y, &mut rng).unwrap();
                regressor(&m, &more, "boosted");
                for k in [2, 4] {
                    let m = GradientBoostingClassifier::new(20)
                        .linear_leaves(lines)
                        .categorical(cats);
                    let m = m.fit(&x, &classes(&x, k), &mut rng).unwrap();
                    classifier(&m, &more, "boosted classes");
                }
            }
        }
        let counts: Vec<f64> = y.iter().map(|v| (v / 2.0).exp().round()).collect();
        let m = GradientBoostingRegressor::new(30).loss(Loss::Poisson);
        let m = m.fit(&x, &counts, &mut Rng::seed_from_u64(8)).unwrap();
        regressor(&m, &more, "boosted counts");
    }
}

#[test]
fn one_hot_columns_are_read_as_categories() {
    let mut rng = Rng::seed_from_u64(9);
    let mut v = Vec::new();
    let mut y = Vec::new();
    for _ in 0..600 {
        // The fifth of the draws has none set, and some have two.
        let c = (rng.next_f64() * 5.0) as usize;
        let mut row = [0.0; 5];
        row[4] = f64::from(rng.next_f64() as f32);
        if c < 4 {
            row[c] = 1.0;
            if rng.next_f64() < 0.1 {
                row[3] = 1.0;
            }
        }
        y.push([3.0, -1.0, 2.0, 0.5, 9.0][c] + row[4]);
        v.extend(row);
    }
    let x = Matrix::from_vec(600, 5, v).unwrap();
    let m = GradientBoostingRegressor::new(30)
        .categorical(&[Category::one_hot(0, 4)])
        .fit(&x, &y, &mut rng)
        .unwrap();
    regressor(&m, &x, "one-hot");
}

#[test]
fn networks() {
    let x = rows(600, 10, false);
    let mut rng = Rng::seed_from_u64(11);
    let y = values(&x);
    let m = MlpRegressor::new().fit(&x, &y, &mut rng).unwrap();
    regressor(&m, &x, "network");
    let m = MlpClassifier::new().fit(&x, &classes(&x, 3), &mut rng);
    classifier(&m.unwrap(), &x, "network of classes");
}

#[test]
fn a_file_of_another_kind_is_told_apart() {
    let x = rows(300, 12, false);
    let line = LinearRegression::new().fit(&x, &values(&x)).unwrap();
    let mut rng = Rng::seed_from_u64(13);
    let trees = GradientBoostingRegressor::new(5);
    let trees = trees.fit(&x, &values(&x), &mut rng).unwrap();
    let (line, trees) = (model(&line), model(&trees));
    assert!(FittedLinearRegression::restore(&trees).is_err());
    assert!(FittedLogisticRegression::restore(&line).is_err());
    assert!(FittedMlpRegressor::restore(&line).is_err());
    assert!(FittedGradientBoostingRegressor::restore(&line).is_err());
    assert!(FittedGradientBoostingClassifier::restore(&trees).is_err());
    assert!(FittedRandomForestRegressor::restore(&trees).is_err());
}

#[test]
fn files_on_disk() {
    let x = rows(300, 14, false);
    let m = LinearRegression::new().fit(&x, &values(&x)).unwrap();
    let path = std::env::temp_dir().join(format!("ferrostat-saved-{}.mim", std::process::id()));
    m.save_mim(&path).unwrap();
    let again = FittedLinearRegression::open_mim(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    near(
        &again.predict(&x).unwrap(),
        &m.predict(&x).unwrap(),
        1e-6,
        "disk",
    );
    assert!(m.save_mim("/no/such/folder/m.mim").is_err());
    assert!(FittedLinearRegression::open_mim(&path).is_err());
}

#[test]
fn damaged_tables_are_errors_or_other_models() {
    let x = rows(400, 15, true);
    let mut rng = Rng::seed_from_u64(16);
    let m = GradientBoostingClassifier::new(4).categorical(&[Category::codes(4)]);
    let m = m.fit(&x, &classes(&x, 3), &mut rng).unwrap();
    let bytes = m.to_mim().unwrap();
    let (mut read, mut refused) = (0, 0);
    for _ in 0..3000 {
        let mut b = bytes.clone();
        for _ in 0..1 + (rng.next_f64() * 3.0) as usize {
            let at = (rng.next_f64() * b.len() as f64) as usize;
            b[at] = (rng.next_f64() * 256.0) as u8;
        }
        // Whatever is read answers without a panic.
        let Ok(file) = Map::from_bytes(&b).and_then(Model::from_map) else {
            continue;
        };
        if let Ok(m) = FittedGradientBoostingClassifier::restore(&file) {
            let _ = m.predict_proba(&x);
            read += 1;
        } else {
            refused += 1;
        }
    }
    assert!(
        read > 100 && refused > 100,
        "{read} read, {refused} refused"
    );
}

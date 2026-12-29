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
    regressor_within(m, x, 2e-5, what);
}

/// The table model of the file says what its graph does, within `by`.
fn table(file: &Model, x: &Matrix, by: f64, what: &str) -> TableModel {
    let m = TableModel::from_model(file).unwrap().expect(what);
    assert_eq!(m.features(), x.cols(), "{what}");
    let got = answers(&m, x);
    let k = m.answers().width();
    let graph = |name| run(file, x, name);
    let softmax = |mut v: Vec<f64>| {
        for r in v.chunks_exact_mut(k) {
            let most = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            r.iter_mut().for_each(|v| *v = (*v - most).exp());
            let sum: f64 = r.iter().sum();
            r.iter_mut().for_each(|v| *v /= sum);
        }
        v
    };
    match m.answers() {
        Answers::Label(_) => {
            assert_eq!(largest(&got, k), largest(&graph("output"), k), "{what}");
            assert_eq!(got.iter().sum::<f64>(), x.rows() as f64, "{what}");
            assert!(got.iter().all(|v| *v == 0.0 || *v == 1.0), "{what}");
        }
        Answers::Probabilities(_) if file.outputs().len() == 1 => {
            // A machine whose graph has no probabilities, but which has them.
            assert!(got
                .chunks_exact(k)
                .all(|r| (r.iter().sum::<f64>() - 1.0).abs() < 1e-5));
        }
        Answers::Probabilities(_) | Answers::Groups(_) => {
            near(&got, &softmax(graph("output")), by, what);
        }
        _ => near(&got, &graph("output"), by, what),
    }
    m
}

fn answers(m: &TableModel, x: &Matrix) -> Vec<f64> {
    let rows: Vec<f32> = x.as_slice().iter().map(|&v| v as f32).collect();
    let mut out = vec![0.0; x.rows() * m.answers().width()];
    m.answer_into(&rows, &mut out).unwrap();
    out.into_iter().map(f64::from).collect()
}

/// Answers from the file's graph are within `by`.
fn regressor_within<M: Export + Restore + Predict<Output = f64>>(
    m: &M,
    x: &Matrix,
    by: f64,
    what: &str,
) {
    let file = model(m);
    let want = m.predict(x).unwrap();
    near(&run(&file, x, "output"), &want, by, what);
    // One row, too.
    let one = Matrix::from_vec(1, x.cols(), x.row(3).to_vec()).unwrap();
    near(&run(&file, &one, "output"), &want[3..4], by, what);
    // An amount near 0 may be what is left of far larger ones, and the file
    // holds those in 32 bits.
    let again = M::restore(&file).unwrap();
    near(&again.predict(x).unwrap(), &want, 1e-5, what);
    assert_eq!(table(&file, x, by, what).answers(), Answers::Value);
}

fn classifier<M: Export + Restore + PredictProba>(m: &M, x: &Matrix, what: &str) {
    classifier_within(m, x, 1e-5, what);
}

/// Answers from the file's graph are within `by`.
fn classifier_within<M: Export + Restore + PredictProba>(m: &M, x: &Matrix, by: f64, what: &str) {
    let file = model(m);
    let want = m.predict_proba(x).unwrap();
    near(&run(&file, x, "probabilities"), want.as_slice(), by, what);
    // The softmax of the first output says the same.
    let mut p = run(&file, x, "output");
    for p in p.chunks_exact_mut(want.cols()) {
        let most = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        p.iter_mut().for_each(|v| *v = (*v - most).exp());
        let sum: f64 = p.iter().sum();
        p.iter_mut().for_each(|v| *v /= sum);
    }
    near(&p, want.as_slice(), by, what);
    let again = M::restore(&file).unwrap();
    assert_eq!(again.n_classes(), m.n_classes());
    let p = again.predict_proba(x).unwrap();
    near(p.as_slice(), want.as_slice(), 2e-6, what);
    table(&file, x, by, what);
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
        let m = GradientBoostingRegressor::new(40)
            .symmetric(true)
            .categorical(&[Category::codes(4)]);
        let m = m.fit(&x, &y, &mut Rng::seed_from_u64(9)).unwrap();
        regressor(&m, &more, "symmetric trees");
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
fn categories_of_two_columns_with_the_same_codes_stay_apart() {
    // Of both runs the first column goes to the left, the only difference
    // being how many columns there are; so do codes 0 of a third.
    let mut v = Vec::new();
    let mut y = Vec::new();
    for i in 0..600 {
        let (a, b, c) = (i % 4, i / 4 % 3, i / 12 % 5);
        let mut row = [0.0; 8];
        row[a] = 1.0;
        row[4 + b] = 1.0;
        row[7] = c as f64;
        let first = |i: usize| f64::from(u8::from(i == 0));
        y.push(4.0 * first(a) + 2.0 * first(b) + first(c));
        v.extend(row);
    }
    let x = Matrix::from_vec(600, 8, v).unwrap();
    let cats = [
        Category::one_hot(0, 4),
        Category::one_hot(4, 3),
        Category::codes(7),
    ];
    let model = GradientBoostingRegressor::new(60).learning_rate(0.3);
    for even in [false, true] {
        let m = model.clone().categorical(&cats).symmetric(even);
        let m = m.fit(&x, &y, &mut Rng::seed_from_u64(1)).unwrap();
        near(&m.predict(&x).unwrap(), &y, 0.01, "what it learned");
        regressor(&m, &x, "two one-hot runs");
    }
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

/// Files of networks from before their columns had knots, and what they said.
#[test]
fn networks_without_knots_are_read_too() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mim");
    let x = [
        0.5, 101.25, 2.0, -1.5, 93.0, 0.0, 0.0, 100.0, 3.0, 2.0, 112.5, 1.0,
    ];
    let x = Matrix::from_vec(4, 3, x.to_vec()).unwrap();
    let file = Model::open(dir.join("mlp-amounts.mim")).unwrap();
    let m = FittedMlpRegressor::restore(&file).unwrap();
    let want = [6.585099, 9.932069, 10.247953, 22.530586];
    near(&m.predict(&x).unwrap(), &want, 1e-6, "amounts");
    regressor(&m, &x, "amounts without knots");
    let file = Model::open(dir.join("mlp-classes.mim")).unwrap();
    let m = FittedMlpClassifier::restore(&file).unwrap();
    let want = [
        [0.001838, 0.522766, 0.475396],
        [0.008092, 0.330927, 0.660981],
        [0.000129, 0.310854, 0.689016],
        [0.000004, 0.035323, 0.964673],
    ];
    let p = m.predict_proba(&x).unwrap();
    near(p.as_slice(), want.as_flattened(), 1e-6, "classes");
    classifier(&m, &x, "classes without knots");
}

/// Noisy pictures of 9 × 11 pixels in two colours, some brighter at the left.
fn pictures(n: usize, seed: u64) -> (Vec<u8>, Vec<usize>) {
    let mut rng = Rng::seed_from_u64(seed);
    let y: Vec<usize> = (0..n).map(|i| i % 2).collect();
    let light = |i: usize| {
        let left = i % (11 * 2) < 8 && y[i / (9 * 11 * 2)] == 1;
        (rng.next_f64() * 200.0) as u8 + if left { 50 } else { 0 }
    };
    let x = (0..n * 9 * 11 * 2).map(light).collect();
    (x, y)
}

#[test]
fn networks_for_pictures() {
    let ((x, y), size) = (pictures(150, 21), [9, 11, 2]);
    let floats: Vec<f32> = x.iter().map(|v| f32::from(*v)).collect();
    let x = Pictures::new(&x, size).unwrap();
    for (flips, shifts) in [(false, 2), (true, 0), (true, 1)] {
        let m = ConvClassifier::new().widths(&[6, 9]).epochs(3.0);
        let m = m.flips(flips).shifts(shifts);
        let m = m.fit(&x, &y, &mut Rng::seed_from_u64(22)).unwrap();
        let mut want = vec![0.0; 2 * x.len()];
        m.predict_proba_into(&x, &mut want).unwrap();
        let file = Model::from_map(Map::from_bytes(&m.to_mim().unwrap()).unwrap()).unwrap();
        // The graph takes the pictures as they are.
        let mut run = file.session().unwrap();
        run.run(&[("input", Feed::Floats(&floats, &[x.len(), 9, 11, 2]))])
            .unwrap();
        for (a, b) in run.floats("probabilities").unwrap().iter().zip(&want) {
            assert!((a - b).abs() < 1e-4, "{a} for {b}");
        }
        assert_eq!(FittedConvClassifier::restore(&file).unwrap(), m);
        assert!(FittedMlpClassifier::restore(&file).is_err());
        assert!(TableModel::from_model(&file).unwrap().is_none());
    }
}

/// The first of the largest of each `k`.
fn largest(v: &[f64], k: usize) -> Vec<usize> {
    let best = |r: &[f64]| (0..k).fold(0, |b, i| if r[i] > r[b] { i } else { b });
    v.chunks_exact(k).map(best).collect()
}

/// For classifiers whose file only tells the class.
fn labels<M: Export + Restore + Predict<Output = usize>>(m: &M, x: &Matrix, k: usize, what: &str) {
    let file = model(m);
    let want = m.predict(x).unwrap();
    assert_eq!(largest(&run(&file, x, "output"), k), want, "{what}");
    assert!(file.outputs().iter().all(|o| o.name == "output"), "{what}");
    let again = M::restore(&file).unwrap();
    assert_eq!(again.predict(x).unwrap(), want, "{what} again");
    table(&file, x, 0.0, what);
}

#[test]
fn naive_bayes() {
    let (x, more) = (rows(500, 20, false), rows(300, 21, false));
    let y = classes(&x, 3);
    let m = GaussianNb::new().fit(&x, &y).unwrap();
    classifier(&m, &more, "gaussian");
    let again = FittedGaussianNb::restore(&model(&m)).unwrap();
    assert_eq!(again.class_counts, m.class_counts);
    let m = BernoulliNb::new().binarize(Some(0.1)).fit(&x, &y).unwrap();
    classifier(&m, &more, "bernoulli");
    let positive = |x: &Matrix| {
        let v = x.as_slice().iter().map(|v| v.abs()).collect();
        Matrix::from_vec(x.rows(), x.cols(), v).unwrap()
    };
    let m = MultinomialNb::new().fit(&positive(&x), &y).unwrap();
    classifier(&m, &positive(&more), "multinomial");
    let bits = |x: &Matrix| {
        let v = x.as_slice().iter().map(|v| f64::from(u8::from(*v > 0.5)));
        Matrix::from_vec(x.rows(), x.cols(), v.collect()).unwrap()
    };
    let m = BernoulliNb::new()
        .binarize(None)
        .fit(&bits(&x), &y)
        .unwrap();
    classifier(&m, &bits(&more), "bits");
}

/// Columns far from 0, a column that is one number in each class, and a class
/// without rows.
#[test]
fn naive_bayes_at_its_edges() {
    let mut rng = Rng::seed_from_u64(22);
    let (mut v, mut y) = (Vec::new(), Vec::new());
    for i in 0..300 {
        let c = [0, 1, 3][i % 3];
        let near = 5000.0 + c as f64 + rng.standard_normal();
        v.extend([f64::from(near as f32), f64::from(0.1f32 * c as f32)]);
        y.push(c);
    }
    let x = Matrix::from_vec(300, 2, v).unwrap();
    let m = GaussianNb::new().fit(&x, &y).unwrap();
    let file = model(&m);
    let want = m.predict_proba(&x).unwrap();
    near(
        &run(&file, &x, "probabilities"),
        want.as_slice(),
        1e-3,
        "far",
    );
    let again = FittedGaussianNb::restore(&file).unwrap();
    let p = again.predict_proba(&x).unwrap();
    near(p.as_slice(), want.as_slice(), 1e-3, "far again");
    // A feature that is always or never 1 in a class.
    let x = Matrix::from_rows(&[
        vec![1.0, 0.0],
        vec![1.0, 1.0],
        vec![0.0, 1.0],
        vec![0.0, 0.0],
    ])
    .unwrap();
    let m = BernoulliNb::new()
        .alpha(0.0)
        .fit(&x, &[0, 0, 1, 1])
        .unwrap();
    assert_eq!(m.predict(&x).unwrap(), [0, 0, 1, 1]);
    classifier(&m, &x, "certain");
}

#[test]
fn nearest_neighbours() {
    for (n, seed) in [(6, 30), (100, 31), (900, 32)] {
        let (x, more) = (rows(n, seed, false), rows(200, 33, false));
        let (y, c) = (values(&x), classes(&x, 3));
        for distance in [
            Distance::Euclidean,
            Distance::Manhattan,
            Distance::Chebyshev,
            Distance::Minkowski(3.0),
        ] {
            for weights in [Weights::Uniform, Weights::Distance] {
                let what = format!("{n} {distance:?} {weights:?}");
                let m = KnnRegressor::new().k(4).distance(distance).weights(weights);
                let m = m.fit(&x, &y).unwrap();
                regressor(&m, &more, &what);
                // Rows at no distance.
                regressor(&m, &x, &what);
                let m = KnnClassifier::new()
                    .k(5)
                    .distance(distance)
                    .weights(weights);
                classifier(&m.fit(&x, &c).unwrap(), &more, &what);
            }
        }
    }
}

/// Whole numbers, with rows as near as others, far from 0.
#[test]
fn nearest_neighbours_that_tie() {
    let mut rng = Rng::seed_from_u64(34);
    let mut draw = |n: usize| {
        let v = (0..n * 4).map(|_| 10_000.0 + (rng.next_f64() * 6.0).floor());
        Matrix::from_vec(n, 4, v.collect()).unwrap()
    };
    let (x, more) = (draw(400), draw(200));
    let y: Vec<f64> = (0..400).map(f64::from).collect();
    for k in [1, 3, 20] {
        let m = KnnRegressor::new().k(k).fit(&x, &y).unwrap();
        regressor(&m, &more, "ties");
    }
}

#[test]
fn clusters() {
    let (x, more) = (rows(500, 40, false), rows(200, 41, false));
    for k in [1, 5, 8] {
        let m = KMeans::new(k).fit(&x, &mut Rng::seed_from_u64(42)).unwrap();
        let file = model(&m);
        let want = m.predict(&more).unwrap();
        assert_eq!(largest(&run(&file, &more, "output"), k), want);
        let far = m.transform(&more).unwrap();
        let half: Vec<f64> = far.as_slice().iter().map(|v| -0.5 * v * v).collect();
        near(&run(&file, &more, "output"), &half, 1e-5, "distances");
        let any = table(&file, &more, 1e-5, "clusters");
        assert_eq!(any.answers(), Answers::Groups(k));
        let again = FittedKMeans::restore(&file).unwrap();
        assert_eq!(again.predict(&more).unwrap(), want);
        assert_eq!(again.iterations, m.iterations);
        near(&[again.inertia], &[m.inertia], 1e-9, "inertia");
    }
}

#[test]
fn mixtures() {
    let (x, more) = (rows(600, 45, false), rows(200, 46, false));
    for cov in [
        CovarianceType::Full,
        CovarianceType::Tied,
        CovarianceType::Diag,
        CovarianceType::Spherical,
    ] {
        for k in [1, 4] {
            let m = GaussianMixture::new(k).covariance_type(cov);
            let m = m.fit(&x, &mut Rng::seed_from_u64(47)).unwrap();
            let what = format!("{cov:?} {k}");
            classifier(&m, &more, &what);
            let any = table(&model(&m), &more, 1e-5, &what);
            assert_eq!(any.answers(), Answers::Groups(k));
            let again = FittedGaussianMixture::restore(&model(&m)).unwrap();
            let scores = [again.score(&more), m.score(&more)].map(Result::unwrap);
            near(&scores[..1], &scores[1..], 1e-5, &what);
            near(again.weights(), m.weights(), 1e-6, &what);
            assert_eq!(again.n_iter(), m.n_iter());
            assert!(FittedKMeans::restore(&model(&m)).is_err());
        }
    }
    let groups = KMeans::new(3).fit(&x, &mut Rng::seed_from_u64(48)).unwrap();
    assert!(FittedGaussianMixture::restore(&model(&groups)).is_err());
}

#[test]
fn isolation_forests() {
    let (x, more) = (rows(600, 80, false), rows(200, 81, false));
    for (n, share) in [(600, None), (600, Some(0.1)), (1, None)] {
        let some = Matrix::from_vec(n, COLUMNS, x.as_slice()[..n * COLUMNS].to_vec()).unwrap();
        let mut m = IsolationForest::new(50);
        if let Some(c) = share {
            m = m.contamination(c);
        }
        let m = m.fit(&some, &mut Rng::seed_from_u64(82)).unwrap();
        let score = |m: &FittedIsolationForest| {
            let mut s = vec![0.0; more.rows()];
            m.score_samples_into(&more, &mut s).unwrap();
            s
        };
        let file = model(&m);
        let turned: Vec<f64> = run(&file, &more, "output").iter().map(|v| -v).collect();
        near(&turned, &score(&m), 2e-6, "isolation");
        let any = table(&file, &more, 2e-6, "isolation");
        assert_eq!(any.answers(), Answers::Unusual);
        assert_eq!(any.unusual_above(), Some(-m.offset()));
        let again = FittedIsolationForest::restore(&file).unwrap();
        near(&score(&again), &score(&m), 1e-6, "isolation again");
        near(&[again.offset()], &[m.offset()], 0.0, "offset");
        assert!(FittedRandomForestRegressor::restore(&file).is_err());
        assert!(FittedGradientBoostingRegressor::restore(&file).is_err());
    }
}

#[test]
fn support_vector_machines() {
    let (x, more) = (rows(300, 50, false), rows(200, 51, false));
    let y = values(&x);
    let gamma = Gamma::Scale;
    for kernel in [
        Kernel::Linear,
        Kernel::Rbf(gamma),
        Kernel::Poly {
            degree: 3,
            gamma,
            coef0: 1.0,
        },
        Kernel::Sigmoid { gamma, coef0: 0.1 },
    ] {
        let what = format!("{kernel:?}");
        let m = Svr::new().kernel(kernel).fit(&x, &y).unwrap();
        // Powers of up to thousands add up to answers about 1.
        let by = match kernel {
            Kernel::Poly { .. } => 2e-4,
            _ => 2e-5,
        };
        regressor_within(&m, &more, by, &what);
        for k in [2, 4] {
            let c = classes(&x, k);
            let m = Svc::new().kernel(kernel);
            labels(&m.fit(&x, &c).unwrap(), &more, k, &what);
            let m = Svc::new().kernel(kernel).probability(true);
            let m = m.fit(&x, &c).unwrap();
            if k == 2 {
                classifier_within(&m, &more, 1e-4, &what);
            } else {
                labels(&m, &more, k, &what);
            }
            let again = FittedSvc::restore(&model(&m)).unwrap();
            let p = again.predict_proba(&more).unwrap();
            let want = m.predict_proba(&more).unwrap();
            // Of more classes, a loop that stops this near finds them.
            let by = if k == 2 { 1e-5 } else { 5e-3 };
            near(p.as_slice(), want.as_slice(), by, &what);
            assert_eq!(again.support(), m.support());
            assert_eq!(again.iterations(), m.iterations());
        }
    }
    for k in [2, 4] {
        let m = LinearSvc::new()
            .fit(&x, &classes(&x, k), &mut Rng::seed_from_u64(52))
            .unwrap();
        labels(&m, &more, k, "linear machine");
        assert!(FittedLogisticRegression::restore(&model(&m)).is_err());
    }
    // None of the rows is off by more than this.
    let m = Svr::new().epsilon(100.0).fit(&x, &y).unwrap();
    assert_eq!(m.support().len(), 0);
    regressor(&m, &more, "no support vectors");
}

#[test]
fn principal_components() {
    let (x, more) = (rows(400, 60, false), rows(200, 61, false));
    for whiten in [false, true] {
        let m = Pca::new(3).whiten(whiten).fit(&x).unwrap();
        let want = m.transform(&more).unwrap();
        let file = model(&m);
        near(&run(&file, &more, "output"), want.as_slice(), 1e-5, "pca");
        let any = table(&file, &more, 1e-5, "pca");
        assert_eq!(any.answers(), Answers::Components(3));
        let again = FittedPca::restore(&file).unwrap();
        let z = again.transform(&more).unwrap();
        near(z.as_slice(), want.as_slice(), 1e-6, "pca again");
        let (a, b) = (again.inverse_transform(&z), m.inverse_transform(&want));
        near(a.unwrap().as_slice(), b.unwrap().as_slice(), 1e-5, "back");
        near(
            &[again.noise_variance()],
            &[m.noise_variance()],
            1e-9,
            "noise",
        );
    }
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
    let c = classes(&x, 2);
    let near = model(&KnnClassifier::new().fit(&x, &c).unwrap());
    let machine = model(&Svc::new().fit(&x, &c).unwrap());
    let bayes = model(&GaussianNb::new().fit(&x, &c).unwrap());
    let axes = model(&Pca::new(3).fit(&x).unwrap());
    for file in [&line, &trees, &near, &machine, &bayes, &axes] {
        let others = [
            FittedKnnClassifier::restore(file).is_ok(),
            FittedSvc::restore(file).is_ok(),
            FittedGaussianNb::restore(file).is_ok(),
            FittedPca::restore(file).is_ok(),
        ];
        assert!(others.iter().filter(|v| **v).count() <= 1);
        assert!(FittedKnnRegressor::restore(file).is_err());
        assert!(FittedSvr::restore(file).is_err());
        assert!(FittedMultinomialNb::restore(file).is_err());
        assert!(FittedBernoulliNb::restore(file).is_err());
        assert!(FittedKMeans::restore(file).is_err());
        assert!(FittedLinearSvc::restore(file).is_err());
    }
}

#[test]
fn rows_with_gaps_are_answered_apart() {
    let (x, more) = (rows(300, 90, false), rows(50, 91, false));
    let (y, c) = (values(&x), classes(&x, 3));
    let mut holes = more.clone();
    let d = holes.cols();
    holes.as_mut_slice()[7 * d + 1] = f64::NAN;
    holes.as_mut_slice()[9 * d + 2] = f64::INFINITY;
    let check = |file: &Model, fills: bool, what: &str| {
        let m = TableModel::from_model(file).unwrap().expect(what);
        let k = m.answers().width();
        let (want, got) = (answers(&m, &more), answers(&m, &holes));
        for (i, (g, w)) in got.chunks_exact(k).zip(want.chunks_exact(k)).enumerate() {
            match i {
                7 if fills => assert!(g.iter().all(|v| v.is_finite()), "{what}"),
                7 | 9 => assert!(g.iter().all(|v| v.is_nan()), "{what} {i}"),
                _ => assert_eq!(g, w, "{what} {i}"),
            }
        }
    };
    let line = LinearRegression::new().fit(&x, &y).unwrap();
    check(&model(&line), true, "line");
    let m = KnnRegressor::new().fit(&x, &y).unwrap();
    check(&model(&m), false, "neighbours");
    let m = GaussianNb::new().fit(&x, &c).unwrap();
    check(&model(&m), false, "bayes");
    let m = Svc::new().fit(&x, &c).unwrap();
    check(&model(&m), false, "machine");
    let m = KMeans::new(4).fit(&x, &mut Rng::seed_from_u64(92)).unwrap();
    check(&model(&m), false, "clusters");
    let m = Pca::new(2).fit(&x).unwrap();
    check(&model(&m), false, "components");
    // Trees know both.
    let m = GradientBoostingRegressor::new(5);
    let m = m.fit(&x, &y, &mut Rng::seed_from_u64(93)).unwrap();
    let any = TableModel::from_model(&model(&m)).unwrap().unwrap();
    assert!(answers(&any, &holes).iter().all(|v| v.is_finite()));
}

/// Models that mimir trained, on rows of which most miss a value: the answers
/// are mimir's.
#[test]
fn models_of_mimir_with_gaps() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/table");
    let floats = |name: String| -> Vec<f32> {
        let b = std::fs::read(dir.join(name)).unwrap();
        let whole = b.as_chunks::<4>().0.iter();
        whole.map(|b| f32::from_le_bytes(*b)).collect()
    };
    let rows = floats("rows.f32".into());
    assert!(rows.iter().any(|v| v.is_nan()));
    for (name, says) in [
        ("gaussian", Answers::Probabilities(3)),
        ("bernoulli", Answers::Probabilities(3)),
        ("means", Answers::Groups(5)),
        ("mixture", Answers::Groups(4)),
        ("neighbours", Answers::Value),
        ("line", Answers::Value),
        ("machine", Answers::Probabilities(2)),
        ("values", Answers::Value),
    ] {
        let m = TableModel::open(dir.join(format!("{name}.mim")))
            .unwrap()
            .unwrap();
        assert_eq!((m.answers(), m.features()), (says, 6), "{name}");
        let mut out = vec![0.0; rows.len() / 6 * says.width()];
        m.answer_into(&rows, &mut out).unwrap();
        let mut got: Vec<f64> = out.into_iter().map(f64::from).collect();
        if name == "means" {
            // mimir's k-means tells the group.
            got = largest(&got, 5).into_iter().map(|c| c as f64).collect();
        }
        let want: Vec<f64> = floats(format!("{name}.f32"))
            .into_iter()
            .map(f64::from)
            .collect();
        near(&got, &want, 1e-5, name);
    }
}

#[test]
fn one_table_model_on_many_threads() {
    let x = rows(5000, 94, false);
    let m = KnnClassifier::new().fit(&x, &classes(&x, 3)).unwrap();
    let m = TableModel::from_bytes(&m.to_mim().unwrap())
        .unwrap()
        .unwrap();
    let want = answers(&m, &x);
    std::thread::scope(|s| {
        for _ in 0..4 {
            let m = m.clone();
            let (x, want) = (&x, &want);
            s.spawn(move || assert_eq!(&answers(&m, x), want));
        }
    });
    // Rows and answers that aren't whole.
    let mut out = [0.0; 3];
    assert!(m.answer_into(&[0.0; 5], &mut out).is_err());
    assert!(m.answer_into(&[0.0; 12], &mut out).is_err());
    assert!(m.answer_into(&[], &mut []).is_ok());
    // More rows than go through at once.
    let many: Vec<f64> = x
        .as_slice()
        .iter()
        .copied()
        .cycle()
        .take(6 * 60_000)
        .collect();
    let many = Matrix::from_vec(60_000, 6, many).unwrap();
    let line = LinearRegression::new().fit(&x, &values(&x)).unwrap();
    let any = TableModel::from_model(&model(&line)).unwrap().unwrap();
    near(
        &answers(&any, &many),
        &line.predict(&many).unwrap(),
        1e-6,
        "many",
    );
}

#[test]
fn other_files_are_no_table_models() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mim");
    for name in ["torch-tiny-cnn", "onnx-tiny-cnn", "compat-graph"] {
        let m = TableModel::open(dir.join(format!("{name}.mim"))).unwrap();
        assert!(m.is_none(), "{name}");
    }
    assert!(TableModel::from_bytes(b"not a model").is_err());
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

/// Reads damaged files of `m`, and lets those that are read answer.
fn damage<M: Export + Restore>(m: &M, seed: u64, answer: impl Fn(&M)) -> (usize, usize) {
    let mut rng = Rng::seed_from_u64(seed);
    let bytes = m.to_mim().unwrap();
    let (mut read, mut refused) = (0, 0);
    for _ in 0..1000 {
        let mut b = bytes.clone();
        for _ in 0..1 + (rng.next_f64() * 3.0) as usize {
            let at = (rng.next_f64() * b.len() as f64) as usize;
            b[at] = (rng.next_f64() * 256.0) as u8;
        }
        let Ok(file) = Map::from_bytes(&b).and_then(Model::from_map) else {
            continue;
        };
        if let Ok(m) = M::restore(&file) {
            answer(&m);
            if let Ok(Some(any)) = TableModel::from_model(&file) {
                let mut out = vec![0.0; 3 * any.answers().width()];
                let rows = vec![0.5; 3 * any.features()];
                let _ = any.answer_into(&rows, &mut out);
            }
            read += 1;
        } else {
            refused += 1;
        }
    }
    (read, refused)
}

#[test]
fn damaged_files_of_the_others() {
    let x = rows(60, 70, false);
    let (y, c) = (values(&x), classes(&x, 3));
    let m = KnnClassifier::new().fit(&x, &c).unwrap();
    let mut all = vec![damage(&m, 71, |m| drop(m.predict(&x)))];
    let m = KnnRegressor::new().fit(&x, &y).unwrap();
    all.push(damage(&m, 72, |m| drop(m.predict(&x))));
    let m = Svc::new().probability(true).fit(&x, &c).unwrap();
    all.push(damage(&m, 73, |m| {
        drop((m.predict(&x), m.predict_proba(&x)));
    }));
    let m = Svr::new().fit(&x, &y).unwrap();
    all.push(damage(&m, 74, |m| drop(m.predict(&x))));
    let m = GaussianNb::new().fit(&x, &c).unwrap();
    all.push(damage(&m, 75, |m| drop(m.predict_proba(&x))));
    let m = BernoulliNb::new().fit(&x, &c).unwrap();
    all.push(damage(&m, 76, |m| drop(m.predict_proba(&x))));
    let m = KMeans::new(4).fit(&x, &mut Rng::seed_from_u64(77)).unwrap();
    all.push(damage(&m, 78, |m| drop((m.predict(&x), m.transform(&x)))));
    let m = Pca::new(3).whiten(true).fit(&x).unwrap();
    all.push(damage(&m, 79, |m| drop(m.transform(&x))));
    for cov in [CovarianceType::Full, CovarianceType::Diag] {
        let m = GaussianMixture::new(2).covariance_type(cov);
        let m = m.fit(&x, &mut Rng::seed_from_u64(80)).unwrap();
        all.push(damage(&m, 81, |m| drop(m.predict_proba(&x))));
    }
    let m = IsolationForest::new(5).fit(&x, &mut Rng::seed_from_u64(82));
    all.push(damage(&m.unwrap(), 83, |m| drop(m.predict(&x))));
    let (p, y) = pictures(30, 84);
    let p = Pictures::new(&p, [9, 11, 2]).unwrap();
    let m = ConvClassifier::new().widths(&[3, 4]).epochs(1.0);
    let m = m.fit(&p, &y, &mut Rng::seed_from_u64(85)).unwrap();
    all.push(damage(&m, 86, |m| drop(m.predict(&p))));
    assert!(all.iter().all(|(read, _)| *read > 0), "{all:?}");
    assert!(all.iter().any(|(_, refused)| *refused > 0), "{all:?}");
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

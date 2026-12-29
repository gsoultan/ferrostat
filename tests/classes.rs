//! Classifiers told how many classes there are, for rows that lack some.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::automl::{AutoMl, Family};
use ferrostat::linalg::Matrix;
use ferrostat::ml::{
    BernoulliNb, ConvClassifier, DecisionTreeClassifier, GaussianNb, GradientBoostingClassifier,
    KnnClassifier, LinearSvc, LogisticRegression, MlpClassifier, MultinomialNb, Pictures, Predict,
    PredictProba, RandomForestClassifier, Svc,
};
use ferrostat::random::Rng;
use ferrostat::Result;

fn rng() -> Rng {
    Rng::seed_from_u64(1)
}

/// Rows with counts in four columns, each class with more in one of its own,
/// but not so many that none are mistaken.
fn table(labels: &[usize]) -> (Matrix, Vec<usize>) {
    let mut r = Rng::seed_from_u64(5);
    let mut rows = Vec::new();
    let mut y = Vec::new();
    for i in 0..240 {
        let c = labels[i % labels.len()];
        rows.push(
            (0..4)
                .map(|j| (r.next_f64() * 3.0).floor() + if j == c { 2.0 } else { 0.0 })
                .collect(),
        );
        y.push(c);
    }
    (Matrix::from_rows(&rows).unwrap(), y)
}

type Fit = fn(Option<usize>, &Matrix, &[usize]) -> Result<Box<dyn PredictProba>>;

/// Every classifier that says how likely each class is.
const LIKELY: [(&str, Fit); 10] = {
    macro_rules! told {
        ($new:expr, |$m:ident, $x:ident, $y:ident| $fit:expr) => {
            |k, $x, $y| {
                let mut $m = $new;
                if let Some(k) = k {
                    $m = $m.n_classes(k);
                }
                Ok(Box::new($fit?))
            }
        };
    }
    [
        (
            "logistic",
            told!(LogisticRegression::new(), |m, x, y| m.fit(x, y)),
        ),
        (
            "machine",
            told!(Svc::new().probability(true), |m, x, y| m.fit(x, y)),
        ),
        (
            "neighbours",
            told!(KnnClassifier::new(), |m, x, y| m.fit(x, y)),
        ),
        ("gaussian", told!(GaussianNb::new(), |m, x, y| m.fit(x, y))),
        (
            "multinomial",
            told!(MultinomialNb::new(), |m, x, y| m.fit(x, y)),
        ),
        (
            "bernoulli",
            told!(BernoulliNb::new(), |m, x, y| m.fit(x, y)),
        ),
        (
            "tree",
            told!(DecisionTreeClassifier::new(), |m, x, y| m.fit(x, y)),
        ),
        (
            "forest",
            told!(RandomForestClassifier::new(40), |m, x, y| m.fit(
                x,
                y,
                &mut rng()
            )),
        ),
        (
            "boosting",
            told!(GradientBoostingClassifier::new(40), |m, x, y| m.fit(
                x,
                y,
                &mut rng()
            )),
        ),
        (
            "network",
            told!(MlpClassifier::new(), |m, x, y| m.fit(x, y, &mut rng())),
        ),
    ]
};

fn best(p: &[f64]) -> usize {
    (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap()
}

/// The share of rows whose most likely class is their own.
fn right(p: &Matrix, y: &[usize]) -> f64 {
    let hits = (y.iter().enumerate()).filter(|(i, &c)| best(p.row(*i)) == c);
    hits.count() as f64 / y.len() as f64
}

#[test]
fn classes_without_rows_are_unlikely() {
    for labels in [&[0, 1][..], &[0, 2], &[1, 2], &[0, 1, 3]] {
        let (x, y) = table(labels);
        for (name, fit) in LIKELY {
            for k in [labels[labels.len() - 1] + 1, 4, 6] {
                let m = fit(Some(k), &x, &y).unwrap_or_else(|e| panic!("{name}, {k}: {e}"));
                assert_eq!(m.n_classes(), k, "{name}");
                let p = m.predict_proba(&x).unwrap();
                for row in p.as_slice().chunks_exact(k) {
                    let sum: f64 = row.iter().sum();
                    assert!(
                        (sum - 1.0).abs() < 1e-6,
                        "{name}, {labels:?} of {k}: {row:?}"
                    );
                    assert!(
                        row.iter().all(|p| (0.0..=1.0).contains(p)),
                        "{name}: {row:?}"
                    );
                }
                // Signs, all that Bernoulli's sees, tell the least.
                let (hits, chance) = (right(&p, &y), 1.0 / labels.len() as f64);
                assert!(hits > 1.3 * chance, "{name}, {labels:?} of {k}: {hits}");
            }
        }
    }
}

#[test]
fn as_many_classes_as_labels_change_nothing() {
    let (x, y) = table(&[0, 1, 2]);
    for (name, fit) in LIKELY {
        let told = fit(Some(3), &x, &y).unwrap().predict_proba(&x).unwrap();
        let counted = fit(None, &x, &y).unwrap().predict_proba(&x).unwrap();
        assert_eq!(told, counted, "{name}");
    }
}

#[test]
fn wrong_numbers_of_classes_are_errors() {
    let (x, y) = table(&[0, 1, 2]);
    for (name, fit) in LIKELY {
        for k in [0, 1, 2] {
            assert!(fit(Some(k), &x, &y).is_err(), "{name}, {k}");
        }
    }
    assert!(LinearSvc::new()
        .n_classes(2)
        .fit(&x, &y, &mut rng())
        .is_err());
    // A machine needs two classes to part.
    assert!(Svc::new().n_classes(3).fit(&x, &vec![1; y.len()]).is_err());
}

#[test]
fn machines_never_answer_with_a_class_without_rows() {
    for labels in [&[0, 2][..], &[1, 3], &[1, 2, 4]] {
        let (x, y) = table(labels);
        let hits = |got: Vec<usize>| {
            assert!(got.iter().all(|c| labels.contains(c)));
            got.iter().zip(&y).filter(|(a, b)| a == b).count() as f64 / y.len() as f64
        };
        let one = Svc::new().n_classes(6).fit(&x, &y).unwrap();
        assert!(hits(one.predict(&x).unwrap()) > 0.75);
        let line = LinearSvc::new()
            .n_classes(6)
            .fit(&x, &y, &mut rng())
            .unwrap();
        assert!(hits(line.predict(&x).unwrap()) > 0.75);
    }
}

#[test]
fn pictures_and_searches_take_them_too() {
    let mut r = Rng::seed_from_u64(3);
    let mut pixels = Vec::new();
    let mut y = Vec::new();
    for i in 0..128 {
        let c = i % 2;
        pixels.extend((0..16 * 16).map(|at| {
            let lit = (at / 16 < 8) == (c == 0);
            (r.next_f64() * 100.0) as u8 + if lit { 120 } else { 0 }
        }));
        y.push(c);
    }
    let x = Pictures::new(&pixels, [16, 16, 1]).unwrap();
    let net = ConvClassifier::new().widths(&[8]).epochs(4.0);
    let m = net.clone().n_classes(5).fit(&x, &y, &mut rng()).unwrap();
    assert_eq!(m.n_classes(), 5);
    assert!(net.n_classes(1).fit(&x, &y, &mut rng()).is_err());

    let (x, y) = table(&[0, 2]);
    for f in [
        Family::Boost,
        Family::Forest,
        Family::Linear,
        Family::Svm,
        Family::Knn,
        Family::Bayes,
    ] {
        let found = AutoMl::new()
            .n_classes(4)
            .families(&[f])
            .trials(1)
            .search_classifier(&x, &y)
            .unwrap();
        let p = found.model.predict(&x).unwrap();
        assert_eq!(p.cols(), 4);
        assert!(right(&p, &y) > 0.75, "{f:?}");
    }
}

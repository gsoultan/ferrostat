//! Training gives back all the memory it takes, and what it asks for while
//! running doesn't grow with the rows.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: delegates every call to the system allocator unchanged; it only
// counts on the side.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size().cast_signed(), Relaxed);
        CALLS.fetch_add(1, Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size().cast_signed(), Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(
            new_size.cast_signed() - layout.size().cast_signed(),
            Relaxed,
        );
        CALLS.fetch_add(1, Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn table(n: usize) -> (Matrix, Vec<f64>, Vec<usize>) {
    let mut rng = Rng::seed_from_u64(5);
    let mut x = Matrix::zeros(n, 6);
    rng.fill_standard_normal(x.as_mut_slice());
    let y: Vec<f64> = (0..n)
        .map(|i| x[(i, 0)] + x[(i, 1)] * x[(i, 2)] + 0.5 * rng.standard_normal())
        .collect();
    let c = y
        .iter()
        .map(|&v| usize::from(v > -0.5) + usize::from(v > 0.5))
        .collect();
    (x, y, c)
}

/// The boosted fits whose memory is checked: the kind, the trees a round, and what
/// each tree keeps, for it is its own.
const KINDS: [(&str, usize, usize); 10] = [
    ("plain", 1, 4),
    ("lines", 1, 6),
    ("even", 1, 4),
    ("even, lines", 1, 6),
    ("counts", 1, 6),
    ("sampled", 1, 4),
    ("half the rows", 1, 4),
    ("classes", 3, 4),
    ("classes, lines", 3, 6),
    ("one tree for all classes", 1, 4),
];

/// Fits one of [`KINDS`] of `rounds` rounds.
fn boost(kind: usize, rounds: usize, (x, y, c): &(Matrix, Vec<f64>, Vec<usize>)) {
    let mut rng = Rng::seed_from_u64(6);
    let value = GradientBoostingRegressor::new(rounds)
        .max_depth(4)
        .linear_leaves(matches!(kind, 1 | 3 | 4))
        .symmetric(matches!(kind, 2 | 3));
    let class = GradientBoostingClassifier::new(rounds)
        .max_depth(4)
        .linear_leaves(kind == 8)
        .symmetric(false);
    match kind {
        0..=3 => drop(value.fit(x, y, &mut rng).unwrap()),
        4 => {
            let counts: Vec<f64> = y.iter().map(|v| v.abs().floor()).collect();
            let value = value.loss(Loss::Poisson).split_rows(1);
            drop(value.fit(x, &counts, &mut rng).unwrap());
        }
        5 => drop(value.split_rows(1).fit(x, y, &mut rng).unwrap()),
        6 => drop(value.subsample(0.5).fit(x, y, &mut rng).unwrap()),
        7 | 8 => drop(class.split_rows(1).fit(x, c, &mut rng).unwrap()),
        _ => drop(class.multi_output_tree(true).fit(x, c, &mut rng).unwrap()),
    }
}

/// A learner, two numbers of trees or iterations, what one more may ask for, and a
/// fit of so many.
type Learner<'a> = (&'a str, [usize; 2], usize, Box<dyn Fn(usize) + 'a>);

/// The learners that train in iterations, and forests, whose trees keep what tells
/// how good they are too. Forests are of many trees: how much room threads take to grow
/// them in depends on which threads are free.
fn learners((x, y, c): &(Matrix, Vec<f64>, Vec<usize>)) -> Vec<Learner<'_>> {
    let rng = || Rng::seed_from_u64(7);
    // So little that no fit ends before its last iteration.
    let least = 1e-300;
    let mixture = move |kind| {
        move |k| {
            let m = GaussianMixture::new(3).covariance_type(kind).max_iter(k);
            drop(m.tol(0.0).fit(x, &mut rng()).unwrap());
        }
    };
    vec![
        ("random forest", [20, 120], 8, {
            Box::new(move |k| {
                let m = RandomForestRegressor::new(k).max_features(MaxFeatures::All);
                drop(m.fit(x, y, &mut rng()).unwrap());
            })
        }),
        ("random forest, classes", [20, 120], 8, {
            Box::new(move |k| {
                let m = RandomForestClassifier::new(k).max_features(MaxFeatures::Sqrt);
                drop(m.fit(x, c, &mut rng()).unwrap());
            })
        }),
        ("random forest, few leaves", [20, 120], 8, {
            Box::new(move |k| {
                let m = RandomForestClassifier::new(k).max_features(MaxFeatures::Sqrt);
                drop(m.max_leaves(30).fit(x, c, &mut rng()).unwrap());
            })
        }),
        ("isolation forest", [20, 120], 5, {
            Box::new(move |k| drop(IsolationForest::new(k).fit(x, &mut rng()).unwrap()))
        }),
        ("networks", [5, 10], 0, {
            Box::new(move |k| {
                let m = MlpRegressor::new().networks(3).max_epochs(k);
                drop(m.fit(x, y, &mut rng()).unwrap());
            })
        }),
        ("networks, classes", [5, 10], 0, {
            Box::new(move |k| {
                let m = MlpClassifier::new().networks(3).max_epochs(k);
                drop(m.fit(x, c, &mut rng()).unwrap());
            })
        }),
        ("k-means", [5, 15], 0, {
            Box::new(move |k| {
                drop(
                    KMeans::new(5)
                        .max_iter(k)
                        .tol(0.0)
                        .fit(x, &mut rng())
                        .unwrap(),
                )
            })
        }),
        (
            "mixture",
            [5, 15],
            0,
            Box::new(mixture(CovarianceType::Full)),
        ),
        (
            "mixture, tied",
            [5, 15],
            0,
            Box::new(mixture(CovarianceType::Tied)),
        ),
        (
            "mixture, diagonal",
            [5, 15],
            0,
            Box::new(mixture(CovarianceType::Diag)),
        ),
        ("logistic regression", [2, 6], 0, {
            Box::new(move |k| drop(LogisticRegression::new().max_iter(k).tol(least).fit(x, c)))
        }),
        ("lasso", [5, 50], 0, {
            Box::new(move |k| {
                drop(
                    LinearRegression::new()
                        .l1(0.01)
                        .max_iter(k)
                        .tol(least)
                        .fit(x, y),
                )
            })
        }),
        ("linear SVM", [2, 6], 0, {
            Box::new(move |k| {
                let m = LinearSvc::new().max_iter(k).tol(least);
                drop(m.fit(x, c, &mut rng()));
            })
        }),
        ("kernel SVM", [100, 900], 0, {
            Box::new(move |k| drop(Svc::new().max_iter(k).tol(1e-12).fit(x, c)))
        }),
        ("kernel SVM, amounts", [100, 900], 0, {
            Box::new(move |k| drop(Svr::new().max_iter(k).tol(1e-12).fit(x, y)))
        }),
    ]
}

// One test, for the counts are of the whole process.
#[test]
fn training_returns_its_memory_and_asks_for_none_a_round() {
    let few = table(2_000);
    let small = table(40_000);
    let large = table(160_000);
    let forest = |t: &(Matrix, Vec<f64>, Vec<usize>)| {
        let mut rng = Rng::seed_from_u64(7);
        drop(
            RandomForestClassifier::new(6)
                .max_depth(8)
                .fit(&t.0, &t.2, &mut rng)
                .unwrap(),
        );
        drop(LogisticRegression::new().fit(&t.0, &t.2).unwrap());
    };
    let all = || {
        for kind in 0..KINDS.len() {
            boost(kind, 5, &few);
            boost(kind, 5, &small);
        }
        forest(&small);
    };
    // The thread pool and its queues stay.
    all();
    let before = LIVE.load(Relaxed);
    for _ in 0..4 {
        all();
    }
    let kept = LIVE.load(Relaxed) - before;
    assert!(kept.abs() < 4096, "{kept} bytes kept");

    // A round asks for the finished trees' memory and no more, however many
    // the rows: the lists of trees grow now and then.
    let mut over = Vec::new();
    for (kind, (name, trees, own)) in KINDS.into_iter().enumerate() {
        for t in [&few, &small, &large] {
            let calls = |rounds| {
                let before = CALLS.load(Relaxed);
                boost(kind, rounds, t);
                CALLS.load(Relaxed) - before
            };
            let (short, long) = (calls(20), calls(60));
            if long > short + 40 * trees * own + 12 {
                over.push(format!("{name}, {} rows: {short}, then {long}", t.0.rows()));
            }
        }
    }
    for (name, [a, b], each, fit) in learners(&few) {
        fit(a);
        let calls = |k| {
            let before = CALLS.load(Relaxed);
            fit(k);
            CALLS.load(Relaxed) - before
        };
        let (short, long) = (calls(a), calls(b));
        if long > short + (b - a) * each + 12 {
            over.push(format!("{name}: {short} for {a}, {long} for {b}"));
        }
    }
    assert!(over.is_empty(), "{over:#?}");
}

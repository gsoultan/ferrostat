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

/// The boosted fits whose memory is checked, `rounds` rounds each.
fn boost(kind: usize, rounds: usize, x: &Matrix, y: &[f64], c: &[usize]) {
    let mut rng = Rng::seed_from_u64(6);
    let value = GradientBoostingRegressor::new(rounds).max_depth(4);
    let class = GradientBoostingClassifier::new(rounds).max_depth(4);
    match kind {
        0 => drop(value.fit(x, y, &mut rng).unwrap()),
        1 => drop(value.split_rows(1).fit(x, y, &mut rng).unwrap()),
        2 => drop(value.subsample(0.5).fit(x, y, &mut rng).unwrap()),
        3 => drop(class.split_rows(1).fit(x, c, &mut rng).unwrap()),
        _ => drop(class.multi_output_tree(true).fit(x, c, &mut rng).unwrap()),
    }
}

// One test, for the counts are of the whole process.
#[test]
fn training_returns_its_memory_and_asks_for_little_a_round() {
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
        for kind in 0..5 {
            boost(kind, 5, &small.0, &small.1, &small.2);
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

    for kind in 0..5 {
        let calls = |rounds, t: &(Matrix, Vec<f64>, Vec<usize>)| {
            let before = CALLS.load(Relaxed);
            boost(kind, rounds, &t.0, &t.1, &t.2);
            CALLS.load(Relaxed) - before
        };
        let a_round = |t| (calls(30, t) - calls(10, t)) as f64 / 20.0;
        let (few, many) = (a_round(&small), a_round(&large));
        assert!(few < 500.0, "kind {kind}: {few} a round");
        assert!(many < 1.3 * few, "kind {kind}: {few} a round, then {many}");
    }
}

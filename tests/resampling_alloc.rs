//! Proves the resampling functions never touch the heap once their
//! [`Workspace`] is sized, with a counting global allocator. Counters are
//! per thread, so tests running in parallel do not disturb each other.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use ferrostat::descriptive::{pearson, quantile_in_place, QuantileMethod};
use ferrostat::random::Rng;
use ferrostat::resampling::*;

struct Counting;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: delegates every call to the system allocator unchanged; it only
// counts allocations on the side.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations<R>(f: impl FnOnce() -> R) -> usize {
    let before = ALLOCS.with(Cell::get);
    std::hint::black_box(f());
    ALLOCS.with(Cell::get) - before
}

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.standard_normal()).collect()
}

fn mean(s: &[f64]) -> f64 {
    s.iter().sum::<f64>() / s.len() as f64
}

#[test]
fn sized_workspace_never_allocates() {
    let x = data(200, 1);
    let y = data(150, 2);
    let mut rng = Rng::seed_from_u64(3);
    let mut ws = Workspace::with_capacity(200, 200, 2000);
    let median = |s: &mut [f64]| quantile_in_place(s, 0.5, QuantileMethod::Linear).unwrap();
    let diff = |a: &mut [f64], b: &mut [f64]| mean(a) - mean(b);
    let corr = |a: &mut [f64], b: &mut [f64]| pearson(a, b).unwrap();
    for method in [CiMethod::Percentile, CiMethod::Basic, CiMethod::BCa] {
        let cfg = BootstrapConfig {
            n_resamples: 2000,
            method,
            ..Default::default()
        };
        assert_eq!(
            allocations(|| bootstrap(&x, median, &cfg, &mut rng, &mut ws).unwrap()),
            0
        );
        assert_eq!(
            allocations(|| bootstrap_two_sample(&x, &y, diff, &cfg, &mut rng, &mut ws).unwrap()),
            0
        );
        assert_eq!(
            allocations(|| bootstrap_paired(&x, &x, corr, &cfg, &mut rng, &mut ws).unwrap()),
            0
        );
    }
    let pc = PermutationConfig {
        n_resamples: 2000,
        ..Default::default()
    };
    assert_eq!(
        allocations(|| permutation_test_two_sample(&x, &y, diff, &pc, &mut rng, &mut ws).unwrap()),
        0
    );
    assert_eq!(
        allocations(
            || permutation_test_paired(&x[..150], &y, diff, &pc, &mut rng, &mut ws).unwrap()
        ),
        0
    );
    assert_eq!(
        allocations(|| permutation_test_correlation(&x, &x, corr, &pc, &mut rng, &mut ws).unwrap()),
        0
    );
    // Exact enumeration paths.
    let (sx, sy) = (&x[..6], &y[..6]);
    assert_eq!(
        allocations(|| permutation_test_two_sample(sx, sy, diff, &pc, &mut rng, &mut ws).unwrap()),
        0
    );
    assert_eq!(
        allocations(|| permutation_test_paired(sx, sy, diff, &pc, &mut rng, &mut ws).unwrap()),
        0
    );
    assert_eq!(
        allocations(|| permutation_test_correlation(sx, sy, corr, &pc, &mut rng, &mut ws).unwrap()),
        0
    );
    assert_eq!(
        allocations(|| jackknife(&x, |s| mean(s), &mut ws).unwrap()),
        0
    );
}

#[test]
fn reused_workspace_allocates_only_once() {
    let x = data(100, 4);
    let mut rng = Rng::seed_from_u64(5);
    let mut ws = Workspace::new();
    let cfg = BootstrapConfig::default();
    let first = allocations(|| bootstrap(&x, |s| mean(s), &cfg, &mut rng, &mut ws).unwrap());
    assert!(first > 0);
    let second = allocations(|| bootstrap(&x, |s| mean(s), &cfg, &mut rng, &mut ws).unwrap());
    assert_eq!(second, 0);
}

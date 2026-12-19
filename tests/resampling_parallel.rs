//! The `_par` resampling functions give bit-identical results to the
//! serial ones for any thread count, never allocate once warmed up, and
//! report a runner that skips work instead of returning garbage.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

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

/// Real threads: one scoped thread per participant.
struct Threads(usize);

impl Parallel for Threads {
    fn max_threads(&self) -> usize {
        self.0
    }
    fn broadcast(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        let n = self.0;
        std::thread::scope(|s| {
            for i in 1..n {
                s.spawn(move || f(i, n));
            }
            f(0, n);
        });
    }
}

/// Claims `max` threads but runs fewer participants, in turn, on the
/// calling thread (like a pool under a thread budget).
struct Budget {
    max: usize,
    count: usize,
}

impl Parallel for Budget {
    fn max_threads(&self) -> usize {
        self.max
    }
    fn broadcast(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        for i in 0..self.count {
            f(i, self.count);
        }
    }
}

/// A broken runner that never calls the closure.
struct Lazy;

impl Parallel for Lazy {
    fn max_threads(&self) -> usize {
        4
    }
    fn broadcast(&self, _: &(dyn Fn(usize, usize) + Sync)) {}
}

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.standard_normal()).collect()
}

fn mean(s: &[f64]) -> f64 {
    s.iter().sum::<f64>() / s.len() as f64
}

fn median(s: &mut [f64]) -> f64 {
    ferrostat::descriptive::quantile_in_place(
        s,
        0.5,
        ferrostat::descriptive::QuantileMethod::Linear,
    )
    .unwrap()
}

fn diff(a: &mut [f64], b: &mut [f64]) -> f64 {
    mean(a) - mean(b)
}

fn dot(a: &mut [f64], b: &mut [f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(p, q)| p * q).sum()
}

const RUNNERS: usize = 8;

fn runner(i: usize) -> Box<dyn Parallel> {
    match i {
        6 => Box::new(Looma),
        7 => Box::new(looma::ThreadPool::builder().num_threads(3).build().unwrap()),
        0 => Box::new(Serial),
        1 => Box::new(Threads(2)),
        2 => Box::new(Threads(3)),
        3 => Box::new(Threads(8)),
        4 => Box::new(Budget { max: 7, count: 3 }),
        _ => Box::new(Budget { max: 2, count: 5 }),
    }
}

#[test]
fn parallel_bootstrap_is_bit_identical() {
    let x = data(300, 1);
    let y = data(250, 2);
    let mut ws = Workspace::new();
    for method in [CiMethod::Percentile, CiMethod::Basic, CiMethod::BCa] {
        let cfg = BootstrapConfig {
            n_resamples: 1001,
            method,
            ..Default::default()
        };
        let want = bootstrap(&x, median, &cfg, &mut Rng::seed_from_u64(5), &mut ws).unwrap();
        let mut want_dist = ws.distribution().to_vec();
        want_dist.sort_by(f64::total_cmp);
        let want2 =
            bootstrap_two_sample(&x, &y, diff, &cfg, &mut Rng::seed_from_u64(6), &mut ws).unwrap();
        let want3 =
            bootstrap_paired(&x, &x, dot, &cfg, &mut Rng::seed_from_u64(7), &mut ws).unwrap();
        for i in 0..RUNNERS {
            let exec = runner(i);
            let got = bootstrap_par(
                &x,
                median,
                &cfg,
                &mut Rng::seed_from_u64(5),
                &mut ws,
                &*exec,
            )
            .unwrap();
            assert_eq!(got, want, "runner {i} {method:?}");
            let mut got_dist = ws.distribution().to_vec();
            got_dist.sort_by(f64::total_cmp);
            assert_eq!(got_dist, want_dist);
            let got2 = bootstrap_two_sample_par(
                &x,
                &y,
                diff,
                &cfg,
                &mut Rng::seed_from_u64(6),
                &mut ws,
                &*exec,
            )
            .unwrap();
            assert_eq!(got2, want2, "runner {i}");
            let got3 = bootstrap_paired_par(
                &x,
                &x,
                dot,
                &cfg,
                &mut Rng::seed_from_u64(7),
                &mut ws,
                &*exec,
            )
            .unwrap();
            assert_eq!(got3, want3, "runner {i}");
        }
    }
}

#[test]
fn parallel_permutation_is_bit_identical() {
    let x = data(200, 3);
    let y = data(160, 4);
    let mut ws = Workspace::new();
    let cfg = PermutationConfig {
        n_resamples: 999,
        ..Default::default()
    };
    let run_serial = |which: usize, ws: &mut Workspace| {
        let r = &mut Rng::seed_from_u64(9);
        let res = match which {
            0 => permutation_test_two_sample(&x, &y, diff, &cfg, r, ws),
            1 => permutation_test_two_sample(&y, &x, diff, &cfg, r, ws),
            2 => permutation_test_paired(&x[..160], &y, diff, &cfg, r, ws),
            _ => permutation_test_correlation(&x[..160], &y, dot, &cfg, r, ws),
        }
        .unwrap();
        (res, ws.distribution().to_vec())
    };
    for which in 0..4 {
        let (want, want_null) = run_serial(which, &mut ws);
        for i in 0..RUNNERS {
            let exec = runner(i);
            let r = &mut Rng::seed_from_u64(9);
            let got = match which {
                0 => permutation_test_two_sample_par(&x, &y, diff, &cfg, r, &mut ws, &*exec),
                1 => permutation_test_two_sample_par(&y, &x, diff, &cfg, r, &mut ws, &*exec),
                2 => permutation_test_paired_par(&x[..160], &y, diff, &cfg, r, &mut ws, &*exec),
                _ => permutation_test_correlation_par(&x[..160], &y, dot, &cfg, r, &mut ws, &*exec),
            }
            .unwrap();
            assert_eq!(got, want, "test {which} runner {i}");
            assert_eq!(ws.distribution(), &want_null[..], "test {which} runner {i}");
        }
    }
}

#[test]
fn small_jobs_and_exact_tests_stay_correct() {
    // Below the work threshold and on the exact path, `_par` must still
    // agree with the serial functions.
    let x = [1.0, 2.5, 3.1, 0.4, 2.2, 1.9];
    let y = [0.3, 1.1, 2.0, 0.9, 1.4, 0.2];
    let mut ws = Workspace::new();
    let exec = Threads(4);
    let cfg = PermutationConfig::default();
    let a =
        permutation_test_paired(&x, &y, diff, &cfg, &mut Rng::seed_from_u64(1), &mut ws).unwrap();
    let b = permutation_test_paired_par(
        &x,
        &y,
        diff,
        &cfg,
        &mut Rng::seed_from_u64(1),
        &mut ws,
        &exec,
    )
    .unwrap();
    assert!(a.exact);
    assert_eq!(a, b);
    let bc = BootstrapConfig {
        n_resamples: 50,
        ..Default::default()
    };
    let a = bootstrap(&x, |s| mean(s), &bc, &mut Rng::seed_from_u64(2), &mut ws).unwrap();
    let b = bootstrap_par(
        &x,
        |s| mean(s),
        &bc,
        &mut Rng::seed_from_u64(2),
        &mut ws,
        &exec,
    )
    .unwrap();
    assert_eq!(a, b);
}

#[test]
fn errors_cross_threads_and_lazy_runners_are_caught() {
    let x = data(400, 8);
    let mut ws = Workspace::new();
    let cfg = BootstrapConfig {
        n_resamples: 999,
        ..Default::default()
    };
    // A statistic that fails on some resamples only.
    let flaky = |s: &mut [f64]| if s[0] > 2.5 { f64::NAN } else { mean(s) };
    let exec = Threads(4);
    assert!(bootstrap_par(&x, flaky, &cfg, &mut Rng::seed_from_u64(3), &mut ws, &exec).is_err());
    assert!(bootstrap_par(
        &x,
        |s| mean(s),
        &cfg,
        &mut Rng::seed_from_u64(3),
        &mut ws,
        &Lazy
    )
    .is_err());
    let pc = PermutationConfig {
        n_resamples: 999,
        ..Default::default()
    };
    assert!(permutation_test_correlation_par(
        &x,
        &x,
        dot,
        &pc,
        &mut Rng::seed_from_u64(3),
        &mut ws,
        &Lazy
    )
    .is_err());
}

#[test]
fn warmed_up_parallel_calls_never_allocate() {
    // The runner runs participants in turn on this thread, so the counter
    // sees every allocation ferrostat makes.
    let x = data(500, 9);
    let y = data(500, 10);
    let exec = Budget { max: 4, count: 4 };
    let mut ws = Workspace::new();
    let mut rng = Rng::seed_from_u64(11);
    let bc = BootstrapConfig {
        n_resamples: 999,
        ..Default::default()
    };
    let pc = PermutationConfig {
        n_resamples: 999,
        ..Default::default()
    };
    let all = |ws: &mut Workspace, rng: &mut Rng| {
        bootstrap_par(&x, median, &bc, rng, ws, &exec).unwrap();
        bootstrap_two_sample_par(&x, &y, diff, &bc, rng, ws, &exec).unwrap();
        bootstrap_paired_par(&x, &y, dot, &bc, rng, ws, &exec).unwrap();
        permutation_test_two_sample_par(&x, &y, diff, &pc, rng, ws, &exec).unwrap();
        permutation_test_paired_par(&x, &y, diff, &pc, rng, ws, &exec).unwrap();
        permutation_test_correlation_par(&x, &y, dot, &pc, rng, ws, &exec).unwrap();
    };
    all(&mut ws, &mut rng);
    assert_eq!(allocations(|| all(&mut ws, &mut rng)), 0);
}

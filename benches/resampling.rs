//! Benchmarks for bootstrap, permutation tests and the jackknife.
//!
//! Run with `cargo bench --bench resampling` (add `-- <name>` to filter).
//! Throughput is in resamples per second (leave-one-out fits for the
//! jackknife).

mod harness;

use ferrostat::descriptive::{pearson, quantile_in_place, QuantileMethod};
use ferrostat::random::Rng;
use ferrostat::resampling::*;
use harness::Bencher;

const RESAMPLES: usize = 9999;

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.standard_normal()).collect()
}

fn mean(s: &[f64]) -> f64 {
    s.iter().sum::<f64>() / s.len() as f64
}

/// A stand-in multi-threaded runner made of scoped threads. It spawns
/// threads on every call, so it is slower to start than a real pool such
/// as looma; the numbers are a floor on the parallel speed-up.
struct Scoped(usize);

impl Parallel for Scoped {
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

fn main() {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let exec = Scoped(threads);
    let mut b = Bencher::from_args();
    let mut rng = Rng::seed_from_u64(1);
    let mut ws = Workspace::with_capacity(1000, 1000, RESAMPLES);
    let per = RESAMPLES as u64;
    for n in [30, 1000] {
        let x = data(n, 2);
        let y = data(n, 3);

        b.group("bootstrap");
        for (label, method) in [
            ("mean_percentile", CiMethod::Percentile),
            ("mean_bca", CiMethod::BCa),
        ] {
            let cfg = BootstrapConfig {
                n_resamples: RESAMPLES,
                method,
                ..Default::default()
            };
            b.run(&format!("{label}/{n}"), per, || {
                bootstrap(&x, |s| mean(s), &cfg, &mut rng, &mut ws)
            });
        }
        let cfg = BootstrapConfig {
            n_resamples: RESAMPLES,
            method: CiMethod::Percentile,
            ..Default::default()
        };
        b.run(&format!("median_percentile/{n}"), per, || {
            bootstrap(
                &x,
                |s| quantile_in_place(s, 0.5, QuantileMethod::Linear).unwrap_or(f64::NAN),
                &cfg,
                &mut rng,
                &mut ws,
            )
        });

        b.group("permutation");
        let pc = PermutationConfig {
            n_resamples: RESAMPLES,
            ..Default::default()
        };
        let diff = |a: &mut [f64], b: &mut [f64]| mean(a) - mean(b);
        let corr = |a: &mut [f64], b: &mut [f64]| pearson(a, b).unwrap_or(f64::NAN);
        b.run(&format!("two_sample/{n}+{n}"), per, || {
            permutation_test_two_sample(&x, &y, diff, &pc, &mut rng, &mut ws)
        });
        b.run(&format!("paired/{n}"), per, || {
            permutation_test_paired(&x, &y, diff, &pc, &mut rng, &mut ws)
        });
        b.run(&format!("correlation/{n}"), per, || {
            permutation_test_correlation(&x, &y, corr, &pc, &mut rng, &mut ws)
        });

        b.group(&format!("par{threads}"));
        let cfg = BootstrapConfig {
            n_resamples: RESAMPLES,
            ..Default::default()
        };
        b.run(&format!("bootstrap_mean_bca/{n}"), per, || {
            bootstrap_par(&x, |s| mean(s), &cfg, &mut rng, &mut ws, &exec)
        });
        let pc = PermutationConfig {
            n_resamples: RESAMPLES,
            ..Default::default()
        };
        b.run(&format!("permutation_two_sample/{n}+{n}"), per, || {
            permutation_test_two_sample_par(&x, &y, diff, &pc, &mut rng, &mut ws, &exec)
        });
        b.run(&format!("permutation_correlation/{n}"), per, || {
            permutation_test_correlation_par(&x, &y, corr, &pc, &mut rng, &mut ws, &exec)
        });

        b.group("jackknife");
        b.run(&format!("mean/{n}"), n as u64, || {
            jackknife(&x, |s| mean(s), &mut ws)
        });
    }
}

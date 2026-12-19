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

fn main() {
    let threads = looma::current_num_threads();
    let exec = Looma;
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

//! Benchmarks for bootstrap, permutation tests and the jackknife.
//!
//! Uses only `std` (no benchmark crate): each case is warmed up, then run
//! repeatedly for about half a second, and the median of the per-call times
//! is printed. Run with `cargo bench --bench resampling`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use ferrostat::descriptive::{pearson, quantile_in_place, QuantileMethod};
use ferrostat::random::Rng;
use ferrostat::resampling::*;

/// Times `f` and prints the median time per call.
fn bench<R>(name: &str, per_call_items: u64, mut f: impl FnMut() -> R) {
    for _ in 0..3 {
        black_box(f());
    }
    let mut samples = Vec::new();
    let budget = Instant::now();
    while budget.elapsed() < Duration::from_millis(500) || samples.len() < 5 {
        let t = Instant::now();
        black_box(f());
        samples.push(t.elapsed());
    }
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let per_item = median.as_nanos() as f64 / per_call_items as f64;
    println!(
        "{name:<44} {:>10.3} ms/call  {per_item:>8.2} ns/resample  ({} runs)",
        median.as_secs_f64() * 1e3,
        samples.len()
    );
}

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.standard_normal()).collect()
}

fn mean(s: &[f64]) -> f64 {
    s.iter().sum::<f64>() / s.len() as f64
}

fn main() {
    let b = 9999;
    let mut rng = Rng::seed_from_u64(1);
    let mut ws = Workspace::with_capacity(1000, 1000, b);
    for n in [30, 1000] {
        let x = data(n, 2);
        let y = data(n, 3);
        for (label, method) in [("percentile", CiMethod::Percentile), ("bca", CiMethod::BCa)] {
            let cfg = BootstrapConfig {
                n_resamples: b,
                method,
                ..Default::default()
            };
            bench(&format!("bootstrap mean {label} n={n}"), b as u64, || {
                bootstrap(&x, |s| mean(s), &cfg, &mut rng, &mut ws)
            });
        }
        let cfg = BootstrapConfig {
            n_resamples: b,
            method: CiMethod::Percentile,
            ..Default::default()
        };
        bench(
            &format!("bootstrap median percentile n={n}"),
            b as u64,
            || {
                bootstrap(
                    &x,
                    |s| quantile_in_place(s, 0.5, QuantileMethod::Linear).unwrap_or(f64::NAN),
                    &cfg,
                    &mut rng,
                    &mut ws,
                )
            },
        );
        let pc = PermutationConfig {
            n_resamples: b,
            ..Default::default()
        };
        let diff = |a: &mut [f64], b: &mut [f64]| mean(a) - mean(b);
        let corr = |a: &mut [f64], b: &mut [f64]| pearson(a, b).unwrap_or(f64::NAN);
        bench(
            &format!("permutation two-sample n={n}+{n}"),
            b as u64,
            || permutation_test_two_sample(&x, &y, diff, &pc, &mut rng, &mut ws),
        );
        bench(&format!("permutation paired n={n}"), b as u64, || {
            permutation_test_paired(&x, &y, diff, &pc, &mut rng, &mut ws)
        });
        bench(&format!("permutation correlation n={n}"), b as u64, || {
            permutation_test_correlation(&x, &y, corr, &pc, &mut rng, &mut ws)
        });
        bench(&format!("jackknife mean n={n}"), n as u64, || {
            jackknife(&x, |s| mean(s), &mut ws)
        });
    }
}

//! Benchmarks for the descriptive statistics hot paths.
//!
//! Run with `cargo bench --bench descriptive`. Inputs are generated from a
//! fixed seed, so runs are comparable across commits.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use ferrostat::descriptive as d;
use ferrostat::random::Rng;

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n)
        .map(|_| rng.normal(100.0, 15.0).unwrap_or(0.0))
        .collect()
}

const SIZES: [usize; 2] = [1_000, 100_000];

fn single_pass(c: &mut Criterion) {
    let mut g = c.benchmark_group("single_pass");
    for n in SIZES {
        let x = data(n, 1);
        let w = data(n, 2);
        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::new("mean", n), &x, |b, x| {
            b.iter(|| d::mean(black_box(x)))
        });
        g.bench_with_input(BenchmarkId::new("variance", n), &x, |b, x| {
            b.iter(|| d::variance(black_box(x)))
        });
        g.bench_with_input(BenchmarkId::new("skewness", n), &x, |b, x| {
            b.iter(|| d::skewness(black_box(x)))
        });
        g.bench_with_input(BenchmarkId::new("kurtosis", n), &x, |b, x| {
            b.iter(|| d::kurtosis(black_box(x)))
        });
        g.bench_with_input(BenchmarkId::new("weighted_mean", n), &x, |b, x| {
            b.iter(|| d::weighted_mean(black_box(x), black_box(&w)))
        });
        g.bench_with_input(BenchmarkId::new("geometric_mean", n), &x, |b, x| {
            b.iter(|| d::geometric_mean(black_box(x)))
        });
        g.bench_with_input(BenchmarkId::new("pearson", n), &x, |b, x| {
            b.iter(|| d::pearson(black_box(x), black_box(&w)))
        });
        g.bench_with_input(BenchmarkId::new("percentile_rank", n), &x, |b, x| {
            b.iter(|| d::percentile_rank(black_box(x), 110.0, d::PercentileKind::Rank))
        });
        g.bench_with_input(BenchmarkId::new("online_push", n), &x, |b, x| {
            b.iter(|| {
                let mut s = d::OnlineStats::new();
                for &v in black_box(x) {
                    let _ = s.push(v);
                }
                s
            })
        });
        g.bench_with_input(
            BenchmarkId::new("online_extend_from_slice", n),
            &x,
            |b, x| {
                b.iter(|| {
                    let mut s = d::OnlineStats::new();
                    let _ = s.extend_from_slice(black_box(x));
                    s
                })
            },
        );
    }
    g.finish();
}

fn order_statistics(c: &mut Criterion) {
    let mut g = c.benchmark_group("order_statistics");
    for n in SIZES {
        let x = data(n, 3);
        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::new("median", n), &x, |b, x| {
            b.iter(|| d::median(black_box(x)))
        });
        g.bench_with_input(BenchmarkId::new("quantile_p90", n), &x, |b, x| {
            b.iter(|| d::quantile(black_box(x), 0.9))
        });
        g.bench_with_input(BenchmarkId::new("iqr", n), &x, |b, x| {
            b.iter(|| d::iqr(black_box(x)))
        });
        g.bench_with_input(BenchmarkId::new("mad", n), &x, |b, x| {
            b.iter(|| d::median_abs_deviation(black_box(x), 1.0))
        });
        g.bench_with_input(BenchmarkId::new("describe", n), &x, |b, x| {
            b.iter(|| d::describe(black_box(x)))
        });
        let mut buf = x.clone();
        g.bench_function(BenchmarkId::new("quantile_in_place_p90", n), |b| {
            b.iter(|| d::quantile_in_place(black_box(&mut buf), 0.9, d::QuantileMethod::Linear))
        });
        g.bench_with_input(BenchmarkId::new("histogram_fd", n), &x, |b, x| {
            b.iter(|| d::histogram(black_box(x), d::BinRule::FreedmanDiaconis))
        });
        g.bench_with_input(BenchmarkId::new("spearman", n), &x, |b, x| {
            b.iter(|| d::spearman(black_box(x), black_box(x)))
        });
    }
    g.finish();
}

fn kendall(c: &mut Criterion) {
    let mut g = c.benchmark_group("kendall_tau");
    g.sample_size(10);
    for n in [1_000, 10_000] {
        let x = data(n, 4);
        let y: Vec<f64> = x.iter().zip(data(n, 5)).map(|(a, b)| a + b).collect();
        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::from_parameter(n), &x, |b, x| {
            b.iter(|| d::kendall_tau(black_box(x), black_box(&y)))
        });
    }
    g.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(std::time::Duration::from_millis(300))
        .measurement_time(std::time::Duration::from_secs(1));
    targets = single_pass, order_statistics, kendall
}
criterion_main!(benches);

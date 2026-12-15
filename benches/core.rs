//! Benchmarks for linear algebra, special functions and random sampling.
//!
//! Run with `cargo bench --bench core`.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use ferrostat::linalg::{Cholesky, Lu, Matrix};
use ferrostat::random::Rng;
use ferrostat::special;

fn random_matrix(n: usize, seed: u64) -> Matrix {
    let mut rng = Rng::seed_from_u64(seed);
    let v = (0..n * n).map(|_| rng.standard_normal()).collect();
    Matrix::from_vec(n, n, v).unwrap_or_else(|_| Matrix::zeros(n, n))
}

fn linalg(c: &mut Criterion) {
    let mut g = c.benchmark_group("linalg");
    for n in [32, 128] {
        let a = random_matrix(n, 1);
        let b = random_matrix(n, 2);
        // A symmetric positive-definite matrix for Cholesky.
        let spd = {
            let g = a.gram();
            let mut s = g.clone();
            for i in 0..n {
                s.as_mut_slice()[i * n + i] += n as f64;
            }
            s
        };
        let rhs: Vec<f64> = (0..n).map(|i| i as f64).collect();
        g.bench_with_input(BenchmarkId::new("matmul", n), &a, |bch, a| {
            bch.iter(|| black_box(a).matmul(black_box(&b)))
        });
        g.bench_with_input(BenchmarkId::new("lu_solve", n), &a, |bch, a| {
            bch.iter(|| Lu::new(black_box(a)).and_then(|lu| lu.solve(&rhs)))
        });
        g.bench_with_input(BenchmarkId::new("cholesky_solve", n), &spd, |bch, s| {
            bch.iter(|| Cholesky::new(black_box(s)).and_then(|c| c.solve(&rhs)))
        });
        g.bench_with_input(BenchmarkId::new("gram", n), &a, |bch, a| {
            bch.iter(|| black_box(a).gram())
        });
    }
    g.finish();
}

fn special_functions(c: &mut Criterion) {
    let mut g = c.benchmark_group("special");
    let xs: Vec<f64> = (1..=1000).map(|i| i as f64 * 0.01).collect();
    g.throughput(Throughput::Elements(xs.len() as u64));
    g.bench_function("ln_gamma", |b| {
        b.iter(|| {
            xs.iter()
                .map(|&x| special::ln_gamma(black_box(x)))
                .sum::<f64>()
        })
    });
    g.bench_function("erf", |b| {
        b.iter(|| xs.iter().map(|&x| special::erf(black_box(x))).sum::<f64>())
    });
    g.bench_function("gamma_p", |b| {
        b.iter(|| {
            xs.iter()
                .map(|&x| special::gamma_p(2.5, black_box(x)).unwrap_or(0.0))
                .sum::<f64>()
        })
    });
    g.bench_function("beta_inc", |b| {
        b.iter(|| {
            xs.iter()
                .map(|&x| special::beta_inc(2.0, 3.0, black_box(x / 10.0)).unwrap_or(0.0))
                .sum::<f64>()
        })
    });
    g.finish();
}

fn random(c: &mut Criterion) {
    let mut g = c.benchmark_group("random");
    let n = 10_000;
    g.throughput(Throughput::Elements(n as u64));
    let mut out = vec![0.0; n];
    g.bench_function("fill_standard_normal", |b| {
        let mut rng = Rng::seed_from_u64(7);
        b.iter(|| rng.fill_standard_normal(black_box(&mut out)))
    });
    g.bench_function("next_f64", |b| {
        let mut rng = Rng::seed_from_u64(7);
        b.iter(|| (0..n).map(|_| rng.next_f64()).sum::<f64>())
    });
    g.bench_function("standard_gamma", |b| {
        let mut rng = Rng::seed_from_u64(7);
        b.iter(|| {
            (0..n)
                .map(|_| rng.standard_gamma(2.5).unwrap_or(0.0))
                .sum::<f64>()
        })
    });
    g.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(std::time::Duration::from_millis(300))
        .measurement_time(std::time::Duration::from_secs(1));
    targets = linalg, special_functions, random
}
criterion_main!(benches);

//! Benchmarks for linear algebra, special functions and random sampling.
//!
//! Run with `cargo bench --bench core` (add `-- <name>` to filter).

use std::hint::black_box;

mod harness;

use ferrostat::linalg::{Cholesky, Lu, Matrix};
use ferrostat::random::Rng;
use ferrostat::special;
use harness::Bencher;

fn random_matrix(n: usize, seed: u64) -> Matrix {
    let mut rng = Rng::seed_from_u64(seed);
    let v = (0..n * n).map(|_| rng.standard_normal()).collect();
    Matrix::from_vec(n, n, v).unwrap_or_else(|_| Matrix::zeros(n, n))
}

fn linalg(b: &mut Bencher) {
    b.group("linalg");
    for n in [32, 128] {
        let a = random_matrix(n, 1);
        let m = random_matrix(n, 2);
        // A symmetric positive-definite matrix for Cholesky.
        let spd = {
            let mut s = a.gram();
            for i in 0..n {
                s.as_mut_slice()[i * n + i] += n as f64;
            }
            s
        };
        let rhs: Vec<f64> = (0..n).map(|i| i as f64).collect();
        b.run(&format!("matmul/{n}"), 0, || {
            black_box(&a).matmul(black_box(&m))
        });
        b.run(&format!("lu_solve/{n}"), 0, || {
            Lu::new(black_box(&a)).and_then(|lu| lu.solve(&rhs))
        });
        b.run(&format!("cholesky_solve/{n}"), 0, || {
            Cholesky::new(black_box(&spd)).and_then(|c| c.solve(&rhs))
        });
        b.run(&format!("gram/{n}"), 0, || black_box(&a).gram());
    }
}

fn special_functions(b: &mut Bencher) {
    b.group("special");
    let xs: Vec<f64> = (1..=1000).map(|i| i as f64 * 0.01).collect();
    let e = xs.len() as u64;
    b.run("ln_gamma", e, || {
        xs.iter()
            .map(|&x| special::ln_gamma(black_box(x)))
            .sum::<f64>()
    });
    b.run("erf", e, || {
        xs.iter().map(|&x| special::erf(black_box(x))).sum::<f64>()
    });
    b.run("gamma_p", e, || {
        xs.iter()
            .map(|&x| special::gamma_p(2.5, black_box(x)).unwrap_or(0.0))
            .sum::<f64>()
    });
    b.run("beta_inc", e, || {
        xs.iter()
            .map(|&x| special::beta_inc(2.0, 3.0, black_box(x / 10.0)).unwrap_or(0.0))
            .sum::<f64>()
    });
    // Both signs, across every branch of erf/erfc.
    let zs: Vec<f64> = (0..1000).map(|i| i as f64 * 0.01 - 5.0).collect();
    let ez = zs.len() as u64;
    b.run("erfc_signed", ez, || {
        zs.iter().map(|&x| special::erfc(black_box(x))).sum::<f64>()
    });
    // Large shape: chi-square tests with many degrees of freedom.
    b.run("gamma_p_a50", e, || {
        xs.iter()
            .map(|&x| special::gamma_p(50.0, black_box(x * 10.0)).unwrap_or(0.0))
            .sum::<f64>()
    });
    // The Student-t shape (ν/2, ½).
    b.run("beta_inc_t_test", e, || {
        xs.iter()
            .map(|&x| special::beta_inc(5.0, 0.5, black_box(x / 10.0)).unwrap_or(0.0))
            .sum::<f64>()
    });
    let ps: Vec<f64> = (1..1000).map(|i| i as f64 * 0.001).collect();
    let ep = ps.len() as u64;
    b.run("erf_inv", ep, || {
        ps.iter()
            .map(|&p| special::erf_inv(black_box(2.0 * p - 1.0)).unwrap_or(0.0))
            .sum::<f64>()
    });
    b.run("gamma_p_inv", ep, || {
        ps.iter()
            .map(|&p| special::gamma_p_inv(2.5, black_box(p)).unwrap_or(0.0))
            .sum::<f64>()
    });
    b.run("beta_inc_inv", ep, || {
        ps.iter()
            .map(|&p| special::beta_inc_inv(2.0, 3.0, black_box(p)).unwrap_or(0.0))
            .sum::<f64>()
    });
}

fn random(b: &mut Bencher) {
    b.group("random");
    let n = 10_000;
    let e = n as u64;
    let mut out = vec![0.0; n];
    let mut rng = Rng::seed_from_u64(7);
    b.run("fill_standard_normal", e, || {
        rng.fill_standard_normal(black_box(&mut out))
    });
    let mut rng = Rng::seed_from_u64(7);
    b.run("next_f64", e, || {
        (0..n).map(|_| rng.next_f64()).sum::<f64>()
    });
    let mut rng = Rng::seed_from_u64(7);
    b.run("standard_gamma", e, || {
        (0..n)
            .map(|_| rng.standard_gamma(2.5).unwrap_or(0.0))
            .sum::<f64>()
    });
}

fn main() {
    let mut b = Bencher::from_args();
    linalg(&mut b);
    special_functions(&mut b);
    random(&mut b);
}

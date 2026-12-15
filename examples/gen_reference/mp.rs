//! Shared high-precision helpers for the generator.

use ferrostat::bigfloat::special as sp;
use ferrostat::bigfloat::F512;

pub type F = F512;

pub fn f(x: f64) -> F {
    F::from(x)
}

pub fn fu(x: u64) -> F {
    F::from(x)
}

/// A Rust `f64` literal for `x`, shortest round-trip form.
pub fn lit(x: f64) -> String {
    if x.is_nan() {
        "f64::NAN".into()
    } else if x == f64::INFINITY {
        "f64::INFINITY".into()
    } else if x == f64::NEG_INFINITY {
        "f64::NEG_INFINITY".into()
    } else {
        format!("{x:?}")
    }
}

pub fn litf(x: F) -> String {
    lit(x.to_f64())
}

pub fn tup(xs: &[f64]) -> String {
    format!(
        "({})",
        xs.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(", ")
    )
}

pub fn arr(xs: &[f64]) -> String {
    format!(
        "&[{}]",
        xs.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(", ")
    )
}

pub fn table(out: &mut Vec<String>, name: &str, rows: &[Vec<f64>]) {
    let ncols = rows.first().map_or(0, Vec::len);
    let ty = vec!["f64"; ncols].join(", ");
    out.push(format!("pub const {name}: &[({ty})] = &["));
    for r in rows {
        out.push(format!("    {},", tup(r)));
    }
    out.push("];\n".into());
}

pub fn sum(xs: impl IntoIterator<Item = F>) -> F {
    xs.into_iter().fold(F::ZERO, |a, b| a + b)
}

pub fn mean(xs: &[f64]) -> F {
    sum(xs.iter().map(|&x| f(x))) / fu(xs.len() as u64)
}

/// Sum of squared deviations from the mean.
pub fn ssd(xs: &[f64]) -> F {
    let m = mean(xs);
    sum(xs.iter().map(|&x| (f(x) - m).square()))
}

pub fn central_moment(xs: &[f64], k: i64) -> F {
    let m = mean(xs);
    sum(xs.iter().map(|&x| (f(x) - m).powi(k))) / fu(xs.len() as u64)
}

pub fn sorted(xs: &[f64]) -> Vec<f64> {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    v
}

pub fn median(xs: &[f64]) -> F {
    let s = sorted(xs);
    let n = s.len();
    if n % 2 == 1 {
        f(s[n / 2])
    } else {
        (f(s[n / 2 - 1]) + f(s[n / 2])).mul_2exp(-1)
    }
}

/// Standard normal CDF.
pub fn ncdf(z: F) -> F {
    sp::erfc(-z / F::from(2.0).sqrt()).mul_2exp(-1)
}

/// Standard normal density.
pub fn npdf(z: F) -> F {
    (-(z * z).mul_2exp(-1)).exp() / (F::pi().mul_2exp(1)).sqrt()
}

pub fn ln(x: F) -> F {
    if x > F::ZERO {
        x.ln()
    } else {
        F::NEG_INFINITY
    }
}

/// Solves `g(x) = 0` for an increasing `g` on `[lo, hi]` (hi may be inf)
/// with Newton steps from `x0`, safeguarded by bisection. `g` returns
/// `(g(x), g'(x))`.
pub fn solve(mut g: impl FnMut(F) -> (F, F), mut lo: F, mut hi: F, x0: f64) -> F {
    let mut x = f(x0);
    if !(x > lo && x < hi) {
        x = if hi.is_infinite() {
            lo.abs().max(F::ONE).mul_2exp(1)
        } else {
            (lo + hi).mul_2exp(-1)
        };
    }
    for _ in 0..3000 {
        let (v, d) = g(x);
        if v.is_zero() {
            return x;
        }
        if v.is_sign_negative() {
            lo = x;
        } else {
            hi = x;
        }
        let newton = x - v / d;
        let next = if d > F::ZERO && newton > lo && newton < hi {
            newton
        } else if hi.is_infinite() {
            if x > F::ZERO {
                x.mul_2exp(1)
            } else {
                F::ONE
            }
        } else if lo.is_infinite() {
            if x < F::ZERO {
                x.mul_2exp(1)
            } else {
                -F::ONE
            }
        } else if lo > F::ZERO && hi > lo.mul_2exp(4) {
            (lo * hi).sqrt()
        } else {
            (lo + hi).mul_2exp(-1)
        };
        let step = (next - x).abs();
        x = next;
        let scale = x.abs().exponent().unwrap_or(-2000);
        if step.is_zero() || step.exponent().is_some_and(|e| e < scale - 400) {
            return x;
        }
    }
    panic!("solve did not converge near {x0}");
}

/// Matrix helpers on row-major `Vec<F>`.
pub fn mat(xs: &[f64]) -> Vec<F> {
    xs.iter().map(|&x| f(x)).collect()
}

/// Solves `A X = B` (A n×n, B n×m) by Gaussian elimination with partial
/// pivoting; returns `(X, det A)`.
pub fn gauss(a: &[F], n: usize, b: &[F], m: usize) -> (Vec<F>, F) {
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    let mut det = F::ONE;
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| a[i * n + k].abs().partial_cmp(&a[j * n + k].abs()).unwrap())
            .unwrap();
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            for j in 0..m {
                b.swap(k * m + j, p * m + j);
            }
            det = -det;
        }
        let piv = a[k * n + k];
        det *= piv;
        for i in k + 1..n {
            let l = a[i * n + k] / piv;
            for j in k..n {
                let t = a[k * n + j];
                a[i * n + j] -= l * t;
            }
            for j in 0..m {
                let t = b[k * m + j];
                b[i * m + j] -= l * t;
            }
        }
    }
    for k in (0..n).rev() {
        for j in 0..m {
            let mut s = b[k * m + j];
            for c in k + 1..n {
                s -= a[k * n + c] * b[c * m + j];
            }
            b[k * m + j] = s / a[k * n + k];
        }
    }
    (b, det)
}

pub fn to_f64s(xs: &[F]) -> Vec<f64> {
    xs.iter().map(F::to_f64).collect()
}

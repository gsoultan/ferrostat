//! Numerical differentiation by central differences.

/// The gradient of `f` at `x`, by central differences with a step scaled
/// to each coordinate.
pub fn gradient(mut f: impl FnMut(&[f64]) -> f64, x: &[f64]) -> Vec<f64> {
    let mut xp = x.to_vec();
    let mut g = vec![0.0; x.len()];
    for i in 0..x.len() {
        let h = f64::EPSILON.cbrt() * x[i].abs().max(1.0);
        let orig = xp[i];
        xp[i] = orig + h;
        let fp = f(&xp);
        xp[i] = orig - h;
        let fm = f(&xp);
        xp[i] = orig;
        g[i] = (fp - fm) / (2.0 * h);
    }
    g
}

/// The Hessian of `f` at `x`, by central differences, as a symmetric matrix.
pub fn hessian(mut f: impl FnMut(&[f64]) -> f64, x: &[f64]) -> crate::linalg::Matrix {
    let n = x.len();
    let mut h = crate::linalg::Matrix::zeros(n, n);
    let mut xp = x.to_vec();
    let step: Vec<f64> = x
        .iter()
        .map(|v| f64::EPSILON.powf(0.25) * v.abs().max(1.0))
        .collect();
    let f0 = f(x);
    for i in 0..n {
        for j in i..n {
            let v = if i == j {
                let hi = step[i];
                xp[i] = x[i] + hi;
                let fp = f(&xp);
                xp[i] = x[i] - hi;
                let fm = f(&xp);
                xp[i] = x[i];
                (fp - 2.0 * f0 + fm) / (hi * hi)
            } else {
                let (hi, hj) = (step[i], step[j]);
                let mut eval = |si: f64, sj: f64| {
                    xp[i] = x[i] + si * hi;
                    xp[j] = x[j] + sj * hj;
                    let v = f(&xp);
                    xp[i] = x[i];
                    xp[j] = x[j];
                    v
                };
                (eval(1.0, 1.0) - eval(1.0, -1.0) - eval(-1.0, 1.0) + eval(-1.0, -1.0))
                    / (4.0 * hi * hj)
            };
            h[(i, j)] = v;
            h[(j, i)] = v;
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivatives_of_quadratic() {
        let f = |x: &[f64]| 3.0 * x[0] * x[0] + 2.0 * x[0] * x[1] + x[1] * x[1];
        let g = gradient(f, &[1.0, 2.0]);
        assert!((g[0] - 10.0).abs() < 1e-8 && (g[1] - 6.0).abs() < 1e-8);
        let h = hessian(f, &[1.0, 2.0]);
        let want = crate::linalg::Matrix::from_rows(&[vec![6.0, 2.0], vec![2.0, 2.0]]).unwrap();
        assert!(h.approx_eq(&want, 1e-5));
    }
}

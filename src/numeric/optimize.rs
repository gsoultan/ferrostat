//! Minimization: Brent's method in one dimension, Nelder–Mead, BFGS and
//! Newton's method in several.

use crate::error::{invalid, Result, StatError};
use crate::linalg::{dot, Cholesky, Lu, Matrix};

/// Stopping rules shared by the optimizers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimizeOptions {
    /// Maximum number of iterations.
    pub max_iter: usize,
    /// Convergence tolerance. Its exact meaning depends on the method: the
    /// gradient norm for BFGS and Newton, the spread of the simplex for
    /// Nelder–Mead, and the bracket width for scalar minimization.
    pub tol: f64,
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        Self {
            max_iter: 1000,
            tol: 1e-8,
        }
    }
}

/// The result of a minimization.
#[derive(Debug, Clone, PartialEq)]
pub struct Minimum {
    /// The best point found.
    pub x: Vec<f64>,
    /// The objective value at `x`.
    pub value: f64,
    /// Iterations used.
    pub iterations: usize,
    /// Whether the convergence tolerance was met (false means the
    /// iteration limit was reached and `x` is the best point so far).
    pub converged: bool,
}

/// Minimizes a function of one variable on `[a, b]` with Brent's method
/// (golden-section search accelerated by parabolic interpolation).
///
/// Returns `(x, f(x))`. Finds a local minimum if `f` is not unimodal.
pub fn minimize_scalar(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    tol: f64,
) -> Result<(f64, f64)> {
    if !(a.is_finite() && b.is_finite()) || a >= b {
        return Err(invalid("minimize_scalar needs finite a < b"));
    }
    const CGOLD: f64 = 0.381_966_011_250_105;
    let tol = tol.max(f64::EPSILON.sqrt());
    let (mut a, mut b) = (a, b);
    let mut x = a + CGOLD * (b - a);
    let (mut w, mut v) = (x, x);
    let mut fx = f(x);
    let (mut fw, mut fv) = (fx, fx);
    let (mut d, mut e) = (0.0_f64, 0.0_f64);
    const MAX: usize = 500;
    for _ in 0..MAX {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-12;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return Ok((x, fx));
        }
        let mut golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if !(p.abs() >= (0.5 * q * etemp).abs() || p <= q * (a - x) || p >= q * (b - x)) {
                d = p / q;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = tol1.copysign(xm - x);
                }
                golden = false;
            }
        }
        if golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };
        let fu = f(u);
        if fu.is_nan() {
            return Err(StatError::NaNInput);
        }
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            w = x;
            x = u;
            fv = fw;
            fw = fx;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                w = u;
                fv = fw;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    Err(StatError::NoConvergence {
        algorithm: "Brent minimization",
        iterations: MAX,
    })
}

/// Minimizes `f` from `x0` with the Nelder–Mead simplex method, which needs
/// no derivatives. Converges when both the function values and the points
/// of the simplex are within `options.tol` of the best vertex.
pub fn nelder_mead(
    mut f: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    options: OptimizeOptions,
) -> Result<Minimum> {
    let n = x0.len();
    if n == 0 {
        return Err(StatError::EmptyInput);
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(invalid("starting point must be finite"));
    }
    // Initial simplex: perturb each coordinate by 5% (as SciPy does).
    let mut simplex: Vec<Vec<f64>> = vec![x0.to_vec()];
    for i in 0..n {
        let mut p = x0.to_vec();
        p[i] = if p[i] != 0.0 { p[i] * 1.05 } else { 0.00025 };
        simplex.push(p);
    }
    let mut values: Vec<f64> = simplex.iter().map(|p| f(p)).collect();

    let mut iterations = 0;
    let mut converged = false;
    while iterations < options.max_iter {
        iterations += 1;
        // Sort vertices by value.
        let mut order: Vec<usize> = (0..=n).collect();
        order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        simplex = order.iter().map(|&i| simplex[i].clone()).collect();
        values = order.iter().map(|&i| values[i]).collect();

        let f_spread = values
            .iter()
            .map(|v| (v - values[0]).abs())
            .fold(0.0, f64::max);
        let x_spread = simplex[1..]
            .iter()
            .flat_map(|p| p.iter().zip(&simplex[0]).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f64::max);
        if f_spread <= options.tol && x_spread <= options.tol {
            converged = true;
            break;
        }

        let centroid: Vec<f64> = (0..n)
            .map(|j| simplex[..n].iter().map(|p| p[j]).sum::<f64>() / n as f64)
            .collect();
        let along = |t: f64, worst: &[f64]| -> Vec<f64> {
            centroid
                .iter()
                .zip(worst)
                .map(|(c, w)| c + t * (c - w))
                .collect()
        };
        let worst = simplex[n].clone();
        let xr = along(1.0, &worst);
        let fr = f(&xr);
        if fr < values[0] {
            let xe = along(2.0, &worst);
            let fe = f(&xe);
            if fe < fr {
                simplex[n] = xe;
                values[n] = fe;
            } else {
                simplex[n] = xr;
                values[n] = fr;
            }
        } else if fr < values[n - 1] {
            simplex[n] = xr;
            values[n] = fr;
        } else {
            // Contraction, outside or inside.
            let (xc, fc) = if fr < values[n] {
                let xc = along(0.5, &worst);
                let fc = f(&xc);
                (xc, fc)
            } else {
                let xc = along(-0.5, &worst);
                let fc = f(&xc);
                (xc, fc)
            };
            if fc < values[n].min(fr) {
                simplex[n] = xc;
                values[n] = fc;
            } else {
                // Shrink towards the best vertex.
                for i in 1..=n {
                    let p: Vec<f64> = simplex[i]
                        .iter()
                        .zip(&simplex[0])
                        .map(|(x, b)| b + 0.5 * (x - b))
                        .collect();
                    values[i] = f(&p);
                    simplex[i] = p;
                }
            }
        }
    }
    let best = (0..=n)
        .min_by(|&i, &j| values[i].total_cmp(&values[j]))
        .unwrap_or(0);
    Ok(Minimum {
        x: simplex[best].clone(),
        value: values[best],
        iterations,
        converged,
    })
}

/// Backtracking line search satisfying the Armijo condition.
fn backtrack(
    f: &mut dyn FnMut(&[f64]) -> f64,
    x: &[f64],
    fx: f64,
    g: &[f64],
    p: &[f64],
) -> Option<(Vec<f64>, f64)> {
    let slope = dot(g, p);
    let mut alpha = 1.0;
    for _ in 0..60 {
        let xn: Vec<f64> = x.iter().zip(p).map(|(xi, pi)| xi + alpha * pi).collect();
        let fxn = f(&xn);
        if fxn.is_finite() && fxn <= fx + 1e-4 * alpha * slope {
            return Some((xn, fxn));
        }
        alpha *= 0.5;
    }
    None
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Minimizes `f` from `x0` with the BFGS quasi-Newton method, given its
/// gradient `grad`. Converges when the largest gradient component is below
/// `options.tol`.
///
/// If no analytic gradient is available, pass
/// `|x| ferrostat::numeric::gradient(&f, x)`.
pub fn bfgs(
    mut f: impl FnMut(&[f64]) -> f64,
    mut grad: impl FnMut(&[f64]) -> Vec<f64>,
    x0: &[f64],
    options: OptimizeOptions,
) -> Result<Minimum> {
    let n = x0.len();
    if n == 0 {
        return Err(StatError::EmptyInput);
    }
    let mut x = x0.to_vec();
    let mut fx = f(&x);
    if !fx.is_finite() {
        return Err(invalid("objective is not finite at the starting point"));
    }
    let mut g = grad(&x);
    let mut h = Matrix::identity(n);
    let mut iterations = 0;
    let mut converged = false;
    while iterations < options.max_iter {
        if inf_norm(&g) <= options.tol {
            converged = true;
            break;
        }
        iterations += 1;
        let mut p: Vec<f64> = h.matvec(&g)?.iter().map(|v| -v).collect();
        if dot(&p, &g) >= 0.0 {
            // Not a descent direction: reset to steepest descent.
            h = Matrix::identity(n);
            p = g.iter().map(|v| -v).collect();
        }
        let Some((xn, fxn)) = backtrack(&mut f, &x, fx, &g, &p) else {
            // No further progress possible at this precision.
            converged = inf_norm(&g) <= options.tol.sqrt();
            break;
        };
        let gn = grad(&xn);
        let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gn.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy = dot(&s, &y);
        if sy > 1e-12 * crate::linalg::norm2(&s) * crate::linalg::norm2(&y) {
            if iterations == 1 {
                h = h.scale(sy / dot(&y, &y));
            }
            // H ← (I − ρ s yᵀ) H (I − ρ y sᵀ) + ρ s sᵀ
            let rho = 1.0 / sy;
            let hy = h.matvec(&y)?;
            let yhy = dot(&y, &hy);
            for i in 0..n {
                for j in 0..n {
                    h[(i, j)] += -rho * (s[i] * hy[j] + hy[i] * s[j])
                        + (rho * rho * yhy + rho) * s[i] * s[j];
                }
            }
        }
        let small_step = inf_norm(&s) <= f64::EPSILON * inf_norm(&xn).max(1.0);
        x = xn;
        fx = fxn;
        g = gn;
        if small_step {
            converged = inf_norm(&g) <= options.tol.sqrt();
            break;
        }
    }
    Ok(Minimum {
        x,
        value: fx,
        iterations,
        converged,
    })
}

/// Minimizes `f` from `x0` with Newton's method, given the gradient and the
/// Hessian. Steps are damped by a backtracking line search, and if the
/// Hessian is not positive-definite the step falls back to steepest descent.
pub fn newton(
    mut f: impl FnMut(&[f64]) -> f64,
    mut grad: impl FnMut(&[f64]) -> Vec<f64>,
    mut hess: impl FnMut(&[f64]) -> Matrix,
    x0: &[f64],
    options: OptimizeOptions,
) -> Result<Minimum> {
    let n = x0.len();
    if n == 0 {
        return Err(StatError::EmptyInput);
    }
    let mut x = x0.to_vec();
    let mut fx = f(&x);
    if !fx.is_finite() {
        return Err(invalid("objective is not finite at the starting point"));
    }
    let mut iterations = 0;
    let mut converged = false;
    while iterations < options.max_iter {
        let g = grad(&x);
        if inf_norm(&g) <= options.tol {
            converged = true;
            break;
        }
        iterations += 1;
        let h = hess(&x);
        let neg_g: Vec<f64> = g.iter().map(|v| -v).collect();
        let p = match Cholesky::new(&h) {
            Ok(c) => c.solve(&neg_g)?,
            Err(_) => match Lu::new(&h).and_then(|lu| lu.solve(&neg_g)) {
                Ok(p) if dot(&p, &g) < 0.0 => p,
                _ => neg_g.clone(),
            },
        };
        let Some((xn, fxn)) = backtrack(&mut f, &x, fx, &g, &p) else {
            converged = inf_norm(&g) <= options.tol.sqrt();
            break;
        };
        x = xn;
        fx = fxn;
    }
    Ok(Minimum {
        x,
        value: fx,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rosenbrock(x: &[f64]) -> f64 {
        (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
    }

    fn rosenbrock_grad(x: &[f64]) -> Vec<f64> {
        vec![
            -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]),
            200.0 * (x[1] - x[0] * x[0]),
        ]
    }

    fn rosenbrock_hess(x: &[f64]) -> Matrix {
        Matrix::from_rows(&[
            vec![2.0 - 400.0 * x[1] + 1200.0 * x[0] * x[0], -400.0 * x[0]],
            vec![-400.0 * x[0], 200.0],
        ])
        .unwrap()
    }

    #[test]
    fn scalar() {
        let (x, fx) = minimize_scalar(|x| (x - 2.0).powi(2) + 1.0, 0.0, 5.0, 1e-10).unwrap();
        assert!((x - 2.0).abs() < 1e-7);
        assert!((fx - 1.0).abs() < 1e-12);
    }

    #[test]
    fn nelder_mead_rosenbrock() {
        let opts = OptimizeOptions {
            max_iter: 5000,
            tol: 1e-10,
        };
        let m = nelder_mead(rosenbrock, &[-1.2, 1.0], opts).unwrap();
        assert!(m.converged);
        assert!(
            (m.x[0] - 1.0).abs() < 1e-6 && (m.x[1] - 1.0).abs() < 1e-6,
            "{m:?}"
        );
    }

    #[test]
    fn bfgs_rosenbrock() {
        let m = bfgs(
            rosenbrock,
            rosenbrock_grad,
            &[-1.2, 1.0],
            OptimizeOptions::default(),
        )
        .unwrap();
        assert!(m.converged, "{m:?}");
        assert!(
            (m.x[0] - 1.0).abs() < 1e-6 && (m.x[1] - 1.0).abs() < 1e-6,
            "{m:?}"
        );
    }

    #[test]
    fn bfgs_numeric_gradient() {
        let m = bfgs(
            rosenbrock,
            |x| crate::numeric::gradient(rosenbrock, x),
            &[-1.2, 1.0],
            OptimizeOptions {
                max_iter: 1000,
                tol: 1e-6,
            },
        )
        .unwrap();
        assert!(
            (m.x[0] - 1.0).abs() < 1e-4 && (m.x[1] - 1.0).abs() < 1e-4,
            "{m:?}"
        );
    }

    #[test]
    fn newton_rosenbrock() {
        let m = newton(
            rosenbrock,
            rosenbrock_grad,
            rosenbrock_hess,
            &[-1.2, 1.0],
            OptimizeOptions::default(),
        )
        .unwrap();
        assert!(m.converged, "{m:?}");
        assert!((m.x[0] - 1.0).abs() < 1e-8 && (m.x[1] - 1.0).abs() < 1e-8);
    }
}

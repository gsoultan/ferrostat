//! Numerical integration with adaptive Gauss–Legendre quadrature.

use std::f64::consts::PI;

use crate::error::{invalid, Result, StatError};

/// An `n`-point Gauss–Legendre rule on `[-1, 1]`, with nodes and weights
/// computed from scratch by Newton's method on the Legendre polynomials.
#[derive(Debug, Clone)]
pub struct GaussLegendre {
    nodes: Vec<f64>,
    weights: Vec<f64>,
}

impl GaussLegendre {
    /// Builds the `n`-point rule. It integrates polynomials of degree up to
    /// `2n − 1` exactly. Fails if `n == 0`.
    pub fn new(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(invalid("Gauss-Legendre needs n >= 1"));
        }
        let mut nodes = vec![0.0; n];
        let mut weights = vec![0.0; n];
        let nf = n as f64;
        for i in 0..n.div_ceil(2) {
            let mut x = (PI * (i as f64 + 0.75) / (nf + 0.5)).cos();
            let mut dp = 0.0;
            for _ in 0..100 {
                // Evaluate P_n(x) and P_{n-1}(x) by the three-term recurrence.
                let (mut p0, mut p1) = (1.0, x);
                for j in 2..=n {
                    let jf = j as f64;
                    let p2 = ((2.0 * jf - 1.0) * x * p1 - (jf - 1.0) * p0) / jf;
                    p0 = p1;
                    p1 = p2;
                }
                let (pn, pn1) = if n == 1 { (x, 1.0) } else { (p1, p0) };
                dp = nf * (x * pn - pn1) / (x * x - 1.0);
                let dx = pn / dp;
                x -= dx;
                if dx.abs() <= 1e-16 {
                    break;
                }
            }
            if n == 1 {
                dp = 1.0;
                x = 0.0;
            }
            nodes[i] = -x;
            nodes[n - 1 - i] = x;
            let w = 2.0 / ((1.0 - x * x) * dp * dp);
            weights[i] = w;
            weights[n - 1 - i] = w;
        }
        Ok(Self { nodes, weights })
    }

    /// The nodes on `[-1, 1]`, in increasing order.
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// The weights matching [`nodes`](Self::nodes).
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Applies the rule to `f` on `[a, b]`.
    pub fn integrate(&self, mut f: impl FnMut(f64) -> f64, a: f64, b: f64) -> f64 {
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        half * self
            .nodes
            .iter()
            .zip(&self.weights)
            .map(|(x, w)| w * f(mid + half * x))
            .sum::<f64>()
    }
}

const RULE_POINTS: usize = 15;
const MAX_INTERVALS: usize = 5000;

/// One subinterval of the adaptive scheme: its refined estimate (sum of the
/// rule on both halves) and the error estimate (difference from the rule on
/// the whole interval).
struct Piece {
    a: f64,
    b: f64,
    value: f64,
    error: f64,
}

fn piece(rule: &GaussLegendre, f: &mut dyn FnMut(f64) -> f64, a: f64, b: f64) -> Piece {
    let m = 0.5 * (a + b);
    let whole = rule.integrate(&mut *f, a, b);
    let both = rule.integrate(&mut *f, a, m) + rule.integrate(&mut *f, m, b);
    Piece {
        a,
        b,
        value: both,
        error: (both - whole).abs(),
    }
}

/// Globally adaptive quadrature: always splits the subinterval with the
/// largest error estimate, so effort goes where the integrand is hard
/// (for example near an endpoint singularity).
fn adaptive(
    rule: &GaussLegendre,
    f: &mut dyn FnMut(f64) -> f64,
    a: f64,
    b: f64,
    tol: f64,
) -> Result<f64> {
    let mut pieces = vec![piece(rule, f, a, b)];
    loop {
        let value: f64 = pieces.iter().map(|p| p.value).sum();
        let error: f64 = pieces.iter().map(|p| p.error).sum();
        if value.is_nan() {
            return Err(StatError::NaNInput);
        }
        if error <= tol.max(4.0 * f64::EPSILON * value.abs()) {
            return Ok(value);
        }
        if pieces.len() >= MAX_INTERVALS {
            return Err(StatError::NoConvergence {
                algorithm: "adaptive Gauss-Legendre",
                iterations: pieces.len(),
            });
        }
        let worst = pieces
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.error.total_cmp(&y.1.error))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let p = pieces.swap_remove(worst);
        let m = 0.5 * (p.a + p.b);
        if m <= p.a || m >= p.b {
            // Cannot split further at this precision; accept as is.
            return Ok(value);
        }
        pieces.push(piece(rule, f, p.a, m));
        pieces.push(piece(rule, f, m, p.b));
    }
}

/// Integrates `f` over `[a, b]` to an absolute tolerance of about `tol`,
/// using globally adaptive 15-point Gauss–Legendre quadrature.
///
/// The rule never evaluates `f` at the endpoints, so integrable endpoint
/// singularities such as `1/√x` at 0 are handled.
///
/// ```
/// use ferrostat::numeric::integrate;
/// let v = integrate(|x| x.sin(), 0.0, std::f64::consts::PI, 1e-12).unwrap();
/// assert!((v - 2.0).abs() < 1e-12);
/// ```
pub fn integrate(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> Result<f64> {
    if a.is_nan() || b.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(a.is_finite() && b.is_finite()) {
        return Err(invalid(
            "integrate needs finite limits; use integrate_semi_infinite or integrate_infinite",
        ));
    }
    if !(tol > 0.0) {
        return Err(invalid("tolerance must be > 0"));
    }
    if a == b {
        return Ok(0.0);
    }
    if a > b {
        return Ok(-integrate(f, b, a, tol)?);
    }
    let rule = GaussLegendre::new(RULE_POINTS)?;
    adaptive(&rule, &mut f, a, b, tol)
}

/// Integrates `f` over `[a, ∞)` using the substitution `x = a + t/(1 − t)`.
pub fn integrate_semi_infinite(mut f: impl FnMut(f64) -> f64, a: f64, tol: f64) -> Result<f64> {
    if !a.is_finite() {
        return Err(invalid("lower limit must be finite"));
    }
    integrate(
        |t| {
            let one_m = 1.0 - t;
            let x = a + t / one_m;
            let v = f(x) / (one_m * one_m);
            if v.is_finite() {
                v
            } else {
                0.0
            }
        },
        0.0,
        1.0,
        tol,
    )
}

/// Integrates `f` over the whole real line, split at zero.
pub fn integrate_infinite(mut f: impl FnMut(f64) -> f64, tol: f64) -> Result<f64> {
    let right = integrate_semi_infinite(&mut f, 0.0, tol / 2.0)?;
    let left = integrate_semi_infinite(|x| f(-x), 0.0, tol / 2.0)?;
    Ok(left + right)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule_is_exact_for_polynomials() {
        let g = GaussLegendre::new(5).unwrap();
        // ∫_{-1}^{1} x^8 dx = 2/9, degree 8 <= 2*5-1.
        assert!((g.integrate(|x| x.powi(8), -1.0, 1.0) - 2.0 / 9.0).abs() < 1e-15);
        let s: f64 = g.weights().iter().sum();
        assert!((s - 2.0).abs() < 1e-14);
        let one = GaussLegendre::new(1).unwrap();
        assert_eq!(one.nodes(), &[0.0]);
        assert_eq!(one.weights(), &[2.0]);
    }

    #[test]
    fn integrates() {
        assert!(
            (integrate(|x| x.exp(), 0.0, 1.0, 1e-13).unwrap() - (1f64.exp() - 1.0)).abs() < 1e-13
        );
        // Endpoint singularity: ∫0^1 1/√x = 2.
        assert!((integrate(|x| 1.0 / x.sqrt(), 0.0, 1.0, 1e-9).unwrap() - 2.0).abs() < 1e-7);
        let gauss = integrate_infinite(|x| (-x * x).exp(), 1e-12).unwrap();
        assert!((gauss - PI.sqrt()).abs() < 1e-10);
        let e = integrate_semi_infinite(|x| (-x).exp(), 0.0, 1e-12).unwrap();
        assert!((e - 1.0).abs() < 1e-10);
        assert!((integrate(|x| x, 1.0, 0.0, 1e-12).unwrap() + 0.5).abs() < 1e-14);
    }
}

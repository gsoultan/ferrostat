//! Scalar root finding.

use crate::error::{invalid, Result, StatError};

fn check_bracket(a: f64, b: f64, fa: f64, fb: f64) -> Result<()> {
    if !(a.is_finite() && b.is_finite()) || a >= b {
        return Err(invalid("root bracket needs finite a < b"));
    }
    if fa.is_nan() || fb.is_nan() {
        return Err(StatError::NaNInput);
    }
    if fa * fb > 0.0 {
        return Err(invalid("f(a) and f(b) must have opposite signs"));
    }
    Ok(())
}

/// Finds a root of `f` in `[a, b]` by bisection. `f(a)` and `f(b)` must have
/// opposite signs. Stops when the bracket is narrower than `tol`.
pub fn bisection(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> Result<f64> {
    let (mut a, mut b) = (a, b);
    let mut fa = f(a);
    let fb = f(b);
    check_bracket(a, b, fa, fb)?;
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    for _ in 0..2000 {
        let m = 0.5 * (a + b);
        if b - a <= tol.max(2.0 * f64::EPSILON * m.abs()) {
            return Ok(m);
        }
        let fm = f(m);
        if fm == 0.0 {
            return Ok(m);
        }
        if (fm < 0.0) == (fa < 0.0) {
            a = m;
            fa = fm;
        } else {
            b = m;
        }
    }
    Ok(0.5 * (a + b))
}

/// Finds a root of `f` in `[a, b]` with Brent's method, which combines
/// bisection, the secant method and inverse quadratic interpolation: it is
/// as safe as bisection and usually much faster.
///
/// ```
/// use ferrostat::numeric::brent;
/// let r = brent(|x| x * x - 2.0, 0.0, 2.0, 1e-14).unwrap();
/// assert!((r - 2f64.sqrt()).abs() < 1e-14);
/// ```
pub fn brent(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> Result<f64> {
    let (mut a, mut b) = (a, b);
    let mut fa = f(a);
    let mut fb = f(b);
    check_bracket(a, b, fa, fb)?;
    let mut c = b;
    let mut fc = fb;
    let mut d = b - a;
    let mut e = d;
    const MAX: usize = 1000;
    for _ in 0..MAX {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return Ok(b);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q);
            if a == c {
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {
                let qq = fa / fc;
                let r = fb / fc;
                p = s * (2.0 * xm * qq * (qq - r) - (b - a) * (r - 1.0));
                q = (qq - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        b += if d.abs() > tol1 { d } else { tol1.copysign(xm) };
        fb = f(b);
        if fb.is_nan() {
            return Err(StatError::NaNInput);
        }
    }
    Err(StatError::NoConvergence {
        algorithm: "Brent root finding",
        iterations: MAX,
    })
}

/// Newton–Raphson iteration from `x0`, using the derivative `df`.
///
/// Fast near a simple root but not globally safe; prefer [`brent`] when a
/// bracket is known.
pub fn newton_raphson(
    mut f: impl FnMut(f64) -> f64,
    mut df: impl FnMut(f64) -> f64,
    x0: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64> {
    let mut x = x0;
    for _ in 0..max_iter {
        let fx = f(x);
        let d = df(x);
        if fx.is_nan() || d.is_nan() {
            return Err(StatError::NaNInput);
        }
        if fx == 0.0 {
            return Ok(x);
        }
        if d == 0.0 {
            return Err(invalid("derivative is zero; Newton step undefined"));
        }
        let step = fx / d;
        x -= step;
        if step.abs() <= tol * x.abs().max(1.0) {
            return Ok(x);
        }
    }
    Err(StatError::NoConvergence {
        algorithm: "Newton-Raphson",
        iterations: max_iter,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_roots() {
        let f = |x: f64| x.cos() - x;
        let r = 0.739_085_133_215_160_6;
        assert!((bisection(f, 0.0, 1.0, 1e-14).unwrap() - r).abs() < 1e-13);
        assert!((brent(f, 0.0, 1.0, 1e-15).unwrap() - r).abs() < 1e-15);
        let n = newton_raphson(f, |x| -x.sin() - 1.0, 1.0, 1e-15, 50).unwrap();
        assert!((n - r).abs() < 1e-15);
    }

    #[test]
    fn rejects_bad_bracket() {
        assert!(brent(|x| x * x + 1.0, -1.0, 1.0, 1e-12).is_err());
        assert!(bisection(|x| x, 1.0, 0.0, 1e-12).is_err());
    }
}

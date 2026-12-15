//! Error-free transformations: the exact rounding error of a sum or a
//! product, recovered with ordinary `f64` operations. They are the building
//! blocks of the compensated sums and dot products that keep ferrostat's
//! results within a few ulps of the exact answer.

/// `a + b = s + e` exactly (Knuth's TwoSum, no ordering needed).
#[inline(always)]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bp = s - a;
    let e = (a - (s - bp)) + (b - bp);
    (s, e)
}

/// `a + b = s + e` exactly, for `|a| >= |b|` (or `a == 0`). The error is
/// dropped (set to 0) if it is not finite.
#[inline(always)]
pub(crate) fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    if e.is_finite() {
        (s, e)
    } else {
        (s, 0.0)
    }
}

/// `a × b = p + e` exactly (Dekker's TwoProduct, no FMA needed), provided
/// nothing overflows; otherwise `e = 0`.
#[inline(always)]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let (p, e) = two_prod_raw(a, b);
    if e.is_finite() {
        (p, e)
    } else {
        (p, 0.0)
    }
}

/// [`two_prod`] without the overflow guard: `e` is NaN or infinite when
/// `a`, `b` or a partial product is too large.
#[inline(always)]
fn two_prod_raw(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let p = a * b;
    let split = |v: f64| {
        let t = SPLIT * v;
        let hi = t - (t - v);
        (hi, v - hi)
    };
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, e)
}

/// `c − Σ aᵢ bᵢ` as accurately as if computed in twice the working
/// precision and then rounded (Ogita, Rump and Oishi's Dot2): every product
/// and every addition keeps its exact error term. Four independent lanes
/// keep the pipeline busy. The result is not finite if any partial product
/// overflows.
#[inline]
pub(crate) fn residual(c: f64, a: &[f64], b: &[f64]) -> f64 {
    const L: usize = 4;
    let n = a.len().min(b.len());
    let (ca, ra) = a[..n].as_chunks::<L>();
    let (cb, rb) = b[..n].as_chunks::<L>();
    let mut s = [c, 0.0, 0.0, 0.0];
    let mut err = [0.0; L];
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..L {
            let (p, ep) = two_prod_raw(x[l], -y[l]);
            let (t, es) = two_sum(s[l], p);
            s[l] = t;
            err[l] += ep + es;
        }
    }
    for (&x, &y) in ra.iter().zip(rb) {
        let (p, ep) = two_prod_raw(x, -y);
        let (t, es) = two_sum(s[0], p);
        s[0] = t;
        err[0] += ep + es;
    }
    // Merge the lanes, still keeping every rounding error.
    let mut total = s[0];
    let mut e = err.iter().sum::<f64>();
    for &v in &s[1..] {
        let (t, es) = two_sum(total, v);
        total = t;
        e += es;
    }
    total + e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_errors() {
        let (s, e) = two_sum(1e16, 1.0);
        assert_eq!((s, e), (1e16, 1.0));
        let (p, e) = two_prod(1.0 + f64::EPSILON, 1.0 + f64::EPSILON);
        assert_eq!(p, 1.0 + 2.0 * f64::EPSILON);
        assert_eq!(e, f64::EPSILON * f64::EPSILON);
        let a = [1e8 + 1.0, 1.0];
        let b = [1e8 - 1.0, 1.0];
        assert_eq!(residual(1e16, &a, &b), 0.0);
        let a = [3.0, 1e100, -1e100];
        let b = [1.0 / 3.0, 1.0, 1.0];
        // f64 1/3 is (1 − 2⁻⁵⁴)/3, so the exact residual is 2⁻⁵⁴, which a
        // plain dot product would round away to 0.
        assert_eq!(residual(1.0, &a, &b), 2f64.powi(-54));
    }
}

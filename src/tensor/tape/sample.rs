//! Random draws on the tape: Gamma samples with the implicit
//! reparameterization gradient and Poisson counts (mimir's `RandGamma` and
//! `RandPoisson`; PyTorch's `_standard_gamma` and `poisson`).

use super::{no_dual, Op, Tape, Var};
use crate::error::Result;
use crate::random::Rng;
use crate::special::stirling_mu;
use crate::tensor::Float;

/// The smallest normal value of `T`, the floor of every Gamma sample (as
/// PyTorch keeps them).
fn tiny<T: Float>() -> f64 {
    if std::mem::size_of::<T>() == 4 {
        f64::from(f32::MIN_POSITIVE)
    } else {
        f64::MIN_POSITIVE
    }
}

/// `dz/da` for a Gamma(a, 1) sample `z` with its quantile held fixed:
/// `−(∂P(a, z)/∂a) / p(z; a)`, `P` the regularized lower incomplete gamma
/// function.
///
/// `∂P/∂a = Σₙ tₙ (ln z − ψ(a + n + 1))` with `tₙ = z^{a+n} e^{−z} /
/// Γ(a + n + 1)`, the series of `P` differentiated term by term. The
/// terms peak at `n ≈ z − a` and fall off like a Gaussian of width `√z`
/// around it, so only `O(√z)` of them count: the sum runs outward from
/// the peak until the terms fall below `e^{−800}` of it (or 40 widths
/// away), each term relative to the peak so nothing overflows. The terms
/// change sign at the peak and largely cancel, so each factor is computed
/// to full relative precision; the result agrees with mpmath to about
/// 1e−13.
pub(crate) fn gamma_sample_grad(a: f64, z: f64) -> f64 {
    if !(a > 0.0 && z > 0.0) || !a.is_finite() || !z.is_finite() {
        return f64::NAN;
    }
    let peak = (z - a - 1.0).ceil().max(0.0);
    let width = 40.0 * (z + 1.0).sqrt() + 40.0;
    // Outward from the peak both ways, so rounding in the running log of
    // the terms grows only where the terms are small.
    let mut sum = 0.0;
    let (mut n, mut l) = (peak, 0.0f64);
    loop {
        sum += l.exp() * log_minus_digamma(a + n + 1.0, z);
        n += 1.0;
        l -= step(a + n, z);
        if l < -800.0 || n > peak + width {
            break;
        }
    }
    let (mut n, mut l) = (peak, 0.0f64);
    while n > 0.0 {
        // t_{n−1} = t_n (a + n) / z.
        l += step(a + n, z);
        n -= 1.0;
        if l < -800.0 || n < peak - width {
            break;
        }
        sum += l.exp() * log_minus_digamma(a + n + 1.0, z);
    }
    // t_peak / p(z; a) = z^{peak+1} Γ(a) / Γ(a + peak + 1).
    -log_ratio(a, peak + 1.0, z).exp() * sum
}

/// `ln(x / z)`, the fall in the log of the series' terms from one to the
/// next. Near the peak `x ≈ z`, where it is small: as `ln(1 + (x − z)/z)`
/// it keeps its relative precision, where `ln x − ln z` would lose about
/// 1e−15 a step to rounding.
fn step(x: f64, z: f64) -> f64 {
    ((x - z) / z).ln_1p()
}

/// `ln z − ψ(x)`. Near the peak of the series it is far below `ln z`, so
/// for large `x` it comes from `−ln(1 + (x − z)/z)` and the asymptotic
/// series of `ln x − ψ(x)` rather than from a difference of two values
/// near `ln z`.
fn log_minus_digamma(x: f64, z: f64) -> f64 {
    // ψ(x) = ψ(x + k) − Σ_{j<k} 1/(x + j) lifts x to 20 first.
    let (mut y, mut lift) = (x, 0.0);
    while y < 20.0 {
        lift += 1.0 / y;
        y += 1.0;
    }
    let inv = 1.0 / y;
    let i2 = inv * inv;
    // ln y − ψ(y) = 1/(2y) + Σ B₂ₖ/(2k y^{2k}); the first left out is below
    // 1e−17 from y = 20.
    let tail = 0.5 * inv
        + i2 * (1.0 / 12.0
            - i2 * (1.0 / 120.0 - i2 * (1.0 / 252.0 - i2 * (1.0 / 240.0 - i2 * (1.0 / 132.0)))));
    lift + tail - step(y, z)
}

/// `ln(z^m Γ(x) / Γ(x + m))` for a whole number `m ≥ 0`, without the
/// cancellation of subtracting two large log-gammas: the factors below 10
/// one by one, the rest from Stirling's series with the large parts
/// folded into `ln1p`s.
fn log_ratio(x: f64, m: f64, z: f64) -> f64 {
    let lz = z.ln();
    let (mut x, mut m, mut acc) = (x, m, 0.0);
    while x < 10.0 && m > 0.0 {
        acc += lz - x.ln();
        x += 1.0;
        m -= 1.0;
    }
    if m <= 0.0 {
        return acc;
    }
    // ln Γ(x + m) − ln Γ(x) = (x − ½) ln(1 + m/x) + m ln(x + m) − m
    // + μ(x + m) − μ(x); with m ln z subtracted, m ln((x + m)/z).
    acc - (x - 0.5) * (m / x).ln_1p() - m * ((x + m - z) / z).ln_1p() + m
        - (stirling_mu(x + m) - stirling_mu(x))
}

impl<T: Float> Tape<T> {
    /// A Gamma(α, 1) sample for each element α of `alpha`, determined by
    /// `seed` (PyTorch's `_standard_gamma`; divide by β for Gamma(α, β)).
    /// α ≤ 0 or NaN gives NaN, and samples never fall below `T`'s
    /// smallest normal value. The gradient with respect to `alpha` is the
    /// implicit reparameterization gradient: the derivative of the sample
    /// with its quantile held fixed.
    pub fn rand_gamma(&mut self, alpha: Var, seed: u64) -> Result<Var> {
        no_dual::<T>()?;
        let s = self.shape_of(alpha)?;
        let mut out = self.take_dirty(s.numel())?;
        let mut rng = Rng::seed_from_u64(seed);
        let floor = tiny::<T>();
        for (o, &a) in out.iter_mut().zip(self.data(alpha.0)) {
            let a = a.to_f64();
            *o = match rng.standard_gamma(a) {
                Ok(z) => T::from_f64(z.max(floor)),
                Err(_) => T::from_f64(f64::NAN),
            };
        }
        let ng = self.nodes[alpha.0].needs_grad;
        Ok(self.push(s, out, Op::Gamma(alpha.0), ng))
    }

    /// A Poisson(λ) count for each element λ of `rate`, determined by
    /// `seed` (PyTorch's `poisson`), held as a value. A negative or NaN
    /// rate gives NaN. No gradient.
    pub fn rand_poisson(&mut self, rate: Var, seed: u64) -> Result<Var> {
        no_dual::<T>()?;
        let s = self.shape_of(rate)?;
        let mut out = self.take_dirty(s.numel())?;
        let mut rng = Rng::seed_from_u64(seed);
        for (o, &r) in out.iter_mut().zip(self.data(rate.0)) {
            let r = r.to_f64();
            *o = if r >= 0.0 && r.is_finite() {
                T::from_f64(crate::distributions::poisson::sample_poisson(&mut rng, r) as f64)
            } else {
                T::from_f64(f64::NAN)
            };
        }
        Ok(self.push(s, out, Op::Leaf, false))
    }

    pub(super) fn back_gamma(&mut self, alpha: usize, i: usize, dy: &[T]) -> Result<()> {
        let mut g = self.take_dirty(dy.len())?;
        let (a, z) = (self.data(alpha), self.data(i));
        for (((o, &d), &a), &z) in g.iter_mut().zip(dy).zip(a).zip(z) {
            *o = d * T::from_f64(gamma_sample_grad(a.to_f64(), z.to_f64()));
        }
        self.acc(alpha, g);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::gamma_sample_grad;

    #[test]
    fn gamma_gradient_matches_mpmath() {
        // (a, z, dz/da): z at quantiles 0.001, 0.2, 0.5, 0.9, 0.999, and
        // −∂P/∂a / p from mpmath at 40 digits.
        let cases = [
            (0.01, 5.660738147062265e-301, 3.91034549044891e-296),
            (0.01, 7.175838109858072e-71, 1.1549650403672892e-66),
            (0.01, 4.465535018910562e-31, 3.0956367409140147e-27),
            (0.01, 1.5035936230702928e-05, 0.015854423025492437),
            (0.01, 1.509084147694745, 68.47757838208246),
            (0.3, 6.972699096783344e-11, 5.39622824958808e-09),
            (0.3, 0.0032703395246849493, 0.060714953827915204),
            (0.3, 0.07313113586695198, 0.6420641624455681),
            (0.3, 0.8848107733602443, 2.5959876109725544),
            (0.3, 4.618936042791333, 4.602218344008005),
            (1.0, 0.001000500333583534, 0.007337627171776672),
            (1.0, 0.22314355131420974, 0.49479062486992625),
            (1.0, 0.6931471805599455, 0.9680448304420446),
            (1.0, std::f64::consts::LN_10, 1.7351460060823989),
            (1.0, 6.907755278982137, 2.6380153921634695),
            (2.5, 0.1051063013146096, 0.1458062047379306),
            (2.5, 1.1712671529205605, 0.7125920281197198),
            (2.5, 2.175730095547763, 0.9959193767730196),
            (2.5, 4.618178449890562, 1.4299107264993556),
            (2.5, 10.257502826216436, 1.9898166637616552),
            (10.0, 2.96052037274376, 0.5200632528848211),
            (10.0, 7.289219608535261, 0.8644550235870082),
            (10.0, 9.668714614714128, 0.9997879018331381),
            (10.0, 14.205990292152816, 1.2056909837031644),
            (10.0, 22.65737330906293, 1.4882665835886542),
            (150.0, 114.98171758902238, 0.873920438913156),
            (150.0, 139.6071538546478, 0.965600370198991),
            (150.0, 149.66679867460903, 0.9999991178077976),
            (150.0, 165.8942598622696, 1.052371228460981),
            (150.0, 190.71262426020576, 1.1261152732333295),
            (10000.0, 9693.824385823726, 0.9845489519341956),
            (10000.0, 9915.742124149649, 0.9957918201690608),
            (10000.0, 9999.666668642047, 0.9999999998024547),
            (10000.0, 10128.367373674177, 1.0064078532341088),
            (10000.0, 10311.875224539537, 1.015451056076737),
        ];
        for (a, z, want) in cases {
            let got = gamma_sample_grad(a, z);
            assert!(
                (got - want).abs() <= 2e-13 * want.abs(),
                "a = {a}, z = {z}: {got} vs {want}"
            );
        }
        assert!(gamma_sample_grad(0.0, 1.0).is_nan());
        assert!(gamma_sample_grad(1.0, f64::NAN).is_nan());
    }
}

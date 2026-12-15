//! The Shapiro–Wilk test for normality.

use super::{clamp_p, norm_sf, sort, Scratch, StackScratch, Workspace};
use crate::descriptive::kernels::mean_and_ssd;
use crate::distributions::normal::std_normal_ppf;
use crate::error::{check_data, invalid, Result, StatError};

/// The result of a Shapiro–Wilk test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shapiro {
    /// The W statistic, in `(0, 1]`; values near 1 are consistent with
    /// normality.
    pub statistic: f64,
    /// The p-value for `H₀: the data come from a normal distribution`.
    pub p_value: f64,
}

/// Shapiro–Wilk test of `H₀: data come from a normal distribution`
/// (SciPy's `shapiro`).
///
/// Follows SciPy 1.18, which uses Royston's (1992) approximations for the
/// coefficients and for the distribution of `W` with exact normal
/// quantiles. Needs at least 3 values, not all equal. Royston's p-value
/// approximation is validated for `n <= 5000`; larger samples still give
/// a result, as in SciPy.
///
/// Scratch: `n + n/2` values (the sorted data and half the normal scores);
/// up to 512 values live on the stack, see [`shapiro_with`].
///
/// ```
/// use ferrostat::hypothesis::shapiro;
///
/// let data = [148.0, 154.0, 158.0, 160.0, 161.0, 162.0, 166.0, 170.0, 182.0, 195.0, 236.0];
/// let r = shapiro(&data).unwrap();
/// assert!((r.statistic - 0.7888146948814392).abs() < 1e-6);
/// assert!(r.p_value < 0.01);
/// ```
pub fn shapiro(data: &[f64]) -> Result<Shapiro> {
    swilk(data, &mut StackScratch::new())
}

/// [`shapiro`] using `ws` for scratch.
pub fn shapiro_with(data: &[f64], ws: &mut Workspace) -> Result<Shapiro> {
    swilk(data, ws)
}

fn swilk(data: &[f64], scratch: &mut impl Scratch) -> Result<Shapiro> {
    check_data(data)?;
    let n = data.len();
    if n < 3 {
        return Err(StatError::NotEnoughData { needed: 3, got: n });
    }
    if data.iter().any(|x| x.is_infinite()) {
        return Err(invalid("data must be finite"));
    }
    let half = n / 2;
    let buf = scratch.slice(n + half);
    let (y, m) = buf.split_at_mut(n);
    y.copy_from_slice(data);
    sort(y);
    let (_, ss) = mean_and_ssd(y)?;
    if !(ss > 0.0) {
        return Err(invalid("data must not be constant"));
    }
    // Pairs (y[i], y[n−1−i]) for i < n/2 carry weights −k_i and +k_i.
    let spread = |i: usize| -> f64 {
        y.get(n - 1 - i).copied().unwrap_or(0.0) - y.get(i).copied().unwrap_or(0.0)
    };
    if n == 3 {
        let num = std::f64::consts::FRAC_1_SQRT_2 * spread(0);
        let w = (num * num / ss).clamp(0.75, 1.0);
        let p = 1.0 - 6.0 / std::f64::consts::PI * w.sqrt().acos();
        return Ok(Shapiro {
            statistic: w,
            p_value: p.clamp(0.0, 1.0),
        });
    }
    // Expected normal order statistics (Blom scores) m_i = Φ⁻¹((i − 3/8)/(n + 1/4))
    // for the lower half; the upper half is their negation.
    let an = n as f64;
    let mut half_mtm = 0.0;
    for (i, mi) in m.iter_mut().enumerate() {
        let v = std_normal_ppf((i as f64 + 1.0 - 0.375) / (an + 0.25));
        *mi = v;
        half_mtm += v * v;
    }
    let mtm = 2.0 * half_mtm;
    let u = 1.0 / an.sqrt();
    // |m| of the largest and second-largest scores.
    let mn = -m.first().copied().unwrap_or(0.0);
    let mnm1 = -m.get(1).copied().unwrap_or(0.0);
    let cn = mn / mtm.sqrt();
    let cnm1 = mnm1 / mtm.sqrt();
    let w_an = cn
        + poly(
            &[0.0, 0.221157, -0.147981, -2.071190, 4.434685, -2.706056],
            u,
        );
    let w_anm1 = cnm1
        + poly(
            &[0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633],
            u,
        );
    let phi = if n <= 5 {
        (mtm - 2.0 * mn * mn) / (1.0 - 2.0 * w_an * w_an)
    } else {
        (mtm - 2.0 * mn * mn - 2.0 * mnm1 * mnm1)
            / (1.0 - 2.0 * w_an * w_an - 2.0 * w_anm1 * w_anm1)
    };
    let inv_sqrt_phi = 1.0 / phi.sqrt();
    let mut num = 0.0;
    for (i, &mi) in m.iter().enumerate() {
        let k = match i {
            0 => w_an,
            1 if n > 5 => w_anm1,
            _ => -mi * inv_sqrt_phi,
        };
        num += k * spread(i);
    }
    let w = num * num / ss;

    let (g_w, mu, sigma) = if n <= 11 {
        let gamma = poly(&[-2.273, 0.459], an);
        (
            -(gamma - (1.0 - w).ln()).ln(),
            poly(&[0.5440, -0.39978, 0.025054, -0.0006714], an),
            poly(&[1.3822, -0.77857, 0.062767, -0.0020322], an).exp(),
        )
    } else {
        let ln_n = an.ln();
        (
            (1.0 - w).ln(),
            poly(&[-1.5861, -0.31082, -0.083751, 0.0038915], ln_n),
            poly(&[-0.4803, -0.082676, 0.0030302], ln_n).exp(),
        )
    };
    let z = (g_w - mu) / sigma;
    Ok(Shapiro {
        statistic: w,
        p_value: clamp_p(norm_sf(z)),
    })
}

/// Polynomial `c[0] + c[1]·x + … + c[k−1]·x^{k−1}`.
fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &v| acc * x + v)
}

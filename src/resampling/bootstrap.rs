//! Bootstrap confidence intervals and the jackknife.

use super::parallel::{fill_blocks, Parallel, PARALLEL_MIN_WORK};
use super::{grow, leave_one_out, nan_statistic, Workspace};
use crate::descriptive::{quantiles_in_place, QuantileMethod};
use crate::error::{check_data, check_same_len, invalid, Result, StatError};
use crate::random::Rng;
use crate::special::{erfc, erfc_inv};
use crate::Alternative;

/// How a bootstrap confidence interval is built from the bootstrap
/// distribution (SciPy's `method=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CiMethod {
    /// Percentiles of the bootstrap distribution (`"percentile"`).
    Percentile,
    /// The basic, or reverse percentile, interval: `2θ̂ − q` (`"basic"`).
    Basic,
    /// Bias-corrected and accelerated percentiles (`"BCa"`, Efron 1987).
    /// The bias correction comes from the bootstrap distribution and the
    /// acceleration from a jackknife of the statistic.
    #[default]
    BCa,
}

/// Settings for the bootstrap functions. The default matches SciPy's:
/// 9999 resamples, a 95 % two-sided BCa interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapConfig {
    /// Number of bootstrap resamples (at least 2).
    pub n_resamples: usize,
    /// Confidence level, strictly between 0 and 1.
    pub confidence_level: f64,
    /// How the interval is built.
    pub method: CiMethod,
    /// [`Alternative::Less`] gives an interval `(−∞, high]`,
    /// [`Alternative::Greater`] gives `[low, ∞)`.
    pub alternative: Alternative,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            n_resamples: 9999,
            confidence_level: 0.95,
            method: CiMethod::BCa,
            alternative: Alternative::TwoSided,
        }
    }
}

/// A bootstrap confidence interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapResult {
    /// The statistic on the original data.
    pub estimate: f64,
    /// Lower end of the interval (`−∞` for [`Alternative::Less`]).
    pub low: f64,
    /// Upper end of the interval (`∞` for [`Alternative::Greater`]).
    pub high: f64,
    /// Standard deviation of the bootstrap distribution (`ddof = 1`).
    pub standard_error: f64,
}

/// The jackknife estimate of a statistic's bias and standard error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JackknifeResult {
    /// The statistic on the full data.
    pub estimate: f64,
    /// Jackknife bias estimate, `(n − 1)(θ̄₍.₎ − θ̂)`. The bias-corrected
    /// estimate is `estimate − bias`.
    pub bias: f64,
    /// Jackknife standard error, `√((n − 1)/n · Σ(θ̂₍ᵢ₎ − θ̄₍.₎)²)`.
    pub standard_error: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Design {
    One,
    Independent,
    Paired,
}

/// A bootstrap confidence interval for a statistic of one sample.
///
/// `statistic` receives each resample as a scratch slice it may reorder.
/// Like `scipy.stats.bootstrap(data, statistic, method=...)`. Results
/// depend only on the seed of `rng` (see the [module docs](super)).
///
/// If every bootstrap value equals the estimate the BCa interval is
/// undefined, and `low` and `high` are NaN, as in SciPy.
///
/// ```
/// use ferrostat::descriptive::{quantile_in_place, QuantileMethod};
/// use ferrostat::random::Rng;
/// use ferrostat::resampling::{bootstrap, BootstrapConfig, CiMethod, Workspace};
///
/// let data = [3.1, 2.4, 5.9, 4.4, 3.8, 2.9, 6.1, 4.0, 3.5, 4.7, 5.2, 3.3];
/// let median = |s: &mut [f64]| quantile_in_place(s, 0.5, QuantileMethod::Linear).unwrap_or(f64::NAN);
/// let config = BootstrapConfig { method: CiMethod::Percentile, ..Default::default() };
/// let mut ws = Workspace::new();
/// let ci = bootstrap(&data, median, &config, &mut Rng::seed_from_u64(1), &mut ws).unwrap();
/// assert!(ci.low <= ci.estimate && ci.estimate <= ci.high);
/// assert_eq!(ws.distribution().len(), 9999);
/// ```
pub fn bootstrap<F>(
    data: &[f64],
    mut statistic: F,
    config: &BootstrapConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
) -> Result<BootstrapResult>
where
    F: FnMut(&mut [f64]) -> f64,
{
    run(
        data,
        &[],
        Design::One,
        |a, _| statistic(a),
        config,
        rng,
        ws,
        None,
    )
}

/// A bootstrap confidence interval for a statistic of two independent
/// samples, each resampled on its own (SciPy's default for several
/// samples, `paired=False`).
///
/// ```
/// use ferrostat::descriptive::mean;
/// use ferrostat::random::Rng;
/// use ferrostat::resampling::{bootstrap_two_sample, BootstrapConfig, Workspace};
///
/// let a = [5.1, 4.8, 6.0, 5.5, 5.9, 6.3, 5.0];
/// let b = [4.2, 4.0, 4.9, 3.8, 4.4, 4.6];
/// let diff = |x: &mut [f64], y: &mut [f64]| mean(x).unwrap_or(f64::NAN) - mean(y).unwrap_or(f64::NAN);
/// let mut ws = Workspace::new();
/// let ci = bootstrap_two_sample(&a, &b, diff, &BootstrapConfig::default(), &mut Rng::seed_from_u64(3), &mut ws).unwrap();
/// assert!(ci.low > 0.0); // the means differ
/// ```
pub fn bootstrap_two_sample<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &BootstrapConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
) -> Result<BootstrapResult>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    run(x, y, Design::Independent, statistic, config, rng, ws, None)
}

/// A bootstrap confidence interval for a statistic of paired samples:
/// pairs `(x[i], y[i])` are resampled together (SciPy's `paired=True`).
/// Use it for a correlation, or a statistic of paired differences.
pub fn bootstrap_paired<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &BootstrapConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
) -> Result<BootstrapResult>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    run(x, y, Design::Paired, statistic, config, rng, ws, None)
}

/// The jackknife: the statistic on each leave-one-out subsample, giving
/// estimates of its bias and standard error. The leave-one-out values are
/// kept in [`Workspace::jackknife_values`].
///
/// ```
/// use ferrostat::descriptive::mean;
/// use ferrostat::resampling::{jackknife, Workspace};
///
/// let data = [1.0, 2.0, 3.0, 4.0, 10.0];
/// let mut ws = Workspace::new();
/// let j = jackknife(&data, |s| mean(s).unwrap_or(f64::NAN), &mut ws).unwrap();
/// assert!(j.bias.abs() < 1e-12); // the mean is unbiased
/// ```
pub fn jackknife<F>(data: &[f64], mut statistic: F, ws: &mut Workspace) -> Result<JackknifeResult>
where
    F: FnMut(&mut [f64]) -> f64,
{
    check_data(data)?;
    let n = data.len();
    if n < 2 {
        return Err(StatError::NotEnoughData { needed: 2, got: n });
    }
    grow(&mut ws.a, n);
    grow(&mut ws.jack, n);
    ws.jack_len = 0;
    let a = ws.a.get_mut(..n).ok_or(StatError::EmptyInput)?;
    a.copy_from_slice(data);
    let estimate = statistic(a);
    if estimate.is_nan() {
        return Err(nan_statistic());
    }
    let jack = ws.jack.get_mut(..n).ok_or(StatError::EmptyInput)?;
    let sub = a.get_mut(..n - 1).ok_or(StatError::EmptyInput)?;
    for (i, slot) in jack.iter_mut().enumerate() {
        leave_one_out(data, i, sub);
        let v = statistic(sub);
        if v.is_nan() {
            return Err(nan_statistic());
        }
        *slot = v;
    }
    ws.jack_len = n;
    let nf = n as f64;
    let mean = jack.iter().sum::<f64>() / nf;
    let ss: f64 = jack.iter().map(|v| (v - mean) * (v - mean)).sum();
    Ok(JackknifeResult {
        estimate,
        bias: (nf - 1.0) * (mean - estimate),
        standard_error: ((nf - 1.0) / nf * ss).sqrt(),
    })
}

fn check_config(config: &BootstrapConfig) -> Result<()> {
    if config.n_resamples < 2 {
        return Err(invalid("bootstrap needs n_resamples >= 2"));
    }
    if !(config.confidence_level > 0.0 && config.confidence_level < 1.0) {
        return Err(invalid("confidence_level must be in (0, 1)"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run<F>(
    x: &[f64],
    y: &[f64],
    design: Design,
    mut stat: F,
    config: &BootstrapConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    exec: Option<&dyn ParFill>,
) -> Result<BootstrapResult>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    check_config(config)?;
    check_data(x)?;
    let y = match design {
        Design::One => &[][..],
        Design::Independent => {
            check_data(y)?;
            y
        }
        Design::Paired => {
            check_data(y)?;
            check_same_len(x, y)?;
            y
        }
    };
    let (nx, ny) = (x.len(), y.len());
    if config.method == CiMethod::BCa {
        let smallest = if design == Design::Independent {
            nx.min(ny)
        } else {
            nx
        };
        if smallest < 2 {
            return Err(StatError::NotEnoughData {
                needed: 2,
                got: smallest,
            });
        }
    }
    let n_res = config.n_resamples;
    grow(&mut ws.a, nx);
    grow(&mut ws.b, ny);
    grow(&mut ws.dist, n_res);
    ws.dist_len = 0;
    ws.jack_len = 0;

    let Workspace {
        a,
        b,
        dist,
        jack,
        par,
        ..
    } = ws;
    let a = a.get_mut(..nx).ok_or(StatError::EmptyInput)?;
    let b = b.get_mut(..ny).ok_or(StatError::EmptyInput)?;
    let dist = dist.get_mut(..n_res).ok_or(StatError::EmptyInput)?;

    a.copy_from_slice(x);
    b.copy_from_slice(y);
    let estimate = stat(a, b);
    if estimate.is_nan() {
        return Err(nan_statistic());
    }

    let key = rng.next_u64();
    match exec {
        Some(exec) => exec.fill(design, x, y, key, dist, par)?,
        None => boot_block(design, x, y, key, 0, dist, a, b, &mut stat)?,
    }

    let standard_error = std_dev_ddof1(dist);
    let alpha = match config.alternative {
        Alternative::TwoSided => (1.0 - config.confidence_level) / 2.0,
        _ => 1.0 - config.confidence_level,
    };
    let (p_lo, p_hi) = match config.method {
        CiMethod::BCa => {
            let jack_len = match design {
                Design::Independent => nx + ny,
                _ => nx,
            };
            grow(jack, jack_len);
            let jack = jack.get_mut(..jack_len).ok_or(StatError::EmptyInput)?;
            bca_levels(x, y, design, &mut stat, a, b, jack, dist, estimate, alpha)
        }
        _ => (alpha, 1.0 - alpha),
    };

    let (mut low, mut high) = if p_lo.is_nan() || p_hi.is_nan() {
        (f64::NAN, f64::NAN)
    } else {
        let mut q = [0.0; 2];
        quantiles_in_place(dist, &[p_lo, p_hi], QuantileMethod::Linear, &mut q)?;
        (q[0], q[1])
    };
    if config.method == CiMethod::Basic {
        (low, high) = (2.0 * estimate - high, 2.0 * estimate - low);
    }
    match config.alternative {
        Alternative::Less => low = f64::NEG_INFINITY,
        Alternative::Greater => high = f64::INFINITY,
        Alternative::TwoSided => {}
    }
    ws.dist_len = n_res;
    if config.method == CiMethod::BCa {
        ws.jack_len = match design {
            Design::Independent => nx + ny,
            _ => nx,
        };
    }
    Ok(BootstrapResult {
        estimate,
        low,
        high,
        standard_error,
    })
}

/// Bootstrap values for resamples `start..start + out.len()`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn boot_block<F>(
    design: Design,
    x: &[f64],
    y: &[f64],
    key: u64,
    start: usize,
    out: &mut [f64],
    a: &mut [f64],
    b: &mut [f64],
    stat: &mut F,
) -> Result<()>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    for (i, slot) in out.iter_mut().enumerate() {
        let mut r = Rng::stream(key, (start + i) as u64);
        draw(design, x, y, a, b, &mut r);
        let v = stat(a, b);
        if v.is_nan() {
            return Err(nan_statistic());
        }
        *slot = v;
    }
    Ok(())
}

/// Fills the bootstrap distribution in parallel.
trait ParFill {
    fn fill(
        &self,
        design: Design,
        x: &[f64],
        y: &[f64],
        key: u64,
        dist: &mut [f64],
        slots: &mut Vec<std::sync::Mutex<super::parallel::Slot>>,
    ) -> Result<()>;
}

struct ParBoot<'a, F> {
    exec: &'a dyn Parallel,
    stat: &'a F,
}

impl<F> ParFill for ParBoot<'_, F>
where
    F: Fn(&mut [f64], &mut [f64]) -> f64 + Sync,
{
    fn fill(
        &self,
        design: Design,
        x: &[f64],
        y: &[f64],
        key: u64,
        dist: &mut [f64],
        slots: &mut Vec<std::sync::Mutex<super::parallel::Slot>>,
    ) -> Result<()> {
        let (nx, ny) = (x.len(), y.len());
        let kernel = |start: usize, out: &mut [f64], scratch: &mut [f64]| {
            let (a, b) = scratch.split_at_mut(nx);
            let b = b.get_mut(..ny).ok_or(StatError::EmptyInput)?;
            boot_block(design, x, y, key, start, out, a, b, &mut |p, q| {
                (self.stat)(p, q)
            })
        };
        fill_blocks(self.exec, slots, nx + ny, dist, &kernel)
    }
}

/// Whether a job is big enough to spread over threads.
fn worth_parallel(exec: &dyn Parallel, n_resamples: usize, n: usize) -> bool {
    exec.max_threads() > 1 && n_resamples.saturating_mul(n) >= PARALLEL_MIN_WORK
}

#[allow(clippy::too_many_arguments)]
fn run_par<F>(
    x: &[f64],
    y: &[f64],
    design: Design,
    statistic: &F,
    config: &BootstrapConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    exec: &dyn Parallel,
) -> Result<BootstrapResult>
where
    F: Fn(&mut [f64], &mut [f64]) -> f64 + Sync,
{
    let size = x.len() + if design == Design::One { 0 } else { y.len() };
    let par = ParBoot {
        exec,
        stat: statistic,
    };
    let fill: Option<&dyn ParFill> = if worth_parallel(exec, config.n_resamples, size) {
        Some(&par)
    } else {
        None
    };
    run(x, y, design, |a, b| statistic(a, b), config, rng, ws, fill)
}

/// [`bootstrap`] with the resamples spread over the threads of `exec`.
///
/// The result is bit-identical to [`bootstrap`] with the same seed, for any
/// thread count: resample `i` always draws from its own stream. Jobs below
/// [`PARALLEL_MIN_WORK`] drawn values run on the calling thread. After the
/// first call of a given size and thread count, calls never allocate.
///
/// ```
/// use ferrostat::random::Rng;
/// use ferrostat::resampling::{bootstrap, bootstrap_par, BootstrapConfig, Serial, Workspace};
///
/// let data: Vec<f64> = (0..50).map(|i| (i as f64).sqrt()).collect();
/// let mean = |s: &mut [f64]| s.iter().sum::<f64>() / s.len() as f64;
/// let cfg = BootstrapConfig::default();
/// let mut ws = Workspace::new();
/// let par = bootstrap_par(&data, mean, &cfg, &mut Rng::seed_from_u64(1), &mut ws, &Serial).unwrap();
/// let one = bootstrap(&data, mean, &cfg, &mut Rng::seed_from_u64(1), &mut ws).unwrap();
/// assert_eq!(par, one);
/// ```
pub fn bootstrap_par<F>(
    data: &[f64],
    statistic: F,
    config: &BootstrapConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    exec: &dyn Parallel,
) -> Result<BootstrapResult>
where
    F: Fn(&mut [f64]) -> f64 + Sync,
{
    let stat = |a: &mut [f64], _: &mut [f64]| statistic(a);
    run_par(data, &[], Design::One, &stat, config, rng, ws, exec)
}

/// [`bootstrap_two_sample`] on several threads; see [`bootstrap_par`].
pub fn bootstrap_two_sample_par<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &BootstrapConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    exec: &dyn Parallel,
) -> Result<BootstrapResult>
where
    F: Fn(&mut [f64], &mut [f64]) -> f64 + Sync,
{
    run_par(x, y, Design::Independent, &statistic, config, rng, ws, exec)
}

/// [`bootstrap_paired`] on several threads; see [`bootstrap_par`].
pub fn bootstrap_paired_par<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &BootstrapConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    exec: &dyn Parallel,
) -> Result<BootstrapResult>
where
    F: Fn(&mut [f64], &mut [f64]) -> f64 + Sync,
{
    run_par(x, y, Design::Paired, &statistic, config, rng, ws, exec)
}

/// Fills the resample buffers from `x` (and `y`) with replacement.
#[inline]
fn draw(design: Design, x: &[f64], y: &[f64], a: &mut [f64], b: &mut [f64], r: &mut Rng) {
    match design {
        Design::One => fill(x, a, r),
        Design::Independent => {
            fill(x, a, r);
            fill(y, b, r);
        }
        Design::Paired => {
            let n = x.len() as u64;
            for (ai, bi) in a.iter_mut().zip(b.iter_mut()) {
                let j = r.below_unchecked(n) as usize;
                *ai = x.get(j).copied().unwrap_or(0.0);
                *bi = y.get(j).copied().unwrap_or(0.0);
            }
        }
    }
}

#[inline]
fn fill(src: &[f64], dst: &mut [f64], r: &mut Rng) {
    let n = src.len() as u64;
    for d in dst {
        *d = src
            .get(r.below_unchecked(n) as usize)
            .copied()
            .unwrap_or(0.0);
    }
}

fn std_dev_ddof1(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let ss: f64 = v.iter().map(|x| (x - mean) * (x - mean)).sum();
    (ss / (n - 1.0)).sqrt()
}

/// Standard normal CDF.
#[inline]
pub(super) fn ndtr(x: f64) -> f64 {
    0.5 * erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Standard normal quantile; `±∞` at 0 and 1, NaN outside `[0, 1]`.
pub(super) fn ndtri(p: f64) -> f64 {
    if p <= 0.0 {
        return if p == 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        };
    }
    if p >= 1.0 {
        return if p == 1.0 { f64::INFINITY } else { f64::NAN };
    }
    erfc_inv(2.0 * p).map_or(f64::NAN, |z| -std::f64::consts::SQRT_2 * z)
}

/// The BCa percentile levels `(α₁, α₂)`, following SciPy's `_bca_interval`.
#[allow(clippy::too_many_arguments)]
fn bca_levels<F>(
    x: &[f64],
    y: &[f64],
    design: Design,
    stat: &mut F,
    a: &mut [f64],
    b: &mut [f64],
    jack: &mut [f64],
    dist: &[f64],
    estimate: f64,
    alpha: f64,
) -> (f64, f64)
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    // Bias correction: where the estimate falls in the bootstrap
    // distribution, counting ties as half (SciPy's `_percentile_of_score`).
    let (mut below, mut at_or_below) = (0usize, 0usize);
    for &v in dist {
        below += usize::from(v < estimate);
        at_or_below += usize::from(v <= estimate);
    }
    let z0 = ndtri((below + at_or_below) as f64 / (2 * dist.len()) as f64);

    // Acceleration from the jackknife, summed over the samples.
    let (nx, ny) = (x.len(), y.len());
    let (jx, jy) = jack.split_at_mut(nx.min(jack.len()));
    match design {
        Design::One => {
            let sub = a.get_mut(..nx - 1).unwrap_or(&mut []);
            for (i, slot) in jx.iter_mut().enumerate() {
                leave_one_out(x, i, sub);
                *slot = stat(sub, &mut []);
            }
        }
        Design::Paired => {
            let sa = a.get_mut(..nx - 1).unwrap_or(&mut []);
            let sb = b.get_mut(..nx - 1).unwrap_or(&mut []);
            for (i, slot) in jx.iter_mut().enumerate() {
                leave_one_out(x, i, sa);
                leave_one_out(y, i, sb);
                *slot = stat(sa, sb);
            }
        }
        Design::Independent => {
            {
                let sub = a.get_mut(..nx - 1).unwrap_or(&mut []);
                for (i, slot) in jx.iter_mut().enumerate() {
                    leave_one_out(x, i, sub);
                    b.copy_from_slice(y);
                    *slot = stat(sub, b);
                }
            }
            let sub = b.get_mut(..ny - 1).unwrap_or(&mut []);
            for (i, slot) in jy.iter_mut().enumerate() {
                leave_one_out(y, i, sub);
                a.copy_from_slice(x);
                *slot = stat(a, sub);
            }
        }
    }
    let (mut num, mut den) = (0.0, 0.0);
    for group in [&*jx, &*jy] {
        if group.is_empty() {
            continue;
        }
        let n = group.len() as f64;
        let mean = group.iter().sum::<f64>() / n;
        let (mut s2, mut s3) = (0.0, 0.0);
        for &v in group {
            let u = (n - 1.0) * (mean - v);
            s2 += u * u;
            s3 += u * u * u;
        }
        num += s3 / (n * n * n);
        den += s2 / (n * n);
    }
    let accel = num / (6.0 * den.powf(1.5));

    let z_alpha = ndtri(alpha);
    let level = |z: f64| {
        let t = z0 + z;
        ndtr(z0 + t / (1.0 - accel * t))
    };
    (level(z_alpha), level(-z_alpha))
}

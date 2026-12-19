//! Holt–Winters exponential smoothing.

use super::{check_series, default_holdout, scale};
use crate::error::{Result, StatError};
use crate::ml::try_vec;

/// Exponential smoothing with a damped additive trend and an optional
/// additive season (ETS(A,Ad,A) in error-correction form), as mimir's
/// `Smooth` fits it:
///
/// - level `ℓₜ = α(yₜ − sₜ₋ₘ) + (1 − α)(ℓₜ₋₁ + φbₜ₋₁)`
/// - trend `bₜ = β(ℓₜ − ℓₜ₋₁) + (1 − β)φbₜ₋₁`
/// - season `sₜ = γ(yₜ − ℓₜ) + (1 − γ)sₜ₋ₘ`
///
/// `α ∈ [0.01, 0.99]`, `β ∈ [0, 0.5]`, `γ ∈ [0, 0.99]` and `φ ∈ [0.8, 1]`
/// minimize the squared one-step errors of the steps before the hold-out,
/// by a coordinate pattern search: mimir's coarse-to-fine search, then
/// carried on to steps of `1e-7` until no coordinate improves. The
/// state starts from the first one or two seasons (the first value
/// without a season).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoltWinters {
    season: usize,
    holdout: usize,
    fixed: Option<[f64; 4]>,
}

impl Default for HoltWinters {
    fn default() -> Self {
        Self::new()
    }
}

/// The smoothing state.
struct State<'a> {
    season: usize,
    p: [f64; 4],
    level: f64,
    trend: f64,
    seasonal: &'a mut [f64],
}

impl State<'_> {
    fn init(&mut self, z: &[f64]) {
        let s = self.season;
        if s == 0 {
            self.level = z[0];
            self.trend = 0.0;
            return;
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let first = mean(&z[..s]);
        self.level = first;
        self.trend = if z.len() > s {
            (mean(&z[s..(2 * s).min(z.len())]) - first) / s as f64
        } else {
            0.0
        };
        for (o, v) in self.seasonal.iter_mut().zip(&z[..s]) {
            *o = v - first;
        }
    }

    #[inline]
    fn next(&self, t: usize) -> f64 {
        let mut v = self.level + self.p[3] * self.trend;
        if self.season > 0 {
            v += self.seasonal[t % self.season];
        }
        v
    }

    #[inline]
    fn update(&mut self, t: usize, v: f64) {
        let [alpha, beta, gamma, phi] = self.p;
        let (level, trend) = (self.level, self.trend);
        let seasonal = if self.season > 0 {
            self.seasonal[t % self.season]
        } else {
            0.0
        };
        self.level = alpha * (v - seasonal) + (1.0 - alpha) * (level + phi * trend);
        self.trend = beta * (self.level - level) + (1.0 - beta) * phi * trend;
        if self.season > 0 {
            self.seasonal[t % self.season] = gamma * (v - self.level) + (1.0 - gamma) * seasonal;
        }
    }

    /// Squared one-step errors over `z` after the first season or step.
    fn sse(&mut self, z: &[f64], p: [f64; 4]) -> f64 {
        self.p = p;
        self.init(z);
        let skip = self.season.max(1);
        let mut sse = 0.0;
        for (t, &v) in z.iter().enumerate() {
            if t >= skip {
                let e = self.next(t) - v;
                sse += e * e;
            }
            self.update(t, v);
        }
        sse
    }
}

impl HoltWinters {
    /// No season, automatic hold-out.
    pub fn new() -> Self {
        Self {
            season: 0,
            holdout: 0,
            fixed: None,
        }
    }

    /// The length of the cycle in steps (0 for none, otherwise at least 2).
    pub fn season(mut self, m: usize) -> Self {
        self.season = m;
        self
    }

    /// Steps held out at the end and scored (0: a tenth, between 1 and the
    /// season or 14).
    pub fn holdout(mut self, n: usize) -> Self {
        self.holdout = n;
        self
    }

    /// Uses these `α, β, γ, φ` instead of searching.
    pub fn params(mut self, alpha: f64, beta: f64, gamma: f64, phi: f64) -> Self {
        self.fixed = Some([alpha, beta, gamma, phi]);
        self
    }

    /// Fits to a series of at least 3 steps (2 seasons with a season).
    pub fn fit(&self, series: &[f64]) -> Result<FittedHoltWinters> {
        let m = self.season;
        if m == 1 {
            return Err(StatError::InvalidParameter(
                "season must be 0 or at least 2",
            ));
        }
        check_series(series)?;
        let n = series.len();
        if n < 3 || (m > 0 && n < 2 * m) {
            return Err(StatError::NotEnoughData {
                needed: 3.max(2 * m),
                got: n,
            });
        }
        let k = scale(series);
        let z: Vec<f64> = series.iter().map(|v| v / k).collect();
        let hold = if self.holdout == 0 {
            default_holdout(n, m)
        } else {
            self.holdout
        }
        .min(n - 2);
        let mut fit = &z[..n - hold];
        if m > 0 && fit.len() < 2 * m {
            fit = &z; // too short to hold any out
        }
        let mut seasonal = try_vec(m, 0.0)?;
        let mut st = State {
            season: m,
            p: [0.0; 4],
            level: 0.0,
            trend: 0.0,
            seasonal: &mut seasonal,
        };
        let lo = [0.01, 0.0, 0.0, 0.8];
        let mut hi = [0.99, 0.5, 0.99, 1.0];
        let mut p = [0.3, 0.05, 0.1, 0.98];
        if m == 0 {
            hi[2] = 0.0;
            p[2] = 0.0;
        }
        let best = if let Some(f) = self.fixed {
            for (i, &v) in f.iter().enumerate() {
                if !(v >= lo[i] && v <= hi[i]) {
                    return Err(StatError::InvalidParameter(
                        "alpha in [0.01, 0.99], beta in [0, 0.5], gamma in [0, 0.99] (0 without a season), phi in [0.8, 1]",
                    ));
                }
            }
            p = f;
            st.sse(fit, p)
        } else {
            let mut best = f64::INFINITY;
            let mut step = 0.1;
            while step > 1e-7 {
                // mimir's three rounds per step on the coarse steps, then
                // rounds until no coordinate improves.
                let max_rounds = if step > 1e-3 { 3 } else { 1000 };
                for round in 0..max_rounds {
                    let mut improved = false;
                    for i in 0..4 {
                        if hi[i] == lo[i] {
                            continue;
                        }
                        for cand in [p[i] - step, p[i] + step] {
                            let mut q = p;
                            q[i] = cand.clamp(lo[i], hi[i]);
                            let e = st.sse(fit, q);
                            if e < best {
                                best = e;
                                p = q;
                                improved = true;
                            }
                        }
                    }
                    if !improved && (round > 0 || step <= 1e-3) {
                        break;
                    }
                }
                step /= 3.0;
            }
            best
        };
        // Run the state over every step, scoring the held-out ones.
        st.p = p;
        st.init(&z);
        let (mut err, mut err_n, mut naive, mut naive_n) = (0.0, 0usize, 0.0, 0usize);
        for (t, &v) in z.iter().enumerate() {
            if t >= n - hold {
                err += (st.next(t) - v).abs();
                err_n += 1;
                let back = if m > 0 && t >= m { m } else { 1 };
                if t >= back {
                    naive += (z[t - back] - v).abs();
                    naive_n += 1;
                }
            }
            st.update(t, v);
        }
        let (level, trend) = (st.level, st.trend);
        Ok(FittedHoltWinters {
            season: m,
            params: p,
            level,
            trend,
            seasonal,
            scale: k,
            steps: n,
            sse: best,
            error: err / err_n.max(1) as f64,
            naive: if naive_n > 0 {
                naive / naive_n as f64
            } else {
                0.0
            },
        })
    }
}

/// A fitted [`HoltWinters`] model.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedHoltWinters {
    season: usize,
    params: [f64; 4],
    level: f64,
    trend: f64,
    seasonal: Vec<f64>,
    scale: f64,
    steps: usize,
    sse: f64,
    error: f64,
    naive: f64,
}

impl FittedHoltWinters {
    /// `[α, β, γ, φ]`.
    pub fn params(&self) -> [f64; 4] {
        self.params
    }

    /// The level and trend after the last step, in scaled units.
    pub fn state(&self) -> (f64, f64) {
        (self.level, self.trend)
    }

    /// The season's effects in scaled units: entry `t % season` applies at
    /// step `t`.
    pub fn seasonal(&self) -> &[f64] {
        &self.seasonal
    }

    /// The series' scale (mean absolute value).
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The squared one-step error (scaled) the parameters minimize.
    pub fn sse(&self) -> f64 {
        self.sse
    }

    /// The mean absolute one-step error on the held-out steps (scaled),
    /// and that of the naive forecast (the value a season back, or the
    /// last value).
    pub fn errors(&self) -> (f64, f64) {
        (self.error, self.naive)
    }

    /// The next `out.len()` values after the series into `out`.
    pub fn forecast_into(&self, out: &mut [f64]) {
        let phi = self.params[3];
        let (mut damp, mut pow) = (0.0, 1.0);
        for (h, o) in out.iter_mut().enumerate() {
            pow *= phi;
            damp += pow;
            let mut v = self.level + damp * self.trend;
            if self.season > 0 {
                v += self.seasonal[(self.steps + h) % self.season];
            }
            *o = v * self.scale;
        }
    }

    /// The next `steps` values after the series.
    pub fn forecast(&self, steps: usize) -> Result<Vec<f64>> {
        let mut out = try_vec(steps, 0.0)?;
        self.forecast_into(&mut out);
        Ok(out)
    }
}

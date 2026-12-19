//! Intermittent demand.

use super::{check_series, scale};
use crate::error::{Result, StatError};

/// The form of [`Croston`]'s forecast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrostonMethod {
    /// Croston's method with Syntetos and Boylan's (2005) bias correction:
    /// the smoothed size over the smoothed gap, times `1 − β/2`.
    Sba,
    /// Teunter, Syntetos and Babai (2011): the smoothed size times the
    /// smoothed chance of any demand, which falls every step without one,
    /// so dead items fade out.
    Tsb,
}

/// Intermittent demand forecasting (series that are 0 at many steps, such
/// as a spare part's sales), as mimir's `Croston` fits it: both methods
/// are tuned over a 6 × 6 grid of `α, β` on their squared one-step errors,
/// and the better one is kept (or the method given). The forecast is flat,
/// the demand per step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Croston {
    holdout: usize,
    method: Option<CrostonMethod>,
}

impl Default for Croston {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct St {
    method: CrostonMethod,
    alpha: f64,
    beta: f64,
    size: f64,
    interval: f64,
    chance: f64,
    gap: usize,
}

impl St {
    fn init(&mut self, z: &[f64]) {
        let (mut size, mut demands) = (0.0, 0usize);
        let (mut first, mut last) = (None, 0);
        for (t, &v) in z.iter().enumerate() {
            if v > 0.0 {
                size += v;
                demands += 1;
                first.get_or_insert(t);
                last = t;
            }
        }
        self.size = size / demands.max(1) as f64;
        self.interval = if demands > 1 {
            (last - first.unwrap_or(0)) as f64 / (demands - 1) as f64
        } else {
            1.0
        };
        self.chance = demands as f64 / z.len().max(1) as f64;
        self.gap = 0;
    }

    fn rate(&self) -> f64 {
        match self.method {
            CrostonMethod::Tsb => self.chance * self.size,
            CrostonMethod::Sba => self.size / self.interval * (1.0 - self.beta / 2.0),
        }
    }

    fn update(&mut self, v: f64) {
        self.gap += 1;
        if v > 0.0 {
            self.size += self.alpha * (v - self.size);
            self.interval += self.beta * (self.gap as f64 - self.interval);
            self.chance += self.beta * (1.0 - self.chance);
            self.gap = 0;
        } else {
            self.chance -= self.beta * self.chance;
        }
    }

    fn sse(&mut self, z: &[f64]) -> f64 {
        self.init(z);
        let (mut s, mut started) = (0.0, false);
        for &v in z {
            if started {
                let e = self.rate() - v;
                s += e * e;
            }
            started |= v > 0.0;
            self.update(v);
        }
        s
    }

    fn search(&mut self, z: &[f64]) -> f64 {
        const GRID: [f64; 6] = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3];
        let (mut best, mut ba, mut bb) = (f64::INFINITY, 0.1, 0.1);
        for a in GRID {
            for b in GRID {
                self.alpha = a;
                self.beta = b;
                let e = self.sse(z);
                if e < best {
                    best = e;
                    ba = a;
                    bb = b;
                }
            }
        }
        self.alpha = ba;
        self.beta = bb;
        best
    }
}

impl Croston {
    /// Both methods tried, automatic hold-out.
    pub fn new() -> Self {
        Self {
            holdout: 0,
            method: None,
        }
    }

    /// Steps held out at the end and scored (0: a tenth, between 1 and 14).
    pub fn holdout(mut self, n: usize) -> Self {
        self.holdout = n;
        self
    }

    /// Uses only this method.
    pub fn method(mut self, m: CrostonMethod) -> Self {
        self.method = Some(m);
        self
    }

    /// Fits to a series of demands (0 or more) with demand at 2 steps at
    /// least.
    pub fn fit(&self, series: &[f64]) -> Result<FittedCroston> {
        check_series(series)?;
        if series.iter().any(|&v| v < 0.0) {
            return Err(StatError::InvalidParameter("demand must be 0 or more"));
        }
        let n = series.len();
        let demands = series.iter().filter(|&&v| v > 0.0).count();
        if demands < 2 || n < 3 {
            return Err(StatError::NotEnoughData {
                needed: 3,
                got: n.min(demands),
            });
        }
        let hold = if self.holdout == 0 {
            (n / 10).clamp(1, 14)
        } else {
            self.holdout
        }
        .min(n - 2);
        let mut fit = &series[..n - hold];
        if fit.iter().filter(|&&v| v > 0.0).count() < 2 {
            fit = series;
        }
        let methods: &[CrostonMethod] = match self.method {
            Some(CrostonMethod::Sba) => &[CrostonMethod::Sba],
            Some(CrostonMethod::Tsb) => &[CrostonMethod::Tsb],
            None => &[CrostonMethod::Sba, CrostonMethod::Tsb],
        };
        let mut best: Option<St> = None;
        let mut best_err = f64::INFINITY;
        for &method in methods {
            let mut st = St {
                method,
                alpha: 0.1,
                beta: 0.1,
                size: 0.0,
                interval: 1.0,
                chance: 0.0,
                gap: 0,
            };
            let e = st.search(fit);
            if e < best_err || best.is_none() {
                best = Some(st);
                best_err = e;
            }
        }
        let Some(mut st) = best else {
            return Err(StatError::InvalidParameter("no method"));
        };
        let k = scale(series);
        st.init(series);
        let (mut err, mut err_n, mut naive, mut naive_n) = (0.0, 0usize, 0.0, 0usize);
        for (t, &v) in series.iter().enumerate() {
            if t >= n - hold {
                err += (st.rate() - v).abs() / k;
                err_n += 1;
                if t > 0 {
                    naive += (series[t - 1] - v).abs() / k;
                    naive_n += 1;
                }
            }
            st.update(v);
        }
        Ok(FittedCroston {
            method: st.method,
            alpha: st.alpha,
            beta: st.beta,
            size: st.size,
            interval: st.interval,
            chance: st.chance,
            rate: st.rate(),
            zeros: (n - demands) as f64 / n as f64,
            error: err / err_n.max(1) as f64,
            naive: naive / naive_n.max(1) as f64,
        })
    }

    /// Whether demand is at fewer than 3 in 4 steps (a mean gap above
    /// 1.32, Syntetos, Boylan and Croston 2005), when Croston tends to beat
    /// smoothing. False for negative values or fewer than 2 demands.
    pub fn is_sparse(series: &[f64]) -> bool {
        if series.iter().any(|&v| v < 0.0 || !v.is_finite()) {
            return false;
        }
        let demands = series.iter().filter(|&&v| v > 0.0).count();
        !series.is_empty() && demands >= 2 && series.len() as f64 / demands as f64 > 1.32
    }
}

/// A fitted [`Croston`] model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FittedCroston {
    method: CrostonMethod,
    alpha: f64,
    beta: f64,
    size: f64,
    interval: f64,
    chance: f64,
    rate: f64,
    zeros: f64,
    error: f64,
    naive: f64,
}

impl FittedCroston {
    /// The method kept.
    pub fn method(&self) -> CrostonMethod {
        self.method
    }

    /// `(α, β)`.
    pub fn params(&self) -> (f64, f64) {
        (self.alpha, self.beta)
    }

    /// The smoothed demand size, gap between demands (SBA) and chance of
    /// demand at a step (TSB), after the last step.
    pub fn state(&self) -> (f64, f64, f64) {
        (self.size, self.interval, self.chance)
    }

    /// The forecast demand per step.
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// The share of steps with no demand.
    pub fn zeros(&self) -> f64 {
        self.zeros
    }

    /// The mean absolute one-step error on the held-out steps and that of
    /// repeating the last value, both over the series' scale.
    pub fn errors(&self) -> (f64, f64) {
        (self.error, self.naive)
    }

    /// Fills `out` with the rate.
    pub fn forecast_into(&self, out: &mut [f64]) {
        out.iter_mut().for_each(|o| *o = self.rate);
    }
}

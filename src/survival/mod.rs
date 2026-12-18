//! Survival analysis: how long until an event happens, from rows watched
//! for different lengths of time, some of which had not had the event when
//! watching stopped (they are *censored*).
//!
//! Every function takes `time` (how long each row was watched, finite and
//! at least 0) and `event` (whether the event happened at that time;
//! `false` is a censored row).
//!
//! | Item | What it does | Like |
//! |---|---|---|
//! | [`KaplanMeier`] | the survival curve of a group, with Greenwood confidence bands | lifelines' `KaplanMeierFitter`, R's `survfit` |
//! | [`concordance_index`] | Harrell's C of any risk score, in `O(n log n)` | lifelines' `concordance_index` |
//! | [`CoxPh`] | proportional hazards regression, Efron's ties | R's `coxph`, lifelines' `CoxPHFitter` |
//! | [`RandomSurvivalForest`] | log-rank random forests, Nelson–Aalen leaves | randomForestSRC, scikit-survival |
//!
//! ```
//! use ferrostat::survival::KaplanMeier;
//!
//! let time = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0];
//! let event = [true, true, false, true, false, true];
//! let km = KaplanMeier::new().fit(&time, &event).unwrap();
//! assert_eq!(km.times(), &[1.0, 2.0, 3.0, 5.0]);
//! assert!((km.survival()[0] - 5.0 / 6.0).abs() < 1e-15);
//! assert_eq!(km.median(), Some(3.0));
//! ```

mod cox;
mod forest;

pub use cox::{CoxPh, FittedCoxPh};
pub use forest::{FittedRandomSurvivalForest, RandomSurvivalForest};

use crate::error::{Result, StatError};
use crate::ml::try_vec;

/// Checks `time` and `event`: equal lengths, at least one row, finite
/// times of at least 0, and at least one event.
pub(crate) fn check(time: &[f64], event: &[bool]) -> Result<()> {
    if time.is_empty() {
        return Err(StatError::EmptyInput);
    }
    if time.len() != event.len() {
        return Err(StatError::DimensionMismatch {
            expected: time.len(),
            found: event.len(),
        });
    }
    for &t in time {
        if t.is_nan() {
            return Err(StatError::NaNInput);
        }
        if !(t >= 0.0 && t.is_finite()) {
            return Err(StatError::InvalidParameter(
                "times must be finite and at least 0",
            ));
        }
    }
    if !event.iter().any(|&e| e) {
        return Err(StatError::InvalidParameter("no row has the event"));
    }
    Ok(())
}

/// The rows ordered by time, ascending, ties by row index.
pub(crate) fn order_by_time(time: &[f64]) -> Result<Vec<u32>> {
    if time.len() > u32::MAX as usize {
        return Err(StatError::InvalidParameter("too many rows"));
    }
    let mut order: Vec<u32> = Vec::new();
    order
        .try_reserve_exact(time.len())
        .map_err(|_| StatError::InvalidParameter("out of memory"))?;
    order.extend(0..time.len() as u32);
    order.sort_unstable_by(|&a, &b| {
        time[a as usize]
            .total_cmp(&time[b as usize])
            .then(a.cmp(&b))
    });
    Ok(order)
}

/// The distinct times at which an event happened, ascending.
pub(crate) fn event_times(time: &[f64], event: &[bool], order: &[u32]) -> Vec<f64> {
    let mut times: Vec<f64> = Vec::new();
    for &i in order {
        let i = i as usize;
        if event[i] && times.last() != Some(&time[i]) {
            times.push(time[i]);
        }
    }
    times
}

/// The value of a right-continuous step function that is 1 before
/// `times[0]` and `values[j]` from `times[j]`.
fn step_at(times: &[f64], values: &[f64], t: f64) -> f64 {
    let j = times.partition_point(|&s| s <= t);
    if j == 0 {
        1.0
    } else {
        values[j - 1]
    }
}

/// The first time a decreasing step function falls to `1 − q` or below.
fn quantile_time(times: &[f64], values: &[f64], q: f64) -> Option<f64> {
    let target = 1.0 - q;
    values.iter().position(|&s| s <= target).map(|j| times[j])
}

/// The Kaplan–Meier product-limit estimator of the survival curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaplanMeier {
    level: f64,
}

impl Default for KaplanMeier {
    fn default() -> Self {
        Self::new()
    }
}

impl KaplanMeier {
    /// 95% confidence bands.
    pub fn new() -> Self {
        Self { level: 0.95 }
    }

    /// The confidence level of the bands, in `(0, 1)`.
    pub fn level(mut self, level: f64) -> Self {
        self.level = level;
        self
    }

    /// Estimates the curve. The bands are the exponential Greenwood
    /// ("log-log") intervals of lifelines and of R's `conf.type =
    /// "log-log"`.
    pub fn fit(&self, time: &[f64], event: &[bool]) -> Result<FittedKaplanMeier> {
        if !(self.level > 0.0 && self.level < 1.0) {
            return Err(StatError::InvalidParameter("level must be in (0, 1)"));
        }
        check(time, event)?;
        let z = std::f64::consts::SQRT_2 * crate::special::erf_inv(self.level)?;
        let order = order_by_time(time)?;
        let times = event_times(time, event, &order);
        let m = times.len();
        let mut fit = FittedKaplanMeier {
            survival: try_vec(m, 0.0)?,
            lower: try_vec(m, 0.0)?,
            upper: try_vec(m, 0.0)?,
            variance: try_vec(m, 0.0)?,
            at_risk: try_vec(m, 0)?,
            events: try_vec(m, 0)?,
            times,
        };
        let (mut s, mut green) = (1.0, 0.0);
        let mut at_risk = time.len();
        let mut k = 0;
        let mut j = 0;
        while k < order.len() {
            let t = time[order[k] as usize];
            let (mut deaths, mut leaving) = (0usize, 0usize);
            while k + leaving < order.len() && time[order[k + leaving] as usize] == t {
                deaths += usize::from(event[order[k + leaving] as usize]);
                leaving += 1;
            }
            if deaths > 0 {
                let (n, d) = (at_risk as f64, deaths as f64);
                s *= 1.0 - d / n;
                if at_risk > deaths {
                    green += d / (n * (n - d));
                }
                fit.survival[j] = s;
                fit.variance[j] = s * s * green;
                fit.at_risk[j] = at_risk;
                fit.events[j] = deaths;
                let (mut lo, mut hi) = (s, s);
                if s > 0.0 && s < 1.0 {
                    let ls = s.ln();
                    let se = green.sqrt() / ls.abs();
                    lo = (-((-ls).ln() + z * se).exp()).exp();
                    hi = (-((-ls).ln() - z * se).exp()).exp();
                } else if s == 0.0 {
                    hi = 0.0;
                }
                fit.lower[j] = lo;
                fit.upper[j] = hi;
                j += 1;
            }
            at_risk -= leaving;
            k += leaving;
        }
        Ok(fit)
    }
}

/// A fitted [`KaplanMeier`] curve: one step at each distinct event time.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedKaplanMeier {
    times: Vec<f64>,
    survival: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    variance: Vec<f64>,
    at_risk: Vec<usize>,
    events: Vec<usize>,
}

impl FittedKaplanMeier {
    /// The distinct event times, ascending.
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The estimated chance of no event yet, from each time on.
    pub fn survival(&self) -> &[f64] {
        &self.survival
    }

    /// The lower confidence band.
    pub fn lower(&self) -> &[f64] {
        &self.lower
    }

    /// The upper confidence band.
    pub fn upper(&self) -> &[f64] {
        &self.upper
    }

    /// Greenwood's variance of the survival estimate.
    pub fn variance(&self) -> &[f64] {
        &self.variance
    }

    /// Rows still watched just before each time.
    pub fn at_risk(&self) -> &[usize] {
        &self.at_risk
    }

    /// Events at each time.
    pub fn events(&self) -> &[usize] {
        &self.events
    }

    /// The survival estimate at time `t` (1 before the first event).
    pub fn survival_at(&self, t: f64) -> f64 {
        step_at(&self.times, &self.survival, t)
    }

    /// The first time the curve falls to `1 − q` or below, if it does.
    pub fn quantile(&self, q: f64) -> Option<f64> {
        quantile_time(&self.times, &self.survival, q)
    }

    /// The median survival time: the first time the curve falls to 0.5 or
    /// below, if it does.
    pub fn median(&self) -> Option<f64> {
        self.quantile(0.5)
    }
}

/// A Fenwick tree of counts.
struct Fenwick(Vec<u64>);

impl Fenwick {
    fn add(&mut self, i: usize) {
        let mut i = i + 1;
        while i < self.0.len() {
            self.0[i] += 1;
            i += i.isolate_lowest_one();
        }
    }

    /// Count of entries below `i`.
    fn below(&self, i: usize) -> u64 {
        let mut i = i;
        let mut s = 0;
        while i > 0 {
            s += self.0[i];
            i -= i.isolate_lowest_one();
        }
        s
    }
}

/// Harrell's concordance index of a risk score (higher risk, earlier
/// event): of the pairs where one row's event is known to come first, the
/// share where that row has the higher risk, tied risks counting a half.
/// A censored row outlasts an event at the same time; two events at the
/// same time are not compared. 0.5 is chance and 1 is a perfect order.
///
/// Counts are exact integers; `O(n log n)`. Returns 0.5 when no pair is
/// comparable.
pub fn concordance_index(time: &[f64], event: &[bool], risk: &[f64]) -> Result<f64> {
    check(time, event)?;
    if risk.len() != time.len() {
        return Err(StatError::DimensionMismatch {
            expected: time.len(),
            found: risk.len(),
        });
    }
    crate::ml::check_finite(risk)?;
    let n = time.len();
    // Risk ranks, equal risks sharing one.
    let mut sorted = try_vec(n, 0.0)?;
    sorted.copy_from_slice(risk);
    sorted.sort_unstable_by(f64::total_cmp);
    sorted.dedup();
    let mut rank = try_vec(n, 0u32)?;
    for (r, &v) in rank.iter_mut().zip(risk) {
        *r = sorted.partition_point(|&s| s < v) as u32;
    }
    let mut tree = Fenwick(try_vec(sorted.len() + 1, 0u64)?);
    let order = order_by_time(time)?;
    // Twice the concordant count (ties add one), and the pairs.
    let (mut good2, mut pairs, mut later) = (0u128, 0u128, 0u64);
    let mut same: Vec<u32> = Vec::new();
    let mut hi = n;
    while hi > 0 {
        let t = time[order[hi - 1] as usize];
        let mut lo = hi - 1;
        while lo > 0 && time[order[lo - 1] as usize] == t {
            lo -= 1;
        }
        let group = &order[lo..hi];
        same.clear();
        same.extend(
            group
                .iter()
                .filter(|&&i| !event[i as usize])
                .map(|&i| rank[i as usize]),
        );
        same.sort_unstable();
        for &i in group {
            if !event[i as usize] {
                continue;
            }
            let r = rank[i as usize] as usize;
            let (lt, le) = (tree.below(r), tree.below(r + 1));
            good2 += u128::from(2 * lt + (le - lt));
            pairs += u128::from(later);
            let slt = same.partition_point(|&s| (s as usize) < r) as u128;
            let sle = same.partition_point(|&s| (s as usize) <= r) as u128;
            good2 += 2 * slt + (sle - slt);
            pairs += same.len() as u128;
        }
        for &i in group {
            tree.add(rank[i as usize] as usize);
            later += 1;
        }
        hi = lo;
    }
    if pairs == 0 {
        return Ok(0.5);
    }
    Ok(good2 as f64 / (2 * pairs) as f64)
}

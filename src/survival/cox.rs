//! Cox proportional hazards regression.

use super::{check, concordance_index, order_by_time};
use crate::error::{Result, StatError};
use crate::linalg::{Cholesky, Matrix};
use crate::ml::{check_len, check_out, check_predict, check_train, par, try_vec, Predict};

/// Cox proportional hazards regression: the hazard of a row is a shared
/// baseline hazard times `exp(β·x)`.
///
/// Fitted by Newton's method on the log partial likelihood with Efron's
/// handling of tied times (R's `coxph` default), with step halving; the
/// columns are standardized inside the fit, which keeps Newton stable, and
/// the coefficients are reported per unit of the original columns. The
/// cumulative baseline hazard is Breslow's estimator in Efron's form, for
/// a row at the column means (R's `basehaz(fit, centered = TRUE)`).
///
/// Each Newton step is two passes over the rows, both parallel: block
/// totals of the risk-set sums, then each block's Efron terms from its
/// offset. Blocks are fixed by the row count, so results do not depend on
/// the number of threads.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::survival::CoxPh;
///
/// let x = Matrix::from_rows(&[vec![0.0], vec![1.0], vec![0.0], vec![1.0], vec![0.5], vec![0.2]]).unwrap();
/// let time = [5.0, 1.0, 4.0, 2.0, 3.0, 6.0];
/// let event = [true, true, false, true, true, true];
/// let m = CoxPh::new().fit(&x, &time, &event).unwrap();
/// assert!(m.coefficients()[0] > 0.0); // a larger x means an earlier event
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoxPh {
    l2: f64,
    max_iter: usize,
    tol: f64,
}

impl Default for CoxPh {
    fn default() -> Self {
        Self::new()
    }
}

impl CoxPh {
    /// No penalty, at most 50 Newton steps, stopping when the log
    /// likelihood changes by less than `1e-9` relative.
    pub fn new() -> Self {
        Self {
            l2: 0.0,
            max_iter: 50,
            tol: 1e-9,
        }
    }

    /// An L2 penalty `l2/2 · Σ β²` on the standardized coefficients
    /// (mimir's default is 0.01), which keeps the fit finite when a column
    /// separates the events.
    pub fn l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }

    /// The most Newton steps.
    pub fn max_iter(mut self, n: usize) -> Self {
        self.max_iter = n;
        self
    }

    /// The relative change of the log likelihood that stops the fit.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Fits to rows `x`, times `time` and events `event`.
    pub fn fit(&self, x: &Matrix, time: &[f64], event: &[bool]) -> Result<FittedCoxPh> {
        if !(self.l2 >= 0.0 && self.l2.is_finite()) || !(self.tol > 0.0) || self.max_iter == 0 {
            return Err(StatError::InvalidParameter(
                "l2 must be >= 0, tol > 0 and max_iter >= 1",
            ));
        }
        check_train(x)?;
        check(time, event)?;
        check_len(x.rows(), time.len())?;
        let (n, p) = x.shape();
        // Column means and population standard deviations.
        let mut mean = try_vec(p, 0.0)?;
        let mut std = try_vec(p, 0.0)?;
        for i in 0..n {
            for (m, v) in mean.iter_mut().zip(x.row(i)) {
                *m += v;
            }
        }
        mean.iter_mut().for_each(|m| *m /= n as f64);
        for i in 0..n {
            for ((s, v), m) in std.iter_mut().zip(x.row(i)).zip(&mean) {
                *s += (v - m) * (v - m);
            }
        }
        std.iter_mut().for_each(|s| *s = (*s / n as f64).sqrt());
        // Constant columns carry no information and stay at 0.
        let cols: Vec<usize> = (0..p).filter(|&j| std[j] > 0.0).collect();
        let q = cols.len();
        // Standardized rows in decreasing time order.
        let mut order = order_by_time(time)?;
        order.reverse();
        let mut z = try_vec(
            n.checked_mul(q)
                .ok_or(StatError::InvalidParameter("too large"))?,
            0.0,
        )?;
        let mut t = try_vec(n, 0.0)?;
        let mut ev = try_vec(n, false)?;
        for (k, &i) in order.iter().enumerate() {
            let i = i as usize;
            let row = x.row(i);
            for (o, &j) in z[k * q..(k + 1) * q].iter_mut().zip(&cols) {
                *o = (row[j] - mean[j]) / std[j];
            }
            t[k] = time[i];
            ev[k] = event[i];
        }
        let mut work = Efron::new(&z, &t, &ev, q, self.l2)?;
        let mut beta = try_vec(q, 0.0)?;
        let null_ll = work.eval(&beta)?;
        let mut ll = null_ll;
        let mut next = try_vec(q, 0.0)?;
        let mut iterations = 0;
        let mut converged = q == 0;
        while !converged && iterations < self.max_iter {
            // A singular information matrix means the events are
            // separated: stop where we are, not converged.
            let Ok(chol) = Cholesky::new(&work.h) else {
                break;
            };
            let step = chol.solve(&work.g)?;
            iterations += 1;
            let mut s = 1.0;
            let mut nll = ll;
            for _ in 0..30 {
                for ((nb, b), d) in next.iter_mut().zip(&beta).zip(&step) {
                    *nb = b + s * d;
                }
                nll = work.eval(&next)?;
                if nll >= ll - 1e-12 {
                    break;
                }
                s *= 0.5;
            }
            converged = (nll - ll).abs() < self.tol * (ll.abs() + 1.0);
            beta.copy_from_slice(&next);
            ll = nll;
        }
        // Standard errors from the inverse information; infinite when it
        // is singular (separated events), as R reports.
        let mut se_std = try_vec(q, f64::INFINITY)?;
        if let (true, Ok(chol)) = (q > 0, Cholesky::new(&work.h)) {
            let mut e = try_vec(q, 0.0)?;
            for j in 0..q {
                e.iter_mut().for_each(|v| *v = 0.0);
                e[j] = 1.0;
                se_std[j] = chol.solve(&e)?[j].max(0.0).sqrt();
            }
        }
        let mut coef = try_vec(p, 0.0)?;
        let mut se = try_vec(p, 0.0)?;
        let mut p_values = try_vec(p, 1.0)?;
        for (c, &j) in cols.iter().enumerate() {
            coef[j] = beta[c] / std[j];
            se[j] = se_std[c] / std[j];
            if se[j] > 0.0 && se[j].is_finite() {
                p_values[j] =
                    crate::special::erfc((coef[j] / se[j]).abs() / std::f64::consts::SQRT_2);
            }
        }
        let (times, baseline) = work.baseline(&beta)?;
        let mut fit = FittedCoxPh {
            coef,
            se,
            p_values,
            mean,
            times,
            baseline,
            log_likelihood: ll,
            null_log_likelihood: null_ll,
            concordance: 0.5,
            iterations,
            converged,
        };
        let mut eta = try_vec(n, 0.0)?;
        fit.linear_predictor_into(x, &mut eta)?;
        fit.concordance = concordance_index(time, event, &eta)?;
        Ok(fit)
    }
}

/// The Efron log partial likelihood, its gradient and its information
/// matrix, on standardized rows in decreasing time order.
struct Efron<'a> {
    z: &'a [f64],
    t: &'a [f64],
    ev: &'a [bool],
    q: usize,
    l2: f64,
    eta: Vec<f64>,
    /// Block boundaries, on tied-time group starts.
    bounds: Vec<usize>,
    /// Per block: the running sums `S` (1 + q + q²), the tied events'
    /// sums `D` (same), the totals `(ll, g, h)` (same) and `a` (q).
    states: Vec<Vec<f64>>,
    g: Vec<f64>,
    h: Matrix,
}

impl<'a> Efron<'a> {
    fn new(z: &'a [f64], t: &'a [f64], ev: &'a [bool], q: usize, l2: f64) -> Result<Self> {
        let n = t.len();
        let len = 1 + q + q * q;
        let count = par::block_count(n, 3 * len + q);
        let mut bounds = Vec::with_capacity(count + 1);
        bounds.push(0);
        for b in 1..count {
            let mut s = par::block_range(b, n, count)
                .start
                .max(*bounds.last().unwrap_or(&0));
            while s < n && s > 0 && t[s] == t[s - 1] {
                s += 1;
            }
            bounds.push(s);
        }
        bounds.push(n);
        let mut states = Vec::with_capacity(count);
        for _ in 0..count {
            states.push(try_vec(3 * len + q, 0.0)?);
        }
        Ok(Self {
            z,
            t,
            ev,
            q,
            l2,
            eta: try_vec(n, 0.0)?,
            bounds,
            states,
            g: try_vec(q, 0.0)?,
            h: Matrix::try_zeros(q, q)?,
        })
    }

    /// Adds `w·(1, z, z zᵀ)` (lower triangle) to `s`.
    #[inline]
    fn add_row(s: &mut [f64], w: f64, z: &[f64]) {
        let q = z.len();
        s[0] += w;
        let (s1, s2) = s[1..].split_at_mut(q);
        for (a, &v) in s1.iter_mut().zip(z) {
            *a += w * v;
        }
        for (j, &zj) in z.iter().enumerate() {
            let wz = w * zj;
            for (a, &zl) in s2[j * q..j * q + j + 1].iter_mut().zip(z) {
                *a += wz * zl;
            }
        }
    }

    /// Returns the penalized log partial likelihood at `beta`, leaving its
    /// gradient in `g` and its information matrix in `h`.
    fn eval(&mut self, beta: &[f64]) -> Result<f64> {
        let (n, q) = (self.t.len(), self.q);
        let len = 1 + q + q * q;
        let (z, t, ev) = (self.z, self.t, self.ev);
        par::rows(&mut self.eta, 1, q, |first, block| {
            for (k, e) in block.iter_mut().enumerate() {
                let i = first + k;
                *e = z[i * q..(i + 1) * q]
                    .iter()
                    .zip(beta)
                    .map(|(a, b)| a * b)
                    .sum();
            }
        });
        let c = self.eta.iter().fold(f64::NEG_INFINITY, |m, &e| m.max(e));
        if !c.is_finite() {
            return Err(StatError::InvalidParameter(
                "Cox: the linear predictor overflowed",
            ));
        }
        let eta = &self.eta;
        let bounds = &self.bounds;
        // Pass 1: each block's totals, into its S slot.
        let work = n.saturating_mul(len);
        run_blocks(&mut self.states, work, |b, s| {
            let (sum, _) = s.split_at_mut(len);
            sum.iter_mut().for_each(|v| *v = 0.0);
            for i in bounds[b]..bounds[b + 1] {
                Self::add_row(sum, (eta[i] - c).exp(), &z[i * q..(i + 1) * q]);
            }
        });
        // Exclusive prefix sums: block b starts from the rows before it.
        let mut running = try_vec(len, 0.0)?;
        for s in &mut self.states {
            for (v, r) in s[..len].iter_mut().zip(running.iter_mut()) {
                let total = *v;
                *v = *r;
                *r += total;
            }
        }
        // Pass 2: each block's Efron terms.
        run_blocks(&mut self.states, work, |b, s| {
            let (sum, rest) = s.split_at_mut(len);
            let (dd, rest) = rest.split_at_mut(len);
            let (acc, a) = rest.split_at_mut(len);
            acc.iter_mut().for_each(|v| *v = 0.0);
            let (end, mut i) = (bounds[b + 1], bounds[b]);
            while i < end {
                let ti = t[i];
                dd.iter_mut().for_each(|v| *v = 0.0);
                let mut deaths = 0usize;
                while i < end && t[i] == ti {
                    let w = (eta[i] - c).exp();
                    let zi = &z[i * q..(i + 1) * q];
                    Self::add_row(sum, w, zi);
                    if ev[i] {
                        deaths += 1;
                        acc[0] += eta[i];
                        for (g, &v) in acc[1..=q].iter_mut().zip(zi) {
                            *g += v;
                        }
                        Self::add_row(dd, w, zi);
                    }
                    i += 1;
                }
                for r in 0..deaths {
                    let f = r as f64 / deaths as f64;
                    let phi = sum[0] - f * dd[0];
                    acc[0] -= phi.ln() + c;
                    for j in 0..q {
                        a[j] = (sum[1 + j] - f * dd[1 + j]) / phi;
                        acc[1 + j] -= a[j];
                    }
                    let base = 1 + q;
                    for j in 0..q {
                        for l in 0..=j {
                            let k = base + j * q + l;
                            acc[k] += (sum[k] - f * dd[k]) / phi - a[j] * a[l];
                        }
                    }
                }
            }
        });
        let mut ll = 0.0;
        self.g.iter_mut().for_each(|v| *v = 0.0);
        self.h.as_mut_slice().iter_mut().for_each(|v| *v = 0.0);
        for s in &self.states {
            let acc = &s[2 * len..3 * len];
            ll += acc[0];
            for (g, v) in self.g.iter_mut().zip(&acc[1..=q]) {
                *g += v;
            }
            for (h, v) in self.h.as_mut_slice().iter_mut().zip(&acc[1 + q..]) {
                *h += v;
            }
        }
        for j in 0..q {
            ll -= 0.5 * self.l2 * beta[j] * beta[j];
            self.g[j] -= self.l2 * beta[j];
            self.h[(j, j)] += self.l2;
            for l in 0..j {
                self.h[(l, j)] = self.h[(j, l)];
            }
        }
        if !ll.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        Ok(ll)
    }

    /// The distinct event times, ascending, and the cumulative baseline
    /// hazard at each for a row at the means (Breslow, Efron's ties).
    fn baseline(&mut self, beta: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let (n, q) = (self.t.len(), self.q);
        for i in 0..n {
            self.eta[i] = self.z[i * q..(i + 1) * q]
                .iter()
                .zip(beta)
                .map(|(a, b)| a * b)
                .sum();
        }
        let c = self.eta.iter().fold(f64::NEG_INFINITY, |m, &e| m.max(e));
        let (mut times, mut inc) = (Vec::new(), Vec::new());
        let mut s0 = 0.0;
        let mut i = 0;
        while i < n {
            let ti = self.t[i];
            let (mut d0, mut deaths) = (0.0, 0usize);
            while i < n && self.t[i] == ti {
                let w = (self.eta[i] - c).exp();
                s0 += w;
                if self.ev[i] {
                    d0 += w;
                    deaths += 1;
                }
                i += 1;
            }
            if deaths > 0 {
                let mut h = 0.0;
                for r in 0..deaths {
                    let phi = s0 - r as f64 / deaths as f64 * d0;
                    h += (-c - phi.ln()).exp();
                }
                times.push(ti);
                inc.push(h);
            }
        }
        times.reverse();
        inc.reverse();
        let mut cum = 0.0;
        for v in &mut inc {
            cum += *v;
            *v = cum;
        }
        Ok((times, inc))
    }
}

/// Runs `f(block, state)` for every block, in parallel when `work` is
/// large.
fn run_blocks<F>(states: &mut [Vec<f64>], work: usize, f: F)
where
    F: Fn(usize, &mut Vec<f64>) + Sync,
{
    use looma::prelude::*;
    if states.len() <= 1 || work < par::MIN_PARALLEL_WORK || looma::current_num_threads() <= 1 {
        for (b, s) in states.iter_mut().enumerate() {
            f(b, s);
        }
    } else {
        states.par_iter_mut().enumerate().for_each(|(b, s)| f(b, s));
    }
}

/// A fitted [`CoxPh`] model.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedCoxPh {
    coef: Vec<f64>,
    se: Vec<f64>,
    p_values: Vec<f64>,
    mean: Vec<f64>,
    times: Vec<f64>,
    baseline: Vec<f64>,
    log_likelihood: f64,
    null_log_likelihood: f64,
    concordance: f64,
    iterations: usize,
    converged: bool,
}

impl FittedCoxPh {
    /// Each column's coefficient `β`, per unit of the column.
    pub fn coefficients(&self) -> &[f64] {
        &self.coef
    }

    /// `exp(β)`: how much each unit of a column multiplies the hazard.
    pub fn hazard_ratios(&self) -> Vec<f64> {
        self.coef.iter().map(|c| c.exp()).collect()
    }

    /// The standard error of each coefficient (0 for a constant column,
    /// infinite when the events are separated).
    pub fn standard_errors(&self) -> &[f64] {
        &self.se
    }

    /// The two-sided Wald p-value of each coefficient being 0.
    pub fn p_values(&self) -> &[f64] {
        &self.p_values
    }

    /// The column means the hazards are centred on.
    pub fn means(&self) -> &[f64] {
        &self.mean
    }

    /// The distinct event times, ascending.
    pub fn event_times(&self) -> &[f64] {
        &self.times
    }

    /// The cumulative baseline hazard at each event time, for a row at the
    /// means.
    pub fn baseline_cumulative_hazard(&self) -> &[f64] {
        &self.baseline
    }

    /// The (penalized) log partial likelihood at the fit.
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The log partial likelihood with every coefficient 0.
    pub fn null_log_likelihood(&self) -> f64 {
        self.null_log_likelihood
    }

    /// Harrell's C on the rows it was fitted to.
    pub fn concordance(&self) -> f64 {
        self.concordance
    }

    /// Newton steps taken, and whether the fit converged.
    pub fn iterations(&self) -> (usize, bool) {
        (self.iterations, self.converged)
    }

    #[inline]
    fn eta(&self, row: &[f64]) -> f64 {
        row.iter()
            .zip(&self.mean)
            .zip(&self.coef)
            .map(|((v, m), c)| (v - m) * c)
            .sum()
    }

    /// The linear predictor `β·(x − mean)` of each row into `out`.
    pub fn linear_predictor_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.coef.len())?;
        check_len(x.rows(), out.len())?;
        par::rows(out, 1, self.coef.len(), |first, block| {
            for (k, o) in block.iter_mut().enumerate() {
                *o = self.eta(x.row(first + k));
            }
        });
        Ok(())
    }

    /// The survival curve of each row at each event time into `out`
    /// (`rows × event_times`): `exp(−H₀(t)·exp(β·(x − mean)))`.
    pub fn survival_function_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.coef.len())?;
        check_out(out, x.rows(), self.times.len())?;
        let m = self.times.len();
        par::rows(
            out.as_mut_slice(),
            m,
            m + self.coef.len(),
            |first, block| {
                for (k, o) in block.chunks_exact_mut(m.max(1)).enumerate() {
                    let r = self.eta(x.row(first + k)).exp();
                    for (s, h) in o.iter_mut().zip(&self.baseline) {
                        *s = (-h * r).exp();
                    }
                }
            },
        );
        Ok(())
    }

    /// The survival chance of one row at time `t`.
    pub fn survival_at(&self, row: &[f64], t: f64) -> Result<f64> {
        if row.len() != self.coef.len() {
            return Err(StatError::DimensionMismatch {
                expected: self.coef.len(),
                found: row.len(),
            });
        }
        crate::ml::check_finite(row)?;
        let j = self.times.partition_point(|&s| s <= t);
        let h = if j == 0 { 0.0 } else { self.baseline[j - 1] };
        Ok((-h * self.eta(row).exp()).exp())
    }

    /// The median survival time of one row, if its curve falls to 0.5.
    pub fn median_one(&self, row: &[f64]) -> Result<Option<f64>> {
        if row.len() != self.coef.len() {
            return Err(StatError::DimensionMismatch {
                expected: self.coef.len(),
                found: row.len(),
            });
        }
        crate::ml::check_finite(row)?;
        let need = std::f64::consts::LN_2 / self.eta(row).exp();
        Ok(self
            .baseline
            .iter()
            .position(|&h| h >= need)
            .map(|j| self.times[j]))
    }
}

impl Predict for FittedCoxPh {
    type Output = f64;

    /// The partial hazard `exp(β·(x − mean))` of each row: its risk
    /// relative to a row at the means.
    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        self.linear_predictor_into(x, out)?;
        out.iter_mut().for_each(|v| *v = v.exp());
        Ok(())
    }
}

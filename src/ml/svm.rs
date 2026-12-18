//! Support vector machines: kernel SVC and SVR by SMO, and linear SVC by
//! dual coordinate descent.

use super::{
    check_finite, check_len, check_predict, check_train, count_classes, par, try_vec, with_scratch,
    Predict,
};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::random::Rng;
use looma::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// The kernel coefficient `γ`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Gamma {
    /// `1 / (d · Var(X))`, the variance over every entry of the training
    /// matrix (scikit-learn's default, `"scale"`).
    #[default]
    Scale,
    /// `1 / d` (`"auto"`).
    Auto,
    /// A fixed value, `> 0`.
    Value(f64),
}

/// A kernel `K(a, b)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kernel {
    /// `a · b`.
    Linear,
    /// `exp(−γ ‖a − b‖²)` (the default).
    Rbf(Gamma),
    /// `(γ a · b + coef0)^degree`.
    Poly {
        /// The power.
        degree: u32,
        /// `γ`.
        gamma: Gamma,
        /// The constant term.
        coef0: f64,
    },
    /// `tanh(γ a · b + coef0)`.
    Sigmoid {
        /// `γ`.
        gamma: Gamma,
        /// The constant term.
        coef0: f64,
    },
}

impl Default for Kernel {
    fn default() -> Self {
        Kernel::Rbf(Gamma::Scale)
    }
}

/// A kernel with its `γ` resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Kern {
    kind: u8,
    gamma: f64,
    coef0: f64,
    degree: i32,
}

impl Kern {
    fn new(k: Kernel, x: &Matrix) -> Result<Self> {
        let d = x.cols() as f64;
        let resolve = |g: Gamma| -> Result<f64> {
            match g {
                Gamma::Auto => Ok(1.0 / d),
                Gamma::Value(v) if v > 0.0 && v.is_finite() => Ok(v),
                Gamma::Value(_) => Err(StatError::InvalidParameter("gamma must be finite and > 0")),
                Gamma::Scale => {
                    let s = x.as_slice();
                    let n = s.len() as f64;
                    let mean = s.iter().sum::<f64>() / n;
                    let var = s.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
                    Ok(if var > 0.0 { 1.0 / (d * var) } else { 1.0 })
                }
            }
        };
        Ok(match k {
            Kernel::Linear => Self {
                kind: 0,
                gamma: 0.0,
                coef0: 0.0,
                degree: 0,
            },
            Kernel::Rbf(g) => Self {
                kind: 1,
                gamma: resolve(g)?,
                coef0: 0.0,
                degree: 0,
            },
            Kernel::Poly {
                degree,
                gamma,
                coef0,
            } => {
                if !coef0.is_finite() || degree > 64 {
                    return Err(StatError::InvalidParameter(
                        "poly kernel needs finite coef0 and degree <= 64",
                    ));
                }
                Self {
                    kind: 2,
                    gamma: resolve(gamma)?,
                    coef0,
                    degree: i32::try_from(degree)
                        .map_err(|_| StatError::InvalidParameter("degree too large"))?,
                }
            }
            Kernel::Sigmoid { gamma, coef0 } => {
                if !coef0.is_finite() {
                    return Err(StatError::InvalidParameter(
                        "sigmoid kernel needs a finite coef0",
                    ));
                }
                Self {
                    kind: 3,
                    gamma: resolve(gamma)?,
                    coef0,
                    degree: 0,
                }
            }
        })
    }

    #[inline]
    fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        match self.kind {
            0 => dot(a, b),
            1 => (-self.gamma * super::sq_dist(a, b)).exp(),
            2 => (self.gamma * dot(a, b) + self.coef0).powi(self.degree),
            _ => (self.gamma * dot(a, b) + self.coef0).tanh(),
        }
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// ---------------------------------------------------------------------------
// Kernel rows with an LRU cache.

/// Kernel rows `K(sample i, every sample)` for the samples of one problem,
/// cached up to a memory budget.
struct KernelCache<'a> {
    x: &'a Matrix,
    rows: &'a [u32],
    kern: Kern,
    m: usize,
    slots: Vec<f64>,
    /// Sample held by each slot.
    owner: Vec<u32>,
    /// Slot of each sample (`u32::MAX` if not cached).
    place: Vec<u32>,
    stamp: Vec<u64>,
    clock: u64,
}

impl<'a> KernelCache<'a> {
    fn new(x: &'a Matrix, rows: &'a [u32], kern: Kern, budget: usize) -> Result<Self> {
        let m = rows.len();
        let cap = (budget / (m.max(1) * 8)).clamp(2, m.max(2));
        Ok(Self {
            x,
            rows,
            kern,
            m,
            slots: try_vec(cap * m, 0.0)?,
            owner: try_vec(cap, u32::MAX)?,
            place: try_vec(m, u32::MAX)?,
            stamp: try_vec(cap, 0)?,
            clock: 0,
        })
    }

    /// Makes sure sample `i`'s row is cached, never evicting `keep`;
    /// returns its slot.
    fn load(&mut self, i: usize, keep: Option<usize>) -> usize {
        self.clock += 1;
        let p = self.place[i];
        if p != u32::MAX {
            self.stamp[p as usize] = self.clock;
            return p as usize;
        }
        let keep_slot = keep.map(|k| self.place[k]).unwrap_or(u32::MAX);
        let mut slot = 0;
        let mut oldest = u64::MAX;
        for (s, &t) in self.stamp.iter().enumerate() {
            if s as u32 != keep_slot && t < oldest {
                oldest = t;
                slot = s;
            }
        }
        let prev = self.owner[slot];
        if prev != u32::MAX {
            self.place[prev as usize] = u32::MAX;
        }
        self.owner[slot] = i as u32;
        self.place[i] = slot as u32;
        self.stamp[slot] = self.clock;
        let (x, rows, kern) = (self.x, self.rows, self.kern);
        let xi = x.row(rows[i] as usize);
        let out = &mut self.slots[slot * self.m..(slot + 1) * self.m];
        par::rows(out, 1, x.cols() * 2, |first, block| {
            for (j, o) in block.iter_mut().enumerate() {
                *o = kern.eval(xi, x.row(rows[first + j] as usize));
            }
        });
        slot
    }

    fn row(&self, slot: usize) -> &[f64] {
        &self.slots[slot * self.m..(slot + 1) * self.m]
    }
}

// ---------------------------------------------------------------------------
// The SMO solver (libsvm's, with Fan–Chen–Lin second-order working sets).

const TAU: f64 = 1e-12;

/// `min ½ αᵀQα + pᵀα` subject to `yᵀα = const` and `0 ≤ αₜ ≤ cₜ`, where
/// `Q_st = y_s y_t K(map s, map t)`.
struct Smo<'c, 'a> {
    cache: &'c mut KernelCache<'a>,
    map: Vec<u32>,
    y: Vec<f64>,
    p: Vec<f64>,
    c: Vec<f64>,
    alpha: Vec<f64>,
    g: Vec<f64>,
    qd: Vec<f64>,
}

struct SmoResult {
    alpha: Vec<f64>,
    rho: f64,
    iterations: usize,
    converged: bool,
}

impl Smo<'_, '_> {
    fn solve(mut self, tol: f64, max_iter: usize) -> Result<SmoResult> {
        // α starts at 0, so the gradient Qα + p starts at p.
        self.g.clone_from(&self.p);
        let mut iterations = 0;
        let mut converged = false;
        while iterations < max_iter {
            let Some((i, j)) = self.select(tol) else {
                converged = true;
                break;
            };
            iterations += 1;
            let (mi, mj) = (self.map[i] as usize, self.map[j] as usize);
            self.cache.load(mi, None);
            let sj = self.cache.load(mj, Some(mi));
            // Loading j kept i's row in place.
            let si = self.cache.place[mi] as usize;
            let (ki, kj) = (self.cache.row(si), self.cache.row(sj));
            let (yi, yj) = (self.y[i], self.y[j]);
            let (ci, cj) = (self.c[i], self.c[j]);
            let (old_i, old_j) = (self.alpha[i], self.alpha[j]);
            let qij = yi * yj * ki[mj];
            let (a, g) = (&mut self.alpha, &self.g);
            if yi != yj {
                let mut quad = self.qd[i] + self.qd[j] + 2.0 * qij;
                if quad <= 0.0 {
                    quad = TAU;
                }
                let delta = (-g[i] - g[j]) / quad;
                let diff = a[i] - a[j];
                a[i] += delta;
                a[j] += delta;
                if diff > 0.0 {
                    if a[j] < 0.0 {
                        a[j] = 0.0;
                        a[i] = diff;
                    }
                } else if a[i] < 0.0 {
                    a[i] = 0.0;
                    a[j] = -diff;
                }
                if diff > ci - cj {
                    if a[i] > ci {
                        a[i] = ci;
                        a[j] = ci - diff;
                    }
                } else if a[j] > cj {
                    a[j] = cj;
                    a[i] = cj + diff;
                }
            } else {
                let mut quad = self.qd[i] + self.qd[j] - 2.0 * qij;
                if quad <= 0.0 {
                    quad = TAU;
                }
                let delta = (g[i] - g[j]) / quad;
                let sum = a[i] + a[j];
                a[i] -= delta;
                a[j] += delta;
                if sum > ci {
                    if a[i] > ci {
                        a[i] = ci;
                        a[j] = sum - ci;
                    }
                } else if a[j] < 0.0 {
                    a[j] = 0.0;
                    a[i] = sum;
                }
                if sum > cj {
                    if a[j] > cj {
                        a[j] = cj;
                        a[i] = sum - cj;
                    }
                } else if a[i] < 0.0 {
                    a[i] = 0.0;
                    a[j] = sum;
                }
            }
            let (di, dj) = ((a[i] - old_i) * yi, (a[j] - old_j) * yj);
            let (map, y) = (&self.map, &self.y);
            par::rows(&mut self.g, 1, 4, |first, block| {
                for (t, gt) in block.iter_mut().enumerate() {
                    let k = first + t;
                    let mk = map[k] as usize;
                    *gt += y[k] * (ki[mk] * di + kj[mk] * dj);
                }
            });
        }
        let rho = self.rho();
        Ok(SmoResult {
            alpha: self.alpha,
            rho,
            iterations,
            converged,
        })
    }

    #[inline]
    fn upper(&self, t: usize) -> bool {
        self.alpha[t] >= self.c[t]
    }

    #[inline]
    fn lower(&self, t: usize) -> bool {
        self.alpha[t] <= 0.0
    }

    /// The working pair, or `None` when the KKT gap is below `tol`.
    fn select(&mut self, tol: f64) -> Option<(usize, usize)> {
        let l = self.y.len();
        let mut gmax = f64::NEG_INFINITY;
        let mut imax = usize::MAX;
        for t in 0..l {
            if self.y[t] > 0.0 {
                if !self.upper(t) && -self.g[t] >= gmax {
                    gmax = -self.g[t];
                    imax = t;
                }
            } else if !self.lower(t) && self.g[t] >= gmax {
                gmax = self.g[t];
                imax = t;
            }
        }
        if imax == usize::MAX {
            return None;
        }
        let i = imax;
        let mi = self.map[i] as usize;
        let si = self.cache.load(mi, None);
        let ki = self.cache.row(si);
        let yi = self.y[i];
        let qdi = self.qd[i];
        let mut gmax2 = f64::NEG_INFINITY;
        let mut jmin = usize::MAX;
        let mut best = f64::INFINITY;
        for t in 0..l {
            let qit = yi * self.y[t] * ki[self.map[t] as usize];
            if self.y[t] > 0.0 {
                if !self.lower(t) {
                    let grad_diff = gmax + self.g[t];
                    if self.g[t] >= gmax2 {
                        gmax2 = self.g[t];
                    }
                    if grad_diff > 0.0 {
                        let quad = qdi + self.qd[t] - 2.0 * yi * qit;
                        let obj = -(grad_diff * grad_diff) / if quad > 0.0 { quad } else { TAU };
                        if obj <= best {
                            jmin = t;
                            best = obj;
                        }
                    }
                }
            } else if !self.upper(t) {
                let grad_diff = gmax - self.g[t];
                if -self.g[t] >= gmax2 {
                    gmax2 = -self.g[t];
                }
                if grad_diff > 0.0 {
                    let quad = qdi + self.qd[t] + 2.0 * yi * qit;
                    let obj = -(grad_diff * grad_diff) / if quad > 0.0 { quad } else { TAU };
                    if obj <= best {
                        jmin = t;
                        best = obj;
                    }
                }
            }
        }
        if gmax + gmax2 < tol || jmin == usize::MAX {
            return None;
        }
        Some((i, jmin))
    }

    /// The offset `ρ`: the mean of `y·G` over free variables, else the
    /// middle of the feasible interval.
    fn rho(&self) -> f64 {
        let (mut ub, mut lb) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut free, mut sum) = (0usize, 0.0);
        for t in 0..self.y.len() {
            let yg = self.y[t] * self.g[t];
            if self.upper(t) {
                if self.y[t] < 0.0 {
                    ub = ub.min(yg);
                } else {
                    lb = lb.max(yg);
                }
            } else if self.lower(t) {
                if self.y[t] > 0.0 {
                    ub = ub.min(yg);
                } else {
                    lb = lb.max(yg);
                }
            } else {
                free += 1;
                sum += yg;
            }
        }
        if free > 0 {
            sum / free as f64
        } else {
            (ub + lb) / 2.0
        }
    }
}

/// A dual problem for [`smo`]: variable `t` is sample `map[t]` with sign
/// `y[t]`, linear term `p[t]` and upper bound `c[t]`.
struct Dual {
    map: Vec<u32>,
    y: Vec<f64>,
    p: Vec<f64>,
    c: Vec<f64>,
}

fn smo(
    x: &Matrix,
    rows: &[u32],
    kern: Kern,
    budget: usize,
    dual: Dual,
    tol: f64,
    max_iter: usize,
) -> Result<SmoResult> {
    let Dual { map, y, p, c } = dual;
    let l = y.len();
    let mut cache = KernelCache::new(x, rows, kern, budget)?;
    let mut qd = try_vec(l, 0.0)?;
    for (q, &m) in qd.iter_mut().zip(&map) {
        let r = x.row(rows[m as usize] as usize);
        *q = kern.eval(r, r);
    }
    let solver = Smo {
        cache: &mut cache,
        map,
        y,
        p,
        c,
        alpha: try_vec(l, 0.0)?,
        g: try_vec(l, 0.0)?,
        qd,
    };
    solver.solve(tol, max_iter)
}

// ---------------------------------------------------------------------------
// Shared settings.

#[derive(Debug, Clone, Copy, PartialEq)]
struct SvmParams {
    c: f64,
    kernel: Kernel,
    tol: f64,
    max_iter: Option<usize>,
    cache_mb: usize,
}

impl SvmParams {
    fn check(&self) -> Result<()> {
        if !(self.c > 0.0 && self.c.is_finite()) {
            return Err(StatError::InvalidParameter("C must be finite and > 0"));
        }
        if !(self.tol > 0.0 && self.tol.is_finite()) {
            return Err(StatError::InvalidParameter("tol must be finite and > 0"));
        }
        if self.max_iter == Some(0) || self.cache_mb == 0 {
            return Err(StatError::InvalidParameter(
                "max_iter and cache size must be >= 1",
            ));
        }
        Ok(())
    }

    fn max_iter(&self, l: usize) -> usize {
        self.max_iter.unwrap_or_else(|| (100 * l).max(10_000_000))
    }
}

macro_rules! svm_setters {
    () => {
        /// The penalty on margin violations (default 1).
        pub fn c(mut self, c: f64) -> Self {
            self.params.c = c;
            self
        }

        /// The kernel (default RBF with `γ = "scale"`).
        pub fn kernel(mut self, k: Kernel) -> Self {
            self.params.kernel = k;
            self
        }

        /// Stops when the KKT violation falls below this (default `1e-3`).
        pub fn tol(mut self, tol: f64) -> Self {
            self.params.tol = tol;
            self
        }

        /// The most SMO iterations (default `max(10⁷, 100·n)`).
        pub fn max_iter(mut self, n: usize) -> Self {
            self.params.max_iter = Some(n);
            self
        }

        /// Kernel cache size in MiB (default 200).
        pub fn cache_size(mut self, mb: usize) -> Self {
            self.params.cache_mb = mb;
            self
        }
    };
}

const DEFAULT: SvmParams = SvmParams {
    c: 1.0,
    kernel: Kernel::Rbf(Gamma::Scale),
    tol: 1e-3,
    max_iter: None,
    cache_mb: 200,
};

// ---------------------------------------------------------------------------
// SVC

/// A kernel support vector classifier, like scikit-learn's `SVC` (libsvm):
/// C-SVM trained by SMO with second-order working-set selection and a
/// kernel-row cache; more than two classes are handled one-vs-one, with
/// voting.
///
/// Training is `O(n²)` to `O(n³)` in kernel evaluations, so it suits up to
/// tens of thousands of rows; [`LinearSvc`] scales to millions for a linear
/// boundary.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{Predict, Svc};
///
/// // XOR is not linearly separable; the RBF kernel separates it.
/// let x = Matrix::from_rows(&[vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]]).unwrap();
/// let y = [0, 1, 1, 0];
/// let m = Svc::new().c(100.0).fit(&x, &y).unwrap();
/// assert_eq!(m.predict(&x).unwrap(), y);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Svc {
    params: SvmParams,
    class_weight: Vec<f64>,
    probability: bool,
}

impl Default for Svc {
    fn default() -> Self {
        Self::new()
    }
}

impl Svc {
    /// `C = 1`, RBF kernel with `γ = "scale"`, `tol = 1e-3`.
    pub fn new() -> Self {
        Self {
            params: DEFAULT,
            class_weight: Vec::new(),
            probability: false,
        }
    }

    svm_setters!();

    /// Also learns class probabilities, as libsvm and scikit-learn's
    /// `probability=True` do: for each pair of classes, a Platt sigmoid
    /// fitted (libsvm's Newton method) to decision values from an internal
    /// 5-fold cross-validation, coupled across pairs by Wu, Lin and Weng's
    /// (2004) method. The folds come from a fixed random stream, so fits
    /// are reproducible. Costs five extra fits per pair.
    pub fn probability(mut self, on: bool) -> Self {
        self.probability = on;
        self
    }

    /// Multiplies `C` for the rows of class `k` by `weights[k]`.
    pub fn class_weight(mut self, weights: &[f64]) -> Self {
        self.class_weight = weights.to_vec();
        self
    }

    /// Fits the classifier to rows `x` with labels `y` in `0..k`.
    pub fn fit(&self, x: &Matrix, y: &[usize]) -> Result<FittedSvc> {
        self.params.check()?;
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        if x.rows() >= u32::MAX as usize {
            return Err(StatError::InvalidParameter("at most 2^32 - 2 rows"));
        }
        let k = count_classes(y)?;
        if !self.class_weight.is_empty() {
            check_len(k, self.class_weight.len())?;
            if self
                .class_weight
                .iter()
                .any(|w| !(*w > 0.0 && w.is_finite()))
            {
                return Err(StatError::InvalidParameter(
                    "class weights must be finite and > 0",
                ));
            }
        }
        let kern = Kern::new(self.params.kernel, x)?;
        let budget = self.params.cache_mb.saturating_mul(1 << 20);
        // Rows of each class, in row order.
        let mut by_class: Vec<Vec<u32>> = vec![Vec::new(); k];
        for (i, &c) in y.iter().enumerate() {
            by_class[c].push(i as u32);
        }
        if by_class.iter().any(Vec::is_empty) {
            return Err(StatError::InvalidParameter(
                "every class 0..k must have rows",
            ));
        }
        let pairs = k * (k - 1) / 2;
        // coef[row][other class index] and whether the row is a support vector.
        let mut coef = try_vec(x.rows() * (k - 1), 0.0)?;
        let mut is_sv = try_vec(x.rows(), false)?;
        let mut rho = Vec::with_capacity(pairs);
        let (mut prob_a, mut prob_b) = (Vec::new(), Vec::new());
        let mut iterations = 0;
        let mut converged = true;
        for a in 0..k {
            for b in a + 1..k {
                let rows: Vec<u32> = by_class[a].iter().chain(&by_class[b]).copied().collect();
                let l = rows.len();
                let na = by_class[a].len();
                let w = |c: usize| self.class_weight.get(c).copied().unwrap_or(1.0);
                let yv: Vec<f64> = (0..l).map(|t| if t < na { 1.0 } else { -1.0 }).collect();
                let cv: Vec<f64> = (0..l)
                    .map(|t| self.params.c * w(if t < na { a } else { b }))
                    .collect();
                let r = smo(
                    x,
                    &rows,
                    kern,
                    budget,
                    Dual {
                        map: (0..l as u32).collect(),
                        y: yv.clone(),
                        p: try_vec(l, -1.0)?,
                        c: cv.clone(),
                    },
                    self.params.tol,
                    self.params.max_iter(l),
                )?;
                iterations += r.iterations;
                converged &= r.converged;
                rho.push(r.rho);
                if self.probability {
                    let (pa, pb) =
                        self.platt(x, &rows, &yv, &cv, kern, budget, (a * k + b) as u64)?;
                    prob_a.push(pa);
                    prob_b.push(pb);
                }
                for (t, &al) in r.alpha.iter().enumerate() {
                    if al > 0.0 {
                        let row = rows[t] as usize;
                        is_sv[row] = true;
                        // libsvm's layout: a row of class a keeps its
                        // coefficient for class b at column b − 1 (b > a),
                        // a row of class b at column a.
                        let (col, sign) = if t < na { (b - 1, 1.0) } else { (a, -1.0) };
                        coef[row * (k - 1) + col] = sign * al;
                    }
                }
            }
        }
        // Gather the support vectors, grouped by class.
        let d = x.cols();
        let mut sv_rows = Vec::new();
        let mut sv_class = Vec::new();
        for (c, rows) in by_class.iter().enumerate() {
            for &r in rows {
                if is_sv[r as usize] {
                    sv_rows.push(r as usize);
                    sv_class.push(c as u32);
                }
            }
        }
        let mut sv = Matrix::try_zeros(sv_rows.len(), d)?;
        let mut dual = Matrix::try_zeros(sv_rows.len(), k - 1)?;
        for (s, &r) in sv_rows.iter().enumerate() {
            sv.row_mut(s).copy_from_slice(x.row(r));
            dual.row_mut(s)
                .copy_from_slice(&coef[r * (k - 1)..(r + 1) * (k - 1)]);
        }
        Ok(FittedSvc {
            kern,
            sv,
            sv_class,
            dual,
            rho,
            n_classes: k,
            support: sv_rows,
            iterations,
            converged,
            prob_a,
            prob_b,
        })
    }

    /// Platt's `(A, B)` for one pair from 5-fold cross-validated decision
    /// values (libsvm's `svm_binary_svc_probability`).
    #[allow(clippy::too_many_arguments)]
    fn platt(
        &self,
        x: &Matrix,
        rows: &[u32],
        y: &[f64],
        c: &[f64],
        kern: Kern,
        budget: usize,
        stream: u64,
    ) -> Result<(f64, f64)> {
        const FOLDS: usize = 5;
        let l = rows.len();
        let mut perm: Vec<u32> = (0..l as u32).collect();
        crate::random::Rng::stream(0x0070_6c61_7474, stream).shuffle(&mut perm);
        let mut dec = try_vec(l, 0.0)?;
        for f in 0..FOLDS {
            let (lo, hi) = (f * l / FOLDS, (f + 1) * l / FOLDS);
            let train: Vec<u32> = perm[..lo].iter().chain(&perm[hi..]).copied().collect();
            let pos = train.iter().filter(|&&t| y[t as usize] > 0.0).count();
            let neg = train.len() - pos;
            if pos == 0 || neg == 0 {
                // One class only: libsvm's constant decisions.
                let v = if pos > 0 {
                    1.0
                } else if neg > 0 {
                    -1.0
                } else {
                    0.0
                };
                for &t in &perm[lo..hi] {
                    dec[t as usize] = v;
                }
                continue;
            }
            let sub: Vec<u32> = train.iter().map(|&t| rows[t as usize]).collect();
            let m = train.len();
            let r = smo(
                x,
                &sub,
                kern,
                budget,
                Dual {
                    map: (0..m as u32).collect(),
                    y: train.iter().map(|&t| y[t as usize]).collect(),
                    p: try_vec(m, -1.0)?,
                    c: train.iter().map(|&t| c[t as usize]).collect(),
                },
                self.params.tol,
                self.params.max_iter(m),
            )?;
            for &t in &perm[lo..hi] {
                let xt = x.row(rows[t as usize] as usize);
                let mut v = -r.rho;
                for (s, &al) in r.alpha.iter().enumerate() {
                    if al > 0.0 {
                        v += al * y[train[s] as usize] * kern.eval(x.row(sub[s] as usize), xt);
                    }
                }
                dec[t as usize] = v;
            }
        }
        Ok(sigmoid_train(&dec, y))
    }
}

/// A fitted [`Svc`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedSvc {
    kern: Kern,
    sv: Matrix,
    sv_class: Vec<u32>,
    /// libsvm's `sv_coef`, one row per support vector, `k − 1` columns.
    dual: Matrix,
    rho: Vec<f64>,
    n_classes: usize,
    support: Vec<usize>,
    iterations: usize,
    converged: bool,
    prob_a: Vec<f64>,
    prob_b: Vec<f64>,
}

/// libsvm's `sigmoid_train`: Platt's `P(y = 1 | f) = 1 / (1 + exp(A f + B))`
/// fitted by Newton's method with backtracking, on targets smoothed by
/// the class counts.
fn sigmoid_train(dec: &[f64], y: &[f64]) -> (f64, f64) {
    let prior1 = y.iter().filter(|&&v| v > 0.0).count() as f64;
    let prior0 = y.len() as f64 - prior1;
    let (max_iter, min_step, sigma, eps) = (100, 1e-10, 1e-12, 1e-5);
    let hi = (prior1 + 1.0) / (prior1 + 2.0);
    let lo = 1.0 / (prior0 + 2.0);
    let target = |v: f64| if v > 0.0 { hi } else { lo };
    let fval_at = |a: f64, b: f64| {
        dec.iter()
            .zip(y)
            .map(|(&f, &v)| {
                let t = target(v);
                let z = f * a + b;
                if z >= 0.0 {
                    t * z + (-z).exp().ln_1p()
                } else {
                    (t - 1.0) * z + z.exp().ln_1p()
                }
            })
            .sum::<f64>()
    };
    let (mut a, mut b) = (0.0, ((prior0 + 1.0) / (prior1 + 1.0)).ln());
    let mut fval = fval_at(a, b);
    for _ in 0..max_iter {
        let (mut h11, mut h22, mut h21, mut g1, mut g2) = (sigma, sigma, 0.0, 0.0, 0.0);
        for (&f, &v) in dec.iter().zip(y) {
            let z = f * a + b;
            let (p, q) = if z >= 0.0 {
                let e = (-z).exp();
                (e / (1.0 + e), 1.0 / (1.0 + e))
            } else {
                let e = z.exp();
                (1.0 / (1.0 + e), e / (1.0 + e))
            };
            let d2 = p * q;
            h11 += f * f * d2;
            h22 += d2;
            h21 += f * d2;
            let d1 = target(v) - p;
            g1 += f * d1;
            g2 += d1;
        }
        if g1.abs() < eps && g2.abs() < eps {
            break;
        }
        let det = h11 * h22 - h21 * h21;
        let da = -(h22 * g1 - h21 * g2) / det;
        let db = -(-h21 * g1 + h11 * g2) / det;
        let gd = g1 * da + g2 * db;
        let mut step = 1.0;
        while step >= min_step {
            let (na, nb) = (a + step * da, b + step * db);
            let nf = fval_at(na, nb);
            if nf < fval + 1e-4 * step * gd {
                a = na;
                b = nb;
                fval = nf;
                break;
            }
            step /= 2.0;
        }
        if step < min_step {
            break;
        }
    }
    (a, b)
}

/// libsvm's `multiclass_probability`: the class probabilities `p` most
/// consistent with the pairwise ones `r` (`k × k`, `r[i][j] = P(i | i or
/// j)`), Wu, Lin and Weng's (2004) second method. `q` is `k × k` scratch
/// and `qp` `k`.
fn couple(k: usize, r: &[f64], p: &mut [f64], q: &mut [f64], qp: &mut [f64]) {
    let max_iter = 100.max(k);
    let eps = 0.005 / k as f64;
    for t in 0..k {
        p[t] = 1.0 / k as f64;
        q[t * k + t] = 0.0;
        for j in 0..t {
            q[t * k + t] += r[j * k + t] * r[j * k + t];
            q[t * k + j] = q[j * k + t];
        }
        for j in t + 1..k {
            q[t * k + t] += r[j * k + t] * r[j * k + t];
            q[t * k + j] = -r[j * k + t] * r[t * k + j];
        }
    }
    for _ in 0..max_iter {
        let mut pqp = 0.0;
        for t in 0..k {
            qp[t] = (0..k).map(|j| q[t * k + j] * p[j]).sum();
            pqp += p[t] * qp[t];
        }
        let max_error = qp.iter().map(|v| (v - pqp).abs()).fold(0.0, f64::max);
        if max_error < eps {
            break;
        }
        for t in 0..k {
            let diff = (-qp[t] + pqp) / q[t * k + t];
            p[t] += diff;
            pqp = (pqp + diff * (diff * q[t * k + t] + 2.0 * qp[t])) / (1.0 + diff) / (1.0 + diff);
            for j in 0..k {
                qp[j] = (qp[j] + diff * q[t * k + j]) / (1.0 + diff);
                p[j] /= 1.0 + diff;
            }
        }
    }
}

impl FittedSvc {
    /// The support vectors, one per row, grouped by class.
    pub fn support_vectors(&self) -> &Matrix {
        &self.sv
    }

    /// The training row of each support vector.
    pub fn support(&self) -> &[usize] {
        &self.support
    }

    /// `αᵢ yᵢ` of each support vector for each of the other classes
    /// (scikit-learn's `dual_coef_`, transposed).
    pub fn dual_coef(&self) -> &Matrix {
        &self.dual
    }

    /// The intercept `−ρ` of each one-vs-one classifier, in the order
    /// (0,1), (0,2), …, (1,2), …
    pub fn intercepts(&self) -> Vec<f64> {
        self.rho.iter().map(|r| -r).collect()
    }

    /// Total SMO iterations, and whether every subproblem converged.
    pub fn iterations(&self) -> (usize, bool) {
        (self.iterations, self.converged)
    }

    /// The one-vs-one decision values of one row into `dec` (`k(k−1)/2`
    /// values; positive favours the lower class of the pair).
    #[inline]
    fn decisions(&self, row: &[f64], dec: &mut [f64]) {
        let k = self.n_classes;
        dec.iter_mut().zip(&self.rho).for_each(|(d, r)| *d = -r);
        for s in 0..self.sv.rows() {
            let kv = self.kern.eval(row, self.sv.row(s));
            let a = self.sv_class[s] as usize;
            let coefs = self.dual.row(s);
            for b in 0..k {
                if b == a {
                    continue;
                }
                let (lo, hi) = (a.min(b), a.max(b));
                let p = lo * (2 * k - lo - 1) / 2 + (hi - lo - 1);
                let col = if b > a { b - 1 } else { b };
                dec[p] += coefs[col] * kv;
            }
        }
    }

    /// The signed distance-like score of one row for a two-class model:
    /// positive means class 1 (scikit-learn's `decision_function`).
    pub fn decision_function_one(&self, row: &[f64]) -> Result<f64> {
        if self.n_classes != 2 {
            return Err(StatError::InvalidParameter(
                "decision_function_one needs two classes",
            ));
        }
        check_len(self.sv.cols(), row.len())?;
        check_finite(row)?;
        let mut d = [0.0];
        self.decisions(row, &mut d);
        Ok(-d[0])
    }
}

impl super::PredictProba for FittedSvc {
    fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// Class probabilities from Platt scaling and pairwise coupling; needs
    /// a fit with [`Svc::probability`].
    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        if self.prob_a.is_empty() {
            return Err(StatError::InvalidParameter(
                "fit with probability(true) for probabilities",
            ));
        }
        check_predict(x, self.sv.cols())?;
        let k = self.n_classes;
        super::check_out(out, x.rows(), k)?;
        let pairs = k * (k - 1) / 2;
        let failed = AtomicBool::new(false);
        par::rows(
            out.as_mut_slice(),
            k,
            self.sv.rows() * self.sv.cols(),
            |first, block| {
                let res = with_scratch(pairs + 2 * k * k + k, 0.0, |buf| {
                    let (dec, rest) = buf.split_at_mut(pairs);
                    let (r, rest) = rest.split_at_mut(k * k);
                    let (q, qp) = rest.split_at_mut(k * k);
                    for (j, o) in block.chunks_exact_mut(k).enumerate() {
                        self.decisions(x.row(first + j), dec);
                        let mut p = 0;
                        for a in 0..k {
                            for b in a + 1..k {
                                let z = dec[p] * self.prob_a[p] + self.prob_b[p];
                                let s = if z >= 0.0 {
                                    (-z).exp() / (1.0 + (-z).exp())
                                } else {
                                    1.0 / (1.0 + z.exp())
                                };
                                let s = s.clamp(1e-7, 1.0 - 1e-7);
                                r[a * k + b] = s;
                                r[b * k + a] = 1.0 - s;
                                p += 1;
                            }
                        }
                        couple(k, r, o, q, qp);
                    }
                });
                if res.is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
            },
        );
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        Ok(())
    }
}

impl Predict for FittedSvc {
    type Output = usize;
    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_predict(x, self.sv.cols())?;
        check_len(x.rows(), out.len())?;
        let k = self.n_classes;
        let pairs = k * (k - 1) / 2;
        let failed = AtomicBool::new(false);
        par::rows(out, 1, self.sv.rows() * self.sv.cols(), |first, block| {
            let r = with_scratch(pairs + k, 0.0, |buf| {
                let (dec, votes) = buf.split_at_mut(pairs);
                for (j, o) in block.iter_mut().enumerate() {
                    self.decisions(x.row(first + j), dec);
                    votes.iter_mut().for_each(|v| *v = 0.0);
                    let mut p = 0;
                    for a in 0..k {
                        for b in a + 1..k {
                            if dec[p] > 0.0 {
                                votes[a] += 1.0;
                            } else {
                                votes[b] += 1.0;
                            }
                            p += 1;
                        }
                    }
                    *o = super::argmax(votes);
                }
            });
            if r.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        });
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// SVR

/// Epsilon-insensitive support vector regression, like scikit-learn's
/// `SVR` (libsvm), trained by the same SMO solver.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{Kernel, Predict, Svr};
///
/// let x = Matrix::from_rows(&(0..20).map(|i| vec![i as f64]).collect::<Vec<_>>()).unwrap();
/// let y: Vec<f64> = (0..20).map(|i| 2.0 * i as f64 + 1.0).collect();
/// let m = Svr::new().kernel(Kernel::Linear).c(100.0).epsilon(0.01).fit(&x, &y).unwrap();
/// let p = m.predict(&x).unwrap();
/// assert!(p.iter().zip(&y).all(|(a, b)| (a - b).abs() < 0.02));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Svr {
    params: SvmParams,
    epsilon: f64,
}

impl Default for Svr {
    fn default() -> Self {
        Self::new()
    }
}

impl Svr {
    /// `C = 1`, `ε = 0.1`, RBF kernel with `γ = "scale"`.
    pub fn new() -> Self {
        Self {
            params: DEFAULT,
            epsilon: 0.1,
        }
    }

    svm_setters!();

    /// The width of the tube in which errors cost nothing (default 0.1).
    pub fn epsilon(mut self, e: f64) -> Self {
        self.epsilon = e;
        self
    }

    /// Fits to rows `x` with targets `y`.
    pub fn fit(&self, x: &Matrix, y: &[f64]) -> Result<FittedSvr> {
        self.params.check()?;
        if !(self.epsilon >= 0.0 && self.epsilon.is_finite()) {
            return Err(StatError::InvalidParameter(
                "epsilon must be finite and >= 0",
            ));
        }
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        check_finite(y)?;
        let n = x.rows();
        if n >= (u32::MAX / 2) as usize {
            return Err(StatError::InvalidParameter("at most 2^31 - 1 rows"));
        }
        let kern = Kern::new(self.params.kernel, x)?;
        let rows: Vec<u32> = (0..n as u32).collect();
        let l = 2 * n;
        let map: Vec<u32> = (0..l).map(|t| (t % n) as u32).collect();
        let yv: Vec<f64> = (0..l).map(|t| if t < n { 1.0 } else { -1.0 }).collect();
        let p: Vec<f64> = (0..l)
            .map(|t| {
                if t < n {
                    self.epsilon - y[t]
                } else {
                    self.epsilon + y[t - n]
                }
            })
            .collect();
        let r = smo(
            x,
            &rows,
            kern,
            self.params.cache_mb.saturating_mul(1 << 20),
            Dual {
                map,
                y: yv,
                p,
                c: try_vec(l, self.params.c)?,
            },
            self.params.tol,
            self.params.max_iter(l),
        )?;
        let mut support = Vec::new();
        let mut coef = Vec::new();
        for i in 0..n {
            let beta = r.alpha[i] - r.alpha[i + n];
            if beta != 0.0 {
                support.push(i);
                coef.push(beta);
            }
        }
        let mut sv = Matrix::try_zeros(support.len(), x.cols())?;
        for (s, &i) in support.iter().enumerate() {
            sv.row_mut(s).copy_from_slice(x.row(i));
        }
        Ok(FittedSvr {
            kern,
            sv,
            coef,
            intercept: -r.rho,
            support,
            iterations: r.iterations,
            converged: r.converged,
        })
    }
}

/// A fitted [`Svr`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedSvr {
    kern: Kern,
    sv: Matrix,
    coef: Vec<f64>,
    intercept: f64,
    support: Vec<usize>,
    iterations: usize,
    converged: bool,
}

impl FittedSvr {
    /// The support vectors, one per row.
    pub fn support_vectors(&self) -> &Matrix {
        &self.sv
    }

    /// The training row of each support vector.
    pub fn support(&self) -> &[usize] {
        &self.support
    }

    /// `αᵢ − αᵢ*` of each support vector (`dual_coef_`).
    pub fn dual_coef(&self) -> &[f64] {
        &self.coef
    }

    /// The intercept.
    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    /// SMO iterations, and whether the solver converged.
    pub fn iterations(&self) -> (usize, bool) {
        (self.iterations, self.converged)
    }

    #[inline]
    fn value(&self, row: &[f64]) -> f64 {
        let mut s = self.intercept;
        for (i, c) in self.coef.iter().enumerate() {
            s += c * self.kern.eval(row, self.sv.row(i));
        }
        s
    }

    /// The prediction for one row.
    pub fn predict_one(&self, row: &[f64]) -> Result<f64> {
        check_len(self.sv.cols(), row.len())?;
        check_finite(row)?;
        Ok(self.value(row))
    }
}

impl Predict for FittedSvr {
    type Output = f64;
    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.sv.cols())?;
        check_len(x.rows(), out.len())?;
        par::rows(out, 1, self.sv.rows() * self.sv.cols(), |first, block| {
            for (j, o) in block.iter_mut().enumerate() {
                *o = self.value(x.row(first + j));
            }
        });
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Linear SVC by dual coordinate descent.

/// The loss of a [`LinearSvc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SvcLoss {
    /// `max(0, 1 − y·f)` (L1-loss SVM).
    Hinge,
    /// `max(0, 1 − y·f)²` (L2-loss SVM, the default).
    #[default]
    SquaredHinge,
}

/// A linear support vector classifier, like scikit-learn's `LinearSVC`
/// (liblinear) with L2 regularization, one-vs-rest for more than two
/// classes. The intercept is learned as the weight of a constant feature
/// `intercept_scaling`, and so is regularized, as in liblinear.
///
/// Two solvers reach the same optimum ([`LinearSvcSolver`]): Newton's
/// method on the primal, with the exact generalized Hessian, which
/// converges in a handful of `O(n·d²)` passes run in parallel over rows;
/// and the dual coordinate descent of Hsieh et al. (2008) with shrinking,
/// whose one-vs-rest problems run in parallel. The default picks the
/// primal for the squared hinge when there are more rows than features.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{LinearSvc, Predict};
/// use ferrostat::random::Rng;
///
/// let x = Matrix::from_rows(&[vec![0.0, 0.0], vec![1.0, 0.5], vec![0.5, 1.0], vec![4.0, 4.0], vec![5.0, 4.5], vec![4.5, 5.0]]).unwrap();
/// let y = [0, 0, 0, 1, 1, 1];
/// let m = LinearSvc::new().fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
/// assert_eq!(m.predict(&x).unwrap(), y);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearSvc {
    c: f64,
    loss: SvcLoss,
    tol: f64,
    max_iter: usize,
    fit_intercept: bool,
    intercept_scaling: f64,
    solver: LinearSvcSolver,
}

/// How [`LinearSvc`] solves its problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearSvcSolver {
    /// The primal for the squared hinge with more rows than features (up
    /// to 511 features), the dual otherwise, like scikit-learn's
    /// `dual="auto"`.
    #[default]
    Auto,
    /// Dual coordinate descent with shrinking.
    Dual,
    /// Newton's method on the primal (squared hinge only).
    Primal,
}

impl Default for LinearSvc {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearSvc {
    /// `C = 1`, squared hinge, `tol = 1e-4`, at most 1000 epochs, with an
    /// intercept.
    pub fn new() -> Self {
        Self {
            c: 1.0,
            loss: SvcLoss::SquaredHinge,
            tol: 1e-4,
            max_iter: 1000,
            fit_intercept: true,
            intercept_scaling: 1.0,
            solver: LinearSvcSolver::Auto,
        }
    }

    /// The solver (default [`LinearSvcSolver::Auto`]).
    pub fn solver(mut self, s: LinearSvcSolver) -> Self {
        self.solver = s;
        self
    }

    /// The penalty on margin violations.
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    /// The loss.
    pub fn loss(mut self, l: SvcLoss) -> Self {
        self.loss = l;
        self
    }

    /// Stops when the projected-gradient spread falls below this.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// The most epochs.
    pub fn max_iter(mut self, n: usize) -> Self {
        self.max_iter = n;
        self
    }

    /// Whether to learn an intercept (default `true`).
    pub fn fit_intercept(mut self, on: bool) -> Self {
        self.fit_intercept = on;
        self
    }

    /// The value of the constant feature whose weight is the intercept.
    pub fn intercept_scaling(mut self, s: f64) -> Self {
        self.intercept_scaling = s;
        self
    }

    /// Fits to rows `x` with labels `y` in `0..k`. `rng` orders the
    /// coordinates in each epoch.
    pub fn fit(&self, x: &Matrix, y: &[usize], rng: &mut Rng) -> Result<FittedLinearSvc> {
        if !(self.c > 0.0 && self.c.is_finite())
            || !(self.tol > 0.0 && self.tol.is_finite())
            || self.max_iter == 0
        {
            return Err(StatError::InvalidParameter(
                "C and tol must be > 0 and max_iter >= 1",
            ));
        }
        if !(self.intercept_scaling > 0.0 && self.intercept_scaling.is_finite()) {
            return Err(StatError::InvalidParameter("intercept_scaling must be > 0"));
        }
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        let k = count_classes(y)?;
        let (n, d) = x.shape();
        let bias = if self.fit_intercept {
            self.intercept_scaling
        } else {
            0.0
        };
        let m = d + 1;
        let primal = match self.solver {
            LinearSvcSolver::Primal => {
                if self.loss == SvcLoss::Hinge {
                    return Err(StatError::InvalidParameter(
                        "the primal solver needs the squared hinge loss",
                    ));
                }
                true
            }
            LinearSvcSolver::Dual => false,
            LinearSvcSolver::Auto => {
                self.loss == SvcLoss::SquaredHinge && n >= m && m <= PRIMAL_MAX_FEATURES
            }
        };
        let problems = if k == 2 { 1 } else { k };
        let key = rng.next_u64();
        let job = Linear {
            x,
            y,
            bias,
            c: self.c,
            tol: self.tol,
            max_iter: self.max_iter,
            k,
        };
        let mut coef = Matrix::try_zeros(problems, d)?;
        let mut intercepts = try_vec(problems, 0.0)?;
        let mut epochs = 0;
        let mut converged = true;
        let mut w = try_vec(m, 0.0)?;
        if primal {
            // Newton parallelizes over rows, so problems run in turn.
            let mut work = PrimalWork::new(n, m)?;
            for p in 0..problems {
                let (it, done) = job.primal(p, &mut work, &mut w)?;
                epochs += it;
                converged &= done;
                coef.row_mut(p).copy_from_slice(&w[..d]);
                intercepts[p] = w[d] * bias;
            }
        } else {
            // Coordinate descent is sequential, so problems run side by
            // side, each on its own random stream; a worker keeps its
            // buffers across the problems it takes.
            let qd = job.dual_diagonal(self.loss)?;
            let workers = problems.min(looma::current_num_threads().max(1));
            let mut slots = Vec::new();
            slots
                .try_reserve_exact(workers)
                .map_err(|_| StatError::InvalidParameter("out of memory"))?;
            for _ in 0..workers {
                slots.push(DualWork::new(n, m)?);
            }
            let job = &job;
            let qd = &qd;
            let loss = self.loss;
            slots.par_iter_mut().enumerate().for_each(|(j, work)| {
                let mut p = j;
                while p < problems {
                    let (it, done) = job.dual(p, loss, qd, work, Rng::stream(key, p as u64));
                    work.results.push((p, it, done, work.w.clone()));
                    p += workers;
                }
            });
            for work in &slots {
                for (p, it, done, w) in &work.results {
                    epochs += it;
                    converged &= done;
                    coef.row_mut(*p).copy_from_slice(&w[..d]);
                    intercepts[*p] = w[d] * bias;
                }
            }
        }
        Ok(FittedLinearSvc {
            coef,
            intercepts,
            n_classes: k,
            epochs,
            converged,
        })
    }
}

/// Above this many features (plus the intercept) the automatic choice
/// stays with the dual: the primal Newton step solves a dense system of
/// that order.
const PRIMAL_MAX_FEATURES: usize = 512;

/// One linear SVM training set.
struct Linear<'a> {
    x: &'a Matrix,
    y: &'a [usize],
    bias: f64,
    c: f64,
    tol: f64,
    max_iter: usize,
    k: usize,
}

/// Buffers of the dual solver.
struct DualWork {
    alpha: Vec<f64>,
    w: Vec<f64>,
    order: Vec<u32>,
    results: Vec<(usize, usize, bool, Vec<f64>)>,
}

impl DualWork {
    fn new(n: usize, m: usize) -> Result<Self> {
        Ok(Self {
            alpha: try_vec(n, 0.0)?,
            w: try_vec(m, 0.0)?,
            order: (0..n as u32).collect(),
            results: Vec::new(),
        })
    }
}

/// Buffers of the primal solver: margins `o = Zw`, directions `q = Zs`.
struct PrimalWork {
    o: Vec<f64>,
    q: Vec<f64>,
}

impl PrimalWork {
    fn new(n: usize, _m: usize) -> Result<Self> {
        Ok(Self {
            o: try_vec(n, 0.0)?,
            q: try_vec(n, 0.0)?,
        })
    }
}

impl Linear<'_> {
    /// `±1` of row `i` for problem `p`.
    #[inline]
    fn sign(&self, p: usize, i: usize) -> f64 {
        let positive = if self.k == 2 { 1 } else { p };
        if self.y[i] == positive {
            1.0
        } else {
            -1.0
        }
    }

    /// `zᵢ·v` with `zᵢ = [xᵢ, bias]`.
    #[inline]
    fn zdot(&self, i: usize, v: &[f64]) -> f64 {
        let d = self.x.cols();
        dot(&v[..d], self.x.row(i)) + v[d] * self.bias
    }

    /// `Qᵢᵢ = ‖zᵢ‖² + Dᵢᵢ` of the dual.
    fn dual_diagonal(&self, loss: SvcLoss) -> Result<Vec<f64>> {
        let diag = match loss {
            SvcLoss::Hinge => 0.0,
            SvcLoss::SquaredHinge => 0.5 / self.c,
        };
        let n = self.x.rows();
        let mut qd = try_vec(n, 0.0)?;
        par::rows(&mut qd, 1, self.x.cols(), |first, block| {
            for (j, q) in block.iter_mut().enumerate() {
                let row = self.x.row(first + j);
                *q = dot(row, row) + self.bias * self.bias + diag;
            }
        });
        Ok(qd)
    }

    /// Dual coordinate descent with shrinking (Hsieh et al. 2008, as in
    /// liblinear). Returns the epochs and whether it converged; the
    /// weights are left in `work.w`.
    fn dual(
        &self,
        p: usize,
        loss: SvcLoss,
        qd: &[f64],
        work: &mut DualWork,
        mut rng: Rng,
    ) -> (usize, bool) {
        let (diag, upper) = match loss {
            SvcLoss::Hinge => (0.0, self.c),
            SvcLoss::SquaredHinge => (0.5 / self.c, f64::INFINITY),
        };
        let n = self.x.rows();
        let d = self.x.cols();
        let DualWork {
            alpha, w, order, ..
        } = work;
        alpha.iter_mut().for_each(|a| *a = 0.0);
        w.iter_mut().for_each(|v| *v = 0.0);
        order
            .iter_mut()
            .enumerate()
            .for_each(|(i, o)| *o = i as u32);
        let mut active = n;
        let (mut pg_max_old, mut pg_min_old) = (f64::INFINITY, f64::NEG_INFINITY);
        for epoch in 1..=self.max_iter {
            rng.shuffle(&mut order[..active]);
            let (mut pg_max, mut pg_min) = (f64::NEG_INFINITY, f64::INFINITY);
            let mut s = 0;
            while s < active {
                let i = order[s] as usize;
                let yi = self.sign(p, i);
                let g = yi * self.zdot(i, w) - 1.0 + diag * alpha[i];
                let pg = if alpha[i] <= 0.0 {
                    if g > pg_max_old {
                        active -= 1;
                        order.swap(s, active);
                        continue;
                    }
                    g.min(0.0)
                } else if alpha[i] >= upper {
                    if g < pg_min_old {
                        active -= 1;
                        order.swap(s, active);
                        continue;
                    }
                    g.max(0.0)
                } else {
                    g
                };
                pg_max = pg_max.max(pg);
                pg_min = pg_min.min(pg);
                if pg.abs() > 1e-12 && qd[i] > 0.0 {
                    let old = alpha[i];
                    alpha[i] = (old - g / qd[i]).clamp(0.0, upper);
                    let step = (alpha[i] - old) * yi;
                    for (wv, xv) in w[..d].iter_mut().zip(self.x.row(i)) {
                        *wv += step * xv;
                    }
                    w[d] += step * self.bias;
                }
                s += 1;
            }
            if pg_max - pg_min <= self.tol {
                if active == n {
                    return (epoch, true);
                }
                // Check the shrunk variables with a full pass.
                active = n;
                pg_max_old = f64::INFINITY;
                pg_min_old = f64::NEG_INFINITY;
                continue;
            }
            pg_max_old = if pg_max <= 0.0 { f64::INFINITY } else { pg_max };
            pg_min_old = if pg_min >= 0.0 {
                f64::NEG_INFINITY
            } else {
                pg_min
            };
        }
        (self.max_iter, false)
    }

    /// The primal objective `½‖w + t·s‖² + C Σ max(0, 1 − yᵢ(oᵢ + t·qᵢ))²`
    /// with `‖w + t·s‖²` given.
    fn primal_loss(&self, p: usize, o: &[f64], q: &[f64], t: f64) -> Result<f64> {
        let n = o.len();
        let mut states = try_vec(par::block_count(n, 1), 0.0)?;
        par::blocks(&mut states, n, 4, |range, acc| {
            for i in range {
                let yi = self.sign(p, i);
                let v = 1.0 - yi * (o[i] + t * q[i]);
                if v > 0.0 {
                    *acc += v * v;
                }
            }
        });
        Ok(self.c * states.iter().sum::<f64>())
    }

    /// Newton's method on the primal of the squared-hinge SVM, with the
    /// exact generalized Hessian `I + 2C Σ_active zᵢzᵢᵀ` and a backtracking
    /// line search. Stops once `‖∇f‖ ≤ tol·‖∇f(0)‖`.
    fn primal(&self, p: usize, work: &mut PrimalWork, w: &mut [f64]) -> Result<(usize, bool)> {
        let (n, d) = self.x.shape();
        let m = d + 1;
        let state = m + m * m;
        let count = par::block_count(n, state);
        let mut states = Vec::new();
        states
            .try_reserve_exact(count)
            .map_err(|_| StatError::InvalidParameter("out of memory"))?;
        for _ in 0..count {
            states.push(try_vec(state, 0.0)?);
        }
        let mut hess = Matrix::try_zeros(m, m)?;
        let mut g = try_vec(m, 0.0)?;
        w.iter_mut().for_each(|v| *v = 0.0);
        work.o.iter_mut().for_each(|v| *v = 0.0);
        let two_c = 2.0 * self.c;
        let mut g0 = 0.0;
        for iter in 0..=self.max_iter {
            // Gradient and Hessian of the active rows, in fixed blocks.
            let o = &work.o;
            par::blocks(&mut states, n, m * m / 2 + m, |range, acc| {
                acc.iter_mut().for_each(|a| *a = 0.0);
                let (gs, hs) = acc.split_at_mut(m);
                for i in range {
                    let yi = self.sign(p, i);
                    if 1.0 - yi * o[i] <= 0.0 {
                        continue;
                    }
                    let row = self.x.row(i);
                    let r = o[i] - yi;
                    for (a, v) in gs.iter_mut().zip(row) {
                        *a += r * v;
                    }
                    gs[d] += r * self.bias;
                    for (a, &va) in row.iter().chain([&self.bias]).enumerate() {
                        let h = &mut hs[a * m..a * m + a + 1];
                        for (hv, vb) in h.iter_mut().zip(row.iter().chain([&self.bias])) {
                            *hv += va * vb;
                        }
                    }
                }
            });
            g.copy_from_slice(w);
            hess.as_mut_slice().iter_mut().for_each(|h| *h = 0.0);
            for s in &states {
                for (a, v) in g.iter_mut().zip(&s[..m]) {
                    *a += two_c * v;
                }
                for (h, v) in hess.as_mut_slice().iter_mut().zip(&s[m..]) {
                    *h += two_c * v;
                }
            }
            for a in 0..m {
                hess[(a, a)] += 1.0;
                for b in 0..a {
                    hess[(b, a)] = hess[(a, b)];
                }
            }
            let gnorm = dot(&g, &g).sqrt();
            if iter == 0 {
                g0 = gnorm;
            }
            if gnorm <= self.tol * g0 || gnorm == 0.0 {
                return Ok((iter, true));
            }
            if iter == self.max_iter {
                break;
            }
            let neg: Vec<f64> = g.iter().map(|v| -v).collect();
            let step = crate::linalg::Cholesky::new(&hess)?.solve(&neg)?;
            let q = &mut work.q;
            par::rows(q, 1, m, |first, block| {
                for (j, v) in block.iter_mut().enumerate() {
                    *v = self.zdot(first + j, &step);
                }
            });
            // Armijo backtracking on f(w + t·s).
            let (ww, ws, ss) = (dot(w, w), dot(w, &step), dot(&step, &step));
            let gs = dot(&g, &step);
            let f0 = 0.5 * ww + self.primal_loss(p, &work.o, &work.q, 0.0)?;
            let mut t = 1.0;
            loop {
                let reg = 0.5 * (ww + 2.0 * t * ws + t * t * ss);
                let f = reg + self.primal_loss(p, &work.o, &work.q, t)?;
                if f <= f0 + 0.01 * t * gs || t < 1e-12 {
                    break;
                }
                t *= 0.5;
            }
            for (a, v) in w.iter_mut().zip(&step) {
                *a += t * v;
            }
            for (a, v) in work.o.iter_mut().zip(&work.q) {
                *a += t * v;
            }
        }
        Ok((self.max_iter, false))
    }
}

/// A fitted [`LinearSvc`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedLinearSvc {
    coef: Matrix,
    intercepts: Vec<f64>,
    n_classes: usize,
    epochs: usize,
    converged: bool,
}

impl FittedLinearSvc {
    /// One weight row per one-vs-rest problem (one row for two classes).
    pub fn coefficients(&self) -> &Matrix {
        &self.coef
    }

    /// One intercept per problem.
    pub fn intercepts(&self) -> &[f64] {
        &self.intercepts
    }

    /// Total epochs, and whether every problem converged.
    pub fn iterations(&self) -> (usize, bool) {
        (self.epochs, self.converged)
    }
}

impl Predict for FittedLinearSvc {
    type Output = usize;
    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_predict(x, self.coef.cols())?;
        check_len(x.rows(), out.len())?;
        let p = self.coef.rows();
        par::rows(out, 1, p * self.coef.cols(), |first, block| {
            for (j, o) in block.iter_mut().enumerate() {
                let row = x.row(first + j);
                if p == 1 {
                    *o = usize::from(dot(self.coef.row(0), row) + self.intercepts[0] > 0.0);
                } else {
                    let mut best = (f64::NEG_INFINITY, 0);
                    for c in 0..p {
                        let v = dot(self.coef.row(c), row) + self.intercepts[c];
                        if v > best.0 {
                            best = (v, c);
                        }
                    }
                    *o = best.1;
                }
            }
        });
        Ok(())
    }
}

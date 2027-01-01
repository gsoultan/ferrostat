//! Support vector machines: kernel SVC and SVR by SMO, and linear SVC by
//! dual coordinate descent.

use super::kernel::{Groups, Kern, Machine, GROUP};
use super::tree::with_block;
use super::{
    blank, check_finite, check_len, check_predict, check_train, classes_of, par, try_vec,
    with_scratch, Predict,
};
use crate::error::{Result, StatError};
use crate::linalg::{Cholesky, Matrix};
use crate::ml::saved::{self, Builder, Describe, Restore, Scaling, Tables, DAMAGED, OTHER, V};
use crate::model::Model;
use crate::random::Rng;
use crate::watch::{Here, Steps};
use looma::prelude::*;
use mim::Opcode;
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
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// ---------------------------------------------------------------------------
// Kernel rows with an LRU cache.

/// A number of a cached row.
trait Cached: Copy + Default + Send + Sync + Into<f64> {
    fn of(v: f64) -> Self;
}

impl Cached for f32 {
    fn of(v: f64) -> Self {
        v as f32
    }
}

impl Cached for f64 {
    fn of(v: f64) -> Self {
        v
    }
}

/// Kernel rows `K(sample i, every sample)` for the samples of one problem,
/// cached up to a memory budget.
struct KernelCache<'a, T> {
    x: &'a Matrix,
    rows: &'a [u32],
    /// The samples, to compute rows from.
    all: Groups,
    /// The numbers of a cached row: one a sample, and 0 up to whole groups.
    m: usize,
    slots: Vec<T>,
    /// Sample held by each slot.
    owner: Vec<u32>,
    /// Slot of each sample (`u32::MAX` if not cached).
    place: Vec<u32>,
    stamp: Vec<u64>,
    clock: u64,
}

impl<'a, T: Cached> KernelCache<'a, T> {
    fn new(x: &'a Matrix, rows: &'a [u32], kern: Kern, budget: usize) -> Result<Self> {
        let m = rows.len().next_multiple_of(GROUP);
        let cap = (budget / (m.max(1) * size_of::<T>())).clamp(2, m.max(2));
        let row = |&i: &u32| x.row(i as usize);
        let mut all = Groups::new(kern, x.cols(), m / GROUP, rows.iter().map(row))?;
        for (at, i) in rows.iter().enumerate() {
            all.put(at, row(i));
        }
        Ok(Self {
            x,
            rows,
            all,
            m,
            slots: try_vec(cap * m, T::default())?,
            owner: try_vec(cap, u32::MAX)?,
            place: try_vec(m, u32::MAX)?,
            stamp: try_vec(cap, 0)?,
            clock: 0,
        })
    }

    /// Makes sure sample `i`'s row is cached, never evicting `keep`;
    /// returns its slot.
    fn load(&mut self, i: usize, keep: Option<usize>) -> Result<usize> {
        self.clock += 1;
        let p = self.place[i];
        if p != u32::MAX {
            self.stamp[p as usize] = self.clock;
            return Ok(p as usize);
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
        let xi = self.x.row(self.rows[i] as usize);
        let out = &mut self.slots[slot * self.m..(slot + 1) * self.m];
        // Whole groups to a core.
        let (groups, all) = (self.m / GROUP, &self.all);
        let share = if self.m.saturating_mul(self.x.cols()) < 1 << 19 {
            groups
        } else {
            groups.div_ceil(4 * looma::current_num_threads()).max(1)
        };
        let failed = AtomicBool::new(false);
        let part = |(b, out): (usize, &mut [T])| {
            let first = b * share;
            let last = first + out.len().div_ceil(GROUP);
            let done = all.each(
                |_| xi,
                1,
                (first, last),
                |_, g, kernels| {
                    let at = (g - first) * GROUP;
                    for (o, v) in out[at..].iter_mut().zip(kernels) {
                        *o = T::of(*v);
                    }
                },
            );
            failed.fetch_or(done.is_err(), Ordering::Relaxed);
        };
        if share == groups {
            part((0, out));
        } else {
            out.par_chunks_mut(share * GROUP).enumerate().for_each(part);
        }
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        Ok(slot)
    }

    fn row(&self, slot: usize) -> &[T] {
        &self.slots[slot * self.m..(slot + 1) * self.m]
    }
}

// ---------------------------------------------------------------------------
// The SMO solver (libsvm's, with Fan–Chen–Lin second-order working sets).

const TAU: f64 = 1e-12;

/// `min ½ αᵀQα + pᵀα` subject to `yᵀα = const` and `0 ≤ αₜ ≤ cₜ`, where
/// `Q_st = y_s y_t K(s, t)`, variable `t` being sample `t % m`. The places
/// between the last sample and `m` hold variables that can't change.
struct Smo<'c, 'a, T> {
    cache: &'c mut KernelCache<'a, T>,
    y: Vec<f64>,
    c: Vec<f64>,
    alpha: Vec<f64>,
    /// `y` times the gradient `Qα + p`.
    g: Vec<f64>,
    /// 0 for a variable that can go up in the direction of its label, else
    /// −∞, and the same for down.
    up: Vec<f64>,
    down: Vec<f64>,
    qd: Vec<f64>,
}

struct SmoResult {
    alpha: Vec<f64>,
    rho: f64,
    iterations: usize,
    converged: bool,
}

/// Variables looked at together.
const LANES: usize = 8;

/// Variables among which the best is looked for once it is known to be there.
const RUN: usize = 512;

/// 0 if so, else −∞.
fn bar(open: bool) -> f64 {
    if open {
        0.0
    } else {
        f64::NEG_INFINITY
    }
}

impl<T: Cached> Smo<'_, '_, T> {
    /// Notes which ways variable `t` can go.
    fn ways(&mut self, t: usize) {
        let (more, less) = (self.alpha[t] < self.c[t], self.alpha[t] > 0.0);
        let (up, down) = if self.y[t] > 0.0 {
            (more, less)
        } else {
            (less, more)
        };
        (self.up[t], self.down[t]) = (bar(up), bar(down));
    }

    fn solve(mut self, tol: f64, max_iter: usize) -> Result<SmoResult> {
        let m = self.cache.m;
        for t in 0..self.y.len() {
            self.ways(t);
        }
        // α starts at 0, so the gradient starts at p.
        let mut first = (f64::NEG_INFINITY, 0);
        let none = (&self.cache.slots[..m], 0.0);
        for (lot, g) in self.g.chunks_exact_mut(m).enumerate() {
            step(g, &self.up[lot * m..], none, none, lot * m, &mut first);
        }
        let mut iterations = 0;
        let mut converged = false;
        let here = Here::now();
        while iterations < max_iter {
            if iterations % 64 == 0 {
                here.check()?;
            }
            let Some((i, j)) = self.pair(first, tol)? else {
                converged = true;
                break;
            };
            iterations += 1;
            let (mi, mj) = (i % m, j % m);
            self.cache.load(mi, None)?;
            let sj = self.cache.load(mj, Some(mi))?;
            // Loading j kept i's row in place.
            let si = self.cache.place[mi] as usize;
            let ki = self.cache.row(si);
            let (yi, yj) = (self.y[i], self.y[j]);
            let (ci, cj) = (self.c[i], self.c[j]);
            let (old_i, old_j) = (self.alpha[i], self.alpha[j]);
            let qij = yi * yj * ki[mj].into();
            let a = &mut self.alpha;
            let (gi, gj) = (yi * self.g[i], yj * self.g[j]);
            if yi != yj {
                let mut quad = self.qd[i] + self.qd[j] + 2.0 * qij;
                if quad <= 0.0 {
                    quad = TAU;
                }
                let delta = (-gi - gj) / quad;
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
                let delta = (gi - gj) / quad;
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
            first = (f64::NEG_INFINITY, 0);
            self.ways(i);
            self.ways(j);
            let (ki, kj) = (self.cache.row(si), self.cache.row(sj));
            for (lot, g) in self.g.chunks_exact_mut(m).enumerate() {
                let up = &self.up[lot * m..];
                step(g, up, (ki, di), (kj, dj), lot * m, &mut first);
            }
        }
        let rho = self.rho();
        Ok(SmoResult {
            alpha: self.alpha,
            rho,
            iterations,
            converged,
        })
    }

    /// The working pair, or `None` when the KKT gap is below `tol`. The first
    /// is the variable that violates most, by `top`, somewhere in the run from
    /// `run` on.
    fn pair(&mut self, (top, run): (f64, usize), tol: f64) -> Result<Option<(usize, usize)>> {
        let m = self.cache.m;
        let end = (run + RUN).min(self.g.len());
        let there = (run..end).rfind(|&t| self.up[t] - self.g[t] == top);
        let Some(i) = there.filter(|_| top > f64::NEG_INFINITY) else {
            return Ok(None);
        };
        let si = self.cache.load(i % m, None)?;
        let ki = self.cache.row(si);
        let mut best = Second {
            at: None,
            num: 0.0,
            den: 1.0,
            most: f64::NEG_INFINITY,
        };
        for first in (0..self.g.len()).step_by(m) {
            let of = [&self.g, &self.down, &self.qd].map(|v| &v[first..first + m]);
            best.search(first, (top, self.qd[i]), of, ki);
        }
        Ok(best.at.filter(|_| top + best.most >= tol).map(|j| (i, j)))
    }

    /// The offset `ρ`: the mean of `y·G` over free variables, else the
    /// middle of the feasible interval.
    fn rho(&self) -> f64 {
        let (mut ub, mut lb) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut free, mut sum) = (0usize, 0.0);
        for t in 0..self.y.len() {
            let yg = self.g[t];
            match (self.up[t] == 0.0, self.down[t] == 0.0) {
                (true, true) => {
                    free += 1;
                    sum += yg;
                }
                (true, false) => ub = ub.min(yg),
                (false, true) => lb = lb.max(yg),
                (false, false) => {}
            }
        }
        if free > 0 {
            sum / free as f64
        } else {
            (ub + lb) / 2.0
        }
    }
}

/// `g += ki di + kj dj`, and the largest `up − g` with the start of the run
/// that has it, if it is above `best`'s. `first` is where `g` starts.
fn step<T: Cached>(
    g: &mut [f64],
    up: &[f64],
    (ki, di): (&[T], f64),
    (kj, dj): (&[T], f64),
    first: usize,
    best: &mut (f64, usize),
) {
    super::tree::simd::wide(
        #[inline(always)]
        || {
            let runs = g.chunks_mut(RUN).zip(up.chunks(RUN));
            let kernels = ki.chunks(RUN).zip(kj.chunks(RUN));
            for (r, ((g, up), (ki, kj))) in runs.zip(kernels).enumerate() {
                let mut most = [f64::NEG_INFINITY; LANES];
                let g = g.as_chunks_mut::<LANES>().0.iter_mut();
                let up = up.as_chunks::<LANES>().0;
                let ki = ki.as_chunks::<LANES>().0;
                let kj = kj.as_chunks::<LANES>().0;
                for (((g, up), ki), kj) in g.zip(up).zip(ki).zip(kj) {
                    for i in 0..LANES {
                        g[i] += di * ki[i].into() + dj * kj[i].into();
                    }
                    for i in 0..LANES {
                        let v = up[i] - g[i];
                        most[i] = if v > most[i] { v } else { most[i] };
                    }
                }
                let most = most.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if most > best.0 {
                    *best = (most, first + r * RUN);
                }
            }
        },
    );
}

/// The second of a working pair: the one with which the objective falls
/// most, by Fan, Chen and Lin's second-order estimate.
struct Second {
    at: Option<usize>,
    /// What it falls by, as a fraction.
    num: f64,
    den: f64,
    /// The most that a variable that can go down violates.
    most: f64,
}

impl Second {
    /// Looks among the variables from `first` on for one to go down as one
    /// that violates by `top` goes up, whose own kernel is `own` and whose
    /// others are `k`. `of` are gradients, ways down and own kernels.
    fn search<T: Cached>(
        &mut self,
        first: usize,
        (top, own): (f64, f64),
        of: [&[f64]; 3],
        k: &[T],
    ) {
        let (mut num, mut den) = ([self.num; LANES], [self.den; LANES]);
        let (mut at, mut most) = ([-1.0f64; LANES], [f64::NEG_INFINITY; LANES]);
        super::tree::simd::wide(
            #[inline(always)]
            || {
                let [g, down, q] = of.map(|v| v.as_chunks::<LANES>().0);
                let k = k.as_chunks::<LANES>().0;
                let mut place = 0.0;
                for (((g, down), q), k) in g.iter().zip(down).zip(q).zip(k) {
                    let (mut fall, mut quad) = ([0.0; LANES], [0.0; LANES]);
                    for i in 0..LANES {
                        let v = g[i] + down[i];
                        most[i] = if v > most[i] { v } else { most[i] };
                        let gap = top + v;
                        let gap = if gap > 0.0 { gap } else { 0.0 };
                        fall[i] = gap * gap;
                    }
                    for i in 0..LANES {
                        let v = own + q[i] - 2.0 * k[i].into();
                        quad[i] = if v > TAU { v } else { TAU };
                    }
                    let (mut new, mut old) = ([0.0; LANES], [0.0; LANES]);
                    for i in 0..LANES {
                        new[i] = fall[i] * den[i];
                        old[i] = num[i] * quad[i];
                    }
                    for i in 0..LANES {
                        num[i] = if new[i] > old[i] { fall[i] } else { num[i] };
                    }
                    for i in 0..LANES {
                        den[i] = if new[i] > old[i] { quad[i] } else { den[i] };
                    }
                    for i in 0..LANES {
                        at[i] = if new[i] > old[i] { place } else { at[i] };
                    }
                    place += LANES as f64;
                }
            },
        );
        for i in 0..LANES {
            self.most = self.most.max(most[i]);
            if at[i] >= 0.0 && num[i] * self.den > self.num * den[i] {
                self.at = Some(first + at[i] as usize + i);
                (self.num, self.den) = (num[i], den[i]);
            }
        }
    }
}

/// A dual problem for [`smo`]: variable `t` is sample `t % n` with sign
/// `y[t]`, linear term `p[t]` and upper bound `c[t]`.
struct Dual {
    y: Vec<f64>,
    p: Vec<f64>,
    c: Vec<f64>,
}

/// The least tolerance at which rows of numbers up to 1 are kept in single
/// precision, as libsvm keeps all: its rounding is far below it, and rows
/// take half the memory and time.
const COARSE: f64 = 1e-5;

/// Solves `dual` with rows cached in the precision that `tol` needs.
fn smo(
    x: &Matrix,
    rows: &[u32],
    kern: Kern,
    budget: usize,
    dual: Dual,
    tol: f64,
    max_iter: usize,
) -> Result<SmoResult> {
    if kern.kind == 1 && tol >= COARSE {
        smo_in::<f32>(x, rows, kern, budget, dual, tol, max_iter)
    } else {
        smo_in::<f64>(x, rows, kern, budget, dual, tol, max_iter)
    }
}

fn smo_in<T: Cached>(
    x: &Matrix,
    rows: &[u32],
    kern: Kern,
    budget: usize,
    dual: Dual,
    tol: f64,
    max_iter: usize,
) -> Result<SmoResult> {
    let Dual { y, p, c } = dual;
    let mut cache = KernelCache::<T>::new(x, rows, kern, budget)?;
    let (n, m) = (rows.len(), cache.m);
    let size = y.len() / n * m;
    // Variables that can't change fill the places past the last sample.
    let place = |t: usize| t / n * m + t % n;
    let spread = |v: &[f64]| -> Result<Vec<f64>> {
        let mut out = try_vec(size, 0.0)?;
        for (t, v) in v.iter().enumerate() {
            out[place(t)] = *v;
        }
        Ok(out)
    };
    let mut qd = try_vec(size, 0.0)?;
    for t in 0..y.len() {
        qd[place(t)] = kern.own(x.row(rows[t % n] as usize));
    }
    let signed: Vec<f64> = p.iter().zip(&y).map(|(p, y)| p * y).collect();
    let solver = Smo {
        cache: &mut cache,
        g: spread(&signed)?,
        c: spread(&c)?,
        alpha: try_vec(size, 0.0)?,
        up: try_vec(size, 0.0)?,
        down: try_vec(size, 0.0)?,
        qd,
        y: spread(&y)?,
    };
    let mut r = solver.solve(tol, max_iter)?;
    r.alpha = (0..y.len()).map(|t| r.alpha[place(t)]).collect();
    Ok(r)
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
    n_classes: Option<usize>,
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
            n_classes: None,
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

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label, and each must have rows. A class without any is never the
    /// answer.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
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
        let k = classes_of(y, self.n_classes)?;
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
        let there = by_class.iter().filter(|rows| !rows.is_empty()).count();
        if there < if self.n_classes.is_some() { 2 } else { k } {
            return Err(StatError::InvalidParameter(
                "every class must have rows, or two of those that n_classes tells",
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
        let steps = Steps::new(k * (k - 1) / 2);
        for a in 0..k {
            for b in a + 1..k {
                if by_class[a].is_empty() || by_class[b].is_empty() {
                    // The one with rows wins, or the first: a class without
                    // any then has fewer votes than each that has some.
                    let last = !by_class[b].is_empty();
                    rho.push(if last { 1.0 } else { -1.0 });
                    if self.probability {
                        prob_a.push(-20.0);
                        prob_b.push(0.0);
                    }
                    steps.add(1)?;
                    continue;
                }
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
                steps.add(1)?;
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
        let kinds: Vec<usize> = (0..k)
            .map(|a| sv_class.iter().filter(|&&c| c as usize == a).count())
            .collect();
        Ok(FittedSvc {
            machine: machine(kern, &sv, &kinds, &dual, &rho)?,
            scaling: None,
            kern,
            kinds,
            sv,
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
                    y: train.iter().map(|&t| y[t as usize]).collect(),
                    p: try_vec(m, -1.0)?,
                    c: train.iter().map(|&t| c[t as usize]).collect(),
                },
                self.params.tol,
                self.params.max_iter(m),
            )?;
            let used: Vec<usize> = (0..m).filter(|&s| r.alpha[s] > 0.0).collect();
            let mut sv = Matrix::try_zeros(used.len(), x.cols())?;
            for (i, &s) in used.iter().enumerate() {
                sv.row_mut(i).copy_from_slice(x.row(sub[s] as usize));
            }
            let weight = |i: usize, _| r.alpha[used[i]] * y[train[used[i]] as usize];
            let one = |_, _| 0;
            let machine = Machine::new(kern, &sv, &[used.len()], 1, vec![-r.rho], one, weight)?;
            let held = &perm[lo..hi];
            let mut out = try_vec(held.len(), 0.0)?;
            let row = |i: usize| x.row(rows[held[i] as usize] as usize);
            machine.sums(row, held.len(), &mut out)?;
            for (&t, v) in held.iter().zip(out) {
                dec[t as usize] = v;
            }
        }
        Ok(sigmoid_train(&dec, y))
    }
}

/// The one-vs-one classifier that a support vector of class `a` is in with
/// the class of a column of its coefficients: that class, or one before.
fn pair(k: usize, a: usize, col: usize) -> usize {
    let b = col + usize::from(col >= a);
    let (lo, hi) = (a.min(b), a.max(b));
    lo * (2 * k - lo - 1) / 2 + (hi - lo - 1)
}

/// The sums of a classifier's pairs. `kinds` are the support vectors of each
/// class.
fn machine(
    kern: Kern,
    sv: &Matrix,
    kinds: &[usize],
    dual: &Matrix,
    rho: &[f64],
) -> Result<Machine> {
    let k = kinds.len();
    let start = rho.iter().map(|r| -r).collect();
    let weight = |row: usize, col: usize| dual.row(row)[col];
    let sum = |a: usize, col: usize| pair(k, a, col);
    Machine::new(kern, sv, kinds, k - 1, start, sum, weight)
}

/// A fitted [`Svc`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedSvc {
    machine: Machine,
    /// What makes rows like the support vectors.
    scaling: Option<Scaling>,
    kern: Kern,
    /// The support vectors of each class.
    kinds: Vec<usize>,
    sv: Matrix,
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
    if let [first, second] = p {
        // One pair says it all.
        (*first, *second) = (r[1], r[2]);
        return;
    }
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
        let scaled = self.scaling.as_ref().map(|s| s.row(row));
        let row = scaled.as_deref().unwrap_or(row);
        let mut d = [0.0];
        self.machine.sums(|_| row, 1, &mut d)?;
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
        let scaled = self.scaling.as_ref().map(|s| s.rows(x)).transpose()?;
        let x = scaled.as_ref().unwrap_or(x);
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
                        self.machine.sums(|_| x.row(first + j), 1, dec)?;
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
                    Ok::<_, StatError>(())
                });
                if !matches!(res, Ok(Ok(()))) {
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
        let scaled = self.scaling.as_ref().map(|s| s.rows(x)).transpose()?;
        let x = scaled.as_ref().unwrap_or(x);
        check_len(x.rows(), out.len())?;
        let k = self.n_classes;
        let pairs = k * (k - 1) / 2;
        let failed = AtomicBool::new(false);
        par::rows(out, 1, self.sv.rows() * self.sv.cols(), |first, block| {
            let done = with_scratch(k, 0.0, |votes| {
                with_block(pairs, |buf| {
                    let most = buf.len() / pairs;
                    for (b, out) in block.chunks_mut(most).enumerate() {
                        let row = |i: usize| x.row(first + b * most + i);
                        let buf = &mut buf[..out.len() * pairs];
                        self.machine.sums(row, out.len(), buf)?;
                        for (o, dec) in out.iter_mut().zip(buf.chunks_exact(pairs)) {
                            votes.fill(0.0);
                            let mut dec = dec.iter();
                            for a in 0..k {
                                for (b, d) in (a + 1..k).zip(&mut dec) {
                                    votes[if *d > 0.0 { a } else { b }] += 1.0;
                                }
                            }
                            *o = super::argmax(votes);
                        }
                    }
                    Ok::<_, StatError>(())
                })
            });
            if !matches!(done, Ok(Ok(Ok(())))) {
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
        let steps = Steps::new(1);
        let r = smo(
            x,
            &rows,
            kern,
            self.params.cache_mb.saturating_mul(1 << 20),
            Dual {
                y: yv,
                p,
                c: try_vec(l, self.params.c)?,
            },
            self.params.tol,
            self.params.max_iter(l),
        )?;
        steps.add(1)?;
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
            machine: regression(kern, &sv, &coef, -r.rho)?,
            scaling: None,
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

fn regression(kern: Kern, sv: &Matrix, coef: &[f64], intercept: f64) -> Result<Machine> {
    let (kinds, start) = ([coef.len()], vec![intercept]);
    Machine::new(kern, sv, &kinds, 1, start, |_, _| 0, |i, _| coef[i])
}

/// A fitted [`Svr`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedSvr {
    machine: Machine,
    /// What makes rows like the support vectors.
    scaling: Option<Scaling>,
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

    /// The prediction for one row.
    pub fn predict_one(&self, row: &[f64]) -> Result<f64> {
        check_len(self.sv.cols(), row.len())?;
        check_finite(row)?;
        let scaled = self.scaling.as_ref().map(|s| s.row(row));
        let row = scaled.as_deref().unwrap_or(row);
        let mut out = [0.0];
        self.machine.sums(|_| row, 1, &mut out)?;
        Ok(out[0])
    }
}

impl Predict for FittedSvr {
    type Output = f64;
    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.sv.cols())?;
        let scaled = self.scaling.as_ref().map(|s| s.rows(x)).transpose()?;
        let x = scaled.as_ref().unwrap_or(x);
        check_len(x.rows(), out.len())?;
        let failed = AtomicBool::new(false);
        par::rows(out, 1, self.sv.rows() * self.sv.cols(), |first, block| {
            let done = self.machine.sums(|i| x.row(first + i), block.len(), block);
            failed.fetch_or(done.is_err(), Ordering::Relaxed);
        });
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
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
    n_classes: Option<usize>,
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
            n_classes: None,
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

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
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
        let k = classes_of(y, self.n_classes)?;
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
        let steps = Steps::new(problems);
        let job = Linear {
            here: steps.inside(),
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
                steps.tell(p + 1);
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
                    // Told to stop, the rest end at once too.
                    let _ = steps.add(1);
                    work.results.push((p, it, done, work.w.clone()));
                    p += workers;
                }
            });
            job.here.check()?;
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
    here: Here,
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
    /// The gradient and Hessian of each block of rows, and the loss of each.
    states: Vec<Vec<f64>>,
    losses: Vec<f64>,
    /// The Hessian, its factor, the gradient and the step.
    hess: Vec<f64>,
    factor: Vec<f64>,
    g: Vec<f64>,
    step: Vec<f64>,
}

impl PrimalWork {
    fn new(n: usize, m: usize) -> Result<Self> {
        let state = m + m * m;
        let mut states = Vec::new();
        blank(&mut states, par::block_count(n, state), state)?;
        Ok(Self {
            o: try_vec(n, 0.0)?,
            q: try_vec(n, 0.0)?,
            states,
            losses: try_vec(par::block_count(n, 1), 0.0)?,
            hess: try_vec(m * m, 0.0)?,
            factor: try_vec(m * m, 0.0)?,
            g: try_vec(m, 0.0)?,
            step: try_vec(m, 0.0)?,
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
            if self.here.check().is_err() {
                break;
            }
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
    fn primal_loss(&self, p: usize, o: &[f64], q: &[f64], t: f64, parts: &mut [f64]) -> f64 {
        parts.fill(0.0);
        par::blocks(parts, o.len(), 4, |range, acc| {
            for i in range {
                let yi = self.sign(p, i);
                let v = 1.0 - yi * (o[i] + t * q[i]);
                if v > 0.0 {
                    *acc += v * v;
                }
            }
        });
        self.c * parts.iter().sum::<f64>()
    }

    /// Newton's method on the primal of the squared-hinge SVM, with the
    /// exact generalized Hessian `I + 2C Σ_active zᵢzᵢᵀ` and a backtracking
    /// line search. Stops once `‖∇f‖ ≤ tol·‖∇f(0)‖`.
    fn primal(&self, p: usize, work: &mut PrimalWork, w: &mut [f64]) -> Result<(usize, bool)> {
        let (n, d) = self.x.shape();
        let m = d + 1;
        let PrimalWork {
            o,
            q,
            states,
            losses,
            hess,
            factor,
            g,
            step,
        } = work;
        w.fill(0.0);
        o.fill(0.0);
        let two_c = 2.0 * self.c;
        let mut g0 = 0.0;
        for iter in 0..=self.max_iter {
            self.here.check()?;
            // Gradient and Hessian of the active rows, in fixed blocks.
            par::blocks(states, n, m * m / 2 + m, |range, acc| {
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
            hess.fill(0.0);
            for s in &*states {
                for (a, v) in g.iter_mut().zip(&s[..m]) {
                    *a += two_c * v;
                }
                for (h, v) in hess.iter_mut().zip(&s[m..]) {
                    *h += two_c * v;
                }
            }
            hess.iter_mut().step_by(m + 1).for_each(|h| *h += 1.0);
            let gnorm = dot(g, g).sqrt();
            if iter == 0 {
                g0 = gnorm;
            }
            if gnorm <= self.tol * g0 || gnorm == 0.0 {
                return Ok((iter, true));
            }
            if iter == self.max_iter {
                break;
            }
            (step.iter_mut().zip(&*g)).for_each(|(s, g)| *s = -g);
            Cholesky::factor(hess, factor, m)?;
            Cholesky::solve_in(factor, step);
            let step = &*step;
            par::rows(q, 1, m, |first, block| {
                for (j, v) in block.iter_mut().enumerate() {
                    *v = self.zdot(first + j, step);
                }
            });
            // Armijo backtracking on f(w + t·s).
            let (ww, ws, ss) = (dot(w, w), dot(w, step), dot(step, step));
            let gs = dot(g, step);
            let f0 = 0.5 * ww + self.primal_loss(p, o, q, 0.0, losses);
            let mut t = 1.0;
            loop {
                let reg = 0.5 * (ww + 2.0 * t * ws + t * t * ss);
                let f = reg + self.primal_loss(p, o, q, t, losses);
                if f <= f0 + 0.01 * t * gs || t < 1e-12 {
                    break;
                }
                t *= 0.5;
            }
            for (a, v) in w.iter_mut().zip(step) {
                *a += t * v;
            }
            for (a, v) in o.iter_mut().zip(&*q) {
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

// ---------------------------------------------------------------------------
// Files, with the tables of mimir's `svm`.

const KERNELS: [&str; 4] = ["linear", "rbf", "poly", "sigmoid"];

fn list(v: &[usize]) -> String {
    let v: Vec<String> = v.iter().map(ToString::to_string).collect();
    v.join(",")
}

/// What a file is written from: `coef` has the weights of each output, one
/// output after another.
struct Written<'a> {
    kern: Kern,
    scaling: Option<&'a Scaling>,
    sv: &'a Matrix,
    support: &'a [usize],
    coef: Vec<f64>,
    bias: Vec<f64>,
    classes: usize,
    done: (usize, bool),
    more: String,
}

/// Writes the shape and gives the decision values, `[rows, outputs]`.
fn describe(b: &mut Builder, m: Written<'_>) -> Result<V> {
    let (n, d) = m.sv.shape();
    // A table has at least a row.
    let (rows, k, kern) = (n.max(1), m.bias.len(), m.kern);
    let name = KERNELS.get(usize::from(kern.kind)).copied();
    if kern.kind == 2 && kern.degree == 0 {
        // Of mimir's, the least power is 1.
        b.own();
    }
    b.shape(format!(
        r#"{{"Features":{d},"Support":{rows},"Outputs":{k},"Classes":{},"Kernel":"{}","Gamma":{},"Coef0":{},"Degree":{},"YMean":0,"YStd":1,"Vectors":{n},"Iterations":{},"Converged":{},"From":[{}]{}}}"#,
        m.classes,
        name.unwrap_or("linear"),
        kern.gamma,
        kern.coef0,
        kern.degree,
        m.done.0,
        m.done.1,
        list(m.support),
        m.more,
    ));
    let x = b.input(d)?;
    let x = Scaling::describe(m.scaling, b, x, d)?;
    let filled = |v: &[f64], len: usize| -> Vec<f64> {
        let zeros = std::iter::repeat(0.0);
        v.iter().copied().chain(zeros).take(len).collect()
    };
    let (table, coef) = (filled(m.sv.as_slice(), rows * d), filled(&m.coef, k * rows));
    let bias = b.floats("Bias", &[1, k], m.bias)?;
    if kern.kind == 0 {
        // The products add up to one row of weights for each output.
        let mut slope = vec![0.0; k * d];
        for (slope, coef) in slope.chunks_exact_mut(d).zip(coef.chunks_exact(rows)) {
            for (c, row) in coef.iter().zip(table.chunks_exact(d)) {
                for (s, v) in slope.iter_mut().zip(row) {
                    *s += c * v;
                }
            }
        }
        b.keep("Support", &[rows, d], table);
        b.keep("Coef", &[k, rows], coef);
        let slope = b.floats("Slope", &[k, d], slope)?;
        let y = b.product_turned(x, slope)?;
        return b.two(Opcode::ADD, y, bias);
    }
    let sv = b.floats("Support", &[rows, d], table)?;
    let coef = b.floats("Coef", &[k, rows], coef)?;
    let v = if kern.kind == 1 {
        let middle = b.floats("Middle", &[1, d], saved::middle(m.sv))?;
        let (x, sv) = (b.less(x, middle)?, b.less(sv, middle)?);
        let dots = b.product_turned(x, sv)?;
        let mut sizes = [x, sv];
        for v in &mut sizes {
            *v = b.two(Opcode::MUL, *v, *v)?;
            *v = b.reduce(*v, false, 1)?;
        }
        let [own, sizes] = sizes;
        let sizes = b.permute(sizes, &[1, 0])?;
        let twice = b.number(-2.0, 2)?;
        let v = b.two(Opcode::MUL, dots, twice)?;
        let v = b.two(Opcode::ADD, v, own)?;
        let v = b.two(Opcode::ADD, v, sizes)?;
        let none = b.number(0.0, 2)?;
        let v = b.two(Opcode::MAX, v, none)?;
        let by = b.number(-kern.gamma, 2)?;
        let v = b.two(Opcode::MUL, v, by)?;
        b.call("exp", &[v], &[saved::ROWS, saved::int(rows)?], Vec::new())?
    } else {
        let dots = b.product_turned(x, sv)?;
        let (by, plus) = (b.number(kern.gamma, 2)?, b.number(kern.coef0, 2)?);
        let v = b.two(Opcode::MUL, dots, by)?;
        let v = b.two(Opcode::ADD, v, plus)?;
        if kern.kind == 2 {
            power(b, v, kern.degree)?
        } else {
            b.call("tanh", &[v], &[saved::ROWS, saved::int(rows)?], Vec::new())?
        }
    };
    let y = b.product_turned(v, coef)?;
    b.two(Opcode::ADD, y, bias)
}

/// `v` times itself.
fn power(b: &mut Builder, v: V, by: i32) -> Result<V> {
    let (mut left, mut square, mut out) = (by, v, None);
    while left > 0 {
        if left & 1 == 1 {
            out = Some(match out {
                Some(o) => b.two(Opcode::MUL, o, square)?,
                None => square,
            });
        }
        left >>= 1;
        if left > 0 {
            square = b.two(Opcode::MUL, square, square)?;
        }
    }
    match out {
        Some(o) => Ok(o),
        None => {
            let every = b.two(Opcode::CMPEQ, v, v)?;
            b.cast(every, mim::DType::F32)
        }
    }
}

/// A file of a machine.
struct Kept<'a> {
    t: Tables<'a>,
    kern: Kern,
    scaling: Option<Scaling>,
    sv: Matrix,
    support: Vec<usize>,
    coef: Vec<f64>,
    bias: Vec<f64>,
    classes: usize,
}

fn read(model: &Model) -> Result<Kept<'_>> {
    let t = Tables::of(model, "Support")?;
    let (n, d) = (t.size("Support")?.max(1), t.size("Features")?);
    let (k, classes) = (t.size("Outputs")?, t.size("Classes")?);
    if d == 0 || k == 0 {
        return Err(DAMAGED);
    }
    let kind = KERNELS.iter().position(|k| *k == t.text("Kernel"));
    let kind = kind.and_then(|k| u8::try_from(k).ok()).ok_or(DAMAGED)?;
    let gamma = t.number("Gamma").ok_or(DAMAGED)?;
    let degree = t.size("Degree")?;
    if kind != 0 && gamma <= 0.0 || kind == 2 && degree > 64 {
        return Err(DAMAGED);
    }
    let kern = Kern {
        kind,
        gamma,
        coef0: t.number("Coef0").ok_or(DAMAGED)?,
        degree: i32::try_from(degree).map_err(|_| DAMAGED)?,
    };
    let len = k.checked_mul(n).ok_or(DAMAGED)?;
    // A table has a row even if there are no support vectors.
    let some = t.size("Vectors").unwrap_or(n);
    if some > n || some < n && n > 1 {
        return Err(DAMAGED);
    }
    let mut sv = t.matrix("Support", n, d)?;
    let mut coef = t.floats("Coef", len)?;
    if some == 0 {
        sv = Matrix::try_zeros(0, d)?;
        coef.clear();
    }
    let support = t.sizes("From").unwrap_or_default();
    if !support.is_empty() && support.len() != some {
        return Err(DAMAGED);
    }
    Ok(Kept {
        kern,
        scaling: Scaling::read(&t, d)?,
        sv,
        support,
        coef,
        bias: t.floats("Bias", k)?,
        classes,
        t,
    })
}

impl Kept<'_> {
    fn done(&self) -> (usize, bool) {
        let whole = self.t.size("Iterations").unwrap_or(0);
        (whole, self.t.number("Converged").is_none_or(|v| v != 0.0))
    }
}

/// The first output of a file of two classes is their log-odds by Platt's
/// scaling, as the logits `[0, log-odds]`, or less the decision value without
/// it; of more, it is the votes for each class. The largest is the row's
/// class, but for Platt's log-odds, which can favour the other class of a row
/// near the boundary, as [`PredictProba`](super::PredictProba) can. Only a
/// file of two classes fitted with [`Svc::probability`] has `probabilities`:
/// those of more come from a loop that a graph has no place for. The model
/// read again has them.
impl Describe for FittedSvc {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let (k, n) = (self.n_classes, self.sv.rows());
        let outputs = self.rho.len();
        let mut coef = vec![0.0; outputs * n];
        let mut row = 0;
        for (a, &count) in self.kinds.iter().enumerate() {
            for i in row..row + count {
                for (col, v) in self.dual.row(i).iter().enumerate() {
                    if let Some(c) = coef.get_mut(pair(k, a, col) * n + i) {
                        *c = *v;
                    }
                }
            }
            row += count;
        }
        let platt = !self.prob_a.is_empty();
        let more = format!(r#","Platt":{platt},"Kinds":[{}]"#, list(&self.kinds));
        if k > 2 {
            b.own();
        }
        let dec = describe(
            b,
            Written {
                kern: self.kern,
                scaling: self.scaling.as_ref(),
                sv: &self.sv,
                support: &self.support,
                coef,
                bias: self.rho.iter().map(|r| -r).collect(),
                classes: k,
                done: (self.iterations, self.converged),
                more,
            },
        )?;
        let (a, c) = if platt {
            (self.prob_a.clone(), self.prob_b.clone())
        } else {
            (vec![-1.0; outputs], vec![0.0; outputs])
        };
        if k == 2 {
            let (a, c) = (b.floats("A", &[1, 1], a)?, b.floats("B", &[1, 1], c)?);
            let odds = b.two(Opcode::MUL, dec, a)?;
            let odds = b.two(Opcode::ADD, odds, c)?;
            if platt {
                return b.odds(odds);
            }
            let logits = b.pad(odds, &[0, 0, 1, 0], &[saved::ROWS, 2])?;
            return b.output("output", logits);
        }
        b.keep("A", &[1, outputs], a);
        b.keep("B", &[1, outputs], c);
        // A won pair is a vote for its first class, a lost one for its second.
        let mut votes = vec![0.0; outputs * k];
        let mut start = vec![0.0; k];
        let pairs = (0..k).flat_map(|a| (a + 1..k).map(move |b| (a, b)));
        for ((first, second), row) in pairs.zip(votes.chunks_exact_mut(k)) {
            row[first] = 1.0;
            row[second] = -1.0;
            start[second] += 1.0;
        }
        let votes = b.floats("Votes", &[outputs, k], votes)?;
        let start = b.floats("Lost", &[1, k], start)?;
        let none = b.number(0.0, 2)?;
        let won = b.two(Opcode::CMPLT, none, dec)?;
        let won = b.cast(won, mim::DType::F32)?;
        let y = b.product(won, votes)?;
        let y = b.two(Opcode::ADD, y, start)?;
        b.output("output", y)
    }
}

impl FittedSvc {
    /// Whether it was fitted with [`Svc::probability`].
    pub(super) fn has_probabilities(&self) -> bool {
        !self.prob_a.is_empty()
    }

    /// Takes the scaling away, for a caller that scales the rows itself.
    pub(super) fn unscale(&mut self) -> Option<Scaling> {
        self.scaling.take()
    }
}

/// Of mimir's files, those of two classes: its machines of more tell each
/// class from the rest, which this one doesn't. Their support vectors are
/// scaled as mimir scaled them, and come from rows that the file doesn't tell.
impl Restore for FittedSvc {
    fn restore(model: &Model) -> Result<Self> {
        let mut m = read(model)?;
        let (k, n, outputs) = (m.classes, m.sv.rows(), m.bias.len());
        if k < 2 {
            return Err(OTHER);
        }
        let ours = m.t.number("Platt").is_some();
        if !ours && k > 2 {
            return Err(StatError::Unsupported(
                "a machine that tells each class from the rest",
            ));
        }
        if k > 1 << 15 || outputs != k * (k - 1) / 2 {
            return Err(DAMAGED);
        }
        let mut prob_a = m.t.floats("A", outputs)?;
        let mut prob_b = m.t.floats("B", outputs)?;
        let kinds = if ours {
            m.t.sizes("Kinds")?
        } else {
            // As here the first class is where decision values are positive,
            // and the boundary where the classes are as likely.
            let turn = if prob_a[0] > 0.0 { -1.0 } else { 1.0 };
            m.coef.iter_mut().for_each(|v| *v *= turn);
            prob_a[0] *= turn;
            m.bias[0] *= turn;
            if prob_a[0] != 0.0 {
                m.bias[0] += prob_b[0] / prob_a[0];
                prob_b[0] = 0.0;
            }
            vec![n, 0]
        };
        if kinds.len() != k || kinds.iter().sum::<usize>() != n || !m.bias[0].is_finite() {
            return Err(DAMAGED);
        }
        let mut dual = Matrix::try_zeros(n, k - 1)?;
        let mut row = 0;
        for (a, &count) in kinds.iter().enumerate() {
            for i in row..row + count {
                for (col, v) in dual.row_mut(i).iter_mut().enumerate() {
                    *v = m.coef[pair(k, a, col) * n + i];
                }
            }
            row += count;
        }
        if ours && !m.t.is("Platt") {
            prob_a.clear();
            prob_b.clear();
        }
        let rho: Vec<f64> = m.bias.iter().map(|b| -b).collect();
        let (iterations, converged) = m.done();
        Ok(Self {
            machine: machine(m.kern, &m.sv, &kinds, &dual, &rho)?,
            scaling: m.scaling,
            kern: m.kern,
            kinds,
            sv: m.sv,
            dual,
            rho,
            n_classes: k,
            support: m.support,
            iterations,
            converged,
            prob_a,
            prob_b,
        })
    }
}

impl Describe for FittedSvr {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let y = describe(
            b,
            Written {
                kern: self.kern,
                scaling: self.scaling.as_ref(),
                sv: &self.sv,
                support: &self.support,
                coef: self.coef.clone(),
                bias: vec![self.intercept],
                classes: 0,
                done: (self.iterations, self.converged),
                more: String::new(),
            },
        )?;
        b.keep("A", &[1, 1], [0.0]);
        b.keep("B", &[1, 1], [0.0]);
        b.output("output", y)
    }
}

impl FittedSvr {
    /// Takes the scaling away, for a caller that scales the rows itself.
    pub(super) fn unscale(&mut self) -> Option<Scaling> {
        self.scaling.take()
    }
}

/// Of mimir's files, the support vectors are scaled as mimir scaled them, and
/// come from rows that the file doesn't tell.
impl Restore for FittedSvr {
    fn restore(model: &Model) -> Result<Self> {
        let mut m = read(model)?;
        if m.classes != 0 || m.bias.len() != 1 {
            return Err(OTHER);
        }
        let mean = m.t.number("YMean").ok_or(DAMAGED)?;
        let std = m.t.number("YStd").ok_or(DAMAGED)?;
        m.coef.iter_mut().for_each(|v| *v *= std);
        let intercept = m.bias[0] * std + mean;
        let (iterations, converged) = m.done();
        Ok(Self {
            machine: regression(m.kern, &m.sv, &m.coef, intercept)?,
            scaling: m.scaling,
            kern: m.kern,
            sv: m.sv,
            coef: m.coef,
            intercept,
            support: m.support,
            iterations,
            converged,
        })
    }
}

/// A file has the tables of mimir's linear models, and its output the
/// decision value of each class, the largest of which is the row's: of two
/// classes, `[0, decision value]`. mimir reads it as a classifier whose
/// probabilities come from those.
impl Describe for FittedLinearSvc {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let two = self.coef.rows() == 1;
        let link = if two { "sigmoid" } else { "softmax" };
        let y = saved::linear(b, &self.coef, &self.intercepts, link)?;
        let (k, d) = self.coef.shape();
        b.shape(format!(
            r#"{{"Features":{d},"Outputs":{k},"Classes":{},"Link":"{link}","Machine":true,"Epochs":{},"Converged":{}}}"#,
            self.n_classes, self.epochs, self.converged
        ));
        let y = if two {
            b.pad(y, &[0, 0, 1, 0], &[saved::ROWS, 2])?
        } else {
            y
        };
        b.output("output", y)
    }
}

impl Restore for FittedLinearSvc {
    fn restore(model: &Model) -> Result<Self> {
        let t = Tables::of(model, "Weight")?;
        if !t.is("Machine") {
            return Err(OTHER);
        }
        let (coef, intercepts, n_classes) = saved::read_linear(model)?;
        let scores = if n_classes == 2 { 1 } else { n_classes };
        if n_classes < 2 || coef.rows() != scores {
            return Err(DAMAGED);
        }
        Ok(Self {
            coef,
            intercepts,
            n_classes,
            epochs: t.size("Epochs").unwrap_or(0),
            converged: t.is("Converged"),
        })
    }
}

//! Logistic regression: binary and multinomial, with L1 and L2 penalties.

use super::linear::soft_threshold;
use super::par;
use super::tree::simd::wide;
use super::{
    check_finite, check_len, check_out, check_predict, check_train, classes_of, softmax_in_place,
    try_vec, Predict, PredictProba,
};
use crate::error::{Result, StatError};
use crate::linalg::{dot, Matrix};
use crate::ml::saved::{self, Builder, Describe, Restore, OTHER};
use crate::model::Model;
use std::ops::Range;

/// Rows handled side by side, so that every step over them is a loop the
/// compiler turns into vector instructions.
const SIDE: usize = 64;

/// Newton's method is used up to this many parameters; beyond it the
/// `P × P` Hessian costs more than it saves and the proximal-gradient
/// solver takes over.
const NEWTON_MAX_PARAMS: usize = 1_000;

/// Logistic regression for two or more classes.
///
/// It minimizes the mean negative log-likelihood plus penalties:
///
/// ```text
/// 1/n · Σᵢ −ln p(yᵢ | xᵢ) + l1 · ‖W‖₁ + l2/2 · ‖W‖²
/// ```
///
/// With two classes the model is the usual sigmoid of one linear score;
/// with more it is multinomial (softmax), as scikit-learn's default. The
/// intercepts are not penalized. scikit-learn's `C` corresponds to
/// `l2 = 1 / (C · n)`.
///
/// With at most 1 000 parameters it fits by Newton's method (IRLS) with a
/// backtracking line search, or with an L1 penalty by proximal Newton,
/// which converge to full precision in a handful of passes over the data.
/// Beyond that it uses accelerated proximal gradient (FISTA with
/// backtracking and adaptive restart), whose passes cost `O(n·d·k)`; see
/// [`Solver`]. All allocate their buffers once and nothing per iteration,
/// and every pass over the rows runs on all cores with a summation order
/// that does not depend on the thread count.
///
/// Labels are `0..k`. Without a penalty, perfectly separable classes have no
/// finite solution: the fit then returns an error (as statsmodels raises
/// `PerfectSeparationError`); add a small `l2`.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{LogisticRegression, Predict, PredictProba};
///
/// let x = Matrix::from_rows(&[
///     vec![0.0], vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![5.0],
/// ]).unwrap();
/// let y = [0, 0, 1, 0, 1, 1];
/// let m = LogisticRegression::new().fit(&x, &y).unwrap();
/// assert_eq!(m.predict(&Matrix::from_rows(&[vec![-1.0], vec![6.0]]).unwrap()).unwrap(), [0, 1]);
/// let p = m.predict_proba(&x).unwrap();
/// assert!((p[(0, 0)] + p[(0, 1)] - 1.0).abs() < 1e-15);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogisticRegression {
    l1: f64,
    l2: f64,
    fit_intercept: bool,
    max_iter: Option<usize>,
    tol: f64,
    solver: Solver,
    n_classes: Option<usize>,
}

/// The optimizer behind [`LogisticRegression`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Solver {
    /// Newton up to 1 000 parameters, proximal gradient beyond (the
    /// default).
    #[default]
    Auto,
    /// Newton's method (IRLS) with a line search; with an L1 penalty,
    /// proximal Newton, whose steps solve the penalized quadratic model by
    /// coordinate descent. Each step costs `O(n·P²)` for `P` parameters and
    /// a handful of steps reach full precision.
    Newton,
    /// Accelerated proximal gradient (FISTA): `O(n·P)` per step, for many
    /// parameters, but many more steps.
    ProximalGradient,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl LogisticRegression {
    /// Unpenalized logistic regression with intercepts.
    pub fn new() -> Self {
        Self {
            l1: 0.0,
            l2: 0.0,
            fit_intercept: true,
            max_iter: None,
            tol: 1e-9,
            solver: Solver::Auto,
            n_classes: None,
        }
    }

    /// The L1 penalty strength, `≥ 0`.
    pub fn l1(mut self, l1: f64) -> Self {
        self.l1 = l1;
        self
    }

    /// The L2 penalty strength, `≥ 0`.
    pub fn l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }

    /// Whether to fit intercepts (default `true`).
    pub fn fit_intercept(mut self, yes: bool) -> Self {
        self.fit_intercept = yes;
        self
    }

    /// The iteration cap (default 100 Newton steps or 20 000
    /// proximal-gradient steps).
    pub fn max_iter(mut self, n: usize) -> Self {
        self.max_iter = Some(n);
        self
    }

    /// The fit stops once the largest entry of the (proximal) gradient is
    /// at most `tol` (default `1e-9`).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// The optimizer (default [`Solver::Auto`]).
    pub fn solver(mut self, solver: Solver) -> Self {
        self.solver = solver;
        self
    }

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

    /// Fits the model to the rows of `x` and the class labels `y`.
    pub fn fit(&self, x: &Matrix, y: &[usize]) -> Result<FittedLogisticRegression> {
        if !(self.l1 >= 0.0 && self.l1.is_finite()) || !(self.l2 >= 0.0 && self.l2.is_finite()) {
            return Err(StatError::InvalidParameter(
                "penalties must be finite and >= 0",
            ));
        }
        if !(self.tol > 0.0) || self.max_iter == Some(0) {
            return Err(StatError::InvalidParameter(
                "tol must be > 0 and max_iter >= 1",
            ));
        }
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        let k = classes_of(y, self.n_classes)?;
        let d = x.cols();
        let problem = Problem {
            x,
            y,
            outputs: if k == 2 { 1 } else { k },
            width: d + 1,
            l2: self.l2,
            intercept: self.fit_intercept,
        };
        let params = problem
            .outputs
            .checked_mul(problem.width)
            .ok_or(StatError::InvalidParameter("allocation too large"))?;
        let mut theta = try_vec(params, 0.0)?;
        let solver = match self.solver {
            Solver::Auto if params <= NEWTON_MAX_PARAMS => Solver::Newton,
            Solver::Auto => Solver::ProximalGradient,
            s => s,
        };
        let iterations = if solver == Solver::Newton && self.l1 == 0.0 {
            newton(&problem, &mut theta, self.max_iter.unwrap_or(100), self.tol)?
        } else if solver == Solver::Newton {
            proximal_newton(
                &problem,
                &mut theta,
                self.l1,
                self.max_iter.unwrap_or(100),
                self.tol,
            )?
        } else {
            fista(
                &problem,
                &mut theta,
                self.l1,
                self.max_iter.unwrap_or(20_000),
                self.tol,
            )?
        };
        if self.l1 == 0.0 && self.l2 == 0.0 && separated(&problem, &theta) {
            // Every row is on the right side of the fitted boundary with a
            // margin: the likelihood keeps rising as the weights grow, so
            // there is no finite maximum and the weights reached are
            // arbitrary.
            return Err(StatError::InvalidParameter(
                "classes are perfectly separable, so the unpenalized fit has no finite solution; add an l2 penalty",
            ));
        }
        let mut coefficients = Matrix::try_zeros(problem.outputs, d)?;
        let mut intercepts = try_vec(problem.outputs, 0.0)?;
        for o in 0..problem.outputs {
            let w = &theta[o * problem.width..(o + 1) * problem.width];
            coefficients.row_mut(o).copy_from_slice(&w[..d]);
            intercepts[o] = w[d];
        }
        Ok(FittedLogisticRegression {
            coefficients,
            intercepts,
            n_classes: k,
            iterations,
        })
    }
}

/// The data and settings shared by both solvers. Parameters are laid out
/// as `outputs` blocks of `width = d + 1` values, the last being the
/// intercept.
struct Problem<'a> {
    x: &'a Matrix,
    y: &'a [usize],
    outputs: usize,
    width: usize,
    l2: f64,
    intercept: bool,
}

impl Problem<'_> {
    /// The linear scores of row `i` into `z`.
    #[inline]
    fn scores(&self, theta: &[f64], i: usize, z: &mut [f64]) {
        let row = self.x.row(i);
        let d = self.width - 1;
        for (o, zo) in z.iter_mut().enumerate() {
            let w = &theta[o * self.width..(o + 1) * self.width];
            *zo = dot(&w[..d], row) + w[d];
        }
    }

    /// Per-block accumulators for `n` rows, allocated once per fit.
    fn blocks(&self, with_hess: bool) -> Result<Vec<Block>> {
        let size = self.outputs * self.width;
        let hess_len = if with_hess {
            size.saturating_mul(size)
        } else {
            0
        };
        let count = par::block_count(self.x.rows(), size.saturating_add(hess_len));
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        for _ in 0..count {
            blocks.push(Block {
                loss: 0.0,
                grad: try_vec(size, 0.0)?,
                hess: if with_hess {
                    Matrix::try_zeros(size, size)?
                } else {
                    Matrix::zeros(0, 0)
                },
                cols: try_vec(self.width, [0.0; SIDE])?,
                z: try_vec(self.outputs, [0.0; SIDE])?,
                p: try_vec(self.outputs, [0.0; SIDE])?,
            });
        }
        Ok(blocks)
    }

    /// The penalized smooth objective at `theta`.
    fn loss(&self, theta: &[f64], blocks: &mut [Block]) -> f64 {
        let n = self.x.rows();
        par::blocks(blocks, n, self.width * self.outputs, |range, b| {
            b.loss = 0.0;
            self.batches(range, |rows| self.pass(theta, rows, b, false));
        });
        let total: f64 = blocks.iter().map(|b| b.loss).sum();
        total / n as f64 + self.penalty(theta)
    }

    fn penalty(&self, theta: &[f64]) -> f64 {
        if self.l2 == 0.0 {
            return 0.0;
        }
        let d = self.width - 1;
        let mut s = 0.0;
        for o in 0..self.outputs {
            let w = &theta[o * self.width..o * self.width + d];
            s += dot(w, w);
        }
        0.5 * self.l2 * s
    }

    /// Calls `f` for the rows of `range`, up to [`SIDE`] at a time, compiled
    /// for the widest vectors the CPU has.
    fn batches(&self, range: Range<usize>, mut f: impl FnMut(Range<usize>)) {
        wide(
            #[inline(always)]
            || {
                let mut at = range.start;
                while at < range.end {
                    let end = (at + SIDE).min(range.end);
                    f(at..end);
                    at = end;
                }
            },
        );
    }

    /// Lays `rows` out by column in `b.cols` (the last holds the
    /// intercept's ones) and writes their probabilities to `b.p`. Returns
    /// their loss.
    #[inline(always)]
    fn probabilities(&self, theta: &[f64], rows: Range<usize>, b: &mut Block) -> f64 {
        let d = self.width - 1;
        let len = rows.len();
        let labels = &self.y[rows.clone()];
        let data = &self.x.as_slice()[rows.start * d..rows.end * d];
        for (j, row) in data.chunks_exact(d).enumerate() {
            for (c, &v) in b.cols[..d].iter_mut().zip(row) {
                c[j] = v;
            }
        }
        b.cols[d] = [1.0; SIDE];
        for (z, w) in b.z.iter_mut().zip(theta.chunks_exact(self.width)) {
            *z = [0.0; SIDE];
            for (c, &w) in b.cols.iter().zip(w) {
                for (z, c) in z.iter_mut().zip(c) {
                    *z += w * c;
                }
            }
        }
        let mut loss = 0.0;
        if self.outputs == 1 {
            let (z, p) = (&b.z[0], &mut b.p[0]);
            for (p, z) in p.iter_mut().zip(z) {
                *p = exp_neg(-z.abs());
            }
            // ln(1 + eˢ) − y·s without overflow.
            for ((e, s), &label) in p.iter().zip(z).zip(labels) {
                loss += e.ln_1p()
                    + if label == 1 {
                        (-s).max(0.0)
                    } else {
                        s.max(0.0)
                    };
            }
            for (p, z) in p.iter_mut().zip(z) {
                *p = if *z >= 0.0 { 1.0 } else { *p } / (1.0 + *p);
            }
        } else {
            let mut top = [f64::NEG_INFINITY; SIDE];
            for z in &b.z {
                for (t, &z) in top.iter_mut().zip(z) {
                    *t = if z > *t { z } else { *t };
                }
            }
            let mut sum = [0.0; SIDE];
            for (p, z) in b.p.iter_mut().zip(&b.z) {
                for (((p, z), t), s) in p.iter_mut().zip(z).zip(&top).zip(&mut sum) {
                    *p = exp_neg(z - t);
                    *s += *p;
                }
            }
            for p in &mut b.p {
                for (p, s) in p.iter_mut().zip(&sum) {
                    *p /= s;
                }
            }
            for (j, &label) in labels.iter().enumerate() {
                loss += top[j] + sum[j].ln() - b.z[label][j];
            }
        }
        // Rows missing from the last batch count for nothing.
        for p in &mut b.p {
            p[len..].fill(0.0);
        }
        loss
    }

    /// Adds the loss of `rows`, and their gradient when asked, to the block.
    #[inline(always)]
    fn pass(&self, theta: &[f64], rows: Range<usize>, b: &mut Block, with_grad: bool) {
        b.loss += self.probabilities(theta, rows.clone(), b);
        if !with_grad {
            return;
        }
        for (j, &label) in self.y[rows].iter().enumerate() {
            if self.outputs > 1 {
                b.p[label][j] -= 1.0;
            } else if label == 1 {
                b.p[0][j] -= 1.0;
            }
        }
        for (g, r) in b.grad.chunks_exact_mut(self.width).zip(&b.p) {
            for (g, c) in g.iter_mut().zip(&b.cols) {
                *g += dot_side(r, c);
            }
        }
    }

    /// Adds the Hessian of `rows` to the block: for one output its upper
    /// triangle; for more, for each pair of outputs `a < b`, the upper
    /// triangle of their part, which is symmetric. An output's part with
    /// itself is minus the sum of its others.
    #[inline(always)]
    fn curve(&self, theta: &[f64], rows: Range<usize>, b: &mut Block) {
        self.probabilities(theta, rows, b);
        let w = self.width;
        for first in 0..self.outputs {
            let others = if self.outputs == 1 {
                0..1
            } else {
                first + 1..self.outputs
            };
            for second in others {
                let mut weight = [0.0; SIDE];
                for ((t, p), q) in weight.iter_mut().zip(&b.p[first]).zip(&b.p[second]) {
                    *t = if self.outputs == 1 {
                        p * (1.0 - p)
                    } else {
                        -p * q
                    };
                }
                for r in 0..w {
                    let mut t = weight;
                    for (t, c) in t.iter_mut().zip(&b.cols[r]) {
                        *t *= c;
                    }
                    let hrow = &mut b.hess.row_mut(first * w + r)[second * w + r..][..w - r];
                    for (h, c) in hrow.iter_mut().zip(&b.cols[r..]) {
                        *h += dot_side(&t, c);
                    }
                }
            }
        }
    }

    /// The objective and its gradient (into `grad`). Rows are summed per
    /// block in parallel, then the blocks in order, so the result does not
    /// depend on the thread count.
    fn eval(&self, theta: &[f64], grad: &mut [f64], blocks: &mut [Block]) -> f64 {
        let (n, d) = self.x.shape();
        let w = self.width;
        par::blocks(blocks, n, 2 * self.outputs * w, |range, b| {
            b.loss = 0.0;
            b.grad.fill(0.0);
            self.batches(range, |rows| self.pass(theta, rows, b, true));
        });
        grad.fill(0.0);
        let mut total = 0.0;
        for b in blocks.iter() {
            total += b.loss;
            for (g, v) in grad.iter_mut().zip(&b.grad) {
                *g += v;
            }
        }
        let inv = 1.0 / n as f64;
        grad.iter_mut().for_each(|g| *g *= inv);
        for o in 0..self.outputs {
            for j in 0..d {
                grad[o * w + j] += self.l2 * theta[o * w + j];
            }
            if !self.intercept {
                grad[o * w + d] = 0.0;
            }
        }
        total * inv + self.penalty(theta)
    }

    /// The Hessian at `theta`, from every `every`-th batch of [`SIDE`] rows.
    fn hessian(&self, theta: &[f64], hess: &mut Matrix, blocks: &mut [Block], every: usize) {
        let (n, d) = self.x.shape();
        let (w, k) = (self.width, self.outputs);
        let size = k * w;
        let batches = n.div_ceil(SIDE).div_ceil(every);
        par::blocks(blocks, batches, SIDE * size * (size + 1) / 2, |range, b| {
            b.hess.as_mut_slice().fill(0.0);
            wide(
                #[inline(always)]
                || {
                    for at in range {
                        let start = at * every * SIDE;
                        self.curve(theta, start..(start + SIDE).min(n), b);
                    }
                },
            );
        });
        let last = (batches - 1) * every * SIDE;
        let rows = (batches - 1) * SIDE + SIDE.min(n - last);
        let inv = 1.0 / rows as f64;
        hess.as_mut_slice().fill(0.0);
        for a in 0..k {
            for o in a + usize::from(k > 1)..k {
                for r in 0..w {
                    for c in r..w {
                        let sum: f64 = blocks.iter().map(|b| b.hess[(a * w + r, o * w + c)]).sum();
                        for (r, c) in [(r, c), (c, r)] {
                            hess[(a * w + r, o * w + c)] = sum * inv;
                            hess[(o * w + r, a * w + c)] = sum * inv;
                        }
                    }
                }
            }
        }
        if k > 1 {
            for a in 0..k {
                for r in 0..w {
                    for c in 0..w {
                        let others = (0..k).filter(|&o| o != a);
                        let v: f64 = others.map(|o| hess[(a * w + r, o * w + c)]).sum();
                        hess[(a * w + r, a * w + c)] = -v;
                    }
                }
            }
        }
        for o in 0..k {
            for j in 0..d {
                hess[(o * w + j, o * w + j)] += self.l2;
            }
            if !self.intercept {
                // Pin the intercept: its row and column become the identity.
                let idx = o * w + d;
                for c in 0..size {
                    hess[(idx, c)] = 0.0;
                    hess[(c, idx)] = 0.0;
                }
                hess[(idx, idx)] = 1.0;
            }
        }
    }
}

/// The dot product of two batches.
#[inline(always)]
fn dot_side(a: &[f64; SIDE], b: &[f64; SIDE]) -> f64 {
    let mut s = [0.0; 8];
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for ((s, a), b) in s.iter_mut().zip(a).zip(b) {
            *s += a * b;
        }
    }
    s.iter().sum()
}

/// `eˣ` for `x ≤ 0`, to about the last bit, without a branch, so that a loop
/// over it becomes vector instructions; 0 below −708.
#[inline(always)]
fn exp_neg(x: f64) -> f64 {
    // x = m·ln 2 + r with |r| ≤ ln 2 / 2; adding 1.5 · 2⁵² rounds m to a
    // whole number, left in the low bits.
    const ROUND: f64 = 6_755_399_441_055_744.0;
    const LN2_HIGH: f64 = 0.693_147_180_369_123_8;
    const LN2_LOW: f64 = 1.908_214_929_270_587_7e-10;
    // 1/12!, …, 1/2!, 1, 1.
    const C: [f64; 13] = [
        1.0 / 479_001_600.0,
        1.0 / 39_916_800.0,
        1.0 / 3_628_800.0,
        1.0 / 362_880.0,
        1.0 / 40_320.0,
        1.0 / 5_040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ];
    let low = x < -708.0;
    let x = if low { -708.0 } else { x };
    let t = x * std::f64::consts::LOG2_E + ROUND;
    let m = t - ROUND;
    let r = (x - m * LN2_HIGH) - m * LN2_LOW;
    let mut p = 1.0 / 6_227_020_800.0;
    for c in C {
        p = p * r + c;
    }
    let power = f64::from_bits((t.to_bits() << 52).wrapping_add(1.0f64.to_bits()));
    if low {
        0.0
    } else {
        p * power
    }
}

/// How many batches to skip between two that the Hessian is taken from: on
/// big tables some of the rows tell the curvature well enough. The gradient
/// always takes them all, so the minimum found is the same.
fn hessian_stride(n: usize, size: usize) -> usize {
    (n / size.saturating_mul(1024).max(1 << 16)).max(1)
}

/// One block's accumulators and scratch.
struct Block {
    loss: f64,
    grad: Vec<f64>,
    /// Upper triangle used; empty when no Hessian is needed.
    hess: Matrix,
    /// The rows in hand by column, and their scores and probabilities by
    /// output.
    cols: Vec<[f64; SIDE]>,
    z: Vec<[f64; SIDE]>,
    p: Vec<[f64; SIDE]>,
}

/// Whether every row's own class has the strictly highest score.
fn separated(problem: &Problem<'_>, theta: &[f64]) -> bool {
    let mut z = [0.0; 64];
    if problem.outputs > z.len() {
        return false;
    }
    let z = &mut z[..problem.outputs];
    (0..problem.x.rows()).all(|i| {
        problem.scores(theta, i, z);
        let label = problem.y[i];
        if problem.outputs == 1 {
            if label == 1 {
                z[0] > 0.0
            } else {
                z[0] < 0.0
            }
        } else {
            z.iter()
                .enumerate()
                .all(|(c, v)| c == label || *v < z[label])
        }
    })
}

#[inline]
fn sigmoid(s: f64) -> f64 {
    if s >= 0.0 {
        1.0 / (1.0 + (-s).exp())
    } else {
        let e = s.exp();
        e / (1.0 + e)
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Damped Newton's method. The multinomial Hessian is singular along the
/// softmax's shift direction; the gradient has no component there, so a
/// tiny diagonal shift makes the system solvable without changing the step.
fn newton(problem: &Problem<'_>, theta: &mut [f64], max_iter: usize, tol: f64) -> Result<usize> {
    let size = theta.len();
    let mut grad = try_vec(size, 0.0)?;
    let mut step = try_vec(size, 0.0)?;
    let mut trial = try_vec(size, 0.0)?;
    let mut hess = Matrix::try_zeros(size, size)?;
    let mut work = Matrix::try_zeros(size, size)?;
    let mut blocks = problem.blocks(true)?;
    let mut next = try_vec(size, 0.0)?;
    let mut every = hessian_stride(problem.x.rows(), size);
    let mut f = problem.eval(theta, &mut grad, &mut blocks);
    for iter in 1..=max_iter {
        if !f.is_finite() {
            break;
        }
        let steepest = max_abs(&grad);
        if steepest <= tol {
            return Ok(iter - 1);
        }
        problem.hessian(theta, &mut hess, &mut blocks, every);
        let scale = (0..size).fold(0.0_f64, |m, i| m.max(hess[(i, i)]));
        let mut jitter = 1e-12 * scale.max(1e-300);
        let mut solved = false;
        while !solved {
            work.as_mut_slice().copy_from_slice(hess.as_slice());
            for i in 0..size {
                work[(i, i)] += jitter;
            }
            solved = cholesky_solve_in_place(&mut work, &grad, &mut step);
            if !solved {
                if jitter >= scale {
                    break;
                }
                jitter *= 100.0;
            }
        }
        if !solved {
            break;
        }
        let slope = dot(&grad, &step);
        if !(slope > 0.0) {
            break;
        }
        // Backtracking (Armijo) line search along −step.
        let mut t = 1.0;
        let mut accepted = false;
        for _ in 0..60 {
            for ((tr, th), s) in trial.iter_mut().zip(theta.iter()).zip(&step) {
                *tr = th - t * s;
            }
            let ft = problem.eval(&trial, &mut next, &mut blocks);
            // Close to the minimum the loss no longer shows the progress
            // that the gradient does.
            let level = ft <= f + 1e-13 * f.abs() && max_abs(&next) <= 0.5 * steepest;
            if level || ft <= f - 1e-4 * t * slope {
                accepted = true;
                f = ft;
                break;
            }
            t *= 0.5;
        }
        if !accepted {
            if every > 1 {
                every = 1;
                continue;
            }
            // No further decrease is possible in floating point: accept
            // the point if its gradient is already tiny.
            if max_abs(&grad) <= tol.sqrt() {
                return Ok(iter);
            }
            break;
        }
        theta.copy_from_slice(&trial);
        std::mem::swap(&mut grad, &mut next);
        if max_abs(&grad) > 0.25 * steepest && iter > 2 {
            every = 1;
        }
    }
    Err(StatError::NoConvergence {
        algorithm: "logistic regression (Newton)",
        iterations: max_iter,
    })
}

/// Proximal Newton for the L1-penalized objective: each step minimizes the
/// quadratic model `gᵀδ + ½δᵀHδ + l1‖θ + δ‖₁` by coordinate descent (as
/// newGLMNET does), then a line search on the true objective takes it.
fn proximal_newton(
    problem: &Problem<'_>,
    theta: &mut [f64],
    l1: f64,
    max_iter: usize,
    tol: f64,
) -> Result<usize> {
    let size = theta.len();
    let width = problem.width;
    let d = width - 1;
    let penalized = |j: usize| j % width < d;
    let mut grad = try_vec(size, 0.0)?;
    let mut hess = Matrix::try_zeros(size, size)?;
    let mut delta = try_vec(size, 0.0)?;
    let mut h_delta = try_vec(size, 0.0)?;
    let mut trial = try_vec(size, 0.0)?;
    let mut blocks = problem.blocks(true)?;
    let l1_norm = |t: &[f64]| -> f64 {
        t.iter()
            .enumerate()
            .filter(|(j, _)| penalized(*j))
            .map(|(_, v)| v.abs())
            .sum()
    };
    for iter in 1..=max_iter {
        let f = problem.eval(theta, &mut grad, &mut blocks) + l1 * l1_norm(theta);
        problem.hessian(theta, &mut hess, &mut blocks, 1);
        if !f.is_finite() {
            break;
        }
        // Optimality: the minimum-norm subgradient.
        let mut violation: f64 = 0.0;
        for j in 0..size {
            let g = grad[j];
            let v = if !penalized(j) {
                g.abs()
            } else if theta[j] != 0.0 {
                (g + l1 * theta[j].signum()).abs()
            } else {
                (g.abs() - l1).max(0.0)
            };
            violation = violation.max(v);
        }
        if violation <= tol {
            return Ok(iter - 1);
        }
        // Coordinate descent on the quadratic model.
        delta.iter_mut().for_each(|v| *v = 0.0);
        h_delta.iter_mut().for_each(|v| *v = 0.0);
        let scale = (0..size).fold(0.0_f64, |m, i| m.max(hess[(i, i)]));
        let floor = 1e-12 * scale.max(1e-300);
        for _ in 0..500 {
            let mut max_change: f64 = 0.0;
            let mut max_value: f64 = 0.0;
            for j in 0..size {
                let a = hess[(j, j)].max(floor);
                let b = grad[j] + h_delta[j] - hess[(j, j)] * delta[j];
                let current = theta[j] + delta[j];
                let target = theta[j] - b / a;
                let new = if penalized(j) {
                    soft_threshold(target, l1 / a)
                } else {
                    target
                };
                let change = new - current;
                if change != 0.0 {
                    delta[j] += change;
                    for (hd, h) in h_delta.iter_mut().zip(hess.row(j)) {
                        *hd += change * h;
                    }
                }
                max_change = max_change.max(change.abs());
                max_value = max_value.max(new.abs());
            }
            if max_change <= 1e-13 * max_value.max(1.0) {
                break;
            }
        }
        // Predicted decrease, negative for a descent direction.
        for ((tr, th), dl) in trial.iter_mut().zip(theta.iter()).zip(&delta) {
            *tr = th + dl;
        }
        let decrease = dot(&grad, &delta) + l1 * (l1_norm(&trial) - l1_norm(theta));
        if !(decrease < 0.0) {
            break;
        }
        let mut t = 1.0;
        let mut accepted = false;
        for _ in 0..60 {
            for ((tr, th), dl) in trial.iter_mut().zip(theta.iter()).zip(&delta) {
                *tr = th + t * dl;
            }
            let ft = problem.loss(&trial, &mut blocks) + l1 * l1_norm(&trial);
            if ft <= f + 1e-4 * t * decrease {
                accepted = true;
                break;
            }
            t *= 0.5;
        }
        if !accepted {
            if violation <= tol.sqrt() {
                return Ok(iter);
            }
            break;
        }
        theta.copy_from_slice(&trial);
    }
    Err(StatError::NoConvergence {
        algorithm: "logistic regression (proximal Newton)",
        iterations: max_iter,
    })
}

/// Solves `A x = b` for symmetric positive-definite `A` by Cholesky,
/// overwriting the lower triangle of `a` with the factor. Allocates nothing.
/// Returns `false` if `a` is not numerically positive-definite.
fn cholesky_solve_in_place(a: &mut Matrix, b: &[f64], x: &mut [f64]) -> bool {
    let n = b.len();
    for j in 0..n {
        let mut diag = a[(j, j)];
        for k in 0..j {
            diag -= a[(j, k)] * a[(j, k)];
        }
        if !(diag > 0.0) || !diag.is_finite() {
            return false;
        }
        let l = diag.sqrt();
        a[(j, j)] = l;
        let inv = 1.0 / l;
        for i in j + 1..n {
            let mut v = a[(i, j)];
            for k in 0..j {
                v -= a[(i, k)] * a[(j, k)];
            }
            a[(i, j)] = v * inv;
        }
    }
    // L y = b, then Lᵀ x = y.
    for i in 0..n {
        let mut v = b[i];
        for k in 0..i {
            v -= a[(i, k)] * x[k];
        }
        x[i] = v / a[(i, i)];
    }
    for i in (0..n).rev() {
        let mut v = x[i];
        for k in i + 1..n {
            v -= a[(k, i)] * x[k];
        }
        x[i] = v / a[(i, i)];
    }
    true
}

/// FISTA with backtracking and adaptive (function-value) restart.
fn fista(
    problem: &Problem<'_>,
    theta: &mut [f64],
    l1: f64,
    max_iter: usize,
    tol: f64,
) -> Result<usize> {
    let size = theta.len();
    let d = problem.width - 1;
    let mut v = theta.to_vec();
    let mut next = try_vec(size, 0.0)?;
    let mut grad = try_vec(size, 0.0)?;
    let mut blocks = problem.blocks(false)?;
    let l1_norm = |t: &[f64]| -> f64 {
        let mut s = 0.0;
        for o in 0..problem.outputs {
            s += t[o * problem.width..o * problem.width + d]
                .iter()
                .map(|v| v.abs())
                .sum::<f64>();
        }
        s
    };
    let mut lipschitz = 1.0;
    let mut momentum: f64 = 1.0;
    let mut f_theta = problem.loss(theta, &mut blocks) + l1 * l1_norm(theta);
    for iter in 1..=max_iter {
        let fv = problem.eval(&v, &mut grad, &mut blocks);
        // Backtracking on the quadratic upper bound.
        let mut f_next;
        let mut tries = 0;
        loop {
            let inv = 1.0 / lipschitz;
            for (j, ((nx, vj), gj)) in next.iter_mut().zip(&v).zip(&grad).enumerate() {
                let u = vj - inv * gj;
                *nx = if j % problem.width < d {
                    soft_threshold(u, l1 * inv)
                } else {
                    u
                };
            }
            f_next = problem.loss(&next, &mut blocks);
            let mut lin = 0.0;
            let mut quad = 0.0;
            for ((nx, vj), gj) in next.iter().zip(&v).zip(&grad) {
                let diff = nx - vj;
                lin += gj * diff;
                quad += diff * diff;
            }
            if f_next <= fv + lin + 0.5 * lipschitz * quad * (1.0 + 1e-12) || tries >= 100 {
                break;
            }
            lipschitz *= 2.0;
            tries += 1;
        }
        // Size of the proximal-gradient mapping, the analogue of ‖∇f‖.
        let mut mapping: f64 = 0.0;
        for (nx, vj) in next.iter().zip(&v) {
            mapping = mapping.max(lipschitz * (nx - vj).abs());
        }
        let f_new = f_next + l1 * l1_norm(&next);
        if f_new > f_theta {
            // Restart: drop the momentum and take a plain step from theta.
            momentum = 1.0;
            v.copy_from_slice(theta);
            continue;
        }
        let new_momentum = 0.5 * (1.0 + (1.0 + 4.0 * momentum * momentum).sqrt());
        let beta = (momentum - 1.0) / new_momentum;
        for ((vj, nx), th) in v.iter_mut().zip(&next).zip(theta.iter()) {
            *vj = nx + beta * (nx - th);
        }
        theta.copy_from_slice(&next);
        momentum = new_momentum;
        f_theta = f_new;
        if mapping <= tol {
            return Ok(iter);
        }
        // Let the step size grow again slowly.
        lipschitz *= 0.95;
    }
    Err(StatError::NoConvergence {
        algorithm: "logistic regression (proximal gradient)",
        iterations: max_iter,
    })
}

/// A fitted [`LogisticRegression`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedLogisticRegression {
    /// One row of weights per score: a single row for two classes (the
    /// score of class 1), otherwise one row per class.
    pub coefficients: Matrix,
    /// One intercept per row of `coefficients`.
    pub intercepts: Vec<f64>,
    /// The number of classes.
    pub n_classes: usize,
    /// Solver iterations used.
    pub iterations: usize,
}

impl FittedLogisticRegression {
    /// The model whose coefficients and intercepts are the weighted means
    /// of `models`' (alike when `weights` is `None`), as mimir's
    /// `linear.Merge` averages them: how models fit on separate shares of
    /// the rows become one. The models must have the same features and
    /// classes.
    pub fn merge(models: &[&Self], weights: Option<&[f64]>) -> Result<Self> {
        let w = super::tree::merge_weights(models.len(), weights)?;
        let first = models[0];
        let (r, c) = first.coefficients.shape();
        let mut coefficients = Matrix::zeros(r, c);
        let mut intercepts = vec![0.0; first.intercepts.len()];
        for (m, &wi) in models.iter().zip(&w) {
            check_len(first.n_classes, m.n_classes)?;
            check_len(c, m.coefficients.cols())?;
            check_len(r, m.coefficients.rows())?;
            for (o, v) in coefficients
                .as_mut_slice()
                .iter_mut()
                .zip(m.coefficients.as_slice())
            {
                *o += wi * v;
            }
            for (o, v) in intercepts.iter_mut().zip(&m.intercepts) {
                *o += wi * v;
            }
        }
        Ok(Self {
            coefficients,
            intercepts,
            n_classes: first.n_classes,
            iterations: models.iter().map(|m| m.iterations).max().unwrap_or(0),
        })
    }

    /// The class probabilities of one row, written into `out` (length
    /// `n_classes`). Never allocates.
    pub fn predict_proba_one(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        check_len(self.coefficients.cols(), row.len())?;
        check_len(self.n_classes, out.len())?;
        check_finite(row)?;
        self.proba_row(row, out);
        Ok(())
    }

    #[inline]
    fn proba_row(&self, row: &[f64], out: &mut [f64]) {
        if self.n_classes == 2 {
            let p = sigmoid(dot(self.coefficients.row(0), row) + self.intercepts[0]);
            out[0] = 1.0 - p;
            out[1] = p;
        } else {
            for (k, o) in out.iter_mut().enumerate() {
                *o = dot(self.coefficients.row(k), row) + self.intercepts[k];
            }
            softmax_in_place(out);
        }
    }
}

impl Describe for FittedLogisticRegression {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let two = self.n_classes == 2;
        let link = if two { "sigmoid" } else { "softmax" };
        let y = saved::linear(b, &self.coefficients, &self.intercepts, link)?;
        if two {
            b.odds(y)
        } else {
            b.classes(y)
        }
    }
}

impl Restore for FittedLogisticRegression {
    fn restore(model: &Model) -> Result<Self> {
        if saved::Tables::of(model, "Weight")?.is("Machine") {
            // A linear machine's decision values are no log-odds.
            return Err(OTHER);
        }
        let (coefficients, intercepts, n_classes) = saved::read_linear(model)?;
        let scores = if n_classes == 2 { 1 } else { n_classes };
        if n_classes < 2 || intercepts.len() != scores {
            return Err(OTHER);
        }
        Ok(Self {
            coefficients,
            intercepts,
            n_classes,
            iterations: 0,
        })
    }
}

impl Predict for FittedLogisticRegression {
    type Output = usize;

    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_predict(x, self.coefficients.cols())?;
        check_len(x.rows(), out.len())?;
        let work = x.cols() * self.coefficients.rows();
        par::rows(out, 1, work, |first, block| {
            for (j, o) in block.iter_mut().enumerate() {
                *o = self.label_row(x.row(first + j));
            }
        });
        Ok(())
    }
}

impl FittedLogisticRegression {
    #[inline]
    fn label_row(&self, row: &[f64]) -> usize {
        if self.n_classes == 2 {
            return usize::from(dot(self.coefficients.row(0), row) + self.intercepts[0] > 0.0);
        }
        let mut best = 0;
        let mut best_score = f64::NEG_INFINITY;
        for k in 0..self.n_classes {
            let s = dot(self.coefficients.row(k), row) + self.intercepts[k];
            if s > best_score {
                best_score = s;
                best = k;
            }
        }
        best
    }
}

impl PredictProba for FittedLogisticRegression {
    fn n_classes(&self) -> usize {
        self.n_classes
    }

    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.coefficients.cols())?;
        check_out(out, x.rows(), self.n_classes)?;
        let k = self.n_classes;
        let work = x.cols() * self.coefficients.rows();
        par::rows(out.as_mut_slice(), k, work, |first, block| {
            for (j, row) in block.chunks_exact_mut(k).enumerate() {
                self.proba_row(x.row(first + j), row);
            }
        });
        Ok(())
    }
}

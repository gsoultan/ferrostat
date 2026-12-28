//! k-means clustering with k-means++ initialization.

use super::{
    check_len, check_out, check_predict, check_train, par, sq_dist, try_vec, Predict, Transform,
};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::saved::{self, Builder, Describe, Restore, Tables, DAMAGED, OTHER};
use crate::model::Model;
use crate::random::Rng;

/// k-means clustering: `k` centroids that minimize the summed squared
/// distance of each row to its nearest centroid (the inertia).
///
/// Centroids start from greedy k-means++ (each new centroid is the best of
/// `2 + ⌊ln k⌋` candidates drawn in proportion to squared distance, as
/// scikit-learn does), then Lloyd's iterations move them until the total
/// squared centroid shift falls below `tol` times the mean feature
/// variance. A cluster that empties is re-seeded with the row farthest from
/// its centroid. With `n_init > 1` the best of several runs is kept.
///
/// Each iteration costs `O(n·k·d)` and allocates nothing; memory beyond the
/// data is `O(n + k·d)`.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{KMeans, Predict};
/// use ferrostat::random::Rng;
///
/// let x = Matrix::from_rows(&[
///     vec![0.0, 0.0], vec![0.1, 0.0], vec![0.0, 0.1],
///     vec![9.0, 9.0], vec![9.1, 9.0], vec![9.0, 9.1],
/// ]).unwrap();
/// let m = KMeans::new(2).fit(&x, &mut Rng::seed_from_u64(7)).unwrap();
/// let labels = m.predict(&x).unwrap();
/// assert_eq!(labels[0], labels[1]);
/// assert_ne!(labels[0], labels[3]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KMeans {
    k: usize,
    n_init: usize,
    max_iter: usize,
    tol: f64,
}

impl KMeans {
    /// `k` clusters, one initialization, at most 300 iterations, `tol = 1e-4`.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            n_init: 1,
            max_iter: 300,
            tol: 1e-4,
        }
    }

    /// Runs this many initializations and keeps the lowest inertia.
    pub fn n_init(mut self, n: usize) -> Self {
        self.n_init = n;
        self
    }

    /// The most Lloyd iterations per run.
    pub fn max_iter(mut self, n: usize) -> Self {
        self.max_iter = n;
        self
    }

    /// Convergence threshold, relative to the mean feature variance.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Clusters the rows of `x`. Reaching `max_iter` without converging is
    /// not an error (the centroids are still a valid clustering);
    /// [`FittedKMeans::converged`] reports it.
    pub fn fit(&self, x: &Matrix, rng: &mut Rng) -> Result<FittedKMeans> {
        if self.k == 0 || self.n_init == 0 || self.max_iter == 0 {
            return Err(StatError::InvalidParameter(
                "k, n_init and max_iter must be >= 1",
            ));
        }
        if !(self.tol >= 0.0 && self.tol.is_finite()) {
            return Err(StatError::InvalidParameter("tol must be finite and >= 0"));
        }
        check_train(x)?;
        let (n, d) = x.shape();
        if self.k > n {
            return Err(StatError::NotEnoughData {
                needed: self.k,
                got: n,
            });
        }
        // Absolute tolerance: tol × mean of the feature variances.
        let mean = x.col_means();
        let mut var_sum = 0.0;
        for i in 0..n {
            var_sum += sq_dist(x.row(i), &mean);
        }
        let tol = self.tol * var_sum / (n as f64 * d as f64);

        let mut ws = Workspace {
            centroids: Matrix::try_zeros(self.k, d)?,
            sums: Matrix::try_zeros(self.k, d)?,
            counts: try_vec(self.k, 0usize)?,
            dist: try_vec(n, 0.0)?,
            half_gap: try_vec(self.k, 0.0)?,
            moved: try_vec(self.k, 0.0)?,
            partial: try_vec(par::block_count(n, 1), 0.0)?,
            blocks: {
                let count = par::block_count(n, self.k * (d + 2));
                let mut v = Vec::new();
                v.try_reserve_exact(count)
                    .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
                for b in 0..count {
                    let range = par::block_range(b, n, count);
                    v.push(KBlock {
                        start: range.start,
                        bounds: try_vec(range.len(), Bounds::default())?,
                        sums: Matrix::try_zeros(self.k, d)?,
                        added: try_vec(self.k, 0usize)?,
                        removed: try_vec(self.k, 0usize)?,
                    });
                }
                v
            },
        };
        let mut best: Option<FittedKMeans> = None;
        for _ in 0..self.n_init {
            plus_plus(x, self.k, rng, &mut ws)?;
            let (inertia, iterations, converged) = lloyd(x, self.max_iter, tol, &mut ws);
            if best.as_ref().is_none_or(|b| inertia < b.inertia) {
                best = Some(FittedKMeans {
                    centroids: ws.centroids.clone(),
                    inertia,
                    iterations,
                    converged,
                    scale: Vec::new(),
                });
            }
        }
        best.ok_or(StatError::EmptyInput)
    }
}

struct Workspace {
    centroids: Matrix,
    sums: Matrix,
    counts: Vec<usize>,
    /// Squared distance of each row to its nearest seed (k-means++).
    dist: Vec<f64>,
    /// Half the distance from each centroid to its nearest other centroid.
    half_gap: Vec<f64>,
    /// How far each centroid moved in the last update.
    moved: Vec<f64>,
    /// Per-block partial sums, combined in order (deterministic).
    partial: Vec<f64>,
    /// The rows split into fixed blocks, each with its rows' bounds and
    /// its share of the cluster sums.
    blocks: Vec<KBlock>,
}

/// One block of rows: their Hamerly bounds, and the changes they make to
/// the cluster sums and counts in an iteration.
struct KBlock {
    start: usize,
    bounds: Vec<Bounds>,
    sums: Matrix,
    added: Vec<usize>,
    removed: Vec<usize>,
}

/// `Σᵢ f(i)` over the rows, in parallel and in a fixed order.
fn par_sum(partial: &mut [f64], n: usize, work: usize, f: impl Fn(usize) -> f64 + Sync) -> f64 {
    par::blocks(partial, n, work, |range, s| {
        let mut acc = 0.0;
        for i in range {
            acc += f(i);
        }
        *s = acc;
    });
    partial.iter().sum()
}

/// Greedy k-means++ seeding into `ws.centroids`.
fn plus_plus(x: &Matrix, k: usize, rng: &mut Rng, ws: &mut Workspace) -> Result<()> {
    let (n, d) = x.shape();
    let first = rng.index(n).ok_or(StatError::EmptyInput)?;
    ws.centroids.row_mut(0).copy_from_slice(x.row(first));
    par::rows(&mut ws.dist, 1, d, |start, block| {
        for (j, dv) in block.iter_mut().enumerate() {
            *dv = sq_dist(x.row(start + j), x.row(first));
        }
    });
    let trials = 2 + (k as f64).ln() as usize;
    for c in 1..k {
        let total = par_sum(&mut ws.partial, n, 1, |i| ws.dist[i]);
        let mut best_row = 0;
        let mut best_pot = f64::INFINITY;
        for _ in 0..trials {
            // Draw a row with probability ∝ its squared distance.
            let row = if total > 0.0 {
                let target = rng.next_f64() * total;
                let mut acc = 0.0;
                let mut pick = n - 1;
                for (i, dv) in ws.dist.iter().enumerate() {
                    acc += dv;
                    if acc > target {
                        pick = i;
                        break;
                    }
                }
                pick
            } else {
                rng.index(n).ok_or(StatError::EmptyInput)?
            };
            let dist = &ws.dist;
            let pot = par_sum(&mut ws.partial, n, d, |i| {
                dist[i].min(sq_dist(x.row(i), x.row(row)))
            });
            if pot < best_pot {
                best_pot = pot;
                best_row = row;
            }
        }
        ws.centroids.row_mut(c).copy_from_slice(x.row(best_row));
        par::rows(&mut ws.dist, 1, d, |start, block| {
            for (j, dv) in block.iter_mut().enumerate() {
                *dv = dv.min(sq_dist(x.row(start + j), x.row(best_row)));
            }
        });
    }
    Ok(())
}

/// Index and squared distance of the centroid nearest `row`.
#[inline]
fn nearest_centroid(centroids: &Matrix, row: &[f64]) -> (usize, f64) {
    let mut best = 0;
    let mut best_d = f64::INFINITY;
    for c in 0..centroids.rows() {
        let dv = sq_dist(row, centroids.row(c));
        if dv < best_d {
            best_d = dv;
            best = c;
        }
    }
    (best, best_d)
}

/// A row's cluster, an upper bound on its distance to that centroid and a
/// lower bound on its distance to every other centroid (Hamerly 2010).
#[derive(Debug, Clone, Copy, Default)]
struct Bounds {
    label: usize,
    upper: f64,
    lower: f64,
}

/// The nearest and second-nearest centroid distances of `row`.
#[inline]
fn two_nearest(centroids: &Matrix, row: &[f64]) -> Bounds {
    let (mut best, mut first, mut second) = (0, f64::INFINITY, f64::INFINITY);
    for c in 0..centroids.rows() {
        let dv = sq_dist(row, centroids.row(c));
        if dv < first {
            second = first;
            first = dv;
            best = c;
        } else if dv < second {
            second = dv;
        }
    }
    Bounds {
        label: best,
        upper: first.sqrt(),
        lower: second.sqrt(),
    }
}

/// Exact cluster sums and counts of the current labels into `ws.sums` and
/// `ws.counts`: per block in parallel, then the blocks in order.
fn exact_sums(x: &Matrix, ws: &mut Workspace) {
    let (n, d) = x.shape();
    par::blocks(&mut ws.blocks, n, d, |range, blk| {
        blk.sums.as_mut_slice().iter_mut().for_each(|v| *v = 0.0);
        blk.added.iter_mut().for_each(|c| *c = 0);
        for (b, i) in blk.bounds.iter().zip(range) {
            blk.added[b.label] += 1;
            for (s, v) in blk.sums.row_mut(b.label).iter_mut().zip(x.row(i)) {
                *s += v;
            }
        }
    });
    ws.sums.as_mut_slice().iter_mut().for_each(|v| *v = 0.0);
    ws.counts.iter_mut().for_each(|c| *c = 0);
    for blk in &ws.blocks {
        for (t, v) in ws.sums.as_mut_slice().iter_mut().zip(blk.sums.as_slice()) {
            *t += v;
        }
        for (t, v) in ws.counts.iter_mut().zip(&blk.added) {
            *t += v;
        }
    }
}

/// Lloyd's iterations from the centroids in `ws`, accelerated by Hamerly's
/// bounds: a row whose upper bound stays below both its lower bound and
/// half the gap from its centroid to the nearest other one cannot change
/// cluster, so its `k` distances are skipped. Cluster sums are updated only
/// by the rows that move, and recomputed exactly at the end, so the
/// centroids returned are exactly the means of their rows. Late
/// iterations touch only a few rows.
///
/// Returns the inertia, the iterations used and whether the run converged.
fn lloyd(x: &Matrix, max_iter: usize, tol: f64, ws: &mut Workspace) -> (f64, usize, bool) {
    let (n, d) = x.shape();
    let k = ws.centroids.rows();
    // First assignment: exact nearest and second-nearest distances.
    {
        let centroids = &ws.centroids;
        par::blocks(&mut ws.blocks, n, k * d, |range, blk| {
            for (b, i) in blk.bounds.iter_mut().zip(range) {
                *b = two_nearest(centroids, x.row(i));
            }
        });
    }
    exact_sums(x, ws);
    let mut result = (max_iter, false);
    for iter in 1..=max_iter {
        reseed_empty(x, ws);
        // Update, measuring how far each centroid moved.
        let mut shift = 0.0;
        for c in 0..k {
            ws.moved[c] = 0.0;
            if ws.counts[c] == 0 {
                continue;
            }
            let inv = 1.0 / ws.counts[c] as f64;
            let mut moved = 0.0;
            for j in 0..d {
                let new = ws.sums[(c, j)] * inv;
                let delta = new - ws.centroids[(c, j)];
                moved += delta * delta;
                ws.centroids[(c, j)] = new;
            }
            shift += moved;
            ws.moved[c] = moved.sqrt();
        }
        if shift <= tol {
            result = (iter, true);
            break;
        }
        if iter == max_iter {
            break;
        }
        // The largest and second-largest movements loosen lower bounds.
        let (mut top, mut top_c, mut second) = (0.0_f64, 0, 0.0_f64);
        for (c, &m) in ws.moved.iter().enumerate() {
            if m > top {
                second = top;
                top = m;
                top_c = c;
            } else if m > second {
                second = m;
            }
        }
        // Half-gaps between centroids, O(k²·d).
        for a in 0..k {
            let mut nearest = f64::INFINITY;
            for b in 0..k {
                if a != b {
                    nearest = nearest.min(sq_dist(ws.centroids.row(a), ws.centroids.row(b)));
                }
            }
            ws.half_gap[a] = 0.5 * nearest.sqrt();
        }
        // One parallel pass: loosen bounds, re-check, reassign, and record
        // each move's change to the sums.
        let (centroids, half_gap, moved) = (&ws.centroids, &ws.half_gap, &ws.moved);
        par::blocks(&mut ws.blocks, n, k * d / 4 + d, |range, blk| {
            blk.sums.as_mut_slice().iter_mut().for_each(|v| *v = 0.0);
            blk.added.iter_mut().for_each(|c| *c = 0);
            blk.removed.iter_mut().for_each(|c| *c = 0);
            for (b, i) in blk.bounds.iter_mut().zip(range) {
                b.upper += moved[b.label];
                b.lower -= if b.label == top_c { second } else { top };
                let bound = half_gap[b.label].max(b.lower);
                if b.upper <= bound {
                    continue;
                }
                let row = x.row(i);
                b.upper = sq_dist(row, centroids.row(b.label)).sqrt();
                if b.upper <= bound {
                    continue;
                }
                let old = b.label;
                *b = two_nearest(centroids, row);
                if b.label != old {
                    blk.removed[old] += 1;
                    blk.added[b.label] += 1;
                    for j in 0..d {
                        blk.sums[(old, j)] -= row[j];
                        blk.sums[(b.label, j)] += row[j];
                    }
                }
            }
        });
        for blk in &ws.blocks {
            for (t, v) in ws.sums.as_mut_slice().iter_mut().zip(blk.sums.as_slice()) {
                *t += v;
            }
            for c in 0..k {
                ws.counts[c] = ws.counts[c] + blk.added[c] - blk.removed[c];
            }
        }
    }
    // Exact means of the final clusters.
    exact_sums(x, ws);
    for c in 0..k {
        if ws.counts[c] == 0 {
            continue;
        }
        let inv = 1.0 / ws.counts[c] as f64;
        for j in 0..d {
            ws.centroids[(c, j)] = ws.sums[(c, j)] * inv;
        }
    }
    (inertia(x, ws), result.0, result.1)
}

/// Gives each empty cluster the row farthest from its centroid (taken
/// from a cluster with more than one row). Exact distances: this is rare.
fn reseed_empty(x: &Matrix, ws: &mut Workspace) {
    let d = x.cols();
    for c in 0..ws.centroids.rows() {
        if ws.counts[c] > 0 {
            continue;
        }
        let mut far: Option<(usize, usize)> = None;
        let mut far_d = f64::NEG_INFINITY;
        for (bi, blk) in ws.blocks.iter().enumerate() {
            for (j, b) in blk.bounds.iter().enumerate() {
                if ws.counts[b.label] <= 1 {
                    continue;
                }
                let dv = sq_dist(x.row(blk.start + j), ws.centroids.row(b.label));
                if dv > far_d {
                    far_d = dv;
                    far = Some((bi, j));
                }
            }
        }
        let Some((bi, j)) = far else { continue };
        let i = ws.blocks[bi].start + j;
        let old = ws.blocks[bi].bounds[j].label;
        let row = x.row(i);
        for v in 0..d {
            ws.sums[(old, v)] -= row[v];
        }
        ws.counts[old] -= 1;
        ws.sums.row_mut(c).copy_from_slice(row);
        ws.counts[c] = 1;
        // Bounds that force an exact check next iteration.
        ws.blocks[bi].bounds[j] = Bounds {
            label: c,
            upper: f64::INFINITY,
            lower: 0.0,
        };
    }
}

fn inertia(x: &Matrix, ws: &mut Workspace) -> f64 {
    let centroids = &ws.centroids;
    let work = centroids.rows() * x.cols();
    par_sum(&mut ws.partial, x.rows(), work, |i| {
        nearest_centroid(centroids, x.row(i)).1
    })
}

/// A fitted [`KMeans`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedKMeans {
    /// The cluster centres, one row each.
    pub centroids: Matrix,
    /// Summed squared distance of the training rows to their nearest centre.
    pub inertia: f64,
    /// Lloyd iterations in the kept run.
    pub iterations: usize,
    /// Whether the kept run met the tolerance before `max_iter`.
    pub converged: bool,
    /// What each column's distances are multiplied by; none if by 1. Only
    /// models that mimir trained have them.
    scale: Vec<f64>,
}

/// A file has the tables of mimir's `cluster`. Its outputs are minus half the
/// squared distance to each centre, the largest of which is the row's
/// cluster, and their softmax.
impl Describe for FittedKMeans {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let (k, d) = self.centroids.shape();
        b.shape(format!(
            r#"{{"Features":{d},"K":{k},"Inertia":{},"Iterations":{},"Converged":{}}}"#,
            self.inertia, self.iterations, self.converged
        ));
        let mean = saved::middle(&self.centroids);
        let scale = |j: usize| self.scale.get(j).copied().unwrap_or(1.0);
        let x = b.input(d)?;
        let by = b.floats("Scale", &[1, d], (0..d).map(scale))?;
        let from = self.centroids.as_slice().iter().enumerate();
        let from = from.map(|(i, c)| (c - mean[i % d]) * scale(i % d));
        let center = b.floats("Center", &[k, d], from)?;
        let mean = b.floats("Mean", &[1, d], mean.iter().copied())?;
        let prec = b.floats("Prec", &[k, d], (0..k * d).map(|_| 1.0))?;
        b.keep("Bias", &[1, k], (0..k).map(|_| 0.0));
        let x = b.less(x, mean)?;
        let x = b.two(mim::Opcode::MUL, x, by)?;
        let y = saved::squares(b, x, center, prec, k)?;
        let half = b.number(-0.5, 2)?;
        let y = b.two(mim::Opcode::MUL, y, half)?;
        b.classes(y)
    }
}

/// Of mimir's files, `inertia` and `iterations` are 0, and columns count as
/// mimir scaled them.
impl Restore for FittedKMeans {
    fn restore(model: &Model) -> Result<Self> {
        let t = Tables::of(model, "Center")?;
        let (k, d) = (t.size("K")?, t.size("Features")?);
        if k == 0 || d == 0 {
            return Err(DAMAGED);
        }
        // A mixture has the same tables.
        if !t.text("Covariance").is_empty() {
            return Err(OTHER);
        }
        if t.floats("Prec", k * d)?.iter().any(|v| *v != 1.0)
            || t.floats("Bias", k)?.iter().any(|v| *v != 0.0)
        {
            return Err(OTHER);
        }
        let (mean, mut scale) = (t.floats("Mean", d)?, t.floats("Scale", d)?);
        let mut centroids = t.matrix("Center", k, d)?;
        for row in centroids.as_mut_slice().chunks_exact_mut(d) {
            for ((c, m), s) in row.iter_mut().zip(&mean).zip(&scale) {
                *c = if *s == 0.0 { *m } else { m + *c / s };
            }
        }
        if scale.iter().all(|s| *s == 1.0) {
            scale.clear();
        }
        Ok(Self {
            centroids,
            inertia: t.number("Inertia").unwrap_or(0.0),
            iterations: t.size("Iterations").unwrap_or(0),
            converged: t.number("Converged").is_none_or(|v| v != 0.0),
            scale,
        })
    }
}

impl FittedKMeans {
    #[inline]
    fn square(&self, row: &[f64], c: usize) -> f64 {
        let center = self.centroids.row(c);
        if self.scale.is_empty() {
            return sq_dist(row, center);
        }
        let off = row.iter().zip(center).zip(&self.scale);
        off.map(|((v, c), s)| ((v - c) * s) * ((v - c) * s)).sum()
    }

    #[inline]
    fn nearest(&self, row: &[f64]) -> usize {
        if self.scale.is_empty() {
            return nearest_centroid(&self.centroids, row).0;
        }
        let mut best = (0, f64::INFINITY);
        for c in 0..self.centroids.rows() {
            let v = self.square(row, c);
            if v < best.1 {
                best = (c, v);
            }
        }
        best.0
    }

    /// The cluster of one row. Never allocates.
    pub fn predict_one(&self, row: &[f64]) -> Result<usize> {
        check_len(self.centroids.cols(), row.len())?;
        super::check_finite(row)?;
        Ok(self.nearest(row))
    }
}

impl Predict for FittedKMeans {
    type Output = usize;

    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_predict(x, self.centroids.cols())?;
        check_len(x.rows(), out.len())?;
        let work = self.centroids.rows() * x.cols();
        par::rows(out, 1, work, |start, block| {
            for (j, o) in block.iter_mut().enumerate() {
                *o = self.nearest(x.row(start + j));
            }
        });
        Ok(())
    }
}

/// Distances from each row to every centroid (one column per cluster).
impl Transform for FittedKMeans {
    fn output_cols(&self) -> usize {
        self.centroids.rows()
    }

    fn transform_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.centroids.cols())?;
        check_out(out, x.rows(), self.centroids.rows())?;
        let k = self.centroids.rows();
        par::rows(out.as_mut_slice(), k, k * x.cols(), |start, block| {
            for (j, out_row) in block.chunks_exact_mut(k).enumerate() {
                let row = x.row(start + j);
                for (c, o) in out_row.iter_mut().enumerate() {
                    *o = self.square(row, c).sqrt();
                }
            }
        });
        Ok(())
    }
}

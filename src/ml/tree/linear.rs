//! Leaves that hold a line rather than a number (Shi, Li and Li, *Gradient
//! Boosting with Piece-Wise Linear Regression Trees*, IJCAI 2019).
//!
//! A leaf's line runs over the features that its path splits on, and is the
//! one that lowers the loss's second-order model the most. Beyond the values
//! that a leaf's bins had, a feature counts as the nearest of them, so that
//! a line never runs away.
//!
//! The lines are fitted on bins: a value counts as the mean of its bin.
//! The codes of a row are a byte each and in one place, so that fitting
//! takes less time than growing the tree.

use super::bins::Bins;
use super::group::Shared;
use super::grow::{Tree, LEAF, NO_SET};
use super::quant::TOO_LARGE;
use super::sampled::{descend, BLOCK};
use crate::error::Result;
use crate::linalg::Matrix;
use crate::ml::{par, try_vec};
use looma::prelude::*;

/// The most features of a line: those split on nearest to the leaf.
const MOST: usize = 7;
/// 1 and the features.
const D: usize = MOST + 1;

/// One feature's part in a leaf's line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Term {
    pub feature: u32,
    pub slope: f64,
    /// What is taken from a value, once it is kept within `lo..=hi`.
    pub mid: f64,
    pub lo: f64,
    pub hi: f64,
    /// What a missing value counts as.
    pub none: f64,
}

/// The lines of a tree's leaves.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Lines {
    /// Where each leaf's terms start, and the end of the last's.
    starts: Vec<u32>,
    terms: Vec<Term>,
}

impl Lines {
    fn terms(&self, l: usize) -> &[Term] {
        match (self.starts.get(l), self.starts.get(l + 1)) {
            (Some(&a), Some(&b)) => self.terms.get(a as usize..b as usize).unwrap_or(&[]),
            _ => &[],
        }
    }

    /// What leaf `l`'s line adds to its value for a raw row.
    #[inline]
    pub fn add(&self, l: usize, row: &[f64]) -> f64 {
        let mut sum = 0.0;
        for t in self.terms(l) {
            let x = row[t.feature as usize];
            let x = if x.is_nan() {
                t.none
            } else {
                x.max(t.lo).min(t.hi)
            };
            sum += t.slope * (x - t.mid);
        }
        sum
    }

    pub fn scale(&mut self, s: f64) {
        self.terms.iter_mut().for_each(|t| t.slope *= s);
    }
}

/// What fitting lines to many trees shares.
pub(super) struct Liner {
    /// Each feature's mean, which its bins' means are taken from.
    mids: Vec<f64>,
    /// Each feature's least and largest value.
    ends: Vec<[f64; 2]>,
    /// By feature, then by code: the mean of the bin's values from the
    /// feature's. A missing value is at the feature's mean.
    means: Vec<[f32; 256]>,
    /// Every row's leaf in the last tree.
    leaves: Vec<u32>,
    sums: Vec<Sums>,
}

/// A leaf's least squares: weights times products of 1 and the features,
/// and what is on the right.
#[derive(Clone, Copy)]
struct Sums {
    square: [[f64; D]; D],
    right: [f64; D],
    /// The least and largest code of each feature but the missing one.
    lo: [u8; MOST],
    hi: [u8; MOST],
}

const NONE: Sums = Sums {
    square: [[0.0; D]; D],
    right: [0.0; D],
    lo: [u8::MAX; MOST],
    hi: [0; MOST],
};

impl Sums {
    fn merge(&mut self, o: &Self) {
        for (a, b) in self.square.iter_mut().zip(&o.square) {
            for (a, b) in a.iter_mut().zip(b) {
                *a += b;
            }
        }
        for (a, b) in self.right.iter_mut().zip(&o.right) {
            *a += b;
        }
        for (a, b) in self.lo.iter_mut().zip(&o.lo) {
            *a = (*a).min(*b);
        }
        for (a, b) in self.hi.iter_mut().zip(&o.hi) {
            *a = (*a).max(*b);
        }
    }

    /// The least squares' solution with a penalty of `lambda` on the value
    /// and on each slope, for features in units of their spread: the value
    /// at the features' means, and the slopes and means.
    fn solve(&self, m: usize, lambda: f64) -> Option<([f64; D], [f64; D])> {
        let weight = self.square[0][0];
        if !(weight + lambda > 0.0) {
            return None;
        }
        let mut mean = [0.0; D];
        let mut a = [[0.0; D]; D];
        let mut b = [0.0; D];
        if weight > 0.0 {
            for i in 1..m {
                mean[i] = self.square[i][0] / weight;
            }
        }
        for i in 1..m {
            for j in 1..=i {
                a[i][j] = self.square[i][j] - self.square[i][0] * mean[j];
            }
            b[i] = -(self.right[i] - self.right[0] * mean[i]);
        }
        // Cholesky's method. A feature that does not vary, or only with
        // those before it, gets no slope.
        let mut w = [0.0; D];
        let mut used = [false; D];
        for i in 1..m {
            let own = a[i][i];
            for j in 1..i {
                let mut v = a[i][j];
                for c in 1..j {
                    v -= a[i][c] * a[j][c];
                }
                a[i][j] = if used[j] { v / a[j][j] } else { 0.0 };
            }
            let left = own - a[i][1..i].iter().map(|v| v * v).sum::<f64>();
            used[i] = left > 1e-6 * own && own > 1e-12 * self.square[i][i];
            if used[i] {
                a[i][i] = (left + own * lambda / weight).sqrt();
                let v = b[i] - (1..i).map(|c| a[i][c] * w[c]).sum::<f64>();
                w[i] = v / a[i][i];
            }
        }
        for i in (1..m).rev() {
            if used[i] {
                let v = w[i] - (i + 1..m).map(|c| a[c][i] * w[c]).sum::<f64>();
                w[i] = v / a[i][i];
            }
        }
        w[0] = -self.right[0] / (weight + lambda);
        w.iter().all(|v| v.is_finite()).then_some((w, mean))
    }
}

/// Adds the leaves' sums up across the group.
fn share(all: &mut [Sums], shared: Shared<'_>) -> Result<()> {
    let mut flat = try_vec(all.len(), [0.0; D * D + D])?;
    let mut ends = try_vec(all.len(), [0.0; 2 * MOST])?;
    for ((s, flat), ends) in all.iter().zip(&mut flat).zip(&mut ends) {
        let from = s.square.as_flattened().iter().chain(&s.right);
        flat.iter_mut().zip(from).for_each(|(o, v)| *o = *v);
        // The largest of what is negated is the least.
        let lo = s.lo.iter().map(|&c| -f64::from(c));
        let hi = s.hi.iter().map(|&c| f64::from(c));
        ends.iter_mut().zip(lo.chain(hi)).for_each(|(o, v)| *o = v);
    }
    shared.sum(flat.as_flattened_mut())?;
    shared.most(ends.as_flattened_mut())?;
    for ((s, flat), ends) in all.iter_mut().zip(&flat).zip(&ends) {
        let to = s.square.as_flattened_mut().iter_mut().chain(&mut s.right);
        to.zip(flat).for_each(|(o, v)| *o = *v);
        let (lo, hi) = ends.split_at(MOST);
        s.lo.iter_mut().zip(lo).for_each(|(o, v)| *o = -v as u8);
        s.hi.iter_mut().zip(hi).for_each(|(o, v)| *o = *v as u8);
    }
    Ok(())
}

/// The features each leaf's path splits on, nearest to the leaf first.
fn paths(t: &Tree) -> Vec<([u32; MOST], usize)> {
    let mut up = vec![None; t.nodes.len()];
    let mut out = vec![([0; MOST], 0); t.values.len()];
    for (i, n) in t.nodes.iter().enumerate() {
        // Children come after their parent.
        if n.feature != LEAF {
            up[n.left as usize] = Some(i);
            up[n.right as usize] = Some(i);
            continue;
        }
        let (path, len) = &mut out[n.left as usize];
        let mut p = up[i];
        while let Some(at) = p {
            let n = &t.nodes[at];
            if *len < MOST && n.set == NO_SET && !path[..*len].contains(&n.feature) {
                path[*len] = n.feature;
                *len += 1;
            }
            p = up[at];
        }
    }
    out
}

impl Liner {
    pub fn new(x: &Matrix, bins: &Bins, shared: Shared<'_>) -> Result<Self> {
        let (n, d) = (bins.n, bins.d);
        let cells = d.checked_mul(256).ok_or(TOO_LARGE)?;
        // Each feature's middle cut, which sums are taken from first.
        let near: Vec<f64> = (bins.cuts.iter())
            .map(|c| c.get(c.len() / 2).copied().unwrap_or(0.0))
            .collect();
        let blocks = par::block_count(n, 2 * cells);
        let mut sums = try_vec(blocks, Vec::new())?;
        for s in &mut sums {
            *s = try_vec(cells, [0.0f64; 2])?;
        }
        par::blocks(&mut sums, n, 4 * d, |rows, sums| {
            for i in rows {
                let codes = &bins.codes[i * d..(i + 1) * d];
                let (sums, _) = sums.as_chunks_mut::<256>();
                for (((s, &c), &v), near) in sums.iter_mut().zip(codes).zip(x.row(i)).zip(&near) {
                    let s = &mut s[usize::from(c)];
                    if !v.is_nan() {
                        s[0] += 1.0;
                        s[1] += v - near;
                    }
                }
            }
        });
        let (all, rest) = sums.split_at_mut(1);
        for r in rest.iter() {
            for (a, b) in all[0].iter_mut().zip(r) {
                *a = [a[0] + b[0], a[1] + b[1]];
            }
        }
        shared.sum(all[0].as_flattened_mut())?;
        let mut parts = try_vec(par::block_count(n, 2 * d), Vec::new())?;
        for p in &mut parts {
            *p = try_vec(d, [f64::INFINITY, f64::NEG_INFINITY])?;
        }
        par::blocks(&mut parts, n, d, |rows, ends| {
            for i in rows {
                for (e, &v) in ends.iter_mut().zip(x.row(i)) {
                    // A missing value is neither.
                    *e = [e[0].min(v), e[1].max(v)];
                }
            }
        });
        let ends = parts.into_iter().reduce(|mut a, b| {
            for (a, b) in a.iter_mut().zip(&b) {
                *a = [a[0].min(b[0]), a[1].max(b[1])];
            }
            a
        });
        let mut ends = ends.unwrap_or_default();
        // The largest of what is negated is the least.
        ends.iter_mut().for_each(|e| e[0] = -e[0]);
        shared.most(ends.as_flattened_mut())?;
        ends.iter_mut().for_each(|e| e[0] = -e[0]);
        let mut mids = try_vec(d, 0.0)?;
        let mut means = try_vec(d, [0.0f32; 256])?;
        for (((s, near), mid), means) in (all[0].as_chunks::<256>().0.iter().zip(&near))
            .zip(&mut mids)
            .zip(&mut means)
        {
            let (n, sum) = s.iter().fold((0.0, 0.0), |a, s| (a.0 + s[0], a.1 + s[1]));
            let mean = if n > 0.0 { sum / n } else { 0.0 };
            *mid = near + mean;
            for (m, s) in means.iter_mut().zip(s) {
                if s[0] > 0.0 {
                    *m = (s[1] / s[0] - mean) as f32;
                }
            }
        }
        Ok(Self {
            mids,
            ends,
            means,
            leaves: try_vec(n, 0u32)?,
            sums: Vec::new(),
        })
    }

    /// Gives the leaves of `t`, a tree of one output, their lines, for the
    /// Hessian and gradient that `stat` gives of each row. A line that may
    /// be further than `cap` from 0 is made smaller, if `cap` is not 0.
    pub fn fit(
        &mut self,
        t: &mut Tree,
        bins: &Bins,
        lambda: f64,
        cap: f64,
        shared: Shared<'_>,
        stat: impl Fn(usize) -> [f32; 2] + Sync,
    ) -> Result<()> {
        let paths = paths(t);
        let count = paths.len();
        let blocks = self.leaves.len().div_ceil(BLOCK).max(1);
        // Sums of some blocks at a time, the same whatever the cores.
        let parts = blocks.min(32);
        let per = blocks.div_ceil(parts) * BLOCK;
        self.sums.clear();
        let len = parts * count;
        self.sums.try_reserve(len).map_err(|_| TOO_LARGE)?;
        self.sums.resize(len, NONE);
        let (tree, means, d) = (&*t, &self.means[..], bins.d);
        self.leaves
            .par_chunks_mut(per)
            .zip(self.sums.par_chunks_mut(count))
            .enumerate()
            .for_each(|(p, (leaves, sums))| {
                super::simd::wide(
                    #[inline(always)]
                    || {
                        for (b, leaves) in leaves.chunks_mut(BLOCK).enumerate() {
                            let first = p * per + b * BLOCK;
                            find(tree, bins, first, leaves);
                            let codes = &bins.codes[first * d..];
                            for (j, (&l, codes)) in
                                leaves.iter().zip(codes.chunks_exact(d)).enumerate()
                            {
                                let (path, m) = &paths[l as usize];
                                let s = &mut sums[l as usize];
                                let mut z = [0.0f64; D];
                                z[0] = 1.0;
                                for (q, &f) in path[..*m].iter().enumerate() {
                                    let c = codes[f as usize];
                                    z[q + 1] = f64::from(means[f as usize][usize::from(c)]);
                                    if usize::from(c) != bins.miss_code(f as usize) {
                                        s.lo[q] = s.lo[q].min(c);
                                        s.hi[q] = s.hi[q].max(c);
                                    }
                                }
                                let [h, g] = stat(first + j).map(f64::from);
                                for (row, &a) in s.square[..=*m].iter_mut().zip(&z) {
                                    let ha = h * a;
                                    for (o, b) in row.iter_mut().zip(&z) {
                                        *o += ha * b;
                                    }
                                }
                                for (o, z) in s.right.iter_mut().zip(&z) {
                                    *o += g * z;
                                }
                            }
                        }
                    },
                );
            });
        let (all, rest) = self.sums.split_at_mut(count);
        for r in rest.chunks_exact(count) {
            for (a, b) in all.iter_mut().zip(r) {
                a.merge(b);
            }
        }
        if shared.on() {
            share(all, shared)?;
        }
        let mut lines = Lines {
            starts: Vec::with_capacity(count + 1),
            terms: Vec::with_capacity(count * MOST.min(4)),
        };
        lines.starts.push(0);
        for (l, ((path, m), s)) in paths.iter().zip(all).enumerate() {
            if let Some((w, mean)) = s.solve(m + 1, lambda) {
                // The furthest from 0 that the line may be in the leaf's bins.
                let mut far = w[0].abs();
                for (q, &f) in path[..*m].iter().enumerate() {
                    let of = |c: u8| f64::from(self.means[f as usize][usize::from(c)]);
                    let side = |c: u8| (of(c) - mean[q + 1]).abs();
                    far += w[q + 1].abs() * side(s.lo[q]).max(side(s.hi[q]));
                }
                let less = if cap > 0.0 && far > cap {
                    cap / far
                } else {
                    1.0
                };
                t.values[l] = w[0] * less;
                for (q, &f) in path[..*m].iter().enumerate() {
                    let slope = w[q + 1] * less;
                    if slope == 0.0 {
                        continue;
                    }
                    let f_ = f as usize;
                    let (mid, cuts, ends) = (self.mids[f_], &bins.cuts[f_], self.ends[f_]);
                    let (lo, hi) = (usize::from(s.lo[q]), usize::from(s.hi[q]));
                    lines.terms.push(Term {
                        feature: f,
                        slope,
                        mid: mid + mean[q + 1],
                        lo: lo.checked_sub(1).map_or(ends[0], |c| cuts[c]),
                        hi: cuts.get(hi).copied().unwrap_or(ends[1]),
                        none: mid,
                    });
                }
            }
            lines.starts.push(lines.terms.len() as u32);
        }
        t.lines = Some(lines);
        Ok(())
    }

    /// Hands every run of `run` rows its first number, its part of
    /// `scores` (`width` values a run) and what the last tree fitted, now
    /// maybe scaled, says of each.
    pub fn add_to<T: Send>(
        &self,
        t: &Tree,
        bins: &Bins,
        scores: &mut [T],
        width: usize,
        run: usize,
        add: impl Fn(&mut [T], usize, f64) + Sync,
    ) {
        let Some(lines) = &t.lines else { return };
        // Terms with the bins' means from the leaf's.
        let shift: Vec<f32> = (lines.terms.iter())
            .map(|t| (t.mid - self.mids[t.feature as usize]) as f32)
            .collect();
        let (d, n) = (bins.d, bins.n);
        par::rows(scores, width, 32 * run, |first, block| {
            for (r, s) in block.chunks_exact_mut(width).enumerate() {
                let at = (first + r) * run;
                for i in at..(at + run).min(n) {
                    let l = self.leaves[i] as usize;
                    let codes = &bins.codes[i * d..(i + 1) * d];
                    let mut v = t.values[l];
                    let start = lines.starts[l] as usize;
                    for (t, shift) in lines.terms(l).iter().zip(&shift[start..]) {
                        let f = t.feature as usize;
                        let z = self.means[f][usize::from(codes[f])] - shift;
                        v += t.slope * f64::from(z);
                    }
                    add(s, i - at, v);
                }
            }
        });
    }
}

/// The leaves rows `first..` end at.
#[inline(always)]
fn find(t: &Tree, bins: &Bins, first: usize, leaves: &mut [u32]) {
    if t.nodes.len() <= 256 {
        let mut ids = [0u8; BLOCK];
        let ids = &mut ids[..leaves.len()];
        descend(t, bins, first, ids);
        for (l, &id) in leaves.iter_mut().zip(&*ids) {
            *l = t.nodes[usize::from(id)].left;
        }
    } else {
        for (j, l) in leaves.iter_mut().enumerate() {
            *l = t.leaf_binned(bins, first + j) as u32;
        }
    }
}

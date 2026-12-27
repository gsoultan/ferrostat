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

    /// Adds `more` to every leaf's terms.
    fn and(&self, more: &[Term]) -> Self {
        let mut out = Self {
            starts: Vec::with_capacity(self.starts.len()),
            terms: Vec::with_capacity(self.terms.len() + self.starts.len() * more.len()),
        };
        out.starts.push(0);
        for l in 0..self.starts.len() - 1 {
            out.terms.extend_from_slice(self.terms(l));
            out.terms.extend_from_slice(more);
            out.starts.push(out.terms.len() as u32);
        }
        out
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
    /// Trees fitted.
    trees: usize,
}

fn knob(name: &str, or: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(or)
}

/// A leaf's least squares: weights times products of 1 and the features,
/// and what is on the right.
#[derive(Clone, Copy)]
struct Sums {
    square: [[f64; D]; D],
    right: [f64; D],
    /// Over all rows, the weights and what is on the right of 1; over those
    /// that the slopes are fitted on, the squares of what is on the right
    /// by weight, and how many there are.
    all: [f64; 4],
    /// The least and largest code of each feature but the missing one.
    lo: [u8; D],
    hi: [u8; D],
}

const NONE: Sums = Sums {
    square: [[0.0; D]; D],
    right: [0.0; D],
    all: [0.0; 4],
    lo: [u8::MAX; D],
    hi: [0; D],
};

/// Rows that are fitted on, or not, together.
const RUN: usize = 64;

/// Where a leaf's row finds its numbers: for each feature of the leaf's
/// path its column, and its means' place; past the last, a column that all
/// tables have and means that are 0. The last lane is for 1.
#[derive(Clone, Copy)]
struct Route {
    column: [u32; D],
    means: [u32; D],
}

impl Route {
    fn new((path, len): &([u32; MOST], usize), d: usize) -> Self {
        let mut out = Self {
            column: [0; D],
            means: [d as u32; D],
        };
        for (q, &f) in path[..*len].iter().enumerate() {
            (out.column[q], out.means[q]) = (f, f);
        }
        out
    }

    /// A row's codes of the path's features, and their means.
    #[inline(always)]
    fn read(&self, codes: &[u8], means: &[[f32; 256]]) -> ([u8; D], [f32; D]) {
        let (mut c, mut z) = ([0u8; D], [0.0f32; D]);
        for q in 0..MOST {
            c[q] = codes[self.column[q] as usize];
            z[q] = means[self.means[q] as usize][usize::from(c[q])];
        }
        (c, z)
    }
}

impl Sums {
    /// Adds a row of features `z` and Hessian and gradient `h` and `g`.
    #[inline(always)]
    fn add(&mut self, fma: bool, z: [f32; D], [h, g]: [f32; 2]) {
        let mut one = [1.0f64; D];
        for q in 1..D {
            one[q] = f64::from(z[q - 1]);
        }
        let (h, g) = (f64::from(h), f64::from(g));
        for (row, &a) in self.square.iter_mut().zip(&one) {
            let ha = h * a;
            for (o, &b) in row.iter_mut().zip(&one) {
                *o = if fma { ha.mul_add(b, *o) } else { ha * b + *o };
            }
        }
        for (o, &z) in self.right.iter_mut().zip(&one) {
            *o = if fma { g.mul_add(z, *o) } else { g * z + *o };
        }
        self.all[2] += g * g / h;
        self.all[3] += 1.0;
    }

    fn merge(&mut self, o: &Self) {
        for (a, b) in self.square.iter_mut().zip(&o.square) {
            for (a, b) in a.iter_mut().zip(b) {
                *a += b;
            }
        }
        for (a, b) in self.right.iter_mut().zip(&o.right) {
            *a += b;
        }
        for (a, b) in self.all.iter_mut().zip(&o.all) {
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
        // What the slopes take off the squares, next to what as many would
        // of nothing but noise: that share of them goes (James and Stein).
        let gain: f64 = (1..m)
            .map(|i| w[i] * -(self.right[i] - self.right[0] * mean[i]))
            .sum();
        let count = used.iter().filter(|u| **u).count() as f64;
        let [h, g, squares, rows] = self.all;
        let left = squares - self.right[0] * self.right[0] / weight - gain;
        let noise = left.max(0.0) / (rows - count - 1.0).max(1.0);
        let js = knob("JS", 0.85);
        let keep = if gain > 0.0 {
            (1.0 - js * count * noise / gain).max(0.0)
        } else {
            0.0
        };
        w[1..].iter_mut().for_each(|w| *w *= keep);
        w[0] = -g / (h + lambda);
        w.iter().all(|v| v.is_finite()).then_some((w, mean))
    }
}

/// Adds the leaves' sums up across the group.
fn share(all: &mut [Sums], shared: Shared<'_>) -> Result<()> {
    let mut flat = try_vec(all.len(), [0.0; D * D + D + 4])?;
    let mut ends = try_vec(all.len(), [0.0; 2 * D])?;
    for ((s, flat), ends) in all.iter().zip(&mut flat).zip(&mut ends) {
        let from = s.square.as_flattened().iter().chain(&s.right).chain(&s.all);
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
        to.chain(&mut s.all).zip(flat).for_each(|(o, v)| *o = *v);
        let (lo, hi) = ends.split_at(D);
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
        let mut means = try_vec(d + 1, [0.0f32; 256])?;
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
            trees: 0,
        })
    }

    /// The line over all features that fits all rows.
    pub fn whole(
        &self,
        bins: &Bins,
        lambda: f64,
        stat: impl Fn(usize) -> [f32; 2] + Sync,
        score: impl Fn(f64) -> (f64, f64),
    ) -> Result<(f64, Vec<Term>)> {
        let (n, d) = (bins.n, bins.d);
        let m = d + 2;
        const B: usize = 1024;
        let mut parts = try_vec(par::block_count(n, 2 * m * m), Vec::new())?;
        for p in &mut parts {
            *p = try_vec(m * m + 512 * d, 0.0f64)?;
        }
        // Columns: 1, the features, and what is on the right, each by the
        // Hessian's root.
        par::blocks(&mut parts, n, m * m / 16, |rows, gram| {
            let mut z = vec![0.0f32; m * B];
            let mut at = rows.start;
            while at < rows.end {
                let len = B.min(rows.end - at);
                let mut root = [0.0f32; B];
                for j in 0..len {
                    let [h, g] = stat(at + j);
                    root[j] = h.sqrt();
                    z[j] = root[j];
                    z[(m - 1) * B + j] = -g / root[j];
                }
                for f in 0..d {
                    let (col, means) = (&bins.column(f)[at..at + len], &self.means[f]);
                    for ((z, &c), r) in z[(f + 1) * B..].iter_mut().zip(col).zip(&root) {
                        *z = means[usize::from(c)] * r;
                    }
                    let bin = &mut gram[m * m + 512 * f..][..512];
                    for (j, &c) in col.iter().enumerate() {
                        bin[2 * usize::from(c)] += f64::from(root[j] * root[j]);
                        bin[2 * usize::from(c) + 1] += f64::from(z[(m - 1) * B + j] * root[j]);
                    }
                }
                super::simd::fused(
                    #[inline(always)]
                    |fma| {
                        for i in 0..m {
                            for j in 0..=i {
                                let (a, b) = (&z[i * B..][..len], &z[j * B..][..len]);
                                let mut sum = [0.0f32; 32];
                                let (a, ar) = a.as_chunks::<32>();
                                let (b, br) = b.as_chunks::<32>();
                                for (a, b) in a.iter().zip(b) {
                                    for q in 0..32 {
                                        sum[q] = if fma {
                                            a[q].mul_add(b[q], sum[q])
                                        } else {
                                            sum[q] + a[q] * b[q]
                                        };
                                    }
                                }
                                let rest: f32 = ar.iter().zip(br).map(|(a, b)| a * b).sum();
                                gram[i * m + j] += f64::from(sum.iter().sum::<f32>() + rest);
                            }
                        }
                    },
                );
                at += len;
            }
        });
        let (a, rest) = parts.split_at_mut(1);
        let a = &mut a[0];
        for r in rest.iter() {
            a.iter_mut().zip(r).for_each(|(a, b)| *a += b);
        }
        let rows = n as f64;
        let weight = a[0];
        let full = a.clone();
        // Backward: features whose slope may be noise go, then again.
        let mut on = vec![true; d + 1];
        // Where the targets jump along a feature, trees do better without a
        // line, which they would have to undo between the jumps.
        for f in 0..d {
            let bins = full[m * m + 512 * f..][..512].as_chunks::<2>().0;
            // The noise in what a bin tells: what varies within bins.
            let told: f64 = (bins.iter().filter(|b| b[0] > 0.0))
                .map(|b| b[1] * b[1] / b[0])
                .sum();
            let noise = (full[m * m - 1] - told).max(0.0) / rows;
            // Weight, place and score of every bin, and its score's variance.
            let points = (bins.iter().zip(&self.means[f]))
                .filter(|(b, _)| b[0] > 0.0)
                .map(|(b, &z)| {
                    let (v, by) = score(b[1] / b[0]);
                    (b[0], f64::from(z), v, by * by * noise / b[0])
                });
            let mut s = [0.0; 5];
            for (h, z, v, _) in points.clone() {
                for (s, v) in s.iter_mut().zip([h, h * z, h * v, h * z * z, h * z * v]) {
                    *s += v;
                }
            }
            let slope = (s[4] - s[1] * s[2] / s[0]) / (s[3] - s[1] * s[1] / s[0]).max(1e-300);
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut squares, mut bent, mut chance, mut steps) = (0.0, 0.0, 0.0, 0.0);
            let mut last: Option<(f64, f64, f64)> = None;
            for (_, z, v, var) in points {
                (lo, hi) = (f64::min(lo, v), f64::max(hi, v));
                if let Some((z0, v0, var0)) = last {
                    squares += (v - v0).powi(2);
                    bent += (v - v0 - slope * (z - z0)).powi(2);
                    chance += var + var0;
                    steps += 1.0;
                }
                last = Some((z, v, var));
            }
            let (squares, bent) = (squares - chance, bent - chance);
            on[f + 1] =
                squares * steps < 8.0 * (hi - lo).powi(2) || bent < (0.5 * squares).max(chance);
        }
        let mut w = vec![0.0; d + 1];
        for _ in 0..3 {
            let mut l = full.clone();
            for i in 1..=d {
                l[i * m + i] += lambda * full[i * m + i] / weight + 1e-9 * full[i * m + i];
            }
            // Cholesky, with the inverse's diagonal.
            let idx: Vec<usize> = (0..=d)
                .filter(|&i| on[i] && full[i * m + i] > 0.0)
                .collect();
            let k = idx.len();
            let mut c = vec![0.0; k * k];
            for i in 0..k {
                for j in 0..=i {
                    let mut v = l[idx[i] * m + idx[j]];
                    for q in 0..j {
                        v -= c[i * k + q] * c[j * k + q];
                    }
                    c[i * k + j] = if i == j {
                        v.max(1e-300).sqrt()
                    } else {
                        v / c[j * k + j]
                    };
                }
            }
            let b = |i: usize| full[(m - 1) * m + idx[i]];
            let mut inv = vec![0.0; k * k];
            for e in 0..k {
                for i in e..k {
                    let mut v = if i == e { 1.0 } else { 0.0 };
                    for q in e..i {
                        v -= c[i * k + q] * inv[q * k + e];
                    }
                    inv[i * k + e] = v / c[i * k + i];
                }
            }
            let y: Vec<f64> = (0..k)
                .map(|i| (0..=i).map(|q| inv[i * k + q] * b(q)).sum())
                .collect();
            let gain: f64 = y.iter().map(|v| v * v).sum();
            let noise = (full[m * m - 1] - gain) / (rows - k as f64).max(1.0);
            w.fill(0.0);
            let mut gone = false;
            for e in 0..k {
                let v: f64 = (e..k).map(|i| inv[i * k + e] * y[i]).sum();
                let var: f64 = (e..k).map(|i| inv[i * k + e] * inv[i * k + e]).sum::<f64>() * noise;
                w[idx[e]] = v;
                if idx[e] > 0 && v * v < knob("WT", 9.0) * var {
                    on[idx[e]] = false;
                    gone = true;
                }
            }
            if !gone {
                break;
            }
        }
        let mut terms = Vec::new();
        for f in 0..d {
            if on[f + 1] && w[f + 1] != 0.0 {
                terms.push(Term {
                    feature: f as u32,
                    slope: w[f + 1] * knob("WS", 1.0),
                    mid: self.mids[f],
                    lo: self.ends[f][0],
                    hi: self.ends[f][1],
                    none: self.mids[f],
                });
            }
        }
        if knob("WT", 9.0) < 0.0 {
            return Ok((0.0, Vec::new()));
        }
        Ok((w[0], terms))
    }

    /// Adds a line over all rows to the scores.
    pub fn add_whole<T: Send>(
        &self,
        (value, terms): &(f64, Vec<Term>),
        bins: &Bins,
        scores: &mut [T],
        width: usize,
        run: usize,
        add: impl Fn(&mut [T], usize, f64) + Sync,
    ) {
        let (d, n) = (bins.d, bins.n);
        par::rows(scores, width, 32 * run, |first, block| {
            for (r, s) in block.chunks_exact_mut(width).enumerate() {
                let at = (first + r) * run;
                for i in at..(at + run).min(n) {
                    let codes = &bins.codes[i * d..(i + 1) * d];
                    let mut v = *value;
                    for t in terms {
                        let f = t.feature as usize;
                        v += t.slope * f64::from(self.means[f][usize::from(codes[f])]);
                    }
                    add(s, i - at, v);
                }
            }
        });
    }

    /// Makes `t` add the line over all rows too.
    pub fn fold(t: &mut Tree, (value, terms): &(f64, Vec<Term>)) {
        t.values.iter_mut().for_each(|v| *v += value);
        t.lines = t.lines.as_ref().map(|l| l.and(terms));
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
        let routes: Vec<Route> = paths.iter().map(|p| Route::new(p, d)).collect();
        self.trees += 1;
        let (every, turn) = (knob("FIT", 1.0) as usize, self.trees);
        let missing = bins.kinds.missing.iter().any(|&m| m);
        self.leaves
            .par_chunks_mut(per)
            .zip(self.sums.par_chunks_mut(count))
            .enumerate()
            .for_each(|(p, (leaves, sums))| {
                super::simd::fused(
                    #[inline(always)]
                    |fma| {
                        for (b, leaves) in leaves.chunks_mut(BLOCK).enumerate() {
                            let first = p * per + b * BLOCK;
                            find(tree, bins, first, leaves);
                            for (r, leaves) in leaves.chunks(RUN).enumerate() {
                                let first = first + r * RUN;
                                for (j, &l) in leaves.iter().enumerate() {
                                    let [h, g] = stat(first + j);
                                    let all = &mut sums[l as usize].all;
                                    all[0] += f64::from(h);
                                    all[1] += f64::from(g);
                                }
                                if (first / RUN + turn) % every != 0 {
                                    continue;
                                }
                                let codes = &bins.codes[first * d..];
                                for (j, (&l, codes)) in
                                    leaves.iter().zip(codes.chunks_exact(d)).enumerate()
                                {
                                    let s = &mut sums[l as usize];
                                    let (c, z) = routes[l as usize].read(codes, means);
                                    if missing {
                                        let path = &paths[l as usize];
                                        for (q, &f) in path.0[..path.1].iter().enumerate() {
                                            if usize::from(c[q]) != bins.miss_code(f as usize) {
                                                s.lo[q] = s.lo[q].min(c[q]);
                                                s.hi[q] = s.hi[q].max(c[q]);
                                            }
                                        }
                                    } else {
                                        for q in 0..D {
                                            s.lo[q] = s.lo[q].min(c[q]);
                                        }
                                        for q in 0..D {
                                            s.hi[q] = s.hi[q].max(c[q]);
                                        }
                                    }
                                    s.add(fma, z, stat(first + j));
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
        let (d, n) = (bins.d, bins.n);
        // Each leaf's line over the bins' means, and its value where those
        // are 0.
        let leaf = |l: usize| {
            let (mut slopes, mut start) = ([0.0f32; D], t.values[l]);
            let mut route = Route::new(&([0; MOST], 0), d);
            for (q, t) in lines.terms(l).iter().enumerate().take(MOST) {
                (route.column[q], route.means[q]) = (t.feature, t.feature);
                slopes[q] = t.slope as f32;
                start -= t.slope * (t.mid - self.mids[t.feature as usize]);
            }
            (route, slopes, start)
        };
        let all: Vec<_> = (0..t.values.len()).map(leaf).collect();
        par::rows(scores, width, 32 * run, |first, block| {
            super::simd::wide(
                #[inline(always)]
                || {
                    for (r, s) in block.chunks_exact_mut(width).enumerate() {
                        let at = (first + r) * run;
                        let to = (at + run).min(n);
                        let codes = bins.codes[at * d..to * d].chunks_exact(d);
                        for (j, (&l, codes)) in self.leaves[at..to].iter().zip(codes).enumerate() {
                            let (route, slopes, start) = &all[l as usize];
                            let (_, z) = route.read(codes, &self.means);
                            let mut part = [0.0f32; D / 2];
                            for q in 0..D / 2 {
                                part[q] = slopes[q] * z[q] + slopes[q + D / 2] * z[q + D / 2];
                            }
                            let v = (part[0] + part[2]) + (part[1] + part[3]);
                            add(s, j, start + f64::from(v));
                        }
                    }
                },
            );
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

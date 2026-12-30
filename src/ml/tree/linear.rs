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
use crate::engine::LeafSums;
use crate::error::Result;
use crate::linalg::Matrix;
use crate::ml::{par, try_vec};
use looma::prelude::*;

/// The most features of a line: those split on nearest to the leaf.
const MOST: usize = 7;
/// 1 and the features.
const D: usize = MOST + 1;
/// How much of what a leaf's slopes would find in noise is taken off them.
const SHRINK: f64 = 0.85;
/// The most features of the line over all rows.
const WIDEST: usize = 64;

/// Bins that a leaf spans at least along a feature it has a slope for, if
/// lines are of an answer's logarithm. Within a bin, trees say what training
/// never sees; a steep line over few bins makes that differ much, and tree
/// after tree it adds up to a wild answer.
const FEW: u8 = 8;
/// How far outside the middle 98% of a feature's values, as a share of how far
/// these are apart, a value still counts as what it is. A few values far out
/// would turn a line towards them and make it wild at those between.
const FAR: f64 = 2.0;
/// The most steps that a feature's line is tried against.
const STEPS: usize = 32;
/// Differences between a feature's values, as a share of how far all are apart
/// and of the values themselves, that are rounding: the sine of half a turn is
/// 1e-16 rather than 0. A line that told such values apart would be of a slope
/// of 1e16, and what is left of it anywhere else a wild answer.
const ROUND: [f64; 2] = [1e-9, 1e-12];
/// What the features before it leave of a feature's variance, at least, for
/// them not to say the same.
const OWN: f64 = 1e-6;
/// Rows taken together when the line over all rows is fitted.
const CHUNK: usize = 1024;

/// A line over all rows: its value at the features' means, its terms, and
/// what each takes off the loss, as a split's gain.
#[derive(Debug, Clone, Default)]
pub(super) struct Whole {
    value: f64,
    terms: Vec<Term>,
    gains: Vec<f64>,
}

impl Whole {
    pub fn is_flat(&self) -> bool {
        self.terms.is_empty()
    }

    /// Makes the line `by` times as long.
    pub fn scale(&mut self, by: f64) {
        self.value *= by;
        self.terms.iter_mut().for_each(|t| t.slope *= by);
        self.gains.iter_mut().for_each(|g| *g *= by);
    }

    /// Each feature's part in the line, and what it gains.
    pub fn gains(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        (self.terms.iter().zip(&self.gains)).map(|(t, &g)| (t.feature as usize, g))
    }
}

/// One feature's part in a leaf's line.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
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
    pub fn new(starts: Vec<u32>, terms: Vec<Term>) -> Self {
        Self { starts, terms }
    }

    pub fn terms(&self, l: usize) -> &[Term] {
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

    /// Room for the terms of `leaves`, which are pushed leaf by leaf.
    fn empty(leaves: usize) -> Self {
        let mut starts = Vec::with_capacity(leaves + 1);
        starts.push(0);
        Self {
            starts,
            terms: Vec::with_capacity(leaves * MOST.min(4)),
        }
    }

    /// No terms for each of `leaves`.
    fn none(leaves: usize) -> Self {
        Self {
            starts: vec![0; leaves + 1],
            terms: Vec::new(),
        }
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
pub(super) struct Liner<'a> {
    at: Values<'a>,
    /// Each feature's least and largest value.
    ends: Vec<[f64; 2]>,
    /// The variance of each that is but rounding.
    least: Vec<f64>,
    /// Every row's leaf in the last tree, if it has at most 256, and if it
    /// has more.
    leaves: Vec<u8>,
    many: Vec<u32>,
    sums: Vec<Sums>,
    /// Whether scores are logarithms of answers.
    logs: bool,
}

/// What lines take the features' values for.
struct Values<'a> {
    /// The values themselves.
    x: &'a Matrix,
    /// Each feature's mean, which its bins' means are taken from.
    mids: Vec<f64>,
    /// By feature, then by code: the mean of the bin's values from the
    /// feature's. A missing value is at the feature's mean.
    means: Vec<[f32; 256]>,
    /// By feature, whether the rows of each of its bins are too far apart to
    /// count as one value: what trees say of these rows would drift from what
    /// training sees of them, so they count as what they are.
    wide: Vec<[bool; 256]>,
    /// The first and last of the codes around the middle one that aren't wide.
    close: Vec<[u8; 2]>,
    /// The least and most that a value of each feature counts as.
    caps: Vec<[f64; 2]>,
    /// By feature, whether each bin is of one value.
    exact: Vec<bool>,
}

/// A leaf's least squares: weights times products of 1 and the features,
/// and what is on the right.
#[derive(Clone, Copy)]
pub(super) struct Sums {
    square: [[f64; D]; D],
    right: [f64; D],
    /// Over all rows, the weights and what is on the right of 1; over those
    /// that the slopes are fitted on, the squares of what is on the right
    /// by weight, and how many there are.
    all: [f64; 4],
    /// The least and largest code of each feature but the missing one.
    lo: [u8; D],
    hi: [u8; D],
    /// How far off the sums are: that of the products of two columns by as
    /// much as the product of theirs.
    off: [f64; D],
}

const NONE: Sums = Sums {
    square: [[0.0; D]; D],
    right: [0.0; D],
    all: [0.0; 4],
    lo: [u8::MAX; D],
    hi: [0; D],
    off: [0.0; D],
};

/// A leaf's line: its value at the features' means over the leaf and its
/// slopes, and those means.
type Solution = ([f64; D], [f64; D]);

/// A leaf's number.
trait Id: Copy + Send + Sync {
    fn of(l: u32) -> Self;
    fn at(self) -> usize;
}

impl Id for u8 {
    fn of(l: u32) -> Self {
        l as u8
    }
    #[inline(always)]
    fn at(self) -> usize {
        self.into()
    }
}

impl Id for u32 {
    fn of(l: u32) -> Self {
        l
    }
    #[inline(always)]
    fn at(self) -> usize {
        self as usize
    }
}

/// The rows of a block, leaf by leaf.
struct Sorted {
    order: [u16; BLOCK],
    /// Where each leaf's rows end.
    ends: Vec<u16>,
}

impl Sorted {
    fn new() -> Self {
        Self {
            order: [0; BLOCK],
            ends: Vec::new(),
        }
    }

    /// Sorts rows by their `leaves`, of which there are `count`, by counting.
    fn sort<L: Id>(&mut self, leaves: &[L], count: usize) {
        self.ends.clear();
        self.ends.resize(count + 1, 0);
        for l in leaves {
            self.ends[l.at() + 1] += 1;
        }
        let mut sum = 0;
        for e in &mut self.ends {
            sum += *e;
            *e = sum;
        }
        for (j, l) in leaves.iter().enumerate() {
            let at = &mut self.ends[l.at()];
            self.order[usize::from(*at)] = j as u16;
            *at += 1;
        }
    }

    /// Calls `f` with each leaf and at most [`SIDE`] of its rows at a time.
    #[inline(always)]
    fn each(&self, mut f: impl FnMut(usize, &[u16])) {
        let mut from = 0;
        for (l, &to) in self.ends.iter().enumerate() {
            for rows in self.order[from..usize::from(to)].chunks(SIDE) {
                f(l, rows);
            }
            from = usize::from(to);
        }
    }
}

/// Rows of a leaf that are added up together.
const SIDE: usize = 256;

/// Vectors' width in the sums.
const WIDE: usize = 16;

/// Numbers of some rows of a leaf, by column.
type Column = [f32; SIDE];

/// The sum of the products of `a` and `b`.
#[inline(always)]
fn dot(fma: bool, a: &[[f32; WIDE]], b: &[[f32; WIDE]]) -> f64 {
    let mut sum = [0.0f32; WIDE];
    for (a, b) in a.iter().zip(b) {
        for q in 0..WIDE {
            sum[q] = if fma {
                a[q].mul_add(b[q], sum[q])
            } else {
                a[q] * b[q] + sum[q]
            };
        }
    }
    f64::from(sum.iter().sum::<f32>())
}

/// What all rows are added up with.
struct Fit<'a> {
    tree: &'a Tree,
    bins: &'a Bins,
    at: &'a Values<'a>,
    paths: &'a [([u32; MOST], usize)],
}

impl Fit<'_> {
    /// Finds every row's leaf and adds the rows up by leaf, `per` rows to a
    /// part of the sums.
    fn rows<L: Id>(
        &self,
        leaves: &mut [L],
        per: usize,
        sums: &mut [Sums],
        stat: impl Fn(usize) -> [f32; 2] + Sync,
    ) -> Result<()> {
        let count = self.paths.len();
        leaves
            .par_chunks_mut(per)
            .zip(sums.par_chunks_mut(count))
            .enumerate()
            .try_for_each(|(p, (leaves, sums))| -> Result<()> {
                let mut sorted = Sorted::new();
                for (b, leaves) in leaves.chunks_mut(BLOCK).enumerate() {
                    let first = p * per + b * BLOCK;
                    find(self.tree, self.bins, first, leaves);
                    sorted.sort(leaves, count);
                    sorted.each(|l, rows| {
                        super::simd::fused(
                            #[inline(always)]
                            |fma| self.add(fma, &self.paths[l], first, rows, &mut sums[l], &stat),
                        );
                    });
                }
                Ok(())
            })
    }

    /// Adds the rows `first + rows` of a leaf to its sums.
    #[inline(always)]
    fn add(
        &self,
        fma: bool,
        (path, len): &([u32; MOST], usize),
        first: usize,
        rows: &[u16],
        sums: &mut Sums,
        stat: impl Fn(usize) -> [f32; 2],
    ) {
        let m = rows.len();
        let (mut h, mut g): (Column, Column) = ([0.0; SIDE], [0.0; SIDE]);
        for ((h, g), &j) in h.iter_mut().zip(&mut g).zip(rows) {
            [*h, *g] = stat(first + usize::from(j));
        }
        let mut squares = [0.0f32; SIDE];
        for ((s, h), g) in squares[..m].iter_mut().zip(&h).zip(&g) {
            *s = g * g / h;
        }
        let vectors = m.div_ceil(WIDE);
        let ones: Column = [1.0; SIDE];
        let (h, g) = (
            &h.as_chunks::<WIDE>().0[..vectors],
            &g.as_chunks::<WIDE>().0[..vectors],
        );
        let one = &ones.as_chunks::<WIDE>().0[..vectors];
        let all = [dot(fma, h, one), dot(fma, g, one)];
        sums.square[0][0] += all[0];
        sums.right[0] += all[1];
        let squares = &squares.as_chunks::<WIDE>().0[..vectors];
        for (o, v) in (sums.all.iter_mut()).zip([all[0], all[1], dot(fma, squares, one), m as f64])
        {
            *o += v;
        }
        // A feature's codes' means, and those times the Hessian.
        let (mut z, mut hz) = ([[0.0f32; SIDE]; MOST], [[0.0f32; SIDE]; MOST]);
        let mut codes = [0u8; SIDE];
        for (q, &f) in path[..*len].iter().enumerate() {
            let f = f as usize;
            let column = &self.bins.column(f)[first..];
            for (c, &j) in codes.iter_mut().zip(rows) {
                *c = column[usize::from(j)];
            }
            let codes = &codes[..m];
            let (mut lo, mut hi) = (sums.lo[q], sums.hi[q]);
            if self.bins.kinds.missing[f] {
                let none = self.bins.miss_code(f);
                for &c in codes.iter().filter(|&&c| usize::from(c) != none) {
                    (lo, hi) = (lo.min(c), hi.max(c));
                }
            } else {
                for &c in codes {
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
            }
            (sums.lo[q], sums.hi[q]) = (lo, hi);
            self.at.read(f, first, rows, codes, &mut z[q]);
            let (z, hz) = (&z[q], &mut hz[q]);
            for ((o, z), h) in (hz.as_chunks_mut::<WIDE>().0.iter_mut())
                .zip(z.as_chunks::<WIDE>().0)
                .zip(h)
            {
                for i in 0..WIDE {
                    o[i] = z[i] * h[i];
                }
            }
        }
        for i in 0..*len {
            let zi = &z[i].as_chunks::<WIDE>().0[..vectors];
            let hz = &hz[i].as_chunks::<WIDE>().0[..vectors];
            let row = &mut sums.square[i + 1];
            row[0] += dot(fma, zi, h);
            for j in 0..=i {
                row[j + 1] += dot(fma, hz, &z[j].as_chunks::<WIDE>().0[..vectors]);
            }
            sums.right[i + 1] += dot(fma, zi, g);
        }
    }
}

impl Sums {
    /// What a device found for a leaf whose path splits on `path`, with every
    /// feature as a share of its `tops`.
    pub fn of(s: &LeafSums, path: &[u32], tops: &[f64]) -> Self {
        let mut out = NONE;
        (out.square[0][0], out.right[0], out.all) = (s.all[0], s.all[1], s.all);
        // Errors of either sign mostly undo each other. This is a dozen of
        // their sum's standard deviations.
        let off = (7.0 * s.unit * s.all[3].sqrt()).sqrt();
        let top = |q: usize| tops[path[q] as usize];
        for q in 0..path.len().min(MOST) {
            out.square[q + 1][0] = s.h[q] * top(q);
            out.right[q + 1] = s.g[q] * top(q);
            for e in 0..=q {
                out.square[q + 1][e + 1] = s.square[q][e] * top(q) * top(e);
            }
            out.off[q + 1] = off * top(q);
            (out.lo[q], out.hi[q]) = (s.lo[q], s.hi[q]);
        }
        out
    }

    /// Makes column `i` one that doesn't vary, which gets no slope.
    fn leave_out(&mut self, i: usize) {
        self.square[i] = [0.0; D];
        for row in &mut self.square[i..] {
            row[i] = 0.0;
        }
        self.right[i] = 0.0;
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
    /// at the features' means, and the slopes and means. A feature of no more
    /// variance than its `least` counts as one that does not vary.
    fn solve(&self, m: usize, lambda: f64, least: &[f64; D]) -> Option<Solution> {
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
            // How far off what is left of the feature may be.
            let mut off = self.off[i];
            for j in 1..i {
                let mut v = a[i][j];
                for c in 1..j {
                    v -= a[i][c] * a[j][c];
                }
                a[i][j] = if used[j] { v / a[j][j] } else { 0.0 };
                if used[j] {
                    off += (a[i][j] / a[j][j]).abs() * self.off[j];
                }
            }
            let left = own - a[i][1..i].iter().map(|v| v * v).sum::<f64>();
            let least = (1e-12 * self.square[i][i]).max(least[i] * weight);
            used[i] = left > (OWN * own).max(off * off) && own > least.max(off * off);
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
        let keep = if gain > 0.0 {
            (1.0 - SHRINK * count * noise / gain).max(0.0)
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

/// Weight, place and score of a bin.
type Point = (f64, f64, f64);

/// The slope of a line through the points, and what it takes off the squares.
fn slope(p: &[Point; 256]) -> (f64, f64) {
    let mut s = [0.0; 5];
    for &(h, z, v) in p {
        for (s, v) in s.iter_mut().zip([h, h * z, h * v, h * z * z, h * z * v]) {
            *s += v;
        }
    }
    let w = s[0].max(1e-300);
    let (own, with) = (s[3] - s[1] * s[1] / w, s[4] - s[1] * s[2] / w);
    let slope = with / own.max(1e-300);
    (slope, slope * with)
}

/// The sum of all blocks' sums, in their order.
fn first(parts: Vec<Vec<f64>>) -> Vec<f64> {
    let sum = parts.into_iter().reduce(|mut a, b| {
        a.iter_mut().zip(&b).for_each(|(a, b)| *a += b);
        a
    });
    sum.unwrap_or_default()
}

/// How far from half the rows, `test`, steps are that are fitted to the
/// other half on top of a line of slope `slope`: the squares left by as many
/// of up to [`STEPS`] steps as do best.
fn left(fit: &[Point; 256], test: &[Point; 256], slope: f64) -> f64 {
    let sums = |p: &[Point; 256]| {
        let mut sums = [(0.0, 0.0); 257];
        let mut own = 0.0;
        for (i, &(h, z, v)) in p.iter().enumerate() {
            let v = v - slope * z;
            sums[i + 1] = (sums[i].0 + h, sums[i].1 + h * v);
            own += h * v * v;
        }
        (sums, own)
    };
    let (sums_a, _) = sums(fit);
    let (sums_b, own) = sums(test);
    let part = |s: &[(f64, f64); 257], a: usize, b: usize| (s[b].0 - s[a].0, s[b].1 - s[a].1);
    let told = |a: usize, b: usize| {
        let (h, v) = part(&sums_a, a, b);
        v * v / h.max(1e-300)
    };
    // The test rows' squares about the value of the part, less their own.
    let off = |a: usize, b: usize| {
        let ((h, v), (ht, vt)) = (part(&sums_a, a, b), part(&sums_b, a, b));
        let m = v / h.max(1e-300);
        m * (ht * m - 2.0 * vt)
    };
    let best = |a: usize, b: usize| {
        let all = told(a, b);
        let mut top = (0.0, a);
        for c in a + 1..b {
            let gain = told(a, c) + told(c, b) - all;
            if gain > top.0 {
                top = (gain, c);
            }
        }
        (top.0, a, top.1, b)
    };
    let mut parts = vec![best(0, 256)];
    let mut now = own + off(0, 256);
    let mut least = now;
    for _ in 1..STEPS {
        let Some(i) = (0..parts.len()).max_by(|&i, &j| parts[i].0.total_cmp(&parts[j].0)) else {
            break;
        };
        let (gain, a, c, b) = parts[i];
        if gain <= 0.0 {
            break;
        }
        now += off(a, c) + off(c, b) - off(a, b);
        least = least.min(now);
        parts[i] = best(a, c);
        parts.push(best(c, b));
    }
    least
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

impl Values<'_> {
    /// Writes how far feature `f` of the rows `first + rows`, which have these
    /// `codes`, is from its mean.
    #[inline(always)]
    fn read(&self, f: usize, first: usize, rows: &[u16], codes: &[u8], out: &mut [f32]) {
        let means = &self.means[f];
        let (mut lo, mut hi) = (u8::MAX, 0);
        for (z, &c) in out.iter_mut().zip(codes) {
            *z = means[usize::from(c)];
            (lo, hi) = (lo.min(c), hi.max(c));
        }
        if lo < self.close[f][0] || hi > self.close[f][1] {
            for ((z, &c), &j) in out.iter_mut().zip(codes).zip(rows) {
                if self.wide[f][usize::from(c)] {
                    *z = self.near(first + usize::from(j), f) as f32;
                }
            }
        }
    }

    /// How far feature `f` of row `i`, which has code `c`, is from its mean.
    #[inline(always)]
    fn one(&self, i: usize, f: usize, c: u8) -> f64 {
        if self.wide[f][usize::from(c)] {
            self.near(i, f)
        } else {
            f64::from(self.means[f][usize::from(c)])
        }
    }

    /// The same from what the row holds rather than its bin's mean.
    #[inline(always)]
    fn near(&self, i: usize, f: usize) -> f64 {
        let [lo, hi] = self.caps[f];
        self.x.row(i)[f].max(lo).min(hi) - self.mids[f]
    }
}

/// The means of the bins, of these counts and sums, that hold the row a share
/// `cut` of all from the first and the one as far from the last.
fn most_of(sums: &[[f64; 3]; 256], cut: f64) -> [f64; 2] {
    let total: f64 = sums.iter().map(|s| s[0]).sum();
    let (mut before, mut lo, mut hi) = (0.0, 0.0, 0.0);
    for s in sums.iter().filter(|s| s[0] > 0.0) {
        if before <= cut * total {
            lo = s[1] / s[0];
        }
        if before <= (1.0 - cut) * total {
            hi = s[1] / s[0];
        }
        before += s[0];
    }
    [lo, hi]
}

/// Marks the bins whose rows, of these counts, sums and squares, are spread
/// over more than a tenth of what the middle four fifths of all rows are, and
/// gives the first and last code around the `middle` one that aren't.
fn find_wide(sums: &[[f64; 3]; 256], middle: usize, wide: &mut [bool; 256]) -> [u8; 2] {
    let mean = |s: &[f64; 3]| s[1] / s[0];
    let [lo, hi] = most_of(sums, 0.1);
    // For normal values the middle is 2.6 standard deviations wide.
    let far = 0.04 * (hi - lo);
    for (w, s) in wide.iter_mut().zip(sums) {
        *w = s[0] > 1.0 && s[2] / s[0] - mean(s) * mean(s) > far * far;
    }
    let middle = middle.min(255);
    let from = wide[..middle].iter().rposition(|w| *w).map_or(0, |i| i + 1);
    let to = (wide[middle..].iter().position(|w| *w)).map_or(255, |i| (middle + i).max(1) - 1);
    [from as u8, to as u8]
}

impl<'a> Liner<'a> {
    pub fn new(x: &'a Matrix, bins: &Bins, logs: bool, shared: Shared<'_>) -> Result<Self> {
        let (n, d) = (bins.n, bins.d);
        let cells = d.checked_mul(256).ok_or(TOO_LARGE)?;
        // Each feature's middle cut, which sums are taken from first.
        let near: Vec<f64> = (bins.cuts.iter())
            .map(|c| c.get(c.len() / 2).copied().unwrap_or(0.0))
            .collect();
        let blocks = par::block_count(n, 2 * cells);
        let mut sums = try_vec(blocks, Vec::new())?;
        for s in &mut sums {
            *s = try_vec(cells, [0.0f64; 3])?;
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
                        s[2] += (v - near) * (v - near);
                    }
                }
            }
        });
        let (all, rest) = sums.split_at_mut(1);
        for r in rest.iter() {
            for (a, b) in all[0].iter_mut().zip(r) {
                *a = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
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
        let mut caps = try_vec(d, [f64::NEG_INFINITY, f64::INFINITY])?;
        for (((s, near), cap), end) in (all[0].as_chunks::<256>().0.iter().zip(&near))
            .zip(&mut caps)
            .zip(&mut ends)
        {
            let [lo, hi] = most_of(s, 0.01);
            if lo < hi {
                let far = FAR * (hi - lo);
                *cap = [near + lo - far, near + hi + far];
                *end = end.map(|v| v.max(cap[0]).min(cap[1]));
            }
        }
        let mut mids = try_vec(d, 0.0)?;
        let mut means = try_vec(d + 1, [0.0f32; 256])?;
        let mut wide = try_vec(d, [false; 256])?;
        let mut close = try_vec(d, [0, 255])?;
        let mut exact = try_vec(d, false)?;
        for (((s, wide), close), cuts) in (all[0].as_chunks::<256>().0.iter())
            .zip(&mut wide)
            .zip(&mut close)
            .zip(&bins.cuts)
        {
            *close = find_wide(s, cuts.len() / 2, wide);
        }
        for (e, s) in exact.iter_mut().zip(all[0].as_chunks::<256>().0) {
            *e = (s.iter()).all(|s| s[0] * s[2] - s[1] * s[1] <= 1e-9 * s[0] * s[2]);
        }
        for ((((s, near), mid), means), cap) in (all[0].as_chunks::<256>().0.iter().zip(&near))
            .zip(&mut mids)
            .zip(&mut means)
            .zip(&caps)
        {
            let (n, sum) = s.iter().fold((0.0, 0.0), |a, s| (a.0 + s[0], a.1 + s[1]));
            let mean = if n > 0.0 { sum / n } else { 0.0 };
            *mid = near + mean;
            for (m, s) in means.iter_mut().zip(s) {
                if s[0] > 0.0 {
                    *m = ((near + s[1] / s[0]).max(cap[0]).min(cap[1]) - *mid) as f32;
                }
            }
        }
        let least = (ends.iter().zip(&mids))
            .map(|([lo, hi], mid)| (ROUND[0] * (hi - lo) + ROUND[1] * mid.abs()).powi(2))
            .collect();
        Ok(Self {
            at: Values {
                x,
                mids,
                means,
                wide,
                close,
                caps,
                exact,
            },
            ends,
            least,
            leaves: try_vec(n, 0u8)?,
            many: Vec::new(),
            sums: Vec::new(),
            logs,
        })
    }

    /// The line over all rows that takes the first Newton step, for the
    /// Hessian and gradient that `stat` gives of each row. `score` is where a
    /// score ends up whose rows' Newton step is the one given.
    ///
    /// Features whose slope may be noise stay out. So do those along which
    /// the targets jump: trees do better there without a line, which they
    /// would have to undo between the jumps.
    pub fn whole(
        &self,
        bins: &Bins,
        lambda: f64,
        shared: Shared<'_>,
        stat: impl Fn(usize) -> [f32; 2] + Sync,
        score: impl Fn(f64) -> f64,
    ) -> Result<Whole> {
        let on = self.straight(bins, shared, &stat, score)?;
        let m = on.len() + 2;
        let full = self.products(bins, shared, &on, stat)?;
        let weight = full[0];
        if !(weight > 0.0 && weight.is_finite()) {
            return Ok(Whole::default());
        }
        let rows = full[m * m];
        // 1 and the features left. Those whose slope may be noise go, twice.
        let mut idx = self.apart(&full, m, &on)?;
        let mut w = Vec::new();
        for last in [false, false, true] {
            let k = idx.len();
            // Cholesky, the inverse of its factor, and the solution.
            let mut c = try_vec(k * k, 0.0)?;
            for i in 0..k {
                for j in 0..=i {
                    let mut v = full[idx[i] * m + idx[j]];
                    if i == j && i > 0 {
                        v += v * (lambda / weight + 1e-9);
                    }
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
            let mut inv = try_vec(k * k, 0.0)?;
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
                .map(|i| {
                    let row = &full[(m - 1) * m..];
                    (0..=i).map(|q| inv[i * k + q] * row[idx[q]]).sum()
                })
                .collect();
            let gain: f64 = y.iter().map(|v| v * v).sum();
            let noise = (full[m * m - 1] - gain).max(0.0) / (rows - k as f64).max(1.0);
            // Each coefficient, and whether it is 3 of its errors from 0.
            let found: Vec<(f64, bool)> = (0..k)
                .map(|e| {
                    let v: f64 = (e..k).map(|i| inv[i * k + e] * y[i]).sum();
                    let own: f64 = (e..k).map(|i| inv[i * k + e].powi(2)).sum();
                    (v, v * v >= 9.0 * own * noise)
                })
                .collect();
            if last || found.iter().skip(1).all(|f| f.1) {
                w = found.iter().map(|f| f.0).collect();
                break;
            }
            let mut keep = found.iter().enumerate().map(|(e, f)| e == 0 || f.1);
            idx.retain(|_| keep.next().unwrap_or(false));
        }
        if !w.iter().all(|w| w.is_finite()) {
            return Ok(Whole::default());
        }
        let mut line = Whole {
            value: w.first().copied().unwrap_or(0.0),
            ..Whole::default()
        };
        for (&i, &slope) in idx.iter().zip(&w).skip(1) {
            let f = on[i - 1];
            line.gains.push((slope * full[(m - 1) * m + i]).max(0.0));
            line.terms.push(Term {
                feature: f as u32,
                slope,
                mid: self.at.mids[f],
                lo: self.ends[f][0],
                hi: self.ends[f][1],
                none: self.at.mids[f],
            });
        }
        Ok(line)
    }

    /// 1 and the features `on` that vary and don't just say what those before
    /// them do, by their place in the `m` columns whose products are `full`.
    fn apart(&self, full: &[f64], m: usize, on: &[usize]) -> Result<Vec<usize>> {
        let mut idx: Vec<usize> = Vec::with_capacity(m - 1);
        // Cholesky's method, over those kept so far.
        let mut c = try_vec(m * m, 0.0)?;
        for i in 0..m - 1 {
            let own = full[i * m + i];
            let least = i.checked_sub(1).map_or(0.0, |q| self.least[on[q]]);
            let (above, row) = c.split_at_mut(idx.len() * m);
            for (k, &j) in idx.iter().enumerate() {
                let to = &above[k * m..=k * m + k];
                let v: f64 = row.iter().zip(&to[..k]).map(|(a, b)| a * b).sum();
                row[k] = (full[i * m + j] - v) / to[k];
            }
            let left = own - row[..idx.len()].iter().map(|v| v * v).sum::<f64>();
            if own > least * full[0] && left > OWN * own {
                row[idx.len()] = left.sqrt();
                idx.push(i);
            }
        }
        Ok(idx)
    }

    /// The features that a line over all rows may take: amounts along which
    /// steps fitted to half the rows predict the other half better on top of
    /// a line than without, and of those the ones that tell the most.
    fn straight(
        &self,
        bins: &Bins,
        shared: Shared<'_>,
        stat: impl Fn(usize) -> [f32; 2] + Sync,
        score: impl Fn(f64) -> f64,
    ) -> Result<Vec<usize>> {
        const CELLS: usize = 2 * 512;
        let (n, d) = (bins.n, bins.d);
        let mut parts = try_vec(par::block_count(n, CELLS * d), Vec::new())?;
        for p in &mut parts {
            *p = try_vec(CELLS * d, 0.0f64)?;
        }
        par::blocks(&mut parts, n, 4 * d, |rows, sums| {
            let mut stats = [[0.0f32; 2]; CHUNK];
            for at in rows.clone().step_by(CHUNK) {
                let len = CHUNK.min(rows.end - at);
                let stats = &mut stats[..len];
                stats.iter_mut().zip(at..).for_each(|(s, i)| *s = stat(i));
                let half = at / CHUNK % 2 * 512;
                for (f, sums) in sums.as_chunks_mut::<CELLS>().0.iter_mut().enumerate() {
                    let sums = sums[half..half + 512].as_chunks_mut::<2>().0;
                    for (&c, s) in bins.column(f)[at..at + len].iter().zip(&*stats) {
                        let o = &mut sums[usize::from(c)];
                        o[0] += f64::from(s[0]);
                        o[1] -= f64::from(s[1]);
                    }
                }
            }
        });
        let sums = first(parts);
        let mut sums = sums;
        shared.sum(&mut sums)?;
        let mut told: Vec<(f64, usize)> = Vec::new();
        for (f, sums) in sums.as_chunks::<CELLS>().0.iter().enumerate() {
            if bins.kinds.cats.get(f).is_some_and(|&c| c > 0) {
                continue;
            }
            let mut halves = [[(0.0, 0.0, 0.0); 256]; 2];
            for (half, sums) in halves.iter_mut().zip(sums.as_chunks::<512>().0) {
                let bins = sums.as_chunks::<2>().0.iter().zip(&self.at.means[f]);
                for (p, (s, &z)) in half.iter_mut().zip(bins) {
                    if s[0] > 0.0 {
                        *p = (s[0], f64::from(z), score(s[1] / s[0]));
                    }
                }
            }
            let [a, b] = &halves;
            let flat = left(a, b, 0.0) + left(b, a, 0.0);
            let ((sa, ga), (sb, gb)) = (slope(a), slope(b));
            if left(a, b, sa) + left(b, a, sb) < flat {
                told.push((ga + gb, f));
            }
        }
        if told.len() > WIDEST {
            told.sort_by(|a, b| b.0.total_cmp(&a.0));
            told.truncate(WIDEST);
        }
        let mut on: Vec<usize> = told.iter().map(|t| t.1).collect();
        on.sort_unstable();
        Ok(on)
    }

    /// Sums over all rows of products of two columns, the lower triangle of
    /// 1, the features `on` and what is on the right, each by the Hessian's
    /// root; then the number of rows.
    fn products(
        &self,
        bins: &Bins,
        shared: Shared<'_>,
        on: &[usize],
        stat: impl Fn(usize) -> [f32; 2] + Sync,
    ) -> Result<Vec<f64>> {
        let n = bins.n;
        let m = on.len() + 2;
        let mut parts = try_vec(
            par::block_count(n, m * (m + CHUNK)),
            (Vec::new(), Vec::new()),
        )?;
        for p in &mut parts {
            *p = (try_vec(m * m + 1, 0.0f64)?, try_vec(m * CHUNK, 0.0f32)?);
        }
        par::blocks(&mut parts, n, m * m / 16 + m, |rows, (sums, z)| {
            for at in rows.clone().step_by(CHUNK) {
                let len = CHUNK.min(rows.end - at);
                if len < CHUNK {
                    z.fill(0.0);
                }
                let (one, rest) = z.split_at_mut(CHUNK);
                let (cols, right) = rest.split_at_mut((m - 2) * CHUNK);
                for ((o, r), i) in one.iter_mut().zip(right).zip(at..at + len) {
                    let [h, g] = stat(i);
                    *o = h.sqrt();
                    *r = if h > 0.0 { -g / *o } else { 0.0 };
                }
                for (col, &f) in cols.as_chunks_mut::<CHUNK>().0.iter_mut().zip(on) {
                    let means = &self.at.means[f];
                    let codes = &bins.column(f)[at..at + len];
                    for ((z, &c), r) in col.iter_mut().zip(codes).zip(&*one) {
                        *z = means[usize::from(c)] * r;
                    }
                }
                sums[m * m] += len as f64;
                let z = z.as_chunks::<WIDE>().0;
                let z = z.as_chunks::<{ CHUNK / WIDE }>().0;
                super::simd::fused(
                    #[inline(always)]
                    |fma| {
                        for (i, a) in z.iter().enumerate() {
                            let row = &mut sums[i * m..=i * m + i];
                            for (o, b) in row.iter_mut().zip(z) {
                                *o += dot(fma, a, b);
                            }
                        }
                    },
                );
            }
        });
        let mut sums = first(parts.into_iter().map(|p| p.0).collect());
        shared.sum(&mut sums)?;
        Ok(sums)
    }

    /// What a line over all rows says of a row with these codes.
    #[inline]
    pub fn tell(&self, line: &Whole, i: usize, codes: &[u8]) -> f64 {
        line.terms.iter().fold(line.value, |v, t| {
            let f = t.feature as usize;
            v + t.slope * self.at.one(i, f, codes[f])
        })
    }

    /// Adds a line over all rows to the scores.
    pub fn add_whole<T: Send>(
        &self,
        line: &Whole,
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
                    add(s, i - at, self.tell(line, i, codes));
                }
            }
        });
    }

    /// Makes `t` add the line over all rows too.
    pub fn fold(t: &mut Tree, line: &Whole) {
        t.values.iter_mut().for_each(|v| *v += line.value);
        if !line.is_flat() {
            let old = (t.lines.take()).unwrap_or_else(|| Lines::none(t.values.len()));
            t.lines = Some(old.and(&line.terms));
        }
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
        let n = bins.n;
        let blocks = n.div_ceil(BLOCK).max(1);
        // Sums of some blocks at a time, the same whatever the cores.
        let parts = blocks.min(32);
        let per = blocks.div_ceil(parts) * BLOCK;
        self.sums.clear();
        let len = parts * count;
        self.sums.try_reserve(len).map_err(|_| TOO_LARGE)?;
        self.sums.resize(len, NONE);
        let fit = Fit {
            tree: t,
            bins,
            at: &self.at,
            paths: &paths,
        };
        if count <= 256 {
            fit.rows(&mut self.leaves, per, &mut self.sums, stat)?;
        } else {
            if self.many.len() < n {
                self.many = try_vec(n, 0)?;
            }
            fit.rows(&mut self.many, per, &mut self.sums, stat)?;
        }
        let (all, rest) = self.sums.split_at_mut(count);
        for r in rest.chunks_exact(count) {
            for (a, b) in all.iter_mut().zip(r) {
                a.merge(b);
            }
        }
        if shared.on() {
            share(all, shared)?;
        }
        let mut lines = Lines::empty(count);
        let mut sums = std::mem::take(&mut self.sums);
        for (l, ((path, m), s)) in paths.iter().zip(&mut sums).enumerate() {
            self.line(t, &mut lines, bins, l, &path[..*m], s, [lambda, cap]);
        }
        self.sums = sums;
        t.lines = Some(lines);
        Ok(())
    }

    /// The same where a device added the rows up: `sums` gives each leaf's sums
    /// for the features of its path, and `told` gets its line for them, as its
    /// value at the features' means over all rows and its slopes.
    pub fn fit_from(
        &self,
        t: &mut Tree,
        bins: &Bins,
        lambda: f64,
        cap: f64,
        mut sums: impl FnMut(usize, &[u32]) -> Sums,
        mut told: impl FnMut(usize, &[u32], f64, &[f64]),
    ) {
        let paths = paths(t);
        let mut lines = Lines::empty(paths.len());
        for (l, (path, m)) in paths.iter().enumerate() {
            let path = &path[..*m];
            let mut s = sums(l, path);
            let (w, mean) = self.line(t, &mut lines, bins, l, path, &mut s, [lambda, cap]);
            let slopes = &w[1..=path.len()];
            let off: f64 = slopes.iter().zip(&mean[1..]).map(|(w, m)| w * m).sum();
            told(l, path, w[0] - off, slopes);
        }
        t.lines = Some(lines);
    }

    /// Solves for the line of leaf `l`, whose path splits on `path`, and gives
    /// it to the tree and to `lines`.
    #[allow(clippy::too_many_arguments)]
    fn line(
        &self,
        t: &mut Tree,
        lines: &mut Lines,
        bins: &Bins,
        l: usize,
        path: &[u32],
        s: &mut Sums,
        [lambda, cap]: [f64; 2],
    ) -> Solution {
        let mut least = [0.0; D];
        for (q, &f) in path.iter().enumerate() {
            let across = s.hi[q].saturating_sub(s.lo[q]);
            if self.logs && across < FEW && !self.at.exact[f as usize] {
                s.leave_out(q + 1);
            }
            least[q + 1] = self.least[f as usize];
        }
        let mut found = ([0.0; D], [0.0; D]);
        found.0[0] = t.values[l];
        if let Some((mut w, mean)) = s.solve(path.len() + 1, lambda, &least) {
            // The furthest from 0 that the line may be in the leaf's bins.
            let mut far = w[0].abs();
            for (q, &f) in path.iter().enumerate() {
                let of = |c: u8| f64::from(self.at.means[f as usize][usize::from(c)]);
                let side = |c: u8| (of(c) - mean[q + 1]).abs();
                far += w[q + 1].abs() * side(s.lo[q]).max(side(s.hi[q]));
            }
            if cap > 0.0 && far > cap {
                w.iter_mut().for_each(|w| *w *= cap / far);
            }
            t.values[l] = w[0];
            for (q, &f) in path.iter().enumerate() {
                let slope = w[q + 1];
                if slope == 0.0 {
                    continue;
                }
                let f_ = f as usize;
                let (mid, cuts, ends) = (self.at.mids[f_], &bins.cuts[f_], self.ends[f_]);
                let cap = self.at.caps[f_];
                let counts = |v: f64| v.max(cap[0]).min(cap[1]);
                let (lo, hi) = (usize::from(s.lo[q]), usize::from(s.hi[q]));
                lines.terms.push(Term {
                    feature: f,
                    slope,
                    mid: mid + mean[q + 1],
                    lo: counts(lo.checked_sub(1).map_or(ends[0], |c| cuts[c])),
                    hi: counts(cuts.get(hi).copied().unwrap_or(ends[1])),
                    none: mid,
                });
            }
            found = (w, mean);
        }
        lines.starts.push(lines.terms.len() as u32);
        found
    }

    /// What a value of feature `f` with code `c` counts as, if its bin is too
    /// wide to count as one value: the bin's ends, from the feature's mean.
    fn span(&self, bins: &Bins, f: usize, c: usize) -> Option<[f64; 2]> {
        if !self.at.wide[f][c] {
            return None;
        }
        let (cuts, ends, cap) = (&bins.cuts[f], self.ends[f], self.at.caps[f]);
        let from = c.checked_sub(1).map_or(ends[0], |c| cuts[c]);
        let to = cuts.get(c).copied().unwrap_or(ends[1]);
        let [from, to] = [from, to].map(|v| v.max(cap[0]).min(cap[1]) - self.at.mids[f]);
        (from < to).then_some([from, to])
    }

    /// What a device takes the features' values for: by feature the furthest
    /// from its mean, and by feature and code, as a share of that, where the bin
    /// starts and a 256th of its width; the mean of its values and 0 if it
    /// counts as one value.
    pub fn table(&self, bins: &Bins) -> Result<(Vec<f64>, Vec<[f32; 2]>)> {
        let mut tops = try_vec(bins.d, 0.0f64)?;
        let mut table = try_vec(bins.d * 256, [0.0f32; 2])?;
        for ((f, top), table) in (tops.iter_mut().enumerate()).zip(table.as_chunks_mut::<256>().0) {
            let mut own = [[0.0f64; 2]; 256];
            for (c, own) in own.iter_mut().enumerate() {
                *own = match self.span(bins, f, c) {
                    Some([from, to]) => [from, (to - from) / 256.0],
                    None => [f64::from(self.at.means[f][c]), 0.0],
                };
                *top = (top.max(own[0].abs())).max((own[0] + 256.0 * own[1]).abs());
            }
            if !(*top > 0.0) {
                *top = 1.0;
            }
            for (o, own) in table.iter_mut().zip(own) {
                *o = own.map(|v| (v / *top) as f32);
            }
        }
        Ok((tops, table))
    }

    /// Writes where in its bin each value of feature `f` is, in 256ths, where
    /// that is too wide to count as one value. `false` says that none is.
    pub fn fine(&self, bins: &Bins, f: usize, out: &mut [u8]) -> bool {
        let spans: Vec<Option<[f64; 2]>> = (0..256).map(|c| self.span(bins, f, c)).collect();
        if spans.iter().all(Option::is_none) {
            return false;
        }
        let codes = bins.column(f);
        par::rows(out, 1, 2, |first, out| {
            for ((o, &c), i) in out.iter_mut().zip(&codes[first..]).zip(first..) {
                if let Some([from, to]) = spans[usize::from(c)] {
                    *o = ((self.at.near(i, f) - from) / (to - from) * 256.0) as u8;
                }
            }
        });
        true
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
        if t.values.len() <= 256 {
            self.add_each(t, lines, &self.leaves, bins, scores, [width, run], add);
        } else {
            self.add_each(t, lines, &self.many, bins, scores, [width, run], add);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_each<T: Send, L: Id>(
        &self,
        t: &Tree,
        lines: &Lines,
        leaves: &[L],
        bins: &Bins,
        scores: &mut [T],
        [width, run]: [usize; 2],
        add: impl Fn(&mut [T], usize, f64) + Sync,
    ) {
        let n = bins.n;
        par::rows(scores, width, 32 * run, |first, block| {
            let mut sorted = Sorted::new();
            let mut said = [0.0f32; BLOCK];
            for (b, scores) in block.chunks_mut(BLOCK / run * width).enumerate() {
                let from = first * run + b * (BLOCK / run * run);
                let leaves = &leaves[from..n.min(from + BLOCK / run * run)];
                let said = &mut said[..leaves.len()];
                sorted.sort(leaves, t.values.len());
                super::simd::wide(
                    #[inline(always)]
                    || {
                        sorted.each(|l, rows| self.say(lines.terms(l), bins, from, rows, said));
                        let said = said.chunks(run).zip(leaves.chunks(run));
                        for (s, (said, leaves)) in scores.chunks_exact_mut(width).zip(said) {
                            for (j, (&v, l)) in said.iter().zip(leaves).enumerate() {
                                add(s, j, t.values[l.at()] + f64::from(v));
                            }
                        }
                    },
                );
            }
        });
    }

    /// Writes what a leaf's `terms` say of its rows, `first + rows`.
    #[inline(always)]
    fn say(&self, terms: &[Term], bins: &Bins, first: usize, rows: &[u16], out: &mut [f32]) {
        let (mut v, mut z, mut codes) = ([0.0f32; SIDE], [0.0f32; SIDE], [0u8; SIDE]);
        let codes = &mut codes[..rows.len()];
        for t in terms {
            let f = t.feature as usize;
            let column = &bins.column(f)[first..];
            for (c, &j) in codes.iter_mut().zip(rows) {
                *c = column[usize::from(j)];
            }
            let slope = t.slope as f32;
            self.at.read(f, first, rows, codes, &mut z);
            let mid = (t.mid - self.at.mids[f]) as f32;
            for (v, z) in v.iter_mut().zip(&z[..rows.len()]) {
                *v += slope * (z - mid);
            }
        }
        for (v, &j) in v.iter().zip(rows) {
            out[usize::from(j)] = *v;
        }
    }
}

/// The leaves rows `first..` end at, of which there are at most [`BLOCK`].
fn find<L: Id>(t: &Tree, bins: &Bins, first: usize, leaves: &mut [L]) {
    if t.nodes.len() <= 256 {
        let mut ids = [0u8; BLOCK];
        let ids = &mut ids[..leaves.len()];
        descend(t, bins, first, ids);
        let mut to = [L::of(0); 256];
        for (to, n) in to.iter_mut().zip(&t.nodes) {
            *to = L::of(n.left);
        }
        for (l, &id) in leaves.iter_mut().zip(&*ids) {
            *l = to[usize::from(id)];
        }
    } else {
        for (j, l) in leaves.iter_mut().enumerate() {
            *l = L::of(t.leaf_binned(bins, first + j) as u32);
        }
    }
}

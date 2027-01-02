//! Leaves that hold a line rather than a number (Shi, Li and Li, *Gradient
//! Boosting with Piece-Wise Linear Regression Trees*, IJCAI 2019).
//!
//! A leaf's line runs over the features that its path splits on, and is the
//! one that lowers the loss's second-order model the most. Beyond the values
//! that a leaf's bins had, a feature counts as the nearest of them, so that
//! a line never runs away.
//!
//! A value is known by its bin and by which 256th of it it is in, a byte each,
//! so that fitting reads no more than growing the tree and the lines still see
//! nearly what they will answer for. With the bins' means alone they would not:
//! where two features are nearly the same, lines can be steep the one way
//! along the first and the other way along the second, and no loss would tell
//! how wild what they say within a bin is.

use super::bins::{Bins, Finder, Inner, Kinds, Place, CUT_SAMPLE, SIDE as STEP};
use super::group::Shared;
use super::grow::{Tree, LEAF, NO_SET};
use super::jumps::{self, Scale};
use super::quant::TOO_LARGE;
use super::sampled::{descend, BLOCK};
use super::sketch::{each, sides};
use crate::engine::LeafSums;
use crate::error::Result;
use crate::linalg::Matrix;
use crate::ml::{par, try_vec};
use looma::prelude::*;
use std::ops::Range;
use std::sync::atomic::AtomicBool;

mod even;

pub(super) use even::{product, turn, Row, LANES, TURN};

/// The most features of a line: those split on nearest to the leaf.
const MOST: usize = 7;
/// 1 and the features.
const D: usize = MOST + 1;
/// How much of what a leaf's value and slopes would find in noise is taken off them.
const SHRINK: f64 = 0.85;
/// The most features of the line over all rows.
const WIDEST: usize = 64;

/// How far outside the middle 98% of a feature's values, as a share of how far
/// these are apart, a value still counts as what it is. A few values far out
/// would turn a line towards them and make it wild at those between.
const FAR: f64 = 2.0;
/// The most steps that a feature's line is tried against.
const STEPS: usize = 32;

/// How much better steps on top of a line over all rows must predict than without,
/// in what is left of a bin's squares on average, where the targets are amounts.
/// Lines along features of no use reach 3 by chance, and a line along a curve that
/// steps follow about as well stands in the way of the trees. Scores of classes do
/// as well or better without such a margin.
pub(super) const SURE: f64 = 6.0;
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
/// By half of the rows and code two sums.
const HALVES: usize = 2 * 256 * 2;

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

    /// The line's value at the features' means, and each feature's part in it.
    pub fn parts(&self) -> (f64, &[Term]) {
        (self.value, &self.terms)
    }

    /// Counts what `lines` take off the loss as their features' gains, for trees that
    /// learn at this `rate`: in many steps, each of which leaves most for the next to
    /// gain again, they would have gained as much.
    pub fn count(lines: &[Self], rate: f64, importance: &mut [f64]) {
        let left = (1.0 - rate).powi(2);
        for (f, gain) in lines.iter().flat_map(Self::gains) {
            importance[f] += gain / (1.0 - left).max(rate);
        }
    }

    /// The features in the line, and what each gains.
    fn gains(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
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
#[derive(Debug, Clone, PartialEq, Default)]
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

    /// Forgets all lines, so that new ones can be pushed leaf by leaf.
    fn clear(&mut self) {
        self.starts.clear();
        self.starts.push(0);
        self.terms.clear();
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
#[derive(Clone)]
pub(super) struct Liner {
    at: Values,
    /// The least and the most that each feature's values count as.
    ends: Vec<[f64; 2]>,
    /// The variance of each that is but rounding.
    least: Vec<f64>,
    /// How each value's place in its bin was worked out, for features that are amounts.
    places: Vec<Option<Place>>,
    /// Every row's leaf in the last tree, if it has at most 256, and if it
    /// has more.
    leaves: Vec<u8>,
    many: Vec<u32>,
    /// Whether `leaves` has those of the tree to be fitted next.
    known: bool,
    sums: Vec<Sums>,
    draft: Draft,
    sheet: even::Sheet,
}

/// The features that a leaf's path splits on, and how many.
type Path = ([u32; MOST], usize);

/// What giving a tree its lines writes down, kept from tree to tree.
#[derive(Clone, Default)]
pub(super) struct Draft {
    /// Each node's parent.
    up: Vec<u32>,
    paths: Vec<Path>,
    lines: Lines,
}

/// What lines take the features' values for.
#[derive(Clone)]
struct Values {
    /// Each feature's mean, which values are taken from and missing ones are at.
    mids: Vec<f64>,
    /// By feature, then by code: where the bin starts and a 256th of its width, or
    /// the bin's only value and 0.
    spans: Vec<[[f32; 2]; 256]>,
    /// By feature, then by row: the 256th of its bin that a value is in. None
    /// where each bin has but one value.
    fine: Vec<Vec<u8>>,
    /// By feature, then by code: the mean of the bin's values.
    means: Vec<[f32; 256]>,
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

/// A leaf's line, if it gets one, and where the values of its bins are from and to.
#[derive(Clone, Copy)]
struct Solved {
    line: Option<Solution>,
    spans: [[f64; 2]; MOST],
}

const NO_LINE: Solved = Solved {
    line: None,
    spans: [[0.0; 2]; MOST],
};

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
    /// Where each leaf's rows end: of at most 256 leaves, or of more.
    few: [u16; 257],
    more: Vec<u16>,
    len: usize,
}

impl Sorted {
    fn new() -> Self {
        Self {
            order: [0; BLOCK],
            few: [0; 257],
            more: Vec::new(),
            len: 0,
        }
    }

    /// Sorts rows by their `leaves`, of which there are `count`, by counting.
    fn sort<L: Id>(&mut self, leaves: &[L], count: usize) {
        self.len = count + 1;
        let ends = match self.few.get_mut(..self.len) {
            Some(few) => few,
            None => {
                self.more.resize(self.len, 0);
                &mut self.more[..]
            }
        };
        ends.fill(0);
        for l in leaves {
            ends[l.at() + 1] += 1;
        }
        let mut sum = 0;
        for e in &mut *ends {
            sum += *e;
            *e = sum;
        }
        for (j, l) in leaves.iter().enumerate() {
            let at = &mut ends[l.at()];
            self.order[usize::from(*at)] = j as u16;
            *at += 1;
        }
    }

    /// Calls `f` with each leaf and at most [`SIDE`] of its rows at a time.
    #[inline(always)]
    fn each(&self, mut f: impl FnMut(usize, &[u16])) {
        let mut from = 0;
        let ends = self.few.get(..self.len).unwrap_or(&self.more);
        for (l, &to) in ends.iter().enumerate() {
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
    at: &'a Values,
    paths: &'a [Path],
    /// Whether the rows' leaves are found.
    known: bool,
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
                    if !self.known {
                        find(self.tree, self.bins, first, leaves);
                    }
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
        (path, len): &Path,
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
        // A feature's values, and those times the Hessian.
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
    /// and on each slope: the value at the features' means, and the slopes and
    /// means. A feature of no more variance than its `least` counts as one that
    /// does not vary.
    ///
    /// Slopes count for features in units of their spread, or of that of values
    /// all over the leaf, whose variance is `wide`, if that is more. Rows that are
    /// close to each other in a wide leaf would else give it a slope that says
    /// anything at its far end.
    fn solve(&self, m: usize, lambda: f64, least: &[f64; D], wide: &[f64; D]) -> Option<Solution> {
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
                a[i][i] = (left + lambda * (own / weight).max(wide[i])).sqrt();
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
        let keep = |gain: f64, count: f64| (1.0 - SHRINK * count * noise / gain).max(0.0);
        let slopes = if gain > 0.0 { keep(gain, count) } else { 0.0 };
        w[1..].iter_mut().for_each(|w| *w *= slopes);
        // The same for the value: that of a few rows far from all others, or of a
        // split found by chance, is mostly noise.
        let own = g * g / h;
        let value = if own > 0.0 { keep(own, 1.0) } else { 1.0 };
        w[0] = -g / (h + lambda) * value;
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
    let mut parts = [(0.0, 0, 0, 0); STEPS];
    parts[0] = best(0, 256);
    let mut now = own + off(0, 256);
    let mut least = now;
    for have in 1..STEPS {
        let Some(i) = (0..have).max_by(|&i, &j| parts[i].0.total_cmp(&parts[j].0)) else {
            break;
        };
        let (gain, a, c, b) = parts[i];
        if gain <= 0.0 {
            break;
        }
        now += off(a, c) + off(c, b) - off(a, b);
        least = least.min(now);
        parts[i] = best(a, c);
        parts[have] = best(c, b);
    }
    least
}

/// Writes the features each leaf's path splits on to `out`, nearest to the leaf first,
/// and each node's parent to `up`.
fn paths(t: &Tree, up: &mut Vec<u32>, out: &mut Vec<Path>) {
    up.clear();
    up.resize(t.nodes.len(), u32::MAX);
    out.clear();
    out.resize(t.values.len(), ([0; MOST], 0));
    for (i, n) in t.nodes.iter().enumerate() {
        // Children come after their parent.
        if n.feature != LEAF {
            up[n.left as usize] = i as u32;
            up[n.right as usize] = i as u32;
            continue;
        }
        let (path, len) = &mut out[n.left as usize];
        let mut at = i;
        while let Some(n) = t.nodes.get(up[at] as usize) {
            if *len < MOST && n.set == NO_SET && !path[..*len].contains(&n.feature) {
                path[*len] = n.feature;
                *len += 1;
            }
            at = up[at] as usize;
        }
    }
}

impl Values {
    /// Writes how far feature `f` of the rows `first + rows`, which have these
    /// `codes`, is from its mean.
    #[inline(always)]
    fn read(&self, f: usize, first: usize, rows: &[u16], codes: &[u8], out: &mut [f32]) {
        let spans = &self.spans[f];
        if self.fine[f].is_empty() {
            for (z, &c) in out.iter_mut().zip(codes) {
                *z = spans[usize::from(c)][0];
            }
            return;
        }
        let fine = &self.fine[f][first..];
        for ((z, &c), &j) in out.iter_mut().zip(codes).zip(rows) {
            *z = within(spans[usize::from(c)], fine[usize::from(j)]);
        }
    }

    /// The same for rows one after another.
    #[inline(always)]
    fn read_on(&self, f: usize, first: usize, codes: &[u8], out: &mut [f32]) {
        let spans = &self.spans[f];
        if self.fine[f].is_empty() {
            for (z, &c) in out.iter_mut().zip(codes) {
                *z = spans[usize::from(c)][0];
            }
            return;
        }
        for ((z, &c), &at) in out.iter_mut().zip(codes).zip(&self.fine[f][first..]) {
            *z = within(spans[usize::from(c)], at);
        }
    }
}

/// The value in the middle of the 256th `at` of a bin.
#[inline(always)]
fn within([from, by]: [f32; 2], at: u8) -> f32 {
    from + by * (f32::from(at) + 0.5)
}

/// The means of the bins, of these counts and sums, that hold the row a share
/// `cut` of all from the first and the one as far from the last.
fn most_of(sums: &[[f64; 4]; 256], cut: f64) -> [f64; 2] {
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

/// How many runs of at most [`CHUNK`] rows stand for all `n`: all there are, or
/// some that together are as many as place the cuts.
fn runs(n: usize) -> usize {
    n.min(CUT_SAMPLE).div_ceil(CHUNK)
}

/// The rows of run `q`.
#[inline]
fn run(q: usize, n: usize) -> Range<usize> {
    let from = if n > CUT_SAMPLE {
        // From the first row to the last.
        let last = runs(n) as u128 - 1;
        (q as u128 * (n - CHUNK) as u128 / last) as usize
    } else {
        q * CHUNK
    };
    from..n.min(from + CHUNK)
}

/// What a feature's bins hold, by code: how many values, the sum of how far these are
/// from about the feature's middle, and what is largest of the negated values and of
/// the values.
#[derive(Clone)]
struct Held {
    near: f64,
    bins: [[f64; 4]; 256],
}

impl Held {
    const NONE: Self = Self {
        near: 0.0,
        bins: [[0.0, 0.0, f64::NEG_INFINITY, f64::NEG_INFINITY]; 256],
    };

    /// What the bins between `cuts` have of these `values`.
    fn of(values: &[f64], cuts: &[f64]) -> Self {
        let mut out = Self {
            near: cuts.get(cuts.len() / 2).copied().unwrap_or(0.0),
            ..Self::NONE
        };
        let finder = Finder::<512>::new(cuts);
        sides(values, None, |v, _| {
            let at = finder.place(v);
            for (v, at) in v.iter().zip(at) {
                if !v.is_nan() {
                    let to = &mut out.bins[at as usize % 256];
                    let [count, sum, lo, hi] = *to;
                    *to = [count + 1.0, sum + (v - out.near), lo.max(-v), hi.max(*v)];
                }
            }
        });
        out
    }

    /// Adds up what the members of a group have.
    fn share(all: &mut [Self], shared: Shared<'_>) -> Result<()> {
        if !shared.on() {
            return Ok(());
        }
        let mut sums = try_vec(all.len() * 512, 0.0)?;
        let mut sides = try_vec(all.len() * 512, 0.0)?;
        let bins = || all.iter().flat_map(|h| &h.bins);
        for ((b, s), m) in bins()
            .zip(sums.as_chunks_mut().0)
            .zip(sides.as_chunks_mut().0)
        {
            (*s, *m) = ([b[0], b[1]], [b[2], b[3]]);
        }
        shared.sum(&mut sums)?;
        shared.most(&mut sides)?;
        let told = sums.as_chunks().0.iter().zip(sides.as_chunks().0);
        for (b, (s, m)) in all.iter_mut().flat_map(|h| &mut h.bins).zip(told) {
            let ([count, sum], [lo, hi]): (&[f64; 2], &[f64; 2]) = (s, m);
            *b = [*count, *sum, *lo, *hi];
        }
        Ok(())
    }

    /// The least and the largest value.
    fn ends(&self) -> [f64; 2] {
        let [lo, hi] = (self.bins.iter()).fold([f64::NEG_INFINITY; 2], |a, b| {
            [a[0].max(b[2]), a[1].max(b[3])]
        });
        [-lo, hi]
    }

    /// Whether the bin with code `c` has one value, give or take `round`.
    fn one(&self, c: usize, round: f64) -> bool {
        let [count, _, lo, hi] = self.bins[c];
        count > 0.0 && hi + lo <= round
    }
}

/// What is known of a feature's values.
#[derive(Clone)]
struct Look {
    mid: f64,
    /// As [`Liner`] and [`Values`] have them.
    ends: [f64; 2],
    least: f64,
    means: [f32; 256],
    /// The bins' only values, by code, where they have but one.
    ones: [Option<f64>; 256],
}

impl Look {
    const NONE: Self = Self {
        mid: 0.0,
        ends: [0.0; 2],
        least: 0.0,
        means: [0.0; 256],
        ones: [None; 256],
    };

    /// By what the bins between `cuts` hold.
    fn new(held: &Held, cuts: &[f64]) -> Self {
        let mut out = Self::NONE;
        let (near, mut ends) = (held.near, held.ends());
        let (count, sum) = (held.bins.iter()).fold((0.0, 0.0), |a, b| (a.0 + b[0], a.1 + b[1]));
        if !(count > 0.0) {
            return out;
        }
        // Rows that were not looked at are beyond some cuts.
        if let (Some(&lo), Some(&hi)) = (cuts.first(), cuts.last()) {
            ends = [ends[0].min(lo), ends[1].max(hi)];
        }
        let [lo, hi] = most_of(&held.bins, 0.01);
        if lo < hi {
            let far = FAR * (hi - lo);
            let (lo, hi) = (near + lo - far, near + hi + far);
            ends = ends.map(|v| v.max(lo).min(hi));
        }
        let mid = near + sum / count;
        let round = ROUND[0] * (ends[1] - ends[0]) + ROUND[1] * mid.abs();
        for (c, b) in held.bins.iter().enumerate().filter(|(_, b)| b[0] > 0.0) {
            let mean = (near + b[1] / b[0]).max(ends[0]).min(ends[1]);
            out.means[c] = (mean - mid) as f32;
            out.ones[c] = held.one(c, round).then_some(mean);
        }
        (out.mid, out.ends, out.least) = (mid, ends, round.powi(2));
        out
    }

    /// How the bins between `cuts`, some of which have only one value, lie, and that as
    /// [`Values`] has it.
    fn place(&self, cuts: &[f64]) -> (Place, [[f32; 2]; 256]) {
        let mut spans = [[0.0; 2]; 256];
        let mut place = Place {
            bins: [[0.0, 1.0]; 256],
            ends: self.ends,
            round: self.least.sqrt(),
        };
        for (c, one) in self.ones.iter().enumerate().take(cuts.len() + 1) {
            let [from, to] = span(cuts, self.ends, [c; 2]);
            let only = one.or((from >= to).then_some(from));
            (place.bins[c], spans[c]) = if let Some(only) = only {
                ([only, 0.0], [(only - self.mid) as f32, 0.0])
            } else {
                let by = (to - from) / 256.0;
                ([from, 1.0 / by], [(from - self.mid) as f32, by as f32])
            };
        }
        (place, spans)
    }
}

/// Where the values of a feature with codes `lo..=hi` are from and to.
fn span(cuts: &[f64], ends: [f64; 2], [lo, hi]: [usize; 2]) -> [f64; 2] {
    let after = |c: usize| cuts.get(c).copied().unwrap_or(ends[1]);
    let from = lo.checked_sub(1).map_or(ends[0], after);
    [from, after(hi)].map(|v| v.max(ends[0]).min(ends[1]))
}

/// A feature of some rows.
struct Told<'a, T> {
    codes: &'a mut [u8],
    fine: Vec<u8>,
    cuts: Vec<f64>,
    look: Look,
    place: Place,
    spans: [[f32; 2]; 256],
    told: Option<T>,
}

/// What a feature is like once its cuts have moved.
#[derive(Clone)]
pub(super) struct Moved {
    cuts: Vec<f64>,
    place: Place,
    /// As [`Values`] has them.
    spans: [[f32; 2]; 256],
    means: [f32; 256],
}

impl Liner {
    /// The bins of `x` for the targets `y`, as [`Bins::for_targets`] has them, and what
    /// lines in them need. Where not all rows place the cuts, these are yet to be moved to
    /// the targets' jumps.
    pub fn with_bins(
        x: &Matrix,
        y: &[f64],
        max_bins: usize,
        kinds: &Kinds,
        rows: bool,
    ) -> Result<(Bins, Self)> {
        let y = Some(y).filter(|y| y.len() <= CUT_SAMPLE);
        let (cuts, held) = Bins::cuts_and(x, y, max_bins, kinds, Held::NONE, Held::of)?;
        Self::over(x, (cuts, kinds.clone()), held, rows, Shared(None))
    }

    /// The bins of `x` at the given cuts, which all members of a group have, and what
    /// lines in them need.
    pub fn at_cuts(
        x: &Matrix,
        (cuts, kinds): (Vec<Vec<f64>>, Kinds),
        shared: Shared<'_>,
    ) -> Result<(Bins, Self)> {
        let mut held = try_vec(cuts.len(), Held::NONE)?;
        each(x, &mut held, |f, values, held, _| {
            *held = Held::of(values, &cuts[f]);
        })?;
        Held::share(&mut held, shared)?;
        Self::over(x, (cuts, kinds), held, true, shared)
    }

    /// The bins of those rows of `x` that place its cuts, what lines in them need, and
    /// what `tell` makes of each feature's values there, their codes, its cuts and
    /// its place. No feature may be of categories.
    pub fn of_some<T: Send>(
        x: &Matrix,
        max_bins: usize,
        kinds: &Kinds,
        tell: impl Fn(&[f64], &[u8], &[f64], &Place) -> T + Sync,
    ) -> Result<(Bins, Self, Vec<T>)> {
        Bins::check(x, max_bins, kinds)?;
        let (n, d) = (x.rows().min(CUT_SAMPLE), x.cols());
        let mut cols = try_vec(n * d, 0u8)?;
        let mut all = Vec::with_capacity(d);
        for codes in cols.chunks_mut(n.max(1)) {
            let (place, spans) = Look::NONE.place(&[]);
            all.push(Told {
                codes,
                fine: try_vec(n, 0u8)?,
                cuts: Vec::new(),
                look: Look::NONE,
                place,
                spans,
                told: None,
            });
        }
        each(x, &mut all, |f, values, out, sorter| {
            out.cuts = kinds.cuts(f, values, None, max_bins, sorter);
            out.look = Look::new(&Held::of(values, &out.cuts), &out.cuts);
            (out.place, out.spans) = out.look.place(&out.cuts);
            let miss = (out.cuts.len() + 1) as u8;
            let finder = Finder::<512>::new(&out.cuts);
            let mut to = out.codes.chunks_mut(STEP).zip(out.fine.chunks_mut(STEP));
            sides(values, None, |v, _| {
                let (at, Some((codes, fine))) = (finder.place(v), to.next()) else {
                    return;
                };
                for ((c, v), at) in codes.iter_mut().zip(v).zip(&at) {
                    *c = if v.is_nan() { miss } else { *at as u8 };
                }
                // All of these values were looked at, so that none is odd.
                out.place.sort(v, &at, fine);
            });
            out.told = Some(tell(values, out.codes, &out.cuts, &out.place));
        })?;
        let mut out = Self::empty(n, d)?;
        let (mut cuts, mut told) = (Vec::with_capacity(d), Vec::with_capacity(d));
        for (f, c) in all.into_iter().enumerate() {
            out.look(f, &c.look);
            if c.place.parts(c.cuts.len()) {
                out.at.fine[f] = c.fine;
            }
            out.at.spans[f] = c.spans;
            out.places.push(Some(c.place));
            cuts.push(c.cuts);
            told.extend(c.told);
        }
        Ok((Bins::of_columns(n, cols, cuts, kinds.clone()), out, told))
    }

    fn empty(n: usize, d: usize) -> Result<Self> {
        Ok(Self {
            at: Values {
                mids: try_vec(d, 0.0)?,
                spans: try_vec(d, [[0.0f32; 2]; 256])?,
                fine: try_vec(d, Vec::new())?,
                means: try_vec(d, [0.0f32; 256])?,
            },
            ends: try_vec(d, [0.0; 2])?,
            least: try_vec(d, 0.0)?,
            places: Vec::new(),
            known: false,
            leaves: try_vec(n, 0u8)?,
            many: Vec::new(),
            sums: Vec::new(),
            draft: Draft::default(),
            sheet: even::Sheet::default(),
        })
    }

    /// Writes down what is known of feature `f`.
    fn look(&mut self, f: usize, look: &Look) {
        (self.at.mids[f], self.at.means[f]) = (look.mid, look.means);
        (self.ends[f], self.least[f]) = (look.ends, look.least);
    }

    fn over(
        x: &Matrix,
        (mut cuts, mut kinds): (Vec<Vec<f64>>, Kinds),
        held: Vec<Held>,
        rows: bool,
        shared: Shared<'_>,
    ) -> Result<(Bins, Self)> {
        let (n, d) = x.shape();
        let mut out = Self::empty(n, d)?;
        let mut looks: Vec<Look> = (held.iter().zip(&cuts))
            .map(|(held, cuts)| Look::new(held, cuts))
            .collect();
        for (f, look) in looks.iter().enumerate() {
            out.look(f, look);
        }
        loop {
            let mut inner = Inner {
                places: Vec::with_capacity(d),
                fine: std::mem::take(&mut out.at.fine),
                odd: (0..d * 256).map(|_| AtomicBool::new(false)).collect(),
            };
            for (f, cuts) in cuts.iter().enumerate() {
                inner.places.push(None);
                if kinds.is_cat(f) {
                    continue;
                }
                let (place, spans) = looks[f].place(cuts);
                if inner.fine[f].is_empty() && place.parts(cuts.len()) {
                    inner.fine[f] = try_vec(n, 0u8)?;
                }
                (inner.places[f], out.at.spans[f]) = (Some(place), spans);
            }
            let bins = Bins::with_places(x, cuts, kinds, rows, Some(&mut inner))?;
            (out.at.fine, out.places) = (inner.fine, inner.places);
            // Rows that were not looked at may have other values than a bin's only one.
            let mut odd = try_vec(inner.odd.len(), 0.0)?;
            for (to, o) in odd.iter_mut().zip(inner.odd) {
                *to = f64::from(u8::from(o.into_inner()));
            }
            shared.most(&mut odd)?;
            let mut again = false;
            let ones = looks.iter_mut().flat_map(|l| &mut l.ones);
            for (one, _) in ones.zip(&odd).filter(|o| *o.1 > 0.0) {
                again |= one.take().is_some();
            }
            if !again {
                return Ok((bins, out));
            }
            (cuts, kinds) = (bins.cuts, bins.kinds);
        }
    }

    /// Moves the cuts of `bins` to where the targets `y` of all their rows jump, as
    /// [`jumps`] says, and the rows with them.
    pub fn move_cuts(&mut self, bins: &mut Bins, y: &[f64]) -> Result<()> {
        let Some(scale) = Scale::of(y) else {
            return Ok(());
        };
        let marks = scale.marks(y)?;
        let mut fine = std::mem::take(&mut self.at.fine);
        let mut all = try_vec(bins.d, Ok(None))?;
        {
            let (this, cuts) = (&*self, &bins.cuts);
            let cols = bins.cols.par_chunks_mut(bins.n.max(1));
            (cols
                .zip(fine.par_iter_mut())
                .zip(all.par_iter_mut())
                .enumerate())
            .filter(|(_, ((_, fine), _))| !fine.is_empty())
            .for_each(|(f, ((codes, fine), out))| {
                *out = try_vec(jumps::PARTS, 0).and_then(|mut sums| {
                    let Some(sums) = sums.first_chunk_mut() else {
                        return Ok(None);
                    };
                    jumps::add(codes, fine, &marks, sums);
                    let Some((moved, ways)) = this.moved(&cuts[f], f, sums)? else {
                        return Ok(None);
                    };
                    jumps::send(codes, fine, &ways);
                    Ok(Some(moved))
                });
            });
        }
        self.at.fine = fine;
        for (f, moved) in all.into_iter().enumerate() {
            if let Some(moved) = moved? {
                self.take(f, moved, &mut bins.cuts[f]);
            }
        }
        Ok(())
    }

    /// What feature `f` is like once its `cuts` have moved by the `sums` of its parts,
    /// if any do, and where its values go.
    pub fn moved(
        &self,
        cuts: &[f64],
        f: usize,
        sums: &[u64; jumps::PARTS],
    ) -> Result<Option<(Moved, Vec<[u8; 2]>)>> {
        let Some(old) = self.place_of(f) else {
            return Ok(None);
        };
        let moves = jumps::moves(sums, cuts, old);
        if moves.is_empty() {
            return Ok(None);
        }
        let mut look = Look {
            mid: self.at.mids[f],
            ends: self.ends[f],
            least: self.least[f],
            means: self.at.means[f],
            ones: old.bins.map(|[only, by]| (by == 0.0).then_some(only)),
        };
        for m in &moves {
            look.ones[m.cut..m.cut + 2].fill(None);
        }
        let to = jumps::moved(cuts, &moves);
        let (place, spans) = look.place(&to);
        let ways = jumps::ways(&moves, cuts.len() + 1, old, &place)?;
        let mut held = [[0.0; 2]; 256];
        for (way, s) in ways.iter().zip(sums).filter(|s| *s.1 > 0) {
            let [c, q] = way.map(usize::from);
            let n = (s >> 32) as f64;
            held[c][0] += n;
            held[c][1] += n * f64::from(within(spans[c], q as u8));
        }
        for c in moves.iter().flat_map(|m| [m.cut, m.cut + 1]) {
            look.means[c] = (held[c][1] / held[c][0].max(1.0)) as f32;
        }
        let moved = Moved {
            cuts: to,
            place,
            spans,
            means: look.means,
        };
        Ok(Some((moved, ways)))
    }

    /// The features that have bins of more than one value and cuts between them.
    pub fn parted<'a>(&'a self, cuts: &'a [Vec<f64>]) -> impl Iterator<Item = usize> + 'a {
        let parts = |f: usize| (self.place_of(f)).is_some_and(|p| p.parts(cuts[f].len()));
        (0..cuts.len()).filter(move |&f| !cuts[f].is_empty() && parts(f))
    }

    /// Takes over what feature `f` is like now, and its `cuts`.
    pub fn take(&mut self, f: usize, moved: Moved, cuts: &mut Vec<f64>) {
        *cuts = moved.cuts;
        self.places[f] = Some(moved.place);
        (self.at.spans[f], self.at.means[f]) = (moved.spans, moved.means);
    }

    /// The line over all rows that takes the first Newton step, for the
    /// Hessian and gradient that `stat` gives of each row. `score` is where a
    /// score ends up whose rows' Newton step is the one given, and `sure` how
    /// much better than steps alone a line must be, as [`SURE`] says.
    ///
    /// Features whose slope may be noise stay out. So do those along which
    /// the targets jump: trees do better there without a line, which they
    /// would have to undo between the jumps. `halves` has the sums that tell, if
    /// `bins` are not those of all rows.
    pub fn whole(
        &self,
        bins: &Bins,
        lambda: f64,
        shared: Shared<'_>,
        stat: impl Fn(usize) -> [f32; 2] + Sync,
        (score, sure): (impl Fn(f64) -> f64, f64),
        halves: Option<Vec<f64>>,
    ) -> Result<Whole> {
        let halves = match halves {
            Some(h) => h,
            None => self.halves(bins, shared, &stat)?,
        };
        let on = self.straight(bins, &halves, score, sure);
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

    /// By feature, half of the rows and code: the sum of the Hessians, and what that of
    /// the gradients is less than 0.
    fn halves(
        &self,
        bins: &Bins,
        shared: Shared<'_>,
        stat: impl Fn(usize) -> [f32; 2] + Sync,
    ) -> Result<Vec<f64>> {
        let (n, d, count) = (bins.n, bins.d, bins.n.div_ceil(CHUNK));
        let blocks = par::block_count(count * CHUNK, HALVES * d).min(count.max(1));
        let mut parts = try_vec(blocks, Vec::new())?;
        for p in &mut parts {
            *p = try_vec(HALVES * d, 0.0f64)?;
        }
        par::blocks(&mut parts, count, 4 * d * CHUNK, |own, sums| {
            let mut stats = [[0.0f32; 2]; CHUNK];
            for q in own {
                let rows = q * CHUNK..n.min((q + 1) * CHUNK);
                let stats = &mut stats[..rows.len()];
                (stats.iter_mut().zip(rows.clone())).for_each(|(s, i)| *s = stat(i));
                let half = q % 2 * 512;
                for (f, sums) in sums.as_chunks_mut::<HALVES>().0.iter_mut().enumerate() {
                    let sums = sums[half..half + 512].as_chunks_mut::<2>().0;
                    for (&c, s) in bins.column(f)[rows.clone()].iter().zip(&*stats) {
                        let o = &mut sums[usize::from(c)];
                        o[0] += f64::from(s[0]);
                        o[1] -= f64::from(s[1]);
                    }
                }
            }
        });
        let mut sums = first(parts);
        shared.sum(&mut sums)?;
        Ok(sums)
    }

    /// The features that a line over all rows may take: amounts along which
    /// steps fitted to half the rows predict the other half clearly better on top
    /// of a line than without, and of those the ones that tell the most.
    fn straight(
        &self,
        bins: &Bins,
        halves: &[f64],
        score: impl Fn(f64) -> f64,
        sure: f64,
    ) -> Vec<usize> {
        let mut told: Vec<(f64, usize)> = Vec::new();
        for (f, sums) in halves.as_chunks::<HALVES>().0.iter().enumerate() {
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
            let line = left(a, b, sa) + left(b, a, sb);
            let bins = a.iter().filter(|p| p.0 > 0.0).count().max(1);
            if flat - line > sure * line / bins as f64 {
                told.push((ga + gb, f));
            }
        }
        if told.len() > WIDEST {
            told.sort_by(|a, b| b.0.total_cmp(&a.0));
            told.truncate(WIDEST);
        }
        let mut on: Vec<usize> = told.iter().map(|t| t.1).collect();
        on.sort_unstable();
        on
    }

    /// Sums over all rows of products of two columns, the lower triangle of
    /// 1, the features `on` and what is on the right, each by the Hessian's
    /// root; then the number of rows. Of many rows it takes some.
    fn products(
        &self,
        bins: &Bins,
        shared: Shared<'_>,
        on: &[usize],
        stat: impl Fn(usize) -> [f32; 2] + Sync,
    ) -> Result<Vec<f64>> {
        let (n, count) = (bins.n, bins.n.div_ceil(CHUNK));
        let m = on.len() + 2;
        let blocks = par::block_count(count * CHUNK, m * (m + CHUNK)).min(count.max(1));
        let mut parts = try_vec(blocks, (Vec::new(), Vec::new()))?;
        for p in &mut parts {
            *p = (try_vec(m * m + 1, 0.0f64)?, try_vec(m * CHUNK, 0.0f32)?);
        }
        par::blocks(
            &mut parts,
            count,
            (m * m / 16 + m) * CHUNK,
            |own, (sums, z)| {
                for at in own.map(|q| q * CHUNK) {
                    let rows = at..n.min(at + CHUNK);
                    let len = rows.len();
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
                        self.at.read_on(f, at, &bins.column(f)[rows.clone()], col);
                        col.iter_mut().zip(&*one).for_each(|(z, r)| *z *= r);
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
            },
        );
        let mut sums = first(parts.into_iter().map(|p| p.0).collect());
        shared.sum(&mut sums)?;
        Ok(sums)
    }

    /// Writes what a line over all rows says of the rows from `first` on.
    fn along(&self, line: &Whole, bins: &Bins, first: usize, out: &mut [f64]) {
        super::simd::wide(
            #[inline(always)]
            || {
                let mut z = [0.0f32; CHUNK];
                for (r, out) in out.chunks_mut(CHUNK).enumerate() {
                    let at = first + r * CHUNK;
                    out.fill(line.value);
                    for t in &line.terms {
                        let f = t.feature as usize;
                        let codes = &bins.column(f)[at..at + out.len()];
                        self.at.read_on(f, at, codes, &mut z);
                        for (o, z) in out.iter_mut().zip(&z) {
                            *o += t.slope * f64::from(*z);
                        }
                    }
                }
            },
        );
    }

    /// The loss of as many rows as place the cuts, where a row's score for each
    /// class is its `base` and `by` times what its line says. `loss` has that
    /// of one row by its scores.
    pub fn loss(
        &self,
        bins: &Bins,
        lines: &[Whole],
        by: f64,
        base: &[f64],
        shared: Shared<'_>,
        loss: impl Fn(&[f64], usize) -> f64 + Sync,
    ) -> Result<f64> {
        let (n, k) = (bins.n, lines.len());
        let count = runs(n);
        let blocks = par::block_count(count * CHUNK, k * (CHUNK + 1)).min(count.max(1));
        let mut parts = try_vec(blocks, (0.0, Vec::new(), Vec::new()))?;
        for (_, says, row) in &mut parts {
            (*says, *row) = (try_vec(k * CHUNK, 0.0)?, try_vec(k, 0.0)?);
        }
        par::blocks(
            &mut parts,
            count,
            32 * k * CHUNK,
            |own, (sum, says, row)| {
                for rows in own.map(|q| run(q, n)) {
                    for (says, line) in says.as_chunks_mut::<CHUNK>().0.iter_mut().zip(lines) {
                        self.along(line, bins, rows.start, &mut says[..rows.len()]);
                    }
                    for (j, i) in rows.enumerate() {
                        let of = says.as_chunks::<CHUNK>().0.iter().zip(base);
                        for (o, (says, base)) in row.iter_mut().zip(of) {
                            *o = base + by * says[j];
                        }
                        *sum += loss(row, i);
                    }
                }
            },
        );
        let mut sum = [parts.iter().map(|p| p.0).sum()];
        shared.sum(&mut sum)?;
        Ok(sum[0])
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
        let some = (CHUNK / run).max(1);
        par::rows(scores, width, 32 * run, |first, block| {
            let mut says = [0.0; CHUNK];
            for (c, block) in block.chunks_mut(some * width).enumerate() {
                let at = (first + c * some) * run;
                let rows = (block.len() / width * run).min(bins.n.saturating_sub(at));
                let says = &mut says[..rows.min(CHUNK)];
                self.along(line, bins, at, says);
                for (s, says) in block.chunks_exact_mut(width).zip(says.chunks(run)) {
                    for (j, v) in says.iter().enumerate() {
                        add(s, j, *v);
                    }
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

    /// Takes over the rows' `leaves` in the tree that is to be fitted next, which it
    /// need not find then.
    pub fn know(&mut self, leaves: &mut Vec<u8>) {
        std::mem::swap(&mut self.leaves, leaves);
        self.known = true;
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
        let mut draft = std::mem::take(&mut self.draft);
        let Draft {
            up,
            paths: at,
            lines,
        } = &mut draft;
        paths(t, up, at);
        let count = at.len();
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
            paths: at,
            known: std::mem::take(&mut self.known),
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
        lines.clear();
        let mut sums = std::mem::take(&mut self.sums);
        for (l, ((path, m), s)) in at.iter().zip(&mut sums).enumerate() {
            self.line(t, lines, bins, l, &path[..*m], s, [lambda, cap]);
        }
        self.sums = sums;
        t.lines = Some(lines.clone());
        self.draft = draft;
        Ok(())
    }

    /// The same where a device added the rows up: `sums` gives each leaf's sums
    /// for the features of its path, and `told` gets its line for them, as its
    /// value at the features' means over all rows and its slopes.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_from(
        &self,
        draft: &mut Draft,
        t: &mut Tree,
        bins: &Bins,
        lambda: f64,
        cap: f64,
        mut sums: impl FnMut(usize, &[u32]) -> Sums,
        mut told: impl FnMut(usize, &[u32], f64, &[f64]),
    ) {
        let Draft {
            up,
            paths: at,
            lines,
        } = draft;
        paths(t, up, at);
        lines.clear();
        for (l, (path, m)) in at.iter().enumerate() {
            let path = &path[..*m];
            let mut s = sums(l, path);
            let (w, mean) = self.line(t, lines, bins, l, path, &mut s, [lambda, cap]);
            let slopes = &w[1..=path.len()];
            let off: f64 = slopes.iter().zip(&mean[1..]).map(|(w, m)| w * m).sum();
            told(l, path, w[0] - off, slopes);
        }
        t.lines = Some(lines.clone());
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
        penalty: [f64; 2],
    ) -> Solution {
        let solved = self.solve(bins, path, s, penalty);
        self.give(t, lines, l, path, &solved);
        solved.line.unwrap_or_else(|| {
            let mut flat = ([0.0; D], [0.0; D]);
            flat.0[0] = t.values[l];
            flat
        })
    }

    /// Solves for the line of a leaf whose path splits on `path`, and whose rows add up
    /// to `s`.
    fn solve(&self, bins: &Bins, path: &[u32], s: &mut Sums, [lambda, cap]: [f64; 2]) -> Solved {
        let (mut least, mut wide) = ([0.0; D], [0.0; D]);
        let mut spans = [[0.0; 2]; MOST];
        for (q, &f) in path.iter().enumerate() {
            let f = f as usize;
            spans[q] = span(
                &bins.cuts[f],
                self.ends[f],
                [s.lo[q], s.hi[q]].map(usize::from),
            );
            least[q + 1] = self.least[f];
            wide[q + 1] = (spans[q][1] - spans[q][0]).max(0.0).powi(2) / 12.0;
        }
        let mut line = s.solve(path.len() + 1, lambda, &least, &wide);
        if let Some((w, mean)) = &mut line {
            // The furthest from 0 that the line may be in the leaf.
            let mut far = w[0].abs();
            for ((&f, span), (w, mean)) in path.iter().zip(&spans).zip(w.iter().zip(&*mean).skip(1))
            {
                let side = |v: f64| (v - self.at.mids[f as usize] - mean).abs();
                far += w.abs() * side(span[0]).max(side(span[1]));
            }
            if cap > 0.0 && far > cap {
                w.iter_mut().for_each(|w| *w *= cap / far);
            }
        }
        Solved { line, spans }
    }

    /// Gives leaf `l` of a tree the line found for it, if one was.
    fn give(&self, t: &mut Tree, lines: &mut Lines, l: usize, path: &[u32], solved: &Solved) {
        if let Some((w, mean)) = &solved.line {
            t.values[l] = w[0];
            for (q, (&f, [lo, hi])) in path.iter().zip(solved.spans).enumerate() {
                let (slope, mid) = (w[q + 1], self.at.mids[f as usize]);
                if slope != 0.0 {
                    lines.terms.push(Term {
                        feature: f,
                        slope,
                        mid: mid + mean[q + 1],
                        lo,
                        hi,
                        none: mid,
                    });
                }
            }
        }
        lines.starts.push(lines.terms.len() as u32);
    }

    /// What a device takes the features' values for: by feature the furthest
    /// from its mean, and by feature and code, as a share of that, where the bin
    /// starts and a 256th of its width, or its only value and 0.
    pub fn table(&self) -> Result<(Vec<f64>, Vec<[f32; 2]>)> {
        let d = self.at.spans.len();
        let mut tops = try_vec(d, 1.0f64)?;
        let mut table = try_vec(d * 256, [0.0f32; 2])?;
        for ((top, own), table) in
            (tops.iter_mut().zip(&self.at.spans)).zip(table.as_chunks_mut::<256>().0)
        {
            let far = own.iter().fold(0.0f32, |far, [from, by]| {
                far.max(from.abs()).max((from + 256.0 * by).abs())
            });
            if far > 0.0 {
                *top = f64::from(far);
            }
            for (o, own) in table.iter_mut().zip(own) {
                *o = own.map(|v| (f64::from(v) / *top) as f32);
            }
        }
        Ok((tops, table))
    }

    /// How values of feature `f` are put into 256ths of their bins, unless it is of
    /// categories.
    pub fn place_of(&self, f: usize) -> Option<&Place> {
        self.places.get(f)?.as_ref()
    }

    /// Which 256th of its bin each value of feature `f` is in; nothing where each
    /// bin has but one value.
    pub fn fine(&self, f: usize) -> &[u8] {
        &self.at.fine[f]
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

#[cfg(test)]
mod tests {
    use super::{Sums, D, NONE};

    /// A leaf's own value is the targets' mean where they agree, and less the more of
    /// it that noise would say as well.
    #[test]
    fn values_that_may_be_noise_count_for_less() {
        let value = |targets: &dyn Fn(usize) -> f64| {
            let y: Vec<f64> = (0..100).map(targets).collect();
            let (sum, squares) = (y.iter().sum::<f64>(), y.iter().map(|y| y * y).sum());
            let mut s = Sums {
                all: [100.0, -sum, squares, 100.0],
                ..NONE
            };
            (s.square[0][0], s.right[0]) = (100.0, -sum);
            s.solve(1, 0.0, &[0.0; D], &[0.0; D]).unwrap().0[0]
        };
        let sign = |i: usize| if i % 2 == 0 { 1.0 } else { -1.0 };
        assert!((value(&|i| 5.0 + sign(i)) - 5.0).abs() < 2e-3);
        // One of 100 is far from all others, and the mean is what it alone says.
        let wild = value(&|i| if i == 0 { 100.0 } else { sign(i) / 10.0 });
        assert!(wild > 0.0 && wild < 0.2, "{wild}");
        // A mean of a tenth in noise of 1 is none.
        assert_eq!(value(&|i| 0.05 + sign(i)), 0.0);
        assert_eq!(value(&|_| 0.0), 0.0);
    }
}

//! Boosting rounds on big tables: each tree's splits are chosen on a
//! weighted sample of the rows, its leaves' values taken from all of them.
//!
//! A split is chosen from sums over a node's rows, and past some hundred
//! thousand rows more of them hardly change which one wins. The sample is
//! drawn anew for every tree. A row is kept with a probability proportional
//! to the size of its statistics and weighted by the inverse, which makes
//! the variance of the sums least for the rows kept (*Minimal Variance
//! Sampling in Stochastic Gradient Boosting*, Ibragimov and Gusev,
//! NeurIPS 2019). A leaf's value is then exact, not an estimate.
//!
//! With the splits so cheap, reading the table is what is left, so a round
//! reads it only twice: once for the last trees' values, the gradients and
//! the draw, a cacheful of rows at a time, and once for every row's leaf
//! and the leaves' sums.

use super::bins::Bins;
use super::boost::{exp_neg, log_sum_exp, Obj};
use super::group::Shared;
use super::grow::{Tree, LEAF, NO_SET};
use super::linear::Liner;
use super::quant::TOO_LARGE;
use crate::error::Result;
use crate::ml::{par, try_vec};
use looma::prelude::*;

/// Rows handled together: a byte or a few a row stay in the fastest cache.
pub(super) const BLOCK: usize = 1 << 13;

/// Rows whose gradients are computed side by side. Scores and statistics
/// are stored so too: 64 rows of output 0, the same rows of output 1, and
/// on, which turns every step over them into vector instructions.
const SIDE: usize = 64;

/// Sixty-four rows of one output.
type Side<T> = [T; SIDE];

/// The most outputs a sampled round takes.
pub(super) const MAX_OUTPUTS: usize = 32;

/// Rows the draw's rate is set from.
const PROBE: usize = 4096;

/// The rounds' state. A round grows `groups` trees, each from the
/// statistics of `pairs` outputs: one tree of all, or one per output.
pub(super) struct Rounds {
    n: usize,
    k: usize,
    groups: usize,
    pairs: usize,
    /// By 64 rows, then by output.
    scores: Vec<Side<f64>>,
    /// By 64 rows, then by output its Hessians and its gradients.
    grads: Vec<Side<f32>>,
    /// Per group: the rows drawn, `n` places cut into blocks.
    picks: Vec<Vec<u32>>,
    /// Per group and block, how many rows were drawn.
    kept: Vec<u32>,
    /// Per group, where every row is in the last tree.
    places: Vec<Places>,
    /// The drawn rows of one group and their weighted statistics.
    pub rows: Vec<u32>,
    pub drawn: Vec<f32>,
    rates: Vec<Rate>,
}

/// Every row's node in a tree of at most 256 nodes, or its leaf in a larger
/// one, and what each adds to the row's scores.
#[derive(Default)]
struct Places {
    nodes: Vec<u8>,
    leaves: Vec<u32>,
    narrow: bool,
    /// Values by output, then by node or leaf, at least 256 an output;
    /// empty before the first tree.
    values: Vec<f64>,
}

impl Places {
    /// Adds the tree's values for rows `first..` to their scores of the
    /// group's outputs, `side`.
    #[inline(always)]
    fn add(&self, pairs: usize, first: usize, len: usize, side: &mut [Side<f64>]) {
        if self.values.is_empty() {
            return;
        }
        let each = self.values.len() / pairs;
        for (values, s) in self.values.chunks_exact(each).zip(side) {
            match (values.first_chunk::<256>(), self.narrow) {
                (Some(values), true) => {
                    for (s, &id) in s.iter_mut().zip(&self.nodes[first..first + len]) {
                        *s += values[usize::from(id)];
                    }
                }
                _ => {
                    for (s, &id) in s.iter_mut().zip(&self.leaves[first..first + len]) {
                        *s += values[id as usize];
                    }
                }
            }
        }
    }
}

/// How likely a row is drawn, by the size of its statistics.
#[derive(Clone, Copy, Default)]
struct Rate {
    /// What a squared Hessian counts next to a squared gradient.
    share: f32,
    /// The probability per unit of size, and the least any row has.
    per: f32,
    least: f32,
}

impl Rate {
    #[inline(always)]
    fn chance(self, square: f32) -> f32 {
        let p = square.sqrt() * self.per;
        if p > self.least {
            p
        } else {
            self.least
        }
    }

    /// A row's squared size, from its Hessian–gradient pairs.
    #[inline(always)]
    fn square(self, v: &[f32]) -> f32 {
        let mut s = 0.0;
        for p in v.as_chunks::<2>().0 {
            s += self.share * p[0] * p[0] + p[1] * p[1];
        }
        s
    }

    /// The rate that keeps about `want` of `n` rows, judged from the
    /// statistics of a few of them, `w` each.
    fn new(probe: &[f32], w: usize, want: usize, n: usize, sizes: &mut Vec<f32>) -> Self {
        let (mut hh, mut gg) = (0.0f64, 0.0f64);
        for p in probe.as_chunks::<2>().0 {
            hh += f64::from(p[0] * p[0]);
            gg += f64::from(p[1] * p[1]);
        }
        let mut rate = Self {
            share: if hh > 0.0 {
                (0.25 * gg / hh) as f32
            } else {
                0.0
            },
            per: 0.0,
            // Every row keeps some chance, so that no weight is huge.
            least: (0.1 * want as f64 / n as f64) as f32,
        };
        sizes.clear();
        sizes.extend(probe.chunks_exact(w).map(|v| rate.square(v).sqrt()));
        sizes.sort_unstable_by(|a, b| b.total_cmp(a));
        let goal = want as f64 * sizes.len() as f64 / n as f64;
        let mut rest: f64 = sizes.iter().map(|&v| f64::from(v)).sum();
        let mut sure = 0.0;
        for (k, &v) in sizes.iter().enumerate() {
            // With the k largest kept for sure, the others share the rest.
            if goal - k as f64 <= 1.0 {
                break;
            }
            sure = rest / (goal - k as f64);
            if f64::from(v) <= sure {
                break;
            }
            rest -= f64::from(v);
        }
        // Rows all of size 0 are drawn alike.
        if sure > 0.0 {
            rate.per = (1.0 / sure) as f32;
        } else {
            rate.least = (want as f64 / n as f64) as f32;
        }
        rate
    }
}

impl Rounds {
    /// State for `n` rows of `base.len()` outputs, starting at `base`; with
    /// `together` a round grows one tree for all outputs.
    pub fn new(n: usize, base: &[f64], together: bool) -> Result<Self> {
        let k = base.len();
        let groups = if together { 1 } else { k };
        let sides = n.div_ceil(SIDE).checked_mul(2 * k).ok_or(TOO_LARGE)?;
        let mut scores = try_vec(sides / 2, [0.0; SIDE])?;
        for row in scores.chunks_exact_mut(k) {
            for (s, &b) in row.iter_mut().zip(base) {
                *s = [b; SIDE];
            }
        }
        let mut picks = Vec::with_capacity(groups);
        let mut places = Vec::with_capacity(groups);
        for _ in 0..groups {
            picks.push(try_vec(n, 0u32)?);
            places.push(Places::default());
        }
        Ok(Self {
            n,
            k,
            groups,
            pairs: k / groups,
            scores,
            grads: try_vec(sides, [0.0; SIDE])?,
            picks,
            kept: try_vec(groups * n.div_ceil(BLOCK), 0)?,
            places,
            rows: Vec::new(),
            drawn: Vec::new(),
            rates: try_vec(groups, Rate::default())?,
        })
    }

    /// Starts a round: adds the last round's trees to the scores, takes the
    /// gradients, and draws about `want` rows for each group.
    pub fn start(&mut self, obj: Obj, y: &[f64], want: usize, seed: u64) -> Result<()> {
        let (n, k, w) = (self.n, self.k, 2 * self.pairs);
        // The rates, from rows spread evenly, their scores brought up to
        // date on the side.
        let runs = (n / SIDE).clamp(1, PROBE / SIDE);
        let mut probe = try_vec(runs * 2 * k, [0.0f32; SIDE])?;
        let mut rows = 0;
        for (r, out) in probe.chunks_exact_mut(2 * k).enumerate() {
            let side = r * (n / SIDE) / runs;
            let first = side * SIDE;
            let len = SIDE.min(n - first);
            let mut f = [[0.0; SIDE]; MAX_OUTPUTS];
            let f = &mut f[..k];
            f.copy_from_slice(&self.scores[side * k..(side + 1) * k]);
            for (p, f) in self.places.iter().zip(f.chunks_exact_mut(self.pairs)) {
                p.add(self.pairs, first, len, f);
            }
            gradients(obj, f, &y[first..first + len], out);
            rows += len;
        }
        let mut one = try_vec(rows * w, 0.0f32)?;
        let mut sizes = Vec::new();
        for (g, rate) in self.rates.iter_mut().enumerate() {
            for (i, o) in one.chunks_exact_mut(w).enumerate() {
                read(&probe, 2 * k, g * w, i, o);
            }
            *rate = Rate::new(&one, w, want, n, &mut sizes);
        }

        let mut scores = std::mem::take(&mut self.scores);
        let mut grads = std::mem::take(&mut self.grads);
        let mut picks = std::mem::take(&mut self.picks);
        let mut kept = std::mem::take(&mut self.kept);
        let blocks = n.div_ceil(BLOCK);
        {
            // Each block's own part of every buffer.
            let mut parts = Vec::with_capacity(blocks);
            let mut picked: Vec<_> = picks.iter_mut().map(|p| p.chunks_mut(BLOCK)).collect();
            for (((s, g), y), kept) in scores
                .chunks_mut(BLOCK / SIDE * k)
                .zip(grads.chunks_mut(BLOCK / SIDE * 2 * k))
                .zip(y.chunks(BLOCK))
                .zip(kept.chunks_mut(self.groups))
            {
                // In place for a few groups.
                let mut few: [&mut [u32]; 4] = Default::default();
                let mut more = Vec::new();
                let next = picked.iter_mut().filter_map(Iterator::next);
                if self.groups <= few.len() {
                    few.iter_mut().zip(next).for_each(|(o, p)| *o = p);
                } else {
                    more.extend(next);
                }
                parts.push((s, g, y, kept, few, more));
            }
            parts
                .par_iter_mut()
                .enumerate()
                .for_each(|(b, (s, g, y, kept, few, more))| {
                    let p = few.get_mut(..self.groups).unwrap_or(more);
                    self.block(obj, b * BLOCK, s, g, y, kept, p, seed as u32);
                });
        }
        self.scores = scores;
        self.grads = grads;
        self.picks = picks;
        self.kept = kept;
        Ok(())
    }

    /// [`start`](Self::start) for rows `first..first + y.len()`.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        obj: Obj,
        first: usize,
        scores: &mut [Side<f64>],
        grads: &mut [Side<f32>],
        y: &[f64],
        kept: &mut [u32],
        picks: &mut [&mut [u32]],
        seed: u32,
    ) {
        let (k, w) = (self.k, 2 * self.pairs);
        super::simd::wide(
            #[inline(always)]
            || {
                kept.fill(0);
                for (r, ((f, v), y)) in scores
                    .chunks_exact_mut(k)
                    .zip(grads.chunks_exact_mut(2 * k))
                    .zip(y.chunks(SIDE))
                    .enumerate()
                {
                    let first = first + r * SIDE;
                    for (p, f) in self.places.iter().zip(f.chunks_exact_mut(self.pairs)) {
                        p.add(self.pairs, first, y.len(), f);
                    }
                    gradients(obj, f, y, v);
                    // Heads or tails for every row at once, then the rows
                    // of the heads.
                    for (g, ((rate, kept), out)) in self
                        .rates
                        .iter()
                        .zip(&mut *kept)
                        .zip(&mut *picks)
                        .enumerate()
                    {
                        let mut square = [0.0f32; SIDE];
                        for hg in v[g * w..(g + 1) * w].as_chunks::<2>().0 {
                            for ((s, h), g) in square.iter_mut().zip(&hg[0]).zip(&hg[1]) {
                                *s += rate.share * h * h + g * g;
                            }
                        }
                        let seed = seed.wrapping_add((g as u32).wrapping_mul(0x6A09_E667));
                        let mut draw = [0u8; SIDE];
                        for (j, (d, &s)) in draw.iter_mut().zip(&square).enumerate() {
                            let u = hash(first as u32 + j as u32, seed) >> 9;
                            let u = f32::from_bits(0x3F80_0000 | u) - 1.0;
                            *d = u8::from(u < rate.chance(s));
                        }
                        let mut at = *kept as usize;
                        for (j, &d) in draw[..y.len()].iter().enumerate() {
                            out[at] = (first + j) as u32;
                            at += usize::from(d);
                        }
                        *kept = at as u32;
                    }
                }
            },
        );
    }

    /// Gathers group `g`'s drawn rows and their weighted statistics into
    /// `rows` and `drawn`.
    pub fn gather(&mut self, g: usize) -> Result<()> {
        let (k, w) = (self.k, 2 * self.pairs);
        let kept = self.kept.iter().skip(g).step_by(self.groups);
        self.rows.clear();
        self.rows
            .try_reserve(kept.clone().map(|&v| v as usize).sum())
            .map_err(|_| TOO_LARGE)?;
        for (b, &m) in kept.enumerate() {
            let at = b * BLOCK;
            self.rows
                .extend_from_slice(&self.picks[g][at..at + m as usize]);
        }
        let len = self.rows.len() * w;
        self.drawn
            .try_reserve(len.saturating_sub(self.drawn.len()))
            .map_err(|_| TOO_LARGE)?;
        self.drawn.resize(len, 0.0);
        let (rows, grads, rate) = (&self.rows, &self.grads, self.rates[g]);
        par::rows(&mut self.drawn, w, 8 * w, |first, block| {
            for (out, &i) in block.chunks_exact_mut(w).zip(&rows[first..]) {
                read(grads, 2 * k, g * w, i as usize, out);
                let by = 1.0 / rate.chance(rate.square(out)).min(1.0);
                for o in out {
                    *o *= by;
                }
            }
        });
        Ok(())
    }

    /// Finds every row's leaf in group `g`'s new tree and returns the
    /// leaves' sums of its statistics, as Hessian–gradient pairs.
    pub fn place(
        &mut self,
        g: usize,
        t: &Tree,
        bins: &Bins,
        shared: Shared<'_>,
    ) -> Result<Vec<f64>> {
        let (n, k, w) = (self.n, self.k, 2 * self.pairs);
        let place = &mut self.places[g];
        place.narrow = t.nodes.len() <= 256;
        if place.narrow && place.nodes.len() < n {
            place.nodes = try_vec(n, 0u8)?;
        }
        if !place.narrow && place.leaves.len() < n {
            place.leaves = try_vec(n, 0u32)?;
        }
        // Sums of some whole blocks at a time, few enough to hold and the
        // same whatever the cores, added in order.
        let blocks = n.div_ceil(BLOCK);
        let parts = blocks.min(64);
        let per = blocks.div_ceil(parts) * BLOCK;
        let slots = if place.narrow {
            t.nodes.len()
        } else {
            t.values.len() / t.width
        };
        let len = slots * w;
        let mut sums = try_vec(parts * len, 0.0f64)?;
        let grads = &self.grads[..];
        if place.narrow {
            place.nodes[..n]
                .par_chunks_mut(per)
                .zip(sums.par_chunks_mut(len))
                .enumerate()
                .for_each(|(p, (ids, sums))| {
                    for (b, ids) in ids.chunks_mut(BLOCK).enumerate() {
                        let first = p * per + b * BLOCK;
                        descend(t, bins, first, ids);
                        let grads = &grads[first / SIDE * 2 * k..];
                        for (ids, v) in ids.chunks(SIDE).zip(grads.chunks_exact(2 * k)) {
                            for (sums, v) in sums.chunks_exact_mut(slots).zip(&v[g * w..]) {
                                for (&id, &v) in ids.iter().zip(v) {
                                    sums[usize::from(id)] += f64::from(v);
                                }
                            }
                        }
                    }
                });
        } else {
            place.leaves[..n]
                .par_chunks_mut(per)
                .zip(sums.par_chunks_mut(len))
                .enumerate()
                .for_each(|(p, (ids, sums))| {
                    for (j, id) in ids.iter_mut().enumerate() {
                        let i = p * per + j;
                        let l = t.leaf_binned(bins, i);
                        *id = l as u32;
                        let v = &grads[i / SIDE * 2 * k + g * w..][..w];
                        for (sums, v) in sums.chunks_exact_mut(slots).zip(v) {
                            sums[l] += f64::from(v[i % SIDE]);
                        }
                    }
                });
        }
        let (all, rest) = sums.split_at_mut(len);
        for part in rest.chunks_exact(len) {
            for (a, v) in all.iter_mut().zip(part) {
                *a += v;
            }
        }
        // From sums by statistic, then by node, to pairs by leaf.
        let leaves = t.values.len() / t.width;
        let mut by_leaf = try_vec(leaves * w, 0.0)?;
        for (c, all) in all.chunks_exact(slots).enumerate() {
            for (at, &s) in all.iter().enumerate() {
                let l = match t.nodes.get(at) {
                    _ if !place.narrow => at,
                    Some(n) if n.feature == LEAF => n.left as usize,
                    _ => continue,
                };
                by_leaf[l * w + c] = s;
            }
        }
        shared.sum(&mut by_leaf)?;
        Ok(by_leaf)
    }

    /// Row `i`'s Hessian and gradient of output `c`.
    #[inline(always)]
    pub fn stat(&self, c: usize, i: usize) -> [f32; 2] {
        let v = &self.grads[i / SIDE * 2 * self.k + 2 * c..][..2];
        [v[0][i % SIDE], v[1][i % SIDE]]
    }

    /// Adds the tree that `liner` gave lines to output `c`'s scores.
    pub fn add_lines(&mut self, c: usize, t: &Tree, bins: &Bins, liner: &Liner) {
        // What the tree before added is in the scores by now.
        self.places[c].values.clear();
        liner.add_to(t, bins, &mut self.scores, self.k, SIDE, |s, j, v| {
            s[c][j] += v;
        });
    }

    /// Adds a line over all rows to output `c`'s scores.
    pub fn add_whole(&mut self, c: usize, line: &super::linear::Whole, bins: &Bins, liner: &Liner) {
        liner.add_whole(line, bins, &mut self.scores, self.k, SIDE, |s, j, v| {
            s[c][j] += v;
        });
    }

    /// Keeps the values of group `g`'s finished tree, which the next round
    /// adds to the scores.
    pub fn keep(&mut self, g: usize, t: &Tree) {
        let place = &mut self.places[g];
        let slots = if place.narrow {
            256
        } else {
            (t.values.len() / t.width).max(256)
        };
        place.values.clear();
        place.values.resize(slots * t.width, 0.0);
        for (c, values) in place.values.chunks_exact_mut(slots).enumerate() {
            if place.narrow {
                for (v, node) in values.iter_mut().zip(&t.nodes) {
                    if node.feature == LEAF {
                        *v = t.values(node.left as usize)[c];
                    }
                }
            } else {
                for (l, v) in values.iter_mut().take(t.values.len() / t.width).enumerate() {
                    *v = t.values(l)[c];
                }
            }
        }
    }

    /// Every row's scores so far, less `from`, output by output.
    pub fn scores(&self, from: f64) -> Result<Vec<f32>> {
        let (n, k) = (self.n, self.k);
        let len = n.checked_mul(k).ok_or(TOO_LARGE)?;
        let mut out = try_vec(len, 0.0f32)?;
        for (c, out) in out.chunks_exact_mut(n).enumerate() {
            let (place, at) = (&self.places[c / self.pairs], c % self.pairs);
            let each = place.values.len() / self.pairs;
            let values = &place.values[at * each..(at + 1) * each];
            for (i, o) in out.iter_mut().enumerate() {
                let node = match (values.is_empty(), place.narrow) {
                    (true, _) => None,
                    (_, true) => Some(usize::from(place.nodes[i])),
                    _ => Some(place.leaves[i] as usize),
                };
                let new = node.and_then(|l| values.get(l)).copied().unwrap_or(0.0);
                *o = (self.scores[i / SIDE * k + c][i % SIDE] + new - from) as f32;
            }
        }
        Ok(out)
    }

    /// Row `i`'s statistics of group `g`, in full precision, from the scores
    /// the round began with.
    pub fn row(&self, obj: Obj, y: &[f64], g: usize, i: usize, out: &mut [f64]) {
        let mut f = [0.0; MAX_OUTPUTS];
        let f = &mut f[..self.k];
        for (f, side) in f.iter_mut().zip(&self.scores[i / SIDE * self.k..]) {
            *f = side[i % SIDE];
        }
        let l = if self.k > 1 { log_sum_exp(f) } else { 0.0 };
        for (c, o) in (g * self.pairs..).zip(out.as_chunks_mut::<2>().0) {
            let (g, h) = obj.grad(f[c], y[i], c, l);
            *o = [h, g];
        }
    }
}

/// Row `i`'s statistics `at..at + out.len()` of `lanes` a row.
#[inline(always)]
fn read(grads: &[Side<f32>], lanes: usize, at: usize, i: usize, out: &mut [f32]) {
    let v = &grads[i / SIDE * lanes + at..][..out.len()];
    for (o, v) in out.iter_mut().zip(v) {
        *o = v[i % SIDE];
    }
}

/// The Hessians and gradients of up to 64 rows: `out` gets each output's
/// two in turn, from the outputs' scores and the rows' targets.
#[inline(always)]
fn gradients(obj: Obj, scores: &[Side<f64>], y: &[f64], out: &mut [Side<f32>]) {
    let mut target = [0.0; SIDE];
    target[..y.len()].copy_from_slice(y);
    let (out, _) = out.as_chunks_mut::<2>();
    match obj {
        Obj::Softmax(_) => {
            let mut top = [f64::NEG_INFINITY; SIDE];
            for f in scores {
                for (t, &v) in top.iter_mut().zip(f) {
                    *t = if v > *t { v } else { *t };
                }
            }
            let mut sum = [0.0f32; SIDE];
            for (o, f) in out.iter_mut().zip(scores) {
                for (((e, s), f), t) in o[1].iter_mut().zip(&mut sum).zip(f).zip(&top) {
                    *e = exp_neg((f - t) as f32);
                    *s += *e;
                }
            }
            for s in &mut sum {
                *s = 1.0 / *s;
            }
            for (c, [h, g]) in out.iter_mut().enumerate() {
                let c = c as f64;
                for (((h, g), s), y) in h.iter_mut().zip(g).zip(&sum).zip(&target) {
                    let p = *g * s;
                    let v = p * (1.0 - p);
                    *h = if v > 1e-16 { v } else { 1e-16 };
                    *g = p - if *y == c { 1.0 } else { 0.0 };
                }
            }
        }
        Obj::Squared => {
            for ([h, g], f) in out.iter_mut().zip(scores) {
                *h = [1.0; SIDE];
                for ((g, f), y) in g.iter_mut().zip(f).zip(&target) {
                    *g = (f - y) as f32;
                }
            }
        }
        Obj::Logistic(w) => {
            let w = w as f32;
            for ([h, g], f) in out.iter_mut().zip(scores) {
                for (((h, g), &f), &y) in h.iter_mut().zip(g).zip(f).zip(&target) {
                    // e^−|f|, so that nothing overflows.
                    let e = exp_neg(-(f.abs() as f32));
                    let far = 1.0 / (1.0 + e);
                    let near = e * far;
                    let (p, q) = if f >= 0.0 { (far, near) } else { (near, far) };
                    let one = y > 0.5;
                    let by = if one { w } else { 1.0 };
                    let v = by * far * near;
                    *h = if v > 1e-16 { v } else { 1e-16 };
                    *g = if one { -by * q } else { p };
                }
            }
        }
        _ => {
            for ([h, g], f) in out.iter_mut().zip(scores) {
                for (((h, g), &f), &y) in h.iter_mut().zip(g).zip(f).zip(y) {
                    let (gr, he) = obj.grad(f, y, 0, 0.0);
                    (*h, *g) = (he as f32, gr as f32);
                }
            }
        }
    }
}

/// A hash of `i` under `seed`, all of its bits well mixed.
#[inline(always)]
fn hash(i: u32, seed: u32) -> u32 {
    let mut z = i.wrapping_add(seed).wrapping_mul(0x9E37_79B9);
    z = (z ^ (z >> 15)).wrapping_mul(0x2C1B_3C6D);
    z = (z ^ (z >> 12)).wrapping_mul(0x297A_2D39);
    z ^ (z >> 15)
}

/// The nodes rows `first..` end at, one split at a time over all of them:
/// each is a few vector instructions for as many rows as a vector has
/// bytes, instead of a walk down the tree for every row.
pub(super) fn descend(t: &Tree, bins: &Bins, first: usize, ids: &mut [u8]) {
    super::simd::wide(
        #[inline(always)]
        || {
            ids.fill(0);
            // Children come after their parents.
            for (k, node) in t.nodes.iter().enumerate() {
                if node.feature == LEAF {
                    continue;
                }
                let f = node.feature as usize;
                let col = &bins.column(f)[first..first + ids.len()];
                let (k, l, r) = (k as u8, node.left as u8, node.right as u8);
                if node.set == NO_SET && !bins.kinds.missing[f] {
                    for (id, &c) in ids.iter_mut().zip(col) {
                        let to = if c <= node.bin { l } else { r };
                        *id = if *id == k { to } else { *id };
                    }
                } else {
                    for (id, &c) in ids.iter_mut().zip(col) {
                        if *id == k {
                            *id = if t.goes_left(bins, node, c) { l } else { r };
                        }
                    }
                }
            }
        },
    );
}

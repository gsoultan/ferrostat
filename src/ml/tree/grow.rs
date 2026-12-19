//! The tree grower shared by decision trees, random forests and gradient
//! boosting: histogram split search on binned features, best-first growth,
//! histogram subtraction for siblings, and parallel work across features.

use super::bins::{midpoint, Bins};
use super::group::Shared;
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{par, try_vec, with_scratch};
use crate::random::Rng;
use looma::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// At most this many row blocks per histogram build or partition.
const MAX_HIST_BLOCKS: usize = 64;

/// Rows per chunk when a partition runs in parallel.
const PARTITION_CHUNK: usize = 1 << 15;

/// What a tree optimizes. Each row carries `dim()` statistics, the first
/// being its weight (a count); a node's statistics are the sums over its
/// rows. A split's gain is `score(left) + score(right) − score(parent)`.
pub(crate) trait Criterion: Sync {
    /// Statistics per row, the weight first.
    fn dim(&self) -> usize;
    /// Values stored per leaf.
    fn leaf_width(&self) -> usize;
    /// How good a node is (higher is better), with its output bounded to
    /// `[lo, hi]` (only gradient boosting uses the bounds).
    fn score(&self, s: &[f64], lo: f64, hi: f64) -> f64;
    /// Whether a child with these statistics is allowed.
    fn valid(&self, s: &[f64]) -> bool;
    /// The leaf's output values.
    fn leaf(&self, s: &[f64], lo: f64, hi: f64, out: &mut [f64]);
    /// `+1`/`−1` if the output must rise/fall with feature `f`.
    fn monotone(&self, _f: usize) -> i8 {
        0
    }
    /// The leaf output used to enforce monotone constraints.
    fn weight(&self, _s: &[f64], _lo: f64, _hi: f64) -> f64 {
        0.0
    }
    /// Whether no split can improve the node (all its rows alike).
    fn pure(&self, _s: &[f64]) -> bool {
        false
    }
}

/// Growth limits.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GrowConfig {
    pub max_depth: usize,
    pub max_leaves: usize,
    /// Splits must gain more than this.
    pub min_gain: f64,
    /// Nodes with less weight than this are not split.
    pub min_split: f64,
    /// Features drawn at each node (0 means all of the tree's features).
    pub node_features: usize,
    /// Whether a split that gains exactly `min_gain` (such as the first
    /// split of an XOR pattern, which gains nothing) is still taken.
    pub allow_equal: bool,
    /// Bytes the open nodes' histograms may hold together. Past it, new
    /// nodes keep none and build theirs from their rows when split, so a
    /// forest's deep trees never hold more histograms than the table.
    pub hist_budget: usize,
}

/// The default [`GrowConfig::hist_budget`]: 64 MiB.
pub(crate) const HIST_BUDGET: usize = 64 << 20;

/// Marks a leaf in [`Node::feature`].
pub(crate) const LEAF: u32 = u32::MAX;

/// A node of a fitted tree. A leaf has `feature == LEAF` and keeps its leaf
/// index in `left`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Node {
    pub feature: u32,
    pub bin: u8,
    pub threshold: f64,
    pub left: u32,
    pub right: u32,
}

/// A fitted tree: nodes, and `width` values per leaf.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Tree {
    pub nodes: Vec<Node>,
    pub values: Vec<f64>,
    pub width: usize,
}

impl Tree {
    /// The leaf a raw row falls in.
    #[inline]
    pub fn leaf(&self, row: &[f64]) -> usize {
        let mut i = 0;
        loop {
            let n = &self.nodes[i];
            if n.feature == LEAF {
                return n.left as usize;
            }
            i = if row[n.feature as usize] <= n.threshold {
                n.left as usize
            } else {
                n.right as usize
            };
        }
    }

    /// The leaf training row `i` falls in, from its bin codes.
    #[inline]
    pub fn leaf_binned(&self, bins: &Bins, i: usize) -> usize {
        let mut k = 0;
        loop {
            let n = &self.nodes[k];
            if n.feature == LEAF {
                return n.left as usize;
            }
            k = if bins.cols[n.feature as usize * bins.n + i] <= n.bin {
                n.left as usize
            } else {
                n.right as usize
            };
        }
    }

    /// The values of leaf `l`.
    #[inline]
    pub fn values(&self, l: usize) -> &[f64] {
        &self.values[l * self.width..(l + 1) * self.width]
    }

    /// The depth of the deepest leaf (0 for a single leaf).
    pub fn depth(&self) -> usize {
        // Children always come after their parent.
        let mut depth = vec![0usize; self.nodes.len()];
        let mut max = 0;
        for (i, n) in self.nodes.iter().enumerate() {
            if n.feature != LEAF {
                let d = depth[i] + 1;
                depth[n.left as usize] = d;
                depth[n.right as usize] = d;
                max = max.max(d);
            }
        }
        max
    }

    /// Multiplies every leaf value by `s`.
    pub fn scale(&mut self, s: f64) {
        self.values.iter_mut().for_each(|v| *v *= s);
    }

    /// The values for a raw row.
    #[inline]
    pub fn predict(&self, row: &[f64]) -> &[f64] {
        self.values(self.leaf(row))
    }
}

/// Buffers reused across the trees one worker grows.
pub(crate) struct GrowWork {
    /// Row indices; each node owns a contiguous range.
    pub idx: Vec<u32>,
    scratch: Vec<u32>,
    pool: Vec<Vec<f64>>,
    best: Vec<(f64, usize)>,
    sampled: Vec<u32>,
    states: Vec<f64>,
}

impl GrowWork {
    pub fn new(n: usize, d: usize) -> Result<Self> {
        Ok(Self {
            idx: Vec::new(),
            scratch: try_vec(n, 0u32)?,
            pool: Vec::new(),
            best: try_vec(d, (0.0, 0))?,
            sampled: Vec::new(),
            states: Vec::new(),
        })
    }
}

/// A grown tree and, per leaf, its rows: `work.idx[start..end]`.
pub(crate) struct Grown {
    pub tree: Tree,
    pub leaf_rows: Vec<(usize, usize)>,
}

struct Split {
    gain: f64,
    feature: usize,
    bin: usize,
    left: Vec<f64>,
}

struct Cand {
    node: usize,
    start: usize,
    end: usize,
    depth: usize,
    sums: Vec<f64>,
    /// Rows in the node: the group's, when sums are shared.
    count: f64,
    lo: f64,
    hi: f64,
    /// Histograms over the tree's features (subtraction mode only).
    hist: Option<Vec<f64>>,
    split: Option<Split>,
}

/// Grows trees on a binned table with per-row statistics.
pub(crate) struct Grower<'a, C: Criterion> {
    pub bins: &'a Bins,
    /// `n × dim` row statistics, row-major.
    pub stats: &'a [f64],
    pub crit: &'a C,
    /// The raw rows, when thresholds should sit midway between the node's
    /// own values on either side of the split, as exact CART places them;
    /// without them thresholds are the bin edges.
    pub raw: Option<&'a Matrix>,
    pub config: GrowConfig,
    /// The group histograms and node sums are added up across.
    pub shared: Shared<'a>,
}

impl<C: Criterion> Grower<'_, C> {
    /// Grows one tree on `rows` using `features`, adding each split's gain
    /// to `importance[feature]`.
    pub fn grow(
        &self,
        rows: &[u32],
        features: &[u32],
        rng: &mut Rng,
        importance: &mut [f64],
        work: &mut GrowWork,
    ) -> Result<Grown> {
        let dim = self.crit.dim();
        let width = self.crit.leaf_width();
        work.idx.clear();
        work.idx
            .try_reserve(rows.len())
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        work.idx.extend_from_slice(rows);
        let subtract =
            self.config.node_features == 0 || self.config.node_features >= features.len();
        let hist_len = features.len() * self.bins.max_bins * dim;
        // How many open nodes may keep a histogram (at least the two
        // children of one split, so subtraction always works on a level).
        let max_held = (self.config.hist_budget / (hist_len.max(1) * 8)).max(2);
        let mut held = 0usize;

        let mut sums = try_vec(dim, 0.0)?;
        for &i in &work.idx {
            let s = &self.stats[i as usize * dim..(i as usize + 1) * dim];
            for (t, v) in sums.iter_mut().zip(s) {
                *t += v;
            }
        }
        let mut count = [work.idx.len() as f64];
        self.shared.sum(&mut sums)?;
        self.shared.sum(&mut count)?;
        let mut nodes = vec![Node {
            feature: LEAF,
            bin: 0,
            threshold: 0.0,
            left: 0,
            right: 0,
        }];
        let mut root = Cand {
            node: 0,
            start: 0,
            end: work.idx.len(),
            depth: 0,
            sums,
            count: count[0].round(),
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            hist: None,
            split: None,
        };
        if subtract {
            let mut h = take_buf(&mut work.pool, hist_len)?;
            self.hist(
                &work.idx[root.start..root.end],
                features,
                &mut h,
                &mut work.states,
            )?;
            root.hist = Some(h);
        }
        self.evaluate(&mut root, features, rng, work)?;
        if root.hist.is_some() {
            held += 1;
        }
        let mut open = vec![root];
        let mut done: Vec<Cand> = Vec::new();
        loop {
            if open.len() + done.len() >= self.config.max_leaves {
                break;
            }
            // The open node with the best split (first on ties).
            let mut pick: Option<usize> = None;
            for (k, c) in open.iter().enumerate() {
                if let Some(s) = &c.split {
                    if pick.is_none_or(|p| open[p].split.as_ref().is_none_or(|ps| s.gain > ps.gain))
                    {
                        pick = Some(k);
                    }
                }
            }
            let Some(k) = pick else { break };
            let mut c = open.swap_remove(k);
            if c.hist.is_some() {
                held -= 1;
            }
            let Some(split) = c.split.take() else { break };
            let mid = self.partition(work, c.start, c.end, split.feature, split.bin);
            let mut counts = [(mid - c.start) as f64, (c.end - mid) as f64];
            self.shared.sum(&mut counts)?;
            importance[split.feature] += split.gain;
            let (left_node, right_node) = (nodes.len(), nodes.len() + 1);
            nodes[c.node] = Node {
                feature: split.feature as u32,
                bin: split.bin as u8,
                threshold: match self.raw {
                    Some(x) => {
                        let f = split.feature;
                        let below = work.idx[c.start..mid].iter().map(|&i| x[(i as usize, f)]);
                        let above = work.idx[mid..c.end].iter().map(|&i| x[(i as usize, f)]);
                        midpoint(
                            below.fold(f64::NEG_INFINITY, f64::max),
                            above.fold(f64::INFINITY, f64::min),
                        )
                    }
                    None => self.bins.cuts[split.feature][split.bin],
                },
                left: left_node as u32,
                right: right_node as u32,
            };
            nodes.push(nodes[c.node]);
            nodes.push(nodes[c.node]);
            let mut right_sums = c.sums.clone();
            for (r, l) in right_sums.iter_mut().zip(&split.left) {
                *r -= l;
            }
            right_sums[0] = right_sums[0].max(0.0);
            // Monotone constraints narrow the children's output bounds.
            let (mut l_lo, mut l_hi, mut r_lo, mut r_hi) = (c.lo, c.hi, c.lo, c.hi);
            let m = self.crit.monotone(split.feature);
            if m != 0 {
                let wl = self.crit.weight(&split.left, c.lo, c.hi);
                let wr = self.crit.weight(&right_sums, c.lo, c.hi);
                let midw = 0.5 * (wl + wr);
                if m > 0 {
                    l_hi = midw;
                    r_lo = midw;
                } else {
                    l_lo = midw;
                    r_hi = midw;
                }
            }
            let mut left = Cand {
                node: left_node,
                start: c.start,
                end: mid,
                depth: c.depth + 1,
                sums: split.left,
                count: counts[0].round(),
                lo: l_lo,
                hi: l_hi,
                hist: None,
                split: None,
            };
            let mut right = Cand {
                node: right_node,
                start: mid,
                end: c.end,
                depth: c.depth + 1,
                sums: right_sums,
                count: counts[1].round(),
                lo: r_lo,
                hi: r_hi,
                hist: None,
                split: None,
            };
            if let Some(mut parent_hist) = c.hist.take() {
                let need = self.splittable(&left) || self.splittable(&right);
                if need {
                    // Build the smaller child, derive the larger by
                    // subtraction from the parent.
                    let mut small = take_buf(&mut work.pool, hist_len)?;
                    let left_smaller = left.count <= right.count;
                    let (s, e) = if left_smaller {
                        (left.start, left.end)
                    } else {
                        (right.start, right.end)
                    };
                    self.hist(&work.idx[s..e], features, &mut small, &mut work.states)?;
                    for (p, v) in parent_hist.iter_mut().zip(&small) {
                        *p -= v;
                    }
                    if left_smaller {
                        left.hist = Some(small);
                        right.hist = Some(parent_hist);
                    } else {
                        right.hist = Some(small);
                        left.hist = Some(parent_hist);
                    }
                } else {
                    work.pool.push(parent_hist);
                }
            }
            for mut child in [left, right] {
                self.evaluate(&mut child, features, rng, work)?;
                if child.split.is_some() {
                    if child.hist.is_some() {
                        if held >= max_held {
                            // Over budget: free it; the node's children
                            // will be histogrammed from their rows.
                            child.hist = None;
                        } else {
                            held += 1;
                        }
                    }
                    open.push(child);
                } else {
                    if let Some(h) = child.hist.take() {
                        work.pool.push(h);
                    }
                    done.push(child);
                }
            }
        }
        for mut c in open {
            if let Some(h) = c.hist.take() {
                work.pool.push(h);
            }
            done.push(c);
        }
        // Leaves, in a fixed order: by node index.
        done.sort_by_key(|c| c.node);
        let mut values = try_vec(done.len() * width, 0.0)?;
        let mut leaf_rows = Vec::with_capacity(done.len());
        for (l, c) in done.iter().enumerate() {
            self.crit
                .leaf(&c.sums, c.lo, c.hi, &mut values[l * width..(l + 1) * width]);
            nodes[c.node] = Node {
                feature: LEAF,
                bin: 0,
                threshold: 0.0,
                left: l as u32,
                right: 0,
            };
            leaf_rows.push((c.start, c.end));
        }
        Ok(Grown {
            tree: Tree {
                nodes,
                values,
                width,
            },
            leaf_rows,
        })
    }

    fn splittable(&self, c: &Cand) -> bool {
        c.depth < self.config.max_depth
            && c.sums[0] >= self.config.min_split
            && c.count >= 2.0
            && !self.crit.pure(&c.sums)
    }

    /// Finds the node's best split, if it may split and one gains enough.
    fn evaluate(
        &self,
        c: &mut Cand,
        features: &[u32],
        rng: &mut Rng,
        work: &mut GrowWork,
    ) -> Result<()> {
        c.split = None;
        if !self.splittable(c) {
            return Ok(());
        }
        if let Some(h) = c.hist.take() {
            c.split = self.search(c, features, &h, &mut work.best)?;
            c.hist = Some(h);
            return Ok(());
        }
        let subtract =
            self.config.node_features == 0 || self.config.node_features >= features.len();
        if subtract {
            // A node whose parent kept no histogram (over the budget):
            // build its own over every feature, and keep it for its
            // children's subtraction.
            let mut h = take_buf(
                &mut work.pool,
                features.len() * self.bins.max_bins * self.crit.dim(),
            )?;
            self.hist(
                &work.idx[c.start..c.end],
                features,
                &mut h,
                &mut work.states,
            )?;
            c.split = self.search(c, features, &h, &mut work.best)?;
            c.hist = Some(h);
            return Ok(());
        }
        // Draw this node's features, then histogram only those.
        let k = self.config.node_features.min(features.len());
        let mut sampled = std::mem::take(&mut work.sampled);
        sampled.clear();
        sampled.extend_from_slice(features);
        for j in 0..k {
            let r = j + (rng.next_u64() % (sampled.len() - j) as u64) as usize;
            sampled.swap(j, r);
        }
        sampled.truncate(k);
        sampled.sort_unstable();
        let mut h = take_buf(&mut work.pool, k * self.bins.max_bins * self.crit.dim())?;
        if let Err(e) = self.hist(
            &work.idx[c.start..c.end],
            &sampled,
            &mut h,
            &mut work.states,
        ) {
            work.sampled = sampled;
            return Err(e);
        }
        let found = self.search(c, &sampled, &h, &mut work.best);
        work.pool.push(h);
        work.sampled = sampled;
        c.split = found?;
        Ok(())
    }

    /// The best split over `feats`, whose histograms are in `hist`.
    fn search(
        &self,
        c: &Cand,
        feats: &[u32],
        hist: &[f64],
        best: &mut [(f64, usize)],
    ) -> Result<Option<Split>> {
        let dim = self.crit.dim();
        let b = self.bins.max_bins;
        let parent = self.crit.score(&c.sums, c.lo, c.hi);
        let best = &mut best[..feats.len()];
        let cuts = &self.bins.cuts;
        let crit = self.crit;
        let sums = &c.sums;
        let (lo, hi) = (c.lo, c.hi);
        let empty = 1e-12 * c.sums[0].abs();
        par::rows(best, 1, b * dim * 2, |first, block| {
            for (j, out) in block.iter_mut().enumerate() {
                let pos = first + j;
                let f = feats[pos] as usize;
                let nb = cuts[f].len() + 1;
                let h = &hist[pos * b * dim..(pos + 1) * b * dim];
                *out = with_scratch(2 * dim, 0.0, |buf| {
                    let (left, right) = buf.split_at_mut(dim);
                    let mut best = (f64::NEG_INFINITY, 0);
                    let m = crit.monotone(f);
                    for bin in 0..nb.saturating_sub(1) {
                        let blk = &h[bin * dim..(bin + 1) * dim];
                        // An empty bin leaves the split as it was at the
                        // previous bin, which has already been scored.
                        if blk.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        for (l, v) in left.iter_mut().zip(blk) {
                            *l += v;
                        }
                        for ((r, s), l) in right.iter_mut().zip(sums).zip(left.iter()) {
                            *r = s - l;
                        }
                        // An empty side (up to rounding from subtraction)
                        // is no split.
                        if left[0] <= empty
                            || right[0] <= empty
                            || !crit.valid(left)
                            || !crit.valid(right)
                        {
                            continue;
                        }
                        if m != 0 {
                            let wl = crit.weight(left, lo, hi);
                            let wr = crit.weight(right, lo, hi);
                            if (m > 0 && wl > wr) || (m < 0 && wl < wr) {
                                continue;
                            }
                        }
                        let gain = crit.score(left, lo, hi) + crit.score(right, lo, hi) - parent;
                        if gain > best.0 {
                            best = (gain, bin);
                        }
                    }
                    best
                })
                .unwrap_or((f64::NEG_INFINITY, 0));
            }
        });
        // Rounding can leave a zero-gain split a hair below zero.
        let floor = if self.config.allow_equal {
            self.config.min_gain - 1e-12 * (1.0 + parent.abs())
        } else {
            self.config.min_gain
        };
        let mut pick: Option<(f64, usize, usize)> = None;
        for (pos, &(gain, bin)) in best.iter().enumerate() {
            if gain > floor && gain.is_finite() && pick.is_none_or(|p| gain > p.0) {
                pick = Some((gain, pos, bin));
            }
        }
        let Some((gain, pos, bin)) = pick else {
            return Ok(None);
        };
        let mut left = try_vec(dim, 0.0)?;
        let h = &hist[pos * b * dim..(pos + 1) * b * dim];
        for k in 0..=bin {
            for (l, v) in left.iter_mut().zip(&h[k * dim..(k + 1) * dim]) {
                *l += v;
            }
        }
        Ok(Some(Split {
            gain,
            feature: feats[pos] as usize,
            bin,
            left,
        }))
    }

    /// Histograms of the statistics of `rows` over `features`, one block of
    /// `max_bins × dim` per feature.
    ///
    /// Row-wise, as LightGBM and XGBoost build them: each row's statistics
    /// and codes are read once for all features. The rows are cut into a
    /// fixed number of blocks (it depends only on the row count and the
    /// histogram size, never on the thread count), each block fills its own
    /// histogram in parallel, and the blocks are summed in order, so the
    /// result is the same on any machine.
    /// [`build_hist`](Self::build_hist), added up across the group.
    fn hist(
        &self,
        rows: &[u32],
        features: &[u32],
        hist: &mut [f64],
        states: &mut Vec<f64>,
    ) -> Result<()> {
        self.build_hist(rows, features, hist, states)?;
        self.shared.sum(hist)
    }

    fn build_hist(
        &self,
        rows: &[u32],
        features: &[u32],
        hist: &mut [f64],
        states: &mut Vec<f64>,
    ) -> Result<()> {
        let hl = hist.len();
        let m = rows.len();
        // Each block's pass must outweigh zeroing and summing its own
        // histogram: at least 8 updates per histogram slot.
        let blocks = (m.saturating_mul(features.len()) / hl.saturating_mul(8).max(1))
            .clamp(1, MAX_HIST_BLOCKS);
        let work_per_row = features.len() * self.crit.dim();
        if blocks <= 1 {
            self.fill(rows, features, hist);
            return Ok(());
        }
        let len = blocks * hl;
        if states.len() < len {
            states
                .try_reserve(len - states.len())
                .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
            states.resize(len, 0.0);
        }
        let states = &mut states[..len];
        par::rows(states, hl, m / blocks * work_per_row, |first, chunk| {
            for (j, h) in chunk.chunks_exact_mut(hl).enumerate() {
                self.fill(&rows[par::block_range(first + j, m, blocks)], features, h);
            }
        });
        let states = &states[..];
        par::rows(hist, 1, blocks, |first, out| {
            for (j, o) in out.iter_mut().enumerate() {
                let k = first + j;
                let mut s = 0.0;
                for b in 0..blocks {
                    s += states[b * hl + k];
                }
                *o = s;
            }
        });
        Ok(())
    }

    /// Sets `hist` to the histograms of `rows` (one thread).
    fn fill(&self, rows: &[u32], features: &[u32], hist: &mut [f64]) {
        hist.iter_mut().for_each(|v| *v = 0.0);
        let all = features.len() == self.bins.d;
        match self.crit.dim() {
            2 => self.fill_dim::<2>(rows, features, all, hist),
            3 => self.fill_dim::<3>(rows, features, all, hist),
            4 => self.fill_dim::<4>(rows, features, all, hist),
            dim => {
                let (b, d) = (self.bins.max_bins, self.bins.d);
                for &i in rows {
                    let i = i as usize;
                    let s = &self.stats[i * dim..(i + 1) * dim];
                    let codes = &self.bins.codes[i * d..(i + 1) * d];
                    for (pos, &f) in features.iter().enumerate() {
                        let at = (pos * b + codes[f as usize] as usize) * dim;
                        for (t, v) in hist[at..at + dim].iter_mut().zip(s) {
                            *t += v;
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn fill_dim<const D: usize>(
        &self,
        rows: &[u32],
        features: &[u32],
        all: bool,
        hist: &mut [f64],
    ) {
        let (b, d) = (self.bins.max_bins, self.bins.d);
        let (h, _) = hist.as_chunks_mut::<D>();
        let (stats, _) = self.stats.as_chunks::<D>();
        for &i in rows {
            let i = i as usize;
            let s = stats[i];
            let codes = &self.bins.codes[i * d..(i + 1) * d];
            if all {
                for (pos, &c) in codes.iter().enumerate() {
                    let t = &mut h[pos * b + c as usize];
                    for k in 0..D {
                        t[k] += s[k];
                    }
                }
            } else {
                for (pos, &f) in features.iter().enumerate() {
                    let t = &mut h[pos * b + codes[f as usize] as usize];
                    for k in 0..D {
                        t[k] += s[k];
                    }
                }
            }
        }
    }

    /// Stable partition of `idx[start..end]` into rows with
    /// `bin(feature) ≤ bin` then the rest; returns the boundary. Large
    /// ranges are cut into chunks partitioned in parallel, then joined.
    fn partition(
        &self,
        work: &mut GrowWork,
        start: usize,
        end: usize,
        feature: usize,
        bin: usize,
    ) -> usize {
        let col = self.bins.column(feature);
        let m = end - start;
        let goes_left = |i: u32| col[i as usize] as usize <= bin;
        let chunks = (m / PARTITION_CHUNK).clamp(1, MAX_HIST_BLOCKS);
        if chunks == 1 || looma::current_num_threads() <= 1 {
            let mut write = start;
            let mut spill = 0;
            for k in start..end {
                let i = work.idx[k];
                if goes_left(i) {
                    work.idx[write] = i;
                    write += 1;
                } else {
                    work.scratch[spill] = i;
                    spill += 1;
                }
            }
            work.idx[write..end].copy_from_slice(&work.scratch[..spill]);
            return write;
        }
        // Each chunk writes its left rows then its right rows into its
        // part of the scratch buffer and records how many went left.
        let len = m.div_ceil(chunks);
        let lefts: [AtomicUsize; MAX_HIST_BLOCKS] =
            [const { AtomicUsize::new(0) }; MAX_HIST_BLOCKS];
        let src = &work.idx[start..end];
        work.scratch[..m]
            .par_chunks_mut(len)
            .enumerate()
            .for_each(|(c, out)| {
                let part = &src[c * len..c * len + out.len()];
                let mut l = 0;
                let mut r = out.len();
                for &i in part {
                    if goes_left(i) {
                        out[l] = i;
                        l += 1;
                    } else {
                        r -= 1;
                        out[r] = i;
                    }
                }
                // Rights were written back to front; restore their order.
                out[l..].reverse();
                lefts[c].store(l, Ordering::Relaxed);
            });
        let mut left_at = start;
        let total_left: usize = lefts.iter().map(|a| a.load(Ordering::Relaxed)).sum();
        let mut right_at = start + total_left;
        for (c, out) in work.scratch[..m].chunks(len).enumerate() {
            let l = lefts[c].load(Ordering::Relaxed);
            work.idx[left_at..left_at + l].copy_from_slice(&out[..l]);
            work.idx[right_at..right_at + out.len() - l].copy_from_slice(&out[l..]);
            left_at += l;
            right_at += out.len() - l;
        }
        start + total_left
    }
}

/// A zeroed buffer of `len` values from the pool, or a new one.
fn take_buf(pool: &mut Vec<Vec<f64>>, len: usize) -> Result<Vec<f64>> {
    match pool.pop() {
        Some(mut b) => {
            b.clear();
            b.try_reserve(len)
                .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
            b.resize(len, 0.0);
            Ok(b)
        }
        None => try_vec(len, 0.0),
    }
}

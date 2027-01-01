//! The tree grower shared by decision trees, random forests and gradient
//! boosting: histogram split search on binned features, best-first growth,
//! histogram subtraction for siblings, and parallel work across features.

use super::bins::{midpoint, Bins};
use super::group::Shared;
use super::linear::Lines;
use super::walk::Steps;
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
    /// Set when a node's score is no more than the sum over its Hessian–
    /// gradient pairs of `g² / (h + λ)`, which a search can take many bins
    /// at a time.
    fn ridge(&self) -> Option<Ridge> {
        None
    }
    /// The ridge that a look at pairs of features scores by; `None` takes
    /// no look.
    fn look(&self) -> Option<Ridge> {
        None
    }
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
    /// How many orders of a node's categories a split on categories tries.
    fn orders(&self) -> usize {
        1
    }
    /// The key category statistics `s` sort by in order `o`: the best
    /// split into a set and the rest is a cut of that order (Fisher, 1958,
    /// for one output). By default the mean of the second statistic.
    fn cat_key(&self, s: &[f64], _o: usize) -> f64 {
        if s[0] > 0.0 {
            s[1] / s[0]
        } else {
            0.0
        }
    }
}

/// See [`Criterion::ridge`].
#[derive(Clone, Copy)]
pub(crate) struct Ridge {
    pub lambda: f64,
    /// The least Hessian, summed over the pairs, of a child.
    pub least: f64,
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
    /// The fraction of the tree's features each depth may use, drawn once
    /// per depth (XGBoost's `colsample_bylevel`); 1 draws none.
    pub level_frac: f64,
    /// With `level_frac` below 1, the fraction of a depth's features each
    /// node considers (XGBoost's `colsample_bynode`).
    pub node_frac: f64,
    /// Whether all nodes of a level split on the same question.
    pub even: bool,
}

/// The default [`GrowConfig::hist_budget`]: 64 MiB.
pub(crate) const HIST_BUDGET: usize = 64 << 20;

/// Marks a leaf in [`Node::feature`].
pub(crate) const LEAF: u32 = u32::MAX;

/// Marks a node that splits on a threshold in [`Node::set`].
pub(crate) const NO_SET: u16 = u16::MAX;

/// A node of a fitted tree. A leaf has `feature == LEAF` and keeps its leaf
/// index in `left`. A split on a threshold sends `value ≤ threshold` left;
/// a split on categories (`set` is not [`NO_SET`]; `threshold` is unused,
/// −∞) sends the categories of its set left. Missing values (NaN) go left when
/// `miss_left`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Node {
    pub feature: u32,
    pub bin: u8,
    pub miss_left: bool,
    pub set: u16,
    pub threshold: f64,
    pub left: u32,
    pub right: u32,
}

// Three nodes to a 64-byte cache line and a bit: walking trees is bound by
// memory.
const _: () = assert!(std::mem::size_of::<Node>() == 24);

impl Node {
    /// A leaf holding leaf index `l`.
    pub const fn leaf(l: u32) -> Self {
        Self {
            feature: LEAF,
            bin: 0,
            miss_left: false,
            set: NO_SET,
            threshold: 0.0,
            left: l,
            right: 0,
        }
    }
}

/// The categories a node sends left, as bits by code. With `width` above
/// 0 the feature is the first of `width` one-hot columns, category `c`
/// being column `feature + c` set (above 0.5).
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct CatSet {
    pub bits: Vec<u64>,
    pub width: u32,
}

impl CatSet {
    /// Whether category `c` is in the set.
    #[inline]
    pub fn has(&self, c: usize) -> bool {
        self.bits
            .get(c >> 6)
            .is_some_and(|w| w >> (c & 63) & 1 == 1)
    }

    /// The category of `row` read from column `f`: `None` when missing, a
    /// code past every set (so not in it) when not a category code.
    #[inline]
    pub fn code(&self, row: &[f64], f: usize) -> Option<usize> {
        if self.width > 0 {
            let w = self.width as usize;
            return row
                .get(f..f + w)
                .and_then(|r| r.iter().position(|&v| v > 0.5));
        }
        let v = row[f];
        if v.is_nan() {
            None
        } else if v >= 0.0 && v < (1u64 << 32) as f64 && v == v.trunc() {
            Some(v as usize)
        } else {
            Some(usize::MAX)
        }
    }
}

/// A fitted tree: nodes, `width` values per leaf, and the category sets of
/// its category splits.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Tree {
    pub nodes: Vec<Node>,
    pub values: Vec<f64>,
    pub width: usize,
    pub sets: Vec<CatSet>,
    /// No category split and no node sending missing values left, so the
    /// walk is one compare a node.
    pub plain: bool,
    /// The nodes for walking many rows at once.
    pub walk: Steps,
    /// Lines that the leaves of width 1 add to their values.
    pub lines: Option<Lines>,
}

impl Tree {
    /// A tree from its parts.
    pub fn new(nodes: Vec<Node>, values: Vec<f64>, width: usize, sets: Vec<CatSet>) -> Self {
        let plain = sets.is_empty() && nodes.iter().all(|n| n.feature == LEAF || !n.miss_left);
        let walk = Steps::new(&nodes);
        Self {
            nodes,
            values,
            width,
            sets,
            plain,
            walk,
            lines: None,
        }
    }

    /// The leaf a raw row falls in.
    #[inline]
    pub fn leaf(&self, row: &[f64]) -> usize {
        let mut i = 0;
        if self.plain {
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
        loop {
            let n = &self.nodes[i];
            if n.feature == LEAF {
                return n.left as usize;
            }
            let f = n.feature as usize;
            let left = if n.set == NO_SET {
                let v = row[f];
                // NaN fails both tests: `v ≤ t` sends it right, `!(v > t)`
                // left.
                if n.miss_left {
                    !(v > n.threshold)
                } else {
                    v <= n.threshold
                }
            } else {
                self.cat_left(n, row)
            };
            i = if left {
                n.left as usize
            } else {
                n.right as usize
            };
        }
    }

    /// Whether category split `n` sends `row` left (kept out of the walk's
    /// loop, which splits on amounts far more often).
    #[cold]
    #[inline(never)]
    fn cat_left(&self, n: &Node, row: &[f64]) -> bool {
        let s = &self.sets[n.set as usize];
        match s.code(row, n.feature as usize) {
            Some(c) => s.has(c),
            None => n.miss_left,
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
            let left = self.goes_left(bins, n, bins.cols[n.feature as usize * bins.n + i]);
            k = if left {
                n.left as usize
            } else {
                n.right as usize
            };
        }
    }

    /// Whether split `n` sends a training row left, from its code `c` of
    /// the split's feature.
    #[inline]
    pub fn goes_left(&self, bins: &Bins, n: &Node, c: u8) -> bool {
        if n.set == NO_SET && c <= n.bin {
            true
        } else if c as usize == bins.miss_code(n.feature as usize) {
            n.miss_left
        } else {
            n.set != NO_SET && self.sets[n.set as usize].has(c as usize)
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
        if let Some(l) = &mut self.lines {
            l.scale(s);
        }
    }

    /// The one output for a raw row.
    #[inline]
    pub fn output(&self, row: &[f64]) -> f64 {
        let l = self.leaf(row);
        let v = self.values[l * self.width];
        match &self.lines {
            None => v,
            Some(lines) => v + lines.add(l, row),
        }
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
    /// The last tree's nodes, those to split and those that ended.
    nodes: Vec<Node>,
    open: Vec<Cand>,
    done: Vec<Cand>,
    /// Each leaf's rows in the last tree: `idx[start..end]`.
    pub leaf_rows: Vec<(usize, usize)>,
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
            nodes: Vec::new(),
            open: Vec::new(),
            done: Vec::new(),
            leaf_rows: Vec::new(),
        })
    }
}

/// How many sums [`Few`] holds in place: those of a tree for 8 classes.
const IN_PLACE: usize = 17;

/// A few sums, such as a node's gradients and Hessians: in place if there
/// are few, on the heap if more.
#[derive(Debug, Clone, Default)]
pub(super) struct Few {
    few: [f64; IN_PLACE],
    len: usize,
    more: Vec<f64>,
}

impl Few {
    /// `len` zeros.
    pub fn zeros(len: usize) -> Result<Self> {
        Ok(Self {
            few: [0.0; IN_PLACE],
            len,
            more: if len > IN_PLACE {
                try_vec(len, 0.0)?
            } else {
                Vec::new()
            },
        })
    }
}

impl std::ops::Deref for Few {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &[f64] {
        self.few.get(..self.len).unwrap_or(&self.more)
    }
}

impl std::ops::DerefMut for Few {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f64] {
        self.few.get_mut(..self.len).unwrap_or(&mut self.more)
    }
}

pub(super) struct Split {
    pub gain: f64,
    pub feature: usize,
    pub bin: usize,
    pub miss_left: bool,
    /// The categories sent left, for a split on categories.
    pub set: Option<[u64; 4]>,
    pub left: Few,
}

/// The part of `bits` that tells the categories of feature `f`.
pub(super) fn set_of<'s>(bins: &Bins, f: usize, bits: &'s [u64; 4]) -> &'s [u64] {
    &bits[..(bins.cuts[f].len() / 64 + 1).min(4)]
}

/// Which rows a split sends left, by code.
#[derive(Clone, Copy)]
pub(super) struct Rule<'s> {
    pub bin: usize,
    pub miss: usize,
    pub miss_left: bool,
    pub set: Option<&'s [u64]>,
}

impl Rule<'_> {
    #[inline]
    pub fn left(&self, c: u8) -> bool {
        let c = c as usize;
        if c == self.miss {
            self.miss_left
        } else if let Some(s) = self.set {
            s.get(c >> 6).is_some_and(|w| w >> (c & 63) & 1 == 1)
        } else {
            c <= self.bin
        }
    }
}

/// Added to each category's Hessian before boosting orders categories by
/// gradient over Hessian, so a rare one does not sort to an end on a few
/// rows (LightGBM's `cat_smooth`).
pub(crate) const CAT_SMOOTH: f64 = 10.0;

struct Cand {
    node: usize,
    start: usize,
    end: usize,
    depth: usize,
    sums: Few,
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
    /// to `importance[feature]`. `work` has each leaf's rows then.
    pub fn grow(
        &self,
        rows: &[u32],
        features: &[u32],
        rng: &mut Rng,
        importance: &mut [f64],
        work: &mut GrowWork,
    ) -> Result<Tree> {
        let dim = self.crit.dim();
        let width = self.crit.leaf_width();
        work.idx.clear();
        work.idx
            .try_reserve(rows.len())
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        work.idx.extend_from_slice(rows);
        let subtract = self.subtracts(features);
        let hist_len = features.len() * self.bins.max_bins * dim;
        let mut levels: Vec<Vec<u32>> = Vec::new();
        // How many open nodes may keep a histogram (at least the two
        // children of one split, so subtraction always works on a level).
        let max_held = (self.config.hist_budget / (hist_len.max(1) * 8)).max(2);
        let mut held = 0usize;

        let mut sums = Few::zeros(dim)?;
        for &i in &work.idx {
            let s = &self.stats[i as usize * dim..(i as usize + 1) * dim];
            for (t, v) in sums.iter_mut().zip(s) {
                *t += v;
            }
        }
        let mut count = [work.idx.len() as f64];
        self.shared.sum(&mut sums)?;
        self.shared.sum(&mut count)?;
        let mut nodes = std::mem::take(&mut work.nodes);
        let mut open = std::mem::take(&mut work.open);
        let mut done = std::mem::take(&mut work.done);
        nodes.clear();
        open.clear();
        done.clear();
        nodes.push(Node::leaf(0));
        let mut sets: Vec<CatSet> = Vec::new();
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
        self.evaluate(&mut root, features, rng, work, &mut levels)?;
        if root.hist.is_some() {
            held += 1;
        }
        open.push(root);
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
            let Some(mut split) = c.split.take() else {
                break;
            };
            let f = split.feature;
            let rule = Rule {
                bin: split.bin,
                miss: self.bins.miss_code(f),
                miss_left: split.miss_left,
                set: split.set.as_ref().map(|s| &s[..]),
            };
            let mid = self.partition(work, c.start, c.end, f, rule);
            let mut counts = [(mid - c.start) as f64, (c.end - mid) as f64];
            self.shared.sum(&mut counts)?;
            importance[f] += split.gain;
            let (left_node, right_node) = (nodes.len(), nodes.len() + 1);
            let threshold = if split.set.is_some() {
                f64::NEG_INFINITY
            } else if split.bin >= self.bins.cuts[f].len() {
                // Every value left, missing values right.
                f64::INFINITY
            } else {
                match self.raw {
                    Some(x) => {
                        let (below, above) =
                            self.bounds(x, f, &work.idx[c.start..mid], &work.idx[mid..c.end]);
                        midpoint(below, above)
                    }
                    None => self.bins.cuts[f][split.bin],
                }
            };
            let set = match split.set.take() {
                Some(bits) => {
                    if sets.len() >= usize::from(NO_SET) {
                        return Err(StatError::InvalidParameter(
                            "more than 65 534 category splits in one tree",
                        ));
                    }
                    sets.push(CatSet {
                        bits: set_of(self.bins, f, &bits).to_vec(),
                        width: 0,
                    });
                    (sets.len() - 1) as u16
                }
                None => NO_SET,
            };
            nodes[c.node] = Node {
                feature: f as u32,
                bin: split.bin.min(255) as u8,
                miss_left: split.miss_left,
                set,
                threshold,
                left: left_node as u32,
                right: right_node as u32,
            };
            nodes.push(nodes[c.node]);
            nodes.push(nodes[c.node]);
            let mut right_sums = c.sums.clone();
            for (r, l) in right_sums.iter_mut().zip(split.left.iter()) {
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
                self.evaluate(&mut child, features, rng, work, &mut levels)?;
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
        for mut c in open.drain(..) {
            if let Some(h) = c.hist.take() {
                work.pool.push(h);
            }
            done.push(c);
        }
        // Leaves, in a fixed order: by node index.
        done.sort_unstable_by_key(|c| c.node);
        let mut values = try_vec(done.len() * width, 0.0)?;
        work.leaf_rows.clear();
        for (l, c) in done.iter().enumerate() {
            self.crit
                .leaf(&c.sums, c.lo, c.hi, &mut values[l * width..(l + 1) * width]);
            nodes[c.node] = Node::leaf(l as u32);
            work.leaf_rows.push((c.start, c.end));
        }
        let tree = Tree::new(nodes.to_vec(), values, width, sets);
        (work.nodes, work.open, work.done) = (nodes, open, done);
        Ok(tree)
    }

    /// Whether nodes keep histograms over all of `features`, so a child's
    /// can be its parent's less its sibling's.
    fn subtracts(&self, features: &[u32]) -> bool {
        self.config.level_frac >= 1.0
            && (self.config.node_features == 0 || self.config.node_features >= features.len())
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
        levels: &mut Vec<Vec<u32>>,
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
        if self.subtracts(features) {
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
        let (from, k) = if self.config.level_frac < 1.0 {
            // Each depth draws its features once, before its first node.
            while levels.len() <= c.depth {
                let m = ((self.config.level_frac * features.len() as f64).ceil() as usize)
                    .clamp(1, features.len());
                let mut lv = Vec::new();
                lv.try_reserve_exact(features.len())
                    .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
                lv.extend_from_slice(features);
                draw(&mut lv, m, rng);
                levels.push(lv);
            }
            let lv = &levels[c.depth];
            let k = ((self.config.node_frac * lv.len() as f64).ceil() as usize).clamp(1, lv.len());
            (lv.as_slice(), k)
        } else {
            (features, self.config.node_features.min(features.len()))
        };
        let mut sampled = std::mem::take(&mut work.sampled);
        sampled.clear();
        sampled.extend_from_slice(from);
        draw(&mut sampled, k, rng);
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

    /// The largest raw value of feature `f` among the `left` rows and the
    /// smallest among the `right` rows, skipping missing values.
    ///
    /// Bin codes rise with the value, so the largest left value lies in
    /// the highest bin a left row has, and the smallest right value in the
    /// lowest bin a right row has. One pass over the node's codes (a byte
    /// each, column-major) finds those two bins, and only the rows in them
    /// read their raw value, rather than every row of the node.
    fn bounds(&self, x: &Matrix, f: usize, left: &[u32], right: &[u32]) -> (f64, f64) {
        let n = self.bins.n;
        let col = &self.bins.cols[f * n..(f + 1) * n];
        let miss = self.bins.miss_code(f);
        let code = |i: u32| col[i as usize] as usize;
        let lb = left.iter().map(|&i| code(i)).filter(|&c| c != miss).max();
        let rb = right.iter().map(|&i| code(i)).filter(|&c| c != miss).min();
        let below = lb.map_or(f64::NEG_INFINITY, |b| {
            left.iter()
                .filter(|&&i| code(i) == b)
                .map(|&i| x[(i as usize, f)])
                .fold(f64::NEG_INFINITY, f64::max)
        });
        let above = rb.map_or(f64::INFINITY, |b| {
            right
                .iter()
                .filter(|&&i| code(i) == b)
                .map(|&i| x[(i as usize, f)])
                .fold(f64::INFINITY, f64::min)
        });
        (below, above)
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
        let (bins, crit) = (self.bins, self.crit);
        par::rows(best, 1, b * dim * 2, |first, block| {
            for (j, out) in block.iter_mut().enumerate() {
                let pos = first + j;
                let f = feats[pos] as usize;
                let h = &hist[pos * b * dim..(pos + 1) * b * dim];
                *out = with_scratch(3 * dim, 0.0, |buf| {
                    let ctx = SearchCtx {
                        crit,
                        sums: &c.sums,
                        lo: c.lo,
                        hi: c.hi,
                        parent,
                        empty: 1e-12 * c.sums[0].abs(),
                    };
                    if bins.kinds.is_cat(f) {
                        ctx.best_cat(bins, f, h, buf)
                    } else {
                        ctx.best_amount(bins, f, h, buf)
                    }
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
        for (pos, &(gain, code)) in best.iter().enumerate() {
            if gain > floor && gain.is_finite() && pick.is_none_or(|p| gain > p.0) {
                pick = Some((gain, pos, code));
            }
        }
        let Some((gain, pos, code)) = pick else {
            return Ok(None);
        };
        let f = feats[pos] as usize;
        let h = &hist[pos * b * dim..(pos + 1) * b * dim];
        read_split(crit, bins, f, h, gain, code).map(Some)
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
            // Wide blocks (several classes at once) add as vectors.
            5 => super::simd::wide(|| self.fill_dim::<5>(rows, features, all, hist)),
            7 => super::simd::wide(|| self.fill_dim::<7>(rows, features, all, hist)),
            8 => super::simd::wide(|| self.fill_dim::<8>(rows, features, all, hist)),
            9 => super::simd::wide(|| self.fill_dim::<9>(rows, features, all, hist)),
            12 => super::simd::wide(|| self.fill_dim::<12>(rows, features, all, hist)),
            16 => super::simd::wide(|| self.fill_dim::<16>(rows, features, all, hist)),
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

    #[inline(always)]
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
        // How many rows ahead to start loading a row's statistics and codes.
        const AHEAD: usize = 16;
        for (j, &i) in rows.iter().enumerate() {
            if let Some(&n) = rows.get(j + AHEAD) {
                let n = n as usize;
                if let (Some(sn), Some(cn)) = (stats.get(n), self.bins.codes.get(n * d)) {
                    super::simd::prefetch(sn);
                    super::simd::prefetch(cn);
                }
            }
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

    /// Stable partition of `idx[start..end]` into the rows `rule` sends
    /// left then the rest; returns the boundary. Large
    /// ranges are cut into chunks partitioned in parallel, then joined.
    fn partition(
        &self,
        work: &mut GrowWork,
        start: usize,
        end: usize,
        feature: usize,
        rule: Rule<'_>,
    ) -> usize {
        if rule.set.is_none() && !self.bins.kinds.missing[feature] {
            // Thresholds on a feature with no missing code: one compare.
            let b = rule.bin;
            self.partition_by(work, start, end, feature, move |c| c as usize <= b)
        } else {
            self.partition_by(work, start, end, feature, move |c| rule.left(c))
        }
    }

    fn partition_by(
        &self,
        work: &mut GrowWork,
        start: usize,
        end: usize,
        feature: usize,
        rule: impl Fn(u8) -> bool + Sync + Copy,
    ) -> usize {
        let col = self.bins.column(feature);
        let at = partition(
            &mut work.idx[start..end],
            &mut work.scratch[..end - start],
            true,
            |i| rule(col[i as usize]),
        );
        start + at
    }
}

/// Moves the rows of `idx` that `left` picks to its front, keeping the
/// order on both sides, and returns how many there are; `tmp` is as long as
/// `idx`. With `on_all`, a long range is cut into chunks partitioned in
/// parallel, then joined.
pub(super) fn partition(
    idx: &mut [u32],
    tmp: &mut [u32],
    on_all: bool,
    left: impl Fn(u32) -> bool + Sync,
) -> usize {
    let m = idx.len();
    let chunks = (m / PARTITION_CHUNK).clamp(1, MAX_HIST_BLOCKS);
    if !on_all || chunks == 1 || looma::current_num_threads() <= 1 {
        // Both sides are written every time and only one advances: which
        // way a row goes is a coin toss the CPU can't predict.
        let (mut write, mut spill) = (0, 0);
        for k in 0..m {
            let i = idx[k];
            let l = left(i);
            idx[write] = i;
            tmp[spill] = i;
            write += usize::from(l);
            spill += usize::from(!l);
        }
        idx[write..].copy_from_slice(&tmp[..spill]);
        return write;
    }
    // Each chunk writes its left rows then its right rows into its part of
    // the scratch buffer and records how many went left.
    let len = m.div_ceil(chunks);
    let lefts: [AtomicUsize; MAX_HIST_BLOCKS] = [const { AtomicUsize::new(0) }; MAX_HIST_BLOCKS];
    let src = &idx[..];
    tmp[..m]
        .par_chunks_mut(len)
        .enumerate()
        .for_each(|(c, out)| {
            let part = &src[c * len..c * len + out.len()];
            let l = deal(part, out, &left);
            lefts[c].store(l, Ordering::Relaxed);
        });
    let mut left_at = 0;
    let total: usize = lefts.iter().map(|a| a.load(Ordering::Relaxed)).sum();
    let mut right_at = total;
    for (c, out) in tmp[..m].chunks(len).enumerate() {
        let l = lefts[c].load(Ordering::Relaxed);
        idx[left_at..left_at + l].copy_from_slice(&out[..l]);
        idx[right_at..right_at + out.len() - l].copy_from_slice(&out[l..]);
        left_at += l;
        right_at += out.len() - l;
    }
    total
}

/// Writes the rows of `part` that `left` picks to the front of `out`, which
/// is as long, and the others after them, both in order; returns how many
/// went left.
#[inline(always)]
pub(super) fn deal(part: &[u32], out: &mut [u32], left: &impl Fn(u32) -> bool) -> usize {
    // Lefts from the front, rights from the back; the next free places at
    // both ends take the row, and one of them advances.
    let (mut l, mut r) = (0, out.len());
    for &i in part {
        let go = left(i);
        out[l] = i;
        out[r - 1] = i;
        l += usize::from(go);
        r -= usize::from(!go);
    }
    // Rights were written back to front; restore their order.
    out[l..].reverse();
    l
}

/// The split `code` stands for (from [`SearchCtx`]) on feature `f`, whose
/// histogram is `h`.
pub(super) fn read_split<C: Criterion>(
    crit: &C,
    bins: &Bins,
    f: usize,
    h: &[f64],
    gain: f64,
    code: usize,
) -> Result<Split> {
    let dim = crit.dim();
    let block = |k: usize| &h[k * dim..(k + 1) * dim];
    let mut left = Few::zeros(dim)?;
    let miss_left = code & 1 == 1;
    let (bin, set) = if bins.kinds.is_cat(f) {
        let (o, cut) = (code >> 10, (code >> 1) & 511);
        let mut ord = [(0.0, 0u16); 256];
        let n = cat_order(crit, bins, f, h, o, &mut ord);
        let mut bits = [0u64; 4];
        for &(_, cat) in &ord[..(cut + 1).min(n)] {
            let cat = cat as usize;
            for (l, v) in left.iter_mut().zip(block(cat)) {
                *l += v;
            }
            bits[cat >> 6] |= 1 << (cat & 63);
        }
        (0, Some(bits))
    } else {
        let bin = code >> 1;
        for k in 0..=bin {
            for (l, v) in left.iter_mut().zip(block(k)) {
                *l += v;
            }
        }
        (bin, None)
    };
    if miss_left {
        for (l, v) in left.iter_mut().zip(block(bins.miss_code(f))) {
            *l += v;
        }
    }
    Ok(Split {
        gain,
        feature: f,
        bin,
        miss_left,
        set,
        left,
    })
}

/// What a node's split search reads, for one feature at a time.
pub(super) struct SearchCtx<'a, C: Criterion> {
    pub crit: &'a C,
    pub sums: &'a [f64],
    pub lo: f64,
    pub hi: f64,
    pub parent: f64,
    /// A side with no more weight than this is empty (up to rounding).
    pub empty: f64,
}

impl<C: Criterion> SearchCtx<'_, C> {
    /// Scores the split sending the rows of statistics `left` left, with
    /// monotone rule `m`, and keeps it in `best` as `code` if it gains more.
    #[inline]
    fn try_split(
        &self,
        left: &[f64],
        right: &mut [f64],
        m: i8,
        best: &mut (f64, usize),
        code: usize,
    ) {
        if let Some(gain) = self.gain(left, right, m) {
            if gain > best.0 {
                *best = (gain, code);
            }
        }
    }

    /// What the split sending the rows of statistics `left` left gains, or
    /// nothing if the node may not be split so. `right` is room for the
    /// other side's.
    #[inline]
    pub fn gain(&self, left: &[f64], right: &mut [f64], m: i8) -> Option<f64> {
        for ((r, s), l) in right.iter_mut().zip(self.sums).zip(left) {
            *r = s - l;
        }
        let crit = self.crit;
        if left[0] <= self.empty
            || right[0] <= self.empty
            || !crit.valid(left)
            || !crit.valid(right)
        {
            return None;
        }
        let (lo, hi) = (self.lo, self.hi);
        if m != 0 {
            let wl = crit.weight(left, lo, hi);
            let wr = crit.weight(right, lo, hi);
            if (m > 0 && wl > wr) || (m < 0 && wl < wr) {
                return None;
            }
        }
        Some(crit.score(left, lo, hi) + crit.score(right, lo, hi) - self.parent)
    }

    /// The missing values' statistics of feature `f`, if the node has any.
    pub fn missing<'h>(&self, bins: &Bins, f: usize, h: &'h [f64]) -> Option<&'h [f64]> {
        let dim = self.crit.dim();
        let at = bins.miss_code(f) * dim;
        bins.kinds.missing[f]
            .then(|| &h[at..at + dim])
            .filter(|m| m.iter().any(|&v| v != 0.0))
    }

    /// The best threshold of amount feature `f`, as `(gain, 2·bin + miss)`
    /// where `miss` is 1 when missing values go left.
    pub fn best_amount(&self, bins: &Bins, f: usize, h: &[f64], buf: &mut [f64]) -> (f64, usize) {
        let dim = self.crit.dim();
        let nb = bins.cuts[f].len() + 1;
        let (left, rest) = buf.split_at_mut(dim);
        let (right, with) = rest.split_at_mut(dim);
        let miss = self.missing(bins, f, h);
        // With missing values, the last bin is a split too: every value
        // left, the missing ones right.
        let last = if miss.is_some() { nb } else { nb - 1 };
        let m = self.crit.monotone(f);
        let mut best = (f64::NEG_INFINITY, 0);
        for bin in 0..last {
            let blk = &h[bin * dim..(bin + 1) * dim];
            // An empty bin leaves the split as it was at the previous bin,
            // which has already been scored.
            if blk.iter().all(|&v| v == 0.0) {
                continue;
            }
            for (l, v) in left.iter_mut().zip(blk) {
                *l += v;
            }
            self.try_split(left, right, m, &mut best, 2 * bin);
            if let Some(mb) = miss {
                for ((w, l), v) in with.iter_mut().zip(left.iter()).zip(mb) {
                    *w = l + v;
                }
                self.try_split(with, right, m, &mut best, 2 * bin + 1);
            }
        }
        best
    }

    /// The best split of categorical feature `f` into a set and the rest,
    /// as `(gain, order << 10 | cut << 1 | miss)`: the set is the first
    /// `cut + 1` categories of the node's categories in that order.
    pub fn best_cat(&self, bins: &Bins, f: usize, h: &[f64], buf: &mut [f64]) -> (f64, usize) {
        let dim = self.crit.dim();
        let (left, rest) = buf.split_at_mut(dim);
        let (right, with) = rest.split_at_mut(dim);
        let miss = self.missing(bins, f, h);
        let mut ord = [(0.0, 0u16); 256];
        let mut best = (f64::NEG_INFINITY, 0);
        for o in 0..self.crit.orders() {
            let n = cat_order(self.crit, bins, f, h, o, &mut ord);
            let cuts = if miss.is_some() {
                n
            } else {
                n.saturating_sub(1)
            };
            left.iter_mut().for_each(|v| *v = 0.0);
            for (i, &(_, cat)) in ord[..cuts].iter().enumerate() {
                let cat = cat as usize;
                for (l, v) in left.iter_mut().zip(&h[cat * dim..(cat + 1) * dim]) {
                    *l += v;
                }
                let code = (o << 10) | (i << 1);
                self.try_split(left, right, 0, &mut best, code);
                if let Some(mb) = miss {
                    for ((w, l), v) in with.iter_mut().zip(left.iter()).zip(mb) {
                        *w = l + v;
                    }
                    self.try_split(with, right, 0, &mut best, code | 1);
                }
            }
        }
        best
    }
}

/// The categories of feature `f` with rows in the node, by order `o`'s key
/// (then by code) into `ord`; returns how many.
pub(super) fn cat_order<C: Criterion>(
    crit: &C,
    bins: &Bins,
    f: usize,
    h: &[f64],
    o: usize,
    ord: &mut [(f64, u16); 256],
) -> usize {
    let dim = crit.dim();
    let k = bins.cuts[f].len() + 1;
    let mut n = 0;
    for cat in 0..k.min(256) {
        let blk = &h[cat * dim..(cat + 1) * dim];
        if blk.iter().all(|&v| v == 0.0) {
            continue;
        }
        ord[n] = (crit.cat_key(blk, o), cat as u16);
        n += 1;
    }
    ord[..n].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    n
}

/// Keeps `k` of `v` drawn at random (a partial Fisher–Yates shuffle), in
/// increasing order.
fn draw(v: &mut Vec<u32>, k: usize, rng: &mut Rng) {
    for j in 0..k.min(v.len()) {
        let r = j + (rng.next_u64() % (v.len() - j) as u64) as usize;
        v.swap(j, r);
    }
    v.truncate(k);
    v.sort_unstable();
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

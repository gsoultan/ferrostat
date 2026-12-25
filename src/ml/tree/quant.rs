//! The boosted-tree grower: whole-number gradients, one packed record per
//! row, and whole nodes grown in parallel.
//!
//! Three things make it faster than the general [`Grower`](super::grow):
//!
//! - **Whole-number statistics.** Each round's gradients and Hessians are
//!   rounded at random to 16-bit integers (up or down, so that the expected
//!   value is the gradient itself), as in *Quantized Training of Gradient
//!   Boosting Decision Trees* (Shi et al., NeurIPS 2022). Histograms add
//!   32-bit integers, a quarter to half the memory of `f64`s, and integer
//!   sums are exact, so the tree does not depend on how the work is cut.
//!   The paper gets by with 2 or 3 bits; here the scale is the finest whose
//!   sums can't overflow, 11 bits for a million rows, so the loss is far
//!   below the noise of the data.
//! - **Packed rows.** A row's bin codes and its statistics sit side by
//!   side in one short record, so a histogram update waits on one cache
//!   line instead of three.
//! - **Whole nodes in parallel.** Without a limit on leaves the order in
//!   which nodes split does not matter, so a tree grows level by level and
//!   the nodes of a level are split on all cores at once, each on one core
//!   from its partition to its children's best splits. Only the few large
//!   nodes at the top cut their rows across cores.

use super::bins::Bins;
use super::grow::{CatSet, Criterion, GrowConfig, Node, Ridge, Rule, SearchCtx, Split, Tree};
use super::grow::{LEAF, NO_SET};
use crate::error::{Result, StatError};
use crate::ml::{par, try_vec, with_scratch};
use looma::prelude::*;

/// Nodes with more rows than this cut their rows across cores; smaller
/// ones are each grown on one core, side by side.
const LARGE: usize = 1 << 16;

/// Nodes with no more rows than this are never worth sharing out.
const SMALL: usize = 1 << 12;

/// Parents split at once, which bounds the histograms in flight.
const BATCH: usize = 64;

/// How many rows ahead to start loading a row's record.
const AHEAD: usize = 12;

/// The most classes a tree with a value per class may have here.
pub(super) const MAX_CLASSES: usize = 8;

pub(super) const TOO_LARGE: StatError = StatError::InvalidParameter("allocation too large");

/// The rows as the grower reads them, and its buffers, kept across trees.
pub(super) struct QuantWork {
    /// `n × stride` bytes: a row's codes over `features`, then its
    /// statistics as little-endian 16-bit integers.
    recs: Vec<u8>,
    stride: usize,
    /// Where the statistics start in a record.
    at: usize,
    /// The features whose codes the records hold.
    features: Vec<u32>,
    /// Hessian–gradient pairs per row.
    pairs: usize,
    /// What one unit of the whole-number Hessians and gradients is worth.
    unit: [f64; 2],
    /// Row indices; each node owns a range, its rows in increasing order.
    pub idx: Vec<u32>,
    tmp: Vec<u32>,
    pool: Vec<Vec<i32>>,
    states: Vec<i32>,
    /// Rows the records hold: all of the table's, or a sample of them.
    n: usize,
    /// Whether the records hold a sample, whose codes the table's columns
    /// can't be asked for.
    sampled: bool,
}

/// Rows `idx[start..end]` ending at `node`: a leaf, or a split of the last
/// level, whose children are both leaves.
pub(super) struct Span {
    pub start: usize,
    pub end: usize,
    pub node: u32,
}

/// A grown tree and where its rows ended.
pub(super) struct QuantGrown {
    pub tree: Tree,
    pub spans: Vec<Span>,
    /// Each leaf's bounds from monotone constraints.
    pub bounds: Vec<(f64, f64)>,
}

struct Cand {
    node: usize,
    start: usize,
    end: usize,
    depth: usize,
    sums: Vec<f64>,
    lo: f64,
    hi: f64,
    hist: Option<Vec<i32>>,
    split: Option<Split>,
}

/// One parent's split: its rows, its buffers, and its two children.
struct Job<'w> {
    parent: Cand,
    idx: &'w mut [u32],
    tmp: &'w mut [u32],
    /// Zero to two spare histogram buffers.
    spare: [Option<Vec<i32>>; 2],
    children: Option<(Cand, Cand)>,
    failed: Option<StatError>,
}

fn gain(c: &Cand) -> f64 {
    c.split.as_ref().map_or(f64::NEG_INFINITY, |s| s.gain)
}

/// Files a new node: to be split, or done. An open node keeps its
/// histogram while fewer than `max_held` do.
fn settle(
    mut c: Cand,
    open: &mut Vec<Cand>,
    done: &mut Vec<Cand>,
    pool: &mut Vec<Vec<i32>>,
    held: &mut usize,
    max_held: usize,
) {
    if c.split.is_some() && *held < max_held && c.hist.is_some() {
        *held += 1;
    } else {
        pool.extend(c.hist.take());
    }
    if c.split.is_some() {
        open.push(c);
    } else {
        done.push(c);
    }
}

/// A histogram buffer from the pool, or a new one; its values are stale.
fn take(pool: &mut Vec<Vec<i32>>, len: usize) -> Result<Vec<i32>> {
    match pool.pop() {
        Some(b) if b.len() == len => Ok(b),
        _ => try_vec(len, 0),
    }
}

fn with_best(d: usize) -> Result<Vec<(f64, usize)>> {
    try_vec(d, (f64::NEG_INFINITY, 0))
}

/// How histograms are laid out: `slots` bins a feature (a power of two,
/// so a code can never index past them), `lanes` integers a bin.
#[derive(Clone, Copy)]
struct Shape {
    slots: usize,
    lanes: usize,
}

impl Shape {
    fn of(max_bins: usize, pairs: usize) -> Self {
        Self {
            slots: if max_bins <= 64 { 64 } else { 256 },
            lanes: (2 * pairs).next_power_of_two(),
        }
    }

    /// Sets `hist` to the histogram of `rows`, on this core.
    fn fill(self, r: Recs<'_>, rows: &[u32], hist: &mut [i32]) {
        if self.slots == 64 {
            self.fill_slots::<64>(r, rows, hist);
        } else {
            self.fill_slots::<256>(r, rows, hist);
        }
    }

    fn fill_slots<const S: usize>(self, r: Recs<'_>, rows: &[u32], hist: &mut [i32]) {
        match r.pairs {
            1 => fill::<S, 2, 2>(r, rows, hist),
            2 => fill::<S, 4, 4>(r, rows, hist),
            3 => fill::<S, 6, 8>(r, rows, hist),
            4 => fill::<S, 8, 8>(r, rows, hist),
            5 => fill::<S, 10, 16>(r, rows, hist),
            6 => fill::<S, 12, 16>(r, rows, hist),
            7 => fill::<S, 14, 16>(r, rows, hist),
            _ => fill::<S, 16, 16>(r, rows, hist),
        }
    }
}

/// The histogram of `rows`: `S` slots a feature, `L` integers a slot, the
/// first `R` in use.
fn fill<const S: usize, const R: usize, const L: usize>(
    r: Recs<'_>,
    rows: &[u32],
    hist: &mut [i32],
) {
    super::simd::wide(
        #[inline(always)]
        || {
            hist.fill(0);
            let (slots, _) = hist.as_chunks_mut::<L>();
            let (feats, _) = slots.as_chunks_mut::<S>();
            let d = r.features.len();
            for (j, &i) in rows.iter().enumerate() {
                if let Some(&n) = rows.get(j + AHEAD) {
                    let n = n as usize * r.stride;
                    if let Some(rec) = r.recs.get(n..n + r.stride) {
                        super::simd::prefetch(&rec[0]);
                        super::simd::prefetch(&rec[r.stride - 1]);
                    }
                }
                let i = i as usize * r.stride;
                let rec = &r.recs[i..i + r.stride];
                let mut add = [0i32; L];
                for (a, b) in add
                    .iter_mut()
                    .zip(rec[r.at..r.at + 2 * R].as_chunks::<2>().0)
                {
                    *a = i32::from(i16::from_le_bytes(*b));
                }
                for (f, &c) in feats.iter_mut().zip(&rec[..d]) {
                    // `S` is 64 only when every code is below 64.
                    let slot = &mut f[c as usize & (S - 1)];
                    for (s, a) in slot.iter_mut().zip(&add) {
                        *s += a;
                    }
                }
            }
        },
    );
}

impl Recs<'_> {
    /// The best threshold among the first `n` of a feature's bins, as
    /// [`SearchCtx::best_amount`] gives it, by the score `Σ g² / (h + λ)`.
    fn best_ridge(
        &self,
        ridge: Ridge,
        hist: &[i32],
        lanes: usize,
        n: usize,
        parent: f64,
        empty: f64,
    ) -> (f64, usize) {
        const B: usize = 256;
        super::simd::wide(
            #[inline(always)]
            || {
                // Per bin, sums over all the bins up to it.
                let (mut gain, mut hess) = ([0.0f64; B], [0.0f64; B]);
                let (mut h, mut g) = ([0i32; B], [0i32; B]);
                let mut whole = 0.0;
                for c in 0..self.pairs {
                    let (mut sh, mut sg) = (0i32, 0i32);
                    for ((e, h), g) in hist.chunks_exact(lanes).zip(&mut h).zip(&mut g) {
                        sh += e[2 * c];
                        sg += e[2 * c + 1];
                        (*h, *g) = (sh, sg);
                    }
                    let [uh, ug] = self.unit;
                    let (th, tg) = (f64::from(sh) * uh, f64::from(sg) * ug);
                    whole += th;
                    for (((gain, hess), &h), &g) in
                        gain[..n].iter_mut().zip(&mut hess[..n]).zip(&h).zip(&g)
                    {
                        let (hl, gl) = (f64::from(h) * uh, f64::from(g) * ug);
                        *hess += hl;
                        // Both sides over one division; a side with no
                        // Hessian is refused below.
                        let (dl, dr) = (hl + ridge.lambda, th - hl + ridge.lambda);
                        let gr = tg - gl;
                        *gain += (gl * gl * dr + gr * gr * dl) / (dl * dr);
                    }
                }
                let least = ridge.least;
                let mut best = (f64::NEG_INFINITY, 0);
                for (bin, (&gain, &h)) in gain[..n].iter().zip(&hess[..n]).enumerate() {
                    let r = whole - h;
                    let fits = h > empty && r > empty && h >= least && r >= least;
                    if fits && gain - parent > best.0 {
                        best = (gain - parent, 2 * bin);
                    }
                }
                best
            },
        )
    }

    /// One slot's whole numbers as the statistics the criterion reads: the
    /// pairs, after the sum of their Hessians when it wants one.
    #[inline]
    fn widen(&self, v: impl Iterator<Item = f64>, out: &mut [f64]) {
        let lead = out.len() - 2 * self.pairs;
        let mut total = 0.0;
        for (j, (o, v)) in out[lead..].iter_mut().zip(v).enumerate() {
            *o = v * self.unit[j & 1];
            if j & 1 == 0 {
                total += *o;
            }
        }
        if lead > 0 {
            out[0] = total;
        }
    }

    fn widen_all(&self, hist: &[i32], lanes: usize, out: &mut [f64], dim: usize) {
        for (o, h) in out.chunks_exact_mut(dim).zip(hist.chunks_exact(lanes)) {
            self.widen(h.iter().map(|&v| f64::from(v)), o);
        }
    }
}

impl QuantWork {
    /// Buffers for `n` rows with `pairs` Hessian–gradient pairs each.
    pub fn new(n: usize, pairs: usize) -> Result<Self> {
        Ok(Self {
            recs: Vec::new(),
            stride: 0,
            at: 0,
            features: Vec::new(),
            pairs,
            unit: [1.0; 2],
            idx: Vec::new(),
            tmp: try_vec(n, 0u32)?,
            pool: Vec::new(),
            states: Vec::new(),
            n,
            sampled: false,
        })
    }

    /// Packs the codes of `features` into the records, unless they hold
    /// them already: every row's, or those of `rows`.
    fn pack(&mut self, bins: &Bins, features: &[u32], rows: Option<&[u32]>) -> Result<()> {
        if rows.is_none() && !self.sampled && self.stride > 0 && self.features == features {
            return Ok(());
        }
        self.sampled = rows.is_some();
        let d = features.len();
        self.at = d.next_multiple_of(2);
        let stride = self.at + 4 * self.pairs;
        // Whole eights, so that few records straddle two cache lines.
        self.stride = stride.next_multiple_of(8);
        let len = self.n.checked_mul(self.stride).ok_or(TOO_LARGE)?;
        if self.recs.len() < len {
            self.recs = Vec::new();
            self.recs = try_vec(len, 0u8)?;
        }
        self.features.clear();
        self.features.extend_from_slice(features);
        let all = d == bins.d;
        par::rows(&mut self.recs[..len], self.stride, d, |first, block| {
            for (j, rec) in block.chunks_exact_mut(self.stride).enumerate() {
                let i = rows.map_or(first + j, |r| r[first + j] as usize);
                let codes = &bins.codes[i * bins.d..(i + 1) * bins.d];
                if all {
                    rec[..d].copy_from_slice(codes);
                } else {
                    for (r, &f) in rec.iter_mut().zip(features) {
                        *r = codes[f as usize];
                    }
                }
            }
        });
        Ok(())
    }

    /// Takes this round's statistics of all rows, or of the sample `rows`
    /// (increasing): `grads[i * 2 * pairs..]` being row
    /// `i`'s Hessian–gradient pairs, and rounds each at random, by `seed`,
    /// up or down to a whole number of units. Returns `false`, with nothing
    /// loaded, when a few rows' gradients are so much larger than the rest
    /// that no unit suits both.
    pub fn load(
        &mut self,
        bins: &Bins,
        features: &[u32],
        rows: Option<&[u32]>,
        grads: &[f32],
        seed: u64,
    ) -> Result<bool> {
        let w = 2 * self.pairs;
        self.n = grads.len() / w;
        // The unit is the smallest at which no sum can overflow 31 bits
        // and no value 15. The sums' blocks do not depend on the cores.
        let mut sizes = [Size::default(); 64];
        let blocks = par::block_count(self.n, 1);
        par::blocks(&mut sizes[..blocks], self.n, 2 * w, |rows, out| {
            super::simd::wide(
                #[inline(always)]
                || out.measure(&grads[rows.start * w..rows.end * w]),
            );
        });
        let mut all = Size::default();
        for s in &sizes[..blocks] {
            all.add(s);
        }
        let room = (i32::MAX as usize).saturating_sub(self.n.saturating_mul(w)) as f64;
        if room < 1e6 {
            return Ok(false);
        }
        for c in 0..2 {
            let unit = (all.sum[c] / room).max(f64::from(all.max[c]) / 32_000.0);
            if !unit.is_finite() {
                return Ok(false);
            }
            // Rounding adds a variance of at most |v| · unit per value:
            // keep it under a hundredth of the values' own.
            if unit * all.sum[c] > 0.01 * all.square[c] {
                return Ok(false);
            }
            self.unit[c] = if unit > 0.0 { unit } else { 1.0 };
        }
        self.pack(bins, features, rows)?;
        let inv = self.unit.map(|u| (1.0 / u) as f32);
        let (stride, at) = (self.stride, self.at);
        let len = self.n * stride;
        const B: usize = 64;
        par::rows(&mut self.recs[..len], stride, 8 * w, |first, block| {
            super::simd::wide(
                #[inline(always)]
                || {
                    let mut int = [0i16; B * 2 * MAX_CLASSES];
                    for (b, recs) in block.chunks_mut(B * stride).enumerate() {
                        let i0 = first + b * B;
                        let int = &mut int[..recs.len() / stride * w];
                        let vals = &grads[i0 * w..i0 * w + int.len()];
                        // A hash of each value's place and the round, so
                        // the rounding does not depend on the cores.
                        let key = (seed as u32).wrapping_add((i0 * w) as u32);
                        for (j, (v, q)) in vals.iter().zip(int.iter_mut()).enumerate() {
                            let mut z = key.wrapping_add(j as u32).wrapping_mul(0x9E37_79B9);
                            z = (z ^ (z >> 15)).wrapping_mul(0x2C1B_3C6D);
                            z = (z ^ (z >> 12)).wrapping_mul(0x297A_2D39);
                            let u = f32::from_bits(0x3F80_0000 | (z >> 9)) - 1.0;
                            // The floor of a number made positive first,
                            // so that dropping the fraction is the floor.
                            let x = v * inv[j & 1] + (u + 32_768.0);
                            *q = (x as i32 - 32_768) as i16;
                        }
                        for (rec, q) in recs.chunks_exact_mut(stride).zip(int.chunks_exact(w)) {
                            for (o, v) in
                                rec[at..at + 2 * w].as_chunks_mut::<2>().0.iter_mut().zip(q)
                            {
                                *o = v.to_le_bytes();
                            }
                        }
                    }
                },
            );
        });
        Ok(true)
    }
}

/// How large the Hessians and gradients are, in that order.
#[derive(Clone, Copy, Default)]
struct Size {
    max: [f32; 2],
    sum: [f64; 2],
    square: [f64; 2],
}

impl Size {
    /// Measures pairs, adding their sizes up in short runs of `f32`s.
    #[inline(always)]
    fn measure(&mut self, v: &[f32]) {
        for run in v.chunks(4096) {
            let mut max = [0.0f32; 16];
            let mut sum = [0.0f32; 16];
            let mut square = [0.0f32; 16];
            let (eights, rest) = run.as_chunks::<16>();
            for e in eights {
                for j in 0..16 {
                    let a = e[j].abs();
                    max[j] = if a > max[j] { a } else { max[j] };
                    sum[j] += a;
                    square[j] += a * a;
                }
            }
            for (j, v) in rest.iter().enumerate() {
                let a = v.abs();
                max[j] = max[j].max(a);
                sum[j] += a;
                square[j] += a * a;
            }
            for j in 0..16 {
                let c = j & 1;
                self.max[c] = self.max[c].max(max[j]);
                self.sum[c] += f64::from(sum[j]);
                self.square[c] += f64::from(square[j]);
            }
        }
    }

    fn add(&mut self, o: &Self) {
        for c in 0..2 {
            self.max[c] = self.max[c].max(o.max[c]);
            self.sum[c] += o.sum[c];
            self.square[c] += o.square[c];
        }
    }
}

/// Grows trees on the rows a [`QuantWork`] holds.
pub(super) struct QuantGrower<'a, C: Criterion> {
    pub bins: &'a Bins,
    pub crit: &'a C,
    pub config: GrowConfig,
    /// Whether every leaf needs its own range of `idx`. If not, splits of
    /// the last level leave their rows together, which saves the pass that
    /// would move them.
    pub leaf_ranges: bool,
}

/// What growing one tree reads: the records, by row.
#[derive(Clone, Copy)]
struct Recs<'r> {
    recs: &'r [u8],
    stride: usize,
    at: usize,
    features: &'r [u32],
    pairs: usize,
    unit: [f64; 2],
    sampled: bool,
}

impl<C: Criterion> QuantGrower<'_, C> {
    /// Whether this grower supports the settings; the general one takes
    /// the rest.
    pub fn takes(config: &GrowConfig, pairs: usize) -> bool {
        config.node_features == 0 && config.level_frac >= 1.0 && pairs <= MAX_CLASSES
    }

    /// Grows one tree on the rows in `work.idx`, which must be increasing,
    /// adding each split's gain to `importance`.
    pub fn grow(&self, work: &mut QuantWork, importance: &mut [f64]) -> Result<QuantGrown> {
        let QuantWork {
            recs,
            stride,
            at,
            features,
            pairs,
            unit,
            idx,
            tmp,
            pool,
            states,
            n,
            sampled,
        } = work;
        let r = Recs {
            recs: &recs[..*n * *stride],
            stride: *stride,
            at: *at,
            features,
            pairs: *pairs,
            unit: *unit,
            sampled: *sampled,
        };
        let shape = Shape::of(self.bins.max_bins, *pairs);
        let hist_len = features.len() * shape.slots * shape.lanes;
        // A histogram kept past its budget is dropped, and its node's
        // children build theirs from their rows.
        let max_held = (self.config.hist_budget / (hist_len.max(1) * 4)).max(2);
        let mut held = 0usize;

        let mut root_hist = take(pool, hist_len)?;
        self.hist(r, shape, idx, &mut root_hist, Some(states))?;
        // Every row is in some bin of the first feature.
        let mut sums = try_vec(self.crit.dim(), 0.0)?;
        {
            let mut tot = [0i64; 2 * MAX_CLASSES];
            for e in root_hist[..shape.slots * shape.lanes].chunks_exact(shape.lanes) {
                for (t, &v) in tot.iter_mut().zip(e) {
                    *t += i64::from(v);
                }
            }
            r.widen(tot.iter().map(|&v| v as f64), &mut sums);
        }
        let mut root = Cand {
            node: 0,
            start: 0,
            end: idx.len(),
            depth: 0,
            sums,
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            hist: Some(root_hist),
            split: None,
        };
        self.search(r, shape, &mut root, true)?;
        let mut nodes = vec![Node::leaf(0)];
        let mut sets: Vec<CatSet> = Vec::new();
        // Nodes that ended, with their statistics, and the last level's
        // pairs of leaves that kept their parent's range.
        let mut done: Vec<Cand> = Vec::new();
        let mut spans: Vec<Span> = Vec::new();
        let mut open: Vec<Cand> = Vec::new();
        settle(root, &mut open, &mut done, pool, &mut held, max_held);

        let best_first = self.config.max_leaves != usize::MAX;
        let mut next: Vec<Cand> = Vec::new();
        while !open.is_empty() {
            let mut batch: Vec<Cand> = if best_first {
                if open.len() + done.len() >= self.config.max_leaves {
                    break;
                }
                // The open node with the best split (first on ties).
                let mut pick = 0;
                for (k, c) in open.iter().enumerate() {
                    if gain(c) > gain(&open[pick]) {
                        pick = k;
                    }
                }
                vec![open.swap_remove(pick)]
            } else {
                // The level's nodes are in order of their rows.
                std::mem::take(&mut open)
            };
            while !batch.is_empty() {
                let rest = batch.split_off(batch.len().min(BATCH));
                let mut jobs: Vec<Job<'_>> = Vec::with_capacity(batch.len());
                // Hand each parent its rows and its buffers.
                let (mut idx_rest, mut tmp_rest) = (&mut idx[..], &mut tmp[..]);
                let mut off = 0;
                for parent in batch.drain(..) {
                    let (s, e) = (parent.start, parent.end);
                    let (_, t) = std::mem::take(&mut idx_rest).split_at_mut(s - off);
                    let (i, t) = t.split_at_mut(e - s);
                    idx_rest = t;
                    let (_, t) = std::mem::take(&mut tmp_rest).split_at_mut(s - off);
                    let (w, t) = t.split_at_mut(e - s);
                    tmp_rest = t;
                    off = e;
                    let mut spare = [None, None];
                    if parent.depth + 1 < self.config.max_depth {
                        spare[0] = Some(take(pool, hist_len)?);
                        if parent.hist.is_none() {
                            spare[1] = Some(take(pool, hist_len)?);
                        }
                    }
                    held -= usize::from(parent.hist.is_some());
                    jobs.push(Job {
                        parent,
                        idx: i,
                        tmp: w,
                        spare,
                        children: None,
                        failed: None,
                    });
                }
                // Fewer nodes than cores: each on all of them in turn.
                let few = jobs.len() < looma::current_num_threads();
                let small = |j: &Job<'_>| j.idx.len() <= if few { SMALL } else { LARGE };
                for j in jobs.iter_mut().filter(|j| !small(j)) {
                    self.run(r, shape, j, Some(states));
                }
                let work: usize = jobs.iter().filter(|j| small(j)).map(|j| j.idx.len()).sum();
                if work * features.len() < par::MIN_PARALLEL_WORK / 4 {
                    for j in jobs.iter_mut().filter(|j| small(j)) {
                        self.run(r, shape, j, None);
                    }
                } else {
                    jobs.par_iter_mut().for_each(|j| {
                        if small(j) {
                            self.run(r, shape, j, None);
                        }
                    });
                }
                // Write the splits down in the level's order.
                for mut j in jobs {
                    if let Some(e) = j.failed.take() {
                        return Err(e);
                    }
                    pool.extend(j.spare.iter_mut().filter_map(Option::take));
                    pool.extend(j.parent.hist.take());
                    let (Some(split), Some((mut left, mut right))) =
                        (j.parent.split.take(), j.children.take())
                    else {
                        continue;
                    };
                    let f = split.feature;
                    importance[f] += split.gain;
                    (left.node, right.node) = (nodes.len(), nodes.len() + 1);
                    let threshold = if split.set.is_some() {
                        f64::NEG_INFINITY
                    } else {
                        // Past the last bin: every value left, missing
                        // ones right.
                        self.bins.cuts[f]
                            .get(split.bin)
                            .copied()
                            .unwrap_or(f64::INFINITY)
                    };
                    let set = match split.set {
                        Some(bits) => {
                            if sets.len() >= usize::from(NO_SET) {
                                return Err(StatError::InvalidParameter(
                                    "more than 65 534 category splits in one tree",
                                ));
                            }
                            sets.push(CatSet { bits, width: 0 });
                            (sets.len() - 1) as u16
                        }
                        None => NO_SET,
                    };
                    let node = Node {
                        feature: f as u32,
                        bin: split.bin.min(255) as u8,
                        miss_left: split.miss_left,
                        set,
                        threshold,
                        left: left.node as u32,
                        right: right.node as u32,
                    };
                    nodes[j.parent.node] = node;
                    nodes.push(node);
                    nodes.push(node);
                    if self.together(&j.parent) {
                        spans.push(Span {
                            start: j.parent.start,
                            end: j.parent.end,
                            node: j.parent.node as u32,
                        });
                        // Their rows are the parent's span.
                        (left.start, left.end) = (0, 0);
                        (right.start, right.end) = (0, 0);
                    }
                    settle(left, &mut next, &mut done, pool, &mut held, max_held);
                    settle(right, &mut next, &mut done, pool, &mut held, max_held);
                }
                batch = rest;
            }
            open.append(&mut next);
        }
        for mut c in open {
            pool.extend(c.hist.take());
            done.push(c);
        }
        // Leaves, in a fixed order: by node index.
        done.sort_unstable_by_key(|c| c.node);
        let width = self.crit.leaf_width();
        let mut values = try_vec(done.len() * width, 0.0)?;
        for (l, (c, v)) in done.iter().zip(values.chunks_exact_mut(width)).enumerate() {
            self.crit.leaf(&c.sums, c.lo, c.hi, v);
            nodes[c.node] = Node::leaf(l as u32);
            if c.end > c.start {
                spans.push(Span {
                    start: c.start,
                    end: c.end,
                    node: c.node as u32,
                });
            }
        }
        Ok(QuantGrown {
            tree: Tree::new(nodes, values, width, sets),
            spans,
            bounds: done.iter().map(|c| (c.lo, c.hi)).collect(),
        })
    }

    /// Whether `parent`'s children end the tree and may keep its rows
    /// together, unmoved.
    fn together(&self, parent: &Cand) -> bool {
        !self.leaf_ranges && parent.depth + 1 >= self.config.max_depth
    }

    /// Splits one parent: moves its rows, builds the smaller child's
    /// histogram, takes the larger's as the difference, and finds both
    /// children's best splits. With `states` it runs on all cores.
    fn run(&self, r: Recs<'_>, shape: Shape, j: &mut Job<'_>, states: Option<&mut Vec<i32>>) {
        if let Err(e) = self.try_run(r, shape, j, states) {
            j.failed = Some(e);
        }
    }

    fn try_run(
        &self,
        r: Recs<'_>,
        shape: Shape,
        j: &mut Job<'_>,
        states: Option<&mut Vec<i32>>,
    ) -> Result<()> {
        let p = &mut j.parent;
        let Some(split) = &p.split else {
            return Ok(());
        };
        let f = split.feature;
        let mut right_sums = p.sums.clone();
        for (r, l) in right_sums.iter_mut().zip(&split.left) {
            *r -= l;
        }
        right_sums[0] = right_sums[0].max(0.0);
        // Monotone constraints narrow the children's output bounds.
        let (mut l_lo, mut l_hi, mut r_lo, mut r_hi) = (p.lo, p.hi, p.lo, p.hi);
        let m = self.crit.monotone(f);
        if m != 0 {
            let wl = self.crit.weight(&split.left, p.lo, p.hi);
            let wr = self.crit.weight(&right_sums, p.lo, p.hi);
            let mid = 0.5 * (wl + wr);
            if m > 0 {
                (l_hi, r_lo) = (mid, mid);
            } else {
                (l_lo, r_hi) = (mid, mid);
            }
        }
        let on_all = states.is_some();
        let at = if self.together(p) {
            0
        } else {
            let rule = Rule {
                bin: split.bin,
                miss: self.bins.miss_code(f),
                miss_left: split.miss_left,
                set: split.set.as_deref(),
            };
            let plain = rule.set.is_none() && !self.bins.kinds.missing[f];
            let b = rule.bin;
            if r.sampled {
                let pos = r
                    .features
                    .iter()
                    .position(|&g| g as usize == f)
                    .unwrap_or(0);
                let code = |i: u32| r.recs[i as usize * r.stride + pos];
                if plain {
                    super::grow::partition(j.idx, j.tmp, on_all, |i| code(i) as usize <= b)
                } else {
                    super::grow::partition(j.idx, j.tmp, on_all, |i| rule.left(code(i)))
                }
            } else {
                let col = self.bins.column(f);
                if plain {
                    super::grow::partition(j.idx, j.tmp, on_all, |i| col[i as usize] as usize <= b)
                } else {
                    super::grow::partition(j.idx, j.tmp, on_all, |i| rule.left(col[i as usize]))
                }
            }
        };
        let mut left = Cand {
            node: 0,
            start: p.start,
            end: p.start + at,
            depth: p.depth + 1,
            sums: split.left.clone(),
            lo: l_lo,
            hi: l_hi,
            hist: None,
            split: None,
        };
        let mut right = Cand {
            node: 0,
            start: p.start + at,
            end: p.end,
            depth: p.depth + 1,
            sums: right_sums,
            lo: r_lo,
            hi: r_hi,
            hist: None,
            split: None,
        };
        let (go_l, go_r) = (self.splittable(&left), self.splittable(&right));
        if go_l || go_r {
            if let Some(mut small) = j.spare[0].take() {
                let (li, ri) = j.idx.split_at(at);
                let left_smaller = li.len() <= ri.len();
                let (few, many) = if left_smaller { (li, ri) } else { (ri, li) };
                let mut states = states;
                self.hist(r, shape, few, &mut small, states.as_deref_mut())?;
                let large = match p.hist.take() {
                    Some(mut h) => {
                        super::simd::wide(
                            #[inline(always)]
                            || {
                                for (a, b) in h.iter_mut().zip(&small) {
                                    *a -= b;
                                }
                            },
                        );
                        Some(h)
                    }
                    None => match j.spare[1].take() {
                        Some(mut h) => {
                            self.hist(r, shape, many, &mut h, states)?;
                            Some(h)
                        }
                        None => None,
                    },
                };
                (left.hist, right.hist) = if left_smaller {
                    (Some(small), large)
                } else {
                    (large, Some(small))
                };
                if go_l {
                    self.search(r, shape, &mut left, on_all)?;
                }
                if go_r {
                    self.search(r, shape, &mut right, on_all)?;
                }
            }
        }
        j.children = Some((left, right));
        Ok(())
    }

    fn splittable(&self, c: &Cand) -> bool {
        c.depth < self.config.max_depth
            && c.sums[0] >= self.config.min_split
            && c.end - c.start >= 2
            && !self.crit.pure(&c.sums)
    }

    /// The histogram of `rows`, on all cores when given buffers for it.
    fn hist(
        &self,
        r: Recs<'_>,
        shape: Shape,
        rows: &[u32],
        hist: &mut [i32],
        states: Option<&mut Vec<i32>>,
    ) -> Result<()> {
        let hl = hist.len();
        let m = rows.len();
        // Each block must outweigh zeroing and adding up its histogram.
        let blocks = (m * r.features.len() * shape.lanes / hl.saturating_mul(8).max(1))
            .clamp(1, 2 * looma::current_num_threads());
        let states = match states {
            Some(s) if blocks > 1 && m > SMALL => s,
            _ => {
                shape.fill(r, rows, hist);
                return Ok(());
            }
        };
        let len = blocks * hl;
        if states.len() < len {
            states
                .try_reserve(len - states.len())
                .map_err(|_| TOO_LARGE)?;
            states.resize(len, 0);
        }
        let states = &mut states[..len];
        states
            .par_chunks_mut(hl)
            .enumerate()
            .for_each(|(b, h)| shape.fill(r, &rows[par::block_range(b, m, blocks)], h));
        let states = &states[..];
        // Whole-number sums: the same whatever the number of blocks.
        par::rows(hist, 1, blocks, |first, out| {
            super::simd::wide(
                #[inline(always)]
                || {
                    out.copy_from_slice(&states[first..first + out.len()]);
                    for b in 1..blocks {
                        for (o, v) in out.iter_mut().zip(&states[b * hl + first..]) {
                            *o += v;
                        }
                    }
                },
            );
        });
        Ok(())
    }

    /// Finds the best split of `c` from its histogram.
    fn search(&self, r: Recs<'_>, shape: Shape, c: &mut Cand, on_all: bool) -> Result<()> {
        c.split = None;
        if !self.splittable(c) {
            return Ok(());
        }
        let Some(hist) = &c.hist else {
            return Ok(());
        };
        let dim = self.crit.dim();
        let fl = shape.slots * shape.lanes;
        let (bins, crit) = (self.bins, self.crit);
        let ctx = SearchCtx {
            crit,
            sums: &c.sums,
            lo: c.lo,
            hi: c.hi,
            parent: crit.score(&c.sums, c.lo, c.hi),
            empty: 1e-12 * c.sums[0].abs(),
        };
        let codes = bins.max_bins;
        let ridge = crit.ridge();
        let one = |pos: usize| {
            let f = r.features[pos] as usize;
            if let Some(ridge) = ridge {
                if !bins.kinds.is_cat(f) && !bins.kinds.missing[f] && crit.monotone(f) == 0 {
                    let h = &hist[pos * fl..(pos + 1) * fl];
                    let n = bins.cuts[f].len();
                    return r.best_ridge(ridge, h, shape.lanes, n, ctx.parent, ctx.empty);
                }
            }
            with_scratch((codes + 3) * dim, 0.0, |buf| {
                let (h, buf) = buf.split_at_mut(codes * dim);
                r.widen_all(&hist[pos * fl..(pos + 1) * fl], shape.lanes, h, dim);
                if bins.kinds.is_cat(f) {
                    ctx.best_cat(bins, f, h, buf)
                } else {
                    ctx.best_amount(bins, f, h, buf)
                }
            })
            .unwrap_or((f64::NEG_INFINITY, 0))
        };
        let d = r.features.len();
        let mut best = with_best(d)?;
        if on_all {
            par::rows(&mut best, 1, codes * dim * 4, |first, block| {
                for (j, o) in block.iter_mut().enumerate() {
                    *o = one(first + j);
                }
            });
        } else {
            for (pos, o) in best.iter_mut().enumerate() {
                *o = one(pos);
            }
        }
        let floor = if self.config.allow_equal {
            self.config.min_gain - 1e-12 * (1.0 + ctx.parent.abs())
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
            return Ok(());
        };
        let mut h = try_vec(codes * dim, 0.0)?;
        r.widen_all(&hist[pos * fl..(pos + 1) * fl], shape.lanes, &mut h, dim);
        c.split = Some(super::grow::read_split(
            crit,
            bins,
            r.features[pos] as usize,
            &h,
            gain,
            code,
        )?);
        Ok(())
    }
}

impl QuantGrown {
    /// Adds each row's leaf values to its `k` scores in `scores`, from
    /// value `class` on, on all cores.
    ///
    /// A leaf's rows are in increasing order, so each block of rows takes
    /// its share of every leaf as one run.
    pub fn add_to(&self, bins: &Bins, idx: &[u32], scores: &mut [f64], k: usize, class: usize) {
        let (t, w) = (&self.tree, self.tree.width);
        par::rows(scores, k, 8 * w, |first, block| {
            let last = first + block.len() / k;
            for s in &self.spans {
                let run = &idx[s.start..s.end];
                let a = run.partition_point(|&i| (i as usize) < first);
                let b = a + run[a..].partition_point(|&i| (i as usize) < last);
                let run = &run[a..b];
                let node = &t.nodes[s.node as usize];
                if node.feature == LEAF {
                    add(block, k, class, first, run, w, |_| {
                        t.values(node.left as usize)
                    });
                    continue;
                }
                // The parent of two leaves.
                let leaf = |c: u32| t.values(t.nodes[c as usize].left as usize);
                let (l, r) = (leaf(node.left), leaf(node.right));
                let col = bins.column(node.feature as usize);
                if node.set == NO_SET && !bins.kinds.missing[node.feature as usize] {
                    add(block, k, class, first, run, w, |i| {
                        if col[i] <= node.bin {
                            l
                        } else {
                            r
                        }
                    });
                } else {
                    add(block, k, class, first, run, w, |i| {
                        if t.goes_left(bins, node, col[i]) {
                            l
                        } else {
                            r
                        }
                    });
                }
            }
        });
    }
}

#[inline(always)]
fn add<'t>(
    block: &mut [f64],
    k: usize,
    class: usize,
    first: usize,
    run: &[u32],
    w: usize,
    value: impl Fn(usize) -> &'t [f64],
) {
    for &i in run {
        let i = i as usize;
        let at = (i - first) * k + class;
        for (s, v) in block[at..at + w].iter_mut().zip(value(i)) {
            *s += v;
        }
    }
}

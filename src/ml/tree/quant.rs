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
use super::group::Shared;
use super::grow::{
    deal, partition, set_of, CatSet, Criterion, Few, GrowConfig, Node, Ridge, Rule, SearchCtx,
    Split, Tree,
};
use super::grow::{LEAF, NO_SET};
use super::pairs::{open, pack, Look, Looks, Pair, Room, CELLS, DEPTH, RUN, SAMPLE};
use crate::error::{Result, StatError};
use crate::ml::{emptied, grown, par, try_vec};
use looma::prelude::*;

mod common;
pub(super) use common::with_room;
use common::Common;

/// Nodes with no more rows than this are never worth sharing out.
const SMALL: usize = 1 << 12;

/// The histograms the runs of a level's rows may take together, in bytes,
/// past two a core.
const RUN_BUDGET: usize = 32 << 20;

/// Rows looked at to tell which child of a node will be the smaller.
const PEEK: usize = 256;

/// Parents split at once, which bounds the histograms in flight.
const BATCH: usize = 64;

/// How many rows ahead to start loading a row's record.
const AHEAD: usize = 12;

/// The most bins of a feature.
const B: usize = 256;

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
    /// Rows of the whole group.
    total: usize,
    /// Which trees are looked at for pairs of features.
    pub looks: Looks,
    common: Common,
    /// Where the last tree's rows ended.
    pub spans: Vec<Span>,
    /// Each of its leaves' bounds from monotone constraints.
    pub bounds: Vec<(f64, f64)>,
    lists: Lists,
    room: Room,
}

/// What growing a tree lists, kept so that the next finds room for its own.
#[derive(Default)]
struct Lists {
    nodes: Vec<Node>,
    /// Nodes to split, those of them split at once, and their children.
    open: Vec<Cand>,
    batch: Vec<Cand>,
    next: Vec<Cand>,
    /// Nodes that ended, with their statistics.
    done: Vec<Cand>,
    /// With one question a level, the nodes yet to hear theirs.
    waiting: Vec<Cand>,
    asked: Vec<Cand>,
    jobs: Vec<Job<'static>>,
    level: Level,
}

/// What splitting a level's nodes lists. The borrowing lists are empty between
/// levels.
#[derive(Default)]
struct Level {
    plans: Vec<Plan>,
    /// How many rows of each run went left.
    lefts: Vec<usize>,
    deals: Vec<Deal<'static, 'static>>,
    whole: Vec<Deal<'static, 'static>>,
    finish: Vec<Finish<'static>>,
    moves: Vec<Finish<'static>>,
    searches: Vec<Search<'static>>,
    /// By node and feature, the best split.
    best: Vec<(f64, usize)>,
}

/// Rows `idx[start..end]` ending at `node`: a leaf, or a split of the last
/// level, whose children are both leaves.
pub(super) struct Span {
    pub start: usize,
    pub end: usize,
    pub node: u32,
}

struct Cand {
    node: usize,
    start: usize,
    end: usize,
    depth: usize,
    sums: Few,
    lo: f64,
    hi: f64,
    hist: Option<Vec<i32>>,
    split: Option<Split>,
}

/// A node's statistics and bounds.
type About<'c> = (&'c [f64], f64, f64);

impl Cand {
    /// Its histogram, and what is known of it if it `may` be split.
    fn parts(&mut self, may: bool) -> Option<(&mut [i32], Option<About<'_>>)> {
        let about = may.then_some((&self.sums[..], self.lo, self.hi));
        Some((self.hist.as_mut()?, about))
    }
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

/// How a large node is dealt.
struct Plan {
    job: usize,
    /// Rows of a run.
    len: usize,
    fill: Fill,
    /// Where its runs' histograms start, and how many integers they are.
    at: usize,
    held: usize,
}

/// Which children's histograms a run of rows adds to.
#[derive(Clone, Copy, PartialEq)]
enum Fill {
    Neither,
    Left,
    Right,
    /// The left's, then the right's.
    Both,
}

/// One step of a level's first pass.
enum Deal<'c, 'w> {
    /// A run of a large node's rows, dealt to its children.
    Run {
        way: Way<'c>,
        rows: &'c [u32],
        out: &'c mut [u32],
        fill: Fill,
        hist: &'c mut [i32],
        /// How many rows went left.
        left: usize,
    },
    /// A small node, split from start to end.
    Whole(&'c mut Job<'w>),
}

/// One step of a level's second pass.
enum Finish<'c> {
    /// A run's rows, moved to their places in the children.
    Move {
        from: (&'c [u32], &'c [u32]),
        to: (&'c mut [u32], &'c mut [u32]),
    },
    /// Some features' histograms added up from the runs', and their splits.
    Search(Search<'c>),
}

/// The features from `first` on, as many as `best` has places, of two
/// siblings' histograms, or of the root's alone.
struct Search<'c> {
    first: usize,
    /// The runs' histograms: the smaller child's, then, if `both`, the
    /// larger's, for every run in turn.
    runs: &'c [i32],
    both: bool,
    few: Side<'c>,
    /// Holds the parent's histogram unless `both`.
    many: Option<Side<'c>>,
}

struct Side<'c> {
    hist: &'c mut [i32],
    /// The node's statistics and bounds; nothing if it won't be split.
    node: Option<About<'c>>,
    best: &'c mut [(f64, usize)],
}

/// A split as a test on rows, reading their codes where they are nearest.
#[derive(Clone, Copy)]
struct Way<'c> {
    codes: &'c [u8],
    stride: usize,
    at: usize,
    rule: Rule<'c>,
    /// Whether the bin alone tells.
    plain: bool,
}

impl Way<'_> {
    #[inline(always)]
    fn code(&self, i: u32) -> u8 {
        self.codes[i as usize * self.stride + self.at]
    }

    fn deal(&self, rows: &[u32], out: &mut [u32]) -> usize {
        let b = self.rule.bin;
        if self.plain {
            deal(rows, out, &|i| self.code(i) as usize <= b)
        } else {
            deal(rows, out, &|i| self.rule.left(self.code(i)))
        }
    }

    fn partition(&self, idx: &mut [u32], tmp: &mut [u32]) -> usize {
        let b = self.rule.bin;
        if self.plain {
            partition(idx, tmp, false, |i| self.code(i) as usize <= b)
        } else {
            partition(idx, tmp, false, |i| self.rule.left(self.code(i)))
        }
    }

    /// Whether more of `rows` seem to go right than left.
    fn left_smaller(&self, rows: &[u32]) -> bool {
        let step = rows.len().div_ceil(PEEK).max(1);
        let (mut left, mut all) = (0, 0);
        for &i in rows.iter().step_by(step) {
            left += usize::from(self.rule.left(self.code(i)));
            all += 1;
        }
        2 * left <= all
    }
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

/// `len` places for best splits, with none found yet.
fn no_best(buf: &mut Vec<(f64, usize)>, len: usize) -> Result<&mut [(f64, usize)]> {
    let best = grown(buf, len, (f64::NEG_INFINITY, 0))?;
    best.fill((f64::NEG_INFINITY, 0));
    Ok(best)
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

/// A Hessian and a gradient as one number, the Hessian below.
#[inline(always)]
fn one(slot: &[i32]) -> u64 {
    u64::from(slot[0].cast_unsigned()) | u64::from(slot[1].cast_unsigned()) << 32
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
                if L == 2 {
                    // Both at once: a Hessian is never negative and the sum
                    // of a slot's fits 31 bits, so nothing carries over.
                    let add = one(&add[..2]);
                    for (f, &c) in feats.iter_mut().zip(&rec[..d]) {
                        let slot = &mut f[c as usize & (S - 1)][..2];
                        let v = one(slot).wrapping_add(add);
                        slot[0] = (v as u32).cast_signed();
                        slot[1] = ((v >> 32) as u32).cast_signed();
                    }
                    continue;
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
        super::simd::wide(
            #[inline(always)]
            || {
                let (mut gain, mut hess) = ([0.0f64; B], [0.0f64; B]);
                let whole = self.ridge_gains(ridge, hist, lanes, n, &mut gain, &mut hess);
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

    /// Adds to `gain` and `hess`, for each of the first `n` bins, the score of
    /// both sides of the threshold after it and the left one's Hessian, and
    /// returns the Hessian of all. A side may have none.
    #[inline(always)]
    fn ridge_gains(
        &self,
        ridge: Ridge,
        hist: &[i32],
        lanes: usize,
        n: usize,
        gain: &mut [f64; B],
        hess: &mut [f64; B],
    ) -> f64 {
        // Per bin, sums over all the bins up to it.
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
            for (((gain, hess), &h), &g) in gain[..n].iter_mut().zip(&mut hess[..n]).zip(&h).zip(&g)
            {
                let (hl, gl) = (f64::from(h) * uh, f64::from(g) * ug);
                *hess += hl;
                // Both sides over one division.
                let (dl, dr) = (hl + ridge.lambda, th - hl + ridge.lambda);
                let gr = tg - gl;
                *gain += (gl * gl * dr + gr * gr * dl) / (dl * dr);
            }
        }
        whole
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
            total: n,
            looks: Looks::default(),
            common: Common::default(),
            spans: Vec::new(),
            bounds: Vec::new(),
            lists: Lists::default(),
            room: Room::default(),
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
        shared: Shared<'_>,
    ) -> Result<bool> {
        let w = 2 * self.pairs;
        self.n = grads.len() / w;
        self.total = shared.rows(self.n)?;
        let Some(units) = Units::of(grads, w, self.total, shared)? else {
            return Ok(false);
        };
        self.unit = units.unit;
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
                        round(vals, inv, seed, i0 * w, int);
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

/// What whole-number Hessians and gradients are worth.
pub(super) struct Units {
    pub unit: [f64; 2],
    /// Whether all Hessians are one number.
    pub alike: bool,
}

impl Units {
    /// The units for `grads`, `w` numbers a row, of which the whole group has
    /// `total`, or nothing when a few rows' gradients are so much larger than the
    /// rest that no unit suits both.
    pub fn of(grads: &[f32], w: usize, total: usize, shared: Shared<'_>) -> Result<Option<Self>> {
        // The sums' blocks do not depend on the cores.
        let mut sizes = [Size::default(); 64];
        let n = grads.len() / w;
        let blocks = par::block_count(n, 1);
        par::blocks(&mut sizes[..blocks], n, 2 * w, |rows, out| {
            super::simd::wide(
                #[inline(always)]
                || out.measure(&grads[rows.start * w..rows.end * w]),
            );
        });
        Self::for_sizes(&sizes[..blocks], w, total, shared)
    }

    /// The same where blocks of the rows have these `sizes`.
    pub fn for_sizes(
        sizes: &[Size],
        w: usize,
        total: usize,
        shared: Shared<'_>,
    ) -> Result<Option<Self>> {
        // The unit is the smallest at which no sum can overflow 31 bits
        // and no value 15.
        let mut all = Size::default();
        for s in sizes {
            all.add(s);
        }
        if shared.on() {
            all.share(shared)?;
        }
        let room = (i32::MAX as usize).saturating_sub(total.saturating_mul(w)) as f64;
        if room < 1e6 {
            return Ok(None);
        }
        let mut units = [1.0; 2];
        for c in 0..2 {
            let unit = (all.sum[c] / room).max(f64::from(all.max[c]) / 32_000.0);
            if !unit.is_finite() {
                return Ok(None);
            }
            // Rounding adds a variance of at most |v| · unit per value:
            // keep it under a hundredth of the values' own.
            if unit * all.sum[c] > 0.01 * all.square[c] {
                return Ok(None);
            }
            if unit > 0.0 {
                units[c] = unit;
            }
        }
        let count = (total * w / 2) as f64;
        Ok(Some(Self {
            unit: units,
            alike: all.sum[0] == f64::from(all.max[0]) * count,
        }))
    }
}

/// Rounds `values`, which are Hessians and gradients in turn and the first of
/// which is the `first`th, up or down at random to whole numbers of units, `inv`
/// being 1 over those. A hash of a value's place and the `seed` draws, so that
/// the rounding does not depend on the cores.
#[inline(always)]
pub(super) fn round(values: &[f32], inv: [f32; 2], seed: u64, first: usize, out: &mut [i16]) {
    let key = (seed as u32).wrapping_add(first as u32);
    for (j, (v, q)) in values.iter().zip(out).enumerate() {
        let mut z = key.wrapping_add(j as u32).wrapping_mul(0x9E37_79B9);
        z = (z ^ (z >> 15)).wrapping_mul(0x2C1B_3C6D);
        z = (z ^ (z >> 12)).wrapping_mul(0x297A_2D39);
        let u = f32::from_bits(0x3F80_0000 | (z >> 9)) - 1.0;
        // The floor of a number made positive first, so that dropping the
        // fraction is the floor.
        let x = v * inv[j & 1] + (u + 32_768.0);
        *q = (x as i32 - 32_768) as i16;
    }
}

/// How large the Hessians and gradients are, in that order.
#[derive(Clone, Copy, Default)]
pub(super) struct Size {
    max: [f32; 2],
    sum: [f64; 2],
    square: [f64; 2],
}

impl Size {
    /// The size of some pairs.
    #[inline(always)]
    pub fn of(v: &[f32]) -> Self {
        let mut out = Self::default();
        out.measure(v);
        out
    }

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

    /// The size of the whole group's.
    fn share(&mut self, shared: Shared<'_>) -> Result<()> {
        let mut max = self.max.map(f64::from);
        shared.most(&mut max)?;
        self.max = max.map(|v| v as f32);
        shared.sum(&mut self.sum)?;
        shared.sum(&mut self.square)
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
    /// Sums the histograms of a group whose members grow the same tree.
    pub shared: Shared<'a>,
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
    /// adding each split's gain to `importance`. Where the rows ended is left in
    /// `work`.
    pub fn grow(&self, work: &mut QuantWork, importance: &mut [f64]) -> Result<Tree> {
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
            total,
            looks,
            common,
            spans,
            bounds,
            lists,
            room,
        } = work;
        let Lists {
            nodes,
            open,
            batch,
            next,
            done,
            waiting,
            asked,
            jobs: kept,
            level,
        } = lists;
        // A tree that failed may have left some.
        for list in [&mut *open, batch, next, done, waiting, asked] {
            list.clear();
        }
        nodes.clear();
        spans.clear();
        bounds.clear();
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

        let root = self.plant(r, shape, idx, take(pool, hist_len)?, states, level)?;
        nodes.push(Node::leaf(0));
        let mut sets: Vec<CatSet> = Vec::new();
        // The feature that the last of them is of.
        let mut of = usize::MAX;
        let even = self.config.even;
        // Leaves only follow the root's split, or too few rows for a sample.
        let look = !even
            && self.crit.look().is_some()
            && *pairs == 1
            && self.config.max_depth > 1
            && *total >= 16 * RUN
            && looks.due();
        let mut found = false;
        if even {
            self.sort_categories(r, shape, &root, common)?;
            common.clear(2 * shape.slots * features.len())?;
            self.ask(r, shape, std::slice::from_ref(&root), common)?;
            held += 1;
            waiting.push(root);
            let to = (&mut *open, &mut *done, &mut *asked);
            self.decide(r, shape, idx, common, waiting, to, pool, &mut held)?;
        } else {
            settle(root, open, done, pool, &mut held, max_held);
        }

        let best_first = self.config.max_leaves != usize::MAX && !even;
        while !open.is_empty() {
            if best_first {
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
                batch.push(open.swap_remove(pick));
            } else {
                // The level's nodes are in order of their rows.
                std::mem::swap(open, batch);
            }
            if even {
                self.ask_again(r, shape, idx, waiting, common, pool)?;
            }
            while !batch.is_empty() {
                let mut jobs: Vec<Job<'_>> = emptied(std::mem::take(kept));
                // Hand each parent its rows and its buffers.
                let (mut idx_rest, mut tmp_rest) = (&mut idx[..], &mut tmp[..]);
                let mut off = 0;
                for mut parent in batch.drain(..batch.len().min(BATCH)) {
                    let (s, e) = (parent.start, parent.end);
                    let (_, t) = std::mem::take(&mut idx_rest).split_at_mut(s - off);
                    let (i, t) = t.split_at_mut(e - s);
                    idx_rest = t;
                    let (_, t) = std::mem::take(&mut tmp_rest).split_at_mut(s - off);
                    let (w, t) = t.split_at_mut(e - s);
                    tmp_rest = t;
                    off = e;
                    if look && parent.depth < DEPTH && parent.depth + 1 < self.config.max_depth {
                        found |= self.look(r, shape, i, &mut parent, looks, importance, room)?;
                    }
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
                self.level(r, shape, &mut jobs, states, level)?;
                let heard = waiting.len();
                // Write the splits down in the level's order.
                for mut j in jobs.drain(..) {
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
                            // A level's nodes share theirs, but not with
                            // another feature: how many columns a category
                            // takes is kept with the set.
                            let bits = set_of(self.bins, f, &bits);
                            if of != f || sets.last().is_none_or(|s| s.bits != bits) {
                                let bits = bits.to_vec();
                                sets.push(CatSet { bits, width: 0 });
                                of = f;
                            }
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
                    if even {
                        waiting.extend([left, right]);
                        continue;
                    }
                    settle(left, next, done, pool, &mut held, max_held);
                    settle(right, next, done, pool, &mut held, max_held);
                }
                *kept = emptied(jobs);
                if even {
                    let new = &mut waiting[heard..];
                    self.ask(r, shape, new, common)?;
                    for c in new {
                        if held < max_held && c.hist.is_some() {
                            held += 1;
                        } else {
                            pool.extend(c.hist.take());
                        }
                    }
                }
            }
            if even {
                let to = (&mut *next, &mut *done, &mut *asked);
                self.decide(r, shape, idx, common, waiting, to, pool, &mut held)?;
            }
            open.append(next);
        }
        if look {
            looks.done(found);
        }
        for mut c in open.drain(..) {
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
        bounds.extend(done.iter().map(|c| (c.lo, c.hi)));
        Ok(Tree::new(nodes.to_vec(), values, width, sets))
    }

    /// Asks the nodes of `waiting` that sat out the last level again.
    fn ask_again(
        &self,
        r: Recs<'_>,
        shape: Shape,
        idx: &[u32],
        waiting: &mut [Cand],
        common: &mut Common,
        pool: &mut Vec<Vec<i32>>,
    ) -> Result<()> {
        common.clear(2 * shape.slots * r.features.len())?;
        self.ask(r, shape, waiting, common)?;
        for c in waiting.iter_mut().filter(|c| c.hist.is_none()) {
            c.hist = Some(self.refill(r, shape, &idx[c.start..c.end], pool)?);
            self.ask(r, shape, std::slice::from_ref(c), common)?;
            pool.extend(c.hist.take());
        }
        Ok(())
    }

    /// The histogram of a node that was not kept.
    fn refill(
        &self,
        r: Recs<'_>,
        shape: Shape,
        rows: &[u32],
        pool: &mut Vec<Vec<i32>>,
    ) -> Result<Vec<i32>> {
        let mut hist = take(pool, r.features.len() * shape.slots * shape.lanes)?;
        shape.fill(r, rows, &mut hist);
        if self.shared.on() {
            self.shared.sum_whole(&mut hist)?;
        }
        Ok(hist)
    }

    /// Splits the nodes of `waiting` by the question that gains them the most
    /// together. Those that it splits go to `open` and those that no later
    /// question may split to `done`.
    #[allow(clippy::too_many_arguments)]
    fn decide(
        &self,
        r: Recs<'_>,
        shape: Shape,
        idx: &[u32],
        common: &Common,
        waiting: &mut Vec<Cand>,
        (open, done, nodes): (&mut Vec<Cand>, &mut Vec<Cand>, &mut Vec<Cand>),
        pool: &mut Vec<Vec<i32>>,
        held: &mut usize,
    ) -> Result<()> {
        let question = common.best(shape);
        std::mem::swap(nodes, waiting);
        let mut end = |mut c: Cand, pool: &mut Vec<Vec<i32>>| {
            *held -= usize::from(c.hist.is_some());
            pool.extend(c.hist.take());
            done.push(c);
        };
        // `open` has to be in the order of the rows.
        nodes.sort_unstable_by_key(|c| c.start);
        for mut c in nodes.drain(..) {
            let may = question.filter(|_| self.splittable(&c));
            if let Some(q) = may {
                c.split = match &c.hist {
                    Some(h) => self.answer(r, shape, q, &c, h, common)?,
                    None => {
                        let h = self.refill(r, shape, &idx[c.start..c.end], pool)?;
                        let split = self.answer(r, shape, q, &c, &h, common)?;
                        pool.push(h);
                        split
                    }
                };
            }
            if c.split.is_some() {
                open.push(c);
            } else if may.is_some() && c.depth + 1 < self.config.max_depth {
                c.depth += 1;
                waiting.push(c);
            } else {
                end(c, pool);
            }
        }
        // No node took a question that gained next to nothing.
        if open.is_empty() {
            waiting.drain(..).for_each(|c| end(c, pool));
        }
        Ok(())
    }

    /// Gives a node near the top the split that does best with those after
    /// it, if that is clearly better than the one that does best alone, and
    /// returns whether it did.
    #[allow(clippy::too_many_arguments)]
    fn look(
        &self,
        r: Recs<'_>,
        shape: Shape,
        rows: &[u32],
        c: &mut Cand,
        looks: &Looks,
        importance: &[f64],
        room: &mut Room,
    ) -> Result<bool> {
        let (Some(split), Some(hist), Some(ridge)) = (&c.split, &c.hist, self.crit.look()) else {
            return Ok(false);
        };
        let bins = self.bins;
        // Where in the records the features are that vary.
        let Room {
            feats,
            rest,
            sums,
            groups,
            cells,
            stats,
            codes,
            grids,
            pairs,
        } = room;
        feats.clear();
        feats.extend((0..r.features.len()).filter(|&p| {
            let f = r.features[p] as usize;
            !bins.cuts[f].is_empty() || bins.kinds.missing[f]
        }));
        looks.draw(feats, rest, |p| {
            let f = r.features[p] as usize;
            if f == split.feature {
                f64::INFINITY
            } else {
                importance[f]
            }
        });
        let now = feats
            .iter()
            .position(|&p| r.features[p] as usize == split.feature);
        // Whole runs of rows, spread evenly.
        let runs = (rows.len() / RUN).min((SAMPLE / RUN).div_ceil(self.shared.size()));
        let mut seen = [(runs * RUN) as f64, rows.len() as f64];
        self.shared.sum(&mut seen)?;
        let (Some(now), true) = (now, seen[0] >= (16 * RUN) as f64) else {
            return Ok(false);
        };
        let (d, m) = (feats.len(), runs * RUN);
        let run = |k: usize| {
            let at = (k as u64 * (rows.len() / RUN) as u64 / runs.max(1) as u64) as usize * RUN;
            rows[at..at + RUN]
                .iter()
                .map(|&i| &r.recs[i as usize * r.stride..(i as usize + 1) * r.stride])
        };
        let (dim, fl) = (self.crit.dim(), shape.slots * shape.lanes);
        let h = grown(sums, bins.max_bins * dim, 0.0)?;
        let groups = grown(groups, d, [0u8; 256])?;
        for (to, &p) in groups.iter_mut().zip(&*feats) {
            let f = r.features[p] as usize;
            // Missing values come last, so that a split sends them right.
            let n = (bins.cuts[f].len() + 1 + usize::from(bins.kinds.missing[f])).min(256);
            let mut order: [u8; 256] = std::array::from_fn(|c| c as u8);
            if bins.kinds.is_cat(f) {
                // Categories are in the order that splits cut them in.
                r.widen_all(&hist[p * fl..(p + 1) * fl], shape.lanes, h, dim);
                let key = |c: u8| {
                    let at = usize::from(c) * dim;
                    self.crit.cat_key(&h[at..at + dim], 0)
                };
                order[..n].sort_by(|&a, &b| key(a).total_cmp(&key(b)));
            }
            for (rank, &c) in order[..n].iter().enumerate() {
                to[usize::from(c)] = (rank * CELLS / n) as u8;
            }
        }
        let (cells, stats) = (grown(cells, d * m, 0)?, grown(stats, m, 0)?);
        let (groups, feats) = (&*groups, &*feats);
        cells
            .par_chunks_mut(d * RUN)
            .zip(stats.par_chunks_mut(RUN))
            .enumerate()
            .for_each(|(k, (cells, stats))| {
                for (j, (rec, s)) in run(k).zip(stats).enumerate() {
                    let v = |k: usize| i16::from_le_bytes([rec[r.at + k], rec[r.at + k + 1]]);
                    *s = pack(v(0), v(2));
                    let cells = cells.as_chunks_mut::<RUN>().0;
                    for ((c, to), &p) in cells.iter_mut().zip(groups).zip(feats) {
                        c[j] = to[usize::from(rec[p])];
                    }
                }
            });
        // A few huge gradients would drown the rest.
        let mut all = [stats.iter().map(|&s| open(s)[1].abs()).sum::<f64>()];
        self.shared.sum(&mut all)?;
        let most = (5.0 * all[0] / seen[0]).min(f64::from(i16::MAX)) as i16;
        let [mut gg, mut hh, mut g_, mut h_] = [0.0; 4];
        for s in &mut *stats {
            let [h, g] = open(*s).map(|v| v as i16);
            let g = g.clamp(-most, most);
            *s = pack(h, g);
            let (h, g) = (f64::from(h) * r.unit[0], f64::from(g) * r.unit[1]);
            (gg, hh, g_, h_) = (gg + g * g, hh + h, g_ + g, h_ + h);
        }
        let mut parts = [gg, hh, g_, h_];
        self.shared.sum(&mut parts)?;
        let [gg, hh, g_, h_] = parts;
        let share = seen[0] / seen[1];
        let look = Look {
            d,
            cells,
            stats,
            unit: r.unit,
            ridge: Ridge {
                lambda: ridge.lambda * share,
                least: ridge.least * share,
            },
            shared: self.shared,
        };
        let all: &[Pair] = look.all(grids, pairs)?;
        let mut best = all[now];
        for p in all {
            let f = r.features[feats[p.feature]] as usize;
            // Only a feature free to be cut anywhere may take the place.
            let free = !bins.kinds.is_cat(f) && self.crit.monotone(f) == 0;
            if free && p.score > best.score {
                best = *p;
            }
        }
        // By more than chance gives the best of so many pairs.
        let (old, chance) = (all[now].score, gg / hh);
        let base = g_ * g_ / (h_ + look.ridge.lambda);
        if best.feature == now
            || !(best.score - old > 10.0 * chance && best.score - base > 1.03 * (old - base))
        {
            return Ok(false);
        }
        let p = feats[best.feature];
        let codes = grown(codes, m, 0)?;
        for (k, o) in codes.as_chunks_mut::<RUN>().0.iter_mut().enumerate() {
            for (o, rec) in o.iter_mut().zip(run(k)) {
                *o = rec[p];
            }
        }
        let Some(bin) = look.refine(best, codes)? else {
            return Ok(false);
        };
        let f = r.features[p] as usize;
        r.widen_all(&hist[p * fl..(p + 1) * fl], shape.lanes, h, dim);
        let mut split = super::grow::read_split(self.crit, bins, f, h, 0.0, 2 * bin)?;
        let right = self.right_sums(c, &split);
        if !self.crit.valid(&split.left) || !self.crit.valid(&right) {
            return Ok(false);
        }
        // Alone it may gain nothing; the feature counts for what it adds.
        let score = |s: &[f64]| self.crit.score(s, c.lo, c.hi);
        let own = score(&split.left) + score(&right) - score(&c.sums);
        split.gain = own.max((best.score - old) / share);
        c.split = Some(split);
        Ok(true)
    }

    /// Whether `parent`'s children end the tree and may keep its rows
    /// together, unmoved.
    fn together(&self, parent: &Cand) -> bool {
        !self.leaf_ranges && parent.depth + 1 >= self.config.max_depth
    }

    /// Splits every job's parent. Rounds are short and a parallel step costs
    /// a wake-up of every core, dear in a virtual machine and dearer in a
    /// sandbox, so a whole level takes two steps at most, however many
    /// nodes it has: first the rows are dealt to the children, large nodes'
    /// in runs, each adding its rows to a histogram of its own while they
    /// are at hand; then they are moved, and the histograms added up and
    /// searched feature by feature. Small nodes take the first step only.
    fn level(
        &self,
        r: Recs<'_>,
        shape: Shape,
        jobs: &mut [Job<'_>],
        states: &mut Vec<i32>,
        lists: &mut Level,
    ) -> Result<()> {
        // Splits that end the tree have nothing to move or to search.
        let busy = |j: &Job<'_>| !self.together(&j.parent);
        let total: usize = jobs.iter().filter(|j| busy(j)).map(|j| j.idx.len()).sum();
        let d = r.features.len();
        let threads = looma::current_num_threads();
        // A group adds up a whole level's histograms at once.
        let group = self.shared.on();
        if !group && (threads <= 1 || total * d < par::MIN_PARALLEL_WORK / 4) {
            for j in jobs {
                self.run(r, shape, j);
            }
            return Ok(());
        }
        let fl = shape.slots * shape.lanes;
        let hl = d * fl;
        // Runs a level is cut into, and the rows of one.
        let runs = (RUN_BUDGET / (hl.max(1) * 4)).clamp(2 * threads, 4 * threads);
        let per = total.div_ceil(runs).max(SMALL);

        let Level {
            plans,
            lefts,
            deals,
            whole: wholes,
            finish,
            moves: moved,
            best,
            ..
        } = lists;
        plans.clear();
        lefts.clear();
        let mut held = 0;
        for (k, j) in jobs.iter().enumerate() {
            let m = j.idx.len();
            let Some(split) = &j.parent.split else {
                continue;
            };
            if !busy(j) || !group && m <= per {
                continue;
            }
            // Whether a child may be split again, by all but its rows.
            let may = j.spare[0].is_some() && {
                let right = self.right_sums(&j.parent, split);
                self.worth(&split.left) || self.worth(&right)
            };
            let fill = if !may {
                Fill::Neither
            } else if j.parent.hist.is_none() {
                Fill::Both
            } else if if group {
                split.left[0] <= self.right_sums(&j.parent, split)[0]
            } else {
                self.way(r, split).left_smaller(j.idx)
            } {
                Fill::Left
            } else {
                Fill::Right
            };
            // Each run must outweigh zeroing and adding up its histogram.
            let most = if may {
                (m / (8 * shape.slots)).max(1)
            } else {
                usize::MAX
            };
            // A member of a group may have none of the node's rows.
            let cuts = m.div_ceil(per).min(most).max(1);
            let own = match fill {
                Fill::Neither => 0,
                Fill::Both => 2 * hl,
                _ => hl,
            };
            plans.push(Plan {
                job: k,
                len: m.div_ceil(cuts).max(1),
                fill,
                at: held,
                held: cuts * own,
            });
            held += cuts * own;
        }
        let runs = grown(states, held, 0)?;

        // The first step.
        {
            let mut steps: Vec<Deal<'_, '_>> = emptied(std::mem::take(deals));
            let mut whole: Vec<Deal<'_, '_>> = emptied(std::mem::take(wholes));
            let mut plan = plans.iter().peekable();
            let mut rest = &mut runs[..];
            for (k, j) in jobs.iter_mut().enumerate() {
                let Some(p) = plan.next_if(|p| p.job == k) else {
                    if busy(j) {
                        whole.push(Deal::Whole(j));
                    } else {
                        self.run(r, shape, j);
                    }
                    continue;
                };
                let (mut mine, after) = std::mem::take(&mut rest).split_at_mut(p.held);
                rest = after;
                let Some(split) = &j.parent.split else {
                    continue;
                };
                let way = self.way(r, split);
                let cuts = j.idx.len().div_ceil(p.len);
                if cuts == 0 {
                    mine.fill(0);
                    continue;
                }
                let each = p.held / cuts;
                for (rows, out) in j.idx.chunks(p.len).zip(j.tmp.chunks_mut(p.len)) {
                    let (hist, after) = std::mem::take(&mut mine).split_at_mut(each);
                    mine = after;
                    steps.push(Deal::Run {
                        way,
                        rows,
                        out,
                        fill: p.fill,
                        hist,
                        left: 0,
                    });
                }
            }
            steps.append(&mut whole);
            steps.par_iter_mut().for_each(|s| match s {
                Deal::Whole(j) => self.run(r, shape, j),
                Deal::Run {
                    way,
                    rows,
                    out,
                    fill,
                    hist,
                    left,
                } => {
                    let at = way.deal(rows, out);
                    *left = at;
                    let (l, r_) = out.split_at(at);
                    match fill {
                        Fill::Neither => {}
                        Fill::Left => shape.fill(r, l, hist),
                        Fill::Right => shape.fill(r, r_, hist),
                        Fill::Both => {
                            let (a, b) = hist.split_at_mut(hl);
                            shape.fill(r, l, a);
                            shape.fill(r, r_, b);
                        }
                    }
                }
            });
            lefts.extend(steps.iter().filter_map(|s| match s {
                Deal::Run { left, .. } => Some(*left),
                Deal::Whole(_) => None,
            }));
            (*deals, *wholes) = (emptied(steps), emptied(whole));
        }
        if plans.is_empty() {
            return Ok(());
        }

        if group {
            // Each node's runs into its first, then those across the group.
            let mut to = 0;
            for p in &mut *plans {
                let own = match p.fill {
                    Fill::Neither => continue,
                    Fill::Both => 2 * hl,
                    _ => hl,
                };
                let (first, rest) = runs[p.at..p.at + p.held].split_at_mut(own);
                for run in rest.chunks_exact(own) {
                    first.iter_mut().zip(run).for_each(|(a, b)| *a += b);
                }
                runs.copy_within(p.at..p.at + own, to);
                (p.at, p.held) = (to, own);
                to += own;
            }
            self.shared.sum_whole(&mut runs[..to])?;
        }

        // The children, now that their rows are counted.
        let mut done = 0;
        for p in &*plans {
            let j = &mut jobs[p.job];
            let cuts = j.idx.len().div_ceil(p.len);
            let at = lefts[done..done + cuts].iter().sum();
            done += cuts;
            let Some((mut left, mut right)) = self.children(&j.parent, at) else {
                continue;
            };
            if self.splittable(&left) || self.splittable(&right) {
                let few = j.spare[0].take();
                let many = j.parent.hist.take().or_else(|| j.spare[1].take());
                (left.hist, right.hist) = if p.fill == Fill::Right {
                    (many, few)
                } else {
                    (few, many)
                };
            }
            j.children = Some((left, right));
        }

        // The second step.
        let best = no_best(best, 2 * d * plans.len())?;
        {
            // Features taken together.
            let some = (d * plans.len()).div_ceil(4 * threads).max(1);
            let mut steps: Vec<Finish<'_>> = emptied(std::mem::take(finish));
            let mut moves: Vec<Finish<'_>> = emptied(std::mem::take(moved));
            let mut lefts = &lefts[..];
            let mut plan = plans.iter().zip(best.chunks_exact_mut(2 * d)).peekable();
            for (k, j) in jobs.iter_mut().enumerate() {
                let Some((p, best)) = plan.next_if(|p| p.0.job == k) else {
                    continue;
                };
                let Some((left, right)) = &mut j.children else {
                    continue;
                };
                let (mine, after) = lefts.split_at(j.idx.len().div_ceil(p.len));
                lefts = after;
                let (mut to_l, mut to_r) = j.idx.split_at_mut(mine.iter().sum());
                for (out, &l) in j.tmp.chunks(p.len).zip(mine) {
                    let from = out.split_at(l);
                    let (a, rest) = std::mem::take(&mut to_l).split_at_mut(from.0.len());
                    to_l = rest;
                    let (b, rest) = std::mem::take(&mut to_r).split_at_mut(from.1.len());
                    to_r = rest;
                    moves.push(Finish::Move { from, to: (a, b) });
                }
                let may = [&*left, &*right].map(|c| self.picks() && self.splittable(c));
                let (Some(l), Some(r)) = (left.parts(may[0]), right.parts(may[1])) else {
                    continue;
                };
                let (few, many) = if p.fill == Fill::Right {
                    (r, l)
                } else {
                    (l, r)
                };
                let of = [few.1, many.1];
                let (a, b) = best.split_at_mut(d);
                let few = few.0.chunks_mut(some * fl).zip(a.chunks_mut(some));
                let many = many.0.chunks_mut(some * fl).zip(b.chunks_mut(some));
                for (g, ((h, best), (h2, best2))) in few.zip(many).enumerate() {
                    steps.push(Finish::Search(Search {
                        first: g * some,
                        runs: &runs[p.at..p.at + p.held],
                        both: p.fill == Fill::Both,
                        few: Side {
                            hist: h,
                            node: of[0],
                            best,
                        },
                        many: Some(Side {
                            hist: h2,
                            node: of[1],
                            best: best2,
                        }),
                    }));
                }
            }
            steps.append(&mut moves);
            steps.par_iter_mut().for_each(|s| match s {
                Finish::Move { from, to } => {
                    to.0.copy_from_slice(from.0);
                    to.1.copy_from_slice(from.1);
                }
                Finish::Search(s) => self.search_some(r, shape, hl, s),
            });
            (*finish, *moved) = (emptied(steps), emptied(moves));
        }
        if !self.picks() {
            return Ok(());
        }
        for (p, best) in plans.iter().zip(best.chunks_exact(2 * d)) {
            let Some((left, right)) = &mut jobs[p.job].children else {
                continue;
            };
            let (few, many) = if p.fill == Fill::Right {
                (right, left)
            } else {
                (left, right)
            };
            for (c, best) in [(few, &best[..d]), (many, &best[d..])] {
                let pick = self.pick(c, best.iter().copied());
                self.choose(r, shape, c, pick)?;
            }
        }
        Ok(())
    }

    /// The root with its histogram, in `hist`, and its best split.
    fn plant(
        &self,
        r: Recs<'_>,
        shape: Shape,
        idx: &[u32],
        mut hist: Vec<i32>,
        states: &mut Vec<i32>,
        lists: &mut Level,
    ) -> Result<Cand> {
        let (d, fl) = (r.features.len(), shape.slots * shape.lanes);
        let hl = d * fl;
        let threads = looma::current_num_threads();
        let runs = (RUN_BUDGET / (hl.max(1) * 4)).clamp(2 * threads, 4 * threads);
        let cuts = if threads <= 1 {
            1
        } else {
            (idx.len() / (8 * shape.slots)).clamp(1, runs)
        };
        let len = idx.len().div_ceil(cuts).max(1);
        let cuts = idx.len().div_ceil(len);
        let runs = if cuts > 1 {
            let runs = grown(states, cuts * hl, 0)?;
            runs.par_chunks_mut(hl)
                .zip(idx.par_chunks(len))
                .for_each(|(h, rows)| shape.fill(r, rows, h));
            if self.shared.on() {
                add_up(&mut hist, runs, hl, 0);
                &[]
            } else {
                &runs[..]
            }
        } else {
            shape.fill(r, idx, &mut hist);
            &[]
        };
        self.shared
            .sum_whole(if self.shared.on() { &mut hist } else { &mut [] })?;
        // Every row is in some bin of the first feature.
        let mut sums = Few::zeros(self.crit.dim())?;
        let mut tot = [0i64; 2 * MAX_CLASSES];
        let whole = if runs.is_empty() { &hist } else { runs };
        for h in whole.chunks_exact(hl) {
            for e in h[..fl].chunks_exact(shape.lanes) {
                for (t, &v) in tot.iter_mut().zip(e) {
                    *t += i64::from(v);
                }
            }
        }
        r.widen(tot.iter().map(|&v| v as f64), &mut sums);
        let mut root = Cand {
            node: 0,
            start: 0,
            end: idx.len(),
            depth: 0,
            sums,
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            hist: None,
            split: None,
        };
        let best = no_best(&mut lists.best, d)?;
        {
            let node =
                (self.picks() && self.splittable(&root)).then_some((&*root.sums, root.lo, root.hi));
            let some = d.div_ceil(4 * threads).max(1);
            let steps = hist
                .chunks_mut(some * fl)
                .zip(best.chunks_mut(some))
                .enumerate()
                .map(|(g, (hist, best))| Search {
                    first: g * some,
                    runs,
                    both: false,
                    few: Side { hist, node, best },
                    many: None,
                });
            if cuts > 1 {
                let mut all: Vec<Search<'_>> = emptied(std::mem::take(&mut lists.searches));
                all.extend(steps);
                all.par_iter_mut()
                    .for_each(|s| self.search_some(r, shape, hl, s));
                lists.searches = emptied(all);
            } else {
                steps
                    .into_iter()
                    .for_each(|mut s| self.search_some(r, shape, hl, &mut s));
            }
        }
        root.hist = Some(hist);
        if self.picks() {
            let pick = self.pick(&root, best.iter().copied());
            self.choose(r, shape, &mut root, pick)?;
        }
        Ok(root)
    }

    /// Adds up some features' histograms and finds their best splits.
    fn search_some(&self, r: Recs<'_>, shape: Shape, hl: usize, s: &mut Search<'_>) {
        let fl = shape.slots * shape.lanes;
        let of = |(sums, lo, hi)| self.ctx(sums, lo, hi);
        let few_ctx = s.few.node.map(of);
        let many_ctx = s.many.as_ref().and_then(|m| m.node).map(of);
        for g in 0..s.few.best.len() {
            let (pos, own) = (s.first + g, g * fl..(g + 1) * fl);
            let few = &mut s.few.hist[own.clone()];
            let each = if s.both { 2 * hl } else { hl };
            add_up(few, s.runs, each, pos * fl);
            if let Some(ctx) = &few_ctx {
                s.few.best[g] = self.best_of(r, shape, ctx, pos, few);
            }
            let Some(many) = &mut s.many else {
                continue;
            };
            let all = &mut many.hist[own];
            if s.both {
                add_up(all, s.runs, each, hl + pos * fl);
            } else {
                subtract(all, few);
            }
            if let Some(ctx) = &many_ctx {
                many.best[g] = self.best_of(r, shape, ctx, pos, all);
            }
        }
    }

    /// The statistics `split` leaves to the right child.
    fn right_sums(&self, p: &Cand, split: &Split) -> Few {
        let mut right = p.sums.clone();
        for (r, l) in right.iter_mut().zip(split.left.iter()) {
            *r -= l;
        }
        right[0] = right[0].max(0.0);
        right
    }

    /// `p`'s split as a test on rows.
    fn way<'c>(&'c self, r: Recs<'c>, split: &'c Split) -> Way<'c> {
        let f = split.feature;
        let rule = Rule {
            bin: split.bin,
            miss: self.bins.miss_code(f),
            miss_left: split.miss_left,
            set: split.set.as_ref().map(|s| &s[..]),
        };
        let plain = rule.set.is_none() && !self.bins.kinds.missing[f];
        let (codes, stride, at) = if r.sampled {
            let mut at = r.features.iter();
            let at = at.position(|&g| g as usize == f).unwrap_or(0);
            (r.recs, r.stride, at)
        } else {
            (self.bins.column(f), 1, 0)
        };
        Way {
            codes,
            stride,
            at,
            rule,
            plain,
        }
    }

    /// `p`'s children, of which the left takes `at` rows, without
    /// histograms.
    fn children(&self, p: &Cand, at: usize) -> Option<(Cand, Cand)> {
        let split = p.split.as_ref()?;
        let right_sums = self.right_sums(p, split);
        // Monotone constraints narrow the children's output bounds.
        let (mut l_lo, mut l_hi, mut r_lo, mut r_hi) = (p.lo, p.hi, p.lo, p.hi);
        let m = self.crit.monotone(split.feature);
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
        let left = Cand {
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
        let right = Cand {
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
        Some((left, right))
    }

    /// Splits one parent on this core: moves its rows, builds the smaller
    /// child's histogram, takes the larger's as the difference, and finds
    /// both children's best splits.
    fn run(&self, r: Recs<'_>, shape: Shape, j: &mut Job<'_>) {
        if let Err(e) = self.try_run(r, shape, j) {
            j.failed = Some(e);
        }
    }

    /// Whether nodes pick their own splits.
    fn picks(&self) -> bool {
        !self.config.even
    }

    fn try_run(&self, r: Recs<'_>, shape: Shape, j: &mut Job<'_>) -> Result<()> {
        let p = &mut j.parent;
        let Some(split) = &p.split else {
            return Ok(());
        };
        let at = if self.together(p) {
            0
        } else {
            self.way(r, split).partition(j.idx, j.tmp)
        };
        let Some((mut left, mut right)) = self.children(p, at) else {
            return Ok(());
        };
        if self.splittable(&left) || self.splittable(&right) {
            if let Some(mut small) = j.spare[0].take() {
                let (li, ri) = j.idx.split_at(at);
                let left_smaller = li.len() <= ri.len();
                let (few, many) = if left_smaller { (li, ri) } else { (ri, li) };
                shape.fill(r, few, &mut small);
                let large = match p.hist.take() {
                    Some(mut h) => {
                        subtract(&mut h, &small);
                        Some(h)
                    }
                    None => j.spare[1].take().map(|mut h| {
                        shape.fill(r, many, &mut h);
                        h
                    }),
                };
                (left.hist, right.hist) = if left_smaller {
                    (Some(small), large)
                } else {
                    (large, Some(small))
                };
                if self.picks() {
                    self.search(r, shape, &mut left)?;
                    self.search(r, shape, &mut right)?;
                }
            }
        }
        j.children = Some((left, right));
        Ok(())
    }

    fn splittable(&self, c: &Cand) -> bool {
        let rows = self.shared.on() || c.end - c.start >= 2;
        c.depth < self.config.max_depth && rows && self.worth(&c.sums)
    }

    /// Whether a node of these statistics may be split.
    fn worth(&self, sums: &[f64]) -> bool {
        sums[0] >= self.config.min_split && !self.crit.pure(sums)
    }

    fn ctx<'c>(&'c self, sums: &'c [f64], lo: f64, hi: f64) -> SearchCtx<'c, C> {
        SearchCtx {
            crit: self.crit,
            sums,
            lo,
            hi,
            parent: self.crit.score(sums, lo, hi),
            empty: 1e-12 * sums[0].abs(),
        }
    }

    /// The best split on the feature at `pos`, whose histogram is `hist`.
    fn best_of(
        &self,
        r: Recs<'_>,
        shape: Shape,
        ctx: &SearchCtx<'_, C>,
        pos: usize,
        hist: &[i32],
    ) -> (f64, usize) {
        let (bins, crit) = (self.bins, self.crit);
        let (dim, codes) = (crit.dim(), bins.max_bins);
        let f = r.features[pos] as usize;
        if let Some(ridge) = crit.ridge() {
            if !bins.kinds.is_cat(f) && !bins.kinds.missing[f] && crit.monotone(f) == 0 {
                let n = bins.cuts[f].len();
                return r.best_ridge(ridge, hist, shape.lanes, n, ctx.parent, ctx.empty);
            }
        }
        with_room((codes + 3) * dim, |buf| {
            let (h, buf) = buf.split_at_mut(codes * dim);
            r.widen_all(hist, shape.lanes, h, dim);
            if bins.kinds.is_cat(f) {
                ctx.best_cat(bins, f, h, buf)
            } else {
                ctx.best_amount(bins, f, h, buf)
            }
        })
        .unwrap_or((f64::NEG_INFINITY, 0))
    }

    /// Finds the best split of `c` from its histogram, on this core.
    fn search(&self, r: Recs<'_>, shape: Shape, c: &mut Cand) -> Result<()> {
        let Some(hist) = c.hist.as_ref().filter(|_| self.splittable(c)) else {
            return Ok(());
        };
        let ctx = self.ctx(&c.sums, c.lo, c.hi);
        let feats = hist.chunks_exact(shape.slots * shape.lanes).enumerate();
        let pick = self.pick(
            c,
            feats.map(|(pos, h)| self.best_of(r, shape, &ctx, pos, h)),
        );
        self.choose(r, shape, c, pick)
    }

    /// The best of the features' best splits, `best`, by gain, feature and place, if
    /// it gains `c` enough.
    fn pick(
        &self,
        c: &Cand,
        best: impl Iterator<Item = (f64, usize)>,
    ) -> Option<(f64, usize, usize)> {
        let floor = if self.config.allow_equal {
            let parent = self.crit.score(&c.sums, c.lo, c.hi);
            self.config.min_gain - 1e-12 * (1.0 + parent.abs())
        } else {
            self.config.min_gain
        };
        let mut pick: Option<(f64, usize, usize)> = None;
        for (pos, (gain, code)) in best.enumerate() {
            if gain > floor && gain.is_finite() && pick.is_none_or(|p| gain > p.0) {
                pick = Some((gain, pos, code));
            }
        }
        pick
    }

    /// Gives `c` the split that `pick` found, or none.
    fn choose(
        &self,
        r: Recs<'_>,
        shape: Shape,
        c: &mut Cand,
        pick: Option<(f64, usize, usize)>,
    ) -> Result<()> {
        c.split = None;
        let Some(hist) = c.hist.as_ref().filter(|_| self.splittable(c)) else {
            return Ok(());
        };
        let Some((gain, pos, code)) = pick else {
            return Ok(());
        };
        let (dim, fl) = (self.crit.dim(), shape.slots * shape.lanes);
        let f = r.features[pos] as usize;
        let read = |h: &mut [f64]| {
            r.widen_all(&hist[pos * fl..(pos + 1) * fl], shape.lanes, h, dim);
            super::grow::read_split(self.crit, self.bins, f, h, gain, code)
        };
        c.split = Some(with_room(self.bins.max_bins * dim, read)??);
        Ok(())
    }
}

/// Sets `out` to the sum of the runs' values from `at` on, a run being
/// `each` long; leaves it be when there are no runs. Whole-number sums: the
/// same however the rows were cut.
fn add_up(out: &mut [i32], runs: &[i32], each: usize, at: usize) {
    super::simd::wide(
        #[inline(always)]
        || {
            for (k, run) in runs.chunks_exact(each).enumerate() {
                let run = &run[at..at + out.len()];
                if k == 0 {
                    out.copy_from_slice(run);
                } else {
                    for (o, v) in out.iter_mut().zip(run) {
                        *o += v;
                    }
                }
            }
        },
    );
}

fn subtract(from: &mut [i32], what: &[i32]) {
    super::simd::wide(
        #[inline(always)]
        || {
            for (a, b) in from.iter_mut().zip(what) {
                *a -= b;
            }
        },
    );
}

impl QuantWork {
    /// Adds each row's values in `t`, the last tree grown, to its `k` scores in `scores`, from
    /// value `class` on, on all cores.
    ///
    /// A leaf's rows are in increasing order, so each block of rows takes
    /// its share of every leaf as one run.
    pub fn add_to(&self, t: &Tree, bins: &Bins, scores: &mut [f64], k: usize, class: usize) {
        let (idx, w) = (&self.idx, t.width);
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

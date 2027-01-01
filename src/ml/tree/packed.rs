//! The random-forest grower: each tree keeps its own rows, packed, and
//! moves them as nodes split.
//!
//! A forest's trees are deep, and each grows on one core. Growing them from
//! row numbers, as [`Grower`](super::grow) does, reads the table at random:
//! a wait on memory or two for every row of every level. Three things avoid
//! it here:
//!
//! - **Rows move with their nodes.** A record holds a row's bin codes, its
//!   target, how often the bootstrap drew it and its number. A split sorts
//!   the records themselves, in place, so every pass reads memory in order
//!   and a subtree soon fits in the cache.
//! - **Small nodes cost what their rows do.** Below [`SMALL`] rows a node
//!   keeps no histograms: it goes feature by feature through its rows and
//!   looks only at the bins they fall in, instead of clearing and searching
//!   256 bins a feature.
//! - **The smaller child first.** With every feature at every split a node
//!   keeps its histograms so that its larger child's come by subtraction.
//!   Growing the smaller child first bounds how many are held by the
//!   logarithm of the rows, however deep the tree.
//!
//! That speed goes into finer splits too: a node of [`FINE`] rows or fewer has
//! its values sorted into bins of its own, which are as many as a whole table's.
//!
//! What a node draws depends on its place in the tree alone, so large
//! subtrees grow side by side and the tree is the same on any number of
//! threads.

use super::bins::{cuts_of, midpoint, place, Bins, SIDE};
use super::grow::NO_SET;
use super::grow::{read_split, set_of, CatSet, Criterion, GrowConfig, Node, Rule, SearchCtx, Tree};
use super::tuned::{self, Grown};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{grown, try_vec, with_scratch, Lent};
use crate::random::Rng;
use crate::watch::Steps;

/// Nodes with no more records than this keep no histograms.
const SMALL: usize = 256;

/// Nodes with more records than this split at the edges of bins. In smaller
/// ones the values next to the split may be far from them.
const EXACT: usize = 1 << 12;

/// Nodes with more records than this grow their children side by side.
const SHARED: usize = 1 << 17;

/// Nodes with no more records than this get bins of their own, once they have
/// no more than one in [`FINER`] of those that the last bins were made for.
const FINE: usize = EXACT;
const FINER: usize = 8;
/// The most of a feature's bins that such a node has values in if it gets new
/// ones. With more they are fine enough, and also with fewer than 2 rows each.
const COARSE: usize = 128;

/// A tree is asked whether to go on once for so many records it looks at.
const ASK: usize = 1 << 16;

/// Several features often split a small node equally well. The first of them
/// is taken, whichever way their gains were rounded: a later one must gain
/// this many times as much.
const TIE: f64 = 1.0 + 1e-12;

/// The most bytes a record may take.
const WIDEST: usize = 512;

const TOO_LARGE: StatError = StatError::InvalidParameter("allocation too large");

/// One feature's bins.
type Bin<S> = [S; 256];

/// What a record's target adds to a bin, and how good a cut of the bins is.
pub(super) trait Target: Sync {
    /// The sums a bin holds.
    type Slot: Copy + Default + Send + Sync;
    /// Bytes a record's target takes.
    const BYTES: usize;
    /// Writes row `i`'s target, drawn `times` times.
    fn write(&self, i: usize, times: u8, out: &mut [u8]);
    /// What a record adds, from its target.
    fn read(target: &[u8]) -> Self::Slot;
    fn add(to: &mut Self::Slot, v: &Self::Slot);
    fn sub(from: &mut Self::Slot, v: &Self::Slot);
    /// Rows, counted as often as drawn.
    fn weight(s: &Self::Slot) -> f64;
    /// The statistics [`Criterion`] reads, and back.
    fn widen(s: &Self::Slot, out: &mut [f64]);
    fn narrow(s: &[f64]) -> Self::Slot;
    /// Whether two records' targets are the same.
    fn alike(a: &[u8], b: &[u8]) -> bool;
    /// Adds a record's target to its bin.
    fn tally(to: &mut Self::Slot, target: &[u8]);
    /// The first best cut after one of the bins up to `last`, of which only
    /// those in `used`, when given, hold rows: its gain, the cut's bin and
    /// the left side's sums. A side needs a weight of `least`; the gain is
    /// `−∞` when no cut has it.
    fn best(
        &self,
        slots: &Bin<Self::Slot>,
        used: Option<&[u64; 4]>,
        last: usize,
        total: &Self::Slot,
        least: f64,
        run: &mut Running,
    ) -> (f64, u8, Self::Slot);
}

/// Running sums over a feature's bins: the weight, and up to 16 sums whose
/// squares over the weight make a side's score. Buffers, kept from one
/// feature to the next.
pub(super) struct Running {
    n: usize,
    bin: [u8; 256],
    weight: [f64; 256],
    sums: [[f64; 256]; 16],
    /// Squared distances from the mean, and gains.
    off: [f64; 256],
    gain: [f32; 256],
}

impl Running {
    fn new() -> Self {
        Self {
            n: 0,
            bin: [0; 256],
            weight: [0.0; 256],
            sums: [[0.0; 256]; 16],
            off: [0.0; 256],
            gain: [0.0; 256],
        }
    }

    #[inline(always)]
    fn push<const L: usize>(&mut self, bin: u8, weight: f64, sums: [f64; L]) {
        let n = self.n & 255;
        self.bin[n] = bin;
        self.weight[n] = weight;
        for (s, v) in self.sums.iter_mut().zip(sums) {
            s[n] = v;
        }
        self.n = n + 1;
    }

    /// The first place whose cut gains the most, and its gain
    /// `Σ l² / w + Σ r² / (W − w) − Σ t² / W`, `t` being the `total` sums
    /// and `W` the `weight` of all.
    ///
    /// That is `W / (w (W − w)) · Σ (l − w t / W)²`, which cancels nothing,
    /// so single precision, twice as many places at a time, is enough to
    /// find the place.
    #[inline(always)]
    fn best<const L: usize>(&mut self, weight: f64, total: [f64; L], least: f64) -> (f64, usize) {
        let n = self.n.min(256);
        let off = &mut self.off[..n];
        for (c, (s, t)) in self.sums.iter().zip(total).enumerate() {
            let mean = t / weight;
            for ((o, s), w) in off.iter_mut().zip(s).zip(&self.weight) {
                let d = s - w * mean;
                *o = if c == 0 { d * d } else { *o + d * d };
            }
        }
        let gain = &mut self.gain[..n];
        let (all, least) = (weight as f32, least as f32);
        for ((g, &o), &w) in gain.iter_mut().zip(&*off).zip(&self.weight) {
            let (o, l) = (o as f32, w as f32);
            let r = (weight - w) as f32;
            let v = o / (l * (r / all));
            let fits = (l >= least) & (r >= least);
            *g = if fits { v } else { f32::NEG_INFINITY };
        }
        let mut most = [f32::NEG_INFINITY; 16];
        let (many, rest) = gain.as_chunks::<16>();
        for g in many {
            for (m, &g) in most.iter_mut().zip(g) {
                *m = if g > *m { g } else { *m };
            }
        }
        let top = most.iter().chain(rest);
        let top = top.fold(f32::NEG_INFINITY, |m, &g| if g > m { g } else { m });
        if top == f32::NEG_INFINITY {
            return (f64::NEG_INFINITY, 0);
        }
        let k = gain.iter().position(|&g| g == top).unwrap_or(0);
        let w = self.weight[k];
        (off[k] * weight / (w * (weight - w)), k)
    }
}

/// Classes, at most `K` of them.
pub(super) struct Classes<'a, const K: usize> {
    pub y: &'a [usize],
    /// Whether nodes are scored by entropy, not Gini impurity.
    pub entropy: bool,
}

impl<const K: usize> Target for Classes<'_, K> {
    type Slot = Counts<K>;
    const BYTES: usize = 2;

    fn write(&self, i: usize, times: u8, out: &mut [u8]) {
        out[0] = self.y[i] as u8;
        out[1] = times;
    }
    #[inline(always)]
    fn read(target: &[u8]) -> Counts<K> {
        let mut c = [0; K];
        c[usize::from(target[0]) % K] = u32::from(target[1]);
        Counts(c)
    }
    #[inline(always)]
    fn add(to: &mut Counts<K>, v: &Counts<K>) {
        for (a, b) in to.0.iter_mut().zip(&v.0) {
            *a += b;
        }
    }
    #[inline(always)]
    fn sub(from: &mut Counts<K>, v: &Counts<K>) {
        for (a, b) in from.0.iter_mut().zip(&v.0) {
            *a -= b;
        }
    }
    #[inline(always)]
    fn weight(s: &Counts<K>) -> f64 {
        f64::from(s.0.iter().sum::<u32>())
    }
    fn widen(s: &Counts<K>, out: &mut [f64]) {
        out[0] = Self::weight(s);
        for (o, &c) in out[1..].iter_mut().zip(&s.0) {
            *o = f64::from(c);
        }
    }
    fn narrow(s: &[f64]) -> Counts<K> {
        let mut c = [0; K];
        for (c, &v) in c.iter_mut().zip(&s[1..]) {
            *c = v as u32;
        }
        Counts(c)
    }
    #[inline(always)]
    fn alike(a: &[u8], b: &[u8]) -> bool {
        a[0] == b[0]
    }
    #[inline(always)]
    fn tally(to: &mut Counts<K>, target: &[u8]) {
        to.0[usize::from(target[0]) % K] += u32::from(target[1]);
    }
    #[inline(always)]
    fn best(
        &self,
        slots: &Bin<Counts<K>>,
        used: Option<&[u64; 4]>,
        last: usize,
        total: &Counts<K>,
        least: f64,
        run: &mut Running,
    ) -> (f64, u8, Counts<K>) {
        run.n = 0;
        let mut left = Counts([0u32; K]);
        let mut step = |b: u8| {
            Self::add(&mut left, &slots[usize::from(b)]);
            let weight = f64::from(left.0.iter().sum::<u32>());
            run.push(b, weight, left.0.map(f64::from));
        };
        match used {
            Some(used) => bins_of(used).for_each(&mut step),
            None => (0..=last.min(255)).for_each(|b| step(b as u8)),
        }
        let (weight, all) = (Self::weight(total), total.0.map(f64::from));
        let (score, k) = if self.entropy {
            let parent: f64 = all.iter().map(|&t| entropy(t, weight)).sum();
            let mut best = (f64::NEG_INFINITY, 0);
            for k in 0..run.n {
                let w = run.weight[k];
                if w < least || weight - w < least {
                    continue;
                }
                let mut score = -parent;
                for (s, t) in run.sums.iter().zip(all) {
                    score += entropy(s[k], w) + entropy(t - s[k], weight - w);
                }
                if score > best.0 {
                    best = (score, k);
                }
            }
            best
        } else {
            run.best(weight, all, least)
        };
        let left = Counts(std::array::from_fn(|c| run.sums[c][k] as u32));
        (score, run.bin[k], left)
    }
}

/// How many rows of each class.
#[derive(Clone, Copy)]
pub(super) struct Counts<const K: usize>([u32; K]);

impl<const K: usize> Default for Counts<K> {
    fn default() -> Self {
        Self([0; K])
    }
}

fn entropy(c: f64, w: f64) -> f64 {
    if c > 0.0 {
        c * (c / w).log2()
    } else {
        0.0
    }
}

/// Amounts, less their mean.
pub(super) struct Amounts<'a> {
    pub y: &'a [f64],
    pub mean: f64,
}

impl Target for Amounts<'_> {
    /// The sum and the weight.
    type Slot = [f64; 2];
    const BYTES: usize = 9;

    fn write(&self, i: usize, times: u8, out: &mut [u8]) {
        out[..8].copy_from_slice(&(self.y[i] - self.mean).to_le_bytes());
        out[8] = times;
    }
    #[inline(always)]
    fn read(target: &[u8]) -> [f64; 2] {
        let y = target
            .first_chunk::<8>()
            .map_or(0.0, |b| f64::from_le_bytes(*b));
        let w = f64::from(target[8]);
        [y * w, w]
    }
    #[inline(always)]
    fn add(to: &mut [f64; 2], v: &[f64; 2]) {
        to[0] += v[0];
        to[1] += v[1];
    }
    #[inline(always)]
    fn sub(from: &mut [f64; 2], v: &[f64; 2]) {
        from[0] -= v[0];
        from[1] -= v[1];
    }
    #[inline(always)]
    fn weight(s: &[f64; 2]) -> f64 {
        s[1]
    }
    fn widen(s: &[f64; 2], out: &mut [f64]) {
        (out[0], out[1], out[2]) = (s[1], s[0], 0.0);
    }
    fn narrow(s: &[f64]) -> [f64; 2] {
        [s[1], s[0]]
    }
    #[inline(always)]
    fn alike(a: &[u8], b: &[u8]) -> bool {
        a[..8] == b[..8]
    }
    #[inline(always)]
    fn tally(to: &mut [f64; 2], target: &[u8]) {
        Self::add(to, &Self::read(target));
    }
    #[inline(always)]
    fn best(
        &self,
        slots: &Bin<[f64; 2]>,
        used: Option<&[u64; 4]>,
        last: usize,
        total: &[f64; 2],
        least: f64,
        run: &mut Running,
    ) -> (f64, u8, [f64; 2]) {
        run.n = 0;
        match used {
            Some(used) => {
                let mut left = [0.0; 2];
                for b in bins_of(used) {
                    Self::add(&mut left, &slots[usize::from(b)]);
                    run.push(b, left[1], [left[0]]);
                }
            }
            None => {
                // Four quarters side by side, for each addition waits on
                // the one before it, then each on top of those below.
                const Q: usize = 64;
                let mut sums = [[0.0; 2]; 4];
                for i in 0..Q {
                    for (q, s) in sums.iter_mut().enumerate() {
                        Self::add(s, &slots[q * Q + i]);
                        run.sums[0][q * Q + i] = s[0];
                        run.weight[q * Q + i] = s[1];
                    }
                }
                let mut below = sums[0];
                for q in 1..4 {
                    for v in &mut run.sums[0][q * Q..(q + 1) * Q] {
                        *v += below[0];
                    }
                    for v in &mut run.weight[q * Q..(q + 1) * Q] {
                        *v += below[1];
                    }
                    Self::add(&mut below, &sums[q]);
                }
                for (b, bin) in run.bin.iter_mut().enumerate() {
                    *bin = b as u8;
                }
                run.n = last.min(255) + 1;
            }
        }
        let (score, k) = run.best(total[1], [total[0]], least);
        (score, run.bin[k], [run.sums[0][k], run.weight[k]])
    }
}

/// Grows a forest's trees.
pub(super) struct PackedGrower<'a, C: Criterion, T: Target> {
    pub bins: &'a Bins,
    /// The raw rows: a threshold sits midway between the node's own values
    /// on either side of the split.
    pub raw: &'a Matrix,
    pub crit: &'a C,
    pub target: &'a T,
    pub least: f64,
    pub config: GrowConfig,
    pub features: &'a [u32],
}

/// An open node.
struct Open<S> {
    node: usize,
    start: usize,
    end: usize,
    depth: usize,
    /// What its draws come from.
    seed: u64,
    sums: S,
    /// Its histograms, when kept for its children.
    hist: Option<Vec<Bin<S>>>,
    /// How many records the bins its codes stand for were made for.
    binned: usize,
    /// Features that can't split it, nor any node below it.
    flat: Flat,
}

/// Places of features in a record, as bits.
#[derive(Clone, Copy, Default)]
struct Flat([u64; WIDEST / 64]);

impl Flat {
    fn has(&self, pos: u32) -> bool {
        let word = self.0.get(pos as usize / 64);
        word.is_some_and(|w| w >> (pos % 64) & 1 == 1)
    }

    fn add(&mut self, pos: u32) {
        if let Some(w) = self.0.get_mut(pos as usize / 64) {
            *w |= 1 << (pos % 64);
        }
    }

    fn drop(&mut self, pos: u32) {
        if let Some(w) = self.0.get_mut(pos as usize / 64) {
            *w &= !(1 << (pos % 64));
        }
    }
}

struct Found<S> {
    gain: f64,
    /// The feature's place in a record.
    pos: usize,
    rule: Cut,
    left: S,
}

struct Cut {
    bin: usize,
    miss_left: bool,
    set: Option<[u64; 4]>,
}

/// Nodes grown together, and what they hold: a tree, or a branch of one.
#[derive(Default)]
struct Branch {
    nodes: Vec<Node>,
    values: Vec<f64>,
    /// How many rows each leaf has.
    sizes: Vec<f32>,
    sets: Vec<CatSet>,
    gains: Vec<(u32, f64)>,
}

impl Branch {
    fn clear(&mut self) {
        self.nodes.clear();
        self.values.clear();
        self.sizes.clear();
        self.sets.clear();
        self.gains.clear();
    }

    /// Moves `b` to the end and returns where its root went.
    fn graft(&mut self, b: &mut Branch, width: usize) -> Result<usize> {
        let (n, l, s) = (
            self.nodes.len() as u32,
            (self.values.len() / width) as u32,
            self.sets.len(),
        );
        if s + b.sets.len() > usize::from(NO_SET) {
            return Err(TOO_MANY_SETS);
        }
        self.nodes.extend(b.nodes.drain(..).map(|mut node| {
            if node.feature == super::grow::LEAF {
                return Node::leaf(node.left + l);
            }
            node.left += n;
            node.right += n;
            if node.set != NO_SET {
                node.set += s as u16;
            }
            node
        }));
        self.values.append(&mut b.values);
        self.sizes.append(&mut b.sizes);
        self.sets.append(&mut b.sets);
        self.gains.append(&mut b.gains);
        Ok(n as usize)
    }
}

const TOO_MANY_SETS: StatError =
    StatError::InvalidParameter("more than 65 534 category splits in one tree");

/// Whether a record of `features` codes and a `target` of so many bytes
/// may be packed, for tables of `n` rows.
pub(super) fn fits<T: Target>(features: usize, n: usize) -> bool {
    features + T::BYTES + 4 <= WIDEST && u32::try_from(n).is_ok()
}

impl<C: Criterion, T: Target> PackedGrower<'_, C, T> {
    /// Grows a tree on all rows, or as the `drawn`th of a forest on so many
    /// draws of them.
    pub fn grow(
        &self,
        drawn: Option<(u64, usize)>,
        rng: &mut Rng,
        kept: &mut Kept<T::Slot>,
        steps: &Steps,
    ) -> Result<Grown> {
        match (self.features.len() + T::BYTES + 4).div_ceil(8) {
            0..=2 => self.pack::<16>(drawn, rng, kept, steps),
            3 => self.pack::<24>(drawn, rng, kept, steps),
            4 => self.pack::<32>(drawn, rng, kept, steps),
            5 => self.pack::<40>(drawn, rng, kept, steps),
            6 => self.pack::<48>(drawn, rng, kept, steps),
            7..=8 => self.pack::<64>(drawn, rng, kept, steps),
            9..=12 => self.pack::<96>(drawn, rng, kept, steps),
            13..=16 => self.pack::<128>(drawn, rng, kept, steps),
            17..=24 => self.pack::<192>(drawn, rng, kept, steps),
            25..=32 => self.pack::<256>(drawn, rng, kept, steps),
            33..=48 => self.pack::<384>(drawn, rng, kept, steps),
            _ => self.pack::<WIDEST>(drawn, rng, kept, steps),
        }
    }

    fn pack<const B: usize>(
        &self,
        drawn: Option<(u64, usize)>,
        rng: &mut Rng,
        kept: &mut Kept<T::Slot>,
        steps: &Steps,
    ) -> Result<Grown> {
        steps.check()?;
        let (n, d) = (self.bins.n, self.features.len());
        let Kept {
            times,
            left,
            recs,
            works,
        } = kept;
        let times = grown(times, n, 0)?;
        times.fill(u32::from(drawn.is_none()));
        left.clear();
        if let Some((t, draws)) = drawn {
            for _ in 0..draws {
                times[rng.below(n as u64)? as usize] += 1;
            }
            tuned::left_out(times, t, left);
        }
        // A row drawn more often than a byte counts takes another record.
        let count: usize = times.iter().map(|t| t.div_ceil(255) as usize).sum();
        let words = count.checked_mul(B / 8).ok_or(TOO_LARGE)?;
        let recs = grown(recs, words, [0; 8])?.as_flattened_mut();
        let recs = recs.as_chunks_mut::<B>().0;
        let mut sums = T::Slot::default();
        let mut next = recs.iter_mut();
        let all = d == self.bins.d;
        for (i, (&t, codes)) in times
            .iter()
            .zip(self.bins.codes.chunks_exact(self.bins.d))
            .enumerate()
        {
            let mut t = t;
            while t > 0 {
                let Some(rec) = next.next() else { break };
                let some = t.min(255);
                t -= some;
                if all {
                    rec[..d].copy_from_slice(codes);
                } else {
                    for (r, &f) in rec.iter_mut().zip(self.features) {
                        *r = codes[f as usize];
                    }
                }
                rec[B - 4..].copy_from_slice(&(i as u32).to_le_bytes());
                self.target.write(i, some as u8, &mut rec[d..]);
                T::add(&mut sums, &T::read(&rec[d..]));
            }
        }
        let root = Open {
            node: 0,
            start: 0,
            end: recs.len(),
            depth: 0,
            seed: rng.next_u64(),
            sums,
            hist: None,
            binned: recs.len(),
            flat: Flat::default(),
        };
        let mut work = self.branch(recs, root, works, steps)?;
        let out = &mut work.out;
        let mut gains = try_vec(self.bins.d, 0.0)?;
        for &(f, gain) in &out.gains {
            gains[f as usize] += gain;
        }
        let tree = Tree::new(
            out.nodes.to_vec(),
            out.values.to_vec(),
            self.crit.leaf_width(),
            std::mem::take(&mut out.sets),
        );
        let sizes = out.sizes.to_vec();
        works.give(work);
        Ok(Grown {
            away: tuned::leaves(&tree, self.raw, left),
            tree,
            gains,
            sizes,
        })
    }

    /// Whether nodes look at every feature, so that a child's histograms
    /// can be its parent's less its sibling's.
    fn every(&self) -> bool {
        self.config.node_features == 0 || self.config.node_features >= self.features.len()
    }

    /// Grows the node `root` of all of `recs`, and all below it, which the work
    /// done holds.
    fn branch<const B: usize>(
        &self,
        recs: &mut [[u8; B]],
        root: Open<T::Slot>,
        works: &Lent<Work<T::Slot>>,
        steps: &Steps,
    ) -> Result<Work<T::Slot>> {
        let width = self.crit.leaf_width();
        let mut work = works.take().unwrap_or_else(Work::new);
        let mut out = std::mem::take(&mut work.out);
        out.clear();
        out.nodes.push(Node::leaf(0));
        let mut open = std::mem::take(&mut work.open);
        open.clear();
        open.push(root);
        // Records looked at since the last question whether to go on.
        let mut seen = 0;
        while let Some(mut o) = open.pop() {
            let mine = &mut recs[o.start..o.end];
            seen += mine.len();
            if seen > ASK {
                steps.check()?;
                seen = 0;
            }
            if mine.len() <= FINE && mine.len() <= o.binned / FINER {
                work.pool.extend(o.hist.take());
                self.bin_afresh(mine, &mut work.fresh, &mut o.flat)?;
                // One value a bin is as fine as it gets.
                o.binned = if mine.len() <= 256 { 0 } else { mine.len() };
            }
            let Some(found) = self.split(mine, &mut o, &mut work)? else {
                work.pool.extend(o.hist.take());
                self.end(mine, &o, width, &mut out)?;
                continue;
            };
            let f = self.features[found.pos] as usize;
            out.gains.push((f as u32, found.gain));
            let at = self.sort(mine, f, &found);
            let (l, r) = mine.split_at_mut(at);
            let threshold = self.threshold(l, r, f, &found);
            let set = match found.rule.set {
                Some(bits) => {
                    if out.sets.len() >= usize::from(NO_SET) {
                        return Err(TOO_MANY_SETS);
                    }
                    let bits = set_of(self.bins, f, &bits).to_vec();
                    out.sets.push(CatSet { bits, width: 0 });
                    (out.sets.len() - 1) as u16
                }
                None => NO_SET,
            };
            let mut right_sums = o.sums;
            T::sub(&mut right_sums, &found.left);
            let place = out.nodes.len();
            out.nodes[o.node] = Node {
                feature: f as u32,
                bin: found.rule.bin.min(255) as u8,
                miss_left: found.rule.miss_left,
                set,
                threshold,
                left: place as u32,
                right: place as u32 + 1,
            };
            let child = |node, start, end, side, sums| Open {
                node,
                start,
                end,
                depth: o.depth + 1,
                seed: mix(o.seed.wrapping_add(side)),
                sums,
                hist: None,
                binned: o.binned,
                flat: o.flat,
            };
            if o.end - o.start > SHARED {
                // Two branches, which their own roots take the place of.
                let mut a = child(0, 0, l.len(), 1, found.left);
                let mut b = child(0, 0, r.len(), 2, right_sums);
                self.hand_down(l, r, o.hist.take(), &mut a, &mut b, &mut work)?;
                let (a, b) = looma::join(
                    || self.branch(l, a, works, steps),
                    || self.branch(r, b, works, steps),
                );
                let (mut a, mut b) = (a?, b?);
                let left = out.graft(&mut a.out, width)?;
                let right = out.graft(&mut b.out, width)?;
                works.give(a);
                works.give(b);
                let node = &mut out.nodes[o.node];
                (node.left, node.right) = (left as u32, right as u32);
                continue;
            }
            let mid = o.start + at;
            let mut a = child(place, o.start, mid, 1, found.left);
            let mut b = child(place + 1, mid, o.end, 2, right_sums);
            out.nodes.extend([Node::leaf(0); 2]);
            self.hand_down(l, r, o.hist.take(), &mut a, &mut b, &mut work)?;
            // The smaller next, the larger after all below it.
            if at <= r.len() {
                open.extend([b, a]);
            } else {
                open.extend([a, b]);
            }
        }
        (work.out, work.open) = (out, open);
        Ok(work)
    }

    /// Gives the children `a` of rows `l` and `b` of rows `r` histograms
    /// from their parent's, if they need them.
    fn hand_down<const B: usize>(
        &self,
        l: &[[u8; B]],
        r: &[[u8; B]],
        hist: Option<Vec<Bin<T::Slot>>>,
        a: &mut Open<T::Slot>,
        b: &mut Open<T::Slot>,
        work: &mut Work<T::Slot>,
    ) -> Result<()> {
        let Some(mut large) = hist else {
            return Ok(());
        };
        let (few, small, big) = if l.len() <= r.len() {
            (l, a, b)
        } else {
            (r, b, a)
        };
        if big.end - big.start <= SMALL || big.depth >= self.config.max_depth {
            work.pool.push(large);
            return Ok(());
        }
        let mut hist = take(&mut work.pool, self.features.len())?;
        fill::<T, B>(few, None, self.features.len(), &mut hist);
        super::simd::wide(
            #[inline(always)]
            || {
                for (h, s) in large.iter_mut().zip(&hist) {
                    for (h, s) in h.iter_mut().zip(s) {
                        T::sub(h, s);
                    }
                }
            },
        );
        big.hist = Some(large);
        if few.len() > SMALL {
            small.hist = Some(hist);
        } else {
            work.pool.push(hist);
        }
        Ok(())
    }

    /// Bins the amounts of `recs` anew by their own values. The table's 256
    /// bins are coarse for the few rows of a node far down, which may all be
    /// in one of them; 256 records have a bin for every value.
    fn bin_afresh<const B: usize>(
        &self,
        recs: &mut [[u8; B]],
        work: &mut Fresh,
        flat: &mut Flat,
    ) -> Result<()> {
        let Fresh { values, sorted } = work;
        let values = grown(values, recs.len(), 0.0)?;
        let sorted = grown(sorted, recs.len(), 0.0)?;
        let kinds = &self.bins.kinds;
        for (pos, &f) in self.features.iter().enumerate() {
            let f = f as usize;
            let most = self.bins.cuts[f].len() + 1;
            // Fewer bins than there may be have a value each.
            if kinds.is_cat(f) || most + usize::from(kinds.missing[f]) < self.bins.max_bins {
                continue;
            }
            let miss = self.bins.miss_code(f) as u8;
            let missing = kinds.missing[f];
            // Where each bin's values start among the sorted ones.
            let mut starts = [0usize; 257];
            for rec in &*recs {
                starts[usize::from(rec[pos]) + 1] += 1;
            }
            let many = if missing {
                recs.len() - std::mem::take(&mut starts[usize::from(miss) + 1])
            } else {
                recs.len()
            };
            let used = starts.iter().filter(|&&s| s > 0).count();
            if used > COARSE || 2 * used >= many {
                continue;
            }
            for b in 1..257 {
                starts[b] += starts[b - 1];
            }
            let mut next = starts;
            for (v, rec) in values.iter_mut().zip(&*recs) {
                *v = self.raw[(row(rec), f)];
                let b = usize::from(rec[pos]);
                if !(missing && rec[pos] == miss) {
                    sorted[next[b]] = *v;
                    next[b] += 1;
                }
            }
            for ends in starts.windows(2) {
                sorted[ends[0]..ends[1]].sort_unstable_by(f64::total_cmp);
            }
            let table = cuts_of(&mut sorted[..many], most);
            for (recs, v) in recs.chunks_mut(SIDE).zip(values.chunks(SIDE)) {
                let mut side = [0.0; SIDE];
                side[..v.len()].copy_from_slice(v);
                let at = place(&table, &side);
                for ((rec, v), at) in recs.iter_mut().zip(v).zip(at) {
                    rec[pos] = if v.is_nan() { miss } else { at as u8 };
                }
            }
            flat.drop(pos as u32);
        }
        Ok(())
    }

    /// Makes `o`'s node a leaf.
    fn end<const B: usize>(
        &self,
        recs: &[[u8; B]],
        o: &Open<T::Slot>,
        width: usize,
        out: &mut Branch,
    ) -> Result<()> {
        // Added up afresh, for sums got by subtraction are a little off.
        let mut sums = T::Slot::default();
        for rec in recs {
            T::add(&mut sums, &T::read(&rec[self.features.len()..]));
        }
        let at = out.values.len();
        out.nodes[o.node] = Node::leaf((at / width) as u32);
        out.values.try_reserve(width).map_err(|_| TOO_LARGE)?;
        out.values.resize(at + width, 0.0);
        out.sizes.push(T::weight(&sums) as f32);
        with_scratch(self.crit.dim(), 0.0, |s| {
            T::widen(&sums, s);
            self.crit
                .leaf(s, f64::NEG_INFINITY, f64::INFINITY, &mut out.values[at..]);
        })
    }

    /// The node's best split, if it may split and one gains enough. Leaves
    /// its histograms in `o` when its children can use them.
    fn split<const B: usize>(
        &self,
        recs: &[[u8; B]],
        o: &mut Open<T::Slot>,
        work: &mut Work<T::Slot>,
    ) -> Result<Option<Found<T::Slot>>> {
        let d = self.features.len();
        let weight = T::weight(&o.sums);
        let Some((first, rest)) = recs.split_first() else {
            return Ok(None);
        };
        if o.depth >= self.config.max_depth
            || weight < self.config.min_split
            || weight < 2.0 * self.least
            || rest.iter().all(|r| T::alike(&r[d..], &first[d..]))
        {
            return Ok(None);
        }
        let every = self.every();
        let mut chosen = std::mem::take(&mut work.chosen);
        chosen.clear();
        chosen.extend((0..d as u32).filter(|&pos| !o.flat.has(pos)));
        let parent = with_scratch(self.crit.dim(), 0.0, |s| {
            T::widen(&o.sums, s);
            self.crit.score(s, f64::NEG_INFINITY, f64::INFINITY)
        })?;
        let floor = if self.config.allow_equal {
            self.config.min_gain - 1e-12 * (1.0 + parent.abs())
        } else {
            self.config.min_gain
        };
        let mut best: Option<Found<T::Slot>> = None;
        let run = &mut work.run;
        // Whether the feature can split the node at all.
        let mut consider = |pos: u32, slots: &Bin<T::Slot>, used: Option<&[u64; 4]>| {
            let found = self.best_of(pos as usize, slots, used, &o.sums, parent, run)?;
            let can = found.is_some();
            if let Some(f) = found {
                if f.gain > floor && best.as_ref().is_none_or(|b| f.gain > b.gain * TIE) {
                    best = Some(f);
                }
            }
            Ok::<bool, StatError>(can)
        };
        // Features that can't split the node don't count: more are drawn in
        // their place, or a node whose rows differ in few of many features
        // would often be left a leaf.
        let mut wanted = if every { d } else { self.config.node_features };
        let (mut from, mut seed) = (0, o.seed);
        while wanted > 0 && from < chosen.len() {
            let to = chosen.len().min(from + wanted);
            if !every {
                for j in from..to {
                    seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let k = j + (mix(seed) % (chosen.len() - j) as u64) as usize;
                    chosen.swap(j, k);
                }
                chosen[from..to].sort_unstable();
            }
            let drawn = &chosen[from..to];
            let mut tell = |pos: u32, can: bool| {
                if can {
                    wanted -= 1;
                } else {
                    o.flat.add(pos);
                }
            };
            if recs.len() <= SMALL && o.hist.is_none() {
                let slots = &mut work.slots[0];
                for &pos in drawn {
                    let mut used = [0u64; 4];
                    super::simd::wide(
                        #[inline(always)]
                        || {
                            for rec in recs {
                                let c = rec[pos as usize];
                                used[usize::from(c >> 6)] |= 1 << (c & 63);
                                T::tally(&mut slots[usize::from(c)], &rec[d..]);
                            }
                        },
                    );
                    // All in one bin, as often far down.
                    let many: u32 = used.iter().map(|u| u.count_ones()).sum();
                    let can = many > 1 && consider(pos, slots, Some(&used))?;
                    tell(pos, can);
                    for b in bins_of(&used) {
                        slots[usize::from(b)] = T::Slot::default();
                    }
                }
            } else if every {
                let hist = match o.hist.take() {
                    Some(h) => h,
                    None => {
                        let mut h = take(&mut work.pool, d)?;
                        fill::<T, B>(recs, None, d, &mut h);
                        h
                    }
                };
                for &pos in drawn {
                    let can = consider(pos, &hist[pos as usize], None)?;
                    tell(pos, can);
                }
                o.hist = Some(hist);
            } else {
                let mut hist = take(&mut work.pool, self.config.node_features)?;
                fill::<T, B>(recs, Some(drawn), d, &mut hist[..drawn.len()]);
                for (&pos, slots) in drawn.iter().zip(&hist) {
                    let can = consider(pos, slots, None)?;
                    tell(pos, can);
                }
                work.pool.push(hist);
            }
            from = to;
        }
        work.chosen = chosen;
        Ok(best)
    }

    /// The best split of the feature at `pos` in the records, whose bins
    /// outside `used`, when given, are empty.
    fn best_of(
        &self,
        pos: usize,
        slots: &Bin<T::Slot>,
        used: Option<&[u64; 4]>,
        sums: &T::Slot,
        parent: f64,
        run: &mut Running,
    ) -> Result<Option<Found<T::Slot>>> {
        let f = self.features[pos] as usize;
        let kinds = &self.bins.kinds;
        if !kinds.is_cat(f) && !kinds.missing[f] {
            let last = self.bins.cuts[f].len();
            let (score, mut bin, left) = super::simd::wide(
                #[inline(always)]
                || self.target.best(slots, used, last, sums, self.least, run),
            );
            // The last bin that holds rows, not an empty one after it.
            while bin > 0 && T::weight(&slots[usize::from(bin)]) <= 0.0 {
                bin -= 1;
            }
            return Ok((score > f64::NEG_INFINITY).then(|| Found {
                gain: score,
                pos,
                rule: Cut {
                    bin: usize::from(bin),
                    miss_left: false,
                    set: None,
                },
                left,
            }));
        }
        let (dim, codes) = (self.crit.dim(), self.bins.max_bins);
        with_scratch((codes + 4) * dim, 0.0, |buf| {
            let (h, buf) = buf.split_at_mut(codes * dim);
            let (all, buf) = buf.split_at_mut(dim);
            for (h, s) in h.chunks_exact_mut(dim).zip(slots) {
                T::widen(s, h);
            }
            T::widen(sums, all);
            let ctx = SearchCtx {
                crit: self.crit,
                sums: all,
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
                parent,
                empty: 1e-12 * all[0].abs(),
            };
            let (gain, code) = if kinds.is_cat(f) {
                ctx.best_cat(self.bins, f, h, buf)
            } else {
                ctx.best_amount(self.bins, f, h, buf)
            };
            if gain == f64::NEG_INFINITY {
                return Ok(None);
            }
            let s = read_split(self.crit, self.bins, f, h, gain, code)?;
            Ok(Some(Found {
                gain,
                pos,
                left: T::narrow(&s.left),
                rule: Cut {
                    bin: s.bin,
                    miss_left: s.miss_left,
                    set: s.set,
                },
            }))
        })?
    }

    /// Moves the records the split sends left to the front; returns how
    /// many there are.
    fn sort<const B: usize>(&self, recs: &mut [[u8; B]], f: usize, s: &Found<T::Slot>) -> usize {
        let rule = Rule {
            bin: s.rule.bin,
            miss: self.bins.miss_code(f),
            miss_left: s.rule.miss_left,
            set: s.rule.set.as_ref().map(|s| &s[..]),
        };
        let (pos, bin) = (s.pos, rule.bin);
        if rule.set.is_none() && !self.bins.kinds.missing[f] {
            sort_by(recs, |r| usize::from(r[pos]) <= bin)
        } else {
            sort_by(recs, |r| rule.left(r[pos]))
        }
    }

    /// The threshold midway between the largest value of the records `l`
    /// and the smallest of `r`. Codes rise with the values, so only the
    /// records in the highest bin of the left and the lowest of the right
    /// read theirs.
    fn threshold<const B: usize>(
        &self,
        l: &[[u8; B]],
        r: &[[u8; B]],
        f: usize,
        s: &Found<T::Slot>,
    ) -> f64 {
        if s.rule.set.is_some() {
            return f64::NEG_INFINITY;
        }
        if s.rule.bin >= self.bins.cuts[f].len() {
            // Every value left, missing values right.
            return f64::INFINITY;
        }
        if l.len() + r.len() > EXACT {
            return self.bins.cuts[f][s.rule.bin];
        }
        let raw = |rec: &[u8; B]| self.raw[(row(rec), f)];
        // The highest bin of the left is the split's: it holds rows.
        let top = s.rule.bin as u8;
        let mut below = f64::NEG_INFINITY;
        for rec in l {
            if rec[s.pos] == top {
                below = below.max(raw(rec));
            }
        }
        // Missing values have the highest code.
        let low = r.iter().map(|rec| rec[s.pos]).min().unwrap_or(0);
        let mut above = f64::INFINITY;
        if usize::from(low) != self.bins.miss_code(f) {
            for rec in r {
                if rec[s.pos] == low {
                    above = above.min(raw(rec));
                }
            }
        }
        midpoint(below, above)
    }
}

/// The number of a record's row.
#[inline(always)]
fn row<const B: usize>(rec: &[u8; B]) -> usize {
    rec.last_chunk::<4>()
        .map_or(0, |b| u32::from_le_bytes(*b) as usize)
}

/// What growing trees one after another writes down.
pub(super) struct Kept<S> {
    /// How often each row was drawn, and some rows that were not.
    times: Vec<u32>,
    left: Vec<u32>,
    /// The records, of so many bytes that eights make them up.
    recs: Vec<[u8; 8]>,
    works: Lent<Work<S>>,
}

impl<S> Default for Kept<S> {
    fn default() -> Self {
        Self {
            times: Vec::new(),
            left: Vec::new(),
            recs: Vec::new(),
            works: Lent::new(),
        }
    }
}

/// A branch, and buffers that its nodes share.
struct Work<S> {
    out: Branch,
    open: Vec<Open<S>>,
    /// One feature's bins, empty between uses.
    slots: Vec<Bin<S>>,
    /// The places of the features a node looks at.
    chosen: Vec<u32>,
    pool: Vec<Vec<Bin<S>>>,
    run: Box<Running>,
    fresh: Fresh,
}

impl<S: Copy + Default> Work<S> {
    fn new() -> Self {
        Self {
            out: Branch::default(),
            open: Vec::new(),
            slots: vec![[S::default(); 256]; 1],
            chosen: Vec::new(),
            pool: Vec::new(),
            run: Box::new(Running::new()),
            fresh: Fresh::default(),
        }
    }
}

/// Buffers of [`PackedGrower::bin_afresh`].
#[derive(Default)]
struct Fresh {
    values: Vec<f64>,
    sorted: Vec<f64>,
}

/// Histograms of `d` features, stale.
fn take<S: Copy + Default>(pool: &mut Vec<Vec<Bin<S>>>, d: usize) -> Result<Vec<Bin<S>>> {
    match pool.pop() {
        Some(h) if h.len() == d => Ok(h),
        _ => try_vec(d, [S::default(); 256]),
    }
}

/// Sets `hist` to the histograms of `recs` over the features at `chosen`,
/// or all `d` of them.
fn fill<T: Target, const B: usize>(
    recs: &[[u8; B]],
    chosen: Option<&[u32]>,
    d: usize,
    hist: &mut [Bin<T::Slot>],
) {
    hist.fill([T::Slot::default(); 256]);
    let Some(chosen) = chosen else {
        for rec in recs {
            let target = &rec[d..];
            for (h, &c) in hist.iter_mut().zip(&rec[..d]) {
                T::tally(&mut h[usize::from(c)], target);
            }
        }
        return;
    };
    // Some features at a time, a number the compiler knows.
    let (fours, rest) = chosen.as_chunks::<4>();
    let (h4, h1) = hist.as_chunks_mut::<4>();
    for (at, h) in fours.iter().zip(h4) {
        fill_some::<T, B, 4>(recs, at, d, h);
    }
    let (twos, rest) = rest.as_chunks::<2>();
    let (h2, h1) = h1.as_chunks_mut::<2>();
    for (at, h) in twos.iter().zip(h2) {
        fill_some::<T, B, 2>(recs, at, d, h);
    }
    for (&at, h) in rest.iter().zip(h1) {
        fill_some::<T, B, 1>(recs, &[at], d, std::array::from_mut(h));
    }
}

fn fill_some<T: Target, const B: usize, const M: usize>(
    recs: &[[u8; B]],
    at: &[u32; M],
    d: usize,
    hist: &mut [Bin<T::Slot>; M],
) {
    let at = at.map(|p| p as usize % B);
    for rec in recs {
        let target = &rec[d..];
        for m in 0..M {
            T::tally(&mut hist[m][usize::from(rec[at[m]])], target);
        }
    }
}

/// Sorts the records `left` picks to the front and returns how many there
/// are. Every step swaps, and only the place to put the next one depends on
/// the record: which way it goes is a coin toss the CPU can't predict.
#[allow(clippy::manual_swap)]
#[inline(always)]
fn sort_by<const B: usize>(recs: &mut [[u8; B]], left: impl Fn(&[u8; B]) -> bool) -> usize {
    let mut at = 0;
    for j in 0..recs.len() {
        // Not `swap`: a third slower, for `left` then waits for the record
        // to come back from memory.
        let rec = recs[j];
        recs[j] = recs[at];
        recs[at] = rec;
        at += usize::from(left(&rec));
    }
    at
}

/// The bins marked in `used`, in order.
#[inline(always)]
fn bins_of(used: &[u64; 4]) -> impl Iterator<Item = u8> + '_ {
    used.iter().enumerate().flat_map(|(k, &word)| {
        let mut word = word;
        std::iter::from_fn(move || {
            (word != 0).then(|| {
                let b = word.trailing_zeros();
                word &= word - 1;
                (k as u32 * 64 + b) as u8
            })
        })
    })
}

/// Well-mixed bits of `z` (SplitMix64's finish).
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

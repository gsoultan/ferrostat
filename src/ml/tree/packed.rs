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
//! What a node draws depends on its place in the tree alone, so large
//! subtrees grow side by side and the tree is the same on any number of
//! threads.

use super::bins::midpoint;
use super::bins::Bins;
use super::grow::NO_SET;
use super::grow::{read_split, CatSet, Criterion, GrowConfig, Node, Rule, SearchCtx, Tree};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{try_vec, with_scratch};
use crate::random::Rng;

/// Nodes with no more records than this keep no histograms.
const SMALL: usize = 256;

/// Nodes with more records than this split at the edges of bins. In smaller
/// ones the values next to the split may be far from them.
const EXACT: usize = 1 << 12;

/// Nodes with more records than this grow their children side by side.
const SHARED: usize = 1 << 17;

/// Several features often split a small node equally well. The first of them
/// is taken, whichever way their gains were rounded: a later one must gain
/// this many times as much.
const TIE: f64 = 1.0 + 1e-12;

/// The most bytes a record may take; wider tables, whose nodes look at few
/// of their many features, are better left where they are.
const WIDEST: usize = 128;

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
    set: Option<Vec<u64>>,
}

/// Nodes grown together, and what they hold: a tree, or a branch of one.
#[derive(Default)]
struct Branch {
    nodes: Vec<Node>,
    values: Vec<f64>,
    sets: Vec<CatSet>,
    gains: Vec<(u32, f64)>,
}

impl Branch {
    /// Appends `b` and returns where its root went.
    fn graft(&mut self, b: Branch, width: usize) -> Result<usize> {
        let (n, l, s) = (
            self.nodes.len() as u32,
            (self.values.len() / width) as u32,
            self.sets.len(),
        );
        if s + b.sets.len() > usize::from(NO_SET) {
            return Err(TOO_MANY_SETS);
        }
        self.nodes.extend(b.nodes.into_iter().map(|mut node| {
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
        self.values.extend(b.values);
        self.sets.extend(b.sets);
        self.gains.extend(b.gains);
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
    /// Grows a tree on a bootstrap sample of the rows, or on all of them;
    /// returns it with each feature's gain.
    pub fn grow(&self, bootstrap: bool, rng: &mut Rng) -> Result<(Tree, Vec<f64>)> {
        match (self.features.len() + T::BYTES + 4).div_ceil(8) {
            0..=2 => self.pack::<16>(bootstrap, rng),
            3 => self.pack::<24>(bootstrap, rng),
            4 => self.pack::<32>(bootstrap, rng),
            5 => self.pack::<40>(bootstrap, rng),
            6 => self.pack::<48>(bootstrap, rng),
            7..=8 => self.pack::<64>(bootstrap, rng),
            9..=12 => self.pack::<96>(bootstrap, rng),
            _ => self.pack::<WIDEST>(bootstrap, rng),
        }
    }

    fn pack<const B: usize>(&self, bootstrap: bool, rng: &mut Rng) -> Result<(Tree, Vec<f64>)> {
        let (n, d) = (self.bins.n, self.features.len());
        let mut times = try_vec(n, u32::from(!bootstrap))?;
        if bootstrap {
            for _ in 0..n {
                times[rng.below(n as u64)? as usize] += 1;
            }
        }
        let count = times.iter().filter(|&&t| t > 0).count();
        let mut recs: Vec<[u8; B]> = Vec::new();
        // A row drawn more often than a byte counts takes another record.
        recs.try_reserve_exact(count).map_err(|_| TOO_LARGE)?;
        let mut sums = T::Slot::default();
        let all = d == self.bins.d;
        for (i, (&t, codes)) in times
            .iter()
            .zip(self.bins.codes.chunks_exact(self.bins.d))
            .enumerate()
        {
            let mut t = t;
            while t > 0 {
                let some = t.min(255);
                t -= some;
                let mut rec = [0u8; B];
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
                recs.push(rec);
            }
        }
        drop(times);
        let root = Open {
            node: 0,
            start: 0,
            end: recs.len(),
            depth: 0,
            seed: rng.next_u64(),
            sums,
            hist: None,
        };
        let branch = self.branch(&mut recs, root)?;
        let mut importance = try_vec(self.bins.d, 0.0)?;
        for (f, gain) in branch.gains {
            importance[f as usize] += gain;
        }
        let tree = Tree::new(
            branch.nodes,
            branch.values,
            self.crit.leaf_width(),
            branch.sets,
        );
        Ok((tree, importance))
    }

    /// Whether nodes look at every feature, so that a child's histograms
    /// can be its parent's less its sibling's.
    fn every(&self) -> bool {
        self.config.node_features == 0 || self.config.node_features >= self.features.len()
    }

    /// Grows the node `root` of all of `recs`, and all below it.
    fn branch<const B: usize>(&self, recs: &mut [[u8; B]], root: Open<T::Slot>) -> Result<Branch> {
        let d = self.features.len();
        let width = self.crit.leaf_width();
        let mut out = Branch {
            nodes: vec![Node::leaf(0)],
            ..Branch::default()
        };
        let mut work = Work {
            slots: vec![[T::Slot::default(); 256]; 1],
            chosen: Vec::with_capacity(d),
            pool: Vec::new(),
            run: Box::new(Running::new()),
        };
        let mut open = vec![root];
        while let Some(mut o) = open.pop() {
            let mine = &mut recs[o.start..o.end];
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
            };
            if o.end - o.start > SHARED {
                // Two branches, which their own roots take the place of.
                let mut a = child(0, 0, l.len(), 1, found.left);
                let mut b = child(0, 0, r.len(), 2, right_sums);
                self.hand_down(l, r, o.hist.take(), &mut a, &mut b, &mut work)?;
                let (a, b) = looma::join(|| self.branch(l, a), || self.branch(r, b));
                let left = out.graft(a?, width)?;
                let right = out.graft(b?, width)?;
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
        Ok(out)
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
        work.chosen.clear();
        work.chosen.extend(0..d as u32);
        if !every {
            let mut seed = o.seed;
            for j in 0..self.config.node_features {
                seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let k = j + (mix(seed) % (d - j) as u64) as usize;
                work.chosen.swap(j, k);
            }
            work.chosen.truncate(self.config.node_features);
            work.chosen.sort_unstable();
        }
        let chosen = std::mem::take(&mut work.chosen);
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
        let mut failed = None;
        let run = &mut work.run;
        let mut consider = |pos: usize, slots: &Bin<T::Slot>, used: Option<&[u64; 4]>| match self
            .best_of(pos, slots, used, &o.sums, parent, run)
        {
            Ok(Some(f))
                if f.gain > floor && best.as_ref().is_none_or(|b| f.gain > b.gain * TIE) =>
            {
                best = Some(f);
            }
            Ok(_) => {}
            Err(e) => failed = Some(e),
        };
        if recs.len() <= SMALL && o.hist.is_none() {
            let slots = &mut work.slots[0];
            for &pos in &chosen {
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
                consider(pos as usize, slots, Some(&used));
                for b in bins_of(&used) {
                    slots[usize::from(b)] = T::Slot::default();
                }
            }
        } else {
            let hist = match o.hist.take() {
                Some(h) => h,
                None => {
                    let mut h = take(&mut work.pool, chosen.len())?;
                    fill::<T, B>(recs, (!every).then_some(&chosen[..]), d, &mut h);
                    h
                }
            };
            for (&pos, slots) in chosen.iter().zip(&hist) {
                consider(pos as usize, slots, None);
            }
            if every {
                o.hist = Some(hist);
            } else {
                work.pool.push(hist);
            }
        }
        work.chosen = chosen;
        match failed {
            Some(e) => Err(e),
            None => Ok(best),
        }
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
            set: s.rule.set.as_deref(),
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
        let raw = |rec: &[u8; B]| {
            let id = rec.last_chunk::<4>().map_or(0, |b| u32::from_le_bytes(*b));
            self.raw[(id as usize, f)]
        };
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

/// Buffers a branch's nodes share.
struct Work<S> {
    /// One feature's bins, empty between uses.
    slots: Vec<Bin<S>>,
    /// The places of the features a node looks at.
    chosen: Vec<u32>,
    pool: Vec<Vec<Bin<S>>>,
    run: Box<Running>,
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

//! Leaves that hold a line rather than a number, as `ml::tree::linear` has
//! them on the CPU.
//!
//! The device finds every row's leaf and adds up, leaf by leaf, the products of
//! which the line's least squares are made. The CPU solves them, for that is
//! little work and takes numbers of 64 bits, and the device adds what the lines
//! say to the scores.
//!
//! The products are rounded to integers, so that their sums are the same in
//! whatever order the rows come. A group of threads adds up 4096 rows at a time
//! in its shared memory, and then adds that to its own part of the device's.

use super::super::dialect::Ty;
use super::super::mem::{launch, Mem};
use super::super::Driver;
use super::{groups, int, Forge, Grown, Text, BATCH, HEAP, NODE, SPAN};
use crate::error::{Result, StatError};
use crate::map::bytes_of;
use std::sync::{Arc, Mutex, PoisonError};

/// The most features of a line, as on the CPU: those split on nearest to the
/// leaf.
pub(crate) const LINE: usize = 7;
/// The integers of a node's path: how many features it has, its leaf's place
/// among the sums, and the features. A line has as many numbers.
const PATH: usize = 16;
/// What the largest product counts as: 4096 of them stay below 2³¹.
const FINE: f32 = 524_000.0;
/// The most parts that sums have.
const PARTS: usize = 256;
/// The most rows, whose sums' upper halves stay below 2³¹.
const MOST: usize = 1 << 27;

/// How the sums of a tree of some depth are laid out.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    leaves: usize,
    /// The most features of a line.
    line: usize,
}

impl Shape {
    fn new(depth: usize) -> Self {
        Self {
            leaves: 1 << depth,
            line: depth.min(LINE),
        }
    }

    /// The sums of a leaf: of Hessians, gradients, squared gradients by the
    /// Hessian and rows; of Hessians and of gradients times each feature; and of
    /// Hessians times two features.
    fn width(self) -> usize {
        4 + 2 * self.line + self.line * (self.line + 1) / 2
    }

    /// The integers of a part: two halves of each sum, and each feature's least
    /// code and how far below 255 the largest is.
    fn part(self) -> usize {
        self.leaves * (2 * self.width() + 2 * self.line)
    }

    /// The integers of a tree: a part's, and the largest Hessian, gradient and
    /// square.
    fn all(self) -> usize {
        self.part() + 4
    }

    fn consts(self) -> String {
        format!(
            "#define LEAVES {}\n#define LINE {}\n#define WIDTH {}\n#define PART {}\n#define ALL {}\n\
             #define PATH {PATH}\n#define FINE {FINE:?}f\n",
            self.leaves,
            self.line,
            self.width(),
            self.part(),
            self.all(),
        )
    }
}

/// What a line takes a feature's value for, as a share of the furthest from the
/// feature's mean; and a number of at most 1 in units.
const HELP: &str =
    "DECL float value_(const GLOB float* table, const GLOB uchar* fine, uint at, int f, int c) {
	const GLOB float* b = table + (f * SLOTS + c) * 2;
	return b[1] == 0.0f ? b[0] : b[0] + b[1] * (float(fine[at]) + 0.5f);
}
DECL int fix_(float v) { return int(v * FINE + (v < 0.0f ? -0.5f : 0.5f)); }
";

/// The features that each leaf's path splits on, nearest to the leaf first.
/// Buffers: paths; tree.
const PATHS: &str = "
	int n = 0, own[LINE], slot = int(tid);
	if (tid > 0 && i0[tid * 3] == -1) {
		for (uint p = tid >> 1; p > 0 && n < LINE; p >>= 1) {
			// A node that passes asks nothing.
			if (fbits(i0[p * 3 + 2]) < 0.0f) continue;
			int f = i0[p * 3];
			bool had = false;
			for (int q = 0; q < n; q++) had = had || own[q] == f;
			if (!had) own[n++] = f;
		}
		while (slot < LEAVES) slot *= 2;
	}
	GLOBAL int* to = &o0[(uint(@c) * HEAP + tid) * PATH];
	to[0] = n;
	to[1] = tid > 0 ? slot & (LEAVES - 1) : 0;
	for (int q = 0; q < n; q++) to[2 + q] = own[q];
";

/// Adds up what the leaves' lines are fitted from, each group for every so many
/// runs of rows. Buffers: parts; places, paths, codes and where in their bins
/// values are, what codes stand for, features, g, h, scale.
const SUMS: &str = "
	SHARED int part[LEAVES * WIDTH];
	SHARED int ends[LEAVES * 2 * LINE];
	GLOBAL int* out = &o0[bid * PART];
	for (uint i = tid; i < PART; i += GROUP) out[i] = i < LEAVES * 2 * WIDTH ? 0 : 255;
	uint at = uint(@c) * uint(@stride);
	float mh = i8[5] * 262144.0f, mg = i8[6] * 262144.0f, ms = i8[9] > 0.0f ? i8[9] : 1.0f;
	for (uint span = bid; span < uint(@spans); span += uint(@groups)) {
		for (uint i = tid; i < LEAVES * WIDTH; i += GROUP) part[i] = 0;
		for (uint i = tid; i < LEAVES * 2 * LINE; i += GROUP) ends[i] = 255;
		SYNC;
		uint first = span * SPAN + tid * RUN;
		for (uint r = first; r < first + RUN; r++) {
			if (r >= uint(@n)) break;
			const GLOBAL int* path = &i1[(uint(@c) * HEAP + uint(i0[at + r])) * PATH];
			int m = path[0], leaf = path[1];
			int to = leaf * WIDTH, end = leaf * 2 * LINE;
			float g = i6[at + r], h = i7[at + r], z[LINE];
			float wh = h / mh, wg = g / mg;
			adds(&part[to], fix_(wh));
			adds(&part[to + 1], fix_(wg));
			adds(&part[to + 2], fix_(h > 0.0f ? g * g / h / ms : 0.0f));
			adds(&part[to + 3], 1);
			for (int q = 0; q < m; q++) {
				int f = path[2 + q];
				uint k = uint(f) * uint(@stride) + r;
				int c = int(i2[k]);
				z[q] = value_(i4, i3, k, f, c);
				if (c <= i5[2 * f]) {
					if (c < ends[end + q]) mins(&ends[end + q], c);
					if (255 - c < ends[end + LINE + q]) mins(&ends[end + LINE + q], 255 - c);
				}
				float zh = wh * z[q];
				adds(&part[to + 4 + q], fix_(zh));
				adds(&part[to + 4 + LINE + q], fix_(wg * z[q]));
				int row = to + 4 + 2 * LINE + q * (q + 1) / 2;
				for (int e = 0; e <= q; e++) adds(&part[row + e], fix_(zh * z[e]));
			}
		}
		SYNC;
		for (uint i = tid; i < LEAVES * WIDTH; i += GROUP) {
			int v = part[i], lo = out[2 * i] + (v & 0xffff);
			out[2 * i] = lo & 0xffff;
			out[2 * i + 1] += (v >> 16) + (lo >> 16);
		}
		for (uint i = tid; i < LEAVES * 2 * LINE; i += GROUP) {
			GLOBAL int* own = &out[LEAVES * 2 * WIDTH + i];
			if (ends[i] < *own) *own = ends[i];
		}
		SYNC;
	}
";

/// Adds the parts up. Buffers: sums; parts, scale.
const FOLD: &str = "
	if (gid >= ALL) return;
	GLOBAL int* out = &o0[uint(@c) * ALL];
	if (gid >= PART) {
		uint q = gid - PART;
		out[gid] = q == 0 ? int(ubits(i1[5] * 262144.0f)) : q == 1 ? int(ubits(i1[6] * 262144.0f))
			: q == 2 ? int(ubits(i1[9] > 0.0f ? i1[9] : 1.0f)) : 0;
	} else if (gid >= LEAVES * 2 * WIDTH) {
		int least = 255;
		for (uint b = 0; b < uint(@groups); b++) {
			int v = i0[b * PART + gid];
			if (v < least) least = v;
		}
		out[gid] = least;
	} else if ((gid & 1u) == 0u) {
		int lo = 0, hi = 0;
		for (uint b = 0; b < uint(@groups); b++) {
			lo += i0[b * PART + gid];
			hi += i0[b * PART + gid + 1] + (lo >> 16);
			lo &= 0xffff;
		}
		out[gid] = lo;
		out[gid + 1] = hi;
	}
";

/// Adds what the leaves' lines say to the scores. Buffers: scores; places,
/// paths, lines, codes and where in their bins values are, what codes stand for.
const SAY: &str = "
	uint first = bid * SPAN + tid * RUN, at = uint(@c) * uint(@stride);
	for (uint r = first; r < first + RUN; r++) {
		if (r >= uint(@n)) break;
		uint node = (uint(@c) * HEAP + uint(i0[at + r])) * PATH;
		const GLOBAL int* path = &i1[node];
		const GLOBAL float* line = &i2[node];
		int m = path[0];
		float v = line[0];
		for (int q = 0; q < m; q++) {
			int f = path[2 + q];
			uint k = uint(f) * uint(@stride) + r;
			v += line[1 + q] * value_(i5, i4, k, f, int(i3[k]));
		}
		o0[at + r] += v;
	}
";

struct Kernels {
    paths: u64,
    sums: u64,
    fold: u64,
    say: u64,
}

/// The kernels compiled so far by their device and the trees' depth, which live
/// as long as the program.
type Kept = (Arc<dyn Driver>, usize, Arc<Kernels>);
static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

impl Kernels {
    fn kept(dev: &Arc<dyn Driver>, depth: usize) -> Result<Arc<Self>> {
        let mut all = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(k) = (all.iter()).find(|k| Arc::ptr_eq(&k.0, dev) && k.1 == depth) {
            return Ok(Arc::clone(&k.2));
        }
        let k = Arc::new(Self::new(&**dev, Shape::new(depth))?);
        all.push((Arc::clone(dev), depth, Arc::clone(&k)));
        Ok(k)
    }

    fn new(dev: &dyn Driver, shape: Shape) -> Result<Self> {
        use Ty::{Byte as B, F, I};
        let make = |outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
            let t = Text {
                outs,
                ins,
                params,
                body,
            };
            dev.compile(&t.source(dev.dialect(), &shape.consts(), &[HELP]))
        };
        let rows = ["c", "n", "stride", "spans", "groups"];
        Ok(Self {
            paths: make(&[I], &[I], &["c"], PATHS)?,
            sums: make(&[I], &[B, I, B, B, F, I, F, F, F], &rows, SUMS)?,
            fold: make(&[I], &[I, F], &["c", "groups"], FOLD)?,
            say: make(&[F], &[B, I, F, B, B, F], &rows[..3], SAY)?,
        })
    }
}

/// What trees with lines take beyond the others.
pub(super) struct Slopes {
    k: Arc<Kernels>,
    shape: Shape,
    /// The runs of rows, and the parts their sums are added up in.
    spans: usize,
    groups: usize,
    /// By feature and code, what its values count as.
    table: Mem,
    /// Where in its bin each value is, by column as the codes.
    fine: Mem,
    /// By output, then by node.
    paths: Mem,
    lines: Mem,
    parts: Mem,
    /// By output.
    sums: Mem,
    /// What the CPU has of the trees, the sums and the lines.
    trees: Vec<f32>,
    grown: Vec<[Grown; HEAP]>,
    heard: Vec<f32>,
    said: Vec<f32>,
}

/// What a leaf's line is fitted from: sums over its rows, in which every feature
/// is a share of the furthest that it is from its mean.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LeafSums {
    /// Of Hessians, gradients, squared gradients by the Hessian, and rows.
    pub all: [f64; 4],
    /// Of Hessians and of gradients times each feature.
    pub h: [f64; LINE],
    pub g: [f64; LINE],
    /// Of Hessians times two features, the lower triangle.
    pub square: [[f64; LINE]; LINE],
    /// The least and largest code of each feature but the missing one.
    pub lo: [u8; LINE],
    pub hi: [u8; LINE],
    /// The most that a row's part in a sum of Hessians is off.
    pub unit: f64,
}

/// The sums of a tree's leaves.
pub(crate) struct TreeSums<'a> {
    ints: &'a [f32],
    shape: Shape,
}

impl TreeSums<'_> {
    fn int(&self, i: usize) -> i32 {
        self.ints.get(i).map_or(0, |v| v.to_bits().cast_signed())
    }

    /// Those of the leaf of number `p`.
    pub fn leaf(&self, p: usize) -> LeafSums {
        let Shape { leaves, line } = self.shape;
        let width = self.shape.width();
        let mut slot = p.max(1);
        while slot < leaves {
            slot *= 2;
        }
        let slot = slot & (leaves - 1);
        let sum = |i: usize| {
            let at = 2 * (slot * width + i);
            f64::from(self.int(at)) + f64::from(self.int(at + 1)) * 65536.0
        };
        let most = |i: usize| {
            let v = self.ints.get(self.shape.part() + i).copied();
            f64::from(v.unwrap_or(0.0)) / f64::from(FINE)
        };
        let (mh, mg, ms) = (most(0), most(1), most(2));
        let mut out = LeafSums {
            all: [sum(0) * mh, sum(1) * mg, sum(2) * ms, sum(3)],
            unit: 0.5 * mh,
            ..LeafSums::default()
        };
        let ends = leaves * 2 * width + slot * 2 * line;
        for q in 0..line {
            out.h[q] = sum(4 + q) * mh;
            out.g[q] = sum(4 + line + q) * mg;
            for e in 0..=q {
                out.square[q][e] = sum(4 + 2 * line + q * (q + 1) / 2 + e) * mh;
            }
            let end = |i: usize| self.int(ends + i).clamp(0, 255) as u8;
            (out.lo[q], out.hi[q]) = (end(q), 255 - end(line + q));
        }
        out
    }
}

/// The lines of a tree's leaves, by their numbers.
pub(crate) struct Said<'a>(&'a mut [f32]);

impl Said<'_> {
    /// Gives the leaf of number `p` its value at the features' means and its
    /// slopes, for features as [`LeafSums`] has them.
    pub fn set(&mut self, p: usize, value: f64, slopes: impl Iterator<Item = f64>) {
        let all = std::iter::once(value).chain(slopes.take(LINE));
        let to = self.0.iter_mut().skip(p * PATH);
        to.zip(all).for_each(|(o, v)| *o = v as f32);
    }
}

/// What fits the lines of a tree from what the device added up.
type Fit<'a> = dyn FnMut(&[Grown], &TreeSums<'_>, &mut Said<'_>) -> Result<()> + 'a;

impl Forge {
    /// Makes ready for trees whose leaves have lines. `table` has, for every
    /// code of each feature, where its bin starts, as a share of the furthest
    /// that the feature is from its mean, and a 256th of its width, or 0 if it
    /// counts as one value. `fine` writes where in their bins the values of a
    /// feature are, unless it says that all bins count as one value.
    pub fn slope(
        &mut self,
        table: &[[f32; 2]],
        mut fine: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Result<()> {
        let (n, d, k) = (self.plan.rows, self.plan.features, self.plan.outputs);
        if table.len() != d * super::SLOTS || n > MOST {
            return Err(StatError::InvalidParameter("a table of another shape"));
        }
        let shape = Shape::new(self.plan.depth);
        let spans = n.div_ceil(SPAN);
        let parts = spans.min(PARTS);
        let stride = self.plan.stride();
        let new = |words: usize| Mem::new(&self.dev, words);
        let mut to = new(2 * table.len())?;
        to.write(bytes_of(table.as_flattened()))?;
        let mut places = new(super::words(stride * d))?;
        let mut column = Vec::new();
        column
            .try_reserve_exact(stride)
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        column.resize(stride, 0u8);
        for f in 0..d {
            if fine(f, &mut column[..n]) {
                places.write_at(f * stride / 4, &column)?;
            }
        }
        self.slopes = Some(Slopes {
            k: Kernels::kept(&self.dev, self.plan.depth)?,
            shape,
            spans,
            groups: parts,
            table: to,
            fine: places,
            paths: new(k * HEAP * PATH)?,
            lines: new(k * HEAP * PATH)?,
            parts: new(parts * shape.part())?,
            sums: new(k * shape.all())?,
            trees: vec![0.0; k * HEAP * NODE],
            grown: vec![[Grown::None; HEAP]; k],
            heard: vec![0.0; k * shape.all()],
            said: vec![0.0; k * HEAP * PATH],
        });
        Ok(())
    }

    /// Grows the trees of a round whose leaves have lines, which `seed` sets
    /// apart. `fit` gets each output's tree, whose leaves have the numbers that
    /// they would have without a line, its leaves' sums, and room for the lines.
    /// `false` is as in [`take`](Self::take), which must have had the trees
    /// before.
    pub fn lined(
        &mut self,
        seed: u32,
        mut fit: impl FnMut(&[Grown], &TreeSums<'_>, &mut Said<'_>) -> Result<()>,
    ) -> Result<bool> {
        let Some(mut s) = self.slopes.take() else {
            return Err(StatError::InvalidParameter("no room for lines"));
        };
        let done = self.lined_with(&mut s, seed, &mut fit);
        self.slopes = Some(s);
        done
    }

    fn lined_with(&mut self, s: &mut Slopes, seed: u32, fit: &mut Fit<'_>) -> Result<bool> {
        let k = self.plan.outputs;
        if self.done > 0 || k > BATCH {
            return Err(StatError::InvalidParameter("too many trees not taken"));
        }
        self.start()?;
        for c in 0..k {
            self.tree(c, Self::seed(seed, c), false)?;
            self.done += 1;
            self.add_up(s, c)?;
        }
        self.done = 0;
        self.log.peek(&mut s.trees)?;
        let (trees, _) = s.trees.as_chunks::<NODE>();
        for (tree, grown) in trees.as_chunks::<HEAP>().0.iter().zip(&mut s.grown) {
            if !self.nodes(tree, grown) {
                return Ok(false);
            }
        }
        s.sums.peek(&mut s.heard)?;
        s.said.fill(0.0);
        let shape = s.shape;
        for ((grown, ints), said) in (s.grown.iter().zip(s.heard.chunks_exact(shape.all())))
            .zip(s.said.as_chunks_mut::<{ HEAP * PATH }>().0)
        {
            fit(grown, &TreeSums { ints, shape }, &mut Said(said))?;
        }
        s.lines.write(bytes_of(&s.said))?;
        let (n, stride) = (int(self.plan.rows), int(self.plan.stride()));
        for c in 0..k {
            launch(
                &*self.dev,
                s.k.say,
                int(s.spans).unsigned_abs(),
                &[
                    self.score.written_from()?,
                    self.place.device()?,
                    s.paths.device()?,
                    s.lines.device()?,
                    self.codes.device()?,
                    s.fine.device()?,
                    s.table.device()?,
                ],
                &[int(c), n, stride],
                &self.errors,
            )?;
        }
        Ok(true)
    }

    /// Adds up what the lines of output `c`'s last tree are fitted from.
    fn add_up(&mut self, s: &mut Slopes, c: usize) -> Result<()> {
        let (dev, err, out) = (&*self.dev, &self.errors, int(c));
        let bufs = [s.paths.written_from()?, self.tree.device()?];
        launch(dev, s.k.paths, 1, &bufs, &[out], err)?;
        let (n, stride) = (int(self.plan.rows), int(self.plan.stride()));
        let scale = self.scale.device()?;
        launch(
            dev,
            s.k.sums,
            int(s.groups).unsigned_abs(),
            &[
                s.parts.written(),
                self.place.device()?,
                s.paths.device()?,
                self.codes.device()?,
                s.fine.device()?,
                s.table.device()?,
                self.feats.device()?,
                self.g.device()?,
                self.h.device()?,
                scale,
            ],
            &[out, n, stride, int(s.spans), int(s.groups)],
            err,
        )?;
        let bufs = [s.sums.written_from()?, s.parts.device()?, scale];
        let all = groups(s.shape.all());
        launch(dev, s.k.fold, all, &bufs, &[out, int(s.groups)], err)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
mod tests {
    use super::super::super::tests::devices;
    use super::super::tests::{table, Table};
    use super::super::{Grad, SLOTS};
    use super::*;

    /// What the codes stand for: features 0 and 4 have bins that count as one
    /// value, the others such as don't.
    fn stands(t: &Table) -> (Vec<[f32; 2]>, Vec<u8>) {
        let mut all = vec![[0.0; 2]; t.cuts.len() * SLOTS];
        for (f, &(cuts, _)) in t.cuts.iter().enumerate() {
            let wide = 2.0 / (cuts + 1) as f32;
            for c in 0..=cuts {
                let from = -1.0 + wide * c as f32;
                all[f * SLOTS + c] = if f % 4 == 0 {
                    [from + wide / 2.0, 0.0]
                } else {
                    [from, wide / 256.0]
                };
            }
        }
        let fine = (0..t.codes.len()).map(|i| (i * 7919 % 251) as u8);
        (all, fine.collect())
    }

    /// The features of the path to leaf `p`, nearest first.
    fn path(tree: &[Grown], mut p: usize) -> Vec<usize> {
        let mut own = Vec::new();
        while p > 1 {
            p /= 2;
            if let Grown::Split { feature, .. } = tree[p] {
                if !own.contains(&feature) && own.len() < LINE {
                    own.push(feature);
                }
            }
        }
        own
    }

    /// Checks each leaf's sums against its rows', and that the lines are in the
    /// scores of the rounds after.
    fn check(name: &str, t: &Table, dev: &Arc<dyn Driver>) {
        eprintln!("{name}: {:?}, even {}", t.plan.grad, t.plan.even);
        let (n, k) = (t.plan.rows, t.plan.outputs);
        let (table, fine) = stands(t);
        let value = |f: usize, i: usize| {
            let at = f * n + i;
            let [from, wide] = table[f * SLOTS + usize::from(t.codes[at])].map(f64::from);
            from + wide
                * if wide == 0.0 {
                    0.0
                } else {
                    f64::from(fine[at]) + 0.5
                }
        };
        let mut forge = t.forge(dev);
        let put = |f: usize, out: &mut [u8]| {
            out.copy_from_slice(&fine[f * n..(f + 1) * n]);
            f % 4 != 0
        };
        forge.slope(&table, put).unwrap();
        let mut score = vec![0.0f32; n * k];
        for round in 0..3 {
            let before = score.clone();
            let mut c = 0;
            let told = forge.lined(round, |tree, sums, said| {
                let mut leaves: Vec<_> = (0..HEAP)
                    .map(|_| (LeafSums::default(), Vec::new()))
                    .collect();
                for (p, node) in tree.iter().enumerate() {
                    if let Grown::Leaf(_) = node {
                        leaves[p].1 = path(tree, p);
                        leaves[p].0.lo = [255; LINE];
                    }
                }
                for i in 0..n {
                    let p = t.leaf(tree, i).0;
                    let (g, h) = t.grads(&before[i * k..(i + 1) * k], t.y[i], c);
                    let (s, on) = &mut leaves[p];
                    s.all[0] += h;
                    s.all[1] += g;
                    s.all[2] += if h > 0.0 { g * g / h } else { 0.0 };
                    s.all[3] += 1.0;
                    for (q, &f) in on.iter().enumerate() {
                        let (z, code) = (value(f, i), t.codes[f * n + i]);
                        s.h[q] += h * z;
                        s.g[q] += g * z;
                        for (e, &by) in on[..=q].iter().enumerate() {
                            s.square[q][e] += h * z * value(by, i);
                        }
                        if usize::from(code) <= t.cuts[f].0 {
                            s.lo[q] = s.lo[q].min(code);
                            s.hi[q] = s.hi[q].max(code);
                        }
                    }
                }
                let mut seen = 0;
                for (p, node) in tree.iter().enumerate() {
                    let Grown::Leaf(v) = *node else { continue };
                    seen += 1;
                    let (want, on) = &leaves[p];
                    let got = sums.leaf(p);
                    assert_eq!(got.all[3], want.all[3], "rows of leaf {p}");
                    // Without a line it would be this.
                    let alone = -want.all[1] / (want.all[0] + 1.0);
                    assert!((f64::from(v) - alone).abs() < 3e-3, "{v}, not {alone}");
                    let size = 1e-4 * want.all[3].max(1.0);
                    let near = |a: f64, b: f64, what: &str| {
                        assert!((a - b).abs() < size, "{what} of leaf {p}: {a}, not {b}");
                    };
                    near(got.all[0], want.all[0], "Hessians");
                    near(got.all[1], want.all[1], "gradients");
                    let most = want.all[2].max(1.0) * 1e-3;
                    assert!((got.all[2] - want.all[2]).abs() < most.max(size));
                    for q in 0..on.len() {
                        near(got.h[q], want.h[q], "h z");
                        near(got.g[q], want.g[q], "g z");
                        for e in 0..=q {
                            near(got.square[q][e], want.square[q][e], "h z z");
                        }
                        let ends = [want.lo[q], want.hi[q]];
                        assert_eq!([got.lo[q], got.hi[q]], ends, "ends of {q} of leaf {p}");
                    }
                    let slope = |q: usize| (q as f64 - 1.5) * 0.1;
                    said.set(p, p as f64 * 1e-3, (0..on.len()).map(slope));
                    for i in (0..n).filter(|&i| t.leaf(tree, i).0 == p) {
                        let line = on.iter().enumerate();
                        let line = line.map(|(q, &f)| slope(q) * value(f, i));
                        score[i * k + c] += (p as f64 * 1e-3 + line.sum::<f64>()) as f32;
                    }
                }
                assert!(seen > 1, "one leaf");
                c += 1;
                Ok(())
            });
            assert!(told.unwrap());
            assert_eq!(c, k);
        }
        // Rounds without lines go on from there.
        forge.round(9).unwrap();
        let mut trees = Vec::new();
        assert!(forge.take(|g| trees.push(g.to_vec())).unwrap());
        for (c, tree) in trees.iter().enumerate() {
            let mut sums = vec![[0.0f64; 2]; HEAP];
            for i in 0..n {
                let (g, h) = t.grads(&score[i * k..(i + 1) * k], t.y[i], c);
                let s = &mut sums[t.leaf(tree, i).0];
                (s[0], s[1]) = (s[0] + h, s[1] + g);
            }
            for (node, s) in tree.iter().zip(&sums) {
                if let Grown::Leaf(v) = *node {
                    let want = -0.5 * s[1] / (s[0] + 1.0);
                    assert!((f64::from(v) - want).abs() < 3e-3, "leaf {v}, not {want}");
                }
            }
        }
    }

    #[test]
    fn lines_have_the_sums_of_their_rows() {
        for (name, dev) in devices() {
            for (grad, k) in [
                (Grad::Squared, 1),
                (Grad::Logistic(2.0), 1),
                (Grad::Softmax, 3),
            ] {
                for even in [false, true] {
                    let mut t = table(9_001, grad, k);
                    t.plan.even = even;
                    check(name, &t, dev);
                }
            }
        }
    }

    #[test]
    fn drawn_rows_leave_the_sums_to_all() {
        for (name, dev) in devices() {
            for (depth, even) in [(1, false), (super::super::MAX_DEPTH, false), (6, true)] {
                let mut t = table(40_000, Grad::Squared, 1);
                (t.plan.draw, t.plan.depth, t.plan.even) = (Some(12_000), depth, even);
                check(name, &t, dev);
            }
        }
    }

    #[test]
    fn tables_of_another_shape_are_errors() {
        for (_, dev) in devices() {
            let t = table(5_000, Grad::Squared, 1);
            let mut forge = t.forge(dev);
            assert!(forge.lined(0, |_, _, _| Ok(())).is_err(), "no room yet");
            assert!(forge.slope(&[[0.0; 2]; 7], |_, _| false).is_err());
        }
    }
}

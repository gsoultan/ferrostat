//! Leaves that hold a line rather than a number, as `ml::tree::linear` has
//! them on the CPU.
//!
//! The device finds every row's leaf and adds up, leaf by leaf, the products of
//! which the line's least squares are made. The CPU solves them, for that is
//! little work and takes numbers of 64 bits, and the device adds what the lines
//! say to the scores.
//!
//! The products are rounded to integers, so that their sums are the same in
//! whatever order the rows come. A group of threads adds up 4096 rows in its
//! shared memory, where it keeps the leaves' features too, and then adds that to
//! the device's.

use super::super::mem::Mem;
use super::super::Driver;
use super::{
    int, Buf, Forge, Grad, Grown, Part, Parts, Text, B, BATCH, F, HEAP, I, NODE, OWN, SPAN,
};
use crate::error::{Result, StatError};
use crate::map::bytes_of;
use std::sync::{Arc, Mutex, PoisonError};

/// The most features of a line, as on the CPU: those split on nearest to the
/// leaf.
pub(crate) const LINE: usize = 7;
/// The sums of a leaf that lie side by side, each in another bank of a group's
/// shared memory: threads that run together wait for each other at a bank.
const BANKS: usize = 32;
/// What the largest product counts as: 4096 of them stay below 2³¹.
const FINE: f32 = 524_000.0;
/// The most rows: the sums' lower halves, below 2¹⁶ for each 4096 of them and for
/// what each group has left at its end, stay below 2³².
const MOST: usize = 1 << 27;

/// How the sums and lines of a tree of some depth are laid out. A leaf's place
/// is where it would be if the tree were full.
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

    /// The place of the leaf of number `p`.
    fn place(self, p: usize) -> usize {
        let mut slot = p.max(1);
        while slot < self.leaves {
            slot *= 2;
        }
        slot & (self.leaves - 1)
    }

    /// The sums of a leaf: of Hessians, gradients, squared gradients by the
    /// Hessian and rows; of Hessians and of gradients times each feature; and of
    /// Hessians times two features.
    fn width(self) -> usize {
        4 + 2 * self.line + self.line * (self.line + 1) / 2
    }

    /// The room for all leaves' sums: the first of each leaf together, and then
    /// the others by leaf.
    fn cells(self) -> usize {
        self.leaves * self.width().max(BANKS)
    }

    /// Where the `i`th sum of a leaf is.
    fn cell(self, slot: usize, i: usize) -> usize {
        if i < BANKS {
            slot * BANKS + i
        } else {
            i * self.leaves + slot
        }
    }

    /// The integers of a tree: two halves of each sum; by feature and leaf the
    /// least code, and how far below 255 the largest is; and the largest Hessian,
    /// gradient and square.
    fn all(self) -> usize {
        2 * self.cells() + 2 * self.line * self.leaves + 3
    }

    /// The integers that hold a leaf's features.
    fn way(self) -> usize {
        self.line / 2 + 1
    }

    /// The numbers of the leaves' lines.
    fn lines(self) -> usize {
        self.leaves * (self.line + 1)
    }

    fn consts(self) -> String {
        format!(
            "#define LEAVES {}\n#define LINE {}\n#define WIDTH {}\n#define BANKS {BANKS}\n\
             #define CELLS {}\n#define ENDS (2 * LINE * LEAVES)\n#define ALL {}\n#define WAY {}\n\
             #define FINE {FINE:?}f\n",
            self.leaves,
            self.line,
            self.width(),
            self.cells(),
            self.all(),
            self.way(),
        )
    }
}

/// A leaf's place, a number of at most 1 in units, and what a value is.
const HELP: &str = "DECL int slot_(int p) {
	for (int l = 0; l < LINE; l++) if (p < LEAVES) p *= 2;
	return p & (LEAVES - 1);
}
DECL int fix_(float v) { return int(v * FINE + (v < 0.0f ? -0.5f : 0.5f)); }
DECL float value_(Two bin, int in_) { return bin.x + bin.y * (float(in_) + 0.5f); }
";

/// The features that each leaf's path splits on, nearest to the leaf first: how
/// many and the first in an integer, and then two in each, for trees that have a
/// second level have at most 2¹⁶ features, and those that have a third 2¹⁵
/// ([`MAX_HIST`](super::MAX_HIST)). Clears the sums. Buffers: paths, sums, turns;
/// tree, scale.
const PATHS: &str = "
	SHARED int split[HEAP * 2];
	split[tid] = i0[tid * 3]; split[HEAP + tid] = i0[tid * 3 + 2];
	float mh = i1[5] * 262144.0f, mg = i1[6] * 262144.0f, ms = i1[9] > 0.0f ? i1[9] : 1.0f;
	SYNC;
	int n = 0, own[LINE + 1];
	for (int q = 0; q <= LINE; q++) own[q] = 0;
	if (tid > 0 && split[tid] == -1) {
		for (uint p = tid >> 1; p > 0 && n < LINE; p >>= 1) {
			// A node that passes asks nothing.
			if (fbits(split[HEAP + p]) < 0.0f) continue;
			int f = split[p];
			bool had = false;
			for (int q = 0; q < n; q++) had = had || own[q] == f;
			if (!had) own[n++] = f;
		}
		GLOBAL int* to = &o0[slot_(int(tid))];
		to[0] = n << 28 | own[0];
		for (int q = 1; q < WAY; q++) to[q * LEAVES] = own[2 * q] << 16 | own[2 * q - 1];
	}
	for (uint i = tid; i < 2 * CELLS + ENDS; i += GROUP) o1[i] = i < 2 * CELLS ? 0 : 255;
	if (tid < 3) o1[2 * CELLS + ENDS + tid] = int(ubits(tid == 0 ? mh : tid == 1 ? mg : ms));
	if (tid < 2) o2[tid] = 0;
";

/// Brings the paths near, for the kernels that have places and paths as their
/// first inputs.
const NEAR: &str = "
	uint n = uint(@n), stride = uint(@stride);
	SHARED int way[LEAVES * WAY];
	bring_<int, LEAVES * WAY>(way, i1, tid);
	SYNC;
";

/// Of each of `ROWS` rows `r` its leaf's place and the features of that one's line.
const LEAF: &str = "
		int leaf[ROWS], f[ROWS * LINE];
		for (uint q = 0; q < ROWS; q++) leaf[q] = int(i0[r[q]]);
		for (uint q = 0; q < ROWS; q++) {
			leaf[q] = slot_(leaf[q]);
			for (uint e = 0; e < LINE; e++) {
				int two = way[(e + 1) / 2 * LEAVES + uint(leaf[q])];
				f[q * LINE + e] = e == 0 ? two & 0xfffffff : e % 2 != 0 ? two & 0xffff : two >> 16;
			}
		}
";

/// Their codes, where in its bin each value is, and those bins, of which
/// `value_` makes a share of the furthest that the feature is from its mean. For
/// the kernels that have codes, places in bins, and what codes stand for as the
/// inputs after those of `NEAR`.
const VALUES: &str = "
		int k[ROWS * LINE], in_[ROWS * LINE];
		Two bin[ROWS * LINE];
		for (uint e = 0; e < ROWS * LINE; e++) {
			uint of = uint(f[e]) * stride + r[e / LINE];
			k[e] = int(i2[of]); in_[e] = int(i3[of]);
		}
		for (uint e = 0; e < ROWS * LINE; e++) bin[e] = *(const GLOBAL Two*)&i4[(f[e] * SLOTS + k[e]) * 2];
";

/// Adds up what the leaves' lines are fitted from. A group takes the next rows
/// whenever it is free: had each its own, a few groups would start when the others
/// end. Buffers: sums, turns; places, paths, codes and where in their bins values
/// are, what codes stand for, features, g, h, scale.
const SUMS: &str = "
#define ROWS 1
	SHARED int part[CELLS];
	SHARED int ends[ENDS];
	float mh = i8[5] * 262144.0f, mg = i8[6] * 262144.0f, ms = i8[9] > 0.0f ? i8[9] : 1.0f;
	NEAR
	for (uint i = tid; i < ENDS; i += GROUP) ends[i] = 255;
	int first = way[0];
	for (bool more = true; more;) {
		for (uint i = tid; i < CELLS; i += GROUP) part[i] = 0;
		// As many rows as the integers hold.
		for (uint turn = 0; turn < RUN; turn++) {
			SYNC;
			// There may be no shared memory left to tell the group the turn in, but
			// that of the paths, of which the first thread keeps a copy.
			if (tid == 0) way[0] = ADDG(o1, 1);
			SYNC;
			uint r[1] = {uint(way[0]) * GROUP + tid};
			SYNC;
			if (tid == 0) way[0] = first;
			if (r[0] - tid >= n) { more = false; break; }
			SYNC;
			if (r[0] >= n) continue;
			int last[LINE], v[BANKS];
			float g = i6[r[0]], h = HESS(i7[r[0]]);
			LEAF
			for (int e = 0; e < LINE; e++) last[e] = i5[2 * f[e]];
			VALUES
			// While the bins are on their way.
			int at = leaf[0], m = way[at] >> 28;
			for (int e = 0; e < LINE; e++) {
				// The missing one is beyond the last.
				bool seen = e < m && k[e] <= last[e];
				int low = seen ? k[e] : 255, high = seen ? 255 - k[e] : 255;
				if (low < ends[e * LEAVES + at]) mins(&ends[e * LEAVES + at], low);
				if (high < ends[(LINE + e) * LEAVES + at]) mins(&ends[(LINE + e) * LEAVES + at], high);
			}
			float wh = h / mh, wg = g / mg, z[LINE];
			for (int e = 0; e < LINE; e++) z[e] = e < m ? value_(bin[e], in_[e]) : 0.0f;
			for (int q = 0; q < BANKS; q++) v[q] = 0;
			v[0] = fix_(wh); v[1] = fix_(wg); v[2] = fix_(h > 0.0f ? g * g / h / ms : 0.0f); v[3] = 1;
			for (int e = 0, q = 4 + 2 * LINE; e < LINE; e++) {
				v[4 + e] = fix_(wh * z[e]); v[4 + LINE + e] = fix_(wg * z[e]);
				for (int o = 0; o <= e; o++, q++) {
					int by = fix_(wh * z[e] * z[o]);
					if (q < BANKS) v[q] = by;
					else adds(&part[q * LEAVES + at], by);
				}
			}
			// Threads that run together would wait for each other at a bank, so that
			// each adds to another of its leaf's sums at a time: the one numbered
			// `tid ^ s`, which the exchange brings to `v[s]`.
			for (uint s = 1; s < BANKS; s <<= 1)
				for (uint q = 0; q < BANKS; q++) {
					if ((q & s) != 0u) continue;
					int a = v[q], b = v[q + s];
					v[q] = (tid & s) != 0u ? b : a; v[q + s] = (tid & s) != 0u ? a : b;
				}
			for (uint s = 0; s < BANKS; s++) adds(&part[(uint(at) * BANKS + tid % BANKS) ^ s], v[s]);
		}
		SYNC;
		for (uint i = tid; i < CELLS; i += GROUP) {
			int v = part[i];
			if (v == 0) continue;
			ADDG(&o0[i], v & 0xffff);
			ADDG(&o0[CELLS + i], v >> 16);
		}
	}
	for (uint i = tid; i < ENDS; i += GROUP) if (ends[i] < 255) MING(&o0[2 * CELLS + i], ends[i]);
";

/// Adds what the leaves' lines say to the scores. A group takes the next rows
/// whenever it is free, as in [`SUMS`]. Buffers: scores, turns; places, paths,
/// codes and where in their bins values are, what codes stand for, lines.
const SAY: &str = "
#define ROWS 2
	SHARED float line[LEAVES * (LINE + 1)];
	SHARED int turn_[1];
	bring_<float, LEAVES * (LINE + 1)>(line, i5, tid);
	NEAR
	for (;;) {
		if (tid == 0) turn_[0] = ADDG(&o1[1], 1);
		SYNC;
		uint first = uint(turn_[0]) * ROWS * GROUP, r[ROWS];
		SYNC;
		if (first >= n) return;
		float score[ROWS];
		for (uint q = 0; q < ROWS; q++) {
			uint at = first + q * GROUP + tid;
			r[q] = at < n ? at : n - 1;
			score[q] = o0[r[q]];
		}
		LEAF
		VALUES
		for (uint q = 0; q < ROWS; q++) {
			float v = line[leaf[q]];
			int m = way[leaf[q]] >> 28;
			for (int e = 0; e < LINE; e++) {
				uint at = q * LINE + uint(e);
				v += e < m ? line[(e + 1) * LEAVES + leaf[q]] * value_(bin[at], in_[at]) : 0.0f;
			}
			if (first + q * GROUP + tid < n) o0[r[q]] = score[q] + v;
		}
	}
";

struct Kernels {
    paths: u64,
    sums: u64,
    say: u64,
}

/// The kernels compiled so far by their device, the trees' depth, and whether
/// every Hessian is 1 and a round has several trees, which live as long as the
/// program.
type Kept = (Arc<dyn Driver>, (usize, [bool; 2]), Arc<Kernels>);
static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

impl Kernels {
    fn kept(dev: &Arc<dyn Driver>, depth: usize, grad: Grad, k: usize) -> Result<Arc<Self>> {
        let what = (depth, [grad.flat(), k > 1]);
        let mut all = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(k) = (all.iter()).find(|k| Arc::ptr_eq(&k.0, dev) && k.1 == what) {
            return Ok(Arc::clone(&k.2));
        }
        let k = Arc::new(Self::new(&**dev, Shape::new(depth), what.1)?);
        all.push((Arc::clone(dev), what, Arc::clone(&k)));
        Ok(k)
    }

    fn new(dev: &dyn Driver, shape: Shape, kind: [bool; 2]) -> Result<Self> {
        let make = |outs: &[Buf], ins: &[Buf], params: &[&str], body: &str| {
            let t = Text {
                outs,
                ins,
                params,
                body: &(body.replace("NEAR\n", NEAR))
                    .replace("LEAF\n", LEAF)
                    .replace("VALUES\n", VALUES),
            };
            dev.compile(&t.source(dev.dialect(), kind, &shape.consts(), &[HELP]))
        };
        // In small letters what each tree has for itself.
        let [f, i, b] = OWN;
        let rows = ["n", "stride"];
        Ok(Self {
            paths: make(&[i, i, i], &[i, f], &[], PATHS)?,
            sums: make(&[i, i], &[b, i, B, B, F, I, f, f, f], &rows, SUMS)?,
            say: make(&[f, i], &[b, i, B, B, F, f], &rows, SAY)?,
        })
    }
}

/// What trees with lines take beyond the others.
pub(super) struct Slopes {
    k: Arc<Kernels>,
    shape: Shape,
    /// By feature and code, what its values count as.
    table: Mem,
    /// Where in its bin each value is, by column as the codes.
    fine: Mem,
    /// By output, as are the turns of adding up and of adding to the scores.
    paths: Parts,
    lines: Parts,
    sums: Parts,
    turns: Parts,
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
        let (slot, cells) = (self.shape.place(p), self.shape.cells());
        let sum = |i: usize| {
            let at = self.shape.cell(slot, i);
            let low = self.int(at).cast_unsigned();
            f64::from(low) + f64::from(self.int(cells + at)) * 65536.0
        };
        let ends = 2 * cells;
        let most = |i: usize| {
            let v = self.ints.get(ends + 2 * line * leaves + i).copied();
            f64::from(v.unwrap_or(0.0)) / f64::from(FINE)
        };
        let (mh, mg, ms) = (most(0), most(1), most(2));
        let mut out = LeafSums {
            all: [sum(0) * mh, sum(1) * mg, sum(2) * ms, sum(3)],
            unit: 0.5 * mh,
            ..LeafSums::default()
        };
        for q in 0..line {
            out.h[q] = sum(4 + q) * mh;
            out.g[q] = sum(4 + line + q) * mg;
            for e in 0..=q {
                out.square[q][e] = sum(4 + 2 * line + q * (q + 1) / 2 + e) * mh;
            }
            let end = |i: usize| self.int(ends + i * leaves + slot).clamp(0, 255) as u8;
            (out.lo[q], out.hi[q]) = (end(q), 255 - end(line + q));
        }
        out
    }
}

/// The lines of a tree's leaves.
pub(crate) struct Said<'a> {
    to: &'a mut [f32],
    shape: Shape,
}

impl Said<'_> {
    /// Gives the leaf of number `p` its value at the features' means and its
    /// slopes, for features as [`LeafSums`] has them.
    pub fn set(&mut self, p: usize, value: f64, slopes: impl Iterator<Item = f64>) {
        let all = std::iter::once(value).chain(slopes.take(self.shape.line));
        let (slot, leaves) = (self.shape.place(p), self.shape.leaves);
        let to = self.to.iter_mut().skip(slot).step_by(leaves);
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
        let stride = self.plan.stride();
        let new = |words: usize| Mem::new(&self.dev, words);
        let every = |words: usize| Parts::new(&self.dev, k, words);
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
            k: Kernels::kept(&self.dev, self.plan.depth, self.plan.grad, k)?,
            shape,
            table: to,
            fine: places,
            paths: every(shape.leaves * shape.way())?,
            lines: every(shape.lines())?,
            sums: every(shape.all())?,
            turns: every(2)?,
            trees: vec![0.0; k * HEAP * NODE],
            grown: vec![[Grown::None; HEAP]; k],
            heard: vec![0.0; k * shape.all()],
            said: vec![0.0; k * shape.lines()],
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
        for (first, trees) in self.lots() {
            self.grow(first, trees, seed, false)?;
            self.done += trees;
            self.add_up(s, first, trees)?;
        }
        self.done = 0;
        self.log.peek(&mut s.trees)?;
        let (trees, _) = s.trees.as_chunks::<NODE>();
        for (tree, grown) in trees.as_chunks::<HEAP>().0.iter().zip(&mut s.grown) {
            if !self.nodes(tree, grown) {
                return Ok(false);
            }
        }
        s.sums.mem.peek(&mut s.heard)?;
        s.said.fill(0.0);
        let shape = s.shape;
        for ((grown, ints), said) in (s.grown.iter().zip(s.heard.chunks_exact(shape.all())))
            .zip(s.said.chunks_exact_mut(shape.lines()))
        {
            let mut said = Said { to: said, shape };
            fit(grown, &TreeSums { ints, shape }, &mut said)?;
        }
        s.lines.mem.write(bytes_of(&s.said))?;
        let bufs = [
            self.score.from(0)?,
            s.turns.from(0)?,
            self.place.from(0)?,
            s.paths.from(0)?,
            Part::all(&self.codes)?,
            Part::all(&s.fine)?,
            Part::all(&s.table)?,
            s.lines.from(0)?,
        ];
        let (n, over) = (self.plan.rows, self.plan.rows.div_ceil(SPAN));
        let params = [int(n), int(self.plan.stride())];
        self.run(s.k.say, k, over, &bufs, &params)?;
        Ok(true)
    }

    /// Adds up what the lines of some outputs' last trees are fitted from, which
    /// have just grown together: from the `first` on.
    fn add_up(&mut self, s: &mut Slopes, first: usize, trees: usize) -> Result<()> {
        let (paths, sums, turns) = (
            s.paths.from(first)?,
            s.sums.from(first)?,
            s.turns.from(first)?,
        );
        let scale = self.scale.from(0)?;
        let bufs = [paths, sums, turns, self.tree.from(0)?, scale];
        self.run(s.k.paths, trees, 1, &bufs, &[])?;
        let bufs = [
            sums,
            turns,
            self.place.from(first)?,
            paths,
            Part::all(&self.codes)?,
            Part::all(&s.fine)?,
            Part::all(&s.table)?,
            Part::all(&self.feats)?,
            self.g.from(first)?,
            self.h.from(first)?,
            scale,
        ];
        let (n, over) = (self.plan.rows, self.plan.rows.div_ceil(SPAN));
        let params = [int(n), int(self.plan.stride())];
        self.run(s.k.sums, trees, over, &bufs, &params)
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
    use super::super::SLOTS;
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

    /// The trees of a round and what their lines are fitted from are the same
    /// however many of them grow together.
    #[test]
    fn lines_do_not_care_which_trees_grow_together() {
        for (name, dev) in devices() {
            let t = table(9_001, Grad::Softmax, 5);
            let (table, fine) = stands(&t);
            let grow = |lot: usize| {
                let mut forge = t.forge(dev);
                forge.lot = lot;
                let put = |f: usize, out: &mut [u8]| {
                    out.copy_from_slice(&fine[f * 9_001..(f + 1) * 9_001]);
                    true
                };
                forge.slope(&table, put).unwrap();
                let mut all = Vec::new();
                for round in 0..2 {
                    let told = forge.lined(round, |tree, sums, said| {
                        for (p, node) in tree.iter().enumerate() {
                            if let Grown::Leaf(v) = *node {
                                let own = sums.leaf(p);
                                let slopes = own.g.map(|g| -g / (own.all[0] + 1.0));
                                said.set(p, f64::from(v), slopes.into_iter());
                                all.push(format!("{p}: {v:?} {own:?}"));
                            }
                        }
                        Ok(())
                    });
                    assert!(told.unwrap());
                }
                all
            };
            let alone = grow(1);
            assert!(alone.len() > 20);
            assert!(grow(4) == alone, "{name}");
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

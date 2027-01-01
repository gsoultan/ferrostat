//! Boosted trees grown on a GPU.
//!
//! The whole of a round runs on the device: scores, gradients, the draw of
//! rows, histograms, splits, and the leaves' values. Nothing waits for the
//! CPU, which reads the finished trees some rounds later, so launches
//! follow each other without a gap.
//!
//! The steps are those of the CPU's grower (`ml::tree::quant` and
//! `sampled`): statistics are rounded at random to 16-bit integers, so
//! that a histogram is the same in whatever order the rows come, and only
//! the lighter child of a node gets its histogram from rows, which are listed
//! as they go there. Nodes are numbered as in a heap: the root is 1, and the
//! children of `p` are `2p` and `2p + 1`. A row's node is a byte.
//!
//! The trees of a round's outputs grow together: a launch has groups of threads
//! for each of a few trees, for one tree alone would leave much of a device idle.
//!
//! A group of threads builds the histograms of a few features over a stretch
//! of rows in its shared memory, and then adds them to the device's. The time
//! goes into waiting for memory: a thread asks for all that several rows need
//! before it uses any of it, and threads side by side take what lies side by
//! side, which the device moves together. Compilers move a load to where its
//! value is first used, and there a thread waits for it alone. That is why some
//! kernels have the group wait between asking and using, leave early only after
//! that, or look at a value that settles nothing.

mod slopes;
mod sort;

pub(crate) use slopes::LeafSums;
pub(crate) use sort::Values;

use super::dialect::{Dialect, Lang, Ty, GROUP};
use super::mem::{launch, Mem};
use super::{opened, Device, Driver};
use crate::error::{Result, StatError};
use slopes::Slopes;
use std::sync::{Arc, Mutex, PoisonError};

/// The deepest tree: its nodes are numbered by a byte.
pub(crate) const MAX_DEPTH: usize = 7;
/// The numbers of nodes.
const HEAP: usize = 256;
/// Bins of a feature. A histogram has the Hessians' sums of all bins, and then
/// the gradients'.
const SLOTS: usize = 256;
/// The histograms a group's shared memory holds.
const PASS: usize = 16;
/// The most features whose histograms a group builds.
const WIDE: usize = 4;
/// About how many groups share the work on a tree's histograms. Each has all the
/// shared memory there may be, of which few devices have more than this at once.
const CROWD: usize = 160;
/// Rows a thread takes at a time.
const RUN: usize = 16;
/// Rows a group takes when every thread takes a run.
const SPAN: usize = GROUP * RUN;
/// The most bytes of histograms.
const MAX_HIST: usize = 1 << 29;
/// The most trees that grow together: what more would need no device has near.
const LOT: usize = 4;
/// What sets the draws and roundings of a round's trees apart.
const APART: u32 = 0x6A09_E667;
/// The bit of a split's code that says that the right child is the light one, of
/// which the rows make the histogram. Those below are twice the bin, and whether
/// missing values go left.
const LIGHT: usize = 2 * SLOTS;
/// The integers that count a tree's rows: the first those drawn, and then, at
/// these places, those of them that looks take, those listed for each level but
/// the first, and the turns of drawing that are taken.
const COUNTS: usize = 16;
const PICKS: usize = 1;
const LISTED: usize = 1;
const TURN: usize = LISTED + MAX_DEPTH;
/// The integers of a node of a finished tree.
const NODE: usize = 4;
/// Trees after which the CPU reads those finished.
pub(crate) const BATCH: usize = 64;

/// Groups of bins a feature is cut into for a look at pairs of features, as
/// `ml::tree::pairs` takes on the CPU.
const CELLS: usize = 16;
/// The most features a look pairs.
pub(crate) const MOST: usize = 32;
/// Rows a look takes. Only the root is looked at: the CPU looks at the second
/// level too, but that adds little where trees are looked at one after another,
/// and costs as much.
const SAMPLE: usize = 1 << 16;
/// The parts of a sample whose pairs are added up apart, and those that are
/// around a cut.
const SLICES: usize = 4;
const SPOTS: usize = 16;
/// The bins around a cut that are told apart: those of the groups on both
/// sides, and one for all before and one for all after.
const NEAR: usize = 2 * SLOTS / CELLS + 3;
/// The integers around a cut, for two features that follow.
const CLOSE: usize = 2 * NEAR * CELLS * 2;

/// The loss, as the kernels compute it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Grad {
    /// `(f − y)² / 2`.
    Squared,
    /// The logistic loss, positives weighted by this.
    Logistic(f32),
    /// Softmax over the outputs.
    Softmax,
    Poisson,
    Gamma,
    Tweedie(f32),
}

impl Grad {
    /// Whether every Hessian is 1, and none is kept.
    fn flat(self) -> bool {
        self == Self::Squared
    }
}

/// What is grown.
#[derive(Clone, Debug)]
pub(crate) struct Plan {
    pub rows: usize,
    pub features: usize,
    /// Trees a round, one for each output.
    pub outputs: usize,
    pub depth: usize,
    pub grad: Grad,
    /// About how many rows choose a tree's splits, if not all.
    pub draw: Option<usize>,
    pub lambda: f32,
    pub alpha: f32,
    /// The largest value of a leaf in the splits' scores, or 0.
    pub max_delta: f32,
    /// The largest value of a leaf, or 0.
    pub cap: f32,
    pub min_child_weight: f32,
    pub min_gain: f32,
    pub learning_rate: f32,
    /// Whether all nodes of a level split on the same question, as the CPU's
    /// `quant::common` has it.
    pub even: bool,
    /// Features that pairs are made of, first those that gained most.
    pub order: Vec<usize>,
}

impl Plan {
    /// Whether a device can hold it, and its numbers fit the kernels'.
    pub fn fits(&self) -> bool {
        let codes = self.stride().checked_mul(self.features);
        let scores = self.stride().checked_mul(self.outputs * 4);
        let hist = (1usize << self.depth.min(20))
            .checked_mul(self.features)
            .and_then(|v| v.checked_mul(SLOTS * 2 * 4));
        (1..=MAX_DEPTH).contains(&self.depth)
            && self.features > 0
            && (self.rows >= SPAN || self.draw.is_none() && self.rows > 0)
            && codes.is_some_and(|v| v < 1 << 31)
            && scores.is_some_and(|v| v < 1 << 31)
            && hist.is_some_and(|v| v <= MAX_HIST)
    }

    /// The room of a column: the rows, and as many as fill the last run.
    pub fn stride(&self) -> usize {
        self.rows.next_multiple_of(64)
    }

    /// The features that looks pair, some for each look in turn, and how
    /// many each takes.
    fn lists(&self) -> (Vec<i32>, usize) {
        let all: Vec<i32> = self.order.iter().map(|&f| int(f)).collect();
        if all.len() <= MOST {
            let m = all.len();
            return (all, m);
        }
        let (first, rest) = all.split_at(MOST / 2);
        let mut lists = Vec::new();
        for turn in 0..rest.len().div_ceil(MOST / 2) {
            lists.extend_from_slice(first);
            let next = rest.iter().cycle().skip(turn * (MOST / 2));
            lists.extend(next.take(MOST / 2));
        }
        (lists, MOST)
    }

    /// The room for the rows that choose the splits.
    fn room(&self) -> usize {
        match self.draw {
            // More than half as many again as are expected come only where the
            // rows that the rate is taken from are unlike the others. Those that
            // find no room are left out.
            Some(want) => (want + want / 2).next_multiple_of(64).min(self.stride()),
            None => self.stride(),
        }
    }

    /// How many trees grow together, for which a device has to have memory.
    fn lot(&self) -> usize {
        let hist = (self.features * SLOTS * 2 * 4) << self.depth;
        // A row's codes, statistic and node, and those and its place if listed.
        let own = hist + self.room() * (self.features + 14);
        (MAX_HIST / own.max(1)).clamp(1, self.outputs.clamp(1, LOT))
    }
}

/// Sets of three of `m` features that have every two of them in one set: their
/// sum is a multiple of `m`, so any two tell the third. Where that is one of the
/// two, it is −1.
fn sets(m: usize) -> Vec<[i32; 3]> {
    let mut all = Vec::new();
    for x in 0..m {
        for y in x..m {
            let z = (2 * m - x - y) % m;
            if z < y || x == z {
                continue;
            }
            all.push(match (int(x), int(y), int(z)) {
                (x, y, z) if x == y => [x, z, -1],
                (x, y, z) if y == z => [x, y, -1],
                (x, y, z) => [x, y, z],
            });
        }
    }
    all
}

/// A node of a finished tree, by its number in the heap.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Grown {
    /// The number does not occur.
    None,
    Leaf(f32),
    /// Its level's question gains it nothing: its left child, twice its
    /// number, stands for it.
    Pass,
    Split {
        feature: usize,
        bin: usize,
        miss_left: bool,
        gain: f32,
    },
}

/// The kernels.
struct Kernels {
    grad: u64,
    rate: u64,
    draw: u64,
    hist: u64,
    few: u64,
    scan: u64,
    ask: u64,
    pick: u64,
    step: u64,
    place: u64,
    leaf: u64,
    pair: u64,
    lead: u64,
    spot: u64,
    refine: u64,
}

/// What a kernel takes of some memory: where it is, the words before the first
/// tree's part, and those from a tree's part to the next one's.
#[derive(Clone, Copy)]
struct Part {
    ptr: u64,
    from: usize,
    each: usize,
}

impl Part {
    /// What all trees share.
    fn all(mem: &Mem) -> Result<Self> {
        Ok(Self {
            ptr: mem.device()?,
            from: 0,
            each: 0,
        })
    }
}

/// Memory that has a part for each of some trees.
struct Parts {
    mem: Mem,
    each: usize,
}

impl Parts {
    fn new(dev: &Arc<dyn Driver>, trees: usize, each: usize) -> Result<Self> {
        let mem = Mem::new(dev, trees * each)?;
        Ok(Self { mem, each })
    }

    /// The parts from the `first` on, for a kernel that may write them.
    fn from(&mut self, first: usize) -> Result<Part> {
        Ok(Part {
            ptr: self.mem.written_from()?,
            from: first * self.each,
            each: self.each,
        })
    }
}

/// A table on a device, and the rounds so far. What is said to be by output has a
/// part for each of a round's trees; what is said to be by tree, for each of those
/// that grow together.
pub(crate) struct Forge {
    dev: Arc<dyn Driver>,
    plan: Plan,
    k: Arc<Kernels>,
    /// The most codes of a feature.
    bins: usize,
    /// Codes by column.
    codes: Mem,
    /// Of each feature its cuts, and whether values are missing.
    feats: Mem,
    y: Mem,
    /// By output: the rows' scores, gradients, and Hessians, which are none if all
    /// are 1.
    score: Parts,
    g: Parts,
    h: Parts,
    /// By output: every row's node in the last tree, and its leaves' values.
    place: Parts,
    value: Parts,
    /// By output: sums of the statistics' sizes, by group of rows.
    sizes: Parts,
    /// How many trees grow together.
    lot: usize,
    /// By tree from here on: the units of the integers, and the rate of the draw.
    scale: Parts,
    /// How many rows are drawn, picked and listed.
    count: Parts,
    /// The codes, statistics and nodes of the rows drawn.
    drawn: Parts,
    stats: Parts,
    node: Parts,
    /// The places among those of the rows that went to light children, their
    /// statistics and nodes.
    listed: Parts,
    few: Parts,
    below: Parts,
    hist: Parts,
    /// Every feature's best split of every node: the gains, the codes, and the sums
    /// of what goes left.
    best: Parts,
    /// Of a level that asks one question, what each gains each node.
    gains: Parts,
    /// Of each node its feature, code, and gain.
    tree: Parts,
    /// The sums of each node.
    sums: Parts,
    /// All rows' sums of each leaf, and then the turns of finding them.
    whole: Parts,
    /// The features that looks at pairs take, how many a look, and how many
    /// lists there are.
    lists: Mem,
    paired: usize,
    turns: usize,
    /// The features' places in a list, three by three, and how many such sets
    /// there are.
    sets: Mem,
    trios: usize,
    /// By output: how long the last fruitless looks make the next wait, how
    /// many trees are left of it, whether this tree's looks found something,
    /// and how many trees were looked at.
    wait: Parts,
    /// By tree: the places of the rows drawn that looks take, and then their
    /// statistics.
    picked: Parts,
    /// By part of the sample: the sums of its pairs, and of its rows.
    grid: Parts,
    seen: Parts,
    /// For each cut of each feature the score of the best split by each other
    /// that may follow, on both sides.
    leads: Parts,
    /// The cut that does best, and the sums around it.
    spot: Parts,
    near: Parts,
    /// The finished trees that the CPU has yet to read.
    log: Mem,
    errors: Mem,
    done: usize,
    /// By column which 256th of its bin each row's value is in, until trees whose leaves
    /// have lines take it, if the device has sorted the rows.
    fine: Option<Mem>,
    /// Where the bins that it sorted them into start, and how many of their 256ths are
    /// as wide as 1.
    places: Option<Mem>,
    /// What trees whose leaves have lines take.
    slopes: Option<Slopes>,
}

const TREE_METAL: &str =
    "#define ADDG(p, v) atomic_fetch_add_explicit((device atomic_int*)(p), v, memory_order_relaxed)
#define MING(p, v) atomic_fetch_min_explicit((device atomic_int*)(p), v, memory_order_relaxed)
static inline void adds(threadgroup int* p, int v) {
	atomic_fetch_add_explicit((threadgroup atomic_int*)p, v, memory_order_relaxed);
}
static inline void mins(threadgroup int* p, int v) {
	atomic_fetch_min_explicit((threadgroup atomic_int*)p, v, memory_order_relaxed);
}
struct Two { float x, y; };
#define ADDTWO(p, hi, lo) { ADDG(p, lo); ADDG((p) + 1, hi); }
";

const TREE_CUDA: &str = "#define ADDG(p, v) atomicAdd(p, v)
#define MING(p, v) atomicMin(p, v)
static __device__ inline void adds(int* p, int v) { atomicAdd(p, v); }
static __device__ inline void mins(int* p, int v) { atomicMin(p, v); }
struct alignas(8) Two { float x, y; };
// Two integers, the first of which does not overflow.
#define ADDTWO(p, hi, lo) atomicAdd((unsigned long long*)(p), ((unsigned long long)(hi) << 32) + uint(lo))
";

/// What the threads of a group find together, of rows of numbers that have one
/// for each thread. `ROW(q)` is the `q`th row of the table that a thread takes
/// when each takes the one next to its neighbour's.
const TOGETHER: &str = "#define ROW(q) (bid * SPAN + uint(q) * GROUP + tid)
DECL float least_(float a, float b) { return a < b ? a : b; }
DECL float most_(float a, float b) { return a > b ? a : b; }
// The sums of the first rows and the largest of the others, for the first
// thread. A step is two halvings, and adds in their order.
DECL void halve_(LOCAL float* part, uint tid, int sums, int all) {
	for (uint s = GROUP / 4; s > 0; s >>= 2) {
		for (int q = 0; q < all && tid < s; q++) {
			uint at = uint(q) * GROUP + tid;
			float a = part[at], b = part[at + s], c = part[at + 2 * s], d = part[at + 3 * s];
			part[at] = q < sums ? (a + c) + (b + d) : most_(most_(a, c), most_(b, d));
		}
		SYNC;
	}
}
// Brings N numbers near, all asked for at once.
template <typename T, uint N>
DECL void bring_(LOCAL T* to, const GLOBAL T* from, uint tid) {
	T own[(N + GROUP - 1) / GROUP];
	for (uint q = 0; q * GROUP < N; q++) own[q] = from[(q * GROUP + tid) % N];
	for (uint q = 0; q * GROUP < N; q++) if (q * GROUP + tid < N) to[q * GROUP + tid] = own[q];
}
// Adds to every number of up to four rows those before it: of all, or in steps
// of `unit` in its block of `n`, which is 16 or 256 units. There must be room for
// as many rows more, for no step may change what it reads.
DECL void run_(LOCAL int* part, uint tid, uint rows, uint unit, uint n) {
	int own[4];
	for (uint q = 0; q < rows; q++) own[q] = part[q * GROUP + tid];
	for (uint s = unit, old = 0; s < n; s <<= 2, old = rows - old) {
		uint many = (tid / s) & 3, at = (tid & ~(4 * s - unit)) + s - unit;
		for (uint q = 0; q < rows; q++) {
			for (uint i = 0; i < 3; i++) if (i < many) own[q] += part[(old + q) * GROUP + at + i * s];
			part[(rows - old + q) * GROUP + tid] = own[q];
		}
		SYNC;
	}
}
// Of the threads whose numbers are the same but for a multiple of `n`, a power
// of 2, the largest float of the first row, and the integer that the second has
// with it: of equal ones the least. The first `n` threads' places get them.
DECL void first_(LOCAL int* part, uint tid, uint n) {
	for (uint s = GROUP; s > n;) {
		uint many = s / n < 16 ? s / n : 16;
		s /= many;
		if (tid < s) {
			float top = fbits(part[tid]);
			int own = part[GROUP + tid];
			for (uint k = tid + s; k < many * s; k += s) {
				float v = fbits(part[k]);
				int with_ = part[GROUP + k];
				if (v > top || (v == top && with_ < own)) { top = v; own = with_; }
			}
			part[tid] = int(ubits(top)); part[GROUP + tid] = own;
		}
		SYNC;
	}
}
";

/// Helpers of several kernels.
const HELP: &str = "DECL uint hash_(uint i, uint seed) {
	uint z = (i + seed) * 0x9E3779B9u;
	z = (z ^ (z >> 15)) * 0x2C1B3C6Du;
	z = (z ^ (z >> 12)) * 0x297A2D39u;
	return z ^ (z >> 15);
}
DECL float unif(uint i, uint seed) { return fbits(0x3F800000u | (hash_(i, seed) >> 9)) - 1.0f; }
DECL float weight_(float h, float g, float lambda, float alpha, float delta) {
	float den = h + lambda;
	if (!(den > 0.0f)) return 0.0f;
	float t = g > alpha ? g - alpha : g < -alpha ? g + alpha : 0.0f;
	float w = -t / den;
	if (delta > 0.0f) w = w > delta ? delta : w < -delta ? -delta : w;
	return w;
}
DECL float score_(float h, float g, float lambda, float alpha, float delta) {
	float w = weight_(h, g, lambda, alpha, delta);
	float a = w < 0.0f ? -w : w;
	return -(2.0f * (g * w + alpha * a) + (h + lambda) * w * w);
}
DECL float chance_(float h, float g, float share, float per, float least) {
	float p = sqrt(share * h * h + g * g) * per;
	return least_(most_(p, least), 1.0f);
}
// Whether the right child of a node is the light one, whose histogram comes from
// its rows, as a bit of the split's code: `h` is the left child's Hessian, `th`
// the node's.
DECL int light_(int h, int th) { return 2.0f * float(h) > float(th) ? LIGHT : 0; }
// Writes down a node's split, by which its left child has `h` and `g` of its sums.
DECL void split_(GLOBAL int* tree, GLOBAL int* sums, int node, int f, int code, int gain, int h, int g) {
	int th = sums[2 * node], tg = sums[2 * node + 1];
	tree[node * 3] = f; tree[node * 3 + 1] = code; tree[node * 3 + 2] = gain;
	tree[2 * node * 3] = -1; tree[(2 * node + 1) * 3] = -1;
	sums[4 * node] = h; sums[4 * node + 1] = g;
	sums[4 * node + 2] = th - h; sums[4 * node + 3] = tg - g;
}
";

/// Adds the outputs' last trees to the scores and takes the gradients.
/// Buffers: scores, gradients, Hessians, sizes; targets, places, values.
/// Each group measures its rows: per output the sum of |g|, of h and of g²,
/// and the largest |g|, h and g² / h. Threads write rows side by side, but each
/// adds up rows that follow each other, for the order of a sum of floats is
/// part of it.
const GRAD: &str = "
	SHARED float part[GROUP * 6];
	SHARED float gh[AHEAD * GROUP * (2 - FLAT)];
	uint n = uint(@n), stride = uint(@stride);
	float sum[OUTPUTS * 6];
	for (int q = 0; q < OUTPUTS * 6; q++) sum[q] = 0.0f;
	for (uint turn = 0; turn < RUN; turn += AHEAD) {
		float ys[AHEAD], fs[OUTPUTS * AHEAD];
		int leaf[OUTPUTS * AHEAD];
		for (uint q = 0; q < AHEAD; q++) {
			uint r = ROW(turn + q) < n ? ROW(turn + q) : n - 1;
			ys[q] = i0[r];
			for (uint e = 0; e < OUTPUTS; e++) {
				fs[e * AHEAD + q] = o0[e * stride + r];
				leaf[e * AHEAD + q] = int(i1[e * stride + r]);
			}
		}
		SYNC;
		for (uint e = 0; e < OUTPUTS * AHEAD; e++) fs[e] += i2[e / AHEAD * HEAP + uint(leaf[e])];
		for (uint e = 0; e < OUTPUTS * AHEAD; e++) {
			uint r = ROW(turn + e % AHEAD);
			if (r < n) o0[e / AHEAD * stride + r] = fs[e];
		}
#if SOFT
		// The scores' exponentials, and their sums.
		float alls[AHEAD];
		for (uint q = 0; q < AHEAD; q++) {
			float top = fs[q];
			for (uint e = 1; e < OUTPUTS; e++) if (fs[e * AHEAD + q] > top) top = fs[e * AHEAD + q];
			alls[q] = 0.0f;
			for (uint e = 0; e < OUTPUTS; e++) {
				fs[e * AHEAD + q] = exp(fs[e * AHEAD + q] - top);
				alls[q] += fs[e * AHEAD + q];
			}
		}
#endif
		for (int c = 0; c < OUTPUTS; c++) {
			for (uint q = 0; q < AHEAD; q++) {
				uint r = ROW(turn + q);
				if (r >= n) break;
				float y = ys[q], f = fs[uint(c) * AHEAD + q], g, h;
#if SOFT
				float all = alls[q];
#endif
				{ LOSS }
				o1[uint(c) * stride + r] = g;
				gh[q * GROUP + tid] = g;
#if !FLAT
				o2[uint(c) * stride + r] = h;
				gh[(AHEAD + q) * GROUP + tid] = h;
#endif
				sum[c * 6 + 3] = most_(sum[c * 6 + 3], g < 0.0f ? -g : g);
				sum[c * 6 + 4] = most_(sum[c * 6 + 4], h);
				if (h > 0.0f) sum[c * 6 + 5] = most_(sum[c * 6 + 5], g * g / h);
			}
			SYNC;
			uint from = tid * RUN - turn * GROUP;
			for (uint q = 0; q < RUN && from < AHEAD * GROUP; q++) {
				if (bid * SPAN + tid * RUN + q >= n) break;
				float g = gh[from + q], h = HESS(gh[AHEAD * GROUP + from + q]);
				sum[c * 6] += g < 0.0f ? -g : g; sum[c * 6 + 1] += h; sum[c * 6 + 2] += g * g;
			}
			SYNC;
		}
	}
	for (int c = 0; c < OUTPUTS; c++) {
		for (int q = 0; q < 6; q++) part[q * GROUP + tid] = sum[c * 6 + q];
		SYNC;
		halve_(part, tid, 3, 6);
		if (tid < 6) o3[(uint(c) * ((n + SPAN - 1) / SPAN) + bid) * 6 + tid] = part[tid * GROUP];
		SYNC;
	}
";

/// Sets the units and the rate of a tree, and clears what it adds to.
/// Buffers: scale, counts, tree, sums, whole, histograms; sizes, g, h.
const RATE: &str = "
	SHARED float part[GROUP * 6];
#if DRAWS
	// Rows spread evenly.
	float g[RUN], h[RUN], size[RUN], hh = 0.0f, gg = 0.0f;
	for (uint q = 0; q < RUN; q++) {
		uint r = (tid * RUN + q) * (uint(@n) / SPAN);
		g[q] = i1[r]; h[q] = HESS(i2[r]);
	}
#endif
	float own[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	for (uint b = tid; b < uint(@groups); b += GROUP) {
		float v[6];
		for (uint q = 0; q < 6; q++) v[q] = i0[b * 6 + q];
		for (int q = 0; q < 6; q++) own[q] = q < 3 ? own[q] + v[q] : most_(own[q], v[q]);
	}
	for (int q = 0; q < 6; q++) part[q * GROUP + tid] = own[q];
	SYNC;
	halve_(part, tid, 3, 6);
	float sg = part[0], sh = part[GROUP], sq = part[2 * GROUP], mg = part[3 * GROUP], mh = part[4 * GROUP];
	float ms = part[5 * GROUP];
	SYNC;
	float share = 0.0f, per = 0.0f, least = 1.0f, wg = mg, wh = mh, bg = sg, bh = sh;
#if DRAWS
	// The rate, as `sampled::Rate` finds it.
	float n = float(@n), want = float(@want);
	for (int q = 0; q < RUN; q++) { hh += h[q] * h[q]; gg += g[q] * g[q]; }
	part[tid] = hh; part[GROUP + tid] = gg;
	SYNC;
	halve_(part, tid, 2, 2);
	share = part[0] > 0.0f ? 0.25f * part[GROUP] / part[0] : 0.0f;
	SYNC;
	for (int q = 0; q < RUN; q++) size[q] = sqrt(share * h[q] * h[q] + g[q] * g[q]);
	// Rows larger than 1 / per are drawn for sure; the others share the
	// rest. A few rounds find which those are.
	float goal = want * float(SPAN) / n;
	for (int turn = 0; turn < 8; turn++) {
		float rest = 0.0f, sure = 0.0f, last = per;
		for (int q = 0; q < RUN; q++) {
			if (per > 0.0f && size[q] * per >= 1.0f) sure += 1.0f;
			else rest += size[q];
		}
		part[tid] = rest; part[GROUP + tid] = sure;
		SYNC;
		halve_(part, tid, 2, 2);
		rest = part[0]; sure = part[GROUP];
		if (rest > 0.0f && goal - sure > 1.0f) per = (goal - sure) / rest;
		SYNC;
		if (per == last) break;
	}
	least = per > 0.0f ? 0.1f * want / n : want / n;
	// The largest that a weighted statistic, and that their sums, can be.
	wg = most_(mg, per > 0.0f ? least_(1.0f / per, mg / least) : mg / least);
	wh = mh / least;
	if (per > 0.0f && share > 0.0f) wh = most_(mh, least_(wh, 1.0f / (per * sqrt(share))));
	bg = 1.5f * sg; bh = 1.5f * sh;
#endif
	if (tid == 0) {
		// The finest units at which no sum overflows 31 bits and no value
		// 15, and those of the leaves' sums, which add 4096 values of 18
		// bits before they are split.
		float room = 2147000000.0f - 4.0f * float(@room);
		float uh = most_(bh / room, wh / 32000.0f), ug = most_(bg / room, wg / 32000.0f);
		uh = uh > 0.0f ? uh : 1.0f; ug = ug > 0.0f ? ug : 1.0f;
		o0[0] = uh; o0[1] = ug;
		o0[2] = share; o0[3] = per; o0[4] = least;
		o0[8] = sg;
		o0[5] = mh > 0.0f ? mh / 262144.0f : 1.0f;
		o0[6] = mg > 0.0f ? mg / 262144.0f : 1.0f;
		o0[9] = ms < 3e38f ? ms : 0.0f;
		// Statistics too uneven for integers, or not finite.
		o0[7] = ug * sg <= 0.01f * sq && sq < 1e37f && sh < 1e37f ? 0.0f : 1.0f;
		o4[4 * HEAP] = 0;
	}
	if (tid < COUNTS) o1[tid] = tid > 0 || DRAWS ? 0 : @n;
	// The root is a leaf so far, and as if it were the light child of number 0.
	o2[tid * 3] = tid == 1 ? -1 : -2; o2[tid * 3 + 1] = LIGHT;
	o3[tid * 2] = 0; o3[tid * 2 + 1] = 0;
	for (int q = 0; q < 4; q++) o4[tid * 4 + q] = 0;
	for (uint i = tid; i < uint(@d) * SLOTS * 2; i += GROUP) o5[uint(@d) * SLOTS * 2 + i] = 0;
";

/// Draws rows, rounds their statistics, and brings their codes together. Buffers:
/// codes, counts, stats, and of the rows that looks take the places and then the
/// stats; g, h, scale, codes of all rows. The rows of a turn stay in order, for
/// what is near each other is read together. A group takes the next rows whenever
/// it is free: had each its own, a few groups would start when the others end.
const DRAW: &str = "
#define CODES 10
	SHARED int part[GROUP * 2];
	SHARED int kept[HALF * GROUP];
	SHARED int stat[HALF * GROUP];
	SHARED int base[3];
	uint n = uint(@n), d = uint(@d), room = uint(@room), seed = uint(@seed) + tree_ * APART;
	float uh = i2[0], ug = i2[1], share = i2[2], per = i2[3], least = i2[4];
	for (;;) {
		if (tid == 0) base[2] = ADDG(&o1[TURN], 1);
		SYNC;
		uint first = uint(base[2]) * HALF * GROUP;
		if (first >= n) return;
		first += tid * HALF;
		float gs[HALF], hs[HALF], ps[HALF];
		for (uint q = 0; q < HALF; q++) {
			uint r = first + q < n ? first + q : n - 1;
			gs[q] = i0[r]; hs[q] = HESS(i1[r]);
		}
		// A bit for each row kept, and one for each of those that a look takes:
		// that depends on the row alone, for the places of the drawn differ
		// from run to run. Their numbers are in the halves of an integer.
		int own = 0, many = 0;
		for (uint q = 0; q < HALF; q++) {
			uint r = first + q;
			ps[q] = chance_(hs[q], gs[q], share, per, least);
			if (r >= n || !(unif(r, seed) < ps[q])) continue;
			own |= 1 << q; many++;
			if (unif(r, seed + 0x3C6EF372u) < fbits(@share)) { own |= 256 << q; many += 65536; }
		}
		part[tid] = many;
		SYNC;
		run_(part, tid, 1, 1, GROUP);
		int to = part[tid] - many, all = part[GROUP - 1];
		for (uint q = 0, k = uint(to & 0xffff); q < HALF; q++) {
			if (((own >> q) & 1) == 0) continue;
			uint r = first + q;
			float g = gs[q], h = hs[q], pr = ps[q];
			ROUND
			kept[k] = int(r); stat[k] = (qg << 16) | (qh & 0xffff);
			k++;
		}
		// Rows that find no room are left out, and looks count none of them.
		if (tid == 0) {
			base[0] = ADDG(o1, all & 0xffff);
			base[1] = base[0] < @room ? ADDG(&o1[PICKS], all >> 16) : 2 * SAMPLE;
		}
		SYNC;
		uint from = uint(base[0]);
		for (uint k = tid; k < uint(all & 0xffff) && from + k < room; k += GROUP) {
			uint r = uint(kept[k]);
			o2[from + k] = stat[k];
			for (uint f = 0; f < d; f += CODES) {
				int c[CODES];
				for (uint e = 0; e < CODES; e++) c[e] = int(i3[(f + e < d ? f + e : f) * uint(@stride) + r]);
				for (uint e = 0; e < CODES && f + e < d; e++) o0[(f + e) * room + from + k] = uchar(c[e]);
			}
		}
		uint k = uint(to & 0xffff), look = uint(base[1] + (to >> 16));
		for (uint q = 0; q < HALF; q++) {
			if (((own >> q) & 256) != 0) {
				if (look < 2 * SAMPLE) {
					bool in = from + k < room;
					o3[look] = in ? int(from + k) : 0; o3[2 * SAMPLE + look] = in ? stat[k] : 0;
				}
				look++;
			}
			k += uint((own >> q) & 1);
		}
	}
";

/// Rounds a statistic up or down at random, so that it is right on average.
const ROUND: &str = "
		float xh = h / pr / uh, xg = g / pr / ug;
		int qh = int(xh + unif(2u * r, seed + 0x51ED270Bu) + 32768.0f) - 32768;
		int qg = int(xg + unif(2u * r + 1u, seed + 0x51ED270Bu) + 32768.0f) - 32768;
";

/// The same where all rows count: only rounds. Buffers: stats; g, h, scale.
const TAKE: &str = "
	uint n = uint(@n), seed = uint(@seed) + tree_ * APART;
	float uh = i2[0], ug = i2[1], gs[RUN], hs[RUN];
	for (int q = 0; q < RUN; q++) {
		uint r = ROW(q) < n ? ROW(q) : n - 1;
		gs[q] = i0[r]; hs[q] = HESS(i1[r]);
	}
	for (int q = 0; q < RUN; q++) {
		uint r = ROW(q);
		if (r >= n) break;
		float g = gs[q], h = hs[q], pr = 1.0f;
		ROUND
		o0[r] = (qg << 16) | (qh & 0xffff);
	}
";

/// What the kernels of histograms do before they add rows to `h`, which has those
/// of `slots` nodes by `wide` features of `codes[u]` codes. Threads that run
/// together wait for each other at a counter, so that a feature of few codes has
/// several for each, up to 32.
const COUNTERS: &str = "
	for (uint i = tid; i < slots * wide * SLOTS * 2; i += GROUP) h[i] = 0;
	SYNC;
	// A code has 2 to the power of `few` counters, of which a thread takes `own`.
	uint few[WIDE], own[WIDE], most = 0;
	for (uint u = 0; u < WIDE; u++) {
		few[u] = 0;
		while (few[u] < 5 && codes[u] << (few[u] + 1) <= SLOTS) few[u]++;
		own[u] = tid & ((1u << few[u]) - 1);
		most = few[u] > most ? few[u] : most;
	}
";

/// And after that: they add `h` to the device's. A bit of `right` tells of a slot
/// whether its node is the right child of parent `up` and on.
const GIVE: &str = "
	SYNC;
	for (uint k = (1u << most) >> 1; k > 0; k >>= 1) {
		for (uint i = 0; i < 2 * slots; i++) for (uint u = 0; u < WIDE && u < wide; u++) {
			uint b = ((i / 2 * wide + u) * 2 + i % 2) * SLOTS + tid;
			if (own[u] < k && k < (1u << few[u])) h[b] += h[b + k];
		}
		SYNC;
	}
	for (uint i = 0; i < 2 * slots; i++) for (uint u = 0; u < WIDE && u < wide; u++) {
		uint slot = i / 2, node = 2 * (up + slot) + ((right >> slot) & 1);
		int v = own[u] == 0 ? h[((slot * wide + u) * 2 + i % 2) * SLOTS + tid] : 0;
		if (v != 0) ADDG(&o0[((node * d + f + u) * 2 + i % 2) * SLOTS + (tid >> few[u])], v);
	}
";

/// Adds all rows to the root's histograms. A group takes a few features and a
/// stretch of the rows. Buffers: histograms; codes, stats, counts, features. Codes
/// are read four to a word.
const HIST: &str = "
	SHARED int h[WIDE * SLOTS * 2];
	const uint slots = 1, up = 0, right = 1;
	uint d = uint(@d), blocks = (d + uint(@wide) - 1) / uint(@wide), f = bid % blocks * uint(@wide);
	uint wide = d - f < uint(@wide) ? d - f : uint(@wide), codes[WIDE];
	uint many = uint(i2[0] < @room ? i2[0] : @room), tiles = uint(@tiles);
	for (uint u = 0; u < WIDE; u++) {
		uint of = 2 * (f + (u < wide ? u : 0));
		codes[u] = i3[of] + 1 + i3[of + 1];
	}
	// The rows there are, not those there is room for, are shared out.
	uint tile = ((many + 4 * GROUP - 1) / (4 * GROUP) + tiles - 1) / tiles * 4 * GROUP;
	uint first = bid / blocks * tile, to = first + tile < many ? first + tile : many;
	SYNC;
	if (first >= to) return;
	COUNTERS
	for (uint r = first + tid * 4; r < to; r += SPAN) {
		int s[RUN], c[WIDE * 4];
		for (uint q = 0; q < 4; q++) {
			uint at = r + q * GROUP * 4 < to ? r + q * GROUP * 4 : first;
			for (uint e = 0; e < 4; e++) s[4 * q + e] = i1[at + e];
			for (uint u = 0; u < WIDE; u++) c[4 * u + q] = i0[((f + (u < wide ? u : 0)) * uint(@room) + at) / 4];
		}
		for (uint q = 0; q < RUN; q++) {
			if (r + (q >> 2) * GROUP * 4 + (q & 3) >= to) break;
			int sh = (s[q] << 16) >> 16, sg = s[q] >> 16;
			for (uint u = 0; u < WIDE && u < wide; u++) {
				uint code = (uint(c[4 * u + (q >> 2)]) >> ((q & 3) * 8)) & 255;
				uint b = u * SLOTS * 2 + (((code << few[u]) & 255) | own[u]);
				adds(&h[b], sh);
				adds(&h[b + SLOTS], sg);
			}
		}
	}
	GIVE
";

/// Adds the rows listed to the histograms of a level's light children. A group
/// takes a few features, some of the pairs of siblings, and a stretch of the list.
/// Buffers: histograms; codes, the rows' stats, nodes and places, counts, tree,
/// features.
const FEW: &str = "
#define ROWS 4
	SHARED int h[PASS * SLOTS * 2];
	uint d = uint(@d), blocks = (d + uint(@wide) - 1) / uint(@wide), slots = uint(@slots);
	uint f = bid % blocks * uint(@wide), wide = d - f < uint(@wide) ? d - f : uint(@wide), rest = bid / blocks;
	// The first parent, and the rows.
	uint tiles = uint(@tiles), up = (1u << @level) / 2 + rest / tiles * PASS, codes[WIDE];
	int light = i5[(up + (tid < slots ? tid : 0)) * 3 + 1] & LIGHT;
	uint many = uint(i4[LISTED + @level]), tile = ((many + GROUP - 1) / GROUP + tiles - 1) / tiles * GROUP;
	uint first = rest % tiles * tile, to = first + tile < many ? first + tile : many;
	for (uint u = 0; u < WIDE; u++) {
		uint of = 2 * (f + (u < wide ? u : 0));
		codes[u] = i6[of] + 1 + i6[of + 1];
	}
	if (tid == 0) h[0] = 0;
	SYNC;
	if (first >= to) return;
	if (tid < slots && light != 0) adds(&h[0], 1 << tid);
	SYNC;
	uint right = uint(h[0]), next[ROWS];
	// The places of a turn's rows are under way while the turn before has its.
	for (uint q = 0; q < ROWS; q++) next[q] = uint(i3[first + tid + q * GROUP < to ? first + tid + q * GROUP : first]);
	SYNC;
	COUNTERS
	for (uint r = first + tid; r < to; r += ROWS * GROUP) {
		int nd[ROWS], s[ROWS], c[WIDE * ROWS];
		for (uint q = 0; q < ROWS; q++) {
			uint k = next[q], after = r + (ROWS + q) * GROUP, i = r + q * GROUP < to ? r + q * GROUP : first;
			next[q] = uint(i3[after < to ? after : first]);
			nd[q] = int(i2[i]); s[q] = i1[i];
			for (uint u = 0; u < WIDE; u++) c[WIDE * q + u] = int(i0[(f + (u < wide ? u : 0)) * uint(@room) + k]);
		}
		for (uint q = 0; q < ROWS; q++) {
			uint slot = (uint(nd[q]) >> 1) - up;
			int sh = (s[q] << 16) >> 16, sg = s[q] >> 16;
			if (r + q * GROUP >= to || slot >= slots) continue;
			for (uint u = 0; u < WIDE && u < wide; u++) {
				uint b = (slot * wide + u) * SLOTS * 2 + (((uint(c[WIDE * q + u]) << few[u]) & 255) | own[u]);
				adds(&h[b], sh);
				adds(&h[b + SLOTS], sg);
			}
		}
	}
	GIVE
";

/// Takes the heavy children's histograms as a difference, and finds the best split
/// of each node by each feature, or what each of its splits gains. A group takes a
/// histogram, and a thread a bin. Clears those of the next level. Buffers:
/// histograms, best, sums, gains; features, tree, scale.
const SCAN: &str = "
	SHARED int sum[SLOTS * 4];
	SHARED int part[GROUP * 2];
	int b = int(tid), f = int(bid) % @d, of = int(bid) / @d, node = (1 << @level) + of;
	bool in = b < @bins, holes = i0[2 * f + 1] != 0;
	int cuts = i0[2 * f], light = i1[(node >> 1) * 3 + 1] & LIGHT;
	float uh = i2[0], ug = i2[1];
	// The best gains of a level are side by side by feature and node; so are their
	// codes, `all` further on, and what goes left.
	int all = @d << @depth, at = ((@d + f) << @level) + of;
	GLOBAL int* best = &o1[at];
#if EVEN
	GLOBAL float* to = &o3[int(bid) * SLOTS * 2 + b];
#endif
	if (@level > 0 && i1[(node >> 1) * 3] < 0) {
		if (tid == 0) best[0] = int(ubits(-1.0f));
#if EVEN
		if (in) { to[0] = 0.0f; to[SLOTS] = 0.0f; }
#endif
		return;
	}
	GLOBAL int* h = &o0[(node * @d + f) * SLOTS * 2 + b];
	int ch = 0, cg = 0;
	if (in && (light != 0) == ((node & 1) != 0)) {
		ch = h[0]; cg = h[SLOTS];
	} else if (in) {
		const GLOBAL int* up = &o0[((node >> 1) * @d + f) * SLOTS * 2 + b];
		const GLOBAL int* by = &o0[((node ^ 1) * @d + f) * SLOTS * 2 + b];
		ch = up[0] - by[0]; cg = up[SLOTS] - by[SLOTS];
		h[0] = ch; h[SLOTS] = cg;
	}
	if (in && @level + 1 < @depth) {
		GLOBAL int* next = &o0[(2 * node * @d + f) * SLOTS * 2 + b];
		next[0] = 0; next[SLOTS] = 0;
		next[@d * SLOTS * 2] = 0; next[(2 * @d + 1) * SLOTS] = 0;
	}
	sum[b] = ch; sum[SLOTS + b] = cg;
	SYNC;
	run_(sum, tid, 2, 1, GROUP);
	float lambda = fbits(@lambda), alpha = fbits(@alpha), delta = fbits(@delta), least = fbits(@least);
	int th = sum[@bins - 1], tg = sum[SLOTS + @bins - 1];
	int mh = holes ? sum[cuts + 1] - sum[cuts] : 0, mg = holes ? sum[SLOTS + cuts + 1] - sum[SLOTS + cuts] : 0;
#if EVEN
	bool asks = true;
#else
	holes = mh != 0 || mg != 0;
	bool asks = ch != 0 || cg != 0;
#endif
	// With missing values the last bin is a split too: every value left.
	asks = asks && b < (holes ? cuts + 1 : cuts);
	float parent = score_(float(th) * uh, float(tg) * ug, lambda, alpha, delta), top = -1.0f;
	int code = 0;
	for (int m = 0; m < 2; m++) {
		int ah = sum[b] + (m ? mh : 0), ag = sum[SLOTS + b] + (m ? mg : 0);
		float hl = float(ah) * uh, hr = float(th - ah) * uh, gain = -1.0f;
		bool fine = asks && (m == 0 || holes) && hl > 0.0f && hr > 0.0f && hl >= least && hr >= least;
		if (fine) gain = score_(hl, float(ag) * ug, lambda, alpha, delta)
			+ score_(hr, float(tg - ag) * ug, lambda, alpha, delta) - parent;
#if EVEN
		if (in) to[m * SLOTS] = fine && gain > fbits(@gain) && gain < 3e38f ? gain : 0.0f;
#endif
		if (gain > top) { top = gain; code = 2 * b + m; }
	}
	part[tid] = int(ubits(top)); part[GROUP + tid] = code;
	SYNC;
	first_(part, tid, 1);
	if (tid != 0) return;
	if (@level == 0 && bid == 0) { o2[2] = th; o2[3] = tg; }
	code = part[GROUP];
	int lh = sum[code >> 1] + ((code & 1) != 0 ? mh : 0), lg = sum[SLOTS + (code >> 1)] + ((code & 1) != 0 ? mg : 0);
	best[0] = part[0]; best[all] = code | light_(lh, th);
	o1[2 * (all + at)] = lh; o1[2 * (all + at) + 1] = lg;
";

/// Adds up what each split by a feature gains the nodes of a level, and finds
/// the best, which goes to the first places, where no level has its own. Buffers:
/// best; gains.
const ASK: &str = "
	SHARED int part[GROUP * 2];
	int nodes = 1 << @level, f = int(bid), b = int(tid), code = 2 * SLOTS;
	float top = 0.0f;
	for (int m = 0; m < 2 && b < @bins; m++) {
		float sum = 0.0f;
		for (int nd = 0; nd < nodes; nd += 8) {
			float v[8];
			for (int q = 0; q < 8; q++) v[q] = i0[((((nd + q) & (nodes - 1)) * @d + f) * 2 + m) * SLOTS + b];
			for (int q = 0; q < 8; q++) sum += nd + q < nodes ? v[q] : 0.0f;
		}
		if (sum > top) { top = sum; code = m * SLOTS + b; }
	}
	part[tid] = int(ubits(top)); part[GROUP + tid] = code;
	SYNC;
	first_(part, tid, 1);
	if (tid == 0) {
		int c = part[GROUP] < 2 * SLOTS ? part[GROUP] : 0;
		o0[f] = part[0];
		o0[(@d << @depth) + f] = 2 * (c % SLOTS) + c / SLOTS;
	}
";

/// Splits a node of a level by the question that gains them the most
/// together. One that gains nothing passes: all its rows go left, to a node
/// that stands for it. Buffers: tree, sums; best, histograms, features, scale.
const AGREE: &str = "
	SHARED int part[GROUP * 4];
	int node = (1 << @level) + int(bid), b = int(tid), f = -1, up = @level > 0 ? o0[(node >> 1) * 3] : 0;
	int th = o1[2 * node], tg = o1[2 * node + 1];
	float uh = i3[0], ug = i3[1], top = 0.0f;
	for (int q = b; q < @d; q += GROUP) {
		float v = fbits(i0[q]);
		if (v > top) { top = v; f = q; }
	}
	part[tid] = int(ubits(top)); part[GROUP + tid] = f;
	SYNC;
	if (up < 0) return;
	first_(part, tid, 1);
	f = part[GROUP];
	SYNC;
	bool some = f >= 0;
	if (!some) f = 0;
	const GLOBAL int* h = &i1[(node * @d + f) * SLOTS * 2 + b];
	int code = i0[(@d << @depth) + f], cuts = i2[2 * f], bh = h[0], bg = h[SLOTS];
	bool left = some && (b <= (code >> 1) || ((code & 1) != 0 && b == cuts + 1));
	part[tid] = left ? bh : 0; part[GROUP + tid] = left ? bg : 0;
	SYNC;
	run_(part, tid, 2, 1, GROUP);
	if (tid != 0) return;
	int lh = part[GROUP - 1], lg = part[2 * GROUP - 1];
	if (!some || (th == 0 && tg == 0)) return;
	float lambda = fbits(@lambda), alpha = fbits(@alpha), delta = fbits(@delta), least = fbits(@least);
	float hl = float(lh) * uh, hr = float(th - lh) * uh, gain = -1.0f;
	if (hl > 0.0f && hr > 0.0f && hl >= least && hr >= least)
		gain = score_(hl, float(lg) * ug, lambda, alpha, delta)
			+ score_(hr, float(tg - lg) * ug, lambda, alpha, delta)
			- score_(float(th) * uh, float(tg) * ug, lambda, alpha, delta);
	if (!(gain > fbits(@gain) && gain < 3e38f)) {
		if (@level + 1 == @depth) return;
		code = 2 * SLOTS - 1; lh = th; lg = tg; gain = -1.0f;
	}
	split_(o0, o1, node, f, code | light_(lh, th), int(ubits(gain)), lh, lg);
";

/// Splits the root by the best of its features. Those of the levels below are
/// found where they are first used, as [`SPLITS`] says. Buffers: tree, sums; best.
const PICK: &str = "
	SHARED int part[GROUP * 2];
	int own = -1, all = @d << @depth;
	float top = fbits(@gain);
	for (int f = int(tid); f < @d; f += GROUP) {
		float v = fbits(i0[@d + f]);
		int code = i0[all + @d + f];
		if (v > top && v < 3e38f) { top = v; own = f << 10 | code; }
	}
	part[tid] = int(ubits(top)); part[GROUP + tid] = own;
	SYNC;
	first_(part, tid, 1);
	own = part[GROUP];
	if (tid != 0 || own < 0) return;
	const GLOBAL int* left = &i0[2 * (all + @d + (own >> 10))];
	split_(o0, o1, 1, own >> 10, own & 1023, part[0], left[0], left[1]);
";

/// Helpers of the looks at pairs, which are at the root's rows: a code's group,
/// from what `by_` gives for the number of codes; the rows of a sample of `all`, and
/// the place of the `i`th of these `many`, which has been picked if rows were
/// drawn; a statistic within bounds; a leaf's score, and the best score of the
/// groups' sums `v`, split or not.
const LOOK: &str = "#define NEVER -1e30f
DECL int by_(int n) { return (CELLS * (1 << 20) + n - 1) / n; }
DECL int cell_(int c, int by) { int v = (c * by) >> 20; return v < CELLS ? v : CELLS - 1; }
DECL uint sample_(uint all) {
	uint n = all / RUN * RUN;
	return n < SAMPLE ? n : SAMPLE;
}
DECL uint row_(const GLOBAL int* picked, uint i, uint many, uint all) {
	if (i >= many) i = 0;
#if DRAWS
	return uint(picked[i]);
#else
	uint runs = all / RUN, most = SAMPLE / RUN, k = i / RUN;
	if (runs <= most) return i;
	return (k * (runs / most) + k * (runs % most) / most) * RUN + i % RUN;
#endif
}
// And the statistic of that row, `r`: a picked one's is beside those before it.
DECL int stat_(const GLOBAL int* picked, const GLOBAL int* stats, uint i, uint many, uint r) {
#if DRAWS
	return picked[2 * SAMPLE + (i < many ? i : 0)];
#else
	return stats[r];
#endif
}
DECL int within_(int g, int most) { return g > most ? most : g < -most ? -most : g; }
DECL float part_(float h, float g, float lambda, float least) {
	return h < least || !(h > 0.0f) ? NEVER : g * g / (h + lambda);
}
DECL float best_(const THREAD int* v, float uh, float ug, float lambda, float least) {
	int th = 0, tg = 0, lh = 0, lg = 0;
	for (int b = 0; b < CELLS; b++) { th += v[2 * b]; tg += v[2 * b + 1]; }
	float top = part_(float(th) * uh, float(tg) * ug, lambda, least);
	for (int b = 0; b < CELLS - 1; b++) {
		lh += v[2 * b]; lg += v[2 * b + 1];
		float s = part_(float(lh) * uh, float(lg) * ug, lambda, least)
			+ part_(float(th - lh) * uh, float(tg - lg) * ug, lambda, least);
		if (s > top) top = s;
	}
	return top;
}
";

/// Adds up a part of a sample of the rows by the groups of two features, for every
/// two of a set of three: sums by all three at once, from which theirs follow, take
/// a third of the work. Buffers: sums, and the rows, their squared gradients,
/// Hessians and gradients; codes, statistics, counts, waits, lists, features, scale,
/// sets, and the sample if rows were drawn.
const PAIR: &str = "
	SHARED int h[CELLS * CELLS * CELLS * 2];
	int all = CELLS * CELLS * CELLS, set[3], f[3], by[3], wait = i3[1], turn = i3[3], rows = i2[0];
	uint slice = bid / uint(@sets), first = slice * HALF * GROUP + tid;
	float size = i6[8], ug = i6[1];
	for (int e = 0; e < 3; e++) set[e] = i7[int(bid) % @sets * 3 + e];
#if DRAWS
	uint many = uint(i2[PICKS] < 2 * SAMPLE ? i2[PICKS] : 2 * SAMPLE);
#else
	uint many = sample_(uint(rows));
#endif
	SYNC;
	if (wait != 0) return;
	const GLOBAL int* list = &i4[turn % @turns * @m];
	for (int e = 0; e < 3; e++) f[e] = list[set[e] < 0 ? 0 : set[e]];
	SYNC;
	for (int e = 0; e < 3; e++) by[e] = i5[2 * f[e]] + 1 + i5[2 * f[e] + 1];
	// The places of a turn's rows are under way while the turn before has its.
	uint next[HALF];
	for (uint q = 0; q < HALF; q++) next[q] = row_(i8, first + q * GROUP, many, uint(rows));
	for (uint i = tid; i < uint(all) * 2; i += GROUP) h[i] = 0;
	SYNC;
	for (int e = 0; e < 3; e++) by[e] = set[e] < 0 ? 0 : by_(by[e]);
	// A few huge gradients would drown the rest.
	float mean = size / float(rows) / ug;
	int most = 5.0f * mean < 32767.0f ? int(5.0f * mean) + 1 : 32767;
	// Whole numbers, whose sums are the same in any order.
	int own[4] = {0, 0, 0, 0};
	// Of a feature that is none all rows are in any group. Threads that run
	// together take different ones, to not wait for each other at a few sums.
	int spread = set[2] < 0 ? int(tid) % CELLS : 0;
	for (; first < many; first += SLICES * HALF * GROUP) {
		int s[HALF], c[3 * HALF];
		for (uint q = 0; q < HALF; q++) {
			uint r = next[q];
			next[q] = row_(i8, first + (SLICES * HALF + q) * GROUP, many, uint(rows));
			s[q] = stat_(i8, i1, first + q * GROUP, many, r);
			for (uint e = 0; e < 3; e++) c[3 * q + e] = int(i0[uint(f[e]) * uint(@room) + r]);
		}
		for (uint q = 0; q < HALF; q++) {
			int sh = (s[q] << 16) >> 16, sg = within_(s[q] >> 16, most), b = 0;
			for (int e = 0; e < 3; e++) b = b * CELLS + cell_(c[3 * q + e], by[e]);
			b += spread;
			// Neither `sh` nor `b` is ever below 0. Looking at both keeps a
			// row's loads together.
			if (first + q * GROUP >= many || sh < 0 || b < 0) continue;
			adds(&h[b], sh);
			adds(&h[all + b], sg);
			own[0]++; own[1] += (sg * sg + SQUARE / 2) / SQUARE; own[2] += sh; own[3] += sg;
		}
	}
	SYNC;
	int i = int(tid) / CELLS, j = int(tid) % CELLS;
	for (int e = 0; e < 3; e++) {
		// Every two but `e`, whose groups are `step` apart.
		int a = e == 0 ? set[1] : set[0], b = e == 2 ? set[1] : set[2];
		if (b < 0) continue;
		int from = e == 0 ? int(tid) : e == 1 ? i * CELLS * CELLS + j : int(tid) * CELLS;
		int step = e == 0 ? CELLS * CELLS : e == 1 ? CELLS : 1, sh = 0, sg = 0;
		for (int q = 0; q < CELLS; q++) {
			// Neighbours start at different ones, to not wait for each other.
			int at = from + (q + int(tid)) % CELLS * step;
			sh += h[at]; sg += h[all + at];
		}
		uint u = uint(a * (2 * @m - a - 1) / 2 + b - a - 1) * SLICES + slice;
		o0[u * 2 * GROUP + tid] = sh;
		o0[(u * 2 + 1) * GROUP + tid] = sg;
	}
	if (int(bid) % @sets != 0) return;
	SYNC;
	for (int q = 0; q < 4; q++) h[q * GROUP + int(tid)] = own[q];
	SYNC;
	run_(h, tid, 4, 1, GROUP);
	if (tid < 4) o1[slice * 4 + tid] = h[tid * GROUP + GROUP - 1];
";

/// Scores every cut of two features with the best split by the other that may
/// follow it on each side. A group takes the two, and a thread a group of each.
/// Clears what the next adds to. Buffers: by the feature cut first and the other,
/// side and cut, the score; the sums around the best cut; the pairs' sums,
/// waits, scale, the nodes' sums.
const LEAD: &str = "
	SHARED int sum[GROUP * 4];
	SHARED float part[GROUP * 4];
	// Before all else is asked for, as few rounds look.
	if (i1[1] != 0) return;
	const GLOBAL int* v = &i0[bid * SLICES * 2 * GROUP + tid];
	int a = 0, b = int(bid), sh = 0, sg = 0;
	float uh = i2[0], ug = i2[1], whole = float(i3[2]) * uh;
	for (int q = 0; q < SLICES; q++) { sh += v[2 * q * GROUP]; sg += v[(2 * q + 1) * GROUP]; }
	for (uint i = tid; i < CLOSE && b == 0; i += GROUP) o1[i] = 0;
	while (b >= @m - 1 - a) { b -= @m - 1 - a; a++; }
	b += a + 1;
	sum[tid] = sh; sum[GROUP + tid] = sg;
	SYNC;
	// The sums of the rows below a group of one, and below one of the other.
	run_(sum, tid, 2, 1, CELLS);
	run_(sum, tid, 2, CELLS, GROUP);
	float share = float(sum[GROUP - 1]) * uh / whole;
	float lambda = fbits(@lambda) * share, least = fbits(@least) * share;
	int i = int(tid) / CELLS, j = int(tid) % CELLS;
	for (int w = 0; w < 4; w++) {
		// The first of the two is cut after `i`, or the other after `j`: the
		// rows on this side of that, and which of them the next split has left.
		int row = i * CELLS + CELLS - 1, column = GROUP - CELLS + j;
		int on = w < 2 ? row : column, by = w < 2 ? column : row;
		int th = sum[on], tg = sum[GROUP + on], lh = sum[tid], lg = sum[GROUP + tid];
		if (w % 2 != 0) {
			th = sum[GROUP - 1] - th; tg = sum[2 * GROUP - 1] - tg;
			lh = sum[by] - lh; lg = sum[GROUP + by] - lg;
		}
		// Past the last cut there is no split.
		part[w * GROUP + int(tid)] = (w < 2 ? j : i) == CELLS - 1
			? part_(float(th) * uh, float(tg) * ug, lambda, least)
			: part_(float(lh) * uh, float(lg) * ug, lambda, least)
				+ part_(float(th - lh) * uh, float(tg - lg) * ug, lambda, least);
	}
	SYNC;
	if (tid >= 4 * CELLS) return;
	float top = 2.0f * NEVER;
	for (int q = 0; q < CELLS; q++) {
		int e = (q + j) % CELLS;
		top = most_(top, part[i * GROUP + (i < 2 ? j * CELLS + e : e * CELLS + j)]);
	}
	o0[((i < 2 ? a : b) * @m + (i < 2 ? b : a)) * 2 * CELLS + int(tid) % (2 * CELLS)] = top;
";

/// Finds the cut that does best with the splits after it. If it is clearly
/// better than the split that does best alone, adds up the sample's rows by the
/// bins around it. Buffers: the sums; the cut's feature and group, those that
/// follow, how much better it is, and the sample's share; tree, sums, waits, the
/// cuts' scores, the sample's sums, lists, codes, statistics, counts, features,
/// scale, and the sample if rows were drawn.
const SPOT: &str = "
	SHARED int h[CLOSE];
	SHARED int part[GROUP * 2];
	SHARED float alone[CELLS];
	SHARED int then[2];
	int f = i0[3], seen[4] = {0, 0, 0, 0}, wait = i2[1], turn = i2[3], rows = i8[0];
	float uh = i10[0], ug = i10[1], size = i10[8], whole = float(i1[2]) * uh;
#if DRAWS
	uint many = uint(i8[PICKS] < 2 * SAMPLE ? i8[PICKS] : 2 * SAMPLE);
#else
	uint many = sample_(uint(rows));
#endif
	for (int q = 0; q < SLICES * 4; q++) seen[q % 4] += i4[q];
	if (tid < CELLS) alone[tid] = 2.0f * NEVER;
	if (tid < 2) then[tid] = 0;
	SYNC;
	if (wait != 0) return;
	const GLOBAL int* list = &i5[turn % @turns * @m];
	float best = 2.0f * NEVER;
	int lead = -1, own[2] = {0, 0};
	for (int k = int(tid); k < @m * CELLS; k += GROUP) {
		int u = k / CELLS, cut = k % CELLS, first = list[u], to[2] = {0, 0};
		float top[2] = {2.0f * NEVER, 2.0f * NEVER};
		const GLOBAL float* v = &i3[u * @m * 2 * CELLS + cut];
		for (int g = 0; g < @m; g += HALF) {
			float s[RUN];
			for (int q = 0; q < RUN; q++) s[q] = v[(2 * (g + q / 2 < @m ? g + q / 2 : g) + q % 2) * CELLS];
			for (int q = 0; q < RUN; q++) {
				int by = g + q / 2;
				float one = by < @m && by != u ? s[q] : 2.0f * NEVER;
				if (one > top[q % 2]) { top[q % 2] = one; to[q % 2] = by; }
			}
		}
		float s = top[0] + top[1];
		if (cut == CELLS - 1) continue;
		if (first == f) alone[cut] = s;
		else if (s > best) { best = s; lead = k; own[0] = to[0]; own[1] = to[1]; }
	}
	part[tid] = int(ubits(best)); part[GROUP + tid] = lead;
	SYNC;
	first_(part, tid, 1);
	best = fbits(part[0]); lead = part[GROUP];
	if (lead >= 0 && lead % GROUP == int(tid)) { then[0] = own[0]; then[1] = own[1]; }
	SYNC;
	float old = 2.0f * NEVER;
	for (int q = 0; q < CELLS - 1; q++) old = most_(old, alone[q]);
	// By more than chance gives the best of so many pairs.
	float hh = float(seen[2]) * uh, g = float(seen[3]) * ug, share = hh / whole;
	float chance = float(seen[1]) * float(SQUARE) * ug * ug / hh, base = g * g / (hh + fbits(@lambda) * share);
	bool on = f >= 0 && seen[0] >= 4096 && lead >= 0 && old > NEVER && best - old > 10.0f * chance
		&& best - base > 1.03f * (old - base);
	// The feature cut, and those that follow.
	int all[3], codes[3];
	for (int e = 0; e < 3; e++) all[e] = list[e > 0 ? then[e - 1] : lead < 0 ? 0 : lead / CELLS];
	SYNC;
	if (bid == 0 && tid == 0) {
		o1[0] = on ? all[0] : -1; o1[1] = lead % CELLS;
		o1[2] = on ? all[1] : 0; o1[3] = on ? all[2] : 0;
		o1[4] = int(ubits(best - old)); o1[5] = int(ubits(share));
	}
	if (!on) return;
	for (int e = 0; e < 3; e++) codes[e] = i9[2 * all[e]] + 1 + i9[2 * all[e] + 1];
	uint first = bid * HALF * GROUP + tid, next[HALF];
	for (uint q = 0; q < HALF; q++) next[q] = row_(i11, first + q * GROUP, many, uint(rows));
	for (uint i = tid; i < CLOSE; i += GROUP) h[i] = 0;
	SYNC;
	float mean = size / float(rows) / ug;
	int most = 5.0f * mean < 32767.0f ? int(5.0f * mean) + 1 : 32767;
	// The bins of the groups on both sides of the cut, one by one; those
	// before and after together.
	int low = (lead % CELLS * codes[0] + CELLS - 1) / CELLS, ns[2];
	for (int e = 0; e < 2; e++) ns[e] = by_(codes[1 + e]);
	for (; first < many; first += SPOTS * HALF * GROUP) {
		int s[HALF], c[3 * HALF];
		for (uint q = 0; q < HALF; q++) {
			uint r = next[q];
			next[q] = row_(i11, first + (SPOTS * HALF + q) * GROUP, many, uint(rows));
			s[q] = stat_(i11, i7, first + q * GROUP, many, r);
			for (uint e = 0; e < 3; e++) c[3 * q + e] = int(i6[uint(all[e]) * uint(@room) + r]);
		}
		for (uint q = 0; q < HALF; q++) {
			int sh = (s[q] << 16) >> 16, sg = within_(s[q] >> 16, most), a = c[3 * q] - low + 1, b[2];
			a = a < 0 ? 0 : a < NEAR ? a : NEAR - 1;
			for (int e = 0; e < 2; e++) b[e] = (e * NEAR + a) * CELLS + cell_(c[3 * q + 1 + uint(e)], ns[e]);
			// The last three are never so, as in `PAIR`.
			if (first + q * GROUP >= many || sh < 0 || b[0] < 0 || b[1] < 0) continue;
			for (int e = 0; e < 2; e++) {
				adds(&h[b[e]], sh);
				adds(&h[CLOSE / 2 + b[e]], sg);
			}
		}
	}
	SYNC;
	for (uint i = tid; i < CLOSE; i += GROUP) if (h[i] != 0) ADDG(&o0[i], h[i]);
";

/// Gives the root the split that does best with those after it, at the bin that
/// does best. Buffers: tree, sums, waits; the sums around the cut, the cut,
/// features, scale, histograms.
const REFINE: &str = "
	SHARED int h[CLOSE];
	SHARED int part[GROUP * 4];
	SHARED float top[GROUP];
	int wait = o2[1], f = i1[0], cut = i1[1], th = o1[2], tg = o1[3];
	float uh = i3[0], ug = i3[1], better = fbits(i1[4]), share = fbits(i1[5]);
	float lambda = fbits(@lambda) * share, least = fbits(@least) * share;
	bring_<int, CLOSE>(h, i0, tid);
	SYNC;
	if (wait != 0 || f < 0) return;
	const GLOBAL int* bins = &i4[(@d + f) * SLOTS * 2 + int(tid)];
	int n = i2[2 * f] + 1 + i2[2 * f + 1], low = (cut * n + CELLS - 1) / CELLS, bh = bins[0], bg = bins[SLOTS];
	// The sums of the rows up to each bin.
	for (uint a = 0, own = 0; a < NEAR && tid < 4 * CELLS; a++) {
		uint at = (tid / CELLS * NEAR + a) * CELLS + tid % CELLS;
		own += uint(h[at]);
		h[at] = int(own);
	}
	SYNC;
	// The best that may follow by each of the two, on each side of the bin.
	int a = int(tid) / 4, e = int(tid) / 2 % 2;
	top[tid] = NEVER;
	if (a < NEAR - 1) {
		int v[CELLS * 2];
		for (int q = 0; q < CELLS * 2; q++) {
			int at = (q % 2 * 2 + e) * NEAR * CELLS + q / 2, up = h[at + a * CELLS];
			v[q] = tid % 2 == 0 ? up : h[at + (NEAR - 1) * CELLS] - up;
		}
		top[tid] = best_(v, uh, ug, lambda, least);
	}
	SYNC;
	int bin = low - 1 + int(tid);
	float s = NEVER;
	if (tid < NEAR - 1 && bin >= 0 && bin < n - 1)
		s = most_(most_(NEVER, top[4 * tid]), top[4 * tid + 2]) + most_(most_(NEVER, top[4 * tid + 1]), top[4 * tid + 3]);
	bool some = s > NEVER;
	part[tid] = int(ubits(some ? s : NEVER)); part[GROUP + tid] = some ? bin : -1;
	SYNC;
	first_(part, tid, 1);
	bin = part[GROUP];
	SYNC;
	if (bin < 0) return;
	part[tid] = int(tid) <= bin ? bh : 0; part[GROUP + tid] = int(tid) <= bin ? bg : 0;
	SYNC;
	run_(part, tid, 2, 1, GROUP);
	if (tid != 0) return;
	int lh = part[GROUP - 1], lg = part[2 * GROUP - 1];
	float hl = float(lh) * uh, hr = float(th - lh) * uh, min_ = fbits(@least);
	if (!(hl > 0.0f && hr > 0.0f && hl >= min_ && hr >= min_)) return;
	float la = fbits(@lambda), al = fbits(@alpha), de = fbits(@delta);
	// Alone it may gain nothing; the feature counts for what it adds.
	float own = score_(hl, float(lg) * ug, la, al, de) + score_(hr, float(tg - lg) * ug, la, al, de)
		- score_(float(th) * uh, float(tg) * ug, la, al, de);
	split_(o0, o1, 1, f, 2 * bin | light_(lh, th), int(ubits(most_(own, better / share))), lh, lg);
	o2[2] = 1;
";

/// Brings the tree near, for the kernels that have tree and sums as their second
/// and third outputs, and codes, best and features as their first inputs: of each
/// node its feature, or less than 0. The best splits of the nodes of a level but the
/// first are found here too, unless they were found together: each group finds them
/// by itself, for that takes less time than a launch, and the first writes them
/// down. What `SIDES` needs is under way then, while a kernel asks for more.
const SPLITS: &str = "
	SHARED int split[HEAP * 2];
	SHARED int most[GROUP * 2];
	int nodes = 1 << @level, of = int(tid) & (nodes - 1), own = -1, all_ = @d << @depth;
	bool finds = !EVEN && @level > 0, mine = finds && int(tid) >= nodes && int(tid) < 2 * nodes;
	int feature = o1[tid * 3], code = o1[tid * 3 + 1];
	// A thread looks at the best splits of a node by every `GROUP / nodes`th
	// feature, which are side by side for all threads.
	float top = fbits(@gain);
	for (int q = int(tid); finds && q < @d * nodes; q += GROUP) {
		float v = fbits(i1[@d * nodes + q]);
		int with_ = i1[all_ + @d * nodes + q];
		if (v > top && v < 3e38f) { top = v; own = q >> @level << 10 | with_; }
	}
	most[tid] = int(ubits(top)); most[GROUP + tid] = own;
	SYNC;
	if (finds) first_(most, tid, uint(nodes));
	if (mine) {
		own = most[GROUP + of];
		feature = own < 0 ? -1 : own >> 10; code = own & 1023;
		if (bid == 0 && own >= 0) {
			const GLOBAL int* left = &i1[2 * (all_ + (@d + feature) * nodes + of)];
			split_(o1, o2, int(tid), feature, code, most[of], left[0], left[1]);
		}
	}
	split[tid] = feature;
	SYNC;
	int last = i2[feature < 0 ? 0 : 2 * feature];
";

/// The rest of it: of each node that splits the last code that goes left and the
/// last that goes right, for the missing one, which is the last, may go left; and
/// above them whether the right child is the light one.
const SIDES: &str = "
	split[HEAP + tid] = ((code >> 1) & 255) | ((code & 1) != 0 ? last : 255) << 8 | (code / LIGHT) << 16;
	SYNC;
";

/// Which child of a split a row of code `c` goes to.
const SIDE: &str =
    "DECL int side_(int c, int split) { return c > (split & 255) && c <= ((split >> 8) & 255) ? 1 : 0; }
";

/// Moves the rows down a level, and lists those of the light children, whose
/// histograms come next: a group's rows in order, for what is near each other is
/// read together. Buffers: nodes, tree, sums, counts, and of the rows listed the
/// places, stats and nodes; codes, best, features, stats. Nodes are read and
/// written four to a word.
const STEP: &str = "
	SHARED int part[GROUP * 8];
	SHARED int listed[SPAN];
	SHARED int base[1];
	uint room = uint(@room), start = bid * SPAN, first = start + tid * 4, nd[4];
	int many = o3[0] < @room ? o3[0] : @room, c[RUN], light[4], ns[4], all = 0;
	// All rows start at the root.
	for (uint t = 0; t < 4; t++)
		nd[t] = @level > 0 && first + t * 4 * GROUP < room ? uint(o0[first / 4 + t * GROUP]) : 0x01010101u;
	SPLITS
	// Places past the last row have number 0, which is none. Those at a leaf stay.
	for (uint t = 0; t < 4; t++) {
		int left = many - int(first + t * 4 * GROUP);
		if (left < 4) nd[t] = left < 1 ? 0u : nd[t] & ((1u << (8 * left)) - 1);
	}
	for (uint q = 0; q < RUN; q++) {
		int f = split[(nd[q / 4] >> (q % 4 * 8)) & 255];
		c[q] = f < 0 ? -1 : int(i0[uint(f) * room + first + q / 4 * 4 * GROUP + q % 4]);
	}
	SIDES
	for (uint t = 0; t < 4; t++) {
		uint to = nd[t];
		light[t] = 0; ns[t] = 0;
		for (uint e = 0; e < 4; e++) {
			uint p = (nd[t] >> (8 * e)) & 255;
			int two = split[HEAP + p], right = side_(c[4 * t + e], two);
			if (c[4 * t + e] < 0) continue;
			to += (p + uint(right)) << (8 * e);
			if (right == two >> 16) { light[t] |= 1 << e; ns[t]++; }
		}
		if (to != (@level > 0 ? nd[t] : 0u)) o0[first / 4 + t * GROUP] = int(to);
		nd[t] = to; part[t * GROUP + tid] = ns[t];
	}
	if (@level + 1 == @depth) return;
	SYNC;
	run_(part, tid, 4, 1, GROUP);
	for (uint t = 0; t < 4; t++) {
		int k = all + part[t * GROUP + tid] - ns[t];
		for (uint e = 0; e < 4; e++)
			if (((light[t] >> e) & 1) != 0) listed[k++] = int(((nd[t] >> (8 * e)) & 255) << 12 | ((tid + t * GROUP) * 4 + e));
		all += part[t * GROUP + GROUP - 1];
	}
	if (tid == 0) base[0] = ADDG(&o3[LISTED + 1 + @level], all);
	SYNC;
	for (int k = int(tid); k < all; k += GROUP) {
		uint r = start + uint(listed[k] & 4095), to = uint(base[0] + k);
		o4[to] = int(r); o5[to] = i3[r]; o6[to] = uchar(listed[k] >> 12);
	}
";

/// Finds every row's leaf, and adds its statistics to the leaf's. Buffers:
/// places, tree, sums, whole and after it the next rows; codes, best, features, g,
/// h, scale. A group takes the next rows whenever it is free, as in [`DRAW`].
const PLACE: &str = "
	SHARED int part[HEAP * 2];
	SHARED int turn_[1];
	float uh = i5[5], ug = i5[6];
	SPLITS
	SIDES
	uint n = uint(@n), stride = uint(@stride);
	for (bool more = true; more;) {
		part[tid] = 0; part[HEAP + tid] = 0;
		SYNC;
		// As many rows as the integers hold.
		for (uint turn = 0; turn < RUN; turn += HALF) {
			if (tid == 0) turn_[0] = ADDG(&o3[4 * HEAP], 1);
			SYNC;
			uint first = uint(turn_[0]) * HALF * GROUP, r[HALF];
			if (first >= n) { more = false; break; }
			first += tid;
			int nd[HALF];
			// Past the last row, that row's.
			for (uint q = 0; q < HALF; q++) { r[q] = first + q * GROUP < n ? first + q * GROUP : n - 1; nd[q] = 1; }
			for (int l = 0; l < @depth; l++) {
				int f[HALF], c[HALF];
				for (uint q = 0; q < HALF; q++) {
					f[q] = split[nd[q]];
					c[q] = int(i0[uint(f[q] < 0 ? 0 : f[q]) * stride + r[q]]);
				}
				SYNC;
				for (uint q = 0; q < HALF; q++) if (f[q] >= 0) nd[q] = 2 * nd[q] + side_(c[q], split[HEAP + nd[q]]);
			}
			float g[HALF], h[HALF];
			for (uint q = 0; q < HALF; q++) { g[q] = i3[r[q]]; h[q] = HESS(i4[r[q]]); }
			for (uint q = 0; q < HALF; q++) {
				if (first + q * GROUP >= n) break;
				o0[r[q]] = uchar(nd[q]);
				float xg = g[q] / ug;
				adds(&part[nd[q]], int(h[q] / uh + 0.5f));
				adds(&part[HEAP + nd[q]], int(xg < 0.0f ? xg - 0.5f : xg + 0.5f));
			}
		}
		SYNC;
		for (uint q = 0; q < 2; q++) {
			int v = part[q * HEAP + tid];
			if (v == 0) continue;
			ADDG(&o3[4 * tid + 2 * q], v & 0xffff);
			ADDG(&o3[4 * tid + 2 * q + 1], v >> 16);
		}
	}
";

/// The leaves' values, which the scores get unless `adds` is 0, and the tree
/// for the CPU; and, if there were looks, whether they changed the tree, and so
/// when to look again. Buffers: values, log, waits; tree, sums, whole, scale.
const LEAF: &str = "
	int f = i0[tid * 3], code = i0[tid * 3 + 1], gain = i0[tid * 3 + 2];
	int next = 2 * o2[0], wait = o2[1], found = o2[2], turn = o2[3];
	bool fine = i3[7] == 0.0f;
#if DRAWS
	// What the lower halves have above theirs goes to the upper, so that it does
	// not matter which groups had which rows.
	uint lh = uint(i2[tid * 4]), lg = uint(i2[tid * 4 + 2]);
	int hh = i2[tid * 4 + 1] + int(lh >> 16), hg = i2[tid * 4 + 3] + int(lg >> 16);
	float h = (float(hh) * 65536.0f + float(lh & 0xffff)) * i3[5];
	float g = (float(hg) * 65536.0f + float(lg & 0xffff)) * i3[6];
#else
	float h = float(i1[tid * 2]) * i3[0], g = float(i1[tid * 2 + 1]) * i3[1];
#endif
	SYNC;
	float v = f == -1 ? weight_(h, g, fbits(@lambda), fbits(@alpha), fbits(@cap)) * fbits(@eta) : 0.0f;
	o0[tid] = @adds != 0 ? v : 0.0f;
	GLOBAL int* to = &o1[((uint(@done) + tree_) * HEAP + tid) * 4];
	// Number 0 is no node: it tells whether the integers were too coarse.
	to[0] = tid == 0 ? (fine ? 0 : 1) : f;
	to[1] = f >= 0 ? code & (LIGHT - 1) : 0;
	to[2] = f >= 0 ? gain : 0;
	to[3] = int(ubits(v));
	if (tid != 0 || @looked == 0) return;
	if (wait > 0) { o2[1] = wait - 1; return; }
	next = found != 0 ? 0 : next < 1 ? 1 : next > 8 ? 8 : next;
	o2[0] = next; o2[1] = next; o2[2] = 0; o2[3] = turn + 1;
";

/// What `LOSS` stands for: `g` and `h` from the score `f` and target `y`,
/// or from a score's exponential `f` and the outputs' sum `all`.
fn loss(grad: Grad) -> String {
    match grad {
        Grad::Squared => "g = f - y; h = 1.0f;".into(),
        Grad::Logistic(w) => format!(
            "float e = exp(f < 0.0f ? f : -f), far = 1.0f / (1.0f + e), near = e * far;
			float w = y > 0.5f ? {w:?}f : 1.0f;
			h = w * most_(far * near, 1e-16f);
			g = y > 0.5f ? -w * (f < 0.0f ? far : near) : (f < 0.0f ? near : far);"
        ),
        Grad::Softmax => "float p = f / all;
			h = most_(p * (1.0f - p), 1e-16f);
			g = p - (int(y) == c ? 1.0f : 0.0f);"
            .into(),
        Grad::Poisson => "h = most_(exp(f), 1e-16f); g = h - y;".into(),
        Grad::Gamma => "h = most_(y * exp(-f), 1e-16f); g = 1.0f - h;".into(),
        Grad::Tweedie(p) => format!(
            "float a = y * exp((1.0f - {p:?}f) * f), b = exp((2.0f - {p:?}f) * f);
			g = b - a; h = most_((2.0f - {p:?}f) * b - (1.0f - {p:?}f) * a, 1e-16f);"
        ),
    }
}

/// A buffer of a kernel: what it holds, and whether each tree has its own part.
#[derive(Clone, Copy)]
struct Buf(Ty, bool);

/// The buffers that all trees share, and those of which each has a part.
const F: Buf = Buf(Ty::F, false);
const I: Buf = Buf(Ty::I, false);
const B: Buf = Buf(Ty::Byte, false);
const OWN: [Buf; 3] = [Buf(Ty::F, true), Buf(Ty::I, true), Buf(Ty::Byte, true)];

/// What a kernel is made of.
struct Text<'a> {
    outs: &'a [Buf],
    ins: &'a [Buf],
    /// The parameters' names, which `@` marks in the body.
    params: &'a [&'a str],
    body: &'a str,
}

impl Text<'_> {
    /// What a body begins with. A group works for one of several trees, and what
    /// follows is as if there were no other: the buffers begin with that tree's
    /// parts, and the groups are numbered from its first on. [`Forge::run`] gives
    /// the parameters for that, which come last.
    fn parts(&self, d: Dialect) -> String {
        let p = |i: usize| format!("uint({})", d.param(self.params.len() + i));
        let mut s = format!("\tuint tree_ = bid / {0};\n\tbid -= tree_ * {0};\n", p(0));
        let names = (self.outs.iter().enumerate().map(|(i, b)| ("o", i, b)))
            .chain(self.ins.iter().enumerate().map(|(i, b)| ("i", i, b)));
        for (at, (what, i, &Buf(ty, own))) in names.enumerate() {
            if own {
                // Parts are measured in words.
                let four = if ty == Ty::Byte { " * 4" } else { "" };
                let (from, each) = (p(1 + 2 * at), p(2 + 2 * at));
                s.push_str(&format!(
                    "\t{what}{i} += ({from} + tree_ * {each}){four};\n"
                ));
            }
        }
        s
    }

    /// The source, with these constants beyond those of every kernel, and
    /// these helpers. `flat` says that every Hessian is 1, and `several` that a
    /// round has more than one tree.
    fn source(
        &self,
        d: Dialect,
        [flat, several]: [bool; 2],
        consts: &str,
        helpers: &[&str],
    ) -> String {
        let metal = d.lang == Lang::Metal;
        // Where the variables that pointers point to are, and a wait.
        let [local, own] = if metal {
            ["threadgroup ", "thread "]
        } else {
            [""; 2]
        };
        let near = |s: &str| {
            (s.replace("LOCAL ", local).replace("THREAD ", own))
                .replace("GLOBAL", d.global())
                .replace("SYNC", d.sync())
        };
        let mut body = self.body.to_string();
        for (name, text) in [
            ("SPLITS\n", SPLITS),
            ("SIDES\n", SIDES),
            ("ROUND\n", ROUND),
            ("COUNTERS\n", COUNTERS),
            ("GIVE\n", GIVE),
        ] {
            body = body.replace(name, text);
        }
        body = near(&body).replace("SHARED", d.shared());
        // Longer names first, for one may begin another.
        let mut names: Vec<_> = self.params.iter().enumerate().collect();
        names.sort_by_key(|(_, n)| std::cmp::Reverse(n.len()));
        for (i, n) in names {
            body = body.replace(&format!("@{n}"), &d.param(i));
        }
        let consts = format!(
            "#define GROUP {GROUP}\n#define HEAP {HEAP}\n#define SLOTS {SLOTS}\n\
             #define RUN {RUN}\n#define HALF (RUN / 2)\n#define SPAN {SPAN}\n#define LIGHT {LIGHT}\n\
             #define FLAT {}\n#define HESS(h) {}\n{consts}",
            u8::from(flat),
            if flat { "1.0f" } else { "(h)" },
        );
        let add = if metal { TREE_METAL } else { TREE_CUDA };
        let helpers: Vec<String> = helpers.iter().map(|h| near(h)).collect();
        let together = near(TOGETHER);
        let mut all = vec![consts.as_str(), add, together.as_str()];
        all.extend(helpers.iter().map(String::as_str));
        let types = |all: &[Buf]| all.iter().map(|b| b.0).collect::<Vec<_>>();
        let mut params = self.params.len() + 1;
        if several {
            params += 2 * (self.outs.len() + self.ins.len());
            body.insert_str(0, &self.parts(d));
        } else {
            body.insert_str(0, "\tconst uint tree_ = 0;\n");
        }
        d.source(&all, &types(self.outs), &types(self.ins), params, &body)
    }
}

fn source(d: Dialect, plan: &Plan, t: &Text<'_>) -> String {
    let consts = format!(
        "#define PASS {PASS}\n#define WIDE {WIDE}\n#define CELLS {CELLS}\n#define SAMPLE {SAMPLE}\n\
         #define SQUARE 32768\n#define SLICES {SLICES}\n#define SPOTS {SPOTS}\n#define NEAR {NEAR}\n\
         #define CLOSE {CLOSE}\n#define COUNTS {COUNTS}\n#define PICKS {PICKS}\n#define LISTED {LISTED}\n\
         #define TURN {TURN}\n#define APART {APART}u\n#define OUTPUTS {}\n#define AHEAD {}\n\
         #define SOFT {}\n#define DRAWS {}\n#define EVEN {}\n",
        plan.outputs,
        // The rows whose scores of all outputs a thread holds.
        (RUN / plan.outputs.next_power_of_two()).clamp(1, RUN / 2),
        u8::from(plan.grad == Grad::Softmax),
        u8::from(plan.draw.is_some()),
        u8::from(plan.even),
    );
    let body = &(t.body).replace("{ LOSS }", &format!("{{ {} }}", loss(plan.grad)));
    let kind = [plan.grad.flat(), plan.outputs > 1];
    Text { body, ..*t }.source(d, kind, &consts, &[HELP, SIDE, LOOK])
}

/// A parameter's or an extent's number, which [`Plan::fits`] keeps small.
fn int(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

fn bits(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

/// Kernels, what they are for, and their device.
type Kept = (Arc<dyn Driver>, (Grad, usize, [bool; 2]), Arc<Kernels>);

/// The kernels compiled so far, which live as long as the program.
static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

impl Kernels {
    fn kept(dev: &Arc<dyn Driver>, plan: &Plan) -> Result<Arc<Self>> {
        let what = (plan.grad, plan.outputs, [plan.draw.is_some(), plan.even]);
        let mut all = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(k) = (all.iter()).find(|k| Arc::ptr_eq(&k.0, dev) && k.1 == what) {
            return Ok(Arc::clone(&k.2));
        }
        let k = Arc::new(Self::new(&**dev, plan)?);
        all.push((Arc::clone(dev), what, Arc::clone(&k)));
        Ok(k)
    }

    fn new(dev: &dyn Driver, plan: &Plan) -> Result<Self> {
        let make = |outs: &[Buf], ins: &[Buf], params: &[&str], body: &str| {
            let t = Text {
                outs,
                ins,
                params,
                body,
            };
            dev.compile(&source(dev.dialect(), plan, &t))
        };
        let crit = [
            "level", "d", "bins", "depth", "lambda", "alpha", "delta", "least", "gain",
        ];
        let (draws, even) = (plan.draw.is_some(), plan.even);
        // In small letters what each tree has for itself, as the codes of the
        // rows drawn for it, which are read by bytes or by words.
        let [f, i, b] = OWN;
        let (codes, four) = if draws { (b, i) } else { (B, I) };
        // What only trees of one kind need.
        let only = |on: bool, outs: &[Buf], ins: &[Buf], params: &[&str], body: &str| {
            if on {
                make(outs, ins, params, body)
            } else {
                Ok(0)
            }
        };
        Ok(Self {
            grad: make(&[F, F, F, F], &[F, B, F], &["n", "stride"], GRAD)?,
            rate: make(
                &[f, i, i, i, i, i],
                &[f, f, f],
                &["groups", "n", "want", "room", "d"],
                RATE,
            )?,
            draw: if draws {
                let p = ["n", "stride", "seed", "room", "share", "d"];
                make(&[b, i, i, i], &[f, f, f, B], &p, DRAW)?
            } else {
                make(&[i], &[f, f, f], &["n", "seed"], TAKE)?
            },
            hist: make(
                &[i],
                &[four, i, i, I],
                &["d", "wide", "tiles", "room"],
                HIST,
            )?,
            few: make(
                &[i],
                &[codes, i, b, i, i, i, I],
                &["d", "wide", "tiles", "slots", "level", "room"],
                FEW,
            )?,
            scan: if even {
                make(&[i, i, i, f], &[I, i, f], &crit, SCAN)?
            } else {
                make(&[i, i, i], &[I, i, f], &crit[..8], SCAN)?
            },
            ask: only(even, &[i], &[f], &crit[..4], ASK)?,
            pick: if even {
                make(&[i, i], &[i, i, I, f], &crit, AGREE)?
            } else {
                make(&[i, i], &[i], &["d", "depth", "gain"], PICK)?
            },
            step: make(
                &[i, i, i, i, i, i, b],
                &[codes, i, I, i],
                &["room", "level", "d", "depth", "gain"],
                STEP,
            )?,
            place: only(
                draws,
                &[b, i, i, i],
                &[B, i, I, f, f, f],
                &["n", "stride", "level", "d", "depth", "gain"],
                PLACE,
            )?,
            leaf: make(
                &[f, I, i],
                &[i, i, i, f],
                &["done", "lambda", "alpha", "cap", "eta", "adds", "looked"],
                LEAF,
            )?,
            pair: only(
                !even,
                &[i, i],
                &[codes, i, i, i, I, I, f, I, i],
                &["m", "turns", "room", "sets"],
                PAIR,
            )?,
            lead: only(
                !even,
                &[f, i],
                &[i, i, f, i],
                &["m", "lambda", "least"],
                LEAD,
            )?,
            spot: only(
                !even,
                &[i, i],
                &[i, i, i, f, i, I, codes, i, i, I, f, i],
                &["m", "turns", "room", "lambda"],
                SPOT,
            )?,
            refine: only(
                !even,
                &[i, i, i],
                &[i, i, I, f, i],
                &["d", "lambda", "alpha", "delta", "least"],
                REFINE,
            )?,
        })
    }
}

/// The words of a mask of bytes.
fn words(bytes: usize) -> usize {
    bytes.div_ceil(4)
}

impl Forge {
    /// Brings a table to a device. `codes` are by column, `cuts` has each
    /// feature's number of cuts and whether values are missing, whose code
    /// is one past the last bin. `start` has the rows' scores so far, output by
    /// output.
    pub fn new(
        device: Device,
        plan: &Plan,
        codes: &[u8],
        cuts: &[(usize, bool)],
        y: &[f32],
        start: &[f32],
    ) -> Result<Self> {
        Self::over(&opened(device)?, plan, codes, cuts, y, start)
    }

    pub(super) fn over(
        dev: &Arc<dyn Driver>,
        plan: &Plan,
        codes: &[u8],
        cuts: &[(usize, bool)],
        y: &[f32],
        start: &[f32],
    ) -> Result<Self> {
        let (n, d, k) = (plan.rows, plan.features, plan.outputs);
        let bare = codes.is_empty() && start.is_empty();
        if !plan.fits()
            || !bare && (codes.len() != n * d || start.len() != n * k)
            || cuts.len() != d
            || y.len() != n
            || plan.order.iter().any(|&f| f >= d)
        {
            return Err(StatError::InvalidParameter("a table of another shape"));
        }
        let (stride, room, lot) = (plan.stride(), plan.room(), plan.lot());
        let nodes = 1 << plan.depth;
        let new = |words: usize| Mem::new(dev, words);
        // Of what each output's tree has, and each of those that grow together.
        let every = |words: usize| Parts::new(dev, k, words);
        let each = |words: usize| Parts::new(dev, lot, words);
        // The words that hold bytes, with zeros past each column's rows.
        let mut all = new(words(stride * d))?;
        if bare {
            // `sort` writes them.
        } else if stride == n {
            all.write(codes)?;
        } else {
            let mut padded: Vec<u8> = Vec::new();
            padded
                .try_reserve_exact(stride * d)
                .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
            for c in codes.chunks_exact(n) {
                padded.extend_from_slice(c);
                padded.resize(padded.len().next_multiple_of(stride), 0);
            }
            all.write(&padded)?;
        }
        let ints = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|v| v.to_ne_bytes()).collect() };
        let mut feats = new(2 * d)?;
        let table: Vec<i32> = (cuts.iter())
            .flat_map(|&(c, m)| [int(c), i32::from(m)])
            .collect();
        feats.write(&ints(&table))?;
        let mut targets = new(stride)?;
        targets.host_mut(n)?.copy_from_slice(y);
        let mut score = every(stride)?;
        if !bare {
            let all_scores = score.mem.host_mut(stride * k)?;
            for (s, from) in all_scores.chunks_mut(stride).zip(start.chunks(n)) {
                let (s, rest) = s.split_at_mut(n);
                s.copy_from_slice(from);
                rest.fill(0.0);
            }
        }
        // No tree yet: every row at a leaf worth nothing.
        let mut place = every(words(stride))?;
        place.mem.host_mut(words(stride) * k)?.fill(0.0);
        let mut value = every(HEAP)?;
        value.mem.host_mut(HEAP * k)?.fill(0.0);
        let (table, paired) = plan.lists();
        let mut lists = new(table.len())?;
        lists.write(&ints(&table))?;
        let trios = sets(paired);
        let mut three = new(trios.len() * 3)?;
        three.write(&ints(trios.as_flattened()))?;
        let mut wait = every(4)?;
        wait.mem.write(&vec![0; k * 16])?;
        let pairs = paired * paired.saturating_sub(1) / 2;
        let some = |on: bool, words: usize| each(if on { words } else { 0 });
        let (draws, deeper) = (plan.draw.is_some(), plan.depth > 1);
        let mut errors = new(1)?;
        errors.write(&[0; 4])?;
        Ok(Self {
            k: Kernels::kept(dev, plan)?,
            bins: cuts
                .iter()
                .map(|&(c, _)| c + 2)
                .max()
                .unwrap_or(0)
                .min(SLOTS),
            codes: all,
            feats,
            y: targets,
            score,
            g: every(stride)?,
            h: every(if plan.grad.flat() { 0 } else { stride })?,
            place,
            value,
            sizes: every(n.div_ceil(SPAN) * 6)?,
            lot,
            scale: each(10)?,
            count: each(COUNTS)?,
            drawn: some(draws, words(room) * d)?,
            stats: each(room)?,
            node: some(draws, words(room))?,
            listed: some(deeper, room)?,
            few: some(deeper, room)?,
            below: some(deeper, words(room))?,
            hist: each(nodes * d * SLOTS * 2)?,
            best: each(nodes * d * 4)?,
            gains: some(plan.even, nodes / 2 * d * SLOTS * 2)?,
            tree: each(HEAP * 3)?,
            sums: each(HEAP * 2)?,
            whole: each(HEAP * 4 + 1)?,
            turns: table.len() / paired.max(1),
            lists,
            paired,
            trios: trios.len(),
            sets: three,
            wait,
            picked: some(draws, 4 * SAMPLE)?,
            grid: each(pairs * SLICES * 2 * CELLS * CELLS)?,
            seen: each(SLICES * 4)?,
            leads: each(paired * paired * 2 * CELLS)?,
            spot: each(6)?,
            near: each(CLOSE)?,
            log: new((BATCH + k) * HEAP * NODE)?,
            errors,
            done: 0,
            fine: None,
            places: None,
            slopes: None,
            dev: Arc::clone(dev),
            plan: plan.clone(),
        })
    }

    /// Asks for the trees of a round, which `seed` sets apart. No more than
    /// [`BATCH`] may be done before.
    pub fn round(&mut self, seed: u32) -> Result<()> {
        if self.done > BATCH {
            return Err(StatError::InvalidParameter("too many trees not taken"));
        }
        self.start()?;
        for (first, trees) in self.lots() {
            self.grow(first, trees, seed, true)?;
            self.done += trees;
        }
        Ok(())
    }

    /// The outputs whose trees grow together: the first of each lot, and how many.
    fn lots(&self) -> impl Iterator<Item = (usize, usize)> {
        let (k, lot) = (self.plan.outputs, self.lot);
        (0..k).step_by(lot).map(move |c| (c, lot.min(k - c)))
    }

    /// Runs a kernel with so many groups for each of some trees.
    fn run(
        &self,
        kernel: u64,
        trees: usize,
        groups: usize,
        bufs: &[Part],
        params: &[i32],
    ) -> Result<()> {
        // As [`Text::parts`] has them. The groups are told in any case, for not
        // every device takes an empty list.
        let mut all = params.to_vec();
        all.push(int(groups));
        if self.plan.outputs > 1 {
            all.extend(bufs.iter().flat_map(|p| [int(p.from), int(p.each)]));
        }
        let ptrs: Vec<u64> = bufs.iter().map(|p| p.ptr).collect();
        let groups = u32::try_from(groups * trees).unwrap_or(u32::MAX);
        launch(&*self.dev, kernel, groups, &ptrs, &all, &self.errors)
    }

    /// Brings the scores up to date and takes the gradients.
    fn start(&mut self) -> Result<()> {
        let bufs = [
            self.score.from(0)?,
            self.g.from(0)?,
            self.h.from(0)?,
            self.sizes.from(0)?,
            Part::all(&self.y)?,
            self.place.from(0)?,
            self.value.from(0)?,
        ];
        let p = &self.plan;
        let params = [int(p.rows), int(p.stride())];
        self.run(self.k.grad, 1, p.rows.div_ceil(SPAN), &bufs, &params)
    }

    /// Grows the trees of some outputs, from the `first` on, in a round that
    /// `seed` sets apart. Their leaves' values go into the scores, times the
    /// learning rate, unless not `adds`.
    fn grow(&mut self, first: usize, trees: usize, seed: u32, adds: bool) -> Result<()> {
        let all = Part::all(&self.codes)?;
        let (feats, lists, sets) = (
            Part::all(&self.feats)?,
            Part::all(&self.lists)?,
            Part::all(&self.sets)?,
        );
        let (g, h, sizes) = (
            self.g.from(first)?,
            self.h.from(first)?,
            self.sizes.from(first)?,
        );
        let (place, wait, value) = (
            self.place.from(first)?,
            self.wait.from(first)?,
            self.value.from(first)?,
        );
        let (scale, many, stats) = (
            self.scale.from(0)?,
            self.count.from(0)?,
            self.stats.from(0)?,
        );
        let (tree, sums, whole) = (self.tree.from(0)?, self.sums.from(0)?, self.whole.from(0)?);
        let (hist, best) = (self.hist.from(0)?, self.best.from(0)?);
        let (listed, few, below) = (self.listed.from(0)?, self.few.from(0)?, self.below.from(0)?);
        let picked = self.picked.from(0)?;
        let p = &self.plan;
        let k = &self.k;
        let (d, room, n, stride) = (p.features, p.room(), int(p.rows), int(p.stride()));
        let over = p.rows.div_ceil(SPAN);
        let (lambda, alpha, delta) = (bits(p.lambda), bits(p.alpha), bits(p.max_delta));
        let (least, floor, wide) = (bits(p.min_child_weight), bits(p.min_gain), int(d));
        let (deep, space) = (int(p.depth), int(room));
        let bufs = [scale, many, tree, sums, whole, hist, sizes, g, h];
        let params = [int(over), n, int(p.draw.unwrap_or(0)), space, wide];
        self.run(k.rate, trees, 1, &bufs, &params)?;
        let seed = seed.wrapping_add(int(first).unsigned_abs().wrapping_mul(APART));
        let seed = seed.cast_signed();
        let draws = p.draw.is_some();
        let (codes, node) = if draws {
            let codes = self.drawn.from(0)?;
            let bufs = [codes, many, stats, picked, g, h, scale, all];
            // The share of the rows drawn that looks take.
            let share = SAMPLE as f32 / p.draw.unwrap_or(1).max(SAMPLE) as f32;
            let params = [n, stride, seed, space, bits(share), wide];
            self.run(k.draw, trees, over, &bufs, &params)?;
            (codes, self.node.from(0)?)
        } else {
            self.run(k.draw, trees, over, &[stats, g, h, scale], &[n, seed])?;
            (all, place)
        };
        // Only two splits and more need a look, and rows enough for it.
        let looked = self.paired > 1 && p.depth > 1 && p.rows >= 4096 && !p.even;
        for level in 0..p.depth {
            let l = int(level);
            // As many features at once as have room, for they share the rows'
            // statistics.
            let slots = (1usize << level).div_ceil(2);
            let (held, passes) = (slots.min(PASS), slots.div_ceil(PASS));
            let blocks = d.div_ceil((PASS / held).min(WIDE));
            let tiles = (CROWD / (blocks * passes)).max(1);
            let (groups, block) = (blocks * tiles * passes, int(d.div_ceil(blocks)));
            if level == 0 {
                let params = [wide, block, int(tiles), space];
                let bufs = [hist, codes, stats, many, feats];
                self.run(k.hist, trees, groups, &bufs, &params)?;
            } else {
                let params = [wide, block, int(tiles), int(held), l, space];
                let bufs = [hist, codes, few, below, listed, many, tree, feats];
                self.run(k.few, trees, groups, &bufs, &params)?;
            }
            let bins = int(self.bins);
            let crit = [l, wide, bins, deep, lambda, alpha, delta, least, floor];
            if p.even {
                let gains = self.gains.from(0)?;
                let bufs = [hist, best, sums, gains, feats, tree, scale];
                self.run(k.scan, trees, d << level, &bufs, &crit)?;
                self.run(k.ask, trees, d, &[best, gains], &crit[..4])?;
                let bufs = [tree, sums, best, hist, feats, scale];
                self.run(k.pick, trees, 1 << level, &bufs, &crit)?;
            } else {
                let bufs = [hist, best, sums, feats, tree, scale];
                self.run(k.scan, trees, d << level, &bufs, &crit[..8])?;
            }
            if level == 0 && !p.even {
                self.run(k.pick, trees, 1, &[tree, sums, best], &[wide, deep, floor])?;
            }
            if level == 0 && looked {
                let (grid, seen, leads) =
                    (self.grid.from(0)?, self.seen.from(0)?, self.leads.from(0)?);
                let (near, spot) = (self.near.from(0)?, self.spot.from(0)?);
                let (m, turns) = (self.paired, int(self.turns));
                let bufs = [
                    grid, seen, codes, stats, many, wait, lists, feats, scale, sets, picked,
                ];
                let params = [int(m), turns, space, int(self.trios)];
                self.run(k.pair, trees, self.trios * SLICES, &bufs, &params)?;
                let bufs = [leads, near, grid, wait, scale, sums];
                let params = [int(m), lambda, least];
                self.run(k.lead, trees, m * (m - 1) / 2, &bufs, &params)?;
                let bufs = [
                    near, spot, tree, sums, wait, leads, seen, lists, codes, stats, many, feats,
                    scale, picked,
                ];
                let params = [int(m), turns, space, lambda];
                self.run(k.spot, trees, SPOTS, &bufs, &params)?;
                let bufs = [tree, sums, wait, near, spot, feats, scale, hist];
                let params = [wide, lambda, alpha, delta, least];
                self.run(k.refine, trees, 1, &bufs, &params)?;
            }
            // The rows drawn stay above the leaves; all rows end there.
            if !draws || level + 1 < p.depth {
                let bufs = [
                    node, tree, sums, many, listed, few, below, codes, best, feats, stats,
                ];
                let params = [space, l, wide, deep, floor];
                self.run(k.step, trees, room.div_ceil(SPAN), &bufs, &params)?;
            }
        }
        if draws {
            let bufs = [place, tree, sums, whole, all, best, feats, g, h, scale];
            let params = [n, stride, deep - 1, wide, deep, floor];
            self.run(k.place, trees, over, &bufs, &params)?;
        }
        let log = Part {
            ptr: self.log.written(),
            from: 0,
            each: 0,
        };
        let bufs = [value, log, wait, tree, sums, whole, scale];
        let params = [
            int(self.done),
            lambda,
            alpha,
            bits(p.cap),
            bits(if adds { p.learning_rate } else { 1.0 }),
            i32::from(adds),
            i32::from(looked),
        ];
        self.run(k.leaf, trees, 1, &bufs, &params)
    }

    /// Waits for the trees asked for since the last time, and gives their
    /// nodes to `each`, by number; the number 0 is none. `false` says that
    /// the statistics were too uneven for integers, and the trees are not
    /// to be used.
    pub fn take(&mut self, mut each: impl FnMut(&[Grown])) -> Result<bool> {
        let done = std::mem::take(&mut self.done);
        if done == 0 {
            return Ok(true);
        }
        let mut nodes = [Grown::None; HEAP];
        let (all, _) = self.log.host()?.as_chunks::<NODE>();
        for t in all.as_chunks::<HEAP>().0.iter().take(done) {
            if !self.nodes(t, &mut nodes) {
                return Ok(false);
            }
            each(&nodes);
        }
        Ok(true)
    }

    /// Reads a finished tree into `nodes`. `false` says that it is not one to
    /// be used.
    fn nodes(&self, t: &[[f32; NODE]], nodes: &mut [Grown; HEAP]) -> bool {
        let (features, bins) = (self.plan.features, SLOTS);
        if t.first().is_none_or(|v| v[0].to_bits() != 0) {
            return false;
        }
        for (i, (o, v)) in nodes.iter_mut().zip(t).enumerate() {
            let (f, code) = (v[0].to_bits().cast_signed(), v[1].to_bits() as usize);
            *o = match usize::try_from(f) {
                _ if i == 0 => Grown::None,
                Ok(_) if self.plan.even && v[2] < 0.0 && 2 * i + 1 < HEAP => Grown::Pass,
                Ok(feature) if feature < features && code < 2 * bins && 2 * i + 1 < HEAP => {
                    Grown::Split {
                        feature,
                        bin: code >> 1,
                        miss_left: code & 1 == 1,
                        gain: v[2],
                    }
                }
                Err(_) if f == -1 && v[3].is_finite() => Grown::Leaf(v[3]),
                Err(_) if f == -2 => Grown::None,
                _ => return false,
            };
        }
        true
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
    use super::super::tests::devices;
    use super::*;
    use crate::random::Rng;

    pub(super) struct Table {
        pub plan: Plan,
        pub codes: Vec<u8>,
        pub cuts: Vec<(usize, bool)>,
        pub y: Vec<f32>,
    }

    /// Five features, the last with missing values, of which the target
    /// needs three.
    pub(super) fn table(rows: usize, grad: Grad, outputs: usize) -> Table {
        let mut r = Rng::seed_from_u64(7);
        let cuts = vec![
            (255, false),
            (31, false),
            (100, false),
            (1, false),
            (60, true),
        ];
        let codes: Vec<u8> = (cuts.iter())
            .flat_map(|&(c, m)| {
                let codes = c as u64 + 1 + u64::from(m);
                (0..rows)
                    .map(|_| ((r.next_u64() >> 20) % codes) as u8)
                    .collect::<Vec<_>>()
            })
            .collect();
        let y = (0..rows).map(|i| {
            let at = |f: usize| f32::from(codes[f * rows + i]) / cuts[f].0 as f32;
            let v = at(0) * 2.0 - at(1)
                + if codes[4 * rows + i] == 61 {
                    1.5
                } else {
                    at(4)
                };
            match grad {
                Grad::Squared => v - 1.0,
                Grad::Softmax => (v * 0.8).clamp(0.0, 2.0).floor(),
                Grad::Logistic(_) => f32::from(v > 1.0),
                _ => v + 1.1,
            }
        });
        Table {
            y: y.collect(),
            plan: Plan {
                rows,
                features: 5,
                outputs,
                depth: 4,
                grad,
                draw: None,
                lambda: 1.0,
                alpha: 0.0,
                max_delta: 0.0,
                cap: 0.0,
                min_child_weight: 1.0,
                min_gain: 0.0,
                learning_rate: 0.5,
                even: false,
                // Without looks each split is the best alone.
                order: Vec::new(),
            },
            codes,
            cuts,
        }
    }

    impl Table {
        pub fn forge(&self, dev: &Arc<dyn Driver>) -> Forge {
            let start = vec![0.0; self.plan.outputs * self.plan.rows];
            Forge::over(dev, &self.plan, &self.codes, &self.cuts, &self.y, &start).unwrap()
        }

        pub fn leaf(&self, t: &[Grown], i: usize) -> (usize, f32) {
            let mut p = 1;
            loop {
                match t[p] {
                    Grown::Leaf(v) => return (p, v),
                    Grown::None => panic!("a row at no node"),
                    Grown::Pass => p *= 2,
                    Grown::Split {
                        feature,
                        bin,
                        miss_left,
                        ..
                    } => {
                        let c = usize::from(self.codes[feature * self.plan.rows + i]);
                        let (cuts, holes) = self.cuts[feature];
                        let left = c <= bin || holes && c == cuts + 1 && miss_left;
                        p = 2 * p + usize::from(!left);
                    }
                }
            }
        }

        pub fn grads(&self, f: &[f32], y: f32, c: usize) -> (f64, f64) {
            let (s, y) = (f64::from(f[c]), f64::from(y));
            match self.plan.grad {
                Grad::Squared => (s - y, 1.0),
                Grad::Logistic(w) => {
                    let p = 1.0 / (1.0 + (-s).exp());
                    let w = if y > 0.5 { f64::from(w) } else { 1.0 };
                    (w * (p - y), w * p * (1.0 - p))
                }
                Grad::Softmax => {
                    let all: f64 = f.iter().map(|&v| f64::from(v).exp()).sum();
                    let p = s.exp() / all;
                    (p - f64::from(y as usize == c), p * (1.0 - p))
                }
                Grad::Poisson => (s.exp() - y, s.exp()),
                Grad::Gamma => (1.0 - y * (-s).exp(), y * (-s).exp()),
                Grad::Tweedie(p) => {
                    let p = f64::from(p);
                    let (a, b) = (y * ((1.0 - p) * s).exp(), ((2.0 - p) * s).exp());
                    (b - a, (2.0 - p) * b - (1.0 - p) * a)
                }
            }
        }
    }

    /// Grows some rounds and checks each tree against the gradients taken
    /// here: every split's gain is that of its rows and none gains more by
    /// another threshold, and every leaf has the value of its rows.
    fn check(t: &Table, dev: &Arc<dyn Driver>, close: f64) -> Vec<Vec<Grown>> {
        let k = t.plan.outputs;
        let mut forge = t.forge(dev);
        for s in 0..3 {
            forge.round(s).unwrap();
        }
        let mut trees = Vec::new();
        assert!(forge.take(|g| trees.push(g.to_vec())).unwrap());
        assert_eq!(trees.len(), 3 * k);
        let mut score = vec![0.0f32; t.plan.rows * k];
        // How far the gains of the first three levels are off.
        let mut offs = Vec::new();
        for round in trees.chunks(k) {
            let before = score.clone();
            for (c, tree) in round.iter().enumerate() {
                let mut sums = vec![[0.0f64; 2]; HEAP];
                for i in 0..t.plan.rows {
                    let (at, v) = t.leaf(tree, i);
                    score[i * k + c] += v;
                    let (g, h) = t.grads(&before[i * k..(i + 1) * k], t.y[i], c);
                    let mut p = at;
                    while p > 0 {
                        sums[p][0] += h;
                        sums[p][1] += g;
                        p /= 2;
                    }
                }
                let part = |s: [f64; 2]| s[1] * s[1] / (s[0] + f64::from(t.plan.lambda));
                for (p, node) in tree.iter().enumerate() {
                    match *node {
                        Grown::None | Grown::Pass => {}
                        Grown::Leaf(v) => {
                            let want = -0.5 * sums[p][1] / (sums[p][0] + 1.0);
                            assert!((f64::from(v) - want).abs() < 2e-3, "leaf {v}, not {want}");
                        }
                        Grown::Split { gain, .. } => {
                            let want = part(sums[2 * p]) + part(sums[2 * p + 1]) - part(sums[p]);
                            let off = (f64::from(gain) - want) / part(sums[1]).max(want);
                            // Of drawn rows, a gain is right on average.
                            let most = if t.plan.draw.is_some() { 0.6 } else { close };
                            assert!(off.abs() < most, "gain {gain}, not {want}, at {p}");
                            if p < 8 {
                                offs.push(off);
                            }
                        }
                    }
                }
            }
        }
        let mean = offs.iter().sum::<f64>() / offs.len().max(1) as f64;
        assert!(mean.abs() < close, "gains are {mean} off");
        trees
    }

    const LOSSES: [(Grad, usize); 6] = [
        (Grad::Squared, 1),
        (Grad::Logistic(2.0), 1),
        (Grad::Softmax, 3),
        (Grad::Poisson, 1),
        (Grad::Gamma, 1),
        (Grad::Tweedie(1.5), 1),
    ];

    #[test]
    fn trees_have_the_gains_and_leaves_of_their_rows() {
        for (name, dev) in devices() {
            for (grad, k) in LOSSES {
                for even in [false, true] {
                    eprintln!("{name}: {grad:?}, even {even}");
                    let mut t = table(9_001, grad, k);
                    t.plan.even = even;
                    let trees = check(&t, dev, 0.02);
                    assert!(trees.iter().all(|t| matches!(t[1], Grown::Split { .. })));
                }
            }
        }
    }

    /// The sums of the rows of each node of a level, by feature and code.
    fn level_sums(t: &Table, tree: &[Grown], level: usize) -> Vec<Vec<[f64; 2]>> {
        let nodes = 1 << level;
        let mut sums = vec![vec![[0.0; 2]; 5 * SLOTS]; nodes];
        for i in 0..t.plan.rows {
            let mut p = t.leaf(tree, i).0;
            while p >= 2 * nodes {
                p /= 2;
            }
            let (g, h) = t.grads(&[0.0], t.y[i], 0);
            for f in 0..5 {
                let c = usize::from(t.codes[f * t.plan.rows + i]);
                let s = &mut sums[p - nodes][f * SLOTS + c];
                (s[0], s[1]) = (s[0] + h, s[1] + g);
            }
        }
        sums
    }

    #[test]
    fn a_level_asks_what_gains_its_nodes_the_most() {
        for (name, dev) in devices() {
            let mut t = table(6_000, Grad::Squared, 1);
            t.plan.even = true;
            let mut forge = t.forge(dev);
            forge.round(1).unwrap();
            let mut trees = Vec::new();
            assert!(forge.take(|g| trees.push(g.to_vec())).unwrap());
            let part = |s: [f64; 2]| s[1] * s[1] / (s[0] + 1.0);
            for level in 0..4 {
                let sums = level_sums(&t, &trees[0], level);
                // What a question gains the level's nodes, each at least 0.
                let worth = |(f, bin, miss): (usize, usize, bool)| -> f64 {
                    let own = |all: &Vec<[f64; 2]>| {
                        let mut s = [[0.0; 2]; 2];
                        for (c, v) in all[f * SLOTS..(f + 1) * SLOTS].iter().enumerate() {
                            let left = c <= bin || miss && c == t.cuts[f].0 + 1;
                            let to = &mut s[usize::from(!left)];
                            (to[0], to[1]) = (to[0] + v[0], to[1] + v[1]);
                        }
                        let [l, r] = s;
                        let gain = part(l) + part(r) - part([l[0] + r[0], l[1] + r[1]]);
                        if l[0] >= 1.0 && r[0] >= 1.0 {
                            gain.max(0.0)
                        } else {
                            0.0
                        }
                    };
                    sums.iter().map(own).sum()
                };
                let mut asked: Vec<_> = (trees[0][1 << level..2 << level].iter())
                    .filter_map(|n| match *n {
                        Grown::Split {
                            feature,
                            bin,
                            miss_left,
                            ..
                        } => Some((feature, bin, miss_left)),
                        _ => None,
                    })
                    .collect();
                asked.dedup();
                assert_eq!(asked.len(), 1, "{name}, level {level}: {asked:?}");
                let all = (0..5).flat_map(|f| {
                    let last = t.cuts[f].0 + usize::from(t.cuts[f].1);
                    (0..last).flat_map(move |b| [(f, b, false), (f, b, true)])
                });
                let best = all.map(worth).fold(0.0, f64::max);
                let got = worth(asked[0]);
                assert!(
                    got > 0.99 * best,
                    "{name}, level {level}: {got}, not {best}"
                );
            }
        }
    }

    /// The best gain of the root over every feature and threshold, from the
    /// first round's gradients.
    fn best_root(t: &Table) -> f64 {
        let part = |s: [f64; 2]| s[1] * s[1] / (s[0] + f64::from(t.plan.lambda));
        let zero = vec![0.0; t.plan.outputs];
        let mut best = 0.0f64;
        for (f, &(cuts, holes)) in t.cuts.iter().enumerate() {
            let mut bins = vec![[0.0f64; 2]; 256];
            for i in 0..t.plan.rows {
                let (g, h) = t.grads(&zero, t.y[i], 0);
                let b = &mut bins[usize::from(t.codes[f * t.plan.rows + i])];
                b[0] += h;
                b[1] += g;
            }
            let add = |a: [f64; 2], b: [f64; 2]| [a[0] + b[0], a[1] + b[1]];
            let all = bins.iter().copied().fold([0.0; 2], add);
            let mut left = [0.0; 2];
            for b in 0..cuts + usize::from(holes) {
                left = add(left, bins[b]);
                for l in [Some(left), holes.then(|| add(left, bins[cuts + 1]))] {
                    let Some(l) = l else { continue };
                    let r = [all[0] - l[0], all[1] - l[1]];
                    if l[0] >= 1.0 && r[0] >= 1.0 {
                        best = best.max(part(l) + part(r) - part(all));
                    }
                }
            }
        }
        best
    }

    #[test]
    fn roots_take_the_best_split_there_is() {
        for (name, dev) in devices() {
            for (grad, k) in LOSSES {
                let t = table(6_000, grad, k);
                let mut forge = t.forge(dev);
                forge.round(1).unwrap();
                let mut roots = Vec::new();
                assert!(forge.take(|g| roots.push(g[1])).unwrap());
                let Grown::Split { gain, .. } = roots[0] else {
                    panic!("no split");
                };
                let want = best_root(&t);
                let off = (f64::from(gain) - want).abs() / want;
                assert!(off < 0.01, "{name} {grad:?}: {gain}, not {want}");
            }
        }
    }

    #[test]
    fn drawn_rows_stand_for_all() {
        for (name, dev) in devices() {
            for (grad, k) in LOSSES {
                eprintln!("{name}: {grad:?}");
                for even in [false, true] {
                    let mut t = table(40_000, grad, k);
                    (t.plan.draw, t.plan.even) = (Some(12_000), even);
                    check(&t, dev, 0.05);
                }
            }
        }
    }

    #[test]
    fn deep_trees_use_every_number() {
        for (_, dev) in devices() {
            let mut t = table(30_000, Grad::Squared, 1);
            (t.plan.depth, t.plan.min_child_weight) = (MAX_DEPTH, 2.0);
            t.plan.even = true;
            let trees = check(&t, dev, 0.02);
            assert!(trees[0][128..].iter().any(|n| matches!(n, Grown::Leaf(_))));
            t.plan.even = false;
            let trees = check(&t, dev, 0.02);
            assert!(trees[0][128..].iter().any(|n| matches!(n, Grown::Leaf(_))));
            // The bottom of the shallowest tree.
            t.plan.depth = 1;
            let trees = check(&t, dev, 0.02);
            assert!(matches!(trees[0][3], Grown::Leaf(_)));
        }
    }

    #[test]
    fn a_target_without_a_pattern_is_one_leaf() {
        for (_, dev) in devices() {
            let mut t = table(5_000, Grad::Squared, 1);
            t.y.fill(0.25);
            t.plan.min_gain = 1.0;
            for even in [false, true] {
                t.plan.even = even;
                let trees = check(&t, dev, 0.02);
                assert!(trees.iter().all(|t| matches!(t[1], Grown::Leaf(_))));
            }
        }
    }

    #[test]
    fn uneven_statistics_are_refused() {
        for (_, dev) in devices() {
            let mut t = table(20_000, Grad::Squared, 1);
            t.y[77] = 1e9;
            let mut forge = t.forge(dev);
            forge.round(0).unwrap();
            // One row is all there is to see, and is seen.
            let fine = forge.take(|_| ()).unwrap();
            t.y.fill(1.0);
            t.y[77] = f32::MAX;
            let mut forge = t.forge(dev);
            forge.round(0).unwrap();
            assert!(!forge.take(|_| ()).unwrap(), "{fine}");
        }
    }

    /// Features 0 and 4 only flip each other's effect, which no split shows
    /// alone.
    #[test]
    fn pairs_are_found_that_no_single_split_shows() {
        for (name, dev) in devices() {
            for draw in [None, Some(20_000)] {
                let mut t = table(60_000, Grad::Squared, 1);
                (t.plan.draw, t.plan.learning_rate) = (draw, 0.9);
                t.plan.order = (0..5).collect();
                let at = |f: usize, i: usize| t.codes[f * 60_000 + i];
                t.y = (0..60_000)
                    .map(|i| {
                        let flip = (at(0, i) < 128) == (at(4, i) < 31);
                        let sign = if flip { 1.0 } else { -1.0 };
                        sign + f32::from(at(1, i)) * 0.005
                    })
                    .collect();
                let grow = |t: &Table| {
                    let mut trees = Vec::new();
                    let mut forge = t.forge(dev);
                    (0..4).for_each(|s| forge.round(s).unwrap());
                    assert!(forge.take(|g| trees.push(g.to_vec())).unwrap());
                    trees
                };
                let trees = grow(&t);
                let Grown::Split { feature, bin, .. } = trees[0][1] else {
                    panic!("no split");
                };
                let want = if feature == 0 { 127 } else { 30 };
                assert!([0, 4].contains(&feature), "{name}: feature {feature}");
                assert_eq!(bin, want, "{name}: feature {feature}");
                // The next level takes the other, by itself.
                for p in [2, 3] {
                    let Grown::Split { feature: next, .. } = trees[0][p] else {
                        panic!("no split");
                    };
                    assert_eq!(next, 4 - feature, "{name}");
                }
                let off = |trees: &[Vec<Grown>]| {
                    let e = (0..60_000).map(|i| {
                        let f: f32 = trees.iter().map(|g| t.leaf(g, i).1).sum();
                        f64::from(f - t.y[i]).powi(2)
                    });
                    e.sum::<f64>() / 60_000.0
                };
                assert!(off(&trees) < 0.02, "{name}: {}", off(&trees));
                // Without a look the trees see next to nothing.
                let mut alone = table(60_000, Grad::Squared, 1);
                (alone.y, alone.plan) = (t.y.clone(), t.plan.clone());
                alone.plan.order.clear();
                let (alone, with) = (off(&grow(&alone)), off(&trees));
                assert!(alone > 5.0 * with, "{name}: {alone}, not {with}");
            }
        }
    }

    /// Features that are copies of others gain as much, and the first of those
    /// that do is taken.
    #[test]
    fn copies_of_features_change_nothing() {
        for (name, dev) in devices() {
            for (draw, even) in [(None, false), (None, true), (Some(2_000), false)] {
                let mut t = table(5_000, Grad::Squared, 1);
                (t.plan.draw, t.plan.even, t.plan.depth) = (draw, even, 2);
                let grow = |t: &Table| {
                    let mut trees = Vec::new();
                    let mut forge = t.forge(dev);
                    (0..2).for_each(|s| forge.round(s).unwrap());
                    assert!(forge.take(|g| trees.push(g.to_vec())).unwrap());
                    format!("{trees:?}")
                };
                let alone = grow(&t);
                // More than a group has threads.
                t.plan.features *= 60;
                (t.codes, t.cuts) = (t.codes.repeat(60), t.cuts.repeat(60));
                assert!(grow(&t) == alone, "{name}: {draw:?}, even {even}");
            }
        }
    }

    /// Every two of the features that a look takes are in one set, in order.
    #[test]
    fn sets_have_every_two_once() {
        for m in 1..=MOST {
            let mut seen = vec![0; m * m];
            for s in sets(m) {
                for (a, b) in [(s[0], s[1]), (s[0], s[2]), (s[1], s[2])] {
                    if b >= 0 {
                        seen[a as usize * m + b as usize] += 1;
                    }
                }
            }
            for (i, &n) in seen.iter().enumerate() {
                let (a, b) = (i / m, i % m);
                assert_eq!(n, i32::from(a < b), "{a} and {b} of {m}");
            }
        }
    }

    /// Of many features each look takes those that gained most, and the
    /// others in turn.
    #[test]
    fn looks_take_other_features_in_turn() {
        let mut p = table(5_000, Grad::Squared, 1).plan;
        p.order = (0..70).rev().collect();
        let (lists, m) = p.lists();
        assert_eq!((m, lists.len()), (MOST, 4 * MOST));
        let mut seen = [0; 70];
        for l in lists.chunks_exact(m) {
            assert_eq!(l[..2], [69, 68]);
            l.iter().for_each(|&f| seen[f as usize] += 1);
        }
        assert!(seen.iter().all(|&s| s > 0) && seen[54..].iter().all(|&s| s == 4));
        p.order.truncate(3);
        assert_eq!(p.lists(), (vec![69, 68, 67], 3));
    }

    /// The trees of a round are the same however many of them grow together.
    #[test]
    fn trees_grow_together_as_they_would_alone() {
        for (name, dev) in devices() {
            for (draw, even) in [(None, false), (None, true), (Some(4_000), false)] {
                let mut t = table(9_001, Grad::Softmax, 5);
                (t.plan.draw, t.plan.even, t.plan.depth) = (draw, even, 3);
                t.plan.order = (0..5).collect();
                let grow = |lot: usize| {
                    let mut forge = t.forge(dev);
                    assert_eq!(forge.lot, LOT);
                    forge.lot = lot;
                    (0..2).for_each(|s| forge.round(s).unwrap());
                    let mut trees = Vec::new();
                    assert!(forge.take(|g| trees.push(g.to_vec())).unwrap());
                    assert_eq!(trees.len(), 10);
                    format!("{trees:?}")
                };
                assert!(grow(LOT) == grow(1), "{name}: {draw:?}, even {even}");
            }
        }
    }

    /// As many trees grow together as a round has and there is memory for.
    #[test]
    fn large_trees_grow_alone() {
        let mut p = table(5_000, Grad::Softmax, 3).plan;
        assert_eq!(p.lot(), 3);
        p.outputs = 10;
        assert_eq!(p.lot(), LOT);
        (p.features, p.depth) = (2_000, MAX_DEPTH);
        assert!(p.fits());
        assert_eq!(p.lot(), 1);
    }

    /// The rate is taken from rows spread evenly. Where those are unlike the
    /// others more rows are kept than there is room for, and the rest is left out.
    #[test]
    fn rows_that_find_no_room_are_left_out() {
        for (name, dev) in devices() {
            let mut t = table(40_000, Grad::Squared, 1);
            (t.plan.draw, t.plan.order) = (Some(8_000), (0..5).collect());
            let mut r = Rng::seed_from_u64(3);
            t.y = (0..40_000)
                .map(|i| {
                    let noise = (r.next_u64() >> 40) as f32 / (1 << 23) as f32 - 1.0;
                    let y = noise + if t.codes[i] < 128 { 0.5 } else { -0.5 };
                    if i % (40_000 / SPAN) == 0 {
                        y * 1e-3
                    } else {
                        y
                    }
                })
                .collect();
            let mut forge = t.forge(dev);
            forge.round(1).unwrap();
            let mut trees = Vec::new();
            assert!(forge.take(|g| trees.push(g.to_vec())).unwrap());
            let mut count = [0.0; COUNTS];
            forge.count.mem.peek(&mut count).unwrap();
            let [kept, picks] = [0, PICKS].map(|i| count[i].to_bits() as usize);
            let room = t.plan.room();
            assert!(kept > 2 * room, "{name}: {kept} rows for {room}");
            // Only one group's rows may have found room in part.
            assert!(picks <= room + SPAN / 2, "{name}: {picks} for {room}");
            let Grown::Split { feature, bin, .. } = trees[0][1] else {
                panic!("no split");
            };
            assert_eq!(feature, 0, "{name}");
            assert!((120..136).contains(&bin), "{name}: {bin}");
        }
    }

    #[test]
    fn plans_that_do_not_fit_are_errors() {
        let mut t = table(5_000, Grad::Squared, 1);
        assert!(t.plan.fits());
        t.plan.depth = MAX_DEPTH + 1;
        assert!(!t.plan.fits());
        t.plan.depth = 0;
        assert!(!t.plan.fits());
        (t.plan.depth, t.plan.features) = (6, 1 << 24);
        assert!(!t.plan.fits());
        for (_, dev) in devices() {
            let start = vec![0.0; t.plan.rows];
            assert!(Forge::over(dev, &t.plan, &t.codes, &t.cuts, &t.y, &start).is_err());
        }
    }
}

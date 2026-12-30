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
//! the smaller child of a node gets its histogram from rows. Nodes are
//! numbered as in a heap: the root is 1, and the children of `p` are `2p`
//! and `2p + 1`. A row's node is a byte.
//!
//! A group of threads builds the histogram of one feature over a stretch
//! of rows in its shared memory, and then adds it to the device's. Every
//! thread takes 16 rows a step, for the time goes into waiting for memory.

mod slopes;

pub(crate) use slopes::LeafSums;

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
/// Bins of a feature, of two integers each.
const SLOTS: usize = 256;
/// The nodes whose histograms a group's shared memory holds.
const PASS: usize = 16;
/// Rows a thread takes at a time.
const RUN: usize = 16;
/// Rows a group takes when every thread takes a run.
const SPAN: usize = GROUP * RUN;
/// Rows a group adds to a histogram, about.
const TILE: usize = 1 << 16;
/// The most bytes of histograms.
const MAX_HIST: usize = 1 << 29;
/// The integers of a node of a finished tree.
const NODE: usize = 4;
/// Trees after which the CPU reads those finished.
pub(crate) const BATCH: usize = 64;

/// Groups of bins a feature is cut into for a look at pairs of features, as
/// `ml::tree::pairs` takes on the CPU.
const CELLS: usize = 16;
/// The most features a look pairs.
const MOST: usize = 32;
/// Rows a look takes from all nodes of a level.
const SAMPLE: usize = 1 << 16;
/// Levels that are looked at. The CPU looks at two, but the second adds little
/// where trees are looked at one after another, and costs as much.
const LOOKS: usize = 1;
/// Pairs whose sums a group's shared memory holds, for each node.
const PAIRS: usize = 4;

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
            // Half as many again as are expected never come.
            Some(want) => (want + want / 2).next_multiple_of(64).min(self.stride()),
            None => self.stride(),
        }
    }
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
    gather: u64,
    clear: u64,
    hist: u64,
    scan: u64,
    ask: u64,
    pick: u64,
    step: u64,
    assign: u64,
    place: u64,
    leaf: u64,
    pair: u64,
    lead: u64,
    refine: u64,
    turn: u64,
}

/// A table on a device, and the rounds so far.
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
    /// By output, then by row.
    score: Mem,
    g: Mem,
    h: Mem,
    /// Every row's node in the last trees, by output.
    place: Mem,
    /// The values of the last trees' leaves, by output.
    value: Mem,
    /// Sums of the statistics' sizes, by group of rows and output.
    sizes: Mem,
    /// The units of the integers, and the rate of the draw.
    scale: Mem,
    /// The rows drawn, their number, codes, statistics and nodes.
    rows: Mem,
    count: Mem,
    drawn: Mem,
    stats: Mem,
    node: Mem,
    hist: Mem,
    /// Every feature's best split of every node.
    best: Mem,
    /// Of a level that asks one question, what each gains each node.
    gains: Mem,
    /// Of each node its feature, code, and gain.
    tree: Mem,
    /// The sums of each node.
    sums: Mem,
    /// Where each node's histogram is built, or −1, its rows, and a bit for
    /// each node of the level that has a place.
    slot: Mem,
    /// All rows' sums of each leaf.
    whole: Mem,
    /// The features that looks at pairs take, how many a look, and how many
    /// lists there are.
    lists: Mem,
    paired: usize,
    turns: usize,
    /// By output: how long the last fruitless looks make the next wait, how
    /// many trees are left of it, whether this tree's looks found something,
    /// and how many trees were looked at.
    wait: Mem,
    /// The places of the rows drawn that looks take, and their number.
    picked: Mem,
    picks: Mem,
    /// Of each node looked at the sums of its pairs, those of its rows, and
    /// for each cut of each feature the best that may follow.
    grid: Mem,
    seen: Mem,
    leads: Mem,
    /// The finished trees that the CPU has yet to read.
    log: Mem,
    errors: Mem,
    done: usize,
    /// What trees whose leaves have lines take.
    slopes: Option<Slopes>,
}

const TREE_METAL: &str =
    "#define ADDG(p, v) atomic_fetch_add_explicit((device atomic_int*)(p), v, memory_order_relaxed)
static inline void adds(threadgroup int* p, int v) {
	atomic_fetch_add_explicit((threadgroup atomic_int*)p, v, memory_order_relaxed);
}
static inline void mins(threadgroup int* p, int v) {
	atomic_fetch_min_explicit((threadgroup atomic_int*)p, v, memory_order_relaxed);
}
";

const TREE_CUDA: &str = "#define ADDG(p, v) atomicAdd(p, v)
static __device__ inline void adds(int* p, int v) { atomicAdd(p, v); }
static __device__ inline void mins(int* p, int v) { atomicMin(p, v); }
";

/// Helpers of several kernels.
const HELP: &str = "DECL uint hash_(uint i, uint seed) {
	uint z = (i + seed) * 0x9E3779B9u;
	z = (z ^ (z >> 15)) * 0x2C1B3C6Du;
	z = (z ^ (z >> 12)) * 0x297A2D39u;
	return z ^ (z >> 15);
}
DECL float unif(uint i, uint seed) { return fbits(0x3F800000u | (hash_(i, seed) >> 9)) - 1.0f; }
DECL float least_(float a, float b) { return a < b ? a : b; }
DECL float most_(float a, float b) { return a > b ? a : b; }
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
";

/// Adds the outputs' last trees to the scores and takes the gradients.
/// Buffers: scores, gradients, Hessians, sizes; targets, places, values.
/// Each group measures its rows: per output the sum of |g|, of h and of g²,
/// and the largest |g|, h and g² / h.
const GRAD: &str = "
	SHARED float part[GROUP * 6];
	uint first = bid * SPAN + tid * RUN;
	for (int c = 0; c < OUTPUTS; c++) {
		uint at = uint(c) * uint(@stride);
		float sg = 0.0f, sh = 0.0f, sq = 0.0f, mg = 0.0f, mh = 0.0f, ms = 0.0f;
		for (uint r = first; r < first + RUN; r++) {
			if (r >= uint(@n)) break;
			float y = i0[r], g, h;
#if OUTPUTS == 1
			float f = o0[r] + i2[i1[r]];
			o0[r] = f;
#else
			// The first output brings all scores up to date.
			float f, top = 0.0f;
			for (int e = 0; e < OUTPUTS; e++) {
				uint k = uint(e) * uint(@stride) + r;
				float v = o0[k];
				if (c == 0) {
					v += i2[e * HEAP + int(i1[k])];
					o0[k] = v;
				}
				if (e == 0 || v > top) top = v;
				if (e == c) f = v;
			}
			float all = 0.0f;
			for (int e = 0; e < OUTPUTS; e++) all += exp(o0[uint(e) * uint(@stride) + r] - top);
#endif
			{ LOSS }
			o1[at + r] = g;
			o2[at + r] = h;
			float a = g < 0.0f ? -g : g;
			sg += a; sh += h; sq += g * g;
			mg = most_(mg, a); mh = most_(mh, h);
			if (h > 0.0f) ms = most_(ms, g * g / h);
		}
		part[tid] = sg; part[GROUP + tid] = sh; part[2 * GROUP + tid] = sq;
		part[3 * GROUP + tid] = mg; part[4 * GROUP + tid] = mh; part[5 * GROUP + tid] = ms;
		SYNC;
		for (uint s = GROUP / 2; s > 0; s >>= 1) {
			if (tid < s) {
				for (int q = 0; q < 3; q++) part[q * GROUP + tid] += part[q * GROUP + tid + s];
				for (int q = 3; q < 6; q++) part[q * GROUP + tid] = most_(part[q * GROUP + tid], part[q * GROUP + tid + s]);
			}
			SYNC;
		}
		if (tid < 6) o3[(bid * OUTPUTS + uint(c)) * 6 + tid] = part[tid * GROUP];
		SYNC;
	}
";

/// Sets the units and the rate of a tree, and clears what it adds to.
/// Buffers: scale, count, tree, sums, whole, slot, number of rows looks
/// take; sizes, g, h.
const RATE: &str = "
	SHARED float part[GROUP * 6];
	float own[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	for (uint b = tid; b < uint(@groups); b += GROUP) {
		uint at = (b * uint(@outputs) + uint(@c)) * 6;
		for (int q = 0; q < 3; q++) own[q] += i0[at + q];
		for (int q = 3; q < 6; q++) own[q] = most_(own[q], i0[at + q]);
	}
	for (int q = 0; q < 6; q++) part[q * GROUP + tid] = own[q];
	SYNC;
	for (uint s = GROUP / 2; s > 0; s >>= 1) {
		if (tid < s) {
			for (int q = 0; q < 3; q++) part[q * GROUP + tid] += part[q * GROUP + tid + s];
			for (int q = 3; q < 6; q++) part[q * GROUP + tid] = most_(part[q * GROUP + tid], part[q * GROUP + tid + s]);
		}
		SYNC;
	}
	float sg = part[0], sh = part[GROUP], sq = part[2 * GROUP], mg = part[3 * GROUP], mh = part[4 * GROUP];
	float ms = part[5 * GROUP];
	SYNC;
	float share = 0.0f, per = 0.0f, least = 1.0f, wg = mg, wh = mh, bg = sg, bh = sh;
#if DRAWS
	// The rate, from rows spread evenly, as `sampled::Rate` finds it.
	float n = float(@n), want = float(@want);
	float size[RUN], hh = 0.0f, gg = 0.0f;
	uint gap = uint(@n) / SPAN;
	for (uint q = 0; q < RUN; q++) {
		uint r = uint(@c) * uint(@stride) + (tid * RUN + q) * gap;
		hh += i2[r] * i2[r];
		gg += i1[r] * i1[r];
	}
	part[tid] = hh; part[GROUP + tid] = gg;
	SYNC;
	for (uint s = GROUP / 2; s > 0; s >>= 1) {
		if (tid < s) { part[tid] += part[tid + s]; part[GROUP + tid] += part[GROUP + tid + s]; }
		SYNC;
	}
	share = part[0] > 0.0f ? 0.25f * part[GROUP] / part[0] : 0.0f;
	SYNC;
	for (uint q = 0; q < RUN; q++) {
		uint r = uint(@c) * uint(@stride) + (tid * RUN + q) * gap;
		size[q] = sqrt(share * i2[r] * i2[r] + i1[r] * i1[r]);
	}
	// Rows larger than 1 / per are drawn for sure; the others share the
	// rest. A few rounds find which those are.
	float goal = want * float(SPAN) / n;
	for (int turn = 0; turn < 8; turn++) {
		float rest = 0.0f, sure = 0.0f;
		for (uint q = 0; q < RUN; q++) {
			if (per > 0.0f && size[q] * per >= 1.0f) sure += 1.0f;
			else rest += size[q];
		}
		part[tid] = rest; part[GROUP + tid] = sure;
		SYNC;
		for (uint s = GROUP / 2; s > 0; s >>= 1) {
			if (tid < s) { part[tid] += part[tid + s]; part[GROUP + tid] += part[GROUP + tid + s]; }
			SYNC;
		}
		rest = part[0]; sure = part[GROUP];
		if (rest > 0.0f && goal - sure > 1.0f) per = (goal - sure) / rest;
		SYNC;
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
		o1[0] = DRAWS ? 0 : @n;
		o6[0] = 0;
	}
	o2[tid * 3] = -2;
	o3[tid * 2] = 0; o3[tid * 2 + 1] = 0;
	for (int q = 0; q < 4; q++) o4[tid * 4 + q] = 0;
	// Level 0 builds the root's histogram.
	o5[tid] = tid == 1 ? 0 : -1;
	o5[HEAP + tid] = 0;
	if (tid < 2) o5[2 * HEAP + tid] = tid == 0 ? 1 : 0;
";

/// Draws rows, and rounds their statistics. Buffers: rows, count, stats, the
/// places of those that looks take and their number; g, h, scale.
const DRAW: &str = "
	SHARED int part[GROUP];
	SHARED int base[1];
	uint first = bid * SPAN + tid * RUN, at = uint(@c) * uint(@stride);
	int kept[RUN], n = 0;
	for (uint r = first; r < first + RUN; r++) {
		if (r >= uint(@n)) break;
		float pr = chance_(i1[at + r], i0[at + r], i2[2], i2[3], i2[4]);
		if (unif(r, uint(@seed)) < pr) kept[n++] = int(r);
	}
	part[tid] = n;
	SYNC;
	// How many the threads before this one keep.
	for (uint s = 1; s < GROUP; s <<= 1) {
		int v = 0;
		if ((tid & s) != 0u) v = part[(tid & ~(2u * s - 1u)) + s - 1u];
		SYNC;
		part[tid] += v;
		SYNC;
	}
	if (tid == GROUP - 1) base[0] = ADDG(o1, part[tid]);
	SYNC;
	int to = base[0] + part[tid] - n;
	for (int q = 0; q < n; q++) {
		if (to + q >= @room) break;
		uint r = uint(kept[q]);
		float h = i1[at + r], g = i0[at + r];
		float pr = chance_(h, g, i2[2], i2[3], i2[4]);
		o0[to + q] = int(r);
		ROUND
		o2[to + q] = (qg << 16) | (qh & 0xffff);
		// Which rows a look takes depends on the row alone, for the places
		// of the drawn differ from run to run.
		if (unif(r, uint(@seed) + 0x3C6EF372u) < fbits(@share)) {
			int at_ = ADDG(o4, 1);
			if (at_ < 2 * SAMPLE) o3[at_] = to + q;
		}
	}
";

/// Rounds a statistic up or down at random, so that it is right on average.
const ROUND: &str = "
		float xh = h / pr / i2[0], xg = g / pr / i2[1];
		int qh = int(xh + unif(2u * r, uint(@seed) + 0x51ED270Bu) + 32768.0f) - 32768;
		int qg = int(xg + unif(2u * r + 1u, uint(@seed) + 0x51ED270Bu) + 32768.0f) - 32768;
";

/// The same for all rows, which start at the root. Buffers: stats, nodes;
/// g, h, scale.
const TAKE: &str = "
	uint first = bid * SPAN + tid * RUN, at = uint(@c) * uint(@stride);
	for (uint r = first; r < first + RUN; r++) {
		if (r >= uint(@stride)) break;
		if (r >= uint(@n)) { o0[r] = 0; o1[at + r] = 0; continue; }
		float h = i1[at + r], g = i0[at + r], pr = 1.0f;
		ROUND
		o0[r] = (qg << 16) | (qh & 0xffff);
		o1[at + r] = 1;
	}
";

/// Brings the codes of the rows drawn together. Buffers: codes, nodes;
/// codes of all rows, rows, count.
const GATHER: &str = "
	if (gid >= uint(@room)) return;
	bool in = int(gid) < i2[0];
	o1[gid] = in ? 1 : 0;
	if (!in) return;
	uint r = uint(i1[gid]);
	for (uint f = 0; f < uint(@d); f++) o0[f * uint(@room) + gid] = i0[f * uint(@stride) + r];
";

/// Fills with zeros.
const CLEAR: &str = "
	uint to = (gid + 1u) * RUN;
	for (uint i = gid * RUN; i < to; i++) if (i < uint(@n)) o0[i] = 0;
";

/// Adds rows to the histograms of the nodes that have a slot. Buffers:
/// histograms; codes, stats and nodes, several to a word, the slots and the
/// number of rows.
const HIST: &str = "
	SHARED int h[PASS * SLOTS * 2];
	uint nodes = 1u << @level, has[2];
	has[0] = uint(i3[2 * HEAP]); has[1] = uint(i3[2 * HEAP + 1]);
	uint f = bid % uint(@d), rest = bid / uint(@d);
	uint tile = rest % uint(@tiles);
	uint pass = (rest / uint(@tiles)) * PASS;
	uint cells = uint(@slots) * SLOTS * 2;
	for (uint i = tid; i < cells; i += GROUP) h[i] = 0;
	SYNC;
	uint to = (tile + 1u) * uint(@tile);
	if (to > uint(i4[0])) to = uint(i4[0]);
	for (uint r = tile * uint(@tile) + tid * RUN; r < to; r += SPAN) {
		int c[RUN / 4], w[RUN / 4], s[RUN];
		uint at = (f * uint(@room) + r) / 4, n = (uint(@at) + r) / 4;
		for (int q = 0; q < RUN / 4; q++) { c[q] = i0[at + q]; w[q] = i2[n + q]; }
		for (int q = 0; q < RUN; q++) s[q] = i1[r + q];
		for (int q = 0; q < RUN; q++) {
			int by = (q & 3) * 8;
			// A slot is of two siblings, one of which has it.
			uint nd = uint((w[q >> 2] >> by) & 255) - nodes, k = (nd >> 1) - pass;
			if (nd >= nodes || k >= PASS || ((has[nd >> 5] >> (nd & 31)) & 1u) == 0u) continue;
			int b = (int(k) * SLOTS + ((c[q >> 2] >> by) & 255)) * 2;
			adds(&h[b], (s[q] << 16) >> 16);
			adds(&h[b + 1], s[q] >> 16);
		}
	}
	SYNC;
	for (uint i = tid; i < cells; i += GROUP) {
		int v = h[i];
		if (v == 0) continue;
		uint nd = 2 * (i / (SLOTS * 2) + pass);
		if (((has[nd >> 5] >> (nd & 31)) & 1u) == 0u) nd++;
		int to_ = (int(nd + nodes) * @d + int(f)) * SLOTS * 2 + int(i % (SLOTS * 2));
		ADDG(&o0[to_], v);
	}
";

/// Takes the larger children's histograms as a difference, and finds the
/// best split of each node by each feature, or what each of its splits gains.
/// Buffers: histograms, best, gains; features, slots, tree, scale.
const SCAN: &str = "
	int nodes = 1 << @level;
	if (int(gid) >= nodes * @d) return;
	int f = int(gid) % @d, node = nodes + int(gid) / @d;
	GLOBAL int* out = &o1[(node * @d + f) * 6];
	out[0] = int(ubits(-1.0f));
#if EVEN
	GLOBAL float* to = &o2[(int(gid) * SLOTS) * 2];
	for (int i = 0; i < @bins * 2; i++) to[i] = 0.0f;
#endif
	if (@level > 0 && i2[(node >> 1) * 3] < 0) return;
	GLOBAL int* h = &o0[(node * @d + f) * SLOTS * 2];
	if (i1[node] < 0) {
		GLOBAL int* up = &o0[((node >> 1) * @d + f) * SLOTS * 2];
		GLOBAL int* by = &o0[((node ^ 1) * @d + f) * SLOTS * 2];
		for (int i = 0; i < @bins * 2; i++) h[i] = up[i] - by[i];
	}
	float uh = i3[0], ug = i3[1];
	float lambda = fbits(@lambda), alpha = fbits(@alpha), delta = fbits(@delta), least = fbits(@least);
	int th = 0, tg = 0;
	for (int b = 0; b < @bins; b++) { th += h[2 * b]; tg += h[2 * b + 1]; }
	out[4] = th; out[5] = tg;
	int cuts = i0[2 * f];
	bool holes = i0[2 * f + 1] != 0;
	int mh = holes ? h[2 * (cuts + 1)] : 0, mg = holes ? h[2 * (cuts + 1) + 1] : 0;
#if !EVEN
	holes = mh != 0 || mg != 0;
#endif
	float parent = score_(float(th) * uh, float(tg) * ug, lambda, alpha, delta);
	float top = -1.0f;
	int code = 0, bh = 0, bg = 0, lh = 0, lg = 0;
	// With missing values the last bin is a split too: every value left.
	int last = holes ? cuts + 1 : cuts;
	for (int b = 0; b < last; b++) {
		int ch = h[2 * b], cg = h[2 * b + 1];
#if !EVEN
		if (ch == 0 && cg == 0) continue;
#endif
		lh += ch; lg += cg;
		for (int m = 0; m < (holes ? 2 : 1); m++) {
			int ah = m ? lh + mh : lh, ag = m ? lg + mg : lg;
			float hl = float(ah) * uh, hr = float(th - ah) * uh;
			if (!(hl > 0.0f && hr > 0.0f && hl >= least && hr >= least)) continue;
			float gain = score_(hl, float(ag) * ug, lambda, alpha, delta)
				+ score_(hr, float(tg - ag) * ug, lambda, alpha, delta) - parent;
#if EVEN
			if (gain > fbits(@gain) && gain < 3e38f) to[2 * b + m] = gain;
#endif
			if (gain > top) { top = gain; code = 2 * b + m; bh = ah; bg = ag; }
		}
	}
	out[0] = int(ubits(top)); out[1] = code; out[2] = bh; out[3] = bg;
";

/// Adds up what each split by a feature gains the nodes of a level, and finds
/// the best, which goes where the node of number 0 would have it. Buffers:
/// best; gains.
const ASK: &str = "
	SHARED float part[GROUP];
	SHARED int code[GROUP];
	int nodes = 1 << @level, f = int(bid), b = int(tid);
	float top = 0.0f;
	int own = 2 * SLOTS;
	for (int m = 0; m < 2 && b < @bins; m++) {
		float sum = 0.0f;
		for (int nd = 0; nd < nodes; nd++) sum += i0[((nd * @d + f) * SLOTS + b) * 2 + m];
		if (sum > top) { top = sum; own = m * SLOTS + b; }
	}
	part[tid] = top; code[tid] = own;
	SYNC;
	for (uint s = GROUP / 2; s > 0; s >>= 1) {
		if (tid < s && (part[tid + s] > part[tid] || (part[tid + s] == part[tid] && code[tid + s] < code[tid]))) {
			part[tid] = part[tid + s]; code[tid] = code[tid + s];
		}
		SYNC;
	}
	if (tid == 0) {
		int c = code[0] < 2 * SLOTS ? code[0] : 0;
		o0[f * 6] = int(ubits(part[0]));
		o0[f * 6 + 1] = 2 * (c % SLOTS) + c / SLOTS;
	}
";

/// Splits the nodes of a level by the question that gains them the most
/// together. One that gains nothing passes: all its rows go left, to a node
/// that stands for it. Buffers: tree, sums; best, histograms, features, scale.
const AGREE: &str = "
	int nodes = 1 << @level;
	if (int(gid) >= nodes) return;
	int node = nodes + int(gid);
	if (@level > 0 && o0[(node >> 1) * 3] < 0) return;
	if (@level == 0) { o1[2] = i0[@d * 6 + 4]; o1[3] = i0[@d * 6 + 5]; }
	float top = 0.0f;
	int f = -1;
	for (int q = 0; q < @d; q++) {
		float v = fbits(i0[q * 6]);
		if (v > top) { top = v; f = q; }
	}
	int th = o1[2 * node], tg = o1[2 * node + 1];
	o0[node * 3] = -1;
	if (f < 0 || (th == 0 && tg == 0)) return;
	int code = i0[f * 6 + 1], lh = 0, lg = 0;
	const GLOBAL int* h = &i1[(node * @d + f) * SLOTS * 2];
	for (int b = 0; b <= (code >> 1); b++) { lh += h[2 * b]; lg += h[2 * b + 1]; }
	if ((code & 1) != 0) { int b = i2[2 * f] + 1; lh += h[2 * b]; lg += h[2 * b + 1]; }
	float uh = i3[0], ug = i3[1];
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
	o0[node * 3] = f; o0[node * 3 + 1] = code; o0[node * 3 + 2] = int(ubits(gain));
	o0[2 * node * 3] = -1; o0[(2 * node + 1) * 3] = -1;
	o1[4 * node] = lh; o1[4 * node + 1] = lg;
	o1[4 * node + 2] = th - lh; o1[4 * node + 3] = tg - lg;
";

/// Splits the nodes of a level by the best of their features. Buffers:
/// tree, sums; best.
const PICK: &str = "
	int nodes = 1 << @level;
	if (int(gid) >= nodes) return;
	int node = nodes + int(gid);
	if (@level > 0 && o0[(node >> 1) * 3] < 0) return;
	const GLOBAL int* all = &i0[node * @d * 6];
	if (@level == 0) { o1[2] = all[4]; o1[3] = all[5]; }
	float top = fbits(@gain);
	int f = -1;
	for (int q = 0; q < @d; q++) {
		float v = fbits(all[q * 6]);
		if (v > top && v < 3e38f) { top = v; f = q; }
	}
	o0[node * 3] = f;
	if (f < 0) return;
	o0[node * 3 + 1] = all[f * 6 + 1];
	o0[node * 3 + 2] = int(ubits(top));
	int h = all[f * 6 + 2], g = all[f * 6 + 3];
	o0[2 * node * 3] = -1; o0[(2 * node + 1) * 3] = -1;
	o1[4 * node] = h; o1[4 * node + 1] = g;
	o1[4 * node + 2] = o1[2 * node] - h; o1[4 * node + 3] = o1[2 * node + 1] - g;
";

/// Helpers of the looks at pairs: a code's group, from what `by_` gives
/// for the number of codes; the place of the `i`th row of a sample of `all`; a statistic within bounds, a
/// leaf's score, and the best score of the groups' sums `v`, split or not.
const LOOK: &str = "#define NEVER -1e30f
DECL int by_(int n) { return (CELLS * (1 << 20) + n - 1) / n; }
DECL int cell_(int c, int by) { int v = (c * by) >> 20; return v < CELLS ? v : CELLS - 1; }
DECL uint spread_(uint i, uint all) {
	uint runs = all / RUN, many = runs < SAMPLE / RUN ? runs : SAMPLE / RUN, k = i / RUN;
	return (k * (runs / many) + k * (runs % many) / many) * RUN + i % RUN;
}
DECL uint sample_(uint all) {
	uint n = all / RUN * RUN;
	return n < SAMPLE ? n : SAMPLE;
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

/// Adds up a sample of the rows of a level's nodes by the groups of two
/// features, for some pairs of features. Buffers: sums, and by node the
/// rows, their squared gradients, Hessians and gradients; codes, statistics,
/// nodes, number of rows, waits, lists, features, scale, the places of the
/// sample if rows were drawn and their number.
const PAIR: &str = "
	SHARED int h[PAIRS * LOOKS * CELLS * CELLS * 2];
	SHARED int part[GROUP * LOOKS * 4];
	if (i4[@c * 4 + 1] != 0) return;
	const GLOBAL int* list = &i5[(i4[@c * 4 + 3] % @turns) * @m];
	int nodes = 1 << @level, fs[PAIRS * 2], ns[PAIRS * 2], used = 0;
	for (int u = int(bid) * PAIRS; u < (int(bid) + 1) * PAIRS && u < @m * (@m - 1) / 2; u++) {
		int a = 0, rest = u;
		while (rest >= @m - 1 - a) { rest -= @m - 1 - a; a++; }
		fs[2 * used] = list[a]; fs[2 * used + 1] = list[a + 1 + rest];
		used++;
	}
	for (int q = 0; q < 2 * used; q++) ns[q] = by_(i6[2 * fs[q]] + 1 + i6[2 * fs[q] + 1]);
	for (uint i = tid; i < PAIRS * LOOKS * CELLS * CELLS * 2; i += GROUP) h[i] = 0;
	SYNC;
	// A few huge gradients would drown the rest.
	float mean = i7[8] / float(i3[0]) / i7[1];
	int most = 5.0f * mean < 32767.0f ? int(5.0f * mean) + 1 : 32767;
	// Whole numbers, whose sums are the same in any order.
	int own[LOOKS * 4];
	for (int q = 0; q < LOOKS * 4; q++) own[q] = 0;
#if DRAWS
	uint many = i9[0] < 2 * SAMPLE ? uint(i9[0]) : uint(2 * SAMPLE);
#else
	uint many = sample_(uint(i3[0]));
#endif
	for (uint i = tid; i < many; i += GROUP) {
#if DRAWS
		uint r = uint(i8[i]);
#else
		uint r = spread_(i, uint(i3[0]));
#endif
		int nd = int(i2[uint(@at) + r]) - nodes;
		if (nd < 0 || nd >= nodes) continue;
		int sh = (i1[r] << 16) >> 16, sg = within_(i1[r] >> 16, most);
		for (int u = 0; u < used; u++) {
			int a = cell_(int(i0[uint(fs[2 * u]) * uint(@room) + r]), ns[2 * u]);
			int b = cell_(int(i0[uint(fs[2 * u + 1]) * uint(@room) + r]), ns[2 * u + 1]);
			int to = (((u * LOOKS + nd) * CELLS + a) * CELLS + b) * 2;
			adds(&h[to], sh);
			adds(&h[to + 1], sg);
		}
		own[nd * 4]++; own[nd * 4 + 1] += (sg * sg + SQUARE / 2) / SQUARE;
		own[nd * 4 + 2] += sh; own[nd * 4 + 3] += sg;
	}
	for (int q = 0; q < LOOKS * 4; q++) part[q * GROUP + tid] = own[q];
	SYNC;
	for (uint s = GROUP / 2; s > 0; s >>= 1) {
		if (tid < s) for (int q = 0; q < LOOKS * 4; q++) part[q * GROUP + tid] += part[q * GROUP + tid + s];
		SYNC;
	}
	if (bid == 0 && tid < LOOKS * 4) {
		float uh = i7[0], ug = i7[1], v = float(part[tid * GROUP]);
		uint q = tid & 3u;
		o1[tid] = q == 0 ? v : q == 1 ? v * float(SQUARE) * ug * ug : q == 2 ? v * uh : v * ug;
	}
	for (uint i = tid; i < uint(used) * LOOKS * CELLS * CELLS * 2; i += GROUP)
		o0[bid * PAIRS * LOOKS * CELLS * CELLS * 2 + i] = h[i];
";

/// Scores a cut of a feature with the best splits that may follow it on
/// each side. Buffers: of each side the score and the feature that follows;
/// the pairs' sums, the nodes' rows, waits, scale, the nodes' sums.
const LEAD: &str = "
	int nodes = 1 << @level, cuts = CELLS - 1;
	if (int(gid) >= nodes * @m * cuts || i2[@c * 4 + 1] != 0) return;
	int cut = int(gid) % cuts, f = (int(gid) / cuts) % @m, nd = int(gid) / cuts / @m;
	float uh = i3[0], ug = i3[1];
	float share = i1[nd * 4 + 2] / (float(i4[2 * (nodes + nd)]) * uh);
	float lambda = fbits(@lambda) * share, least = fbits(@least) * share;
	float top[2] = {2.0f * NEVER, 2.0f * NEVER};
	int then[2] = {0, 0};
	for (int g = 0; g < @m; g++) {
		if (g == f) continue;
		int a = f < g ? f : g, b = f < g ? g : f;
		int u = a * (2 * @m - a - 1) / 2 + b - a - 1;
		const GLOBAL int* v = &i0[(u * LOOKS + nd) * CELLS * CELLS * 2];
		int by = f < g ? CELLS : 1, on = f < g ? 1 : CELLS, side[2][CELLS * 2];
		for (int e = 0; e < CELLS * 2; e++) { side[0][e] = 0; side[1][e] = 0; }
		for (int q = 0; q < CELLS; q++) {
			int to = q <= cut ? 0 : 1;
			for (int e = 0; e < CELLS; e++) {
				side[to][2 * e] += v[(q * by + e * on) * 2];
				side[to][2 * e + 1] += v[(q * by + e * on) * 2 + 1];
			}
		}
		for (int w = 0; w < 2; w++) {
			float s = best_(side[w], uh, ug, lambda, least);
			if (s > top[w]) { top[w] = s; then[w] = g; }
		}
	}
	o0[gid * 4] = int(ubits(top[0] + top[1]));
	o0[gid * 4 + 1] = then[0]; o0[gid * 4 + 2] = then[1];
";

/// Gives a node the split that does best with those after it, if that is
/// clearly better than the one that does best alone. Buffers: tree, sums,
/// waits; the cuts' scores, the nodes' rows, lists, codes, statistics,
/// nodes, number of rows, features, scale, histograms, the places of the
/// sample if rows were drawn and their number.
const REFINE: &str = "
	SHARED int h[2 * NEAR * CELLS * 2];
	SHARED float part[GROUP];
	SHARED int pick[4];
	if (o2[@c * 4 + 1] != 0) return;
	const GLOBAL int* list = &i2[(o2[@c * 4 + 3] % @turns) * @m];
	int nd = int(bid), node = (1 << @level) + nd;
	float uh = i8[0], ug = i8[1], share = 0.0f, lambda = 0.0f, least = 0.0f;
	float old = 2.0f * NEVER, best = 2.0f * NEVER;
	if (tid == 0) {
		pick[0] = -1;
		int f = o0[node * 3];
		if (f >= 0 && i1[nd * 4] >= 4096.0f) {
			share = i1[nd * 4 + 2] / (float(o1[2 * node]) * uh);
			int now = -1, lead = -1, cut = 0;
			const GLOBAL int* v = &i0[nd * @m * (CELLS - 1) * 4];
			for (int u = 0; u < @m; u++) if (list[u] == f) now = u;
			for (int u = 0; u < @m; u++) {
				for (int q = 0; q < CELLS - 1; q++) {
					float s = fbits(v[(u * (CELLS - 1) + q) * 4]);
					if (u == now) old = most_(old, s);
					else if (s > best) { best = s; lead = u; cut = q; }
				}
			}
			// By more than chance gives the best of so many pairs.
			float hh = i1[nd * 4 + 2], g = i1[nd * 4 + 3];
			float chance = i1[nd * 4 + 1] / hh, base = g * g / (hh + fbits(@lambda) * share);
			if (now >= 0 && lead >= 0 && old > NEVER && best - old > 10.0f * chance && best - base > 1.03f * (old - base)) {
				int at = (lead * (CELLS - 1) + cut) * 4;
				pick[0] = list[lead]; pick[1] = cut;
				pick[2] = list[v[at + 1]]; pick[3] = list[v[at + 2]];
			}
		}
	}
	for (uint i = tid; i < 2 * NEAR * CELLS * 2; i += GROUP) h[i] = 0;
	SYNC;
	int f = pick[0], cut = pick[1];
	if (f < 0) return;
	share = i1[nd * 4 + 2] / (float(o1[2 * node]) * uh);
	lambda = fbits(@lambda) * share; least = fbits(@least) * share;
	// The bins of the groups on both sides of the cut, one by one; those
	// before and after together.
	int n = i7[2 * f] + 1 + i7[2 * f + 1], low = (cut * n + CELLS - 1) / CELLS;
	int then[2] = {pick[2], pick[3]};
	int ns[2] = {by_(i7[2 * then[0]] + 1 + i7[2 * then[0] + 1]), by_(i7[2 * then[1]] + 1 + i7[2 * then[1] + 1])};
	float mean = i8[8] / float(i6[0]) / ug;
	int most = 5.0f * mean < 32767.0f ? int(5.0f * mean) + 1 : 32767;
#if DRAWS
	uint many = i11[0] < 2 * SAMPLE ? uint(i11[0]) : uint(2 * SAMPLE);
#else
	uint many = sample_(uint(i6[0]));
#endif
	for (uint i = tid; i < many; i += GROUP) {
#if DRAWS
		uint r = uint(i10[i]);
#else
		uint r = spread_(i, uint(i6[0]));
#endif
		if (int(i5[uint(@at) + r]) != node) continue;
		int sh = (i4[r] << 16) >> 16, sg = within_(i4[r] >> 16, most);
		int a = int(i3[uint(f) * uint(@room) + r]) - low + 1;
		a = a < 0 ? 0 : a < NEAR ? a : NEAR - 1;
		for (int e = 0; e < 2; e++) {
			int b = cell_(int(i3[uint(then[e]) * uint(@room) + r]), ns[e]);
			adds(&h[((e * NEAR + a) * CELLS + b) * 2], sh);
			adds(&h[((e * NEAR + a) * CELLS + b) * 2 + 1], sg);
		}
	}
	SYNC;
	int bin = low - 1 + int(tid);
	part[tid] = 2.0f * NEVER;
	if (tid < NEAR - 1 && bin >= 0 && bin < n - 1) {
		float top[2] = {NEVER, NEVER};
		for (int e = 0; e < 2; e++) {
			int side[2][CELLS * 2];
			for (int q = 0; q < CELLS * 2; q++) { side[0][q] = 0; side[1][q] = 0; }
			for (int a = 0; a < NEAR; a++)
				for (int q = 0; q < CELLS * 2; q++) side[a <= int(tid) ? 0 : 1][q] += h[(e * NEAR + a) * CELLS * 2 + q];
			for (int w = 0; w < 2; w++) top[w] = most_(top[w], best_(side[w], uh, ug, lambda, least));
		}
		part[tid] = top[0] + top[1];
	}
	SYNC;
	if (tid != 0) return;
	int to = -1;
	float score = NEVER;
	for (int q = 0; q < NEAR - 1; q++) if (part[q] > score) { score = part[q]; to = q; }
	if (to < 0) return;
	bin = low - 1 + to;
	const GLOBAL int* v = &i9[(node * @d + f) * SLOTS * 2];
	int lh = 0, lg = 0, th = o1[2 * node], tg = o1[2 * node + 1];
	for (int b = 0; b <= bin; b++) { lh += v[2 * b]; lg += v[2 * b + 1]; }
	float hl = float(lh) * uh, hr = float(th - lh) * uh, min_ = fbits(@least);
	if (!(hl > 0.0f && hr > 0.0f && hl >= min_ && hr >= min_)) return;
	float la = fbits(@lambda), al = fbits(@alpha), de = fbits(@delta);
	// Alone it may gain nothing; the feature counts for what it adds.
	float own = score_(hl, float(lg) * ug, la, al, de) + score_(hr, float(tg - lg) * ug, la, al, de)
		- score_(float(th) * uh, float(tg) * ug, la, al, de);
	o0[node * 3] = f; o0[node * 3 + 1] = 2 * bin;
	o0[node * 3 + 2] = int(ubits(most_(own, (best - old) / share)));
	o1[4 * node] = lh; o1[4 * node + 1] = lg;
	o1[4 * node + 2] = th - lh; o1[4 * node + 3] = tg - lg;
	o2[@c * 4 + 2] = 1;
";

/// Notes whether the looks changed the tree, and so when to look again.
/// Buffers: waits.
const TURN: &str = "
	if (tid != 0) return;
	GLOBAL int* w = &o0[@c * 4];
	if (w[1] > 0) { w[1]--; return; }
	int next = 2 * w[0];
	w[0] = w[2] != 0 ? 0 : next < 1 ? 1 : next > 8 ? 8 : next;
	w[1] = w[0]; w[2] = 0; w[3]++;
";

/// Which child of a split a row of code `c` goes to.
const SIDE: &str = "DECL int side_(int c, int code, int cuts) {
	if (c <= (code >> 1)) return 0;
	return c == cuts + 1 && (code & 1) != 0 ? 0 : 1;
}
";

/// Moves the rows down a level, and counts each child's. Buffers: nodes,
/// slots; codes, tree, features, number of rows.
const STEP: &str = "
	SHARED int part[HEAP];
	SHARED int split[HEAP * 3];
	part[tid] = 0;
	int f = i1[tid * 3];
	split[tid * 3] = f; split[tid * 3 + 1] = i1[tid * 3 + 1];
	split[tid * 3 + 2] = f < 0 ? 0 : i2[2 * f];
	SYNC;
	int nodes = 1 << @level;
	uint first = bid * SPAN + tid * RUN;
	for (uint r = first; r < first + RUN; r++) {
		if (r >= uint(i3[0])) break;
		int nd = int(o0[uint(@at) + r]);
		if (nd < nodes) continue;
		f = split[nd * 3];
		if (f < 0) continue;
		int c = int(i0[uint(f) * uint(@room) + r]);
		nd = 2 * nd + side_(c, split[nd * 3 + 1], split[nd * 3 + 2]);
		o0[uint(@at) + r] = uchar(nd);
		adds(&part[nd], 1);
	}
	SYNC;
	if (part[tid] != 0) ADDG(&o1[HEAP + tid], part[tid]);
";

/// Gives the smaller child of every node a slot. Buffers: slots; tree.
const ASSIGN: &str = "
	SHARED int part[HEAP];
	int nodes = 1 << @level, node = int(tid), to = -1;
	if (node >= nodes && node < 2 * nodes && i0[(node >> 1) * 3] >= 0) {
		int own = o0[HEAP + node], other = o0[HEAP + (node ^ 1)];
		if (own < other || (own == other && (node & 1) == 0)) to = (node - nodes) >> 1;
	}
	o0[node] = to;
	part[tid] = to < 0 ? 0 : 1;
	SYNC;
	// A bit for each node of the level that has one.
	if (tid < 2) {
		uint has = 0;
		for (int q = 0; q < 32; q++) {
			int at = nodes + int(tid) * 32 + q;
			if (at < 2 * nodes && part[at] != 0) has |= 1u << q;
		}
		o0[2 * HEAP + tid] = int(has);
	}
";

/// Finds every row's leaf, and adds its statistics to the leaf's. Buffers:
/// places, whole; codes, tree, features, g, h, scale.
const PLACE: &str = "
	SHARED int part[HEAP * 2];
	SHARED int split[HEAP * 3];
	part[tid] = 0; part[HEAP + tid] = 0;
	int f = i1[tid * 3];
	split[tid * 3] = f; split[tid * 3 + 1] = i1[tid * 3 + 1];
	split[tid * 3 + 2] = f < 0 ? 0 : i2[2 * f];
	SYNC;
	uint first = bid * SPAN + tid * RUN, at = uint(@c) * uint(@stride);
	for (uint r = first; r < first + RUN; r++) {
		if (r >= uint(@n)) break;
		int nd = 1;
		for (int l = 0; l < @depth; l++) {
			f = split[nd * 3];
			if (f < 0) break;
			int c = int(i0[uint(f) * uint(@stride) + r]);
			nd = 2 * nd + side_(c, split[nd * 3 + 1], split[nd * 3 + 2]);
		}
		o0[at + r] = uchar(nd);
		float xg = i3[at + r] / i5[6];
		adds(&part[2 * nd], int(i4[at + r] / i5[5] + 0.5f));
		adds(&part[2 * nd + 1], int(xg < 0.0f ? xg - 0.5f : xg + 0.5f));
	}
	SYNC;
	for (uint i = tid; i < HEAP * 2; i += GROUP) {
		int v = part[i];
		if (v == 0) continue;
		ADDG(&o1[2 * i], v & 0xffff);
		ADDG(&o1[2 * i + 1], v >> 16);
	}
";

/// The leaves' values, which the scores get unless `adds` is 0, and the tree
/// for the CPU. Buffers: values, log; tree, sums, whole, scale.
const LEAF: &str = "
	int f = i0[tid * 3];
	float v = 0.0f;
	if (f == -1) {
#if DRAWS
		float h = (float(i2[tid * 4 + 1]) * 65536.0f + float(i2[tid * 4])) * i3[5];
		float g = (float(i2[tid * 4 + 3]) * 65536.0f + float(i2[tid * 4 + 2])) * i3[6];
#else
		float h = float(i1[tid * 2]) * i3[0], g = float(i1[tid * 2 + 1]) * i3[1];
#endif
		v = weight_(h, g, fbits(@lambda), fbits(@alpha), fbits(@cap)) * fbits(@eta);
	}
	o0[uint(@c) * HEAP + tid] = @adds != 0 ? v : 0.0f;
	uint at = (uint(@tree) * HEAP + tid) * 4;
	// Number 0 is no node: it tells whether the integers were too coarse.
	o1[at] = tid == 0 ? (i3[7] == 0.0f ? 0 : 1) : f;
	o1[at + 1] = f >= 0 ? i0[tid * 3 + 1] : 0;
	o1[at + 2] = f >= 0 ? i0[tid * 3 + 2] : 0;
	o1[at + 3] = int(ubits(v));
";

/// What `LOSS` stands for: `g` and `h` from the score `f` and target `y`,
/// or from the sum `all` of the scores' exponentials.
fn loss(grad: Grad) -> String {
    match grad {
        Grad::Squared => "g = f - y; h = 1.0f;".into(),
        Grad::Logistic(w) => format!(
            "float e = exp(f < 0.0f ? f : -f), far = 1.0f / (1.0f + e), near = e * far;
			float w = y > 0.5f ? {w:?}f : 1.0f;
			h = w * most_(far * near, 1e-16f);
			g = y > 0.5f ? -w * (f < 0.0f ? far : near) : (f < 0.0f ? near : far);"
        ),
        Grad::Softmax => "float p = exp(f - top) / all;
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

/// What a kernel is made of.
struct Text<'a> {
    outs: &'a [Ty],
    ins: &'a [Ty],
    /// The parameters' names, which `@` marks in the body.
    params: &'a [&'a str],
    body: &'a str,
}

impl Text<'_> {
    /// The source, with these constants beyond those of every kernel, and
    /// these helpers.
    fn source(&self, d: Dialect, consts: &str, helpers: &[&str]) -> String {
        let mut body = (self.body)
            .replace("ROUND\n", ROUND)
            .replace("GLOBAL", d.global())
            .replace("SHARED", d.shared())
            .replace("SYNC", d.sync());
        // Longer names first, for one may begin another.
        let mut names: Vec<_> = self.params.iter().enumerate().collect();
        names.sort_by_key(|(_, n)| std::cmp::Reverse(n.len()));
        for (i, n) in names {
            body = body.replace(&format!("@{n}"), &d.param(i));
        }
        let add = if d.lang == Lang::Metal {
            TREE_METAL
        } else {
            TREE_CUDA
        };
        let consts = format!(
            "#define GROUP {GROUP}\n#define HEAP {HEAP}\n#define SLOTS {SLOTS}\n\
             #define RUN {RUN}\n#define SPAN {SPAN}\n{consts}"
        );
        let mut all = vec![consts.as_str(), add];
        all.extend_from_slice(helpers);
        d.source(&all, self.outs, self.ins, self.params.len(), &body)
    }
}

fn source(d: Dialect, plan: &Plan, t: &Text<'_>) -> String {
    let look = &LOOK.replace(
        "THREAD ",
        if d.lang == Lang::Metal { "thread " } else { "" },
    );
    let consts = format!(
        "#define PASS {PASS}\n#define CELLS {CELLS}\n#define SAMPLE {SAMPLE}\n\
         #define SQUARE 32768\n#define LOOKS {LOOKS}\n#define PAIRS {PAIRS}\n#define NEAR (2 * SLOTS / CELLS + 3)\n\
         #define OUTPUTS {}\n#define DRAWS {}\n#define EVEN {}\n",
        plan.outputs,
        u8::from(plan.draw.is_some()),
        u8::from(plan.even),
    );
    let body = &(t.body).replace("{ LOSS }", &format!("{{ {} }}", loss(plan.grad)));
    Text { body, ..*t }.source(d, &consts, &[HELP, SIDE, look])
}

/// A parameter's or an extent's number, which [`Plan::fits`] keeps small.
fn int(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

fn bits(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

fn groups(threads: usize) -> u32 {
    u32::try_from(threads.div_ceil(GROUP)).unwrap_or(u32::MAX)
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
        use Ty::{Byte as B, F, I};
        let make = |outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
            let t = Text {
                outs,
                ins,
                params,
                body,
            };
            dev.compile(&source(dev.dialect(), plan, &t))
        };
        let crit = [
            "level", "d", "bins", "lambda", "alpha", "delta", "least", "gain",
        ];
        let (draws, even) = (plan.draw.is_some(), plan.even);
        // What only trees of one kind need.
        let only = |on: bool, outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
            if on {
                make(outs, ins, params, body)
            } else {
                Ok(0)
            }
        };
        let agree = [
            "level", "d", "depth", "lambda", "alpha", "delta", "least", "gain",
        ];
        Ok(Self {
            grad: make(&[F, F, F, F], &[F, B, F], &["n", "stride"], GRAD)?,
            rate: make(
                &[F, I, I, I, I, I, I],
                &[F, F, F],
                &["groups", "outputs", "c", "n", "want", "stride", "room"],
                RATE,
            )?,
            draw: if draws {
                let p = ["c", "n", "stride", "seed", "room", "share"];
                make(&[I, I, I, I, I], &[F, F, F], &p, DRAW)?
            } else {
                make(&[I, B], &[F, F, F], &["c", "n", "stride", "seed"], TAKE)?
            },
            gather: only(draws, &[B, B], &[B, I, I], &["room", "d", "stride"], GATHER)?,
            clear: make(&[I], &[], &["n"], CLEAR)?,
            hist: make(
                &[I],
                &[I, I, I, I, I],
                &["d", "tiles", "tile", "slots", "level", "room", "at"],
                HIST,
            )?,
            scan: if even {
                make(&[I, I, F], &[I, I, I, F], &crit, SCAN)?
            } else {
                make(&[I, I], &[I, I, I, F], &crit[..7], SCAN)?
            },
            ask: only(even, &[I], &[F], &["level", "d", "bins"], ASK)?,
            pick: if even {
                make(&[I, I], &[I, I, I, F], &agree, AGREE)?
            } else {
                make(&[I, I], &[I], &["level", "d", "gain"], PICK)?
            },
            step: make(&[B, I], &[B, I, I, I], &["level", "room", "at"], STEP)?,
            assign: make(&[I], &[I], &["level"], ASSIGN)?,
            place: only(
                draws,
                &[B, I],
                &[B, I, I, F, F, F],
                &["c", "n", "stride", "depth"],
                PLACE,
            )?,
            leaf: make(
                &[F, I],
                &[I, I, I, F],
                &["c", "tree", "lambda", "alpha", "cap", "eta", "adds"],
                LEAF,
            )?,
            pair: only(
                !even,
                &[I, F],
                &[B, I, B, I, I, I, I, F, I, I],
                &["level", "c", "m", "turns", "room", "at"],
                PAIR,
            )?,
            lead: only(
                !even,
                &[I],
                &[I, F, I, F, I],
                &["level", "c", "m", "lambda", "least"],
                LEAD,
            )?,
            refine: only(
                !even,
                &[I, I, I],
                &[I, F, I, B, I, B, I, I, F, I, I, I],
                &[
                    "level", "c", "m", "turns", "room", "at", "d", "lambda", "alpha", "delta",
                    "least",
                ],
                REFINE,
            )?,
            turn: only(!even, &[I], &[], &["c"], TURN)?,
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
        if !plan.fits()
            || codes.len() != n * d
            || cuts.len() != d
            || y.len() != n
            || start.len() != n * k
            || plan.order.iter().any(|&f| f >= d)
        {
            return Err(StatError::InvalidParameter("a table of another shape"));
        }
        let (stride, room) = (plan.stride(), plan.room());
        let nodes = 1 << plan.depth;
        let new = |words: usize| Mem::new(dev, words);
        // The words that hold bytes, with zeros past each column's rows.
        let mut all = new(words(stride * d))?;
        if stride == n {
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
        let mut score = new(stride * k)?;
        for (s, from) in (score.host_mut(stride * k)?.chunks_mut(stride)).zip(start.chunks(n)) {
            let (s, rest) = s.split_at_mut(n);
            s.copy_from_slice(from);
            rest.fill(0.0);
        }
        // No tree yet: every row at a leaf worth nothing.
        let mut place = new(words(stride) * k)?;
        place.host_mut(words(stride) * k)?.fill(0.0);
        let mut value = new(HEAP * k)?;
        value.host_mut(HEAP * k)?.fill(0.0);
        let (table, paired) = plan.lists();
        let mut lists = new(table.len())?;
        if !table.is_empty() {
            lists.write(&ints(&table))?;
        }
        let mut wait = new(k * 4)?;
        wait.write(&vec![0; k * 16])?;
        // Room for the pairs of the groups, the last one's too.
        let pairs = (paired * paired.saturating_sub(1) / 2).next_multiple_of(PAIRS);
        let draws = |words: usize| new(if plan.draw.is_some() { words } else { 1 });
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
            g: new(stride * k)?,
            h: new(stride * k)?,
            place,
            value,
            sizes: new(n.div_ceil(SPAN) * k * 6)?,
            scale: new(10)?,
            turns: table.len() / paired.max(1),
            lists,
            paired,
            wait,
            picked: draws(2 * SAMPLE)?,
            picks: new(1)?,
            grid: new(pairs * LOOKS * CELLS * CELLS * 2)?,
            seen: new(LOOKS * 4)?,
            leads: new(LOOKS * paired * (CELLS - 1) * 4)?,
            rows: draws(room)?,
            count: new(1)?,
            drawn: draws(words(room) * d)?,
            stats: new(room)?,
            node: draws(words(room))?,
            hist: new(nodes * d * SLOTS * 2)?,
            best: new(nodes * d * 6)?,
            gains: new(if plan.even {
                nodes / 2 * d * SLOTS * 2
            } else {
                1
            })?,
            tree: new(HEAP * 3)?,
            sums: new(HEAP * 2)?,
            slot: new(HEAP * 2 + 2)?,
            whole: new(HEAP * 4)?,
            log: new((BATCH + k) * HEAP * NODE)?,
            errors,
            done: 0,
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
        for c in 0..self.plan.outputs {
            self.tree(c, Self::seed(seed, c), true)?;
            self.done += 1;
        }
        Ok(())
    }

    /// What sets output `c`'s tree of a round apart.
    fn seed(round: u32, c: usize) -> i32 {
        let own = int(c).unsigned_abs().wrapping_mul(0x6A09_E667);
        round.wrapping_add(own).cast_signed()
    }

    /// Brings the scores up to date and takes the gradients.
    fn start(&mut self) -> Result<()> {
        let (n, stride) = (int(self.plan.rows), int(self.plan.stride()));
        let over = self.plan.rows.div_ceil(SPAN);
        launch(
            &*self.dev,
            self.k.grad,
            int(over).unsigned_abs(),
            &[
                self.score.written_from()?,
                self.g.written(),
                self.h.written(),
                self.sizes.written(),
                self.y.device()?,
                self.place.device()?,
                self.value.device()?,
            ],
            &[n, stride],
            &self.errors,
        )
    }

    /// Grows output `c`'s tree. Its leaves' values go into the scores, times the
    /// learning rate, unless not `adds`.
    fn tree(&mut self, c: usize, seed: i32, adds: bool) -> Result<()> {
        let p = &self.plan;
        let (dev, k, err) = (&*self.dev, &self.k, &self.errors);
        let (d, room, out) = (p.features, p.room(), int(c));
        let (n, stride) = (int(p.rows), int(p.stride()));
        let over = p.rows.div_ceil(SPAN);
        let crit = [p.lambda, p.alpha, p.max_delta].map(bits);
        let draws = p.draw.is_some();
        launch(
            dev,
            k.rate,
            1,
            &[
                self.scale.written(),
                self.count.written(),
                self.tree.written(),
                self.sums.written(),
                self.whole.written(),
                self.slot.written(),
                self.picks.written(),
                self.sizes.device()?,
                self.g.device()?,
                self.h.device()?,
            ],
            &[
                int(over),
                int(p.outputs),
                out,
                n,
                int(p.draw.unwrap_or(0)),
                stride,
                int(room),
            ],
            err,
        )?;
        let (g, h, scale) = (self.g.device()?, self.h.device()?, self.scale.device()?);
        // Where the nodes of this tree's rows start.
        let (codes, node, at) = if draws {
            let (rows, count) = (self.rows.written(), self.count.written());
            let (picked, picks) = (self.picked.written(), self.picks.written());
            let bufs = [
                rows,
                count,
                self.stats.written(),
                picked,
                picks,
                g,
                h,
                scale,
            ];
            // The share of the rows drawn that looks take.
            let share = SAMPLE as f32 / p.draw.unwrap_or(1).max(SAMPLE) as f32;
            let params = [out, n, stride, seed, int(room), bits(share)];
            launch(dev, k.draw, int(over).unsigned_abs(), &bufs, &params, err)?;
            let (codes, node) = (self.drawn.written(), self.node.written());
            let bufs = [codes, node, self.codes.device()?, rows, count];
            let params = [int(room), int(d), stride];
            launch(dev, k.gather, groups(room), &bufs, &params, err)?;
            (codes, node, 0)
        } else {
            let node = self.place.written_from()?;
            let bufs = [self.stats.written(), node, g, h, scale];
            let all = int(p.stride().div_ceil(SPAN)).unsigned_abs();
            launch(dev, k.draw, all, &bufs, &[out, n, stride, seed], err)?;
            (self.codes.device()?, node, c * p.stride())
        };
        let (stats, count) = (self.stats.device()?, self.count.device()?);
        let hist = self.hist.written();
        let (picked, picks) = (self.picked.device()?, self.picks.device()?);
        let (feats, best) = (self.feats.device()?, self.best.written());
        let (tree, sums, slot) = (
            self.tree.written(),
            self.sums.written(),
            self.slot.written(),
        );
        let cells = (d * SLOTS * 2) << p.depth;
        launch(
            dev,
            k.clear,
            groups(cells.div_ceil(RUN)),
            &[hist],
            &[int(cells)],
            err,
        )?;
        let tiles = room.div_ceil(TILE);
        let tile = room.div_ceil(tiles).next_multiple_of(SPAN);
        // Only two splits and more need a look, and rows enough for it.
        let looked = self.paired > 1 && p.depth > 1 && p.rows >= 4096 && !p.even;
        for level in 0..p.depth {
            let slots = (1usize << level).div_ceil(2);
            let passes = slots.div_ceil(PASS);
            let l = int(level);
            let params = [
                int(d),
                int(tiles),
                int(tile),
                int(slots.min(PASS)),
                l,
                int(room),
                int(at),
            ];
            let all = int(d * tiles * passes).unsigned_abs();
            launch(
                dev,
                k.hist,
                all,
                &[hist, codes, stats, node, slot, count],
                &params,
                err,
            )?;
            let (least, floor) = (bits(p.min_child_weight), bits(p.min_gain));
            let mut params = [
                l,
                int(d),
                int(self.bins),
                crit[0],
                crit[1],
                crit[2],
                least,
                floor,
            ];
            let (scans, all) = (groups(d << level), groups(1 << level));
            if p.even {
                let gains = self.gains.written();
                let bufs = [hist, best, gains, feats, slot, tree, scale];
                launch(dev, k.scan, scans, &bufs, &params, err)?;
                let some = int(d).unsigned_abs();
                launch(dev, k.ask, some, &[best, gains], &params[..3], err)?;
                params[2] = int(p.depth);
                let bufs = [tree, sums, best, hist, feats, scale];
                launch(dev, k.pick, all, &bufs, &params, err)?;
            } else {
                let bufs = [hist, best, feats, slot, tree, scale];
                launch(dev, k.scan, scans, &bufs, &params[..7], err)?;
                let bufs = [tree, sums, best];
                launch(dev, k.pick, all, &bufs, &[l, int(d), floor], err)?;
            }
            if looked && level < LOOKS && level + 1 < p.depth {
                let (grid, seen, leads) = (
                    self.grid.written(),
                    self.seen.written(),
                    self.leads.written(),
                );
                let wait = self.wait.written_from()?;
                let lists = self.lists.device()?;
                let (m, turns) = (self.paired, int(self.turns));
                let bufs = [
                    grid, seen, codes, stats, node, count, wait, lists, feats, scale, picked, picks,
                ];
                let params = [l, out, int(m), turns, int(room), int(at)];
                let all = int((m * (m - 1) / 2).div_ceil(PAIRS)).unsigned_abs();
                launch(dev, k.pair, all, &bufs, &params, err)?;
                let bufs = [leads, grid, seen, wait, scale, sums];
                let least = bits(p.min_child_weight);
                let params = [l, out, int(m), crit[0], least];
                let all = groups((m * (CELLS - 1)) << level);
                launch(dev, k.lead, all, &bufs, &params, err)?;
                let bufs = [
                    tree, sums, wait, leads, seen, lists, codes, stats, node, count, feats, scale,
                    hist, picked, picks,
                ];
                let params = [
                    l,
                    out,
                    int(m),
                    turns,
                    int(room),
                    int(at),
                    int(d),
                    crit[0],
                    crit[1],
                    crit[2],
                    least,
                ];
                launch(dev, k.refine, 1 << level, &bufs, &params, err)?;
            }
            // The rows drawn stay above the leaves; all rows end there.
            if !draws || level + 1 < p.depth {
                let bufs = [node, slot, codes, tree, feats, count];
                let all = int(room.div_ceil(SPAN)).unsigned_abs();
                launch(dev, k.step, all, &bufs, &[l, int(room), int(at)], err)?;
            }
            if level + 1 < p.depth {
                launch(dev, k.assign, 1, &[slot, tree], &[l + 1], err)?;
            }
        }
        if looked {
            launch(dev, k.turn, 1, &[self.wait.written_from()?], &[out], err)?;
        }
        let whole = self.whole.written();
        if draws {
            let bufs = [
                self.place.written_from()?,
                whole,
                self.codes.device()?,
                tree,
                feats,
                g,
                h,
                scale,
            ];
            let params = [out, n, stride, int(p.depth)];
            launch(dev, k.place, int(over).unsigned_abs(), &bufs, &params, err)?;
        }
        let bufs = [
            self.value.written_from()?,
            self.log.written(),
            tree,
            sums,
            whole,
            scale,
        ];
        let params = [
            out,
            int(self.done),
            crit[0],
            crit[1],
            bits(p.cap),
            bits(if adds { p.learning_rate } else { 1.0 }),
            i32::from(adds),
        ];
        launch(dev, k.leaf, 1, &bufs, &params, err)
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

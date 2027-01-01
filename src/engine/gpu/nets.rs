//! The networks of a model for tables, trained side by side on a GPU.
//!
//! The networks and their steps are those of the CPU's (`ml::dense` and
//! `ml::knots`), which trains one on each core. A GPU has too much room for
//! one network of a few thousand weights, so all of them take each step at
//! once, every kernel and product going over all networks. Nothing waits for
//! the CPU, which only says which rows come next.
//!
//! A row of the inputs of a layer ends in a 1, and the weights that meet it are
//! the layer's biases. So products of matrices do for these what they do for
//! the other weights.

use super::cores::Cores;
use super::dialect::{Ty, GROUP};
use super::gemm::Matrix;
use super::mem::{bring, launch, Mem};
use super::text::{bits, bytes, int, matrix, source, Text, Times};
use super::whole::{Shape, Whole};
use super::{opened, Device, Driver};
use crate::error::{Result, StatError};
use crate::map::bytes_of;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// The most knots of a column.
pub(crate) const KNOTS: usize = 17;
/// Rows whose slopes one thread sums up.
const CUT: usize = 128;
/// The most rows of weights that are turned together, and the most numbers in
/// them for which a group's own memory has room.
const BLOCK: usize = 32;
const NEAR: usize = 2048;

/// What bends columns, and SiLU.
pub(super) const HELP: &str = "
#define LOW -40.0f
DECL float gate_(float x) { return x > LOW ? 1.0f / (1.0f + exp(-x)) : 0.0f; }
DECL V4 gate4(V4 z) { ALL(i, 4) z[i] = gate_(z[i]); return z; }
DECL V4 slope4(V4 g, V4 y) { ALL(i, 4) g[i] = g[i] + y[i] * (1.0f - g[i]); return g; }
";

/// How the rows of a step enter the networks: places in columns that bend, the
/// lines there for others. Buffers: inputs; the table, the rows told, lines.
const ENTER: &str = "
	uint d = uint(@d), c = gid % d, at = gid / d;
	if (at >= uint(@nets) * uint(@rows)) return;
	int net = int(at) / @rows, row = int(at) % @rows;
	float x = i0[uint(i1[@first + net * @each + row]) * d + c];
	if (net >= @bent || int(c) >= @bend) {
		int k = least_(int(x), KNOTS - 2);
		uint line = ((net < @bent ? 0u : d) + c) * KNOTS + uint(k);
		x = i2[line] + (x - float(k)) * (i2[line + 1u] - i2[line]);
	}
	o0[at * (d + 1u) + c] = x;
";

/// What the first layer computes with: the values at the knots of columns that
/// bend, and the other columns' weights. Buffers: values, weights; all weights,
/// lines and pieces, where columns' knots start.
const TABLE: &str = "
	uint n = uint(@out), j = gid % n, at = gid / n, wide = uint(@d) + 1u;
	uint own = uint(@bent * @bend);
	if (at < own) {
		uint net = at / uint(@bend), c = at % uint(@bend);
		int from = i2[c], pieces = i2[c + 1u] - from - 1;
		uint line = c * KNOTS, piece = (2u * uint(@d) + 2u * c) * KNOTS - 2u * c;
		uint w = uint(@bends) + (net * uint(@pieces) + uint(from) - c) * n + j;
		uint to = (net * uint(@cells) + uint(from)) * n + j;
		float l = i0[(net * wide + c) * n + j], v = i1[line] * l;
		EACH(k, pieces) v -= i1[piece + uint(2 * k)] * i1[piece + uint(2 * k + 1)] * i0[w + uint(k) * n];
		o0[to] = v;
		EACH(k, pieces) {
			v += (i1[line + uint(k + 1)] - i1[line + uint(k)]) * l;
			v += i1[piece + uint(2 * k + 1)] * i0[w + uint(k) * n];
			o0[to + uint(k + 1) * n] = v;
		}
		return;
	}
	at -= own;
	if (at >= uint(@nets) * wide) return;
	bool bends = int(at / wide) < @bent && int(at % wide) < @bend;
	o1[at * n + j] = bends ? 0.0f : i0[at * n + j];
";

/// What a layer says, once the columns that bend are added, and its slopes.
/// Buffers: the next layer's inputs, slopes; sums, the first layer's inputs,
/// values at the knots, where columns' knots start.
const BEND: &str = "
	int n = @out, vs = (n + 3) / 4, at = int(gid) / vs, v = 4 * (int(gid) % vs);
	if (at >= @nets * @rows) return;
	V4 z = some4(i0, at * n + v, n - v);
	int net = at / @rows;
	if (net < @bent) {
		EACH(c, @bend) {
			float x = i1[at * (@d + 1) + c];
			int k = int(x), of = (net * @cells + i3[c] + k) * n + v;
			V4 a = some4(i2, of, n - v), b = some4(i2, of + n, n - v);
			x -= float(k);
			ALL(j, 4) z[j] += a[j] + x * (b[j] - a[j]);
		}
	}
	V4 g = gate4(z), y = mul4(z, g);
	keep4(o0, at * (n + 1) + v, n - v, y);
	keep4(o1, at * n + v, n - v, slope4(g, y));
";

/// The loss's slopes by the networks' answers, which they take the place of.
/// Buffers: answers; rows told, targets.
const SLOPES: &str = "
	uint k = uint(@out);
	if (gid >= uint(@nets) * uint(@rows)) return;
	int net = int(gid) / @rows, row = int(gid) % @rows;
	int y = i1[i0[@first + net * @each + row]];
	uint at = gid * k;
	float by = 1.0f / float(@rows), v = o0[at];
#if KIND == 0
	o0[at] = 2.0f * (v - fbits(y)) * by;
#elif KIND == 1
	o0[at] = (exp(v) - fbits(y)) * by;
#else
	float top = v, all = 0.0f;
	EACH(j, @out) top = o0[at + uint(j)] > top ? o0[at + uint(j)] : top;
	EACH(j, @out) all += exp(o0[at + uint(j)] - top);
	EACH(j, @out) o0[at + uint(j)] = (exp(o0[at + uint(j)] - top) / all - (j == y ? 1.0f : 0.0f)) * by;
#endif
";

/// The sum of the losses over some rows, a network for each group. Buffers:
/// losses; answers, rows, targets.
const LOSS: &str = "
	SHARED float part[GROUP];
	float sum = 0.0f;
	for (int row = int(tid); row < @rows; row += GROUP) {
		uint at = (bid * uint(@rows) + uint(row)) * uint(@out);
		int y = i2[i1[@first + row]];
		float v = i0[at];
#if KIND == 0
		sum += (v - fbits(y)) * (v - fbits(y));
#elif KIND == 1
		sum += exp(v) - fbits(y) * v;
#else
		float top = v, all = 0.0f;
		EACH(j, @out) top = i0[at + uint(j)] > top ? i0[at + uint(j)] : top;
		EACH(j, @out) all += exp(i0[at + uint(j)] - top);
		sum += log(all) - (i0[at + uint(y)] - top);
#endif
	}
	part[tid] = sum;
	SYNC;
	if (tid == 0) {
		EACH(i, GROUP - 1) sum += part[i + 1];
		o0[bid * uint(@parts) + uint(@part)] = sum;
	}
";

/// The slopes by what a layer puts out from those by the inputs of the next.
/// Buffers: slopes; those by inputs, the layer's own.
const BACK: &str = "
	int n = @out, vs = (n + 3) / 4, at = int(gid) / vs, v = 4 * (int(gid) % vs);
	if (at >= @nets * @rows) return;
	V4 a = some4(i0, at * (n + 1) + v, n - v), b = some4(i1, at * n + v, n - v);
	keep4(o0, at * n + v, n - v, mul4(a, b));
";

/// The slopes by the values at the knots, over a part of the rows each.
/// Buffers: sums; the first layer's inputs, slopes, where columns' knots start.
const BEHIND: &str = "
	int n = @out, vs = (n + 3) / 4, at = int(gid) / vs, v = 4 * (int(gid) % vs);
	if (at >= @bent * @bend * @parts) return;
	int c = at % @bend, own = at / @bend, q = own % @parts, net = own / @parts;
	int to = least_(@rows, (q + 1) * CUT), from = i2[c], knots = i2[c + 1] - from;
	V4 all[KNOTS];
	EACH(k, KNOTS) all[k] = all4(0.0f);
	for (int row = q * CUT; row < to; row++) {
		int of = net * @rows + row;
		float x = i0[of * (@d + 1) + c];
		V4 y = some4(i1, of * n + v, n - v);
		int k = int(x);
		x -= float(k);
		all[k] = mad4(all[k], 1.0f - x, y);
		all[k + 1] = mad4(all[k + 1], x, y);
	}
	EACH(k, knots) keep4(o0, (own * @cells + from + k) * n + v, n - v, all[k]);
";

/// The gradient by the weights of columns that bend. Buffers: gradient by the
/// lines' weights, each network's `each` on from that of the one before, and by
/// all; sums, lines and pieces, where columns' knots start.
const GATHER: &str = "
	int n = @out, vs = (n + 3) / 4, at = int(gid) / vs, v = 4 * (int(gid) % vs);
	if (at >= @bent * @bend) return;
	int net = at / @bend, c = at % @bend, from = i2[c], knots = i2[c + 1] - from;
	int line = c * KNOTS, piece = (2 * @d + 2 * c) * KNOTS - 2 * c;
	V4 cell[KNOTS], along = all4(0.0f), all = along;
	EACH(k, knots) {
		V4 s = all4(0.0f);
		EACH(q, @parts) s = mad4(s, 1.0f, some4(i0, ((net * @parts + q) * @cells + from + k) * n + v, n - v));
		cell[k] = s;
		along = mad4(along, i1[line + k], s);
		all = mad4(all, 1.0f, s);
	}
	keep4(o0, net * @each + c * n + v, n - v, along);
	int to = @bends + (net * @pieces + from - c) * n + v;
	V4 after = all;
	EACH(k, knots - 1) {
		float mean = i1[piece + 2 * k], by = i1[piece + 2 * k + 1];
		V4 s;
		ALL(j, 4) {
			after[j] -= cell[k][j];
			s[j] = by * (after[j] - mean * all[j]);
		}
		keep4(o1, to + k * n, n - v, s);
	}
";

/// Moves a block of weights for each group, as `ml::dense::Moved` does: by
/// their momentum, turned into the nearest matrix whose rows are at right
/// angles and of length 1, about. Buffers: weights, momentum, and room that
/// far blocks take: that of the other weights' second moments and of the
/// gradient; blocks, the gradient's parts if it has any.
///
/// Rows and columns go by in fours, with zeros where there are none, so that a
/// thread works out sixteen numbers from what it reads.
const TURN: &str = "
	SHARED V4 gram[BLOCK * BLOCK / 4];
	SHARED V4 twice[BLOCK * BLOCK / 4];
	SHARED float part[GROUP];
#if FAR
#define GET(t, row, v) ((row) < k ? some4((t) % 2 == 0 ? o2 : o3, at + (row) * n + 4 * (v), n - 4 * (v)) : all4(0.0f))
#define PUT(t, row, v, a) if ((row) < k) keep4((t) % 2 == 0 ? o2 : o3, at + (row) * n + 4 * (v), n - 4 * (v), a)
#else
	SHARED V4 room[2 * (NEAR / 4)];
#define GET(t, row, v) room[(t) % 2 * (NEAR / 4) + (row) * vs + (v)]
#define PUT(t, row, v, a) room[(t) % 2 * (NEAR / 4) + (row) * vs + (v)] = a
#endif
	if (int(bid) >= @blocks) return;
	int own = int(tid), at = i0[6 * bid], k = i0[6 * bid + 1], n = i0[6 * bid + 2];
	int from = i0[6 * bid + 4] * @parts * @wide + i0[6 * bid + 5];
	int us = (k + 3) / 4, vs = (n + 3) / 4;
	float rate = fbits(@rate) * fbits(i0[6 * bid + 3]), keep = fbits(@keep);
	for (int i = own; i < k * vs; i += GROUP) {
		int v = 4 * (i % vs), to = i / vs * n + v;
		V4 g = all4(0.0f);
		if (@parts == 0) g = some4(o3, at + to, n - v);
		EACH(q, @parts) g = mad4(g, 1.0f, some4(i1, from + q * @wide + to, n - v));
		V4 m = mad4(g, MOMENTUM, some4(o1, at + to, n - v));
		keep4(o1, at + to, n - v, m);
		PUT(0, i / vs, i % vs, mad4(g, MOMENTUM, m));
	}
#if !FAR
	for (int i = k * vs + own; i < 4 * us * vs; i += GROUP) room[i] = all4(0.0f);
#endif
	SYNC_ALL;
	bool on = true;
	EACH(t, 3) {
		for (int i = own; i < us * us; i += GROUP) {
			int r = 4 * (i / us), c = 4 * (i % us);
			V4 s[4];
			ALL(b, 4) s[b] = all4(0.0f);
			EACH(v, vs) {
				V4 x[4], y[4];
				ALL(b, 4) {
					x[b] = GET(t, r + b, v);
					y[b] = GET(t, c + b, v);
				}
				ALL(b, 4) ALL(j, 4) s[b][j] = dot4(s[b][j], x[b], y[j]);
			}
			ALL(b, 4) gram[(r + b) * us + c / 4] = s[b];
		}
		SYNC;
		float root = 1.0f;
		if (t == 0) {
			float s = 0.0f, top = 0.0f;
			if (own < k) EACH(v, us) ALL(j, 4) {
				float x = gram[own * us + v][j];
				s += x < 0.0f ? -x : x;
			}
			part[tid] = s;
			SYNC;
			EACH(i, k) top = part[i] > top ? part[i] : top;
			on = top > 1e-30f && top < 1e30f;
			float by = on ? 1.0f / top : 0.0f;
			root = sqrt(by);
			SYNC;
			for (int i = own; i < 4 * us * us; i += GROUP) gram[i] = mul4(gram[i], all4(by));
			SYNC;
		}
		for (int i = own; i < us * us; i += GROUP) {
			int r = 4 * (i / us), c = i % us;
			V4 s[4];
			ALL(b, 4) s[b] = all4(0.0f);
			EACH(l, us) {
				V4 x[4], y[4];
				ALL(b, 4) {
					x[b] = gram[(r + b) * us + l];
					y[b] = gram[(4 * l + b) * us + c];
				}
				ALL(b, 4) ALL(j, 4) s[b] = mad4(s[b], x[b][j], y[j]);
			}
			ALL(b, 4) twice[(r + b) * us + c] = s[b];
		}
		SYNC;
		float a = t == 0 ? A0 : t == 1 ? A1 : A2, b = t == 0 ? B0 : t == 1 ? B1 : B2, c = t == 0 ? C0 : t == 1 ? C1 : C2;
		for (int i = own; i < 4 * us * us; i += GROUP) {
			int row = i / us;
			V4 x = gram[i], y = twice[i];
			ALL(j, 4) x[j] = root * (c * y[j] + b * x[j] + (4 * (i % us) + j == row ? a : 0.0f));
			gram[i] = x;
		}
		SYNC;
		for (int i = own; i < us * vs; i += GROUP) {
			int r = 4 * (i / vs), v = i % vs;
			V4 s[4];
			ALL(b, 4) s[b] = all4(0.0f);
			EACH(l, us) {
				V4 x[4], y[4];
				ALL(b, 4) {
					x[b] = gram[(r + b) * us + l];
					y[b] = GET(t, 4 * l + b, v);
				}
				ALL(b, 4) ALL(j, 4) s[b] = mad4(s[b], x[b][j], y[j]);
			}
			ALL(b, 4) { PUT(t + 1, r + b, v, s[b]); }
		}
		SYNC_ALL;
	}
	for (int i = own; i < k * vs; i += GROUP) {
		int v = 4 * (i % vs), to = at + i / vs * n + v;
		V4 w = some4(o0, to, n - v), x = GET(3, i / vs, i % vs);
		ALL(j, 4) w[j] = w[j] * keep - (on ? rate * x[j] : 0.0f);
		keep4(o0, to, n - v, w);
	}
";

/// Moves the other weights by AdamW: those of the last layer, all biases and
/// what bends columns. Buffers: weights, moments; gradient, layers, the
/// gradient's parts if it has any, but for what bends columns.
const MOVE: &str = "
	if (gid >= uint(@all)) return;
	float rate = fbits(@bend), keep = fbits(@fall), g = 0.0f;
	if (gid < uint(@bends)) {
		int l = 0, own = 0;
		while (l + 1 < @layers && gid >= uint(i1[3 * (l + 1)])) {
			own += i1[3 * l + 1] * i1[3 * l + 2];
			l++;
		}
		int out = i1[3 * l + 1], rows = i1[3 * l + 2], at = int(gid) - i1[3 * l];
		int row = at / out % rows;
		bool bias = row + 1 == rows;
		if (!bias && l + 1 < @layers) return;
		rate = fbits(@rate);
		keep = bias ? 1.0f : fbits(@keep);
		own += at / (out * rows) * @parts * @wide + at % (out * rows);
		EACH(q, @parts) g += i2[own + q * @wide];
	}
	if (@parts == 0 || gid >= uint(@bends)) g = i0[gid];
	float m = FIRST * o1[gid] + (1.0f - FIRST) * g;
	float v = SECOND * o2[gid] + (1.0f - SECOND) * g * g;
	o1[gid] = m;
	o2[gid] = v;
	o0[gid] = o0[gid] * keep - rate * m / sqrt(v * fbits(@root) + 1e-16f);
";

/// What the networks learn, a number for each row of the table.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Goal<'a> {
    /// The mean of the squares of what is missing.
    Squares(&'a [f32]),
    /// Counts, of which the answer is the logarithm of the mean.
    Counts(&'a [f32]),
    /// Classes, each with an answer.
    Classes(&'a [usize]),
}

impl Goal<'_> {
    pub(super) fn kind(&self) -> usize {
        match self {
            Goal::Squares(_) => 0,
            Goal::Counts(_) => 1,
            Goal::Classes(_) => 2,
        }
    }
}

/// How steps move the weights, as `ml::dense` has it: the shares of momentum
/// that they keep, and the polynomials that turn it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ways {
    pub momentum: f32,
    pub betas: [f32; 2],
    pub turns: [[f32; 3]; 3],
}

/// Rows that are asked for together.
pub(super) const LOT: usize = 32;

/// Writes something of rows of the table, a number for each column.
pub(crate) type Enter<'a> = dyn Fn(&[u32], &mut [f32]) + Sync + 'a;

/// How a column's numbers become the places at which it enters: which column of
/// the table it is, and of each of its pieces where it starts and one over its
/// length.
#[derive(Clone, Debug)]
pub(crate) struct Marks {
    pub column: usize,
    pub pieces: Vec<[f32; 2]>,
}

/// What is trained, and on what.
#[derive(Clone)]
pub(crate) struct Plan<'a> {
    /// Writes how rows enter.
    pub enter: &'a Enter<'a>,
    /// Writes their numbers, as far as these are from one near the middle of
    /// their column. If there is room for more than a number for each column, it
    /// leaves the last of each row. The columns are in the table's order, and
    /// `marks` in that in which they enter.
    pub numbers: &'a Enter<'a>,
    pub marks: Vec<Marks>,
    pub columns: usize,
    pub goal: Goal<'a>,
    /// Networks, and those of them, the first, in which columns bend.
    pub networks: usize,
    pub bent: usize,
    /// Where the knots of each column that bends start, and the end of the
    /// last. Those columns are the first.
    pub cells: &'a [usize],
    /// The columns' lines at their knots, for networks with bends and without.
    pub lines: [Vec<[f32; KNOTS]>; 2],
    /// Each piece's mean and one over its deviation, by column that bends.
    pub pieces: Vec<[[f32; 2]; KNOTS - 1]>,
    /// The layers' outputs.
    pub outs: &'a [usize],
    /// By layer but the last, what the rates of its weights are multiplied by
    /// in networks with bends and without.
    pub by: Vec<[f32; 2]>,
    pub ways: Ways,
    pub batch: usize,
    /// Whether steps are told their rows even where a device can put them in
    /// orders of its own, and for how many steps at a time they are.
    pub told: bool,
    pub steps: usize,
    /// The rows that all networks hold back, and how many of them have their
    /// losses summed up together.
    pub held: &'a [u32],
    pub part: usize,
}

/// A step's rates and what the weights are multiplied by: of the turned
/// weights, of what bends columns, of the last layer; and the rate of biases.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rates {
    pub turned: [f32; 2],
    pub bends: [f32; 2],
    pub last: [f32; 2],
    /// One over what the second moments fall short of by starting from 0. What
    /// the first do is in the rates.
    pub root: f32,
}

struct Kernels {
    enter: u64,
    table: u64,
    bend: u64,
    /// For each kind of goal.
    slopes: [u64; 3],
    loss: [u64; 3],
    back: u64,
    behind: u64,
    gather: u64,
    /// For blocks that fit a group's memory, and others.
    turn: [u64; 2],
    step: u64,
    times: Times,
}

/// The kernels compiled so far, which live as long as the program.
type Kept = Vec<(Arc<dyn Driver>, Arc<Kernels>)>;
static KEPT: Mutex<Kept> = Mutex::new(Vec::new());

impl Kernels {
    fn kept(dev: &Arc<dyn Driver>, ways: &Ways) -> Result<Arc<Self>> {
        let mut all = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(k) = all.iter().find(|k| Arc::ptr_eq(&k.0, dev)) {
            return Ok(Arc::clone(&k.1));
        }
        let k = Arc::new(Self::new(&**dev, ways)?);
        all.push((Arc::clone(dev), Arc::clone(&k)));
        Ok(k)
    }

    fn new(dev: &dyn Driver, ways: &Ways) -> Result<Self> {
        use Ty::{F, I};
        let Ways {
            momentum,
            betas: [first, second],
            turns: [[a0, b0, c0], [a1, b1, c1], [a2, b2, c2]],
        } = ways;
        let consts = format!(
            "#define KNOTS {KNOTS}\n#define CUT {CUT}\n#define BLOCK {BLOCK}\n#define NEAR {NEAR}\n\
             #define MOMENTUM {momentum:?}f\n#define FIRST {first:?}f\n#define SECOND {second:?}f\n\
             #define A0 {a0:?}f\n#define B0 {b0:?}f\n#define C0 {c0:?}f\n\
             #define A1 {a1:?}f\n#define B1 {b1:?}f\n#define C1 {c1:?}f\n\
             #define A2 {a2:?}f\n#define B2 {b2:?}f\n#define C2 {c2:?}f\n"
        );
        let make = |own: &str, outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
            let t = Text {
                outs,
                ins,
                params,
                body,
            };
            dev.compile(&source(dev.dialect(), &[&consts, own, HELP], &t))
        };
        let goals = |f: &dyn Fn(&str) -> Result<u64>| -> Result<[u64; 3]> {
            Ok([
                f("#define KIND 0\n")?,
                f("#define KIND 1\n")?,
                f("#define KIND 2\n")?,
            ])
        };
        let first = &[
            "nets", "bent", "bend", "d", "out", "pieces", "bends", "cells",
        ];
        let turn = |far: &str| {
            let params = &["blocks", "rate", "keep", "parts", "wide"];
            make(far, &[F, F, F, F], &[I, F], params, TURN)
        };
        Ok(Self {
            enter: make(
                "",
                &[F],
                &[F, I, F],
                &["nets", "rows", "bent", "bend", "d", "first", "each"],
                ENTER,
            )?,
            table: make("", &[F, F], &[F, F, I], first, TABLE)?,
            bend: make(
                "",
                &[F, F],
                &[F, F, F, I],
                &["nets", "rows", "out", "bent", "bend", "d", "cells"],
                BEND,
            )?,
            slopes: goals(&|kind| {
                let params = &["nets", "rows", "out", "first", "each"];
                make(kind, &[F], &[I, I], params, SLOPES)
            })?,
            loss: goals(&|kind| {
                let params = &["rows", "out", "first", "parts", "part"];
                make(kind, &[F], &[F, I, I], params, LOSS)
            })?,
            back: make("", &[F], &[F, F], &["nets", "rows", "out"], BACK)?,
            behind: make(
                "",
                &[F],
                &[F, F, I],
                &["rows", "out", "bent", "bend", "d", "cells", "parts"],
                BEHIND,
            )?,
            gather: make(
                "",
                &[F, F],
                &[F, F, I],
                &[
                    "bent", "bend", "d", "out", "pieces", "bends", "cells", "parts", "each",
                ],
                GATHER,
            )?,
            turn: [turn("#define FAR 0\n")?, turn("#define FAR 1\n")?],
            step: make(
                "",
                &[F, F, F],
                &[F, I, F],
                &[
                    "all", "bends", "layers", "bend", "fall", "rate", "keep", "root", "parts",
                    "wide",
                ],
                MOVE,
            )?,
            times: Times::new(dev, &[[F; 3]])?,
        })
    }
}

/// A layer of all networks.
struct Layer {
    /// Its inputs but for the 1, and its outputs.
    inp: usize,
    out: usize,
    /// Where its weights start.
    at: usize,
    /// The inputs, which end in a 1.
    x: Mem,
    /// The slopes of its outputs by their sums, but for the last layer.
    slope: Mem,
}

/// Networks that learn on a device.
pub(crate) enum Nets {
    /// Small ones, on one with tensor cores.
    Small(Box<Cores>),
    Any(Box<Wide>),
}

/// Networks of any size.
pub(crate) struct Wide {
    dev: Arc<dyn Driver>,
    k: Arc<Kernels>,
    networks: usize,
    /// The networks in which columns bend, and those columns.
    bent: usize,
    bend: usize,
    columns: usize,
    /// All knots of the columns that bend.
    cells: usize,
    kind: usize,
    batch: usize,
    /// The table, the columns' lines and pieces and where their knots start,
    /// and the targets.
    xs: Mem,
    curves: Mem,
    starts: Mem,
    goal: Mem,
    /// The rows that the steps told take, how many they are, and those of the
    /// steps done. The other memory is that of the steps told before, which may
    /// still run.
    takes: [Mem; 2],
    told: usize,
    done: usize,
    /// The rows held back, the losses of each part of them, and the parts.
    held: Mem,
    many: usize,
    part: usize,
    losses: Mem,
    layers: Vec<Layer>,
    /// The weights by layer and network, then those of the pieces. Their
    /// gradient and moments lie as they do.
    w: Mem,
    g: Mem,
    first: Mem,
    second: Mem,
    /// Where the pieces' weights start.
    bends: usize,
    /// What the first layer computes with.
    table: Mem,
    direct: Mem,
    /// A layer's sums, the slopes by its inputs and by its outputs.
    sums: Mem,
    back: Mem,
    slopes: [Mem; 2],
    /// Sums of slopes by the values at knots.
    parts: Mem,
    /// Of near and far blocks how many there are and where: the first weight,
    /// rows, columns, what their rate is multiplied by, the network and the
    /// first weight among its own.
    blocks: [(usize, Mem); 2],
    /// By layer where its weights start, its outputs and rows of weights.
    sections: Mem,
    /// What takes them through a step whole, if they are small.
    whole: Option<Whole>,
    errors: Mem,
}

const SHAPE: StatError = StatError::InvalidParameter("a network of another shape");
const UNTOLD: StatError = StatError::InvalidParameter("no rows told");

impl Plan<'_> {
    /// Whether it is one, with networks that start like that. Returns the rows of
    /// the table.
    fn check(&self, start: &[Vec<f32>]) -> Result<usize> {
        let (d, bend) = (self.columns, self.cells.len().saturating_sub(1));
        let rows = match self.goal {
            Goal::Squares(y) | Goal::Counts(y) => y.len(),
            Goal::Classes(y) => y.len(),
        };
        let marked = |m: &Marks| m.column < d && (1..KNOTS).contains(&m.pieces.len());
        let one = self.lines.iter().all(|l| l.len() == d)
            && self.pieces.len() == bend
            && self.marks.len() == d
            && self.marks.iter().all(marked);
        let short = |c: &[usize]| c[0] < c[1] && c[1] - c[0] <= KNOTS;
        let answers = self.outs.last().copied().unwrap_or(0);
        if d == 0
            || bend > d
            || self.bent > self.networks
            || self.networks == 0
            || start.len() != self.networks
            || self.outs.len() < 2
            || self.outs.contains(&0)
            || self.by.len() + 1 != self.outs.len()
            || !one
            || !self.cells.windows(2).all(short)
            || self.batch == 0
            || self.part == 0
            || self.part > self.batch
            || self.held.iter().any(|&r| r as usize >= rows)
            // The kernels believe what they are told.
            || matches!(self.goal, Goal::Classes(y) if y.iter().any(|&c| c >= answers))
        {
            return Err(SHAPE);
        }
        Ok(rows)
    }
}

impl Nets {
    /// Brings a table and networks to a device. `start` has the weights of each
    /// as `ml::dense` keeps them.
    pub fn new(device: Device, plan: &Plan<'_>, start: &[Vec<f32>]) -> Result<Self> {
        Self::over(&opened(device)?, plan, start)
    }

    pub(super) fn over(dev: &Arc<dyn Driver>, plan: &Plan<'_>, start: &[Vec<f32>]) -> Result<Self> {
        let rows = plan.check(start)?;
        Ok(match Cores::new(dev, plan, rows, start)? {
            Some(small) => Self::Small(Box::new(small)),
            None => Self::Any(Box::new(Wide::new(dev, plan, rows, start)?)),
        })
    }

    /// Whether the device puts the rows in orders of its own, and need not be
    /// told them.
    pub fn shuffles(&self) -> bool {
        matches!(self, Self::Small(n) if n.shuffles())
    }

    /// Has it do so for the steps of an epoch. `key` chooses the orders.
    pub fn shuffle(&mut self, key: u64) -> Result<()> {
        match self {
            Self::Small(n) => n.shuffle(key),
            Self::Any(_) => Err(UNTOLD),
        }
    }

    /// Says which rows the next steps take: for each its rows of the first
    /// network, then those of the next. It waits for the steps told before the
    /// last.
    pub fn tell(&mut self, takes: &[i32]) -> Result<()> {
        match self {
            Self::Small(n) => n.tell(takes),
            Self::Any(n) => n.tell(takes),
        }
    }

    /// Learns from the next `rows` rows of each network.
    pub fn step(&mut self, rows: usize, rates: &Rates) -> Result<()> {
        match self {
            Self::Small(n) => n.step(rows, rates),
            Self::Any(n) => n.step(rows, rates),
        }
    }

    /// The losses of the networks on each part of the rows held back, by
    /// network.
    pub fn test(&mut self) -> Result<&[f32]> {
        match self {
            Self::Small(n) => n.test(),
            Self::Any(n) => n.test(),
        }
    }

    /// What the networks said at the last test of each row held back, by network:
    /// the number, or how likely they found the row's class. Not all tell.
    pub fn said(&self) -> Result<Option<&[f32]>> {
        match self {
            Self::Small(n) => n.said().map(Some),
            Self::Any(_) => Ok(None),
        }
    }

    /// Writes the weights of network `net` as the CPU has them to `to`.
    pub fn weights(&self, net: usize, to: &mut Vec<f32>) -> Result<()> {
        match self {
            Self::Small(n) => n.weights(net, to),
            Self::Any(n) => n.weights(net, to),
        }
    }
}

impl Wide {
    /// Brings the table and networks of a plan that has been checked, and is for
    /// that many `rows`, to a device.
    fn new(
        dev: &Arc<dyn Driver>,
        plan: &Plan<'_>,
        rows: usize,
        start: &[Vec<f32>],
    ) -> Result<Self> {
        let (d, networks) = (plan.columns, plan.networks);
        let bend = plan.cells.len().saturating_sub(1);
        let cells = plan.cells.last().copied().unwrap_or(0);
        // Networks without columns that bend are of the other kind.
        let bent = if bend > 0 { plan.bent } else { 0 };
        let new = |n: usize| Mem::new(dev, n);
        let with = |v: &[f32]| {
            let mut m = new(v.len())?;
            m.write(bytes_of(v))?;
            Ok::<_, StatError>(m)
        };
        let whole = |v: &[i32]| {
            let mut m = new(v.len())?;
            m.write(bytes(v))?;
            Ok::<_, StatError>(m)
        };
        let points = networks * plan.batch;
        let widest = plan.outs.iter().copied().max().unwrap_or(1);
        let out = plan.outs[0];
        let parts = plan.batch.div_ceil(CUT);
        let count = Self::count(plan.outs, d) * networks + bent * (cells - bend) * out;
        let sizes = [
            rows.saturating_mul(d),
            points.saturating_mul(widest.max(d) + 1),
            points.saturating_mul(plan.steps),
            count,
            (bent * parts * cells).saturating_mul(out),
        ];
        // The kernels count in whole numbers of 32 bits.
        if sizes.iter().any(|&n| n > i32::MAX as usize / 2) {
            return Err(StatError::InvalidParameter("too much for a GPU's numbers"));
        }
        let mut layers = Vec::with_capacity(plan.outs.len());
        let (mut inp, mut at) = (d, 0);
        for (l, &out) in plan.outs.iter().enumerate() {
            // The ones stay where they are however many rows there are.
            let mut ones = crate::ml::try_vec(points * (inp + 1), 0.0f32)?;
            ones.iter_mut()
                .skip(inp)
                .step_by(inp + 1)
                .for_each(|o| *o = 1.0);
            let last = l + 1 == plan.outs.len();
            layers.push(Layer {
                inp,
                out,
                at,
                x: with(&ones)?,
                slope: new(if last { 0 } else { points * out })?,
            });
            at += networks * (inp + 1) * out;
            inp = out;
        }
        let mut curves = Vec::new();
        for lines in &plan.lines {
            curves.extend(lines.iter().flatten());
        }
        curves.extend(plan.pieces.iter().flatten().flatten());
        let y: Vec<i32> = match plan.goal {
            Goal::Squares(y) | Goal::Counts(y) => y.iter().map(|&v| bits(v)).collect(),
            Goal::Classes(y) => y.iter().map(|&c| int(c)).collect(),
        };
        let mut blocks = [Vec::new(), Vec::new()];
        for (l, by) in layers.iter().zip(&plan.by) {
            for net in 0..networks {
                let size = (l.inp + 1) * l.out;
                let from = l.at + net * size;
                let by = by[usize::from(net >= bent)];
                for i in (0..l.inp).step_by(BLOCK.min(l.out)) {
                    let k = BLOCK.min(l.out).min(l.inp - i);
                    let far = k.next_multiple_of(4) * l.out.next_multiple_of(4) > NEAR;
                    let at = i * l.out;
                    blocks[usize::from(far)].extend([
                        int(from + at),
                        int(k),
                        int(l.out),
                        bits(by),
                        int(net),
                        // The layers before it, of all networks.
                        int(l.at / networks + at),
                    ]);
                }
            }
        }
        let [near, far] = blocks;
        let sections: Vec<i32> = (layers.iter())
            .flat_map(|l| [l.at, l.out, l.inp + 1].map(int))
            .collect();
        let zeros = |n: usize| with(&crate::ml::try_vec(n, 0.0)?);
        let held: Vec<i32> = plan.held.iter().map(|&r| int(r as usize)).collect();
        let starts: Vec<i32> = plan.cells.iter().map(|&c| int(c)).collect();
        let shape = Shape {
            columns: d,
            bent,
            bend,
            cells,
            outs: plan.outs,
            kind: plan.goal.kind(),
            batch: plan.batch,
            networks,
        };
        let mut xs = new(rows * d)?;
        let fill = |from: usize, to: &mut [f32]| {
            for (i, to) in to.chunks_mut(LOT * d).enumerate() {
                let own: [u32; LOT] = std::array::from_fn(|k| (from + i * LOT + k) as u32);
                (plan.enter)(&own[..to.len() / d], to);
            }
        };
        bring([rows, d], fill, |from, own| {
            xs.write_at(from * d, bytes_of(own))
        })?;
        let mut me = Self {
            k: Kernels::kept(dev, &plan.ways)?,
            whole: Whole::new(dev, &shape)?,
            networks,
            bent,
            bend,
            columns: d,
            cells,
            kind: plan.goal.kind(),
            batch: plan.batch,
            xs,
            curves: with(&curves)?,
            starts: whole(&starts)?,
            goal: whole(&y)?,
            takes: [
                new(plan.steps.max(1) * points)?,
                new(plan.steps.max(1) * points)?,
            ],
            told: 0,
            done: 0,
            held: whole(&held)?,
            many: plan.held.len(),
            part: plan.part,
            losses: new(networks * plan.held.len().div_ceil(plan.part))?,
            w: new(count)?,
            g: new(count)?,
            first: zeros(count)?,
            second: zeros(count)?,
            bends: at,
            table: new(bent * cells * out)?,
            direct: new(networks * (d + 1) * out)?,
            sums: new(points * widest)?,
            back: new(points * (widest + 1))?,
            slopes: [new(points * widest)?, new(points * widest)?],
            parts: new(bent * parts * cells * out)?,
            blocks: [
                (near.len() / 6, whole(&near)?),
                (far.len() / 6, whole(&far)?),
            ],
            sections: whole(&sections)?,
            layers,
            errors: whole(&[0])?,
            dev: Arc::clone(dev),
        };
        let mut w = crate::ml::try_vec(count, 0.0f32)?;
        for (net, start) in start.iter().enumerate() {
            let mut from = &start[..];
            for part in me.places(net) {
                let (own, rest) = from.split_at_checked(part.len()).ok_or(SHAPE)?;
                w[part].copy_from_slice(own);
                from = rest;
            }
            if !from.is_empty() {
                return Err(SHAPE);
            }
        }
        me.w.write(bytes_of(&w))?;
        Ok(me)
    }

    /// A network's weights but for those of pieces.
    fn count(outs: &[usize], columns: usize) -> usize {
        let inputs = std::iter::once(&columns).chain(outs);
        inputs.zip(outs).map(|(i, o)| (i + 1) * o).sum()
    }

    /// Where the weights of a network lie, in the order in which the CPU has
    /// them: those of the first layer's lines, of its pieces if it has any, its
    /// biases and the other layers.
    fn places(&self, net: usize) -> Vec<Range<usize>> {
        let mut all = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let at = l.at + net * (l.inp + 1) * l.out;
            let bias = at + l.inp * l.out;
            all.push(at..bias);
            if i == 0 && net < self.bent {
                let size = (self.cells - self.bend) * l.out;
                let at = self.bends + net * size;
                all.push(at..at + size);
            }
            all.push(bias..bias + l.out);
        }
        all
    }

    fn tell(&mut self, takes: &[i32]) -> Result<()> {
        // The kernels believe what they are told.
        let rows = int(self.goal.words());
        if takes.iter().any(|&r| !(0..rows).contains(&r)) {
            return Err(StatError::InvalidParameter("no row of that number"));
        }
        self.takes.swap(0, 1);
        self.takes[0].write(bytes(takes))?;
        (self.told, self.done) = (takes.len(), 0);
        Ok(())
    }

    fn go(&self, kernel: u64, threads: usize, bufs: &[u64], params: &[i32]) -> Result<()> {
        let groups = u32::try_from(threads.div_ceil(GROUP)).unwrap_or(u32::MAX);
        launch(&*self.dev, kernel, groups, bufs, params, &self.errors)
    }

    /// A product for each network, into `bufs`' first from `to` on.
    fn times(&self, of: (Matrix, Matrix), to: usize, bufs: [u64; 3]) -> Result<()> {
        (self.k.times).run(
            &*self.dev,
            0,
            of,
            to,
            self.networks,
            false,
            bufs,
            &self.errors,
        )
    }

    fn step(&mut self, rows: usize, rates: &Rates) -> Result<()> {
        if rows == 0 || rows > self.batch || self.done + rows * self.networks > self.told {
            return Err(UNTOLD);
        }
        let first = self.done;
        self.done += rows * self.networks;
        if let Some(whole) = &self.whole {
            self.through(whole, first, rows)?;
            return self.push(rates, rows.div_ceil(whole.rows));
        }
        self.ahead(&self.takes[0], first, rows, rows)?;
        let out = self.layers.last().map_or(1, |l| l.out);
        self.go(
            self.k.slopes[self.kind],
            self.networks * rows,
            &[
                self.sums.device()?,
                self.takes[0].device()?,
                self.goal.device()?,
            ],
            &[self.networks, rows, out, first, rows].map(int),
        )?;
        self.behind(rows)?;
        self.push(rates, 0)
    }

    /// Works out the gradient from `rows` rows told for each network, from
    /// number `first` on.
    fn through(&self, whole: &Whole, first: usize, rows: usize) -> Result<()> {
        let many = rows.div_ceil(whole.rows);
        self.spread()?;
        self.go(
            whole.step,
            self.networks * many * GROUP,
            &[
                whole.parts.device()?,
                self.parts.device()?,
                self.xs.device()?,
                self.takes[0].device()?,
                self.curves.device()?,
                self.w.device()?,
                self.table.device()?,
                self.starts.device()?,
                self.goal.device()?,
            ],
            &[rows, first, rows, many].map(int),
        )?;
        self.gather(Some(whole), many)
    }

    /// Works out what the first layer computes with where columns bend.
    fn spread(&self) -> Result<()> {
        let Some(l) = self.layers.first().filter(|_| self.bent > 0) else {
            return Ok(());
        };
        let [n, bent, bend, d] = [self.networks, self.bent, self.bend, self.columns];
        self.go(
            self.k.table,
            (bent * bend + n * (d + 1)) * l.out,
            &[
                self.table.device()?,
                self.direct.device()?,
                self.w.device()?,
                self.curves.device()?,
                self.starts.device()?,
            ],
            &[
                n,
                bent,
                bend,
                d,
                l.out,
                self.cells - bend,
                self.bends,
                self.cells,
            ]
            .map(int),
        )
    }

    /// Works out the gradient by the weights of columns that bend from that by
    /// the values at their knots, in `many` parts for each network.
    fn gather(&self, whole: Option<&Whole>, many: usize) -> Result<()> {
        let Some(l) = self.layers.first().filter(|_| self.bent > 0) else {
            return Ok(());
        };
        let [bent, bend, d] = [self.bent, self.bend, self.columns];
        self.go(
            self.k.gather,
            bent * bend * l.out.div_ceil(4),
            &[
                whole.map_or(&self.g, |w| &w.parts).device()?,
                self.g.device()?,
                self.parts.device()?,
                self.curves.device()?,
                self.starts.device()?,
            ],
            &[
                bent,
                bend,
                d,
                l.out,
                self.cells - bend,
                self.bends,
                self.cells,
                many,
                whole.map_or((d + 1) * l.out, |w| many * w.size),
            ]
            .map(int),
        )
    }

    fn test(&mut self) -> Result<&[f32]> {
        let parts = self.many.div_ceil(self.part);
        let out = self.layers.last().map_or(1, |l| l.out);
        for q in 0..parts {
            let first = q * self.part;
            let rows = self.part.min(self.many - first);
            self.ahead(&self.held, first, 0, rows)?;
            let losses = self.losses.written();
            self.go(
                self.k.loss[self.kind],
                self.networks * GROUP,
                &[
                    losses,
                    self.sums.device()?,
                    self.held.device()?,
                    self.goal.device()?,
                ],
                &[rows, out, first, parts, q].map(int),
            )?;
        }
        Ok(&self.losses.host()?[..self.networks * parts])
    }

    fn weights(&self, net: usize, to: &mut Vec<f32>) -> Result<()> {
        let w = self.w.host()?;
        to.clear();
        for part in self.places(net) {
            to.extend_from_slice(&w[part]);
        }
        Ok(())
    }

    /// Takes `rows` rows through each network: number `first` of `takes` on,
    /// and `each` further on for the next network. The answers are left in
    /// `sums`.
    fn ahead(&self, takes: &Mem, first: usize, each: usize, rows: usize) -> Result<()> {
        let k = &*self.k;
        let points = self.networks * rows;
        let [n, bent, bend, d] = [self.networks, self.bent, self.bend, self.columns];
        let Some(l) = self.layers.first() else {
            return Ok(());
        };
        self.go(
            k.enter,
            points * d,
            &[
                l.x.device()?,
                self.xs.device()?,
                takes.device()?,
                self.curves.device()?,
            ],
            &[n, rows, bent, bend, d, first, each].map(int),
        )?;
        self.spread()?;
        let mut weights = if bent > 0 { &self.direct } else { &self.w }.device()?;
        for (i, l) in self.layers.iter().enumerate() {
            let own = Matrix {
                offset: l.at,
                ..matrix(l.inp + 1, l.out, false)
            };
            let bufs = [self.sums.device()?, l.x.device()?, weights];
            self.times((matrix(rows, l.inp + 1, false), own), 0, bufs)?;
            weights = self.w.device()?;
            let Some(next) = self.layers.get(i + 1) else {
                break;
            };
            let bent = if i == 0 { bent } else { 0 };
            self.go(
                k.bend,
                points * l.out.div_ceil(4),
                &[
                    next.x.device()?,
                    l.slope.device()?,
                    self.sums.device()?,
                    l.x.device()?,
                    self.table.device()?,
                    self.starts.device()?,
                ],
                &[n, rows, l.out, bent, bend, d, self.cells].map(int),
            )?;
        }
        Ok(())
    }

    /// Works out the gradient from the slopes by the answers, in `sums`.
    fn behind(&self, rows: usize) -> Result<()> {
        let k = &*self.k;
        let [n, bent, bend, d] = [self.networks, self.bent, self.bend, self.columns];
        let g = self.g.device()?;
        let mut slopes = &self.sums;
        for (i, l) in self.layers.iter().enumerate().rev() {
            let dy = matrix(rows, l.out, false);
            let bufs = [g, l.x.device()?, slopes.device()?];
            self.times((matrix(rows, l.inp + 1, true), dy), l.at, bufs)?;
            let Some(before) = i.checked_sub(1).and_then(|i| self.layers.get(i)) else {
                break;
            };
            let own = Matrix {
                offset: l.at,
                ..matrix(l.inp + 1, l.out, true)
            };
            let back = self.back.device()?;
            self.times((dy, own), 0, [back, slopes.device()?, self.w.device()?])?;
            let next = &self.slopes[i % 2];
            self.go(
                k.back,
                n * rows * l.inp.div_ceil(4),
                &[next.device()?, back, before.slope.device()?],
                &[n, rows, l.inp].map(int),
            )?;
            slopes = next;
        }
        let Some(l) = self.layers.first().filter(|_| bent > 0) else {
            return Ok(());
        };
        let many = rows.div_ceil(CUT);
        let parts = self.parts.device()?;
        self.go(
            k.behind,
            bent * many * bend * l.out.div_ceil(4),
            &[
                parts,
                l.x.device()?,
                slopes.device()?,
                self.starts.device()?,
            ],
            &[rows, l.out, bent, bend, d, self.cells, many].map(int),
        )?;
        self.gather(None, many)
    }

    /// Moves the weights by the gradient, which lies in `many` parts for each
    /// network if they are taken whole.
    fn push(&mut self, rates: &Rates, many: usize) -> Result<()> {
        let w = self.w.written();
        let g = self.g.device()?;
        let (first, second) = (self.first.device()?, self.second.device()?);
        let (parts, wide) = match &self.whole {
            Some(w) => (w.parts.device()?, w.size),
            None => (g, 0),
        };
        // Far blocks take the place of the gradient, but only of their own.
        self.go(
            self.k.step,
            self.w.words(),
            &[w, first, second, g, self.sections.device()?, parts],
            &[
                int(self.w.words()),
                int(self.bends),
                int(self.layers.len()),
                bits(rates.bends[0]),
                bits(rates.bends[1]),
                bits(rates.last[0]),
                bits(rates.last[1]),
                bits(rates.root),
                int(many),
                int(wide),
            ],
        )?;
        for (kernel, (count, blocks)) in self.k.turn.iter().zip(&self.blocks) {
            if *count > 0 {
                self.go(
                    *kernel,
                    count * GROUP,
                    &[w, first, second, g, blocks.device()?, parts],
                    &[
                        int(*count),
                        bits(rates.turned[0]),
                        bits(rates.turned[1]),
                        int(many),
                        int(wide),
                    ],
                )?;
            }
        }
        Ok(())
    }
}

/// The devices there are to test.
#[cfg(test)]
pub(crate) fn school_names() -> Vec<&'static str> {
    super::tests::devices().iter().map(|d| d.0).collect()
}

/// Whether the `i`th of them trains small networks on tensor cores.
#[cfg(test)]
pub(crate) fn tensor_cores(i: usize) -> bool {
    super::tests::devices()[i].1.cores() > 0
}

/// The networks on the `i`th of them.
#[cfg(test)]
pub(crate) fn school(i: usize, plan: &Plan<'_>, start: &[Vec<f32>]) -> Result<Nets> {
    Nets::over(&super::tests::devices()[i].1, plan, start)
}

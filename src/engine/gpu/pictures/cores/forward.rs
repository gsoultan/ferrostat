//! What moves a network's convolutions after a batch, on tensor cores.
//!
//! A batch moves millions of weights a little, which takes a GPU less time than
//! starting a kernel. So each kernel here has all layers at once: it is given a
//! table of them, and its waves share out what all of them have to do.
//!
//! A gradient is turned into the nearest matrix whose columns are at right angles
//! and of length 1 by three steps of Newton's, as `ml::cnn::net` has it: each
//! multiplies it by a polynomial of its Gram matrix. All these polynomials are of
//! the first Gram matrix. So the steps work out their product, small matrices all
//! of them, and the gradient itself takes part in the first product and the last.

use super::super::super::dialect::{Dialect, Ty, GROUP};
use super::super::super::text::{bits, bytes, int, Text};
use super::super::super::{Driver, Mem};
use super::super::{Layer, Pupil, Side, POINTS, TAPS};
use super::{HELP, ROWS, WAVES};
use crate::error::Result;
use std::sync::Arc;

/// The coefficients of a step's polynomial.
const STEP: [f32; 3] = [3.4445, -4.7750, 2.0315];
/// How many matrices as large as a Gram matrix a layer keeps for the steps.
const MATS: usize = 5;
/// The numbers that a table has of a layer.
const TOLD: usize = 20;
/// The numbers of 16 channels that go in by 16 that come out.
const BLOCK: usize = ROWS * ROWS;

/// What the kernels are written with.
///
/// What has a number for each weight, at each tap or point, lies by blocks of 16
/// channels that go in by 16 that come out, as the kernel that adds up gradients
/// at the points has them in its hands: the even ones of those that go in come
/// before the odd ones. The first factor of a product, of 16 bits, lies as the
/// waves need it, a pair of words for each thread and half of the columns. A matrix
/// that is its own transpose can be the second one, too.
pub(in super::super) const MORE: &str = "
/// A layer: its blocks of channels, how many come out, what its weights are multiplied
/// by as factors, and where it has its gradient, what moves it and the sums of the
/// squares of that, weights, factors of these products, small matrices, and the weights
/// as those of its maps and of slopes.
struct __align__(8) Side {
	int in, out, real;
	float by;
	float *grad, *slow, *w, *squares;
	uint *x, *mats;
	ushort *ww, *wt;
};
/// The layer `s` that has the `own`th of some things, of which each has `n`, and
/// whether there is one; `own` becomes its number among those.
#define FIND(s, on, layers, n) \
	const Side* s = (const Side*)i0; \
	int left_ = layers; \
	while (left_ > 0 && own >= (n)) { own -= (n); s++; left_--; } \
	bool on = left_ > 0;

DECL uint seat_(int in, int out) { return uint((in % 2 * 8 + in / 2) * 16 + out); }
/// Where a first factor has a number, of 16 bits, of a block.
DECL uint pair_(int row, int col) {
	return uint(((col / 8 * 32 + row % 8 * 4 + col % 8 / 2) * 2 + row / 8) * 2 + col % 2);
}
/// The same for the second factor of a product, of 8 columns.
DECL uint right_(int row, int col) {
	return uint(((col * 4 + row % 8 / 2) * 2 + row / 8) * 2 + row % 2);
}
/// The sum over a wave.
DECL float sum_(float v) {
	FULL for (int d = 16; d > 0; d /= 2) v += __shfl_xor_sync(0xffffffffu, v, d);
	return v;
}
/// The sum of the `n` numbers from `v` on.
DECL float total_(const float* v, int n, int own) {
	float s = 0.0f;
	SOME(8) for (int i = own; i < n; i += 32) s += v[i];
	return sum_(s);
}
/// A layer's longer side by taps and its shorter one, in blocks; whether that is what comes out.
struct Sides { int n, k; bool tall; };
DECL Sides sides_(const Side* s) {
	int in = 9 * s->in, out = s->out;
	Sides v;
	v.tall = in >= out;
	v.n = v.tall ? in : out;
	v.k = v.tall ? out : in;
	return v;
}
";

/// The gradient by a layer's weights from that at the points, on top of those of the
/// lots before if it is to `add`. After the `last` one it also adds up the squares of
/// what will move the weights. Buffers: gradient, sums; gradient at the points,
/// momentum.
const FOLD: &str = "
	SHARED float part[WAVES];
	int pairs = @in * @out * 128, i = int(gid), wave = int(tid) / 32;
	float s = 0.0f;
	if (i < pairs) {
		uint block = uint(i / 128), own = uint(i % 128) * 2;
		const float* from = i0 + (block * (36 * 256) + own);
		float* to = o0 + (block * (9 * 256) + own);
		const float* slow = i1 + (block * (9 * 256) + own);
		float v[2][36];
		FULL EACH(u, 36) {
			Two x = LD2(from + u * 256);
			v[0][u] = x.v[0];
			v[1][u] = x.v[1];
		}
		FULL EACH(j, 2) {
			FULL EACH(r, 6) unweigh_(v[j] + 6 * r, 1);
			FULL EACH(k, 3) unweigh_(v[j] + k, 6);
		}
		Two old[9], m[9];
		FULL EACH(a, 9) {
			old[a].v[0] = old[a].v[1] = m[a].v[0] = m[a].v[1] = 0.0f;
			if (@add != 0) old[a] = LD2(to + a * 256);
			if (@last != 0) m[a] = LD2(slow + a * 256);
		}
		FULL EACH(a, 9) {
			float g[2];
			FULL EACH(j, 2) {
				g[j] = v[j][a / 3 * 6 + a % 3] + old[a].v[j];
				float x = fma(QUICK, fma(QUICK, m[a].v[j], g[j]), g[j]);
				s = fma(x, x, s);
			}
			put2(to + a * 256, g[0], g[1]);
		}
	}
	if (@last == 0) return;
	s = sum_(s);
	if (int(tid) % 32 == 0) part[wave] = s;
	SYNC;
	if (tid == 0) {
		FULL EACH(k, WAVES - 1) s += part[k + 1];
		o1[bid] = s;
	}
";

/// Gives the gradients their momentum, and lays out what moves the weights as the
/// first factor of a product and, on its side, of another, scaled so that its
/// squares are 1 on average. A wave has a block at a tap. Buffers: layers.
const PULL: &str = "
	SHARED Four lines[GROUP * 2];
	Lane t = lane_(int(tid));
	int own = int(bid) * WAVES + t.wave;
	FIND(s, on, @layers, 9 * s->in * s->out)
	if (on) {
		int all = s->in * s->out;
		float long_ = total_(s->squares, (all + 1) / 2, t.own);
		float by = long_ > 1e-30f && long_ < 1e30f ? sqrtf(float(all) * (9.0f * 256.0f) / long_) : 0.0f;
		uint at = uint(own) * 256 + 4 * t.own;
		Four g[2], m[2];
		FULL EACH(q, 2) {
			g[q] = LD4(s->grad + at + q * 128);
			m[q] = LD4(s->slow + at + q * 128);
		}
		ushort* to = (ushort*)lines + t.wave * 512;
		FULL EACH(q, 2) {
			FULL EACH(j, 4) {
				float v = g[q].v[j];
				m[q].v[j] = fma(QUICK, m[q].v[j], v);
				ushort x = ushort(half2(fma(QUICK, m[q].v[j], v) * by, 0.0f));
				int in = 2 * t.g + q, out = 4 * t.l + j;
				to[pair_(out, in)] = x;
				to[256 + pair_(in, out)] = x;
			}
			*(Four*)(s->slow + at + q * 128) = m[q];
		}
	}
	SYNC;
	if (on) {
		int n = 9 * s->in, block = own / 9, row = own % 9 * s->in + block / s->out, col = block % s->out;
		const Four* from = lines + t.wave * 64 + t.own;
		*(Four*)(s->x + (uint(col * n + row) * 128 + 4 * t.own)) = from[0];
		*(Four*)(s->x + (uint(n * s->out + row * s->out + col) * 128 + 4 * t.own)) = from[32];
	}
";

/// The Gram matrices of what moves the weights, whose diagonals are 1 on average. A
/// group has four blocks of rows by two of columns, which its waves share out by what
/// they add up. Buffers: layers.
const GRAM: &str = "
	SHARED Four held[GROUP * 8];
	Lane t = lane_(int(tid));
	int own = int(bid);
	FIND(s, on, @layers, (sides_(s).k + 3) / 4 * ((sides_(s).k + 1) / 2))
	if (!on) return;
	Sides of = sides_(s);
	int n = of.n, k = of.k, across = (k + 1) / 2, row = own / across * 4, col = own % across * 2;
	const uint *x = s->x + (of.tall ? 0u : uint(n * k) * 128), *from[6];
	FULL EACH(i, 6) {
		int b = i < 4 ? row + i : col + i - 4;
		from[i] = x + (uint((b < k ? b : i < 4 ? row : col) * n + t.wave) * 128 + 2 * t.own);
	}
	int steps = (n - t.wave + WAVES - 1) / WAVES;
	Pair v[2][6][2];
	float z[4][4][4];
	clear(z);
#define ASK(m) FULL EACH(i, 6) { FULL EACH(h, 2) v[m][i][h] = take2(from[i] + h * 64); from[i] += WAVES * 128; }
	if (steps > 0) ASK(0)
	if (steps > 1) ASK(1)
	for (int e = 0; e < steps; e += 2)
		FULL EACH(m, 2) if (e + m < steps) {
			FULL EACH(i, 4) {
				const Pair* a = v[m][i];
				FULL EACH(j, 4) {
					const Pair* b = v[m][4 + j / 2];
					mma16(z[i][j], a[0].v[0], a[0].v[1], a[1].v[0], a[1].v[1], b[0].v[j % 2], b[1].v[j % 2]);
				}
			}
			if (e + m + 2 < steps) ASK(m)
		}
	// The sums of all waves: each adds up those of a block.
	int down = row + t.wave % 4, right = col + t.wave / 4;
	float by = 1.0f / (16.0f * float(n));
	uint* to = s->mats + (uint(down * k + right) * 128 + 2 * t.own);
	FULL EACH(q, 2) {
		FULL EACH(i, 8) {
			Four now;
			FULL EACH(e, 4) now.v[e] = z[i % 4][i / 4 * 2 + q][e];
			held[(i * WAVES + t.wave) * 32 + t.own] = now;
		}
		SYNC;
		float sum[4];
		FULL EACH(e, 4) sum[e] = 0.0f;
		FULL EACH(i, WAVES) {
			Four now = held[(t.wave * WAVES + i) * 32 + t.own];
			FULL EACH(e, 4) sum[e] += now.v[e];
		}
		SYNC;
		if (down < k && right < k)
			lay2(to + q * 64, half2(sum[0] * by, sum[1] * by), half2(sum[2] * by, sum[3] * by));
	}
";

/// `x` times one of the small matrices, `y` times another, and `by` times their
/// product, which goes to a third. They are their own transposes. If `gram`, both
/// are Gram matrices, whose diagonals are 1 on average, and it takes what they are
/// when that is their sum. A wave has two by two blocks. Buffers: layers.
const SMALL: &str = "
	Lane t = lane_(int(tid));
	int own = int(bid) * WAVES + t.wave;
	FIND(s, on, @layers, (sides_(s).k + 1) / 2 * ((sides_(s).k + 1) / 2))
	if (!on) return;
	int k = sides_(s).k, side = (k + 1) / 2, row = own / side * 2, col = own % side * 2;
	uint each = uint(k * k) * 128;
	const uint *a = s->mats + (uint(@a) * each + 2 * t.own), *b = s->mats + (uint(@b) * each + 2 * t.own);
	uint* to = s->mats + (uint(@to) * each + 2 * t.own);
	int below = row + 1 < k ? 1 : 0, beside = col + 1 < k ? 1 : 0;
	float z[2][4][4];
	clear(z);
	for (int c = 0; c < k; c += 4) {
		Pair v[4][4][2];
		FULL EACH(i, 4) if (c + i < k) FULL EACH(h, 2) {
			v[i][0][h] = take2(a + (uint(row * k + c + i) * 128 + h * 64));
			v[i][1][h] = take2(a + (uint((row + below) * k + c + i) * 128 + h * 64));
			v[i][2][h] = take2(b + (uint(col * k + c + i) * 128 + h * 64));
			v[i][3][h] = take2(b + (uint((col + beside) * k + c + i) * 128 + h * 64));
		}
		FULL EACH(i, 4) if (c + i < k) FULL EACH(r, 2) FULL EACH(j, 4) {
			const Pair *l = v[i][r], *n = v[i][2 + j / 2];
			mma16(z[r][j], l[0].v[0], l[0].v[1], l[1].v[0], l[1].v[1], n[0].v[j % 2], n[1].v[j % 2]);
		}
	}
	float one = @gram != 0 ? 1.0f / (16.0f * float(k)) : 1.0f;
	float x = fbits(@x) * one, y = fbits(@y) * one, by = fbits(@by) * one * one;
	FULL EACH(r, 2) FULL EACH(j, 4) if (row + r < k && col + j / 2 < k) {
		uint at = uint((row + r) * k + col + j / 2) * 128 + j % 2 * 64;
		Pair p = take2(a + at), q = take2(b + at);
		uint now[2];
		FULL EACH(e, 2) {
			float c, d, f, g;
			floats2(p.v[e], c, d);
			floats2(q.v[e], f, g);
			now[e] = half2(fma(by, z[r][j][2 * e], fma(x, c, y * f)), fma(by, z[r][j][2 * e + 1], fma(x, d, y * g)));
		}
		lay2(to + at, now[0], now[1]);
	}
";

/// Moves the weights: brings them back to their length, and takes off the `rate` times
/// `x` of what moves them and its product with a small matrix. A wave has four blocks of
/// the longer side by two of the shorter one. Buffers: layers.
const MOVE: &str = "
	Lane t = lane_(int(tid));
	int own = int(bid) * WAVES + t.wave;
	FIND(s, on, @layers, (sides_(s).n + 3) / 4 * ((sides_(s).k + 1) / 2))
	if (!on) return;
	Sides of = sides_(s);
	int n = of.n, k = of.k, across = (k + 1) / 2, row = own / across * 4, col = own % across * 2;
	int all = s->in * s->out;
	float long_ = total_(s->squares + (all + 1) / 2, all, t.own);
	float keep = long_ > 0.0f ? sqrtf(float(s->real) / long_) : 1.0f;
	float rate = fbits(@rate) / sqrtf(float(all) * (9.0f * 256.0f));
	const uint* x = s->x + ((of.tall ? uint(n * k) * 128 : 0u) + 2 * t.own);
	const uint* m = s->mats + (uint(@with * (k * k)) * 128 + 2 * t.own);
	int beside = col + 1 < k ? 1 : 0;
	float z[4][4][4];
	clear(z);
	for (int c = 0; c < k; c += 2) {
		Pair v[2][6][2];
		FULL EACH(e, 2) if (c + e < k) FULL EACH(h, 2) {
			FULL EACH(i, 4) v[e][i][h] = take2(x + (uint((row + i < n ? row + i : row) * k + c + e) * 128 + h * 64));
			FULL EACH(i, 2) v[e][4 + i][h] = take2(m + (uint((col + i * beside) * k + c + e) * 128 + h * 64));
		}
		FULL EACH(e, 2) if (c + e < k) FULL EACH(i, 4) FULL EACH(j, 4) {
			const Pair *a = v[e][i], *b = v[e][4 + j / 2];
			mma16(z[i][j], a[0].v[0], a[0].v[1], a[1].v[0], a[1].v[1], b[0].v[j % 2], b[1].v[j % 2]);
		}
	}
	FULL EACH(i, 4) if (row + i < n) {
		// The weights and what moves them in the order of the products.
		uint at[16];
		float w[16], g[16];
		FULL EACH(j, 4) {
			int r = row + i, c = least_(col + j / 2, k - 1), tap = of.tall ? r : c, out = of.tall ? c : r;
			uint block = uint((tap % s->in * s->out + out) * 9 + tap / s->in) * 256;
			Pair own_x = take2(x + (uint(r * k + c) * 128 + j % 2 * 64));
			FULL EACH(e, 2) {
				float a, b;
				floats2(own_x.v[e], a, b);
				g[4 * j + 2 * e] = fma(fbits(@x), a, z[i][j][2 * e]);
				g[4 * j + 2 * e + 1] = fma(fbits(@x), b, z[i][j][2 * e + 1]);
				FULL EACH(f, 2) {
					int down = t.g + 8 * e, right = 2 * t.l + j % 2 * 8 + f, q = 4 * j + 2 * e + f;
					at[q] = block + (of.tall ? seat_(down, right) : seat_(right, down));
					w[q] = s->w[at[q]];
				}
			}
		}
		FULL EACH(q, 16) if (col + q / 8 < k) s->w[at[q]] = w[q] * keep - (g[q] == g[q] ? rate * g[q] : 0.0f);
	}
";

/// Lays the weights out at the points, for the way ahead and for that back, and adds
/// up their squares. A group has a block. Buffers: layers.
const LAY: &str = "
	SHARED Four lines[GROUP * 9];
	SHARED float part[WAVES];
	int own = int(bid), in = int(tid) / 16, out = int(tid) % 16;
	FIND(s, on, @layers, s->in * s->out)
	if (!on) return;
	const float* w = s->w + (uint(own) * (9 * 256) + seat_(in, out));
	float v[36], sum = 0.0f;
	FULL EACH(a, 9) v[a / 3 * 6 + a % 3] = w[a * 256];
	FULL EACH(a, 9) sum = fma(v[a / 3 * 6 + a % 3], v[a / 3 * 6 + a % 3], sum);
	sum = sum_(sum);
	if (tid % 32 == 0) part[tid / 32] = sum;
	FULL EACH(k, 3) weigh_(v + k, 6);
	FULL EACH(r, 6) weigh_(v + 6 * r, 1);
	// Both are the second factor of a product: eight columns come after eight.
	ushort* ahead = (ushort*)lines + (uint(out / 8 * (36 * 128)) + right_(in, out % 8));
	ushort* back = (ushort*)lines + (uint((2 + in / 8) * (36 * 128)) + right_(out, in % 8));
	FULL EACH(u, 36) ahead[u * 128] = back[u * 128] = ushort(half2(v[u], 0.0f));
	SYNC;
	const uint half = 2 * 36 * 16;
	Four* to[2];
	to[0] = (Four*)s->ww + uint(own) * half;
	to[1] = (Four*)s->wt + uint(own % s->out * s->in + own / s->out) * half;
	FULL EACH(i, 9) {
		uint q = uint(i * GROUP) + tid;
		*(to[q / half] + q % half) = lines[q];
	}
	if (tid == 0) {
		FULL EACH(k, WAVES - 1) sum += part[k + 1];
		s->squares[(s->in * s->out + 1) / 2 + own] = sum;
	}
";

/// The kernels that move weights.
pub(in super::super) struct Kernels {
    pull: u64,
    gram: u64,
    small: u64,
    shift: u64,
}

/// Those between weights and their gradients and the points.
pub(super) struct Points {
    fold: u64,
    lay: u64,
}

fn source(d: Dialect, outs: &[Ty], ins: &[Ty], params: &[&str], body: &str) -> String {
    let t = Text {
        outs,
        ins,
        params,
        body,
    };
    super::super::source(d, "", &[HELP, MORE], &t)
}

/// The source of a kernel that only writes to what a table names.
fn of_all(d: Dialect, params: &[&str], body: &str) -> String {
    source(d, &[], &[Ty::I], &[&["layers"], params].concat(), body)
}

impl Kernels {
    pub(in super::super) fn new(dev: &dyn Driver) -> Result<Self> {
        let make = |params: &[&str], body| dev.compile(&of_all(dev.dialect(), params, body));
        Ok(Self {
            pull: make(&[], PULL)?,
            gram: make(&[], GRAM)?,
            small: make(&["a", "b", "to", "x", "y", "by", "gram"], SMALL)?,
            shift: make(&["with", "x", "rate"], MOVE)?,
        })
    }
}

impl Points {
    pub fn new(dev: &dyn Driver) -> Result<Self> {
        let (d, two) = (dev.dialect(), [Ty::F; 2]);
        let fold = source(d, &two, &two, &["in", "out", "add", "last"], FOLD);
        Ok(Self {
            fold: dev.compile(&fold)?,
            lay: dev.compile(&of_all(d, &[], LAY))?,
        })
    }
}

/// A layer's blocks of channels that go in, and that come out.
pub(in super::super) fn blocks(l: &Layer) -> [usize; 2] {
    [l.inp / ROWS, l.out / ROWS]
}

/// A layer's longer side by taps and its shorter one, in blocks.
fn sides(l: &Layer) -> [usize; 2] {
    let [inp, out] = blocks(l);
    [out.max(TAPS * inp), out.min(TAPS * inp)]
}

/// How many sums of squares a layer has.
pub(in super::super) fn squares(l: &Layer) -> usize {
    let [inp, out] = blocks(l);
    (inp * out).div_ceil(2) + inp * out
}

/// Where a weight lies in its block.
fn seat(inp: usize, out: usize) -> usize {
    (inp % 2 * 8 + inp / 2) * ROWS + out
}

/// Has `f` told of every weight of a layer where it is among those by taps, and where
/// kernels have it.
fn seats(l: &Layer, mut f: impl FnMut(usize, usize)) {
    let [_, across] = blocks(l);
    for tap in 0..TAPS {
        for i in 0..l.inp {
            for o in 0..l.out {
                let block = (i / ROWS * across + o / ROWS) * TAPS + tap;
                let at = block * BLOCK + seat(i % ROWS, o % ROWS);
                f((tap * l.inp + i) * l.out + o, at);
            }
        }
    }
}

/// A layer's weights as the kernels have them.
pub(in super::super) fn seated(l: &Layer, w: &[f32]) -> Result<Vec<f32>> {
    let mut to = super::super::try_zeros(w.len())?;
    seats(l, |i, at| to[at] = w[i]);
    Ok(to)
}

/// Those of the kernels' as they were.
pub(in super::super) fn plain(l: &Layer, w: &[f32]) -> Result<Vec<f32>> {
    let mut to = super::super::try_zeros(w.len())?;
    seats(l, |i, at| to[i] = w[at]);
    Ok(to)
}

/// What moving weights takes.
pub(in super::super) struct Forward {
    /// The gradient at the points of one layer after another.
    points: Mem,
    /// What moves the weights of all layers, as factors, and their small matrices.
    factors: Mem,
    mats: Mem,
    /// Where all layers have their numbers.
    table: Mem,
}

/// The words that something at a device's address takes as a pointer.
fn words(at: u64) -> [i32; 2] {
    [at as u32, (at >> 32) as u32].map(u32::cast_signed)
}

impl Forward {
    /// Where the gradient at the points goes.
    pub(super) fn points(&self) -> Result<u64> {
        self.points.device()
    }

    /// The room for moving the weights of `layers`, or only for laying them out if
    /// they never `learn`. Where products are not at the points, `scale` says what a
    /// layer's weights are multiplied by as factors.
    pub(in super::super) fn new(
        dev: &Arc<dyn Driver>,
        layers: &[Side],
        learns: bool,
        scale: Option<fn(&Side) -> f32>,
    ) -> Result<Self> {
        let own = |n: usize| if learns { n } else { 0 };
        let pairs = |s: &Side| s.at.inp * s.at.out;
        let small = |s: &Side| MATS * sides(&s.at)[1].pow(2) * BLOCK / 2;
        let all = |f: &dyn Fn(&Side) -> usize| own(layers.iter().map(f).sum());
        let most = match scale {
            Some(_) => 0,
            None => layers.iter().map(pairs).max().unwrap_or(0),
        };
        let me = Self {
            points: Mem::new(dev, own(POINTS * most))?,
            factors: Mem::new(dev, all(&|s| TAPS * pairs(s)))?,
            mats: Mem::new(dev, all(&small))?,
            table: Mem::new(dev, TOLD * layers.len())?,
        };
        let mut told = Vec::with_capacity(TOLD * layers.len());
        let [mut factors, mut mats] = [me.factors.device()?, me.mats.device()?];
        for s in layers {
            let [inp, out] = blocks(&s.at);
            told.extend([inp, out, s.real[1]].map(int));
            told.push(bits(scale.map_or(1.0, |f| f(s))));
            let grad = [&s.gw, &s.first, &s.w, &s.parts];
            for m in grad {
                told.extend(words(m.device()?));
            }
            told.extend(
                [factors, mats, s.ww.device()?, s.wt.device()?]
                    .iter()
                    .flat_map(|&p| words(p)),
            );
            factors += 4 * (TAPS * pairs(s)) as u64;
            mats += 4 * small(s) as u64;
        }
        let mut me = me;
        me.table.write(bytes(&told))?;
        Ok(me)
    }
}

/// Launches a kernel for all layers, whose table is the first buffer and how many they
/// are the first parameter.
pub(in super::super) fn go(net: &Pupil, kernel: u64, groups: usize, params: &[i32]) -> Result<()> {
    let Some(f) = &net.forth else {
        return Ok(());
    };
    let params = [&[int(net.layers.len())], params].concat();
    net.go(kernel, groups * GROUP, &[f.table.device()?], &params)
}

/// So many things of each layer together.
pub(in super::super) fn all(net: &Pupil, each: impl Fn(&Layer) -> usize) -> usize {
    net.layers.iter().map(|s| each(&s.at)).sum()
}

/// Adds the gradient at the points, which is in [`Forward::points`], to that by a
/// layer's weights, or puts it there if it is not to `add`. After the `last` lot it
/// also measures what will move the weights.
pub(super) fn fold(net: &Pupil, k: &Points, s: &Side, add: bool, last: bool) -> Result<()> {
    let Some(f) = &net.forth else {
        return Ok(());
    };
    let [inp, out] = blocks(&s.at);
    net.go(
        k.fold,
        (inp * out).div_ceil(2) * GROUP,
        &[
            s.gw.device()?,
            s.parts.device()?,
            f.points.device()?,
            s.first.device()?,
        ],
        &[int(inp), int(out), i32::from(add), i32::from(last)],
    )
}

/// Lays all weights out at the points.
pub(super) fn lay(net: &Pupil, k: &Points) -> Result<()> {
    go(net, k.lay, all(net, |l| blocks(l).iter().product()), &[])
}

/// Moves the weights of all layers by their gradients.
pub(in super::super) fn forward(net: &Pupil, k: &Kernels, rate: f32) -> Result<()> {
    let taps = all(net, |l| TAPS * blocks(l).iter().product::<usize>());
    go(net, k.pull, taps.div_ceil(WAVES), &[])?;
    let cells = |l: &Layer| sides(l)[1].div_ceil(4) * sides(l)[1].div_ceil(2);
    go(net, k.gram, all(net, cells), &[])?;
    // A step multiplies by p = a + q, where q = b g + c g g, and g is the Gram matrix
    // of what the steps before made: at first the 0th small matrix. The next one is
    // g p p. All that q leaves of the products of p is kept, so that rounding spares
    // the diagonal.
    let [a, b, c] = STEP;
    let steps: [([usize; 3], [f32; 3], bool); 9] = [
        ([0, 0, 1], [b, 0.0, c], true),
        ([0, 1, 2], [a, 0.0, 1.0], false),
        ([2, 1, 0], [a, 0.0, 1.0], false),
        ([0, 0, 3], [b, 0.0, c], true),
        ([0, 3, 2], [a, 0.0, 1.0], false),
        ([1, 3, 4], [a, a, 1.0], false),
        ([2, 3, 0], [a, 0.0, 1.0], false),
        ([0, 0, 3], [b, 0.0, c], true),
        ([4, 3, 1], [a, a * a, 1.0], false),
    ];
    let waves = all(net, |l| sides(l)[1].div_ceil(2).pow(2));
    for ([left, right, to], [x, y, by], gram) in steps {
        let of = [left, right, to].map(int);
        let by = [bits(x), bits(y), bits(by), i32::from(gram)];
        go(
            net,
            k.small,
            waves.div_ceil(WAVES),
            &[&of[..], &by].concat(),
        )?;
    }
    let cells = |l: &Layer| sides(l)[0].div_ceil(4) * sides(l)[1].div_ceil(2);
    go(
        net,
        k.shift,
        all(net, cells).div_ceil(WAVES),
        &[1, bits(a * a * a), bits(rate)],
    )
}

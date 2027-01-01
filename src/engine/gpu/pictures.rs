//! A convolutional network for pictures, trained on a GPU.
//!
//! The whole of a step runs on the device: it moves the pictures about, takes
//! them through the network and back, and moves the weights. Nothing waits for
//! the CPU, which only says which pictures come next.
//!
//! The network and the steps are those of the CPU's (`ml::cnn::net`). A batch
//! goes through a lot at a time, so that what lies between the layers takes
//! little memory. Convolutions go through Winograd's F(4×4, 3×3): transforms
//! that pass over memory once, and products of matrices for each of 36 points,
//! which GPUs are best at.
//!
//! Where a device has them, numbers of 16 bits hold everything but weights and
//! sums. The points are 0, ±√½, ±√2 and infinity, not the usual 0, ±1, ±2 and
//! infinity: with those, rounding costs half as much. What a layer puts out is
//! kept as it is, and normalized, bent and transformed by whoever reads it.
//!
//! GPUs with tensor cores have kernels of their own ([`cores`]) for the way
//! through the network and back, and those whose tensor cores multiply numbers of 8
//! bits others ([`direct`]) for a network that learns.

mod cores;
mod direct;

use super::dialect::{Dialect, Ty, GROUP};
use super::gemm::Matrix;
use super::mem::{launch, Mem};
use super::text::{self, bits, bytes, int, matrix, Text, Times};
use super::{opened, Device, Driver};
use crate::error::{Result, StatError};
use crate::map::bytes_of;
use crate::ml::try_vec;
use std::sync::{Arc, Mutex, PoisonError};

/// Pictures that are normalized together.
pub(crate) const SHARD: usize = 64;
/// Pictures that go through the network at a time, about.
const LOT: usize = 256;
/// Outputs of a tile along a side.
const TILE: usize = 4;
/// Products for a pair of channels, and the taps of a window.
const POINTS: usize = 36;
const TAPS: usize = 9;
/// The most tiles of a picture: a group puts them together.
const MOST: usize = GROUP;
/// What gradients are multiplied by, so that 16 bits hold small ones too.
const UP: f32 = 64.0;
/// What is added to a variance, the activation's steepness, how much of a batch's
/// moments goes into those that answers use, and what of the convolutions'
/// momentum and of the others' a step keeps, as in `ml::cnn::net`.
const EPS: f32 = 1e-5;
const STEEP: f32 = 1.702;
const FRESH: f32 = 0.6;
const QUICK: f32 = 0.6;
const SLOW: f32 = 0.85;
/// Channels that a group sums up, a slice of their numbers for each thread, and
/// how many of a channel's numbers it takes. More of them would leave most of a
/// GPU idle, which runs a few dozen groups at once.
const CHANNELS: usize = 32;
const PART: usize = 1024;

/// The pixels of all pictures.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Pixels<'a> {
    Bytes(&'a [u8]),
    Floats(&'a [f32]),
}

/// A convolution, as `ml::cnn` has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layer {
    pub h: usize,
    pub w: usize,
    pub inp: usize,
    pub out: usize,
    pub pool: bool,
}

impl Layer {
    /// The places of what comes out.
    fn after(&self) -> usize {
        let by = if self.pool { 2 } else { 1 };
        (self.h / by) * (self.w / by)
    }

    fn across(&self) -> usize {
        self.w.div_ceil(TILE)
    }

    /// The tiles of a picture.
    fn tiles(&self) -> usize {
        self.h.div_ceil(TILE) * self.across()
    }
}

/// Checks that a GPU takes pictures of these sides.
pub(crate) fn takes_pictures(h: usize, w: usize) -> Result<()> {
    let tiles = h.div_ceil(TILE).checked_mul(w.div_ceil(TILE));
    if tiles.is_none_or(|n| n > MOST) {
        return Err(StatError::Unsupported(
            "pictures of more than 64 pixels a side don't train on a GPU",
        ));
    }
    Ok(())
}

/// What is trained, and on what.
#[derive(Clone, Debug)]
pub(crate) struct Plan<'a> {
    pub pixels: Pixels<'a>,
    /// Height, width and colours, and the distances between rows, columns and
    /// colours.
    pub size: [usize; 3],
    pub apart: [usize; 3],
    pub classes: usize,
    /// Every picture's class.
    pub labels: &'a [usize],
    /// Room for how many pictures more there is, which [`Pupil::bring`] brings.
    pub room: usize,
    /// What to take off each colour and multiply it by.
    pub scale: &'a [[f32; 2]],
    pub batch: usize,
    pub layers: Vec<Layer>,
    pub smooth: f32,
    /// Steps whose pictures are told at a time.
    pub steps: usize,
}

/// The network's numbers, laid out as on the CPU.
#[derive(Clone, Debug, Default)]
pub(crate) struct Weights {
    /// The first filters, `[pixel, filter]`, and their offsets.
    pub mix: Vec<f32>,
    pub offset: Vec<f32>,
    /// By layer: `[tap, in, out]`, the biases, and the means and variances for
    /// answers.
    pub layers: Vec<[Vec<f32>; 4]>,
    /// `[channel, class]`.
    pub head: Vec<f32>,
}

/// The rates of a step: of the convolutions, and how far, how hard pulled
/// towards 0 and at most how much a gradient moves the biases, the last weights
/// and the first filters' offsets, which a rate of 0 leaves.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rates {
    pub turn: f32,
    pub bias: [f32; 3],
    pub head: [f32; 3],
    pub offset: [f32; 3],
}

/// A picture of a batch: which, whether mirrored, and how far it moves down and
/// to the right.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Take {
    pub row: usize,
    pub flip: bool,
    pub down: isize,
    pub right: isize,
}

impl Take {
    /// It, as the kernels read it.
    fn words(self) -> [i32; 2] {
        let far = |v: isize| (v + 128).clamp(0, 255) as i32;
        let view = i32::from(self.flip) | far(self.down) << 8 | far(self.right) << 16;
        [int(self.row), view]
    }
}

/// The numbers of a result and its operands in the products: of 32 bits; of a
/// map at the points with the weights there; and of two maps, into numbers of
/// 32 bits.
const KINDS: [[Ty; 3]; 3] = [[Ty::F; 3], [Ty::Real; 3], [Ty::F, Ty::Real, Ty::Real]];

/// The transforms between tiles and their points, of six numbers `s` apart, and
/// the activation.
const HELP: &str = "#define RA 0.70710678f
#define RB 1.41421356f
DECL void into_(THREAD float* v, int s) {
	float a = v[0], b = v[s], c = v[2 * s], d = v[3 * s], e = v[4 * s], f = v[5 * s];
	float p = fma(2.0f, c, -e), q = fma(2.0f, b, -d), r = fma(-0.5f, c, e), t = fma(-0.5f, b, d);
	v[0] = fma(-2.5f, c, a) + e; v[s] = fma(RA, q, p); v[2 * s] = fma(-RA, q, p);
	v[3 * s] = fma(RB, t, r); v[4 * s] = fma(-RB, t, r); v[5 * s] = fma(-2.5f, d, b) + f;
}
DECL void from_(THREAD float* v, int s) {
	float a = v[0], f = v[5 * s];
	float p = v[s] + v[2 * s], q = v[s] - v[2 * s], r = v[3 * s] + v[4 * s], t = v[3 * s] - v[4 * s];
	v[s] = fma(RB, q, fma(-RA, t, f)); v[2 * s] = fma(2.0f, p, fma(-2.5f, a, -0.5f * r));
	v[3 * s] = fma(RB, t, fma(-RA, q, -2.5f * f)); v[4 * s] = a - p + r;
}
DECL void read_(THREAD float* v, int s) {
	float p = v[s] + v[2 * s], q = v[s] - v[2 * s], r = v[3 * s] + v[4 * s], t = v[3 * s] - v[4 * s];
	v[0] = v[0] + p + r; v[s] = RA * fma(2.0f, t, q); v[2 * s] = fma(0.5f, p, 2.0f * r); v[3 * s] = fma(0.5f * RA, q, fma(2.0f * RB, t, v[5 * s]));
}
DECL void spread_(THREAD float* v, int s) {
	float a = v[0], b = v[s], c = v[2 * s], d = v[3 * s];
	float p = fma(0.5f, c, a), q = fma(0.5f, d, b), r = fma(2.0f, c, a), t = fma(2.0f, d, b);
	v[s] = fma(RA, q, p); v[2 * s] = fma(-RA, q, p); v[3 * s] = fma(RB, t, r); v[4 * s] = fma(-RB, t, r); v[5 * s] = d;
}
DECL void weigh_(THREAD float* v, int s) {
	float a = v[0], b = v[s], c = v[2 * s];
	float p = a + 0.5f * c, q = RA * b, r = a + 2.0f * c, t = RB * b;
	v[s] = (p + q) * (2.0f / 3.0f); v[2 * s] = (p - q) * (2.0f / 3.0f);
	v[3 * s] = (r + t) * (1.0f / 6.0f); v[4 * s] = (r - t) * (1.0f / 6.0f); v[5 * s] = c;
}
DECL void unweigh_(THREAD float* v, int s) {
	float p = (v[s] + v[2 * s]) * (2.0f / 3.0f), q = (v[s] - v[2 * s]) * (2.0f / 3.0f * RA);
	float r = (v[3 * s] + v[4 * s]) * (1.0f / 6.0f), t = (v[3 * s] - v[4 * s]) * (1.0f / 6.0f * RB);
	v[0] = v[0] + p + r; v[s] = q + t; v[2 * s] = 0.5f * p + 2.0f * r + v[5 * s];
}
DECL float gate_(float x) { return 1.0f / (1.0f + exp(-STEEP * x)); }
DECL float slope_(float x) { float p = gate_(x); return p + STEEP * x * p * (1.0f - p); }
DECL int mirror_(int i, int n) {
	i = i < 0 ? -i : i;
	i = i > n - 1 ? 2 * (n - 1) - i : i;
	return i < 0 ? 0 : i > n - 1 ? n - 1 : i;
}
";

/// What the first filters say of the pictures. Buffers: maps; pixels, takes,
/// scale, filters, offsets.
const LOOK: &str = "
	int places = @h * @w, i = int(gid) / places, q = int(gid) % places;
	if (i >= @lot) return;
	int row = i1[2 * (@first + i)], view = i1[2 * (@first + i) + 1];
	int down = ((view >> 8) & 255) - 128, right = ((view >> 16) & 255) - 128;
	float v[PATCH];
	EACH(j, 4) {
		int r = mirror_(least_(q / @w + j / 2, @h - 1) + down, @h);
		int k = mirror_(least_(q % @w + j % 2, @w - 1) + right, @w);
		if ((view & 1) != 0) k = @w - 1 - k;
		uint at = uint(row) * uint(@each) + uint(r * @down + k * @across);
		EACH(c, COLOURS) v[j * COLOURS + c] = (float(i0[at + uint(c * @deep)]) - i2[2 * c]) * i2[2 * c + 1];
	}
	EACH(m, PATCH) {
		float s = 0.0f;
		EACH(j, PATCH) s += v[j] * i3[j * PATCH + m];
		o0[gid * (2 * PATCH) + uint(m)] = real(s + i4[m]);
		o0[gid * (2 * PATCH) + uint(PATCH + m)] = real(i4[PATCH + m] - s);
	}
";

/// A layer's inputs at the points. Buffers: points; maps, their moments, biases.
const INTO: &str = "
	uint n = uint(@inp), c = gid % n, t = gid / n;
	if (t >= uint(@tiles)) return;
	int pic = int(t) / @each, q = int(t) % @each, top = q / @across * 4 - 1, left = q % @across * 4 - 1;
	uint g = uint(@ghost + pic / SHARD) * n + c;
	float mean = i1[2 * g], by = i1[2 * g + 1], bias = i2[c];
	float v[36];
	EACH(r, 6) EACH(k, 6) {
		int a = top + r, b = left + k;
		float x = 0.0f;
		if (a >= 0 && a < @h && b >= 0 && b < @w) {
			x = (float(i0[uint((pic * @h + a) * @w + b) * n + c]) - mean) * by + bias;
			x = x * gate_(x);
		}
		v[r * 6 + k] = x;
	}
	EACH(k, 6) into_(v + k, 6);
	EACH(r, 6) into_(v + 6 * r, 1);
	EACH(u, 36) o0[(uint(u) * uint(@tiles) + t) * n + c] = real(v[u]);
";

/// A layer's outputs from their points, pooled if it does. Buffers: maps, where
/// the largest of each square was; points.
const OUT: &str = "
	uint n = uint(@out), c = gid % n, t = gid / n;
	if (t >= uint(@tiles)) return;
	int pic = int(t) / @each, q = int(t) % @each, y = q / @across, x = q % @across;
	float v[36];
	EACH(u, 36) v[u] = float(i0[(uint(u) * uint(@tiles) + t) * n + c]);
	EACH(r, 6) read_(v + 6 * r, 1);
	EACH(k, 4) read_(v + k, 6);
#if POOL
	int h = @h / 2, w = @w / 2, code = 0;
	EACH(a, 2) EACH(b, 2) {
		int at = 12 * a + 2 * b, i = 0, j = 2;
		float p = v[at], s = v[at + 6];
		if (v[at + 1] > p) { p = v[at + 1]; i = 1; }
		if (v[at + 7] > s) { s = v[at + 7]; j = 3; }
		if (s > p) { p = s; i = j; }
		code |= i << (4 * a + 2 * b);
		int r = 2 * y + a, k = 2 * x + b;
		if (r < h && k < w) o0[uint((pic * h + r) * w + k) * n + c] = real(p);
	}
	o1[gid] = uchar(code);
#else
	EACH(a, 4) EACH(b, 4) {
		int r = 4 * y + a, k = 4 * x + b;
		if (r < @h && k < @w) o0[uint((pic * @h + r) * @w + k) * n + c] = real(v[6 * a + b]);
	}
#endif
";

/// Which part of which shard's channels a thread is to sum up: `n` numbers of
/// channel `c`, `from` rows down. A shard's parts lie one after another, for
/// [`MEANS`] or [`SUMS`] to put together. What it reads first and what it does
/// with each number take the places of `FIRST` and `EACH_ONE`.
const PARTS: &str = "
	SHARED float part[GROUP * 2];
	int blocks = (@out + CHANNELS - 1) / CHANNELS, at = int(bid) / blocks;
	int parts = (SHARD * @size + PART - 1) / PART, g = at / parts, own = at % parts * PART;
	int c = int(bid) % blocks * CHANNELS + int(tid) % CHANNELS;
	const int many = GROUP / CHANNELS;
	int left = least_(SHARD, @lot - g * SHARD) * @size - own;
	uint n = uint(left < 0 ? 0 : least_(PART, left)), from = uint(g * SHARD * @size + own);
	float a = 0.0f, b = 0.0f;
	if (c < @out) {
		FIRST
		for (uint i = tid / CHANNELS; i < n; i += uint(many)) {
			uint q = (from + i) * uint(@out) + uint(c);
			EACH_ONE
		}
	}
	part[2 * tid] = a;
	part[2 * tid + 1] = b;
	SYNC;
	if (tid < CHANNELS && c < @out) {
		a = 0.0f, b = 0.0f;
		EACH(s, many) {
			a += part[2 * (uint(s) * CHANNELS + tid)];
			b += part[2 * (uint(s) * CHANNELS + tid) + 1];
		}
		o0[2 * uint(at * @out + c)] = a;
		o0[2 * uint(at * @out + c) + 1] = b;
	}
";

/// What [`PARTS`] sums up of a layer's outputs: how far they are from the first
/// of their shard, and the squares of that. Buffers: parts; maps.
const MOMENTS: [&str; 2] = [
    "float one = float(i0[uint(g * SHARD * @size) * uint(@out) + uint(c)]);",
    "float x = float(i0[q]) - one;
			a += x;
			b += x * x;",
];

/// The means of a shard's channels, and one over their deviations. Buffers:
/// moments; parts, maps.
const MEANS: &str = "
	int g = int(gid) / @out, c = int(gid) % @out;
	if (g * SHARD >= @lot) return;
	int parts = (SHARD * @size + PART - 1) / PART;
	float a = 0.0f, b = 0.0f, n = float(least_(SHARD, @lot - g * SHARD) * @size);
	EACH(q, parts) {
		a += i0[2 * ((g * parts + q) * @out + c)];
		b += i0[2 * ((g * parts + q) * @out + c) + 1];
	}
	a = a / n;
	b = b / n - a * a;
	uint own = 2 * uint((@ghost + g) * @out + c);
	o0[own] = float(i1[uint(g * SHARD * @size) * uint(@out) + uint(c)]) + a;
	o0[own + 1] = 1.0f / sqrt((b > 0.0f ? b : 0.0f) + EPS);
";

/// The largest number of each channel, and where it is. Buffers: numbers,
/// places; maps, moments, biases.
const TOP: &str = "
	int c = int(gid) % @out, pic = int(gid) / @out;
	if (pic >= @lot) return;
	int g = (@ghost + pic / SHARD) * @out + c, at = 0;
	float mean = i1[2 * g], by = i1[2 * g + 1], bias = i2[c], top = 0.0f;
	EACH(q, @size) {
		float x = (float(i0[uint(pic * @size + q) * uint(@out) + uint(c)]) - mean) * by + bias;
		x = x * gate_(x);
		if (q == 0 || x > top) { top = x; at = q; }
	}
	o0[gid] = top;
	o1[gid] = at;
";

/// The loss's slopes by the network's answers, which they take the place of.
/// Buffers: answers; takes, classes.
const LOSS: &str = "
	if (int(gid) >= @lot) return;
	int y = i1[i0[2 * (@first + int(gid))]];
	uint at = gid * uint(@classes);
	float by = fbits(@by), off = fbits(@smooth) / float(@classes), top = 0.0f, all = 0.0f;
	EACH(j, @classes) {
		float v = o0[at + uint(j)] * by;
		top = j == 0 || v > top ? v : top;
	}
	EACH(j, @classes) all += exp(o0[at + uint(j)] * by - top);
	EACH(j, @classes) {
		float share = exp(o0[at + uint(j)] * by - top) / all;
		o0[at + uint(j)] = (share - off - (j == y ? 1.0f - fbits(@smooth) : 0.0f)) * by * UP;
	}
";

/// The slopes by the last layer's maps from those by their largest numbers.
/// Buffers: slopes by the maps; those by the numbers, places.
const PLACE: &str = "
	uint n = uint(@out), c = gid % n, q = gid / n;
	if (q >= uint(@lot * @size)) return;
	uint at = q / uint(@size) * n + c;
	o0[gid] = real(i1[at] == int(q % uint(@size)) ? i0[at] : 0.0f);
";

/// What [`PARTS`] sums up of the slopes by a layer's normalized numbers: these,
/// and their products with the numbers. Buffers: parts; slopes by what the layer
/// after reads, maps, moments, biases.
const LEAN: [&str; 2] = [
    "uint of = 2 * uint((@ghost + g) * @out + c);
		float mean = i2[of], by = i2[of + 1], bias = i3[c];",
    "float z = (float(i1[q]) - mean) * by, d = float(i0[q]) * slope_(z + bias);
			a += d;
			b += d * z;",
];

/// Those sums over a shard's channels. Buffers: sums; parts.
const SUMS: &str = "
	int g = int(gid) / @out, c = int(gid) % @out;
	if (g * SHARD >= @lot) return;
	int parts = (SHARD * @size + PART - 1) / PART;
	float a = 0.0f, b = 0.0f;
	EACH(q, parts) {
		a += i0[2 * ((g * parts + q) * @out + c)];
		b += i0[2 * ((g * parts + q) * @out + c) + 1];
	}
	uint own = 2 * uint((@ghost + g) * @out + c);
	o0[own] = a;
	o0[own + 1] = b;
";

/// The slopes by a layer's outputs at the points. Buffers: points; slopes by
/// what the layer after reads, maps, moments, biases, sums, places.
///
/// Numbers of 16 bits take slopes up to 1, which those of CIFAR-10 stay a half
/// below. Those of a first step on pictures of which much is the same can be a
/// million, for channels that are as good as constant there. Cutting them off
/// costs no accuracy on MNIST.
const SPREAD: &str = "
	uint n = uint(@out), c = gid % n, t = gid / n;
	if (t >= uint(@tiles)) return;
	int pic = int(t) / @each, q = int(t) % @each, y = q / @across, x = q % @across, g = pic / SHARD;
#if POOL
	const int side = 2;
	int h = @h / 2, w = @w / 2, code = int(i5[gid]);
#else
	const int side = 4;
	int h = @h, w = @w;
#endif
	uint own = 2 * (uint(@ghost + g) * n + c);
	float mean = i2[own], by = i2[own + 1], bias = i3[c];
	float share = 1.0f / float(least_(SHARD, @lot - g * SHARD) * h * w);
	float all = i4[own] * share, along = i4[own + 1] * share;
	float v[36];
	EACH(u, 36) v[u] = 0.0f;
	EACH(a, side) EACH(b, side) {
		int r = side * y + a, k = side * x + b;
		if (r >= h || k >= w) continue;
		uint at = uint((pic * h + r) * w + k) * n + c;
		float z = (float(i1[at]) - mean) * by, d = float(i0[at]) * slope_(z + bias);
		d = (d - all - along * z) * by;
		if (sizeof(real) < 4) d = d > UP ? UP : d < -UP ? -UP : d;
#if POOL
		int i = (code >> (4 * a + 2 * b)) & 3;
		v[(2 * a + i / 2) * 6 + 2 * b + i % 2] = d;
#else
		v[a * 6 + b] = d;
#endif
	}
	EACH(k, 4) spread_(v + k, 6);
	EACH(r, 6) spread_(v + 6 * r, 1);
	EACH(u, 36) o0[(uint(u) * uint(@tiles) + t) * n + c] = real(v[u]);
";

/// The slopes by a layer's inputs from those at the points: every tile adds to
/// the numbers around it. Buffers: slopes; points.
const BACK: &str = "
	SHARED real edge[GROUP * 20];
	int some = GROUP / @each, blocks = (@inp + some - 1) / some, pic = int(bid) / blocks;
	int q = int(tid) % @each, j = int(tid) / @each, c = int(bid) % blocks * some + j;
	int y = q / @across, x = q % @across, down = @each / @across;
	uint n = uint(@inp), t = uint(pic * @each + q);
	bool on = j < some && c < @inp;
	float v[36];
	if (on) {
		EACH(u, 36) v[u] = float(i0[(uint(u) * uint(@tiles) + t) * n + uint(c)]);
		EACH(r, 6) from_(v + 6 * r, 1);
		EACH(k, 6) from_(v + k, 6);
		EACH(k, 6) {
			edge[tid * 20 + uint(k)] = real(v[k]);
			edge[tid * 20 + uint(6 + k)] = real(v[30 + k]);
		}
		EACH(r, 4) {
			edge[tid * 20 + uint(12 + 2 * r)] = real(v[6 * r + 6]);
			edge[tid * 20 + uint(13 + 2 * r)] = real(v[6 * r + 11]);
		}
	}
	SYNC;
	if (on) {
		bool up = y > 0, low = y + 1 < down, west = x > 0, east = x + 1 < @across;
		uint above = (tid - uint(@across)) * 20, below = (tid + uint(@across)) * 20;
		EACH(k, 4) {
			if (up) v[7 + k] += float(edge[above + uint(7 + k)]);
			if (low) v[25 + k] += float(edge[below + uint(1 + k)]);
			if (west) v[6 * k + 7] += float(edge[tid * 20 - 20 + uint(13 + 2 * k)]);
			if (east) v[6 * k + 10] += float(edge[tid * 20 + 20 + uint(12 + 2 * k)]);
		}
		if (up && west) v[7] += float(edge[above - 20 + 11]);
		if (up && east) v[10] += float(edge[above + 20 + 6]);
		if (low && west) v[25] += float(edge[below - 20 + 5]);
		if (low && east) v[28] += float(edge[below + 20]);
		EACH(a, 4) EACH(b, 4) {
			int r = 4 * y + a, k = 4 * x + b;
			if (r < @h && k < @w) o0[uint((pic * @h + r) * @w + k) * n + uint(c)] = real(v[6 * a + b + 7]);
		}
	}
";

/// The gradient by biases, and the moments for answers. Buffers: gradient,
/// means, variances; sums, moments.
const TOTAL: &str = "
	if (int(gid) >= @out) return;
	float g = 0.0f, mean = 0.0f, var = 0.0f;
	EACH(s, @ghosts) {
		uint at = 2 * uint(s * @out + int(gid));
		float share = float(least_(SHARD, @rows - s * SHARD)) / float(@rows), by = i1[at + 1];
		g += i0[at];
		mean += share * i1[at];
		var += share * (1.0f / (by * by) - EPS);
	}
	o0[gid] = g;
	if (@keep != 0) {
		o1[gid] = (1.0f - FRESH) * o1[gid] + FRESH * mean;
		o2[gid] = (1.0f - FRESH) * o2[gid] + FRESH * var;
	}
";

/// Moves biases or last weights, as `ml::cnn::net::push`. Buffers: weights,
/// momentum; gradient.
const PUSH: &str = "
	SHARED float part[GROUP];
	float rate = fbits(@rate), pull = fbits(@pull), most = fbits(@most), top = 0.0f;
	for (int i = int(tid); i < @n; i += GROUP) {
		float g = i0[i] < 0.0f ? -i0[i] : i0[i];
		top = g > top ? g : top;
	}
	part[tid] = top;
	SYNC;
	EACH(i, GROUP) top = part[i] > top ? part[i] : top;
	top *= rate / UP;
	float share = (top > most ? most / top : 1.0f) / UP;
	for (int i = int(tid); i < @n; i += GROUP) {
		float g = share * i0[i] + pull * o0[i], m = SLOW * o1[i] + g;
		o1[i] = m;
		o0[i] -= rate * (g + SLOW * m);
	}
";

/// The gradient by a convolution's weights with its momentum. Buffers: what
/// moves them, momentum; gradient at the points.
const GATHER: &str = "
	uint n = uint(@n);
	if (gid >= n) return;
	float v[36];
	EACH(u, 36) v[u] = i0[uint(u) * n + gid];
	EACH(r, 6) unweigh_(v + 6 * r, 1);
	EACH(k, 3) unweigh_(v + k, 6);
	EACH(a, 3) EACH(b, 3) {
		uint at = uint(3 * a + b) * n + gid;
		float g = v[6 * a + b], m = QUICK * o1[at] + g;
		o1[at] = m;
		o0[at] = g + QUICK * m;
	}
";

/// The polynomial of a Gram matrix that brings what it is of closer to right
/// angles; at first also to length 1. Buffers: polynomial; matrix, its square.
const POLY: &str = "
	SHARED float part[GROUP];
	float by = 1.0f;
	if (@start != 0) {
		float s = 0.0f;
		for (int i = int(tid); i < @k; i += GROUP) s += i0[uint(i) * uint(@k + 1)];
		part[tid] = s;
		SYNC;
		if (tid == 0) {
			EACH(i, GROUP - 1) s += part[i + 1];
			part[0] = s;
		}
		SYNC;
		s = part[0];
		by = s > 1e-30f && s < 1e30f ? 1.0f / sqrt(s) : 0.0f;
	}
	if (gid >= uint(@k) * uint(@k)) return;
	float two = by * by, g = two * i0[gid], q = two * (two * i1[gid]);
	float one = gid % uint(@k + 1) == 0 ? 3.4445f : 0.0f;
	o0[gid] = by > 0.0f ? by * (one - 4.7750f * g + 2.0315f * q) : 0.0f;
";

/// Moves a convolution's weights and lays them out at the points. Buffers:
/// weights, points, sums of squares; what moves them, the sum of squares before.
const TURN: &str = "
	SHARED float part[GROUP];
	uint n = uint(@n);
	float sum = 0.0f;
	if (gid < n) {
		float v[36], keep = i1[0] > 0.0f ? sqrt(float(@out) / i1[0]) : 1.0f, rate = fbits(@rate);
		EACH(a, 3) EACH(b, 3) {
			uint at = uint(3 * a + b) * n + gid;
			float g = i0[at], w = o0[at];
			w = w * keep - (g == g ? rate * g : 0.0f);
			o0[at] = w;
			sum += w * w;
			v[6 * a + b] = w;
		}
		EACH(k, 3) weigh_(v + k, 6);
		EACH(r, 6) weigh_(v + 6 * r, 1);
		EACH(u, 36) o1[uint(u) * n + gid] = real(v[u]);
	}
	part[tid] = sum;
	SYNC;
	if (tid == 0) {
		EACH(i, GROUP - 1) sum += part[i + 1];
		o2[bid] = sum;
	}
";

/// Adds a share of some numbers to those from another place on, or puts them
/// there. Buffers: sums; numbers.
const HOLD: &str = "
	if (int(gid) >= @n) return;
	uint at = uint(@from) + gid;
	float v = fbits(@by) * i0[gid];
	o0[at] = @add != 0 ? o0[at] + v : v;
";

/// The sum of some numbers. Buffers: sum; numbers.
const SUM: &str = "
	SHARED float part[GROUP];
	float s = 0.0f;
	for (int i = int(tid); i < @n; i += GROUP) s += i0[i];
	part[tid] = s;
	SYNC;
	if (tid == 0) {
		EACH(i, GROUP - 1) s += part[i + 1];
		o0[0] = s;
	}
";

/// The source of a kernel, with the constants above and what else `helps` it.
fn source(d: Dialect, consts: &str, helps: &[&str], t: &Text<'_>) -> String {
    let consts = format!(
        "#define SHARD {SHARD}\n#define CHANNELS {CHANNELS}\n#define PART {PART}\n\
         #define UP {UP:?}f\n#define EPS {EPS:?}f\n#define STEEP {STEEP:?}f\n\
         #define FRESH {FRESH:?}f\n#define QUICK {QUICK:?}f\n#define SLOW {SLOW:?}f\n{consts}"
    );
    text::source(d, &[&[&consts, HELP], helps].concat(), t)
}

/// The kernels.
struct Kernels {
    way: Way,
    total: u64,
    push: u64,
    hold: u64,
    /// Products of [`KINDS`].
    times: Times,
}

/// The kernels that take pictures through the network and back, and move the
/// convolutions' weights.
enum Way {
    Plain(Plain),
    Cores(cores::Kernels),
    Direct(direct::Kernels),
}

/// Which of them a device and a network take.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Plain,
    Cores,
    Direct,
}

impl Kind {
    fn of(dev: &dyn Driver, plan: &Plan<'_>, learns: bool) -> Self {
        if learns && direct::take(dev, plan) {
            Self::Direct
        } else if cores::take(dev, plan) {
            Self::Cores
        } else {
            Self::Plain
        }
    }
}

/// Those that any GPU runs.
struct Plain {
    look: u64,
    into: u64,
    /// Without pooling, and with it.
    out: [u64; 2],
    moments: u64,
    means: u64,
    top: u64,
    loss: u64,
    place: u64,
    lean: u64,
    sums: u64,
    spread: [u64; 2],
    back: u64,
    gather: u64,
    poly: u64,
    turn: u64,
    sum: u64,
}

/// Kernels, for how many colours, whether of bytes and of which kind, and their
/// device.
type Kept = (Arc<dyn Driver>, (usize, bool, Kind), Arc<Kernels>);

/// The kernels compiled so far, which live as long as the program.
static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

impl Kernels {
    fn kept(dev: &Arc<dyn Driver>, colours: usize, bytes: bool, kind: Kind) -> Result<Arc<Self>> {
        let what = (colours, bytes, kind);
        let mut all = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(k) = (all.iter()).find(|k| Arc::ptr_eq(&k.0, dev) && k.1 == what) {
            return Ok(Arc::clone(&k.2));
        }
        let way = match kind {
            Kind::Plain => Way::Plain(Plain::new(&**dev, colours, bytes)?),
            Kind::Cores => Way::Cores(cores::Kernels::new(&**dev, colours, bytes)?),
            Kind::Direct => Way::Direct(direct::Kernels::new(&**dev, colours, bytes)?),
        };
        let k = Arc::new(Self::new(&**dev, way)?);
        all.push((Arc::clone(dev), what, Arc::clone(&k)));
        Ok(k)
    }

    fn new(dev: &dyn Driver, way: Way) -> Result<Self> {
        use Ty::F;
        let make = |outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
            compile(dev, "", outs, ins, params, body)
        };
        // Nothing else multiplies numbers of a map.
        let kinds = match way {
            Way::Plain(_) => &KINDS[..],
            Way::Cores(_) | Way::Direct(_) => &KINDS[..1],
        };
        Ok(Self {
            total: make(
                &[F, F, F],
                &[F, F],
                &["ghosts", "out", "rows", "keep"],
                TOTAL,
            )?,
            push: make(&[F, F], &[F], &["n", "rate", "pull", "most"], PUSH)?,
            hold: make(&[F], &[F], &["n", "from", "by", "add"], HOLD)?,
            times: Times::new(dev, kinds)?,
            way,
        })
    }
}

fn compile(
    dev: &dyn Driver,
    consts: &str,
    outs: &[Ty],
    ins: &[Ty],
    params: &[&str],
    body: &str,
) -> Result<u64> {
    let t = Text {
        outs,
        ins,
        params,
        body,
    };
    dev.compile(&source(dev.dialect(), consts, &[], &t))
}

impl Plain {
    fn new(dev: &dyn Driver, colours: usize, bytes: bool) -> Result<Self> {
        use Ty::{Byte as B, Real as R, F, I};
        let make = |consts: &str, outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
            compile(dev, consts, outs, ins, params, body)
        };
        let pooled = ["#define POOL 0\n", "#define POOL 1\n"];
        let both = |f: &dyn Fn(&str) -> Result<u64>| -> Result<[u64; 2]> {
            Ok([f(pooled[0])?, f(pooled[1])?])
        };
        let map = ["lot", "h", "w", "out", "ghost", "tiles", "each", "across"];
        let sums = ["lot", "size", "out", "ghost"];
        let parts =
            |[first, one]: [&str; 2]| (PARTS.replace("FIRST", first)).replace("EACH_ONE", one);
        Ok(Self {
            look: make(
                &format!("#define COLOURS {colours}\n#define PATCH {}\n", 4 * colours),
                &[R],
                &[if bytes { B } else { F }, I, F, F, F],
                &["lot", "h", "w", "first", "each", "down", "across", "deep"],
                LOOK,
            )?,
            into: make(
                "",
                &[R],
                &[R, F, F],
                &["lot", "h", "w", "inp", "ghost", "tiles", "each", "across"],
                INTO,
            )?,
            out: both(&|c| make(c, &[R, B], &[R], &map, OUT))?,
            moments: make("", &[F], &[R], &sums, &parts(MOMENTS))?,
            means: make("", &[F], &[F, R], &sums, MEANS)?,
            top: make("", &[F, I], &[R, F, F], &sums, TOP)?,
            loss: make(
                "",
                &[F],
                &[I, I],
                &["lot", "first", "classes", "by", "smooth"],
                LOSS,
            )?,
            place: make("", &[R], &[F, I], &sums, PLACE)?,
            lean: make("", &[F], &[R, R, F, F], &sums, &parts(LEAN))?,
            sums: make("", &[F], &[F], &sums, SUMS)?,
            spread: both(&|c| make(c, &[R], &[R, R, F, F, F, B], &map, SPREAD))?,
            back: make(
                "",
                &[R],
                &[R],
                &["lot", "h", "w", "inp", "ghost", "tiles", "each", "across"],
                BACK,
            )?,
            gather: make("", &[F, F], &[F], &["n"], GATHER)?,
            poly: make("", &[F], &[F, F], &["k", "start"], POLY)?,
            turn: make("", &[F, R, F], &[F, F], &["n", "out", "rate"], TURN)?,
            sum: make("", &[F], &[F], &["n"], SUM)?,
        })
    }
}

/// What a convolution learns.
struct Side {
    /// The layer, whose channels some kernels have more of than there are, and
    /// how many inputs and outputs it really has.
    at: Layer,
    real: [usize; 2],
    /// The weights, and the momentum of what moves them.
    w: Mem,
    first: Mem,
    /// The weights at the points, for tensor cores also as the way back reads
    /// them, and the gradient by them; for tensor cores that by the weights. Plain
    /// convolutions have the weights themselves, in bytes.
    ww: Mem,
    wt: Mem,
    gw: Mem,
    /// Sums of the weights' squares, and their sum. For tensor cores also sums of
    /// those of what moves the weights.
    parts: Mem,
    long: Mem,
    bias: Mem,
    slow: Mem,
    mean: Mem,
    var: Mem,
    /// Of a lot, the inputs at the points, the outputs as they are, and where
    /// the largest of each square was.
    points: Mem,
    map: Mem,
    places: Mem,
    /// By shard of the batch, the outputs' means and deviations, and the sums of
    /// the slopes.
    moments: Mem,
    sums: Mem,
}

/// A network that learns on a device.
pub(crate) struct Pupil {
    dev: Arc<dyn Driver>,
    k: Arc<Kernels>,
    size: [usize; 3],
    apart: [usize; 3],
    classes: usize,
    batch: usize,
    /// How many pictures go through at a time, and for tensor cores about how many
    /// bytes of their points.
    lot: usize,
    near: usize,
    /// Whether it learns, or only answers.
    learns: bool,
    smooth: f32,
    /// The pictures, their classes, and how colours are scaled.
    pixels: Mem,
    labels: Mem,
    scale: Mem,
    /// Which pictures the steps from `begin` on take, and how many are told.
    takes: Mem,
    told: usize,
    done: usize,
    /// What it is told next, kept so that telling it allocates nothing.
    words: Vec<i32>,
    mix: Mem,
    offset: Mem,
    pace: Mem,
    /// What the first filters say, and moments that leave it so.
    first: Mem,
    still: Mem,
    zero: Mem,
    sums: Mem,
    layers: Vec<Side>,
    /// The last weights, their momentum and gradient.
    head: Mem,
    drift: Mem,
    grad: Mem,
    /// The largest numbers of the last maps, where they are, the slopes by them,
    /// and the answers.
    tops: Mem,
    at: Mem,
    slopes: Mem,
    answers: Mem,
    /// Slopes by maps, of which two take turns, and maps at the points.
    delta: [Mem; 2],
    spare: [Mem; 2],
    /// Gradients by biases, and what moves weights, before and after it is
    /// turned.
    push: Mem,
    turned: [Mem; 2],
    /// Sums over parts of a lot's channels. For tensor cores two of maps, which
    /// take turns, and two of the slopes by them.
    parts: [Mem; 4],
    gram: [Mem; 3],
    /// What tensor cores move the weights with.
    forth: Option<cores::Forward>,
    /// What plain convolutions have of maps.
    maps: Option<direct::Maps>,
    errors: Mem,
}

impl Pupil {
    /// Brings pictures and a network to a device.
    pub fn new(device: Device, plan: &Plan<'_>, start: &Weights) -> Result<Self> {
        let dev = opened(device)?;
        let lot = lot_for(&*dev, plan, true);
        Self::with(&dev, plan, start, [lot, cores::NEAR], true)
    }

    /// The same, or one that only answers, with about `lot` pictures at a time and
    /// `near` bytes of their points.
    fn with(
        dev: &Arc<dyn Driver>,
        plan: &Plan<'_>,
        start: &Weights,
        [lot, near]: [usize; 2],
        learns: bool,
    ) -> Result<Self> {
        let bad = |what| Err(StatError::InvalidParameter(what));
        let [h, w, colours] = plan.size;
        let (each, n) = (h * w * colours, plan.labels.len());
        let lot = lot.next_multiple_of(SHARD).min(plan.batch);
        let patch = 2 * 4 * colours;
        let Some(last) = plan.layers.last() else {
            return bad("a network of no layers");
        };
        let count = match plan.pixels {
            Pixels::Bytes(p) => p.len(),
            Pixels::Floats(p) => p.len(),
        };
        let (width, ends) = (last.out, last.after());
        let lens = |l: &Layer, w: &[Vec<f32>; 4]| {
            w[0].len() == TAPS * l.inp * l.out && w[1..].iter().all(|v| v.len() == l.out)
        };
        if each == 0
            || count != n * each
            || plan.batch == 0
            || plan.scale.len() != colours
            || start.layers.len() != plan.layers.len()
            || !(plan.layers.iter().zip(&start.layers)).all(|(l, w)| lens(l, w))
            || start.mix.len() * 4 != patch * patch
            || start.offset.len() != patch
            || start.head.len() != width * plan.classes
        {
            return bad("a network of another shape");
        }
        for l in &plan.layers {
            takes_pictures(l.h, l.w)?;
        }
        let kind = Kind::of(&**dev, plan, learns);
        let (plain, direct) = (kind == Kind::Plain, kind == Kind::Direct);
        let short = !plain || dev.dialect().half;
        // Kernels for tensor cores have channels by the block, the last of them
        // of zeros.
        let some = |channels: usize| match kind {
            Kind::Plain => channels,
            Kind::Cores => cores::whole(channels),
            Kind::Direct => direct::whole(channels),
        };
        let wider = |l: &Layer| Layer {
            inp: some(l.inp),
            out: some(l.out),
            ..*l
        };
        let all: Vec<Layer> = plan.layers.iter().map(wider).collect();
        let (deep, wide) = (some(patch), some(width));
        // Tiles at the points.
        let rows = |l: &Layer| match kind {
            Kind::Cores => cores::rows(l, lot),
            _ => lot * l.tiles(),
        };
        let points = |l: &Layer, c: usize| POINTS * rows(l) * c;
        let held = count.saturating_add(plan.room.saturating_mul(each));
        let sizes = all.iter().flat_map(|l| {
            [
                points(l, l.inp.max(l.out)),
                POINTS * l.inp * l.out,
                lot * l.h * l.w * l.out,
            ]
        });
        let most = sizes.chain([held, 2 * plan.steps * plan.batch]).max();
        if most.is_none_or(|m| m > i32::MAX as usize / 2) {
            return bad("too much for a GPU's numbers");
        }
        let real = |n: usize| Mem::new(dev, if short { n.div_ceil(2) } else { n });
        let new = |n: usize| Mem::new(dev, n);
        // What only one that learns needs.
        let own = |n: usize| if learns { n } else { 0 };
        let with = |v: &[f32]| {
            let mut m = new(v.len())?;
            m.write(bytes_of(v))?;
            Ok::<_, StatError>(m)
        };
        let zeros = |n: usize| with(&try_zeros(n)?);
        let ghosts = plan.batch.div_ceil(SHARD);
        // Products on tensor cores may read on after the last block.
        let more = if kind == Kind::Cores { cores::ROOM } else { 0 };
        // What plain convolutions have elsewhere.
        let other = |n: usize| if direct { 0 } else { n };
        let mut layers = Vec::with_capacity(all.len());
        for ((&at, l), w) in all.iter().zip(&plan.layers).zip(&start.layers) {
            let pairs = at.inp * at.out;
            let of = |v: &[f32]| fit(v, [1, l.out], [1, at.out]);
            let [bias, mean, var] = [of(&w[1])?, of(&w[2])?, of(&w[3])?];
            let mut moments = new(2 * ghosts * at.out)?;
            if !learns {
                let of = |(m, v): (&f32, &f32)| [*m, 1.0 / (v + EPS).sqrt()];
                let kept: Vec<f32> = mean.iter().zip(&var).flat_map(of).collect();
                moments.write(bytes_of(&kept.repeat(ghosts)))?;
            }
            let mut weights = fit(&w[0], [l.inp, l.out], [at.inp, at.out])?;
            if !plain {
                weights = cores::seated(&at, &weights)?;
            }
            let (many, squares) = if plain {
                (POINTS, pairs.div_ceil(GROUP))
            } else {
                (TAPS, cores::squares(&at))
            };
            // Of halves, or for plain convolutions of bytes.
            let factors = if direct {
                TAPS * pairs / 2
            } else {
                POINTS * pairs + more
            };
            layers.push(Side {
                at,
                real: [l.inp, l.out],
                w: with(&weights)?,
                first: zeros(own(TAPS * pairs))?,
                ww: real(factors)?,
                wt: real(if plain { 0 } else { factors })?,
                gw: new(own(many * pairs))?,
                parts: new(squares)?,
                long: zeros(1)?,
                bias: with(&bias)?,
                slow: zeros(own(at.out))?,
                mean: with(&mean)?,
                var: with(&var)?,
                points: real(if plain { points(&at, at.inp) } else { 0 })?,
                map: real(other(lot * at.after() * at.out))?,
                places: new(other((rows(&at) * at.out).div_ceil(4)))?,
                moments,
                sums: new(own(2 * ghosts * at.out))?,
            });
        }
        let widest = |f: &dyn Fn(&Layer) -> usize| all.iter().map(f).max().unwrap_or(0);
        let before = widest(&|l| l.h * l.w * l.inp).max(ends * wide);
        // Tensor cores have room of their own for moving weights.
        let here = |n: usize| if plain { n } else { 0 };
        let grams = here(widest(&|l| (TAPS * l.inp).min(l.out).pow(2)));
        let taps = here(widest(&|l| TAPS * l.inp * l.out));
        let room = |scale| cores::Forward::new(dev, &layers, learns, scale).map(Some);
        let forth = match kind {
            Kind::Plain => None,
            Kind::Cores => room(None)?,
            Kind::Direct => room(Some(direct::scale))?,
        };
        let maps = match kind {
            Kind::Direct => Some(direct::Maps::new(dev, &all, lot, ghosts, deep)?),
            _ => None,
        };
        let most = widest(&|l| l.out).max(deep);
        // Maps at the points that only one kernel after another needs.
        let spare = match kind {
            Kind::Plain => {
                let n = widest(&|l| points(l, l.inp.max(l.out)));
                [real(n)?, real(own(n))?]
            }
            Kind::Cores => {
                let [outputs, inputs] = cores::points(&all, lot, near);
                [real(outputs + more)?, real(inputs + more)?]
            }
            Kind::Direct => [new(0)?, new(0)?],
        };
        let parts = match kind {
            Kind::Plain => {
                let parts = |size: usize| (SHARD * size).div_ceil(PART);
                let of = |size: usize, c: usize| 2 * lot.div_ceil(SHARD) * parts(size) * c;
                let n = widest(&|l| of(l.after(), l.out)).max(of(h * w, patch));
                [new(own(n))?, new(0)?, new(0)?, new(0)?]
            }
            Kind::Cores => {
                let [maps, slopes] = cores::sums(&all, lot);
                [new(maps)?, new(maps)?, new(own(slopes))?, new(own(slopes))?]
            }
            Kind::Direct => [new(0)?, new(0)?, new(0)?, new(0)?],
        };
        let mut pixels = match plan.pixels {
            Pixels::Bytes(_) => new(held.div_ceil(4))?,
            Pixels::Floats(_) => new(held)?,
        };
        match plan.pixels {
            Pixels::Bytes(p) => pixels.write(p)?,
            Pixels::Floats(p) => pixels.write(bytes_of(p))?,
        }
        let mut labels = new(n + plan.room)?;
        let classes: Vec<i32> = plan.labels.iter().map(|&y| int(y)).collect();
        labels.write(bytes(&classes))?;
        let mut still = new(2 * ghosts * deep)?;
        still.write(bytes_of(&[0.0f32, 1.0].repeat(ghosts * deep)))?;
        let mut words = try_vec(own((2 * plan.steps * plan.batch).max(plan.room)), 0)?;
        words.clear();
        let scale: Vec<f32> = plan.scale.iter().flatten().copied().collect();
        let mut errors = new(1)?;
        errors.write(&[0; 4])?;
        let bytes = matches!(plan.pixels, Pixels::Bytes(_));
        let me = Self {
            k: Kernels::kept(dev, colours, bytes, kind)?,
            size: plan.size,
            apart: plan.apart,
            classes: plan.classes,
            batch: plan.batch,
            lot,
            near,
            learns,
            smooth: plan.smooth,
            pixels,
            labels,
            scale: with(&scale)?,
            takes: new(2 * plan.steps.max(1) * plan.batch)?,
            told: 0,
            done: 0,
            words,
            mix: with(&start.mix)?,
            offset: with(&start.offset)?,
            pace: zeros(patch)?,
            first: real(other(lot * h * w * deep))?,
            still,
            zero: zeros(deep)?,
            sums: new(2 * ghosts * deep)?,
            head: with(&fit(
                &start.head,
                [width, plan.classes],
                [wide, plan.classes],
            )?)?,
            drift: zeros(own(wide * plan.classes))?,
            grad: new(own(wide * plan.classes))?,
            tops: new(lot * wide)?,
            at: new(lot * wide)?,
            slopes: new(own(lot * wide))?,
            answers: new(lot * plan.classes)?,
            delta: [
                real(other(own(lot * before)))?,
                real(other(own(lot * before)))?,
            ],
            spare,
            push: new(own(most))?,
            turned: [new(own(taps))?, zeros(taps)?],
            parts,
            gram: [new(own(grams))?, new(own(grams))?, new(own(grams))?],
            forth,
            maps,
            layers,
            errors,
            dev: Arc::clone(dev),
        };
        match &me.k.way {
            Way::Plain(k) => me.layers.iter().try_for_each(|s| me.turn(k, s, 0.0))?,
            Way::Cores(k) => cores::lay(&me, k)?,
            Way::Direct(k) => direct::lay(&me, k)?,
        }
        Ok(me)
    }

    /// How many digits the least exact numbers of maps have, of two each.
    #[cfg(test)]
    fn digits(&self) -> usize {
        match self.k.way {
            Way::Direct(_) => 4,
            Way::Plain(_) if !self.dev.dialect().half => 24,
            _ => 11,
        }
    }

    /// Where the device's time went, if it has a clock.
    #[cfg(test)]
    pub(crate) fn clock(&self) -> Option<String> {
        self.dev.clock()
    }

    /// Says which pictures the next steps take, a batch for each. It waits for
    /// the steps before.
    pub fn tell(&mut self, takes: &[Take]) -> Result<()> {
        // The kernels believe what they are told.
        if takes.iter().any(|t| t.row >= self.labels.words()) {
            return Err(StatError::InvalidParameter("no picture of that number"));
        }
        self.words.clear();
        self.words.extend(takes.iter().flat_map(|t| t.words()));
        self.takes.write(bytes(&self.words))?;
        self.told = takes.len() / self.batch;
        self.done = 0;
        Ok(())
    }

    /// Brings pictures of bytes, and their classes, which later steps know by
    /// the numbers from `at` on.
    ///
    /// # Errors
    ///
    /// If there is no room for them, or their bytes don't start a word.
    pub fn bring(&mut self, at: usize, pixels: &[u8], labels: &[usize]) -> Result<()> {
        let each: usize = self.size.iter().product();
        if pixels.len() != labels.len() * each || !(at * each).is_multiple_of(4) {
            return Err(StatError::InvalidParameter("pictures of another shape"));
        }
        self.pixels.write_at(at * each / 4, pixels)?;
        self.words.clear();
        self.words.extend(labels.iter().map(|&y| int(y)));
        self.labels.write_at(at, bytes(&self.words))
    }

    fn go(&self, kernel: u64, threads: usize, bufs: &[u64], params: &[i32]) -> Result<()> {
        let groups = u32::try_from(threads.div_ceil(GROUP)).unwrap_or(u32::MAX);
        launch(&*self.dev, kernel, groups, bufs, params, &self.errors)
    }

    /// `batch` products of `a` and `b`, or adds them to what is there. `kind`
    /// is one of [`KINDS`].
    fn times(
        &self,
        kind: usize,
        of: (Matrix, Matrix),
        batch: usize,
        add: bool,
        bufs: [u64; 3],
    ) -> Result<()> {
        (self.k.times).run(&*self.dev, kind, of, 0, batch, add, bufs, &self.errors)
    }

    /// Learns from the next batch told.
    pub fn step(&mut self, rates: Rates) -> Result<()> {
        if self.done >= self.told {
            return Err(StatError::InvalidParameter("no pictures told"));
        }
        let first = self.done * self.batch;
        self.done += 1;
        let offsets = rates.offset[0] > 0.0;
        for from in (0..self.batch).step_by(self.lot) {
            let lot = self.lot.min(self.batch - from);
            self.ahead(first + from, (from / SHARD, lot), offsets)?;
            self.back(from / SHARD, lot, from == 0, offsets)?;
        }
        self.forward(rates, offsets)
    }

    /// The parameters of the kernels that go by tiles.
    fn tiles(l: &Layer, lot: usize, ghost: usize, channels: usize) -> [i32; 8] {
        let tiles = l.tiles();
        [
            lot,
            l.h,
            l.w,
            channels,
            ghost,
            lot * tiles,
            tiles,
            l.across(),
        ]
        .map(int)
    }

    /// Takes `lot` pictures, the `first`th told and on, through the network. It may have
    /// to go back to the `offsets` of the first filters.
    fn ahead(&self, first: usize, (ghost, lot): (usize, usize), offsets: bool) -> Result<()> {
        let k = match &self.k.way {
            Way::Plain(k) => k,
            Way::Cores(k) => return cores::ahead(self, k, first, ghost, lot),
            Way::Direct(k) => return direct::ahead(self, k, first, (ghost, lot), offsets),
        };
        let [h, w, colours] = self.size;
        let [down, across, deep] = self.apart;
        self.go(
            k.look,
            lot * h * w,
            &[
                self.first.device()?,
                self.pixels.device()?,
                self.takes.device()?,
                self.scale.device()?,
                self.mix.device()?,
                self.offset.device()?,
            ],
            &[lot, h, w, first, h * w * colours, down, across, deep].map(int),
        )?;
        let mut from = [&self.first, &self.still, &self.zero];
        for s in &self.layers {
            let l = &s.at;
            let rows = lot * l.tiles();
            self.go(
                k.into,
                rows * l.inp,
                &[
                    s.points.device()?,
                    from[0].device()?,
                    from[1].device()?,
                    from[2].device()?,
                ],
                &Self::tiles(l, lot, ghost, l.inp),
            )?;
            let of = (matrix(rows, l.inp, false), matrix(l.inp, l.out, false));
            let bufs = [self.spare[0].device()?, s.points.device()?, s.ww.device()?];
            self.times(1, of, POINTS, false, bufs)?;
            self.go(
                k.out[usize::from(l.pool)],
                rows * l.out,
                &[s.map.device()?, s.places.device()?, self.spare[0].device()?],
                &Self::tiles(l, lot, ghost, l.out),
            )?;
            if self.learns {
                let (parts, map) = (self.parts[0].device()?, s.map.device()?);
                let of = [lot, l.after(), l.out, ghost];
                self.go(k.moments, Self::slices(of), &[parts, map], &of.map(int))?;
                let bufs = [s.moments.device()?, parts, map];
                self.go(k.means, Self::shards(of), &bufs, &of.map(int))?;
            }
            from = [&s.map, &s.moments, &s.bias];
        }
        Ok(())
    }

    /// What the network says of the lot that went ahead last, not yet over its
    /// width. Tensor cores have said it on the way.
    fn say(&self, last: &Side, ghost: usize, lot: usize) -> Result<()> {
        let Way::Plain(k) = &self.k.way else {
            return Ok(());
        };
        let n = last.at.out;
        self.go(
            k.top,
            lot * n,
            &[
                self.tops.device()?,
                self.at.device()?,
                last.map.device()?,
                last.moments.device()?,
                last.bias.device()?,
            ],
            &[lot, last.at.after(), n, ghost].map(int),
        )?;
        self.times(
            0,
            (matrix(lot, n, false), matrix(n, self.classes, false)),
            1,
            false,
            [
                self.answers.device()?,
                self.tops.device()?,
                self.head.device()?,
            ],
        )
    }

    /// The threads that sum up parts of a lot's channels, of so many numbers a
    /// picture.
    fn slices([lot, size, channels, _]: [usize; 4]) -> usize {
        let parts = (SHARD * size).div_ceil(PART);
        lot.div_ceil(SHARD) * parts * channels.div_ceil(CHANNELS) * GROUP
    }

    /// The channels of a lot's shards.
    fn shards([lot, _, channels, _]: [usize; 4]) -> usize {
        lot.div_ceil(SHARD) * channels
    }

    /// Sums up the slopes by a map's normalized numbers.
    fn lean(&self, k: &Plain, of: [usize; 4], sums: &Mem, bufs: [&Mem; 4]) -> Result<()> {
        let [d, map, moments, bias] = bufs;
        let parts = self.parts[0].device()?;
        self.go(
            k.lean,
            Self::slices(of),
            &[
                parts,
                d.device()?,
                map.device()?,
                moments.device()?,
                bias.device()?,
            ],
            &of.map(int),
        )?;
        let bufs = [sums.device()?, parts];
        self.go(k.sums, Self::shards(of), &bufs, &of.map(int))
    }

    /// The gradients of the lot that went ahead last, added to those of the
    /// lots before unless it is the `first`.
    fn back(&self, ghost: usize, lot: usize, first: bool, offsets: bool) -> Result<()> {
        let Some(last) = self.layers.last() else {
            return Ok(());
        };
        let (n, size) = (last.at.out, last.at.after());
        let start = self.done.saturating_sub(1) * self.batch + ghost * SHARD;
        let ends = [lot, size, n, ghost].map(int);
        let by = 1.0 / n as f32;
        let classes = self.classes;
        if let Way::Plain(k) = &self.k.way {
            self.say(last, ghost, lot)?;
            self.go(
                k.loss,
                lot,
                &[
                    self.answers.device()?,
                    self.takes.device()?,
                    self.labels.device()?,
                ],
                &[
                    int(lot),
                    int(start),
                    int(classes),
                    bits(by),
                    bits(self.smooth),
                ],
            )?;
        }
        self.times(
            0,
            (matrix(lot, n, true), matrix(lot, classes, false)),
            1,
            !first,
            [
                self.grad.device()?,
                self.tops.device()?,
                self.answers.device()?,
            ],
        )?;
        let k = match &self.k.way {
            Way::Plain(k) => k,
            Way::Cores(k) => return cores::back(self, k, ghost, lot, first, offsets),
            Way::Direct(k) => return direct::back(self, k, (ghost, lot), offsets),
        };
        self.times(
            0,
            (matrix(lot, classes, false), matrix(n, classes, true)),
            1,
            false,
            [
                self.slopes.device()?,
                self.answers.device()?,
                self.head.device()?,
            ],
        )?;
        let [mut d, mut next] = [&self.delta[0], &self.delta[1]];
        self.go(
            k.place,
            lot * size * n,
            &[d.device()?, self.slopes.device()?, self.at.device()?],
            &ends,
        )?;
        for (i, s) in self.layers.iter().enumerate().rev() {
            let l = &s.at;
            let rows = lot * l.tiles();
            let of = [lot, l.after(), l.out, ghost];
            self.lean(k, of, &s.sums, [d, &s.map, &s.moments, &s.bias])?;
            self.go(
                k.spread[usize::from(l.pool)],
                rows * l.out,
                &[
                    self.spare[0].device()?,
                    d.device()?,
                    s.map.device()?,
                    s.moments.device()?,
                    s.bias.device()?,
                    s.sums.device()?,
                    s.places.device()?,
                ],
                &Self::tiles(l, lot, ghost, l.out),
            )?;
            let of = (matrix(rows, l.inp, true), matrix(rows, l.out, false));
            let bufs = [s.gw.device()?, s.points.device()?, self.spare[0].device()?];
            self.times(2, of, POINTS, !first, bufs)?;
            if i == 0 && !offsets {
                return Ok(());
            }
            let of = (matrix(rows, l.out, false), matrix(l.inp, l.out, true));
            let bufs = [
                self.spare[1].device()?,
                self.spare[0].device()?,
                s.ww.device()?,
            ];
            self.times(1, of, POINTS, false, bufs)?;
            let some = GROUP / l.tiles().max(1);
            self.go(
                k.back,
                lot * l.inp.div_ceil(some.max(1)) * GROUP,
                &[next.device()?, self.spare[1].device()?],
                &Self::tiles(l, lot, ghost, l.inp),
            )?;
            std::mem::swap(&mut d, &mut next);
        }
        let [h, w, colours] = self.size;
        let bufs = [d, &self.first, &self.still, &self.zero];
        self.lean(k, [lot, h * w, 8 * colours, ghost], &self.sums, bufs)
    }

    /// Moves everything by the gradients of the batch.
    fn forward(&self, rates: Rates, offsets: bool) -> Result<()> {
        let k = &*self.k;
        let ghosts = int(self.batch.div_ceil(SHARD));
        let rows = int(self.batch);
        let push = |w: &Mem, slow: &Mem, g: &Mem, n: usize, [rate, pull, most]: [f32; 3]| {
            self.go(
                k.push,
                GROUP,
                &[w.device()?, slow.device()?, g.device()?],
                &[int(n), bits(rate), bits(pull), bits(most)],
            )
        };
        for s in &self.layers {
            let l = &s.at;
            self.go(
                k.total,
                l.out,
                &[
                    self.push.device()?,
                    s.mean.device()?,
                    s.var.device()?,
                    s.sums.device()?,
                    s.moments.device()?,
                ],
                &[ghosts, int(l.out), rows, 1],
            )?;
            push(&s.bias, &s.slow, &self.push, l.out, rates.bias)?;
            let Way::Plain(k) = &k.way else {
                continue;
            };
            self.go(
                k.gather,
                l.inp * l.out,
                &[self.turned[0].device()?, s.first.device()?, s.gw.device()?],
                &[int(l.inp * l.out)],
            )?;
            self.square(k, s)?;
            self.turn(k, s, rates.turn)?;
        }
        match &k.way {
            Way::Plain(_) => {}
            Way::Cores(k) => cores::forward(self, k, rates.turn)?,
            Way::Direct(k) => direct::forward(self, k, rates.turn)?,
        }
        push(
            &self.head,
            &self.drift,
            &self.grad,
            self.head.words(),
            rates.head,
        )?;
        if offsets {
            let (n, deep) = (self.offset.words(), self.zero.words());
            self.go(
                k.total,
                deep,
                &[
                    self.push.device()?,
                    self.zero.device()?,
                    self.zero.device()?,
                    self.sums.device()?,
                    self.still.device()?,
                ],
                &[ghosts, int(deep), rows, 0],
            )?;
            push(&self.offset, &self.pace, &self.push, n, rates.offset)?;
        }
        Ok(())
    }

    /// Turns what moves a layer's weights, in the first of `turned`, into the
    /// nearest matrix whose rows or columns, whichever are fewer, are at right
    /// angles and of length 1, about. It ends up in the second.
    fn square(&self, plain: &Plain, s: &Side) -> Result<()> {
        let (rows, n) = (TAPS * s.at.inp, s.at.out);
        let k = rows.min(n);
        let [gram, two, poly] = &self.gram;
        let [mut u, mut to] = [&self.turned[0], &self.turned[1]];
        for i in 0..3 {
            let all = |trans| matrix(rows, n, trans);
            let of = if rows < n {
                (all(false), all(true))
            } else {
                (all(true), all(false))
            };
            let m = matrix(k, k, false);
            let own = [gram.device()?, u.device()?, u.device()?];
            self.times(0, of, 1, false, own)?;
            let twice = [two.device()?, gram.device()?, gram.device()?];
            self.times(0, (m, m), 1, false, twice)?;
            self.go(
                plain.poly,
                k * k,
                &[poly.device()?, gram.device()?, two.device()?],
                &[int(k), i32::from(i == 0)],
            )?;
            if rows < n {
                let bufs = [to.device()?, poly.device()?, u.device()?];
                self.times(0, (m, all(false)), 1, false, bufs)?;
            } else {
                let bufs = [to.device()?, u.device()?, poly.device()?];
                self.times(0, (all(false), m), 1, false, bufs)?;
            }
            std::mem::swap(&mut u, &mut to);
        }
        Ok(())
    }

    /// Moves a layer's weights, and lays them out at the points.
    fn turn(&self, k: &Plain, s: &Side, rate: f32) -> Result<()> {
        let pairs = s.at.inp * s.at.out;
        self.go(
            k.turn,
            pairs,
            &[
                s.w.device()?,
                s.ww.device()?,
                s.parts.device()?,
                self.turned[1].device()?,
                s.long.device()?,
            ],
            &[int(pairs), int(s.at.out), bits(rate)],
        )?;
        self.go(
            k.sum,
            GROUP,
            &[s.long.device()?, s.parts.device()?],
            &[int(s.parts.words())],
        )
    }

    /// The network as it is now.
    pub fn weights(self) -> Result<Weights> {
        let layer = |s: &Side| {
            let of = |m: &Mem| fit(m.host()?, [1, s.at.out], [1, s.real[1]]);
            let kept = s.w.host()?;
            let w = match &self.k.way {
                Way::Plain(_) => fit(kept, [s.at.inp, s.at.out], s.real)?,
                _ => fit(&cores::plain(&s.at, kept)?, [s.at.inp, s.at.out], s.real)?,
            };
            Ok([w, of(&s.bias)?, of(&s.mean)?, of(&s.var)?])
        };
        let (own, real) = self.layers.last().map_or((1, 1), |s| (s.at.out, s.real[1]));
        Ok(Weights {
            mix: self.mix.host()?.to_vec(),
            offset: self.offset.host()?.to_vec(),
            layers: self.layers.iter().map(layer).collect::<Result<_>>()?,
            head: fit(self.head.host()?, [own, self.classes], [real, self.classes])?,
        })
    }
}

/// Pictures that a [`Seer`] takes at a time.
const ROOM: usize = 1024;

/// A network that answers on a device.
pub(crate) struct Seer {
    net: Pupil,
    /// The most ways to look at a picture.
    ways: usize,
    /// The answers for the pictures it has.
    held: Mem,
    /// What the device is told of the ways.
    takes: Vec<i32>,
}

impl Seer {
    /// Brings a network to a device, for pictures like those of `plan`, of which
    /// it takes none itself, seen in up to `ways` ways.
    pub fn new(device: Device, plan: &Plan<'_>, start: &Weights, ways: usize) -> Result<Self> {
        let dev = opened(device)?;
        Self::over(&dev, plan, start, ways, lot_for(&*dev, plan, false))
    }

    fn over(
        dev: &Arc<dyn Driver>,
        plan: &Plan<'_>,
        start: &Weights,
        ways: usize,
        lot: usize,
    ) -> Result<Self> {
        let plan = Plan {
            batch: ROOM,
            steps: ways,
            room: ROOM,
            ..plan.clone()
        };
        Ok(Self {
            net: Pupil::with(dev, &plan, start, [lot, cores::NEAR], false)?,
            ways,
            held: Mem::new(dev, ROOM * plan.classes)?,
            takes: Vec::new(),
        })
    }

    /// Writes into `out`, `[picture, class]`, the sums over `ways` of what the
    /// network says of `pixels`, which are of the plan's kind and lie `apart`,
    /// times their shares.
    pub fn answer(
        &mut self,
        pixels: Pixels<'_>,
        apart: [usize; 3],
        ways: &[(Take, f32)],
        out: &mut [f32],
    ) -> Result<()> {
        let [h, w, colours] = self.net.size;
        let (each, classes) = (h * w * colours, self.net.classes);
        let n = out.len() / classes;
        let count = match pixels {
            Pixels::Bytes(p) => p.len(),
            Pixels::Floats(p) => p.len(),
        };
        if count != n * each || out.len() != n * classes || ways.len() > self.ways {
            return Err(StatError::InvalidParameter("a network of another shape"));
        }
        self.net.apart = apart;
        for (i, out) in out.chunks_mut(ROOM * classes).enumerate() {
            let part = i * ROOM * each..(i * ROOM * each + out.len() / classes * each);
            match pixels {
                Pixels::Bytes(p) => self.net.pixels.write(&p[part])?,
                Pixels::Floats(p) => self.net.pixels.write(bytes_of(&p[part]))?,
            }
            self.some(ways, out)?;
        }
        Ok(())
    }

    /// The same for the pictures that the device has.
    fn some(&mut self, ways: &[(Take, f32)], out: &mut [f32]) -> Result<()> {
        let net = &mut self.net;
        let n = out.len() / net.classes;
        let len = 2 * ways.len() * n;
        if self.takes.len() < len {
            self.takes = try_vec(len, 0)?;
        }
        let takes = &mut self.takes[..len];
        for (takes, (way, _)) in takes.chunks_exact_mut(2 * n).zip(ways) {
            for (row, to) in takes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                *to = Take { row, ..*way }.words();
            }
        }
        net.takes.write(bytes(takes))?;
        let Some(last) = net.layers.last() else {
            return Ok(());
        };
        let held = self.held.written();
        let by = 1.0 / last.real[1] as f32;
        for (i, (_, share)) in ways.iter().enumerate() {
            for from in (0..n).step_by(net.lot) {
                let lot = net.lot.min(n - from);
                net.ahead(i * n + from, (0, lot), false)?;
                net.say(last, 0, lot)?;
                let many = lot * net.classes;
                net.go(
                    net.k.hold,
                    many,
                    &[held, net.answers.device()?],
                    &[
                        int(many),
                        int(from * net.classes),
                        bits(share * by),
                        i32::from(i > 0),
                    ],
                )?;
            }
        }
        out.copy_from_slice(&self.held.host()?[..out.len()]);
        Ok(())
    }
}

fn try_zeros(n: usize) -> Result<Vec<f32>> {
    try_vec(n, 0.0)
}

/// About how many pictures go through a network at a time.
fn lot_for(dev: &dyn Driver, plan: &Plan<'_>, learns: bool) -> usize {
    match Kind::of(dev, plan, learns) {
        Kind::Plain => LOT,
        Kind::Cores => cores::LOT,
        Kind::Direct => direct::lot(plan),
    }
}

/// Matrices of so many rows and columns with others: the last ones are gone, or
/// those that there weren't are of zeros.
fn fit(v: &[f32], from: [usize; 2], to: [usize; 2]) -> Result<Vec<f32>> {
    let ([rows, cols], [down, across]) = (from.map(|n| n.max(1)), to.map(|n| n.max(1)));
    let mut all = try_zeros(v.len() / (rows * cols) * down * across)?;
    for (to, v) in all.chunks_mut(down * across).zip(v.chunks(rows * cols)) {
        for (to, v) in to.chunks_mut(across).zip(v.chunks(cols)) {
            let n = to.len().min(v.len());
            to[..n].copy_from_slice(&v[..n]);
        }
    }
    Ok(all)
}

/// The network as it answers on every device there is to test, with `lot`
/// pictures at a time, and how many digits its numbers have.
#[cfg(test)]
pub(crate) fn seers(
    plan: &Plan<'_>,
    start: &Weights,
    ways: usize,
    lot: usize,
) -> Vec<(&'static str, usize, Result<Seer>)> {
    let all = super::tests::devices().iter();
    let over = |dev| Seer::over(dev, plan, start, ways, lot);
    all.map(|(name, dev)| (*name, over(dev)))
        .map(|(name, s)| (name, s.as_ref().map_or(0, |s| s.net.digits()), s))
        .collect()
}

/// The network on every device there is to test, with `lot` pictures at a time and
/// about `near` bytes of their points, or as many as usual.
#[cfg(test)]
pub(crate) fn pupils(
    plan: &Plan<'_>,
    start: &Weights,
    lot: usize,
    near: Option<usize>,
) -> Vec<(&'static str, usize, Result<Pupil>)> {
    let all = super::tests::devices().iter();
    let near = near.unwrap_or(cores::NEAR);
    let over = |dev| Pupil::with(dev, plan, start, [lot, near], true);
    all.map(|(name, dev)| (*name, over(dev)))
        .map(|(name, net)| (name, net.as_ref().map_or(0, Pupil::digits), net))
        .collect()
}

/// The network `many` times on the first CUDA device, each with a queue of its own.
#[cfg(test)]
pub(crate) fn twins(
    plan: &Plan<'_>,
    start: &Weights,
    [lot, near]: [usize; 2],
    many: usize,
) -> Result<Vec<Pupil>> {
    static QUEUES: Mutex<Vec<Arc<dyn Driver>>> = Mutex::new(Vec::new());
    let mut all = QUEUES.lock().unwrap_or_else(PoisonError::into_inner);
    while all.len() < many {
        all.push(super::driver(crate::engine::Device::Cuda(0))?);
    }
    let over = |dev| Pupil::with(dev, plan, start, [lot, near], true);
    all.iter().take(many).map(over).collect()
}

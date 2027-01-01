//! The kernels of the network for GPUs with tensor cores.
//!
//! NVIDIA's GPUs since Ampere multiply small matrices whose numbers lie in the
//! registers of a wave, more of them in a clock than any other way, and twice as
//! many of 16 bits. Bringing them there takes longer than multiplying them. So the
//! products are kernels of their own, in which a wave has one point, sixteen blocks
//! of the result, and the numbers of the next step on their way, and the waves of a
//! group take the same point, so that most of what one of them asks for another has
//! brought near. The kernels before and after them take maps to the points and back,
//! sixteen tiles whole to a wave.
//!
//! What a pass adds up over a shard is kept as sums over blocks of sixteen tiles,
//! which whoever needs a shard's adds up itself.
//!
//! Points take more room than maps, and their products read them again and again.
//! So a layer goes over a lot in parts whose points the GPU's cache holds, and on
//! the way back it works out again those of what goes in.

pub(super) mod forward;

pub(super) use forward::{plain, seated, squares, Forward};

use super::super::dialect::{Dialect, Ty, GROUP};
use super::super::text::{bits, int, Text};
use super::super::{Driver, Mem};
use super::{Layer, Plan, Pupil, POINTS, SHARD};
use crate::error::Result;

/// Pictures that go through the network at a time, about.
pub(super) const LOT: usize = 256;
/// The waves of a group.
const WAVES: usize = GROUP / 32;
/// The rows of a product, and the numbers of 16 bits that it adds up for each.
const ROWS: usize = 16;
/// The most tiles of a picture: a group puts them together.
const MOST: usize = 64;
/// The bytes of points at a time, about: half of what the cache of a GPU that is
/// small for its kind holds.
pub(super) const NEAR: usize = 24 << 20;
/// Numbers of 16 bits after those at the points: whoever takes four blocks at once
/// reads on where fewer are left.
pub(super) const ROOM: usize = 3 * POINTS * ROWS * ROWS;

/// The tiles of a picture with those that are there so that pictures and waves
/// start together.
fn tiles(l: &Layer) -> usize {
    match l.tiles() {
        n if n <= ROWS => n.next_power_of_two(),
        n => n.next_multiple_of(ROWS),
    }
}

/// Whether a device has tensor cores, and the kernels here take a network's
/// pictures.
pub(super) fn take(dev: &dyn Driver, plan: &Plan<'_>) -> bool {
    dev.cores() > 0 && plan.layers.iter().all(|l| tiles(l) <= MOST)
}

/// So many channels with those that make whole blocks of them.
pub(super) fn whole(channels: usize) -> usize {
    channels.next_multiple_of(ROWS)
}

/// The blocks of sixteen tiles of so many pictures.
fn blocks(l: &Layer, pictures: usize) -> usize {
    (pictures * tiles(l)).div_ceil(ROWS)
}

/// The tiles of so many pictures, by whole blocks.
pub(super) fn rows(l: &Layer, pictures: usize) -> usize {
    ROWS * blocks(l, pictures)
}

/// How many of a lot's pictures a layer takes at a time so that the points of what
/// goes in and comes out take about `near` bytes.
fn part(l: &Layer, lot: usize, near: usize) -> usize {
    let each = 2 * POINTS * tiles(l) * (l.inp + l.out);
    let mut n = lot;
    while n > SHARD && each * n > near {
        n = n.div_ceil(2).next_multiple_of(SHARD);
    }
    n
}

/// The numbers that a lot has at the points at a time, about `near` bytes: of what
/// comes out of a layer, and of what goes in.
pub(super) fn points(layers: &[Layer], lot: usize, near: usize) -> [usize; 2] {
    let of = |l: &Layer| {
        let rows = rows(l, part(l, lot, near));
        [l.out, l.inp].map(|channels| POINTS * rows * channels)
    };
    let most = |a: [usize; 2], b: [usize; 2]| [a[0].max(b[0]), a[1].max(b[1])];
    layers.iter().map(of).fold([0; 2], most)
}

/// How many numbers there are of the sums by blocks: of maps, and of the slopes
/// by them.
pub(super) fn sums(layers: &[Layer], lot: usize) -> [usize; 2] {
    let most = |f: &dyn Fn(&Layer) -> usize| layers.iter().map(f).max().unwrap_or(0);
    let pictures = layers.last().map_or(0, |l| lot * l.out);
    [
        4 * most(&|l| blocks(l, lot) * l.out),
        2 * most(&|l| blocks(l, lot) * l.inp).max(pictures),
    ]
}

/// What the kernels are written with.
///
/// A block of points has sixteen tiles by sixteen channels at each of the 36
/// points, one after another: twice a pair of words for each thread of a wave, a
/// word being two channels of a tile, as they have the first factor of a product.
/// The first pairs have the first eight channels, and the words of a pair are of
/// tiles eight apart. A block of a product is of sixteen tiles by eight channels,
/// a pair for a thread, and so is one of weights, of sixteen channels that go in by
/// eight that come out.
///
/// A number that comes from memory takes hundreds of clocks, in which as many
/// others can start. So kernels ask for all that they can before they need it, by
/// pairs, since the smaller ones would take as long.
pub(super) const HELP: &str = "
#define WAVES (GROUP / 32)
#define PRAGMA(x) _Pragma(#x)
#define SOME(n) PRAGMA(unroll n)
#define FULL PRAGMA(unroll)
struct __align__(16) Four { float v[4]; };
struct __align__(8) Two { float v[2]; };
struct __align__(8) Pair { uint v[2]; };
#define LD4(p) (*(const Four*)(p))
#define LD2(p) (*(const Two*)(p))
DECL void put2(float* p, float a, float b) { Two v; v.v[0] = a; v.v[1] = b; *(Two*)p = v; }
DECL Pair take2(const uint* from) { return *(const Pair*)from; }
DECL void lay2(uint* to, uint x, uint y) { Pair v; v.v[0] = x; v.v[1] = y; *(Pair*)to = v; }

/// Adds to `c` a block of 16 rows and 8 columns of a product of 16 numbers of 16
/// bits for each. All threads of a wave call it together.
DECL void mma16(float (&c)[4], uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
	asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\"
		: \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])
		: \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));
}
template <int A, int B>
DECL void clear(float (&g)[A][B]) { FULL EACH(i, A) FULL EACH(j, B) g[i][j] = 0.0f; }
template <int A, int B, int C>
DECL void clear(float (&g)[A][B][C]) { FULL EACH(i, A) clear(g[i]); }
/// A thread's wave, its place there, and that place as one of eight by four.
struct Lane { int wave, own, g, l; };
DECL Lane lane_(int tid) {
	Lane t;
	t.wave = tid / 32;
	t.own = tid % 32;
	t.g = t.own / 4;
	t.l = t.own % 4;
	return t;
}

/// 2 to a power, and one over a number, about.
DECL float two_to(float x) {
	float r;
	asm(\"ex2.approx.ftz.f32 %0, %1;\" : \"=f\"(r) : \"f\"(x));
	return r;
}
DECL float one_over(float x) {
	float r;
	asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(r) : \"f\"(x));
	return r;
}

/// Two numbers of 16 bits, and a word of them.
DECL uint half2(float x, float y) {
	uint r;
	asm(\"{ .reg .b16 a, b; cvt.rn.f16.f32 a, %1; cvt.rn.f16.f32 b, %2; mov.b32 %0, {a, b}; }\" : \"=r\"(r) : \"f\"(x), \"f\"(y));
	return r;
}
DECL void floats2(uint w, float& x, float& y) {
	asm(\"{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }\" : \"=f\"(x), \"=f\"(y) : \"r\"(w));
}
/// The first halves of two words, and the second ones.
DECL uint low_(uint x, uint y) { return (x & 0xffffu) | y << 16; }
DECL uint high_(uint x, uint y) { return x >> 16 | (y & 0xffff0000u); }

DECL float open_(float x) { return one_over(1.0f + two_to(x * (-1.44269504f * STEEP))); }
DECL float lean_(float x) { float g = open_(x); return fma(STEEP * x * g, 1.0f - g, g); }

/// The number of the `i`th of the four channels of a thread in its block, from
/// that of the first on.
DECL int own_(int i) { return i / 2 * 8 + i % 2; }

/// Two channels of a tile at the points. The first tile of a pair waits in the
/// group's memory for the second: memory takes whole lines two and a half times as
/// fast as every other word of them.
#define LEAVE_(to, second, v) FULL EACH(m, 18) { \
		Pair now; \
		FULL EACH(i, 2) now.v[i] = half2(v[0][2 * m + i], v[1][2 * m + i]); \
		if (second) { \
			Pair was = first_[uint(m * GROUP) + tid]; \
			FULL EACH(i, 2) lay2((to) + (2 * m + i) * 128, was.v[i], now.v[i]); \
		} else first_[uint(m * GROUP) + tid] = now; \
	}

/// The sum over the eight threads of a wave that have the same channels.
DECL float all_(float v) {
	v += __shfl_xor_sync(0xffffffffu, v, 4);
	v += __shfl_xor_sync(0xffffffffu, v, 8);
	return v + __shfl_xor_sync(0xffffffffu, v, 16);
}

/// Joins what blocks say of a channel's numbers: how many there are, one of them,
/// and the sums of how far the others are from that and of the squares.
struct Joined {
	float one, n, a, b;
};
DECL void join_(Joined& to, const Four& v) {
	float d = v.v[1] - to.one;
	to.n += v.v[0];
	to.a += fma(v.v[0], d, v.v[2]);
	to.b += fma(d, fma(v.v[0], d, 2.0f * v.v[2]), v.v[3]);
}
/// Their mean, and one over their deviation.
DECL void tell_(const Joined& of, float& mean, float& by) {
	float n = 1.0f / of.n, a = of.a * n, b = fma(-a, a, of.b * n);
	mean = of.one + a;
	by = 1.0f / sqrtf((b > 0.0f ? b : 0.0f) + EPS);
}
";

/// What the first filters say of the pictures, as [`super::LOOK`] has it: a wave
/// takes 64 pixels one after another.
const LOOK: &str = "
	Lane t = lane_(int(tid));
	int places = @h * @w, many = (places + 63) / 64, wave = int(bid) * WAVES + t.wave;
	int i = wave / many, first = wave % many * 64;
	if (i >= @lot) return;
	const int DEEP = (PATCH + 15) / 16, WIDE = (PATCH + 7) / 8;
	int row = i1[2 * (@first + i)], view = i1[2 * (@first + i) + 1];
	int down = ((view >> 8) & 255) - 128, right = ((view >> 16) & 255) - 128;
	uint start = uint(row) * uint(@each);
	uint w[DEEP][WIDE][2];
	float a[WIDE][2], b[WIDE][2];
	FULL EACH(n, WIDE) {
		// The filters' numbers for this thread's column and rows of a factor.
		FULL EACH(d, DEEP) FULL EACH(j, 2) {
			int c = 8 * n + t.g, r = 16 * d + 8 * j + 2 * t.l;
			float x = c < PATCH && r < PATCH ? i3[r * PATCH + c] : 0.0f;
			float y = c < PATCH && r + 1 < PATCH ? i3[(r + 1) * PATCH + c] : 0.0f;
			w[d][n][j] = half2(x, y);
		}
		FULL EACH(j, 2) {
			int c = least_(8 * n + 2 * t.l + j, PATCH - 1);
			a[n][j] = i4[c];
			b[n][j] = i4[PATCH + c];
		}
	}
	float mean[COLOURS], by[COLOURS];
	FULL EACH(c, COLOURS) {
		mean[c] = i2[2 * c];
		by[c] = i2[2 * c + 1];
	}
	EACH(s, 4) {
		uint v[DEEP][4];
		FULL EACH(d, DEEP) FULL EACH(m, 4) {
			// Two of the numbers of a pixel's patch.
			int q = first + 16 * s + t.g + m % 2 * 8;
			float x[2];
			FULL EACH(k, 2) {
				int j = 16 * d + 2 * t.l + m / 2 * 8 + k, c = j % COLOURS;
				bool on = j < PATCH && q < places;
				j /= COLOURS;
				int r = mirror_(least_(q / @w + j / 2, @h - 1) + down, @h);
				int l = mirror_(least_(q % @w + j % 2, @w - 1) + right, @w);
				if ((view & 1) != 0) l = @w - 1 - l;
				x[k] = 0.0f;
				if (on) x[k] = (float(i0[start + uint(r * @down + l * @across + c * @deep)]) - mean[c]) * by[c];
			}
			v[d][m] = half2(x[0], x[1]);
		}
		float z[WIDE][4];
		clear(z);
		FULL EACH(d, DEEP) FULL EACH(n, WIDE)
			mma16(z[n], v[d][0], v[d][1], v[d][2], v[d][3], w[d][n][0], w[d][n][1]);
		FULL EACH(e, 2) {
			int q = first + 16 * s + t.g + e * 8;
			if (q >= places) continue;
			uint* to = (uint*)o0 + uint(i * places + q) * uint(@out / 2) + t.l;
			FULL EACH(n, WIDE) if (8 * n + 2 * t.l < PATCH) {
				float x = z[n][2 * e], y = z[n][2 * e + 1];
				to[4 * n] = half2(x + a[n][0], y + a[n][1]);
				to[4 * n + PATCH / 2] = half2(b[n][0] - x, b[n][1] - y);
			}
			// Those that fill up a block.
			for (int m = PATCH + t.l; m < @out / 2; m += 4) to[m - t.l] = 0u;
		}
	}
";

/// A layer's inputs at the points, normalized and bent. If there are blocks to
/// `join` for a shard, of `held`, it first works out how those are normalized.
/// Buffers: points, moments; maps, blocks, biases.
const ENTER: &str = "
	SHARED Pair first_[GROUP * 18];
	Lane t = lane_(int(tid));
	int many = @inp / 16, wave = int(bid) * WAVES + t.wave, rb = wave / many, ib = wave % many;
	if (rb >= @blocks) return;
	int block = @start + rb, shard = block * 16 / @tiles / SHARD, c = 16 * ib + 2 * t.l;
	float* kept = o1 + 2 * uint((@ghost + shard) * @inp + c);
	float by[4], shift[4], bias[4];
	FULL EACH(i, 4) bias[i] = i2[c + own_(i)];
	if (@join > 0) {
		int from = shard * @join, to = least_(from + @join, @held);
		const float* parts = i1 + 4 * c;
		Joined all[4];
		FULL EACH(i, 4) {
			all[i].one = parts[4 * (from * @inp + own_(i)) + 1];
			all[i].n = all[i].a = all[i].b = 0.0f;
		}
		SOME(4) for (int k = from + t.g; k < to; k += 8) {
			Four v[4];
			FULL EACH(i, 4) v[i] = LD4(parts + 4 * (k * @inp + own_(i)));
			FULL EACH(i, 4) join_(all[i], v[i]);
		}
		bool first = block * 16 % (SHARD * @tiles) == 0 && t.g == 0;
		FULL EACH(i, 4) {
			float mean;
			all[i].n = i == 0 ? all_(all[i].n) : all[0].n;
			all[i].a = all_(all[i].a);
			all[i].b = all_(all[i].b);
			tell_(all[i], mean, by[i]);
			shift[i] = fma(-mean, by[i], bias[i]);
			if (first) put2(kept + 2 * own_(i), mean, by[i]);
		}
	} else {
		Two m[4];
		FULL EACH(i, 4) m[i] = LD2(kept + 2 * own_(i));
		FULL EACH(i, 4) {
			by[i] = m[i].v[1];
			shift[i] = fma(-m[i].v[0], by[i], bias[i]);
		}
	}
	uint half = uint(@inp / 2);
	uint* to = (uint*)o0 + uint(rb * many + ib) * (36 * 128) + 2 * t.own;
	EACH(f, 4) {
		int row = 16 * block + t.g + f % 2 * 8, pic = row / @tiles, q = row % @tiles;
		int top = q / @across * 4 - 1, left = q % @across * 4 - 1;
		bool live = pic < @lot && q < @each, high[6], wide[6];
		uint down[6], right[6];
		FULL EACH(k, 6) {
			high[k] = live && top + k >= 0 && top + k < @h;
			wide[k] = left + k >= 0 && left + k < @w;
			down[k] = high[k] ? uint((pic * @h + top + k) * @w) * half : 0u;
			right[k] = wide[k] ? uint(left + k) * half : 0u;
		}
		const uint* from = (const uint*)i0 + (c / 2 + f / 2 * 4);
		uint raw[36];
		FULL EACH(u, 36) raw[u] = from[down[u / 6] + right[u % 6]];
		float b0 = f < 2 ? by[0] : by[2], b1 = f < 2 ? by[1] : by[3];
		float s0 = f < 2 ? shift[0] : shift[2], s1 = f < 2 ? shift[1] : shift[3];
		float v[2][36];
		FULL EACH(u, 36) {
			bool in = high[u / 6] && wide[u % 6];
			float x, y;
			floats2(raw[u], x, y);
			x = fma(x, b0, s0);
			y = fma(y, b1, s1);
			v[0][u] = in ? x * open_(x) : 0.0f;
			v[1][u] = in ? y * open_(y) : 0.0f;
		}
		FULL EACH(j, 2) {
			FULL EACH(k, 6) into_(v[j] + k, 6);
			FULL EACH(r, 6) into_(v[j] + 6 * r, 1);
		}
		LEAVE_(to + f / 2 * 64, f % 2, v)
	}
";

/// The products of two factors at the points: `blocks` of 16 rows of the first, which
/// has `many` blocks of 16 columns, by `wide` ones of 8 columns of the second. A
/// wave has four of each, and the waves of a group lie `side` beside one another.
/// While a wave multiplies some rows it already asks for them of the next step, and
/// for the columns of the one after. Where fewer blocks are left it takes others,
/// for nothing: asking for each would hold up all. Buffers: products; first factors,
/// second ones.
const TIMES: &str = "
	Lane t = lane_(int(tid));
	int high = WAVES / @side, strips = (@wide + 4 * @side - 1) / (4 * @side), u = int(bid) % 36, at = int(bid) / 36;
	int rb = (at / strips * high + t.wave / @side) * 4, nb = (at % strips * @side + t.wave % @side) * 4;
	if (rb >= @blocks || nb >= @wide) return;
	const uint *a[4], *b = (const uint*)i1 + (uint(nb) * (36 * 64) + uint(u * 64) + 2 * t.own);
	FULL EACH(i, 4) a[i] = (const uint*)i0 + (uint((rb + (rb + i < @blocks ? i : 0)) * @many) * (36 * 128) + uint(u * 128) + 2 * t.own);
	uint next = uint(@wide) * (36 * 64);
	Pair x[4][2], y[2][4];
	float z[4][4][4];
	clear(z);
#define ROWS(r) { FULL EACH(j, 2) x[r][j] = take2(a[r] + j * 64); a[r] += 36 * 128; }
#define COLUMNS(m) { FULL EACH(n, 4) y[m][n] = take2(b + n * (36 * 64)); b += next; }
	FULL EACH(r, 4) ROWS(r)
	COLUMNS(0)
	if (@many > 1) COLUMNS(1)
	for (int k = 0; k < @many; k += 2)
		FULL EACH(m, 2) if (k + m < @many) {
			FULL EACH(r, 4) {
				FULL EACH(n, 4) mma16(z[r][n], x[r][0].v[0], x[r][0].v[1], x[r][1].v[0], x[r][1].v[1], y[m][n].v[0], y[m][n].v[1]);
				if (k + m + 1 < @many) ROWS(r)
			}
			if (k + m + 2 < @many) COLUMNS(m)
		}
	uint* to = (uint*)o0 + (uint(rb * @wide + nb) * (36 * 64) + uint(u * 64) + 2 * t.own);
	FULL EACH(r, 4) FULL EACH(n, 4)
		if (rb + r < @blocks && nb + n < @wide)
			lay2(to + uint(r * @wide + n) * (36 * 64), half2(z[r][n][0], z[r][n][1]), half2(z[r][n][2], z[r][n][3]));
";

/// A layer's outputs from their points, pooled if it does, and what normalizes
/// them, by blocks. Buffers: maps, where the largest of each square was, blocks;
/// points.
const LEAVE: &str = "
	Lane t = lane_(int(tid));
	int wide = @out / 8, wave = int(bid) * WAVES + t.wave, rb = wave / wide, nb = wave % wide;
	if (rb >= @blocks) return;
	int block = @start + rb, c = 8 * nb + 2 * t.l, code = 0;
	const uint* from = (const uint*)i0 + (uint(wave) * (36 * 64) + 2 * t.own);
	Pair raw[36];
	FULL EACH(u, 36) raw[u] = take2(from + u * 64);
#if POOL
	const int side = 2;
	int h = @h / 2, w = @w / 2;
#else
	const int side = 4;
	int h = @h, w = @w;
#endif
	uint half = uint(@out / 2);
	float n = 0.0f, one[2], s[2], ss[2];
	FULL EACH(e, 2) {
		float z[2][36];
		FULL EACH(u, 36) floats2(raw[u].v[e], z[0][u], z[1][u]);
		FULL EACH(j, 2) {
			FULL EACH(r, 6) read_(z[j] + 6 * r, 1);
			FULL EACH(k, 4) read_(z[j] + k, 6);
		}
		uint said[side * side];
		FULL EACH(q, side * side) {
			float v[2];
			FULL EACH(j, 2) {
#if POOL
				const float* own = z[j] + 12 * (q / 2) + 2 * (q % 2);
				int m = 0, n = 2;
				float top = own[0], low = own[6];
				if (own[1] > top) { top = own[1]; m = 1; }
				if (own[7] > low) { low = own[7]; n = 3; }
				if (low > top) { top = low; m = n; }
				code |= m << (16 * e + 8 * j + 2 * q);
				v[j] = top;
#else
				v[j] = z[j][6 * (q / 4) + q % 4];
#endif
			}
			said[q] = half2(v[0], v[1]);
		}
		if (e == 0) {
			floats2(__shfl_sync(0xffffffffu, said[0], t.l), one[0], one[1]);
			FULL EACH(j, 2) s[j] = ss[j] = 0.0f;
		}
		int row = 16 * block + t.g + 8 * e, pic = row / @tiles, q = row % @tiles;
		int y = q / @across * side, x = q % @across * side;
		bool live = pic < @lot && q < @each;
		uint* to = (uint*)o0 + (uint((pic * h + y) * w + x) * half + uint(c / 2));
		FULL EACH(i, side * side) {
			bool on = live && y + i / side < h && x + i % side < w;
			if (on) to[uint(i / side * w + i % side) * half] = said[i];
			float v[2];
			floats2(said[i], v[0], v[1]);
			n += on ? 1.0f : 0.0f;
			FULL EACH(j, 2) {
				float d = on ? v[j] - one[j] : 0.0f;
				s[j] += d;
				ss[j] = fma(d, d, ss[j]);
			}
		}
	}
#if POOL
	o1[(block * wide + nb) * 32 + t.own] = code;
#endif
	n = all_(n);
	FULL EACH(j, 2) {
		Four m;
		m.v[0] = n;
		m.v[1] = one[j];
		m.v[2] = all_(s[j]);
		m.v[3] = all_(ss[j]);
		if (t.g == 0) *(Four*)(o2 + 4 * (block * @out + c + j)) = m;
	}
";

/// What the network says of a picture, and if it learns the loss's slopes by
/// that and by the last maps, of which the largest numbers alone count; a group
/// for each picture. First it finds these. Buffers: the largest numbers, what they
/// were before the activation, where they are, answers or their slopes, slopes by
/// the maps, moments, sums of slopes by pictures; maps, blocks, biases, takes,
/// classes, last weights.
const LARGEST: &str = "
	SHARED float part[LINE * WAVES];
	int pic = int(bid), shard = pic / SHARD, from = shard * @join, to = least_(from + @join, @held);
	int lane = int(tid) % 32, wave = int(tid) / 32;
	if (pic >= @lot) return;
	const ushort* map = i0 + uint(pic * @size) * uint(@out);
	uint base = uint(pic * @out), said = uint(pic * @classes);
	for (int c = int(tid); c < @out; c += GROUP) {
		uint own = 2 * uint((@ghost + shard) * @out + c);
		float mean, by, bias = i2[c], top = 0.0f, high = 0.0f;
		if (@join > 0) {
			const float* parts = i1 + 4 * c;
			Joined all;
			all.one = parts[4 * (from * @out) + 1];
			all.n = all.a = all.b = 0.0f;
			SOME(8) for (int k = from; k < to; k++) {
				Four v = LD4(parts + 4 * (k * @out));
				join_(all, v);
			}
			tell_(all, mean, by);
			if (pic % SHARD == 0) put2(o5 + own, mean, by);
		} else {
			mean = o5[own];
			by = o5[own + 1];
		}
		int at = 0;
		SOME(8) EACH(q, @size) {
			float x, none;
			floats2(map[uint(q * @out + c)], x, none);
			x = (x - mean) * by;
			float y = x + bias;
			y *= open_(y);
			if (q == 0 || y > top) { top = y; high = x; at = q; }
		}
		o0[base + uint(c)] = top;
		if (@join == 0) continue;
		o1[base + uint(c)] = high;
		o2[base + uint(c)] = at;
	}
	SYNC_ALL;
";

/// Then it multiplies them by the last weights.
pub(super) const ANSWER: &str = "
	for (int first = 0; first < @classes; first += LINE) {
		int most = least_(LINE, @classes - first);
		for (int j = 0; j < most; j += 8) {
			// Eight sums at once: each lane passes on those that it does not keep.
			float s[8], w[8], a[4], b[2];
			FULL EACH(i, 8) s[i] = 0.0f;
			for (int c = int(tid); c < @out; c += GROUP) {
				float x = o0[base + uint(c)];
				FULL EACH(i, 8) w[i] = i5[c * @classes + first + least_(j + i, most - 1)];
				FULL EACH(i, 8) s[i] = fma(x, w[i], s[i]);
			}
			bool x = (lane & 4) != 0, y = (lane & 2) != 0, z = (lane & 1) != 0;
			FULL EACH(i, 4) a[i] = (x ? s[4 + i] : s[i]) + __shfl_xor_sync(0xffffffffu, x ? s[i] : s[4 + i], 4);
			FULL EACH(i, 2) b[i] = (y ? a[2 + i] : a[i]) + __shfl_xor_sync(0xffffffffu, y ? a[i] : a[2 + i], 2);
			float v = (z ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, z ? b[0] : b[1], 1);
			v += __shfl_xor_sync(0xffffffffu, v, 8);
			v += __shfl_xor_sync(0xffffffffu, v, 16);
			if (lane < 8 && j + lane < most) part[(j + lane) * WAVES + wave] = v;
		}
		SYNC;
		if (int(tid) < most) {
			float s = 0.0f;
			FULL EACH(k, WAVES) s += part[int(tid) * WAVES + k];
			o3[said + uint(first) + tid] = s;
		}
		SYNC_ALL;
	}
";

/// The slopes of the loss by that.
pub(super) const LOSS: &str = "
	int goal = i4[i3[2 * (@first + pic)]];
	float by = fbits(@by), off = fbits(@smooth) / float(@classes), top = -3e38f, all = 0.0f;
	for (int j = int(tid); j < @classes; j += GROUP) top = fmaxf(top, o3[said + uint(j)] * by);
	FULL for (int d = 16; d > 0; d /= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, d));
	if (lane == 0) part[wave] = top;
	SYNC;
	FULL EACH(k, WAVES) top = fmaxf(top, part[k]);
	SYNC;
	for (int j = int(tid); j < @classes; j += GROUP) all += exp(o3[said + uint(j)] * by - top);
	FULL for (int d = 16; d > 0; d /= 2) all += __shfl_xor_sync(0xffffffffu, all, d);
	if (lane == 0) part[wave] = all;
	SYNC;
	all = 0.0f;
	FULL EACH(k, WAVES) all += part[k];
	for (int j = int(tid); j < @classes; j += GROUP) {
		float share = exp(o3[said + uint(j)] * by - top) / all;
		o3[said + uint(j)] = (share - off - (j == goal ? 1.0f - fbits(@smooth) : 0.0f)) * by * UP;
	}
	SYNC_ALL;
";

/// And those by the last maps.
const SLOPES: &str = "
	for (int c = int(tid); c < @out; c += GROUP) {
		float s = 0.0f, d, none, z = o1[base + uint(c)], bias = i2[c];
		int at = o2[base + uint(c)];
		SOME(8) EACH(j, @classes) s = fma(o3[said + uint(j)], i5[c * @classes + j], s);
		uint short_ = half2(s, 0.0f);
		floats2(short_, d, none);
		d *= lean_(z + bias);
		EACH(q, @size) o4[uint(pic * @size + q) * uint(@out) + uint(c)] = ushort(q == at ? short_ : 0u);
		put2(o6 + 2 * (base + uint(c)), d, d * z);
	}
";

/// The slopes by a layer's outputs at the points, from those by what the layer
/// after reads. It first adds up those of each shard, from `join` blocks for each
/// of the `held`. Buffers: points, sums; slopes, maps, moments, biases, blocks,
/// places of the largest.
const SPREAD: &str = "
	SHARED Pair first_[GROUP * 18];
	Lane t = lane_(int(tid));
	int many = @out / 16, wave = int(bid) * WAVES + t.wave, rb = wave / many, ob = wave % many;
	if (rb >= @blocks) return;
	int block = @start + rb, shard = block * 16 / @tiles / SHARD, c = 16 * ob + 2 * t.l;
#if POOL
	const int side = 2;
	int h = @h / 2, w = @w / 2;
#else
	const int side = 4;
	int h = @h, w = @w;
#endif
	uint at = 2 * uint((@ghost + shard) * @out + c);
	float by[4], shift[4], bias[4], all[4], along[4];
	Two m[4];
	FULL EACH(i, 4) {
		m[i] = LD2(i2 + at + 2 * own_(i));
		bias[i] = i3[c + own_(i)];
		all[i] = along[i] = 0.0f;
	}
	int from = shard * @join, last = least_(from + @join, @held);
	SOME(4) for (int k = from + t.g; k < last; k += 8) {
		Two v[4];
		FULL EACH(i, 4) v[i] = LD2(i4 + 2 * (k * @out + c + own_(i)));
		FULL EACH(i, 4) {
			all[i] += v[i].v[0];
			along[i] += v[i].v[1];
		}
	}
	bool first = block * 16 % (SHARD * @tiles) == 0 && t.g == 0;
	float share = 1.0f / float(least_(SHARD, @lot - shard * SHARD) * h * w);
	FULL EACH(i, 4) {
		all[i] = all_(all[i]);
		along[i] = all_(along[i]);
		if (first) put2(o1 + at + 2 * own_(i), all[i], along[i]);
		by[i] = m[i].v[1];
		shift[i] = -m[i].v[0] * by[i];
		all[i] *= -share;
		along[i] *= -share;
	}
	uint half = uint(@out / 2);
	uint* to = (uint*)o0 + uint(rb * many + ob) * (36 * 128) + 2 * t.own;
	EACH(f, 4) {
		int row = 16 * block + t.g + f % 2 * 8, pic = row / @tiles, q = row % @tiles;
		int y = q / @across * side, x = q % @across * side;
		// Pooling may leave nothing of the last tiles.
		bool live = pic < @lot && q < @each && y < h && x < w, late = f > 1;
		uint start = live ? uint((pic * h + y) * w + x) * half : 0u;
		start += uint(c / 2 + f / 2 * 4);
#if POOL
		int code = i5[(block * many + ob) * 64 + f / 2 * 32 + t.own] >> (f % 2 * 16);
#endif
		uint slopes[side * side], maps[side * side];
		bool on[side * side];
		FULL EACH(i, side * side) {
			on[i] = live && y + i / side < h && x + i % side < w;
			uint own = start + (on[i] ? uint(i / side * w + i % side) * half : 0u);
			slopes[i] = uint(i0[own]);
			maps[i] = uint(i1[own]);
		}
		float b[2], o[2], g[2], n[2], a[2];
		FULL EACH(j, 2) {
			b[j] = late ? by[2 + j] : by[j];
			o[j] = late ? shift[2 + j] : shift[j];
			g[j] = late ? bias[2 + j] : bias[j];
			n[j] = late ? all[2 + j] : all[j];
			a[j] = late ? along[2 + j] : along[j];
		}
		float v[2][36];
		FULL EACH(j, 2) FULL EACH(u, 36) v[j][u] = 0.0f;
		FULL EACH(i, side * side) {
			float d[2], z[2];
			floats2(slopes[i], d[0], d[1]);
			floats2(maps[i], z[0], z[1]);
			FULL EACH(j, 2) {
				float x = fma(z[j], b[j], o[j]);
				float s = fma(a[j], x, fma(d[j], lean_(x + g[j]), n[j])) * b[j];
				s = s > UP ? UP : s < -UP ? -UP : s;
				s = on[i] ? s : 0.0f;
#if POOL
				int own = code >> (8 * j + 2 * i) & 3;
				FULL EACH(m, 4) v[j][(2 * (i / 2) + m / 2) * 6 + 2 * (i % 2) + m % 2] = m == own ? s : 0.0f;
#else
				v[j][6 * (i / 4) + i % 4] = s;
#endif
			}
		}
		FULL EACH(j, 2) {
			FULL EACH(k, 4) spread_(v[j] + k, 6);
			FULL EACH(r, 6) spread_(v[j] + 6 * r, 1);
		}
		LEAVE_(to + f / 2 * 64, f % 2, v)
	}
";

/// The gradient by a layer's weights at the points. A wave takes 32 channels that
/// go in by 64 that come out at a point, some for nothing where fewer are left, and
/// one of the `shares` of the blocks. A group has a point, with `high` times `side`
/// such cells. The channels of a pair lie in rows, or columns, of their own there.
/// Buffers: gradient; points of what goes in, and of the slopes.
const GATHER: &str = "
	SHARED Four held[GROUP * 4];
	Lane t = lane_(int(tid));
	int many = @inp / 16, wide = @out / 16, across = ((wide + 3) / 4 + @side - 1) / @side;
	int u = int(bid) % 36, at = int(bid) / 36, cell = t.wave / @shares, part = t.wave % @shares;
	int ib = (at / across * @high + cell / @side) * 2, ob = (at % across * @side + cell % @side) * 4;
	bool on = ib < many && ob < wide;
	float z[2][8][4];
	clear(z);
	if (on) {
		// Each thread has two channels of a block, and four times two tiles.
		const int block = 36 * 128;
		int own = u * 128 + t.g / 4 * 64 + 16 * t.l + t.g % 4 * 2;
		int begin = @blocks * part / @shares, left = @blocks * (part + 1) / @shares - begin;
		uint each = uint(many) * block, other = uint(wide) * block;
		const uint* a = (const uint*)i0 + (uint(begin) * each + uint(ib * block + own));
		const uint* b = (const uint*)i1 + (uint(begin) * other + uint(ob * block + own));
		Pair v[2][2], w[4][2];
#define LEFT(i) FULL EACH(j, 2) v[i][j] = take2(a + (i) * block + 8 * j);
#define RIGHT(n) FULL EACH(j, 2) w[n][j] = take2(b + (n) * block + 8 * j);
#define TURN(to, from) FULL EACH(j, 2) { \
			to[2 * j] = low_(from[0].v[j], from[1].v[j]); \
			to[2 * j + 1] = high_(from[0].v[j], from[1].v[j]); \
		}
		if (left > 0) {
			FULL EACH(i, 2) LEFT(i)
			FULL EACH(n, 4) RIGHT(n)
		}
		for (; left > 0; left--) {
			uint l[2][4], r[4];
			FULL EACH(i, 2) TURN(l[i], v[i])
			a += each;
			b += other;
			if (left > 1) FULL EACH(i, 2) LEFT(i)
			FULL EACH(n, 4) {
				TURN(r, w[n])
				if (left > 1) RIGHT(n)
				FULL EACH(i, 4) mma16(z[i / 2][2 * n + i % 2], l[i / 2][0], l[i / 2][1], l[i / 2][2], l[i / 2][3], r[i % 2], r[i % 2 + 2]);
			}
		}
	}
	if (@shares > 1)
		FULL EACH(q, 4) {
			float (*own)[4] = z[q / 2] + q % 2 * 4;
			if (on && part > 0) FULL EACH(n, 4) {
				Four now;
				FULL EACH(j, 4) now.v[j] = own[n][j];
				held[uint(n * GROUP) + tid] = now;
			}
			SYNC;
			if (on && part == 0)
				SOME(1) for (int k = 1; k < @shares; k++)
					FULL EACH(n, 4) {
						Four more = held[uint(n * GROUP + 32 * k) + tid];
						FULL EACH(j, 4) own[n][j] += more.v[j];
					}
			SYNC;
		}
	if (!on || part > 0) return;
	float* to = o0 + (uint(ib * wide + ob) * (36 * 256) + uint(u * 256 + 16 * t.g + 4 * t.l));
	FULL EACH(i, 2) {
		Four old[4][2];
		FULL EACH(n, 4) FULL EACH(h, 2) {
			FULL EACH(j, 4) old[n][h].v[j] = 0.0f;
			if (@add != 0 && ib + i < many && ob + n < wide) old[n][h] = LD4(to + uint(i * wide + n) * (36 * 256) + h * 128);
		}
		FULL EACH(n, 4) FULL EACH(h, 2)
			if (ib + i < many && ob + n < wide) {
				FULL EACH(j, 4) old[n][h].v[j] += z[i][2 * n + j % 2][2 * h + j / 2];
				*(Four*)(to + uint(i * wide + n) * (36 * 256) + h * 128) = old[n][h];
			}
	}
";

/// The slopes by a layer's inputs from their points, and the sums of those by the
/// normalized ones and of their products with these, by blocks. Tiles reach a pixel
/// into those around them: what they have there the threads of a group pass on, and
/// so a group has pictures as a whole. Buffers: slopes, blocks; points, maps,
/// moments, biases.
const BACK: &str = "
	SHARED uint edge[GROUP * 40];
	Lane t = lane_(int(tid));
	int wide = @inp / 8, across = (wide + @side - 1) / @side, own = t.wave / @side;
	int rb = int(bid) / across * @high + own, nb = int(bid) % across * @side + t.wave % @side;
	int block = @start + rb;
	bool on = own < @high && rb < @blocks && nb < wide;
	// Where what two channels of a tile of the group pass on lies: the rows above and
	// below it, and what the columns to its left and right have between those.
	int q[2], pic[2], place[2], line = (t.wave % @side * 4 + t.l) * (16 * @high) + 16 * own + t.g;
	bool live[2];
	float v[2][2][16];
	FULL EACH(e, 2) {
		int row = 16 * block + t.g + 8 * e;
		pic[e] = row / @tiles;
		q[e] = row % @tiles;
		live[e] = on && pic[e] < @lot && q[e] < @each;
		place[e] = (line + 8 * e) * 20;
	}
	if (on) {
		const uint* from = (const uint*)i0 + (uint(rb * wide + nb) * (36 * 64) + 2 * t.own);
		Pair raw[36];
		FULL EACH(u, 36) raw[u] = take2(from + u * 64);
		FULL EACH(e, 2) {
			float z[2][36];
			FULL EACH(u, 36) floats2(raw[u].v[e], z[0][u], z[1][u]);
			FULL EACH(j, 2) {
				FULL EACH(r, 6) from_(z[j] + 6 * r, 1);
				FULL EACH(k, 6) from_(z[j] + k, 6);
				FULL EACH(i, 16) v[e][j][i] = z[j][6 * (i / 4) + i % 4 + 7];
			}
			FULL EACH(k, 20) {
				int i = k < 6 ? k : k < 12 ? 24 + k : k < 16 ? 6 * (k - 11) : 6 * (k - 15) + 5;
				edge[place[e] + k] = half2(z[0][i], z[1][i]);
			}
		}
	}
	SYNC;
	if (!on) return;
#define GAIN(on, at, i) { \
		float x, y; \
		floats2((on) ? edge[place[e] + (at)] : 0u, x, y); \
		v[e][0][i] += x; \
		v[e][1][i] += y; \
	}
	FULL EACH(e, 2) {
		int x = q[e] % @across, by = 20 * @across;
		bool left = live[e] && x > 0, right = live[e] && x + 1 < @across;
		bool up = live[e] && q[e] >= @across, down = live[e] && q[e] + @across < @each;
		FULL EACH(k, 4) {
			GAIN(left, k - 4, 4 * k)
			GAIN(right, 32 + k, 4 * k + 3)
			GAIN(up, 7 + k - by, k)
			GAIN(down, by + 1 + k, 12 + k)
		}
		GAIN(up && left, -9 - by, 0)
		GAIN(up && right, 26 - by, 3)
		GAIN(down && left, by - 15, 12)
		GAIN(down && right, by + 20, 15)
	}
	int c = 8 * nb + 2 * t.l, shard = block * 16 / @tiles / SHARD;
	uint half = uint(@inp / 2), start[2], maps[2][16];
	bool in[2][16];
	Two m[2];
	float bias[2], s[2], ss[2];
	FULL EACH(j, 2) {
		m[j] = LD2(i2 + 2 * uint((@ghost + shard) * @inp + c + j));
		bias[j] = i3[c + j];
		s[j] = ss[j] = 0.0f;
	}
	FULL EACH(e, 2) {
		int y = q[e] / @across * 4, x = q[e] % @across * 4;
		start[e] = (live[e] ? uint((pic[e] * @h + y) * @w + x) * half : 0u) + uint(c / 2);
		FULL EACH(i, 16) {
			in[e][i] = live[e] && y + i / 4 < @h && x + i % 4 < @w;
			maps[e][i] = uint(i1[start[e] + (in[e][i] ? uint(i / 4 * @w + i % 4) * half : 0u)]);
		}
	}
	FULL EACH(e, 2) FULL EACH(i, 16) {
		uint now = half2(v[e][0][i], v[e][1][i]);
		if (in[e][i]) o0[start[e] + uint(i / 4 * @w + i % 4) * half] = int(now);
		float d[2], x[2];
		floats2(now, d[0], d[1]);
		floats2(maps[e][i], x[0], x[1]);
		FULL EACH(j, 2) {
			float n = (x[j] - m[j].v[0]) * m[j].v[1], g = d[j] * lean_(n + bias[j]);
			g = in[e][i] ? g : 0.0f;
			s[j] += g;
			ss[j] = fma(g, n, ss[j]);
		}
	}
	FULL EACH(j, 2) {
		float all = all_(s[j]), along = all_(ss[j]);
		if (t.g == 0) put2(o1 + 2 * (block * @inp + c + j), all, along);
	}
";

/// The sums of the slopes by what the first filters say, over a shard. Buffers:
/// sums; blocks.
const JOIN: &str = "
	int g = int(gid) / @out, c = int(gid) % @out, from = g * @join, to = least_(from + @join, @held);
	if (from >= @held) return;
	float a = 0.0f, b = 0.0f;
	for (int i = from; i < to; i++) {
		a += i0[2 * (i * @out + c)];
		b += i0[2 * (i * @out + c) + 1];
	}
	put2(o0 + 2 * ((@ghost + g) * @out + c), a, b);
";

/// The kernels.
pub(super) struct Kernels {
    look: u64,
    enter: u64,
    top: u64,
    gather: u64,
    back: u64,
    join: u64,
    times: u64,
    /// Without pooling, and with it.
    leave: [u64; 2],
    spread: [u64; 2],
    points: forward::Points,
    forward: forward::Kernels,
}

/// What kernels that go by tiles are told of them, and which blocks of the lot's
/// they take.
const MAP: [&str; 9] = [
    "lot", "h", "w", "ghost", "tiles", "each", "across", "start", "blocks",
];

/// The kernels' sources in the order that [`Kernels::new`] has them in, for how
/// many colours and whether of bytes.
fn sources(d: Dialect, colours: usize, bytes: bool) -> [String; 11] {
    use Ty::{Byte as B, Half as H, F, I};
    let patch = 4 * colours;
    let consts = format!("#define COLOURS {colours}\n#define PATCH {patch}\n#define LINE 64\n");
    let make = |pool: bool, outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
        let consts = format!("{consts}#define POOL {}\n", i32::from(pool));
        let t = Text {
            outs,
            ins,
            params,
            body,
        };
        super::source(d, &consts, &[HELP], &t)
    };
    let map = |more: &[&'static str]| [&MAP[..], more].concat();
    let leave = |pool| make(pool, &[I, I, F], &[I], &map(&["out"]), LEAVE);
    let spread = |pool| {
        let params = map(&["out", "join", "held"]);
        make(pool, &[I, F], &[I, I, F, F, F, I], &params, SPREAD)
    };
    let pixels = if bytes { B } else { F };
    let top = [LARGEST, ANSWER, "\tif (@join == 0) return;\n", LOSS, SLOPES].concat();
    [
        make(
            false,
            &[I],
            &[pixels, I, F, F, F],
            &[
                "lot", "h", "w", "out", "first", "each", "down", "across", "deep",
            ],
            LOOK,
        ),
        make(
            false,
            &[I, F],
            &[I, F, F],
            &map(&["inp", "join", "held"]),
            ENTER,
        ),
        make(
            false,
            &[F, F, I, F, H, F, F],
            &[H, F, F, I, I, F],
            &[
                "lot", "size", "out", "ghost", "first", "classes", "by", "smooth", "join", "held",
            ],
            &top,
        ),
        make(
            false,
            &[F],
            &[I, I],
            &["inp", "out", "blocks", "shares", "high", "side", "add"],
            GATHER,
        ),
        make(
            false,
            &[I, F],
            &[I, I, F, F],
            &map(&["inp", "high", "side"]),
            BACK,
        ),
        make(false, &[F], &[F], &["ghost", "out", "join", "held"], JOIN),
        make(
            false,
            &[I],
            &[I, I],
            &["blocks", "many", "wide", "side"],
            TIMES,
        ),
        leave(false),
        leave(true),
        spread(false),
        spread(true),
    ]
}

impl Kernels {
    pub fn new(dev: &dyn Driver, colours: usize, bytes: bool) -> Result<Self> {
        let mut all = [0; 11];
        for (k, text) in all.iter_mut().zip(sources(dev.dialect(), colours, bytes)) {
            *k = dev.compile(&text)?;
        }
        let [look, enter, top, gather, back, join, times, a, b, c, d] = all;
        Ok(Self {
            look,
            enter,
            top,
            gather,
            back,
            join,
            times,
            leave: [a, b],
            spread: [c, d],
            points: forward::Points::new(dev)?,
            forward: forward::Kernels::new(dev)?,
        })
    }
}

/// How many blocks of sums a shard has, and the lot, for whoever adds them up.
type Join = [usize; 2];

/// The lot that goes through the network: which shard of the batch it starts with,
/// and how many pictures it has.
#[derive(Clone, Copy)]
struct Lot {
    ghost: usize,
    all: usize,
}

/// Some of a lot's pictures for a layer: the first of their blocks, and how many.
#[derive(Clone, Copy)]
struct Part {
    start: usize,
    blocks: usize,
}

impl Lot {
    /// The parts, of `n` pictures, that a layer takes one after another.
    fn parts(self, l: &Layer, n: usize) -> impl Iterator<Item = Part> + '_ {
        let of = move |from| Part {
            start: blocks(l, from),
            blocks: blocks(l, n.min(self.all - from)),
        };
        (0..self.all).step_by(n.max(1)).map(of)
    }

    /// What kernels are told of a layer's tiles, and then `more`.
    fn map(self, l: &Layer, p: Part, more: &[usize]) -> Vec<i32> {
        let own = [
            self.all,
            l.h,
            l.w,
            self.ghost,
            tiles(l),
            l.tiles(),
            l.across(),
            p.start,
            p.blocks,
        ];
        own.iter().chain(more).map(|&v| int(v)).collect()
    }
}

/// Works out the points of what goes into a layer from maps, how these are
/// normalized, their biases, and sums. If there are blocks of those to `join` for a
/// shard, it first adds up how.
fn enter(
    net: &Pupil,
    k: &Kernels,
    l: &Layer,
    from: [&Mem; 4],
    (lot, part): (Lot, Part),
    [each, held]: Join,
) -> Result<()> {
    net.go(
        k.enter,
        part.blocks * (l.inp / ROWS) * 32,
        &[
            net.spare[1].device()?,
            from[1].device()?,
            from[0].device()?,
            from[3].device()?,
            from[2].device()?,
        ],
        &lot.map(l, part, &[l.inp, each, held]),
    )
}

/// Multiplies two factors at the points: so many blocks of rows, of columns of the
/// first and of the second.
fn times(net: &Pupil, k: &Kernels, bufs: [u64; 3], of: [usize; 3]) -> Result<()> {
    let [rows, many, wide] = of;
    let side = wide.div_ceil(4).next_power_of_two().min(WAVES / 2);
    let groups = POINTS * rows.div_ceil(4 * WAVES / side) * wide.div_ceil(4 * side);
    let of = [rows, many, wide, side].map(int);
    net.go(k.times, groups * GROUP, &bufs, &of)
}

/// Takes `lot` pictures, the `first`th told and on, through the network, and if
/// it learns the loss's slopes back to the last maps.
pub(super) fn ahead(
    net: &Pupil,
    k: &Kernels,
    first: usize,
    ghost: usize,
    lot: usize,
) -> Result<()> {
    let [h, w, colours] = net.size;
    let [down, across, deep] = net.apart;
    let deep_ = net.zero.words();
    net.go(
        k.look,
        (lot * (h * w).div_ceil(64)).div_ceil(WAVES) * GROUP,
        &[
            net.first.device()?,
            net.pixels.device()?,
            net.takes.device()?,
            net.scale.device()?,
            net.mix.device()?,
            net.offset.device()?,
        ],
        &[lot, h, w, deep_, first, h * w * colours, down, across, deep].map(int),
    )?;
    let whole = Lot { ghost, all: lot };
    let [outputs, inputs] = [net.spare[0].device()?, net.spare[1].device()?];
    // The sums of the layer before, and those of this one.
    let [mut sums, mut next] = [&net.parts[0], &net.parts[1]];
    let mut from = [&net.first, &net.still, &net.zero, sums];
    // Nothing is to add up for the first filters, nor for one that answers.
    let mut join: Join = [0; 2];
    for s in &net.layers {
        let l = &s.at;
        for p in whole.parts(l, part(l, lot, net.near)) {
            enter(net, k, l, from, (whole, p), join)?;
            let of = [p.blocks, l.inp / ROWS, l.out / 8];
            times(net, k, [outputs, inputs, s.ww.device()?], of)?;
            net.go(
                k.leave[usize::from(l.pool)],
                p.blocks * (l.out / 8) * 32,
                &[s.map.device()?, s.places.device()?, next.device()?, outputs],
                &whole.map(l, p, &[l.out]),
            )?;
        }
        std::mem::swap(&mut sums, &mut next);
        from = [&s.map, &s.moments, &s.bias, sums];
        if net.learns {
            join = [blocks(l, SHARD), blocks(l, lot)];
        }
    }
    let Some(last) = net.layers.last() else {
        return Ok(());
    };
    let [lot_, size, out, ghost, first, classes, each, held] = [
        lot,
        last.at.after(),
        last.at.out,
        ghost,
        first,
        net.classes,
        join[0],
        join[1],
    ]
    .map(int);
    let by = bits(1.0 / last.real[1] as f32);
    net.go(
        k.top,
        lot * GROUP,
        &[
            net.tops.device()?,
            net.slopes.device()?,
            net.at.device()?,
            net.answers.device()?,
            net.delta[0].device()?,
            last.moments.device()?,
            net.parts[2].device()?,
            last.map.device()?,
            sums.device()?,
            last.bias.device()?,
            net.takes.device()?,
            net.labels.device()?,
            net.head.device()?,
        ],
        &[
            lot_,
            size,
            out,
            ghost,
            first,
            classes,
            by,
            bits(net.smooth),
            each,
            held,
        ],
    )
}

/// The gradients by convolutions, biases and `offsets` of the lot that went ahead
/// last, added to those of the lots before unless it is the `first`.
pub(super) fn back(
    net: &Pupil,
    k: &Kernels,
    ghost: usize,
    lot: usize,
    first: bool,
    offsets: bool,
) -> Result<()> {
    let Some(f) = &net.forth else {
        return Ok(());
    };
    let whole = Lot { ghost, all: lot };
    let last = ghost * SHARD + lot >= net.batch;
    let [points, inputs] = [net.spare[0].device()?, net.spare[1].device()?];
    // The slopes by this layer's maps with their sums, and by those before it.
    let mut own = [&net.delta[0], &net.parts[2]];
    let mut next = [&net.delta[1], &net.parts[3]];
    // The sums of the last maps' slopes lie by pictures.
    let mut join: Join = [SHARD, lot];
    for (i, s) in net.layers.iter().enumerate().rev() {
        let l = &s.at;
        let from = match i.checked_sub(1).and_then(|i| net.layers.get(i)) {
            Some(s) => [&s.map, &s.moments, &s.bias],
            None => [&net.first, &net.still, &net.zero],
        };
        let n = part(l, lot, net.near);
        for (j, p) in whole.parts(l, n).enumerate() {
            net.go(
                k.spread[usize::from(l.pool)],
                p.blocks * (l.out / ROWS) * 32,
                &[
                    points,
                    s.sums.device()?,
                    own[0].device()?,
                    s.map.device()?,
                    s.moments.device()?,
                    s.bias.device()?,
                    own[1].device()?,
                    s.places.device()?,
                ],
                &whole.map(l, p, &[l.out, join[0], join[1]]),
            )?;
            // Those of the last layer are still there from the way ahead.
            if i + 1 < net.layers.len() || p.blocks < blocks(l, lot) {
                let [maps, moments, biases] = from;
                let from = [maps, moments, biases, &net.parts[0]];
                enter(net, k, l, from, (whole, p), [0; 2])?;
            }
            let [down, across] = [l.inp.div_ceil(2 * ROWS), l.out.div_ceil(4 * ROWS)];
            let shares = shares(POINTS * down * across, p.blocks);
            let own = WAVES / shares;
            let side = own.min(across).min(2);
            let high = own / side;
            let add = usize::from(j > 0);
            net.go(
                k.gather,
                POINTS * down.div_ceil(high) * across.div_ceil(side) * GROUP,
                &[f.points()?, inputs, points],
                &[l.inp, l.out, p.blocks, shares, high, side, add].map(int),
            )?;
            if p.start + p.blocks == blocks(l, lot) {
                forward::fold(net, &k.points, s, !first, last)?;
            }
            if i == 0 && !offsets {
                continue;
            }
            let of = [p.blocks, l.out / ROWS, l.inp / 8];
            times(net, k, [inputs, points, s.wt.device()?], of)?;
            // Pictures lie in a group as a whole.
            let high = (tiles(l) / ROWS).max(2);
            let side = WAVES / high;
            net.go(
                k.back,
                p.blocks.div_ceil(high) * (l.inp / 8).div_ceil(side) * GROUP,
                &[
                    next[0].device()?,
                    next[1].device()?,
                    inputs,
                    from[0].device()?,
                    from[1].device()?,
                    from[2].device()?,
                ],
                &whole.map(l, p, &[l.inp, high, side]),
            )?;
        }
        join = [blocks(l, SHARD), blocks(l, lot)];
        std::mem::swap(&mut own, &mut next);
    }
    if !offsets {
        return Ok(());
    }
    let deep = net.zero.words();
    net.go(
        k.join,
        lot.div_ceil(SHARD) * deep,
        &[net.sums.device()?, own[1].device()?],
        &[ghost, deep, join[0], join[1]].map(int),
    )
}

/// Lays all weights out at the points.
pub(super) fn lay(net: &Pupil, k: &Kernels) -> Result<()> {
    forward::lay(net, &k.points)
}

/// Moves the weights of all convolutions by the gradients of the batch.
pub(super) fn forward(net: &Pupil, k: &Kernels, rate: f32) -> Result<()> {
    forward::forward(net, &k.forward, rate)?;
    lay(net, k)
}

/// Among how many waves the `blocks` are shared out that so many would add up a
/// gradient over: enough for a GPU of a few hundred tensor cores to have work.
fn shares(waves: usize, blocks: usize) -> usize {
    const ENOUGH: usize = 512;
    let mut n = 1;
    while n < WAVES && waves * n < ENOUGH && 2 * n <= blocks {
        n *= 2;
    }
    n
}

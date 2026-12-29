//! The kernels of the network for GPUs with tensor cores.
//!
//! NVIDIA's GPUs since Ampere multiply small matrices whose numbers lie in the
//! registers of a wave, more of them in a clock than any other way, and twice as
//! many of 16 bits. Reading them takes longer than multiplying them, so here a
//! wave works out all 36 points of sixteen tiles by eight channels at once. It
//! then has a tile whole, and turns it back into pixels before anything goes to
//! memory: what lies there is only the maps, and the points of what goes into a
//! product.
//!
//! What a pass adds up over a shard is kept as sums over blocks of sixteen tiles,
//! which whoever needs a shard's adds up itself.
//!
//! Points take more room than maps, and their products read them again and again.
//! So a layer goes over a lot in parts whose points the GPU's cache holds, and on
//! the way back it works out again those of what goes in.

use super::super::cores::step;
use super::super::dialect::{Dialect, Ty, GROUP};
use super::super::text::{bits, int, Text};
use super::super::{Driver, Mem};
use super::{Layer, Plan, Pupil, Side, POINTS, SHARD};
use crate::error::Result;

/// Pictures that go through the network at a time, about.
pub(super) const LOT: usize = 128;
/// The waves of a group.
const WAVES: usize = GROUP / 32;
/// The rows of a product, and the numbers of 16 bits that it adds up for each.
const ROWS: usize = 16;
/// The most tiles of a picture: a group puts them together.
const MOST: usize = 64;
/// The bytes of points at a time, about: half of what the cache of a GPU that is
/// small for its kind holds.
pub(super) const NEAR: usize = 24 << 20;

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

/// How many of a lot's pictures a layer takes at a time so that the points of so
/// many channels take about `near` bytes.
fn part(l: &Layer, channels: usize, lot: usize, near: usize) -> usize {
    let mut n = lot;
    while n > SHARD && 2 * POINTS * tiles(l) * channels * n > near {
        n = n.div_ceil(2).next_multiple_of(SHARD);
    }
    n
}

/// The numbers that a lot has at the points at a time, about `near` bytes: of what
/// comes out of a layer, on the way back, and of what goes in.
pub(super) fn points(layers: &[Layer], lot: usize, near: usize, learns: bool) -> [usize; 2] {
    let mut most = [0; 2];
    for l in layers {
        let of = |channels, n| POINTS * rows(l, n) * channels;
        let n = part(l, l.inp + l.out, lot, near);
        let ahead = of(l.inp, part(l, l.inp, lot, near));
        let own = [of(l.out, n), of(l.inp, n)].map(|v| if learns { v } else { 0 });
        most = [most[0].max(own[0]), most[1].max(own[1]).max(ahead)];
    }
    most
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
/// tiles eight apart. A block of weights is sixteen channels that go in by eight
/// that come out, a pair for a thread.
///
/// A number that comes from memory takes hundreds of clocks, in which as many
/// others can start. So kernels ask for all that they can before they need it, by
/// pairs, since the smaller ones would take as long.
const HELP: &str = "
#define WAVES (GROUP / 32)
#define PRAGMA(x) _Pragma(#x)
#define SOME(n) PRAGMA(unroll n)
struct __align__(8) Pair { uint v[2]; };
DECL Pair take2(const uint* from) { return *(const Pair*)from; }
DECL void lay2(uint* to, uint x, uint y) { Pair v; v.v[0] = x; v.v[1] = y; *(Pair*)to = v; }

/// Two numbers of 16 bits.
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

/// The sum over the eight threads of a wave that have the same channels.
DECL float all_(float v) {
	v += __shfl_xor_sync(0xffffffffu, v, 4);
	v += __shfl_xor_sync(0xffffffffu, v, 8);
	return v + __shfl_xor_sync(0xffffffffu, v, 16);
}

/// What six points of a block and of its weights are, for a product.
DECL void take_(const uint* a, const uint* b, Pair (&x)[6][2], Pair (&y)[6]) {
	FULL EACH(i, 6) {
		FULL EACH(j, 2) x[i][j] = take2(a + (i * 128 + j * 64));
		y[i] = take2(b + i * 64);
	}
}
/// The products of a wave at all points, over `many` blocks of what goes in from
/// `a` on, with their weights from `b` on, which lie `apart`.
DECL void products_(const uint* a, const uint* b, int many, int apart, float (&z)[36][4]) {
	Pair x[2][6][2], y[2][6];
	clear(z);
	take_(a, b, x[0], y[0]);
	EACH(k, many) {
		bool more = k + 1 < many;
		const uint* c = more ? a + 36 * 128 : a;
		const uint* d = more ? b + apart : b;
		FULL EACH(i, 6) {
			take_(i < 5 ? a + (6 * i + 6) * 128 : c, i < 5 ? b + (6 * i + 6) * 64 : d, x[1 - i % 2], y[1 - i % 2]);
			FULL EACH(j, 6) {
				const Pair *p = x[i % 2][j], &q = y[i % 2][j];
				mma16(z[6 * i + j], p[0].v[0], p[0].v[1], p[1].v[0], p[1].v[1], q.v[0], q.v[1]);
			}
		}
		a = c;
		b = d;
	}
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

/// What the first filters say of the pictures, as [`super::LOOK`] has it.
const LOOK: &str = "
	int places = @h * @w, i = int(gid) / places, q = int(gid) % places;
	if (i >= @lot) return;
	int row = i1[2 * (@first + i)], view = i1[2 * (@first + i) + 1];
	int down = ((view >> 8) & 255) - 128, right = ((view >> 16) & 255) - 128;
	float v[PATCH], s[WIDE];
	FULL EACH(j, 4) {
		int r = mirror_(least_(q / @w + j / 2, @h - 1) + down, @h);
		int k = mirror_(least_(q % @w + j % 2, @w - 1) + right, @w);
		if ((view & 1) != 0) k = @w - 1 - k;
		uint at = uint(row) * uint(@each) + uint(r * @down + k * @across);
		FULL EACH(c, COLOURS) v[j * COLOURS + c] = (float(i0[at + uint(c * @deep)]) - i2[2 * c]) * i2[2 * c + 1];
	}
	FULL EACH(m, WIDE) s[m] = 0.0f;
	FULL EACH(m, PATCH) {
		float a = 0.0f;
		FULL EACH(j, PATCH) a = fma(v[j], i3[j * PATCH + m], a);
		s[m] = a + i4[m];
		s[PATCH + m] = i4[PATCH + m] - a;
	}
	FULL EACH(m, WIDE / 2) o0[gid * (WIDE / 2) + uint(m)] = int(half2(s[2 * m], s[2 * m + 1]));
";

/// A layer's inputs at the points, normalized and bent. If there are blocks to
/// `join` for a shard, of `held`, it first works out how those are normalized.
/// Buffers: points, moments; maps, blocks, biases.
const ENTER: &str = "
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
	uint one[36];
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
		FULL EACH(u, 36) {
			uint now = half2(v[0][u], v[1][u]);
			if (f % 2 == 0) one[u] = now;
			else lay2(to + (u * 128 + f / 2 * 64), one[u], now);
		}
	}
";

/// A layer's outputs from its inputs at the points, pooled if it does, and what
/// normalizes them, by blocks. Buffers: maps, where the largest of each square
/// was, blocks; points, weights.
const AHEAD: &str = "
	Lane t = lane_(int(tid));
	int many = @inp / 16, wide = @out / 8, across = (wide + 3) / 4;
	int rb = int(bid) / across * 2 + t.wave / 4, nb = int(bid) % across * 4 + t.wave % 4;
	if (rb >= @blocks || nb >= wide) return;
	int block = @start + rb;
	float z[36][4];
	const uint* a = (const uint*)i0 + uint(rb * many) * (36 * 128) + 2 * t.own;
	products_(a, (const uint*)i1 + uint(nb) * (36 * 64) + 2 * t.own, many, wide * (36 * 64), z);
	FULL EACH(i, 4) {
		FULL EACH(r, 6) read_(&z[6 * r][i], 4);
		FULL EACH(k, 4) read_(&z[k][i], 24);
	}
#if POOL
	const int side = 2;
	int h = @h / 2, w = @w / 2, code = 0;
#else
	const int side = 4;
	int h = @h, w = @w;
#endif
	uint said[2][side * side];
	FULL EACH(e, 2) FULL EACH(q, side * side) {
		float v[2];
		FULL EACH(j, 2) {
			int i = 2 * e + j;
#if POOL
			int at = 12 * (q / 2) + 2 * (q % 2), m = 0, n = 2;
			float top = z[at][i], low = z[at + 6][i];
			if (z[at + 1][i] > top) { top = z[at + 1][i]; m = 1; }
			if (z[at + 7][i] > low) { low = z[at + 7][i]; n = 3; }
			if (low > top) { top = low; m = n; }
			code |= m << (16 * e + 8 * j + 2 * q);
			v[j] = top;
#else
			v[j] = z[6 * (q / 4) + q % 4][i];
#endif
		}
		said[e][q] = half2(v[0], v[1]);
	}
#if POOL
	o1[(block * wide + nb) * 32 + t.own] = code;
#endif
	int c = 8 * nb + 2 * t.l;
	uint half = uint(@out / 2);
	float n = 0.0f, one[2], s[2], ss[2];
	floats2(__shfl_sync(0xffffffffu, said[0][0], t.l), one[0], one[1]);
	FULL EACH(j, 2) s[j] = ss[j] = 0.0f;
	FULL EACH(e, 2) {
		int row = 16 * block + t.g + 8 * e, pic = row / @tiles, q = row % @tiles;
		int y = q / @across * side, x = q % @across * side;
		bool live = pic < @lot && q < @each;
		uint* to = (uint*)o0 + (uint((pic * h + y) * w + x) * half + uint(c / 2));
		FULL EACH(i, side * side) {
			bool on = live && y + i / side < h && x + i % side < w;
			if (on) to[uint(i / side * w + i % side) * half] = said[e][i];
			float v[2];
			floats2(said[e][i], v[0], v[1]);
			n += on ? 1.0f : 0.0f;
			FULL EACH(j, 2) {
				float d = on ? v[j] - one[j] : 0.0f;
				s[j] += d;
				ss[j] = fma(d, d, ss[j]);
			}
		}
	}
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
/// for each picture. Buffers: the largest numbers, what they were before the
/// activation, where they are, answers or their slopes, slopes by the maps,
/// moments, sums of slopes by pictures; maps, blocks, biases, takes, classes,
/// last weights.
const TOP: &str = "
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
	if (@join == 0) return;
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
	uint one[36];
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
		FULL EACH(u, 36) {
			uint now = half2(v[0][u], v[1][u]);
			if (f % 2 == 0) one[u] = now;
			else lay2(to + (u * 128 + f / 2 * 64), one[u], now);
		}
	}
";

/// The gradient by a layer's weights at the points. A wave takes 32 channels that
/// go in by 32 that come out at a point, and a part of the blocks. The channels
/// of a pair lie in rows, or columns, of their own there. Buffers: gradient;
/// points of what goes in, and of the slopes.
const GATHER: &str = "
	SHARED float held[GROUP * 32];
	Lane t = lane_(int(tid));
	int many = @inp / 16, wide = @out / 16, down = (many + 1) / 2, across = (wide + 1) / 2;
	int cell = int(bid) * (WAVES / @shares) + t.wave / @shares, part = t.wave % @shares;
	int u = cell % 36, ib = cell / 36 % down * 2, ob = cell / 36 / down * 2;
	bool on = cell < 36 * down * across, two = ib + 1 < many, more = ob + 1 < wide;
	float z[8][4];
	clear(z);
	if (on) {
		// Each thread has two channels of a block, and four times two tiles.
		const int block = 36 * 128;
		int own = u * 128 + t.g / 4 * 64 + 16 * t.l + t.g % 4 * 2;
		int begin = @blocks * part / @shares, end = @blocks * (part + 1) / @shares;
		const uint* from[4];
		FULL EACH(i, 2) {
			from[i] = (const uint*)i0 + uint(ib + (two ? i : 0)) * block + own;
			from[2 + i] = (const uint*)i1 + uint(ob + (more ? i : 0)) * block + own;
		}
		uint each = uint(many) * block, other = uint(wide) * block;
		Pair v[2][4][2];
#define TAKE(to, rb) \
		FULL EACH(i, 4) FULL EACH(j, 2) to[i][j] = take2(from[i] + uint(rb) * (i < 2 ? each : other) + 8 * j);
		TAKE(v[0], begin)
		TAKE(v[1], least_(begin + 1, end - 1))
		for (int rb = begin; rb < end; rb += 2) {
			FULL EACH(k, 2) if (rb + k < end) {
				uint e[4][4];
				FULL EACH(i, 4) FULL EACH(j, 2) {
					e[i][2 * j] = low_(v[k][i][0].v[j], v[k][i][1].v[j]);
					e[i][2 * j + 1] = high_(v[k][i][0].v[j], v[k][i][1].v[j]);
				}
				TAKE(v[k], least_(rb + k + 2, end - 1))
				FULL EACH(i, 8) {
					int m = i / 4, n = 2 + i / 2 % 2, o = i % 2;
					mma16(z[i], e[m][0], e[m][1], e[m][2], e[m][3], e[n][o], e[n][2 + o]);
				}
			}
		}
	}
	if (@shares > 1) {
		if (on && part > 0) FULL EACH(i, 8) FULL EACH(j, 4) held[tid * 32 + uint(4 * i + j)] = z[i][j];
		SYNC;
		if (on && part == 0)
			for (int k = 1; k < @shares; k++)
				FULL EACH(i, 8) FULL EACH(j, 4) z[i][j] += held[(tid + uint(32 * k)) * 32 + uint(4 * i + j)];
	}
	if (!on || part > 0) return;
	Two old[4][4];
	float* to = o0 + uint(u * @inp + 16 * ib + 2 * t.g) * uint(@out) + uint(16 * ob + 4 * t.l);
	if (@add != 0)
		FULL EACH(i, 4) FULL EACH(j, 4)
			old[i][j] = LD2(to + (two ? i / 2 * 16 : 0) * @out + j / 2 * @out + (more ? i % 2 * 16 : 0) + j % 2 * 2);
	FULL EACH(i, 4) FULL EACH(j, 4) {
		if ((i / 2 == 1 && !two) || (i % 2 == 1 && !more)) continue;
		float x = z[2 * i][j], y = z[2 * i + 1][j];
		if (@add != 0) {
			x += old[i][j].v[0];
			y += old[i][j].v[1];
		}
		put2(to + (i / 2 * 16 + j / 2) * @out + i % 2 * 16 + j % 2 * 2, x, y);
	}
";

/// The slopes by a layer's inputs, and the sums of those by the normalized ones
/// and of their products with these, by blocks. Tiles reach a pixel into those
/// around them: first those beside one another swap what they have there, then
/// those above one another. Buffers: slopes, blocks; points of the slopes by the
/// outputs, weights, maps, moments, biases.
const BACK: &str = "
	SHARED uint edge[GROUP * 24];
	Lane t = lane_(int(tid));
	int many = @out / 16, wide = @inp / 8, across = (wide + @side - 1) / @side;
	int own = t.wave / @side, rb = int(bid) / across * @high + own, nb = int(bid) % across * @side + t.wave % @side;
	int block = @start + rb;
	bool on = own < @high && rb < @blocks && nb < wide;
	float z[36][4];
	const uint* a = (const uint*)i0 + uint(on ? rb * many : 0) * (36 * 128) + 2 * t.own;
	const uint* b = (const uint*)i1 + uint(on ? nb : 0) * (36 * 64) + 2 * t.own;
	products_(a, b, on ? many : 0, wide * (36 * 64), z);
	FULL EACH(i, 4) {
		FULL EACH(r, 6) from_(&z[6 * r][i], 4);
		FULL EACH(k, 6) from_(&z[k][i], 24);
	}
	// Where this thread's channels of a tile of the group lie in what tiles swap.
	int q[2], pic[2], place[2], line = (t.wave % @side * 4 + t.l) * (16 * @high) + 16 * own + t.g;
	bool live[2];
	FULL EACH(e, 2) {
		int row = 16 * block + t.g + 8 * e;
		pic[e] = row / @tiles;
		q[e] = row % @tiles;
		live[e] = on && pic[e] < @lot && q[e] < @each;
		place[e] = (line + 8 * e) * 12;
	}
	if (on) FULL EACH(e, 2) FULL EACH(r, 6) {
		edge[place[e] + r] = half2(z[6 * r][2 * e], z[6 * r][2 * e + 1]);
		edge[place[e] + 6 + r] = half2(z[6 * r + 5][2 * e], z[6 * r + 5][2 * e + 1]);
	}
	SYNC;
	FULL EACH(e, 2) {
		int x = q[e] % @across;
		if (live[e] && x > 0) FULL EACH(r, 6) {
			float u, v;
			floats2(edge[place[e] - 6 + r], u, v);
			z[6 * r + 1][2 * e] += u;
			z[6 * r + 1][2 * e + 1] += v;
		}
		if (live[e] && x + 1 < @across) FULL EACH(r, 6) {
			float u, v;
			floats2(edge[place[e] + 12 + r], u, v);
			z[6 * r + 4][2 * e] += u;
			z[6 * r + 4][2 * e + 1] += v;
		}
	}
	SYNC;
	if (on) FULL EACH(e, 2) FULL EACH(k, 4) {
		edge[place[e] + k] = half2(z[1 + k][2 * e], z[1 + k][2 * e + 1]);
		edge[place[e] + 4 + k] = half2(z[31 + k][2 * e], z[31 + k][2 * e + 1]);
	}
	SYNC;
	FULL EACH(e, 2) {
		if (live[e] && q[e] >= @across) FULL EACH(k, 4) {
			float u, v;
			floats2(edge[place[e] - 12 * @across + 4 + k], u, v);
			z[7 + k][2 * e] += u;
			z[7 + k][2 * e + 1] += v;
		}
		if (live[e] && q[e] + @across < @each) FULL EACH(k, 4) {
			float u, v;
			floats2(edge[place[e] + 12 * @across + k], u, v);
			z[25 + k][2 * e] += u;
			z[25 + k][2 * e + 1] += v;
		}
	}
	if (!on) return;
	int c = 8 * nb + 2 * t.l, shard = block * 16 / @tiles / SHARD;
	uint half = uint(@inp / 2), at[2][16], maps[2][16];
	bool in[2][16];
	Two m[2];
	float bias[2], s[2], ss[2];
	FULL EACH(j, 2) {
		m[j] = LD2(i3 + 2 * uint((@ghost + shard) * @inp + c + j));
		bias[j] = i4[c + j];
		s[j] = ss[j] = 0.0f;
	}
	FULL EACH(e, 2) {
		int y = q[e] / @across * 4, x = q[e] % @across * 4;
		uint start = live[e] ? uint((pic[e] * @h + y) * @w + x) * half : 0u;
		start += uint(c / 2);
		FULL EACH(i, 16) {
			in[e][i] = live[e] && y + i / 4 < @h && x + i % 4 < @w;
			at[e][i] = start + (in[e][i] ? uint(i / 4 * @w + i % 4) * half : 0u);
			maps[e][i] = uint(i2[at[e][i]]);
		}
	}
	FULL EACH(e, 2) FULL EACH(i, 16) {
		int k = 6 * (i / 4) + i % 4 + 7;
		uint now = half2(z[k][2 * e], z[k][2 * e + 1]);
		if (in[e][i]) o0[at[e][i]] = int(now);
		float d[2], v[2];
		floats2(now, d[0], d[1]);
		floats2(maps[e][i], v[0], v[1]);
		FULL EACH(j, 2) {
			float n = (v[j] - m[j].v[0]) * m[j].v[1], g = d[j] * lean_(n + bias[j]);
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

/// Moves a convolution's weights and lays them out at the points, for the way
/// ahead and for that back. Buffers: weights, both layouts, sums of squares; what
/// moves the weights, the sum of squares before.
const TURN: &str = "
	SHARED float part[GROUP];
	uint n = uint(@inp * @out);
	float sum = 0.0f;
	if (gid < n) {
		int i = int(gid) / @out, o = int(gid) % @out;
		float v[36], g[9], w[9], keep = i1[0] > 0.0f ? sqrtf(float(@real) / i1[0]) : 1.0f, rate = fbits(@rate);
		FULL EACH(a, 9) {
			g[a] = i0[uint(a) * n + gid];
			w[a] = o0[uint(a) * n + gid];
		}
		FULL EACH(a, 9) {
			float x = w[a] * keep - (g[a] == g[a] ? rate * g[a] : 0.0f);
			o0[uint(a) * n + gid] = x;
			sum = fma(x, x, sum);
			v[6 * (a / 3) + a % 3] = x;
		}
		FULL EACH(k, 3) weigh_(v + k, 6);
		FULL EACH(r, 6) weigh_(v + 6 * r, 1);
		// Both lie as the second factor of a product.
		ushort* to = o1 + uint(i / 16 * (@out / 8) + o / 8) * (36 * 128) + 4 * (4 * (o % 8) + i % 8 / 2) + i % 16 / 8 * 2 + i % 2;
		ushort* back = o2 + uint(o / 16 * (@inp / 8) + i / 8) * (36 * 128) + 4 * (4 * (i % 8) + o % 8 / 2) + o % 16 / 8 * 2 + o % 2;
		FULL EACH(u, 36) to[u * 128] = back[u * 128] = ushort(half2(v[u], 0.0f));
	}
	part[tid] = sum;
	SYNC;
	if (tid == 0) {
		EACH(i, GROUP - 1) sum += part[i + 1];
		o3[bid] = sum;
	}
";

/// The kernels.
pub(super) struct Kernels {
    look: u64,
    enter: u64,
    top: u64,
    gather: u64,
    back: u64,
    join: u64,
    turn: u64,
    /// Without pooling, and with it.
    ahead: [u64; 2],
    spread: [u64; 2],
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
    let wide = (2 * patch).next_multiple_of(ROWS);
    let consts = format!(
        "#define COLOURS {colours}\n#define PATCH {patch}\n#define WIDE {wide}\n#define LINE 64\n"
    );
    let make = |pool: bool, outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
        let consts = format!("{consts}#define POOL {}\n", i32::from(pool));
        let t = Text {
            outs,
            ins,
            params,
            body,
        };
        super::source(d, &consts, &[step::HELP, HELP], &t)
    };
    let map = |more: &[&'static str]| [&MAP[..], more].concat();
    let ahead = |pool| {
        let params = map(&["inp", "out"]);
        make(pool, &[I, I, F], &[I, I], &params, AHEAD)
    };
    let spread = |pool| {
        let params = map(&["out", "join", "held"]);
        make(pool, &[I, F], &[I, I, F, F, F, I], &params, SPREAD)
    };
    let pixels = if bytes { B } else { F };
    [
        make(
            false,
            &[I],
            &[pixels, I, F, F, F],
            &["lot", "h", "w", "first", "each", "down", "across", "deep"],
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
            TOP,
        ),
        make(
            false,
            &[F],
            &[I, I],
            &["inp", "out", "blocks", "shares", "add"],
            GATHER,
        ),
        make(
            false,
            &[I, F],
            &[I, I, I, F, F],
            &map(&["inp", "out", "high", "side"]),
            BACK,
        ),
        make(false, &[F], &[F], &["ghost", "out", "join", "held"], JOIN),
        make(
            false,
            &[F, H, H, F],
            &[F, F],
            &["inp", "out", "real", "rate"],
            TURN,
        ),
        ahead(false),
        ahead(true),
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
        let [look, enter, top, gather, back, join, turn, a, b, c, d] = all;
        Ok(Self {
            look,
            enter,
            top,
            gather,
            back,
            join,
            turn,
            ahead: [a, b],
            spread: [c, d],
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
    net.go(
        k.look,
        lot * h * w,
        &[
            net.first.device()?,
            net.pixels.device()?,
            net.takes.device()?,
            net.scale.device()?,
            net.mix.device()?,
            net.offset.device()?,
        ],
        &[lot, h, w, first, h * w * colours, down, across, deep].map(int),
    )?;
    let whole = Lot { ghost, all: lot };
    // The sums of the layer before, and those of this one.
    let [mut sums, mut next] = [&net.parts[0], &net.parts[1]];
    let mut from = [&net.first, &net.still, &net.zero, sums];
    // Nothing is to add up for the first filters, nor for one that answers.
    let mut join: Join = [0; 2];
    for s in &net.layers {
        let l = &s.at;
        for p in whole.parts(l, part(l, l.inp, lot, net.near)) {
            enter(net, k, l, from, (whole, p), join)?;
            net.go(
                k.ahead[usize::from(l.pool)],
                p.blocks.div_ceil(2) * (l.out / 8).div_ceil(WAVES / 2) * GROUP,
                &[
                    s.map.device()?,
                    s.places.device()?,
                    next.device()?,
                    net.spare[1].device()?,
                    s.ww.device()?,
                ],
                &whole.map(l, p, &[l.inp, l.out]),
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
    let whole = Lot { ghost, all: lot };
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
        let n = part(l, l.inp + l.out, lot, net.near);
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
            let cells = POINTS * l.inp.div_ceil(2 * ROWS) * l.out.div_ceil(2 * ROWS);
            let shares = shares(cells, p.blocks);
            let add = usize::from(!first || j > 0);
            net.go(
                k.gather,
                cells.div_ceil(WAVES / shares) * GROUP,
                &[s.gw.device()?, inputs, points],
                &[l.inp, l.out, p.blocks, shares, add].map(int),
            )?;
            if i == 0 && !offsets {
                continue;
            }
            // Pictures lie in a group as a whole.
            let high = (tiles(l) / ROWS).max(2);
            let side = WAVES / high;
            net.go(
                k.back,
                p.blocks.div_ceil(high) * (l.inp / 8).div_ceil(side) * GROUP,
                &[
                    next[0].device()?,
                    next[1].device()?,
                    points,
                    s.wt.device()?,
                    from[0].device()?,
                    from[1].device()?,
                    from[2].device()?,
                ],
                &whole.map(l, p, &[l.inp, l.out, high, side]),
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

/// Moves a layer's weights, and lays them out at the points.
pub(super) fn turn(net: &Pupil, k: &Kernels, s: &Side, rate: f32) -> Result<()> {
    let l = &s.at;
    net.go(
        k.turn,
        l.inp * l.out,
        &[
            s.w.device()?,
            s.ww.device()?,
            s.wt.device()?,
            s.parts.device()?,
            net.turned[1].device()?,
            s.long.device()?,
        ],
        &[int(l.inp), int(l.out), int(s.real[1]), bits(rate)],
    )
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

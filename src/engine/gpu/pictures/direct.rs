//! The kernels of a network that learns, for GPUs whose tensor cores multiply
//! numbers of 8 bits.
//!
//! What holds such a GPU back is the power that it may draw, not how much its
//! processors could do in a second. NVIDIA's since Ada and Hopper multiply 32 floats
//! of 8 bits with as much energy as 16 of 16 bits, and bringing numbers to a product
//! takes as much as multiplying them. So these convolutions are plain ones: each
//! number that a group of threads has brought near takes part in many products.
//!
//! Only the factors have 8 bits: maps once they are bent, weights, and slopes.
//! Everything that is added up has 32 on the way and 16 in memory. What a pass adds
//! up over a shard are integers of 64 bits, to which any group adds its part, and
//! whose sums don't depend on who comes first.
//!
//! Maps lie by tiles of four by four pixels, of which a picture has a square with a
//! power of two a side. The bits of a tile's number are those of its column and its
//! row by turns. So the four tiles that pooling makes one of follow one another, and
//! sixteen in a row, a frame, are four by four, or belong to four pictures or sixteen
//! if these are as small. A group has a frame together.

use super::super::dialect::{Dialect, Ty, GROUP};
use super::super::mem::launch_of;
use super::super::text::{bits, int, Text};
use super::super::{Driver, Mem};
use super::cores::{self, forward as moving};
use super::{Layer, Plan, Pupil, Side, SHARD, TAPS};
use crate::error::Result;
use std::sync::Arc;

#[cfg(test)]
mod tests;

/// Channels whose numbers one product adds up, for which maps have a block as
/// factors. As results they have one for half as many.
const DEEP: usize = 32;
/// The tiles of a frame, and the pixels of a tile.
const FRAME: usize = 16;
const PIXELS: usize = 16;
/// The most that pictures may have as the logarithm of their tiles along a side.
const MOST: usize = 4;
/// The bytes of a lot's maps, about: what the cache of a GPU that is small for its
/// kind holds of them next to weights and gradients.
const NEAR: usize = 40 << 20;
/// The threads of the groups that add up gradients: a wave for each tap.
const TALLY_GROUP: usize = 32 * TAPS;
/// The clocks that such a group takes for a frame, about, and how many numbers of a
/// gradient the whole GPU lays down and adds up in one.
const CLOCKS: usize = 6000;
const ADDED: usize = 250;
/// What slopes are multiplied by as factors: they are as small as 65,536 times less than
/// one, and numbers of 8 bits have few digits there.
const RISE: f32 = 512.0;
/// What the numbers of a map are multiplied by in sums of integers, and what slopes are.
const UNITS: [&str; 2] = ["65536.0f", "4294967296.0f"];

/// The logarithms of how many tiles a side pictures have as each map, from what the
/// first filters say on. Pooling takes half of them, and so needs two.
fn sides(layers: &[Layer]) -> Option<Vec<usize>> {
    let first = layers.first()?;
    let tiles = first.h.max(first.w).div_ceil(4).next_power_of_two();
    let pools = layers.iter().filter(|l| l.pool).count();
    let mut side = (tiles.trailing_zeros() as usize).max(pools);
    if side > MOST {
        return None;
    }
    let mut all = vec![side];
    for l in layers {
        side -= usize::from(l.pool);
        all.push(side);
    }
    Some(all)
}

/// Whether a device multiplies numbers of 8 bits, and the kernels here take a
/// network's pictures.
pub(super) fn take(dev: &dyn Driver, plan: &Plan<'_>) -> bool {
    dev.cores() > 0 && dev.bytes() && sides(&plan.layers).is_some()
}

/// So many channels with those that make whole blocks of them.
pub(super) fn whole(channels: usize) -> usize {
    channels.next_multiple_of(DEEP)
}

/// The frames of some pictures with so many tiles along a side, a power of two.
fn frames(pictures: usize, side: usize) -> usize {
    (pictures << (2 * side)).div_ceil(FRAME)
}

/// The pixels of some pictures, by whole frames.
fn pixels(pictures: usize, side: usize) -> usize {
    FRAME * PIXELS * frames(pictures, side)
}

/// The pixels that a layer's slopes as a factor have room for, whose maps have so many
/// tiles along a side: where it pools, four for each that comes out, by whole frames.
fn spread(l: &Layer, lot: usize, sides: &[usize]) -> usize {
    match sides {
        [_, after, ..] if l.pool => 4 * pixels(lot, *after),
        [before, ..] => pixels(lot, *before),
        [] => 0,
    }
}

/// The bytes of a lot's maps: of what every layer keeps for the way back, and the
/// most that one leaves for the next kernel.
fn room(layers: &[Layer], sides: &[usize], lot: usize) -> usize {
    let mut kept = 0;
    let mut passing = 0;
    for (l, side) in layers.iter().zip(sides.windows(2)) {
        let [before, after] = [side[0], side[1]].map(|s| pixels(lot, s));
        let codes = if l.pool { after * l.out / 2 } else { 0 };
        kept += before * l.inp + after * l.out + codes;
        passing = passing.max(before * l.out + 2 * after * l.out);
    }
    kept + passing
}

/// About how many pictures go through the network at a time.
pub(super) fn lot(plan: &Plan<'_>) -> usize {
    let wider = |l: &Layer| Layer {
        inp: whole(l.inp),
        out: whole(l.out),
        ..*l
    };
    let layers: Vec<Layer> = plan.layers.iter().map(wider).collect();
    let each = sides(&layers).map_or(0, |s| room(&layers, &s, SHARD));
    (NEAR / each.max(1)).clamp(1, 4) * SHARD
}

/// What the kernels are written with.
///
/// A map that comes out of a convolution, or the slopes by it, has halves. Its tiles
/// have blocks of sixteen channels, and these the eight pairs of channels, whose
/// pixels lie column by column, the even rows before the odd ones: so a thread has
/// two words in a row of what comes out of a product, and a wave whole lines. Once it
/// is normalized the way back needs it in bytes, a word for each two of those. And
/// codes of where the largest of each square was have a byte for each word.
///
/// As a factor a map's tiles have blocks of 32 channels, each of four columns, whose
/// channels each have a word of their four rows.
const HELP: &str = "
struct __align__(16) Quad { uint v[4]; };
DECL Quad take4(const uint* from) { return *(const Quad*)from; }
DECL void lay4(uint* to, const Quad& v) { *(Quad*)to = v; }

/// Like `mma16`, for 32 numbers of 8 bits each: maps by weights, slopes by weights, and
/// maps by slopes. Slopes have a wider range and fewer digits.
DECL void maps_by_weights(float (&c)[4], uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
	asm volatile(\"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\"
		: \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])
		: \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));
}
DECL void slopes_by_weights(float (&c)[4], uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
	asm volatile(\"mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\"
		: \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])
		: \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));
}
DECL void maps_by_slopes(float (&c)[4], uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
	asm volatile(\"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\"
		: \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])
		: \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));
}

/// Four numbers of 8 bits in a word, the first one lowest: for maps and weights, and
/// for slopes. And the numbers of a map again.
DECL uint tiny4(float x, float y, float z, float w) {
	uint r;
	asm(\"{ .reg .b16 a, b; cvt.rn.satfinite.e4m3x2.f32 a, %2, %1; cvt.rn.satfinite.e4m3x2.f32 b, %4, %3; mov.b32 %0, {a, b}; }\"
		: \"=r\"(r) : \"f\"(x), \"f\"(y), \"f\"(z), \"f\"(w));
	return r;
}
DECL uint wide4(float x, float y, float z, float w) {
	uint r;
	asm(\"{ .reg .b16 a, b; cvt.rn.satfinite.e5m2x2.f32 a, %2, %1; cvt.rn.satfinite.e5m2x2.f32 b, %4, %3; mov.b32 %0, {a, b}; }\"
		: \"=r\"(r) : \"f\"(x), \"f\"(y), \"f\"(z), \"f\"(w));
	return r;
}
DECL void floats4(uint w, float (&x)[4]) {
	uint r, s;
	asm(\"{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\" : \"=r\"(r), \"=r\"(s) : \"r\"(w));
	floats2(r, x[0], x[1]);
	floats2(s, x[2], x[3]);
}
/// The bytes of four words by where they lie there: a word of the first ones, and so on.
DECL Quad rows_(const Quad& v) {
	uint a = __byte_perm(v.v[0], v.v[1], 0x5140), b = __byte_perm(v.v[2], v.v[3], 0x5140);
	uint c = __byte_perm(v.v[0], v.v[1], 0x7362), d = __byte_perm(v.v[2], v.v[3], 0x7362);
	Quad r;
	r.v[0] = __byte_perm(a, b, 0x5410);
	r.v[1] = __byte_perm(a, b, 0x7632);
	r.v[2] = __byte_perm(c, d, 0x5410);
	r.v[3] = __byte_perm(c, d, 0x7632);
	return r;
}

/// Eight times what the activation makes of a number, as factors have it, and how
/// steep that is.
DECL float tanh_(float x) {
	float r;
	asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(r) : \"f\"(x));
	return r;
}
DECL float bent8_(float x) { return x * fma(4.0f, tanh_(x * (0.5f * STEEP)), 4.0f); }
DECL float steep_(float x) {
	float t = tanh_(x * (0.5f * STEEP));
	return fma(0.25f * STEEP * x, fma(-t, t, 1.0f), fma(0.5f, t, 0.5f));
}

/// Every second bit of a tile's number, and a number whose bits are that far apart.
DECL int loose_(int v) {
	v &= 0x55;
	v = (v | v >> 1) & 0x33;
	return (v | v >> 2) & 0x0f;
}
DECL int knit_(int v) {
	v = (v | v << 2) & 0x33;
	return (v | v << 1) & 0x55;
}
/// Where a tile of the lot starts in its picture, of which there are 2 to the `lg`, and
/// whether the lot has that picture.
struct Place { int top, left; bool live; };
DECL Place place_(int tile, int lg, int lot) {
	int own = tile & ((1 << lg) - 1);
	Place at;
	at.left = loose_(own) * 4;
	at.top = loose_(own >> 1) * 4;
	at.live = tile >> lg < lot;
	return at;
}

/// The sums of a shard: a number of 64 bits, and the mean of a channel's numbers and one
/// over their deviation, from the sums of 65,536 times them and their squares. Two large
/// numbers that are close would leave few digits, so these are taken off as integers.
DECL long long long_(uint low, uint high) { return (long long)((unsigned long long)high << 32 | low); }
DECL void norm_(const Quad& of, int n, float& mean, float& by) {
	long long a = long_(of.v[0], of.v[1]), b = long_(of.v[2], of.v[3]);
	float each = one_over(float(n) * 65536.0f);
	mean = float(a) * each;
	long long k = (long long)rintf(mean * 256.0f);
	float rest = fma(float(k), -0.00390625f, mean);
	b += (long long)n * k * k - ((2 * k * a) >> 8);
	float v = fma(-rest, rest, float(b) * each);
	by = 1.0f / sqrtf((v > 0.0f ? v : 0.0f) + EPS);
}

/// The eight threads of a wave with the same eight channels have two numbers to add up
/// for each of these. They share that out: each ends with the two sums of one channel,
/// the `g`th in the order of these numbers.
#define HALVE_(n, bit) FULL EACH(i, n) { \\
		bool up = (g & bit) != 0; \\
		float keep = up ? v[n + i] : v[i], give = up ? v[i] : v[n + i]; \\
		v[i] = keep + __shfl_xor_sync(0xffffffffu, give, 4 * bit); \\
	}
DECL void share_(float (&v)[16], int g) {
	HALVE_(8, 4)
	HALVE_(4, 2)
	HALVE_(2, 1)
}
";

/// What the first filters say of the pictures, bent, and if it is to `hold` it also
/// what the way back needs. A wave takes four tiles. Buffers: maps, the same before
/// they are bent; pixels, takes, scales, filters, offsets.
const LOOK: &str = "
	Lane t = lane_(int(tid));
	int all = ((@lot << @lg) + 15) / 16 * 16, begin = (int(bid) * WAVES + t.wave) * 4;
	if (begin >= all) return;
	const int SETS = (PATCH + 15) / 16, WIDE = (PATCH + 7) / 8;
	uint w[SETS][WIDE][2];
	float a[WIDE][2], b[WIDE][2];
	FULL EACH(n, WIDE) {
		// The filters' numbers for this thread's column and rows of a factor.
		FULL EACH(d, SETS) FULL EACH(j, 2) {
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
	// Its rows of a product are two pixels of a column, two rows apart.
	int x = t.g % 4, y = t.g / 4;
	EACH(s, 4) {
		int tile = begin + s;
		Place at = place_(tile, @lg, @lot);
		int own = at.live ? tile >> @lg : 0, left = at.left + x, top = at.top + y;
		int row = i1[2 * (@first + own)], view = i1[2 * (@first + own) + 1];
		int down = ((view >> 8) & 255) - 128, right = ((view >> 16) & 255) - 128;
		uint start = uint(row) * uint(@each);
		bool in[2];
		FULL EACH(e, 2) in[e] = at.live && left < @w && top + 2 * e < @h;
		uint v[SETS][4];
		FULL EACH(d, SETS) FULL EACH(m, 4) {
			// Two of the numbers of a pixel's patch.
			float u[2];
			FULL EACH(k, 2) {
				int j = 16 * d + 2 * t.l + m / 2 * 8 + k, c = j % COLOURS;
				bool on = j < PATCH && in[m % 2];
				j /= COLOURS;
				int r = mirror_(least_(top + m % 2 * 2 + j / 2, @h - 1) + down, @h);
				int l = mirror_(least_(left + j % 2, @w - 1) + right, @w);
				if ((view & 1) != 0) l = @w - 1 - l;
				u[k] = 0.0f;
				if (on) u[k] = (float(i0[start + uint(r * @down + l * @across + c * @apart)]) - mean[c]) * by[c];
			}
			v[d][m] = half2(u[0], u[1]);
		}
		float z[WIDE][4];
		clear(z);
		FULL EACH(d, SETS) FULL EACH(n, WIDE)
			mma16(z[n], v[d][0], v[d][1], v[d][2], v[d][3], w[d][n][0], w[d][n][1]);
		FULL EACH(n, WIDE) FULL EACH(way, 2) {
			int c = 8 * n + 2 * t.l;
			bool has = c < PATCH;
			c += way * PATCH;
			float v[2][2];
			FULL EACH(e, 2) FULL EACH(j, 2) {
				float u = z[n][2 * e + j];
				u = way == 0 ? u + a[n][j] : b[n][j] - u;
				v[e][j] = in[e] ? u : 0.0f;
			}
			if (has && @hold != 0)
				o1[uint((tile * 2 * @deep + c / 16) * 64 + c % 16 / 2 * 8 + x * 2 + y)] =
					int(tiny4(8.0f * v[0][0], 8.0f * v[0][1], 8.0f * v[1][0], 8.0f * v[1][1]));
			// A thread of the even rows and one of the odd ones share out their two
			// channels, of which each then has all four.
			float u[2][2], r[2];
			FULL EACH(e, 2) FULL EACH(j, 2) u[e][j] = bent8_(v[e][j]);
			uint give = y == 0 ? half2(u[0][1], u[1][1]) : half2(u[0][0], u[1][0]);
			floats2(__shfl_xor_sync(0xffffffffu, give, 16), r[0], r[1]);
			uint rows = y == 0 ? tiny4(u[0][0], r[0], u[1][0], r[1]) : tiny4(r[0], u[0][1], r[1], u[1][1]);
			c += y;
			if (has) o0[uint((tile * @deep + c / 32) * 128 + x * 32 + c % 32)] = int(rows);
		}
		// Those that fill up a block.
		for (int m = t.own; m < 4 * (32 * @deep - 2 * PATCH); m += 32) {
			int c = 2 * PATCH + m / 4, k = PATCH + m / 8;
			o0[uint((tile * @deep + c / 32) * 128 + m % 4 * 32 + c % 32)] = 0;
			if (@hold != 0) o1[uint((tile * 2 * @deep + k / 8) * 64 + k % 8 * 8 + m % 8)] = 0;
		}
	}
";

/// A convolution: of maps by weights, whose results it may pool, or `BACK` of slopes by
/// weights, which it multiplies by how steep the activation was. And what is to add up
/// of that over a shard.
///
/// A group has the sixteen tiles of a frame by 64 channels that come out, or if there
/// are `TWIN`s two frames by 32. It brings the pixels of 32 channels near with those
/// around them, each channel's four by four with its neighbours', while it multiplies
/// the channels before. Pictures that it has more than one of lie a pixel of zeros
/// apart. A wave has two by two tiles by 32 channels. Buffers: results, sums, codes of
/// where the largest were; factors, weights, and what the way back needs: maps before
/// they were bent, biases.
const THROUGH: &str = "
	const int PIECE = 21 * STRIDE;
	SHARED uint seen[2 * 21 * STRIDE];
	Lane t = lane_(int(tid));
	const int lg = @lg, lf = lg < 4 ? lg / 2 : 2, frames = ((@lot << lg) + 15) / 16;
	const int half = t.wave / 4, quad = t.wave % 4;
#if TWIN
	const int INNER = 4, FOURS = 7;
	int pairs = (frames + 1) / 2, first = int(bid) % pairs * 2, base = int(bid) / pairs * 4, nb = base;
	int frame = first + half, last = least_(first + 2, frames);
	bool on = frame < frames;
#else
	const int INNER = 2, FOURS = 4;
	int first = int(bid) % frames, base = int(bid) / frames * 8, nb = base + half * 4;
	int frame = first, last = first + 1;
	bool on = nb < @wide;
#endif
	float by = fbits(@by);
#define ROW(tile) ((tile) * 4 + ((tile) >> lf))
	// Where a thread finds fours of the factor, four rows of a column and as many
	// channels, and where the group has them: first those of a frame, then the pixels
	// around it if its picture has more than one. Those are a row above and below it, of
	// which it takes the `row`th, a column to each side, and corners.
	int at[FOURS], to[FOURS], row[FOURS];
	bool rims = lg > 4;
	FULL EACH(e, FOURS) {
		int i = int(tid) + (e < INNER ? e : e - INNER) * GROUP, n = e < INNER ? 512 : 352, f = first + i / n;
		int k = i / n * PIECE, c = i % 8, own = f & ((1 << (rims ? lg - 4 : 0)) - 1), tile, x, y;
		i %= n;
		if (e < INNER) {
			tile = f * 16 + i / 32;
			x = i % 32 / 8;
			to[e] = k + (ROW(loose_(i / 64)) + 1) * STRIDE + (ROW(loose_(i / 32)) + 1 + x) * 8 + c;
			row[e] = f < last ? 4 : -1;
		} else {
			int line = i % 32 / 8 * 4, far = i < 256 ? i / 128 : i < 320 ? i / 32 % 2 : i / 8 % 2;
			x = i < 256 ? i % 128 / 8 : far * 17 - 1;
			y = i < 256 ? far * 17 - 1 : i < 320 ? line : i / 16 % 2 * 17 - 1;
			to[e] = k + (y + 1) * STRIDE + (x + 1) * 8 + c;
			row[e] = !rims || f >= last ? -1 : i >= 256 && i < 320 ? 4 : y & 3;
			x += loose_(own) * 16;
			y += loose_(own >> 1) * 16;
			tile = (x | y) >> (lg / 2 + 2) != 0 ? -1 : (f - own) * 16 + (knit_(x >> 2) | knit_(y >> 2) << 1);
		}
		at[e] = tile < 0 ? -1 : (tile * @deep * 4 + (x & 3)) * 8 + c;
	}
	const uint* from = (const uint*)i0;
#define ASK(e, k, raw) { \\
		FULL EACH(j, 4) raw.v[j] = 0u; \\
		if (row[e] >= 0 && at[e] >= 0) raw = take4(from + uint(at[e] + (k) * 32) * 4); \\
	}
#define SHOW(e, b, raw) if (row[e] >= 0) { \\
		Quad r = rows_(raw); \\
		int q = (b) * PIECE + to[e]; \\
		if (row[e] == 4) { \\
			FULL EACH(j, 4) seen[q + j * STRIDE] = r.v[j]; \\
		} else seen[q] = row[e] == 0 ? r.v[0] : r.v[3]; \\
	}
	{
		Quad raw[FOURS];
		FULL EACH(e, FOURS) ASK(e, 0, raw[e])
		// Otherwise zeros lie around each picture.
		if (!rims)
			for (int i = int(tid); i < 32 * 21 * ((4 >> lf) + 1); i += GROUP) {
				int line = i / (32 * 21) * ((4 << lf) + 1), along = i / 32 % 21;
				seen[i / 16 % 2 * PIECE + (i / 8 % 2 == 0 ? line * STRIDE + along * 8 : along * STRIDE + line * 8) + i % 8] = 0u;
			}
		FULL EACH(e, FOURS) SHOW(e, 0, raw[e])
	}
	// Two rows of a product are two pixels of a column: where they lie for a wave's tiles,
	// one up and one to the left.
#if POOL
	const int NEXT = STRIDE;
	int own = t.g / 4 * 2 * STRIDE + t.g % 4 * 8 + t.l, start[4];
#else
	const int NEXT = 2 * STRIDE;
	int own = t.g / 4 * STRIDE + t.g % 4 * 8 + t.l, start[4];
#endif
	FULL EACH(q, 4) start[q] = own + ROW(quad / 2 * 2 + q / 2) * STRIDE + ROW(quad % 2 * 2 + q % 2) * 8;
	{
		// A wave whose tiles fill up a picture has nothing to do.
		Place corner = place_(frame * 16 + quad * 4, lg, @lot);
		on = on && corner.live && corner.left < @w && corner.top < @h;
	}
	const Pair* w = (const Pair*)i1 + (uint(nb) * 32 + t.own);
	Pair next[4];
	float z[4][4][4];
	clear(z);
#define NEAR(s) FULL EACH(n, 4) next[n] = take2((const uint*)(w + uint((s) * @wide + n) * 32));
#if BACK
#define PRODUCT slopes_by_weights
#else
#define PRODUCT maps_by_weights
#endif
#define TIMES(b, k, a) { \\
		Pair y[4]; \\
		FULL EACH(n, 4) y[n] = next[n]; \\
		if ((k) * 9 + (a) + 1 < @deep * 9) NEAR((k) * 9 + (a) + 1) \\
		FULL EACH(q, 4) { \\
			int s = (b) * PIECE + start[q] + (a) / 3 * STRIDE + (a) % 3 * 8; \\
			uint a0 = seen[s], a1 = seen[s + NEXT], a2 = seen[s + 4], a3 = seen[s + NEXT + 4]; \\
			FULL EACH(n, 4) PRODUCT(z[q][n], a0, a1, a2, a3, y[n].v[0], y[n].v[1]); \\
		} \\
	}
	if (on) NEAR(0)
	SYNC;
#if TWIN
	// By rows of taps, or the compiler would ask for all at once.
	if (on) SOME(1) EACH(r, 3) FULL EACH(c, 3) TIMES(half, 0, 3 * r + c)
	SYNC;
#else
	for (int k = 0; k < @deep; k++) {
		// While it multiplies a block's numbers, the group brings those of the next one
		// near, and each thread one four after another.
		bool more = k + 1 < @deep;
		Quad raw;
		FULL EACH(a, 9) {
			if (more && a % 2 == 0 && a / 2 < FOURS) ASK(a / 2, k + 1, raw)
			if (on) TIMES(k % 2, k, a)
			if (more && a % 2 == 1 && a / 2 < FOURS) SHOW(a / 2, (k + 1) % 2, raw)
		}
		SYNC;
	}
#endif
	const uint blocks = uint(@wide / 2);
	float v[16];
	FULL EACH(i, 16) v[i] = 0.0f;
#if POOL
	// Of each square's two pixels in a column a thread has both, and the larger one and
	// those of the other column it shares out with its neighbour: each goes on with two
	// of the wave's tiles.
	uint larger[4][4], low = 0u;
	FULL EACH(q, 4) FULL EACH(n, 4) {
		float u[2];
		FULL EACH(c, 2) {
			float a = z[q][n][c] * by, b = z[q][n][2 + c] * by;
			bool below = b > a;
			u[c] = below ? b : a;
			low |= (below ? 1u : 0u) << (q * 8 + n * 2 + c);
		}
		larger[q][n] = half2(u[0], u[1]);
	}
	bool odd = t.g % 2 != 0;
	uint other[2][4], theirs = __shfl_xor_sync(0xffffffffu, low, 4);
	FULL EACH(j, 2) FULL EACH(n, 4)
		other[j][n] = __shfl_xor_sync(0xffffffffu, odd ? larger[2 * j][n] : larger[2 * j + 1][n], 4);
	int tile = frame * 4 + quad, x = (odd ? 2 : 0) + t.g / 2 % 2;
	Place place = place_(tile, lg - 2, @lot);
	if (on) FULL EACH(n, 4) {
		uint out = (uint(tile) * blocks + uint((nb + n) / 2)) * 128 + uint((n % 2 * 4 + t.l) * 16 + x * 4 + t.g / 4 * 2);
		uint said[2], code = 0u;
		FULL EACH(j, 2) {
			bool in = place.live && place.left + x < @w / 2 && place.top + t.g / 4 + 2 * j < @h / 2;
			float mine[2], his[2], top[2];
			floats2(odd ? larger[2 * j + 1][n] : larger[2 * j][n], mine[0], mine[1]);
			floats2(other[j][n], his[0], his[1]);
			uint bit = uint(16 * j + 2 * n) + (odd ? 8u : 0u);
			FULL EACH(c, 2) {
				bool m = (low >> (bit + c) & 1u) != 0u, h = (theirs >> (bit + c) & 1u) != 0u;
				float l = odd ? his[c] : mine[c], r = odd ? mine[c] : his[c];
				bool left = odd ? h : m, right = odd ? m : h;
				// Of equal ones the first counts, row by row.
				bool far = r > l || (r == l && left && !right);
				top[c] = far ? r : l;
				code |= (far ? (right ? 3u : 1u) : left ? 2u : 0u) << (8 * j + 2 * c);
				float u = in ? top[c] : 0.0f;
				v[4 * n + 2 * c] += u;
				v[4 * n + 2 * c + 1] = fma(u, u, v[4 * n + 2 * c + 1]);
			}
			said[j] = half2(top[0], top[1]);
		}
		lay2((uint*)o0 + out, said[0], said[1]);
		o2[out / 2] = ushort(code);
	}
#else
	int x = t.g % 4, y = t.g / 4;
	uint out[4];
	FULL EACH(n, 4) out[n] = uint((nb + n) / 2) * 128 + uint((n % 2 * 4 + t.l) * 16 + x * 4 + y * 2);
#if BACK
	// It asks for what the maps were before they were bent a tile ahead.
	uint held[2][4];
	float bias[4][2];
	FULL EACH(n, 4) FULL EACH(j, 2) bias[n][j] = i3[least_(nb + n, @wide - 1) * 8 + 2 * t.l + j];
#define HOLD(q) FULL EACH(n, 4) held[(q) % 2][n] = uint(i2[(uint(frame * 16 + quad * 4 + (q)) * blocks * 128 + out[n]) / 2]);
	if (on) {
		HOLD(0)
		HOLD(1)
	}
#endif
	if (on) FULL EACH(q, 4) {
		int tile = frame * 16 + quad * 4 + q;
		Place place = place_(tile, lg, @lot);
		bool in[2];
		FULL EACH(e, 2) in[e] = place.live && place.left + x < @w && place.top + y + 2 * e < @h;
		FULL EACH(n, 4) {
			float u[4];
			FULL EACH(i, 4) u[i] = in[i / 2] ? z[q][n][i] * by : 0.0f;
#if BACK
			float was[4];
			floats4(held[q % 2][n], was);
			FULL EACH(i, 4) {
				float s = was[i] * 0.125f;
				u[i] *= steep_(s);
				v[4 * n + i % 2 * 2] += u[i];
				v[4 * n + i % 2 * 2 + 1] = fma(u[i], s - bias[n][i % 2], v[4 * n + i % 2 * 2 + 1]);
			}
#else
			FULL EACH(i, 4) {
				v[4 * n + i % 2 * 2] += u[i];
				v[4 * n + i % 2 * 2 + 1] = fma(u[i], u[i], v[4 * n + i % 2 * 2 + 1]);
			}
#endif
			lay2((uint*)o0 + (uint(tile) * blocks * 128 + out[n]), half2(u[0], u[1]), half2(u[2], u[3]));
		}
#if BACK
		if (q < 2) HOLD(q + 2)
#endif
	}
#endif
	// The waves with the same channels add up their sums before they go to those of all
	// groups.
	share_(v, t.g);
	seen[t.wave * 64 + t.own * 2] = ubits(v[0]);
	seen[t.wave * 64 + t.own * 2 + 1] = ubits(v[1]);
	SYNC;
	const int SAME = TWIN ? 8 : 4;
	if (int(tid) < 64 * 8 / SAME) {
		int part = int(tid) / 64, i = int(tid) % 64 / 2, g = i / 4;
		int block = base + part * 4 + g / 4 * 2 + g / 2 % 2, c = 8 * block + i % 4 * 2 + g % 2;
		float s = 0.0f;
		FULL EACH(k, SAME) s += fbits(seen[(part * 4 + k) * 64 + int(tid) % 64]);
		int shard = (first * 16 >> lg) / SHARD;
		if (block < @wide)
			atomicAdd((unsigned long long*)o1 + (uint((@ghost + shard) * 8 * @wide + c) * 2 + tid % 2), (unsigned long long)llrintf(s * UNIT));
	}
";

/// Maps as the factor of the `next` layer, if there is one, normalized and bent, and
/// before they are bent as the way back needs them; and how they are normalized. A wave
/// takes four tiles of 32 channels. Buffers: factor, maps before they are bent, moments;
/// maps, sums, biases.
const BEND: &str = "
	int x = int(tid) % 32 / 8, j = int(tid) % 8, wave = int(bid) * WAVES + int(tid) / 32;
	int begin = wave / @deep * 4, b = wave % @deep;
	if (begin >= ((@lot << @lg) + 15) / 16 * 16) return;
	int shard = (begin >> @lg) / SHARD, c = 32 * b + 4 * j, own = (@ghost + shard) * 32 * @deep + c;
	Quad told[4], raw[4][2];
	FULL EACH(k, 4) told[k] = take4((const uint*)i1 + 4 * uint(own + k));
	Four bias = LD4(i2 + c);
	const uint* map = (const uint*)i0 + (uint(begin * 2 * @deep + 2 * b + j / 4) * 128 + uint(j % 4 * 32 + x * 4));
	FULL EACH(s, 4) FULL EACH(e, 2) raw[s][e] = take4(map + (uint(s * 2 * @deep) * 128 + e * 16));
	float mean[4], by[4], shift[4];
	FULL EACH(k, 4) {
		norm_(told[k], least_(SHARD, @lot - shard * SHARD) * @h * @w, mean[k], by[k]);
		shift[k] = fma(-mean[k], by[k], bias.v[k]);
	}
	if (begin % (SHARD << @lg) == 0 && x == 0) FULL EACH(k, 2) {
		Four m;
		m.v[0] = mean[2 * k];
		m.v[1] = by[2 * k];
		m.v[2] = mean[2 * k + 1];
		m.v[3] = by[2 * k + 1];
		*(Four*)(o2 + 2 * uint(own + 2 * k)) = m;
	}
	FULL EACH(s, 4) {
		Place at = place_(begin + s, @lg, @lot);
		bool in[4];
		FULL EACH(y, 4) in[y] = at.live && at.left + x < @w && at.top + y < @h;
		float v[4][4];
		FULL EACH(e, 2) {
			// The rows of a four are the first, the third, the second and the last.
			FULL EACH(i, 4) {
				float u[2];
				int y = i / 2 + i % 2 * 2;
				floats2(raw[s][e].v[i], u[0], u[1]);
				FULL EACH(k, 2) v[2 * e + k][y] = in[y] ? fma(u[k], by[2 * e + k], shift[2 * e + k]) : 0.0f;
			}
			uint kept[2];
			FULL EACH(y, 2) kept[y] = tiny4(8.0f * v[2 * e][y], 8.0f * v[2 * e + 1][y], 8.0f * v[2 * e][y + 2], 8.0f * v[2 * e + 1][y + 2]);
			lay2((uint*)o1 + (uint((begin + s) * 2 * @deep + 2 * b + j / 4) * 64 + uint(j % 4 * 16 + e * 8 + x * 2)), kept[0], kept[1]);
		}
		if (@next == 0) continue;
		Quad to;
		FULL EACH(k, 4) to.v[k] = tiny4(bent8_(v[k][0]), bent8_(v[k][1]), bent8_(v[k][2]), bent8_(v[k][3]));
		lay4((uint*)o0 + (uint((begin + s) * @deep + b) * 128 + uint(x * 32 + 4 * j)), to);
	}
";

/// Before what [`cores::SAY`] has: the largest numbers of the last maps. A group has a
/// picture. Buffers: the largest, what they were before the activation, where they are,
/// answers, slopes by maps, moments, sums; maps, nothing, biases, takes, classes, last
/// weights.
const LARGEST: &str = "
	SHARED float part[LINE * WAVES];
	int pic = int(bid), shard = pic / SHARD, lane = int(tid) % 32, wave = int(tid) / 32;
	if (pic >= @lot) return;
	uint base = uint(pic * @out), said = uint(pic * @classes);
	const uint* map = (const uint*)i0 + uint((pic << @lg) * (@out / 16)) * 128;
	for (int u = int(tid); u < @out / 2; u += GROUP) {
		int c = 2 * u;
		Four m = LD4(o5 + 2 * uint((@ghost + shard) * @out + c));
		Two bias = LD2(i2 + c);
		float top[2], high[2];
		int at[2];
		FULL EACH(k, 2) {
			top[k] = -1.0f;
			high[k] = 0.0f;
			at[k] = @h * @w;
		}
		EACH(j, 1 << @lg) {
			Quad raw[4];
			FULL EACH(x, 4) raw[x] = take4(map + (uint(j * (@out / 16) + u / 8) * 128 + uint(u % 8 * 16 + x * 4)));
			FULL EACH(i, 16) {
				int y = loose_(j >> 1) * 4 + i % 4 / 2 + i % 2 * 2, x = loose_(j) * 4 + i / 4, q = y * @w + x;
				bool in = y < @h && x < @w;
				float v[2];
				floats2(raw[i / 4].v[i % 4], v[0], v[1]);
				FULL EACH(k, 2) {
					float n = (v[k] - m.v[2 * k]) * m.v[2 * k + 1], b = 0.125f * bent8_(n + bias.v[k]);
					// The first of them, row by row.
					if (in && (b > top[k] || (b == top[k] && q < at[k]))) {
						top[k] = b;
						high[k] = n;
						at[k] = q;
					}
				}
			}
		}
		put2(o0 + base + uint(c), top[0], top[1]);
		put2(o1 + base + uint(c), high[0], high[1]);
		FULL EACH(k, 2) o2[base + uint(c + k)] = at[k];
	}
	SYNC_ALL;
";

/// After it: the slopes by the last maps before they were bent, of which only those of
/// the largest count.
const SLOPES: &str = "
	for (int u = int(tid); u < @out / 2; u += GROUP) {
		float s[2], d[2];
		FULL EACH(k, 2) s[k] = 0.0f;
		SOME(8) EACH(j, @classes) {
			float a = o3[said + uint(j)];
			FULL EACH(k, 2) s[k] = fma(a, i5[(2 * u + k) * @classes + j], s[k]);
		}
		Two z = LD2(o1 + base + uint(2 * u)), bias = LD2(i2 + 2 * u);
		int at[2];
		FULL EACH(k, 2) at[k] = o2[base + uint(2 * u + k)];
		floats2(half2(s[0] * steep_(z.v[0] + bias.v[0]), s[1] * steep_(z.v[1] + bias.v[1])), d[0], d[1]);
		EACH(j, 1 << @lg) FULL EACH(x, 4) {
			Quad to;
			FULL EACH(i, 4) {
				int q = (loose_(j >> 1) * 4 + i / 2 + i % 2 * 2) * @w + loose_(j) * 4 + x;
				bool in = loose_(j) * 4 + x < @w;
				to.v[i] = half2(in && q == at[0] ? d[0] : 0.0f, in && q == at[1] ? d[1] : 0.0f);
			}
			lay4((uint*)o4 + (uint(((pic << @lg) + j) * (@out / 16) + u / 8) * 128 + uint(u % 8 * 16 + x * 4)), to);
		}
		unsigned long long* sums = (unsigned long long*)o6 + uint((@ghost + shard) * @out + 2 * u) * 2;
		FULL EACH(k, 2) {
			atomicAdd(sums + 2 * k, (unsigned long long)llrintf(d[k] * 4294967296.0f));
			atomicAdd(sums + 2 * k + 1, (unsigned long long)llrintf(d[k] * z.v[k] * 4294967296.0f));
		}
	}
";

/// The slopes by a convolution's results as factors, from those by the normalized ones,
/// whose sums it also tells. Where it pools, they are zeros but where the largest were.
/// A wave takes four tiles of 32 channels. Buffers: factor, sums; slopes, maps before
/// they were bent, moments, biases, sums as integers, codes.
const TURN: &str = "
	int x = int(tid) % 32 / 8, j = int(tid) % 8, wave = int(bid) * WAVES + int(tid) / 32;
	int begin = wave / @deep * 4, b = wave % @deep;
	if (begin >= ((@lot << @lg) + 15) / 16 * 16) return;
	int shard = (begin >> @lg) / SHARD, c = 32 * b + 4 * j;
	uint own = uint((@ghost + shard) * 32 * @deep + c);
	Quad told[4], raw[2][2];
	Pair held[2][2];
	Four m[2], bias = LD4(i3 + c);
	FULL EACH(k, 2) m[k] = LD4(i2 + 2 * (own + 2 * k));
	FULL EACH(k, 4) told[k] = take4((const uint*)i4 + 4 * (own + k));
	uint at = uint(begin * 2 * @deep + 2 * b + j / 4) * 128 + uint(j % 4 * 32 + x * 4);
	// It asks for what it needs of a tile while it works on the one before the last.
#if POOL
	uint codes[2][2];
#define CODE(s, e, q) codes[(s) % 2][e] = uint(i5[(q) / 4]);
#else
#define CODE(s, e, q)
#endif
#define ASK(s) FULL EACH(e, 2) { \\
		uint q = at + uint((s) * 2 * @deep) * 128 + e * 16; \\
		raw[(s) % 2][e] = take4((const uint*)i0 + q); \\
		held[(s) % 2][e] = take2((const uint*)i1 + q / 2); \\
		CODE(s, e, q) \\
	}
	ASK(0)
	ASK(1)
	float by[4], all[4], along[4], share = one_over(float(least_(SHARD, @lot - shard * SHARD) * @h * @w));
	FULL EACH(k, 4) {
		by[k] = m[k / 2].v[k % 2 * 2 + 1];
		all[k] = float(long_(told[k].v[0], told[k].v[1])) * 2.3283064e-10f;
		along[k] = float(long_(told[k].v[2], told[k].v[3])) * 2.3283064e-10f;
	}
	if (begin % (SHARD << @lg) == 0 && x == 0) FULL EACH(k, 4) put2(o1 + 2 * (own + k), all[k], along[k]);
	FULL EACH(k, 4) {
		by[k] *= RISE;
		all[k] *= -share * by[k];
		along[k] *= -share * by[k];
	}
	FULL EACH(s, 4) {
		Place place = place_(begin + s, @lg, @lot);
		bool in[4];
		FULL EACH(y, 4) in[y] = place.live && place.left + x < @w && place.top + y < @h;
		float v[4][4];
		FULL EACH(e, 2) FULL EACH(y, 2) {
			float was[4];
			floats4(held[s % 2][e].v[y], was);
			FULL EACH(i, 2) {
				float d[2];
				floats2(raw[s % 2][e].v[2 * y + i], d[0], d[1]);
				FULL EACH(k, 2) {
					int q = 2 * e + k;
					float n = fma(was[2 * i + k], 0.125f, -bias.v[q]), u = fma(along[q], n, fma(d[k], by[q], all[q]));
					u = fminf(fmaxf(u, -UP * RISE), UP * RISE);
					v[q][y + 2 * i] = in[y + 2 * i] ? u : 0.0f;
				}
			}
		}
#if POOL
		uint code[2];
		FULL EACH(e, 2) code[e] = codes[s % 2][e];
#endif
		if (s < 2) ASK(s + 2)
		Quad to;
#if POOL
		FULL EACH(h, 2) FULL EACH(l, 2) {
			FULL EACH(k, 4) {
				float u[4];
				FULL EACH(y, 4) {
					int row = 2 * h + y / 2;
					uint top = code[k / 2] >> (8 * (row % 2 * 2 + row / 2) + k % 2 * 2) & 3u;
					u[y] = top == uint(y % 2 * 2 + l) ? v[k][row] : 0.0f;
				}
				to.v[k] = wide4(u[0], u[1], u[2], u[3]);
			}
			lay4((uint*)o0 + (uint(((begin + s) * 4 + 2 * h + x / 2) * @deep + b) * 128 + uint((x % 2 * 2 + l) * 32 + 4 * j)), to);
		}
#else
		FULL EACH(k, 4) to.v[k] = wide4(v[k][0], v[k][1], v[k][2], v[k][3]);
		lay4((uint*)o0 + (uint((begin + s) * @deep + b) * 128 + uint(x * 32 + 4 * j)), to);
#endif
	}
";

/// Part of the gradient by a layer's weights: 32 channels that go in by 64 that come
/// out, over some of a lot's frames. A wave has a tap and adds up over the pixels of two
/// tiles, one above the other, at a time. The group has a frame of maps near, with the
/// pixels around it, while it asks for the next one. Buffers: parts; maps, slopes.
const TALLY: &str = "
	const int THREADS = TALLY_GROUP, PIECE = 21 * 9 * 8;
	SHARED Quad seen[2 * 21 * 9 * 8];
	int wave = int(tid) / 32, l = int(tid) % 4, g = int(tid) % 32 / 4, down = wave / 3 - 1, right = wave % 3 - 1;
	const int lg = @lg, lf = lg < 4 ? lg / 2 : 2, frames = ((@lot << lg) + 15) / 16;
	int unit = int(bid) / @parts, part = int(bid) % @parts, ib = unit % @deep, ob = unit / @deep * 2, wide = @wide / 4;
	int begin = frames * part / @parts, end = frames * (part + 1) / @parts;
	bool rims = lg > 4, both = ob + 1 < wide;
#define ROW(tile) ((tile) * 4 + ((tile) >> lf))
	// Where a thread finds fours of a frame, of four channels each, and where the group
	// has them: those of its sixteen tiles, then those of the tiles around it, if its
	// picture has more than that. Channels start elsewhere in each column, so that no
	// two threads of a wave ask the same bank of memory.
#define SEAT(col, row, four) (((col) * 9 + (row)) * 8 + (((four) + 2 * (col)) & 7))
	int to[3], col[3], row[3];
	bool has[3];
	FULL EACH(e, 3) {
		int i = int(tid) + e * THREADS, x = i % 32 / 8, y = i < 768 ? i / 128 % 2 * 5 - 1 : i % 48 / 8 - 1;
		has[e] = i < 512 || rims;
		if (i < 512) {
			col[e] = loose_(i / 32) * 4 + x;
			row[e] = loose_(i / 64);
			to[e] = SEAT(ROW(loose_(i / 32)) + 1 + x, row[e] + 1 + (row[e] >> lf), i % 8);
		} else {
			col[e] = i < 768 ? i % 128 / 8 : (i - 768) / 48 * 17 - 1;
			row[e] = y;
			to[e] = SEAT(col[e] + 1, y + 1, i % 8);
		}
	}
	const uint *from = (const uint*)i0, *slopes = (const uint*)i1;
#define ASK(e, f, raw) { \\
		int i = int(tid) + (e) * THREADS, own = (f) & ((1 << (rims ? lg - 4 : 0)) - 1), tile = (f) * 16 + i / 32; \\
		int x = loose_(own) * 16 + col[e], y = loose_(own >> 1) * 4 + row[e]; \\
		FULL EACH(j, 4) raw.v[j] = 0u; \\
		if (i >= 512) tile = (x >> 2 | y) >> lg / 2 != 0 ? -1 : ((f) - own) * 16 + (knit_(x >> 2) | knit_(y) << 1); \\
		if (has[e] && tile >= 0) raw = take4(from + (uint(tile * @deep + ib) * 128 + uint((x & 3) * 32 + i % 8 * 4))); \\
	}
#define SHOW(e, b, raw) if (has[e]) seen[(b) * PIECE + to[e]] = raw;
	// What lies around pictures that a frame has more than one of, or one of, stays zeros.
	if (!rims) {
		Quad none;
		FULL EACH(j, 4) none.v[j] = 0u;
		for (int i = int(tid); i < 2 * 21 * 9 * 8; i += THREADS) seen[i] = none;
	}
	SYNC;
	// A thread's slopes of 32 channels: of two tiles by eight columns of a product.
	Quad next[4];
#define NEAR(f, u) { \\
		int own = ((u) & 1) | ((u) & 6) << 1; \\
		const uint* s = slopes + (uint(((f) * 16 + own) * wide + ob) * 128 + uint(l * 32 + g * 4)); \\
		FULL EACH(e, 2) { \\
			next[e] = take4(s + uint(2 * e * wide) * 128); \\
			if (both) next[2 + e] = take4(s + uint(2 * e * wide + 1) * 128); \\
		} \\
	}
	if (begin < end) {
		Quad raw[3];
		FULL EACH(e, 3) ASK(e, begin, raw[e])
		FULL EACH(e, 3) SHOW(e, 0, raw[e])
		NEAR(begin, 0)
	}
	float z[2][8][4];
	clear(z);
	SYNC;
	for (int f = begin; f < end; f++) {
		int b = (f - begin) % 2;
		bool more = f + 1 < end;
		Quad raw;
		FULL EACH(u, 8) {
			if (more && u % 2 == 0 && u < 6) ASK(u / 2, f + 1, raw)
			Quad y[4];
			FULL EACH(e, 4) y[e] = next[e];
			if (u < 7) NEAR(f, u + 1)
			else if (more) NEAR(f + 1, 0)
			int own = (u & 1) | (u & 6) << 1, tx = loose_(own), ty = loose_(own >> 1), up = down < 0 ? 1 : 0;
			int col = ROW(tx) + 1 + l + right, high[2];
			high[0] = ty + 1 + (ty >> lf) - up;
			high[1] = ty + 2 + ((ty + 1) >> lf) - up;
			FULL EACH(i, 2) {
				uint a[4];
				FULL EACH(m, 4) {
					// Four rows from the words of two tiles.
					int c = 16 * i + 8 * (m % 2) + g, at = b * PIECE + SEAT(col, high[m / 2], c / 4);
					a[m] = seen[at].v[c % 4];
					if (down != 0) a[m] = __funnelshift_r(a[m], seen[at + 8].v[c % 4], down < 0 ? 24 : 8);
				}
				FULL EACH(n, 4) maps_by_slopes(z[i][n], a[0], a[1], a[2], a[3], y[0].v[n], y[1].v[n]);
				if (both) FULL EACH(n, 4) maps_by_slopes(z[i][4 + n], a[0], a[1], a[2], a[3], y[2].v[n], y[3].v[n]);
			}
			if (more && u % 2 == 1 && u < 6) SHOW(u / 2, 1 - b, raw)
		}
		SYNC;
	}
	// A thread has eight channels in a row that come out, for two that go in.
	FULL EACH(i, 2) FULL EACH(e, 2) FULL EACH(b, 2) if (b == 0 || both) {
		Quad v;
		FULL EACH(k, 4) {
			float u[2];
			FULL EACH(h, 2) {
				u[h] = fminf(fmaxf(0.125f / RISE * z[i][4 * b + k % 2 * 2 + h][2 * e + k / 2], -65504.0f), 65504.0f);
			}
			v.v[k] = half2(u[0], u[1]);
		}
		int in = g + 8 * e;
		uint block = uint((part * 2 * @deep + 2 * ib + i) * 2 * wide + 2 * (ob + b) + l / 2);
		lay4((uint*)o0 + ((block * 9 + uint(wave)) * 128 + uint((in % 2 * 8 + in / 2) * 8 + l % 2 * 4)), v);
	}
";

/// The gradient by a layer's weights from its `parts`, on top of that of the lots before
/// if it is to `add`. After the `last` one it also adds up the squares of what will move
/// the weights. Buffers: gradient, sums; parts, momentum.
const FOLD: &str = "
	SHARED float part[WAVES];
	int pairs = @in * @out * 128, i = int(gid), wave = int(tid) / 32;
	float s = 0.0f;
	if (i < pairs) {
		uint at = uint(i / 128) * (9 * 128) + uint(i % 128);
		float g[9][2];
		clear(g);
		const uint* from = (const uint*)i0 + at;
		SOME(4) EACH(k, @parts) {
			uint w[9];
			FULL EACH(a, 9) w[a] = from[a * 128];
			from += uint(pairs) * 9;
			FULL EACH(a, 9) {
				float x, y;
				floats2(w[a], x, y);
				g[a][0] += x;
				g[a][1] += y;
			}
		}
		Two old[9], m[9];
		FULL EACH(a, 9) {
			old[a].v[0] = old[a].v[1] = m[a].v[0] = m[a].v[1] = 0.0f;
			if (@add != 0) old[a] = LD2(o0 + 2 * (at + a * 128));
			if (@last != 0) m[a] = LD2(i1 + 2 * (at + a * 128));
		}
		FULL EACH(a, 9) {
			FULL EACH(j, 2) {
				g[a][j] += old[a].v[j];
				float x = fma(QUICK, fma(QUICK, m[a].v[j], g[a][j]), g[a][j]);
				s = fma(x, x, s);
			}
			put2(o0 + 2 * (at + a * 128), g[a][0], g[a][1]);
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

/// Lays the weights out in bytes, for the way ahead and for that back, and adds up
/// their squares. A group has the second factor of a product at each tap. Buffers:
/// layers.
const LAY: &str = "
	SHARED Quad lines[9 * 16];
	SHARED float part[WAVES];
	int own = int(bid);
	FIND(s, on, @layers, 2 * s->in * s->out)
	if (!on) return;
	int all = s->in * s->out;
	bool back = own >= all;
	if (back) own -= all;
	int across = (back ? s->in : s->out) * 2, n = own % across, row = int(tid) / 8, col = int(tid) % 8;
	int deep = own / across * 32 + row, wide = 8 * n + col, in = back ? wide : deep, out = back ? deep : wide;
	const float* w = s->w + (uint(in / 16 * s->out + out / 16) * (9 * 256) + seat_(in % 16, out % 16));
	float v[9], sum = 0.0f;
	FULL EACH(a, 9) v[a] = w[a * 256];
	FULL EACH(a, 9) sum = fma(v[a], v[a], sum);
	sum = sum_(sum);
	if (tid % 32 == 0) part[tid / 32] = sum;
	uchar* to = (uchar*)lines + ((col * 4 + row % 16 / 4) * 2 + row / 16) * 4 + row % 4;
	// The way back goes over the taps from the last on.
	FULL EACH(a, 9) to[(back ? 8 - a : a) * 256] = uchar(tiny4(v[a] * s->by, 0.0f, 0.0f, 0.0f));
	SYNC;
	if (tid < 144) {
		uint* at = (uint*)(back ? s->wt : s->ww) + uint((own / across * 9 + int(tid) / 16) * across + n) * 64;
		lay4(at + tid % 16 * 4, lines[tid]);
	}
	if (tid == 0 && !back) {
		FULL EACH(k, WAVES - 1) sum += part[k + 1];
		s->squares[(all + 1) / 2 + own] = sum;
	}
";

/// The sums of the slopes by what the first filters say. Buffers: sums; the same as
/// integers.
const JOIN: &str = "
	if (int(gid) >= @n) return;
	Quad v = take4((const uint*)i0 + 4 * gid);
	put2(o0 + 2 * gid, float(long_(v.v[0], v.v[1])) * 2.3283064e-10f, float(long_(v.v[2], v.v[3])) * 2.3283064e-10f);
";

/// Zeros for so many fours. Buffers: those.
const CLEAR: &str = "
	if (int(gid) >= @n) return;
	Quad v;
	FULL EACH(j, 4) v.v[j] = 0u;
	lay4((uint*)o0 + 4 * gid, v);
";

/// The kernels.
pub(super) struct Kernels {
    look: u64,
    /// The convolutions ahead, without pooling and with it, and that back; and the
    /// same for twins.
    through: [[u64; 3]; 2],
    bend: u64,
    top: u64,
    /// Without pooling, and with it.
    turn: [u64; 2],
    tally: u64,
    fold: u64,
    lay: u64,
    join: u64,
    clear: u64,
    moving: moving::Kernels,
}

/// What kernels that go by tiles are told of them.
const MAP: [&str; 6] = ["lot", "lg", "h", "w", "ghost", "deep"];

/// What [`THROUGH`] is written for: whether it pools, goes back and takes twins.
fn way(pool: bool, back: bool, twins: bool) -> String {
    let [pool, back, twins] = [pool, back, twins].map(usize::from);
    // Channels of columns and rows lie so far apart that no two threads of a wave ask
    // the same bank of a group's memory.
    let stride = 172 - 2 * pool;
    let unit = UNITS[back];
    format!(
        "#define POOL {pool}\n#define BACK {back}\n#define TWIN {twins}\n\
         #define STRIDE {stride}\n#define UNIT {unit}\n"
    )
}

/// The kernels' sources in the order that [`Kernels::new`] has them in, for how many
/// colours and whether of bytes.
fn sources(d: Dialect, colours: usize, bytes: bool) -> [String; 16] {
    use Ty::{Byte as B, Half as H, F, I};
    // The registers that a kernel's threads may take are those that two groups leave
    // one another, or one of more threads.
    let make = |consts: &str, outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
        let t = Text {
            outs,
            ins,
            params,
            body,
        };
        let text = super::source(d, consts, &[cores::HELP, moving::MORE, HELP], &t);
        let bounds = if body == TALLY {
            format!("{TALLY_GROUP}, 1")
        } else {
            format!("{GROUP}, 2")
        };
        text.replace(
            "__global__ void k(",
            &format!("__global__ void __launch_bounds__({bounds}) k("),
        )
    };
    let map = |more: &[&'static str]| [&MAP[..], more].concat();
    let patch = 4 * colours;
    let through = |pool, back, twins| {
        let params = map(&["wide", "by"]);
        make(
            &way(pool, back, twins),
            &[I, I, H],
            &[I, I, I, F],
            &params,
            THROUGH,
        )
    };
    let rise = format!("#define RISE {RISE:?}f\n");
    let turn = |pool: bool| {
        let consts = format!("#define POOL {}\n{rise}", usize::from(pool));
        make(&consts, &[I, F], &[I, I, F, F, I, I], &map(&[]), TURN)
    };
    let top = [LARGEST, cores::ANSWER, cores::LOSS, SLOPES].concat();
    [
        make(
            &format!("#define COLOURS {colours}\n#define PATCH {patch}\n"),
            &[I, I],
            &[if bytes { B } else { F }, I, F, F, F],
            &[
                "lot", "lg", "h", "w", "deep", "first", "each", "down", "across", "apart", "hold",
            ],
            LOOK,
        ),
        through(false, false, false),
        through(true, false, false),
        through(false, true, false),
        through(false, false, true),
        through(true, false, true),
        through(false, true, true),
        make("", &[I, I, F], &[I, I, F], &map(&["next"]), BEND),
        make(
            "#define LINE 64\n",
            &[F, F, I, F, I, F, I],
            &[I, F, F, I, I, F],
            &[
                "lot", "lg", "h", "w", "out", "ghost", "first", "classes", "by", "smooth",
            ],
            &top,
        ),
        turn(false),
        turn(true),
        make(
            &format!("#define TALLY_GROUP {TALLY_GROUP}\n{rise}"),
            &[I],
            &[I, I],
            &["lot", "lg", "deep", "wide", "parts"],
            TALLY,
        ),
        make(
            "",
            &[F, F],
            &[I, F],
            &["in", "out", "parts", "add", "last"],
            FOLD,
        ),
        make("", &[], &[I], &["layers"], LAY),
        make("", &[F], &[I], &["n"], JOIN),
        make("", &[I], &[], &["n"], CLEAR),
    ]
}

impl Kernels {
    pub fn new(dev: &dyn Driver, colours: usize, bytes: bool) -> Result<Self> {
        let mut all = [0; 16];
        for (k, text) in all.iter_mut().zip(sources(dev.dialect(), colours, bytes)) {
            *k = dev.compile(&text)?;
        }
        let [look, a, b, c, d, e, f, bend, top, g, h, tally, fold, lay, join, clear] = all;
        Ok(Self {
            look,
            through: [[a, b, c], [d, e, f]],
            bend,
            top,
            turn: [g, h],
            tally,
            fold,
            lay,
            join,
            clear,
            moving: moving::Kernels::new(dev)?,
        })
    }
}

/// What a network's maps lie in.
pub(super) struct Maps {
    /// The logarithms of the tiles that pictures have along a side as each map, from
    /// what the first filters say on.
    sides: Vec<usize>,
    /// Among how many groups a lot's frames are shared out for each layer's gradient.
    shares: Vec<usize>,
    /// What goes into each layer, as a factor.
    inputs: Vec<Mem>,
    /// Each map before it is bent, and where the largest of each square was.
    held: Vec<Mem>,
    codes: Vec<Mem>,
    /// What comes out of a layer, or the slopes by what goes in, and the slopes by its
    /// results as a factor: only one kernel after another needs them.
    raw: Mem,
    slopes: Mem,
    /// The parts of a gradient.
    parts: Mem,
    /// Sums by the batch's shards and channels: where those of each map start, which
    /// its slopes' follow.
    sums: Mem,
    starts: Vec<usize>,
}

/// The layer's blocks of channels as factors, that go in and that come out.
fn blocks(l: &Layer) -> [usize; 2] {
    [l.inp / DEEP, l.out / DEEP]
}

/// The groups that it takes for a layer's gradient by a frame: each has a block of
/// channels that go in, and two that come out.
fn units(l: &Layer) -> usize {
    let [deep, wide] = blocks(l);
    deep * wide.div_ceil(2)
}

/// Among how many groups so many frames are best shared out, which each add up a part
/// of a gradient: more leave fewer processors idle, and more to add up.
fn shares(l: &Layer, frames: usize, cores: usize) -> usize {
    let taken = |parts: usize| {
        let turns = (units(l) * parts).div_ceil(cores.max(1));
        turns * frames.div_ceil(parts) * CLOCKS + parts * TAPS * l.inp * l.out / ADDED
    };
    (1..=frames).min_by_key(|&n| taken(n)).unwrap_or(1)
}

impl Maps {
    /// The room for lots of `lot` pictures and batches of so many shards, of which the
    /// first filters make maps of `deep` channels.
    pub fn new(
        dev: &Arc<dyn Driver>,
        layers: &[Layer],
        lot: usize,
        ghosts: usize,
        deep: usize,
    ) -> Result<Self> {
        let sides = sides(layers).unwrap_or_default();
        // The channels of each map.
        let channels: Vec<usize> = [deep]
            .into_iter()
            .chain(layers.iter().map(|l| l.out))
            .collect();
        let bytes = |n: usize| Mem::new(dev, n.div_ceil(4));
        let size = |i: usize| pixels(lot, sides[i]) * channels[i];
        let most = |f: &dyn Fn(usize) -> usize| (0..layers.len()).map(f).max().unwrap_or(0);
        let shares: Vec<usize> = (layers.iter().zip(&sides))
            .map(|(l, &side)| shares(l, frames(lot, side), dev.cores()))
            .collect();
        let parts = (layers.iter().zip(&shares))
            .map(|(l, n)| n * TAPS * l.inp * l.out)
            .max()
            .unwrap_or(0);
        let mut starts = Vec::with_capacity(channels.len());
        let mut end = 0;
        for c in &channels {
            starts.push(end);
            end += 2 * 4 * ghosts * c;
        }
        Ok(Self {
            shares,
            inputs: (0..layers.len())
                .map(|i| bytes(size(i)))
                .collect::<Result<_>>()?,
            held: (0..channels.len())
                .map(|i| bytes(size(i)))
                .collect::<Result<_>>()?,
            codes: (layers.iter().enumerate())
                .map(|(i, l)| bytes(if l.pool { size(i + 1) / 2 } else { 0 }))
                .collect::<Result<_>>()?,
            raw: bytes(2 * most(&|i| size(i)).max(size(layers.len())))?,
            slopes: bytes(most(&|i| {
                spread(&layers[i], lot, &sides[i..]) * layers[i].out
            }))?,
            parts: bytes(2 * parts)?,
            sums: Mem::new(dev, end)?,
            starts,
            sides,
        })
    }

    /// Where the sums of a map's numbers lie, or if it goes `back` of its slopes.
    fn sums(&self, map: usize, back: bool) -> Result<u64> {
        let next = self
            .starts
            .get(map + 1)
            .copied()
            .unwrap_or(self.sums.words());
        let start = self.starts[map];
        let at = if back { (start + next) / 2 } else { start };
        Ok(self.sums.device()? + 4 * at as u64)
    }
}

/// A lot of pictures: which shard of the batch it starts with, and how many it has.
#[derive(Clone, Copy)]
struct Lot {
    ghost: usize,
    all: usize,
}

impl Lot {
    /// What kernels are told of a map of its pictures with so many tiles along a side,
    /// and then `more`.
    fn map(self, side: usize, [h, w]: [usize; 2], deep: usize, more: &[usize]) -> Vec<i32> {
        let own = [self.all, 2 * side, h, w, self.ghost, deep];
        own.iter().chain(more).map(|&v| int(v)).collect()
    }
}

/// The rows and columns of what comes out of a layer.
fn after(l: &Layer) -> [usize; 2] {
    let by = if l.pool { 2 } else { 1 };
    [l.h / by, l.w / by]
}

/// What a layer's weights are multiplied by as numbers of 8 bits. The largest there can
/// be are 1, and most are as small as the channels that go in are many.
pub(super) fn scale(s: &Side) -> f32 {
    (12.0 * (s.real[0] as f32).sqrt()).min(400.0)
}

/// Multiplies maps by a layer's weights, or if it goes `back` slopes by them.
fn through(
    net: &Pupil,
    k: &Kernels,
    lot: Lot,
    (i, s): (usize, &Side),
    back: bool,
    bufs: [u64; 7],
) -> Result<()> {
    let Some(m) = &net.maps else {
        return Ok(());
    };
    let l = &s.at;
    let [deep, wide] = if back {
        [l.out / DEEP, l.inp / 8]
    } else {
        [l.inp / DEEP, l.out / 8]
    };
    let side = m.sides[i];
    let frames = frames(lot.all, side);
    // Two frames fit a group at a time whose channels all do.
    let twins = deep == 1 && wide == DEEP / 8;
    let groups = if twins {
        frames.div_ceil(2)
    } else {
        frames * wide.div_ceil(8)
    };
    let kind = if back { 2 } else { usize::from(l.pool) };
    let by = if back { 1.0 / RISE } else { 0.125 } / scale(s);
    let mut of = lot.map(side, [l.h, l.w], deep, &[wide]);
    of.push(bits(by));
    net.go(
        k.through[usize::from(twins)][kind],
        groups * GROUP,
        &bufs,
        &of,
    )
}

/// Takes `lot` pictures, the `first`th told and on, through the network, and the loss's
/// slopes back to the last maps. If it goes back to the `offsets` of the first filters,
/// it keeps what those say.
pub(super) fn ahead(
    net: &Pupil,
    k: &Kernels,
    first: usize,
    (ghost, lot): (usize, usize),
    offsets: bool,
) -> Result<()> {
    let (Some(m), Some(last)) = (&net.maps, net.layers.last()) else {
        return Ok(());
    };
    if ghost == 0 {
        let n = m.sums.words() / 4;
        net.go(k.clear, n, &[m.sums.device()?], &[int(n)])?;
    }
    let [h, w, colours] = net.size;
    let [down, across, apart] = net.apart;
    let deep = net.zero.words() / DEEP;
    let side = m.sides[0];
    let of = [
        lot,
        2 * side,
        h,
        w,
        deep,
        first,
        h * w * colours,
        down,
        across,
        apart,
        usize::from(offsets),
    ];
    let waves = |side: usize, blocks: usize| FRAME / 4 * frames(lot, side) * blocks * 32;
    net.go(
        k.look,
        waves(side, 1),
        &[
            m.inputs[0].device()?,
            m.held[0].device()?,
            net.pixels.device()?,
            net.takes.device()?,
            net.scale.device()?,
            net.mix.device()?,
            net.offset.device()?,
        ],
        &of.map(int),
    )?;
    let all = Lot { ghost, all: lot };
    let raw = m.raw.device()?;
    for (i, s) in net.layers.iter().enumerate() {
        let l = &s.at;
        let sums = m.sums(i + 1, false)?;
        let bufs = [
            raw,
            sums,
            m.codes[i].device()?,
            m.inputs[i].device()?,
            s.ww.device()?,
            raw,
            raw,
        ];
        through(net, k, all, (i, s), false, bufs)?;
        let next = m.inputs.get(i + 1);
        let [_, wide] = blocks(l);
        net.go(
            k.bend,
            waves(m.sides[i + 1], wide),
            &[
                next.map_or(Ok(raw), Mem::device)?,
                m.held[i + 1].device()?,
                s.moments.device()?,
                raw,
                sums,
                s.bias.device()?,
            ],
            &all.map(
                m.sides[i + 1],
                after(l),
                wide,
                &[usize::from(next.is_some())],
            ),
        )?;
    }
    let n = net.layers.len();
    let [h, w] = after(&last.at);
    let of = [
        lot,
        2 * m.sides[n],
        h,
        w,
        last.at.out,
        ghost,
        first,
        net.classes,
    ]
    .map(int);
    let by = [1.0 / last.real[1] as f32, net.smooth].map(bits);
    net.go(
        k.top,
        lot * GROUP,
        &[
            net.tops.device()?,
            net.slopes.device()?,
            net.at.device()?,
            net.answers.device()?,
            raw,
            last.moments.device()?,
            m.sums(n, true)?,
            raw,
            raw,
            last.bias.device()?,
            net.takes.device()?,
            net.labels.device()?,
            net.head.device()?,
        ],
        &[&of[..], &by].concat(),
    )
}

/// The gradients by convolutions, biases and `offsets` of the lot that went ahead last,
/// added to those of the lots before unless it is the first.
pub(super) fn back(
    net: &Pupil,
    k: &Kernels,
    (ghost, lot): (usize, usize),
    offsets: bool,
) -> Result<()> {
    let Some(m) = &net.maps else {
        return Ok(());
    };
    let all = Lot { ghost, all: lot };
    let last = ghost * SHARD + lot >= net.batch;
    let [raw, slopes] = [m.raw.device()?, m.slopes.device()?];
    for (i, s) in net.layers.iter().enumerate().rev() {
        let l = &s.at;
        let [deep, wide] = blocks(l);
        let side = m.sides[i + 1];
        net.go(
            k.turn[usize::from(l.pool)],
            FRAME / 4 * frames(lot, side) * wide * 32,
            &[
                slopes,
                s.sums.device()?,
                raw,
                m.held[i + 1].device()?,
                s.moments.device()?,
                s.bias.device()?,
                m.sums(i + 1, true)?,
                m.codes[i].device()?,
            ],
            &all.map(side, after(l), wide, &[]),
        )?;
        let side = m.sides[i];
        let parts = m.shares[i].min(frames(lot, side));
        let groups = u32::try_from(units(l) * parts).unwrap_or(u32::MAX);
        let input = m.inputs[i].device()?;
        launch_of(
            &*net.dev,
            k.tally,
            groups,
            TALLY_GROUP,
            &[m.parts.device()?, input, slopes],
            &[lot, 2 * side, deep, l.out / 8, parts].map(int),
            &net.errors,
        )?;
        net.go(
            k.fold,
            (2 * deep * 2 * wide).div_ceil(2) * GROUP,
            &[
                s.gw.device()?,
                s.parts.device()?,
                m.parts.device()?,
                s.first.device()?,
            ],
            &[
                2 * deep,
                2 * wide,
                parts,
                usize::from(ghost > 0),
                usize::from(last),
            ]
            .map(int),
        )?;
        if i == 0 && !offsets {
            return Ok(());
        }
        // What the biases of the maps before are.
        let before = i.checked_sub(1).and_then(|i| net.layers.get(i));
        let bias = before.map_or(&net.zero, |s| &s.bias).device()?;
        let bufs = [
            raw,
            m.sums(i, true)?,
            raw,
            slopes,
            s.wt.device()?,
            m.held[i].device()?,
            bias,
        ];
        through(net, k, all, (i, s), true, bufs)?;
    }
    if !last {
        return Ok(());
    }
    let n = net.sums.words() / 2;
    net.go(
        k.join,
        n,
        &[net.sums.device()?, m.sums(0, true)?],
        &[int(n)],
    )
}

/// Lays all weights out in bytes.
pub(super) fn lay(net: &Pupil, k: &Kernels) -> Result<()> {
    let groups = moving::all(net, |l| 2 * moving::blocks(l).iter().product::<usize>());
    moving::go(net, k.lay, groups, &[])
}

/// Moves the weights of all convolutions by the gradients of the batch.
pub(super) fn forward(net: &Pupil, k: &Kernels, rate: f32) -> Result<()> {
    moving::forward(net, &k.moving, rate)?;
    lay(net, k)
}

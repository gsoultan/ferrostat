//! The kernel that takes networks through a step, and that which tests them.
//!
//! A wave takes blocks of sixteen rows, forward and back, without letting go of
//! what one layer gives the next: the threads that hold a result hold it the way
//! the next product wants its left factor. Only the gradient needs the rows of
//! all waves, so what it is made of lies in shared memory. All factors are
//! numbers of 16 bits, two to a word; what is added up has 32.
//!
//! What SiLU makes of a sum is told by half of it. So steps have halves of all
//! weights and biases, and add up halves. On the way back, twice the slopes of
//! SiLU make up for that.
//!
//! `mma16` has a block of 16 rows and 8 columns of a result from 16 numbers for
//! each. A thread is one of eight, `g`, by four, `l`. Of a left factor it has
//! rows `g` and `g + 8`, of a right one column `g`, and of the numbers in
//! between those from `2 * l` and from `2 * l + 8` on, by twos. Of the result it
//! has rows `g` and `g + 8` and two columns from `2 * l` on.

use super::shape::Sizes;
use std::fmt::Write as _;
use std::ops::Range;

/// What all kernels here are written with.
pub(super) const HELP: &str = "
struct __align__(16) Four { float v[4]; };
struct __align__(16) Words { uint v[4]; };
struct __align__(8) Two { float v[2]; };
struct __align__(8) Pair { uint v[2]; };
#define LD4(p) (*(const Four*)(p))
#define LDW(p) (*(const Words*)(p))
#define LD2(p) (*(const Two*)(p))
#define LDP(p) (*(const Pair*)(p))
#define FULL _Pragma(\"unroll\")
#define ONES 0x3c003c00u

/// Adds a wave's product to `c`. All threads of the wave call it together. What
/// comes out may lie elsewhere than what goes in, which saves copies.
DECL void mma16(float (&c)[4], uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
	float d[4];
	asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\"
		: \"=f\"(d[0]), \"=f\"(d[1]), \"=f\"(d[2]), \"=f\"(d[3])
		: \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1), \"f\"(c[0]), \"f\"(c[1]), \"f\"(c[2]), \"f\"(c[3]));
	FULL for (int i = 0; i < 4; ++i) c[i] = d[i];
}

/// Two numbers of 16 bits in a word.
DECL uint half2(float x, float y) {
	uint r;
	asm(\"{ .reg .b16 a, b; cvt.rn.f16.f32 a, %1; cvt.rn.f16.f32 b, %2; mov.b32 %0, {a, b}; }\" : \"=r\"(r) : \"f\"(x), \"f\"(y));
	return r;
}
/// The first numbers of two words, and their second ones.
DECL uint low2(uint x, uint y) {
	uint r;
	asm(\"prmt.b32 %0, %1, %2, 0x5410;\" : \"=r\"(r) : \"r\"(x), \"r\"(y));
	return r;
}
DECL uint high2(uint x, uint y) {
	uint r;
	asm(\"prmt.b32 %0, %1, %2, 0x7632;\" : \"=r\"(r) : \"r\"(x), \"r\"(y));
	return r;
}
/// Sums of two and two numbers, as far as they are from 0 to 1.
DECL uint share2(uint x, uint y) {
	uint r;
	asm(\"add.rn.sat.f16x2 %0, %1, %2;\" : \"=r\"(r) : \"r\"(x), \"r\"(y));
	return r;
}
/// Two numbers, no larger than 16 bits can have them.
DECL uint least2(uint x) {
	uint r;
	asm(\"min.f16x2 %0, %1, %2;\" : \"=r\"(r) : \"r\"(x), \"r\"(0x7bff7bffu));
	return r;
}
/// `(1 - t) * y + (1 + t)` of two and two numbers.
DECL uint rise2(uint t, uint y) {
	uint r;
	asm(\"{ .reg .b32 a, b; sub.rn.f16x2 a, %3, %1; add.rn.f16x2 b, %3, %1; fma.rn.f16x2 %0, a, %2, b; }\" : \"=r\"(r)
		: \"r\"(t), \"r\"(y), \"r\"(ONES));
	return r;
}
/// Products of two and two numbers, of which the second are at most 2.2. Of the
/// first it takes no more than 28,672, for whose products 16 bits have room.
DECL uint times2(uint x, uint y) {
	uint r;
	asm(\"{ .reg .b32 a, b; min.f16x2 a, %1, %3; max.f16x2 b, a, %4; mul.rn.f16x2 %0, b, %2; }\" : \"=r\"(r)
		: \"r\"(x), \"r\"(y), \"r\"(0x77007700u), \"r\"(0xf700f700u));
	return r;
}

/// The hyperbolic tangent, to 11 bits.
DECL float tanh_(float x) {
	float r;
	asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(r) : \"f\"(x));
	return r;
}
/// Four words that one instruction of a wave takes and no later one, so that
/// the memory near need not keep them.
DECL Words once(const int* p) {
	Words r;
	asm(\"ld.global.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];\"
		: \"=r\"(r.v[0]), \"=r\"(r.v[1]), \"=r\"(r.v[2]), \"=r\"(r.v[3]) : \"l\"(p));
	return r;
}
/// Brings what lies there near before it is needed.
DECL void near_(const void* p) {
	asm volatile(\"prefetch.global.L1 [%0];\" : : \"l\"(p));
}
/// Does so with up to `N` words, if there are `n`: each of `T` threads takes eight
/// at a time. In place of what lies past the end it takes the last eight, also
/// where all does and `n` is below 0.
template <int N, int T>
DECL void fetch(const void* from, int n, int tid) {
	FULL for (int i = 8 * tid; i < N + 8 * tid; i += 8 * T)
		near_((const uint*)from + (i < n - 8 ? i : n - 8));
}
DECL void put2(float* p, float a, float b) { Two v; v.v[0] = a; v.v[1] = b; *(Two*)p = v; }
DECL void pair2(uint* p, uint a, uint b) { Pair v; v.v[0] = a; v.v[1] = b; *(Pair*)p = v; }

/// A thread's place. What it has of a result goes to where the threads that
/// want it as a right factor find it, from `right` and 8 after it on, or as a
/// left one, from `left` on.
struct Lane { int wave, own, g, l, right, left; };
DECL Lane lane_(int tid) {
	Lane t;
	t.wave = tid / 32;
	t.own = tid % 32;
	t.g = t.own / 4;
	t.l = t.own % 4;
	t.right = 16 * t.l + 2 * (t.g % 4) + t.g / 4;
	t.left = 16 * t.l + 4 * (t.g % 4) + t.g / 4 * 2;
	return t;
}
template <int A, int B>
DECL void clear(float (&g)[A][B]) { FULL EACH(i, A) FULL EACH(j, B) g[i][j] = 0.0f; }
template <int A, int B, int C>
DECL void clear(float (&g)[A][B][C]) { FULL EACH(i, A) clear(g[i]); }
template <int A, int B, int C, int E>
DECL void clear(float (&g)[A][B][C][E]) { FULL EACH(i, A) clear(g[i]); }
";

/// What the steps are made of.
const STEP: &str = "
/// What of a row's record has a thread's places in 32 columns, two to a word: in
/// columns `2 * l` and one on of each block of 8. After the last block comes
/// what the row is to say, for each `l`.
DECL Words record(const int* from, int q, int l) {
	int left = DN + 1 - 4 * q;
	if (left > 2) return once(from + 16 * q + 4 * l);
	Words r;
	if (left == 2) {
		Pair p = LDP(from + 16 * q + 2 * l);
		r.v[0] = p.v[0];
		r.v[1] = p.v[1];
	} else r.v[0] = uint(from[16 * q + l]);
	return r;
}

/// Weights from 16 inputs to `N` blocks of 8 outputs, as a wave's products take
/// them.
template <int N> struct Side { Words v[(N + 1) / 2]; };
template <int N>
DECL Side<N> weights(const uint* w, int own) {
	Side<N> s;
	FULL EACH(n, (N + 1) / 2) {
		const uint* at = w + 128 * n + 4 * own;
		if (2 * n + 1 < N) s.v[n] = LDW(at);
		else {
			Pair p = LDP(at);
			s.v[n].v[0] = p.v[0];
			s.v[n].v[1] = p.v[1];
		}
	}
	return s;
}
/// The biases of such outputs, as what a product is added to: once for each of a
/// thread's two rows.
template <int N> struct Start { Four v[N]; };
template <int N>
DECL Start<N> biases(const uint* w, int l) {
	Start<N> s;
	FULL EACH(n, N) s.v[n] = LD4(w + 16 * n + 4 * l);
	return s;
}

/// Something of all its words, so that it is not known before they are there.
template <int N>
DECL uint any(const Side<N>& s) {
	uint r = 0;
	FULL EACH(n, (N + 1) / 2) r |= s.v[n].v[0];
	return r;
}
template <int N>
DECL uint any(const Start<N>& s) {
	uint r = 0;
	FULL EACH(n, N) r |= ubits(s.v[n].v[0]);
	return r;
}

/// Where the sums of a wave's rows start: at the biases.
template <int N>
DECL void begin(const Start<N>& b, float (&z)[TALL][N][4]) {
	FULL EACH(r, TALL) FULL EACH(n, N) FULL EACH(i, 4) z[r][n][i] = b.v[n].v[i];
}

/// Adds the products of a wave's rows, of the 16 numbers of block `k`, and
/// weights to `N` blocks of 8.
template <int K, int N>
DECL void ahead(const uint (&x)[TALL][K][2], int k, const Side<N>& b, float (&z)[TALL][N][4]) {
	FULL for (int n = 0; n < N; n += 2) FULL EACH(r, TALL) {
		const uint (&a)[2] = x[r][2 * k], (&c)[2] = x[r][2 * k + 1];
		const Words& w = b.v[n / 2];
		mma16(z[r][n], a[0], a[1], c[0], c[1], w.v[0], w.v[1]);
		if (n + 1 < N) mma16(z[r][n + 1], a[0], a[1], c[0], c[1], w.v[2], w.v[3]);
	}
}

/// SiLU of a wave's sums, whose halves `z` has, also for the other waves at `to`,
/// and twice its slopes. Of half a sum, `x`, it makes `x + x * tanh(x)`.
template <int N>
DECL void bend_(const Lane& t, const float (&z)[TALL][N][4], uint (&y)[TALL][N][2], uint (&d)[TALL][N][2], uint* to) {
	FULL EACH(r, TALL) FULL EACH(n, N) {
		FULL EACH(h, 2) {
			float x0 = z[r][n][2 * h], x1 = z[r][n][2 * h + 1], t0 = tanh_(x0), t1 = tanh_(x1);
			y[r][n][h] = least2(half2(fma(x0, t0, x0), fma(x1, t1, x1)));
			if (LEARNS) d[r][n][h] = rise2(half2(t0, t1), y[r][n][h]);
		}
		if (LEARNS) {
			uint* p = to + (r * N + n) * 64 + t.right;
			p[0] = low2(y[r][n][0], y[r][n][1]);
			p[8] = high2(y[r][n][0], y[r][n][1]);
		}
	}
}

/// Makes slopes of the loss by a layer's sums of those by what it puts out.
template <int N>
DECL void slope_(const float (&z)[TALL][N][4], uint (&d)[TALL][N][2]) {
	FULL EACH(r, TALL) FULL EACH(n, N) FULL EACH(h, 2)
		d[r][n][h] = times2(half2(z[r][n][2 * h], z[r][n][2 * h + 1]), d[r][n][h]);
}

/// Shows the other waves the slopes of `M` blocks of 16 sums.
template <int M>
DECL void show(const Lane& t, const uint (&d)[TALL][2 * M][2], uint* to) {
	FULL EACH(r, TALL) FULL EACH(n, 2 * M)
		pair2(to + (r * M + n / 2) * 128 + n % 2 * 64 + t.left, low2(d[r][n][0], d[r][n][1]), high2(d[r][n][0], d[r][n][1]));
}

/// The part of a layer's gradient that is this wave's, over all rows of the
/// group. Of `M` blocks of 16 outputs it takes `CM`, which `WN` waves share, and
/// for these `CN` of the `N` blocks of 8 inputs. One of them, number `ONE`, also
/// adds up the slopes.
template <int M, int N, int WN, int CM, int CN, int ONE>
DECL void gather(const Lane& t, const uint* s, const uint* x, float* to, float* bias) {
	int way = t.wave % WN, n0 = way * CN;
	FULL EACH(i, CM) {
		int m = t.wave / WN * CM + i;
		if (m >= M) break;
		Words a[DEEP];
		FULL EACH(r, DEEP) a[r] = LDW(s + (r * M + m) * 128 + 4 * t.own);
		float g[CN][4], sum[2][4];
		clear(g);
		FULL EACH(r, DEEP) FULL EACH(j, CN) {
			if (CN * WN > N && n0 + j >= N) break;
			Pair b = LDP(x + (r * N + n0 + j) * 64 + 2 * t.own);
			mma16(g[j], a[r].v[0], a[r].v[1], a[r].v[2], a[r].v[3], b.v[0], b.v[1]);
		}
		FULL EACH(j, CN) {
			int n = n0 + j;
			if (CN * WN > N && n >= N) break;
			Four v;
			FULL EACH(q, 4) v.v[q] = g[j][q];
			*(Four*)(to + (n / 2 * M + m) * 256 + n % 2 * 128 + 4 * t.own) = v;
		}
		if (way != ONE) continue;
		clear(sum);
		FULL EACH(r, DEEP) mma16(sum[r % 2], a[r].v[0], a[r].v[1], a[r].v[2], a[r].v[3], ONES, ONES);
		if (t.l == 0) put2(bias + 16 * m + 4 * (t.g % 4) + t.g / 4 * 2, sum[0][0] + sum[1][0], sum[0][2] + sum[1][2]);
	}
}
";

/// What columns that bend add. Bending a column is worth, for each of its
/// pieces, how much of the piece lies below the row's place times a number.
const BENDS: &str = "
/// How much of pieces lies below the first or the second of two places.
DECL uint below_first(uint p, uint from) {
	uint r;
	asm(\"{ .reg .b16 a, b; .reg .b32 c; mov.b32 {a, b}, %1; mov.b32 c, {a, a}; add.rn.sat.f16x2 %0, c, %2; }\"
		: \"=r\"(r) : \"r\"(p), \"r\"(from));
	return r;
}
DECL uint below_second(uint p, uint from) {
	uint r;
	asm(\"{ .reg .b16 a, b; .reg .b32 c; mov.b32 {a, b}, %1; mov.b32 c, {b, b}; add.rn.sat.f16x2 %0, c, %2; }\"
		: \"=r\"(r) : \"r\"(p), \"r\"(from));
	return r;
}

/// Adds what the places of a wave's rows in the next columns from `c` on are
/// worth. The first columns may be fewer: `c` is then below 0. Those that learn
/// have places in 16 bits, which are off by up to a 500th of a piece. Those that
/// tell what networks say have all bits.
template <int N>
DECL void bends(const Lane& t, int c, const uint* places, const Side<N> (&b)[AHEAD], float (&z)[TALL][N][4]) {
	float l = float(2 * t.l);
	uint from = half2(8.0f - l, 7.0f - l), past = half2(-l, -1.0f - l);
	FULL EACH(i, AHEAD) if (c + i >= 0) FULL EACH(r, TALL) {
		int at = r * BEND + c + i;
		uint a[4];
		if (LEARNS) {
			uint p = places[at * 8 + 2 * (t.g % 4) + t.g / 4];
			a[0] = below_first(p, from);
			a[1] = below_second(p, from);
			a[2] = below_first(p, past);
			a[3] = below_second(p, past);
		} else FULL EACH(h, 4) {
			float v = fbits(places[at * 16 + h % 2 * 8 + t.g]) - l - float(h / 2 * 8);
			a[h] = half2(fminf(fmaxf(v, 0.0f), 1.0f), fminf(fmaxf(v - 1.0f, 0.0f), 1.0f));
		}
		FULL EACH(n, N / 2) {
			mma16(z[r][2 * n], a[0], a[1], a[2], a[3], b[i].v[n].v[0], b[i].v[n].v[1]);
			mma16(z[r][2 * n + 1], a[0], a[1], a[2], a[3], b[i].v[n].v[2], b[i].v[n].v[3]);
		}
	}
}

/// The sums of the slopes by what the first layer adds up, each times how much
/// of a piece lies below its row's place, for this wave's columns.
template <int M>
DECL void knots(const Lane& t, const uint* places, const uint* s, float* to) {
	float g = float(t.g);
	uint from = half2(8.0f - g, 8.0f - g), past = half2(-g, -g);
	for (int c = t.wave; c < BEND; c += WAVES) {
		float k[M][2][4];
		clear(k);
		FULL EACH(r, DEEP) {
			Pair p = LDP(places + (r * BEND + c) * 8 + 2 * t.l);
			uint b0 = share2(p.v[0], from), b1 = share2(p.v[1], from), b2 = share2(p.v[0], past), b3 = share2(p.v[1], past);
			FULL EACH(m, M) {
				Words a = LDW(s + (r * M + m) * 128 + 4 * t.own);
				mma16(k[m][0], a.v[0], a.v[1], a.v[2], a.v[3], b0, b1);
				mma16(k[m][1], a.v[0], a.v[1], a.v[2], a.v[3], b2, b3);
			}
		}
		FULL EACH(m, M) FULL EACH(h, 2) {
			Four v;
			FULL EACH(q, 4) v.v[q] = k[m][h][q];
			*(Four*)(to + (c * M + m) * 256 + h * 128 + 4 * t.own) = v;
		}
	}
}
";

/// Where a kernel starts, and its rows: what each is to say, and its places in
/// the columns. Rows that there are not are like the first.
///
/// Buffers of steps: the gradient's parts, the sums of slopes by pieces; rows,
/// the rows told, lines, weights, what bending is worth, and what of it is so
/// everywhere. Tests write the rows' losses instead, and what the networks say
/// of them.
const ENTER: &str = "
	Lane t = lane_(int(tid));
	int net = int(bid) / @parts, part = int(bid) % @parts, block = t.wave * TALL;
	bool bent = net < @bent;
	const uint* w = (const uint*)i3 + net * NOW;
	int first = (part * DEEP + block) * 16 + t.g;
	const int* from[TALL][2];
	bool live[TALL][2];
	FULL EACH(r, TALL) FULL EACH(h, 2) {
		int row = first + 16 * r + 8 * h;
		live[r][h] = row < @rows;
		from[r][h] = i0 + ROW * STRIDE;
	}
#if BEND > 0
	// Before the first `fetch`, past which the compiler moves no load. It would
	// ask for this after the rows.
	Side<N0> fixed;
	if (bent) {
		const uint* all = (const uint*)i5 + net * (8 * N0) + 4 * t.l;
		FULL EACH(n, N0 / 2) fixed.v[n] = LDW(all + 16 * n);
	}
#endif
	const float* lines = i2 + (bent ? 0 : LINES);
	fetch<1024 * WIDE, 32 * WAVES>(lines, 32 * D, int(tid));
	int goal[TALL][2];
	Words next[TALL][2];
	FULL EACH(r, TALL) FULL EACH(h, 2) {
		next[r][h] = record(from[r][h], 0, t.l);
		if (DN % 4 == 0) goal[r][h] = from[r][h][4 * DN + t.l];
	}
	// Zero, which only the GPU knows. A wave has six marks for what it waits for,
	// and one that stands for two things makes it wait for both. So it asks for
	// more once the last it asked for is there: `any(it) & none` in an address.
	const uint none = uint(@parts) >> 31;
	Start<N0> start = biases<N0>(w, t.l);
	Side<N0> side[WIDE];
	FULL EACH(k, WIDE) side[k] = weights<N0>(w + AHEAD0 + k * (N0 * 64), t.own);
	SOON
#if BEND > 0
	const uint* table = (const uint*)i4 + net * (BEND * N0 * 64);
	Side<N0> worth[AHEAD];
	if (bent) {
		fetch<(AHEAD + FEW) * N0 * 64, 32 * WAVES>(table, BEND * N0 * 64, int(tid));
	}
#endif
	float z0[TALL][N0][4];
";

/// Brings the columns in, by lines through their knots: `WIDE` blocks of 16 at a
/// time, straight on to the first layer's sums.
const COLUMNS: &str = "
	ROUNDS EACH(q, CHUNKS) {
		uint both[TALL][2 * WIDE][2], x[TALL][2 * WIDE][2];
		FULL EACH(r, TALL) FULL EACH(h, 2) {
			FULL EACH(n, 2 * WIDE) both[r][n][h] = (2 * WIDE * q + n) * 8 + 2 * t.l < D ? next[r][h].v[n] : 0u;
			if (q == DN / 4) goal[r][h] = int(next[r][h].v[DN % 4]);
			if (q + 1 < CHUNKS) next[r][h] = record(from[r][h], q + 1, t.l);
		}
		fetch<512 * WIDE, 32 * WAVES>(lines + (q + 2) * (512 * WIDE), 32 * D - (q + 2) * (512 * WIDE), int(tid));
		FULL EACH(r, TALL) FULL EACH(n, 2 * WIDE) {
			int c = (2 * WIDE * q + n) * 8 + 2 * t.l;
			float v[2][2];
			FULL EACH(h, 2) FULL EACH(i, 2) {
				v[h][i] = 0.0f;
				if (c + i >= D) continue;
				uint at = i == 0 ? both[r][n][h] & 0xffffu : both[r][n][h] >> 16;
				Two line = LD2((const char*)lines + (128u * uint(c + i) + (at >> 12) * 8u));
				v[h][i] = fma(float(int(at & 4095u)), line.v[1], line.v[0]);
			}
			FULL EACH(h, 2) x[r][n][h] = half2(v[h][0], v[h][1]);
			if (LEARNS && c - 2 * t.l < D) {
				uint* shown = room + ((block + r) * DN + 2 * WIDE * q + n) * 64 + t.right;
				shown[0] = half2(v[0][0], v[1][0]);
				shown[8] = half2(v[0][1], v[1][1]);
			}
		}
#if BEND > 0
		if (bent && q + 1 == CHUNKS) FULL EACH(i, FEW)
			worth[AHEAD - FEW + i] = weights<N0>(table + i * (N0 * 64), t.own);
		if (bent) FULL EACH(r, TALL) FULL EACH(n, 2 * WIDE) FULL EACH(i, 2) {
			int c = (2 * WIDE * q + n) * 8 + 2 * t.l + i;
			if (c - 2 * t.l - i >= BEND) break;
			if (c >= BEND) continue;
			int at = (block + r) * BEND + c;
			float place[2];
			FULL EACH(h, 2) place[h] = fma(float(int(i == 0 ? both[r][n][h] & 0xffffu : both[r][n][h] >> 16)), 1.0f / STEPS, LEARNS ? -8.0f : 0.0f);
			if (LEARNS) places[at * 8 + 2 * (t.g % 4) + t.g / 4] = half2(place[0], place[1]);
			else FULL EACH(h, 2) places[at * 16 + h * 8 + t.g] = ubits(place[h]);
		}
#endif
		Side<N0> now[WIDE];
		FULL EACH(k, WIDE) now[k] = side[k];
		if (q + 1 < CHUNKS) FULL EACH(k, WIDE)
			side[k] = weights<N0>(w + AHEAD0 + ((q + 1) * WIDE + k) * (N0 * 64), t.own);
		else if (BEND == 0 || !bent) {
			const uint* v = w;
			ASK
		}
		if (q == 0) {
#if BEND > 0
			if (bent) FULL EACH(n, N0) FULL EACH(i, 4)
				start.v[n].v[i] += float(int(fixed.v[n / 2].v[n % 2 * 2 + i % 2])) * (1.0f / WHOLE);
#endif
			begin(start, z0);
		}
		FULL EACH(k, WIDE) ahead(x, k, now[k], z0);
	}
";

/// Adds what bending the columns is worth to the first layer's sums. By twos,
/// what one round asks for need not be moved to where the next wants it. The
/// places are what other threads of the wave put down.
const BENDING: &str = "
	if (bent) {
		__syncwarp();
		const uint* own = places + block * BEND * (LEARNS ? 8 : 16);
		_Pragma(\"unroll 2\") for (int c = FEW - AHEAD; c < BEND - AHEAD; c += AHEAD) {
			Side<N0> now[AHEAD];
			uint seen = 0;
			FULL EACH(i, AHEAD) if (c + i >= 0) {
				now[i] = worth[i];
				seen |= any(now[i]);
			}
			int after = c + AHEAD, later = after + AHEAD;
			FULL EACH(i, AHEAD)
				worth[i] = weights<N0>(table + (seen & none) + (after + i) * (N0 * 64), t.own);
			fetch<AHEAD * N0 * 64, 32 * WAVES>(table + later * (N0 * 64), (BEND - later) * (N0 * 64), int(tid));
			bends<N0>(t, c, own, now, z0);
		}
		uint seen = 0;
		FULL EACH(i, AHEAD) if (BEND - AHEAD + i >= 0) seen |= any(worth[i]);
		const uint* v = w + (seen & none);
		ASK
		bends<N0>(t, BEND - AHEAD, own, worth, z0);
	}
";

/// The slopes of the loss by the last layer's sums, whose halves `z` has, each
/// times `@lift`.
const BLAME: &str = "
	uint e[TALL][2 * OM][2];
	FULL EACH(r, TALL) FULL EACH(h, 2) {
		float v[2 * OM][2];
		FULL EACH(n, 2 * OM) FULL EACH(i, 2) v[n][i] = n < ON ? 2.0f * z[r][n < ON ? n : 0][2 * h + i] : 0.0f;
#if KIND == 0
		v[0][0] = 2.0f * (v[0][0] - fbits(goal[r][h]));
#elif KIND == 1
		v[0][0] = exp(v[0][0]) - fbits(goal[r][h]);
#else
		SHARES
		FULL EACH(n, ON) FULL EACH(i, 2) v[n][i] = v[n][i] / all - (8 * n + 2 * t.l + i == goal[r][h] ? 1.0f : 0.0f);
#endif
		FULL EACH(n, 2 * OM) {
			FULL EACH(i, 2) v[n][i] = live[r][h] && 8 * n + 2 * t.l + i < O ? fmaxf(fminf(v[n][i] * fbits(@lift), 65504.0f), -65504.0f) : 0.0f;
			e[r][n][h] = half2(v[n][0], v[n][1]);
		}
	}
";

/// Makes the last sums of a row, `v`, about how likely each class is as a share
/// of `all`. The four threads that have the row's sums tell one another.
const SHARES: &str = "float top = -1e30f, all = 0.0f;
		FULL EACH(n, ON) FULL EACH(i, 2) if (8 * n + 2 * t.l + i < O) top = fmaxf(top, v[n][i]);
		FULL EACH(k, 2) top = fmaxf(top, __shfl_xor_sync(~0u, top, 1u << k));
		FULL EACH(n, ON) FULL EACH(i, 2) {
			v[n][i] = 8 * n + 2 * t.l + i < O ? exp(v[n][i] - top) : 0.0f;
			all += v[n][i];
		}
		FULL EACH(k, 2) all += __shfl_xor_sync(~0u, all, 1u << k);";

/// The loss of each row, and what the network says of it: the number, or how
/// likely it finds the row's class.
const LOSS: &str = "
	FULL EACH(r, TALL) FULL EACH(h, 2) {
		float v[ON][2], loss, said;
		FULL EACH(n, ON) FULL EACH(i, 2) v[n][i] = 2.0f * z[r][n][2 * h + i];
#if KIND == 0
		said = v[0][0];
		loss = (said - fbits(goal[r][h])) * (said - fbits(goal[r][h]));
#elif KIND == 1
		said = exp(v[0][0]);
		loss = said - fbits(goal[r][h]) * v[0][0];
#else
		float right = 0.0f;
		FULL EACH(n, ON) FULL EACH(i, 2) if (8 * n + 2 * t.l + i == goal[r][h]) right = v[n][i];
		FULL EACH(k, 2) right += __shfl_xor_sync(~0u, right, 1u << k);
		SHARES
		loss = log(all) - (right - top);
		said = exp(right - top) / all;
#endif
		if (t.l == 0 && live[r][h]) {
			int at = net * @rows + first + 16 * r + 8 * h;
			o0[at] = loss;
			o1[at] = said;
		}
	}
";

/// What a group shares, in words for each block of 16 rows: from where on what
/// it adds the gradient up from lies.
pub(super) struct Room {
    /// All of it.
    pub words: usize,
    places: usize,
    /// What each layer but the last puts out, and the slopes by the last sums.
    outs: Vec<usize>,
    last: usize,
    /// Layers whose gradients are added up at the same time, and where the
    /// slopes by their sums lie then: where what is no longer needed lay.
    turns: Vec<Vec<(usize, usize)>>,
}

impl Room {
    pub fn new(columns: usize, bend: usize, hidden: &[usize], answers: usize) -> Self {
        let mut words = columns.div_ceil(8) * 64;
        let mut take = |n: usize| {
            words += n;
            words - n
        };
        let places = take(8 * bend);
        let outs: Vec<usize> = hidden.iter().map(|h| take(8 * h)).collect();
        let last = take(answers.div_ceil(16) * 128);
        // What is free, by where it starts, after the last layer's turn.
        let mut free = vec![(last, answers.div_ceil(16) * 128)];
        let mut turns = Vec::new();
        let mut left = hidden.len();
        while left > 0 {
            free.push((outs[left - 1], 8 * hidden[left - 1]));
            free.sort_unstable();
            free.dedup_by(|b, a| {
                let next = a.0 + a.1 == b.0;
                a.1 += if next { b.1 } else { 0 };
                next
            });
            let mut turn = Vec::new();
            while let Some(l) = left.checked_sub(1) {
                let need = 8 * hidden[l];
                let Some(at) = free.iter_mut().find(|f| f.1 >= need) else {
                    break;
                };
                turn.push((l, at.0));
                *at = (at.0 + need, at.1 - need);
                left = l;
            }
            // It needs what the layer before each put out.
            free.extend(turn.iter().map(|&(l, at)| (at, 8 * hidden[l])));
            let before = turn.iter().filter(|&&(l, _)| l > left);
            free.extend(before.map(|&(l, _)| (outs[l - 1], 8 * hidden[l - 1])));
            free.retain(|f| f.1 > 0);
            free.sort_unstable();
            turns.push(turn);
        }
        Self {
            words,
            places,
            outs,
            last,
            turns,
        }
    }
}

/// How a layer's gradient is shared out among waves: the waves that take blocks
/// of inputs for the same outputs, the blocks of outputs and of inputs of one,
/// and which of those waves also adds up the slopes.
fn share(waves: usize, deep: usize, outputs: usize, inputs: usize, layer: usize) -> [usize; 4] {
    let mut best = ([1, outputs, inputs, 0], usize::MAX);
    for ways in (1..=waves).filter(|&n| waves.is_multiple_of(n)) {
        let (cm, cn) = (outputs.div_ceil(waves / ways), inputs.div_ceil(ways));
        // The last has less to do where they do not come out even.
        let rest = inputs.saturating_sub(cn * (ways - 1));
        let (one, most) = match rest < cn {
            true => (ways - 1, cn.max(rest + 1)),
            false => (layer % ways, cn + 1),
        };
        // About the clocks that products and loads take.
        let cost = deep * cm * (16 * most + 4 + 2 * cn);
        if cost < best.1 {
            best = ([ways, cm, cn, one], cost);
        }
    }
    best.0
}

/// What the kernels of networks of one shape are told.
pub(super) fn consts(s: &Sizes) -> String {
    let first = s.hidden[0] / 8;
    // Columns that bend whose worth a round of products takes.
    let ahead = (20 / first).max(1);
    // Rounds that are written out need not move what is kept from one to the
    // next; but many would make a long kernel.
    let rounds = match s.chunks {
        0..=8 => "",
        _ => " 2",
    };
    format!(
        "#define WAVES {}\n#define TALL {}\n#define DEEP {}\n#define D {}\n#define DN {}\n\
         #define WIDE {}\n#define CHUNKS {}\n#define LINES {}\n#define BEND {}\n\
         #define N0 {first}\n#define AHEAD {ahead}\n#define O {}\n\
         #define ON {}\n#define OM {}\n#define STRIDE {}\n#define SIZE {}\n#define KIND {}\n\
         #define FEW {}\n#define NOW {}\n#define AHEAD0 {}\n\
         #define ROUNDS _Pragma(\"unroll{rounds}\")\n",
        s.waves,
        s.tall,
        s.waves * s.tall,
        s.columns,
        s.columns.div_ceil(8),
        s.wide,
        s.chunks,
        s.columns * super::shape::LINE,
        s.bend,
        s.answers,
        s.answers.div_ceil(8),
        s.answers.div_ceil(16),
        s.stride,
        s.size,
        s.kind,
        s.bend.wrapping_sub(1) % ahead + 1,
        s.now,
        s.ahead[0],
    )
}

/// What the kernels of networks of one shape are written with.
pub(super) fn helps(s: &Sizes) -> Vec<&'static str> {
    let mut all = vec![STEP];
    if s.bend > 0 {
        all.push(BENDS);
    }
    all
}

/// Weights from 16 inputs to `n` blocks of 8 outputs, or these outputs' biases,
/// from place `at` on among the words that steps have of a network.
struct Need {
    biases: bool,
    at: usize,
    n: usize,
}

/// What the products after the first layer's take, in their order. A thread asks
/// for some of it at a time, when it begins with what it asked for last.
struct Needs {
    all: Vec<Need>,
    batches: Vec<Range<usize>>,
    used: usize,
    waves: usize,
}

impl Needs {
    fn new(s: &Sizes, test: bool) -> Self {
        // The numbers that a thread asks for at a time. Wide layers leave its
        // registers less room.
        let most = match s.hidden.iter().all(|&h| h <= 48) {
            true => 48,
            false => 32,
        };
        let mut all = Vec::new();
        let mut add = |biases: Option<usize>, at: usize, inputs: usize, outputs: usize| {
            let n = outputs.div_ceil(8);
            all.extend(biases.map(|at| Need {
                biases: true,
                at,
                n,
            }));
            all.extend((0..inputs.div_ceil(16)).map(|k| Need {
                biases: false,
                at: at + k * n.div_ceil(2) * 128,
                n,
            }));
        };
        let layers: Vec<_> = s.layers().enumerate().skip(1).collect();
        for &(l, (inputs, out)) in &layers {
            add(Some(s.start[l]), s.ahead[l], inputs, out);
        }
        // Then those for the way back.
        for &(l, (inputs, out)) in layers.iter().rev().filter(|_| !test) {
            add(None, s.back[l], out, inputs);
        }
        let (mut batches, mut held) = (Vec::<Range<usize>>::new(), 0);
        for (i, need) in all.iter().enumerate() {
            let own = if need.biases { 2 * need.n } else { need.n }.next_multiple_of(2) * 2;
            held += own;
            match batches.last_mut() {
                Some(last) if held <= most => last.end = i + 1,
                _ => {
                    batches.push(i..i + 1);
                    held = own;
                }
            }
        }
        Self {
            all,
            batches,
            used: 0,
            waves: s.waves,
        }
    }

    /// Those of batch `b` with their numbers.
    fn batch(&self, b: usize) -> impl Iterator<Item = (usize, &Need)> {
        let own = self.batches.get(b).cloned().unwrap_or_default();
        self.all.iter().enumerate().skip(own.start).take(own.len())
    }

    /// Names for batch `b`.
    fn names(&self, b: usize) -> String {
        let own = self.batch(b);
        own.map(|(i, v)| match v.biases {
            true => format!("Start<{}> s{i}; ", v.n),
            false => format!("Side<{}> s{i}; ", v.n),
        })
        .collect()
    }

    /// Brings batch `b` near.
    fn near(&self, b: usize) -> String {
        let mut own = self.batch(b).map(|(_, v)| {
            let words = v.n.div_ceil(2) * if v.biases { 32 } else { 128 };
            (v.at, v.at + words)
        });
        let Some((from, first)) = own.next() else {
            return String::new();
        };
        let n = own.last().map_or(first, |v| v.1) - from;
        format!(
            "fetch<{n}, {}>(w + {from}, {n}, int(tid));",
            32 * self.waves
        )
    }

    /// Asks for batch `b` at `v`, and brings the next near.
    fn ask(&self, b: usize) -> String {
        let own = self.batch(b).map(|(i, v)| match v.biases {
            true => format!("s{i} = biases<{}>(v + {}, t.l); ", v.n, v.at),
            false => format!("s{i} = weights<{}>(v + {}, t.own); ", v.n, v.at),
        });
        own.collect::<String>() + &self.near(b + 1)
    }

    /// What to call the next that is used. Before its batch is, `t` asks for the
    /// one after it.
    fn next(&mut self, t: &mut String) -> String {
        let i = self.used;
        self.used += 1;
        let b = self.batches.iter().position(|b| b.start == i);
        if let Some(b) = b.filter(|b| b + 1 < self.batches.len()) {
            let seen: Vec<String> = self.batch(b).map(|(i, _)| format!("any(s{i})")).collect();
            // Writing to a string does not fail.
            let _ = writeln!(
                t,
                "\t{}\n\t{{\n\t\tconst uint* v = w + (({}) & none);\n\t\t{}\n\t}}",
                self.names(b + 1),
                seen.join(" | "),
                self.ask(b + 1)
            );
        }
        format!("s{i}")
    }
}

/// The body of the kernel that takes networks through a step, or of that which
/// tells how much they lose.
pub(super) fn body(s: &Sizes, test: bool) -> String {
    let room = Room::new(s.columns, s.bend, &s.hidden, s.answers);
    let deep = s.waves * s.tall;
    let last = s.hidden.len();
    // Blocks of 16 inputs and of 8 outputs of each layer.
    let sides: Vec<(usize, usize)> = (s.layers())
        .map(|(p, h)| (p.div_ceil(16), h.div_ceil(8)))
        .collect();
    let mut t = format!(
        "\n\tSHARED __align__(16) uint room[{}];\n\tuint* places = room + {};\n",
        if test { 16 * s.bend.max(1) } else { room.words } * deep,
        if test { 0 } else { room.places * deep },
    );
    let row = if test {
        "(@first + (live[r][h] ? row : 0))"
    } else {
        "i1[@first + net * @each + (live[r][h] ? row : 0)]"
    };
    let mut needs = Needs::new(s, test);
    t += &ENTER
        .replace("ROW", row)
        .replace("SOON", &(needs.names(0) + &needs.near(0)));
    // Writing to a string does not fail.
    for (l, &(k, n)) in sides.iter().enumerate() {
        if l == 0 {
            t += &COLUMNS.replace("ASK", &needs.ask(0));
            if s.bend > 0 {
                t += &BENDING.replace("ASK", &needs.ask(0));
            }
        } else {
            let start = needs.next(&mut t);
            let _ = writeln!(t, "\tfloat z{l}[TALL][{n}][4];\n\tbegin({start}, z{l});");
            for k in 0..k {
                let side = needs.next(&mut t);
                let _ = writeln!(t, "\tahead(y{}, {k}, {side}, z{l});", l - 1);
            }
        }
        if l < last {
            let _ = writeln!(
                t,
                "\tuint y{l}[TALL][{n}][2], d{l}[TALL][{n}][2];\n\
                 \tbend_(t, z{l}, y{l}, d{l}, room + {} + block * {});",
                if test { 0 } else { room.outs[l] * deep },
                n * 64
            );
        }
    }
    let answer = |text: &str| {
        text.replace("SHARES", SHARES)
            .replace("z[", &format!("z{last}["))
    };
    if test {
        return t + &answer(LOSS);
    }
    t += &answer(BLAME);
    // Back, from the slopes of a layer's sums to those of the layer before.
    for l in (1..=last).rev() {
        let (n, k) = (s.hidden[l - 1] / 8, sides[l].1.div_ceil(2));
        let from = if l == last {
            "e".into()
        } else {
            format!("d{l}")
        };
        let _ = writeln!(t, "\tfloat b{l}[TALL][{n}][4];\n\tclear(b{l});");
        for k in 0..k {
            let side = needs.next(&mut t);
            let _ = writeln!(t, "\tahead({from}, {k}, {side}, b{l});");
        }
        let _ = writeln!(t, "\tslope_(b{l}, d{});", l - 1);
    }
    let show = |t: &mut String, name: &str, at: usize, m: usize| {
        let _ = writeln!(
            t,
            "\tshow<{m}>(t, {name}, room + {} + block * {});",
            at * deep,
            m * 128
        );
    };
    let gather = |t: &mut String, l: usize, at: usize| {
        let (m, n) = (sides[l].1.div_ceil(2), s.inputs(l).div_ceil(8));
        let [ways, cm, cn, one] = share(s.waves, deep, m, n, l);
        let from = if l == 0 { 0 } else { room.outs[l - 1] };
        let _ = writeln!(
            t,
            "\tgather<{m}, {n}, {ways}, {cm}, {cn}, {one}>(t, room + {}, room + {}, to + {}, to + {});",
            at * deep,
            from * deep,
            s.at[l],
            s.bias[l]
        );
    };
    t += "\tfloat* to = o0 + bid * uint(SIZE);\n";
    show(&mut t, "e", room.last, s.answers.div_ceil(16));
    t += "\tSYNC;\n";
    gather(&mut t, last, room.last);
    for turn in &room.turns {
        t += "\tSYNC;\n";
        for &(l, at) in turn {
            show(&mut t, &format!("d{l}"), at, s.hidden[l] / 16);
        }
        t += "\tSYNC;\n";
        for &(l, at) in turn {
            gather(&mut t, l, at);
            if l == 0 && s.bend > 0 {
                let _ = writeln!(
                    t,
                    "\tif (bent) knots<N0 / 2>(t, places, room + {}, o1 + bid * uint(BEND * N0 * 128));",
                    at * deep
                );
            }
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    /// While layers add up their gradients, what they need and what those after
    /// them will lies in places of its own, and so do the slopes.
    #[test]
    fn what_a_group_shares_has_room() {
        let shapes: [&[usize]; 6] = [
            &[32],
            &[32, 32, 32, 32],
            &[64, 32, 48],
            &[32, 64, 64],
            &[48, 64, 32, 32, 64],
            &[64, 64, 64, 64],
        ];
        for hidden in shapes {
            for (columns, bend, answers) in [(1, 1, 1), (20, 20, 1), (40, 0, 17), (100, 30, 64)] {
                let r = Room::new(columns, bend, hidden, answers);
                let mut left = hidden.len();
                for turn in &r.turns {
                    let mut used = vec![(0, r.places + 8 * bend)];
                    used.extend((0..left - 1).map(|l| (r.outs[l], 8 * hidden[l])));
                    for &(l, at) in turn {
                        assert_eq!(l + 1, left, "{hidden:?}");
                        used.push((at, 8 * hidden[l]));
                        left = l;
                    }
                    used.sort_unstable();
                    used.push((r.words, 0));
                    for two in used.windows(2) {
                        assert!(two[0].0 + two[0].1 <= two[1].0, "{hidden:?}: {used:?}");
                    }
                }
                assert_eq!(left, 0, "{hidden:?}");
            }
        }
    }

    /// Every block of a layer's gradient is one wave's, and so are the slopes of
    /// every block of outputs.
    #[test]
    fn waves_share_all_blocks() {
        for waves in [1, 2, 4] {
            for (outputs, inputs) in [(1, 1), (1, 8), (2, 3), (2, 4), (3, 5), (4, 6), (4, 40)] {
                for layer in 0..3 {
                    let [ways, cm, cn, one] = share(waves, 2 * waves, outputs, inputs, layer);
                    let mut blocks = vec![0; outputs * inputs];
                    let mut slopes = vec![0; outputs];
                    for wave in 0..waves {
                        let way = wave % ways;
                        for m in (wave / ways * cm..).take(cm).filter(|&m| m < outputs) {
                            for n in (way * cn..).take(cn).filter(|&n| n < inputs) {
                                blocks[m * inputs + n] += 1;
                            }
                            slopes[m] += usize::from(way == one);
                        }
                    }
                    let all = blocks.iter().chain(&slopes).all(|&n| n == 1);
                    assert!(
                        all,
                        "{waves} waves, {outputs} by {inputs}: {blocks:?} {slopes:?}"
                    );
                }
            }
        }
    }
}

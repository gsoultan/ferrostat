//! The kernel that moves the weights, each group some of them.
//!
//! What takes time is waiting for memory, so a group first asks for all it needs
//! and then works. Weights, their moments and the parts of their gradient lie in
//! fours, which one thread moves: from inputs `2 * l` and one on to outputs
//! `2 * g` and one on, of a block of 8 inputs and 16 outputs.

use super::shape::{Sizes, THREADS};
use std::fmt::Write as _;

/// What moves weights and lays them out for the next step.
const TURN: &str = "
/// The parts of a gradient that should be on their way before the first is added.
/// The memory near has no room for all, if they are many.
#define SOON 8

/// About, to 22 bits.
DECL float over_root(float x) {
	float r;
	asm(\"rsqrt.approx.ftz.f32 %0, %1;\" : \"=f\"(r) : \"f\"(x));
	return r;
}
DECL float one_over(float x) {
	float r;
	asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(r) : \"f\"(x));
	return r;
}
/// The first and the second number of a word.
DECL float first_(uint x) {
	float r;
	asm(\"{ .reg .b16 a, b; mov.b32 {a, b}, %1; cvt.f32.f16 %0, a; }\" : \"=f\"(r) : \"r\"(x));
	return r;
}
DECL float second_(uint x) {
	float r;
	asm(\"{ .reg .b16 a, b; mov.b32 {a, b}, %1; cvt.f32.f16 %0, b; }\" : \"=f\"(r) : \"r\"(x));
	return r;
}

/// Brings `K` parts of a gradient near, from part `q` on, at `N` places. The parts
/// lie `next` apart.
template <int K, int N>
DECL void ask_(const float* from, int next, int q, int parts, const int (&at)[N]) {
	FULL EACH(k, K) {
		const float* part = from + (q + k < parts ? q + k : parts - 1) * next;
		FULL EACH(n, N) near_(part + at[n]);
	}
}
/// Adds up the parts, of which the first `SOON` are on their way.
template <int N>
DECL void sum_(const float* from, int next, int parts, const int (&at)[N], float (&to)[N][4]) {
	const int some = N > 2 ? 4 : 8;
	clear(to);
	for (int q = 0; q < parts; q += some) {
		Four v[some][N];
		FULL EACH(k, some) FULL EACH(n, N) v[k][n] = LD4(from + (q + k < parts ? q + k : q) * next + at[n]);
		if (q + SOON < parts) ask_<some>(from, next, q + SOON, parts, at);
		FULL EACH(k, some) FULL EACH(n, N) FULL EACH(j, 4) to[n][j] += q + k < parts ? v[k][n].v[j] : 0.0f;
	}
}

/// The largest of the numbers that the threads of a group have.
DECL float most_(float v, int tid, float* room) {
	FULL EACH(k, 5) v = fmaxf(v, __shfl_xor_sync(~0u, v, 1u << k));
	if (tid % 32 == 0) room[tid / 32] = v;
	__syncthreads();
	Four a = LD4(room);
	FULL EACH(k, 4) v = fmaxf(v, a.v[k]);
	return v;
}

/// What steps compute with is half of what they were told to, as SiLU of a sum
/// is told by half of it.
DECL Four half_(Four v) {
	FULL EACH(j, 4) v.v[j] *= 0.5f;
	return v;
}
/// Lays four weights out as rows on their way forward take them, and as slopes on
/// their way back do. `half` tells which 8 of the 16 inputs they are of.
DECL void ahead_(const Lane& t, int half, const float (&v)[4], uint* to) {
	to += 32 * (t.g % 4) + 4 * t.l + t.g / 4 * 2 + half;
	to[0] = half2(v[0], v[1]);
	to[16] = half2(v[2], v[3]);
}
DECL void back_(const Lane& t, int half, const float (&v)[4], uint* to) {
	to += 32 * t.l + 4 * (t.g % 4) + 2 * half + t.g / 4;
	to[0] = half2(v[0], v[2]);
	to[16] = half2(v[1], v[3]);
}

/// Adds the product of 16 rows and 16 columns to `c`.
DECL void square_(float (&c)[2][4], const Words& a, const Words& b) {
	mma16(c[0], a.v[0], a.v[2], a.v[1], a.v[3], b.v[0], b.v[1]);
	mma16(c[1], a.v[0], a.v[2], a.v[1], a.v[3], b.v[2], b.v[3]);
}
/// Keeps such a product for the next, as both its rows and its columns, and
/// leaves of its numbers what is kept.
DECL void keep_(const Lane& t, float (&c)[2][4], uint* to) {
	Words v;
	FULL EACH(i, 4) {
		float (&two)[4] = c[i % 2];
		v.v[i] = half2(two[i / 2 * 2], two[i / 2 * 2 + 1]);
		two[i / 2 * 2] = first_(v.v[i]);
		two[i / 2 * 2 + 1] = second_(v.v[i]);
	}
	*(Words*)(to + 4 * t.own) = v;
}

/// Moves the weights from 32 inputs, or as `many` as there are, to `M` blocks of
/// 16 outputs: by their momentum turned into the nearest matrix whose
/// rows are at right angles and of length 1, about, as `ml::dense::Moved` does.
/// What each of the inputs has to do with each other then stands for the
/// momentum, whose products share the group's waves: each has the columns of 8
/// inputs, or the rows of 16 and the columns of 16.
template <int M>
DECL void turn_(const Lane& t, int tid, const float* g, float* w, float* m, uint* ahead, uint* back, int side, int many,
	int parts, float by, const float* rate, float turned, float keep, uint* room) {
	uint *across = room, *gram = across + M * 256, *power = gram + 512, *from = power + 512, *to = from + M * 256;
	int row = t.wave / 2, col = t.wave % 2, at[M];
	bool on = 8 * t.wave + 2 * t.l < many;
	FULL EACH(k, M) {
		at[k] = on ? (row * M + k) * 256 + col * 128 + 4 * t.own : 0;
		near_(w + at[k]);
		near_(m + at[k]);
	}
	Four own[M];
	if (parts > 0) {
		float y[M][4], top = 0.0f, own_rate = *rate;
		ask_<SOON>(g, SIZE, 0, parts, at);
		sum_(g, SIZE, parts, at, y);
		Four v[M];
		FULL EACH(k, M) v[k] = LD4(m + at[k]);
		FULL EACH(k, M) FULL EACH(j, 4) {
			float a = on ? y[k][j] * by : 0.0f;
			v[k].v[j] = MOMENTUM * v[k].v[j] + a;
			y[k][j] = on ? a + MOMENTUM * v[k].v[j] : 0.0f;
			top = fmaxf(top, fabsf(y[k][j]));
		}
		if (on) FULL EACH(k, M) *(Four*)(m + at[k]) = v[k];
		// Numbers of 16 bits have room for those from 0 to 1.
		top = most_(top, tid, (float*)power);
		float scale = top > 1e-15f && top < 1e15f ? one_over(top) : 0.0f;
		FULL EACH(k, M) FULL EACH(j, 4) y[k][j] *= scale;
		EACH(r, 3) {
			// A wave needs all outputs of its inputs.
			FULL EACH(k, M) {
				back_(t, col, y[k], across + (k * 2 + row) * 128);
				uint* p = from + (k * 2 + row) * 128 + 4 * t.own + col;
				p[0] = half2(y[k][0], y[k][1]);
				p[2] = half2(y[k][2], y[k][3]);
			}
			__syncthreads();
			float once[2][4], twice[2][4], sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
			clear(once);
			clear(twice);
			FULL EACH(k, M)
				square_(once, LDW(across + (k * 2 + row) * 128 + 4 * t.own), LDW(across + (k * 2 + col) * 128 + 4 * t.own));
			keep_(t, once, gram + (row * 2 + col) * 128);
			__syncthreads();
			FULL EACH(k, 2) {
				Words a = LDW(gram + (row * 2 + k) * 128 + 4 * t.own);
				square_(twice, a, LDW(gram + (col * 2 + k) * 128 + 4 * t.own));
				FULL EACH(i, 4) a.v[i] &= 0x7fff7fffu;
				if (r == 0) mma16(sums, a.v[0], a.v[2], a.v[1], a.v[3], ONES, ONES);
			}
			float a = r == 0 ? A0 : r == 1 ? A1 : A2, b = r == 0 ? B0 : r == 1 ? B1 : B2, c = r == 0 ? C0 : r == 1 ? C1 : C2;
			if (r == 0) {
				float s = over_root(most_(fmaxf(sums[0], sums[2]), tid, (float*)across));
				if (scale == 0.0f) s = 0.0f;
				a *= s;
				b *= s * s * s;
				c *= s * s * s * s * s;
			}
			FULL EACH(i, 2) FULL EACH(j, 4) {
				bool same = 16 * row + t.g + j / 2 * 8 == 16 * col + 8 * i + 2 * t.l + j % 2;
				once[i][j] = c * twice[i][j] + b * once[i][j] + (same ? a : 0.0f);
			}
			keep_(t, once, power + (row * 2 + col) * 128);
			__syncthreads();
			clear(y);
			FULL EACH(k, 2) {
				Pair b = LDP(power + (row * 2 + k) * 128 + 4 * t.own + 2 * col);
				FULL EACH(i, M) {
					Words a = LDW(from + (i * 2 + k) * 128 + 4 * t.own);
					mma16(y[i], a.v[0], a.v[2], a.v[1], a.v[3], b.v[0], b.v[1]);
				}
			}
			uint* other = from;
			from = to;
			to = other;
		}
		if (!on) return;
		FULL EACH(k, M) {
			own[k] = LD4(w + at[k]);
			FULL EACH(j, 4) own[k].v[j] = own[k].v[j] * keep - turned * own_rate * y[k][j];
			*(Four*)(w + at[k]) = own[k];
		}
	} else {
		if (!on) return;
		FULL EACH(k, M) own[k] = LD4(w + at[k]);
	}
	FULL EACH(k, M) {
		Four v = half_(own[k]);
		ahead_(t, col, v.v, ahead + (row * M + k) * 128);
		if (side > 0) back_(t, col, v.v, back + (k * side + row) * 128);
	}
}

/// AdamW.
DECL float adam(float& m, float& v, float w, float g, float rate, float keep, float root) {
	m = FIRST * m + (1.0f - FIRST) * g;
	v = SECOND * v + (1.0f - SECOND) * g * g;
	return w * keep - rate * m * over_root(v * root + 1e-16f);
}
/// Moves four weights by AdamW, if there is a gradient, and returns them.
DECL Four last_(float* w, float* first, float* second, const float* g, const int (&at)[1], int parts, float by, float rate,
	float keep, float root) {
	near_(w + at[0]);
	if (parts > 0) {
		near_(first + at[0]);
		near_(second + at[0]);
		float s[1][4];
		ask_<SOON>(g, SIZE, 0, parts, at);
		sum_(g, SIZE, parts, at, s);
		Four a = LD4(w + at[0]), m = LD4(first + at[0]), v = LD4(second + at[0]);
		FULL EACH(j, 4) a.v[j] = adam(m.v[j], v.v[j], a.v[j], s[0][j] * by, rate, keep, root);
		*(Four*)(w + at[0]) = a;
		*(Four*)(first + at[0]) = m;
		*(Four*)(second + at[0]) = v;
		return a;
	}
	return LD4(w + at[0]);
}
";

/// Buffers: weights, their two moments, what steps compute with, what bending is
/// worth, what of it is so everywhere, for each network and then for each
/// column; the gradient's parts, the slopes' sums by pieces, what each layer's
/// rate is multiplied by with bends and without, pieces. Without a gradient it
/// only works out what steps compute with.
const MOVE: &str = "
	SHARED __align__(16) uint room[ROOM];
	Lane t = lane_(int(tid));
	int own = int(bid);
	float by = fbits(@by);
	BENDING
	int net = own / BLOCKS;
	if (net < @nets) {
		int block = own % BLOCKS, layer = 0, at = 0, ahead = 0, back = 0, side = 0, many = 0, wide = 0;
		LAYERS
		const float *g = i0 + net * @parts * SIZE + at, *rate = i2 + 2 * layer + (net < @bent ? 0 : 1);
		at += net * SIZE;
		uint* now = (uint*)o3 + net * NOW;
		TURNS
		return;
	}
	own -= @nets * BLOCKS;
	net = own / LASTS;
	int cell = own % LASTS * THREADS + int(tid), at[1] = {OWN + 4 * cell};
	uint* now = (uint*)o3 + net * NOW;
	// The biases, then the weights to outputs that there are.
	if (cell < (LAST - OWN) / 4) {
		int from = OWN, start = 0;
		STARTS
		from = at[0] - from;
		Four v = half_(last_(o0 + net * SIZE, o1 + net * SIZE, o2 + net * SIZE, i0 + net * @parts * SIZE, at,
			@parts, by, fbits(@rate), 1.0f, fbits(@root)));
		float* to = (float*)now + start + from / 16 * 32 + from % 16;
		FULL EACH(h, 2) FULL EACH(r, 2) put2(to + 16 * h + 2 * r, v.v[2 * h], v.v[2 * h + 1]);
		return;
	}
	cell -= (LAST - OWN) / 4;
	int in = cell / ((O + 1) / 2), out = cell % ((O + 1) / 2), half = in / 4 % 2;
	if (in >= 8 * SIDEN) return;
	t = lane_(out % 8 * 4 + in % 4);
	at[0] = LAST + (in / 8 * OM + out / 8) * 256 + half * 128 + 4 * t.own;
	Four w = half_(last_(o0 + net * SIZE, o1 + net * SIZE, o2 + net * SIZE, i0 + net * @parts * SIZE, at,
		@parts, by, fbits(@rate), fbits(@keep), fbits(@root)));
	ahead_(t, half, w.v, now + AHEADN + (in / 8 * OM + out / 8) * 128);
	back_(t, half, w.v, now + BACKN + (out / 8 * SIDEN + in / 8) * 128);
";

/// The columns that bend, which come before the rest.
const BENDS: &str = "if (own < @bent * BENDS) {
		int net = own / BENDS, some = own % BENDS * 4 + t.wave, c = some / (N0 / 2);
		if (some >= BEND * (N0 / 2)) return;
		const int each = BEND * N0 * 128;
		int at = @nets * SIZE + net * each, unit = some % (N0 / 2) * 16 + 4 * (t.g % 4), late = t.g / 4;
		int cells[2] = {some * 256 + 4 * t.own, some * 256 + 128 + 4 * t.own}, told[1] = {OWN + unit};
		int *all = o5 + net * (8 * N0) + unit + 2 * late, *old = o5 + (@bent + net * BEND + c) * (8 * N0) + unit + 2 * late;
		near_(old);
		FULL EACH(h, 2) {
			near_(o0 + at + cells[h]);
			near_(i3 + 32 * c + 16 * h + 4 * t.l);
		}
		Four w[2], about[2];
		if (@parts > 0) {
			FULL EACH(h, 2) {
				near_(o1 + at + cells[h]);
				near_(o2 + at + cells[h]);
			}
			const float *g = i0 + net * @parts * SIZE, *slopes = i1 + net * @parts * each;
			ask_<SOON>(g, SIZE, 0, @parts, told);
			ask_<SOON>(slopes, each, 0, @parts, cells);
			float s[2][4], sums[1][4];
			sum_(g, SIZE, @parts, told, sums);
			sum_(slopes, each, @parts, cells, s);
			FULL EACH(h, 2) {
				Four m = LD4(o1 + at + cells[h]), v = LD4(o2 + at + cells[h]);
				w[h] = LD4(o0 + at + cells[h]);
				about[h] = LD4(i3 + 32 * c + 16 * h + 4 * t.l);
				FULL EACH(j, 4) {
					float sum = late ? sums[0][2 + j / 2] : sums[0][j / 2];
					float slope = by * about[h].v[j % 2 * 2 + 1] * (s[h][j] - about[h].v[j % 2 * 2] * sum);
					w[h].v[j] = adam(m.v[j], v.v[j], w[h].v[j], slope, fbits(@bend), fbits(@fall), fbits(@root));
				}
				*(Four*)(o0 + at + cells[h]) = w[h];
				*(Four*)(o1 + at + cells[h]) = m;
				*(Four*)(o2 + at + cells[h]) = v;
			}
		} else FULL EACH(h, 2) {
			w[h] = LD4(o0 + at + cells[h]);
			about[h] = LD4(i3 + 32 * c + 16 * h + 4 * t.l);
		}
		float mean[2] = {0.0f, 0.0f};
		FULL EACH(h, 2) {
			FULL EACH(j, 4) {
				w[h].v[j] *= 0.5f * about[h].v[j % 2 * 2 + 1];
				mean[j / 2] += about[h].v[j % 2 * 2] * w[h].v[j];
			}
			ahead_(t, h, w[h].v, (uint*)o4 + net * (each / 2) + some * 128);
		}
		FULL EACH(j, 2) FULL EACH(k, 2) mean[j] += __shfl_xor_sync(~0u, mean[j], 1u << k);
		if (t.l > 0) return;
		Pair last = LDP(old);
		FULL EACH(j, 2) {
			int now = int(mean[j] * -WHOLE);
			atomicAdd(all + j, now - int(last.v[j]));
			old[j] = now;
		}
		return;
	}
	own -= @bent * BENDS;";

/// How many groups move which weights of a network: those of columns that bend,
/// the blocks that are turned, and the last layer's with all biases.
pub(super) fn groups(s: &Sizes) -> [usize; 3] {
    let last = s.hidden.len();
    let turned = (0..last).map(|l| s.side(l).div_ceil(2)).sum();
    let cells = (s.at[last] - s.own) / 4 + 8 * s.side(last) * s.answers.div_ceil(2);
    let bends = (s.bend * s.hidden[0] / 16).div_ceil(4);
    [bends, turned, cells.div_ceil(THREADS)]
}

pub(super) fn helps(s: &Sizes) -> [String; 2] {
    let last = s.hidden.len();
    let widest = s.hidden.iter().max().copied().unwrap_or(0) / 16;
    let [bends, blocks, lasts] = groups(s);
    let own = format!(
        "#define ROOM {}\n#define BLOCKS {blocks}\n#define LASTS {lasts}\n#define BENDS {bends}\n\
         #define OWN {}\n#define LAST {}\n#define AHEADN {}\n#define BACKN {}\n#define SIDEN {}\n",
        3 * widest * 256 + 1024,
        s.own,
        s.at[last],
        s.ahead[last],
        s.back[last],
        s.side(last),
    );
    [own, TURN.into()]
}

pub(super) fn body(s: &Sizes) -> String {
    let (mut layers, mut starts, mut from) = (String::new(), String::new(), 0);
    // Writing to a string does not fail.
    for (l, h) in s.hidden.iter().enumerate() {
        let (side, m) = (s.side(l), h / 16);
        let _ = write!(
            layers,
            "if (block >= {from}) {{\n\t\t\tint i = block - {from};\n\t\t\tlayer = {l};\n\t\t\twide = {m};\n\t\t\t\
             many = {} - 32 * i;\n\t\t\tat = {} + i * {};\n\t\t\tahead = {} + i * {};\n\t\t\t\
             back = {} + i * 256;\n\t\t\tside = {};\n\t\t}}\n\t\t",
            s.inputs(l),
            s.at[l],
            512 * m,
            s.ahead[l],
            256 * m,
            s.back[l],
            if l > 0 { side } else { 0 },
        );
        from += side.div_ceil(2);
    }
    for (bias, start) in s.bias.iter().zip(&s.start).skip(1) {
        let _ = write!(
            starts,
            "if (at[0] >= {bias}) {{\n\t\t\tfrom = {bias};\n\t\t\tstart = {start};\n\t\t}}\n\t\t"
        );
    }
    let mut wide: Vec<usize> = s.hidden.iter().map(|h| h / 16).collect();
    wide.sort_unstable();
    wide.dedup();
    let turns: String = (wide.iter())
        .map(|m| {
            format!(
                "if (wide == {m}) turn_<{m}>(t, int(tid), g, o0 + at, o1 + at, now + ahead, now + back, side, many, \
                 @parts, by, rate, fbits(@turned), fbits(@stay), room);\n\t\t"
            )
        })
        .collect();
    MOVE.replace("LAYERS", layers.trim_end())
        .replace("STARTS", starts.trim_end())
        .replace("TURNS", turns.trim_end())
        .replace("BENDING", if s.bend > 0 { BENDS } else { "" })
}

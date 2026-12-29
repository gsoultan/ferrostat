//! The kernel that takes networks through a step, and that which tests them.
//!
//! A group's rows lie sixteen to each of its waves. Whatever has a number for
//! each row, and all weights, lie in blocks of 16 rows and 8 columns, which is
//! what a wave multiplies at once. A block has the numbers of each thread's
//! part of a left factor next to one another. Those of its part of a right
//! factor or of a transposed one, and of a result, then lie two by two.

use super::shape::Sizes;
use std::fmt::Write as _;

/// What all kernels here are written with.
///
/// `mma8` adds to `c` a block of 16 rows and 8 columns of the product of 8
/// numbers for each, of 19 bits: no more of a factor counts. `mma16` does it for
/// 16 numbers of 16 bits. All threads of a wave call them together.
pub(in crate::engine::gpu) const HELP: &str = "
struct __align__(16) Four { float v[4]; };
struct __align__(16) Words { uint v[4]; };
struct __align__(8) Two { float v[2]; };
#define LD4(p) (*(const Four*)(p))
#define LDW(p) (*(const Words*)(p))
#define LD2(p) (*(const Two*)(p))
#define AT(row, col) ((col) / 8 * 128 + ((row) % 8 * 4 + (col) % 4) * 4 + (row) / 8 + (col) % 8 / 4 * 2)
#define FULL _Pragma(\"unroll\")

DECL void mma8(float (&c)[4], float a0, float a1, float a2, float a3, float b0, float b1) {
	asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\"
		: \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])
		: \"r\"(ubits(a0)), \"r\"(ubits(a1)), \"r\"(ubits(a2)), \"r\"(ubits(a3)), \"r\"(ubits(b0)), \"r\"(ubits(b1)));
}
DECL void mma8(float (&c)[4], const Four& a, float b0, float b1) { mma8(c, a.v[0], a.v[1], a.v[2], a.v[3], b0, b1); }
DECL void mma16(float (&c)[4], uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
	asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\"
		: \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])
		: \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));
}
DECL uint half2(float x, float y) {
	uint r;
	asm(\"{ .reg .b16 a, b; cvt.rn.f16.f32 a, %1; cvt.rn.f16.f32 b, %2; mov.b32 %0, {a, b}; }\" : \"=r\"(r) : \"f\"(x), \"f\"(y));
	return r;
}

/// About.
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

/// The nearest number of 19 bits.
DECL float tf(float x) { return fbits((ubits(x) + 0x1000u) & 0xffffe000u); }
DECL float only(float x) { return fbits(ubits(x) & 0xffffe000u); }
DECL void put2(float* p, float a, float b) { Two v; v.v[0] = a; v.v[1] = b; *(Two*)p = v; }

/// Which numbers of a block are a thread's: from `me` its four of a left
/// factor; from `lo` and `hi` its two of a right one, for this block of rows and
/// the next; from `to` and four on those of a result, by columns.
struct Lane { int wave, own, g, l, me, lo, hi, to; };
DECL Lane lane_(int tid) {
	Lane t;
	t.wave = tid / 32;
	t.own = tid % 32;
	t.g = t.own / 4;
	t.l = t.own % 4;
	t.me = 4 * t.own;
	t.lo = 4 * (4 * t.l + t.g % 4) + t.g / 4 * 2;
	t.hi = t.lo + 64;
	t.to = 4 * (4 * t.g + 2 * t.l % 4) + t.l / 2 * 2;
	return t;
}
template <int A, int B>
DECL void clear(float (&g)[A][B]) { FULL EACH(i, A) FULL EACH(j, B) g[i][j] = 0.0f; }
template <int A, int B, int C>
DECL void clear(float (&g)[A][B][C]) { FULL EACH(i, A) clear(g[i]); }
DECL void tile(const Lane& t, float* p, const float (&c)[4]) {
	put2(p + t.to, c[0], c[2]);
	put2(p + t.to + 4, c[1], c[3]);
}
DECL void tile_tf(const Lane& t, float* p, const float (&c)[4]) {
	put2(p + t.to, tf(c[0]), tf(c[2]));
	put2(p + t.to + 4, tf(c[1]), tf(c[3]));
}
";

/// What the steps are made of.
const STEP: &str = "
/// SiLU to 19 bits, with its slope in the 13 below.
DECL float bend_(float z) {
	float s = one_over(1.0f + two_to(z * -1.44269504f));
	float y = z * s, d = s + y * (1.0f - s);
	return fbits((ubits(y) + 0x1000u) & 0xffffe000u | uint(int(d * 6825.0f + 683.5f)));
}
DECL float slope_(float y) { return float(int(ubits(y) & 0x1fffu) - 683) * (1.0f / 6825.0f); }

/// How near `p` is to a knot, from 1 there to 0 at the knots next to it.
DECL float hat(float p, float knot) { return fmaxf(1.0f - fabsf(p - knot), 0.0f); }

/// Adds to the sums of a wave's rows its rows times weights, of `PB` blocks of
/// inputs and `NB` of outputs. Rows that are `BENT` have slopes in them.
template <int PB, int NB, bool BENT>
DECL void ahead(const Lane& t, const float* a, const float* w, float (&z)[NB][4]) {
	FULL for (int k = 0; k < PB; k += 2) {
		Four x = LD4(a + k * 128 + t.me), y = LD4(a + (k + 1 < PB ? k + 1 : k) * 128 + t.me);
		if (BENT) FULL EACH(i, 4) { x.v[i] = only(x.v[i]); y.v[i] = only(y.v[i]); }
		FULL EACH(n, NB) {
			const float* b = w + (k / 2 * NB + n) * 128;
			Two p = LD2(b + t.lo), q = LD2(b + t.hi);
			mma8(z[n], x, p.v[0], q.v[0]);
			if (k + 1 < PB) mma8(z[n], y, p.v[1], q.v[1]);
		}
	}
}

/// The slopes by the `PB` blocks of inputs from those by the `NB` of outputs.
template <int PB, int NB>
DECL void behind(const Lane& t, const float* s, const float* w, float (&z)[PB][4]) {
	FULL EACH(k, NB) {
		Four x = LD4(s + k * 128 + t.me);
		FULL for (int p = 0; p < PB; p += 2) {
			Four b = LD4(w + (p / 2 * NB + k) * 128 + t.me);
			mma8(z[p], x, b.v[0], b.v[2]);
			mma8(z[p + 1], x, b.v[1], b.v[3]);
		}
	}
}

/// The part of a layer's gradient that is this wave's: `CM` blocks of 16 inputs
/// by `CN` of 8 outputs, and `CO` of the slopes' sums, over the group's rows.
template <int PB, int NB, int WN, int CM, int CN, int CO, bool BENT>
DECL void gather(const Lane& t, const float* a, const float* s, float (&g)[CM][CN][4], float (&u)[CO][4]) {
	const int MB = (PB + 1) / 2;
	int m0 = t.wave / WN * CM, n0 = t.wave % WN * CN;
	if (m0 >= MB || n0 >= NB) return;
	FULL EACH(r, WAVES) {
		Two b[CN][2];
		FULL EACH(n, CN) {
			const float* p = s + (r * NB + least_(n0 + n, NB - 1)) * 128;
			b[n][0] = LD2(p + t.lo);
			b[n][1] = LD2(p + t.hi);
		}
		FULL EACH(m, CM) {
			int c = 2 * least_(m0 + m, MB - 1);
			const float* p = a + (r * PB + c) * 128;
			Two x[4];
			x[0] = LD2(p + t.lo);
			x[2] = LD2(p + t.hi);
			FULL EACH(i, 2) x[1].v[i] = x[3].v[i] = 0.0f;
			if (c + 1 < PB) {
				x[1] = LD2(p + 128 + t.lo);
				x[3] = LD2(p + 128 + t.hi);
			}
			if (BENT) FULL EACH(i, 4) FULL EACH(j, 2) x[i].v[j] = only(x[i].v[j]);
			FULL EACH(n, CN) FULL EACH(j, 2)
				mma8(g[m][n], x[0].v[j], x[1].v[j], x[2].v[j], x[3].v[j], b[n][0].v[j], b[n][1].v[j]);
		}
		FULL EACH(q, CO) {
			int own = t.wave / WN * CO + q;
			Two x = b[0][0], y = b[0][1];
			FULL for (int n = 1; n < CN; n++) if (own == n) { x = b[n][0]; y = b[n][1]; }
			FULL EACH(j, 2) mma8(u[q], 1.0f, 1.0f, 1.0f, 1.0f, x.v[j], y.v[j]);
		}
	}
}
template <int PB, int NB, int WN, int CM, int CN, int CO>
DECL void keep_(const Lane& t, float* to, float* bias, const float (&g)[CM][CN][4], const float (&u)[CO][4]) {
	const int MB = (PB + 1) / 2;
	int m0 = t.wave / WN * CM, n0 = t.wave % WN * CN;
	if (m0 >= MB || n0 >= NB) return;
	FULL EACH(m, CM) FULL EACH(n, CN)
		if (m0 + m < MB && n0 + n < NB) tile(t, to + ((m0 + m) * NB + n0 + n) * 128, g[m][n]);
	FULL EACH(q, CO) {
		int n = t.wave / WN * CO + q;
		if (t.g == 0 && n < CN && n0 + n < NB) put2(bias + 8 * (n0 + n) + 2 * t.l, u[q][0], u[q][1]);
	}
}
";

/// What columns that bend add.
const BENDS: &str = "
/// Adds what the places of a wave's rows in the columns that bend are worth.
template <int NB>
DECL void bends(const Lane& t, const float* places, const uint* table, float (&z)[NB][4]) {
	float k0 = float(2 * t.l + 1), k1 = k0 + 1.0f, k2 = k0 + 8.0f, k3 = k0 + 9.0f;
	EACH(c, BEND) {
		Two p = LD2(places + c / 8 * 128 + 4 * (4 * t.g + c % 4) + c % 8 / 4 * 2);
		uint a0 = half2(hat(p.v[0], k0), hat(p.v[0], k1)), a1 = half2(hat(p.v[1], k0), hat(p.v[1], k1));
		uint a2 = half2(hat(p.v[0], k2), hat(p.v[0], k3)), a3 = half2(hat(p.v[1], k2), hat(p.v[1], k3));
		FULL for (int n = 0; n < NB; n += 2) {
			Words b = LDW(table + (c * NB + n) * 64 + t.me);
			mma16(z[n], a0, a1, a2, a3, b.v[0], b.v[1]);
			mma16(z[n + 1], a0, a1, a2, a3, b.v[2], b.v[3]);
		}
	}
}
DECL float lift(float s) { return fmaxf(fminf(s * LIFT, 65504.0f), -65504.0f); }

/// The sums of the slopes by what a layer puts out, each times how near its row
/// is to a knot, for this wave's columns.
template <int NB>
DECL void knots(const Lane& t, const float* places, const float* s, float (&k)[HOLD][NB][4], float* to) {
	uint b[WAVES][NB][2];
	int at = 32 * t.l + 4 * (t.g % 4) + t.g / 4 * 2;
	float g0 = float(t.g + 1), g1 = g0 + 8.0f;
	FULL EACH(r, WAVES) FULL EACH(n, NB) {
		const float* p = s + (r * NB + n) * 128 + at;
		Two e = LD2(p), o = LD2(p + 16);
		FULL EACH(i, 2) b[r][n][i] = half2(lift(e.v[i]), lift(o.v[i]));
	}
	HELD EACH(q, (BEND + WAVES - 1) / WAVES) {
		int c = q * WAVES + t.wave;
		if (c >= BEND) break;
		float (&own)[NB][4] = k[q % HOLD];
		if (HOLD == 1) FULL EACH(n, NB) FULL EACH(i, 4) own[n][i] = 0.0f;
		FULL EACH(r, WAVES) {
			const float* p = places + (r * BB + c / 8) * 128 + 32 * t.l + 4 * (c % 4) + c % 8 / 4 * 2;
			Two e = LD2(p), o = LD2(p + 16);
			uint a0 = half2(hat(e.v[0], g0), hat(o.v[0], g0)), a1 = half2(hat(e.v[0], g1), hat(o.v[0], g1));
			uint a2 = half2(hat(e.v[1], g0), hat(o.v[1], g0)), a3 = half2(hat(e.v[1], g1), hat(o.v[1], g1));
			FULL EACH(n, NB) mma16(own[n], a0, a1, a2, a3, b[r][n][0], b[r][n][1]);
		}
		if (HOLD == 1) FULL EACH(n, NB) tile(t, to + (c * NB + n) * 128, own[n]);
	}
}
";

/// Where a kernel starts. Buffers of steps: the gradient's parts, the sums of
/// slopes by knots; rows, the rows told, lines, weights, what bending is worth,
/// and what of it is so everywhere. Tests write the rows' losses instead, and
/// what the networks say of them.
const START: &str = "
	Lane t = lane_(int(tid));
	int net = int(bid) / @parts, part = int(bid) % @parts;
	bool bent = net < @bent;
	const float* w = i3 + net * SIZE;
";

/// Brings a wave's rows, of which those there are not are like the first.
const ENTER: &str = "
		int first = (part * ROUNDS + round) * WAVES * 16;
		if (first >= @rows) break;
		int row = t.own % 16, r = first + 16 * t.wave + row;
		bool live = r < @rows;
		const int* from = i0 + ROW * STRIDE;
		int goal = from[0];
		for (int i = t.own / 16; i < 4 * DB; i += 2) {
			int both = 2 * i < D ? from[1 + i] : 0;
			EACH(j, 2) {
				int c = 2 * i + j;
				float z = 0.0f;
				if (c < D) {
					float p = float(both >> 16 * j & 0xffff) * (1.0f / STEPS);
					int k = least_(int(p), KNOTS - 2), line = ((bent ? 0 : D) + c) * KNOTS + k;
					z = i2[line];
					z = tf(z + (p - float(k)) * (i2[line + 1] - z));
#if BEND > 0
					if (c < BEND) places[t.wave * BB * 128 + AT(row, c)] = p;
#endif
				}
				x[t.wave * DB * 128 + AT(row, c)] = z;
			}
		}
		__syncwarp();
";

/// The slopes of the loss of a thread's row by its answers.
const BLAME: &str = "
		if (t.own < 16) {
			float v[O], top = 0.0f, all = 0.0f;
			float* own = e + t.wave * OB * 128;
			FULL EACH(j, O) v[j] = own[AT(row, j)];
#if KIND == 0
			v[0] = 2.0f * (v[0] - fbits(goal));
#elif KIND == 1
			v[0] = exp(v[0]) - fbits(goal);
#else
			top = v[0];
			FULL EACH(j, O) top = fmaxf(top, v[j]);
			FULL EACH(j, O) all += v[j] = exp(v[j] - top);
			FULL EACH(j, O) v[j] = v[j] / all - (j == goal ? 1.0f : 0.0f);
#endif
			FULL EACH(j, O) own[AT(row, j)] = live ? tf(v[j]) : 0.0f;
		}
		SYNC;
";

/// The loss of a thread's row, and what the network says of it: the number, or
/// how likely it finds the row's class.
const LOSS: &str = "
		if (t.own < 16 && live) {
			float v[O], said, top = 0.0f, all = 0.0f;
			const float* own = e + t.wave * OB * 128;
			FULL EACH(j, O) v[j] = own[AT(row, j)];
#if KIND == 0
			said = v[0];
			v[0] = (said - fbits(goal)) * (said - fbits(goal));
#elif KIND == 1
			said = exp(v[0]);
			v[0] = said - fbits(goal) * v[0];
#else
			float right = 0.0f;
			top = v[0];
			FULL EACH(j, O) top = fmaxf(top, v[j]);
			FULL EACH(j, O) { all += exp(v[j] - top); right = j == goal ? v[j] : right; }
			v[0] = log(all) - (right - top);
			said = exp(right - top) / all;
#endif
			o0[net * @rows + r] = v[0];
			o1[net * @rows + r] = said;
		}
";

/// How a layer's gradient is shared out among waves: the waves that take blocks
/// of outputs for the same inputs, the blocks of inputs and of outputs of one,
/// and those of the slopes' sums.
fn share(waves: usize, inputs: usize, outputs: usize) -> [usize; 4] {
    let mut best = ([waves, inputs, outputs, outputs], usize::MAX);
    for by in (1..=waves).filter(|&by| waves.is_multiple_of(by)) {
        let n = waves / by;
        let (cm, cn) = (inputs.div_ceil(by), outputs.div_ceil(n));
        let co = cn.div_ceil(by);
        // About the clocks that products and loads take.
        let cost = 32 * (cm * cn + co) + 2 * (4 * cm + 2 * cn);
        if cost < best.1 {
            best = ([n, cm, cn, co], cost);
        }
    }
    best.0
}

/// What the kernels of networks of one shape are told.
pub(super) fn consts(s: &Sizes) -> String {
    let held = s.rounds > 1;
    let columns = s.bend.div_ceil(s.waves).max(1);
    format!(
        "#define WAVES {}\n#define ROUNDS {}\n#define D {}\n#define DB {}\n#define BEND {}\n\
         #define BB {}\n#define O {}\n#define OB {}\n#define STRIDE {}\n#define SIZE {}\n\
         #define KIND {}\n#define HOLD {}\n#define HELD {}\n",
        s.waves,
        s.rounds,
        s.columns,
        s.columns.div_ceil(8),
        s.bend,
        s.bend.div_ceil(8),
        s.answers,
        s.answers.div_ceil(8),
        s.stride,
        s.size,
        s.kind,
        if held { columns } else { 1 },
        if held { "FULL" } else { "" },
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

/// The body of the kernel that takes networks through a step, or of that which
/// tells how much they lose.
pub(super) fn body(s: &Sizes, test: bool) -> String {
    let layers: Vec<(usize, usize)> = s.layers().collect();
    let last = layers.len() - 1;
    let mut t =
        String::from("\n\tSHARED __align__(16) float x[WAVES * DB * 128], e[WAVES * OB * 128];\n");
    if s.bend > 0 {
        t += "\tSHARED __align__(16) float places[WAVES * BB * 128];\n";
    }
    // Writing to a string does not fail.
    for (l, h) in s.hidden.iter().enumerate() {
        let _ = writeln!(
            t,
            "\tSHARED __align__(16) float y{l}[WAVES * {} * 128];",
            h / 8
        );
    }
    t += START;
    let held = s.rounds > 1 && !test;
    let own = |l: usize| {
        let (p, h) = layers[l];
        share(s.waves, p.div_ceil(16), h.div_ceil(8))
    };
    let sums = |l: usize| {
        let [_, cm, cn, co] = own(l);
        format!("float g{l}[{cm}][{cn}][4], u{l}[{co}][4];\n\tclear(g{l});\n\tclear(u{l});\n")
    };
    let kinds = |l: usize| {
        let (p, h) = layers[l];
        let [n, cm, cn, co] = own(l);
        format!(
            "{}, {}, {n}, {cm}, {cn}, {co}",
            p.div_ceil(8),
            h.div_ceil(8)
        )
    };
    let keep = |l: usize| {
        let (at, bias) = (s.at[l], s.bias[l]);
        format!(
            "keep_<{}>(t, to + {at}, to + {bias}, g{l}, u{l});\n",
            kinds(l)
        )
    };
    if !test {
        t += "\tfloat* to = o0 + bid * uint(SIZE);\n";
    }
    if s.bend > 0 && !test {
        let blocks = s.hidden[0] / 8;
        let _ = writeln!(t, "\tfloat* sums = o1 + bid * uint(BEND * {blocks} * 128);");
        let _ = writeln!(t, "\tfloat hold[HOLD][{blocks}][4];\n\tclear(hold);");
    }
    if held {
        (0..=last).for_each(|l| t += &format!("\t{}", sums(l)));
    }
    t += "\tEACH(round, ROUNDS) {\n";
    let row = if test {
        "(@first + (live ? r : 0))"
    } else {
        "i1[@first + net * @each + (live ? r : 0)]"
    };
    t += &ENTER.replace("ROW", row);
    for (l, &(p, h)) in layers.iter().enumerate() {
        let (pb, nb) = (p.div_ceil(8), h.div_ceil(8));
        let from = match l {
            0 => "x".to_owned(),
            _ => format!("y{}", l - 1),
        };
        let bends = l == 0 && s.bend > 0;
        let _ = writeln!(
            t,
            "\t\t{{\n\t\t\tfloat z[{nb}][4];\n\t\t\tFULL EACH(n, {nb}) {{\n\
             \t\t\t\tTwo b = LD2(w + {} + 8 * n + 2 * t.l);\n\
             \t\t\t\tFULL EACH(i, 4) z[n][i] = b.v[i % 2];",
            s.bias[l]
        );
        if bends {
            let _ = writeln!(
                t,
                "\t\t\t\tif (bent) {{\n\t\t\t\t\tconst int* p = i5 + net * {h} + 8 * n + 2 * t.l;\n\
                 \t\t\t\t\tfloat a = float(p[0]) * (1.0f / WHOLE), c = float(p[1]) * (1.0f / WHOLE);\n\
                 \t\t\t\t\tz[n][0] += a;\n\t\t\t\t\tz[n][2] += a;\n\t\t\t\t\tz[n][1] += c;\n\t\t\t\t\tz[n][3] += c;\n\t\t\t\t}}"
            );
        }
        let _ = writeln!(
            t,
            "\t\t\t}}\n\t\t\tahead<{pb}, {nb}, {}>(t, {from} + t.wave * {pb} * 128, w + {}, z);",
            l > 0,
            s.at[l]
        );
        if bends {
            let _ = writeln!(
                t,
                "\t\t\tif (bent) bends(t, places + t.wave * BB * 128, (const uint*)i4 + net * (BEND * {nb} * 64), z);"
            );
        }
        let _ = if l < last {
            writeln!(
                t,
                "\t\t\tFULL EACH(n, {nb}) {{\n\t\t\t\tfloat* p = y{l} + (t.wave * {nb} + n) * 128 + t.to;\n\
                 \t\t\t\tput2(p, bend_(z[n][0]), bend_(z[n][2]));\n\t\t\t\tput2(p + 4, bend_(z[n][1]), bend_(z[n][3]));\n\t\t\t}}\n\
                 \t\t\t__syncwarp();\n\t\t}}"
            )
        } else {
            writeln!(
                t,
                "\t\t\tFULL EACH(n, {nb}) tile(t, e + (t.wave * {nb} + n) * 128, z[n]);\n\t\t\t__syncwarp();\n\t\t}}"
            )
        };
    }
    if test {
        return t + LOSS + "\t}\n";
    }
    t += BLAME;
    for (l, &(p, h)) in layers.iter().enumerate().rev() {
        let (pb, nb) = (p.div_ceil(8), h.div_ceil(8));
        let name = |l: usize| format!("y{l}");
        let slopes = if l == last { "e".into() } else { name(l) };
        let from = if l == 0 { "x".into() } else { name(l - 1) };
        t += "\t\t{\n";
        if !held {
            t += &format!("\t\t\t{}", sums(l));
        }
        let _ = writeln!(
            t,
            "\t\t\tgather<{}, {}>(t, {from}, {slopes}, g{l}, u{l});",
            kinds(l),
            l > 0
        );
        if !held {
            t += &format!("\t\t\t{}", keep(l));
        }
        if l > 0 {
            let _ = writeln!(
                t,
                "\t\t\tfloat z[{pb}][4];\n\t\t\tclear(z);\n\
                 \t\t\tbehind<{pb}, {nb}>(t, {slopes} + t.wave * {nb} * 128, w + {}, z);\n\t\t\tSYNC;\n\
                 \t\t\tFULL EACH(n, {pb}) {{\n\t\t\t\tfloat* p = {from} + (t.wave * {pb} + n) * 128 + t.to;\n\
                 \t\t\t\tTwo a = LD2(p), b = LD2(p + 4);\n\
                 \t\t\t\tput2(p, tf(z[n][0] * slope_(a.v[0])), tf(z[n][2] * slope_(a.v[1])));\n\
                 \t\t\t\tput2(p + 4, tf(z[n][1] * slope_(b.v[0])), tf(z[n][3] * slope_(b.v[1])));\n\t\t\t}}\n\t\t\tSYNC;",
                s.at[l]
            );
        } else if s.bend > 0 {
            t += "\t\t\tif (bent) knots(t, places, y0, hold, sums);\n";
        }
        t += "\t\t}\n";
    }
    if held {
        t += "\t\tSYNC;\n\t}\n";
        (0..=last).for_each(|l| t += &format!("\t{}", keep(l)));
        if s.bend > 0 {
            let _ = writeln!(
                t,
                "\tif (bent) FULL EACH(q, HOLD) if (q * WAVES + t.wave < BEND)\n\
                 \t\tFULL EACH(n, {0}) tile(t, sums + ((q * WAVES + t.wave) * {0} + n) * 128, hold[q][n]);",
                s.hidden[0] / 8
            );
        }
    } else {
        t += "\t}\n";
    }
    t
}

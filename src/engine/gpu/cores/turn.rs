//! The kernel that moves the weights, each group some of them.

use super::shape::Sizes;

/// Blocks of 32 inputs, by their momentum turned into the nearest matrix whose
/// rows are at right angles and of length 1, about, as `ml::dense::Moved` does.
///
/// Four waves share each product: two its rows, two its columns.
const TURN: &str = "
template <int CB>
DECL void turn_(const Lane& t, int tid, const float* g, float* w, float* m, float* wt, float* x0, float* x1,
	float* gram, float* power, float* part, int many, int parts, float by, float rate, float keep) {
	int mb = t.wave / 2, np = t.wave % 2;
	float x2[CB / 2][4];
	clear(x2);
	if (parts > 0) {
		for (int i = tid; i < 2 * CB * 32; i += THREADS) {
			Four a, z;
			FULL EACH(j, 4) a.v[j] = z.v[j] = 0.0f;
			if (i < many * CB * 32) {
				EACH(q, parts) {
					Four b = LD4(g + q * SIZE + 4 * i);
					FULL EACH(j, 4) a.v[j] += b.v[j];
				}
				Four v = LD4(m + 4 * i);
				FULL EACH(j, 4) {
					a.v[j] *= by;
					v.v[j] = MOMENTUM * v.v[j] + a.v[j];
					z.v[j] = tf(a.v[j] + MOMENTUM * v.v[j]);
				}
				*(Four*)(m + 4 * i) = v;
			}
			*(Four*)(x0 + 4 * i) = z;
		}
		__syncthreads();
		FULL EACH(r, 3) {
			const float* x = r % 2 == 0 ? x0 : x1;
			float g1[2][4], g2[2][4];
			clear(g1);
			clear(g2);
			FULL EACH(k, CB) {
				Four a = LD4(x + (mb * CB + k) * 128 + t.me), b = LD4(x + (np * CB + k) * 128 + t.me);
				mma8(g1[0], a, b.v[0], b.v[2]);
				mma8(g1[1], a, b.v[1], b.v[3]);
			}
			FULL EACH(i, 2) tile_tf(t, gram + (mb * 4 + 2 * np + i) * 128, g1[i]);
			__syncthreads();
			if (r == 0 && tid < 16) {
				float s0 = 0.0f, s1 = 0.0f;
				FULL EACH(k, 4) FULL EACH(c, 4) {
					Four a = LD4(gram + (tid / 8 * 4 + k) * 128 + 4 * (4 * (tid % 8) + c));
					s0 += fabsf(a.v[0]) + fabsf(a.v[2]);
					s1 += fabsf(a.v[1]) + fabsf(a.v[3]);
				}
				put2(part + 2 * tid, s0, s1);
			}
			FULL EACH(k, 4) {
				Four a = LD4(gram + (mb * 4 + k) * 128 + t.me), b = LD4(gram + (np * 4 + k) * 128 + t.me);
				mma8(g2[0], a, b.v[0], b.v[2]);
				mma8(g2[1], a, b.v[1], b.v[3]);
			}
			float a = r == 0 ? A0 : r == 1 ? A1 : A2, b = r == 0 ? B0 : r == 1 ? B1 : B2, c = r == 0 ? C0 : r == 1 ? C1 : C2;
			if (r == 0) {
				__syncthreads();
				float top = 0.0f;
				FULL EACH(i, 8) {
					Four v = LD4(part + 4 * i);
					FULL EACH(j, 4) top = fmaxf(top, v.v[j]);
				}
				float s = top > 1e-30f && top < 1e30f ? 1.0f / top : 0.0f, root = sqrtf(s);
				a *= root;
				b *= root * s;
				c *= root * s * s;
			}
			FULL EACH(i, 2) {
				FULL EACH(j, 4) {
					bool on = 16 * mb + t.g + j / 2 * 8 == 8 * (2 * np + i) + 2 * t.l + j % 2;
					g1[i][j] = c * g2[i][j] + b * g1[i][j] + (on ? a : 0.0f);
				}
				tile_tf(t, power + (mb * 4 + 2 * np + i) * 128, g1[i]);
			}
			__syncthreads();
			clear(x2);
			FULL EACH(k, 2) {
				Four a = LD4(power + (mb * 4 + 2 * k) * 128 + t.me), b = LD4(power + (mb * 4 + 2 * k + 1) * 128 + t.me);
				FULL EACH(n, CB / 2) {
					const float* p = x + (k * CB + np * (CB / 2) + n) * 128;
					Two u = LD2(p + t.lo), v = LD2(p + t.hi);
					mma8(x2[n], a, u.v[0], v.v[0]);
					mma8(x2[n], b, u.v[1], v.v[1]);
				}
			}
			if (r < 2) {
				float* y = r % 2 == 0 ? x1 : x0;
				FULL EACH(n, CB / 2) tile_tf(t, y + (mb * CB + np * (CB / 2) + n) * 128, x2[n]);
				__syncthreads();
			}
		}
	}
	if (mb >= many) return;
	FULL EACH(n, CB / 2) FULL EACH(j, 2) {
		int at = (mb * CB + np * (CB / 2) + n) * 128 + t.to + 4 * j;
		Two v = LD2(w + at);
		v.v[0] = v.v[0] * keep - rate * x2[n][j];
		v.v[1] = v.v[1] * keep - rate * x2[n][j + 2];
		put2(w + at, v.v[0], v.v[1]);
		put2(wt + at, tf(v.v[0]), tf(v.v[1]));
	}
}

/// AdamW.
DECL float adam(float& m, float& v, float w, float g, float rate, float keep, float root) {
	m = FIRST * m + (1.0f - FIRST) * g;
	v = SECOND * v + (1.0f - SECOND) * g * g;
	return w * keep - rate * m / sqrtf(v * root + 1e-16f);
}
";

/// Buffers: weights, their two moments, what steps compute with, what bending is
/// worth, what of it is so everywhere, for each network and then for each
/// column; the gradient's parts, the slopes' sums by knots, the blocks that are
/// turned, pieces. Without a gradient it only works out what steps compute with.
const MOVE: &str = "
	SHARED __align__(16) float x0[WIDEST * 32], x1[WIDEST * 32], gram[1024], power[1024], part[32];
	Lane t = lane_(int(tid));
	int own = int(bid);
	float by = fbits(@by);
	if (own < @blocks) {
		int net = i2[4 * own], at = i2[4 * own + 1], many = i2[4 * own + 2] % 4, wide = i2[4 * own + 2] / 4;
		float rate = fbits(@turned) * fbits(i2[4 * own + 3]), keep = fbits(@stay);
		const float* g = i0 + net * @parts * SIZE + at;
		at += net * SIZE;
		TURNS
		return;
	}
	own -= @blocks;
	if (own < @nets) {
		int at = own * SIZE + OWN;
		const float* g = i0 + own * @parts * SIZE + OWN;
		for (int i = int(tid); i < SIZE - OWN; i += THREADS) {
			float s = 0.0f, w = o0[at + i];
			EACH(q, @parts) s += g[q * SIZE + i];
			if (@parts > 0) {
				w = adam(o1[at + i], o2[at + i], w, s * by, fbits(@rate), i < BIASES ? 1.0f : fbits(@keep), fbits(@root));
				o0[at + i] = w;
			}
			o3[at + i] = i < BIASES ? w : tf(w);
		}
		return;
	}
	own -= @nets;
#if BEND > 0
	int each = 4 * WB, group = (BEND + COLUMNS - 1) / COLUMNS;
	int net = own / group, c = own % group * COLUMNS + int(tid) / each, block = int(tid) % each / 4, q = int(tid) % 4;
	if (net >= @bent || int(tid) >= COLUMNS * each || c >= BEND) return;
	int col = net * BEND + c, at = @nets * SIZE + (col * WB + block) * 128 + 4 * q;
	const float* from = i1 + ((net * @parts * BEND + c) * WB + block) * 128 + 4 * q;
	float s[2][16], w[2][16], all[2];
	FULL EACH(h, 8) {
		Four a = LD4(o0 + at + 16 * h);
		FULL EACH(j, 4) w[j / 2][h + j % 2 * 8] = a.v[j];
	}
	if (@parts > 0) {
		all[0] = all[1] = 0.0f;
		FULL EACH(k, 2) FULL EACH(h, 16) s[k][h] = 0.0f;
		EACH(r, @parts) {
			FULL EACH(h, 8) {
				Four a = LD4(from + r * (BEND * WB * 128) + 16 * h);
				FULL EACH(j, 4) s[j / 2][h + j % 2 * 8] += a.v[j];
			}
			FULL EACH(k, 2) all[k] += i0[(net * @parts + r) * SIZE + OWN + 8 * block + q + 4 * k];
		}
		FULL EACH(k, 2) {
			float after = 0.0f;
			FULL EACH(h, 16) {
				after += s[k][15 - h] * (1.0f / LIFT);
				float mean = i3[2 * (16 * c + 15 - h)], one = i3[2 * (16 * c + 15 - h) + 1];
				s[k][15 - h] = by * one * (after - mean * all[k]);
			}
		}
		FULL EACH(h, 8) {
			Four m = LD4(o1 + at + 16 * h), v = LD4(o2 + at + 16 * h), a;
			FULL EACH(j, 4) {
				float& to = w[j / 2][h + j % 2 * 8];
				a.v[j] = to = adam(m.v[j], v.v[j], to, s[j / 2][h + j % 2 * 8], fbits(@bend), fbits(@fall), fbits(@root));
			}
			*(Four*)(o0 + at + 16 * h) = a;
			*(Four*)(o1 + at + 16 * h) = m;
			*(Four*)(o2 + at + 16 * h) = v;
		}
	}
	FULL EACH(k, 2) {
		float sum = 0.0f, mean = 0.0f;
		uint words[8];
		FULL EACH(i, 8) {
			float v[2];
			FULL EACH(j, 2) {
				float a = i3[2 * (16 * c + 2 * i + j) + 1] * w[k][2 * i + j];
				sum += a;
				mean += i3[2 * (16 * c + 2 * i + j)] * a;
				v[j] = sum;
			}
			words[i] = half2(v[0], v[1]);
		}
		int unit = 8 * block + q + 4 * k, now = int(mean * -WHOLE);
		int* to = o4 + (col * WB + block) / 2 * 128 + block % 2 * 2 + 16 * (q + 4 * k);
		FULL EACH(i, 4) {
			to[4 * i] = int(words[i]);
			to[4 * i + 1] = int(words[i + 4]);
		}
		int* old = o5 + (@bent + col) * (8 * WB) + unit;
		atomicAdd(o5 + net * (8 * WB) + unit, now - *old);
		*old = now;
	}
#endif
";

/// The rows in an order for each network, which `@low` and `@high` choose: the
/// numbers below a power of two, stirred, as often as it takes to get to one
/// that there is.
pub(super) const SHUFFLE: &str = "
	if (gid >= uint(@nets) * uint(@rows)) return;
	uint net = gid / uint(@rows), v = gid % uint(@rows), n = uint(@rows);
	int bits = 2;
	while (bits < 31 && 1u << bits < n) bits++;
	int low = bits / 2;
	uint a = (1u << low) - 1u, b = (1u << (bits - low)) - 1u;
	do {
		uint l = v & a, r = v >> low, key = uint(@low) + net * 0x9e3779b9u;
		EACH(i, 4) {
			l ^= mix(r + key) & a;
			key = key * 0x915f77f5u + uint(@high);
			r ^= mix(l + key) & b;
			key = key * 0x915f77f5u + uint(@high);
		}
		v = r << low | l;
	} while (v >= n);
	o0[gid] = int(v);
";
pub(super) const MIX: &str = "
DECL uint mix(uint x) {
	x = (x ^ x >> 16) * 0x45d9f3bu;
	x = (x ^ x >> 15) * 0x2c1b3c6du;
	return x ^ x >> 14;
}
";

/// The columns whose bends a group moves.
fn columns(s: &Sizes) -> usize {
    (super::shape::THREADS / (s.hidden[0] / 2)).min(4)
}

/// The groups that move those of a network.
pub(super) fn groups(s: &Sizes) -> usize {
    s.bend.div_ceil(columns(s))
}

pub(super) fn helps(s: &Sizes) -> [String; 2] {
    let widest = s.hidden.iter().max().copied().unwrap_or(0);
    let own = format!(
        "#define WIDEST {widest}\n#define WB {}\n#define BIASES {}\n#define OWN {}\n#define COLUMNS {}\n",
        s.hidden[0] / 8,
        s.size - s.own - s.hidden[s.hidden.len() - 1] * s.answers.next_multiple_of(8),
        s.own,
        columns(s),
    );
    [own, TURN.into()]
}

pub(super) fn body(s: &Sizes) -> String {
    let mut wide = s.hidden.clone();
    wide.sort_unstable();
    wide.dedup();
    let turns: String = (wide.iter().map(|h| h / 8))
        .map(|b| {
            format!(
                "if (wide == {b}) turn_<{b}>(t, int(tid), g, o0 + at, o1 + at, o3 + at, x0, x1, gram, power, part, \
                 many, @parts, by, rate, keep);\n\t\t"
            )
        })
        .collect();
    MOVE.replace("TURNS", turns.trim_end())
}

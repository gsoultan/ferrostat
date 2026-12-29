//! Small networks taken through a step whole.
//!
//! A step of a small network is a few dozen products of small matrices, each
//! of which takes a GPU less time than it takes to start one after another. So
//! here a group of threads takes some rows through a network and back, with
//! what lies between the layers in memory of its own, and one kernel does what
//! `nets` else does layer by layer. Another sums up what the groups found.

use super::dialect::{Ty, GROUP};
use super::mem::Mem;
use super::nets::{HELP, KNOTS};
use super::text::{source, Text};
use super::Driver;
use crate::error::Result;
use std::fmt::Write as _;
use std::sync::Arc;

/// The widest layer that is taken whole. Libraries are faster for wider ones.
const WIDEST: usize = 64;
/// The fewest rows a group takes at a time, and about how many it takes in all.
const FEWEST: usize = 8;
const ROWS: usize = 256;
/// The most fours of numbers that a thread sums up for itself.
const OWN: usize = 96;

/// Networks and what they learn from.
pub(super) struct Shape<'a> {
    pub columns: usize,
    /// The networks in which columns bend, those columns and all their knots.
    pub bent: usize,
    pub bend: usize,
    pub cells: usize,
    pub outs: &'a [usize],
    pub kind: usize,
    pub batch: usize,
    pub networks: usize,
}

/// The kernels for networks of one shape.
pub(super) struct Whole {
    pub step: u64,
    pub sum: u64,
    /// The rows that a group takes.
    pub rows: usize,
    /// A network's weights but for those of pieces, rounded up to fours.
    pub size: usize,
    /// The gradient by those, for each group.
    pub parts: Mem,
}

/// Buffers: the sums of the slopes by weights and by the values at knots; the
/// table, the rows told, lines, weights, values at knots, where columns' knots
/// start, targets.
///
/// Whatever has a number for each row has it in fours of rows, so that a thread
/// works out four numbers of each of four rows from what it reads once: a GPU
/// multiplies faster than it reads. Rows there are not have no slopes.
const START: &str = "
	int own = int(tid), net = int(bid) / @parts, group = int(bid) % @parts;
	int start = group * $ROWS, end = least_(@rows, start + $ROWS);
	for (int from = start; from < end; from += $R) {
		int many = end - from, of = @first + net * @each + from;
		for (int i = own; i < $D * $Q; i += GROUP) {
			int c = i / $Q;
			V4 u;
			EACH(b, 4) {
				int row = 4 * (i % $Q) + b;
				float v = i0[i1[of + (row < many ? row : 0)] * $D + c];
				if (net >= $BENT || c >= $BEND) {
					int k = least_(int(v), KNOTS - 2), line = ((net < $BENT ? 0 : $D) + c) * KNOTS + k;
					v = i2[line] + (v - float(k)) * (i2[line + 1] - i2[line]);
				}
				u[b] = v;
			}
			x[i] = u;
		}
		SYNC;
";

/// The first layer, `$H` wide.
const FIRST: &str = "
		for (int i = own; i < $V * $Q; i += GROUP) {
			int v = 4 * (i / $Q), r = i % $Q, w = net * $SIZE + v, c = 0;
			V4 z[4], by = LOAD4(i3, w + $D * $H);
			EACH(j, 4) z[j] = all4(by[j]);
			if (net < $BENT) for (; c < $BEND; c++) {
				V4 u = x[c * $Q + r];
				EACH(b, 4) {
					int k = int(u[b]), at = (net * $CELLS + i5[c] + k) * $H + v;
					V4 l = LOAD4(i4, at), m = LOAD4(i4, at + $H);
					EACH(j, 4) z[j][b] += l[j] + (u[b] - float(k)) * (m[j] - l[j]);
				}
			}
			for (; c < $D; c++) {
				V4 u = x[c * $Q + r];
				by = LOAD4(i3, w + c * $H);
				EACH(j, 4) z[j] = mad4(z[j], by[j], u);
			}
			EACH(j, 4) {
				V4 g = gate4(z[j]), y = mul4(z[j], g);
				y0[(v + j) * $Q + r] = y;
				s0[(v + j) * $Q + r] = slope4(g, y);
			}
		}
		SYNC;
";

/// Layer `$L`, `$H` wide, from layer `$B`, `$P` wide.
const AHEAD: &str = "
		for (int i = own; i < $V * $Q; i += GROUP) {
			int v = 4 * (i / $Q), r = i % $Q, w = $AT + net * $SIZE + v;
			V4 z[4], by = LOAD4(i3, w + $P * $H);
			EACH(j, 4) z[j] = all4(by[j]);
			EACH(c, $P) {
				V4 u = y$B[c * $Q + r];
				by = LOAD4(i3, w + c * $H);
				EACH(j, 4) z[j] = mad4(z[j], by[j], u);
			}
			EACH(j, 4) {
				V4 g = gate4(z[j]), y = mul4(z[j], g);
				y$L[(v + j) * $Q + r] = y;
				s$L[(v + j) * $Q + r] = slope4(g, y);
			}
		}
		SYNC;
";

/// The answers, `$O` of them, from layer `$B`, the loss's slopes by them, the
/// gradient by the weights between and the slopes by the sums of layer `$B`.
const LAST: &str = "
		for (int i = own; i < $O * $Q; i += GROUP) {
			int r = i % $Q, w = $AT + net * $SIZE + i / $Q;
			V4 z = all4(i3[w + $P * $O]);
			EACH(c, $P) z = mad4(z, i3[w + c * $O], y$B[c * $Q + r]);
			e[i] = z;
		}
		SYNC;
		for (int r = own; r < $Q; r += GROUP) {
			V4 v[$O];
			EACH(j, $O) v[j] = e[j * $Q + r];
			EACH(b, 4) {
				int row = 4 * r + b, y = i6[i1[of + (row < many ? row : 0)]];
				float by = row < many ? 1.0f / float(@rows) : 0.0f;
#if KIND == 0
				v[0][b] = 2.0f * (v[0][b] - fbits(y)) * by;
#elif KIND == 1
				v[0][b] = (exp(v[0][b]) - fbits(y)) * by;
#else
				float top = v[0][b], all = 0.0f;
				EACH(j, $O) top = v[j][b] > top ? v[j][b] : top;
				EACH(j, $O) all += exp(v[j][b] - top);
				EACH(j, $O) v[j][b] = (exp(v[j][b] - top) / all - (j == y ? 1.0f : 0.0f)) * by;
#endif
			}
			EACH(j, $O) e[j * $Q + r] = v[j];
		}
		SYNC;
		for (int i = own, n = 0; i < ($P + 1) * $O; i += GROUP, n++) {
			int c = i / $O, j = i % $O;
			EACH(r, $Q) h[n] = dot4(h[n], c < $P ? y$B[c * $Q + r] : all4(1.0f), e[j * $Q + r]);
		}
		for (int i = own; i < ($P / 4) * $Q; i += GROUP) {
			int c = 4 * (i / $Q), r = i % $Q, w = $AT + net * $SIZE + c * $O;
			V4 t[4];
			EACH(b, 4) t[b] = all4(0.0f);
			EACH(j, $O) {
				V4 u = e[j * $Q + r];
				EACH(b, 4) t[b] = mad4(t[b], i3[w + b * $O + j], u);
			}
			EACH(b, 4) s$B[(c + b) * $Q + r] = mul4(t[b], s$B[(c + b) * $Q + r]);
		}
		SYNC;
";

/// The gradient by the biases of layer `$L`.
const BIAS: &str = "
		for (int i = own; i < $V; i += GROUP) {
			EACH(r, $Q) EACH(j, 4) a$L[j] = dot4(a$L[j], all4(1.0f), s$L[(4 * i + j) * $Q + r]);
		}
";

/// That by its weights, and the slopes by the sums of layer `$B`.
const BACK: &str = "
		for (int i = own, n = 0; i < ($P / 4) * $V; i += GROUP, n += 4) {
			int c = 4 * (i / $V), v = 4 * (i % $V);
			EACH(r, $Q) {
				V4 u[4];
				EACH(j, 4) u[j] = s$L[(v + j) * $Q + r];
				EACH(b, 4) {
					V4 y = y$B[(c + b) * $Q + r];
					EACH(j, 4) g$L[n + b][j] = dot4(g$L[n + b][j], y, u[j]);
				}
			}
		}
		for (int i = own; i < ($P / 4) * $Q; i += GROUP) {
			int c = 4 * (i / $Q), r = i % $Q, w = $AT + net * $SIZE + c * $H;
			V4 t[4];
			EACH(b, 4) t[b] = all4(0.0f);
			EACH(v, $V) {
				V4 u[4];
				EACH(j, 4) u[j] = s$L[(4 * v + j) * $Q + r];
				EACH(b, 4) {
					V4 by = LOAD4(i3, w + b * $H + 4 * v);
					EACH(j, 4) t[b] = mad4(t[b], by[j], u[j]);
				}
			}
			EACH(b, 4) s$B[(c + b) * $Q + r] = mul4(t[b], s$B[(c + b) * $Q + r]);
		}
		SYNC;
";

/// The gradient by the first layer's weights and by the values at knots.
const END: &str = "
		for (int i = own, n = 0; i < $D * $V; i += GROUP, n++) {
			int c = i / $V, v = 4 * (i % $V);
			if (net < $BENT && c < $BEND) continue;
			EACH(r, $Q) {
				V4 u = x[c * $Q + r];
				EACH(j, 4) g0[n][j] = dot4(g0[n][j], u, s0[(v + j) * $Q + r]);
			}
		}
		if (net < $BENT) for (int i = own, n = 0; i < $BEND * $V; i += GROUP, n += KNOTS) {
			int c = i / $V, v = 4 * (i % $V);
			EACH(r, $Q) {
				V4 u = x[c * $Q + r], t[4];
				EACH(j, 4) t[j] = s0[(v + j) * $Q + r];
				EACH(b, 4) {
					int k = int(u[b]);
					float y = u[b] - float(k);
					EACH(j, 4) {
						cell[n + k][j] += (1.0f - y) * t[j][b];
						cell[n + k + 1][j] += y * t[j][b];
					}
				}
			}
		}
		SYNC;
	}
	int part = int(bid);
	if (net < $BENT) for (int i = own, n = 0; i < $BEND * $V; i += GROUP, n += KNOTS) {
		int c = i / $V, at = (part * $CELLS + i5[c]) * $H + 4 * (i % $V);
		EACH(k, i5[c + 1] - i5[c]) STORE4(o1, at + k * $H, cell[n + k]);
	}
";

/// Buffers: gradient; its parts, layers.
const SUM: &str = "
	int size = @size, all = int(gid) / size, own = int(gid) % size, at = own, l = 0;
	if (all >= @nets) return;
	while (l < @layers && at >= i1[3 * l + 1] * i1[3 * l + 2]) {
		at -= i1[3 * l + 1] * i1[3 * l + 2];
		l++;
	}
	if (l == @layers) return;
	float s = 0.0f;
	EACH(q, @parts) s += i0[(all * @parts + q) * size + own];
	o0[i1[3 * l] + all * i1[3 * l + 1] * i1[3 * l + 2] + at] = s;
";

/// `text` with numbers for the names that follow a `$`. The longer of two
/// names that begin alike comes first.
fn fill(text: &str, names: &[(&str, usize)]) -> String {
    let mut s = text.to_owned();
    for (name, v) in names {
        s = s.replace(&format!("${name}"), &v.to_string());
    }
    s
}

/// The rows a group takes in all and what it runs, if it has room for them.
fn text(s: &Shape<'_>, room: usize) -> Option<(usize, String)> {
    let (&answers, hidden) = s.outs.split_last()?;
    let first = *hidden.first()?;
    if answers > WIDEST || hidden.iter().any(|h| h % 4 != 0 || *h > WIDEST) {
        return None;
    }
    let row = s.columns + 2 * hidden.iter().sum::<usize>() + answers;
    let r = (room / row).min(ROWS) / 4 * 4;
    let mine = (s.bend * first / 4).div_ceil(GROUP) * KNOTS;
    let inputs = std::iter::once(s.columns).chain(hidden.iter().copied());
    // The fours that a thread sums up of each layer's gradient.
    let sums: Vec<usize> = (inputs.clone().zip(hidden).enumerate())
        .map(|(l, (p, h))| match l {
            0 => (p * h / 4).div_ceil(GROUP),
            _ => (p * h / 16).div_ceil(GROUP) * 4,
        })
        .collect();
    if r < FEWEST || sums.iter().sum::<usize>() + mine > OWN {
        return None;
    }
    // As many rows for each group, but for the last.
    let groups = (s.batch / ROWS).max(1);
    let rows = s.batch.div_ceil(groups).next_multiple_of(r);
    let all: [(&str, usize); 9] = [
        ("ROWS", rows),
        ("BENT", s.bent),
        ("BEND", s.bend),
        ("CELLS", s.cells),
        ("D", s.columns),
        ("R", r),
        ("Q", r / 4),
        ("O", answers),
        ("H", first),
    ];
    let last = *hidden.last()?;
    let mut t = String::from("\n");
    // Writing to a string does not fail.
    let _ = writeln!(t, "\tSHARED V4 x[{}];", r / 4 * s.columns);
    let _ = writeln!(t, "\tSHARED V4 e[{}];", r / 4 * answers);
    let count = ((last + 1) * answers).div_ceil(GROUP);
    let _ = writeln!(t, "\tfloat h[{count}];\n\tEACH(i, {count}) h[i] = 0.0f;");
    for (l, (h, n)) in hidden.iter().zip(&sums).enumerate() {
        let _ = writeln!(
            t,
            "\tSHARED V4 y{l}[{0}];\n\tSHARED V4 s{l}[{0}];",
            r / 4 * h
        );
        let _ = writeln!(
            t,
            "\tV4 a{l} = all4(0.0f), g{l}[{n}];\n\tEACH(i, {n}) g{l}[i] = a{l};"
        );
    }
    let mine = mine.max(1);
    let _ = writeln!(
        t,
        "\tV4 cell[{mine}];\n\tEACH(i, {mine}) cell[i] = all4(0.0f);"
    );
    t += START;
    // Where the layers' weights start, for all networks and in a part.
    let (mut at, mut own) = (0, 0);
    let mut back = Vec::new();
    let mut end = String::new();
    for (l, (p, h)) in inputs.zip(s.outs).enumerate() {
        let size = (p + 1) * h;
        let names = [
            ("SIZE", size),
            ("AT", at),
            ("L", l),
            ("B", l.max(1) - 1),
            ("P", p),
            ("V", h / 4),
            ("H", *h),
        ];
        // The names of `all` that others begin with are filled in first.
        let fill = |text: &str| fill(&fill(text, &all[..8]), &names);
        let to = format!("part * $WIDE + {own}");
        // Writing to a string does not fail.
        let _ = if l == hidden.len() {
            t += &fill(LAST);
            writeln!(
                end,
                "\tfor (int i = own, n = 0; i < {size}; i += GROUP, n++) o0[{to} + i] = h[n];"
            )
        } else {
            t += &fill(if l == 0 { FIRST } else { AHEAD });
            back.push(fill(BIAS) + &if l > 0 { fill(BACK) } else { fill(END) });
            let v = h / 4;
            let _ = writeln!(
                end,
                "\tif (own < {v}) STORE4(o0, {to} + {} + 4 * own, a{l});",
                p * h
            );
            if l == 0 {
                writeln!(
                    end,
                    "\tfor (int i = own, n = 0; i < {}; i += GROUP, n++) STORE4(o0, {to} + 4 * i, g0[n]);",
                    p * v
                )
            } else {
                writeln!(
                    end,
                    "\tfor (int i = own, n = 0; i < {}; i += GROUP, n += 4) EACH(b, 4) \
                     STORE4(o0, {to} + (4 * (i / {v}) + b) * {h} + 4 * (i % {v}), g{l}[n + b]);",
                    p / 4 * v
                )
            }
        };
        at += s.networks * size;
        own += size;
    }
    t.extend(back.into_iter().rev());
    t += &fill(&end, &[("WIDE", own.next_multiple_of(4))]);
    Some((rows, fill(&t, &all)))
}

impl Whole {
    /// The kernels for networks of that shape, if they are small enough.
    pub fn new(dev: &Arc<dyn Driver>, s: &Shape<'_>) -> Result<Option<Self>> {
        use Ty::{F, I};
        let d = dev.dialect();
        let Some((rows, body)) = text(s, d.room()) else {
            return Ok(None);
        };
        let consts = format!("#define KNOTS {KNOTS}\n#define KIND {}\n", s.kind);
        let step = dev.compile(&source(
            d,
            &[&consts, HELP],
            &Text {
                outs: &[F, F],
                ins: &[F, I, F, F, F, I, I],
                params: &["rows", "first", "each", "parts"],
                body: &body,
            },
        ))?;
        let sum = dev.compile(&source(
            d,
            &[],
            &Text {
                outs: &[F],
                ins: &[F, I],
                params: &["nets", "parts", "size", "layers"],
                body: SUM,
            },
        ))?;
        let inputs = std::iter::once(&s.columns).chain(s.outs);
        let size: usize = inputs.zip(s.outs).map(|(p, h)| (p + 1) * h).sum();
        let size = size.next_multiple_of(4);
        let parts = s.networks * s.batch.div_ceil(rows);
        Ok(Some(Self {
            step,
            sum,
            rows,
            size,
            parts: Mem::new(dev, parts * size)?,
        }))
    }
}

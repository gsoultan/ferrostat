//! Small networks taken through a step whole.
//!
//! A step of a small network is a few dozen products of small matrices, each
//! of which takes a GPU less time than it takes to start one after another. So
//! here a group of threads takes some rows through a network and back, with
//! what lies between the layers in memory of its own, and one kernel does what
//! `nets` else does layer by layer.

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
/// multiplies faster than it reads. It asks for much at once (`ALL`), for a
/// GPU waits for each read as long as it takes to work out what a few dozen
/// bring. Rows there are not have no slopes.
const START: &str = "
	int own = int(tid), net = int(bid) / @parts, group = int(bid) % @parts;
	int start = group * $ROWS, end = least_(@rows, start + $ROWS);
	for (int from = start; from < end; from += $R) {
		int many = end - from, of = @first + net * @each + from;
		for (int i = own; i < $D * $Q; i += GROUP) {
			int c = i / $Q;
			V4 u;
			int row[4];
			ALL(b, 4) {
				row[b] = 4 * (i % $Q) + b;
				row[b] = i1[of + (row[b] < many ? row[b] : 0)];
			}
			ALL(b, 4) u[b] = i0[row[b] * $D + c];
			if (net >= $BENT || c >= $BEND) {
				V4 l, m;
				ALL(b, 4) {
					row[b] = least_(int(u[b]), KNOTS - 2);
					int line = ((net < $BENT ? 0 : $D) + c) * KNOTS + row[b];
					l[b] = i2[line];
					m[b] = i2[line + 1];
				}
				ALL(b, 4) u[b] = l[b] + (u[b] - float(row[b])) * (m[b] - l[b]);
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
				V4 u = x[c * $Q + r], l[4], m[4];
				int from = (net * $CELLS + i5[c]) * $H + v;
				ALL(b, 4) {
					int k = int(u[b]);
					u[b] -= float(k);
					l[b] = LOAD4(i4, from + k * $H);
					m[b] = LOAD4(i4, from + k * $H + $H);
				}
				ALL(b, 4) ALL(j, 4) z[j][b] += l[b][j] + u[b] * (m[b][j] - l[b][j]);
			}
			for (; c + 4 <= $D; c += 4) {
				V4 u[4], w4[4];
				ALL(k, 4) {
					u[k] = x[(c + k) * $Q + r];
					w4[k] = LOAD4(i3, w + (c + k) * $H);
				}
				ALL(k, 4) ALL(j, 4) z[j] = mad4(z[j], w4[k][j], u[k]);
			}
			for (; c < $D; c++) {
				V4 u = x[c * $Q + r];
				by = LOAD4(i3, w + c * $H);
				ALL(j, 4) z[j] = mad4(z[j], by[j], u);
			}
			ALL(j, 4) {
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
			for (int c = 0; c < $P; c += $N) {
				V4 u[$N], w4[$N];
				ALL(k, $N) {
					u[k] = y$B[(c + k) * $Q + r];
					w4[k] = LOAD4(i3, w + (c + k) * $H);
				}
				ALL(k, $N) ALL(j, 4) z[j] = mad4(z[j], w4[k][j], u[k]);
			}
			ALL(j, 4) {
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
			for (int c = 0; c < $P; c += $N) {
				V4 u[$N];
				float by[$N];
				ALL(k, $N) {
					u[k] = y$B[(c + k) * $Q + r];
					by[k] = i3[w + (c + k) * $O];
				}
				ALL(k, $N) z = mad4(z, by[k], u[k]);
			}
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
			V4 u[$Q], t[$Q];
			ALL(r, $Q) {
				u[r] = c < $P ? y$B[c * $Q + r] : all4(1.0f);
				t[r] = e[j * $Q + r];
			}
			float sum = 0.0f;
			ALL(r, $Q) sum = dot4(sum, u[r], t[r]);
			h[n] += sum;
		}
		for (int i = own; i < ($P / 4) * $Q; i += GROUP) {
			int c = 4 * (i / $Q), r = i % $Q, w = $AT + net * $SIZE + c * $O;
			V4 t[4];
			EACH(b, 4) t[b] = all4(0.0f);
			EACH(j, $O) {
				V4 u = e[j * $Q + r], by;
				ALL(b, 4) by[b] = i3[w + b * $O + j];
				ALL(b, 4) t[b] = mad4(t[b], by[b], u);
			}
			ALL(b, 4) s$B[(c + b) * $Q + r] = mul4(t[b], s$B[(c + b) * $Q + r]);
		}
		SYNC;
";

/// The gradient by the biases of layer `$L`.
const BIAS: &str = "
		for (int i = own; i < $V; i += GROUP) {
			V4 u[4 * $Q];
			ALL(k, 4 * $Q) u[k] = s$L[4 * i * $Q + k];
			ALL(k, 4 * $Q) a$L[k / $Q] = dot4(a$L[k / $Q], all4(1.0f), u[k]);
		}
";

/// That by its weights, and the slopes by the sums of layer `$B`.
const BACK: &str = "
		for (int i = own, n = 0; i < ($P / 4) * $V; i += GROUP, n += 4) {
			int c = 4 * (i / $V), v = 4 * (i % $V);
			V4 sum[4];
			ALL(b, 4) sum[b] = all4(0.0f);
			for (int r = 0; r < $Q; r += 2) {
				V4 u[8], y[8];
				ALL(k, 8) {
					u[k] = s$L[(v + k / 2) * $Q + r + k % 2];
					y[k] = y$B[(c + k / 2) * $Q + r + k % 2];
				}
				ALL(k, 8) ALL(j, 4) sum[k / 2][j] = dot4(sum[k / 2][j], y[k], u[2 * j + k % 2]);
			}
			ALL(b, 4) g$L[n + b] = mad4(g$L[n + b], 1.0f, sum[b]);
		}
		for (int i = own; i < ($P / 4) * $Q; i += GROUP) {
			int c = 4 * (i / $Q), r = i % $Q, w = $AT + net * $SIZE + c * $H;
			V4 t[4];
			EACH(b, 4) t[b] = all4(0.0f);
			for (int v = 0; v < $V; v += $M) {
				V4 u[4 * $M], by[4 * $M];
				ALL(k, 4 * $M) {
					u[k] = s$L[(4 * v + k) * $Q + r];
					by[k] = LOAD4(i3, w + k % 4 * $H + 4 * (v + k / 4));
				}
				ALL(k, 4 * $M) ALL(j, 4) t[k % 4] = mad4(t[k % 4], by[k][j], u[k / 4 * 4 + j]);
			}
			ALL(b, 4) s$B[(c + b) * $Q + r] = mul4(t[b], s$B[(c + b) * $Q + r]);
		}
		SYNC;
";

/// The gradient by the first layer's weights and by the values at knots.
const END: &str = "
		for (int i = own, n = 0; i < $D * $V; i += GROUP, n++) {
			int c = i / $V, v = 4 * (i % $V);
			if (net < $BENT && c < $BEND) continue;
			V4 sum = all4(0.0f);
			for (int r = 0; r < $Q; r += 2) {
				V4 u[2], t[8];
				ALL(b, 2) u[b] = x[c * $Q + r + b];
				ALL(k, 8) t[k] = s0[(v + k / 2) * $Q + r + k % 2];
				ALL(k, 8) sum[k / 2] = dot4(sum[k / 2], u[k % 2], t[k]);
			}
			g0[n] = mad4(g0[n], 1.0f, sum);
		}
		if (net < $BENT) for (int i = own, n = 0; i < $BEND * $V; i += GROUP, n += KNOTS) {
			int c = i / $V, v = 4 * (i % $V);
			EACH(r, $Q) {
				V4 u = x[c * $Q + r], t[4];
				ALL(j, 4) t[j] = s0[(v + j) * $Q + r];
				ALL(b, 4) {
					int k = int(u[b]);
					float y = u[b] - float(k);
					V4 l = cell[n + k], m = cell[n + k + 1];
					ALL(j, 4) {
						l[j] += (1.0f - y) * t[j][b];
						m[j] += y * t[j][b];
					}
					cell[n + k] = l;
					cell[n + k + 1] = m;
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
    let r = (room / row).min(ROWS) / 8 * 8;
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
            // Of what comes in fours or eights, how many are read at once.
            ("N", if p % 8 == 0 { 8 } else { 4 }),
            ("M", if h % 8 == 0 { 2 } else { 1 }),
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
        let inputs = std::iter::once(&s.columns).chain(s.outs);
        let size: usize = inputs.zip(s.outs).map(|(p, h)| (p + 1) * h).sum();
        let size = size.next_multiple_of(4);
        let parts = s.networks * s.batch.div_ceil(rows);
        Ok(Some(Self {
            step,
            rows,
            size,
            parts: Mem::new(dev, parts * size)?,
        }))
    }
}

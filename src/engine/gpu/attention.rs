//! Attention without the matrix of its scores, after FlashAttention.
//!
//! A group of the forward kernel computes a tile of query rows of one
//! head. It walks the keys in blocks, holds each block of keys and then of
//! values in shared memory, and keeps every row's largest score, sum and
//! result, scaled again as the largest score grows. The rows are spread
//! over the threads, several to a row, which keep their sums in registers.
//!
//! The backward kernel is one launch of two kinds of groups, so that no
//! two groups write one gradient. A key group holds a block of keys and
//! values and walks the queries of every head that reads them; a query
//! group holds a tile of queries and walks the keys. Both find the weights
//! again from the logarithms that the forward kernel kept.
//!
//! Scores are in base 2: the queries are scaled by log₂ e, so that the
//! softmax is `exp2` of their differences.

use super::dialect::{Dialect, Ty, GROUP};
use super::gen::{line, Gen, Launch, Slot, Walk};
use crate::engine::attn::{Attn, Sizes};
use crate::engine::backend::Kernel;

const LEAST: &str = "fbits(0xff800000u)";
const LOG2E: &str = "1.44269504f";
const LN2: &str = "0.693147181f";

/// The rows and columns of a block of scores.
#[derive(Clone, Copy)]
struct Tile {
    rows: usize,
    cols: usize,
}

/// The tile with the most scores whose shared memory, `need` floats, fits,
/// and the squarest of those. More than `max_rows` would be idle.
fn pick(max_rows: usize, room: usize, need: impl Fn(usize, usize) -> usize) -> Option<Tile> {
    let mut best: Option<Tile> = None;
    for rows in [64, 32, 16, 8, 4] {
        if rows > max_rows.next_power_of_two().max(4) {
            continue;
        }
        for cols in [64, 32, 16, 8] {
            let of = |t: Tile| (t.rows * t.cols, t.rows.min(t.cols));
            let t = Tile { rows, cols };
            if need(rows, cols) <= room && best.is_none_or(|b| of(t) > of(b)) {
                best = Some(t);
            }
        }
    }
    best
}

/// How the threads share a tile of scores: thread `(a, b)` computes the
/// `tr × tc` scores of rows `a, a + gr, …` and columns `b, b + gc, …`.
#[derive(Clone, Copy)]
struct Scores {
    cols: usize,
    tr: usize,
    tc: usize,
    gr: usize,
    gc: usize,
}

impl Scores {
    fn new(t: Tile) -> Self {
        let (mut tr, mut tc) = (1, 1);
        while tr * tc * GROUP < t.rows * t.cols {
            if tr <= tc && tr < t.rows || tc >= t.cols {
                tr *= 2;
            } else {
                tc *= 2;
            }
        }
        Self {
            cols: t.cols,
            tr,
            tc,
            gr: t.rows / tr,
            gc: t.cols / tc,
        }
    }

    /// Declares the place of the thread.
    fn declare(&self, g: &mut Gen) {
        line!(
            g,
            "int a = int(tid) / {}, b = int(tid) % {};",
            self.gc,
            self.gc
        );
        line!(g, "bool act = int(tid) < {};", self.gr * self.gc);
    }

    /// `acc += rows · colsᵀ`, of blocks at places of `sh`, with rows of
    /// `width` elements and a gap of one.
    fn dot(&self, g: &mut Gen, rows: usize, cols: usize, width: usize, acc: &str) {
        line!(g, "for (int dd = 0; dd < {width}; dd++) {{");
        for i in 0..self.tr {
            line!(
                g,
                "\tfloat x{i} = sh[{rows} + (a + {}) * {} + dd];",
                i * self.gr,
                width + 1
            );
        }
        for j in 0..self.tc {
            line!(
                g,
                "\tfloat y{j} = sh[{cols} + (b + {}) * {} + dd];",
                j * self.gc,
                width + 1
            );
        }
        for i in 0..self.tr {
            for j in 0..self.tc {
                let e = i * self.tc + j;
                line!(g, "\t{acc}[{e}] = fma(x{i}, y{j}, {acc}[{e}]);");
            }
        }
        g.push("}");
    }

    /// Writes the thread's values `v` to the block at `off`.
    fn store(&self, g: &mut Gen, v: &str, off: usize) {
        g.push("if (act) {");
        for i in 0..self.tr {
            for j in 0..self.tc {
                let (r, c, e) = (i * self.gr, j * self.gc, i * self.tc + j);
                line!(
                    g,
                    "\tsh[{off} + (a + {r}) * {} + b + {c}] = {v}[{e}];",
                    self.cols
                );
            }
        }
        g.push("}");
    }
}

/// How the threads share a product of `rows × inner` scores and a block of
/// `inner × width`: a thread sums the `tr × td` elements of rows `r, r +
/// gr, …` and columns `d, d + gd, …` in the array `name`.
struct Sums<'a> {
    name: &'a str,
    rows: usize,
    width: usize,
    inner: usize,
    gr: usize,
    gd: usize,
    tr: usize,
    td: usize,
}

impl<'a> Sums<'a> {
    fn new(name: &'a str, rows: usize, width: usize, inner: usize) -> Self {
        let gd = width.next_power_of_two().min(16);
        let gr = GROUP / gd;
        Self {
            name,
            rows,
            width,
            inner,
            gr,
            gd,
            tr: rows.div_ceil(gr).max(1),
            td: width.div_ceil(gd).max(1),
        }
    }

    fn declare(&self, g: &mut Gen) {
        let (n, name) = (self.tr * self.td, self.name);
        line!(g, "float {name}[{n}];");
        line!(g, "for (int t = 0; t < {n}; t++) {name}[t] = 0.0f;");
        line!(
            g,
            "int {name}r = int(tid) / {}, {name}d = int(tid) % {};",
            self.gd,
            self.gd
        );
        line!(g, "bool {name}on = {name}r < {};", self.rows);
    }

    /// Adds the scores at `off`, in rows `stride` apart, times the block at
    /// `y`.
    fn add(&self, g: &mut Gen, off: usize, stride: usize, y: usize) {
        let name = self.name;
        line!(
            g,
            "if ({name}on) for (int c = 0; c < {}; c++) {{",
            self.inner
        );
        for i in 0..self.tr {
            line!(
                g,
                "\tfloat x{i} = sh[{off} + ({name}r + {}) * {stride} + c];",
                i * self.gr
            );
        }
        for t in 0..self.td {
            let col = format!("{name}d + {}", t * self.gd);
            let at = format!("sh[{y} + c * {} + {col}]", self.width + 1);
            if self.width.is_multiple_of(self.gd) {
                line!(g, "\tfloat y{t} = {at};");
            } else {
                line!(g, "\tfloat y{t} = {col} < {} ? {at} : 0.0f;", self.width);
            }
        }
        for i in 0..self.tr {
            for t in 0..self.td {
                let e = i * self.td + t;
                line!(g, "\t{name}[{e}] = fma(x{i}, y{t}, {name}[{e}]);");
            }
        }
        g.push("}");
    }

    /// Writes the sums times `mul`, for rows from `x0` on below `limit`, to
    /// the output from `base` on.
    fn write(&self, g: &mut Gen, x0: &str, limit: &str, base: &str, mul: &str) {
        let name = self.name;
        line!(g, "if ({name}on) {{");
        for i in 0..self.tr {
            for t in 0..self.td {
                line!(
                    g,
                    "\t{{ int rr = {name}r + {}, x = {x0} + rr, col = {name}d + {};",
                    i * self.gr,
                    t * self.gd
                );
                line!(
                    g,
                    "\tif (x < {limit} && col < {}) o0[{base} + x * {} + col] = {name}[{}]{mul}; }}",
                    self.width,
                    self.width,
                    i * self.td + t
                );
            }
        }
        g.push("}");
    }
}

/// An input whose rows are adjacent: row `x` of problem `of` of `rows` rows.
struct Rows {
    input: usize,
    ty: Ty,
    off: String,
    of: &'static str,
    rows: &'static str,
    width: usize,
}

impl Rows {
    fn at(&self, x: &str, c: &str) -> String {
        self.ty.load(&format!(
            "i{}[{} + ({} * {} + {x}) * {} + {c}]",
            self.input, self.off, self.of, self.rows, self.width
        ))
    }

    /// Copies `n` rows from `x0` on, times `mul`, to `sh` at `off`.
    fn stage(&self, g: &mut Gen, x0: &str, n: usize, off: usize, mul: &str) {
        let (w, limit) = (self.width, self.rows);
        line!(g, "for (int e = int(tid); e < {}; e += {GROUP}) {{", n * w);
        line!(g, "\tint rr = e / {w}, c = e % {w}, x = {x0} + rr;");
        line!(
            g,
            "\tsh[{off} + rr * {} + c] = x < {limit} ? {}{mul} : 0.0f;",
            w + 1,
            self.at("x", "c")
        );
        g.push("}");
    }
}

/// What both kernels read and hide.
struct Problem {
    s: Sizes,
    q: Rows,
    k: Rows,
    v: Rows,
    /// The number of the mask's input, its places along the heads, and its
    /// steps to the next query and key.
    mask: Option<(usize, Walk, String, String)>,
    causal: Option<String>,
}

impl Problem {
    fn new(g: &mut Gen, k: &Kernel, a: &Attn, s: Sizes, kept: Ty, mask: usize) -> Self {
        let mut rows = |input: usize, ty, of, rows, width| Rows {
            input,
            ty,
            off: g.p(k.views[input].offset),
            of,
            rows,
            width,
        };
        let q = rows(0, Ty::F, "pg", "nq", s.d);
        let key = rows(1, kept, "pb", "nk", s.d);
        let v = rows(2, kept, "pb", "nk", s.dv);
        let mask = k.views.get(mask).map(|v| {
            let r = v.shape.rank();
            let lead = Walk::new(&v.shape.as_slice()[..r - 2], &[(v.offset, &v.strides)]);
            (mask, lead, g.pi(v.strides[r - 2]), g.pi(v.strides[r - 1]))
        });
        // More than this many keys are all of them, or none.
        let causal = a.causal.map(|c| {
            let (lo, hi) = (-(s.q.cast_signed()) - 1, s.k.cast_signed());
            g.pi(isize::try_from(c)
                .unwrap_or(if c < 0 { lo } else { hi })
                .clamp(lo, hi))
        });
        Self {
            s,
            q,
            k: key,
            v,
            mask,
            causal,
        }
    }

    /// Declares `mb`, where the mask of head `pg` starts.
    fn head(&self, g: &mut Gen) {
        if let Some((_, lead, ..)) = &self.mask {
            let at = g.offsets("pg", lead);
            line!(g, "int mb = {};", at[0]);
        }
    }

    /// What the mask adds to the score of query `i` and key `j`.
    fn masked(&self, g: &mut Gen, i: &str, j: &str) {
        if let Some((n, _, si, sj)) = &self.mask {
            line!(
                g,
                "if (vis) s += i{n}[mb + {i} * {si} + {j} * {sj}] * {LOG2E};"
            );
        }
    }

    fn visible(&self, i: &str, j: &str) -> String {
        match &self.causal {
            Some(c) => format!("{j} <= {i} + {c}"),
            None => "true".into(),
        }
    }

    /// Declares `hi`, the end of the keys that a tile of queries sees.
    fn end(&self, g: &mut Gen, rows: usize) {
        g.push("int hi = nk;");
        if let Some(c) = &self.causal {
            line!(g, "{{ int end = qb * {rows} + {rows};");
            line!(g, "int last = (end < nq ? end : nq) + {c};");
            g.push("hi = last < 0 ? 0 : last < hi ? last : hi; }");
        }
    }
}

pub(super) fn forward(d: Dialect, k: &Kernel, a: &Attn) -> Option<Launch> {
    let v = &k.views;
    let s = Sizes::new(
        v[0].shape.as_slice(),
        v[1].shape.as_slice(),
        v[2].shape.as_slice(),
    )
    .ok()?;
    let (dk, dv) = (s.d, s.dv);
    if dk == 0 || dv == 0 || s.q == 0 || s.k == 0 {
        return None;
    }
    let need = |r: usize, c: usize| r * (dk + 1) + c * (dk.max(dv) + 1) + r * (c + 1) + 3 * r;
    let t = pick(s.q, d.room(), need)?;
    let (br, bc) = (t.rows, t.cols);
    let per = GROUP / br;
    let (st, acc) = (Scores::new(t), Sums::new("acc", br, dv, bc));
    let nqb = s.q.div_ceil(br);
    let groups = s.heads.checked_mul(s.group)?.checked_mul(nqb)?;
    // The queries, the keys or values, the scores, and for each row what
    // its results are scaled by, its largest score and its sum.
    let kv = br * (dk + 1);
    let ps = kv + bc * (dk.max(dv) + 1);
    let scales = ps + br * (bc + 1);
    let (tops, sums) = (scales + br, scales + 2 * br);
    let kept = match a.half {
        None => Ty::F,
        Some(true) => Ty::Bf,
        Some(false) => Ty::Half,
    };
    let mut ins = vec![
        (Ty::F, Slot::In(0)),
        (kept, Slot::In(1)),
        (kept, Slot::In(2)),
    ];
    if v.len() > 3 {
        ins.push((Ty::F, Slot::In(3)));
    }
    let mut gen = Gen::new(d, &[(Ty::F, Slot::Out(0))], &ins);
    let g = &mut gen;
    let sync = d.sync();
    line!(g, "{} float sh[{}];", d.shared(), sums + br);
    line!(g, "int nq = {}, nk = {};", g.p(s.q), g.p(s.k));
    let nb = g.p(nqb);
    line!(g, "int qb = int(bid) % {nb}, pg = int(bid) / {nb};");
    line!(g, "int pb = pg / {};", g.p(s.group));
    let p = Problem::new(g, k, a, s, kept, 3);
    p.head(g);
    line!(
        g,
        "float sc = {};",
        g.pf(a.scale * std::f32::consts::LOG2_E)
    );
    line!(g, "int r = int(tid) / {per}, lane = int(tid) % {per};");
    line!(g, "float m = {LEAST}, l = 0.0f;");
    st.declare(g);
    acc.declare(g);
    p.end(g, br);
    let q0 = format!("qb * {br}");
    p.q.stage(g, &q0, br, 0, " * sc");
    line!(g, "for (int j0 = 0; j0 < hi; j0 += {bc}) {{");
    line!(g, "{sync};");
    p.k.stage(g, "j0", bc, kv, "");
    line!(g, "{sync};");
    g.push("if (act) {");
    let n = st.tr * st.tc;
    line!(g, "float sv[{n}];");
    line!(g, "for (int t = 0; t < {n}; t++) sv[t] = 0.0f;");
    st.dot(g, 0, kv, dk, "sv");
    for i in 0..st.tr {
        for j in 0..st.tc {
            line!(g, "{{ int rr = a + {}, c = b + {};", i * st.gr, j * st.gc);
            line!(g, "int i = {q0} + rr, j = j0 + c;");
            line!(g, "bool vis = i < nq && j < nk && {};", p.visible("i", "j"));
            line!(g, "float s = sv[{}];", i * st.tc + j);
            p.masked(g, "i", "j");
            line!(g, "sh[{ps} + rr * {} + c] = vis ? s : {LEAST}; }}", bc + 1);
        }
    }
    g.push("}");
    line!(g, "{sync};");
    // The row's largest score, and its weights relative to it.
    line!(g, "float mb_ = {LEAST};");
    let row = format!("sh[{ps} + r * {} + c]", bc + 1);
    line!(g, "for (int c = 0; c < {bc}; c++) mb_ = mx(mb_, {row});");
    g.push("float mn = mx(m, mb_);");
    line!(g, "float alpha = mn == {LEAST} ? 1.0f : exp2(m - mn);");
    line!(g, "{sync};");
    line!(g, "for (int c = lane; c < {bc}; c += {per}) {{");
    line!(g, "\tfloat s = {row};");
    line!(g, "\t{row} = s == {LEAST} ? 0.0f : exp2(s - mn);");
    g.push("}");
    line!(g, "if (lane == 0) sh[{scales} + r] = alpha;");
    p.v.stage(g, "j0", bc, kv, "");
    line!(g, "{sync};");
    g.push("float ls = 0.0f;");
    line!(g, "for (int c = 0; c < {bc}; c++) ls += {row};");
    g.push("l = l * alpha + ls;");
    g.push("m = mn;");
    g.push("if (accon) {");
    for i in 0..acc.tr {
        line!(g, "\t{{ float al = sh[{scales} + accr + {}];", i * acc.gr);
        let td = acc.td;
        line!(
            g,
            "\tfor (int t = 0; t < {td}; t++) acc[{} + t] *= al; }}",
            i * td
        );
    }
    g.push("}");
    acc.add(g, ps, bc + 1, kv);
    g.push("}");
    line!(g, "{sync};");
    g.push("if (lane == 0) {");
    line!(g, "\tsh[{tops} + r] = m;");
    line!(g, "\tsh[{sums} + r] = l;");
    g.push("}");
    line!(g, "{sync};");
    let inv = format!(" * (sh[{sums} + rr] > 0.0f ? 1.0f / sh[{sums} + rr] : sh[{sums} + rr])");
    acc.write(g, &q0, "nq", &format!("pg * nq * {dv}"), &inv);
    let results = s.heads.checked_mul(s.group * s.q)?.checked_mul(dv)?;
    line!(g, "if (lane == 0 && {q0} + r < nq)");
    line!(
        g,
        "\to0[{} + pg * nq + {q0} + r] = l == 0.0f ? {LEAST} : (m + log2(l)) * {LN2};",
        g.p(results)
    );
    gen.finish(groups)
}

/// Loads the logarithms of the queries from `x0` on, in base 2, to `ls`,
/// and the sums of their gradients times their results to `ds`, which the
/// threads add up in parts at `part`.
fn stats(
    g: &mut Gen,
    [o, dy]: [&Rows; 2],
    lse: &str,
    x0: &str,
    n: usize,
    [part, ls, ds]: [usize; 3],
) {
    let per = GROUP / n;
    let sync = g.d.sync();
    line!(
        g,
        "{{ int e = int(tid) / {per}, w = int(tid) % {per}, x = {x0} + e;"
    );
    g.push("float a_ = 0.0f;");
    line!(
        g,
        "if (x < nq) for (int dd = w; dd < {}; dd += {per})",
        o.width
    );
    line!(
        g,
        "\ta_ = fma({}, {}, a_);",
        dy.at("x", "dd"),
        o.at("x", "dd")
    );
    line!(g, "sh[{part} + int(tid)] = a_;");
    line!(
        g,
        "if (w == 0) sh[{ls} + e] = x < nq ? i4[{lse} + pg * nq + x] * {LOG2E} : {LEAST}; }}"
    );
    line!(g, "{sync};");
    line!(g, "for (int e = int(tid); e < {n}; e += {GROUP}) {{");
    g.push("\tfloat a_ = 0.0f;");
    line!(
        g,
        "\tfor (int w = 0; w < {per}; w++) a_ += sh[{part} + e * {per} + w];"
    );
    line!(g, "\tsh[{ds} + e] = a_;");
    g.push("}");
    line!(g, "{sync};");
}

/// Computes the thread's weights in `sv` and their gradients in `pv`, of
/// rows with keys at `rows[0]` and values at `rows[1]` (or queries and
/// gradients) and such columns.
fn weights(
    g: &mut Gen,
    p: &Problem,
    t: Scores,
    [rows, cols]: [[usize; 2]; 2],
    [ls, ds]: [usize; 2],
    keys_are_rows: bool,
    [q0, k0]: [&str; 2],
) {
    let n = t.tr * t.tc;
    line!(g, "float sv[{n}], pv[{n}];");
    line!(
        g,
        "for (int t = 0; t < {n}; t++) {{ sv[t] = 0.0f; pv[t] = 0.0f; }}"
    );
    t.declare(g);
    g.push("if (act) {");
    t.dot(g, rows[0], cols[0], p.s.d, "sv");
    t.dot(g, rows[1], cols[1], p.s.dv, "pv");
    for i in 0..t.tr {
        for j in 0..t.tc {
            let (row, col) = (format!("(a + {})", i * t.gr), format!("(b + {})", j * t.gc));
            let (q, k) = if keys_are_rows {
                (&col, &row)
            } else {
                (&row, &col)
            };
            let e = i * t.tc + j;
            line!(g, "{{ int ii = {q0} + {q}, jj = {k0} + {k};");
            line!(g, "float lse_ = sh[{ls} + {q}];");
            let sees = p.visible("ii", "jj");
            line!(
                g,
                "bool vis = ii < nq && jj < nk && lse_ != {LEAST} && {sees};"
            );
            line!(g, "float s = sv[{e}];");
            p.masked(g, "ii", "jj");
            g.push("float pr = vis ? exp2(s - lse_) : 0.0f;");
            line!(g, "pv[{e}] = vis ? pr * (pv[{e}] - sh[{ds} + {q}]) : 0.0f;");
            line!(g, "sv[{e}] = pr; }}");
        }
    }
    g.push("}");
}

pub(super) fn backward(d: Dialect, k: &Kernel, a: &Attn) -> Option<Launch> {
    let v = &k.views;
    let s = Sizes::new(
        v[0].shape.as_slice(),
        v[1].shape.as_slice(),
        v[2].shape.as_slice(),
    )
    .ok()?;
    let (dk, dv) = (s.d, s.dv);
    if dk == 0 || dv == 0 || s.q == 0 || s.k == 0 {
        return None;
    }
    // A tile holds both blocks that make its scores and both that they are
    // multiplied by, which are the same, the scores, which also hold the
    // parts of the sums of the queries, and two numbers for each query.
    let need = |r: usize, c: usize, queries: usize| {
        (r + c) * (dk + dv + 2) + (r * c).max(GROUP) + 2 * queries
    };
    let kt = pick(s.k, d.room(), |r, c| need(r, c, c))?;
    let qt = pick(s.q, d.room(), |r, c| need(r, c, r))?;
    let (nkb, nqb) = (s.k.div_ceil(kt.rows), s.q.div_ceil(qt.rows));
    let key_groups = s.heads.checked_mul(nkb)?;
    let groups = key_groups.checked_add(s.heads.checked_mul(s.group)?.checked_mul(nqb)?)?;
    let mut ins: Vec<_> = (0..6).map(|i| (Ty::F, Slot::In(i))).collect();
    if v.len() > 6 {
        ins.push((Ty::F, Slot::In(6)));
    }
    let mut gen = Gen::new(d, &[(Ty::F, Slot::Out(0))], &ins);
    let g = &mut gen;
    let sync = d.sync();
    let room = need(kt.rows, kt.cols, kt.cols).max(need(qt.rows, qt.cols, qt.rows));
    line!(g, "{} float sh[{room}];", d.shared());
    line!(g, "int nq = {}, nk = {};", g.p(s.q), g.p(s.k));
    line!(
        g,
        "float sc = {};",
        g.pf(a.scale * std::f32::consts::LOG2_E)
    );
    line!(g, "float scale = {};", g.pf(a.scale));
    let p = Problem::new(g, k, a, s, Ty::F, 6);
    let mut result = |input: usize| Rows {
        input,
        ty: Ty::F,
        off: g.p(v[input].offset),
        of: "pg",
        rows: "nq",
        width: dv,
    };
    let (o, dy) = (result(3), result(5));
    let lse = g.p(v[4].offset);
    let group = g.p(s.group);
    let kg = g.p(key_groups);

    line!(g, "if (int(bid) < {kg}) {{");
    {
        let (br, bc) = (kt.rows, kt.cols);
        let t = Scores::new(kt);
        let (gv, gk) = (Sums::new("gv", br, dv, bc), Sums::new("gk", br, dk, bc));
        let vs = br * (dk + 1);
        let qs = vs + br * (dv + 1);
        let os = qs + bc * (dk + 1);
        let ps = os + bc * (dv + 1);
        let ls = ps + (br * bc).max(GROUP);
        let ds = ls + bc;
        let nb = g.p(nkb);
        line!(g, "int kb = int(bid) % {nb}, pb = int(bid) / {nb};");
        gv.declare(g);
        gk.declare(g);
        let (k0, q0) = (format!("kb * {br}"), format!("qb * {bc}"));
        p.k.stage(g, &k0, br, 0, "");
        p.v.stage(g, &k0, br, vs, "");
        g.push("int qlo = 0;");
        if let Some(c) = &p.causal {
            line!(g, "qlo = {k0} - {c};");
            line!(g, "qlo = (qlo > 0 ? qlo : 0) / {bc};");
        }
        line!(g, "for (int gq = 0; gq < {group}; gq++) {{");
        line!(g, "int pg = pb * {group} + gq;");
        p.head(g);
        line!(g, "for (int qb = qlo; qb * {bc} < nq; qb++) {{");
        line!(g, "{sync};");
        p.q.stage(g, &q0, bc, qs, " * sc");
        dy.stage(g, &q0, bc, os, "");
        stats(g, [&o, &dy], &lse, &q0, bc, [ps, ls, ds]);
        weights(g, &p, t, [[0, vs], [qs, os]], [ls, ds], true, [&q0, &k0]);
        t.store(g, "sv", ps);
        line!(g, "{sync};");
        gv.add(g, ps, bc, os);
        line!(g, "{sync};");
        t.store(g, "pv", ps);
        line!(g, "{sync};");
        gk.add(g, ps, bc, qs);
        g.push("}");
        g.push("}");
        let dq = s.heads.checked_mul(s.group * s.q)?.checked_mul(dk)?;
        let dkn = s.heads.checked_mul(s.k)?.checked_mul(dk)?;
        let (bk, bv) = (g.p(dq), g.p(dq.checked_add(dkn)?));
        gk.write(
            g,
            &k0,
            "nk",
            &format!("{bk} + pb * nk * {dk}"),
            &format!(" * {LN2}"),
        );
        gv.write(g, &k0, "nk", &format!("{bv} + pb * nk * {dv}"), "");
    }
    g.push("} else {");
    {
        let (br, bc) = (qt.rows, qt.cols);
        let t = Scores::new(qt);
        let gd = Sums::new("gd", br, dk, bc);
        let os = br * (dk + 1);
        let ks = os + br * (dv + 1);
        let vs = ks + bc * (dk + 1);
        let ps = vs + bc * (dv + 1);
        let ls = ps + (br * bc).max(GROUP);
        let ds = ls + br;
        let nb = g.p(nqb);
        line!(g, "int b0 = int(bid) - {kg};");
        line!(g, "int qb = b0 % {nb}, pg = b0 / {nb};");
        line!(g, "int pb = pg / {group};");
        p.head(g);
        gd.declare(g);
        let q0 = format!("qb * {br}");
        p.q.stage(g, &q0, br, 0, " * sc");
        dy.stage(g, &q0, br, os, "");
        stats(g, [&o, &dy], &lse, &q0, br, [ps, ls, ds]);
        p.end(g, br);
        line!(g, "for (int j0 = 0; j0 < hi; j0 += {bc}) {{");
        line!(g, "{sync};");
        p.k.stage(g, "j0", bc, ks, "");
        p.v.stage(g, "j0", bc, vs, "");
        line!(g, "{sync};");
        weights(g, &p, t, [[0, os], [ks, vs]], [ls, ds], false, [&q0, "j0"]);
        t.store(g, "pv", ps);
        line!(g, "{sync};");
        gd.add(g, ps, bc, ks);
        g.push("}");
        gd.write(g, &q0, "nq", &format!("pg * nq * {dk}"), " * scale");
    }
    g.push("}");
    gen.finish(groups)
}

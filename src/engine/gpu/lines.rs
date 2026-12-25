//! Kernels over whole inputs: running sums and maxima, sorts, segments and
//! Fourier transforms.
//!
//! Many lines are a thread each. A few long ones are a group each, whose
//! threads share a line through shared memory.

use super::dialect::{Dialect, Ty, BITREV, GROUP, SORT};
use super::gen::{line, Gen, Launch, Slot, ERR_INDEX};
use crate::engine::backend::Kernel;
use crate::engine::whole::{Cum, Whole};

/// The longest line a thread always scans alone.
const SHORT: usize = 64;
/// The elements each thread of a group scans in turn.
const PER: usize = 4;
/// The longest line a thread sorts alone, by selection.
const SORT_THREAD: usize = 32;
/// The most elements a group sorts or transforms in shared memory.
const SHARED: usize = 2048;
/// The most of the first positions of a line that a group keeps in shared
/// memory; a sort of the line finds more.
const TOP: usize = SHARED / 2;
/// The longest line whose transform is computed by its definition.
const BY_DEFINITION: usize = 2048;

const LEAST: &str = "fbits(0xff800000u)";

/// The launch that computes `op`, or `None` for the kernels of linear
/// algebra and the samplers, whose results the host computes in `f64`.
pub(super) fn whole(d: Dialect, k: &Kernel, op: &Whole) -> Option<Launch> {
    match *op {
        Whole::Cum {
            how,
            int,
            axis,
            back,
        } => cum(d, k, how, int, usize::from(axis), back),
        Whole::Decay { axis, back } => decay(d, k, usize::from(axis), back),
        Whole::Order { down, int } => order(d, k, down, int),
        Whole::Segment { max, int } => segment(d, k, max, int),
        Whole::Fft { inverse } => fft(d, k, inverse),
        Whole::Attention(a) => super::attention::forward(d, k, &a),
        Whole::AttentionGrad(a) => super::attention::backward(d, k, &a),
        _ => None,
    }
}

/// The lines along an axis of contiguous elements.
struct Lines {
    lines: usize,
    n: usize,
    inner: usize,
    back: bool,
}

impl Lines {
    fn new(k: &Kernel, axis: usize, back: bool) -> Self {
        let s = k.shape.as_slice();
        let n = s[axis];
        Self {
            lines: k.shape.numel() / n.max(1),
            n,
            inner: s[axis + 1..].iter().product(),
            back,
        }
    }

    /// Whether a thread each would leave most of a device idle.
    fn few(&self) -> bool {
        self.n > SHORT && self.lines < 8192
    }

    /// Declares `at`, the place of the first element that is scanned, and
    /// `step`, the way to the next.
    fn start(&self, g: &mut Gen) {
        let (w, n) = (g.p(self.inner), g.p(self.n));
        line!(g, "int n = {n};");
        line!(g, "int at = line / {w} * n * {w} + line % {w}, step = {w};");
        if self.back {
            g.push("at += (n - 1) * step;");
            g.push("step = -step;");
        }
    }
}

/// How a scan keeps its state, in one variable or two.
struct State {
    how: Cum,
    int: bool,
}

impl State {
    fn first(&self) -> Ty {
        if self.int {
            Ty::I
        } else {
            Ty::F
        }
    }

    fn second(&self) -> Option<&'static str> {
        match (self.how, self.int) {
            // What rounding lost of the sum.
            (Cum::Sum, false) => Some("float"),
            (Cum::Place, _) => Some("int"),
            _ => None,
        }
    }

    fn start(&self) -> (&'static str, &'static str) {
        match (self.how, self.int) {
            (Cum::Sum, false) => ("0.0f", "0.0f"),
            (Cum::Sum, true) => ("0", ""),
            (_, true) => ("(-2147483647 - 1)", "0"),
            _ => (LEAST, "0"),
        }
    }

    /// Declares the state `v`.
    fn declare(&self, g: &mut Gen, v: &str, from: (&str, &str)) {
        line!(g, "{} {v} = {};", self.first().value(), from.0);
        if let Some(t) = self.second() {
            line!(g, "{t} {v}b = {};", from.1);
        }
    }

    /// `to = a` followed by `b`. The names are of variables, `to` may be
    /// one of the others.
    fn join(&self, g: &mut Gen, to: (&str, &str), a: (&str, &str), b: (&str, &str)) {
        let ((t, tb), (a, ab), (b, bb)) = (to, a, b);
        match (self.how, self.int) {
            (Cum::Sum, false) => {
                line!(
                    g,
                    "{{ float x_ = {a}, y_ = {b}, s_ = x_ + y_, z_ = s_ - x_;"
                );
                line!(
                    g,
                    "{tb} = {ab} + {bb} + ((x_ - (s_ - z_)) + (y_ - z_)); {t} = s_; }}"
                );
            }
            (Cum::Sum, true) => line!(g, "{t} = int(uint({a}) + uint({b}));"),
            (Cum::Max, _) => line!(g, "{t} = mx({a}, {b});"),
            (Cum::LogSumExp, _) => line!(g, "{t} = lse({a}, {b});"),
            (Cum::Place, _) => {
                let v = self.first().value();
                line!(g, "{{ {v} x_ = {a}, y_ = {b}; int p_ = {ab}, q_ = {bb};");
                line!(g, "bool r_ = y_ >= x_ || y_ != y_;");
                line!(g, "{t} = r_ ? y_ : x_; {tb} = r_ ? q_ : p_; }}");
            }
        }
    }

    /// The output for the state `v`.
    fn done(&self, v: (&str, &str)) -> String {
        match (self.how, self.int) {
            (Cum::Sum, false) => format!("({b} == {b} ? {a} + {b} : {a})", a = v.0, b = v.1),
            (Cum::Place, _) => v.1.into(),
            _ => v.0.into(),
        }
    }

    fn out(&self) -> Ty {
        if self.how == Cum::Place {
            Ty::I
        } else {
            self.first()
        }
    }

    /// The second half of the state of the element `x`, at scan position `j`.
    fn of(&self, j: &str, back: bool) -> String {
        match (self.how, back) {
            (Cum::Place, false) => j.into(),
            (Cum::Place, true) => format!("(n - 1 - ({j}))"),
            _ => "0.0f".into(),
        }
    }
}

fn cum(d: Dialect, k: &Kernel, how: Cum, int: bool, axis: usize, back: bool) -> Option<Launch> {
    let l = Lines::new(k, axis, back);
    let st = State { how, int };
    let (t, start) = (st.first(), st.start());
    let mut g = Gen::new(d, &[(st.out(), Slot::Out(0))], &[(t, Slot::In(0))]);
    let from = g.p(k.views[0].offset);
    if !l.few() {
        g.each(l.lines, "line");
        l.start(&mut g);
        st.declare(&mut g, "s", start);
        g.push("for (int j = 0; j < n; j++) {");
        line!(g, "{} x = i0[{from} + at + j * step];", t.value());
        st.join(&mut g, ("s", "sb"), ("s", "sb"), ("x", &st.of("j", back)));
        line!(g, "o0[at + j * step] = {};", st.done(("s", "sb")));
        g.push("}");
        return g.finish_each(l.lines);
    }

    // Each thread scans PER elements, the group scans their totals, and
    // adds what comes before each thread's elements to them.
    let block = PER * GROUP;
    let (shared, sync, v) = (d.shared(), d.sync(), t.value());
    g.push("int line = int(bid);");
    l.start(&mut g);
    line!(g, "{shared} {v} buf[{block}];");
    line!(g, "{shared} {v} part[{GROUP}];");
    if let Some(u) = st.second() {
        line!(g, "{shared} {u} partb[{GROUP}];");
    }
    let two = st.second().is_some();
    st.declare(&mut g, "carry", start);
    line!(g, "for (int c0 = 0; c0 < n; c0 += {block}) {{");
    // Adjacent threads read adjacent elements.
    line!(g, "for (int e = int(tid); e < {block}; e += {GROUP})");
    line!(
        g,
        "\tbuf[e] = c0 + e < n ? i0[{from} + at + (c0 + e) * step] : {};",
        start.0
    );
    line!(g, "{sync};");
    line!(g, "{v} loc[{PER}];");
    if let Some(u) = st.second() {
        line!(g, "{u} locb[{PER}];");
    }
    st.declare(&mut g, "s", start);
    line!(g, "for (int e = 0; e < {PER}; e++) {{");
    line!(g, "int j = int(tid) * {PER} + e;");
    line!(g, "{v} x = buf[j];");
    let of = st.of("(c0 + j)", back);
    st.join(&mut g, ("s", "sb"), ("s", "sb"), ("x", &of));
    g.push("loc[e] = s;");
    if two {
        g.push("locb[e] = sb;");
    }
    g.push("}");
    g.push("part[tid] = s;");
    if two {
        g.push("partb[tid] = sb;");
    }
    line!(g, "{sync};");
    line!(g, "for (uint w = 1u; w < {GROUP}u; w <<= 1) {{");
    let part = |i: &str| (format!("part[{i}]"), format!("partb[{i}]"));
    let read = |g: &mut Gen, name: &str, i: &str, on: &str, or: (&str, &str)| {
        let (p, q) = part(i);
        let (a, b) = (
            format!("{on} ? {p} : {}", or.0),
            format!("{on} ? {q} : {}", or.1),
        );
        st.declare(g, name, (&a, &b));
    };
    read(&mut g, "before", "tid - w", "tid >= w", start);
    line!(g, "{sync};");
    g.push("if (tid >= w) {");
    let mine = part("tid");
    let mine = (mine.0.as_str(), mine.1.as_str());
    st.join(&mut g, mine, ("before", "beforeb"), mine);
    g.push("}");
    line!(g, "{sync};");
    g.push("}");
    read(&mut g, "pre", "tid - 1u", "tid > 0u", start);
    let carry = ("carry", "carryb");
    // An empty state in second place would not leave a place as it is.
    g.push("if (tid > 0u) {");
    st.join(&mut g, ("pre", "preb"), carry, ("pre", "preb"));
    g.push("} else {");
    g.push(if two {
        "pre = carry; preb = carryb;"
    } else {
        "pre = carry;"
    });
    g.push("}");
    let last = part(&format!("{}", GROUP - 1));
    st.join(&mut g, carry, carry, (&last.0, &last.1));
    line!(g, "for (int e = 0; e < {PER}; e++) {{");
    st.declare(&mut g, "r", ("loc[e]", "locb[e]"));
    st.join(&mut g, ("r", "rb"), ("pre", "preb"), ("r", "rb"));
    line!(g, "int j = int(tid) * {PER} + e;");
    line!(
        g,
        "if (c0 + j < n) o0[at + (c0 + j) * step] = {};",
        st.done(("r", "rb"))
    );
    g.push("}");
    line!(g, "{sync};");
    g.push("}");
    g.finish(l.lines)
}

/// Each element depends on the one before: a thread for each line.
fn decay(d: Dialect, k: &Kernel, axis: usize, back: bool) -> Option<Launch> {
    let l = Lines::new(k, axis, back);
    if l.lines < 32 && l.n > 4096 {
        return None;
    }
    let ins = [(Ty::F, Slot::In(0)), (Ty::F, Slot::In(1))];
    let mut g = Gen::new(d, &[(Ty::F, Slot::Out(0))], &ins);
    let (oy, og) = (g.p(k.views[0].offset), g.p(k.views[1].offset));
    g.each(l.lines, "line");
    l.start(&mut g);
    line!(g, "float z = 0.0f, was = i0[{oy} + at];");
    g.push("for (int j = 0; j < n; j++) {");
    line!(g, "\tfloat y = i0[{oy} + at + j * step];");
    g.push("\tfloat e = y == was ? 1.0f : exp(y > was ? was - y : y - was);");
    line!(g, "\tz = fma(z, e, i1[{og} + at + j * step]);");
    g.push("\to0[at + j * step] = z;");
    g.push("\twas = y;");
    g.push("}");
    g.finish_each(l.lines)
}

/// A bitonic network over `size` places, a power of two, of which those
/// below `limit` exist. Every comparator puts the smaller of two pairs
/// first, so that the places past the end would not change.
fn bitonic(g: &mut Gen, size: usize, limit: &str, sync: &str, swap: impl Fn(&mut Gen)) {
    line!(g, "for (int size = 2; size <= {size}; size <<= 1) {{");
    g.push("for (int hw = size >> 1; hw > 0; hw >>= 1) {");
    line!(
        g,
        "for (int c = int(tid); c < {}; c += {GROUP}) {{",
        size / 2
    );
    g.push("int off = c % hw, lo = c / hw * hw * 2 + off;");
    g.push("int hi = hw * 2 == size ? lo + size - 1 - 2 * off : lo + hw;");
    line!(g, "if (hi >= {limit}) continue;");
    swap(g);
    g.push("}");
    line!(g, "{sync};");
    g.push("}");
    g.push("}");
}

/// The positions of the first elements of each row, sorted by their keys
/// and then by position.
fn order(d: Dialect, k: &Kernel, down: bool, int: bool) -> Option<Launch> {
    let v = &k.views[0];
    let r = v.shape.rank();
    let (n, kk) = (v.shape[r - 1], k.shape[r - 1]);
    let lines = k.shape.numel() / kk.max(1);
    let t = if int { Ty::I } else { Ty::F };
    let mut g = Gen::new(d, &[(Ty::I, Slot::Out(0))], &[(t, Slot::In(0))]);
    g.help(SORT);
    let key = |at: &str| format!("{}sortkey(i0[src + ({at})])", if down { "~" } else { "" });
    let from = g.p(v.offset);
    let rows = |g: &mut Gen| {
        line!(g, "int n = {}, kk = {};", g.p(n), g.p(kk));
        line!(g, "int src = {from} + line * n, dst = line * kk;");
    };
    if n <= SORT_THREAD {
        g.each(lines, "line");
        rows(&mut g);
        g.push("uint pk = 0u;");
        g.push("int pi = -1;");
        g.push("for (int j = 0; j < kk; j++) {");
        g.push("\tuint bk = 0xffffffffu;");
        g.push("\tint bi = 0x7fffffff;");
        g.push("\tfor (int e = 0; e < n; e++) {");
        line!(g, "\t\tuint ke = {};", key("e"));
        g.push("\t\tbool after = ke > pk || (ke == pk && e > pi);");
        g.push("\t\tif (after && (ke < bk || (ke == bk && e < bi))) { bk = ke; bi = e; }");
        g.push("\t}");
        g.push("\to0[dst + j] = bi;");
        g.push("\tpk = bk;");
        g.push("\tpi = bi;");
        g.push("}");
        return g.finish_each(lines);
    }
    g.push("int line = int(bid);");
    rows(&mut g);
    if n > SHARED && kk > TOP {
        if kk < n {
            return None;
        }
        line!(
            g,
            "for (int e = int(tid); e < n; e += {GROUP}) o0[dst + e] = e;"
        );
        line!(g, "{};", d.sync_device());
        bitonic(&mut g, n.next_power_of_two(), "n", d.sync_device(), |g| {
            g.push("int xa = o0[dst + lo], xb = o0[dst + hi];");
            line!(g, "uint ka = {}, kb = {};", key("xa"), key("xb"));
            g.push(
                "if (kb < ka || (kb == ka && xb < xa)) { o0[dst + lo] = xb; o0[dst + hi] = xa; }",
            );
        });
        return g.finish(lines);
    }
    let (shared, sync) = (d.shared(), d.sync());
    let size = n.next_power_of_two().min(SHARED);
    line!(g, "{shared} uint sk[{size}];");
    line!(g, "{shared} int sx[{size}];");
    let swap = |g: &mut Gen| {
        g.push("uint ka = sk[lo], kb = sk[hi];");
        g.push("int xa = sx[lo], xb = sx[hi];");
        g.push("if (kb < ka || (kb == ka && xb < xa)) { sk[lo] = kb; sk[hi] = ka; sx[lo] = xb; sx[hi] = xa; }");
    };
    let load = |g: &mut Gen, to: &str, j: &str| {
        line!(g, "bool ok = {j} < n;");
        line!(
            g,
            "sk[{to}] = ok ? {} : 0xffffffffu;",
            key(&format!("ok ? {j} : 0"))
        );
        line!(g, "sx[{to}] = ok ? {j} : 0x7fffffff;");
    };
    if n <= SHARED {
        line!(g, "for (int e = int(tid); e < {size}; e += {GROUP}) {{");
        load(&mut g, "e", "e");
        g.push("}");
        line!(g, "{sync};");
        bitonic(&mut g, size, &size.to_string(), sync, swap);
    } else {
        // The best kk stay in front; blocks of the line come after them.
        line!(g, "int block = {SHARED} - kk;");
        line!(g, "for (int e = int(tid); e < kk; e += {GROUP}) {{");
        g.push("sk[e] = 0xffffffffu; sx[e] = 0x7fffffff;");
        g.push("}");
        g.push("for (int c0 = 0; c0 < n; c0 += block) {");
        line!(g, "for (int e = int(tid); e < block; e += {GROUP}) {{");
        load(&mut g, "kk + e", "(c0 + e)");
        g.push("}");
        line!(g, "{sync};");
        bitonic(&mut g, SHARED, &SHARED.to_string(), sync, swap);
        g.push("}");
    }
    line!(
        g,
        "for (int e = int(tid); e < kk; e += {GROUP}) o0[dst + e] = sx[e];"
    );
    g.finish(lines)
}

/// A thread for each element of a segment's row adds up that element of the
/// rows the segment lists, in order.
fn segment(d: Dialect, k: &Kernel, max: bool, int: bool) -> Option<Launch> {
    let (vx, vo, vl) = (&k.views[0], &k.views[1], &k.views[2]);
    let n = k.shape.numel();
    let w = n / k.shape[0].max(1);
    let t = if int { Ty::I } else { Ty::F };
    let ins = [(t, Slot::In(0)), (Ty::I, Slot::In(1)), (Ty::I, Slot::In(2))];
    let mut g = Gen::new(d, &[(t, Slot::Out(0))], &ins);
    g.each(n, "i");
    let (w, oo) = (g.p(w), g.p(vo.offset));
    line!(g, "int s = i / {w}, c = i % {w};");
    line!(g, "int lo = i1[{oo} + s], hi = i1[{oo} + s + 1];");
    line!(
        g,
        "if (lo < 0 || hi < lo || hi > {}) {{",
        g.p(vl.shape.numel())
    );
    line!(g, "\treport(err, {ERR_INDEX}u);");
    g.push("\to0[i] = 0;");
    g.push("\treturn;");
    g.push("}");
    let sum = !max && !int;
    line!(g, "{} acc = 0, e = 0;", t.value());
    line!(
        g,
        "int rows = {}, ox = {}, ol = {};",
        g.p(vx.shape[0]),
        g.p(vx.offset),
        g.p(vl.offset)
    );
    g.push("for (int j = lo; j < hi; j++) {");
    g.push("\tint row = i2[ol + j];");
    g.push("\tif (row < 0 || row >= rows) {");
    line!(g, "\t\treport(err, {ERR_INDEX}u);");
    g.push("\t\tbreak;");
    g.push("\t}");
    line!(g, "\t{} x = i0[ox + row * {w} + c];", t.value());
    g.push("\tif (j == lo) { acc = x; continue; }");
    if sum {
        g.push("\tfloat t_ = acc + x, b_ = t_ - acc;");
        g.push("\te += (acc - (t_ - b_)) + (x - b_);");
        g.push("\tacc = t_;");
    } else if max {
        g.push("\tacc = mx(acc, x);");
    } else {
        g.push("\tacc = int(uint(acc) + uint(x));");
    }
    g.push("}");
    g.push(if sum {
        // A single row keeps the sign of its zeros.
        "o0[i] = e == e && e != 0.0f ? acc + e : acc;"
    } else {
        "o0[i] = acc;"
    });
    g.finish_each(n)
}

/// A group transforms a line of a power of two by butterflies, with
/// factors of exact fractions of a turn. Other lengths take a thread for
/// each output, by the definition, or the host.
fn fft(d: Dialect, k: &Kernel, inverse: bool) -> Option<Launch> {
    let r = k.shape.rank();
    let n = k.shape[r - 2];
    let lines = k.shape.numel() / (2 * n).max(1);
    let sign = if inverse { "" } else { "-" };
    let mut g = Gen::new(d, &[(Ty::F, Slot::Out(0))], &[(Ty::F, Slot::In(0))]);
    let from = g.p(k.views[0].offset);
    if !n.is_power_of_two() {
        if n > BY_DEFINITION {
            return None;
        }
        g.each(lines * n, "i");
        line!(g, "int n = {};", g.p(n));
        g.push("int f = i % n, t = 0;");
        line!(g, "int src = {from} + i / n * n * 2;");
        g.push("float sr = 0.0f, si = 0.0f, er = 0.0f, ei = 0.0f;");
        g.push("for (int j = 0; j < n; j++) {");
        g.push("\tfloat a = float(2 * t) / float(n);");
        line!(g, "\tfloat c = cos_pi(a), s = {sign}sin_pi(a);");
        g.push("\tfloat xr = i0[src + 2 * j], xi = i0[src + 2 * j + 1];");
        g.push("\tfloat yr = xr * c - xi * s, yi = xr * s + xi * c;");
        g.push("\tfloat tr = sr + yr, br = tr - sr, ti = si + yi, bi = ti - si;");
        g.push("\ter += (sr - (tr - br)) + (yr - br);");
        g.push("\tei += (si - (ti - bi)) + (yi - bi);");
        g.push("\tsr = tr;");
        g.push("\tsi = ti;");
        g.push("\tt += f;");
        g.push("\tif (t >= n) t -= n;");
        g.push("}");
        g.push("o0[2 * i] = er == er ? sr + er : sr;");
        g.push("o0[2 * i + 1] = ei == ei ? si + ei : si;");
        return g.finish_each(lines * n);
    }
    g.help(BITREV);
    g.push("int line = int(bid);");
    line!(
        g,
        "int n = {}, dst = line * n * 2, src = {from} + dst;",
        g.p(n)
    );
    let inside = n <= SHARED;
    let sync = if inside { d.sync() } else { d.sync_device() };
    let at = |i: &str| {
        if inside {
            (format!("re[{i}]"), format!("im[{i}]"))
        } else {
            (
                format!("o0[dst + 2 * {i}]"),
                format!("o0[dst + 2 * {i} + 1]"),
            )
        }
    };
    if inside {
        line!(g, "{} float re[{}];", d.shared(), n);
        line!(g, "{} float im[{}];", d.shared(), n);
    }
    line!(g, "for (int e = int(tid); e < n; e += {GROUP}) {{");
    if n == 1 {
        g.push("\tint p = e;");
    } else {
        line!(
            g,
            "\tint p = int(bitrev32(uint(e)) >> {}u);",
            32 - n.trailing_zeros()
        );
    }
    let (re, im) = at("p");
    line!(g, "\t{re} = i0[src + 2 * e];");
    line!(g, "\t{im} = i0[src + 2 * e + 1];");
    g.push("}");
    line!(g, "{sync};");
    g.push("for (int len = 2; len <= n; len <<= 1) {");
    g.push("\tint hw = len >> 1;");
    line!(g, "\tfor (int c = int(tid); c < n / 2; c += {GROUP}) {{");
    g.push("\t\tint off = c % hw, a = c / hw * len + off, b = a + hw;");
    g.push("\t\tfloat x = float(2 * off) / float(len);");
    line!(g, "\t\tfloat wr = cos_pi(x), wi = {sign}sin_pi(x);");
    let ((ra, ia), (rb, ib)) = (at("a"), at("b"));
    line!(g, "\t\tfloat br = {rb}, bi = {ib}, ar = {ra}, ai = {ia};");
    g.push("\t\tfloat tr = br * wr - bi * wi, ti = br * wi + bi * wr;");
    line!(g, "\t\t{rb} = ar - tr;");
    line!(g, "\t\t{ib} = ai - ti;");
    line!(g, "\t\t{ra} = ar + tr;");
    line!(g, "\t\t{ia} = ai + ti;");
    g.push("\t}");
    line!(g, "\t{sync};");
    g.push("}");
    if inside {
        line!(g, "for (int e = int(tid); e < n; e += {GROUP}) {{");
        g.push("\to0[dst + 2 * e] = re[e];");
        g.push("\to0[dst + 2 * e + 1] = im[e];");
        g.push("}");
    }
    g.finish(lines)
}

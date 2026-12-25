//! Products whose groups each compute a tile: matrix products, products
//! by packed halves, and convolutions.
//!
//! A group's threads copy a slice of [`DEPTH`] elements along the inner
//! dimension of its tile's part of each factor into shared memory, each
//! element once, and then each thread multiplies the rows and columns of
//! its own elements and keeps its sums in registers. A factor reads its
//! elements with code of its own, so a convolution reads the windows of
//! its image where they lie.

use super::dialect::{Dialect, Ty, GROUP};
use super::gen::{line, spatial, Gen, Launch, Slot, Walk};
use crate::engine::backend::Kernel;
use crate::tensor::conv::Conv;

/// The depth of the slices a group copies at once.
const DEPTH: usize = 16;

/// How a group divides a tile: `rows × cols` threads, each computing
/// `tm × tn` elements.
#[derive(Clone, Copy)]
struct Tiling {
    rows: usize,
    cols: usize,
    tm: usize,
    tn: usize,
}

const fn tiling(rows: usize, cols: usize, side: usize) -> Tiling {
    Tiling {
        rows,
        cols,
        tm: side,
        tn: side,
    }
}

/// The best first, when they compute alike.
const TILINGS: [Tiling; 4] = [
    tiling(16, 16, 4),
    tiling(8, 32, 4),
    tiling(32, 8, 4),
    tiling(16, 16, 2),
];

impl Tiling {
    fn height(self) -> usize {
        self.rows * self.tm
    }

    fn width(self) -> usize {
        self.cols * self.tn
    }

    /// The tiling that computes the fewest elements past the ends of an
    /// `m × n` product. Threads of 2 × 2 elements read shared memory twice
    /// as often, and count twice.
    fn of(m: usize, n: usize) -> Self {
        let work = |t: &Self| {
            let w = m.next_multiple_of(t.height()) * n.next_multiple_of(t.width());
            if t.tm < 4 {
                w * 2
            } else {
                w
            }
        };
        TILINGS.into_iter().min_by_key(work).unwrap_or(TILINGS[0])
    }
}

/// How a product reads a factor. Element `(q, k)` is at row `q` of the left
/// factor or column `q` of the right one, and at `k` along the inner
/// dimension.
trait Factor {
    /// Whether consecutive threads load consecutive `k`, not `q`: the
    /// order in which the elements lie in memory.
    fn k_fast(&self) -> bool;
    /// Computes what depends on `q` alone.
    fn fixed(&self, g: &mut Gen, q: &str) -> Vec<String>;
    /// The value of element `(q, k)`.
    fn at(&self, g: &mut Gen, fixed: &[String], k: &str) -> String;
}

struct Product<'a> {
    batches: usize,
    m: usize,
    n: usize,
    /// The inner dimension, an expression.
    k: String,
    a: &'a dyn Factor,
    b: &'a dyn Factor,
}

/// Emits the kernel of `p`. `batch` computes what the factors need of the
/// product's number `b_`; `out` gives the place of element `(row, col)`.
fn tiled(
    mut g: Gen,
    p: &Product<'_>,
    batch: impl FnOnce(&mut Gen) -> Option<String>,
    out: impl FnOnce(&mut Gen, &str, &str) -> String,
) -> Option<Launch> {
    let t = Tiling::of(p.m, p.n);
    let (h, w, n) = (t.height(), t.width(), t.tm * t.tn);
    // Padded, so that copying a slice along `k` finds no bank conflicts.
    let (lda, ldb) = (h + 1, w + 1);
    let (tiles_m, tiles_n) = (p.m.div_ceil(h), p.n.div_ceil(w));
    let (tm, tn) = (g.p(tiles_m), g.p(tiles_n));
    line!(g, "int tn_ = int(bid) % {tn}, t_ = int(bid) / {tn};");
    line!(g, "int tm_ = t_ % {tm}, b_ = t_ / {tm};");
    line!(g, "int r0_ = tm_ * {h}, c0_ = tn_ * {w};");
    line!(
        g,
        "int tr_ = int(tid) / {}, tc_ = int(tid) % {};",
        t.cols,
        t.cols
    );
    let depth = batch(&mut g).unwrap_or_else(|| p.k.clone());
    line!(g, "int m_ = {}, n_ = {}, k_ = {depth};", g.p(p.m), g.p(p.n));
    let shared = g.d.shared();
    line!(g, "{shared} float as_[{}];", DEPTH * lda);
    line!(g, "{shared} float bs_[{}];", DEPTH * ldb);
    line!(g, "float acc_[{n}];");
    line!(g, "for (int e_ = 0; e_ < {n}; e_++) acc_[e_] = 0.0f;");

    // The elements each thread copies, numbered with `k` or `q` fastest.
    struct Load {
        q: String,
        k: String,
        at: String,
        fixed: Vec<String>,
    }
    let loads = |g: &mut Gen, f: &dyn Factor, side: usize, ld: usize, from: &str| {
        let mut all = Vec::new();
        for r in 0..side * DEPTH / GROUP {
            let e = format!("(int(tid) + {})", r * GROUP);
            let (q, k, at) = (g.v("q_"), g.v("k_"), g.v("s_"));
            let (hi, lo, by) = if f.k_fast() {
                (&q, &k, DEPTH)
            } else {
                (&k, &q, side)
            };
            line!(g, "int {hi} = {e} / {by}, {lo} = {e} % {by};");
            line!(g, "int {at} = {k} * {ld} + {q};");
            line!(g, "{q} += {from};");
            let fixed = f.fixed(g, &q);
            all.push(Load { q, k, at, fixed });
        }
        all
    };
    let la = loads(&mut g, p.a, h, lda, "r0_");
    let lb = loads(&mut g, p.b, w, ldb, "c0_");
    line!(g, "for (int k0_ = 0; k0_ < k_; k0_ += {DEPTH}) {{");
    let slice = |g: &mut Gen, f: &dyn Factor, ls: &[Load], end: &str, to: &str| {
        for l in ls {
            let (k, v) = (g.v("k_"), g.v("v_"));
            line!(g, "int {k} = k0_ + {};", l.k);
            line!(g, "float {v} = 0.0f;");
            line!(g, "if ({} < {end} && {k} < k_) {{", l.q);
            let x = f.at(g, &l.fixed, &k);
            line!(g, "\t{v} = {x};");
            g.push("}");
            line!(g, "{to}[{}] = {v};", l.at);
        }
    };
    slice(&mut g, p.a, &la, "m_", "as_");
    slice(&mut g, p.b, &lb, "n_", "bs_");
    line!(g, "{};", g.d.sync());
    g.push("#pragma unroll");
    line!(g, "for (int kk_ = 0; kk_ < {DEPTH}; kk_++) {{");
    for i in 0..t.tm {
        line!(
            g,
            "\tfloat a{i}_ = as_[kk_ * {lda} + tr_ + {}];",
            i * t.rows
        );
    }
    for j in 0..t.tn {
        line!(
            g,
            "\tfloat b{j}_ = bs_[kk_ * {ldb} + tc_ + {}];",
            j * t.cols
        );
    }
    for i in 0..t.tm {
        for j in 0..t.tn {
            let e = i * t.tn + j;
            line!(g, "\tacc_[{e}] = fma(a{i}_, b{j}_, acc_[{e}]);");
        }
    }
    g.push("}");
    line!(g, "{};", g.d.sync());
    g.push("}");
    g.push("#pragma unroll");
    line!(g, "for (int e_ = 0; e_ < {n}; e_++) {{");
    line!(
        g,
        "int row_ = r0_ + tr_ + {} * (e_ / {}), col_ = c0_ + tc_ + {} * (e_ % {});",
        t.rows,
        t.tn,
        t.cols,
        t.tn
    );
    g.push("if (row_ < m_ && col_ < n_) {");
    let to = out(&mut g, "row_", "col_");
    line!(g, "o0[{to}] = acc_[e_];");
    g.push("}");
    g.push("}");
    g.finish(p.batches.checked_mul(tiles_m)?.checked_mul(tiles_n)?)
}

// --- Matrix products ---

/// The rows or columns of a matrix, which starts at the variable `base`.
struct Lines {
    base: &'static str,
    input: usize,
    ty: Ty,
    /// The steps to the next line, and along it.
    q: isize,
    k: isize,
}

impl Factor for Lines {
    fn k_fast(&self) -> bool {
        self.k.unsigned_abs() <= self.q.unsigned_abs()
    }

    fn fixed(&self, g: &mut Gen, q: &str) -> Vec<String> {
        let (f, s) = (g.v("f"), g.v("sk"));
        line!(
            g,
            "int {f} = {} + {q} * {}, {s} = {};",
            self.base,
            g.pi(self.q),
            g.pi(self.k)
        );
        vec![f, s]
    }

    fn at(&self, _: &mut Gen, f: &[String], k: &str) -> String {
        (self.ty).load(&format!("i{}[{} + {k} * {}]", self.input, f[0], f[1]))
    }
}

/// `[…, m, k] × […, k, n]`.
pub(super) fn matmul(d: Dialect, k: &Kernel) -> Option<Launch> {
    let (va, vb) = (&k.views[0], &k.views[1]);
    let r = va.shape.rank();
    let (m, kk, n) = (va.shape[r - 2], va.shape[r - 1], vb.shape[r - 1]);
    let ins = [(Ty::F, Slot::In(0)), (Ty::F, Slot::In(1))];
    let g = Gen::new(d, &[(Ty::F, Slot::Out(0))], &ins);
    let lead = Walk::new(
        &va.shape.as_slice()[..r - 2],
        &[(va.offset, &va.strides), (vb.offset, &vb.strides)],
    );
    let a = Lines {
        base: "ox",
        input: 0,
        ty: Ty::F,
        q: va.strides[r - 2],
        k: va.strides[r - 1],
    };
    let b = Lines {
        base: "oy",
        input: 1,
        ty: Ty::F,
        q: vb.strides[r - 1],
        k: vb.strides[r - 2],
    };
    product(g, &lead, [m, kk, n], &a, &b)
}

/// `x · wᵀ` by the rows of packed halves.
pub(super) fn by_rows(d: Dialect, k: &Kernel, half: Ty) -> Option<Launch> {
    let (vx, vw) = (&k.views[0], &k.views[1]);
    let (n, kk) = (vw.shape[0], vw.shape[1]);
    let ins = [(Ty::F, Slot::In(0)), (half, Slot::In(1))];
    let g = Gen::new(d, &[(Ty::F, Slot::Out(0))], &ins);
    let lead = Walk::new(&[], &[(vx.offset, &[]), (vw.offset, &[])]);
    let row = |base, input, ty| Lines {
        base,
        input,
        ty,
        q: kk.cast_signed(),
        k: 1,
    };
    let m = k.shape.numel() / n.max(1);
    let (a, b) = (row("ox", 0, Ty::F), row("oy", 1, half));
    product(g, &lead, [m, kk, n], &a, &b)
}

/// The products of two stacks of matrices, whose places `lead` gives.
fn product(mut g: Gen, lead: &Walk, [m, k, n]: [usize; 3], a: &Lines, b: &Lines) -> Option<Launch> {
    let batches: usize = lead.shape.iter().product();
    if m.min(n) < 8 {
        // A tile would leave most of its threads idle.
        let size = batches * m * n;
        g.each(size, "i");
        let (pm, pn) = (g.p(m), g.p(n));
        line!(g, "int col = i % {pn}, t = i / {pn};");
        line!(g, "int row = t % {pm};");
        line!(g, "int b_ = t / {pm};");
        let o = g.offsets("b_", lead);
        line!(g, "int ox = {}, oy = {};", o[0], o[1]);
        let (fa, fb) = (a.fixed(&mut g, "row"), b.fixed(&mut g, "col"));
        g.push("float acc = 0.0f;");
        line!(g, "for (int k = 0; k < {}; k++) {{", g.p(k));
        let (x, y) = (a.at(&mut g, &fa, "k"), b.at(&mut g, &fb, "k"));
        line!(g, "\tacc = fma({x}, {y}, acc);");
        g.push("}");
        g.push("o0[i] = acc;");
        return g.finish_each(size);
    }
    let k = g.p(k);
    let p = Product {
        batches,
        m,
        n,
        k,
        a,
        b,
    };
    tiled(
        g,
        &p,
        |g| {
            let o = g.offsets("b_", lead);
            line!(g, "int ox = {}, oy = {};", o[0], o[1]);
            None
        },
        |_, row, col| format!("(b_ * m_ + {row}) * n_ + {col}"),
    )
}

// --- Convolutions ---

/// The geometry of a convolution as parameters.
struct Geometry<'a> {
    cv: &'a Conv,
    dims: std::ops::Range<usize>,
    stride: Vec<String>,
    dil: Vec<String>,
    pad: Vec<String>,
    image: Vec<String>,
    /// Window positions, elements of a window, and of an image.
    oo: super::gen::Divisor,
    taps: super::gen::Divisor,
    plane: super::gen::Divisor,
    /// Channels of a group, in and out, the groups and the elements of an
    /// image's channels in one group.
    c: String,
    m: String,
    groups: String,
    /// Where the inputs start.
    from: [String; 2],
}

impl<'a> Geometry<'a> {
    fn new(g: &mut Gen, cv: &'a Conv, k: &Kernel) -> Self {
        let dims = spatial(cv);
        let mut all = |v: &[usize; 3]| v[dims.clone()].iter().map(|&v| g.p(v)).collect();
        Self {
            cv,
            stride: all(&cv.stride),
            dil: all(&cv.dil),
            pad: all(&cv.pad),
            image: all(&cv.i),
            dims,
            oo: g.divisor(cv.o.iter().product()),
            taps: g.divisor(cv.k.iter().product()),
            plane: g.divisor(cv.i.iter().product()),
            c: g.p(cv.c),
            m: g.p(cv.m),
            groups: g.p(cv.g),
            from: [g.p(k.views[0].offset), g.p(k.views[1].offset)],
        }
    }

    fn k(&self) -> &[usize] {
        &self.cv.k[self.dims.clone()]
    }

    fn o(&self) -> &[usize] {
        &self.cv.o[self.dims.clone()]
    }

    fn i(&self) -> &[usize] {
        &self.cv.i[self.dims.clone()]
    }

    /// The image's element at `start + add` in every dimension of the
    /// plane at `base`, 0 in the padding.
    fn pixel(
        &self,
        g: &mut Gen,
        input: usize,
        base: &str,
        start: &[String],
        add: &[String],
    ) -> String {
        let (off, inside) = (g.v("off"), g.v("in"));
        line!(g, "int {off} = 0;");
        line!(g, "bool {inside} = true;");
        for ((s, a), n) in start.iter().zip(add).zip(&self.image) {
            let x = g.v("x");
            line!(g, "int {x} = {s} + {a};");
            line!(g, "{inside} = {inside} && {x} >= 0 && {x} < {n};");
            line!(g, "{off} = {off} * {n} + {x};");
        }
        format!("({inside} ? i{input}[{base} + {off}] : 0.0f)")
    }

    /// `x·by − less`, or without `less`, for every dimension.
    fn scaled(g: &mut Gen, x: &[String], by: &[String], less: Option<&[String]>) -> Vec<String> {
        let mut out = Vec::new();
        for (d, (x, by)) in x.iter().zip(by).enumerate() {
            let h = g.v("h");
            match less {
                Some(l) => line!(g, "int {h} = {x} * {by} - {};", l[d]),
                None => line!(g, "int {h} = {x} * {by};"),
            }
            out.push(h);
        }
        out
    }
}

/// Rows of the weights, `[g, m, c·k…]`: of one output channel, or with
/// `turned` the columns, of one input channel.
struct Weights<'a> {
    s: &'a Geometry<'a>,
    input: usize,
    turned: bool,
}

impl Factor for Weights<'_> {
    fn k_fast(&self) -> bool {
        true
    }

    fn fixed(&self, g: &mut Gen, q: &str) -> Vec<String> {
        let (f, s) = (g.v("fa"), self.s);
        let (from, c, m, t) = (&s.from[self.input], &s.c, &s.m, &s.taps.d);
        if self.turned {
            line!(g, "int {f} = {from} + (grp_ * {m} * {c} + {q}) * {t};");
        } else {
            line!(g, "int {f} = {from} + (grp_ * {m} + {q}) * {c} * {t};");
        }
        vec![f]
    }

    fn at(&self, g: &mut Gen, f: &[String], k: &str) -> String {
        if !self.turned {
            return format!("i{}[{} + {k}]", self.input, f[0]);
        }
        let (m, tap) = g.divmod(k, &self.s.taps);
        let (c, t) = (&self.s.c, &self.s.taps.d);
        format!("i{}[{} + {m} * {c} * {t} + {tap}]", self.input, f[0])
    }
}

/// Columns of the windows of the image: of an item and a position.
struct Windows<'a>(&'a Geometry<'a>);

impl Factor for Windows<'_> {
    fn k_fast(&self) -> bool {
        false
    }

    fn fixed(&self, g: &mut Gen, q: &str) -> Vec<String> {
        let s = self.0;
        let (n, o) = g.divmod(q, &s.oo);
        let base = g.v("fb");
        let (from, gs, c, p) = (&s.from[0], &s.groups, &s.c, &s.plane.d);
        line!(g, "int {base} = {from} + ({n} * {gs} + grp_) * {c} * {p};");
        let o = g.coords(&o, s.o());
        let mut out = vec![base];
        out.extend(Geometry::scaled(g, &o, &s.stride, Some(&s.pad)));
        out
    }

    fn at(&self, g: &mut Gen, f: &[String], k: &str) -> String {
        let s = self.0;
        let (ch, tap) = g.divmod(k, &s.taps);
        let base = g.v("off");
        line!(g, "int {base} = {} + {ch} * {};", f[0], s.plane.d);
        let t = g.coords(&tap, s.k());
        let t = Geometry::scaled(g, &t, &s.dil, None);
        s.pixel(g, 0, &base, &f[1..], &t)
    }
}

/// The inputs of every kind: two arrays of floats.
fn begin(d: Dialect) -> Gen {
    let ins = [(Ty::F, Slot::In(0)), (Ty::F, Slot::In(1))];
    Gen::new(d, &[(Ty::F, Slot::Out(0))], &ins)
}

/// Per group, the weights times the windows of all images.
pub(super) fn conv(d: Dialect, k: &Kernel, cv: &Conv) -> Option<Launch> {
    let mut g = begin(d);
    let s = Geometry::new(&mut g, cv, k);
    let oo: usize = cv.o.iter().product();
    let (a, b) = (
        Weights {
            s: &s,
            input: 1,
            turned: false,
        },
        Windows(&s),
    );
    let p = Product {
        batches: cv.g,
        m: cv.m,
        n: cv.n * oo,
        k: g.p(cv.c * cv.k.iter().product::<usize>()),
        a: &a,
        b: &b,
    };
    tiled(
        g,
        &p,
        |g| {
            g.push("int grp_ = b_;");
            None
        },
        |g, row, col| {
            let (n, o) = g.divmod(col, &s.oo);
            format!(
                "(({n} * {} + grp_) * {} + {row}) * {} + {o}",
                s.groups, s.m, s.oo.d
            )
        },
    )
}

/// The columns of the output's gradient that reach a pixel.
struct Reach<'a> {
    s: &'a Geometry<'a>,
    strides: Vec<super::gen::Divisor>,
    positions: Vec<String>,
}

impl Factor for Reach<'_> {
    fn k_fast(&self) -> bool {
        false
    }

    fn fixed(&self, g: &mut Gen, q: &str) -> Vec<String> {
        let s = self.s;
        let (n, x) = g.divmod(q, &s.plane);
        let base = g.v("fb");
        let (from, gs, m) = (&s.from[0], &s.groups, &s.m);
        line!(
            g,
            "int {base} = {from} + ({n} * {gs} + grp_) * {m} * {};",
            s.oo.d
        );
        let mut out = vec![base];
        for (x, pad) in g.coords(&x, s.i()).iter().zip(&s.pad) {
            let h = g.v("h");
            line!(g, "int {h} = {x} + {pad};");
            out.push(h);
        }
        out
    }

    fn at(&self, g: &mut Gen, f: &[String], k: &str) -> String {
        let s = self.s;
        let (m, tap) = g.divmod(k, &s.taps);
        let (ok, o) = (g.v("in"), g.v("o"));
        line!(g, "bool {ok} = true;");
        line!(g, "int {o} = 0;");
        for (d, t) in g.coords(&tap, s.k()).iter().enumerate() {
            let at = g.v("t");
            line!(g, "int {at} = {} - {t} * {};", f[1 + d], s.dil[d]);
            line!(g, "{ok} = {ok} && {at} >= 0;");
            line!(g, "if ({at} < 0) {at} = 0;");
            let (q, r) = g.divmod(&at, &self.strides[d]);
            let n = &self.positions[d];
            line!(g, "{ok} = {ok} && {r} == 0 && {q} < {n};");
            line!(g, "{o} = {o} * {n} + {q};");
        }
        format!("({ok} ? i0[{} + {m} * {} + {o}] : 0.0f)", f[0], s.oo.d)
    }
}

/// The image's gradient, of the output's and the weights: per group, the
/// weights turned times the gradients that reach each pixel.
pub(super) fn conv_image(d: Dialect, k: &Kernel, cv: &Conv) -> Option<Launch> {
    let mut g = begin(d);
    let s = Geometry::new(&mut g, cv, k);
    let plane: usize = cv.i.iter().product();
    let b = Reach {
        s: &s,
        strides: cv.stride[s.dims.clone()]
            .iter()
            .map(|&v| g.divisor(v))
            .collect(),
        positions: s.o().iter().map(|&v| g.p(v)).collect(),
    };
    let a = Weights {
        s: &s,
        input: 1,
        turned: true,
    };
    let p = Product {
        batches: cv.g,
        m: cv.c,
        n: cv.n * plane,
        k: g.p(cv.m * cv.k.iter().product::<usize>()),
        a: &a,
        b: &b,
    };
    tiled(
        g,
        &p,
        |g| {
            g.push("int grp_ = b_;");
            None
        },
        |g, row, col| {
            let (n, x) = g.divmod(col, &s.plane);
            format!(
                "(({n} * {} + grp_) * {} + {row}) * {} + {x}",
                s.groups, s.c, s.plane.d
            )
        },
    )
}

/// Rows of the output's gradient: of a channel, along items and positions.
struct Slopes<'a>(&'a Geometry<'a>);

impl Factor for Slopes<'_> {
    fn k_fast(&self) -> bool {
        true
    }

    fn fixed(&self, g: &mut Gen, q: &str) -> Vec<String> {
        let (f, s) = (g.v("fa"), self.0);
        line!(
            g,
            "int {f} = {} + (grp_ * {} + {q}) * {};",
            s.from[1],
            s.m,
            s.oo.d
        );
        vec![f]
    }

    fn at(&self, g: &mut Gen, f: &[String], k: &str) -> String {
        let s = self.0;
        let (n, o) = g.divmod(k, &s.oo);
        format!(
            "i1[{} + {n} * {} * {} * {} + {o}]",
            f[0], s.groups, s.m, s.oo.d
        )
    }
}

/// Rows of the windows: of a channel and a tap, along items and positions.
struct Taps<'a>(&'a Geometry<'a>);

impl Factor for Taps<'_> {
    fn k_fast(&self) -> bool {
        true
    }

    fn fixed(&self, g: &mut Gen, q: &str) -> Vec<String> {
        let s = self.0;
        let (ch, tap) = g.divmod(q, &s.taps);
        let base = g.v("fb");
        line!(
            g,
            "int {base} = {} + (grp_ * {} + {ch}) * {};",
            s.from[0],
            s.c,
            s.plane.d
        );
        let t = g.coords(&tap, s.k());
        let mut out = vec![base];
        out.extend(Geometry::scaled(g, &t, &s.dil, Some(&s.pad)));
        out
    }

    fn at(&self, g: &mut Gen, f: &[String], k: &str) -> String {
        let s = self.0;
        let (n, o) = g.divmod(k, &s.oo);
        let base = g.v("off");
        line!(
            g,
            "int {base} = {} + {n} * {} * {} * {};",
            f[0],
            s.groups,
            s.c,
            s.plane.d
        );
        let o = g.coords(&o, s.o());
        let o = Geometry::scaled(g, &o, &s.stride, None);
        s.pixel(g, 0, &base, &o, &f[1..])
    }
}

/// The weights' gradient, of the image and the output's: per group, the
/// gradient times the windows, turned, summed over items and positions.
pub(super) fn conv_weight(d: Dialect, k: &Kernel, cv: &Conv) -> Option<Launch> {
    let mut g = begin(d);
    let s = Geometry::new(&mut g, cv, k);
    let taps: usize = cv.k.iter().product();
    let (a, b) = (Slopes(&s), Taps(&s));
    let p = Product {
        batches: cv.g,
        m: cv.m,
        n: cv.c * taps,
        k: g.p(cv.n * cv.o.iter().product::<usize>()),
        a: &a,
        b: &b,
    };
    tiled(
        g,
        &p,
        |g| {
            g.push("int grp_ = b_;");
            None
        },
        |_, row, col| {
            format!(
                "((grp_ * {} + {row}) * {} * {} + {col})",
                s.m, s.c, s.taps.d
            )
        },
    )
}

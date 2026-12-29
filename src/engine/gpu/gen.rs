//! From kernels to the source of GPU kernels.
//!
//! [`plan`] turns a [`Kernel`] into launches: source, how many groups of
//! [`GROUP`] threads run it, and its parameters. Sizes, strides and the
//! constants of a program are parameters, so that kernels of one structure
//! share their source, and one that only differs from the last in its
//! constants takes them by [`Launch::args`] without being planned again.
//!
//! What has no source here, or indexes more than an `int` can, gives
//! `None` and runs on the host.

use super::dialect::{Dialect, Ty, GROUP, MATH, POOL, QUANT};
use crate::engine::backend::{Kernel, KernelOp};
use crate::engine::eval::{EOp, Instr, Src, REGS};
use crate::engine::graph::DType;
use crate::engine::half::words;
use crate::engine::view::{Dims, View, MAX_RANK};
use crate::engine::window::Slide;
use crate::tensor::conv::Conv;
use crate::tensor::quant::QType;
use std::fmt::Write;

/// Bits of the error word.
pub(super) const ERR_DIVIDE: u32 = 1;
pub(super) const ERR_INDEX: u32 = 2;

/// Where a launch finds a buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Slot {
    Out(usize),
    In(usize),
}

/// A generated kernel and how to run it.
#[derive(Debug)]
pub(super) struct Launch {
    pub(super) src: String,
    pub(super) groups: u32,
    pub(super) params: Vec<i32>,
    /// Parameters that are constants of the kernel, and their numbers
    /// among those that [`constants`] visits.
    pub(super) args: Vec<(usize, usize)>,
    /// Its outputs and then its inputs.
    pub(super) bufs: Vec<Slot>,
    pub(super) types: Vec<Ty>,
    /// Whether it can report an error.
    pub(super) fails: bool,
}

/// Visits the constants of `k` that change from step to step.
pub(super) fn constants(k: &Kernel, mut f: impl FnMut(u32)) {
    match &k.op {
        KernelOp::Fused { code, .. } => {
            for i in code {
                for s in [i.a, i.b, i.c] {
                    if let Src::Const(v) = s {
                        f(v.to_bits());
                    }
                }
            }
        }
        KernelOp::Fill(v) => f(v.to_bits()),
        KernelOp::Assemble { fill, .. } | KernelOp::Slide { fill, .. } => f(fill.to_bits()),
        KernelOp::Rand { seed, .. } => {
            #[allow(clippy::cast_possible_truncation)]
            f(*seed as u32);
            f((*seed >> 32) as u32);
        }
        _ => {}
    }
}

/// Adds a line to the body of a [`Gen`].
macro_rules! line {
    ($g:expr, $($f:tt)*) => {{
        let s = format!($($f)*);
        $g.push(&s);
    }};
}
pub(super) use line;

/// Views of one shape that are walked together, with the dimensions they
/// all run on over merged.
pub(super) struct Walk {
    pub(super) shape: Vec<usize>,
    pub(super) views: Vec<(usize, Vec<isize>)>,
}

impl Walk {
    pub(super) fn new(shape: &[usize], views: &[(usize, &[isize])]) -> Self {
        let mut out = Self {
            shape: Vec::new(),
            views: views.iter().map(|v| (v.0, Vec::new())).collect(),
        };
        for (d, &n) in shape.iter().enumerate() {
            if n == 1 {
                continue;
            }
            let runs = match out.shape.last() {
                Some(_) => (out.views.iter().zip(views))
                    .all(|(o, v)| o.1.last() == Some(&(v.1[d] * n.cast_signed()))),
                None => false,
            };
            if runs {
                if let Some(l) = out.shape.last_mut() {
                    *l *= n;
                }
                for (o, v) in out.views.iter_mut().zip(views) {
                    if let Some(s) = o.1.last_mut() {
                        *s = v.1[d];
                    }
                }
            } else {
                out.shape.push(n);
                for (o, v) in out.views.iter_mut().zip(views) {
                    o.1.push(v.1[d]);
                }
            }
        }
        out
    }

    pub(super) fn of(v: &View) -> Self {
        Self::new(v.shape.as_slice(), &[(v.offset, &v.strides)])
    }
}

/// A positive divisor as parameters: itself, and the multiplier and shift
/// that divide by it without a division.
#[derive(Clone)]
pub(super) struct Divisor {
    pub(super) d: String,
    mul: String,
    shift: String,
}

/// For `0 ≤ x < 2³¹`, `x / d` is `mulhi(2x, mul) >> shift`: with `shift =
/// ⌈log₂ d⌉` and `mul = ⌈2^(31+shift) / d⌉`, the quotient is too large by
/// less than `1/d`.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn magic(d: usize) -> (u32, u32) {
    let shift = usize::BITS - (d - 1).leading_zeros();
    let mul = (1u128 << (31 + shift)).div_ceil(d as u128);
    (mul as u32, shift)
}

/// The source of one kernel, as it is written.
pub(super) struct Gen {
    pub(super) d: Dialect,
    body: String,
    helpers: Vec<&'static str>,
    params: Vec<i32>,
    args: Vec<(usize, usize)>,
    vars: usize,
    outs: Vec<Ty>,
    ins: Vec<Ty>,
    bufs: Vec<Slot>,
    /// Whether a value did not fit a parameter.
    over: bool,
}

pub(super) fn ty(d: DType) -> Ty {
    match d {
        DType::I32 => Ty::I,
        DType::BF16 => Ty::Bf,
        DType::F16 => Ty::Half,
        DType::Quant(_) => Ty::Byte,
        _ => Ty::F,
    }
}

impl Gen {
    pub(super) fn new(d: Dialect, outs: &[(Ty, Slot)], ins: &[(Ty, Slot)]) -> Self {
        Self {
            d,
            body: String::new(),
            helpers: Vec::new(),
            params: Vec::new(),
            args: Vec::new(),
            vars: 0,
            outs: outs.iter().map(|o| o.0).collect(),
            ins: ins.iter().map(|o| o.0).collect(),
            bufs: outs.iter().chain(ins).map(|o| o.1).collect(),
            over: false,
        }
    }

    pub(super) fn push(&mut self, l: &str) {
        self.body.push('\t');
        self.body.push_str(l);
        self.body.push('\n');
    }

    /// `v` as a parameter.
    pub(super) fn p(&mut self, v: usize) -> String {
        self.pi(v.cast_signed())
    }

    pub(super) fn pi(&mut self, v: isize) -> String {
        let w = i32::try_from(v);
        self.over |= w.is_err();
        self.params.push(w.unwrap_or(0));
        self.d.param(self.params.len() - 1)
    }

    /// The float `v` as a parameter.
    pub(super) fn pf(&mut self, v: f32) -> String {
        self.params.push(v.to_bits().cast_signed());
        format!("fbits({})", self.d.param(self.params.len() - 1))
    }

    /// Constant `n` of the kernel, a float or an integer.
    fn arg(&mut self, n: usize, bits: u32, t: Ty) -> String {
        self.args.push((self.params.len(), n));
        self.params.push(bits.cast_signed());
        let p = self.d.param(self.params.len() - 1);
        if t == Ty::I {
            p
        } else {
            format!("fbits({p})")
        }
    }

    /// A fresh name.
    pub(super) fn v(&mut self, prefix: &str) -> String {
        self.vars += 1;
        format!("{prefix}{}", self.vars)
    }

    pub(super) fn help(&mut self, text: &'static str) {
        if !self.helpers.contains(&text) {
            self.helpers.push(text);
        }
    }

    /// Ends a kernel of `groups` groups.
    pub(super) fn finish(mut self, groups: usize) -> Option<Launch> {
        if self.over || groups > i32::MAX as usize / GROUP {
            return None;
        }
        if self.params.is_empty() {
            self.params.push(0);
        }
        Some(Launch {
            src: self.d.source(
                &self.helpers,
                &self.outs,
                &self.ins,
                self.params.len(),
                &self.body,
            ),
            groups: u32::try_from(groups).ok()?,
            fails: self.body.contains("report("),
            params: self.params,
            args: self.args,
            types: self.outs.iter().chain(&self.ins).copied().collect(),
            bufs: self.bufs,
        })
    }

    /// Starts a kernel of a thread for each of `n` elements, `i`.
    pub(super) fn each(&mut self, n: usize, i: &str) {
        line!(self, "if (gid >= uint({})) return;", self.p(n));
        line!(self, "int {i} = int(gid);");
    }

    /// Ends one.
    pub(super) fn finish_each(self, n: usize) -> Option<Launch> {
        self.finish(n.div_ceil(GROUP))
    }

    /// Sets the place that each view has for element `lin` in row-major
    /// order, and returns the variables.
    pub(super) fn offsets(&mut self, lin: &str, w: &Walk) -> Vec<String> {
        let one = w.shape.len() == 1;
        let mut names = Vec::new();
        let mut walked = false;
        for v in &w.views {
            let name = self.v("off");
            let o = self.p(v.0);
            if w.shape.is_empty() {
                line!(self, "int {name} = {o};");
            } else if one && v.1[0] == 1 {
                line!(self, "int {name} = {o} + {lin};");
            } else {
                line!(self, "int {name} = {o};");
                walked = true;
            }
            names.push(name);
        }
        if !walked {
            return names;
        }
        let c = self.index(lin, &w.shape);
        for (v, name) in w.views.iter().zip(&names) {
            for (c, &s) in c.iter().zip(&v.1) {
                if !(one && s == 1) && s != 0 {
                    line!(self, "{name} += {c} * {};", self.pi(s));
                }
            }
        }
        names
    }

    /// The coordinates of element `lin` of `shape`.
    pub(super) fn index(&mut self, lin: &str, shape: &[usize]) -> Vec<String> {
        let mut c = vec![String::new(); shape.len()];
        let rem = self.v("r");
        line!(self, "int {rem} = {lin};");
        for (d, name) in c.iter_mut().enumerate().rev() {
            *name = self.v("c");
            if d == 0 {
                line!(self, "int {name} = {rem};");
            } else {
                let n = self.p(shape[d]);
                line!(self, "int {name} = {rem} % {n}; {rem} /= {n};");
            }
        }
        c
    }

    pub(super) fn divisor(&mut self, d: usize) -> Divisor {
        let d = d.max(1);
        let (mul, shift) = magic(d);
        self.params.push(mul.cast_signed());
        let mul = self.d.param(self.params.len() - 1);
        Divisor {
            d: self.p(d),
            mul,
            shift: self.p(shift as usize),
        }
    }

    /// The quotient and the remainder of `x`, in `0..2³¹`.
    pub(super) fn divmod(&mut self, x: &str, d: &Divisor) -> (String, String) {
        let (q, r) = (self.v("q"), self.v("m"));
        let Divisor { d, mul, shift } = d;
        line!(
            self,
            "int {q} = int(mulhi(uint({x}) << 1, uint({mul})) >> uint({shift}));"
        );
        line!(self, "int {r} = {x} - {q} * {d};");
        (q, r)
    }

    /// [`index`](Gen::index) without divisions.
    pub(super) fn coords(&mut self, x: &str, shape: &[usize]) -> Vec<String> {
        let mut out = vec![String::new(); shape.len()];
        let mut x = x.to_string();
        for d in (1..shape.len()).rev() {
            let by = self.divisor(shape[d]);
            (x, out[d]) = self.divmod(&x, &by);
        }
        if let Some(o) = out.first_mut() {
            *o = x;
        }
        out
    }
}

fn quant(q: QType) -> &'static str {
    match q {
        QType::Q8_0 => "q8",
        QType::Q4K => "q4",
        QType::Q6K => "q6",
    }
}

/// Element `at` of input `i`, of a buffer of type `t`, as a value.
fn element(g: &mut Gen, i: usize, t: DType, at: &str) -> String {
    if let DType::Quant(q) = t {
        g.help(QUANT);
        return format!("dq_{}(i{i}, {at})", quant(q));
    }
    ty(t).load(&format!("i{i}[{at}]"))
}

/// The launches that compute `k`; `alias[i]` is the output whose memory
/// input `i` is.
pub(super) fn plan(
    d: Dialect,
    k: &Kernel,
    n_outs: usize,
    alias: &[Option<u8>],
) -> Option<Vec<Launch>> {
    let n = k.shape.numel();
    if n > i32::MAX as usize {
        return None;
    }
    let slot = |i: usize| match alias.get(i) {
        Some(Some(o)) => Slot::Out(usize::from(*o)),
        _ => Slot::In(i),
    };
    let out = Slot::Out(0);
    let one = |l: Option<Launch>| l.map(|l| vec![l]);
    match &k.op {
        KernelOp::Fused {
            code,
            stores,
            types,
        } => {
            let mut from = vec![Ty::F; k.views.len()];
            for i in code {
                if let Src::In(a) = i.a {
                    match i.op {
                        EOp::LoadB => from[usize::from(a)] = Ty::Bf,
                        EOp::LoadH => from[usize::from(a)] = Ty::Half,
                        _ => {}
                    }
                }
            }
            let outs: Vec<_> = (0..n_outs).map(|o| (ty(types[o]), Slot::Out(o))).collect();
            let ins: Vec<_> = from
                .iter()
                .enumerate()
                .map(|(i, &t)| (t, slot(i)))
                .collect();
            let mut g = Gen::new(d, &outs, &ins);
            g.each(n, "i");
            g.fused(code, &stores[..n_outs], k)?;
            one(g.finish_each(n))
        }
        KernelOp::Fill(v) => {
            let mut g = Gen::new(d, &[(Ty::I, out)], &[]);
            g.each(n, "i");
            line!(g, "o0[i] = {};", g.arg(0, v.to_bits(), Ty::I));
            one(g.finish_each(n))
        }
        KernelOp::Copy => one(copy(d, &k.views[0], out, slot(0))),
        KernelOp::Reduce { max, int, mask } => one(reduce(d, k, *max, *int, *mask)),
        KernelOp::MatMul => one(super::tiled::matmul(d, k)),
        KernelOp::HMatMul(t) => one(super::tiled::by_rows(d, k, ty(*t))),
        KernelOp::QMatMul(q, _) => one(qmatmul(d, k, *q)),
        KernelOp::Decode(q) => {
            let mut g = Gen::new(d, &[(Ty::F, out)], &[(Ty::Byte, slot(0))]);
            g.each(n, "i");
            line!(g, "o0[i] = {};", element(&mut g, 0, DType::Quant(*q), "i"));
            one(g.finish_each(n))
        }
        KernelOp::Assemble { fill, starts } => assemble(d, k, *fill, starts),
        KernelOp::Gather { axis, from } => one(gather(d, k, *axis, *from)),
        KernelOp::Take { axis, from } => one(take(d, k, *axis, *from)),
        KernelOp::Put { axis, of } => {
            let mut l = Vec::new();
            if slot(0) == Slot::In(0) {
                let mut v = View::contiguous(Dims::new(&[words(*of, n)]).ok()?);
                v.offset = words(*of, k.views[0].offset);
                l.push(copy(d, &v, out, Slot::In(0))?);
            }
            l.push(put(d, k, *axis, *of)?);
            Some(l)
        }
        KernelOp::ScatterAdd { axis, int } => {
            let t = if *int { Ty::I } else { Ty::F };
            scatter(d, k, *axis, t, true)
        }
        KernelOp::Scatter { axis } => scatter(d, k, *axis, Ty::I, false),
        KernelOp::Slide { kind, cv, fill } => one(match kind {
            Slide::Unfold => unfold(d, k, cv, *fill),
            Slide::Fold => fold(d, k, cv),
            Slide::MaxPool | Slide::PoolPlaces => pool(d, k, cv, *kind == Slide::PoolPlaces),
            Slide::MaxPoolGrad => pool_grad(d, k, cv),
            Slide::Conv => super::tiled::conv(d, k, cv),
            Slide::ConvImage => super::tiled::conv_image(d, k, cv),
            Slide::ConvWeight => super::tiled::conv_weight(d, k, cv),
        }),
        KernelOp::Rand { seed, normal } => one(random(d, n, *seed, *normal)),
        KernelOp::Whole { op, .. } => one(super::lines::whole(d, k, op)),
    }
}

/// The elements of a view in row-major order, as 32-bit words.
fn copy(d: Dialect, v: &View, to: Slot, from: Slot) -> Option<Launch> {
    let n = v.shape.numel();
    let mut g = Gen::new(d, &[(Ty::I, to)], &[(Ty::I, from)]);
    g.each(n, "i");
    let off = g.offsets("i", &Walk::of(v));
    line!(g, "o0[i] = i0[{}];", off[0]);
    g.finish_each(n)
}

impl Gen {
    fn fused(&mut self, code: &[Instr], stores: &[u8], k: &Kernel) -> Option<()> {
        let views: Vec<_> = (k.views.iter())
            .map(|v| (v.offset, v.strides.as_slice()))
            .collect();
        // The views may be coalesced already, each its own way.
        let same = k.views.windows(2).all(|w| w[0].shape == w[1].shape);
        let off: Vec<String> = if same && !k.views.is_empty() {
            self.offsets("i", &Walk::new(k.views[0].shape.as_slice(), &views))
        } else {
            let walks: Vec<_> = k.views.iter().map(Walk::of).collect();
            (walks.iter()).flat_map(|w| self.offsets("i", w)).collect()
        };
        let mut regs: Vec<Option<(String, Ty)>> = vec![None; REGS];
        let mut consts = 0;
        for i in code {
            let (mut arg, mut cs) = ([const { String::new() }; 3], [0; 3]);
            for (c, s) in cs.iter_mut().zip([i.a, i.b, i.c]) {
                *c = consts;
                consts += usize::from(matches!(s, Src::Const(_)));
            }
            let (takes, makes) = kinds(i.op);
            for (j, t) in takes.iter().enumerate() {
                let s = [i.a, i.b, i.c][j];
                arg[j] = match s {
                    Src::Const(v) => self.arg(cs[j], v.to_bits(), *t),
                    Src::Reg(r) => {
                        let (name, is) = regs.get(usize::from(r))?.clone()?;
                        match (is == Ty::I, *t == Ty::I) {
                            (true, false) => format!("fbits({name})"),
                            (false, true) => format!("int(ubits({name}))"),
                            _ => name,
                        }
                    }
                    Src::In(a) => {
                        let a = usize::from(a);
                        let from = *self.ins.get(a)?;
                        let x = from.load(&format!("i{a}[{}]", off.get(a)?));
                        if *t == Ty::I {
                            format!("int(ubits({x}))")
                        } else {
                            x
                        }
                    }
                };
            }
            let [a, b, c] = arg;
            let e = self.apply(i.op, &a, &b, &c);
            let name = self.v("v");
            line!(self, "{} {name} = {e};", makes.value());
            *regs.get_mut(usize::from(i.dst))? = Some((name, makes));
        }
        for (o, &r) in stores.iter().enumerate() {
            let (name, is) = regs.get(usize::from(r))?.clone()?;
            let t = *self.outs.get(o)?;
            let x = match (is == Ty::I, t == Ty::I) {
                (true, false) => format!("fbits({name})"),
                (false, true) => format!("int(ubits({name}))"),
                _ => name,
            };
            line!(self, "o{o}[i] = {};", t.store(&x));
        }
        Some(())
    }

    fn apply(&mut self, op: EOp, a: &str, b: &str, c: &str) -> String {
        let ints = |o: &str| format!("int(uint({a}) {o} uint({b}))");
        let mut call = |f: &str| {
            self.help(MATH);
            format!("{f}({a})")
        };
        match op {
            EOp::Load | EOp::LoadB | EOp::LoadH | EOp::Widen => a.into(),
            EOp::Neg => format!("-{a}"),
            EOp::Exp2 => format!("exp2({a})"),
            EOp::Log2 => format!("log2({a})"),
            EOp::Sin => format!("sin({a})"),
            EOp::Cos => format!("cos({a})"),
            EOp::Sqrt => format!("sqrt({a})"),
            EOp::Recip => format!("1.0f / {a}"),
            EOp::Exp => format!("exp({a})"),
            EOp::Ln => format!("log({a})"),
            EOp::Pow => {
                self.help(MATH);
                format!("pow_({a}, {b})")
            }
            EOp::Tanh => format!("tanh({a})"),
            EOp::Trunc => format!("trunc({a})"),
            EOp::Sigmoid => call("sigmoid_"),
            EOp::Silu => call("silu_"),
            EOp::GeluTanh => call("gelu_tanh"),
            EOp::Gelu => call("gelu_"),
            EOp::Erf | EOp::FastErf => call("sp_erf"),
            EOp::Log1p => call("sp_log1p"),
            EOp::Expm1 => call("sp_expm1"),
            EOp::ErfInv => call("sp_erfinv"),
            EOp::Lgamma => call("sp_lgamma"),
            EOp::Digamma => call("sp_digamma"),
            EOp::Trigamma => call("sp_trigamma"),
            EOp::RoundE4 => call("e4m3"),
            EOp::RoundE5 => call("e5m2"),
            EOp::BitsE4 => call("e4bits"),
            EOp::OfBitsE4 => call("ofe4"),
            EOp::ToI => call("f2i"),
            EOp::ToU => call("f2u"),
            EOp::OddI => call("oddi"),
            EOp::OddU => {
                self.help(MATH);
                format!("odd(0u, uint({a}))")
            }
            EOp::RoundB => format!("bf2f(f2bf({a}))"),
            EOp::RoundH => format!("h2f(f2h({a}))"),
            EOp::BitsH => format!("int(f2h({a}))"),
            EOp::OfBitsH => format!("h2f(ushort({a} & 0xffff))"),
            EOp::Add => format!("{a} + {b}"),
            EOp::Mul => format!("{a} * {b}"),
            EOp::Max | EOp::MaxI => format!("mx({a}, {b})"),
            EOp::Lt => format!("{a} < {b} ? 1.0f : 0.0f"),
            EOp::Eq => format!("{a} == {b} ? 1.0f : 0.0f"),
            EOp::Mod => format!("fmod({a}, {b})"),
            EOp::Where => format!("{a} != 0.0f ? {b} : {c}"),
            EOp::WhereI => format!("{a} != 0 ? {b} : {c}"),
            EOp::NegI => format!("int(0u - uint({a}))"),
            EOp::AddI => ints("+"),
            EOp::MulI => ints("*"),
            EOp::LtI => format!("{a} < {b} ? 1 : 0"),
            EOp::EqI => format!("{a} == {b} ? 1 : 0"),
            EOp::ModI => {
                self.help(MATH);
                line!(self, "if ({b} == 0) report(err, {ERR_DIVIDE}u);");
                format!("remz({a}, {b})")
            }
            EOp::DivZ => {
                self.help(MATH);
                format!("divz({a}, {b})")
            }
            EOp::RemZ => {
                self.help(MATH);
                format!("remz({a}, {b})")
            }
            EOp::DivU => format!("{b} == 0 ? 0 : {}", ints("/")),
            EOp::RemU => format!("{b} == 0 ? 0 : {}", ints("%")),
            EOp::And => ints("&"),
            EOp::Or => ints("|"),
            EOp::Xor => ints("^"),
            EOp::Shl => format!("uint({b}) >= 32u ? 0 : {}", ints("<<")),
            EOp::ShrU => format!("uint({b}) >= 32u ? 0 : {}", ints(">>")),
            EOp::Shr => format!("{a} >> (uint({b}) > 31u ? 31u : uint({b}))"),
            EOp::ToF => format!("float({a})"),
            EOp::ToFU => format!("float(uint({a}))"),
        }
    }
}

/// The types of the operands of `op`, and of its result.
fn kinds(op: EOp) -> (&'static [Ty], Ty) {
    use Ty::{F, I};
    match op {
        EOp::Add | EOp::Mul | EOp::Max | EOp::Lt | EOp::Eq | EOp::Mod | EOp::Pow => (&[F, F], F),
        EOp::Where => (&[F, F, F], F),
        EOp::NegI => (&[I], I),
        EOp::AddI
        | EOp::MulI
        | EOp::MaxI
        | EOp::LtI
        | EOp::EqI
        | EOp::ModI
        | EOp::DivZ
        | EOp::RemZ
        | EOp::And
        | EOp::Or
        | EOp::Xor
        | EOp::Shl
        | EOp::Shr
        | EOp::DivU
        | EOp::RemU
        | EOp::ShrU => (&[I, I], I),
        EOp::WhereI => (&[I, I, I], I),
        EOp::ToI | EOp::ToU | EOp::BitsH | EOp::BitsE4 => (&[F], I),
        EOp::ToF | EOp::ToFU | EOp::OddI | EOp::OddU | EOp::OfBitsH | EOp::OfBitsE4 => (&[I], F),
        _ => (&[F], F),
    }
}

/// Adds `x` to the sum `s`, and what rounding lost to `e`.
const SUM: &str =
    "{ float x_ = X, t_ = s + x_, b_ = t_ - s; e += (s - (t_ - b_)) + (x_ - b_); s = t_; }";
/// The sum, unless it is not finite.
const TOTAL: &str = "(e == e ? s + e : s)";

/// Each output combines what it reduces in order, a thread per output, or,
/// if few outputs reduce much, a group per output. Sums of floats carry
/// what rounding loses along, as the CPU's sum in `f64`.
fn reduce(d: Dialect, k: &Kernel, max: bool, int: bool, mask: u8) -> Option<Launch> {
    let v = k.views.first()?;
    let (mut kept, mut red) = ((Vec::new(), Vec::new()), (Vec::new(), Vec::new()));
    for i in 0..v.shape.rank() {
        let to = if mask >> i & 1 == 1 {
            &mut red
        } else {
            &mut kept
        };
        to.0.push(v.shape[i]);
        to.1.push(v.strides[i]);
    }
    let n = k.shape.numel();
    let kept = Walk::new(&kept.0, &[(v.offset, &kept.1)]);
    let red = Walk::new(&red.0, &[(0, &red.1)]);
    let size: usize = red.shape.iter().product();
    let t = if int { Ty::I } else { Ty::F };
    let fsum = !max && !int;
    let mut g = Gen::new(d, &[(t, Slot::Out(0))], &[(t, Slot::In(0))]);
    let first = match (max, int) {
        (false, false) => "0.0f",
        (false, true) => "0",
        (true, false) => "fbits(0xff800000u)",
        (true, true) => "(-2147483647 - 1)",
    };
    let join = |a: &str, b: &str| match (max, int) {
        (true, _) => format!("mx({a}, {b})"),
        (false, true) => format!("int(uint({a}) + uint({b}))"),
        (false, false) => format!("{a} + {b}"),
    };
    let start = |g: &mut Gen| {
        line!(g, "{} s = {first};", t.value());
        if fsum {
            g.push("float e = 0.0f;");
        }
    };
    let step = |g: &mut Gen, x: &str| {
        if fsum {
            g.push(&SUM.replace('X', x));
        } else {
            line!(g, "s = {};", join("s", x));
        }
    };
    let total = if fsum { TOTAL } else { "s" };
    if size >= 1024 || size >= 128 && n < 4096 {
        g.push("int i = int(bid);");
        let base = g.offsets("i", &kept);
        start(&mut g);
        line!(
            g,
            "for (int j = int(tid); j < {}; j += {GROUP}) {{",
            g.p(size)
        );
        let off = g.offsets("j", &red);
        step(&mut g, &format!("i0[{} + {}]", base[0], off[0]));
        g.push("}");
        line!(g, "{} {} part[{GROUP}];", d.shared(), t.value());
        line!(g, "part[tid] = {total};");
        line!(g, "{};", d.sync());
        let wave = d.wave;
        line!(
            g,
            "for (uint w = {}u; w >= {}u; w >>= 1) {{",
            GROUP / 2,
            wave.max(1)
        );
        line!(
            g,
            "\tif (tid < w) part[tid] = {};",
            join("part[tid]", "part[tid + w]")
        );
        line!(g, "\t{};", d.sync());
        g.push("}");
        if wave == 0 {
            g.push("if (tid == 0) o0[i] = part[0];");
        } else {
            line!(g, "if (tid < {wave}u) {{");
            line!(g, "\t{} v = part[tid];", t.value());
            let next = join("v", &d.down("v", "w", wave));
            line!(
                g,
                "\tfor (uint w = {}u; w > 0u; w >>= 1) v = {next};",
                wave / 2
            );
            g.push("\tif (tid == 0) o0[i] = v;");
            g.push("}");
        }
        return g.finish(n);
    }
    g.each(n, "i");
    let mut off = g.offsets("i", &kept).swap_remove(0);
    start(&mut g);
    for (&m, &s) in red.shape.iter().zip(&red.views[0].1) {
        let (a, next) = (g.v("a"), g.v("off"));
        line!(g, "for (int {a} = 0; {a} < {}; {a}++) {{", g.p(m));
        line!(g, "int {next} = {off} + {a} * {};", g.pi(s));
        off = next;
    }
    step(&mut g, &format!("i0[{off}]"));
    for _ in &red.shape {
        g.push("}");
    }
    line!(g, "o0[i] = {total};");
    g.finish_each(n)
}

/// The products of a group: 32 threads share the row of each and add up
/// their parts in a tree.
fn qmatmul(d: Dialect, k: &Kernel, q: QType) -> Option<Launch> {
    let (vx, vw) = (&k.views[0], &k.views[1]);
    let (rows, cols) = (vw.shape[0], vw.shape[1]);
    if q.bytes(rows.checked_mul(cols)?)? > i32::MAX as usize {
        return None;
    }
    let n = k.shape.numel();
    let per = GROUP / 32;
    let ins = [(Ty::F, Slot::In(0)), (Ty::Byte, Slot::In(1))];
    let mut g = Gen::new(d, &[(Ty::F, Slot::Out(0))], &ins);
    g.help(QUANT);
    g.push("int sub = int(tid) / 32, lane = int(tid) % 32;");
    line!(g, "int o = int(bid) * {per} + sub;");
    line!(g, "bool live = o < {};", g.p(n));
    let r = g.p(rows);
    line!(g, "int col = live ? o % {r} : 0, row = live ? o / {r} : 0;");
    line!(g, "int ox = {} + row * {};", g.p(vx.offset), g.p(cols));
    line!(
        g,
        "const {} uchar* w = i1 + col * {};",
        d.global(),
        g.p(cols / q.block_size() * q.block_bytes())
    );
    g.push("float acc = 0.0f;");
    let subs = g.p(cols / 32);
    line!(g, "for (int s = live ? lane : {subs}; s < {subs}; s += 32)");
    line!(g, "\tacc = dot32_{}(w, s, i0, ox + s * 32, acc);", quant(q));
    if d.wave >= 32 {
        let next = d.down("acc", "st", 32);
        line!(
            g,
            "for (uint st = 16u; st > 0u; st >>= 1) acc = acc + {next};"
        );
        g.push("if (live && lane == 0) o0[o] = acc;");
    } else {
        line!(g, "{} float part[{GROUP}];", d.shared());
        g.push("part[tid] = acc;");
        line!(g, "{};", d.sync());
        g.push("for (int st = 16; st > 0; st >>= 1) {");
        g.push("\tif (lane < st) part[tid] = part[tid] + part[tid + st];");
        line!(g, "\t{};", d.sync());
        g.push("}");
        g.push("if (live && lane == 0) o0[o] = part[tid];");
    }
    g.finish(n.div_ceil(per))
}

/// The background, unless the pieces leave none, and then each piece.
fn assemble(
    d: Dialect,
    k: &Kernel,
    fill: f32,
    starts: &[[usize; MAX_RANK]],
) -> Option<Vec<Launch>> {
    let r = k.shape.rank();
    let apart = |a: usize, b: usize| {
        (0..r).any(|x| {
            let (sa, sb) = (starts[a][x], starts[b][x]);
            sa + k.views[a].shape[x] <= sb || sb + k.views[b].shape[x] <= sa
        })
    };
    let covered = starts.len() <= 64
        && k.views.iter().map(|v| v.shape.numel()).sum::<usize>() == k.shape.numel()
        && (0..starts.len()).all(|a| (0..a).all(|b| apart(a, b)));
    let mut out = Vec::new();
    if !covered {
        let n = k.shape.numel();
        let mut g = Gen::new(d, &[(Ty::I, Slot::Out(0))], &[]);
        g.each(n, "i");
        line!(g, "o0[i] = {};", g.arg(0, fill.to_bits(), Ty::I));
        out.push(g.finish_each(n)?);
    }
    let whole = View::contiguous(k.shape);
    for (i, (v, s)) in k.views.iter().zip(starts).enumerate() {
        let n = v.shape.numel();
        if n == 0 {
            continue;
        }
        let to = whole.shrink(s, v.shape);
        let mut g = Gen::new(d, &[(Ty::I, Slot::Out(0))], &[(Ty::I, Slot::In(i))]);
        g.each(n, "i");
        let w = Walk::new(
            v.shape.as_slice(),
            &[(to.offset, &to.strides), (v.offset, &v.strides)],
        );
        let off = g.offsets("i", &w);
        line!(g, "o0[{}] = i0[{}];", off[0], off[1]);
        out.push(g.finish_each(n)?);
    }
    Some(out)
}

/// The type an element moves as: bits, where it is not converted.
fn moved(from: DType) -> Ty {
    match ty(from) {
        Ty::F => Ty::I,
        t => t,
    }
}

fn gather(d: Dialect, k: &Kernel, axis: usize, from: DType) -> Option<Launch> {
    let (v, vi) = (&k.views[0], &k.views[1]);
    let t = moved(from);
    let ins = [(t, Slot::In(0)), (Ty::I, Slot::In(1))];
    let to = if t == Ty::I { Ty::I } else { Ty::F };
    let n = k.shape.numel();
    let mut g = Gen::new(d, &[(to, Slot::Out(0))], &ins);
    g.each(n, "i");
    let mut base = v.strides;
    base[axis] = 0;
    let w = Walk::new(
        vi.shape.as_slice(),
        &[(vi.offset, &vi.strides), (v.offset, &base)],
    );
    let off = g.offsets("i", &w);
    line!(g, "int j = i1[{}];", off[0]);
    line!(g, "if (j < 0 || j >= {}) {{", g.p(v.shape[axis]));
    line!(g, "\treport(err, {ERR_INDEX}u);");
    g.push("\to0[i] = 0;");
    g.push("\treturn;");
    g.push("}");
    line!(g, "int at = {} + j * {};", off[1], g.pi(v.strides[axis]));
    let from = if t == Ty::I { DType::I32 } else { from };
    line!(g, "o0[i] = {};", element(&mut g, 0, from, "at"));
    g.finish_each(n)
}

/// The sizes before, along and after an axis.
fn split(s: &Dims, axis: usize) -> [usize; 3] {
    let s = s.as_slice();
    let (lead, rest) = s.split_at(axis.min(s.len()));
    let (a, tail) = rest.split_first().unwrap_or((&1, &[]));
    [lead.iter().product(), *a, tail.iter().product()]
}

fn take(d: Dialect, k: &Kernel, axis: usize, from: DType) -> Option<Launch> {
    let (v, vi) = (&k.views[0], &k.views[1]);
    let [_, a, post] = split(&v.shape, axis);
    if a == 0 {
        return None;
    }
    let t = moved(from);
    let ins = [(t, Slot::In(0)), (Ty::I, Slot::In(1))];
    let to = if t == Ty::I { Ty::I } else { Ty::F };
    let n = k.shape.numel();
    let mut g = Gen::new(d, &[(to, Slot::Out(0))], &ins);
    g.each(n, "i");
    let (w, m, a) = (g.p(post), g.p(vi.shape.numel()), g.p(a));
    line!(g, "int row = i / {w}, c = i % {w};");
    line!(g, "int j = i1[{} + row % {m}];", g.p(vi.offset));
    line!(g, "j = j < 0 ? 0 : j >= {a} ? {a} - 1 : j;");
    line!(
        g,
        "int at = {} + (row / {m} * {a} + j) * {w} + c;",
        g.p(v.offset)
    );
    let from = if t == Ty::I { DType::I32 } else { from };
    line!(g, "o0[i] = {};", element(&mut g, 0, from, "at"));
    g.finish_each(n)
}

/// A thread writes one element of every slice in turn, so that the last of
/// two slices at one place stays.
fn put(d: Dialect, k: &Kernel, axis: usize, of: DType) -> Option<Launch> {
    let (vi, vs) = (&k.views[1], &k.views[2]);
    let [pre, a, post] = split(&k.shape, axis);
    let t = moved(of);
    let ins = [(Ty::I, Slot::In(1)), (t, Slot::In(2))];
    let mut g = Gen::new(d, &[(t, Slot::Out(0))], &ins);
    g.each(pre * post, "i");
    let (w, m, a) = (g.p(post), g.p(vi.shape.numel()), g.p(a));
    line!(g, "int p_ = i / {w}, c = i % {w};");
    let (oi, os) = (g.p(vi.offset), g.p(vs.offset));
    line!(g, "for (int e = 0; e < {m}; e++) {{");
    line!(g, "\tint j = i0[{oi} + e];");
    line!(g, "\tj = j < 0 ? 0 : j >= {a} ? {a} - 1 : j;");
    line!(
        g,
        "\to0[(p_ * {a} + j) * {w} + c] = i1[{os} + (p_ * {m} + e) * {w} + c];"
    );
    g.push("}");
    g.finish_each(pre * post)
}

/// A copy, and then a thread for each line of updates along the axis,
/// which makes them in order. Few long lines would be few threads: they
/// run on the host.
fn scatter(d: Dialect, k: &Kernel, axis: usize, t: Ty, add: bool) -> Option<Vec<Launch>> {
    let (vd, vi, vs) = (&k.views[0], &k.views[1], &k.views[2]);
    let first = copy(d, vd, Slot::Out(0), Slot::In(0))?;
    let len = vi.shape[axis];
    if vi.shape.numel() == 0 {
        return Some(vec![first]);
    }
    let lines = vi.shape.numel() / len;
    if lines < 32 && len > 4096 {
        return None;
    }
    let to = View::contiguous(k.shape);
    let cut = |s: &[isize]| -> Vec<isize> {
        let mut s = s[..vi.shape.rank()].to_vec();
        s.remove(axis);
        s
    };
    let mut rest = vi.shape.as_slice().to_vec();
    rest.remove(axis);
    let w = Walk::new(
        &rest,
        &[
            (0, &cut(&to.strides)),
            (vi.offset, &cut(&vi.strides)),
            (vs.offset, &cut(&vs.strides)),
        ],
    );
    let ins = [(Ty::I, Slot::In(1)), (t, Slot::In(2))];
    let mut g = Gen::new(d, &[(t, Slot::Out(0))], &ins);
    g.each(lines, "line");
    let off = g.offsets("line", &w);
    let (so, si, su) = (
        g.pi(to.strides[axis]),
        g.pi(vi.strides[axis]),
        g.pi(vs.strides[axis]),
    );
    line!(g, "for (int j = 0; j < {}; j++) {{", g.p(len));
    line!(g, "\tint to = i0[{} + j * {si}];", off[1]);
    line!(g, "\tif (to < 0 || to >= {}) {{", g.p(k.shape[axis]));
    line!(g, "\t\treport(err, {ERR_INDEX}u);");
    g.push("\t\tcontinue;");
    g.push("\t}");
    let (o, x) = (
        format!("o0[{} + to * {so}]", off[0]),
        format!("i1[{} + j * {su}]", off[2]),
    );
    match (add, t) {
        (false, _) => line!(g, "\t{o} = {x};"),
        (true, Ty::I) => line!(g, "\t{o} = int(uint({o}) + uint({x}));"),
        (true, _) => line!(g, "\t{o} = {o} + {x};"),
    }
    g.push("}");
    Some(vec![first, g.finish_each(lines)?])
}

/// The dimensions of a window that are more than leading ones.
pub(super) fn spatial(cv: &Conv) -> std::ops::Range<usize> {
    let used = |d: usize| cv.i[d] != 1 || cv.k[d] != 1 || cv.pad[d] != 0 || cv.o[d] != 1;
    (0..2).find(|&d| used(d)).unwrap_or(2)..3
}

/// `[…, i]` to `[…, k, o]`.
fn unfold(d: Dialect, k: &Kernel, cv: &Conv, fill: f32) -> Option<Launch> {
    let n = k.shape.numel();
    let mut g = Gen::new(d, &[(Ty::I, Slot::Out(0))], &[(Ty::I, Slot::In(0))]);
    g.each(n, "i");
    let sp = spatial(cv);
    let mut shape = vec![n / (cv.k.iter().product::<usize>() * cv.o.iter().product::<usize>())];
    shape.extend(&cv.k[sp.clone()]);
    shape.extend(&cv.o[sp.clone()]);
    let c = g.index("i", &shape);
    let s = sp.len();
    line!(g, "int off = {};", c[0]);
    g.push("bool inside = true;");
    for (q, x) in sp.enumerate() {
        let (at, size) = (g.v("x"), g.p(cv.i[x]));
        let (kk, o) = (&c[1 + q], &c[1 + s + q]);
        line!(
            g,
            "int {at} = {o} * {} - {} + {kk} * {};",
            g.p(cv.stride[x]),
            g.p(cv.pad[x]),
            g.p(cv.dil[x])
        );
        line!(g, "inside = inside && {at} >= 0 && {at} < {size};");
        line!(g, "off = off * {size} + {at};");
    }
    line!(
        g,
        "o0[i] = inside ? i0[{} + off] : {};",
        g.p(k.views[0].offset),
        g.arg(0, fill.to_bits(), Ty::I)
    );
    g.finish_each(n)
}

/// `[…, k, o]` to `[…, i]`: an element adds the window elements over it.
fn fold(d: Dialect, k: &Kernel, cv: &Conv) -> Option<Launch> {
    let n = k.shape.numel();
    let mut g = Gen::new(d, &[(Ty::F, Slot::Out(0))], &[(Ty::F, Slot::In(0))]);
    g.each(n, "i");
    let sp = spatial(cv);
    let mut shape = vec![n / cv.i.iter().product::<usize>()];
    shape.extend(&cv.i[sp.clone()]);
    let c = g.index("i", &shape);
    let (taps, oo) = (
        cv.k.iter().product::<usize>(),
        cv.o.iter().product::<usize>(),
    );
    line!(g, "int kat = {} * {}, oat = 0;", c[0], g.p(taps * oo));
    let (mut kat, mut oat) = ("0".to_string(), "0".to_string());
    g.push("float acc = 0.0f;");
    for (q, x) in sp.clone().enumerate() {
        let (kv, t, o, ka, oa) = (g.v("k"), g.v("t"), g.v("o"), g.v("ka"), g.v("oa"));
        let (kn, st, on) = (g.p(cv.k[x]), g.p(cv.stride[x]), g.p(cv.o[x]));
        line!(g, "for (int {kv} = 0; {kv} < {kn}; {kv}++) {{");
        line!(
            g,
            "int {t} = {} + {} - {kv} * {};",
            c[1 + q],
            g.p(cv.pad[x]),
            g.p(cv.dil[x])
        );
        line!(g, "if ({t} < 0 || {t} % {st} != 0) continue;");
        line!(g, "int {o} = {t} / {st};");
        line!(g, "if ({o} >= {on}) continue;");
        line!(
            g,
            "int {ka} = {kat} * {kn} + {kv}, {oa} = {oat} * {on} + {o};"
        );
        (kat, oat) = (ka, oa);
    }
    line!(
        g,
        "acc = acc + i0[{} + kat + {kat} * {} + {oat}];",
        g.p(k.views[0].offset),
        g.p(oo)
    );
    for _ in sp {
        g.push("}");
    }
    g.push("o0[i] = acc;");
    g.finish_each(n)
}

/// Finds the place `best` of the first largest element of the window at
/// the positions `o` of the plane at `base`.
fn largest(g: &mut Gen, cv: &Conv, o: &[String], base: &str) {
    g.help(POOL);
    let sp = spatial(cv);
    g.push("int best = 0;");
    g.push("uint top = 0u;");
    g.push("bool some = false;");
    let mut at = "0".to_string();
    for (q, x) in sp.clone().enumerate() {
        let (kv, i, a) = (g.v("k"), g.v("x"), g.v("a"));
        let size = g.p(cv.i[x]);
        line!(g, "for (int {kv} = 0; {kv} < {}; {kv}++) {{", g.p(cv.k[x]));
        line!(
            g,
            "int {i} = {} * {} - {} + {kv} * {};",
            o[q],
            g.p(cv.stride[x]),
            g.p(cv.pad[x]),
            g.p(cv.dil[x])
        );
        line!(g, "if ({i} < 0 || {i} >= {size}) continue;");
        line!(g, "int {a} = {at} * {size} + {i};");
        at = a;
    }
    line!(g, "uint key = poolkey(i0[{base} + {at}]);");
    line!(
        g,
        "if (!some || key > top) {{ some = true; top = key; best = {at}; }}"
    );
    for _ in sp {
        g.push("}");
    }
}

fn pool(d: Dialect, k: &Kernel, cv: &Conv, places: bool) -> Option<Launch> {
    let n = k.shape.numel();
    let to = if places { Ty::I } else { Ty::F };
    let mut g = Gen::new(d, &[(to, Slot::Out(0))], &[(Ty::F, Slot::In(0))]);
    g.each(n, "i");
    let sp = spatial(cv);
    let mut shape = vec![n / cv.o.iter().product::<usize>()];
    shape.extend(&cv.o[sp]);
    let c = g.index("i", &shape);
    line!(
        g,
        "int base = {} + {} * {};",
        g.p(k.views[0].offset),
        c[0],
        g.p(cv.i.iter().product())
    );
    largest(&mut g, cv, &c[1..], "base");
    if places {
        g.push("o0[i] = best;");
    } else {
        g.push("o0[i] = some ? i0[base + best] : fbits(0xff800000u);");
    }
    g.finish_each(n)
}

/// An element of the image adds the gradients of the windows whose first
/// largest it is.
fn pool_grad(d: Dialect, k: &Kernel, cv: &Conv) -> Option<Launch> {
    let n = k.shape.numel();
    let ins = [(Ty::F, Slot::In(0)), (Ty::F, Slot::In(1))];
    let mut g = Gen::new(d, &[(Ty::F, Slot::Out(0))], &ins);
    g.each(n, "i");
    let sp = spatial(cv);
    let plane: usize = cv.i.iter().product();
    let mut shape = vec![n / plane];
    shape.extend(&cv.i[sp.clone()]);
    let c = g.index("i", &shape);
    let plane = g.p(plane);
    line!(
        g,
        "int base = {} + {} * {plane};",
        g.p(k.views[0].offset),
        c[0]
    );
    line!(g, "int me = i % {plane};");
    line!(
        g,
        "int dy = {} + {} * {};",
        g.p(k.views[1].offset),
        c[0],
        g.p(cv.o.iter().product())
    );
    g.push("float acc = 0.0f;");
    let (mut names, mut oat) = (Vec::new(), "0".to_string());
    for (q, x) in sp.clone().enumerate() {
        let (kv, t, o, oa) = (g.v("k"), g.v("t"), g.v("o"), g.v("oa"));
        let (st, on) = (g.p(cv.stride[x]), g.p(cv.o[x]));
        line!(g, "for (int {kv} = 0; {kv} < {}; {kv}++) {{", g.p(cv.k[x]));
        line!(
            g,
            "int {t} = {} + {} - {kv} * {};",
            c[1 + q],
            g.p(cv.pad[x]),
            g.p(cv.dil[x])
        );
        line!(g, "if ({t} < 0 || {t} % {st} != 0) continue;");
        line!(g, "int {o} = {t} / {st};");
        line!(g, "if ({o} >= {on}) continue;");
        line!(g, "int {oa} = {oat} * {on} + {o};");
        names.push(o);
        oat = oa;
    }
    largest(&mut g, cv, &names, "base");
    line!(g, "if (best == me) acc = acc + i1[dy + {oat}];");
    for _ in sp {
        g.push("}");
    }
    g.push("o0[i] = acc;");
    g.finish_each(n)
}

/// Philox4x32-10, element for element as on the CPU.
fn random(d: Dialect, n: usize, seed: u64, normal: bool) -> Option<Launch> {
    let mut g = Gen::new(d, &[(Ty::F, Slot::Out(0))], &[]);
    g.each(n, "i");
    #[allow(clippy::cast_possible_truncation)]
    let (lo, hi) = (seed as u32, (seed >> 32) as u32);
    g.push("uint w0 = uint(i / 4), w1 = 0u, w2 = 0u, w3 = 0u;");
    line!(
        g,
        "uint key0 = uint({}), key1 = uint({});",
        g.arg(0, lo, Ty::I),
        g.arg(1, hi, Ty::I)
    );
    for l in [
        "for (int round = 0; round < 10; round++) {",
        "\tif (round > 0) { key0 += 0x9E3779B9u; key1 += 0xBB67AE85u; }",
        "\tuint hi0 = mulhi(0xD2511F53u, w0), lo0 = 0xD2511F53u * w0;",
        "\tuint hi1 = mulhi(0xCD9E8D57u, w2), lo1 = 0xCD9E8D57u * w2;",
        "\tuint y0 = hi1 ^ w1 ^ key0, y2 = hi0 ^ w3 ^ key1;",
        "\tw0 = y0; w1 = lo1; w2 = y2; w3 = lo0;",
        "}",
        "int lane = i % 4;",
    ] {
        g.push(l);
    }
    if normal {
        for l in [
            "uint wa = lane < 2 ? w0 : w2, wb = lane < 2 ? w1 : w3;",
            "float u1 = float((wa >> 8) + 1u) * 5.9604644775390625e-8f;",
            "float u2 = float(wb >> 8) * 5.9604644775390625e-8f;",
            "float r = sqrt(-2.0f * log(u1));",
            // Doubling is exact; a product by 2π would round the angle.
            "o0[i] = (lane & 1) == 0 ? r * cos_pi(2.0f * u2) : r * sin_pi(2.0f * u2);",
        ] {
            g.push(l);
        }
    } else {
        g.push("uint w = lane == 0 ? w0 : lane == 1 ? w1 : lane == 2 ? w2 : w3;");
        g.push("o0[i] = float(w >> 8) * 5.9604644775390625e-8f;");
    }
    g.finish_each(n)
}

/// `src` with the numbers of its lines, for what a compiler says.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn numbered(src: &str) -> String {
    let mut s = String::new();
    for (i, l) in src.lines().enumerate() {
        let _ = writeln!(s, "{:4} {l}", i + 1);
    }
    s
}

//! The evaluator of fused elementwise programs.
//!
//! A program runs over its output in chunks of [`CHUNK`] elements that
//! stay in the first-level cache: every instruction reads and writes
//! registers of one chunk, contiguous inputs are read in place, and the
//! results go to memory once. The same code is compiled for the baseline
//! CPU, AVX2 and AVX-512 and picked at run time; none of them fuses a
//! multiply and an add, so all give the same bits, those of mimir's CPU
//! backend.
//!
//! `unsafe` is used only to call the AVX2 and AVX-512 builds of the safe
//! evaluator after checking that the CPU has them.
#![allow(unsafe_code)]

use super::gomath;
use super::graph::DType;
use super::half::{self, words, Brain, Half, Ieee};
use super::view::{Runs, View};
use crate::error::{Result, StatError};
use crate::special;
use crate::tensor::fast;
use std::ops::Range;

/// Elements computed at a time.
pub(super) const CHUNK: usize = 256;
/// Registers of a program.
pub(super) const REGS: usize = 32;
/// The most outputs of a program.
pub(super) const MAX_OUTS: usize = 4;
/// The most inputs of a program.
pub(super) const MAX_INS: usize = 16;

/// An elementwise operation of a program, by the type it computes in.
/// `Int32` values lie in the `f32` registers as their bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EOp {
    /// Copy an input that is not read in place into a register.
    Load,
    /// The same from an input of a half type.
    LoadB,
    LoadH,
    Neg,
    Exp2,
    Log2,
    Sin,
    Sqrt,
    Recip,
    /// Special functions, computed in `f64` and rounded once.
    Log1p,
    Expm1,
    Erf,
    ErfInv,
    Lgamma,
    Digamma,
    Trigamma,
    Add,
    Mul,
    Max,
    Lt,
    Eq,
    Mod,
    Where,
    NegI,
    AddI,
    MulI,
    MaxI,
    LtI,
    EqI,
    ModI,
    WhereI,
    ToI,
    ToF,
    /// The value of a half type as it is, and the nearest one of them.
    Widen,
    RoundB,
    RoundH,
    /// Functions of [`fast`], within 0.501 units in the last place.
    Exp,
    Ln,
    Pow,
    Tanh,
    Sigmoid,
    Silu,
    GeluTanh,
    Gelu,
    FastErf,
    Trunc,
    /// Integer division toward zero and its remainder, 0 for a divisor 0.
    DivZ,
    RemZ,
    And,
    Or,
    Xor,
    /// Shifts by 32 bits or more leave 0, or the sign.
    Shl,
    Shr,
    /// The same of `u32`.
    DivU,
    RemU,
    ShrU,
    /// Integers as floats, rounded to odd if they do not fit, so that a
    /// second rounding to fewer bits gives the nearest value.
    OddI,
    OddU,
    ToFU,
    /// Floats as `u32`, saturated.
    ToU,
    Cos,
    /// The nearest 8-bit float of the OCP types, saturated.
    RoundE4,
    RoundE5,
    /// The bits of a binary16 or of an E4M3, and the float of such bits.
    BitsH,
    BitsE4,
    OfBitsH,
    OfBitsE4,
}

/// An operand.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Src {
    Reg(u8),
    /// A contiguous input, read in place.
    In(u8),
    Const(f32),
}

/// One instruction: `dst = op(a, b, c)`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Instr {
    pub(super) op: EOp,
    pub(super) dst: u8,
    pub(super) a: Src,
    pub(super) b: Src,
    pub(super) c: Src,
}

/// An input: its buffer, or the output whose memory it is, and its
/// coalesced view. An input in an output's memory is contiguous, and is
/// read through [`EOp::Load`].
#[derive(Clone, Copy)]
pub(super) struct Input<'a> {
    pub(super) data: std::result::Result<&'a [f32], u8>,
    pub(super) view: View,
}

pub(super) struct Program<'a> {
    pub(super) code: &'a [Instr],
    pub(super) ins: [Input<'a>; MAX_INS],
    /// The register each output is stored from.
    pub(super) stores: [u8; MAX_OUTS],
    /// The type each output is stored as.
    pub(super) types: [DType; MAX_OUTS],
    pub(super) outs: usize,
    /// The elements of each output.
    pub(super) n: usize,
}

type Outs<'a> = [&'a mut [f32]; MAX_OUTS];

/// Runs `p` over the outputs, in parallel when they are large.
pub(super) fn run(p: &Program<'_>, outs: Outs<'_>) -> Result<()> {
    let n = p.n;
    // About 2^15 element operations are worth a thread.
    let cost: usize = p.code.iter().map(|i| i.op.cost()).sum();
    let grain = ((1usize << 15) / cost.max(1))
        .max(CHUNK)
        .next_multiple_of(CHUNK);
    let level = level();
    if n <= grain || looma::current_num_threads() <= 1 {
        return chunk(level, p, 0..n, outs);
    }
    // At most eight parts per thread.
    let grain = grain
        .max(n / (8 * looma::current_num_threads()))
        .next_multiple_of(CHUNK);
    split(level, p, 0..n, outs, grain)
}

fn split(level: u8, p: &Program<'_>, at: Range<usize>, outs: Outs<'_>, grain: usize) -> Result<()> {
    let n = at.len();
    if n <= grain {
        return chunk(level, p, at, outs);
    }
    let mid = (n / 2).next_multiple_of(CHUNK);
    if mid >= n {
        return chunk(level, p, at, outs);
    }
    let mut left: Outs<'_> = [&mut [], &mut [], &mut [], &mut []];
    let mut right: Outs<'_> = [&mut [], &mut [], &mut [], &mut []];
    for (((o, l), r), &t) in outs
        .into_iter()
        .zip(&mut left)
        .zip(&mut right)
        .zip(&p.types)
    {
        (*l, *r) = o.split_at_mut(words(t, mid).min(o.len()));
    }
    let (a, b) = looma::join(
        || split(level, p, at.start..at.start + mid, left, grain),
        || split(level, p, at.start + mid..at.end, right, grain),
    );
    a.and(b)
}

#[cfg(target_arch = "x86_64")]
fn level() -> u8 {
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
    {
        2
    } else {
        u8::from(std::arch::is_x86_feature_detected!("avx2"))
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn level() -> u8 {
    0
}

/// A loop to compile for each kind of CPU. `run` must be
/// `#[inline(always)]`, or it is only compiled for the baseline.
pub(crate) trait Job {
    type Out;
    fn run(self) -> Self::Out;
}

/// Runs `j` with the vector units the CPU has.
pub(crate) fn simd<J: Job>(j: J) -> J::Out {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn avx2<J: Job>(j: J) -> J::Out {
            j.run()
        }
        #[target_feature(enable = "avx2,avx512f,avx512dq")]
        fn avx512<J: Job>(j: J) -> J::Out {
            j.run()
        }
        // SAFETY: `level` found the features each build is compiled with.
        match level() {
            2 => return unsafe { avx512(j) },
            1 => return unsafe { avx2(j) },
            _ => {}
        }
    }
    j.run()
}

/// Runs a loop with the vector units the CPU has, if the compiler inlines
/// `f`, as it does short closures. Longer ones have to be a [`Job`].
pub(crate) fn wide(f: impl FnOnce()) {
    struct Call<F>(F);
    impl<F: FnOnce()> Job for Call<F> {
        type Out = ();
        #[inline(always)]
        fn run(self) {
            (self.0)();
        }
    }
    simd(Call(f));
}

fn chunk(level: u8, p: &Program<'_>, lo: Range<usize>, outs: Outs<'_>) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `level` found the features each build is compiled with.
        match level {
            2 => return unsafe { chunk_avx512(p, lo, outs) },
            1 => return unsafe { chunk_avx2(p, lo, outs) },
            _ => {}
        }
    }
    let _ = level;
    eval(p, lo, outs)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn chunk_avx2(p: &Program<'_>, lo: Range<usize>, outs: Outs<'_>) -> Result<()> {
    eval(p, lo, outs)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512dq")]
fn chunk_avx512(p: &Program<'_>, lo: Range<usize>, outs: Outs<'_>) -> Result<()> {
    eval(p, lo, outs)
}

type Reg = [f32; CHUNK];

/// An operand of one chunk.
#[derive(Clone, Copy)]
enum Lane<'a> {
    V(&'a [f32]),
    S(f32),
}

/// Elements `lo..` of the program's outputs.
#[inline(always)]
fn eval(p: &Program<'_>, lo: Range<usize>, outs: Outs<'_>) -> Result<()> {
    // Most programs need few registers, and a small file costs less to
    // clear.
    match p.code.iter().map(|i| i.dst).max() {
        None | Some(0..4) => eval_in::<4>(p, lo, outs),
        Some(4..8) => eval_in::<8>(p, lo, outs),
        _ => eval_in::<REGS>(p, lo, outs),
    }
}

#[inline(always)]
fn eval_in<const R: usize>(p: &Program<'_>, lo: Range<usize>, mut outs: Outs<'_>) -> Result<()> {
    let (total, lo) = (lo.len(), lo.start);
    let mut regs: [Reg; R] = [[0.0; CHUNK]; R];
    let mut at = 0;
    while at < total {
        let n = CHUNK.min(total - at);
        for i in p.code {
            let (below, rest) = regs.split_at_mut(usize::from(i.dst));
            let Some((dst, above)) = rest.split_first_mut() else {
                return Err(StatError::InvalidParameter("program register out of range"));
            };
            let dst = &mut dst[..n];
            if matches!(i.op, EOp::Load | EOp::LoadB | EOp::LoadH) {
                if let Src::In(k) = i.a {
                    let input = &p.ins[usize::from(k)];
                    match (input.data, i.op) {
                        (Ok(d), EOp::LoadB) => half::load::<Brain>(d, &input.view, lo + at, dst),
                        (Ok(d), EOp::LoadH) => half::load::<Ieee>(d, &input.view, lo + at, dst),
                        (Ok(d), _) => load(d, &input.view, lo + at, dst),
                        (Err(k), EOp::LoadB) => {
                            half::unpack::<Brain>(outs[usize::from(k)], at, dst);
                        }
                        (Err(k), EOp::LoadH) => {
                            half::unpack::<Ieee>(outs[usize::from(k)], at, dst);
                        }
                        (Err(k), _) => dst.copy_from_slice(&outs[usize::from(k)][at..at + n]),
                    }
                }
                continue;
            }
            let lane = |s: Src| -> Lane<'_> {
                match s {
                    Src::Const(v) => Lane::S(v),
                    Src::Reg(r) => {
                        let (r, d) = (usize::from(r), usize::from(i.dst));
                        Lane::V(if r < d {
                            &below[r][..n]
                        } else {
                            &above[(r - d).max(1) - 1][..n]
                        })
                    }
                    Src::In(k) => {
                        let input = &p.ins[usize::from(k)];
                        let o = input.view.offset + lo + at;
                        Lane::V(&input.data.unwrap_or(&[])[o..o + n])
                    }
                }
            };
            apply(i.op, dst, lane(i.a), lane(i.b), lane(i.c))?;
        }
        for ((o, &r), t) in outs.iter_mut().zip(&p.stores).zip(&p.types).take(p.outs) {
            let r = &regs[usize::from(r)][..n];
            // A chunk starts at an even element.
            match t {
                DType::BF16 => half::pack::<Brain>(&mut o[at / 2..], r),
                DType::F16 => half::pack::<Ieee>(&mut o[at / 2..], r),
                _ => o[at..at + n].copy_from_slice(r),
            }
        }
        at += n;
    }
    Ok(())
}

/// Elements `i..` of `v` in row-major order.
#[inline(always)]
pub(super) fn load(d: &[f32], v: &View, i: usize, dst: &mut [f32]) {
    let mut runs = Runs::new(v, i);
    let mut at = 0;
    while at < dst.len() {
        let (off, step, len) = runs.next(dst.len() - at);
        let out = &mut dst[at..at + len];
        match step {
            1 => out.copy_from_slice(&d[off..off + len]),
            0 => out.fill(d[off]),
            _ => {
                let mut o = off;
                for v in out {
                    *v = d[o];
                    o = o.wrapping_add_signed(step);
                }
            }
        }
        at += len;
    }
}

#[inline(always)]
fn un(dst: &mut [f32], a: Lane<'_>, f: impl Fn(f32) -> f32) {
    match a {
        Lane::V(a) => {
            for (o, &x) in dst.iter_mut().zip(a) {
                *o = f(x);
            }
        }
        Lane::S(x) => dst.fill(f(x)),
    }
}

#[inline(always)]
fn bin(dst: &mut [f32], a: Lane<'_>, b: Lane<'_>, f: impl Fn(f32, f32) -> f32) {
    match (a, b) {
        (Lane::V(a), Lane::V(b)) => {
            for ((o, &x), &y) in dst.iter_mut().zip(a).zip(b) {
                *o = f(x, y);
            }
        }
        (Lane::V(a), Lane::S(y)) => {
            for (o, &x) in dst.iter_mut().zip(a) {
                *o = f(x, y);
            }
        }
        (Lane::S(x), Lane::V(b)) => {
            for (o, &y) in dst.iter_mut().zip(b) {
                *o = f(x, y);
            }
        }
        (Lane::S(x), Lane::S(y)) => dst.fill(f(x, y)),
    }
}

#[inline(always)]
fn sel(dst: &mut [f32], c: Lane<'_>, a: Lane<'_>, b: Lane<'_>, t: impl Fn(f32) -> bool) {
    #[inline(always)]
    fn get(l: Lane<'_>, i: usize) -> f32 {
        match l {
            Lane::V(v) => v[i],
            Lane::S(s) => s,
        }
    }
    if let (Lane::V(c), Lane::V(a), Lane::V(b)) = (c, a, b) {
        for (((o, &c), &x), &y) in dst.iter_mut().zip(c).zip(a).zip(b) {
            *o = if t(c) { x } else { y };
        }
        return;
    }
    for (i, o) in dst.iter_mut().enumerate() {
        *o = if t(get(c, i)) { get(a, i) } else { get(b, i) };
    }
}

/// Go's `max`: NaN if either is, and +0 above −0.
#[inline(always)]
pub(super) fn max(a: f32, b: f32) -> f32 {
    // Equal values are equal bits or the two zeros, whose AND is +0.
    let e = f32::from_bits(a.to_bits() & b.to_bits());
    let m = if a > b { a } else { b };
    let m = if a == b { e } else { m };
    if a.is_nan() {
        a
    } else {
        m
    }
}

/// ±∞ at ±1 and NaN past them.
#[allow(clippy::cast_possible_truncation)]
fn erf_inv(x: f32) -> f32 {
    if x.abs() == 1.0 {
        return x * f32::INFINITY;
    }
    special::erf_inv(f64::from(x)).map_or(f32::NAN, |y| y as f32)
}

/// `ln |Γ(x)|`: +∞ at the poles and at ±∞.
#[allow(clippy::cast_possible_truncation)]
fn lgamma(x: f32) -> f32 {
    if x.is_infinite() || x <= 0.0 && x == x.floor() {
        return f32::INFINITY;
    }
    special::ln_gamma(f64::from(x)) as f32
}

/// `ψ(x)`: ∓∞ at ±0 and NaN at the other poles and −∞.
#[allow(clippy::cast_possible_truncation)]
fn digamma(x: f32) -> f32 {
    if x == 0.0 {
        return -f32::INFINITY.copysign(x);
    }
    if x == f32::INFINITY {
        return x;
    }
    if x < 0.0 && x == x.floor() {
        return f32::NAN;
    }
    special::digamma(f64::from(x)) as f32
}

/// `ψ′(x)`: +∞ at the poles and 0 at +∞.
#[allow(clippy::cast_possible_truncation)]
fn trigamma(x: f32) -> f32 {
    if x <= 0.0 && x == x.floor() {
        return f32::INFINITY;
    }
    if x == f32::INFINITY {
        return 0.0;
    }
    special::trigamma(f64::from(x)) as f32
}

impl EOp {
    /// About how many simple operations it takes.
    fn cost(self) -> usize {
        match self {
            EOp::Log1p | EOp::Expm1 | EOp::Erf => 32,
            EOp::RoundB | EOp::RoundH | EOp::Exp | EOp::Tanh | EOp::Sigmoid | EOp::Silu => 4,
            EOp::GeluTanh | EOp::Gelu | EOp::FastErf | EOp::Ln | EOp::Pow => 8,
            EOp::DivZ | EOp::RemZ | EOp::DivU | EOp::RemU | EOp::Cos => 8,
            EOp::ErfInv | EOp::Lgamma | EOp::Digamma | EOp::Trigamma => 64,
            _ => 1,
        }
    }
}

#[inline(always)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn apply(op: EOp, dst: &mut [f32], a: Lane<'_>, b: Lane<'_>, c: Lane<'_>) -> Result<()> {
    #[inline(always)]
    fn i(x: f32) -> i32 {
        x.to_bits().cast_signed()
    }
    #[inline(always)]
    fn f(x: i32) -> f32 {
        f32::from_bits(x.cast_unsigned())
    }
    match op {
        EOp::Load | EOp::LoadB | EOp::LoadH => {}
        EOp::Widen => un(dst, a, |x| x),
        EOp::RoundB => un(dst, a, half::round::<Brain>),
        EOp::RoundH => un(dst, a, half::round::<Ieee>),
        EOp::Neg => un(dst, a, |x| -x),
        EOp::Exp2 => un(dst, a, gomath::exp2),
        EOp::Log2 => un(dst, a, gomath::log2),
        EOp::Sin => un(dst, a, gomath::sin),
        EOp::Sqrt => un(dst, a, f32::sqrt),
        EOp::Recip => un(dst, a, |x| 1.0 / x),
        EOp::Log1p => un(dst, a, |x| f64::from(x).ln_1p() as f32),
        EOp::Expm1 => un(dst, a, |x| f64::from(x).exp_m1() as f32),
        EOp::Erf => un(dst, a, |x| special::erf(f64::from(x)) as f32),
        EOp::ErfInv => un(dst, a, erf_inv),
        EOp::Lgamma => un(dst, a, lgamma),
        EOp::Digamma => un(dst, a, digamma),
        EOp::Trigamma => un(dst, a, trigamma),
        EOp::Add => bin(dst, a, b, |x, y| x + y),
        EOp::Mul => bin(dst, a, b, |x, y| x * y),
        EOp::Max => bin(dst, a, b, max),
        EOp::Lt => bin(dst, a, b, |x, y| if x < y { 1.0 } else { 0.0 }),
        EOp::Eq => bin(dst, a, b, |x, y| if x == y { 1.0 } else { 0.0 }),
        EOp::Mod => bin(dst, a, b, gomath::fmod),
        EOp::Where => sel(dst, a, b, c, |c| c != 0.0),
        EOp::NegI => un(dst, a, |x| f(i(x).wrapping_neg())),
        EOp::AddI => bin(dst, a, b, |x, y| f(i(x).wrapping_add(i(y)))),
        EOp::MulI => bin(dst, a, b, |x, y| f(i(x).wrapping_mul(i(y)))),
        EOp::MaxI => bin(dst, a, b, |x, y| f(i(x).max(i(y)))),
        EOp::LtI => bin(dst, a, b, |x, y| f(i32::from(i(x) < i(y)))),
        EOp::EqI => bin(dst, a, b, |x, y| f(i32::from(i(x) == i(y)))),
        EOp::ModI => {
            let zero = match b {
                Lane::V(b) => b.iter().any(|&y| i(y) == 0),
                Lane::S(y) => i(y) == 0,
            };
            if zero {
                return Err(StatError::InvalidParameter("integer division by zero"));
            }
            bin(dst, a, b, |x, y| f(i(x).wrapping_rem(i(y))));
        }
        EOp::WhereI => sel(dst, a, b, c, |c| i(c) != 0),
        EOp::ToI => un(dst, a, |x| f(x as i32)),
        EOp::ToF => un(dst, a, |x| i(x) as f32),
        EOp::Exp => un(dst, a, fast::exp),
        EOp::Ln => un(dst, a, fast::ln),
        EOp::Pow => bin(dst, a, b, fast::pow),
        EOp::Tanh => un(dst, a, fast::tanh),
        EOp::Sigmoid => un(dst, a, fast::sigmoid),
        EOp::Silu => un(dst, a, fast::silu),
        EOp::GeluTanh => un(dst, a, fast::gelu_tanh),
        EOp::Gelu => un(dst, a, fast::gelu),
        EOp::FastErf => un(dst, a, fast::erf),
        EOp::Trunc => un(dst, a, f32::trunc),
        EOp::DivZ => bin(dst, a, b, |x, y| {
            let y = i(y);
            f(if y == 0 { 0 } else { i(x).wrapping_div(y) })
        }),
        EOp::RemZ => bin(dst, a, b, |x, y| {
            let y = i(y);
            f(if y == 0 { 0 } else { i(x).wrapping_rem(y) })
        }),
        EOp::And => bin(dst, a, b, |x, y| f(i(x) & i(y))),
        EOp::Or => bin(dst, a, b, |x, y| f(i(x) | i(y))),
        EOp::Xor => bin(dst, a, b, |x, y| f(i(x) ^ i(y))),
        EOp::Shl => bin(dst, a, b, |x, y| {
            f32::from_bits(x.to_bits().checked_shl(y.to_bits()).unwrap_or(0))
        }),
        EOp::DivU => bin(dst, a, b, |x, y| {
            f32::from_bits(x.to_bits().checked_div(y.to_bits()).unwrap_or(0))
        }),
        EOp::RemU => bin(dst, a, b, |x, y| {
            f32::from_bits(x.to_bits().checked_rem(y.to_bits()).unwrap_or(0))
        }),
        EOp::ShrU => bin(dst, a, b, |x, y| {
            f32::from_bits(x.to_bits().checked_shr(y.to_bits()).unwrap_or(0))
        }),
        EOp::OddI => un(dst, a, |x| half::odd(f64::from(i(x)))),
        EOp::OddU => un(dst, a, |x| half::odd(f64::from(x.to_bits()))),
        EOp::ToFU => un(dst, a, |x| x.to_bits() as f32),
        EOp::ToU => un(dst, a, |x| f32::from_bits(x as u32)),
        EOp::Cos => un(dst, a, |x| gomath::sin_cos(f64::from(x)).1 as f32),
        EOp::RoundE4 => un(dst, a, half::e4m3),
        EOp::RoundE5 => un(dst, a, half::e5m2),
        EOp::BitsH => un(dst, a, |x| f32::from_bits(Ieee::near(x))),
        EOp::BitsE4 => un(dst, a, |x| f32::from_bits(half::e4m3_bits(x))),
        EOp::OfBitsH => un(dst, a, |x| Ieee::wide(x.to_bits() & 0xFFFF)),
        EOp::OfBitsE4 => un(dst, a, |x| half::of_e4m3(x.to_bits())),
        EOp::Shr => bin(dst, a, b, |x, y| f(i(x) >> y.to_bits().min(31))),
    }
    Ok(())
}

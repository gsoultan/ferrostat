//! The contract between the lazy graph and the devices that run it, and
//! the CPU backend.
//!
//! The scheduler speaks to a [`Backend`] in [`Kernel`]s: each computes one
//! buffer, or a few of one shape, from views of others. A backend never
//! sees the graph.

use super::eval::{self, EOp, Input, Instr, Program, Src, CHUNK, MAX_INS, MAX_OUTS};
use super::gpu::{Device, Gpu, Mem};
use super::graph::DType;
use super::half::{self, words, Brain, Half, Ieee};
use super::view::{Dims, Runs, View, MAX_RANK};
use super::whole::{self, Whole};
use super::window::Slide;
use super::{eval::max, gomath};
use crate::audio::fft::Fft;
use crate::error::{Result, StatError};
use crate::map::{bytes_of, Map};
use crate::ml::par;
use crate::tensor::conv::{self, Conv};
use crate::tensor::gemm::{gemm, Mat};
use crate::tensor::quant::{self, QRef, QScratch, QType};
use std::cell::Cell;
use std::sync::Arc;

/// What a [`Kernel`] computes. `Int32` elements lie in the `f32` buffers
/// as their bits.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub(super) enum KernelOp {
    /// Every element is the value.
    Fill(f32),
    /// The input's elements in row-major order.
    Copy,
    /// An elementwise program, storing register `stores[k]` to output `k`.
    Fused {
        code: Vec<Instr>,
        stores: [u8; MAX_OUTS],
        types: [DType; MAX_OUTS],
    },
    /// The sum or largest element over the dimensions in `mask`.
    Reduce { max: bool, int: bool, mask: u8 },
    /// `[..., m, k] × [..., k, n]`.
    MatMul,
    /// `x · wᵀ` by block-quantized weights `w`.
    QMatMul(QType, bool),
    /// The same by the rows of packed halves.
    HMatMul(DType),
    /// The values of block-quantized weights.
    Decode(QType),
    /// `fill`, and over it each input's elements from its `starts` on.
    Assemble {
        fill: f32,
        starts: Vec<[usize; MAX_RANK]>,
    },
    /// `out[m] = in0[m with m[axis] = in1[m]]`, from elements of the type.
    Gather { axis: usize, from: DType },
    /// `out = in0; out[m with m[axis] = in1[m]] += in2[m]`.
    ScatterAdd { axis: usize, int: bool },
    /// The same with `=` for `+=`: the last along the axis stays.
    Scatter { axis: usize },
    /// The slices of the first input along the axis at the positions of the
    /// second, the nearest end for one out of range. Inputs are contiguous.
    Take { axis: usize, from: DType },
    /// The first input, which may be the output's memory, with its slices
    /// along the axis at the positions of the second replaced by those of
    /// the third. Inputs are contiguous.
    Put { axis: usize, of: DType },
    /// A convolution, pooling or windows; every input is contiguous.
    Slide { kind: Slide, cv: Conv, fill: f32 },
    /// A kernel over whole inputs, which are contiguous but for a mask.
    Whole {
        op: Whole,
        seed: u64,
        fft: Option<Arc<Fft>>,
    },
    /// Philox4x32-10 uniforms in `[0, 1)` or Box-Muller normals.
    Rand { seed: u64, normal: bool },
}

/// One kernel: its operation, the shape of its outputs, and how it reads
/// each input.
#[derive(Clone, Debug)]
pub(super) struct Kernel {
    /// A number of its own: kernels of one number differ in constants only.
    pub(super) id: u64,
    pub(super) op: KernelOp,
    pub(super) shape: Dims,
    pub(super) views: Vec<View>,
}

/// An input buffer, or the number of the output whose memory it is.
pub(super) type Arg<'a, B> = std::result::Result<&'a B, u8>;

/// A device that allocates buffers and runs kernels.
pub(super) trait Backend {
    /// Device memory for 32-bit elements.
    type Buffer: Default + Send + Sync;

    /// A buffer of `n` elements, whose values are unspecified.
    fn alloc(&self, n: usize) -> Result<Self::Buffer>;
    /// The words of a buffer that count as the engine's memory: none if it
    /// cannot be written.
    fn len(b: &Self::Buffer) -> usize;
    /// Runs `k`, writing the first elements of `outs`.
    fn run(
        &self,
        k: &Kernel,
        outs: &mut [Self::Buffer; MAX_OUTS],
        n_outs: usize,
        ins: &[Arg<'_, Self::Buffer>],
    ) -> Result<()>;
    /// Reports what the kernels found since the last call, if they run on
    /// after [`run`](Backend::run) returns.
    fn settle(&self) -> Result<()> {
        Ok(())
    }
}

/// Memory of an engine: of the CPU, words of a file, which are only read:
/// `n` bytes from byte `at` on, or of a GPU, whose elements are copied to
/// the CPU when they are looked at.
pub(super) enum Buf {
    Own(Vec<f32>),
    Map { map: Map, at: usize, n: usize },
    Gpu(Box<Mem>),
}

impl Default for Buf {
    fn default() -> Self {
        Buf::Own(Vec::new())
    }
}

impl Buf {
    pub(super) fn words(&self) -> &[f32] {
        match self {
            Buf::Own(v) => v,
            Buf::Map { map, at, n } => map.floats(*at, n.div_ceil(4)).unwrap_or(&[]),
            Buf::Gpu(m) => m.host().unwrap_or(&[]),
        }
    }

    pub(super) fn bytes(&self) -> &[u8] {
        match self {
            Buf::Own(v) => bytes_of(v),
            Buf::Map { map, at, n } => map.bytes().get(*at..*at + *n).unwrap_or(&[]),
            Buf::Gpu(m) => bytes_of(m.host().unwrap_or(&[])),
        }
    }

    /// The first `n` words, all of which are to be written.
    pub(super) fn first_mut(&mut self, n: usize) -> Result<&mut [f32]> {
        match self {
            Buf::Own(v) => v.get_mut(..n).ok_or(SHORT),
            Buf::Map { .. } => Err(SHORT),
            Buf::Gpu(m) => m.host_mut(n),
        }
    }

    /// Writes `v` to the first words.
    pub(super) fn write(&mut self, v: &[f32]) -> Result<()> {
        match self {
            Buf::Gpu(m) => m.write(bytes_of(v)),
            _ => {
                self.first_mut(v.len())?.copy_from_slice(v);
                Ok(())
            }
        }
    }
}

/// The device of an engine.
pub(super) enum Back {
    Cpu(Cpu),
    Gpu(Box<Gpu>),
}

impl Back {
    pub(super) fn device(&self) -> Device {
        match self {
            Back::Cpu(_) => Device::Cpu,
            Back::Gpu(g) => g.device(),
        }
    }
}

impl Backend for Back {
    type Buffer = Buf;

    fn alloc(&self, n: usize) -> Result<Buf> {
        match self {
            Back::Cpu(c) => c.alloc(n),
            Back::Gpu(g) => g.alloc(n),
        }
    }

    fn len(b: &Buf) -> usize {
        Cpu::len(b)
    }

    fn run(
        &self,
        k: &Kernel,
        outs: &mut [Buf; MAX_OUTS],
        n_outs: usize,
        ins: &[Arg<'_, Buf>],
    ) -> Result<()> {
        match self {
            Back::Cpu(c) => c.run(k, outs, n_outs, ins),
            Back::Gpu(g) => g.run(k, outs, n_outs, ins),
        }
    }

    fn settle(&self) -> Result<()> {
        match self {
            Back::Cpu(_) => Ok(()),
            Back::Gpu(g) => g.settle(),
        }
    }
}

/// The CPU backend: kernels run on looma's pool.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Cpu;

thread_local! {
    static QUANT: Cell<QScratch> = Cell::new(QScratch::new());
}

const SHORT: StatError = StatError::InvalidParameter("kernel input missing");

impl Backend for Cpu {
    type Buffer = Buf;

    fn alloc(&self, n: usize) -> Result<Buf> {
        let mut v = Vec::new();
        v.try_reserve_exact(n)
            .map_err(|_| StatError::InvalidParameter("out of memory"))?;
        v.resize(n, 0.0);
        Ok(Buf::Own(v))
    }

    fn len(b: &Buf) -> usize {
        match b {
            Buf::Own(v) => v.len(),
            Buf::Map { .. } => 0,
            Buf::Gpu(m) => m.words(),
        }
    }

    fn run(
        &self,
        k: &Kernel,
        outs: &mut [Buf; MAX_OUTS],
        n_outs: usize,
        ins: &[Arg<'_, Buf>],
    ) -> Result<()> {
        let n = k.shape.numel();
        if n == 0 {
            return Ok(());
        }
        if let KernelOp::Fused {
            code,
            stores,
            types,
        } = &k.op
        {
            let mut inputs = [Input {
                data: Ok(&[]),
                view: View::contiguous(Dims::empty()),
            }; MAX_INS];
            for ((i, &a), &view) in inputs.iter_mut().zip(ins).zip(&k.views) {
                *i = Input {
                    data: a.map(Buf::words),
                    view,
                };
            }
            let p = Program {
                code,
                ins: inputs,
                stores: *stores,
                types: *types,
                outs: n_outs,
                n,
            };
            let mut lanes: [&mut [f32]; MAX_OUTS] = [&mut [], &mut [], &mut [], &mut []];
            for ((l, o), &t) in lanes.iter_mut().zip(outs).zip(types).take(n_outs) {
                *l = o.first_mut(words(t, n))?;
            }
            return eval::run(&p, lanes);
        }
        let size = match k.op {
            KernelOp::Put { of, .. } => words(of, n),
            _ => n,
        };
        let out = outs[0].first_mut(size)?;
        let input = |i: usize| -> Result<(&[f32], &View)> {
            match (ins.get(i), k.views.get(i)) {
                (Some(Ok(d)), Some(v)) => Ok((d.words(), v)),
                _ => Err(SHORT),
            }
        };
        let raw = |i: usize| -> Result<&[u8]> {
            match ins.get(i) {
                Some(Ok(d)) => Ok(d.bytes()),
                _ => Err(SHORT),
            }
        };
        match &k.op {
            KernelOp::Fused { .. } => {}
            KernelOp::Fill(v) => out.fill(*v),
            KernelOp::Copy => {
                let (d, v) = input(0)?;
                let v = v.coalesce();
                par::rows(out, 1, 2, |first, blk| eval::load(d, &v, first, blk));
            }
            KernelOp::Reduce { max, int, mask } => {
                let (d, v) = input(0)?;
                match (*max, *int) {
                    (false, false) => reduce::<SumF>(d, v, *mask, out),
                    (false, true) => reduce::<SumI>(d, v, *mask, out),
                    (true, false) => reduce::<MaxF>(d, v, *mask, out),
                    (true, true) => reduce::<MaxI>(d, v, *mask, out),
                }
            }
            KernelOp::MatMul => {
                let ((a, va), (b, vb)) = (input(0)?, input(1)?);
                matmul(a, va, b, vb, out)?;
            }
            KernelOp::QMatMul(qt, exact) => {
                let ((x, vx), w) = (input(0)?, raw(1)?);
                let s = &k.views[1].shape;
                let (rows, cols) = (s[0], s[1]);
                let end = vx.offset.checked_add(vx.shape.numel()).ok_or(SHORT)?;
                let x = x.get(vx.offset..end).ok_or(SHORT)?;
                let bytes = rows * cols / qt.block_size() * qt.block_bytes();
                let w = QRef {
                    qt: *qt,
                    rows,
                    cols,
                    data: w.get(..bytes).ok_or(SHORT)?,
                };
                let mut s = QUANT.with(Cell::take);
                let product = if *exact {
                    quant::exact
                } else {
                    quant::multiply
                };
                let r = product(x, n / rows.max(1), &w, out, &mut s);
                QUANT.with(|c| c.set(s));
                r?;
            }
            KernelOp::HMatMul(half) => {
                let ((x, vx), (w, vw)) = (input(0)?, input(1)?);
                let (rows, cols) = (vw.shape[0], vw.shape[1]);
                let end = vx.offset.checked_add(vx.shape.numel()).ok_or(SHORT)?;
                let x = x.get(vx.offset..end).ok_or(SHORT)?;
                let words = (vw.offset + rows * cols).div_ceil(2);
                if w.len() < words || n == 0 {
                    return if n == 0 { Ok(()) } else { Err(SHORT) };
                }
                if cols == 0 {
                    out.fill(0.0);
                    return Ok(());
                }
                let decode = |i: usize, y: &mut [f32]| {
                    half::unpack_wide(*half == DType::BF16, w, vw.offset + i * cols, y);
                };
                let mut s = QUANT.with(Cell::take);
                let r = quant::by_rows(x, [n / rows, cols, rows], decode, out, &mut s);
                QUANT.with(|c| c.set(s));
                r?;
            }
            KernelOp::Decode(qt) => {
                let w = raw(0)?;
                let bytes = qt.bytes(n).ok_or(SHORT)?;
                quant::dequantize(*qt, w.get(..bytes).ok_or(SHORT)?, out)?;
            }
            KernelOp::Assemble { fill, starts } => {
                for i in 0..starts.len() {
                    input(i)?;
                }
                assemble(*fill, starts, &k.shape, out, |i| {
                    input(i).unwrap_or((&[], &k.views[0]))
                });
            }
            KernelOp::Gather { axis, from } => {
                let (v, (idx, vi)) = (k.views.first().ok_or(SHORT)?, input(1)?);
                if let DType::Quant(q) = *from {
                    let d = raw(0)?;
                    let get = |i| quant::dequantize_at(q, d, i).unwrap_or(f32::NAN);
                    let run = |at: usize, o: &mut [f32]| quant_run(q, d, at, o);
                    return gather(v, idx, vi, *axis, out, get, run);
                }
                let d = input(0)?.0;
                match from {
                    DType::BF16 => {
                        let get = |i| Brain::wide(half::at(d, i));
                        let run = |i, o: &mut [f32]| half::unpack::<Brain>(d, i, o);
                        gather(v, idx, vi, *axis, out, get, run)?;
                    }
                    DType::F16 => {
                        let get = |i| Ieee::wide(half::at(d, i));
                        let run = |i, o: &mut [f32]| half::unpack::<Ieee>(d, i, o);
                        gather(v, idx, vi, *axis, out, get, run)?;
                    }
                    _ => {
                        let run = |i: usize, o: &mut [f32]| o.copy_from_slice(&d[i..i + o.len()]);
                        gather(v, idx, vi, *axis, out, |i| d[i], run)?;
                    }
                }
            }
            KernelOp::Take { axis, from } => {
                let ((idx, vi), v) = (input(1)?, k.views.first().ok_or(SHORT)?);
                let ix = idx.get(vi.offset..vi.offset + vi.shape.numel());
                let (ix, at) = (ix.ok_or(SHORT)?, v.offset);
                let size = split(&v.shape, *axis);
                if let DType::Quant(q) = *from {
                    let d = raw(0)?;
                    return take(size, ix, out, |i, o| quant_run(q, d, at + i, o));
                }
                let d = input(0)?.0;
                match from {
                    DType::BF16 => take(size, ix, out, |i, o| half::unpack::<Brain>(d, at + i, o)),
                    DType::F16 => take(size, ix, out, |i, o| half::unpack::<Ieee>(d, at + i, o)),
                    _ => take(size, ix, out, |i, o| {
                        o.copy_from_slice(&d[at + i..at + i + o.len()]);
                    }),
                }?;
            }
            KernelOp::Put { axis, of } => {
                let ((idx, vi), (s, vs)) = (input(1)?, input(2)?);
                let ix = idx.get(vi.offset..vi.offset + vi.shape.numel());
                if let Some(Ok(d)) = ins.first() {
                    let v = k.views.first().ok_or(SHORT)?;
                    // A half type at an odd offset is copied before.
                    let from = words(*of, v.offset);
                    let d = d.words().get(from..from + size).ok_or(SHORT)?;
                    par::rows(out, 1, 1, |first, o| {
                        o.copy_from_slice(&d[first..first + o.len()]);
                    });
                }
                let (pre, a, post) = split(&k.shape, *axis);
                put(*of, (pre, a, post), ix.ok_or(SHORT)?, s, vs.offset, out);
            }
            KernelOp::Scatter { axis } => {
                let ((d, v), (idx, vi), (s, vs)) = (input(0)?, input(1)?, input(2)?);
                let vc = v.coalesce();
                par::rows(out, 1, 2, |first, blk| eval::load(d, &vc, first, blk));
                scatter(idx, vi, s, vs, &k.shape, *axis, out, |_, x| x)?;
            }
            KernelOp::Whole { op, seed, fft } => {
                let ins = whole::Inputs {
                    at: input,
                    n: ins.len(),
                };
                whole::run(op, *seed, fft.as_deref(), &k.shape, &ins, out)?;
            }
            KernelOp::ScatterAdd { axis, int } => {
                let ((d, v), (idx, vi), (s, vs)) = (input(0)?, input(1)?, input(2)?);
                let vc = v.coalesce();
                par::rows(out, 1, 2, |first, blk| eval::load(d, &vc, first, blk));
                if *int {
                    let add = |y, x| SumI::done(SumI::join(SumI::of(y), SumI::of(x)));
                    scatter(idx, vi, s, vs, &k.shape, *axis, out, add)?;
                } else {
                    scatter(idx, vi, s, vs, &k.shape, *axis, out, |y, x| y + x)?;
                }
            }
            KernelOp::Slide { kind, cv, fill } => {
                let whole = |i: usize| -> Result<&[f32]> {
                    let (d, v) = input(i)?;
                    let end = v.offset.checked_add(v.shape.numel()).ok_or(SHORT)?;
                    d.get(v.offset..end).ok_or(SHORT)
                };
                let a = whole(0)?;
                match kind {
                    Slide::Unfold => conv::unfold(cv, a, *fill, out)?,
                    Slide::Fold => conv::fold(cv, a, out)?,
                    Slide::Conv => conv::forward(cv, a, whole(1)?, out)?,
                    Slide::ConvImage => conv::image_grad(cv, a, whole(1)?, out)?,
                    Slide::ConvWeight => conv::weight_grad(cv, a, whole(1)?, out)?,
                    Slide::MaxPool => conv::max_pool(cv, a, out)?,
                    Slide::MaxPoolGrad => conv::max_pool_grad(cv, a, whole(1)?, out)?,
                    Slide::PoolPlaces => conv::pool_places(cv, a, out)?,
                }
            }
            KernelOp::Rand { seed, normal } => rand(*seed, *normal, out),
        }
        Ok(())
    }
}

/// The values of the quantized elements of `d` from `at` on.
fn quant_run(q: QType, d: &[u8], at: usize, o: &mut [f32]) {
    let (bs, bb) = (q.block_size(), q.block_bytes());
    let bytes = at / bs * bb..(at + o.len()) / bs * bb;
    let whole = at.is_multiple_of(bs) && o.len().is_multiple_of(bs);
    match d.get(bytes) {
        Some(b) if whole && quant::dequantize(q, b, o).is_ok() => {}
        _ => o
            .iter_mut()
            .enumerate()
            .for_each(|(i, o)| *o = quant::dequantize_at(q, d, at + i).unwrap_or(f32::NAN)),
    }
}

/// The elements before, along and after an axis.
fn split(s: &Dims, axis: usize) -> (usize, usize, usize) {
    let (lead, rest) = s.as_slice().split_at(axis.min(s.rank()));
    let (a, tail) = rest.split_first().unwrap_or((&1, &[]));
    (lead.iter().product(), *a, tail.iter().product())
}

/// The position that the bits of `x` give, moved into `0..n`.
#[inline(always)]
fn clamped(x: f32, n: usize) -> usize {
    let i = x.to_bits().cast_signed().max(0).cast_unsigned() as usize;
    i.min(n - 1)
}

/// Rows of `post` elements of `run`, `ix.len()` for each of the leading
/// ones.
fn take(
    (_, a, post): (usize, usize, usize),
    ix: &[f32],
    out: &mut [f32],
    run: impl Fn(usize, &mut [f32]) + Sync,
) -> Result<()> {
    if a == 0 {
        return Err(INDEX);
    }
    par::rows(out, post, post + 16, |first, blk| {
        for (r, o) in blk.chunks_exact_mut(post).enumerate() {
            let (p, j) = ((first + r) / ix.len(), (first + r) % ix.len());
            run((p * a + clamped(ix[j], a)) * post, o);
        }
    });
    Ok(())
}

/// Writes the slices of `s`, in order, over those of `out`.
fn put(
    of: DType,
    (pre, a, post): (usize, usize, usize),
    ix: &[f32],
    s: &[f32],
    at: usize,
    out: &mut [f32],
) {
    for p in 0..pre {
        for (j, &i) in ix.iter().enumerate() {
            let to = (p * a + clamped(i, a)) * post;
            let from = at + (p * ix.len() + j) * post;
            if of.is_half() {
                half::copy(out, to, s, from, post);
            } else {
                out[to..to + post].copy_from_slice(&s[from..from + post]);
            }
        }
    }
}

/// How a reduction combines elements.
trait Fold {
    type A: Copy + Send + Sync;
    const ZERO: Self::A;
    fn of(x: f32) -> Self::A;
    fn join(a: Self::A, b: Self::A) -> Self::A;
    fn done(a: Self::A) -> f32;
}

/// Sums of floats accumulate in `f64`.
struct SumF;
struct SumI;
struct MaxF;
struct MaxI;

impl Fold for SumF {
    type A = f64;
    const ZERO: f64 = 0.0;
    #[inline(always)]
    fn of(x: f32) -> f64 {
        f64::from(x)
    }
    #[inline(always)]
    fn join(a: f64, b: f64) -> f64 {
        a + b
    }
    #[inline(always)]
    #[allow(clippy::cast_possible_truncation)]
    fn done(a: f64) -> f32 {
        a as f32
    }
}

impl Fold for SumI {
    type A = i32;
    const ZERO: i32 = 0;
    #[inline(always)]
    fn of(x: f32) -> i32 {
        x.to_bits().cast_signed()
    }
    #[inline(always)]
    fn join(a: i32, b: i32) -> i32 {
        a.wrapping_add(b)
    }
    #[inline(always)]
    fn done(a: i32) -> f32 {
        f32::from_bits(a.cast_unsigned())
    }
}

impl Fold for MaxF {
    type A = f32;
    const ZERO: f32 = f32::NEG_INFINITY;
    #[inline(always)]
    fn of(x: f32) -> f32 {
        x
    }
    #[inline(always)]
    fn join(a: f32, b: f32) -> f32 {
        max(a, b)
    }
    #[inline(always)]
    fn done(a: f32) -> f32 {
        a
    }
}

impl Fold for MaxI {
    type A = i32;
    const ZERO: i32 = i32::MIN;
    #[inline(always)]
    fn of(x: f32) -> i32 {
        x.to_bits().cast_signed()
    }
    #[inline(always)]
    fn join(a: i32, b: i32) -> i32 {
        a.max(b)
    }
    #[inline(always)]
    fn done(a: i32) -> f32 {
        f32::from_bits(a.cast_unsigned())
    }
}

/// Reduced runs shorter than this are walked along the kept dimension.
const SHORT_RUN: usize = 16;
/// The parts a long reduction to few elements is split into. It does not
/// depend on the threads, so neither does the rounding.
const PARTS: usize = 64;

fn reduce<F: Fold>(d: &[f32], v: &View, mask: u8, out: &mut [f32]) {
    let mut kept = View {
        shape: Dims::empty(),
        strides: [0; MAX_RANK],
        offset: v.offset,
    };
    let mut red = View {
        shape: Dims::empty(),
        strides: [0; MAX_RANK],
        offset: 0,
    };
    let mut inner_kept = false;
    for i in 0..v.shape.rank() {
        let into = if mask >> i & 1 == 1 {
            &mut red
        } else {
            &mut kept
        };
        into.strides[into.shape.rank()] = v.strides[i];
        into.shape.push(v.shape[i]);
        if v.shape[i] > 1 {
            inner_kept = mask >> i & 1 == 0;
        }
    }
    let (kept, red) = (kept.coalesce(), red.coalesce());
    let size = red.shape.numel();
    let short = red.shape.rank() > 0 && red.shape[red.shape.rank() - 1] < SHORT_RUN;
    if kept.shape.rank() > 0 && (inner_kept || short) {
        // Rows of outputs, adding a row of inputs at a time.
        par::rows(out, 1, size, |first, blk| {
            let mut rows = Runs::new(&kept, first);
            let mut acc = [F::ZERO; CHUNK];
            let mut at = 0;
            while at < blk.len() {
                let (off, step, len) = rows.next(CHUNK.min(blk.len() - at));
                let acc = &mut acc[..len];
                acc.fill(F::ZERO);
                let mut runs = Runs::new(&red, 0);
                let mut left = size;
                while left > 0 {
                    let (o, s, n) = runs.next(left);
                    left -= n;
                    for r in 0..n {
                        let o = off.wrapping_add(o).wrapping_add_signed(r.cast_signed() * s);
                        if step == 1 {
                            for (a, &x) in acc.iter_mut().zip(&d[o..o + len]) {
                                *a = F::join(*a, F::of(x));
                            }
                        } else {
                            let mut o = o;
                            for a in acc.iter_mut() {
                                *a = F::join(*a, F::of(d[o]));
                                o = o.wrapping_add_signed(step);
                            }
                        }
                    }
                }
                for (o, &a) in blk[at..at + len].iter_mut().zip(&*acc) {
                    *o = F::done(a);
                }
                at += len;
            }
        });
        return;
    }
    let span = |off: usize, lo: usize, hi: usize| -> F::A {
        let mut acc = F::ZERO;
        let mut runs = Runs::new(&red, lo);
        let mut left = hi - lo;
        while left > 0 {
            let (o, s, n) = runs.next(left);
            left -= n;
            acc = F::join(acc, run::<F>(d, off.wrapping_add(o), s, n));
        }
        acc
    };
    if size >= 1 << 15 && out.len() < looma::current_num_threads() * 4 {
        for (i, o) in out.iter_mut().enumerate() {
            let (off, _, _) = Runs::new(&kept, i).next(1);
            let mut parts = [F::ZERO; PARTS];
            par::rows(&mut parts, 1, size / PARTS, |first, blk| {
                for (p, a) in blk.iter_mut().enumerate() {
                    let r = par::block_range(first + p, size, PARTS);
                    *a = span(off, r.start, r.end);
                }
            });
            *o = F::done(parts.iter().fold(F::ZERO, |a, &b| F::join(a, b)));
        }
        return;
    }
    par::rows(out, 1, size, |first, blk| {
        let mut rows = Runs::new(&kept, first);
        for o in blk {
            *o = F::done(span(rows.next(1).0, 0, size));
        }
    });
}

/// The fold of a run of `n` elements, in four lanes.
#[inline]
fn run<F: Fold>(d: &[f32], off: usize, step: isize, n: usize) -> F::A {
    let mut a = [F::ZERO; 4];
    if step == 1 {
        let (quads, rest) = d[off..off + n].as_chunks::<4>();
        for q in quads {
            for (a, &x) in a.iter_mut().zip(q) {
                *a = F::join(*a, F::of(x));
            }
        }
        for &x in rest {
            a[0] = F::join(a[0], F::of(x));
        }
    } else {
        let mut o = off;
        for i in 0..n {
            let l = if i < n / 4 * 4 { i % 4 } else { 0 };
            a[l] = F::join(a[l], F::of(d[o]));
            o = o.wrapping_add_signed(step);
        }
    }
    F::join(F::join(a[0], a[1]), F::join(a[2], a[3]))
}

/// The leading (batch) dimensions of a stack of matrices.
fn batch_view(v: &View) -> View {
    let mut out = View {
        shape: Dims::empty(),
        strides: v.strides,
        offset: v.offset,
    };
    for i in 0..v.shape.rank().saturating_sub(2) {
        out.shape.push(v.shape[i]);
    }
    out
}

fn matmul(a: &[f32], va: &View, b: &[f32], vb: &View, out: &mut [f32]) -> Result<()> {
    let r = va.shape.rank();
    let (m, k, n) = (va.shape[r - 2], va.shape[r - 1], vb.shape[r - 1]);
    if k == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let (ba, bb) = (batch_view(va), batch_view(vb));
    let one = |i: usize, c: &mut [f32], serial: bool| {
        let (oa, ob) = (Runs::new(&ba, i).next(1).0, Runs::new(&bb, i).next(1).0);
        let a = Mat {
            data: a,
            off: oa,
            rs: va.strides[r - 2],
            cs: va.strides[r - 1],
        };
        let b = Mat {
            data: b,
            off: ob,
            rs: vb.strides[r - 2],
            cs: vb.strides[r - 1],
        };
        gemm(a, b, c, n, [m, k, n], false, serial)
    };
    if out.len() / (m * n) < looma::current_num_threads() {
        return out
            .chunks_exact_mut(m * n)
            .enumerate()
            .try_for_each(|(i, c)| one(i, c, false));
    }
    let failed = std::sync::atomic::AtomicBool::new(false);
    par::rows(out, m * n, m * n * k, |first, blk| {
        for (i, c) in blk.chunks_exact_mut(m * n).enumerate() {
            if one(first + i, c, true).is_err() {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
    if failed.into_inner() {
        return Err(StatError::InvalidParameter("out of memory"));
    }
    Ok(())
}

fn assemble<'a>(
    fill: f32,
    starts: &[[usize; MAX_RANK]],
    shape: &Dims,
    out: &mut [f32],
    input: impl Fn(usize) -> (&'a [f32], &'a View) + Sync,
) {
    let r = shape.rank();
    let width = if r == 0 { 1 } else { shape[r - 1] };
    // Short rows of pieces that lie side by side: a piece at a time.
    let beside = r > 0
        && width <= 16
        && starts.iter().enumerate().all(|(p, start)| {
            let v = input(p).1;
            v.is_contiguous()
                && v.shape.as_slice()[..r - 1] == shape.as_slice()[..r - 1]
                && start[..r - 1].iter().all(|&s| s == 0)
        });
    par::rows(out, width, width, |first, blk| {
        if beside {
            blk.fill(fill);
            for (p, start) in starts.iter().enumerate() {
                let (d, v) = input(p);
                let len = v.shape[r - 1];
                let d = &d[v.offset + first * len..];
                let rows = blk.chunks_exact_mut(width);
                if len == 1 {
                    let at = start[r - 1];
                    rows.zip(d).for_each(|(o, &x)| o[at] = x);
                } else if len > 0 {
                    for (o, x) in rows.zip(d.chunks_exact(len)) {
                        o[start[r - 1]..][..len].copy_from_slice(x);
                    }
                }
            }
            return;
        }
        for (i, row) in blk.chunks_exact_mut(width).enumerate() {
            row.fill(fill);
            for (p, start) in starts.iter().enumerate() {
                let (d, v) = input(p);
                // The row's place among the piece's rows, if it is there.
                let (mut at, mut idx) = (first + i, v.offset.cast_signed());
                let mut inside = v.shape.numel() > 0;
                for a in (0..r.saturating_sub(1)).rev() {
                    let c = at % shape[a];
                    at /= shape[a];
                    inside &= c >= start[a] && c - start[a] < v.shape[a];
                    idx += (c.cast_signed() - start[a].cast_signed()) * v.strides[a];
                }
                if !inside {
                    continue;
                }
                let (from, len, step) = if r == 0 {
                    (0, 1, 0)
                } else {
                    (start[r - 1], v.shape[r - 1], v.strides[r - 1])
                };
                let mut o = idx.cast_unsigned();
                let dst = &mut row[from..from + len];
                if step == 1 {
                    dst.copy_from_slice(&d[o..o + len]);
                } else {
                    for x in dst {
                        *x = d[o];
                        o = o.wrapping_add_signed(step);
                    }
                }
            }
        }
    });
}

pub(super) const DIVIDE: StatError = StatError::InvalidParameter("integer division by zero");
pub(super) const INDEX: StatError = StatError::InvalidParameter("index out of range");

fn gather(
    v: &View,
    idx: &[f32],
    vi: &View,
    axis: usize,
    out: &mut [f32],
    d: impl Fn(usize) -> f32 + Sync,
    run: impl Fn(usize, &mut [f32]) + Sync,
) -> Result<()> {
    let (limit, stride) = (v.shape[axis], v.strides[axis]);
    // Where an output reads, but for its index along the axis.
    let mut base = View {
        shape: vi.shape,
        ..*v
    };
    base.strides[axis] = 0;
    let bad = std::sync::atomic::AtomicBool::new(false);
    let r = v.shape.rank();
    if axis + 1 < r && vi.strides[r - 1] == 0 && v.strides[r - 1] == 1 {
        // Whole rows, as of an embedding: one index for each.
        let width = vi.shape[r - 1];
        let lead = |v: &View| {
            let mut o = *v;
            o.shape = Dims::empty();
            v.shape.as_slice()[..r - 1]
                .iter()
                .for_each(|&d| o.shape.push(d));
            o.coalesce()
        };
        let (base, vi) = (lead(&base), lead(vi));
        par::rows(out, width, width + 16, |first, blk| {
            let (mut at, mut ix) = (Runs::new(&base, first), Runs::new(&vi, first));
            for o in blk.chunks_exact_mut(width) {
                let i = idx[ix.next(1).0].to_bits() as usize;
                let at = at.next(1).0;
                if i < limit {
                    run(at.wrapping_add_signed(i.cast_signed() * stride), o);
                } else {
                    bad.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        });
        return if bad.into_inner() { Err(INDEX) } else { Ok(()) };
    }
    let vi = vi.coalesce();
    let base = base.coalesce();
    par::rows(out, 1, 4, |first, blk| {
        let mut ix = [0.0f32; CHUNK];
        let mut runs = Runs::new(&base, first);
        for (c, dst) in blk.chunks_mut(CHUNK).enumerate() {
            let ix = &mut ix[..dst.len()];
            eval::load(idx, &vi, first + c * CHUNK, ix);
            let mut at = 0;
            while at < dst.len() {
                let (mut o, step, len) = runs.next(dst.len() - at);
                for (x, i) in dst[at..at + len].iter_mut().zip(&ix[at..at + len]) {
                    let i = i.to_bits() as usize;
                    if i < limit {
                        *x = d(o.wrapping_add_signed(i.cast_signed() * stride));
                    } else {
                        bad.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    o = o.wrapping_add_signed(step);
                }
                at += len;
            }
        }
    });
    if bad.into_inner() {
        Err(INDEX)
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter(
    idx: &[f32],
    vi: &View,
    s: &[f32],
    vs: &View,
    shape: &Dims,
    axis: usize,
    out: &mut [f32],
    f: impl Fn(f32, f32) -> f32,
) -> Result<()> {
    let limit = shape[axis];
    let mut base = View {
        shape: vi.shape,
        ..View::contiguous(*shape)
    };
    let stride = base.strides[axis];
    base.strides[axis] = 0;
    let n = vi.shape.numel();
    let (vi, vs, base) = (vi.coalesce(), vs.coalesce(), base.coalesce());
    let (mut ix, mut sx) = ([0.0f32; CHUNK], [0.0f32; CHUNK]);
    let mut runs = Runs::new(&base, 0);
    let mut lo = 0;
    // In order on one thread: positions may repeat, and floats must add up
    // in one order.
    while lo < n {
        let len = CHUNK.min(n - lo);
        eval::load(idx, &vi, lo, &mut ix[..len]);
        eval::load(s, &vs, lo, &mut sx[..len]);
        let mut at = 0;
        while at < len {
            let (mut o, step, run) = runs.next(len - at);
            for (i, &x) in ix[at..at + run].iter().zip(&sx[at..at + run]) {
                let i = i.to_bits() as usize;
                if i >= limit {
                    return Err(INDEX);
                }
                let y = &mut out[o.wrapping_add_signed(i.cast_signed() * stride)];
                *y = f(*y, x);
                o = o.wrapping_add_signed(step);
            }
            at += run;
        }
        lo += len;
    }
    Ok(())
}

/// Philox4x32-10 (Salmon et al., 2011): block `i` of stream `s` under
/// `seed`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(super) fn philox(seed: u64, i: u64, s: [u32; 2]) -> [u32; 4] {
    let mut key = [seed as u32, (seed >> 32) as u32];
    let mut c = [i as u32, (i >> 32) as u32, s[0], s[1]];
    for round in 0..10 {
        if round > 0 {
            key[0] = key[0].wrapping_add(0x9E37_79B9);
            key[1] = key[1].wrapping_add(0xBB67_AE85);
        }
        let p0 = u64::from(c[0]) * 0xD251_1F53;
        let p1 = u64::from(c[2]) * 0xCD9E_8D57;
        c = [
            (p1 >> 32) as u32 ^ c[1] ^ key[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ c[3] ^ key[1],
            p0 as u32,
        ];
    }
    c
}

/// mimir's `fillRand`, element for element.
#[allow(clippy::cast_possible_truncation)]
fn rand(seed: u64, normal: bool, out: &mut [f32]) {
    const S: f64 = 1.0 / 16_777_216.0;
    par::rows(out, 1, if normal { 64 } else { 8 }, |first, blk| {
        let mut at = 0;
        while at < blk.len() {
            let i = first + at;
            let w = philox(seed, (i / 4) as u64, [0, 0]);
            let n = (4 - i % 4).min(blk.len() - at);
            for l in i % 4..i % 4 + n {
                blk[at] = if normal {
                    let p = l & !1;
                    let u1 = f64::from((w[p] >> 8) + 1) * S;
                    let u2 = f64::from(w[p + 1] >> 8) * S;
                    let r = (-2.0 * gomath::ln(u1)).sqrt();
                    let (sin, cos) = gomath::sin_cos(2.0 * std::f64::consts::PI * u2);
                    (r * if l & 1 == 0 { cos } else { sin }) as f32
                } else {
                    (f64::from(w[l] >> 8) * S) as f32
                };
                at += 1;
            }
        }
    });
}

impl Instr {
    pub(super) fn load(dst: u8, input: u8, from: DType) -> Self {
        let none = Src::Const(0.0);
        Self {
            op: match from {
                DType::BF16 => EOp::LoadB,
                DType::F16 => EOp::LoadH,
                _ => EOp::Load,
            },
            dst,
            a: Src::In(input),
            b: none,
            c: none,
        }
    }
}

//! The lazy graph: operations record nodes, and [`Engine::realize`]
//! computes the ones asked for.

use super::attn::Attn;
use super::backend::{Back, Buf, Cpu};
use super::eval::{simd, EOp, Job};
use super::extra::Rule;
use super::gpu::{self, Device};
use super::half::{self, words, Brain, Half, Ieee};
use super::layout::Layout;
use super::plan::{Plans, Pool};
use super::view::{Dims, MAX_RANK};
use super::whole::Whole;
use super::window::Slide;
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::tensor::conv::Conv;
use crate::tensor::quant::{QMatrix, QType};
use std::sync::atomic::{AtomicU32, Ordering};

/// The type of a tensor's elements.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub enum DType {
    /// 32-bit floats.
    F32,
    /// 32-bit integers, which wrap on overflow.
    I32,
    /// The top half of a 32-bit float: its 8 bits of exponent and 7 of
    /// fraction. A type to store: see [`Engine`].
    BF16,
    /// 16-bit floats of IEEE 754: 5 bits of exponent and 10 of fraction. A
    /// type to store: see [`Engine`].
    F16,
    /// Weights quantized in blocks, as ggml stores them. They are only
    /// read: by [`Engine::matmul_t`], [`Engine::gather`] and
    /// [`Engine::cast`].
    Quant(QType),
}

impl DType {
    /// Whether the elements are floats.
    #[must_use]
    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::BF16 | DType::F16)
    }

    /// A number for each type.
    pub(super) fn code(self) -> u64 {
        match self {
            DType::F32 => 0,
            DType::I32 => 1,
            DType::BF16 => 2,
            DType::F16 => 3,
            DType::Quant(QType::Q8_0) => 4,
            DType::Quant(QType::Q4K) => 5,
            DType::Quant(QType::Q6K) => 6,
        }
    }

    pub(super) fn is_half(self) -> bool {
        matches!(self, DType::BF16 | DType::F16)
    }
}

/// A handle to a tensor of an [`Engine`]. It is a number, free to copy;
/// one that outlives its tensor (see [`Engine::release`]) or comes from
/// another engine is refused with an error.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Lazy {
    pub(super) i: u32,
    engine: u32,
    born: u64,
}

/// A position in an engine's graph, to [`Engine::release`] back to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mark {
    nodes: usize,
    engine: u32,
    born: u64,
}

/// Activations with a derivative of their own, computed from the input,
/// so that the backward pass keeps no intermediate value of the forward.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Act {
    Relu,
    Sigmoid,
    Tanh,
    Gelu,
    Silu,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Op {
    /// Memory the user filled.
    Leaf,
    /// Every element is the value (bits of an `i32` for integers).
    Const(f32),
    /// An elementwise operation on one to three operands of its shape.
    Elem(EOp),
    Reshape,
    Expand,
    Permute([u8; MAX_RANK]),
    /// From the corner at this place in `Graph::corners`.
    Shrink(u32),
    Flip(u8),
    Reduce {
        max: bool,
        mask: u8,
    },
    MatMul,
    /// The first source times the transpose of the second, quantized.
    /// By quantized weights: with activations rounded too, or by their
    /// exact values.
    QMatMul(bool),
    /// The values of a quantized source.
    Decode,
    /// Source `i`'s elements lie from corner `at + i` on, over `fill`.
    Assemble {
        at: u32,
        fill: f32,
    },
    Gather(u8),
    ScatterAdd(u8),
    Scatter(u8),
    /// Slices along the dimension at given positions, read and written.
    Take(u8),
    Put(u8),
    /// A kernel over whole inputs.
    Whole {
        op: Whole,
        seed: u64,
    },
    /// Windows of the geometry at this place in `Graph::windows`.
    Slide {
        kind: Slide,
        at: u32,
        fill: f32,
    },
    Rand {
        seed: u64,
        normal: bool,
    },
    /// The source itself, without a gradient.
    Detach,
    /// The first source itself, an activation of the second.
    Act(Act),
    /// The first source itself, a function of the ones after it.
    Rule(Rule),
    /// The source itself, laid out over a mesh as this one of
    /// `Graph::places` says.
    Place(u32),
}

impl Op {
    /// Whether the node is its first source under another name.
    pub(super) fn is_alias(self) -> bool {
        matches!(self, Op::Detach | Op::Act(_) | Op::Rule(_) | Op::Place(_))
    }
}

pub(super) const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub(super) struct Node {
    pub(super) op: Op,
    pub(super) dtype: DType,
    pub(super) shape: Dims,
    /// Its sources, in `Graph::args`.
    pub(super) args: u32,
    pub(super) nargs: u32,
    /// Its memory in the pool, once realized.
    pub(super) buf: u32,
    /// When it was made, and when its memory was last written over.
    pub(super) born: u64,
    pub(super) written: u64,
}

#[derive(Default)]
pub(super) struct Graph {
    pub(super) nodes: Vec<Node>,
    pub(super) args: Vec<u32>,
    pub(super) corners: Vec<[usize; MAX_RANK]>,
    pub(super) windows: Vec<Conv>,
    pub(super) places: Vec<Layout>,
    pub(super) clock: u64,
}

impl Graph {
    pub(super) fn src(&self, n: &Node, i: usize) -> u32 {
        self.args[n.args as usize + i]
    }

    /// The node that `i` is another name of.
    pub(super) fn real(&self, mut i: u32) -> u32 {
        while self.nodes[i as usize].op.is_alias() {
            i = self.src(&self.nodes[i as usize], 0);
        }
        i
    }
}

/// A lazy tensor engine, the port of mimir's: operations on [`Lazy`]
/// tensors record a graph, [`Engine::grad`] extends it with derivatives,
/// and [`Engine::realize`] fuses it into kernels, plans their memory, and
/// runs them on the CPU.
///
/// A training step usually builds the same graph as the one before it. The
/// engine then finds the plan it made the first time and runs it without
/// planning or allocating anything.
///
/// Tensors of [`DType::BF16`] and [`DType::F16`] take half the memory.
/// Operations compute in 32 bits and round their results to the nearest
/// element, ties to even: an elementwise operation, a scan or a product
/// returns the type of its operands, once rounded, and `F32` if they are of
/// different float types. Reductions, `softmax`, Fourier transforms,
/// attention and linear algebra return `F32`.
///
/// ```
/// use ferrostat::engine::Engine;
///
/// # fn main() -> ferrostat::Result<()> {
/// let mut g = Engine::new();
/// let w = g.data(&[1.0, 2.0], &[2])?;
/// for _ in 0..100 {
///     let step = g.mark();
///     // loss = Σ (w − 3)²
///     let three = g.scalar(3.0)?;
///     let d = g.sub(w, three)?;
///     let sq = g.mul(d, d)?;
///     let loss = g.sum(sq, &[])?;
///     let dw = g.grad(loss, &[w])?[0];
///     let lr = g.scalar(0.1)?;
///     let move_by = g.mul(dw, lr)?;
///     let next = g.sub(w, move_by)?;
///     g.assign(w, next)?;
///     g.realize(&[loss])?;
///     g.release(step)?;
/// }
/// assert!(g.read(w)?.iter().all(|w| (w - 3.0).abs() < 1e-5));
/// # Ok(())
/// # }
/// ```
pub struct Engine {
    pub(super) g: Graph,
    pub(super) id: u32,
    pub(super) backend: Back,
    pub(super) pool: Pool<Buf>,
    pub(super) plans: Plans,
    /// Writes to make at the next realize: the tensor and its new value.
    pub(super) assigns: Vec<(u32, u32)>,
    /// Scratch of `grad`: each node's gradient so far, and whether it
    /// depends on a tensor differentiated by.
    adj: Vec<u32>,
    needs: Vec<bool>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("nodes", &self.g.nodes.len())
            .field("bytes", &self.pool.bytes())
            .field("plans", &self.plans.len())
            .finish_non_exhaustive()
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

static ENGINES: AtomicU32 = AtomicU32::new(0);

pub(super) fn bad<T>(why: &'static str) -> Result<T> {
    Err(StatError::InvalidParameter(why))
}

const QUANT: &str = "quantized weights are only multiplied by, gathered from and cast";
const LOG2_E: f32 = std::f32::consts::LOG2_E;
const LN_2: f32 = std::f32::consts::LN_2;

impl Engine {
    /// An empty engine, on the CPU unless
    /// [`set_default_device`](super::set_default_device) chose another.
    #[must_use]
    pub fn new() -> Self {
        Self::over(gpu::default())
    }

    pub(super) fn over(backend: Back) -> Self {
        Self {
            g: Graph::default(),
            id: ENGINES.fetch_add(1, Ordering::Relaxed),
            backend,
            pool: Pool::default(),
            plans: Plans::default(),
            assigns: Vec::new(),
            adj: Vec::new(),
            needs: Vec::new(),
        }
    }

    /// An empty engine on the same device.
    pub(crate) fn beside(&self) -> Self {
        Self::over(match &self.backend {
            Back::Cpu(_) => Back::Cpu(Cpu),
            Back::Gpu(g) => g.beside(),
        })
    }

    /// An empty engine whose tensors live and whose kernels run on `device`.
    ///
    /// A GPU runs behind the CPU: [`realize`](Engine::realize) returns once
    /// its kernels are queued, unless one of them can fail, and reading a
    /// tensor waits for them. Matrix decompositions and gamma and Poisson
    /// samples are computed by the CPU, from copies. Sums and special
    /// functions agree with the CPU's to about the precision of an `f32`.
    ///
    /// # Errors
    ///
    /// [`StatError::Unsupported`] if there is no such device, or its
    /// driver's libraries are missing.
    pub fn on(device: Device) -> Result<Self> {
        Ok(Self::over(gpu::open(device)?))
    }

    /// The device of the engine.
    #[must_use]
    pub fn device(&self) -> Device {
        self.backend.device()
    }

    /// Limits the memory of all tensors, free and in use, to `bytes`. A
    /// [`realize`](Engine::realize) that would pass it returns an error
    /// before it computes anything.
    pub fn set_memory_limit(&mut self, bytes: usize) {
        self.pool.limit = bytes / 4;
    }

    /// The memory the engine holds for tensors, in bytes, including what
    /// it keeps to reuse.
    #[must_use]
    pub fn memory(&self) -> usize {
        self.pool.bytes()
    }

    /// Frees the memory kept for reuse.
    pub fn trim(&mut self) {
        self.pool.trim();
    }

    /// The number of plans made so far; a repeated step adds none.
    #[must_use]
    pub fn plans_made(&self) -> u64 {
        self.plans.made
    }

    // --- Nodes ---

    pub(super) fn at(&self, t: Lazy) -> Result<&Node> {
        match self.g.nodes.get(t.i as usize) {
            Some(n) if n.born == t.born && self.id == t.engine => Ok(n),
            _ => bad("the tensor was released or belongs to another engine"),
        }
    }

    pub(super) fn handle(&self, i: u32) -> Lazy {
        Lazy {
            i,
            engine: self.id,
            born: self.g.nodes[i as usize].born,
        }
    }

    /// Records an operation. Those that do not know the half types read
    /// their sources widened, and a result of a half type is rounded.
    pub(super) fn push(
        &mut self,
        op: Op,
        dtype: DType,
        shape: Dims,
        args: &[Lazy],
    ) -> Result<Lazy> {
        for (k, &a) in args.iter().enumerate() {
            let reads = matches!(
                (op, k),
                (Op::QMatMul(_), 1) | (Op::Decode | Op::Gather(_) | Op::Take(_) | Op::Detach, 0)
            );
            if matches!(self.at(a)?.dtype, DType::Quant(_)) && !reads {
                return bad(QUANT);
            }
        }
        let any = args.iter().try_fold(dtype.is_half(), |h, &a| {
            Ok::<_, StatError>(h || self.at(a)?.dtype.is_half())
        })?;
        let native = matches!(
            op,
            Op::Leaf
                | Op::Reshape
                | Op::Expand
                | Op::Permute(_)
                | Op::Shrink(_)
                | Op::Flip(_)
                | Op::Put(_)
                | Op::Detach
                | Op::Act(_)
                | Op::Rule(_)
                | Op::Place(_)
                | Op::Elem(EOp::Widen | EOp::RoundB | EOp::RoundH)
        );
        if !any || native {
            return self.record(op, dtype, shape, args);
        }
        let mut wide = [Lazy {
            i: 0,
            engine: 0,
            born: 0,
        }; MAX_RANK];
        let wide = wide
            .get_mut(..args.len())
            .ok_or(StatError::InvalidParameter("too many operands"))?;
        for (k, (w, &a)) in wide.iter_mut().zip(args).enumerate() {
            // Tables and weights may be large: these read halves themselves.
            let native = match op {
                Op::Gather(_) | Op::Take(_) => k == 0,
                Op::QMatMul(_) => k == 1,
                Op::Whole {
                    op: Whole::Attention(Attn { half: Some(_), .. }),
                    ..
                } => k == 1 || k == 2,
                _ => false,
            };
            *w = if native { a } else { self.widened(a)? };
        }
        if !dtype.is_half() {
            return self.record(op, dtype, shape, wide);
        }
        let y = self.record(op, DType::F32, shape, wide)?;
        self.cast(y, dtype)
    }

    /// `t`, or its values as 32-bit floats if it is of a half type.
    pub(super) fn widened(&mut self, t: Lazy) -> Result<Lazy> {
        if self.at(t)?.dtype.is_half() {
            self.cast(t, DType::F32)
        } else {
            Ok(t)
        }
    }

    /// The floats `t` as 32-bit ones.
    pub(super) fn wide(&mut self, t: Lazy) -> Result<Lazy> {
        if !self.at(t)?.dtype.is_float() {
            return bad("the operation takes floats");
        }
        self.widened(t)
    }

    /// The type that floats of the types of `ts` combine to.
    pub(super) fn promoted(&self, ts: &[Lazy]) -> Result<DType> {
        let mut to = None;
        for &t in ts {
            let d = self.at(t)?.dtype;
            to = match to {
                None => Some(d),
                Some(x) if x == d => to,
                Some(x) if x.is_float() && d.is_float() => Some(DType::F32),
                _ => return bad("the operands have different types"),
            };
        }
        to.ok_or(StatError::EmptyInput)
    }

    /// `f` computed in 32 bits and rounded once.
    fn through(
        &mut self,
        t: Lazy,
        f: impl FnOnce(&mut Self, Lazy) -> Result<Lazy>,
    ) -> Result<Lazy> {
        let dtype = self.at(t)?.dtype;
        if !dtype.is_half() {
            return f(self, t);
        }
        let x = self.cast(t, DType::F32)?;
        let y = f(self, x)?;
        self.cast(y, dtype)
    }

    /// [`record`](Engine::record) with sources by their numbers.
    pub(super) fn record_ids(
        &mut self,
        op: Op,
        dtype: DType,
        shape: Dims,
        args: &[u32],
    ) -> Result<()> {
        let y = self.record(op, dtype, shape, &[])?;
        self.g.args.extend_from_slice(args);
        self.g.nodes[y.i as usize].nargs = args.len() as u32;
        Ok(())
    }

    /// `t` constrained to a layout over a mesh.
    pub(super) fn placed(&mut self, t: Lazy, at: Layout) -> Result<Lazy> {
        let n = *self.at(t)?;
        self.g.places.push(at);
        let at = self.g.places.len() as u32 - 1;
        self.push(Op::Place(at), n.dtype, n.shape, &[t])
    }

    /// Drops the whole graph.
    pub(super) fn clear(&mut self) {
        for n in self.g.nodes.drain(..) {
            if n.buf != NONE {
                self.pool.give(n.buf);
            }
        }
        self.g.args.clear();
        self.g.corners.clear();
        self.g.windows.clear();
        self.assigns.clear();
    }

    fn record(&mut self, op: Op, dtype: DType, shape: Dims, args: &[Lazy]) -> Result<Lazy> {
        let i = self.g.nodes.len();
        if i >= NONE as usize || self.g.args.len() + args.len() >= NONE as usize {
            return bad("the graph is full");
        }
        let at = self.g.args.len() as u32;
        self.g.args.extend(args.iter().map(|a| a.i));
        self.g.clock += 1;
        self.g.nodes.push(Node {
            op,
            dtype,
            shape,
            args: at,
            nargs: args.len() as u32,
            buf: NONE,
            born: self.g.clock,
            written: 0,
        });
        Ok(Lazy {
            i: i as u32,
            engine: self.id,
            born: self.g.clock,
        })
    }

    /// A position to [`release`](Engine::release) back to. Tensors that
    /// live across steps are made before it.
    #[must_use]
    pub fn mark(&self) -> Mark {
        let born = self.g.nodes.last().map_or(0, |n| n.born);
        Mark {
            nodes: self.g.nodes.len(),
            engine: self.id,
            born,
        }
    }

    /// Drops every tensor made since `m` and keeps their memory for reuse.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `m` was itself released or is of
    /// another engine.
    pub fn release(&mut self, m: Mark) -> Result<()> {
        let last = m
            .nodes
            .checked_sub(1)
            .and_then(|i| self.g.nodes.get(i))
            .map_or(0, |n| n.born);
        if m.engine != self.id || m.nodes > self.g.nodes.len() || last != m.born {
            return bad("the mark was released or belongs to another engine");
        }
        for n in &self.g.nodes[m.nodes..] {
            if n.buf != NONE {
                self.pool.give(n.buf);
            }
        }
        self.g.nodes.truncate(m.nodes);
        let args = self.g.nodes.last().map_or(0, |n| n.args + n.nargs);
        self.g.args.truncate(args as usize);
        // Corners of kept nodes come before those of dropped ones.
        let mut corners = 0;
        for n in self.g.nodes.iter().rev() {
            match n.op {
                Op::Shrink(at) => corners = at as usize + 1,
                Op::Assemble { at, .. } => corners = (at + n.nargs) as usize,
                _ => continue,
            }
            break;
        }
        self.g.corners.truncate(corners);
        let windows = self.g.nodes.iter().rev().find_map(|n| match n.op {
            Op::Slide { at, .. } => Some(at as usize + 1),
            _ => None,
        });
        self.g.windows.truncate(windows.unwrap_or(0));
        let places = self.g.nodes.iter().rev().find_map(|n| match n.op {
            Op::Place(at) => Some(at as usize + 1),
            _ => None,
        });
        self.g.places.truncate(places.unwrap_or(0));
        self.assigns
            .retain(|&(p, v)| (p as usize) < m.nodes && (v as usize) < m.nodes);
        Ok(())
    }

    /// The sizes of `t`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a stale handle.
    pub fn shape(&self, t: Lazy) -> Result<Dims> {
        Ok(self.at(t)?.shape)
    }

    /// The element type of `t`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a stale handle.
    pub fn dtype(&self, t: Lazy) -> Result<DType> {
        Ok(self.at(t)?.dtype)
    }

    // --- Sources ---

    pub(super) fn leaf(&mut self, dtype: DType, n: usize, shape: &[usize]) -> Result<Lazy> {
        let shape = Dims::new(shape)?;
        if shape.numel() != n {
            return Err(StatError::DimensionMismatch {
                expected: shape.numel(),
                found: n,
            });
        }
        let buf = self.pool.take(&self.backend, words(dtype, n))?;
        let t = self.push(Op::Leaf, dtype, shape, &[]);
        match t {
            Ok(t) => self.g.nodes[t.i as usize].buf = buf,
            Err(_) => self.pool.give(buf),
        }
        t
    }

    /// A tensor holding a copy of `v`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if `shape` does not hold
    /// `v.len()` elements, [`StatError::InvalidParameter`] past 8
    /// dimensions or the memory limit.
    pub fn data(&mut self, v: &[f32], shape: &[usize]) -> Result<Lazy> {
        let t = self.leaf(DType::F32, v.len(), shape)?;
        self.set(t, v)?;
        Ok(t)
    }

    /// A tensor holding a copy of the integers `v`.
    ///
    /// # Errors
    ///
    /// As [`data`](Engine::data).
    pub fn data_i32(&mut self, v: &[i32], shape: &[usize]) -> Result<Lazy> {
        let t = self.leaf(DType::I32, v.len(), shape)?;
        self.set_i32(t, v)?;
        Ok(t)
    }

    /// A tensor of `dtype` whose elements are the nearest to those of `v`.
    ///
    /// # Errors
    ///
    /// As [`data`](Engine::data), and [`StatError::InvalidParameter`] if
    /// `dtype` is of integers.
    pub fn data_as(&mut self, v: &[f32], dtype: DType, shape: &[usize]) -> Result<Lazy> {
        if !dtype.is_float() {
            return bad("the tensor has another type");
        }
        let t = self.leaf(dtype, v.len(), shape)?;
        self.set_floats(t, v)?;
        Ok(t)
    }

    /// A tensor of a half type from the bits of its elements.
    ///
    /// # Errors
    ///
    /// As [`data`](Engine::data), and [`StatError::InvalidParameter`] if
    /// `dtype` is not a half type.
    pub fn data_bits(&mut self, v: &[u16], dtype: DType, shape: &[usize]) -> Result<Lazy> {
        if !dtype.is_half() {
            return bad("the tensor has another type");
        }
        let t = self.leaf(dtype, v.len(), shape)?;
        let out = self.writable(t, dtype, v.len())?;
        for (o, x) in out.iter_mut().zip(v.chunks(2)) {
            let hi = x.get(1).map_or(0, |&h| u32::from(h));
            *o = f32::from_bits(u32::from(x[0]) | hi << 16);
        }
        Ok(t)
    }

    /// A tensor whose elements are those of a file from byte `at` on, little
    /// endian. They are not copied, and take none of the engine's memory,
    /// unless `at` is not a multiple of 4. The first
    /// [`set`](Engine::set) or [`assign`](Engine::assign) copies them.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if they do not lie in the file, or
    /// past 8 dimensions or the memory limit.
    pub fn mapped(&mut self, m: &Map, at: usize, dtype: DType, shape: &[usize]) -> Result<Lazy> {
        const RANGE: StatError = StatError::InvalidParameter("the range does not lie in the file");
        let s = Dims::new(shape)?;
        let n = s.numel();
        let size = match dtype {
            DType::Quant(q) => {
                let cols = shape.last().copied().unwrap_or(1);
                if !cols.is_multiple_of(q.block_size()) {
                    return bad("quantized rows must be a whole number of blocks");
                }
                q.bytes(n)
            }
            d if d.is_half() => n.checked_mul(2),
            _ => n.checked_mul(4),
        };
        let size = size.ok_or(RANGE)?;
        let end = size.checked_add(at).ok_or(RANGE)?;
        let b = m.bytes().get(at..end).ok_or(RANGE)?;
        if let (Back::Gpu(_), true) = (&self.backend, cfg!(target_endian = "little")) {
            let t = self.leaf(dtype, n, shape)?;
            let buf = self.g.nodes[t.i as usize].buf;
            if let Buf::Gpu(m) = self.pool.get_mut(buf) {
                m.write(b)?;
            }
            return Ok(t);
        }
        let ready = matches!(dtype, DType::Quant(_)) || m.floats(at, words(dtype, n)).is_ok();
        if n > 0 && cfg!(target_endian = "little") && ready {
            let t = self.push(Op::Leaf, dtype, s, &[])?;
            let map = m.clone();
            self.g.nodes[t.i as usize].buf = self.pool.map(Buf::Map { map, at, n: size });
            return Ok(t);
        }
        let t = self.leaf(dtype, n, shape)?;
        let out = self.writable(t, dtype, n)?;
        if let DType::Quant(_) = dtype {
            // Bytes in memory order.
            for (o, b) in out.iter_mut().zip(b.chunks(4)) {
                let mut w = [0; 4];
                w[..b.len()].copy_from_slice(b);
                *o = f32::from_ne_bytes(w);
            }
            return Ok(t);
        }
        for (o, b) in out.iter_mut().zip(b.chunks(4)) {
            let mut w = [0; 4];
            w[..b.len()].copy_from_slice(b);
            *o = f32::from_le_bytes(w);
        }
        Ok(t)
    }

    /// A copy of block-quantized weights, `[rows, cols]`.
    ///
    /// # Errors
    ///
    /// As [`mapped`](Engine::mapped).
    pub fn quantized(&mut self, w: &QMatrix) -> Result<Lazy> {
        let m = Map::from_bytes(w.as_bytes())?;
        let shape = [w.rows(), w.cols()];
        self.mapped(&m, 0, DType::Quant(w.qtype()), &shape)
    }

    /// Gives a realized tensor that is part of a file memory of its own.
    pub(super) fn own(&mut self, t: Lazy) -> Result<()> {
        let n = self.g.nodes[t.i as usize];
        if let DType::Quant(_) = n.dtype {
            return bad("quantized weights are not written");
        }
        let Buf::Map { map, at, n: k } = self.pool.get(n.buf) else {
            return Ok(());
        };
        let (map, at, k) = (map.clone(), *at, k.div_ceil(4));
        let b = self.pool.take(&self.backend, k)?;
        let out = self.pool.get_mut(b).first_mut(k)?;
        out.copy_from_slice(map.floats(at, k)?);
        self.pool.give(n.buf);
        self.g.nodes[t.i as usize].buf = b;
        Ok(())
    }

    pub(crate) fn fill_zero(&mut self, t: Lazy) -> Result<()> {
        let n = *self.at(t)?;
        self.writable(t, n.dtype, n.shape.numel())?.fill(0.0);
        Ok(())
    }

    fn writable(&mut self, t: Lazy, dtype: DType, n: usize) -> Result<&mut [f32]> {
        self.memory_to_write(t, dtype, n)?
            .first_mut(words(dtype, n))
    }

    fn memory_to_write(&mut self, t: Lazy, dtype: DType, n: usize) -> Result<&mut Buf> {
        let node = *self.at(t)?;
        if node.dtype != dtype {
            return bad("the tensor has another type");
        }
        if node.buf == NONE {
            return bad("the tensor has no memory yet: realize it first");
        }
        if node.shape.numel() != n {
            return Err(StatError::DimensionMismatch {
                expected: node.shape.numel(),
                found: n,
            });
        }
        self.own(t)?;
        self.g.clock += 1;
        let node = &mut self.g.nodes[t.i as usize];
        node.written = self.g.clock;
        Ok(self.pool.get_mut(node.buf))
    }

    /// Writes `v` over the memory of a realized tensor, such as the next
    /// batch over the last. Tensors computed lazily from its old value can
    /// no longer be realized.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `t` is stale, not realized or
    /// not of floats, [`StatError::DimensionMismatch`] if the lengths
    /// differ.
    pub fn set(&mut self, t: Lazy, v: &[f32]) -> Result<()> {
        self.memory_to_write(t, DType::F32, v.len())?.write(v)
    }

    /// [`set`](Engine::set) for any type of floats: writes the elements
    /// nearest to those of `v`.
    ///
    /// # Errors
    ///
    /// As [`set`](Engine::set).
    pub fn set_floats(&mut self, t: Lazy, v: &[f32]) -> Result<()> {
        let dtype = self.at(t)?.dtype;
        if !dtype.is_half() {
            return self.set(t, v);
        }
        pack(dtype, self.writable(t, dtype, v.len())?, v);
        Ok(())
    }

    /// [`set`](Engine::set) for integers.
    ///
    /// # Errors
    ///
    /// As [`set`](Engine::set).
    pub fn set_i32(&mut self, t: Lazy, v: &[i32]) -> Result<()> {
        for (o, &x) in self.writable(t, DType::I32, v.len())?.iter_mut().zip(v) {
            *o = f32::from_bits(x.cast_unsigned());
        }
        Ok(())
    }

    /// The elements of a realized tensor.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `t` is stale, not realized or
    /// not of floats.
    pub fn read(&self, t: Lazy) -> Result<&[f32]> {
        self.memory_of(t, DType::F32)
    }

    /// Copies the elements of a realized tensor of any float type to `out`.
    ///
    /// # Errors
    ///
    /// As [`read`](Engine::read), and [`StatError::DimensionMismatch`] if
    /// the lengths differ.
    pub fn read_floats(&self, t: Lazy, out: &mut [f32]) -> Result<()> {
        let n = *self.at(t)?;
        if !n.dtype.is_float() {
            return bad("the tensor has another type");
        }
        if n.shape.numel() != out.len() {
            return Err(StatError::DimensionMismatch {
                expected: n.shape.numel(),
                found: out.len(),
            });
        }
        unpack(n.dtype, self.memory_of(t, n.dtype)?, out);
        Ok(())
    }

    /// The memory of a realized tensor of any type, as words.
    pub(crate) fn words_of(&self, t: Lazy) -> Result<&[f32]> {
        self.memory_of(t, self.at(t)?.dtype)
    }

    fn memory_of(&self, t: Lazy, dtype: DType) -> Result<&[f32]> {
        let node = self.at(t)?;
        if node.dtype != dtype {
            return bad("the tensor has another type");
        }
        let buf = self.g.nodes[self.g.real(t.i) as usize].buf;
        if buf == NONE {
            return bad("the tensor is not realized");
        }
        self.pool
            .get(buf)
            .words()
            .get(..words(dtype, node.shape.numel()))
            .ok_or(StatError::EmptyInput)
    }

    /// Copies the elements of a realized integer tensor to `out`.
    ///
    /// # Errors
    ///
    /// As [`read`](Engine::read), and [`StatError::DimensionMismatch`] if
    /// the lengths differ.
    pub fn read_i32(&self, t: Lazy, out: &mut [i32]) -> Result<()> {
        let v = self.memory_of(t, DType::I32)?;
        if v.len() != out.len() {
            return Err(StatError::DimensionMismatch {
                expected: v.len(),
                found: out.len(),
            });
        }
        for (o, x) in out.iter_mut().zip(v) {
            *o = x.to_bits().cast_signed();
        }
        Ok(())
    }

    /// A tensor of one repeated value. It takes no memory.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] past 8 dimensions.
    pub fn full(&mut self, v: f32, shape: &[usize]) -> Result<Lazy> {
        let shape = Dims::new(shape)?;
        self.push(Op::Const(v), DType::F32, shape, &[])
    }

    /// [`full`](Engine::full) for integers.
    ///
    /// # Errors
    ///
    /// As [`full`](Engine::full).
    pub fn full_i32(&mut self, v: i32, shape: &[usize]) -> Result<Lazy> {
        let shape = Dims::new(shape)?;
        self.push(
            Op::Const(f32::from_bits(v.cast_unsigned())),
            DType::I32,
            shape,
            &[],
        )
    }

    /// A constant without dimensions. Changing its value from step to step
    /// does not change the plan.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the graph is full.
    pub fn scalar(&mut self, v: f32) -> Result<Lazy> {
        self.full(v, &[])
    }

    /// Uniform numbers in `[0, 1)`: element `i` depends only on `seed` and
    /// `i`, and equals mimir's.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] past 8 dimensions.
    pub fn rand(&mut self, seed: u64, shape: &[usize]) -> Result<Lazy> {
        let shape = Dims::new(shape)?;
        self.push(
            Op::Rand {
                seed,
                normal: false,
            },
            DType::F32,
            shape,
            &[],
        )
    }

    /// Standard normal numbers, otherwise as [`rand`](Engine::rand).
    ///
    /// # Errors
    ///
    /// As [`rand`](Engine::rand).
    pub fn randn(&mut self, seed: u64, shape: &[usize]) -> Result<Lazy> {
        let shape = Dims::new(shape)?;
        self.push(Op::Rand { seed, normal: true }, DType::F32, shape, &[])
    }

    // --- Elementwise ---

    pub(super) fn common(&self, ts: &[Lazy]) -> Result<Dims> {
        let mut rank = 0;
        for &t in ts {
            rank = rank.max(self.at(t)?.shape.rank());
        }
        let mut out = [1usize; MAX_RANK];
        for &t in ts {
            let s = self.at(t)?.shape;
            for (o, &d) in out[rank - s.rank()..rank].iter_mut().zip(s.as_slice()) {
                if *o == 1 {
                    *o = d;
                } else if d != 1 && d != *o {
                    return Err(StatError::DimensionMismatch {
                        expected: *o,
                        found: d,
                    });
                }
            }
        }
        Dims::new(&out[..rank])
    }

    pub(super) fn stretch(&mut self, t: Lazy, shape: Dims) -> Result<Lazy> {
        let n = *self.at(t)?;
        if n.shape == shape {
            return Ok(t);
        }
        if let Op::Const(_) = n.op {
            return self.push(n.op, n.dtype, shape, &[]);
        }
        let mut lead = [1usize; MAX_RANK];
        let extra = shape.rank() - n.shape.rank();
        lead[extra..shape.rank()].copy_from_slice(n.shape.as_slice());
        let mut t = t;
        let lead = Dims::new(&lead[..shape.rank()])?;
        if extra > 0 {
            t = self.push(Op::Reshape, n.dtype, lead, &[t])?;
        }
        if lead == shape {
            Ok(t)
        } else {
            self.push(Op::Expand, n.dtype, shape, &[t])
        }
    }

    /// `t` repeated along dimensions of size 1, and new leading ones, to
    /// `shape`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if a dimension is neither 1 nor
    /// the wanted size.
    pub fn expand(&mut self, t: Lazy, shape: &[usize]) -> Result<Lazy> {
        let want = Dims::new(shape)?;
        let s = self.at(t)?.shape;
        if s.rank() > want.rank() {
            return Err(StatError::DimensionMismatch {
                expected: want.rank(),
                found: s.rank(),
            });
        }
        for (&d, &w) in s.as_slice().iter().zip(&shape[want.rank() - s.rank()..]) {
            if d != 1 && d != w {
                return Err(StatError::DimensionMismatch {
                    expected: w,
                    found: d,
                });
            }
        }
        self.stretch(t, want)
    }

    pub(super) fn unary(&mut self, op: EOp, t: Lazy) -> Result<Lazy> {
        let n = *self.at(t)?;
        let op = match (op, n.dtype) {
            (EOp::Neg, DType::I32) => EOp::NegI,
            (_, DType::I32) => return bad("the operation takes floats"),
            _ => op,
        };
        self.push(Op::Elem(op), n.dtype, n.shape, &[t])
    }

    pub(super) fn binary(&mut self, op: EOp, a: Lazy, b: Lazy) -> Result<Lazy> {
        let dtype = self.promoted(&[a, b])?;
        let op = match (op, dtype) {
            _ if dtype.is_float() => op,
            (EOp::Add, _) => EOp::AddI,
            (EOp::Mul, _) => EOp::MulI,
            (EOp::Max, _) => EOp::MaxI,
            (EOp::Lt, _) => EOp::LtI,
            (EOp::Eq, _) => EOp::EqI,
            (EOp::Mod, _) => EOp::ModI,
            (EOp::DivZ | EOp::RemZ | EOp::And | EOp::Or | EOp::Xor | EOp::Shl | EOp::Shr, _)
            | (EOp::DivU | EOp::RemU | EOp::ShrU, _) => op,
            _ => return bad("the operation takes floats"),
        };
        let shape = self.common(&[a, b])?;
        let (a, b) = (self.stretch(a, shape)?, self.stretch(b, shape)?);
        self.push(Op::Elem(op), dtype, shape, &[a, b])
    }

    /// `a` where `cond` is not zero, and `b` elsewhere.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if the shapes do not broadcast,
    /// [`StatError::InvalidParameter`] if `a` and `b` differ in type.
    pub fn select(&mut self, cond: Lazy, a: Lazy, b: Lazy) -> Result<Lazy> {
        let dtype = self.promoted(&[a, b])?;
        let op = if self.at(cond)?.dtype == DType::I32 {
            EOp::WhereI
        } else {
            EOp::Where
        };
        let shape = self.common(&[cond, a, b])?;
        let (c, a, b) = (
            self.stretch(cond, shape)?,
            self.stretch(a, shape)?,
            self.stretch(b, shape)?,
        );
        self.push(Op::Elem(op), dtype, shape, &[c, a, b])
    }

    /// `t` as `dtype`: floats become integers toward zero and saturate, and
    /// half types get the nearest element, ties to even.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a stale handle.
    pub fn cast(&mut self, t: Lazy, dtype: DType) -> Result<Lazy> {
        let n = *self.at(t)?;
        if n.dtype == dtype {
            return Ok(t);
        }
        if let DType::Quant(_) = dtype {
            return bad("weights are quantized with `QMatrix::quantize`");
        }
        if let DType::Quant(_) = n.dtype {
            let x = self.push(Op::Decode, DType::F32, n.shape, &[t])?;
            return self.cast(x, dtype);
        }
        let op = match (n.dtype, dtype) {
            (_, DType::I32) => EOp::ToI,
            (DType::I32, _) => EOp::ToF,
            (_, DType::F32) => EOp::Widen,
            (DType::F32, DType::BF16) => EOp::RoundB,
            (DType::F32, DType::F16) => EOp::RoundH,
            _ => {
                let x = self.cast(t, DType::F32)?;
                return self.cast(x, dtype);
            }
        };
        self.push(Op::Elem(op), dtype, n.shape, &[t])
    }

    /// `t` without its gradient.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a stale handle.
    pub fn detach(&mut self, t: Lazy) -> Result<Lazy> {
        let n = *self.at(t)?;
        self.push(Op::Detach, n.dtype, n.shape, &[t])
    }

    fn with(&mut self, t: Lazy, op: EOp, v: f32) -> Result<Lazy> {
        let v = match self.at(t)?.dtype {
            DType::BF16 => half::round::<Brain>(v),
            DType::F16 => half::round::<Ieee>(v),
            _ => v,
        };
        self.through(t, |e, t| {
            let c = e.scalar(v)?;
            e.binary(op, t, c)
        })
    }

    /// `t + v`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn add_scalar(&mut self, t: Lazy, v: f32) -> Result<Lazy> {
        self.with(t, EOp::Add, v)
    }

    /// `t · v`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn mul_scalar(&mut self, t: Lazy, v: f32) -> Result<Lazy> {
        self.with(t, EOp::Mul, v)
    }

    // --- Movement ---

    /// The same elements in another shape.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if the sizes differ.
    pub fn reshape(&mut self, t: Lazy, shape: &[usize]) -> Result<Lazy> {
        let n = *self.at(t)?;
        let shape = Dims::new(shape)?;
        if shape.numel() != n.shape.numel() {
            return Err(StatError::DimensionMismatch {
                expected: n.shape.numel(),
                found: shape.numel(),
            });
        }
        if shape == n.shape {
            return Ok(t);
        }
        if let Op::Const(_) = n.op {
            return self.push(n.op, n.dtype, shape, &[]);
        }
        if let (Op::Reshape, NONE) = (n.op, n.buf) {
            // Back to what it was.
            let s = self.handle(self.g.src(&n, 0));
            if self.at(s)?.shape == shape {
                return Ok(s);
            }
        }
        self.push(Op::Reshape, n.dtype, shape, &[t])
    }

    /// The dimensions reordered: dimension `i` of the result is dimension
    /// `perm[i]` of `t`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `perm` is a permutation.
    pub fn permute(&mut self, t: Lazy, perm: &[usize]) -> Result<Lazy> {
        let n = *self.at(t)?;
        let r = n.shape.rank();
        let (mut p, mut seen, mut shape) = ([0u8; MAX_RANK], 0u32, n.shape);
        if perm.len() != r {
            return Err(StatError::DimensionMismatch {
                expected: r,
                found: perm.len(),
            });
        }
        for (i, &a) in perm.iter().enumerate() {
            if a >= r || seen >> a & 1 == 1 {
                return bad("not a permutation of the dimensions");
            }
            seen |= 1 << a;
            p[i] = a as u8;
            shape.set(i, n.shape[a]);
        }
        self.push(Op::Permute(p), n.dtype, shape, &[t])
    }

    /// The last two dimensions exchanged.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] below two dimensions.
    pub fn transpose(&mut self, t: Lazy) -> Result<Lazy> {
        let r = self.at(t)?.shape.rank();
        if r < 2 {
            return bad("a transpose needs two dimensions");
        }
        let mut p = [0, 1, 2, 3, 4, 5, 6, 7];
        p.swap(r - 1, r - 2);
        self.permute(t, &p[..r])
    }

    pub(super) fn corner(&mut self, c: &[usize]) -> Result<u32> {
        let at = self.g.corners.len();
        if at >= NONE as usize {
            return bad("the graph is full");
        }
        let mut full = [0; MAX_RANK];
        full[..c.len()].copy_from_slice(c);
        self.g.corners.push(full);
        Ok(at as u32)
    }

    pub(super) fn window(&mut self, cv: Conv) -> Result<u32> {
        let at = self.g.windows.len();
        if at >= NONE as usize {
            return bad("the graph is full");
        }
        self.g.windows.push(cv);
        Ok(at as u32)
    }

    /// The block of `t` of the given shape whose first element is at
    /// `start`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if the ranks differ,
    /// [`StatError::InvalidParameter`] if the block does not lie in `t`.
    pub fn shrink(&mut self, t: Lazy, start: &[usize], shape: &[usize]) -> Result<Lazy> {
        let n = *self.at(t)?;
        let shape = self.block(&n.shape, start, shape)?;
        if shape == n.shape {
            return Ok(t);
        }
        if let (Op::Assemble { at, .. }, 1, NONE) = (n.op, n.nargs, n.buf) {
            // What was padded, without the padding.
            let s = self.handle(self.g.src(&n, 0));
            let c = &self.g.corners[at as usize][..start.len()];
            if c == start && self.at(s)?.shape == shape {
                return Ok(s);
            }
        }
        let at = self.corner(start)?;
        self.push(Op::Shrink(at), n.dtype, shape, &[t])
    }

    fn block(&self, whole: &Dims, start: &[usize], shape: &[usize]) -> Result<Dims> {
        let r = whole.rank();
        if start.len() != r || shape.len() != r {
            return Err(StatError::DimensionMismatch {
                expected: r,
                found: start.len().min(shape.len()),
            });
        }
        for i in 0..r {
            if start[i]
                .checked_add(shape[i])
                .is_none_or(|end| end > whole[i])
            {
                return bad("the block does not lie in the tensor");
            }
        }
        Dims::new(shape)
    }

    /// The elements in reverse order along `axes`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a dimension `t` does not have.
    pub fn flip(&mut self, t: Lazy, axes: &[usize]) -> Result<Lazy> {
        let n = *self.at(t)?;
        let mask = mask_of(&n.shape, axes)?;
        self.push(Op::Flip(mask), n.dtype, n.shape, &[t])
    }

    fn assemble(
        &mut self,
        dtype: DType,
        shape: Dims,
        fill: f32,
        parts: &[(Lazy, [usize; MAX_RANK])],
    ) -> Result<Lazy> {
        if let DType::Quant(_) = dtype {
            return bad(QUANT);
        }
        if let (true, Some(&first)) = (dtype.is_half(), parts.first()) {
            let mut wide = [first; 2];
            for (w, p) in wide.iter_mut().zip(parts) {
                *w = (self.widened(p.0)?, p.1);
            }
            let y = self.assemble(DType::F32, shape, fill, &wide[..parts.len().min(2)])?;
            return self.cast(y, dtype);
        }
        let at = self.g.corners.len() as u32;
        for (_, c) in parts {
            self.corner(c)?;
        }
        // The arguments go straight into the arena: there may be many.
        let t = self.push(Op::Assemble { at, fill }, dtype, shape, &[])?;
        self.g.args.extend(parts.iter().map(|p| p.0.i));
        self.g.nodes[t.i as usize].nargs = parts.len() as u32;
        Ok(t)
    }

    /// `t` placed at `start` in a tensor of the given shape, and `fill`
    /// around it.
    ///
    /// # Errors
    ///
    /// As [`shrink`](Engine::shrink), which undoes it.
    pub fn pad(&mut self, t: Lazy, start: &[usize], shape: &[usize], fill: f32) -> Result<Lazy> {
        let n = *self.at(t)?;
        let whole = Dims::new(shape)?;
        self.block(&whole, start, n.shape.as_slice())?;
        if !n.dtype.is_float() && fill != 0.0 {
            return bad("integers are padded with zeros");
        }
        let mut c = [0; MAX_RANK];
        c[..start.len()].copy_from_slice(start);
        self.assemble(n.dtype, whole, fill, &[(t, c)])
    }

    /// The tensors one after another along `axis`.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without tensors,
    /// [`StatError::DimensionMismatch`] if the other dimensions differ.
    pub fn cat(&mut self, ts: &[Lazy], axis: usize) -> Result<Lazy> {
        let n = *self.at(*ts.first().ok_or(StatError::EmptyInput)?)?;
        if axis >= n.shape.rank() {
            return bad("the tensor does not have the dimension");
        }
        let mut shape = n.shape;
        let mut end = 0usize;
        for &t in ts {
            let m = self.at(t)?;
            if m.dtype != n.dtype {
                return bad("the operands have different types");
            }
            let mut other = m.shape;
            if other.rank() == n.shape.rank() {
                other.set(axis, n.shape[axis]);
            }
            if other != n.shape {
                return Err(StatError::DimensionMismatch {
                    expected: n.shape.numel(),
                    found: m.shape.numel(),
                });
            }
            end = end
                .checked_add(m.shape[axis])
                .ok_or(StatError::InvalidParameter("tensor size overflows"))?;
        }
        shape.set(axis, end);
        let shape = Dims::new(shape.as_slice())?;
        let at = self.g.corners.len() as u32;
        let mut c = [0; MAX_RANK];
        for &t in ts {
            self.corner(&c)?;
            c[axis] += self.at(t)?.shape[axis];
        }
        let op = Op::Assemble { at, fill: 0.0 };
        if !n.dtype.is_half() {
            return self.push(op, n.dtype, shape, ts);
        }
        // Each part is widened by the next node.
        let first = self.g.nodes.len() as u32;
        for &t in ts {
            self.cast(t, DType::F32)?;
        }
        let y = self.push(op, DType::F32, shape, &[])?;
        self.g.nodes[y.i as usize].nargs = ts.len() as u32;
        self.g.args.extend(first..y.i);
        self.cast(y, n.dtype)
    }

    /// `t` with the block at `start` replaced by `src`.
    ///
    /// # Errors
    ///
    /// As [`shrink`](Engine::shrink).
    pub fn slice_scatter(&mut self, t: Lazy, src: Lazy, start: &[usize]) -> Result<Lazy> {
        let (n, s) = (*self.at(t)?, *self.at(src)?);
        if n.dtype != s.dtype {
            return bad("the operands have different types");
        }
        self.block(&n.shape, start, s.shape.as_slice())?;
        let mut c = [0; MAX_RANK];
        c[..start.len()].copy_from_slice(start);
        self.assemble(n.dtype, n.shape, 0.0, &[(t, [0; MAX_RANK]), (src, c)])
    }

    // --- Reductions ---

    pub(super) fn reduce(&mut self, max: bool, t: Lazy, mask: u8) -> Result<Lazy> {
        let n = *self.at(t)?;
        let mut shape = n.shape;
        // Dimensions of size 1 have nothing to reduce.
        let mut mask = mask;
        for i in 0..shape.rank() {
            if mask >> i & 1 == 1 {
                if shape[i] == 1 {
                    mask &= !(1 << i);
                }
                shape.set(i, 1);
            }
        }
        let dtype = if n.dtype.is_half() {
            DType::F32
        } else {
            n.dtype
        };
        if mask == 0 {
            self.cast(t, dtype)
        } else {
            self.push(Op::Reduce { max, mask }, dtype, shape, &[t])
        }
    }

    fn squeeze(&mut self, t: Lazy, mask: u8) -> Result<Lazy> {
        let s = self.at(t)?.shape;
        let mut out = Dims::empty();
        for i in 0..s.rank() {
            if mask >> i & 1 == 0 {
                out.push(s[i]);
            }
        }
        self.reshape(t, out.as_slice())
    }

    /// The sum over `axes`, which disappear, or over everything if there
    /// are none. Floats are added in `f64`, in an order that does not
    /// depend on the threads.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a dimension `t` does not have.
    pub fn sum(&mut self, t: Lazy, axes: &[usize]) -> Result<Lazy> {
        let mask = mask_of(&self.at(t)?.shape, axes)?;
        let r = self.reduce(false, t, mask)?;
        self.squeeze(r, mask)
    }

    /// The largest element over `axes`, as [`sum`](Engine::sum). A NaN
    /// wins; no elements give −∞.
    ///
    /// # Errors
    ///
    /// As [`sum`](Engine::sum).
    pub fn max(&mut self, t: Lazy, axes: &[usize]) -> Result<Lazy> {
        let mask = mask_of(&self.at(t)?.shape, axes)?;
        let r = self.reduce(true, t, mask)?;
        self.squeeze(r, mask)
    }

    /// The mean over `axes`, as [`sum`](Engine::sum).
    ///
    /// # Errors
    ///
    /// As [`sum`](Engine::sum), and if `t` holds integers.
    #[allow(clippy::cast_precision_loss)]
    pub fn mean(&mut self, t: Lazy, axes: &[usize]) -> Result<Lazy> {
        let s = self.at(t)?.shape;
        let mask = mask_of(&s, axes)?;
        let count: usize = (0..s.rank())
            .filter(|i| mask >> i & 1 == 1)
            .map(|i| s[i])
            .product();
        let r = self.sum(t, axes)?;
        let c = self.scalar(count as f32)?;
        self.div(r, c)
    }

    // --- Products and indexing ---

    /// The matrix product, over broadcast leading dimensions. A vector is
    /// a row on the left and a column on the right.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if the shapes do not fit,
    /// [`StatError::InvalidParameter`] for integers or scalars.
    pub fn matmul(&mut self, a: Lazy, b: Lazy) -> Result<Lazy> {
        let (na, nb) = (*self.at(a)?, *self.at(b)?);
        let dtype = self.promoted(&[a, b])?;
        if !dtype.is_float() {
            return bad("the operation takes floats");
        }
        let (ra, rb) = (na.shape.rank(), nb.shape.rank());
        if ra == 0 || rb == 0 {
            return bad("a product needs a dimension to sum over");
        }
        let (mut a, mut b) = (a, b);
        if ra == 1 {
            a = self.reshape(a, &[1, na.shape[0]])?;
        }
        if rb == 1 {
            b = self.reshape(b, &[nb.shape[0], 1])?;
        }
        let (sa, sb) = (self.at(a)?.shape, self.at(b)?.shape);
        let (qa, qb) = (sa.rank() - 2, sb.rank() - 2);
        let (m, k, n) = (sa[qa], sa[qa + 1], sb[qb + 1]);
        if sb[qb] != k {
            return Err(StatError::DimensionMismatch {
                expected: k,
                found: sb[qb],
            });
        }
        let q = qa.max(qb);
        let mut full = [1usize; MAX_RANK];
        for s in [&sa, &sb] {
            let l = s.rank() - 2;
            for (o, &d) in full[q - l..q].iter_mut().zip(s.as_slice()) {
                if *o == 1 {
                    *o = d;
                } else if d != 1 && d != *o {
                    return Err(StatError::DimensionMismatch {
                        expected: *o,
                        found: d,
                    });
                }
            }
        }
        if qa > 0 && qb == 0 && ra > 2 && rb == 2 {
            // One product of a taller matrix, and so is each gradient.
            let rows = Dims::new(&full[..q])?.numel() * m;
            let a = self.reshape(a, &[rows, k])?;
            let y = self.push(Op::MatMul, dtype, Dims::new(&[rows, n])?, &[a, b])?;
            (full[q], full[q + 1]) = (m, n);
            return self.reshape(y, &full[..q + 2]);
        }
        (full[q], full[q + 1]) = (m, k);
        let shape_a = Dims::new(&full[..q + 2])?;
        (full[q], full[q + 1]) = (k, n);
        let shape_b = Dims::new(&full[..q + 2])?;
        (full[q], full[q + 1]) = (m, n);
        let shape = Dims::new(&full[..q + 2])?;
        let (a, b) = (self.stretch(a, shape_a)?, self.stretch(b, shape_b)?);
        let out = self.push(Op::MatMul, dtype, shape, &[a, b])?;
        let drop = u8::from(ra == 1) << q | u8::from(rb == 1) << (q + 1);
        if drop == 0 {
            Ok(out)
        } else {
            self.squeeze(out, drop)
        }
    }

    /// `t · wᵀ`, as a linear layer multiplies by its weights `w`,
    /// `[out, in]`. Weights of [`DType::Quant`] are not decoded: each block
    /// of a row of `t` is rounded to 8-bit integers, as llama.cpp and mimir
    /// do, and results equal mimir's to the bit. They have no gradient.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if the shapes do not fit,
    /// [`StatError::InvalidParameter`] unless both hold floats or `w` is
    /// quantized.
    pub fn matmul_t(&mut self, t: Lazy, w: Lazy) -> Result<Lazy> {
        self.by_weights(t, w, false)
    }

    /// [`matmul_t`](Engine::matmul_t), with quantized weights by the exact
    /// values that they stand for, and without a gradient for `w`. A matrix
    /// of halves in memory is not widened as a whole.
    pub(crate) fn matmul_exact(&mut self, t: Lazy, mut w: Lazy) -> Result<Lazy> {
        let n = *self.at(w)?;
        if matches!(n.op, Op::Elem(EOp::Widen)) {
            let i = self.g.real(self.g.src(&n, 0));
            let from = &self.g.nodes[i as usize];
            if from.dtype.is_half() && from.buf != NONE && from.shape == n.shape {
                w = self.handle(i);
            }
        }
        self.by_weights(t, w, true)
    }

    fn by_weights(&mut self, t: Lazy, w: Lazy, exact: bool) -> Result<Lazy> {
        let (n, m) = (*self.at(t)?, *self.at(w)?);
        let rows = exact && m.dtype.is_half() && m.buf != NONE && m.shape.rank() == 2;
        if !(rows || matches!(m.dtype, DType::Quant(_))) {
            let w = self.transpose(w)?;
            return self.matmul(t, w);
        }
        if !n.dtype.is_float() {
            return bad("the operation takes floats");
        }
        let r = n.shape.rank();
        if r == 0 || m.shape.rank() != 2 {
            return bad("quantized weights are a matrix");
        }
        if n.shape[r - 1] != m.shape[1] {
            return Err(StatError::DimensionMismatch {
                expected: m.shape[1],
                found: n.shape[r - 1],
            });
        }
        let mut s = n.shape;
        s.set(r - 1, m.shape[0]);
        let s = Dims::new(s.as_slice())?;
        self.push(Op::QMatMul(exact), n.dtype, s, &[t, w])
    }

    fn check_index(&self, whole: &Dims, idx: Lazy, axis: usize) -> Result<Dims> {
        let i = self.at(idx)?;
        if i.dtype != DType::I32 {
            return bad("indices must be integers");
        }
        if axis >= whole.rank() {
            return bad("the tensor does not have the dimension");
        }
        if i.shape.rank() != whole.rank() {
            return Err(StatError::DimensionMismatch {
                expected: whole.rank(),
                found: i.shape.rank(),
            });
        }
        for d in 0..whole.rank() {
            if d != axis && i.shape[d] > whole[d] {
                return Err(StatError::DimensionMismatch {
                    expected: whole[d],
                    found: i.shape[d],
                });
            }
        }
        Ok(i.shape)
    }

    /// Element `[i, j, …]` of the result is `t[i, …, idx[i, j, …], …]`,
    /// with the index along `axis`, like `torch.gather`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] or
    /// [`StatError::InvalidParameter`] if the indices do not fit; an index
    /// out of range is an error of [`realize`](Engine::realize).
    pub fn gather(&mut self, t: Lazy, axis: usize, idx: Lazy) -> Result<Lazy> {
        let n = *self.at(t)?;
        let shape = self.check_index(&n.shape, idx, axis)?;
        let dtype = match n.dtype {
            DType::Quant(_) => DType::F32,
            d => d,
        };
        self.push(Op::Gather(axis as u8), dtype, shape, &[t, idx])
    }

    /// `t` with each element of `src` added where `idx` says, like
    /// `torch.scatter_add`; the reverse of [`gather`](Engine::gather).
    ///
    /// # Errors
    ///
    /// As [`gather`](Engine::gather).
    pub fn scatter_add(&mut self, t: Lazy, axis: usize, idx: Lazy, src: Lazy) -> Result<Lazy> {
        let (n, s) = (*self.at(t)?, *self.at(src)?);
        let shape = self.check_index(&n.shape, idx, axis)?;
        if s.dtype != n.dtype {
            return bad("the operands have different types");
        }
        if s.shape != shape {
            return Err(StatError::DimensionMismatch {
                expected: shape.numel(),
                found: s.shape.numel(),
            });
        }
        self.push(Op::ScatterAdd(axis as u8), n.dtype, n.shape, &[t, idx, src])
    }

    /// `t` with each element of `src` written where `idx` says, like
    /// `torch.scatter`. Of several for one place the last along `axis`
    /// stays; each gets the gradient of the place.
    ///
    /// # Errors
    ///
    /// As [`gather`](Engine::gather).
    pub fn scatter(&mut self, t: Lazy, axis: usize, idx: Lazy, src: Lazy) -> Result<Lazy> {
        let (n, s) = (*self.at(t)?, *self.at(src)?);
        let shape = self.check_index(&n.shape, idx, axis)?;
        if s.dtype != n.dtype {
            return bad("the operands have different types");
        }
        if s.shape != shape {
            return Err(StatError::DimensionMismatch {
                expected: shape.numel(),
                found: s.shape.numel(),
            });
        }
        self.push(Op::Scatter(axis as u8), n.dtype, n.shape, &[t, idx, src])
    }

    // --- Composites, defined as mimir defines them ---

    /// `a − b`.
    ///
    /// # Errors
    ///
    /// As [`add`](Engine::add).
    pub fn sub(&mut self, a: Lazy, b: Lazy) -> Result<Lazy> {
        let b = self.neg(b)?;
        self.add(a, b)
    }

    /// `a / b`, computed as `a · (1/b)`.
    ///
    /// # Errors
    ///
    /// As [`mul`](Engine::mul), and for integers.
    pub fn div(&mut self, a: Lazy, b: Lazy) -> Result<Lazy> {
        let dtype = self.promoted(&[a, b])?;
        let (a, b) = (self.widened(a)?, self.widened(b)?);
        let b = self.recip(b)?;
        let q = self.mul(a, b)?;
        self.cast(q, dtype)
    }

    /// `e^t`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn exp(&mut self, t: Lazy) -> Result<Lazy> {
        self.through(t, |e, t| {
            let x = e.mul_scalar(t, LOG2_E)?;
            e.exp2(x)
        })
    }

    /// The natural logarithm.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn ln(&mut self, t: Lazy) -> Result<Lazy> {
        self.through(t, |e, t| {
            let x = e.log2(t)?;
            e.mul_scalar(x, LN_2)
        })
    }

    /// The cosine.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn cos(&mut self, t: Lazy) -> Result<Lazy> {
        self.through(t, |e, t| {
            let x = e.add_scalar(t, std::f32::consts::FRAC_PI_2)?;
            e.sin(x)
        })
    }

    /// The absolute value.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a stale handle.
    pub fn abs(&mut self, t: Lazy) -> Result<Lazy> {
        let n = self.neg(t)?;
        self.maximum(t, n)
    }

    /// The smaller of each pair; a NaN wins.
    ///
    /// # Errors
    ///
    /// As [`add`](Engine::add).
    pub fn minimum(&mut self, a: Lazy, b: Lazy) -> Result<Lazy> {
        let (a, b) = (self.neg(a)?, self.neg(b)?);
        let m = self.maximum(a, b)?;
        self.neg(m)
    }

    fn act(&mut self, a: Act, x: Lazy) -> Result<Lazy> {
        if !self.at(x)?.dtype.is_float() {
            return bad("the operation takes floats");
        }
        self.through(x, |e, x| e.act_of(a, x))
    }

    fn act_of(&mut self, a: Act, x: Lazy) -> Result<Lazy> {
        let y = match a {
            Act::Relu => self.with(x, EOp::Max, 0.0)?,
            Act::Sigmoid => self.sigmoid_of(x)?,
            Act::Tanh => self.tanh_of(x)?,
            Act::Gelu => {
                let th = self.gelu_tanh(x)?;
                let h = self.mul_scalar(x, 0.5)?;
                let o = self.add_scalar(th, 1.0)?;
                self.mul(h, o)?
            }
            Act::Silu => {
                let s = self.sigmoid_of(x)?;
                self.mul(x, s)?
            }
        };
        let n = *self.at(y)?;
        self.push(Op::Act(a), n.dtype, n.shape, &[y, x])
    }

    /// `max(t, 0)`, whose derivative at 0 is 0.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn relu(&mut self, t: Lazy) -> Result<Lazy> {
        self.act(Act::Relu, t)
    }

    /// `1 / (1 + e^−t)`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn sigmoid(&mut self, t: Lazy) -> Result<Lazy> {
        self.act(Act::Sigmoid, t)
    }

    /// The hyperbolic tangent.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn tanh(&mut self, t: Lazy) -> Result<Lazy> {
        self.act(Act::Tanh, t)
    }

    /// The Gaussian error linear unit, by its tanh approximation.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn gelu(&mut self, t: Lazy) -> Result<Lazy> {
        self.act(Act::Gelu, t)
    }

    /// `t · sigmoid(t)`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats.
    pub fn silu(&mut self, t: Lazy) -> Result<Lazy> {
        self.act(Act::Silu, t)
    }

    fn sigmoid_of(&mut self, x: Lazy) -> Result<Lazy> {
        let e = self.mul_scalar(x, -LOG2_E)?;
        let e = self.exp2(e)?;
        let d = self.add_scalar(e, 1.0)?;
        self.recip(d)
    }

    fn tanh_of(&mut self, x: Lazy) -> Result<Lazy> {
        let x2 = self.mul_scalar(x, 2.0)?;
        let s = self.sigmoid_of(x2)?;
        let s2 = self.mul_scalar(s, 2.0)?;
        self.add_scalar(s2, -1.0)
    }

    /// `tanh(c·(x + a·x³))`.
    fn gelu_tanh(&mut self, x: Lazy) -> Result<Lazy> {
        let mut p = self.mul_scalar(x, GELU_A)?;
        p = self.mul(p, x)?;
        p = self.mul(p, x)?;
        let p = self.add(x, p)?;
        let p = self.mul_scalar(p, GELU_C)?;
        self.tanh_of(p)
    }

    /// `1 − t`.
    pub(super) fn one_minus(&mut self, t: Lazy) -> Result<Lazy> {
        let n = self.neg(t)?;
        self.add_scalar(n, 1.0)
    }

    /// The derivative of [`gelu`](Engine::gelu).
    pub(super) fn gelu_slope(&mut self, x: Lazy) -> Result<Lazy> {
        // (1 + th)/2 + x/2 · (1 − th²) · c·(1 + 3a·x²)
        let th = self.gelu_tanh(x)?;
        let q = self.mul_scalar(x, GELU_3A)?;
        let q = self.mul(q, x)?;
        let q = self.add_scalar(q, 1.0)?;
        let q = self.mul_scalar(q, GELU_C)?;
        let l = self.add_scalar(th, 1.0)?;
        let l = self.mul_scalar(l, 0.5)?;
        let t2 = self.mul(th, th)?;
        let t2 = self.one_minus(t2)?;
        let h = self.mul_scalar(x, 0.5)?;
        let r = self.mul(h, t2)?;
        let r = self.mul(r, q)?;
        self.add(l, r)
    }

    /// The derivative of an activation at `x`, where it is `y`.
    fn slope(&mut self, a: Act, x: Lazy, y: Lazy) -> Result<Lazy> {
        match a {
            Act::Relu => {
                let z = self.scalar(0.0)?;
                self.less(z, y)
            }
            Act::Sigmoid => {
                let s = self.sigmoid_of(x)?;
                let o = self.one_minus(s)?;
                self.mul(s, o)
            }
            Act::Tanh => {
                let t = self.tanh_of(x)?;
                let t2 = self.mul(t, t)?;
                self.one_minus(t2)
            }
            Act::Gelu => self.gelu_slope(x),
            Act::Silu => {
                // s·(1 + x·(1 − s))
                let s = self.sigmoid_of(x)?;
                let o = self.one_minus(s)?;
                let o = self.mul(x, o)?;
                let o = self.add_scalar(o, 1.0)?;
                self.mul(s, o)
            }
        }
    }

    /// `t` less its largest element along `axis`, through which no
    /// gradient flows: a softmax does not depend on it.
    fn shifted(&mut self, t: Lazy, axis: usize) -> Result<(Lazy, u8)> {
        let mask = mask_of(&self.at(t)?.shape, &[axis])?;
        let t = self.wide(t)?;
        let d = self.detach(t)?;
        let m = self.reduce(true, d, mask)?;
        Ok((self.sub(t, m)?, mask))
    }

    /// `e^t` scaled to sum to 1 along `axis`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats and has the
    /// dimension.
    pub fn softmax(&mut self, t: Lazy, axis: usize) -> Result<Lazy> {
        let (z, mask) = self.shifted(t, axis)?;
        let e = self.exp(z)?;
        let s = self.reduce(false, e, mask)?;
        self.div(e, s)
    }

    /// The logarithm of the [`softmax`](Engine::softmax), computed stably.
    ///
    /// # Errors
    ///
    /// As [`softmax`](Engine::softmax).
    pub fn log_softmax(&mut self, t: Lazy, axis: usize) -> Result<Lazy> {
        let (z, mask) = self.shifted(t, axis)?;
        let e = self.exp(z)?;
        let s = self.reduce(false, e, mask)?;
        let l = self.ln(s)?;
        self.sub(z, l)
    }

    /// The mean cross-entropy of `logits`, `[n, classes, …]`, against the
    /// integer classes `target`, `[n, …]`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if the shapes do not fit.
    pub fn cross_entropy(&mut self, logits: Lazy, target: Lazy) -> Result<Lazy> {
        let (l, t) = (self.at(logits)?.shape, self.at(target)?.shape);
        if l.rank() < 2 || t.rank() + 1 != l.rank() {
            return Err(StatError::DimensionMismatch {
                expected: l.rank().saturating_sub(1),
                found: t.rank(),
            });
        }
        let mut want = l;
        want.set(1, 1);
        if want.numel() != t.numel() {
            return Err(StatError::DimensionMismatch {
                expected: want.numel(),
                found: t.numel(),
            });
        }
        let lp = self.log_softmax(logits, 1)?;
        let idx = self.reshape(target, want.as_slice())?;
        let p = self.gather(lp, 1, idx)?;
        let m = self.mean(p, &[])?;
        self.neg(m)
    }

    // --- Derivatives ---

    /// The gradients of the one-element `loss` with respect to `params`,
    /// as lazy tensors of their shapes. They can be differentiated again.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `loss` is one float.
    pub fn grad(&mut self, loss: Lazy, params: &[Lazy]) -> Result<Vec<Lazy>> {
        let mut out = Vec::with_capacity(params.len());
        self.grad_into(loss, params, &mut out)?;
        Ok(out)
    }

    /// [`grad`](Engine::grad) into `out`, whose memory it reuses.
    ///
    /// # Errors
    ///
    /// As [`grad`](Engine::grad).
    pub fn grad_into(&mut self, loss: Lazy, params: &[Lazy], out: &mut Vec<Lazy>) -> Result<()> {
        out.clear();
        let l = *self.at(loss)?;
        if l.shape.numel() != 1 || !l.dtype.is_float() {
            return bad("the gradient is of one float");
        }
        for &p in params {
            if !self.at(p)?.dtype.is_float() {
                return bad("the gradient is with respect to floats");
            }
        }
        let n = loss.i as usize + 1;
        let (mut adj, mut needs) = (
            std::mem::take(&mut self.adj),
            std::mem::take(&mut self.needs),
        );
        adj.clear();
        adj.resize(n, NONE);
        needs.clear();
        needs.resize(n, false);
        for p in params {
            if let Some(x) = needs.get_mut(p.i as usize) {
                *x = true;
            }
        }
        let r = self.sweep(loss, &mut adj, &mut needs);
        let r = r.and_then(|()| {
            for &p in params {
                let g = match adj.get(p.i as usize) {
                    Some(&g) if g != NONE => self.handle(g),
                    _ => {
                        let s = self.at(p)?.shape;
                        self.full(0.0, s.as_slice())?
                    }
                };
                out.push(g);
            }
            Ok(())
        });
        self.adj = adj;
        self.needs = needs;
        r
    }

    fn sweep(&mut self, loss: Lazy, adj: &mut [u32], needs: &mut [bool]) -> Result<()> {
        for (i, n) in self.g.nodes[..needs.len()].iter().enumerate() {
            if needs[i] || n.op == Op::Detach || !n.dtype.is_float() {
                continue;
            }
            // An activation is a function of its input, the second source.
            let first = usize::from(matches!(n.op, Op::Act(_) | Op::Rule(_)));
            needs[i] = (first..n.nargs as usize).any(|k| needs[self.g.src(n, k) as usize]);
        }
        let shape = self.at(loss)?.shape;
        adj[loss.i as usize] = self.push(Op::Const(1.0), DType::F32, shape, &[])?.i;
        for i in (0..needs.len()).rev() {
            if needs[i] && adj[i] != NONE {
                self.back(i as u32, adj, needs)?;
            }
        }
        Ok(())
    }

    /// Adds the gradients that node `i` passes to its sources.
    #[allow(clippy::too_many_lines)]
    fn back(&mut self, i: u32, adj: &mut [u32], needs: &[bool]) -> Result<()> {
        let n = self.g.nodes[i as usize];
        let (y, g) = (self.handle(i), self.handle(adj[i as usize]));
        if n.nargs == 0 {
            return Ok(());
        }
        let need = |e: &Self, k: usize| needs[e.g.src(&n, k) as usize];
        let a = self.handle(self.g.src(&n, 0));
        let sa = self.at(a)?.shape;
        let b = if n.nargs > 1 {
            self.handle(self.g.src(&n, 1))
        } else {
            a
        };
        let mut to = |e: &mut Self, t: Lazy, d: Lazy| -> Result<()> {
            let s = &mut adj[t.i as usize];
            *s = if *s == NONE {
                d.i
            } else {
                e.add(e.handle(*s), d)?.i
            };
            Ok(())
        };
        match n.op {
            Op::Elem(op) => match op {
                EOp::Neg => {
                    let d = self.neg(g)?;
                    to(self, a, d)?;
                }
                EOp::Exp2 => {
                    let d = self.mul(g, y)?;
                    let d = self.mul_scalar(d, LN_2)?;
                    to(self, a, d)?;
                }
                EOp::Log2 => {
                    let d = self.mul_scalar(a, LN_2)?;
                    let d = self.div(g, d)?;
                    to(self, a, d)?;
                }
                EOp::Sin => {
                    let c = self.cos(a)?;
                    let d = self.mul(g, c)?;
                    to(self, a, d)?;
                }
                EOp::Sqrt => {
                    let d = self.mul_scalar(y, 2.0)?;
                    let d = self.div(g, d)?;
                    to(self, a, d)?;
                }
                EOp::Log1p
                | EOp::Expm1
                | EOp::Erf
                | EOp::ErfInv
                | EOp::Lgamma
                | EOp::Digamma
                | EOp::Trigamma => {
                    let d = self.special_slope(op, a, y)?;
                    let d = self.mul(g, d)?;
                    to(self, a, d)?;
                }
                EOp::Recip => {
                    let d = self.mul(g, y)?;
                    let d = self.mul(d, y)?;
                    let d = self.neg(d)?;
                    to(self, a, d)?;
                }
                EOp::Add => {
                    for (k, t) in [a, b].into_iter().enumerate() {
                        if need(self, k) {
                            to(self, t, g)?;
                        }
                    }
                }
                EOp::Mul => {
                    for (k, (t, u)) in [(a, b), (b, a)].into_iter().enumerate() {
                        if need(self, k) {
                            let d = self.mul(g, u)?;
                            to(self, t, d)?;
                        }
                    }
                }
                EOp::Max => {
                    // Ties share the gradient evenly.
                    for (k, (t, u)) in [(a, b), (b, a)].into_iter().enumerate() {
                        if need(self, k) {
                            let e = self.equal(a, b)?;
                            let e = self.mul_scalar(e, -0.5)?;
                            let l = self.less(t, u)?;
                            let w = self.one_minus(l)?;
                            let w = self.add(w, e)?;
                            let d = self.mul(g, w)?;
                            to(self, t, d)?;
                        }
                    }
                }
                EOp::Mod => {
                    if need(self, 0) {
                        to(self, a, g)?;
                    }
                    if need(self, 1) {
                        let q = self.sub(a, y)?;
                        let q = self.div(q, b)?;
                        let d = self.mul(g, q)?;
                        let d = self.neg(d)?;
                        to(self, b, d)?;
                    }
                }
                EOp::Where | EOp::WhereI => {
                    let c = self.handle(self.g.src(&n, 2));
                    let z = self.scalar(0.0)?;
                    if need(self, 1) {
                        let d = self.select(a, g, z)?;
                        to(self, b, d)?;
                    }
                    if need(self, 2) {
                        let d = self.select(a, z, g)?;
                        to(self, c, d)?;
                    }
                }
                EOp::Widen => {
                    let t = self.at(a)?.dtype;
                    let d = self.cast(g, t)?;
                    to(self, a, d)?;
                }
                EOp::RoundB | EOp::RoundH => {
                    let d = self.widened(g)?;
                    to(self, a, d)?;
                }
                EOp::Exp
                | EOp::Ln
                | EOp::Tanh
                | EOp::Sigmoid
                | EOp::Silu
                | EOp::GeluTanh
                | EOp::Gelu
                | EOp::FastErf => {
                    let d = self.fast_slope(op, a, y)?;
                    let d = self.mul(g, d)?;
                    to(self, a, d)?;
                }
                EOp::Pow => {
                    if need(self, 0) {
                        // y·xʸ⁻¹
                        let e = self.add_scalar(b, -1.0)?;
                        let p = self.pow(a, e)?;
                        let d = self.mul(b, p)?;
                        let d = self.mul(g, d)?;
                        to(self, a, d)?;
                    }
                    if need(self, 1) {
                        let l = self.fast(EOp::Ln, a)?;
                        let d = self.mul(y, l)?;
                        let d = self.mul(g, d)?;
                        to(self, b, d)?;
                    }
                }
                // Comparisons and integers have no derivative.
                _ => {}
            },
            Op::Reshape => {
                let d = self.reshape(g, sa.as_slice())?;
                to(self, a, d)?;
            }
            Op::Expand => {
                let mut mask = 0;
                for d in 0..sa.rank() {
                    mask |= u8::from(sa[d] != n.shape[d]) << d;
                }
                let d = self.reduce(false, g, mask)?;
                to(self, a, d)?;
            }
            Op::Permute(p) => {
                let mut inv = [0; MAX_RANK];
                for (i, &p) in p.iter().enumerate().take(sa.rank()) {
                    inv[usize::from(p)] = i;
                }
                let d = self.permute(g, &inv[..sa.rank()])?;
                to(self, a, d)?;
            }
            Op::Shrink(at) => {
                let c = self.g.corners[at as usize];
                let d = self.pad(g, &c[..sa.rank()], sa.as_slice(), 0.0)?;
                to(self, a, d)?;
            }
            Op::Flip(mask) => {
                let t = self.at(g)?.dtype;
                let d = self.push(Op::Flip(mask), t, n.shape, &[g])?;
                to(self, a, d)?;
            }
            Op::Reduce { max: false, .. } => {
                let d = self.expand(g, sa.as_slice())?;
                to(self, a, d)?;
            }
            Op::Reduce { max: true, mask } => {
                // Tied elements share the gradient evenly.
                let hit = self.equal(a, y)?;
                let c = self.reduce(false, hit, mask)?;
                let d = self.div(g, c)?;
                let d = self.mul(hit, d)?;
                to(self, a, d)?;
            }
            Op::MatMul => {
                if need(self, 0) {
                    let bt = self.transpose(b)?;
                    let d = self.matmul(g, bt)?;
                    to(self, a, d)?;
                }
                if need(self, 1) {
                    let at = self.transpose(a)?;
                    let d = self.matmul(at, g)?;
                    to(self, b, d)?;
                }
            }
            Op::QMatMul(_) => {
                let w = self.cast(b, DType::F32)?;
                let d = self.matmul(g, w)?;
                to(self, a, d)?;
            }
            Op::Assemble { at, .. } => {
                let r = n.shape.rank();
                for k in 0..n.nargs as usize {
                    if !need(self, k) {
                        continue;
                    }
                    let t = self.handle(self.g.src(&n, k));
                    let (s, c) = (self.at(t)?.shape, self.g.corners[at as usize + k]);
                    let mut d = g;
                    // Where a later part covers this one, no gradient.
                    for q in k + 1..n.nargs as usize {
                        let u = self.handle(self.g.src(&n, q));
                        let (su, cu) = (self.at(u)?.shape, self.g.corners[at as usize + q]);
                        if (0..r).all(|d| c[d] < cu[d] + su[d] && cu[d] < c[d] + s[d]) {
                            let z = self.full(0.0, su.as_slice())?;
                            d = self.slice_scatter(d, z, &cu[..r])?;
                        }
                    }
                    let d = self.shrink(d, &c[..r], s.as_slice())?;
                    to(self, t, d)?;
                }
            }
            Op::Gather(axis) => {
                let z = self.full(0.0, sa.as_slice())?;
                let d = self.scatter_add(z, usize::from(axis), b, g)?;
                to(self, a, d)?;
            }
            Op::ScatterAdd(axis) => {
                if need(self, 0) {
                    to(self, a, g)?;
                }
                if need(self, 2) {
                    let c = self.handle(self.g.src(&n, 2));
                    let d = self.gather(g, usize::from(axis), b)?;
                    to(self, c, d)?;
                }
            }
            Op::Scatter(axis) => {
                let c = self.handle(self.g.src(&n, 2));
                if need(self, 0) {
                    let s = self.at(b)?.shape;
                    let z = self.full(0.0, s.as_slice())?;
                    let d = self.scatter(g, usize::from(axis), b, z)?;
                    to(self, a, d)?;
                }
                if need(self, 2) {
                    let d = self.gather(g, usize::from(axis), b)?;
                    to(self, c, d)?;
                }
            }
            Op::Take(axis) => {
                let d = self.take_back(a, usize::from(axis), b, g)?;
                to(self, a, d)?;
            }
            Op::Put(axis) => {
                let (axis, c) = (usize::from(axis), self.handle(self.g.src(&n, 2)));
                let s = self.at(c)?.shape;
                if need(self, 0) {
                    let z = self.full(0.0, s.as_slice())?;
                    let z = self.cast(z, self.at(g)?.dtype)?;
                    let d = self.put(g, axis, b, z)?;
                    to(self, a, d)?;
                }
                if need(self, 2) {
                    let d = self.take(g, axis, b)?;
                    to(self, c, d)?;
                }
            }
            Op::Whole { .. } | Op::Rule(_) => {
                let mut src = [a; 8];
                let mut want = [false; 8];
                let k = (n.nargs as usize).min(8);
                for i in 0..k {
                    src[i] = self.handle(self.g.src(&n, i));
                    want[i] = need(self, i);
                }
                let d = match n.op {
                    Op::Whole { op, .. } => self.whole_back(op, y, g, &src[..k], want)?,
                    Op::Rule(r) => self.rule_back(r, y, g, &src[..k], want)?,
                    _ => [None; 4],
                };
                for (t, d) in d.into_iter().flatten() {
                    to(self, t, d)?;
                }
            }
            Op::Slide { kind, at, .. } => {
                let want = [need(self, 0), n.nargs > 1 && need(self, 1)];
                let d = self.slide_back(kind, at, g, [a, b], want)?;
                for (t, d) in [a, b].into_iter().zip(d) {
                    if let Some(d) = d {
                        to(self, t, d)?;
                    }
                }
            }
            Op::Act(act) => {
                let s = self.slope(act, b, y)?;
                let d = self.mul(g, s)?;
                to(self, b, d)?;
            }
            Op::Place(at) => {
                let d = self.placed(g, self.g.places[at as usize])?;
                to(self, a, d)?;
            }
            Op::Leaf | Op::Const(_) | Op::Rand { .. } | Op::Detach | Op::Decode => {}
        }
        Ok(())
    }

    // --- Running ---

    /// Writes `value` over the memory of the realized tensor `t` at the
    /// next [`realize`](Engine::realize), after everything in it has read
    /// the old value. Where nothing else reads it, the new value is
    /// computed in place.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if the shapes differ,
    /// [`StatError::InvalidParameter`] if `t` has no memory or gets a
    /// second value.
    pub fn assign(&mut self, t: Lazy, value: Lazy) -> Result<()> {
        let (n, v) = (*self.at(t)?, *self.at(value)?);
        if n.shape != v.shape {
            return Err(StatError::DimensionMismatch {
                expected: n.shape.numel(),
                found: v.shape.numel(),
            });
        }
        if n.dtype != v.dtype {
            return bad("the operands have different types");
        }
        if n.buf == NONE {
            return bad("the tensor has no memory yet: realize it first");
        }
        if self.assigns.iter().any(|a| a.0 == t.i) {
            return bad("the tensor is already assigned a value");
        }
        self.own(t)?;
        self.assigns.push((t.i, value.i));
        Ok(())
    }

    /// Computes `targets` and every [`assign`](Engine::assign) since the
    /// last call. Tensors already realized are not computed again.
    ///
    /// If it fails, no tensor has changed and the assigns are dropped.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a stale handle, a value computed
    /// from memory written over since, an index out of range, an integer
    /// division by zero, or past the memory limit.
    pub fn realize(&mut self, targets: &[Lazy]) -> Result<()> {
        let mut r = Ok(());
        for &t in targets {
            r = r.and(self.at(t).map(|_| ()));
        }
        let r = r.and_then(|()| {
            self.plans.realize(
                &mut self.g,
                &mut self.pool,
                &self.backend,
                targets,
                &self.assigns,
                false,
            )
        });
        self.assigns.clear();
        r
    }
}

const GELU_A: f32 = 0.044_715;
const GELU_C: f32 = 0.797_884_6;
const GELU_3A: f32 = 0.134_145;

/// The elements of `dtype`, a type of floats, nearest to those of `v`.
pub(super) fn pack(dtype: DType, out: &mut [f32], v: &[f32]) {
    struct Pack<'a, H>(&'a mut [f32], &'a [f32], std::marker::PhantomData<H>);
    impl<H: Half> Job for Pack<'_, H> {
        type Out = ();
        #[inline(always)]
        fn run(self) {
            half::pack::<H>(self.0, self.1);
        }
    }
    match dtype {
        DType::BF16 => simd(Pack::<Brain>(out, v, std::marker::PhantomData)),
        DType::F16 => simd(Pack::<Ieee>(out, v, std::marker::PhantomData)),
        _ => out.copy_from_slice(v),
    }
}

/// The values of elements of `dtype`, a type of floats.
pub(super) fn unpack(dtype: DType, v: &[f32], out: &mut [f32]) {
    struct Unpack<'a, H>(&'a [f32], &'a mut [f32], std::marker::PhantomData<H>);
    impl<H: Half> Job for Unpack<'_, H> {
        type Out = ();
        #[inline(always)]
        fn run(self) {
            half::unpack::<H>(self.0, 0, self.1);
        }
    }
    match dtype {
        DType::BF16 => simd(Unpack::<Brain>(v, out, std::marker::PhantomData)),
        DType::F16 => simd(Unpack::<Ieee>(v, out, std::marker::PhantomData)),
        _ => out.copy_from_slice(v),
    }
}

pub(super) fn mask_of(shape: &Dims, axes: &[usize]) -> Result<u8> {
    let r = shape.rank();
    if axes.is_empty() {
        return Ok(((1u32 << r) - 1) as u8);
    }
    let mut mask = 0u8;
    for &a in axes {
        if a >= r || mask >> a & 1 == 1 {
            return bad("the tensor does not have the dimension, or it is repeated");
        }
        mask |= 1 << a;
    }
    Ok(mask)
}

macro_rules! ops {
    ($kind:ident: $($(#[$doc:meta])* $name:ident($($arg:ident),*) = $op:ident;)*) => {
        impl Engine {
            $($(#[$doc])*
            ///
            /// # Errors
            ///
            /// [`StatError::InvalidParameter`] if a handle is stale or the
            /// types do not fit, and [`StatError::DimensionMismatch`] if
            /// the shapes do not broadcast.
            pub fn $name(&mut self, $($arg: Lazy),*) -> Result<Lazy> {
                self.$kind(EOp::$op, $($arg),*)
            })*
        }
    };
}

ops! { unary:
    /// `−t`.
    neg(t) = Neg;
    /// `2^t`.
    exp2(t) = Exp2;
    /// The logarithm to base 2.
    log2(t) = Log2;
    /// The sine.
    sin(t) = Sin;
    /// The square root.
    sqrt(t) = Sqrt;
    /// `1/t`.
    recip(t) = Recip;
    /// `ln(1 + t)`, exact for small `t` too.
    log1p(t) = Log1p;
    /// `e^t − 1`, exact for small `t` too.
    expm1(t) = Expm1;
    /// The error function.
    erf(t) = Erf;
    /// The inverse of the error function: ±∞ at ±1 and NaN past them.
    erf_inv(t) = ErfInv;
    /// `ln |Γ(t)|`: +∞ at zero and the negative integers.
    lgamma(t) = Lgamma;
    /// The derivative of `ln Γ(t)`: −∞ at 0 and NaN at the negative
    /// integers. Its second derivative is not implemented.
    digamma(t) = Digamma;
}

ops! { binary:
    /// `a + b`, broadcasting.
    add(a, b) = Add;
    /// `a · b`, elementwise and broadcasting.
    mul(a, b) = Mul;
    /// The larger of each pair; a NaN wins.
    maximum(a, b) = Max;
    /// 1 where `a < b` and 0 elsewhere.
    less(a, b) = Lt;
    /// 1 where `a = b` and 0 elsewhere.
    equal(a, b) = Eq;
    /// The remainder of `a / b` with the sign of `a`. An integer division
    /// by zero is an error of [`realize`](Engine::realize).
    fmod(a, b) = Mod;
}

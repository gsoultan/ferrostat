//! Tensors over a mesh of devices.

use super::backend::{Back, Buf, Cpu};
use super::gpu::Device;
use super::graph::{bad, pack, unpack, DType, Engine, Graph, Lazy, Op, NONE};
use super::half::words;
use super::layout::{Cut, Layout, Lists};
use super::partition::{real, Lower, Steps};
use super::plan::Recording;
use super::reshard::{each, Grid, Move, MAX_AXES};
use super::view::Dims;
use crate::error::{Result, StatError};
use crate::map::Map;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The most devices of a mesh.
const MAX_DEVICES: usize = 1024;

/// How the dimensions of a tensor are split over the axes of a [`Mesh`],
/// like `jax.sharding.PartitionSpec`.
///
/// An axis of the mesh splits at most one dimension of a tensor, evenly.
/// The default keeps the tensor whole on every device.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Spec {
    dims: Vec<(String, Vec<usize>)>,
}

impl Spec {
    /// Dimension `i` split over the mesh axis `axes[i]`, or not for `""`.
    /// Dimensions past the end are not split.
    #[must_use]
    pub fn over(axes: &[&str]) -> Self {
        Self {
            dims: axes.iter().map(|a| (String::from(*a), vec![])).collect(),
        }
    }

    /// The tensor whole on every device.
    #[must_use]
    pub fn whole() -> Self {
        Self::default()
    }

    /// With dimension `dim` divided into sections of these sizes, each of
    /// which is split on its own. A projection to queries, keys and values
    /// in one matrix, split so, gives each device its heads of all three.
    #[must_use]
    pub fn sections(mut self, dim: usize, sizes: &[usize]) -> Self {
        if self.dims.len() <= dim {
            self.dims.resize(dim + 1, (String::new(), vec![]));
        }
        self.dims[dim].1 = sizes.to_vec();
        self
    }

    /// The mesh axis that splits dimension `dim`.
    #[must_use]
    pub fn axis(&self, dim: usize) -> Option<&str> {
        let a = &self.dims.get(dim)?.0;
        (!a.is_empty()).then_some(a)
    }
}

/// The transfers between the devices of a [`Mesh`] so far.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Traffic {
    /// Partial results added up, whole on every device.
    pub all_reduces: u64,
    /// Partial results added up, a part on each device.
    pub reduce_scatters: u64,
    /// Parts put together, or split another way.
    pub all_gathers: u64,
    /// What the devices put into them, in bytes.
    pub bytes: u64,
}

/// A tensor's memory on the devices.
struct Home {
    /// Its node, and when that was made; not in use if the node is not.
    node: u32,
    born: u64,
    written: u64,
    lay: Layout,
    bufs: Vec<u32>,
    /// The ways in and out of the whole tensor, once used.
    put: Option<Move>,
    get: Option<Move>,
}

/// A computation of a [`Mesh`] that can run again, without allocating
/// anything: see [`Mesh::record`].
pub struct MeshStep {
    mesh: u32,
    steps: Steps,
    graphs: Vec<Graph>,
    /// By stage and device.
    plans: Vec<Vec<Recording>>,
    /// When the copied tensors were last written.
    copied: Vec<u64>,
    /// When the bound nodes were made.
    born: Vec<u64>,
}

impl std::fmt::Debug for MeshStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshStep")
            .field("stages", &self.plans.len())
            .field("moves", &self.steps.moves.len())
            .finish_non_exhaustive()
    }
}

/// Several devices that compute one graph together, the port of mimir's
/// sharding, after `jax.sharding`.
///
/// The devices are arranged in a grid whose axes have names. A tensor is
/// placed on it with a [`Spec`] that says which axis splits which of its
/// dimensions. Operations are then recorded on the [`graph`](Mesh::graph)
/// as on any [`Engine`], for whole tensors: [`realize`](Mesh::realize)
/// works out what each device computes and what they have to exchange, and
/// the results are those of one device, up to the order of additions.
///
/// - Elementwise operations, reductions, transposes, slices and reshapes
///   keep the parts where they are whenever they can. A sum over a split
///   dimension is added up across the devices.
/// - A product splits over its batch, the rows of the first matrix, the
///   dimension it sums over, and the columns of the second, in this order
///   where the operands disagree. So a batch split over the devices stays
///   split, and a weight split the same way is gathered where it is used.
/// - Attention splits over its batch and its heads.
/// - What a rule cannot split, such as a sort along a split dimension or a
///   factorization, computes whole on every device. Random numbers are
///   those of one device.
///
/// With a batch split over `"data"` and whole weights, a model trains
/// data-parallel. Weights split by columns and rows over another axis train
/// tensor-parallel, and weights split over `"data"` too, by
/// [`fully_shard`](Mesh::fully_shard), as FSDP and ZeRO-3 do.
///
/// ```
/// use ferrostat::engine::{Mesh, Spec};
///
/// # fn main() -> ferrostat::Result<()> {
/// let mut mesh = Mesh::new(&[2], &["data"])?;
/// let x = mesh.shard(&[1.0, 2.0, 3.0, 4.0], &[4, 1], &Spec::over(&["data"]))?;
/// let w = mesh.shard(&[0.5], &[1, 1], &Spec::whole())?;
/// let g = mesh.graph();
/// let y = g.matmul(x, w)?;
/// let loss = g.sum(y, &[])?;
/// let dw = mesh.grad(loss, &[w])?[0];
/// mesh.realize(&[loss, dw])?;
/// assert_eq!(mesh.read(loss)?, [5.0]);
/// assert_eq!(mesh.read(dw)?, [10.0]);
/// # Ok(())
/// # }
/// ```
pub struct Mesh {
    names: Vec<String>,
    grid: Grid,
    /// Records operations on whole tensors.
    g: Engine,
    shards: Vec<Engine>,
    lists: Lists,
    homes: Vec<Home>,
    /// The home of each node.
    of: Vec<u32>,
    assigns: Vec<(Lazy, Lazy)>,
    lent: Vec<Buf>,
    outs: Vec<u32>,
    traffic: Traffic,
    /// A device failed where others did not, so tensors are torn.
    torn: bool,
}

impl std::fmt::Debug for Mesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mesh")
            .field("axes", &self.names)
            .field("shape", &self.shape())
            .field("traffic", &self.traffic)
            .finish_non_exhaustive()
    }
}

const GONE: &str = "the tensor was released or is not on the mesh";
const TORN: &str = "a device of the mesh failed while it wrote tensors";

fn shift(t: Traffic, m: &Move, devices: usize) -> Traffic {
    let mut t = t;
    let cuts = m.to.cut.iter().zip(&m.from.cut);
    let fewer = (cuts.clone()).any(|(to, from)| to != from && !from.is_whole());
    if m.from.partial == 0 {
        t.all_gathers += 1;
    } else if cuts.clone().any(|(to, from)| to != from && !to.is_whole()) {
        t.reduce_scatters += 1;
    } else {
        t.all_reduces += 1;
        t.all_gathers += u64::from(fewer);
    }
    t.bytes += (m.sent * 4 * devices) as u64;
    t
}

/// Computes nodes of a device's graph.
fn realize(e: &mut Engine, nodes: &[u32], assigns: &[(u32, u32)]) -> Result<()> {
    let t: Vec<Lazy> = nodes.iter().map(|&i| e.handle(i)).collect();
    (e.plans).realize(&mut e.g, &mut e.pool, &e.backend, &t, assigns, false)
}

impl Mesh {
    /// Devices arranged in a grid of this shape, whose axes have these
    /// names. All of them are the CPU ([`on`](Mesh::on) takes GPUs): each keeps memory of its own and
    /// computes its parts, on as many cores as there are.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless there are one to four axes,
    /// none empty, with as many distinct names, and at most 1024 devices.
    pub fn new(shape: &[usize], axes: &[&str]) -> Result<Self> {
        Self::on(&[Device::Cpu], shape, axes)
    }

    /// [`new`](Mesh::new) with these devices, in row-major order; the list
    /// repeats if the grid has more. Parts move between GPUs through the
    /// memory of the CPU.
    ///
    /// # Errors
    ///
    /// As [`new`](Mesh::new), and [`StatError::Unsupported`] if a device is
    /// missing.
    pub fn on(devices: &[Device], shape: &[usize], axes: &[&str]) -> Result<Self> {
        if shape.is_empty() || shape.len() > MAX_AXES || shape.len() != axes.len() {
            return bad("a mesh has one to four axes, each with a name");
        }
        if (axes.iter().enumerate()).any(|(i, a)| a.is_empty() || axes[..i].contains(a)) {
            return bad("the axes of a mesh have distinct names");
        }
        let n = (shape.iter()).try_fold(1usize, |n, &s| n.checked_mul(s));
        let n = match n {
            Some(n) if n > 0 && n <= MAX_DEVICES && !devices.is_empty() => n,
            _ => return bad("a mesh has 1 to 1024 devices"),
        };
        let mut grid = Grid {
            size: [1; MAX_AXES],
            stride: [1; MAX_AXES],
            axes: shape.len(),
            devices: n,
        };
        let mut stride = n;
        for (i, &s) in shape.iter().enumerate() {
            stride /= s;
            (grid.size[i], grid.stride[i]) = (s, stride);
        }
        Ok(Self {
            names: axes.iter().map(|a| String::from(*a)).collect(),
            grid,
            g: Engine::over(Back::Cpu(Cpu)),
            shards: (devices.iter().cycle().take(n))
                .map(|&d| Engine::on(d))
                .collect::<Result<_>>()?,
            lists: Lists::default(),
            homes: Vec::new(),
            of: Vec::new(),
            assigns: Vec::new(),
            lent: (0..n).map(|_| Buf::default()).collect(),
            outs: vec![0; n],
            traffic: Traffic::default(),
            torn: false,
        })
    }

    /// The devices along each axis.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.grid.size[..self.grid.axes]
    }

    /// The names of the axes.
    #[must_use]
    pub fn axes(&self) -> &[String] {
        &self.names
    }

    /// The devices along the named axis, or 0 if there is no such axis.
    #[must_use]
    pub fn size(&self, axis: &str) -> usize {
        let i = self.names.iter().position(|n| n == axis);
        i.map_or(0, |i| self.grid.size[i])
    }

    /// The graph of whole tensors, on which operations are recorded.
    /// [`Engine::mark`] and [`Engine::release`] work as usual, and give
    /// back the memory on the devices too. Tensors with memory of this
    /// graph's own are copied to every device that needs them.
    pub fn graph(&mut self) -> &mut Engine {
        &mut self.g
    }

    /// The transfers so far.
    #[must_use]
    pub fn traffic(&self) -> Traffic {
        self.traffic
    }

    /// The memory all devices hold for tensors, in bytes, including what
    /// they keep to reuse.
    #[must_use]
    pub fn memory(&self) -> usize {
        self.shards.iter().map(Engine::memory).sum()
    }

    /// Limits the memory of each device, as [`Engine::set_memory_limit`].
    pub fn set_memory_limit(&mut self, bytes: usize) {
        for e in &mut self.shards {
            e.set_memory_limit(bytes);
        }
    }

    /// The number of plans the devices have made. A repeated step adds
    /// none.
    #[must_use]
    pub fn plans_made(&self) -> u64 {
        self.shards.iter().map(Engine::plans_made).sum()
    }

    // --- Layouts ---

    fn layout(&mut self, spec: &Spec, shape: &Dims) -> Result<Layout> {
        let mut l = Layout::COPY;
        for (d, (axis, secs)) in spec.dims.iter().enumerate() {
            if d >= shape.rank() {
                if axis.is_empty() && secs.is_empty() {
                    continue;
                }
                return bad("the layout has more dimensions than the tensor");
            }
            if !secs.is_empty()
                && secs.iter().try_fold(0usize, |n, &s| n.checked_add(s)) != Some(shape[d])
            {
                return bad("the sections do not add up to the dimension");
            }
            if axis.is_empty() {
                continue;
            }
            let Some(a) = self.names.iter().position(|n| n == axis) else {
                return bad("the mesh has no axis of this name");
            };
            if spec.dims[..d].iter().any(|s| s.0 == *axis) {
                return bad("an axis of the mesh splits one dimension of a tensor");
            }
            let p = self.grid.size[a];
            if !shape[d].is_multiple_of(p) || secs.iter().any(|s| s % p != 0) {
                return bad("the dimension does not split evenly over the axis");
            }
            if p == 1 {
                continue;
            }
            let mut c = Cut::over(a as u8);
            if !secs.is_empty() {
                c.sec = self.lists.sec(secs);
                self.lists.know(secs);
            }
            l.cut[d] = c;
        }
        Ok(l)
    }

    fn spec(&self, l: &Layout, shape: &Dims) -> Spec {
        let mut s = Spec::default();
        for d in 0..shape.rank() {
            let c = l.cut[d];
            if c.is_whole() {
                continue;
            }
            s.dims.resize(d + 1, (String::new(), vec![]));
            let mut secs = Vec::new();
            if c.sec != 1 {
                self.lists.each(c.sec, shape[d], |_, l| secs.push(l));
            }
            s.dims[d] = (self.names[usize::from(c.axis)].clone(), secs);
        }
        s
    }

    /// The layout of fully sharded data parallelism for a weight of this
    /// shape: its first dimension that splits evenly over `axis`, or whole
    /// if none does.
    #[must_use]
    pub fn fully_shard(&self, axis: &str, shape: &[usize]) -> Spec {
        let p = self.size(axis);
        match shape.iter().position(|&n| p > 1 && n > 0 && n % p == 0) {
            Some(d) => {
                let mut axes = vec![""; d + 1];
                axes[d] = axis;
                Spec::over(&axes)
            }
            None => Spec::whole(),
        }
    }

    /// How `t` lies on the devices, or would once computed.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a stale handle or a tensor that
    /// cannot be computed.
    pub fn spec_of(&mut self, t: Lazy) -> Result<Spec> {
        let shape = self.g.at(t)?.shape;
        self.sync();
        let i = real(&self.g.g, t.i);
        if let Some(h) = self.home(i) {
            return Ok(self.spec(&h.lay, &shape));
        }
        if self.g.g.nodes[i as usize].buf != NONE {
            return Ok(Spec::whole());
        }
        let s = self.lower(&[t], &[]);
        self.clear();
        let s = s?;
        let l = s.targets.first().map_or(Layout::COPY, |t| t.2);
        Ok(self.spec(&l, &shape))
    }

    // --- Memory ---

    fn home(&self, i: u32) -> Option<&Home> {
        self.homes.get(*self.of.get(i as usize)? as usize)
    }

    /// Gives back the memory of tensors that the graph has released.
    fn sync(&mut self) {
        let nodes = &self.g.g.nodes;
        for (k, h) in self.homes.iter_mut().enumerate() {
            let alive = nodes.get(h.node as usize).is_some_and(|n| n.born == h.born);
            if alive || h.bufs.is_empty() {
                continue;
            }
            for (e, b) in self.shards.iter_mut().zip(h.bufs.drain(..)) {
                e.pool.give(b);
            }
            if let Some(o) = self.of.get_mut(h.node as usize) {
                if *o == k as u32 {
                    *o = NONE;
                }
            }
        }
        self.of.resize(nodes.len(), NONE);
    }

    /// Gives node `i` the memory `bufs`, laid out as `lay`.
    fn settle(&mut self, i: u32, lay: Layout, bufs: Vec<u32>) {
        let n = &self.g.g.nodes[i as usize];
        let h = Home {
            node: i,
            born: n.born,
            written: 0,
            lay,
            bufs,
            put: None,
            get: None,
        };
        let k = match self.homes.iter().position(|h| h.bufs.is_empty()) {
            Some(k) => {
                self.homes[k] = h;
                k
            }
            None => {
                self.homes.push(h);
                self.homes.len() - 1
            }
        };
        self.of[i as usize] = k as u32;
    }

    fn leaf(&mut self, dtype: DType, shape: &[usize], n: usize, spec: &Spec) -> Result<Lazy> {
        let shape = Dims::new(shape)?;
        if shape.numel() != n {
            return Err(StatError::DimensionMismatch {
                expected: shape.numel(),
                found: n,
            });
        }
        let lay = self.layout(spec, &shape)?;
        let k = words(dtype, self.grid.local(&shape, &lay).numel());
        let mut bufs = Vec::with_capacity(self.shards.len());
        for e in &mut self.shards {
            match e.pool.take(&e.backend, k) {
                Ok(b) => bufs.push(b),
                Err(why) => {
                    for (e, b) in self.shards.iter_mut().zip(bufs) {
                        e.pool.give(b);
                    }
                    return Err(why);
                }
            }
        }
        let t = self.g.push(Op::Leaf, dtype, shape, &[])?;
        self.sync();
        self.settle(t.i, lay, bufs);
        Ok(t)
    }

    /// A tensor holding `v`, split over the devices as `spec` says.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if `shape` does not hold `v.len()`
    /// elements, [`StatError::InvalidParameter`] if it does not split as
    /// `spec` says or past the memory limit.
    pub fn shard(&mut self, v: &[f32], shape: &[usize], spec: &Spec) -> Result<Lazy> {
        self.shard_as(v, DType::F32, shape, spec)
    }

    /// [`shard`](Mesh::shard) for any type of floats: the elements nearest
    /// to those of `v`.
    ///
    /// # Errors
    ///
    /// As [`shard`](Mesh::shard).
    pub fn shard_as(
        &mut self,
        v: &[f32],
        dtype: DType,
        shape: &[usize],
        spec: &Spec,
    ) -> Result<Lazy> {
        if !dtype.is_float() {
            return bad("the tensor has another type");
        }
        let t = self.leaf(dtype, shape, v.len(), spec)?;
        self.set(t, v)?;
        Ok(t)
    }

    /// [`shard`](Mesh::shard) for integers.
    ///
    /// # Errors
    ///
    /// As [`shard`](Mesh::shard).
    pub fn shard_i32(&mut self, v: &[i32], shape: &[usize], spec: &Spec) -> Result<Lazy> {
        let t = self.leaf(DType::I32, shape, v.len(), spec)?;
        self.set_i32(t, v)?;
        Ok(t)
    }

    /// Part of a file as a tensor that all devices read where it is, as
    /// [`Engine::mapped`].
    ///
    /// # Errors
    ///
    /// As [`Engine::mapped`].
    pub fn mapped(&mut self, m: &Map, at: usize, dtype: DType, shape: &[usize]) -> Result<Lazy> {
        let t = self.g.mapped(m, at, dtype, shape)?;
        let from = self.g.g.nodes[t.i as usize].buf;
        let mut bufs = Vec::with_capacity(self.shards.len());
        for e in &mut self.shards {
            bufs.push(copy_in(&self.g, from, e)?);
        }
        self.g.pool.give(from);
        self.g.g.nodes[t.i as usize].buf = NONE;
        self.sync();
        self.settle(t.i, Layout::COPY, bufs);
        Ok(t)
    }

    /// Writes `v` over a tensor on the devices, as [`Engine::set_floats`].
    ///
    /// # Errors
    ///
    /// As [`Engine::set`].
    pub fn set(&mut self, t: Lazy, v: &[f32]) -> Result<()> {
        let dtype = self.g.at(t)?.dtype;
        if !dtype.is_float() {
            return bad("the tensor has another type");
        }
        self.write(t, dtype, v.len(), &|_, from, n| &v[from..from + n])
    }

    /// [`set`](Mesh::set) for integers.
    ///
    /// # Errors
    ///
    /// As [`Engine::set`].
    pub fn set_i32(&mut self, t: Lazy, v: &[i32]) -> Result<()> {
        // The devices keep the bits in words of floats.
        let v = crate::map::words_of_i32(v);
        self.write(t, DType::I32, v.len(), &|_, from, n| &v[from..from + n])
    }

    fn write<'a>(
        &mut self,
        t: Lazy,
        dtype: DType,
        n: usize,
        part: &(impl Fn(usize, usize, usize) -> &'a [f32] + Sync),
    ) -> Result<()> {
        let node = *self.g.at(t)?;
        if node.dtype != dtype {
            return bad("the tensor has another type");
        }
        if node.shape.numel() != n {
            return Err(StatError::DimensionMismatch {
                expected: node.shape.numel(),
                found: n,
            });
        }
        self.sync();
        let Some(h) = self
            .of
            .get(t.i as usize)
            .and_then(|&h| self.homes.get_mut(h as usize))
        else {
            return bad(GONE);
        };
        let way = h.put.get_or_insert_with(|| {
            Move::new(
                &self.lists,
                &self.grid,
                &node.shape,
                dtype,
                Layout::COPY,
                h.lay,
            )
        });
        let k = self.grid.local(&node.shape, &h.lay).numel();
        for (e, b) in self.shards.iter_mut().zip(&mut h.bufs) {
            own(e, b)?;
        }
        let bufs = &h.bufs;
        let r = each(&mut self.shards, 0, &|rank, e: &mut Engine| {
            let out = e.pool.get_mut(bufs[rank]).first_mut(words(dtype, k))?;
            if dtype.is_half() {
                let mut wide = vec![0.0; k];
                way.part(rank, part, &mut wide)?;
                pack(dtype, out, &wide);
                return Ok(());
            }
            way.part(rank, part, out)
        });
        self.g.g.clock += 1;
        h.written = self.g.g.clock;
        r
    }

    /// The elements of a computed tensor of any float type.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `t` is stale, not computed or not
    /// of floats.
    pub fn read(&mut self, t: Lazy) -> Result<Vec<f32>> {
        let mut out = vec![0.0; self.g.at(t)?.shape.numel()];
        self.read_into(t, &mut out)?;
        Ok(out)
    }

    /// Copies the elements of a computed tensor of any float type to `out`.
    ///
    /// # Errors
    ///
    /// As [`read`](Mesh::read), and [`StatError::DimensionMismatch`] if the
    /// lengths differ.
    pub fn read_into(&mut self, t: Lazy, out: &mut [f32]) -> Result<()> {
        if !self.g.at(t)?.dtype.is_float() {
            return bad("the tensor has another type");
        }
        self.gather(t, out)
    }

    /// The elements of a computed tensor of integers.
    ///
    /// # Errors
    ///
    /// As [`read`](Mesh::read).
    pub fn read_i32(&mut self, t: Lazy) -> Result<Vec<i32>> {
        let n = self.g.at(t)?;
        if n.dtype != DType::I32 {
            return bad("the tensor has another type");
        }
        let mut out = vec![0.0; n.shape.numel()];
        self.gather(t, &mut out)?;
        Ok(out.iter().map(|x| x.to_bits().cast_signed()).collect())
    }

    fn gather(&mut self, t: Lazy, out: &mut [f32]) -> Result<()> {
        let n = *self.g.at(t)?;
        if n.shape.numel() != out.len() {
            return Err(StatError::DimensionMismatch {
                expected: n.shape.numel(),
                found: out.len(),
            });
        }
        if self.torn {
            return bad(TORN);
        }
        self.sync();
        let i = real(&self.g.g, t.i);
        let Some(h) = self
            .of
            .get(i as usize)
            .and_then(|&h| self.homes.get_mut(h as usize))
        else {
            let b = self.g.g.nodes[i as usize].buf;
            if b == NONE {
                return bad("the tensor is not realized");
            }
            let v = self.g.pool.get(b).words();
            let v = v
                .get(..words(n.dtype, out.len()))
                .ok_or(StatError::EmptyInput)?;
            unpack(n.dtype, v, out);
            return Ok(());
        };
        let way = h.get.get_or_insert_with(|| {
            Move::new(
                &self.lists,
                &self.grid,
                &n.shape,
                n.dtype,
                h.lay,
                Layout::COPY,
            )
        });
        let k = self.grid.local(&n.shape, &h.lay).numel();
        let (shards, bufs) = (&self.shards, &h.bufs);
        if n.dtype.is_half() {
            let wide: Vec<Vec<f32>> = (shards.iter().zip(bufs))
                .map(|(e, &b)| {
                    let mut w = vec![0.0; k];
                    unpack(n.dtype, e.pool.get(b).words(), &mut w);
                    w
                })
                .collect();
            return way.part(0, &|r, from, n| &wide[r][from..from + n], out);
        }
        let short = (shards.iter().zip(bufs)).any(|(e, &b)| e.pool.get(b).words().len() < k);
        if short {
            return bad(GONE);
        }
        let part =
            |r: usize, from: usize, n: usize| &shards[r].pool.get(bufs[r]).words()[from..from + n];
        way.part(0, &part, out)
    }

    // --- Computing ---

    /// `t`, laid out as `spec` says, like
    /// `jax.lax.with_sharding_constraint`: what reads it finds it so, and
    /// its gradient is laid out alike.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if it does not split as `spec` says.
    pub fn constrain(&mut self, t: Lazy, spec: &Spec) -> Result<Lazy> {
        let shape = self.g.at(t)?.shape;
        let l = self.layout(spec, &shape)?;
        self.g.placed(t, l)
    }

    /// The gradients of `loss` by `params`, as [`Engine::grad`], each laid
    /// out like its parameter.
    ///
    /// # Errors
    ///
    /// As [`Engine::grad`].
    pub fn grad(&mut self, loss: Lazy, params: &[Lazy]) -> Result<Vec<Lazy>> {
        let mut out = self.g.grad(loss, params)?;
        self.sync();
        for (d, p) in out.iter_mut().zip(params) {
            if let Some(l) = self.home(p.i).map(|h| h.lay) {
                *d = self.g.placed(*d, l)?;
            }
        }
        Ok(out)
    }

    /// Writes `value` over the tensor `t` on the devices at the next
    /// [`realize`](Mesh::realize), as [`Engine::assign`].
    ///
    /// # Errors
    ///
    /// As [`Engine::assign`].
    pub fn assign(&mut self, t: Lazy, value: Lazy) -> Result<()> {
        let (n, v) = (*self.g.at(t)?, *self.g.at(value)?);
        if n.shape != v.shape {
            return Err(StatError::DimensionMismatch {
                expected: n.shape.numel(),
                found: v.shape.numel(),
            });
        }
        if n.dtype != v.dtype {
            return bad("the operands have different types");
        }
        self.sync();
        if self.home(t.i).is_none() {
            return bad("the tensor has no memory yet: realize it first");
        }
        if let DType::Quant(_) = n.dtype {
            return bad("quantized weights are not written");
        }
        if self.assigns.iter().any(|a| a.0 == t) {
            return bad("the tensor is already assigned a value");
        }
        self.assigns.push((t, value));
        Ok(())
    }

    fn lower(&mut self, targets: &[Lazy], assigns: &[(u32, u32)]) -> Result<Steps> {
        let (homes, of) = (&self.homes, &self.of);
        let home = |i: u32| {
            let h = homes.get(*of.get(i as usize)? as usize)?;
            Some((h.lay, h.written))
        };
        let (g, shards) = (&self.g.g, &mut self.shards[..]);
        Lower::new(g, shards, self.grid, &mut self.lists, &home).build(targets, assigns)
    }

    fn clear(&mut self) {
        self.shards.iter_mut().for_each(Engine::clear);
    }

    /// Computes `targets` and every [`assign`](Mesh::assign) since the last
    /// call, as [`Engine::realize`].
    ///
    /// # Errors
    ///
    /// As [`Engine::realize`].
    pub fn realize(&mut self, targets: &[Lazy]) -> Result<()> {
        self.compute(targets, false).map(|_| ())
    }

    /// As [`realize`](Mesh::realize), and keeps how: while the tensors it
    /// read and made are not released, [`replay`](Mesh::replay) computes
    /// them again from what the tensors then hold, and allocates nothing.
    /// Write the inputs with [`set`](Mesh::set).
    ///
    /// # Errors
    ///
    /// As [`realize`](Mesh::realize).
    pub fn record(&mut self, targets: &[Lazy]) -> Result<MeshStep> {
        let s = self.compute(targets, true)?;
        s.ok_or(StatError::InvalidParameter("the step was not recorded"))
    }

    fn compute(&mut self, targets: &[Lazy], keep: bool) -> Result<Option<MeshStep>> {
        let assigns = std::mem::take(&mut self.assigns);
        for &t in targets {
            self.g.at(t)?;
        }
        // Those of released tensors are forgotten.
        let live = |t: &Lazy| self.g.at(*t).is_ok();
        let assigns: Vec<(u32, u32)> = (assigns.iter())
            .filter(|a| live(&a.0) && live(&a.1))
            .map(|a| (a.0.i, a.1.i))
            .collect();
        if self.torn {
            return bad(TORN);
        }
        self.sync();
        let steps = match self.lower(targets, &assigns) {
            Ok(s) => s,
            Err(e) => {
                self.clear();
                return Err(e);
            }
        };
        let mut step = MeshStep {
            mesh: self.g.id,
            copied: Vec::with_capacity(steps.copies.len()),
            born: Vec::new(),
            graphs: Vec::new(),
            plans: Vec::new(),
            steps,
        };
        let done = self.first(&mut step, keep);
        self.unbind(&step.steps, done.is_ok());
        if done.is_err() || !keep {
            self.clear();
            return done.map(|()| None);
        }
        let bound = step.steps.leaves.iter().map(|l| l.0);
        let bound = bound.chain(step.steps.targets.iter().map(|t| t.0));
        step.born = bound.map(|i| self.g.g.nodes[i as usize].born).collect();
        step.graphs = (self.shards.iter_mut())
            .map(|e| std::mem::take(&mut e.g))
            .collect();
        Ok(Some(step))
    }

    /// Gives the nodes of the devices the memory of the tensors they are.
    fn bind(&mut self, leaves: &[(u32, u32)]) {
        for &(i, at) in leaves {
            let Some(h) = self.homes.get(self.of[i as usize] as usize) else {
                continue;
            };
            for (e, &b) in self.shards.iter_mut().zip(&h.bufs) {
                e.g.nodes[at as usize].buf = b;
            }
        }
    }

    /// Takes it back, with that of the results.
    fn unbind(&mut self, s: &Steps, done: bool) {
        let take =
            |e: &mut Engine, at: u32| std::mem::replace(&mut e.g.nodes[at as usize].buf, NONE);
        for &(i, at) in &s.leaves {
            let Some(h) = self.homes.get_mut(self.of[i as usize] as usize) else {
                continue;
            };
            for (e, b) in self.shards.iter_mut().zip(&mut h.bufs) {
                *b = take(e, at);
            }
        }
        if !done {
            return;
        }
        for &(i, at, lay) in &s.targets {
            if let Some(h) = self.homes.get_mut(self.of[i as usize] as usize) {
                for (e, b) in self.shards.iter_mut().zip(&mut h.bufs) {
                    *b = take(e, at);
                }
                continue;
            }
            let bufs = self.shards.iter_mut().map(|e| take(e, at)).collect();
            self.settle(i, lay, bufs);
        }
        self.wrote(s);
    }

    /// Notes that the assigned tensors changed.
    fn wrote(&mut self, s: &Steps) {
        self.g.g.clock += 1;
        for &(to, _) in &s.assigns {
            let Some(&(i, _)) = s.leaves.iter().find(|l| l.1 == to) else {
                continue;
            };
            if let Some(h) = self.homes.get_mut(self.of[i as usize] as usize) {
                h.written = self.g.g.clock;
            }
        }
    }

    fn first(&mut self, step: &mut MeshStep, keep: bool) -> Result<()> {
        let s = &step.steps;
        self.bind(&s.leaves);
        for &(i, at) in &s.copies {
            let n = &self.g.g.nodes[i as usize];
            step.copied.push(n.written);
            for e in &mut self.shards {
                let b = copy_in(&self.g, n.buf, e)?;
                e.g.nodes[at as usize].buf = b;
            }
        }
        for &(to, _) in &s.assigns {
            for e in &mut self.shards {
                let t = e.handle(to);
                e.own(t)?;
            }
        }
        for (k, nodes) in s.stages.iter().enumerate() {
            let last = k + 1 == s.stages.len();
            let assigns: &[(u32, u32)] = if last { &s.assigns } else { &[] };
            let ran = AtomicUsize::new(0);
            let done = if keep {
                let mut all: Vec<(&mut Engine, Recording)> = (self.shards.iter_mut())
                    .map(|e| (e, Recording::default()))
                    .collect();
                let r = each(&mut all, 0, &|_, (e, r): &mut (&mut Engine, Recording)| {
                    let t: Vec<Lazy> = nodes.iter().map(|&i| e.handle(i)).collect();
                    let (g, pool) = (&mut e.g, &mut e.pool);
                    *r = (e.plans).record(g, pool, &e.backend, &t, assigns, true)?;
                    ran.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                });
                step.plans.push(all.into_iter().map(|a| a.1).collect());
                r
            } else {
                each(&mut self.shards, 0, &|_, e: &mut Engine| {
                    realize(e, nodes, assigns)?;
                    ran.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
            };
            self.check(done, !assigns.is_empty(), ran.into_inner())?;
            for (at, m, from, to) in &s.moves {
                if *at == k {
                    self.shift(m, *from, *to)?;
                }
            }
        }
        Ok(())
    }

    /// Notes if some devices wrote their parts and others did not.
    fn check(&mut self, r: Result<()>, writes: bool, ran: usize) -> Result<()> {
        if r.is_err() && writes && ran > 0 {
            self.torn = true;
        }
        r
    }

    fn shift(&mut self, m: &Move, from: u32, to: u32) -> Result<()> {
        for (e, o) in self.shards.iter_mut().zip(&mut self.outs) {
            let n = &mut e.g.nodes[to as usize];
            if n.buf == NONE {
                n.buf = e.pool.take(&e.backend, n.shape.numel())?;
            }
            *o = n.buf;
        }
        self.traffic = shift(self.traffic, m, self.grid.devices);
        m.run(&mut self.shards, from, &self.outs, &mut self.lent)
    }

    /// Runs a recorded step again.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if a tensor of the step was released
    /// or the step is of another mesh, and as [`realize`](Mesh::realize).
    pub fn replay(&mut self, step: &mut MeshStep) -> Result<()> {
        self.sync();
        if self.torn {
            return bad(TORN);
        }
        let s = &step.steps;
        let bound = (s.leaves.iter().map(|l| l.0)).chain(s.targets.iter().map(|t| t.0));
        let live = (bound.zip(&step.born)).all(|(i, &b)| self.home(i).is_some_and(|h| h.born == b));
        if !live || step.mesh != self.g.id || step.graphs.len() != self.shards.len() {
            return bad("a tensor of the step was released");
        }
        for (e, g) in self.shards.iter_mut().zip(&mut step.graphs) {
            std::mem::swap(&mut e.g, g);
        }
        let done = self.again(step);
        for (e, g) in self.shards.iter_mut().zip(&mut step.graphs) {
            std::mem::swap(&mut e.g, g);
        }
        done
    }

    fn again(&mut self, step: &mut MeshStep) -> Result<()> {
        let s = &step.steps;
        self.bind(&s.leaves);
        for &(i, at, _) in &s.targets {
            self.bind(&[(i, at)]);
        }
        let done = self.run_again(s, &step.plans, &mut step.copied);
        self.unbind(s, true);
        done
    }

    fn run_again(&mut self, s: &Steps, plans: &[Vec<Recording>], copied: &mut [u64]) -> Result<()> {
        for (&(i, at), w) in s.copies.iter().zip(copied) {
            let n = self.g.g.nodes.get(i as usize);
            let Some(n) = n.filter(|n| n.buf != NONE) else {
                return bad("a tensor of the step was released");
            };
            if *w == n.written {
                continue;
            }
            *w = n.written;
            let k = words(n.dtype, n.shape.numel());
            let v = self.g.pool.get(n.buf).words();
            let v = v.get(..k).ok_or(StatError::EmptyInput)?;
            for e in &mut self.shards {
                let b = e.g.nodes[at as usize].buf;
                e.pool.get_mut(b).write(v)?;
            }
        }
        for (k, plans) in plans.iter().enumerate() {
            let ran = AtomicUsize::new(0);
            let done = each(&mut self.shards, 0, &|rank, e: &mut Engine| {
                (e.plans).replay(&mut e.g, &mut e.pool, &e.backend, &plans[rank])?;
                ran.fetch_add(1, Ordering::Relaxed);
                Ok(())
            });
            let writes = k + 1 == plans.len() && !s.assigns.is_empty();
            self.check(done, writes, ran.into_inner())?;
            for (at, m, from, to) in &s.moves {
                if *at == k {
                    self.shift(m, *from, *to)?;
                }
            }
        }
        Ok(())
    }

    /// Gives back the memory a recorded step keeps for what it computes on
    /// the way.
    pub fn forget(&mut self, mut step: MeshStep) {
        if step.mesh != self.g.id {
            return;
        }
        for (e, g) in self.shards.iter_mut().zip(&mut step.graphs) {
            std::mem::swap(&mut e.g, g);
            e.clear();
        }
    }
}

/// A buffer of `e` with what buffer `b` of `g` holds; memory of a file is
/// shared.
fn copy_in(g: &Engine, b: u32, e: &mut Engine) -> Result<u32> {
    match g.pool.get(b) {
        Buf::Map { map, at, n } if e.device() == Device::Cpu => Ok(e.pool.map(Buf::Map {
            map: map.clone(),
            at: *at,
            n: *n,
        })),
        m => {
            let v = m.words();
            let to = e.pool.take(&e.backend, v.len())?;
            e.pool.get_mut(to).write(v)?;
            Ok(to)
        }
    }
}

/// Makes `b` memory that can be written.
fn own(e: &mut Engine, b: &mut u32) -> Result<()> {
    let Buf::Map { n, .. } = e.pool.get(*b) else {
        return Ok(());
    };
    let new = e.pool.take(&e.backend, n.div_ceil(4))?;
    e.pool.give(*b);
    *b = new;
    Ok(())
}

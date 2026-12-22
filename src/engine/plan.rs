//! From a graph to kernels and memory, and running them.
//!
//! [`Plans::realize`] walks the nodes the targets need into a key that
//! holds everything a plan depends on: the operations, shapes and edges,
//! but not the values of constants or seeds. A step seen before finds its
//! plan by that key; the constants are written into it and it runs. A new
//! one is compiled:
//!
//! 1. **Fusion**, from the results back: an elementwise node joins the
//!    program that reads it if no other kernel does. Movement operations
//!    become views of what they move.
//! 2. **Kernels**, in the order of the graph, copying only where a
//!    reshape cannot be a view.
//! 3. **Memory**: a value's memory is reused after its last reader; a
//!    program writes over an input it is the last to read; an assigned
//!    value is computed over the tensor it replaces if nothing after
//!    reads the old one, and no kernel after can fail.

use super::backend::{Arg, Back, Backend, Buf, Kernel, KernelOp};
use super::eval::{EOp, Instr, Src, MAX_INS, MAX_OUTS, REGS};
use super::graph::{DType, Graph, Lazy, Op, NONE};
use super::half::words;
use super::view::{Dims, View, MAX_RANK};
use super::whole::Whole;
use crate::audio::fft::Fft;
use crate::error::{Result, StatError};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// The most nodes a program fuses.
const MAX_PROGRAM: usize = 224;
/// The most plans kept; the one unused the longest goes first.
const MAX_PLANS: usize = 128;

/// The number of the next kernel.
static KERNELS: AtomicU64 = AtomicU64::new(0);

const OVER: StatError = StatError::InvalidParameter("the memory limit of the engine is reached");

// --- Memory ---

/// The engine's buffers: in use, and free ones kept for reuse, sorted by
/// size.
pub(super) struct Pool<B> {
    bufs: Vec<B>,
    free: Vec<(usize, u32)>,
    /// Numbers of buffers that hold no memory.
    empty: Vec<u32>,
    /// Elements in all buffers.
    total: usize,
    /// The most elements to hold.
    pub(super) limit: usize,
}

impl<B> Default for Pool<B> {
    fn default() -> Self {
        Self {
            bufs: Vec::new(),
            free: Vec::new(),
            empty: Vec::new(),
            total: 0,
            limit: usize::MAX,
        }
    }
}

impl<B: Default> Pool<B> {
    pub(super) fn bytes(&self) -> usize {
        self.total * 4
    }

    /// A buffer of at least `n` elements: the smallest free one that is
    /// not much larger, or a new one.
    pub(super) fn take<K: Backend<Buffer = B>>(&mut self, k: &K, n: usize) -> Result<u32> {
        let at = self.free.partition_point(|f| f.0 < n);
        if let Some(&(have, b)) = self.free.get(at) {
            if have <= n.saturating_mul(2).saturating_add(64) {
                self.free.remove(at);
                return Ok(b);
            }
        }
        if n > self.limit.saturating_sub(self.total) {
            self.trim();
            if n > self.limit.saturating_sub(self.total) {
                return Err(OVER);
            }
        }
        let new = k.alloc(n)?;
        self.total += K::len(&new);
        if let Some(b) = self.empty.pop() {
            self.bufs[b as usize] = new;
            return Ok(b);
        }
        self.bufs.push(new);
        self.sizes_hint();
        Ok((self.bufs.len() - 1) as u32)
    }

    /// Reserves the lists' memory along with the buffers', so that giving
    /// one back never allocates.
    fn sizes_hint(&mut self) {
        let n = self.bufs.len();
        self.free.reserve(n.saturating_sub(self.free.len()));
        self.empty.reserve(n.saturating_sub(self.empty.len()));
    }

    pub(super) fn give_len(&mut self, b: u32, n: usize) {
        let at = self.free.partition_point(|f| f.0 < n);
        self.free.insert(at, (n, b));
    }

    pub(super) fn get(&self, b: u32) -> &B {
        &self.bufs[b as usize]
    }

    pub(super) fn get_mut(&mut self, b: u32) -> &mut B {
        &mut self.bufs[b as usize]
    }

    pub(super) fn trim(&mut self) {
        while let Some((n, b)) = self.free.pop() {
            self.bufs[b as usize] = B::default();
            self.total -= n;
            self.empty.push(b);
        }
    }
}

impl Pool<Buf> {
    /// Takes back a buffer for reuse; a file's is dropped.
    pub(super) fn give(&mut self, b: u32) {
        let m = &mut self.bufs[b as usize];
        if let Buf::Map { .. } = m {
            *m = Buf::default();
            self.empty.push(b);
        } else {
            let n = Back::len(m);
            self.give_len(b, n);
        }
    }

    /// A buffer that is part of a file.
    pub(super) fn map(&mut self, m: Buf) -> u32 {
        if let Some(b) = self.empty.pop() {
            self.bufs[b as usize] = m;
            return b;
        }
        self.bufs.push(m);
        self.sizes_hint();
        (self.bufs.len() - 1) as u32
    }
}

// --- Plans ---

/// Where a value lies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Home {
    /// In the memory of a realized node.
    Leaf(u32),
    /// In a buffer of the run.
    Slot(u32),
}

struct Val {
    n: usize,
    home: Home,
    /// The last kernel that reads it, and the one that writes it.
    last: usize,
    def: usize,
    /// Whether it outlives the run.
    kept: bool,
}

/// Where a constant of the graph goes in the kernels.
#[derive(Clone, Copy)]
enum Hole {
    Operand {
        kernel: u32,
        instr: u32,
        which: u8,
    },
    /// The value of a fill, the background of an assembly, or the seed.
    Whole {
        kernel: u32,
    },
}

struct Step {
    k: Kernel,
    outs: [u32; MAX_OUTS],
    n_outs: usize,
    ins: Vec<u32>,
    /// Bit `i`: input `i` is the memory of output `own[i]`.
    owned: u32,
    own: [u8; MAX_INS],
}

#[derive(Default)]
struct Plan {
    hash: u64,
    key: Vec<u64>,
    used: u64,
    steps: Vec<Step>,
    vals: Vec<Val>,
    slots: Vec<usize>,
    holes: Vec<(u32, Hole)>,
    /// The realized local nodes and the values that become their memory.
    results: Vec<(u32, u32)>,
}

/// A plan and the nodes of the graph it computes.
#[derive(Default)]
pub(super) struct Recording {
    plan: Plan,
    nodes: Vec<u32>,
}

/// The plans made so far, and the scratch of finding them.
#[derive(Default)]
pub(super) struct Plans {
    list: Vec<Plan>,
    clock: u64,
    pub(super) made: u64,
    /// By graph node: needed, and its number among the needed.
    mark: Vec<bool>,
    local: Vec<u32>,
    /// The needed nodes.
    nodes: Vec<u32>,
    key: Vec<u64>,
    /// The buffer of each slot.
    bufs: Vec<u32>,
}

fn sizes(key: &mut Vec<u64>, s: &Dims) {
    key.push(s.rank() as u64);
    key.extend(s.as_slice().iter().map(|&d| d as u64));
}

fn hash(key: &[u64]) -> u64 {
    key.iter().fold(0x9E37_79B9_7F4A_7C15, |h: u64, &w| {
        (h.rotate_left(5) ^ w).wrapping_mul(0x517C_C1B7_2722_0A95)
    })
}

impl Plans {
    pub(super) fn len(&self) -> usize {
        self.list.len()
    }

    pub(super) fn realize<K: Backend>(
        &mut self,
        g: &mut Graph,
        pool: &mut Pool<K::Buffer>,
        backend: &K,
        targets: &[Lazy],
        assigns: &[(u32, u32)],
        eager: bool,
    ) -> Result<()> {
        self.walk(g, targets, assigns)?;
        if self.nodes.is_empty() {
            return Ok(());
        }
        self.key.push(u64::from(eager));
        let h = hash(&self.key);
        self.clock += 1;
        let at = match self
            .list
            .iter()
            .position(|p| p.hash == h && p.key == self.key)
        {
            Some(at) => at,
            None => {
                let mut p =
                    Compiler::new(g, &self.nodes, &self.local, targets, assigns).compile(eager)?;
                (p.hash, p.key) = (h, self.key.clone());
                self.made += 1;
                if self.list.len() >= MAX_PLANS {
                    let old = (0..self.list.len())
                        .min_by_key(|&i| self.list[i].used)
                        .unwrap_or(0);
                    self.list.swap_remove(old);
                }
                self.list.push(p);
                self.list.len() - 1
            }
        };
        let plan = &mut self.list[at];
        plan.used = self.clock;
        plan.fill(g, &self.nodes);
        plan.execute(g, &self.nodes, pool, backend, &mut self.bufs)
    }

    /// As [`realize`](Plans::realize), with a plan that is kept to compute
    /// the same nodes again.
    pub(super) fn record<K: Backend>(
        &mut self,
        g: &mut Graph,
        pool: &mut Pool<K::Buffer>,
        backend: &K,
        targets: &[Lazy],
        assigns: &[(u32, u32)],
        eager: bool,
    ) -> Result<Recording> {
        self.walk(g, targets, assigns)?;
        let mut plan = Plan::default();
        if !self.nodes.is_empty() {
            plan = Compiler::new(g, &self.nodes, &self.local, targets, assigns).compile(eager)?;
            self.made += 1;
        }
        plan.fill(g, &self.nodes);
        let nodes = self.nodes.clone();
        plan.execute(g, &nodes, pool, backend, &mut self.bufs)?;
        Ok(Recording { plan, nodes })
    }

    /// Computes the nodes of `r`, which must still be in `g`, from what
    /// the memory of the leaves holds now.
    pub(super) fn replay<K: Backend>(
        &mut self,
        g: &mut Graph,
        pool: &mut Pool<K::Buffer>,
        backend: &K,
        r: &Recording,
    ) -> Result<()> {
        if r.nodes.last().is_some_and(|&n| n as usize >= g.nodes.len()) {
            return Err(StatError::InvalidParameter("the recording was released"));
        }
        r.plan.execute(g, &r.nodes, pool, backend, &mut self.bufs)
    }

    /// Finds the nodes to compute, in graph order, and writes the key.
    fn walk(&mut self, g: &Graph, targets: &[Lazy], assigns: &[(u32, u32)]) -> Result<()> {
        self.nodes.clear();
        self.key.clear();
        self.mark.clear();
        self.mark.resize(g.nodes.len(), false);
        self.local.resize(g.nodes.len(), NONE);
        let mut top = 0;
        for t in targets {
            let r = g.real(t.i);
            if g.nodes[r as usize].buf == NONE {
                self.mark[r as usize] = true;
                top = top.max(r as usize + 1);
            }
        }
        for &(p, v) in assigns {
            for i in [p, g.real(v)] {
                self.mark[i as usize] = true;
                top = top.max(i as usize + 1);
            }
        }
        let mut low = top;
        for i in (0..top).rev() {
            if !self.mark[i] {
                continue;
            }
            low = i;
            let n = &g.nodes[i];
            if n.buf != NONE {
                continue;
            }
            for k in 0..n.nargs as usize {
                let s = g.real(g.src(n, k));
                if g.nodes[s as usize].written > n.born {
                    return Err(StatError::InvalidParameter(
                        "a tensor depends on memory that was written over after it was made",
                    ));
                }
                self.mark[s as usize] = true;
            }
        }
        let key = &mut self.key;
        for i in low..top {
            if !self.mark[i] {
                continue;
            }
            self.local[i] = self.nodes.len() as u32;
            self.nodes.push(i as u32);
            let n = &g.nodes[i];
            let (tag, x) = if n.buf == NONE { op_key(&n.op) } else { (0, 0) };
            key.push(tag << 40 | u64::from(x) << 8 | n.dtype.code());
            sizes(key, &n.shape);
            if n.buf != NONE {
                continue;
            }
            key.push(u64::from(n.nargs));
            for k in 0..n.nargs as usize {
                key.push(u64::from(self.local[g.real(g.src(n, k)) as usize]));
            }
            match n.op {
                Op::Permute(p) => key.push(u64::from_le_bytes(p)),
                Op::Shrink(at) => key.extend(g.corners[at as usize].iter().map(|&c| c as u64)),
                Op::Assemble { at, .. } => {
                    for c in &g.corners[at as usize..(at + n.nargs) as usize] {
                        key.extend(c.iter().map(|&c| c as u64));
                    }
                }
                Op::Slide { at, .. } => {
                    let w = &g.windows[at as usize];
                    key.extend([w.n, w.g, w.c, w.m].map(|v| v as u64));
                    for d in [w.k, w.stride, w.dil, w.pad, w.i, w.o] {
                        key.extend(d.map(|v| v as u64));
                    }
                }
                Op::Whole {
                    op: Whole::Attention(a) | Whole::AttentionGrad(a),
                    ..
                } => {
                    key.push(u64::from(a.scale.to_bits()) << 1 | u64::from(a.causal.is_some()));
                    key.push(a.causal.unwrap_or(0).cast_unsigned());
                    key.push(a.half.map_or(0, |b| 1 + u64::from(b)));
                }
                _ => {}
            }
        }
        key.push(u64::MAX);
        for t in targets {
            let r = g.real(t.i) as usize;
            if g.nodes[r].buf == NONE {
                key.push(u64::from(self.local[r]));
            }
        }
        key.push(u64::MAX);
        for &(p, v) in assigns {
            key.push(
                u64::from(self.local[p as usize]) << 32 | u64::from(self.local[g.real(v) as usize]),
            );
        }
        Ok(())
    }
}

/// A number for the kind of an operation, and what of it fits in 32 bits.
fn op_key(op: &Op) -> (u64, u32) {
    match *op {
        Op::Leaf => (1, 0),
        Op::Const(_) => (2, 0),
        Op::Elem(e) => (3, e as u32),
        Op::Reshape => (4, 0),
        Op::Expand => (5, 0),
        Op::Permute(_) => (6, 0),
        Op::Shrink(_) => (7, 0),
        Op::Flip(m) => (8, u32::from(m)),
        Op::Reduce { max, mask } => (9, u32::from(max) << 8 | u32::from(mask)),
        Op::MatMul => (10, 0),
        Op::QMatMul(exact) => (19, u32::from(exact)),
        Op::Decode => (20, 0),
        Op::Assemble { .. } => (11, 0),
        Op::Gather(a) => (12, u32::from(a)),
        Op::ScatterAdd(a) => (13, u32::from(a)),
        Op::Rand { normal, .. } => (14, u32::from(normal)),
        Op::Detach | Op::Act(_) | Op::Rule(_) | Op::Place(_) => (15, 0),
        Op::Scatter(a) => (17, u32::from(a)),
        Op::Whole { op, .. } => (18, op.key()),
        Op::Slide { kind, .. } => (16, kind as u32),
        Op::Take(a) => (21, u32::from(a)),
        Op::Put(a) => (22, u32::from(a)),
    }
}

impl Plan {
    /// Writes the graph's constants into the kernels.
    fn fill(&mut self, g: &Graph, nodes: &[u32]) {
        for &(l, hole) in &self.holes {
            let op = &g.nodes[nodes[l as usize] as usize].op;
            match hole {
                Hole::Operand {
                    kernel,
                    instr,
                    which,
                } => {
                    if let (Op::Const(v), KernelOp::Fused { code, .. }) =
                        (op, &mut self.steps[kernel as usize].k.op)
                    {
                        let i = &mut code[instr as usize];
                        *[&mut i.a, &mut i.b, &mut i.c][usize::from(which)] = Src::Const(*v);
                    }
                }
                Hole::Whole { kernel } => match (op, &mut self.steps[kernel as usize].k.op) {
                    (Op::Const(v), KernelOp::Fill(o)) => *o = *v,
                    (Op::Assemble { fill, .. }, KernelOp::Assemble { fill: o, .. }) => *o = *fill,
                    (Op::Slide { fill, .. }, KernelOp::Slide { fill: o, .. }) => *o = *fill,
                    (Op::Whole { seed, .. }, KernelOp::Whole { seed: o, .. }) => *o = *seed,
                    (Op::Rand { seed, .. }, KernelOp::Rand { seed: o, .. }) => *o = *seed,
                    _ => {}
                },
            }
        }
    }

    /// Takes the memory of the slots, runs the kernels, and gives the
    /// results their memory.
    fn execute<K: Backend>(
        &self,
        g: &mut Graph,
        nodes: &[u32],
        pool: &mut Pool<K::Buffer>,
        backend: &K,
        bufs: &mut Vec<u32>,
    ) -> Result<()> {
        bufs.clear();
        for &n in &self.slots {
            match pool.take(backend, n) {
                Ok(b) => bufs.push(b),
                Err(e) => {
                    for b in bufs.drain(..) {
                        let n = K::len(pool.get(b));
                        pool.give_len(b, n);
                    }
                    return Err(e);
                }
            }
        }
        let done = self.run(g, nodes, pool, backend, bufs);
        if done.is_err() {
            // What else the kernels found is not the next run's.
            let _ = backend.settle();
        }
        if done.is_ok() {
            g.clock += 1;
            let clock = g.clock;
            for &(l, v) in &self.results {
                let node = &mut g.nodes[nodes[l as usize] as usize];
                if node.buf != NONE {
                    node.written = clock;
                }
                if let Home::Slot(s) = self.vals[v as usize].home {
                    // The node's old memory, if any, goes back in the
                    // buffer's place.
                    std::mem::swap(&mut node.buf, &mut bufs[s as usize]);
                }
            }
        }
        for b in bufs.drain(..) {
            if b != NONE {
                let n = K::len(pool.get(b));
                pool.give_len(b, n);
            }
        }
        done
    }

    fn run<K: Backend>(
        &self,
        g: &Graph,
        nodes: &[u32],
        pool: &mut Pool<K::Buffer>,
        backend: &K,
        bufs: &[u32],
    ) -> Result<()> {
        let buf = |v: u32| match self.vals[v as usize].home {
            Home::Leaf(l) => g.nodes[nodes[l as usize] as usize].buf,
            Home::Slot(s) => bufs[s as usize],
        };
        for s in &self.steps {
            // Kernels before may have failed on a device that goes on, and
            // none after can.
            let over = |&v: &u32| matches!(self.vals[v as usize].home, Home::Leaf(_));
            if s.outs[..s.n_outs].iter().any(over) {
                backend.settle()?;
            }
            let mut outs: [K::Buffer; MAX_OUTS] = Default::default();
            for (o, &v) in outs.iter_mut().zip(&s.outs).take(s.n_outs) {
                *o = std::mem::take(pool.get_mut(buf(v)));
            }
            let none = K::Buffer::default();
            let arg = |i: usize| -> Arg<'_, K::Buffer> {
                if s.owned >> (i & 31) & 1 == 1 && i < MAX_INS {
                    Err(s.own[i])
                } else {
                    Ok(pool.get(buf(s.ins[i])))
                }
            };
            let done = if s.ins.len() <= MAX_INS {
                let mut ins: [Arg<'_, K::Buffer>; MAX_INS] = [Ok(&none); MAX_INS];
                for (i, a) in ins.iter_mut().enumerate().take(s.ins.len()) {
                    *a = arg(i);
                }
                backend.run(&s.k, &mut outs, s.n_outs, &ins[..s.ins.len()])
            } else {
                // Only an assembly of many parts has more inputs.
                let ins: Vec<_> = (0..s.ins.len())
                    .map(|i| Ok(pool.get(buf(s.ins[i]))))
                    .collect();
                backend.run(&s.k, &mut outs, s.n_outs, &ins)
            };
            for (o, &v) in outs.iter_mut().zip(&s.outs).take(s.n_outs) {
                *pool.get_mut(buf(v)) = std::mem::take(o);
            }
            done?;
        }
        backend.settle()
    }
}

// --- Compiling ---

/// Where the elements of a node are.
#[derive(Clone, Copy)]
enum Loc {
    /// Nowhere yet, or in a register of a program.
    Inner,
    Const,
    At(u32, View),
}

const MIXED: u32 = NONE - 1;

#[derive(Default)]
struct Group {
    /// Its nodes, last to first until fusion ends.
    nodes: Vec<u32>,
    /// Nodes it reads that are not (yet) its own.
    reads: Vec<u32>,
    stored: usize,
}

struct Compiler<'a> {
    g: &'a Graph,
    nodes: &'a [u32],
    local: &'a [u32],
    targets: Vec<u32>,
    assigns: Vec<(u32, u32)>,
    group: Vec<u32>,
    groups: Vec<Group>,
    stored: Vec<bool>,
    loc: Vec<Loc>,
    fills: Vec<(u32, u32)>,
    p: Plan,
}

impl<'a> Compiler<'a> {
    fn new(
        g: &'a Graph,
        nodes: &'a [u32],
        local: &'a [u32],
        targets: &[Lazy],
        assigns: &[(u32, u32)],
    ) -> Self {
        let mut t: Vec<u32> = targets
            .iter()
            .map(|t| g.real(t.i) as usize)
            .filter(|&r| g.nodes[r].buf == NONE)
            .map(|r| local[r])
            .collect();
        t.sort_unstable();
        t.dedup();
        let n = nodes.len();
        Self {
            g,
            nodes,
            local,
            targets: t,
            assigns: assigns
                .iter()
                .map(|&(p, v)| (local[p as usize], local[g.real(v) as usize]))
                .collect(),
            group: vec![NONE; n],
            groups: Vec::new(),
            stored: vec![false; n],
            loc: vec![Loc::Inner; n],
            fills: Vec::new(),
            p: Plan::default(),
        }
    }

    fn node(&self, l: u32) -> &'a super::graph::Node {
        &self.g.nodes[self.nodes[l as usize] as usize]
    }

    fn src(&self, l: u32, k: usize) -> u32 {
        self.local[self.g.real(self.g.src(self.node(l), k)) as usize]
    }

    fn is_const(&self, l: u32) -> bool {
        let n = self.node(l);
        n.buf == NONE && matches!(n.op, Op::Const(_))
    }

    fn elem(&self, l: u32) -> Option<EOp> {
        match (self.node(l).buf, self.node(l).op) {
            (NONE, Op::Elem(e)) => Some(e),
            _ => None,
        }
    }

    /// `eager`: a value may be computed over the tensor it is assigned to
    /// though a kernel after it can fail.
    fn compile(mut self, eager: bool) -> Result<Plan> {
        self.fuse();
        for l in 0..self.nodes.len() as u32 {
            self.emit(l)?;
        }
        self.claim();
        self.place(eager);
        Ok(self.p)
    }

    /// Splits the elementwise nodes into programs. Every reader of a node
    /// comes after it, so going back from the last node, all its readers
    /// are settled when a node's turn comes. A node joins a program only
    /// if everything that reads it is in it, so programs never wait for
    /// each other.
    fn fuse(&mut self) {
        let n = self.nodes.len();
        for &t in &self.targets {
            self.stored[t as usize] = true;
        }
        for &(_, v) in &self.assigns {
            self.stored[v as usize] = true;
        }
        // The program that reads a node, MIXED if not one program alone.
        let mut reader = vec![NONE; n];
        for l in (0..n as u32).rev() {
            let nargs = if self.node(l).buf == NONE {
                self.node(l).nargs as usize
            } else {
                0
            };
            if self.elem(l).is_none() {
                for k in 0..nargs {
                    reader[self.src(l, k) as usize] = MIXED;
                }
                continue;
            }
            let r = reader[l as usize];
            let mut fresh = [NONE; 3];
            for (k, f) in fresh.iter_mut().enumerate().take(nargs) {
                let s = self.src(l, k);
                *f = if self.is_const(s) { NONE } else { s };
            }
            let new = |g: &Group, f: &[u32; 3]| {
                (0..3)
                    .filter(|&k| {
                        f[k] != NONE && !f[..k].contains(&f[k]) && !g.reads.contains(&f[k])
                    })
                    .count()
            };
            let joins = (r as usize) < self.groups.len() && {
                let g = &self.groups[r as usize];
                g.reads.len() - 1 + new(g, &fresh) <= MAX_INS
                    && g.nodes.len() < MAX_PROGRAM
                    && (!self.stored[l as usize] || g.stored < MAX_OUTS)
            };
            let at = if joins {
                self.groups[r as usize].reads.retain(|&x| x != l);
                r
            } else {
                self.stored[l as usize] = true;
                self.groups.push(Group::default());
                self.groups.len() as u32 - 1
            };
            self.group[l as usize] = at;
            let g = &mut self.groups[at as usize];
            g.nodes.push(l);
            g.stored += usize::from(self.stored[l as usize]);
            for s in fresh {
                if s != NONE {
                    if !g.reads.contains(&s) {
                        g.reads.push(s);
                    }
                    let r = &mut reader[s as usize];
                    *r = if *r == NONE || *r == at { at } else { MIXED };
                }
            }
        }
        for g in &mut self.groups {
            g.nodes.reverse();
        }
    }

    fn val(&mut self, n: usize, home: Home) -> u32 {
        self.p.vals.push(Val {
            n,
            home,
            last: 0,
            def: usize::MAX,
            kept: false,
        });
        self.p.vals.len() as u32 - 1
    }

    /// Adds a kernel and returns its first output's value.
    fn step(&mut self, op: KernelOp, shape: Dims, reads: &[(u32, View)], n_outs: usize) -> u32 {
        let k = self.p.steps.len();
        let types = match &op {
            KernelOp::Fused { types, .. } => *types,
            KernelOp::Put { of, .. } => [*of; MAX_OUTS],
            _ => [DType::F32; MAX_OUTS],
        };
        let mut outs = [0; MAX_OUTS];
        for (o, t) in outs.iter_mut().zip(types).take(n_outs) {
            *o = self.val(words(t, shape.numel()), Home::Slot(NONE));
            let v = &mut self.p.vals[*o as usize];
            (v.def, v.last) = (k, k);
        }
        for r in reads {
            self.p.vals[r.0 as usize].last = k;
        }
        self.p.steps.push(Step {
            k: Kernel {
                id: KERNELS.fetch_add(1, Ordering::Relaxed),
                op,
                shape,
                views: reads.iter().map(|r| r.1).collect(),
            },
            outs,
            n_outs,
            ins: reads.iter().map(|r| r.0).collect(),
            owned: 0,
            own: [0; MAX_INS],
        });
        outs[0]
    }

    /// Copies the elements of a view into memory of their own.
    fn copy(&mut self, v: u32, view: View, from: DType) -> u32 {
        let op = if from.is_half() {
            KernelOp::Fused {
                code: vec![Instr::load(0, 0, from)],
                stores: [0; MAX_OUTS],
                types: [from; MAX_OUTS],
            }
        } else {
            KernelOp::Copy
        };
        let read = if from.is_half() {
            view.coalesce()
        } else {
            view
        };
        self.step(op, view.shape, &[(v, read)], 1)
    }

    fn hole(&mut self, l: u32) {
        self.p.holes.push((
            l,
            Hole::Whole {
                kernel: self.p.steps.len() as u32 - 1,
            },
        ));
    }

    /// Where a kernel reads node `l`; a constant becomes one element.
    fn read(&mut self, l: u32) -> (u32, View) {
        if let Loc::At(v, view) = self.loc[l as usize] {
            return (v, view);
        }
        let shape = self.node(l).shape;
        let view = View {
            shape,
            strides: [0; MAX_RANK],
            offset: 0,
        };
        if let Some(f) = self.fills.iter().find(|f| f.0 == l) {
            return (f.1, view);
        }
        let v = self.step(KernelOp::Fill(0.0), Dims::empty(), &[], 1);
        self.hole(l);
        self.fills.push((l, v));
        (v, view)
    }

    fn put(&mut self, l: u32, v: u32) {
        self.loc[l as usize] = Loc::At(v, View::contiguous(self.node(l).shape));
    }

    fn emit(&mut self, l: u32) -> Result<()> {
        let n = self.node(l);
        if n.buf != NONE {
            let v = self.val(words(n.dtype, n.shape.numel()), Home::Leaf(l));
            self.put(l, v);
            return Ok(());
        }
        match n.op {
            Op::Const(_) => self.loc[l as usize] = Loc::Const,
            Op::Elem(_) => {
                let g = self.group[l as usize] as usize;
                if self.groups[g].nodes.last() == Some(&l) {
                    let g = std::mem::take(&mut self.groups[g]);
                    self.program(&g)?;
                }
            }
            Op::Reshape | Op::Expand | Op::Permute(_) | Op::Shrink(_) | Op::Flip(_) => {
                let s = self.src(l, 0);
                let (v, view) = match self.loc[s as usize] {
                    Loc::At(v, view) => (v, view),
                    _ => self.read(s),
                };
                let moved = match n.op {
                    Op::Reshape => view.reshape(n.shape),
                    Op::Expand => Some(view.expand(n.shape)),
                    Op::Permute(p) => Some(view.permute(&p[..n.shape.rank()])),
                    Op::Shrink(at) => Some(view.shrink(&self.g.corners[at as usize], n.shape)),
                    Op::Flip(m) => Some(view.flip(m)),
                    _ => None,
                };
                match moved {
                    Some(m) => self.loc[l as usize] = Loc::At(v, m),
                    None => {
                        let c = self.copy(v, view, n.dtype);
                        self.put(l, c);
                    }
                }
            }
            Op::Reduce { max, mask } => {
                let r = self.read(self.src(l, 0));
                let int = n.dtype == DType::I32;
                let v = self.step(KernelOp::Reduce { max, int, mask }, n.shape, &[r], 1);
                self.put(l, v);
            }
            Op::MatMul => {
                let (a, b) = (self.read(self.src(l, 0)), self.read(self.src(l, 1)));
                let v = self.product(a, b, n.shape);
                self.put(l, v);
            }
            Op::QMatMul(_) | Op::Decode => {
                let last = self.src(l, n.nargs as usize - 1);
                let dtype = self.node(last).dtype;
                let w = self.read(last);
                let v = if let Op::QMatMul(exact) = n.op {
                    let mut x = self.read(self.src(l, 0));
                    if !x.1.is_contiguous() {
                        let s = x.1.shape;
                        x = (self.copy(x.0, x.1, DType::F32), View::contiguous(s));
                    }
                    let op = match dtype {
                        DType::Quant(q) => KernelOp::QMatMul(q, exact),
                        half => KernelOp::HMatMul(half),
                    };
                    self.step(op, n.shape, &[x, w], 1)
                } else if let DType::Quant(q) = dtype {
                    self.step(KernelOp::Decode(q), n.shape, &[w], 1)
                } else {
                    return Err(StatError::InvalidParameter("the tensor has another type"));
                };
                self.put(l, v);
            }
            Op::Assemble { at, .. } => {
                let mut reads = Vec::with_capacity(n.nargs as usize);
                for k in 0..n.nargs as usize {
                    reads.push(self.read(self.src(l, k)));
                }
                let starts = self.g.corners[at as usize..(at + n.nargs) as usize].to_vec();
                let v = self.step(KernelOp::Assemble { fill: 0.0, starts }, n.shape, &reads, 1);
                self.hole(l);
                self.put(l, v);
            }
            Op::Gather(axis) => {
                let r = [self.read(self.src(l, 0)), self.read(self.src(l, 1))];
                let v = self.step(
                    KernelOp::Gather {
                        axis: usize::from(axis),
                        from: self.node(self.src(l, 0)).dtype,
                    },
                    n.shape,
                    &r,
                    1,
                );
                self.put(l, v);
            }
            Op::Whole { op, .. } => {
                let mut reads = Vec::with_capacity(n.nargs as usize);
                for i in 0..op.inputs(n.nargs as usize) {
                    let s = self.src(l, i);
                    let (r, of) = (self.read(s), self.node(s).dtype);
                    reads.push(if r.1.is_contiguous() || op.mask() == Some(i) {
                        r
                    } else {
                        let c = self.copy(r.0, r.1, of);
                        (c, View::contiguous(r.1.shape))
                    });
                }
                let fft = match op {
                    Whole::Fft { .. } => {
                        let r = n.shape.rank();
                        Some(Arc::new(Fft::new(n.shape[r - 2].max(1))?))
                    }
                    _ => None,
                };
                let op = KernelOp::Whole { op, seed: 0, fft };
                let v = self.step(op, n.shape, &reads, 1);
                self.hole(l);
                self.put(l, v);
            }
            Op::ScatterAdd(axis) | Op::Scatter(axis) => {
                let r = [
                    self.read(self.src(l, 0)),
                    self.read(self.src(l, 1)),
                    self.read(self.src(l, 2)),
                ];
                let int = n.dtype == DType::I32;
                let axis = usize::from(axis);
                let op = if matches!(n.op, Op::Scatter(_)) {
                    KernelOp::Scatter { axis }
                } else {
                    KernelOp::ScatterAdd { axis, int }
                };
                let v = self.step(op, n.shape, &r, 1);
                self.put(l, v);
            }
            Op::Take(axis) | Op::Put(axis) => {
                let mut reads = [(0, View::contiguous(Dims::empty())); 3];
                let k = n.nargs as usize;
                for (i, r) in reads.iter_mut().enumerate().take(k) {
                    let s = self.src(l, i);
                    let of = self.node(s).dtype;
                    *r = self.read(s);
                    if !r.1.is_contiguous() || of.is_half() && r.1.offset & 1 == 1 {
                        *r = (self.copy(r.0, r.1, of), View::contiguous(r.1.shape));
                    }
                }
                let axis = usize::from(axis);
                let from = self.node(self.src(l, 0)).dtype;
                let op = match n.op {
                    Op::Take(_) => KernelOp::Take { axis, from },
                    _ => KernelOp::Put { axis, of: n.dtype },
                };
                let v = self.step(op, n.shape, &reads[..k], 1);
                self.put(l, v);
            }
            Op::Slide { kind, at, .. } => {
                let mut reads = [(0, View::contiguous(Dims::empty())); 2];
                let k = (n.nargs as usize).min(2);
                for (i, r) in reads.iter_mut().enumerate().take(k) {
                    *r = self.read(self.src(l, i));
                    if !r.1.is_contiguous() {
                        let c = self.step(KernelOp::Copy, r.1.shape, &[*r], 1);
                        *r = (c, View::contiguous(r.1.shape));
                    }
                }
                let op = KernelOp::Slide {
                    kind,
                    cv: self.g.windows[at as usize],
                    fill: 0.0,
                };
                let v = self.step(op, n.shape, &reads[..k], 1);
                self.hole(l);
                self.put(l, v);
            }
            Op::Rand { normal, .. } => {
                let v = self.step(KernelOp::Rand { seed: 0, normal }, n.shape, &[], 1);
                self.hole(l);
                self.put(l, v);
            }
            Op::Leaf | Op::Detach | Op::Act(_) | Op::Rule(_) | Op::Place(_) => {
                return Err(StatError::InvalidParameter("the tensor has no memory"));
            }
        }
        Ok(())
    }

    /// A matrix product; a stack of matrices times one matrix is one
    /// product of a taller matrix.
    fn product(&mut self, a: (u32, View), b: (u32, View), shape: Dims) -> u32 {
        let r = shape.rank();
        let one = (0..r - 2).all(|i| b.1.strides[i] == 0 || shape[i] == 1);
        if r > 2 && one && shape.numel() > 0 {
            let (k, n) = (a.1.shape[r - 1], shape[r - 1]);
            let rows = shape.numel() / n;
            let pair = |x: usize, y: usize| {
                let mut d = Dims::empty();
                d.push(x);
                d.push(y);
                d
            };
            if let (Some(va), true) = (a.1.reshape(pair(rows, k)), k > 0) {
                let mut vb = View {
                    shape: pair(k, n),
                    strides: [0; MAX_RANK],
                    offset: b.1.offset,
                };
                (vb.strides[0], vb.strides[1]) = (b.1.strides[r - 2], b.1.strides[r - 1]);
                return self.step(KernelOp::MatMul, pair(rows, n), &[(a.0, va), (b.0, vb)], 1);
            }
        }
        self.step(KernelOp::MatMul, shape, &[a, b], 1)
    }

    /// Compiles a program to instructions and gives its values registers.
    fn program(&mut self, g: &Group) -> Result<()> {
        const FULL: StatError = StatError::InvalidParameter("the program needs too many registers");
        let shape = self.node(g.nodes[0]).shape;
        // The distinct inputs, and the last position that reads each.
        let mut ins: Vec<(u32, View)> = Vec::new();
        let mut types: Vec<DType> = Vec::new();
        let mut last_in: Vec<usize> = Vec::new();
        let mut last = vec![0usize; g.nodes.len()];
        let mut args: Vec<[Option<std::result::Result<usize, usize>>; 3]> =
            Vec::with_capacity(g.nodes.len());
        for (at, &l) in g.nodes.iter().enumerate() {
            let mut a = [None; 3];
            for (k, a) in a.iter_mut().enumerate().take(self.node(l).nargs as usize) {
                let s = self.src(l, k);
                if self.is_const(s) {
                    continue;
                }
                if let Ok(m) = g.nodes.binary_search(&s) {
                    last[m] = at;
                    *a = Some(Ok(m));
                    continue;
                }
                let Loc::At(v, view) = self.loc[s as usize] else {
                    return Err(StatError::InvalidParameter(
                        "a program reads a value that was not computed",
                    ));
                };
                let r = (v, view.coalesce());
                let i = ins.iter().position(|x| *x == r).unwrap_or_else(|| {
                    ins.push(r);
                    types.push(self.node(s).dtype);
                    last_in.push(0);
                    ins.len() - 1
                });
                last_in[i] = at;
                *a = Some(Err(i));
            }
            args.push(a);
        }
        for (at, &l) in g.nodes.iter().enumerate() {
            if self.stored[l as usize] {
                last[at] = usize::MAX;
            }
        }
        // Registers used so far, and those free again.
        let mut next = 0u8;
        let mut spare: Vec<u8> = Vec::new();
        let mut take = |spare: &mut Vec<u8>| -> Result<u8> {
            if let Some(r) = spare.pop() {
                return Ok(r);
            }
            if usize::from(next) >= REGS {
                return Err(FULL);
            }
            next += 1;
            Ok(next - 1)
        };
        let kernel = self.p.steps.len() as u32;
        let mut code: Vec<Instr> = Vec::new();
        let (mut reg, mut in_reg) = (vec![0u8; g.nodes.len()], vec![u8::MAX; ins.len()]);
        for (at, &l) in g.nodes.iter().enumerate() {
            let mut srcs = [Src::Const(0.0); 3];
            for (k, s) in srcs.iter_mut().enumerate() {
                *s = match args[at][k] {
                    None => continue,
                    Some(Ok(m)) => Src::Reg(reg[m]),
                    Some(Err(i)) if ins[i].1.is_contiguous() && !types[i].is_half() => {
                        Src::In(i as u8)
                    }
                    Some(Err(i)) => {
                        if in_reg[i] == u8::MAX {
                            let r = take(&mut spare)?;
                            in_reg[i] = r;
                            code.push(Instr::load(r, i as u8, types[i]));
                        }
                        Src::Reg(in_reg[i])
                    }
                };
            }
            let dst = take(&mut spare)?;
            reg[at] = dst;
            for a in args[at].iter().flatten() {
                match *a {
                    Ok(m) if last[m] == at => {
                        spare.push(reg[m]);
                        last[m] = usize::MAX;
                    }
                    Err(i) if last_in[i] == at && in_reg[i] != u8::MAX => {
                        spare.push(in_reg[i]);
                        last_in[i] = usize::MAX;
                    }
                    _ => {}
                }
            }
            for k in 0..self.node(l).nargs as usize {
                if self.is_const(self.src(l, k)) {
                    let hole = Hole::Operand {
                        kernel,
                        instr: code.len() as u32,
                        which: k as u8,
                    };
                    self.p.holes.push((self.src(l, k), hole));
                }
            }
            let op = self.elem(l).unwrap_or(EOp::Load);
            code.push(Instr {
                op,
                dst,
                a: srcs[0],
                b: srcs[1],
                c: srcs[2],
            });
        }
        let (mut stores, mut n_outs) = ([0; MAX_OUTS], 0);
        let mut kinds = [DType::F32; MAX_OUTS];
        for (at, &l) in g.nodes.iter().enumerate() {
            if self.stored[l as usize] {
                stores[n_outs] = reg[at];
                kinds[n_outs] = self.node(l).dtype;
                n_outs += 1;
            }
        }
        let op = KernelOp::Fused {
            code,
            stores,
            types: kinds,
        };
        self.step(op, shape, &ins, n_outs);
        let outs = self.p.steps[kernel as usize].outs;
        let mut o = 0;
        for &l in &g.nodes {
            if self.stored[l as usize] {
                self.put(l, outs[o]);
                o += 1;
            }
        }
        Ok(())
    }

    /// Gives every target and assigned value memory of its own.
    fn claim(&mut self) {
        for i in 0..self.targets.len() {
            let t = self.targets[i];
            self.keep(t, t);
        }
        for i in 0..self.assigns.len() {
            let (p, v) = self.assigns[i];
            self.keep(p, v);
        }
    }

    /// Makes a value that holds node `l` the memory of node `to`.
    fn keep(&mut self, to: u32, l: u32) {
        let (shape, dtype) = (self.node(l).shape, self.node(l).dtype);
        let v = match self.loc[l as usize] {
            Loc::At(v, view)
                if view.is_contiguous()
                    && view.offset == 0
                    && self.p.vals[v as usize].home == Home::Slot(NONE)
                    && self.p.vals[v as usize].n == words(dtype, shape.numel())
                    && !self.p.vals[v as usize].kept =>
            {
                v
            }
            Loc::At(v, view) => self.copy(v, view, dtype),
            _ => {
                let v = self.step(KernelOp::Fill(0.0), shape, &[], 1);
                self.hole(l);
                v
            }
        };
        self.p.vals[v as usize].kept = true;
        self.p.results.push((to, v));
    }

    fn fallible(k: &KernelOp) -> bool {
        match k {
            // A product may find no memory for its panels.
            KernelOp::Gather { .. }
            | KernelOp::Take { .. }
            | KernelOp::ScatterAdd { .. }
            | KernelOp::Scatter { .. }
            | KernelOp::Whole { .. }
            | KernelOp::MatMul
            | KernelOp::QMatMul(..)
            | KernelOp::HMatMul(_)
            | KernelOp::Decode(_)
            | KernelOp::Slide { .. } => true,
            KernelOp::Fused { code, .. } => code.iter().any(|i| i.op == EOp::ModI),
            _ => false,
        }
    }

    /// Gives every value its memory.
    fn place(&mut self, eager: bool) {
        let Plan {
            steps,
            vals,
            slots,
            results,
            holes,
            ..
        } = &mut self.p;
        // Assigned values written straight over the tensors they replace:
        // nothing may read the old value later, or fail after the write.
        let safe = steps
            .iter()
            .rposition(|s| !eager && Self::fallible(&s.k.op))
            .map_or(0, |i| i + 1);
        for &(to, v) in results.iter() {
            if self.g.nodes[self.nodes[to as usize] as usize].buf == NONE {
                continue;
            }
            let Loc::At(old, _) = self.loc[to as usize] else {
                continue;
            };
            let def = vals[v as usize].def;
            if def < safe || vals[old as usize].home != Home::Leaf(to) {
                continue;
            }
            let used = steps
                .iter()
                .enumerate()
                .skip(def)
                .any(|(i, s)| i > def && s.ins.contains(&old));
            if !used && own(steps, holes, def, v, old) {
                vals[v as usize].home = Home::Leaf(to);
            }
        }
        let mut free: Vec<u32> = Vec::new();
        for k in 0..steps.len() {
            let mut given = [NONE; MAX_OUTS];
            for o in 0..steps[k].n_outs {
                let v = steps[k].outs[o];
                if vals[v as usize].home != Home::Slot(NONE) {
                    continue;
                }
                let n = vals[v as usize].n;
                if vals[v as usize].kept {
                    slots.push(n);
                    vals[v as usize].home = Home::Slot(slots.len() as u32 - 1);
                    continue;
                }
                // The memory of an input that dies here, in place.
                let mut from = NONE;
                for i in 0..steps[k].ins.len() {
                    let x = steps[k].ins[i];
                    let u = &vals[x as usize];
                    let dies =
                        u.last == k && !u.kept && u.n == n && matches!(u.home, Home::Slot(_));
                    if dies && !given.contains(&x) && own(steps, holes, k, v, x) {
                        from = x;
                        break;
                    }
                }
                if from != NONE {
                    given[o] = from;
                    vals[v as usize].home = vals[from as usize].home;
                    continue;
                }
                // The smallest free memory that fits, else the largest,
                // which grows.
                let best = (0..free.len()).min_by_key(|&i| {
                    let s = slots[free[i] as usize];
                    (s < n, if s < n { usize::MAX - s } else { s })
                });
                let slot = match best {
                    Some(i) => free.swap_remove(i),
                    None => {
                        slots.push(n);
                        slots.len() as u32 - 1
                    }
                };
                slots[slot as usize] = slots[slot as usize].max(n);
                vals[v as usize].home = Home::Slot(slot);
            }
            let s = &steps[k];
            for (i, &x) in s.ins.iter().chain(&s.outs[..s.n_outs]).enumerate() {
                let u = &vals[x as usize];
                let again = s
                    .ins
                    .iter()
                    .chain(&s.outs[..s.n_outs])
                    .take(i)
                    .any(|&y| y == x);
                if let (Home::Slot(h), true) = (
                    u.home,
                    u.last == k && !u.kept && !again && !given.contains(&x),
                ) {
                    free.push(h);
                }
            }
        }
    }
}

/// Lets step `k` compute output value `v` in the memory of its input value
/// `x`, if it can: only a program that reads `x` in order, element by
/// element. Says whether it does.
fn own(steps: &mut [Step], holes: &mut [(u32, Hole)], k: usize, v: u32, x: u32) -> bool {
    let s = &mut steps[k];
    let Some(o) = s.outs[..s.n_outs].iter().position(|&y| y == v) else {
        return false;
    };
    let reads: Vec<usize> = (0..s.ins.len()).filter(|&i| s.ins[i] == x).collect();
    if reads.is_empty() {
        return true;
    }
    let [i] = reads[..] else { return false };
    let view = &s.k.views[i];
    if !view.is_contiguous() || view.offset != 0 || view.shape.numel() != s.k.shape.numel() {
        return false;
    }
    let code = match &mut s.k.op {
        KernelOp::Fused { code, .. } => code,
        KernelOp::Put { .. } if i == 0 => {
            s.own[0] = 0;
            s.owned = 1;
            return true;
        }
        _ => return false,
    };
    // A half type is read into a register already.
    let loads = |c: &Instr| matches!(c.op, EOp::LoadB | EOp::LoadH) && c.a == Src::In(i as u8);
    if code.iter().any(loads) {
        if s.owned >> i & 1 == 1 {
            return false;
        }
        s.own[i] = o as u8;
        s.owned |= 1 << i;
        return true;
    }
    // It is loaded before the output is stored, chunk by chunk, into a
    // register of its own.
    let r = code
        .iter()
        .map(|c| usize::from(c.dst) + 1)
        .max()
        .unwrap_or(0);
    if r >= REGS || s.owned >> i & 1 == 1 {
        return false;
    }
    s.own[i] = o as u8;
    s.owned |= 1 << i;
    for c in code.iter_mut() {
        for a in [&mut c.a, &mut c.b, &mut c.c] {
            if *a == Src::In(i as u8) {
                *a = Src::Reg(r as u8);
            }
        }
    }
    code.insert(0, Instr::load(r as u8, i as u8, DType::F32));
    for (_, h) in holes {
        if let Hole::Operand { kernel, instr, .. } = h {
            *instr += u32::from(*kernel as usize == k);
        }
    }
    true
}

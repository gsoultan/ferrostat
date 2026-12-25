//! From a graph over a whole mesh to the graph each device computes.
//!
//! Every operation has a rule that says which layouts of its sources let
//! the devices compute their parts of the result alone, and how the
//! result then lies. Where a source lies otherwise, its elements are
//! moved: cut on the device if it holds enough of them, or by a [`Move`]
//! between the devices. Moves split the computation into stages; those
//! that do not wait for each other run in one.

use super::eval::EOp;
use super::graph::{bad, DType, Engine, Graph, Lazy, Op, NONE};
use super::layout::{Cut, Layout, Lists, WHOLE};
use super::reshard::{Grid, Move};
use super::view::{Dims, MAX_RANK};
use super::whole::Whole;
use super::window::Slide;
use crate::error::{Result, StatError};

/// A tensor's version on the devices: the same node of each one's graph.
#[derive(Clone, Copy)]
struct Made {
    lay: Layout,
    at: u32,
    /// The version of the same tensor made before it.
    next: u32,
}

/// A computation of the whole mesh, by device.
#[derive(Default, Debug)]
pub(super) struct Steps {
    /// Nodes of the mesh with memory on the devices, and those of these.
    pub(super) leaves: Vec<(u32, u32)>,
    /// Nodes with memory of the mesh's own graph, to copy to the devices.
    pub(super) copies: Vec<(u32, u32)>,
    /// The nodes to compute in each stage, the last with the assigns.
    pub(super) stages: Vec<Vec<u32>>,
    /// What moves after a stage: its number, the source and the result.
    pub(super) moves: Vec<(usize, Move, u32, u32)>,
    pub(super) targets: Vec<(u32, u32, Layout)>,
    pub(super) assigns: Vec<(u32, u32)>,
}

pub(super) struct Lower<'a> {
    pub(super) g: &'a Graph,
    pub(super) shards: &'a mut [Engine],
    pub(super) grid: Grid,
    pub(super) lists: &'a mut Lists,
    /// The layout of a node that has memory on the devices.
    pub(super) home: &'a dyn Fn(u32) -> Option<(Layout, u64)>,
    first: Vec<u32>,
    made: Vec<Made>,
    /// How often each node is read.
    uses: Vec<u32>,
    packs: Vec<Vec<(Dims, Layout)>>,
    /// The stage of each node of the devices.
    depth: Vec<u32>,
    out: Steps,
}

/// The node that `i` is another name of; a constraint is a node itself.
pub(super) fn real(g: &Graph, mut i: u32) -> u32 {
    while g.nodes[i as usize].op.is_alias() && !matches!(g.nodes[i as usize].op, Op::Place(_)) {
        i = g.src(&g.nodes[i as usize], 0);
    }
    i
}

/// Whether an operation may fail for what its sources hold.
fn risky(op: &Op) -> bool {
    match op {
        Op::Gather(_) | Op::Scatter(_) | Op::ScatterAdd(_) | Op::Whole { .. } => true,
        Op::Elem(e) => matches!(e, EOp::ModI),
        _ => false,
    }
}

fn numel(d: &[usize]) -> usize {
    d.iter().product()
}

/// The dimensions of `s` with one more or changed.
fn dims(s: &[usize]) -> Result<Dims> {
    Dims::new(s)
}

impl<'a> Lower<'a> {
    pub(super) fn new(
        g: &'a Graph,
        shards: &'a mut [Engine],
        grid: Grid,
        lists: &'a mut Lists,
        home: &'a dyn Fn(u32) -> Option<(Layout, u64)>,
    ) -> Self {
        let n = g.nodes.len();
        Self {
            g,
            shards,
            grid,
            lists,
            home,
            first: vec![NONE; n],
            made: Vec::new(),
            uses: vec![0; n],
            packs: Vec::new(),
            depth: Vec::new(),
            out: Steps::default(),
        }
    }

    /// Builds the graphs that compute `targets` and `assigns` on the
    /// devices.
    pub(super) fn build(mut self, targets: &[Lazy], assigns: &[(u32, u32)]) -> Result<Steps> {
        let g = self.g;
        let mut need = vec![false; g.nodes.len()];
        let mut top = 0;
        let ends = targets.iter().map(|t| real(g, t.i));
        for i in ends.chain(assigns.iter().map(|a| real(g, a.1))) {
            need[i as usize] = true;
            self.uses[i as usize] += 1;
            top = top.max(i as usize + 1);
        }
        for i in (0..top).rev() {
            let n = &g.nodes[i];
            if !need[i] || n.buf != NONE || (self.home)(i as u32).is_some() {
                continue;
            }
            for k in 0..n.nargs as usize {
                let s = real(g, g.src(n, k));
                let src = &g.nodes[s as usize];
                let written = (self.home)(s).map_or(src.written, |h| h.1);
                if written > n.born {
                    return bad(
                        "a tensor depends on memory that was written over after it was made",
                    );
                }
                need[s as usize] = true;
                self.uses[s as usize] += 1;
            }
        }
        let mut danger = false;
        for i in (0..top).filter(|&i| need[i]) {
            let made = self.lower(i as u32)?;
            danger |= risky(&g.nodes[i].op) && g.nodes[i].buf == NONE;
            self.keep(i as u32, made);
            // Read twice, it is added up once.
            let l = made.0;
            if l.partial != 0 && self.uses[i] > 1 {
                let at = self.shift(made.1, g.nodes[i].shape, l, l.clean())?;
                self.keep(i as u32, (l.clean(), at));
                // The one found first.
                self.made[self.first[i] as usize].next = NONE;
            }
        }
        self.finish(targets, assigns, danger)
    }

    fn finish(mut self, targets: &[Lazy], assigns: &[(u32, u32)], danger: bool) -> Result<Steps> {
        for t in targets {
            let i = real(self.g, t.i);
            let had = self.g.nodes[i as usize].buf != NONE || (self.home)(i).is_some();
            if had || self.out.targets.iter().any(|t| t.0 == i) {
                continue;
            }
            let n = self.g.nodes[i as usize];
            let lay = self.lay(i);
            let lay = if lay.pack == 0 {
                lay.clean()
            } else {
                Layout::COPY
            };
            let mut at = self.want(i, lay)?;
            let leaf = matches!(self.shards[0].g.nodes[at as usize].op, Op::Leaf);
            if leaf || self.out.targets.iter().any(|t| t.1 == at) {
                // Memory of its own.
                let s = self.grid.local(&n.shape, &lay);
                at = self.emit(Op::Reshape, n.dtype, s, &[at])?;
            }
            self.out.targets.push((i, at, lay));
        }
        for &(p, v) in assigns {
            let Some((lay, _)) = (self.home)(p) else {
                return bad("the tensor has no memory yet: realize it first");
            };
            let to = if self.first[p as usize] == NONE {
                let made = self.lower(p)?;
                self.keep(p, made);
                made.1
            } else {
                self.base(p).at
            };
            let v = self.want(real(self.g, v), lay)?;
            self.out.assigns.push((to, v));
        }
        let ends = self.out.targets.iter().map(|t| t.1);
        let ends: Vec<u32> = ends.chain(self.out.assigns.iter().map(|a| a.1)).collect();
        let last = (self.out.moves.iter().map(|m| m.0 + 1).max()).unwrap_or(0);
        let mut stages = vec![Vec::new(); last + 1];
        for m in &self.out.moves {
            stages[m.0].push(m.2);
        }
        // What a later stage reads is kept.
        let g = &self.shards[0].g;
        for (i, n) in g.nodes.iter().enumerate() {
            for k in 0..n.nargs as usize {
                let mut s = g.src(n, k);
                if self.depth[s as usize] == self.depth[i] {
                    continue;
                }
                while matches!(
                    g.nodes[s as usize].op,
                    Op::Reshape | Op::Expand | Op::Permute(_) | Op::Shrink(_) | Op::Flip(_)
                ) {
                    s = g.src(&g.nodes[s as usize], 0);
                }
                if !matches!(g.nodes[s as usize].op, Op::Leaf | Op::Const(_)) {
                    stages[self.depth[s as usize] as usize].push(s);
                }
            }
        }
        stages[last].extend(self.out.targets.iter().map(|t| t.1));
        if danger && !self.out.assigns.is_empty() {
            // Everything that can fail comes before the first write.
            let values = self.out.assigns.iter().map(|a| a.1);
            let g = &self.shards[0].g;
            let new = values.filter(|&v| !matches!(g.nodes[v as usize].op, Op::Leaf));
            stages[last].extend(new);
            stages.push(Vec::new());
        }
        debug_assert!(ends
            .iter()
            .all(|&e| self.depth[e as usize] as usize <= last));
        for s in &mut stages {
            s.sort_unstable();
            s.dedup();
        }
        self.out.stages = stages;
        Ok(self.out)
    }

    // --- Nodes of the devices ---

    fn keep(&mut self, i: u32, (lay, at): (Layout, u32)) {
        let next = self.first[i as usize];
        self.made.push(Made { lay, at, next });
        self.first[i as usize] = self.made.len() as u32 - 1;
    }

    /// The version its rule made.
    fn base(&self, i: u32) -> Made {
        let mut m = self.made[self.first[i as usize] as usize];
        while m.next != NONE {
            m = self.made[m.next as usize];
        }
        m
    }

    fn lay(&self, i: u32) -> Layout {
        self.base(i).lay
    }

    /// Records the same operation on every device.
    fn emit(&mut self, op: Op, dtype: DType, shape: Dims, args: &[u32]) -> Result<u32> {
        let depth = args.iter().map(|&a| self.depth[a as usize]).max();
        self.emit_at(op, dtype, shape, args, depth.unwrap_or(0))
    }

    fn emit_at(
        &mut self,
        op: Op,
        dtype: DType,
        shape: Dims,
        args: &[u32],
        depth: u32,
    ) -> Result<u32> {
        for e in self.shards.iter_mut() {
            e.record_ids(op, dtype, shape, args)?;
        }
        self.depth.push(depth);
        Ok(self.depth.len() as u32 - 1)
    }

    fn corner(&mut self, c: &[usize]) -> Result<u32> {
        let mut at = 0;
        for e in self.shards.iter_mut() {
            at = e.corner(c)?;
        }
        Ok(at)
    }

    fn shrink(&mut self, at: u32, start: &[usize], shape: Dims) -> Result<u32> {
        let n = self.shards[0].g.nodes[at as usize];
        if n.shape == shape {
            return Ok(at);
        }
        let c = self.corner(start)?;
        self.emit(Op::Shrink(c), n.dtype, shape, &[at])
    }

    fn reshaped(&mut self, at: u32, shape: Dims) -> Result<u32> {
        let n = self.shards[0].g.nodes[at as usize];
        if n.shape == shape {
            return Ok(at);
        }
        self.emit(Op::Reshape, n.dtype, shape, &[at])
    }

    /// A tensor of `shape` that lies as `from` says, laid out as `to`.
    fn shift(&mut self, at: u32, shape: Dims, from: Layout, to: Layout) -> Result<u32> {
        if from == to {
            return Ok(at);
        }
        if from.holds(&to) {
            return self.cut(at, shape, from, to);
        }
        let n = self.shards[0].g.nodes[at as usize];
        if let DType::Quant(_) = n.dtype {
            return bad("quantized weights are whole on every device");
        }
        // Halves lie two in a word: they travel as 32-bit floats.
        let half = n.dtype.is_half();
        let dtype = if half { DType::F32 } else { n.dtype };
        let at = if half {
            self.emit(Op::Elem(EOp::Widen), DType::F32, n.shape, &[at])?
        } else {
            at
        };
        let m = Move::new(self.lists, &self.grid, &shape, dtype, from, to);
        let stage = self.depth[at as usize];
        let s = self.grid.local(&shape, &to);
        let y = self.emit_at(Op::Leaf, dtype, s, &[], stage + 1)?;
        self.out.moves.push((stage as usize, m, at, y));
        match n.dtype {
            DType::BF16 => self.emit(Op::Elem(EOp::RoundB), n.dtype, s, &[y]),
            DType::F16 => self.emit(Op::Elem(EOp::RoundH), n.dtype, s, &[y]),
            _ => Ok(y),
        }
    }

    /// Cuts each device's part of `to` out of what it holds.
    fn cut(&mut self, mut at: u32, shape: Dims, from: Layout, to: Layout) -> Result<u32> {
        let dtype = self.shards[0].g.nodes[at as usize].dtype;
        if let DType::Quant(_) = dtype {
            return bad("quantized weights are whole on every device");
        }
        for d in 0..shape.rank() {
            let c = to.cut[d];
            if c == from.cut[d] {
                continue;
            }
            let (axis, n) = (usize::from(c.axis), shape[d]);
            let p = self.grid.size[axis];
            let have = self.shards[0].g.nodes[at as usize].shape;
            let r = have.rank();
            let k = Lists::equal(c.sec);
            if let (Some(k), true) = (k, k == Some(1) || r < MAX_RANK) {
                // One block, or one of each section.
                let len = n / k / p;
                let (mut s, q) = if k == 1 {
                    (have, d)
                } else {
                    let mut s = have.as_slice()[..d].to_vec();
                    s.extend([k, n / k]);
                    s.extend(&have.as_slice()[d + 1..]);
                    (dims(&s)?, d + 1)
                };
                at = self.reshaped(at, s)?;
                s.set(q, len);
                let mut corner = 0;
                for (rank, e) in self.shards.iter_mut().enumerate() {
                    let mut c = [0; MAX_RANK];
                    c[q] = self.grid.coord(rank, axis) * len;
                    corner = e.corner(&c)?;
                }
                at = self.emit(Op::Shrink(corner), dtype, s, &[at])?;
                let mut s = have;
                s.set(d, n / p);
                at = self.reshaped(at, s)?;
                continue;
            }
            let mut secs = Vec::new();
            self.lists.each(c.sec, n, |a, l| secs.push((a, l)));
            let mut parts = Vec::with_capacity(secs.len());
            let mut s = have;
            for &(a, l) in &secs {
                let len = l / p;
                let mut corner = 0;
                for (rank, e) in self.shards.iter_mut().enumerate() {
                    let mut c = [0; MAX_RANK];
                    c[d] = a + self.grid.coord(rank, axis) * len;
                    corner = e.corner(&c)?;
                }
                s.set(d, len);
                parts.push(self.emit(Op::Shrink(corner), dtype, s, &[at])?);
            }
            s.set(d, n / p);
            let corners = (secs.iter().map(|&(a, _)| {
                let mut c = [0; MAX_RANK];
                c[d] = a / p;
                c
            }))
            .collect::<Vec<_>>();
            at = self.assemble(dtype, s, 0.0, &parts, &corners)?;
        }
        Ok(at)
    }

    fn assemble(
        &mut self,
        dtype: DType,
        shape: Dims,
        fill: f32,
        parts: &[u32],
        corners: &[[usize; MAX_RANK]],
    ) -> Result<u32> {
        let half = dtype.is_half();
        let wide: Vec<u32> = if half {
            // As the engine does: it assembles 32-bit elements.
            let one = |&p: &u32| {
                let s = self.shards[0].g.nodes[p as usize].shape;
                self.emit(Op::Elem(EOp::Widen), DType::F32, s, &[p])
            };
            parts.iter().map(one).collect::<Result<_>>()?
        } else {
            parts.to_vec()
        };
        let mut first = NONE;
        for c in corners {
            let at = self.corner(c)?;
            first = first.min(at);
        }
        let op = Op::Assemble { at: first, fill };
        let kind = if half { DType::F32 } else { dtype };
        let y = self.emit(op, kind, shape, &wide)?;
        match dtype {
            DType::BF16 => self.emit(Op::Elem(EOp::RoundB), dtype, shape, &[y]),
            DType::F16 => self.emit(Op::Elem(EOp::RoundH), dtype, shape, &[y]),
            _ => Ok(y),
        }
    }

    // --- Sources ---

    /// The version of node `i` that lies as `to`.
    fn want(&mut self, i: u32, to: Layout) -> Result<u32> {
        let n = self.g.nodes[i as usize];
        let mut m = self.first[i as usize];
        let mut near = None;
        while m != NONE {
            let v = self.made[m as usize];
            if v.lay == to {
                return Ok(v.at);
            }
            if v.lay.holds(&to) {
                near = near.or(Some(v));
            }
            m = v.next;
        }
        let at = if let (Op::Const(_), NONE) = (n.op, n.buf) {
            let s = self.grid.local(&n.shape, &to);
            self.emit(n.op, n.dtype, s, &[])?
        } else if let Some(v) = near {
            self.cut(v.at, n.shape, v.lay, to)?
        } else {
            let v = self.base(i);
            if v.lay.pack != 0 {
                self.unpack(i, v)?
            } else if let Some(at) = self.before(i, v, to)? {
                at
            } else {
                self.shift(v.at, n.shape, v.lay, to)?
            }
        };
        if self.lay(i).pack != 0 {
            // It was unpacked to a copy on every device.
            self.keep(i, (Layout::COPY, at));
            return if to == Layout::COPY {
                Ok(at)
            } else {
                self.want(i, to)
            };
        }
        self.keep(i, (to, at));
        Ok(at)
    }

    /// A transposed or broadcast tensor is moved before it is, once for
    /// all that read it and at its own size.
    fn before(&mut self, i: u32, v: Made, to: Layout) -> Result<Option<u32>> {
        let n = self.g.nodes[i as usize];
        if n.buf != NONE || (self.home)(i).is_some() || v.lay.partial != 0 || to.partial != 0 {
            return Ok(None);
        }
        let shape = self.grid.local(&n.shape, &to);
        let mut l = Layout::COPY;
        match n.op {
            Op::Permute(p) => {
                for (d, &s) in p.iter().enumerate().take(n.shape.rank()) {
                    l.cut[usize::from(s)] = to.cut[d];
                }
            }
            Op::Expand => {
                let s = self.g.nodes[real(self.g, self.g.src(&n, 0)) as usize].shape;
                for d in 0..s.rank() {
                    if s[d] == n.shape[d] {
                        l.cut[d] = to.cut[d];
                    }
                }
            }
            _ => return Ok(None),
        }
        let s = real(self.g, self.g.src(&n, 0));
        if self.lay(s).pack != 0 || self.lay(s).partial != 0 {
            return Ok(None);
        }
        let at = self.want(s, l)?;
        self.emit(n.op, n.dtype, shape, &[at]).map(Some)
    }

    /// Several tensors in one, or one of them, whole on every device.
    fn unpack(&mut self, i: u32, v: Made) -> Result<u32> {
        let n = self.g.nodes[i as usize];
        let all = self.packs[usize::from(v.lay.pack) - 1].clone();
        let mut parts = Vec::new();
        let mut corners = Vec::new();
        let (mut from, mut to) = (0, 0);
        for (k, (shape, lay)) in all.iter().enumerate() {
            let s = self.grid.local(shape, lay);
            let one = usize::from(v.lay.piece) == k + 1;
            if v.lay.piece == 0 || one {
                let x = if one {
                    v.at
                } else {
                    self.shrink(v.at, &[from], dims(&[s.numel()])?)?
                };
                let x = self.reshaped(x, s)?;
                let x = self.shift(x, *shape, *lay, Layout::COPY)?;
                let x = self.reshaped(x, dims(&[shape.numel()])?)?;
                if one {
                    return Ok(x);
                }
                parts.push(x);
                let mut c = [0; MAX_RANK];
                c[0] = to;
                corners.push(c);
            }
            from += s.numel();
            to += shape.numel();
        }
        self.assemble(n.dtype, n.shape, 0.0, &parts, &corners)
    }

    /// The flat tensor `i`, one of `shape` in a row, with that laid out as
    /// `lay`.
    fn flat(&mut self, i: u32, shape: Dims, lay: Layout) -> Result<u32> {
        let (n, v) = (self.g.nodes[i as usize], self.base(i));
        if v.lay.piece != 0 {
            let p = self.packs[usize::from(v.lay.pack) - 1][usize::from(v.lay.piece) - 1];
            if p == (shape, lay) {
                return Ok(v.at);
            }
        }
        let own = n.buf == NONE && (self.home)(i).is_none();
        if own && n.op == Op::Reshape {
            let s = real(self.g, self.g.src(&n, 0));
            if self.g.nodes[s as usize].shape == shape && self.lay(s).pack == 0 {
                let x = self.want(s, lay)?;
                let k = self.grid.local(&shape, &lay).numel();
                return self.reshaped(x, dims(&[k])?);
            }
        }
        let x = self.want(i, Layout::COPY)?;
        let x = self.reshaped(x, shape)?;
        let x = self.shift(x, shape, Layout::COPY, lay)?;
        let k = self.grid.local(&shape, &lay).numel();
        self.reshaped(x, dims(&[k])?)
    }

    /// The layout that the sources of an elementwise operation agree on:
    /// that of the one cut into the most parts, with what the others add.
    fn agree(&self, srcs: &[u32]) -> Layout {
        let mut out = Layout::COPY;
        let mut left: Vec<Layout> = srcs
            .iter()
            .filter(|&&s| !self.is_const(s))
            .map(|&s| self.lay(s))
            .filter(|l| l.pack == 0)
            .collect();
        left.sort_by_key(|l| std::cmp::Reverse(self.grid.span(l.axes())));
        for l in left {
            for d in 0..MAX_RANK {
                out.add(d, l.cut[d]);
            }
        }
        out
    }

    fn is_const(&self, i: u32) -> bool {
        let n = &self.g.nodes[i as usize];
        n.buf == NONE && matches!(n.op, Op::Const(_))
    }

    fn is_zero(&self, i: u32) -> bool {
        let n = &self.g.nodes[i as usize];
        n.buf == NONE && matches!(n.op, Op::Const(v) if v == 0.0)
    }

    /// The axes over which `i` is a sum yet to add up.
    fn part(&self, i: u32) -> u8 {
        let l = self.lay(i);
        if self.is_const(i) || l.max || l.pack != 0 {
            0
        } else {
            l.partial
        }
    }

    /// The axes over which an operation can pass on partial sums.
    fn linear(&self, e: EOp, srcs: &[u32], l: &Layout) -> u8 {
        let part = |s: u32| self.part(s);
        let any = srcs.iter().fold(0, |m, &s| m | part(s));
        // A partial sum stays where it is: its cuts are among the agreed.
        let stays = |s: u32| {
            let have = self.lay(s);
            (have.cut.iter().zip(&l.cut)).all(|(a, b)| a == b || a.is_whole())
        };
        let ok = any != 0
            && l.axes() & any == 0
            && srcs.iter().all(|&s| part(s) == 0 || stays(s))
            && match e {
                EOp::Neg => true,
                EOp::Mul => srcs.iter().filter(|&&s| part(s) != 0).count() == 1,
                EOp::Add => srcs.iter().all(|&s| part(s) == any || self.is_zero(s)),
                EOp::Where => {
                    part(srcs[0]) == 0
                        && (srcs[1..].iter()).all(|&s| part(s) == any || self.is_zero(s))
                }
                _ => false,
            };
        if ok {
            any
        } else {
            0
        }
    }

    // --- Rules ---

    /// Records what node `i` is on the devices.
    fn lower(&mut self, i: u32) -> Result<(Layout, u32)> {
        let n = self.g.nodes[i as usize];
        let r = n.shape.rank();
        if let Some((lay, _)) = (self.home)(i) {
            let s = self.grid.local(&n.shape, &lay);
            let at = self.emit(Op::Leaf, n.dtype, s, &[])?;
            self.out.leaves.push((i, at));
            return Ok((lay, at));
        }
        if n.buf != NONE {
            let at = self.emit(Op::Leaf, n.dtype, n.shape, &[])?;
            self.out.copies.push((i, at));
            return Ok((Layout::COPY, at));
        }
        let src: Vec<u32> = (0..n.nargs as usize)
            .map(|k| real(self.g, self.g.src(&n, k)))
            .collect();
        let shape = |e: &Self, k: usize| e.g.nodes[src[k] as usize].shape;
        // Of the first source, with partial results combined.
        let first = src.first().map(|&s| (self.lay(s), shape(self, 0)));
        let plain = |l: Layout| if l.pack == 0 { l } else { Layout::COPY };
        let (l0, s0) = first.unwrap_or((Layout::COPY, Dims::empty()));
        let (kind, own) = (n.dtype, plain(l0));
        match n.op {
            Op::Leaf => bad("the tensor has no memory"),
            Op::Const(_) | Op::Rand { .. } => {
                // Drawn whole, so that the numbers are those of one device.
                Ok((Layout::COPY, self.emit(n.op, kind, n.shape, &[])?))
            }
            Op::Detach | Op::Act(_) | Op::Rule(_) => bad("the tensor has no memory"),
            Op::Place(at) => {
                let to = self.g.places[at as usize];
                Ok((to, self.want(src[0], to)?))
            }
            Op::Elem(e) => {
                let mut l = self.agree(&src);
                let part = self.linear(e, &src, &l);
                let mut args = [0; 3];
                for (a, &s) in args.iter_mut().zip(&src) {
                    let mut to = l;
                    if part != 0 {
                        to.partial = self.part(s);
                    }
                    *a = self.want(s, to)?;
                }
                l.partial = part;
                let s = self.grid.local(&n.shape, &l);
                Ok((l, self.emit(n.op, kind, s, &args[..src.len()])?))
            }
            Op::Reshape => {
                if l0.piece != 0 {
                    let p = self.packs[usize::from(l0.pack) - 1][usize::from(l0.piece) - 1];
                    if p.0 == n.shape {
                        let s = self.grid.local(&n.shape, &p.1);
                        let at = self.base(src[0]).at;
                        return Ok((p.1, self.reshaped(at, s)?));
                    }
                }
                let sizes = self.grid.size;
                let (mut from, mut to) = self.lists.reshape(&s0, &n.shape, &own, &sizes);
                if from != own {
                    // It moves, and is added up on the way.
                    (from, to) = (from.clean(), to.clean());
                }
                let x = self.want(src[0], from)?;
                let s = self.grid.local(&n.shape, &to);
                Ok((to, self.reshaped(x, s)?))
            }
            Op::Permute(p) => {
                let x = self.want(src[0], own)?;
                let mut to = own;
                for d in 0..r {
                    to.cut[d] = own.cut[usize::from(p[d])];
                }
                let s = self.grid.local(&n.shape, &to);
                Ok((to, self.emit(n.op, kind, s, &[x])?))
            }
            Op::Expand => {
                let x = self.want(src[0], own)?;
                let s = self.grid.local(&n.shape, &own);
                Ok((own, self.emit(n.op, kind, s, &[x])?))
            }
            Op::Flip(mask) => {
                let l = self.free(own, |d| mask >> d & 1 == 1);
                let x = self.want(src[0], l)?;
                let s = self.grid.local(&n.shape, &l);
                Ok((l, self.emit(n.op, kind, s, &[x])?))
            }
            Op::Shrink(at) => self.shrunk(&src, own, l0, s0, self.g.corners[at as usize], n.shape),
            Op::Reduce { max, mask } => {
                let mut l = own;
                if l.partial != 0 && (max || l.max) {
                    l = l.clean();
                }
                let x = self.want(src[0], l)?;
                for d in 0..r {
                    if mask >> d & 1 == 1 && !l.cut[d].is_whole() {
                        l.partial |= 1 << l.cut[d].axis;
                        l.cut[d] = WHOLE;
                    }
                }
                l.max = max && l.partial != 0;
                let s = self.grid.local(&n.shape, &l);
                Ok((l, self.emit(n.op, kind, s, &[x])?))
            }
            Op::MatMul => self.product(&src, r, n.shape, kind),
            Op::QMatMul(_) => {
                let l = self.free(own.clean(), |d| d + 1 == r);
                let x = self.want(src[0], l)?;
                let w = self.want(src[1], Layout::COPY)?;
                let s = self.grid.local(&n.shape, &l);
                Ok((l, self.emit(n.op, kind, s, &[x, w])?))
            }
            Op::Decode => self.whole(&src, n.op, kind, n.shape),
            Op::Assemble { at, fill } => {
                let c = &self.g.corners[at as usize..at as usize + src.len()];
                self.assembled(&src, c, fill, n.shape, kind)
            }
            Op::Gather(axis) | Op::ScatterAdd(axis) | Op::Scatter(axis) => {
                self.along(&src, n.op, usize::from(axis), n.shape, kind)
            }
            Op::Take(axis) | Op::Put(axis) => {
                self.slices(&src, n.op, usize::from(axis), n.shape, kind)
            }
            Op::Slide { kind: k, at, fill } => {
                let mut cv = self.g.windows[at as usize];
                // Images are cut apart, not within.
                let images = |e: &Self, l: Layout, s: Dims| {
                    e.free(l, |d| numel(&s.as_slice()[..=d.min(s.rank() - 1)]) > cv.n)
                };
                let mut l = Layout::COPY;
                let both = matches!(k, Slide::ConvWeight | Slide::MaxPoolGrad);
                let firsts = if both { &src[..] } else { &src[..1] };
                for &s in firsts {
                    let shape = self.g.nodes[s as usize].shape;
                    let have = images(self, plain(self.lay(s)).clean(), shape);
                    for d in 0..MAX_RANK {
                        l.add(d, have.cut[d]);
                    }
                }
                if s0.numel() == 0 {
                    l = Layout::COPY;
                }
                let mut args = [0; 2];
                for (j, (a, &s)) in args.iter_mut().zip(&src).enumerate() {
                    let to = if j == 0 || both { l } else { Layout::COPY };
                    *a = self.want(s, to)?;
                }
                let mut out = l;
                if k == Slide::ConvWeight {
                    (out.cut, out.partial) = ([WHOLE; MAX_RANK], l.axes());
                }
                cv.n /= self.grid.span(l.axes()).max(1);
                let mut at = 0;
                for e in self.shards.iter_mut() {
                    at = e.window(cv)?;
                }
                let op = Op::Slide { kind: k, at, fill };
                let s = self.grid.local(&n.shape, &out);
                Ok((out, self.emit(op, kind, s, &args[..src.len().min(2)])?))
            }
            Op::Whole { op, .. } => self.kernel(&src, op, n.op, n.shape, kind),
        }
    }

    /// `l` without cuts of the dimensions for which `f` holds, and with
    /// them, its partial results combined.
    fn free(&self, mut l: Layout, f: impl Fn(usize) -> bool) -> Layout {
        for d in 0..MAX_RANK {
            if !l.cut[d].is_whole() && f(d) {
                l.cut[d] = WHOLE;
                l = l.clean();
            }
        }
        l
    }

    /// An operation on sources that are whole on every device.
    fn whole(&mut self, src: &[u32], op: Op, kind: DType, shape: Dims) -> Result<(Layout, u32)> {
        let args: Vec<u32> = src
            .iter()
            .map(|&s| self.want(s, Layout::COPY))
            .collect::<Result<_>>()?;
        Ok((Layout::COPY, self.emit(op, kind, shape, &args)?))
    }

    fn shrunk(
        &mut self,
        src: &[u32],
        own: Layout,
        l0: Layout,
        s0: Dims,
        c: [usize; MAX_RANK],
        shape: Dims,
    ) -> Result<(Layout, u32)> {
        if l0.pack != 0 && l0.piece == 0 {
            let all = self.packs[usize::from(l0.pack) - 1].clone();
            let (mut from, mut to) = (0, 0);
            for (k, (s, lay)) in all.iter().enumerate() {
                let part = self.grid.local(s, lay).numel();
                if (c[0], shape.numel()) == (to, s.numel()) {
                    let at = self.base(src[0]).at;
                    let l = Layout {
                        piece: k as u8 + 1,
                        ..l0
                    };
                    return Ok((l, self.shrink(at, &[from], dims(&[part])?)?));
                }
                from += part;
                to += s.numel();
            }
        }
        let (mut l, mut c) = (own, c);
        let mut to = own;
        for d in 0..shape.rank() {
            let had = own.cut[d];
            if had.is_whole() || shape[d] == s0[d] {
                continue;
            }
            if let Some(cut) = self.lists.slice(had, s0[d], c[d], shape[d]) {
                to.cut[d] = cut;
                c[d] /= self.grid.size[usize::from(had.axis)];
            } else {
                (l.cut[d], to.cut[d]) = (WHOLE, WHOLE);
            }
        }
        if l != own {
            (l, to) = (l.clean(), to.clean());
        }
        let x = self.want(src[0], l)?;
        let s = self.grid.local(&shape, &to);
        Ok((to, self.shrink(x, &c[..shape.rank()], s)?))
    }

    /// A product: over each axis its batch is cut, the rows of the first
    /// matrix, the dimension summed over, or the columns of the second.
    fn product(
        &mut self,
        src: &[u32],
        r: usize,
        shape: Dims,
        kind: DType,
    ) -> Result<(Layout, u32)> {
        let (ka, kb) = (self.g.nodes[src[0] as usize], self.g.nodes[src[1] as usize]);
        let plain = |l: Layout| if l.pack == 0 { l.clean() } else { Layout::COPY };
        let have = [plain(self.lay(src[0])), plain(self.lay(src[1]))];
        // The place of a dimension in the order of preference: the batch,
        // the rows, the sum, the columns.
        let role = |m: usize, d: usize| match (m, r - 1 - d) {
            (_, 2..) => (0, d),
            (0, 1) => (1, d),
            (0, 0) | (1, 1) => (2, 0),
            _ => (3, d),
        };
        let bigger = usize::from(kb.shape.numel() > ka.shape.numel());
        let mut to = [Layout::COPY; 2];
        let mut out = Layout::COPY;
        for x in 0..self.grid.axes as u8 {
            let claim = |m: usize| {
                let d = have[m].dim_of(x)?;
                Some((role(m, d), have[m].cut[d]))
            };
            let mut claims = [claim(0), claim(1)];
            let first = match claims {
                [Some(a), Some(b)] if a.0 .0 == b.0 .0 => bigger,
                [Some(a), Some(b)] => usize::from(b.0 .0 < a.0 .0),
                [None, _] => 1,
                _ => 0,
            };
            claims.swap(0, first);
            for (k, c) in claims.into_iter().enumerate() {
                let m = if k == 0 { first } else { 1 - first };
                let Some(((kind, _), c)) = c else { continue };
                let Some(d) = have[m].dim_of(x) else { continue };
                let fits = match kind {
                    0 => to[0].add(d, c) && to[1].add(d, c) && out.add(d, c),
                    1 => to[0].add(d, c) && out.add(d, c),
                    2 => {
                        let ok = to[0].add(r - 1, c) && to[1].add(r - 2, c);
                        out.partial |= u8::from(ok) << x;
                        ok
                    }
                    _ => to[1].add(d, c) && out.add(d, c),
                };
                if fits {
                    break;
                }
            }
        }
        let a = self.want(src[0], to[0])?;
        let b = self.want(src[1], to[1])?;
        let s = self.grid.local(&shape, &out);
        Ok((out, self.emit(Op::MatMul, kind, s, &[a, b])?))
    }

    fn assembled(
        &mut self,
        src: &[u32],
        corners: &[[usize; MAX_RANK]],
        fill: f32,
        shape: Dims,
        kind: DType,
    ) -> Result<(Layout, u32)> {
        let r = shape.rank();
        let of = |e: &Self, k: usize| e.g.nodes[src[k] as usize].shape;
        let mut l = self.agree(src);
        let mut corners = corners.to_vec();
        // Each part's layout.
        let mut to = vec![l; src.len()];
        for d in 0..r {
            let c = l.cut[d];
            if c.is_whole() || (0..src.len()).all(|k| of(self, k)[d] == shape[d]) {
                continue;
            }
            // Parts one after another: each its own sections.
            let mut parts = Vec::with_capacity(src.len());
            for (k, &s) in src.iter().enumerate() {
                let had = self.lay(s);
                let cut = if self.is_const(s) || had.pack != 0 {
                    Cut::over(c.axis)
                } else if had.cut[d].axis == c.axis {
                    had.cut[d]
                } else {
                    WHOLE
                };
                parts.push((corners[k][d], of(self, k)[d], cut));
            }
            let p = self.grid.size[usize::from(c.axis)];
            let cut = if parts.iter().all(|p| p.2.axis == c.axis) {
                self.lists.join(shape[d], &parts, c.axis, p)
            } else {
                None
            };
            l.cut[d] = cut.unwrap_or(WHOLE);
            for (k, t) in to.iter_mut().enumerate() {
                t.cut[d] = if cut.is_some() { parts[k].2 } else { WHOLE };
                if cut.is_some() {
                    corners[k][d] /= p;
                }
            }
        }
        // Sums of parts are parts of the sum if nothing lies under them.
        let partial = src.iter().fold(0, |m, &s| m | self.lay(s).partial);
        let same = partial != 0
            && fill == 0.0
            && l.axes() & partial == 0
            && src.iter().zip(&to).all(|(&s, t)| {
                let have = self.lay(s);
                self.is_zero(s)
                    || (have.partial == partial && !have.max && have.pack == 0)
                        && have
                            .cut
                            .iter()
                            .zip(&t.cut)
                            .all(|(a, b)| a == b || a.is_whole())
            });
        let mut args = Vec::with_capacity(src.len());
        for (&s, mut t) in src.iter().zip(to) {
            if same && !self.is_const(s) {
                t.partial = partial;
            }
            args.push(self.want(s, t)?);
        }
        if same {
            l.partial = partial;
        }
        let s = self.grid.local(&shape, &l);
        Ok((l, self.assemble(kind, s, fill, &args, &corners)?))
    }

    /// Elements at given places of a line.
    fn along(
        &mut self,
        src: &[u32],
        op: Op,
        axis: usize,
        shape: Dims,
        kind: DType,
    ) -> Result<(Layout, u32)> {
        let of = |e: &Self, k: usize| (e.g.nodes[src[k] as usize]).shape;
        let (st, si) = (of(self, 0), of(self, 1));
        let quant = matches!(self.g.nodes[src[0] as usize].dtype, DType::Quant(_));
        // Lines that both have.
        let both = |d: usize| d != axis && d < st.rank() && st[d] == si[d] && !quant;
        let idx: &[u32] = &src[1..];
        let places = self.agree(idx);
        let table = self.agree(&src[..1]);
        let zero = self.is_zero(src[0]);
        let mut l = Layout::COPY;
        // The places, cut along the line, give parts of it, or of the sum.
        let apart = matches!(op, Op::Gather(_)) || matches!(op, Op::ScatterAdd(_)) && zero;
        for d in 0..st.rank() {
            if both(d) || d == axis && apart {
                l.add(d, places.cut[d]);
            }
        }
        for d in 0..st.rank() {
            if both(d) {
                l.add(d, table.cut[d]);
            }
        }
        let t = self.free(l, |d| d == axis);
        let mut args = [0; 3];
        args[0] = self.want(src[0], t)?;
        for (a, &s) in args[1..].iter_mut().zip(idx) {
            *a = self.want(s, l)?;
        }
        let mut out = l;
        if !matches!(op, Op::Gather(_)) {
            out = t;
            if !l.cut[axis].is_whole() {
                out.partial = 1 << l.cut[axis].axis;
            }
        }
        let s = self.grid.local(&shape, &out);
        Ok((out, self.emit(op, kind, s, &args[..src.len()])?))
    }

    /// Slices of a tensor at given places.
    fn slices(
        &mut self,
        src: &[u32],
        op: Op,
        axis: usize,
        shape: Dims,
        kind: DType,
    ) -> Result<(Layout, u32)> {
        let of = |e: &Self, k: usize| (e.g.nodes[src[k] as usize]).shape;
        let (st, si) = (of(self, 0), of(self, 1));
        let quant = matches!(self.g.nodes[src[0] as usize].dtype, DType::Quant(_));
        let table = self.agree(&src[..1]);
        // Where a dimension of the table is among those of the slices.
        let to = |d: usize| if d < axis { d } else { d + si.rank() - 1 };
        let (mut t, mut i, mut l) = (Layout::COPY, Layout::COPY, Layout::COPY);
        if let Op::Take(_) = op {
            let places = self.agree(&src[1..2]);
            for d in 0..si.rank() {
                if l.add(axis + d, places.cut[d]) {
                    i.cut[d] = places.cut[d];
                }
            }
            for d in (0..st.rank()).filter(|&d| d != axis && !quant) {
                if l.add(to(d), table.cut[d]) {
                    t.cut[d] = table.cut[d];
                }
            }
            let args = [self.want(src[0], t)?, self.want(src[1], i)?];
            let s = self.grid.local(&shape, &l);
            return Ok((l, self.emit(op, kind, s, &args)?));
        }
        let new = self.agree(&src[2..3]);
        for d in (0..st.rank()).filter(|&d| d != axis) {
            if t.add(d, table.cut[d]) || t.add(d, new.cut[to(d)]) {
                l.cut[to(d)] = t.cut[d];
            }
        }
        let args = [
            self.want(src[0], t)?,
            self.want(src[1], i)?,
            self.want(src[2], l)?,
        ];
        let s = self.grid.local(&shape, &t);
        Ok((t, self.emit(op, kind, s, &args)?))
    }

    /// Kernels over whole lines, matrices or heads.
    fn kernel(
        &mut self,
        src: &[u32],
        op: Whole,
        node: Op,
        shape: Dims,
        kind: DType,
    ) -> Result<(Layout, u32)> {
        let of = |e: &Self, k: usize| (e.g.nodes[src[k] as usize]).shape;
        let r = shape.rank();
        let keep: Box<dyn Fn(usize) -> bool> = match op {
            Whole::Cum { axis, .. } | Whole::Decay { axis, .. } => {
                Box::new(move |d| d != usize::from(axis))
            }
            Whole::Order { .. } => Box::new(move |d| d + 1 < r),
            Whole::Fft { .. } | Whole::Cholesky | Whole::TriSolve { .. } => {
                Box::new(move |d| d + 2 < r)
            }
            Whole::GammaGrad => Box::new(|_| true),
            Whole::Attention(_) | Whole::AttentionGrad(_) => {
                return self.heads(src, op, node, shape);
            }
            _ => return self.whole(src, node, kind, shape),
        };
        if (0..src.len()).any(|k| of(self, k).rank() != r) {
            return self.whole(src, node, kind, shape);
        }
        let fits = |e: &Self, d: usize| (0..src.len()).all(|k| of(e, k)[d] == shape[d]);
        let l = self.agree(src);
        let l = self.free(l, |d| d >= r || !keep(d) || !fits(self, d));
        let mut args = Vec::with_capacity(src.len());
        for &s in src {
            args.push(self.want(s, l)?);
        }
        let s = self.grid.local(&shape, &l);
        Ok((l, self.emit(node, kind, s, &args)?))
    }

    /// Attention, cut over its batch and heads.
    fn heads(&mut self, src: &[u32], op: Whole, node: Op, shape: Dims) -> Result<(Layout, u32)> {
        let s: [Dims; 3] = std::array::from_fn(|k| self.g.nodes[src[k] as usize].shape);
        let r = s[0].rank();
        let mut l = self.agree(&src[..3]);
        for d in 0..MAX_RANK {
            let c = l.cut[d];
            if c.is_whole() {
                continue;
            }
            // Heads that share keys stay together.
            let whole = Lists::equal(c.sec).is_some_and(|k| {
                let k = k * self.grid.size[usize::from(c.axis)];
                s.iter().all(|s| d < r && s[d] % k == 0)
            });
            if d + 2 >= r || !whole {
                l.cut[d] = WHOLE;
            }
        }
        let mut res = s[0];
        res.set(r - 1, s[2][r - 1]);
        let lse = dims(&s[0].as_slice()[..r - 1])?;
        let mut args = Vec::with_capacity(src.len());
        for (k, &x) in src.iter().enumerate() {
            args.push(match (op, k) {
                (Whole::AttentionGrad(_), 3 | 5) => self.flat(x, res, l)?,
                (Whole::AttentionGrad(_), 4) => self.flat(x, lse, l)?,
                _ => self.want(x, l)?,
            });
        }
        let parts = if let Whole::Attention(_) = op {
            vec![(res, l), (lse, l)]
        } else {
            s.iter().map(|&s| (s, l)).collect()
        };
        let n = parts.iter().map(|p| self.grid.local(&p.0, &p.1).numel());
        let n = dims(&[n.sum()])?;
        let at = self.emit(node, DType::F32, n, &args)?;
        if l == Layout::COPY {
            debug_assert_eq!(n, shape);
            return Ok((l, at));
        }
        self.packs.push(parts);
        let pack = u16::try_from(self.packs.len())
            .map_err(|_| StatError::InvalidParameter("the graph is full"))?;
        let l = Layout {
            pack,
            ..Layout::COPY
        };
        Ok((l, at))
    }
}

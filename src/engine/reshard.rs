//! Moving a tensor from one layout over a mesh to another.
//!
//! One kernel does the work of an all-reduce, a reduce-scatter, an
//! all-gather and any mix of them: each device's new part is put together
//! from the runs of elements it shares with the old parts, added up over
//! the axes on which these were partial, always in the order of the
//! devices, so that the result does not depend on timing.

use super::backend::Buf;
use super::eval::{max, wide};
use super::graph::{Engine, NONE};
use super::layout::{Layout, Lists};
use super::view::{Dims, MAX_RANK};
use super::DType;
use crate::error::{Result, StatError};
use crate::ml::par;

/// The most axes of a mesh.
pub(super) const MAX_AXES: usize = 4;

const LOST: StatError = StatError::InvalidParameter("a device lost its part of a tensor");

/// The devices along each axis, and how far apart they are.
#[derive(Clone, Copy, Debug)]
pub(super) struct Grid {
    pub(super) size: [usize; MAX_AXES],
    pub(super) stride: [usize; MAX_AXES],
    pub(super) axes: usize,
    pub(super) devices: usize,
}

impl Grid {
    pub(super) fn coord(&self, r: usize, axis: usize) -> usize {
        r / self.stride[axis] % self.size[axis]
    }

    /// The devices in a group over the axes of `mask`.
    pub(super) fn span(&self, mask: u8) -> usize {
        (0..self.axes)
            .filter(|a| mask >> a & 1 == 1)
            .map(|a| self.size[a])
            .product()
    }

    /// The part of `shape` that a device holds.
    pub(super) fn local(&self, shape: &Dims, l: &Layout) -> Dims {
        let mut s = *shape;
        for d in 0..s.rank() {
            if !l.cut[d].is_whole() {
                s.set(d, s[d] / self.size[usize::from(l.cut[d].axis)]);
            }
        }
        s
    }
}

/// A run along a dimension: from `src` of the device whose rank is `rank`
/// more than that of the group's first, to `dst`.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Run {
    rank: usize,
    src: usize,
    dst: usize,
    len: usize,
}

/// What a device reads.
#[derive(Debug)]
struct Reads {
    /// The device at coordinate 0 of every axis that the runs or the sum
    /// go over.
    first: usize,
    runs: Vec<Vec<Run>>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Fold {
    Add,
    Max,
    AddI,
    MaxI,
}

/// The way from one layout to another.
#[derive(Debug)]
pub(super) struct Move {
    pub(super) from: Layout,
    pub(super) to: Layout,
    /// The elements of a new part, all in 32 bits.
    n: usize,
    /// The dimensions before those copied as one block, the size of that
    /// block, and the strides of the dimensions.
    outer: usize,
    block: usize,
    src: [usize; MAX_RANK],
    dst: [usize; MAX_RANK],
    /// By device: what it reads, or the one that has made its part.
    parts: Vec<std::result::Result<Reads, usize>>,
    /// The ranks added up, relative to a group's first.
    sum: Vec<usize>,
    fold: Fold,
    /// The elements a device sends.
    pub(super) sent: usize,
}

/// The runs `(start, length, rank, place)` of a dimension of `n` that the
/// devices of `coords` hold.
fn runs(
    lists: &Lists,
    g: &Grid,
    l: &Layout,
    d: usize,
    n: usize,
    coord: Option<usize>,
) -> Vec<[usize; 4]> {
    let c = l.cut[d];
    if c.is_whole() {
        return vec![[0, n, 0, 0]];
    }
    let a = usize::from(c.axis);
    let p = g.size[a];
    let mut out = Vec::new();
    lists.each(c.sec, n, |at, len| {
        let len = len / p;
        for k in coord.map_or(0..p, |k| k..k + 1) {
            out.push([at + k * len, len, k * g.stride[a], at / p]);
        }
    });
    out
}

impl Move {
    pub(super) fn new(
        lists: &Lists,
        g: &Grid,
        shape: &Dims,
        dtype: DType,
        from: Layout,
        to: Layout,
    ) -> Self {
        let r = shape.rank();
        let (a, b) = (g.local(shape, &from), g.local(shape, &to));
        let (mut src, mut dst) = ([1; MAX_RANK], [1; MAX_RANK]);
        for d in (0..r.saturating_sub(1)).rev() {
            src[d] = src[d + 1] * a[d + 1];
            dst[d] = dst[d + 1] * b[d + 1];
        }
        // Trailing dimensions that stay as they are are one block.
        let mut outer = r;
        while outer > 0 && from.cut[outer - 1] == to.cut[outer - 1] {
            outer -= 1;
        }
        let block: usize = b.as_slice()[outer..].iter().product();
        // Axes on which a device reads from others.
        let mut over = from.partial;
        for d in 0..outer {
            if !from.cut[d].is_whole() && from.cut[d] != to.cut[d] {
                over |= 1 << from.cut[d].axis;
            }
        }
        let parts = (0..g.devices)
            .map(|rank| {
                // The parts of devices apart on axes that cut nothing are
                // the same: the first makes it.
                let mut lead = rank;
                let mut first = rank;
                for x in 0..g.axes {
                    let c = g.coord(rank, x) * g.stride[x];
                    if to.axes() >> x & 1 == 0 {
                        lead -= c;
                    }
                    if over >> x & 1 == 1 {
                        first -= c;
                    }
                }
                if lead != rank {
                    return Err(lead);
                }
                let runs = (0..outer)
                    .map(|d| {
                        if from.cut[d] == to.cut[d] {
                            return vec![Run {
                                rank: 0,
                                src: 0,
                                dst: 0,
                                len: b[d],
                            }];
                        }
                        let own = |l: &Layout| {
                            let c = l.cut[d];
                            (!c.is_whole()).then(|| g.coord(rank, usize::from(c.axis)))
                        };
                        let have = runs(lists, g, &from, d, shape[d], None);
                        let want = runs(lists, g, &to, d, shape[d], own(&to));
                        meet(&have, &want)
                    })
                    .collect();
                Ok(Reads { first, runs })
            })
            .collect();
        let sum = (0..g.devices)
            .filter(|&r| (0..g.axes).all(|x| from.partial >> x & 1 == 1 || g.coord(r, x) == 0))
            .collect();
        Self {
            from,
            to,
            n: b.numel(),
            outer,
            block,
            src,
            dst,
            parts,
            sum,
            fold: match (from.max, dtype == DType::I32) {
                (false, false) => Fold::Add,
                (true, false) => Fold::Max,
                (false, true) => Fold::AddI,
                (true, true) => Fold::MaxI,
            },
            sent: a.numel(),
        }
    }

    /// Fills the buffers `outs` of the devices from the memory of their
    /// nodes `at`. `lent` has room for a buffer of each.
    pub(super) fn run(
        &self,
        all: &mut [Engine],
        at: u32,
        outs: &[u32],
        lent: &mut [Buf],
    ) -> Result<()> {
        // The outputs are out of the engines while all of these are read.
        for ((e, &o), l) in all.iter_mut().zip(outs).zip(lent.iter_mut()) {
            std::mem::swap(e.pool.get_mut(o), l);
        }
        let read: &[Engine] = all;
        let make = each(lent, 0, &|rank, b: &mut Buf| match &self.parts[rank] {
            Ok(p) => {
                // Every part it may read, checked once.
                for e in read {
                    let b = e.g.nodes[at as usize].buf;
                    if b == NONE || e.pool.get(b).words().len() < self.sent {
                        return Err(LOST);
                    }
                }
                let part = |rank: usize, from: usize, n: usize| {
                    let e = &read[rank];
                    &e.pool.get(e.g.nodes[at as usize].buf).words()[from..from + n]
                };
                self.make(p, &part, b.first_mut(self.n)?);
                Ok(())
            }
            Err(_) => Ok(()),
        });
        for (r, (e, &o)) in all.iter_mut().zip(outs).enumerate() {
            if self.parts[r].is_ok() {
                std::mem::swap(e.pool.get_mut(o), &mut lent[r]);
            }
        }
        let read: &[Engine] = all;
        let copy = each(lent, 0, &|rank, b: &mut Buf| match &self.parts[rank] {
            Err(lead) => {
                let from = read[*lead].pool.get(outs[*lead]).words();
                let from = from.get(..self.n).ok_or(LOST)?;
                b.first_mut(self.n)?.copy_from_slice(from);
                Ok(())
            }
            Ok(_) => Ok(()),
        });
        for (r, (e, &o)) in all.iter_mut().zip(outs).enumerate() {
            if self.parts[r].is_err() {
                std::mem::swap(e.pool.get_mut(o), &mut lent[r]);
            }
        }
        make.and(copy)
    }

    /// The part of `rank` of a tensor that `part` gives the elements of, by
    /// device, start and number.
    pub(super) fn part<'a>(
        &self,
        rank: usize,
        part: &(impl Fn(usize, usize, usize) -> &'a [f32] + Sync),
        out: &mut [f32],
    ) -> Result<()> {
        let lead = match &self.parts[rank] {
            Ok(_) => rank,
            Err(l) => *l,
        };
        match (&self.parts[lead], out.get_mut(..self.n)) {
            (Ok(p), Some(o)) => self.make(p, part, o),
            _ => return Err(LOST),
        }
        Ok(())
    }

    fn make<'a>(
        &self,
        p: &Reads,
        part: &(impl Fn(usize, usize, usize) -> &'a [f32] + Sync),
        out: &mut [f32],
    ) {
        if self.outer == 0 {
            // Small enough for the sum to stay in the first cache.
            const ROW: usize = 4096;
            par::rows(out, ROW, ROW * self.sum.len(), |row, o| {
                for (i, o) in o.chunks_mut(ROW).enumerate() {
                    let n = o.len();
                    self.fold(o, |k| part(p.first + self.sum[k], (row + i) * ROW, n));
                }
            });
            return;
        }
        let width = self.dst[0];
        par::rows(out, width, width * self.sum.len(), |row, o| {
            let rows = row..row + o.len() / width;
            self.walk(0, rows, p, [p.first, 0, 0], part, o);
        });
    }

    /// Fills the elements at positions `rows` of dimension `d`, for the
    /// dimensions before it at one position each: from element `at[1]` of
    /// device `at[0]` to `at[2]`.
    fn walk<'a>(
        &self,
        d: usize,
        rows: std::ops::Range<usize>,
        p: &Reads,
        at: [usize; 3],
        part: &impl Fn(usize, usize, usize) -> &'a [f32],
        out: &mut [f32],
    ) {
        let runs = &p.runs[d];
        let skip = runs.partition_point(|r| r.dst + r.len <= rows.start);
        for r in &runs[skip..] {
            if r.dst >= rows.end {
                break;
            }
            let (lo, hi) = (r.dst.max(rows.start), (r.dst + r.len).min(rows.end));
            let rank = at[0] + r.rank;
            let src = at[1] + (r.src + lo - r.dst) * self.src[d];
            let dst = at[2] + (lo - rows.start) * self.dst[d];
            if d + 1 == self.outer {
                let n = (hi - lo) * self.block;
                self.fold(&mut out[dst..dst + n], |k| part(rank + self.sum[k], src, n));
                continue;
            }
            let all = 0..self.dst[d] / self.dst[d + 1].max(1);
            for i in 0..hi - lo {
                let at = [rank, src + i * self.src[d], dst + i * self.dst[d]];
                self.walk(d + 1, all.clone(), p, at, part, out);
            }
        }
    }

    /// `out` as the parts of all devices of a group together.
    fn fold<'a>(&self, out: &mut [f32], part: impl Fn(usize) -> &'a [f32]) {
        out.copy_from_slice(part(0));
        for k in 1..self.sum.len() {
            let x = part(k);
            let int = |f: fn(i32, i32) -> i32, o: &mut [f32]| {
                for (o, x) in o.iter_mut().zip(x) {
                    let v = f(o.to_bits().cast_signed(), x.to_bits().cast_signed());
                    *o = f32::from_bits(v.cast_unsigned());
                }
            };
            match self.fold {
                Fold::Add => wide(|| out.iter_mut().zip(x).for_each(|(o, x)| *o += x)),
                Fold::Max => out.iter_mut().zip(x).for_each(|(o, x)| *o = max(*o, *x)),
                Fold::AddI => int(i32::wrapping_add, out),
                Fold::MaxI => int(i32::max, out),
            }
        }
    }
}

/// The runs that two lists over the same elements share.
fn meet(have: &[[usize; 4]], want: &[[usize; 4]]) -> Vec<Run> {
    let (mut i, mut j) = (0, 0);
    let mut out: Vec<Run> = Vec::new();
    while let (Some(h), Some(w)) = (have.get(i), want.get(j)) {
        let (lo, hi) = (h[0].max(w[0]), (h[0] + h[1]).min(w[0] + w[1]));
        if lo < hi {
            let r = Run {
                rank: h[2],
                src: h[3] + lo - h[0],
                dst: w[3] + lo - w[0],
                len: hi - lo,
            };
            match out.last_mut() {
                Some(l) if l.rank == r.rank && l.src + l.len == r.src && l.dst + l.len == r.dst => {
                    l.len += r.len;
                }
                _ => out.push(r),
            }
        }
        if h[0] + h[1] <= w[0] + w[1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// `f` of every item with its number, on all cores; the first error.
pub(super) fn each<T: Send>(
    items: &mut [T],
    first: usize,
    f: &(impl Fn(usize, &mut T) -> Result<()> + Sync),
) -> Result<()> {
    match items {
        [] => Ok(()),
        [one] => f(first, one),
        _ => {
            let half = items.len() / 2;
            let (a, b) = items.split_at_mut(half);
            let (a, b) = looma::join(|| each(a, first, f), || each(b, first + half, f));
            a.and(b)
        }
    }
}

//! Indexing, ordering, running and layout operations: gather and scatter,
//! sort and top-k, cumulative sums and maxima, `where`, padding, slicing,
//! flipping, unfolding, stacking and splitting (mimir's `Gather`,
//! `Scatter`, `Sort`, `TopK`, `CumSum`, `Where`, `Pad`, `Shrink`, `Flip`,
//! `Unfold`, `Stack` and `Split`; PyTorch's functions of the same names).
//!
//! Most of these move elements without arithmetic. They record, for each
//! output element, the flat position it comes from (or goes to) in the
//! tape's index store, so one backward rule serves them all and the store
//! keeps its memory across [`Tape::reset`]s.

use std::cmp::Ordering;

use super::{bad, mismatch, no_dual, Op, Tape, Var};
use crate::error::Result;
use crate::tensor::kernels as k;
use crate::tensor::{Float, Shape, MAX_DIMS};

/// The order of [`Tape::sort`]: NaN above every number, −0 equal to +0.
fn order<T: Float>(a: T, b: T) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

/// The multi-index of flat position `i` in a shape of dimensions `d`.
fn unravel(mut i: usize, d: &[usize], out: &mut [usize; MAX_DIMS]) {
    for a in (0..d.len()).rev() {
        let n = d[a].max(1);
        out[a] = i % n;
        i /= n;
    }
}

impl<T: Float> Tape<T> {
    /// A value whose element `o` is element `ids[at + o]` of `a` (the ids
    /// are already in the store from `at` on).
    fn gathered(&mut self, a: Var, so: Shape, at: usize) -> Result<Var> {
        let mut out = self.take_dirty(so.numel())?;
        let x = self.data(a.0);
        for (o, &src) in out.iter_mut().zip(&self.ids[at..at + so.numel()]) {
            *o = x[src];
        }
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(so, out, Op::Gather { a: a.0, at }, ng))
    }

    /// An input (no gradient) holding whole numbers `pos`.
    fn positions(&mut self, so: Shape, pos: &[usize]) -> Result<Var> {
        let limit = pos.iter().copied().max().unwrap_or(0);
        if T::from_f64(limit as f64).to_f64() != limit as f64 {
            return Err(bad("positions too large for the element type"));
        }
        let mut out = self.take_dirty(so.numel())?;
        for (o, &p) in out.iter_mut().zip(pos) {
            *o = T::from_f64(p as f64);
        }
        Ok(self.push(so, out, Op::Leaf, false))
    }

    /// Whole-number positions below `n` from the values of `idx`.
    fn read_positions(&self, idx: Var, n: usize) -> Result<()> {
        for &v in self.data(idx.0) {
            let f = v.to_f64();
            if !(f >= 0.0 && f < n as f64 && f == f.trunc()) {
                return Err(bad("index out of range or not a whole number"));
            }
        }
        Ok(())
    }

    /// Checks `idx` against `a` along `axis`: as many dimensions, none
    /// larger than `a`'s off the axis (PyTorch's rule for gather and
    /// scatter).
    fn check_index(&self, a: &Shape, axis: usize, idx: Var) -> Result<Shape> {
        let si = self.shape_of(idx)?;
        if axis >= a.ndim() {
            return Err(bad("axis out of range"));
        }
        if si.ndim() != a.ndim() {
            return Err(mismatch(a.ndim(), si.ndim()));
        }
        if si
            .dims()
            .iter()
            .zip(a.dims())
            .enumerate()
            .any(|(d, (&i, &n))| d != axis && i > n)
        {
            return Err(bad("index larger than the tensor off the axis"));
        }
        self.read_positions(idx, a.dims()[axis])?;
        Ok(si)
    }

    /// Writes into the index store, from `at`, the flat position in `a`
    /// (shape `sa`) of each element of `idx` with its coordinate on `axis`
    /// replaced by its value.
    fn index_targets(&mut self, sa: &Shape, axis: usize, idx: Var) {
        let si = self.shape(idx.0);
        let st = sa.strides();
        let mut m = [0; MAX_DIMS];
        let x = self.nodes[idx.0].value.data();
        for (o, &v) in x.iter().enumerate() {
            unravel(o, si.dims(), &mut m);
            m[axis] = v.to_f64() as usize;
            let flat = (0..sa.ndim()).map(|d| m[d] * st[d]).sum();
            self.ids.push(flat);
        }
    }

    /// Reads `a` along `axis` at the positions `idx` (whole numbers stored
    /// as values), PyTorch's `gather`: the result has `idx`'s shape, which
    /// may not exceed `a`'s off the axis. The gradient adds back to the
    /// positions read.
    pub fn gather(&mut self, a: Var, axis: usize, idx: Var) -> Result<Var> {
        let sa = self.shape_of(a)?;
        let si = self.check_index(&sa, axis, idx)?;
        let at = self.ids.len();
        self.index_targets(&sa, axis, idx);
        self.gathered(a, si, at)
    }

    /// A copy of `a` with the values of `src` written along `axis` at the
    /// positions `idx` (same shape as `src`, PyTorch's `scatter`). Of
    /// repeated positions the last along the axis lands; the gradient of
    /// `src` is the result's at every position written.
    pub fn scatter(&mut self, a: Var, axis: usize, idx: Var, src: Var) -> Result<Var> {
        self.scatter_op(a, axis, idx, src, false)
    }

    /// A copy of `a` with the values of `src` added along `axis` at the
    /// positions `idx` (PyTorch's `scatter_add`); repeated positions add
    /// up.
    pub fn scatter_add(&mut self, a: Var, axis: usize, idx: Var, src: Var) -> Result<Var> {
        self.scatter_op(a, axis, idx, src, true)
    }

    fn scatter_op(&mut self, a: Var, axis: usize, idx: Var, src: Var, add: bool) -> Result<Var> {
        let sa = self.shape_of(a)?;
        let si = self.check_index(&sa, axis, idx)?;
        if self.shape_of(src)? != si {
            return Err(bad("scatter needs idx and src of one shape"));
        }
        let at = self.ids.len();
        self.index_targets(&sa, axis, idx);
        self.scattered(a, src, at, add)
    }

    /// `a` with element `o` of `src` written (or added) at `ids[at + o]`.
    fn scattered(&mut self, a: Var, src: Var, at: usize, add: bool) -> Result<Var> {
        let sa = self.shape(a.0);
        let mut out = self.take_dirty(sa.numel())?;
        out.copy_from_slice(self.data(a.0));
        let s = self.data(src.0);
        for (&v, &dst) in s.iter().zip(&self.ids[at..at + s.len()]) {
            if add {
                out[dst] += v;
            } else {
                out[dst] = v;
            }
        }
        let ng = self.nodes[a.0].needs_grad || self.nodes[src.0].needs_grad;
        Ok(self.push(
            sa,
            out,
            Op::Scatter {
                a: a.0,
                src: src.0,
                at,
                add,
            },
            ng,
        ))
    }

    /// Pushes onto the index store the flat positions of the block
    /// `ranges` (half-open, one per dimension) of shape `s`, in row-major
    /// order, and returns the block's shape.
    fn block_ids(&mut self, s: &Shape, ranges: &[(usize, usize)]) -> Result<Shape> {
        if ranges.len() != s.ndim() {
            return Err(mismatch(s.ndim(), ranges.len()));
        }
        let mut dims = [0; MAX_DIMS];
        for (d, &(lo, hi)) in ranges.iter().enumerate() {
            if lo > hi || hi > s.dims()[d] {
                return Err(bad("range out of bounds"));
            }
            dims[d] = hi - lo;
        }
        let sb = Shape::new(&dims[..s.ndim()])?;
        let st = s.strides();
        let mut m = [0; MAX_DIMS];
        self.ids.reserve(sb.numel());
        for o in 0..sb.numel() {
            unravel(o, sb.dims(), &mut m);
            self.ids
                .push((0..s.ndim()).map(|d| (m[d] + ranges[d].0) * st[d]).sum());
        }
        Ok(sb)
    }

    /// The block `ranges` of `a`: half-open `(start, end)` in each
    /// dimension (mimir's `Shrink`).
    pub fn slice(&mut self, a: Var, ranges: &[(usize, usize)]) -> Result<Var> {
        let sa = self.shape_of(a)?;
        let at = self.ids.len();
        let sb = self.block_ids(&sa, ranges)?;
        self.gathered(a, sb, at)
    }

    /// A copy of `a` with the block `ranges` replaced by `src`, which has
    /// the block's shape (PyTorch's `slice_scatter`).
    pub fn slice_scatter(&mut self, a: Var, src: Var, ranges: &[(usize, usize)]) -> Result<Var> {
        let sa = self.shape_of(a)?;
        let ss = self.shape_of(src)?;
        let at = self.ids.len();
        let sb = self.block_ids(&sa, ranges)?;
        if sb != ss {
            self.ids.truncate(at);
            return Err(bad("src must have the block's shape"));
        }
        self.scattered(a, src, at, false)
    }

    /// `a` with `pads[d].0` elements of `value` before and `pads[d].1`
    /// after it in each dimension `d` (mimir's `Pad`).
    pub fn pad(&mut self, a: Var, pads: &[(usize, usize)], value: T) -> Result<Var> {
        let sa = self.shape_of(a)?;
        if pads.len() != sa.ndim() {
            return Err(mismatch(sa.ndim(), pads.len()));
        }
        let mut dims = [0; MAX_DIMS];
        let mut ranges = [(0, 0); MAX_DIMS];
        for (d, &(lo, hi)) in pads.iter().enumerate() {
            let n = sa.dims()[d];
            dims[d] = lo
                .checked_add(n)
                .and_then(|v| v.checked_add(hi))
                .ok_or(bad("padding too large"))?;
            ranges[d] = (lo, lo + n);
        }
        let so = Shape::new(&dims[..sa.ndim()])?;
        let base = self.input_fn(so.dims(), |_| value)?;
        let at = self.ids.len();
        self.block_ids(&so, &ranges[..sa.ndim()])?;
        self.scattered(base, a, at, false)
    }

    /// `a` with the order of elements reversed along each of `axes`.
    pub fn flip(&mut self, a: Var, axes: &[usize]) -> Result<Var> {
        let sa = self.shape_of(a)?;
        let mut rev = [false; MAX_DIMS];
        for &ax in axes {
            if ax >= sa.ndim() {
                return Err(bad("axis out of range"));
            }
            rev[ax] = true;
        }
        let st = sa.strides();
        let d = sa.dims();
        let at = self.ids.len();
        self.ids.reserve(sa.numel());
        let mut m = [0; MAX_DIMS];
        for o in 0..sa.numel() {
            unravel(o, d, &mut m);
            self.ids.push(
                (0..d.len())
                    .map(|i| if rev[i] { d[i] - 1 - m[i] } else { m[i] } * st[i])
                    .sum(),
            );
        }
        self.gathered(a, sa, at)
    }

    /// Every run of `size` elements along `axis`, `step` apart (PyTorch's
    /// `Tensor.unfold`): `axis` becomes the number of runs and a new last
    /// dimension of length `size` holds each run.
    pub fn unfold(&mut self, a: Var, axis: usize, size: usize, step: usize) -> Result<Var> {
        let sa = self.check_axis(a, axis)?;
        let (outer, n, inner) = sa.split_at_axis(axis);
        if size == 0 || step == 0 || size > n {
            return Err(bad("unfold needs 1 ≤ size ≤ length and step ≥ 1"));
        }
        let count = (n - size) / step + 1;
        let mut dims = [0; MAX_DIMS];
        let nd = sa.ndim();
        if nd + 1 > MAX_DIMS {
            return Err(bad("tensors have at most 6 dimensions"));
        }
        dims[..nd].copy_from_slice(sa.dims());
        dims[axis] = count;
        dims[nd] = size;
        let so = Shape::new(&dims[..=nd])?;
        let at = self.ids.len();
        self.ids.reserve(so.numel());
        for o in 0..outer {
            for w in 0..count {
                for i in 0..inner {
                    for s in 0..size {
                        self.ids.push((o * n + w * step + s) * inner + i);
                    }
                }
            }
        }
        self.gathered(a, so, at)
    }

    /// Joins tensors of one shape along a new dimension `axis` (PyTorch's
    /// `stack`).
    pub fn stack(&mut self, parts: &[Var], axis: usize) -> Result<Var> {
        let first = *parts.first().ok_or(crate::error::StatError::EmptyInput)?;
        let s0 = self.shape_of(first)?;
        if axis > s0.ndim() || s0.ndim() + 1 > MAX_DIMS {
            return Err(bad("axis out of range"));
        }
        let mut ng = false;
        for &p in parts {
            if self.shape_of(p)? != s0 {
                return Err(bad("stack needs tensors of one shape"));
            }
            ng |= self.nodes[p.0].needs_grad;
        }
        let mut dims = [0; MAX_DIMS];
        let nd = s0.ndim();
        dims[..axis].copy_from_slice(&s0.dims()[..axis]);
        dims[axis] = parts.len();
        dims[axis + 1..=nd].copy_from_slice(&s0.dims()[axis..]);
        let so = Shape::new(&dims[..=nd])?;
        let (outer, total, inner) = so.split_at_axis(axis);
        let mut out = self.take_dirty(so.numel())?;
        for (at, &p) in parts.iter().enumerate() {
            let x = self.data(p.0);
            for o in 0..outer {
                out[(o * total + at) * inner..(o * total + at + 1) * inner]
                    .copy_from_slice(&x[o * inner..(o + 1) * inner]);
            }
        }
        let links = self.links.len();
        self.links.extend(parts.iter().map(|p| p.0));
        Ok(self.push(
            so,
            out,
            Op::Cat {
                links,
                len: parts.len(),
                axis,
            },
            ng,
        ))
    }

    /// Cuts `a` along `axis` into parts of `sizes` (adding up to its
    /// length there), written to `out` (PyTorch's `split` with sizes).
    pub fn split(&mut self, a: Var, axis: usize, sizes: &[usize], out: &mut [Var]) -> Result<()> {
        let sa = self.check_axis(a, axis)?;
        if out.len() != sizes.len() {
            return Err(mismatch(sizes.len(), out.len()));
        }
        let total = sizes
            .iter()
            .try_fold(0usize, |s, &v| s.checked_add(v))
            .ok_or(bad("sizes too large"))?;
        if total != sa.dims()[axis] {
            return Err(mismatch(sa.dims()[axis], total));
        }
        let mut start = 0;
        for (o, &len) in out.iter_mut().zip(sizes) {
            *o = self.narrow(a, axis, start, len)?;
            start += len;
        }
        Ok(())
    }

    /// `a` without dimension `axis`, which must have length 1.
    pub fn squeeze(&mut self, a: Var, axis: usize) -> Result<Var> {
        let s = self.check_axis(a, axis)?;
        if s.dims()[axis] != 1 {
            return Err(bad("only a dimension of length 1 can be squeezed"));
        }
        let so = s.with_axis(axis, None)?;
        self.reshape(a, so.dims())
    }

    /// `a` with a new dimension of length 1 at `axis` (0 to its rank).
    pub fn unsqueeze(&mut self, a: Var, axis: usize) -> Result<Var> {
        let s = self.shape_of(a)?;
        let nd = s.ndim();
        if axis > nd || nd + 1 > MAX_DIMS {
            return Err(bad("axis out of range"));
        }
        let mut dims = [1; MAX_DIMS];
        dims[..axis].copy_from_slice(&s.dims()[..axis]);
        dims[axis + 1..=nd].copy_from_slice(&s.dims()[axis..]);
        self.reshape(a, &dims[..=nd])
    }

    /// `a` with dimensions `start..=end` merged into one (PyTorch's
    /// `flatten`).
    pub fn flatten(&mut self, a: Var, start: usize, end: usize) -> Result<Var> {
        let s = self.shape_of(a)?;
        if start > end || end >= s.ndim() {
            return Err(bad("flatten needs start ≤ end < rank"));
        }
        let mut dims = [0; MAX_DIMS];
        let d = s.dims();
        dims[..start].copy_from_slice(&d[..start]);
        dims[start] = d[start..=end].iter().product();
        let rest = d.len() - end - 1;
        dims[start + 1..start + 1 + rest].copy_from_slice(&d[end + 1..]);
        self.reshape(a, &dims[..start + 1 + rest])
    }

    /// `a`'s elements sorted along `axis` and the positions along `axis`
    /// they come from, stably (equal elements keep their order), NaN
    /// above every number and −0 equal to +0 (PyTorch's `sort(stable =
    /// True)`). The values' gradient flows back to the positions.
    pub fn sort(&mut self, a: Var, axis: usize, descending: bool) -> Result<(Var, Var)> {
        let n = self.check_axis(a, axis)?.dims()[axis];
        self.ordered(a, axis, n, descending)
    }

    /// The positions along `axis` of the elements of
    /// [`sort`](Self::sort) (PyTorch's `argsort(stable = True)`).
    pub fn argsort(&mut self, a: Var, axis: usize, descending: bool) -> Result<Var> {
        Ok(self.sort(a, axis, descending)?.1)
    }

    /// The `k` largest (or smallest) elements along `axis`, in order, and
    /// their positions; equal elements come in the order of their
    /// positions and NaN is the largest value (PyTorch's `topk`).
    pub fn topk(&mut self, a: Var, k: usize, axis: usize, largest: bool) -> Result<(Var, Var)> {
        let n = self.check_axis(a, axis)?.dims()[axis];
        if k > n {
            return Err(bad("k above the length of the axis"));
        }
        self.ordered(a, axis, k, largest)
    }

    /// The first `keep` elements of each lane along `axis` in sorted
    /// order, and their positions. Lanes sort in parallel; a short top-k
    /// selects before it sorts.
    fn ordered(
        &mut self,
        a: Var,
        axis: usize,
        keep: usize,
        descending: bool,
    ) -> Result<(Var, Var)> {
        let sa = self.shape(a.0);
        let (outer, n, inner) = sa.split_at_axis(axis);
        if n > 0 && T::from_f64((n - 1) as f64).to_f64() != (n - 1) as f64 {
            return Err(bad("positions too large for the element type"));
        }
        let so = sa.with_axis(axis, Some(keep))?;
        let lanes = outer * inner;
        let at = self.ids.len();
        // The flat positions, then every lane's order after them.
        let scratch_len = lanes.checked_mul(n).ok_or(bad("tensor too large"))?;
        self.ids.resize(at + so.numel() + scratch_len, 0);
        let mut pos = self.take_dirty(so.numel())?;
        {
            let x = self.nodes[a.0].value.data();
            let (flat, scratch) = self.ids[at..].split_at_mut(so.numel());
            let log_n = usize::BITS - n.leading_zeros();
            crate::ml::par::rows(scratch, n.max(1), n * log_n as usize, |first, block| {
                for (b, lane) in block.chunks_exact_mut(n.max(1)).enumerate() {
                    let l = first + b;
                    let (o, i) = (l / inner, l % inner);
                    for (j, p) in lane.iter_mut().enumerate() {
                        *p = j;
                    }
                    let val = |j: usize| x[(o * n + j) * inner + i];
                    let cmp = |p: &usize, q: &usize| {
                        let c = order(val(*p), val(*q));
                        let c = if descending { c.reverse() } else { c };
                        c.then(p.cmp(q))
                    };
                    if keep < n && keep * 8 < n {
                        if keep > 0 {
                            lane.select_nth_unstable_by(keep - 1, cmp);
                            lane[..keep].sort_unstable_by(cmp);
                        }
                    } else {
                        lane.sort_unstable_by(cmp);
                    }
                }
            });
            for l in 0..lanes {
                let (o, i) = (l / inner, l % inner);
                for (j, &p) in scratch[l * n..l * n + keep].iter().enumerate() {
                    let out = (o * keep + j) * inner + i;
                    flat[out] = (o * n + p) * inner + i;
                    pos[out] = T::from_f64(p as f64);
                }
            }
        }
        self.ids.truncate(at + so.numel());
        let values = self.gathered(a, so, at)?;
        let p = self.push(so, pos, Op::Leaf, false);
        Ok((values, p))
    }

    /// The position of the largest element along `axis`, which is removed
    /// (the first one on a tie; NaN counts as the largest). No gradient.
    pub fn argmax(&mut self, a: Var, axis: usize) -> Result<Var> {
        let sa = self.check_axis(a, axis)?;
        let (outer, n, inner) = sa.split_at_axis(axis);
        if n == 0 {
            return Err(crate::error::StatError::EmptyInput);
        }
        let so = sa.with_axis(axis, None)?;
        let at = self.ids.len();
        {
            let x = self.nodes[a.0].value.data();
            for o in 0..outer {
                for i in 0..inner {
                    let mut best = 0;
                    let mut bv = x[o * n * inner + i];
                    for j in 1..n {
                        if bv.is_nan() {
                            break;
                        }
                        let v = x[(o * n + j) * inner + i];
                        if v > bv || v.is_nan() {
                            best = j;
                            bv = v;
                        }
                    }
                    self.ids.push(best);
                }
            }
        }
        let r = {
            let pos = std::mem::take(&mut self.ids);
            let r = self.positions(so, &pos[at..]);
            self.ids = pos;
            r
        };
        self.ids.truncate(at);
        r
    }

    /// The running maxima along `axis` and the positions they were found
    /// at (PyTorch's `cummax`): NaN carries on, and a tie or a NaN takes
    /// the later position. The gradient flows to those positions.
    pub fn cummax(&mut self, a: Var, axis: usize) -> Result<(Var, Var)> {
        let sa = self.check_axis(a, axis)?;
        let (outer, n, inner) = sa.split_at_axis(axis);
        let at = self.ids.len();
        let mut pos = self.take_dirty(sa.numel())?;
        {
            let x = self.nodes[a.0].value.data();
            self.ids.resize(at + sa.numel(), 0);
            let flat = &mut self.ids[at..];
            for o in 0..outer {
                for i in 0..inner {
                    let mut best = 0;
                    for j in 0..n {
                        let here = (o * n + j) * inner + i;
                        let cur = x[(o * n + best) * inner + i];
                        let v = x[here];
                        if j == 0 || v >= cur || v.is_nan() {
                            best = j;
                        }
                        flat[here] = (o * n + best) * inner + i;
                        pos[here] = T::from_f64(best as f64);
                    }
                }
            }
        }
        if n > 0 && T::from_f64((n - 1) as f64).to_f64() != (n - 1) as f64 {
            self.ids.truncate(at);
            self.give(pos);
            return Err(bad("positions too large for the element type"));
        }
        let values = self.gathered(a, sa, at)?;
        let p = self.push(sa, pos, Op::Leaf, false);
        Ok((values, p))
    }

    /// The running sums along `axis` (PyTorch's `cumsum`), added in `f64`.
    pub fn cumsum(&mut self, a: Var, axis: usize) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.check_axis(a, axis)?;
        let (outer, n, inner) = sa.split_at_axis(axis);
        let mut out = self.take_dirty(sa.numel())?;
        let x = self.data(a.0);
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0f64;
                for j in 0..n {
                    let at = (o * n + j) * inner + i;
                    acc += x[at].to_f64();
                    out[at] = T::from_f64(acc);
                }
            }
        }
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(sa, out, Op::CumSum(a.0, axis), ng))
    }

    /// `ln Σ_{j ≤ i} e^{a_j}` along `axis` (PyTorch's `logcumsumexp`),
    /// without overflow.
    pub fn logcumsumexp(&mut self, a: Var, axis: usize) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.check_axis(a, axis)?;
        let (outer, n, inner) = sa.split_at_axis(axis);
        let mut out = self.take_dirty(sa.numel())?;
        let x = self.data(a.0);
        for o in 0..outer {
            for i in 0..inner {
                let mut r = f64::NEG_INFINITY;
                for j in 0..n {
                    let at = (o * n + j) * inner + i;
                    r = log_add(r, x[at].to_f64());
                    out[at] = T::from_f64(r);
                }
            }
        }
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(sa, out, Op::LogCumSumExp(a.0, axis), ng))
    }

    /// The sample variance along `axis`, dividing by `n − 1` (PyTorch's
    /// `var`): NaN for one element.
    pub fn var(&mut self, a: Var, axis: usize, keepdim: bool) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.check_axis(a, axis)?;
        let (outer, n, inner) = sa.split_at_axis(axis);
        let so = sa.with_axis(axis, keepdim.then_some(1))?;
        let mut out = self.take_dirty(outer * inner)?;
        let x = self.data(a.0);
        for o in 0..outer {
            for i in 0..inner {
                let at = |j: usize| x[(o * n + j) * inner + i].to_f64();
                let mean = (0..n).map(at).sum::<f64>() / n as f64;
                let ss: f64 = (0..n).map(|j| (at(j) - mean) * (at(j) - mean)).sum();
                out[o * inner + i] = T::from_f64(ss / (n as f64 - 1.0));
            }
        }
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(so, out, Op::Var(a.0, axis), ng))
    }

    /// The minimum along `axis` (NaN carries on; the gradient goes to the
    /// first minimum).
    pub fn min(&mut self, a: Var, axis: usize, keepdim: bool) -> Result<Var> {
        let sa = self.check_axis(a, axis)?;
        let (outer, n, inner) = sa.split_at_axis(axis);
        if n == 0 {
            return Err(crate::error::StatError::EmptyInput);
        }
        let so = sa.with_axis(axis, keepdim.then_some(1))?;
        let mut out = self.take_dirty(outer * inner)?;
        let x = self.data(a.0);
        for o in 0..outer {
            let row = &mut out[o * inner..(o + 1) * inner];
            row.copy_from_slice(&x[o * n * inner..(o * n + 1) * inner]);
            for j in 1..n {
                let src = &x[(o * n + j) * inner..(o * n + j + 1) * inner];
                for (r, &v) in row.iter_mut().zip(src) {
                    if v < *r || v.is_nan() {
                        *r = v;
                    }
                }
            }
        }
        let ng = self.nodes[a.0].needs_grad;
        Ok(self.push(so, out, Op::Min(a.0, axis), ng))
    }

    /// `x` where `cond` is not 0 (NaN counts as not 0), else `y`,
    /// broadcasting all three. No gradient flows to `cond`.
    pub fn where_(&mut self, cond: Var, x: Var, y: Var) -> Result<Var> {
        let (sc, sx, sy) = (self.shape_of(cond)?, self.shape_of(x)?, self.shape_of(y)?);
        let so = sc.broadcast(&sx)?.broadcast(&sy)?;
        let mut out = self.take_dirty(so.numel())?;
        let mut tmp = self.take_dirty(so.numel())?;
        {
            let (xv, yv) = (self.data(x.0), self.data(y.0));
            let zero = [T::ZERO];
            let s0 = Shape::default();
            k::broadcast(xv, &sx, &zero, &s0, &mut out, &so, |v, _| v);
            k::broadcast(yv, &sy, &zero, &s0, &mut tmp, &so, |v, _| v);
            let c = self.data(cond.0);
            for_cond(&sc, &so, |o, flat| {
                if c[flat] == T::ZERO {
                    out[o] = tmp[o];
                }
            });
        }
        self.give(tmp);
        let ng = self.nodes[x.0].needs_grad || self.nodes[y.0].needs_grad;
        Ok(self.push(
            so,
            out,
            Op::Where {
                c: cond.0,
                x: x.0,
                y: y.0,
            },
            ng,
        ))
    }

    /// The gradients of the operations of this file.
    pub(super) fn back_more(&mut self, op: Op<T>, i: usize, so: Shape, dy: &[T]) -> Result<()> {
        match op {
            Op::Gather { a, at } => {
                let mut g = self.take(self.shape(a).numel())?;
                for (&d, &src) in dy.iter().zip(&self.ids[at..at + dy.len()]) {
                    g[src] += d;
                }
                self.acc(a, g);
            }
            Op::Scatter { a, src, at, add } => {
                let ns = self.shape(src).numel();
                if self.ng(src) {
                    let mut g = self.take_dirty(ns)?;
                    for (o, &dst) in g.iter_mut().zip(&self.ids[at..at + ns]) {
                        *o = dy[dst];
                    }
                    self.acc(src, g);
                }
                if self.ng(a) {
                    let mut g = self.take_dirty(dy.len())?;
                    g.copy_from_slice(dy);
                    if !add {
                        for &dst in &self.ids[at..at + ns] {
                            g[dst] = T::ZERO;
                        }
                    }
                    self.acc(a, g);
                }
            }
            Op::Where { c, x, y } => {
                let sc = self.shape(c);
                for (target, take_x) in [(x, true), (y, false)] {
                    if !self.ng(target) {
                        continue;
                    }
                    let mut full = self.take_dirty(so.numel())?;
                    {
                        let cv = self.data(c);
                        for_cond(&sc, &so, |o, flat| {
                            full[o] = if (cv[flat] != T::ZERO) == take_x {
                                dy[o]
                            } else {
                                T::ZERO
                            };
                        });
                    }
                    let st = self.shape(target);
                    if st == so {
                        self.acc(target, full);
                    } else {
                        let mut g = self.take_dirty(st.numel())?;
                        k::reduce_to(&full, &so, &mut g, &st);
                        self.give(full);
                        self.acc(target, g);
                    }
                }
            }
            Op::CumSum(a, axis) => {
                let (outer, n, inner) = so.split_at_axis(axis);
                let mut g = self.take_dirty(so.numel())?;
                for o in 0..outer {
                    for j in 0..inner {
                        let mut acc = 0.0f64;
                        for t in (0..n).rev() {
                            let at = (o * n + t) * inner + j;
                            acc += dy[at].to_f64();
                            g[at] = T::from_f64(acc);
                        }
                    }
                }
                self.acc(a, g);
            }
            Op::LogCumSumExp(a, axis) => {
                let (outer, n, inner) = so.split_at_axis(axis);
                let mut g = self.take_dirty(so.numel())?;
                let (x, y) = (self.data(a), self.data(i));
                for o in 0..outer {
                    for j in 0..inner {
                        // S_t = Σ_{u ≥ t} dy_u e^{y_t − y_u}: every factor is
                        // at most 1, since y does not fall along the axis.
                        let mut s = 0.0f64;
                        let mut next = f64::NEG_INFINITY;
                        for t in (0..n).rev() {
                            let at = (o * n + t) * inner + j;
                            let yt = y[at].to_f64();
                            let f = if t + 1 == n || yt == f64::NEG_INFINITY {
                                0.0
                            } else {
                                (yt - next).exp()
                            };
                            s = dy[at].to_f64() + f * s;
                            next = yt;
                            let xt = x[at].to_f64();
                            g[at] = if xt == f64::NEG_INFINITY {
                                T::ZERO
                            } else {
                                T::from_f64((xt - yt).exp() * s)
                            };
                        }
                    }
                }
                self.acc(a, g);
            }
            Op::Var(a, axis) => {
                let sa = self.shape(a);
                let (outer, n, inner) = sa.split_at_axis(axis);
                let mut g = self.take_dirty(sa.numel())?;
                let x = self.data(a);
                let scale = 2.0 / (n as f64 - 1.0);
                for o in 0..outer {
                    for j in 0..inner {
                        let at = |t: usize| (o * n + t) * inner + j;
                        let mean = (0..n).map(|t| x[at(t)].to_f64()).sum::<f64>() / n as f64;
                        let d = dy[o * inner + j].to_f64();
                        for t in 0..n {
                            g[at(t)] = T::from_f64(scale * (x[at(t)].to_f64() - mean) * d);
                        }
                    }
                }
                self.acc(a, g);
            }
            Op::Min(a, axis) => {
                let sa = self.shape(a);
                let (outer, n, inner) = sa.split_at_axis(axis);
                let mut g = self.take(sa.numel())?;
                let (x, y) = (self.data(a), self.data(i));
                for o in 0..outer {
                    for j in 0..inner {
                        let yv = y[o * inner + j];
                        for t in 0..n {
                            let at = (o * n + t) * inner + j;
                            if x[at] == yv || (yv.is_nan() && x[at].is_nan()) {
                                g[at] = dy[o * inner + j];
                                break;
                            }
                        }
                    }
                }
                self.acc(a, g);
            }
            Op::Conv3d(x, w, p) => self.back_conv3d(x, w, p, dy)?,
            Op::Gamma(alpha) => self.back_gamma(alpha, i, dy)?,
            Op::Fft { a, axis, kind } => self.back_fft(a, axis, kind, i, dy)?,
            Op::Checkpoint { f, at, n } => self.back_checkpoint(f, at, n, dy)?,
            Op::Aggregate { x, w, at, e, heads } => self.back_aggregate(x, w, at, e, heads, dy)?,
            Op::SegmentSum { v, at, e } => self.back_segment_sum(v, at, e, dy)?,
            op => self.back_linalg(op, i, dy)?,
        }
        Ok(())
    }
}

/// Calls `f(o, c)` for each flat position `o` of shape `so` with `c` the
/// position in `sc` (which broadcasts to `so`) it reads.
fn for_cond(sc: &Shape, so: &Shape, mut f: impl FnMut(usize, usize)) {
    if sc == so {
        (0..so.numel()).for_each(|o| f(o, o));
        return;
    }
    let st = sc.strides();
    let off = so.ndim() - sc.ndim();
    let mut m = [0; MAX_DIMS];
    for o in 0..so.numel() {
        unravel(o, so.dims(), &mut m);
        let flat = (0..sc.ndim())
            .filter(|&d| sc.dims()[d] != 1)
            .map(|d| m[off + d] * st[d])
            .sum();
        f(o, flat);
    }
}

/// `ln(eᵃ + eᵇ)` without overflow.
fn log_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b || b.is_nan() { (a, b) } else { (b, a) };
    if hi == f64::NEG_INFINITY {
        return hi;
    }
    if hi.is_nan() || lo.is_nan() {
        return f64::NAN;
    }
    if hi == f64::INFINITY {
        return hi;
    }
    hi + (lo - hi).exp().ln_1p()
}

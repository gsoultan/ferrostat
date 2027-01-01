//! Slice kernels behind the tape's operations. None allocates: callers pass
//! every output and scratch buffer. Work splits into whole output rows (or
//! elements), each computed by one thread in a fixed order, so results do
//! not depend on the number of threads.

use super::{Float, Shape, MAX_DIMS};
use crate::engine::wide;

/// Compiles functions for each kind of CPU, picked at run time.
macro_rules! vectors {
    ($($(#[$doc:meta])* $v:vis fn $name:ident<$l:lifetime, $t:ident>($($arg:ident: $ty:ty),* $(,)?) $(-> $r:ty)? $body:block)*) => {$(
        $(#[$doc])*
        $v fn $name<$l, $t: crate::tensor::Float>($($arg: $ty),*) $(-> $r)? {
            struct Run<$l, $t: crate::tensor::Float> {
                $($arg: $ty,)*
                life: std::marker::PhantomData<&$l $t>,
            }
            impl<$l, $t: crate::tensor::Float> crate::engine::Job for Run<$l, $t> {
                type Out = vectors!(@out $($r)?);
                #[inline(always)]
                fn run(self) -> Self::Out {
                    let Self { $($arg,)* .. } = self;
                    $body
                }
            }
            crate::engine::simd(Run { $($arg,)* life: std::marker::PhantomData })
        }
    )*};
    (@out) => { () };
    (@out $r:ty) => { $r };
}
use crate::ml::par;
pub(crate) use vectors;

/// `out[i] = f(x[i])`.
pub(crate) fn map<T: Float>(x: &[T], out: &mut [T], f: impl Fn(T) -> T + Sync) {
    par::rows(out, 1, 4, |first, block| {
        wide(|| {
            for (o, &v) in block.iter_mut().zip(&x[first..]) {
                *o = f(v);
            }
        });
    });
}

/// `out[i] = f(x[i], y[i])` over equal-length slices.
pub(crate) fn zip_map<T: Float>(x: &[T], y: &[T], out: &mut [T], f: impl Fn(T, T) -> T + Sync) {
    par::rows(out, 1, 4, |first, block| {
        wide(|| {
            for ((o, &a), &b) in block.iter_mut().zip(&x[first..]).zip(&y[first..]) {
                *o = f(a, b);
            }
        });
    });
}

/// `d[i] = f(d[i])`.
pub(crate) fn update_all<T: Float>(d: &mut [T], f: impl Fn(T) -> T + Sync) {
    par::rows(d, 1, 4, |_, block| {
        wide(|| {
            block.iter_mut().for_each(|d| *d = f(*d));
        });
    });
}

/// Makes the gradients 0 that are so small that their products with weights
/// and inputs may not be normal numbers, below 2⁻¹⁰⁰ for `f32`. Examples a
/// network is sure of have such gradients. They teach it nothing, but x86
/// processors take a hundred times as long to compute with numbers that small.
/// A dual number stays as it is, for its derivative may be large where its
/// value is 0.
pub(crate) fn drop_faint<T: Float>(d: &mut [T]) {
    if T::DUAL {
        return;
    }
    let least = T::MIN_POSITIVE * T::from_f64(f64::from(1u32 << 26));
    update_all(d, |v| if v.abs() < least { T::ZERO } else { v });
}

/// `d[i] = f(x[i], d[i])` over equal-length slices.
pub(crate) fn update<T: Float>(d: &mut [T], x: &[T], f: impl Fn(T, T) -> T + Sync) {
    par::rows(d, 1, 4, |first, block| {
        wide(|| {
            for (d, &x) in block.iter_mut().zip(&x[first..]) {
                *d = f(x, *d);
            }
        });
    });
}

/// `out[i] = f(x[i], y[i], z[i])`.
pub(crate) fn zip3_map<T: Float>(
    x: &[T],
    y: &[T],
    z: &[T],
    out: &mut [T],
    f: impl Fn(T, T, T) -> T + Sync,
) {
    par::rows(out, 1, 6, |first, block| {
        wide(|| {
            for (((o, &a), &b), &c) in block
                .iter_mut()
                .zip(&x[first..])
                .zip(&y[first..])
                .zip(&z[first..])
            {
                *o = f(a, b, c);
            }
        });
    });
}

/// The strides of `s` aligned to the right of an `n`-dimensional shape,
/// 0 along dimensions it broadcasts over.
fn aligned_strides(s: &Shape, out: &Shape) -> [usize; MAX_DIMS] {
    let n = out.ndim();
    let st = s.strides();
    let mut r = [0; MAX_DIMS];
    let off = n - s.ndim();
    for i in 0..s.ndim() {
        if s.dims()[i] != 1 {
            r[off + i] = st[i];
        }
    }
    r
}

/// `out` and shapes that broadcast to it, with neighbouring dimensions that
/// every one of them keeps or repeats alike made one: longer rows.
fn merged<const N: usize>(out: &Shape, of: [&Shape; N]) -> Option<(Shape, [Shape; N])> {
    let n = out.ndim();
    let keeps = |s: &Shape, d: usize| {
        let at = (d + s.ndim()).checked_sub(n);
        at.is_some_and(|i| s.dims()[i] == out.dims()[d])
    };
    let (mut dims, mut kept) = ([1; MAX_DIMS], [[false; N]; MAX_DIMS]);
    let mut m = 0;
    for (d, &len) in out.dims().iter().enumerate() {
        if len == 1 {
            continue;
        }
        let k = of.map(|s| keeps(s, d));
        if m > 0 && kept[m - 1] == k {
            dims[m - 1] *= len;
        } else {
            (dims[m], kept[m]) = (len, k);
            m += 1;
        }
    }
    let whole = Shape::new(&dims[..m]).ok()?;
    let mut parts = [whole; N];
    for (i, p) in parts.iter_mut().enumerate() {
        let mut own = dims;
        for (o, k) in own.iter_mut().zip(&kept[..m]) {
            if !k[i] {
                *o = 1;
            }
        }
        *p = Shape::new(&own[..m]).ok()?;
    }
    Some((whole, parts))
}

/// Offsets into two broadcast operands of the start of output row `row`
/// (rows run along the last output dimension).
#[inline]
fn row_offsets(
    row: usize,
    out: &Shape,
    sa: &[usize; MAX_DIMS],
    sb: &[usize; MAX_DIMS],
) -> (usize, usize) {
    let n = out.ndim();
    let (mut r, mut oa, mut ob) = (row, 0, 0);
    for d in (0..n.saturating_sub(1)).rev() {
        let len = out.dims()[d];
        let i = r % len;
        r /= len;
        oa += i * sa[d];
        ob += i * sb[d];
    }
    (oa, ob)
}

/// `out = f(a, b)` with NumPy broadcasting to `so`.
pub(crate) fn broadcast<T: Float>(
    a: &[T],
    sa: &Shape,
    b: &[T],
    sb: &Shape,
    out: &mut [T],
    so: &Shape,
    f: impl Fn(T, T) -> T + Sync,
) {
    if sa == so && sb == so {
        return zip_map(a, b, out, f);
    }
    if b.len() == 1 && sa == so {
        let bv = b[0];
        return map(a, out, |x| f(x, bv));
    }
    if a.len() == 1 && sb == so {
        let av = a[0];
        return map(b, out, |y| f(av, y));
    }
    let short = merged(so, [sa, sb]);
    let (so, [sa, sb]) = short
        .as_ref()
        .map_or((so, [sa, sb]), |(o, [a, b])| (o, [a, b]));
    let stra = aligned_strides(sa, so);
    let strb = aligned_strides(sb, so);
    let n = so.ndim();
    let width = if n == 0 { 1 } else { so.dims()[n - 1] };
    let (la, lb) = if n == 0 {
        (0, 0)
    } else {
        (stra[n - 1], strb[n - 1])
    };
    par::rows(out, width, width * 2, |first, block| {
        wide(|| {
            for (r, row) in block.chunks_exact_mut(width.max(1)).enumerate() {
                let (oa, ob) = row_offsets(first + r, so, &stra, &strb);
                match (la, lb) {
                    (1, 1) => {
                        for ((o, &x), &y) in row.iter_mut().zip(&a[oa..]).zip(&b[ob..]) {
                            *o = f(x, y);
                        }
                    }
                    (1, 0) => {
                        let y = b[ob];
                        for (o, &x) in row.iter_mut().zip(&a[oa..]) {
                            *o = f(x, y);
                        }
                    }
                    (0, 1) => {
                        let x = a[oa];
                        for (o, &y) in row.iter_mut().zip(&b[ob..]) {
                            *o = f(x, y);
                        }
                    }
                    _ => {
                        for (j, o) in row.iter_mut().enumerate() {
                            *o = f(a[oa + j * la], b[ob + j * lb]);
                        }
                    }
                }
            }
        });
    });
}

/// `a += b`, for `b` that broadcasts to `a`'s shape.
pub(crate) fn add_to<T: Float>(a: &mut [T], sa: &Shape, b: &[T], sb: &Shape) {
    if sa == sb {
        return update(a, b, |y, x| x + y);
    }
    let short = merged(sa, [sb]);
    let (sa, sb) = short.as_ref().map_or((sa, sb), |(o, [b])| (o, b));
    let n = sa.ndim();
    let (st, zero) = (aligned_strides(sb, sa), [0; MAX_DIMS]);
    let width = if n == 0 { 1 } else { sa.dims()[n - 1] };
    let along = n > 0 && st[n - 1] == 1;
    par::rows(a, width, width * 2, |first, block| {
        wide(|| {
            for (r, row) in block.chunks_exact_mut(width.max(1)).enumerate() {
                let at = row_offsets(first + r, sa, &st, &zero).0;
                if along {
                    row.iter_mut().zip(&b[at..]).for_each(|(x, &y)| *x += y);
                } else {
                    let y = b[at];
                    row.iter_mut().for_each(|x| *x += y);
                }
            }
        });
    });
}

/// `dst` (shape `sd`, which broadcasts to `ss`) = the sum of `src` over
/// the dimensions `dst` broadcasts along.
pub(crate) fn reduce_to<T: Float>(src: &[T], ss: &Shape, dst: &mut [T], sd: &Shape) {
    if ss == sd {
        return map(src, dst, |v| v);
    }
    dst.iter_mut().for_each(|v| *v = T::ZERO);
    let short = merged(ss, [sd]);
    let (ss, sd) = short.as_ref().map_or((ss, sd), |(o, [d])| (o, d));
    let n = ss.ndim();
    if n == 0 {
        dst[0] = src[0];
        return;
    }
    let strd = aligned_strides(sd, ss);
    let zero = [0; MAX_DIMS];
    let width = ss.dims()[n - 1];
    let ld = strd[n - 1];
    let add = |r: usize, base: usize, dst: &mut [T]| {
        let row = &src[r * width..][..width];
        let od = row_offsets(r, ss, &strd, &zero).0 - base;
        if ld == 1 {
            for (o, &v) in dst[od..od + width].iter_mut().zip(row) {
                *o += v;
            }
        } else {
            dst[od] += sum(row);
        }
    };
    let rows = src.len() / width.max(1);
    // The first dimension kept, if not the last: its parts are apart in
    // `dst`, so threads share them out. Every element adds up in the same
    // order either way.
    if let Some(d) = (0..n - 1).find(|&d| strd[d] > 0) {
        let (kept, size) = (ss.dims()[d], strd[d]);
        let inner = ss.dims()[d + 1..n - 1].iter().product::<usize>();
        let outer = rows / (kept * inner).max(1);
        par::rows(dst, size, src.len() / kept.max(1), |first, block| {
            wide(|| {
                for (j, part) in block.chunks_exact_mut(size).enumerate() {
                    let j = first + j;
                    for o in 0..outer {
                        for q in 0..inner {
                            add((o * kept + j) * inner + q, j * size, part);
                        }
                    }
                }
            });
        });
    } else {
        wide(|| (0..rows).for_each(|r| add(r, 0, dst)));
    }
}

/// A sum with eight running lanes (vectorizes; less rounding than one).
#[inline(always)]
pub(crate) fn sum<T: Float>(x: &[T]) -> T {
    let mut lanes = [T::ZERO; 8];
    let (chunks, rest) = x.as_chunks::<8>();
    for c in chunks {
        for (l, &v) in lanes.iter_mut().zip(c) {
            *l += v;
        }
    }
    let mut s = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    for &v in rest {
        s += v;
    }
    s
}

/// Sums that a core adds to side by side.
const LANES: usize = 16;

vectors! {
    /// The mean and the variance of a channel of `x`: of `len` elements every
    /// `apart`, `count` in all.
    pub(crate) fn moments<'a, T>(x: &'a [T], len: usize, apart: usize, count: f64) -> [f64; 2] {
        let mut sums = [0.0f64; LANES];
        for part in x.chunks(apart.max(1)) {
            for some in part[..len].chunks(LANES) {
                for (s, &v) in sums.iter_mut().zip(some) {
                    *s += v.to_f64();
                }
            }
        }
        let mean = sums.iter().sum::<f64>() / count;
        let mut sums = [0.0f64; LANES];
        for part in x.chunks(apart.max(1)) {
            for some in part[..len].chunks(LANES) {
                for (s, &v) in sums.iter_mut().zip(some) {
                    *s += (v.to_f64() - mean).powi(2);
                }
            }
        }
        [mean, sums.iter().sum::<f64>() / count]
    }

    /// For the same elements of a channel of `x` and of the gradient `dy` of
    /// what it was normalized to: the sums of `dy`, and of `dy` times that.
    pub(crate) fn moments_back<'a, T>(
        x: &'a [T],
        dy: &'a [T],
        len: usize,
        apart: usize,
        mean: T,
        inv: T,
    ) -> [f64; 2] {
        let (mut sums, mut with) = ([0.0f64; LANES], [0.0f64; LANES]);
        for (x, dy) in x.chunks(apart.max(1)).zip(dy.chunks(apart.max(1))) {
            for (x, dy) in x[..len].chunks(LANES).zip(dy[..len].chunks(LANES)) {
                for (((s, w), &v), &d) in sums.iter_mut().zip(&mut with).zip(x).zip(dy) {
                    let d = d.to_f64();
                    *s += d;
                    *w += d * ((v - mean) * inv).to_f64();
                }
            }
        }
        [sums.iter().sum(), with.iter().sum()]
    }

    /// Rows `first…`, of `len` elements each, of what `x` is normalized to.
    /// Its channels take turns, and `by` has their means, inverse deviations,
    /// scales and shifts.
    pub(crate) fn normed<'a, T>(
        x: &'a [T],
        len: usize,
        first: usize,
        by: [&'a [T]; 4],
        out: &'a mut [T],
    ) {
        let [mean, inv, scale, shift] = by;
        for (row, out) in (first..).zip(out.chunks_exact_mut(len)) {
            let ch = row % mean.len();
            let by = scale[ch] * inv[ch];
            let more = shift[ch] - by * mean[ch];
            for (o, &v) in out.iter_mut().zip(&x[row * len..][..len]) {
                *o = v * by + more;
            }
        }
    }

    /// The same rows of the gradient of `x`, given that of what it was
    /// normalized to, `dy`. `by` has the channels' means, inverse deviations
    /// and scales, and the means of `dy` and of `dy` times that.
    pub(crate) fn normed_back<'a, T>(
        x: &'a [T],
        dy: &'a [T],
        len: usize,
        first: usize,
        by: [&'a [T]; 5],
        out: &'a mut [T],
    ) {
        let [mean, inv, scale, less, with] = by;
        for (row, out) in (first..).zip(out.chunks_exact_mut(len)) {
            let ch = row % mean.len();
            let (mean, inv, less, with) = (mean[ch], inv[ch], less[ch], with[ch]);
            let by = scale[ch] * inv;
            let (x, dy) = (&x[row * len..][..len], &dy[row * len..][..len]);
            for ((o, &d), &v) in out.iter_mut().zip(dy).zip(x) {
                *o = by * (d - less - (v - mean) * inv * with);
            }
        }
    }
}

/// `out[o, i] = Σ_k x[o, k, i]` for `x` viewed as `outer × n × inner`.
pub(crate) fn sum_axis<T: Float>(x: &[T], outer: usize, n: usize, inner: usize, out: &mut [T]) {
    if inner == 1 {
        par::rows(out, 1, n, |first, block| {
            for (o, v) in block.iter_mut().enumerate() {
                let s = (first + o) * n;
                *v = sum(&x[s..s + n]);
            }
        });
        return;
    }
    let _ = outer;
    par::rows(out, inner, n * inner, |first, block| {
        for (b, row) in block.chunks_exact_mut(inner).enumerate() {
            let o = first + b;
            row.iter_mut().for_each(|v| *v = T::ZERO);
            for k in 0..n {
                let src = &x[(o * n + k) * inner..(o * n + k + 1) * inner];
                for (r, &v) in row.iter_mut().zip(src) {
                    *r += v;
                }
            }
        }
    });
}

/// `out[o, i] = max_k x[o, k, i]` (NaN propagates).
pub(crate) fn max_axis<T: Float>(x: &[T], n: usize, inner: usize, out: &mut [T]) {
    par::rows(out, inner, n * inner, |first, block| {
        for (b, row) in block.chunks_exact_mut(inner).enumerate() {
            let o = first + b;
            row.copy_from_slice(&x[o * n * inner..(o * n + 1) * inner]);
            for k in 1..n {
                let src = &x[(o * n + k) * inner..(o * n + k + 1) * inner];
                for (r, &v) in row.iter_mut().zip(src) {
                    if v > *r || v.is_nan() {
                        *r = v;
                    }
                }
            }
        }
    });
}

/// Softmax (or log-softmax) along the middle axis of `outer × n × inner`.
pub(crate) fn softmax<T: Float>(x: &[T], n: usize, inner: usize, out: &mut [T], log: bool) {
    par::rows(out, n * inner, 3 * n * inner, |first, block| {
        for (b, dst) in block.chunks_exact_mut(n * inner).enumerate() {
            let o = first + b;
            let src = &x[o * n * inner..(o + 1) * n * inner];
            if inner == 1 {
                softmax_row(src, dst, log);
                continue;
            }
            for i in 0..inner {
                let mut m = T::NEG_INFINITY;
                for k in 0..n {
                    m = m.max(src[k * inner + i]);
                }
                if !m.is_finite() {
                    // All −∞ (nothing visible) or an infinity: no shift.
                    m = if m == T::NEG_INFINITY { T::ZERO } else { m };
                }
                let mut s = T::ZERO;
                for k in 0..n {
                    let e = (src[k * inner + i] - m).exp();
                    dst[k * inner + i] = e;
                    s += e;
                }
                if log {
                    let ls = s.ln() + m;
                    for k in 0..n {
                        dst[k * inner + i] = src[k * inner + i] - ls;
                    }
                } else {
                    let inv = T::ONE / s;
                    for k in 0..n {
                        dst[k * inner + i] *= inv;
                    }
                }
            }
        }
    });
}

/// The largest of `x`, or 0 where that is −∞ (NaN ignored).
#[inline(always)]
fn peak<T: Float>(x: &[T]) -> T {
    let more = |a: T, b: T| if b > a { b } else { a };
    let mut lanes = [T::NEG_INFINITY; 16];
    let (chunks, rest) = x.as_chunks::<16>();
    for c in chunks {
        for (l, &v) in lanes.iter_mut().zip(c) {
            *l = more(*l, v);
        }
    }
    let m = lanes
        .iter()
        .chain(rest)
        .fold(T::NEG_INFINITY, |a, &b| more(a, b));
    if m == T::NEG_INFINITY {
        T::ZERO
    } else {
        m
    }
}

vectors! {
    fn softmax_row<'a, T>(x: &'a [T], out: &'a mut [T], log: bool) {
        let m = peak(x);
        for (o, &v) in out.iter_mut().zip(x) {
            *o = (v - m).exp();
        }
        let s = sum(out);
        if log {
            let ls = s.ln() + m;
            for (o, &v) in out.iter_mut().zip(x) {
                *o = v - ls;
            }
        } else {
            let inv = T::ONE / s;
            for o in out {
                *o *= inv;
            }
        }
    }

    fn softmax_row_back<'a, T>(y: &'a [T], dy: &'a [T], g: &'a mut [T], log: bool) {
        let s = if log { sum(dy) } else { dot(y, dy) };
        if log {
            for ((g, &y), &d) in g.iter_mut().zip(y).zip(dy) {
                *g = d - y.exp() * s;
            }
        } else {
            for ((g, &y), &d) in g.iter_mut().zip(y).zip(dy) {
                *g = y * (d - s);
            }
        }
    }

    /// `ln Σ eˣ`.
    pub(crate) fn log_sum_exp<'a, T>(x: &'a [T]) -> T {
        let m = peak(x);
        let mut lanes = [T::ZERO; 16];
        let (chunks, rest) = x.as_chunks::<16>();
        for c in chunks {
            for (l, &v) in lanes.iter_mut().zip(c) {
                *l += (v - m).exp();
            }
        }
        for (l, &v) in lanes.iter_mut().zip(rest) {
            *l += (v - m).exp();
        }
        sum(&lanes).ln() + m
    }
}

/// The gradient of [`softmax`] with respect to `x`, given its result `y`
/// and that one's gradient.
pub(crate) fn softmax_back<T: Float>(
    y: &[T],
    dy: &[T],
    n: usize,
    inner: usize,
    out: &mut [T],
    log: bool,
) {
    par::rows(out, n * inner, 3 * n * inner, |first, block| {
        for (b, g) in block.chunks_exact_mut(n * inner).enumerate() {
            let at = (first + b) * n * inner;
            let (y, dy) = (&y[at..][..n * inner], &dy[at..][..n * inner]);
            if inner == 1 {
                softmax_row_back(y, dy, g, log);
                continue;
            }
            for j in 0..inner {
                let rows = (j..n * inner).step_by(inner);
                if log {
                    let s: T = rows.clone().map(|t| dy[t]).sum();
                    rows.for_each(|t| g[t] = dy[t] - y[t].exp() * s);
                } else {
                    let s: T = rows.clone().map(|t| dy[t] * y[t]).sum();
                    rows.for_each(|t| g[t] = y[t] * (dy[t] - s));
                }
            }
        }
    });
}

/// Rows of `c` at a time (register blocking), `k` in blocks of `KC` and
/// columns in blocks of `NC` so that the block of `b` stays in cache.
const KC: usize = 256;
const NC: usize = 1024;

/// `c (+)= a · b` for `a` (`rows × k`) and `b` (`k × n`), `c` `rows × n`.
fn gemm_rows<T: Float>(a: &[T], b: &[T], c: &mut [T], k: usize, n: usize, acc: bool) {
    if !acc {
        c.iter_mut().for_each(|v| *v = T::ZERO);
    }
    let rows = c.len() / n.max(1);
    for kb in (0..k).step_by(KC) {
        let ke = (kb + KC).min(k);
        for nb in (0..n).step_by(NC) {
            let ne = (nb + NC).min(n);
            let mut i = 0;
            while i + 4 <= rows {
                let (c0, rest) = c[i * n..].split_at_mut(n);
                let (c1, rest) = rest.split_at_mut(n);
                let (c2, rest) = rest.split_at_mut(n);
                let c3 = &mut rest[..n];
                let (c0, c1, c2, c3) = (
                    &mut c0[nb..ne],
                    &mut c1[nb..ne],
                    &mut c2[nb..ne],
                    &mut c3[nb..ne],
                );
                for kk in kb..ke {
                    let br = &b[kk * n + nb..kk * n + ne];
                    let a0 = a[i * k + kk];
                    let a1 = a[(i + 1) * k + kk];
                    let a2 = a[(i + 2) * k + kk];
                    let a3 = a[(i + 3) * k + kk];
                    for ((((x0, x1), x2), x3), &bv) in c0
                        .iter_mut()
                        .zip(c1.iter_mut())
                        .zip(c2.iter_mut())
                        .zip(c3.iter_mut())
                        .zip(br)
                    {
                        *x0 += a0 * bv;
                        *x1 += a1 * bv;
                        *x2 += a2 * bv;
                        *x3 += a3 * bv;
                    }
                }
                i += 4;
            }
            while i < rows {
                let ci = &mut c[i * n + nb..i * n + ne];
                for kk in kb..ke {
                    let br = &b[kk * n + nb..kk * n + ne];
                    let av = a[i * k + kk];
                    for (x, &bv) in ci.iter_mut().zip(br) {
                        *x += av * bv;
                    }
                }
                i += 1;
            }
        }
    }
}

/// `c (+)= a · b`: `a` is `m × k`, `b` is `k × n`, `c` is `m × n`; rows of
/// `c` in parallel. Each element sums over `k` in order, so the result
/// does not depend on the thread count.
pub(crate) fn gemm<T: Float>(a: &[T], b: &[T], c: &mut [T], k: usize, n: usize, acc: bool) {
    if n == 0 {
        return;
    }
    if T::product(a, b, [false, false], c, [c.len() / n, k, n], acc, false) {
        return;
    }
    if k == 0 {
        if !acc {
            c.iter_mut().for_each(|v| *v = T::ZERO);
        }
        return;
    }
    // Blocks of whole 4-row groups keep the register blocking intact.
    par::rows(c, n, 2 * k * n, |first, block| {
        gemm_rows(&a[first * k..], b, block, k, n, acc);
    });
}

/// `dst` = `src` (shape `s`) with its dimensions reordered by `perm`
/// (`dst` dimension `i` is `src` dimension `perm[i]`).
pub(crate) fn permute<T: Float>(src: &[T], s: &Shape, perm: &[usize], dst: &mut [T]) {
    let n = s.ndim();
    let st = s.strides();
    let mut dims = [1; MAX_DIMS];
    let mut pst = [0; MAX_DIMS];
    for i in 0..n {
        dims[i] = s.dims()[perm[i]];
        pst[i] = st[perm[i]];
    }
    if n == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let width = dims[n - 1];
    let last = pst[n - 1];
    let out_shape = match Shape::new(&dims[..n]) {
        Ok(v) => v,
        Err(_) => return,
    };
    let zero = [0; MAX_DIMS];
    par::rows(dst, width, width, |first, block| {
        for (r, row) in block.chunks_exact_mut(width.max(1)).enumerate() {
            let (off, _) = row_offsets(first + r, &out_shape, &pst, &zero);
            for (j, o) in row.iter_mut().enumerate() {
                *o = src[off + j * last];
            }
        }
    });
}

/// Convolution geometry for one image: input `c × h × w`, kernel `kh × kw`.
#[derive(Clone, Copy)]
pub(crate) struct ConvGeom {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride: (usize, usize),
    pub pad: (usize, usize),
    pub dilation: (usize, usize),
    pub oh: usize,
    pub ow: usize,
}

impl ConvGeom {
    /// The input row and column read by output `(oy, ox)` at kernel tap
    /// `(ky, kx)`, if inside the image.
    #[inline]
    fn at(&self, oy: usize, ox: usize, ky: usize, kx: usize) -> Option<(usize, usize)> {
        let y = (oy * self.stride.0 + ky * self.dilation.0).checked_sub(self.pad.0)?;
        let x = (ox * self.stride.1 + kx * self.dilation.1).checked_sub(self.pad.1)?;
        (y < self.h && x < self.w).then_some((y, x))
    }
}

/// `out` (`cols × rows`) = `a` (`rows × cols`) transposed, in cache
/// tiles, rows of `out` in parallel.
pub(crate) fn transpose<T: Float>(a: &[T], rows: usize, cols: usize, out: &mut [T]) {
    const TILE: usize = 32;
    par::rows(
        &mut out[..rows * cols],
        rows.max(1),
        rows,
        |first, block| {
            let n_out = block.len() / rows.max(1);
            for c0 in (0..n_out).step_by(TILE) {
                for r0 in (0..rows).step_by(TILE) {
                    for c in c0..(c0 + TILE).min(n_out) {
                        let dst = &mut block[c * rows..(c + 1) * rows];
                        for r in r0..(r0 + TILE).min(rows) {
                            dst[r] = a[r * cols + first + c];
                        }
                    }
                }
            }
        },
    );
}

/// `cols` (`c·kh·kw × oh·ow`) from one image `x` (`c × h × w`), rows in
/// parallel.
pub(crate) fn im2col<T: Float>(x: &[T], g: &ConvGeom, cols: &mut [T]) {
    let ohw = g.oh * g.ow;
    let kk = g.kh * g.kw;
    par::rows(&mut cols[..g.c * kk * ohw], ohw, ohw, |first, block| {
        for (i, row) in block.chunks_exact_mut(ohw.max(1)).enumerate() {
            let r = first + i;
            let (c, ky, kx) = (r / kk, (r % kk) / g.kw, r % g.kw);
            let plane = &x[c * g.h * g.w..(c + 1) * g.h * g.w];
            for oy in 0..g.oh {
                let out = &mut row[oy * g.ow..(oy + 1) * g.ow];
                let y = (oy * g.stride.0 + ky * g.dilation.0).checked_sub(g.pad.0);
                match y.filter(|&y| y < g.h) {
                    None => out.iter_mut().for_each(|v| *v = T::ZERO),
                    Some(y) => {
                        let src = &plane[y * g.w..(y + 1) * g.w];
                        for (ox, o) in out.iter_mut().enumerate() {
                            *o = (ox * g.stride.1 + kx * g.dilation.1)
                                .checked_sub(g.pad.1)
                                .and_then(|xx| src.get(xx).copied())
                                .unwrap_or(T::ZERO);
                        }
                    }
                }
            }
        }
    });
}

/// Adds `cols` back into one image's gradient `dx` (the adjoint of
/// [`im2col`]), channels in parallel.
pub(crate) fn col2im<T: Float>(cols: &[T], g: &ConvGeom, dx: &mut [T]) {
    let ohw = g.oh * g.ow;
    let kk = g.kh * g.kw;
    let hw = g.h * g.w;
    par::rows(&mut dx[..g.c * hw], hw, kk * ohw, |first, block| {
        for (i, plane) in block.chunks_exact_mut(hw.max(1)).enumerate() {
            let c = first + i;
            for ky in 0..g.kh {
                for kx in 0..g.kw {
                    let r = (c * g.kh + ky) * g.kw + kx;
                    let row = &cols[r * ohw..(r + 1) * ohw];
                    for oy in 0..g.oh {
                        let Some(y) = (oy * g.stride.0 + ky * g.dilation.0)
                            .checked_sub(g.pad.0)
                            .filter(|&y| y < g.h)
                        else {
                            continue;
                        };
                        let dst = &mut plane[y * g.w..(y + 1) * g.w];
                        for (ox, &v) in row[oy * g.ow..(oy + 1) * g.ow].iter().enumerate() {
                            if let Some(d) = (ox * g.stride.1 + kx * g.dilation.1)
                                .checked_sub(g.pad.1)
                                .and_then(|xx| dst.get_mut(xx))
                            {
                                *d += v;
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Max pooling of `planes` images of `h × w`, window geometry from `g`
/// (`g.c` is ignored), with the flat input index of each maximum into
/// `arg`.
pub(crate) fn max_pool<T: Float>(
    x: &[T],
    planes: usize,
    g: &ConvGeom,
    out: &mut [T],
    arg: &mut [usize],
) {
    let (hw, ohw) = (g.h * g.w, g.oh * g.ow);
    for p in 0..planes {
        for oy in 0..g.oh {
            for ox in 0..g.ow {
                let o = p * ohw + oy * g.ow + ox;
                let (mut best, mut at) = (T::NEG_INFINITY, usize::MAX);
                for ky in 0..g.kh {
                    for kx in 0..g.kw {
                        if let Some((y, xx)) = g.at(oy, ox, ky, kx) {
                            let i = p * hw + y * g.w + xx;
                            let v = x[i];
                            if at == usize::MAX || v > best || v.is_nan() {
                                best = v;
                                at = i;
                            }
                        }
                    }
                }
                out[o] = best;
                if let Some(a) = arg.get_mut(o) {
                    *a = at;
                }
            }
        }
    }
}

/// Visits the rows under each window row of a pooled plane: calls
/// `f(output start, input start, len)` for the elements `kx` of the
/// windows read, a stride apart in the input.
fn pool_rows(g: &ConvGeom, mut f: impl FnMut(usize, usize, usize)) {
    let (sh, sw) = g.stride;
    for oy in 0..g.oh {
        for ky in 0..g.kh {
            let Some(y) = (oy * sh + ky).checked_sub(g.pad.0).filter(|&y| y < g.h) else {
                continue;
            };
            for kx in 0..g.kw {
                // The columns `lo..hi` read `ox · sw + kx − pad`.
                let lo = g.pad.1.saturating_sub(kx).div_ceil(sw);
                let hi = (g.w + g.pad.1).saturating_sub(kx).div_ceil(sw).min(g.ow);
                if lo < hi {
                    f(oy * g.ow + lo, y * g.w + lo * sw + kx - g.pad.1, hi - lo);
                }
            }
        }
    }
}

/// Average pooling of images of `h × w`, window geometry from `g` (`g.c`
/// is ignored). Averages divide by the full window (padding counts, as
/// PyTorch's default).
pub(crate) fn avg_pool<T: Float>(x: &[T], g: &ConvGeom, out: &mut [T]) {
    let (hw, ohw, sw) = (g.h * g.w, g.oh * g.ow, g.stride.1);
    let area = T::from_f64((g.kh * g.kw) as f64);
    par::rows(out, ohw, ohw * g.kh * g.kw, |first, block| {
        for (r, o) in block.chunks_exact_mut(ohw).enumerate() {
            let x = &x[(first + r) * hw..][..hw];
            o.fill(T::ZERO);
            pool_rows(g, |to, from, len| {
                let o = &mut o[to..to + len];
                if sw == 1 {
                    o.iter_mut().zip(&x[from..]).for_each(|(o, &v)| *o += v);
                } else if len == 1 {
                    o[0] += x[from];
                } else {
                    let x = x[from..].iter().step_by(sw);
                    o.iter_mut().zip(x).for_each(|(o, &v)| *o += v);
                }
            });
            o.iter_mut().for_each(|v| *v /= area);
        }
    });
}

/// The adjoint of average pooling: spreads `dy` over each window, adding
/// to `dx`.
pub(crate) fn avg_pool_back<T: Float>(dy: &[T], g: &ConvGeom, dx: &mut [T]) {
    let (hw, ohw, sw) = (g.h * g.w, g.oh * g.ow, g.stride.1);
    let area = T::from_f64((g.kh * g.kw) as f64);
    par::rows(dx, hw, ohw * g.kh * g.kw, |first, block| {
        for (r, d) in block.chunks_exact_mut(hw).enumerate() {
            let dy = &dy[(first + r) * ohw..][..ohw];
            pool_rows(g, |from, to, len| {
                let y = &dy[from..from + len];
                let d = d[to..].iter_mut().step_by(sw);
                d.zip(y).for_each(|(d, &v)| *d += v / area);
            });
        }
    });
}

/// A dot product with eight running lanes.
#[inline(always)]
pub(crate) fn dot<T: Float>(x: &[T], y: &[T]) -> T {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    let mut lanes = [T::ZERO; 8];
    let (cx, rx) = x.as_chunks::<8>();
    let (cy, ry) = y.as_chunks::<8>();
    for (a, b) in cx.iter().zip(cy) {
        for ((l, &u), &v) in lanes.iter_mut().zip(a).zip(b) {
            *l += u * v;
        }
    }
    let mut s = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    for (&u, &v) in rx.iter().zip(ry) {
        s += u * v;
    }
    s
}

/// `c (+)= a · b` on the calling thread.
pub(crate) fn gemm_serial<T: Float>(a: &[T], b: &[T], c: &mut [T], k: usize, n: usize, acc: bool) {
    if n == 0 {
        return;
    }
    if T::product(a, b, [false, false], c, [c.len() / n, k, n], acc, true) {
        return;
    }
    if k == 0 {
        if !acc {
            c.iter_mut().for_each(|v| *v = T::ZERO);
        }
        return;
    }
    gemm_rows(a, b, c, k, n, acc);
}

/// `c (+)= a · bᵀ`: `a` is `rows × k`, `b` is `n × k`, `c` is `rows × n`.
fn gemm_nt_rows<T: Float>(a: &[T], b: &[T], c: &mut [T], k: usize, n: usize, acc: bool) {
    for (i, row) in c.chunks_exact_mut(n).enumerate() {
        let ai = &a[i * k..(i + 1) * k];
        for (j, o) in row.iter_mut().enumerate() {
            let d = dot(ai, &b[j * k..(j + 1) * k]);
            *o = if acc { *o + d } else { d };
        }
    }
}

/// Scratch [`gemm_nt`] wants for a `k`-long inner dimension and `n`
/// output columns: short products run faster as `a · (bᵀ)` with `bᵀ`
/// materialized.
pub(crate) fn nt_scratch<T: Float>(k: usize, n: usize) -> usize {
    if !T::FAST && k < 64 {
        k * n
    } else {
        0
    }
}

/// `c (+)= a · bᵀ`, rows of `c` in parallel unless `serial`. With
/// [`nt_scratch`] values of `scratch`, `bᵀ` is formed there first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_nt<T: Float>(
    a: &[T],
    b: &[T],
    c: &mut [T],
    k: usize,
    n: usize,
    acc: bool,
    serial: bool,
    scratch: &mut [T],
) {
    if n == 0 {
        return;
    }
    if T::product(a, b, [false, true], c, [c.len() / n, k, n], acc, serial) {
        return;
    }
    let need = nt_scratch::<T>(k, n);
    if need > 0 && scratch.len() >= need {
        let bt = &mut scratch[..need];
        for j in 0..n {
            for q in 0..k {
                bt[q * n + j] = b[j * k + q];
            }
        }
        if serial {
            gemm_serial(a, bt, c, k, n, acc);
        } else {
            gemm(a, bt, c, k, n, acc);
        }
        return;
    }
    if serial {
        return gemm_nt_rows(a, b, c, k, n, acc);
    }
    par::rows(c, n, 2 * k * n, |first, block| {
        gemm_nt_rows(&a[first * k..], b, block, k, n, acc);
    });
}

#[allow(clippy::too_many_arguments)]
/// `c (+)= aᵀ · b` over the rows `rows` of `a` and `b`, for the rows
/// `first..` of `c`: `a` is `m × kc`, `b` is `m × n`, `c` holds rows of
/// the `kc × n` result. Four rows of `c` at a time share each row of `b`.
fn gemm_tn_rows<T: Float>(
    a: &[T],
    b: &[T],
    c: &mut [T],
    first: usize,
    rows: std::ops::Range<usize>,
    kc: usize,
    n: usize,
    acc: bool,
) {
    if !acc {
        c.iter_mut().for_each(|v| *v = T::ZERO);
    }
    let crows = c.len() / n.max(1);
    for i in rows {
        let bi = &b[i * n..(i + 1) * n];
        let ai = &a[i * kc + first..i * kc + first + crows];
        let mut q = 0;
        while q + 4 <= crows {
            let (c0, rest) = c[q * n..].split_at_mut(n);
            let (c1, rest) = rest.split_at_mut(n);
            let (c2, rest) = rest.split_at_mut(n);
            let c3 = &mut rest[..n];
            let (a0, a1, a2, a3) = (ai[q], ai[q + 1], ai[q + 2], ai[q + 3]);
            for ((((x0, x1), x2), x3), &v) in c0
                .iter_mut()
                .zip(c1.iter_mut())
                .zip(c2.iter_mut())
                .zip(c3.iter_mut())
                .zip(bi)
            {
                *x0 += a0 * v;
                *x1 += a1 * v;
                *x2 += a2 * v;
                *x3 += a3 * v;
            }
            q += 4;
        }
        while q < crows {
            let av = ai[q];
            for (o, &v) in c[q * n..(q + 1) * n].iter_mut().zip(bi) {
                *o += av * v;
            }
            q += 1;
        }
    }
}

/// The blocks of rows [`gemm_tn`] splits a tall `a` into, or 0 when it
/// works on rows of `c` instead.
fn tn_blocks(m: usize, kc: usize, n: usize) -> usize {
    if m >= 8 * kc.max(1) && m * kc * n >= par::MIN_PARALLEL_WORK {
        par::block_count(m, kc * n).min(32)
    } else {
        0
    }
}

/// Whether [`gemm_tn`] computes `bᵀ · a` and transposes it: for a narrow
/// `b` the long rows of `a` make better vectors.
fn tn_swaps(kc: usize, n: usize) -> bool {
    n < 16 && kc > n
}

/// Scratch [`gemm_tn`] wants: one `kc × n` partial sum per block of rows
/// of a tall `a` (and room for the transposed result when it swaps).
pub(crate) fn tn_scratch<T: Float>(m: usize, kc: usize, n: usize) -> usize {
    if T::FAST {
        0
    } else if tn_swaps(kc, n) {
        kc * n + tn_split_len(m, n, kc)
    } else {
        tn_split_len(m, kc, n)
    }
}

/// Per block of rows: its `kc × n` partial sum, then its rows of `a`
/// transposed (`kc ×` at most `⌈m / blocks⌉`).
fn tn_slot(m: usize, kc: usize, n: usize, blocks: usize) -> usize {
    kc * n + kc * m.div_ceil(blocks.max(1))
}

fn tn_split_len(m: usize, kc: usize, n: usize) -> usize {
    let b = tn_blocks(m, kc, n);
    if b > 1 {
        b * tn_slot(m, kc, n, b)
    } else {
        0
    }
}

/// `c (+)= aᵀ · b`: `a` is `m × kc`, `b` is `m × n`, `c` is `kc × n`. A
/// tall `a` is cut into a fixed number of row blocks (from the sizes
/// alone), each summed into its own part of `scratch` in parallel, and
/// the parts are added in order, so the result does not depend on the
/// thread count.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_tn<T: Float>(
    a: &[T],
    b: &[T],
    c: &mut [T],
    m: usize,
    kc: usize,
    n: usize,
    acc: bool,
    serial: bool,
    scratch: &mut [T],
) {
    if n == 0 {
        return;
    }
    if T::product(a, b, [true, false], c, [kc, m, n], acc, serial) {
        return;
    }
    if tn_swaps(kc, n) && scratch.len() >= tn_scratch::<T>(m, kc, n) {
        let (ct, rest) = scratch.split_at_mut(kc * n);
        gemm_tn(b, a, ct, m, n, kc, false, serial, rest);
        for (q, row) in c.chunks_exact_mut(n).enumerate() {
            for (j, o) in row.iter_mut().enumerate() {
                let v = ct[j * kc + q];
                *o = if acc { *o + v } else { v };
            }
        }
        return;
    }
    let blocks = tn_blocks(m, kc, n);
    let slot = tn_slot(m, kc, n, blocks);
    let need = blocks * slot;
    if !serial && blocks > 1 && scratch.len() >= need {
        let slots = &mut scratch[..need];
        par::rows(slots, slot, 2 * (m / blocks) * kc * n, |first, block| {
            for (r, s) in block.chunks_exact_mut(slot).enumerate() {
                let range = par::block_range(first + r, m, blocks);
                let len = range.len();
                let (part, at) = s.split_at_mut(kc * n);
                // part = (rows of a)ᵀ · (rows of b), by the fast kernel.
                let at = &mut at[..kc * len];
                for (li, i) in range.clone().enumerate() {
                    for q in 0..kc {
                        at[q * len + li] = a[i * kc + q];
                    }
                }
                gemm_serial(at, &b[range.start * n..range.end * n], part, len, n, false);
            }
        });
        if !acc {
            c.iter_mut().for_each(|v| *v = T::ZERO);
        }
        for s in slots.chunks_exact(slot) {
            for (o, &v) in c.iter_mut().zip(&s[..kc * n]) {
                *o += v;
            }
        }
        return;
    }
    if serial {
        return gemm_tn_rows(a, b, c, 0, 0..m, kc, n, acc);
    }
    par::rows(c, n, 2 * m * n, |first, block| {
        gemm_tn_rows(a, b, block, first, 0..m, kc, n, acc);
    });
}

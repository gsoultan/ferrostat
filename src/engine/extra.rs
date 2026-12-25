//! Running sums, sorts, Fourier transforms, linear algebra, attention,
//! sparse patterns and samplers of the lazy engine, with their
//! derivatives, which are built from the engine's own operations and can
//! be differentiated again.

use super::attn::{Attn, Sizes};
use super::eval::EOp;
use super::graph::{bad, mask_of, DType, Engine, Lazy, Op};
use super::view::{Dims, MAX_RANK};
use super::whole::{Cum, Whole};
use crate::error::{Result, StatError};

/// What a node that is another name of its first source is a function of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Rule {
    /// `(x, a, b, lu)`: `a·x = b`, or `aᵀ·x = b`, by the factors of `a`.
    Solve {
        trans: bool,
    },
    /// `(d, a, lu)`: the logarithm of the determinant of `a`, or itself.
    LogDet,
    Det,
}

/// Gradients for some of a node's sources.
type Grads = [Option<(Lazy, Lazy)>; 4];

/// How an [`attention`](Engine::attention) weighs its keys.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Attention {
    /// Broadcasts to the scores, `[…, heads, queries, keys]`. Floats are
    /// added to the scores, so that −∞ hides a key; an integer 0 hides
    /// one. No gradient flows into it.
    pub mask: Option<Lazy>,
    /// Query `i` sees the keys up to `i` plus this. 0 is the usual causal
    /// attention.
    pub causal: Option<i64>,
    /// Multiplies the products of queries and keys: `1/√features` unless
    /// given.
    pub scale: Option<f32>,
}

/// The places of the entries of a sparse matrix of zeros and ones, such as
/// the edges of a graph. Its tensors belong to the engine that made it.
#[derive(Clone, Copy, Debug)]
pub struct Pattern {
    rows: usize,
    cols: usize,
    entries: usize,
    /// Where each row's entries start, and their columns.
    by_row: Lists,
    /// Where each column's entries start in `order`, and their rows.
    by_col: Lists,
    /// The numbers of the entries, column by column.
    order: Lazy,
    /// `0..=entries`, and each entry's own number.
    each: Lists,
    /// The row of each entry.
    row_of: Lazy,
    degrees: Lazy,
}

#[derive(Clone, Copy, Debug)]
struct Lists {
    offsets: Lazy,
    list: Lazy,
}

impl Pattern {
    /// The rows and columns.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// The number of entries.
    #[must_use]
    pub fn entries(&self) -> usize {
        self.entries
    }
}

const NO_SECOND: &str = "the operation has no second derivative";

fn sizes(d: &Dims) -> (usize, usize) {
    let r = d.rank();
    (d[r - 2], d[r - 1])
}

impl Engine {
    fn whole(&mut self, op: Whole, dtype: DType, shape: Dims, args: &[Lazy]) -> Result<Lazy> {
        self.push(Op::Whole { op, seed: 0 }, dtype, shape, args)
    }

    fn axis_of(&self, t: Lazy, axis: usize) -> Result<Dims> {
        let s = self.at(t)?.shape;
        if axis >= s.rank() {
            return bad("the tensor does not have the dimension");
        }
        Ok(s)
    }

    /// `f` of `t` with dimension `axis` moved to `place`, moved back.
    fn moved(
        &mut self,
        t: Lazy,
        axis: usize,
        place: usize,
        f: impl FnOnce(&mut Self, Lazy) -> Result<Lazy>,
    ) -> Result<Lazy> {
        if axis == place {
            return f(self, t);
        }
        let r = self.at(t)?.shape.rank();
        let mut p: [usize; MAX_RANK] = std::array::from_fn(|i| i);
        p[axis..=place].rotate_left(1);
        let x = self.permute(t, &p[..r])?;
        let y = f(self, x)?;
        let mut q: [usize; MAX_RANK] = std::array::from_fn(|i| i);
        q[axis..=place].rotate_right(1);
        self.permute(y, &q[..r])
    }

    // --- Along a line ---

    fn cum(&mut self, t: Lazy, how: Cum, axis: usize, back: bool) -> Result<Lazy> {
        let s = self.axis_of(t, axis)?;
        let dtype = self.at(t)?.dtype;
        let op = Whole::Cum {
            how,
            int: dtype == DType::I32,
            axis: axis as u8,
            back,
        };
        let out = if how == Cum::Place { DType::I32 } else { dtype };
        self.whole(op, out, s, &[t])
    }

    /// The running sums along `axis`, as `torch.cumsum`. Floats are added
    /// in `f64`; integers wrap.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` has the dimension.
    pub fn cumsum(&mut self, t: Lazy, axis: usize) -> Result<Lazy> {
        self.cum(t, Cum::Sum, axis, false)
    }

    /// The running maxima along `axis` and the integer positions they were
    /// found at, the latest of equal ones, as `torch.cummax`. A NaN wins.
    ///
    /// # Errors
    ///
    /// As [`cumsum`](Engine::cumsum).
    pub fn cummax(&mut self, t: Lazy, axis: usize) -> Result<(Lazy, Lazy)> {
        let v = self.cum(t, Cum::Max, axis, false)?;
        Ok((v, self.cum(t, Cum::Place, axis, false)?))
    }

    /// `ln Σ e^t` over the elements so far along `axis`, as
    /// `torch.logcumsumexp`. No finite element overflows.
    ///
    /// # Errors
    ///
    /// As [`cumsum`](Engine::cumsum), and for integers.
    pub fn logcumsumexp(&mut self, t: Lazy, axis: usize) -> Result<Lazy> {
        self.need_floats(&[t])?;
        self.cum(t, Cum::LogSumExp, axis, false)
    }

    fn need_floats(&self, ts: &[Lazy]) -> Result<()> {
        for &t in ts {
            if !self.at(t)?.dtype.is_float() {
                return bad("the operation takes floats");
            }
        }
        Ok(())
    }

    fn order(&mut self, t: Lazy, axis: usize, k: usize, down: bool) -> Result<Lazy> {
        let s = self.axis_of(t, axis)?;
        if k > s[axis] {
            return bad("more elements than the dimension has");
        }
        let int = self.at(t)?.dtype == DType::I32;
        self.moved(t, axis, s.rank() - 1, |e, t| {
            let mut s = e.at(t)?.shape;
            s.set(s.rank() - 1, k);
            let s = Dims::new(s.as_slice())?;
            e.whole(Whole::Order { down, int }, DType::I32, s, &[t])
        })
    }

    /// The integer positions along `axis` of the elements in ascending
    /// order, or descending if `down`. Equal elements keep their order,
    /// and NaN is larger than any number.
    ///
    /// # Errors
    ///
    /// As [`cumsum`](Engine::cumsum).
    pub fn argsort(&mut self, t: Lazy, axis: usize, down: bool) -> Result<Lazy> {
        let n = self.axis_of(t, axis)?[axis];
        self.order(t, axis, n, down)
    }

    /// The elements in the order of [`argsort`](Engine::argsort), and
    /// their positions.
    ///
    /// ```
    /// use ferrostat::engine::Engine;
    ///
    /// # fn main() -> ferrostat::Result<()> {
    /// let mut g = Engine::new();
    /// let x = g.data(&[2.0, 3.0, 1.0], &[3])?;
    /// let (v, i) = g.sort(x, 0, true)?;
    /// g.realize(&[v, i])?;
    /// assert_eq!(g.read(v)?, &[3.0, 2.0, 1.0]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// As [`cumsum`](Engine::cumsum).
    pub fn sort(&mut self, t: Lazy, axis: usize, down: bool) -> Result<(Lazy, Lazy)> {
        let i = self.argsort(t, axis, down)?;
        Ok((self.gather(t, axis, i)?, i))
    }

    /// The `k` largest elements along `axis`, or the smallest unless
    /// `largest`, in order, and their positions, as `torch.topk`.
    ///
    /// # Errors
    ///
    /// As [`cumsum`](Engine::cumsum), and if there are fewer than `k`.
    pub fn topk(&mut self, t: Lazy, k: usize, axis: usize, largest: bool) -> Result<(Lazy, Lazy)> {
        let i = self.order(t, axis, k, largest)?;
        Ok((self.gather(t, axis, i)?, i))
    }

    // --- Sparse patterns ---

    /// The pattern of a `rows × cols` matrix with entries `(at.0, at.1)`,
    /// in any order.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for an entry outside the matrix or
    /// past the memory limit.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn pattern(&mut self, rows: usize, cols: usize, at: &[(u32, u32)]) -> Result<Pattern> {
        const BIG: StatError = StatError::InvalidParameter("the pattern is too large");
        if at
            .iter()
            .any(|e| e.0 as usize >= rows || e.1 as usize >= cols)
        {
            return bad("an entry lies outside the matrix");
        }
        let n = at.len();
        let fits = |n: usize| i32::try_from(n).is_ok();
        if !(fits(n) && fits(rows) && fits(cols)) {
            return Err(BIG);
        }
        let mut e = at.to_vec();
        e.sort_unstable();
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&k| e[k as usize].1);
        let int = |v: u32| v.cast_signed();
        let starts = |len: usize, keys: &mut dyn Iterator<Item = u32>| -> Vec<i32> {
            let mut o = vec![0i32; len + 1];
            for k in keys {
                o[k as usize + 1] += 1;
            }
            for i in 0..len {
                o[i + 1] += o[i];
            }
            o
        };
        let r = starts(rows, &mut e.iter().map(|e| e.0));
        let c = starts(cols, &mut e.iter().map(|e| e.1));
        let list = |v: Vec<i32>| (v.len(), v);
        let mut leaf = |(n, v): (usize, Vec<i32>)| self.data_i32(&v, &[n]);
        let by_row = Lists {
            offsets: leaf(list(r.clone()))?,
            list: leaf(list(e.iter().map(|e| int(e.1)).collect()))?,
        };
        let by_col = Lists {
            offsets: leaf(list(c))?,
            list: leaf(list(order.iter().map(|&k| int(e[k as usize].0)).collect()))?,
        };
        let numbers: Vec<i32> = (0..=n as u32).map(int).collect();
        let each = Lists {
            offsets: leaf((n + 1, numbers.clone()))?,
            list: leaf((n, numbers[..n].to_vec()))?,
        };
        let row_of = leaf(list(e.iter().map(|e| int(e.0)).collect()))?;
        let order = leaf(list(order.into_iter().map(int).collect()))?;
        let d: Vec<f32> = r.windows(2).map(|w| (w[1] - w[0]) as f32).collect();
        Ok(Pattern {
            rows,
            cols,
            entries: n,
            by_row,
            by_col,
            order,
            each,
            row_of,
            degrees: self.data(&d, &[rows])?,
        })
    }

    /// Row `s` of the result adds up the rows of `x` that `by` lists for
    /// `s`; `t` is the transposed map.
    fn gathered_sum(&mut self, x: Lazy, by: Lists, t: Lists) -> Result<Lazy> {
        let n = *self.at(x)?;
        let mut s = n.shape;
        s.set(0, self.at(by.offsets)?.shape[0] - 1);
        let s = Dims::new(s.as_slice())?;
        let op = Whole::Segment {
            max: false,
            int: n.dtype == DType::I32,
        };
        let args = [x, by.offsets, by.list, t.offsets, t.list];
        self.whole(op, n.dtype, s, &args)
    }

    fn rows_of(&self, p: &Pattern, x: Lazy) -> Result<Dims> {
        let s = self.at(x)?.shape;
        if s.rank() == 0 || s[0] != p.cols {
            return Err(StatError::DimensionMismatch {
                expected: p.cols,
                found: if s.rank() == 0 { 0 } else { s[0] },
            });
        }
        Ok(s)
    }

    /// The product of the pattern and `x`, `[cols, …]`: row `i` adds up
    /// the rows `j` of `x` with an entry `(i, j)`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] unless `x` has a row for each
    /// column.
    pub fn pattern_sum(&mut self, p: &Pattern, x: Lazy) -> Result<Lazy> {
        self.rows_of(p, x)?;
        self.gathered_sum(x, p.by_row, p.by_col)
    }

    /// The mean of the rows that [`pattern_sum`](Engine::pattern_sum) adds
    /// up, 0 where there are none.
    ///
    /// # Errors
    ///
    /// As [`pattern_sum`](Engine::pattern_sum), and for integers.
    pub fn pattern_mean(&mut self, p: &Pattern, x: Lazy) -> Result<Lazy> {
        self.need_floats(&[x])?;
        let s = self.pattern_sum(p, x)?;
        let one = self.scalar(1.0)?;
        let d = self.maximum(p.degrees, one)?;
        let mut shape = [1; MAX_RANK];
        shape[0] = p.rows;
        let d = self.reshape(d, &shape[..self.at(x)?.shape.rank()])?;
        self.div(s, d)
    }

    /// The largest of the rows that [`pattern_sum`](Engine::pattern_sum)
    /// adds up, element by element, 0 where there are none. Equal ones
    /// share the gradient evenly.
    ///
    /// # Errors
    ///
    /// As [`pattern_sum`](Engine::pattern_sum).
    pub fn pattern_max(&mut self, p: &Pattern, x: Lazy) -> Result<Lazy> {
        let mut s = self.rows_of(p, x)?;
        s.set(0, p.rows);
        let s = Dims::new(s.as_slice())?;
        let dtype = self.at(x)?.dtype;
        let op = Whole::Segment {
            max: true,
            int: dtype == DType::I32,
        };
        let args = [
            x,
            p.by_row.offsets,
            p.by_row.list,
            p.by_col.offsets,
            p.order,
            p.each.offsets,
            p.each.list,
            p.row_of,
        ];
        self.whole(op, dtype, s, &args)
    }

    fn max_back(&mut self, y: Lazy, g: Lazy, src: &[Lazy]) -> Result<Lazy> {
        let &[x, offsets, cols, starts, order, each, own, row_of] = src else {
            return bad("the kernel has other inputs");
        };
        let by = |offsets, list| Lists { offsets, list };
        // From rows of `x`, and of `y`, to entries, and back.
        let (down, up) = (by(each, cols), by(starts, order));
        let (out, back) = (by(each, row_of), by(offsets, own));
        let (x, y) = (self.detach(x)?, self.detach(y)?);
        let (a, b) = (
            self.gathered_sum(x, down, up)?,
            self.gathered_sum(y, out, back)?,
        );
        let hit = self.equal(a, b)?;
        let count = self.gathered_sum(hit, back, out)?;
        let one = self.scalar(1.0)?;
        let count = self.maximum(count, one)?;
        let g = self.div(g, count)?;
        let g = self.gathered_sum(g, out, back)?;
        let g = self.mul(g, hit)?;
        self.gathered_sum(g, up, down)
    }

    // --- Fourier transforms ---

    fn dft(&mut self, t: Lazy, axis: usize, inverse: bool) -> Result<Lazy> {
        self.need_floats(&[t])?;
        let s = self.at(t)?.shape;
        let r = s.rank();
        if r < 2 || s[r - 1] != 2 || axis > r - 2 {
            return bad("a complex tensor is [..., n, 2], and the axis is not its last");
        }
        self.moved(t, axis, r - 2, |e, t| {
            let s = e.at(t)?.shape;
            e.whole(Whole::Fft { inverse }, DType::F32, s, &[t])
        })
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn one_over(&mut self, t: Lazy, n: usize) -> Result<Lazy> {
        self.mul_scalar(t, (1.0 / n as f64) as f32)
    }

    /// The discrete Fourier transform along `axis` of the complex `t`,
    /// whose last dimension, of size 2, holds the real and imaginary
    /// parts, as `torch.fft.fft`. Any length takes `O(n log n)` steps, in
    /// `f64`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` is such a tensor.
    pub fn fft(&mut self, t: Lazy, axis: usize) -> Result<Lazy> {
        self.dft(t, axis, false)
    }

    /// The inverse of [`fft`](Engine::fft).
    ///
    /// # Errors
    ///
    /// As [`fft`](Engine::fft).
    pub fn ifft(&mut self, t: Lazy, axis: usize) -> Result<Lazy> {
        let y = self.dft(t, axis, true)?;
        let n = self.at(t)?.shape[axis];
        self.one_over(y, n.max(1))
    }

    /// The frequencies `0..=n/2` of the transform of the real `t` along
    /// `axis`, as `torch.fft.rfft`: a complex tensor.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds floats, has the
    /// dimension, and it is not empty.
    pub fn rfft(&mut self, t: Lazy, axis: usize) -> Result<Lazy> {
        let s = self.axis_of(t, axis)?;
        let t = self.wide(t)?;
        if s[axis] == 0 {
            return Err(StatError::EmptyInput);
        }
        let r = s.rank();
        let mut d = [1; MAX_RANK + 1];
        d[..r].copy_from_slice(s.as_slice());
        let x = self.reshape(t, &d[..=r])?;
        d[r] = 2;
        let x = self.pad(x, &[0; MAX_RANK + 1][..=r], &d[..=r], 0.0)?;
        let y = self.dft(x, axis, false)?;
        self.span(y, axis, 0, s[axis] / 2 + 1)
    }

    /// The real signal of length `n` with the frequencies `t`, as
    /// `torch.fft.irfft`: `t` is cut or padded with zeros to `n/2 + 1` of
    /// them.
    ///
    /// # Errors
    ///
    /// As [`fft`](Engine::fft), and if `n` is 0.
    pub fn irfft(&mut self, t: Lazy, axis: usize, n: usize) -> Result<Lazy> {
        let s = self.axis_of(t, axis)?;
        let r = s.rank();
        if n == 0 {
            return Err(StatError::EmptyInput);
        }
        if s[r - 1] != 2 || axis + 1 >= r {
            return bad("a complex tensor is [..., n, 2], and the axis is not its last");
        }
        let t = self.wide(t)?;
        let half = n / 2 + 1;
        let x = if s[axis] >= half {
            self.span(t, axis, 0, half)?
        } else {
            let mut d = s;
            d.set(axis, half);
            self.pad(t, &[0; MAX_RANK][..r], d.as_slice(), 0.0)?
        };
        // The other frequencies are the conjugates of these, backwards.
        let full = if n > half {
            let m = self.span(x, axis, 1, n - half)?;
            let m = self.flip(m, &[axis])?;
            let sign = self.data(&[1.0, -1.0], &[2])?;
            let m = self.mul(m, sign)?;
            self.cat(&[x, m], axis)?
        } else {
            x
        };
        let y = self.dft(full, axis, true)?;
        let y = self.one_over(y, n)?;
        let y = self.span(y, r - 1, 0, 1)?;
        let mut d = s;
        d.set(axis, n);
        self.reshape(y, &d.as_slice()[..r - 1])
    }

    /// `n` positions of `axis` from `from` on.
    fn span(&mut self, t: Lazy, axis: usize, from: usize, n: usize) -> Result<Lazy> {
        let mut s = self.at(t)?.shape;
        s.set(axis, n);
        let mut c = [0; MAX_RANK];
        c[axis] = from;
        self.shrink(t, &c[..s.rank()], s.as_slice())
    }

    // --- Linear algebra ---

    fn matrices(&mut self, t: &mut Lazy, square: bool) -> Result<Dims> {
        *t = self.wide(*t)?;
        let s = self.at(*t)?.shape;
        if s.rank() < 2 {
            return bad("the operation takes matrices");
        }
        let (m, n) = sizes(&s);
        if square && m != n {
            return Err(StatError::NotSquare { rows: m, cols: n });
        }
        if m == 0 || n == 0 {
            return Err(StatError::EmptyInput);
        }
        Ok(s)
    }

    /// `s` with the last two sizes replaced, and the number of matrices.
    fn like(s: &Dims, tail: &[usize]) -> Result<(Dims, usize)> {
        let mut d = Dims::empty();
        for &x in &s.as_slice()[..s.rank() - 2] {
            d.push(x);
        }
        let n = d.as_slice().iter().product();
        for &x in tail {
            d.push(x);
        }
        Ok((Dims::new(d.as_slice())?, n))
    }

    /// The elements of a flat result from `at` on, in a shape.
    fn piece(&mut self, flat: Lazy, at: usize, shape: Dims) -> Result<Lazy> {
        let t = self.shrink(flat, &[at], &[shape.numel()])?;
        self.reshape(t, shape.as_slice())
    }

    /// The lower triangular `l` with a positive diagonal and `l·lᵀ = t`,
    /// for positive definite matrices read from their lower triangles, as
    /// `torch.linalg.cholesky`. Like all of the engine's linear algebra it
    /// takes a batch of matrices in the last two dimensions and computes
    /// in `f64`.
    ///
    /// # Errors
    ///
    /// [`StatError::NotSquare`], [`StatError::EmptyInput`] or
    /// [`StatError::InvalidParameter`] unless `t` holds square matrices.
    /// One that is not positive definite is an error of
    /// [`realize`](Engine::realize).
    pub fn cholesky(&mut self, mut t: Lazy) -> Result<Lazy> {
        let s = self.matrices(&mut t, true)?;
        self.whole(Whole::Cholesky, DType::F32, s, &[t])
    }

    fn pair(&mut self, mut a: Lazy, mut b: Lazy) -> Result<(Lazy, Lazy, Dims)> {
        let (sa, sb) = (self.matrices(&mut a, true)?, self.matrices(&mut b, false)?);
        let (n, (m, k)) = (sizes(&sa).0, sizes(&sb));
        if m != n {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: m,
            });
        }
        let batch = |s: &Dims| Dims::new(&s.as_slice()[..s.rank() - 2]);
        let (ba, bb) = (batch(&sa)?, batch(&sb)?);
        let z = [
            self.push(Op::Const(0.0), DType::F32, ba, &[])?,
            self.push(Op::Const(0.0), DType::F32, bb, &[])?,
        ];
        let mut full = self.common(&z)?;
        full.push(n);
        full.push(n);
        let wa = Dims::new(full.as_slice())?;
        let wb = Self::like(&wa, &[n, k])?.0;
        Ok((self.stretch(a, wa)?, self.stretch(b, wb)?, wa))
    }

    fn tri(&mut self, a: Lazy, b: Lazy, upper: bool, unit: bool) -> Result<Lazy> {
        let s = self.at(b)?.shape;
        self.whole(Whole::TriSolve { upper, unit }, DType::F32, s, &[a, b])
    }

    /// `x` with `a·x = b` for triangular `a`, read from the lower
    /// triangle, or the upper, as `torch.linalg.solve_triangular`. The
    /// leading dimensions broadcast.
    ///
    /// # Errors
    ///
    /// As [`cholesky`](Engine::cholesky), and
    /// [`StatError::DimensionMismatch`] if the shapes do not fit. A zero
    /// on a diagonal is an error of [`realize`](Engine::realize).
    pub fn triangular_solve(&mut self, a: Lazy, b: Lazy, upper: bool) -> Result<Lazy> {
        let (a, b, _) = self.pair(a, b)?;
        self.tri(a, b, upper, false)
    }

    /// The factors, permutation and signs of `P·a = L·U`, in one tensor.
    fn lu(&mut self, mut a: Lazy) -> Result<Lazy> {
        let s = self.matrices(&mut a, true)?;
        let n = sizes(&s).0;
        let flat = Self::like(&s, &[])?.1 * (n * n + n + 1);
        self.whole(Whole::Lu, DType::F32, Dims::new(&[flat])?, &[a])
    }

    /// `x` with `a·x = b`, or `aᵀ·x = b`, by the factors `lu` of `a`, for
    /// `a` as it was factored, `one`, and as `b` needs it, `a`.
    fn solve_by(&mut self, a: Lazy, one: Dims, b: Lazy, lu: Lazy, trans: bool) -> Result<Lazy> {
        let (n, _) = sizes(&one);
        let (sp, count) = Self::like(&one, &[n, 1])?;
        let f = self.piece(lu, 0, one)?;
        let p = self.piece(lu, count * n * n, sp)?;
        let p = self.cast(p, DType::I32)?;
        let (wa, sb) = (self.at(a)?.shape, self.at(b)?.shape);
        let (f, p) = (self.stretch(f, wa)?, self.stretch(p, sb)?);
        let axis = sb.rank() - 2;
        let (f, b0) = (self.detach(f)?, self.detach(b)?);
        let x = if trans {
            // aᵀ = Uᵀ·Lᵀ·P
            let t = self.transpose(f)?;
            let v = self.tri(t, b0, false, false)?;
            let v = self.tri(t, v, true, true)?;
            let z = self.full(0.0, sb.as_slice())?;
            self.scatter(z, axis, p, v)?
        } else {
            let v = self.gather(b0, axis, p)?;
            let v = self.tri(f, v, false, true)?;
            self.tri(f, v, true, false)?
        };
        self.push(
            Op::Rule(Rule::Solve { trans }),
            DType::F32,
            sb,
            &[x, a, b, lu],
        )
    }

    /// `x` with `a·x = b` for square `a`, as `torch.linalg.solve`: `b`
    /// holds matrices, or vectors if it has one dimension or lacks only
    /// the last of `a`'s. The leading dimensions broadcast.
    ///
    /// ```
    /// use ferrostat::engine::Engine;
    ///
    /// # fn main() -> ferrostat::Result<()> {
    /// let mut g = Engine::new();
    /// let a = g.data(&[2.0, 1.0, 1.0, 3.0], &[2, 2])?;
    /// let b = g.data(&[3.0, 5.0], &[2])?;
    /// let x = g.solve(a, b)?;
    /// g.realize(&[x])?;
    /// assert!((g.read(x)?[0] - 0.8).abs() < 1e-6);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// As [`triangular_solve`](Engine::triangular_solve); a singular `a`
    /// is an error of [`realize`](Engine::realize).
    pub fn solve(&mut self, mut a: Lazy, b: Lazy) -> Result<Lazy> {
        let (sa, sb) = (self.matrices(&mut a, true)?, self.at(b)?.shape);
        let vector = sb.rank() == 1 || sb.as_slice() == &sa.as_slice()[..sa.rank() - 1];
        let b = if vector {
            let mut d = sb;
            d.push(1);
            self.reshape(b, d.as_slice())?
        } else {
            b
        };
        let lu = self.lu(a)?;
        let (a, b, _) = self.pair(a, b)?;
        let x = self.solve_by(a, sa, b, lu, false)?;
        if vector {
            let s = self.at(x)?.shape;
            return self.reshape(x, &s.as_slice()[..s.rank() - 1]);
        }
        Ok(x)
    }

    /// The inverses of the square matrices `t`.
    ///
    /// # Errors
    ///
    /// As [`solve`](Engine::solve).
    pub fn inv(&mut self, mut t: Lazy) -> Result<Lazy> {
        let s = self.matrices(&mut t, true)?;
        let i = self.eye(sizes(&s).0)?;
        self.solve(t, i)
    }

    /// The sign and `ln |det|` of square matrices whose factors are `lu`.
    fn lu_det(&mut self, s: &Dims, lu: Lazy) -> Result<(Lazy, Lazy)> {
        let n = sizes(s).0;
        let (one, count) = Self::like(s, &[])?;
        let f = self.piece(lu, 0, *s)?;
        let p = self.piece(lu, count * (n * n + n), one)?;
        let d = self.diagonal(f)?;
        let axis = [one.rank()];
        let a = self.abs(d)?;
        let a = self.ln(a)?;
        let logs = self.sum(a, &axis)?;
        let zero = self.scalar(0.0)?;
        let neg = self.less(d, zero)?;
        let neg = self.sum(neg, &axis)?;
        let two = self.scalar(2.0)?;
        let odd = self.fmod(neg, two)?;
        let odd = self.mul_scalar(odd, -2.0)?;
        let flip = self.add_scalar(odd, 1.0)?;
        let sign = self.mul(p, flip)?;
        let null = self.equal(d, zero)?;
        let null = self.sum(null, &axis)?;
        Ok((self.select(null, zero, sign)?, logs))
    }

    /// The signs of the determinants of the square matrices `t` and the
    /// logarithms of their sizes, as `torch.linalg.slogdet`: a singular
    /// matrix has sign 0 and −∞. The gradient of the second fails for a
    /// singular matrix.
    ///
    /// # Errors
    ///
    /// As [`cholesky`](Engine::cholesky).
    pub fn slogdet(&mut self, mut t: Lazy) -> Result<(Lazy, Lazy)> {
        let s = self.matrices(&mut t, true)?;
        let c = self.detach(t)?;
        let lu = self.lu(c)?;
        let (sign, logs) = self.lu_det(&s, lu)?;
        let shape = self.at(logs)?.shape;
        let logs = self.push(Op::Rule(Rule::LogDet), DType::F32, shape, &[logs, t, lu])?;
        Ok((sign, logs))
    }

    /// The determinants of the square matrices `t`.
    ///
    /// # Errors
    ///
    /// As [`slogdet`](Engine::slogdet).
    pub fn det(&mut self, mut t: Lazy) -> Result<Lazy> {
        let s = self.matrices(&mut t, true)?;
        let c = self.detach(t)?;
        let lu = self.lu(c)?;
        let n = sizes(&s).0;
        let (one, count) = Self::like(&s, &[])?;
        // The product of the diagonal, whose logarithm would round more.
        let f = self.piece(lu, 0, s)?;
        let mut d = self.diagonal(f)?;
        let axis = one.rank();
        let mut len = n;
        while len > 1 {
            let half = len / 2;
            let (a, b) = (
                self.span(d, axis, 0, half)?,
                self.span(d, axis, half, half)?,
            );
            let p = self.mul(a, b)?;
            d = if len % 2 == 1 {
                let last = self.span(d, axis, len - 1, 1)?;
                self.cat(&[p, last], axis)?
            } else {
                p
            };
            len = half + len % 2;
        }
        let d = self.reshape(d, one.as_slice())?;
        let p = self.piece(lu, count * (n * n + n), one)?;
        let d = self.mul(p, d)?;
        self.push(Op::Rule(Rule::Det), DType::F32, one, &[d, t, lu])
    }

    /// The reduced `(q, r)` of the matrices `t`, `[…, m, n]`, as
    /// `torch.linalg.qr`: with `k = min(m, n)`, `q` is `[…, m, k]` with
    /// orthonormal columns and `r` is `[…, k, n]` and upper triangular.
    /// The gradient needs the first `k` columns independent.
    ///
    /// # Errors
    ///
    /// As [`cholesky`](Engine::cholesky), but the matrices need not be
    /// square.
    pub fn qr(&mut self, mut t: Lazy) -> Result<(Lazy, Lazy)> {
        let s = self.matrices(&mut t, false)?;
        let (p, n) = Self::qr_parts(&s)?;
        let flat = self.whole(Whole::Qr, DType::F32, Dims::new(&[n])?, &[t])?;
        self.two(flat, p)
    }

    fn two(&mut self, flat: Lazy, [p, q]: [Dims; 2]) -> Result<(Lazy, Lazy)> {
        Ok((self.piece(flat, 0, p)?, self.piece(flat, p.numel(), q)?))
    }

    fn qr_parts(s: &Dims) -> Result<([Dims; 2], usize)> {
        let (m, n) = sizes(s);
        let k = m.min(n);
        let p = [Self::like(s, &[m, k])?.0, Self::like(s, &[k, n])?.0];
        Ok((p, p[0].numel() + p[1].numel()))
    }

    fn svd_parts(s: &Dims) -> Result<([Dims; 3], usize)> {
        let (m, n) = sizes(s);
        let k = m.min(n);
        let p = [
            Self::like(s, &[m, k])?.0,
            Self::like(s, &[k])?.0,
            Self::like(s, &[k, n])?.0,
        ];
        Ok((p, p.iter().map(Dims::numel).sum()))
    }

    fn three(&mut self, flat: Lazy, [p, q, r]: [Dims; 3]) -> Result<(Lazy, Lazy, Lazy)> {
        let (a, b) = (p.numel(), p.numel() + q.numel());
        Ok((
            self.piece(flat, 0, p)?,
            self.piece(flat, a, q)?,
            self.piece(flat, b, r)?,
        ))
    }

    /// The reduced `(u, s, vᵀ)` of the matrices `t`, `[…, m, n]`, as
    /// `torch.linalg.svd` with `full_matrices=False`: `t = u·diag(s)·vᵀ`
    /// with the singular values in descending order. The first element of
    /// each left vector that is at least half its largest is positive.
    ///
    /// The gradient through the vectors of equal singular values does not
    /// exist, and comes out infinite or NaN, as in PyTorch.
    ///
    /// # Errors
    ///
    /// As [`qr`](Engine::qr).
    pub fn svd(&mut self, mut t: Lazy) -> Result<(Lazy, Lazy, Lazy)> {
        let s = self.matrices(&mut t, false)?;
        let (p, n) = Self::svd_parts(&s)?;
        let flat = self.whole(Whole::Svd, DType::F32, Dims::new(&[n])?, &[t])?;
        self.three(flat, p)
    }

    /// The eigenvalues, ascending, and the eigenvectors, one per column,
    /// of the symmetric matrices `t` read from their lower triangles, as
    /// `torch.linalg.eigh`. Signs and gradients are as for
    /// [`svd`](Engine::svd).
    ///
    /// # Errors
    ///
    /// As [`cholesky`](Engine::cholesky).
    pub fn eigh(&mut self, mut t: Lazy) -> Result<(Lazy, Lazy)> {
        let s = self.matrices(&mut t, true)?;
        let p = [Self::like(&s, &[sizes(&s).0])?.0, s];
        let n = Dims::new(&[p[0].numel() + p[1].numel()])?;
        let flat = self.whole(Whole::Eigh, DType::F32, n, &[t])?;
        self.two(flat, p)
    }

    /// The integers `0..n`.
    fn positions(&mut self, n: usize) -> Result<Lazy> {
        let one = self.full_i32(1, &[n])?;
        let c = self.cumsum(one, 0)?;
        let m = self.full_i32(-1, &[])?;
        self.add(c, m)
    }

    /// The `n × n` identity matrix.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the graph is full.
    pub fn eye(&mut self, n: usize) -> Result<Lazy> {
        let j = self.positions(n)?;
        let i = self.reshape(j, &[n, 1])?;
        let e = self.equal(i, j)?;
        self.cast(e, DType::F32)
    }

    /// The lower triangles of the matrices `t`, or the upper, with zeros
    /// elsewhere, and on the diagonal if `strict`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `t` holds matrices.
    pub fn triangle(&mut self, mut t: Lazy, upper: bool, strict: bool) -> Result<Lazy> {
        let s = self.matrices(&mut t, false)?;
        let (m, n) = sizes(&s);
        let i = self.positions(m)?;
        let i = self.reshape(i, &[m, 1])?;
        let j = self.positions(n)?;
        let (lo, hi) = if upper { (i, j) } else { (j, i) };
        let hi = if strict {
            hi
        } else {
            let one = self.full_i32(1, &[])?;
            self.add(hi, one)?
        };
        let keep = self.less(lo, hi)?;
        let zero = self.scalar(0.0)?;
        self.select(keep, t, zero)
    }

    /// The diagonals of the matrices `t`, `[…, n, n]`, as a view.
    fn diagonal(&mut self, t: Lazy) -> Result<Lazy> {
        let s = self.at(t)?.shape;
        let (r, n) = (s.rank(), sizes(&s).0);
        let count: usize = s.as_slice()[..r - 2].iter().product();
        // Every element n + 1 after the one before.
        let x = self.reshape(t, &[count, n * n])?;
        let x = self.pad(x, &[0, 0], &[count, n * (n + 1)], 0.0)?;
        let x = self.reshape(x, &[count, n, n + 1])?;
        let x = self.shrink(x, &[0, 0, 0], &[count, n, 1])?;
        let mut d = Dims::empty();
        for &x in &s.as_slice()[..r - 1] {
            d.push(x);
        }
        self.reshape(x, d.as_slice())
    }

    /// The matrices with the diagonals `t`.
    fn diagonals(&mut self, t: Lazy) -> Result<Lazy> {
        let mut s = self.at(t)?.shape;
        let n = s[s.rank() - 1];
        s.push(1);
        let t = self.reshape(t, s.as_slice())?;
        let e = self.eye(n)?;
        self.mul(t, e)
    }

    /// `x / y`, but 0 where `x` is.
    fn div_or_zero(&mut self, x: Lazy, y: Lazy) -> Result<Lazy> {
        let zero = self.scalar(0.0)?;
        let none = self.equal(x, zero)?;
        let q = self.div(x, y)?;
        self.select(none, zero, q)
    }

    // --- Samplers ---

    /// A sample of Gamma(α, 1) for each element `α` of `alpha`: it depends
    /// only on `seed`, its place and `α`, and equals mimir's. NaN unless
    /// `α` is positive. The gradient keeps the quantile of each sample.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless `alpha` holds floats.
    pub fn rand_gamma(&mut self, seed: u64, alpha: Lazy) -> Result<Lazy> {
        self.draw(Whole::Gamma, seed, alpha)
    }

    /// A sample of Poisson(λ) for each element `λ` of `rate`, otherwise as
    /// [`rand_gamma`](Engine::rand_gamma), but without a gradient.
    ///
    /// # Errors
    ///
    /// As [`rand_gamma`](Engine::rand_gamma).
    pub fn rand_poisson(&mut self, seed: u64, rate: Lazy) -> Result<Lazy> {
        self.draw(Whole::Poisson, seed, rate)
    }

    fn draw(&mut self, op: Whole, seed: u64, t: Lazy) -> Result<Lazy> {
        self.need_floats(&[t])?;
        let s = self.at(t)?.shape;
        let dtype = self.at(t)?.dtype;
        self.push(Op::Whole { op, seed }, dtype, s, &[t])
    }

    // --- Attention ---

    /// `softmax(q·kᵀ·scale + mask)·v`, as PyTorch's
    /// `scaled_dot_product_attention`, for queries `[…, h, q, d]`, keys
    /// `[…, hk, k, d]` and values `[…, hk, k, dv]`, whose leading
    /// dimensions broadcast. Each of the `hk` heads of keys serves `h/hk`
    /// heads of queries. Tensors of two dimensions have one head.
    ///
    /// The scores are never held at once, so memory grows with `q + k`,
    /// not `q·k`. A query that sees no key gets zeros.
    ///
    /// ```
    /// use ferrostat::engine::{Attention, Engine};
    ///
    /// # fn main() -> ferrostat::Result<()> {
    /// let mut g = Engine::new();
    /// let q = g.randn(1, &[2, 5, 8])?;
    /// let causal = Attention {
    ///     causal: Some(0),
    ///     ..Attention::default()
    /// };
    /// let y = g.attention(q, q, q, causal)?;
    /// g.realize(&[y])?;
    /// assert_eq!(g.shape(y)?.as_slice(), &[2, 5, 8]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] or [`StatError::InvalidParameter`]
    /// if the shapes do not fit.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn attention(&mut self, q: Lazy, k: Lazy, v: Lazy, how: Attention) -> Result<Lazy> {
        let (k, v) = (self.wide(k)?, self.wide(v)?);
        self.attention_kept(q, k, v, how)
    }

    /// [`Engine::attention`] that reads keys and values of 16-bit floats
    /// where they are, only as far as a query sees them. It has no gradient
    /// if they are.
    pub(crate) fn attention_kept(
        &mut self,
        q: Lazy,
        mut k: Lazy,
        mut v: Lazy,
        how: Attention,
    ) -> Result<Lazy> {
        let q = self.wide(q)?;
        let half = match (self.at(k)?.dtype, self.at(v)?.dtype) {
            (DType::F16, DType::F16) => Some(false),
            (DType::BF16, DType::BF16) => Some(true),
            _ => {
                (k, v) = (self.wide(k)?, self.wide(v)?);
                None
            }
        };
        let shapes = [self.at(q)?.shape, self.at(k)?.shape, self.at(v)?.shape];
        let r = shapes[0].rank();
        if r < 2 || shapes.iter().any(|s| s.rank() != r) {
            return bad("attention takes queries, keys and values of matching shapes");
        }
        if r == 2 {
            let mut one = [q, k, v];
            for (t, s) in one.iter_mut().zip(&shapes) {
                *t = self.reshape(*t, &[1, s[0], s[1]])?;
            }
            let y = self.attention_kept(one[0], one[1], one[2], how)?;
            return self.reshape(y, &[shapes[0][0], shapes[2][1]]);
        }
        // The leading dimensions broadcast, the heads do not.
        let mut lead = [q; 3];
        for (l, s) in lead.iter_mut().zip(&shapes) {
            let d = Dims::new(&s.as_slice()[..r - 3])?;
            *l = self.push(Op::Const(0.0), DType::F32, d, &[])?;
        }
        let lead = self.common(&lead)?;
        let mut qkv = [q, k, v];
        for (t, s) in qkv.iter_mut().zip(&shapes) {
            let mut d = lead;
            for &x in &s.as_slice()[r - 3..] {
                d.push(x);
            }
            *t = self.stretch(*t, Dims::new(d.as_slice())?)?;
        }
        let s = qkv.map(|t| self.g.nodes[t.i as usize].shape);
        let z = Sizes::new(s[0].as_slice(), s[1].as_slice(), s[2].as_slice())?;
        if z.d == 0 || z.dv == 0 {
            return Err(StatError::EmptyInput);
        }
        let mask = match how.mask {
            None => None,
            Some(m) => {
                let m = self.detach(m)?;
                let m = if self.at(m)?.dtype == DType::I32 {
                    let (none, zero) = (self.scalar(f32::NEG_INFINITY)?, self.scalar(0.0)?);
                    self.select(m, zero, none)?
                } else {
                    m
                };
                let mut d = s[0];
                d.set(r - 1, z.k);
                let d = Dims::new(d.as_slice())?;
                Some(self.expand(m, d.as_slice())?)
            }
        };
        let op = Attn {
            scale: how.scale.unwrap_or((1.0 / (z.d as f64).sqrt()) as f32),
            causal: how.causal,
            half,
        };
        let rows = z.heads * z.rows();
        let flat = Dims::new(&[rows * (z.dv + 1)])?;
        let mut args = [q; 4];
        args[..3].copy_from_slice(&qkv);
        let n = if let Some(m) = mask {
            args[3] = m;
            4
        } else {
            3
        };
        let y = self.whole(Whole::Attention(op), DType::F32, flat, &args[..n])?;
        let mut d = s[0];
        d.set(r - 1, z.dv);
        self.piece(y, 0, Dims::new(d.as_slice())?)
    }

    fn attention_back(
        &mut self,
        a: Attn,
        y: Lazy,
        g: Lazy,
        src: &[Lazy],
        want: [bool; 8],
    ) -> Result<Grads> {
        if a.half.is_some() {
            return bad("attention to 16-bit keys has no gradient");
        }
        let (q, k, v) = (src[0], src[1], src[2]);
        let s = [q, k, v].map(|t| self.g.nodes[t.i as usize].shape);
        let z = Sizes::new(s[0].as_slice(), s[1].as_slice(), s[2].as_slice())?;
        let rows = z.heads * z.rows();
        let o = self.shrink(y, &[0], &[rows * z.dv])?;
        let l = self.shrink(y, &[rows * z.dv], &[rows])?;
        let g = self.shrink(g, &[0], &[rows * z.dv])?;
        let mut args = [q, k, v, o, l, g, q];
        if let Some(&m) = src.get(3) {
            args[6] = m;
        }
        let n = s.iter().map(Dims::numel);
        let flat = Dims::new(&[n.sum()])?;
        let op = Whole::AttentionGrad(a);
        let d = self.whole(op, DType::F32, flat, &args[..src.len() + 3])?;
        let mut out = [None; 4];
        let mut at = 0;
        for i in 0..3 {
            if want[i] {
                out[i] = Some((src[i], self.piece(d, at, s[i])?));
            }
            at += s[i].numel();
        }
        Ok(out)
    }

    /// Attention from products and a softmax, for its second derivative.
    fn attention_parts(&mut self, a: Attn, qkv: [Lazy; 3], mask: Option<Lazy>) -> Result<Lazy> {
        let [q, mut k, mut v] = qkv;
        let (sq, sk) = (self.at(q)?.shape, self.at(k)?.shape);
        let r = sq.rank();
        let group = sq[r - 3] / sk[r - 3];
        if group > 1 {
            for t in [&mut k, &mut v] {
                let s = self.at(*t)?.shape;
                let mut d = [1; MAX_RANK + 1];
                d[..r - 2].copy_from_slice(&s.as_slice()[..r - 2]);
                d[r - 1..=r].copy_from_slice(&s.as_slice()[r - 2..]);
                *t = self.reshape(*t, &d[..=r])?;
                d[r - 2] = group;
                *t = self.expand(*t, &d[..=r])?;
                let mut w = s;
                w.set(r - 3, sq[r - 3]);
                *t = self.reshape(*t, w.as_slice())?;
            }
        }
        let kt = self.transpose(k)?;
        let x = self.matmul(q, kt)?;
        let mut x = self.mul_scalar(x, a.scale)?;
        if let Some(m) = mask {
            x = self.add(x, m)?;
        }
        let none = self.scalar(f32::NEG_INFINITY)?;
        let zero = self.scalar(0.0)?;
        if let Some(c) = a.causal {
            let (n, m) = (sq[r - 2], sk[r - 2]);
            let i = self.positions(n)?;
            let i = self.reshape(i, &[n, 1])?;
            let far = i64::from(i32::MAX / 2);
            let c = c.clamp(-far, far) as i32;
            let c = self.full_i32(c, &[])?;
            let i = self.add(i, c)?;
            let j = self.positions(m)?;
            let hidden = self.less(i, j)?;
            x = self.select(hidden, none, x)?;
        }
        let axis = mask_of(&self.at(x)?.shape, &[r - 1])?;
        let d = self.detach(x)?;
        let m = self.reduce(true, d, axis)?;
        let empty = self.equal(m, none)?;
        let m = self.select(empty, zero, m)?;
        let x = self.sub(x, m)?;
        let e = self.exp(x)?;
        let s = self.reduce(false, e, axis)?;
        let one = self.scalar(1.0)?;
        let null = self.equal(s, zero)?;
        let s = self.select(null, one, s)?;
        let p = self.div(e, s)?;
        self.matmul(p, v)
    }

    /// The gradients for the sources of an attention's gradient `y`, whose
    /// gradient is `h`: those of a scalar product of the first derivative.
    fn attention_twice(&mut self, a: Attn, h: Lazy, src: &[Lazy]) -> Result<[Lazy; 4]> {
        let s = [0, 1, 2].map(|i| self.g.nodes[src[i].i as usize].shape);
        // Under names of their own, so that only this use counts.
        let mut x = [src[0], src[1], src[2], src[5]];
        for t in &mut x {
            *t = self.detach(*t)?;
        }
        let y = self.attention_parts(a, [x[0], x[1], x[2]], src.get(6).copied())?;
        let sy = self.at(y)?.shape;
        let g = self.reshape(x[3], sy.as_slice())?;
        let l = self.mul(y, g)?;
        let l = self.sum(l, &[])?;
        let first = self.grad(l, &x[..3])?;
        let mut total = self.scalar(0.0)?;
        let mut at = 0;
        for (d, s) in first.into_iter().zip(s) {
            let h = self.piece(h, at, s)?;
            let h = self.detach(h)?;
            let p = self.mul(d, h)?;
            let p = self.sum(p, &[])?;
            total = self.add(total, p)?;
            at += s.numel();
        }
        let d = self.grad(total, &x)?;
        Ok([d[0], d[1], d[2], d[3]])
    }

    // --- Derivatives ---

    /// The derivative at `x` of a special function, whose value is `y`.
    pub(super) fn special_slope(&mut self, op: EOp, x: Lazy, y: Lazy) -> Result<Lazy> {
        const TWO: f32 = std::f32::consts::FRAC_2_SQRT_PI;
        match op {
            EOp::Log1p => {
                let d = self.add_scalar(x, 1.0)?;
                self.recip(d)
            }
            EOp::Expm1 => self.add_scalar(y, 1.0),
            EOp::Erf => {
                let n = self.neg(x)?;
                let q = self.mul(x, n)?;
                let e = self.exp(q)?;
                self.mul_scalar(e, TWO)
            }
            EOp::ErfInv => {
                let q = self.mul(y, y)?;
                let e = self.exp(q)?;
                self.mul_scalar(e, 1.0 / TWO)
            }
            EOp::Lgamma => self.digamma(x),
            EOp::Digamma => {
                let s = self.at(x)?.shape;
                self.push(Op::Elem(EOp::Trigamma), DType::F32, s, &[x])
            }
            _ => bad(NO_SECOND),
        }
    }

    pub(super) fn rule_back(
        &mut self,
        r: Rule,
        y: Lazy,
        g: Lazy,
        src: &[Lazy],
        want: [bool; 8],
    ) -> Result<Grads> {
        let a = src[1];
        let sa = self.at(a)?.shape;
        match r {
            Rule::Solve { trans } => {
                let (b, lu) = (src[2], src[3]);
                // The factors may be of fewer matrices than `a` holds now.
                let n = sizes(&sa).0;
                let count = self.at(lu)?.shape.numel() / (n * n + n + 1);
                let all: usize = sa.as_slice()[..sa.rank() - 2].iter().product();
                let one = if count == all { sa } else { self.factored(lu)? };
                let gb = self.solve_by(a, one, g, lu, !trans)?;
                let ga = if want[1] {
                    let (l, r) = if trans { (y, gb) } else { (gb, y) };
                    let t = self.transpose(r)?;
                    let d = self.matmul(l, t)?;
                    Some((a, self.neg(d)?))
                } else {
                    None
                };
                Ok([ga, want[2].then_some((b, gb)), None, None])
            }
            Rule::LogDet | Rule::Det => {
                let n = sizes(&sa).0;
                let e = self.eye(n)?;
                let e = self.stretch(e, sa)?;
                let inv = self.solve_by(a, sa, e, src[2], true)?;
                let g = if r == Rule::Det { self.mul(g, y)? } else { g };
                let mut d = self.at(g)?.shape;
                d.push(1);
                d.push(1);
                let g = self.reshape(g, d.as_slice())?;
                Ok([Some((a, self.mul(inv, g)?)), None, None, None])
            }
        }
    }

    /// The shape of the matrices whose factors are `lu`.
    fn factored(&self, lu: Lazy) -> Result<Dims> {
        let n = *self.at(lu)?;
        Ok(self.g.nodes[self.g.src(&n, 0) as usize].shape)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn whole_back(
        &mut self,
        op: Whole,
        y: Lazy,
        g: Lazy,
        src: &[Lazy],
        want: [bool; 8],
    ) -> Result<Grads> {
        let x = src[0];
        let sx = self.at(x)?.shape;
        let one = |d: Lazy| Ok([Some((x, d)), None, None, None]);
        match op {
            Whole::Cum {
                how: Cum::Sum,
                axis,
                back,
                ..
            } => one(self.cum(g, Cum::Sum, usize::from(axis), !back)?),
            Whole::Cum {
                how: Cum::Max,
                axis,
                back,
                ..
            } => {
                let i = self.cum(x, Cum::Place, usize::from(axis), back)?;
                let z = self.full(0.0, sx.as_slice())?;
                one(self.scatter_add(z, usize::from(axis), i, g)?)
            }
            Whole::Cum {
                how: Cum::LogSumExp,
                axis,
                back,
                ..
            } => {
                // Σ g_i e^(x_j − y_i) over the i from j on, relative to y_j.
                let op = Whole::Decay { axis, back: !back };
                let z = self.whole(op, DType::F32, sx, &[y, g])?;
                let d = self.sub(x, y)?;
                let e = self.exp(d)?;
                let (none, zero) = (self.scalar(f32::NEG_INFINITY)?, self.scalar(0.0)?);
                let gone = self.equal(x, none)?;
                let e = self.select(gone, zero, e)?;
                one(self.mul(z, e)?)
            }
            Whole::Decay { axis, back } => {
                let h = src[1];
                let op = Whole::Decay { axis, back: !back };
                let w = self.whole(op, DType::F32, sx, &[x, g])?;
                let dx = if want[0] {
                    let (p, q) = (self.mul(g, y)?, self.mul(h, w)?);
                    let (p, q) = if back { (p, q) } else { (q, p) };
                    Some((x, self.sub(p, q)?))
                } else {
                    None
                };
                Ok([dx, want[1].then_some((h, w)), None, None])
            }
            Whole::Segment { max: true, .. } => one(self.max_back(y, g, src)?),
            Whole::Segment { max: false, .. } => {
                let by = |i: usize| Lists {
                    offsets: src[i],
                    list: src[i + 1],
                };
                one(self.gathered_sum(g, by(3), by(1))?)
            }
            Whole::Fft { inverse } => {
                one(self.whole(Whole::Fft { inverse: !inverse }, DType::F32, sx, &[g])?)
            }
            Whole::Cholesky => {
                // l⁻ᵀ·Φ(lᵀ·g)·l⁻¹, Φ the lower triangle made symmetric.
                let lt = self.transpose(y)?;
                let p = self.matmul(lt, g)?;
                let p = self.triangle(p, false, false)?;
                let q = self.triangle(p, false, true)?;
                let q = self.transpose(q)?;
                let p = self.add(p, q)?;
                let p = self.mul_scalar(p, 0.5)?;
                let p = self.tri(lt, p, true, false)?;
                let p = self.transpose(p)?;
                let p = self.tri(lt, p, true, false)?;
                one(self.transpose(p)?)
            }
            Whole::TriSolve { upper, unit } => {
                let at = self.transpose(x)?;
                let gb = self.tri(at, g, !upper, unit)?;
                let ga = if want[0] {
                    let yt = self.transpose(y)?;
                    let d = self.matmul(gb, yt)?;
                    let d = self.neg(d)?;
                    Some((x, self.triangle(d, upper, unit)?))
                } else {
                    None
                };
                Ok([ga, want[1].then_some((src[1], gb)), None, None])
            }
            Whole::Qr => {
                let (p, _) = Self::qr_parts(&sx)?;
                let (q, r) = self.two(y, p)?;
                let (gq, gr) = self.two(g, p)?;
                one(self.qr_back(q, r, gq, gr)?)
            }
            Whole::Svd => {
                let (p, _) = Self::svd_parts(&sx)?;
                let (y, g) = (self.three(y, p)?, self.three(g, p)?);
                one(self.svd_back(y, g)?)
            }
            Whole::Eigh => {
                let n = sizes(&sx).0;
                let p = [Self::like(&sx, &[n])?.0, sx];
                let ((w, v), (gw, gv)) = (self.two(y, p)?, self.two(g, p)?);
                let vt = self.transpose(v)?;
                let a = self.matmul(vt, gv)?;
                let e = self.gaps(w)?;
                let half = self.skew(a)?;
                let half = self.mul_scalar(half, 0.5)?;
                let m = self.div_or_zero(half, e)?;
                let d = self.diagonals(gw)?;
                let m = self.add(m, d)?;
                let m = self.matmul(v, m)?;
                one(self.matmul(m, vt)?)
            }
            Whole::Gamma => {
                let d = self.whole(Whole::GammaGrad, DType::F32, sx, &[x, y])?;
                one(self.mul(g, d)?)
            }
            Whole::Attention(a) => self.attention_back(a, y, g, src, want),
            Whole::AttentionGrad(a) => {
                let d = self.attention_twice(a, g, src)?;
                Ok(std::array::from_fn(|i| {
                    let k = [0, 1, 2, 5][i];
                    want[k].then_some((src[k], d[i]))
                }))
            }
            Whole::Lu | Whole::GammaGrad => bad(NO_SECOND),
            Whole::Cum { .. } | Whole::Order { .. } | Whole::Poisson => Ok([None; 4]),
        }
    }

    /// `m − mᵀ`.
    fn skew(&mut self, m: Lazy) -> Result<Lazy> {
        let t = self.transpose(m)?;
        self.sub(m, t)
    }

    /// `e[i, j] = w[j] − w[i]`, and 1 on the diagonal.
    fn gaps(&mut self, w: Lazy) -> Result<Lazy> {
        let s = self.at(w)?.shape;
        let n = s[s.rank() - 1];
        let mut col = s;
        col.push(1);
        let mut row = col;
        let r = row.rank();
        row.set(r - 2, 1);
        row.set(r - 1, n);
        let (col, row) = (
            self.reshape(w, col.as_slice())?,
            self.reshape(w, row.as_slice())?,
        );
        let e = self.sub(row, col)?;
        let i = self.eye(n)?;
        self.add(e, i)
    }

    fn qr_back(&mut self, q: Lazy, r: Lazy, gq: Lazy, gr: Lazy) -> Result<Lazy> {
        let sr = self.at(r)?.shape;
        let (axis, (m, n)) = (sr.rank() - 1, sizes(&sr));
        let qt = self.transpose(q)?;
        if m < n {
            // a = [x y] with x = q·r₁ and y = q·r₂.
            let (r1, r2) = (self.span(r, axis, 0, m)?, self.span(r, axis, m, n - m)?);
            let (g1, g2) = (self.span(gr, axis, 0, m)?, self.span(gr, axis, m, n - m)?);
            let y = self.matmul(q, r2)?;
            let t = self.transpose(g2)?;
            let t = self.matmul(y, t)?;
            let gq = self.add(gq, t)?;
            let (a, b) = (self.qr_back(q, r1, gq, g1)?, self.matmul(q, g2)?);
            return self.cat(&[a, b], axis);
        }
        // (gq + q·sym(triu(gr·rᵀ − qᵀ·gq)))·r⁻ᵀ
        let rt = self.transpose(r)?;
        let (a, b) = (self.matmul(gr, rt)?, self.matmul(qt, gq)?);
        let s = self.sub(a, b)?;
        let s = self.triangle(s, true, false)?;
        let t = self.triangle(s, true, true)?;
        let t = self.transpose(t)?;
        let s = self.add(s, t)?;
        let s = self.matmul(q, s)?;
        let c = self.add(gq, s)?;
        let c = self.transpose(c)?;
        let d = self.tri(r, c, true, false)?;
        self.transpose(d)
    }

    #[allow(clippy::many_single_char_names)]
    fn svd_back(
        &mut self,
        (u, s, vh): (Lazy, Lazy, Lazy),
        (gu, gs, gvh): (Lazy, Lazy, Lazy),
    ) -> Result<Lazy> {
        let (m, k) = sizes(&self.at(u)?.shape);
        let n = sizes(&self.at(vh)?.shape).1;
        let mut col = self.at(s)?.shape;
        col.push(1);
        let mut row = col;
        let r = row.rank();
        row.set(r - 2, 1);
        row.set(r - 1, k);
        let (sc, sr) = (
            self.reshape(s, col.as_slice())?,
            self.reshape(s, row.as_slice())?,
        );
        let s2 = self.mul(s, s)?;
        let e = self.gaps(s2)?;
        let (ut, gv) = (self.transpose(u)?, self.transpose(gvh)?);
        let (uu, vv) = (self.matmul(ut, gu)?, self.matmul(vh, gv)?);
        let a = self.skew(uu)?;
        let a = self.div_or_zero(a, e)?;
        let a = self.mul(a, sr)?;
        let b = self.skew(vv)?;
        let b = self.div_or_zero(b, e)?;
        let b = self.mul(sc, b)?;
        let d = self.diagonals(gs)?;
        let i = self.add(a, b)?;
        let i = self.add(i, d)?;
        let i = self.matmul(u, i)?;
        let mut ga = self.matmul(i, vh)?;
        if m > k {
            // What of gu lies outside the span of u.
            let p = self.matmul(u, uu)?;
            let p = self.sub(gu, p)?;
            let p = self.div_or_zero(p, sr)?;
            let p = self.matmul(p, vh)?;
            ga = self.add(ga, p)?;
        }
        if n > k {
            let v = self.transpose(vh)?;
            let p = self.matmul(v, vv)?;
            let p = self.sub(gv, p)?;
            let p = self.div_or_zero(p, sr)?;
            let p = self.transpose(p)?;
            let p = self.matmul(u, p)?;
            ga = self.add(ga, p)?;
        }
        Ok(ga)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn values(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7919 % 257) as f32 - 128.0) / 64.0)
            .collect()
    }

    #[test]
    fn attention_reads_halves_as_it_reads_floats() {
        for half in [DType::F16, DType::BF16] {
            for queries in [1, 3, 200] {
                let g = &mut Engine::new();
                let q = g
                    .data(&values(4 * queries * 5), &[1, 4, queries, 5])
                    .unwrap();
                // Odd offsets, and views that must be copied.
                let k = g.data_as(&values(2 * 301 * 5), half, &[1, 2, 301, 5]);
                let v = g.data_as(&values(2 * 300 * 3 + 1), half, &[1801]);
                let (k, v) = (k.unwrap(), v.unwrap());
                let k = g.shrink(k, &[0, 0, 1, 0], &[1, 2, 300, 5]).unwrap();
                let v = g.shrink(v, &[1], &[1800]).unwrap();
                let v = g.reshape(v, &[1, 2, 300, 3]).unwrap();
                let how = Attention {
                    causal: Some(70),
                    ..Attention::default()
                };
                let a = g.attention_kept(q, k, v, how).unwrap();
                let b = g.attention(q, k, v, how).unwrap();
                g.realize(&[a, b]).unwrap();
                assert_eq!(g.read(a).unwrap(), g.read(b).unwrap());
            }
        }
    }

    #[test]
    fn products_by_rows_of_halves_are_exact() {
        for half in [DType::F16, DType::BF16] {
            for (m, k, n) in [(1, 7, 5), (3, 64, 9), (4, 33, 4), (21, 130, 50)] {
                let g = &mut Engine::new();
                let x = g.data(&values(m * k), &[m, k]).unwrap();
                let w = g.data_as(&values(n * k), half, &[n, k]).unwrap();
                let a = g.matmul_exact(x, w).unwrap();
                let wide = g.cast(w, DType::F32).unwrap();
                let c = g.matmul_exact(x, wide).unwrap();
                let b = g.matmul_t(x, w).unwrap();
                g.realize(&[a, b, c]).unwrap();
                // The values are multiples of 1/64 below 2: sums are exact.
                assert_eq!(g.read(a).unwrap(), g.read(b).unwrap());
                assert_eq!(g.read(c).unwrap(), g.read(b).unwrap());
            }
        }
    }
}

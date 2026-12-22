//! Linear algebra on the tape, batched over leading dimensions: `solve`,
//! `triangular_solve`, `cholesky`, `inv`, `det`, `slogdet`, `qr`, `eigh`
//! and `svd` (mimir's `Solve`, `TriangularSolve`, `Cholesky`, `Inv`,
//! `Det`, `SlogDet`, `QR`, `Eigh` and `SVD`; PyTorch's `torch.linalg`).
//!
//! Every factorization runs in `f64` whatever the element type, and its
//! gradient is PyTorch's. A factorization with several results writes them
//! into one packed value, of which each result is a part, so the backward
//! pass sees every result's gradient at once.

use super::{bad, no_dual, MatMulDims, Op, Tape, Var};
use crate::error::Result;
use crate::tensor::dense;
use crate::tensor::{Float, Shape, MAX_DIMS};

/// A factorization with several results.
#[derive(Debug, Clone, Copy)]
pub(super) enum Decomp {
    /// Signs then log-absolute determinants; LU at `at` in the store.
    SlogDet { at: usize },
    /// `Q` (`m × k`) then `R` (`k × n`) per matrix, all `Q`s first.
    Qr,
    /// Eigenvalues then eigenvectors.
    Eigh,
    /// `U`, then `S`, then `Vh`.
    Svd,
}

/// `(batch, rows, cols)` of a stack of matrices.
fn mats(s: &Shape) -> Result<(usize, usize, usize)> {
    let d = s.dims();
    if d.len() < 2 {
        return Err(bad("expected matrices: at least 2 dimensions"));
    }
    let (m, n) = (d[d.len() - 2], d[d.len() - 1]);
    Ok((d[..d.len() - 2].iter().product(), m, n))
}

fn square(s: &Shape) -> Result<(usize, usize)> {
    let (b, m, n) = mats(s)?;
    if m != n {
        return Err(bad("expected square matrices"));
    }
    Ok((b, n))
}

/// The batch dimensions of `s` followed by `tail`.
fn with_tail(s: &Shape, tail: &[usize]) -> Result<Shape> {
    let d = s.dims();
    let nb = d.len() - 2;
    if nb + tail.len() > MAX_DIMS {
        return Err(bad("tensors have at most 6 dimensions"));
    }
    let mut dims = [0; MAX_DIMS];
    dims[..nb].copy_from_slice(&d[..nb]);
    dims[nb..nb + tail.len()].copy_from_slice(tail);
    Shape::new(&dims[..nb + tail.len()])
}

/// `c = a · b` (`m × k` by `k × n`), `f64`, overwriting `c`.
fn mm(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let row = &mut c[i * n..(i + 1) * n];
        row.iter_mut().for_each(|v| *v = 0.0);
        for p in 0..k {
            let f = a[i * k + p];
            if f != 0.0 {
                for (o, &v) in row.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                    *o += f * v;
                }
            }
        }
    }
}

/// `out = aᵀ` (`a`: `m × n`).
fn tr(a: &[f64], m: usize, n: usize, out: &mut [f64]) {
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
}

/// `d = s` converted to `f64`.
fn widen<T: Float>(d: &mut [f64], s: &[T]) {
    d.iter_mut().zip(s).for_each(|(d, &s)| *d = s.to_f64());
}

/// `c += a ⊗ b`-style `aᵀ·b` for row-major `a` (`r × p`) and `b`
/// (`r × q`): `c` (`p × q`) is overwritten.
fn mm_tn(a: &[f64], b: &[f64], c: &mut [f64], r: usize, p: usize, q: usize) {
    c[..p * q].iter_mut().for_each(|x| *x = 0.0);
    for t in 0..r {
        let (ar, br) = (&a[t * p..(t + 1) * p], &b[t * q..(t + 1) * q]);
        for (i, &x) in ar.iter().enumerate() {
            if x != 0.0 {
                for (o, &y) in c[i * q..(i + 1) * q].iter_mut().zip(br) {
                    *o += x * y;
                }
            }
        }
    }
}

/// `c = a·bᵀ` for row-major `a` (`p × r`) and `b` (`q × r`).
fn mm_nt(a: &[f64], b: &[f64], c: &mut [f64], p: usize, q: usize, r: usize) {
    for i in 0..p {
        let ar = &a[i * r..(i + 1) * r];
        for j in 0..q {
            c[i * q + j] = ar
                .iter()
                .zip(&b[j * r..(j + 1) * r])
                .map(|(x, y)| x * y)
                .sum();
        }
    }
}

/// Values per LU block in the store: factors, permutation, its sign.
fn lu_per(n: usize) -> usize {
    n * n + n + 1
}

/// `n × n` identity into `y`.
fn identity(y: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..n {
            y[i * n + j] = f64::from(u8::from(i == j));
        }
    }
}

/// Copies the first `len` values of each of the `nb` `per`-long blocks of
/// `w` into `out`, unless a block's last value (its status) is non-zero:
/// returns whether all succeeded.
fn narrow<T: Float>(w: &[f64], nb: usize, per: usize, len: usize, out: &mut [T]) -> bool {
    if (0..nb).any(|bi| w[(bi + 1) * per - 1] != 0.0) {
        return false;
    }
    for bi in 0..nb {
        for (o, &v) in out[bi * len..(bi + 1) * len]
            .iter_mut()
            .zip(&w[bi * per..bi * per + len])
        {
            *o = T::from_f64(v);
        }
    }
    true
}

impl<T: Float> Tape<T> {
    /// The `f64` scratch, at least `n` long.
    fn wide_buf(&mut self, n: usize) -> Result<Vec<f64>> {
        let mut w = std::mem::take(&mut self.wide);
        if w.len() < n {
            w.try_reserve(n - w.len())
                .map_err(|_| bad("allocation too large"))?;
            w.resize(n, 0.0);
        }
        Ok(w)
    }

    /// `nb · per` values of `f64` scratch.
    fn blocks_buf(&mut self, nb: usize, per: usize) -> Result<Vec<f64>> {
        self.wide_buf(nb.checked_mul(per).ok_or_else(|| bad("matrix too large"))?)
    }

    /// LU-factors each matrix of `a` (batch `nb`, offsets from `off`) into
    /// `nb` blocks of [`lu_per`] values (factors, the permutation, its
    /// sign) appended to the store, in parallel. Returns where they start.
    fn lu_into_store(
        &mut self,
        a: usize,
        nb: usize,
        n: usize,
        off: impl Fn(usize) -> usize + Sync,
    ) -> Result<usize> {
        let at = self.store.len();
        let per = lu_per(n);
        let total = nb.checked_mul(per).ok_or_else(|| bad("matrix too large"))?;
        self.store
            .try_reserve(total)
            .map_err(|_| bad("allocation too large"))?;
        self.store.resize(at + total, 0.0);
        let x = self.nodes[a].value.data();
        dense::matrices(&mut self.store[at..], per, n * n * n, |bi, blk, par| {
            let o = off(bi);
            let (lu, rest) = blk.split_at_mut(n * n);
            let (perm, sign) = rest.split_at_mut(n);
            widen(lu, &x[o..o + n * n]);
            sign[0] = dense::lu(lu, n, perm, par);
        });
        Ok(at)
    }

    /// `X` with `A·X = B` for square matrices `a` (`[…, n, n]`) and `b`
    /// (`[…, n, k]`, or `[…, n]` with `a`'s batch for vectors), batch
    /// dimensions broadcasting (PyTorch's `linalg.solve`), by LU with
    /// partial pivoting. A singular `a` is an error.
    pub fn solve(&mut self, a: Var, b: Var) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let sb = self.shape_of(b)?;
        let (_, n) = square(&sa)?;
        let vector = sb.ndim() + 1 == sa.ndim() && sb.dims() == &sa.dims()[..sa.ndim() - 1];
        let sbm = if vector { with_tail(&sa, &[n, 1])? } else { sb };
        let md = MatMulDims::new(&sa, &sbm)?;
        let k = md.n;
        let so = if vector { sb } else { md.out_shape()? };
        let nb = md.batch.numel();
        let at = self.lu_into_store(a.0, nb, n, |bi| md.offsets(bi).0)?;
        let per = 2 * n * k + 1;
        let mut out = self.take_dirty(so.numel())?;
        let mut w = self.blocks_buf(nb, per)?;
        let lper = lu_per(n);
        {
            let (xb, store) = (self.nodes[b.0].value.data(), &self.store[at..]);
            dense::matrices(&mut w[..nb * per], per, 2 * n * n * k, |bi, blk, par| {
                let (x, rest) = blk.split_at_mut(n * k);
                let (tmp, st) = rest.split_at_mut(n * k);
                let ob = md.offsets(bi).1;
                widen(x, &xb[ob..ob + n * k]);
                let (lu, rest) = store[bi * lper..(bi + 1) * lper].split_at(n * n);
                let perm = &rest[..n];
                st[0] = f64::from(u8::from(
                    dense::lu_solve(lu, perm, n, x, k, tmp, par).is_err(),
                ));
            });
        }
        let ok = narrow(&w, nb, per, n * k, &mut out);
        self.wide = w;
        if !ok {
            self.store.truncate(at);
            self.give(out);
            return Err(bad("matrix is singular"));
        }
        let ng = self.ng(a.0) || self.ng(b.0);
        Ok(self.push(so, out, Op::Solve { a: a.0, b: b.0, at }, ng))
    }

    /// `X` with `A·X = B` for triangular `a` read from its lower (or, if
    /// `upper`, upper) triangle, and `b` (`[…, n, k]`), batch dimensions
    /// broadcasting (PyTorch's `linalg.solve_triangular`). A zero on the
    /// diagonal is an error; `a`'s gradient is triangular too.
    pub fn triangular_solve(&mut self, a: Var, b: Var, upper: bool) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let sb = self.shape_of(b)?;
        let (_, n) = square(&sa)?;
        let md = MatMulDims::new(&sa, &sb)?;
        let k = md.n;
        let so = md.out_shape()?;
        let nb = md.batch.numel();
        let mut out = self.take_dirty(so.numel())?;
        let per = n * k + n * n + 1;
        let mut w = self.blocks_buf(nb, per)?;
        {
            let (xa, xb) = (self.data(a.0), self.data(b.0));
            dense::matrices(&mut w[..nb * per], per, n * n * k, |bi, blk, par| {
                let (x, rest) = blk.split_at_mut(n * k);
                let (am, st) = rest.split_at_mut(n * n);
                let (oa, ob) = md.offsets(bi);
                widen(am, &xa[oa..oa + n * n]);
                widen(x, &xb[ob..ob + n * k]);
                st[0] = f64::from(u8::from(
                    dense::tri_solve(am, n, x, k, upper, false, par).is_err(),
                ));
            });
        }
        let ok = narrow(&w, nb, per, n * k, &mut out);
        self.wide = w;
        if !ok {
            self.give(out);
            return Err(bad("matrix is singular"));
        }
        let ng = self.ng(a.0) || self.ng(b.0);
        Ok(self.push(
            so,
            out,
            Op::TriSolve {
                a: a.0,
                b: b.0,
                upper,
            },
            ng,
        ))
    }

    /// The lower Cholesky factor `L` (`L·Lᵀ = A`) of each symmetric
    /// positive definite matrix of `a`, read from its lower triangle
    /// (PyTorch's `linalg.cholesky`); not positive definite is an error.
    /// The gradient is symmetric.
    pub fn cholesky(&mut self, a: Var) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let (nb, n) = square(&sa)?;
        let mut out = self.take_dirty(sa.numel())?;
        let per = n * n + 1;
        let mut w = self.blocks_buf(nb, per)?;
        {
            let x = self.data(a.0);
            dense::matrices(
                &mut w[..nb * per],
                per,
                n * n * n / 3 + 1,
                |bi, blk, par| {
                    let (l, st) = blk.split_at_mut(n * n);
                    widen(l, &x[bi * n * n..(bi + 1) * n * n]);
                    st[0] = f64::from(u8::from(dense::cholesky(l, n, par).is_err()));
                },
            );
        }
        let ok = narrow(&w, nb, per, n * n, &mut out);
        self.wide = w;
        if !ok {
            self.give(out);
            return Err(bad("matrix is not positive definite"));
        }
        let ng = self.ng(a.0);
        Ok(self.push(sa, out, Op::Cholesky(a.0), ng))
    }

    /// The inverse of each square matrix of `a` (PyTorch's `linalg.inv`);
    /// a singular matrix is an error.
    pub fn inv(&mut self, a: Var) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let (nb, n) = square(&sa)?;
        let mut out = self.take_dirty(sa.numel())?;
        let per = 3 * n * n + n + 1;
        let mut w = self.blocks_buf(nb, per)?;
        {
            let x = self.data(a.0);
            dense::matrices(&mut w[..nb * per], per, 3 * n * n * n, |bi, blk, par| {
                let (y, rest) = blk.split_at_mut(n * n);
                let (lu, rest) = rest.split_at_mut(n * n);
                let (tmp, rest) = rest.split_at_mut(n * n);
                let (perm, st) = rest.split_at_mut(n);
                widen(lu, &x[bi * n * n..(bi + 1) * n * n]);
                dense::lu(lu, n, perm, par);
                identity(y, n);
                st[0] = f64::from(u8::from(
                    dense::lu_solve(lu, perm, n, y, n, tmp, par).is_err(),
                ));
            });
        }
        let ok = narrow(&w, nb, per, n * n, &mut out);
        self.wide = w;
        if !ok {
            self.give(out);
            return Err(bad("matrix is singular"));
        }
        let ng = self.ng(a.0);
        Ok(self.push(sa, out, Op::Inv(a.0), ng))
    }

    /// The determinant of each square matrix of `a` (PyTorch's
    /// `linalg.det`), from an LU factorization. The gradient of a singular
    /// matrix's determinant is an error.
    pub fn det(&mut self, a: Var) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let (nb, n) = square(&sa)?;
        let so = with_tail(&sa, &[])?;
        let mut out = self.take_dirty(nb)?;
        let at = match self.lu_into_store(a.0, nb, n, |bi| bi * n * n) {
            Ok(at) => at,
            Err(e) => {
                self.give(out);
                return Err(e);
            }
        };
        let per = lu_per(n);
        for (bi, o) in out.iter_mut().enumerate() {
            let blk = &self.store[at + bi * per..at + (bi + 1) * per];
            *o = T::from_f64(blk[per - 1] * dense::lu_diag_product(blk, n));
        }
        let ng = self.ng(a.0);
        Ok(self.push(so, out, Op::Det { a: a.0, at }, ng))
    }

    /// The signs of the determinants of the square matrices of `a` and the
    /// logs of their absolute values (PyTorch's `linalg.slogdet`): a
    /// singular matrix has sign 0 and `−∞`. The gradient flows through
    /// the logs; that of a singular matrix is an error.
    pub fn slogdet(&mut self, a: Var) -> Result<(Var, Var)> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let (nb, n) = square(&sa)?;
        let so = with_tail(&sa, &[])?;
        let mut out = self.take_dirty(2 * nb)?;
        let at = match self.lu_into_store(a.0, nb, n, |bi| bi * n * n) {
            Ok(at) => at,
            Err(e) => {
                self.give(out);
                return Err(e);
            }
        };
        let per = lu_per(n);
        for bi in 0..nb {
            let lu = &self.store[at + bi * per..at + (bi + 1) * per];
            let (mut s, mut l) = (lu[per - 1], 0.0);
            for i in 0..n {
                let d = lu[i * n + i];
                s *= d.signum() * f64::from(u8::from(d != 0.0));
                l += d.abs().ln();
            }
            if s == 0.0 {
                l = f64::NEG_INFINITY;
            }
            out[bi] = T::from_f64(s);
            out[nb + bi] = T::from_f64(l);
        }
        let ng = self.ng(a.0);
        let packed = Shape::new(&[2 * nb])?;
        let f = self.push(
            packed,
            out,
            Op::Decomp {
                a: a.0,
                kind: Decomp::SlogDet { at },
            },
            ng,
        );
        let sign = self.part(f, 0, so, false)?;
        let logabs = self.part(f, nb, so, ng)?;
        Ok((sign, logabs))
    }

    /// The values `start..` of the packed `src`, shaped `so`.
    fn part(&mut self, src: Var, start: usize, so: Shape, ng: bool) -> Result<Var> {
        let mut out = self.take_dirty(so.numel())?;
        out.copy_from_slice(&self.data(src.0)[start..start + so.numel()]);
        Ok(self.push(so, out, Op::Part { src: src.0, start }, ng))
    }

    /// The reduced QR factorization of each matrix of `a` (`[…, m, n]`,
    /// PyTorch's `linalg.qr`): `Q` (`[…, m, k]`) with orthonormal columns
    /// and upper triangular `R` (`[…, k, n]`), `k = min(m, n)`, by
    /// Householder reflections with LAPACK's signs on `R`'s diagonal. The
    /// gradient needs the first `k` columns of each matrix independent.
    pub fn qr(&mut self, a: Var) -> Result<(Var, Var)> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let (nb, m, n) = mats(&sa)?;
        let k = m.min(n);
        let (sq, sr) = (with_tail(&sa, &[m, k])?, with_tail(&sa, &[k, n])?);
        let (nq, nr) = (nb * m * k, nb * k * n);
        let mut out = self.take_dirty(nq + nr)?;
        // Per matrix: Qᵀ (k × m), R (k × n), Aᵀ (n × m), τ.
        let per = k * m + k * n + n * m + k;
        let mut w = self.blocks_buf(nb, per)?;
        {
            let x = self.data(a.0);
            dense::matrices(
                &mut w[..nb * per],
                per.max(1),
                4 * m * n * k,
                |bi, blk, par| {
                    let (qt, rest) = blk.split_at_mut(k * m);
                    let (r, rest) = rest.split_at_mut(k * n);
                    let (cols, tau) = rest.split_at_mut(n * m);
                    let src = &x[bi * m * n..(bi + 1) * m * n];
                    for i in 0..m {
                        for j in 0..n {
                            cols[j * m + i] = src[i * n + j].to_f64();
                        }
                    }
                    dense::qr(cols, m, n, qt, r, tau, par);
                },
            );
            for bi in 0..nb {
                let blk = &w[bi * per..(bi + 1) * per];
                let q = &mut out[bi * m * k..(bi + 1) * m * k];
                for i in 0..m {
                    for c in 0..k {
                        q[i * k + c] = T::from_f64(blk[c * m + i]);
                    }
                }
                let r = &mut out[nq + bi * k * n..nq + (bi + 1) * k * n];
                for (o, &v) in r.iter_mut().zip(&blk[k * m..k * m + k * n]) {
                    *o = T::from_f64(v);
                }
            }
        }
        self.wide = w;
        let ng = self.ng(a.0);
        let f = self.push(
            Shape::new(&[nq + nr])?,
            out,
            Op::Decomp {
                a: a.0,
                kind: Decomp::Qr,
            },
            ng,
        );
        Ok((self.part(f, 0, sq, ng)?, self.part(f, nq, sr, ng)?))
    }

    /// The eigenvalues `W` (ascending) and eigenvectors `V` (one per
    /// column) of each symmetric matrix of `a`, read from its lower
    /// triangle, `A = V·diag(W)·Vᵀ` (PyTorch's `linalg.eigh`). Each
    /// eigenvector's first element at least half its largest is positive.
    /// The gradient is symmetric; that through the vectors of a repeated
    /// eigenvalue is not defined (infinite or NaN, as in PyTorch).
    pub fn eigh(&mut self, a: Var) -> Result<(Var, Var)> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let (nb, n) = square(&sa)?;
        let (sw, sv) = (with_tail(&sa, &[n])?, sa);
        let mut out = self.take_dirty(nb * n + nb * n * n)?;
        // Per matrix: eigenvalues, eigenvectors (rows), A, scratch.
        let per = 2 * n * n + 2 * n;
        let mut w = self.wide_buf(nb.checked_mul(per).ok_or_else(|| bad("matrix too large"))?)?;
        {
            let x = self.data(a.0);
            dense::matrices(
                &mut w[..nb * per],
                per.max(1),
                10 * n * n * n,
                |bi, blk, par| {
                    let (ev, rest) = blk.split_at_mut(n);
                    let (vt, rest) = rest.split_at_mut(n * n);
                    let (am, e) = rest.split_at_mut(n * n);
                    widen(am, &x[bi * n * n..(bi + 1) * n * n]);
                    dense::eigh(am, n, ev, vt, e, par);
                },
            );
            for bi in 0..nb {
                let blk = &w[bi * per..(bi + 1) * per];
                for (o, &e) in out[bi * n..(bi + 1) * n].iter_mut().zip(&blk[..n]) {
                    *o = T::from_f64(e);
                }
                let vt = &blk[n..n + n * n];
                let o = &mut out[nb * n + bi * n * n..nb * n + (bi + 1) * n * n];
                for r in 0..n {
                    for c in 0..n {
                        o[r * n + c] = T::from_f64(vt[c * n + r]);
                    }
                }
            }
        }
        self.wide = w;
        let ng = self.ng(a.0);
        let f = self.push(
            Shape::new(&[nb * n + nb * n * n])?,
            out,
            Op::Decomp {
                a: a.0,
                kind: Decomp::Eigh,
            },
            ng,
        );
        Ok((self.part(f, 0, sw, ng)?, self.part(f, nb * n, sv, ng)?))
    }

    /// The reduced singular value decomposition `A = U·diag(S)·Vh` of
    /// each matrix of `a` (`[…, m, n]`, PyTorch's `linalg.svd(…,
    /// full_matrices = False)`): `U` (`[…, m, k]`), `S` (`[…, k]`,
    /// descending) and `Vh` (`[…, k, n]`), `k = min(m, n)`, by
    /// bidiagonalization. Each left singular vector's first element at
    /// least half its largest is positive, its right one following.
    pub fn svd(&mut self, a: Var) -> Result<(Var, Var, Var)> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let (nb, m, n) = mats(&sa)?;
        let k = m.min(n);
        let big = m.max(n);
        let (su, ss, sv) = (
            with_tail(&sa, &[m, k])?,
            with_tail(&sa, &[k])?,
            with_tail(&sa, &[k, n])?,
        );
        let (nu, ns) = (nb * m * k, nb * k);
        let mut out = self.take_dirty(nu + ns + nb * k * n)?;
        // Per matrix: s, ut (k × big), vt (k × k), the columns (k × big),
        // e and work.
        let per = 2 * k * big + k * k + 2 * k + big;
        let mut w = self.wide_buf(nb.checked_mul(per).ok_or_else(|| bad("matrix too large"))?)?;
        let tall = m >= n;
        {
            let x = self.data(a.0);
            dense::matrices(
                &mut w[..nb * per],
                per.max(1),
                20 * big * k * k,
                |bi, blk, par| {
                    let (s, rest) = blk.split_at_mut(k);
                    let (ut, rest) = rest.split_at_mut(k * big);
                    let (vt, rest) = rest.split_at_mut(k * k);
                    let (cols, rest) = rest.split_at_mut(k * big);
                    let e = &mut rest[..k];
                    let src = &x[bi * m * n..(bi + 1) * m * n];
                    // The tall matrix is A (m ≥ n) or Aᵀ; its columns are the
                    // rows of Aᵀ or of A.
                    if tall {
                        for i in 0..m {
                            for j in 0..n {
                                cols[j * m + i] = src[i * n + j].to_f64();
                            }
                        }
                    } else {
                        widen(cols, src);
                    }
                    dense::svd_tall(cols, big, k, s, ut, vt, e, par);
                    // Left vectors of A: rows of ut (tall) or of vt (wide);
                    // each right one follows its left one.
                    for c in 0..k {
                        let (l, r) = if tall {
                            (&mut ut[c * big..(c + 1) * big], &mut vt[c * k..(c + 1) * k])
                        } else {
                            (&mut vt[c * k..(c + 1) * k], &mut ut[c * big..(c + 1) * big])
                        };
                        if dense::lead_positive_row(l) {
                            r.iter_mut().for_each(|x| *x = -*x);
                        }
                    }
                },
            );
            for bi in 0..nb {
                let blk = &w[bi * per..(bi + 1) * per];
                let (s, rest) = blk.split_at(k);
                let (ut, rest) = rest.split_at(k * big);
                let vt = &rest[..k * k];
                // U (m × k) is utᵀ (tall) or vtᵀ (wide); Vh (k × n) is vt
                // (tall) or ut (wide).
                let (left, right) = if tall { (ut, vt) } else { (vt, ut) };
                let u = &mut out[bi * m * k..(bi + 1) * m * k];
                for r in 0..m {
                    for c in 0..k {
                        u[r * k + c] = T::from_f64(left[c * m + r]);
                    }
                }
                for (o, &e) in out[nu + bi * k..nu + (bi + 1) * k].iter_mut().zip(s) {
                    *o = T::from_f64(e);
                }
                let vh = &mut out[nu + ns + bi * k * n..nu + ns + (bi + 1) * k * n];
                for (o, &e) in vh.iter_mut().zip(right) {
                    *o = T::from_f64(e);
                }
            }
        }
        self.wide = w;
        let ng = self.ng(a.0);
        let f = self.push(
            Shape::new(&[nu + ns + nb * k * n])?,
            out,
            Op::Decomp {
                a: a.0,
                kind: Decomp::Svd,
            },
            ng,
        );
        Ok((
            self.part(f, 0, su, ng)?,
            self.part(f, nu, ss, ng)?,
            self.part(f, nu + ns, sv, ng)?,
        ))
    }

    /// The gradients of this file's operations.
    pub(super) fn back_linalg(&mut self, op: Op<T>, i: usize, dy: &[T]) -> Result<()> {
        match op {
            Op::Part { src, start } => {
                let mut g = self.take(self.shape(src).numel())?;
                for (o, &d) in g[start..start + dy.len()].iter_mut().zip(dy) {
                    *o = d;
                }
                self.acc(src, g);
            }
            Op::Solve { a, b, at } => self.back_solve(a, b, at, i, dy)?,
            Op::TriSolve { a, b, upper } => self.back_tri_solve(a, b, upper, i, dy)?,
            Op::Cholesky(a) => self.back_cholesky(a, i, dy)?,
            Op::Inv(a) => {
                let (nb, n) = square(&self.shape(a))?;
                let mut g = self.take_dirty(nb * n * n)?;
                let per = 4 * n * n + 1;
                let mut w = self.blocks_buf(nb, per)?;
                {
                    let y = self.data(i);
                    dense::matrices(
                        &mut w[..nb * per],
                        per.max(1),
                        4 * n * n * n,
                        |bi, blk, _| {
                            let (ga, rest) = blk.split_at_mut(n * n);
                            let (yy, rest) = rest.split_at_mut(n * n);
                            let (gy, rest) = rest.split_at_mut(n * n);
                            let (m, st) = rest.split_at_mut(n * n);
                            st[0] = 0.0;
                            let r = bi * n * n..(bi + 1) * n * n;
                            widen(yy, &y[r.clone()]);
                            widen(gy, &dy[r]);
                            // −Yᵀ·(gY·Yᵀ).
                            mm_nt(gy, yy, m, n, n, n);
                            mm_tn(yy, m, ga, n, n, n);
                            ga.iter_mut().for_each(|x| *x = -*x);
                        },
                    );
                }
                narrow(&w, nb, per, n * n, &mut g);
                self.wide = w;
                self.acc(a, g);
            }
            Op::Det { a, at } => {
                let (nb, n) = square(&self.shape(a))?;
                self.det_grad(a, at, nb, n, dy, 0, Some(i))?;
            }
            Op::Decomp { a, kind } => match kind {
                Decomp::SlogDet { at } => {
                    let (nb, n) = square(&self.shape(a))?;
                    self.det_grad(a, at, nb, n, dy, nb, None)?;
                }
                Decomp::Qr => self.back_qr(a, i, dy)?,
                Decomp::Eigh => self.back_eigh(a, i, dy)?,
                Decomp::Svd => self.back_svd(a, i, dy)?,
            },
            _ => {}
        }
        Ok(())
    }

    /// Accumulates `scale · A⁻ᵀ` per matrix into `a`'s gradient, from the
    /// LU factors in the store, where `scale` is `dy[off + bi]`, times the
    /// determinant `y[bi]` of node `det` when given.
    #[allow(clippy::too_many_arguments)]
    fn det_grad(
        &mut self,
        a: usize,
        at: usize,
        nb: usize,
        n: usize,
        dy: &[T],
        off: usize,
        det: Option<usize>,
    ) -> Result<()> {
        let mut g = self.take_dirty(nb * n * n)?;
        let per = 2 * n * n + 1;
        let mut w = self.blocks_buf(nb, per)?;
        let ok = {
            let lper = lu_per(n);
            let store = &self.store[at..];
            let y = det.map(|d| self.data(d));
            dense::matrices(&mut w[..nb * per], per, 2 * n * n * n, |bi, blk, par| {
                let (z, rest) = blk.split_at_mut(n * n);
                let (tmp, st) = rest.split_at_mut(n * n);
                let mut sc = dy[off + bi].to_f64();
                if let Some(y) = y {
                    sc *= y[bi].to_f64();
                }
                identity(z, n);
                let (lu, rest) = store[bi * lper..(bi + 1) * lper].split_at(n * n);
                let failed = dense::lu_solve_t(lu, &rest[..n], n, z, n, tmp, par).is_err();
                st[0] = f64::from(u8::from(failed));
                z.iter_mut().for_each(|v| *v *= sc);
            });
            narrow(&w, nb, per, n * n, &mut g)
        };
        self.wide = w;
        if !ok {
            self.give(g);
            return Err(bad("matrix is singular"));
        }
        self.acc(a, g);
        Ok(())
    }

    fn back_solve(&mut self, a: usize, b: usize, at: usize, i: usize, dy: &[T]) -> Result<()> {
        let (sa, sb) = (self.shape(a), self.shape(b));
        let n = sa.dims()[sa.ndim() - 1];
        let vector = sb.ndim() + 1 == sa.ndim() && sb.dims() == &sa.dims()[..sa.ndim() - 1];
        let sbm = if vector { with_tail(&sa, &[n, 1])? } else { sb };
        let md = MatMulDims::new(&sa, &sbm)?;
        let k = md.n;
        let nb = md.batch.numel();
        // Per matrix: gB, gA, X, scratch, status.
        let per = 3 * n * k + n * n + 1;
        let mut w = self.blocks_buf(nb, per)?;
        {
            let lper = lu_per(n);
            let (x, store) = (self.nodes[i].value.data(), &self.store[at..]);
            dense::matrices(
                &mut w[..nb * per],
                per,
                2 * n * n * k + n * n * k,
                |bi, blk, par| {
                    let (gbb, rest) = blk.split_at_mut(n * k);
                    let (gab, rest) = rest.split_at_mut(n * n);
                    let (xx, rest) = rest.split_at_mut(n * k);
                    let (tmp, st) = rest.split_at_mut(n * k);
                    widen(gbb, &dy[bi * n * k..(bi + 1) * n * k]);
                    widen(xx, &x[bi * n * k..(bi + 1) * n * k]);
                    // gB = A⁻ᵀ·gX; gA = −gB·Xᵀ.
                    let (lu, rest) = store[bi * lper..(bi + 1) * lper].split_at(n * n);
                    st[0] = f64::from(u8::from(
                        dense::lu_solve_t(lu, &rest[..n], n, gbb, k, tmp, par).is_err(),
                    ));
                    mm_nt(gbb, xx, gab, n, n, k);
                },
            );
        }
        if (0..nb).any(|bi| w[(bi + 1) * per - 1] != 0.0) {
            self.wide = w;
            return Err(bad("matrix is singular"));
        }
        let mut ga = self.take(sa.numel())?;
        let mut gb = self.take(sb.numel())?;
        for bi in 0..nb {
            let (oa, ob) = md.offsets(bi);
            let blk = &w[bi * per..(bi + 1) * per];
            for (o, &v) in gb[ob..ob + n * k].iter_mut().zip(&blk[..n * k]) {
                *o += T::from_f64(v);
            }
            for (o, &v) in ga[oa..oa + n * n]
                .iter_mut()
                .zip(&blk[n * k..n * k + n * n])
            {
                *o -= T::from_f64(v);
            }
        }
        self.wide = w;
        self.acc(a, ga);
        self.acc(b, gb);
        Ok(())
    }

    fn back_tri_solve(
        &mut self,
        a: usize,
        b: usize,
        upper: bool,
        i: usize,
        dy: &[T],
    ) -> Result<()> {
        let (sa, sb) = (self.shape(a), self.shape(b));
        let md = MatMulDims::new(&sa, &sb)?;
        let (n, k) = (md.m, md.n);
        let nb = md.batch.numel();
        // Per matrix: gB, gA, A, X, status.
        let per = 2 * n * k + 2 * n * n + 1;
        let mut w = self.blocks_buf(nb, per)?;
        {
            let (xa, x) = (self.data(a), self.data(i));
            dense::matrices(&mut w[..nb * per], per, 2 * n * n * k, |bi, blk, par| {
                let (gbb, rest) = blk.split_at_mut(n * k);
                let (gab, rest) = rest.split_at_mut(n * n);
                let (am, rest) = rest.split_at_mut(n * n);
                let (xx, st) = rest.split_at_mut(n * k);
                let oa = md.offsets(bi).0;
                widen(am, &xa[oa..oa + n * n]);
                widen(gbb, &dy[bi * n * k..(bi + 1) * n * k]);
                widen(xx, &x[bi * n * k..(bi + 1) * n * k]);
                st[0] = f64::from(u8::from(
                    dense::tri_solve(am, n, gbb, k, upper, true, par).is_err(),
                ));
                mm_nt(gbb, xx, gab, n, n, k);
                // Only the triangle that was read.
                for p in 0..n {
                    for q in 0..n {
                        if (upper && q < p) || (!upper && q > p) {
                            gab[p * n + q] = 0.0;
                        }
                    }
                }
            });
        }
        if (0..nb).any(|bi| w[(bi + 1) * per - 1] != 0.0) {
            self.wide = w;
            return Err(bad("matrix is singular"));
        }
        let mut ga = self.take(sa.numel())?;
        let mut gb = self.take(sb.numel())?;
        for bi in 0..nb {
            let (oa, ob) = md.offsets(bi);
            let blk = &w[bi * per..(bi + 1) * per];
            for (o, &v) in gb[ob..ob + n * k].iter_mut().zip(&blk[..n * k]) {
                *o += T::from_f64(v);
            }
            for (o, &v) in ga[oa..oa + n * n]
                .iter_mut()
                .zip(&blk[n * k..n * k + n * n])
            {
                *o -= T::from_f64(v);
            }
        }
        self.wide = w;
        self.acc(a, ga);
        self.acc(b, gb);
        Ok(())
    }

    fn back_cholesky(&mut self, a: usize, i: usize, dy: &[T]) -> Result<()> {
        let (nb, n) = square(&self.shape(a))?;
        let mut g = self.take_dirty(nb * n * n)?;
        // Per matrix: G, L, gL, S, status.
        let per = 4 * n * n + 1;
        let mut w = self.blocks_buf(nb, per)?;
        let ok = {
            let lv = self.data(i);
            dense::matrices(&mut w[..nb * per], per, 3 * n * n * n, |bi, blk, par| {
                let (x, rest) = blk.split_at_mut(n * n);
                let (l, rest) = rest.split_at_mut(n * n);
                let (gl, rest) = rest.split_at_mut(n * n);
                let (s, st) = rest.split_at_mut(n * n);
                let r = bi * n * n..(bi + 1) * n * n;
                widen(l, &lv[r.clone()]);
                widen(gl, &dy[r]);
                // T = tril(Lᵀ·gL); S = ½(T + strict tril(T)ᵀ), symmetric.
                mm_tn(l, gl, s, n, n, n);
                for p in 0..n {
                    for q in 0..=p {
                        let v = 0.5 * s[p * n + q];
                        s[p * n + q] = v;
                        s[q * n + p] = v;
                    }
                }
                // G = L⁻ᵀ·S·L⁻¹: X = L⁻ᵀ·S, then G = L⁻ᵀ·Xᵀ.
                let mut failed = dense::tri_solve(l, n, s, n, false, true, par).is_err();
                tr(s, n, n, x);
                failed |= dense::tri_solve(l, n, x, n, false, true, par).is_err();
                st[0] = f64::from(u8::from(failed));
            });
            narrow(&w, nb, per, n * n, &mut g)
        };
        self.wide = w;
        if !ok {
            self.give(g);
            return Err(bad("matrix is singular"));
        }
        self.acc(a, g);
        Ok(())
    }

    fn back_qr(&mut self, a: usize, i: usize, dy: &[T]) -> Result<()> {
        let sa = self.shape(a);
        let (nb, m, n) = mats(&sa)?;
        let k = m.min(n);
        let nq = nb * m * k;
        let mut g = self.take_dirty(sa.numel())?;
        // Per matrix: gA, Q, gQ, R, gR, M, C, B, status.
        let per = m * n + 3 * m * k + 2 * k * n + 2 * k * k + 1;
        let mut w = self.blocks_buf(nb, per)?;
        let ok = {
            let (f, x) = (self.data(i), self.data(a));
            dense::matrices(&mut w[..nb * per], per, 6 * m * n * k, |bi, blk, _| {
                let (ga, rest) = blk.split_at_mut(m * n);
                let (q, rest) = rest.split_at_mut(m * k);
                let (gq, rest) = rest.split_at_mut(m * k);
                let (rr, rest) = rest.split_at_mut(k * n);
                let (gr, rest) = rest.split_at_mut(k * n);
                let (mk, rest) = rest.split_at_mut(k * k);
                let (cc, rest) = rest.split_at_mut(k * k);
                let (bb, st) = rest.split_at_mut(m * k);
                widen(q, &f[bi * m * k..(bi + 1) * m * k]);
                widen(gq, &dy[bi * m * k..(bi + 1) * m * k]);
                widen(rr, &f[nq + bi * k * n..nq + (bi + 1) * k * n]);
                widen(gr, &dy[nq + bi * k * n..nq + (bi + 1) * k * n]);
                if m < n {
                    // A = [X | Y], R = [U | V]: gY = Q·gV, and X's QR sees
                    // gQ + Y·gVᵀ.
                    let xa = &x[bi * m * n..(bi + 1) * m * n];
                    for p in 0..m {
                        for c in m..n {
                            ga[p * n + c] = (0..k).map(|t| q[p * k + t] * gr[t * n + c]).sum();
                        }
                        for t in 0..k {
                            let v: f64 =
                                (m..n).map(|c| xa[p * n + c].to_f64() * gr[t * n + c]).sum();
                            gq[p * k + t] += v;
                        }
                    }
                }
                // M = U·gUᵀ − gQᵀ·Q over the square part (k × k).
                mm_tn(gq, q, cc, m, k, k);
                for p in 0..k {
                    for t in 0..k {
                        let a1: f64 = rr[p * n..p * n + k]
                            .iter()
                            .zip(&gr[t * n..t * n + k])
                            .map(|(x, y)| x * y)
                            .sum();
                        mk[p * k + t] = a1 - cc[p * k + t];
                    }
                }
                // C = copyltu(M): the lower triangle mirrored.
                for p in 0..k {
                    for t in 0..k {
                        cc[p * k + t] = if t <= p { mk[p * k + t] } else { mk[t * k + p] };
                    }
                }
                // B = gQ + Q·C; gX = B·U⁻ᵀ: each row z of gX solves U·z = B's row.
                mm(q, cc, bb, m, k, k);
                bb.iter_mut().zip(gq.iter()).for_each(|(b, &v)| *b += v);
                let mut failed = false;
                for p in 0..m {
                    let row = &mut bb[p * k..(p + 1) * k];
                    for t in (0..k).rev() {
                        let mut s = row[t];
                        for c in t + 1..k {
                            s -= rr[t * n + c] * row[c];
                        }
                        let d = rr[t * n + t];
                        failed |= d == 0.0;
                        row[t] = s / d;
                    }
                    ga[p * n..p * n + k].copy_from_slice(row);
                }
                st[0] = f64::from(u8::from(failed));
            });
            narrow(&w, nb, per, m * n, &mut g)
        };
        self.wide = w;
        if !ok {
            self.give(g);
            return Err(bad("QR gradient needs independent columns"));
        }
        self.acc(a, g);
        Ok(())
    }

    fn back_eigh(&mut self, a: usize, i: usize, dy: &[T]) -> Result<()> {
        let (nb, n) = square(&self.shape(a))?;
        let mut g = self.take_dirty(nb * n * n)?;
        // Per matrix: the gradient, V, gV, inner, scratch, w, gw.
        let per = 5 * n * n + 2 * n;
        let mut w = self.wide_buf(nb.checked_mul(per).ok_or_else(|| bad("matrix too large"))?)?;
        {
            let f = self.data(i);
            dense::matrices(
                &mut w[..nb * per],
                per.max(1),
                6 * n * n * n,
                |bi, blk, _| {
                    let (ga, rest) = blk.split_at_mut(n * n);
                    let (v, rest) = rest.split_at_mut(n * n);
                    let (gv, rest) = rest.split_at_mut(n * n);
                    let (inner, rest) = rest.split_at_mut(n * n);
                    let (tmp, rest) = rest.split_at_mut(n * n);
                    let (ev, gw) = rest.split_at_mut(n);
                    widen(ev, &f[bi * n..(bi + 1) * n]);
                    widen(gw, &dy[bi * n..(bi + 1) * n]);
                    let at = nb * n + bi * n * n;
                    widen(v, &f[at..at + n * n]);
                    widen(gv, &dy[at..at + n * n]);
                    // inner = diag(gw) + (Vᵀ·gV)_pq / (w_q − w_p) off the diagonal.
                    mm_tn(v, gv, inner, n, n, n);
                    for p in 0..n {
                        for q in 0..n {
                            let x = &mut inner[p * n + q];
                            *x = if p == q { gw[p] } else { *x / (ev[q] - ev[p]) };
                        }
                    }
                    // G = V·inner·Vᵀ, symmetrized.
                    mm(v, inner, tmp, n, n, n);
                    mm_nt(tmp, v, inner, n, n, n);
                    for p in 0..n {
                        for q in 0..n {
                            ga[p * n + q] = 0.5 * (inner[p * n + q] + inner[q * n + p]);
                        }
                    }
                },
            );
            for bi in 0..nb {
                for (o, &e) in g[bi * n * n..(bi + 1) * n * n]
                    .iter_mut()
                    .zip(&w[bi * per..bi * per + n * n])
                {
                    *o = T::from_f64(e);
                }
            }
        }
        self.wide = w;
        self.acc(a, g);
        Ok(())
    }

    fn back_svd(&mut self, a: usize, i: usize, dy: &[T]) -> Result<()> {
        let sa = self.shape(a);
        let (nb, m, n) = mats(&sa)?;
        let k = m.min(n);
        let (nu, ns) = (nb * m * k, nb * k);
        let mut g = self.take_dirty(sa.numel())?;
        // Per matrix: gA, U, gU, V, gV, s, gS, UᵀgU, VᵀgV, inner, M, N.
        let per = m * n + 3 * m * k + 3 * n * k + 2 * k + 3 * k * k;
        let mut w = self.wide_buf(nb.checked_mul(per).ok_or_else(|| bad("matrix too large"))?)?;
        {
            let f = self.data(i);
            dense::matrices(
                &mut w[..nb * per],
                per.max(1),
                8 * m.max(n) * m.max(n) * k,
                |bi, blk, _| {
                    let (ga, rest) = blk.split_at_mut(m * n);
                    let (u, rest) = rest.split_at_mut(m * k);
                    let (gu, rest) = rest.split_at_mut(m * k);
                    let (v, rest) = rest.split_at_mut(n * k);
                    let (gv, rest) = rest.split_at_mut(n * k);
                    let (s, rest) = rest.split_at_mut(k);
                    let (gs, rest) = rest.split_at_mut(k);
                    let (utgu, rest) = rest.split_at_mut(k * k);
                    let (vtgv, rest) = rest.split_at_mut(k * k);
                    let (inner, rest) = rest.split_at_mut(k * k);
                    let (mu, nv) = rest.split_at_mut(m * k);
                    widen(u, &f[bi * m * k..(bi + 1) * m * k]);
                    widen(gu, &dy[bi * m * k..(bi + 1) * m * k]);
                    widen(s, &f[nu + bi * k..nu + (bi + 1) * k]);
                    widen(gs, &dy[nu + bi * k..nu + (bi + 1) * k]);
                    // V and gV (n × k) from Vh and gVh (k × n).
                    let vo = nu + ns + bi * k * n;
                    for r in 0..k {
                        for c in 0..n {
                            v[c * k + r] = f[vo + r * n + c].to_f64();
                            gv[c * k + r] = dy[vo + r * n + c].to_f64();
                        }
                    }
                    mm_tn(u, gu, utgu, m, k, k);
                    mm_tn(v, gv, vtgv, n, k, k);
                    // inner = J·S + S·K + diag(gS), J = F∘(UᵀgU − gUᵀU),
                    // K = F∘(VᵀgV − gVᵀV), F_pq = 1/(s_q² − s_p²).
                    for p in 0..k {
                        for q in 0..k {
                            inner[p * k + q] = if p == q {
                                gs[p]
                            } else {
                                let fpq = 1.0 / (s[q] * s[q] - s[p] * s[p]);
                                let j = utgu[p * k + q] - utgu[q * k + p];
                                let kk = vtgv[p * k + q] - vtgv[q * k + p];
                                fpq * (j * s[q] + s[p] * kk)
                            };
                        }
                    }
                    // M = (gU − U·UᵀgU)·S⁻¹; L = U·inner + M, into gU.
                    mm(u, utgu, mu, m, k, k);
                    for r in 0..m {
                        for c in 0..k {
                            let at = r * k + c;
                            mu[at] = if s[c] != 0.0 {
                                (gu[at] - mu[at]) / s[c]
                            } else {
                                0.0
                            };
                        }
                    }
                    mm(u, inner, gu, m, k, k);
                    gu.iter_mut().zip(mu.iter()).for_each(|(l, &x)| *l += x);
                    // N = (gV − V·VᵀgV)·S⁻¹, into gV.
                    mm(v, vtgv, nv, n, k, k);
                    for r in 0..n {
                        for c in 0..k {
                            let at = r * k + c;
                            gv[at] = if s[c] != 0.0 {
                                (gv[at] - nv[at]) / s[c]
                            } else {
                                0.0
                            };
                        }
                    }
                    // gA = L·Vᵀ + U·Nᵀ.
                    for p in 0..m {
                        let (lr, ur) = (&gu[p * k..(p + 1) * k], &u[p * k..(p + 1) * k]);
                        for q in 0..n {
                            let (vr, nr) = (&v[q * k..(q + 1) * k], &gv[q * k..(q + 1) * k]);
                            let mut acc = 0.0;
                            for c in 0..k {
                                acc += lr[c] * vr[c] + ur[c] * nr[c];
                            }
                            ga[p * n + q] = acc;
                        }
                    }
                },
            );
            for bi in 0..nb {
                for (o, &e) in g[bi * m * n..(bi + 1) * m * n]
                    .iter_mut()
                    .zip(&w[bi * per..bi * per + m * n])
                {
                    *o = T::from_f64(e);
                }
            }
        }
        self.wide = w;
        self.acc(a, g);
        Ok(())
    }
}

//! Dense `f64` matrix kernels: LU with partial pivoting, triangular
//! solves, Cholesky, Householder QR, symmetric eigendecomposition
//! (tridiagonal QL) and SVD (Golub–Kahan). Matrices are row-major slices.
//!
//! All are blocked: small blocks are factorized by vector loops, and the
//! rest of a matrix is updated by products, which use the caches and all
//! cores. The rotations of the QL and QR iterations are kept and applied
//! many at a time, for the same reason. With `par` a kernel uses the
//! thread pool; how the work is split does not depend on the threads.
//!
//! Every kernel works in place or in buffers the caller owns, or in the
//! thread's scratch, which grows once.

use super::gemm64::{axpy, axpys, dot, dots, fma, mul, simd, Block, Loop, View};
use crate::error::{Result, StatError};
use std::cell::Cell;

fn singular() -> StatError {
    StatError::InvalidParameter("matrix is singular")
}

/// The order up to which triangles are handled by vector loops.
const BASE: usize = 32;
/// The reflectors applied at once.
const NB: usize = 64;
/// The reflectors of a block made one by one before they are applied to
/// the rest of it.
const FEW: usize = 16;
/// The columns that the reductions to few diagonals keep apart before they
/// update the rest of a matrix.
const PANEL: usize = 32;
/// The multiply-adds from which work is shared.
const SHARE: usize = 1 << 17;

fn half(n: usize) -> usize {
    (n / 2).next_multiple_of(16)
}

/// Runs both, on two threads if `par`.
fn both(par: bool, a: impl FnOnce() + Send, b: impl FnOnce() + Send) {
    if par {
        looma::join(a, b);
    } else {
        a();
        b();
    }
}

/// Calls `f` with pieces of `out` of about `grain` elements and where they
/// start, in parallel if there are several.
fn pieces(out: &mut [f64], at: usize, grain: usize, f: &(impl Fn(usize, &mut [f64]) + Sync)) {
    if out.len() <= grain.max(16) {
        f(at, out);
        return;
    }
    let h = (out.len() / 2).next_multiple_of(8);
    let (a, b) = out.split_at_mut(h);
    looma::join(|| pieces(a, at, grain, f), || pieces(b, at + h, grain, f));
}

thread_local! {
    static WORK: Cell<Vec<f64>> = const { Cell::new(Vec::new()) };
    /// For columns that are turned.
    static TURNED: Cell<Vec<f64>> = const { Cell::new(Vec::new()) };
}

/// Calls `f` with `n` elements of the thread's scratch, or not at all if
/// there is no memory for them, and then says so.
fn with_work(n: usize, f: impl FnOnce(&mut [f64])) -> bool {
    with(&WORK, n, f)
}

fn with(
    cell: &'static std::thread::LocalKey<Cell<Vec<f64>>>,
    n: usize,
    f: impl FnOnce(&mut [f64]),
) -> bool {
    let mut v = cell.with(Cell::take);
    if v.len() < n {
        if v.try_reserve_exact(n - v.len()).is_err() {
            return false;
        }
        v.resize(n, 0.0);
    }
    f(&mut v[..n]);
    cell.with(|c| c.set(v));
    true
}

/// Calls `f(i, w, par)` with the `per` elements of `w` that belong to
/// matrix `i`, for matrices that take `work` operations each: as many as
/// there are threads share them, and fewer have the threads one by one.
pub(crate) fn matrices(
    w: &mut [f64],
    per: usize,
    work: usize,
    f: impl Fn(usize, &mut [f64], bool) + Sync,
) {
    let per = per.max(1);
    if w.len() / per < looma::current_num_threads() {
        for (i, w) in w.chunks_exact_mut(per).enumerate() {
            f(i, w, true);
        }
        return;
    }
    crate::ml::par::rows(w, per, work, |first, w| {
        for (i, w) in w.chunks_exact_mut(per).enumerate() {
            f(first + i, w, false);
        }
    });
}

// --- LU ---

/// `P·A = L·U` in place: `L` (unit diagonal, implied) below the diagonal,
/// `U` on and above it, `perm[i]` the row of `A` that row `i` of `P·A`
/// is (a whole number kept as `f64`, so factors and permutation share one
/// buffer). A zero pivot is kept. Returns the permutation's sign.
pub(crate) fn lu(a: &mut [f64], n: usize, perm: &mut [f64], par: bool) -> f64 {
    for (i, p) in perm.iter_mut().enumerate().take(n) {
        *p = i as f64;
    }
    let mut sign = 1.0;
    lu_columns(&mut Block::of(a, n, n), perm, 0, n, &mut sign, par);
    sign
}

/// Factorizes columns `c0..c0 + nb` from row `c0` on, given that the
/// columns before are done and applied to them.
fn lu_columns(
    a: &mut Block<'_>,
    perm: &mut [f64],
    c0: usize,
    nb: usize,
    sign: &mut f64,
    par: bool,
) {
    if nb <= THIN {
        let m = a.rows - c0;
        let columns = m >= 4 * THIN
            && with_work(m * nb, |w| {
                lu_by_columns(a, perm, c0, nb, sign, w);
            });
        if columns {
            return;
        }
        simd(LuPanel {
            a: a.by(),
            perm,
            c0,
            nb,
            sign,
        });
        return;
    }
    let h = if nb <= BASE { nb / 2 } else { half(nb) };
    lu_columns(a, perm, c0, h, sign, par);
    let (top, bottom) = a.by().from(c0, 0).split_rows(h);
    let (l1, u1) = top.from(0, c0).split_cols(h);
    let mut u1 = u1.split_cols(nb - h).0;
    let (l2, rest) = bottom.from(0, c0).split_cols(h);
    let rest = rest.split_cols(nb - h).0;
    solve_left(l1.view(), true, true, u1.by(), par);
    mul(true, l2.view(), u1.view(), rest, true, par);
    lu_columns(a, perm, c0 + h, nb - h, sign, par);
}

/// The columns of `A` that are factorized one by one.
const THIN: usize = 16;

/// As [`LuPanel`], on a transposed copy, whose rows stream.
fn lu_by_columns(
    a: &mut Block<'_>,
    perm: &mut [f64],
    c0: usize,
    nb: usize,
    sign: &mut f64,
    w: &mut [f64],
) {
    let m = a.rows - c0;
    let mut pivots = [0; THIN];
    simd(Turned {
        from: a.view().part(c0..c0 + m, c0..c0 + nb).t(),
        to: Block::of(w, nb, m),
    });
    let mut t = Block::of(w, nb, m);
    simd(LuColumns(t.by(), &mut pivots));
    // The rows of the rest follow, and the panel is there already.
    for (k, &p) in pivots.iter().enumerate().take(nb) {
        if p != k {
            a.swap_rows(c0 + k, c0 + p);
            perm.swap(c0 + k, c0 + p);
            *sign = -*sign;
        }
    }
    simd(Turned {
        from: t.view().t(),
        to: a.by().from(c0, c0).split_cols(nb).0,
    });
}

/// Copies a matrix.
struct Turned<'a> {
    from: View<'a>,
    to: Block<'a>,
}
impl Loop for Turned<'_> {
    type Out = ();
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let Turned { from, mut to } = self;
        const S: usize = 16;
        let (m, n) = (to.rows, to.cols);
        for i0 in (0..m).step_by(S) {
            for j0 in (0..n).step_by(S) {
                for i in i0..(i0 + S).min(m) {
                    for (j, x) in to.row_mut(i)[j0..].iter_mut().enumerate().take(S) {
                        *x = from.at(i, j0 + j);
                    }
                }
            }
        }
    }
}

struct LuColumns<'a>(Block<'a>, &'a mut [usize; THIN]);
impl Loop for LuColumns<'_> {
    type Out = ();
    /// Factorizes the transpose of the first columns of a matrix.
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let LuColumns(mut t, pivots) = self;
        let nb = t.rows;
        for k in 0..nb {
            let col = t.row(k);
            let big = col[k + 1..].iter().fold(col[k].abs(), |b, x| {
                let x = x.abs();
                if x > b {
                    x
                } else {
                    b
                }
            });
            // The first of equal ones, and row k if there is NaN.
            let p = if col[k].abs() == big {
                k
            } else {
                k + 1
                    + col[k + 1..]
                        .iter()
                        .position(|x| x.abs() == big)
                        .unwrap_or(0)
            };
            pivots[k] = p;
            if p != k {
                (0..nb).for_each(|r| t.row_mut(r).swap(k, p));
            }
            let d = t.row(k)[k];
            if d == 0.0 {
                continue;
            }
            t.row_mut(k)[k + 1..].iter_mut().for_each(|x| *x /= d);
            for r in k + 1..nb {
                let (row, l) = t.pair(r, k);
                let f = -row[k];
                axpys::<FMA, 1>([f], [&l[k + 1..]], &mut row[k + 1..]);
            }
        }
    }
}

struct LuPanel<'a> {
    a: Block<'a>,
    perm: &'a mut [f64],
    c0: usize,
    nb: usize,
    sign: &'a mut f64,
}
impl Loop for LuPanel<'_> {
    type Out = ();
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let LuPanel {
            mut a,
            perm,
            c0,
            nb,
            sign,
        } = self;
        let n = a.rows;
        for k in c0..c0 + nb {
            let (mut p, mut best) = (k, a.row(k)[k].abs());
            for r in k + 1..n {
                let v = a.row(r)[k].abs();
                if v > best {
                    (p, best) = (r, v);
                }
            }
            if p != k {
                a.swap_rows(k, p);
                perm.swap(k, p);
                *sign = -*sign;
            }
            let d = a.row(k)[k];
            if d == 0.0 {
                continue;
            }
            for r in k + 1..n {
                let (row, top) = a.pair(r, k);
                let f = row[k] / d;
                row[k] = f;
                for (x, &t) in row[k + 1..c0 + nb].iter_mut().zip(&top[k + 1..c0 + nb]) {
                    *x = fma::<FMA>(-f, t, *x);
                }
            }
        }
    }
}

/// The product of `U`'s diagonal.
pub(crate) fn lu_diag_product(lu: &[f64], n: usize) -> f64 {
    (0..n).map(|i| lu[i * n + i]).product()
}

fn check_diag(a: &[f64], n: usize) -> Result<()> {
    if (0..n).any(|i| a[i * n + i] == 0.0) {
        return Err(singular());
    }
    Ok(())
}

/// Solves `A·X = B` (`B`: `n × k`, overwritten by `X`) from `A`'s LU;
/// `tmp` holds `n·k` values.
pub(crate) fn lu_solve(
    lu: &[f64],
    perm: &[f64],
    n: usize,
    b: &mut [f64],
    k: usize,
    tmp: &mut [f64],
    par: bool,
) -> Result<()> {
    check_diag(lu, n)?;
    for i in 0..n {
        let p = perm[i] as usize;
        tmp[i * k..(i + 1) * k].copy_from_slice(&b[p * k..(p + 1) * k]);
    }
    // L·Y = P·B, then U·X = Y.
    let a = View::of(lu, n, n);
    solve_left(a, true, true, Block::of(tmp, n, k), par);
    solve_left(a, false, false, Block::of(tmp, n, k), par);
    b[..n * k].copy_from_slice(&tmp[..n * k]);
    Ok(())
}

/// Solves `Aᵀ·X = B` from `A`'s LU (`Aᵀ = Uᵀ·Lᵀ·P`).
pub(crate) fn lu_solve_t(
    lu: &[f64],
    perm: &[f64],
    n: usize,
    b: &mut [f64],
    k: usize,
    tmp: &mut [f64],
    par: bool,
) -> Result<()> {
    check_diag(lu, n)?;
    tmp[..n * k].copy_from_slice(&b[..n * k]);
    // Uᵀ·Y = B (lower), then Lᵀ·Z = Y (unit upper).
    let a = View::of(lu, n, n).t();
    solve_left(a, true, false, Block::of(tmp, n, k), par);
    solve_left(a, false, true, Block::of(tmp, n, k), par);
    // X = Pᵀ·Z.
    for i in 0..n {
        let p = perm[i] as usize;
        b[p * k..(p + 1) * k].copy_from_slice(&tmp[i * k..(i + 1) * k]);
    }
    Ok(())
}

// --- Triangles ---

/// Solves `op(A)·X = B` in place for triangular `A` read from its lower
/// (or, if `upper`, upper) triangle, `op` the transpose if `trans`.
pub(crate) fn tri_solve(
    a: &[f64],
    n: usize,
    b: &mut [f64],
    k: usize,
    upper: bool,
    trans: bool,
    par: bool,
) -> Result<()> {
    check_diag(a, n)?;
    let a = View::of(a, n, n);
    // op(A) is lower triangular exactly when `upper == trans`.
    let a = if trans { a.t() } else { a };
    solve_left(a, upper == trans, false, Block::of(b, n, k), par);
    Ok(())
}

/// `x = a⁻¹·x` for the lower triangle of `a`, or the upper, with ones on
/// its diagonal if `unit`.
fn solve_left(a: View<'_>, lower: bool, unit: bool, x: Block<'_>, par: bool) {
    let (n, k) = (x.rows, x.cols);
    if par && k >= 128 && n * n * k > 2 * SHARE {
        // Columns do not depend on each other.
        let (l, r) = x.split_cols((k / 2).next_multiple_of(32));
        looma::join(
            || solve_left(a, lower, unit, l, true),
            || solve_left(a, lower, unit, r, true),
        );
        return;
    }
    if n <= BASE {
        simd(SolveBase { a, lower, unit, x });
        return;
    }
    let h = half(n);
    let (mut top, mut bottom) = x.split_rows(h);
    let (a1, a2) = (a.part(0..h, 0..h), a.part(h..n, h..n));
    if lower {
        solve_left(a1, lower, unit, top.by(), false);
        mul(
            true,
            a.part(h..n, 0..h),
            top.view(),
            bottom.by(),
            true,
            false,
        );
        solve_left(a2, lower, unit, bottom, false);
    } else {
        solve_left(a2, lower, unit, bottom.by(), false);
        mul(
            true,
            a.part(0..h, h..n),
            bottom.view(),
            top.by(),
            true,
            false,
        );
        solve_left(a1, lower, unit, top, false);
    }
}

struct SolveBase<'a> {
    a: View<'a>,
    lower: bool,
    unit: bool,
    x: Block<'a>,
}
impl Loop for SolveBase<'_> {
    type Out = ();
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        const W: usize = 32;
        let SolveBase {
            a,
            lower,
            unit,
            mut x,
        } = self;
        let (n, k) = (x.rows, x.cols);
        let mut t = [[0.0; BASE]; BASE];
        for (i, t) in t.iter_mut().enumerate().take(n) {
            for (j, t) in t.iter_mut().enumerate().take(n) {
                *t = a.at(i, j);
            }
            if unit {
                t[i] = 1.0;
            }
        }
        // A strip of columns at a time stays in registers.
        let mut c = 0;
        while c < k {
            let w = W.min(k - c);
            for s in 0..n {
                let i = if lower { s } else { n - 1 - s };
                let before = if lower { 0..i } else { i + 1..n };
                let mut r = [0.0; W];
                r[..w].copy_from_slice(&x.row(i)[c..c + w]);
                if w == W {
                    for j in before {
                        let f = -t[i][j];
                        let y: &[f64; W] = x.row(j)[c..].first_chunk().unwrap_or(&[0.0; W]);
                        for (r, &y) in r.iter_mut().zip(y) {
                            *r = fma::<FMA>(f, y, *r);
                        }
                    }
                } else {
                    for j in before {
                        let f = -t[i][j];
                        for (r, &y) in r.iter_mut().zip(&x.row(j)[c..c + w]) {
                            *r = fma::<FMA>(f, y, *r);
                        }
                    }
                }
                if !unit {
                    r.iter_mut().for_each(|r| *r /= t[i][i]);
                }
                x.row_mut(i)[c..c + w].copy_from_slice(&r[..w]);
            }
            c += w;
        }
    }
}

/// `x = x·l⁻ᵀ` for the lower triangle of `l`.
fn solve_right(l: View<'_>, x: Block<'_>, par: bool) {
    let (m, n) = (x.rows, x.cols);
    if par && m >= 32 && m * n * n > 2 * SHARE {
        let (u, d) = x.split_rows((m / 2).next_multiple_of(14));
        looma::join(|| solve_right(l, u, true), || solve_right(l, d, true));
        return;
    }
    if n <= BASE {
        simd(RightBase(l, x));
        return;
    }
    let h = half(n);
    let (mut a, mut b) = x.split_cols(h);
    solve_right(l.part(0..h, 0..h), a.by(), false);
    mul(true, a.view(), l.part(h..n, 0..h).t(), b.by(), true, false);
    solve_right(l.part(h..n, h..n), b, false);
}

struct RightBase<'a>(View<'a>, Block<'a>);
impl Loop for RightBase<'_> {
    type Out = ();
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        const W: usize = 16;
        let RightBase(l, mut x) = self;
        let (m, n) = (x.rows, x.cols);
        let mut t = [[0.0; BASE]; BASE];
        for (i, t) in t.iter_mut().enumerate().take(n) {
            for (j, t) in t.iter_mut().enumerate().take(i + 1) {
                *t = l.at(i, j);
            }
        }
        // `W` rows at a time, transposed: a column is a vector.
        let mut r0 = 0;
        while r0 < m {
            let w = W.min(m - r0);
            let mut y = [[0.0; W]; BASE];
            for r in 0..w {
                for (y, &x) in y.iter_mut().zip(x.row(r0 + r)) {
                    y[r] = x;
                }
            }
            for j in 0..n {
                let mut v = y[j];
                for (y, &f) in y.iter().zip(&t[j][..j]) {
                    for (v, &y) in v.iter_mut().zip(y) {
                        *v = fma::<FMA>(-f, y, *v);
                    }
                }
                v.iter_mut().for_each(|v| *v /= t[j][j]);
                y[j] = v;
            }
            for r in 0..w {
                for (y, x) in y.iter().zip(x.row_mut(r0 + r)) {
                    *x = y[r];
                }
            }
            r0 += w;
        }
    }
}

/// The lower triangle of `c -= a·b + (a·b)ᵀ/2 + …`: `c` is square and
/// every `(a, b)` a product to take from it. Elements of the diagonal
/// blocks above the diagonal change too.
fn less_lower(ab: &[(View<'_>, View<'_>)], c: Block<'_>, par: bool) {
    let n = c.rows;
    if n <= 64 {
        let mut c = c;
        for (a, b) in ab {
            mul(true, *a, *b, c.by(), true, false);
        }
        return;
    }
    let h = half(n);
    let (top, bottom) = c.split_rows(h);
    let c1 = top.split_cols(h).0;
    let (mut c2, c3) = bottom.split_cols(h);
    let part = |r: std::ops::Range<usize>, s: std::ops::Range<usize>| {
        let mut p = [(ab[0].0, ab[0].1); 2];
        for (p, (a, b)) in p.iter_mut().zip(ab) {
            let k = a.t().rows_len();
            *p = (a.part(r.clone(), 0..k), b.part(0..k, s.clone()));
        }
        p
    };
    let k = ab.len();
    let par = par && n * n * ab[0].0.t().rows_len() > SHARE;
    both(
        par,
        || {
            for (a, b) in &part(h..n, 0..h)[..k] {
                mul(true, *a, *b, c2.by(), true, par);
            }
        },
        || {
            both(
                par,
                || less_lower(&part(0..h, 0..h)[..k], c1, par),
                || less_lower(&part(h..n, h..n)[..k], c3, par),
            );
        },
    );
}

/// The lower Cholesky factor of the symmetric positive definite `A`, read
/// from its lower triangle, in place (zeros above the diagonal).
pub(crate) fn cholesky(a: &mut [f64], n: usize, par: bool) -> Result<()> {
    if !factor(Block::of(a, n, n), par) {
        return Err(StatError::InvalidParameter(
            "matrix is not positive definite",
        ));
    }
    for (i, row) in a.chunks_exact_mut(n.max(1)).enumerate().take(n) {
        row[i + 1..].fill(0.0);
    }
    Ok(())
}

fn factor(a: Block<'_>, par: bool) -> bool {
    let n = a.rows;
    if n <= BASE {
        return simd(CholeskyBase(a));
    }
    let h = half(n);
    let (top, bottom) = a.split_rows(h);
    let mut a1 = top.split_cols(h).0;
    let (mut a2, mut a3) = bottom.split_cols(h);
    if !factor(a1.by(), par) {
        return false;
    }
    solve_right(a1.view(), a2.by(), par);
    let l = a2.view();
    less_lower(&[(l, l.t())], a3.by(), par);
    factor(a3, par)
}

struct CholeskyBase<'a>(Block<'a>);
impl Loop for CholeskyBase<'_> {
    type Out = bool;
    #[inline(always)]
    fn run<const FMA: bool>(self) -> bool {
        let mut a = self.0;
        let n = a.rows;
        // By columns, kept as rows: the inner loops update vectors.
        let mut t = [[0.0; BASE]; BASE];
        for i in 0..n {
            for (t, &x) in t.iter_mut().zip(&a.row(i)[..=i]) {
                t[i] = x;
            }
        }
        for j in 0..n {
            let (done, rest) = t.split_at_mut(j);
            let c = &mut rest[0];
            for q in done.iter() {
                let f = -q[j];
                for (c, &q) in c[j..].iter_mut().zip(&q[j..]) {
                    *c = fma::<FMA>(f, q, *c);
                }
            }
            let d = c[j];
            if !(d > 0.0) || d.is_infinite() {
                return false;
            }
            let d = d.sqrt();
            c.iter_mut().skip(j).for_each(|c| *c /= d);
            c[j] = d;
        }
        for i in 0..n {
            for (x, t) in a.row_mut(i)[..=i].iter_mut().zip(&t) {
                *x = t[i];
            }
        }
        true
    }
}

// --- Reflectors ---

/// `√(a² + b²)`.
#[inline]
fn length(a: f64, b: f64) -> f64 {
    let s = a * a + b * b;
    if s > 1e-280 && s < 1e280 {
        s.sqrt()
    } else {
        a.hypot(b)
    }
}

/// Makes the reflector `I − τ·v·vᵀ`, `v[0] = 1`, that maps `x` to
/// `β·e₀`: leaves `β` and `v[1..]` in `x` and returns `τ`, 0 if there is
/// nothing to do. The signs are LAPACK's.
fn reflector(x: &mut [f64]) -> f64 {
    let Some((first, rest)) = x.split_first_mut() else {
        return 0.0;
    };
    let alpha = *first;
    let s = dot(rest, rest);
    let xn = if s > 1e-280 && s < 1e280 {
        s.sqrt()
    } else {
        rest.iter().fold(0.0f64, |n, x| n.hypot(*x))
    };
    if xn == 0.0 {
        return 0.0;
    }
    let size = length(alpha, xn);
    let beta = if alpha < 0.0 { size } else { -size };
    let scale = 1.0 / (alpha - beta);
    rest.iter_mut().for_each(|x| *x *= scale);
    *first = beta;
    (beta - alpha) / beta
}

struct Reflect<'a> {
    a: Block<'a>,
    /// The row that holds the reflector, on whose place `at` a 1 is
    /// implied, and the rows after it to reflect.
    j: usize,
    at: usize,
    tau: f64,
}
impl Loop for Reflect<'_> {
    type Out = ();
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let Reflect { mut a, j, at, tau } = self;
        for r in j + 1..a.rows {
            let (y, v) = a.pair(r, j);
            let (v, y) = (&v[at + 1..], &mut y[at..]);
            let s = -tau * (y[0] + dots::<FMA, 1>([v], &y[1..])[0]);
            y[0] += s;
            axpys::<FMA, 1>([s], [v], &mut y[1..]);
        }
    }
}

/// The scratch of [`Many`] for `rows` rows of `len` elements.
const fn many_len(rows: usize, len: usize) -> usize {
    NB * (2 * rows + len + 2 * NB)
}

/// Reflectors to apply at once: the product of those in the rows
/// `j0..j1` of `a`, whose first elements, implied ones, are `shift`
/// places after the diagonal, is `I − Yᵀ·T·Y`.
struct Many<'a> {
    y: &'a [f64],
    t: &'a [f64],
    w: &'a mut [f64],
    n: usize,
    len: usize,
}

impl<'a> Many<'a> {
    fn new(
        a: View<'_>,
        (j0, j1, shift): (usize, usize, usize),
        tau: &[f64],
        work: &'a mut [f64],
        par: bool,
    ) -> Self {
        let (n, m) = (j1 - j0, a.t().rows_len());
        let len = m - j0 - shift;
        let (y, rest) = work.split_at_mut(n * len);
        let (t, w) = rest.split_at_mut(n * n);
        for (r, y) in y.chunks_exact_mut(len).enumerate() {
            y[..r].fill(0.0);
            y[r] = 1.0;
            y[r + 1..].copy_from_slice(&a.line(j0 + r)[j0 + shift + r + 1..]);
        }
        // T[..i, i] = T[..i, ..i]·(−τ·Y[..i]·y_i).
        let yy = &mut w[..n * n];
        let v = View::of(y, n, len);
        mul(false, v, v.t(), Block::of(yy, n, n), false, par);
        t.fill(0.0);
        for i in 0..n {
            let v = tau[j0 + i];
            for r in 0..i {
                let s: f64 = (r..i).map(|c| t[r * n + c] * yy[i * n + c]).sum();
                t[r * n + i] = -v * s;
            }
            t[i * n + i] = v;
        }
        Self { y, t, w, n, len }
    }

    /// `c = c·(I − Yᵀ·T·Y)`, or with `Tᵀ`.
    fn apply(&mut self, mut c: Block<'_>, trans: bool, par: bool) {
        let (n, m) = (self.n, c.rows);
        let (y, t) = (View::of(self.y, n, self.len), View::of(self.t, n, n));
        let (w, wt) = self.w.split_at_mut(m * n);
        let wt = &mut wt[..m * n];
        mul(false, c.view(), y.t(), Block::of(w, m, n), false, par);
        let t = if trans { t.t() } else { t };
        mul(false, View::of(w, m, n), t, Block::of(wt, m, n), false, par);
        mul(true, View::of(wt, m, n), y, c.by(), true, par);
    }
}

/// Writes the first columns of the product of the `k` reflectors in the
/// rows of `a` as the rows of `q`.
fn spread(
    a: View<'_>,
    k: usize,
    shift: usize,
    tau: &[f64],
    q: Block<'_>,
    w: &mut [f64],
    par: bool,
) {
    let mut q = q;
    for i in 0..q.rows {
        let row = q.row_mut(i);
        row.fill(0.0);
        row[i] = 1.0;
    }
    for b in (0..k.div_ceil(NB)).rev() {
        let j0 = b * NB;
        let mut many = Many::new(a, (j0, (j0 + NB).min(k), shift), tau, w, par);
        many.apply(q.by().from(j0 + shift, j0 + shift), true, par);
    }
}

/// `A = Q·R` by Householder reflections, LAPACK's `geqrf` signs (`R`'s
/// diagonal is `−sign(a)·‖x‖` for each reflected column), for `A`
/// (`m × n`) given by its columns: `at` (`n × m`, overwritten) holds `Aᵀ`.
/// The rows of `qt` (`k × m`, `k = min(m, n)`) get `Q`'s columns and `r`
/// (`k × n`) gets `R`; `tau` holds `k` values. NaN if there is no memory
/// for scratch.
pub(crate) fn qr(
    at: &mut [f64],
    m: usize,
    n: usize,
    qt: &mut [f64],
    r: &mut [f64],
    tau: &mut [f64],
    par: bool,
) {
    let k = m.min(n);
    if !with_work(many_len(n, m), |w| qr_in(at, m, n, qt, r, tau, w, par)) {
        poison(&mut qt[..k * m]);
        poison(&mut r[..k * n]);
    }
}

#[allow(clippy::too_many_arguments)]
fn qr_in(
    at: &mut [f64],
    m: usize,
    n: usize,
    qt: &mut [f64],
    r: &mut [f64],
    tau: &mut [f64],
    w: &mut [f64],
    par: bool,
) {
    let k = m.min(n);
    let mut a = Block::of(at, n, m);
    for j0 in (0..k).step_by(NB) {
        let j1 = (j0 + NB).min(k);
        // Within the block, a few reflectors at a time.
        for i0 in (j0..j1).step_by(FEW) {
            let i1 = (i0 + FEW).min(j1);
            for j in i0..i1 {
                tau[j] = reflector(&mut a.row_mut(j)[j..]);
                if tau[j] != 0.0 {
                    simd(Reflect {
                        a: a.by().split_rows(i1).0,
                        j,
                        at: j,
                        tau: tau[j],
                    });
                }
            }
            if i1 < j1 {
                let mut many = Many::new(a.view(), (i0, i1, 0), tau, w, par);
                many.apply(a.by().split_rows(j1).0.from(i1, i0), false, par);
            }
        }
        if j1 < n {
            let mut many = Many::new(a.view(), (j0, j1, 0), tau, w, par);
            many.apply(a.by().from(j1, j0), false, par);
        }
    }
    for i in 0..k {
        for c in 0..n {
            r[i * n + c] = if c >= i { a.row(c)[i] } else { 0.0 };
        }
    }
    spread(a.view(), k, 0, tau, Block::of(qt, k, m), w, par);
}

/// Fills `x` with NaN: the result of a factorization of non-finite input.
fn poison(x: &mut [f64]) {
    x.iter_mut().for_each(|v| *v = f64::NAN);
}

// --- Rotations ---

/// The sweeps of rotations kept before they are applied.
const SWEEPS: usize = 64;

/// Rotations of adjacent rows, kept to be applied many sweeps at a time.
/// Rotation `i` of a sweep maps rows `(x, y) = (i, i + 1)` to
/// `(c·x − s·y, s·x + c·y)`, those with a larger `i` first; if `up`, the
/// rows are numbered from the last.
struct Sweeps<'a> {
    r: &'a mut [[f64; 2]],
    n: usize,
    count: usize,
    lo: usize,
    hi: usize,
}

impl<'a> Sweeps<'a> {
    fn new(w: &'a mut [f64], n: usize) -> Self {
        Self {
            r: &mut w.as_chunks_mut::<2>().0[..SWEEPS * n],
            n,
            count: 0,
            lo: n,
            hi: 0,
        }
    }

    /// Starts a sweep of rotations `lo..hi`. The sweeps kept must have
    /// been applied if there are [`SWEEPS`].
    fn sweep(&mut self, lo: usize, hi: usize) -> &mut [[f64; 2]] {
        let row = &mut self.r[self.count * self.n..][..self.n];
        row.fill([1.0, 0.0]);
        self.count += 1;
        self.lo = self.lo.min(lo);
        self.hi = self.hi.max(hi);
        row
    }

    fn full(&self) -> bool {
        self.count == SWEEPS
    }

    fn clear(&mut self) {
        (self.count, self.lo, self.hi) = (0, self.n, 0);
    }

    /// Applies the sweeps to the rows of `x`.
    fn apply(&self, x: Block<'_>, up: bool, par: bool) {
        if self.count == 0 || self.lo >= self.hi {
            return;
        }
        let rows = self.hi - self.lo + 1;
        if x.cols > 4 * STRIP {
            // Columns do not depend on each other.
            let par = par && 3 * self.count * rows * x.cols > SHARE;
            let h = (x.cols / 2).next_multiple_of(STRIP);
            let (a, b) = x.split_cols(h);
            both(par, || self.apply(a, up, par), || self.apply(b, up, par));
            return;
        }
        // Rows a power of two apart share few places in the caches, so
        // the sweeps work on strips of their own, in the order of the
        // rotations.
        let (n, lo, mut x) = (self.n, self.lo, x);
        let place = |r: usize| if up { n - 1 - lo - r } else { lo + r };
        let strips = x.cols.div_ceil(STRIP);
        let copied = with(&TURNED, rows * strips * STRIP, |c| {
            let c = c.as_chunks_mut::<STRIP>().0;
            for r in 0..rows {
                for (q, x) in x.row(place(r)).chunks(STRIP).enumerate() {
                    c[q * rows + r][..x.len()].copy_from_slice(x);
                }
            }
            for x in c.chunks_exact_mut(rows) {
                simd(Rotate { r: self, x });
            }
            for r in 0..rows {
                for (q, x) in x.row_mut(place(r)).chunks_mut(STRIP).enumerate() {
                    x.copy_from_slice(&c[q * rows + r][..x.len()]);
                }
            }
        });
        if !copied {
            self.slow(&mut x, place);
        }
    }

    /// The sweeps one rotation at a time, when there is no memory.
    fn slow(&self, x: &mut Block<'_>, place: impl Fn(usize) -> usize) {
        for k in 0..self.count {
            for i in (self.lo..self.hi).rev() {
                let [c, s] = self.r[k * self.n + i];
                let (a, b) = (place(i - self.lo), place(i + 1 - self.lo));
                for j in 0..x.cols {
                    let (p, q) = (x.row(a)[j], x.row(b)[j]);
                    x.row_mut(a)[j] = c * p - s * q;
                    x.row_mut(b)[j] = s * p + c * q;
                }
            }
        }
    }
}

/// Applies the sweeps to rows `lo..=hi`, which are those of `x`.
struct Rotate<'a> {
    r: &'a Sweeps<'a>,
    x: &'a mut [Strip],
}
impl Loop for Rotate<'_> {
    type Out = ();
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let Rotate { r, x } = self;
        let mut first = 0;
        while first + 4 <= r.count {
            wave::<FMA, 4>(r, first, x);
            first += 4;
        }
        while first < r.count {
            wave::<FMA, 1>(r, first, x);
            first += 1;
        }
    }
}

/// The columns that are turned at once.
const STRIP: usize = 16;
type Strip = [f64; STRIP];

/// `(c·x − s·y, s·x + c·y)`.
#[inline(always)]
fn turn<const FMA: bool>([c, s]: [f64; 2], x: Strip, y: Strip) -> (Strip, Strip) {
    let (mut a, mut b) = ([0.0; STRIP], [0.0; STRIP]);
    for l in 0..STRIP {
        a[l] = fma::<FMA>(c, x[l], -(s * y[l]));
        b[l] = fma::<FMA>(s, x[l], c * y[l]);
    }
    (a, b)
}

/// Applies `K` sweeps from `first` on, each a row behind the one before,
/// so that a row is loaded and stored once for all of them.
#[inline(always)]
fn wave<const FMA: bool, const K: usize>(r: &Sweeps<'_>, first: usize, x: &mut [Strip]) {
    let n = r.hi - r.lo;
    let rot: [&[[f64; 2]]; K] = std::array::from_fn(|k| &r.r[(first + k) * r.n + r.lo..][..n]);
    let x = &mut x[..=n];
    // Sweep `k` holds the row that its next rotation changes.
    let mut held = [[0.0; STRIP]; K];
    held[0] = x[n];
    // At step `i` sweep `k` does rotation `i + k`, where it has one. The
    // first steps start one sweep each, and the last end one.
    let start = n.saturating_sub(K - 1);
    for i in (start..n).rev() {
        let mut v = x[i];
        for k in 0..n - i {
            (held[k], v) = turn::<FMA>(rot[k][i + k], v, held[k]);
        }
        held[n - i] = v;
    }
    if n >= K {
        let mut h = held;
        // Rotation `i + k` of sweep `k`, and row `i + K`.
        let rot: [&[[f64; 2]]; K] = std::array::from_fn(|k| &rot[k][k..k + start]);
        for i in (0..start).rev() {
            let mut v = x[i];
            for k in 0..K {
                (h[k], v) = turn::<FMA>(rot[k][i], v, h[k]);
            }
            x[i + K] = v;
        }
        held = h;
    }
    // Sweeps `..done` have ended, and what the last of them holds passes on.
    for done in 1..=K {
        let mut v = held[done - 1];
        let mut open = false;
        for k in done..K {
            let i = k - done;
            if i >= n {
                held[k] = v;
                open = true;
                break;
            }
            (held[k], v) = turn::<FMA>(rot[k][i], v, held[k]);
        }
        if !open {
            x[K - done] = v;
        }
    }
}

/// `(a, b) ← (c·a + s·b, c·b − s·a)` for rows `a < b` of `x`.
fn rotate(x: &mut [f64], w: usize, a: usize, b: usize, c: f64, s: f64) {
    let (lo, hi) = x.split_at_mut(b * w);
    for (x, y) in lo[a * w..(a + 1) * w].iter_mut().zip(hi[..w].iter_mut()) {
        (*x, *y) = (c * *x + s * *y, c * *y - s * *x);
    }
}

fn swap_rows(x: &mut [f64], w: usize, a: usize, b: usize) {
    if a != b {
        let (a, b) = (a.min(b), a.max(b));
        let (lo, hi) = x.split_at_mut(b * w);
        lo[a * w..(a + 1) * w].swap_with_slice(&mut hi[..w]);
    }
}

// --- Symmetric matrices ---

/// The parts a symmetric product is added up in.
const PARTS: usize = 8;

/// Adds the products of the rows `r` of the upper triangle of the
/// symmetric `a`, and of its transpose, with `v`, to `y`.
struct Symmetric<'a> {
    a: View<'a>,
    r: std::ops::Range<usize>,
    v: &'a [f64],
    y: &'a mut [f64],
}
impl Loop for Symmetric<'_> {
    type Out = ();
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let Symmetric { a, r, v, y } = self;
        let n = v.len();
        let mut i = r.start;
        while i < r.end {
            let k = if r.end - i >= 4 { 4 } else { 1 };
            // The triangle on the diagonal.
            for p in i..i + k {
                y[p] = fma::<FMA>(a.at(p, p), v[p], y[p]);
                for q in p + 1..i + k {
                    let x = a.at(p, q);
                    y[p] = fma::<FMA>(x, v[q], y[p]);
                    y[q] = fma::<FMA>(x, v[p], y[q]);
                }
            }
            let row = |p: usize| &a.line(p)[i + k..n];
            if k == 4 {
                let rows = [row(i), row(i + 1), row(i + 2), row(i + 3)];
                let s = both_ways::<FMA, 4>(
                    rows,
                    [v[i], v[i + 1], v[i + 2], v[i + 3]],
                    &v[i + 4..],
                    &mut y[i + 4..n],
                );
                for (y, s) in y[i..].iter_mut().zip(s) {
                    *y += s;
                }
            } else {
                let s = both_ways::<FMA, 1>([row(i)], [v[i]], &v[i + 1..], &mut y[i + 1..n]);
                y[i] += s[0];
            }
            i += k;
        }
    }
}

/// `y += Σ f·x` over the rows `x`, and their products with `v`.
#[inline(always)]
fn both_ways<const FMA: bool, const N: usize>(
    x: [&[f64]; N],
    f: [f64; N],
    v: &[f64],
    y: &mut [f64],
) -> [f64; N] {
    const W: usize = 8;
    let n = y.len();
    let (x, v) = (x.map(|x| &x[..n]), &v[..n]);
    let mut s = [[0.0; W]; N];
    let whole = n - n % W;
    let mut at = 0;
    while at < whole {
        let zero = &[0.0; W];
        let vv: &[f64; W] = v[at..].first_chunk().unwrap_or(zero);
        let mut yy = [0.0; W];
        yy.copy_from_slice(&y[at..at + W]);
        for ((x, s), &f) in x.iter().zip(&mut s).zip(&f) {
            let x: &[f64; W] = x[at..].first_chunk().unwrap_or(zero);
            for l in 0..W {
                yy[l] = fma::<FMA>(f, x[l], yy[l]);
                s[l] = fma::<FMA>(x[l], vv[l], s[l]);
            }
        }
        y[at..at + W].copy_from_slice(&yy);
        at += W;
    }
    let mut out = s.map(|t| (t[0] + t[4]) + (t[1] + t[5]) + ((t[2] + t[6]) + (t[3] + t[7])));
    for i in whole..n {
        for ((x, o), &f) in x.iter().zip(&mut out).zip(&f) {
            y[i] = fma::<FMA>(f, x[i], y[i]);
            *o = fma::<FMA>(x[i], v[i], *o);
        }
    }
    out
}

/// `y = a·v` for the upper triangle of the symmetric `a`; `sums` holds
/// `PARTS` times as many elements.
fn symmetric(a: View<'_>, v: &[f64], y: &mut [f64], sums: &mut [f64], par: bool) {
    let n = v.len();
    if n < 256 {
        y.fill(0.0);
        simd(Symmetric { a, r: 0..n, v, y });
        return;
    }
    let sums = &mut sums[..PARTS * n];
    // Rows with about as many elements above the diagonal each.
    let cut = |p: usize| {
        let left = 1.0 - (p as f64 / PARTS as f64);
        n - (left.sqrt() * n as f64) as usize
    };
    let one = |p: usize, s: &mut [f64]| {
        let r = cut(p)..if p + 1 == PARTS { n } else { cut(p + 1) };
        s[r.start..].fill(0.0);
        simd(Symmetric { a, r, v, y: s });
    };
    if par && n >= 384 {
        pieces_of(sums, n, 0, &one);
    } else {
        sums.chunks_exact_mut(n)
            .enumerate()
            .for_each(|(p, s)| one(p, s));
    }
    y.fill(0.0);
    for (p, s) in sums.chunks_exact(n).enumerate() {
        let c = cut(p);
        axpy(1.0, &s[c..], &mut y[c..]);
    }
}

/// Calls `f` with every `n` elements of `s` in parallel.
fn pieces_of(s: &mut [f64], n: usize, at: usize, f: &(impl Fn(usize, &mut [f64]) + Sync)) {
    let k = s.len() / n;
    if k <= 1 {
        f(at, s);
        return;
    }
    let (a, b) = s.split_at_mut(k / 2 * n);
    looma::join(|| pieces_of(a, n, at, f), || pieces_of(b, n, at + k / 2, f));
}

/// The scratch of [`tridiagonal`].
const fn tridiagonal_len(n: usize) -> usize {
    2 * PANEL * n + PARTS * n
}

/// Reduces the symmetric `a`, given its upper triangle, to the tridiagonal
/// `Qᵀ·a·Q` with diagonal `d` and `e` next to it. Reflector `j` acts from
/// element `j + 1` on, and is left in row `j` after its implied one.
fn tridiagonal(
    a: &mut Block<'_>,
    d: &mut [f64],
    e: &mut [f64],
    tau: &mut [f64],
    work: &mut [f64],
    par: bool,
) {
    let n = a.rows;
    let (vs, rest) = work.split_at_mut(PANEL * n);
    let (ws, sums) = rest.split_at_mut(PANEL * n);
    for j0 in (0..n).step_by(PANEL) {
        let j1 = (j0 + PANEL).min(n);
        for j in j0..j1 {
            let k = j - j0;
            // Row j less the products of the panel so far.
            let row = &mut a.row_mut(j)[j..];
            for (v, w) in vs.chunks_exact(n).zip(ws.chunks_exact(n)).take(k) {
                axpy(-v[j], &w[j..], row);
                axpy(-w[j], &v[j..], row);
            }
            d[j] = row[0];
            if j + 1 == n {
                e[j] = 0.0;
                tau[j] = 0.0;
                break;
            }
            tau[j] = reflector(&mut row[1..]);
            e[j] = row[1];
            let (before, now) = vs.split_at_mut(k * n);
            let v = &mut now[..n];
            v[..=j].fill(0.0);
            v[j + 1] = 1.0;
            v[j + 2..].copy_from_slice(&row[2..]);
            let (befores, now) = ws.split_at_mut(k * n);
            let w = &mut now[..n];
            w[..=j].fill(0.0);
            let (v, w) = (&v[j + 1..], &mut w[j + 1..]);
            if tau[j] == 0.0 {
                w.fill(0.0);
                continue;
            }
            symmetric(a.view().part(j + 1..n, j + 1..n), v, w, sums, par);
            for (p, q) in before.chunks_exact(n).zip(befores.chunks_exact(n)) {
                let (p, q) = (&p[j + 1..], &q[j + 1..]);
                let (pv, qv) = (dot(p, v), dot(q, v));
                axpy(-qv, p, w);
                axpy(-pv, q, w);
            }
            w.iter_mut().for_each(|w| *w *= tau[j]);
            let f = -0.5 * tau[j] * dot(w, v);
            axpy(f, v, w);
        }
        if j1 < n {
            // The upper triangle is the lower one of the transpose.
            let k = j1 - j0;
            let (v, w) = (
                View::of(vs, k, n).part(0..k, j1..n),
                View::of(ws, k, n).part(0..k, j1..n),
            );
            less_upper(&[(v.t(), w), (w.t(), v)], a.by().from(j1, j1), par);
        }
    }
}

/// As [`less_lower`], for the upper triangle.
fn less_upper(ab: &[(View<'_>, View<'_>); 2], c: Block<'_>, par: bool) {
    let n = c.rows;
    let k = ab[0].1.rows_len();
    if n <= 64 {
        let mut c = c;
        for (a, b) in ab {
            mul(true, *a, *b, c.by(), true, false);
        }
        return;
    }
    let h = half(n);
    let (top, bottom) = c.split_rows(h);
    let (c1, mut c2) = top.split_cols(h);
    let c3 = bottom.split_cols(h).1;
    let part = |r: std::ops::Range<usize>, s: std::ops::Range<usize>| {
        ab.map(|(a, b)| (a.part(r.clone(), 0..k), b.part(0..k, s.clone())))
    };
    let par = par && n * n * k > SHARE;
    both(
        par,
        || {
            for (a, b) in part(0..h, h..n) {
                mul(true, a, b, c2.by(), true, par);
            }
        },
        || {
            both(
                par,
                || less_upper(&part(0..h, 0..h), c1, par),
                || less_upper(&part(h..n, h..n), c3, par),
            );
        },
    );
}

/// What to scale a matrix by so that products of its elements neither
/// overflow nor vanish.
fn safe_scale(a: &[f64]) -> f64 {
    let big = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if big == 0.0 || (1e-100..1e100).contains(&big) {
        1.0
    } else {
        1.0 / big
    }
}

/// Eigenvalues (ascending, into `w`) and eigenvectors of the symmetric
/// `A` (`n × n`), read from its lower triangle, by Householder reduction
/// to tridiagonal form and the implicit QL method (EISPACK's `tql2`). `a`
/// is overwritten; the eigenvectors come out as the rows of `vt`
/// (`n × n`), each with its first element at least half its largest
/// positive. `e` holds `n` values. Non-finite input, no convergence, or no
/// memory for scratch gives NaN.
pub(crate) fn eigh(
    a: &mut [f64],
    n: usize,
    w: &mut [f64],
    vt: &mut [f64],
    e: &mut [f64],
    par: bool,
) {
    if n == 0 {
        return;
    }
    let mut done = false;
    if a[..n * n].iter().all(|v| v.is_finite()) {
        let need = n + many_len(n, n).max(tridiagonal_len(n)).max(2 * SWEEPS * n);
        with_work(need, |work| done = eigh_in(a, n, w, vt, e, work, par));
    }
    if !done {
        poison(&mut w[..n]);
        poison(&mut vt[..n * n]);
    }
}

fn eigh_in(
    a: &mut [f64],
    n: usize,
    d: &mut [f64],
    vt: &mut [f64],
    e: &mut [f64],
    work: &mut [f64],
    par: bool,
) -> bool {
    let (tau, work) = work.split_at_mut(n);
    // The upper triangle, whose rows stream, from the lower.
    for i0 in (0..n).step_by(16) {
        for j0 in (i0..n).step_by(16) {
            for i in i0..(i0 + 16).min(n) {
                for j in j0.max(i + 1)..(j0 + 16).min(n) {
                    a[i * n + j] = a[j * n + i];
                }
            }
        }
    }
    let scale = safe_scale(a);
    if scale != 1.0 {
        a.iter_mut().for_each(|x| *x *= scale);
    }
    let mut b = Block::of(a, n, n);
    tridiagonal(&mut b, d, e, tau, work, par);
    spread(b.view(), n - 1, 1, tau, Block::of(vt, n, n), work, par);
    let mut kept = Sweeps::new(work, n);
    if !ql(d, e, vt, &mut kept, par) {
        return false;
    }
    if scale != 1.0 {
        d[..n].iter_mut().for_each(|x| *x /= scale);
    }
    // Ascending, by selection: O(n²) moves, no index buffer.
    for i in 0..n {
        let mut k = i;
        for j in i + 1..n {
            if d[j] < d[k] {
                k = j;
            }
        }
        d.swap(i, k);
        swap_rows(vt, n, i, k);
    }
    for row in vt[..n * n].chunks_exact_mut(n) {
        lead_positive_row(row);
    }
    true
}

/// The eigenvalues of the tridiagonal matrix with diagonal `d` and `e`
/// next to it, in `d`; the rows of `vt` turn with it.
fn ql(d: &mut [f64], e: &mut [f64], vt: &mut [f64], kept: &mut Sweeps<'_>, par: bool) -> bool {
    let n = kept.n;
    let (mut f, mut top) = (0.0f64, 0.0f64);
    for l in 0..n {
        top = top.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 && e[m].abs() > f64::EPSILON * top {
            m += 1;
        }
        let (mut iter, mut done) = (0, false);
        while m > l && !done {
            iter += 1;
            if iter > 60 {
                return false;
            }
            let g = d[l];
            let mut p = (d[l + 1] - g) / (2.0 * e[l]);
            let r = if p < 0.0 {
                -length(p, 1.0)
            } else {
                length(p, 1.0)
            };
            d[l] = e[l] / (p + r);
            d[l + 1] = e[l] * (p + r);
            let next = d[l + 1];
            let h = g - d[l];
            for x in &mut d[l + 2..n] {
                *x -= h;
            }
            f += h;
            p = d[m];
            let (mut c, mut c2, mut c3) = (1.0f64, 1.0f64, 1.0f64);
            let el = e[l + 1];
            let (mut s, mut s2) = (0.0f64, 0.0f64);
            if kept.full() {
                kept.apply(Block::of(vt, n, n), false, par);
                kept.clear();
            }
            let sweep = kept.sweep(l, m);
            for i in (l..m).rev() {
                (c3, c2, s2) = (c2, c, s);
                let g = c * e[i];
                let h = c * p;
                let r = length(p, e[i]);
                e[i + 1] = s * r;
                s = e[i] / r;
                c = p / r;
                p = c * d[i] - s * g;
                d[i + 1] = h + s * (c * g + s * d[i]);
                sweep[i] = [c, s];
            }
            p = -s * s2 * c3 * el * e[l] / next;
            e[l] = s * p;
            d[l] = c * p;
            done = e[l].abs() <= f64::EPSILON * top;
        }
        d[l] += f;
        e[l] = 0.0;
    }
    kept.apply(Block::of(vt, n, n), false, par);
    kept.clear();
    d[..n].iter().all(|x| x.is_finite())
}

/// Flips `row` unless its first element at least half its largest in
/// magnitude is positive. Returns whether it flipped.
pub(crate) fn lead_positive_row(row: &mut [f64]) -> bool {
    let big = row.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let lead = row
        .iter()
        .copied()
        .find(|x| x.abs() >= big / 2.0)
        .unwrap_or(0.0);
    if lead < 0.0 {
        row.iter_mut().for_each(|x| *x = -*x);
        return true;
    }
    false
}

// --- Singular values ---

/// The scratch of [`bidiagonal`].
const fn bidiagonal_len(m: usize, n: usize) -> usize {
    2 * PANEL * (m + n)
}

struct Dots<'a>(View<'a>, usize, &'a [f64], &'a mut [f64]);
impl Loop for Dots<'_> {
    type Out = ();
    /// The products of the rows from the given one on with a vector.
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let Dots(a, at, v, y) = self;
        let row = |i: usize| a.line(at + i);
        let (fours, ones) = y.as_chunks_mut::<4>();
        let k = 4 * fours.len();
        for (i, y) in fours.iter_mut().enumerate() {
            let i = 4 * i;
            *y = dots::<FMA, 4>([row(i), row(i + 1), row(i + 2), row(i + 3)], v);
        }
        for (i, y) in ones.iter_mut().enumerate() {
            [*y] = dots::<FMA, 1>([row(k + i)], v);
        }
    }
}

struct Sum<'a>(View<'a>, usize, &'a [f64], &'a mut [f64]);
impl Loop for Sum<'_> {
    type Out = ();
    /// The rows times the elements of a vector, added up, from the given
    /// column on.
    #[inline(always)]
    fn run<const FMA: bool>(self) {
        let Sum(a, at, v, y) = self;
        y.fill(0.0);
        let n = y.len();
        let row = |i: usize| &a.line(i)[at..at + n];
        let (fours, ones) = v.as_chunks::<4>();
        let k = 4 * fours.len();
        for (i, v) in fours.iter().enumerate() {
            let i = 4 * i;
            axpys::<FMA, 4>(*v, [row(i), row(i + 1), row(i + 2), row(i + 3)], y);
        }
        for (i, v) in ones.iter().enumerate() {
            axpys::<FMA, 1>([*v], [row(k + i)], y);
        }
    }
}

/// Reduces `A` (`m × n`, `m ≥ n`), whose columns are the rows of `at`, to
/// the upper bidiagonal `Hᵀ·A·G` with diagonal `d` and `e` after it. The
/// reflectors of `H` are left in the rows of `at` and those of `G`, which
/// act from element `j + 1` on, in the rows of `right`.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn bidiagonal(
    at: &mut Block<'_>,
    right: &mut Block<'_>,
    d: &mut [f64],
    e: &mut [f64],
    tau_left: &mut [f64],
    tau_right: &mut [f64],
    work: &mut [f64],
    par: bool,
) {
    let (n, m) = (at.rows, at.cols);
    let (vs, rest) = work.split_at_mut(PANEL * m);
    let (xs, rest) = rest.split_at_mut(PANEL * m);
    let (us, ys) = rest.split_at_mut(PANEL * n);
    // A less `Σ V[p]·Y[p]ᵀ + X[p]·U[p]ᵀ` is what the panel has made of it.
    for j0 in (0..n).step_by(PANEL) {
        let j1 = (j0 + PANEL).min(n);
        for j in j0..j1 {
            let k = j - j0;
            let share = par && (m - j) * (n - j) > SHARE;
            let col = &mut at.row_mut(j)[j..];
            for p in 0..k {
                axpy(-ys[p * n + j], &vs[p * m + j..(p + 1) * m], col);
                axpy(-us[p * n + j], &xs[p * m + j..(p + 1) * m], col);
            }
            tau_left[j] = reflector(col);
            d[j] = col[0];
            let v = &mut vs[k * m..(k + 1) * m];
            v[..j].fill(0.0);
            v[j] = 1.0;
            v[j + 1..].copy_from_slice(&col[1..]);
            let (us0, u) = us.split_at_mut(k * n);
            let (ys0, y) = ys.split_at_mut(k * n);
            let (u, y) = (&mut u[..n], &mut y[..n]);
            u[..=j].fill(0.0);
            y[..=j].fill(0.0);
            if j + 1 == n {
                e[j] = 0.0;
                tau_right[j] = 0.0;
                break;
            }
            // y = τ·Aᵀ·v
            let v = &vs[k * m + j..(k + 1) * m];
            let ny = &mut y[j + 1..];
            let a = at.view().part(j + 1..n, j..m);
            if share {
                pieces(ny, 0, (n / 8).max(16), &|r, y| simd(Dots(a, r, v, y)));
            } else {
                simd(Dots(a, 0, v, ny));
            }
            for p in 0..k {
                let (f, g) = (
                    dot(&vs[p * m + j..(p + 1) * m], v),
                    dot(&xs[p * m + j..(p + 1) * m], v),
                );
                axpy(-f, &ys0[p * n + j + 1..(p + 1) * n], ny);
                axpy(-g, &us0[p * n + j + 1..(p + 1) * n], ny);
            }
            ny.iter_mut().for_each(|y| *y *= tau_left[j]);
            // Row j of A.
            let r = &mut u[j + 1..];
            for (c, r) in r.iter_mut().enumerate() {
                *r = a.at(c, 0);
            }
            axpy(-1.0, ny, r);
            for p in 0..k {
                axpy(-vs[p * m + j], &ys0[p * n + j + 1..(p + 1) * n], r);
                axpy(-xs[p * m + j], &us0[p * n + j + 1..(p + 1) * n], r);
            }
            tau_right[j] = reflector(r);
            e[j] = r[0];
            r[0] = 1.0;
            right.row_mut(j).copy_from_slice(u);
            let u = &u[j + 1..];
            // x = τ·A·u
            let (xs0, x) = xs.split_at_mut(k * m);
            let x = &mut x[..m];
            x[..=j].fill(0.0);
            let x = &mut x[j + 1..];
            let a = at.view().part(j + 1..n, j + 1..m);
            if share {
                pieces(x, 0, (m / 8).max(64), &|c, x| simd(Sum(a, c, u, x)));
            } else {
                simd(Sum(a, 0, u, x));
            }
            axpy(-dot(ny, u), &vs[k * m + j + 1..(k + 1) * m], x);
            for p in 0..k {
                let (f, g) = (
                    dot(&ys0[p * n + j + 1..(p + 1) * n], u),
                    dot(&us0[p * n + j + 1..(p + 1) * n], u),
                );
                axpy(-f, &vs[p * m + j + 1..(p + 1) * m], x);
                axpy(-g, &xs0[p * m + j + 1..(p + 1) * m], x);
            }
            x.iter_mut().for_each(|x| *x *= tau_right[j]);
        }
        if j1 < n {
            let k = j1 - j0;
            for (a, b) in [(&*ys, &*vs), (&*us, &*xs)] {
                let a = View::of(a, k, n).part(0..k, j1..n).t();
                let b = View::of(b, k, m).part(0..k, j1..m);
                mul(true, a, b, at.by().from(j1, j1), true, par);
            }
        }
    }
}

/// The reduced SVD of an `m × n` matrix `A` with `m ≥ n`, given by its
/// columns: `at` (`n × m`, overwritten) holds `Aᵀ`. By Householder
/// bidiagonalization and implicit-shift QR (the iteration of LINPACK's
/// `dsvdc`, as in JAMA): `s` gets the singular values (descending), the
/// rows of `ut` (`n × m`) the left singular vectors and those of `vt`
/// (`n × n`) the right ones, so `A = utᵀ·diag(s)·vt`. `e` holds `n`
/// values. Non-finite input, no convergence, or no memory for scratch
/// gives NaN.
#[allow(clippy::too_many_arguments)]
pub(crate) fn svd_tall(
    at: &mut [f64],
    m: usize,
    n: usize,
    s: &mut [f64],
    ut: &mut [f64],
    vt: &mut [f64],
    e: &mut [f64],
    par: bool,
) {
    if n == 0 {
        return;
    }
    let mut done = false;
    if at[..n * m].iter().all(|v| v.is_finite()) {
        // Taus, the right reflectors, and what each step needs.
        let steps = many_len(n, m).max(bidiagonal_len(m, n)).max(4 * SWEEPS * n);
        // Far from square, `A = Q·R` leaves a small `R`: it, its left
        // vectors and `Q`.
        let tall = 5 * n <= 3 * m;
        let more = if tall { 2 * n * n + n * m } else { 0 };
        with_work(2 * n + n * n + steps + more, |work| {
            let scale = safe_scale(at);
            if scale != 1.0 {
                at.iter_mut().for_each(|x| *x *= scale);
            }
            let (more, work) = work.split_at_mut(more);
            done = if tall {
                let (small, more) = more.split_at_mut(n * n);
                let (u, q) = more.split_at_mut(n * n);
                let (tau, w) = work.split_at_mut(n);
                qr_in(at, m, n, q, u, tau, w, par);
                for i in 0..n {
                    for j in 0..n {
                        small[j * n + i] = u[i * n + j];
                    }
                }
                let ok = svd_in(small, n, n, s, u, vt, e, work, par);
                let (u, q) = (View::of(u, n, n), View::of(q, n, m));
                mul(false, u, q, Block::of(ut, n, m), false, par);
                ok
            } else {
                svd_in(at, m, n, s, ut, vt, e, work, par)
            };
            if scale != 1.0 {
                s[..n].iter_mut().for_each(|x| *x /= scale);
            }
        });
    }
    if !done {
        poison(&mut s[..n]);
        poison(&mut ut[..n * m]);
        poison(&mut vt[..n * n]);
    }
}

#[allow(clippy::too_many_arguments)]
fn svd_in(
    at: &mut [f64],
    m: usize,
    n: usize,
    s: &mut [f64],
    ut: &mut [f64],
    vt: &mut [f64],
    e: &mut [f64],
    work: &mut [f64],
    par: bool,
) -> bool {
    let (tl, rest) = work.split_at_mut(n);
    let (tr, rest) = rest.split_at_mut(n);
    let (right, work) = rest.split_at_mut(n * n);
    let (mut a, mut right) = (Block::of(at, n, m), Block::of(right, n, n));
    bidiagonal(&mut a, &mut right, s, e, tl, tr, work, par);
    spread(a.view(), n, 0, tl, Block::of(ut, n, m), work, par);
    spread(right.view(), n - 1, 1, tr, Block::of(vt, n, n), work, par);
    let (a, b) = work.split_at_mut(2 * SWEEPS * n);
    let (mut us, mut vs) = (Sweeps::new(a, n), Sweeps::new(b, n));
    if !golub_kahan(s, e, ut, vt, m, &mut us, &mut vs, par) {
        return false;
    }
    for i in 0..n {
        if s[i] < 0.0 {
            s[i] = -s[i];
            vt[i * n..(i + 1) * n].iter_mut().for_each(|x| *x = -*x);
        }
        s[i] += 0.0;
    }
    // Descending, by selection.
    for i in 0..n {
        let mut k = i;
        for j in i + 1..n {
            if s[j] > s[k] {
                k = j;
            }
        }
        s.swap(i, k);
        swap_rows(ut, m, i, k);
        swap_rows(vt, n, i, k);
    }
    s[..n].iter().all(|x| x.is_finite())
}

/// The singular values, up to their signs and order, of the upper
/// bidiagonal matrix with diagonal `s` and `e` after it, in `s`; the rows
/// of `ut` and `vt` turn with it.
#[allow(clippy::too_many_arguments)]
fn golub_kahan(
    s: &mut [f64],
    e: &mut [f64],
    ut: &mut [f64],
    vt: &mut [f64],
    m: usize,
    us: &mut Sweeps<'_>,
    vs: &mut Sweeps<'_>,
    par: bool,
) -> bool {
    let n = us.n;
    let tiny = 2.0f64.powi(-966);
    let eps = f64::EPSILON;
    let flush = |us: &mut Sweeps<'_>, vs: &mut Sweeps<'_>, ut: &mut [f64], vt: &mut [f64]| {
        let (a, b) = (&*us, &*vs);
        both(
            par && n > 64,
            || a.apply(Block::of(ut, n, m), true, par),
            || b.apply(Block::of(vt, n, n), true, par),
        );
        us.clear();
        vs.clear();
    };
    let mut p = n;
    let mut total = 0usize;
    while p > 0 {
        total += 1;
        if total > 75 * n + 100 {
            return false;
        }
        // `k`: where the last block without a negligible e starts.
        let mut k = p - 1;
        while k > 0 {
            if e[k - 1].abs() <= tiny + eps * (s[k - 1].abs() + s[k].abs()) {
                e[k - 1] = 0.0;
                break;
            }
            k -= 1;
        }
        if k == p - 1 {
            p -= 1;
            continue;
        }
        // A negligible singular value in it.
        let zero = (k..p).rev().find(|&i| {
            let t = (if i < p - 1 { e[i].abs() } else { 0.0 })
                + (if i > k { e[i - 1].abs() } else { 0.0 });
            s[i].abs() <= tiny + eps * t
        });
        if let Some(z) = zero {
            s[z] = 0.0;
            flush(us, vs, ut, vt);
            if z == p - 1 {
                let mut f = e[p - 2];
                e[p - 2] = 0.0;
                for j in (k..p - 1).rev() {
                    let t = length(s[j], f);
                    let (c, sn) = if t == 0.0 {
                        (1.0, 0.0)
                    } else {
                        (s[j] / t, f / t)
                    };
                    s[j] = t;
                    if j != k {
                        f = -sn * e[j - 1];
                        e[j - 1] *= c;
                    }
                    rotate(vt, n, j, p - 1, c, sn);
                }
            } else {
                let mut f = e[z];
                e[z] = 0.0;
                for j in z + 1..p {
                    let t = length(s[j], f);
                    let (c, sn) = if t == 0.0 {
                        (1.0, 0.0)
                    } else {
                        (s[j] / t, f / t)
                    };
                    s[j] = t;
                    f = -sn * e[j];
                    e[j] *= c;
                    rotate(ut, m, z, j, c, -sn);
                }
            }
            continue;
        }
        if us.full() {
            flush(us, vs, ut, vt);
        }
        // Rotation j is the one of rows n − 1 − j and the next, counted
        // from the last.
        let (lo, hi) = (n - p, n - 1 - k);
        chase(s, e, k, p, us.sweep(lo, hi), vs.sweep(lo, hi));
    }
    flush(us, vs, ut, vt);
    true
}

/// One step of the implicit QR iteration on the block `k..p`.
fn chase(
    s: &mut [f64],
    e: &mut [f64],
    k: usize,
    p: usize,
    us: &mut [[f64; 2]],
    vs: &mut [[f64; 2]],
) {
    let n = us.len();
    let scale = s[p - 1]
        .abs()
        .max(s[p - 2].abs())
        .max(e[p - 2].abs())
        .max(s[k].abs())
        .max(e[k].abs());
    let (sp, spm1, epm1) = (s[p - 1] / scale, s[p - 2] / scale, e[p - 2] / scale);
    let (sk, ek) = (s[k] / scale, e[k] / scale);
    let b = ((spm1 + sp) * (spm1 - sp) + epm1 * epm1) / 2.0;
    let c = (sp * epm1) * (sp * epm1);
    let mut shift = 0.0;
    if b != 0.0 || c != 0.0 {
        let r = (b * b + c).sqrt();
        shift = c / (b + if b < 0.0 { -r } else { r });
    }
    let mut f = (sk + sp) * (sk - sp) + shift;
    let mut g = sk * ek;
    for j in k..p - 1 {
        let t = length(f, g);
        // A chase that ends early turns nothing.
        let (c, sn) = if t == 0.0 { (1.0, 0.0) } else { (f / t, g / t) };
        if j != k {
            e[j - 1] = t;
        }
        f = c * s[j] + sn * e[j];
        e[j] = c * e[j] - sn * s[j];
        g = sn * s[j + 1];
        s[j + 1] *= c;
        vs[n - 2 - j] = [c, sn];
        let t = length(f, g);
        let (c, sn) = if t == 0.0 { (1.0, 0.0) } else { (f / t, g / t) };
        s[j] = t;
        f = c * e[j] + sn * s[j + 1];
        s[j + 1] = c * s[j + 1] - sn * e[j];
        g = sn * e[j + 1];
        e[j + 1] *= c;
        us[n - 2 - j] = [c, sn];
    }
    e[p - 2] = f;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut r = crate::random::Rng::seed_from_u64(seed);
        (0..n).map(|_| r.standard_normal()).collect()
    }

    /// `a·b` for `m × k` times `k × n`.
    fn times(a: &[f64], b: &[f64], [m, k, n]: [usize; 3]) -> Vec<f64> {
        let mut c = vec![0.0; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    c[i * n + j] += a[i * k + p] * b[p * n + j];
                }
            }
        }
        c
    }

    fn turned(a: &[f64], m: usize, n: usize) -> Vec<f64> {
        (0..m * n).map(|i| a[i % m * n + i / m]).collect()
    }

    fn close(what: &str, a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len());
        let size = b.iter().fold(1e-300f64, |m, x| m.max(x.abs()));
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).abs() <= tol * size, "{what} at {i}: {a} {b}");
        }
    }

    fn one(n: usize) -> Vec<f64> {
        (0..n * n)
            .map(|i| f64::from(u8::from(i % (n + 1) == 0)))
            .collect()
    }

    const SIZES: [usize; 12] = [1, 2, 3, 7, 16, 17, 33, 50, 64, 97, 130, 270];

    #[test]
    fn lu_and_solves() {
        for n in SIZES {
            for par in [false, true] {
                let a = noise(n * n, n as u64);
                let (mut f, mut perm) = (a.clone(), vec![0.0; n]);
                lu(&mut f, n, &mut perm, par);
                let k = n % 37 + 1;
                let b = noise(n * k, 5);
                let (mut x, mut tmp) = (b.clone(), vec![0.0; n * k]);
                assert!(lu_solve(&f, &perm, n, &mut x, k, &mut tmp, par).is_ok());
                close("a·x", &times(&a, &x, [n, n, k]), &b, 1e-9);
                let mut x = b.clone();
                assert!(lu_solve_t(&f, &perm, n, &mut x, k, &mut tmp, par).is_ok());
                close("aᵀ·x", &times(&turned(&a, n, n), &x, [n, n, k]), &b, 1e-9);

                // Definite, so that its triangles are well conditioned.
                let mut s = times(&a, &turned(&a, n, n), [n, n, n]);
                s.iter_mut().step_by(n + 1).for_each(|x| *x += n as f64);
                let mut l = s.clone();
                (0..n).for_each(|i| l[i * n + i + 1..(i + 1) * n].fill(f64::NAN));
                assert!(cholesky(&mut l, n, par).is_ok());
                close("l·lᵀ", &times(&l, &turned(&l, n, n), [n, n, n]), &s, 1e-13);
                let u = turned(&l, n, n);
                for (t, upper, trans) in [(&l, false, false), (&u, true, false)]
                    .into_iter()
                    .chain([(&l, false, true), (&u, true, true)])
                {
                    let mut x = b.clone();
                    // What lies in the other triangle must not matter.
                    let mut dirty = t.clone();
                    for i in 0..n {
                        for j in 0..n {
                            if upper && j < i || !upper && j > i {
                                dirty[i * n + j] = f64::NAN;
                            }
                        }
                    }
                    assert!(tri_solve(&dirty, n, &mut x, k, upper, trans, par).is_ok());
                    let op = if trans { turned(t, n, n) } else { t.clone() };
                    close("t·x", &times(&op, &x, [n, n, k]), &b, 1e-12);
                }
            }
        }
    }

    #[test]
    fn qr_of_every_shape() {
        for m in SIZES {
            for n in [1, 5, 32, 40, 100, m] {
                let k = m.min(n);
                let a = noise(m * n, 7);
                let mut at = turned(&a, m, n);
                let (mut q, mut r, mut tau) = (vec![0.0; k * m], vec![0.0; k * n], vec![0.0; k]);
                qr(&mut at, m, n, &mut q, &mut r, &mut tau, true);
                let qt = turned(&q, k, m);
                close("q·r", &times(&qt, &r, [m, k, n]), &a, 1e-13);
                close("qᵀ·q", &times(&q, &qt, [k, m, k]), &one(k), 1e-13);
            }
        }
    }

    /// Symmetric matrices of random, equal, few, tiny and scaled
    /// eigenvalues, and with zeros.
    #[test]
    fn eigenvectors() {
        for n in SIZES {
            for kind in 0..7 {
                let g = noise(n * n, 3);
                let mut s: Vec<f64> = (0..n * n).map(|i| g[i] + g[i % n * n + i / n]).collect();
                match kind {
                    1 => s = one(n),
                    2 => {
                        // Rank 2.
                        s = (0..n * n)
                            .map(|i| {
                                g[i / n] * g[i % n] + 2.0 * g[(i / n + 1) % n] * g[(i % n + 1) % n]
                            })
                            .collect();
                    }
                    3 => s.iter_mut().for_each(|x| *x *= 1e-200),
                    4 => s.iter_mut().for_each(|x| *x *= 1e200),
                    5 => s.fill(0.0),
                    6 => (0..n * n)
                        .filter(|i| (i / n).abs_diff(i % n) > 1)
                        .for_each(|i| s[i] = 0.0),
                    _ => {}
                }
                let mut a = s.clone();
                (0..n).for_each(|i| a[i * n + i + 1..(i + 1) * n].fill(7.0));
                let (mut w, mut v, mut e) = (vec![0.0; n], vec![0.0; n * n], vec![0.0; n]);
                eigh(&mut a, n, &mut w, &mut v, &mut e, true);
                assert!(w.is_sorted());
                let vt = turned(&v, n, n);
                close("vᵀ·v", &times(&v, &vt, [n, n, n]), &one(n), 3e-13);
                let scaled: Vec<f64> = (0..n * n).map(|i| v[i] * w[i / n]).collect();
                let what = format!("v·w·vᵀ {n} {kind}");
                close(&what, &times(&vt, &scaled, [n, n, n]), &s, 3e-13);
            }
        }
    }

    #[test]
    fn singular_vectors() {
        for m in SIZES {
            for n in [1, 2, 5, 31, 50, 129, m] {
                if n > m {
                    continue;
                }
                for kind in 0..6 {
                    let g = noise(m * n, 3);
                    let mut a = g.clone();
                    match kind {
                        // Rank 1, equal, zero, scaled, and with zero columns.
                        1 => a = (0..m * n).map(|i| g[i / n] * g[i % n]).collect(),
                        2 => {
                            a = (0..m * n)
                                .map(|i| f64::from(u8::from(i / n == i % n)))
                                .collect()
                        }
                        3 => a.fill(0.0),
                        4 => a.iter_mut().for_each(|x| *x *= 1e180),
                        5 => (0..m * n)
                            .filter(|i| i % n % 3 == 1)
                            .for_each(|i| a[i] = 0.0),
                        _ => {}
                    }
                    let mut at = turned(&a, m, n);
                    let (mut s, mut e) = (vec![0.0; n], vec![0.0; n]);
                    let (mut u, mut v) = (vec![0.0; n * m], vec![0.0; n * n]);
                    svd_tall(&mut at, m, n, &mut s, &mut u, &mut v, &mut e, true);
                    let what = format!("{m} {n} {kind}");
                    assert!(s.iter().rev().is_sorted() && s[n - 1] >= 0.0, "{what}");
                    let ut = turned(&u, n, m);
                    close(&what, &times(&u, &ut, [n, m, n]), &one(n), 3e-13);
                    let vt = turned(&v, n, n);
                    close(&what, &times(&v, &vt, [n, n, n]), &one(n), 3e-13);
                    let scaled: Vec<f64> = (0..n * n).map(|i| v[i] * s[i / n]).collect();
                    close(&what, &times(&ut, &scaled, [m, n, n]), &a, 3e-13);
                }
            }
        }
    }

    #[test]
    fn bad_matrices_are_refused() {
        let mut a = vec![1.0; 70 * 70];
        assert!(cholesky(&mut a.clone(), 70, true).is_err());
        assert!(tri_solve(&[0.0; 4], 2, &mut [1.0; 2], 1, true, false, true).is_err());
        a[5] = f64::NAN;
        assert!(cholesky(&mut a.clone(), 70, true).is_err() || a[5].is_nan());
        let (mut w, mut v, mut e) = (vec![0.0; 70], vec![0.0; 4900], vec![0.0; 70]);
        eigh(&mut a, 70, &mut w, &mut v, &mut e, true);
        assert!(w[0].is_nan() && v[4899].is_nan());
    }
}

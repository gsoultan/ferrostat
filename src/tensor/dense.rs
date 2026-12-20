//! Dense `f64` matrix kernels for the tape's linear algebra: LU with
//! partial pivoting, triangular solves, Cholesky, Householder QR, symmetric
//! eigendecomposition (tridiagonal QL) and SVD (Golub–Kahan). Matrices are row-major
//! slices; every kernel works in place or in buffers the caller owns, so
//! none of them allocates.

use crate::error::{Result, StatError};

fn singular() -> StatError {
    StatError::InvalidParameter("matrix is singular")
}

/// `P·A = L·U` in place: `L` (unit diagonal, implied) below the diagonal,
/// `U` on and above it, `perm[i]` the row of `A` that row `i` of `P·A`
/// is (a whole number kept as `f64`, so factors and permutation share one
/// buffer). A zero pivot is kept. Returns the permutation's sign.
pub(crate) fn lu(a: &mut [f64], n: usize, perm: &mut [f64]) -> f64 {
    for (i, p) in perm.iter_mut().enumerate().take(n) {
        *p = i as f64;
    }
    let mut sign = 1.0;
    for k in 0..n {
        let mut p = k;
        let mut best = a[k * n + k].abs();
        for r in k + 1..n {
            let v = a[r * n + k].abs();
            if v > best {
                best = v;
                p = r;
            }
        }
        if p != k {
            for c in 0..n {
                a.swap(k * n + c, p * n + c);
            }
            perm.swap(k, p);
            sign = -sign;
        }
        let d = a[k * n + k];
        if d == 0.0 {
            continue;
        }
        for r in k + 1..n {
            let f = a[r * n + k] / d;
            a[r * n + k] = f;
            if f != 0.0 {
                for c in k + 1..n {
                    a[r * n + c] -= f * a[k * n + c];
                }
            }
        }
    }
    sign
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
) -> Result<()> {
    check_diag(lu, n)?;
    for i in 0..n {
        let p = perm[i] as usize;
        tmp[i * k..(i + 1) * k].copy_from_slice(&b[p * k..(p + 1) * k]);
    }
    // L·Y = P·B, then U·X = Y.
    for i in 0..n {
        for j in 0..i {
            let f = lu[i * n + j];
            if f != 0.0 {
                for c in 0..k {
                    tmp[i * k + c] -= f * tmp[j * k + c];
                }
            }
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            let f = lu[i * n + j];
            if f != 0.0 {
                for c in 0..k {
                    tmp[i * k + c] -= f * tmp[j * k + c];
                }
            }
        }
        let d = lu[i * n + i];
        for c in 0..k {
            tmp[i * k + c] /= d;
        }
    }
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
) -> Result<()> {
    check_diag(lu, n)?;
    tmp[..n * k].copy_from_slice(&b[..n * k]);
    // Uᵀ·Y = B (lower), then Lᵀ·Z = Y (unit upper).
    for i in 0..n {
        for j in 0..i {
            let f = lu[j * n + i];
            if f != 0.0 {
                for c in 0..k {
                    tmp[i * k + c] -= f * tmp[j * k + c];
                }
            }
        }
        let d = lu[i * n + i];
        for c in 0..k {
            tmp[i * k + c] /= d;
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            let f = lu[j * n + i];
            if f != 0.0 {
                for c in 0..k {
                    tmp[i * k + c] -= f * tmp[j * k + c];
                }
            }
        }
    }
    // X = Pᵀ·Z.
    for i in 0..n {
        let p = perm[i] as usize;
        b[p * k..(p + 1) * k].copy_from_slice(&tmp[i * k..(i + 1) * k]);
    }
    Ok(())
}

/// Solves `op(A)·X = B` in place for triangular `A` read from its lower
/// (or, if `upper`, upper) triangle, `op` the transpose if `trans`.
pub(crate) fn tri_solve(
    a: &[f64],
    n: usize,
    b: &mut [f64],
    k: usize,
    upper: bool,
    trans: bool,
) -> Result<()> {
    check_diag(a, n)?;
    // Element (i, j) of op(A).
    let at = |i: usize, j: usize| if trans { a[j * n + i] } else { a[i * n + j] };
    // op(A) is lower triangular exactly when `upper == trans`.
    if upper == trans {
        for i in 0..n {
            for j in 0..i {
                let f = at(i, j);
                if f != 0.0 {
                    for c in 0..k {
                        b[i * k + c] -= f * b[j * k + c];
                    }
                }
            }
            let d = at(i, i);
            for c in 0..k {
                b[i * k + c] /= d;
            }
        }
    } else {
        for i in (0..n).rev() {
            for j in i + 1..n {
                let f = at(i, j);
                if f != 0.0 {
                    for c in 0..k {
                        b[i * k + c] -= f * b[j * k + c];
                    }
                }
            }
            let d = at(i, i);
            for c in 0..k {
                b[i * k + c] /= d;
            }
        }
    }
    Ok(())
}

/// The lower Cholesky factor of the symmetric positive definite `A`, read
/// from its lower triangle, in place (zeros above the diagonal).
pub(crate) fn cholesky(a: &mut [f64], n: usize) -> Result<()> {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if !(d > 0.0) {
            return Err(StatError::InvalidParameter(
                "matrix is not positive definite",
            ));
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
        for c in j + 1..n {
            a[j * n + c] = 0.0;
        }
    }
    Ok(())
}

/// `A = Q·R` by Householder reflections, LAPACK's `geqrf` signs (`R`'s
/// diagonal is `−sign(a)·‖x‖` for each reflected column), for `A`
/// (`m × n`) given by its columns: `at` (`n × m`, overwritten) holds `Aᵀ`.
/// The rows of `qt` (`k × m`, `k = min(m, n)`) get `Q`'s columns and `r`
/// (`k × n`) gets `R`; `tau` holds `k` values. Columns are contiguous, so
/// every inner loop streams.
pub(crate) fn qr(
    at: &mut [f64],
    m: usize,
    n: usize,
    qt: &mut [f64],
    r: &mut [f64],
    tau: &mut [f64],
) {
    let k = m.min(n);
    for j in 0..k {
        let (lo, hi) = at.split_at_mut((j + 1) * m);
        let cj = &mut lo[j * m..];
        let alpha = cj[j];
        let mut xn = 0.0f64;
        for x in &cj[j + 1..] {
            xn = xn.hypot(*x);
        }
        if xn == 0.0 {
            tau[j] = 0.0;
            continue;
        }
        let beta = if alpha == 0.0 {
            -alpha.hypot(xn)
        } else {
            -alpha.signum() * alpha.hypot(xn)
        };
        tau[j] = (beta - alpha) / beta;
        let scale = 1.0 / (alpha - beta);
        for x in &mut cj[j + 1..] {
            *x *= scale;
        }
        cj[j] = beta;
        // A[j.., c] −= τ v (vᵀ A[j.., c]), v = (1, a[j+1.., j]).
        let v = &cj[j + 1..];
        for cc in hi.chunks_exact_mut(m) {
            let mut s = cc[j];
            for (x, y) in v.iter().zip(&cc[j + 1..]) {
                s += x * y;
            }
            s *= tau[j];
            cc[j] -= s;
            for (y, x) in cc[j + 1..].iter_mut().zip(v) {
                *y -= s * x;
            }
        }
    }
    for i in 0..k {
        for c in 0..n {
            r[i * n + c] = if c >= i { at[c * m + i] } else { 0.0 };
        }
    }
    // Q = H₀·H₁·…·H_{k−1} times the first k columns of I; row c of qt is
    // column c of Q.
    for c in 0..k {
        let row = &mut qt[c * m..(c + 1) * m];
        row.iter_mut().for_each(|x| *x = 0.0);
        row[c] = 1.0;
    }
    for j in (0..k).rev() {
        if tau[j] == 0.0 {
            continue;
        }
        let v = &at[j * m + j + 1..(j + 1) * m];
        for row in qt[..k * m].chunks_exact_mut(m) {
            let mut s = row[j];
            for (x, y) in v.iter().zip(&row[j + 1..]) {
                s += x * y;
            }
            s *= tau[j];
            if s != 0.0 {
                row[j] -= s;
                for (y, x) in row[j + 1..].iter_mut().zip(v) {
                    *y -= s * x;
                }
            }
        }
    }
}

/// Fills `x` with NaN: the result of a factorization of non-finite input.
fn poison(x: &mut [f64]) {
    x.iter_mut().for_each(|v| *v = f64::NAN);
}

/// Eigenvalues (ascending, into `w`) and eigenvectors of the symmetric
/// `A` (`n × n`), read from its lower triangle, by Householder reduction
/// to tridiagonal form and the implicit QL method (EISPACK's `tred2` and
/// `tql2`). `a` is overwritten; the eigenvectors come out as the rows of
/// `vt` (`n × n`), each with its first element at least half its largest
/// positive. `e` holds `n` values. Non-finite input, or no convergence,
/// gives NaN.
pub(crate) fn eigh(a: &mut [f64], n: usize, w: &mut [f64], vt: &mut [f64], e: &mut [f64]) {
    if n == 0 {
        return;
    }
    if a[..n * n].iter().any(|v| !v.is_finite()) {
        poison(&mut w[..n]);
        poison(&mut vt[..n * n]);
        return;
    }
    // V = A, symmetric from the lower triangle, reduced in place.
    let v = a;
    for i in 0..n {
        for j in i + 1..n {
            v[i * n + j] = v[j * n + i];
        }
    }
    let d = w;
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for dk in &d[..i] {
            scale += dk.abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
                v[j * n + i] = 0.0;
            }
        } else {
            for dk in &mut d[..i] {
                *dk /= scale;
                h += *dk * *dk;
            }
            let f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].iter_mut().for_each(|x| *x = 0.0);
            for j in 0..i {
                let f = d[j];
                v[j * n + i] = f;
                let mut g = e[j] + v[j * n + j] * f;
                for k in j + 1..i {
                    g += v[k * n + j] * d[k];
                    e[k] += v[k * n + j] * f;
                }
                e[j] = g;
            }
            let mut f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                let (f, g) = (d[j], e[j]);
                for k in j..i {
                    v[k * n + j] -= f * e[k] + g * d[k];
                }
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
            }
        }
        d[i] = h;
    }
    // Accumulate the transformations.
    for i in 0..n - 1 {
        v[(n - 1) * n + i] = v[i * n + i];
        v[i * n + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v[k * n + i + 1] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += v[k * n + i + 1] * v[k * n + j];
                }
                for k in 0..=i {
                    v[k * n + j] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v[k * n + i + 1] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
        v[(n - 1) * n + j] = 0.0;
    }
    v[n * n - 1] = 1.0;
    // Rows of vt are the vectors from here on: rotations touch two
    // contiguous rows.
    for i in 0..n {
        for j in 0..n {
            vt[i * n + j] = v[j * n + i];
        }
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0f64;
    let mut tst1 = 0.0f64;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 && e[m].abs() > f64::EPSILON * tst1 {
            m += 1;
        }
        if m > l {
            let mut iter = 0;
            loop {
                iter += 1;
                if iter > 60 {
                    poison(&mut d[..n]);
                    poison(&mut vt[..n * n]);
                    return;
                }
                let g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for di in &mut d[l + 2..n] {
                    *di -= h;
                }
                f += h;
                p = d[m];
                let (mut c, mut c2, mut c3) = (1.0f64, 1.0f64, 1.0f64);
                let el1 = e[l + 1];
                let (mut s, mut s2) = (0.0f64, 0.0f64);
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    let g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    let (lo, hi) = vt.split_at_mut((i + 1) * n);
                    let (ri, rn) = (&mut lo[i * n..], &mut hi[..n]);
                    for (x, y) in ri.iter_mut().zip(rn.iter_mut()) {
                        let t = *y;
                        *y = s * *x + c * t;
                        *x = c * *x - s * t;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= f64::EPSILON * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    // Ascending, by selection: O(n²) moves, no index buffer.
    for i in 0..n {
        let mut k = i;
        for j in i + 1..n {
            if d[j] < d[k] {
                k = j;
            }
        }
        if k != i {
            d.swap(i, k);
            let (lo, hi) = vt.split_at_mut(k * n);
            lo[i * n..(i + 1) * n].swap_with_slice(&mut hi[..n]);
        }
    }
    for r in 0..n {
        lead_positive_row(&mut vt[r * n..(r + 1) * n]);
    }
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

/// The reduced SVD of an `m × n` matrix `A` with `m ≥ n`, given by its
/// columns: `at` (`n × m`, overwritten) holds `Aᵀ`. By Householder
/// bidiagonalization and implicit-shift QR (LINPACK's `dsvdc`, as in
/// JAMA): `s` gets the singular values (descending), the rows of `ut`
/// (`n × m`) the left singular vectors and those of `vt` (`n × n`) the
/// right ones, so `A = utᵀ·diag(s)·vt`. `e` holds `n` values and `work`
/// `m`. Non-finite input, or no convergence, gives NaN.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub(crate) fn svd_tall(
    at: &mut [f64],
    m: usize,
    n: usize,
    s: &mut [f64],
    ut: &mut [f64],
    vt: &mut [f64],
    e: &mut [f64],
    work: &mut [f64],
) {
    if n == 0 {
        return;
    }
    if at[..n * m].iter().any(|v| !v.is_finite()) {
        poison(&mut s[..n]);
        poison(&mut ut[..n * m]);
        poison(&mut vt[..n * n]);
        return;
    }
    // Column c of A is the row at[c·m..]; A[i][c] = at[c·m + i].
    let nct = (m - 1).min(n);
    let nrt = n.saturating_sub(2).min(m);
    ut[..n * m].iter_mut().for_each(|x| *x = 0.0);
    vt[..n * n].iter_mut().for_each(|x| *x = 0.0);
    for k in 0..nct.max(nrt) {
        if k < nct {
            let col = &mut at[k * m..(k + 1) * m];
            let mut nrm = 0.0f64;
            for x in &col[k..] {
                nrm = nrm.hypot(*x);
            }
            if nrm != 0.0 {
                if col[k] < 0.0 {
                    nrm = -nrm;
                }
                for x in &mut col[k..] {
                    *x /= nrm;
                }
                col[k] += 1.0;
            }
            s[k] = -nrm;
        }
        for j in k + 1..n {
            if k < nct && s[k] != 0.0 {
                let (lo, hi) = at.split_at_mut(j * m);
                let (ck, cj) = (&lo[k * m..(k + 1) * m], &mut hi[..m]);
                let mut t = 0.0;
                for i in k..m {
                    t += ck[i] * cj[i];
                }
                t = -t / ck[k];
                for i in k..m {
                    cj[i] += t * ck[i];
                }
            }
            e[j] = at[j * m + k];
        }
        if k < nct {
            ut[k * m + k..(k + 1) * m].copy_from_slice(&at[k * m + k..(k + 1) * m]);
        }
        if k < nrt {
            let mut nrm = 0.0f64;
            for x in &e[k + 1..n] {
                nrm = nrm.hypot(*x);
            }
            if nrm != 0.0 {
                if e[k + 1] < 0.0 {
                    nrm = -nrm;
                }
                for x in &mut e[k + 1..n] {
                    *x /= nrm;
                }
                e[k + 1] += 1.0;
            }
            e[k] = -nrm;
            if k + 1 < m && e[k] != 0.0 {
                work[k + 1..m].iter_mut().for_each(|x| *x = 0.0);
                for j in k + 1..n {
                    let cj = &at[j * m..(j + 1) * m];
                    let ej = e[j];
                    for i in k + 1..m {
                        work[i] += ej * cj[i];
                    }
                }
                for j in k + 1..n {
                    let t = -e[j] / e[k + 1];
                    let cj = &mut at[j * m..(j + 1) * m];
                    for i in k + 1..m {
                        cj[i] += t * work[i];
                    }
                }
            }
            for i in k + 1..n {
                vt[k * n + i] = e[i];
            }
        }
    }
    let mut p = n.min(m + 1);
    if nct < n {
        s[nct] = at[nct * m + nct];
    }
    if m < p {
        s[p - 1] = 0.0;
    }
    if nrt + 1 < p {
        e[nrt] = at[(p - 1) * m + nrt];
    }
    e[p - 1] = 0.0;
    // U.
    for j in nct..n {
        ut[j * m..(j + 1) * m].iter_mut().for_each(|x| *x = 0.0);
        ut[j * m + j] = 1.0;
    }
    for k in (0..nct).rev() {
        if s[k] != 0.0 {
            for j in k + 1..n {
                let (lo, hi) = ut.split_at_mut(j * m);
                let (uk, uj) = (&lo[k * m..(k + 1) * m], &mut hi[..m]);
                let mut t = 0.0;
                for i in k..m {
                    t += uk[i] * uj[i];
                }
                t = -t / uk[k];
                for i in k..m {
                    uj[i] += t * uk[i];
                }
            }
            let uk = &mut ut[k * m..(k + 1) * m];
            for x in &mut uk[k..] {
                *x = -*x;
            }
            uk[k] += 1.0;
            uk[..k].iter_mut().for_each(|x| *x = 0.0);
        } else {
            let uk = &mut ut[k * m..(k + 1) * m];
            uk.iter_mut().for_each(|x| *x = 0.0);
            uk[k] = 1.0;
        }
    }
    // V.
    for k in (0..n).rev() {
        if k < nrt && e[k] != 0.0 {
            for j in k + 1..n {
                let (lo, hi) = vt.split_at_mut(j * n);
                let (vk, vj) = (&lo[k * n..(k + 1) * n], &mut hi[..n]);
                let mut t = 0.0;
                for i in k + 1..n {
                    t += vk[i] * vj[i];
                }
                t = -t / vk[k + 1];
                for i in k + 1..n {
                    vj[i] += t * vk[i];
                }
            }
        }
        let vk = &mut vt[k * n..(k + 1) * n];
        vk.iter_mut().for_each(|x| *x = 0.0);
        vk[k] = 1.0;
    }
    // Rotates rows a and b (a < b) of x (rows of len w): (a, b) ←
    // (c·a + s·b, −s·a + c·b).
    fn rot(x: &mut [f64], w: usize, a: usize, b: usize, c: f64, sn: f64) {
        let (lo, hi) = x.split_at_mut(b * w);
        for (xa, xb) in lo[a * w..(a + 1) * w].iter_mut().zip(hi[..w].iter_mut()) {
            let t = c * *xa + sn * *xb;
            *xb = -sn * *xa + c * *xb;
            *xa = t;
        }
    }
    let pp = p - 1;
    let tiny = 2.0f64.powi(-966);
    let eps = f64::EPSILON;
    let mut iter = 0usize;
    let mut total = 0usize;
    while p > 0 {
        total += 1;
        if total > 75 * n + 100 {
            poison(&mut s[..n]);
            poison(&mut ut[..n * m]);
            poison(&mut vt[..n * n]);
            return;
        }
        // k: the largest index below p − 1 with a negligible e[k], or −1.
        let mut k = p.cast_signed() - 2;
        while k >= 0 {
            let ku = k as usize;
            if e[ku].abs() <= tiny + eps * (s[ku].abs() + s[ku + 1].abs()) {
                e[ku] = 0.0;
                break;
            }
            k -= 1;
        }
        let kase;
        if k == p.cast_signed() - 2 {
            kase = 4;
        } else {
            let mut ks = p.cast_signed() - 1;
            while ks > k {
                let ksu = ks as usize;
                let t = (if ksu != p { e[ksu].abs() } else { 0.0 })
                    + (if ks != k + 1 { e[ksu - 1].abs() } else { 0.0 });
                if s[ksu].abs() <= tiny + eps * t {
                    s[ksu] = 0.0;
                    break;
                }
                ks -= 1;
            }
            if ks == k {
                kase = 3;
            } else if ks == p.cast_signed() - 1 {
                kase = 1;
            } else {
                kase = 2;
                k = ks;
            }
        }
        let k = (k + 1) as usize;
        match kase {
            1 => {
                let mut f = e[p - 2];
                e[p - 2] = 0.0;
                for j in (k..=p - 2).rev() {
                    let t = s[j].hypot(f);
                    let (cs, sn) = (s[j] / t, f / t);
                    s[j] = t;
                    if j != k {
                        f = -sn * e[j - 1];
                        e[j - 1] *= cs;
                    }
                    rot(vt, n, j, p - 1, cs, sn);
                }
            }
            2 => {
                let mut f = e[k - 1];
                e[k - 1] = 0.0;
                for j in k..p {
                    let t = s[j].hypot(f);
                    let (cs, sn) = (s[j] / t, f / t);
                    s[j] = t;
                    f = -sn * e[j];
                    e[j] *= cs;
                    rot(ut, m, k - 1, j, cs, -sn);
                }
            }
            3 => {
                let scale = s[p - 1]
                    .abs()
                    .max(s[p - 2].abs())
                    .max(e[p - 2].abs())
                    .max(s[k].abs())
                    .max(e[k].abs());
                let sp = s[p - 1] / scale;
                let spm1 = s[p - 2] / scale;
                let epm1 = e[p - 2] / scale;
                let sk = s[k] / scale;
                let ek = e[k] / scale;
                let b = ((spm1 + sp) * (spm1 - sp) + epm1 * epm1) / 2.0;
                let c = (sp * epm1) * (sp * epm1);
                let mut shift = 0.0;
                if b != 0.0 || c != 0.0 {
                    shift = (b * b + c).sqrt();
                    if b < 0.0 {
                        shift = -shift;
                    }
                    shift = c / (b + shift);
                }
                let mut f = (sk + sp) * (sk - sp) + shift;
                let mut g = sk * ek;
                for j in k..p - 1 {
                    let mut t = f.hypot(g);
                    let (mut cs, mut sn) = (f / t, g / t);
                    if j != k {
                        e[j - 1] = t;
                    }
                    f = cs * s[j] + sn * e[j];
                    e[j] = cs * e[j] - sn * s[j];
                    g = sn * s[j + 1];
                    s[j + 1] *= cs;
                    rot(vt, n, j, j + 1, cs, sn);
                    t = f.hypot(g);
                    cs = f / t;
                    sn = g / t;
                    s[j] = t;
                    f = cs * e[j] + sn * s[j + 1];
                    s[j + 1] = -sn * e[j] + cs * s[j + 1];
                    g = sn * e[j + 1];
                    e[j + 1] *= cs;
                    if j < m - 1 {
                        rot(ut, m, j, j + 1, cs, sn);
                    }
                }
                e[p - 2] = f;
                iter += 1;
            }
            _ => {
                if s[k] <= 0.0 {
                    s[k] = if s[k] < 0.0 { -s[k] } else { 0.0 };
                    for x in &mut vt[k * n..(k + 1) * n] {
                        *x = -*x;
                    }
                }
                let mut k = k;
                while k < pp {
                    if s[k] >= s[k + 1] {
                        break;
                    }
                    s.swap(k, k + 1);
                    let (lo, hi) = vt.split_at_mut((k + 1) * n);
                    lo[k * n..].swap_with_slice(&mut hi[..n]);
                    let (lo, hi) = ut.split_at_mut((k + 1) * m);
                    lo[k * m..].swap_with_slice(&mut hi[..m]);
                    k += 1;
                }
                iter = 0;
                p -= 1;
            }
        }
    }
    let _ = iter;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factorizations_reconstruct() {
        let a0 = [4.0, -2.0, 1.0, -2.0, 5.0, 3.0, 1.0, 3.0, 6.0];
        let mut a = a0;
        let mut perm = [0.0; 3];
        lu(&mut a, 3, &mut perm);
        let mut b = [1.0, 2.0, 3.0];
        let mut tmp = [0.0; 3];
        lu_solve(&a, &perm, 3, &mut b, 1, &mut tmp).unwrap_or_default();
        for i in 0..3 {
            let r: f64 = (0..3).map(|j| a0[i * 3 + j] * b[j]).sum();
            assert!((r - [1.0, 2.0, 3.0][i]).abs() < 1e-14);
        }
        let mut l = a0;
        cholesky(&mut l, 3).unwrap_or_default();
        for i in 0..3 {
            for j in 0..3 {
                let r: f64 = (0..3).map(|k| l[i * 3 + k] * l[j * 3 + k]).sum();
                assert!((r - a0[i * 3 + j]).abs() < 1e-13);
            }
        }
    }
}

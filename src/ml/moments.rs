//! Column means and scatter matrices, in parallel and deterministic.

use super::{par, try_vec};
use crate::error::Result;
use crate::linalg::Matrix;

/// The mean of each column, from fixed blocks of rows summed in order and
/// refined by a second pass over the deviations (so the rounding of the
/// first pass does not remain).
pub(crate) fn column_means(x: &Matrix) -> Result<Vec<f64>> {
    let (n, d) = x.shape();
    let count = par::block_count(n, d);
    let mut states = Vec::with_capacity(count);
    for _ in 0..count {
        states.push(try_vec(d, 0.0)?);
    }
    par::blocks(&mut states, n, d, |range, s| {
        for i in range {
            for (a, v) in s.iter_mut().zip(x.row(i)) {
                *a += v;
            }
        }
    });
    let nf = n.max(1) as f64;
    let mut mean = try_vec(d, 0.0)?;
    for s in &states {
        for (m, v) in mean.iter_mut().zip(s) {
            *m += v;
        }
    }
    mean.iter_mut().for_each(|m| *m /= nf);
    states
        .iter_mut()
        .for_each(|s| s.iter_mut().for_each(|v| *v = 0.0));
    let m0 = &mean;
    par::blocks(&mut states, n, d, |range, s| {
        for i in range {
            for ((a, v), m) in s.iter_mut().zip(x.row(i)).zip(m0) {
                *a += v - m;
            }
        }
    });
    let mut corr = try_vec(d, 0.0)?;
    for s in &states {
        for (c, v) in corr.iter_mut().zip(s) {
            *c += v;
        }
    }
    for (m, c) in mean.iter_mut().zip(&corr) {
        *m += c / nf;
    }
    Ok(mean)
}

/// `Σᵢ (xᵢ − mean)(xᵢ − mean)ᵀ`, the scatter matrix (`n − 1` times the
/// sample covariance).
pub(crate) fn scatter(x: &Matrix, mean: &[f64]) -> Result<Matrix> {
    let (n, d) = x.shape();
    let state_len = d.saturating_mul(d).saturating_add(d);
    let count = par::block_count(n, state_len);
    let mut states = Vec::with_capacity(count);
    for _ in 0..count {
        states.push((Matrix::try_zeros(d, d)?, try_vec(d, 0.0)?));
    }
    par::blocks(&mut states, n, d * d / 2 + d, |range, (g, c)| {
        for i in range {
            for ((ci, v), m) in c.iter_mut().zip(x.row(i)).zip(mean) {
                *ci = v - m;
            }
            for a in 0..d {
                let ca = c[a];
                if ca == 0.0 {
                    continue;
                }
                for (gab, cb) in g.row_mut(a)[a..].iter_mut().zip(&c[a..]) {
                    *gab += ca * cb;
                }
            }
        }
    });
    let mut out = Matrix::try_zeros(d, d)?;
    for (g, _) in &states {
        for (o, v) in out.as_mut_slice().iter_mut().zip(g.as_slice()) {
            *o += v;
        }
    }
    for a in 0..d {
        for b in 0..a {
            out[(a, b)] = out[(b, a)];
        }
    }
    Ok(out)
}

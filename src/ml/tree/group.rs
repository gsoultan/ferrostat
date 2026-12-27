//! Boosting one model across processes from shared sums, as XGBoost and
//! LightGBM train across machines.

use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::try_vec;

/// Several processes, usually on different machines, that boost one model
/// together, each from its own share of the rows: every member sums its
/// rows' gradients into histograms, the group adds them up, and every
/// member grows the very same tree from the sums. The model is the one a
/// single process would boost from all the rows, whatever the number of
/// members: up to the rounding of sums added in another order for tables of
/// up to 16,384 rows, and one that predicts as well for larger ones, whose
/// gradients are rounded and sampled at random.
///
/// [`TcpGroup`](crate::ml::TcpGroup) links members over a network.
/// Implement [`sum`](Self::sum) to use another link (MPI, a parameter
/// server, threads).
pub trait Group: Sync {
    /// This member's place in the group, from 0.
    fn rank(&self) -> usize;
    /// How many members the group has.
    fn size(&self) -> usize;
    /// Replaces `v` with the element-wise sum of every member's `v`. Every
    /// member calls it the same number of times, in the same order, with
    /// the same length, and gets the same sums back. An error ends the
    /// fit with it; whatever carries the sums should then stop the other
    /// members too, so none waits forever.
    fn sum(&self, v: &mut [f64]) -> Result<()>;
    /// The same for whole numbers, whose sums the caller keeps within
    /// `i32`. By default they go through [`sum`](Self::sum); a link that can
    /// add them itself sends half the bytes.
    fn sum_whole(&self, v: &mut [i32]) -> Result<()> {
        let mut wide = try_vec(v.len(), 0.0)?;
        for (w, v) in wide.iter_mut().zip(&*v) {
            *w = f64::from(*v);
        }
        self.sum(&mut wide)?;
        for (v, w) in v.iter_mut().zip(&wide) {
            *v = *w as i32;
        }
        Ok(())
    }
}

const TOO_LARGE: StatError = StatError::InvalidParameter("allocation too large");

/// Sums shared through an optional group: without one, every sum is this
/// process's own.
#[derive(Clone, Copy)]
pub(crate) struct Shared<'a>(pub Option<&'a dyn Group>);

impl Shared<'_> {
    pub fn on(self) -> bool {
        self.0.is_some()
    }

    /// Adds `v` up across the group.
    pub fn sum(self, v: &mut [f64]) -> Result<()> {
        match self.0 {
            Some(g) if !v.is_empty() => g.sum(v),
            _ => Ok(()),
        }
    }

    /// This member's place in the group.
    pub fn rank(self) -> usize {
        self.0.map_or(0, |g| g.rank())
    }

    /// Members in the group.
    pub fn size(self) -> usize {
        self.0.map_or(1, |g| g.size().max(1))
    }

    /// Adds whole numbers up across the group.
    pub fn sum_whole(self, v: &mut [i32]) -> Result<()> {
        match self.0 {
            Some(g) if !v.is_empty() => g.sum_whole(v),
            _ => Ok(()),
        }
    }

    /// The group's rows, of which this member has `n`.
    pub fn rows(self, n: usize) -> Result<usize> {
        let mut v = [n as f64];
        self.sum(&mut v)?;
        Ok(v[0].round() as usize)
    }

    /// Replaces each value by the largest that a member has there.
    pub fn most(self, v: &mut [f64]) -> Result<()> {
        let Some(g) = self.0 else { return Ok(()) };
        let mut all = try_vec(v.len().saturating_mul(g.size()), 0.0)?;
        if let Some(own) = all.chunks_exact_mut(v.len().max(1)).nth(g.rank()) {
            own.copy_from_slice(v);
        }
        self.sum(&mut all)?;
        v.fill(f64::NEG_INFINITY);
        for part in all.chunks_exact(v.len().max(1)) {
            for (v, p) in v.iter_mut().zip(part) {
                *v = v.max(*p);
            }
        }
        Ok(())
    }

    /// Up to `most` rows of the group's table and their targets, spread
    /// evenly over all members' rows.
    pub fn sample(self, x: &Matrix, y: &[f64], most: usize) -> Result<(Matrix, Vec<f64>)> {
        let Some(g) = self.0 else {
            return Ok((x.clone(), y.to_vec()));
        };
        let (n, d) = x.shape();
        let mut lens = try_vec(g.size(), 0.0)?;
        if let Some(l) = lens.get_mut(g.rank()) {
            *l = n as f64;
        }
        self.sum(&mut lens)?;
        let lens: Vec<usize> = lens.iter().map(|v| v.round() as usize).collect();
        let all: usize = lens.iter().sum();
        // How many rows a member with `n` gives.
        let part = |n: usize| {
            if all <= most {
                n
            } else {
                ((n as u128 * most as u128 / all as u128) as usize).clamp(1, n)
            }
        };
        let from: usize = lens.iter().take(g.rank()).map(|&n| part(n)).sum();
        let total: usize = lens.iter().map(|&n| part(n)).sum();
        let (w, own) = (d + 1, part(n));
        let mut rows = try_vec(total.checked_mul(w).ok_or(TOO_LARGE)?, 0.0)?;
        // A missing value would make the sums of others missing too.
        let holes = total * d;
        let mut miss = try_vec(holes, 0i32)?;
        for (j, row) in rows.chunks_exact_mut(w).skip(from).take(own).enumerate() {
            let i = (j as u128 * n as u128 / own as u128) as usize;
            for (c, (o, &v)) in row.iter_mut().zip(x.row(i)).enumerate() {
                if v.is_nan() {
                    miss[(from + j) * d + c] = 1;
                } else {
                    *o = v;
                }
            }
            row[d] = y[i];
        }
        self.sum(&mut rows)?;
        self.sum_whole(&mut miss)?;
        let mut data = try_vec(holes, 0.0)?;
        let mut targets = try_vec(total, 0.0)?;
        for (((out, y), row), miss) in data
            .chunks_exact_mut(d.max(1))
            .zip(&mut targets)
            .zip(rows.chunks_exact(w))
            .zip(miss.chunks_exact(d.max(1)))
        {
            for ((o, &v), &m) in out.iter_mut().zip(row).zip(miss) {
                *o = if m > 0 { f64::NAN } else { v };
            }
            *y = row[d];
        }
        Ok((Matrix::from_vec(total, d, data)?, targets))
    }

    /// Replaces `v` with member 0's.
    pub fn broadcast(self, v: &mut [f64]) -> Result<()> {
        if let Some(g) = self.0 {
            if g.rank() != 0 {
                v.iter_mut().for_each(|x| *x = 0.0);
            }
            g.sum(v)?;
        }
        Ok(())
    }

    /// The largest of the members' `mine`.
    pub fn max(self, mine: usize) -> Result<usize> {
        let Some(g) = self.0 else { return Ok(mine) };
        let mut v = vec![0.0; g.size()];
        if let Some(s) = v.get_mut(g.rank()) {
            *s = mine as f64;
        }
        g.sum(&mut v)?;
        Ok(v.iter()
            .map(|x| x.round().max(0.0) as usize)
            .max()
            .unwrap_or(mine))
    }
}

impl std::fmt::Debug for Shared<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.on() {
            "Shared(group)"
        } else {
            "Shared(none)"
        })
    }
}

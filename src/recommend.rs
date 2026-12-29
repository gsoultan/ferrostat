//! Recommendations by matrix factorization with alternating least squares:
//! for clicks, views and purchases as Hu, Koren and Volinsky (2008) do
//! (implicit feedback), and for ratings with Zhou et al.'s weighted-λ
//! regularization (explicit feedback).
//!
//! Users and items are numbered from 0. Each gets `factors` numbers, and
//! the score of an item for a user is the dot product of theirs (plus the
//! mean rating for ratings).
//!
//! ```
//! use ferrostat::recommend::Als;
//! use ferrostat::random::Rng;
//!
//! // Users 0 and 1 like items 0 and 1; users 2 and 3 like items 2 and 3.
//! let users = [0, 0, 1, 1, 2, 2, 3, 3, 0];
//! let items = [0, 1, 0, 1, 2, 3, 2, 3, 0];
//! let values = [1.0; 9];
//! let m = Als::new(4).fit(4, 4, &users, &items, &values, &mut Rng::seed_from_u64(1)).unwrap();
//! assert!(m.score(0, 1).unwrap() > m.score(0, 3).unwrap());
//! assert_eq!(m.recommend(1, 1, &[]).unwrap(), vec![0]);
//! ```

use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{par, try_vec};
use crate::random::Rng;
use crate::watch::Steps;

/// Alternating least squares matrix factorization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Als {
    factors: usize,
    iterations: usize,
    l2: f64,
    alpha: f64,
    ratings: bool,
}

impl Als {
    /// `factors` numbers per user and item (mimir's default is 32), 15
    /// iterations, `l2 = 0.1`, `alpha = 10`, implicit feedback.
    pub fn new(factors: usize) -> Self {
        Self {
            factors,
            iterations: 15,
            l2: 0.1,
            alpha: 10.0,
            ratings: false,
        }
    }

    /// Passes over users and items.
    pub fn iterations(mut self, n: usize) -> Self {
        self.iterations = n;
        self
    }

    /// The penalty on the factors.
    pub fn l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }

    /// For implicit feedback, how much more an event counts than its
    /// absence, per unit of value: confidence `1 + alpha·value`.
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Reads values as ratings to predict (explicit feedback) instead of
    /// amounts of interaction.
    pub fn ratings(mut self, on: bool) -> Self {
        self.ratings = on;
        self
    }

    /// Learns factors for `n_users × n_items` from events: user `users[e]`
    /// did `values[e]` with item `items[e]`. Several events of one pair add
    /// up. `rng` draws the starting factors.
    pub fn fit(
        &self,
        n_users: usize,
        n_items: usize,
        users: &[usize],
        items: &[usize],
        values: &[f64],
        rng: &mut Rng,
    ) -> Result<FittedAls> {
        let k = self.factors;
        if !(1..=1024).contains(&k) || self.iterations == 0 {
            return Err(StatError::InvalidParameter(
                "factors must be in 1..=1024 and iterations >= 1",
            ));
        }
        if !(self.l2 > 0.0 && self.l2.is_finite()) || !(self.alpha > 0.0 && self.alpha.is_finite())
        {
            return Err(StatError::InvalidParameter("l2 and alpha must be > 0"));
        }
        if n_users == 0 || n_items == 0 || users.is_empty() {
            return Err(StatError::EmptyInput);
        }
        for len in [items.len(), values.len()] {
            if len != users.len() {
                return Err(StatError::DimensionMismatch {
                    expected: users.len(),
                    found: len,
                });
            }
        }
        if n_users > u32::MAX as usize || n_items > u32::MAX as usize {
            return Err(StatError::InvalidParameter("too many users or items"));
        }
        for ((&u, &i), &v) in users.iter().zip(items).zip(values) {
            if v.is_nan() {
                return Err(StatError::NaNInput);
            }
            if u >= n_users || i >= n_items || !v.is_finite() || (!self.ratings && v < 0.0) {
                return Err(StatError::InvalidParameter(
                    "events need users and items in range and finite values (>= 0 unless ratings)",
                ));
            }
        }
        let by_user = Csr::build(n_users, users, items, values)?;
        let by_item = by_user.transpose(n_items)?;
        let mean = if self.ratings {
            by_user.values.iter().sum::<f64>() / by_user.values.len() as f64
        } else {
            0.0
        };
        let mut item_f = Matrix::try_zeros(n_items, k)?;
        let mut user_f = Matrix::try_zeros(n_users, k)?;
        rng.fill_standard_normal(item_f.as_mut_slice());
        rng.fill_standard_normal(user_f.as_mut_slice());
        item_f.as_mut_slice().iter_mut().for_each(|v| *v *= 0.01);
        user_f.as_mut_slice().iter_mut().for_each(|v| *v *= 0.01);
        let mut gram = try_vec(k * k, 0.0)?;
        let steps = Steps::new(self.iterations);
        steps.check()?;
        for _ in 0..self.iterations {
            self.solve(&mut user_f, &item_f, &by_user, mean, &mut gram)?;
            steps.check()?;
            self.solve(&mut item_f, &user_f, &by_item, mean, &mut gram)?;
            steps.add(1)?;
        }
        Ok(FittedAls {
            user_f,
            item_f,
            mean,
            ratings: self.ratings,
        })
    }

    /// Sets each row of `x` to its least-squares fit against the fixed
    /// factors `y` of what it has events with.
    fn solve(
        &self,
        x: &mut Matrix,
        y: &Matrix,
        lists: &Csr,
        mean: f64,
        gram: &mut [f64],
    ) -> Result<()> {
        let k = self.factors;
        // Implicit feedback: every pair counts with confidence 1, so YᵀY is
        // shared and each row adds only its events' extra confidence.
        if !self.ratings {
            let count = par::block_count(y.rows(), k * k);
            let mut states = Vec::with_capacity(count);
            for _ in 0..count {
                states.push(try_vec(k * k, 0.0)?);
            }
            par::blocks(&mut states, y.rows(), k * k / 2, |range, g| {
                for o in range {
                    add_outer(g, 1.0, y.row(o));
                }
            });
            gram.iter_mut().for_each(|v| *v = 0.0);
            for s in &states {
                for (a, b) in gram.iter_mut().zip(s) {
                    *a += b;
                }
            }
        }
        let gram = &*gram;
        let nnz_per_row = lists.values.len() / lists.rows().max(1) + 1;
        par::rows(
            x.as_mut_slice(),
            k,
            k * k * nnz_per_row.min(64) + k * k * k / 3,
            |first, block| {
                let mut a = vec![0.0; k * k];
                let mut rhs = vec![0.0; k];
                for (j, out) in block.chunks_exact_mut(k).enumerate() {
                    let r = first + j;
                    let (others, vals) = lists.row(r);
                    if others.is_empty() && self.ratings {
                        out.iter_mut().for_each(|v| *v = 0.0);
                        continue;
                    }
                    if self.ratings {
                        a.iter_mut().for_each(|v| *v = 0.0);
                    } else {
                        a.copy_from_slice(gram);
                    }
                    rhs.iter_mut().for_each(|v| *v = 0.0);
                    for (&o, &v) in others.iter().zip(vals) {
                        let f = y.row(o as usize);
                        let (conf, target, extra) = if self.ratings {
                            (1.0, v - mean, 1.0)
                        } else {
                            let c = 1.0 + self.alpha * v;
                            (c, if v > 0.0 { 1.0 } else { 0.0 }, c - 1.0)
                        };
                        for (b, &fv) in rhs.iter_mut().zip(f) {
                            *b += conf * target * fv;
                        }
                        add_outer(&mut a, extra, f);
                    }
                    let reg = if self.ratings {
                        self.l2 * others.len().max(1) as f64
                    } else {
                        self.l2
                    };
                    for i in 0..k {
                        a[i * k + i] += reg;
                    }
                    chol_solve(&mut a, &mut rhs, k);
                    out.copy_from_slice(&rhs);
                }
            },
        );
        Ok(())
    }
}

/// Adds `w·v vᵀ` to the lower triangle of `a` (`k × k`).
#[inline]
fn add_outer(a: &mut [f64], w: f64, v: &[f64]) {
    let k = v.len();
    for (i, &vi) in v.iter().enumerate() {
        let wv = w * vi;
        for (x, &vj) in a[i * k..i * k + i + 1].iter_mut().zip(v) {
            *x += wv * vj;
        }
    }
}

/// Solves `a·x = b` for a symmetric positive definite `a` given by its
/// lower triangle, in place: `b` becomes `x`. Pivots are floored at
/// `1e-12`, so it never fails (`a` always holds `l2·I` or more).
fn chol_solve(a: &mut [f64], b: &mut [f64], k: usize) {
    for j in 0..k {
        let mut s = a[j * k + j];
        for p in 0..j {
            s -= a[j * k + p] * a[j * k + p];
        }
        let d = s.max(1e-12).sqrt();
        a[j * k + j] = d;
        for i in j + 1..k {
            let mut s = a[i * k + j];
            for p in 0..j {
                s -= a[i * k + p] * a[j * k + p];
            }
            a[i * k + j] = s / d;
        }
    }
    for i in 0..k {
        let mut s = b[i];
        for p in 0..i {
            s -= a[i * k + p] * b[p];
        }
        b[i] = s / a[i * k + i];
    }
    for i in (0..k).rev() {
        let mut s = b[i];
        for p in i + 1..k {
            s -= a[p * k + i] * b[p];
        }
        b[i] = s / a[i * k + i];
    }
}

/// Events in compressed sparse rows: row `r`'s partners and values are
/// `cols[start[r]..start[r + 1]]`, partners ascending, each pair once.
struct Csr {
    start: Vec<usize>,
    cols: Vec<u32>,
    values: Vec<f64>,
}

impl Csr {
    fn rows(&self) -> usize {
        self.start.len() - 1
    }

    fn row(&self, r: usize) -> (&[u32], &[f64]) {
        let (a, b) = (self.start[r], self.start[r + 1]);
        (&self.cols[a..b], &self.values[a..b])
    }

    /// Counting sort by row, then each row sorted by column with duplicate
    /// pairs summed.
    fn build(n_rows: usize, rows: &[usize], cols: &[usize], values: &[f64]) -> Result<Self> {
        let mut start = try_vec(n_rows + 1, 0usize)?;
        for &r in rows {
            start[r + 1] += 1;
        }
        for r in 0..n_rows {
            start[r + 1] += start[r];
        }
        let mut fill = start.clone();
        let mut pairs = try_vec(rows.len(), (0u32, 0.0))?;
        for ((&r, &c), &v) in rows.iter().zip(cols).zip(values) {
            pairs[fill[r]] = (c as u32, v);
            fill[r] += 1;
        }
        // Sort each row and merge duplicates, compacting in place.
        let mut out = 0;
        let mut new_start = try_vec(n_rows + 1, 0usize)?;
        for r in 0..n_rows {
            let row = &mut pairs[start[r]..start[r + 1]];
            row.sort_unstable_by_key(|p| p.0);
            let (a, b) = (start[r], start[r + 1]);
            let mut i = a;
            while i < b {
                let (c, mut v) = pairs[i];
                i += 1;
                while i < b && pairs[i].0 == c {
                    v += pairs[i].1;
                    i += 1;
                }
                pairs[out] = (c, v);
                out += 1;
            }
            new_start[r + 1] = out;
        }
        pairs.truncate(out);
        let mut cols_out = try_vec(out, 0u32)?;
        let mut vals_out = try_vec(out, 0.0)?;
        for (j, (c, v)) in pairs.into_iter().enumerate() {
            cols_out[j] = c;
            vals_out[j] = v;
        }
        Ok(Self {
            start: new_start,
            cols: cols_out,
            values: vals_out,
        })
    }

    /// The same events by column; partners come out ascending.
    fn transpose(&self, n_cols: usize) -> Result<Self> {
        let nnz = self.cols.len();
        let mut start = try_vec(n_cols + 1, 0usize)?;
        for &c in &self.cols {
            start[c as usize + 1] += 1;
        }
        for c in 0..n_cols {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut cols = try_vec(nnz, 0u32)?;
        let mut values = try_vec(nnz, 0.0)?;
        for r in 0..self.rows() {
            let (cs, vs) = self.row(r);
            for (&c, &v) in cs.iter().zip(vs) {
                let p = &mut fill[c as usize];
                cols[*p] = r as u32;
                values[*p] = v;
                *p += 1;
            }
        }
        Ok(Self {
            start,
            cols,
            values,
        })
    }
}

/// A fitted [`Als`] factorization.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedAls {
    user_f: Matrix,
    item_f: Matrix,
    mean: f64,
    ratings: bool,
}

impl FittedAls {
    /// One row of factors per user.
    pub fn user_factors(&self) -> &Matrix {
        &self.user_f
    }

    /// One row of factors per item.
    pub fn item_factors(&self) -> &Matrix {
        &self.item_f
    }

    /// The mean rating added to every score (0 for implicit feedback).
    pub fn mean(&self) -> f64 {
        self.mean
    }

    /// Whether the model predicts ratings.
    pub fn is_ratings(&self) -> bool {
        self.ratings
    }

    fn check_user(&self, user: usize) -> Result<()> {
        if user >= self.user_f.rows() {
            return Err(StatError::InvalidParameter("user out of range"));
        }
        Ok(())
    }

    fn check_item(&self, item: usize) -> Result<()> {
        if item >= self.item_f.rows() {
            return Err(StatError::InvalidParameter("item out of range"));
        }
        Ok(())
    }

    #[inline]
    fn raw(&self, user: usize, item: usize) -> f64 {
        dot(self.user_f.row(user), self.item_f.row(item)) + self.mean
    }

    /// The score of `item` for `user`: the predicted rating, or a
    /// preference near 0 to 1 for implicit feedback.
    pub fn score(&self, user: usize, item: usize) -> Result<f64> {
        self.check_user(user)?;
        self.check_item(item)?;
        Ok(self.raw(user, item))
    }

    /// The `out.len()` items of highest score for `user`, highest first,
    /// leaving out `skip`, into `out`; ties go to the lower item. Returns
    /// how many were written (fewer when items run out). `scores` is
    /// scratch of one value per item. Allocates nothing.
    pub fn recommend_into(
        &self,
        user: usize,
        skip: &[usize],
        scores: &mut [f64],
        out: &mut [usize],
    ) -> Result<usize> {
        self.check_user(user)?;
        let n_items = self.item_f.rows();
        if scores.len() != n_items {
            return Err(StatError::DimensionMismatch {
                expected: n_items,
                found: scores.len(),
            });
        }
        let u = self.user_f.row(user);
        for (it, s) in scores.iter_mut().enumerate() {
            *s = dot(u, self.item_f.row(it)) + self.mean;
        }
        for &it in skip {
            if let Some(s) = scores.get_mut(it) {
                *s = f64::NEG_INFINITY;
            }
        }
        Ok(top_n(scores, out))
    }

    /// The `n` items of highest score for `user`, highest first, leaving
    /// out `skip`.
    pub fn recommend(&self, user: usize, n: usize, skip: &[usize]) -> Result<Vec<usize>> {
        let mut scores = try_vec(self.item_f.rows(), 0.0)?;
        let mut out = try_vec(n.min(self.item_f.rows()), 0usize)?;
        let got = self.recommend_into(user, skip, &mut scores, &mut out)?;
        out.truncate(got);
        Ok(out)
    }

    /// The `out.len()` items whose factors point most nearly the way
    /// `item`'s do, by cosine, leaving `item` out, into `out`. Returns how
    /// many were written. `scores` is scratch of one value per item.
    pub fn similar_into(
        &self,
        item: usize,
        scores: &mut [f64],
        out: &mut [usize],
    ) -> Result<usize> {
        self.check_item(item)?;
        let n_items = self.item_f.rows();
        if scores.len() != n_items {
            return Err(StatError::DimensionMismatch {
                expected: n_items,
                found: scores.len(),
            });
        }
        let v = self.item_f.row(item);
        let nv = dot(v, v).sqrt() + 1e-12;
        for (it, s) in scores.iter_mut().enumerate() {
            let w = self.item_f.row(it);
            *s = dot(v, w) / (nv * (dot(w, w).sqrt() + 1e-12));
        }
        scores[item] = f64::NEG_INFINITY;
        Ok(top_n(scores, out))
    }

    /// The `n` items most similar to `item`.
    pub fn similar(&self, item: usize, n: usize) -> Result<Vec<usize>> {
        let mut scores = try_vec(self.item_f.rows(), 0.0)?;
        let mut out = try_vec(n.min(self.item_f.rows()), 0usize)?;
        let got = self.similar_into(item, &mut scores, &mut out)?;
        out.truncate(got);
        Ok(out)
    }

    /// Recall at `n` for leave-one-out evaluation: the share of held-out
    /// `(user, item)` events whose item is among the `n` recommended for
    /// the user, skipping the items of the user's training events.
    pub fn hit_rate(
        &self,
        train_users: &[usize],
        train_items: &[usize],
        held_users: &[usize],
        held_items: &[usize],
        n: usize,
    ) -> Result<f64> {
        if train_users.len() != train_items.len() || held_users.len() != held_items.len() {
            return Err(StatError::DimensionMismatch {
                expected: train_users.len(),
                found: train_items.len(),
            });
        }
        if held_users.is_empty() {
            return Ok(0.0);
        }
        let ones = try_vec(train_users.len(), 0.0)?;
        let seen = Csr::build(self.user_f.rows(), train_users, train_items, &ones)?;
        let mut scores = try_vec(self.item_f.rows(), 0.0)?;
        let mut out = try_vec(n.min(self.item_f.rows()), 0usize)?;
        let mut skip: Vec<usize> = Vec::new();
        let mut hits = 0usize;
        for (&u, &it) in held_users.iter().zip(held_items) {
            self.check_user(u)?;
            skip.clear();
            skip.extend(seen.row(u).0.iter().map(|&c| c as usize));
            let got = self.recommend_into(u, &skip, &mut scores, &mut out)?;
            hits += usize::from(out[..got].contains(&it));
        }
        Ok(hits as f64 / held_users.len() as f64)
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The indexes of the `out.len()` highest finite-or-not-−∞ scores,
/// highest first, ties to the lower index; returns how many.
fn top_n(scores: &[f64], out: &mut [usize]) -> usize {
    let cap = out.len();
    if cap == 0 {
        return 0;
    }
    let mut len = 0;
    for (i, &s) in scores.iter().enumerate() {
        if s == f64::NEG_INFINITY || s.is_nan() {
            continue;
        }
        if len == cap && s <= scores[out[len - 1]] {
            continue;
        }
        // Insert after equal scores (lower indexes come first).
        let mut p = if len == cap { len - 1 } else { len };
        while p > 0 && scores[out[p - 1]] < s {
            if p < cap {
                out[p] = out[p - 1];
            }
            p -= 1;
        }
        if len < cap {
            len += 1;
        }
        out[p] = i;
    }
    len
}

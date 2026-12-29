//! Feature binning: each feature's values sorted into at most 256 bins by
//! their quantiles, finer where values are sparse, stored as one byte per
//! value, column by column.
//!
//! Trees then search at most 255 split points per feature whatever the
//! number of distinct values, and histograms replace sorting, as in
//! LightGBM and XGBoost's `hist` method. A bin `b` holds the values
//! `cuts[b − 1] < v ≤ cuts[b]`, so a split "bin ≤ b" is the raw test
//! "value ≤ cuts[b]" and fitted trees predict from raw rows.
//!
//! A feature with missing values (NaN) keeps one more code, one past its
//! last bin, for them. A feature of categories holds whole-number codes
//! `0..k`, each its own bin.

use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{par, try_vec};
use looma::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Rows binned at a time.
const ROWS: usize = 512;

/// Rows used to place the cuts; larger tables are sampled evenly.
pub(super) const CUT_SAMPLE: usize = 200_000;

/// The most categories a categorical feature may have: codes `0..=254`,
/// so that with a code for missing values every code fits in a byte.
pub const MAX_CATEGORIES: usize = 255;

/// How each feature is read: how many categories it has (0 for an
/// amount) and whether it has missing values.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Kinds {
    pub cats: Vec<u16>,
    pub missing: Vec<bool>,
}

impl Kinds {
    /// The kinds of `x`'s columns, `cats` listing the features of category
    /// codes. Rejects ±∞ anywhere and a code that is not a whole number in
    /// `0..=254`; NaN is a missing value.
    pub fn scan(x: &Matrix, cats: &[usize]) -> Result<Self> {
        let (n, d) = x.shape();
        let mut k = Self {
            cats: try_vec(d, 0u16)?,
            missing: try_vec(d, false)?,
        };
        for &f in cats {
            if f >= d {
                return Err(StatError::InvalidParameter(
                    "a categorical feature is past the last column",
                ));
            }
            // At least one category, so the feature counts as categorical.
            k.cats[f] = 1;
        }
        // Blocks of rows apart, each with its own findings, joined in order
        // so that the first bad value in the table is the one reported.
        let blocks = par::block_count(n, 0).min(n.max(1));
        let mut found: Vec<Result<Self>> = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            found.push(Ok(k.clone()));
        }
        par::blocks(&mut found, n, d, |rows, out| {
            let data = &x.as_slice()[rows.start * d..rows.end * d];
            // Nearly always every value is an ordinary number.
            let odd = data
                .iter()
                .fold(false, |odd, v| odd | !(v.abs() <= f64::MAX));
            if odd || !cats.is_empty() {
                let mut mine = k.clone();
                *out = mine.scan_rows(data, d).map(|()| mine);
            }
        });
        for part in found {
            let part = part?;
            for (a, b) in k.cats.iter_mut().zip(&part.cats) {
                *a = (*a).max(*b);
            }
            for (a, b) in k.missing.iter_mut().zip(&part.missing) {
                *a |= *b;
            }
        }
        Ok(k)
    }

    /// Adds what the rows of `data`, `d` values each, hold.
    fn scan_rows(&mut self, data: &[f64], d: usize) -> Result<()> {
        for row in data.chunks_exact(d) {
            for (f, &v) in row.iter().enumerate() {
                if v.is_nan() {
                    self.missing[f] = true;
                } else if v.is_infinite() {
                    return Err(StatError::InvalidParameter("infinite value in the rows"));
                } else if self.cats[f] > 0 {
                    if !(v >= 0.0 && v < MAX_CATEGORIES as f64 && v == v.trunc()) {
                        return Err(StatError::InvalidParameter(
                            "category codes must be whole numbers from 0 to 254",
                        ));
                    }
                    self.cats[f] = self.cats[f].max(v as u16 + 1);
                }
            }
        }
        Ok(())
    }

    /// Whether feature `f` holds categories.
    #[inline]
    pub fn is_cat(&self, f: usize) -> bool {
        self.cats.get(f).is_some_and(|&c| c > 0)
    }
}

/// The binned training table.
pub(crate) struct Bins {
    pub n: usize,
    pub d: usize,
    /// Bin codes, row-major: `codes[i * d + f]`, so one pass over a node's
    /// rows reads each row's codes together.
    pub codes: Vec<u8>,
    /// The same codes column-major, `cols[f * n + i]`, for partitions.
    pub cols: Vec<u8>,
    /// Per feature, the upper edge of every bin but the last.
    pub cuts: Vec<Vec<f64>>,
    /// The largest number of codes of any feature, the missing one
    /// included.
    pub max_bins: usize,
    /// Each feature's categories (0 for an amount) and whether it has a
    /// code for missing values.
    pub kinds: Kinds,
}

impl Bins {
    /// Bins the columns of `x`, of the given kinds, into at most
    /// `max_bins` (2 to 256) codes each, the missing code included.
    pub fn new(x: &Matrix, max_bins: usize, kinds: &Kinds) -> Result<Self> {
        if !(2..=256).contains(&max_bins) {
            return Err(StatError::InvalidParameter(
                "bins must be between 2 and 256",
            ));
        }
        Self::with_cuts(x, Self::cuts(x, None, max_bins, kinds)?, kinds.clone())
    }

    /// [`Bins::new`], with the cuts where the targets `y` jump if they do.
    pub fn for_targets(x: &Matrix, y: &[f64], max_bins: usize, kinds: &Kinds) -> Result<Self> {
        let y = (y.len() == x.rows()).then_some(y);
        Self::with_cuts(x, Self::cuts(x, y, max_bins, kinds)?, kinds.clone())
    }

    /// Each feature's cuts for at most `max_bins` codes, from the rows of
    /// `x` (sampled evenly past 200 000). A category is its own bin. With
    /// targets, one a row, cuts move to where those jump ([`to_jumps`]).
    pub fn cuts(
        x: &Matrix,
        y: Option<&[f64]>,
        max_bins: usize,
        kinds: &Kinds,
    ) -> Result<Vec<Vec<f64>>> {
        if !(2..=256).contains(&max_bins) {
            return Err(StatError::InvalidParameter(
                "bins must be between 2 and 256",
            ));
        }
        let (n, d) = x.shape();
        let mut cuts: Vec<Vec<f64>> = Vec::new();
        cuts.try_reserve_exact(d)
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        cuts.resize_with(d, Vec::new);
        par::rows(&mut cuts, 1, n.min(CUT_SAMPLE) * 8, |first, block| {
            for (j, c) in block.iter_mut().enumerate() {
                let f = first + j;
                *c = match kinds.cats.get(f) {
                    Some(&k) if k > 0 => (0..k - 1).map(|c| f64::from(c) + 0.5).collect(),
                    _ => {
                        let miss = kinds.missing.get(f).copied().unwrap_or(false);
                        let bins = max_bins - usize::from(miss);
                        match y {
                            Some(y) => target_cuts(x, y, f, bins),
                            None => feature_cuts(x, f, bins),
                        }
                    }
                };
            }
        });
        Ok(cuts)
    }

    /// Bins the columns of `x` at the given cuts (increasing, and at most
    /// 255 codes a feature with the missing one).
    pub fn with_cuts(x: &Matrix, cuts: Vec<Vec<f64>>, kinds: Kinds) -> Result<Self> {
        let (n, d) = x.shape();
        if cuts.len() != d
            || kinds.cats.len() != d
            || kinds.missing.len() != d
            || cuts.iter().zip(&kinds.missing).any(|(c, &m)| {
                c.len() + usize::from(m) > 255 || c.windows(2).any(|w| !(w[0] < w[1]))
            })
        {
            return Err(StatError::InvalidParameter("invalid bin cuts"));
        }
        let len = n
            .checked_mul(d)
            .ok_or(StatError::InvalidParameter("allocation too large"))?;
        let mut codes = try_vec(len, 0u8)?;
        let mut cols = try_vec(len, 0u8)?;
        // Each feature's cuts in a table of one size, filled up with +∞.
        let mut tables = try_vec(d, [f64::INFINITY; 256])?;
        for (t, c) in tables.iter_mut().zip(&cuts) {
            for (t, c) in t.iter_mut().zip(c) {
                *t = *c;
            }
        }
        // Some rows at a time: into their part of every column, then from
        // those parts, still in cache, into the rows.
        let unknown = AtomicBool::new(false);
        {
            let mut by_col: Vec<_> = cols
                .chunks_mut(n.max(1))
                .map(|c| c.chunks_mut(ROWS))
                .collect();
            let mut parts = Vec::with_capacity(n.div_ceil(ROWS));
            for rows in codes.chunks_mut(ROWS * d.max(1)) {
                let c: Vec<&mut [u8]> = by_col.iter_mut().filter_map(Iterator::next).collect();
                parts.push((rows, c));
            }
            let one = |(b, (rows, cols)): (usize, &mut (&mut [u8], Vec<&mut [u8]>))| {
                let data = &x.as_slice()[b * ROWS * d..][..rows.len()];
                super::simd::wide(
                    #[inline(always)]
                    || {
                        for (f, col) in cols.iter_mut().enumerate() {
                            let (table, miss) = (&tables[f], (cuts[f].len() as u8).wrapping_add(1));
                            let mut nan = false;
                            for (col, data) in col.chunks_mut(SIDE).zip(data.chunks(SIDE * d)) {
                                let mut v = [0.0; SIDE];
                                for (v, row) in v.iter_mut().zip(data.chunks_exact(d)) {
                                    *v = row[f];
                                }
                                let at = place(table, &v);
                                for ((c, v), at) in col.iter_mut().zip(&v).zip(&at) {
                                    *c = if v.is_nan() { miss } else { *at as u8 };
                                    nan |= v.is_nan();
                                }
                            }
                            if nan && !kinds.missing[f] {
                                unknown.store(true, Ordering::Relaxed);
                            }
                            for (row, &c) in rows.chunks_exact_mut(d).zip(&**col) {
                                row[f] = c;
                            }
                        }
                    },
                );
            };
            if len * 8 < par::MIN_PARALLEL_WORK {
                parts.iter_mut().enumerate().for_each(one);
            } else {
                parts.par_iter_mut().enumerate().for_each(one);
            }
        }
        if unknown.into_inner() {
            return Err(StatError::NaNInput);
        }
        let max_bins = cuts
            .iter()
            .zip(&kinds.missing)
            .map(|(c, &m)| c.len() + 1 + usize::from(m))
            .max()
            .unwrap_or(1);
        Ok(Self {
            n,
            d,
            codes,
            cols,
            cuts,
            max_bins,
            kinds,
        })
    }
}

impl Bins {
    /// The codes of feature `f`, one per row.
    #[inline]
    pub fn column(&self, f: usize) -> &[u8] {
        &self.cols[f * self.n..(f + 1) * self.n]
    }

    /// The code of feature `f`'s missing values, past its last bin; it is
    /// used only when the feature has some.
    #[inline]
    pub fn miss_code(&self, f: usize) -> usize {
        self.cuts[f].len() + 1
    }
}

/// Values binned side by side.
pub(super) const SIDE: usize = 32;

/// The bins of some values: for each the number of cuts below it, in a table
/// filled up with +∞, by eight halvings without a branch to guess, each of
/// them taken for all the values at once.
#[inline(always)]
pub(super) fn place(cuts: &[f64; 256], v: &[f64; SIDE]) -> [u32; SIDE] {
    let mut at = [0u32; SIDE];
    for half in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        for (at, v) in at.iter_mut().zip(v) {
            // `at` holds higher bits only, so this stays below 256.
            let next = *at + half;
            let below = cuts[(next as usize - 1) & 255] < *v;
            *at = if below { next } else { *at };
        }
    }
    at
}

/// Cut points for one feature: midpoints between consecutive distinct
/// values when there are few enough, [`cut_places`] otherwise.
fn feature_cuts(x: &Matrix, f: usize, max_bins: usize) -> Vec<f64> {
    let n = x.rows();
    let take = n.min(CUT_SAMPLE);
    let mut sample: Vec<f64> = Vec::with_capacity(take);
    if take == n {
        sample.extend((0..n).map(|i| x[(i, f)]).filter(|v| !v.is_nan()));
    } else {
        // Evenly spaced rows: deterministic and covers the whole table.
        sample.extend(
            (0..take)
                .map(|k| x[(k * n / take, f)])
                .filter(|v| !v.is_nan()),
        );
    }
    sample.sort_unstable_by(f64::total_cmp);
    sample.dedup_by(|a, b| *a == *b);
    let distinct = sample.len();
    let mut cuts = Vec::new();
    if distinct <= max_bins {
        for w in sample.windows(2) {
            cuts.push(midpoint(w[0], w[1]));
        }
    } else {
        // Places among the distinct values, then the midpoint to the next
        // distinct value above each.
        for pos in cut_places(&sample, max_bins) {
            if pos == 0 || pos >= distinct {
                continue;
            }
            let c = midpoint(sample[pos - 1], sample[pos]);
            if cuts.last().is_none_or(|last| c > *last) {
                cuts.push(c);
            }
        }
    }
    cuts
}

/// The cuts between the `sorted` values for at most `most` bins of as many
/// values each, or one bin a value, in a table filled up with +∞.
pub(super) fn cuts_of(sorted: &mut [f64], most: usize) -> [f64; 256] {
    let mut table = [f64::INFINITY; 256];
    let mut many = 0;
    for i in 0..sorted.len() {
        if many == 0 || sorted[many - 1] != sorted[i] {
            sorted[many] = sorted[i];
            many += 1;
        }
    }
    let bins = many.min(most).min(256);
    for (q, cut) in table.iter_mut().enumerate().take(bins.max(1) - 1) {
        let at = (q + 1) * many / bins;
        *cut = midpoint(sorted[at - 1], sorted[at]);
    }
    table
}

/// [`feature_cuts`], each cut moved to where the targets `y` jump.
fn target_cuts(x: &Matrix, y: &[f64], f: usize, max_bins: usize) -> Vec<f64> {
    let n = x.rows();
    let take = n.min(CUT_SAMPLE);
    let mut rows: Vec<(f64, f64)> = Vec::with_capacity(take);
    rows.extend(
        (0..take)
            .map(|k| k * n / take)
            .map(|i| (x[(i, f)], y[i]))
            .filter(|(v, _)| !v.is_nan()),
    );
    rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    // The distinct values, and the targets' sums up to and with each.
    let mut values: Vec<f64> = Vec::with_capacity(rows.len());
    let mut sums: Vec<Sum> = Vec::with_capacity(rows.len() + 1);
    let mut sum = Sum::default();
    sums.push(sum);
    for &(v, y) in &rows {
        if values.last().is_some_and(|last| *last == v) {
            sums.pop();
        } else {
            values.push(v);
        }
        sum = sum.with(y);
        sums.push(sum);
    }
    let v = &values[..];
    if v.len() <= max_bins {
        return v.windows(2).map(|w| midpoint(w[0], w[1])).collect();
    }
    let mut places: Vec<usize> = Vec::with_capacity(max_bins + 1);
    places.push(0);
    for p in cut_places(v, max_bins) {
        if places.last().is_some_and(|&last| p > last) && p < v.len() {
            places.push(p);
        }
    }
    places.push(v.len());
    (places.windows(3))
        .map(|w| to_jump(&sums, [w[0], w[1], w[2]]))
        .map(|p| midpoint(v[p - 1], v[p]))
        .collect()
}

/// How many targets there are, their sum and the sum of their squares.
#[derive(Clone, Copy, Default)]
struct Sum {
    n: f64,
    y: f64,
    yy: f64,
}

impl Sum {
    fn with(self, y: f64) -> Self {
        Self {
            n: self.n + 1.0,
            y: self.y + y,
            yy: self.yy + y * y,
        }
    }
}

/// Where between the middles of the bins `a..p` and `p..b` a cut tells
/// their targets apart best, or `p` when no place does so beyond chance.
///
/// A cut that is a little off a jump leaves the rows between them on the
/// wrong side in every tree, and the bins of a feature are the same for all
/// trees.
fn to_jump(sums: &[Sum], [a, p, b]: [usize; 3]) -> usize {
    const SURE: f64 = 16.0;
    let (from, to) = (sums[a], sums[b]);
    let (n, y) = (to.n - from.n, to.y - from.y);
    let spread = (to.yy - from.yy) - y * y / n;
    // What a cut takes from the squares.
    let gain = |q: usize| {
        let (left, sum) = (sums[q].n - from.n, sums[q].y - from.y);
        let off = sum - left * y / n;
        off * off * n / (left * (n - left))
    };
    let (mut best, mut at) = (gain(p) + SURE * spread / n, p);
    for q in a.midpoint(p) + 1..=p.midpoint(b) {
        let gain = gain(q);
        if gain > best {
            (best, at) = (gain, q);
        }
    }
    at
}

/// Where to cut the increasing values `v` into `bins` bins: the places of
/// the first value of each bin but the lowest.
///
/// Bins of equal counts are widest where values are sparse, and there a
/// feature's effect is lost in its bins. For the least error of a value
/// rounded to its bin, bins should instead be as dense as the cube root of
/// the values' density (Panter and Dite, *Quantizing Distortion in
/// Pulse-Count Modulation with Nonuniform Spacing of Levels*, 1951). Trees
/// need enough rows on both sides of a cut too, so [`SPREAD`] of the cuts
/// follow that rule and the others the counts, and no stretch of values
/// gets more than [`DENSER`] times its share by the rule, which keeps far
/// outliers from taking the bins.
fn cut_places(v: &[f64], bins: usize) -> impl Iterator<Item = usize> {
    const KNOTS: usize = 1024;
    const SPREAD: f64 = 0.3;
    const DENSER: f64 = 4.0;
    let last = v.len() - 1;
    let knots = last.min(KNOTS);
    let knot = move |k: usize| k * last / knots;
    let count = move |k: usize| (knot(k + 1) - knot(k)) as f64 * knots as f64 / last as f64;
    // A stretch's density is its count over its width, and the width times
    // the density's cube root its share of the cuts. Halves first: the
    // width of the widest doubles overflows.
    let mut share = [0.0f64; KNOTS];
    let share_of = &mut share[..knots];
    let whole = v[last] * 0.5 - v[0] * 0.5;
    for (k, s) in share_of.iter_mut().enumerate() {
        let width = (v[knot(k + 1)] * 0.5 - v[knot(k)] * 0.5) / whole;
        // An infinite value has no width to go by.
        *s = if width.is_finite() {
            (width * width * count(k)).cbrt()
        } else {
            1.0
        };
    }
    // What the cap takes from one stretch goes to the others, as far as
    // they have a share.
    for _ in 0..8 {
        let mean = share_of.iter().sum::<f64>() / knots as f64;
        share_of
            .iter_mut()
            .for_each(|s| *s = (*s / mean).min(DENSER));
    }
    for (k, s) in share_of.iter_mut().enumerate() {
        *s = (1.0 - SPREAD) * count(k) + SPREAD * *s;
    }
    let total: f64 = share_of.iter().sum();
    let (mut k, mut before) = (0, 0.0);
    (1..bins).map(move |q| {
        let want = total * q as f64 / bins as f64;
        while k + 1 < knots && before + share[k] <= want {
            before += share[k];
            k += 1;
        }
        let part = ((want - before) / share[k]).clamp(0.0, 1.0);
        let (from, to) = (knot(k), knot(k + 1));
        from + (part * (to - from) as f64) as usize
    })
}

/// A point `a ≤ m < b` between `a < b`, without overflow.
pub(crate) fn midpoint(a: f64, b: f64) -> f64 {
    let m = a + (b - a) * 0.5;
    if m.is_finite() && m >= a && m < b {
        m
    } else if (a * 0.5 + b * 0.5) < b {
        a * 0.5 + b * 0.5
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::{cut_places, Bins, Kinds};
    use crate::linalg::Matrix;
    use crate::random::Rng;

    fn places(v: &[f64], bins: usize) -> Vec<usize> {
        let p: Vec<usize> = cut_places(v, bins).collect();
        assert_eq!(p.len(), bins - 1);
        assert!(p.windows(2).all(|w| w[0] <= w[1]));
        assert!(p.iter().all(|&p| p < v.len()));
        p
    }

    #[test]
    fn even_values_are_cut_evenly() {
        let v: Vec<f64> = (0..10_000).map(f64::from).collect();
        for (q, p) in places(&v, 100).into_iter().enumerate() {
            assert!(p.abs_diff((q + 1) * 100) <= 1, "{q}: {p}");
        }
    }

    #[test]
    fn sparse_values_get_more_cuts_but_not_all() {
        // One value in ten lies in a stretch a hundred times sparser.
        let v: Vec<f64> = (0..10_000)
            .map(|i| f64::from(i) + 100.0 * f64::from((i - 9000).max(0)))
            .collect();
        let far = places(&v, 256).iter().filter(|&&p| p >= 9000).count();
        assert!((40..=110).contains(&far), "{far}");
    }

    #[test]
    fn far_outliers_leave_the_rest_their_cuts() {
        for far in [1e6, 1e300, f64::MAX, f64::INFINITY] {
            let mut v: Vec<f64> = (0..5000).map(f64::from).collect();
            v.push(far);
            v.insert(0, -far);
            let near = places(&v, 256);
            let near = near.iter().filter(|&&p| (100..4900).contains(&p)).count();
            assert!(near > 230, "{far}: {near}");
        }
    }

    #[test]
    fn a_few_values_more_than_bins() {
        let v: Vec<f64> = (0..5).map(f64::from).collect();
        places(&v, 2);
        places(&v, 4);
    }

    /// A table of one normal column, and targets with noise that jump by
    /// `by` where it passes `at`.
    fn jumping(n: usize, at: f64, by: f64, round: f64) -> (Matrix, Vec<f64>) {
        let mut r = Rng::seed_from_u64(1);
        let x: Vec<f64> = (0..n)
            .map(|_| (r.standard_normal() * round).round() / round)
            .collect();
        let y = (x.iter())
            .map(|&v| if v > at { by } else { 0.0 } + v + r.standard_normal())
            .collect();
        (Matrix::from_vec(n, 1, x).unwrap(), y)
    }

    #[test]
    fn a_cut_moves_to_where_targets_jump() {
        let kinds = Kinds {
            cats: vec![0],
            missing: vec![false],
        };
        let (mut before, mut after) = (0.0, 0.0);
        for at in [-1.234, -0.5, 0.1, 0.777, 1.5] {
            let (x, y) = jumping(100_000, at, 2.0, 1e9);
            let old = Bins::cuts(&x, None, 64, &kinds).unwrap();
            let new = Bins::cuts(&x, Some(&y), 64, &kinds).unwrap();
            assert_eq!(old[0].len(), new[0].len());
            assert!(new[0].windows(2).all(|w| w[0] < w[1]));
            let off = |c: &[f64]| c.iter().fold(9.0f64, |o, c| o.min((c - at).abs()));
            assert!(off(&new[0]) < 2e-3, "{at}: {}", off(&new[0]));
            before += off(&old[0]);
            after += off(&new[0]);
            // Most others stay, as a slope is no jump.
            let moved = old[0].iter().zip(&new[0]).filter(|(a, b)| a != b);
            let moved = moved.count();
            assert!(moved <= 8, "{at}: {moved}");
        }
        assert!(after < 0.2 * before, "{after}, not {before}");
    }

    #[test]
    fn cuts_for_targets_stay_in_order() {
        let kinds = Kinds {
            cats: vec![0],
            missing: vec![false],
        };
        // Values that repeat, few rows a bin, and targets with no spread,
        // of any size.
        for (n, round) in [(300, 1e9), (300, 20.0), (5000, 100.0), (5000, 1e9)] {
            for by in [0.0, 1.0, 1e3, 1e160, f64::MAX] {
                let (x, y) = jumping(n, 0.1, by, round);
                for bins in [2, 3, 50, 256] {
                    let b = Bins::for_targets(&x, &y, bins, &kinds).unwrap();
                    assert!(b.cuts[0].len() < bins);
                    let y = vec![by; n];
                    Bins::for_targets(&x, &y, bins, &kinds).unwrap();
                }
            }
        }
    }
}

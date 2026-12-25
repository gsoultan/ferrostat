//! Feature binning: each feature's values sorted into at most 256 bins by
//! their quantiles, stored as one byte per value, column by column.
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
const CUT_SAMPLE: usize = 200_000;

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
        Self::with_cuts(x, Self::cuts(x, max_bins, kinds)?, kinds.clone())
    }

    /// Each feature's cuts for at most `max_bins` codes, from the rows of
    /// `x` (sampled evenly past 200 000). A category is its own bin.
    pub fn cuts(x: &Matrix, max_bins: usize, kinds: &Kinds) -> Result<Vec<Vec<f64>>> {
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
                        feature_cuts(x, f, max_bins - usize::from(miss))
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
const SIDE: usize = 32;

/// The bins of some values: for each the number of cuts below it, in a table
/// filled up with +∞, by eight halvings without a branch to guess, each of
/// them taken for all the values at once.
#[inline(always)]
fn place(cuts: &[f64; 256], v: &[f64; SIDE]) -> [u32; SIDE] {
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
/// values when there are few enough, quantiles otherwise.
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
        // Quantiles of the distinct values, then the midpoint to the next
        // distinct value above each.
        for q in 1..max_bins {
            let pos = q * distinct / max_bins;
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

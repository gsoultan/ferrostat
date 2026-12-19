//! Feature binning: each feature's values sorted into at most 256 bins by
//! their quantiles, stored as one byte per value, column by column.
//!
//! Trees then search at most 255 split points per feature whatever the
//! number of distinct values, and histograms replace sorting, as in
//! LightGBM and XGBoost's `hist` method. A bin `b` holds the values
//! `cuts[b − 1] < v ≤ cuts[b]`, so a split "bin ≤ b" is the raw test
//! "value ≤ cuts[b]" and fitted trees predict from raw rows.

use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{par, try_vec};

/// Rows used to place the cuts; larger tables are sampled evenly.
const CUT_SAMPLE: usize = 200_000;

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
    /// The largest number of bins of any feature.
    pub max_bins: usize,
}

impl Bins {
    /// Bins the columns of `x` into at most `max_bins` (2 to 256) bins.
    pub fn new(x: &Matrix, max_bins: usize) -> Result<Self> {
        if !(2..=256).contains(&max_bins) {
            return Err(StatError::InvalidParameter(
                "bins must be between 2 and 256",
            ));
        }
        Self::with_cuts(x, Self::cuts(x, max_bins)?)
    }

    /// Each feature's cuts for at most `max_bins` bins, from the rows of
    /// `x` (sampled evenly past 200 000).
    pub fn cuts(x: &Matrix, max_bins: usize) -> Result<Vec<Vec<f64>>> {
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
                *c = feature_cuts(x, first + j, max_bins);
            }
        });
        Ok(cuts)
    }

    /// Bins the columns of `x` at the given cuts (at most 255 a feature,
    /// increasing).
    pub fn with_cuts(x: &Matrix, cuts: Vec<Vec<f64>>) -> Result<Self> {
        let (n, d) = x.shape();
        if cuts.len() != d
            || cuts
                .iter()
                .any(|c| c.len() > 255 || c.windows(2).any(|w| !(w[0] < w[1])))
        {
            return Err(StatError::InvalidParameter("invalid bin cuts"));
        }
        let len = n
            .checked_mul(d)
            .ok_or(StatError::InvalidParameter("allocation too large"))?;
        let mut codes = try_vec(len, 0u8)?;
        let cuts_ref = &cuts;
        par::rows(&mut codes, d, d * 8, |first, block| {
            for (j, row) in block.chunks_exact_mut(d).enumerate() {
                for (f, (code, &v)) in row.iter_mut().zip(x.row(first + j)).enumerate() {
                    *code = bin_of(&cuts_ref[f], v);
                }
            }
        });
        let mut cols = try_vec(len, 0u8)?;
        let codes_ref = &codes;
        par::rows(&mut cols, n, n, |first, block| {
            for (j, col) in block.chunks_exact_mut(n).enumerate() {
                for (i, c) in col.iter_mut().enumerate() {
                    *c = codes_ref[i * d + first + j];
                }
            }
        });
        let max_bins = cuts.iter().map(|c| c.len() + 1).max().unwrap_or(1);
        Ok(Self {
            n,
            d,
            codes,
            cols,
            cuts,
            max_bins,
        })
    }
}

impl Bins {
    /// The codes of feature `f`, one per row.
    #[inline]
    pub fn column(&self, f: usize) -> &[u8] {
        &self.cols[f * self.n..(f + 1) * self.n]
    }
}

/// The bin of value `v`: the number of cuts below it.
#[inline]
pub(crate) fn bin_of(cuts: &[f64], v: f64) -> u8 {
    // At most 255 cuts, so the count fits in a byte.
    cuts.partition_point(|c| *c < v) as u8
}

/// Cut points for one feature: midpoints between consecutive distinct
/// values when there are few enough, quantiles otherwise.
fn feature_cuts(x: &Matrix, f: usize, max_bins: usize) -> Vec<f64> {
    let n = x.rows();
    let take = n.min(CUT_SAMPLE);
    let mut sample: Vec<f64> = Vec::with_capacity(take);
    if take == n {
        sample.extend((0..n).map(|i| x[(i, f)]));
    } else {
        // Evenly spaced rows: deterministic and covers the whole table.
        sample.extend((0..take).map(|k| x[(k * n / take, f)]));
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

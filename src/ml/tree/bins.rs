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

use super::sketch;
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
        let mut found: Vec<Option<Result<Self>>> = Vec::with_capacity(blocks);
        found.resize_with(blocks, || None);
        par::blocks(&mut found, n, d, |rows, out| {
            let data = &x.as_slice()[rows.start * d..rows.end * d];
            // Nearly always every value is an ordinary number.
            let odd = data
                .iter()
                .fold(false, |odd, v| odd | !(v.abs() <= f64::MAX));
            if odd || !cats.is_empty() {
                let mut mine = k.clone();
                *out = Some(mine.scan_rows(data, d).map(|()| mine));
            }
        });
        for part in found.into_iter().flatten() {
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

    /// The cuts of feature `f`, which has these `values`, for at most `max_bins` codes.
    pub(super) fn cuts(
        &self,
        f: usize,
        values: &[f64],
        y: Option<&[f64]>,
        max_bins: usize,
        sorter: &mut Sorter,
    ) -> Vec<f64> {
        match self.cats[f] {
            0 => sketch::cuts_of(values, y, max_bins - usize::from(self.missing[f]), sorter),
            c => (1..c).map(|c| f64::from(c) - 0.5).collect(),
        }
    }

    /// Whether feature `f` holds categories.
    #[inline]
    pub fn is_cat(&self, f: usize) -> bool {
        self.cats.get(f).is_some_and(|&c| c > 0)
    }
}

/// Of the cuts, as many follow the values' density by its cube root ([`cut_places`]),
/// and no stretch of values gets more than so many times its share of them.
pub(super) const SPREAD: f64 = 0.3;
pub(super) const DENSER: f64 = 4.0;

/// By how many times the variance of the targets a cut has to take more from their
/// squares than another, to be better beyond chance.
pub(super) const SURE: f64 = 16.0;

/// The binned training table.
#[derive(Clone)]
pub(crate) struct Bins {
    pub n: usize,
    pub d: usize,
    /// Bin codes, row-major: `codes[i * d + f]`, so one pass over a node's
    /// rows reads each row's codes together. Empty until [`Bins::by_rows`] if they
    /// were left out.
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
        let cuts = Self::cuts(x, None, max_bins, kinds)?;
        Self::with_cuts(x, cuts, kinds.clone(), true)
    }

    /// Whether the columns of `x` can have so many codes and are of these kinds.
    pub fn check(x: &Matrix, max_bins: usize, kinds: &Kinds) -> Result<()> {
        if !(2..=256).contains(&max_bins) {
            return Err(StatError::InvalidParameter(
                "bins must be between 2 and 256",
            ));
        }
        if kinds.cats.len() != x.cols() || kinds.missing.len() != x.cols() {
            return Err(StatError::InvalidParameter("a kind for every column"));
        }
        Ok(())
    }

    /// [`Bins::new`], with the cuts where the targets `y` jump if they do, and the
    /// codes by rows only if `rows`.
    pub fn for_targets(
        x: &Matrix,
        y: &[f64],
        max_bins: usize,
        kinds: &Kinds,
        rows: bool,
    ) -> Result<Self> {
        let cuts = Self::cuts(x, Some(y), max_bins, kinds)?;
        Self::with_cuts(x, cuts, kinds.clone(), rows)
    }

    /// Each feature's cuts for at most `max_bins` codes, from the rows of
    /// `x` (sampled evenly past 200 000). A category is its own bin. With
    /// targets, one a row, cuts move to where those jump ([`to_jump`]).
    pub fn cuts(
        x: &Matrix,
        y: Option<&[f64]>,
        max_bins: usize,
        kinds: &Kinds,
    ) -> Result<Vec<Vec<f64>>> {
        Ok(Self::cuts_and(x, y, max_bins, kinds, (), |_, _| ())?.0)
    }

    /// The same, and what `of` tells of each feature from those values and the cuts.
    pub(super) fn cuts_and<T: Clone + Send>(
        x: &Matrix,
        y: Option<&[f64]>,
        max_bins: usize,
        kinds: &Kinds,
        none: T,
        of: impl Fn(&[f64], &[f64]) -> T + Sync,
    ) -> Result<(Vec<Vec<f64>>, Vec<T>)> {
        Self::check(x, max_bins, kinds)?;
        let d = x.cols();
        let y = y.filter(|y| y.len() == x.rows());
        let y = y.map(sketch::targets).transpose()?;
        let mut out = try_vec(d, (Vec::new(), none))?;
        sketch::each(x, &mut out, |f, values, (cuts, told), sorter| {
            *cuts = kinds.cuts(f, values, y.as_deref(), max_bins, sorter);
            *told = of(values, cuts);
        })?;
        Ok(out.into_iter().unzip())
    }

    /// Bins the columns of `x` at the given cuts (increasing, and at most
    /// 255 codes a feature with the missing one), with the codes by rows too
    /// if `rows`.
    pub fn with_cuts(x: &Matrix, cuts: Vec<Vec<f64>>, kinds: Kinds, rows: bool) -> Result<Self> {
        Self::with_places(x, cuts, kinds, rows, None)
    }

    /// The same, and where in their bins the values are, if `inner` says how to
    /// work that out.
    pub(super) fn with_places(
        x: &Matrix,
        cuts: Vec<Vec<f64>>,
        kinds: Kinds,
        rows: bool,
        inner: Option<&mut Inner>,
    ) -> Result<Self> {
        let (n, d) = x.shape();
        if cuts.len() != d
            || kinds.cats.len() != d
            || kinds.missing.len() != d
            || cuts.iter().zip(&kinds.missing).any(|(c, &m)| {
                c.len() + usize::from(m) > 255 || c.windows(2).any(|w| !(w[0] < w[1]))
            })
            || inner
                .as_ref()
                .is_some_and(|i| i.places.len() != d || i.fine.len() != d || i.odd.len() != d * 256)
        {
            return Err(StatError::InvalidParameter("invalid bin cuts"));
        }
        let len = n
            .checked_mul(d)
            .ok_or(StatError::InvalidParameter("allocation too large"))?;
        let mut codes = try_vec(if rows { len } else { 0 }, 0u8)?;
        let mut cols = try_vec(len, 0u8)?;
        let mut finders = Vec::new();
        finders
            .try_reserve_exact(d)
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        finders.extend(cuts.iter().map(|c| Finder::<512>::new(c)));
        // Some rows at a time: into their part of every column, then from
        // those parts, still in cache, into the rows.
        let unknown = AtomicBool::new(false);
        {
            let mut by_col: Vec<_> = cols
                .chunks_mut(n.max(1))
                .map(|c| c.chunks_mut(ROWS))
                .collect();
            let mut by_row = codes.chunks_mut(ROWS * d.max(1));
            let (places, fine, odd) = match inner {
                Some(i) => (&i.places[..], &mut i.fine[..], &i.odd[..]),
                None => Default::default(),
            };
            let mut fine: Vec<_> = (fine.iter_mut()).map(|f| f.chunks_mut(ROWS)).collect();
            // The rows' part of the codes by row, then of every column, and of where in
            // their bins values are.
            let wide = 1 + d + fine.len();
            let mut parts: Vec<&mut [u8]> = Vec::with_capacity(n.div_ceil(ROWS) * wide);
            for _ in 0..n.div_ceil(ROWS) {
                parts.push(by_row.next().unwrap_or_default());
                parts.extend(by_col.iter_mut().filter_map(Iterator::next));
                parts.extend(fine.iter_mut().map(|f| f.next().unwrap_or_default()));
            }
            let one = |(b, parts): (usize, &mut [&mut [u8]])| {
                let Some((rows, cols)) = parts.split_first_mut() else {
                    return;
                };
                let (cols, fine) = cols.split_at_mut(d);
                let data = &x.as_slice()[b * ROWS * d..n.min((b + 1) * ROWS) * d];
                super::simd::wide(
                    #[inline(always)]
                    || {
                        for (f, col) in cols.iter_mut().enumerate() {
                            let (finder, miss) =
                                (&finders[f], (cuts[f].len() as u8).wrapping_add(1));
                            let mut nan = false;
                            let place = places.get(f).and_then(Option::as_ref);
                            let mut fine = fine.get_mut(f).map(|f| f.chunks_mut(SIDE));
                            for (col, data) in col.chunks_mut(SIDE).zip(data.chunks(SIDE * d)) {
                                let mut v = [0.0; SIDE];
                                for (v, row) in v.iter_mut().zip(data.chunks_exact(d)) {
                                    *v = row[f];
                                }
                                let at = finder.place(&v);
                                for ((c, v), at) in col.iter_mut().zip(&v).zip(&at) {
                                    *c = if v.is_nan() { miss } else { *at as u8 };
                                    nan |= v.is_nan();
                                }
                                if let Some(place) = place {
                                    let to = fine.as_mut().and_then(Iterator::next);
                                    let many = col.len();
                                    if place.sort(&v, &at, to.unwrap_or_default()) {
                                        place.tell(&v[..many], &at, &odd[f * 256..][..256]);
                                    }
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
                parts.chunks_mut(wide).enumerate().for_each(one);
            } else {
                parts.par_chunks_mut(wide).enumerate().for_each(one);
            }
        }
        if unknown.into_inner() {
            return Err(StatError::NaNInput);
        }
        let mut out = Self::of_columns(n, cols, cuts, kinds);
        out.codes = codes;
        Ok(out)
    }

    /// Bins whose codes are known, by column alone.
    pub(super) fn of_columns(n: usize, cols: Vec<u8>, cuts: Vec<Vec<f64>>, kinds: Kinds) -> Self {
        let max_bins = (cuts.iter().zip(&kinds.missing))
            .map(|(c, &m)| c.len() + 1 + usize::from(m))
            .max()
            .unwrap_or(1);
        Self {
            n,
            d: cuts.len(),
            codes: Vec::new(),
            cols,
            cuts,
            max_bins,
            kinds,
        }
    }
}

impl Bins {
    /// Lays the codes out by rows too, if they aren't yet.
    pub fn by_rows(&mut self) -> Result<()> {
        if self.codes.len() == self.cols.len() {
            return Ok(());
        }
        self.codes = try_vec(self.cols.len(), 0)?;
        let (n, d, cols) = (self.n, self.d, &self.cols);
        par::rows(&mut self.codes, ROWS * d, ROWS * d, |first, block| {
            for (b, rows) in block.chunks_mut(ROWS * d).enumerate() {
                let from = (first + b) * ROWS;
                for f in 0..d {
                    let col = &cols[f * n + from..(f + 1) * n];
                    for (row, &c) in rows.chunks_exact_mut(d).zip(col) {
                        row[f] = c;
                    }
                }
            }
        });
        Ok(())
    }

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

/// How to work out where in their bins values are.
pub(super) struct Inner {
    /// By feature, unless it is of categories.
    pub places: Vec<Option<Place>>,
    /// By feature, and then by row: which 256th of its bin a value is in. None for
    /// features whose bins all have but one value.
    pub fine: Vec<Vec<u8>>,
    /// By feature and code, whether the only value of a bin is not that of every row.
    pub odd: Vec<AtomicBool>,
}

/// How much of a 256th of its bin a value is moved up before it gets its part, so
/// that one where a part starts is in that, whatever was rounded.
pub(super) const NUDGE: f64 = 1.0 / 64.0;

/// What values of a feature count as, for working out where in their bins they are.
#[derive(Clone)]
pub(super) struct Place {
    /// By code, where the bin starts and how many of its 256ths are as wide as 1, or
    /// its only value and 0.
    pub bins: [[f64; 2]; 256],
    pub ends: [f64; 2],
    /// How far from that value is but rounding.
    pub round: f64,
}

impl Place {
    /// Whether any of the bins between so many cuts has more than one value.
    pub fn parts(&self, cuts: usize) -> bool {
        self.bins[..=cuts.min(255)].iter().any(|b| b[1] > 0.0)
    }

    /// Writes which 256th of its bin, `at`, each value is in. Returns whether any
    /// of a bin with one value is another.
    #[inline(always)]
    pub fn sort(&self, v: &[f64; SIDE], at: &[u32; SIDE], to: &mut [u8]) -> bool {
        let (mut from, mut by) = ([0.0; SIDE], [0.0; SIDE]);
        for ((from, by), at) in from.iter_mut().zip(&mut by).zip(at) {
            [*from, *by] = self.bins[*at as usize % 256];
        }
        let (mut fine, mut apart) = ([0u8; SIDE], false);
        for (((o, v), from), by) in fine.iter_mut().zip(v).zip(&from).zip(&by) {
            let off = v.max(self.ends[0]).min(self.ends[1]) - from;
            *o = whole(off * by + NUDGE);
            apart |= (*by == 0.0) & (off.abs() > self.round);
        }
        to.iter_mut().zip(&fine).for_each(|(to, f)| *to = *f);
        apart
    }

    /// Marks the bins, `at`, of those values that are not their bin's only one.
    pub fn tell(&self, v: &[f64], at: &[u32; SIDE], odd: &[AtomicBool]) {
        for (v, at) in v.iter().zip(at) {
            let at = *at as usize % 256;
            let ([from, by], in_) = (self.bins[at], v.max(self.ends[0]).min(self.ends[1]));
            if by == 0.0 && (in_ - from).abs() > self.round && !v.is_nan() {
                odd[at].store(true, Ordering::Relaxed);
            }
        }
    }
}

/// The whole part of a number from 0 to 255, or the nearer of these two.
#[inline(always)]
fn whole(v: f64) -> u8 {
    // Added to 2^52, a number has the nearest whole one in the lowest bits. A
    // conversion would take one number at a time.
    const WHOLE: f64 = (1u64 << 52) as f64;
    let v = v.clamp(0.0, 255.0);
    let near = v + WHOLE;
    (near.to_bits() as u32).wrapping_sub(u32::from(near - WHOLE > v)) as u8
}

/// Finds the bins of a feature's values: a value's cell, out of some of one width
/// from the first cut to the last, leaves few cuts to compare it with. There are `N`
/// cells, a power of two, for at most half as many cuts.
pub(super) struct Finder<const N: usize> {
    /// The cuts, filled up with +∞.
    cuts: Box<[f64; N]>,
    /// How many cuts are in lower cells.
    before: Box<[u32; N]>,
    from: f64,
    by: f64,
    /// Halvings that the cell with the most cuts takes.
    halvings: u32,
}

impl<const N: usize> Finder<N> {
    pub fn new(cuts: &[f64]) -> Self {
        let mut out = Self {
            cuts: Box::new([f64::INFINITY; N]),
            before: Box::new([0; N]),
            from: cuts.first().copied().unwrap_or(0.0),
            by: 0.0,
            halvings: 0,
        };
        for (o, c) in out.cuts.iter_mut().zip(cuts) {
            *o = *c;
        }
        let by = (N - 1) as f64 / (cuts.last().copied().unwrap_or(0.0) - out.from);
        if by.is_finite() {
            out.by = by;
        }
        for &c in cuts {
            out.before[out.cell(c)] += 1;
        }
        let most = out.before.iter().copied().max().unwrap_or(0);
        out.halvings = u32::BITS - most.leading_zeros();
        let mut all = 0;
        for c in out.before.iter_mut() {
            all += std::mem::replace(c, all);
        }
        out
    }

    /// The cell of `v`, never lower than that of a lower value.
    #[inline(always)]
    fn cell(&self, v: f64) -> usize {
        // Added to 2^52, a number has its whole part in the lowest bits.
        const WHOLE: f64 = (1u64 << 52) as f64;
        let at = ((v - self.from) * self.by).max(0.0).min((N - 1) as f64);
        (at + WHOLE).to_bits() as usize % N
    }

    /// For each value the number of cuts below it.
    #[inline(always)]
    pub fn place(&self, v: &[f64; SIDE]) -> [u32; SIDE] {
        let mut at = [0u32; SIDE];
        for (at, v) in at.iter_mut().zip(v) {
            *at = self.before[self.cell(*v)];
        }
        for half in (0..self.halvings).rev().map(|h| 1u32 << h) {
            for (at, v) in at.iter_mut().zip(v) {
                let next = *at + half;
                let below = self.cuts[(next as usize - 1) % N] < *v;
                *at = if below { next } else { *at };
            }
        }
        at
    }
}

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

/// The row of the `k`th value of the [`CUT_SAMPLE`] rows, or all of `n` if fewer, that
/// place the cuts: [`SIDE`] rows in a row at a time, evenly spread.
#[inline]
pub(super) fn row_of(k: usize, n: usize) -> usize {
    const RUNS: usize = CUT_SAMPLE / SIDE;
    if n <= CUT_SAMPLE {
        return k;
    }
    k / SIDE * (n - SIDE) / (RUNS - 1) + k % SIDE
}

/// Sorts values by their digits.
#[derive(Default)]
pub(super) struct Sorter {
    /// Where among all a value is, and its place before.
    order: Vec<(u32, u32)>,
    spare: Vec<(u32, u32)>,
    rows: Vec<(f64, f64)>,
}

impl Sorter {
    /// The values that are not missing in order, each with what is next to it in
    /// `y`.
    ///
    /// The range of the values is cut into four million steps, so few that are not
    /// equal share one. Those are compared; the rest two passes over the
    /// steps' digits put in order.
    pub fn sort(&mut self, values: &[f64], y: Option<&[f64]>) -> &[(f64, f64)] {
        const BITS: u32 = 11;
        const ALL: usize = 1 << BITS;
        let (lo, hi) = (values.iter()).fold((f64::INFINITY, f64::NEG_INFINITY), |a, &v| {
            (a.0.min(v), a.1.max(v))
        });
        let last = (ALL * ALL - 1) as f64;
        let by = last / (hi - lo);
        let mut counts = [[0u32; ALL]; 2];
        self.order.clear();
        for (i, &v) in values.iter().enumerate() {
            if !v.is_nan() {
                // Never lower for a higher value, whatever `by` is.
                let step = ((v - lo) * by).min(last) as u32;
                counts[0][step as usize % ALL] += 1;
                counts[1][(step >> BITS) as usize % ALL] += 1;
                self.order.push((step, i as u32));
            }
        }
        self.spare.clear();
        self.spare.resize(self.order.len(), (0, 0));
        for (counts, shift) in counts.iter_mut().zip([0, BITS]) {
            let mut before = 0;
            for c in counts.iter_mut() {
                before += std::mem::replace(c, before);
            }
            for &(step, i) in &self.order {
                let to = &mut counts[(step >> shift) as usize % ALL];
                self.spare[*to as usize] = (step, i);
                *to += 1;
            }
            std::mem::swap(&mut self.order, &mut self.spare);
        }
        self.rows.clear();
        let of = |&(_, i): &(u32, u32)| (values[i as usize], y.map_or(0.0, |y| y[i as usize]));
        self.rows.extend(self.order.iter().map(of));
        let mut from = 0;
        for same in self.order.chunk_by(|a, b| a.0 == b.0) {
            let rows = &mut self.rows[from..from + same.len()];
            if rows.windows(2).any(|w| w[0].0 > w[1].0) {
                rows.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            from += same.len();
        }
        &self.rows
    }
}

/// Cut points for one feature, whose values come in order: midpoints
/// between consecutive distinct values when there are few enough,
/// [`cut_places`] otherwise.
pub(super) fn feature_cuts(rows: &[(f64, f64)], max_bins: usize) -> Vec<f64> {
    let mut sample: Vec<f64> = rows.iter().map(|r| r.0).collect();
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
pub(super) fn target_cuts(rows: &[(f64, f64)], max_bins: usize) -> Vec<f64> {
    // The distinct values, and the targets' sums up to and with each.
    let mut values: Vec<f64> = Vec::with_capacity(rows.len());
    let mut sums: Vec<Sum> = Vec::with_capacity(rows.len() + 1);
    let mut sum = Sum::default();
    sums.push(sum);
    for &(v, y) in rows {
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
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Sum {
    pub n: f64,
    pub y: f64,
    pub yy: f64,
}

impl Sum {
    /// With one target more.
    #[inline]
    pub fn with(self, y: f64) -> Self {
        Self {
            n: self.n + 1.0,
            y: self.y + y,
            yy: self.yy + y * y,
        }
    }

    /// With more targets, of which there are their number, sum and squares.
    pub fn and(self, more: &[f64; 4]) -> Self {
        Self {
            n: self.n + more[0],
            y: self.y + more[1],
            yy: self.yy + more[2],
        }
    }

    /// A `part` of the way to another sum.
    pub fn toward(&self, to: &Self, part: f64) -> Self {
        let on = |a: f64, b: f64| a + part * (b - a);
        Self {
            n: on(self.n, to.n),
            y: on(self.y, to.y),
            yy: on(self.yy, to.yy),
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
    use super::{cut_places, whole, Bins, Finder, Kinds, Sorter, SIDE};
    use crate::linalg::Matrix;
    use crate::random::Rng;

    fn places(v: &[f64], bins: usize) -> Vec<usize> {
        let p: Vec<usize> = cut_places(v, bins).collect();
        assert_eq!(p.len(), bins - 1);
        assert!(p.windows(2).all(|w| w[0] <= w[1]));
        assert!(p.iter().all(|&p| p < v.len()));
        p
    }

    /// Values that are even, in a heap, far apart, whole, or all the same.
    fn kinds_of_values(n: usize) -> Vec<Vec<f64>> {
        let mut rng = Rng::seed_from_u64(5);
        let mut draw = |f: fn(f64) -> f64| {
            (0..n)
                .map(|_| f(rng.normal(0.0, 1.0).unwrap()))
                .collect::<Vec<_>>()
        };
        vec![
            draw(|z| z),
            draw(|z| (4.0 * z).exp()),
            draw(|z| (300.0 * z).exp()),
            draw(|z| (3.0 * z).round()),
            draw(|z| if z > 2.0 { 1e300 } else { z * 1e-9 }),
            draw(|z| if z > 0.0 { f64::MAX } else { -f64::MAX }),
            draw(|z| if z > 0.0 { 0.0 } else { -0.0 }),
            draw(|_| 7.0),
            draw(|z| if z > 1.0 { f64::NAN } else { z }),
            draw(|_| f64::NAN),
        ]
    }

    #[test]
    fn whole_parts_are_those_of_a_conversion() {
        let mut rng = Rng::seed_from_u64(4);
        let some = (0..=512).flat_map(|k| {
            let v = f64::from(k) * 0.5;
            [v, v.next_up(), v.next_down()]
        });
        let far = [
            -1.0,
            300.0,
            1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for v in some
            .chain(far)
            .chain((0..1000).map(|_| 260.0 * rng.next_f64()))
        {
            assert_eq!(whole(v), v as u8, "{v}");
        }
    }

    #[test]
    fn digits_sort_as_comparing_does() {
        let mut sorter = Sorter::default();
        for n in [0, 1, 2, 300, 20_000] {
            for v in kinds_of_values(n) {
                let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
                let mut want: Vec<(f64, f64)> = (v.iter().copied().zip(y.iter().copied()))
                    .filter(|r| !r.0.is_nan())
                    .collect();
                want.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mut got = sorter.sort(&v, Some(&y)).to_vec();
                assert!(got.windows(2).all(|w| w[0].0 <= w[1].0));
                got.sort_by(|a, b| a.partial_cmp(b).unwrap());
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn finders_count_the_cuts_below() {
        for mut cuts in kinds_of_values(255) {
            cuts.retain(|v| !v.is_nan());
            cuts.sort_by(f64::total_cmp);
            cuts.dedup();
            let finder = Finder::<512>::new(&cuts);
            let near = |c: &f64| [c.next_down(), *c, c.next_up(), c * 0.5, -c];
            let mut v: Vec<f64> = cuts.iter().flat_map(near).collect();
            v.extend([0.0, -1e308, 1e308, f64::MAX, -f64::MAX]);
            for v in v.chunks(SIDE) {
                let mut side = [0.0; SIDE];
                side[..v.len()].copy_from_slice(v);
                for (at, v) in finder.place(&side).iter().zip(side) {
                    let below = cuts.iter().filter(|c| **c < v).count();
                    assert_eq!(*at as usize, below, "{v}");
                }
            }
        }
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
                    let b = Bins::for_targets(&x, &y, bins, &kinds, true).unwrap();
                    assert!(b.cuts[0].len() < bins);
                    let y = vec![by; n];
                    Bins::for_targets(&x, &y, bins, &kinds, true).unwrap();
                }
            }
        }
    }
}

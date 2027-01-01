//! Cuts of bins for large tables, from counts in place of a sort.
//!
//! The values of some rows, in order, divide a feature into stretches of about as
//! many values each, several to a bin. How many values are in each stretch, and the
//! sums of their targets, tell where cuts go as well as all values in order would:
//! within a stretch values are close to evenly spread. Only where targets may jump
//! are the values of a stretch or two sorted, to cut exactly there.

use super::bins::{
    feature_cuts, midpoint, row_of, target_cuts, Finder, Sorter, Sum, CUT_SAMPLE, DENSER, SIDE,
    SPREAD, SURE,
};
use super::quant::TOO_LARGE;
use crate::error::Result;
use crate::linalg::Matrix;
use crate::ml::{par, try_vec};
use looma::prelude::*;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

/// Stretches that a feature is divided into, at most.
const CELLS: usize = 2048;

/// Room for as many cuts as a [`Finder`] of stretches needs.
const ROOM: usize = 2 * CELLS;

/// Values whose order makes the stretches.
const FEW: usize = 1 << 14;

/// Of those, as many may be equal to the next: with more, a feature's values repeat
/// and each of them is to count once.
const SAME: usize = FEW / 256;

/// Features whose values are brought together at a time, at most.
const SOME: usize = 8;

/// Hands `f` the number, the values and the place in `out` of every feature of `x`: the
/// values of the rows that place cuts, in order, and something to sort them with.
pub(super) fn each<T: Send>(
    x: &Matrix,
    out: &mut [T],
    f: impl Fn(usize, &[f64], &mut T, &mut Sorter) + Sync,
) -> Result<()> {
    let (n, d) = x.shape();
    let take = n.min(CUT_SAMPLE);
    if take == 0 {
        return Ok(());
    }
    // Some features together, as their values are next to each other.
    let some = d.div_ceil(looma::current_num_threads()).clamp(1, SOME);
    let failed = AtomicBool::new(false);
    let one = |(part, out): (usize, &mut [T])| {
        let first = part * some;
        let Ok(mut values) = try_vec(take * out.len(), 0.0f64) else {
            failed.store(true, Ordering::Relaxed);
            return;
        };
        for from in (0..take).step_by(SIDE) {
            let (row, len) = (row_of(from, n), SIDE.min(take - from));
            let data = &x.as_slice()[row * d..(row + len) * d];
            for (j, values) in values.chunks_exact_mut(take).enumerate() {
                let to = &mut values[from..from + len];
                for (v, row) in to.iter_mut().zip(data.chunks_exact(d)) {
                    *v = row[first + j];
                }
            }
        }
        let mut sorter = Sorter::default();
        for (j, out) in out.iter_mut().enumerate() {
            f(first + j, &values[j * take..][..take], out, &mut sorter);
        }
    };
    if take * d * 8 < par::MIN_PARALLEL_WORK {
        out.chunks_mut(some).enumerate().for_each(one);
    } else {
        out.par_chunks_mut(some).enumerate().for_each(one);
    }
    if failed.into_inner() {
        return Err(TOO_LARGE);
    }
    Ok(())
}

/// The targets of the rows that place cuts.
pub(super) fn targets(y: &[f64]) -> Result<Vec<f64>> {
    let n = y.len();
    let mut out = try_vec(n.min(CUT_SAMPLE), 0.0)?;
    for (k, out) in out.chunks_mut(SIDE).enumerate() {
        let row = row_of(k * SIDE, n);
        out.copy_from_slice(&y[row..row + out.len()]);
    }
    Ok(out)
}

/// The cuts of a feature with these `values`, for at most so many `bins`, those for the
/// missing ones left out. With targets `y` cuts move to where these jump.
pub(super) fn cuts_of(
    values: &[f64],
    y: Option<&[f64]>,
    bins: usize,
    sorter: &mut Sorter,
) -> Vec<f64> {
    if values.len() >= CUT_SAMPLE / 2 && bins > 1 {
        if let Some(cuts) = place(values, y, bins, sorter) {
            return cuts;
        }
    }
    let rows = sorter.sort(values, y);
    match y {
        Some(_) => target_cuts(rows, bins),
        None => feature_cuts(rows, bins),
    }
}

/// What a feature's stretches hold.
struct Cells {
    finder: Finder<ROOM>,
    /// The upper edge of every stretch but the last.
    edges: Vec<f64>,
    /// How many values, the sums of their targets and of the squares of those.
    sums: Vec<[f64; 4]>,
    /// The least and the largest value.
    ends: [f64; 2],
}

/// A cut that may be better off elsewhere.
struct Moved {
    /// Which cut it is.
    cut: usize,
    /// The stretches that it may move to, and what is below them.
    of: Range<usize>,
    below: Sum,
    gain: Gain,
    /// What the cut gains where it is, and how many of all rows it may have below it,
    /// more than the first and at most the second.
    here: f64,
    rows: [f64; 2],
}

/// Places the cuts of a feature by counts. `None` says that its values repeat.
fn place(values: &[f64], y: Option<&[f64]>, bins: usize, sorter: &mut Sorter) -> Option<Vec<f64>> {
    let few: Vec<f64> = (0..FEW).map(|k| values[k * values.len() / FEW]).collect();
    let mut cells = Cells::new(sorter.sort(&few, None))?;
    sides(values, y, |v, y| {
        let at = cells.finder.place(v);
        cells.add(v, &at, y);
    });
    let (mut cuts, moved) = cells.cuts(bins, y.is_some());
    if !moved.is_empty() {
        let mut near = Near::new(cells, &moved);
        sides(values, y, |v, y| {
            let at = near.cells.finder.place(v);
            near.add(v, &at, y);
        });
        near.move_cuts(&moved, &mut cuts);
    }
    Some(cuts)
}

/// Calls `f` for [`SIDE`] values at a time and their targets, or zeros. Values beyond the
/// last are NaN.
#[inline(always)]
pub(super) fn sides(
    values: &[f64],
    y: Option<&[f64]>,
    mut f: impl FnMut(&[f64; SIDE], &[f64; SIDE]),
) {
    super::simd::wide(
        #[inline(always)]
        || {
            let (all, rest) = values.as_chunks::<SIDE>();
            let (ys, last) = y.unwrap_or_default().as_chunks::<SIDE>();
            for (k, v) in all.iter().enumerate() {
                f(v, ys.get(k).unwrap_or(&[0.0; SIDE]));
            }
            if !rest.is_empty() {
                let (mut v, mut y) = ([f64::NAN; SIDE], [0.0; SIDE]);
                v[..rest.len()].copy_from_slice(rest);
                y.iter_mut().zip(last).for_each(|(y, l)| *y = *l);
                f(&v, &y);
            }
        },
    );
}

impl Cells {
    /// The stretches between some values in order, unless too many of them are
    /// equal.
    fn new(sorted: &[(f64, f64)]) -> Option<Self> {
        let same = sorted.windows(2).filter(|w| w[0].0 == w[1].0).count();
        if same > SAME || sorted.len() < CELLS {
            return None;
        }
        let mut edges: Vec<f64> = Vec::with_capacity(CELLS);
        for c in 1..CELLS {
            let at = c * sorted.len() / CELLS;
            let edge = midpoint(sorted[at - 1].0, sorted[at].0);
            if edges.last().is_none_or(|last| edge > *last) {
                edges.push(edge);
            }
        }
        Some(Self {
            finder: Finder::new(&edges),
            sums: vec![[0.0; 4]; edges.len() + 1],
            edges,
            ends: [f64::INFINITY, f64::NEG_INFINITY],
        })
    }

    #[inline(always)]
    fn add(&mut self, v: &[f64; SIDE], at: &[u32; SIDE], y: &[f64; SIDE]) {
        for ((v, at), y) in v.iter().zip(at).zip(y) {
            if let (Some(s), false) = (self.sums.get_mut(*at as usize), v.is_nan()) {
                let more = [1.0, *y, y * y, 0.0];
                s.iter_mut().zip(more).for_each(|(s, m)| *s += m);
            }
        }
        let [lo, hi] = &mut self.ends;
        (*lo, *hi) = v.iter().fold((*lo, *hi), |(lo, hi), &v| {
            (if v < lo { v } else { lo }, if v > hi { v } else { hi })
        });
    }

    /// The cuts for at most so many `bins`, and those that may be better off elsewhere
    /// if there are targets.
    fn cuts(&self, bins: usize, targets: bool) -> (Vec<f64>, Vec<Moved>) {
        // How many values are below the end of each stretch, and their sums.
        let mut below = Vec::with_capacity(self.sums.len() + 1);
        below.push(Sum::default());
        let mut all = Sum::default();
        for s in &self.sums {
            all = all.and(s);
            below.push(all);
        }
        let edge = |c: usize| match c {
            0 => self.ends[0],
            c => self.edges.get(c - 1).copied().unwrap_or(self.ends[1]),
        };
        let mut cuts: Vec<f64> = Vec::with_capacity(bins);
        // Of every cut the stretch and how much of that is below.
        let mut places: Vec<(usize, f64)> = Vec::with_capacity(bins);
        for (c, part) in shares(&self.sums, edge, bins) {
            let (lo, hi) = (edge(c), edge(c + 1));
            let cut = lo + part * (hi - lo);
            let cut = if cut.is_finite() {
                cut
            } else {
                midpoint(lo, hi)
            };
            if cut > self.ends[0] && cut < self.ends[1] && cuts.last().is_none_or(|l| cut > *l) {
                cuts.push(cut);
                places.push((c, part));
            }
        }
        let mut moved = Vec::new();
        if !targets {
            return (cuts, moved);
        }
        // The sums below each cut, as if stretches were even.
        let at = |&(c, part): &(usize, f64)| below[c].toward(&below[c + 1], part);
        for (cut, place) in places.iter().enumerate() {
            let from = cut.checked_sub(1).map_or(below[0], |i| at(&places[i]));
            let (here, to) = (at(place), places.get(cut + 1).map_or(all, at));
            let rows = [from.n.midpoint(here.n), here.n.midpoint(to.n)];
            let (gain, c) = (Gain::new(from, to), place.0);
            let here = gain.of(&here);
            let (mut best, mut of) = (here, c..c + 1);
            let down = (0..=c).rev().take_while(|&e| below[e].n > rows[0]);
            let up = (c + 1..self.sums.len()).take_while(|&e| below[e].n <= rows[1]);
            for e in down.chain(up) {
                let g = gain.of(&below[e]);
                if g > best {
                    (best, of) = (g, e - 1..e + 1);
                }
            }
            if best > 0.5 * SURE * gain.noise {
                moved.push(Moved {
                    cut,
                    below: below[of.start],
                    of,
                    gain,
                    here,
                    rows,
                });
            }
        }
        (cuts, moved)
    }
}

/// Where to put the cuts between `bins` bins: for each the stretch and how much of
/// it is below the cut. What `sums` has of each stretch comes with its number of
/// values.
///
/// Cuts are as dense as [`super::bins`] says for values in order.
fn shares(
    sums: &[[f64; 4]],
    edge: impl Fn(usize) -> f64,
    bins: usize,
) -> impl Iterator<Item = (usize, f64)> {
    let all: f64 = sums.iter().map(|s| s[0]).sum();
    let knots = sums.len().div_ceil(2);
    let whole = edge(sums.len()) * 0.5 - edge(0) * 0.5;
    // How many values two stretches have, of as many as there are on average, and
    // their share of the cuts by how far they reach.
    let mut share: Vec<[f64; 2]> = Vec::with_capacity(knots);
    for (k, two) in sums.chunks(2).enumerate() {
        let (from, to) = (2 * k, 2 * k + two.len());
        let count = two.iter().map(|s| s[0]).sum::<f64>() * knots as f64 / all;
        let width = (edge(to) * 0.5 - edge(from) * 0.5) / whole;
        share.push([count, (width * width * count).cbrt()]);
    }
    for _ in 0..8 {
        let mean = share.iter().map(|s| s[1]).sum::<f64>() / knots as f64;
        for [count, s] in &mut share {
            *s = (*s / mean).min(DENSER * *count);
        }
    }
    let of = move |c: usize| {
        let [count, s] = share[c / 2];
        let two: f64 = sums[c / 2 * 2..sums.len().min(c / 2 * 2 + 2)]
            .iter()
            .map(|s| s[0])
            .sum();
        ((1.0 - SPREAD) * count + SPREAD * s) * sums[c][0] / two.max(1.0)
    };
    let each: Vec<f64> = (0..sums.len()).map(of).collect();
    let total: f64 = each.iter().sum();
    let (mut c, mut before) = (0, 0.0);
    (1..bins).map(move |q| {
        let want = total * q as f64 / bins as f64;
        while c + 1 < each.len() && before + each[c] <= want {
            before += each[c];
            c += 1;
        }
        let part = (want - before) / each[c];
        (c, if part > 0.0 { part.min(1.0) } else { 0.0 })
    })
}

/// What a cut between two others tells of the targets there.
#[derive(Clone, Copy)]
struct Gain {
    from: Sum,
    n: f64,
    mean: f64,
    /// The targets' variance.
    noise: f64,
}

impl Gain {
    fn new(from: Sum, to: Sum) -> Self {
        let (n, y) = (to.n - from.n, to.y - from.y);
        let mean = y / n;
        Self {
            from,
            n,
            mean,
            noise: ((to.yy - from.yy) - y * mean) / n,
        }
    }

    /// What is taken from the targets' squares by a cut with so much `below` it.
    #[inline]
    fn of(&self, below: &Sum) -> f64 {
        let left = below.n - self.from.n;
        let off = below.y - self.from.y - left * self.mean;
        off * off * self.n / (left * (self.n - left))
    }
}

/// The values of a feature in stretches where cuts may move, and their targets.
struct Near {
    cells: Cells,
    /// The stretches that are wanted.
    wanted: Vec<bool>,
    rows: Vec<(f64, f64)>,
}

impl Near {
    fn new(cells: Cells, moved: &[Moved]) -> Self {
        let mut wanted = vec![false; cells.sums.len()];
        for m in moved {
            wanted[m.of.clone()].fill(true);
        }
        let rows = (cells.sums.iter().zip(&wanted))
            .map(|(s, wanted)| if *wanted { s[0] as usize } else { 0 })
            .sum();
        Self {
            cells,
            wanted,
            rows: Vec::with_capacity(rows),
        }
    }

    #[inline(always)]
    fn add(&mut self, v: &[f64; SIDE], at: &[u32; SIDE], y: &[f64; SIDE]) {
        for ((v, at), y) in v.iter().zip(at).zip(y) {
            if self.wanted.get(*at as usize) == Some(&true) && !v.is_nan() {
                self.rows.push((*v, *y));
            }
        }
    }

    /// Moves the cuts that are clearly better off elsewhere.
    fn move_cuts(&mut self, moved: &[Moved], cuts: &mut [f64]) {
        let edges = &self.cells.edges;
        self.rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for m in moved {
            let from = match m.of.start {
                0 => 0,
                c => self.rows.partition_point(|r| r.0 <= edges[c - 1]),
            };
            let to = match edges.get(m.of.end - 1) {
                Some(edge) => self.rows.partition_point(|r| r.0 <= *edge),
                None => self.rows.len(),
            };
            let rows = &self.rows[from..to];
            let (mut below, mut here) = (m.below, m.here);
            let mut best = (f64::NEG_INFINITY, cuts[m.cut]);
            for (r, next) in rows.iter().zip(rows.iter().skip(1)) {
                below = below.with(r.1);
                if r.0 == next.0 {
                    continue;
                }
                let gain = m.gain.of(&below);
                if r.0 <= cuts[m.cut] && cuts[m.cut] < next.0 {
                    here = gain;
                }
                if gain > best.0 && m.rows[0] < below.n && below.n <= m.rows[1] {
                    best = (gain, midpoint(r.0, next.0));
                }
            }
            let between = m.cut.checked_sub(1).is_none_or(|i| cuts[i] < best.1)
                && cuts.get(m.cut + 1).is_none_or(|next| best.1 < *next);
            if between && best.0 > here + SURE * m.gain.noise {
                cuts[m.cut] = best.1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::bins::{target_cuts, Sorter, CUT_SAMPLE};
    use super::cuts_of;
    use crate::random::Rng;

    /// How many of the `sorted` rows are below each cut.
    fn below(sorted: &[(f64, f64)], cuts: &[f64]) -> Vec<usize> {
        let n = |c: &f64| sorted.partition_point(|r| r.0 < *c);
        cuts.iter().map(n).collect()
    }

    #[test]
    fn counts_cut_where_an_order_would() {
        let mut rng = Rng::seed_from_u64(1);
        let n = 3 * CUT_SAMPLE / 4;
        let shapes: [fn(f64) -> f64; 5] = [
            |z| z,
            |z| (3.0 * z).exp(),
            |z| if z > 0.0 { z } else { 50.0 + z },
            |z| if z > 1.5 { f64::NAN } else { z },
            |z| if z > 3.0 { 1e9 * z } else { z },
        ];
        for (k, of) in shapes.iter().enumerate() {
            let v: Vec<f64> = (0..n).map(|_| of(rng.normal(0.0, 1.0).unwrap())).collect();
            let y: Vec<f64> = v.iter().map(|v| v.abs().ln() + rng.next_f64()).collect();
            let (mut a, mut b) = (Sorter::default(), Sorter::default());
            let cuts = cuts_of(&v, Some(&y), 255, &mut a);
            let rows = b.sort(&v, Some(&y));
            let want = target_cuts(rows, 255);
            assert!(cuts.windows(2).all(|w| w[0] < w[1]), "{k}");
            assert!(cuts.len() + 2 >= want.len(), "{k}: {}", cuts.len());
            // Every bin has about as many rows as the one at the same place.
            let (cuts, want) = (below(rows, &cuts), below(rows, &want));
            let most = n / 255;
            for w in &want {
                let near = cuts.iter().map(|c| c.abs_diff(*w)).min();
                assert!(near < Some(most), "{k}: none of {cuts:?} near {w}");
            }
        }
    }

    #[test]
    fn repeated_values_are_cut_as_by_their_order() {
        let mut rng = Rng::seed_from_u64(2);
        let mut v: Vec<f64> = (0..CUT_SAMPLE)
            .map(|_| (900.0 * rng.next_f64()).floor())
            .collect();
        v[77] = f64::NAN;
        let y: Vec<f64> = v.iter().map(|v| v.sqrt()).collect();
        let (mut a, mut b) = (Sorter::default(), Sorter::default());
        let cuts = cuts_of(&v, Some(&y), 255, &mut a);
        assert_eq!(cuts, target_cuts(b.sort(&v, Some(&y)), 255));
    }
}

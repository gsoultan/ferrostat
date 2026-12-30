//! How the columns of a table enter a network: along a bent line each.
//!
//! A network fed the numbers themselves learns smooth functions of them, and
//! tables are full of steps and bends. So each column gets up to [`PIECES`] + 1
//! *knots*, at even shares of its values, and as many rows of weights: the
//! first layer reads a number as the point between two knots that it is at, and
//! takes the values there by drawing a line between those at the knots. That is
//! the piecewise linear encoding of Gorishniy, Rubachev and Babenko (*On
//! Embeddings for Numerical Features in Tabular Deep Learning*, 2022), whose
//! long rows of ones and zeros never exist here: a number costs two rows of the
//! table, however many pieces there are.
//!
//! What trains is not the values at the knots, which would each learn from
//! their own few rows. A column has a weight for its *line*, the number that a
//! normal distribution has at the same rank, so that far values count for
//! little, and one for each piece, which is 0 before it, 1 behind it and rises
//! in between. Both are scaled to variance 1. [`Basis::table`] works out the
//! values at the knots from these weights and [`Basis::slopes`] brings the
//! slopes back.
//!
//! A column of one piece, such as one of zeros and ones, is *straight*: its
//! line says it all, and costs what a number costs any layer.

use std::ops::{Deref, DerefMut, Range};
use std::sync::Arc;

use super::dense::{by_lanes, mul, put, take};
use super::par;
use super::tree::simd::fused;
use crate::engine::NetMarks;
use crate::error::Result;
use crate::linalg::Matrix;
use crate::ml::try_vec;
use crate::tensor::gemm::{gemm, Mat};

/// The most pieces of a column, and rows for each of them.
const PIECES: usize = 16;
const FEW: usize = 16;

/// Rows, and columns of them, that are done together, so that both the rows'
/// outputs and the columns' knots stay in the nearest cache.
const NEAR: [usize; 2] = [64, 4];

/// Rows whose places in a column are found together.
const AT_ONCE: usize = 32;

/// Room for each column's knots.
const ROOM: usize = PIECES + 1;

// A GPU has room for as many.
const _: () = assert!(ROOM == crate::engine::KNOTS);

/// Rows whose values the knots go by, at most.
pub(super) const SAMPLE: usize = 1 << 16;

/// The columns' knots.
///
/// What the first layer computes with is a table of rows, one number for each
/// output: the values at the knots of the columns that bend, one column's after
/// another's, then the weights of the straight ones. A row of the input enters
/// in that order too: where it is between the knots of each column that bends,
/// then the numbers of the straight ones.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Knots {
    columns: Vec<Column>,
    /// The numbers of the columns that bend, then those of the straight ones.
    order: Vec<usize>,
    /// Where the rows of the table of each column that bends start, and how
    /// many they are.
    cells: Vec<usize>,
    /// Of each column that bends how far along it, from 0 to 1, each knot is.
    ways: Vec<Line>,
    /// Each column's middle, and the columns whose pieces are too short for
    /// 32-bit floats of how far a number is from that.
    mids: Vec<f64>,
    short: Vec<usize>,
}

/// What each knot of a column gives.
pub(super) type Line = [f32; ROOM];

#[derive(Debug, Clone, PartialEq)]
struct Column {
    /// A value near all knots. Files hold 32-bit floats, and those of how far
    /// the knots are from it tell even seconds since 1970 apart.
    mid: f64,
    /// The knot before each piece, then infinity.
    at: [f64; PIECES],
    /// One over the length of each piece.
    by: [f64; PIECES],
    pieces: usize,
}

/// What the weights of the first layer stand for. There is a row of them for
/// each column's line, in the order in which columns enter, then one for each
/// piece of those that bend.
#[derive(Debug)]
pub(super) struct Basis {
    knots: Arc<Knots>,
    /// In the order in which the columns enter.
    scales: Vec<Scale>,
    /// The columns that bend: none if a network is to have only their lines.
    bent: usize,
}

/// A column's line and pieces.
#[derive(Debug, Clone)]
struct Scale {
    /// The line at each knot.
    line: Line,
    /// Each piece's mean and one over its standard deviation.
    mean: [f32; PIECES],
    scale: [f32; PIECES],
}

/// The number below which a standard normal variable is with chance `p`
/// (Acklam's approximation, to 1e-9 of the number).
fn normal(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let poly = |c: &[f64], x: f64| c.iter().fold(0.0, |s, c| s * x + c);
    let tail = |p: f64| {
        let q = (-2.0 * p.ln()).sqrt();
        poly(&C, q) / (poly(&D, q) * q + 1.0)
    };
    if p < 0.02425 {
        tail(p)
    } else if p > 1.0 - 0.02425 {
        -tail(1.0 - p)
    } else {
        let q = p - 0.5;
        let r = q * q;
        poly(&A, r) * q / (poly(&B, r) * r + 1.0)
    }
}

/// The 32-bit float next to `v`, which is finite.
fn single(v: f64) -> f64 {
    f64::from((v as f32).clamp(f32::MIN, f32::MAX))
}

impl Column {
    /// A column that is always about `mid`: a piece of no use.
    fn flat(mid: f64) -> Self {
        let mut c = Self {
            mid,
            at: [f64::INFINITY; PIECES],
            by: [0.0; PIECES],
            pieces: 1,
        };
        c.at[0] = mid;
        c.by[0] = single(1.0 / mid.abs().max(1.0));
        c
    }

    /// The knots of a column with the values `v`, which are put in order, at
    /// most `pieces` and one, what their weights stand for, and what they do
    /// in a network that has only lines: there the line is the number itself.
    fn new(v: &mut [f64], pieces: usize) -> (Self, [Scale; 2]) {
        v.sort_unstable_by(f64::total_cmp);
        let mut c = Self::flat(single(v.get(v.len() / 2).copied().unwrap_or(0.0)));
        let mut s = Scale {
            line: [0.0; ROOM],
            mean: [0.0; PIECES],
            scale: [0.0; PIECES],
        };
        let mut plain = s.clone();
        let n = v.len();
        // The knots as they are kept, and the values they are of.
        let mut at = [f64::INFINITY; ROOM];
        let mut of = [f64::INFINITY; ROOM];
        let mut many = 0;
        let mut put = |x: f64| {
            let kept = c.mid + single(x - c.mid);
            if many == 0 || kept > at[many - 1] {
                (at[many], of[many]) = (kept, x);
                many += 1;
            }
        };
        let distinct = 1 + v
            .windows(2)
            .filter(|w| w[0] < w[1])
            .take(pieces + 1)
            .count();
        if distinct <= pieces + 1 {
            v.iter().for_each(|&x| put(x));
        } else {
            (0..=pieces).for_each(|q| put(v[q * (n - 1) / pieces]));
        }
        if many < 2 {
            return (c, [s, plain]);
        }
        c.pieces = many - 1;
        for k in 0..c.pieces {
            c.at[k] = at[k];
            c.by[k] = single(1.0 / (at[k + 1] - at[k]));
        }
        for (line, of) in s.line.iter_mut().zip(of).take(many) {
            let (below, upto) = (
                v.partition_point(|x| *x < of),
                v.partition_point(|x| *x <= of),
            );
            *line = normal((below + upto) as f64 / 2.0 / n as f64) as f32;
        }
        // Of each piece the rows, their shares of it and the squares of these;
        // and of the line.
        let mut sums = [[0.0f64; 3]; PIECES];
        let (mut sum, mut square) = (0.0, 0.0);
        for &x in v.iter() {
            let [p] = c.place(&[x]);
            let k = p as usize;
            let part = f64::from(p) - k as f64;
            let line = f64::from(s.line[k]) * (1.0 - part) + f64::from(s.line[k + 1]) * part;
            sum += line;
            square += line * line;
            for (s, v) in sums[k].iter_mut().zip([1.0, part, part * part]) {
                *s += v;
            }
        }
        let rows = n as f64;
        let mut behind = rows;
        for (k, [here, share, squares]) in sums.into_iter().enumerate().take(c.pieces) {
            // The rows behind a piece are at 1.
            behind -= here;
            let mean = (share + behind) / rows;
            let var = (squares + behind) / rows - mean * mean;
            s.mean[k] = mean as f32;
            s.scale[k] = (1.0 / var.max(1e-12).sqrt()) as f32;
        }
        let mean = sum / rows;
        let sd = (square / rows - mean * mean).max(1e-12).sqrt();
        for l in &mut s.line[..many] {
            *l = ((f64::from(*l) - mean) / sd) as f32;
        }
        // The numbers between the least and the largest, as shares of the way.
        let (from, by) = (at[0], 1.0 / (at[many - 1] - at[0]));
        let share = |x: f64| (x - from) * by;
        let mean = v.iter().map(|&x| share(x)).sum::<f64>() / rows;
        let var = v.iter().map(|&x| (share(x) - mean).powi(2)).sum::<f64>() / rows;
        let sd = var.sqrt().max(1e-12);
        for (l, &x) in plain.line.iter_mut().zip(&at[..many]) {
            *l = ((share(x) - mean) / sd) as f32;
        }
        (c, [s, plain])
    }

    /// Where each of `x` is: the number of the knot before it, and the share
    /// of the piece after that. Where no number is stays none, so that the
    /// answer is none.
    #[inline(always)]
    fn place<const N: usize>(&self, x: &[f64; N]) -> [f32; N] {
        // Each piece is passed, not reached, or the one: the shares of all of
        // them add up to the place.
        let mut sums = [0.0f64; N];
        for (at, by) in self.at.iter().zip(&self.by).take(self.pieces) {
            for (sum, x) in sums.iter_mut().zip(x) {
                let share = (x - at) * by;
                let share = if share < 0.0 { 0.0 } else { share };
                *sum += if share > 1.0 { 1.0 } else { share };
            }
        }
        // Short of the last knot, so that there is always one after it. A
        // column of one piece is only ever multiplied.
        let end = self.pieces as f32;
        let end = if self.pieces > 1 {
            end.next_down()
        } else {
            end
        };
        sums.map(|sum| {
            let p = sum as f32;
            if p > end {
                end
            } else {
                p
            }
        })
    }

    /// Whether 32-bit floats of how far numbers are from the middle say where in
    /// a piece they are, to half a step of a device's places.
    fn plain(&self) -> bool {
        const FAR: f64 = 2048.0;
        let pieces = self.at.iter().zip(&self.by).take(self.pieces);
        pieces.into_iter().all(|(at, &by)| {
            let from = at - self.mid;
            (1e-30..1e30).contains(&by) && from.abs().max((from + 1.0 / by).abs()) * by <= FAR
        })
    }

    /// How far along the column, from 0 to 1, each knot is.
    fn way(&self) -> Line {
        // Too long a column for 32-bit floats is never any way along.
        let long = |by: f64| if by > 0.0 { 1.0 / by } else { 0.0 };
        let all: f64 = self.by.iter().map(|&by| long(by)).sum();
        let (mut way, mut at) = ([0.0; ROOM], 0.0);
        if all > 0.0 && all.is_finite() {
            for (w, &by) in way[1..].iter_mut().zip(&self.by) {
                at += long(by) / all;
                *w = at as f32;
            }
        }
        way
    }
}

/// Writes over the places of `x`, rows of `d` columns, what is between the
/// numbers of the two knots there: for the columns from `first` on, each of
/// which has a line.
fn follow<'a>(
    x: &mut [f32],
    d: usize,
    first: usize,
    lines: impl Iterator<Item = &'a Line> + Clone,
) {
    fused(
        #[inline(always)]
        |fma| {
            for x in x.chunks_exact_mut(d) {
                for (x, line) in x[first..].iter_mut().zip(lines.clone()) {
                    let (k, part) = apart(*x);
                    if let Some([a, b]) = line.get(k..k + 2) {
                        *x = mul(fma, part, b - a, *a);
                    }
                }
            }
        },
    );
}

/// Where each of some parts of these lengths starts, and the end of the last.
fn starts(of: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut at = 0;
    let ends = of.map(|n| {
        at += n;
        at
    });
    std::iter::once(0).chain(ends).collect()
}

impl Knots {
    fn of(columns: Vec<Column>) -> Self {
        let all = 0..columns.len();
        let (mut order, straight): (Vec<_>, Vec<_>) = all.partition(|&j| columns[j].pieces > 1);
        let cells = starts(order.iter().map(|&j| columns[j].pieces + 1));
        let ways = order.iter().map(|&j| columns[j].way()).collect();
        order.extend(straight);
        let short = (0..columns.len()).filter(|&j| !columns[j].plain());
        Self {
            short: short.collect(),
            mids: columns.iter().map(|c| c.mid).collect(),
            columns,
            order,
            cells,
            ways,
        }
    }

    /// Columns that bend.
    fn bent(&self) -> usize {
        self.cells.len() - 1
    }

    /// The knots of columns of which [`mids`](Self::mids) and
    /// [`parts`](Self::parts) tell this, unless they tell it of none.
    pub fn read(mids: &[f64], column: &[i32], from: &[f64], by: &[f64]) -> Option<Self> {
        let mut columns: Vec<_> = mids.iter().map(|&mid| Column::flat(mid)).collect();
        let mut last = None;
        for ((&j, &from), &by) in column.iter().zip(from).zip(by) {
            let j = usize::try_from(j).ok()?;
            let c = columns.get_mut(j)?;
            let k = if last == Some(j) { c.pieces } else { 0 };
            let from = c.mid + from;
            if last.map_or(0, |l| l + usize::from(k == 0)) != j || k > 0 && !(from > c.at[k - 1]) {
                return None;
            }
            *c.at.get_mut(k)? = from;
            c.by[k] = by;
            c.pieces = k + 1;
            last = Some(j);
        }
        let all = last.map_or(0, |l| l + 1) == mids.len();
        let finite = (columns.iter())
            .all(|c| (c.at.iter().zip(&c.by).take(c.pieces)).all(|(a, b)| (a * b).is_finite()));
        (all && finite).then(|| Self::of(columns))
    }

    /// A value near each column's knots.
    pub fn mids(&self) -> impl Iterator<Item = f64> + '_ {
        self.mids.iter().copied()
    }

    /// Of every piece its column, how far the knot before it is from the
    /// column's middle, and one over its length.
    pub fn parts(&self) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
        (self.columns.iter().enumerate())
            .flat_map(|(j, c)| (0..c.pieces).map(move |k| (j, c.at[k] - c.mid, c.by[k])))
    }

    /// All columns' pieces.
    pub fn pieces(&self) -> usize {
        self.columns.iter().map(|c| c.pieces).sum()
    }

    /// Rows of the table, and how many of them are of columns that bend.
    pub fn rows(&self) -> [usize; 2] {
        let cells = self.cells.last().copied().unwrap_or(0);
        [cells + self.order.len() - self.bent(), cells]
    }

    /// Writes how the rows `x` enter: straight columns by their share of the
    /// one piece.
    pub fn place(&self, x: &[f64], out: &mut [f32]) {
        let d = self.order.len();
        fused(
            #[inline(always)]
            |_| {
                for (x, out) in x.chunks(d * AT_ONCE).zip(out.chunks_mut(d * AT_ONCE)) {
                    self.lot(out, |i| x.get(i * d..).unwrap_or_default());
                }
            },
        );
    }

    /// Writes how some `rows` of `x` enter.
    pub fn pick(&self, x: &Matrix, rows: &[u32], out: &mut [f32]) {
        let (x, d) = (x.as_slice(), self.order.len());
        fused(
            #[inline(always)]
            |_| {
                let lots = rows.chunks(AT_ONCE).zip(out.chunks_mut(d * AT_ONCE));
                for (rows, out) in lots {
                    let row = |i: usize| rows.get(i).map(|&r| r as usize * d);
                    self.lot(out, |i| {
                        row(i).and_then(|at| x.get(at..)).unwrap_or_default()
                    });
                }
            },
        );
    }

    /// Writes how far the numbers of some `rows` of `x` are from their columns'
    /// middles, for a device that has the [`marks`](Self::marks) and finds out how
    /// the rows enter. If there is room for more numbers than columns in a row,
    /// its last ones stay as they are.
    pub fn near(&self, x: &Matrix, rows: &[u32], out: &mut [f32]) {
        let (x, d) = (x.as_slice(), self.mids.len());
        let wide = (out.len() / rows.len().max(1)).max(1);
        fused(
            #[inline(always)]
            |_| {
                for (&r, out) in rows.iter().zip(out.chunks_exact_mut(wide)) {
                    let row = x.get(r as usize * d..).unwrap_or_default();
                    for ((o, x), mid) in out.iter_mut().zip(row).zip(&self.mids) {
                        *o = (x - mid) as f32;
                    }
                    for &j in &self.short {
                        if let (Some(o), Some(&x)) = (out.get_mut(j), row.get(j)) {
                            [*o] = self.columns[j].place(&[x]);
                        }
                    }
                }
            },
        );
    }

    /// For each column, in the order in which they enter, how what
    /// [`near`](Self::near) writes becomes the place at which it does.
    pub fn marks(&self) -> Vec<NetMarks> {
        let one = |&j: &usize| {
            let c = &self.columns[j];
            let own = c.at.iter().zip(&c.by).take(c.pieces).enumerate();
            let pieces = own.map(|(k, (at, by))| match self.short.contains(&j) {
                // It writes the place itself.
                true => [k as f32, 1.0],
                false => [(at - c.mid) as f32, *by as f32],
            });
            NetMarks {
                column: j,
                pieces: pieces.collect(),
            }
        };
        self.order.iter().map(one).collect()
    }

    /// Writes how up to [`AT_ONCE`] rows enter, each of which is the start of what
    /// `row` gives.
    #[inline(always)]
    fn lot<'a>(&self, out: &mut [f32], row: impl Fn(usize) -> &'a [f64]) {
        let d = self.order.len();
        let rows: [&[f64]; AT_ONCE] = std::array::from_fn(row);
        for (i, &j) in self.order.iter().enumerate() {
            let v = rows.map(|r| r.get(j).copied().unwrap_or(0.0));
            let v = self.columns[j].place(&v);
            for (o, v) in out[i..].iter_mut().step_by(d).zip(v) {
                *o = v;
            }
        }
    }

    /// The table for `rises`, `out` numbers for each piece: how far the
    /// outputs rise along it from 0 at the column's first knot.
    pub fn risen(&self, rises: &[f32], out: usize) -> Result<Lined> {
        let mut table = Lined::new(self.rows()[0] * out)?;
        let from = starts(self.columns.iter().map(|c| c.pieces));
        let (bent, straight) = table.split_at_mut(self.rows()[1] * out);
        let (first, last) = self.order.split_at(self.bent());
        for (&j, w) in first.iter().zip(self.cells.windows(2)) {
            let mut rest = &mut bent[w[0] * out..w[1] * out];
            for rise in rises[from[j] * out..from[j + 1] * out].chunks_exact(out) {
                let (a, more) = rest.split_at_mut(out);
                for ((o, a), r) in more.iter_mut().zip(a).zip(rise) {
                    *o = *a + r;
                }
                rest = more;
            }
        }
        for (&j, t) in last.iter().zip(straight.chunks_exact_mut(out)) {
            t.copy_from_slice(&rises[from[j] * out..][..out]);
        }
        Ok(table)
    }

    /// Writes how far along its columns, from 0 to 1, each of the rows `x` is
    /// over how they enter.
    pub fn along(&self, x: &mut [f32]) {
        follow(x, self.order.len(), 0, self.ways.iter());
    }

    /// The first layer for what [`along`](Self::along) writes, if its outputs,
    /// of which `rises` has `out` numbers for each piece, rise evenly along
    /// each column.
    pub fn even(&self, rises: &[f32], out: usize) -> Result<Lined> {
        let mut all = Lined::new(self.order.len() * out)?;
        let from = starts(self.columns.iter().map(|c| c.pieces));
        for (&j, all) in self.order.iter().zip(all.chunks_exact_mut(out)) {
            for rise in rises[from[j] * out..from[j + 1] * out].chunks_exact(out) {
                all.iter_mut().zip(rise).for_each(|(a, r)| *a += r);
            }
        }
        Ok(all)
    }

    /// Writes the first layer's outputs, `out` numbers a row, for the rows `x`
    /// as they enter.
    pub fn forward(&self, x: &[f32], table: &[f32], out: usize, y: &mut [f32]) -> Result<()> {
        let (d, bent) = (self.order.len(), self.bent());
        let (cells, straight) = table.split_at(self.rows()[1] * out);
        let dims = [y.len() / out, d - bent, out];
        let of = Mat::rows(&x[bent.min(x.len())..], d);
        gemm(of, Mat::rows(straight, out), y, out, dims, false, true)?;
        match out {
            32 => self.ahead::<32>(x, cells, y),
            64 => self.ahead::<64>(x, cells, y),
            _ => fused(
                #[inline(always)]
                |fma| {
                    for (x, y) in x.chunks_exact(d).zip(y.chunks_exact_mut(out)) {
                        for (p, cell) in x[..bent].iter().zip(&self.cells) {
                            let (k, part) = apart(*p);
                            let (a, b) = cells[(cell + k) * out..][..2 * out].split_at(out);
                            for ((y, a), b) in y.iter_mut().zip(a).zip(b) {
                                *y = mul(fma, 1.0 - part, *a, *y);
                                *y = mul(fma, part, *b, *y);
                            }
                        }
                    }
                },
            ),
        }
        Ok(())
    }

    fn ahead<const W: usize>(&self, x: &[f32], cells: &[f32], y: &mut [f32]) {
        let (d, [rows, columns]) = (self.order.len(), NEAR);
        let (cells, y) = (cells.as_chunks::<W>().0, y.as_chunks_mut::<W>().0);
        fused(
            #[inline(always)]
            |fma| {
                for (x, y) in x.chunks(d * rows).zip(y.chunks_mut(rows)) {
                    for (i, at) in self.cells[..self.bent()].chunks(columns).enumerate() {
                        for (x, y) in x.chunks_exact(d).zip(&mut *y) {
                            let mut sum = *y;
                            for (p, at) in x[i * columns..].iter().zip(at) {
                                let (k, part) = apart(*p);
                                let Some([a, b]) = cells.get(at + k..at + k + 2) else {
                                    continue;
                                };
                                for ((y, a), b) in sum.iter_mut().zip(a).zip(b) {
                                    *y = mul(fma, 1.0 - part, *a, *y);
                                    *y = mul(fma, part, *b, *y);
                                }
                            }
                            *y = sum;
                        }
                    }
                }
            },
        );
    }

    /// Writes the slopes by the table's numbers for those by the outputs, `dy`.
    pub fn back(&self, x: &[f32], dy: &[f32], out: usize, table: &mut [f32]) -> Result<()> {
        let (d, bent) = (self.order.len(), self.bent());
        let (cells, straight) = table.split_at_mut(self.rows()[1] * out);
        let dims = [d - bent, dy.len() / out, out];
        let of = Mat::rows(&x[bent.min(x.len())..], d).t();
        gemm(of, Mat::rows(dy, out), straight, out, dims, false, true)?;
        cells.fill(0.0);
        match out {
            32 => self.behind::<32>(x, dy, cells),
            64 => self.behind::<64>(x, dy, cells),
            _ => fused(
                #[inline(always)]
                |fma| {
                    for (x, dy) in x.chunks_exact(d).zip(dy.chunks_exact(out)) {
                        for (p, cell) in x[..bent].iter().zip(&self.cells) {
                            let (k, part) = apart(*p);
                            let t = &mut cells[(cell + k) * out..][..2 * out];
                            let (a, b) = t.split_at_mut(out);
                            for ((y, a), b) in dy.iter().zip(a).zip(b) {
                                *a = mul(fma, 1.0 - part, *y, *a);
                                *b = mul(fma, part, *y, *b);
                            }
                        }
                    }
                },
            ),
        }
        Ok(())
    }

    fn behind<const W: usize>(&self, x: &[f32], dy: &[f32], cells: &mut [f32]) {
        let (d, [rows, columns]) = (self.order.len(), NEAR);
        let (cells, dy) = (cells.as_chunks_mut::<W>().0, dy.as_chunks::<W>().0);
        fused(
            #[inline(always)]
            |fma| {
                for (x, dy) in x.chunks(d * rows).zip(dy.chunks(rows)) {
                    for (i, at) in self.cells[..self.bent()].chunks(columns).enumerate() {
                        for (x, dy) in x.chunks_exact(d).zip(dy) {
                            for (p, at) in x[i * columns..].iter().zip(at) {
                                let (k, part) = apart(*p);
                                let Some([a, b]) = cells.get_mut(at + k..at + k + 2) else {
                                    continue;
                                };
                                for ((y, a), b) in dy.iter().zip(a).zip(b) {
                                    *a = mul(fma, 1.0 - part, *y, *a);
                                    *b = mul(fma, part, *y, *b);
                                }
                            }
                        }
                    }
                }
            },
        );
    }
}

/// The knot before a place, or the one before that at a share of 1, and the
/// share of the piece after it.
#[inline(always)]
fn apart(p: f32) -> (usize, f32) {
    // The nearest whole number of half less, in the low bits of a large float:
    // turning floats into whole numbers takes several times as long.
    let big = 12_582_912.0f32;
    let t = (p - 0.5) + big;
    ((t.to_bits() & 0xFF) as usize, p - (t - big))
}

/// Numbers from the start of a line of the cache on: vectors of a line's
/// length that lie across two take twice as long to read.
#[derive(Debug, Default)]
pub(super) struct Lined {
    room: Vec<f32>,
    at: Range<usize>,
}

impl Lined {
    /// `n` zeros.
    pub fn new(n: usize) -> Result<Self> {
        let room = try_vec(n + 16, 0.0f32)?;
        let from = room.as_ptr().align_offset(64).min(16);
        Ok(Self {
            room,
            at: from..from + n,
        })
    }
}

impl Deref for Lined {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        &self.room[self.at.clone()]
    }
}

impl DerefMut for Lined {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.room[self.at.clone()]
    }
}

impl Basis {
    /// Knots for the columns of `x`: for networks whose first layer bends, and
    /// for those that have only the columns' lines.
    pub fn new(x: &Matrix) -> [Arc<Self>; 2] {
        let (n, d) = x.shape();
        let rows = n.min(SAMPLE);
        // Many columns of few rows have fewer pieces, or there would be more
        // weights than rows for them.
        let pieces = (n / FEW).min(n / (2 * d.max(1))).clamp(1, PIECES);
        let mut slots: Vec<Option<(Column, [Scale; 2])>> = vec![None; d];
        par::rows(&mut slots, 1, rows * 16, |first, slots| {
            let mut v = vec![0.0; rows];
            for (j, slot) in slots.iter_mut().enumerate() {
                for (i, v) in v.iter_mut().enumerate() {
                    *v = x[((i as u64 * n as u64 / rows as u64) as usize, first + j)];
                }
                *slot = Some(Column::new(&mut v, pieces));
            }
        });
        let (columns, scales): (Vec<_>, Vec<_>) = slots.into_iter().flatten().unzip();
        let knots = Arc::new(Knots::of(columns));
        [knots.bent(), 0].map(|bent| {
            let which = usize::from(bent == 0);
            Arc::new(Self {
                scales: (knots.order.iter())
                    .map(|&j| scales[j][which].clone())
                    .collect(),
                knots: Arc::clone(&knots),
                bent,
            })
        })
    }

    pub fn knots(&self) -> &Arc<Knots> {
        &self.knots
    }

    /// Columns.
    pub fn columns(&self) -> usize {
        self.scales.len()
    }

    /// Where the knots of each column that bends start, and the end of the last.
    pub fn cells(&self) -> &[usize] {
        &self.knots.cells[..=self.bent]
    }

    /// The columns' lines at their knots, in the order in which they enter.
    pub fn lines(&self) -> Vec<Line> {
        self.scales.iter().map(|s| s.line).collect()
    }

    /// Of each column that bends its pieces' means, and one over their
    /// deviations.
    pub fn pieces(&self) -> Vec<[[f32; 2]; PIECES]> {
        let both = |s: &Scale| std::array::from_fn(|k| [s.mean[k], s.scale[k]]);
        self.scales[..self.bent].iter().map(both).collect()
    }

    /// Whether the outputs rise evenly along each column.
    pub fn even(&self) -> bool {
        self.bent == 0
    }

    /// Rows of weights.
    pub fn weights(&self) -> usize {
        self.columns() + self.rows()[1] - self.bent
    }

    /// Rows of the table, and how many of them are of columns that bend.
    pub fn rows(&self) -> [usize; 2] {
        if self.bent > 0 {
            self.knots.rows()
        } else {
            [self.columns(), 0]
        }
    }

    /// Makes what the first layer is given in training of the rows `x` as they
    /// enter: the columns that do not bend by their line.
    pub fn enter(&self, x: &mut [f32]) {
        let lines = self.scales[self.bent..].iter().map(|s| &s.line);
        follow(x, self.columns(), self.bent, lines);
    }

    /// Writes the first layer's outputs, `out` numbers a row, for the rows `x`
    /// that [`enter`](Self::enter) made.
    pub fn forward(&self, x: &[f32], table: &[f32], out: usize, y: &mut [f32]) -> Result<()> {
        if self.bent > 0 {
            return self.knots.forward(x, table, out, y);
        }
        let (d, of) = (self.columns(), Mat::rows(x, self.columns()));
        let dims = [y.len() / out, d, out];
        gemm(of, Mat::rows(table, out), y, out, dims, false, true)
    }

    /// Writes the slopes by the table's numbers for those by the outputs, `dy`.
    pub fn back(&self, x: &[f32], dy: &[f32], out: usize, table: &mut [f32]) -> Result<()> {
        if self.bent > 0 {
            return self.knots.back(x, dy, out, table);
        }
        let (d, of) = (self.columns(), Mat::rows(x, self.columns()));
        let dims = [d, dy.len() / out, out];
        gemm(of.t(), Mat::rows(dy, out), table, out, dims, false, true)
    }

    /// Of each column that bends the line and pieces, and its rows of the
    /// pieces' weights and of the table, for `out` numbers a row.
    fn each(&self, out: usize) -> impl Iterator<Item = (&Scale, [Range<usize>; 2])> {
        let cells = self.knots.cells.windows(2).enumerate().take(self.bent);
        (self.scales.iter().zip(cells)).map(move |(s, (j, c))| {
            // One row fewer than the table has for each column.
            let pieces = (c[0] - j) * out..(c[1] - j - 1) * out;
            (s, [pieces, c[0] * out..c[1] * out])
        })
    }

    /// Writes the table for the weights `w`, `out` numbers a row.
    pub fn table(&self, w: &[f32], out: usize, table: &mut [f32]) {
        let (lines, all) = w.split_at(self.columns() * out);
        let (cells, straight) = table.split_at_mut(self.rows()[1] * out);
        let (bent, rest) = lines.split_at(self.bent * out);
        straight.copy_from_slice(rest);
        fused(
            #[inline(always)]
            |fma| {
                for ((s, [of, to]), line) in self.each(out).zip(bent.chunks_exact(out)) {
                    let (w, cells) = (&all[of], &mut cells[to]);
                    by_lanes!(out, table_lanes(fma, s, [line, w], cells));
                }
            },
        );
    }

    /// Writes the slopes by the weights for those by the table's numbers.
    pub fn slopes(&self, table: &[f32], out: usize, w: &mut [f32]) {
        let (lines, all) = w.split_at_mut(self.columns() * out);
        let (cells, straight) = table.split_at(self.rows()[1] * out);
        let (bent, rest) = lines.split_at_mut(self.bent * out);
        rest.copy_from_slice(straight);
        fused(
            #[inline(always)]
            |fma| {
                for ((s, [to, of]), line) in self.each(out).zip(bent.chunks_exact_mut(out)) {
                    let (w, cells) = (&mut all[to], &cells[of]);
                    by_lanes!(out, slopes_lanes(fma, s, cells, line, w));
                }
            },
        );
    }

    /// How far the outputs, `out` numbers, rise along each piece for the
    /// weights `w`. What they are at the columns' first knots is added to
    /// `first`.
    pub fn rises(&self, w: &[f32], out: usize, first: &mut [f32]) -> Result<Vec<f32>> {
        let knots = &self.knots;
        let mut table = Lined::new(self.rows()[0] * out)?;
        self.table(w, out, &mut table);
        let mut rises = try_vec(knots.pieces() * out, 0.0)?;
        let to = starts(knots.columns.iter().map(|c| c.pieces));
        let (cells, straight) = table.split_at(self.rows()[1] * out);
        let (bent, last) = knots.order.split_at(self.bent);
        for (&j, c) in bent.iter().zip(knots.cells.windows(2)) {
            let t = &cells[c[0] * out..c[1] * out];
            first.iter_mut().zip(t).for_each(|(f, t)| *f += t);
            let steps = t.iter().zip(&t[out..]);
            for (o, (a, b)) in rises[to[j] * out..].iter_mut().zip(steps) {
                *o = b - a;
            }
        }
        let lines = self.scales[self.bent..].iter().map(|s| &s.line);
        for ((&j, line), t) in last.iter().zip(lines).zip(straight.chunks_exact(out)) {
            first.iter_mut().zip(t).for_each(|(f, t)| *f += line[0] * t);
            let rises = rises[to[j] * out..to[j + 1] * out].chunks_exact_mut(out);
            for (rise, w) in rises.zip(line.windows(2)) {
                for (o, t) in rise.iter_mut().zip(t) {
                    *o = (w[1] - w[0]) * t;
                }
            }
        }
        Ok(rises)
    }
}

/// Writes the numbers from `at` on of a column's rows of the table, for those
/// of its line and pieces.
#[inline(always)]
fn table_lanes<const W: usize>(
    at: usize,
    fma: bool,
    s: &Scale,
    [line, pieces]: [&[f32]; 2],
    cells: &mut [f32],
) {
    let out = line.len();
    let line = take::<W>(line, at);
    let mut v = line.map(|l| s.line[0] * l);
    for ((w, mean), scale) in pieces.chunks_exact(out).zip(&s.mean).zip(&s.scale) {
        let (w, by) = (take::<W>(w, at), -mean * scale);
        for i in 0..W {
            v[i] = mul(fma, by, w[i], v[i]);
        }
    }
    let (first, rest) = cells.split_at_mut(out);
    put(first, at, v);
    let steps = s.line.windows(2).map(|w| w[1] - w[0]);
    let pieces = pieces.chunks_exact(out).zip(&s.scale).zip(steps);
    for (cell, ((w, scale), up)) in rest.chunks_exact_mut(out).zip(pieces) {
        let w = take::<W>(w, at);
        for i in 0..W {
            v[i] = mul(fma, *scale, w[i], mul(fma, up, line[i], v[i]));
        }
        put(cell, at, v);
    }
}

/// Writes the slopes by the numbers from `at` on of a column's `line` and
/// `pieces`, for those by its rows of the table.
#[inline(always)]
fn slopes_lanes<const W: usize>(
    at: usize,
    fma: bool,
    s: &Scale,
    cells: &[f32],
    line: &mut [f32],
    pieces: &mut [f32],
) {
    let out = line.len();
    let (mut along, mut all) = ([0.0; W], [0.0; W]);
    for (cell, by) in cells.chunks_exact(out).zip(&s.line) {
        let cell = take::<W>(cell, at);
        for i in 0..W {
            along[i] = mul(fma, *by, cell[i], along[i]);
        }
    }
    put(line, at, along);
    for cell in cells.chunks_exact(out) {
        let cell = take::<W>(cell, at);
        for i in 0..W {
            all[i] += cell[i];
        }
    }
    // A piece moves the knots after it.
    let mut after = all;
    let scales = s.mean.iter().zip(&s.scale);
    let pieces = pieces.chunks_exact_mut(out).zip(cells.chunks_exact(out));
    for ((w, cell), (mean, scale)) in pieces.zip(scales) {
        let (cell, mut v) = (take::<W>(cell, at), [0.0; W]);
        for i in 0..W {
            after[i] -= cell[i];
        }
        for i in 0..W {
            v[i] = scale * mul(fma, -mean, all[i], after[i]);
        }
        put(w, at, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Rng;

    /// Even values, two, always one, a few, and some far out.
    fn table(n: usize, rng: &mut Rng) -> Matrix {
        let x: Vec<f64> = (0..n)
            .flat_map(|_| {
                let v = rng.standard_normal();
                let two = f64::from(u8::from(v > 0.5));
                [v, two, 3.0, (4.0 * rng.next_f64()).floor(), (3.0 * v).exp()]
            })
            .collect();
        Matrix::from_vec(n, 5, x).unwrap()
    }

    #[test]
    fn slopes_are_those_of_the_lines() {
        let mut rng = Rng::seed_from_u64(4);
        let n = 300;
        let x = table(n, &mut rng);
        let both = Basis::new(&x);
        let knots = Arc::clone(both[0].knots());
        assert_eq!(knots.order, [0, 3, 4, 1, 2]);
        assert_eq!(both[0].weights(), 5 + 16 + 3 + 16);
        assert_eq!(both[0].rows(), [17 + 4 + 17 + 2, 17 + 4 + 17]);
        assert_eq!((both[1].weights(), both[1].rows()), (5, [5, 0]));
        let (mut at, mut kept) = (vec![0.0f32; n * 5], vec![0.0f32; n * 5]);
        for (basis, out) in [3, 32, 64]
            .iter()
            .flat_map(|&o| both.iter().map(move |b| (b, o)))
        {
            knots.place(x.as_slice(), &mut kept);
            at.copy_from_slice(&kept);
            basis.enter(&mut at);
            let mut random =
                |n: usize| -> Vec<f32> { (0..n).map(|_| rng.standard_normal() as f32).collect() };
            let (w, dy) = (random(basis.weights() * out), random(n * out));
            let mut table = vec![0.0; basis.rows()[0] * out];
            basis.table(&w, out, &mut table);
            let mut y = vec![0.0; n * out];
            basis.forward(&at, &table, out, &mut y).unwrap();
            // Each output has mean 0 over the rows.
            for k in 0..out {
                let mean = y.iter().skip(k).step_by(out).sum::<f32>() / n as f32;
                assert!(mean.abs() < 1e-4, "{mean}");
            }
            // The same but for what it is at the first knots, from its rises.
            let mut first = vec![0.0; out];
            let rises = basis.rises(&w, out, &mut first).unwrap();
            let mut again = vec![0.0; n * out];
            let risen = knots.risen(&rises, out).unwrap();
            knots.forward(&kept, &risen, out, &mut again).unwrap();
            for (a, y) in again.chunks_exact(out).zip(y.chunks_exact(out)) {
                for ((a, f), y) in a.iter().zip(&first).zip(y) {
                    assert!((a + f - y).abs() < 1e-4, "{a} + {f}, not {y}");
                }
            }
            if basis.bent == 0 {
                let mut along = kept.clone();
                knots.along(&mut along);
                let even = knots.even(&rises, out).unwrap();
                basis.forward(&along, &even, out, &mut again).unwrap();
                for (a, y) in again.chunks_exact(out).zip(y.chunks_exact(out)) {
                    for ((a, f), y) in a.iter().zip(&first).zip(y) {
                        assert!((a + f - y).abs() < 1e-4, "{a} + {f}, not {y}");
                    }
                }
            }
            // The outputs are linear in the weights, so their product with `dy`
            // is that of the weights with the slopes.
            let dot = |a: &[f32], b: &[f32]| -> f64 {
                a.iter().zip(b).map(|(a, b)| f64::from(a * b)).sum()
            };
            basis.back(&at, &dy, out, &mut table).unwrap();
            let mut g = vec![0.0; w.len()];
            basis.slopes(&table, out, &mut g);
            let (a, b) = (dot(&y, &dy), dot(&w, &g));
            assert!((a - b).abs() < 1e-3 * a.abs().max(10.0), "{a} {b}");
        }
    }

    #[test]
    fn knots_are_read_again() {
        let mut rng = Rng::seed_from_u64(5);
        for n in [1, 2, 20, 40, 1000] {
            let mut x = table(n, &mut rng);
            // Seconds since 1970, of which 32-bit floats tell every 128th.
            for i in 0..n {
                x[(i, 4)] = 1.7e9 + 1.5 * i as f64;
            }
            let knots = Arc::clone(Basis::new(&x)[0].knots());
            let mids: Vec<f64> = knots.mids().collect();
            let mut parts = (Vec::new(), Vec::new(), Vec::new());
            for (j, from, by) in knots.parts() {
                parts.0.push(i32::try_from(j).unwrap());
                parts.1.push(f64::from(from as f32));
                parts.2.push(f64::from(by as f32));
            }
            assert_eq!(parts.0.len(), knots.pieces());
            assert_eq!(knots.columns[4].pieces, (n / FEW).clamp(1, PIECES));
            let (j, from, by) = &mut parts;
            assert_eq!(Knots::read(&mids, j, from, by).as_ref(), Some(&*knots));
            // Not so many columns, one out of order, or a knot that is none.
            assert_eq!(Knots::read(&mids[1..], j, from, by), None);
            assert_eq!(Knots::read(&[0.0; 6], j, from, by), None);
            j.swap(0, knots.pieces() - 1);
            assert_eq!(Knots::read(&mids, j, from, by), None);
            j.swap(0, knots.pieces() - 1);
            from[0] = f64::NAN;
            assert_eq!(Knots::read(&mids, j, from, by), None);
        }
    }

    #[test]
    fn places_are_between_two_knots() {
        let mut rng = Rng::seed_from_u64(6);
        let knots = Arc::clone(Basis::new(&table(500, &mut rng))[0].knots());
        for v in [
            f64::MIN,
            -1.0,
            0.0,
            0.3,
            1e9,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ] {
            let mut at = [0.0; 5];
            knots.place(&[v; 5], &mut at);
            let mut many = [0.0; 5 * 40];
            knots.place(&[v; 5 * 40], &mut many);
            for row in many.chunks(5) {
                assert_eq!(
                    row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    at.map(f32::to_bits)
                );
            }
            for (i, at) in at.iter().enumerate() {
                assert_eq!(at.is_nan(), v.is_nan());
                assert!(!(*at < 0.0), "{v}: {at}");
                if let Some(w) = knots.cells.get(i..i + 2) {
                    assert!((*at as usize) + 1 < w[1] - w[0], "{v}: {at}");
                } else {
                    assert!(!(*at > 1.0), "{v}: {at}");
                }
            }
        }
    }
}

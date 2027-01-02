//! Lines for trees whose nodes at one depth all ask the same question.
//!
//! All leaves of such a tree have their lines over the same few features. So what
//! a line needs of a row is one vector, whatever the row's leaf is: 1 and its values of
//! these features. A row's part of its leaf's least squares is that vector times
//! itself, a few vector instructions, and what the tree says of it the sum of that
//! vector times its leaf's. Rows need not be sorted by leaf for either.

use super::{paths, Draft, Liner, Solved, Sums, Values, NONE, NO_LINE};
use crate::error::Result;
use crate::ml::tree::bins::Bins;
use crate::ml::tree::grow::Tree;
use crate::ml::tree::simd::fused;
use crate::ml::{grown, try_vec};
use looma::prelude::*;

/// Numbers of a vector.
pub(in crate::ml::tree) const LANES: usize = 8;
/// The most features of a tree: 1, their values and one more number are a vector.
const MOST: usize = LANES - 2;
/// Rows turned from columns into vectors together.
pub(in crate::ml::tree) const TURN: usize = 16;
/// Rows whose products are added up in `f32`s before they go to `f64`s.
const RUN: usize = 1024;
/// At most so many runs of rows are added up side by side.
const PARTS: usize = 16;
/// At least so many leaves get their lines from one core.
const LEAVES: usize = 4;

/// 1, a row's values of the tree's features, and 0.
pub(in crate::ml::tree) type Row = [f32; LANES];

/// What some rows of a leaf add up to.
#[derive(Clone, Copy)]
pub(super) struct Heap {
    /// Their vectors times themselves and the Hessian, and last times the gradient.
    /// A vector's last number is the gradient by the Hessian here.
    products: [[f64; LANES]; LANES],
    /// The least and the largest code of each feature but that of missing values.
    lo: [u8; LANES],
    hi: [u8; LANES],
    rows: u32,
}

const NO_ROWS: Heap = Heap {
    products: [[0.0; LANES]; LANES],
    lo: [u8::MAX; LANES],
    hi: [0; LANES],
    rows: 0,
};

/// The products of a run's rows, and how many these are.
#[derive(Clone, Copy)]
pub(super) struct Cell {
    products: [Row; LANES],
    rows: u32,
}

const NO_CELL: Cell = Cell {
    products: [[0.0; LANES]; LANES],
    rows: 0,
};

/// What giving such trees their lines keeps from tree to tree.
#[derive(Clone, Default)]
pub(super) struct Sheet {
    /// The features of the last tree's lines.
    features: Vec<u32>,
    /// Every row's vector for them.
    rows: Vec<Row>,
    /// By part of the rows, then by leaf.
    heaps: Vec<Heap>,
    cells: Vec<Cell>,
    /// By leaf, its line, and what its rows' vectors are multiplied with.
    solved: Vec<Solved>,
    lines: Vec<Row>,
}

/// What the rows' parts read.
struct Task<'a> {
    at: &'a Values,
    bins: &'a Bins,
    features: &'a [u32],
    leaves: &'a [u8],
    grads: &'a [f32],
}

/// What a part of the rows writes.
struct Part<'a> {
    first: usize,
    rows: &'a mut [Row],
    heaps: &'a mut [Heap],
    cells: &'a mut [Cell],
}

/// The rows that columns have, [`TURN`] numbers of each.
#[inline(always)]
pub(in crate::ml::tree) fn turn(columns: &[[f32; TURN]; LANES]) -> [Row; TURN] {
    let mut rows = [[0.0; LANES]; TURN];
    for (j, row) in rows.iter_mut().enumerate() {
        for (v, column) in row.iter_mut().zip(columns) {
            *v = column[j];
        }
    }
    rows
}

/// The same for codes, each of a row's a byte of one number.
#[inline(always)]
fn turn_codes(columns: &[[u8; TURN]; LANES]) -> [u64; TURN] {
    let mut rows = [0; TURN];
    for (q, column) in columns.iter().enumerate() {
        for (row, c) in rows.iter_mut().zip(column) {
            *row |= u64::from(*c) << (8 * q);
        }
    }
    rows
}

impl Task<'_> {
    /// Adds up the rows of a part, whose leaves' sums start at nothing.
    #[inline(always)]
    fn add_up<const K: usize>(&self, fma: bool, part: Part<'_>) {
        let mut z = [[0.0f32; RUN]; K];
        let gaps: [Option<u8>; K] = std::array::from_fn(|q| {
            let f = self.features[q] as usize;
            (self.bins.kinds.missing[f]).then(|| self.bins.miss_code(f) as u8)
        });
        for (b, rows) in part.rows.chunks_mut(RUN).enumerate() {
            let (from, n) = (part.first + b * RUN, rows.len());
            let codes: [&[u8]; K] = std::array::from_fn(|q| {
                &self.bins.column(self.features[q] as usize)[from..from + n]
            });
            for q in 0..K {
                let f = self.features[q] as usize;
                self.at.read_on(f, from, codes[q], &mut z[q][..n]);
            }
            let (leaves, grads) = (&self.leaves[from..from + n], &self.grads[2 * from..]);
            let parts = rows.chunks_mut(TURN).zip(leaves.chunks(TURN));
            for (i, (rows, leaves)) in parts.enumerate() {
                let at = i * TURN;
                let (mut h, mut g) = ([1.0f32; TURN], [0.0f32; TURN]);
                let own = grads[2 * at..].as_chunks::<2>().0;
                for ((h, g), own) in h.iter_mut().zip(&mut g).zip(own) {
                    [*h, *g] = *own;
                }
                let mut v = [[0.0f32; TURN]; LANES];
                v[0] = [1.0; TURN];
                for q in 0..K {
                    v[q + 1].copy_from_slice(&z[q][at..at + TURN]);
                }
                for j in 0..TURN {
                    v[LANES - 1][j] = g[j] / h[j];
                }
                let mut low = [[0u8; TURN]; LANES];
                for q in 0..K {
                    let codes = &codes[q][at..];
                    match codes.first_chunk::<TURN>() {
                        Some(codes) => low[q] = *codes,
                        None => low[q][..codes.len()].copy_from_slice(codes),
                    }
                }
                let mut high = low;
                for (high, gap) in high.iter_mut().zip(gaps) {
                    if let Some(gap) = gap {
                        (high.iter_mut()).for_each(|c| *c = if *c == gap { 0 } else { *c });
                    }
                }
                let (v, low, high) = (turn(&v), turn_codes(&low), turn_codes(&high));
                for (j, (row, &l)) in rows.iter_mut().zip(leaves).enumerate() {
                    let (v, l) = (&v[j], usize::from(l));
                    let cell = &mut part.cells[l].products;
                    for i in 0..=K {
                        let by = h[j] * v[i];
                        for (p, v) in cell[i].iter_mut().zip(v) {
                            *p = madd(fma, by, *v, *p);
                        }
                    }
                    for (p, v) in cell[LANES - 1].iter_mut().zip(v) {
                        *p = madd(fma, g[j], *v, *p);
                    }
                    part.cells[l].rows += 1;
                    let heap = &mut part.heaps[l];
                    let (low, high) = (low[j].to_le_bytes(), high[j].to_le_bytes());
                    for q in 0..LANES {
                        heap.lo[q] = heap.lo[q].min(low[q]);
                        heap.hi[q] = heap.hi[q].max(high[q]);
                    }
                    *row = *v;
                    row[LANES - 1] = 0.0;
                }
            }
            for (heap, cell) in part.heaps.iter_mut().zip(&mut *part.cells) {
                if cell.rows == 0 {
                    continue;
                }
                heap.rows += cell.rows;
                for i in (0..=K).chain([LANES - 1]) {
                    for (a, b) in heap.products[i].iter_mut().zip(&cell.products[i]) {
                        *a += f64::from(*b);
                    }
                }
                *cell = NO_CELL;
            }
        }
    }
}

#[inline(always)]
fn madd(fma: bool, a: f32, b: f32, c: f32) -> f32 {
    if fma {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

impl Heap {
    fn merge(&mut self, o: &Self) {
        for (a, b) in (self.products.as_flattened_mut().iter_mut()).zip(o.products.as_flattened()) {
            *a += b;
        }
        for q in 0..LANES {
            self.lo[q] = self.lo[q].min(o.lo[q]);
            self.hi[q] = self.hi[q].max(o.hi[q]);
        }
        self.rows += o.rows;
    }

    /// The sums for a line over the features `path`, of which `gap` has the codes of
    /// missing values.
    fn sums(&self, path: &[u32], features: &[u32], gap: impl Fn(usize) -> u8) -> Sums {
        let (mut out, p) = (NONE, &self.products);
        let mut place = [0; LANES];
        for (place, f) in place.iter_mut().zip(path) {
            *place = features.iter().position(|o| o == f).unwrap_or(0) + 1;
        }
        (out.square[0][0], out.right[0]) = (p[0][0], p[LANES - 1][0]);
        out.all = [
            p[0][0],
            p[LANES - 1][0],
            p[LANES - 1][LANES - 1],
            self.rows.into(),
        ];
        for (q, &f) in path.iter().enumerate() {
            let own = place[q];
            out.square[q + 1][0] = p[own][0];
            out.right[q + 1] = p[LANES - 1][own];
            for e in 0..=q {
                out.square[q + 1][e + 1] = p[own][place[e]];
            }
            (out.lo[q], out.hi[q]) = (self.lo[own - 1], self.hi[own - 1]);
            // Nothing but missing values.
            if out.lo[q] == gap(f as usize) {
                out.lo[q] = u8::MAX;
            }
        }
        out
    }
}

/// What a tree's lines say of the rows that they were fitted to.
pub(in crate::ml::tree) struct Says<'a> {
    rows: &'a [Row],
    lines: &'a [Row],
}

impl Says<'_> {
    /// Writes what the tree says of the rows from `first` on, which are in `leaves`.
    #[inline(always)]
    pub fn of(&self, first: usize, leaves: &[u8], out: &mut [f32]) {
        for ((o, v), &l) in out.iter_mut().zip(&self.rows[first..]).zip(leaves) {
            *o = product(v, &self.lines[usize::from(l)]);
        }
    }
}

/// The sum of the products of two vectors.
#[inline(always)]
pub(in crate::ml::tree) fn product(a: &Row, b: &Row) -> f32 {
    let p: Row = std::array::from_fn(|q| a[q] * b[q]);
    let p: [f32; LANES / 2] = std::array::from_fn(|q| p[q] + p[q + LANES / 2]);
    (p[0] + p[2]) + (p[1] + p[3])
}

impl Liner {
    /// [`fit`](Self::fit) for a tree whose nodes at one depth all ask the same
    /// question and that has the rows in `leaves`, for the Hessians and gradients
    /// `grads`, in turn. Returns whether it did: not if the tree has too many features.
    pub fn fit_even(
        &mut self,
        t: &mut Tree,
        bins: &Bins,
        leaves: &[u8],
        penalty: [f64; 2],
        grads: &[f32],
    ) -> Result<bool> {
        let (mut draft, mut sheet) = (
            std::mem::take(&mut self.draft),
            std::mem::take(&mut self.sheet),
        );
        let done = self.fit_on(&mut draft, &mut sheet, (t, leaves), bins, penalty, grads);
        (self.draft, self.sheet) = (draft, sheet);
        done
    }

    fn fit_on(
        &self,
        Draft {
            up,
            paths: at,
            lines,
        }: &mut Draft,
        sheet: &mut Sheet,
        (t, leaves): (&mut Tree, &[u8]),
        bins: &Bins,
        penalty: [f64; 2],
        grads: &[f32],
    ) -> Result<bool> {
        paths(t, up, at);
        let Sheet {
            features,
            rows,
            heaps,
            cells,
            solved,
            ..
        } = sheet;
        features.clear();
        for (path, len) in at.iter() {
            for f in &path[..*len] {
                if !features.contains(f) {
                    features.push(*f);
                }
            }
        }
        let (n, count) = (bins.n, at.len());
        if features.len() > MOST || count > 256 {
            return Ok(false);
        }
        if rows.len() < n {
            *rows = try_vec(n, [0.0; LANES])?;
        }
        // The same parts whatever the cores.
        let per = (n.div_ceil(PARTS).max(1)).next_multiple_of(RUN);
        let parts = n.div_ceil(per);
        let heaps = grown(heaps, parts * count, NO_ROWS)?;
        let cells = grown(cells, parts * count, NO_CELL)?;
        let task = Task {
            at: &self.at,
            bins,
            features,
            leaves,
            grads,
        };
        (rows[..n].par_chunks_mut(per))
            .zip(heaps.par_chunks_mut(count))
            .zip(cells.par_chunks_mut(count))
            .enumerate()
            .for_each(|(p, ((rows, heaps), cells))| {
                heaps.fill(NO_ROWS);
                let part = Part {
                    first: p * per,
                    rows,
                    heaps,
                    cells,
                };
                fused(
                    #[inline(always)]
                    |fma| match task.features.len() {
                        0 => task.add_up::<0>(fma, part),
                        1 => task.add_up::<1>(fma, part),
                        2 => task.add_up::<2>(fma, part),
                        3 => task.add_up::<3>(fma, part),
                        4 => task.add_up::<4>(fma, part),
                        5 => task.add_up::<5>(fma, part),
                        _ => task.add_up::<MOST>(fma, part),
                    },
                );
            });
        let (all, rest) = heaps.split_at_mut(count);
        let gap = |f: usize| match bins.kinds.missing[f] {
            true => bins.miss_code(f) as u8,
            false => u8::MAX,
        };
        let solved = grown(solved, count, NO_LINE)?;
        let each = count.div_ceil(PARTS).max(LEAVES);
        (all.par_chunks_mut(each))
            .zip(solved.par_chunks_mut(each))
            .zip(at.par_chunks(each))
            .enumerate()
            .for_each(|(p, ((heaps, solved), at))| {
                for part in rest.chunks_exact(count) {
                    let part = &part[p * each..];
                    heaps.iter_mut().zip(part).for_each(|(a, b)| a.merge(b));
                }
                for ((solved, heap), (path, m)) in solved.iter_mut().zip(heaps).zip(at) {
                    let path = &path[..*m];
                    let mut sums = heap.sums(path, features, gap);
                    *solved = self.solve(bins, path, &mut sums, penalty);
                }
            });
        lines.clear();
        for (l, ((path, m), solved)) in at.iter().zip(&*solved).enumerate() {
            self.give(t, lines, l, &path[..*m], solved);
        }
        t.lines = Some(lines.clone());
        Ok(true)
    }

    /// What the tree that [`fit_even`](Self::fit_even) last gave its lines, now maybe
    /// scaled, says of the rows.
    pub fn says(&mut self, t: &Tree) -> Result<Says<'_>> {
        let (sheet, mids) = (&mut self.sheet, &self.at.mids);
        let to = grown(&mut sheet.lines, t.values.len(), [0.0; LANES])?;
        for (l, (to, value)) in to.iter_mut().zip(&t.values).enumerate() {
            let mut value = *value;
            *to = [0.0; LANES];
            let terms = t.lines.as_ref().map_or(&[][..], |lines| lines.terms(l));
            for term in terms {
                value -= term.slope * (term.mid - mids[term.feature as usize]);
                let place = sheet.features.iter().position(|f| *f == term.feature);
                if let Some(to) = place.and_then(|q| to.get_mut(q + 1)) {
                    *to = term.slope as f32;
                }
            }
            to[0] = value as f32;
        }
        Ok(Says {
            rows: &sheet.rows,
            lines: to,
        })
    }

    /// The mean of each feature, which lines' vectors have its values from.
    pub fn mids(&self) -> &[f64] {
        &self.at.mids
    }
}

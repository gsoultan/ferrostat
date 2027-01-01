//! Splits that only pay off with the next one.
//!
//! Where a feature does no more than flip the sign of another's effect, as
//! in an exclusive or, a split on either gains nothing by itself, and a
//! search one feature at a time passes both over. A look at pairs finds
//! them: on a sample of the node's rows, every split is scored together
//! with the best split of each side that would follow it.

use super::group::Shared;
use super::grow::Ridge;
use crate::error::Result;
use crate::ml::{grown, try_vec};
use looma::prelude::*;

/// Groups of bins a feature is cut into for the look.
pub(super) const CELLS: usize = 16;
/// A pair's sums: the first feature's group, then the second's. Hessians in
/// the upper halves, gradients in the lower.
pub(super) type Grid = [[i64; CELLS]; CELLS];
/// The most rows a look takes.
pub(super) const SAMPLE: usize = 1 << 15;

/// The most features a look pairs.
const MOST: usize = 32;
/// Nodes this near the top are looked at.
pub(super) const DEPTH: usize = 2;
/// The most trees that go by without a look after one that found nothing.
const REST: u32 = 8;

/// What looks write down, kept from one to the next.
#[derive(Default)]
pub(super) struct Room {
    /// The features looked at, by their place among the tree's.
    pub feats: Vec<usize>,
    pub rest: Vec<usize>,
    pub sums: Vec<f64>,
    /// By feature, the group of each code.
    pub groups: Vec<[u8; 256]>,
    pub cells: Vec<u8>,
    pub stats: Vec<i64>,
    pub codes: Vec<u8>,
    pub grids: Vec<Grid>,
    pub pairs: Vec<Pair>,
}

/// When to look, for each output's trees.
#[derive(Default)]
pub(super) struct Looks {
    /// How long the last fruitless looks make the next wait, and how many
    /// trees are left of it.
    waits: Vec<[u32; 2]>,
    /// The output that the next tree is for.
    pub output: usize,
    /// How many trees were looked at.
    turn: usize,
}

impl Looks {
    /// Whether the next tree is looked at.
    pub fn due(&mut self) -> bool {
        if self.waits.len() <= self.output {
            self.waits.resize(self.output + 1, [0; 2]);
        }
        let [_, left] = &mut self.waits[self.output];
        let due = *left == 0;
        *left = left.saturating_sub(1);
        self.turn += usize::from(due);
        due
    }

    /// Notes whether a look changed the tree.
    pub fn done(&mut self, found: bool) {
        if let Some([wait, left]) = self.waits.get_mut(self.output) {
            *wait = if found { 0 } else { (2 * *wait).clamp(1, REST) };
            *left = *wait;
        }
    }

    /// Keeps no more of `features` than a look takes: those that `gains`
    /// ranks first, and others in turn.
    pub fn draw(
        &self,
        features: &mut Vec<usize>,
        rest: &mut Vec<usize>,
        gains: impl Fn(usize) -> f64,
    ) {
        if features.len() <= MOST {
            return;
        }
        features.sort_unstable_by(|&a, &b| gains(b).total_cmp(&gains(a)).then(a.cmp(&b)));
        rest.clear();
        rest.extend(features.drain(MOST / 2..));
        let at = self.turn * (MOST / 2) % rest.len();
        features.extend(rest.iter().cycle().skip(at).take(MOST / 2));
        features.sort_unstable();
    }
}

/// Rows whose groups lie together.
pub(super) const RUN: usize = 256;

/// A sample of a node's rows.
pub(super) struct Look<'a> {
    /// How many features.
    pub d: usize,
    /// The rows' groups, [`RUN`] rows at a time, a feature after another.
    pub cells: &'a [u8],
    /// Each row's Hessian and gradient, packed as in a [`Grid`].
    pub stats: &'a [i64],
    /// What one unit of each is worth.
    pub unit: [f64; 2],
    pub ridge: Ridge,
    /// The members that look together, each at rows of its own.
    pub shared: Shared<'a>,
}

/// A split and those that would follow it.
#[derive(Clone, Copy)]
pub(super) struct Pair {
    /// The score of the four leaves.
    pub score: f64,
    pub feature: usize,
    /// The last group that goes left.
    pub cell: usize,
    /// The features each side splits on next.
    pub then: [usize; 2],
}

const NONE: Pair = Pair {
    score: f64::NEG_INFINITY,
    feature: 0,
    cell: 0,
    then: [0; 2],
};

/// A row's Hessian and gradient as one number; sums of such numbers hold
/// both sums while those fit 32 bits.
#[inline(always)]
pub(super) fn pack(h: i16, g: i16) -> i64 {
    (i64::from(h) << 32) + i64::from(g)
}

/// The Hessian and gradient of a packed sum.
#[inline(always)]
pub(super) fn open(v: i64) -> [f64; 2] {
    let g = v as i32;
    [((v - i64::from(g)) >> 32) as f64, f64::from(g)]
}

impl Look<'_> {
    /// Adds the rows up by their groups of `f` and `g`.
    fn count(&self, f: usize, g: usize, grid: &mut Grid) {
        let (cells, _) = grid.as_flattened_mut().as_chunks_mut::<{ CELLS * CELLS }>();
        let Some(sums) = cells.first_mut() else {
            return;
        };
        super::simd::wide(
            #[inline(always)]
            || {
                for (v, c) in self
                    .stats
                    .as_chunks::<RUN>()
                    .0
                    .iter()
                    .zip(self.cells.chunks_exact(self.d * RUN))
                {
                    let (a, b) = (&c[f * RUN..][..RUN], &c[g * RUN..][..RUN]);
                    let mut at = [0u8; RUN];
                    for ((at, a), b) in at.iter_mut().zip(a).zip(b) {
                        *at = a.wrapping_mul(CELLS as u8) | b;
                    }
                    for (&at, v) in at.iter().zip(v) {
                        sums[usize::from(at)] += v;
                    }
                }
            },
        );
    }

    #[inline(always)]
    fn score(&self, v: i64) -> f64 {
        let [h, g] = open(v);
        let (h, g) = (h * self.unit[0], g * self.unit[1]);
        if h < self.ridge.least || h <= 0.0 {
            return f64::NEG_INFINITY;
        }
        g * g / (h + self.ridge.lambda)
    }

    /// The best score of rows whose sums by group are `v`, split or not.
    #[inline(always)]
    fn best(&self, v: &[i64; CELLS]) -> f64 {
        let whole: i64 = v.iter().sum();
        let mut best = self.score(whole);
        let mut left = 0;
        for &v in &v[..CELLS - 1] {
            left += v;
            best = best.max(self.score(left) + self.score(whole - left));
        }
        best
    }

    /// Adds sums up across the group.
    fn gather<'s>(&self, sums: impl Iterator<Item = &'s mut [i64; CELLS]>) -> Result<()> {
        let mut rows: Vec<_> = sums.collect();
        let mut flat = try_vec(rows.len(), [[0i32; 2]; CELLS])?;
        for (o, v) in flat
            .as_flattened_mut()
            .iter_mut()
            .zip(rows.iter().flat_map(|r| r.iter()))
        {
            *o = open(*v).map(|v| v as i32);
        }
        self.shared
            .sum_whole(flat.as_flattened_mut().as_flattened_mut())?;
        for (row, from) in rows.iter_mut().zip(&flat) {
            for (o, &[h, g]) in row.iter_mut().zip(from) {
                *o = (i64::from(h) << 32) + i64::from(g);
            }
        }
        Ok(())
    }

    /// Every feature's best split, scored with those that would follow.
    pub fn all<'b>(&self, grids: &mut Vec<Grid>, best: &'b mut Vec<Pair>) -> Result<&'b [Pair]> {
        let d = self.d;
        let zero = [[0; CELLS]; CELLS];
        let grids = grown(grids, d * d, zero)?;
        grids.par_chunks_mut(d).enumerate().for_each(|(f, grids)| {
            for (g, grid) in grids.iter_mut().enumerate().skip(f + 1) {
                *grid = zero;
                self.count(f, g, grid);
            }
        });
        if self.shared.on() {
            let pairs = grids.chunks_exact_mut(d).enumerate();
            self.gather(pairs.flat_map(|(f, g)| g[f + 1..].as_flattened_mut()))?;
        }
        for f in 1..d {
            for g in 0..f {
                let from = grids[g * d + f];
                let to = &mut grids[f * d + g];
                for (a, row) in from.iter().enumerate() {
                    for (b, &v) in row.iter().enumerate() {
                        to[b][a] = v;
                    }
                }
            }
        }
        let best = grown(best, d, NONE)?;
        best.par_iter_mut()
            .zip(grids.par_chunks_mut(d))
            .enumerate()
            .for_each(|(f, (best, grids))| {
                super::simd::wide(
                    #[inline(always)]
                    || *best = self.lead(f, grids.iter().enumerate().filter(|&(g, _)| g != f)),
                );
            });
        Ok(best)
    }

    /// The best split on `f` given the sums of its pairs.
    #[inline(always)]
    fn lead<'g, const N: usize>(
        &self,
        f: usize,
        grids: impl Iterator<Item = (usize, &'g [[i64; CELLS]; N])>,
    ) -> Pair {
        let mut sides = [[(f64::NEG_INFINITY, 0usize); 2]; N];
        for (g, grid) in grids {
            let mut right = [0i64; CELLS];
            for row in grid {
                for (r, v) in right.iter_mut().zip(row) {
                    *r += v;
                }
            }
            let mut left = [0i64; CELLS];
            for (side, row) in sides.iter_mut().zip(grid).take(N - 1) {
                for ((l, r), v) in left.iter_mut().zip(&mut right).zip(row) {
                    *l += v;
                    *r -= v;
                }
                for (side, v) in side.iter_mut().zip([&left, &right]) {
                    let score = self.best(v);
                    if score > side.0 {
                        *side = (score, g);
                    }
                }
            }
        }
        let mut best = NONE;
        for (cell, [l, r]) in sides.iter().enumerate() {
            if l.0 + r.0 > best.score {
                best = Pair {
                    score: l.0 + r.0,
                    feature: f,
                    cell,
                    then: [l.1, r.1],
                };
            }
        }
        best
    }

    /// The bin that `pair` should split at, from its feature's own bins,
    /// one for each row.
    pub fn refine(&self, pair: Pair, codes: &[u8]) -> Result<Option<usize>> {
        let mut grids = [[[0i64; CELLS]; 256]; 2];
        for (grid, &g) in grids.iter_mut().zip(&pair.then) {
            for ((a, c), v) in codes
                .as_chunks::<RUN>()
                .0
                .iter()
                .zip(self.cells.chunks_exact(self.d * RUN))
                .zip(self.stats.as_chunks::<RUN>().0)
            {
                for ((&a, &b), v) in a.iter().zip(&c[g * RUN..][..RUN]).zip(v) {
                    grid[usize::from(a)][usize::from(b) % CELLS] += v;
                }
            }
        }
        if self.shared.on() {
            self.gather(grids.as_flattened_mut().iter_mut())?;
        }
        let best = self.lead(pair.feature, pair.then.iter().copied().zip(&grids));
        Ok(best.score.is_finite().then_some(best.cell))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Rng;

    #[test]
    fn finds_the_pair_that_no_single_split_shows() {
        let (d, runs) = (5, 32);
        let mut rng = Rng::seed_from_u64(3);
        let mut cells = vec![0u8; d * runs * RUN];
        for c in &mut cells {
            *c = (rng.next_f64() * CELLS as f64) as u8;
        }
        let mut stats = vec![0i64; runs * RUN];
        for (k, s) in stats.iter_mut().enumerate() {
            let at = |f: usize| cells[(k / RUN * d + f) * RUN + k % RUN];
            // Feature 3 flips the sign of what feature 1 does.
            let g = if (at(3) < 5) == (at(1) < 8) {
                100
            } else {
                -100
            };
            *s = pack(10, g + (rng.standard_normal() * 50.0) as i16);
        }
        let look = Look {
            d,
            cells: &cells,
            stats: &stats,
            unit: [1.0; 2],
            ridge: Ridge {
                lambda: 1.0,
                least: 1.0,
            },
            shared: Shared(None),
        };
        let (mut grids, mut best) = (Vec::new(), Vec::new());
        let all = look.all(&mut grids, &mut best).unwrap();
        let best = all
            .iter()
            .max_by(|a, b| a.score.total_cmp(&b.score))
            .unwrap();
        let (cell, then) = if best.feature == 3 { (4, 1) } else { (7, 3) };
        assert_eq!((best.cell, best.then), (cell, [then; 2]));
        // The feature's own bins may be finer than its groups.
        let codes: Vec<u8> = (0..stats.len())
            .map(|k| 3 * cells[(k / RUN * d + best.feature) * RUN + k % RUN])
            .collect();
        let bin = look.refine(*best, &codes).unwrap().unwrap();
        assert!((3 * cell..3 * cell + 3).contains(&bin), "{bin}");
    }

    #[test]
    fn packed_sums_keep_both_parts() {
        let v = [(3, -7), (32_000, -32_000), (0, 5), (1, -1)];
        let sum = v.iter().map(|&(h, g)| pack(h, g)).sum();
        assert_eq!(open(sum), [32_004.0, -32_003.0]);
    }

    #[test]
    fn waits_longer_after_each_fruitless_look() {
        let mut l = Looks::default();
        let mut seen = Vec::new();
        for tree in 0..40 {
            if l.due() {
                seen.push(tree);
                l.done(tree == 19);
            }
        }
        assert_eq!(seen, [0, 2, 5, 10, 19, 20, 22, 25, 30, 39]);
        // Another output has a wait of its own.
        l.output = 2;
        assert!(l.due());
    }

    #[test]
    fn draws_the_best_features_and_the_rest_in_turn() {
        let mut l = Looks::default();
        let mut seen = [false; 90];
        let mut rest = Vec::new();
        for _ in 0..5 {
            let mut f: Vec<usize> = (0..90).collect();
            l.draw(&mut f, &mut rest, |p| if p >= 80 { 1.0 } else { 0.0 });
            assert_eq!(f.len(), MOST);
            assert!((80..90).all(|p| f.contains(&p)));
            f.iter().for_each(|&p| seen[p] = true);
            l.turn += 1;
        }
        assert!(seen.iter().all(|&s| s));
    }
}

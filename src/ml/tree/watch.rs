//! The loss on validation rows after every round, which stops the rounds
//! once it no longer falls.

use super::bins::{Bins, Finder, SIDE};
use super::boost::{add_leaves, exp_neg, Obj};
use super::even::Asked;
use super::group::Shared;
use super::grow::Tree;
use super::linear::{product, turn, Row, LANES, TURN};
use super::simd::fused;
use super::walk::each_leaf;
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{par, try_vec};
use looma::prelude::*;

/// Rows whose losses are added up together.
const BLOCK: usize = 1024;

pub(super) struct Watch<'a> {
    x: &'a Matrix,
    y: &'a [f64],
    patience: usize,
    /// The raw scores so far, `k` a row.
    scores: Vec<f64>,
    /// By block, its rows' losses at the last scores.
    losses: Vec<f64>,
    /// By feature, what trees with one question a level read of it.
    seen: Vec<Seen>,
    best_loss: f64,
    pub best_round: usize,
}

/// A feature's values by row; nothing until a tree asks for them.
#[derive(Clone, Default)]
struct Seen {
    codes: Vec<u8>,
    /// How far they are from the feature's mean.
    values: Vec<f32>,
}

/// What a leaf says of a row: how much it adds for each of the tree's features, and
/// the least and the most that these count as.
#[derive(Clone, Copy)]
struct Say {
    by: Row,
    lo: Row,
    hi: Row,
    value: f64,
}

/// A tree as [`Watch::add_even`] reads it.
struct Lined<'a> {
    asked: &'a Asked,
    /// The features of its lines, and by leaf what these say.
    features: &'a [u32],
    says: &'a [Say; 256],
}

impl<'a> Watch<'a> {
    pub fn new(x: &'a Matrix, y: &'a [f64], patience: usize, base: &[f64]) -> Result<Self> {
        let len = (x.rows().checked_mul(base.len()))
            .ok_or(StatError::InvalidParameter("allocation too large"))?;
        let mut scores = try_vec(len, 0.0)?;
        for row in scores.chunks_exact_mut(base.len().max(1)) {
            row.copy_from_slice(base);
        }
        Ok(Self {
            x,
            y,
            patience,
            scores,
            losses: try_vec(x.rows().div_ceil(BLOCK), 0.0)?,
            seen: Vec::new(),
            best_loss: f64::INFINITY,
            best_round: 0,
        })
    }

    /// Calls `add` with the scores of a block of rows after another, and the first
    /// row's number, and if the round is `over` then adds up the rows' losses.
    fn each(
        &mut self,
        obj: Obj,
        over: bool,
        work: usize,
        add: impl Fn(&Matrix, &[Seen], usize, &mut [f64]) + Sync,
    ) {
        let (k, n) = (obj.outputs(), self.x.rows());
        let (x, y, seen) = (self.x, self.y, &self.seen);
        let one = |(b, (scores, loss)): (usize, (&mut [f64], &mut f64))| {
            let first = b * BLOCK;
            add(x, seen, first, scores);
            if over {
                *loss = losses(obj, scores, &y[first..n.min(first + BLOCK)]);
            }
        };
        if n * k * work < par::MIN_PARALLEL_WORK || looma::current_num_threads() <= 1 {
            let blocks = self.scores.chunks_mut(BLOCK * k).zip(&mut self.losses);
            blocks.enumerate().for_each(one);
        } else {
            (self.scores.par_chunks_mut(BLOCK * k))
                .zip(self.losses.par_iter_mut())
                .enumerate()
                .for_each(one);
        }
    }

    /// Adds `trees`, one of all the outputs (`multi`) or those of outputs `class` and on,
    /// which are the round's last if it is `over` then.
    pub fn add(&mut self, trees: &[Tree], class: usize, multi: bool, obj: Obj, over: bool) {
        let k = obj.outputs();
        self.each(obj, over, 16 * trees.len(), |x, _, first, scores| {
            let to = first + scores.len() / k;
            each_leaf(trees, x, first, to, |t, at, leaves| {
                let out = &mut scores[(at - first) * k..];
                add_leaves(&trees[t], multi, class + t, x, at, leaves, out, k);
            });
        });
    }

    /// Adds a tree of output `class` whose nodes at a depth all asked the same, `asked`,
    /// of the codes that `bins` has for values. `mids` has the features' means if it has
    /// lines.
    pub fn add_even(
        &mut self,
        tree: &Tree,
        asked: &Asked,
        bins: &Bins,
        mids: &[f64],
        class: usize,
        obj: Obj,
    ) -> Result<()> {
        let k = obj.outputs();
        let mut features = [0u32; LANES];
        let mut count = 0;
        let mut says = [Say::NONE; 256];
        for (l, (say, value)) in says.iter_mut().zip(&tree.values).enumerate() {
            let mut value = *value;
            for term in tree.lines.as_ref().map_or(&[][..], |lines| lines.terms(l)) {
                let at = features[..count].iter().position(|f| *f == term.feature);
                let at = at.unwrap_or(count);
                let (Some(feature), mid) = (features.get_mut(at), mids[term.feature as usize])
                else {
                    // Lines of more features than a vector holds.
                    self.add(
                        std::slice::from_ref(tree),
                        class,
                        false,
                        obj,
                        class + 1 == k,
                    );
                    return Ok(());
                };
                (*feature, count) = (term.feature, count.max(at + 1));
                say.by[at] = term.slope as f32;
                (say.lo[at], say.hi[at]) = ((term.lo - mid) as f32, (term.hi - mid) as f32);
                value -= term.slope * (term.mid - mid);
            }
            say.value = value;
        }
        for q in asked.levels() {
            self.see(q.feature as usize, bins, mids)?;
        }
        let task = Lined {
            asked,
            features: &features[..count],
            says: &says,
        };
        self.each(obj, class + 1 == k, 64, |_, seen, first, scores| {
            fused(
                #[inline(always)]
                |_| task.add(seen, first, scores, k, class),
            );
        });
        Ok(())
    }

    /// Reads feature `f`, unless it was read before.
    fn see(&mut self, f: usize, bins: &Bins, mids: &[f64]) -> Result<()> {
        let (n, d) = self.x.shape();
        if self.seen.is_empty() {
            self.seen = try_vec(d, Seen::default())?;
        }
        let seen = &mut self.seen[f];
        if !seen.codes.is_empty() {
            return Ok(());
        }
        (seen.codes, seen.values) = (try_vec(n, 0)?, try_vec(n, 0.0)?);
        let (x, cuts) = (self.x.as_slice(), &bins.cuts[f]);
        // Without any before, missing values go right as those of the last bin do.
        let miss = bins.miss_code(f).min(255) as u8;
        let mid = mids.get(f).copied().unwrap_or(0.0);
        let category = bins.kinds.is_cat(f);
        let finder = Finder::<512>::new(cuts);
        (seen.codes.par_chunks_mut(BLOCK))
            .zip(seen.values.par_chunks_mut(BLOCK))
            .enumerate()
            .for_each(|(b, (codes, values))| {
                let rows = x[b * BLOCK * d..].chunks_exact(d);
                let mut rows = rows.map(|row| row[f]);
                for (codes, values) in codes.chunks_mut(SIDE).zip(values.chunks_mut(SIDE)) {
                    let mut v = [0.0; SIDE];
                    for ((v, to), x) in v.iter_mut().zip(&mut *values).zip(&mut rows) {
                        (*v, *to) = (x, (x - mid) as f32);
                    }
                    let at = finder.place(&v);
                    for ((c, v), at) in codes.iter_mut().zip(&v).zip(&at) {
                        *c = match v {
                            _ if v.is_nan() => miss,
                            // A category that no row had before goes right.
                            _ if category && *v > cuts.len() as f64 => u8::MAX,
                            _ => *at as u8,
                        };
                    }
                }
            });
        Ok(())
    }

    /// Whether the rounds are to stop after this one.
    pub fn stops(&mut self, round: usize, shared: Shared<'_>) -> Result<bool> {
        let mut sum = [self.losses.iter().sum::<f64>(), self.y.len() as f64];
        shared.sum(&mut sum)?;
        let loss = sum[0] / sum[1];
        if loss < self.best_loss {
            (self.best_loss, self.best_round) = (loss, round);
        }
        Ok(round - self.best_round >= self.patience)
    }
}

impl Say {
    const NONE: Self = Self {
        by: [0.0; LANES],
        lo: [f32::MIN; LANES],
        hi: [f32::MAX; LANES],
        value: 0.0,
    };

    /// What the leaf says of a row with the values `v`. A missing one is the mean.
    #[inline(always)]
    fn of(&self, v: &Row) -> f64 {
        let v: Row = std::array::from_fn(|q| {
            let v = if v[q] < self.lo[q] { self.lo[q] } else { v[q] };
            let v = if v > self.hi[q] { self.hi[q] } else { v };
            if v.is_nan() {
                0.0
            } else {
                v
            }
        });
        self.value + f64::from(product(&v, &self.by))
    }
}

impl Lined<'_> {
    /// Adds what the tree says of some rows, from `first` on, to their `k` scores.
    #[inline(always)]
    fn add(&self, seen: &[Seen], first: usize, scores: &mut [f64], k: usize, class: usize) {
        let n = scores.len() / k;
        let mut ways = [0u8; BLOCK];
        let ways = &mut ways[..n];
        for (level, q) in self.asked.levels().iter().enumerate() {
            q.ask(
                &seen[q.feature as usize].codes[first..first + n],
                level,
                ways,
            );
        }
        let leaf = |way: u8| &self.says[usize::from(self.asked.leaves[usize::from(way)])];
        if self.features.is_empty() {
            for (s, &way) in scores.chunks_exact_mut(k).zip(&*ways) {
                s[class] += leaf(way).value;
            }
            return;
        }
        let parts = scores.chunks_mut(TURN * k).zip(ways.chunks(TURN));
        for (i, (scores, ways)) in parts.enumerate() {
            let at = first + i * TURN;
            let mut v = [[0.0f32; TURN]; LANES];
            for (v, &f) in v.iter_mut().zip(self.features) {
                let values = &seen[f as usize].values[at..];
                match values.first_chunk::<TURN>() {
                    Some(values) => *v = *values,
                    None => v[..values.len()].copy_from_slice(values),
                }
            }
            let rows = turn(&v);
            let rows = rows.iter().zip(ways);
            for (s, (v, &way)) in scores.chunks_exact_mut(k).zip(rows) {
                s[class] += leaf(way).of(v);
            }
        }
    }
}

/// The sum of the losses of rows with these raw scores.
fn losses(obj: Obj, scores: &[f64], y: &[f64]) -> f64 {
    super::simd::wide(
        #[inline(always)]
        || match obj {
            Obj::Squared => {
                let mut sums = [0.0; LANES];
                for (f, y) in scores.chunks(LANES).zip(y.chunks(LANES)) {
                    for ((s, f), y) in sums.iter_mut().zip(f).zip(y) {
                        *s += (f - y) * (f - y);
                    }
                }
                sums.iter().sum()
            }
            // `ln(1 + eᶠ) − y f`, where the logarithm is the larger of `f` and 0 and
            // that of `1 + e^−|f|`. A product of these, each at most 2, has one
            // logarithm for many rows.
            Obj::Logistic(_) => {
                let mut sum = 0.0;
                for (f, y) in scores.chunks(64 * LANES).zip(y.chunks(64 * LANES)) {
                    let (mut sums, mut all) = ([0.0; LANES], [1.0; LANES]);
                    for (f, y) in f.chunks(LANES).zip(y.chunks(LANES)) {
                        for (((s, p), f), y) in sums.iter_mut().zip(&mut all).zip(f).zip(y) {
                            *s += if *f > 0.0 { *f } else { 0.0 } - y * f;
                            *p *= 1.0 + f64::from(exp_neg(-(f.abs() as f32)));
                        }
                    }
                    sum += sums.iter().sum::<f64>() + all.iter().map(|p| p.ln()).sum::<f64>();
                }
                sum
            }
            _ => {
                let rows = scores.chunks_exact(obj.outputs()).zip(y);
                rows.map(|(f, &y)| obj.loss(f, y)).sum()
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tree::bins::Kinds;
    use crate::ml::tree::even::{Columns, EvenGrower};
    use crate::ml::tree::grow::{Criterion, GrowConfig, Ridge};
    use crate::ml::tree::linear::Liner;
    use crate::ml::tree::quant::Size;
    use crate::random::Rng;

    #[test]
    fn losses_are_those_of_each_row() {
        let n = 1000;
        let scores: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 30.0).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
        for obj in [Obj::Squared, Obj::Logistic(2.0), Obj::Poisson] {
            let all = losses(obj, &scores, &y);
            let rows = scores.iter().zip(&y);
            let each: f64 = rows.map(|(f, &y)| obj.loss(&[*f], y)).sum();
            assert!(
                (all - each).abs() < 1e-6 * each.abs(),
                "{obj:?}: {all} {each}"
            );
        }
    }

    struct Gain;

    impl Criterion for Gain {
        fn dim(&self) -> usize {
            2
        }
        fn leaf_width(&self) -> usize {
            1
        }
        fn score(&self, s: &[f64], _lo: f64, _hi: f64) -> f64 {
            s[1] * s[1] / (s[0] + 1.0)
        }
        fn ridge(&self) -> Option<Ridge> {
            Some(Ridge {
                lambda: 1.0,
                least: 1.0,
            })
        }
        fn valid(&self, s: &[f64]) -> bool {
            s[0] >= 1.0
        }
        fn leaf(&self, s: &[f64], _lo: f64, _hi: f64, out: &mut [f64]) {
            out[0] = -s[1] / (s[0] + 1.0);
        }
    }

    /// Rows of `d` columns: amounts, amounts with gaps, whole numbers and categories, in
    /// turn. Those to be `seen` have gaps and categories elsewhere too, and amounts from
    /// further out.
    fn table(n: usize, d: usize, seen: bool) -> (Matrix, Vec<f64>) {
        let mut rng = Rng::seed_from_u64((n * d) as u64);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let row: Vec<f64> = (0..d)
                .map(|j| match j % 4 {
                    0 if seen && rng.next_f64() < 0.1 => f64::NAN,
                    0 => rng.standard_normal() * if seen { 2.0 } else { 1.0 },
                    1 if rng.next_f64() < 0.2 => f64::NAN,
                    1 => rng.next_f64(),
                    2 => (rng.next_f64() * 9.0).floor(),
                    _ => (rng.next_f64() * if seen { 7.0 } else { 5.0 }).floor(),
                })
                .collect();
            let of = |j: usize| row.get(j).copied().filter(|v| !v.is_nan()).unwrap_or(0.5);
            y.push(of(0) * of(2) + of(1) * 3.0 + (of(3) * 2.0).sin() + 0.1 * rng.standard_normal());
            x.extend(row);
        }
        (Matrix::from_vec(n, d, x).unwrap(), y)
    }

    /// Lines are those that rows sorted by leaf give, and a tree says the same of rows
    /// by their codes as by their values.
    #[test]
    fn trees_say_the_same_by_codes() {
        for (n, d, depth) in [(400, 3, 3), (5_000, 4, 6), (5_000, 9, 6), (9_000, 12, 8)] {
            let (x, y) = table(n, d, false);
            let (xv, yv) = table(3_000, d, true);
            let cats: Vec<usize> = (0..d).filter(|j| j % 4 == 3).collect();
            let kinds = Kinds::scan(&x, &cats).unwrap();
            let (bins, mut liner) = Liner::with_bins(&x, &y, 256, &kinds, false).unwrap();
            let config = GrowConfig {
                max_depth: depth,
                max_leaves: usize::MAX,
                min_gain: 0.0,
                min_split: 0.0,
                node_features: 0,
                allow_equal: false,
                hist_budget: usize::MAX,
                level_frac: 1.0,
                node_frac: 1.0,
                even: true,
            };
            let grads: Vec<f32> = y.iter().flat_map(|y| [1.0, -*y as f32]).collect();
            let mut c = Columns::new(&bins).unwrap();
            assert!(c.load(&grads, &[Size::of(&grads)], 1).unwrap());
            let grower = EvenGrower {
                bins: &bins,
                crit: &Gain,
                config,
            };
            let features: Vec<u32> = (0..d as u32).collect();
            let tree = grower.grow(&mut c, &features, &mut vec![0.0; d]).unwrap();
            let what = format!("{n} rows, {d} columns, depth {depth}");
            let (mut new, mut old) = (tree.clone(), tree.clone());
            let fitted = liner.fit_even(&mut new, &bins, &c.leaves, [1.0, 0.0], &grads);
            let lined = fitted.unwrap();
            assert!(lined || depth > 6, "{what}");
            let stat = |i: usize| [grads[2 * i], grads[2 * i + 1]];
            (liner.fit(&mut old, &bins, 1.0, 0.0, Shared(None), stat)).unwrap();
            let (mut worst, mut said) = (0.0f64, vec![0.0f32; n]);
            if lined {
                liner.says(&new).unwrap().of(0, &c.leaves, &mut said);
                for i in 0..n {
                    let (a, b) = (new.output(x.row(i)), old.output(x.row(i)));
                    worst = worst.max((a - b).abs());
                    // Lines are fitted to where in its bin a value is, not to itself.
                    assert!((f64::from(said[i]) - a).abs() < 0.02, "{what}, row {i}");
                }
            }
            assert!(worst < 1e-3, "{what}: {worst}");
            for (t, mids) in [(&tree, &[][..]), (&new, liner.mids()), (&old, liner.mids())] {
                let mut by_codes = Watch::new(&xv, &yv, 1, &[0.5]).unwrap();
                let mut by_values = Watch::new(&xv, &yv, 1, &[0.5]).unwrap();
                let obj = Obj::Squared;
                (by_codes.add_even(t, &c.asked, &bins, mids, 0, obj)).unwrap();
                by_values.add(std::slice::from_ref(t), 0, false, obj, true);
                for (i, (a, b)) in by_codes.scores.iter().zip(&by_values.scores).enumerate() {
                    assert!((a - b).abs() < 1e-4, "{what}, row {i}: {a} {b}");
                }
                let losses = by_codes.losses.iter().zip(&by_values.losses);
                losses.for_each(|(a, b)| assert!((a - b).abs() < 1e-3 * b, "{what}: {a} {b}"));
            }
        }
    }
}

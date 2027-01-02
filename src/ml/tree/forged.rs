//! Boosting on a GPU: settings and tables that it takes, and its trees as
//! the CPU keeps them.

use super::bins::{Bins, Place, CUT_SAMPLE, NUDGE};
use super::boost::Obj;
use super::grow::{Node, Tree, NO_SET};
use super::jumps::{self, Scale};
use super::linear::{Draft, Liner, Sums, Whole};
use crate::engine::{Device, Forge, Grad, Grown, TreePlan, Values, BATCH, MAX_DEPTH, PAIRED};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{par, try_vec};
use looma::prelude::*;

const TOO_LARGE: StatError = StatError::InvalidParameter("allocation too large");

/// The most classes: a round's kernels take each one's scores in turn.
const MAX_OUTPUTS: usize = 32;

/// What trees start from.
pub(super) enum Start<'a> {
    /// The rows' scores, less `from` and output by output, and each output's line over
    /// them that these have. The bins have the codes of all rows.
    Scores(&'a [f32], &'a [Whole]),
    /// A table that the device is to sort into bins, which are those of some of its
    /// rows, how each feature gets there, each output's score for all rows, and what
    /// finds its line over them, if leaves have lines.
    Table {
        x: &'a Matrix,
        raw: &'a [Option<Raw>],
        base: &'a [f64],
        lines: Lines<'a>,
    },
}

/// Finds lines over all rows from the bins of some, and from what a device told of all,
/// if it did.
type Lines<'a> = &'a dyn Fn(&Liner, &Bins, Option<&Told>) -> Result<Vec<Whole>>;

/// The targets of all rows, added up by a device.
pub(super) struct Told {
    /// As [`Forge::halves`] gives them, and for how many classes.
    sums: Vec<[u32; 2]>,
    k: usize,
    /// How targets became whole numbers, and a number near them.
    scale: Scale,
    near: f64,
}

impl Told {
    /// By feature, half of the rows and code: the sum of the Hessians of output `class`,
    /// and what that of the gradients is less than 0. `grad` gives a row's gradient and
    /// Hessian by its target, which both follow in a line, where targets are amounts.
    pub fn halves(&self, class: usize, grad: impl Fn(f64) -> (f64, f64)) -> Vec<f64> {
        let (k, Scale([from, by])) = (self.k, self.scale);
        // Those of two targets; the sums are as far along from the first to the second.
        let (one, two) = if k > 1 {
            (grad(((class + 1) % k) as f64), grad(class as f64))
        } else {
            (grad(self.near), grad(self.near + 1.0))
        };
        let mut out = Vec::with_capacity(self.sums.len() / k * 2);
        for cells in self.sums.chunks_exact(k) {
            let n: f64 = cells.iter().map(|c| f64::from(c[1])).sum();
            let along = if k > 1 {
                f64::from(cells[class][1])
            } else {
                n * (from - self.near) + f64::from(cells[0][0]) / by
            };
            let of = |one: f64, two: f64| n * one + along * (two - one);
            out.extend([of(one.1, two.1), -of(one.0, two.0)]);
        }
        out
    }
}

/// What is boosted.
pub(super) struct Task<'a> {
    pub device: Device,
    pub y: &'a [f64],
    /// How many outputs.
    pub k: usize,
    /// What squared errors' targets and scores are taken from, so that
    /// `f32`s hold them as well as can be; 0 for other losses.
    pub from: f64,
    pub obj: Obj,
    pub depth: usize,
    /// About how many rows choose a tree's splits, if not all.
    pub draw: Option<usize>,
    /// Lambda, alpha, the largest leaf (0 is no limit), and the least
    /// Hessian of a child.
    pub crit: [f64; 4],
    /// The largest leaf, whatever the splits' scores say (0 is no limit).
    pub cap: f64,
    pub min_gain: f64,
    pub learning_rate: f64,
    /// Whether all nodes of a level split on the same question.
    pub even: bool,
    /// Whether leaves have lines.
    pub lined: bool,
}

impl Task<'_> {
    /// Whether a device can grow it.
    pub fn fits(&self, bins: &Bins) -> bool {
        self.plan(bins, &[]).is_some()
    }

    /// What the device is to grow, if it can.
    fn plan(&self, bins: &Bins, importance: &[f64]) -> Option<TreePlan> {
        let grad = match self.obj {
            Obj::Squared => Grad::Squared,
            Obj::Logistic(w) => Grad::Logistic(w as f32),
            Obj::Softmax(k) if k <= MAX_OUTPUTS => Grad::Softmax,
            Obj::Poisson => Grad::Poisson,
            Obj::Gamma => Grad::Gamma,
            Obj::Tweedie(p) => Grad::Tweedie(p as f32),
            Obj::Softmax(_) | Obj::Quantile(_) => return None,
        };
        let [lambda, alpha, max_delta, min_child_weight] = self.crit.map(|v| v as f32);
        let varies = |&f: &usize| !bins.cuts[f].is_empty() || bins.kinds.missing[f];
        let mut order: Vec<usize> = (0..bins.d).filter(varies).collect();
        let gain = |f: usize| importance.get(f).copied().unwrap_or(0.0);
        order.sort_by(|&a, &b| gain(b).total_cmp(&gain(a)));
        let plan = TreePlan {
            rows: self.y.len(),
            features: bins.d,
            outputs: self.k,
            depth: self.depth,
            grad,
            draw: self.draw,
            lambda,
            alpha,
            max_delta,
            cap: self.cap as f32,
            min_child_weight,
            min_gain: self.min_gain as f32,
            learning_rate: self.learning_rate as f32,
            even: self.even,
            order,
        };
        (self.depth <= MAX_DEPTH && plan.fits()).then_some(plan)
    }

    /// Grows up to `rounds` rounds and adds the features' gains to `importance`, from
    /// these bins and what fits lines in them, which has to be there if leaves have
    /// lines or the device sorts the rows; that moves their cuts. `stops` sees each
    /// round's trees, right after they are grown if it is `eager`, and may end them.
    /// `None` says that the CPU has to sort the rows if it didn't, or else to grow the
    /// trees, for the settings or the statistics' sizes.
    pub fn grow(
        &self,
        (bins, mut liner): (&mut Bins, Option<&mut Liner>),
        start: &Start<'_>,
        rounds: usize,
        eager: bool,
        importance: &mut [f64],
        mut stops: impl FnMut(usize, &mut [Tree]) -> Result<bool>,
    ) -> Result<Option<Vec<Tree>>> {
        // Which features are paired first hangs on what a line gains by them.
        let mut gains = match (start, liner.as_deref()) {
            (Start::Table { lines, .. }, Some(liner)) if self.lined && bins.d > PAIRED => {
                let mut gains = try_vec(bins.d, 0.0)?;
                Whole::count(&lines(liner, bins, None)?, self.learning_rate, &mut gains);
                gains
            }
            _ => Vec::new(),
        };
        if gains.is_empty() {
            gains.extend_from_slice(importance);
        }
        let Some(plan) = self.plan(bins, &gains) else {
            return Ok(None);
        };
        let (n, k) = (self.y.len(), self.k);
        let mut y = try_vec(n, 0.0f32)?;
        par::rows(&mut y, 1, 1, |first, y| {
            for (o, v) in y.iter_mut().zip(&self.y[first..]) {
                *o = (v - self.from) as f32;
            }
        });
        let cuts: Vec<(usize, bool)> = (bins.cuts.iter())
            .zip(&bins.kinds.missing)
            .map(|(c, &m)| (c.len(), m))
            .collect();
        let (codes, scores): (&[u8], &[f32]) = match start {
            Start::Scores(scores, _) => (&bins.cols, scores),
            Start::Table { .. } => (&[], &[]),
        };
        let mut forge = Forge::new(self.device, &plan, codes, &cuts, &y, scores)?;
        let seed = |r: usize| ((r as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32;
        let mut trees: Vec<Tree> = Vec::new();
        let mut asked = 0;
        let lines = match start {
            Start::Scores(_, lines) => lines.to_vec(),
            Start::Table { .. } => {
                let Some(liner) = liner.as_deref_mut() else {
                    return Ok(None);
                };
                let Some(lines) = self.sort(&mut forge, start, bins, liner)? else {
                    return Ok(None);
                };
                Whole::count(&lines, self.learning_rate, importance);
                if !self.lined {
                    forge.sorted();
                }
                lines
            }
        };
        let bins = &*bins;
        if let Some(liner) = liner.filter(|_| self.lined) {
            let (tops, table) = &liner.table()?;
            forge.slope(table, |f| match start {
                Start::Scores(..) => liner.fine(f),
                Start::Table { .. } => &[],
            })?;
            let mut draft = Draft::default();
            while asked < rounds {
                trees.try_reserve(k).map_err(|_| TOO_LARGE)?;
                let grown = forge.lined(seed(asked), |nodes, sums, said| {
                    let (mut tree, leaves) = self.tree(bins, nodes, importance);
                    liner.fit_from(
                        &mut draft,
                        &mut tree,
                        bins,
                        self.crit[0],
                        self.cap,
                        |l, path| Sums::of(&sums.leaf(leaves[l]), path, tops),
                        |l, path, value, slopes| {
                            let slopes = slopes.iter().zip(path);
                            let slopes = slopes.map(|(w, &f)| w * tops[f as usize]);
                            let rate = self.learning_rate;
                            said.set(leaves[l], value * rate, slopes.map(|w| w * rate));
                        },
                    );
                    tree.scale(self.learning_rate);
                    trees.push(tree);
                    Ok(())
                })?;
                if !grown {
                    return Ok(None);
                }
                asked += 1;
                if asked == 1 {
                    for (tree, line) in trees.iter_mut().zip(&lines) {
                        Liner::fold(tree, line);
                    }
                }
                if stops(asked - 1, &mut trees[(asked - 1) * k..])? {
                    return Ok(Some(trees));
                }
            }
        }
        // Rounds asked for at a time.
        let ahead = if eager { 1 } else { (BATCH / k).max(1) };
        while asked < rounds {
            let first = asked;
            asked = rounds.min(first + ahead);
            for r in first..asked {
                forge.round(seed(r))?;
            }
            trees
                .try_reserve((asked - first) * k)
                .map_err(|_| TOO_LARGE)?;
            if !forge.take(|nodes| trees.push(self.tree(bins, nodes, importance).0))? {
                return Ok(None);
            }
            for r in first..asked {
                if stops(r, &mut trees[r * k..(r + 1) * k])? {
                    return Ok(Some(trees));
                }
            }
        }
        Ok(Some(trees))
    }

    /// Has the device sort the rows of a table into bins, whose cuts then move to where
    /// the targets jump, and give them their first scores, and gives the lines that are
    /// in these. `None` says that it can't.
    fn sort(
        &self,
        forge: &mut Forge,
        start: &Start<'_>,
        bins: &mut Bins,
        liner: &mut Liner,
    ) -> Result<Option<Vec<Whole>>> {
        let &Start::Table {
            x,
            raw,
            base,
            lines,
        } = start
        else {
            return Ok(None);
        };
        let d = x.cols();
        let mut near: Vec<f64> = Vec::with_capacity(d);
        let (mut cuts, mut places) = (Vec::with_capacity(d * 256), Vec::with_capacity(d * 256));
        let mut ends = Vec::with_capacity(d);
        for raw in raw {
            let Some(raw) = raw else {
                return Ok(None);
            };
            near.push(raw.near);
            cuts.extend(raw.cuts);
            places.extend(raw.bins);
            ends.push(raw.ends);
        }
        let sorted = forge.sort(&Values {
            fill: &|first, to| {
                super::simd::wide(
                    #[inline(always)]
                    || {
                        let rows = x.as_slice()[first * d..].chunks_exact(d);
                        for (to, row) in to.chunks_exact_mut(d).zip(rows) {
                            for ((o, v), near) in to.iter_mut().zip(row).zip(&near) {
                                *o = (v - near) as f32;
                            }
                        }
                    },
                );
            },
            cuts: &cuts,
            bins: &places,
            ends: &ends,
        })?;
        if !sorted {
            return Ok(None);
        }
        let scale = Scale::of(self.y);
        let whole = if self.lined {
            let told = (scale.map(|scale| self.told(forge, scale, base[0]))).transpose()?;
            lines(liner, bins, told.as_ref())?
        } else {
            Vec::new()
        };
        self.first(forge, base, &whole, &near)?;
        if let Some(scale) = scale {
            self.move_cuts(forge, scale, bins, liner)?;
        }
        Ok(Some(whole))
    }

    /// Has the device add up all rows' targets, which are near `base` if they are amounts
    /// that may be far from 0.
    fn told(&self, forge: &mut Forge, scale: Scale, base: f64) -> Result<Told> {
        Ok(Told {
            sums: forge.halves(self.short(scale), jumps::MOST)?,
            k: self.k,
            scale,
            near: if matches!(self.obj, Obj::Squared) {
                base
            } else {
                0.0
            },
        })
    }

    /// The scale for the targets that the device has.
    fn short(&self, Scale([from, by]): Scale) -> [f32; 2] {
        [(from - self.from) as f32, by as f32]
    }

    /// Gives sorted rows their first scores: each output's `base` and what its line says
    /// of the values, which the device has less `near`.
    fn first(&self, forge: &mut Forge, base: &[f64], lines: &[Whole], near: &[f64]) -> Result<()> {
        let k = self.k;
        let parts = || lines.iter().map(Whole::parts);
        let mut on: Vec<usize> = (parts().flat_map(|p| p.1))
            .map(|t| t.feature as usize)
            .collect();
        on.sort_unstable();
        on.dedup();
        let mut slopes = try_vec(on.len() * (k + 1), 0.0f32)?;
        for (c, (_, terms)) in parts().enumerate() {
            for t in terms {
                let f = t.feature as usize;
                let to = &mut slopes[on.partition_point(|&o| o < f) * (k + 1)..][..=k];
                (to[0], to[1 + c]) = ((t.mid - near[f]) as f32, t.slope as f32);
            }
        }
        let value = |c: usize| lines.get(c).map_or(0.0, |l| l.parts().0);
        let base: Vec<f32> = (base.iter().enumerate())
            .map(|(c, b)| (b - self.from + value(c)) as f32)
            .collect();
        forge.first(&base, &on, &slopes)
    }

    /// Moves cuts to where the targets jump, and the rows with them, as
    /// [`Liner::move_cuts`] does.
    fn move_cuts(
        &self,
        forge: &mut Forge,
        scale: Scale,
        bins: &mut Bins,
        liner: &mut Liner,
    ) -> Result<()> {
        /// Features taken together: their sums are half a megabyte each.
        const MANY: usize = 32;
        let scale = self.short(scale);
        let on: Vec<usize> = liner.parted(&bins.cuts).collect();
        for on in on.chunks(MANY) {
            let sums = forge.part_sums(on, scale, jumps::MOST)?;
            let mut all = try_vec(on.len(), Ok(None))?;
            let (this, cuts) = (&*liner, &bins.cuts);
            (all.par_iter_mut().zip(sums.as_chunks().0).zip(on))
                .for_each(|((out, sums), &f)| *out = this.moved(&cuts[f], f, sums));
            let (mut who, mut ways) = (Vec::new(), Vec::new());
            for (moved, &f) in all.into_iter().zip(on) {
                if let Some((moved, way)) = moved? {
                    liner.take(f, moved, &mut bins.cuts[f]);
                    who.push(f);
                    ways.extend(way);
                }
            }
            if !who.is_empty() {
                forge.send(&who, ways.as_flattened())?;
            }
        }
        Ok(())
    }

    /// The tree of nodes numbered as in a heap, and its leaves' numbers there.
    fn tree(&self, bins: &Bins, heap: &[Grown], importance: &mut [f64]) -> (Tree, Vec<usize>) {
        let mut nodes = Vec::with_capacity(heap.len() / 2);
        let mut values = Vec::with_capacity(heap.len() / 4);
        let mut leaves = Vec::with_capacity(heap.len() / 4);
        // The numbers of the nodes in `nodes`, level by level.
        let mut numbers = vec![1];
        nodes.push(Node::leaf(0));
        let mut at = 0;
        while let Some(&(mut p)) = numbers.get(at) {
            while let Some(Grown::Pass) = heap.get(p) {
                p *= 2;
            }
            match heap.get(p) {
                Some(&Grown::Split {
                    feature,
                    bin,
                    miss_left,
                    gain,
                }) => {
                    importance[feature] += f64::from(gain);
                    let left = nodes.len() as u32;
                    nodes[at] = Node {
                        feature: feature as u32,
                        bin: bin.min(255) as u8,
                        miss_left,
                        set: NO_SET,
                        // Past the last bin: every value left, missing ones
                        // right.
                        threshold: (bins.cuts[feature].get(bin).copied()).unwrap_or(f64::INFINITY),
                        left,
                        right: left + 1,
                    };
                    nodes.extend([Node::leaf(0); 2]);
                    numbers.extend([2 * p, 2 * p + 1]);
                }
                leaf => {
                    nodes[at] = Node::leaf(values.len() as u32);
                    leaves.push(p);
                    values.push(match leaf {
                        Some(&Grown::Leaf(v)) => f64::from(v),
                        _ => 0.0,
                    });
                }
            }
            at += 1;
        }
        (Tree::new(nodes, values, 1, Vec::new()), leaves)
    }
}

/// How a device gets a feature's values into its bins with numbers of 32 bits.
pub(super) struct Raw {
    /// What is taken from the values first: 0 if such numbers hold them.
    near: f64,
    /// As [`Values`] has them.
    cuts: [f32; 256],
    bins: [[f32; 2]; 256],
    ends: [f32; 4],
}

impl Raw {
    /// For a feature with these `cuts` and `place`, some rows of which have these `values`
    /// and `codes`. `None` says that more than a few would get into other bins, or some to
    /// places in them that are off by more than a 256th.
    pub fn new(values: &[f64], codes: &[u8], cuts: &[f64], place: &Place) -> Option<Self> {
        /// How far apart two such numbers are at most for each 1 of theirs, twice.
        const STEPS: f32 = 2.0 * f32::EPSILON;
        /// How many values may be so close to a cut that they end up on its other side.
        const FEW: usize = CUT_SAMPLE / 10_000;
        let exact = super::simd::wide(
            #[inline(always)]
            || {
                let same = |v: f64| v.is_nan() | (f64::from(v as f32) == v);
                values.iter().fold(true, |all, v| all & same(*v))
            },
        );
        // By how many 256ths a value's place may be off.
        let off = |near: f64, exact: bool| {
            let bins = place.bins[..=cuts.len()].iter().filter(|b| b[1] > 0.0);
            bins.fold(0.0, |most: f64, &[from, by]| {
                let (lo, hi) = (from - near, from - near + 256.0 / by);
                let lost = if exact {
                    0.0
                } else {
                    f64::from(f32::EPSILON) / 2.0 * lo.abs().max(hi.abs())
                };
                let start = (f64::from(lo as f32) - lo).abs();
                let wide = (f64::from(by as f32) / by - 1.0).abs();
                let off = (start + lost) * by + 256.0 * wide;
                most.max(if off.is_nan() { f64::INFINITY } else { off })
            })
        };
        let exact = exact && off(0.0, true) <= NUDGE;
        let near = match cuts.get(cuts.len() / 2) {
            Some(cut) if !exact => *cut,
            _ => 0.0,
        };
        if off(near, exact) > 1.0 {
            return None;
        }
        let less = |v: f64| v - near;
        let mut out = Self {
            near,
            cuts: [f32::INFINITY; 256],
            bins: place.bins.map(|[from, by]| [less(from) as f32, by as f32]),
            ends: [0.0; 4],
        };
        for (to, &cut) in out.cuts.iter_mut().zip(cuts) {
            // The largest such number that is no larger.
            let cut = less(cut);
            let near = cut as f32;
            *to = if f64::from(near) > cut {
                near.next_down()
            } else {
                near
            };
        }
        let [lo, hi] = place.ends.map(|v| less(v) as f32);
        let each = if exact { 0.0 } else { STEPS };
        out.ends = [lo, hi, (place.round as f32).next_up(), each];
        let mut above = [f32::NEG_INFINITY; 256];
        above[1..].copy_from_slice(&out.cuts[..255]);
        let wrong = |(v, c): &(&f64, &u8)| {
            let (v, c) = (less(**v) as f32, usize::from(**c));
            v <= above[c] || v > out.cuts[c]
        };
        let few = exact || values.iter().zip(codes).filter(wrong).count() <= FEW;
        few.then_some(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::cast_precision_loss)]
mod tests {
    use super::super::bins::Kinds;
    use super::super::group::Shared;
    use super::super::sketch;
    use super::*;
    use crate::random::Rng;

    /// What is known of some rows of a table is what would be of a table of them.
    #[test]
    fn some_rows_tell_what_a_table_of_them_would() {
        let mut rng = Rng::seed_from_u64(2);
        let (n, d) = (CUT_SAMPLE + 70_001, 4);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let (v, w) = (rng.next_f64(), rng.standard_normal());
            let hole = if v < 0.2 { f64::NAN } else { w };
            x.extend([v, w.exp(), (9.0 * v).floor(), hole]);
            y.push(v + 0.1 * w);
        }
        let x = Matrix::from_vec(n, d, x).unwrap();
        let kinds = Kinds::scan(&x, &[]).unwrap();
        let (bins, liner, told) =
            Liner::of_some(&x, 255, &kinds, |v, c, _, _| (v.to_vec(), c.to_vec())).unwrap();
        let some: Vec<f64> = (0..CUT_SAMPLE)
            .flat_map(|i| told.iter().map(move |t| t.0[i]))
            .collect();
        let some = Matrix::from_vec(CUT_SAMPLE, d, some).unwrap();
        let cuts = (bins.cuts.clone(), kinds.clone());
        let (all, other) = Liner::at_cuts(&some, cuts, Shared(None)).unwrap();
        assert!(bins.n == all.n && bins.cols == all.cols && bins.max_bins == all.max_bins);
        assert!(liner.table().unwrap() == other.table().unwrap());
        for (f, t) in told.iter().enumerate() {
            assert!(
                liner.fine(f) == other.fine(f) && t.1 == bins.column(f),
                "{f}"
            );
            let (own, other) = (liner.place_of(f).unwrap(), other.place_of(f).unwrap());
            assert!(own.bins == other.bins && own.ends == other.ends, "{f}");
        }
        let y = sketch::targets(&y).unwrap();
        let line = |b: &Bins, l: &Liner| {
            let stat = |i: usize| [1.0, -y[i] as f32];
            let whole = l.whole(b, 1.0, Shared(None), stat, (|v| v, 0.0), None);
            let whole = whole.unwrap();
            let (value, terms) = whole.parts();
            (
                value,
                terms
                    .iter()
                    .map(|t| [f64::from(t.feature), t.mid, t.slope])
                    .collect::<Vec<_>>(),
            )
        };
        let own = line(&bins, &liner);
        assert!(own == line(&all, &other) && !own.1.is_empty());
    }

    /// The Hessians' and gradients' sums that follow from those of targets are those that
    /// adding them up gives, but for how targets are rounded.
    #[test]
    fn sums_of_targets_tell_those_of_gradients() {
        let mut rng = Rng::seed_from_u64(4);
        let n = 40_000;
        let w: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        for (obj, k, from) in [
            (Obj::Squared, 1, 1e6),
            (Obj::Poisson, 1, 0.3),
            (Obj::Gamma, 1, 0.3),
            (Obj::Tweedie(1.4), 1, 0.3),
            (Obj::Logistic(2.5), 1, -0.4),
            (Obj::Softmax(3), 3, 0.2),
        ] {
            let y: Vec<f64> = (w.iter())
                .map(|w| match obj {
                    Obj::Squared => 1e6 + 3.0 * w,
                    Obj::Logistic(_) => f64::from(u8::from(*w < 0.3)),
                    Obj::Softmax(_) => (3.0 * w * w).floor(),
                    _ => 2.0 * w,
                })
                .collect();
            let scale = Scale::of(&y).unwrap();
            let marks = scale.marks(&y).unwrap();
            let near = if k == 1 && from > 1.0 { from } else { 0.0 };
            // Four codes that say something of the targets.
            let code = |i: usize| (4.0 * w[i]) as usize;
            let mut sums = vec![[0u32; 2]; 4 * k];
            for (i, mark) in marks.iter().enumerate() {
                let to = &mut sums[code(i) * k + if k > 1 { y[i] as usize } else { 0 }];
                let more = if k > 1 { 0 } else { *mark as u32 };
                *to = [to[0] + more, to[1] + 1];
            }
            let told = Told {
                sums,
                k,
                scale,
                near,
            };
            let lse = 0.2 + 3f64.ln();
            for class in 0..k {
                let got = told.halves(class, |y| obj.grad(from, y, class, lse));
                let mut want = vec![0.0; 8];
                for (i, &y) in y.iter().enumerate() {
                    let (g, h) = obj.grad(from, y, class, lse);
                    want[2 * code(i)] += h;
                    want[2 * code(i) + 1] -= g;
                }
                // Ten thousand rows a code, each rounded by about a hundredth.
                let most = if k > 1 { 1e-6 } else { 5.0 };
                for (got, want) in got.iter().zip(&want) {
                    let off = (got - want).abs();
                    assert!(off < most, "{obj:?} {class}: {got} {want}");
                }
            }
        }
    }

    /// What a device works out with numbers of 32 bits is what the CPU does, also where
    /// these are not much closer together than the values.
    #[test]
    fn short_numbers_find_the_same_places() {
        let mut rng = Rng::seed_from_u64(5);
        let (n, d) = (CUT_SAMPLE, 7);
        let mut x = Vec::new();
        for _ in 0..n {
            let (v, w) = (rng.next_f64(), rng.standard_normal());
            x.extend([
                12_000_000.0 + (v * 2_000.0).floor(),
                f64::from(300.0 + 0.1 * v as f32),
                f64::from(300.0 + v as f32),
                f64::from(w as f32),
                1.7e9 + 1e5 * v,
                w.exp(),
                1e-36 * v,
            ]);
        }
        let x = Matrix::from_vec(n, d, x).unwrap();
        let kinds = Kinds::scan(&x, &[]).unwrap();
        let (bins, liner, raw) = Liner::of_some(&x, 256, &kinds, Raw::new).unwrap();
        assert!(raw[6].is_none(), "bins narrower than such numbers tell");
        for (f, raw) in raw[..6].iter().enumerate() {
            let raw = raw.as_ref().unwrap();
            let fine = liner.fine(f);
            let mut other = 0;
            for (i, want) in fine.iter().enumerate() {
                let v = (x.as_slice()[i * d + f] - raw.near) as f32;
                let c = raw.cuts.partition_point(|&c| c < v);
                if c != usize::from(bins.column(f)[i]) {
                    other += 1;
                    continue;
                }
                let [from, by] = raw.bins[c];
                let v = v.clamp(raw.ends[0], raw.ends[1]);
                let part = ((v - from) * by + NUDGE as f32).clamp(0.0, 255.0) as u8;
                // Values that are many, or a part apart, are in the same one.
                let most = if f < 3 { 0 } else { 1 };
                assert!(part.abs_diff(*want) <= most, "{f} {i}: {part}, not {want}");
            }
            assert!(other <= if f < 4 { 0 } else { 20 }, "{f}: {other}");
        }
    }
}

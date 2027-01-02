//! Trees whose nodes at one depth all ask the same question.
//!
//! A node that picks its own split picks the best of thousands, on rows
//! that get fewer with every level, so much of what the split seems to gain
//! is noise. Here a level picks one split for all of its nodes: the one
//! whose gains, added up over the nodes, are the largest. That is far harder
//! to fool, so such a tree learns less of the noise, and a model of many of
//! them predicts better (CatBoost's trees are of this kind: Prokhorenkova et
//! al., *CatBoost: unbiased boosting with categorical features*, NeurIPS
//! 2018).
//!
//! A node that gains nothing from its level's question sits it out and hears
//! the next level's. Categories are put in one order a tree, by what the
//! root's rows say of them, and a level's question cuts that order in two.

use super::{Cand, QuantGrower, Recs, Shape, MAX_CLASSES};
use crate::error::Result;
use crate::ml::tree::grow::{cat_order, Criterion, Few, Ridge, SearchCtx, Split};
use crate::ml::{par, try_vec};
use looma::prelude::*;

/// A question's place: a feature's position, and in the feature's gains.
#[derive(Clone, Copy)]
pub(super) struct Question {
    pos: usize,
    at: usize,
}

/// What a level's nodes gain from each question, and the categories' order.
#[derive(Default)]
pub(super) struct Common {
    /// By feature, then by the last bin (or place in the order) that goes
    /// left: first with missing values right, then with them left.
    gains: Vec<f64>,
    /// By feature, its categories in order, and where each feature's end.
    order: Vec<u16>,
    ends: Vec<usize>,
}

impl Common {
    /// The categories of the feature at `pos`, in the tree's order.
    fn order(&self, pos: usize) -> &[u16] {
        let from = pos.checked_sub(1).map_or(0, |p| self.ends[p]);
        &self.order[from..self.ends[pos]]
    }

    /// Forgets the last level's gains, or makes room for `len`.
    pub fn clear(&mut self, len: usize) -> Result<()> {
        self.gains.fill(0.0);
        if self.gains.len() != len {
            self.gains = try_vec(len, 0.0)?;
        }
        Ok(())
    }

    /// The question that gains the most, the first of several, or nothing if
    /// none gains.
    pub fn best(&self, shape: Shape) -> Option<Question> {
        let mut best = (0.0, None);
        for (pos, gains) in self.gains.chunks_exact(2 * shape.slots).enumerate() {
            for (at, &g) in gains.iter().enumerate() {
                if g > best.0 {
                    best = (g, Some(Question { pos, at }));
                }
            }
        }
        best.1
    }
}

/// Runs `f` with `len` zeros, on the stack for a histogram of as many outputs as
/// trees here have.
pub(in crate::ml::tree) fn with_room<R>(len: usize, f: impl FnOnce(&mut [f64]) -> R) -> Result<R> {
    const ONE: usize = 2 * (256 + 3);
    const ALL: usize = (2 * MAX_CLASSES + 1) * (256 + 3);
    if len <= ONE {
        Ok(on_stack::<ONE, R>(len, f))
    } else if len <= ALL {
        Ok(on_stack::<ALL, R>(len, f))
    } else {
        Ok(f(&mut try_vec(len, 0.0)?))
    }
}

/// Runs `f` with the first `len` of `N` zeros.
#[inline(never)]
fn on_stack<const N: usize, R>(len: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    f(&mut [0.0; N][..len])
}

impl<C: Criterion> QuantGrower<'_, C> {
    /// Puts every feature's categories in order by what the root's rows say
    /// of them: for several outputs, in the order of the one that gains most.
    pub(super) fn sort_categories(
        &self,
        r: Recs<'_>,
        shape: Shape,
        root: &Cand,
        common: &mut Common,
    ) -> Result<()> {
        common.order.clear();
        common.ends.clear();
        let (bins, crit, dim) = (self.bins, self.crit, self.crit.dim());
        let fl = shape.slots * shape.lanes;
        for (pos, &f) in r.features.iter().enumerate() {
            let f = f as usize;
            if let (true, Some(hist)) = (bins.kinds.is_cat(f), &root.hist) {
                let codes = bins.max_bins;
                with_room((codes + 3) * dim, |room| {
                    let (h, buf) = room.split_at_mut(codes * dim);
                    r.widen_all(&hist[pos * fl..(pos + 1) * fl], shape.lanes, h, dim);
                    let ctx = self.ctx(&root.sums, root.lo, root.hi);
                    let o = if crit.orders() > 1 {
                        ctx.best_cat(bins, f, h, buf).1 >> 10
                    } else {
                        0
                    };
                    let mut ord = [(0.0, 0u16); 256];
                    let n = cat_order(crit, bins, f, h, o, &mut ord);
                    common.order.extend(ord[..n].iter().map(|o| o.1));
                })?;
            }
            common.ends.push(common.order.len());
        }
        Ok(())
    }

    /// Adds what every question would gain each of `nodes` that may be split
    /// to the gains.
    pub(super) fn ask(
        &self,
        r: Recs<'_>,
        shape: Shape,
        nodes: &[Cand],
        common: &mut Common,
    ) -> Result<()> {
        let d = r.features.len();
        let mut gains = std::mem::take(&mut common.gains);
        let asked = nodes.iter().filter(|c| self.asks(c)).count();
        let one = |first: usize, gains: &mut [f64]| -> Result<()> {
            for (g, gains) in gains.chunks_exact_mut(2 * shape.slots).enumerate() {
                for c in nodes.iter().filter(|c| self.asks(c)) {
                    self.ask_one(r, shape, first + g, c, common, gains)?;
                }
            }
            Ok(())
        };
        let threads = looma::current_num_threads();
        let work = asked * d * self.bins.max_bins;
        let done = if threads <= 1 || work < par::MIN_PARALLEL_WORK / 4 {
            one(0, &mut gains)
        } else {
            let some = d.div_ceil(4 * threads).max(1);
            gains
                .par_chunks_mut(some * 2 * shape.slots)
                .enumerate()
                .try_for_each(|(g, gains)| one(g * some, gains))
        };
        common.gains = gains;
        done
    }

    fn asks(&self, c: &Cand) -> bool {
        c.hist.is_some() && self.splittable(c)
    }

    /// Adds what the questions about the feature at `pos` would gain `c`.
    fn ask_one(
        &self,
        r: Recs<'_>,
        shape: Shape,
        pos: usize,
        c: &Cand,
        common: &Common,
        gains: &mut [f64],
    ) -> Result<()> {
        let (bins, crit) = (self.bins, self.crit);
        let f = r.features[pos] as usize;
        let fl = shape.slots * shape.lanes;
        let Some(hist) = &c.hist else { return Ok(()) };
        let hist = &hist[pos * fl..(pos + 1) * fl];
        let ctx = self.ctx(&c.sums, c.lo, c.hi);
        let floor = self.config.min_gain;
        let (amounts, gaps) = (!bins.kinds.is_cat(f), bins.kinds.missing[f]);
        if let Some(ridge) = crit.ridge() {
            if amounts && !gaps && crit.monotone(f) == 0 {
                let n = bins.cuts[f].len();
                r.add_gains(ridge, hist, shape.lanes, &ctx, floor, &mut gains[..n]);
                return Ok(());
            }
        }
        let (dim, codes) = (crit.dim(), bins.max_bins);
        with_room((codes + 3) * dim, |room| {
            let (h, buf) = room.split_at_mut(codes * dim);
            r.widen_all(hist, shape.lanes, h, dim);
            let (left, rest) = buf.split_at_mut(dim);
            let (right, with) = rest.split_at_mut(dim);
            let (some, more) = gains.split_at_mut(shape.slots);
            let miss = ctx.missing(bins, f, h);
            let order = if amounts { &[] } else { common.order(pos) };
            let len = if amounts {
                bins.cuts[f].len() + 1
            } else {
                order.len()
            };
            let m = crit.monotone(f);
            // Only where values are missing is the last bin a question too.
            for i in 0..if gaps { len } else { len.saturating_sub(1) } {
                let bin = order.get(i).map_or(i, |&c| c.into());
                for (l, v) in left.iter_mut().zip(&h[bin * dim..(bin + 1) * dim]) {
                    *l += v;
                }
                let worth = |g: Option<f64>| g.filter(|&g| g > floor).unwrap_or(0.0);
                let own = worth(ctx.gain(left, right, m));
                some[i] += own;
                more[i] += match miss {
                    Some(miss) => {
                        for ((w, l), v) in with.iter_mut().zip(left.iter()).zip(miss) {
                            *w = l + v;
                        }
                        worth(ctx.gain(with, right, m))
                    }
                    None => own,
                };
            }
        })
    }

    /// Splits `c` as the level's question `q` has it, if it may be split so
    /// and gains. `hist` is the node's histogram.
    pub(super) fn answer(
        &self,
        r: Recs<'_>,
        shape: Shape,
        q: Question,
        c: &Cand,
        hist: &[i32],
        common: &Common,
    ) -> Result<Option<Split>> {
        let (bins, dim) = (self.bins, self.crit.dim());
        let f = r.features[q.pos] as usize;
        let fl = shape.slots * shape.lanes;
        let hist = &hist[q.pos * fl..(q.pos + 1) * fl];
        let (cut, miss_left) = (q.at % shape.slots, q.at >= shape.slots);
        let cats = bins.kinds.is_cat(f);
        let mut sums = [0i64; 16];
        let mut take = |bin: usize| {
            for (s, &v) in sums
                .iter_mut()
                .zip(&hist[bin * shape.lanes..][..shape.lanes])
            {
                *s += i64::from(v);
            }
        };
        if cats {
            let sent = &common.order(q.pos)[..=cut];
            sent.iter().for_each(|&c| take(c.into()));
        } else {
            (0..=cut).for_each(&mut take);
        }
        if miss_left {
            take(bins.miss_code(f));
        }
        let mut left = Few::zeros(dim)?;
        r.widen(sums.iter().take(2 * r.pairs).map(|&v| v as f64), &mut left);
        let mut right = Few::zeros(dim)?;
        let ctx = self.ctx(&c.sums, c.lo, c.hi);
        let gain = ctx.gain(&left, &mut right, self.crit.monotone(f));
        let Some(gain) = gain.filter(|&g| g > self.config.min_gain) else {
            return Ok(None);
        };
        let set = if cats {
            let mut bits = [0u64; 4];
            for &c in &common.order(q.pos)[..=cut] {
                bits[usize::from(c >> 6)] |= 1 << (c & 63);
            }
            Some(bits)
        } else {
            None
        };
        Ok(Some(Split {
            gain,
            feature: f,
            bin: if cats { 0 } else { cut },
            miss_left,
            set,
            left,
        }))
    }
}

impl Recs<'_> {
    /// Adds what each threshold of a feature, by its last bin on the left,
    /// gains a node past `floor`, by the score `Σ g² / (h + λ)`.
    fn add_gains<C: Criterion>(
        &self,
        ridge: Ridge,
        hist: &[i32],
        lanes: usize,
        ctx: &SearchCtx<'_, C>,
        floor: f64,
        out: &mut [f64],
    ) {
        const B: usize = 256;
        let n = out.len();
        crate::ml::tree::simd::wide(
            #[inline(always)]
            || {
                let (mut gain, mut hess) = ([0.0f64; B], [0.0f64; B]);
                let whole = self.ridge_gains(
                    ridge,
                    &hist[..(n + 1) * lanes],
                    lanes,
                    n,
                    &mut gain,
                    &mut hess,
                );
                let (parent, empty, least) = (ctx.parent, ctx.empty, ridge.least);
                for ((o, &gain), &h) in out.iter_mut().zip(&gain).zip(&hess) {
                    let r = whole - h;
                    let fits = (h > empty) & (r > empty) & (h >= least) & (r >= least);
                    let g = gain - parent;
                    *o += if fits & (g > floor) { g } else { 0.0 };
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::QuantWork;
    use super::*;
    use crate::linalg::Matrix;
    use crate::ml::tree::bins::{Bins, Kinds};
    use crate::ml::tree::group::Shared;
    use crate::ml::tree::grow::{GrowConfig, Tree, LEAF, NO_SET};
    use crate::random::Rng;

    /// Squared error, by the quick way over a histogram or the long one.
    struct Squares {
        quick: bool,
        least: f64,
    }

    impl Criterion for Squares {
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
            self.quick.then_some(Ridge {
                lambda: 1.0,
                least: self.least,
            })
        }
        fn valid(&self, s: &[f64]) -> bool {
            s[0] >= self.least
        }
        fn leaf(&self, s: &[f64], _lo: f64, _hi: f64, out: &mut [f64]) {
            out[0] = -s[1] / (s[0] + 1.0);
        }
    }

    /// 3,000 rows: three amounts, of which the second has gaps, and two
    /// columns of 7 and 40 categories; and what trees are to say of them, in
    /// whole numbers so that nothing is rounded.
    fn table() -> (Matrix, Vec<f32>) {
        let mut rng = Rng::seed_from_u64(8);
        let mut x = Vec::new();
        let mut grads = Vec::new();
        for _ in 0..3_000 {
            let [a, b, c] = [0; 3].map(|_| rng.standard_normal());
            let [s, t] = [7.0, 40.0].map(|k| (rng.next_f64() * k).floor());
            let gap = rng.next_f64() < 0.2;
            let y = 2.0 * a * f64::from(s % 3.0 == 1.0) + if gap { 1.0 } else { b.signum() };
            let y = y + (t * 1.7).sin() + c * c + rng.standard_normal();
            x.extend([a, if gap { f64::NAN } else { b }, c, s, t]);
            grads.extend([1.0, (-4.0 * y).round().clamp(-32.0, 32.0) as f32]);
        }
        (Matrix::from_vec(3_000, 5, x).unwrap(), grads)
    }

    fn grow(crit: &Squares, depth: usize, hist_budget: usize) -> (Bins, Tree) {
        let (x, grads) = table();
        let kinds = Kinds::scan(&x, &[3, 4]).unwrap();
        let bins = Bins::new(&x, 64, &kinds).unwrap();
        let n = x.rows();
        let mut work = QuantWork::new(n, 1).unwrap();
        let features = [0, 1, 2, 3, 4];
        let ready = work.load(&bins, &features, None, &grads, 1, Shared(None));
        assert!(ready.unwrap());
        work.idx.extend(0..n as u32);
        let grown = QuantGrower {
            bins: &bins,
            crit,
            config: GrowConfig {
                max_depth: depth,
                max_leaves: usize::MAX,
                min_gain: 0.0,
                min_split: 0.0,
                node_features: 0,
                allow_equal: false,
                hist_budget,
                level_frac: 1.0,
                node_frac: 1.0,
                even: true,
            },
            leaf_ranges: true,
            shared: Shared(None),
        }
        .grow(&mut work, &mut [0.0; 5])
        .unwrap();
        let rows: usize = work.spans.iter().map(|s| s.end - s.start).sum();
        assert_eq!(rows, n);
        (bins, grown)
    }

    type Asked = (u32, u8, bool, Vec<u64>);

    /// The questions of a tree in the order of its levels.
    fn questions(t: &Tree) -> Vec<Asked> {
        let mut out: Vec<Asked> = Vec::new();
        // The nodes were written down level by level.
        let mut level = vec![0];
        while !level.is_empty() {
            let mut next = Vec::new();
            for i in level {
                let n = &t.nodes[i];
                if n.feature == LEAF {
                    continue;
                }
                let set = if n.set == NO_SET {
                    Vec::new()
                } else {
                    t.sets[usize::from(n.set)].bits.clone()
                };
                let q = (n.feature, n.bin, n.miss_left, set);
                if !out.contains(&q) {
                    out.push(q);
                }
                next.extend([n.left as usize, n.right as usize]);
            }
            level = next;
        }
        out
    }

    #[test]
    fn a_level_asks_what_gains_its_nodes_the_most() {
        let crit = Squares {
            quick: true,
            least: 20.0,
        };
        let (bins, tree) = grow(&crit, 4, usize::MAX);
        let asked = questions(&tree);
        assert_eq!(asked.len(), 4, "{asked:?}");
        let (x, grads) = table();
        let n = x.rows();
        let g = |i: usize| f64::from(grads[2 * i + 1]);
        // What a question gains the nodes that `at` puts the rows in.
        let score = |s: [f64; 2]| s[1] * s[1] / (s[0] + 1.0);
        let gain = |at: &[usize], left: &dyn Fn(usize) -> bool| {
            let mut sums = vec![[[0.0; 2]; 2]; 16];
            for i in 0..n {
                let s = &mut sums[at[i]][usize::from(left(i))];
                *s = [s[0] + 1.0, s[1] + g(i)];
            }
            let of = |[a, b]: &[[f64; 2]; 2]| {
                let all = [a[0] + b[0], a[1] + b[1]];
                let fits = a[0] >= 20.0 && b[0] >= 20.0;
                let gain = score(*a) + score(*b) - score(all);
                if fits && gain > 0.0 {
                    gain
                } else {
                    0.0
                }
            };
            let gains: Vec<f64> = sums.iter().map(of).collect();
            (gains.iter().sum::<f64>(), gains)
        };
        let mut at = vec![0; n];
        for (f, bin, miss_left, set) in asked {
            let code = |i: usize, f: usize| bins.column(f)[i];
            let goes = |i: usize, f: usize, bin: u8, miss_left: bool| {
                let c = code(i, f);
                let gap = bins.kinds.missing[f] && usize::from(c) == bins.miss_code(f);
                if gap {
                    miss_left
                } else {
                    c <= bin
                }
            };
            let f = f as usize;
            let left = |i: usize| {
                if set.is_empty() {
                    goes(i, f, bin, miss_left)
                } else {
                    let c = code(i, f);
                    set[usize::from(c >> 6)] >> (c & 63) & 1 == 1
                }
            };
            let (best, gains) = gain(&at, &left);
            for f in 0..3 {
                for bin in 0..64 {
                    for miss_left in [false, true] {
                        let (other, _) = gain(&at, &|i| goes(i, f, bin, miss_left));
                        assert!(other <= best * (1.0 + 1e-9), "{other} > {best}");
                    }
                }
            }
            // One category against the others is a question too, but not one
            // that the order of the root's always has.
            for i in 0..n {
                at[i] = 2 * at[i] + usize::from(gains[at[i]] > 0.0 && left(i));
            }
        }
    }

    #[test]
    fn every_way_to_the_gains_grows_the_same_tree() {
        for least in [1.0, 40.0] {
            let of = |quick, budget| grow(&Squares { quick, least }, 6, budget).1;
            let tree = of(true, usize::MAX);
            assert!(tree.nodes.len() > 40, "{}", tree.nodes.len());
            assert!(questions(&tree).len() <= 6);
            // With room for two histograms, and without the quick way.
            assert!(tree == of(true, 0), "{least}: another budget");
            let slow = of(false, usize::MAX);
            assert_eq!(questions(&tree), questions(&slow), "{least}");
        }
    }
}

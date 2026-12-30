//! Boosting on a GPU: settings and tables that it takes, and its trees as
//! the CPU keeps them.

use super::bins::Bins;
use super::boost::Obj;
use super::grow::{Node, Tree, NO_SET};
use super::linear::{Liner, Sums};
use crate::engine::{Device, Forge, Grad, Grown, TreePlan, BATCH, MAX_DEPTH};
use crate::error::{Result, StatError};
use crate::ml::try_vec;

const TOO_LARGE: StatError = StatError::InvalidParameter("allocation too large");

/// The most classes: a round's kernels take each one's scores in turn.
const MAX_OUTPUTS: usize = 32;

/// What is boosted.
pub(super) struct Task<'a> {
    pub device: Device,
    pub bins: &'a Bins,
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
    /// How many rounds' trees have lines.
    pub lined: usize,
}

impl Task<'_> {
    /// Whether a device can grow it.
    pub fn fits(&self) -> bool {
        self.plan(&[]).is_some()
    }

    /// What the device is to grow, if it can.
    fn plan(&self, importance: &[f64]) -> Option<TreePlan> {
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
        let varies = |&f: &usize| !self.bins.cuts[f].is_empty() || self.bins.kinds.missing[f];
        let mut order: Vec<usize> = (0..self.bins.d).filter(varies).collect();
        let gain = |f: usize| importance.get(f).copied().unwrap_or(0.0);
        order.sort_by(|&a, &b| gain(b).total_cmp(&gain(a)));
        let plan = TreePlan {
            rows: self.bins.n,
            features: self.bins.d,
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

    /// Grows up to `rounds` rounds on from the scores `start`, less `from`
    /// and output by output, and adds the features' gains to `importance`. The
    /// first have lines, which `liner` fits. `stops` sees each round's trees,
    /// right after they are grown if it is `eager`, and may end them. `None` says
    /// that the CPU has to grow them, for the settings or the statistics' sizes.
    pub fn grow(
        &self,
        start: &[f32],
        rounds: usize,
        eager: bool,
        liner: Option<&Liner<'_>>,
        importance: &mut [f64],
        mut stops: impl FnMut(usize, &mut [Tree]) -> Result<bool>,
    ) -> Result<Option<Vec<Tree>>> {
        let Some(plan) = self.plan(importance) else {
            return Ok(None);
        };
        let (n, k) = (self.bins.n, self.k);
        let mut y = try_vec(n, 0.0f32)?;
        for (o, v) in y.iter_mut().zip(self.y) {
            *o = (v - self.from) as f32;
        }
        let cuts: Vec<(usize, bool)> = (self.bins.cuts.iter())
            .zip(&self.bins.kinds.missing)
            .map(|(c, &m)| (c.len(), m))
            .collect();
        let mut forge = Forge::new(self.device, &plan, &self.bins.cols, &cuts, &y, start)?;
        let seed = |r: usize| ((r as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32;
        let mut trees: Vec<Tree> = Vec::new();
        let mut asked = 0;
        if let Some(liner) = liner {
            let (tops, table) = liner.table(self.bins)?;
            forge.slope(&table, |f, out| liner.fine(self.bins, f, out))?;
            while asked < self.lined.min(rounds) {
                trees.try_reserve(k).map_err(|_| TOO_LARGE)?;
                let grown = forge.lined(seed(asked), |nodes, sums, said| {
                    let (mut tree, leaves) = self.tree(nodes, importance);
                    liner.fit_from(
                        &mut tree,
                        self.bins,
                        self.crit[0],
                        self.cap,
                        |l, path| Sums::of(&sums.leaf(leaves[l]), path, &tops),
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
            if !forge.take(|nodes| trees.push(self.tree(nodes, importance).0))? {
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

    /// The tree of nodes numbered as in a heap, and its leaves' numbers there.
    fn tree(&self, heap: &[Grown], importance: &mut [f64]) -> (Tree, Vec<usize>) {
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
                        threshold: (self.bins.cuts[feature].get(bin).copied())
                            .unwrap_or(f64::INFINITY),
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

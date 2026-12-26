//! Boosting on a GPU: settings and tables that it takes, and its trees as
//! the CPU keeps them.

use super::bins::Bins;
use super::boost::Obj;
use super::grow::{Node, Tree, NO_SET};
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
    /// Each output's first raw score.
    pub base: &'a [f64],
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
}

/// Trees by round, and each feature's gain.
type Grove = (Vec<Tree>, Vec<f64>);

impl Task<'_> {
    /// What the device is to grow, if it can.
    fn plan(&self) -> Option<TreePlan> {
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
        let plan = TreePlan {
            rows: self.bins.n,
            features: self.bins.d,
            outputs: self.base.len(),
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
        };
        (self.depth <= MAX_DEPTH && plan.fits()).then_some(plan)
    }

    /// Grows up to `rounds` rounds. `stops` sees each round's trees, right
    /// after they are grown if it is `eager`, and may end them. `None` says
    /// that the CPU has to grow them, for the settings (as when they are not
    /// `simple`) or the statistics' sizes.
    pub fn grow(
        &self,
        simple: bool,
        rounds: usize,
        eager: bool,
        mut stops: impl FnMut(usize, &[Tree]) -> Result<bool>,
    ) -> Result<Option<Grove>> {
        let Some(plan) = self.plan().filter(|_| simple) else {
            // Settings that the CPU takes should not hide a missing device.
            self.device.check()?;
            return Ok(None);
        };
        let (n, d, k) = (self.bins.n, self.bins.d, self.base.len());
        // Squared errors' targets are taken from the first score, so that
        // `f32`s hold them as well as can be.
        let squared = matches!(self.obj, Obj::Squared);
        let mut y = try_vec(n, 0.0f32)?;
        let mut base = try_vec(k, 0.0f32)?;
        let from = if squared { self.base[0] } else { 0.0 };
        for (o, v) in y.iter_mut().zip(self.y) {
            *o = (v - from) as f32;
        }
        if !squared {
            for (o, &v) in base.iter_mut().zip(self.base) {
                *o = v as f32;
            }
        }
        let cuts: Vec<(usize, bool)> = (self.bins.cuts.iter())
            .zip(&self.bins.kinds.missing)
            .map(|(c, &m)| (c.len(), m))
            .collect();
        let mut forge = Forge::new(self.device, &plan, &self.bins.cols, &cuts, &y, &base)?;
        let mut trees: Vec<Tree> = Vec::new();
        let mut importance = try_vec(d, 0.0)?;
        // Rounds asked for at a time.
        let ahead = if eager { 1 } else { (BATCH / k).max(1) };
        let mut asked = 0;
        while asked < rounds {
            let first = asked;
            asked = rounds.min(first + ahead);
            for r in first..asked {
                let seed = (r as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                forge.round(seed as u32)?;
            }
            trees
                .try_reserve((asked - first) * k)
                .map_err(|_| TOO_LARGE)?;
            if !forge.take(|nodes| trees.push(self.tree(nodes, &mut importance)))? {
                return Ok(None);
            }
            for r in first..asked {
                if stops(r, &trees[r * k..(r + 1) * k])? {
                    return Ok(Some((trees, importance)));
                }
            }
        }
        Ok(Some((trees, importance)))
    }

    /// The tree of nodes numbered as in a heap.
    fn tree(&self, heap: &[Grown], importance: &mut [f64]) -> Tree {
        let mut nodes = Vec::with_capacity(heap.len() / 2);
        let mut values = Vec::with_capacity(heap.len() / 4);
        // The numbers of the nodes in `nodes`, level by level.
        let mut numbers = vec![1];
        nodes.push(Node::leaf(0));
        let mut at = 0;
        while let Some(&p) = numbers.get(at) {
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
                    values.push(match leaf {
                        Some(&Grown::Leaf(v)) => f64::from(v),
                        _ => 0.0,
                    });
                }
            }
            at += 1;
        }
        Tree::new(nodes, values, 1, Vec::new())
    }
}

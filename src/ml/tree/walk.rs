//! Many rows down a tree at once.
//!
//! A walk down a tree waits at every node for the one before it. Sixteen
//! rows a node at a time, with no branch to guess, keep the CPU busy during
//! those waits: several times as many rows a second, on one core, with the
//! same leaves.

use super::grow::{Node, Tree, LEAF};
use crate::error::Result;
use crate::linalg::Matrix;
use crate::ml::try_vec;

/// Rows a tree is walked with before the next tree: few enough for their
/// numbers to stay in the fastest cache.
const BLOCK: usize = 64;

/// Rows walked in step.
const ABREAST: usize = 16;

/// Numbers of a block that are copied when some are missing.
const COPY: usize = 4096;

/// A node as the walk reads it: a row goes to `next` if its value is at most
/// `threshold`, else to the node after that. A leaf leads to itself.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Step {
    threshold: f64,
    /// `f`, or `-1 - f` for a node that sends a missing `f` left.
    feature: i32,
    next: u32,
}

/// The nodes of a tree without splits on categories, siblings side by side.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Steps {
    steps: Vec<Step>,
    /// The leaf at each node, for leaves.
    leaf: Vec<u32>,
    depth: usize,
}

impl Steps {
    /// The steps of `nodes`, or none if they can't be walked so.
    pub fn new(nodes: &[Node]) -> Self {
        let mut out = Self::default();
        let simple = |n: &Node| n.feature == LEAF || n.set == super::grow::NO_SET;
        if nodes.is_empty() || !nodes.iter().all(simple) {
            return out;
        }
        if nodes.len() >= LEAF as usize {
            return out;
        }
        // Level by level, so that a level's nodes are near each other. Until its
        // turn comes, a step has its node's place for its leaf.
        out.steps.reserve_exact(nodes.len());
        out.leaf.reserve_exact(nodes.len());
        out.leaf.push(0);
        // Where the level ends.
        let mut end = 1;
        for at in 0..nodes.len() {
            let n = out.leaf.get(at).and_then(|&i| nodes.get(i as usize));
            let Some(n) = n else {
                // Some nodes are not the tree's, or a child is none of them.
                if at == out.leaf.len() {
                    break;
                }
                return Self::default();
            };
            if at == end {
                out.depth += 1;
                end = out.leaf.len();
            }
            if n.feature == LEAF {
                out.steps.push(Step {
                    threshold: f64::INFINITY,
                    feature: 0,
                    next: at as u32,
                });
                out.leaf[at] = n.left;
                continue;
            }
            let Ok(f) = i32::try_from(n.feature) else {
                return Self::default();
            };
            if out.leaf.len() + 2 > nodes.len() {
                return Self::default();
            }
            out.steps.push(Step {
                // All that is not missing goes left of an infinite one,
                // what is missing, read as infinite, does not.
                threshold: n.threshold.min(f64::MAX),
                feature: if n.miss_left { -1 - f } else { f },
                next: out.leaf.len() as u32,
            });
            out.leaf[at] = 0;
            out.leaf.extend([n.left, n.right]);
        }
        out
    }

    /// The leaves of the rows of `x`, `stride` numbers each, whose feature
    /// 0 is at `zero`.
    #[inline]
    fn leaves(&self, x: &[f64], stride: usize, zero: usize, leaves: &mut [u32]) {
        let (full, rest) = leaves.as_chunks_mut::<ABREAST>();
        let done = full.len() * ABREAST * stride;
        for (g, group) in full.iter_mut().enumerate() {
            self.abreast(x, stride, g * ABREAST * stride + zero, group);
        }
        for (j, one) in rest.as_chunks_mut::<1>().0.iter_mut().enumerate() {
            self.abreast(x, stride, done + j * stride + zero, one);
        }
    }

    /// Those of `N` rows, whose first has its feature 0 at `from`.
    #[inline]
    fn abreast<const N: usize>(&self, x: &[f64], stride: usize, from: usize, out: &mut [u32; N]) {
        let mut at = [0u32; N];
        let steps = self.steps.as_slice();
        let down = |at: &mut [u32; N]| {
            let mut row = from;
            for a in at.iter_mut() {
                let s = &steps[*a as usize];
                // False for what is missing, which goes right.
                let left = x[row.wrapping_add_signed(s.feature as isize)] <= s.threshold;
                *a = s.next + u32::from(!left);
                row += stride;
            }
        };
        // Deep trees have most leaves well above the last.
        let mut left = self.depth;
        while left > 8 {
            let before = at;
            down(&mut at);
            left -= 1;
            if at == before {
                left = 0;
            }
        }
        for _ in 0..left {
            down(&mut at);
        }
        for (o, a) in out.iter_mut().zip(at) {
            *o = self.leaf[a as usize];
        }
    }
}

/// Runs `f` with room for the `k` numbers of each of up to 512 rows: on the
/// stack unless `k` is large.
pub(crate) fn with_block<R>(k: usize, f: impl FnOnce(&mut [f64]) -> R) -> Result<R> {
    const STACK: usize = 1024;
    if k <= STACK {
        let mut room = [0.0; STACK];
        let rows = (STACK / k.max(1)).min(8 * BLOCK);
        Ok(f(&mut room[..rows * k]))
    } else {
        Ok(f(&mut try_vec(k, 0.0)?))
    }
}

/// Calls `f(tree, first, leaves)` for each of `trees` and each block of the
/// rows `from..to` of `x`: `leaves` are where the rows from `first` on end in
/// the tree. For every block, the trees come in order.
pub(crate) fn each_leaf(
    trees: &[Tree],
    x: &Matrix,
    from: usize,
    to: usize,
    mut f: impl FnMut(usize, usize, &[u32]),
) {
    let d = x.cols();
    if d == 0 {
        return;
    }
    let two = trees.iter().any(|t| !t.plain);
    let stride = if two { 2 * d } else { d };
    let most = if two { COPY / stride } else { BLOCK };
    let block = most.clamp(1, BLOCK);
    let mut copy = [0.0; COPY];
    let mut leaves = [0u32; BLOCK];
    let mut first = from;
    while first < to {
        let rows = block.min(to - first);
        let leaves = &mut leaves[..rows];
        let x_rows = &x.as_slice()[first * d..(first + rows) * d];
        // A leaf's threshold is above everything but what is missing.
        let missing = two || x_rows.iter().fold(false, |m, v| m | !v.is_finite());
        let read = match copy.get_mut(..rows * stride) {
            _ if !missing => Some(x_rows),
            None => None,
            Some(c) => {
                if two {
                    // What sends missing values left runs back from the
                    // middle, what sends them right runs on from it.
                    for (o, v) in c.chunks_exact_mut(stride).zip(x_rows.chunks_exact(d)) {
                        let (left, right) = o.split_at_mut(d);
                        for ((l, r), &v) in left.iter_mut().rev().zip(right).zip(v) {
                            let gone = v.is_nan();
                            *l = if gone {
                                f64::NEG_INFINITY
                            } else {
                                v.min(f64::MAX)
                            };
                            *r = if gone { f64::INFINITY } else { v.min(f64::MAX) };
                        }
                    }
                } else {
                    for (o, v) in c.iter_mut().zip(x_rows) {
                        *o = if v.is_nan() {
                            f64::INFINITY
                        } else {
                            v.min(f64::MAX)
                        };
                    }
                }
                Some(&*c)
            }
        };
        for (t, tree) in trees.iter().enumerate() {
            match read {
                Some(read) if !tree.walk.steps.is_empty() => {
                    tree.walk.leaves(read, stride, stride - d, leaves);
                }
                _ => {
                    for (j, l) in leaves.iter_mut().enumerate() {
                        *l = tree.leaf(x.row(first + j)) as u32;
                    }
                }
            }
            f(t, first, leaves);
        }
        first += rows;
    }
}

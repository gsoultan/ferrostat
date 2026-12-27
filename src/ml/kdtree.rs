//! A k-d tree over the rows of a matrix, for nearest-neighbour and radius
//! queries under any Minkowski distance (DBSCAN, LOF).
//!
//! Nodes split their widest dimension at the median, so the depth is at
//! most `⌈log₂(n / LEAF)⌉ + 1` and queries need only a fixed stack. Each node
//! keeps its bounding box; a subtree is skipped when the box is farther than
//! the current bound. Points are stored in tree order, so a leaf's points
//! are contiguous in memory.

use super::knn::Distance;
use super::try_vec;
use crate::error::{Result, StatError};
use crate::linalg::Matrix;

/// Points per leaf at most.
const LEAF: usize = 32;

/// Deepest possible tree (2^60 rows is beyond any machine).
const MAX_DEPTH: usize = 64;

const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq)]
struct KdNode {
    start: u32,
    end: u32,
    left: u32,
    right: u32,
}

/// A k-d tree over `n` points of dimension `d`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct KdTree {
    pub d: usize,
    /// Points in tree order, row-major.
    data: Vec<f64>,
    /// `index[k]` is the original row of stored point `k`.
    index: Vec<u32>,
    nodes: Vec<KdNode>,
    /// Per node, `lo[0..d]` then `hi[0..d]`.
    bounds: Vec<f64>,
    pub metric: Distance,
}

impl KdTree {
    /// Builds the tree over the rows of `x` (finite values, at most
    /// `u32::MAX − 1` rows).
    pub fn new(x: &Matrix, metric: Distance) -> Result<Self> {
        metric.check()?;
        let (n, d) = x.shape();
        if n >= NONE as usize {
            return Err(StatError::InvalidParameter("at most 2^32 - 2 rows"));
        }
        let mut index: Vec<u32> = (0..n as u32).collect();
        let mut nodes: Vec<KdNode> = Vec::new();
        let mut bounds: Vec<f64> = Vec::new();
        // (node, depth)
        let mut queue: std::collections::VecDeque<(usize, usize)> =
            std::collections::VecDeque::new();
        nodes.push(KdNode {
            start: 0,
            end: n as u32,
            left: NONE,
            right: NONE,
        });
        queue.push_back((0, 0));
        while let Some((at, depth)) = queue.pop_front() {
            let (s, e) = (nodes[at].start as usize, nodes[at].end as usize);
            // Bounding box.
            let base = bounds.len();
            if base != at * 2 * d {
                return Err(StatError::InvalidParameter("k-d tree build order"));
            }
            bounds.extend(std::iter::repeat_n(f64::INFINITY, d));
            bounds.extend(std::iter::repeat_n(f64::NEG_INFINITY, d));
            for &i in &index[s..e] {
                for (f, &v) in x.row(i as usize).iter().enumerate() {
                    bounds[base + f] = bounds[base + f].min(v);
                    bounds[base + d + f] = bounds[base + d + f].max(v);
                }
            }
            if e - s <= LEAF || depth + 1 >= MAX_DEPTH {
                continue;
            }
            let mut dim = 0;
            let mut spread = -1.0;
            for f in 0..d {
                let w = bounds[base + d + f] - bounds[base + f];
                if w > spread {
                    spread = w;
                    dim = f;
                }
            }
            if spread <= 0.0 {
                continue; // all points equal
            }
            let mid = s + (e - s) / 2;
            index[s..e].select_nth_unstable_by(mid - s, |&a, &b| {
                x[(a as usize, dim)]
                    .total_cmp(&x[(b as usize, dim)])
                    .then(a.cmp(&b))
            });
            let (l, r) = (nodes.len(), nodes.len() + 1);
            nodes[at].left = l as u32;
            nodes[at].right = r as u32;
            nodes.push(KdNode {
                start: s as u32,
                end: mid as u32,
                left: NONE,
                right: NONE,
            });
            nodes.push(KdNode {
                start: mid as u32,
                end: e as u32,
                left: NONE,
                right: NONE,
            });
            // Nodes are numbered in creation order and boxes must follow
            // the same order, so children are built breadth-first.
            queue.push_back((l, depth + 1));
            queue.push_back((r, depth + 1));
        }
        let mut data = try_vec(n * d, 0.0)?;
        for (k, &i) in index.iter().enumerate() {
            data[k * d..(k + 1) * d].copy_from_slice(x.row(i as usize));
        }
        Ok(Self {
            d,
            data,
            index,
            nodes,
            bounds,
            metric,
        })
    }

    #[inline]
    fn point(&self, k: usize) -> &[f64] {
        &self.data[k * self.d..(k + 1) * self.d]
    }

    #[inline]
    fn box_dist(&self, node: usize, q: &[f64]) -> f64 {
        let b = &self.bounds[node * 2 * self.d..(node + 1) * 2 * self.d];
        let (lo, hi) = b.split_at(self.d);
        self.metric.reduced_to_box(q, lo, hi)
    }

    /// The `k = best.len()` nearest points to `q`, excluding original row
    /// `skip`, as `(reduced distance, row)` pairs in increasing order (ties
    /// by row). Returns how many were found (fewer than `k` only when the
    /// tree holds fewer points). Never allocates.
    pub fn nearest(&self, q: &[f64], skip: Option<u32>, best: &mut [(f64, usize)]) -> usize {
        let k = best.len();
        if k == 0 {
            return 0;
        }
        let mut found = 0;
        let mut stack = [(0u32, 0.0f64); 2 * MAX_DEPTH];
        let mut top = 1;
        stack[0] = (0, self.box_dist(0, q));
        while top > 0 {
            top -= 1;
            let (at, bound) = stack[top];
            if found == k && bound > best[k - 1].0 {
                continue;
            }
            let node = self.nodes[at as usize];
            if node.left == NONE {
                for p in node.start as usize..node.end as usize {
                    let row = self.index[p];
                    if Some(row) == skip {
                        continue;
                    }
                    let dist = self.metric.reduced(q, self.point(p));
                    if found < k {
                        insert(&mut best[..=found], (dist, row as usize));
                        found += 1;
                    } else if (dist, row as usize) < best[k - 1] {
                        insert(best, (dist, row as usize));
                    }
                }
                continue;
            }
            let (l, r) = (node.left as usize, node.right as usize);
            let (dl, dr) = (self.box_dist(l, q), self.box_dist(r, q));
            // Push the farther child first so the nearer is searched next.
            let (near, dn, far, df) = if dl <= dr {
                (l, dl, r, dr)
            } else {
                (r, dr, l, dl)
            };
            if top + 2 <= stack.len() {
                stack[top] = (far as u32, df);
                stack[top + 1] = (near as u32, dn);
                top += 2;
            }
        }
        found
    }

    /// Calls `f(row, reduced distance)` for every point within reduced
    /// distance `radius` of `q` (inclusive). Never allocates.
    pub fn within(&self, q: &[f64], radius: f64, mut f: impl FnMut(u32, f64)) {
        let mut stack = [0u32; 2 * MAX_DEPTH];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let at = stack[top] as usize;
            if self.box_dist(at, q) > radius {
                continue;
            }
            let node = self.nodes[at];
            if node.left == NONE {
                for p in node.start as usize..node.end as usize {
                    let dist = self.metric.reduced(q, self.point(p));
                    if dist <= radius {
                        f(self.index[p], dist);
                    }
                }
            } else if top + 2 <= stack.len() {
                stack[top] = node.right;
                stack[top + 1] = node.left;
                top += 2;
            }
        }
    }
}

/// Inserts `v` into the sorted slice `s`, dropping its last element.
#[inline]
fn insert(s: &mut [(f64, usize)], v: (f64, usize)) {
    let mut j = s.len() - 1;
    while j > 0 && v < s[j - 1] {
        s[j] = s[j - 1];
        j -= 1;
    }
    s[j] = v;
}

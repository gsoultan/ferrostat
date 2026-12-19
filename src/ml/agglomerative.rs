//! Agglomerative (hierarchical) clustering.

use super::knn::Distance;
use super::{check_train, par, try_vec};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;

/// How the distance between two clusters is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Linkage {
    /// Ward's minimum variance: merge the pair that least increases the
    /// total within-cluster sum of squares (Euclidean only; the default).
    #[default]
    Ward,
    /// The largest distance between members.
    Complete,
    /// The mean distance between members (UPGMA).
    Average,
    /// The smallest distance between members.
    Single,
}

/// One merge of the hierarchy, in SciPy's `linkage` format.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Merge {
    /// The merged clusters: rows are `0..n`, the cluster made by merge `i`
    /// is `n + i`. `a < b`.
    pub a: usize,
    /// See [`a`](Self::a).
    pub b: usize,
    /// The linkage distance (for Ward, SciPy's
    /// `√(2·|A||B|/(|A|+|B|))·‖c_A − c_B‖`).
    pub distance: f64,
    /// Rows in the new cluster.
    pub size: usize,
}

/// Agglomerative clustering, like scikit-learn's
/// `AgglomerativeClustering` and SciPy's `linkage`: every row starts as its
/// own cluster and the two closest clusters merge until `n_clusters` remain.
///
/// Ward and single linkage need only `O(n·d)` memory: Ward runs the
/// nearest-neighbour chain on cluster centroids, single linkage builds a
/// minimum spanning tree with Prim's algorithm. Complete and average
/// linkage keep the `n(n−1)/2` pairwise distances. All take `O(n²·d)` time,
/// spread over all cores, so they suit up to tens of thousands of rows.
///
/// The full hierarchy is in [`FittedAgglomerative::merges`], sorted by
/// distance as SciPy returns it. Cluster labels are numbered in order of
/// each cluster's first row.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{AgglomerativeClustering, Linkage};
///
/// let x = Matrix::from_rows(&[vec![0.0], vec![0.1], vec![5.0], vec![5.2], vec![9.0]]).unwrap();
/// let m = AgglomerativeClustering::new(3).linkage(Linkage::Average).fit(&x).unwrap();
/// assert_eq!(m.labels(), [0, 0, 1, 1, 2]);
/// assert_eq!(m.merges().len(), 4);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgglomerativeClustering {
    n_clusters: usize,
    linkage: Linkage,
    metric: Distance,
}

impl AgglomerativeClustering {
    /// `n_clusters` clusters by Ward linkage.
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            linkage: Linkage::Ward,
            metric: Distance::Euclidean,
        }
    }

    /// The linkage criterion.
    pub fn linkage(mut self, l: Linkage) -> Self {
        self.linkage = l;
        self
    }

    /// The distance between rows (Ward requires Euclidean).
    pub fn metric(mut self, m: Distance) -> Self {
        self.metric = m;
        self
    }

    /// Clusters the rows of `x`.
    pub fn fit(&self, x: &Matrix) -> Result<FittedAgglomerative> {
        self.metric.check()?;
        check_train(x)?;
        let n = x.rows();
        if self.n_clusters == 0 || self.n_clusters > n {
            return Err(StatError::InvalidParameter(
                "n_clusters must be between 1 and the row count",
            ));
        }
        if n >= u32::MAX as usize {
            return Err(StatError::InvalidParameter("at most 2^32 - 2 rows"));
        }
        if self.linkage == Linkage::Ward && self.metric != Distance::Euclidean {
            return Err(StatError::InvalidParameter(
                "Ward linkage needs the Euclidean distance",
            ));
        }
        // Merges as (row in A, row in B, distance), in any order.
        let raw = match self.linkage {
            Linkage::Ward => ward(x)?,
            Linkage::Single => single(x, self.metric)?,
            Linkage::Complete | Linkage::Average => matrix_chain(x, self.metric, self.linkage)?,
        };
        build(n, raw, self.n_clusters)
    }
}

/// A fitted [`AgglomerativeClustering`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedAgglomerative {
    labels: Vec<usize>,
    merges: Vec<Merge>,
    n_clusters: usize,
}

impl FittedAgglomerative {
    /// Each row's cluster, `0..n_clusters`.
    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    /// The `n − 1` merges, by increasing distance (SciPy's linkage matrix).
    pub fn merges(&self) -> &[Merge] {
        &self.merges
    }

    /// The number of clusters.
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }
}

/// Sorts the merges by distance, renumbers them SciPy's way, and cuts the
/// tree into `k` clusters.
fn build(n: usize, mut raw: Vec<(u32, u32, f64)>, k: usize) -> Result<FittedAgglomerative> {
    // Stable: equal distances keep the order they were found in.
    raw.sort_by(|a, b| a.2.total_cmp(&b.2));
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut id: Vec<usize> = (0..n).collect();
    let mut size = try_vec(n, 1usize)?;
    let mut merges = Vec::with_capacity(raw.len());
    let mut labels = try_vec(n, 0usize)?;
    let cut = n - k;
    for (step, &(p, q, dist)) in raw.iter().enumerate() {
        if step == cut {
            assign_labels(&mut parent, &mut labels)?;
        }
        let (rp, rq) = (find(&mut parent, p), find(&mut parent, q));
        let (a, b) = (id[rp as usize], id[rq as usize]);
        let s = size[rp as usize] + size[rq as usize];
        parent[rq as usize] = rp;
        size[rp as usize] = s;
        id[rp as usize] = n + step;
        merges.push(Merge {
            a: a.min(b),
            b: a.max(b),
            distance: dist,
            size: s,
        });
    }
    if cut == raw.len() {
        assign_labels(&mut parent, &mut labels)?;
    }
    Ok(FittedAgglomerative {
        labels,
        merges,
        n_clusters: k,
    })
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let g = parent[parent[i as usize] as usize];
        parent[i as usize] = g;
        i = g;
    }
    i
}

/// Labels each row by its current set, numbering sets by first row.
fn assign_labels(parent: &mut [u32], labels: &mut [usize]) -> Result<()> {
    let n = labels.len();
    let mut next = 0;
    let mut root_label = try_vec(n, usize::MAX)?;
    for i in 0..n {
        let r = find(parent, i as u32) as usize;
        if root_label[r] == usize::MAX {
            root_label[r] = next;
            next += 1;
        }
        labels[i] = root_label[r];
    }
    Ok(())
}

/// The nearest active slot to `a` under `cost(a, c)`, preferring `prev` and
/// then the lower slot on ties (what the nearest-neighbour chain needs).
fn nearest(
    active: &[u32],
    a: u32,
    prev: Option<u32>,
    cost: &(dyn Fn(u32) -> f64 + Sync),
) -> Result<(u32, f64)> {
    let m = active.len();
    let count = par::block_count(m, 4);
    let mut states = try_vec(count, (f64::INFINITY, u32::MAX))?;
    let better = |v: f64, c: u32, best: (f64, u32)| -> bool {
        if v != best.0 {
            return v < best.0;
        }
        let rank = |s: u32| (u8::from(Some(s) != prev), s);
        best.1 == u32::MAX || rank(c) < rank(best.1)
    };
    par::blocks(&mut states, m, 64, |range, best| {
        for &c in &active[range] {
            if c == a {
                continue;
            }
            let v = cost(c);
            if better(v, c, *best) {
                *best = (v, c);
            }
        }
    });
    let mut best = (f64::INFINITY, u32::MAX);
    for &(v, c) in &states {
        if c != u32::MAX && better(v, c, best) {
            best = (v, c);
        }
    }
    if best.1 == u32::MAX {
        return Err(StatError::InvalidParameter("no cluster to merge"));
    }
    Ok((best.1, best.0))
}

/// Ward linkage on centroids.
fn ward(x: &Matrix) -> Result<Vec<(u32, u32, f64)>> {
    let (n, d) = x.shape();
    let mut cent = x.as_slice().to_vec();
    let mut size = try_vec(n, 1.0f64)?;
    let mut out = Vec::with_capacity(n.saturating_sub(1));
    let mut active: Vec<u32> = (0..n as u32).collect();
    let mut pos: Vec<usize> = (0..n).collect();
    let mut stack: Vec<u32> = Vec::new();
    while active.len() > 1 {
        if stack.is_empty() {
            stack.push(active[0]);
        }
        loop {
            let a = stack[stack.len() - 1];
            let prev = if stack.len() >= 2 {
                Some(stack[stack.len() - 2])
            } else {
                None
            };
            let (c_ref, s_ref) = (&cent, &size);
            let ca = &c_ref[a as usize * d..(a as usize + 1) * d];
            let na = s_ref[a as usize];
            let cost = |c: u32| {
                let nc = s_ref[c as usize];
                let cc = &c_ref[c as usize * d..(c as usize + 1) * d];
                na * nc / (na + nc) * super::sq_dist(ca, cc)
            };
            let (b, v) = nearest(&active, a, prev, &cost)?;
            if Some(b) == prev {
                stack.pop();
                stack.pop();
                let (keep, gone) = (a.min(b) as usize, a.max(b) as usize);
                out.push((keep as u32, gone as u32, (2.0 * v).sqrt()));
                let (nk, ng) = (size[keep], size[gone]);
                for j in 0..d {
                    cent[keep * d + j] =
                        (nk * cent[keep * d + j] + ng * cent[gone * d + j]) / (nk + ng);
                }
                size[keep] = nk + ng;
                let at = pos[gone];
                active.swap_remove(at);
                if at < active.len() {
                    pos[active[at] as usize] = at;
                }
                break;
            }
            stack.push(b);
        }
    }
    Ok(out)
}

/// Complete or average linkage on the condensed distance matrix, updated
/// by the Lance–Williams formulas.
fn matrix_chain(x: &Matrix, metric: Distance, linkage: Linkage) -> Result<Vec<(u32, u32, f64)>> {
    let n = x.rows();
    let len = n
        .checked_mul(n.saturating_sub(1))
        .map(|v| v / 2)
        .ok_or(StatError::InvalidParameter("allocation too large"))?;
    let mut dist = try_vec(len, 0.0)?;
    // Row i holds d(i, j) for j > i.
    let at = |i: usize, j: usize| -> usize {
        let (i, j) = if i < j { (i, j) } else { (j, i) };
        i * n - i * (i + 1) / 2 + (j - i - 1)
    };
    {
        // Fill row by row in parallel: rows have different lengths, so
        // split the condensed buffer at row boundaries.
        let mut rest: &mut [f64] = &mut dist;
        let mut rows: Vec<(usize, &mut [f64])> = Vec::with_capacity(n);
        for i in 0..n {
            let (head, tail) = rest.split_at_mut(n - i - 1);
            rows.push((i, head));
            rest = tail;
        }
        use looma::prelude::*;
        rows.par_iter_mut().for_each(|(i, row)| {
            let a = x.row(*i);
            for (k, v) in row.iter_mut().enumerate() {
                *v = metric.finish(metric.reduced(a, x.row(*i + 1 + k)));
            }
        });
    }
    let mut size = try_vec(n, 1.0f64)?;
    let mut active: Vec<u32> = (0..n as u32).collect();
    let mut pos: Vec<usize> = (0..n).collect();
    let mut stack: Vec<u32> = Vec::new();
    let mut out = Vec::with_capacity(n.saturating_sub(1));
    while active.len() > 1 {
        if stack.is_empty() {
            stack.push(active[0]);
        }
        loop {
            let a = stack[stack.len() - 1];
            let prev = if stack.len() >= 2 {
                Some(stack[stack.len() - 2])
            } else {
                None
            };
            let dref = &dist;
            let (b, v) = nearest(&active, a, prev, &|c| dref[at(a as usize, c as usize)])?;
            if Some(b) == prev {
                stack.pop();
                stack.pop();
                let (keep, gone) = (a.min(b) as usize, a.max(b) as usize);
                out.push((keep as u32, gone as u32, v));
                let (nk, ng) = (size[keep], size[gone]);
                for &c in &active {
                    let c = c as usize;
                    if c == keep || c == gone {
                        continue;
                    }
                    let (dk, dg) = (dist[at(keep, c)], dist[at(gone, c)]);
                    dist[at(keep, c)] = match linkage {
                        Linkage::Complete => dk.max(dg),
                        _ => (nk * dk + ng * dg) / (nk + ng),
                    };
                }
                size[keep] = nk + ng;
                let p = pos[gone];
                active.swap_remove(p);
                if p < active.len() {
                    pos[active[p] as usize] = p;
                }
                break;
            }
            stack.push(b);
        }
    }
    Ok(out)
}

/// Single linkage: Prim's minimum spanning tree, `O(n)` memory.
fn single(x: &Matrix, metric: Distance) -> Result<Vec<(u32, u32, f64)>> {
    let n = x.rows();
    let mut best = try_vec(n, (f64::INFINITY, 0u32))?;
    let mut done = try_vec(n, false)?;
    let mut out = Vec::with_capacity(n.saturating_sub(1));
    let mut cur = 0usize;
    done[0] = true;
    for _ in 1..n {
        let (row, done_ref) = (x.row(cur), &done);
        par::rows(&mut best, 1, x.cols() * 2, |first, block| {
            for (j, b) in block.iter_mut().enumerate() {
                let i = first + j;
                if done_ref[i] {
                    continue;
                }
                let v = metric.reduced(row, x.row(i));
                if v < b.0 {
                    *b = (v, cur as u32);
                }
            }
        });
        let mut next = usize::MAX;
        for i in 0..n {
            if !done[i] && (next == usize::MAX || best[i].0 < best[next].0) {
                next = i;
            }
        }
        if next == usize::MAX {
            break;
        }
        done[next] = true;
        out.push((best[next].1, next as u32, metric.finish(best[next].0)));
        cur = next;
    }
    Ok(out)
}

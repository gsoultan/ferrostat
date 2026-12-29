//! Random survival forests.

use super::{check, concordance_index, event_times, order_by_time};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{check_len, check_out, check_predict, check_train, par, try_vec, Predict};
use crate::random::Rng;
use crate::watch::Steps;

/// A random survival forest (Ishwaran, Kogalur, Blackstone and Lauer
/// 2008, as randomForestSRC grows it): each tree splits a bootstrap
/// sample by the largest log-rank statistic among `n_splits` random cut
/// points of `max_features` random columns, down to leaves of at least
/// `min_leaf` rows, and each leaf keeps the Nelson–Aalen cumulative hazard
/// of its rows. The forest averages the trees' hazards.
///
/// The risk of a row ([`Predict`]) is its *mortality*: its ensemble
/// cumulative hazard summed over every event time, the expected number of
/// events among rows like it. The out-of-bag concordance is computed
/// with the fit.
///
/// Trees grow in parallel, each from its own random stream, so the forest
/// does not depend on the number of threads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomSurvivalForest {
    n_trees: usize,
    min_leaf: usize,
    max_depth: usize,
    max_features: usize,
    n_splits: usize,
}

impl RandomSurvivalForest {
    /// `n_trees` trees (mimir's default is 300), leaves of at least 15
    /// rows, no depth limit, `√d` columns and 10 random cut points per
    /// split.
    pub fn new(n_trees: usize) -> Self {
        Self {
            n_trees,
            min_leaf: 15,
            max_depth: 0,
            max_features: 0,
            n_splits: 10,
        }
    }

    /// The fewest rows a leaf keeps.
    pub fn min_leaf(mut self, n: usize) -> Self {
        self.min_leaf = n;
        self
    }

    /// The deepest a tree grows (0 for no limit).
    pub fn max_depth(mut self, n: usize) -> Self {
        self.max_depth = n;
        self
    }

    /// Columns tried per split (0 for `√d`).
    pub fn max_features(mut self, n: usize) -> Self {
        self.max_features = n;
        self
    }

    /// Random cut points tried per column.
    pub fn n_splits(mut self, n: usize) -> Self {
        self.n_splits = n;
        self
    }

    /// Grows the forest on rows `x`, times `time` and events `event`.
    pub fn fit(
        &self,
        x: &Matrix,
        time: &[f64],
        event: &[bool],
        rng: &mut Rng,
    ) -> Result<FittedRandomSurvivalForest> {
        if self.n_trees == 0 || self.min_leaf == 0 || self.n_splits == 0 {
            return Err(StatError::InvalidParameter(
                "n_trees, min_leaf and n_splits must be >= 1",
            ));
        }
        check_train(x)?;
        check(time, event)?;
        check_len(x.rows(), time.len())?;
        let (n, d) = x.shape();
        let mtry = if self.max_features == 0 {
            ((d as f64).sqrt() as usize).max(1)
        } else {
            self.max_features.min(d)
        };
        let order = order_by_time(time)?;
        let times = event_times(time, event, &order);
        let k = times.len();
        let mut time_idx = try_vec(n, 0u32)?;
        for (ti, &t) in time_idx.iter_mut().zip(time) {
            *ti = times.partition_point(|&s| s < t) as u32;
        }
        let key = rng.next_u64();
        let ctx = Ctx {
            x,
            time,
            event,
            time_idx: &time_idx,
            order: &order,
            k,
            mtry,
            cfg: *self,
        };
        let mut slots: Vec<Option<Result<STree>>> = Vec::new();
        slots
            .try_reserve_exact(self.n_trees)
            .map_err(|_| StatError::InvalidParameter("out of memory"))?;
        slots.resize_with(self.n_trees, || None);
        let steps = Steps::new(self.n_trees);
        par::rows(
            &mut slots,
            1,
            n.saturating_mul(mtry * self.n_splits * 8),
            |first, block| {
                for (j, slot) in block.iter_mut().enumerate() {
                    let rng = Rng::stream(key, (first + j) as u64);
                    let tree = steps.check().and_then(|()| ctx.grow(rng));
                    let on = steps.add(usize::from(tree.is_ok()));
                    *slot = Some(on.and(tree));
                }
            },
        );
        let mut trees = Vec::with_capacity(self.n_trees);
        for s in slots {
            match s {
                Some(Ok(t)) => trees.push(t),
                Some(Err(e)) => return Err(e),
                None => return Err(StatError::InvalidParameter("tree not grown")),
            }
        }
        let mut forest = FittedRandomSurvivalForest {
            trees,
            times,
            n_features: d,
            oob: 0.5,
        };
        forest.oob = forest.compute_oob(x, time, event, key)?;
        Ok(forest)
    }
}

/// What every tree of one fit shares.
struct Ctx<'a> {
    x: &'a Matrix,
    time: &'a [f64],
    event: &'a [bool],
    time_idx: &'a [u32],
    order: &'a [u32],
    k: usize,
    mtry: usize,
    cfg: RandomSurvivalForest,
}

/// The bootstrap counts of a tree's stream: its first `n` draws.
fn bag(rng: &mut Rng, counts: &mut [u32]) -> Result<()> {
    counts.iter_mut().for_each(|c| *c = 0);
    let n = counts.len() as u64;
    for _ in 0..counts.len() {
        counts[rng.below(n)? as usize] += 1;
    }
    Ok(())
}

/// A split node, or a leaf when `feature == LEAF` (then `left` is the
/// leaf's index).
#[derive(Debug, Clone, Copy, PartialEq)]
struct SNode {
    feature: u32,
    threshold: f64,
    left: u32,
    right: u32,
}

const LEAF: u32 = u32::MAX;

/// One survival tree: nodes, and per leaf its Nelson–Aalen increments
/// `haz` at event-time indexes `at` (`start[l]..start[l + 1]`) and its
/// mortality.
#[derive(Debug, Clone, PartialEq)]
struct STree {
    nodes: Vec<SNode>,
    start: Vec<u32>,
    at: Vec<u32>,
    haz: Vec<f64>,
    mortality: Vec<f64>,
}

impl STree {
    #[inline]
    fn leaf(&self, row: &[f64]) -> usize {
        let mut i = 0;
        loop {
            let nd = &self.nodes[i];
            if nd.feature == LEAF {
                return nd.left as usize;
            }
            i = if row[nd.feature as usize] <= nd.threshold {
                nd.left as usize
            } else {
                nd.right as usize
            };
        }
    }
}

impl Ctx<'_> {
    fn grow(&self, mut rng: Rng) -> Result<STree> {
        let n = self.x.rows();
        let d = self.x.cols();
        let mut counts = try_vec(n, 0u32)?;
        bag(&mut rng, &mut counts)?;
        // The sample in time order, a row once per draw.
        let mut rows: Vec<u32> = Vec::with_capacity(n);
        for &i in self.order {
            for _ in 0..counts[i as usize] {
                rows.push(i);
            }
        }
        drop(counts);
        let mut scratch = try_vec(rows.len(), 0u32)?;
        let mut features: Vec<u32> = (0..d as u32).collect();
        let mut buf = NodeBuf {
            vals: try_vec(rows.len(), 0.0)?,
            event: try_vec(rows.len(), false)?,
            groups: Vec::with_capacity(rows.len() + 1),
        };
        let mut tree = STree {
            nodes: Vec::new(),
            start: vec![0],
            at: Vec::new(),
            haz: Vec::new(),
            mortality: Vec::new(),
        };
        // (node, range, depth); children are pushed after their parent is
        // written, so node indexes are fixed by the stream alone.
        tree.nodes.push(SNode {
            feature: LEAF,
            threshold: 0.0,
            left: 0,
            right: 0,
        });
        let mut stack = vec![(0usize, 0usize, rows.len(), 0usize)];
        while let Some((node, lo, hi, depth)) = stack.pop() {
            let part = &rows[lo..hi];
            match self.best(part, depth, &mut features, &mut rng, &mut buf)? {
                Some((f, thr)) => {
                    // Stable partition keeps both sides in time order.
                    let mut l = 0;
                    for &i in part {
                        if self.x[(i as usize, f)] <= thr {
                            scratch[lo + l] = i;
                            l += 1;
                        }
                    }
                    let mut rr = 0;
                    for &i in part {
                        if self.x[(i as usize, f)] > thr {
                            scratch[lo + l + rr] = i;
                            rr += 1;
                        }
                    }
                    rows[lo..hi].copy_from_slice(&scratch[lo..hi]);
                    let left = tree.nodes.len();
                    tree.nodes.push(SNode {
                        feature: LEAF,
                        threshold: 0.0,
                        left: 0,
                        right: 0,
                    });
                    tree.nodes.push(SNode {
                        feature: LEAF,
                        threshold: 0.0,
                        left: 0,
                        right: 0,
                    });
                    tree.nodes[node] = SNode {
                        feature: f as u32,
                        threshold: thr,
                        left: left as u32,
                        right: (left + 1) as u32,
                    };
                    stack.push((left + 1, lo + l, hi, depth + 1));
                    stack.push((left, lo, lo + l, depth + 1));
                }
                None => {
                    let leaf = tree.mortality.len();
                    self.leaf(part, &mut tree);
                    tree.nodes[node].left = leaf as u32;
                }
            }
        }
        Ok(tree)
    }

    /// The best split of `rows` (in time order), if any.
    fn best(
        &self,
        rows: &[u32],
        depth: usize,
        features: &mut [u32],
        rng: &mut Rng,
        buf: &mut NodeBuf,
    ) -> Result<Option<(usize, f64)>> {
        let cfg = &self.cfg;
        let m = rows.len();
        if m < 2 * cfg.min_leaf
            || (cfg.max_depth > 0 && depth >= cfg.max_depth)
            || features.is_empty()
            || !rows.iter().any(|&i| self.event[i as usize])
        {
            return Ok(None);
        }
        // The node's events and tied-time groups, contiguous.
        buf.groups.clear();
        for (k, &i) in rows.iter().enumerate() {
            let i = i as usize;
            buf.event[k] = self.event[i];
            if k == 0 || self.time[i] != self.time[rows[k - 1] as usize] {
                buf.groups.push(k as u32);
            }
        }
        buf.groups.push(m as u32);
        let mut best_stat = 0.0;
        let mut best = None;
        let d = features.len();
        for s in 0..self.mtry {
            // Partial Fisher–Yates: a fresh column each time.
            let j = s + rng.below((d - s) as u64)? as usize;
            features.swap(s, j);
            let f = features[s] as usize;
            let vals = &mut buf.vals[..m];
            let mut hi = f64::NEG_INFINITY;
            for (v, &i) in vals.iter_mut().zip(rows) {
                *v = self.x[(i as usize, f)];
                hi = hi.max(*v);
            }
            for _ in 0..cfg.n_splits {
                let thr = vals[rng.below(m as u64)? as usize];
                if thr == hi {
                    continue;
                }
                let (stat, n_left) = log_rank(vals, &buf.event[..m], &buf.groups, thr);
                if n_left < cfg.min_leaf || m - n_left < cfg.min_leaf {
                    continue;
                }
                if stat > best_stat {
                    best_stat = stat;
                    best = Some((f, thr));
                }
            }
        }
        Ok(best)
    }

    /// Appends the Nelson–Aalen hazard of `rows` (in time order) as a leaf.
    fn leaf(&self, rows: &[u32], tree: &mut STree) {
        let first = tree.at.len();
        let mut y = rows.len() as f64;
        let mut k = 0;
        while k < rows.len() {
            let t = self.time[rows[k] as usize];
            let (mut dd, mut hi) = (0.0, k);
            while hi < rows.len() && self.time[rows[hi] as usize] == t {
                if self.event[rows[hi] as usize] {
                    dd += 1.0;
                }
                hi += 1;
            }
            if dd > 0.0 {
                tree.at.push(self.time_idx[rows[k] as usize]);
                tree.haz.push(dd / y);
            }
            y -= (hi - k) as f64;
            k = hi;
        }
        let (at, haz) = (&tree.at[first..], &tree.haz[first..]);
        let mut cum = 0.0;
        let mut mortality = 0.0;
        for (j, (&a, &h)) in at.iter().zip(haz).enumerate() {
            cum += h;
            let next = at.get(j + 1).map_or(self.k, |&v| v as usize);
            mortality += cum * (next - a as usize) as f64;
        }
        tree.mortality.push(mortality);
        tree.start.push(tree.at.len() as u32);
    }
}

/// Per-tree buffers of the split search.
struct NodeBuf {
    vals: Vec<f64>,
    event: Vec<bool>,
    groups: Vec<u32>,
}

/// The log-rank statistic of a node's rows (in time order, tied-time
/// groups starting at `groups`) split at `vals <= thr`, and the rows on
/// the left.
fn log_rank(vals: &[f64], event: &[bool], groups: &[u32], thr: f64) -> (f64, usize) {
    let (mut y, mut yl) = (0usize, 0usize);
    let (mut num, mut var) = (0.0f64, 0.0f64);
    for g in groups.windows(2).rev() {
        let (a, b) = (g[0] as usize, g[1] as usize);
        let (mut dd, mut dl) = (0usize, 0usize);
        for (&v, &e) in vals[a..b].iter().zip(&event[a..b]) {
            let left = usize::from(v <= thr);
            yl += left;
            dd += usize::from(e);
            dl += left & usize::from(e);
        }
        y += b - a;
        if dd > 0 {
            let (yf, ylf, ddf) = (y as f64, yl as f64, dd as f64);
            num += dl as f64 - ddf * ylf / yf;
            if y > 1 {
                var += ddf * (ylf / yf) * (1.0 - ylf / yf) * (yf - ddf) / (yf - 1.0);
            }
        }
    }
    if var <= 0.0 {
        return (0.0, yl);
    }
    (num.abs() / var.sqrt(), yl)
}

/// A fitted [`RandomSurvivalForest`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedRandomSurvivalForest {
    trees: Vec<STree>,
    times: Vec<f64>,
    n_features: usize,
    oob: f64,
}

impl FittedRandomSurvivalForest {
    /// The distinct event times the curves are given at.
    pub fn event_times(&self) -> &[f64] {
        &self.times
    }

    /// The out-of-bag concordance: Harrell's C of each row's mortality from
    /// the trees that did not see it.
    pub fn oob_concordance(&self) -> f64 {
        self.oob
    }

    /// The number of trees.
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    #[inline]
    fn mortality(&self, row: &[f64]) -> f64 {
        let s: f64 = self.trees.iter().map(|t| t.mortality[t.leaf(row)]).sum();
        s / self.trees.len() as f64
    }

    /// The ensemble cumulative hazard of each row at each event time into
    /// `out` (`rows × event_times`).
    pub fn cumulative_hazard_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.n_features)?;
        check_out(out, x.rows(), self.times.len())?;
        let k = self.times.len();
        let scale = 1.0 / self.trees.len() as f64;
        par::rows(
            out.as_mut_slice(),
            k,
            k + 16 * self.trees.len(),
            |first, block| {
                for (j, o) in block.chunks_exact_mut(k.max(1)).enumerate() {
                    let row = x.row(first + j);
                    o.iter_mut().for_each(|v| *v = 0.0);
                    for t in &self.trees {
                        let l = t.leaf(row);
                        let (a, b) = (t.start[l] as usize, t.start[l + 1] as usize);
                        for (&at, &h) in t.at[a..b].iter().zip(&t.haz[a..b]) {
                            o[at as usize] += h;
                        }
                    }
                    let mut s = 0.0;
                    for v in o.iter_mut() {
                        s += *v;
                        *v = s * scale;
                    }
                }
            },
        );
        Ok(())
    }

    /// The survival curve `exp(−H(t))` of each row at each event time into
    /// `out` (`rows × event_times`).
    pub fn survival_function_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        self.cumulative_hazard_into(x, out)?;
        out.as_mut_slice().iter_mut().for_each(|v| *v = (-*v).exp());
        Ok(())
    }

    /// Out-of-bag concordance, regenerating each tree's bootstrap from its
    /// stream.
    fn compute_oob(&self, x: &Matrix, time: &[f64], event: &[bool], key: u64) -> Result<f64> {
        let n = x.rows();
        let mut counts = try_vec(n, 0u32)?;
        let mut acc = try_vec(2 * n, 0.0)?;
        for (t, tree) in self.trees.iter().enumerate() {
            bag(&mut Rng::stream(key, t as u64), &mut counts)?;
            let counts = &counts;
            par::rows(&mut acc, 2, 16, |first, block| {
                for (j, a) in block.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let i = first + j;
                    if counts[i] == 0 {
                        a[0] += tree.mortality[tree.leaf(x.row(i))];
                        a[1] += 1.0;
                    }
                }
            });
        }
        let (mut tm, mut ev, mut rk) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            if acc[2 * i + 1] > 0.0 {
                tm.push(time[i]);
                ev.push(event[i]);
                rk.push(acc[2 * i] / acc[2 * i + 1]);
            }
        }
        if !ev.iter().any(|&e| e) {
            return Ok(0.5);
        }
        concordance_index(&tm, &ev, &rk)
    }
}

impl Predict for FittedRandomSurvivalForest {
    type Output = f64;

    /// The mortality of each row: higher means an earlier event.
    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.n_features)?;
        check_len(x.rows(), out.len())?;
        par::rows(out, 1, 16 * self.trees.len(), |first, block| {
            for (j, o) in block.iter_mut().enumerate() {
                *o = self.mortality(x.row(first + j));
            }
        });
        Ok(())
    }
}

//! k-nearest-neighbour classification and regression .

use super::kdtree::KdTree;
use super::{
    argmax, check_finite, check_len, check_out, check_predict, check_train, classes_of, par,
    with_scratch, Predict, PredictProba,
};
use crate::engine::wide;
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::saved::{self, Builder, Describe, Restore, Scaling, Tables, DAMAGED, OTHER, V};
use crate::model::Model;
use mim::{DType, Opcode};
use std::sync::atomic::{AtomicBool, Ordering};

/// How the distance between two rows is measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Distance {
    /// `√Σ (aᵢ − bᵢ)²` (the default).
    Euclidean,
    /// `Σ |aᵢ − bᵢ|`.
    Manhattan,
    /// `max |aᵢ − bᵢ|`.
    Chebyshev,
    /// `(Σ |aᵢ − bᵢ|ᵖ)^(1/p)` for `p ≥ 1`.
    Minkowski(f64),
}

impl Distance {
    /// A monotone stand-in for the distance (the Euclidean distance
    /// squared, the Minkowski sum before the root), cheaper to compute and
    /// ordering neighbours the same way.
    #[inline]
    pub(crate) fn reduced(self, a: &[f64], b: &[f64]) -> f64 {
        match self {
            Distance::Euclidean => super::sq_dist(a, b),
            Distance::Manhattan => a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum(),
            Distance::Chebyshev => a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs())),
            Distance::Minkowski(p) => a.iter().zip(b).map(|(x, y)| (x - y).abs().powf(p)).sum(),
        }
    }

    #[inline]
    pub(crate) fn finish(self, reduced: f64) -> f64 {
        match self {
            Distance::Euclidean => reduced.sqrt(),
            Distance::Minkowski(p) => reduced.powf(1.0 / p),
            Distance::Manhattan | Distance::Chebyshev => reduced,
        }
    }

    /// The reduced form of a distance: the inverse of [`finish`](Self::finish).
    #[inline]
    pub(crate) fn reduce(self, dist: f64) -> f64 {
        match self {
            Distance::Euclidean => dist * dist,
            Distance::Minkowski(p) => dist.powf(p),
            Distance::Manhattan | Distance::Chebyshev => dist,
        }
    }

    /// The reduced distance from `q` to the nearest point of the box
    /// `[lo, hi]`: a lower bound for every point inside it.
    #[inline]
    pub(crate) fn reduced_to_box(self, q: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
        let gaps = q
            .iter()
            .zip(lo.iter().zip(hi))
            .map(|(&v, (&l, &h))| (l - v).max(v - h).max(0.0));
        match self {
            Distance::Euclidean => gaps.map(|g| g * g).sum(),
            Distance::Manhattan => gaps.sum(),
            Distance::Chebyshev => gaps.fold(0.0, f64::max),
            Distance::Minkowski(p) => gaps.map(|g| g.powf(p)).sum(),
        }
    }

    pub(crate) fn check(self) -> Result<()> {
        match self {
            Distance::Minkowski(p) if !(p >= 1.0 && p.is_finite()) => Err(
                StatError::InvalidParameter("Minkowski p must be finite and >= 1"),
            ),
            _ => Ok(()),
        }
    }
}

/// How the neighbours' answers are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weights {
    /// Every neighbour counts alike (the default).
    Uniform,
    /// A neighbour counts `1 / distance`; neighbours at distance 0 take all
    /// the weight.
    Distance,
}

/// Settings shared by the classifier and the regressor.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Config {
    k: usize,
    distance: Distance,
    weights: Weights,
}

impl Config {
    fn new() -> Self {
        Self {
            k: 5,
            distance: Distance::Euclidean,
            weights: Weights::Uniform,
        }
    }

    fn check(&self, n: usize) -> Result<()> {
        if self.k == 0 {
            return Err(StatError::InvalidParameter("k must be >= 1"));
        }
        if self.k > n {
            return Err(StatError::NotEnoughData {
                needed: self.k,
                got: n,
            });
        }
        self.distance.check()
    }
}

/// Puts row `j` in its place among the first `filled` of the nearest rows
/// found so far, sorted by distance with ties by index, if it belongs there.
/// Rows come in the order of their indices.
#[inline]
fn offer(best: &mut [(f64, usize)], filled: &mut usize, dist: f64, j: usize) {
    let k = best.len();
    if *filled == k {
        if !(dist < best[k - 1].0) {
            return;
        }
    } else {
        *filled += 1;
    }
    let mut pos = *filled - 1;
    while pos > 0 && best[pos - 1].0 > dist {
        best[pos] = best[pos - 1];
        pos -= 1;
    }
    best[pos] = (dist, j);
}

/// Rows whose distances from a query are computed together.
const GROUP: usize = 32;

/// Groups that several queries go through before the next, to stay in cache.
const GROUPS: usize = 16;

/// Queries that go through them together, at most.
const QUERIES: usize = 32;

/// Up to this many columns a k-d tree leaves out most rows.
const TREE_COLS: usize = 8;

/// The training rows in single precision, shifted and scaled into the unit
/// ball, by groups and in each by column. Distances computed from them say
/// which rows cannot be among the nearest; the others are measured exactly.
#[derive(Debug, Clone, PartialEq)]
struct Flat {
    shift: Vec<f64>,
    scale: f64,
    cols: Vec<[f32; GROUP]>,
}

impl Flat {
    fn new(x: &Matrix) -> Result<Self> {
        let (n, d) = x.shape();
        let mut shift = super::try_vec(d, 0.0)?;
        for row in x.as_slice().chunks_exact(d) {
            for (s, v) in shift.iter_mut().zip(row) {
                *s += v / n as f64;
            }
        }
        let far = (x.as_slice().chunks_exact(d))
            .map(|r| super::sq_dist(r, &shift))
            .fold(0.0, f64::max)
            .sqrt();
        let scale = if far > 0.0 { 1.0 / far } else { 1.0 };
        // The places after the last row are never the nearest.
        let mut cols = super::try_vec(n.div_ceil(GROUP) * d, [f32::INFINITY; GROUP])?;
        for (j, row) in x.as_slice().chunks_exact(d).enumerate() {
            for ((c, v), s) in cols[j / GROUP * d..].iter_mut().zip(row).zip(&shift) {
                c[j % GROUP] = ((v - s) * scale) as f32;
            }
        }
        Ok(Self { shift, scale, cols })
    }

    /// Whether distances from a query can be told in single precision, for
    /// which it is written to `to`.
    fn query(&self, q: &[f64], to: &mut [f32]) -> bool {
        let mut size = 0.0;
        for ((t, v), s) in to.iter_mut().zip(q).zip(&self.shift) {
            let v = (v - s) * self.scale;
            size += v * v;
            *t = v as f32;
        }
        size < 1e24 && self.scale.is_finite()
    }
}

/// The least square of a distance in single precision that a row beyond
/// `bound`, a square too, can have: a query of size `size` and a row of at most
/// 1 are each rounded, and so is each sum.
#[inline]
fn limit(bound: f64, size: f64, d: usize) -> f32 {
    let unit = f64::from(f32::EPSILON);
    let far = bound.sqrt() * (1.0 + (d as f64 + 8.0) * unit) + 2.0 * unit * (size + 1.0);
    (far * far * (1.0 + 4.0 * unit)) as f32
}

/// The squares of the distances from `q` to a group's rows, and whether one is
/// at most `limit`.
#[inline(always)]
fn squares(q: &[f32], group: &[[f32; GROUP]], limit: f32) -> ([f32; GROUP], bool) {
    const HALF: usize = GROUP / 2;
    let (mut a, mut b) = ([0.0f32; HALF], [0.0f32; HALF]);
    for (&q, c) in q.iter().zip(group) {
        for i in 0..HALF {
            let off = q - c[i];
            a[i] += off * off;
        }
        for i in 0..HALF {
            let off = q - c[HALF + i];
            b[i] += off * off;
        }
    }
    let mut sums = [0.0f32; GROUP];
    sums[..HALF].copy_from_slice(&a);
    sums[HALF..].copy_from_slice(&b);
    let near = sums.iter().fold(0u32, |n, s| n | u32::from(*s <= limit));
    (sums, near > 0)
}

/// How the nearest rows are found.
#[derive(Debug, Clone, PartialEq)]
enum By {
    /// By comparing with every row.
    Rows,
    Flat(Flat),
    Tree(KdTree),
}

/// The training rows, to find those nearest a query.
#[derive(Debug, Clone, PartialEq)]
struct Search {
    x: Matrix,
    distance: Distance,
    by: By,
    /// What makes queries like the rows of `x`.
    scaling: Option<Scaling>,
}

impl Search {
    fn new(x: &Matrix, distance: Distance) -> Result<Self> {
        let (n, d) = x.shape();
        let by = if n < 4 * GROUP {
            By::Rows
        } else if d <= TREE_COLS && n < u32::MAX as usize {
            By::Tree(KdTree::new(x, distance)?)
        } else if distance == Distance::Euclidean {
            By::Flat(Flat::new(x)?)
        } else {
            By::Rows
        };
        Ok(Self {
            x: x.clone(),
            distance,
            by,
            scaling: None,
        })
    }

    /// Writes the rows nearest each of the queries `from..`, as many as
    /// `best` holds `k` for: distance and index, nearest first.
    fn nearest<'q>(&self, query: impl Fn(usize) -> &'q [f64], k: usize, best: &mut [(f64, usize)]) {
        match &self.by {
            By::Flat(flat) => {
                for (b, best) in best.chunks_mut(k * QUERIES).enumerate() {
                    self.through(flat, |i| query(b * QUERIES + i), k, best);
                }
            }
            By::Tree(tree) => {
                for (i, best) in best.chunks_exact_mut(k).enumerate() {
                    tree.nearest(query(i), None, best);
                }
            }
            By::Rows => {
                for (i, best) in best.chunks_exact_mut(k).enumerate() {
                    self.rows(query(i), best);
                }
            }
        }
        for b in best {
            b.0 = self.distance.finish(b.0);
        }
    }

    fn rows(&self, q: &[f64], best: &mut [(f64, usize)]) {
        let mut filled = 0;
        for j in 0..self.x.rows() {
            let dist = self.distance.reduced(q, self.x.row(j));
            offer(best, &mut filled, dist, j);
        }
    }

    /// For at most [`QUERIES`] queries.
    fn through<'q>(
        &self,
        flat: &Flat,
        query: impl Fn(usize) -> &'q [f64],
        k: usize,
        best: &mut [(f64, usize)],
    ) {
        const COLS: usize = 64;
        let (n, d) = self.x.shape();
        let count = best.len() / k;
        let mut small = [0.0f32; QUERIES * COLS];
        let mut large = Vec::new();
        let qs = if d <= COLS {
            &mut small[..count * d]
        } else {
            large.resize(count * d, 0.0f32);
            &mut large[..]
        };
        let mut sizes = [0.0f64; QUERIES];
        let mut filled = [0usize; QUERIES];
        for (i, (q, best)) in (qs.chunks_exact_mut(d))
            .zip(best.chunks_exact_mut(k))
            .enumerate()
        {
            if flat.query(query(i), q) {
                sizes[i] = q.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
            } else {
                sizes[i] = f64::INFINITY;
                self.rows(query(i), best);
            }
        }
        for (p, part) in flat.cols.chunks(GROUPS * d).enumerate() {
            for (i, (q, best)) in (qs.chunks_exact(d))
                .zip(best.chunks_exact_mut(k))
                .enumerate()
            {
                let size = sizes[i];
                if size == f64::INFINITY {
                    continue;
                }
                let row = query(i);
                let filled = &mut filled[i];
                let square = flat.scale * flat.scale;
                wide(
                    #[inline(always)]
                    || {
                        let mut most = if *filled < k {
                            f32::MAX
                        } else {
                            limit(best[k - 1].0 * square, size, d)
                        };
                        for (g, group) in part.chunks_exact(d).enumerate() {
                            let (sums, near) = squares(q, group, most);
                            if !near {
                                continue;
                            }
                            let from = (p * GROUPS + g) * GROUP;
                            for (j, &s) in (from..n).zip(&sums) {
                                if s <= most {
                                    let dist = super::sq_dist(row, self.x.row(j));
                                    offer(best, filled, dist, j);
                                    if *filled == k {
                                        most = limit(best[k - 1].0 * square, size, d);
                                    }
                                }
                            }
                        }
                    },
                );
            }
        }
    }
}

/// Queries to search for at a time so that `k` rows for each fit
/// [`with_places`]'s stack.
fn at_once(k: usize) -> usize {
    (PLACES / k).clamp(1, QUERIES)
}

const PLACES: usize = 1024;

/// Runs `f` with room for `n` found rows, on the stack if they fit.
fn with_places<R>(n: usize, f: impl FnOnce(&mut [(f64, usize)]) -> R) -> Result<R> {
    if n <= PLACES {
        Ok(f(&mut [(0.0, 0); PLACES][..n]))
    } else {
        Ok(f(&mut super::try_vec(n, (0.0, 0))?))
    }
}

/// Turns a scratch-allocation failure flag into the call's result.
fn alloc_result(failed: AtomicBool) -> Result<()> {
    if failed.into_inner() {
        Err(StatError::InvalidParameter("allocation too large"))
    } else {
        Ok(())
    }
}

/// Weights of the neighbours into `w`; returns their sum.
#[inline]
fn neighbour_weights(best: &[(f64, usize)], weights: Weights, w: &mut [f64]) -> f64 {
    match weights {
        Weights::Uniform => {
            w.iter_mut().for_each(|v| *v = 1.0);
            best.len() as f64
        }
        Weights::Distance => {
            let exact = best.iter().any(|b| b.0 == 0.0);
            let mut sum = 0.0;
            for (v, b) in w.iter_mut().zip(best) {
                *v = if exact {
                    f64::from(u8::from(b.0 == 0.0))
                } else {
                    1.0 / b.0
                };
                sum += *v;
            }
            sum
        }
    }
}

macro_rules! builder {
    ($t:ident $(, $more:ident)?) => {
        impl Default for $t {
            fn default() -> Self {
                Self::new()
            }
        }
        impl $t {
            /// `k = 5`, Euclidean distance, uniform weights.
            pub fn new() -> Self {
                Self {
                    config: Config::new(),
                    $($more: None,)?
                }
            }
            /// The number of neighbours, `≥ 1`.
            pub fn k(mut self, k: usize) -> Self {
                self.config.k = k;
                self
            }
            /// The distance between rows.
            pub fn distance(mut self, d: Distance) -> Self {
                self.config.distance = d;
                self
            }
            /// How neighbours are weighted.
            pub fn weights(mut self, w: Weights) -> Self {
                self.config.weights = w;
                self
            }
        }
    };
}

/// k-nearest-neighbour classifier: the weighted share of each class among
/// the `k` training rows nearest a query.
///
/// Fitting keeps a copy of the training rows. With up to 8 columns a query
/// searches a k-d tree of them; with more it compares with all, in `O(n·d)`
/// time. Prediction allocates nothing for `k` and the
/// class count up to 64.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{KnnClassifier, Predict};
///
/// let x = Matrix::from_rows(&[vec![0.0], vec![0.1], vec![0.2], vec![5.0], vec![5.1], vec![5.2]]).unwrap();
/// let m = KnnClassifier::new().k(3).fit(&x, &[0, 0, 0, 1, 1, 1]).unwrap();
/// assert_eq!(m.predict(&Matrix::from_rows(&[vec![0.3], vec![4.0]]).unwrap()).unwrap(), [0, 1]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnnClassifier {
    config: Config,
    n_classes: Option<usize>,
}
builder!(KnnClassifier, n_classes);

impl KnnClassifier {
    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

    /// Stores the training rows and labels.
    pub fn fit(&self, x: &Matrix, y: &[usize]) -> Result<FittedKnnClassifier> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        self.config.check(x.rows())?;
        let n_classes = classes_of(y, self.n_classes)?;
        Ok(FittedKnnClassifier {
            config: self.config,
            search: Search::new(x, self.config.distance)?,
            y: y.to_vec(),
            n_classes,
        })
    }
}

/// A fitted [`KnnClassifier`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedKnnClassifier {
    config: Config,
    search: Search,
    y: Vec<usize>,
    n_classes: usize,
}

impl FittedKnnClassifier {
    /// The `k` nearest training rows of `query` as `(distance, row index)`,
    /// nearest first, written into `out` (length `k`). Never allocates.
    pub fn kneighbors(&self, query: &[f64], out: &mut [(f64, usize)]) -> Result<()> {
        check_len(self.search.x.cols(), query.len())?;
        check_len(self.config.k, out.len())?;
        check_finite(query)?;
        let scaled = self.search.scaling.as_ref().map(|s| s.row(query));
        let query = scaled.as_deref().unwrap_or(query);
        (self.search).nearest(|_| query, self.config.k, out);
        Ok(())
    }

    fn votes(&self, best: &[(f64, usize)], weights: &mut [f64], out: &mut [f64]) {
        let total = neighbour_weights(best, self.config.weights, weights);
        out.iter_mut().for_each(|v| *v = 0.0);
        for (b, w) in best.iter().zip(weights.iter()) {
            out[self.y[b.1]] += w;
        }
        let inv = 1.0 / total;
        out.iter_mut().for_each(|v| *v *= inv);
    }
}

/// Calls `each` with the parts of `out`, of `width` for each row of `x`, and
/// the nearest rows found for it.
fn search_all<T: Send>(
    search: &Search,
    k: usize,
    x: &Matrix,
    out: &mut [T],
    width: usize,
    each: impl Fn(&mut [T], &[(f64, usize)], &mut [f64]) + Sync,
) -> Result<()> {
    check_predict(x, search.x.cols())?;
    let scaled = search.scaling.as_ref().map(|s| s.rows(x)).transpose()?;
    let x = scaled.as_ref().unwrap_or(x);
    let failed = AtomicBool::new(false);
    let work = search.x.rows() * search.x.cols();
    par::rows(out, width, work, |first, block| {
        let q = at_once(k);
        let r = with_places(q * k, |best| {
            with_scratch(k, 0.0, |weights| {
                for (b, outs) in block.chunks_mut(q * width).enumerate() {
                    let best = &mut best[..outs.len() / width * k];
                    search.nearest(|i| x.row(first + b * q + i), k, best);
                    for (o, best) in outs.chunks_exact_mut(width).zip(best.chunks_exact(k)) {
                        each(o, best, weights);
                    }
                }
            })
        });
        if !matches!(r, Ok(Ok(()))) {
            failed.store(true, Ordering::Relaxed);
        }
    });
    alloc_result(failed)
}

impl Predict for FittedKnnClassifier {
    type Output = usize;

    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_len(x.rows(), out.len())?;
        let failed = AtomicBool::new(false);
        search_all(
            &self.search,
            self.config.k,
            x,
            out,
            1,
            |o, best, weights| {
                let r = with_scratch(self.n_classes, 0.0, |votes| {
                    self.votes(best, weights, votes);
                    o.fill(argmax(votes));
                });
                if r.is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
            },
        )?;
        alloc_result(failed)
    }
}

impl PredictProba for FittedKnnClassifier {
    fn n_classes(&self) -> usize {
        self.n_classes
    }

    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_out(out, x.rows(), self.n_classes)?;
        let out = out.as_mut_slice();
        search_all(
            &self.search,
            self.config.k,
            x,
            out,
            self.n_classes,
            |o, best, weights| self.votes(best, weights, o),
        )
    }
}

/// k-nearest-neighbour regressor: the weighted mean answer of the `k`
/// training rows nearest a query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnnRegressor {
    config: Config,
}
builder!(KnnRegressor);

impl KnnRegressor {
    /// Stores the training rows and targets.
    pub fn fit(&self, x: &Matrix, y: &[f64]) -> Result<FittedKnnRegressor> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        check_finite(y)?;
        self.config.check(x.rows())?;
        Ok(FittedKnnRegressor {
            config: self.config,
            search: Search::new(x, self.config.distance)?,
            y: y.to_vec(),
        })
    }
}

/// A fitted [`KnnRegressor`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedKnnRegressor {
    config: Config,
    search: Search,
    y: Vec<f64>,
}

impl Predict for FittedKnnRegressor {
    type Output = f64;

    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_len(x.rows(), out.len())?;
        search_all(
            &self.search,
            self.config.k,
            x,
            out,
            1,
            |o, best, weights| {
                let total = neighbour_weights(best, self.config.weights, weights);
                let sum: f64 = (best.iter().zip(weights.iter()))
                    .map(|(b, w)| w * self.y[b.1])
                    .sum();
                o.fill(sum / total);
            },
        )
    }
}

// ---------------------------------------------------------------------------
// Files, with the tables of mimir's `neighbors`.

/// How many more rows than asked for are measured again, as the first look
/// rounds.
const SPARE: usize = 8;

/// The distances of each row from each of `table`, `[rows, n]`, as their
/// absolute differences add up. One column after another, so that nothing is
/// larger than the result.
fn sums(b: &mut Builder, distance: Distance, x: V, table: V, (n, d): (usize, usize)) -> Result<V> {
    let (x, table) = (b.permute(x, &[1, 0])?, b.permute(table, &[1, 0])?);
    let mut sum = None;
    for j in 0..d {
        let v = b.part(x, j, j + 1)?;
        let v = b.reshape(v, &[saved::ROWS, 1])?;
        let at = b.part(table, j, j + 1)?;
        let at = b.reshape(at, &[1, saved::int(n)?])?;
        let off = b.less(v, at)?;
        let back = b.one(Opcode::NEG, off)?;
        let mut off = b.two(Opcode::MAX, off, back)?;
        if let Distance::Minkowski(p) = distance {
            let p = b.number(p, 2)?;
            off = b.two(Opcode::POW, off, p)?;
        }
        let add = if distance == Distance::Chebyshev {
            Opcode::MAX
        } else {
            Opcode::ADD
        };
        sum = Some(match sum {
            Some(s) => b.two(add, s, off)?,
            None => off,
        });
    }
    let sum = sum.ok_or(DAMAGED)?;
    let Distance::Minkowski(p) = distance else {
        return Ok(sum);
    };
    let root = b.number(1.0 / p, 2)?;
    b.two(Opcode::POW, sum, root)
}

/// Rows near each row by Euclidean distance, `[rows, m]`: which, how far, and
/// 1 for the `k` nearest. Products find `m`, whose differences tell which are
/// nearest: they are exact where products are not.
fn euclidean(
    b: &mut Builder,
    x: V,
    table: V,
    (n, d): (usize, usize),
    middle: Vec<f64>,
    k: usize,
) -> Result<(V, V, V)> {
    let (rows, m) = (saved::ROWS, n.min(k + SPARE));
    let wide = saved::int(m)?;
    let middle = b.floats("Middle", &[1, d], middle)?;
    let (q, t) = (b.less(x, middle)?, b.less(table, middle)?);
    let dots = b.product_turned(q, t)?;
    let size = b.two(Opcode::MUL, t, t)?;
    let size = b.reduce(size, false, 1)?;
    let size = b.permute(size, &[1, 0])?;
    let twice = b.number(-2.0, 2)?;
    let dots = b.two(Opcode::MUL, dots, twice)?;
    // The query's own size changes nothing in the order.
    let about = b.two(Opcode::ADD, dots, size)?;
    let (_, at) = b.least(about, m)?;

    let near = b.take(table, at)?;
    let from = b.reshape(x, &[rows, 1, saved::int(d)?])?;
    let off = b.less(from, near)?;
    let off = b.two(Opcode::MUL, off, off)?;
    let far = b.reduce(off, false, 2)?;
    // How many come before each: the nearer, and the earlier as near.
    let of = b.cast(at, DType::I32)?;
    let of = b.reshape(of, &[rows, wide, 1])?;
    let (far_too, of_too) = (
        b.reshape(far, &[rows, 1, wide])?,
        b.reshape(of, &[rows, 1, wide])?,
    );
    let (one, none) = (b.number(1.0, 3)?, b.number(0.0, 3)?);
    let earlier = b.two(Opcode::CMPLT, of_too, of)?;
    let earlier = b.choose(earlier, one, none)?;
    let same = b.two(Opcode::CMPEQ, far_too, far)?;
    let before = b.choose(same, earlier, none)?;
    let nearer = b.two(Opcode::CMPLT, far_too, far)?;
    let before = b.choose(nearer, one, before)?;
    let before = b.reduce(before, false, 2)?;
    let before = b.reshape(before, &[rows, wide])?;
    let most = b.number(k as f64, 2)?;
    let within = b.two(Opcode::CMPLT, before, most)?;
    let within = b.cast(within, DType::F32)?;
    let far = b.reshape(far, &[rows, wide])?;
    Ok((at, b.one(Opcode::SQRT, far)?, within))
}

/// The mean of the nearest rows' answers, `[rows, width]`.
fn describe(
    b: &mut Builder,
    config: &Config,
    search: &Search,
    classes: usize,
    answers: impl Iterator<Item = f64>,
) -> Result<V> {
    let shape @ (n, d) = search.x.shape();
    let k = config.k;
    let (metric, p) = match config.distance {
        Distance::Euclidean => ("euclidean", 2.0),
        Distance::Manhattan => ("manhattan", 1.0),
        Distance::Chebyshev => ("chebyshev", 0.0),
        Distance::Minkowski(p) => ("minkowski", p),
    };
    if matches!(metric, "chebyshev" | "minkowski") {
        b.own();
    }
    let weighted = config.weights == Weights::Distance;
    b.shape(format!(
        r#"{{"Rows":{n},"Features":{d},"Classes":{classes},"K":{k},"Distance":{weighted},"Metric":"{metric}","P":{p}}}"#
    ));
    let width = classes.max(1);
    let x = b.input(d)?;
    let table = b.floats("X", &[n, d], search.x.as_slice().iter().copied())?;
    let y = b.floats("Y", &[n, width], answers)?;
    let x = Scaling::describe(search.scaling.as_ref(), b, x, d)?;
    let (at, far, share) = if config.distance == Distance::Euclidean {
        let (at, far, within) = euclidean(b, x, table, shape, saved::middle(&search.x), k)?;
        (at, far, Some(within))
    } else {
        let far = sums(b, config.distance, x, table, shape)?;
        let (far, at) = b.least(far, k)?;
        (at, far, None)
    };
    let share = if weighted {
        // A row at no distance outweighs the others.
        let least = b.number(1e-30, 2)?;
        let far = b.two(Opcode::MAX, far, least)?;
        let w = b.one(Opcode::RECIP, far)?;
        let w = match share {
            Some(s) => b.two(Opcode::MUL, w, s)?,
            None => w,
        };
        let all = b.reduce(w, false, 1)?;
        let all = b.one(Opcode::RECIP, all)?;
        b.two(Opcode::MUL, w, all)?
    } else {
        let each = b.number(1.0 / k as f64, 2)?;
        match share {
            Some(s) => b.two(Opcode::MUL, s, each)?,
            None => {
                let every = b.two(Opcode::CMPEQ, far, far)?;
                let none = b.number(0.0, 2)?;
                b.choose(every, each, none)?
            }
        }
    };
    let m = saved::int(if config.distance == Distance::Euclidean {
        n.min(k + SPARE)
    } else {
        k
    })?;
    let share = b.reshape(share, &[saved::ROWS, m, 1])?;
    let picked = b.take(y, at)?;
    let sum = b.two(Opcode::MUL, picked, share)?;
    let sum = b.reduce(sum, false, 1)?;
    b.reshape(sum, &[saved::ROWS, saved::int(width)?])
}

/// The settings, the rows, the class count and the answers of a file.
fn read(model: &Model) -> Result<(Config, Search, usize, Vec<f64>)> {
    let t = Tables::of(model, "X")?;
    if t.len("Y").is_none() || t.len("Std").is_none() {
        return Err(OTHER);
    }
    let (n, d) = (t.size("Rows")?, t.size("Features")?);
    let (k, classes) = (t.size("K")?, t.size("Classes")?);
    if n == 0 || d == 0 || k == 0 || k > n {
        return Err(DAMAGED);
    }
    let distance = match t.text("Metric") {
        "euclidean" | "" => Distance::Euclidean,
        "manhattan" => Distance::Manhattan,
        "chebyshev" => Distance::Chebyshev,
        "minkowski" => Distance::Minkowski(t.number("P").ok_or(DAMAGED)?),
        _ => {
            return Err(StatError::Unsupported(
                "nearest neighbours by the angle between rows",
            ))
        }
    };
    let config = Config {
        k,
        distance,
        weights: if t.is("Distance") {
            Weights::Distance
        } else {
            Weights::Uniform
        },
    };
    config.check(n)?;
    let scaling = Scaling::read(&t, d)?;
    let x = t.matrix("X", n, d)?;
    let width = classes.max(1);
    let y = t.floats("Y", n.checked_mul(width).ok_or(DAMAGED)?)?;
    let mut search = Search::new(&x, distance)?;
    search.scaling = scaling;
    Ok((config, search, classes, y))
}

/// A file holds the training rows. Its outputs are the logarithms of the
/// probabilities, and those.
impl Describe for FittedKnnClassifier {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let k = self.n_classes;
        let one = |y: &usize| {
            let y = *y;
            (0..k).map(move |c| f64::from(u8::from(c == y)))
        };
        let answers = self.y.iter().flat_map(one);
        let p = describe(b, &self.config, &self.search, k, answers)?;
        b.shares(p)
    }
}

impl FittedKnnClassifier {
    /// Takes the scaling away, for a caller that scales the rows itself.
    pub(super) fn unscale(&mut self) -> Option<Scaling> {
        self.search.scaling.take()
    }
}

impl Restore for FittedKnnClassifier {
    fn restore(model: &Model) -> Result<Self> {
        let (config, search, n_classes, y) = read(model)?;
        if n_classes == 0 {
            return Err(OTHER);
        }
        Ok(Self {
            config,
            search,
            y: y.chunks_exact(n_classes).map(argmax).collect(),
            n_classes,
        })
    }
}

/// A file holds the training rows.
impl Describe for FittedKnnRegressor {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let y = describe(b, &self.config, &self.search, 0, self.y.iter().copied())?;
        b.output("output", y)
    }
}

impl FittedKnnRegressor {
    /// Takes the scaling away, for a caller that scales the rows itself.
    pub(super) fn unscale(&mut self) -> Option<Scaling> {
        self.search.scaling.take()
    }
}

impl Restore for FittedKnnRegressor {
    fn restore(model: &Model) -> Result<Self> {
        let (config, search, classes, y) = read(model)?;
        if classes != 0 {
            return Err(OTHER);
        }
        Ok(Self { config, search, y })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Rng;

    /// Every way to search finds the same rows as comparing with all.
    #[test]
    fn searches_agree() {
        let mut r = Rng::seed_from_u64(3);
        for (n, d, size) in [
            (3000, 20, 1.0),
            (700, 70, 1e150),
            (700, 9, 1e-170),
            (3000, 3, 1.0),
        ] {
            for even in [false, true] {
                let mut draw = |n: usize, about: f64| {
                    let v = (0..n * d).map(|_| {
                        let v = r.standard_normal();
                        // Whole numbers have ties, and far from 0 little is
                        // left of them in single precision.
                        size * (about + if even { v.round() } else { v })
                    });
                    Matrix::from_vec(n, d, v.collect()).unwrap()
                };
                let (x, mut q) = (draw(n, 1e6), draw(100, 1e6));
                q.row_mut(0).fill(size * 1e40);
                q.row_mut(1).copy_from_slice(x.row(5));
                let fast = Search::new(&x, Distance::Euclidean).unwrap();
                assert!(fast.by != By::Rows);
                let slow = Search {
                    by: By::Rows,
                    ..fast.clone()
                };
                for k in [1, 17, 100] {
                    let mut a = vec![(0.0, 0); 100 * k];
                    let mut b = a.clone();
                    fast.nearest(|i| q.row(i), k, &mut a);
                    slow.nearest(|i| q.row(i), k, &mut b);
                    assert_eq!(a, b, "{n}x{d} {even} {k}");
                }
            }
        }
    }
}

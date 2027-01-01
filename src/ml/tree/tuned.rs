//! What a forest learns from the rows its trees left out: how far to draw
//! its leaves' answers towards those of the nodes above them, and how many
//! features a split should look at.
//!
//! A leaf of a deep tree answers with the mean of a row or two. *Hierarchical
//! shrinkage* (Agarwal, Tan, Ronen, Singh and Yu, ICML 2022) makes each step
//! down the tree count for less where there are few rows to back it: from a
//! node of `n` rows, a step to a child with another mean `m` moves the answer
//! by `m · n / (n + λ)`. That changes no split, so trying a `λ` costs no more
//! than a walk over the nodes. The bootstrap leaves a third of the rows out of
//! each tree, and these tell which `λ` predicts best.

use super::grow::{Tree, LEAF};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{grown, par, try_vec, Lent};

/// How many rows are asked how good a forest is, at most.
const ASKED: usize = 20_000;

/// How many trees are, at most.
const HEARD: usize = 128;

/// The `λ`s to choose from.
const STRENGTHS: [f64; 5] = [0.0, 1.0, 3.0, 10.0, 30.0];

/// The least chance that a class is counted to have been given.
const LEAST: f64 = 1e-6;

/// A tree, and what it takes to judge and to shrink it.
pub(super) struct Grown {
    pub tree: Tree,
    /// Each feature's gain.
    pub gains: Vec<f64>,
    /// How many rows each leaf has, those drawn twice counted twice.
    pub sizes: Vec<f32>,
    /// Rows the tree did not see, by their place among those asked, and their
    /// leaves.
    pub away: Vec<(u32, u32)>,
}

/// What the rows have in truth.
#[derive(Clone, Copy)]
pub(super) enum Truth<'a> {
    Amounts(&'a [f64]),
    /// A class of so many.
    Classes(&'a [usize], usize),
}

/// How many of `n` rows are asked.
fn asked(n: usize) -> usize {
    n.min(ASKED)
}

/// The `j`th row asked of `n`.
fn place(j: usize, n: usize) -> usize {
    (j as u64 * n as u64 / asked(n).max(1) as u64) as usize
}

/// Writes the rows asked that a tree with these draws did not see to `out`, for
/// tree `t`.
pub(super) fn left_out(draws: &[u32], t: u64, out: &mut Vec<u32>) {
    let n = draws.len();
    out.clear();
    if t < HEARD as u64 {
        let unseen = (0..asked(n)).filter(|&j| draws[place(j, n)] == 0);
        out.extend(unseen.map(|j| j as u32));
    }
}

/// The leaves of the rows `out` that [`left_out`] gave.
pub(super) fn leaves(tree: &Tree, x: &Matrix, out: &[u32]) -> Vec<(u32, u32)> {
    let n = x.rows();
    let leaf = |j: u32| tree.leaf(x.row(place(j as usize, n))) as u32;
    out.iter().map(|&j| (j, leaf(j))).collect()
}

/// Buffers for shrinking trees one after another.
#[derive(Default)]
struct Shrinker {
    /// The rows below each node.
    rows: Vec<f64>,
    /// Each node's answer by its own rows, and what it becomes.
    own: Vec<f64>,
    drawn: Vec<f64>,
    /// The leaves' new values.
    values: Vec<f64>,
}

impl Shrinker {
    /// Works out the leaves' values for `strength`.
    fn run(&mut self, tree: &Tree, sizes: &[f32], strength: f64) -> Result<()> {
        let (k, n) = (tree.width, tree.nodes.len());
        grown(&mut self.rows, n, 0.0)?;
        grown(&mut self.own, n * k, 0.0)?;
        grown(&mut self.drawn, n * k, 0.0)?;
        grown(&mut self.values, tree.values.len(), 0.0)?;
        // Children come after their parent.
        for (i, node) in tree.nodes.iter().enumerate().rev() {
            let (l, r) = (node.left as usize, node.right as usize);
            if node.feature == LEAF {
                self.rows[i] = f64::from(sizes[l]);
                self.own[i * k..][..k].copy_from_slice(tree.values(l));
                continue;
            }
            let (a, b) = (self.rows[l], self.rows[r]);
            self.rows[i] = a + b;
            let share = if a + b > 0.0 { b / (a + b) } else { 0.5 };
            for j in 0..k {
                let (a, b) = (self.own[l * k + j], self.own[r * k + j]);
                self.own[i * k + j] = a + (b - a) * share;
            }
        }
        self.drawn[..k].copy_from_slice(&self.own[..k]);
        for (i, node) in tree.nodes.iter().enumerate() {
            let (l, r) = (node.left as usize, node.right as usize);
            if node.feature == LEAF {
                self.values[l * k..][..k].copy_from_slice(&self.drawn[i * k..][..k]);
                continue;
            }
            let rows = self.rows[i];
            let by = if rows > 0.0 {
                rows / (rows + strength)
            } else {
                0.0
            };
            for j in 0..k {
                let (own, drawn) = (self.own[i * k + j], self.drawn[i * k + j]);
                for c in [l, r] {
                    self.drawn[c * k + j] = drawn + (self.own[c * k + j] - own) * by;
                }
            }
        }
        Ok(())
    }
}

/// Sums over trees, for each row asked.
struct Heard {
    /// The answers.
    sums: Vec<f64>,
    /// The squared distances of each from the truth.
    squares: Vec<f64>,
    trees: Vec<u32>,
}

/// What the rows left out say of a forest whose leaves are shrunk by
/// `strength`.
fn hear(grown: &[Grown], strength: f64, truth: Truth<'_>, n: usize) -> Result<Heard> {
    let k = match truth {
        Truth::Amounts(_) => 1,
        Truth::Classes(_, k) => k,
    };
    let many = asked(n);
    let mut heard = Heard {
        sums: try_vec(many * k, 0.0)?,
        squares: try_vec(many, 0.0)?,
        trees: try_vec(many, 0)?,
    };
    let mut shrinker = Shrinker::default();
    for g in grown.iter().filter(|g| !g.away.is_empty()) {
        let values = if strength > 0.0 {
            shrinker.run(&g.tree, &g.sizes, strength)?;
            &shrinker.values
        } else {
            &g.tree.values
        };
        for &(j, leaf) in &g.away {
            let j = j as usize;
            let answer = &values[leaf as usize * k..][..k];
            for (s, a) in heard.sums[j * k..][..k].iter_mut().zip(answer) {
                *s += a;
            }
            heard.trees[j] += 1;
            heard.squares[j] += match truth {
                Truth::Amounts(y) => (y[place(j, n)] - answer[0]).powi(2),
                // The truth is 1 for a row's class and 0 for the others.
                Truth::Classes(y, _) => {
                    let all: f64 = answer.iter().map(|a| a * a).sum();
                    all + 1.0 - 2.0 * answer[y[place(j, n)]]
                }
            };
        }
    }
    Ok(heard)
}

impl Heard {
    /// The mean squared error to expect of a forest of `trees` like those
    /// heard, or nothing if no row was left out twice.
    ///
    /// Two trees that didn't see a row err independently of each other but
    /// for what every such tree gets wrong, so the products of their errors
    /// average to the squared error of endlessly many trees.
    fn squared(&self, truth: Truth<'_>, n: usize, trees: usize) -> Option<f64> {
        let (mut both, mut pairs) = (0.0, 0.0);
        let (mut single, mut singles) = (0.0, 0.0);
        let k = self.sums.len() / self.trees.len().max(1);
        for (j, (sums, &m)) in self.sums.chunks_exact(k).zip(&self.trees).enumerate() {
            let m = f64::from(m);
            let far: f64 = match truth {
                Truth::Amounts(y) => (y[place(j, n)] * m - sums[0]).powi(2),
                Truth::Classes(y, _) => {
                    let all: f64 = sums.iter().map(|a| a * a).sum();
                    all + m * m - 2.0 * m * sums[y[place(j, n)]]
                }
            };
            both += far - self.squares[j];
            pairs += m * (m - 1.0);
            single += self.squares[j];
            singles += m;
        }
        (pairs > 0.0).then(|| {
            let endless = both / pairs;
            endless + (single / singles - endless) / trees as f64
        })
    }

    /// The mean log loss.
    fn log_loss(&self, y: &[usize], k: usize) -> Option<f64> {
        let n = y.len();
        let (mut loss, mut rows) = (0.0, 0.0);
        for (j, (sums, &m)) in self.sums.chunks_exact(k).zip(&self.trees).enumerate() {
            if m > 0 {
                let p = sums[y[place(j, n)]] / f64::from(m);
                loss -= p.max(LEAST).ln();
                rows += 1.0;
            }
        }
        (rows > 0.0).then_some(loss / rows)
    }
}

/// The error of each of [`STRENGTHS`], by `error`.
fn errors(
    grown: &[Grown],
    truth: Truth<'_>,
    n: usize,
    error: impl Fn(&Heard) -> Option<f64> + Sync,
) -> Result<[f64; STRENGTHS.len()]> {
    let mut slots: [Result<Option<f64>>; STRENGTHS.len()] = [const { Ok(None) }; STRENGTHS.len()];
    let nodes: usize = grown.iter().map(|g| g.tree.nodes.len()).sum();
    par::rows(&mut slots, 1, nodes.max(n), |first, slots| {
        for (slot, &strength) in slots.iter_mut().zip(&STRENGTHS[first..]) {
            *slot = hear(grown, strength, truth, n).map(|h| error(&h));
        }
    });
    let mut out = [f64::INFINITY; STRENGTHS.len()];
    for (o, slot) in out.iter_mut().zip(slots) {
        *o = slot?.unwrap_or(f64::INFINITY);
    }
    Ok(out)
}

/// The squared error to expect of a forest of `trees` like those `grown`,
/// with the best shrinkage; infinite if no row can tell.
pub(super) fn promise(grown: &[Grown], truth: Truth<'_>, n: usize, trees: usize) -> Result<f64> {
    let errors = errors(grown, truth, n, |h| h.squared(truth, n, trees))?;
    Ok(errors.into_iter().fold(f64::INFINITY, f64::min))
}

/// The strength that predicts best: amounts by squared error, classes by log
/// loss.
fn best(grown: &[Grown], truth: Truth<'_>, n: usize) -> Result<f64> {
    let errors = errors(grown, truth, n, |h| match truth {
        Truth::Amounts(_) => h.squared(truth, n, grown.len()),
        Truth::Classes(y, k) => h.log_loss(y, k),
    })?;
    let mut best = 0;
    for (i, e) in errors.iter().enumerate() {
        if *e < errors[best] {
            best = i;
        }
    }
    Ok(STRENGTHS[best])
}

/// Shrinks the trees' leaves by `strength`, or by the best if not given.
pub(super) fn shrink(
    grown: &mut [Grown],
    truth: Truth<'_>,
    n: usize,
    strength: Option<f64>,
) -> Result<()> {
    let strength = match strength {
        Some(s) => s,
        None if grown.iter().all(|g| g.away.is_empty()) => 0.0,
        None => best(grown, truth, n)?,
    };
    if strength == 0.0 {
        return Ok(());
    }
    let nodes = grown.first().map_or(0, |g| g.tree.nodes.len());
    let failed = std::sync::Mutex::new(None);
    let kept = Lent::new();
    par::rows(grown, 1, nodes, |_, grown| {
        let mut shrinker: Shrinker = kept.take().unwrap_or_default();
        for g in grown {
            match shrinker.run(&g.tree, &g.sizes, strength) {
                Ok(()) => {
                    let many = g.tree.values.len();
                    g.tree.values.copy_from_slice(&shrinker.values[..many]);
                }
                Err(e) => {
                    let mut failed = failed
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *failed = Some(e);
                }
            }
        }
        kept.give(shrinker);
    });
    match failed.into_inner() {
        Ok(None) => Ok(()),
        Ok(Some(e)) => Err(e),
        Err(_) => Err(StatError::InvalidParameter("a tree was not shrunk")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ml::tree::grow::Node;

    /// A tree of three leaves: of 6 rows that answer 1, of 3 that answer 4 and
    /// of 1 that answers 12.
    fn three() -> Grown {
        let split = |feature, left| Node {
            feature,
            threshold: 0.5,
            left,
            right: left + 1,
            ..Node::leaf(0)
        };
        let nodes = vec![
            split(0, 1),
            Node::leaf(0),
            split(1, 3),
            Node::leaf(1),
            Node::leaf(2),
        ];
        Grown {
            tree: Tree::new(nodes, vec![1.0, 4.0, 12.0], 1, Vec::new()),
            gains: vec![0.0; 2],
            sizes: vec![6.0, 3.0, 1.0],
            away: Vec::new(),
        }
    }

    #[test]
    fn steps_from_nodes_of_few_rows_count_for_less() {
        let truth = Truth::Amounts(&[]);
        let by = |strength: f64| {
            let mut one = [three()];
            shrink(&mut one, truth, 0, Some(strength)).unwrap();
            let [g] = one;
            g.tree.values
        };
        assert_eq!(by(0.0), [1.0, 4.0, 12.0]);
        // The mean of all is 3, that of the four on the right 6.
        let far = by(1e12);
        assert!(far.iter().all(|v| (v - 3.0).abs() < 1e-9), "{far:?}");
        let half = 10.0 / 12.0;
        let (right, next) = (3.0 + 3.0 * half, 4.0 / 6.0);
        let wanted = [3.0 - 2.0 * half, right - 2.0 * next, right + 6.0 * next];
        for (a, b) in by(2.0).iter().zip(wanted) {
            assert!((a - b).abs() < 1e-12, "{a} {b}");
        }
    }

    #[test]
    fn pairs_of_trees_tell_what_more_of_them_would() {
        // Trees of one leaf that answer 0, plus or minus 1, for a truth of 1:
        // endlessly many are 1 off, as squares go, and a tree alone 2.
        let y = [1.0; 50];
        let truth = Truth::Amounts(&y);
        let grown: Vec<Grown> = (0..100)
            .map(|t| Grown {
                tree: Tree::new(
                    vec![Node::leaf(0)],
                    vec![if t % 2 == 0 { 1.0 } else { -1.0 }],
                    1,
                    Vec::new(),
                ),
                gains: Vec::new(),
                sizes: vec![50.0],
                away: (0..50).map(|j| (j, 0)).collect(),
            })
            .collect();
        let heard = hear(&grown, 0.0, truth, 50).unwrap();
        let one = heard.squared(truth, 50, 1).unwrap();
        let many = heard.squared(truth, 50, usize::MAX).unwrap();
        assert!((one - 2.0).abs() < 1e-9, "{one}");
        assert!((many - 1.0).abs() < 0.02, "{many}");
        assert!(hear(&grown[..1], 0.0, truth, 50)
            .unwrap()
            .squared(truth, 50, 1)
            .is_none());
    }

    #[test]
    fn rows_asked_are_spread_over_the_table() {
        for n in [0, 1, 7, ASKED, ASKED + 1, 3 * ASKED + 5] {
            let all: Vec<usize> = (0..asked(n)).map(|j| place(j, n)).collect();
            assert!(all.windows(2).all(|w| w[0] < w[1]) && all.iter().all(|&i| i < n));
            assert_eq!(all.len(), n.min(ASKED));
        }
    }
}

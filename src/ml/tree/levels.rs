//! Many rows down trees whose nodes at one depth all ask the same question.
//!
//! Where a row ends in such a tree is what it answers to a few questions, the same
//! for all rows. So they are asked of a block of rows one after another, each of a
//! column of values, and nothing waits for a node. The leaves' lines are all over the
//! same few features, so what a row has of these is one vector for any of them.

use super::grow::{Node, Tree, LEAF, NO_SET};
use super::simd::wide;
use super::walk::each_leaf;
use crate::linalg::Matrix;

/// The deepest trees read so: their leaves' numbers fit a byte.
const DEEPEST: usize = 8;
/// The most features of a tree, a vector's numbers.
const LANES: usize = 8;
/// Rows turned from columns into vectors together.
const TURN: usize = 16;
/// Numbers of columns kept at a time, and the most rows and columns of these.
const ROOM: usize = 1 << 14;
const ROWS: usize = 1024;
const COLUMNS: usize = 64;
/// Fewer rows than these are as fast one by one.
const FEW: usize = 128;

type Row = [f64; LANES];

/// What a tree's leaf says of a row: its value and its line, by feature what
/// [`Term`](super::linear::Term) has.
#[derive(Clone, Copy)]
struct Say {
    slope: Row,
    mid: Row,
    lo: Row,
    hi: Row,
    none: Row,
    value: f64,
    /// Whether the line's terms are in another order than the tree's features are.
    /// Then it is left to [`Lines::add`](super::linear::Lines::add), for the same sum.
    own: bool,
}

const NOTHING: Say = Say {
    slope: [0.0; LANES],
    mid: [0.0; LANES],
    lo: [0.0; LANES],
    hi: [0.0; LANES],
    none: [0.0; LANES],
    value: 0.0,
    own: false,
};

/// A tree's questions.
struct Asked {
    nodes: [Node; DEEPEST],
    depth: usize,
    /// By the answers, a bit each, the leaf.
    leaves: [u8; 256],
}

impl Asked {
    /// Reads `tree`. Nothing if it has too many questions.
    fn of(tree: &Tree) -> Option<Self> {
        let mut out = Self {
            nodes: [Node::leaf(0); DEEPEST],
            depth: 0,
            leaves: [0; 256],
        };
        if tree.width != 1 || tree.values.len() > 256 {
            return None;
        }
        // By the answers so far, the node.
        let mut at = [0u32; 256];
        loop {
            let (depth, ways) = (out.depth, 1 << out.depth);
            // A node may pass over a question that gained it nothing, so the next one
            // is that of the node that was split first.
            let mut next: Option<&Node> = None;
            for &at in &at[..ways] {
                let n = tree.nodes.get(at as usize)?;
                if n.feature != LEAF && next.is_none_or(|o| n.left < o.left) {
                    next = Some(n);
                }
            }
            let Some(next) = next else {
                for (leaf, &at) in out.leaves.iter_mut().zip(&at[..ways]) {
                    *leaf = tree.nodes.get(at as usize)?.left as u8;
                }
                return Some(out);
            };
            if depth == DEEPEST {
                return None;
            }
            for way in 0..ways {
                let n = tree.nodes.get(at[way] as usize)?;
                let same = (n.feature, n.set, n.miss_left)
                    == (next.feature, next.set, next.miss_left)
                    && n.threshold == next.threshold;
                (at[way], at[way + ways]) = match same {
                    true => (n.right, n.left),
                    false => (at[way], at[way]),
                };
            }
            out.nodes[depth] = *next;
            out.depth += 1;
        }
    }
}

/// The columns last read of a block of rows.
struct Columns<'a> {
    x: &'a Matrix,
    /// The block's first row, and how many it has.
    first: usize,
    rows: usize,
    /// How many numbers a column has room for.
    each: usize,
    room: [f64; ROOM],
    /// By column, its feature, and the last tree that asked for it.
    features: [u32; COLUMNS],
    asked: [usize; COLUMNS],
    /// The column to write next.
    next: usize,
}

impl Columns<'_> {
    /// Goes on to the next block.
    fn start(&mut self, first: usize, rows: usize) {
        (self.first, self.rows) = (first, rows);
        self.features = [u32::MAX; COLUMNS];
        self.asked = [usize::MAX; COLUMNS];
        self.next = 0;
    }

    /// Where the column of feature `f` is, which it is read to if it isn't there, in
    /// place of one that tree `t` has not asked for.
    fn place(&mut self, f: u32, t: usize) -> usize {
        let at = match self.features.iter().position(|o| *o == f) {
            Some(at) => at,
            None => {
                let count = (ROOM / self.each).min(COLUMNS);
                while self.asked[self.next % count] == t {
                    self.next += 1;
                }
                let at = self.next % count;
                self.next += 1;
                let d = self.x.cols();
                let from = self.x.as_slice()[self.first * d..].iter();
                let from = from.skip(f as usize).step_by(d.max(1));
                let to = &mut self.room[at * self.each..][..self.rows];
                to.iter_mut().zip(from).for_each(|(to, v)| *to = *v);
                self.features[at] = f;
                at
            }
        };
        self.asked[at] = t;
        at * self.each
    }
}

/// Whether [`add`] is the faster way to add what `trees` say of so many rows.
pub(super) fn suits(trees: &[Tree], rows: usize) -> bool {
    rows >= FEW
        && trees.len() >= 8
        && [trees.first(), trees.last()]
            .iter()
            .all(|t| t.is_some_and(|t| Asked::of(t).is_some()))
}

/// Adds what `trees` say of the rows of `x` from `first` on to their `k` scores each,
/// tree `t` to that of `class(t)`. They are the same to the last bit as
/// [`Tree::output`]'s added up.
#[inline(never)]
pub(super) fn add(
    trees: &[Tree],
    x: &Matrix,
    first: usize,
    out: &mut [f64],
    k: usize,
    class: impl Fn(usize) -> usize,
) {
    let each = (ROOM / x.cols().clamp(1, COLUMNS)).min(ROWS) / TURN * TURN;
    let mut columns = Columns {
        x,
        first,
        rows: 0,
        each,
        room: [0.0; ROOM],
        features: [u32::MAX; COLUMNS],
        asked: [usize::MAX; COLUMNS],
        next: 0,
    };
    let mut says = [NOTHING; 256];
    for (b, out) in out.chunks_mut(each * k).enumerate() {
        let (first, rows) = (first + b * each, out.len() / k);
        columns.start(first, rows);
        for (t, tree) in trees.iter().enumerate() {
            let class = class(t);
            let asked = Asked::of(tree);
            let features = asked.as_ref().and_then(|_| read(tree, &mut says));
            let (Some(asked), Some((features, count))) = (asked, features) else {
                each_leaf(
                    std::slice::from_ref(tree),
                    x,
                    first,
                    first + rows,
                    |_, at, leaves| {
                        let out = out[(at - first) * k + class..].iter_mut().step_by(k);
                        for (j, (o, &l)) in out.zip(leaves).enumerate() {
                            let line = tree.lines.as_ref();
                            let line = line.map(|lines| lines.add(l as usize, x.row(at + j)));
                            *o += tree.values[l as usize] + line.unwrap_or(0.0);
                        }
                    },
                );
                continue;
            };
            let levels = &asked.nodes[..asked.depth];
            let mut from = [0; DEEPEST];
            for (from, n) in from.iter_mut().zip(levels) {
                *from = columns.place(n.feature, t);
            }
            let mut of = [0; LANES];
            for (of, &f) in of.iter_mut().zip(&features[..count]) {
                *of = columns.place(f, t);
            }
            let mut ways = [0u8; ROWS];
            let ways = &mut ways[..rows];
            wide(
                #[inline(always)]
                || {
                    for (level, (n, from)) in levels.iter().zip(from).enumerate() {
                        ask(tree, n, level, &columns, from, ways);
                    }
                },
            );
            for way in ways.iter_mut() {
                *way = asked.leaves[usize::from(*way)];
            }
            let task = Task {
                columns: &columns,
                tree,
                says: &says,
                leaves: ways,
                k,
                class,
            };
            wide(
                #[inline(always)]
                || match count {
                    0 => {
                        for (o, l) in out.chunks_exact_mut(k).zip(&*task.leaves) {
                            o[class] += says[usize::from(*l)].value;
                        }
                    }
                    1..=2 => task.add::<2>(&of, out),
                    3..=4 => task.add::<4>(&of, out),
                    5..=6 => task.add::<6>(&of, out),
                    _ => task.add::<LANES>(&of, out),
                },
            );
        }
    }
}

/// Writes what each of the tree's leaves says to `says`, and returns the features of
/// their lines and how many they are. Nothing if they are too many.
fn read(tree: &Tree, says: &mut [Say; 256]) -> Option<([u32; LANES], usize)> {
    let (mut features, mut count) = ([0; LANES], 0);
    let Some(lines) = &tree.lines else {
        (says.iter_mut().zip(&tree.values)).for_each(|(say, v)| say.value = *v);
        return Some((features, 0));
    };
    let leaves = 0..tree.values.len();
    // The longest line first: the others' are mostly a part of it.
    let longest = leaves.clone().max_by_key(|&l| lines.terms(l).len())?;
    for l in std::iter::once(longest).chain(leaves) {
        let say = &mut says[l];
        *say = NOTHING;
        say.value = tree.values[l];
        let mut next = 0;
        for term in lines.terms(l) {
            let at = features[..count].iter().position(|f| *f == term.feature);
            let at = at.unwrap_or(count);
            *features.get_mut(at)? = term.feature;
            count = count.max(at + 1);
            say.own |= at < next;
            next = at + 1;
            say.slope[at] = term.slope;
            say.mid[at] = term.mid;
            (say.lo[at], say.hi[at], say.none[at]) = (term.lo, term.hi, term.none);
        }
    }
    Some((features, count))
}

/// Sets bit `level` of every row's answers if it goes left at the node `n`.
#[inline(always)]
fn ask(tree: &Tree, n: &Node, level: usize, c: &Columns<'_>, from: usize, ways: &mut [u8]) {
    let column = c.room[from..].iter();
    let t = n.threshold;
    if n.set != NO_SET {
        let set = &tree.sets[usize::from(n.set)];
        for (i, way) in ways.iter_mut().enumerate() {
            let code = set.code(c.x.row(c.first + i), n.feature as usize);
            *way |= u8::from(code.map_or(n.miss_left, |c| set.has(c))) << level;
        }
    } else if n.miss_left {
        for (way, v) in ways.iter_mut().zip(column) {
            *way |= u8::from(!(*v > t)) << level;
        }
    } else {
        for (way, v) in ways.iter_mut().zip(column) {
            *way |= u8::from(*v <= t) << level;
        }
    }
}

/// What a tree with lines says of a block's rows.
struct Task<'a> {
    columns: &'a Columns<'a>,
    tree: &'a Tree,
    says: &'a [Say; 256],
    leaves: &'a [u8],
    k: usize,
    class: usize,
}

impl Task<'_> {
    /// Adds the leaves' values and lines, whose up to `N` features are in the columns
    /// from `of` on.
    #[inline(always)]
    fn add<const N: usize>(&self, of: &[usize; LANES], out: &mut [f64]) {
        let parts = out.chunks_mut(TURN * self.k).zip(self.leaves.chunks(TURN));
        for (i, (out, leaves)) in parts.enumerate() {
            let mut rows = [[0.0; LANES]; TURN];
            for (q, from) in of[..N].iter().enumerate() {
                // A block's last rows may be fewer, but columns have room for all.
                let Some(column) = self.columns.room[from + i * TURN..].first_chunk::<TURN>()
                else {
                    continue;
                };
                for (row, v) in rows.iter_mut().zip(column) {
                    row[q] = *v;
                }
            }
            let out = out.chunks_exact_mut(self.k);
            for (j, ((out, row), &l)) in out.zip(&rows).zip(leaves).enumerate() {
                let l = usize::from(l);
                let say = &self.says[l];
                let line = if say.own {
                    let row = self.columns.x.row(self.columns.first + i * TURN + j);
                    self.tree
                        .lines
                        .as_ref()
                        .map_or(0.0, |lines| lines.add(l, row))
                } else {
                    say.line::<N>(row)
                };
                out[self.class] += say.value + line;
            }
        }
    }
}

impl Say {
    /// What the line adds for a row, the sum of its first `N` terms.
    #[inline(always)]
    fn line<const N: usize>(&self, v: &Row) -> f64 {
        let terms: Row = std::array::from_fn(|q| {
            let x = if v[q] > self.lo[q] { v[q] } else { self.lo[q] };
            let x = if x < self.hi[q] { x } else { self.hi[q] };
            let x = if v[q].is_nan() { self.none[q] } else { x };
            self.slope[q] * (x - self.mid[q])
        });
        terms[..N].iter().fold(0.0, |sum, t| sum + t)
    }
}

#[cfg(test)]
mod tests {
    use super::super::grow::CatSet;
    use super::super::linear::{Lines, Term};
    use super::*;
    use crate::random::Rng;

    /// A tree over `d` features, every third of them categories, whose nodes at a depth
    /// ask the same if it is `even`.
    fn tree(rng: &mut Rng, d: usize, even: bool) -> Tree {
        let depth = rng.next_u64() as usize % (DEEPEST + 1);
        let mut sets = Vec::new();
        let mut question = |rng: &mut Rng, nodes: u32| {
            let feature = rng.next_u64() as usize % d;
            let mut n = Node {
                feature: feature as u32,
                miss_left: rng.next_f64() < 0.3,
                threshold: if rng.next_f64() < 0.1 {
                    f64::INFINITY
                } else {
                    rng.standard_normal()
                },
                left: nodes,
                right: nodes + 1,
                ..Node::leaf(0)
            };
            if feature % 3 == 2 {
                (n.set, n.threshold) = (sets.len() as u16, f64::NEG_INFINITY);
                sets.push(CatSet {
                    bits: vec![rng.next_u64() & 0xff],
                    width: 0,
                });
            }
            n
        };
        let (mut nodes, mut values) = (vec![Node::leaf(0)], Vec::new());
        let (mut starts, mut terms) = (vec![0], Vec::new());
        // The level's nodes, each with its path, nearest to it first.
        let mut level = vec![(0usize, Vec::<u32>::new())];
        for deep in 0..=depth {
            let ask = question(rng, 0);
            for (at, path) in std::mem::take(&mut level) {
                if deep == depth || rng.next_f64() < 0.1 {
                    nodes[at] = Node::leaf(values.len() as u32);
                    values.push(rng.standard_normal());
                    for &feature in &path {
                        if rng.next_f64() < 0.2 {
                            continue;
                        }
                        let lo = rng.standard_normal() - 1.0;
                        terms.push(Term {
                            feature,
                            slope: rng.standard_normal(),
                            mid: rng.standard_normal(),
                            lo,
                            hi: lo + rng.next_f64() * 2.0,
                            none: rng.standard_normal(),
                        });
                    }
                    starts.push(terms.len() as u32);
                    continue;
                }
                if rng.next_f64() < 0.1 {
                    level.push((at, path));
                    continue;
                }
                let child = nodes.len() as u32;
                nodes[at] = if even {
                    Node {
                        left: child,
                        right: child + 1,
                        ..ask
                    }
                } else {
                    question(rng, child)
                };
                nodes.extend([Node::leaf(0); 2]);
                let mut path = path;
                let feature = nodes[at].feature;
                if feature % 3 != 2 {
                    path.retain(|f| *f != feature);
                    path.insert(0, feature);
                }
                level.extend([(child as usize, path.clone()), (child as usize + 1, path)]);
            }
        }
        let mut tree = Tree::new(nodes, values, 1, sets);
        if rng.next_f64() < 0.8 {
            tree.lines = Some(Lines::new(starts, terms));
        }
        tree
    }

    #[test]
    fn rows_get_what_each_gets_alone() {
        let mut rng = Rng::seed_from_u64(7);
        for (n, d, k) in [(1500, 5, 1), (700, 40, 3), (333, 90, 2)] {
            let trees: Vec<Tree> = (0..60).map(|t| tree(&mut rng, d, t % 7 != 2)).collect();
            assert!(suits(&trees, n));
            let even = trees.iter().filter(|t| Asked::of(t).is_some()).count();
            assert!(even >= 50, "{even}");
            let x: Vec<f64> = (0..n * d)
                .map(|i| match rng.next_f64() {
                    v if v < 0.1 => f64::NAN,
                    v if v < 0.12 => f64::INFINITY,
                    _ if i % d % 3 == 2 => (rng.next_u64() % 9) as f64,
                    _ => rng.standard_normal(),
                })
                .collect();
            let x = Matrix::from_vec(n, d, x).unwrap();
            let (from, to) = (3, n - 2);
            let mut all = vec![0.5; (to - from) * k];
            add(&trees, &x, from, &mut all, k, |t| (t + 1) % k);
            for (i, all) in (from..to).zip(all.chunks(k)) {
                let mut one = vec![0.5; k];
                for (t, tree) in trees.iter().enumerate() {
                    one[(t + 1) % k] += tree.output(x.row(i));
                }
                let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(all), bits(&one), "row {i} of {n}x{d}");
            }
        }
    }
}

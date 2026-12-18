//! Association rules: what goes together in baskets of items, such as the
//! products of each order. "Baskets with A and B also hold C", with how
//! often the whole set occurs (support), how often C follows A and B
//! (confidence), and how much more often than C occurs anyway (lift).
//!
//! [`Apriori`] counts sets level by level and only extends the frequent
//! ones (Agrawal and Srikant 1994). Items are `u32` ids; an item repeated
//! in a basket counts once.
//!
//! ```
//! use ferrostat::rules::Apriori;
//!
//! let baskets: [&[u32]; 4] = [&[1, 2, 3], &[1, 2], &[1, 2, 4], &[3, 4]];
//! let found = Apriori::new().min_support(0.5).min_confidence(0.9).fit(&baskets).unwrap();
//! let r = &found.rules()[0];
//! assert_eq!((r.antecedent.as_slice(), r.consequent), (&[1u32][..], 2));
//! assert_eq!(r.confidence, 1.0);
//! ```

use crate::error::{Result, StatError};
use crate::ml::{par, try_vec};

/// Apriori frequent-itemset mining and rule generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Apriori {
    min_support: f64,
    min_confidence: f64,
    max_len: usize,
    top: usize,
}

impl Default for Apriori {
    fn default() -> Self {
        Self::new()
    }
}

/// A rule: baskets holding every item of `antecedent` tend to hold
/// `consequent` too.
#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    /// The items of the "if" side, ascending.
    pub antecedent: Vec<u32>,
    /// The item of the "then" side.
    pub consequent: u32,
    /// The share of baskets holding both sides.
    pub support: f64,
    /// The share of baskets holding the antecedent that hold the
    /// consequent too.
    pub confidence: f64,
    /// Confidence over the consequent's own support; above 1 the
    /// antecedent makes the consequent likelier.
    pub lift: f64,
    /// The number of baskets holding both sides.
    pub count: usize,
}

/// The frequent itemsets and rules [`Apriori`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct Mined {
    itemsets: Vec<(Vec<u32>, usize)>,
    rules: Vec<Rule>,
    baskets: usize,
}

impl Mined {
    /// Every frequent itemset with its basket count, by size, then
    /// ascending.
    pub fn itemsets(&self) -> &[(Vec<u32>, usize)] {
        &self.itemsets
    }

    /// The rules, by falling lift, then support, then antecedent and
    /// consequent.
    pub fn rules(&self) -> &[Rule] {
        &self.rules
    }

    /// The number of baskets mined.
    pub fn baskets(&self) -> usize {
        self.baskets
    }
}

/// Frequent sets of one size, as a sorted flat array of `len`-item rows
/// over dense item numbers, with counts.
struct Level {
    len: usize,
    sets: Vec<u32>,
    counts: Vec<usize>,
}

impl Level {
    fn count(&self) -> usize {
        self.counts.len()
    }

    fn set(&self, i: usize) -> &[u32] {
        &self.sets[i * self.len..(i + 1) * self.len]
    }

    /// The count of `set`, if frequent.
    fn find(&self, set: &[u32]) -> Option<usize> {
        let (mut lo, mut hi) = (0, self.count());
        while lo < hi {
            let mid = (lo + hi) / 2;
            match self.set(mid).cmp(set) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(self.counts[mid]),
            }
        }
        None
    }
}

impl Apriori {
    /// Minimum support 0.01, minimum confidence 0.5, rules of at most 3
    /// items, all rules kept (mimir's defaults).
    pub fn new() -> Self {
        Self {
            min_support: 0.01,
            min_confidence: 0.5,
            max_len: 3,
            top: 0,
        }
    }

    /// The least share of baskets, in `(0, 1]`, a set must appear in.
    pub fn min_support(mut self, s: f64) -> Self {
        self.min_support = s;
        self
    }

    /// The least confidence, in `[0, 1]`, a rule must have.
    pub fn min_confidence(mut self, c: f64) -> Self {
        self.min_confidence = c;
        self
    }

    /// The most items in a set, both sides of a rule together (at least 2).
    pub fn max_len(mut self, n: usize) -> Self {
        self.max_len = n;
        self
    }

    /// Keeps only the `n` rules of highest lift (0 keeps all).
    pub fn top(mut self, n: usize) -> Self {
        self.top = n;
        self
    }

    /// Mines the baskets.
    pub fn fit<B: AsRef<[u32]> + Sync>(&self, baskets: &[B]) -> Result<Mined> {
        if !(self.min_support > 0.0 && self.min_support <= 1.0) {
            return Err(StatError::InvalidParameter("min_support must be in (0, 1]"));
        }
        if !(0.0..=1.0).contains(&self.min_confidence) {
            return Err(StatError::InvalidParameter(
                "min_confidence must be in [0, 1]",
            ));
        }
        if self.max_len < 2 {
            return Err(StatError::InvalidParameter("max_len must be >= 2"));
        }
        if baskets.is_empty() {
            return Err(StatError::EmptyInput);
        }
        let n = baskets.len();
        let min_count = ((self.min_support * n as f64 + 0.999_999) as usize).max(1);
        // Single items.
        let max_id = baskets
            .iter()
            .flat_map(|b| b.as_ref().iter().copied())
            .max()
            .unwrap_or(0) as usize;
        let mut single = try_vec(max_id + 1, 0usize)?;
        let mut last = try_vec(max_id + 1, usize::MAX)?;
        for (bi, b) in baskets.iter().enumerate() {
            for &it in b.as_ref() {
                let it = it as usize;
                if last[it] != bi {
                    last[it] = bi;
                    single[it] += 1;
                }
            }
        }
        drop(last);
        // Frequent items, renumbered densely in id order.
        let ids: Vec<u32> = (0..=max_id as u32)
            .filter(|&i| single[i as usize] >= min_count)
            .collect();
        let mut dense = try_vec(max_id + 1, u32::MAX)?;
        for (d, &id) in ids.iter().enumerate() {
            dense[id as usize] = d as u32;
        }
        let f = ids.len();
        // Each basket as sorted, deduplicated dense items, in CSR.
        let mut start = try_vec(n + 1, 0usize)?;
        let mut items: Vec<u32> = Vec::new();
        for (bi, b) in baskets.iter().enumerate() {
            let s = items.len();
            items.extend(
                b.as_ref()
                    .iter()
                    .map(|&i| dense[i as usize])
                    .filter(|&d| d != u32::MAX),
            );
            items[s..].sort_unstable();
            let mut w = s;
            for r in s..items.len() {
                if r == s || items[r] != items[w - 1] {
                    items[w] = items[r];
                    w += 1;
                }
            }
            items.truncate(w);
            start[bi + 1] = items.len();
        }
        let basket = |b: usize| &items[start[b]..start[b + 1]];
        let mut levels = vec![Level {
            len: 1,
            sets: (0..f as u32).collect(),
            counts: ids.iter().map(|&id| single[id as usize]).collect(),
        }];
        // Pairs: a triangular count array over the frequent items.
        if f >= 2 && self.max_len >= 2 {
            let pairs = f * (f - 1) / 2;
            let tri = |a: usize, b: usize| a * (2 * f - a - 1) / 2 + (b - a - 1);
            let count = par::block_count(n, pairs);
            let mut states = Vec::with_capacity(count);
            for _ in 0..count {
                states.push(try_vec(pairs, 0u32)?);
            }
            par::blocks(&mut states, n, 16, |range, c| {
                for bi in range {
                    let b = basket(bi);
                    for (x, &a) in b.iter().enumerate() {
                        for &bb in &b[x + 1..] {
                            c[tri(a as usize, bb as usize)] += 1;
                        }
                    }
                }
            });
            let mut level = Level {
                len: 2,
                sets: Vec::new(),
                counts: Vec::new(),
            };
            for a in 0..f {
                for b in a + 1..f {
                    let c: usize = states.iter().map(|s| s[tri(a, b)] as usize).sum();
                    if c >= min_count {
                        level.sets.extend([a as u32, b as u32]);
                        level.counts.push(c);
                    }
                }
            }
            levels.push(level);
        }
        // Larger sets: join sets sharing all but their last item, keep
        // candidates whose every subset is frequent, then count.
        let mut size = 3;
        while size <= self.max_len && levels.len() == size - 1 {
            let prev = &levels[size - 2];
            if prev.count() < 2 {
                break;
            }
            let mut cand: Vec<u32> = Vec::new();
            let mut sub = Vec::with_capacity(size);
            for i in 0..prev.count() {
                let a = prev.set(i);
                for j in i + 1..prev.count() {
                    let b = prev.set(j);
                    if a[..size - 2] != b[..size - 2] {
                        break;
                    }
                    let start_len = cand.len();
                    cand.extend_from_slice(a);
                    cand.push(b[size - 2]);
                    let c = &cand[start_len..];
                    let all = (0..size - 2).all(|drop| {
                        sub.clear();
                        sub.extend(
                            c.iter()
                                .enumerate()
                                .filter(|&(p, _)| p != drop)
                                .map(|(_, &v)| v),
                        );
                        prev.find(&sub).is_some()
                    });
                    if !all {
                        cand.truncate(start_len);
                    }
                }
            }
            let nc = cand.len() / size;
            if nc == 0 {
                break;
            }
            let count = par::block_count(n, nc);
            let mut states = Vec::with_capacity(count);
            for _ in 0..count {
                states.push(try_vec(nc, 0u32)?);
            }
            let cand_ref = &cand;
            par::blocks(&mut states, n, 64, |range, c| {
                for bi in range {
                    let b = basket(bi);
                    if b.len() >= size {
                        count_subsets(b, size, cand_ref, 0, 0, 0, nc, c);
                    }
                }
            });
            let mut level = Level {
                len: size,
                sets: Vec::new(),
                counts: Vec::new(),
            };
            for ci in 0..nc {
                let c: usize = states.iter().map(|s| s[ci] as usize).sum();
                if c >= min_count {
                    level
                        .sets
                        .extend_from_slice(&cand[ci * size..(ci + 1) * size]);
                    level.counts.push(c);
                }
            }
            if level.count() == 0 {
                break;
            }
            levels.push(level);
            size += 1;
        }
        // Rules: every item of every frequent set of 2 or more as the
        // consequent.
        let nf = n as f64;
        let mut rules = Vec::new();
        let mut ante = Vec::new();
        for lv in &levels[1..] {
            let below = &levels[lv.len - 2];
            for si in 0..lv.count() {
                let set = lv.set(si);
                let cnt = lv.counts[si];
                for (x, &then) in set.iter().enumerate() {
                    ante.clear();
                    ante.extend(
                        set.iter()
                            .enumerate()
                            .filter(|&(p, _)| p != x)
                            .map(|(_, &v)| v),
                    );
                    let Some(ante_count) = below.find(&ante) else {
                        continue;
                    };
                    let conf = cnt as f64 / ante_count as f64;
                    if conf < self.min_confidence {
                        continue;
                    }
                    let then_support = levels[0].counts[then as usize] as f64 / nf;
                    rules.push(Rule {
                        antecedent: ante.iter().map(|&d| ids[d as usize]).collect(),
                        consequent: ids[then as usize],
                        support: cnt as f64 / nf,
                        confidence: conf,
                        lift: conf / then_support,
                        count: cnt,
                    });
                }
            }
        }
        rules.sort_by(|a, b| {
            b.lift
                .total_cmp(&a.lift)
                .then(b.support.total_cmp(&a.support))
                .then_with(|| a.antecedent.cmp(&b.antecedent))
                .then(a.consequent.cmp(&b.consequent))
        });
        if self.top > 0 {
            rules.truncate(self.top);
        }
        let mut itemsets = Vec::new();
        for lv in &levels {
            for si in 0..lv.count() {
                itemsets.push((
                    lv.set(si).iter().map(|&d| ids[d as usize]).collect(),
                    lv.counts[si],
                ));
            }
        }
        Ok(Mined {
            itemsets,
            rules,
            baskets: n,
        })
    }
}

/// Counts the candidates (sorted rows of `size`, `cand[lo..hi]` sharing
/// the first `depth` items chosen so far) that are subsets of `basket`,
/// choosing the next item from `basket[from..]`. Prunes as soon as no
/// candidate has the chosen prefix.
#[allow(clippy::too_many_arguments)]
fn count_subsets(
    basket: &[u32],
    size: usize,
    cand: &[u32],
    depth: usize,
    from: usize,
    lo: usize,
    hi: usize,
    counts: &mut [u32],
) {
    let at = |c: usize| cand[c * size + depth];
    let mut lo = lo;
    for p in from..=basket.len() - (size - depth) {
        let item = basket[p];
        // Candidates in lo..hi are sorted by their item at `depth`.
        let mut a = lo;
        let mut b = hi;
        while a < b {
            let m = (a + b) / 2;
            if at(m) < item {
                a = m + 1;
            } else {
                b = m;
            }
        }
        let first = a;
        let mut b = hi;
        let mut a2 = first;
        while a2 < b {
            let m = (a2 + b) / 2;
            if at(m) <= item {
                a2 = m + 1;
            } else {
                b = m;
            }
        }
        let end = a2;
        if first < end {
            if depth + 1 == size {
                counts[first] += 1;
            } else {
                count_subsets(basket, size, cand, depth + 1, p + 1, first, end, counts);
            }
        }
        lo = end;
        if lo >= hi {
            break;
        }
    }
}

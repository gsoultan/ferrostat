//! Trees as `.mim` files, and back.
//!
//! The tables are those of mimir's tree models: all trees' nodes one after
//! the other, a leaf leading to itself. The graph can't follow a row from
//! node to node, for the format gathers the same columns for every row.
//! Instead it asks every split of a level at once and passes on, from a
//! level to the next, whether a row is at each node; what a row gets is the
//! sum over the nodes of their values, times whether it is there. That takes
//! as long as there are nodes, for any depth. Rows are columns meanwhile, so
//! that what is gathered lies in one piece.

use super::boost::{Booster, FittedGradientBoostingClassifier, FittedGradientBoostingRegressor};
use super::decision::{
    FittedDecisionTreeClassifier, FittedDecisionTreeRegressor, FittedRandomForestClassifier,
    FittedRandomForestRegressor,
};
use super::grow::{CatSet, Node, Tree, LEAF, NO_SET};
use super::isolation::FittedIsolationForest;
use super::linear::{Lines, Term};
use super::Json;
use crate::error::{Result, StatError};
use crate::ml::saved::{below, Builder, Describe, Restore, Tables, DAMAGED, OTHER, V};
use crate::model::Model;
use mim::{DType, Opcode};
use std::fmt::Write;

/// Trees whose levels are asked together have about this many nodes: enough
/// that the work is not in starting operations, and few enough that what
/// a row needs stays small.
const TOGETHER: usize = 8192;

const LARGE: StatError = StatError::Unsupported("more than 2^31 nodes in a file");

const EMPTY: StatError = StatError::Unsupported("a file of a model without a tree");

/// Where a tree's leaves of one value add it: to all outputs.
const ALL: usize = usize::MAX;

/// What turns the sums of the trees' values into the answer.
#[derive(Clone, Copy, PartialEq)]
enum Link {
    Identity,
    Sigmoid,
    Softmax,
    Exp,
    /// 2 to minus the sum, as isolation forests score rows.
    Isolation,
}

impl Link {
    fn name(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Sigmoid => "sigmoid",
            Self::Softmax => "softmax",
            Self::Exp => "exp",
            Self::Isolation => "isolation",
        }
    }
}

/// Trees and what they add up to.
struct Grove<'a> {
    trees: Vec<&'a Tree>,
    /// The output that each tree is of, or [`ALL`].
    of: Vec<usize>,
    /// What the values are multiplied by.
    scale: f64,
    base: &'a [f64],
    features: usize,
    outputs: usize,
    /// 0 for a regression.
    classes: usize,
    link: Link,
    importances: &'a [f64],
    /// What else goes into the shape.
    more: String,
}

fn i(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| LARGE)
}

/// The tables of the nodes of all trees.
#[derive(Default)]
struct Nodes {
    roots: Vec<i32>,
    feature: Vec<i32>,
    threshold: Vec<f64>,
    left: Vec<i32>,
    right: Vec<i32>,
    missing: Vec<i32>,
    value: Vec<f64>,
    /// Of category splits: where the set starts in `slots`, and its size.
    offset: Vec<i32>,
    size: Vec<i32>,
    slots: Vec<i32>,
    /// The columns of categories, as the first feature and the width, and
    /// the codes that sets of each go up to.
    cats: Vec<(u32, u32, usize)>,
    depth: usize,
}

impl Nodes {
    fn of(g: &Grove<'_>) -> Result<Self> {
        let k = g.outputs;
        let mut out = Self::default();
        for (t, &class) in g.trees.iter().zip(&g.of) {
            let first = out.feature.len();
            out.roots.push(i(first)?);
            out.depth = out.depth.max(t.depth());
            for (at, n) in t.nodes.iter().enumerate() {
                let own = i(first + at)?;
                let from = out.value.len();
                out.value.resize(from + k, 0.0);
                if n.feature == LEAF {
                    out.push(0, 0.0, own, own, own);
                    let to = out.value.get_mut(from..).unwrap_or(&mut []);
                    let values = t.values(n.left as usize);
                    match values {
                        [v] if class != ALL => {
                            to.iter_mut().skip(class).take(1).for_each(|o| *o = *v);
                        }
                        _ => to.iter_mut().zip(values).for_each(|(o, v)| *o = *v),
                    }
                    to.iter_mut().for_each(|o| *o *= g.scale);
                    continue;
                }
                let left = i(first + n.left as usize)?;
                let right = i(first + n.right as usize)?;
                let missing = if n.miss_left { left } else { right };
                match t.sets.get(usize::from(n.set)) {
                    Some(set) if n.set != NO_SET => {
                        let column = out.column(n.feature, set);
                        out.push(i(g.features + column)?, 0.0, left, right, missing);
                        let (start, size) = (i(out.slots.len())?, 64 * set.bits.len());
                        (out.slots).extend((0..size).map(|c| i32::from(set.has(c))));
                        if let (Some(o), Some(s)) = (out.offset.last_mut(), out.size.last_mut()) {
                            (*o, *s) = (start, i(size)?);
                        }
                    }
                    _ => out.push(
                        i(n.feature as usize)?,
                        below(n.threshold.clamp(-f64::from(f32::MAX), f64::from(f32::MAX))),
                        left,
                        right,
                        missing,
                    ),
                }
            }
        }
        Ok(out)
    }

    fn push(&mut self, feature: i32, threshold: f64, left: i32, right: i32, missing: i32) {
        self.feature.push(feature);
        self.threshold.push(threshold);
        self.left.push(left);
        self.right.push(right);
        self.missing.push(missing);
        self.offset.push(0);
        self.size.push(0);
    }

    /// The column of categories that `set` is of.
    fn column(&mut self, feature: u32, set: &CatSet) -> usize {
        let size = 64 * set.bits.len();
        let same = |c: &(u32, u32, usize)| c.0 == feature && c.1 == set.width;
        let at = self.cats.iter().position(same).unwrap_or_else(|| {
            self.cats.push((feature, set.width, 0));
            self.cats.len() - 1
        });
        if let Some(c) = self.cats.get_mut(at) {
            c.2 = c.2.max(size);
        }
        at
    }
}

/// One level of some trees: the nodes, and the places among them of those
/// that split: on amounts, then on categories.
struct Level {
    nodes: std::ops::Range<usize>,
    splits: std::ops::Range<usize>,
    /// The splits on categories, by their place among all of those.
    sets: std::ops::Range<usize>,
    terms: std::ops::Range<usize>,
    leaves: bool,
}

/// The order in which the graph goes through the nodes.
#[derive(Default)]
struct Walk {
    /// Levels by group of trees.
    groups: Vec<Vec<Level>>,
    nodes: Vec<i32>,
    splits: Vec<i32>,
    /// The nodes that split on categories.
    sets: Vec<usize>,
    /// Each term of a line, its leaf's node and place in the level, and the
    /// output it adds to.
    terms: Vec<(Term, i32, i32, usize)>,
}

impl Walk {
    fn of(g: &Grove<'_>, t: &Nodes) -> Result<Self> {
        let mut out = Self::default();
        let mut start = 0;
        while start < g.trees.len() {
            let mut end = start;
            let mut many = 0;
            while let Some(t) = g.trees.get(end) {
                many += t.nodes.len();
                if end > start && many > TOGETHER {
                    break;
                }
                end += 1;
            }
            let group = out.group(g, t, start..end)?;
            out.groups.push(group);
            start = end;
        }
        Ok(out)
    }

    fn group(
        &mut self,
        g: &Grove<'_>,
        t: &Nodes,
        trees: std::ops::Range<usize>,
    ) -> Result<Vec<Level>> {
        let mut levels = Vec::new();
        // The tree and the node in it.
        let mut now: Vec<(usize, u32)> = trees.map(|t| (t, 0)).collect();
        while !now.is_empty() {
            let from = (
                self.nodes.len(),
                self.splits.len(),
                self.sets.len(),
                self.terms.len(),
            );
            let (mut amounts, mut sets) = (Vec::new(), Vec::new());
            let mut leaves = false;
            for (place, &(tree, at)) in now.iter().enumerate() {
                let (Some(tr), Some(&root)) = (g.trees.get(tree), t.roots.get(tree)) else {
                    continue;
                };
                let Some(n) = tr.nodes.get(at as usize) else {
                    continue;
                };
                let node = root + i(at as usize)?;
                self.nodes.push(node);
                if n.feature != LEAF {
                    let split = (place, tree, n.left, n.right);
                    if n.set == NO_SET {
                        amounts.push(split);
                    } else {
                        self.sets.push(node as usize);
                        sets.push(split);
                    }
                    continue;
                }
                leaves = true;
                if let Some(lines) = &tr.lines {
                    let class = g.of.get(tree).map_or(0, |&c| if c == ALL { 0 } else { c });
                    for term in lines.terms(n.left as usize) {
                        self.terms.push((*term, node, i(place)?, class));
                    }
                }
            }
            amounts.append(&mut sets);
            now.clear();
            for &(place, tree, left, _) in &amounts {
                self.splits.push(i(place)?);
                now.push((tree, left));
            }
            now.extend(amounts.iter().map(|&(_, tree, _, right)| (tree, right)));
            levels.push(Level {
                nodes: from.0..self.nodes.len(),
                splits: from.1..self.splits.len(),
                sets: from.2..self.sets.len(),
                terms: from.3..self.terms.len(),
                leaves,
            });
        }
        Ok(levels)
    }
}

/// The tables of the lines' terms in the graph.
struct TermTables {
    feature: V,
    at: V,
    slope: V,
    middle: V,
    low: V,
    high: V,
    none: V,
}

/// The tables in the graph.
struct NodeTables {
    feature: V,
    threshold: V,
    right: V,
    missing: V,
    value: V,
    nodes: V,
    splits: V,
    /// The columns that the codes are compared in, the codes, and the sets.
    cats: Option<[V; 3]>,
    terms: Option<TermTables>,
}

impl Grove<'_> {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let t = Nodes::of(self)?;
        let walk = Walk::of(self, &t)?;
        if !walk.terms.is_empty() {
            // mimir would read the trees and not see the lines.
            b.own();
        }
        b.shape(self.shape(&t));
        let input = b.input(self.features)?;
        let tables = self.tables(b, &t, &walk)?;
        let x = b.permute(input, &[1, 0])?;
        let x = codes(b, x, &t)?;
        let ones = match tables.cats {
            None => None,
            Some([columns, codes, _]) => {
                let v = b.take(x, columns)?;
                let same = b.two(Opcode::CMPEQ, v, codes)?;
                Some(b.cast(same, DType::F32)?)
            }
        };
        let mut sum = None;
        for group in &walk.groups {
            let roots = group.first().map_or(0, |l| l.nodes.len());
            let mut here = b.fill(1.0, roots)?;
            for level in group {
                sum = add(b, &tables, level, [x, here], sum)?;
                if !level.splits.is_empty() {
                    here = split(b, &tables, level, [x, here], ones)?;
                }
            }
        }
        let sum = b.permute(sum.ok_or(EMPTY)?, &[1, 0])?;
        let base = self.base.iter().copied();
        let base = b.floats("Base", &[1, self.outputs], base)?;
        let sum = b.two(Opcode::ADD, sum, base)?;
        match self.link {
            Link::Identity if self.classes > 0 => b.shares(sum),
            Link::Identity => b.output("output", sum),
            Link::Sigmoid => b.odds(sum),
            Link::Softmax => b.classes(sum),
            Link::Exp => {
                let y = b.call("exp", &[sum], &[-1, 1], Vec::new())?;
                b.output("output", y)
            }
            Link::Isolation => {
                let sum = b.one(Opcode::NEG, sum)?;
                let y = b.one(Opcode::EXP2, sum)?;
                b.output("output", y)
            }
        }
    }

    fn shape(&self, t: &Nodes) -> String {
        let mut cats = String::new();
        for (j, &(feature, width, _)) in t.cats.iter().enumerate() {
            let comma = if j > 0 { "," } else { "" };
            let _ = write!(cats, r#"{comma}{{"feature":{feature},"width":{width}}}"#);
        }
        if !cats.is_empty() {
            cats = format!(r#","Categories":[{cats}],"CatSlots":{}"#, t.slots.len());
        }
        format!(
            r#"{{"Trees":{},"Nodes":{},"Depth":{},"Features":{},"Outputs":{},"Classes":{},"Link":"{}"{cats}{}}}"#,
            self.trees.len(),
            t.feature.len(),
            t.depth,
            self.features,
            self.outputs,
            self.classes,
            self.link.name(),
            self.more,
        )
    }

    fn tables(&self, b: &mut Builder, t: &Nodes, walk: &Walk) -> Result<NodeTables> {
        let n = t.feature.len();
        let ints = |b: &mut Builder, name, v: &[i32]| b.ints(name, &[v.len()], v.iter().copied());
        ints(b, "Roots", &t.roots)?;
        ints(b, "Left", &t.left)?;
        b.floats(
            "Importance",
            &[self.importances.len()],
            self.importances.iter().copied(),
        )?;
        let value = b.floats("Value", &[n * self.outputs], t.value.iter().copied())?;
        let k = i64::try_from(self.outputs).map_err(|_| LARGE)?;
        let cats = if t.cats.is_empty() {
            None
        } else {
            ints(b, "Cat.Offset", &t.offset)?;
            ints(b, "Cat.Size", &t.size)?;
            ints(b, "Cat.Left", &t.slots)?;
            Some(self.sets(b, t, walk)?)
        };
        Ok(NodeTables {
            feature: ints(b, "Feature", &t.feature)?,
            threshold: b.floats("Threshold", &[n], t.threshold.iter().copied())?,
            right: ints(b, "Right", &t.right)?,
            missing: ints(b, "Missing", &t.missing)?,
            value: b.reshape(value, &[i64::from(i(n)?), k])?,
            nodes: ints(b, "Walk.Nodes", &walk.nodes)?,
            splits: if walk.splits.is_empty() {
                // Trees of a leaf each: no level reads it.
                value
            } else {
                ints(b, "Walk.Splits", &walk.splits)?
            },
            cats,
            terms: self.terms(b, walk)?,
        })
    }

    /// The tables of category splits: of all columns' codes one after the
    /// other, the column, the code, and by split whether its set has it.
    fn sets(&self, b: &mut Builder, t: &Nodes, walk: &Walk) -> Result<[V; 3]> {
        let mut starts = Vec::new();
        let (mut columns, mut codes) = (Vec::new(), Vec::new());
        for (j, c) in t.cats.iter().enumerate() {
            starts.push(codes.len());
            columns.extend(std::iter::repeat_n(i(self.features + j)?, c.2));
            codes.extend((0..c.2).map(|c| c as f64));
        }
        let wide = codes.len();
        let mut sets = Vec::new();
        for &node in &walk.sets {
            let from = sets.len();
            sets.resize(from + wide, 0u8);
            let get = |v: &[i32]| v.get(node).copied().unwrap_or(0) as usize;
            let start = starts.get(get(&t.feature).saturating_sub(self.features));
            let to = sets.iter_mut().skip(from + start.copied().unwrap_or(0));
            let set = t.slots.iter().skip(get(&t.offset)).take(get(&t.size));
            to.zip(set).for_each(|(o, &v)| *o = u8::from(v != 0));
        }
        Ok([
            b.ints("Walk.Columns", &[wide], columns)?,
            b.floats("Walk.Codes", &[wide, 1], codes)?,
            b.flags("Walk.Sets", &[walk.sets.len(), wide], sets)?,
        ])
    }

    fn terms(&self, b: &mut Builder, walk: &Walk) -> Result<Option<TermTables>> {
        let n = walk.terms.len();
        if n == 0 {
            return Ok(None);
        }
        let mut floats = |name, get: fn(&Term) -> f64| {
            let most = f64::from(f32::MAX);
            let data = walk.terms.iter().map(|t| get(&t.0).clamp(-most, most));
            b.floats(name, &[n, 1], data)
        };
        let middle = floats("Lines.Middle", |t| t.mid)?;
        let low = floats("Lines.Low", |t| t.lo)?;
        let high = floats("Lines.High", |t| t.hi)?;
        let none = floats("Lines.None", |t| t.none)?;
        let mut slopes = vec![0.0; n * self.outputs];
        for (s, t) in slopes.chunks_exact_mut(self.outputs).zip(&walk.terms) {
            s.iter_mut()
                .skip(t.3)
                .take(1)
                .for_each(|s| *s = t.0.slope * self.scale);
        }
        b.ints("Lines.Node", &[n], walk.terms.iter().map(|t| t.1))?;
        let mut features = Vec::with_capacity(n);
        for t in &walk.terms {
            features.push(i(t.0.feature as usize)?);
        }
        Ok(Some(TermTables {
            feature: b.ints("Lines.Feature", &[n], features)?,
            at: b.ints("Lines.At", &[n], walk.terms.iter().map(|t| t.2))?,
            slope: b.floats("Lines.Slope", &[n, self.outputs], slopes)?,
            middle,
            low,
            high,
            none,
        }))
    }
}

/// `sum`, `[outputs, rows]`, and what the leaves of a level add.
fn add(
    b: &mut Builder,
    t: &NodeTables,
    level: &Level,
    [x, here]: [V; 2],
    sum: Option<V>,
) -> Result<Option<V>> {
    if !level.leaves {
        return Ok(sum);
    }
    let nodes = b.part(t.nodes, level.nodes.start, level.nodes.end)?;
    let values = b.take(t.value, nodes)?;
    let values = b.permute(values, &[1, 0])?;
    let mut all = b.product(values, here)?;
    if let Some(sum) = sum {
        all = b.two(Opcode::ADD, sum, all)?;
    }
    let (Some(lines), false) = (&t.terms, level.terms.is_empty()) else {
        return Ok(Some(all));
    };
    let mut part = |v| b.part(v, level.terms.start, level.terms.end);
    let (middle, none) = (part(lines.middle)?, part(lines.none)?);
    let (low, high) = (part(lines.low)?, part(lines.high)?);
    let (feature, at, slope) = (part(lines.feature)?, part(lines.at)?, part(lines.slope)?);
    let v = b.take(x, feature)?;
    let there = b.two(Opcode::CMPEQ, v, v)?;
    let kept = b.two(Opcode::MAX, v, low)?;
    let less = b.two(Opcode::CMPLT, kept, high)?;
    let kept = b.choose(less, kept, high)?;
    let v = b.choose(there, kept, none)?;
    let v = b.less(v, middle)?;
    let here = b.take(here, at)?;
    let v = b.two(Opcode::MUL, v, here)?;
    let slope = b.permute(slope, &[1, 0])?;
    let more = b.product(slope, v)?;
    b.two(Opcode::ADD, all, more).map(Some)
}

/// The features, `[features, rows]`, and after them the codes of each column
/// of categories, or NaN.
fn codes(b: &mut Builder, input: V, t: &Nodes) -> Result<V> {
    let mut x = input;
    for (j, &(feature, width, _)) in t.cats.iter().enumerate() {
        let wide = width.max(1) as usize;
        let columns = (0..wide).map(|c| i(feature as usize + c));
        let columns = columns.collect::<Result<Vec<_>>>()?;
        let at = b.ints(&format!("Walk.Column{j}"), &[wide], columns)?;
        let mut v = b.take(input, at)?;
        if width > 0 {
            // The first that is set: of those set, the one with the most
            // columns from it on.
            let half = b.number(0.5, 2)?;
            let set = b.two(Opcode::CMPLT, half, v)?;
            let set = b.cast(set, DType::F32)?;
            let left = (0..wide).map(|c| (wide - c) as f64);
            let left = b.floats(&format!("Walk.Left{j}"), &[wide, 1], left)?;
            let left = b.two(Opcode::MUL, set, left)?;
            let left = b.reduce(left, true, 0)?;
            let all = b.number(wide as f64, 2)?;
            let code = b.less(all, left)?;
            let any = b.two(Opcode::CMPLT, half, left)?;
            let nan = b.number(f64::NAN, 2)?;
            v = b.choose(any, code, nan)?;
        }
        x = b.after(x, v)?;
    }
    Ok(x)
}

/// Whether each row is at each node of the level below `level`.
fn split(
    b: &mut Builder,
    t: &NodeTables,
    level: &Level,
    [x, here]: [V; 2],
    ones: Option<V>,
) -> Result<V> {
    let nodes = b.part(t.nodes, level.nodes.start, level.nodes.end)?;
    let at = b.part(t.splits, level.splits.start, level.splits.end)?;
    let nodes = b.take(nodes, at)?;
    let feature = b.take(t.feature, nodes)?;
    let v = b.take(x, feature)?;
    let count = level.splits.len();
    let amounts = count - level.sets.len();
    let one = |n| Ok::<_, StatError>([i64::from(i(n)?), 1]);
    // What is above the threshold goes right, and what no set has.
    let mut right = None;
    if amounts > 0 {
        let first = b.part(nodes, 0, amounts)?;
        let threshold = b.take(t.threshold, first)?;
        let threshold = b.reshape(threshold, &one(amounts)?)?;
        let v = if amounts == count {
            v
        } else {
            let feature = b.part(feature, 0, amounts)?;
            b.take(x, feature)?
        };
        let above = b.two(Opcode::CMPLT, threshold, v)?;
        right = Some(b.cast(above, DType::F32)?);
    }
    if let (Some([_, _, sets]), Some(ones), false) = (t.cats, ones, level.sets.is_empty()) {
        let sets = b.part(sets, level.sets.start, level.sets.end)?;
        let sets = b.cast(sets, DType::F32)?;
        let has = b.product(sets, ones)?;
        let every = b.number(1.0, 2)?;
        let not = b.less(every, has)?;
        right = Some(match right {
            None => not,
            Some(r) => b.after(r, not)?,
        });
    }
    let right = right.ok_or(OTHER)?;
    let (to, missing) = (b.take(t.right, nodes)?, b.take(t.missing, nodes)?);
    let missing = b.two(Opcode::CMPEQ, to, missing)?;
    let missing = b.cast(missing, DType::F32)?;
    let missing = b.reshape(missing, &one(count)?)?;
    let there = b.two(Opcode::CMPEQ, v, v)?;
    let right = b.choose(there, right, missing)?;
    let here = b.take(here, at)?;
    let right = b.two(Opcode::MUL, here, right)?;
    let left = b.less(here, right)?;
    b.after(left, right)
}

/// What a file of trees holds.
struct Read {
    trees: Vec<Tree>,
    /// The output that each tree's lines add to, if it has any.
    lined: Vec<Option<usize>>,
    base: Vec<f64>,
    features: usize,
    outputs: usize,
    classes: usize,
    link: Link,
    importances: Vec<f64>,
    /// The score that anomalies are below, which mimir's files don't have.
    offset: Option<f64>,
}

impl Read {
    fn of(model: &Model) -> Result<Self> {
        let t = Tables::of(model, "Threshold")?;
        let [trees, nodes, features, outputs, classes] =
            ["Trees", "Nodes", "Features", "Outputs", "Classes"].map(|k| t.size(k));
        let (count, n, features) = (trees?, nodes?, features?);
        let (k, classes) = (outputs?, classes?);
        let link = match t.text("Link") {
            "identity" => Link::Identity,
            "sigmoid" => Link::Sigmoid,
            "softmax" => Link::Softmax,
            "exp" => Link::Exp,
            "isolation" => Link::Isolation,
            _ => return Err(OTHER),
        };
        if count == 0 || n == 0 || features == 0 || k == 0 {
            return Err(DAMAGED);
        }
        let mut cats = Vec::new();
        for c in t.list("Categories") {
            let get = |key| c.get(key).and_then(Json::whole);
            let (f, w) = (get("feature").ok_or(DAMAGED)?, get("width").unwrap_or(0));
            if w > 255 || f.checked_add(w.max(1)).is_none_or(|end| end > features) {
                return Err(DAMAGED);
            }
            cats.push((f, w));
        }
        let (mut offset, mut size, mut slots) = (Vec::new(), Vec::new(), Vec::new());
        if !cats.is_empty() {
            offset = t.ints("Cat.Offset", n)?;
            size = t.ints("Cat.Size", n)?;
            slots = t.ints("Cat.Left", t.size("CatSlots")?.max(1))?;
        }
        let table = Rows {
            feature: t.ints("Feature", n)?,
            threshold: t.floats("Threshold", n)?,
            left: t.ints("Left", n)?,
            right: t.ints("Right", n)?,
            missing: t.ints("Missing", n)?,
            value: t.floats("Value", n.checked_mul(k).ok_or(DAMAGED)?)?,
            outputs: k,
            features,
            cats,
            offset,
            size,
            slots,
            lines: Lined::of(&t, n, k, features)?,
        };
        let mut starts = Vec::with_capacity(count + 1);
        for r in t.ints("Roots", count)? {
            starts.push(usize::try_from(r).map_err(|_| DAMAGED)?);
        }
        starts.push(n);
        let (mut trees, mut lined) = (Vec::new(), Vec::new());
        for w in starts.windows(2) {
            if let [a, b] = *w {
                let (tree, class) = table.tree(a, b)?;
                trees.push(tree);
                lined.push(class);
            }
        }
        let mut importances = t.floats("Importance", features).unwrap_or_default();
        importances.resize(features, 0.0);
        Ok(Self {
            trees,
            lined,
            base: t.floats("Base", k)?,
            features,
            outputs: k,
            classes,
            link,
            importances,
            offset: t.number("Offset"),
        })
    }

    /// The trees of a forest, whose mean is the answer.
    fn mean(mut self, classes: bool) -> Result<Self> {
        let right = if classes {
            self.classes == self.outputs && self.classes > 1
        } else {
            self.classes == 0 && self.outputs == 1
        };
        let plain = self.trees.iter().all(|t| t.lines.is_none());
        if self.link != Link::Identity || !right || !plain {
            return Err(OTHER);
        }
        // What a boosted model starts from is each tree's in equal parts.
        let many = self.trees.len() as f64;
        for t in &mut self.trees {
            for v in t.values.chunks_exact_mut(self.outputs) {
                for (v, b) in v.iter_mut().zip(&self.base) {
                    *v = *v * many + b;
                }
            }
        }
        Ok(self)
    }

    fn booster(mut self) -> Result<Booster> {
        let k = self.outputs;
        let mut groups = None;
        if k > 1 {
            // Trees that each speak of one class answer sooner as such.
            let lined = self.lined.iter().enumerate();
            let of: Option<Vec<usize>> = (self.trees.iter().zip(lined))
                // A tree that says nothing says it of the class whose turn
                // it is.
                .map(|(t, (j, &l))| only(t, k, l).map(|c| c.unwrap_or(j % k)))
                .collect();
            if let Some(of) = of {
                for (t, &class) in self.trees.iter_mut().zip(&of) {
                    let nodes = std::mem::take(&mut t.nodes);
                    let values = t.values.chunks_exact(k);
                    let values = values.filter_map(|v| v.get(class).copied()).collect();
                    let (sets, lines) = (std::mem::take(&mut t.sets), t.lines.take());
                    *t = Tree::new(nodes, values, 1, sets);
                    t.lines = lines;
                }
                let turns = of.iter().enumerate().all(|(j, &c)| j % k == c);
                if !turns || of.len() % k != 0 {
                    groups = Some(of.iter().map(|&c| c as u32).collect());
                }
            }
        }
        let vector = self.trees.iter().any(|t| t.width > 1);
        if vector && self.trees.iter().any(|t| t.lines.is_some()) {
            return Err(DAMAGED);
        }
        let rounds = if vector || k == 1 {
            self.trees.len()
        } else {
            self.trees.len() / k
        };
        Ok(Booster {
            trees: self.trees,
            base: self.base,
            outputs: k,
            n_features: self.features,
            importances: self.importances,
            best_round: rounds.saturating_sub(1),
            groups,
            vector,
        })
    }
}

/// The one class that a tree's lines and all of its values are of, if they
/// are of any; `None` if they are of several.
#[allow(clippy::option_option)]
fn only(t: &Tree, k: usize, lined: Option<usize>) -> Option<Option<usize>> {
    let mut class = lined;
    for v in t.values.chunks_exact(k) {
        for (c, _) in v.iter().enumerate().filter(|(_, v)| **v != 0.0) {
            if *class.get_or_insert(c) != c {
                return None;
            }
        }
    }
    Some(class)
}

/// The tables of the nodes in a file.
struct Rows {
    feature: Vec<i32>,
    threshold: Vec<f64>,
    left: Vec<i32>,
    right: Vec<i32>,
    missing: Vec<i32>,
    value: Vec<f64>,
    outputs: usize,
    features: usize,
    cats: Vec<(usize, usize)>,
    offset: Vec<i32>,
    size: Vec<i32>,
    slots: Vec<i32>,
    lines: Option<Lined>,
}

fn at<T: Copy>(v: &[T], i: usize) -> Result<T> {
    v.get(i).copied().ok_or(DAMAGED)
}

impl Rows {
    /// The tree of nodes `from..to`, and the output its lines add to.
    fn tree(&self, from: usize, to: usize) -> Result<(Tree, Option<usize>)> {
        if from >= to || to > self.feature.len() {
            return Err(DAMAGED);
        }
        let k = self.outputs;
        let (mut nodes, mut values) = (Vec::with_capacity(to - from), Vec::new());
        let mut sets = Vec::new();
        let (mut starts, mut terms) = (vec![0u32], Vec::new());
        let mut class = None;
        // Every node but the root is below one other.
        let mut met = vec![false; to - from];
        for n in from..to {
            let child = |v: &[i32]| usize::try_from(at(v, n)?).map_err(|_| DAMAGED);
            let (left, right) = (child(&self.left)?, child(&self.right)?);
            if left == n && right == n {
                nodes.push(Node::leaf((values.len() / k) as u32));
                values.extend_from_slice(self.value.get(n * k..(n + 1) * k).ok_or(DAMAGED)?);
                if let Some(lines) = &self.lines {
                    for (term, of) in lines.leaf(n) {
                        if *class.get_or_insert(of) != of {
                            return Err(DAMAGED);
                        }
                        terms.push(term);
                    }
                    starts.push(terms.len() as u32);
                }
                continue;
            }
            for c in [left, right] {
                let met = c.checked_sub(from).and_then(|c| met.get_mut(c));
                if c <= n || std::mem::replace(met.ok_or(DAMAGED)?, true) {
                    return Err(DAMAGED);
                }
            }
            let feature = child(&self.feature)?;
            let mut node = Node {
                feature: feature as u32,
                bin: 0,
                miss_left: child(&self.missing)? == left,
                set: NO_SET,
                threshold: at(&self.threshold, n)?,
                left: (left - from) as u32,
                right: (right - from) as u32,
            };
            if let Some(column) = feature.checked_sub(self.features) {
                let (feature, width) = at(&self.cats, column)?;
                node.feature = feature as u32;
                node.threshold = f64::NEG_INFINITY;
                node.set = u16::try_from(sets.len()).map_err(|_| DAMAGED)?;
                if node.set == NO_SET {
                    return Err(DAMAGED);
                }
                sets.push(self.set(n, width)?);
            } else if !self.cats.is_empty() && at(&self.size, n)? > 0 {
                return Err(DAMAGED);
            }
            nodes.push(node);
        }
        if !met.iter().skip(1).all(|m| *m) {
            return Err(DAMAGED);
        }
        let mut tree = Tree::new(nodes, values, k, sets);
        if !terms.is_empty() {
            tree.lines = Some(Lines::new(starts, terms));
        }
        Ok((tree, class))
    }

    fn set(&self, n: usize, width: usize) -> Result<CatSet> {
        let get = |v: &[i32]| usize::try_from(at(v, n)?).map_err(|_| DAMAGED);
        let (start, size) = (get(&self.offset)?, get(&self.size)?);
        let end = start.checked_add(size).ok_or(DAMAGED)?;
        let slots = self.slots.get(start..end).ok_or(DAMAGED)?;
        let mut bits = vec![0u64; size.div_ceil(64)];
        for (word, slots) in bits.iter_mut().zip(slots.chunks(64)) {
            for (c, _) in slots.iter().enumerate().filter(|(_, v)| **v != 0) {
                *word |= 1 << c;
            }
        }
        Ok(CatSet {
            bits,
            width: width as u32,
        })
    }
}

/// The terms of all leaves' lines, by node, and the output each adds to.
struct Lined(Vec<(usize, Term, usize)>);

impl Lined {
    fn of(t: &Tables<'_>, nodes: usize, k: usize, features: usize) -> Result<Option<Self>> {
        let Some(n) = t.len("Lines.Node") else {
            return Ok(None);
        };
        let floats = |name| t.floats(name, n);
        let (middle, low) = (floats("Lines.Middle")?, floats("Lines.Low")?);
        let (high, none) = (floats("Lines.High")?, floats("Lines.None")?);
        let slopes = t.floats("Lines.Slope", n.checked_mul(k).ok_or(DAMAGED)?)?;
        let (feature, node) = (t.ints("Lines.Feature", n)?, t.ints("Lines.Node", n)?);
        let mut out = Vec::with_capacity(n);
        for (j, slope) in slopes.chunks_exact(k).enumerate() {
            let get = |v: &[i32], most| {
                let v = usize::try_from(at(v, j)?).map_err(|_| DAMAGED)?;
                if v < most {
                    Ok(v)
                } else {
                    Err(DAMAGED)
                }
            };
            let mut of = slope.iter().enumerate().filter(|(_, v)| **v != 0.0);
            let Some((class, &slope)) = of.next() else {
                // A slope too small for 32 bits.
                continue;
            };
            if of.next().is_some() {
                return Err(DAMAGED);
            }
            let term = Term {
                feature: get(&feature, features)? as u32,
                slope,
                mid: at(&middle, j)?,
                lo: at(&low, j)?,
                hi: at(&high, j)?,
                none: at(&none, j)?,
            };
            out.push((get(&node, nodes)?, term, class));
        }
        out.sort_by_key(|t| t.0);
        Ok(Some(Self(out)))
    }

    fn leaf(&self, n: usize) -> impl Iterator<Item = (Term, usize)> + '_ {
        let from = self.0.partition_point(|t| t.0 < n);
        let rest = self.0.iter().skip(from).take_while(move |t| t.0 == n);
        rest.map(|t| (t.1, t.2))
    }
}

impl Booster {
    fn grove(&self, classes: usize, link: Link) -> Grove<'_> {
        let k = self.outputs;
        let of = (0..self.trees.len()).map(|t| match &self.groups {
            _ if self.vector => ALL,
            Some(g) => g.get(t).map_or(0, |&c| c as usize),
            None => t % k.max(1),
        });
        Grove {
            trees: self.trees.iter().collect(),
            of: of.collect(),
            scale: 1.0,
            base: &self.base,
            features: self.n_features,
            outputs: k,
            classes,
            link,
            importances: &self.importances,
            more: String::new(),
        }
    }
}

impl Describe for FittedGradientBoostingRegressor {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let link = if self.log_link {
            Link::Exp
        } else {
            Link::Identity
        };
        self.b.grove(0, link).describe(b)
    }
}

impl Restore for FittedGradientBoostingRegressor {
    fn restore(model: &Model) -> Result<Self> {
        let r = Read::of(model)?;
        if r.classes > 0 || r.outputs != 1 || !matches!(r.link, Link::Identity | Link::Exp) {
            return Err(OTHER);
        }
        Ok(Self {
            log_link: r.link == Link::Exp,
            b: r.booster()?,
        })
    }
}

impl Describe for FittedGradientBoostingClassifier {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let link = if self.b.outputs == 1 {
            Link::Sigmoid
        } else {
            Link::Softmax
        };
        self.b.grove(self.n_classes, link).describe(b)
    }
}

impl Restore for FittedGradientBoostingClassifier {
    fn restore(model: &Model) -> Result<Self> {
        let r = Read::of(model)?;
        let right = match r.link {
            Link::Sigmoid => r.outputs == 1 && r.classes == 2,
            Link::Softmax => r.outputs == r.classes && r.classes > 1,
            _ => false,
        };
        if !right {
            return Err(OTHER);
        }
        Ok(Self {
            n_classes: r.classes,
            b: r.booster()?,
        })
    }
}

/// The mean of `trees`' answers.
fn mean<'a>(
    trees: &'a [Tree],
    base: &'a [f64],
    features: usize,
    classes: usize,
    importances: &'a [f64],
) -> Grove<'a> {
    Grove {
        trees: trees.iter().collect(),
        of: vec![ALL; trees.len()],
        scale: 1.0 / trees.len().max(1) as f64,
        base,
        features,
        outputs: base.len(),
        classes,
        link: Link::Identity,
        importances,
        more: String::new(),
    }
}

macro_rules! forest {
    ($t:ident, $trees:ident, $($classes:ident)?) => {
        impl Describe for $t {
            fn describe(&self, b: &mut Builder) -> Result<()> {
                #[allow(unused_mut, unused_assignments)]
                let mut classes = 0;
                $(classes = self.$classes;)?
                let base = vec![0.0; classes.max(1)];
                mean(&self.$trees, &base, self.n_features, classes, &self.importances).describe(b)
            }
        }

        impl Restore for $t {
            fn restore(model: &Model) -> Result<Self> {
                let classes: &[&str] = &[$(stringify!($classes))?];
                let r = Read::of(model)?.mean(!classes.is_empty())?;
                Ok(Self {
                    $trees: r.trees.try_into().map_err(|_| OTHER)?,
                    $($classes: r.classes,)?
                    n_features: r.features,
                    importances: r.importances,
                })
            }
        }
    };
}

forest!(FittedDecisionTreeClassifier, tree, n_classes);
forest!(FittedDecisionTreeRegressor, tree,);
forest!(FittedRandomForestClassifier, trees, n_classes);
forest!(FittedRandomForestRegressor, trees,);

/// A file's output is mimir's score of how unusual a row is, from 0 to 1:
/// minus the score of [`FittedIsolationForest::score_samples_into`], so that
/// anomalies are above minus the offset.
impl Describe for FittedIsolationForest {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let many = self.trees.len().max(1) as f64;
        Grove {
            trees: self.trees.iter().collect(),
            of: vec![ALL; self.trees.len()],
            scale: if self.norm > 0.0 {
                1.0 / (many * self.norm)
            } else {
                0.0
            },
            base: &[0.0],
            features: self.n_features,
            outputs: 1,
            classes: 0,
            link: Link::Isolation,
            importances: &vec![0.0; self.n_features],
            more: format!(r#","Offset":{}"#, self.offset),
        }
        .describe(b)
    }
}

/// Of mimir's files, the offset is −0.5.
impl Restore for FittedIsolationForest {
    fn restore(model: &Model) -> Result<Self> {
        let r = Read::of(model)?;
        let plain = r
            .trees
            .iter()
            .all(|t| t.lines.is_none() && t.sets.is_empty());
        if r.link != Link::Isolation || r.outputs != 1 || r.classes != 0 || !plain {
            return Err(OTHER);
        }
        let mut trees = r.trees;
        // What a tree starts from is each one's in equal parts, and the norm
        // is in the values.
        let (many, base) = (trees.len() as f64, r.base.first().copied().unwrap_or(0.0));
        for v in trees.iter_mut().flat_map(|t| &mut t.values) {
            *v = *v * many + base;
        }
        Ok(Self {
            trees,
            norm: 1.0,
            n_features: r.features,
            offset: r.offset.unwrap_or(-0.5),
        })
    }
}

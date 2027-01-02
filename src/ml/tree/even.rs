//! Trees whose nodes at one depth all ask the same question, grown level by
//! level over columns.
//!
//! [`quant`](super::quant) keeps a node's rows together, as trees of any shape
//! need. Here all the nodes of a level hear one question, so the rows can stay
//! where they are: each has the number of its node, and a feature's column is
//! read from top to bottom, which is what memory is fastest at. Three more
//! things follow:
//!
//! * A histogram has the nodes of a level side by side, bin after bin. Adding
//!   the bins up and scoring a cut of all nodes are then a few vector
//!   instructions.
//! * Features of few bins share a column: a row's codes for eight features of
//!   two bins are one number below 256, whose histogram has those of all eight in
//!   it.
//! * A level takes two parallel steps: one over rows, which also lists those of
//!   the smaller children, and one over columns.
//!
//! Gradients are whole numbers, as there, so the trees are the same as
//! [`quant`](super::quant)'s but for questions as good as each other.

use super::bins::Bins;
use super::crew::{crew, lock};
use super::group::Shared;
use super::grow::{
    cat_order, set_of, CatSet, Criterion, GrowConfig, Node, SearchCtx, Tree, LEAF, NO_SET,
};
use super::quant::{round, with_room, Size, Units, TOO_LARGE};
use super::simd::wide;
use crate::error::{Result, StatError};
use crate::ml::{grown, par, try_vec};
use looma::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Rows that a step over rows takes together.
const BLOCK: usize = 2048;

/// A step over rows has at most so many tasks.
const PARTS: usize = 64;

/// Numbers scored together.
const LANES: usize = 16;

/// The deepest trees grown here: their leaves' numbers fit a byte.
pub(super) const DEEPEST: usize = 8;

/// The most nodes of a level that may be split.
const MOST: usize = 1 << (DEEPEST - 1);

/// Rows times columns and bins below which a tree stays on one core.
const WORTH: usize = 1 << 14;

/// Rows that are worth another task for a column where columns are few.
const SHARE: usize = 1 << 13;

/// Rows looked at to tell which child of a node will be the smaller.
const PEEK: usize = 2048;

/// A Hessian and a gradient, or sums of them, as one number, the Hessian below:
/// a Hessian's sum is never negative and fits 31 bits, so nothing carries over.
type Two = u64;

fn two(h: i32, g: i32) -> Two {
    u64::from(h.cast_unsigned()) | u64::from(g.cast_unsigned()) << 32
}

#[inline(always)]
fn hessian(v: Two) -> i32 {
    (v as u32).cast_signed()
}

#[inline(always)]
fn gradient(v: Two) -> i32 {
    ((v >> 32) as u32).cast_signed()
}

/// One of the features of a column.
struct Part {
    feature: usize,
    /// Its codes, that of missing values among them, and how far apart the
    /// column's are that differ by one of them.
    bins: usize,
    step: usize,
    /// Where its bins start among those of the column.
    from: usize,
    /// Its categories in the tree's order.
    order: Vec<u8>,
}

/// A column of codes and what its histogram says.
struct Column {
    parts: Vec<Part>,
    /// The codes that it may have, and the bins of its parts.
    codes: usize,
    bins: usize,
    /// Its place among the columns of several features, if it is one.
    joint: Option<usize>,
    /// The histograms of this level's nodes, and room for the next's.
    now: Vec<Two>,
    next: Vec<Two>,
    /// The histogram of the level's smaller children, which several tasks may add up,
    /// and how many of them did.
    cells: Vec<Two>,
    added: usize,
}

/// A level's best question among some.
#[derive(Clone)]
struct Found {
    gain: f32,
    feature: usize,
    /// The last bin, or place in the categories' order, that goes left.
    at: usize,
    miss_left: bool,
    /// What goes left of each node.
    left: [Two; MOST],
}

const NONE: Found = Found {
    gain: 0.0,
    feature: usize::MAX,
    at: 0,
    miss_left: false,
    left: [0; MOST],
};

impl Default for Found {
    fn default() -> Self {
        NONE
    }
}

impl Found {
    /// Whether this question is better, or as good and before the other.
    fn beats(&self, o: &Self) -> bool {
        let place = |f: &Self| (f.feature, f.miss_left, f.at);
        self.gain > o.gain || self.gain == o.gain && place(self) < place(o)
    }
}

/// The rows of a block that go to smaller children: their places in it and their nodes.
/// One core writes this and the others read it, so it is as short as can be.
struct Picked {
    rows: [u16; BLOCK],
    nodes: [u8; BLOCK],
    len: usize,
}

const NO_ROWS: Picked = Picked {
    rows: [0; BLOCK],
    nodes: [0; BLOCK],
    len: 0,
};

/// A core's room: for the histogram of a column and of a feature, those of the last
/// level, the sums of a feature's bins, and the gains of its cuts.
#[derive(Default)]
struct Room {
    cells: Vec<Two>,
    part: Vec<Two>,
    last: Vec<Two>,
    sums: Vec<Two>,
    gains: Vec<f32>,
    /// The best question of the columns that the core had at the step of this number.
    best: Found,
    step: u64,
}

/// A node that may be split: its place in the tree and its rows' statistics.
#[derive(Clone, Copy)]
struct Live {
    node: usize,
    sums: Two,
}

/// How a level's nodes are scored. Hessians and gradients are shares of all
/// rows', so that no product is too large for an `f32`.
#[derive(Clone, Copy, Default)]
struct Scale {
    /// One unit's share of the Hessians and of the gradients.
    unit: [f32; 2],
    lambda: f32,
    /// The least Hessian of a child, in units, and what a node has to gain.
    least: i32,
    floor: f32,
}

/// Of [`LANES`] nodes: the sums of the Hessians and gradients, 1 over that of both
/// children's Hessians and ridges, and what is to be taken off the gain.
#[derive(Clone)]
struct Sides {
    h: [i32; LANES],
    g: [i32; LANES],
    both: [f32; LANES],
    off: [f32; LANES],
}

const NO_NODES: Sides = Sides {
    h: [0; LANES],
    g: [0; LANES],
    both: [0.0; LANES],
    off: [0.0; LANES],
};

/// What a level's nodes were asked.
pub(super) struct Question {
    pub feature: u32,
    /// By code, whether it goes left.
    goes: [u8; 256],
    /// The last code that goes left and one more that does, if no others do.
    to: Option<[u8; 2]>,
}

impl Question {
    /// Notes in bit `level` of `ways` whether these codes go left.
    #[inline(always)]
    pub fn ask(&self, codes: &[u8], level: usize, ways: &mut [u8]) {
        if let Some([at, gap]) = self.to {
            for (w, &c) in ways.iter_mut().zip(codes) {
                *w |= u8::from((c <= at) | (c == gap)) << level;
            }
        } else {
            for (w, &c) in ways.iter_mut().zip(codes) {
                *w |= self.goes[usize::from(c)] << level;
            }
        }
    }
}

/// The questions of a tree, from its root on.
pub(super) struct Asked {
    levels: Vec<Question>,
    /// How many nodes there were before each question.
    nodes: Vec<usize>,
    /// By the answers, a bit each, the leaf that they lead to.
    pub leaves: [u8; 256],
}

impl Asked {
    pub fn levels(&self) -> &[Question] {
        &self.levels
    }

    /// Works out where the answers lead in a tree of these `nodes`.
    fn lead(&mut self, nodes: &[Node]) {
        let depth = self.levels.len().min(DEEPEST);
        for (way, leaf) in self.leaves[..1 << depth].iter_mut().enumerate() {
            let mut at = 0;
            for (level, from) in self.nodes[..depth].iter().enumerate() {
                let to = self.nodes.get(level + 1).copied().unwrap_or(nodes.len());
                let n = &nodes[at];
                // Nodes that gained nothing from a question were not split by it.
                if n.feature != LEAF && (*from..to).contains(&(n.left as usize)) {
                    at = if way >> level & 1 == 1 {
                        n.left
                    } else {
                        n.right
                    } as usize;
                }
            }
            *leaf = nodes[at].left as u8;
        }
    }
}

/// A table's columns and a grower's buffers, kept from tree to tree.
pub(super) struct Columns {
    columns: Vec<Mutex<Column>>,
    /// How many bins they have in all.
    bins: usize,
    /// The codes of the columns of several features.
    joint: Vec<u8>,
    /// By row, its statistics and its node, or its leaf once a tree is grown.
    stats: Vec<Two>,
    pub leaves: Vec<u8>,
    /// The sum of the statistics, and their units.
    all: Two,
    unit: [f64; 2],
    /// Whether all Hessians are one number.
    alike: bool,
    /// By block, its rows picked, while these are being picked.
    blocks: Vec<Mutex<Option<Box<Picked>>>>,
    rooms: Vec<Mutex<Room>>,
    level: RwLock<Level>,
    nodes: Vec<Node>,
    /// What the last tree's nodes were asked.
    pub asked: Asked,
}

/// What the tasks of a step read.
#[derive(Default)]
struct Level {
    /// The number of the step that asks for the level's best question.
    step: u64,
    /// The level's nodes, by their number, and how they are scored.
    live: Vec<Option<Live>>,
    sides: Vec<Sides>,
    scale: Scale,
    /// Whether there is a next level, for which to keep the histograms.
    keep: bool,
    /// How many tasks a column has.
    tasks: usize,
    /// By block, the rows whose histograms are to be added up.
    picked: Vec<Box<Picked>>,
    /// The question asked: its feature, and by code whether it goes left.
    feature: usize,
    goes: Bytes,
    /// By a row's node, and whether it goes left, its new one.
    to: Bytes,
}

/// Numbers by a byte.
#[derive(Clone, Copy)]
struct Bytes([u8; 256]);

impl Default for Bytes {
    fn default() -> Self {
        Self([0; 256])
    }
}

impl Columns {
    /// The columns of `bins`.
    pub fn new(bins: &Bins) -> Result<Self> {
        let n = bins.n;
        let mut columns: Vec<Column> = Vec::new();
        let count = |f: usize| bins.cuts[f].len() + 1 + usize::from(bins.kinds.missing[f]);
        let mut order: Vec<usize> = (0..bins.d).filter(|&f| count(f) > 1).collect();
        order.sort_by_key(|&f| (std::cmp::Reverse(count(f)), f));
        // Telling the features of a shared column apart takes a pass over its
        // codes, which has to be worth it.
        let most = (n / 12).min(256);
        for f in order {
            let bins = count(f);
            let free = |c: &&mut Column| c.codes * bins <= most;
            let (from, step) = match columns.iter_mut().rev().take(64).find(free) {
                Some(c) => {
                    let at = (c.bins, c.codes);
                    (c.bins, c.codes) = (c.bins + bins, c.codes * bins);
                    c.parts.push(Part::new(f, bins, at));
                    continue;
                }
                None => (0, 1),
            };
            columns.push(Column {
                parts: vec![Part::new(f, bins, (from, step))],
                codes: bins,
                bins,
                joint: None,
                now: Vec::new(),
                next: Vec::new(),
                cells: Vec::new(),
                added: 0,
            });
        }
        let several = columns.iter_mut().filter(|c| c.parts.len() > 1);
        let count = several.enumerate().map(|(k, c)| c.joint = Some(k)).count();
        let mut joint = try_vec(count.checked_mul(n).ok_or(TOO_LARGE)?, 0u8)?;
        let shared: Vec<&Column> = columns.iter().filter(|c| c.joint.is_some()).collect();
        joint
            .par_chunks_mut(n.max(1))
            .zip(shared.par_iter())
            .for_each(|(to, c)| {
                for p in &c.parts {
                    let codes = bins.column(p.feature);
                    for (to, &code) in to.iter_mut().zip(codes) {
                        *to = to.wrapping_add((usize::from(code) * p.step) as u8);
                    }
                }
            });
        let count = n.div_ceil(BLOCK);
        let (mut blocks, mut picked) = (Vec::new(), Vec::new());
        blocks.try_reserve_exact(count).map_err(|_| TOO_LARGE)?;
        picked.try_reserve_exact(count).map_err(|_| TOO_LARGE)?;
        blocks.extend((0..count).map(|_| Mutex::new(None)));
        picked.extend((0..count).map(|_| Box::new(NO_ROWS)));
        Ok(Self {
            bins: columns.iter().map(|c| c.bins).sum(),
            columns: columns.into_iter().map(Mutex::new).collect(),
            joint,
            stats: try_vec(n, 0)?,
            leaves: try_vec(n, 0)?,
            all: 0,
            unit: [1.0; 2],
            alike: false,
            blocks,
            rooms: Vec::new(),
            level: RwLock::new(Level {
                picked,
                ..Level::default()
            }),
            nodes: Vec::new(),
            asked: Asked {
                levels: Vec::new(),
                nodes: Vec::new(),
                leaves: [0; 256],
            },
        })
    }

    /// Takes a round's Hessians and gradients, in turn, as whole numbers, or
    /// says that no unit suits them all.
    ///
    /// `sizes` are those of the numbers in `grads`.
    pub fn load(&mut self, grads: &[f32], sizes: &[Size], seed: u64) -> Result<bool> {
        let Some(units) = Units::for_sizes(sizes, 2, self.stats.len(), Shared(None))? else {
            return Ok(false);
        };
        (self.unit, self.alike) = (units.unit, units.alike);
        let inv = self.unit.map(|u| (1.0 / u) as f32);
        let all = AtomicU64::new(0);
        par::rows(&mut self.stats, 1, 16, |first, stats| {
            wide(
                #[inline(always)]
                || {
                    let mut whole = [0i16; 128];
                    for (b, to) in stats.chunks_mut(64).enumerate() {
                        let at = 2 * (first + 64 * b);
                        let whole = &mut whole[..2 * to.len()];
                        round(&grads[at..at + whole.len()], inv, seed, at, whole);
                        for (to, [h, g]) in to.iter_mut().zip(whole.as_chunks::<2>().0) {
                            *to = two((*h).into(), (*g).into());
                        }
                    }
                },
            );
            all.fetch_add(total(stats), Ordering::Relaxed);
        });
        self.all = all.into_inner();
        Ok(true)
    }
}

impl Part {
    fn new(feature: usize, bins: usize, (from, step): (usize, usize)) -> Self {
        Self {
            feature,
            bins,
            step,
            from,
            order: Vec::new(),
        }
    }
}

/// Grows trees on [`Columns`].
pub(super) struct EvenGrower<'a, C: Criterion> {
    pub bins: &'a Bins,
    pub crit: &'a C,
    pub config: GrowConfig,
}

/// A step of growing a tree: adding up the histograms of a level and finding its best
/// question, giving the rows their new nodes, and giving them their leaves.
const ASK: u8 = 0;
const DEAL: u8 = 1;
const END: u8 = 2;

/// What all steps of a tree read, and what their tasks write.
struct Field<'a> {
    bins: &'a Bins,
    features: &'a [u32],
    columns: &'a [Mutex<Column>],
    joint: &'a [u8],
    stats: &'a [Two],
    unit: [f64; 2],
    /// The rows' nodes, as many to a task.
    leaves: [Mutex<&'a mut [u8]>; PARTS],
    each: usize,
    blocks: &'a [Mutex<Option<Box<Picked>>>],
    rooms: &'a [Mutex<Room>],
    level: &'a RwLock<Level>,
    failed: Mutex<Option<StatError>>,
}

/// Takes the lock to read or to write.
fn read<T>(l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(PoisonError::into_inner)
}

fn write<T>(l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(PoisonError::into_inner)
}

impl<C: Criterion> EvenGrower<'_, C> {
    /// Whether this grower takes the settings.
    pub fn takes(config: &GrowConfig, crit: &C, d: usize) -> bool {
        config.even
            && (1..=DEEPEST).contains(&config.max_depth)
            && config.max_leaves == usize::MAX
            && config.node_features == 0
            && config.level_frac >= 1.0
            && crit.dim() == 2
            && crit.ridge().is_some()
            && (0..d).all(|f| crit.monotone(f) == 0)
    }

    /// Grows a tree on the rows of `c`, whose statistics are loaded, and some
    /// `features`, in increasing order, adding each split's gain to
    /// `importance`. `c.leaves` has the rows' leaves then.
    pub fn grow(&self, c: &mut Columns, features: &[u32], importance: &mut [f64]) -> Result<Tree> {
        let n = c.stats.len();
        c.rooms
            .resize_with(looma::current_num_threads().max(1), Mutex::default);
        let each = n.div_ceil(BLOCK).div_ceil(PARTS).max(1) * BLOCK;
        let mut chunks = c.leaves.chunks_mut(each);
        let field = Field {
            bins: self.bins,
            features,
            columns: &c.columns,
            joint: &c.joint,
            stats: &c.stats,
            unit: c.unit,
            leaves: std::array::from_fn(|_| Mutex::new(chunks.next().unwrap_or_default())),
            each,
            blocks: &c.blocks,
            rooms: &c.rooms,
            level: &c.level,
            failed: Mutex::new(None),
        };
        let small = n * c.columns.len() + c.bins < WORTH;
        let (all, alike) = (c.all, c.alike);
        let (nodes, asked) = (&mut c.nodes, &mut c.asked);
        crew(
            small,
            |what, i, core| field.task(self, what, i, core),
            |step| {
                let mut lead = Lead {
                    grower: self,
                    field: &field,
                    step,
                    nodes,
                    asked,
                };
                lead.grow(all, alike, importance)
            },
        )?
    }

    /// Which codes of the question's feature go left.
    fn goes(&self, columns: &[Mutex<Column>], q: &Found) -> [u8; 256] {
        let f = q.feature;
        let mut goes = [0u8; 256];
        if self.bins.kinds.is_cat(f) {
            for column in columns {
                let column = lock(column);
                if let Some(p) = column.parts.iter().find(|p| p.feature == f) {
                    let first = p.order.iter().take(q.at + 1);
                    first.for_each(|&k| goes[usize::from(k)] = 1);
                }
            }
        } else {
            goes.iter_mut().take(q.at + 1).for_each(|g| *g = 1);
        }
        if self.bins.kinds.missing[f] {
            goes[self.bins.miss_code(f).min(255)] = q.miss_left.into();
        }
        goes
    }

    /// What was asked, of a feature whose codes go left as `goes` says.
    fn question(&self, q: &Found, goes: [u8; 256]) -> Question {
        let (kinds, at) = (&self.bins.kinds, q.at.min(255) as u8);
        let gap = match kinds.missing[q.feature] && q.miss_left {
            true => self.bins.miss_code(q.feature).min(255) as u8,
            false => at,
        };
        Question {
            feature: q.feature as u32,
            goes,
            to: (!kinds.is_cat(q.feature)).then_some([at, gap]),
        }
    }

    /// Puts a feature's categories in order by what the root's rows say of
    /// them.
    fn sort_categories(&self, p: &mut Part, hist: &[Two], unit: [f64; 2]) -> Result<()> {
        let (bins, f) = (self.bins, p.feature);
        with_room(2 * bins.max_bins.max(hist.len()), |h| {
            for (h, &v) in h.as_chunks_mut::<2>().0.iter_mut().zip(hist) {
                *h = [
                    f64::from(hessian(v)) * unit[0],
                    f64::from(gradient(v)) * unit[1],
                ];
            }
            let mut order = [(0.0, 0u16); 256];
            let count = cat_order(self.crit, bins, f, h, 0, &mut order);
            p.order.clear();
            p.order.extend(order[..count].iter().map(|o| o.1 as u8));
        })
    }

    /// Scores every question about a feature, whose histograms are `hist`, and
    /// keeps the best in `found` if it beats that.
    fn best_of(
        &self,
        p: &Part,
        hist: &[Two],
        level: &Level,
        (sums, gains): (&mut Vec<Two>, &mut Vec<f32>),
        found: &mut Found,
    ) -> Result<()> {
        let (bins, f, width) = (self.bins, p.feature, level.live.len());
        let gaps = bins.kinds.missing[f];
        let cats = bins.kinds.is_cat(f);
        let values = if cats {
            p.order.len()
        } else {
            bins.cuts[f].len() + 1
        };
        // Only where values are missing is the last bin a question too.
        let cuts = if gaps {
            values
        } else {
            values.saturating_sub(1)
        };
        if cuts == 0 {
            return Ok(());
        }
        let len = (cuts * width).next_multiple_of(LANES);
        let sums = grown(sums, len, 0)?;
        let gains = grown(gains, len, 0.0)?;
        wide(
            #[inline(always)]
            || {
                sums[cuts * width..].fill(0);
                let mut before: Option<&mut [Two]> = None;
                for (i, sums) in sums[..cuts * width].chunks_exact_mut(width).enumerate() {
                    let code = if cats { p.order[i].into() } else { i };
                    sums.copy_from_slice(&hist[code * width..(code + 1) * width]);
                    if let Some(b) = before {
                        for (s, b) in sums.iter_mut().zip(b) {
                            *s = s.wrapping_add(*b);
                        }
                    }
                    before = Some(sums);
                }
            },
        );
        let missing = if gaps {
            let at = bins.miss_code(f) * width;
            Some(&hist[at..at + width]).filter(|m| m.iter().any(|&m| m != 0))
        } else {
            None
        };
        for miss_left in [false, true] {
            if miss_left {
                let Some(missing) = missing else { break };
                for sums in sums[..cuts * width].chunks_exact_mut(width) {
                    for (s, m) in sums.iter_mut().zip(missing) {
                        *s = s.wrapping_add(*m);
                    }
                }
            }
            let (at, gain) = wide(
                #[inline(always)]
                || {
                    score(sums, &level.sides, &level.scale, gains);
                    most(&gains[..cuts * width], width)
                },
            );
            let mut new = Found {
                gain,
                feature: f,
                at,
                miss_left,
                left: [0; MOST],
            };
            if gain > 0.0 && new.beats(found) {
                new.left[..width].copy_from_slice(&sums[at * width..(at + 1) * width]);
                *found = new;
            }
        }
        Ok(())
    }

    /// A core's part of a column at a level: adds up the histogram of its share of
    /// the rows, and if that was the last, finds the column's best question.
    fn column(&self, f: &Field<'_>, i: usize, room: &mut Room) -> Result<()> {
        let level = &*read(f.level);
        let (i, share) = (i / level.tasks, i % level.tasks);
        let n = self.bins.n;
        if room.step != level.step {
            room.step = level.step;
            (room.best.gain, room.best.feature) = (0.0, usize::MAX);
        }
        let on = |p: &Part| f.features.binary_search(&(p.feature as u32)).is_ok();
        let mut guard = lock(&f.columns[i]);
        let (joint, own, count) = (
            guard.joint,
            guard.parts.first().map(|p| p.feature),
            guard.codes,
        );
        if !guard.parts.iter().any(on) {
            return Ok(());
        }
        let codes = match (joint, own) {
            (Some(k), _) => &f.joint[k * n..(k + 1) * n],
            (None, Some(own)) => self.bins.column(own),
            _ => return Ok(()),
        };
        let (width, half) = (level.live.len(), (level.live.len() / 2).max(1));
        if level.tasks > 1 {
            drop(guard);
            fill_share(codes, f.stats, level, share, half, count, &mut room.cells)?;
            guard = lock(&f.columns[i]);
            let c = &mut *guard;
            let (cells, own) = (grown(&mut c.cells, count * half, 0)?, &room.cells);
            if c.added == 0 {
                cells.copy_from_slice(&own[..count * half]);
            } else {
                wide(
                    #[inline(always)]
                    || {
                        for (a, b) in cells.iter_mut().zip(own) {
                            *a = a.wrapping_add(*b);
                        }
                    },
                );
            }
            c.added += 1;
            if c.added < level.tasks {
                return Ok(());
            }
            c.added = 0;
        } else {
            fill_share(codes, f.stats, level, 0, half, count, &mut room.cells)?;
        }
        let Column {
            parts,
            bins,
            now,
            next,
            cells,
            ..
        } = &mut *guard;
        let cells = if level.tasks > 1 { cells } else { &room.cells };
        let cells = &cells[..count * half];
        // Nobody asks for the last level's again.
        let next = if level.keep { next } else { &mut room.last };
        let next = grown(next, *bins * width, 0)?;
        for p in parts.iter_mut().filter(|p| on(p)) {
            let own = if p.bins * half == cells.len() {
                cells
            } else {
                let part = grown(&mut room.part, p.bins * half, 0)?;
                wide(
                    #[inline(always)]
                    || apart(cells, half, p, part),
                );
                part
            };
            let next = &mut next[p.from * width..(p.from + p.bins) * width];
            if width == 1 {
                next.copy_from_slice(own);
                if self.bins.kinds.is_cat(p.feature) {
                    self.sort_categories(p, next, f.unit)?;
                }
            } else {
                let now = &mut now[p.from * half..(p.from + p.bins) * half];
                wide(
                    #[inline(always)]
                    || beside(now, own, half, next),
                );
            }
            self.best_of(
                p,
                next,
                level,
                (&mut room.sums, &mut room.gains),
                &mut room.best,
            )?;
        }
        if level.keep {
            let c = &mut *guard;
            std::mem::swap(&mut c.now, &mut c.next);
        }
        Ok(())
    }
}

impl Field<'_> {
    fn task<C: Criterion>(&self, grower: &EvenGrower<'_, C>, what: u8, i: usize, core: usize) {
        let done = match what {
            ASK => match self.rooms.get(core) {
                Some(room) => grower.column(self, i, &mut lock(room)),
                None => grower.column(self, i, &mut Room::default()),
            },
            DEAL => self.deal::<true>(i),
            _ => self.deal::<false>(i),
        };
        if let Err(e) = done {
            *lock(&self.failed) = Some(e);
        }
    }

    /// The rows of a task, a block after another: the first's number, their nodes and
    /// what is picked of them.
    fn blocks(&self, i: usize, mut each: impl FnMut(usize, &mut [u8], &mut Picked)) {
        let mut leaves = lock(&self.leaves[i]);
        let first = i * self.each;
        for (b, leaves) in leaves.chunks_mut(BLOCK).enumerate() {
            let first = first + b * BLOCK;
            if let Some(picked) = &mut *lock(&self.blocks[first / BLOCK]) {
                each(first, leaves, picked);
            }
        }
    }

    /// Gives a task's rows the new numbers that the level has for their nodes and for
    /// whether they go left, and picks (if `PICK`) those in smaller children, whose
    /// numbers are from the level's width on. Otherwise the numbers are leaves'.
    fn deal<const PICK: bool>(&self, i: usize) -> Result<()> {
        let level = read(self.level);
        let (Bytes(goes), Bytes(to)) = (&level.goes, &level.to);
        let width = level.live.len() / 2;
        let column = self.bins.column(level.feature);
        self.blocks(i, |first, leaves, picked| {
            let codes = &column[first..first + leaves.len()];
            let mut len = 0;
            for (j, (l, &c)) in leaves.iter_mut().zip(codes).enumerate() {
                let from = *l;
                let new = to[usize::from(from << 1 | goes[usize::from(c)])];
                *l = new;
                if PICK {
                    let at = len % BLOCK;
                    picked.rows[at] = j as u16;
                    picked.nodes[at] = from;
                    len += usize::from(usize::from(new) >= width);
                }
            }
            picked.len = len;
        });
        Ok(())
    }
}

/// The core that leads: what a tree's steps leave to do between them.
struct Lead<'a, 'b, 'f, C: Criterion> {
    grower: &'a EvenGrower<'b, C>,
    field: &'a Field<'f>,
    step: &'a dyn Fn(u8, usize),
    nodes: &'a mut Vec<Node>,
    asked: &'a mut Asked,
}

impl<C: Criterion> Lead<'_, '_, '_, C> {
    /// Takes a step that has a task for each of some rows, and the blocks' picks with it.
    fn over_rows(&self, what: u8) -> Result<()> {
        let field = self.field;
        for (block, picked) in field.blocks.iter().zip(write(field.level).picked.drain(..)) {
            *lock(block) = Some(picked);
        }
        (self.step)(what, field.stats.len().div_ceil(field.each));
        let blocks = field.blocks.iter().filter_map(|b| lock(b).take());
        write(field.level).picked.extend(blocks);
        self.fine()
    }

    fn fine(&self) -> Result<()> {
        lock(&self.field.failed).take().map_or(Ok(()), Err)
    }

    fn grow(&mut self, all: Two, alike: bool, importance: &mut [f64]) -> Result<Tree> {
        let (grower, field) = (self.grower, self.field);
        let mut rows = field.stats.len();
        for leaves in &field.leaves {
            lock(leaves).fill(0);
        }
        self.asked.levels.clear();
        self.asked.nodes.clear();
        self.nodes.clear();
        self.nodes.push(Node::leaf(0));
        {
            let mut level = write(field.level);
            level.live.clear();
            level.live.push(Some(Live { node: 0, sums: all }));
        }
        let mut sets: Vec<CatSet> = Vec::new();
        for depth in 1..=grower.config.max_depth {
            let last = depth == grower.config.max_depth;
            let Some(best) = self.ask(all, rows, !last)? else {
                break;
            };
            let before = self.nodes.len();
            let mut guard = write(field.level);
            let level = &mut *guard;
            let width = level.live.len();
            if !self.split(level, &best, &mut sets, importance)? {
                break;
            }
            let goes = grower.goes(field.columns, &best);
            self.asked.nodes.push(before);
            self.asked.levels.push(grower.question(&best, goes));
            (level.feature, level.goes) = (best.feature, Bytes(goes));
            if last {
                let (values, leaf) = self.end(level)?;
                let to = level.to.0.as_chunks_mut::<2>().0[..width].iter_mut();
                for (k, [right, left]) in to.enumerate() {
                    *left = leaf[k];
                    let split = level.live[width + k].is_some();
                    *right = leaf[if split { width + k } else { k }];
                }
                drop(guard);
                return self.over(values, sets);
            }
            self.smaller(level, alike);
            drop(guard);
            self.over_rows(DEAL)?;
            rows = read(field.level).picked.iter().map(|p| p.len).sum();
        }
        // No question gained the last nodes anything.
        let values = {
            let level = &mut *write(field.level);
            let (values, leaf) = self.end(level)?;
            for (to, leaf) in level.to.0.as_chunks_mut::<2>().0.iter_mut().zip(leaf) {
                *to = [leaf; 2];
            }
            values
        };
        self.over(values, sets)
    }

    /// Gives the rows their leaves, which have these values, and returns the tree.
    fn over(&mut self, values: Vec<f64>, sets: Vec<CatSet>) -> Result<Tree> {
        self.over_rows(END)?;
        self.asked.lead(self.nodes);
        Ok(Tree::new(self.nodes.to_vec(), values, 1, sets))
    }

    /// The value of a leaf whose rows' statistics add up to `sum` units.
    fn value(&self, sum: Two) -> f64 {
        let [h, g] = self.field.unit;
        let (sums, mut value) = (
            [f64::from(hessian(sum)) * h, f64::from(gradient(sum)) * g],
            [0.0],
        );
        let crit = self.grower.crit;
        crit.leaf(&sums, f64::NEG_INFINITY, f64::INFINITY, &mut value);
        value[0]
    }

    /// The question that gains this level's nodes the most together, if any gains.
    /// The histograms to be added up are those of so many `rows`.
    fn ask(&self, all: Two, rows: usize, keep: bool) -> Result<Option<Found>> {
        let field = self.field;
        let (columns, cores) = (field.columns.len(), field.rooms.len());
        let (step, tasks) = {
            let level = &mut *write(field.level);
            level.step += 1;
            level.keep = keep;
            self.scale(level, all);
            // Few columns are not shared out well unless each is several tasks.
            level.tasks = match cores {
                2.. if columns > 0 => (3 * cores).div_ceil(columns).min(rows / SHARE).max(1),
                _ => 1,
            };
            (level.step, level.tasks)
        };
        (self.step)(ASK, columns * tasks);
        self.fine()?;
        let mut best = NONE;
        for room in field.rooms {
            let room = lock(room);
            if room.step == step && room.best.gain > 0.0 && room.best.beats(&best) {
                best.clone_from(&room.best);
            }
        }
        Ok((best.gain > 0.0).then_some(best))
    }

    /// Works out how this level's nodes are scored.
    fn scale(&self, level: &mut Level, all: Two) {
        let Level {
            live, sides, scale, ..
        } = level;
        let [h1, g1] = self.field.unit;
        let ridge = self.grower.crit.ridge();
        let (lambda, least) = ridge.map_or((0.0, 0.0), |r| (r.lambda, r.least));
        let most = f64::from(hessian(all)) * h1 + 2.0 * lambda;
        let sizes = f64::from(i32::MAX) * g1;
        let unit = [h1 / most, g1 / sizes];
        let lambda = lambda / most;
        let width = live.len();
        sides.clear();
        sides.resize(width.div_ceil(LANES), NO_NODES);
        // Of fewer nodes than these there are some of each.
        for k in 0..width.max(LANES) {
            let Some(l) = live[k % width] else { continue };
            let h = f64::from(hessian(l.sums)) * unit[0];
            let g = f64::from(gradient(l.sums)) * unit[1];
            let both = h + 2.0 * lambda;
            let (side, k) = (&mut sides[k / LANES], k % LANES);
            (side.h[k], side.g[k]) = (hessian(l.sums), gradient(l.sums));
            side.both[k] = (1.0 / both) as f32;
            side.off[k] = (g * g * lambda / ((h + lambda) * both)) as f32;
        }
        *scale = Scale {
            unit: unit.map(|u| u as f32),
            lambda: lambda as f32,
            // A hair less, for what the unit's rounding takes.
            least: (least / h1 * (1.0 - 1e-9)).ceil().clamp(1.0, 2e9) as i32,
            floor: (self.grower.config.min_gain * most / (sizes * sizes)) as f32,
        };
    }

    /// Splits this level's nodes that gain from the question `q`, and says
    /// whether any did. The level's nodes are the next one's then: a node's
    /// left child has its number, and its right one that and the level's width.
    fn split(
        &mut self,
        level: &mut Level,
        q: &Found,
        sets: &mut Vec<CatSet>,
        importance: &mut [f64],
    ) -> Result<bool> {
        let (grower, live) = (self.grower, &mut level.live);
        let (bins, f, width) = (grower.bins, q.feature, live.len());
        let [h1, g1] = self.field.unit;
        let real = |v: Two| [f64::from(hessian(v)) * h1, f64::from(gradient(v)) * g1];
        let mut any = false;
        let mut set = NO_SET;
        live.resize(2 * width, None);
        for k in 0..width {
            let Some(l) = live[k] else { continue };
            let (left, right) = (q.left[k], l.sums.wrapping_sub(q.left[k]));
            let sums = real(l.sums);
            let ctx = SearchCtx {
                crit: grower.crit,
                sums: &sums,
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
                parent: (grower.crit).score(&sums, f64::NEG_INFINITY, f64::INFINITY),
                empty: 1e-12 * sums[0].abs(),
            };
            let gain = ctx.gain(&real(left), &mut [0.0; 2], 0);
            let Some(gain) = gain.filter(|&g| g > grower.config.min_gain) else {
                continue;
            };
            let cats = bins.kinds.is_cat(f);
            if cats && !any {
                if sets.len() >= usize::from(NO_SET) {
                    return Err(StatError::InvalidParameter(
                        "more than 65 534 category splits in one tree",
                    ));
                }
                let mut bits = [0u64; 4];
                let goes = grower.goes(self.field.columns, q);
                // Where missing values go is the node's to say.
                for (k, _) in goes.iter().enumerate().filter(|g| *g.1 == 1) {
                    if !(bins.kinds.missing[f] && k == bins.miss_code(f)) {
                        bits[k >> 6] |= 1 << (k & 63);
                    }
                }
                set = sets.len() as u16;
                sets.push(CatSet {
                    bits: set_of(bins, f, &bits).to_vec(),
                    width: 0,
                });
            }
            any = true;
            importance[f] += gain;
            let node = self.nodes.len();
            self.nodes[l.node] = Node {
                feature: f as u32,
                bin: if cats { 0 } else { q.at.min(255) as u8 },
                miss_left: q.miss_left,
                set,
                // Past the last bin: every value left, missing ones right.
                threshold: if cats {
                    f64::NEG_INFINITY
                } else {
                    bins.cuts[f].get(q.at).copied().unwrap_or(f64::INFINITY)
                },
                left: node as u32,
                right: node as u32 + 1,
            };
            self.nodes.extend([Node::leaf(0); 2]);
            live[k] = Some(Live { node, sums: left });
            live[width + k] = Some(Live {
                node: node + 1,
                sums: right,
            });
        }
        if !any {
            live.truncate(width);
        }
        Ok(any)
    }

    /// Makes the nodes left leaves and returns their values, and by node its leaf.
    fn end(&mut self, level: &Level) -> Result<(Vec<f64>, [u8; 2 * MOST])> {
        let mut values = try_vec(level.live.iter().flatten().count(), 0.0)?;
        let mut leaf = [0u8; 2 * MOST];
        let all = level.live.iter().zip(&mut leaf);
        let all = all.filter_map(|(l, leaf)| Some(((*l)?, leaf)));
        for (i, (value, (l, leaf))) in values.iter_mut().zip(all).enumerate() {
            *leaf = i as u8;
            self.nodes[l.node] = Node::leaf(i as u32);
            *value = self.value(l.sums);
        }
        Ok((values, leaf))
    }

    /// Gives the smaller child of each node just split the higher of their two
    /// numbers, and notes by a row's node, and whether it goes left, its new one.
    fn smaller(&self, level: &mut Level, alike: bool) {
        let Level {
            live,
            goes: Bytes(goes),
            to: Bytes(to),
            feature,
            ..
        } = level;
        let width = live.len() / 2;
        // How much more goes left than right.
        let mut more = [0i64; 2 * MOST];
        if alike {
            for k in 0..width {
                if let (Some(l), Some(r)) = (live[k], live[width + k]) {
                    more[k] = i64::from(hessian(l.sums)) - i64::from(hessian(r.sums));
                }
            }
        } else {
            let field = self.field;
            let column = self.grower.bins.column(*feature);
            let step = column.len().div_ceil(PEEK).max(1);
            let chunks = field.leaves.iter().zip(column.chunks(field.each));
            for (leaves, column) in chunks {
                let leaves = lock(leaves);
                for (&l, &c) in leaves.iter().zip(column).step_by(step) {
                    more[usize::from(l)] += 2 * i64::from(goes[usize::from(c)]) - 1;
                }
            }
        }
        for (k, [right, left]) in to.as_chunks_mut::<2>().0[..width].iter_mut().enumerate() {
            (*right, *left) = (k as u8, k as u8);
            if live[width + k].is_none() {
                continue;
            }
            if more[k] < 0 {
                live.swap(k, width + k);
                *left = (width + k) as u8;
            } else {
                *right = (width + k) as u8;
            }
        }
    }
}

/// Writes the histogram of a column of so many codes for `half` nodes to `cells`, of
/// the rows of one of the column's tasks.
fn fill_share(
    codes: &[u8],
    stats: &[Two],
    level: &Level,
    share: usize,
    half: usize,
    count: usize,
    cells: &mut Vec<Two>,
) -> Result<()> {
    let cells = grown(cells, 256 * half, 0)?;
    cells[..count * half].fill(0);
    let blocks = level.picked.len();
    let [from, to] = [share, share + 1].map(|s| s * blocks / level.tasks);
    let (picked, first) = (&level.picked[from..to], from * BLOCK);
    let (codes, stats) = (&codes[first..], &stats[first..]);
    let rows = ((to - from) * BLOCK).min(codes.len());
    match half {
        1 if level.live.len() == 1 => fill_all(&codes[..rows], stats, cells),
        1 => fill::<1>(codes, stats, picked, cells),
        2 => fill::<2>(codes, stats, picked, cells),
        4 => fill::<4>(codes, stats, picked, cells),
        8 => fill::<8>(codes, stats, picked, cells),
        16 => fill::<16>(codes, stats, picked, cells),
        32 => fill::<32>(codes, stats, picked, cells),
        _ => fill::<64>(codes, stats, picked, cells),
    }
    Ok(())
}

/// The sum of all `stats`.
fn total(stats: &[Two]) -> Two {
    stats.iter().fold(0, |a, v| a.wrapping_add(*v))
}

/// Adds all rows to the histogram of a column, which has room for 256 codes.
fn fill_all(codes: &[u8], stats: &[Two], hist: &mut [Two]) {
    let Some(hist) = hist.first_chunk_mut::<256>() else {
        return;
    };
    for (&c, s) in codes.iter().zip(stats) {
        let v = &mut hist[usize::from(c)];
        *v = v.wrapping_add(*s);
    }
}

/// Adds the rows picked to the histograms of a column for `W` nodes, which have
/// room for 256 codes.
fn fill<const W: usize>(codes: &[u8], stats: &[Two], blocks: &[Box<Picked>], hist: &mut [Two]) {
    let Some(hist) = hist.as_chunks_mut::<W>().0.first_chunk_mut::<256>() else {
        return;
    };
    let rows = codes.chunks(BLOCK).zip(stats.chunks(BLOCK));
    for (b, (codes, stats)) in blocks.iter().zip(rows) {
        let len = b.len.min(BLOCK);
        let n = codes.len().min(stats.len());
        let (codes, stats) = (&codes[..n], &stats[..n]);
        for (&j, &node) in b.rows[..len].iter().zip(&b.nodes[..len]) {
            let j = usize::from(j);
            if j < n {
                let v = &mut hist[usize::from(codes[j])][usize::from(node) % W];
                *v = v.wrapping_add(stats[j]);
            }
        }
    }
}

/// Adds up what the histogram of a shared column has of the bins of feature `p`, for
/// `width` nodes.
#[inline(always)]
fn apart(cells: &[Two], width: usize, p: &Part, to: &mut [Two]) {
    to.fill(0);
    let run = p.step * width;
    for cells in cells.chunks_exact(p.bins * run) {
        for (to, run) in to.chunks_exact_mut(width).zip(cells.chunks_exact(run)) {
            for cell in run.chunks_exact(width) {
                for (t, v) in to.iter_mut().zip(cell) {
                    *t = t.wrapping_add(*v);
                }
            }
        }
    }
}

/// The histograms of a level's nodes: what `few`, those of the smaller children,
/// leave of their parents', `all`, and then `few`.
#[inline(always)]
fn beside(all: &[Two], few: &[Two], width: usize, to: &mut [Two]) {
    let rows = all.chunks_exact(width).zip(few.chunks_exact(width));
    for (to, (all, few)) in to.chunks_exact_mut(2 * width).zip(rows) {
        let (large, small) = to.split_at_mut(width);
        small.copy_from_slice(few);
        for ((l, a), f) in large.iter_mut().zip(all).zip(few) {
            *l = a.wrapping_sub(*f);
        }
    }
}

/// What a cut that leaves each node `sums` on the left gains it: `g² / (h + λ)` of
/// both children less the node's, as one square over one product, in which
/// nothing large cancels out.
#[inline(always)]
fn score(sums: &[Two], sides: &[Sides], s: &Scale, gains: &mut [f32]) {
    let ([h1, g1], m) = (s.unit, sides.len());
    let all = gains.as_chunks_mut::<LANES>().0.iter_mut();
    for (k, (gains, sums)) in all.zip(sums.as_chunks::<LANES>().0).enumerate() {
        let side = &sides[k % m];
        for j in 0..LANES {
            let (h, g) = (hessian(sums[j]), gradient(sums[j]));
            let (hr, gr) = (side.h[j].wrapping_sub(h), side.g[j].wrapping_sub(g));
            let (a, b) = (h as f32 * h1 + s.lambda, hr as f32 * h1 + s.lambda);
            let d = g as f32 * g1 * b - gr as f32 * g1 * a;
            let gain = d * d * side.both[j] / (a * b) - side.off[j];
            let fits = (h >= s.least) & (hr >= s.least) & (gain > s.floor);
            gains[j] = if fits { gain } else { 0.0 };
        }
    }
}

/// The cut whose `gains`, of `width` nodes each, add up to the most: the first
/// of several.
#[inline(always)]
fn most(gains: &[f32], width: usize) -> (usize, f32) {
    match width {
        1 => most_of::<1>(gains),
        2 => most_of::<2>(gains),
        4 => most_of::<4>(gains),
        8 => most_of::<8>(gains),
        16 => most_of::<16>(gains),
        32 => most_of::<32>(gains),
        64 => most_of::<64>(gains),
        _ => most_of::<128>(gains),
    }
}

#[inline(always)]
fn most_of<const W: usize>(gains: &[f32]) -> (usize, f32) {
    let mut best = (0, 0.0);
    for (i, gains) in gains.as_chunks::<W>().0.iter().enumerate() {
        // Halves onto halves.
        let (mut sums, mut half) = (*gains, W / 2);
        while half > 0 {
            for j in 0..half {
                sums[j] += sums[j + half];
            }
            half /= 2;
        }
        if sums[0] > best.1 {
            best = (i, sums[0]);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::super::bins::Kinds;
    use super::super::quant::{QuantGrower, QuantWork};
    use super::*;
    use crate::linalg::Matrix;
    use crate::ml::tree::grow::Ridge;
    use crate::random::Rng;

    /// Squared error's or a log loss's gain.
    struct Gain(f64);

    impl Criterion for Gain {
        fn dim(&self) -> usize {
            2
        }
        fn leaf_width(&self) -> usize {
            1
        }
        fn score(&self, s: &[f64], _lo: f64, _hi: f64) -> f64 {
            s[1] * s[1] / (s[0] + 1.0)
        }
        fn ridge(&self) -> Option<Ridge> {
            Some(Ridge {
                lambda: 1.0,
                least: self.0,
            })
        }
        fn valid(&self, s: &[f64]) -> bool {
            s[0] >= self.0
        }
        fn leaf(&self, s: &[f64], _lo: f64, _hi: f64, out: &mut [f64]) {
            out[0] = -s[1] / (s[0] + 1.0);
        }
    }

    /// Rows of `d` columns that are amounts, amounts with gaps, whole numbers of
    /// few kinds, and categories, in turn, and Hessians and gradients that follow
    /// some of them.
    fn table(n: usize, d: usize, alike: bool) -> (Bins, Vec<f32>) {
        let mut rng = Rng::seed_from_u64((n * d) as u64);
        let (mut x, mut grads) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let row: Vec<f64> = (0..d)
                .map(|j| match j % 6 {
                    0 => rng.standard_normal(),
                    1 if rng.next_f64() < 0.2 => f64::NAN,
                    1 => rng.next_f64(),
                    2 => (rng.next_f64() * 2.0).floor(),
                    3 => (rng.next_f64() * 9.0).floor(),
                    4 => (rng.next_f64() * 30.0).floor(),
                    _ => (rng.next_f64() * 4.0).floor(),
                })
                .collect();
            let of = |j: usize| row.get(j).copied().unwrap_or(0.0);
            let gap = if of(1).is_nan() { 1.0 } else { of(1) };
            let y = of(0) * of(2) + gap + (of(3) * 2.0).sin() + (of(4) * 1.3).cos();
            let y = y + of(6) * of(5) + 0.3 * rng.standard_normal();
            let h = if alike { 1.0 } else { rng.next_f64() * 0.25 };
            grads.extend([h as f32, (-y * h) as f32]);
            x.extend(row);
        }
        let x = Matrix::from_vec(n, d, x).unwrap();
        let cats: Vec<usize> = (0..d).filter(|j| matches!(j % 6, 4 | 5)).collect();
        let kinds = Kinds::scan(&x, &cats).unwrap();
        (Bins::new(&x, 256, &kinds).unwrap(), grads)
    }

    #[test]
    fn trees_are_those_that_rows_grow() {
        for (n, d, depth) in [
            (300, 3, 4),
            (3_000, 7, 1),
            (3_000, 13, 6),
            (9_000, 30, 6),
            (20_000, 12, 8),
            (60_000, 8, 6),
        ] {
            for alike in [true, false] {
                let (bins, grads) = table(n, d, alike);
                let crit = Gain(if alike { 1.0 } else { 0.5 });
                let config = GrowConfig {
                    max_depth: depth,
                    max_leaves: usize::MAX,
                    min_gain: 0.0,
                    min_split: 0.0,
                    node_features: 0,
                    allow_equal: false,
                    hist_budget: usize::MAX,
                    level_frac: 1.0,
                    node_frac: 1.0,
                    even: true,
                };
                assert!(EvenGrower::takes(&config, &crit, d));
                let mut c = Columns::new(&bins).unwrap();
                let mut work = QuantWork::new(n, 1).unwrap();
                // All features, and then every second one.
                for (seed, step) in [(1, 1), (2, 2)] {
                    let features: Vec<u32> = (0..d as u32).step_by(step).collect();
                    let (mut told, mut other) = (vec![0.0; d], vec![0.0; d]);
                    let sizes = [Size::of(&grads)];
                    assert!(c.load(&grads, &sizes, seed).unwrap());
                    let bins = &bins;
                    let grower = EvenGrower {
                        bins,
                        crit: &crit,
                        config,
                    };
                    let tree = grower.grow(&mut c, &features, &mut told).unwrap();
                    let ready = work.load(bins, &features, None, &grads, seed, Shared(None));
                    assert!(ready.unwrap());
                    work.idx.clear();
                    work.idx.extend(0..n as u32);
                    let grower = QuantGrower {
                        bins,
                        crit: &crit,
                        config,
                        leaf_ranges: true,
                        shared: Shared(None),
                    };
                    let by_rows = grower.grow(&mut work, &mut other).unwrap();
                    let what = format!("{n} rows, {d} columns, depth {depth}, {alike}, {step}");
                    assert_eq!(tree.nodes.len(), by_rows.nodes.len(), "{what}");
                    assert!(tree.nodes.len() > 2 * depth, "{what}");
                    for i in 0..n {
                        let l = tree.leaf_binned(bins, i);
                        assert_eq!(l, usize::from(c.leaves[i]), "{what}, row {i}");
                        let mut way = [0u8];
                        for (level, q) in c.asked.levels().iter().enumerate() {
                            q.ask(&bins.column(q.feature as usize)[i..=i], level, &mut way);
                        }
                        assert_eq!(c.asked.leaves[usize::from(way[0])], c.leaves[i], "{what}");
                        let r = by_rows.leaf_binned(bins, i);
                        let (a, b) = (tree.values[l], by_rows.values[r]);
                        assert!((a - b).abs() <= 1e-12 * b.abs(), "{what}, row {i}: {a} {b}");
                    }
                    for (a, b) in told.iter().zip(&other) {
                        assert!((a - b).abs() <= 1e-9 * (1.0 + b), "{what}: {a} {b}");
                    }
                    let inner = tree.nodes.iter().filter(|n| n.feature != LEAF);
                    let mut asked: Vec<u32> = inner.map(|n| n.feature).collect();
                    asked.dedup();
                    assert!(asked.iter().all(|f| features.contains(f)), "{what}");
                }
            }
        }
    }
}

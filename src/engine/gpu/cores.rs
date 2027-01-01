//! Small networks trained side by side on a GPU with tensor cores.
//!
//! NVIDIA's GPUs since Ampere multiply small matrices whose numbers lie in the
//! registers of 32 threads, more of them in a clock than any other way. Here
//! two kernels do with that what `nets` does with six or more: one takes a
//! group's rows through a network and back, and one moves the weights by what
//! came of it. Factors have 16 bits, sums 32.
//!
//! A row of the table is a record of its places in the columns, of 16 bits
//! each, and its goal, which another kernel makes of its numbers. Those of the
//! rows held back come last.
//!
//! A step is so short that it mostly waits for memory. So kernels ask for what
//! they need long before they do, and as much as they can at the same time.

mod rows;
mod shape;
mod step;
mod turn;

use super::dialect::GROUP;
use super::mem::{bring, launch, launch_of, Mem, MANY};
use super::nets::{Goal, Plan, Rates, Ways, KNOTS, LOT};
use super::text::{bits, bytes, int};
use super::Driver;
use crate::error::{Result, StatError};
use crate::map::bytes_of;
use crate::ml::try_vec;
use shape::{Sizes, THREADS};
use std::sync::Arc;

const SHAPE: StatError = StatError::InvalidParameter("a network of another shape");
const UNTOLD: StatError = StatError::InvalidParameter("no rows told");

/// Networks that learn on a device.
pub(crate) struct Cores {
    dev: Arc<dyn Driver>,
    s: Sizes,
    k: Kernels,
    networks: usize,
    bent: usize,
    batch: usize,
    /// The rows learned from, which come first, and those held back, of which
    /// `part` have their losses summed up together.
    fit: usize,
    held: usize,
    part: usize,
    table: Mem,
    /// Where each row is among the records, if the steps are told their rows.
    places: Vec<i32>,
    /// The rows that the steps take. The other memory is that of the steps told
    /// before, which may still run.
    takes: [Mem; 2],
    told: usize,
    done: usize,
    /// Where the lines of columns start and how much they rise in a step.
    lines: Mem,
    pieces: Mem,
    /// What the rates of each layer's turned weights are multiplied by.
    rates: Mem,
    /// What the slopes of the loss are multiplied by on their way back.
    lift: f32,
    /// The networks' numbers one after another, then those of the pieces of
    /// columns that bend; and their moments.
    w: Mem,
    first: Mem,
    second: Mem,
    /// What steps compute with: the numbers but for those of pieces, what each
    /// piece is worth, and what of bending is so everywhere.
    now: Mem,
    worth: Mem,
    fixed: Mem,
    /// What came of each group's rows: the gradient, and the slopes by pieces.
    parts: Mem,
    slopes: Mem,
    /// The loss of each row held back, the sums of each part's, and what the
    /// networks say of each row.
    losses: Mem,
    sums: Vec<f32>,
    said: Mem,
    /// Where the numbers of a network lie, in the order that the CPU has them
    /// in: of one with bends and of one without.
    at: [Vec<u32>; 2],
    errors: Mem,
}

struct Kernels {
    place: u64,
    step: u64,
    test: u64,
    turn: u64,
    order: u64,
}

/// How weights move, for the kernels.
fn text(w: &Ways) -> String {
    let [first, second] = w.betas;
    let mut t = format!(
        "#define MOMENTUM {:?}f\n#define FIRST {first:?}f\n#define SECOND {second:?}f\n",
        w.momentum
    );
    for (i, turn) in w.turns.iter().enumerate() {
        for (name, by) in ["A", "B", "C"].iter().zip(turn) {
            t += &format!("#define {name}{i} {by:?}f\n");
        }
    }
    t
}

/// The power of two that the slopes of the loss are multiplied by, so that
/// numbers of 16 bits have room for them. The most that there is room for is
/// 65,504, and the least step 6e-8.
fn lift(goal: &Goal<'_>) -> f32 {
    let most = match goal {
        Goal::Squares(y) => 2.0 * y.iter().fold(0.0, |m: f32, y| m.max(y.abs())),
        Goal::Counts(y) => y.iter().fold(0.0, |m: f32, y| m.max(y.abs())),
        Goal::Classes(_) => 1.0,
    };
    let mut lift = 16.0;
    while lift > f32::MIN_POSITIVE && lift * most > 4096.0 {
        lift /= 2.0;
    }
    lift
}

/// The order in which the rows of a table lie: those learned from as they come,
/// then those held back.
struct Order<'a> {
    rows: usize,
    held: &'a [u32],
    /// Those held back as they come.
    sorted: Vec<u32>,
}

impl<'a> Order<'a> {
    fn new(rows: usize, held: &'a [u32]) -> Result<Self> {
        let mut sorted = try_vec(held.len(), 0)?;
        sorted.copy_from_slice(held);
        sorted.sort_unstable();
        Ok(Self { rows, held, sorted })
    }

    /// Writes which rows lie from place `at` on to `to`.
    fn fill(&self, at: usize, to: &mut [u32]) {
        let fit = self.rows - self.held.len();
        let held = self.held.iter().skip(at.saturating_sub(fit));
        let (own, rest) = to.split_at_mut(fit.saturating_sub(at).min(to.len()));
        rest.iter_mut().zip(held).for_each(|(to, &r)| *to = r);
        // Those held back before a row are those that leave too few others
        // before them.
        let short = |before: usize, at: usize| {
            let r = self.sorted.get(before).map(|&r| r as usize);
            r.is_some_and(|r| r - before <= at)
        };
        let (mut before, mut end) = (0, self.sorted.len());
        while before < end {
            let mid = usize::midpoint(before, end);
            if short(mid, at) {
                before = mid + 1;
            } else {
                end = mid;
            }
        }
        for (to, at) in own.iter_mut().zip(at..) {
            while short(before, at) {
                before += 1;
            }
            *to = (at + before) as u32;
        }
    }
}

/// Has the kernel `place` make the records of a plan's table, in that order.
fn record(
    dev: &Arc<dyn Driver>,
    place: u64,
    s: &Sizes,
    plan: &Plan<'_>,
    order: &Order<'_>,
    errors: &Mem,
) -> Result<Mem> {
    let (d, wide) = (s.columns, s.columns + 1);
    let mut table = Mem::new(dev, order.rows * s.stride)?;
    let (mut marks, mut which) = (Vec::new(), Vec::new());
    for m in &plan.marks {
        let rest = [[0.0; 2]; KNOTS - 1];
        let all = m.pieces.iter().chain(&rest).take(KNOTS - 1);
        marks.extend(all.flatten());
        which.extend([m.column, m.pieces.len()].map(int));
    }
    let mut held = [Mem::new(dev, marks.len())?, Mem::new(dev, which.len())?];
    held[0].write(bytes_of(&marks))?;
    held[1].write(bytes(&which))?;
    let mut raw = Mem::new(dev, MANY.min(order.rows) * wide)?;

    let fill = |from: usize, to: &mut [f32]| {
        for (i, to) in to.chunks_mut(LOT * wide).enumerate() {
            let mut rows = [0; LOT];
            let rows = &mut rows[..to.len() / wide];
            order.fill(from + i * LOT, rows);
            (plan.numbers)(rows, to);
            // The last word is any number of 32 bits.
            for (to, &r) in to[d..].iter_mut().step_by(wide).zip(&*rows) {
                *to = match plan.goal {
                    Goal::Squares(y) | Goal::Counts(y) => y[r as usize],
                    Goal::Classes(y) => f32::from_bits(y[r as usize] as u32),
                };
            }
        }
    };
    bring([order.rows, wide], fill, |from, own| {
        raw.write(bytes_of(own))?;
        let rows = own.len() / wide;
        launch(
            &**dev,
            place,
            u32::try_from(rows.div_ceil(GROUP)).unwrap_or(u32::MAX),
            &[
                table.written(),
                raw.device()?,
                held[0].device()?,
                held[1].device()?,
            ],
            &[from, rows, d, s.stride].map(int),
            errors,
        )
    })?;
    Ok(table)
}

impl Cores {
    /// Brings a table and networks to a device, if it has tensor cores and the
    /// networks are small enough. Whoever calls it has checked the plan, which
    /// is for that many `rows`.
    pub(super) fn new(
        dev: &Arc<dyn Driver>,
        plan: &Plan<'_>,
        rows: usize,
        start: &[Vec<f32>],
    ) -> Result<Option<Self>> {
        let (held, networks) = (plan.held.len(), plan.networks);
        let bends = plan.cells.len().saturating_sub(1);
        let (bend, bent) = match plan.bent {
            0 => (0, 0),
            _ if bends == 0 => (0, 0),
            bent => (bends, bent),
        };
        let shape = Sizes::new(plan.columns, bend, plan.outs, plan.goal.kind());
        let Some(mut s) = shape.filter(|_| dev.cores() > 0 && held < rows) else {
            return Ok(None);
        };
        // Smaller groups, if that makes no more of them, or so few that each can
        // run by itself.
        let groups = |rows: usize| networks * plan.batch.div_ceil(rows);
        if groups(s.rows() / s.tall) <= dev.cores().max(groups(s.rows())) {
            s.tall = 1;
        }
        // The numbers of a network's pieces, and all numbers.
        let own = s.bend * s.hidden[0] * 16;
        let count = networks * s.size + bent * own;
        let parts = networks * plan.batch.div_ceil(s.rows());
        let fit = rows - held;
        let takes = match plan.told {
            true => plan.steps.saturating_mul(networks * plan.batch),
            false => fit.saturating_mul(networks),
        };
        // The kernels count in whole numbers of 32 bits.
        let sizes = [rows * s.stride, takes, count, parts * s.size, parts * own];
        if sizes.iter().any(|&n| n > i32::MAX as usize / 2) {
            return Ok(None);
        }

        let new = |n: usize| Mem::new(dev, n);
        let with = |v: &[u8]| {
            let mut m = new(v.len() / 4)?;
            m.write(v)?;
            Ok::<_, StatError>(m)
        };
        let zeros = |n: usize| with(bytes_of(&try_vec(n, 0.0f32)?));
        let d = dev.dialect();
        let [step, test, turn] = shape::sources(d, &s, &text(&plan.ways));
        let k = Kernels {
            place: dev.compile(&shape::placing(d))?,
            step: dev.compile(&step)?,
            test: dev.compile(&test)?,
            turn: dev.compile(&turn)?,
            order: dev.compile(&shape::shuffle(d))?,
        };

        let order = Order::new(rows, plan.held)?;
        let errors = with(&[0; 4])?;
        let table = record(dev, k.place, &s, plan, &order, &errors)?;
        let mut places = Vec::new();
        if plan.told {
            let mut all = try_vec(rows, 0)?;
            order.fill(0, &mut all);
            places = try_vec(rows, 0i32)?;
            (0..).zip(&all).for_each(|(i, &r)| places[r as usize] = i);
        }

        let ends = plan.lines.iter().flatten().flat_map(|l| l.windows(2));
        let lines: Vec<f32> = ends
            .flat_map(|w| [w[0], (w[1] - w[0]) / shape::STEPS])
            .collect();
        let pieces: Vec<f32> = plan.pieces.iter().flatten().flatten().copied().collect();
        let rates: Vec<f32> = plan.by.iter().flatten().copied().collect();
        let at = [s.places(plan.cells), s.places(&[])];
        let mut w = try_vec(count, 0.0f32)?;
        for (net, start) in start.iter().enumerate() {
            let at = &at[usize::from(net >= bent)];
            if start.len() != at.len() {
                return Err(SHAPE);
            }
            for (at, v) in at.iter().zip(start) {
                w[s.whole(*at, net, networks)] = *v;
            }
        }
        let mut me = Self {
            k,
            networks,
            bent,
            batch: plan.batch,
            fit,
            held,
            part: plan.part,
            table,
            places,
            takes: [new(takes)?, new(if plan.told { takes } else { 0 })?],
            told: 0,
            done: 0,
            lines: with(bytes_of(&lines))?,
            pieces: with(bytes_of(&pieces))?,
            rates: with(bytes_of(&rates))?,
            lift: lift(&plan.goal),
            w: with(bytes_of(&w))?,
            first: zeros(count)?,
            second: zeros(count)?,
            now: zeros(networks * s.now)?,
            worth: new(bent * own / 2)?,
            fixed: zeros(bent * (1 + s.bend) * s.hidden[0])?,
            parts: new(parts * s.size)?,
            slopes: new(parts * own)?,
            losses: new(networks * held)?,
            sums: try_vec(networks * held.div_ceil(plan.part), 0.0)?,
            said: new(networks * held)?,
            at,
            errors,
            s,
            dev: Arc::clone(dev),
        };
        me.push(None, 0)?;
        Ok(Some(me))
    }

    /// Whether it puts the rows in orders of its own.
    pub fn shuffles(&self) -> bool {
        self.places.is_empty()
    }

    /// Puts the rows in a new order for each network, which `key` chooses.
    pub fn shuffle(&mut self, key: u64) -> Result<()> {
        if !self.shuffles() {
            return Err(UNTOLD);
        }
        let halves = [key, key >> 32].map(|k| (k as u32).cast_signed());
        let groups = (self.networks * self.fit).div_ceil(GROUP);
        launch(
            &*self.dev,
            self.k.order,
            u32::try_from(groups).unwrap_or(u32::MAX),
            &[self.takes[0].written()],
            &[int(self.networks), int(self.fit), halves[0], halves[1]],
            &self.errors,
        )?;
        (self.told, self.done) = (self.fit * self.networks, 0);
        Ok(())
    }

    /// Says which rows the next steps take, as `Nets::tell` has it.
    pub fn tell(&mut self, takes: &[i32]) -> Result<()> {
        let place = |r: &i32| self.places.get(usize::try_from(*r).ok()?).copied();
        let own: Option<Vec<i32>> = takes.iter().map(place).collect();
        let own = own.ok_or(StatError::InvalidParameter("no row of that number"))?;
        self.takes.swap(0, 1);
        self.takes[0].write(bytes(&own))?;
        (self.told, self.done) = (own.len(), 0);
        Ok(())
    }

    /// Learns from the next `rows` rows of each network.
    pub fn step(&mut self, rows: usize, rates: &Rates) -> Result<()> {
        let n = self.networks;
        if rows == 0 || rows > self.batch || self.done + rows * n > self.told {
            return Err(UNTOLD);
        }
        // The rows of a network lie together, for a step or for all.
        let (first, each) = match self.shuffles() {
            true => (self.done / n, self.fit),
            false => (self.done, rows),
        };
        self.done += rows * n;
        let parts = rows.div_ceil(self.s.rows());
        let outs = [self.parts.written(), self.slopes.written()];
        self.take(
            self.k.step,
            n * parts,
            &outs,
            &[
                int(parts),
                int(self.bent),
                int(rows),
                int(first),
                int(each),
                bits(self.lift),
            ],
        )?;
        self.push(Some((rates, rows)), parts)
    }

    /// Runs a kernel that takes rows through the networks, in that many groups.
    fn take(&self, kernel: u64, groups: usize, outs: &[u64], params: &[i32]) -> Result<()> {
        let mut bufs = outs.to_vec();
        for m in [
            &self.table,
            &self.takes[0],
            &self.lines,
            &self.now,
            &self.worth,
            &self.fixed,
        ] {
            bufs.push(m.device()?);
        }
        let groups = u32::try_from(groups).unwrap_or(u32::MAX);
        let threads = 32 * self.s.waves;
        launch_of(
            &*self.dev,
            kernel,
            groups,
            threads,
            &bufs,
            params,
            &self.errors,
        )
    }

    /// Moves the weights by what `parts` groups for each network made of so many
    /// rows, if by any, and works out what the next step computes with.
    fn push(&mut self, by: Option<(&Rates, usize)>, parts: usize) -> Result<()> {
        let rates = match by {
            Some((r, rows)) => [
                1.0 / (rows as f32 * self.lift),
                r.turned[0],
                r.turned[1],
                r.bends[0],
                r.bends[1],
                r.last[0],
                r.last[1],
                r.root,
            ],
            None => [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        };
        let mut params = [self.networks, self.bent, parts].map(int).to_vec();
        params.extend(rates.map(bits));
        let bufs = [
            self.w.written(),
            self.first.written(),
            self.second.written(),
            self.now.written(),
            self.worth.written(),
            self.fixed.written(),
            self.parts.device()?,
            self.slopes.device()?,
            self.rates.device()?,
            self.pieces.device()?,
        ];
        let [bends, blocks, lasts] = turn::groups(&self.s);
        let groups = self.bent * bends + self.networks * (blocks + lasts);
        let groups = u32::try_from(groups).unwrap_or(u32::MAX);
        launch_of(
            &*self.dev,
            self.k.turn,
            groups,
            THREADS,
            &bufs,
            &params,
            &self.errors,
        )
    }

    /// The losses of the networks on each part of the rows held back, by
    /// network.
    pub fn test(&mut self) -> Result<&[f32]> {
        if self.held == 0 {
            return Ok(&[]);
        }
        let parts = self.held.div_ceil(self.s.rows());
        let outs = [self.losses.written(), self.said.written()];
        self.take(
            self.k.test,
            self.networks * parts,
            &outs,
            &[parts, self.bent, self.held, self.fit].map(int),
        )?;
        let all = self.losses.host()?.chunks_exact(self.held);
        let parts = all.flat_map(|l| l.chunks(self.part));
        for (sum, losses) in self.sums.iter_mut().zip(parts) {
            *sum = losses.iter().map(|&l| f64::from(l)).sum::<f64>() as f32;
        }
        Ok(&self.sums)
    }

    /// What the networks said of each row held back at the last test, by network:
    /// the number, or how likely they found the row's class.
    pub fn said(&self) -> Result<&[f32]> {
        self.said.host()
    }

    /// Writes the weights of network `net` as the CPU has them to `to`.
    pub fn weights(&self, net: usize, to: &mut Vec<f32>) -> Result<()> {
        let w = self.w.host()?;
        let at = self.at[usize::from(net >= self.bent)].iter();
        to.clear();
        to.extend(at.map(|&at| w[self.s.whole(at, net, self.networks)]));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every network gets all rows once, in an order that no other network, key or
    /// place among the rows tells.
    #[test]
    fn orders_have_every_row_once() {
        for (name, dev) in super::super::tests::devices() {
            if dev.cores() == 0 {
                continue;
            }
            let kernel = dev.compile(&shape::shuffle(dev.dialect())).unwrap();
            let errors = Mem::new(dev, 1).unwrap();
            for (nets, rows) in [(3, 1), (2, 2), (4, 37), (3, 1024), (2, 5000)] {
                let mut last = Vec::new();
                for key in [7u64, 1 << 40, 8] {
                    let mut to = Mem::new(dev, nets * rows).unwrap();
                    let halves = [key, key >> 32].map(|k| (k as u32).cast_signed());
                    launch(
                        &**dev,
                        kernel,
                        (nets * rows).div_ceil(GROUP) as u32,
                        &[to.written()],
                        &[int(nets), int(rows), halves[0], halves[1]],
                        &errors,
                    )
                    .unwrap();
                    let own = to.host().unwrap().iter().map(|v| v.to_bits() as usize);
                    let own: Vec<usize> = own.collect();
                    for order in own.chunks(rows) {
                        let mut all = order.to_vec();
                        all.sort_unstable();
                        assert!(all.into_iter().eq(0..rows), "{name}, {rows} rows");
                    }
                    if rows > 1000 {
                        assert_ne!(own, last);
                        assert_ne!(own[..rows], own[rows..2 * rows]);
                        // As far from where they were as chance has it.
                        let far = |(i, r): (usize, &usize)| (i % rows).abs_diff(*r) as f64;
                        let mean = own.iter().enumerate().map(far).sum::<f64>() / own.len() as f64;
                        let mean = mean / rows as f64;
                        assert!((0.31..0.36).contains(&mean), "{name}, {rows} rows: {mean}");
                    }
                    last = own;
                }
            }
        }
    }
}

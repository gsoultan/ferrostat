//! Training on a GPU, all networks side by side.

use super::super::dense::{start, BENDS, BETAS, MOMENTUM, TURNS};
use super::{try_vec, Net, Target, Task, AWAY, WARM};
use crate::engine::{Device, NetEnter, NetGoal, NetPlan, NetRates, NetWays, Nets};
use crate::error::Result;
use crate::nn::optim::schedule;
use crate::random::Rng;
use looma::prelude::*;

/// Steps whose rows a GPU is told at a time, while it takes those before.
const STEPS: usize = 64;

/// A network whose weights are on the GPU.
struct Pupil {
    rng: Rng,
    /// The rows that it learns from.
    order: Vec<u32>,
    params: Vec<f32>,
    best: Net,
    /// The losses of the epoch kept.
    then: Vec<f64>,
    /// Whether its weights are still numbers.
    going: bool,
}

/// Networks, and what each says of each row held back.
type Taught = (Vec<Net>, Option<Vec<f32>>);

impl Task<'_> {
    /// What a device is to train.
    ///
    /// The first of `rows` writes how they enter, the other their numbers before
    /// that.
    fn plan<'a>(&'a self, networks: usize, told: bool, rows: [&'a NetEnter<'a>; 2]) -> NetPlan<'a> {
        let [bent, straight] = self.bases;
        let outs = &self.widths[1..];
        let inputs = |first: usize| std::iter::once(first).chain(outs.iter().copied());
        let by = (inputs(bent.weights()).zip(inputs(straight.weights())))
            .zip(outs)
            .take(outs.len() - 1)
            .map(|((a, b), &out)| [a, b].map(|inp| (out as f64 / inp as f64).sqrt() as f32));
        let fit = self.order.len() - self.held;
        NetPlan {
            enter: rows[0],
            numbers: rows[1],
            marks: bent.knots().marks(),
            columns: self.widths[0],
            goal: match self.target {
                Target::Values(y) => NetGoal::Squares(y),
                Target::Counts(y) => NetGoal::Counts(y),
                Target::Classes(y) => NetGoal::Classes(y),
            },
            networks,
            bent: self.bent,
            cells: bent.cells(),
            lines: [bent.lines(), straight.lines()],
            pieces: bent.pieces(),
            outs,
            by: by.collect(),
            ways: NetWays {
                momentum: MOMENTUM,
                betas: BETAS.map(|b| b as f32),
                turns: TURNS,
            },
            batch: self.batch,
            told,
            steps: STEPS.min(fit.div_ceil(self.batch)),
            held: &self.order[..self.held],
            part: self.part(self.held),
        }
    }

    /// The rates of step `at` of `steps`, as `Dense::step` has them.
    fn rates(&self, at: usize, steps: usize) -> NetRates {
        let lr = schedule::one_cycle(self.rate, steps, WARM, at);
        let step = i32::try_from(at + 1).unwrap_or(i32::MAX);
        let [c1, c2] = BETAS.map(|b| 1.0 - b.powi(step));
        let bends = lr * BENDS / (self.bases[0].weights() as f64).sqrt();
        let keep = |by: f64| (1.0 - by * self.decay) as f32;
        NetRates {
            turned: [lr as f32, keep(lr)],
            bends: [(bends / c1) as f32, keep(lr)],
            last: [(lr / 2.0 / c1) as f32, keep(lr / 2.0)],
            root: (1.0 / c2) as f32,
        }
    }

    /// Trains the networks of these `seeds` on `device`. Each starts as it
    /// does on the CPU and sees the same rows, in the same order unless the
    /// device makes one of its own.
    ///
    /// Returns them, and what they say of each row held back after the last epoch
    /// if the device tells.
    pub(super) fn afar(&self, device: Device, seeds: &[u64]) -> Result<Taught> {
        let make = |plan: &NetPlan<'_>, start: &[Vec<f32>]| Nets::new(device, plan, start);
        self.taught(make, seeds, false)
    }

    /// Trains them on what `make` brings them to, which is `told` the orders of
    /// the CPU even if it can do without.
    fn taught(
        &self,
        make: impl FnOnce(&NetPlan<'_>, &[Vec<f32>]) -> Result<Nets>,
        seeds: &[u64],
        told: bool,
    ) -> Result<Taught> {
        let fit = &self.order[self.held..];
        let each = fit.len().div_ceil(self.batch);
        let (mut pupils, mut starts) = (Vec::new(), Vec::new());
        for (j, &seed) in seeds.iter().enumerate() {
            let mut rng = Rng::seed_from_u64(seed);
            starts.push(start(self.basis(j), &self.widths[1..], &mut rng)?);
            pupils.push(Pupil {
                rng,
                order: Vec::new(),
                params: Vec::new(),
                best: Net::default(),
                then: try_vec(self.held.div_ceil(self.part(self.held)), f64::INFINITY)?,
                going: true,
            });
        }
        let enter = |rows: &[u32], to: &mut [f32]| self.enter(rows, to);
        let near = |rows: &[u32], to: &mut [f32]| self.bases[0].knots().near(self.x, rows, to);
        let plan = self.plan(seeds.len(), told, [&enter, &near]);
        let mut nets = make(&plan, &starts)?;
        drop(starts);
        let own = nets.shuffles();
        let mut takes = Vec::new();
        if !own {
            takes = try_vec(plan.steps * self.batch * seeds.len(), 0)?;
            for p in &mut pupils {
                p.order = try_vec(fit.len(), 0)?;
                p.order.copy_from_slice(fit);
            }
        }
        let mut now = try_vec(pupils.first().map_or(0, |p| p.then.len()), 0.0f64)?;
        let rows = |step: usize| step * self.batch..fit.len().min((step + 1) * self.batch);
        let shuffle = |pupils: &mut Vec<Pupil>| {
            pupils
                .par_iter_mut()
                .for_each(|p| p.rng.shuffle(&mut p.order));
        };
        shuffle(&mut pupils);
        for epoch in 1..=self.epochs {
            if own {
                nets.shuffle(pupils[0].rng.next_u64())?;
            }
            for from in (0..each).step_by(plan.steps) {
                let some = from..each.min(from + plan.steps);
                if !own {
                    takes.clear();
                    for step in some.clone() {
                        for p in &pupils {
                            let order = p.order[rows(step)].iter();
                            // There are fewer rows than an `i32` counts.
                            takes.extend(order.map(|r| r.cast_signed()));
                        }
                    }
                    nets.tell(&takes)?;
                }
                self.steps.check()?;
                for step in some {
                    let at = (epoch - 1) * each + step;
                    nets.step(rows(step).len(), &self.rates(at, self.epochs * each))?;
                }
            }
            if epoch < self.epochs {
                // The GPU has steps left.
                shuffle(&mut pupils);
            }
            let losses = nets.test()?.to_vec();
            for (j, p) in pupils.iter_mut().enumerate().filter(|(_, p)| p.going) {
                nets.weights(j, &mut p.params)?;
                let losses = losses.iter().skip(j * now.len());
                for (to, l) in now.iter_mut().zip(losses) {
                    *to = f64::from(*l);
                }
                p.going = (p.best).keep(&p.params, epoch, self.epochs, &now, &mut p.then);
            }
            self.steps.add(seeds.len())?;
        }
        let best: Vec<Net> = pupils.into_iter().map(|p| p.best).collect();
        if best.iter().any(|n| n.kept == 0) {
            return Err(AWAY);
        }
        Ok((best, nets.said()?.map(<[f32]>::to_vec)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{lanes, Basis, Entry, Mutex, Nets as Every, Steps};
    use super::*;
    use crate::engine::{school, school_names, tensor_cores};
    use crate::linalg::Matrix;
    use std::sync::Arc;

    /// How far `a` is from `b`, for the size of `b`.
    fn off(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let of = |f: &dyn Fn(usize) -> f32| (0..a.len()).map(|i| f64::from(f(i)).powi(2)).sum();
        let (gap, size): (f64, f64) = (of(&|i| a[i] - b[i]), of(&|i| b[i]));
        (gap / size.max(1e-30)).sqrt()
    }

    /// Even values, two, always one, a few, and some far out with others close
    /// together farther still, or only two; and so on.
    fn table(n: usize, columns: usize, bends: bool, rng: &mut Rng) -> Matrix {
        let mut x: Vec<f64> = Vec::new();
        for _ in 0..n {
            let row = x.len();
            while x.len() < row + columns {
                let v = rng.standard_normal();
                let two = [v, rng.standard_normal()].map(|v| f64::from(u8::from(v > 0.5)));
                let far = if v > 1.0 { 1e6 + 1e-3 * v } else { v.exp() };
                x.extend(match bends {
                    true => [v, two[0], 3.0, (4.0 * rng.next_f64()).floor(), far],
                    false => [two[1], two[0], 1.0, two[1], two[0]],
                });
            }
            x.truncate(row + columns);
        }
        Matrix::from_vec(n, columns, x).unwrap()
    }

    /// What networks are to learn, and from how much.
    struct Lesson<'a> {
        /// A number, a count, or which of so many classes.
        goal: usize,
        many: usize,
        columns: usize,
        bends: bool,
        hidden: &'a [usize],
        /// The rows learned from, those held back and those of a step.
        rows: [usize; 3],
        /// The networks, and those of them whose columns bend.
        nets: [usize; 2],
    }

    /// Checks that these devices learn what the CPU does.
    fn learn(l: &Lesson<'_>, on: &[usize], rng: &mut Rng) {
        let (goal, many, [fit, held, batch]) = (l.goal, l.many, l.rows);
        let n = fit + held;
        let x = table(n, l.columns, l.bends, rng);
        let score = |i: usize| {
            let by = [1.0, -1.0, 0.0, 0.5].into_iter().take(l.columns);
            by.enumerate().map(|(c, by)| by * x[(i, c)]).sum::<f64>() as f32
        };
        let values: Vec<f32> = (0..n)
            .map(|i| match goal {
                0 => score(i),
                _ => score(i).abs().floor(),
            })
            .collect();
        let most = (many as f32 / 4.0).max(1.0);
        let classes: Vec<usize> = (0..n)
            .map(|i| ((score(i).abs() * most) as usize).min(many - 1))
            .collect();
        let bases = Basis::new(&x);
        let mut xs = vec![0.0; n * l.columns];
        bases[0].knots().place(x.as_slice(), &mut xs);
        let mut widths = vec![l.columns];
        widths.extend_from_slice(l.hidden);
        widths.push(many);
        let mut order: Vec<u32> = (0..n as u32).collect();
        rng.shuffle(&mut order);
        let steps = Steps::new(2 * l.nets[0]);
        let mut task = Task {
            steps: &steps,
            order: &order,
            x: &x,
            xs: &xs,
            target: match goal {
                0 => Target::Values(&values),
                1 => Target::Counts(&values),
                _ => Target::Classes(&classes),
            },
            bases: &bases,
            bent: l.nets[1],
            widths: &widths,
            held,
            batch,
            epochs: 2,
            rate: 0.015,
            decay: 0.1,
        };
        let seeds: Vec<u64> = (4..).take(l.nets[0]).collect();
        let own: Vec<Net> = (seeds.iter().enumerate())
            .map(|(j, &s)| task.network(j, &mut Rng::seed_from_u64(s)).unwrap())
            .collect();
        // Devices ask for the rows as they take them.
        task.xs = &[];
        for &i in on {
            // Numbers of 16 bits are off by more.
            let most = if tensor_cores(i) { 5e-3 } else { 2e-3 };
            let name = format!(
                "{}, goal {goal}, {} columns, {:?}, {batch} rows",
                school_names()[i],
                l.columns,
                l.hidden
            );
            let one = |plan: &NetPlan<'_>, start: &[Vec<f32>]| school(i, plan, start);
            let (mut nets, said) = task.taught(one, &seeds, true).unwrap();
            for (j, (a, b)) in nets.iter().zip(&own).enumerate() {
                assert_eq!(a.kept, b.kept);
                let off = off(&a.params, &b.params);
                assert!(off < most, "{name}, network {j}: {off}");
            }
            let Some(said) = said else { continue };
            // The CPU says the same of the rows held back.
            for (j, net) in nets.iter_mut().enumerate() {
                net.settle(task.basis(j), widths[1]).unwrap();
                net.share = 1.0;
            }
            let mut nets = Every {
                entry: Entry::Knots(Arc::clone(bases[0].knots())),
                lanes: Mutex::new(lanes(&widths).unwrap()),
                widths: widths.clone(),
                each: nets,
                epochs: 2,
            };
            let told = nets.told(&task, None).unwrap();
            assert_eq!(said.len(), seeds.len() * held);
            for (j, (told, said)) in told.iter().zip(said.chunks(held.max(1))).enumerate() {
                let last = nets.each[j].kept == 2;
                for (a, b) in told.iter().zip(said).filter(|_| last) {
                    let off = (a - b).abs() / b.abs().max(1.0);
                    assert!(off < most as f32, "{name}, network {j}: {a}, not {b}");
                }
            }
        }
    }

    /// Every device learns what the CPU does: all goals, few columns and many,
    /// that bend and not, layers of any width, few rows in the last batch.
    #[test]
    fn devices_learn_as_the_cpu_does() {
        let mut rng = Rng::seed_from_u64(3);
        let all: Vec<usize> = (0..school_names().len()).collect();
        for (goal, many, columns, bends, hidden, batch) in [
            (0, 1, 5, true, &[16, 24, 8][..], 140),
            (1, 1, 5, true, &[80, 40], 140),
            (1, 1, 5, true, &[32, 32], 140),
            (2, 3, 5, true, &[64, 8], 140),
            (2, 3, 5, true, &[40, 33, 32], 140),
            (2, 3, 5, false, &[32], 140),
            (0, 1, 5, true, &[64, 32, 48], 140),
            (1, 1, 5, true, &[48, 64], 140),
            (2, 3, 5, true, &[32, 32, 32, 32], 140),
            (2, 20, 40, true, &[32, 48], 140),
            (0, 1, 35, false, &[32, 32], 110),
        ] {
            let lesson = Lesson {
                goal,
                many,
                columns,
                bends,
                hidden,
                rows: [450, 70, batch],
                nets: [3, 2],
            };
            learn(&lesson, &all, &mut rng);
        }
    }

    /// So do tensor cores for the shapes that share their work out in other ways:
    /// a single column, so many that a group has fewer waves, two classes and
    /// as many as they take, a row a step, or one more than a group takes.
    #[test]
    fn tensor_cores_learn_any_shape() {
        let mut rng = Rng::seed_from_u64(8);
        let Some(on) = (0..school_names().len()).find(|&i| tensor_cores(i)) else {
            return;
        };
        for (goal, many, columns, hidden, rows, nets) in [
            (0, 1, 1, &[64, 64, 64, 64][..], [129, 9, 64], [2, 1]),
            (2, 2, 7, &[32, 64], [131, 9, 65], [1, 1]),
            (1, 1, 203, &[48, 32], [100, 7, 33], [2, 2]),
            (0, 1, 700, &[32], [40, 5, 17], [2, 1]),
            (2, 64, 17, &[64, 48], [385, 65, 128], [4, 3]),
            (0, 1, 3, &[32, 48, 64], [6, 2, 1], [3, 0]),
            (1, 1, 24, &[32, 32, 32, 32, 32], [300, 129, 150], [5, 3]),
        ] {
            let lesson = Lesson {
                goal,
                many,
                columns,
                bends: true,
                hidden,
                rows,
                nets,
            };
            learn(&lesson, &[on], &mut rng);
        }
    }
}

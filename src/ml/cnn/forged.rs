//! Training and answers on a GPU: what they take, and the network as the CPU
//! keeps it.

use super::files::{Chapter, Row};
use super::net::{Net, Rates, SHARD};
use super::{FittedConvClassifier, Pictures, Pixels, View};
use crate::engine::{
    self, Device, PictureLayer, PicturePlan, PictureWeights, Pupil, Seer, Take, PICTURE_SHARD,
};
use crate::error::{Result, StatError};
use crate::watch::Steps;

/// Steps whose pictures a GPU is told at a time. It runs dry while it is told.
const STEPS: usize = 32;
/// The most bytes of pictures that a GPU has at a time: its kernels count in 32
/// bits.
pub(super) const MOST: usize = i32::MAX as usize / 2;

// Both normalize as many pictures together.
const _: () = assert!(SHARD == PICTURE_SHARD);

/// The pictures to learn from.
#[derive(Clone, Copy)]
pub(super) struct Lesson<'a> {
    pub x: &'a Pictures<'a>,
    pub scale: &'a [[f32; 2]],
    pub y: &'a [usize],
    pub smooth: f32,
}

impl<'a> Lesson<'a> {
    /// What a device is to train.
    pub fn plan(&self, net: &Net, batch: usize, steps: usize) -> PicturePlan<'a> {
        let layer = |s: &super::wino::Shape| PictureLayer {
            h: s.h,
            w: s.w,
            inp: s.inp,
            out: s.out,
            pool: s.pool,
        };
        PicturePlan {
            pixels: self.x.pixels.into(),
            size: self.x.size,
            apart: self.x.apart(),
            classes: net.plan.classes,
            labels: self.y,
            scale: self.scale,
            batch,
            layers: net.plan.layers.iter().map(layer).collect(),
            smooth: self.smooth,
            room: 0,
            steps,
        }
    }

    /// `net` on a device, which is to learn for `total` steps of `batch` pictures,
    /// which `watched` is told of. If the pictures of `x` are none, there is room
    /// for twice `room` others.
    pub fn start<'b>(
        &self,
        device: Device,
        mut net: Net,
        batch: usize,
        room: usize,
        (total, watched): (usize, &'b Steps),
    ) -> Result<Taught<'b>> {
        let mut plan = self.plan(&net, batch, STEPS.min(total));
        plan.room = 2 * room;
        let pupil = Pupil::new(device, &plan, &give(&mut net))?;
        Ok(Taught::new(pupil, net, &plan, watched))
    }
}

/// A network that learns on a device. It is told of several steps at a time.
pub(super) struct Taught<'a> {
    pupil: Pupil,
    /// The network without its numbers.
    net: Net,
    /// The pictures and rates of the steps that it has yet to be told, `most` at
    /// most.
    takes: Vec<Take>,
    rates: Vec<Rates>,
    most: usize,
    /// The pictures of a chapter at most, and the classes of the last.
    room: usize,
    classes: Vec<usize>,
    /// The steps that it was told of, and what is told of those that are taken.
    told: usize,
    watched: &'a Steps,
}

impl<'a> Taught<'a> {
    /// `net`, whose numbers `pupil` has.
    fn new(pupil: Pupil, net: Net, plan: &PicturePlan<'_>, watched: &'a Steps) -> Self {
        Self {
            pupil,
            net,
            takes: Vec::with_capacity(plan.steps * plan.batch),
            rates: Vec::with_capacity(plan.steps),
            classes: Vec::with_capacity(plan.room / 2),
            most: plan.steps,
            room: plan.room / 2,
            told: 0,
            watched,
        }
    }

    /// Brings chapter `c` in place of the one that was in this half.
    pub fn bring(&mut self, half: usize, c: &Chapter, y: &[usize]) -> Result<()> {
        // These may learn from those that were there.
        self.send()?;
        self.classes.clear();
        self.classes.extend(c.ids.iter().map(|&i| y[i]));
        (self.pupil).bring(half * self.room, c.pixels(), &self.classes)
    }

    /// Takes a step with these pictures, at some time.
    pub fn step(&mut self, rates: Rates, rows: impl Iterator<Item = (Row, View)>) -> Result<()> {
        if self.rates.len() == self.most {
            self.send()?;
        }
        let at = |r: Row| r.half * self.room + r.at;
        self.takes.extend(rows.map(|(r, view)| seen(at(r), view)));
        self.rates.push(rates);
        Ok(())
    }

    /// Has it take the steps that wait, once those before are taken.
    pub fn send(&mut self) -> Result<()> {
        if self.rates.is_empty() {
            return Ok(());
        }
        // This waits for the steps before, after which the fit may be stopped.
        self.pupil.tell(&self.takes)?;
        self.watched.reach(self.told)?;
        self.told += self.rates.len();
        self.takes.clear();
        self.rates
            .drain(..)
            .try_for_each(|r| self.pupil.step(r.into()))
    }

    /// The network, once all steps are taken.
    pub fn end(mut self) -> Result<Net> {
        self.send()?;
        take(&mut self.net, self.pupil.weights()?)?;
        self.watched.reach(self.told)?;
        Ok(self.net)
    }
}

/// The numbers of `net`, which it is without until [`take`].
pub(super) fn give(net: &mut Net) -> PictureWeights {
    let own = std::mem::take::<Vec<f32>>;
    let layers = net.layers.iter_mut();
    PictureWeights {
        layers: layers
            .map(|l| [&mut l.w, &mut l.bias, &mut l.mean, &mut l.var].map(own))
            .collect(),
        mix: own(&mut net.mix),
        offset: own(&mut net.offset),
        head: own(&mut net.head),
    }
}

/// A network on a GPU, and whether for pictures of bytes.
pub(super) struct Away {
    bytes: bool,
    seer: Seer,
}

impl FittedConvClassifier {
    /// What a device needs to answer for pictures like `x`, and in how many
    /// ways it looks at them.
    fn away<T>(
        &self,
        x: &Pictures<'_>,
        make: impl FnOnce(&PicturePlan<'_>, &PictureWeights, usize) -> T,
    ) -> T {
        let none = Pictures {
            pixels: match x.pixels {
                Pixels::Bytes(_) => Pixels::Bytes(&[]),
                Pixels::Floats(_) => Pixels::Floats(&[]),
            },
            ..*x
        };
        let lesson = Lesson {
            x: &none,
            scale: &self.scale,
            y: &[],
            smooth: 0.0,
        };
        let weights = give(&mut self.net.clone());
        make(
            &lesson.plan(&self.net, 1, 1),
            &weights,
            self.views().count(),
        )
    }

    /// Writes what the network says of each picture, not yet probabilities, as
    /// its device works it out.
    pub(super) fn answer_afar(&self, x: &Pictures<'_>, out: &mut [f32]) -> Result<()> {
        // What a panic may have left half done is not looked at.
        let mut kept = self.away.lock().unwrap_or_else(|e| {
            let mut kept = e.into_inner();
            *kept = None;
            kept
        });
        let bytes = matches!(x.pixels, Pixels::Bytes(_));
        let ready = match kept.take() {
            Some(a) if a.bytes == bytes => a,
            _ => Away {
                bytes,
                seer: self.away(x, |plan, w, ways| Seer::new(self.device, plan, w, ways))?,
            },
        };
        // One that failed is not kept.
        let away = kept.insert(ready);
        let done = self.ask(&mut away.seer, x, out);
        if done.is_err() {
            *kept = None;
        }
        done
    }

    fn ask(&self, seer: &mut Seer, x: &Pictures<'_>, out: &mut [f32]) -> Result<()> {
        let mut ways = [(seen(0, View::default()), 0.0); 6];
        let mut n = 0;
        for (to, (view, share)) in ways.iter_mut().zip(self.views()) {
            *to = (seen(0, view), share);
            n += 1;
        }
        seer.answer(x.pixels.into(), x.apart(), &ways[..n], out)
    }
}

impl<'a> From<Pixels<'a>> for engine::Pixels<'a> {
    fn from(p: Pixels<'a>) -> Self {
        match p {
            Pixels::Bytes(p) => Self::Bytes(p),
            Pixels::Floats(p) => Self::Floats(p),
        }
    }
}

/// Gives `net` numbers.
pub(super) fn take(net: &mut Net, from: PictureWeights) -> Result<()> {
    let all = [&from.mix, &from.offset, &from.head];
    let all = all.into_iter().chain(from.layers.iter().flatten());
    if !all.flatten().all(|w| w.is_finite()) {
        return Err(StatError::InvalidParameter(
            "the GPU's network has no numbers",
        ));
    }
    (net.mix, net.offset, net.head) = (from.mix, from.offset, from.head);
    for (l, w) in net.layers.iter_mut().zip(from.layers) {
        [l.w, l.bias, l.mean, l.var] = w;
    }
    Ok(())
}

/// Picture `row`, looked at so.
pub(super) fn seen(row: usize, view: View) -> Take {
    Take {
        row,
        flip: view.flip,
        down: view.down,
        right: view.right,
    }
}

impl From<Rates> for engine::PictureRates {
    fn from(r: Rates) -> Self {
        Self {
            turn: r.turn,
            bias: r.bias,
            head: r.head,
            offset: r.offset,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::net::{Goal, Plan, Trainer};
    use super::super::wino::Way;
    use super::*;
    use crate::engine::{pupils, seers, twins};
    use crate::random::Rng;
    use crate::watch::{self, Watcher};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// How far `a` is from `b`, for the size of `b`.
    fn off(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let of = |f: &dyn Fn(usize) -> f32| (0..a.len()).map(|i| f64::from(f(i)).powi(2)).sum();
        let (gap, size): (f64, f64) = (of(&|i| a[i] - b[i]), of(&|i| b[i]));
        (gap / size.max(1e-30)).sqrt()
    }

    /// Every device learns what the CPU does, whatever the pictures' size and
    /// however few go through at a time.
    #[test]
    fn devices_learn_as_the_cpu_does() {
        let mut rng = Rng::seed_from_u64(5);
        let cases = [
            ([9, 8, 2], &[12, 20][..], false, false, 64, None),
            ([16, 13, 3], &[40], true, true, 128, None),
            ([5, 5, 1], &[8], false, true, 1000, None),
            // More come out of a layer than go in at all taps together.
            ([5, 5, 1], &[150], false, true, 1000, None),
            // Of 32 and 48 tiles, a shard at the points at a time.
            ([16, 32, 3], &[16], false, true, 150, Some(0)),
            ([24, 31, 3], &[12, 24], false, true, 128, Some(0)),
        ];
        let mut alike = BTreeMap::new();
        for (size, widths, planes, bytes, lot, near) in cases {
            let (n, batch, classes) = (170, 150, 5);
            let each: usize = size.iter().product();
            let y: Vec<usize> = (0..n).map(|i| i * 7 % classes).collect();
            let floats: Vec<f32> = (0..n * each)
                .map(|i| {
                    let own = ((i % each) * (y[i / each] + 1) % 17) as f32;
                    128.0 + 30.0 * rng.standard_normal() as f32 + 4.0 * own
                })
                .collect();
            let pixels: Vec<u8> = floats.iter().map(|v| *v as u8).collect();
            let mut x = if bytes {
                Pictures::new(&pixels, size)
            } else {
                Pictures::floats(&floats, size)
            }
            .unwrap();
            if planes {
                x = x.planes();
            }
            let scale = x.scale().unwrap();
            let mut plan = Plan::new(size, widths, classes);
            for s in &mut plan.layers {
                s.way = Way::whole(s.inp);
            }
            let draw = |i: usize, to: &mut [f32]| x.draw(i, View::default(), &scale, to);
            let net = Net::new(plan, 50, draw, &mut rng).unwrap();
            let lesson = Lesson {
                x: &x,
                scale: &scale,
                y: &y,
                smooth: 0.2,
            };
            let steps = 2;
            let views: Vec<(usize, View)> = (0..steps * batch)
                .map(|i| {
                    let mut go = || (rng.next_f64() * 5.0) as isize - 2;
                    let (down, right) = (go(), go());
                    let flip = i % 3 == 0;
                    (i * 11 % n, View { flip, down, right })
                })
                .collect();
            let rates = |step: usize| Rates {
                turn: 0.17,
                bias: [0.053, 0.0076, 0.1],
                head: [0.67, 0.0006, 0.5],
                offset: [if step == 0 { 0.053 } else { 0.0 }, 0.0076, 0.1],
            };
            let mut t = Trainer::new(net.clone(), batch).unwrap();
            let learn = |(step, views): (usize, &[(usize, View)])| {
                let classes: Vec<usize> = views.iter().map(|v| y[v.0]).collect();
                let goal = Goal {
                    classes: &classes,
                    smooth: 0.2,
                };
                let fill = |i: usize, to: &mut [f32]| x.draw(views[i].0, views[i].1, &scale, to);
                t.step(goal, rates(step), fill).unwrap();
                t.net.clone()
            };
            let wants: Vec<Net> = views.chunks(batch).enumerate().map(learn).collect();
            let takes: Vec<Take> = views.iter().map(|v| seen(v.0, v.1)).collect();
            let plan = lesson.plan(&net, batch, steps);
            let every = (1..=steps).flat_map(|taken| {
                let all = pupils(&plan, &give(&mut net.clone()), lot, near);
                all.into_iter().map(move |p| (taken, p))
            });
            for (taken, (name, digits, pupil)) in every {
                let mut pupil = pupil.unwrap();
                pupil.tell(&takes[..taken * batch]).unwrap();
                for step in 0..taken {
                    pupil.step(rates(step).into()).unwrap();
                }
                assert!(pupil.step(rates(0).into()).is_err());
                let (mut got, want) = (net.clone(), &wants[taken - 1]);
                take(&mut got, pupil.weights().unwrap()).unwrap();
                assert_eq!(got.mix, want.mix);
                // Turning a gradient makes most of its least directions, and so
                // of how numbers are rounded, most of all to 16 and to 8 bits. It also
                // does of which one is the largest where two are as good as the same.
                // The steps after the first build on that.
                let most = match (digits, taken) {
                    (4, 1) => 0.2,
                    (4, _) => 0.4,
                    (11, 1) => 0.06,
                    (11, _) => 0.3,
                    (_, 1) => 0.003,
                    (_, _) => 0.02,
                };
                // The slopes by an offset or a bias all but cancel.
                let (few, room) = match digits {
                    4 => (0.15, 10.0),
                    11 => (0.02, 2.5),
                    _ => (5e-4, 1.0),
                };
                let mut worst = 0.0f64;
                let mut near = |what: &str, a: &[f32], b: &[f32], room: f64| {
                    let off = off(a, b) / room;
                    assert!(off < most, "{name}, {size:?}, {taken}, {what}: {off}");
                    worst = worst.max(off);
                };
                near("offsets", &got.offset, &want.offset, 2.0 * room);
                near("head", &got.head, &want.head, 1.0);
                for (a, b) in got.layers.iter().zip(&want.layers) {
                    near("weights", &a.w, &b.w, 1.0);
                    near("bias", &a.bias, &b.bias, room);
                    near("means", &a.mean, &b.mean, 1.0);
                    near("variances", &a.var, &b.var, 1.0);
                }
                println!("{name}, {size:?}, {taken}: {worst:.6} off at most");
                if taken == 1 {
                    *alike.entry(name).or_insert(0) += usize::from(worst < few);
                }
            }
        }
        for (name, n) in alike {
            assert!(3 * n > cases.len(), "{name}: {n} sizes alike");
        }
    }

    /// Has `run` learn from pictures of noise with a small network and a large one. It
    /// is given their widths, plan and weights, and what so many steps take.
    fn with_noise(
        steps: usize,
        run: impl Fn(&[usize], &PicturePlan<'_>, &PictureWeights, &[Take]),
    ) {
        let (n, batch, classes, size) = (4096, 1024, 10, [32, 32, 3]);
        let mut rng = Rng::seed_from_u64(3);
        let mut below = |n: usize| (rng.next_f64() * n as f64) as usize;
        let pixels: Vec<u8> = (0..n * 3072).map(|_| below(256) as u8).collect();
        let y: Vec<usize> = (0..n).map(|_| below(classes)).collect();
        let x = Pictures::new(&pixels, size).unwrap();
        let scale = x.scale().unwrap();
        let takes: Vec<Take> = (0..steps * batch)
            .map(|i| seen(i % n, View::default()))
            .collect();
        for widths in [[32, 64, 128], [64, 256, 256]] {
            let draw = |i: usize, to: &mut [f32]| x.draw(i, View::default(), &scale, to);
            let mut rng = Rng::seed_from_u64(4);
            let net = Net::new(Plan::new(size, &widths, classes), 500, draw, &mut rng).unwrap();
            let lesson = Lesson {
                x: &x,
                scale: &scale,
                y: &y,
                smooth: 0.2,
            };
            let plan = lesson.plan(&net, batch, steps);
            run(&widths, &plan, &give(&mut net.clone()), &takes);
        }
    }

    /// Rates that learn a little.
    fn slow() -> Rates {
        Rates {
            turn: 0.1,
            bias: [0.05, 0.0076, 0.1],
            head: [0.6, 0.0006, 0.5],
            offset: [0.0, 0.0076, 0.1],
        }
    }

    /// How long a picture takes on every device by how many of them go through at
    /// a time, and with `FERROSTAT_CLOCK` where that goes.
    #[test]
    #[ignore = "measures"]
    fn devices_by_lots() {
        let steps = 8;
        with_noise(steps, |widths, plan, start, takes| {
            for lot in [64, 128, 256, 512, 1024] {
                for (name, _, pupil) in pupils(plan, start, lot, None) {
                    let mut pupil = pupil.unwrap();
                    pupil.tell(takes).unwrap();
                    // The first time is for the device to get going.
                    let [_, (told, took, clock)] = [0, 1].map(|_| {
                        let start = std::time::Instant::now();
                        (0..steps).for_each(|_| pupil.step(slow().into()).unwrap());
                        let told = start.elapsed();
                        // This waits for the steps.
                        pupil.tell(takes).unwrap();
                        (told, start.elapsed(), pupil.clock())
                    });
                    let each = |t: std::time::Duration| 1e6 * t.as_secs_f64() / takes.len() as f64;
                    println!(
                        "{name}, {widths:?}, {lot} at a time: {:.3} us a picture, {:.3} to ask",
                        each(took),
                        each(told),
                    );
                    if let Some(clock) = clock {
                        println!("{clock}");
                    }
                }
            }
        });
    }

    /// How long a picture takes on a CUDA device on which networks learn side by side,
    /// each with a queue of its own, by the pictures and the megabytes of points at a
    /// time.
    #[test]
    #[ignore = "measures"]
    fn devices_side_by_side() {
        let steps = 8;
        with_noise(steps, |widths, plan, start, takes| {
            for (lot, near) in [
                (256, 24),
                (256, 12),
                (256, 6),
                (128, 24),
                (128, 12),
                (128, 6),
                (64, 12),
                (64, 6),
            ] {
                for many in 1..=3 {
                    let mut all = twins(plan, start, [lot, near << 20], many).unwrap();
                    let gate = std::sync::Barrier::new(many);
                    let learn = |pupil: &mut Pupil| {
                        pupil.tell(takes).unwrap();
                        let mut took = 0.0;
                        for _ in 0..2 {
                            gate.wait();
                            let start = std::time::Instant::now();
                            (0..steps).for_each(|_| pupil.step(slow().into()).unwrap());
                            pupil.tell(takes).unwrap();
                            took = start.elapsed().as_secs_f64();
                        }
                        took
                    };
                    let took = std::thread::scope(|s| {
                        let all: Vec<_> = all.iter_mut().map(|p| s.spawn(|| learn(p))).collect();
                        let all = all.into_iter().map(|t| t.join().unwrap());
                        all.fold(0.0, f64::max)
                    });
                    println!(
                        "{widths:?}, {lot} at a time, {near} MB, {many} side by side: {:.3} us a \
                         picture",
                        1e6 * took / (many * takes.len()) as f64
                    );
                }
            }
        });
    }

    /// Stops once a few steps are taken.
    #[derive(Default)]
    struct Few(AtomicUsize);

    impl Watcher for Few {
        fn progress(&self, done: usize, _: usize) {
            self.0.store(done, Ordering::Relaxed);
        }
        fn stop(&self) -> bool {
            self.0.load(Ordering::Relaxed) >= 3
        }
    }

    /// A device learns the same from pictures that are brought to it, one half in
    /// place of another, as from those that are there from the start.
    #[test]
    fn devices_learn_from_what_is_brought() {
        let mut rng = Rng::seed_from_u64(6);
        let (n, batch, classes, size) = (120, 40, 3, [6, 6, 1]);
        let pixels: Vec<u8> = (0..n * 36)
            .map(|_| (rng.next_f64() * 256.0) as u8)
            .collect();
        let y: Vec<usize> = (0..n).map(|i| i * 7 % classes).collect();
        let x = Pictures::new(&pixels, size).unwrap();
        let scale = x.scale().unwrap();
        let draw = |i: usize, to: &mut [f32]| x.draw(i, View::default(), &scale, to);
        let net = Net::new(Plan::new(size, &[8], classes), 50, draw, &mut rng).unwrap();
        let lesson = Lesson {
            x: &x,
            scale: &scale,
            y: &y,
            smooth: 0.2,
        };
        let weights = give(&mut net.clone());
        // More steps wait than there are between two chapters.
        let whole = lesson.plan(&net, batch, 8);
        let none = PicturePlan {
            pixels: engine::Pixels::Bytes(&[]),
            labels: &[],
            room: 80,
            ..whole.clone()
        };
        let rates = Rates {
            turn: 0.17,
            bias: [0.053, 0.0076, 0.1],
            head: [0.67, 0.0006, 0.5],
            offset: [0.053, 0.0076, 0.1],
        };
        let all = pupils(&whole, &weights, 64, None);
        let [some, more] = [(); 2].map(|()| pupils(&none, &weights, 64, None));
        for (((name, _, a), (_, _, b)), (_, _, c)) in all.into_iter().zip(some).zip(more) {
            let mut b = b.unwrap();
            assert!(b.bring(60, &pixels[..36 * 40], &y[..40]).is_err());
            assert!(b.bring(0, &pixels[..36 * 40], &y[..39]).is_err());
            let watched = Steps::new(9);
            let mut a = Taught::new(a.unwrap(), net.clone(), &whole, &watched);
            let mut b = Taught::new(b, net.clone(), &none, &watched);
            for step in 0..9 {
                let (first, half) = (step / 3 * batch, step / 3 % 2);
                if step % 3 == 0 {
                    let own = &pixels[first * 36..(first + batch) * 36];
                    let c = Chapter::of(own, (first..first + batch).collect());
                    b.bring(half, &c, &y).unwrap();
                }
                let rows = |half: usize, from: usize| {
                    let at = (0..batch).map(|i| i * 7 % batch);
                    at.map(move |i| {
                        let (at, id) = (from + i, first + i);
                        (Row { half, at, id }, View::default())
                    })
                };
                a.step(rates, rows(0, first)).unwrap();
                b.step(rates, rows(half, 0)).unwrap();
            }
            let (a, b) = (a.end().unwrap(), b.end().unwrap());
            let ends = |n: &Net| [&n.mix, &n.offset, &n.head].map(Clone::clone);
            assert_eq!(ends(&a), ends(&b), "{name}");
            for (a, b) in a.layers.iter().zip(&b.layers) {
                assert_eq!([&a.w, &a.bias, &a.mean], [&b.w, &b.bias, &b.mean], "{name}");
                assert_eq!(a.var, b.var, "{name}");
            }
            // Whoever stops it does before it is given the steps that wait.
            watch::with(Arc::new(Few::default()), || {
                let watched = Steps::new(9);
                let mut c = Taught::new(c.unwrap(), net.clone(), &none, &watched);
                let own = Chapter::of(&pixels[..36 * 40], (0..40).collect());
                let row = |at| {
                    (
                        Row {
                            half: 0,
                            at,
                            id: at,
                        },
                        View::default(),
                    )
                };
                c.bring(0, &own, &y).unwrap();
                for _ in 0..2 {
                    (0..3).for_each(|_| c.step(rates, (0..40).map(row)).unwrap());
                    if c.told == 0 {
                        c.bring(1, &own, &y).unwrap();
                    }
                }
                assert_eq!(c.bring(1, &own, &y), Err(StatError::Stopped));
                assert_eq!((c.told, c.rates.len()), (3, 3), "{name}");
            });
        }
    }

    /// Every device says what the CPU does, for more pictures than it takes at a
    /// time.
    #[test]
    fn devices_answer_as_the_cpu_does() {
        let mut rng = Rng::seed_from_u64(9);
        for (n, size, widths, planes, bytes, lot) in [
            (1100, [5, 5, 1], &[8][..], false, true, 256),
            (70, [16, 13, 3], &[12, 40], true, true, 64),
            (3, [9, 8, 2], &[12, 20], false, false, 64),
        ] {
            let each: usize = size.iter().product();
            let floats: Vec<f32> = (0..n * each)
                .map(|_| (128.0 + 50.0 * rng.standard_normal() as f32).clamp(0.0, 255.0))
                .collect();
            let pixels: Vec<u8> = floats.iter().map(|v| *v as u8).collect();
            let mut x = if bytes {
                Pictures::new(&pixels, size)
            } else {
                Pictures::floats(&floats, size)
            }
            .unwrap();
            if planes {
                x = x.planes();
            }
            let scale = x.scale().unwrap();
            let draw = |i: usize, to: &mut [f32]| x.draw(i, View::default(), &scale, to);
            let mut net = Net::new(Plan::new(size, widths, 7), n.min(50), draw, &mut rng).unwrap();
            let mut some = |v: &mut [f32], by: f32| {
                for v in v {
                    *v += by * rng.standard_normal() as f32;
                }
            };
            for l in &mut net.layers {
                some(&mut l.bias, 0.2);
                some(&mut l.mean, 0.2);
                l.var.iter_mut().for_each(|v| *v = 1.0);
                some(&mut l.var, 0.1);
            }
            some(&mut net.head, 1.0);
            net.settle().unwrap();
            net.ready().unwrap();
            let fit = FittedConvClassifier {
                net,
                scale,
                flips: true,
                moves: n != 70,
                device: Device::Cpu,
                away: Mutex::default(),
                works: Mutex::default(),
            };
            let mut want = vec![0.0; n * 7];
            fit.predict_proba_into(&x, &mut want).unwrap();
            for (name, digits, seer) in fit.away(&x, |plan, w, ways| seers(plan, w, ways, lot)) {
                let mut seer = seer.unwrap();
                // The second time goes over what the first left.
                for _ in 0..2 {
                    let mut got = vec![0.0; n * 7];
                    fit.ask(&mut seer, &x, &mut got).unwrap();
                    got.as_chunks_mut::<7>()
                        .0
                        .iter_mut()
                        .for_each(|v| super::super::softmax(v));
                    let off = off(&got, &want);
                    let most = if digits < 24 { 1e-2 } else { 1e-5 };
                    assert!(off < most, "{name}, {size:?}: {off}");
                }
            }
        }
    }

    /// The same as a program asks for it, where there is a GPU for all.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_mac_trains_and_answers() {
        use crate::ml::ConvClassifier;
        if Device::Metal.check().is_err() {
            return;
        }
        let (n, size, mut rng) = (300, [16, 12, 1], Rng::seed_from_u64(1));
        let y: Vec<usize> = (0..n).map(|i| i % 3).collect();
        let pixels: Vec<u8> = (0..n * 192)
            .map(|i| {
                let bright = i % 192 / 64 == y[i / 192];
                let noise = 20.0 * rng.standard_normal() as f32;
                (if bright { 180.0 } else { 80.0 } + noise) as u8
            })
            .collect();
        let x = Pictures::new(&pixels, size).unwrap();
        let m = ConvClassifier::new()
            .widths(&[8, 16])
            .epochs(12.0)
            .flips(false);
        let m = m.shifts(1).batch_size(100).device(Device::Metal);
        let m = m.fit(&x, &y, &mut rng).unwrap();
        assert_eq!(m.predict(&x).unwrap(), y);
        let [a, b] = [m.clone(), m.to_device(Device::Cpu).unwrap()].map(|m| {
            let mut p = vec![0.0; n * 3];
            m.predict_proba_into(&x, &mut p).unwrap();
            p
        });
        assert!(off(&a, &b) < 1e-2, "{}", off(&a, &b));
    }

    /// The first steps on strokes on an empty ground make some channels as good
    /// as constant, and the slopes by those before them steep.
    #[test]
    fn devices_learn_from_pictures_of_little() {
        let (n, side, classes) = (96, 28, 10);
        let mut rng = Rng::seed_from_u64(2);
        let mut pixels = vec![0u8; n * side * side];
        let y: Vec<usize> = (0..n).map(|i| i % classes).collect();
        for (picture, y) in pixels.chunks_exact_mut(side * side).zip(&y) {
            let mut below = |n: usize| (rng.next_f64() * n as f64) as usize;
            let (top, left) = (6 + below(5), 6 + below(5));
            for i in 0..2 + y {
                let at = (top + i * (y % 3)) % side * side + (left + i) % side;
                picture[at..at + 2].fill(255);
            }
        }
        let x = Pictures::new(&pixels, [side, side, 1]).unwrap();
        let scale = x.scale().unwrap();
        let draw = |i: usize, to: &mut [f32]| x.draw(i, View::default(), &scale, to);
        let plan = Plan::new(x.size, &[8, 16, 32], classes);
        let net = Net::new(plan, n, draw, &mut rng).unwrap();
        let lesson = Lesson {
            x: &x,
            scale: &scale,
            y: &y,
            smooth: 0.2,
        };
        let steps = 2;
        let plan = lesson.plan(&net, n, steps);
        for (name, _, pupil) in pupils(&plan, &give(&mut net.clone()), n, None) {
            let mut pupil = pupil.unwrap();
            let all = |_| (0..n).map(|r| seen(r, View::default()));
            let takes: Vec<Take> = (0..steps).flat_map(all).collect();
            pupil.tell(&takes).unwrap();
            for _ in 0..steps {
                let rates = Rates {
                    turn: 0.17,
                    bias: [0.053, 0.0076, 0.1],
                    head: [0.67, 0.0006, 0.5],
                    offset: [0.053, 0.0076, 0.1],
                };
                pupil.step(rates.into()).unwrap();
            }
            let got = take(&mut net.clone(), pupil.weights().unwrap());
            assert_eq!(got, Ok(()), "{name}");
        }
    }
}

//! Training on a GPU: what it takes, and the network as the CPU keeps it.

use super::net::{Net, Rates, SHARD};
use super::{Pictures, Pixels, View};
use crate::engine::{
    self, Device, PictureLayer, PicturePlan, PictureWeights, Pupil, Take, PICTURE_SHARD,
};
use crate::error::{Result, StatError};
use crate::watch::Steps;

/// Steps whose pictures a GPU is told at a time. It runs dry while it is told.
pub(super) const STEPS: usize = 32;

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
            pixels: match self.x.pixels {
                Pixels::Bytes(p) => engine::Pixels::Bytes(p),
                Pixels::Floats(p) => engine::Pixels::Floats(p),
            },
            size: self.x.size,
            apart: self.x.apart(),
            classes: net.plan.classes,
            labels: self.y,
            scale: self.scale,
            batch,
            layers: net.plan.layers.iter().map(layer).collect(),
            smooth: self.smooth,
            steps,
        }
    }

    /// `net` once a device has taught it `total` batches of `batch` pictures.
    /// `next` adds those of a step to the ones before, and returns its rates.
    pub fn learn(
        &self,
        device: Device,
        mut net: Net,
        batch: usize,
        total: usize,
        watched: &Steps,
        mut next: impl FnMut(usize, &mut Vec<Take>) -> Rates,
    ) -> Result<Net> {
        let plan = self.plan(&net, batch, STEPS.min(total));
        let mut pupil = Pupil::new(device, &plan, &give(&mut net))?;
        let mut takes = Vec::with_capacity(plan.steps * batch);
        let mut rates = Vec::with_capacity(plan.steps);
        for from in (0..total).step_by(plan.steps) {
            let to = total.min(from + plan.steps);
            takes.clear();
            rates.clear();
            rates.extend((from..to).map(|step| next(step, &mut takes)));
            // This waits for the steps before.
            pupil.tell(&takes)?;
            watched.reach(from)?;
            for r in &rates {
                pupil.step((*r).into())?;
            }
        }
        take(&mut net, pupil.weights()?)?;
        watched.reach(total)?;
        Ok(net)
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
    use crate::engine::pupils;
    use crate::random::Rng;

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
        for (size, widths, planes, bytes, lot) in [
            ([9, 8, 2], &[12, 20][..], false, false, 64),
            ([16, 13, 3], &[40], true, true, 128),
            ([5, 5, 1], &[8], false, true, 1000),
        ] {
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
            let steps = 3;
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
                offset: [if step < 2 { 0.053 } else { 0.0 }, 0.0076, 0.1],
            };
            let mut t = Trainer::new(net.clone(), batch).unwrap();
            for (step, views) in views.chunks(batch).enumerate() {
                let classes: Vec<usize> = views.iter().map(|v| y[v.0]).collect();
                let goal = Goal {
                    classes: &classes,
                    smooth: 0.2,
                };
                let fill = |i: usize, to: &mut [f32]| x.draw(views[i].0, views[i].1, &scale, to);
                t.step(goal, rates(step), fill).unwrap();
            }
            let want = t.net;
            let takes: Vec<Take> = views.iter().map(|v| seen(v.0, v.1)).collect();
            let plan = lesson.plan(&net, batch, steps);
            for (name, half, pupil) in pupils(&plan, &give(&mut net.clone()), lot) {
                let mut pupil = pupil.unwrap();
                pupil.tell(&takes).unwrap();
                for step in 0..steps {
                    pupil.step(rates(step).into()).unwrap();
                }
                assert!(pupil.step(rates(0).into()).is_err());
                let mut got = net.clone();
                take(&mut got, pupil.weights().unwrap()).unwrap();
                assert_eq!(got.mix, want.mix);
                // Turning a gradient makes most of its least directions, and so
                // of what numbers of 16 bits leave out.
                let most = if half { 0.2 } else { 1e-4 };
                let near = |what: &str, a: &[f32], b: &[f32]| {
                    let off = off(a, b);
                    assert!(off < most, "{name}, {size:?}, {what}: {off}");
                };
                near("offsets", &got.offset, &want.offset);
                near("head", &got.head, &want.head);
                for (a, b) in got.layers.iter().zip(&want.layers) {
                    near("weights", &a.w, &b.w);
                    near("bias", &a.bias, &b.bias);
                    near("means", &a.mean, &b.mean);
                    near("variances", &a.var, &b.var);
                }
            }
        }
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
        for (name, _, pupil) in pupils(&plan, &give(&mut net.clone()), n) {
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

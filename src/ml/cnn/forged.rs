//! Training and answers on a GPU: what they take, and the network as the CPU
//! keeps it.

use super::net::{Net, Rates, SHARD};
use super::{FittedConvClassifier, Pictures, Pixels, View};
use crate::engine::{
    self, Device, PictureLayer, PicturePlan, PictureWeights, Pupil, Seer, Take, PICTURE_SHARD,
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
            pixels: self.x.pixels.into(),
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
    use crate::engine::{pupils, seers};
    use crate::random::Rng;
    use std::sync::Mutex;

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
            for (name, half, seer) in fit.away(&x, |plan, w, ways| seers(plan, w, ways, lot)) {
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
                    let most = if half { 1e-2 } else { 1e-5 };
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

//! The kernels against plain loops that round the same numbers to the same few digits.
#![allow(clippy::cast_possible_wrap)]

use super::super::super::tests::devices;
use super::super::{bytes_of, fit};
use super::super::{Layer, Pixels, Plan, Pupil, Take, Weights, EPS, SHARD, STEEP, TAPS, UP};
use super::{cores, Mem, DEEP, RISE};
use crate::random::Rng;

/// The nearest number with so many digits after its first, whose least full exponent is
/// `least`, and which is no larger than `most`.
fn few(x: f32, digits: i32, least: i32, most: f32) -> f32 {
    let size = x.abs().min(most);
    let e = ((size.to_bits() >> 23) as i32 - 127).max(least);
    let unit = 2f32.powi(e - digits);
    ((size / unit).round_ties_even() * unit).copysign(x)
}

/// Numbers by picture, channel, row and column.
#[derive(Clone)]
struct Map {
    n: usize,
    of: [usize; 3],
    v: Vec<f32>,
}

impl Map {
    fn new(n: usize, of: [usize; 3]) -> Self {
        let v = vec![0.0; n * of.iter().product::<usize>()];
        Self { n, of, v }
    }

    /// Where a row of a channel starts.
    fn row(&self, p: usize, c: usize, y: usize) -> usize {
        let [all, h, w] = self.of;
        ((p * all + c) * h + y) * w
    }

    fn channel(&self, p: usize, c: usize) -> &[f32] {
        let [_, h, w] = self.of;
        &self.v[self.row(p, c, 0)..][..h * w]
    }

    /// `f` of each number and where it is.
    fn each(&self, f: impl Fn(usize, f32) -> f32) -> Self {
        let v = self.v.iter().enumerate().map(|(i, &x)| f(i, x)).collect();
        Self { v, ..*self }
    }

    /// The same, told also which shard's and channel's it is, and which channel's.
    fn by_shard(&self, f: impl Fn(usize, f32, usize, usize) -> f32) -> Self {
        let [channels, h, w] = self.of;
        self.each(|i, v| {
            let (c, p) = (i / (h * w) % channels, i / (h * w) / channels);
            f(i, v, p / SHARD * channels + c, c)
        })
    }

    /// The sums by shard and channel of the two numbers that `f` makes of each.
    fn sums(&self, f: impl Fn(usize, f32, usize) -> [f32; 2]) -> Vec<f32> {
        let [channels, h, w] = self.of;
        let mut all = vec![0.0f64; self.n.div_ceil(SHARD) * channels * 2];
        for (i, &v) in self.v.iter().enumerate() {
            let (c, p) = (i / (h * w) % channels, i / (h * w) / channels);
            let at = (p / SHARD * channels + c) * 2;
            let v = f(i, v, c);
            all[at] += f64::from(v[0]);
            all[at + 1] += f64::from(v[1]);
        }
        all.into_iter().map(|v| v as f32).collect()
    }

    /// Tells `f` for each row of a channel's pixels where those start that have one as far
    /// from them as a tap is, where these do in a map as large, and how many there are.
    fn beside(&self, tap: usize, mut f: impl FnMut(usize, usize, usize)) {
        let [_, h, w] = self.of;
        let (down, right) = (tap / 3, tap % 3);
        let (from, past) = (1usize.saturating_sub(right), w.min(w + 1 - right));
        for y in 0..h {
            if let Some(far) = (y + down).checked_sub(1).filter(|&y| y < h) {
                f(y * w + from, far * w + from + right - 1, past - from);
            }
        }
    }
}

/// What each channel of a map adds up of another's, or its neighbours on the other side,
/// by the weight of a tap and two channels. What 32 channels have at a tap is a product
/// of the kernels, which rounds no number but its sum.
fn convolve(x: &Map, out: usize, back: bool, w: impl Fn(usize, usize, usize) -> f32) -> Map {
    let [inp, h, width] = x.of;
    let mut z = Map::new(x.n, [out, h, width]);
    let mut sums = vec![0.0f64; h * width];
    for (p, o) in (0..x.n).flat_map(|p| (0..out).map(move |o| (p, o))) {
        let to = z.row(p, o, 0);
        for (block, far) in (0..inp)
            .step_by(DEEP)
            .flat_map(|b| (0..TAPS).map(move |t| (b, t)))
        {
            let tap = if back { TAPS - 1 - far } else { far };
            sums.fill(0.0);
            for i in block..inp.min(block + DEEP) {
                let (by, from) = (f64::from(w(tap, i, o)), x.channel(p, i));
                x.beside(far, |to, at, n| {
                    for (s, v) in sums[to..to + n].iter_mut().zip(&from[at..at + n]) {
                        *s += by * f64::from(*v);
                    }
                });
            }
            for (z, s) in z.v[to..].iter_mut().zip(&sums) {
                *z = (f64::from(*z) + s) as f32;
            }
        }
    }
    z
}

/// How a device normalized each layer's maps, and what it added up of the slopes by the
/// first filters' maps and by each layer's, by shard and channel two numbers each. Plain
/// loops go on with these. About half way between two numbers of 8 bits the last digit of
/// a mean would decide, and that makes other numbers of what follows.
struct Own {
    moments: Vec<Vec<f32>>,
    sums: Vec<Vec<f32>>,
}

/// What a batch does in the network, and back.
struct Want {
    /// Eight times each map before it is bent, and the factors of each layer.
    held: Vec<Map>,
    inputs: Vec<Map>,
    moments: Vec<Vec<f32>>,
    sums: Vec<Vec<f32>>,
    /// The gradient by each layer's weights and by the last ones.
    weights: Vec<Vec<f32>>,
    head: Vec<f32>,
}

struct Case<'a> {
    plan: &'a Plan<'a>,
    start: &'a Weights,
    takes: &'a [Take],
    pixels: &'a [u8],
    own: &'a Own,
    /// The device's hyperbolic tangent, and whether its numbers have all their digits.
    tanh: fn(f32) -> f32,
    exact: bool,
}

impl Case<'_> {
    fn few(&self, x: f32, digits: i32, least: i32, most: f32) -> f32 {
        if self.exact {
            x
        } else {
            few(x, digits, least, most)
        }
    }

    fn half(&self, x: f32) -> f32 {
        self.few(x, 10, -14, 65504.0)
    }

    /// As maps and weights have it in 8 bits, and as slopes do.
    fn tiny(&self, x: f32) -> f32 {
        self.few(x, 3, -6, 448.0)
    }

    fn wide(&self, x: f32) -> f32 {
        self.few(x, 2, -14, 57344.0)
    }

    fn bent(&self, x: f32) -> f32 {
        x * 4.0f32.mul_add((self.tanh)(x * (0.5 * STEEP)), 4.0)
    }

    fn steep(&self, x: f32) -> f32 {
        let t = (self.tanh)(x * (0.5 * STEEP));
        (0.25 * STEEP * x).mul_add((-t).mul_add(t, 1.0), 0.5f32.mul_add(t, 0.5))
    }

    /// What a layer's weights are multiplied by.
    fn by(&self, i: usize) -> f32 {
        (12.0 * (self.plan.layers[i].inp as f32).sqrt()).min(400.0)
    }

    /// What the first filters say.
    fn look(&self) -> Map {
        let [h, w, colours] = self.plan.size;
        let patch = 4 * colours;
        let mut z = Map::new(self.takes.len(), [2 * patch, h, w]);
        let mirror = |i: usize, by: isize, n: usize| {
            let i = (i.min(n - 1) as isize + by).unsigned_abs();
            let back = (2 * (n - 1)).saturating_sub(i);
            (if i > n - 1 { back } else { i }).min(n - 1)
        };
        for (p, t) in self.takes.iter().enumerate() {
            let pixel = |y: usize, x: usize, c: usize| {
                let (y, x) = (mirror(y, t.down, h), mirror(x, t.right, w));
                let x = if t.flip { w - 1 - x } else { x };
                let v = f32::from(self.pixels[((t.row * h + y) * w + x) * colours + c]);
                self.half((v - self.plan.scale[c][0]) * self.plan.scale[c][1])
            };
            for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
                let of = |j: usize| pixel(y + j / colours / 2, x + j / colours % 2, j % colours);
                let own: Vec<f32> = (0..patch).map(of).collect();
                for c in 0..patch {
                    let by = |j: usize| f64::from(self.half(self.start.mix[j * patch + c]));
                    // A product adds up sixteen.
                    let s = (0..patch).step_by(16).fold(0.0f32, |s, k| {
                        let some = k..patch.min(k + 16);
                        let sum: f64 = some.map(|j| f64::from(own[j]) * by(j)).sum();
                        (f64::from(s) + sum) as f32
                    });
                    let [a, b] = [c, patch + c].map(|c| z.row(p, c, y) + x);
                    z.v[a] = s + self.start.offset[c];
                    z.v[b] = self.start.offset[patch + c] - s;
                }
            }
        }
        z
    }

    /// Of each square of a map the largest, and where it was.
    fn pool(&self, z: &Map) -> (Map, Vec<usize>) {
        let [channels, h, w] = z.of;
        let mut to = Map::new(z.n, [channels, h / 2, w / 2]);
        let mut at = vec![0; to.v.len()];
        for (k, (v, at)) in to.v.iter_mut().zip(&mut at).enumerate() {
            let (x, y) = (k % (w / 2), k / (w / 2) % (h / 2));
            let first = (k / (w / 2) / (h / 2) * h + 2 * y) * w + 2 * x;
            // The larger one of each column, and of these.
            let [l, r] = [0, 1].map(|i| {
                let of = [first + i, first + w + i];
                let low = usize::from(z.v[of[1]] > z.v[of[0]]);
                (self.half(z.v[of[low]]), low, of[low])
            });
            let far = r.0 > l.0 || (r.0 == l.0 && l.1 > r.1);
            (*v, *at) = if far { (r.0, r.2) } else { (l.0, l.2) };
        }
        (to, at)
    }

    /// A map's numbers in a shard, by this one's place.
    fn size(&self, shard: usize, z: &Map) -> usize {
        (self.takes.len() - shard * SHARD).min(SHARD) * z.of[1] * z.of[2]
    }

    /// The slopes by the last normalized maps, and the gradient by the last weights.
    fn loss(&self, last: &Map, bias: &[f32]) -> (Map, Vec<f32>) {
        let (classes, n) = (self.plan.classes, last.of[0]);
        let mut slopes = Map::new(last.n, last.of);
        let mut head = vec![0.0f64; n * classes];
        let w = |c: usize, k: usize| f64::from(self.start.head[c * classes + k]);
        let (by, smooth) = (1.0 / n as f64, f64::from(self.plan.smooth));
        for (p, t) in self.takes.iter().enumerate() {
            // The first of the largest of each channel.
            let top = |c: usize| {
                let bent = |v: f32| 0.125 * self.bent(v + bias[c]);
                let all = last.channel(p, c).iter().map(|&v| bent(v)).enumerate();
                all.fold((0, -1.0), |top, v| if v.1 > top.1 { v } else { top })
            };
            let tops: Vec<(usize, f32)> = (0..n).map(top).collect();
            let say = |k| (0..n).map(|c| f64::from(tops[c].1) * w(c, k)).sum::<f64>();
            let says: Vec<f64> = (0..classes).map(|k| (say(k) * by).exp()).collect();
            let all: f64 = says.iter().sum();
            let of = |k: usize| {
                let goal = f64::from(k == self.plan.labels[t.row]) * (1.0 - smooth);
                (says[k] / all - smooth / classes as f64 - goal) * by * f64::from(UP)
            };
            let own: Vec<f64> = (0..classes).map(of).collect();
            for c in 0..n {
                let s: f64 = (0..classes).map(|k| own[k] * w(c, k)).sum();
                (0..classes).for_each(|k| head[c * classes + k] += own[k] * f64::from(tops[c].1));
                let at = slopes.row(p, c, 0) + tops[c].0;
                slopes.v[at] = self.half(s as f32 * self.steep(last.v[at] + bias[c]));
            }
        }
        (slopes, head.into_iter().map(|v| v as f32).collect())
    }

    /// The gradient by a layer's weights, from its factor and the slopes by what it says.
    fn gradient(&self, x: &Map, s: &Map) -> Vec<f32> {
        let [inp, out] = [x.of[0], s.of[0]];
        let of = |k: usize| {
            let (tap, i, o) = (k / out / inp, k / out % inp, k % out);
            let mut sum = 0.0;
            for p in 0..x.n {
                let (a, b) = (x.channel(p, i), s.channel(p, o));
                s.beside(tap, |to, at, n| {
                    let both = b[to..to + n].iter().zip(&a[at..at + n]);
                    sum += both.map(|(s, x)| f64::from(s * x)).sum::<f64>();
                });
            }
            (f64::from(0.125 / RISE) * sum) as f32
        };
        (0..TAPS * inp * out).map(of).collect()
    }

    fn run(&self) -> Want {
        let layers = &self.plan.layers;
        let weight = |i: usize| {
            let (l, by) = (layers[i], self.by(i));
            let of = self.start.layers[i][0].iter();
            let all: Vec<f32> = of.map(|v| self.tiny(v * by)).collect();
            move |tap: usize, i: usize, o: usize| all[(tap * l.inp + i) * l.out + o]
        };
        let first = self.look();
        let mut held = vec![first.each(|_, v| self.tiny(8.0 * v))];
        // Every second number goes from one thread to another as one of 16 bits.
        let [channels, h, w] = first.of;
        let mut inputs = vec![first.each(|i, v| {
            let odd = (i / w % h + i / (w * h) % channels) % 2 == 1;
            self.tiny(if odd {
                self.half(self.bent(v))
            } else {
                self.bent(v)
            })
        })];
        let (mut moments, mut places) = (vec![], vec![]);
        let mut last = first;
        for (i, l) in layers.iter().enumerate() {
            let by = 0.125 / self.by(i);
            let z = convolve(&inputs[i], l.out, false, weight(i)).each(|_, v| v * by);
            let (z, at) = if l.pool { self.pool(&z) } else { (z, vec![]) };
            places.push(at);
            let norm = |(k, s): (usize, &[f32])| {
                let n = self.size(k / l.out, &z) as f32;
                let v = (s[1] / n - (s[0] / n).powi(2)).max(0.0) + EPS;
                [s[0] / n, 1.0 / v.sqrt()]
            };
            let sums = z.sums(|_, v, _| [v, v * v]);
            moments.push(sums.chunks(2).enumerate().flat_map(norm).collect());
            let (of, bias) = (&self.own.moments[i], &self.start.layers[i][1]);
            let z = z.each(|_, v| self.half(v));
            let v = z.by_shard(|_, v, k, c| {
                let [mean, by] = [of[2 * k], of[2 * k + 1]];
                v.mul_add(by, (-mean).mul_add(by, bias[c]))
            });
            held.push(v.each(|_, v| self.tiny(8.0 * v)));
            inputs.push(v.each(|_, v| self.tiny(self.bent(v))));
            last = z.by_shard(|_, v, k, _| (v - of[2 * k]) * of[2 * k + 1]);
        }
        let bias = |i: usize| &self.start.layers[i][1];
        let (mut slopes, head) = self.loss(&last, bias(layers.len() - 1));
        // What the slopes by the last maps are multiplied by has all its digits.
        let mut exact = Some(last);
        let (mut sums, mut weights) = (vec![], vec![]);
        for (i, l) in layers.iter().enumerate().rev() {
            let was = |at: usize, c: usize| held[i + 1].v[at].mul_add(0.125, -bias(i)[c]);
            sums.push(slopes.sums(|at, v, c| {
                let n = exact.as_ref().map_or_else(|| was(at, c), |m| m.v[at]);
                [v, v * n]
            }));
            exact = None;
            let (moments, own) = (&self.own.moments[i], &self.own.sums[i + 1]);
            let s = slopes.by_shard(|at, v, k, c| {
                let by = moments[2 * k + 1] * RISE;
                let share = -(1.0 / self.size(k / l.out, &slopes) as f32) * by;
                let [all, along] = [own[2 * k] * share, own[2 * k + 1] * share];
                let d = along.mul_add(was(at, c), v.mul_add(by, all));
                // Which only numbers of few bits need.
                let most = if self.exact { f32::MAX } else { UP * RISE };
                self.wide(d.clamp(-most, most))
            });
            let s = if l.pool {
                let mut whole = Map::new(s.n, [l.out, l.h, l.w]);
                let of = places[i].iter().zip(&s.v);
                of.for_each(|(at, v)| whole.v[*at] = *v);
                whole
            } else {
                s
            };
            weights.push(self.gradient(&inputs[i], &s));
            let (w, by) = (weight(i), 1.0 / RISE / self.by(i));
            let z = convolve(&s, l.inp, true, |tap, o, i| w(tap, i, o));
            slopes = z.each(|at, v| self.half(v * by * self.steep(held[i].v[at] * 0.125)));
        }
        sums.push(slopes.sums(|at, v, _| [v, v * (held[0].v[at] * 0.125)]));
        weights.reverse();
        sums.reverse();
        Want {
            held,
            inputs,
            moments,
            sums,
            weights,
            head,
        }
    }
}

/// How far some numbers are from others, for the size of these.
fn off(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let square = |v: f32| f64::from(v).powi(2);
    let size: f64 = b.iter().map(|&v| square(v)).sum();
    let gap: f64 = a.iter().zip(b).map(|(a, b)| square(a - b)).sum();
    (gap / size.max(1e-30)).sqrt()
}

fn all_of(m: &Mem) -> Vec<f32> {
    let mut v = vec![0.0; m.words()];
    m.peek(&mut v).unwrap();
    v
}

/// What a device says by shard and channel, two numbers each, without the channels that
/// only fill up blocks.
fn by_channel(m: &Mem, shards: usize, real: usize) -> Vec<f32> {
    let v = all_of(m);
    let rows = v.chunks(v.len() / shards);
    rows.flat_map(|r| r[..2 * real].to_vec()).collect()
}

/// A device's map of so many pictures, whose tiles a side have the logarithm `side`: the
/// factor of a layer, or as it is `held` for the way back.
fn told(m: &Mem, n: usize, side: usize, of: [usize; 3], held: bool) -> Map {
    let [channels, h, w] = of;
    let all = all_of(m);
    let blocks = channels.div_ceil(DEEP);
    let knit = |v: usize| (0..4).map(|b| (v >> b & 1) << (2 * b)).sum::<usize>();
    Map::new(n, of).each(|i, _| {
        let (x, y, c, p) = (
            i % w,
            i / w % h,
            i / (w * h) % channels,
            i / (w * h) / channels,
        );
        let tile = (p << (2 * side)) + (knit(x / 4) | knit(y / 4) << 1);
        let (x, y) = (x % 4, y % 4);
        let at = if held {
            let word = (tile * 2 * blocks + c / 16) * 64 + c % 16 / 2 * 8 + x * 2 + y % 2;
            4 * word + y / 2 * 2 + c % 2
        } else {
            4 * ((tile * blocks + c / 32) * 128 + x * 32 + c % 32) + y
        };
        let b = i32::from(bytes_of(&all)[at]);
        let (e, d) = (b >> 3 & 15, (b & 7) as f32);
        let size = if e > 0 {
            (8.0 + d) * 2f32.powi(e - 10)
        } else {
            d / 512.0
        };
        if b >> 7 == 1 {
            -size
        } else {
            size
        }
    })
}

/// A network with two convolutions for each width, the first of which pools, and
/// weights as it starts with: besides noise one of them is all that counts.
fn network(
    [h, w, colours]: [usize; 3],
    widths: &[usize],
    classes: usize,
    noise: &mut dyn FnMut(usize, f32) -> Vec<f32>,
) -> (Vec<Layer>, Weights) {
    let patch = 4 * colours;
    let (mut layers, mut inp, mut now) = (vec![], 2 * patch, [h, w]);
    for &out in widths {
        for pool in [true, false] {
            let [h, w] = now;
            layers.push(Layer {
                h,
                w,
                inp,
                out,
                pool,
            });
            inp = out;
            now = if pool { [h / 2, w / 2] } else { now };
        }
    }
    let mut own = |l: &Layer| {
        let mut w = noise(TAPS * l.inp * l.out, 1.0 / (3.0 * (l.inp as f32).sqrt()));
        (0..l.inp.min(l.out)).for_each(|i| w[(4 * l.inp + i) * l.out + i] = 1.0);
        [w, noise(l.out, 0.3), vec![0.0; l.out], vec![1.0; l.out]]
    };
    let each = layers.iter().map(&mut own).collect();
    let start = Weights {
        mix: noise(patch * patch, 0.3),
        offset: noise(2 * patch, 0.2),
        layers: each,
        head: noise(inp * classes, 1.0),
    };
    (layers, start)
}

#[test]
fn kernels_do_what_plain_loops_do() {
    let cases = [
        // Two frames at a time, and one a picture or less.
        ([12, 9, 1], &[8, 20][..], 100, 128),
        ([3, 2, 1], &[24], 300, 128),
        // Pictures of four frames and of sixteen.
        ([28, 28, 1], &[16, 40], 66, 128),
        ([33, 40, 1], &[12], 8, 64),
        // Blocks of channels on both sides.
        ([16, 13, 3], &[40, 72], 70, 64),
        ([20, 32, 3], &[70], 20, 128),
    ];
    for (name, dev) in devices() {
        // The loops also do what kernels do that round no number to 16 bits.
        let (direct, real) = (dev.bytes(), name.starts_with("a real"));
        let exact = dev.cores() == 0 && !dev.dialect().half;
        if !direct && !exact {
            continue;
        }
        for (size, widths, batch, lot) in cases {
            let ([h, w, colours], classes, pictures) = (size, 7, 90);
            let mut rng = Rng::seed_from_u64(11);
            let mut noise = |n: usize, by: f32| -> Vec<f32> {
                (0..n).map(|_| by * rng.standard_normal() as f32).collect()
            };
            let (layers, start) = network(size, widths, classes, &mut noise);
            let mut below = |n: usize| (rng.next_f64() * n as f64) as usize;
            let bytes = pictures * h * w * colours;
            let pixels: Vec<u8> = (0..bytes).map(|_| below(256) as u8).collect();
            let labels: Vec<usize> = (0..pictures).map(|_| below(classes)).collect();
            let mut take = || Take {
                row: below(pictures),
                flip: below(2) == 1,
                down: below(5) as isize - 2,
                right: below(5) as isize - 2,
            };
            let takes: Vec<Take> = (0..batch).map(|_| take()).collect();
            let plan = Plan {
                pixels: Pixels::Bytes(&pixels),
                size,
                apart: [w * colours, colours, 1],
                classes,
                labels: &labels,
                room: 0,
                scale: &vec![[120.0, 1.0 / 70.0]; colours],
                batch,
                layers,
                smooth: 0.2,
                steps: 1,
            };
            let mut pupil = Pupil::with(dev, &plan, &start, [lot, cores::NEAR], true).unwrap();
            pupil.tell(&takes).unwrap();
            let learn = |offsets: bool| {
                for from in (0..batch).step_by(pupil.lot) {
                    let (ghost, lot) = (from / SHARD, pupil.lot.min(batch - from));
                    pupil.ahead(from, (ghost, lot), offsets).unwrap();
                    pupil.back(ghost, lot, from == 0, offsets).unwrap();
                }
            };
            let gradients = || -> Vec<Vec<f32>> {
                let of = |s: &super::Side| {
                    let v = cores::plain(&s.at, &all_of(&s.gw)).unwrap();
                    fit(&v, [s.at.inp, s.at.out], s.real).unwrap()
                };
                pupil.layers.iter().map(of).collect()
            };
            learn(true);
            let shards = batch.div_ceil(SHARD);
            let each = |f: &dyn Fn(&super::Side) -> Vec<f32>| -> Vec<Vec<f32>> {
                pupil.layers.iter().map(f).collect()
            };
            let mut sums = each(&|s| by_channel(&s.sums, shards, s.real[1]));
            sums.insert(0, by_channel(&pupil.sums, shards, 8 * colours));
            let own = Own {
                moments: each(&|s| by_channel(&s.moments, shards, s.real[1])),
                sums,
            };
            let case = |tanh: fn(f32) -> f32| Case {
                plan: &plan,
                start: &start,
                takes: &takes,
                pixels: &pixels,
                own: &own,
                tanh,
                exact,
            };
            // As far off as NVIDIA's may be, each in its own way.
            fn about<const WAY: u16>(x: f32) -> f32 {
                let way = f32::from(WAY);
                x.tanh() * (1.0 + 2f32.powi(-11) * ((1000.0 + 90.0 * way) * x + way).sin())
            }
            let want = case(if real || exact { f32::tanh } else { about::<0> }).run();
            // Loops with other tangents differ by more than that: now and then
            // another number of 8 bits is the nearest, and another pixel the largest of
            // its map, which alone learns. So may a real device, as far as any two
            // of some loops are apart.
            let ways = [about::<0>, about::<1>, about::<2>, about::<3>, about::<4>];
            let others: Vec<Want> = (ways.iter().filter(|_| real))
                .map(|way| case(*way).run())
                .collect();
            let mut worst = 0.0f64;
            let mut near = |what: &str, got: &[f32], of: &dyn Fn(&Want) -> &[f32]| {
                let gap = off(got, of(&want));
                let chance = others.iter().enumerate().flat_map(|(i, a)| {
                    let before = others[..i].iter().chain([&want]);
                    before.map(move |b| off(of(a), of(b)))
                });
                let may = chance.reduce(f64::max).map_or(1e-3, |by| 0.03 + 2.0 * by);
                worst = worst.max(gap / may);
                if gap > may {
                    println!("{name}, {size:?}, {what}: {gap:.6}, not {may:.6}");
                }
            };
            if let Some(m) = pupil.maps.as_ref().filter(|_| pupil.lot >= batch) {
                for (i, got) in m.held.iter().enumerate() {
                    let got = told(got, batch, m.sides[i], want.held[i].of, true);
                    near(&format!("held {i}"), &got.v, &|w| &w.held[i].v);
                }
                for (i, got) in m.inputs.iter().enumerate() {
                    let got = told(got, batch, m.sides[i], want.inputs[i].of, false);
                    near(&format!("inputs {i}"), &got.v, &|w| &w.inputs[i].v);
                }
            }
            for (i, got) in own.moments.iter().enumerate() {
                near(&format!("moments {i}"), got, &|w| &w.moments[i]);
            }
            let head = all_of(&pupil.grad);
            near("head", &head[..want.head.len()], &|w| &w.head);
            for (i, got) in own.sums.iter().enumerate().rev() {
                near(&format!("sums {i}"), got, &|w| &w.sums[i]);
            }
            if exact {
                println!("{name}, {size:?}: {worst:.6} of what may be");
                assert!(worst < 1.0, "{name}, {size:?}");
                continue;
            }
            assert!(pupil.maps.is_some(), "{name}");
            let got = gradients();
            for (i, all) in got.iter().enumerate() {
                let each = all.len() / TAPS;
                for (tap, got) in all.chunks(each).enumerate() {
                    near(&format!("weights {i} at tap {tap}"), got, &|w| {
                        &w.weights[i][tap * each..][..each]
                    });
                }
            }
            println!("{name}, {size:?}: {worst:.6} of what may be");
            assert!(worst < 1.0, "{name}, {size:?}");
            // Without the first filters' offsets the rest is the same.
            if h < 16 {
                learn(false);
                assert!(got == gradients(), "{name}, {size:?}");
            }
            assert_eq!(pupil.errors.look().unwrap(), 0);
        }
    }
}

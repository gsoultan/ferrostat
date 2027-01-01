//! A convolutional network, what it answers, and how it learns.
//!
//! The network is that of Keller Jordan's airbench (2024), the fastest known
//! way to a good classifier of small pictures: fixed filters of 2×2 that make
//! the colours of neighbours independent, then blocks of two convolutions, of
//! which the first pools, each followed by batch normalization and an
//! activation, and at the end the largest value of each channel. The
//! convolutions' weights move by Muon, the others by momentum.
//!
//! A batch is cut into shards. One thread takes a shard through the whole
//! network and back, so that threads meet once a step, where the shards'
//! gradients are added in order: no result depends on the number of threads.

use super::wino::{backward, forward, gather, transform, Room, Shape, Way};
use crate::error::{Result, StatError};
use crate::linalg::{Matrix, SymmetricEigen};
use crate::ml::dense::{exp, mul};
use crate::ml::tree::simd::fused;
use crate::ml::{par, try_vec};
use crate::random::Rng;
use crate::tensor::aligned::Aligned;
use crate::tensor::gemm::{gemm, Mat};
use looma::prelude::*;
use std::sync::Mutex;

/// Pictures that a thread takes at a time. Each lot is normalized by its own
/// mean and variance.
pub(super) const SHARD: usize = 64;

/// The most lots of a batch. A thread adds up the gradients of a lot's shards as
/// it goes, so that few sums take memory.
const LOTS: usize = 16;

/// The pictures of a lot, of a batch of so many.
fn lot(batch: usize) -> usize {
    batch.div_ceil(LOTS * SHARD).max(1) * SHARD
}

/// The side of the first filters.
pub(super) const SIDE: usize = 2;

/// Numbers that a thread takes at a time.
const PIECE: usize = 1 << 14;

/// The share of the convolutions' momentum that a step keeps, and of the
/// others'.
const MOMENTUM: [f32; 2] = [0.6, 0.85];

/// How much of a batch's means and variances goes into those that answers use.
const FRESH: f32 = 0.6;

/// The size of a picture and of what is made of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Plan {
    pub h: usize,
    pub w: usize,
    pub channels: usize,
    pub classes: usize,
    pub layers: Vec<Shape>,
}

impl Plan {
    /// Blocks of these widths.
    pub fn new([h, w, channels]: [usize; 3], widths: &[usize], classes: usize) -> Self {
        let mut layers = Vec::new();
        let (mut a, mut b) = (h, w);
        let mut inp = 2 * SIDE * SIDE * channels;
        for &out in widths {
            for pool in [true, false] {
                let s = Shape::new([a, b], [inp, out], pool);
                (a, b) = s.after();
                inp = out;
                layers.push(s);
            }
        }
        Self {
            h,
            w,
            channels,
            classes,
            layers,
        }
    }

    /// The pixels under a first filter.
    fn patch(&self) -> usize {
        SIDE * SIDE * self.channels
    }

    /// The channels at the end.
    pub fn width(&self) -> usize {
        self.layers.last().map_or(2 * self.patch(), |s| s.out)
    }

    /// Numbers for a picture that go into layer `l`, or the end.
    fn before(&self, l: usize) -> usize {
        match self.layers.get(l) {
            Some(s) => s.sizes().0,
            None => self.layers.last().map_or(0, |s| s.sizes().1),
        }
    }
}

/// A convolution with its normalization.
#[derive(Debug, Clone)]
pub(super) struct Layer {
    /// `[tap, in, out]`, and as passes lay them out once the network is
    /// [`ready`](Net::ready).
    pub w: Vec<f32>,
    pub ww: Aligned,
    pub bias: Vec<f32>,
    pub mean: Vec<f32>,
    pub var: Vec<f32>,
}

impl PartialEq for Layer {
    fn eq(&self, o: &Self) -> bool {
        self.w == o.w && self.bias == o.bias && self.mean == o.mean && self.var == o.var
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Net {
    pub plan: Plan,
    /// The first filters, `[pixel, filter]`, of which each counts twice, once
    /// turned around.
    pub mix: Vec<f32>,
    pub offset: Vec<f32>,
    pub layers: Vec<Layer>,
    /// `[channel, class]`.
    pub head: Vec<f32>,
}

/// `x σ(1.702 x)`, which is GELU to within 0.02, without its slope.
pub(super) const STEEP: f32 = 1.702;
/// Below this it is taken as 0, since the processor is slow with numbers close
/// to the least it has.
const LOW: f32 = -40.0;

#[inline(always)]
fn sigmoid(fma: bool, x: f32) -> f32 {
    let p = 1.0 / (1.0 + exp(fma, -STEEP * x));
    if x > LOW {
        p
    } else {
        0.0
    }
}

/// Writes the activations of `z` plus `bias` to `y`.
fn bend(z: &[f32], bias: &[f32], y: &mut [f32]) {
    let n = bias.len();
    fused(
        #[inline(always)]
        |fma| {
            for (z, y) in z.chunks_exact(n).zip(y.chunks_exact_mut(n)) {
                for ((z, y), b) in z.iter().zip(y).zip(bias) {
                    let x = z + b;
                    *y = x * sigmoid(fma, x);
                }
            }
        },
    );
}

/// Multiplies `d` by the slopes at `z` plus `bias`, and adds up what comes of it.
fn unbend(z: &[f32], bias: &[f32], d: &mut [f32], sum: &mut [f32]) {
    let n = bias.len();
    fused(
        #[inline(always)]
        |fma| {
            for (z, d) in z.chunks_exact(n).zip(d.chunks_exact_mut(n)) {
                for (((z, d), b), s) in z.iter().zip(d).zip(bias).zip(&mut *sum) {
                    let x = z + b;
                    let p = sigmoid(fma, x);
                    *d *= mul(fma, STEEP * x * p, 1.0 - p, p);
                    *s += *d;
                }
            }
        },
    );
}

/// What is added to a variance, so that a channel that says nothing stays quiet.
pub(super) const EPS: f32 = 1e-5;

/// Writes the mean and variance of the channels of `z`.
fn moments(z: &[f32], mean: &mut [f32], var: &mut [f32]) {
    let n = mean.len();
    let share = n as f32 / z.len().max(1) as f32;
    fused(
        #[inline(always)]
        |fma| {
            mean.fill(0.0);
            for z in z.chunks_exact(n) {
                mean.iter_mut().zip(z).for_each(|(m, z)| *m += z);
            }
            mean.iter_mut().for_each(|m| *m *= share);
            var.fill(0.0);
            for z in z.chunks_exact(n) {
                for ((v, z), m) in var.iter_mut().zip(z).zip(&*mean) {
                    *v = mul(fma, z - m, z - m, *v);
                }
            }
            var.iter_mut().for_each(|v| *v *= share);
        },
    );
}

/// Brings the channels of `z` to mean 0 and variance 1. `by` is room.
fn normalize(z: &mut [f32], mean: &[f32], var: &[f32], by: &mut [f32]) {
    let n = mean.len();
    let by = &mut by[..n];
    fused(
        #[inline(always)]
        |_| {
            by.iter_mut()
                .zip(var)
                .for_each(|(b, v)| *b = 1.0 / (v + EPS).sqrt());
            for z in z.chunks_exact_mut(n) {
                for ((z, m), b) in z.iter_mut().zip(mean).zip(&*by) {
                    *z = (*z - m) * b;
                }
            }
        },
    );
}

/// The adjoint of [`moments`] and [`normalize`]: `d` by the outputs `z` becomes
/// that by the inputs. `sum` holds the sums of `d`; `along` and `by` are room.
fn unnormalize(
    z: &[f32],
    var: &[f32],
    d: &mut [f32],
    sum: &[f32],
    along: &mut [f32],
    by: &mut [f32],
) {
    let n = var.len();
    let share = n as f32 / z.len().max(1) as f32;
    let (along, by) = (&mut along[..n], &mut by[..n]);
    fused(
        #[inline(always)]
        |fma| {
            along.fill(0.0);
            for (z, d) in z.chunks_exact(n).zip(d.chunks_exact(n)) {
                for ((a, z), d) in along.iter_mut().zip(z).zip(d) {
                    *a = mul(fma, *z, *d, *a);
                }
            }
            for ((a, b), v) in along.iter_mut().zip(&mut *by).zip(var) {
                *a *= share;
                *b = 1.0 / (v + EPS).sqrt();
            }
            for (z, d) in z.chunks_exact(n).zip(d.chunks_exact_mut(n)) {
                for ((((d, z), a), b), s) in d.iter_mut().zip(z).zip(&*along).zip(&*by).zip(sum) {
                    *d = (*d - share * s - a * z) * b;
                }
            }
        },
    );
}

/// What a thread computes with.
pub(super) struct Work {
    /// A picture, and the pixels under each place of the first filters.
    pub picture: Vec<f32>,
    patches: Vec<f32>,
    mixed: Vec<f32>,
    /// What the first filters say, before the activation.
    first: Vec<f32>,
    /// The inputs of each layer, then what the last puts out.
    inputs: Vec<Vec<f32>>,
    /// The layers' normalized outputs.
    outputs: Vec<Vec<f32>>,
    /// The mean and variance of the layers' outputs.
    moments: Vec<[Vec<f32>; 2]>,
    /// Where each pooled output came from.
    places: Vec<Vec<u8>>,
    /// The gradients by the layers' weights as passes lay them out.
    slopes: Vec<Aligned>,
    tops: Vec<f32>,
    at: Vec<u32>,
    pub out: Vec<f32>,
    delta: [Vec<f32>; 2],
    spare: [Vec<f32>; 3],
    room: Room,
}

impl Work {
    pub fn new(p: &Plan, back: bool) -> Result<Self> {
        let floats = |n: usize| try_vec(n, 0.0f32);
        let maps = |f: &dyn Fn(usize) -> usize, n: usize| {
            (0..n)
                .map(|l| floats(SHARD * f(l)))
                .collect::<Result<Vec<_>>>()
        };
        let n = p.layers.len();
        let after = |l: usize| p.before(l + 1);
        let widest = (0..=n).map(|l| p.before(l)).max().unwrap_or(0);
        let wide = p.layers.iter().map(|s| s.out).max().unwrap_or(0);
        let room = |n: usize| floats(if back { n } else { 0 });
        // Without a way back, two maps take turns.
        let (inputs, outputs) = if back {
            (maps(&|l| p.before(l), n + 1)?, maps(&after, n)?)
        } else {
            (maps(&|_| widest, 1)?, maps(&|_| widest, 1)?)
        };
        Ok(Self {
            picture: floats(p.h * p.w * p.channels)?,
            patches: floats(p.h * p.w * p.patch())?,
            mixed: floats(p.h * p.w * p.patch())?,
            first: floats(SHARD * p.before(0))?,
            inputs,
            outputs,
            places: (p.layers.iter())
                .map(|s| try_vec(if s.pool { SHARD * s.sizes().1 } else { 0 }, 0))
                .collect::<Result<_>>()?,
            moments: (p.layers.iter())
                .map(|s| Ok([room(s.out)?, room(s.out)?]))
                .collect::<Result<_>>()?,
            slopes: (p.layers.iter())
                .map(|s| Aligned::zeros(if back { s.slopes() } else { 0 }))
                .collect::<Result<_>>()?,
            tops: floats(SHARD * p.width())?,
            at: try_vec(SHARD * p.width(), 0)?,
            out: floats(SHARD * p.classes)?,
            delta: [room(SHARD * widest)?, room(SHARD * widest)?],
            spare: [floats(wide)?, floats(wide)?, floats(wide)?],
            room: Room::new(&p.layers, SHARD)?,
        })
    }
}

/// The gradients of a lot.
struct Grads {
    /// By layer, by its weights and its bias, and its outputs' moments, each
    /// shard's times its pictures.
    layers: Vec<[Vec<f32>; 4]>,
    offset: Vec<f32>,
    head: Vec<f32>,
    loss: f64,
    done: Result<()>,
}

/// How the network moves.
pub(super) struct Trainer {
    pub net: Net,
    works: Mutex<Vec<Work>>,
    grads: Vec<Grads>,
    /// Momenta and room for the gradients, as in [`Grads`].
    first: Vec<[Vec<f32>; 2]>,
    sums: Vec<[Vec<f32>; 2]>,
    offset: [Vec<f32>; 2],
    head: [Vec<f32>; 2],
    turn: Turn,
}

/// The rates of a step.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rates {
    /// Of the convolutions' weights.
    pub turn: f32,
    /// Of the biases, how hard they are pulled towards 0, and the most that a
    /// step's gradient moves one.
    pub bias: [f32; 3],
    pub head: [f32; 3],
    /// Of the first filters' offsets; a rate of 0 leaves them.
    pub offset: [f32; 3],
}

/// Classes to learn, and how much of each is spread over all.
#[derive(Debug, Clone, Copy)]
pub(super) struct Goal<'a> {
    pub classes: &'a [usize],
    pub smooth: f32,
}

impl Net {
    /// A network with random weights. `some` writes a few pictures, from which
    /// the first filters are made.
    pub fn new(
        plan: Plan,
        pictures: usize,
        some: impl Fn(usize, &mut [f32]) + Sync,
        rng: &mut Rng,
    ) -> Result<Self> {
        let mix = filters(&plan, pictures, some)?;
        let mut layers = Vec::new();
        for s in &plan.layers {
            let mut w = try_vec(s.weights(), 0.0f32)?;
            let reach = 1.0 / (9.0 * s.inp as f64).sqrt();
            for w in &mut w {
                *w = ((2.0 * rng.next_f64() - 1.0) * reach) as f32;
            }
            // The first of the outputs start as the inputs.
            for o in 0..s.inp.min(s.out) {
                for k in 0..9 {
                    for i in 0..s.inp {
                        let own = k == 4 && i == o;
                        w[(k * s.inp + i) * s.out + o] = f32::from(u8::from(own));
                    }
                }
            }
            layers.push(Layer {
                w,
                ww: Aligned::zeros(0)?,
                bias: try_vec(s.out, 0.0)?,
                mean: try_vec(s.out, 0.0)?,
                var: try_vec(s.out, 1.0)?,
            });
        }
        let mut head = try_vec(plan.width() * plan.classes, 0.0f32)?;
        // Of variance 1.
        for h in &mut head {
            *h = ((2.0 * rng.next_f64() - 1.0) * 3f64.sqrt()) as f32;
        }
        Ok(Self {
            offset: try_vec(2 * plan.patch(), 0.0)?,
            plan,
            mix,
            layers,
            head,
        })
    }

    /// From here on there are only answers to work out.
    pub fn settle(&mut self) -> Result<()> {
        for (l, s) in self.layers.iter_mut().zip(&mut self.plan.layers) {
            if s.way == Way::Tiles {
                s.way = Way::Fine;
                // Both ways can be of one length, and each leaves other places 0.
                l.ww = Aligned::zeros(0)?;
            }
        }
        Ok(())
    }

    /// Lays the weights out as the processor's passes need them.
    pub fn ready(&mut self) -> Result<()> {
        for (l, s) in self.layers.iter_mut().zip(&self.plan.layers) {
            let len = s.points().iter().sum();
            if l.ww.len() != len {
                l.ww = Aligned::zeros(len)?;
            }
        }
        (self.layers.par_iter_mut())
            .zip(&self.plan.layers)
            .for_each(|(l, s)| transform(s, &l.w, &mut l.ww));
        Ok(())
    }

    /// Writes what the first filters say of the picture in `work` as picture
    /// `i` of the shard.
    fn look(&self, work: &mut Work, i: usize) -> Result<()> {
        let p = &self.plan;
        let (n, c) = (p.patch(), p.channels);
        for (q, to) in work.patches.chunks_exact_mut(n).enumerate() {
            let (r, k) = (q / p.w, q % p.w);
            for (j, to) in to.chunks_exact_mut(c).enumerate() {
                // The edge goes on beyond it.
                let (r, k) = ((r + j / SIDE).min(p.h - 1), (k + j % SIDE).min(p.w - 1));
                let from = &work.picture[(r * p.w + k) * c..][..c];
                to.iter_mut().zip(from).for_each(|(t, f)| *t = *f);
            }
        }
        let a = Mat::rows(&work.patches, n);
        let mix = Mat::rows(&self.mix, n);
        gemm(a, mix, &mut work.mixed, n, [p.h * p.w, n, n], false, true)?;
        let to = work.first[i * p.before(0)..].chunks_exact_mut(2 * n);
        for (to, from) in to.zip(work.mixed.chunks_exact(n)) {
            let (a, b) = to.split_at_mut(n);
            for ((a, b), v) in a.iter_mut().zip(b).zip(from) {
                (*a, *b) = (*v, -v);
            }
        }
        Ok(())
    }

    /// Answers for `m` pictures into `work.out`, of which `fill` writes each, as
    /// training sees them or by the means and variances kept.
    fn answer(
        &self,
        work: &mut Work,
        m: usize,
        mut fill: impl FnMut(usize, &mut [f32]),
        train: bool,
    ) -> Result<()> {
        let p = &self.plan;
        for i in 0..m {
            fill(i, &mut work.picture);
            self.look(work, i)?;
        }
        let size = m * p.before(0);
        bend(
            &work.first[..size],
            &self.offset,
            &mut work.inputs[0][..size],
        );
        for (l, (s, layer)) in p.layers.iter().zip(&self.layers).enumerate() {
            let (from, to) = (m * s.sizes().0, m * s.sizes().1);
            let (x, y) = if train { (l, l) } else { (0, 0) };
            let z = &mut work.outputs[y][..to];
            let x = &work.inputs[x][..from];
            forward(s, m, &layer.ww, x, z, &mut work.places[l], &mut work.room);
            let next = if train {
                let [mean, var] = &mut work.moments[l];
                moments(z, mean, var);
                normalize(z, mean, var, &mut work.spare[0]);
                &mut work.inputs[l + 1]
            } else {
                normalize(z, &layer.mean, &layer.var, &mut work.spare[0]);
                &mut work.inputs[0]
            };
            bend(z, &layer.bias, &mut next[..to]);
        }
        // The largest of each channel.
        let (n, k) = (p.width(), p.classes);
        let last = if train { p.layers.len() } else { 0 };
        let maps = work.inputs[last].chunks_exact(p.before(p.layers.len()));
        let tops = work
            .tops
            .chunks_exact_mut(n)
            .zip(work.at.chunks_exact_mut(n));
        for ((top, at), map) in tops.zip(maps).take(m) {
            top.copy_from_slice(&map[..n]);
            at.fill(0);
            fused(
                #[inline(always)]
                |_| {
                    for (q, map) in (0u32..).zip(map.chunks_exact(n)) {
                        for ((t, a), v) in top.iter_mut().zip(&mut *at).zip(map) {
                            (*t, *a) = if *v > *t { (*v, q) } else { (*t, *a) };
                        }
                    }
                },
            );
        }
        let (x, head) = (Mat::rows(&work.tops[..m * n], n), Mat::rows(&self.head, k));
        gemm(x, head, &mut work.out[..m * k], k, [m, n, k], false, true)?;
        let by = 1.0 / n as f32;
        work.out[..m * k].iter_mut().for_each(|o| *o *= by);
        Ok(())
    }

    /// Answers for `m` pictures into `work.out`.
    pub fn run(
        &self,
        work: &mut Work,
        m: usize,
        fill: impl FnMut(usize, &mut [f32]),
    ) -> Result<()> {
        self.answer(work, m, fill, false)
    }

    /// Writes the gradients of lot `q`.
    fn learn(
        &self,
        work: &mut Work,
        goal: Goal<'_>,
        q: usize,
        offsets: bool,
        g: &mut Grads,
        fill: impl Fn(usize, &mut [f32]),
    ) -> Result<()> {
        let own = lot(goal.classes.len());
        let to = goal.classes.len().min((q + 1) * own);
        g.loss = 0.0;
        let all = g.layers.iter_mut().flatten();
        for g in all.chain([&mut g.offset, &mut g.head]) {
            g.fill(0.0);
        }
        work.slopes.iter_mut().for_each(|s| s.fill(0.0));
        for from in (q * own..to).step_by(SHARD) {
            let m = SHARD.min(to - from);
            self.answer(work, m, |i, to| fill(from + i, to), true)?;
            g.loss += slopes(goal, from, &mut work.out[..m * self.plan.classes]);
            self.back(work, m, g, offsets)?;
        }
        for ((s, gw), g) in self.plan.layers.iter().zip(&work.slopes).zip(&mut g.layers) {
            gather(s, gw, &mut g[0]);
        }
        Ok(())
    }

    /// Adds the gradients of the `m` pictures in `work`, given those by the
    /// outputs in `work.out`, to `g`, and those by the layers' weights to
    /// `work.slopes`. That by the first filters' offsets only if asked.
    fn back(&self, work: &mut Work, m: usize, g: &mut Grads, offsets: bool) -> Result<()> {
        let p = &self.plan;
        let (n, k, layers) = (p.width(), p.classes, p.layers.len());
        let by = 1.0 / n as f32;
        work.out[..m * k].iter_mut().for_each(|o| *o *= by);
        let out = Mat::rows(&work.out[..m * k], k);
        let x = Mat::rows(&work.tops[..m * n], n);
        gemm(x.t(), out, &mut g.head, k, [n, m, k], true, true)?;
        let head = Mat::rows(&self.head, k);
        gemm(out, head.t(), &mut work.tops, n, [m, k, n], false, true)?;
        let [d, next] = &mut work.delta;
        let size = p.before(layers);
        d[..m * size].fill(0.0);
        let tops = work.tops.chunks_exact(n).zip(work.at.chunks_exact(n));
        for ((top, at), d) in tops.zip(d.chunks_exact_mut(size)).take(m) {
            for (c, (t, q)) in top.iter().zip(at).enumerate() {
                d[*q as usize * n + c] = *t;
            }
        }
        for l in (0..layers).rev() {
            let (s, layer) = (&p.layers[l], &self.layers[l]);
            let (from, to) = (m * s.sizes().0, m * s.sizes().1);
            let [_, total, means, vars] = &mut g.layers[l];
            let [mean, var] = &work.moments[l];
            for (to, from) in [(means, mean), (vars, var)] {
                to.iter_mut()
                    .zip(from)
                    .for_each(|(t, v)| *t += m as f32 * v);
            }
            let z = &work.outputs[l][..to];
            let dy = &mut d[..to];
            let [a, b, sum] = &mut work.spare;
            let sum = &mut sum[..s.out];
            sum.fill(0.0);
            unbend(z, &layer.bias, dy, sum);
            total.iter_mut().zip(&*sum).for_each(|(t, s)| *t += s);
            unnormalize(z, var, dy, sum, a, b);
            let mut dx = (l > 0 || offsets).then_some(&mut next[..from]);
            if let Some(d) = &mut dx {
                d.fill(0.0);
            }
            let (x, at, gw) = (&work.inputs[l], &work.places[l], &mut work.slopes[l]);
            backward(s, m, &layer.ww, &x[..from], dy, at, gw, dx, &mut work.room);
            std::mem::swap(d, next);
        }
        if offsets {
            let size = m * p.before(0);
            unbend(
                &work.first[..size],
                &self.offset,
                &mut d[..size],
                &mut g.offset,
            );
        }
        Ok(())
    }
}

/// The filters of the patches of some pictures that make them independent of
/// each other, and equally strong.
fn filters(p: &Plan, pictures: usize, some: impl Fn(usize, &mut [f32]) + Sync) -> Result<Vec<f32>> {
    let (n, c) = (p.patch(), p.channels);
    let [down, right] = [p.h, p.w].map(|n| n.saturating_sub(SIDE - 1).max(1));
    let each = down * right;
    // A picture, what each place of a patch is in all its patches, and the sums
    // of the products of two places.
    let len = [p.h * p.w * c, n * each, n * n];
    let mut parts = try_vec(
        par::block_count(pictures, len.iter().sum()),
        (Vec::new(), Vec::new(), Vec::new()),
    )?;
    for (picture, places, sums) in &mut parts {
        (*picture, *places) = (try_vec(len[0], 0.0f32)?, try_vec(len[1], 0.0f32)?);
        *sums = try_vec(len[2], 0.0f64)?;
    }
    par::blocks(
        &mut parts,
        pictures,
        n * n * each / 8,
        |own, (picture, places, sums)| {
            for i in own {
                some(i, picture);
                for (j, place) in places.chunks_exact_mut(each).enumerate() {
                    // The edge goes on beyond it.
                    let (a, b) = (j / c / SIDE, j / c % SIDE);
                    let (a, b) = (a.min(p.h - 1), b.min(p.w - 1));
                    for (r, to) in place.chunks_exact_mut(right).enumerate() {
                        let from = picture[((a + r) * p.w + b) * c + j % c..].iter();
                        to.iter_mut()
                            .zip(from.step_by(c))
                            .for_each(|(t, f)| *t = *f);
                    }
                }
                let all = places.chunks_exact(each);
                for (a, sums) in all.clone().zip(sums.chunks_exact_mut(n)) {
                    fused(
                        #[inline(always)]
                        |fma| {
                            for (s, b) in sums.iter_mut().zip(all.clone()) {
                                *s += product(fma, a, b);
                            }
                        },
                    );
                }
            }
        },
    );
    let mut cov = Matrix::zeros(n, n);
    for (_, _, sums) in &parts {
        let all = cov.as_mut_slice().iter_mut().zip(sums);
        all.for_each(|(c, s)| *c += s);
    }
    let count = (pictures * each) as f64;
    cov.as_mut_slice().iter_mut().for_each(|c| *c /= count);
    let e = SymmetricEigen::new(&cov)?;
    let mut mix = try_vec(n * n, 0.0f32)?;
    for i in 0..n {
        for (j, l) in e.eigenvalues.iter().enumerate() {
            mix[i * n + j] = (e.eigenvectors.row(i)[j] / (l.max(0.0) + 5e-4).sqrt()) as f32;
        }
    }
    Ok(mix)
}

/// The sum of the products of `a` and `b`.
#[inline(always)]
fn product(fma: bool, a: &[f32], b: &[f32]) -> f64 {
    let ((a, a_), (b, b_)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let mut sums = [0.0f32; 16];
    for (a, b) in a.iter().zip(b) {
        for (s, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
            *s = mul(fma, *a, *b, *s);
        }
    }
    let rest: f32 = a_.iter().zip(b_).map(|(a, b)| a * b).sum();
    f64::from(sums.iter().sum::<f32>() + rest)
}

impl Trainer {
    /// For batches of `batch` pictures.
    pub fn new(mut net: Net, batch: usize) -> Result<Self> {
        net.ready()?;
        let floats = |n: usize| try_vec(n, 0.0f32);
        let (offset, head) = (net.offset.len(), net.head.len());
        let pairs = || {
            let of = |s: &Shape| Ok([floats(s.weights())?, floats(s.out)?]);
            net.plan.layers.iter().map(of).collect::<Result<Vec<_>>>()
        };
        let lots = batch.div_ceil(lot(batch)).max(1);
        let grads = |_| {
            let of = |s: &Shape| {
                Ok([
                    floats(s.weights())?,
                    floats(s.out)?,
                    floats(s.out)?,
                    floats(s.out)?,
                ])
            };
            Ok(Grads {
                layers: net.plan.layers.iter().map(of).collect::<Result<_>>()?,
                offset: floats(offset)?,
                head: floats(head)?,
                loss: 0.0,
                done: Ok(()),
            })
        };
        let threads = looma::current_num_threads().min(lots);
        Ok(Self {
            works: Mutex::new(
                (0..threads)
                    .map(|_| Work::new(&net.plan, true))
                    .collect::<Result<_>>()?,
            ),
            grads: (0..lots).map(grads).collect::<Result<_>>()?,
            first: pairs()?,
            sums: pairs()?,
            offset: [floats(offset)?, floats(offset)?],
            head: [floats(head)?, floats(head)?],
            turn: Turn::new(&net.plan)?,
            net,
        })
    }

    /// Learns from a batch, of which `fill` writes picture `i`, and returns the
    /// sum of the losses.
    pub fn step(
        &mut self,
        goal: Goal<'_>,
        rates: Rates,
        fill: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Result<f64> {
        let rows = goal.classes.len();
        let lots = self.pass(goal, rates.offset[0] > 0.0, fill)?;
        let mut loss = 0.0;
        for g in &mut self.grads[..lots] {
            std::mem::replace(&mut g.done, Ok(()))?;
            loss += g.loss;
        }
        let grads = &self.grads[..lots];
        let net = &mut self.net;
        for (l, layer) in net.layers.iter_mut().enumerate() {
            let [sum, bias] = &mut self.sums[l];
            let [first, slow] = &mut self.first[l];
            add(sum, grads, |g| &g.layers[l][0]);
            add(bias, grads, |g| &g.layers[l][1]);
            push(&mut layer.bias, slow, bias, rates.bias);
            // The moments of each shard count by its pictures.
            for (i, to) in [(2, &mut layer.mean), (3, &mut layer.var)] {
                to.iter_mut().for_each(|t| *t *= 1.0 - FRESH);
                for g in grads {
                    let by = FRESH / rows as f32;
                    let from = &g.layers[l][i];
                    to.iter_mut().zip(from).for_each(|(t, v)| *t += by * v);
                }
            }
            let out = layer.bias.len();
            (sum.par_chunks_mut(PIECE))
                .zip(first.par_chunks_mut(PIECE))
                .for_each(|(g, m)| {
                    for (g, m) in g.iter_mut().zip(m) {
                        *m = MOMENTUM[0] * *m + *g;
                        *g += MOMENTUM[0] * *m;
                    }
                });
            self.turn.run(sum, out)?;
            let long = squares(&layer.w).sqrt();
            let keep = if long > 0.0 {
                ((out as f64).sqrt() / long) as f32
            } else {
                1.0
            };
            (layer.w.par_chunks_mut(PIECE))
                .zip(sum.par_chunks(PIECE))
                .for_each(|(w, g)| {
                    for (w, g) in w.iter_mut().zip(g) {
                        *w = *w * keep - rates.turn * g;
                    }
                });
        }
        let [first, sum] = &mut self.head;
        add(sum, grads, |g| &g.head);
        push(&mut net.head, first, sum, rates.head);
        if rates.offset[0] > 0.0 {
            let [first, sum] = &mut self.offset;
            add(sum, grads, |g| &g.offset);
            push(&mut net.offset, first, sum, rates.offset);
        }
        net.ready()?;
        Ok(loss)
    }

    /// Computes the lots' gradients.
    fn pass(
        &mut self,
        goal: Goal<'_>,
        offsets: bool,
        fill: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Result<usize> {
        let rows = goal.classes.len();
        let lots = rows.div_ceil(lot(rows));
        if lots > self.grads.len() {
            return Err(StatError::InvalidParameter("a batch larger than its room"));
        }
        let (net, works) = (&self.net, &self.works);
        self.grads[..lots]
            .par_iter_mut()
            .enumerate()
            .for_each(|(q, g)| {
                g.done = with_work(works, &net.plan, true, |work| {
                    net.learn(work, goal, q, offsets, g, &fill)
                });
            });
        Ok(lots)
    }
}

/// Calls `f` with one of `works`, or a new one if none is left.
pub(super) fn with_work<R>(
    works: &Mutex<Vec<Work>>,
    plan: &Plan,
    back: bool,
    f: impl FnOnce(&mut Work) -> Result<R>,
) -> Result<R> {
    let lock = || match works.lock() {
        Ok(w) => w,
        Err(e) => e.into_inner(),
    };
    let one = lock().pop();
    let mut work = match one {
        Some(w) => w,
        None => Work::new(plan, back)?,
    };
    let r = f(&mut work);
    lock().push(work);
    r
}

/// Writes the sum of a part of the shards' gradients.
fn add(to: &mut [f32], grads: &[Grads], part: impl Fn(&Grads) -> &Vec<f32> + Sync) {
    to.par_chunks_mut(PIECE).enumerate().for_each(|(q, to)| {
        to.fill(0.0);
        for g in grads {
            let from = &part(g)[q * PIECE..];
            to.iter_mut().zip(from).for_each(|(t, g)| *t += g);
        }
    });
}

/// Moves weights by momentum, with a pull towards 0. If the largest gradient
/// would move its weight by more than `most`, all count for as much less.
fn push(w: &mut [f32], first: &mut [f32], g: &[f32], [rate, pull, most]: [f32; 3]) {
    let top = rate * g.iter().fold(0.0f32, |a, g| a.max(g.abs()));
    let share = if top > most { most / top } else { 1.0 };
    for ((w, m), g) in w.iter_mut().zip(first).zip(g) {
        let g = share * g + pull * *w;
        *m = MOMENTUM[1] * *m + g;
        *w -= rate * (g + MOMENTUM[1] * *m);
    }
}

/// The sum of the squares.
fn squares(w: &[f32]) -> f64 {
    let of = |w: &[f32]| -> f64 {
        let mut sums = [0.0f32; 16];
        for w in w.chunks(16) {
            sums.iter_mut().zip(w).for_each(|(s, w)| *s += w * w);
        }
        sums.iter().map(|s| f64::from(*s)).sum()
    };
    w.chunks(1 << 12).map(of).sum()
}

/// The sum of the losses of the pictures from `from` on, whose outputs give way
/// to the loss's slopes.
fn slopes(goal: Goal<'_>, from: usize, out: &mut [f32]) -> f64 {
    let k = out.len() / (goal.classes.len() - from).min(SHARD);
    let (off, on) = (goal.smooth / k as f32, 1.0 - goal.smooth);
    let mut sum = 0.0;
    for (o, &y) in out.chunks_exact_mut(k).zip(&goal.classes[from..]) {
        let top = o.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
        let all: f32 = o.iter().map(|v| (v - top).exp()).sum();
        for (c, o) in o.iter_mut().enumerate() {
            let log = *o - top - all.ln();
            let want = off + if c == y { on } else { 0.0 };
            sum -= f64::from(want * log);
            *o = log.exp() - want;
        }
    }
    sum
}

/// Room to turn a convolution's weights.
struct Turn {
    gram: [Vec<f32>; 2],
    to: Vec<f32>,
}

impl Turn {
    fn new(p: &Plan) -> Result<Self> {
        let side = |s: &Shape| s.out.min(9 * s.inp).pow(2);
        let gram = p.layers.iter().map(side).max().unwrap_or(0);
        let all = p.layers.iter().map(Shape::weights).max().unwrap_or(0);
        Ok(Self {
            gram: [try_vec(gram, 0.0)?, try_vec(gram, 0.0)?],
            to: try_vec(all, 0.0)?,
        })
    }

    /// Turns `u`, rows of `n`, into the nearest matrix whose rows or columns,
    /// whichever are fewer, are at right angles and of length 1, about.
    fn run(&mut self, u: &mut [f32], n: usize) -> Result<()> {
        let rows = u.len() / n;
        let k = rows.min(n);
        let [g, s] = &mut self.gram;
        let (g, s, to) = (&mut g[..k * k], &mut s[..k * k], &mut self.to[..u.len()]);
        let long = squares(u).sqrt() as f32;
        if !(long > 1e-20 && long < 1e20) {
            u.fill(0.0);
            return Ok(());
        }
        let by = 1.0 / long;
        u.par_chunks_mut(PIECE)
            .for_each(|u| u.iter_mut().for_each(|u| *u *= by));
        for _ in 0..3 {
            let a = Mat::rows(u, n);
            if rows < n {
                gemm(a, a.t(), g, k, [k, n, k], false, false)?;
            } else {
                gemm(a.t(), a, g, k, [k, rows, k], false, false)?;
            }
            let q = Mat::rows(g, k);
            gemm(q, q, s, k, [k, k, k], false, false)?;
            for (s, g) in s.iter_mut().zip(&*g) {
                *s = 2.0315 * *s - 4.7750 * g;
            }
            for s in s.iter_mut().step_by(k + 1) {
                *s += 3.4445;
            }
            let s = Mat::rows(s, k);
            if rows < n {
                gemm(s, a, to, n, [k, k, n], false, false)?;
            } else {
                gemm(a, s, to, n, [rows, k, k], false, false)?;
            }
            u.copy_from_slice(to);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradients_are_the_slopes_of_the_loss() {
        let mut rng = Rng::seed_from_u64(3);
        let mut plan = Plan::new([9, 8, 2], &[12, 20], 3);
        // What such small steps change is less than numbers of 16 bits show.
        for s in &mut plan.layers {
            s.way = Way::whole(s.inp);
        }
        let n = 80;
        let x: Vec<f32> = (0..n * 9 * 8 * 2)
            .map(|_| rng.standard_normal() as f32)
            .collect();
        let fill = |i: usize, to: &mut [f32]| to.copy_from_slice(&x[i * 144..(i + 1) * 144]);
        let net = Net::new(plan, 20, fill, &mut rng).unwrap();
        let classes: Vec<usize> = (0..n).map(|i| i * 5 % 3).collect();
        let goal = Goal {
            classes: &classes,
            smooth: 0.2,
        };
        let mut t = Trainer::new(net, n).unwrap();
        // Copies of the edges would tie for the largest of a square, where the
        // loss has no slope.
        for w in t.net.layers.iter_mut().flat_map(|l| &mut l.w) {
            *w = 0.1 * rng.standard_normal() as f32;
        }
        let loss = |t: &mut Trainer| -> f64 {
            t.net.ready().unwrap();
            let lots = t.pass(goal, true, fill).unwrap();
            t.grads[..lots].iter().map(|g| g.loss).sum()
        };
        loss(&mut t);
        // Along a random direction for each group of weights.
        let mut slopes = Vec::new();
        for part in 0..10 {
            let sum = |of: &dyn Fn(&Grads) -> &Vec<f32>| -> Vec<f32> {
                let mut to = of(&t.grads[0]).clone();
                for g in &t.grads[1..] {
                    to.iter_mut().zip(of(g)).for_each(|(t, g)| *t += g);
                }
                to
            };
            let g = match part {
                8 => sum(&|g| &g.offset),
                9 => sum(&|g| &g.head),
                _ => sum(&|g| &g.layers[part / 2][part % 2]),
            };
            let dir: Vec<f32> = g.iter().map(|_| rng.standard_normal() as f32).collect();
            let slope: f64 = (g.iter().zip(&dir)).map(|(g, d)| f64::from(g * d)).sum();
            slopes.push((dir, slope));
        }
        for (part, (dir, slope)) in slopes.into_iter().enumerate() {
            let mut at = |by: f32| {
                let net = &mut t.net;
                let w = match part {
                    8 => &mut net.offset,
                    9 => &mut net.head,
                    _ if part % 2 == 0 => &mut net.layers[part / 2].w,
                    _ => &mut net.layers[part / 2].bias,
                };
                let old = w.clone();
                w.iter_mut().zip(&dir).for_each(|(w, d)| *w += by * d);
                let l = loss(&mut t);
                match part {
                    8 => t.net.offset = old,
                    9 => t.net.head = old,
                    _ if part % 2 == 0 => t.net.layers[part / 2].w = old,
                    _ => t.net.layers[part / 2].bias = old,
                }
                l
            };
            // The loss bends where another output becomes the largest of its
            // square, so a step or two may meet that.
            let found: Vec<f64> = [1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 3e-5, 2e-5, 1e-5]
                .map(|by| (at(by) - at(-by)) / (2.0 * f64::from(by)))
                .to_vec();
            let near = |f: &&f64| (**f - slope).abs() < 0.05 * slope.abs().max(1.0);
            assert!(
                found.iter().filter(near).count() >= 2,
                "{part}: {found:?}, not {slope}"
            );
        }
    }

    #[test]
    fn turned_weights_are_at_right_angles() {
        let mut r = Rng::seed_from_u64(2);
        let plan = Plan::new([8, 8, 1], &[100, 32], 2);
        let mut turn = Turn::new(&plan).unwrap();
        for (rows, n) in [(72, 100), (900, 32), (900, 100)] {
            let mut u: Vec<f32> = (0..rows * n).map(|_| r.standard_normal() as f32).collect();
            turn.run(&mut u, n).unwrap();
            let long = squares(&u) / rows.min(n) as f64;
            assert!((0.5..1.4).contains(&long), "{long}");
        }
        let mut u = vec![f32::NAN; 900 * 32];
        turn.run(&mut u, 32).unwrap();
        assert!(u.iter().all(|u| *u == 0.0));
    }
}

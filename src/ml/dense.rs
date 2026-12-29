//! Training of plain networks: dense layers with SiLU between them.
//!
//! A batch is cut into shards of [`SHARD`] rows. One thread takes a shard
//! through the whole network and back, so that what it computes stays in its
//! own cache and threads meet once a step, where the shards' gradients are
//! added and the parameters move. Shards depend on the batch alone, and are
//! added in order, so the result does not depend on the number of threads.
//!
//! The weights move by Muon (Jordan and others, 2024): a layer's momentum is
//! turned into the nearest matrix whose rows are at right angles and equally
//! long, so that rare directions are learned as fast as common ones. Here that
//! is done to [`BLOCK`] rows at a time and not to the whole layer: networks
//! come out as good, and it costs a fraction. The biases and the last layer
//! move by AdamW.

use super::tree::simd::fused;
use super::try_vec;
use crate::engine::wide;
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::gemm::{gemm, Mat};
use looma::prelude::*;
use std::ops::Range;

/// Rows that a thread takes at a time.
const SHARD: usize = 256;

/// Parameters that a thread takes at a time.
const PART: usize = 1 << 12;

/// The most rows of a layer's weights that are turned together.
const BLOCK: usize = 32;

/// The share of the momentum that a step keeps.
const MOMENTUM: f32 = 0.95;

/// AdamW's shares of its two moments that a step keeps.
const BETAS: [f64; 2] = [0.9, 0.999];

/// The least pieces for a thread, given how many multiplications there are:
/// a few are not worth waking one.
fn least(work: usize) -> usize {
    if work < 1 << 20 {
        usize::MAX
    } else {
        1
    }
}

/// What the network's outputs are held against.
#[derive(Debug, Clone, Copy)]
pub(super) enum Goal<'a> {
    /// The mean of the squares of what is missing.
    Squares(&'a [f32]),
    /// Counts, of which the output is the logarithm of the mean.
    Counts(&'a [f32]),
    /// Classes, each with an output.
    Classes(&'a [usize]),
}

/// `a b + c`, rounded once if the loop is compiled for that.
#[inline(always)]
pub(super) fn mul(fma: bool, a: f32, b: f32, c: f32) -> f32 {
    if fma {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `eˣ` for `x` in ±87, to 2 units in the last place.
#[inline(always)]
pub(super) fn exp(fma: bool, x: f32) -> f32 {
    // The nearest whole number of ln 2, in the low bits of a large float.
    let big = 12_582_912.0f32;
    let x = if x > -87.0 { x } else { -87.0 };
    let x = if x < 87.0 { x } else { 87.0 };
    let t = mul(fma, x, std::f32::consts::LOG2_E, big);
    let n = t - big;
    let r = mul(fma, n, -0.693_359_4, x);
    let r = mul(fma, n, 2.121_944_4e-4, r);
    let mut p = 1.0 / 5040.0;
    for c in [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = mul(fma, p, r, c);
    }
    p * f32::from_bits((t.to_bits() << 23).wrapping_add(127 << 23))
}

/// Below this SiLU and its slope are taken as 0, which they are to within
/// 2e-16, since the processor is slow with numbers close to the least it has.
const LOW: f32 = -40.0;

/// Adds `bias` to each row of `z`, then writes SiLU's values over it and its
/// slopes to `slope`.
fn silu_and_slope(z: &mut [f32], bias: &[f32], slope: &mut [f32]) {
    let n = bias.len();
    fused(
        #[inline(always)]
        |fma| {
            for (z, s) in z.chunks_exact_mut(n).zip(slope.chunks_exact_mut(n)) {
                for ((z, s), b) in z.iter_mut().zip(s).zip(bias) {
                    let x = *z + b;
                    let p = 1.0 / (1.0 + exp(fma, -x));
                    let p = if x > LOW { p } else { 0.0 };
                    let y = x * p;
                    *s = mul(fma, y, 1.0 - p, p);
                    *z = y;
                }
            }
        },
    );
}

/// Writes SiLU's values, `x / (1 + e⁻ˣ)`, over `z`.
pub(super) fn silu(z: &mut [f32]) {
    fused(
        #[inline(always)]
        |fma| {
            for z in z {
                let y = *z / (1.0 + exp(fma, -*z));
                *z = if *z > LOW { y } else { 0.0 };
            }
        },
    );
}

/// Where layer `l`'s weights, `[in, out]`, and then its biases start.
fn starts(widths: &[usize]) -> Vec<usize> {
    let mut at = 0;
    (widths.windows(2))
        .map(|w| {
            let start = at;
            at += w[0] * w[1] + w[1];
            start
        })
        .chain([0])
        .collect()
}

/// What one shard computes with.
struct Shard {
    /// Each layer's inputs, the first those of the network.
    inputs: Vec<Vec<f32>>,
    slopes: Vec<Vec<f32>>,
    /// The outputs, then the losses' slopes by them.
    out: Vec<f32>,
    /// Slopes by a layer's outputs, and room for those by its inputs.
    delta: [Vec<f32>; 2],
    grads: Vec<f32>,
    loss: f64,
    done: Result<()>,
}

/// A network and what training it takes.
pub(super) struct Dense {
    widths: Vec<usize>,
    /// By layer the weights, `[in, out]`, then the biases.
    pub params: Vec<f32>,
    starts: Vec<usize>,
    shards: Vec<Shard>,
    first: Vec<f32>,
    second: Vec<f32>,
    steps: i32,
    /// By layer but the last, for each block of its rows.
    turns: Vec<Vec<Turn>>,
}

impl Dense {
    /// A network with random weights, for batches of `batch` rows.
    pub fn new(widths: &[usize], batch: usize, rng: &mut Rng) -> Result<Self> {
        let starts = starts(widths);
        let count = (widths.windows(2)).map(|w| (w[0] + 1) * w[1]).sum();
        let mut params = try_vec(count, 0.0f32)?;
        let last = widths.len() - 2;
        for (i, (w, &s)) in widths.windows(2).zip(&starts).enumerate() {
            // Inside, twice PyTorch's: from smaller weights a network takes
            // long to find products of its inputs. The outputs start small,
            // since what comes out of a layer may be large.
            let reach = match i {
                0 => 3.0,
                _ if i == last => 0.5,
                _ => 2.0,
            } / (w[0] as f64).sqrt();
            // With many inputs, the first layer's offsets go far beyond them, so
            // that most units start as lines or at nothing, and few bend. From
            // there training finds the simple parts of a target first.
            let offset = if i == 0 && last > 0 {
                reach.max((0.4 * w[0] as f64).min(8.0))
            } else {
                reach
            };
            let (weights, offsets) = params[s..s + (w[0] + 1) * w[1]].split_at_mut(w[0] * w[1]);
            for (part, reach) in [(weights, reach), (offsets, offset)] {
                for p in part {
                    *p = ((2.0 * rng.next_f64() - 1.0) * reach) as f32;
                }
            }
        }
        let mut shards = Vec::new();
        for _ in 0..batch.div_ceil(SHARD) {
            let hidden = &widths[1..widths.len() - 1];
            let room = |w: &usize| try_vec(SHARD * w, 0.0f32);
            let widest = widths.iter().copied().max().unwrap_or(1);
            shards.push(Shard {
                inputs: widths[..widths.len() - 1]
                    .iter()
                    .map(room)
                    .collect::<Result<_>>()?,
                slopes: hidden.iter().map(room).collect::<Result<_>>()?,
                out: room(&widths[widths.len() - 1])?,
                delta: [room(&widest)?, room(&widest)?],
                grads: try_vec(count, 0.0)?,
                loss: 0.0,
                done: Ok(()),
            });
        }
        let mut turns = Vec::new();
        for w in widths[..widths.len() - 1].windows(2) {
            let blocks = w[0].div_ceil(BLOCK.min(w[1]));
            turns.push(
                (0..blocks)
                    .map(|_| Turn::new(w[1]))
                    .collect::<Result<_>>()?,
            );
        }
        Ok(Self {
            widths: widths.to_vec(),
            first: try_vec(count, 0.0)?,
            second: try_vec(count, 0.0)?,
            params,
            starts,
            shards,
            steps: 0,
            turns,
        })
    }

    /// Computes the gradients of the mean loss of a batch of `rows` rows, of
    /// which `fill` writes row `i`, and returns the loss.
    pub fn grads(
        &mut self,
        rows: usize,
        goal: Goal<'_>,
        fill: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Result<f64> {
        self.pass(rows, goal, fill, true)
    }

    /// The mean loss of a batch.
    pub fn loss(
        &mut self,
        rows: usize,
        goal: Goal<'_>,
        fill: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Result<f64> {
        self.pass(rows, goal, fill, false)
    }

    fn pass(
        &mut self,
        rows: usize,
        goal: Goal<'_>,
        fill: impl Fn(usize, &mut [f32]) + Sync,
        back: bool,
    ) -> Result<f64> {
        let count = rows.div_ceil(SHARD);
        if count > self.shards.len() {
            return Err(StatError::InvalidParameter("a batch larger than its room"));
        }
        let (net, params) = ((&self.widths[..], &self.starts[..]), &self.params);
        self.shards[..count]
            .par_iter_mut()
            .with_min_len(least(rows * params.len()))
            .enumerate()
            .for_each(|(q, s)| {
                let from = q * SHARD;
                let m = SHARD.min(rows - from);
                for (i, x) in s.inputs[0].chunks_exact_mut(net.0[0]).enumerate().take(m) {
                    fill(from + i, x);
                }
                s.done = s.forward(net, params, m).and_then(|()| {
                    let k = net.0[net.0.len() - 1];
                    s.loss = slopes(goal, from, &mut s.out[..m * k], k, 1.0 / rows as f32);
                    if back {
                        s.back(net, params, m)
                    } else {
                        Ok(())
                    }
                });
            });
        let mut loss = 0.0;
        for s in &mut self.shards[..count] {
            std::mem::replace(&mut s.done, Ok(()))?;
            loss += s.loss;
        }
        Ok(loss / rows as f64)
    }

    /// Moves the parameters by the gradients of the last batch, which had
    /// `rows` rows: the weights of all layers but the last at rate `lr`, and
    /// the others at half of it.
    pub fn step(&mut self, rows: usize, lr: f64, decay: f64) -> Result<()> {
        self.steps += 1;
        let (widths, starts) = (&self.widths, &self.starts);
        let shards = &self.shards[..rows.div_ceil(SHARD)];
        for (l, turns) in self.turns.iter_mut().enumerate() {
            let (inp, out) = (widths[l], widths[l + 1]);
            let at = starts[l]..starts[l] + inp * out;
            // Rows of a matrix turned as a whole would be this long.
            let rate = (lr * (out as f64 / inp as f64).sqrt()) as f32;
            let keep = (1.0 - lr * decay) as f32;
            let piece = BLOCK.min(out) * out;
            self.params[at.clone()]
                .par_chunks_mut(piece)
                .zip(self.first[at.clone()].par_chunks_mut(piece))
                .zip(self.second[at.clone()].par_chunks_mut(piece))
                .zip(turns.par_iter_mut())
                .with_min_len(least(inp * out * BLOCK * 6))
                .enumerate()
                .try_for_each(|(q, (((p, m), u), turn))| -> Result<()> {
                    let from = at.start + q * piece;
                    wide(
                        #[inline(always)]
                        || {
                            add(u, shards, from);
                            for (m, u) in m.iter_mut().zip(&mut *u) {
                                *m = MOMENTUM * *m + *u;
                                *u += MOMENTUM * *m;
                            }
                        },
                    );
                    turn.run(u, out)?;
                    wide(
                        #[inline(always)]
                        || {
                            for (p, u) in p.iter_mut().zip(u) {
                                *p = *p * keep - rate * *u;
                            }
                        },
                    );
                    Ok(())
                })?;
        }
        let layers = self.widths.len() - 1;
        for l in 0..layers {
            let bias = self.starts[l] + self.widths[l] * self.widths[l + 1];
            if l + 1 == layers {
                self.adamw(rows, self.starts[l]..bias, lr / 2.0, decay);
            }
            self.adamw(rows, bias..bias + self.widths[l + 1], lr / 2.0, 0.0);
        }
        Ok(())
    }

    /// Moves the parameters in `at` by AdamW.
    fn adamw(&mut self, rows: usize, at: Range<usize>, lr: f64, decay: f64) {
        let shards = &self.shards[..rows.div_ceil(SHARD)];
        let (b1, b2) = (BETAS[0] as f32, BETAS[1] as f32);
        let [c1, c2] = BETAS.map(|b| 1.0 - b.powi(self.steps));
        let (rate, keep) = ((lr / c1) as f32, (1.0 - lr * decay) as f32);
        let root = (1.0 / c2) as f32;
        self.params[at.clone()]
            .par_chunks_mut(PART)
            .zip(self.first[at.clone()].par_chunks_mut(PART))
            .zip(self.second[at.clone()].par_chunks_mut(PART))
            .enumerate()
            .for_each(|(q, ((p, m), v))| {
                let mut g = [0.0f32; PART];
                let g = &mut g[..p.len()];
                wide(
                    #[inline(always)]
                    || {
                        add(g, shards, at.start + q * PART);
                        for (((p, m), v), g) in p.iter_mut().zip(m).zip(v).zip(&*g) {
                            *m = b1 * *m + (1.0 - b1) * g;
                            *v = b2 * *v + (1.0 - b2) * g * g;
                            *p = *p * keep - rate * *m / ((*v * root).sqrt() + 1e-8);
                        }
                    },
                );
            });
    }

    /// How many numbers [`save`](Self::save) writes.
    pub fn len(&self) -> usize {
        3 * self.params.len()
    }

    /// Writes the bits of all that training has changed.
    pub fn save(&self, to: &mut [i32]) {
        let all = self.params.iter().chain(&self.first).chain(&self.second);
        for (t, v) in to.iter_mut().zip(all) {
            *t = v.to_bits().cast_signed();
        }
    }

    /// Goes on from what another network of this shape saved after `steps`
    /// steps.
    pub fn load(&mut self, from: &[i32], steps: usize) {
        let all = (self.params.iter_mut()).chain(&mut self.first);
        for (v, f) in all.chain(&mut self.second).zip(from) {
            *v = f32::from_bits(f.cast_unsigned());
        }
        self.steps = i32::try_from(steps).unwrap_or(i32::MAX);
    }

    #[cfg(test)]
    fn gradient(&self, rows: usize) -> Vec<f32> {
        let mut g = vec![0.0; self.params.len()];
        for s in &self.shards[..rows.div_ceil(SHARD)] {
            for (g, s) in g.iter_mut().zip(&s.grads) {
                *g += s;
            }
        }
        g
    }
}

/// Writes the sum of the shards' gradients from parameter `from` on.
#[inline(always)]
fn add(to: &mut [f32], shards: &[Shard], from: usize) {
    to.fill(0.0);
    for s in shards {
        for (t, g) in to.iter_mut().zip(&s.grads[from..]) {
            *t += g;
        }
    }
}

/// Room to turn a block of a layer's rows.
struct Turn {
    rows: Vec<f32>,
    gram: [Vec<f32>; 2],
}

/// Odd polynomials that one after another bring what is in .01..=1 to within
/// .27 of 1: of those of degree 5, each has the least error on what the one
/// before it leaves.
const TURNS: [[f32; 3]; 3] = [
    [8.09337, -23.62045, 17.44617],
    [3.63659, -2.72193, 0.53655],
    [2.6613, -1.97715, 0.45262],
];

impl Turn {
    /// For blocks of rows of `n`.
    fn new(n: usize) -> Result<Self> {
        let k = BLOCK.min(n);
        Ok(Self {
            rows: try_vec(k * n, 0.0)?,
            gram: [try_vec(k * k, 0.0)?, try_vec(k * k, 0.0)?],
        })
    }

    /// Turns `u`, rows of `n` of which there are at most `n`, into the
    /// nearest matrix whose rows are at right angles and of length 1, about.
    fn run(&mut self, u: &mut [f32], n: usize) -> Result<()> {
        let k = u.len() / n;
        let to = &mut self.rows[..k * n];
        let [g, s] = &mut self.gram;
        let (g, s) = (&mut g[..k * k], &mut s[..k * k]);
        for (t, [mut c1, mut c3, mut c5]) in TURNS.into_iter().enumerate() {
            let a = Mat::rows(u, n);
            gemm(a, a.t(), g, k, [k, n, k], false, true)?;
            if t == 0 {
                // No singular value's square is over a row's sum in the Gram.
                let top = (g.chunks_exact(k))
                    .map(|r| r.iter().map(|v| v.abs()).sum::<f32>())
                    .fold(0.0, f32::max);
                if !(top > 1e-30 && top < 1e30) {
                    u.fill(0.0);
                    return Ok(());
                }
                let by = 1.0 / top;
                c1 *= by.sqrt();
                c3 *= by.sqrt() * by;
                c5 *= by.sqrt() * by * by;
            }
            let q = Mat::rows(g, k);
            gemm(q, q, s, k, [k, k, k], false, true)?;
            for (s, g) in s.iter_mut().zip(&*g) {
                *s = c5 * *s + c3 * g;
            }
            for s in s.iter_mut().step_by(k + 1) {
                *s += c1;
            }
            gemm(Mat::rows(s, k), a, to, n, [k, k, n], false, true)?;
            u.copy_from_slice(to);
        }
        Ok(())
    }
}

impl Shard {
    /// Computes the outputs of the first `m` rows.
    fn forward(
        &mut self,
        (widths, starts): (&[usize], &[usize]),
        params: &[f32],
        m: usize,
    ) -> Result<()> {
        let layers = widths.len() - 1;
        for l in 0..layers {
            let (inp, out) = (widths[l], widths[l + 1]);
            let (w, b) = params[starts[l]..starts[l] + (inp + 1) * out].split_at(inp * out);
            let (a, rest) = self.inputs.split_at_mut(l + 1);
            let y = rest.first_mut().unwrap_or(&mut self.out);
            let y = &mut y[..m * out];
            let x = Mat::rows(&a[l][..m * inp], inp);
            gemm(x, Mat::rows(w, out), y, out, [m, inp, out], false, true)?;
            if let Some(s) = self.slopes.get_mut(l) {
                silu_and_slope(y, b, &mut s[..m * out]);
            } else {
                for row in y.chunks_exact_mut(out) {
                    for (y, b) in row.iter_mut().zip(b) {
                        *y += b;
                    }
                }
            }
        }
        Ok(())
    }

    /// Computes the gradients, from the slopes by the outputs in `out`.
    fn back(
        &mut self,
        (widths, starts): (&[usize], &[usize]),
        params: &[f32],
        m: usize,
    ) -> Result<()> {
        let layers = widths.len() - 1;
        let k = widths[layers];
        let [d, next] = &mut self.delta;
        d[..m * k].copy_from_slice(&self.out[..m * k]);
        for l in (0..layers).rev() {
            let (inp, out) = (widths[l], widths[l + 1]);
            let at = starts[l]..starts[l] + (inp + 1) * out;
            let (gw, gb) = self.grads[at.clone()].split_at_mut(inp * out);
            let dy = Mat::rows(&d[..m * out], out);
            let x = Mat::rows(&self.inputs[l][..m * inp], inp);
            gemm(x.t(), dy, gw, out, [inp, m, out], false, true)?;
            gb.fill(0.0);
            let rows = d[..m * out].chunks_exact(out);
            wide(
                #[inline(always)]
                || rows.for_each(|r| gb.iter_mut().zip(r).for_each(|(g, d)| *g += d)),
            );
            if l > 0 {
                let w = Mat::rows(&params[at][..inp * out], out);
                let to = &mut next[..m * inp];
                gemm(dy, w.t(), to, inp, [m, out, inp], false, true)?;
                let slopes = &self.slopes[l - 1];
                wide(
                    #[inline(always)]
                    || to.iter_mut().zip(slopes).for_each(|(d, s)| *d *= s),
                );
                std::mem::swap(d, next);
            }
        }
        Ok(())
    }
}

/// The sum of the losses of the rows from `from` on, whose `k` outputs each
/// give way to the loss's slopes times `share`.
fn slopes(goal: Goal<'_>, from: usize, out: &mut [f32], k: usize, share: f32) -> f64 {
    let mut sum = 0.0f64;
    let sums = &mut sum;
    match goal {
        Goal::Squares(y) => {
            for (o, y) in out.iter_mut().zip(&y[from..]) {
                let off = *o - y;
                *sums += f64::from(off * off);
                *o = 2.0 * off * share;
            }
        }
        Goal::Counts(y) => {
            for (o, y) in out.iter_mut().zip(&y[from..]) {
                let e = exp(false, *o);
                *sums += f64::from(e - y * *o);
                *o = (e - y) * share;
            }
        }
        Goal::Classes(y) => {
            for (o, &y) in out.chunks_exact_mut(k).zip(&y[from..]) {
                let top = o.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
                let own = o[y] - top;
                let mut all = 0.0;
                for o in o.iter_mut() {
                    *o = exp(false, *o - top);
                    all += *o;
                }
                *sums += f64::from(all.ln() - own);
                for (c, o) in o.iter_mut().enumerate() {
                    *o = (*o / all - if c == y { 1.0 } else { 0.0 }) * share;
                }
            }
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{loss, Activation, Linear, Module, Sequential};
    use crate::tensor::Tape;

    #[test]
    fn exponentials_are_close() {
        for i in -8600..8600 {
            let x = i as f32 * 0.01;
            let want = f64::from(x).exp();
            assert!((f64::from(exp(false, x)) / want - 1.0).abs() < 3e-7, "{x}");
        }
        assert!(exp(false, 1e30).is_finite() && exp(false, -1e30) >= 0.0);
    }

    #[test]
    fn gradients_are_those_of_the_tape() {
        let (n, d) = (600, 5);
        let mut r = Rng::seed_from_u64(1);
        let x: Vec<f32> = (0..n * d).map(|_| r.standard_normal() as f32).collect();
        let c: Vec<usize> = (0..n).map(|i| i * 7 % 3).collect();
        let y: Vec<f32> = c.iter().map(|&c| (c.min(1)) as f32).collect();
        for (goal, k) in [
            (Goal::Squares(&y), 1),
            (Goal::Counts(&y), 1),
            (Goal::Classes(&c), 3),
        ] {
            {
                let mut net = Dense::new(&[d, 20, 33, k], n, &mut r).unwrap();
                let l = net
                    .grads(n, goal, |i, o| {
                        o.copy_from_slice(&x[i * d..(i + 1) * d]);
                    })
                    .unwrap();
                let mut tape = Tape::<f32>::new();
                let mut same = Sequential::new();
                let mut vars = Vec::new();
                for (w, i) in net.widths.windows(2).zip(0..) {
                    let lin = Linear::new(&mut tape, w[0], w[1], &mut r).unwrap();
                    let at = net.starts[i];
                    let (a, b) = (at + w[0] * w[1], at + (w[0] + 1) * w[1]);
                    let bias = lin.bias.unwrap();
                    let into = tape.param_mut(lin.weight).unwrap().0;
                    into.copy_from_slice(&net.params[at..a]);
                    let into = tape.param_mut(bias).unwrap().0;
                    into.copy_from_slice(&net.params[a..b]);
                    vars.extend([(lin.weight, at..a), (bias, a..b)]);
                    same = same.add(lin);
                    if i < 2 {
                        same = same.add(Activation::Silu);
                    }
                }
                let xv = tape.input_slice(&[n, d], &x).unwrap();
                let o = same.forward(&mut tape, xv).unwrap();
                let yv = tape.input_slice(&[n, 1], &y).unwrap();
                let lv = match goal {
                    Goal::Squares(_) => loss::mse(&mut tape, o, yv),
                    Goal::Counts(_) => loss::poisson_nll(&mut tape, o, yv),
                    Goal::Classes(c) => tape.cross_entropy(o, c),
                }
                .unwrap();
                tape.zero_grad();
                tape.backward(lv).unwrap();
                let want = tape.value(lv).unwrap().data()[0];
                assert!((l - f64::from(want)).abs() < 1e-5, "{goal:?}");
                let g = net.gradient(n);
                for (v, at) in vars {
                    for (a, b) in g[at].iter().zip(tape.grad(v).unwrap()) {
                        assert!((a - b).abs() < 2e-6 * b.abs().max(1.0), "{a}, not {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_turned_block_has_rows_at_right_angles() {
        let mut r = Rng::seed_from_u64(2);
        for (k, n) in [(1, 1), (1, 9), (7, 7), (20, 64), (32, 256)] {
            let mut u: Vec<f32> = (0..k * n).map(|_| r.standard_normal() as f32).collect();
            Turn::new(n).unwrap().run(&mut u, n).unwrap();
            for (i, a) in u.chunks(n).enumerate() {
                for (j, b) in u.chunks(n).enumerate() {
                    let dot: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((dot - want).abs() < 0.65, "{k}x{n}: {dot}, not {want}");
                }
            }
        }
        // What has no direction stays put.
        for bad in [0.0, f32::NAN, f32::INFINITY] {
            let mut u = vec![bad; 12];
            Turn::new(6).unwrap().run(&mut u, 6).unwrap();
            assert_eq!(u, [0.0; 12]);
        }
    }
}

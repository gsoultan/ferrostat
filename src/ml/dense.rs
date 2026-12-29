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
//! come out as good, and it costs a fraction. The biases, the last layer and
//! what bends the first one's lines move by AdamW.

use super::knots::{Basis, Lined};
use super::tree::simd::fused;
use super::try_vec;
use crate::engine::wide;
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::gemm::{gemm, Mat};
use looma::prelude::*;
use std::ops::Range;
use std::sync::Arc;

/// Rows that a thread takes at a time.
const SHARD: usize = 256;

/// Parameters that a thread takes at a time.
const PART: usize = 1 << 12;

/// The most rows of a layer's weights that are turned together.
const BLOCK: usize = 32;

/// How many times as far as a number in the weights of the first layer's lines
/// those of its pieces move. Few rows are on each, and what they say is soon
/// lost among what the others do.
pub(super) const BENDS: f64 = 10.0;

/// The share of the momentum that a step keeps.
pub(super) const MOMENTUM: f32 = 0.95;

/// AdamW's shares of its two moments that a step keeps.
pub(super) const BETAS: [f64; 2] = [0.9, 0.999];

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

/// Adds `bias` to each row of `z`.
pub(super) fn offset(z: &mut [f32], bias: &[f32]) {
    wide(
        #[inline(always)]
        || {
            for z in z.chunks_exact_mut(bias.len()) {
                z.iter_mut().zip(bias).for_each(|(z, b)| *z += b);
            }
        },
    );
}

/// Calls `lanes` for all of `n` numbers in a row, for 16 at a time and then for
/// one, with that and the number of the first. Loops over rows of a few vectors
/// take a fraction of the time where the compiler knows how long they are.
macro_rules! by_lanes {
    ($n:expr, $lanes:ident($($a:expr),*)) => {
        let whole = $n - $n % 16;
        for at in (0..whole).step_by(16) {
            $lanes::<16>(at, $($a),*);
        }
        for at in whole..$n {
            $lanes::<1>(at, $($a),*);
        }
    };
}
pub(super) use by_lanes;

/// The `W` numbers of a row from `at` on.
#[inline(always)]
pub(super) fn take<const W: usize>(row: &[f32], at: usize) -> [f32; W] {
    let lanes = row.get(at..at + W).and_then(|r| r.first_chunk());
    lanes.copied().unwrap_or([0.0; W])
}

/// Writes `W` numbers of a row from `at` on.
#[inline(always)]
pub(super) fn put<const W: usize>(row: &mut [f32], at: usize, v: [f32; W]) {
    if let Some(r) = row.get_mut(at..at + W).and_then(|r| r.first_chunk_mut()) {
        *r = v;
    }
}

/// Writes the sum of the rows of `z` to `sum`.
fn total(z: &[f32], sum: &mut [f32]) {
    #[inline(always)]
    fn lanes<const W: usize>(at: usize, z: &[f32], sum: &mut [f32]) {
        let mut all = [0.0; W];
        for z in z.chunks_exact(sum.len()) {
            let z = take::<W>(z, at);
            for i in 0..W {
                all[i] += z[i];
            }
        }
        put(sum, at, all);
    }
    wide(
        #[inline(always)]
        || {
            by_lanes!(sum.len(), lanes(z, sum));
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

/// Random weights for a network whose layers have so many outputs: by layer the
/// weights, `[in, out]`, then the biases.
pub(super) fn start(basis: &Basis, outs: &[usize], rng: &mut Rng) -> Result<Vec<f32>> {
    let mut widths = vec![basis.weights()];
    widths.extend_from_slice(outs);
    let count = (widths.windows(2)).map(|w| (w[0] + 1) * w[1]).sum();
    let mut params = try_vec(count, 0.0f32)?;
    let last = widths.len() - 2;
    for (i, (w, s)) in widths.windows(2).zip(starts(&widths)).enumerate() {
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
    Ok(params)
}

/// What one shard computes with.
struct Shard {
    /// Each layer's inputs, the first those of the network.
    inputs: Vec<Lined>,
    /// Slopes by the first layer's table.
    table: Lined,
    slopes: Vec<Lined>,
    /// The outputs, then the losses' slopes by them.
    out: Lined,
    /// Slopes by a layer's outputs, and room for those by its inputs.
    delta: [Lined; 2],
    grads: Vec<f32>,
    loss: f64,
    done: Result<()>,
}

/// A network and what training it takes.
pub(super) struct Dense {
    /// How numbers enter the first layer.
    basis: Arc<Basis>,
    /// What it computes with.
    table: Lined,
    /// By layer the rows of weights, then the outputs.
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
    /// A network with random weights, for batches of `batch` rows, whose
    /// layers have so many outputs.
    pub fn new(basis: &Arc<Basis>, outs: &[usize], batch: usize, rng: &mut Rng) -> Result<Self> {
        let mut widths = vec![basis.weights()];
        widths.extend_from_slice(outs);
        let widths = &widths[..];
        let table = basis.rows()[0] * widths[1];
        let params = start(basis, outs, rng)?;
        let count = params.len();
        let mut shards = Vec::new();
        for _ in 0..batch.div_ceil(SHARD) {
            let hidden = &widths[1..widths.len() - 1];
            let room = |w: &usize| Lined::new(SHARD * w);
            let widest = widths[1..].iter().copied().max().unwrap_or(1);
            shards.push(Shard {
                inputs: ([basis.columns()].iter().chain(hidden))
                    .map(room)
                    .collect::<Result<_>>()?,
                table: Lined::new(table)?,
                slopes: hidden.iter().map(room).collect::<Result<_>>()?,
                out: room(&widths[widths.len() - 1])?,
                delta: [room(&widest)?, room(&widest)?],
                grads: try_vec(count, 0.0)?,
                loss: 0.0,
                done: Ok(()),
            });
        }
        let mut turns: Vec<Vec<Turn>> = Vec::new();
        for (l, w) in widths[..widths.len() - 1].windows(2).enumerate() {
            let rows = if l == 0 { basis.columns() } else { w[0] };
            let most = BLOCK.min(w[1]);
            turns.push(
                (0..rows)
                    .step_by(most)
                    .map(|i| Turn::new(most.min(rows - i), w[1]))
                    .collect::<Result<_>>()?,
            );
        }
        Ok(Self {
            basis: Arc::clone(basis),
            table: Lined::new(table)?,
            widths: widths.to_vec(),
            first: try_vec(count, 0.0)?,
            second: try_vec(count, 0.0)?,
            params,
            starts: starts(widths),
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
        let out = self.widths[1];
        self.basis
            .table(&self.params[..self.widths[0] * out], out, &mut self.table);
        let net = Shape {
            basis: &self.basis,
            table: &self.table,
            widths: &self.widths,
            starts: &self.starts,
        };
        let (params, d) = (&self.params, self.basis.columns());
        self.shards[..count]
            .par_iter_mut()
            .with_min_len(least(rows * params.len()))
            .enumerate()
            .for_each(|(q, s)| {
                let from = q * SHARD;
                let m = SHARD.min(rows - from);
                for (i, x) in s.inputs[0].chunks_exact_mut(d).enumerate().take(m) {
                    fill(from + i, x);
                }
                net.basis.enter(&mut s.inputs[0][..m * d]);
                s.done = s.forward(net, params, m).and_then(|()| {
                    let k = net.widths[net.widths.len() - 1];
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
    /// `rows` rows: the weights of all layers but the last at rate `lr`, the
    /// others at half of it, and what bends the first layer's lines at
    /// [`BENDS`] times what the lines' weights move by.
    pub fn step(&mut self, rows: usize, lr: f64, decay: f64) -> Result<()> {
        self.steps += 1;
        let (widths, starts) = (&self.widths, &self.starts);
        let shards = &self.shards[..rows.div_ceil(SHARD)];
        for (l, turns) in self.turns.iter_mut().enumerate() {
            let (inp, out) = (widths[l], widths[l + 1]);
            let count = turns.iter().map(|t| t.rows.len()).sum::<usize>();
            let at = starts[l]..starts[l] + count;
            // Rows of a matrix turned as a whole would be this long.
            let rate = (lr * (out as f64 / inp as f64).sqrt()) as f32;
            let keep = (1.0 - lr * decay) as f32;
            let moved = Moved {
                shards,
                rate,
                keep,
                out,
                least: least(inp * out * BLOCK * 6),
            };
            moved.go(
                turns,
                &mut self.params[at.clone()],
                &mut self.first[at.clone()],
                &mut self.second[at.clone()],
                at.start,
            )?;
        }
        let layers = self.widths.len() - 1;
        let (inp, out) = (self.widths[0], self.widths[1]);
        let bends = lr * BENDS / (inp as f64).sqrt();
        self.adamw(
            rows,
            self.basis.columns() * out..inp * out,
            bends,
            lr * decay,
        );
        for l in 0..layers {
            let bias = self.starts[l] + self.widths[l] * self.widths[l + 1];
            if l + 1 == layers {
                self.adamw(rows, self.starts[l]..bias, lr / 2.0, lr / 2.0 * decay);
            }
            self.adamw(rows, bias..bias + self.widths[l + 1], lr / 2.0, 0.0);
        }
        Ok(())
    }

    /// Moves the parameters in `at` by AdamW, less a `share` of them.
    fn adamw(&mut self, rows: usize, at: Range<usize>, lr: f64, share: f64) {
        let shards = &self.shards[..rows.div_ceil(SHARD)];
        let (b1, b2) = (BETAS[0] as f32, BETAS[1] as f32);
        let [c1, c2] = BETAS.map(|b| 1.0 - b.powi(self.steps));
        let (rate, keep) = ((lr / c1) as f32, (1.0 - share) as f32);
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
                            *p = *p * keep - rate * *m * over_root(*v * root + 1e-16);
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

/// What the weights of a layer move by.
struct Moved<'a> {
    shards: &'a [Shard],
    rate: f32,
    keep: f32,
    out: usize,
    /// The least blocks for a thread.
    least: usize,
}

impl Moved<'_> {
    /// Moves the weights `p` of the blocks `turns`, from parameter `from` on,
    /// whose momenta are `m`.
    fn go(
        &self,
        turns: &mut [Turn],
        p: &mut [f32],
        m: &mut [f32],
        u: &mut [f32],
        from: usize,
    ) -> Result<()> {
        if turns.len() > self.least {
            let (a, b) = turns.split_at_mut(turns.len() / 2);
            let at = a.iter().map(|t| t.rows.len()).sum();
            let ((p, q), (m, n), (u, v)) =
                (p.split_at_mut(at), m.split_at_mut(at), u.split_at_mut(at));
            let (a, b) = looma::join(
                || self.go(a, p, m, u, from),
                || self.go(b, q, n, v, from + at),
            );
            return a.and(b);
        }
        let (mut p, mut m, mut u, mut from) = (p, m, u, from);
        for turn in turns {
            let at = turn.rows.len();
            let (now, rest) = std::mem::take(&mut p).split_at_mut(at);
            p = rest;
            let (m1, rest) = std::mem::take(&mut m).split_at_mut(at);
            m = rest;
            let (u1, rest) = std::mem::take(&mut u).split_at_mut(at);
            u = rest;
            wide(
                #[inline(always)]
                || {
                    add(u1, self.shards, from);
                    for (m, u) in m1.iter_mut().zip(&mut *u1) {
                        *m = MOMENTUM * *m + *u;
                        *u += MOMENTUM * *m;
                    }
                },
            );
            turn.run(u1, self.out)?;
            wide(
                #[inline(always)]
                || {
                    for (p, u) in now.iter_mut().zip(u1) {
                        *p = *p * self.keep - self.rate * *u;
                    }
                },
            );
            from += at;
        }
        Ok(())
    }
}

/// One over the square root of `v`, which is over 1e-30, to within 5 millionths
/// of it: processors take many times as long for the exact one.
#[inline(always)]
fn over_root(v: f32) -> f32 {
    // Halving the exponent is a guess to within 4%, which Newton's steps
    // square twice.
    let mut r = f32::from_bits(0x5f37_59df_u32.wrapping_sub(v.to_bits() >> 1));
    for _ in 0..2 {
        r *= 1.5 - 0.5 * v * r * r;
    }
    r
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
pub(super) const TURNS: [[f32; 3]; 3] = [
    [8.09337, -23.62045, 17.44617],
    [3.63659, -2.72193, 0.53655],
    [2.6613, -1.97715, 0.45262],
];

impl Turn {
    /// For `k` rows of `n`.
    fn new(k: usize, n: usize) -> Result<Self> {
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
                // The matrix is made shorter by that first, for its fourth
                // powers may be too large or small for a float.
                let by = 1.0 / top;
                g.iter_mut().for_each(|g| *g *= by);
                [c1, c3, c5] = [c1, c3, c5].map(|c| c * by.sqrt());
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

/// A network but for its weights.
#[derive(Clone, Copy)]
struct Shape<'a> {
    basis: &'a Basis,
    table: &'a [f32],
    widths: &'a [usize],
    starts: &'a [usize],
}

impl Shard {
    /// Computes the outputs of the first `m` rows.
    fn forward(&mut self, net: Shape<'_>, params: &[f32], m: usize) -> Result<()> {
        let Shape { widths, starts, .. } = net;
        let layers = widths.len() - 1;
        for l in 0..layers {
            let (inp, out) = (widths[l], widths[l + 1]);
            let (w, b) = params[starts[l]..starts[l] + (inp + 1) * out].split_at(inp * out);
            let (a, rest) = self.inputs.split_at_mut(l + 1);
            let y = rest.first_mut().map_or(&mut self.out[..], |y| y);
            let y = &mut y[..m * out];
            if l == 0 {
                let x = &a[0][..m * net.basis.columns()];
                net.basis.forward(x, net.table, out, y)?;
            } else {
                let x = Mat::rows(&a[l][..m * inp], inp);
                gemm(x, Mat::rows(w, out), y, out, [m, inp, out], false, true)?;
            }
            if let Some(s) = self.slopes.get_mut(l) {
                silu_and_slope(y, b, &mut s[..m * out]);
            } else {
                offset(y, b);
            }
        }
        Ok(())
    }

    /// Computes the gradients, from the slopes by the outputs in `out`.
    fn back(&mut self, net: Shape<'_>, params: &[f32], m: usize) -> Result<()> {
        let Shape { widths, starts, .. } = net;
        let layers = widths.len() - 1;
        let k = widths[layers];
        let [d, next] = &mut self.delta;
        d[..m * k].copy_from_slice(&self.out[..m * k]);
        for l in (0..layers).rev() {
            let (inp, out) = (widths[l], widths[l + 1]);
            let at = starts[l]..starts[l] + (inp + 1) * out;
            let (gw, gb) = self.grads[at.clone()].split_at_mut(inp * out);
            let dy = Mat::rows(&d[..m * out], out);
            if l == 0 {
                let x = &self.inputs[0][..m * net.basis.columns()];
                (net.basis).back(x, &d[..m * out], out, &mut self.table)?;
                net.basis.slopes(&self.table, out, gw);
            } else {
                let x = Mat::rows(&self.inputs[l][..m * inp], inp);
                gemm(x.t(), dy, gw, out, [inp, m, out], false, true)?;
            }
            total(&d[..m * out], gb);
            if l > 0 {
                let w = Mat::rows(&params[at][..inp * out], out);
                let to = &mut next[..m * inp];
                gemm(dy, w.t(), to, inp, [m, out, inp], false, true)?;
                let slopes = &self.slopes[l - 1][..];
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
    use crate::linalg::Matrix;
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
    fn roots_are_close() {
        for i in -300..300 {
            let v = 1.25f32.powi(i);
            let want = 1.0 / f64::from(v).sqrt();
            if v > 1e-30 && v < 1e30 {
                assert!((f64::from(over_root(v)) / want - 1.0).abs() < 5e-6, "{v}");
            }
        }
    }

    #[test]
    fn gradients_are_those_of_the_tape() {
        let (n, d) = (600, 5);
        let mut r = Rng::seed_from_u64(1);
        let x: Vec<f64> = (0..n * d).map(|_| r.standard_normal()).collect();
        let x = Matrix::from_vec(n, d, x).unwrap();
        let [basis, _] = Basis::new(&x);
        let mut at = vec![0.0f32; n * d];
        basis.knots().place(x.as_slice(), &mut at);
        // What the weights are multiplied by: what comes of a 1 for each.
        let rows = basis.weights();
        let mut ones = vec![0.0f32; rows * rows];
        ones.iter_mut().step_by(rows + 1).for_each(|v| *v = 1.0);
        let mut table = vec![0.0f32; basis.rows()[0] * rows];
        basis.table(&ones, rows, &mut table);
        let mut x = vec![0.0f32; n * rows];
        basis.forward(&at, &table, rows, &mut x).unwrap();
        let c: Vec<usize> = (0..n).map(|i| i * 7 % 3).collect();
        let y: Vec<f32> = c.iter().map(|&c| (c.min(1)) as f32).collect();
        for (goal, k) in [
            (Goal::Squares(&y), 1),
            (Goal::Counts(&y), 1),
            (Goal::Classes(&c), 3),
        ] {
            {
                let mut net = Dense::new(&basis, &[20, 33, k], n, &mut r).unwrap();
                let l = net
                    .grads(n, goal, |i, o| {
                        o.copy_from_slice(&at[i * d..(i + 1) * d]);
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
                let xv = tape.input_slice(&[n, rows], &x).unwrap();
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
            Turn::new(k, n).unwrap().run(&mut u, n).unwrap();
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
            Turn::new(2, 6).unwrap().run(&mut u, 6).unwrap();
            assert_eq!(u, [0.0; 12]);
        }
    }
}

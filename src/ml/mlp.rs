//! Multilayer perceptrons for tables: [`MlpClassifier`] and
//! [`MlpRegressor`]. Each is a few small networks whose answers are averaged,
//! trained side by side, one to a core.

use std::sync::Mutex;

use super::dense::{silu, Dense, Goal};
use super::{
    check_len, check_out, check_predict, check_train, count_classes, softmax_in_place, try_vec,
    Predict, PredictProba,
};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::nn::optim::schedule;
use crate::random::Rng;
use crate::tensor::gemm::{gemm, Mat};
use looma::prelude::*;

/// Rows pushed through a network at once when predicting.
const CHUNK: usize = 256;

/// Chunks that are predicted at the same time, at most.
const LANES: usize = 32;

/// Settings shared by the classifier and the regressor.
#[derive(Debug, Clone, PartialEq)]
struct Config {
    hidden: Vec<usize>,
    networks: usize,
    learning_rate: f64,
    weight_decay: Option<f64>,
    batch_size: Option<usize>,
    epochs: Option<usize>,
    validation: Option<f64>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            hidden: vec![64, 64, 64],
            networks: 8,
            learning_rate: 0.015,
            weight_decay: None,
            batch_size: None,
            epochs: None,
            validation: None,
        }
    }
}

impl Config {
    fn check(&self) -> Result<()> {
        if self.hidden.contains(&0) {
            return Err(StatError::InvalidParameter(
                "hidden layers need at least one unit",
            ));
        }
        if !(self.learning_rate > 0.0 && self.learning_rate.is_finite()) {
            return Err(StatError::InvalidParameter("learning_rate must be > 0"));
        }
        if (self.weight_decay).is_some_and(|v| !(v >= 0.0 && v.is_finite())) {
            return Err(StatError::InvalidParameter("weight_decay must be >= 0"));
        }
        if self.networks == 0 || self.batch_size == Some(0) || self.epochs == Some(0) {
            return Err(StatError::InvalidParameter(
                "networks, batch_size and max_epochs must be >= 1",
            ));
        }
        if (self.validation).is_some_and(|v| !(0.0..0.9).contains(&v)) {
            return Err(StatError::InvalidParameter(
                "validation_fraction must be in [0, 0.9)",
            ));
        }
        Ok(())
    }

    /// Rows that each network holds back, of `n`.
    fn held(&self, n: usize) -> usize {
        match self.validation {
            Some(v) => (n as f64 * v).round() as usize,
            None => (n / 10).min(10_000),
        }
    }

    /// Rows per step and epochs, for `n` rows to train on.
    fn plan(&self, n: usize) -> (usize, usize) {
        let batch = self.batch_size.unwrap_or_else(|| {
            let mut b = 32;
            while b < 1024 && b * 2 * 100 <= n {
                b *= 2;
            }
            b
        });
        let batch = batch.min(n.max(1));
        let steps = n.div_ceil(batch).max(1);
        let epochs = (self.epochs).unwrap_or_else(|| 2500usize.div_ceil(steps).clamp(5, 40));
        (batch, epochs)
    }
}

macro_rules! setters {
    ($t:ty) => {
        impl $t {
            /// The widths of the hidden layers of each network, each followed
            /// by a SiLU (default `[64, 64, 64]`). Empty is a linear model.
            pub fn hidden_layers(mut self, widths: &[usize]) -> Self {
                self.config.hidden = widths.to_vec();
                self
            }

            /// Networks whose answers are averaged (default 8). Several small
            /// ones err less than a large one that takes as long.
            pub fn networks(mut self, n: usize) -> Self {
                self.config.networks = n;
                self
            }

            /// The highest learning rate, reached after 0.3 of the training
            /// (default 0.015).
            pub fn learning_rate(mut self, lr: f64) -> Self {
                self.config.learning_rate = lr;
                self
            }

            /// Decoupled weight decay. Unset, it is 0.2 for few rows and falls
            /// to 0.011 for a million: `0.2 / (1 + rows / 60000)`.
            pub fn weight_decay(mut self, wd: f64) -> Self {
                self.config.weight_decay = Some(wd);
                self
            }

            /// Rows per step. Unset, it is 32, doubled while an epoch keeps
            /// at least a hundred steps, up to 1024.
            pub fn batch_size(mut self, n: usize) -> Self {
                self.config.batch_size = Some(n);
                self
            }

            /// Epochs of training. Unset, it is as many as make 2500 steps,
            /// but at least 5 and at most 40.
            pub fn max_epochs(mut self, n: usize) -> Self {
                self.config.epochs = Some(n);
                self
            }

            /// The share of the rows that each network holds back, other rows
            /// for each, to choose the epoch it keeps: the last, unless an earlier
            /// one was better by more than chance. Unset, it is a tenth
            /// but at most 10,000 rows. With 0 the last epoch is kept.
            pub fn validation_fraction(mut self, f: f64) -> Self {
                self.config.validation = Some(f);
                self
            }
        }
    };
}

/// A multilayer perceptron classifier (scikit-learn's `MLPClassifier`;
/// the network PyTorch or Keras users build for a table).
///
/// It is a few small [`networks`](Self::networks) whose probabilities are
/// averaged. Inputs are standardized with the training rows' means and
/// standard deviations. Each network trains on all but
/// [`validation_fraction`](Self::validation_fraction) of the rows with
/// softmax cross-entropy, its weights moved by Muon and its last layer by
/// AdamW, at a rate that rises and then falls to nothing over
/// [`max_epochs`](Self::max_epochs). The last epoch is kept, unless an
/// earlier one did better on the rows held back by more than chance.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{MlpClassifier, Predict};
/// use ferrostat::random::Rng;
///
/// // Inside or outside the unit circle.
/// let mut rng = Rng::seed_from_u64(0);
/// let (mut x, mut y) = (Vec::new(), Vec::new());
/// for _ in 0..400 {
///     let (a, b) = (rng.next_f64() * 4.0 - 2.0, rng.next_f64() * 4.0 - 2.0);
///     x.extend([a, b]);
///     y.push(usize::from(a * a + b * b < 1.0));
/// }
/// let x = Matrix::from_vec(400, 2, x).unwrap();
/// let m = MlpClassifier::new().hidden_layers(&[32]).fit(&x, &y, &mut rng).unwrap();
/// let p = m.predict(&x).unwrap();
/// let right = p.iter().zip(&y).filter(|(a, b)| a == b).count();
/// assert!(right > 360);
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MlpClassifier {
    config: Config,
}

/// A multilayer perceptron regressor (scikit-learn's `MLPRegressor`):
/// [`MlpClassifier`]'s networks and training with one output and the squared
/// error of the standardized target, or the Poisson loss for
/// [`counts`](Self::counts).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MlpRegressor {
    config: Config,
    counts: bool,
}

setters!(MlpClassifier);
setters!(MlpRegressor);

impl MlpClassifier {
    /// The defaults: 8 networks of three hidden layers of 64.
    pub fn new() -> Self {
        Self::default()
    }

    /// Trains on the rows of `x` with labels `y` in `0..k`.
    ///
    /// # Errors
    ///
    /// Empty or non-finite input, mismatched lengths, fewer than two
    /// classes, invalid settings, a learning rate at which training runs
    /// away, or no memory for the networks.
    pub fn fit(&self, x: &Matrix, y: &[usize], rng: &mut Rng) -> Result<FittedMlpClassifier> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        let k = count_classes(y)?;
        let nets = train(&self.config, x, Target::Classes(y), k, rng)?;
        Ok(FittedMlpClassifier { nets, k })
    }
}

impl MlpRegressor {
    /// The same defaults as [`MlpClassifier::new`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Says whether the targets are counts, or other amounts of 0 or more
    /// whose spread grows with their mean (default no). Then the loss is
    /// Poisson's, and predictions are above 0.
    pub fn counts(mut self, yes: bool) -> Self {
        self.counts = yes;
        self
    }

    /// Trains on the rows of `x` with targets `y`.
    ///
    /// # Errors
    ///
    /// Empty or non-finite input, mismatched lengths, invalid settings,
    /// [`counts`](Self::counts) below 0 or all 0, a learning rate at which
    /// training runs away, or no memory for the networks.
    pub fn fit(&self, x: &Matrix, y: &[f64], rng: &mut Rng) -> Result<FittedMlpRegressor> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        super::check_finite(y)?;
        let n = y.len() as f64;
        let mean = y.iter().sum::<f64>() / n;
        let (shift, scale) = if self.counts {
            if !(mean > 0.0) || y.iter().any(|&v| v < 0.0) {
                return Err(StatError::InvalidParameter(
                    "counts must be >= 0, and not all 0",
                ));
            }
            (0.0, mean)
        } else {
            let sd = (y.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
            (mean, if sd > 0.0 { sd } else { 1.0 })
        };
        let z: Vec<f32> = y.iter().map(|v| ((v - shift) / scale) as f32).collect();
        let target = if self.counts {
            Target::Counts(&z)
        } else {
            Target::Values(&z)
        };
        Ok(FittedMlpRegressor {
            nets: train(&self.config, x, target, 1, rng)?,
            counts: self.counts,
            shift,
            scale,
        })
    }
}

/// A trained [`MlpClassifier`].
#[derive(Debug)]
pub struct FittedMlpClassifier {
    nets: Nets,
    k: usize,
}

/// A trained [`MlpRegressor`].
#[derive(Debug)]
pub struct FittedMlpRegressor {
    nets: Nets,
    counts: bool,
    shift: f64,
    scale: f64,
}

macro_rules! fitted {
    ($t:ty) => {
        impl $t {
            /// How many epochs each network trained, and the one that each
            /// kept (counted from 1).
            pub fn epochs(&self) -> (usize, Vec<usize>) {
                let kept = self.nets.each.iter().map(|n| n.kept).collect();
                (self.nets.epochs, kept)
            }
        }
    };
}

fitted!(FittedMlpClassifier);
fitted!(FittedMlpRegressor);

impl PredictProba for FittedMlpClassifier {
    fn n_classes(&self) -> usize {
        self.k
    }

    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.nets.inputs())?;
        check_out(out, x.rows(), self.k)?;
        (self.nets).average(x, out.as_mut_slice(), softmax_in_place, |o, p| {
            o.copy_from_slice(p);
        })
    }
}

impl Predict for FittedMlpClassifier {
    type Output = usize;

    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_predict(x, self.nets.inputs())?;
        check_len(x.rows(), out.len())?;
        self.nets.average(x, out, softmax_in_place, |o, p| {
            let best = (0..p.len()).fold(0, |b, j| if p[j] > p[b] { j } else { b });
            o.fill(best);
        })
    }
}

impl Predict for FittedMlpRegressor {
    type Output = f64;

    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.nets.inputs())?;
        check_len(x.rows(), out.len())?;
        let (shift, scale) = (self.shift, self.scale);
        let last = |v: &mut [f64]| {
            if self.counts {
                v.iter_mut().for_each(|v| *v = v.exp());
            }
        };
        (self.nets).average(x, out, last, |o, v| o.fill(v[0] * scale + shift))
    }
}

#[derive(Clone, Copy)]
enum Target<'a> {
    Classes(&'a [usize]),
    Values(&'a [f32]),
    Counts(&'a [f32]),
}

/// One trained network.
#[derive(Debug)]
struct Net {
    /// By layer the weights, `[in, out]`, then the biases.
    params: Vec<f32>,
    kept: usize,
}

/// Trained networks of one shape, on standardized inputs.
#[derive(Debug)]
struct Nets {
    /// Per input column: mean and 1 / standard deviation.
    shift: Vec<f64>,
    scale: Vec<f64>,
    widths: Vec<usize>,
    each: Vec<Net>,
    epochs: usize,
    /// What [`LANES`] chunks compute with, to predict without allocating.
    lanes: Mutex<Vec<Lane>>,
}

#[derive(Debug)]
struct Lane {
    /// The standardized rows, and two layers' values.
    values: [Vec<f32>; 3],
    sums: Vec<f64>,
    /// One row's outputs.
    row: Vec<f64>,
    done: Result<()>,
}

impl Nets {
    fn inputs(&self) -> usize {
        self.widths[0]
    }

    /// Calls `each` with every row's part of `out` and the mean over the
    /// networks of what `last` makes of their outputs for it.
    fn average<T: Send>(
        &self,
        x: &Matrix,
        out: &mut [T],
        last: impl Fn(&mut [f64]) + Sync,
        each: impl Fn(&mut [T], &[f64]) + Sync,
    ) -> Result<()> {
        if x.rows() == 0 {
            return Ok(());
        }
        let mut lanes = self
            .lanes
            .lock()
            .map_err(|_| StatError::InvalidParameter("a prediction panicked"))?;
        let k = *self.widths.last().unwrap_or(&1);
        let per = out.len() / x.rows();
        let wave = LANES * CHUNK;
        for (w, out) in out.chunks_mut(wave * per).enumerate() {
            let count = (out.len() / per).div_ceil(CHUNK);
            out.par_chunks_mut(CHUNK * per)
                .zip(lanes[..count].par_iter_mut())
                .enumerate()
                .for_each(|(c, (out, lane))| {
                    lane.done = self.chunk(x, w * wave + c * CHUNK, out.len() / per, lane, &last);
                    for (o, p) in out.chunks_exact_mut(per).zip(lane.sums.chunks_exact(k)) {
                        each(o, p);
                    }
                });
            for lane in &mut lanes[..count] {
                std::mem::replace(&mut lane.done, Ok(()))?;
            }
        }
        Ok(())
    }

    /// Writes the means for rows `from..from + m` to `lane.sums`.
    fn chunk(
        &self,
        x: &Matrix,
        from: usize,
        m: usize,
        lane: &mut Lane,
        last: impl Fn(&mut [f64]),
    ) -> Result<()> {
        let [rows, a, b] = &mut lane.values;
        let d = self.inputs();
        for (r, o) in rows.chunks_exact_mut(d).enumerate().take(m) {
            standard(x.row(from + r), &self.shift, &self.scale, o);
        }
        let k = *self.widths.last().unwrap_or(&1);
        let sums = &mut lane.sums[..m * k];
        sums.fill(0.0);
        let share = 1.0 / self.each.len() as f64;
        for net in &self.each {
            a[..m * d].copy_from_slice(&rows[..m * d]);
            let mut at = 0;
            for (l, w) in self.widths.windows(2).enumerate() {
                let (inp, out) = (w[0], w[1]);
                let (w, bias) = net.params[at..at + (inp + 1) * out].split_at(inp * out);
                at += (inp + 1) * out;
                let (x, y) = (Mat::rows(&a[..m * inp], inp), &mut b[..m * out]);
                gemm(x, Mat::rows(w, out), y, out, [m, inp, out], false, true)?;
                for row in y.chunks_exact_mut(out) {
                    for (v, c) in row.iter_mut().zip(bias) {
                        *v += c;
                    }
                }
                if l + 2 < self.widths.len() {
                    silu(y);
                }
                std::mem::swap(a, b);
            }
            for (s, v) in sums.chunks_exact_mut(k).zip(a.chunks_exact(k)) {
                for (o, &v) in lane.row.iter_mut().zip(v) {
                    *o = f64::from(v);
                }
                last(&mut lane.row);
                for (s, &o) in s.iter_mut().zip(&lane.row) {
                    *s += share * o;
                }
            }
        }
        Ok(())
    }
}

/// Writes a row of inputs, standardized.
fn standard(row: &[f64], shift: &[f64], scale: &[f64], out: &mut [f32]) {
    for (((o, v), m), s) in out.iter_mut().zip(row).zip(shift).zip(scale) {
        *o = ((v - m) * s) as f32;
    }
}

/// Trains the networks, of `out` outputs.
fn train(c: &Config, x: &Matrix, target: Target<'_>, out: usize, rng: &mut Rng) -> Result<Nets> {
    c.check()?;
    let (n, d) = (x.rows(), x.cols());
    let mut shift = try_vec(d, 0.0)?;
    let mut scale = try_vec(d, 0.0)?;
    for row in x.as_slice().chunks_exact(d) {
        for (s, &v) in shift.iter_mut().zip(row) {
            *s += v;
        }
    }
    shift.iter_mut().for_each(|s| *s /= n as f64);
    for row in x.as_slice().chunks_exact(d) {
        for ((s, &m), &v) in scale.iter_mut().zip(&shift).zip(row) {
            *s += (v - m) * (v - m);
        }
    }
    for s in &mut scale {
        let sd = (*s / n as f64).sqrt();
        *s = if sd > 0.0 { 1.0 / sd } else { 1.0 };
    }
    let mut xs = try_vec(n * d, 0.0f32)?;
    super::par::rows(&mut xs, d, d, |from, block| {
        for (i, o) in block.chunks_exact_mut(d).enumerate() {
            standard(x.row(from + i), &shift, &scale, o);
        }
    });

    let mut widths = vec![d];
    widths.extend_from_slice(&c.hidden);
    widths.push(out);
    let held = c.held(n);
    let held = if held < n { held } else { 0 };
    let (batch, epochs) = c.plan(n - held);
    let task = Task {
        xs: &xs,
        target,
        widths: &widths,
        held,
        batch,
        epochs,
        rate: c.learning_rate,
        decay: (c.weight_decay).unwrap_or(0.2 / (1.0 + n as f64 / 60_000.0)),
    };
    // Each network draws from its own stream, so that they can train side by
    // side.
    let seeds: Vec<u64> = (0..c.networks).map(|_| rng.next_u64()).collect();
    let each = seeds
        .par_iter()
        .map(|&seed| task.network(&mut Rng::seed_from_u64(seed)))
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let widest = widths.iter().copied().max().unwrap_or(1);
    let lanes = (0..LANES)
        .map(|_| {
            let room = || try_vec(CHUNK * widest, 0.0f32);
            Ok(Lane {
                values: [room()?, room()?, room()?],
                sums: try_vec(CHUNK * out, 0.0)?,
                row: try_vec(out, 0.0)?,
                done: Ok(()),
            })
        })
        .collect::<Result<_>>()?;
    Ok(Nets {
        shift,
        scale,
        widths,
        each,
        epochs,
        lanes: Mutex::new(lanes),
    })
}

/// Whether an epoch with the losses `now` is to be kept rather than one with
/// those `then`. The last epoch, at the end of the learning rate's fall, is
/// kept unless it is worse by more than chance would make it.
fn better(now: &[f64], then: &[f64], last: bool) -> bool {
    let n = now.len() as f64;
    let mean = now.iter().zip(then).map(|(a, b)| a - b).sum::<f64>() / n;
    if !last || now.len() < 2 || !mean.is_finite() {
        return mean < 0.0;
    }
    let square = (now.iter().zip(then)).map(|(a, b)| (a - b - mean) * (a - b - mean));
    mean < 2.0 * (square.sum::<f64>() / (n - 1.0) / n).sqrt()
}

/// What all networks of a model train on, and how.
struct Task<'a> {
    xs: &'a [f32],
    target: Target<'a>,
    widths: &'a [usize],
    held: usize,
    batch: usize,
    epochs: usize,
    rate: f64,
    decay: f64,
}

impl Task<'_> {
    /// Trains one network.
    fn network(&self, rng: &mut Rng) -> Result<Net> {
        let d = self.widths[0];
        let mut order: Vec<usize> = (0..self.xs.len() / d).collect();
        rng.shuffle(&mut order);
        let (held, fit) = order.split_at_mut(self.held);
        let mut net = Dense::new(self.widths, self.batch, rng)?;
        let mut values = try_vec(self.batch, 0.0f32)?;
        let mut classes = try_vec(self.batch, 0usize)?;
        let mut goal = |rows: &[usize], see: &mut dyn FnMut(Goal<'_>) -> Result<f64>| {
            let y = match self.target {
                Target::Classes(y) => {
                    for (c, &r) in classes.iter_mut().zip(rows) {
                        *c = y[r];
                    }
                    return see(Goal::Classes(&classes));
                }
                Target::Values(y) | Target::Counts(y) => y,
            };
            for (v, &r) in values.iter_mut().zip(rows) {
                *v = y[r];
            }
            see(match self.target {
                Target::Counts(_) => Goal::Counts(&values),
                _ => Goal::Squares(&values),
            })
        };
        let steps = self.epochs * fit.len().div_ceil(self.batch);
        let mut best = Net {
            params: Vec::new(),
            kept: 0,
        };
        // The loss on each of about ten parts of the rows held back, now and in
        // the epoch kept.
        let part = self.held.div_ceil(10).clamp(1, self.batch);
        let mut now = try_vec(self.held.div_ceil(part), 0.0f64)?;
        let mut then = try_vec(now.len(), f64::INFINITY)?;
        let mut at = 0;
        for epoch in 1..=self.epochs {
            rng.shuffle(fit);
            for rows in fit.chunks(self.batch) {
                let fill =
                    |i: usize, o: &mut [f32]| o.copy_from_slice(&self.xs[rows[i] * d..][..d]);
                goal(rows, &mut |g| net.grads(rows.len(), g, fill))?;
                let rate = schedule::one_cycle(self.rate, steps, 0.3, at);
                net.step(rows.len(), rate, self.decay)?;
                at += 1;
            }
            for (loss, rows) in now.iter_mut().zip(held.chunks(part)) {
                let fill =
                    |i: usize, o: &mut [f32]| o.copy_from_slice(&self.xs[rows[i] * d..][..d]);
                *loss = goal(rows, &mut |g| net.loss(rows.len(), g, fill))? * rows.len() as f64;
            }
            if net.params.iter().any(|p| !p.is_finite()) {
                break;
            }
            let last = epoch == self.epochs;
            if better(&now, &then, last) || (held.is_empty() && last) {
                then.copy_from_slice(&now);
                best.kept = epoch;
                best.params.clone_from(&net.params);
            }
        }
        if best.kept == 0 {
            return Err(StatError::InvalidParameter(
                "the network's training ran away; lower the learning rate",
            ));
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circle(n: usize, seed: u64) -> (Matrix, Vec<usize>) {
        let mut rng = Rng::seed_from_u64(seed);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let (a, b) = (rng.next_f64() * 4.0 - 2.0, rng.next_f64() * 4.0 - 2.0);
            x.extend([a, b]);
            y.push(usize::from(a * a + b * b < 1.0));
        }
        (Matrix::from_vec(n, 2, x).unwrap(), y)
    }

    #[test]
    fn learns_a_circle() {
        let (x, y) = circle(800, 1);
        let m = MlpClassifier::new()
            .hidden_layers(&[32, 32])
            .fit(&x, &y, &mut Rng::seed_from_u64(2))
            .unwrap();
        let (xt, yt) = circle(400, 3);
        let p = m.predict(&xt).unwrap();
        let right = p.iter().zip(&yt).filter(|(a, b)| a == b).count();
        assert!(right > 370, "{right} of 400");
        let pr = m.predict_proba(&xt).unwrap();
        for i in 0..xt.rows() {
            let r = pr.row(i);
            assert!((r.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            assert_eq!(usize::from(r[1] > r[0]), p[i]);
        }
    }

    #[test]
    fn learns_a_curve() {
        let mut rng = Rng::seed_from_u64(4);
        let n = 600;
        let xs: Vec<f64> = (0..n).map(|_| rng.next_f64() * 6.0 - 3.0).collect();
        let y: Vec<f64> = xs.iter().map(|v| 100.0 + 10.0 * v.sin()).collect();
        let x = Matrix::from_vec(n, 1, xs).unwrap();
        let m = MlpRegressor::new()
            .hidden_layers(&[64])
            .max_epochs(100)
            .fit(&x, &y, &mut rng)
            .unwrap();
        let p = m.predict(&x).unwrap();
        let rmse = (p
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / n as f64)
            .sqrt();
        assert!(rmse < 1.0, "rmse {rmse}");
    }

    #[test]
    fn keeps_its_best_epoch() {
        // Coin flips: nothing to learn, so the held-back loss soon rises.
        let mut rng = Rng::seed_from_u64(5);
        let x = Matrix::from_vec(300, 3, (0..900).map(|_| rng.next_f64()).collect()).unwrap();
        let y: Vec<usize> = (0..300)
            .map(|_| usize::from(rng.next_f64() < 0.5))
            .collect();
        let fit = |f: MlpClassifier| f.networks(3).fit(&x, &y, &mut rng.clone()).unwrap();
        let (epochs, kept) = fit(MlpClassifier::new().max_epochs(50)).epochs();
        assert_eq!((epochs, kept.len()), (50, 3));
        assert!(kept.iter().any(|&k| k < 25), "{kept:?}");
        let last = fit(MlpClassifier::new().max_epochs(3).validation_fraction(0.0));
        assert_eq!(last.epochs(), (3, vec![3; 3]));
    }

    #[test]
    fn learns_products_and_counts() {
        let mut rng = Rng::seed_from_u64(10);
        let n = 4000;
        let x: Vec<f64> = (0..n * 4).map(|_| rng.standard_normal()).collect();
        let x = Matrix::from_vec(n, 4, x).unwrap();
        let mean = |r: &[f64]| (0.5 * r[0] * r[1] + 1.0).exp();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                // Knuth's draw.
                let (stop, mut p, mut k) = ((-mean(x.row(i))).exp(), rng.next_f64(), 0.0);
                while p > stop {
                    p *= rng.next_f64();
                    k += 1.0;
                }
                k
            })
            .collect();
        let m = MlpRegressor::new().counts(true);
        let p = m.fit(&x, &y, &mut rng).unwrap().predict(&x).unwrap();
        let off = |f: &dyn Fn(usize) -> f64| {
            (0..n)
                .map(|i| (f(i) - mean(x.row(i)).ln()).powi(2))
                .sum::<f64>()
                / n as f64
        };
        let (net, flat) = (off(&|i| p[i].ln()), off(&|_| 1.0));
        assert!(net < 0.1 * flat, "{net}, and {flat} for the mean");
        assert!(m.fit(&x, &vec![0.0; n], &mut rng).is_err());
        assert!(m.fit(&x, &vec![-1.0; n], &mut rng).is_err());
    }

    #[test]
    fn many_rows_are_predicted_as_few_are() {
        let (x, y) = circle(20_000, 11);
        let m = MlpClassifier::new().networks(2).hidden_layers(&[8]);
        let m = m
            .max_epochs(1)
            .fit(&x, &y, &mut Rng::seed_from_u64(1))
            .unwrap();
        let all = m.predict_proba(&x).unwrap();
        for i in [0, 255, 256, 8191, 8192, 19_999] {
            let one = Matrix::from_vec(1, 2, x.row(i).to_vec()).unwrap();
            let one = m.predict_proba(&one).unwrap();
            for (a, b) in one.row(0).iter().zip(all.row(i)) {
                assert!((a - b).abs() < 1e-6);
            }
        }
        assert!(m
            .predict(&Matrix::zeros(0, 2))
            .map_or(true, |p| p.is_empty()));
    }

    #[test]
    fn same_seed_same_model() {
        let (x, y) = circle(200, 6);
        let fit = || {
            MlpClassifier::new()
                .hidden_layers(&[16])
                .max_epochs(5)
                .fit(&x, &y, &mut Rng::seed_from_u64(7))
                .unwrap()
                .predict_proba(&x)
                .unwrap()
        };
        assert_eq!(fit().as_slice(), fit().as_slice());
    }

    #[test]
    fn bad_input_is_an_error() {
        let (x, y) = circle(50, 8);
        let mut rng = Rng::seed_from_u64(9);
        assert!(MlpClassifier::new()
            .learning_rate(0.0)
            .fit(&x, &y, &mut rng)
            .is_err());
        assert!(MlpClassifier::new()
            .hidden_layers(&[0])
            .fit(&x, &y, &mut rng)
            .is_err());
        assert!(MlpClassifier::new()
            .validation_fraction(1.0)
            .fit(&x, &y, &mut rng)
            .is_err());
        assert!(MlpClassifier::new()
            .networks(0)
            .fit(&x, &y, &mut rng)
            .is_err());
        assert!(MlpClassifier::new()
            .learning_rate(1e30)
            .fit(&x, &y, &mut rng)
            .is_err());
        assert!(MlpClassifier::new().fit(&x, &y[1..], &mut rng).is_err());
        assert!(MlpClassifier::new()
            .fit(&x, &vec![0; 50], &mut rng)
            .is_err());
        let m = MlpClassifier::new()
            .max_epochs(1)
            .fit(&x, &y, &mut rng)
            .unwrap();
        assert!(m.predict(&Matrix::zeros(2, 3)).is_err());
        let mut out = vec![0; 3];
        assert!(m.predict_into(&x, &mut out).is_err());
        let mut nan = x.clone();
        nan.row_mut(0)[0] = f64::NAN;
        assert!(MlpRegressor::new()
            .fit(&nan, &vec![1.0; 50], &mut rng)
            .is_err());
    }
}

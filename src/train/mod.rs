//! Training a network over a dataset (mimir's `train`).
//!
//! A [`Trainer`] holds the loss and the options, and
//! [`fit`](Trainer::fit) runs the epochs: it can evaluate after each, save
//! and resume checkpoints, stop early, split batches that do not fit in
//! memory, scale the loss, and share batches between replicas. A step
//! allocates nothing once the buffers are there.
//!
//! ```
//! use ferrostat::data::{Synthetic, Stream};
//! use ferrostat::nn::{optim::Optimizer, Activation, Linear, Sequential};
//! use ferrostat::random::Rng;
//! use ferrostat::tensor::Tape;
//! use ferrostat::train::{self, Accuracy, Trainer};
//!
//! let mut rng = Rng::seed_from_u64(1);
//! let mut tape = Tape::new();
//! let mut net = Sequential::new()
//!     .add(Linear::new(&mut tape, 4, 16, &mut rng)?)
//!     .add(Activation::Relu)
//!     .add(Linear::new(&mut tape, 16, 2, &mut rng)?);
//! let mut data = Stream::new(Synthetic::new(4000, 4, 4, 1)).batch(50).shuffle(1).classes();
//! let mut test = Stream::new(Synthetic::new(1000, 4, 1, 1)).batch(100).classes();
//! let epochs = Trainer::new(train::cross_entropy)
//!     .epochs(3)
//!     .eval(&mut test)
//!     .metric(Accuracy::new())
//!     .fit(&mut net, &mut tape, &mut Optimizer::adam(0.01), &mut data)?;
//! assert_eq!(epochs.len(), 3);
//! assert!(epochs[2].get("accuracy") > Some(0.9));
//! # Ok::<(), ferrostat::StatError>(())
//! ```

mod checkpoint;
mod parallel;

pub use parallel::Replica;

use crate::data::{Batch, Dataset, Targets};
use crate::error::{Result, StatError};
use crate::nn::optim::Optimizer;
use crate::nn::{loss, LayerState, Module};
use crate::random::Rng;
use crate::tensor::{Tape, Tensor, Var};
use std::io::Write;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// What the scale of [`Trainer::dynamic_loss_scale`] begins with, and the
/// steps in a row that must go well before it doubles.
const FIRST_SCALE: f64 = 65_536.0;
const GROW_AFTER: u64 = 2000;

/// A summary of an epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct Epoch {
    /// Its number, from 1.
    pub epoch: usize,
    /// The mean of the losses of its batches, without skipped steps.
    pub loss: f64,
    /// The learning rate.
    pub lr: f64,
    /// The steps that the optimizer took since training began.
    pub steps: u64,
    /// How long it took, without evaluation.
    pub duration: Duration,
    /// What the evaluation gave: `val_loss` and each metric by its name.
    pub metrics: Vec<(String, f64)>,
}

impl Epoch {
    /// The value called `name`: `loss`, `val_loss` or a metric.
    pub fn get(&self, name: &str) -> Option<f64> {
        if name == "loss" {
            return Some(self.loss);
        }
        self.metrics.iter().find(|m| m.0 == name).map(|m| m.1)
    }
}

/// A summary of a step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    /// The number of the epoch, from 1.
    pub epoch: usize,
    /// The number of the batch in it, from 0.
    pub index: usize,
    /// The loss of the batch.
    pub loss: f64,
    /// Whether [`Trainer::dynamic_loss_scale`] left the step out because a
    /// gradient was not finite. The parameters did not change then.
    pub skipped: bool,
    /// The scale of the loss after the step, if it is scaled.
    pub loss_scale: Option<f64>,
}

/// Something measured over the batches of an evaluation.
pub trait Metric {
    /// The name in [`Epoch::metrics`]. A metric with `loss` in its name is
    /// better if lower, for [`Trainer::early_stopping`].
    fn name(&self) -> &str;
    /// Forgets the batches so far.
    fn reset(&mut self);
    /// Adds a batch.
    ///
    /// # Errors
    ///
    /// [`StatError`] if the output or the targets are not of the kind it
    /// measures.
    fn update(&mut self, output: &Tensor<f32>, targets: Targets<'_>) -> Result<()>;
    /// The value over all batches since the last reset.
    fn value(&self) -> f64;
}

/// The share of examples whose highest output, along dimension 1, is that
/// of their class.
#[derive(Debug, Clone, Default)]
pub struct Accuracy {
    hits: u64,
    all: u64,
}

impl Accuracy {
    /// A metric without examples.
    pub fn new() -> Self {
        Self::default()
    }
}

impl Metric for Accuracy {
    fn name(&self) -> &str {
        "accuracy"
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn update(&mut self, output: &Tensor<f32>, targets: Targets<'_>) -> Result<()> {
        let y = targets.classes()?;
        let &[n, k] = output.dims() else {
            return Err(StatError::InvalidParameter(
                "accuracy needs an output of a value per example and class",
            ));
        };
        if n != y.len() {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: y.len(),
            });
        }
        for (p, &y) in output.data().chunks_exact(k.max(1)).zip(y) {
            let mut best = 0;
            for (i, v) in p.iter().enumerate() {
                if *v > p[best] {
                    best = i;
                }
            }
            self.hits += u64::from(best == y);
        }
        self.all += n as u64;
        Ok(())
    }

    fn value(&self) -> f64 {
        self.hits as f64 / self.all.max(1) as f64
    }
}

/// The mean cross-entropy of logits `[n, classes]` and classes, as loss of a
/// [`Trainer`].
///
/// # Errors
///
/// As [`Tape::cross_entropy`], and if the targets are not classes.
pub fn cross_entropy(tape: &mut Tape<f32>, output: Var, targets: Targets<'_>) -> Result<Var> {
    tape.cross_entropy(output, targets.classes()?)
}

/// The mean squared error of an output and as many numbers, as loss of a
/// [`Trainer`].
///
/// # Errors
///
/// [`StatError::DimensionMismatch`] if there are not as many numbers.
pub fn mse(tape: &mut Tape<f32>, output: Var, targets: Targets<'_>) -> Result<Var> {
    // Targets [n] of an output [n, 1] must not be broadcast to [n, n].
    let shape = tape.value(output)?.shape();
    let y = tape.input_slice(shape.dims(), targets.values()?)?;
    loss::mse(tape, output, y)
}

/// A loss: a single value for the output of a network and the targets.
pub type LossFn<'a> = dyn Fn(&mut Tape<f32>, Var, Targets<'_>) -> Result<Var> + Sync + 'a;

type Loss<'a> = Box<LossFn<'a>>;
type Call<'a, E> = Box<dyn FnMut(&E) -> Result<ControlFlow<()>> + 'a>;

/// Trains networks: a loss and options, then [`fit`](Self::fit).
pub struct Trainer<'a> {
    loss: Loss<'a>,
    epochs: usize,
    eval: Option<&'a mut dyn Dataset>,
    metrics: Vec<Box<dyn Metric + 'a>>,
    dir: Option<PathBuf>,
    schedule: Option<Box<dyn Fn(usize) -> f64 + 'a>>,
    monitor: Option<(String, usize)>,
    micro: Option<usize>,
    budget: Option<usize>,
    scale: Option<f64>,
    dynamic: bool,
    precise: Option<usize>,
    on_step: Vec<Call<'a, Step>>,
    on_epoch: Vec<Call<'a, Epoch>>,
    replicas: Vec<Replica>,
}

impl std::fmt::Debug for Trainer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trainer")
            .field("epochs", &self.epochs)
            .field("checkpoint", &self.dir)
            .field("early_stopping", &self.monitor)
            .field("micro_batch", &self.micro)
            .field("memory_budget", &self.budget)
            .field("replicas", &self.replicas.len())
            .finish_non_exhaustive()
    }
}

/// Where training is.
#[derive(Debug, Clone, PartialEq)]
struct Progress {
    /// The epochs that are done.
    epochs: usize,
    /// The scale of the loss, and the steps in a row that went well.
    scale: Option<f64>,
    fine: u64,
    /// The best value of the one monitored, and the epochs since then.
    best: f64,
    since: usize,
}

/// What layers keep besides parameters.
#[derive(Debug, Clone, Default, PartialEq)]
struct States {
    /// How many channels each batch normalization has.
    norms: Vec<usize>,
    /// Their running means and variances.
    stats: Vec<f64>,
    rngs: Vec<([u64; 4], Option<f64>)>,
}

impl States {
    fn take(&mut self, net: &mut (impl Module<f32> + ?Sized)) {
        self.norms.clear();
        self.stats.clear();
        self.rngs.clear();
        net.states(&mut |s| match s {
            LayerState::BatchNorm(b) => {
                let (mean, var) = b.running();
                self.norms.push(mean.len());
                self.stats.extend_from_slice(mean);
                self.stats.extend_from_slice(var);
            }
            LayerState::Random(r) => self.rngs.push(r.state()),
        });
    }

    /// Gives a net like the one they were taken of these states, with every
    /// generator `jumps` times 2¹²⁸ numbers further.
    fn put(&self, net: &mut (impl Module<f32> + ?Sized), jumps: usize) {
        let (mut stats, mut rngs) = (&self.stats[..], self.rngs.iter());
        net.states(&mut |s| match s {
            LayerState::BatchNorm(b) => {
                let (mean, var) = b.running_mut();
                let (from, rest) = stats.split_at(stats.len().min(2 * mean.len()));
                stats = rest;
                let (m, v) = from.split_at(from.len() / 2);
                if m.len() == mean.len() {
                    mean.copy_from_slice(m);
                    var.copy_from_slice(v);
                }
            }
            LayerState::Random(r) => {
                let new = rngs.next().and_then(|&(s, n)| Rng::from_state(s, n));
                if let Some(mut new) = new {
                    (0..jumps).for_each(|_| new.jump());
                    *r = new;
                }
            }
        });
    }
}

/// Sets how much batch normalizations take of a batch.
fn set_momentum(net: &mut (impl Module<f32> + ?Sized), mut of: impl FnMut(usize) -> f64) {
    let mut i = 0;
    net.states(&mut |s| {
        if let LayerState::BatchNorm(b) = s {
            b.set_momentum(of(i));
            i += 1;
        }
    });
}

/// Runs `net` and the loss over a batch, then backward from the loss times
/// `seed`. Returns the loss.
fn backward(
    net: &mut (impl Module<f32> + ?Sized),
    tape: &mut Tape<f32>,
    loss: &Loss<'_>,
    batch: &Batch<'_>,
    seed: f32,
) -> Result<f32> {
    tape.reset();
    let x = tape.input_slice(batch.shape.dims(), batch.x)?;
    let out = net.forward(tape, x)?;
    let l = loss(tape, out, batch.y)?;
    let v = tape.value(l)?.item()?;
    tape.backward_with(l, &[seed])?;
    Ok(v)
}

/// Evaluates `net` over an epoch of `data`: the mean of the losses of its
/// batches as `val_loss`, if there is a loss, and every metric. It is in
/// training mode afterwards.
///
/// # Errors
///
/// The [`StatError`] of the data, the network, the loss or a metric.
pub fn evaluate<'a>(
    net: &mut (impl Module<f32> + ?Sized),
    tape: &mut Tape<f32>,
    data: &mut (impl Dataset + ?Sized),
    loss: Option<&LossFn<'a>>,
    metrics: &mut [Box<dyn Metric + 'a>],
) -> Result<Vec<(String, f64)>> {
    net.set_training(false);
    let r = measure(net, tape, data, loss, metrics);
    net.set_training(true);
    tape.reset();
    let mean = r?;
    let mut out = Vec::with_capacity(metrics.len() + 1);
    if loss.is_some() {
        out.push(("val_loss".into(), mean));
    }
    out.extend(metrics.iter().map(|m| (m.name().into(), m.value())));
    Ok(out)
}

fn measure<'a>(
    net: &mut (impl Module<f32> + ?Sized),
    tape: &mut Tape<f32>,
    data: &mut (impl Dataset + ?Sized),
    loss: Option<&LossFn<'a>>,
    metrics: &mut [Box<dyn Metric + 'a>],
) -> Result<f64> {
    metrics.iter_mut().for_each(|m| m.reset());
    let (mut sum, mut n) = (0.0, 0);
    data.start(0)?;
    while let Some(b) = data.next()? {
        tape.reset();
        let x = tape.input_slice(b.shape.dims(), b.x)?;
        let out = net.forward(tape, x)?;
        for m in &mut *metrics {
            m.update(tape.value(out)?, b.y)?;
        }
        if let Some(loss) = loss {
            let l = loss(tape, out, b.y)?;
            sum += f64::from(tape.value(l)?.item()?);
        }
        n += 1;
    }
    Ok(sum / f64::from(n.max(1)))
}

impl<'a> Trainer<'a> {
    /// Minimizes `loss`, which gives a single value for the output of the
    /// network and the targets, for 1 epoch.
    ///
    /// It must be a mean over the examples of a batch for
    /// [`micro_batch`](Self::micro_batch),
    /// [`memory_budget`](Self::memory_budget) and
    /// [`replicas`](Self::replicas).
    pub fn new(loss: impl Fn(&mut Tape<f32>, Var, Targets<'_>) -> Result<Var> + Sync + 'a) -> Self {
        Self {
            loss: Box::new(loss),
            epochs: 1,
            eval: None,
            metrics: Vec::new(),
            dir: None,
            schedule: None,
            monitor: None,
            micro: None,
            budget: None,
            scale: None,
            dynamic: false,
            precise: None,
            on_step: Vec::new(),
            on_epoch: Vec::new(),
            replicas: Vec::new(),
        }
    }

    /// Sets the number of epochs, with those of a checkpoint.
    #[must_use]
    pub fn epochs(mut self, n: usize) -> Self {
        self.epochs = n;
        self
    }

    /// Evaluates over `data` after every epoch.
    #[must_use]
    pub fn eval(mut self, data: &'a mut dyn Dataset) -> Self {
        self.eval = Some(data);
        self
    }

    /// Adds something to measure in evaluations.
    #[must_use]
    pub fn metric(mut self, metric: impl Metric + 'a) -> Self {
        self.metrics.push(Box::new(metric));
        self
    }

    /// Saves everything training needs in the file `checkpoint.fst` in
    /// `dir` after every epoch, and goes on from there if the file exists
    /// when [`fit`](Self::fit) starts. What comes is the same, to the last
    /// bit, as if training had not been interrupted. The file is replaced
    /// at once, so a crash leaves the old one or the new one.
    #[must_use]
    pub fn checkpoint(mut self, dir: impl Into<PathBuf>) -> Self {
        self.dir = Some(dir.into());
        self
    }

    /// Sets the learning rate at the start of every epoch to `f` of its
    /// number, from 0; see [`schedule`](crate::nn::optim::schedule).
    #[must_use]
    pub fn schedule(mut self, f: impl Fn(usize) -> f64 + 'a) -> Self {
        self.schedule = Some(Box::new(f));
        self
    }

    /// Stops once `monitor`, which is `loss`, `val_loss` or the name of a
    /// metric, was not better than before for `patience` epochs. Values
    /// with `loss` in their name are better if lower, others if higher.
    #[must_use]
    pub fn early_stopping(mut self, monitor: &str, patience: usize) -> Self {
        self.monitor = Some((monitor.into(), patience));
        self
    }

    /// Computes a batch in parts of up to `n` examples, one after another,
    /// for batches that do not fit in memory. The gradients add up to those
    /// of the whole batch, though batch normalization sees each part by
    /// itself.
    #[must_use]
    pub fn micro_batch(mut self, n: usize) -> Self {
        self.micro = Some(n);
        self
    }

    /// Limits the memory of the tape to `bytes` while training; see
    /// [`Tape::set_memory_budget`]. A batch that does not fit is computed
    /// again in parts of half the size, as in
    /// [`micro_batch`](Self::micro_batch), and so are those after it. If
    /// not even one example fits, or a batch of the evaluation does not,
    /// that is a [`StatError::MemoryBudget`].
    #[must_use]
    pub fn memory_budget(mut self, bytes: usize) -> Self {
        self.budget = Some(bytes);
        self
    }

    /// Multiplies the loss with `scale` for the backward pass, and divides
    /// the gradients by it in the optimizer, so that small ones do not
    /// underflow.
    #[must_use]
    pub fn loss_scale(mut self, scale: f64) -> Self {
        self.scale = Some(scale);
        self.dynamic = false;
        self
    }

    /// Scales the loss as [`loss_scale`](Self::loss_scale) with a scale
    /// that adapts: it begins at 65536, a step with a gradient that is not
    /// finite is left out and halves it, though not below 1, and 2000 steps
    /// in a row that go well double it.
    #[must_use]
    pub fn dynamic_loss_scale(mut self) -> Self {
        self.scale = Some(FIRST_SCALE);
        self.dynamic = true;
        self
    }

    /// Computes the running statistics of batch normalizations anew after
    /// every epoch, as plain averages over up to `batches` batches of the
    /// training data with the weights that the epoch ended with (Wu and
    /// Johnson, 2021). Those kept while training follow weights that change,
    /// and may be far off after few steps.
    #[must_use]
    pub fn precise_batch_norm(mut self, batches: usize) -> Self {
        self.precise = Some(batches);
        self
    }

    /// Calls `f` after every step. `Break` ends training, at once and
    /// without an error.
    #[must_use]
    pub fn on_step(mut self, f: impl FnMut(&Step) -> Result<ControlFlow<()>> + 'a) -> Self {
        self.on_step.push(Box::new(f));
        self
    }

    /// Calls `f` after every epoch. `Break` ends training without an error.
    #[must_use]
    pub fn on_epoch(mut self, f: impl FnMut(&Epoch) -> Result<ControlFlow<()>> + 'a) -> Self {
        self.on_epoch.push(Box::new(f));
        self
    }

    /// Writes a line to `w` after every epoch.
    #[must_use]
    pub fn progress(self, mut w: impl Write + 'a) -> Self {
        self.on_epoch(move |e| {
            write!(w, "epoch {}: loss {:.4}", e.epoch, e.loss)?;
            for (name, v) in &e.metrics {
                write!(w, ", {name} {v:.4}")?;
            }
            let ms = Duration::from_millis(e.duration.as_millis() as u64);
            writeln!(w, " (lr {:.2e}, {ms:?})", e.lr)?;
            w.flush()?;
            Ok(ControlFlow::Continue(()))
        })
    }

    /// Shares each batch between the network and these replicas of it,
    /// which run at the same time, each on a thread. The gradients add up
    /// to those of the whole batch, and the replicas take the new
    /// parameters before each step. Batch normalization sees each share by
    /// itself, and the network keeps the statistics of its own; dropout
    /// draws other numbers in each.
    ///
    /// The operations of a single network use all cores already, so this is
    /// faster only for small networks, whose operations are too short to be
    /// shared.
    #[must_use]
    pub fn replicas(mut self, replicas: impl IntoIterator<Item = Replica>) -> Self {
        self.replicas.extend(replicas);
        self
    }

    fn validate(&self) -> Result<()> {
        let bad = |s| Err(StatError::InvalidParameter(s));
        if self.micro == Some(0) || self.budget == Some(0) || self.precise == Some(0) {
            return bad("micro-batches, memory budgets and precise batch norm need at least 1");
        }
        if !self.replicas.is_empty() && (self.micro.is_some() || self.budget.is_some()) {
            return bad("replicas do not go with micro-batches or a memory budget");
        }
        if let Some((name, patience)) = &self.monitor {
            if *patience == 0 {
                return bad("the patience of early stopping must be at least 1");
            }
            let known = name == "loss"
                || self.eval.is_some()
                    && (name == "val_loss" || self.metrics.iter().any(|m| m.name() == name));
            if !known {
                return bad("early stopping monitors a value that is not reported");
            }
        }
        Ok(())
    }

    /// Trains `net`, whose parameters are on `tape`, on the batches of
    /// `data`. Returns the summaries of the epochs.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if options are wrong or the
    /// checkpoint is damaged or of another network, and the error of
    /// whatever fails, after which no gradients are left on the tape.
    pub fn fit<M>(
        &mut self,
        net: &mut M,
        tape: &mut Tape<f32>,
        opt: &mut Optimizer<f32>,
        data: &mut (impl Dataset + ?Sized),
    ) -> Result<Vec<Epoch>>
    where
        M: Module<f32> + Send + ?Sized,
    {
        self.validate()?;
        let was = (tape.memory_budget(), opt.grad_scale());
        if self.budget.is_some() {
            tape.set_memory_budget(self.budget);
        }
        tape.reset();
        tape.clear_grads();
        let r = self.run(net, tape, opt, data);
        tape.reset();
        tape.clear_grads();
        tape.set_memory_budget(was.0);
        opt.set_grad_scale(was.1);
        r
    }

    fn run<M: Module<f32> + Send + ?Sized>(
        &mut self,
        net: &mut M,
        tape: &mut Tape<f32>,
        opt: &mut Optimizer<f32>,
        data: &mut (impl Dataset + ?Sized),
    ) -> Result<Vec<Epoch>> {
        let mut at = Progress {
            epochs: 0,
            scale: self.scale,
            fine: 0,
            best: f64::NAN,
            since: 0,
        };
        let mut states = States::default();
        states.take(net);
        for r in &mut self.replicas {
            r.check(tape, &states)?;
        }
        if let Some(dir) = &self.dir {
            if let Some(saved) = checkpoint::load(dir, net, tape, opt, &mut states)? {
                // The options decide whether there is a scale.
                let scale = if self.dynamic { saved.scale } else { None };
                at = Progress {
                    scale: scale.or(self.scale),
                    ..saved
                };
            }
        }
        let mut epochs = Vec::new();
        let mut chunk = self.micro.unwrap_or(usize::MAX);
        let patience = self.monitor.as_ref().map_or(usize::MAX, |m| m.1);
        while at.epochs < self.epochs && at.since < patience {
            let epoch = self.epoch(net, tape, opt, data, &mut at, &mut chunk, &mut states)?;
            let ControlFlow::Continue(mut e) = epoch else {
                break;
            };
            if let Some(n) = self.precise {
                precise(net, tape, data, at.epochs + 1, n, chunk)?;
            }
            if let Some(eval) = &mut self.eval {
                e.metrics = evaluate(net, tape, *eval, Some(&*self.loss), &mut self.metrics)?;
            }
            at.epochs += 1;
            if let Some((name, _)) = &self.monitor {
                let v = e.get(name).unwrap_or(f64::NAN);
                let better = if name.contains("loss") {
                    v < at.best
                } else {
                    v > at.best
                };
                if at.best.is_nan() || better {
                    (at.best, at.since) = (v, 0);
                } else {
                    at.since += 1;
                }
            }
            if let Some(dir) = &self.dir {
                states.take(net);
                checkpoint::save(dir, tape, opt, &states, &at)?;
            }
            let mut stop = false;
            for f in &mut self.on_epoch {
                stop |= f(&e)?.is_break();
            }
            epochs.push(e);
            if stop {
                break;
            }
        }
        Ok(epochs)
    }

    /// Runs an epoch. `Break` if a callback ends training.
    #[allow(clippy::too_many_arguments)]
    fn epoch<M: Module<f32> + Send + ?Sized>(
        &mut self,
        net: &mut M,
        tape: &mut Tape<f32>,
        opt: &mut Optimizer<f32>,
        data: &mut (impl Dataset + ?Sized),
        at: &mut Progress,
        chunk: &mut usize,
        states: &mut States,
    ) -> Result<ControlFlow<(), Epoch>> {
        let began = Instant::now();
        net.set_training(true);
        if let Some(f) = &self.schedule {
            opt.set_lr(f(at.epochs));
        }
        data.start(at.epochs as u64)?;
        let (mut sum, mut steps, mut index) = (0.0, 0, 0);
        while let Some(batch) = data.next()? {
            let (loss, skipped) = self.step(net, tape, opt, &batch, at, chunk, states)?;
            if !skipped {
                sum += loss;
                steps += 1;
            }
            let step = Step {
                epoch: at.epochs + 1,
                index,
                loss,
                skipped,
                loss_scale: at.scale,
            };
            let mut stop = false;
            for f in &mut self.on_step {
                stop |= f(&step)?.is_break();
            }
            if stop {
                return Ok(ControlFlow::Break(()));
            }
            index += 1;
        }
        Ok(ControlFlow::Continue(Epoch {
            epoch: at.epochs + 1,
            loss: sum / f64::from(steps.max(1)),
            lr: opt.lr(),
            steps: opt.steps(),
            duration: began.elapsed(),
            metrics: Vec::new(),
        }))
    }

    /// Trains on a batch. Returns its loss, and whether the step was left
    /// out.
    #[allow(clippy::too_many_arguments)]
    fn step<M: Module<f32> + Send + ?Sized>(
        &mut self,
        net: &mut M,
        tape: &mut Tape<f32>,
        opt: &mut Optimizer<f32>,
        batch: &Batch<'_>,
        at: &mut Progress,
        chunk: &mut usize,
        states: &mut States,
    ) -> Result<(f64, bool)> {
        let scale = at.scale.unwrap_or(1.0);
        let loss = if self.replicas.is_empty() {
            if self.budget.is_some() {
                states.take(net);
            }
            let mut split = false;
            loop {
                match parts(net, tape, &self.loss, batch, *chunk, scale) {
                    Err(StatError::MemoryBudget) if self.budget.is_some() => {
                        // Start the batch over, as it was before.
                        tape.reset();
                        tape.clear_grads();
                        tape.trim();
                        states.put(net, 0);
                        let n = batch.len().min(*chunk);
                        if n <= 1 {
                            return Err(StatError::MemoryBudget);
                        }
                        *chunk = n.div_ceil(2);
                        split = true;
                    }
                    // Too few examples for a batch normalization, now that
                    // the batch was split.
                    Err(StatError::NotEnoughData { .. }) if split => {
                        return Err(StatError::MemoryBudget);
                    }
                    r => break r?,
                }
            }
        } else {
            states.take(net);
            parallel::shared(
                net,
                tape,
                &mut self.replicas,
                &self.loss,
                batch,
                scale,
                states,
            )?
        };
        tape.reset();
        if self.dynamic && !finite(tape) {
            tape.clear_grads();
            at.scale = Some((scale / 2.0).max(1.0));
            at.fine = 0;
            return Ok((loss, true));
        }
        opt.set_grad_scale(scale);
        opt.step(tape)?;
        tape.clear_grads();
        if self.dynamic {
            at.fine += 1;
            if at.fine == GROW_AFTER {
                at.scale = Some(scale * 2.0);
                at.fine = 0;
            }
        }
        Ok((loss, false))
    }
}

/// Whether every gradient is finite.
fn finite(tape: &Tape<f32>) -> bool {
    tape.params().filter_map(|p| tape.grad(p)).all(|g| {
        // Without a branch per value, several are compared at a time.
        g.chunks(1024)
            .all(|g| !g.iter().fold(false, |a, v| a | !v.is_finite()))
    })
}

/// Adds the gradients of a batch, computed in parts of up to `chunk`
/// examples. Returns its loss.
fn parts(
    net: &mut (impl Module<f32> + ?Sized),
    tape: &mut Tape<f32>,
    loss: &Loss<'_>,
    batch: &Batch<'_>,
    chunk: usize,
    scale: f64,
) -> Result<f64> {
    let n = batch.len();
    if n <= chunk {
        return backward(net, tape, loss, batch, scale as f32).map(f64::from);
    }
    let mut sum = 0.0;
    for from in (0..n).step_by(chunk) {
        let part = batch.rows(from..n.min(from + chunk))?;
        let share = part.len() as f32 / n as f32;
        let v = backward(net, tape, loss, &part, share * scale as f32)?;
        sum += f64::from(v * share);
    }
    Ok(sum)
}

/// Sets the running statistics of batch normalizations to those of up to
/// `most` batches.
fn precise(
    net: &mut (impl Module<f32> + ?Sized),
    tape: &mut Tape<f32>,
    data: &mut (impl Dataset + ?Sized),
    epoch: usize,
    most: usize,
    chunk: usize,
) -> Result<()> {
    let mut was = Vec::new();
    net.states(&mut |s| {
        if let LayerState::BatchNorm(b) = s {
            was.push(b.momentum());
        }
    });
    if was.is_empty() {
        return Ok(());
    }
    net.set_training(true);
    data.start(epoch as u64)?;
    let mut passes = 0;
    let mut run = || {
        for _ in 0..most {
            let Some(b) = data.next()? else { break };
            for from in (0..b.len()).step_by(chunk) {
                let part = b.rows(from..b.len().min(from.saturating_add(chunk)))?;
                // The k-th weighs 1/k, so they end as plain averages.
                passes += 1;
                set_momentum(net, |_| 1.0 / f64::from(passes));
                tape.reset();
                let x = tape.input_slice(part.shape.dims(), part.x)?;
                net.forward(tape, x)?;
            }
        }
        Ok(())
    };
    let r = run();
    set_momentum(net, |i| was.get(i).copied().unwrap_or(0.1));
    tape.reset();
    r
}

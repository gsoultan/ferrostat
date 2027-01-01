//! Multilayer perceptrons for tables: [`MlpClassifier`] and
//! [`MlpRegressor`]. Each is a few small networks whose answers are averaged,
//! trained side by side, one to a core.

use std::sync::{Arc, Mutex};

use super::dense::{offset, silu, Dense, Goal};
use super::knots::{Basis, Knots, Lined, SAMPLE};
use super::par;
use super::tree::{Group, Shared};
use super::{
    check_len, check_out, check_predict, check_train, classes_of, softmax_in_place, try_vec,
    Predict, PredictProba,
};
use crate::engine::Device;
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::saved::{self, Builder, Describe, Restore, Tables, DAMAGED, OTHER, V};
use crate::model::Model;
use crate::nn::optim::schedule;
use crate::random::Rng;
use crate::tensor::gemm::{gemm, Mat};
use crate::watch::Steps;
use looma::prelude::*;
use mim::Opcode;

mod forged;

/// Rows pushed through a network at once when predicting.
const CHUNK: usize = 256;

/// Chunks that are predicted at the same time, at most.
const LANES: usize = 32;

/// Tables of at most this many columns and fewer than so many rows get
/// fewer and wider networks.
const NARROW: usize = 3;
const MANY: usize = 50_000;

/// Settings shared by the classifier and the regressor.
#[derive(Debug, Clone, PartialEq)]
struct Config {
    hidden: Option<Vec<usize>>,
    networks: Option<usize>,
    learning_rate: f64,
    weight_decay: Option<f64>,
    batch_size: Option<usize>,
    epochs: Option<usize>,
    validation: Option<f64>,
    device: Device,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            hidden: None,
            networks: None,
            learning_rate: 0.012,
            weight_decay: None,
            batch_size: None,
            epochs: None,
            validation: None,
            device: Device::Cpu,
        }
    }
}

impl Config {
    fn check(&self) -> Result<()> {
        if self.hidden.as_ref().is_some_and(|h| h.contains(&0)) {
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
        if self.networks == Some(0) || self.batch_size == Some(0) || self.epochs == Some(0) {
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

    /// The hidden layers' widths and the number of networks for `n` rows of
    /// `d` columns.
    fn shape(&self, n: usize, d: usize) -> (Vec<usize>, usize) {
        // Of so few columns even few rows show every fold of a target, for
        // which small networks have too few units.
        let (width, networks) = if d <= NARROW && n < MANY {
            (64, 8)
        } else {
            (32, 12)
        };
        (
            self.hidden.clone().unwrap_or_else(|| vec![width; 4]),
            self.networks.unwrap_or(networks),
        )
    }

    /// Rows that each network holds back, of `n`.
    fn held(&self, n: usize) -> usize {
        match self.validation {
            Some(v) => (n as f64 * v).round() as usize,
            // Among many rows the two kinds of networks differ by less.
            None => (n / 10).min(10_000 + n / 50),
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
            /// by a SiLU (default four of 32, or of 64 for fewer than 50,000
            /// rows of 3 columns or fewer). Empty is a linear model.
            pub fn hidden_layers(mut self, widths: &[usize]) -> Self {
                self.config.hidden = Some(widths.to_vec());
                self
            }

            /// How many networks to train, whose answers are averaged (default
            /// 12, or 8 for fewer than 50,000 rows of 3 columns or fewer).
            /// Several small ones err less than a large one that takes as
            /// long. Of an odd number, one more is of the kind that bends its
            /// columns. Those that make the answers for the rows held back
            /// worse by more than chance, having got stuck in training, are
            /// left out.
            pub fn networks(mut self, n: usize) -> Self {
                self.config.networks = Some(n);
                self
            }

            /// The highest learning rate, reached after a tenth of the training
            /// (default 0.012).
            pub fn learning_rate(mut self, lr: f64) -> Self {
                self.config.learning_rate = lr;
                self
            }

            /// Decoupled weight decay. Unset, it is 0.28 for few rows and falls
            /// to 0.011 for a million: `0.28 / (1 + rows / 40000)`, or less
            /// with fewer than 20 columns. With a rare class the rows count
            /// for less, by the entropy of the classes, and the decay is
            /// larger.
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

            /// The share of the rows that all networks hold back, to choose the
            /// epoch that each keeps, which is the last unless an earlier one was
            /// better by more than chance, and how much each network's answers
            /// count. Unset, it is a tenth
            /// but at most 10,000 rows and a fiftieth. With 0 the last epoch is
            /// kept, and both kinds of networks count for as much.
            pub fn validation_fraction(mut self, f: f64) -> Self {
                self.config.validation = Some(f);
                self
            }

            /// Where the networks train (default [`Device::Cpu`]).
            ///
            /// A GPU takes every step with all networks at once. Theirs are as
            /// good as the processor's but not the same, for a GPU rounds
            /// differently. The table must fit in its memory. Networks without
            /// hidden layers and those of a group train on the processor as if
            /// no GPU was set, where all models answer. A GPU that the system
            /// does not have is an error.
            pub fn device(mut self, device: Device) -> Self {
                self.config.device = device;
                self
            }
        }
    };
}

/// A multilayer perceptron classifier (scikit-learn's `MLPClassifier`;
/// the network PyTorch or Keras users build for a table).
///
/// It is a few small [`networks`](Self::networks) of two kinds whose
/// probabilities are averaged. In one kind the first layer takes each column
/// along a line of up to 16 pieces that hold as many of the training rows each,
/// so that a network finds steps and bends in a column as easily as a tree
/// does, and values far out matter little. The other has the numbers
/// themselves, and is better where a column's say is smooth. How much each kind
/// counts for is found on the rows held back. Columns need no scaling, and a
/// number beyond all that were trained on counts as the farthest of them. Each network trains on all but
/// [`validation_fraction`](Self::validation_fraction) of the rows with
/// softmax cross-entropy, its weights moved by Muon, and what bends the lines
/// and its last layer by AdamW, at a rate that rises and then falls to nothing
/// over [`max_epochs`](Self::max_epochs). The last epoch is kept, unless an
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
    n_classes: Option<usize>,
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
    /// The defaults: 12 networks of four hidden layers of 32, or 8 of four of
    /// 64 for fewer than 50,000 rows of 3 columns or fewer.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

    /// Trains on the rows of `x` with labels `y` in `0..k`.
    ///
    /// # Errors
    ///
    /// Empty or non-finite input, mismatched lengths, fewer than two
    /// classes, invalid settings, a learning rate at which training runs
    /// away, or no memory for the networks.
    pub fn fit(&self, x: &Matrix, y: &[usize], rng: &mut Rng) -> Result<FittedMlpClassifier> {
        self.train(x, y, rng, Shared(None))
    }

    /// Trains one model together with the other members of `group`, each on
    /// its own share of the rows, and gives all of them the same model.
    ///
    /// The networks go around the group, so that each learns from every
    /// member's rows while all members are busy, and only networks travel:
    /// a few hundred kilobytes each, once for every member and epoch. The
    /// group should have no more members than there are
    /// [`networks`](Self::networks), and best divides them. Shares should
    /// be drawn at random, as a network sees one after another.
    ///
    /// Settings that are not set follow the rows of all members. The model
    /// is not the one that [`fit`](Self::fit) gives from all rows, but as
    /// good, and the same whatever the threads of each member.
    ///
    /// # Errors
    ///
    /// Those of [`fit`](Self::fit) and of the group. A member that fails
    /// alone leaves the others to the group's own limit on waiting.
    pub fn fit_shared(
        &self,
        x: &Matrix,
        y: &[usize],
        group: &dyn Group,
        rng: &mut Rng,
    ) -> Result<FittedMlpClassifier> {
        self.train(x, y, rng, Shared(Some(group)))
    }

    fn train(
        &self,
        x: &Matrix,
        y: &[usize],
        rng: &mut Rng,
        shared: Shared<'_>,
    ) -> Result<FittedMlpClassifier> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        let k = if shared.on() {
            let most = y.iter().copied().max().unwrap_or(0);
            classes_of(&[shared.max(most)?], self.n_classes)?
        } else {
            classes_of(y, self.n_classes)?
        };
        let nets = train(&self.config, x, Target::Classes(y), k, rng, shared)?;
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
        self.train(x, y, rng, Shared(None))
    }

    /// Trains one model together with the other members of `group`, each on
    /// its own share of the rows: see
    /// [`MlpClassifier::fit_shared`].
    ///
    /// # Errors
    ///
    /// Those of [`fit`](Self::fit) and of the group.
    pub fn fit_shared(
        &self,
        x: &Matrix,
        y: &[f64],
        group: &dyn Group,
        rng: &mut Rng,
    ) -> Result<FittedMlpRegressor> {
        self.train(x, y, rng, Shared(Some(group)))
    }

    fn train(
        &self,
        x: &Matrix,
        y: &[f64],
        rng: &mut Rng,
        shared: Shared<'_>,
    ) -> Result<FittedMlpRegressor> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        super::check_finite(y)?;
        let mut sums = [par::sum(y, |v| v), y.len() as f64];
        shared.sum(&mut sums)?;
        let n = sums[1];
        let mean = sums[0] / n;
        let (shift, scale) = if self.counts {
            if !(mean > 0.0) || y.iter().any(|&v| v < 0.0) {
                return Err(StatError::InvalidParameter(
                    "counts must be >= 0, and not all 0",
                ));
            }
            (0.0, mean)
        } else {
            let mut square = [par::sum(y, |v| (v - mean) * (v - mean))];
            shared.sum(&mut square)?;
            let sd = (square[0] / n).sqrt();
            (mean, if sd > 0.0 { sd } else { 1.0 })
        };
        let mut z = try_vec(y.len(), 0.0f32)?;
        par::rows(&mut z, 1, 4, |from, z| {
            for (z, v) in z.iter_mut().zip(&y[from..]) {
                *z = ((v - shift) / scale) as f32;
            }
        });
        let target = if self.counts {
            Target::Counts(&z)
        } else {
            Target::Values(&z)
        };
        Ok(FittedMlpRegressor {
            nets: train(&self.config, x, target, 1, rng, shared)?,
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
            /// of those that answer kept (counted from 1).
            pub fn epochs(&self) -> (usize, Vec<usize>) {
                let kept = self.nets.each.iter().map(|n| n.kept).collect();
                (self.nets.epochs, kept)
            }
        }
    };
}

fitted!(FittedMlpClassifier);
fitted!(FittedMlpRegressor);

impl Describe for FittedMlpClassifier {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let y = self.nets.describe(b, self.k, "softmax")?;
        let axis = mim::graph::AttrBuf {
            key: "axis".to_owned(),
            value: mim::graph::AttrValueBuf::Int(2),
        };
        let p = b.call("softmax", &[y], &self.nets.answers()?, vec![axis])?;
        let p = self.nets.mean(b, p)?;
        b.shares(p)
    }
}

impl Restore for FittedMlpClassifier {
    fn restore(model: &Model) -> Result<Self> {
        let (nets, t) = Nets::restore(model)?;
        let k = t.size("Classes")?;
        if k < 2 || t.text("Link") != "softmax" || nets.widths.last() != Some(&k) {
            return Err(OTHER);
        }
        Ok(Self { nets, k })
    }
}

impl Describe for FittedMlpRegressor {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let link = if self.counts { "exp" } else { "identity" };
        let mut y = self.nets.describe(b, 0, link)?;
        if self.counts {
            y = b.call("exp", &[y], &self.nets.answers()?, Vec::new())?;
        }
        let y = self.nets.mean(b, y)?;
        let scale = b.floats("OutputScale", &[1, 1], [self.scale])?;
        let shift = b.floats("OutputShift", &[1, 1], [self.shift])?;
        let y = b.two(Opcode::MUL, y, scale)?;
        let y = b.two(Opcode::ADD, y, shift)?;
        b.output("output", y)
    }
}

impl Restore for FittedMlpRegressor {
    fn restore(model: &Model) -> Result<Self> {
        let (nets, t) = Nets::restore(model)?;
        let counts = match t.text("Link") {
            "exp" => true,
            "identity" => false,
            _ => return Err(OTHER),
        };
        if nets.widths.last() != Some(&1) {
            return Err(OTHER);
        }
        let one = |name| t.floats(name, 1)?.first().copied().ok_or(DAMAGED);
        Ok(Self {
            nets,
            counts,
            shift: one("OutputShift")?,
            scale: one("OutputScale")?,
        })
    }
}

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
#[derive(Debug, Default)]
struct Net {
    /// By layer the weights, `[in, out]`, then the biases. With knots, the
    /// first layer's weights are how far its outputs rise along each piece.
    params: Vec<f32>,
    /// With knots, what the first layer computes with.
    table: Lined,
    /// Whether the first layer's outputs rise evenly along each column.
    even: bool,
    kept: usize,
    /// What its answers count for, next to those of the others.
    share: f32,
}

/// How a row enters the networks.
#[derive(Debug)]
enum Entry {
    /// Between the columns' knots.
    Knots(Arc<Knots>),
    /// Each column less its mean and by one over its standard deviation, as
    /// files from before there were knots have it.
    Scaled(Vec<f64>, Vec<f64>),
}

impl Entry {
    /// The first layer's rows of weights for `d` columns.
    fn rows(&self, d: usize) -> usize {
        match self {
            Self::Knots(k) => k.pieces(),
            Self::Scaled(..) => d,
        }
    }

    /// Writes how the rows `x` enter.
    fn fill(&self, x: &[f64], out: &mut [f32]) {
        match self {
            Self::Knots(k) => k.place(x, out),
            Self::Scaled(shift, scale) => {
                let d = shift.len();
                for (row, out) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
                    for (((o, v), m), s) in out.iter_mut().zip(row).zip(shift).zip(scale) {
                        *o = ((v - m) * s) as f32;
                    }
                }
            }
        }
    }
}

/// Trained networks of one shape.
#[derive(Debug)]
struct Nets {
    entry: Entry,
    /// The columns, then by layer the outputs.
    widths: Vec<usize>,
    each: Vec<Net>,
    epochs: usize,
    /// What [`LANES`] chunks compute with, to predict without allocating.
    lanes: Mutex<Vec<Lane>>,
}

#[derive(Debug)]
struct Lane {
    /// The rows as they enter, how far along the columns they are, and two
    /// layers' values.
    values: [Lined; 4],
    sums: Vec<f64>,
    /// One row's outputs.
    row: Vec<f64>,
    done: Result<()>,
}

fn lanes(widths: &[usize]) -> Result<Vec<Lane>> {
    let widest = widths.iter().copied().max().unwrap_or(1);
    let out = widths.last().copied().unwrap_or(1);
    (0..LANES)
        .map(|_| {
            let room = || Lined::new(CHUNK * widest);
            Ok(Lane {
                values: [room()?, room()?, room()?, room()?],
                sums: try_vec(CHUNK * out, 0.0)?,
                row: try_vec(out, 0.0)?,
                done: Ok(()),
            })
        })
        .collect()
}

/// Files: the weights of all networks are side by side, `[networks, in,
/// out]` for each layer, and so are their answers in the graph.
impl Nets {
    /// The shape of the networks' answers: by network, then by row.
    fn answers(&self) -> Result<[i64; 3]> {
        let k = self.widths.last().copied().unwrap_or(1);
        Ok([saved::int(self.each.len())?, saved::ROWS, saved::int(k)?])
    }

    /// What each network's last layer says.
    fn describe(&self, b: &mut Builder, classes: usize, link: &str) -> Result<V> {
        b.own();
        let list = |v: &[usize]| {
            let v: Vec<String> = v.iter().map(ToString::to_string).collect();
            v.join(",")
        };
        let kept: Vec<usize> = self.each.iter().map(|n| n.kept).collect();
        b.shape(format!(
            r#"{{"Widths":[{}],"Networks":{},"Even":{},"Classes":{classes},"Link":"{link}","Epochs":{},"Kept":[{}]}}"#,
            list(&self.widths),
            self.each.len(),
            self.each.iter().filter(|n| n.even).count(),
            self.epochs,
            list(&kept),
        ));
        let (d, n) = (self.inputs(), self.each.len());
        let x = b.input(d)?;
        let first = self.entry.rows(d);
        let x = match &self.entry {
            Entry::Knots(knots) => {
                // How far along each piece a row is.
                let mids = b.floats("InputMiddle", &[1, d], knots.mids())?;
                let column = knots
                    .parts()
                    .map(|p| i32::try_from(p.0).unwrap_or(i32::MAX));
                let column = b.ints("InputColumn", &[first], column)?;
                let from = b.floats("InputFrom", &[1, first], knots.parts().map(|p| p.1))?;
                let by = b.floats("InputBy", &[1, first], knots.parts().map(|p| p.2))?;
                let x = b.less(x, mids)?;
                let x = b.along(x, column, 1)?;
                let x = b.less(x, from)?;
                let x = b.two(Opcode::MUL, x, by)?;
                let (zero, one) = (b.number(0.0, 2)?, b.number(1.0, 2)?);
                let x = b.two(Opcode::MAX, x, zero)?;
                let over = b.two(Opcode::CMPLT, one, x)?;
                b.choose(over, one, x)?
            }
            Entry::Scaled(shift, scale) => {
                let shift = b.floats("InputShift", &[1, d], shift.iter().copied())?;
                let scale = b.floats("InputScale", &[1, d], scale.iter().copied())?;
                let x = b.less(x, shift)?;
                b.two(Opcode::MUL, x, scale)?
            }
        };
        let mut x = b.reshape(x, &[1, saved::ROWS, saved::int(first)?])?;
        let mut at = 0;
        for (l, w) in self.widths.windows(2).enumerate() {
            let &[inp, out] = w else { continue };
            let inp = if l == 0 { first } else { inp };
            let part = |from: usize, len: usize| {
                let all = self.each.iter();
                all.flat_map(move |n| n.params.iter().skip(from).take(len))
                    .map(|&v| f64::from(v))
            };
            let weights = part(at, inp * out);
            let weights = b.floats(&format!("Layers.{l}.Weight"), &[n, inp, out], weights)?;
            let bias = part(at + inp * out, out);
            let bias = b.floats(&format!("Layers.{l}.Bias"), &[n, 1, out], bias)?;
            at += (inp + 1) * out;
            let shape = [saved::int(n)?, saved::ROWS, saved::int(out)?];
            x = b.call("matmul", &[x, weights], &shape, Vec::new())?;
            x = b.two(Opcode::ADD, x, bias)?;
            if l + 2 < self.widths.len() {
                x = b.call("silu", &[x], &shape, Vec::new())?;
            }
        }
        Ok(x)
    }

    /// The mean over the networks of `[networks, rows, outputs]`.
    fn mean(&self, b: &mut Builder, y: V) -> Result<V> {
        let [_, rows, k] = self.answers()?;
        let shares = self.each.iter().map(|n| f64::from(n.share));
        let shares = b.floats("Shares", &[self.each.len(), 1, 1], shares)?;
        let y = b.two(Opcode::MUL, y, shares)?;
        let sum = b.reduce(y, false, 0)?;
        b.reshape(sum, &[rows, k])
    }

    fn restore(model: &Model) -> Result<(Self, Tables<'_>)> {
        let t = Tables::of(model, "Layers.0.Weight")?;
        let n = t.size("Networks")?;
        let widths = t.sizes("Widths")?;
        let kept = t.sizes("Kept")?;
        if n == 0 || kept.len() != n || widths.len() < 2 || widths.contains(&0) {
            return Err(DAMAGED);
        }
        let d = widths.first().copied().unwrap_or(0);
        let entry = if let Some(pieces) = t.len("InputColumn") {
            let mids = t.floats("InputMiddle", d)?;
            let column = t.ints("InputColumn", pieces)?;
            let (from, by) = (t.floats("InputFrom", pieces)?, t.floats("InputBy", pieces)?);
            let knots = Knots::read(&mids, &column, &from, &by).ok_or(DAMAGED)?;
            Entry::Knots(Arc::new(knots))
        } else {
            Entry::Scaled(t.floats("InputShift", d)?, t.floats("InputScale", d)?)
        };
        // Files from before there were shares have none.
        let shares = match t.len("Shares") {
            Some(_) => t.floats("Shares", n)?,
            None => vec![1.0 / n as f64; n],
        };
        if !shares.iter().all(|&s| s > 0.0) {
            return Err(DAMAGED);
        }
        // The last of them. Files from before there were any say nothing.
        let even = t.number("Even").unwrap_or(0.0);
        let mut each = Vec::with_capacity(n);
        for (j, (&kept, share)) in kept.iter().zip(shares).enumerate() {
            each.push(Net {
                params: Vec::new(),
                table: Lined::default(),
                even: (n - j) as f64 <= even,
                kept,
                share: share as f32,
            });
        }
        for (l, w) in widths.windows(2).enumerate() {
            let &[inp, out] = w else { continue };
            let inp = if l == 0 { entry.rows(d) } else { inp };
            let one = inp.checked_mul(out).ok_or(DAMAGED)?;
            for (name, one) in [("Weight", one), ("Bias", out)] {
                let len = one.checked_mul(n).ok_or(DAMAGED)?;
                let v = t.floats(&format!("Layers.{l}.{name}"), len)?;
                for (net, v) in each.iter_mut().zip(v.chunks_exact(one)) {
                    net.params.extend(v.iter().map(|&v| v as f32));
                }
            }
        }
        if let (Entry::Knots(knots), Some(&out)) = (&entry, widths.get(1)) {
            for net in &mut each {
                net.lay(knots, out)?;
            }
        }
        let nets = Self {
            entry,
            lanes: Mutex::new(lanes(&widths)?),
            widths,
            each,
            epochs: t.size("Epochs")?,
        };
        Ok((nets, t))
    }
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
        let d = self.inputs();
        let x = &x.as_slice()[from * d..(from + m) * d];
        self.push(&self.each, |o| self.entry.fill(x, o), m, lane, last)
    }

    /// Writes the means over the networks `each`, by their shares, for `m`
    /// rows, which `fill` gives as they enter, to `lane.sums`.
    fn push(
        &self,
        each: &[Net],
        fill: impl Fn(&mut [f32]),
        m: usize,
        lane: &mut Lane,
        last: impl Fn(&mut [f64]),
    ) -> Result<()> {
        let [rows, along, a, b] = &mut lane.values;
        let d = self.inputs();
        let (rows, along) = (&mut rows[..m * d], &mut along[..m * d]);
        fill(rows);
        if let (Entry::Knots(knots), true) = (&self.entry, each.iter().any(|n| n.even)) {
            along.copy_from_slice(rows);
            knots.along(along);
        }
        let k = *self.widths.last().unwrap_or(&1);
        let sums = &mut lane.sums[..m * k];
        sums.fill(0.0);
        let all: f64 = each.iter().map(|n| f64::from(n.share)).sum();
        for net in each {
            let share = f64::from(net.share) / all;
            let mut at = 0;
            for (l, w) in self.widths.windows(2).enumerate() {
                let (inp, out) = (if l == 0 { self.entry.rows(d) } else { w[0] }, w[1]);
                let (w, bias) = net.params[at..at + (inp + 1) * out].split_at(inp * out);
                at += (inp + 1) * out;
                let y = &mut b[..m * out];
                let times = |x: &[f32], w: &[f32], inp: usize, y: &mut [f32]| {
                    let (x, w) = (Mat::rows(x, inp), Mat::rows(w, out));
                    gemm(x, w, y, out, [m, inp, out], false, true)
                };
                match &self.entry {
                    _ if l > 0 => times(&a[..m * inp], w, inp, y)?,
                    Entry::Knots(_) if net.even => times(along, &net.table, d, y)?,
                    Entry::Knots(knots) => knots.forward(rows, &net.table, out, y)?,
                    Entry::Scaled(..) => times(rows, w, d, y)?,
                }
                offset(y, bias);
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

impl Nets {
    /// Leaves out networks that make the answers worse on the rows that all
    /// of them held back, by more than chance: such as got stuck in training.
    /// Then gives the first `bent`, those with bends, and the others what they
    /// are to count for by these rows, which are those of `task`, and the
    /// group's. `said` is what a device says that they say of them, if it does.
    fn weigh(&mut self, task: &Task<'_>, said: Option<&[f32]>, shared: Shared<'_>) -> Result<()> {
        let bent = task.bent;
        let told = self.told(task, said)?;
        let rows = &task.order[..task.held];
        let loss = |i: usize, v: f64| task.off(rows[i], v);
        // What each kind says of each row, by the networks kept.
        let (mut keep, mut means) = (Vec::new(), [Vec::new(), Vec::new()]);
        let (first, rest) = told.split_at(bent.min(told.len()));
        let mut many = [0.0f64; 2];
        for ((told, mean), many) in [first, rest].into_iter().zip(&mut means).zip(&mut many) {
            *mean = try_vec(rows.len(), 0.0f64)?;
            let kept = helpful(told, loss, shared)?;
            for (told, _) in told.iter().zip(&kept).filter(|(_, kept)| **kept) {
                mean.iter_mut()
                    .zip(told)
                    .for_each(|(m, &t)| *m += f64::from(t));
                *many += 1.0;
            }
            mean.iter_mut().for_each(|m| *m /= *many);
            keep.extend(kept);
        }
        let share = if rest.is_empty() {
            1.0
        } else {
            task.mix(rows, &means, shared)?
        };
        let [a, b] = [share / many[0], (1.0 - share) / many[1]].map(|s| s as f32);
        for (j, (net, keep)) in self.each.iter_mut().zip(keep).enumerate() {
            net.share = match (keep, j < bent) {
                (false, _) => 0.0,
                (true, first) => {
                    if first {
                        a
                    } else {
                        b
                    }
                }
            };
        }
        self.each.retain(|n| n.share > 0.0);
        Ok(())
    }

    /// What each network says of each row held back: its value, or how likely
    /// it finds the class that the row is of. Of those kept as they were at the
    /// end, `said` may have it.
    fn told(&mut self, task: &Task<'_>, said: Option<&[f32]>) -> Result<Vec<Vec<f32>>> {
        let rows = &task.order[..task.held];
        let k = *self.widths.last().unwrap_or(&1);
        let mut told = try_vec(self.each.len(), Vec::new())?;
        for (j, t) in told.iter_mut().enumerate() {
            *t = try_vec(rows.len(), 0.0f32)?;
            if let Some(said) = said.and_then(|s| s.get(j * rows.len()..)) {
                t.iter_mut().zip(said).for_each(|(t, &s)| *t = s);
            }
        }
        let mut lanes = std::mem::take(&mut self.lanes)
            .into_inner()
            .map_err(|_| StatError::InvalidParameter("a prediction panicked"))?;
        for (each, told) in self.each.chunks(LANES).zip(told.chunks_mut(LANES)) {
            each.par_iter()
                .zip(told.par_iter_mut())
                .zip(lanes.par_iter_mut())
                .for_each(|((net, told), lane)| {
                    if said.is_some() && net.kept == task.epochs {
                        return;
                    }
                    for (rows, told) in rows.chunks(CHUNK).zip(told.chunks_mut(CHUNK)) {
                        let fill = |o: &mut [f32]| task.enter(rows, o);
                        let last = |v: &mut [f64]| match task.target {
                            Target::Classes(_) => softmax_in_place(v),
                            Target::Counts(_) => v.iter_mut().for_each(|v| *v = v.exp()),
                            Target::Values(_) => {}
                        };
                        let one = std::slice::from_ref(net);
                        lane.done = self.push(one, fill, rows.len(), lane, last);
                        if lane.done.is_err() {
                            return;
                        }
                        for ((t, s), &r) in told.iter_mut().zip(lane.sums.chunks_exact(k)).zip(rows)
                        {
                            *t = match task.target {
                                Target::Classes(y) => s[y[r as usize]] as f32,
                                _ => s[0] as f32,
                            };
                        }
                    }
                });
            for lane in &mut lanes {
                std::mem::replace(&mut lane.done, Ok(()))?;
            }
        }
        self.lanes = Mutex::new(lanes);
        Ok(told)
    }
}

/// The parts into which the way from the answers of one kind of networks to
/// those of the other is cut.
const MIXES: usize = 16;

/// Networks that count for less than this are not worth the time they take.
const LITTLE: f64 = 0.05;

/// The share of the first of two answers that is best, for the `losses` of `n`
/// rows at every share in [`MIXES`]ths: the mean of all shares by how likely
/// each makes the rows. So of few rows both count for much, and many say it.
fn likely(losses: &[f64], n: f64, classes: bool) -> f64 {
    let least = losses.iter().copied().fold(f64::INFINITY, f64::min);
    let (mut sum, mut all) = (0.0, 0.0);
    for (i, &loss) in losses.iter().enumerate() {
        // The loss of classes is how unlikely they are. Of other losses only
        // how they compare counts, as nothing says what they should be.
        let off = if classes || least <= 0.0 {
            loss - least
        } else {
            0.5 * n * (loss / least).ln()
        };
        if off.is_finite() {
            let chance = (-off).exp();
            sum += chance * i as f64;
            all += chance;
        }
    }
    let share = if all > 0.0 {
        sum / all / MIXES as f64
    } else {
        0.5
    };
    if share < LITTLE {
        0.0
    } else if share > 1.0 - LITTLE {
        1.0
    } else {
        share
    }
}

/// Which networks to answer with, for what each `told` of each row and the
/// loss of an answer for a row. The worst alone go first, as many as make the
/// mean answers of the rest better by more than chance.
fn helpful(
    told: &[Vec<f32>],
    loss: impl Fn(usize, f64) -> f64,
    shared: Shared<'_>,
) -> Result<Vec<bool>> {
    let mut own = try_vec(told.len(), 0.0)?;
    for (o, told) in own.iter_mut().zip(told) {
        *o = (told.iter().enumerate())
            .map(|(i, &t)| loss(i, f64::from(t)))
            .sum();
    }
    shared.sum(&mut own)?;
    let mut order: Vec<usize> = (0..told.len()).collect();
    order.sort_by(|&a, &b| own[a].total_cmp(&own[b]));
    let rows = told.first().map_or(0, Vec::len);
    let mut sums = try_vec(rows, 0.0f64)?;
    for told in told {
        for (s, &t) in sums.iter_mut().zip(told) {
            *s += f64::from(t);
        }
    }
    // Each row's loss with those kept so far.
    let mut kept = try_vec(rows, 0.0f64)?;
    let mut many = told.len();
    for left in (1..=told.len()).rev() {
        if let Some(&worst) = order.get(left) {
            for (s, &t) in sums.iter_mut().zip(&told[worst]) {
                *s -= f64::from(t);
            }
        }
        // How much better the mean of those left is, and its square.
        let mut better = [0.0, 0.0, rows as f64];
        for (i, (s, kept)) in sums.iter().zip(&kept).enumerate() {
            let by = kept - loss(i, *s / left as f64);
            better[0] += by;
            better[1] += by * by;
        }
        shared.sum(&mut better)?;
        let [sum, squares, n] = better;
        let spread = (squares - sum * sum / n).max(0.0).sqrt();
        if left == told.len() || sum > spread {
            many = left;
            for (i, (s, kept)) in sums.iter().zip(&mut kept).enumerate() {
                *kept = loss(i, *s / left as f64);
            }
        }
    }
    let mut keep = try_vec(told.len(), false)?;
    for &j in order.iter().take(many) {
        keep[j] = true;
    }
    Ok(keep)
}

/// How many rows of evenly spread classes would tell as much as the `total`
/// rows of all members do: a rare class makes most rows say little.
fn telling(target: Target<'_>, total: usize, k: usize, shared: Shared<'_>) -> Result<f64> {
    let Target::Classes(y) = target else {
        return Ok(total as f64);
    };
    let mut counts = try_vec(k, 0.0)?;
    for &c in y {
        if let Some(n) = counts.get_mut(c) {
            *n += 1.0;
        }
    }
    shared.sum(&mut counts)?;
    let entropy: f64 = (counts.iter().filter(|&&n| n > 0.0))
        .map(|&n| n * (total as f64 / n).ln())
        .sum();
    let share = entropy / total as f64 / (k as f64).ln();
    Ok(total as f64 * share.powf(0.7))
}

/// Trains the networks, of `out` outputs.
fn train(
    c: &Config,
    x: &Matrix,
    target: Target<'_>,
    out: usize,
    rng: &mut Rng,
    shared: Shared<'_>,
) -> Result<Nets> {
    c.check()?;
    c.device.check()?;
    let (n, d) = (x.rows(), x.cols());
    // The rows of all members.
    let total = shared.rows(n)?;
    let bases = if shared.on() {
        Basis::new(&shared.sample(x, &try_vec(n, 0.0)?, SAMPLE)?.0)
    } else {
        Basis::new(x)
    };
    let knots = Arc::clone(bases[0].knots());
    let (hidden, networks) = c.shape(total, d);
    // A device is given the rows as it takes them.
    let away = !shared.on() && c.device != Device::Cpu && !hidden.is_empty();
    let mut xs = try_vec(if away { 0 } else { n * d }, 0.0f32)?;
    par::rows(&mut xs, d, 8 * d, |from, block| {
        knots.place(&x.as_slice()[from * d..], block);
    });

    let mut widths = vec![d];
    widths.extend_from_slice(&hidden);
    widths.push(out);
    let held = c.held(total);
    let held = if held < total { held } else { 0 };
    let (batch, epochs) = c.plan(total - held);
    // The networks' streams, so that they can train side by side, and that
    // of the rows held back; member 0's for all.
    let mut seeds: Vec<u64> = (0..=networks).map(|_| rng.next_u64()).collect();
    if shared.on() {
        let mut halves: Vec<i32> = (seeds.iter())
            .flat_map(|s| [(s >> 32) as i32, *s as i32])
            .map(|h| if shared.rank() == 0 { h } else { 0 })
            .collect();
        shared.sum_whole(&mut halves)?;
        for (s, h) in seeds.iter_mut().zip(halves.as_chunks::<2>().0) {
            *s = (u64::from(h[0] as u32) << 32) | u64::from(h[1] as u32);
        }
    }
    let mut order = try_vec(n, 0u32)?;
    let last = u32::try_from(n).map_err(|_| StatError::InvalidParameter("too many rows"))?;
    order.iter_mut().zip(0..last).for_each(|(o, i)| *o = i);
    // This member's share of those held back.
    let own = (held as u128 * n as u128 / total.max(1) as u128) as usize;
    if let Some(seed) = seeds.pop() {
        // Chance chooses them. The others get orders of each network's own.
        let mut rng = Rng::seed_from_u64(seed ^ stream(shared.rank()));
        for i in 0..own {
            if let Some(j) = rng.index(n - i) {
                order.swap(i, i + j);
            }
        }
    }
    let steps = Steps::new(networks.saturating_mul(epochs));
    let task = Task {
        steps: &steps,
        order: &order,
        x,
        xs: &xs,
        target,
        bases: &bases,
        bent: networks - networks / 2,
        widths: &widths,
        held: own,
        batch,
        epochs,
        rate: c.learning_rate,
        decay: match c.weight_decay {
            Some(v) => v,
            None => {
                let few = 0.12 + 0.008 * d.min(20) as f64;
                few / (1.0 + telling(target, total, out, shared)? / 40_000.0)
            }
        },
    };
    let mut said = None;
    let mut each = if shared.on() {
        task.around(seeds, held, total, shared)?
    } else if away {
        let (each, last) = task.afar(c.device, &seeds)?;
        said = last;
        each
    } else {
        seeds
            .par_iter()
            .enumerate()
            .map(|(j, &seed)| task.network(j, &mut Rng::seed_from_u64(seed)))
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<Vec<_>>>()?
    };
    for (j, net) in each.iter_mut().enumerate() {
        net.settle(task.basis(j), widths[1])?;
        net.share = 1.0 / networks as f32;
    }
    let lanes = lanes(&widths)?;
    let mut nets = Nets {
        entry: Entry::Knots(knots),
        widths: widths.clone(),
        each,
        epochs,
        lanes: Mutex::new(lanes),
    };
    if held > 0 && networks > 1 {
        nets.weigh(&task, said.as_deref(), shared)?;
    }
    Ok(nets)
}

/// What makes a stream of random numbers member `rank`'s own.
fn stream(rank: usize) -> u64 {
    (rank as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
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
    /// The epochs of all networks.
    steps: &'a Steps,
    /// The rows, those held back first.
    order: &'a [u32],
    /// The table, and how its rows enter unless only a device takes them.
    x: &'a Matrix,
    xs: &'a [f32],
    target: Target<'a>,
    /// How rows enter networks with bends, and those without.
    bases: &'a [Arc<Basis>; 2],
    /// The networks with bends, which come first.
    bent: usize,
    widths: &'a [usize],
    held: usize,
    batch: usize,
    epochs: usize,
    rate: f64,
    decay: f64,
}

/// A batch's targets.
struct Batch {
    values: Vec<f32>,
    classes: Vec<usize>,
}

/// A network at a member of a group, with the rows it learns from there.
struct Guest {
    net: Dense,
    rng: Rng,
    /// First those held back.
    order: Vec<u32>,
    batch: Batch,
    /// The loss on each part of all members' rows held back, now and in the
    /// epoch kept.
    now: Vec<f64>,
    then: Vec<f64>,
    best: Net,
    done: Result<()>,
}

/// The part of the training after which the learning rate is at its highest.
const WARM: f64 = 0.1;

/// The error of weights that are no numbers.
const AWAY: StatError =
    StatError::InvalidParameter("the network's training ran away; lower the learning rate");

impl Task<'_> {
    /// Writes how some `rows` enter.
    fn enter(&self, rows: &[u32], to: &mut [f32]) {
        let d = self.widths[0];
        if self.xs.is_empty() {
            return self.bases[0].knots().pick(self.x, rows, to);
        }
        for (to, &r) in to.chunks_exact_mut(d).zip(rows) {
            to.copy_from_slice(&self.xs[r as usize * d..][..d]);
        }
    }

    /// How rows enter network `j`.
    fn basis(&self, j: usize) -> &Arc<Basis> {
        let [bent, straight] = self.bases;
        if j < self.bent {
            bent
        } else {
            straight
        }
    }

    /// Which share of the answers for the `rows` held back the first of the
    /// `means` of two kinds of networks should have.
    fn mix(&self, rows: &[u32], means: &[Vec<f64>; 2], shared: Shared<'_>) -> Result<f64> {
        let [a, b] = means;
        let mut sums = [0.0; MIXES + 2];
        sums[MIXES + 1] = rows.len() as f64;
        for ((&row, a), b) in rows.iter().zip(a).zip(b) {
            // Counts are the only ones whose loss may be under 0, by this.
            let under = match self.target {
                Target::Counts(y) => self.off(row, f64::from(y[row as usize])),
                _ => 0.0,
            };
            for (i, sum) in sums.iter_mut().take(MIXES + 1).enumerate() {
                let share = i as f64 / MIXES as f64;
                *sum += self.off(row, share * a + (1.0 - share) * b) - under;
            }
        }
        shared.sum(&mut sums)?;
        let [losses @ .., n] = &sums;
        Ok(likely(
            losses,
            *n,
            matches!(self.target, Target::Classes(_)),
        ))
    }

    /// The loss of `v` for `row`: a value, a count, or how likely its class
    /// was to be.
    fn off(&self, row: u32, v: f64) -> f64 {
        let log = |v: f64| v.max(1e-30).ln();
        match self.target {
            Target::Classes(_) => -log(v),
            Target::Counts(y) => v - f64::from(y[row as usize]) * log(v),
            Target::Values(y) => (v - f64::from(y[row as usize])).powi(2),
        }
    }

    fn batch(&self) -> Result<Batch> {
        Ok(Batch {
            values: try_vec(self.batch, 0.0f32)?,
            classes: try_vec(self.batch, 0usize)?,
        })
    }

    /// The targets of `rows`.
    fn goal<'b>(&self, rows: &[u32], to: &'b mut Batch) -> Goal<'b> {
        let y = match self.target {
            Target::Classes(y) => {
                for (c, &r) in to.classes.iter_mut().zip(rows) {
                    *c = y[r as usize];
                }
                return Goal::Classes(&to.classes);
            }
            Target::Values(y) | Target::Counts(y) => y,
        };
        for (v, &r) in to.values.iter_mut().zip(rows) {
            *v = y[r as usize];
        }
        match self.target {
            Target::Counts(_) => Goal::Counts(&to.values),
            _ => Goal::Squares(&to.values),
        }
    }

    /// Trains `net` on `rows`, batch by batch, from step `at` of `steps`. The
    /// members of a group stop together, those `alone` at any batch.
    fn learn(
        &self,
        net: &mut Dense,
        rows: &[u32],
        batch: &mut Batch,
        [at, steps]: [usize; 2],
        alone: bool,
    ) -> Result<()> {
        let d = self.widths[0];
        for (k, rows) in rows.chunks(self.batch).enumerate() {
            let fill =
                |i: usize, o: &mut [f32]| o.copy_from_slice(&self.xs[rows[i] as usize * d..][..d]);
            net.grads(rows.len(), self.goal(rows, batch), fill)?;
            let rate = schedule::one_cycle(self.rate, steps, WARM, at + k);
            net.step(rows.len(), rate, self.decay)?;
            if alone {
                self.steps.check()?;
            }
        }
        Ok(())
    }

    /// Writes the loss on each `part` of the rows `held` back.
    fn test(
        &self,
        net: &mut Dense,
        held: &[u32],
        part: usize,
        batch: &mut Batch,
        to: &mut [f64],
    ) -> Result<()> {
        let d = self.widths[0];
        for (loss, rows) in to.iter_mut().zip(held.chunks(part)) {
            let fill =
                |i: usize, o: &mut [f32]| o.copy_from_slice(&self.xs[rows[i] as usize * d..][..d]);
            let mean = net.loss(rows.len(), self.goal(rows, batch), fill)?;
            *loss = mean * rows.len() as f64;
        }
        Ok(())
    }

    /// Of `held` rows held back, those in each of about ten parts.
    fn part(&self, held: usize) -> usize {
        held.div_ceil(10).clamp(1, self.batch)
    }

    /// The rows in a new list.
    fn own_order(&self) -> Result<Vec<u32>> {
        let mut order = try_vec(self.order.len(), 0)?;
        order.copy_from_slice(self.order);
        Ok(order)
    }

    /// Trains network `j`.
    fn network(&self, j: usize, rng: &mut Rng) -> Result<Net> {
        let mut order = self.own_order()?;
        let (held, fit) = order.split_at_mut(self.held);
        let mut net = Dense::new(self.basis(j), &self.widths[1..], self.batch, rng)?;
        let mut batch = self.batch()?;
        let each = fit.len().div_ceil(self.batch);
        let mut best = Net::default();
        // The loss on each part of the rows held back, now and in the epoch
        // kept.
        let part = self.part(self.held);
        let mut now = try_vec(self.held.div_ceil(part), 0.0f64)?;
        let mut then = try_vec(now.len(), f64::INFINITY)?;
        for epoch in 1..=self.epochs {
            rng.shuffle(fit);
            let at = (epoch - 1) * each;
            self.learn(&mut net, fit, &mut batch, [at, self.epochs * each], true)?;
            self.test(&mut net, held, part, &mut batch, &mut now)?;
            if !best.keep(&net.params, epoch, self.epochs, &now, &mut then) {
                break;
            }
            self.steps.add(1)?;
        }
        if best.kept == 0 {
            return Err(AWAY);
        }
        Ok(best)
    }

    /// Trains the networks at the members of a group, which have `total`
    /// rows together, of which `all` are held back. After every pass over a member's rows a network moves
    /// on to the next member.
    fn around(
        &self,
        seeds: Vec<u64>,
        all: usize,
        total: usize,
        shared: Shared<'_>,
    ) -> Result<Vec<Net>> {
        let n = self.xs.len() / self.widths[0];
        let (rank, size) = (shared.rank(), shared.size());
        // What each member has: its rows, and of them those held back, the
        // parts of these, and the steps that the others take.
        let mut rows = try_vec(size, 0.0)?;
        if let Some(r) = rows.get_mut(rank) {
            *r = n as f64;
        }
        shared.sum(&mut rows)?;
        let held = |n: usize| (all as u128 * n as u128 / total.max(1) as u128) as usize;
        let rows: Vec<usize> = rows.iter().map(|r| r.round() as usize).collect();
        let parts: Vec<usize> = (rows.iter())
            .map(|&n| held(n).div_ceil(self.part(held(n))))
            .collect();
        let steps: Vec<usize> = (rows.iter())
            .map(|&n| (n - held(n)).div_ceil(self.batch))
            .collect();
        let each: usize = steps.iter().sum();
        let (own, part) = (held(n), self.part(held(n)));
        let first: usize = parts.iter().take(rank).sum();
        let tests: usize = parts.iter().sum();

        let mut guests = Vec::new();
        for (j, seed) in seeds.into_iter().enumerate() {
            // The weights alike at all members, the order each its own.
            let mut same = Rng::seed_from_u64(seed);
            let net = Dense::new(self.basis(j), &self.widths[1..], self.batch, &mut same)?;
            let rng = Rng::seed_from_u64(seed ^ stream(rank));
            guests.push(Guest {
                net,
                rng,
                order: self.own_order()?,
                batch: self.batch()?,
                now: try_vec(tests, 0.0)?,
                then: try_vec(tests, f64::INFINITY)?,
                best: Net::default(),
                done: Ok(()),
            });
        }
        let len = guests.iter().map(|g| g.net.len()).max().unwrap_or(1);
        let mut moving = try_vec(guests.len() * len, 0i32)?;
        let mut losses = try_vec(guests.len() * tests, 0.0)?;
        for epoch in 1..=self.epochs {
            for turn in 0..size {
                self.steps.agree(shared)?;
                guests
                    .par_iter_mut()
                    .zip(moving.par_chunks_mut(len))
                    .enumerate()
                    .for_each(|(j, (g, moving))| {
                        moving.fill(0);
                        if (j + turn) % size != rank {
                            return;
                        }
                        // Where it has been in this epoch.
                        let before: usize = (0..turn).map(|t| steps[(j + t) % size]).sum();
                        let fit = &mut g.order[own..];
                        g.rng.shuffle(fit);
                        let at = (epoch - 1) * each + before;
                        let at = [at, self.epochs * each];
                        g.done = self.learn(&mut g.net, fit, &mut g.batch, at, false);
                        g.net.save(moving);
                    });
                for g in &mut guests {
                    std::mem::replace(&mut g.done, Ok(()))?;
                }
                shared.sum_whole(&mut moving)?;
                for (j, (g, moving)) in guests.iter_mut().zip(moving.chunks_exact(len)).enumerate()
                {
                    let done: usize = (0..=turn).map(|t| steps[(j + t) % size]).sum();
                    g.net.load(moving, (epoch - 1) * each + done);
                }
            }
            if tests > 0 {
                losses.fill(0.0);
                guests
                    .par_iter_mut()
                    .zip(losses.par_chunks_mut(tests))
                    .for_each(|(g, losses)| {
                        let to = &mut losses[first..first + parts[rank]];
                        let held = &g.order[..own];
                        g.done = self.test(&mut g.net, held, part, &mut g.batch, to);
                    });
                shared.sum(&mut losses)?;
            }
            let mut on = true;
            for (j, g) in guests.iter_mut().enumerate() {
                std::mem::replace(&mut g.done, Ok(()))?;
                g.now.copy_from_slice(&losses[j * tests..(j + 1) * tests]);
                on &= (g.best).keep(&g.net.params, epoch, self.epochs, &g.now, &mut g.then);
            }
            if !on {
                break;
            }
            self.steps.tell(epoch * guests.len());
        }
        if guests.iter().any(|g| g.best.kept == 0) {
            return Err(AWAY);
        }
        Ok(guests.into_iter().map(|g| g.best).collect())
    }
}

impl Net {
    /// Puts how far the first layer's `out` outputs rise along each piece in
    /// the place of the weights of the columns' lines and pieces.
    fn settle(&mut self, basis: &Basis, out: usize) -> Result<()> {
        let (w, rest) = self.params.split_at(basis.weights() * out);
        let mut first = try_vec(out, 0.0)?;
        let mut params = basis.rises(w, out, &mut first)?;
        let bias = params.len()..params.len() + out;
        params.extend_from_slice(rest);
        (params[bias].iter_mut().zip(&first)).for_each(|(b, f)| *b += f);
        self.params = params;
        // What is read from a file has no more than the rises, and says the same.
        self.even = basis.even();
        self.lay(basis.knots(), out)
    }

    /// Works out what the first layer, of `out` outputs, computes with.
    fn lay(&mut self, knots: &Knots, out: usize) -> Result<()> {
        let rises = &self.params[..knots.pieces() * out];
        self.table = if self.even {
            knots.even(rises, out)?
        } else {
            knots.risen(rises, out)?
        };
        Ok(())
    }

    /// Keeps the weights `params`, whose losses are `now`, after epoch `epoch` of `epochs`
    /// if it is better than the one kept, whose losses were `then`. Returns
    /// whether there is a point in going on.
    fn keep(
        &mut self,
        params: &[f32],
        epoch: usize,
        epochs: usize,
        now: &[f64],
        then: &mut [f64],
    ) -> bool {
        if params.iter().any(|p| !p.is_finite()) {
            return false;
        }
        let last = epoch == epochs;
        if better(now, then, last) || (now.is_empty() && last) {
            then.copy_from_slice(now);
            self.kept = epoch;
            self.params.clear();
            self.params.extend_from_slice(params);
        }
        true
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
    fn stuck_networks_are_left_out() {
        // Three that are off by chance, and one that says nothing.
        let mut rng = Rng::seed_from_u64(4);
        let y: Vec<f64> = (0..2000).map(|_| rng.standard_normal()).collect();
        let mut near = || -> Vec<f32> {
            (y.iter())
                .map(|y| (y + 0.3 * rng.standard_normal()) as f32)
                .collect()
        };
        let told = [near(), vec![0.0; y.len()], near(), near()];
        let loss = |i: usize, v: f64| (v - y[i]).powi(2);
        let keep = helpful(&told, loss, Shared(None)).unwrap();
        assert_eq!(keep, [true, false, true, true]);
        // Of networks that are all as good, none goes.
        let told = [near(), near(), near()];
        assert_eq!(helpful(&told, loss, Shared(None)).unwrap(), [true; 3]);
        assert_eq!(helpful(&told[..1], loss, Shared(None)).unwrap(), [true]);
    }

    #[test]
    fn the_better_kind_counts_for_more() {
        // What is right plus errors of the two kinds, of so much each.
        let share = |n: usize, off: [f64; 2], classes: bool| {
            let mut rng = Rng::seed_from_u64(7);
            let mut losses = [0.0; MIXES + 1];
            for _ in 0..n {
                let y = rng.standard_normal();
                let [a, b] = off.map(|off| off * rng.standard_normal());
                for (i, l) in losses.iter_mut().enumerate() {
                    let w = i as f64 / MIXES as f64;
                    *l += (y - w * a - (1.0 - w) * b).powi(2);
                }
            }
            likely(&losses, n as f64, classes)
        };
        for classes in [false, true] {
            // As good: half of each. Errors four times and once the square: a
            // fifth of the first.
            assert!((share(20_000, [0.5, 0.5], classes) - 0.5).abs() < 0.05);
            assert!((share(20_000, [1.0, 0.5], classes) - 0.2).abs() < 0.05);
            // One of no use is left out, once there are rows to say so.
            assert_eq!(share(20_000, [3.0, 0.0], classes), 0.0);
            assert_eq!(share(20_000, [0.0, 3.0], classes), 1.0);
            assert!((share(4, [0.5, 0.4], classes) - 0.5).abs() < 0.3);
        }
        assert_eq!(likely(&[f64::NAN; MIXES + 1], 9.0, true), 0.5);
        assert_eq!(likely(&[0.0; MIXES + 1], 9.0, false), 0.5);
        assert_eq!(likely(&[0.0; MIXES + 1], 0.0, true), 0.5);
    }

    #[test]
    fn learns_steps_and_slopes() {
        let mut rng = Rng::seed_from_u64(8);
        let n = 4000;
        let x: Vec<f64> = (0..n * 4).map(|_| rng.next_f64()).collect();
        let x = Matrix::from_vec(n, 4, x).unwrap();
        // A saw of 5 teeth in one column, a product of two others.
        let y = |r: &[f64]| (5.0 * r[0]).fract() + 4.0 * r[1] * r[2];
        let y: Vec<f64> = (0..n).map(|i| y(x.row(i))).collect();
        let m = MlpRegressor::new().fit(&x, &y, &mut rng).unwrap();
        let p = m.predict(&x).unwrap();
        let off = p.iter().zip(&y).map(|(p, y)| (p - y).powi(2)).sum::<f64>();
        let off = off / n as f64;
        assert!(off < 0.01, "{off}");
        let all: f32 = m.nets.each.iter().map(|n| n.share).sum();
        assert!((all - 1.0).abs() < 1e-6 && m.nets.each.iter().all(|n| n.share > 0.0));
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
    fn few_columns_get_wider_networks() {
        let c = Config::default();
        assert_eq!(c.shape(2_000, 3), (vec![64; 4], 8));
        assert_eq!(c.shape(2_000, 4), (vec![32; 4], 12));
        assert_eq!(c.shape(50_000, 2), (vec![32; 4], 12));
        let own = Config {
            hidden: Some(vec![5]),
            networks: Some(2),
            ..c
        };
        assert_eq!(own.shape(2_000, 3), (vec![5], 2));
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
        let (epochs, kept) = fit(MlpClassifier::new().max_epochs(50).weight_decay(0.0)).epochs();
        assert!(epochs == 50 && (1..=3).contains(&kept.len()));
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
        assert!(m.predict(&nan).is_err());
        assert!(MlpRegressor::new()
            .fit(&nan, &vec![1.0; 50], &mut rng)
            .is_err());
    }
}

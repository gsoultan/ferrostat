//! Multilayer perceptrons for tables: [`MlpClassifier`] and
//! [`MlpRegressor`], trained with AdamW on the [`tensor`](crate::tensor)
//! tape, stopped early on rows held back from training, with the best
//! epoch kept.

use std::sync::Mutex;

use super::{
    check_len, check_out, check_predict, check_train, count_classes, softmax_in_place, try_vec,
    Predict, PredictProba,
};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::nn::optim::{schedule, Optimizer};
use crate::nn::{loss, Activation, Linear, Module, Sequential};
use crate::random::Rng;
use crate::tensor::gemm::{gemm, Mat};
use crate::tensor::{Tape, Tensor, Var};

/// Rows pushed through the network at once when predicting.
const CHUNK: usize = 256;

/// Settings shared by the classifier and the regressor.
#[derive(Debug, Clone, PartialEq)]
struct Config {
    hidden: Vec<usize>,
    learning_rate: f64,
    weight_decay: f64,
    batch_size: Option<usize>,
    max_epochs: usize,
    patience: usize,
    plateau: usize,
    validation: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            hidden: vec![256, 256],
            learning_rate: 5e-3,
            weight_decay: 0.01,
            batch_size: None,
            max_epochs: 40,
            patience: 8,
            plateau: 3,
            validation: 0.1,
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
        if !(self.weight_decay >= 0.0 && self.weight_decay.is_finite()) {
            return Err(StatError::InvalidParameter("weight_decay must be >= 0"));
        }
        if self.batch_size == Some(0)
            || self.max_epochs == 0
            || self.patience == 0
            || self.plateau == 0
        {
            return Err(StatError::InvalidParameter(
                "batch_size, max_epochs, patience and plateau must be >= 1",
            ));
        }
        if !(0.0..0.9).contains(&self.validation) {
            return Err(StatError::InvalidParameter(
                "validation_fraction must be in [0, 0.9)",
            ));
        }
        Ok(())
    }

    /// The batch size: as set, or 32 doubled while an epoch keeps at least
    /// a thousand steps, up to 512 (a step costs about the same for 32
    /// rows as for a few hundred).
    fn batch(&self, rows: usize) -> usize {
        self.batch_size.unwrap_or_else(|| {
            let mut b = 32;
            while b < 512 && b * 2 * 1000 <= rows {
                b *= 2;
            }
            b
        })
    }
}

macro_rules! setters {
    ($t:ty) => {
        impl $t {
            /// The widths of the hidden layers, each followed by a ReLU
            /// (default `[256, 256]`). Empty is a linear model.
            pub fn hidden_layers(mut self, widths: &[usize]) -> Self {
                self.config.hidden = widths.to_vec();
                self
            }

            /// AdamW's starting learning rate (default 0.005).
            pub fn learning_rate(mut self, lr: f64) -> Self {
                self.config.learning_rate = lr;
                self
            }

            /// AdamW's decoupled weight decay (default 0.01).
            pub fn weight_decay(mut self, wd: f64) -> Self {
                self.config.weight_decay = wd;
                self
            }

            /// Rows per step. Unset, it is 32, doubled while an epoch keeps
            /// at least a thousand steps, up to 512.
            pub fn batch_size(mut self, n: usize) -> Self {
                self.config.batch_size = Some(n);
                self
            }

            /// The most epochs it trains (default 40).
            pub fn max_epochs(mut self, n: usize) -> Self {
                self.config.max_epochs = n;
                self
            }

            /// Epochs without a lower loss on the held-back rows before it
            /// stops (default 8).
            pub fn patience(mut self, n: usize) -> Self {
                self.config.patience = n;
                self
            }

            /// Epochs without a lower held-back loss before the learning
            /// rate halves (default 3).
            pub fn plateau(mut self, n: usize) -> Self {
                self.config.plateau = n;
                self
            }

            /// The share of the training rows held back to choose the
            /// epoch kept and when to stop (default 0.1). With 0 it trains
            /// `max_epochs` and keeps the last.
            pub fn validation_fraction(mut self, f: f64) -> Self {
                self.config.validation = f;
                self
            }
        }
    };
}

/// A multilayer perceptron classifier (scikit-learn's `MLPClassifier`;
/// the network PyTorch or Keras users build for a table).
///
/// Inputs are standardized with the training rows' means and standard
/// deviations. It trains with AdamW and softmax cross-entropy on all but
/// [`validation_fraction`](Self::validation_fraction) of the rows, for at
/// most [`max_epochs`](Self::max_epochs). The learning rate follows a
/// cosine over `max_epochs` and halves each time the held-back rows go
/// [`plateau`](Self::plateau) epochs without a lower loss; after
/// [`patience`](Self::patience) such epochs it stops, and the epoch with
/// the lowest held-back loss is the model returned. Reaching `max_epochs`
/// is not an error.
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
/// let m = MlpClassifier::new().hidden_layers(&[32]).max_epochs(60)
///     .fit(&x, &y, &mut rng).unwrap();
/// let p = m.predict(&x).unwrap();
/// let right = p.iter().zip(&y).filter(|(a, b)| a == b).count();
/// assert!(right > 360);
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MlpClassifier {
    config: Config,
}

/// A multilayer perceptron regressor (scikit-learn's `MLPRegressor`):
/// [`MlpClassifier`]'s network and training with one output and mean
/// squared error on the standardized target.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MlpRegressor {
    config: Config,
}

setters!(MlpClassifier);
setters!(MlpRegressor);

impl MlpClassifier {
    /// The defaults: two hidden layers of 256, AdamW at 0.005 with weight
    /// decay 0.01, up to 40 epochs, 10% of the rows held back.
    pub fn new() -> Self {
        Self::default()
    }

    /// Trains on the rows of `x` with labels `y` in `0..k`.
    ///
    /// # Errors
    ///
    /// Empty or non-finite input, mismatched lengths, fewer than two
    /// classes, invalid settings, or no memory for the network.
    pub fn fit(&self, x: &Matrix, y: &[usize], rng: &mut Rng) -> Result<FittedMlpClassifier> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        let k = count_classes(y)?;
        let net = train(&self.config, x, Target::Classes(y), k, rng)?;
        Ok(FittedMlpClassifier { net, k })
    }
}

impl MlpRegressor {
    /// The same defaults as [`MlpClassifier::new`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Trains on the rows of `x` with targets `y`.
    ///
    /// # Errors
    ///
    /// Empty or non-finite input, mismatched lengths, invalid settings, or
    /// no memory for the network.
    pub fn fit(&self, x: &Matrix, y: &[f64], rng: &mut Rng) -> Result<FittedMlpRegressor> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        super::check_finite(y)?;
        let n = y.len() as f64;
        let mean = y.iter().sum::<f64>() / n;
        let sd = (y.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
        let sd = if sd > 0.0 { sd } else { 1.0 };
        let z: Vec<f32> = y.iter().map(|v| ((v - mean) / sd) as f32).collect();
        let net = train(&self.config, x, Target::Values(&z), 1, rng)?;
        Ok(FittedMlpRegressor { net, mean, sd })
    }
}

/// A trained [`MlpClassifier`].
#[derive(Debug)]
pub struct FittedMlpClassifier {
    net: Net,
    k: usize,
}

/// A trained [`MlpRegressor`].
#[derive(Debug)]
pub struct FittedMlpRegressor {
    net: Net,
    mean: f64,
    sd: f64,
}

impl FittedMlpClassifier {
    /// How many epochs it trained, and the one kept (counted from 1).
    pub fn epochs(&self) -> (usize, usize) {
        (self.net.epochs, self.net.kept)
    }
}

impl FittedMlpRegressor {
    /// How many epochs it trained, and the one kept (counted from 1).
    pub fn epochs(&self) -> (usize, usize) {
        (self.net.epochs, self.net.kept)
    }
}

impl PredictProba for FittedMlpClassifier {
    fn n_classes(&self) -> usize {
        self.k
    }

    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.net.inputs())?;
        check_out(out, x.rows(), self.k)?;
        self.net.forward(x, |i, logits| {
            let row = out.row_mut(i);
            for (o, &l) in row.iter_mut().zip(logits) {
                *o = f64::from(l);
            }
            softmax_in_place(row);
        })
    }
}

impl Predict for FittedMlpClassifier {
    type Output = usize;

    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_predict(x, self.net.inputs())?;
        check_len(x.rows(), out.len())?;
        self.net.forward(x, |i, logits| {
            let mut best = 0;
            for (j, &l) in logits.iter().enumerate() {
                if l > logits[best] {
                    best = j;
                }
            }
            out[i] = best;
        })
    }
}

impl Predict for FittedMlpRegressor {
    type Output = f64;

    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.net.inputs())?;
        check_len(x.rows(), out.len())?;
        let (mean, sd) = (self.mean, self.sd);
        self.net
            .forward(x, |i, v| out[i] = f64::from(v[0]) * sd + mean)
    }
}

enum Target<'a> {
    Classes(&'a [usize]),
    Values(&'a [f32]),
}

/// A trained network: dense layers on standardized inputs.
#[derive(Debug)]
struct Net {
    /// Per input column: mean and 1 / standard deviation.
    shift: Vec<f64>,
    scale: Vec<f64>,
    /// `(weight [in × out], bias [out])` per layer.
    layers: Vec<(Vec<f32>, Vec<f32>)>,
    widths: Vec<usize>,
    /// Two `CHUNK × widest` buffers for predicting without allocating.
    scratch: Mutex<Vec<f32>>,
    epochs: usize,
    kept: usize,
}

impl Net {
    fn inputs(&self) -> usize {
        self.widths[0]
    }

    /// Calls `each(row, outputs)` for every row of `x`.
    fn forward(&self, x: &Matrix, mut each: impl FnMut(usize, &[f32])) -> Result<()> {
        let mut guard = self
            .scratch
            .lock()
            .map_err(|_| StatError::InvalidParameter("a prediction panicked"))?;
        let widest = self.widths.iter().copied().max().unwrap_or(1);
        let (mut a, mut b) = guard.split_at_mut(CHUNK * widest);
        let d = self.inputs();
        for start in (0..x.rows()).step_by(CHUNK) {
            let m = CHUNK.min(x.rows() - start);
            for r in 0..m {
                let src = x.row(start + r);
                for (j, o) in a[r * d..(r + 1) * d].iter_mut().enumerate() {
                    *o = ((src[j] - self.shift[j]) * self.scale[j]) as f32;
                }
            }
            for (l, (w, bias)) in self.layers.iter().enumerate() {
                let (inp, out) = (self.widths[l], self.widths[l + 1]);
                gemm(
                    Mat::rows(&a[..m * inp], inp),
                    Mat::rows(w, out),
                    &mut b[..m * out],
                    out,
                    [m, inp, out],
                    false,
                    m * inp * out < 1 << 16,
                )?;
                let last = l + 1 == self.layers.len();
                for row in b[..m * out].chunks_exact_mut(out) {
                    for (v, &c) in row.iter_mut().zip(bias) {
                        *v += c;
                        if !last && *v < 0.0 {
                            *v = 0.0;
                        }
                    }
                }
                std::mem::swap(&mut a, &mut b);
            }
            let out = *self.widths.last().unwrap_or(&1);
            for (r, row) in a[..m * out].chunks_exact(out).enumerate() {
                each(start + r, row);
            }
        }
        Ok(())
    }
}

/// Trains a network with `out` outputs.
fn train(c: &Config, x: &Matrix, target: Target<'_>, out: usize, rng: &mut Rng) -> Result<Net> {
    c.check()?;
    let (n, d) = (x.rows(), x.cols());
    // Standardize every column with the training rows.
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
    for (o, row) in xs.chunks_exact_mut(d).zip(x.as_slice().chunks_exact(d)) {
        for j in 0..d {
            o[j] = ((row[j] - shift[j]) * scale[j]) as f32;
        }
    }
    let xt = Tensor::from_vec(&[n, d], xs)?;

    // Rows held back to choose the epoch kept.
    let mut order: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut order);
    let held = ((n as f64) * c.validation).round() as usize;
    let held = if held >= n { 0 } else { held };
    let (val, rest) = order.split_at(held);
    let (val, mut fit) = (val.to_vec(), rest.to_vec());

    let mut widths = vec![d];
    widths.extend_from_slice(&c.hidden);
    widths.push(out);
    let mut tape = Tape::<f32>::new();
    let mut net = Sequential::new();
    let mut params = Vec::new();
    for w in widths.windows(2) {
        let lin = Linear::new(&mut tape, w[0], w[1], rng)?;
        params.push(lin.weight);
        params.push(
            lin.bias
                .ok_or(StatError::InvalidParameter("a layer has no bias"))?,
        );
        net = net.add(lin);
        if params.len() / 2 < widths.len() - 1 {
            net = net.add(Activation::Relu);
        }
    }
    let mut opt = Optimizer::adamw(c.learning_rate).weight_decay(c.weight_decay);
    let batch = c.batch(fit.len()).min(fit.len().max(1));
    let mut labels = try_vec(batch.max(CHUNK), 0usize)?;
    let step = |tape: &mut Tape<f32>,
                net: &mut Sequential<f32>,
                rows: &[usize],
                labels: &mut [usize]|
     -> Result<Var> {
        let xv = tape.input_rows(&xt, rows)?;
        let o = net.forward(tape, xv)?;
        match target {
            Target::Classes(y) => {
                for (l, &r) in labels.iter_mut().zip(rows) {
                    *l = y[r];
                }
                tape.cross_entropy(o, &labels[..rows.len()])
            }
            Target::Values(y) => {
                let yv = tape.input_fn(&[rows.len(), 1], |i| y[rows[i]])?;
                loss::mse(tape, o, yv)
            }
        }
    };

    let copy = |tape: &Tape<f32>, into: &mut Vec<Vec<f32>>| -> Result<()> {
        if into.is_empty() {
            for &p in &params {
                into.push(tape.value(p)?.data().to_vec());
            }
        } else {
            for (dst, &p) in into.iter_mut().zip(&params) {
                dst.copy_from_slice(tape.value(p)?.data());
            }
        }
        Ok(())
    };
    let (mut best, mut best_loss, mut kept) = (Vec::new(), f64::INFINITY, 0);
    let (mut rate, mut stalled, mut epochs) = (c.learning_rate, 0, 0);
    for epoch in 0..c.max_epochs {
        epochs = epoch + 1;
        opt.set_lr(rate.min(schedule::cosine(
            c.learning_rate,
            c.learning_rate / 20.0,
            c.max_epochs,
            epoch,
        )));
        rng.shuffle(&mut fit);
        for rows in fit.chunks(batch) {
            tape.reset();
            let l = step(&mut tape, &mut net, rows, &mut labels)?;
            tape.zero_grad();
            tape.backward(l)?;
            opt.step(&mut tape)?;
        }
        if val.is_empty() {
            continue;
        }
        let mut total = 0.0;
        for rows in val.chunks(CHUNK) {
            tape.reset();
            let l = step(&mut tape, &mut net, rows, &mut labels)?;
            total += f64::from(tape.value(l)?.data()[0]) * rows.len() as f64;
        }
        let v = total / val.len() as f64;
        if !v.is_finite() {
            break;
        }
        if v < best_loss {
            best_loss = v;
            kept = epochs;
            stalled = 0;
            copy(&tape, &mut best)?;
        } else {
            stalled += 1;
            if stalled % c.plateau == 0 {
                rate /= 2.0;
            }
            if stalled >= c.patience {
                break;
            }
        }
    }
    if best.is_empty() {
        kept = epochs;
        copy(&tape, &mut best)?;
    }
    let layers = best
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[w, b]| (w.clone(), b.clone()))
        .collect();
    let widest = widths.iter().copied().max().unwrap_or(1);
    Ok(Net {
        shift,
        scale,
        layers,
        widths,
        scratch: Mutex::new(try_vec(2 * CHUNK * widest, 0.0f32)?),
        epochs,
        kept,
    })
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
    fn stops_early_and_keeps_its_best_epoch() {
        // Coin flips: nothing to learn, so the held-back loss stops falling.
        let mut rng = Rng::seed_from_u64(5);
        let x = Matrix::from_vec(300, 3, (0..900).map(|_| rng.next_f64()).collect()).unwrap();
        let y: Vec<usize> = (0..300)
            .map(|_| usize::from(rng.next_f64() < 0.5))
            .collect();
        let m = MlpClassifier::new()
            .max_epochs(200)
            .fit(&x, &y, &mut rng)
            .unwrap();
        let (epochs, kept) = m.epochs();
        assert!(
            epochs < 200 && kept < epochs && epochs <= kept + 8,
            "{epochs} {kept}"
        );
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

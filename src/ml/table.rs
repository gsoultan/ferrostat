//! Any saved table model, behind one type.

use super::naive_bayes::Gaps;
use super::saved::{Scaling, Tables, DAMAGED, OTHER};
use super::{
    FittedBernoulliNb, FittedGaussianMixture, FittedGaussianNb, FittedGradientBoostingClassifier,
    FittedGradientBoostingRegressor, FittedIsolationForest, FittedKMeans, FittedKnnClassifier,
    FittedKnnRegressor, FittedLinearRegression, FittedLinearSvc, FittedLogisticRegression,
    FittedMlpClassifier, FittedMlpRegressor, FittedMultinomialNb, FittedPca,
    FittedRandomForestClassifier, FittedSvc, FittedSvr, Predict, PredictProba, Restore, Transform,
};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::map::Map;
use crate::model::Model;
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

/// What a [`TableModel`] says of each row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Answers {
    /// One number.
    Value,
    /// The probability of each class.
    Probabilities(usize),
    /// 1 for the row's class and 0 for the others, of a support vector
    /// machine that has no probabilities.
    Label(usize),
    /// How likely each group is, of a clustering. The largest is the row's.
    Groups(usize),
    /// How unusual the row is, from 0 to 1: anomalies are above
    /// [`TableModel::unusual_above`].
    Unusual,
    /// The row's place along each component.
    Components(usize),
}

impl Answers {
    /// How many numbers each row gets.
    pub fn width(self) -> usize {
        match self {
            Self::Value | Self::Unusual => 1,
            Self::Probabilities(k) | Self::Label(k) | Self::Groups(k) | Self::Components(k) => k,
        }
    }
}

type Run = dyn Fn(&Matrix, &mut Matrix, &mut Vec<usize>) -> Result<()> + Send + Sync;

/// What is done with a value that is NaN.
enum Missing {
    /// The model takes it as this, and infinite ones as the largest there
    /// are.
    Sides(f64),
    /// It counts as its column's of these.
    As(Vec<f64>),
    /// The row's answer comes from the others.
    Skipped(Box<dyn Gaps + Send + Sync>),
    /// The row has no answer.
    Unknown,
}

struct Inner {
    features: usize,
    answers: Answers,
    above: Option<f64>,
    scaling: Option<Scaling>,
    missing: Missing,
    run: Box<Run>,
}

/// Any table model saved by [`Export`](super::Export) or by mimir, for
/// callers that don't know which kind a file holds. It answers as the model
/// that [`Restore`] reads, which is as fast as the one that was trained, and
/// far faster than the file's graph for trees and nearest neighbours.
///
/// It is `Send` and `Sync`, and a clone is the same model, so one can answer
/// on all threads at once. Each thread keeps the space for its answers, about
/// 2 MB at most; once it has it, answering allocates nothing for models of up
/// to 64 classes and neighbours.
///
/// Missing values are NaN. Trees and forests know what to do with them and
/// with infinite ones, a linear model has a number for each column's, and models from mimir count
/// them as mimir does. Other models give a row with one, or with an infinite
/// value, NaN for an answer, and the other rows theirs.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{Answers, Export, GaussianNb, TableModel};
///
/// # fn main() -> ferrostat::Result<()> {
/// let x = Matrix::from_rows(&[vec![1.0], vec![1.2], vec![5.0], vec![5.3]])?;
/// let bytes = GaussianNb::new().fit(&x, &[0, 0, 1, 1])?.to_mim()?;
///
/// let m = TableModel::from_bytes(&bytes)?.expect("a table model");
/// assert_eq!(m.answers(), Answers::Probabilities(2));
/// let mut p = [0.0; 4];
/// m.answer_into(&[1.1, 5.1], &mut p)?;
/// assert!(p[0] > 0.99 && p[3] > 0.99);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct TableModel(Arc<Inner>);

impl std::fmt::Debug for TableModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableModel")
            .field("features", &self.0.features)
            .field("answers", &self.0.answers)
            .finish_non_exhaustive()
    }
}

/// The space of a thread.
#[derive(Default)]
struct Space {
    x: Vec<f64>,
    y: Vec<f64>,
    labels: Vec<usize>,
}

thread_local! {
    static SPACE: RefCell<Space> = RefCell::default();
}

/// As many numbers of rows go through a model at once.
const AT_ONCE: usize = 1 << 17;

/// `v` as a matrix of its length.
fn sized(mut v: Vec<f64>, rows: usize, cols: usize) -> Result<Matrix> {
    let len = rows * cols;
    v.try_reserve(len.saturating_sub(v.len()))
        .map_err(|_| StatError::MemoryBudget)?;
    v.resize(len, 0.0);
    Matrix::from_vec(rows, cols, v)
}

impl TableModel {
    /// The model of the file at `path`, as [`from_model`](Self::from_model).
    ///
    /// # Errors
    ///
    /// As [`Model::open`] and [`from_model`](Self::from_model).
    pub fn open(path: impl AsRef<Path>) -> Result<Option<Self>> {
        Self::from_model(&Model::open(path)?)
    }

    /// The model of a file in memory, as [`from_model`](Self::from_model).
    ///
    /// # Errors
    ///
    /// As [`Model::from_map`] and [`from_model`](Self::from_model).
    pub fn from_bytes(bytes: &[u8]) -> Result<Option<Self>> {
        Self::from_model(&Model::from_map(Map::from_bytes(bytes)?)?)
    }

    /// The table model of a file, or `None` if it holds something else, or a
    /// model of mimir's that has no counterpart here. [`Model`] still runs
    /// such a file if it has a graph. The model copies what it needs, so the
    /// file can go. [`Map::keep`] opens one that is in memory already.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the model is damaged.
    pub fn from_model(model: &Model) -> Result<Option<Self>> {
        match read(model) {
            Ok(m) => Ok(Some(Self(Arc::new(m)))),
            Err(StatError::Unsupported(_)) => Ok(None),
            Err(e) if e == OTHER => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// How many numbers a row has. A file doesn't name them.
    pub fn features(&self) -> usize {
        self.0.features
    }

    /// What each row gets.
    pub fn answers(&self) -> Answers {
        self.0.answers
    }

    /// The score above which a row is an anomaly, of an isolation forest.
    pub fn unusual_above(&self) -> Option<f64> {
        self.0.above
    }

    /// Writes the answers of `rows`, [`features`](Self::features) numbers
    /// each, into `out`, [`Answers::width`] numbers each.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if `rows` is no whole number of rows
    /// or `out` has not as many answers.
    pub fn answer_into(&self, rows: &[f32], out: &mut [f32]) -> Result<()> {
        let (d, k) = (self.0.features, self.0.answers.width());
        let n = rows.len() / d;
        super::check_len(n * d, rows.len())?;
        super::check_len(n * k, out.len())?;
        // Taken, not borrowed, so that nothing met on the way can find it in
        // use.
        let mut space = SPACE.with(RefCell::take);
        let many = (AT_ONCE / d.max(k)).max(1);
        let mut parts = rows.chunks(many * d).zip(out.chunks_mut(many * k));
        let done = parts.try_for_each(|(rows, out)| self.part(rows, out, &mut space));
        SPACE.with(|s| s.replace(space));
        done
    }

    fn part(&self, rows: &[f32], out: &mut [f32], space: &mut Space) -> Result<()> {
        let m = &*self.0;
        let (d, k) = (m.features, m.answers.width());
        let n = rows.len() / d;
        let mut x = sized(std::mem::take(&mut space.x), n, d)?;
        let mut y = sized(std::mem::take(&mut space.y), n, k)?;
        let mut gaps = false;
        for (to, row) in (x.as_mut_slice().chunks_exact_mut(d)).zip(rows.chunks_exact(d)) {
            gaps |= m.take(row, to);
        }
        let done = (m.run)(&x, &mut y, &mut space.labels);
        if done.is_ok() {
            for (o, v) in out.iter_mut().zip(y.as_slice()) {
                *o = *v as f32;
            }
            if gaps {
                for (row, out) in rows.chunks_exact(d).zip(out.chunks_exact_mut(k)) {
                    m.mend(row, out, x.as_mut_slice(), y.as_mut_slice());
                }
            }
        }
        (space.x, space.y) = (x.into_vec(), y.into_vec());
        done
    }
}

impl Inner {
    /// Writes a row as the model takes it, and says whether it can't.
    fn take(&self, row: &[f32], to: &mut [f64]) -> bool {
        for (t, v) in to.iter_mut().zip(row) {
            *t = f64::from(*v);
        }
        let mut gaps = false;
        match &self.missing {
            _ if row.iter().all(|v| v.is_finite()) => {}
            Missing::Sides(gap) => {
                for t in to.iter_mut() {
                    if t.is_nan() {
                        *t = *gap;
                    } else if t.is_infinite() {
                        *t = f64::from(f32::MAX).copysign(*t);
                    }
                }
            }
            Missing::As(fill) => {
                for (t, f) in to.iter_mut().zip(fill) {
                    if t.is_nan() {
                        *t = *f;
                    } else if t.is_infinite() {
                        (*t, gaps) = (0.0, true);
                    }
                }
            }
            Missing::Skipped(_) | Missing::Unknown => {
                to.fill(0.0);
                gaps = true;
            }
        }
        if let Some(s) = &self.scaling {
            s.fit(to);
        }
        gaps
    }

    /// Answers a row that the model couldn't take, in the space of others
    /// that are done.
    fn mend(&self, row: &[f32], out: &mut [f32], x: &mut [f64], y: &mut [f64]) {
        let infinite = row.iter().any(|v| v.is_infinite());
        let missing = row.iter().any(|v| v.is_nan());
        match &self.missing {
            Missing::Sides(_) => {}
            Missing::Skipped(by) if missing && !infinite => {
                for (x, v) in x.iter_mut().zip(row) {
                    *x = f64::from(*v);
                }
                let (x, y) = (&x[..row.len()], &mut y[..out.len()]);
                by.with_gaps(x, y);
                for (o, v) in out.iter_mut().zip(y) {
                    *o = *v as f32;
                }
            }
            Missing::As(_) if !infinite => {}
            _ if missing || infinite => out.fill(f32::NAN),
            _ => {}
        }
    }
}

fn value<M: Predict<Output = f64> + Send + Sync + 'static>(m: M) -> (Answers, Box<Run>) {
    let run =
        move |x: &Matrix, y: &mut Matrix, _: &mut Vec<usize>| m.predict_into(x, y.as_mut_slice());
    (Answers::Value, Box::new(run))
}

fn likely<M: PredictProba + Send + Sync + 'static>(m: M) -> (Answers, Box<Run>) {
    let answers = Answers::Probabilities(m.n_classes());
    let run = move |x: &Matrix, y: &mut Matrix, _: &mut Vec<usize>| m.predict_proba_into(x, y);
    (answers, Box::new(run))
}

fn label<M: Predict<Output = usize> + Send + Sync + 'static>(
    m: M,
    k: usize,
) -> (Answers, Box<Run>) {
    let run = move |x: &Matrix, y: &mut Matrix, labels: &mut Vec<usize>| {
        labels.clear();
        labels.resize(x.rows(), 0);
        m.predict_into(x, labels)?;
        for (row, &c) in y.as_mut_slice().chunks_exact_mut(k).zip(labels.iter()) {
            for (j, o) in row.iter_mut().enumerate() {
                *o = f64::from(u8::from(j == c));
            }
        }
        Ok(())
    };
    (Answers::Label(k), Box::new(run))
}

/// A naive Bayes model, of which mimir's leave missing values out.
fn bayes<M: PredictProba + Gaps + Clone + Send + Sync + 'static>(
    m: M,
    theirs: bool,
) -> ((Answers, Box<Run>), Missing) {
    let missing = if theirs {
        Missing::Skipped(Box::new(m.clone()))
    } else {
        Missing::Unknown
    };
    (likely(m), missing)
}

fn read(model: &Model) -> Result<Inner> {
    let t = Tables::any(model)?;
    let has = |name| t.len(name).is_some();
    let (mut above, mut scaling, mut missing) = (None, None, Missing::Unknown);
    let mut scaled = |s: Option<Scaling>| {
        if let Some(s) = &s {
            missing = Missing::As(s.shift().to_vec());
        }
        scaling = s;
    };
    let classes = t.size("Classes").unwrap_or(0);
    let mut features = t.size("Features");
    let (answers, run) = if t.number("Networks").is_some() {
        features = t.sizes("Widths")?.first().copied().ok_or(DAMAGED);
        if classes > 0 {
            likely(FittedMlpClassifier::restore(model)?)
        } else {
            value(FittedMlpRegressor::restore(model)?)
        }
    } else if has("Threshold") {
        missing = Missing::Sides(f64::NAN);
        match (t.text("Link"), classes) {
            ("isolation", _) => {
                let m = FittedIsolationForest::restore(model)?;
                above = Some(-m.offset());
                // Missing values go right, as the largest do.
                missing = Missing::Sides(f64::MAX);
                let run = move |x: &Matrix, y: &mut Matrix, _: &mut Vec<usize>| {
                    m.score_samples_into(x, y.as_mut_slice())?;
                    y.as_mut_slice().iter_mut().for_each(|v| *v = -*v);
                    Ok(())
                };
                (Answers::Unusual, Box::new(run) as Box<Run>)
            }
            (_, 0) => value(FittedGradientBoostingRegressor::restore(model)?),
            ("identity", _) => likely(FittedRandomForestClassifier::restore(model)?),
            _ => likely(FittedGradientBoostingClassifier::restore(model)?),
        }
    } else if has("Weight") && has("Fill") {
        missing = Missing::As(t.floats("Fill", t.size("Features")?)?);
        if classes == 0 {
            value(FittedLinearRegression::restore(model)?)
        } else if t.is("Machine") {
            label(FittedLinearSvc::restore(model)?, classes)
        } else {
            likely(FittedLogisticRegression::restore(model)?)
        }
    } else if has("Prior") {
        let theirs = !has("Count");
        let (made, gaps) = match t.text("Kind") {
            "gaussian" => bayes(FittedGaussianNb::restore(model)?, theirs),
            "multinomial" => bayes(FittedMultinomialNb::restore(model)?, theirs),
            "bernoulli" => bayes(FittedBernoulliNb::restore(model)?, theirs),
            _ => return Err(OTHER),
        };
        missing = gaps;
        made
    } else if has("Center") {
        let mixed = FittedGaussianMixture::restore(model);
        if t.number("Inertia").is_none() && t.text("Covariance").is_empty() {
            missing = Missing::As(t.floats("Mean", t.size("Features")?)?);
        }
        if mixed == Err(OTHER) {
            let m = FittedKMeans::restore(model)?;
            let k = m.centroids.rows();
            let run = move |x: &Matrix, y: &mut Matrix, _: &mut Vec<usize>| {
                m.transform_into(x, y)?;
                for row in y.as_mut_slice().chunks_exact_mut(k) {
                    row.iter_mut().for_each(|v| *v = -0.5 * *v * *v);
                    super::softmax_in_place(row);
                }
                Ok(())
            };
            (Answers::Groups(k), Box::new(run) as Box<Run>)
        } else {
            let (answers, run) = likely(mixed?);
            (Answers::Groups(answers.width()), run)
        }
    } else if has("X") && has("Y") {
        if classes > 0 {
            let mut m = FittedKnnClassifier::restore(model)?;
            scaled(m.unscale());
            likely(m)
        } else {
            let mut m = FittedKnnRegressor::restore(model)?;
            scaled(m.unscale());
            value(m)
        }
    } else if has("Support") {
        if classes > 0 {
            let mut m = FittedSvc::restore(model)?;
            scaled(m.unscale());
            if m.has_probabilities() {
                likely(m)
            } else {
                label(m, classes)
            }
        } else {
            let mut m = FittedSvr::restore(model)?;
            scaled(m.unscale());
            value(m)
        }
    } else if has("Axes") {
        let m = FittedPca::restore(model)?;
        let answers = Answers::Components(m.output_cols());
        let run = move |x: &Matrix, y: &mut Matrix, _: &mut Vec<usize>| m.transform_into(x, y);
        (answers, Box::new(run) as Box<Run>)
    } else {
        return Err(OTHER);
    };
    let features = features?;
    if features == 0 || answers.width() == 0 {
        return Err(DAMAGED);
    }
    Ok(Inner {
        features,
        answers,
        above,
        scaling,
        missing,
        run,
    })
}

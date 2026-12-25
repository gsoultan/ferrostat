//! Batches of examples for training (mimir's `data` and `data/datasets`,
//! PyTorch's `torch.utils.data`).
//!
//! A [`Dataset`] gives the batches of one epoch after another.
//! [`Tensors`] holds its examples in memory. A [`Stream`] reads a
//! [`Source`] of shards, such as the files of [`CsvShards`] or the row
//! groups of [`ParquetShards`], a few at a time ahead of the batches, and
//! mixes them in a shuffle buffer, so its memory does not grow with the
//! data. [`Stats::of`] reads a source once for the means and deviations
//! that [`Stream::normalize`] applies on the way.
//!
//! The order of an epoch depends only on the seed and the epoch's number,
//! and is the one mimir takes. After the first epoch, batches allocate
//! nothing.
//!
//! ```
//! use ferrostat::data::{Dataset, Stats, Stream, Synthetic, Targets};
//!
//! let source = Synthetic::new(10_000, 4, 8, 1);
//! let stats = Stats::of(&source, 2)?;
//! let mut data = Stream::new(source)
//!     .batch(256)
//!     .shuffle(42)
//!     .normalize(&stats)
//!     .classes();
//! for epoch in 0..2 {
//!     data.start(epoch)?;
//!     let mut rows = 0;
//!     while let Some(batch) = data.next()? {
//!         assert_eq!(batch.x.len(), 4 * batch.len());
//!         let Targets::Classes(y) = batch.y else { unreachable!() };
//!         rows += y.len();
//!     }
//!     assert_eq!(rows, 10_000);
//! }
//! # Ok::<(), ferrostat::StatError>(())
//! ```

mod csv;
mod idx;
mod number;
mod parquet;
mod pcg;
mod source;
mod stats;
mod stream;

pub use csv::{read_csv, Classes, CsvRows, CsvShards, Table};
pub use idx::{mnist, read_idx};
pub use parquet::{ParquetRows, ParquetShards};
pub use source::{Rows, Slices, SlicesRows, Source, Synthetic, SyntheticRows};
pub use stats::Stats;
pub use stream::Stream;

use crate::error::{Result, StatError};
use crate::tensor::{Shape, Tensor};
use pcg::Pcg;
use std::ops::Range;

/// What the examples of a batch should give.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Targets<'a> {
    /// Numbers, whose first dimension counts the examples.
    Values(Shape, &'a [f32]),
    /// The class of each example.
    Classes(&'a [usize]),
}

impl<'a> Targets<'a> {
    /// The classes.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the targets are numbers.
    pub fn classes(&self) -> Result<&'a [usize]> {
        match *self {
            Targets::Classes(c) => Ok(c),
            Targets::Values(..) => Err(StatError::InvalidParameter(
                "the targets are numbers, not classes",
            )),
        }
    }

    /// The numbers.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the targets are classes.
    pub fn values(&self) -> Result<&'a [f32]> {
        match *self {
            Targets::Values(_, v) => Ok(v),
            Targets::Classes(_) => Err(StatError::InvalidParameter(
                "the targets are classes, not numbers",
            )),
        }
    }
}

/// A batch of examples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Batch<'a> {
    /// The dimensions of the inputs, the first of which counts the
    /// examples.
    pub shape: Shape,
    /// The inputs.
    pub x: &'a [f32],
    /// The targets.
    pub y: Targets<'a>,
}

/// The part of `x`, of dimensions `shape`, along its first dimension.
fn part<'a>(shape: Shape, x: &'a [f32], rows: &Range<usize>) -> Result<(Shape, &'a [f32])> {
    let n = shape.dim(0).unwrap_or(0);
    if rows.start > rows.end || rows.end > n {
        return Err(StatError::DimensionMismatch {
            expected: n,
            found: rows.end,
        });
    }
    let width = x.len() / n.max(1);
    let to = shape.with_axis(0, Some(rows.len()))?;
    Ok((to, &x[rows.start * width..rows.end * width]))
}

impl<'a> Batch<'a> {
    /// The number of examples.
    pub fn len(&self) -> usize {
        self.shape.dim(0).unwrap_or(0)
    }

    /// Whether there are no examples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Some of the examples.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if there are not so many, or not as
    /// many targets as inputs.
    pub fn rows(&self, rows: Range<usize>) -> Result<Batch<'a>> {
        let (shape, x) = part(self.shape, self.x, &rows)?;
        let y = match self.y {
            Targets::Values(s, y) => {
                let (s, y) = part(s, y, &rows)?;
                Targets::Values(s, y)
            }
            Targets::Classes(y) => {
                Targets::Classes(y.get(rows.clone()).ok_or(StatError::DimensionMismatch {
                    expected: rows.end,
                    found: y.len(),
                })?)
            }
        };
        Ok(Batch { shape, x, y })
    }
}

/// Batches of examples, one epoch after another.
pub trait Dataset {
    /// Begins an epoch, whatever is left of the last. Its number, from 0,
    /// decides its order.
    ///
    /// # Errors
    ///
    /// [`StatError`] if the dataset is set up wrongly or cannot be read.
    fn start(&mut self, epoch: u64) -> Result<()>;

    /// The next batch of the epoch, or `None` after its last.
    ///
    /// # Errors
    ///
    /// [`StatError`] if the examples cannot be read, which ends the epoch.
    fn next(&mut self) -> Result<Option<Batch<'_>>>;
}

/// The targets of [`Tensors`].
#[derive(Debug, Clone, PartialEq)]
pub enum Labels {
    /// Numbers, whose first dimension counts the examples.
    Values(Tensor<f32>),
    /// The class of each example.
    Classes(Vec<usize>),
}

impl From<Tensor<f32>> for Labels {
    fn from(t: Tensor<f32>) -> Self {
        Labels::Values(t)
    }
}

impl From<Vec<usize>> for Labels {
    fn from(y: Vec<usize>) -> Self {
        Labels::Classes(y)
    }
}

/// Examples held in memory.
///
/// ```
/// use ferrostat::data::{Dataset, Tensors};
/// use ferrostat::tensor::Tensor;
///
/// let x = Tensor::from_vec(&[3, 2], vec![0., 1., 2., 3., 4., 5.])?;
/// let mut data = Tensors::new(x, vec![0, 1, 0])?.batch(2);
/// data.start(0)?;
/// assert_eq!(data.next()?.map(|b| b.x.len()), Some(4));
/// assert_eq!(data.next()?.map(|b| b.x.len()), Some(2));
/// assert!(data.next()?.is_none());
/// # Ok::<(), ferrostat::StatError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Tensors {
    x: Tensor<f32>,
    y: Labels,
    n: usize,
    batch: usize,
    seed: Option<u64>,
    drop_last: bool,
    /// The examples of the epoch that were given, and their order.
    at: usize,
    order: Vec<usize>,
    /// The batch, where it had to be put together.
    bx: Vec<f32>,
    by: Vec<f32>,
    bc: Vec<usize>,
}

impl Tensors {
    /// The examples along the first dimension of `x` and `y`, in batches
    /// of 1, in order.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if there are not as many of both.
    pub fn new(x: Tensor<f32>, y: impl Into<Labels>) -> Result<Self> {
        let y = y.into();
        let first = |t: &Tensor<f32>| {
            let none = StatError::InvalidParameter("examples need a first dimension");
            t.shape().dim(0).ok_or(none)
        };
        let n = first(&x)?;
        let m = match &y {
            Labels::Values(t) => first(t)?,
            Labels::Classes(c) => c.len(),
        };
        if n != m {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: m,
            });
        }
        Ok(Self {
            x,
            y,
            n,
            batch: 1,
            seed: None,
            drop_last: false,
            at: n,
            order: Vec::new(),
            bx: Vec::new(),
            by: Vec::new(),
            bc: Vec::new(),
        })
    }

    /// Sets the examples per batch, at least 1.
    #[must_use]
    pub fn batch(mut self, n: usize) -> Self {
        self.batch = n;
        self
    }

    /// Takes a new random order every epoch.
    #[must_use]
    pub fn shuffle(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Leaves out a last batch that is smaller than the others.
    #[must_use]
    pub fn drop_last(mut self) -> Self {
        self.drop_last = true;
        self
    }

    /// The number of examples.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether there are no examples.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The number of batches in an epoch.
    pub fn batches(&self) -> usize {
        let b = self.batch.max(1);
        if self.drop_last {
            self.n / b
        } else {
            self.n.div_ceil(b)
        }
    }

    /// The inputs.
    pub fn x(&self) -> &Tensor<f32> {
        &self.x
    }

    /// The targets.
    pub fn y(&self) -> &Labels {
        &self.y
    }
}

/// Copies the rows `rows` of `from` to `to`.
fn gather<T: Copy>(from: &[T], n: usize, rows: &[usize], to: &mut Vec<T>) {
    let width = from.len() / n.max(1);
    to.clear();
    to.reserve(rows.len() * width);
    if width == 1 {
        to.extend(rows.iter().map(|&r| from[r]));
        return;
    }
    for &r in rows {
        to.extend_from_slice(&from[r * width..(r + 1) * width]);
    }
}

const BATCH: StatError = StatError::InvalidParameter("batches need at least 1 example");

impl Dataset for Tensors {
    fn start(&mut self, epoch: u64) -> Result<()> {
        if self.batch == 0 {
            return Err(BATCH);
        }
        self.at = 0;
        if let Some(seed) = self.seed {
            Pcg::new(seed, epoch).permutation(self.n, &mut self.order);
        }
        Ok(())
    }

    fn next(&mut self) -> Result<Option<Batch<'_>>> {
        let rows = self.at..self.n.min(self.at + self.batch);
        if rows.is_empty() || (self.drop_last && rows.len() < self.batch) {
            return Ok(None);
        }
        self.at = rows.end;
        if self.seed.is_none() {
            let all = Batch {
                shape: self.x.shape(),
                x: self.x.data(),
                y: match &self.y {
                    Labels::Values(t) => Targets::Values(t.shape(), t.data()),
                    Labels::Classes(c) => Targets::Classes(c),
                },
            };
            return all.rows(rows).map(Some);
        }
        let n = rows.len();
        let rows = &self.order[rows];
        gather(self.x.data(), self.n, rows, &mut self.bx);
        let y = match &self.y {
            Labels::Values(t) => {
                gather(t.data(), self.n, rows, &mut self.by);
                Targets::Values(t.shape().with_axis(0, Some(n))?, &self.by)
            }
            Labels::Classes(c) => {
                gather(c, self.n, rows, &mut self.bc);
                Targets::Classes(&self.bc)
            }
        };
        Ok(Some(Batch {
            shape: self.x.shape().with_axis(0, Some(n))?,
            x: &self.bx,
            y,
        }))
    }
}

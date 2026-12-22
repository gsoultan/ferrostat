use crate::error::{Result, StatError};
use std::sync::Arc;

/// Examples in shards, such as files, that are read apart from each other,
/// several at the same time from different threads.
pub trait Source: Send + Sync + 'static {
    /// What reads a shard.
    type Rows: Rows;

    /// The number of shards.
    fn shards(&self) -> usize;

    /// The number of values per example.
    fn features(&self) -> usize;

    /// Makes `rows` read shard `shard` from its start. It may have read
    /// another, whose buffers it can use again.
    ///
    /// # Errors
    ///
    /// [`StatError`] if the shard cannot be opened.
    fn open(&self, shard: usize, rows: &mut Self::Rows) -> Result<()>;
}

/// The examples of a shard, in order.
pub trait Rows: Default + Send + 'static {
    /// Reads up to `y.len()` examples: their values into `x`, one example
    /// after another, and their targets into `y`. Returns how many were
    /// read, which is 0 only at the end.
    ///
    /// # Errors
    ///
    /// [`StatError`] if the shard cannot be read.
    fn read(&mut self, x: &mut [f32], y: &mut [f32]) -> Result<usize>;
}

/// The room for values does not fit that for targets.
pub(super) const ROOM: StatError =
    StatError::InvalidParameter("there is no room for the values of so many examples");
pub(super) const NO_SHARD: StatError = StatError::InvalidParameter("there is no such shard");

/// A source held in memory, for small data and tests.
#[derive(Debug, Clone)]
pub struct Slices {
    features: usize,
    shards: Vec<Arc<(Vec<f32>, Vec<f32>)>>,
}

impl Slices {
    /// Shards of examples of `features` values, each given as the values,
    /// one example after another, and the targets.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] without shards or features,
    /// [`StatError::DimensionMismatch`] if a shard's values are not
    /// `features` per target.
    pub fn new(features: usize, shards: Vec<(Vec<f32>, Vec<f32>)>) -> Result<Self> {
        if shards.is_empty() || features == 0 {
            return Err(StatError::EmptyInput);
        }
        for (x, y) in &shards {
            if x.len() != y.len() * features {
                return Err(StatError::DimensionMismatch {
                    expected: y.len() * features,
                    found: x.len(),
                });
            }
        }
        let shards = shards.into_iter().map(Arc::new).collect();
        Ok(Self { features, shards })
    }
}

/// Reads a shard of [`Slices`].
#[derive(Debug, Default)]
pub struct SlicesRows {
    shard: Option<Arc<(Vec<f32>, Vec<f32>)>>,
    at: usize,
}

impl Source for Slices {
    type Rows = SlicesRows;

    fn shards(&self) -> usize {
        self.shards.len()
    }

    fn features(&self) -> usize {
        self.features
    }

    fn open(&self, shard: usize, rows: &mut SlicesRows) -> Result<()> {
        rows.shard = Some(self.shards.get(shard).ok_or(NO_SHARD)?.clone());
        rows.at = 0;
        Ok(())
    }
}

impl Rows for SlicesRows {
    fn read(&mut self, x: &mut [f32], y: &mut [f32]) -> Result<usize> {
        let Some(s) = &self.shard else { return Ok(0) };
        let n = y.len().min(s.1.len() - self.at);
        if n == 0 {
            return Ok(0);
        }
        let f = s.0.len() / s.1.len();
        if x.len() < n * f {
            return Err(ROOM);
        }
        x[..n * f].copy_from_slice(&s.0[self.at * f..(self.at + n) * f]);
        y[..n].copy_from_slice(&s.1[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// Examples made up as they are read, for tests of scale: values uniform
/// in `[−1, 1)`, and a target of 1 where their product with fixed weights
/// plus a little noise is positive, else 0. Every row depends only on the
/// seed, its shard and its number.
#[derive(Debug, Clone)]
pub struct Synthetic {
    rows: u64,
    shards: usize,
    seed: u64,
    weights: Arc<[f32]>,
}

/// Advances `s` and returns 64 well mixed bits (SplitMix64).
#[inline]
fn mix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A number in `[−1, 1)`.
#[inline]
fn unit(z: u64) -> f32 {
    ((z >> 32) as u32).cast_signed() as f32 * (1.0 / 2_147_483_648.0)
}

impl Synthetic {
    /// `rows` examples of `features` values in `shards` shards, at least
    /// one of both.
    pub fn new(rows: u64, features: usize, shards: usize, seed: u64) -> Self {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let weights = (0..features.max(1)).map(|_| unit(mix(&mut s))).collect();
        Self {
            rows,
            shards: shards.max(1),
            seed,
            weights,
        }
    }
}

/// Makes up the rows of a shard of [`Synthetic`].
#[derive(Debug, Default)]
pub struct SyntheticRows {
    weights: Option<Arc<[f32]>>,
    key: u64,
    row: u64,
    end: u64,
}

impl Source for Synthetic {
    type Rows = SyntheticRows;

    fn shards(&self) -> usize {
        self.shards
    }

    fn features(&self) -> usize {
        self.weights.len()
    }

    fn open(&self, shard: usize, rows: &mut SyntheticRows) -> Result<()> {
        if shard >= self.shards {
            return Err(NO_SHARD);
        }
        let at = |s: usize| {
            let r = u128::from(self.rows) * s as u128 / self.shards as u128;
            r as u64
        };
        *rows = SyntheticRows {
            weights: Some(self.weights.clone()),
            key: self.seed ^ (shard as u64 + 1).wrapping_mul(0xa076_1d64_78bd_642f),
            row: at(shard),
            end: at(shard + 1),
        };
        Ok(())
    }
}

impl Rows for SyntheticRows {
    fn read(&mut self, x: &mut [f32], y: &mut [f32]) -> Result<usize> {
        let Some(w) = &self.weights else { return Ok(0) };
        let left = usize::try_from(self.end - self.row).unwrap_or(usize::MAX);
        let n = y.len().min(left);
        for (x, y) in x.chunks_exact_mut(w.len()).zip(&mut y[..n]) {
            let mut s = self.key ^ self.row.wrapping_mul(0xe703_7ed1_a0b4_28db);
            let mut dot = 0f32;
            for (x, w) in x.iter_mut().zip(&**w) {
                *x = unit(mix(&mut s));
                dot += w * *x;
            }
            *y = f32::from(dot + 0.1 * unit(mix(&mut s)) > 0.0);
            self.row += 1;
        }
        Ok(n)
    }
}

//! Resampling: bootstrap confidence intervals, permutation tests and the
//! jackknife, with SciPy's semantics (`scipy.stats.bootstrap` and
//! `scipy.stats.permutation_test`).
//!
//! # Speed and memory
//!
//! Every function takes a reusable [`Workspace`] that holds the resample
//! buffers and the bootstrap or null distribution. Once a workspace has
//! seen a problem of a given size (or was built with
//! [`Workspace::with_capacity`]), later calls never touch the heap. The
//! statistic is a closure that receives the resampled data as `&mut [f64]`
//! scratch slices, so statistics such as the median can reorder them with
//! [`quantile_in_place`](crate::descriptive::quantile_in_place) instead of
//! copying.
//!
//! # Reproducibility
//!
//! Each function draws one 64-bit key from the [`Rng`](crate::random::Rng)
//! it is given, and resample `i` then uses its own generator,
//! [`Rng::stream(key, i)`](crate::random::Rng::stream). The same seed
//! therefore gives the same result, and resample `i` does not depend on
//! which resamples ran before it. That is what lets a future parallel
//! backend run resamples as independent tasks writing to fixed slots and
//! still return bit-identical results.
//!
//! # Several threads
//!
//! Each function has a `_par` twin (for example [`bootstrap_par`]) that
//! spreads the resamples over the threads of any runner implementing
//! [`Parallel`]: [`Looma`] for looma's global pool (ferrostat's one
//! dependency), any `looma::ThreadPool`, or [`Serial`] for the calling
//! thread only. Each thread
//! fills a fixed block of resamples with its own reusable scratch, so the
//! results are bit-identical to the serial functions for any thread count,
//! and warmed-up calls never allocate. Jobs smaller than
//! [`PARALLEL_MIN_WORK`] drawn values stay on the calling thread.
//!
//! # Example
//!
//! ```
//! use ferrostat::descriptive::mean;
//! use ferrostat::random::Rng;
//! use ferrostat::resampling::{bootstrap, BootstrapConfig, Workspace};
//!
//! let data = [2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 4.9, 3.0, 3.7];
//! let mut rng = Rng::seed_from_u64(7);
//! let mut ws = Workspace::new();
//! let ci = bootstrap(
//!     &data,
//!     |s| mean(s).unwrap_or(f64::NAN),
//!     &BootstrapConfig::default(), // 9999 resamples, 95 %, BCa
//!     &mut rng,
//!     &mut ws,
//! )
//! .unwrap();
//! assert!(ci.low < ci.estimate && ci.estimate < ci.high);
//! ```

mod bootstrap;
mod parallel;
mod permutation;

pub use bootstrap::{
    bootstrap, bootstrap_paired, bootstrap_paired_par, bootstrap_par, bootstrap_two_sample,
    bootstrap_two_sample_par, jackknife, BootstrapConfig, BootstrapResult, CiMethod,
    JackknifeResult,
};
pub use parallel::{Looma, Parallel, Serial, PARALLEL_MIN_WORK};
pub use permutation::{
    permutation_test_correlation, permutation_test_correlation_par, permutation_test_paired,
    permutation_test_paired_par, permutation_test_two_sample, permutation_test_two_sample_par,
    PermutationConfig, PermutationResult,
};

pub use crate::Alternative;

use std::sync::Mutex;

use crate::error::{invalid, StatError};

/// Reusable buffers for the resampling functions.
///
/// A workspace grows to fit the largest problem it has been used for and
/// keeps that memory, so reusing one workspace across calls makes every
/// call after the first allocation-free. After a call,
/// [`distribution`](Self::distribution) holds the bootstrap or permutation
/// null distribution and [`jackknife_values`](Self::jackknife_values) the
/// leave-one-out statistics, when the call computed them.
#[derive(Debug, Default)]
pub struct Workspace {
    a: Vec<f64>,
    b: Vec<f64>,
    dist: Vec<f64>,
    dist_len: usize,
    jack: Vec<f64>,
    jack_len: usize,
    idx: Vec<usize>,
    /// Per-block scratch for the `_par` functions.
    par: Vec<Mutex<parallel::Slot>>,
}

impl Clone for Workspace {
    /// Clones the buffers; the parallel scratch starts empty again.
    fn clone(&self) -> Self {
        Self {
            a: self.a.clone(),
            b: self.b.clone(),
            dist: self.dist.clone(),
            dist_len: self.dist_len,
            jack: self.jack.clone(),
            jack_len: self.jack_len,
            idx: self.idx.clone(),
            par: Vec::new(),
        }
    }
}

impl Workspace {
    /// An empty workspace; it allocates on first use.
    pub fn new() -> Self {
        Self::default()
    }

    /// A workspace sized so that no call with samples of up to `n_x` and
    /// `n_y` values and up to `n_resamples` resamples ever allocates.
    pub fn with_capacity(n_x: usize, n_y: usize, n_resamples: usize) -> Self {
        let big = n_x.max(n_y);
        Self {
            a: vec![0.0; n_x.saturating_add(n_y)],
            b: vec![0.0; big],
            dist: vec![0.0; n_resamples],
            dist_len: 0,
            jack: vec![0.0; n_x.saturating_add(n_y)],
            jack_len: 0,
            idx: vec![0; big.saturating_mul(2)],
            par: Vec::new(),
        }
    }

    /// The bootstrap distribution or permutation null distribution from the
    /// last call that produced one.
    ///
    /// The values of a bootstrap distribution are in unspecified order (the
    /// confidence interval is found by partial selection, which reorders
    /// them); a null distribution is in resample order.
    pub fn distribution(&self) -> &[f64] {
        self.dist.get(..self.dist_len).unwrap_or(&[])
    }

    /// The leave-one-out statistics from the last [`jackknife`] call or BCa
    /// interval, in data order (for two independent samples: all of the
    /// first sample's, then all of the second's).
    pub fn jackknife_values(&self) -> &[f64] {
        self.jack.get(..self.jack_len).unwrap_or(&[])
    }
}

/// Grows `v` to at least `len` elements. Never shrinks, so a reused
/// workspace allocates only when a larger problem arrives.
#[inline]
fn grow<T: Copy + Default>(v: &mut Vec<T>, len: usize) {
    if v.len() < len {
        v.resize(len, T::default());
    }
}

/// The error for a statistic closure that returned NaN.
#[inline]
const fn nan_statistic() -> StatError {
    invalid("the statistic returned NaN")
}

/// Copies `src` without element `i` into `dst` (`dst.len() == src.len() - 1`).
#[inline]
fn leave_one_out(src: &[f64], i: usize, dst: &mut [f64]) {
    let (head, tail) = src.split_at(i.min(src.len()));
    let tail = tail.get(1..).unwrap_or(&[]);
    let (dh, dt) = dst.split_at_mut(head.len().min(dst.len()));
    dh.copy_from_slice(head);
    if dt.len() == tail.len() {
        dt.copy_from_slice(tail);
    }
}

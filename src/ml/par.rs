//! Multi-core helpers on looma, shared by the estimators.
//!
//! Two shapes cover every hot loop:
//!
//! - [`rows`]: independent work per row writing into an output buffer
//!   (prediction, assignment steps). The buffer is cut into blocks of whole
//!   rows, so each block can keep stack scratch and no allocation happens.
//! - [`blocks`]: sums over rows (gradients, Hessians, Gram matrices). Rows
//!   are cut into a fixed number of ranges that does not depend on the
//!   thread count, each range accumulates into its own pre-allocated state,
//!   and the caller combines the states in order, so results are
//!   bit-identical on any machine and any number of threads.
//!
//! Small inputs run on the calling thread: dispatch is skipped below
//! [`MIN_PARALLEL_WORK`] floating-point operations.

use looma::prelude::*;
use std::ops::Range;

/// Below this much work (≈ flops), loops stay on the calling thread.
pub(crate) const MIN_PARALLEL_WORK: usize = 1 << 16;

/// Accumulation blocks never hold fewer rows than this.
const MIN_BLOCK_ROWS: usize = 256;

/// At most this many accumulation blocks.
const MAX_BLOCKS: usize = 64;

/// Total `f64`s all block states together may use (16 MiB).
const STATE_BUDGET: usize = 2 << 20;

/// Calls `f(first_row, block)` on disjoint blocks of whole rows of `out`,
/// which holds `rows` rows of `width` values each, in parallel when
/// `rows · work_per_row` is large enough.
pub(crate) fn rows<T, F>(out: &mut [T], width: usize, work_per_row: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if width == 0 || out.is_empty() {
        return;
    }
    let rows = out.len() / width;
    let threads = looma::current_num_threads();
    if threads <= 1 || rows.saturating_mul(work_per_row.max(1)) < MIN_PARALLEL_WORK || rows < 2 {
        f(0, out);
        return;
    }
    // About eight blocks per thread balances load without tiny blocks.
    let block_rows = (rows / (threads * 8)).max(1);
    out.par_chunks_mut(block_rows * width)
        .enumerate()
        .for_each(|(b, chunk)| f(b * block_rows, chunk));
}

/// Calls `f(i, a[i], b[i])` for each pair, in parallel when there are enough
/// that take `work` each.
pub(crate) fn pairs<T: Send>(
    a: &mut [T],
    b: &mut [T],
    work: usize,
    f: impl Fn(usize, &mut T, &mut T) + Sync,
) {
    let n = a.len().min(b.len());
    let threads = looma::current_num_threads();
    if threads <= 1 || n < 2 || n.saturating_mul(work) < MIN_PARALLEL_WORK {
        for (i, (a, b)) in a.iter_mut().zip(b).enumerate() {
            f(i, a, b);
        }
        return;
    }
    let some = (n / (threads * 8)).max(1);
    a.par_chunks_mut(some)
        .zip(b.par_chunks_mut(some))
        .enumerate()
        .for_each(|(k, (a, b))| {
            for (i, (a, b)) in a.iter_mut().zip(b).enumerate() {
                f(k * some + i, a, b);
            }
        });
}

/// The sum of `f` of each of `v`, the same on any number of threads.
pub(crate) fn sum(v: &[f64], f: impl Fn(f64) -> f64 + Sync) -> f64 {
    /// Sums that a core adds to side by side, and numbers worth a thread.
    const LANES: usize = 16;
    const WORTH: usize = 1 << 15;
    let one = |v: &[f64]| {
        let (runs, rest) = v.as_chunks::<LANES>();
        let mut sums = [0.0f64; LANES];
        for run in runs {
            for (s, &v) in sums.iter_mut().zip(run) {
                *s += f(v);
            }
        }
        sums.into_iter()
            .chain(rest.iter().map(|&v| f(v)))
            .sum::<f64>()
    };
    let each = v.len().div_ceil(MAX_BLOCKS).max(WORTH);
    if v.len() <= each {
        return one(v);
    }
    let mut parts = [0.0f64; MAX_BLOCKS];
    (parts.par_iter_mut())
        .zip(v.par_chunks(each))
        .for_each(|(to, v)| *to = one(v));
    parts.into_iter().sum()
}

/// The number of accumulation blocks for `n` rows whose states hold
/// `state_len` values each. It depends only on `n` and `state_len`, never on
/// the machine, so sums are combined in the same order everywhere; and all
/// states together stay within a 16 MiB budget.
pub(crate) fn block_count(n: usize, state_len: usize) -> usize {
    let by_rows = n.div_ceil(MIN_BLOCK_ROWS);
    let by_memory = STATE_BUDGET / state_len.max(1);
    by_rows.min(by_memory).clamp(1, MAX_BLOCKS)
}

/// The row range of block `b` when `n` rows are split evenly into `blocks`.
pub(crate) fn block_range(b: usize, n: usize, blocks: usize) -> Range<usize> {
    let base = n / blocks;
    let extra = n % blocks;
    let start = b * base + b.min(extra);
    start..start + base + usize::from(b < extra)
}

/// Calls `f(range, state)` for every block of rows, each with its own
/// state, in parallel when the work is large enough. `states` must hold
/// [`block_count`] entries; combine them in index order afterwards.
pub(crate) fn blocks<S, F>(states: &mut [S], n: usize, work_per_row: usize, f: F)
where
    S: Send,
    F: Fn(Range<usize>, &mut S) + Sync,
{
    let count = states.len();
    if count <= 1
        || n.saturating_mul(work_per_row.max(1)) < MIN_PARALLEL_WORK
        || looma::current_num_threads() <= 1
    {
        for (b, s) in states.iter_mut().enumerate() {
            f(block_range(b, n, count), s);
        }
        return;
    }
    states
        .par_iter_mut()
        .enumerate()
        .for_each(|(b, s)| f(block_range(b, n, count), s));
}

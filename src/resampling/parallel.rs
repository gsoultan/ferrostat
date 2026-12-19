//! Running resamples on several threads, through a runner the caller picks.

use std::sync::Mutex;

use crate::error::{invalid, Result, StatError};

/// Below this many drawn values (`n_resamples × sample size`) the `_par`
/// functions stay on the calling thread: waking other threads would cost
/// more than it saves.
pub const PARALLEL_MIN_WORK: usize = 1 << 15;

/// Something that can run a closure on several threads at once.
///
/// ferrostat has no dependencies, so it does not ship a thread pool. The
/// `_par` resampling functions take any runner that implements this
/// trait. [`Serial`] is the built-in single-threaded one. [`Looma`] (looma's global
/// pool) and `looma::ThreadPool` implement it too. Any other pool plugs in with a few lines:
///
/// ```ignore
/// struct MyPool;
/// impl ferrostat::resampling::Parallel for MyPool {
///     fn max_threads(&self) -> usize {
///         my_pool::current_num_threads()
///     }
///     fn broadcast(&self, f: &(dyn Fn(usize, usize) + Sync)) {
///         my_pool::broadcast(|ctx| f(ctx.index(), ctx.num_participants()));
///     }
/// }
/// ```
pub trait Parallel: Sync {
    /// The most participants [`broadcast`](Self::broadcast) will use.
    fn max_threads(&self) -> usize;

    /// Calls `f(index, count)` once for each `index` in `0..count`, possibly
    /// concurrently, and returns when every call has finished. `count` may
    /// be anything from 1 to [`max_threads`](Self::max_threads).
    fn broadcast(&self, f: &(dyn Fn(usize, usize) + Sync));
}

/// The built-in runner: everything on the calling thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Serial;

impl Parallel for Serial {
    fn max_threads(&self) -> usize {
        1
    }

    fn broadcast(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        f(0, 1);
    }
}

/// looma's global thread pool.
///
/// ```
/// use ferrostat::random::Rng;
/// use ferrostat::resampling::{bootstrap, bootstrap_par, BootstrapConfig, Looma, Workspace};
///
/// let data: Vec<f64> = (0..2000).map(|i| (i as f64).sin()).collect();
/// let mean = |s: &mut [f64]| s.iter().sum::<f64>() / s.len() as f64;
/// let cfg = BootstrapConfig::default();
/// let mut ws = Workspace::new();
/// let par = bootstrap_par(&data, mean, &cfg, &mut Rng::seed_from_u64(1), &mut ws, &Looma).unwrap();
/// let one = bootstrap(&data, mean, &cfg, &mut Rng::seed_from_u64(1), &mut ws).unwrap();
/// assert_eq!(par, one); // same bits, every core
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Looma;

impl Parallel for Looma {
    fn max_threads(&self) -> usize {
        looma::current_num_threads()
    }

    fn broadcast(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        looma::broadcast(|ctx| f(ctx.index(), ctx.num_participants()));
    }
}

/// A looma pool you built yourself, for example with a thread count
///.
impl Parallel for looma::ThreadPool {
    fn max_threads(&self) -> usize {
        self.num_threads()
    }

    fn broadcast(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        looma::ThreadPool::broadcast(self, |ctx| f(ctx.index(), ctx.num_participants()));
    }
}

/// Per-block scratch, kept in the [`Workspace`](super::Workspace) so a
/// parallel call allocates nothing once warmed up. Each block's buffer is
/// its resample scratch followed by its share of the output.
#[derive(Debug, Default)]
pub(super) struct Slot {
    buf: Vec<f64>,
    done: bool,
    error: Option<StatError>,
}

/// Fills `dist` by running `kernel(start, out, scratch)` on `k` disjoint
/// blocks of it, one per participant (or several per participant when the
/// runner offers fewer threads than asked). Because resample `i` always
/// draws from its own stream, the result does not depend on `k`.
pub(super) fn fill_blocks<K>(
    exec: &dyn Parallel,
    slots: &mut Vec<Mutex<Slot>>,
    scratch_len: usize,
    dist: &mut [f64],
    kernel: &K,
) -> Result<()>
where
    K: Fn(usize, &mut [f64], &mut [f64]) -> Result<()> + Sync,
{
    let total = dist.len();
    let k = exec.max_threads().clamp(1, total.max(1));
    let bounds = |blk: usize| {
        let at = |i: usize| ((i as u128 * total as u128) / k as u128) as usize;
        (at(blk), at(blk + 1))
    };
    if slots.len() < k {
        slots.resize_with(k, Mutex::default);
    }
    let chunk = total.div_ceil(k);
    for slot in slots.iter_mut().take(k) {
        let s = slot.get_mut().unwrap_or_else(|e| e.into_inner());
        if s.buf.len() < scratch_len + chunk {
            s.buf.resize(scratch_len + chunk, 0.0);
        }
        s.done = false;
        s.error = None;
    }
    let shared = slots.get(..k).unwrap_or(&[]);
    exec.broadcast(&|index, count| {
        let mut blk = index;
        while blk < k {
            if let Some(m) = shared.get(blk) {
                let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
                let (lo, hi) = bounds(blk);
                let (scratch, out) = s.buf.split_at_mut(scratch_len);
                let r = match out.get_mut(..hi - lo) {
                    Some(out) => kernel(lo, out, scratch),
                    None => Err(invalid("parallel block out of range")),
                };
                s.error = r.err();
                s.done = true;
            }
            blk += count.max(1);
        }
    });
    for (blk, slot) in slots.iter_mut().take(k).enumerate() {
        let s = slot.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = s.error {
            return Err(e);
        }
        if !s.done {
            return Err(invalid("the parallel runner skipped a participant"));
        }
        let (lo, hi) = bounds(blk);
        let src = s.buf.get(scratch_len..scratch_len + (hi - lo));
        match (dist.get_mut(lo..hi), src) {
            (Some(d), Some(src)) => d.copy_from_slice(src),
            _ => return Err(invalid("parallel block out of range")),
        }
    }
    Ok(())
}

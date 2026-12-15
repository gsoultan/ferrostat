//! Permutation tests.

use super::parallel::{fill_blocks, Parallel, PARALLEL_MIN_WORK};
use super::{grow, nan_statistic, Workspace};
use crate::error::{check_data, check_same_len, invalid, Result, StatError};
use crate::random::Rng;
use crate::Alternative;

/// Settings for the permutation tests. The default matches SciPy's: 9999
/// resamples, two-sided.
///
/// When the number of distinct rearrangements is at most `n_resamples`,
/// every one of them is enumerated and the test is exact, as in SciPy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PermutationConfig {
    /// Number of random rearrangements (at least 1).
    pub n_resamples: usize,
    /// The alternative hypothesis. [`Alternative::Greater`] asks whether
    /// the observed statistic is larger than under the null.
    pub alternative: Alternative,
}

impl Default for PermutationConfig {
    fn default() -> Self {
        Self {
            n_resamples: 9999,
            alternative: Alternative::TwoSided,
        }
    }
}

/// The result of a permutation test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PermutationResult {
    /// The statistic on the original data.
    pub statistic: f64,
    /// The p-value. Random tests count the observed arrangement in both
    /// numerator and denominator, `(k + 1)/(n + 1)`, so it is never 0.
    pub p_value: f64,
    /// Size of the null distribution, kept in
    /// [`Workspace::distribution`].
    pub null_size: usize,
    /// `true` when every rearrangement was enumerated.
    pub exact: bool,
}

/// A permutation test for two independent samples (SciPy's
/// `permutation_type="independent"`): the pooled values are reassigned at
/// random to groups of the original sizes.
///
/// `statistic(x, y)` receives the two groups as scratch slices it may
/// reorder.
///
/// ```
/// use ferrostat::descriptive::mean;
/// use ferrostat::random::Rng;
/// use ferrostat::resampling::{permutation_test_two_sample, PermutationConfig, Workspace};
///
/// let treated = [8.1, 9.4, 7.7, 10.2, 9.9, 8.8];
/// let control = [6.9, 7.2, 8.0, 6.5, 7.4, 7.0];
/// let diff = |x: &mut [f64], y: &mut [f64]| mean(x).unwrap_or(f64::NAN) - mean(y).unwrap_or(f64::NAN);
/// let mut ws = Workspace::new();
/// let t = permutation_test_two_sample(&treated, &control, diff, &PermutationConfig::default(), &mut Rng::seed_from_u64(5), &mut ws).unwrap();
/// assert!(t.exact); // C(12, 6) = 924 arrangements, all enumerated
/// assert!(t.p_value < 0.01);
/// ```
pub fn permutation_test_two_sample<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &PermutationConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
) -> Result<PermutationResult>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    two_sample_impl(x, y, statistic, config, rng, ws, None)
}

#[allow(clippy::too_many_arguments)]
fn two_sample_impl<F>(
    x: &[f64],
    y: &[f64],
    mut statistic: F,
    config: &PermutationConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    par: Option<&dyn RandomFill>,
) -> Result<PermutationResult>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    check_config(config)?;
    check_data(x)?;
    check_data(y)?;
    let (nx, n) = (x.len(), x.len() + y.len());
    let exact_size = binomial_at_most(n, nx, config.n_resamples);
    let null_size = exact_size.unwrap_or(config.n_resamples);
    grow(&mut ws.a, n);
    grow(&mut ws.dist, null_size);
    ws.dist_len = 0;
    let pool = ws.a.get_mut(..n).ok_or(StatError::EmptyInput)?;
    let dist = ws.dist.get_mut(..null_size).ok_or(StatError::EmptyInput)?;

    let observed = {
        load_pool(pool, x, y);
        let (px, py) = pool.split_at_mut(nx);
        checked(statistic(px, py))?
    };

    if exact_size.is_some() {
        // Every subset of `nx` positions, in lexicographic order.
        grow(&mut ws.idx, nx);
        let chosen = ws.idx.get_mut(..nx).ok_or(StatError::EmptyInput)?;
        for (i, c) in chosen.iter_mut().enumerate() {
            *c = i;
        }
        for slot in dist.iter_mut() {
            split_by_subset(x, y, chosen, pool);
            let (px, py) = pool.split_at_mut(nx);
            *slot = checked(statistic(px, py))?;
            if !next_combination(chosen, n) {
                break;
            }
        }
    } else {
        let key = rng.next_u64();
        match par {
            Some(p) => p.fill(Kind::TwoSample, x, y, key, dist, &mut ws.par)?,
            None => two_sample_block(x, y, key, 0, dist, pool, &mut statistic)?,
        }
    }
    ws.dist_len = null_size;
    Ok(finish(
        observed,
        dist,
        exact_size.is_some(),
        config.alternative,
    ))
}

/// A permutation test for paired samples (SciPy's
/// `permutation_type="samples"`): within each pair, the two values are
/// swapped or not at random. With a statistic of the differences
/// `x[i] − y[i]` this is a sign-flip test.
pub fn permutation_test_paired<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &PermutationConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
) -> Result<PermutationResult>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    paired_impl(x, y, statistic, config, rng, ws, None)
}

#[allow(clippy::too_many_arguments)]
fn paired_impl<F>(
    x: &[f64],
    y: &[f64],
    mut statistic: F,
    config: &PermutationConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    par: Option<&dyn RandomFill>,
) -> Result<PermutationResult>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    check_config(config)?;
    check_data(x)?;
    check_data(y)?;
    check_same_len(x, y)?;
    let n = x.len();
    let exact_size = (n < usize::BITS as usize)
        .then(|| 1usize << n)
        .filter(|&m| m <= config.n_resamples);
    let null_size = exact_size.unwrap_or(config.n_resamples);
    grow(&mut ws.a, n);
    grow(&mut ws.b, n);
    grow(&mut ws.dist, null_size);
    ws.dist_len = 0;
    let Workspace {
        a,
        b,
        dist,
        par: par_slots,
        ..
    } = &mut *ws;
    let a = a.get_mut(..n).ok_or(StatError::EmptyInput)?;
    let b = b.get_mut(..n).ok_or(StatError::EmptyInput)?;
    let dist = dist.get_mut(..null_size).ok_or(StatError::EmptyInput)?;

    a.copy_from_slice(x);
    b.copy_from_slice(y);
    let observed = checked(statistic(a, b))?;

    if exact_size.is_some() {
        for (mask, slot) in dist.iter_mut().enumerate() {
            a.copy_from_slice(x);
            b.copy_from_slice(y);
            for (i, (ai, bi)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
                if (mask >> i) & 1 == 1 {
                    std::mem::swap(ai, bi);
                }
            }
            *slot = checked(statistic(a, b))?;
        }
    } else {
        let key = rng.next_u64();
        match par {
            Some(p) => p.fill(Kind::Paired, x, y, key, dist, par_slots)?,
            None => paired_block(x, y, key, 0, dist, a, b, &mut statistic)?,
        }
    }
    ws.dist_len = null_size;
    let dist = ws.dist.get(..null_size).unwrap_or(&[]);
    Ok(finish(
        observed,
        dist,
        exact_size.is_some(),
        config.alternative,
    ))
}

/// A permutation test of association between paired observations (SciPy's
/// `permutation_type="pairings"`): `y` is shuffled against a fixed `x`,
/// breaking the pairing. Use it with a correlation statistic such as
/// [`pearson`](crate::descriptive::pearson) or
/// [`spearman`](crate::descriptive::spearman).
///
/// ```
/// use ferrostat::descriptive::pearson;
/// use ferrostat::random::Rng;
/// use ferrostat::resampling::{permutation_test_correlation, PermutationConfig, Workspace};
///
/// let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
/// let y = [1.3, 1.9, 3.4, 3.8, 5.5, 5.7, 7.4, 7.9, 9.2, 10.1];
/// let r = |a: &mut [f64], b: &mut [f64]| pearson(a, b).unwrap_or(f64::NAN);
/// let mut ws = Workspace::new();
/// let t = permutation_test_correlation(&x, &y, r, &PermutationConfig::default(), &mut Rng::seed_from_u64(11), &mut ws).unwrap();
/// assert!(t.p_value < 0.001);
/// ```
pub fn permutation_test_correlation<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &PermutationConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
) -> Result<PermutationResult>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    correlation_impl(x, y, statistic, config, rng, ws, None)
}

#[allow(clippy::too_many_arguments)]
fn correlation_impl<F>(
    x: &[f64],
    y: &[f64],
    mut statistic: F,
    config: &PermutationConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    par: Option<&dyn RandomFill>,
) -> Result<PermutationResult>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    check_config(config)?;
    check_data(x)?;
    check_data(y)?;
    check_same_len(x, y)?;
    let n = x.len();
    let exact_size = factorial_at_most(n, config.n_resamples);
    let null_size = exact_size.unwrap_or(config.n_resamples);
    grow(&mut ws.a, n);
    grow(&mut ws.b, n);
    grow(&mut ws.dist, null_size);
    ws.dist_len = 0;
    let Workspace {
        a,
        b,
        dist,
        idx,
        par: par_slots,
        ..
    } = &mut *ws;
    let a = a.get_mut(..n).ok_or(StatError::EmptyInput)?;
    let b = b.get_mut(..n).ok_or(StatError::EmptyInput)?;
    let dist = dist.get_mut(..null_size).ok_or(StatError::EmptyInput)?;

    a.copy_from_slice(x);
    b.copy_from_slice(y);
    let observed = checked(statistic(a, b))?;

    if exact_size.is_some() {
        // Heap's algorithm over an index permutation; `y` is gathered
        // through it so the statistic may reorder its scratch freely.
        grow(idx, 2 * n);
        let (perm, count) = idx.get_mut(..2 * n).unwrap_or(&mut []).split_at_mut(n);
        for (i, p) in perm.iter_mut().enumerate() {
            *p = i;
        }
        count.fill(0);
        let mut emitted = 0;
        let mut emit = |perm: &[usize], a: &mut [f64], b: &mut [f64]| -> Result<()> {
            a.copy_from_slice(x);
            for (bi, &p) in b.iter_mut().zip(perm) {
                *bi = y.get(p).copied().unwrap_or(0.0);
            }
            if let Some(slot) = dist.get_mut(emitted) {
                *slot = checked(statistic(a, b))?;
            }
            emitted += 1;
            Ok(())
        };
        emit(perm, a, b)?;
        let mut i = 1;
        while i < n {
            let c = count.get(i).copied().unwrap_or(i);
            if c < i {
                perm.swap(if i % 2 == 0 { 0 } else { c }, i);
                emit(perm, a, b)?;
                if let Some(ci) = count.get_mut(i) {
                    *ci += 1;
                }
                i = 1;
            } else {
                if let Some(ci) = count.get_mut(i) {
                    *ci = 0;
                }
                i += 1;
            }
        }
    } else {
        let key = rng.next_u64();
        match par {
            Some(p) => p.fill(Kind::Correlation, x, y, key, dist, par_slots)?,
            None => correlation_block(x, y, key, 0, dist, a, b, &mut statistic)?,
        }
    }
    ws.dist_len = null_size;
    let dist = ws.dist.get(..null_size).unwrap_or(&[]);
    Ok(finish(
        observed,
        dist,
        exact_size.is_some(),
        config.alternative,
    ))
}

/// Which random rearrangement a block draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    TwoSample,
    Paired,
    Correlation,
}

/// Null values for random reassignments `start..start + out.len()` of the
/// pooled `x` and `y` into groups of the original sizes.
#[inline]
fn two_sample_block<F>(
    x: &[f64],
    y: &[f64],
    key: u64,
    start: usize,
    out: &mut [f64],
    pool: &mut [f64],
    stat: &mut F,
) -> Result<()>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    let nx = x.len();
    for (i, slot) in out.iter_mut().enumerate() {
        let mut r = Rng::stream(key, (start + i) as u64);
        load_pool(pool, x, y);
        partial_shuffle(pool, nx, &mut r);
        let (px, py) = pool.split_at_mut(nx);
        *slot = checked(stat(px, py))?;
    }
    Ok(())
}

/// Null values for random within-pair swaps `start..start + out.len()`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn paired_block<F>(
    x: &[f64],
    y: &[f64],
    key: u64,
    start: usize,
    out: &mut [f64],
    a: &mut [f64],
    b: &mut [f64],
    stat: &mut F,
) -> Result<()>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    for (i, slot) in out.iter_mut().enumerate() {
        let mut r = Rng::stream(key, (start + i) as u64);
        a.copy_from_slice(x);
        b.copy_from_slice(y);
        for (ca, cb) in a.chunks_mut(64).zip(b.chunks_mut(64)) {
            let bits = r.next_u64();
            for (k, (ai, bi)) in ca.iter_mut().zip(cb.iter_mut()).enumerate() {
                // Branch-free conditional swap.
                let m = 0u64.wrapping_sub((bits >> k) & 1);
                let (ua, ub) = (ai.to_bits(), bi.to_bits());
                let d = (ua ^ ub) & m;
                *ai = f64::from_bits(ua ^ d);
                *bi = f64::from_bits(ub ^ d);
            }
        }
        *slot = checked(stat(a, b))?;
    }
    Ok(())
}

/// Null values for random re-pairings `start..start + out.len()`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn correlation_block<F>(
    x: &[f64],
    y: &[f64],
    key: u64,
    start: usize,
    out: &mut [f64],
    a: &mut [f64],
    b: &mut [f64],
    stat: &mut F,
) -> Result<()>
where
    F: FnMut(&mut [f64], &mut [f64]) -> f64,
{
    for (i, slot) in out.iter_mut().enumerate() {
        let mut r = Rng::stream(key, (start + i) as u64);
        a.copy_from_slice(x);
        b.copy_from_slice(y);
        r.shuffle(b);
        *slot = checked(stat(a, b))?;
    }
    Ok(())
}

/// Fills a random null distribution in parallel.
trait RandomFill {
    fn fill(
        &self,
        kind: Kind,
        x: &[f64],
        y: &[f64],
        key: u64,
        dist: &mut [f64],
        slots: &mut Vec<std::sync::Mutex<super::parallel::Slot>>,
    ) -> Result<()>;
}

struct ParPerm<'a, F> {
    exec: &'a dyn Parallel,
    stat: &'a F,
}

impl<F> RandomFill for ParPerm<'_, F>
where
    F: Fn(&mut [f64], &mut [f64]) -> f64 + Sync,
{
    fn fill(
        &self,
        kind: Kind,
        x: &[f64],
        y: &[f64],
        key: u64,
        dist: &mut [f64],
        slots: &mut Vec<std::sync::Mutex<super::parallel::Slot>>,
    ) -> Result<()> {
        let (nx, ny) = (x.len(), y.len());
        let kernel = |start: usize, out: &mut [f64], scratch: &mut [f64]| {
            let mut stat = |p: &mut [f64], q: &mut [f64]| (self.stat)(p, q);
            match kind {
                Kind::TwoSample => two_sample_block(x, y, key, start, out, scratch, &mut stat),
                Kind::Paired => {
                    let (a, b) = scratch.split_at_mut(nx);
                    paired_block(x, y, key, start, out, a, b, &mut stat)
                }
                Kind::Correlation => {
                    let (a, b) = scratch.split_at_mut(nx);
                    correlation_block(x, y, key, start, out, a, b, &mut stat)
                }
            }
        };
        fill_blocks(self.exec, slots, nx + ny, dist, &kernel)
    }
}

/// Whether the parallel path is worth taking: more than one thread, a
/// random (not exact) test, and enough work to pay for waking threads.
fn parallel_fill<'a, F>(
    exec: &'a dyn Parallel,
    stat: &'a F,
    config: &PermutationConfig,
    n: usize,
) -> Option<ParPerm<'a, F>> {
    (exec.max_threads() > 1 && config.n_resamples.saturating_mul(n) >= PARALLEL_MIN_WORK)
        .then_some(ParPerm { exec, stat })
}

/// [`permutation_test_two_sample`] with the random rearrangements spread
/// over the threads of `exec`.
///
/// Bit-identical to the serial function with the same seed, for any thread
/// count. Exact tests, and jobs below [`PARALLEL_MIN_WORK`] drawn values,
/// run on the calling thread. After the first call of a given size and
/// thread count, calls never allocate.
pub fn permutation_test_two_sample_par<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &PermutationConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    exec: &dyn Parallel,
) -> Result<PermutationResult>
where
    F: Fn(&mut [f64], &mut [f64]) -> f64 + Sync,
{
    let par = parallel_fill(exec, &statistic, config, x.len() + y.len());
    let par = par.as_ref().map(|p| p as &dyn RandomFill);
    two_sample_impl(x, y, |a, b| statistic(a, b), config, rng, ws, par)
}

/// [`permutation_test_paired`] on several threads; see
/// [`permutation_test_two_sample_par`].
pub fn permutation_test_paired_par<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &PermutationConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    exec: &dyn Parallel,
) -> Result<PermutationResult>
where
    F: Fn(&mut [f64], &mut [f64]) -> f64 + Sync,
{
    let par = parallel_fill(exec, &statistic, config, 2 * x.len());
    let par = par.as_ref().map(|p| p as &dyn RandomFill);
    paired_impl(x, y, |a, b| statistic(a, b), config, rng, ws, par)
}

/// [`permutation_test_correlation`] on several threads; see
/// [`permutation_test_two_sample_par`].
pub fn permutation_test_correlation_par<F>(
    x: &[f64],
    y: &[f64],
    statistic: F,
    config: &PermutationConfig,
    rng: &mut Rng,
    ws: &mut Workspace,
    exec: &dyn Parallel,
) -> Result<PermutationResult>
where
    F: Fn(&mut [f64], &mut [f64]) -> f64 + Sync,
{
    let par = parallel_fill(exec, &statistic, config, 2 * x.len());
    let par = par.as_ref().map(|p| p as &dyn RandomFill);
    correlation_impl(x, y, |a, b| statistic(a, b), config, rng, ws, par)
}

fn check_config(config: &PermutationConfig) -> Result<()> {
    if config.n_resamples == 0 {
        return Err(invalid("permutation test needs n_resamples >= 1"));
    }
    Ok(())
}

#[inline]
fn checked(v: f64) -> Result<f64> {
    if v.is_nan() {
        Err(nan_statistic())
    } else {
        Ok(v)
    }
}

/// `x` then `y` into `pool`.
#[inline]
fn load_pool(pool: &mut [f64], x: &[f64], y: &[f64]) {
    let (px, py) = pool.split_at_mut(x.len().min(pool.len()));
    px.copy_from_slice(x);
    if py.len() == y.len() {
        py.copy_from_slice(y);
    }
}

/// Moves a uniformly random subset of `k` values to the front of `pool`
/// (or, when the back group is smaller, of `n − k` values to the back),
/// spending one random draw per value of the smaller group.
#[inline]
fn partial_shuffle(pool: &mut [f64], k: usize, r: &mut Rng) {
    let n = pool.len();
    if k <= n - k {
        for i in 0..k {
            let j = i + r.below_unchecked((n - i) as u64) as usize;
            pool.swap(i, j);
        }
    } else {
        for i in (k..n).rev() {
            let j = r.below_unchecked(i as u64 + 1) as usize;
            pool.swap(i, j);
        }
    }
}

/// Writes the pooled values at the sorted positions `chosen` to the front
/// of `pool`, and the rest, in order, to the back.
#[inline]
fn split_by_subset(x: &[f64], y: &[f64], chosen: &[usize], pool: &mut [f64]) {
    let (mut front, mut back) = (0, chosen.len());
    let mut next = chosen.iter().copied().peekable();
    for (j, &v) in x.iter().chain(y).enumerate() {
        let slot = if next.peek() == Some(&j) {
            next.next();
            front += 1;
            front - 1
        } else {
            back += 1;
            back - 1
        };
        if let Some(s) = pool.get_mut(slot) {
            *s = v;
        }
    }
}

/// Advances `c` (a sorted `k`-subset of `0..n`) to the next subset in
/// lexicographic order; `false` after the last one.
#[inline]
fn next_combination(c: &mut [usize], n: usize) -> bool {
    let k = c.len();
    let mut i = k;
    while i > 0 {
        i -= 1;
        let limit = n - k + i;
        if let Some(ci) = c.get(i).copied() {
            if ci < limit {
                let mut v = ci;
                for cj in c.iter_mut().skip(i) {
                    v += 1;
                    *cj = v;
                }
                return true;
            }
        }
    }
    false
}

/// `C(n, k)` if it is at most `limit`.
fn binomial_at_most(n: usize, k: usize, limit: usize) -> Option<usize> {
    let k = k.min(n - k);
    let mut c: u128 = 1;
    for i in 1..=k {
        c = c * (n - k + i) as u128 / i as u128;
        if c > limit as u128 {
            return None;
        }
    }
    usize::try_from(c).ok()
}

/// `n!` if it is at most `limit`.
fn factorial_at_most(n: usize, limit: usize) -> Option<usize> {
    let mut f: usize = 1;
    for i in 2..=n {
        f = f.checked_mul(i).filter(|&f| f <= limit)?;
    }
    Some(f).filter(|&f| f <= limit)
}

/// The p-value, following `scipy.stats.permutation_test`: comparisons
/// allow a relative tolerance of `100 ε` so that rearrangements giving the
/// observed statistic up to rounding count as ties.
fn finish(observed: f64, null: &[f64], exact: bool, alternative: Alternative) -> PermutationResult {
    let gamma = (observed * (100.0 * f64::EPSILON)).abs();
    let adjust = if exact { 0.0 } else { 1.0 };
    let total = null.len() as f64 + adjust;
    let less = || {
        let k = null.iter().filter(|&&v| v <= observed + gamma).count();
        (k as f64 + adjust) / total
    };
    let greater = || {
        let k = null.iter().filter(|&&v| v >= observed - gamma).count();
        (k as f64 + adjust) / total
    };
    let p_value = match alternative {
        Alternative::Less => less(),
        Alternative::Greater => greater(),
        Alternative::TwoSided => (2.0 * less().min(greater())).min(1.0),
    };
    PermutationResult {
        statistic: observed,
        p_value,
        null_size: null.len(),
        exact,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combinations_enumerate_all() {
        let mut c = [0, 1, 2];
        let mut count = 1;
        while next_combination(&mut c, 6) {
            assert!(c.windows(2).all(|w| w[0] < w[1]));
            count += 1;
        }
        assert_eq!(count, 20);
        assert_eq!(binomial_at_most(6, 3, 100), Some(20));
        assert_eq!(binomial_at_most(40, 20, 1_000_000), None);
        assert_eq!(factorial_at_most(5, 200), Some(120));
        assert_eq!(factorial_at_most(6, 200), None);
        assert_eq!(factorial_at_most(1, 1), Some(1));
    }
}

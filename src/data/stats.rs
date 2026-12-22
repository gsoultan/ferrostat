use super::stream::{chunk_rows, guard};
use super::{Rows, Source};
use crate::error::{Result, StatError};
use std::sync::mpsc::sync_channel;

/// Statistics of every feature of a source.
#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    /// The number of examples.
    pub rows: u64,
    /// Means.
    pub mean: Vec<f32>,
    /// Standard deviations, of the population.
    pub std: Vec<f32>,
    /// Smallest values.
    pub min: Vec<f32>,
    /// Largest values.
    pub max: Vec<f32>,
}

/// The count, means, sums of squared deviations and ranges of examples.
struct Moments {
    n: u64,
    mean: Vec<f64>,
    m2: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl Moments {
    fn new(f: usize) -> Self {
        Self {
            n: 0,
            mean: vec![0.0; f],
            m2: vec![0.0; f],
            lo: vec![f64::INFINITY; f],
            hi: vec![f64::NEG_INFINITY; f],
        }
    }

    fn reset(&mut self) {
        self.n = 0;
        self.lo.fill(f64::INFINITY);
        self.hi.fill(f64::NEG_INFINITY);
    }

    /// Adds the examples of `x`, by way of `sums`.
    fn add(&mut self, x: &[f32], sums: &mut (Vec<f64>, Vec<f64>)) {
        let f = self.mean.len();
        let (mean, m2) = sums;
        mean.fill(0.0);
        m2.fill(0.0);
        for row in x.chunks_exact(f) {
            for (((&v, s), lo), hi) in row
                .iter()
                .zip(&mut *mean)
                .zip(&mut self.lo)
                .zip(&mut self.hi)
            {
                let v = f64::from(v);
                *s += v;
                // A NaN stays.
                *lo = if v < *lo || v.is_nan() { v } else { *lo };
                *hi = if v > *hi || v.is_nan() { v } else { *hi };
            }
        }
        let n = x.len() / f;
        for m in &mut *mean {
            *m /= n as f64;
        }
        for row in x.chunks_exact(f) {
            for ((&v, m), s) in row.iter().zip(&*mean).zip(&mut *m2) {
                let d = f64::from(v) - m;
                *s += d * d;
            }
        }
        self.combine(n as u64, mean, m2);
    }

    /// Adds `n` examples of these means and sums, by Chan's formula.
    fn combine(&mut self, n: u64, mean: &[f64], m2: &[f64]) {
        if self.n == 0 {
            self.n = n;
            self.mean.copy_from_slice(mean);
            self.m2.copy_from_slice(m2);
            return;
        }
        let (a, b) = (self.n as f64, n as f64);
        let total = a + b;
        for (((m, s), &om), &os) in self.mean.iter_mut().zip(&mut self.m2).zip(mean).zip(m2) {
            let d = om - *m;
            *m += d * b / total;
            *s += os + d * d * a * b / total;
        }
        self.n += n;
    }

    fn merge(&mut self, o: &Self) {
        if o.n == 0 {
            return;
        }
        for (a, &b) in self.lo.iter_mut().zip(&o.lo) {
            *a = if b < *a || b.is_nan() { b } else { *a };
        }
        for (a, &b) in self.hi.iter_mut().zip(&o.hi) {
            *a = if b > *a || b.is_nan() { b } else { *a };
        }
        self.combine(o.n, &o.mean, &o.m2);
    }
}

impl Stats {
    /// Reads every shard of `source` once, `threads` of them at a time,
    /// each through a buffer of up to 4 MiB. The result does not depend on
    /// how many.
    ///
    /// # Errors
    ///
    /// The error of the first shard that cannot be read,
    /// [`StatError::EmptyInput`] if there are no examples.
    pub fn of<S: Source>(source: &S, threads: usize) -> Result<Self> {
        let (shards, f) = (source.shards(), source.features());
        if shards == 0 || f == 0 {
            return Err(StatError::EmptyInput);
        }
        let threads = threads.clamp(1, shards);
        let mut total = Moments::new(f);
        std::thread::scope(|scope| -> Result<()> {
            // Thread t reads shards t, t + threads, ..., and has the
            // moments of one of them to work on while another is merged.
            let mut from = Vec::with_capacity(threads);
            for t in 0..threads {
                let (to, done) = sync_channel::<Result<Moments>>(2);
                let (back, spare) = sync_channel::<Moments>(2);
                for _ in 0..2 {
                    let _ = back.send(Moments::new(f));
                }
                std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut rows = S::Rows::default();
                    let most = chunk_rows(f);
                    let (mut x, mut y) = (vec![0.0; most * f], vec![0.0; most]);
                    let mut sums = (vec![0.0; f], vec![0.0; f]);
                    for shard in (t..shards).step_by(threads) {
                        let Ok(mut m) = spare.recv() else { return };
                        m.reset();
                        let r = guard(|| {
                            source.open(shard, &mut rows)?;
                            loop {
                                let n = rows.read(&mut x, &mut y)?;
                                if n == 0 {
                                    return Ok(());
                                }
                                let x = x.get(..n * f).ok_or(super::stream::ROWS)?;
                                m.add(x, &mut sums);
                            }
                        });
                        let failed = r.is_err();
                        if to.send(r.map(|()| m)).is_err() || failed {
                            return;
                        }
                    }
                })?;
                from.push((done, back));
            }
            for shard in 0..shards {
                let (done, back) = &from[shard % threads];
                let m = done.recv().map_err(|_| super::stream::GONE)??;
                total.merge(&m);
                let _ = back.send(m);
            }
            Ok(())
        })?;
        if total.n == 0 {
            return Err(StatError::EmptyInput);
        }
        let single = |v: &[f64]| v.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let n = total.n as f64;
        Ok(Self {
            rows: total.n,
            std: total.m2.iter().map(|m| (m / n).sqrt() as f32).collect(),
            mean: single(&total.mean),
            min: single(&total.lo),
            max: single(&total.hi),
        })
    }
}

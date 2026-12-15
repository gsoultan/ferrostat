//! Frequency tables, histograms and entropy.

use super::{iqr, kernels, pstd_dev};
use crate::error::{check_data, invalid, Result, StatError};

/// Automatic bin rules may not produce more bins than this (2²⁴). Data with
/// an enormous range relative to its spread would otherwise ask for an
/// unbounded allocation; pass [`BinRule::Count`] to choose explicitly.
pub const MAX_AUTO_BINS: usize = 1 << 24;

/// Each distinct value with its count, in increasing order of value.
pub fn frequency_table(data: &[f64]) -> Result<Vec<(f64, usize)>> {
    check_data(data)?;
    kernels::with_scratch(data, |buf| {
        kernels::sort(buf);
        let mut table: Vec<(f64, usize)> = Vec::new();
        for group in buf.chunk_by(|a, b| a == b) {
            if let Some(&v) = group.first() {
                table.push((v, group.len()));
            }
        }
        Ok(table)
    })
}

/// Running totals of `counts`.
pub fn cumulative_frequency(counts: &[usize]) -> Vec<usize> {
    counts
        .iter()
        .scan(0usize, |acc, &c| {
            *acc += c;
            Some(*acc)
        })
        .collect()
}

/// Shannon entropy of a discrete distribution, `−Σ p ln p`.
///
/// `weights` may be probabilities or raw counts; they are normalized to sum
/// to one first (as SciPy's `stats.entropy`). `base` picks the logarithm:
/// `None` for nats, `Some(2.0)` for bits.
pub fn entropy(weights: &[f64], base: Option<f64>) -> Result<f64> {
    check_data(weights)?;
    if weights.iter().any(|w| *w < 0.0 || !w.is_finite()) {
        return Err(invalid("entropy weights must be finite and non-negative"));
    }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return Err(invalid("entropy weights must not all be zero"));
    }
    let h: f64 = weights
        .iter()
        .filter(|&&w| w > 0.0)
        .map(|&w| {
            let p = w / total;
            -p * p.ln()
        })
        .sum();
    match base {
        None => Ok(h),
        Some(b) if b > 0.0 && b != 1.0 => Ok(h / b.ln()),
        Some(_) => Err(invalid("entropy base must be > 0 and != 1")),
    }
}

/// How to choose histogram bins. The automatic rules match NumPy's
/// `histogram_bin_edges(bins=…)`.
#[derive(Debug, Clone, PartialEq)]
pub enum BinRule {
    /// A fixed number of equal-width bins.
    Count(usize),
    /// Sturges' rule, `⌈log₂ n⌉ + 1` bins. Good for small, roughly normal data.
    Sturges,
    /// Scott's rule, bin width `≈ 3.49 σ n^{-1/3}`.
    Scott,
    /// The Freedman–Diaconis rule, bin width `2 IQR n^{-1/3}`, which is robust
    /// to outliers.
    FreedmanDiaconis,
    /// Explicit, strictly increasing bin edges.
    Edges(Vec<f64>),
}

/// A histogram: `counts[i]` values fall in `[edges[i], edges[i+1])`, except
/// that the last bin also includes its right edge.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    /// Bin edges, one more than the number of bins.
    pub edges: Vec<f64>,
    /// Count of values in each bin.
    pub counts: Vec<usize>,
}

impl Histogram {
    /// Running totals of the counts.
    pub fn cumulative(&self) -> Vec<usize> {
        cumulative_frequency(&self.counts)
    }

    /// Density per bin, normalized so the histogram integrates to one.
    pub fn density(&self) -> Vec<f64> {
        let total: usize = self.counts.iter().sum();
        self.counts
            .iter()
            .zip(self.edges.windows(2))
            .map(|(&c, e)| match e {
                [lo, hi] => c as f64 / (total as f64 * (hi - lo)),
                _ => f64::NAN,
            })
            .collect()
    }
}

/// Allocates a zeroed `Vec` of `len` elements, reporting failure instead of
/// aborting the process.
fn try_zeroed<T: Clone + Default>(len: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| invalid("too many histogram bins to allocate"))?;
    v.resize(len, T::default());
    Ok(v)
}

/// Bins `data` according to `rule`.
///
/// With [`BinRule::Edges`], values outside the edges are ignored.
/// Equal-width bins (every rule except `Edges`) are located by arithmetic
/// in `O(1)` per value; explicit edges by binary search. Fails instead of
/// aborting if the bins cannot be allocated, and automatic rules are capped
/// at [`MAX_AUTO_BINS`].
pub fn histogram(data: &[f64], rule: BinRule) -> Result<Histogram> {
    let (lo, hi) = kernels::checked_min_max(data)?;
    if lo.is_infinite() || hi.is_infinite() {
        return Err(invalid("histogram data must be finite"));
    }
    let (edges, uniform) = match rule {
        BinRule::Edges(e) => {
            if e.len() < 2 {
                return Err(StatError::NotEnoughData {
                    needed: 2,
                    got: e.len(),
                });
            }
            if e.iter().any(|x| !x.is_finite())
                || e.windows(2).any(|w| !matches!(w, [a, b] if a < b))
            {
                return Err(invalid("bin edges must be finite and strictly increasing"));
            }
            (e, false)
        }
        rule => {
            let (first, last) = if lo == hi {
                (lo - 0.5, hi + 0.5)
            } else {
                (lo, hi)
            };
            let n = data.len() as f64;
            let ptp = hi - lo;
            let width = |w: f64| -> Result<usize> {
                if !(w > 0.0) {
                    return Ok(1);
                }
                let bins = (ptp / w).ceil();
                if !(bins <= MAX_AUTO_BINS as f64) {
                    return Err(invalid(
                        "automatic bin rule asks for too many bins; use BinRule::Count",
                    ));
                }
                Ok((bins as usize).max(1))
            };
            let bins = match rule {
                BinRule::Count(0) => return Err(invalid("bin count must be >= 1")),
                BinRule::Count(k) => k,
                BinRule::Sturges => width(ptp / (n.log2() + 1.0))?,
                BinRule::Scott => {
                    width((24.0 * std::f64::consts::PI.sqrt() / n).cbrt() * pstd_dev(data)?)?
                }
                BinRule::FreedmanDiaconis => width(2.0 * iqr(data)? / n.cbrt())?,
                // Explicit edges are handled by the outer match.
                BinRule::Edges(_) => return Err(invalid("unexpected bin rule")),
            };
            let len = bins
                .checked_add(1)
                .ok_or(invalid("too many histogram bins to allocate"))?;
            let mut edges: Vec<f64> = try_zeroed(len)?;
            for (i, e) in edges.iter_mut().enumerate() {
                *e = if i == bins {
                    last
                } else {
                    first + (last - first) * i as f64 / bins as f64
                };
            }
            (edges, true)
        }
    };
    let bins = edges.len() - 1;
    let mut counts: Vec<usize> = try_zeroed(bins)?;
    let (Some(&first), Some(&last)) = (edges.first(), edges.last()) else {
        return Err(StatError::EmptyInput);
    };
    let scale = bins as f64 / (last - first);
    for &x in data {
        if x < first || x > last {
            continue;
        }
        let idx = if uniform {
            bin_uniform(&edges, x, first, scale, bins)
        } else {
            // Binary search; the last bin is closed on the right.
            edges
                .partition_point(|&e| e <= x)
                .saturating_sub(1)
                .min(bins - 1)
        };
        if let Some(c) = counts.get_mut(idx) {
            *c += 1;
        }
    }
    Ok(Histogram { edges, counts })
}

/// Bin of `x` among equal-width `edges`: computed directly, then nudged by
/// at most one bin so the result agrees exactly with comparing against the
/// stored edges (as the binary search would).
#[inline]
fn bin_uniform(edges: &[f64], x: f64, first: f64, scale: f64, bins: usize) -> usize {
    let guess = ((x - first) * scale) as usize;
    let mut idx = guess.min(bins - 1);
    if edges.get(idx).is_some_and(|&e| x < e) {
        idx = idx.saturating_sub(1);
    } else if idx + 1 < bins && edges.get(idx + 1).is_some_and(|&e| x >= e) {
        idx += 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_and_entropy() {
        let t = frequency_table(&[3.0, 1.0, 3.0, 2.0, 3.0]).unwrap();
        assert_eq!(t, vec![(1.0, 1), (2.0, 1), (3.0, 3)]);
        assert!((entropy(&[1.0, 1.0], Some(2.0)).unwrap() - 1.0).abs() < 1e-15);
        assert!(entropy(&[-1.0, 1.0], None).is_err());
        assert_eq!(cumulative_frequency(&[1, 2, 3]), vec![1, 3, 6]);
    }

    #[test]
    fn histogram_edges() {
        let h = histogram(&[1.0, 2.0, 2.0, 3.0, 4.0], BinRule::Count(3)).unwrap();
        assert_eq!(h.counts, vec![1, 2, 2]);
        assert_eq!(h.counts.iter().sum::<usize>(), 5);
        let h = histogram(&[0.5, 1.5, 9.0], BinRule::Edges(vec![0.0, 1.0, 2.0])).unwrap();
        assert_eq!(h.counts, vec![1, 1]);
        let h = histogram(&[5.0, 5.0], BinRule::Sturges).unwrap();
        assert_eq!(h.edges, vec![4.5, 5.5]);
        let d: f64 = h.density().iter().sum();
        assert!((d - 1.0).abs() < 1e-12);
    }
}

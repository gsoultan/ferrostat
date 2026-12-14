//! Frequency tables, histograms and entropy.

use super::{iqr, pstd_dev, sorted};
use crate::error::{check_data, invalid, Result, StatError};

/// Each distinct value with its count, in increasing order of value.
pub fn frequency_table(data: &[f64]) -> Result<Vec<(f64, usize)>> {
    check_data(data)?;
    let s = sorted(data);
    let mut table: Vec<(f64, usize)> = Vec::new();
    for x in s {
        match table.last_mut() {
            Some((v, c)) if *v == x => *c += 1,
            _ => table.push((x, 1)),
        }
    }
    Ok(table)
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
            .map(|(&c, e)| c as f64 / (total as f64 * (e[1] - e[0])))
            .collect()
    }
}

/// Bins `data` according to `rule`.
///
/// With [`BinRule::Edges`], values outside the edges are ignored.
pub fn histogram(data: &[f64], rule: BinRule) -> Result<Histogram> {
    check_data(data)?;
    if data.iter().any(|x| x.is_infinite()) {
        return Err(invalid("histogram data must be finite"));
    }
    let edges = match rule {
        BinRule::Edges(e) => {
            if e.len() < 2 {
                return Err(StatError::NotEnoughData {
                    needed: 2,
                    got: e.len(),
                });
            }
            if e.iter().any(|x| !x.is_finite()) || e.windows(2).any(|w| w[0] >= w[1]) {
                return Err(invalid("bin edges must be finite and strictly increasing"));
            }
            e
        }
        rule => {
            let lo = data.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (first, last) = if lo == hi {
                (lo - 0.5, hi + 0.5)
            } else {
                (lo, hi)
            };
            let n = data.len() as f64;
            let ptp = hi - lo;
            let width = |w: f64| -> usize {
                if w > 0.0 {
                    ((ptp / w).ceil() as usize).max(1)
                } else {
                    1
                }
            };
            let bins = match rule {
                BinRule::Count(0) => return Err(invalid("bin count must be >= 1")),
                BinRule::Count(k) => k,
                BinRule::Sturges => width(ptp / (n.log2() + 1.0)),
                BinRule::Scott => {
                    width((24.0 * std::f64::consts::PI.sqrt() / n).cbrt() * pstd_dev(data)?)
                }
                BinRule::FreedmanDiaconis => width(2.0 * iqr(data)? / n.cbrt()),
                BinRule::Edges(_) => unreachable!("handled above"),
            };
            (0..=bins)
                .map(|i| {
                    if i == bins {
                        last
                    } else {
                        first + (last - first) * i as f64 / bins as f64
                    }
                })
                .collect()
        }
    };
    let bins = edges.len() - 1;
    let (first, last) = (edges[0], edges[bins]);
    let mut counts = vec![0usize; bins];
    for &x in data {
        if x < first || x > last {
            continue;
        }
        // Binary search on the edges; the last bin is closed on the right.
        let idx = edges
            .partition_point(|&e| e <= x)
            .saturating_sub(1)
            .min(bins - 1);
        counts[idx] += 1;
    }
    Ok(Histogram { edges, counts })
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

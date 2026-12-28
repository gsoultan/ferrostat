//! Principal component analysis.

use super::moments::{column_means, scatter};
use super::{check_out, check_predict, check_train, par, Transform};
use crate::error::{Result, StatError};
use crate::linalg::{Matrix, SymmetricEigen};
use crate::ml::saved::{Builder, Describe, Restore, Tables, DAMAGED};
use crate::model::Model;
use mim::Opcode;

/// How many components to keep.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Keep {
    All,
    Count(usize),
    Variance(f64),
}

/// Principal component analysis, like scikit-learn's `PCA`: the directions
/// of largest variance of the centred data, from the eigendecomposition of
/// the covariance matrix (computed in parallel, then cyclic Jacobi).
///
/// Component signs follow scikit-learn: the entry of largest magnitude in
/// each component is positive.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{Pca, Transform};
///
/// // Points on the line y = 2x: one component explains everything.
/// let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![2.0, 4.0], vec![3.0, 6.0], vec![4.0, 8.0]]).unwrap();
/// let p = Pca::new(1).fit(&x).unwrap();
/// assert!((p.explained_variance_ratio()[0] - 1.0).abs() < 1e-12);
/// let z = p.transform(&x).unwrap();
/// assert!((z[(3, 0)] - z[(0, 0)] - 3.0 * 5f64.sqrt()).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pca {
    keep: Keep,
    whiten: bool,
}

impl Pca {
    /// Keeps the first `k` components.
    pub fn new(k: usize) -> Self {
        Self {
            keep: Keep::Count(k),
            whiten: false,
        }
    }

    /// Keeps every component (`min(n, d)` of them).
    pub fn all() -> Self {
        Self {
            keep: Keep::All,
            whiten: false,
        }
    }

    /// Keeps the fewest components whose explained variance ratios sum to
    /// more than `fraction`, in `(0, 1)` (scikit-learn's float
    /// `n_components`).
    pub fn variance(fraction: f64) -> Self {
        Self {
            keep: Keep::Variance(fraction),
            whiten: false,
        }
    }

    /// Scales each component's scores to unit variance.
    pub fn whiten(mut self, on: bool) -> Self {
        self.whiten = on;
        self
    }

    /// Fits the components to the rows of `x` (at least two rows).
    pub fn fit(&self, x: &Matrix) -> Result<FittedPca> {
        check_train(x)?;
        let (n, d) = x.shape();
        if n < 2 {
            return Err(StatError::NotEnoughData { needed: 2, got: n });
        }
        let max = n.min(d);
        let mean = column_means(x)?;
        let s = scatter(x, &mean)?;
        let eig = SymmetricEigen::new(&s)?;
        let scale = 1.0 / (n - 1) as f64;
        let ev: Vec<f64> = eig
            .eigenvalues
            .iter()
            .map(|&l| l.max(0.0) * scale)
            .collect();
        let total: f64 = ev.iter().sum();
        let ratio: Vec<f64> = ev
            .iter()
            .map(|&v| if total > 0.0 { v / total } else { 0.0 })
            .collect();
        let k = match self.keep {
            Keep::All => max,
            Keep::Count(k) => {
                if k == 0 || k > max {
                    return Err(StatError::InvalidParameter(
                        "n_components must be between 1 and min(rows, columns)",
                    ));
                }
                k
            }
            Keep::Variance(f) => {
                if !(f > 0.0 && f < 1.0) {
                    return Err(StatError::InvalidParameter(
                        "variance fraction must be in (0, 1)",
                    ));
                }
                let mut sum = 0.0;
                let mut k = max;
                for (i, r) in ratio.iter().take(max).enumerate() {
                    sum += r;
                    if sum > f {
                        k = i + 1;
                        break;
                    }
                }
                k
            }
        };
        let mut components = Matrix::try_zeros(k, d)?;
        for c in 0..k {
            let row = components.row_mut(c);
            for (j, v) in row.iter_mut().enumerate() {
                *v = eig.eigenvectors[(j, c)];
            }
            // The largest entry, by magnitude, is positive (first on ties).
            let mut big = 0;
            for j in 0..d {
                if row[j].abs() > row[big].abs() {
                    big = j;
                }
            }
            if row[big] < 0.0 {
                row.iter_mut().for_each(|v| *v = -*v);
            }
        }
        let noise = if k < max {
            ev[k..max].iter().sum::<f64>() / (max - k) as f64
        } else {
            0.0
        };
        Ok(FittedPca {
            mean,
            components,
            singular_values: ev[..k]
                .iter()
                .map(|v| (v * (n - 1) as f64).sqrt())
                .collect(),
            explained_variance: ev[..k].to_vec(),
            explained_variance_ratio: ratio[..k].to_vec(),
            noise_variance: noise,
            whiten: self.whiten,
        })
    }
}

/// A fitted [`Pca`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedPca {
    mean: Vec<f64>,
    components: Matrix,
    explained_variance: Vec<f64>,
    explained_variance_ratio: Vec<f64>,
    singular_values: Vec<f64>,
    noise_variance: f64,
    whiten: bool,
}

impl FittedPca {
    /// The principal axes, one per row, unit length, by decreasing variance.
    pub fn components(&self) -> &Matrix {
        &self.components
    }

    /// The column means removed before projecting.
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// The variance along each component (sample variance, `n − 1`).
    pub fn explained_variance(&self) -> &[f64] {
        &self.explained_variance
    }

    /// Each component's share of the total variance.
    pub fn explained_variance_ratio(&self) -> &[f64] {
        &self.explained_variance_ratio
    }

    /// The singular values of the centred data for the kept components.
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    /// The mean variance of the dropped components (probabilistic PCA's
    /// noise variance); 0 when every component is kept.
    pub fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Maps scores back to the original space (the inverse of
    /// [`Transform::transform_into`]), writing `z.rows() × d` into `out`.
    /// Never allocates.
    pub fn inverse_transform_into(&self, z: &Matrix, out: &mut Matrix) -> Result<()> {
        let (k, d) = self.components.shape();
        check_predict(z, k)?;
        check_out(out, z.rows(), d)?;
        par::rows(out.as_mut_slice(), d, k * d, |first, block| {
            for (j, o) in block.chunks_exact_mut(d).enumerate() {
                o.copy_from_slice(&self.mean);
                for (c, &s) in z.row(first + j).iter().enumerate() {
                    let s = if self.whiten {
                        s * self.explained_variance[c].sqrt()
                    } else {
                        s
                    };
                    for (v, w) in o.iter_mut().zip(self.components.row(c)) {
                        *v += s * w;
                    }
                }
            }
        });
        Ok(())
    }

    /// The original-space rows for scores `z`.
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        let mut out = Matrix::try_zeros(z.rows(), self.components.cols())?;
        self.inverse_transform_into(z, &mut out)?;
        Ok(out)
    }
}

/// A file's output is the scores, `[rows, components]`.
impl Describe for FittedPca {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let (k, d) = self.components.shape();
        b.own();
        b.shape(format!(
            r#"{{"Features":{d},"Components":{k},"Whiten":{},"Noise":{}}}"#,
            self.whiten, self.noise_variance
        ));
        let x = b.input(d)?;
        let mean = b.floats("Mean", &[1, d], self.mean.iter().copied())?;
        let table = b.floats("Axes", &[k, d], self.components.as_slice().iter().copied())?;
        b.keep("Variance", &[k], self.explained_variance.iter().copied());
        b.keep("Share", &[k], self.explained_variance_ratio.iter().copied());
        b.keep("Singular", &[k], self.singular_values.iter().copied());
        let x = b.less(x, mean)?;
        let mut y = b.product_turned(x, table)?;
        if self.whiten {
            let by = |v: &f64| if *v > 0.0 { 1.0 / v.sqrt() } else { 0.0 };
            let by = b.floats("Whiten", &[1, k], self.explained_variance.iter().map(by))?;
            y = b.two(Opcode::MUL, y, by)?;
        }
        b.output("output", y)
    }
}

impl Restore for FittedPca {
    fn restore(model: &Model) -> Result<Self> {
        let t = Tables::of(model, "Axes")?;
        let (k, d) = (t.size("Components")?, t.size("Features")?);
        if k == 0 || d == 0 {
            return Err(DAMAGED);
        }
        let explained_variance = t.floats("Variance", k)?;
        if explained_variance.iter().any(|v| *v < 0.0) {
            return Err(DAMAGED);
        }
        Ok(Self {
            mean: t.floats("Mean", d)?,
            components: t.matrix("Axes", k, d)?,
            explained_variance,
            explained_variance_ratio: t.floats("Share", k)?,
            singular_values: t.floats("Singular", k)?,
            noise_variance: t.number("Noise").ok_or(DAMAGED)?,
            whiten: t.is("Whiten"),
        })
    }
}

impl Transform for FittedPca {
    fn output_cols(&self) -> usize {
        self.components.rows()
    }

    fn transform_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        let (k, d) = self.components.shape();
        check_predict(x, d)?;
        check_out(out, x.rows(), k)?;
        par::rows(out.as_mut_slice(), k, k * d, |first, block| {
            for (j, o) in block.chunks_exact_mut(k).enumerate() {
                let row = x.row(first + j);
                for (c, v) in o.iter_mut().enumerate() {
                    let mut s = 0.0;
                    for ((xv, m), w) in row.iter().zip(&self.mean).zip(self.components.row(c)) {
                        s += (xv - m) * w;
                    }
                    *v = if self.whiten {
                        let sd = self.explained_variance[c].sqrt();
                        if sd > 0.0 {
                            s / sd
                        } else {
                            0.0
                        }
                    } else {
                        s
                    };
                }
            }
        });
        Ok(())
    }
}

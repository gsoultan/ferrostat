//! Hierarchies of series that add up, and forecast reconciliation.

use crate::error::{Result, StatError};
use crate::linalg::{Cholesky, Matrix};

/// How [`Hierarchy::reconcile`] makes forecasts add up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reconciliation {
    /// Keeps the leaves' forecasts and sums them.
    BottomUp,
    /// The forecasts that add up nearest to all of them, each alike
    /// (Hyndman et al. 2011).
    Ols,
    /// Weighs each node by one over its number of leaves (structural WLS,
    /// Athanasopoulos et al. 2017).
    Structural,
    /// Weighs each node by one over its error variance (diagonal MinT,
    /// Wickramasuriya, Athanasopoulos and Hyndman 2019).
    MinT,
}

/// A tree of series that add up, such as stores in regions in a country:
/// a node's series is the sum of its children's; a node with no children
/// is a leaf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hierarchy {
    parent: Vec<Option<usize>>,
    leaves: Vec<usize>,
    /// Each node's leaves, as positions in `leaves`.
    under: Vec<Vec<usize>>,
}

impl Hierarchy {
    /// A hierarchy from each node's parent (`None` for a top node).
    pub fn new(parent: &[Option<usize>]) -> Result<Self> {
        let n = parent.len();
        if n == 0 {
            return Err(StatError::EmptyInput);
        }
        for (i, &p) in parent.iter().enumerate() {
            if let Some(p) = p {
                if p >= n || p == i {
                    return Err(StatError::InvalidParameter(
                        "a parent is out of range or the node itself",
                    ));
                }
            }
            let mut k = 0;
            let mut q = p;
            while let Some(v) = q {
                k += 1;
                if k > n {
                    return Err(StatError::InvalidParameter("a node is its own ancestor"));
                }
                q = parent[v];
            }
        }
        let mut has_child = vec![false; n];
        for p in parent.iter().flatten() {
            has_child[*p] = true;
        }
        let leaves: Vec<usize> = (0..n).filter(|&i| !has_child[i]).collect();
        let mut under = vec![Vec::new(); n];
        for (l, &leaf) in leaves.iter().enumerate() {
            let mut q = Some(leaf);
            while let Some(v) = q {
                under[v].push(l);
                q = parent[v];
            }
        }
        Ok(Self {
            parent: parent.to_vec(),
            leaves,
            under,
        })
    }

    /// The nodes with no children, ascending.
    pub fn leaves(&self) -> &[usize] {
        &self.leaves
    }

    /// The number of nodes.
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    /// Whether there are no nodes (never, once built).
    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    /// Every node's series (`nodes × steps`) from the leaves' (`leaves ×
    /// steps`, in [`leaves`](Self::leaves) order).
    pub fn sum(&self, leaves: &Matrix) -> Result<Matrix> {
        if leaves.rows() != self.leaves.len() {
            return Err(StatError::DimensionMismatch {
                expected: self.leaves.len(),
                found: leaves.rows(),
            });
        }
        crate::ml::check_finite(leaves.as_slice())?;
        let steps = leaves.cols();
        let mut out = Matrix::try_zeros(self.len(), steps)?;
        for (i, ls) in self.under.iter().enumerate() {
            for &l in ls {
                for (o, v) in out.row_mut(i).iter_mut().zip(leaves.row(l)) {
                    *o += v;
                }
            }
        }
        Ok(out)
    }

    /// Forecasts of every node that add up, from forecasts made for each
    /// node on its own (`nodes × steps`). `variance` (each node's error
    /// variance, > 0) is read by [`Reconciliation::MinT`] only.
    pub fn reconcile(
        &self,
        forecasts: &Matrix,
        method: Reconciliation,
        variance: Option<&[f64]>,
    ) -> Result<Matrix> {
        let n = self.len();
        if forecasts.rows() != n {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: forecasts.rows(),
            });
        }
        crate::ml::check_finite(forecasts.as_slice())?;
        let m = self.leaves.len();
        let steps = forecasts.cols();
        let mut leaf = Matrix::try_zeros(m, steps)?;
        match method {
            Reconciliation::BottomUp => {
                for (l, &node) in self.leaves.iter().enumerate() {
                    leaf.row_mut(l).copy_from_slice(forecasts.row(node));
                }
            }
            _ => {
                let mut w = vec![1.0; n];
                for (i, wi) in w.iter_mut().enumerate() {
                    *wi = match method {
                        Reconciliation::Structural => 1.0 / self.under[i].len() as f64,
                        Reconciliation::MinT => {
                            let v = variance
                                .ok_or(StatError::InvalidParameter("MinT needs variances"))?;
                            if v.len() != n {
                                return Err(StatError::DimensionMismatch {
                                    expected: n,
                                    found: v.len(),
                                });
                            }
                            if !(v[i] > 0.0 && v[i].is_finite()) {
                                return Err(StatError::InvalidParameter("variances must be > 0"));
                            }
                            1.0 / v[i]
                        }
                        _ => 1.0,
                    };
                }
                // (Sᵀ W⁻¹ S) b = Sᵀ W⁻¹ ŷ, S summing leaves into nodes.
                let mut a = Matrix::try_zeros(m, m)?;
                for (i, ls) in self.under.iter().enumerate() {
                    for &p in ls {
                        for &q in ls {
                            a[(p, q)] += w[i];
                        }
                    }
                }
                let chol = Cholesky::new(&a).map_err(|_| StatError::SingularMatrix)?;
                let mut rhs = vec![0.0; m];
                for s in 0..steps {
                    rhs.iter_mut().for_each(|v| *v = 0.0);
                    for (i, ls) in self.under.iter().enumerate() {
                        for &p in ls {
                            rhs[p] += w[i] * forecasts[(i, s)];
                        }
                    }
                    let b = chol.solve(&rhs)?;
                    for (p, v) in b.into_iter().enumerate() {
                        leaf[(p, s)] = v;
                    }
                }
            }
        }
        let mut out = Matrix::try_zeros(n, steps)?;
        for (i, ls) in self.under.iter().enumerate() {
            for &p in ls {
                for (o, v) in out.row_mut(i).iter_mut().zip(leaf.row(p)) {
                    *o += v;
                }
            }
        }
        Ok(out)
    }
}

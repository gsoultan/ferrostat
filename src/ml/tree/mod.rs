//! Decision trees and tree ensembles: CART trees, random forests, gradient
//! boosting and isolation forests.
//!
//! All of them grow on *binned* features, as LightGBM and XGBoost's `hist`
//! method do: each feature's values are sorted into at most `max_bins`
//! (default 256) bins once, stored as one byte per value, and split search
//! scans per-bin histograms instead of sorting at every node. When a feature
//! has at most `max_bins` distinct values (any feature with few levels, and
//! any table of up to 256 rows) the candidate thresholds are exactly the
//! midpoints scikit-learn's exact CART tries, so the trees are the same.
//!
//! Growth is best-first (the node with the largest gain splits next), which
//! makes `max_leaves` meaningful; with no leaf limit the tree is the same as
//! depth-first growth. A node's larger child gets its histograms by
//! subtracting the smaller child's from the parent's, so each level costs
//! one pass over half the rows. Histograms are built and searched in
//! parallel across features, and forests grow their trees in parallel, each
//! from its own packed rows, whose values get finer bins as nodes get smaller
//! (see `packed`). The rows that a forest's trees leave out tell how many
//! features a split should look at and how far to trust a leaf (see `tuned`).
//!
//! Fitted trees predict from raw rows (`value ≤ threshold` goes left), in
//! parallel over rows, and the `*_into` forms never allocate. Results are
//! bit-identical for any thread count.

mod bins;
mod boost;
mod category;
mod crew;
mod decision;
mod even;
mod forged;
mod group;
mod grow;
mod isolation;
mod jumps;
mod levels;
mod linear;
mod packed;
mod pairs;
mod quant;
mod sampled;
mod saved;
mod scored;
pub(crate) mod simd;
mod sketch;
mod tuned;
mod walk;
mod watch;
mod xgboost;

use crate::error::{Result, StatError};

/// The weights of `n` models to merge, scaled to sum to 1 (`None`: alike).
pub(crate) fn merge_weights(n: usize, weights: Option<&[f64]>) -> Result<Vec<f64>> {
    if n == 0 {
        return Err(StatError::EmptyInput);
    }
    let mut w = match weights {
        Some(w) if w.len() != n => {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: w.len(),
            })
        }
        Some(w) => w.to_vec(),
        None => vec![1.0; n],
    };
    if w.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
        return Err(StatError::InvalidParameter(
            "merge weights must be finite and ≥ 0",
        ));
    }
    let total: f64 = w.iter().sum();
    if !(total > 0.0 && total.is_finite()) {
        return Err(StatError::InvalidParameter("the models weigh nothing"));
    }
    w.iter_mut().for_each(|v| *v /= total);
    Ok(w)
}

/// The weighted mean of the models' importances, or empty if any has none.
pub(crate) fn merge_importances<'a>(
    d: usize,
    imps: impl Iterator<Item = &'a [f64]>,
    w: &[f64],
) -> Vec<f64> {
    let mut out = vec![0.0; d];
    for (imp, &wi) in imps.zip(w) {
        if imp.len() != d {
            return Vec::new();
        }
        for (o, v) in out.iter_mut().zip(imp) {
            *o += wi * v;
        }
    }
    out
}

pub use boost::{
    FittedGradientBoostingClassifier, FittedGradientBoostingRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, Loss,
};
pub use category::Category;
pub use decision::{
    ClassCriterion, DecisionTreeClassifier, DecisionTreeRegressor, FittedDecisionTreeClassifier,
    FittedDecisionTreeRegressor, FittedRandomForestClassifier, FittedRandomForestRegressor,
    MaxFeatures, RandomForestClassifier, RandomForestRegressor,
};
pub use group::Group;
pub(crate) use group::Shared;
pub use isolation::{FittedIsolationForest, IsolationForest};
pub(crate) use walk::with_block;
pub use xgboost::{load_xgboost, xgboost_params, XgboostConfig, XgboostEstimator, XgboostModel};
pub(crate) use xgboost::{parse as json, Value as Json};

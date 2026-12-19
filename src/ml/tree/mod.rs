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
//! parallel across features, and forests grow their trees in parallel.
//!
//! Fitted trees predict from raw rows (`value ≤ threshold` goes left), in
//! parallel over rows, and the `*_into` forms never allocate. Results are
//! bit-identical for any thread count.

mod bins;
mod boost;
mod decision;
mod grow;
mod isolation;

pub use boost::{
    FittedGradientBoostingClassifier, FittedGradientBoostingRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, Loss,
};
pub use decision::{
    ClassCriterion, DecisionTreeClassifier, DecisionTreeRegressor, FittedDecisionTreeClassifier,
    FittedDecisionTreeRegressor, FittedRandomForestClassifier, FittedRandomForestRegressor,
    MaxFeatures, RandomForestClassifier, RandomForestRegressor,
};
pub use isolation::{FittedIsolationForest, IsolationForest};

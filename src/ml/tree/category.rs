//! Columns of categories and missing values, as tree models read them.
//!
//! A tree splits a categorical feature on a *set* of its categories rather
//! than on a threshold, as LightGBM does, which finds in one split what
//! one-hot columns take many to find. A missing value (NaN) in any feature
//! goes to the side of each split that suits the training rows best, as in
//! XGBoost and LightGBM.

use super::bins::{Kinds, MAX_CATEGORIES};
use super::grow::Tree;
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use std::borrow::Cow;

/// A column of categories, such as a region or a plan, rather than an
/// amount.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{Category, DecisionTreeRegressor, Predict};
///
/// // Column 0 holds codes of four regions; regions 1 and 3 sell more.
/// let rows: Vec<Vec<f64>> = (0..40).map(|i| vec![(i % 4) as f64]).collect();
/// let y: Vec<f64> = (0..40).map(|i| if i % 2 == 1 { 9.0 } else { 1.0 }).collect();
/// let x = Matrix::from_rows(&rows).unwrap();
/// let m = DecisionTreeRegressor::new()
///     .max_depth(1)
///     .categorical(&[Category::codes(0)])
///     .fit(&x, &y)
///     .unwrap();
/// assert_eq!(m.predict(&x).unwrap(), y); // one split: {1, 3} against {0, 2}
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Category {
    feature: usize,
    width: usize,
}

impl Category {
    /// Feature `feature` holds whole-number category codes `0..=254`; NaN
    /// is missing. A code not seen in training goes with the categories
    /// left out of each split's set.
    pub const fn codes(feature: usize) -> Self {
        Self { feature, width: 0 }
    }

    /// Features `feature..feature + width` are one-hot columns, category
    /// `c` being column `feature + c` set (above 0.5); a row with none set
    /// is missing. Only the first column is split on; rows are read as
    /// they are given.
    pub const fn one_hot(feature: usize, width: usize) -> Self {
        Self { feature, width }
    }

    /// The first column.
    pub const fn feature(&self) -> usize {
        self.feature
    }

    /// The number of one-hot columns (0 for a column of codes).
    pub const fn width(&self) -> usize {
        self.width
    }
}

/// Training rows ready for binning: one-hot runs read as codes in their
/// first column, the kinds of the columns, and the features a tree may
/// split on.
pub(crate) struct Prepared<'a> {
    pub x: Cow<'a, Matrix>,
    pub kinds: Kinds,
    pub features: Vec<u32>,
}

/// Checks that `cats` name distinct columns of rows of `d` features.
pub(crate) fn check_categories(cats: &[Category], d: usize) -> Result<()> {
    let mut used = vec![false; d];
    for c in cats {
        let w = c.width.max(1);
        if c.width > MAX_CATEGORIES || c.feature.checked_add(w).is_none_or(|e| e > d) {
            return Err(StatError::InvalidParameter(
                "a categorical column is past the last feature or wider than 255",
            ));
        }
        for u in &mut used[c.feature..c.feature + w] {
            if *u {
                return Err(StatError::InvalidParameter(
                    "a feature is in two categorical columns",
                ));
            }
            *u = true;
        }
    }
    Ok(())
}

/// Sets the first column of each one-hot run of `cats` in `row` to its
/// category's code, or NaN when none is set.
pub(crate) fn code_row(row: &mut [f64], cats: &[Category]) {
    for c in cats.iter().filter(|c| c.width > 0) {
        let run = &row[c.feature..c.feature + c.width];
        row[c.feature] = run
            .iter()
            .position(|&v| v > 0.5)
            .map_or(f64::NAN, |k| k as f64);
    }
}

/// `x` with its one-hot runs read as codes (borrowed when there are none).
pub(crate) fn coded<'a>(x: &'a Matrix, cats: &[Category]) -> Result<Cow<'a, Matrix>> {
    check_categories(cats, x.cols())?;
    if cats.iter().all(|c| c.width == 0) {
        return Ok(Cow::Borrowed(x));
    }
    let mut m = x.clone();
    let d = m.cols();
    for row in m.as_mut_slice().chunks_exact_mut(d) {
        code_row(row, cats);
    }
    Ok(Cow::Owned(m))
}

/// Prepares `x` for trees with categorical columns `cats`: rejects ±∞ and
/// category codes that are not whole numbers in `0..=254`.
pub(crate) fn prepare<'a>(x: &'a Matrix, cats: &[Category]) -> Result<Prepared<'a>> {
    if x.rows() == 0 || x.cols() == 0 {
        return Err(StatError::EmptyInput);
    }
    if x.rows() > u32::MAX as usize {
        return Err(StatError::InvalidParameter("at most 2^32 - 1 rows"));
    }
    let x = coded(x, cats)?;
    let first: Vec<usize> = cats.iter().map(|c| c.feature).collect();
    let kinds = Kinds::scan(&x, &first)?;
    let d = x.cols();
    let mut skip = vec![false; d];
    for c in cats {
        for s in skip
            .iter_mut()
            .take(c.feature + c.width)
            .skip(c.feature + 1)
        {
            *s = true;
        }
    }
    let features = (0..d as u32).filter(|&f| !skip[f as usize]).collect();
    Ok(Prepared { x, kinds, features })
}

/// Marks the sets of `tree`'s splits on one-hot runs with their widths, so
/// the tree reads the runs from raw rows.
pub(crate) fn tag_widths(tree: &mut Tree, cats: &[Category]) {
    if tree.sets.is_empty() {
        return;
    }
    for n in &tree.nodes {
        if n.set == super::grow::NO_SET {
            continue;
        }
        if let Some(c) = cats.iter().find(|c| c.feature == n.feature as usize) {
            if let Some(s) = tree.sets.get_mut(n.set as usize) {
                s.width = c.width as u32;
            }
        }
    }
}

/// Checks rows for prediction by a tree model: `d` values each, NaN
/// missing, ±∞ refused.
pub(crate) fn check_tree_rows(data: &[f64]) -> Result<()> {
    if data.iter().any(|v| v.is_infinite()) {
        return Err(StatError::InvalidParameter("infinite value in the rows"));
    }
    Ok(())
}

/// [`check_tree_rows`] for a matrix of `d` columns.
pub(crate) fn check_tree_predict(x: &Matrix, d: usize) -> Result<()> {
    if x.cols() != d {
        return Err(StatError::DimensionMismatch {
            expected: d,
            found: x.cols(),
        });
    }
    check_tree_rows(x.as_slice())
}

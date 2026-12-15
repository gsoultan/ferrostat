//! The alternative hypothesis of a test, shared by the hypothesis tests and resampling.

/// Which alternative hypothesis a test's p-value is for, as in SciPy's `alternative=` argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Alternative {
    /// The statistic differs from its null value in either direction (`"two-sided"`).
    #[default]
    TwoSided,
    /// The statistic is smaller than under the null hypothesis (`"less"`).
    Less,
    /// The statistic is larger than under the null hypothesis (`"greater"`).
    Greater,
}

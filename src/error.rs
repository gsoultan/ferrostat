//! The library-wide error type.

use std::fmt;

/// Every fallible function in ferrostat returns this error type.
///
/// Library code never panics on bad input: empty data, mismatched
/// dimensions, invalid parameters and numerical failures are all reported
/// through one of these variants.
///
/// The type is `Copy` and never allocates, so returning an error is as cheap
/// as returning a value. It is `#[non_exhaustive]`: match it with a
/// wildcard arm, since later versions may add variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StatError {
    /// The input contained no data, or too little data for the computation
    /// (for example a sample variance of one value).
    EmptyInput,
    /// The input needs at least `needed` values but only `got` were given.
    NotEnoughData {
        /// Minimum number of values required.
        needed: usize,
        /// Number of values supplied.
        got: usize,
    },
    /// The input contained `NaN` (ferrostat rejects NaN instead of
    /// propagating it, see the crate docs).
    NaNInput,
    /// Two inputs that must have matching sizes did not.
    DimensionMismatch {
        /// The size that was expected.
        expected: usize,
        /// The size that was found.
        found: usize,
    },
    /// A matrix was not square where a square matrix is required.
    NotSquare {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// A matrix was singular (or numerically singular), so it cannot be
    /// inverted or used to solve a system.
    SingularMatrix,
    /// A matrix was not symmetric positive-definite where one is required.
    NotPositiveDefinite,
    /// A parameter was outside its valid domain. The message is static, so
    /// building the error never allocates.
    InvalidParameter(&'static str),
    /// An iterative algorithm did not converge within its iteration limit.
    NoConvergence {
        /// The algorithm that failed.
        algorithm: &'static str,
        /// The number of iterations performed.
        iterations: usize,
    },
    /// A computation needed more memory than
    /// [`Tape::set_memory_budget`](crate::tensor::Tape::set_memory_budget)
    /// allows.
    MemoryBudget,
    /// A model file is damaged. The message says how.
    BadModel(&'static str),
    /// A model is valid but needs what ferrostat does not have: the name
    /// of an operation, a type or a feature.
    Unsupported(&'static str),
    /// A [`Watcher`](crate::watch::Watcher) stopped the fit.
    Stopped,
    /// Reading or writing a file failed.
    Io(std::io::ErrorKind),
    /// A value in a file of data cannot be used.
    BadData {
        /// Which of the shards (files, or row groups of Parquet files) it
        /// is in, from 0.
        shard: usize,
        /// Its line, from 1, in a text file, or its row in the file, from
        /// 0, in others.
        row: u64,
        /// Its column, from 0.
        column: usize,
        /// What is wrong with it.
        what: &'static str,
    },
}

impl From<std::io::Error> for StatError {
    fn from(e: std::io::Error) -> Self {
        StatError::Io(e.kind())
    }
}

impl fmt::Display for StatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StatError::EmptyInput => write!(f, "input is empty"),
            StatError::NotEnoughData { needed, got } => {
                write!(f, "need at least {needed} values, got {got}")
            }
            StatError::NaNInput => write!(f, "input contains NaN"),
            StatError::DimensionMismatch { expected, found } => {
                write!(f, "dimension mismatch: expected {expected}, found {found}")
            }
            StatError::NotSquare { rows, cols } => {
                write!(f, "matrix must be square, got {rows}x{cols}")
            }
            StatError::SingularMatrix => write!(f, "matrix is singular"),
            StatError::NotPositiveDefinite => {
                write!(f, "matrix is not symmetric positive-definite")
            }
            StatError::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            StatError::NoConvergence {
                algorithm,
                iterations,
            } => write!(
                f,
                "{algorithm} did not converge after {iterations} iterations"
            ),
            StatError::MemoryBudget => write!(f, "the memory budget is used up"),
            StatError::BadModel(what) => write!(f, "the model file is invalid: {what}"),
            StatError::Unsupported(what) => {
                write!(f, "the model needs {what}, which is not supported")
            }
            StatError::Stopped => write!(f, "the fit was stopped"),
            StatError::Io(kind) => write!(f, "input or output failed: {kind}"),
            StatError::BadData {
                shard,
                row,
                column,
                what,
            } => write!(f, "shard {shard}, row {row}, column {column}: {what}"),
        }
    }
}

impl std::error::Error for StatError {}

/// Shorthand for `Result<T, StatError>`.
pub type Result<T> = std::result::Result<T, StatError>;

/// Returns `Err(NaNInput)` if any value is NaN, `Err(EmptyInput)` if empty.
#[inline]
pub(crate) fn check_data(data: &[f64]) -> Result<()> {
    if data.is_empty() {
        return Err(StatError::EmptyInput);
    }
    if data.iter().any(|x| x.is_nan()) {
        return Err(StatError::NaNInput);
    }
    Ok(())
}

/// Requires two slices of equal length.
pub(crate) fn check_same_len(a: &[f64], b: &[f64]) -> Result<()> {
    if a.len() != b.len() {
        return Err(StatError::DimensionMismatch {
            expected: a.len(),
            found: b.len(),
        });
    }
    Ok(())
}

/// Builds an `InvalidParameter` error.
#[inline]
pub(crate) const fn invalid(msg: &'static str) -> StatError {
    StatError::InvalidParameter(msg)
}

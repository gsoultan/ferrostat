//! Linear algebra written from scratch: a dense [`Matrix`] type and the
//! LU, Cholesky, QR and symmetric eigen decompositions.
//!
//! These power the rest of the library (least squares, Ridge, PCA, the
//! multivariate normal) but are public so applications can use them directly.

mod cholesky;
mod eigen;
mod lu;
mod matrix;
mod qr;

pub use cholesky::Cholesky;
pub use eigen::SymmetricEigen;
pub use lu::Lu;
pub use matrix::{dot, norm2, Matrix};
pub use qr::Qr;

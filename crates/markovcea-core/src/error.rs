//! Error types and result alias for `markovcea-core`.
//!
//! All library routines return [`Result<T>`] and never panic via `unwrap()` or `expect()`.

use std::fmt;

/// Convenience result alias used across `markovcea-core`.
pub type Result<T> = std::result::Result<T, MarkovceaError>;

/// Structured error enumeration for health-economic modeling, linear algebra,
/// probability distributions, PSA/VoI estimation, and zero-dependency I/O.
#[derive(Debug, Clone, PartialEq)]
pub enum MarkovceaError {
    /// Matrix, vector, or table dimensions do not match specification requirements.
    InvalidDimension {
        /// Operation or object where the mismatch occurred.
        context: String,
        /// Expected dimension specification.
        expected: String,
        /// Observed dimension specification.
        actual: String,
    },
    /// A `NaN` or infinite `f64` value was encountered where a finite number is required.
    NonFiniteValue {
        /// Location or parameter name.
        context: String,
        /// Offending value.
        value: f64,
    },
    /// A probability fell outside the closed interval `[0.0, 1.0]`.
    InvalidProbability {
        /// Location or transition descriptor.
        context: String,
        /// Offending probability value.
        value: f64,
    },
    /// A row of a Markov transition matrix failed to sum to `1.0` within tolerance.
    NonStochasticRow {
        /// Zero-based row index.
        row: usize,
        /// Observed row sum.
        sum: f64,
        /// Allowed absolute tolerance around `1.0`.
        tolerance: f64,
    },
    /// An invalid domain parameter was provided (e.g., non-positive shape, negative discount rate).
    InvalidParameter {
        /// Parameter or configuration field name.
        context: String,
        /// Human-readable explanation of the constraint violation.
        detail: String,
    },
    /// A symmetric matrix failed positive-definiteness during Cholesky factorization.
    NotPositiveDefinite {
        /// Zero-based pivot index where the residual diagonal became non-positive.
        pivot_index: usize,
        /// Non-positive pivot value observed prior to square root.
        pivot_value: f64,
    },
    /// A linear system or regression design matrix is singular or rank-deficient.
    SingularMatrix {
        /// Linear solver or regression context.
        context: String,
    },
    /// An iterative numerical solver (root-finder, inverse CDF, or GCV optimizer) did not converge.
    ConvergenceFailed {
        /// Algorithm identifier.
        algorithm: String,
        /// Iteration count executed prior to aborting.
        iterations: usize,
        /// Final residual or step magnitude.
        residual: f64,
    },
    /// A required input slice, strategy list, or dataset was empty.
    EmptyInput {
        /// Input identifier.
        context: String,
    },
    /// An index exceeded valid bounds.
    IndexOutOfBounds {
        /// Context describing the indexed collection.
        context: String,
        /// Requested index.
        index: usize,
        /// Collection length.
        len: usize,
    },
    /// Filesystem or stream I/O failure.
    IoError {
        /// File path or operation description.
        context: String,
        /// Underlying OS error message.
        detail: String,
    },
    /// CSV, JSON, or numeric parsing error.
    ParseError {
        /// Source or column context.
        context: String,
        /// Parse failure detail.
        detail: String,
    },
    /// Placeholder error returned by scaffolded Stage 1 entry points prior to Stage 2 implementation.
    NotImplemented {
        /// Name of the unimplemented algorithm or routine.
        feature: &'static str,
    },
}

impl fmt::Display for MarkovceaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension {
                context,
                expected,
                actual,
            } => write!(
                f,
                "invalid dimension in {context}: expected {expected}, got {actual}"
            ),
            Self::NonFiniteValue { context, value } => {
                write!(f, "non-finite value in {context}: {value}")
            }
            Self::InvalidProbability { context, value } => {
                write!(f, "invalid probability in {context}: {value} (must be in [0, 1])")
            }
            Self::NonStochasticRow {
                row,
                sum,
                tolerance,
            } => write!(
                f,
                "transition matrix row {row} sum is {sum:.15}, outside 1 +/- {tolerance:.2e}"
            ),
            Self::InvalidParameter { context, detail } => {
                write!(f, "invalid parameter in {context}: {detail}")
            }
            Self::NotPositiveDefinite {
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "matrix is not positive definite at pivot {pivot_index} (value = {pivot_value:.6e})"
            ),
            Self::SingularMatrix { context } => {
                write!(f, "singular or rank-deficient matrix in {context}")
            }
            Self::ConvergenceFailed {
                algorithm,
                iterations,
                residual,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (residual = {residual:.3e})"
            ),
            Self::EmptyInput { context } => write!(f, "empty input in {context}"),
            Self::IndexOutOfBounds {
                context,
                index,
                len,
            } => write!(
                f,
                "index {index} out of bounds in {context} (len = {len})"
            ),
            Self::IoError { context, detail } => write!(f, "I/O error in {context}: {detail}"),
            Self::ParseError { context, detail } => {
                write!(f, "parse error in {context}: {detail}")
            }
            Self::NotImplemented { feature } => {
                write!(f, "feature not yet implemented: {feature}")
            }
        }
    }
}

impl std::error::Error for MarkovceaError {}

impl From<std::io::Error> for MarkovceaError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError {
            context: String::from("std::io"),
            detail: err.to_string(),
        }
    }
}

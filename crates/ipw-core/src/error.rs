//! Error types for `ipw-core`.
//!
//! Every fallible operation in `ipw-core` returns [`Result<T>`] (`std::result::Result<T, IpwError>`).
//! Library code propagates errors cleanly without panicking unwrap or expect calls.

use std::fmt;

/// Convenience result alias for `ipw-core`.
pub type Result<T> = std::result::Result<T, IpwError>;

/// Exhaustive error enum covering input validation, numerical linear algebra,
/// optimization convergence, positivity/overlap, matching, and I/O failures.
#[derive(Debug, Clone, PartialEq)]
pub enum IpwError {
    /// Array, vector, or matrix dimensions do not agree.
    DimensionMismatch {
        /// Expected dimension or length.
        expected: usize,
        /// Observed dimension or length.
        actual: usize,
        /// Description of where the mismatch occurred.
        context: String,
    },
    /// Required input slice, vector, or matrix is empty.
    EmptyInput {
        /// Description of the empty input.
        context: String,
    },
    /// Treatment vector is non-binary or lacks sufficient units in one arm.
    InvalidTreatment {
        /// Detailed explanation of the treatment validation failure.
        detail: String,
    },
    /// A `NaN` or infinite floating-point value was encountered.
    NonFiniteValue {
        /// Location or variable name.
        context: String,
        /// Flat index of the offending entry, if applicable.
        index: Option<usize>,
    },
    /// A caller-supplied configuration hyperparameter is invalid.
    InvalidParameter {
        /// Parameter name.
        name: String,
        /// Reason the value is invalid.
        detail: String,
    },
    /// Linear system or covariance/information matrix is singular or rank-deficient.
    SingularMatrix {
        /// Description of the matrix or solver step.
        context: String,
    },
    /// Matrix failed symmetric positive-definiteness check (Cholesky factorization).
    NotPositiveDefinite {
        /// Description of the matrix.
        context: String,
    },
    /// Iterative numerical optimizer failed to converge within `max_iter`.
    ConvergenceFailed {
        /// Algorithm name (e.g., `"logistic_mle"`, `"entropy_balancing"`).
        algorithm: String,
        /// Number of iterations executed.
        iterations: usize,
        /// Final infinity-norm gradient or moment residual.
        residual: f64,
    },
    /// Complete or quasi-complete separation detected in logistic MLE.
    QuasiCompleteSeparation {
        /// Largest absolute linear predictor $|\eta_i|$ observed.
        max_linear_predictor: f64,
    },
    /// Target moments lie outside the relative interior of the convex hull of
    /// source-arm covariates in entropy balancing.
    ConvexHullInfeasible {
        /// Largest standardized moment imbalance at termination.
        max_imbalance: f64,
    },
    /// Positivity violation: propensity score reached 0 or 1 or produced zero weight sum.
    PositivityViolation {
        /// Detailed explanation of the positivity failure.
        detail: String,
    },
    /// Insufficient matching candidates or all target units dropped by caliper.
    InsufficientMatches {
        /// Required number of neighbors or observations.
        required: usize,
        /// Available number of neighbors or retained observations.
        available: usize,
        /// Description of the matching step.
        context: String,
    },
    /// File system or stream I/O failure.
    IoError {
        /// Human-readable I/O error message.
        message: String,
    },
    /// Malformed CSV input or numeric parsing failure.
    CsvParseError {
        /// 1-based line number where parsing failed.
        line: usize,
        /// Description of the parsing error.
        detail: String,
    },
    /// Placeholder error returned by scaffolded entry points prior to full implementation.
    NotImplemented {
        /// Fully qualified item or algorithm name.
        item: &'static str,
    },
}

impl fmt::Display for IpwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::EmptyInput { context } => write!(f, "empty input in {context}"),
            Self::InvalidTreatment { detail } => write!(f, "invalid treatment vector: {detail}"),
            Self::NonFiniteValue {
                context,
                index: Some(idx),
            } => write!(f, "non-finite value in {context} at index {idx}"),
            Self::NonFiniteValue {
                context,
                index: None,
            } => write!(f, "non-finite value in {context}"),
            Self::InvalidParameter { name, detail } => {
                write!(f, "invalid parameter `{name}`: {detail}")
            }
            Self::SingularMatrix { context } => write!(f, "singular matrix in {context}"),
            Self::NotPositiveDefinite { context } => {
                write!(f, "matrix is not positive definite in {context}")
            }
            Self::ConvergenceFailed {
                algorithm,
                iterations,
                residual,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (residual = {residual:.3e})"
            ),
            Self::QuasiCompleteSeparation {
                max_linear_predictor,
            } => write!(
                f,
                "complete or quasi-complete separation detected in logistic MLE (max |eta| = {max_linear_predictor:.3})"
            ),
            Self::ConvexHullInfeasible { max_imbalance } => write!(
                f,
                "entropy balancing infeasible: target moments lie outside source convex hull (max standardized imbalance = {max_imbalance:.3e})"
            ),
            Self::PositivityViolation { detail } => write!(f, "positivity violation: {detail}"),
            Self::InsufficientMatches {
                required,
                available,
                context,
            } => write!(
                f,
                "insufficient matches in {context}: required {required}, available {available}"
            ),
            Self::IoError { message } => write!(f, "I/O error: {message}"),
            Self::CsvParseError { line, detail } => {
                write!(f, "CSV parse error at line {line}: {detail}")
            }
            Self::NotImplemented { item } => {
                write!(f, "`{item}` is not yet implemented (Stage 1 scaffold)")
            }
        }
    }
}

impl std::error::Error for IpwError {}

impl From<std::io::Error> for IpwError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError {
            message: err.to_string(),
        }
    }
}

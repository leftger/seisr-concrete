//! Error types for `seisr-concrete`.

use femr_core::FemrError;
use femr_material::MaterialError;
use thiserror::Error;

/// Errors returned by `seisr-concrete` material, section, element, and solver routines.
#[derive(Debug, Error)]
pub enum ConcreteError {
    /// An input parameter is physically invalid or non-finite.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// A section or element geometry is degenerate or empty.
    #[error("degenerate geometry: {0}")]
    DegenerateGeometry(String),
    /// A referenced node, material, section, or DOF does not exist.
    #[error("missing entity: {0}")]
    NotFound(String),
    /// A local section/element state determination or global Newton solver failed to converge.
    #[error("convergence failure: {0}")]
    ConvergenceFailure(String),
    /// Underlying `femr-core` error.
    #[error(transparent)]
    Core(#[from] FemrError),
    /// Underlying `femr-material` error.
    #[error(transparent)]
    Material(#[from] MaterialError),
}

pub(crate) fn check_finite(value: f64, field: &str) -> Result<(), ConcreteError> {
    if !value.is_finite() {
        return Err(ConcreteError::InvalidParameter(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_positive(value: f64, field: &str) -> Result<(), ConcreteError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(ConcreteError::InvalidParameter(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_negative(value: f64, field: &str) -> Result<(), ConcreteError> {
    if !(value.is_finite() && value < 0.0) {
        return Err(ConcreteError::InvalidParameter(format!(
            "{field} must be finite and < 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_negative(value: f64, field: &str) -> Result<(), ConcreteError> {
    if !(value.is_finite() && value >= 0.0) {
        return Err(ConcreteError::InvalidParameter(format!(
            "{field} must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}

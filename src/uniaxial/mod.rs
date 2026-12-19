//! OpenSees-inspired 1D cyclic uniaxial constitutive models for concrete and reinforcing steel.
//!
//! All models follow the structural engineering / OpenSees sign convention:
//! **tension is positive, compression is negative**, in canonical SI units (`Pa` for stress and
//! tangent modulus, dimensionless `m/m` for strain).
//!
//! Every model implements [`UniaxialModel`] with explicit committed/trial state separation so
//! global Newton-Raphson iterations and load-step cutbacks require no destructive rollback.

pub mod concrete01;
pub mod concrete02;
pub mod concrete04;
pub mod steel02;

use serde::{Deserialize, Serialize};

use crate::error::ConcreteError;

pub use concrete01::{Concrete01, Concrete01State};
pub use concrete02::{Concrete02, Concrete02State};
pub use concrete04::{Concrete04, Concrete04State, ManderConfinement};
pub use steel02::{Steel02, Steel02State};

/// Result of evaluating a 1D uniaxial constitutive law at a trial strain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniaxialResponse<S> {
    /// Updated Cauchy stress in Pa (positive = tension, negative = compression).
    pub stress_pa: f64,
    /// Consistent algorithmic tangent `d(sigma)/d(eps)` in Pa.
    pub tangent_pa: f64,
    /// Updated trial state (commit only after global equilibrium converges).
    pub state: S,
}

/// Strain-driven, history-dependent 1D uniaxial constitutive model.
///
/// Mirrors OpenSees `UniaxialMaterial` semantics using pure functional state transitions:
/// [`evaluate`](Self::evaluate) reads `committed` and `trial_strain` without mutating
/// `committed`, returning a new trial state to be committed upon step convergence.
pub trait UniaxialModel {
    /// History state carried across converged increments.
    type State: Clone + core::fmt::Debug + PartialEq;

    /// Returns the virgin undeformed, stress-free material state.
    fn initial_state(&self) -> Self::State;

    /// Returns the initial elastic tangent modulus `E_0` in Pa.
    fn initial_tangent_pa(&self) -> f64;

    /// Evaluates stress, consistent tangent, and updated trial state at `trial_strain`.
    fn evaluate(
        &self,
        committed: &Self::State,
        trial_strain: f64,
    ) -> Result<UniaxialResponse<Self::State>, ConcreteError>;
}

/// Built-in concrete and reinforcing steel uniaxial constitutive models for fiber sections.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum UniaxialMaterial {
    /// OpenSees `Concrete01` (Kent-Scott-Park + Karsan-Jirsa, zero tension).
    Concrete01(Concrete01),
    /// OpenSees `Concrete02` (Kent-Scott-Park + linear tension softening + cyclic hysteresis).
    Concrete02(Concrete02),
    /// OpenSees `Concrete04` (Popovics compression + exponential tension softening).
    Concrete04(Concrete04),
    /// OpenSees `Steel02` (Giuffre-Menegotto-Pinto reinforcing steel).
    Steel02(Steel02),
    /// Simple 1D linear elastic material (`sigma = E * eps`).
    LinearElastic {
        /// Young's modulus `E` in Pa (`> 0`).
        elastic_modulus_pa: f64,
    },
}

/// History state corresponding to [`UniaxialMaterial`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum UniaxialState {
    /// State for [`Concrete01`].
    Concrete01(Concrete01State),
    /// State for [`Concrete02`].
    Concrete02(Concrete02State),
    /// State for [`Concrete04`].
    Concrete04(Concrete04State),
    /// State for [`Steel02`].
    Steel02(Steel02State),
    /// State for [`UniaxialMaterial::LinearElastic`].
    LinearElastic {
        /// Last strain.
        strain: f64,
        /// Last stress in Pa.
        stress_pa: f64,
    },
}

impl UniaxialMaterial {
    /// Validates material parameters and returns the initial virgin state.
    pub fn initial_state(&self) -> Result<UniaxialState, ConcreteError> {
        match *self {
            Self::Concrete01(ref m) => Ok(UniaxialState::Concrete01(m.initial_state())),
            Self::Concrete02(ref m) => Ok(UniaxialState::Concrete02(m.initial_state())),
            Self::Concrete04(ref m) => Ok(UniaxialState::Concrete04(m.initial_state())),
            Self::Steel02(ref m) => Ok(UniaxialState::Steel02(m.initial_state())),
            Self::LinearElastic { elastic_modulus_pa } => {
                crate::error::check_positive(elastic_modulus_pa, "elastic_modulus_pa")?;
                Ok(UniaxialState::LinearElastic {
                    strain: 0.0,
                    stress_pa: 0.0,
                })
            }
        }
    }

    /// Returns the initial elastic tangent modulus `E_0` in Pa.
    #[must_use]
    pub fn initial_tangent_pa(&self) -> f64 {
        match *self {
            Self::Concrete01(ref m) => m.initial_tangent_pa(),
            Self::Concrete02(ref m) => m.initial_tangent_pa(),
            Self::Concrete04(ref m) => m.initial_tangent_pa(),
            Self::Steel02(ref m) => m.initial_tangent_pa(),
            Self::LinearElastic { elastic_modulus_pa } => elastic_modulus_pa,
        }
    }

    /// Evaluates stress, consistent tangent, and trial state at `trial_strain`.
    pub fn evaluate(
        &self,
        committed: &UniaxialState,
        trial_strain: f64,
    ) -> Result<UniaxialResponse<UniaxialState>, ConcreteError> {
        match (self, committed) {
            (Self::Concrete01(m), UniaxialState::Concrete01(s)) => {
                let r = m.evaluate(s, trial_strain)?;
                Ok(UniaxialResponse {
                    stress_pa: r.stress_pa,
                    tangent_pa: r.tangent_pa,
                    state: UniaxialState::Concrete01(r.state),
                })
            }
            (Self::Concrete02(m), UniaxialState::Concrete02(s)) => {
                let r = m.evaluate(s, trial_strain)?;
                Ok(UniaxialResponse {
                    stress_pa: r.stress_pa,
                    tangent_pa: r.tangent_pa,
                    state: UniaxialState::Concrete02(r.state),
                })
            }
            (Self::Concrete04(m), UniaxialState::Concrete04(s)) => {
                let r = m.evaluate(s, trial_strain)?;
                Ok(UniaxialResponse {
                    stress_pa: r.stress_pa,
                    tangent_pa: r.tangent_pa,
                    state: UniaxialState::Concrete04(r.state),
                })
            }
            (Self::Steel02(m), UniaxialState::Steel02(s)) => {
                let r = m.evaluate(s, trial_strain)?;
                Ok(UniaxialResponse {
                    stress_pa: r.stress_pa,
                    tangent_pa: r.tangent_pa,
                    state: UniaxialState::Steel02(r.state),
                })
            }
            (
                Self::LinearElastic { elastic_modulus_pa },
                UniaxialState::LinearElastic { .. },
            ) => {
                crate::error::check_finite(trial_strain, "trial_strain")?;
                let stress_pa = elastic_modulus_pa * trial_strain;
                Ok(UniaxialResponse {
                    stress_pa,
                    tangent_pa: *elastic_modulus_pa,
                    state: UniaxialState::LinearElastic {
                        strain: trial_strain,
                        stress_pa,
                    },
                })
            }
            _ => Err(ConcreteError::InvalidParameter(
                "uniaxial material and state variant mismatch".to_string(),
            )),
        }
    }
}

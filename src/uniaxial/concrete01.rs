//! OpenSees `Concrete01`: Kent-Scott-Park compressive envelope with Karsan-Jirsa cyclic
//! unloading/reloading degradation and zero tensile strength.

use serde::{Deserialize, Serialize};

use crate::error::{ConcreteError, check_finite, check_negative, check_non_negative, check_positive};
use crate::uniaxial::{UniaxialModel, UniaxialResponse};

/// OpenSees `Concrete01` uniaxial concrete model (zero tensile capacity).
///
/// Follows the Kent-Scott-Park backbone in compression (`eps < 0`) with parabolic ascending
/// branch up to `(epsc0, fpc)`, linear softening to `(epsu, fpcu)`, and constant residual stress
/// `fpcu` beyond `epsu`. Unloading and reloading follow the Karsan-Jirsa linear stiffness
/// degradation rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Concrete01 {
    /// Peak compressive strength `f'_c` in Pa (`< 0`, compression negative).
    pub fpc_pa: f64,
    /// Strain at peak compressive strength `eps_c0` (`< 0`).
    pub epsc0: f64,
    /// Crushing / residual compressive strength `f'_cu` in Pa (`<= 0`, `|fpcu| <= |fpc|`).
    pub fpcu_pa: f64,
    /// Crushing strain `eps_cu` (`< epsc0`).
    pub epsu: f64,
}

/// History state for [`Concrete01`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Concrete01State {
    /// Minimum (most compressive) strain reached so far (`<= 0`).
    pub eps_min: f64,
    /// Plastic residual strain upon complete unloading (`<= 0`).
    pub eps_p: f64,
    /// Current unloading/reloading slope in Pa (`>= 0`).
    pub unload_slope_pa: f64,
    /// Last strain.
    pub strain: f64,
    /// Last stress in Pa.
    pub stress_pa: f64,
    /// Last tangent modulus in Pa.
    pub tangent_pa: f64,
}

impl Concrete01 {
    /// Creates a `Concrete01` material using OpenSees sign conventions (negative compression).
    pub fn new(fpc_pa: f64, epsc0: f64, fpcu_pa: f64, epsu: f64) -> Result<Self, ConcreteError> {
        check_negative(fpc_pa, "fpc_pa")?;
        check_negative(epsc0, "epsc0")?;
        check_finite(fpcu_pa, "fpcu_pa")?;
        check_negative(epsu, "epsu")?;
        if fpcu_pa > 0.0 || fpcu_pa < fpc_pa {
            return Err(ConcreteError::InvalidParameter(format!(
                "fpcu_pa must satisfy fpc_pa <= fpcu_pa <= 0, got {fpcu_pa} (fpc_pa = {fpc_pa})"
            )));
        }
        if epsu >= epsc0 {
            return Err(ConcreteError::InvalidParameter(format!(
                "epsu must be strictly less than epsc0, got epsu={epsu}, epsc0={epsc0}"
            )));
        }
        Ok(Self {
            fpc_pa,
            epsc0,
            fpcu_pa,
            epsu,
        })
    }

    /// Creates a `Concrete01` material from positive compressive magnitudes.
    pub fn from_magnitudes(
        fc_pa: f64,
        eps_c0_mag: f64,
        fcu_pa: f64,
        eps_u_mag: f64,
    ) -> Result<Self, ConcreteError> {
        check_positive(fc_pa, "fc_pa")?;
        check_positive(eps_c0_mag, "eps_c0_mag")?;
        check_non_negative(fcu_pa, "fcu_pa")?;
        check_positive(eps_u_mag, "eps_u_mag")?;
        Self::new(-fc_pa, -eps_c0_mag, -fcu_pa, -eps_u_mag)
    }

    /// Evaluates the monotonic compressive envelope `(stress_pa, tangent_pa)` at `eps`.
    #[must_use]
    pub fn envelope(&self, eps: f64) -> (f64, f64) {
        if eps >= 0.0 {
            (0.0, 0.0)
        } else if eps >= self.epsc0 {
            let ratio = eps / self.epsc0;
            let stress = self.fpc_pa * (2.0 * ratio - ratio * ratio);
            let tangent = (2.0 * self.fpc_pa / self.epsc0) * (1.0 - ratio);
            (stress, tangent)
        } else if eps > self.epsu {
            let slope = (self.fpcu_pa - self.fpc_pa) / (self.epsu - self.epsc0);
            let stress = self.fpc_pa + slope * (eps - self.epsc0);
            (stress, slope)
        } else {
            (self.fpcu_pa, 0.0)
        }
    }

    /// Computes Karsan-Jirsa plastic residual strain `eps_p` and unloading slope from `eps_min`.
    fn karsan_jirsa_unload(&self, eps_min: f64) -> (f64, f64) {
        if eps_min >= 0.0 {
            return (0.0, self.initial_tangent_pa());
        }
        let eta = eps_min / self.epsc0;
        let eps_p = if eta < 2.0 {
            self.epsc0 * (0.145 * eta * eta + 0.13 * eta)
        } else {
            self.epsc0 * (0.707 * (eta - 2.0) + 0.834)
        };
        // Ensure plastic strain remains strictly less negative than eps_min when eps_min < 0
        // (for tiny strains, eps_p -> 0.13 * eps_min so eps_min - eps_p < 0).
        let (stress_min, _) = self.envelope(eps_min);
        let denom = eps_min - eps_p;
        let slope = if denom.abs() > 1e-15 {
            (stress_min / denom).max(0.0)
        } else {
            self.initial_tangent_pa()
        };
        (eps_p, slope)
    }
}

impl UniaxialModel for Concrete01 {
    type State = Concrete01State;

    fn initial_state(&self) -> Self::State {
        Concrete01State {
            eps_min: 0.0,
            eps_p: 0.0,
            unload_slope_pa: self.initial_tangent_pa(),
            strain: 0.0,
            stress_pa: 0.0,
            tangent_pa: self.initial_tangent_pa(),
        }
    }

    fn initial_tangent_pa(&self) -> f64 {
        2.0 * self.fpc_pa / self.epsc0
    }

    fn evaluate(
        &self,
        committed: &Self::State,
        trial_strain: f64,
    ) -> Result<UniaxialResponse<Self::State>, ConcreteError> {
        check_finite(trial_strain, "trial_strain")?;

        let (eps_min, eps_p, unload_slope, stress_pa, tangent_pa) =
            if trial_strain <= committed.eps_min {
                let (s, t) = self.envelope(trial_strain);
                let (ep, slope) = self.karsan_jirsa_unload(trial_strain);
                (trial_strain, ep, slope, s, t)
            } else if trial_strain >= committed.eps_p {
                (
                    committed.eps_min,
                    committed.eps_p,
                    committed.unload_slope_pa,
                    0.0,
                    0.0,
                )
            } else {
                let s = committed.unload_slope_pa * (trial_strain - committed.eps_p);
                (
                    committed.eps_min,
                    committed.eps_p,
                    committed.unload_slope_pa,
                    s,
                    committed.unload_slope_pa,
                )
            };

        Ok(UniaxialResponse {
            stress_pa,
            tangent_pa,
            state: Concrete01State {
                eps_min,
                eps_p,
                unload_slope_pa: unload_slope,
                strain: trial_strain,
                stress_pa,
                tangent_pa,
            },
        })
    }
}

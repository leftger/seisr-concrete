//! OpenSees `Concrete02`: Kent-Scott-Park compression with linear tension softening and
//! Mohd Yassin (1994) focal-point cyclic unloading/reloading.

use serde::{Deserialize, Serialize};

use crate::error::{
    ConcreteError, check_finite, check_negative, check_non_negative, check_positive,
};
use crate::uniaxial::{UniaxialModel, UniaxialResponse};

/// OpenSees `Concrete02` uniaxial concrete model with linear tension softening.
///
/// Compression follows the Kent-Scott-Park backbone with cyclic unloading controlled by `lambda`
/// (ratio between unloading slope at crushing strain `epsu` and initial tangent `Ec0 = 2*fpc/epsc0`).
/// Tension rises linearly with `Ec0` up to `ft_pa` and softens linearly with stiffness `ets_pa`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Concrete02 {
    /// Peak compressive strength `f'_c` in Pa (`< 0`, compression negative).
    pub fpc_pa: f64,
    /// Strain at peak compressive strength `eps_c0` (`< 0`).
    pub epsc0: f64,
    /// Crushing / residual compressive strength `f'_cu` in Pa (`<= 0`, `fpc_pa <= fpcu_pa <= 0`).
    pub fpcu_pa: f64,
    /// Crushing strain `eps_cu` (`< epsc0`).
    pub epsu: f64,
    /// Ratio between unloading slope at `epsu` and initial slope `Ec0` (`0 < lambda <= 1`).
    pub lambda: f64,
    /// Tensile cracking strength `f_t` in Pa (`>= 0`).
    pub ft_pa: f64,
    /// Tension softening slope magnitude `E_ts` in Pa (`>= 0`).
    pub ets_pa: f64,
}

/// History state for [`Concrete02`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Concrete02State {
    /// Minimum (most compressive) strain reached on the compression envelope (`<= 0`).
    pub eps_min: f64,
    /// Maximum tensile strain reached (`>= 0`).
    pub eps_max: f64,
    /// Plastic zero-stress strain from compression unloading (`<= 0`).
    pub eps_p: f64,
    /// Unloading/reloading slope in compression in Pa (`> 0`).
    pub ec_unload_pa: f64,
    /// Reloading target strain in tension (or `0`).
    pub end_strain_t: f64,
    /// Last strain.
    pub strain: f64,
    /// Last stress in Pa.
    pub stress_pa: f64,
    /// Last tangent modulus in Pa.
    pub tangent_pa: f64,
}

impl Concrete02 {
    /// Creates a `Concrete02` material with OpenSees sign conventions (negative compression).
    pub fn new(
        fpc_pa: f64,
        epsc0: f64,
        fpcu_pa: f64,
        epsu: f64,
        lambda: f64,
        ft_pa: f64,
        ets_pa: f64,
    ) -> Result<Self, ConcreteError> {
        check_negative(fpc_pa, "fpc_pa")?;
        check_negative(epsc0, "epsc0")?;
        check_finite(fpcu_pa, "fpcu_pa")?;
        check_negative(epsu, "epsu")?;
        check_non_negative(ft_pa, "ft_pa")?;
        check_non_negative(ets_pa, "ets_pa")?;
        if fpcu_pa > 0.0 || fpcu_pa < fpc_pa {
            return Err(ConcreteError::InvalidParameter(format!(
                "fpcu_pa must satisfy fpc_pa <= fpcu_pa <= 0, got {fpcu_pa}"
            )));
        }
        if epsu >= epsc0 {
            return Err(ConcreteError::InvalidParameter(format!(
                "epsu must be strictly less than epsc0, got epsu={epsu}, epsc0={epsc0}"
            )));
        }
        if !(lambda.is_finite() && lambda > 0.0 && lambda <= 1.0) {
            return Err(ConcreteError::InvalidParameter(format!(
                "lambda must lie in (0, 1], got {lambda}"
            )));
        }
        Ok(Self {
            fpc_pa,
            epsc0,
            fpcu_pa,
            epsu,
            lambda,
            ft_pa,
            ets_pa,
        })
    }

    /// Creates a `Concrete02` material from positive compressive/tensile magnitudes.
    pub fn from_magnitudes(
        fc_pa: f64,
        eps_c0_mag: f64,
        fcu_pa: f64,
        eps_u_mag: f64,
        lambda: f64,
        ft_pa: f64,
        ets_pa: f64,
    ) -> Result<Self, ConcreteError> {
        check_positive(fc_pa, "fc_pa")?;
        check_positive(eps_c0_mag, "eps_c0_mag")?;
        check_non_negative(fcu_pa, "fcu_pa")?;
        check_positive(eps_u_mag, "eps_u_mag")?;
        Self::new(
            -fc_pa,
            -eps_c0_mag,
            -fcu_pa,
            -eps_u_mag,
            lambda,
            ft_pa,
            ets_pa,
        )
    }

    /// Evaluates the compression envelope `(stress_pa, tangent_pa)` for `eps <= 0`.
    #[must_use]
    pub fn compression_envelope(&self, eps: f64) -> (f64, f64) {
        if eps >= 0.0 {
            (0.0, self.initial_tangent_pa())
        } else if eps > self.epsc0 {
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

    /// Evaluates the monotonic tension envelope `(stress_pa, tangent_pa)` for `eps_shifted >= 0`.
    #[must_use]
    pub fn tension_envelope(&self, eps_shifted: f64) -> (f64, f64) {
        if self.ft_pa <= 0.0 || eps_shifted <= 0.0 {
            return (0.0, 0.0);
        }
        let ec0 = self.initial_tangent_pa();
        let eps_cr = self.ft_pa / ec0;
        if eps_shifted <= eps_cr {
            (ec0 * eps_shifted, ec0)
        } else if self.ets_pa <= 0.0 {
            (0.0, 0.0)
        } else {
            let eps_tu = eps_cr + self.ft_pa / self.ets_pa;
            if eps_shifted < eps_tu {
                let s = self.ft_pa - self.ets_pa * (eps_shifted - eps_cr);
                (s, -self.ets_pa)
            } else {
                (0.0, 0.0)
            }
        }
    }

    /// Computes compression unloading slope and zero-stress plastic strain `eps_p` using the
    /// Mohd Yassin focal-point rule.
    fn compression_unload_params(&self, eps_min: f64) -> (f64, f64) {
        let ec0 = self.initial_tangent_pa();
        if eps_min >= 0.0 {
            return (0.0, ec0);
        }
        let (sigma_min, _) = self.compression_envelope(eps_min);
        if (1.0 - self.lambda).abs() < 1e-12 {
            let eps_p = (eps_min - sigma_min / ec0).min(0.0);
            return (eps_p, ec0);
        }
        // Focal point (eps_r, ec0 * eps_r) where line of slope lambda*ec0 through (epsu, fpcu)
        // meets initial elastic tangent line.
        let eps_r = (self.fpcu_pa - self.lambda * ec0 * self.epsu) / (ec0 * (1.0 - self.lambda));
        let sigma_r = ec0 * eps_r;
        let slope = if eps_r > eps_min + 1e-15 && sigma_r > sigma_min {
            ((sigma_r - sigma_min) / (eps_r - eps_min)).clamp(self.lambda * ec0, ec0)
        } else {
            self.lambda * ec0
        };
        let eps_p = (eps_min - sigma_min / slope).min(0.0);
        (eps_p, slope)
    }
}

impl UniaxialModel for Concrete02 {
    type State = Concrete02State;

    fn initial_state(&self) -> Self::State {
        let ec0 = self.initial_tangent_pa();
        Concrete02State {
            eps_min: 0.0,
            eps_max: 0.0,
            eps_p: 0.0,
            ec_unload_pa: ec0,
            end_strain_t: 0.0,
            strain: 0.0,
            stress_pa: 0.0,
            tangent_pa: ec0,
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

        let ec0 = self.initial_tangent_pa();
        let mut eps_min = committed.eps_min;
        let mut eps_max = committed.eps_max;
        let mut eps_p = committed.eps_p;
        let mut ec_unload = committed.ec_unload_pa;
        let mut end_strain_t = committed.end_strain_t;

        let (stress_pa, tangent_pa) = if trial_strain <= eps_min {
            // Loading on compression envelope.
            eps_min = trial_strain;
            let (s, t) = self.compression_envelope(trial_strain);
            let (ep, slope) = self.compression_unload_params(eps_min);
            eps_p = ep;
            ec_unload = slope;
            (s, t)
        } else if trial_strain <= eps_p {
            // Unloading or reloading in compression below zero-stress point eps_p.
            let s = ec_unload * (trial_strain - eps_p);
            (s, ec_unload)
        } else {
            // Tensile regime relative to plastic strain eps_p.
            let eps_shifted = trial_strain - eps_p;
            let eps_cr = if self.ft_pa > 0.0 {
                self.ft_pa / ec0
            } else {
                0.0
            };
            let eps_tu = if self.ft_pa > 0.0 && self.ets_pa > 0.0 {
                eps_cr + self.ft_pa / self.ets_pa
            } else {
                eps_cr
            };

            let shifted_max = (eps_max - eps_p).max(0.0);
            if eps_shifted >= shifted_max {
                // Pushing tensile envelope.
                eps_max = trial_strain;
                end_strain_t = eps_shifted;
                self.tension_envelope(eps_shifted)
            } else if shifted_max <= eps_cr || self.ft_pa <= 0.0 {
                // Still pre-cracking elastic in tension.
                self.tension_envelope(eps_shifted)
            } else if shifted_max >= eps_tu {
                // Fully cracked in tension.
                (0.0, 0.0)
            } else {
                // Unloading/reloading on secant branch from (0, 0) to (shifted_max, sigma(shifted_max)).
                let (s_peak, _) = self.tension_envelope(shifted_max);
                let secant = s_peak / shifted_max;
                (secant * eps_shifted, secant)
            }
        };

        Ok(UniaxialResponse {
            stress_pa,
            tangent_pa,
            state: Concrete02State {
                eps_min,
                eps_max,
                eps_p,
                ec_unload_pa: ec_unload,
                end_strain_t,
                strain: trial_strain,
                stress_pa,
                tangent_pa,
            },
        })
    }
}

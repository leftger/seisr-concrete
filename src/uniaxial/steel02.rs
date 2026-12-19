//! OpenSees `Steel02`: Giuffre-Menegotto-Pinto cyclic reinforcing steel model with
//! Bauschinger effect and optional isotropic hardening.

use serde::{Deserialize, Serialize};

use crate::error::{ConcreteError, check_finite, check_non_negative, check_positive};
use crate::uniaxial::{UniaxialModel, UniaxialResponse};

/// OpenSees `Steel02` uniaxial reinforcing steel model (Giuffre-Menegotto-Pinto).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Steel02 {
    /// Yield strength `f_y` in Pa (`> 0`).
    pub fy_pa: f64,
    /// Initial elastic tangent modulus `E_0` in Pa (`> 0`).
    pub e0_pa: f64,
    /// Strain-hardening ratio `b = E_p / E_0` (`0 <= b < 1`).
    pub b: f64,
    /// Initial curvature transition parameter `R_0` (typically `15.0..20.0`, `> 0`).
    pub r0: f64,
    /// Curvature degradation parameter `cR1` (typically `0.925`).
    pub cr1: f64,
    /// Curvature degradation parameter `cR2` (typically `0.15`).
    pub cr2: f64,
    /// Isotropic hardening parameter `a1` (default `0.0`).
    pub a1: f64,
    /// Isotropic hardening parameter `a2` (default `1.0`).
    pub a2: f64,
    /// Isotropic hardening parameter `a3` (default `0.0`).
    pub a3: f64,
    /// Isotropic hardening parameter `a4` (default `1.0`).
    pub a4: f64,
}

/// History state for [`Steel02`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Steel02State {
    /// Maximum tensile strain reached (`>= 0`).
    pub eps_max: f64,
    /// Minimum compressive strain reached (`<= 0`).
    pub eps_min: f64,
    /// Strain at last load reversal `(eps_r, sigma_r)`.
    pub eps_r: f64,
    /// Stress at last load reversal in Pa.
    pub sigma_r_pa: f64,
    /// Strain at asymptote intersection `(eps_0, sigma_0)`.
    pub eps_0: f64,
    /// Stress at asymptote intersection in Pa.
    pub sigma_0_pa: f64,
    /// Current loading direction (`+1`, `-1`, or `0` when virgin).
    pub loading_dir: i8,
    /// Last strain.
    pub strain: f64,
    /// Last stress in Pa.
    pub stress_pa: f64,
    /// Last tangent modulus in Pa.
    pub tangent_pa: f64,
}

impl Default for Steel02State {
    fn default() -> Self {
        Self {
            eps_max: 0.0,
            eps_min: 0.0,
            eps_r: 0.0,
            sigma_r_pa: 0.0,
            eps_0: 0.0,
            sigma_0_pa: 0.0,
            loading_dir: 0,
            strain: 0.0,
            stress_pa: 0.0,
            tangent_pa: 0.0,
        }
    }
}

impl Steel02 {
    /// Creates a `Steel02` material with standard OpenSees defaults (`R0=18.0, cR1=0.925, cR2=0.15`,
    /// no isotropic hardening).
    pub fn new(fy_pa: f64, e0_pa: f64, b: f64) -> Result<Self, ConcreteError> {
        Self::with_params(fy_pa, e0_pa, b, 18.0, 0.925, 0.15, 0.0, 1.0, 0.0, 1.0)
    }

    /// Creates a `Steel02` material with full Menegotto-Pinto and isotropic hardening parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn with_params(
        fy_pa: f64,
        e0_pa: f64,
        b: f64,
        r0: f64,
        cr1: f64,
        cr2: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        a4: f64,
    ) -> Result<Self, ConcreteError> {
        check_positive(fy_pa, "fy_pa")?;
        check_positive(e0_pa, "e0_pa")?;
        check_non_negative(b, "b")?;
        check_positive(r0, "r0")?;
        check_non_negative(cr1, "cr1")?;
        check_positive(cr2, "cr2")?;
        check_finite(a1, "a1")?;
        check_positive(a2, "a2")?;
        check_finite(a3, "a3")?;
        check_positive(a4, "a4")?;
        if b >= 1.0 {
            return Err(ConcreteError::InvalidParameter(format!(
                "strain-hardening ratio b must lie in [0, 1), got {b}"
            )));
        }
        Ok(Self {
            fy_pa,
            e0_pa,
            b,
            r0,
            cr1,
            cr2,
            a1,
            a2,
            a3,
            a4,
        })
    }

    /// Computes intersection `(eps_0, sigma_0)` of the elastic slope `E0` from `(eps_r, sigma_r)`
    /// with the post-yield asymptote of direction `dir` (`+1` tension, `-1` compression),
    /// including isotropic yield shift.
    fn asymptote_intersection(
        &self,
        eps_r: f64,
        sigma_r_pa: f64,
        eps_max: f64,
        eps_min: f64,
        dir: i8,
    ) -> (f64, f64) {
        let eps_y = self.fy_pa / self.e0_pa;
        let e1 = self.b * self.e0_pa;
        let shift = if dir > 0 {
            let cy = (eps_max - eps_min) / (2.0 * self.a2 * eps_y);
            self.fy_pa * (1.0 + self.a1 * cy)
        } else {
            let cy = (eps_max - eps_min) / (2.0 * self.a4 * eps_y);
            -self.fy_pa * (1.0 + self.a3 * cy)
        };
        // Elastic line: sigma = sigma_r + E0 * (eps - eps_r)
        // Asymptote:    sigma = shift + b * E0 * (eps - dir * eps_y)
        let denom = self.e0_pa * (1.0 - self.b);
        let eps_0 = (shift - dir as f64 * e1 * eps_y - sigma_r_pa + self.e0_pa * eps_r) / denom;
        let sigma_0 = sigma_r_pa + self.e0_pa * (eps_0 - eps_r);
        (eps_0, sigma_0)
    }
}

impl UniaxialModel for Steel02 {
    type State = Steel02State;

    fn initial_state(&self) -> Self::State {
        let eps_y = self.fy_pa / self.e0_pa;
        Steel02State {
            eps_max: eps_y,
            eps_min: -eps_y,
            eps_r: 0.0,
            sigma_r_pa: 0.0,
            eps_0: eps_y,
            sigma_0_pa: self.fy_pa,
            loading_dir: 0,
            strain: 0.0,
            stress_pa: 0.0,
            tangent_pa: self.e0_pa,
        }
    }

    fn initial_tangent_pa(&self) -> f64 {
        self.e0_pa
    }

    fn evaluate(
        &self,
        committed: &Self::State,
        trial_strain: f64,
    ) -> Result<UniaxialResponse<Self::State>, ConcreteError> {
        check_finite(trial_strain, "trial_strain")?;

        let d_eps = trial_strain - committed.strain;
        if d_eps.abs() <= 1e-16 {
            let mut next = *committed;
            next.strain = trial_strain;
            return Ok(UniaxialResponse {
                stress_pa: committed.stress_pa,
                tangent_pa: committed.tangent_pa,
                state: next,
            });
        }

        let eps_y = self.fy_pa / self.e0_pa;
        let mut eps_max = committed.eps_max;
        let mut eps_min = committed.eps_min;
        let mut eps_r = committed.eps_r;
        let mut sigma_r = committed.sigma_r_pa;
        let mut eps_0 = committed.eps_0;
        let mut sigma_0 = committed.sigma_0_pa;
        let mut dir = committed.loading_dir;

        let new_dir: i8 = if d_eps > 0.0 { 1 } else { -1 };
        if dir == 0 {
            dir = new_dir;
            eps_r = 0.0;
            sigma_r = 0.0;
            (eps_0, sigma_0) = self.asymptote_intersection(eps_r, sigma_r, eps_max, eps_min, dir);
        } else if new_dir != dir {
            // Load reversal at committed point.
            if committed.strain > eps_max {
                eps_max = committed.strain;
            }
            if committed.strain < eps_min {
                eps_min = committed.strain;
            }
            dir = new_dir;
            eps_r = committed.strain;
            sigma_r = committed.stress_pa;
            (eps_0, sigma_0) = self.asymptote_intersection(eps_r, sigma_r, eps_max, eps_min, dir);
        }

        let xi = if dir > 0 {
            ((eps_max - eps_0) / eps_y).abs()
        } else {
            ((eps_0 - eps_min) / eps_y).abs()
        };
        let r = (self.r0 - (self.cr1 * xi) / (self.cr2 + xi)).max(1.0);

        let d_eps_0 = eps_0 - eps_r;
        let (stress_pa, tangent_pa) = if d_eps_0.abs() < 1e-15 {
            (sigma_r + self.b * self.e0_pa * (trial_strain - eps_r), self.b * self.e0_pa)
        } else {
            let eps_star = (trial_strain - eps_r) / d_eps_0;
            let abs_eps_star = eps_star.abs();
            let pow_term = abs_eps_star.powf(r);
            let denom_pow = (1.0 + pow_term).powf(1.0 / r);
            let sigma_star = self.b * eps_star + (1.0 - self.b) * eps_star / denom_pow;
            let stress = sigma_r + sigma_star * (sigma_0 - sigma_r);

            let d_sigma_star =
                self.b + (1.0 - self.b) / (1.0 + pow_term).powf(1.0 + 1.0 / r);
            let slope_scale = (sigma_0 - sigma_r) / d_eps_0;
            (stress, d_sigma_star * slope_scale)
        };

        Ok(UniaxialResponse {
            stress_pa,
            tangent_pa,
            state: Steel02State {
                eps_max,
                eps_min,
                eps_r,
                sigma_r_pa: sigma_r,
                eps_0,
                sigma_0_pa: sigma_0,
                loading_dir: dir,
                strain: trial_strain,
                stress_pa,
                tangent_pa,
            },
        })
    }
}

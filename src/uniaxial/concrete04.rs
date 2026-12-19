//! OpenSees `Concrete04` (Popovics compression + exponential tension softening) and Mander
//! (1988) confined concrete parameter estimation.

use serde::{Deserialize, Serialize};

use crate::error::{
    ConcreteError, check_finite, check_negative, check_non_negative, check_positive,
};
use crate::uniaxial::{UniaxialModel, UniaxialResponse};

/// Mander, Priestley & Park (1988) confinement calculator for circular or rectangular RC sections.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ManderConfinement;

impl ManderConfinement {
    /// Computes confined [`Concrete04`] parameters from positive unconfined concrete properties
    /// and transverse reinforcement detailing.
    ///
    /// - `fc_pa`: unconfined compressive strength `f'_c0 > 0` (Pa)
    /// - `ec_pa`: initial elastic modulus `E_c` (Pa), typically `4700 * sqrt(fc_MPa) * 1e6`
    /// - `eps_c0_mag`: unconfined peak strain magnitude (typically `0.002`)
    /// - `f_l_prime_pa`: effective lateral confining pressure `f'_l = k_e * f_l >= 0` (Pa)
    /// - `rho_s`: volumetric ratio of transverse confining steel (`>= 0`)
    /// - `fyh_pa`: transverse steel yield strength (Pa, `> 0` if `rho_s > 0`)
    /// - `eps_su`: transverse steel rupture strain (typically `0.09`..`0.12`)
    pub fn confined_concrete04(
        fc_pa: f64,
        ec_pa: f64,
        eps_c0_mag: f64,
        f_l_prime_pa: f64,
        rho_s: f64,
        fyh_pa: f64,
        eps_su: f64,
    ) -> Result<Concrete04, ConcreteError> {
        check_positive(fc_pa, "fc_pa")?;
        check_positive(ec_pa, "ec_pa")?;
        check_positive(eps_c0_mag, "eps_c0_mag")?;
        check_non_negative(f_l_prime_pa, "f_l_prime_pa")?;
        check_non_negative(rho_s, "rho_s")?;
        check_non_negative(fyh_pa, "fyh_pa")?;
        check_positive(eps_su, "eps_su")?;

        // Mander (1988) eq. (1): f'_cc / f'_c0
        let ratio = f_l_prime_pa / fc_pa;
        let k_conf = -1.254 + 2.254 * (1.0 + 7.94 * ratio).sqrt() - 2.0 * ratio;
        let fcc_pa = fc_pa * k_conf.max(1.0);
        let eps_cc = eps_c0_mag * (1.0 + 5.0 * (fcc_pa / fc_pa - 1.0));
        // Energy balance approximation for ultimate compressive strain (Priestley et al. 1996).
        let eps_cu = 0.004 + (1.4 * rho_s * fyh_pa * eps_su) / fcc_pa;

        // Ensure Popovics secant condition E_c > fcc / eps_cc.
        let e_sec = fcc_pa / eps_cc;
        let ec_eff = ec_pa.max(e_sec * 1.05);
        let ft_pa = 0.33 * (fc_pa * 1e-6).sqrt() * 1e6;
        let etu = 2.0 * (ft_pa / ec_eff) + 0.001;

        Concrete04::new(-fcc_pa, -eps_cc, -eps_cu, ec_eff, ft_pa, etu, 0.1)
    }
}

/// OpenSees `Concrete04` uniaxial concrete model (Popovics compression + exponential tension).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Concrete04 {
    /// Peak compressive strength `f'_c` in Pa (`< 0`, compression negative).
    pub fpc_pa: f64,
    /// Strain at peak compressive strength `eps_c0` (`< 0`).
    pub epsc0: f64,
    /// Ultimate compressive crushing strain `eps_cu` (`< epsc0`).
    pub epsu: f64,
    /// Initial elastic tangent modulus `E_c` in Pa (`> fpc_pa / epsc0`).
    pub ec_pa: f64,
    /// Peak tensile strength `f_t` in Pa (`>= 0`).
    pub ft_pa: f64,
    /// Ultimate tensile strain `eps_tu` (`> ft_pa / ec_pa` when `ft_pa > 0`).
    pub etu: f64,
    /// Exponential tension softening factor `beta` in `(0, 1)` (default `0.1`).
    pub beta: f64,
}

/// History state for [`Concrete04`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Concrete04State {
    /// Minimum compressive strain reached (`<= 0`).
    pub eps_min: f64,
    /// Maximum tensile strain reached (`>= 0`).
    pub eps_max: f64,
    /// Zero-stress plastic strain in compression (`<= 0`).
    pub eps_p: f64,
    /// Unloading/reloading stiffness in compression in Pa (`> 0`).
    pub unload_slope_pa: f64,
    /// Last strain.
    pub strain: f64,
    /// Last stress in Pa.
    pub stress_pa: f64,
    /// Last tangent modulus in Pa.
    pub tangent_pa: f64,
}

impl Concrete04 {
    /// Creates a `Concrete04` material with OpenSees sign conventions (negative compression).
    pub fn new(
        fpc_pa: f64,
        epsc0: f64,
        epsu: f64,
        ec_pa: f64,
        ft_pa: f64,
        etu: f64,
        beta: f64,
    ) -> Result<Self, ConcreteError> {
        check_negative(fpc_pa, "fpc_pa")?;
        check_negative(epsc0, "epsc0")?;
        check_negative(epsu, "epsu")?;
        check_positive(ec_pa, "ec_pa")?;
        check_non_negative(ft_pa, "ft_pa")?;
        check_non_negative(etu, "etu")?;
        if epsu >= epsc0 {
            return Err(ConcreteError::InvalidParameter(format!(
                "epsu must be strictly less than epsc0, got epsu={epsu}, epsc0={epsc0}"
            )));
        }
        let e_sec = fpc_pa / epsc0;
        if ec_pa <= e_sec {
            return Err(ConcreteError::InvalidParameter(format!(
                "ec_pa ({ec_pa}) must exceed secant modulus fpc_pa/epsc0 ({e_sec}) for Popovics curve"
            )));
        }
        if ft_pa > 0.0 && etu <= ft_pa / ec_pa {
            return Err(ConcreteError::InvalidParameter(format!(
                "etu ({etu}) must exceed cracking strain ft_pa/ec_pa ({})",
                ft_pa / ec_pa
            )));
        }
        if !(beta.is_finite() && beta > 0.0 && beta < 1.0) {
            return Err(ConcreteError::InvalidParameter(format!(
                "beta must lie in (0, 1), got {beta}"
            )));
        }
        Ok(Self {
            fpc_pa,
            epsc0,
            epsu,
            ec_pa,
            ft_pa,
            etu,
            beta,
        })
    }

    /// Evaluates the Popovics compressive envelope `(stress_pa, tangent_pa)` for `eps <= 0`.
    #[must_use]
    pub fn compression_envelope(&self, eps: f64) -> (f64, f64) {
        if eps >= 0.0 {
            return (0.0, self.ec_pa);
        }
        if eps < self.epsu {
            return (0.0, 0.0);
        }
        let e_sec = self.fpc_pa / self.epsc0;
        let r = self.ec_pa / (self.ec_pa - e_sec);
        let x = eps / self.epsc0;
        let x_r = x.powf(r);
        let denom = r - 1.0 + x_r;
        let stress = self.fpc_pa * (r * x) / denom;
        let tangent = e_sec * (r * (r - 1.0) * (1.0 - x_r)) / (denom * denom);
        (stress, tangent)
    }

    /// Evaluates the exponential tension softening envelope `(stress_pa, tangent_pa)` for `eps >= 0`.
    #[must_use]
    pub fn tension_envelope(&self, eps: f64) -> (f64, f64) {
        if self.ft_pa <= 0.0 || eps <= 0.0 {
            return (0.0, 0.0);
        }
        let eps_cr = self.ft_pa / self.ec_pa;
        if eps <= eps_cr {
            (self.ec_pa * eps, self.ec_pa)
        } else if eps < self.etu {
            let span = self.etu - eps_cr;
            let z = (eps - eps_cr) / span;
            let decay = self.beta.powf(z);
            let stress = self.ft_pa * decay;
            let tangent = stress * self.beta.ln() / span;
            (stress, tangent)
        } else {
            (0.0, 0.0)
        }
    }

    fn unload_params(&self, eps_min: f64) -> (f64, f64) {
        if eps_min >= 0.0 {
            return (0.0, self.ec_pa);
        }
        let (sigma_min, _) = self.compression_envelope(eps_min);
        if sigma_min >= 0.0 {
            return (eps_min, 0.0);
        }
        let eta = eps_min / self.epsc0;
        let eps_p = if eta < 2.0 {
            self.epsc0 * (0.145 * eta * eta + 0.13 * eta)
        } else {
            self.epsc0 * (0.707 * (eta - 2.0) + 0.834)
        };
        let denom = eps_min - eps_p;
        let slope = if denom.abs() > 1e-15 {
            (sigma_min / denom).clamp(0.0, self.ec_pa)
        } else {
            self.ec_pa
        };
        (eps_p, slope)
    }
}

impl UniaxialModel for Concrete04 {
    type State = Concrete04State;

    fn initial_state(&self) -> Self::State {
        Concrete04State {
            eps_min: 0.0,
            eps_max: 0.0,
            eps_p: 0.0,
            unload_slope_pa: self.ec_pa,
            strain: 0.0,
            stress_pa: 0.0,
            tangent_pa: self.ec_pa,
        }
    }

    fn initial_tangent_pa(&self) -> f64 {
        self.ec_pa
    }

    fn evaluate(
        &self,
        committed: &Self::State,
        trial_strain: f64,
    ) -> Result<UniaxialResponse<Self::State>, ConcreteError> {
        check_finite(trial_strain, "trial_strain")?;

        let mut eps_min = committed.eps_min;
        let mut eps_max = committed.eps_max;
        let mut eps_p = committed.eps_p;
        let mut unload_slope = committed.unload_slope_pa;

        let (stress_pa, tangent_pa) = if trial_strain <= eps_min {
            eps_min = trial_strain;
            let (s, t) = self.compression_envelope(trial_strain);
            let (ep, slope) = self.unload_params(eps_min);
            eps_p = ep;
            unload_slope = slope;
            (s, t)
        } else if trial_strain <= eps_p {
            let s = unload_slope * (trial_strain - eps_p);
            (s, unload_slope)
        } else {
            let eps_shifted = trial_strain - eps_p;
            let eps_cr = if self.ft_pa > 0.0 {
                self.ft_pa / self.ec_pa
            } else {
                0.0
            };
            let shifted_max = (eps_max - eps_p).max(0.0);
            if eps_shifted >= shifted_max {
                eps_max = trial_strain;
                self.tension_envelope(eps_shifted)
            } else if shifted_max <= eps_cr || self.ft_pa <= 0.0 {
                self.tension_envelope(eps_shifted)
            } else {
                let (s_peak, _) = self.tension_envelope(shifted_max);
                if s_peak <= 0.0 {
                    (0.0, 0.0)
                } else {
                    let secant = s_peak / shifted_max;
                    (secant * eps_shifted, secant)
                }
            }
        };

        Ok(UniaxialResponse {
            stress_pa,
            tangent_pa,
            state: Concrete04State {
                eps_min,
                eps_max,
                eps_p,
                unload_slope_pa: unload_slope,
                strain: trial_strain,
                stress_pa,
                tangent_pa,
            },
        })
    }
}

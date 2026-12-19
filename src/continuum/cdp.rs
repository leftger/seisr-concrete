//! Lubliner-Lee-Fenves 3D Concrete Damaged Plasticity (CDP) constitutive model implementing
//! [`femr_material::ConstitutiveModel`].
//!
//! Uses Voigt notation `[xx, yy, zz, xy, yz, xz]` with engineering shear strains
//! (`gamma_ij = 2 * eps_ij`) and tension-positive sign convention, matching `femr-material`.

use femr_core::MaterialKind;
use femr_material::{ConstitutiveModel, MaterialError, MaterialPointUpdate, Matrix6, Vector6};
use serde::{Deserialize, Serialize};

/// 3D Concrete Damaged Plasticity (CDP) material model.
///
/// Combines a non-associative Drucker-Prager hyperbolic plastic flow rule, the
/// Lubliner-Lee-Fenves yield surface (`f_b0/f_c0`, `K_c`), exponential tensile softening,
/// parabolic-exponential compressive hardening/softening, and unilateral scalar tension/compression
/// stiffness recovery (`w_t`, `w_c`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConcreteDamagedPlasticity {
    /// Undamaged Young's modulus `E_0` in Pa (`> 0`).
    pub elastic_modulus_pa: f64,
    /// Poisson's ratio `nu` (`-1 < nu < 0.5`).
    pub poisson_ratio: f64,
    /// Initial compressive yield strength magnitude `f_c0` in Pa (`> 0`).
    pub fc0_pa: f64,
    /// Peak compressive strength magnitude `f'_c` in Pa (`>= fc0_pa`).
    pub fc_peak_pa: f64,
    /// Uniaxial tensile strength `f_t0` in Pa (`> 0`).
    pub ft0_pa: f64,
    /// Biaxial-to-uniaxial compressive strength ratio `f_b0 / f_c0` (`> 1.0`, default `1.16`).
    pub fb0_fc0_ratio: f64,
    /// Ratio of second stress invariant on tensile meridian to compressive meridian `K_c`
    /// (`0.5 < K_c <= 1.0`, default `2.0 / 3.0`).
    pub kc: f64,
    /// Dilation angle `psi` in radians (`0 < psi < pi/2`, default `35 deg`).
    pub dilation_angle_rad: f64,
    /// Flow potential eccentricity `epsilon` (`> 0`, default `0.1`).
    pub eccentricity: f64,
    /// Characteristic tensile plastic strain for exponential softening (`> 0`).
    pub eps_t_softening: f64,
    /// Compressive plastic strain at peak compressive stress (`> 0`).
    pub eps_c_peak: f64,
    /// Characteristic compressive plastic strain for post-peak softening (`> 0`).
    pub eps_c_softening: f64,
    /// Maximum tensile damage `d_t,max` in `[0, 0.99]`.
    pub max_damage_t: f64,
    /// Maximum compressive damage `d_c,max` in `[0, 0.99]`.
    pub max_damage_c: f64,
    /// Tensile stiffness recovery factor upon compression-to-tension reversal (`[0, 1]`).
    pub w_t: f64,
    /// Compressive stiffness recovery factor upon tension-to-compression reversal (`[0, 1]`).
    pub w_c: f64,
    /// Cached undamaged isotropic elasticity matrix `D_0`.
    elastic_stiffness_pa: Matrix6,
}

/// History state of a [`ConcreteDamagedPlasticity`] material point.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CdpState {
    /// Total strain (Voigt, engineering shear strains).
    pub strain: Vector6,
    /// Plastic strain (Voigt, engineering shear strains).
    pub plastic_strain: Vector6,
    /// Equivalent tensile plastic strain `tilde_eps_t^p` (`>= 0`).
    pub eq_plastic_strain_t: f64,
    /// Equivalent compressive plastic strain `tilde_eps_c^p` (`>= 0`).
    pub eq_plastic_strain_c: f64,
    /// Scalar tensile damage `d_t` in `[0, 1)`.
    pub damage_t: f64,
    /// Scalar compressive damage `d_c` in `[0, 1)`.
    pub damage_c: f64,
    /// Effective (undamaged) Cauchy stress in Pa (Voigt).
    pub effective_stress_pa: Vector6,
    /// Damaged Cauchy stress in Pa (Voigt).
    pub stress_pa: Vector6,
}

impl ConcreteDamagedPlasticity {
    /// Builds a standard normal-weight concrete CDP model from basic engineering inputs
    /// (`E_0`, `nu`, compressive peak strength `fc_peak_pa > 0`, tensile strength `ft0_pa > 0`)
    /// with default Lubliner/Lee-Fenves parameters (`fb0/fc0 = 1.16`, `Kc = 2/3`, `psi = 35 deg`,
    /// `eccentricity = 0.1`).
    pub fn standard(
        elastic_modulus_pa: f64,
        poisson_ratio: f64,
        fc_peak_pa: f64,
        ft0_pa: f64,
    ) -> Result<Self, MaterialError> {
        if !(fc_peak_pa.is_finite() && fc_peak_pa > 0.0) {
            return Err(MaterialError::InvalidParameter(format!(
                "fc_peak_pa must be > 0, got {fc_peak_pa}"
            )));
        }
        if !(ft0_pa.is_finite() && ft0_pa > 0.0) {
            return Err(MaterialError::InvalidParameter(format!(
                "ft0_pa must be > 0, got {ft0_pa}"
            )));
        }
        Self::new(
            elastic_modulus_pa,
            poisson_ratio,
            0.5 * fc_peak_pa,
            fc_peak_pa,
            ft0_pa,
            1.16,
            2.0 / 3.0,
            35.0_f64.to_radians(),
            0.1,
            0.001,
            0.0012,
            0.004,
            0.90,
            0.85,
            0.0,
            1.0,
        )
    }

    /// Creates a fully parameterized [`ConcreteDamagedPlasticity`] material.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        elastic_modulus_pa: f64,
        poisson_ratio: f64,
        fc0_pa: f64,
        fc_peak_pa: f64,
        ft0_pa: f64,
        fb0_fc0_ratio: f64,
        kc: f64,
        dilation_angle_rad: f64,
        eccentricity: f64,
        eps_t_softening: f64,
        eps_c_peak: f64,
        eps_c_softening: f64,
        max_damage_t: f64,
        max_damage_c: f64,
        w_t: f64,
        w_c: f64,
    ) -> Result<Self, MaterialError> {
        let elastic_stiffness_pa = MaterialKind::Isotropic {
            elastic_modulus_pa,
            poisson_ratio,
            density_kg_m3: 2400.0,
            thermal_coeff_per_k: 1.0e-5,
        }
        .elasticity_matrix()?;

        for (val, name) in [
            (fc0_pa, "fc0_pa"),
            (fc_peak_pa, "fc_peak_pa"),
            (ft0_pa, "ft0_pa"),
            (eccentricity, "eccentricity"),
            (eps_t_softening, "eps_t_softening"),
            (eps_c_peak, "eps_c_peak"),
            (eps_c_softening, "eps_c_softening"),
        ] {
            if !(val.is_finite() && val > 0.0) {
                return Err(MaterialError::InvalidParameter(format!(
                    "{name} must be finite and > 0, got {val}"
                )));
            }
        }
        if fc_peak_pa < fc0_pa {
            return Err(MaterialError::InvalidParameter(
                "fc_peak_pa must be >= fc0_pa".to_string(),
            ));
        }
        if !(fb0_fc0_ratio.is_finite() && fb0_fc0_ratio > 1.0) {
            return Err(MaterialError::InvalidParameter(
                "fb0_fc0_ratio must be > 1.0".to_string(),
            ));
        }
        if !(kc.is_finite() && kc > 0.5 && kc <= 1.0) {
            return Err(MaterialError::InvalidParameter(
                "kc must lie in (0.5, 1.0]".to_string(),
            ));
        }
        if !(dilation_angle_rad.is_finite()
            && dilation_angle_rad > 0.0
            && dilation_angle_rad < std::f64::consts::FRAC_PI_2)
        {
            return Err(MaterialError::InvalidParameter(
                "dilation_angle_rad must lie in (0, pi/2)".to_string(),
            ));
        }
        for (val, name) in [
            (max_damage_t, "max_damage_t"),
            (max_damage_c, "max_damage_c"),
        ] {
            if !(val.is_finite() && (0.0..=0.99).contains(&val)) {
                return Err(MaterialError::InvalidParameter(format!(
                    "{name} must lie in [0, 0.99], got {val}"
                )));
            }
        }
        for (val, name) in [(w_t, "w_t"), (w_c, "w_c")] {
            if !(val.is_finite() && (0.0..=1.0).contains(&val)) {
                return Err(MaterialError::InvalidParameter(format!(
                    "{name} must lie in [0, 1], got {val}"
                )));
            }
        }

        Ok(Self {
            elastic_modulus_pa,
            poisson_ratio,
            fc0_pa,
            fc_peak_pa,
            ft0_pa,
            fb0_fc0_ratio,
            kc,
            dilation_angle_rad,
            eccentricity,
            eps_t_softening,
            eps_c_peak,
            eps_c_softening,
            max_damage_t,
            max_damage_c,
            w_t,
            w_c,
            elastic_stiffness_pa,
        })
    }

    /// Evaluates undamaged effective tensile cohesion stress `sigma_t(eps_t_p) > 0`
    /// and tensile damage `d_t` from equivalent tensile plastic strain.
    #[must_use]
    pub fn tensile_cohesion_and_damage(&self, eps_t: f64) -> (f64, f64) {
        let e = eps_t.max(0.0);
        let exp_t = (-e / self.eps_t_softening).exp();
        let sigma_t = (self.ft0_pa * exp_t).max(0.02 * self.ft0_pa);
        let d_t = (self.max_damage_t * (1.0 - exp_t)).clamp(0.0, self.max_damage_t);
        (sigma_t, d_t)
    }

    /// Evaluates undamaged effective compressive cohesion stress `sigma_c(eps_c_p) > 0`
    /// and compressive damage `d_c` from equivalent compressive plastic strain.
    #[must_use]
    pub fn compressive_cohesion_and_damage(&self, eps_c: f64) -> (f64, f64) {
        let e = eps_c.max(0.0);
        if e <= self.eps_c_peak {
            let x = e / self.eps_c_peak;
            // Smooth parabolic hardening from fc0 to fc_peak.
            let sigma_c = self.fc0_pa + (self.fc_peak_pa - self.fc0_pa) * (2.0 * x - x * x);
            (sigma_c, 0.0)
        } else {
            let post = e - self.eps_c_peak;
            let exp_c = (-post / self.eps_c_softening).exp();
            let sigma_c = (self.fc_peak_pa * exp_c).max(0.10 * self.fc_peak_pa);
            let d_c = (self.max_damage_c * (1.0 - exp_c)).clamp(0.0, self.max_damage_c);
            (sigma_c, d_c)
        }
    }

    #[inline]
    fn alpha(&self) -> f64 {
        (self.fb0_fc0_ratio - 1.0) / (2.0 * self.fb0_fc0_ratio - 1.0)
    }

    #[inline]
    fn gamma(&self) -> f64 {
        3.0 * (1.0 - self.kc) / (2.0 * self.kc - 1.0)
    }

    /// Evaluates the Lubliner-Lee-Fenves yield function `F(sigma_eff, eps_t, eps_c)`
    /// using effective (undamaged) cohesions `sigma_bar = sigma / (1 - d)` per Lee & Fenves (1998).
    #[must_use]
    pub fn yield_function(&self, sigma_eff: &Vector6, eps_t: f64, eps_c: f64) -> f64 {
        let (p_mean, q_vm) = mean_and_mises(sigma_eff);
        let evals = principal_stresses_desc(sigma_eff);
        let s_max = evals[0];
        let (sig_t, d_t) = self.tensile_cohesion_and_damage(eps_t);
        let (sig_c, d_c) = self.compressive_cohesion_and_damage(eps_c);
        let sigma_t = (sig_t / (1.0 - d_t).max(0.1)).max(0.2 * self.ft0_pa);
        let sigma_c = (sig_c / (1.0 - d_c).max(0.1)).max(0.5 * self.fc0_pa);
        let alpha = self.alpha();
        let gamma = self.gamma();
        let beta = (sigma_c / sigma_t) * (1.0 - alpha) - (1.0 + alpha);

        let term_pos = if s_max > 0.0 { beta * s_max } else { 0.0 };
        let term_neg = if s_max < 0.0 { -gamma * (-s_max) } else { 0.0 };
        (q_vm + 3.0 * alpha * p_mean + term_pos + term_neg) / (1.0 - alpha) - sigma_c
    }

    /// Computes flow direction `dg / d(sigma_eff)` in Voigt engineering shear strain convention.
    fn flow_direction(&self, sigma_eff: &Vector6) -> Vector6 {
        let tan_psi = self.dilation_angle_rad.tan();
        let (_, q_vm) = mean_and_mises(sigma_eff);
        let dev = deviatoric_stress(sigma_eff);
        let reg = self.eccentricity * self.ft0_pa * tan_psi;
        let denom = (reg * reg + q_vm * q_vm).sqrt().max(1e-12);
        let coeff_dev = 1.5 / denom;
        let coeff_vol = tan_psi / 3.0;

        // Note: engineering shear strain gamma_ij = 2 * eps_ij, while deviatoric stress s_ij
        // has derivative d(J2)/d(sigma_xy) = 2 * s_xy => 3 / (2*denom) * 2 * s_xy = 3/denom * s_xy.
        [
            coeff_dev * dev[0] + coeff_vol,
            coeff_dev * dev[1] + coeff_vol,
            coeff_dev * dev[2] + coeff_vol,
            2.0 * coeff_dev * dev[3],
            2.0 * coeff_dev * dev[4],
            2.0 * coeff_dev * dev[5],
        ]
    }

    /// Runs the return mapping for `strain_trial = committed.strain + strain_increment` and
    /// returns `(state, was_plastic)`.
    fn integrate_point(
        &self,
        committed: &CdpState,
        strain_trial: &Vector6,
    ) -> (CdpState, bool) {
        let eps_e_trial = sub6(strain_trial, &committed.plastic_strain);
        let sigma_eff_trial = mat_vec(&self.elastic_stiffness_pa, &eps_e_trial);

        let f_trial = self.yield_function(
            &sigma_eff_trial,
            committed.eq_plastic_strain_t,
            committed.eq_plastic_strain_c,
        );

        if f_trial <= 1e-8 * self.fc0_pa {
            let d_t = committed.damage_t;
            let d_c = committed.damage_c;
            let stress_pa = apply_unilateral_damage(&sigma_eff_trial, d_t, d_c, self.w_t, self.w_c);
            return (
                CdpState {
                    strain: *strain_trial,
                    plastic_strain: committed.plastic_strain,
                    eq_plastic_strain_t: committed.eq_plastic_strain_t,
                    eq_plastic_strain_c: committed.eq_plastic_strain_c,
                    damage_t: d_t,
                    damage_c: d_c,
                    effective_stress_pa: sigma_eff_trial,
                    stress_pa,
                },
                false,
            );
        }

        // Solve scalar plastic multiplier d_lambda >= 0 along fixed flow direction n_0
        // (semi-implicit cutting-plane / closest-point along frozen flow direction).
        let n_flow = self.flow_direction(&sigma_eff_trial);
        let d0_n = mat_vec(&self.elastic_stiffness_pa, &n_flow);

        // Weight split r(sigma) determines tensile vs compressive plastic strain growth.
        let r_weight = principal_positive_weight(&sigma_eff_trial);
        let n_principal = principal_stresses_desc(&n_flow);
        let n_max = n_principal[0];
        let n_min = n_principal[2];
        let rate_t = (r_weight * n_max.max(0.0)).max(0.0);
        let rate_c = ((1.0 - r_weight) * (-n_min).max(0.0)).max(0.0);
        // Fallback so pure shear/hydrostatic states still evolve softening/hardening smoothly.
        let (rate_t, rate_c) = if rate_t + rate_c < 1e-12 {
            let n_norm = strain_norm(&n_flow);
            (r_weight * n_norm, (1.0 - r_weight) * n_norm)
        } else {
            (rate_t, rate_c)
        };

        let eval_f = |dl: f64| -> (f64, Vector6, f64, f64) {
            let s_eff = add_scaled6(&sigma_eff_trial, &d0_n, -dl);
            let et = committed.eq_plastic_strain_t + dl * rate_t;
            let ec = committed.eq_plastic_strain_c + dl * rate_c;
            (self.yield_function(&s_eff, et, ec), s_eff, et, ec)
        };

        // Find the FIRST root d_lambda > 0 of F(sigma_eff(dl), eq_t(dl), eq_c(dl)) = 0.
        // Scale step relative to ||sigma_eff_trial|| / ||D0 * n_flow|| so we never jump across
        // the stress-space origin onto the opposite branch of the yield cone.
        let s_norm = stress_norm(&sigma_eff_trial);
        let d0n_norm = stress_norm(&d0_n).max(1.0);
        let dl_origin = (s_norm / d0n_norm).max(1e-12);

        let h_fd = (1e-6 * dl_origin).min(1e-10);
        let (f_probe, _, _, _) = eval_f(h_fd);
        let df0 = (f_probe - f_trial) / h_fd;
        let dl_newton = if df0 < -1e-6 {
            (-f_trial / df0).clamp(1e-12, 2.0 * dl_origin)
        } else {
            0.1 * dl_origin
        };
        let step = (0.05 * dl_newton).min(0.02 * dl_origin).max(1e-13);

        let mut lo = 0.0_f64;
        let mut hi = step;
        let mut found = false;
        for _ in 0..200 {
            let (f_hi, _, _, _) = eval_f(hi);
            if f_hi <= 0.0 {
                found = true;
                break;
            }
            lo = hi;
            hi += step;
        }
        if !found {
            // Fallback: expand geometrically up to 2 * dl_origin.
            hi = (2.0 * dl_origin).max(hi);
        }

        // Bisection polish on the bracket [lo, hi] where f(lo) > 0 and f(hi) <= 0.
        let tol = 1e-14 * self.fc0_pa;
        let mut dl = 0.5 * (lo + hi);
        for _ in 0..54 {
            let (f_mid, _, _, _) = eval_f(dl);
            if f_mid.abs() <= tol || (hi - lo) <= 1e-15 * (1.0 + dl) {
                break;
            }
            if f_mid > 0.0 {
                lo = dl;
            } else {
                hi = dl;
            }
            dl = 0.5 * (lo + hi);
        }

        let (_, sigma_eff, eq_t, eq_c) = eval_f(dl);
        let plastic_strain = add_scaled6(&committed.plastic_strain, &n_flow, dl);
        let (_, d_t_new) = self.tensile_cohesion_and_damage(eq_t);
        let (_, d_c_new) = self.compressive_cohesion_and_damage(eq_c);
        // Damage is non-decreasing.
        let damage_t = committed.damage_t.max(d_t_new);
        let damage_c = committed.damage_c.max(d_c_new);
        let stress_pa = apply_unilateral_damage(&sigma_eff, damage_t, damage_c, self.w_t, self.w_c);

        (
            CdpState {
                strain: *strain_trial,
                plastic_strain,
                eq_plastic_strain_t: eq_t,
                eq_plastic_strain_c: eq_c,
                damage_t,
                damage_c,
                effective_stress_pa: sigma_eff,
                stress_pa,
            },
            true,
        )
    }
}

impl ConstitutiveModel for ConcreteDamagedPlasticity {
    type State = CdpState;

    fn initial_state(&self) -> Self::State {
        CdpState::default()
    }

    fn update(
        &self,
        state: &Self::State,
        strain_increment: &Vector6,
    ) -> Result<MaterialPointUpdate<Self::State>, MaterialError> {
        for &v in strain_increment {
            if !v.is_finite() {
                return Err(MaterialError::InvalidParameter(
                    "strain_increment contains a non-finite component".to_string(),
                ));
            }
        }

        let strain_trial = add_scaled6(&state.strain, strain_increment, 1.0);
        let (next_state, was_plastic) = self.integrate_point(state, &strain_trial);

        let tangent_pa = if !was_plastic {
            let factor = unilateral_stiffness_factor(
                &next_state.effective_stress_pa,
                next_state.damage_t,
                next_state.damage_c,
                self.w_t,
                self.w_c,
            );
            scale_mat6(&self.elastic_stiffness_pa, factor)
        } else {
            // Centered finite-difference tangent of the return map for consistent Newton updates.
            let h = 1e-8;
            let mut d = [[0.0_f64; 6]; 6];
            for col in 0..6 {
                let mut e_plus = strain_trial;
                let mut e_minus = strain_trial;
                e_plus[col] += h;
                e_minus[col] -= h;
                let (s_plus, _) = self.integrate_point(state, &e_plus);
                let (s_minus, _) = self.integrate_point(state, &e_minus);
                for (row, d_row) in d.iter_mut().enumerate() {
                    d_row[col] = (s_plus.stress_pa[row] - s_minus.stress_pa[row]) / (2.0 * h);
                }
            }
            d
        };

        Ok(MaterialPointUpdate {
            stress_pa: next_state.stress_pa,
            tangent_pa,
            state: next_state,
        })
    }
}

#[inline]
fn mean_and_mises(s: &Vector6) -> (f64, f64) {
    let p_mean = (s[0] + s[1] + s[2]) / 3.0;
    let d0 = s[0] - p_mean;
    let d1 = s[1] - p_mean;
    let d2 = s[2] - p_mean;
    let s_norm_sq = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]);
    (p_mean, (1.5 * s_norm_sq).sqrt())
}

#[inline]
fn deviatoric_stress(s: &Vector6) -> Vector6 {
    let p = (s[0] + s[1] + s[2]) / 3.0;
    [s[0] - p, s[1] - p, s[2] - p, s[3], s[4], s[5]]
}

#[inline]
fn strain_norm(e: &Vector6) -> f64 {
    // Tensor strain norm: eps_ij eps_ij = e0^2+e1^2+e2^2 + 0.5*(gamma_xy^2+gamma_yz^2+gamma_xz^2).
    (e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + 0.5 * (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]))
        .sqrt()
}

#[inline]
fn stress_norm(s: &Vector6) -> f64 {
    (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]))
        .sqrt()
}

/// Computes eigenvalues of a symmetric 3x3 Voigt tensor sorted descending `[s1, s2, s3]`
/// via cyclic Jacobi rotations.
fn principal_stresses_desc(s: &Vector6) -> [f64; 3] {
    let mut a = [
        [s[0], s[3], s[5]],
        [s[3], s[1], s[4]],
        [s[5], s[4], s[2]],
    ];
    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off <= 1e-15 * (a[0][0].abs() + a[1][1].abs() + a[2][2].abs() + 1.0) {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s_rot = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s_rot * arq;
        a[p][r] = a[r][p];
        a[r][q] = s_rot * arp + c * arq;
        a[q][r] = a[r][q];
    }
    let mut evals = [a[0][0], a[1][1], a[2][2]];
    evals.sort_by(|x, y| y.total_cmp(x));
    evals
}

#[inline]
fn principal_positive_weight(sigma: &Vector6) -> f64 {
    let evals = principal_stresses_desc(sigma);
    let pos_sum: f64 = evals.iter().map(|&v| v.max(0.0)).sum();
    let abs_sum: f64 = evals.iter().map(|&v| v.abs()).sum();
    if abs_sum > 1e-12 {
        (pos_sum / abs_sum).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

#[inline]
fn unilateral_stiffness_factor(
    sigma_eff: &Vector6,
    damage_t: f64,
    damage_c: f64,
    w_t: f64,
    w_c: f64,
) -> f64 {
    let r = principal_positive_weight(sigma_eff);
    let s_t = 1.0 - w_t * r;
    let s_c = 1.0 - w_c * (1.0 - r);
    (1.0 - s_t * damage_c) * (1.0 - s_c * damage_t)
}

#[inline]
fn apply_unilateral_damage(
    sigma_eff: &Vector6,
    damage_t: f64,
    damage_c: f64,
    w_t: f64,
    w_c: f64,
) -> Vector6 {
    let factor = unilateral_stiffness_factor(sigma_eff, damage_t, damage_c, w_t, w_c);
    [
        factor * sigma_eff[0],
        factor * sigma_eff[1],
        factor * sigma_eff[2],
        factor * sigma_eff[3],
        factor * sigma_eff[4],
        factor * sigma_eff[5],
    ]
}

#[inline]
fn sub6(a: &Vector6, b: &Vector6) -> Vector6 {
    [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
        a[4] - b[4],
        a[5] - b[5],
    ]
}

#[inline]
fn add_scaled6(a: &Vector6, b: &Vector6, s: f64) -> Vector6 {
    [
        a[0] + s * b[0],
        a[1] + s * b[1],
        a[2] + s * b[2],
        a[3] + s * b[3],
        a[4] + s * b[4],
        a[5] + s * b[5],
    ]
}

#[inline]
fn mat_vec(d: &Matrix6, v: &Vector6) -> Vector6 {
    let mut out = [0.0_f64; 6];
    for (o, row) in out.iter_mut().zip(d.iter()) {
        *o = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

#[inline]
fn scale_mat6(d: &Matrix6, factor: f64) -> Matrix6 {
    let mut out = *d;
    for row in &mut out {
        for v in row {
            *v *= factor;
        }
    }
    out
}

//! Discretized fiber cross-section kinematics, integration, RC patch/rebar builders,
//! `femr-design` conversions, and moment-curvature analysis.
//!
//! Section deformation vector is `[eps_0, kappa_y, kappa_z]` where:
//! - `eps_0`: centroidal axial strain (tension positive),
//! - `kappa_y`: curvature about local `+y` (`d(ry)/dx = -d^2w/dx^2`),
//! - `kappa_z`: curvature about local `+z` (`d(rz)/dx = +d^2v/dx^2`).
//!
//! Fiber strain is `eps(y, z) = eps_0 + z * kappa_y - y * kappa_z`, and integrated section
//! stress resultants are:
//! - `N   = sum(sigma_i * A_i)`
//! - `M_y = sum(z_i * sigma_i * A_i)`
//! - `M_z = sum(-y_i * sigma_i * A_i)`
//!
//! This convention matches `femr_elements::beam` local axes `[x, y, z]` identically.

use std::f64::consts::PI;

use femr_design::{RcBeamDesignResult, RcBeamInput};
use serde::{Deserialize, Serialize};

use crate::error::{ConcreteError, check_finite, check_non_negative, check_positive};
use crate::uniaxial::{UniaxialMaterial, UniaxialState};

/// Bending axis for uniaxial moment-curvature sweeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BendingAxis {
    /// Strong/weak axis `y` (drives `kappa_y`, reads `M_y`).
    Y,
    /// Strong/weak axis `z` (drives `kappa_z`, reads `M_z`).
    Z,
}

/// Single integration fiber inside a [`FiberSection`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Fiber {
    /// Local `y` coordinate of fiber centroid in meters.
    pub y_m: f64,
    /// Local `z` coordinate of fiber centroid in meters.
    pub z_m: f64,
    /// Fiber tributary area in `m^2` (`> 0`).
    pub area_m2: f64,
    /// Index into [`FiberSection::materials`].
    pub material_index: usize,
}

/// History state of all fibers in a [`FiberSection`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FiberSectionState {
    /// Committed uniaxial state per fiber in section order.
    pub fiber_states: Vec<UniaxialState>,
}

/// Integrated section response at a trial section deformation `[eps_0, kappa_y, kappa_z]`.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionResponse {
    /// Stress resultants `[N, M_y, M_z]` in `[N, N*m, N*m]`.
    pub forces: [f64; 3],
    /// Consistent `3x3` tangent stiffness `d[N, M_y, M_z] / d[eps_0, kappa_y, kappa_z]`.
    pub tangent: [[f64; 3]; 3],
    /// Updated trial state for all fibers.
    pub state: FiberSectionState,
}

/// Single point on a moment-curvature (`M-kappa`) curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MomentCurvaturePoint {
    /// Applied curvature `kappa` in `1/m`.
    pub curvature_per_m: f64,
    /// Corresponding bending moment in `N*m`.
    pub moment_nm: f64,
    /// Centroidal axial strain `eps_0` satisfying axial equilibrium.
    pub axial_strain: f64,
    /// Balanced axial force in `N`.
    pub axial_force_n: f64,
}

/// Discretized fiber cross-section for 3D nonlinear concrete beam-column elements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FiberSection {
    /// Material pool referenced by [`Fiber::material_index`].
    pub materials: Vec<UniaxialMaterial>,
    /// Discretized concrete and reinforcing steel fibers.
    pub fibers: Vec<Fiber>,
    /// Elastic Saint-Venant torsional rigidity `G * J` in `N*m^2` (`> 0`).
    pub gj_torsion_nm2: f64,
}

impl FiberSection {
    /// Creates an empty fiber section with elastic torsional rigidity `gj_torsion_nm2` (`> 0`).
    pub fn new(gj_torsion_nm2: f64) -> Result<Self, ConcreteError> {
        check_positive(gj_torsion_nm2, "gj_torsion_nm2")?;
        Ok(Self {
            materials: Vec::new(),
            fibers: Vec::new(),
            gj_torsion_nm2,
        })
    }

    /// Appends a uniaxial material to the section's material pool and returns its index.
    pub fn add_material(&mut self, material: UniaxialMaterial) -> Result<usize, ConcreteError> {
        // Validate by creating initial state.
        let _ = material.initial_state()?;
        let idx = self.materials.len();
        self.materials.push(material);
        Ok(idx)
    }

    /// Adds a single fiber at `(y_m, z_m)` with area `area_m2` and `material_index`.
    pub fn add_fiber(
        &mut self,
        y_m: f64,
        z_m: f64,
        area_m2: f64,
        material_index: usize,
    ) -> Result<(), ConcreteError> {
        check_finite(y_m, "y_m")?;
        check_finite(z_m, "z_m")?;
        check_positive(area_m2, "area_m2")?;
        if material_index >= self.materials.len() {
            return Err(ConcreteError::NotFound(format!(
                "material_index {material_index} out of bounds (len {})",
                self.materials.len()
            )));
        }
        self.fibers.push(Fiber {
            y_m,
            z_m,
            area_m2,
            material_index,
        });
        Ok(())
    }

    /// Adds a rectangular grid of fibers spanning `[y_min, y_max] x [z_min, z_max]`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rect_patch(
        &mut self,
        y_min: f64,
        y_max: f64,
        z_min: f64,
        z_max: f64,
        ny: usize,
        nz: usize,
        material_index: usize,
    ) -> Result<(), ConcreteError> {
        check_finite(y_min, "y_min")?;
        check_finite(y_max, "y_max")?;
        check_finite(z_min, "z_min")?;
        check_finite(z_max, "z_max")?;
        if y_max <= y_min || z_max <= z_min {
            return Err(ConcreteError::DegenerateGeometry(
                "rectangular patch bounds must satisfy y_max > y_min and z_max > z_min".to_string(),
            ));
        }
        if ny == 0 || nz == 0 {
            return Err(ConcreteError::InvalidParameter(
                "ny and nz must be >= 1".to_string(),
            ));
        }
        if material_index >= self.materials.len() {
            return Err(ConcreteError::NotFound(format!(
                "material_index {material_index} out of bounds"
            )));
        }

        let dy = (y_max - y_min) / ny as f64;
        let dz = (z_max - z_min) / nz as f64;
        let area = dy * dz;
        for iy in 0..ny {
            let y = y_min + (iy as f64 + 0.5) * dy;
            for iz in 0..nz {
                let z = z_min + (iz as f64 + 0.5) * dz;
                self.fibers.push(Fiber {
                    y_m: y,
                    z_m: z,
                    area_m2: area,
                    material_index,
                });
            }
        }
        Ok(())
    }

    /// Adds `num_bars` equal-area reinforcing bars evenly spaced along the segment from
    /// `(y_start, z_start)` to `(y_end, z_end)`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rebar_layer(
        &mut self,
        y_start: f64,
        z_start: f64,
        y_end: f64,
        z_end: f64,
        num_bars: usize,
        bar_area_m2: f64,
        material_index: usize,
    ) -> Result<(), ConcreteError> {
        check_finite(y_start, "y_start")?;
        check_finite(z_start, "z_start")?;
        check_finite(y_end, "y_end")?;
        check_finite(z_end, "z_end")?;
        check_positive(bar_area_m2, "bar_area_m2")?;
        if num_bars == 0 {
            return Err(ConcreteError::InvalidParameter(
                "num_bars must be >= 1".to_string(),
            ));
        }
        if material_index >= self.materials.len() {
            return Err(ConcreteError::NotFound(format!(
                "material_index {material_index} out of bounds"
            )));
        }

        if num_bars == 1 {
            self.add_fiber(
                0.5 * (y_start + y_end),
                0.5 * (z_start + z_end),
                bar_area_m2,
                material_index,
            )?;
        } else {
            let denom = (num_bars - 1) as f64;
            for i in 0..num_bars {
                let t = i as f64 / denom;
                let y = y_start + t * (y_end - y_start);
                let z = z_start + t * (z_end - z_start);
                self.add_fiber(y, z, bar_area_m2, material_index)?;
            }
        }
        Ok(())
    }

    /// Adds a concentric annular/circular concrete patch `(r_inner..r_outer)` discretized into
    /// `n_radial x n_angular` sector fibers.
    #[allow(clippy::too_many_arguments)]
    pub fn add_circular_patch(
        &mut self,
        r_inner_m: f64,
        r_outer_m: f64,
        n_radial: usize,
        n_angular: usize,
        material_index: usize,
    ) -> Result<(), ConcreteError> {
        check_non_negative(r_inner_m, "r_inner_m")?;
        check_positive(r_outer_m, "r_outer_m")?;
        if r_outer_m <= r_inner_m {
            return Err(ConcreteError::DegenerateGeometry(
                "r_outer_m must be > r_inner_m".to_string(),
            ));
        }
        if n_radial == 0 || n_angular == 0 {
            return Err(ConcreteError::InvalidParameter(
                "n_radial and n_angular must be >= 1".to_string(),
            ));
        }
        if material_index >= self.materials.len() {
            return Err(ConcreteError::NotFound(format!(
                "material_index {material_index} out of bounds"
            )));
        }

        let dr = (r_outer_m - r_inner_m) / n_radial as f64;
        let dtheta = 2.0 * PI / n_angular as f64;
        for ir in 0..n_radial {
            let r0 = r_inner_m + ir as f64 * dr;
            let r1 = r0 + dr;
            let area = 0.5 * (r1 * r1 - r0 * r0) * dtheta;
            let r_mid = 0.5 * (r0 + r1);
            for it in 0..n_angular {
                let theta = (it as f64 + 0.5) * dtheta;
                self.fibers.push(Fiber {
                    y_m: r_mid * theta.cos(),
                    z_m: r_mid * theta.sin(),
                    area_m2: area,
                    material_index,
                });
            }
        }
        Ok(())
    }

    /// Builds a reinforced concrete rectangular section centered at `(0, 0)` with width `b_m`
    /// along `y`, depth `h_m` along `z`, cover-to-bar-centroid `d_prime_m`, confined core,
    /// unconfined cover, and top/bottom longitudinal bars.
    #[allow(clippy::too_many_arguments)]
    pub fn rectangular_rc(
        b_m: f64,
        h_m: f64,
        d_prime_m: f64,
        core_concrete: UniaxialMaterial,
        cover_concrete: UniaxialMaterial,
        steel: UniaxialMaterial,
        n_bars_top: usize,
        bar_area_top_m2: f64,
        n_bars_bot: usize,
        bar_area_bot_m2: f64,
        ny: usize,
        nz: usize,
    ) -> Result<Self, ConcreteError> {
        check_positive(b_m, "b_m")?;
        check_positive(h_m, "h_m")?;
        check_positive(d_prime_m, "d_prime_m")?;
        if 2.0 * d_prime_m >= b_m || 2.0 * d_prime_m >= h_m {
            return Err(ConcreteError::DegenerateGeometry(
                "2 * d_prime_m must be strictly smaller than b_m and h_m".to_string(),
            ));
        }

        let ec = cover_concrete.initial_tangent_pa();
        let g = ec / (2.0 * (1.0 + 0.2));
        let (a, bb) = if h_m >= b_m { (h_m, b_m) } else { (b_m, h_m) };
        let j = a * bb.powi(3) * (1.0 / 3.0 - 0.21 * (bb / a) * (1.0 - (bb / a).powi(4) / 12.0));

        let mut sec = Self::new((g * j).max(1.0))?;
        let core_id = sec.add_material(core_concrete)?;
        let cover_id = sec.add_material(cover_concrete)?;
        let steel_id = sec.add_material(steel)?;

        let half_b = 0.5 * b_m;
        let half_h = 0.5 * h_m;
        let core_y = half_b - d_prime_m;
        let core_z = half_h - d_prime_m;

        // Core patch.
        sec.add_rect_patch(-core_y, core_y, -core_z, core_z, ny, nz, core_id)?;
        // Four cover strips (top, bottom, left, right).
        let n_cov = (ny / 4).max(2);
        sec.add_rect_patch(-half_b, half_b, core_z, half_h, ny, n_cov, cover_id)?;
        sec.add_rect_patch(-half_b, half_b, -half_h, -core_z, ny, n_cov, cover_id)?;
        sec.add_rect_patch(-half_b, -core_y, -core_z, core_z, n_cov, nz, cover_id)?;
        sec.add_rect_patch(core_y, half_b, -core_z, core_z, n_cov, nz, cover_id)?;

        // Top and bottom longitudinal rebar layers (at z = +core_z and z = -core_z).
        if n_bars_top > 0 {
            sec.add_rebar_layer(
                -core_y,
                core_z,
                core_y,
                core_z,
                n_bars_top,
                bar_area_top_m2,
                steel_id,
            )?;
        }
        if n_bars_bot > 0 {
            sec.add_rebar_layer(
                -core_y,
                -core_z,
                core_y,
                -core_z,
                n_bars_bot,
                bar_area_bot_m2,
                steel_id,
            )?;
        }
        Ok(sec)
    }

    /// Builds a `FiberSection` directly from a `femr-design` rectangular RC beam input and
    /// design result, using `Concrete02` for concrete and `Steel02` for longitudinal bars.
    pub fn from_femr_rc_beam(
        input: &RcBeamInput,
        design: &RcBeamDesignResult,
        concrete: UniaxialMaterial,
        steel: UniaxialMaterial,
        ny: usize,
        nz: usize,
    ) -> Result<Self, ConcreteError> {
        let d_prime = input.cover_m
            + (input.link_dia_mm * 1e-3)
            + 0.5 * (design.bar_dia_mm * 1e-3);
        let bar_area = PI * 0.25 * (design.bar_dia_mm * 1e-3).powi(2);
        Self::rectangular_rc(
            input.width_m,
            input.depth_m,
            d_prime,
            concrete,
            concrete,
            steel,
            2,
            bar_area * 0.5,
            design.bar_count as usize,
            bar_area,
            ny,
            nz,
        )
    }

    /// Returns the total cross-sectional area of all fibers in `m^2`.
    #[must_use]
    pub fn total_area_m2(&self) -> f64 {
        self.fibers.iter().map(|f| f.area_m2).sum()
    }

    /// Returns the virgin initial [`FiberSectionState`] for all fibers.
    pub fn initial_state(&self) -> Result<FiberSectionState, ConcreteError> {
        if self.fibers.is_empty() {
            return Err(ConcreteError::DegenerateGeometry(
                "FiberSection has no fibers".to_string(),
            ));
        }
        let mut fiber_states = Vec::with_capacity(self.fibers.len());
        for fiber in &self.fibers {
            let mat = self.materials.get(fiber.material_index).ok_or_else(|| {
                ConcreteError::NotFound(format!("invalid material_index {}", fiber.material_index))
            })?;
            fiber_states.push(mat.initial_state()?);
        }
        Ok(FiberSectionState { fiber_states })
    }

    /// Computes the initial elastic `3x3` section tangent stiffness `K_sec,0`.
    pub fn initial_tangent(&self) -> Result<[[f64; 3]; 3], ConcreteError> {
        let init = self.initial_state()?;
        let resp = self.evaluate(&init, [0.0, 0.0, 0.0])?;
        Ok(resp.tangent)
    }

    /// Evaluates section forces `[N, M_y, M_z]`, consistent `3x3` tangent stiffness, and trial
    /// fiber states at section deformation `[eps_0, kappa_y, kappa_z]`.
    pub fn evaluate(
        &self,
        committed: &FiberSectionState,
        deformation: [f64; 3],
    ) -> Result<SectionResponse, ConcreteError> {
        if committed.fiber_states.len() != self.fibers.len() {
            return Err(ConcreteError::InvalidParameter(format!(
                "FiberSectionState length {} does not match fiber count {}",
                committed.fiber_states.len(),
                self.fibers.len()
            )));
        }
        for &d in &deformation {
            check_finite(d, "section deformation")?;
        }

        let [eps_0, kappa_y, kappa_z] = deformation;
        let mut forces = [0.0_f64; 3];
        let mut tangent = [[0.0_f64; 3]; 3];
        let mut trial_states = Vec::with_capacity(self.fibers.len());

        for (fiber, state) in self.fibers.iter().zip(committed.fiber_states.iter()) {
            let eps = eps_0 + fiber.z_m * kappa_y - fiber.y_m * kappa_z;
            let mat = &self.materials[fiber.material_index];
            let resp = mat.evaluate(state, eps)?;
            let da = fiber.area_m2;
            let f_a = resp.stress_pa * da;
            let k_a = resp.tangent_pa * da;
            let y = fiber.y_m;
            let z = fiber.z_m;

            forces[0] += f_a;
            forces[1] += z * f_a;
            forces[2] += -y * f_a;

            tangent[0][0] += k_a;
            tangent[0][1] += z * k_a;
            tangent[0][2] += -y * k_a;
            tangent[1][1] += z * z * k_a;
            tangent[1][2] += -y * z * k_a;
            tangent[2][2] += y * y * k_a;

            trial_states.push(resp.state);
        }

        tangent[1][0] = tangent[0][1];
        tangent[2][0] = tangent[0][2];
        tangent[2][1] = tangent[1][2];

        Ok(SectionResponse {
            forces,
            tangent,
            state: FiberSectionState {
                fiber_states: trial_states,
            },
        })
    }

    /// Runs a monotonic or cyclic moment-curvature (`M-kappa`) sweep about `axis` while holding
    /// axial force `target_axial_force_n` (negative = compression) in equilibrium.
    pub fn moment_curvature(
        &self,
        axis: BendingAxis,
        target_axial_force_n: f64,
        curvatures_per_m: &[f64],
        tol_n: f64,
        max_iter: usize,
    ) -> Result<Vec<MomentCurvaturePoint>, ConcreteError> {
        check_finite(target_axial_force_n, "target_axial_force_n")?;
        check_positive(tol_n, "tol_n")?;
        if max_iter == 0 {
            return Err(ConcreteError::InvalidParameter(
                "max_iter must be >= 1".to_string(),
            ));
        }

        let mut committed = self.initial_state()?;
        let mut eps_0 = 0.0_f64;
        let mut out = Vec::with_capacity(curvatures_per_m.len());

        for &kappa in curvatures_per_m {
            check_finite(kappa, "curvature")?;
            let mut converged_resp = None;

            for _ in 0..max_iter {
                let def = match axis {
                    BendingAxis::Y => [eps_0, kappa, 0.0],
                    BendingAxis::Z => [eps_0, 0.0, kappa],
                };
                let resp = self.evaluate(&committed, def)?;
                let res = target_axial_force_n - resp.forces[0];
                if res.abs() <= tol_n {
                    converged_resp = Some(resp);
                    break;
                }
                let ea = resp.tangent[0][0];
                if ea.abs() <= 1e-6 {
                    return Err(ConcreteError::ConvergenceFailure(
                        "singular axial tangent EA during moment-curvature equilibrium".to_string(),
                    ));
                }
                eps_0 += res / ea;
            }

            let resp = converged_resp.ok_or_else(|| {
                ConcreteError::ConvergenceFailure(format!(
                    "moment-curvature axial equilibrium failed at kappa={kappa}"
                ))
            })?;
            committed = resp.state;
            let moment_nm = match axis {
                BendingAxis::Y => resp.forces[1],
                BendingAxis::Z => resp.forces[2],
            };
            out.push(MomentCurvaturePoint {
                curvature_per_m: kappa,
                moment_nm,
                axial_strain: eps_0,
                axial_force_n: resp.forces[0],
            });
        }
        Ok(out)
    }
}

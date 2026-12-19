//! OpenSees-style 3D displacement-based distributed-plasticity beam-column element
//! (`DispBeamColumn`) with fiber cross-sections and Gauss-Lobatto integration.

use femr_elements::beam_local_frame;

use crate::element::quadrature::gauss_lobatto_01;
use crate::element::{
    BeamElementResponse, basic_deformations, basic_to_local_12, global_to_local_12,
    local_to_global_12, local_to_global_stiffness_12, natural_compatibility_matrix,
};
use crate::error::ConcreteError;
use crate::section::{FiberSection, FiberSectionState};

/// 3D 2-node displacement-based nonlinear beam-column element (`DispBeamColumn`).
///
/// Uses linear axial strain and Hermite cubic curvature interpolation along the element length,
/// integrated with Gauss-Lobatto quadrature over [`FiberSection`] integration points.
#[derive(Debug, Clone, PartialEq)]
pub struct DispBeamColumn {
    /// Local coordinate frame `[x_local, y_local, z_local]` as rows.
    frame: [[f64; 3]; 3],
    /// Element length in meters.
    length_m: f64,
    /// Cross-section shared across all integration points.
    section: FiberSection,
    /// Gauss-Lobatto `(xi, weight)` points on `[0, 1]`.
    quad_points: Vec<(f64, f64)>,
}

/// History state of a [`DispBeamColumn`] element.
#[derive(Debug, Clone, PartialEq)]
pub struct DispBeamColumnState {
    /// Committed fiber section state at each integration point.
    pub section_states: Vec<FiberSectionState>,
}

impl DispBeamColumn {
    /// Creates a new `DispBeamColumn` from node coordinates `p1`, `p2`, optional `ref_vec`
    /// (matching `femr_elements::beam_local_frame`), a [`FiberSection`], and `n_ip`
    /// Gauss-Lobatto integration points (`2..=7`, typically `3..=5`).
    pub fn new(
        p1: [f64; 3],
        p2: [f64; 3],
        ref_vec: Option<[f64; 3]>,
        section: FiberSection,
        n_ip: usize,
    ) -> Result<Self, ConcreteError> {
        let (frame, length_m) = beam_local_frame(p1, p2, ref_vec)?;
        let quad_points = gauss_lobatto_01(n_ip)?;
        let _ = section.initial_state()?;
        Ok(Self {
            frame,
            length_m,
            section,
            quad_points,
        })
    }

    /// Returns the element length in meters.
    #[must_use]
    pub const fn length_m(&self) -> f64 {
        self.length_m
    }

    /// Returns the `3x3` local coordinate frame rows `[x_local, y_local, z_local]`.
    #[must_use]
    pub const fn frame(&self) -> &[[f64; 3]; 3] {
        &self.frame
    }

    /// Returns the virgin committed state for all integration points.
    pub fn initial_state(&self) -> Result<DispBeamColumnState, ConcreteError> {
        let mut section_states = Vec::with_capacity(self.quad_points.len());
        for _ in 0..self.quad_points.len() {
            section_states.push(self.section.initial_state()?);
        }
        Ok(DispBeamColumnState { section_states })
    }

    /// Evaluates the section interpolation matrix `B(xi)` (`3x5`) mapping natural deformations
    /// `[d_axial, theta_z1, theta_z2, theta_y1, theta_y2]` to `[eps_0, kappa_y, kappa_z]`.
    #[inline]
    fn section_strain_matrix(&self, xi: f64) -> [[f64; 5]; 3] {
        let inv_l = 1.0 / self.length_m;
        let n1 = (-4.0 + 6.0 * xi) * inv_l;
        let n2 = (-2.0 + 6.0 * xi) * inv_l;
        [
            [inv_l, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, n1, n2],
            [0.0, n1, n2, 0.0, 0.0],
        ]
    }

    /// Evaluates global internal force vector and `12x12` consistent tangent stiffness at trial
    /// global nodal displacements `u_global = [u1..rz1, u2..rz2]`.
    pub fn evaluate(
        &self,
        committed: &DispBeamColumnState,
        u_global: &[f64; 12],
    ) -> Result<BeamElementResponse<DispBeamColumnState>, ConcreteError> {
        if committed.section_states.len() != self.quad_points.len() {
            return Err(ConcreteError::InvalidParameter(format!(
                "DispBeamColumnState IP count {} does not match {}",
                committed.section_states.len(),
                self.quad_points.len()
            )));
        }

        let u_local = global_to_local_12(&self.frame, u_global);
        let t_bg = natural_compatibility_matrix(self.length_m);
        let q = basic_deformations(&t_bg, &u_local);

        let mut q_forces = [0.0_f64; 6];
        let mut k_basic = [[0.0_f64; 6]; 6];
        let mut trial_states = Vec::with_capacity(self.quad_points.len());

        for (&(xi, w), sec_state) in self.quad_points.iter().zip(committed.section_states.iter()) {
            let b = self.section_strain_matrix(xi);
            let mut def = [0.0_f64; 3];
            for r in 0..3 {
                for c in 0..5 {
                    def[r] += b[r][c] * q[c];
                }
            }

            let resp = self.section.evaluate(sec_state, def)?;
            let w_l = w * self.length_m;

            // q_forces[0..5] += w_l * B^T * forces
            for (c, qf) in q_forces.iter_mut().take(5).enumerate() {
                let sum: f64 = b
                    .iter()
                    .zip(resp.forces.iter())
                    .map(|(b_row, &f)| b_row[c] * f)
                    .sum();
                *qf += w_l * sum;
            }

            // k_basic[0..5][0..5] += w_l * B^T * K_sec * B
            let mut kb = [[0.0_f64; 5]; 3];
            for (kb_row, tan_row) in kb.iter_mut().zip(resp.tangent.iter()) {
                for (c, kb_cell) in kb_row.iter_mut().enumerate() {
                    *kb_cell = tan_row
                        .iter()
                        .zip(b.iter())
                        .map(|(&t_rm, b_row)| t_rm * b_row[c])
                        .sum();
                }
            }
            for i in 0..5 {
                for j in 0..5 {
                    let mut s = 0.0;
                    for r in 0..3 {
                        s += b[r][i] * kb[r][j];
                    }
                    k_basic[i][j] += w_l * s;
                }
            }

            trial_states.push(resp.state);
        }

        // Elastic Saint-Venant torsion on basic DOF 5.
        let k_tor = self.section.gj_torsion_nm2 / self.length_m;
        q_forces[5] = k_tor * q[5];
        k_basic[5][5] = k_tor;

        let (f_local, k_local) = basic_to_local_12(&t_bg, &q_forces, &k_basic);
        let internal_force_global = local_to_global_12(&self.frame, &f_local);
        let tangent_global = local_to_global_stiffness_12(&self.frame, &k_local);

        Ok(BeamElementResponse {
            internal_force_global,
            tangent_global,
            state: DispBeamColumnState {
                section_states: trial_states,
            },
        })
    }
}

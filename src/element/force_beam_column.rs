//! OpenSees-style 3D flexibility/force-based distributed-plasticity beam-column element
//! (`ForceBeamColumn`) using Gauss-Lobatto integration and iterative element state
//! determination (Spacone, Filippou & Taucer 1996 / Neuenhofer & Filippou 1997).

use femr_elements::beam_local_frame;

use crate::element::quadrature::gauss_lobatto_01;
use crate::element::{
    BeamElementResponse, basic_deformations, basic_to_local_12, global_to_local_12,
    invert_small_matrix, local_to_global_12, local_to_global_stiffness_12,
    natural_compatibility_matrix,
};
use crate::error::ConcreteError;
use crate::section::{FiberSection, FiberSectionState};

/// Default maximum internal compatibility iterations in [`ForceBeamColumn::evaluate`].
const DEFAULT_MAX_LOCAL_ITER: usize = 20;

/// Default relative energy tolerance for element state determination.
const DEFAULT_STATE_TOL: f64 = 1e-12;

/// 3D 2-node flexibility/force-based nonlinear beam-column element (`ForceBeamColumn`).
///
/// Enforces exact equilibrium interpolation `b(xi)` of axial force and bending moments along
/// the element, solving for consistent section deformations at each Gauss-Lobatto point.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceBeamColumn {
    /// Local coordinate frame `[x_local, y_local, z_local]` as rows.
    frame: [[f64; 3]; 3],
    /// Element length in meters.
    length_m: f64,
    /// Cross-section shared across all integration points.
    section: FiberSection,
    /// Gauss-Lobatto `(xi, weight)` points on `[0, 1]`.
    quad_points: Vec<(f64, f64)>,
    /// Maximum internal state-determination iterations.
    max_local_iter: usize,
    /// Element compatibility tolerance (work norm).
    state_tol: f64,
}

/// Committed history state of a [`ForceBeamColumn`] element.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceBeamColumnState {
    /// Committed basic deformations `[d_axial, theta_z1, theta_z2, theta_y1, theta_y2]`.
    pub q_basic: [f64; 5],
    /// Committed basic forces `[N, M_z1, M_z2, M_y1, M_y2]`.
    pub basic_forces: [f64; 5],
    /// Committed `5x5` basic tangent stiffness.
    pub k_basic: [[f64; 5]; 5],
    /// Committed section deformations `[eps_0, kappa_y, kappa_z]` per integration point.
    pub section_deformations: Vec<[f64; 3]>,
    /// Committed section flexibilities `f_sec = k_sec^-1` per integration point.
    pub section_flexibilities: Vec<[[f64; 3]; 3]>,
    /// Committed fiber section state per integration point.
    pub section_states: Vec<FiberSectionState>,
}

impl ForceBeamColumn {
    /// Creates a new `ForceBeamColumn` from node coordinates `p1`, `p2`, optional `ref_vec`,
    /// a [`FiberSection`], and `n_ip` Gauss-Lobatto integration points (`2..=7`, typically `5`).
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
            max_local_iter: DEFAULT_MAX_LOCAL_ITER,
            state_tol: DEFAULT_STATE_TOL,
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

    /// Equilibrium force interpolation matrix `b(xi)` (`3x5`) mapping basic forces
    /// `[N, M_z1, M_z2, M_y1, M_y2]` to section resultants `[N, M_y, M_z]`.
    #[inline]
    fn force_interpolation(xi: f64) -> [[f64; 5]; 3] {
        let b1 = xi - 1.0;
        let b2 = xi;
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, b1, b2],
            [0.0, b1, b2, 0.0, 0.0],
        ]
    }

    /// Returns the virgin committed state for all integration points.
    pub fn initial_state(&self) -> Result<ForceBeamColumnState, ConcreteError> {
        let n_ip = self.quad_points.len();
        let k_sec0 = self.section.initial_tangent()?;
        let f_sec0 = invert_small_matrix(&k_sec0)?;

        let mut f_basic = [[0.0_f64; 5]; 5];
        for &(xi, w) in &self.quad_points {
            let b = Self::force_interpolation(xi);
            let w_l = w * self.length_m;
            accumulate_bt_m_b(&mut f_basic, &b, &f_sec0, w_l);
        }
        let k_basic = invert_small_matrix(&f_basic)?;

        let mut section_states = Vec::with_capacity(n_ip);
        for _ in 0..n_ip {
            section_states.push(self.section.initial_state()?);
        }

        Ok(ForceBeamColumnState {
            q_basic: [0.0; 5],
            basic_forces: [0.0; 5],
            k_basic,
            section_deformations: vec![[0.0; 3]; n_ip],
            section_flexibilities: vec![f_sec0; n_ip],
            section_states,
        })
    }

    /// Evaluates global internal force vector and `12x12` consistent tangent stiffness at trial
    /// global nodal displacements `u_global = [u1..rz1, u2..rz2]`.
    pub fn evaluate(
        &self,
        committed: &ForceBeamColumnState,
        u_global: &[f64; 12],
    ) -> Result<BeamElementResponse<ForceBeamColumnState>, ConcreteError> {
        let n_ip = self.quad_points.len();
        if committed.section_states.len() != n_ip {
            return Err(ConcreteError::InvalidParameter(format!(
                "ForceBeamColumnState IP count {} does not match {n_ip}",
                committed.section_states.len()
            )));
        }

        let u_local = global_to_local_12(&self.frame, u_global);
        let t_bg = natural_compatibility_matrix(self.length_m);
        let q_all = basic_deformations(&t_bg, &u_local);
        let q_trial: [f64; 5] = [q_all[0], q_all[1], q_all[2], q_all[3], q_all[4]];

        let dq = [
            q_trial[0] - committed.q_basic[0],
            q_trial[1] - committed.q_basic[1],
            q_trial[2] - committed.q_basic[2],
            q_trial[3] - committed.q_basic[3],
            q_trial[4] - committed.q_basic[4],
        ];

        // Initial trial basic forces & section deformations from committed tangent.
        let mut dq_force = mat5_vec5(&committed.k_basic, &dq);
        let mut basic_forces = [0.0_f64; 5];
        for i in 0..5 {
            basic_forces[i] = committed.basic_forces[i] + dq_force[i];
        }

        let mut sec_defs = committed.section_deformations.clone();
        for (ip, &(xi, _)) in self.quad_points.iter().enumerate() {
            let b = Self::force_interpolation(xi);
            let d_sig = mat3x5_vec5(&b, &dq_force);
            let dd = mat3_vec3(&committed.section_flexibilities[ip], &d_sig);
            for k in 0..3 {
                sec_defs[ip][k] += dd[k];
            }
        }

        let mut trial_sec_states = committed.section_states.clone();
        let mut sec_flex = committed.section_flexibilities.clone();
        let mut k_basic_5 = committed.k_basic;

        for _iter in 0..self.max_local_iter {
            let mut f_basic = [[0.0_f64; 5]; 5];
            let mut v_res_total = [0.0_f64; 5];
            let mut q_int = [0.0_f64; 5];
            let mut sec_res_defs = vec![[0.0_f64; 3]; n_ip];

            for (ip, &(xi, w)) in self.quad_points.iter().enumerate() {
                let b = Self::force_interpolation(xi);
                let resp = self
                    .section
                    .evaluate(&committed.section_states[ip], sec_defs[ip])?;

                // Regularize singular section tangent slightly if concrete has fully crushed.
                let mut k_sec = resp.tangent;
                for (d, row) in k_sec.iter_mut().enumerate() {
                    if row[d].abs() < 1e-6 {
                        row[d] = 1e-6;
                    }
                }
                let f_sec = invert_small_matrix(&k_sec)?;
                sec_flex[ip] = f_sec;
                trial_sec_states[ip] = resp.state;

                let d_bar = mat3x5_vec5(&b, &basic_forces);
                let d_unbal = [
                    d_bar[0] - resp.forces[0],
                    d_bar[1] - resp.forces[1],
                    d_bar[2] - resp.forces[2],
                ];
                let r_d = mat3_vec3(&f_sec, &d_unbal);
                sec_res_defs[ip] = r_d;

                let w_l = w * self.length_m;
                accumulate_bt_m_b(&mut f_basic, &b, &f_sec, w_l);
                for c in 0..5 {
                    let mut vr = 0.0;
                    let mut qi = 0.0;
                    for r in 0..3 {
                        vr += b[r][c] * r_d[r];
                        qi += b[r][c] * (sec_defs[ip][r] + r_d[r]);
                    }
                    v_res_total[c] += w_l * vr;
                    q_int[c] += w_l * qi;
                }
            }

            k_basic_5 = invert_small_matrix(&f_basic)?;

            // Compatibility residual: q_trial - q_int == -v_res_total when sec_defs matched q_trial.
            let dq_err = [
                q_trial[0] - q_int[0],
                q_trial[1] - q_int[1],
                q_trial[2] - q_int[2],
                q_trial[3] - q_int[3],
                q_trial[4] - q_int[4],
            ];
            dq_force = mat5_vec5(&k_basic_5, &dq_err);

            // Work norm of residual.
            let work_err: f64 = dq_err
                .iter()
                .zip(dq_force.iter())
                .map(|(a, b)| (a * b).abs())
                .sum();
            let v_err: f64 = v_res_total
                .iter()
                .zip(basic_forces.iter())
                .map(|(a, b)| (a * b).abs())
                .sum();

            for i in 0..5 {
                basic_forces[i] += dq_force[i];
            }
            for (ip, &(xi, _)) in self.quad_points.iter().enumerate() {
                let b = Self::force_interpolation(xi);
                let d_sig = mat3x5_vec5(&b, &dq_force);
                let dd_f = mat3_vec3(&sec_flex[ip], &d_sig);
                for k in 0..3 {
                    sec_defs[ip][k] += sec_res_defs[ip][k] + dd_f[k];
                }
            }

            let scale = basic_forces
                .iter()
                .zip(q_trial.iter())
                .map(|(f, q)| (f * q).abs())
                .sum::<f64>()
                .max(1.0);
            if work_err + v_err <= self.state_tol * scale {
                // Re-evaluate final section states cleanly at converged sec_defs.
                for (ip, _) in self.quad_points.iter().enumerate() {
                    let resp = self
                        .section
                        .evaluate(&committed.section_states[ip], sec_defs[ip])?;
                    trial_sec_states[ip] = resp.state;
                }
                break;
            }
        }

        let k_tor = self.section.gj_torsion_nm2 / self.length_m;
        let q_forces_6 = [
            basic_forces[0],
            basic_forces[1],
            basic_forces[2],
            basic_forces[3],
            basic_forces[4],
            k_tor * q_all[5],
        ];
        let mut k_basic_6 = [[0.0_f64; 6]; 6];
        for i in 0..5 {
            for j in 0..5 {
                k_basic_6[i][j] = k_basic_5[i][j];
            }
        }
        k_basic_6[5][5] = k_tor;

        let (f_local, k_local) = basic_to_local_12(&t_bg, &q_forces_6, &k_basic_6);
        let internal_force_global = local_to_global_12(&self.frame, &f_local);
        let tangent_global = local_to_global_stiffness_12(&self.frame, &k_local);

        Ok(BeamElementResponse {
            internal_force_global,
            tangent_global,
            state: ForceBeamColumnState {
                q_basic: q_trial,
                basic_forces,
                k_basic: k_basic_5,
                section_deformations: sec_defs,
                section_flexibilities: sec_flex,
                section_states: trial_sec_states,
            },
        })
    }
}

fn mat3_vec3(m: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3x5_vec5(m: &[[f64; 5]; 3], v: &[f64; 5]) -> [f64; 3] {
    let mut out = [0.0_f64; 3];
    for r in 0..3 {
        out[r] = m[r].iter().zip(v.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

fn mat5_vec5(m: &[[f64; 5]; 5], v: &[f64; 5]) -> [f64; 5] {
    let mut out = [0.0_f64; 5];
    for r in 0..5 {
        out[r] = m[r].iter().zip(v.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

fn accumulate_bt_m_b(
    acc: &mut [[f64; 5]; 5],
    b: &[[f64; 5]; 3],
    m: &[[f64; 3]; 3],
    scale: f64,
) {
    let mut mb = [[0.0_f64; 5]; 3];
    for r in 0..3 {
        for c in 0..5 {
            mb[r][c] = m[r][0] * b[0][c] + m[r][1] * b[1][c] + m[r][2] * b[2][c];
        }
    }
    for i in 0..5 {
        for j in 0..5 {
            acc[i][j] += scale * (b[0][i] * mb[0][j] + b[1][i] * mb[1][j] + b[2][i] * mb[2][j]);
        }
    }
}

//! Distributed-plasticity nonlinear concrete beam-column elements and Gauss-Lobatto quadrature.

pub mod disp_beam_column;
pub mod force_beam_column;
pub mod quadrature;

pub use disp_beam_column::{DispBeamColumn, DispBeamColumnState};
pub use force_beam_column::{ForceBeamColumn, ForceBeamColumnState};
pub use quadrature::gauss_lobatto_01;

use crate::error::ConcreteError;

/// Element evaluation result in global 12-DOF coordinates `[node1(6), node2(6)]`.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamElementResponse<S> {
    /// Global internal force vector `f_int` in `[N, N, N, N*m, N*m, N*m, ...]`.
    pub internal_force_global: [f64; 12],
    /// Global `12x12` consistent tangent stiffness matrix `K_e`.
    pub tangent_global: [[f64; 12]; 12],
    /// Updated trial element state (commit only on step convergence).
    pub state: S,
}

/// Computes `T_bg` (`6x12`) mapping local 12-DOF displacements `[u1..rz1, u2..rz2]` to natural
/// basic deformations `[d_axial, theta_z1, theta_z2, theta_y1, theta_y2, theta_x]`.
#[must_use]
pub(crate) fn natural_compatibility_matrix(length_m: f64) -> [[f64; 12]; 6] {
    let inv_l = 1.0 / length_m;
    let mut t = [[0.0_f64; 12]; 6];
    // 0: axial u2 - u1
    t[0][0] = -1.0;
    t[0][6] = 1.0;
    // 1: theta_z1 = rz1 - (v2 - v1)/L
    t[1][1] = inv_l;
    t[1][5] = 1.0;
    t[1][7] = -inv_l;
    // 2: theta_z2 = rz2 - (v2 - v1)/L
    t[2][1] = inv_l;
    t[2][7] = -inv_l;
    t[2][11] = 1.0;
    // 3: theta_y1 = ry1 + (w2 - w1)/L (since dw/dx = -ry)
    t[3][2] = -inv_l;
    t[3][4] = 1.0;
    t[3][8] = inv_l;
    // 4: theta_y2 = ry2 + (w2 - w1)/L
    t[4][2] = -inv_l;
    t[4][8] = inv_l;
    t[4][10] = 1.0;
    // 5: torsion rx2 - rx1
    t[5][3] = -1.0;
    t[5][9] = 1.0;
    t
}

/// Rotates a 12-DOF global vector into element local coordinates using `frame` rows `[x, y, z]`.
#[must_use]
pub(crate) fn global_to_local_12(frame: &[[f64; 3]; 3], v_global: &[f64; 12]) -> [f64; 12] {
    let mut out = [0.0_f64; 12];
    for block in 0..4 {
        let off = block * 3;
        for r in 0..3 {
            out[off + r] = frame[r][0] * v_global[off]
                + frame[r][1] * v_global[off + 1]
                + frame[r][2] * v_global[off + 2];
        }
    }
    out
}

/// Rotates a 12-DOF local vector into global coordinates (`T^T * v_local`).
#[must_use]
pub(crate) fn local_to_global_12(frame: &[[f64; 3]; 3], v_local: &[f64; 12]) -> [f64; 12] {
    let mut out = [0.0_f64; 12];
    for block in 0..4 {
        let off = block * 3;
        for c in 0..3 {
            out[off + c] = frame[0][c] * v_local[off]
                + frame[1][c] * v_local[off + 1]
                + frame[2][c] * v_local[off + 2];
        }
    }
    out
}

/// Transforms a `12x12` local stiffness matrix into global coordinates (`T^T * K_local * T`).
#[must_use]
pub(crate) fn local_to_global_stiffness_12(
    frame: &[[f64; 3]; 3],
    k_local: &[[f64; 12]; 12],
) -> [[f64; 12]; 12] {
    let mut tmp = [[0.0_f64; 12]; 12];
    for i in 0..12 {
        for bj in 0..4 {
            let off = bj * 3;
            for c in 0..3 {
                tmp[i][off + c] = k_local[i][off] * frame[0][c]
                    + k_local[i][off + 1] * frame[1][c]
                    + k_local[i][off + 2] * frame[2][c];
            }
        }
    }
    let mut out = [[0.0_f64; 12]; 12];
    for bi in 0..4 {
        let off = bi * 3;
        for r in 0..3 {
            for j in 0..12 {
                out[off + r][j] = frame[0][r] * tmp[off][j]
                    + frame[1][r] * tmp[off + 1][j]
                    + frame[2][r] * tmp[off + 2][j];
            }
        }
    }
    out
}

/// Computes `T_bg * u_local` (`6`-vector of natural deformations).
#[must_use]
pub(crate) fn basic_deformations(t_bg: &[[f64; 12]; 6], u_local: &[f64; 12]) -> [f64; 6] {
    let mut q = [0.0_f64; 6];
    for (r, row) in t_bg.iter().enumerate() {
        q[r] = row.iter().zip(u_local.iter()).map(|(a, b)| a * b).sum();
    }
    q
}

/// Computes `f_local = T_bg^T * q_forces` and `k_local = T_bg^T * k_basic * T_bg`.
#[must_use]
pub(crate) fn basic_to_local_12(
    t_bg: &[[f64; 12]; 6],
    q_forces: &[f64; 6],
    k_basic: &[[f64; 6]; 6],
) -> ([f64; 12], [[f64; 12]; 12]) {
    let mut f_local = [0.0_f64; 12];
    for j in 0..12 {
        let mut sum = 0.0;
        for r in 0..6 {
            sum += t_bg[r][j] * q_forces[r];
        }
        f_local[j] = sum;
    }

    let mut kt = [[0.0_f64; 12]; 6];
    for r in 0..6 {
        for j in 0..12 {
            let mut sum = 0.0;
            for c in 0..6 {
                sum += k_basic[r][c] * t_bg[c][j];
            }
            kt[r][j] = sum;
        }
    }

    let mut k_local = [[0.0_f64; 12]; 12];
    for i in 0..12 {
        for j in 0..12 {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += t_bg[r][i] * kt[r][j];
            }
            k_local[i][j] = sum;
        }
    }
    (f_local, k_local)
}

/// Solves a small dense `n x n` linear system via Gaussian elimination with partial pivoting.
pub(crate) fn solve_small_system<const N: usize>(
    a_in: &[[f64; N]; N],
    b_in: &[f64; N],
) -> Result<[f64; N], ConcreteError> {
    let mut a = *a_in;
    let mut b = *b_in;

    for k in 0..N {
        let mut pivot_row = k;
        let mut pivot_val = a[k][k].abs();
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            if row[k].abs() > pivot_val {
                pivot_val = row[k].abs();
                pivot_row = i;
            }
        }
        if !pivot_val.is_finite() || pivot_val < 1e-18 {
            return Err(ConcreteError::ConvergenceFailure(
                "singular local flexibility/stiffness matrix in beam element".to_string(),
            ));
        }
        if pivot_row != k {
            a.swap(k, pivot_row);
            b.swap(k, pivot_row);
        }
        let (head, tail) = a.split_at_mut(k + 1);
        let pivot_row_slice = &head[k];
        let diag = pivot_row_slice[k];
        for (i_rel, row_i) in tail.iter_mut().enumerate() {
            let factor = row_i[k] / diag;
            if factor != 0.0 {
                row_i[k] = 0.0;
                for (a_ij, &a_kj) in row_i[(k + 1)..].iter_mut().zip(pivot_row_slice[(k + 1)..].iter()) {
                    *a_ij -= factor * a_kj;
                }
                b[k + 1 + i_rel] -= factor * b[k];
            }
        }
    }

    let mut x = [0.0_f64; N];
    for i in (0..N).rev() {
        let mut sum = b[i];
        for j in (i + 1)..N {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    Ok(x)
}

/// Inverts a small dense `n x n` matrix via Gaussian elimination on each unit basis vector.
pub(crate) fn invert_small_matrix<const N: usize>(
    a: &[[f64; N]; N],
) -> Result<[[f64; N]; N], ConcreteError> {
    let mut inv = [[0.0_f64; N]; N];
    for col in 0..N {
        let mut rhs = [0.0_f64; N];
        rhs[col] = 1.0;
        let x = solve_small_system(a, &rhs)?;
        for row in 0..N {
            inv[row][col] = x[row];
        }
    }
    Ok(inv)
}

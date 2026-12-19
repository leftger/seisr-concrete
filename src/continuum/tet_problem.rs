//! `femr_solver::NonlinearProblem` implementation for 3D `Tet4`/`Tet10` concrete meshes
//! using [`ConcreteDamagedPlasticity`].

use femr_core::{FemrError, SolidNodalLoad, SolidSupport, TetElements, TetMesh};
use femr_elements::{
    tet_gauss4, tet_strain_displacement_matrix, tet4_shape_gradients, tet10_jacobian,
};
use femr_material::ConstitutiveModel;
use femr_solver::{
    CpuDevice, CpuRuntime, NewtonConfig, NewtonSolution, NonlinearProblem, Runtime, SolveOptions,
    SparseCsrMatrix, solve_nonlinear_static,
};

use crate::continuum::cdp::{CdpState, ConcreteDamagedPlasticity};
use crate::sparse_util::{TripletCsrAccumulator, extract_free_submatrix};

/// Nonlinear 3D concrete continuum problem on a `Tet4`/`Tet10` mesh for
/// [`femr_solver::solve_nonlinear_static`].
#[derive(Debug, Clone)]
pub struct TetConcreteProblem<'a> {
    mesh: &'a TetMesh,
    material: ConcreteDamagedPlasticity,
    free: Vec<usize>,
    constrained: Vec<usize>,
    prescribed_m: Vec<f64>,
    f_ext: Vec<f64>,
    gauss_per_element: usize,
    committed: Vec<CdpState>,
    trial: Vec<CdpState>,
}

impl<'a> TetConcreteProblem<'a> {
    /// Creates a nonlinear concrete continuum problem from a validated `TetMesh`,
    /// [`ConcreteDamagedPlasticity`] material, translational supports, and nodal loads.
    pub fn new(
        mesh: &'a TetMesh,
        material: ConcreteDamagedPlasticity,
        supports: &[SolidSupport],
        nodal_loads: &[SolidNodalLoad],
    ) -> Result<Self, FemrError> {
        mesh.validate_topology()?;
        let n_nodes = mesh.nodes.len();
        let ndof = n_nodes * 3;
        let mut is_fixed = vec![false; ndof];
        let mut prescribed_all = vec![0.0_f64; ndof];

        for sup in supports {
            for &node in &sup.nodes {
                if node >= n_nodes {
                    return Err(FemrError::InvalidParameter(format!(
                        "support node {node} >= node count {n_nodes}"
                    )));
                }
                for d in 0..3 {
                    if sup.fixed[d] {
                        let g = node * 3 + d;
                        is_fixed[g] = true;
                        prescribed_all[g] = sup.prescribed_m[d];
                    }
                }
            }
        }

        let mut free = Vec::new();
        let mut constrained = Vec::new();
        let mut prescribed_m = Vec::new();
        for g in 0..ndof {
            if is_fixed[g] {
                constrained.push(g);
                prescribed_m.push(prescribed_all[g]);
            } else {
                free.push(g);
            }
        }

        let mut f_ext = vec![0.0_f64; ndof];
        for load in nodal_loads {
            if load.node >= n_nodes {
                return Err(FemrError::InvalidParameter(format!(
                    "nodal load node {} >= node count {n_nodes}",
                    load.node
                )));
            }
            for d in 0..3 {
                f_ext[load.node * 3 + d] += load.force_n[d];
            }
        }

        let gauss_per_element = match mesh.elements {
            TetElements::Tet4(_) => 1,
            TetElements::Tet10(_) => 4,
        };
        let committed = vec![material.initial_state(); mesh.elements.len() * gauss_per_element];
        let trial = committed.clone();

        Ok(Self {
            mesh,
            material,
            free,
            constrained,
            prescribed_m,
            f_ext,
            gauss_per_element,
            committed,
            trial,
        })
    }

    /// Returns the committed CDP Gauss-point states in element-major order.
    #[must_use]
    pub fn committed_states(&self) -> &[CdpState] {
        &self.committed
    }

    /// Returns the number of Gauss points per element (`1` for `Tet4`, `4` for `Tet10`).
    #[must_use]
    pub const fn gauss_points_per_element(&self) -> usize {
        self.gauss_per_element
    }
}

/// Solves a [`TetConcreteProblem`] on the CPU `numr` runtime via [`femr_solver::solve_nonlinear_static`].
pub fn solve_tet_concrete_cpu(
    problem: &mut TetConcreteProblem<'_>,
    config: &NewtonConfig,
    options: &SolveOptions,
) -> Result<NewtonSolution, FemrError> {
    let client = CpuRuntime::default_client(&CpuDevice::new());
    solve_nonlinear_static::<CpuRuntime, _>(&client, problem, config, options)
}

/// Solves a [`TetConcreteProblem`] using full unsymmetric Newton-Raphson with Jacobi-preconditioned
/// BiCGSTAB tangent solves (recommended for non-associative CDP plasticity and softening).
pub fn solve_tet_concrete_newton(
    problem: &mut TetConcreteProblem<'_>,
    config: &NewtonConfig,
) -> Result<NewtonSolution, FemrError> {
    config.validate()?;
    let n_dof = problem.ndof();
    let free = problem.free_dofs().to_vec();
    let nf = free.len();
    let mut u = vec![0.0_f64; n_dof];
    let mut f_target = vec![0.0_f64; n_dof];
    let mut load_steps = Vec::with_capacity(config.load_steps);
    let mut load_step_residuals = Vec::with_capacity(config.load_steps);
    let mut total_iterations = 0usize;
    let mut all_converged = true;

    for step in 1..=config.load_steps {
        let lambda = step as f64 / config.load_steps as f64;
        problem.apply_prescribed(lambda, &mut u);
        f_target.fill(0.0);
        problem.external_force(lambda, &mut f_target);
        let f_norm = free
            .iter()
            .map(|&g| f_target[g] * f_target[g])
            .sum::<f64>()
            .sqrt()
            .max(1.0);

        let mut history = Vec::new();
        let mut converged = false;
        let mut iters = 0usize;
        let mut final_res = 0.0_f64;

        for _ in 0..config.max_iterations {
            let (k_full, f_int) = problem.assemble(&u)?;
            let mut rhs = Vec::with_capacity(nf);
            let mut res_sq = 0.0_f64;
            for &g in &free {
                let r = f_target[g] - f_int[g];
                res_sq += r * r;
                rhs.push(r);
            }
            final_res = res_sq.sqrt();
            history.push(final_res);
            if final_res <= config.tolerance * f_norm {
                converged = true;
                break;
            }

            let k_ff = extract_free_submatrix(&k_full, &free)?;
            let du_f = solve_bicgstab_jacobi(&k_ff, &rhs, (config.tolerance * 1e-3).clamp(1e-13, 1e-8), (nf * 8).max(500))?;

            // Optional backtracking when enabled.
            let mut alpha = 1.0_f64;
            if matches!(config.line_search, femr_solver::LineSearch::Backtracking) {
                for _ in 0..8 {
                    let mut u_try = u.clone();
                    for (&g, &du) in free.iter().zip(du_f.iter()) {
                        u_try[g] += alpha * du;
                    }
                    let (_, f_try) = problem.assemble(&u_try)?;
                    let r_try: f64 = free
                        .iter()
                        .map(|&g| {
                            let d = f_target[g] - f_try[g];
                            d * d
                        })
                        .sum::<f64>()
                        .sqrt();
                    if r_try <= (1.0 - 1e-4 * alpha) * final_res {
                        break;
                    }
                    alpha *= 0.5;
                }
            }

            for (&g, &du) in free.iter().zip(du_f.iter()) {
                u[g] += alpha * du;
            }
            iters += 1;
        }

        if !converged {
            all_converged = false;
        }
        problem.commit(&u);
        total_iterations += iters;
        load_step_residuals.push(final_res);
        load_steps.push(femr_solver::LoadStepSummary {
            load_factor: lambda,
            iterations: iters,
            residual_norm: final_res,
            residual_history: history,
            converged,
        });
    }

    Ok(NewtonSolution {
        displacement: u,
        load_step_residuals,
        load_steps,
        total_iterations,
        converged: all_converged,
    })
}

/// Jacobi-preconditioned BiCGSTAB solver for general (possibly non-symmetric) sparse systems.
fn solve_bicgstab_jacobi(
    a: &SparseCsrMatrix,
    b: &[f64],
    rel_tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, FemrError> {
    let n = a.nrows;
    let mut inv_diag = vec![1.0_f64; n];
    for (row, d_slot) in inv_diag.iter_mut().enumerate() {
        let start = a.row_ptrs[row];
        let end = a.row_ptrs[row + 1];
        for idx in start..end {
            if a.col_indices[idx] == row && a.values[idx].abs() > 1e-18 {
                *d_slot = 1.0 / a.values[idx];
                break;
            }
        }
    }

    let b_norm = dot(b, b).sqrt();
    if b_norm == 0.0 {
        return Ok(vec![0.0; n]);
    }
    let abs_tol = rel_tol * b_norm;

    let mut x = vec![0.0_f64; n];
    let mut r = b.to_vec();
    let r_hat = r.clone();
    let mut rho = 1.0_f64;
    let mut alpha = 1.0_f64;
    let mut omega = 1.0_f64;
    let mut v = vec![0.0_f64; n];
    let mut p = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];

    for _ in 0..max_iter {
        let rho_new = dot(&r_hat, &r);
        if rho_new.abs() <= 1e-30 {
            break;
        }
        let beta = (rho_new / rho) * (alpha / omega);
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
            y[i] = inv_diag[i] * p[i];
        }
        v = a.spmv(&y)?;
        let r_hat_v = dot(&r_hat, &v);
        if r_hat_v.abs() <= 1e-30 {
            break;
        }
        alpha = rho_new / r_hat_v;

        let mut s = vec![0.0_f64; n];
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        if dot(&s, &s).sqrt() <= abs_tol {
            for i in 0..n {
                x[i] += alpha * y[i];
            }
            return Ok(x);
        }

        for i in 0..n {
            z[i] = inv_diag[i] * s[i];
        }
        let t = a.spmv(&z)?;
        let t_t = dot(&t, &t);
        if t_t <= 1e-30 {
            break;
        }
        omega = dot(&t, &s) / t_t;
        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        if dot(&r, &r).sqrt() <= abs_tol {
            return Ok(x);
        }
        if omega.abs() <= 1e-30 {
            break;
        }
        rho = rho_new;
    }

    Ok(x)
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

impl NonlinearProblem for TetConcreteProblem<'_> {
    fn ndof(&self) -> usize {
        self.mesh.nodes.len() * 3
    }

    fn free_dofs(&self) -> &[usize] {
        &self.free
    }

    fn apply_prescribed(&mut self, lambda: f64, u: &mut [f64]) {
        for (&dof, &val) in self.constrained.iter().zip(self.prescribed_m.iter()) {
            u[dof] = lambda * val;
        }
    }

    fn external_force(&self, lambda: f64, out: &mut [f64]) {
        for (o, &f) in out.iter_mut().zip(self.f_ext.iter()) {
            *o = lambda * f;
        }
    }

    fn assemble(&mut self, u: &[f64]) -> Result<(SparseCsrMatrix, Vec<f64>), FemrError> {
        let ndof = self.ndof();
        let mut acc = TripletCsrAccumulator::new(ndof, ndof);
        let mut f_int = vec![0.0_f64; ndof];

        match &self.mesh.elements {
            TetElements::Tet4(elems) => {
                let mut b_buf = [0.0_f64; 72]; // 6 * 12
                for (ei, nodes) in elems.iter().enumerate() {
                    let coords = [
                        self.mesh.nodes[nodes[0]],
                        self.mesh.nodes[nodes[1]],
                        self.mesh.nodes[nodes[2]],
                        self.mesh.nodes[nodes[3]],
                    ];
                    let (vol, grads) = tet4_shape_gradients(&coords)?;
                    tet_strain_displacement_matrix(&grads, &mut b_buf)?;
                    let mut u_e = [0.0_f64; 12];
                    for (local, &n) in nodes.iter().enumerate() {
                        u_e[local * 3] = u[n * 3];
                        u_e[local * 3 + 1] = u[n * 3 + 1];
                        u_e[local * 3 + 2] = u[n * 3 + 2];
                    }
                    let eps = multiply_b_u(&b_buf, &u_e, 12);
                    let gp = ei;
                    let d_eps = sub6(&eps, &self.committed[gp].strain);
                    let upd = self
                        .material
                        .update(&self.committed[gp], &d_eps)
                        .map_err(|e| FemrError::InvalidParameter(e.to_string()))?;
                    self.trial[gp] = upd.state;

                    scatter_bt_sigma(&b_buf, &upd.stress_pa, vol, nodes, &mut f_int);
                    scatter_bt_d_b(&b_buf, &upd.tangent_pa, vol, nodes, &mut acc);
                }
            }
            TetElements::Tet10(elems) => {
                let gauss = tet_gauss4();
                let mut b_buf = [0.0_f64; 180]; // 6 * 30
                for (ei, nodes) in elems.iter().enumerate() {
                    let coords: [[f64; 3]; 10] =
                        core::array::from_fn(|k| self.mesh.nodes[nodes[k]]);
                    let mut u_e = [0.0_f64; 30];
                    for (local, &n) in nodes.iter().enumerate() {
                        u_e[local * 3] = u[n * 3];
                        u_e[local * 3 + 1] = u[n * 3 + 1];
                        u_e[local * 3 + 2] = u[n * 3 + 2];
                    }
                    for (g, &(l_coord, weight)) in gauss.iter().enumerate() {
                        let (det_j, _, grads) = tet10_jacobian(&coords, l_coord);
                        if det_j <= 0.0 {
                            return Err(FemrError::DegenerateGeometry(format!(
                                "Tet10 element {ei} has non-positive det(J) = {det_j}"
                            )));
                        }
                        let w_vol = (det_j / 6.0) * weight;
                        tet_strain_displacement_matrix(&grads, &mut b_buf)?;
                        let eps = multiply_b_u(&b_buf, &u_e, 30);
                        let gp = ei * 4 + g;
                        let d_eps = sub6(&eps, &self.committed[gp].strain);
                        let upd = self
                            .material
                            .update(&self.committed[gp], &d_eps)
                            .map_err(|e| FemrError::InvalidParameter(e.to_string()))?;
                        self.trial[gp] = upd.state;

                        scatter_bt_sigma(&b_buf, &upd.stress_pa, w_vol, nodes, &mut f_int);
                        scatter_bt_d_b(&b_buf, &upd.tangent_pa, w_vol, nodes, &mut acc);
                    }
                }
            }
        }

        Ok((acc.build(), f_int))
    }

    fn commit(&mut self, _u: &[f64]) {
        self.committed.clone_from_slice(&self.trial);
    }
}

#[inline]
fn sub6(a: &[f64; 6], b: &[f64; 6]) -> [f64; 6] {
    [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
        a[4] - b[4],
        a[5] - b[5],
    ]
}

fn multiply_b_u(b: &[f64], u: &[f64], n_edof: usize) -> [f64; 6] {
    let mut eps = [0.0_f64; 6];
    for (r, e_r) in eps.iter_mut().enumerate() {
        let row = &b[r * n_edof..(r + 1) * n_edof];
        *e_r = row.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
    }
    eps
}

fn scatter_bt_sigma(
    b: &[f64],
    sigma: &[f64; 6],
    vol: f64,
    nodes: &[usize],
    f_int: &mut [f64],
) {
    let n_edof = nodes.len() * 3;
    for (local, &node) in nodes.iter().enumerate() {
        for d in 0..3 {
            let col = local * 3 + d;
            let mut sum = 0.0;
            for (r, &sig_r) in sigma.iter().enumerate() {
                sum += b[r * n_edof + col] * sig_r;
            }
            f_int[node * 3 + d] += vol * sum;
        }
    }
}

fn scatter_bt_d_b(
    b: &[f64],
    d_mat: &[[f64; 6]; 6],
    vol: f64,
    nodes: &[usize],
    acc: &mut TripletCsrAccumulator,
) {
    let n_edof = nodes.len() * 3;
    // db[r][col] = sum_m d_mat[r][m] * b[m][col]
    let mut db = vec![0.0_f64; 6 * n_edof];
    for r in 0..6 {
        for col in 0..n_edof {
            let mut s = 0.0;
            for m in 0..6 {
                s += d_mat[r][m] * b[m * n_edof + col];
            }
            db[r * n_edof + col] = s;
        }
    }
    for (li, &ni) in nodes.iter().enumerate() {
        for di in 0..3 {
            let ci = li * 3 + di;
            let gi = ni * 3 + di;
            for (lj, &nj) in nodes.iter().enumerate() {
                for dj in 0..3 {
                    let cj = lj * 3 + dj;
                    let gj = nj * 3 + dj;
                    let mut val = 0.0;
                    for r in 0..6 {
                        val += b[r * n_edof + ci] * db[r * n_edof + cj];
                    }
                    acc.add(gi, gj, vol * val);
                }
            }
        }
    }
}

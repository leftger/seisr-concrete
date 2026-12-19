//! OpenSees-style Batoz-Dhatt (1979) displacement-controlled nonlinear static solver and
//! cyclic reversed-loading protocol driver on top of `femr_solver::factorize_symmetric_ldlt`.

use femr_core::{NodalLoad, NodeId};
use femr_solver::{LdltConfig, factorize_symmetric_ldlt};

use crate::error::{ConcreteError, check_finite, check_positive};
use crate::solver::model::{ConcreteFrameModel, ElementState, FrameDofLayout};
use crate::sparse_util::extract_free_submatrix;

/// Configuration for [`solve_displacement_control`] and [`solve_cyclic_displacement`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplacementControlConfig {
    /// Maximum Newton-Raphson iterations per displacement step (`>= 1`).
    pub max_iterations: usize,
    /// Relative free-DOF residual tolerance (`> 0`).
    pub tolerance: f64,
    /// Minimum sub-step split factor before reporting non-convergence (`>= 1`, e.g. `16`).
    pub max_substeps_on_retry: usize,
    /// Number of load steps used to apply `constant_loads` (gravity) prior to lateral push
    /// (`>= 1`, default `1`).
    pub gravity_steps: usize,
}

impl Default for DisplacementControlConfig {
    fn default() -> Self {
        Self {
            max_iterations: 30,
            tolerance: 1e-6,
            max_substeps_on_retry: 8,
            gravity_steps: 1,
        }
    }
}

impl DisplacementControlConfig {
    /// Validates solver parameters.
    pub fn validate(&self) -> Result<(), ConcreteError> {
        if self.max_iterations == 0 {
            return Err(ConcreteError::InvalidParameter(
                "max_iterations must be >= 1".to_string(),
            ));
        }
        check_positive(self.tolerance, "tolerance")?;
        if self.max_substeps_on_retry == 0 {
            return Err(ConcreteError::InvalidParameter(
                "max_substeps_on_retry must be >= 1".to_string(),
            ));
        }
        if self.gravity_steps == 0 {
            return Err(ConcreteError::InvalidParameter(
                "gravity_steps must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Record of one converged displacement-control step (pushover or cyclic hysteresis point).
#[derive(Debug, Clone, PartialEq)]
pub struct CyclicStepRecord {
    /// Step index (`0..`).
    pub step: usize,
    /// Solved lateral load factor `lambda`.
    pub load_factor: f64,
    /// Displacement at the controlled `(node, dof)` in m (or rad for rotational DOF).
    pub controlled_displacement: f64,
    /// Total lateral reference force scale: `lambda * reference_load_on_controlled_dof` in N,
    /// or total reaction on restrained DOFs opposing reference direction.
    pub controlled_load_n: f64,
    /// Sum of nodal reactions at all restrained DOFs along the controlled DOF direction
    /// (e.g., base shear in N when controlling lateral `ux`).
    pub base_reaction_n: f64,
    /// Newton iterations used in this step.
    pub iterations: usize,
    /// Final free-DOF residual norm in N (or N*m).
    pub residual_norm: f64,
}

/// Solution returned by [`solve_displacement_control`] and [`solve_cyclic_displacement`].
#[derive(Debug, Clone, PartialEq)]
pub struct DisplacementControlSolution {
    /// Final global displacement vector (length `ndof`).
    pub displacements: Vec<f64>,
    /// Final lateral load factor `lambda`.
    pub final_load_factor: f64,
    /// Force-displacement hysteresis / pushover history per converged step.
    pub history: Vec<CyclicStepRecord>,
    /// Total Newton iterations across all steps.
    pub total_iterations: usize,
    /// Node base DOF offsets for inspecting [`Self::displacements`].
    node_base: std::collections::BTreeMap<NodeId, usize>,
}

impl DisplacementControlSolution {
    /// Returns the final 6-DOF displacement `[ux, uy, uz, rx, ry, rz]` at `node`.
    pub fn node_displacement(&self, node: NodeId) -> Result<[f64; 6], ConcreteError> {
        let base = self
            .node_base
            .get(&node)
            .copied()
            .ok_or_else(|| ConcreteError::NotFound(format!("node {node} not found")))?;
        Ok([
            self.displacements[base],
            self.displacements[base + 1],
            self.displacements[base + 2],
            self.displacements[base + 3],
            self.displacements[base + 4],
            self.displacements[base + 5],
        ])
    }
}

/// Runs a monotonic displacement-controlled pushover on `model` from `0.0` to `target_disp`
/// in `n_steps` increments on `(control_node, control_dof)` (`0..6`).
#[allow(clippy::too_many_arguments)]
pub fn solve_displacement_control(
    model: &ConcreteFrameModel,
    constant_loads: &[NodalLoad],
    reference_loads: &[NodalLoad],
    control_node: NodeId,
    control_dof: usize,
    target_disp: f64,
    n_steps: usize,
    config: &DisplacementControlConfig,
) -> Result<DisplacementControlSolution, ConcreteError> {
    check_finite(target_disp, "target_disp")?;
    if n_steps == 0 {
        return Err(ConcreteError::InvalidParameter(
            "n_steps must be >= 1".to_string(),
        ));
    }
    let mut targets = Vec::with_capacity(n_steps);
    for s in 1..=n_steps {
        targets.push(target_disp * (s as f64) / (n_steps as f64));
    }
    solve_cyclic_displacement(
        model,
        constant_loads,
        reference_loads,
        control_node,
        control_dof,
        &targets,
        config,
    )
}

/// Builds a piecewise-linear displacement history passing through `peaks`
/// (e.g. `[0.005, -0.005, 0.01, -0.01]`) with `steps_per_segment` increments per leg.
pub fn build_cyclic_protocol(
    peaks: &[f64],
    steps_per_segment: usize,
) -> Result<Vec<f64>, ConcreteError> {
    if steps_per_segment == 0 {
        return Err(ConcreteError::InvalidParameter(
            "steps_per_segment must be >= 1".to_string(),
        ));
    }
    let mut targets = Vec::with_capacity(peaks.len() * steps_per_segment);
    let mut prev = 0.0_f64;
    for &peak in peaks {
        check_finite(peak, "cyclic peak")?;
        for s in 1..=steps_per_segment {
            let t = s as f64 / steps_per_segment as f64;
            targets.push(prev + t * (peak - prev));
        }
        prev = peak;
    }
    Ok(targets)
}

/// Runs a displacement-controlled cyclic or arbitrary displacement-history nonlinear analysis on
/// `model` for target displacements `target_displacements` on `(control_node, control_dof)`.
pub fn solve_cyclic_displacement(
    model: &ConcreteFrameModel,
    constant_loads: &[NodalLoad],
    reference_loads: &[NodalLoad],
    control_node: NodeId,
    control_dof: usize,
    target_displacements: &[f64],
    config: &DisplacementControlConfig,
) -> Result<DisplacementControlSolution, ConcreteError> {
    config.validate()?;
    if control_dof >= 6 {
        return Err(ConcreteError::InvalidParameter(format!(
            "control_dof must be in 0..6, got {control_dof}"
        )));
    }
    if model.num_elements() == 0 {
        return Err(ConcreteError::DegenerateGeometry(
            "ConcreteFrameModel has no elements".to_string(),
        ));
    }

    let layout = model.build_dof_layout();
    let ctrl_base = layout.node_base.get(&control_node).copied().ok_or_else(|| {
        ConcreteError::NotFound(format!("control_node {control_node} not found"))
    })?;
    let ctrl_global = ctrl_base + control_dof;
    let ctrl_free = layout
        .free_dofs
        .iter()
        .position(|&g| g == ctrl_global)
        .ok_or_else(|| {
            ConcreteError::InvalidParameter(format!(
                "controlled DOF ({control_node}, {control_dof}) is restrained"
            ))
        })?;

    let f_const = model.assemble_nodal_loads(&layout, constant_loads)?;
    let f_ref = model.assemble_nodal_loads(&layout, reference_loads)?;
    let f_const_free: Vec<f64> = layout.free_dofs.iter().map(|&g| f_const[g]).collect();
    let f_ref_free: Vec<f64> = layout.free_dofs.iter().map(|&g| f_ref[g]).collect();
    let ref_norm: f64 = f_ref_free.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if ref_norm <= 1e-15 {
        return Err(ConcreteError::InvalidParameter(
            "reference_loads have zero norm on free DOFs".to_string(),
        ));
    }

    let mut committed = model.initial_element_states()?;
    let mut u = vec![0.0_f64; layout.ndof];
    let mut lambda = 0.0_f64;
    let mut total_iterations = 0usize;

    // 1. Apply constant (gravity) loads first if non-zero.
    let const_norm: f64 = f_const_free.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if const_norm > 1e-15 {
        total_iterations += apply_constant_loads(
            model,
            &layout,
            &f_const_free,
            &mut committed,
            &mut u,
            config,
        )?;
    }

    // 2. Execute displacement-control targets with automatic adaptive sub-stepping on retry.
    let mut history = Vec::with_capacity(target_displacements.len());
    let mut prev_target = u[ctrl_global];

    for (step_idx, &target) in target_displacements.iter().enumerate() {
        check_finite(target, "target_displacement")?;
        let step_result = advance_displacement_step(
            model,
            &layout,
            &f_const,
            &f_ref,
            &f_const_free,
            &f_ref_free,
            ctrl_global,
            ctrl_free,
            control_dof,
            prev_target,
            target,
            &mut committed,
            &mut u,
            &mut lambda,
            config,
            1,
        )?;
        total_iterations += step_result.iterations;
        prev_target = target;
        history.push(CyclicStepRecord {
            step: step_idx,
            load_factor: lambda,
            controlled_displacement: u[ctrl_global],
            controlled_load_n: lambda * f_ref[ctrl_global],
            base_reaction_n: step_result.base_reaction_n,
            iterations: step_result.iterations,
            residual_norm: step_result.residual_norm,
        });
    }

    Ok(DisplacementControlSolution {
        displacements: u,
        final_load_factor: lambda,
        history,
        total_iterations,
        node_base: layout.node_base,
    })
}

fn apply_constant_loads(
    model: &ConcreteFrameModel,
    layout: &FrameDofLayout,
    f_const_free: &[f64],
    committed: &mut Vec<ElementState>,
    u: &mut [f64],
    config: &DisplacementControlConfig,
) -> Result<usize, ConcreteError> {
    let mut total_iters = 0usize;
    let nf = layout.free_dofs.len();
    for step in 1..=config.gravity_steps {
        let factor = step as f64 / config.gravity_steps as f64;
        let f_target: Vec<f64> = f_const_free.iter().map(|&v| factor * v).collect();
        let target_norm = f_target
            .iter()
            .map(|&v| v * v)
            .sum::<f64>()
            .sqrt()
            .max(1.0);
        let mut converged = false;

        for _ in 0..config.max_iterations {
            let (k_full, f_int, trial) = model.assemble_system(layout, committed, u)?;
            let mut res_free = Vec::with_capacity(nf);
            let mut res_sq = 0.0_f64;
            for (li, &g) in layout.free_dofs.iter().enumerate() {
                let r = f_target[li] - f_int[g];
                res_sq += r * r;
                res_free.push(r);
            }
            if res_sq.sqrt() <= config.tolerance * target_norm {
                *committed = trial;
                converged = true;
                break;
            }
            let k_ff = extract_free_submatrix(&k_full, &layout.free_dofs)?;
            let ldlt = factorize_symmetric_ldlt(&k_ff, &LdltConfig::default())?;
            let du = ldlt.solve(&res_free)?;
            for (&g, &d) in layout.free_dofs.iter().zip(du.iter()) {
                u[g] += d;
            }
            total_iters += 1;
        }
        if !converged {
            return Err(ConcreteError::ConvergenceFailure(format!(
                "gravity pre-load step {step} failed to converge"
            )));
        }
    }
    Ok(total_iters)
}

struct StepOutcome {
    iterations: usize,
    residual_norm: f64,
    base_reaction_n: f64,
}

#[allow(clippy::too_many_arguments)]
fn advance_displacement_step(
    model: &ConcreteFrameModel,
    layout: &FrameDofLayout,
    f_const: &[f64],
    f_ref: &[f64],
    f_const_free: &[f64],
    f_ref_free: &[f64],
    ctrl_global: usize,
    ctrl_free: usize,
    control_dof: usize,
    u_start: f64,
    u_target: f64,
    committed: &mut Vec<ElementState>,
    u: &mut Vec<f64>,
    lambda: &mut f64,
    config: &DisplacementControlConfig,
    depth: usize,
) -> Result<StepOutcome, ConcreteError> {
    let u_backup = u.clone();
    let lambda_backup = *lambda;

    if let Some(outcome) = try_displacement_step(
        model,
        layout,
        f_const,
        f_ref,
        f_const_free,
        f_ref_free,
        ctrl_global,
        ctrl_free,
        control_dof,
        u_target,
        committed,
        u,
        lambda,
        config,
    )? {
        return Ok(outcome);
    }

    // Restore and bisect if sub-stepping budget remains.
    *u = u_backup;
    *lambda = lambda_backup;

    if depth >= config.max_substeps_on_retry {
        return Err(ConcreteError::ConvergenceFailure(format!(
            "displacement-control step to {u_target} failed after sub-stepping"
        )));
    }

    let u_mid = 0.5 * (u_start + u_target);
    let first = advance_displacement_step(
        model,
        layout,
        f_const,
        f_ref,
        f_const_free,
        f_ref_free,
        ctrl_global,
        ctrl_free,
        control_dof,
        u_start,
        u_mid,
        committed,
        u,
        lambda,
        config,
        depth + 1,
    )?;
    let second = advance_displacement_step(
        model,
        layout,
        f_const,
        f_ref,
        f_const_free,
        f_ref_free,
        ctrl_global,
        ctrl_free,
        control_dof,
        u_mid,
        u_target,
        committed,
        u,
        lambda,
        config,
        depth + 1,
    )?;

    Ok(StepOutcome {
        iterations: first.iterations + second.iterations,
        residual_norm: second.residual_norm,
        base_reaction_n: second.base_reaction_n,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_displacement_step(
    model: &ConcreteFrameModel,
    layout: &FrameDofLayout,
    f_const: &[f64],
    f_ref: &[f64],
    f_const_free: &[f64],
    f_ref_free: &[f64],
    ctrl_global: usize,
    ctrl_free: usize,
    control_dof: usize,
    u_target: f64,
    committed: &mut Vec<ElementState>,
    u: &mut [f64],
    lambda: &mut f64,
    config: &DisplacementControlConfig,
) -> Result<Option<StepOutcome>, ConcreteError> {
    let nf = layout.free_dofs.len();

    for (iters, iter) in (0..config.max_iterations).enumerate() {
        let (k_full, f_int, trial) = model.assemble_system(layout, committed, u)?;

        let mut res_free = Vec::with_capacity(nf);
        let mut res_sq = 0.0_f64;
        let mut ext_sq = 0.0_f64;
        for (li, &g) in layout.free_dofs.iter().enumerate() {
            let f_ext_i = f_const_free[li] + (*lambda) * f_ref_free[li];
            let r = f_ext_i - f_int[g];
            res_sq += r * r;
            ext_sq += f_ext_i * f_ext_i;
            res_free.push(r);
        }
        let res_norm = res_sq.sqrt();
        let ref_scale = ext_sq.sqrt().max(1.0);
        let disp_err = (u_target - u[ctrl_global]).abs();

        if iter > 0 && res_norm <= config.tolerance * ref_scale && disp_err <= 1e-12 * (1.0 + u_target.abs())
        {
            *committed = trial;
            let base_reaction_n = compute_base_reaction(
                layout,
                &f_int,
                f_const,
                f_ref,
                *lambda,
                control_dof,
            );
            return Ok(Some(StepOutcome {
                iterations: iters,
                residual_norm: res_norm,
                base_reaction_n,
            }));
        }

        let k_ff = extract_free_submatrix(&k_full, &layout.free_dofs)?;
        let ldlt = factorize_symmetric_ldlt(&k_ff, &LdltConfig::default())?;
        let du_r = ldlt.solve(&res_free)?;
        let du_q = ldlt.solve(f_ref_free)?;

        let denom = du_q[ctrl_free];
        if !denom.is_finite() || denom.abs() <= 1e-18 {
            return Ok(None);
        }
        let du_target_rem = u_target - u[ctrl_global];
        let d_lambda = (du_target_rem - du_r[ctrl_free]) / denom;
        if !d_lambda.is_finite() {
            return Ok(None);
        }

        for (li, &g) in layout.free_dofs.iter().enumerate() {
            u[g] += du_r[li] + d_lambda * du_q[li];
        }
        // Snap controlled DOF exactly to u_target to avoid floating-point drift.
        if iter == 0 || (u_target - u[ctrl_global]).abs() < 1e-12 {
            u[ctrl_global] = u_target;
        }
        *lambda += d_lambda;
    }

    Ok(None)
}

fn compute_base_reaction(
    layout: &FrameDofLayout,
    f_int: &[f64],
    f_const: &[f64],
    f_ref: &[f64],
    lambda: f64,
    control_dof: usize,
) -> f64 {
    let mut sum = 0.0_f64;
    for &g in &layout.restrained_dofs {
        if g % 6 == control_dof {
            sum += f_int[g] - (f_const[g] + lambda * f_ref[g]);
        }
    }
    sum
}

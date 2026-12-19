//! Integration tests for 3D distributed-plasticity beam-columns and cyclic pushover solver.

use seisr_concrete::{
    Concrete02, ConcreteFrameModel, DispBeamColumn, DisplacementControlConfig, FiberSection,
    ForceBeamColumn, Steel02, UniaxialMaterial, build_cyclic_protocol, solve_cyclic_displacement,
    solve_displacement_control,
};
use femr_core::{BeamSection, DofMask, ElementId, Material, MaterialId, NodalLoad, Node, NodeId};
use femr_elements::beam_global_stiffness;

#[test]
fn disp_and_force_beam_column_match_femr_elastic_3d_stiffness()
-> Result<(), Box<dyn std::error::Error>> {
    let p1 = [1.0, -0.5, 0.2];
    let p2 = [4.2, 2.1, 1.7];
    let ref_vec = Some([0.2, 0.9, 0.3]);

    let b = 0.25;
    let h = 0.40;
    let e = 32.0e9;
    let nu = 0.2;
    let mat = Material::new(
        MaterialId(1),
        "ConcreteElastic",
        femr_core::MaterialKind::Isotropic {
            elastic_modulus_pa: e,
            poisson_ratio: nu,
            density_kg_m3: 2400.0,
            thermal_coeff_per_k: 1e-5,
        },
    )?;
    let beam_sec = BeamSection::rectangular(b, h)?;
    let g = mat.shear_modulus_pa()?;

    // Reference femr Euler-Bernoulli 12x12 global stiffness.
    let k_ref = beam_global_stiffness(p1, p2, ref_vec, &beam_sec, &mat, false)?;

    // Build an elastic FiberSection with fine grid matching b * h, Iy, Iz, and exact GJ.
    let mut fsec = FiberSection::new(g * beam_sec.j_torsion_m4)?;
    let mid = fsec.add_material(UniaxialMaterial::LinearElastic {
        elastic_modulus_pa: e,
    })?;
    fsec.add_rect_patch(-0.5 * b, 0.5 * b, -0.5 * h, 0.5 * h, 24, 32, mid)?;

    let disp_elem = DispBeamColumn::new(p1, p2, ref_vec, fsec.clone(), 4)?;
    let force_elem = ForceBeamColumn::new(p1, p2, ref_vec, fsec, 4)?;

    let u_zero = [0.0; 12];
    let r_disp = disp_elem.evaluate(&disp_elem.initial_state()?, &u_zero)?;
    let r_force = force_elem.evaluate(&force_elem.initial_state()?, &u_zero)?;

    let max_k = k_ref
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);

    for (i, ref_row) in k_ref.iter().enumerate() {
        for (j, &ref_val) in ref_row.iter().enumerate() {
            assert!(
                (r_disp.tangent_global[i][j] - ref_val).abs() <= 2e-3 * max_k,
                "DispBeamColumn mismatch at ({i},{j}): {} vs {ref_val}",
                r_disp.tangent_global[i][j],
            );
            assert!(
                (r_force.tangent_global[i][j] - ref_val).abs() <= 2e-3 * max_k,
                "ForceBeamColumn mismatch at ({i},{j}): {} vs {ref_val}",
                r_force.tangent_global[i][j],
            );
        }
    }
    Ok(())
}

fn build_rc_cantilever_column(use_force_element: bool) -> Result<ConcreteFrameModel, Box<dyn std::error::Error>> {
    let core = UniaxialMaterial::Concrete02(Concrete02::from_magnitudes(
        36.0e6, 0.0024, 20.0e6, 0.010, 0.1, 2.5e6, 1.5e9,
    )?);
    let cover = UniaxialMaterial::Concrete02(Concrete02::from_magnitudes(
        30.0e6, 0.0020, 0.0, 0.004, 0.1, 2.5e6, 1.5e9,
    )?);
    let steel = UniaxialMaterial::Steel02(Steel02::new(420.0e6, 200.0e9, 0.01)?);
    let bar_a = std::f64::consts::PI * 0.010_f64.powi(2);

    let sec = FiberSection::rectangular_rc(
        0.35, 0.35, 0.04, core, cover, steel, 3, bar_a, 3, bar_a, 6, 8,
    )?;

    let mut model = ConcreteFrameModel::new();
    model.add_node(Node::with_restraint(
        NodeId(1),
        [0.0, 0.0, 0.0],
        DofMask::fixed(),
    ))?;

    if use_force_element {
        model.add_node(Node::new(NodeId(2), [0.0, 0.0, 3.0]))?;
        model.add_force_beam_column(
            ElementId(1),
            [NodeId(1), NodeId(2)],
            None,
            sec,
            5,
        )?;
    } else {
        // 8 DispBeamColumn elements along the 3.0 m cantilever to resolve base plastic hinge.
        let n_seg = 8u32;
        for i in 1..=n_seg {
            let z = 3.0 * (i as f64) / (n_seg as f64);
            model.add_node(Node::new(NodeId(i + 1), [0.0, 0.0, z]))?;
        }
        for i in 1..=n_seg {
            model.add_disp_beam_column(
                ElementId(i),
                [NodeId(i), NodeId(i + 1)],
                None,
                sec.clone(),
                3,
            )?;
        }
    }

    Ok(model)
}

#[test]
fn rc_column_pushover_force_vs_disp_beam_column() -> Result<(), Box<dyn std::error::Error>> {
    let force_model = build_rc_cantilever_column(true)?;
    let disp_model = build_rc_cantilever_column(false)?;

    let cfg = DisplacementControlConfig::default();

    let const_force = vec![NodalLoad {
        node: NodeId(2),
        forces_nm: [0.0, 0.0, -300_000.0, 0.0, 0.0, 0.0],
    }];
    let ref_force = vec![NodalLoad {
        node: NodeId(2),
        forces_nm: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }];
    let sol_force = solve_displacement_control(
        &force_model,
        &const_force,
        &ref_force,
        NodeId(2),
        0,
        0.045,
        18,
        &cfg,
    )?;

    let const_disp = vec![NodalLoad {
        node: NodeId(9),
        forces_nm: [0.0, 0.0, -300_000.0, 0.0, 0.0, 0.0],
    }];
    let ref_disp = vec![NodalLoad {
        node: NodeId(9),
        forces_nm: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }];
    let sol_disp = solve_displacement_control(
        &disp_model,
        &const_disp,
        &ref_disp,
        NodeId(9),
        0,
        0.045,
        18,
        &cfg,
    )?;

    let peak_force = sol_force
        .history
        .iter()
        .map(|r| r.controlled_load_n)
        .fold(0.0_f64, f64::max);
    let peak_disp = sol_disp
        .history
        .iter()
        .map(|r| r.controlled_load_n)
        .fold(0.0_f64, f64::max);

    // Base shear capacity should be ~ M_y / L (around 45..65 kN) and agree between models.
    assert!(peak_force > 40_000.0 && peak_force < 90_000.0, "peak_force={peak_force}");
    assert!(
        (peak_force - peak_disp).abs() / peak_force < 0.08,
        "ForceBeamColumn ({peak_force}) and DispBeamColumn ({peak_disp}) diverged"
    );
    Ok(())
}

#[test]
fn rc_column_cyclic_hysteresis_loop() -> Result<(), Box<dyn std::error::Error>> {
    let model = build_rc_cantilever_column(true)?;
    let const_loads = vec![NodalLoad {
        node: NodeId(2),
        forces_nm: [0.0, 0.0, -250_000.0, 0.0, 0.0, 0.0],
    }];
    let ref_loads = vec![NodalLoad {
        node: NodeId(2),
        forces_nm: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }];

    let targets = build_cyclic_protocol(&[0.015, -0.015, 0.045, -0.045, 0.0], 8)?;
    let sol = solve_cyclic_displacement(
        &model,
        &const_loads,
        &ref_loads,
        NodeId(2),
        0,
        &targets,
        &DisplacementControlConfig::default(),
    )?;

    assert!(sol.history.len() >= targets.len());

    // Compute dissipated hysteretic energy via trapezoidal integration of F * du.
    let mut work = 0.0_f64;
    for w in sol.history.windows(2) {
        let du = w[1].controlled_displacement - w[0].controlled_displacement;
        let f_avg = 0.5 * (w[0].controlled_load_n + w[1].controlled_load_n);
        work += f_avg * du;
    }
    assert!(work > 1000.0, "expected positive hysteretic energy dissipation, got {work}");
    Ok(())
}

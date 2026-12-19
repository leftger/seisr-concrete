//! Integration tests for 3D Concrete Damaged Plasticity (CDP) and `Tet4` nonlinear solves.

use std::collections::BTreeSet;

use seisr_concrete::{ConcreteDamagedPlasticity, TetConcreteProblem, solve_tet_concrete_newton};
use femr_core::{SolidNodalLoad, SolidSupport, TetElements, TetMesh};
use femr_material::ConstitutiveModel;
use femr_solver::{LineSearch, NewtonConfig};

#[test]
fn cdp_uniaxial_tension_compression_and_unilateral_recovery()
-> Result<(), Box<dyn std::error::Error>> {
    let cdp = ConcreteDamagedPlasticity::standard(30.0e9, 0.2, 35.0e6, 3.5e6)?;

    // 1. Uniaxial tension cracking & softening.
    let mut st = cdp.initial_state();
    let d_eps_t = [1.0e-4, -2.0e-5, -2.0e-5, 0.0, 0.0, 0.0];
    let mut peak_t = 0.0_f64;
    for _ in 0..8 {
        let upd = cdp.update(&st, &d_eps_t)?;
        st = upd.state;
        peak_t = peak_t.max(upd.stress_pa[0]);
    }
    assert!((3.0e6..=4.0e6).contains(&peak_t), "peak_t={peak_t}");
    assert!(st.damage_t > 0.2, "expected tensile damage, got {}", st.damage_t);
    assert!(st.stress_pa[0] < peak_t, "expected post-peak tensile softening");

    // Reverse into compression: unilateral recovery (w_c = 1.0) must restore compressive stiffness.
    let d_eps_c = [-4.0e-4, 8.0e-5, 8.0e-5, 0.0, 0.0, 0.0];
    let mut st_rev = st;
    for _ in 0..5 {
        let upd = cdp.update(&st_rev, &d_eps_c)?;
        st_rev = upd.state;
    }
    assert!(
        st_rev.stress_pa[0] < -20.0e6,
        "expected recovered compression stress, got {}",
        st_rev.stress_pa[0]
    );

    // 2. Uniaxial compression peak & softening (true uniaxial stress: lateral strain free via
    // small 1D Newton per increment, or check yield & hardening at uniaxial stress path).
    let mut st_comp = cdp.initial_state();
    let mut min_c = 0.0_f64;
    let mut lat = 0.0_f64;
    for step in 0..20 {
        let target_eps_x = -0.0003 * (step as f64 + 1.0);
        // Solve lateral strain eps_y = eps_z so sigma_yy = sigma_zz = 0 (true uniaxial test).
        let mut d_lat = 0.00006;
        for _ in 0..10 {
            let d_eps = [
                target_eps_x - st_comp.strain[0],
                (lat + d_lat) - st_comp.strain[1],
                (lat + d_lat) - st_comp.strain[2],
                0.0,
                0.0,
                0.0,
            ];
            let upd = cdp.update(&st_comp, &d_eps)?;
            let sig_lat = upd.stress_pa[1];
            if sig_lat.abs() < 1e3 {
                break;
            }
            let k_lat = (upd.tangent_pa[1][1] + upd.tangent_pa[1][2]).max(1.0e8);
            d_lat -= sig_lat / k_lat;
        }
        let d_eps = [
            target_eps_x - st_comp.strain[0],
            (lat + d_lat) - st_comp.strain[1],
            (lat + d_lat) - st_comp.strain[2],
            0.0,
            0.0,
            0.0,
        ];
        let upd = cdp.update(&st_comp, &d_eps)?;
        lat += d_lat;
        st_comp = upd.state;
        min_c = min_c.min(upd.stress_pa[0]);
    }
    assert!(
        min_c < -30.0e6 && min_c > -40.0e6,
        "expected uniaxial compressive peak near -35 MPa, got {min_c}"
    );
    assert!(
        st_comp.damage_c > 0.0,
        "expected compressive damage after softening"
    );

    // 3. Biaxial compression strength exceeds uniaxial fc0.
    let s_uni = [-cdp.fc0_pa * 1.01, 0.0, 0.0, 0.0, 0.0, 0.0];
    let s_bi = [-cdp.fc0_pa * 1.01, -cdp.fc0_pa * 1.01, 0.0, 0.0, 0.0, 0.0];
    assert!(cdp.yield_function(&s_uni, 0.0, 0.0) > 0.0);
    assert!(cdp.yield_function(&s_bi, 0.0, 0.0) < 0.0);
    Ok(())
}

#[test]
fn tet_concrete_problem_solves_via_femr_nonlinear_static() -> Result<(), Box<dyn std::error::Error>>
{
    // Unit cube split into 5 Tet4 elements.
    let nodes = vec![
        [0.0, 0.0, 0.0], // 0
        [1.0, 0.0, 0.0], // 1
        [1.0, 1.0, 0.0], // 2
        [0.0, 1.0, 0.0], // 3
        [0.0, 0.0, 1.0], // 4
        [1.0, 0.0, 1.0], // 5
        [1.0, 1.0, 1.0], // 6
        [0.0, 1.0, 1.0], // 7
    ];
    let elements = TetElements::Tet4(vec![
        [0, 1, 3, 4],
        [1, 2, 3, 6],
        [1, 4, 5, 6],
        [3, 4, 6, 7],
        [1, 3, 4, 6],
    ]);
    let mesh = TetMesh { nodes, elements };

    // Bottom face (z = 0) fixed in Z; node 0 fixed in XYZ; node 1 fixed in YZ (minimal rigid-body restraint).
    let supports = vec![
        SolidSupport {
            nodes: BTreeSet::from([0]),
            fixed: [true, true, true],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: BTreeSet::from([1]),
            fixed: [false, true, true],
            prescribed_m: [0.0; 3],
        },
        SolidSupport {
            nodes: BTreeSet::from([2, 3]),
            fixed: [false, false, true],
            prescribed_m: [0.0; 3],
        },
    ];
    // Consistent nodal loads for uniform -24 MPa compressive pressure on top face
    // triangles (4,5,6) and (4,6,7): tributary area weights [2/6, 1/6, 2/6, 1/6].
    let total_load = -24.0e6;
    let loads = [
        (4usize, total_load / 3.0),
        (5usize, total_load / 6.0),
        (6usize, total_load / 3.0),
        (7usize, total_load / 6.0),
    ]
    .into_iter()
    .map(|(node, fz)| SolidNodalLoad {
        node,
        force_n: [0.0, 0.0, fz],
    })
    .collect::<Vec<_>>();

    let cdp = ConcreteDamagedPlasticity::standard(30.0e9, 0.2, 35.0e6, 3.5e6)?;
    let mut problem = TetConcreteProblem::new(&mesh, cdp, &supports, &loads)?;

    let cfg = NewtonConfig {
        load_steps: 8,
        max_iterations: 30,
        tolerance: 1e-6,
        line_search: LineSearch::Backtracking,
        ..NewtonConfig::default()
    };
    let sol = solve_tet_concrete_newton(&mut problem, &cfg)?;
    assert!(sol.converged, "3D CDP Tet4 solve did not converge: {:?}", sol.load_steps);
    assert!(
        problem
            .committed_states()
            .iter()
            .any(|s| s.eq_plastic_strain_c > 0.0),
        "expected compressive plasticity in 3D Tet4 concrete cube"
    );
    Ok(())
}

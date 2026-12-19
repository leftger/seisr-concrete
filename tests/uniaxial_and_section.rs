//! Integration tests for uniaxial concrete/steel models and fiber sections.

use seisr_concrete::{
    BendingAxis, Concrete01, Concrete02, FiberSection, ManderConfinement, Steel02,
    UniaxialMaterial, UniaxialModel,
};
use femr_design::{DesignCodePack, RcBeamInput, design_rc_beam};

#[test]
fn concrete01_envelope_and_karsan_jirsa_unloading() -> Result<(), Box<dyn std::error::Error>> {
    let mat = Concrete01::from_magnitudes(30.0e6, 0.002, 6.0e6, 0.005)?;
    let s0 = mat.initial_state();

    // Tension gives zero stress.
    let r_ten = mat.evaluate(&s0, 0.0005)?;
    assert_eq!(r_ten.stress_pa, 0.0);
    assert_eq!(r_ten.tangent_pa, 0.0);

    // Peak compression at eps = -0.002 -> -30 MPa, tangent = 0.
    let r_peak = mat.evaluate(&s0, -0.002)?;
    assert!((r_peak.stress_pa - (-30.0e6)).abs() < 1e-3);
    assert!(r_peak.tangent_pa.abs() < 1e-3);

    // Softening at eps = -0.0035 (midpoint between -0.002 and -0.005 -> -18 MPa).
    let r_soft = mat.evaluate(&r_peak.state, -0.0035)?;
    assert!((r_soft.stress_pa - (-18.0e6)).abs() < 1e-3);
    assert!(r_soft.tangent_pa < 0.0);

    // Unloading from -0.0035 toward zero: stiffness should be positive and reach zero at eps_p.
    let r_unload = mat.evaluate(&r_soft.state, -0.0025)?;
    assert!(r_unload.stress_pa > -18.0e6 && r_unload.stress_pa < 0.0);
    assert!(r_unload.tangent_pa > 0.0);

    let r_open = mat.evaluate(&r_unload.state, 0.0)?;
    assert_eq!(r_open.stress_pa, 0.0);
    Ok(())
}

#[test]
fn concrete02_tension_softening_and_cyclic_hysteresis() -> Result<(), Box<dyn std::error::Error>> {
    let mat = Concrete02::from_magnitudes(35.0e6, 0.002, 7.0e6, 0.006, 0.1, 3.0e6, 2.0e9)?;
    let mut state = mat.initial_state();
    let ec0 = mat.initial_tangent_pa();
    assert!((ec0 - 35.0e9).abs() < 1e-3);

    // Tension before cracking.
    let r1 = mat.evaluate(&state, 5.0e-5)?;
    assert!((r1.stress_pa - ec0 * 5.0e-5).abs() < 1.0);
    state = r1.state;

    // Post-cracking tension softening.
    let r2 = mat.evaluate(&state, 4.0e-4)?;
    assert!(r2.stress_pa > 0.0 && r2.stress_pa < 3.0e6);
    assert!(r2.tangent_pa < 0.0);
    state = r2.state;

    // Reverse into compression past peak.
    let r3 = mat.evaluate(&state, -0.0025)?;
    assert!(r3.stress_pa < -25.0e6);
    state = r3.state;

    // Unload back toward tension.
    let r4 = mat.evaluate(&state, -0.0012)?;
    assert!(r4.stress_pa > r3.stress_pa && r4.stress_pa <= 0.0);
    assert!(r4.tangent_pa > 0.0);
    Ok(())
}

#[test]
fn concrete04_popovics_and_mander_confinement() -> Result<(), Box<dyn std::error::Error>> {
    let confined = ManderConfinement::confined_concrete04(
        30.0e6,
        26.0e9,
        0.002,
        2.5e6,
        0.015,
        420.0e6,
        0.10,
    )?;
    assert!(confined.fpc_pa < -35.0e6);
    assert!(confined.epsc0 < -0.003);
    assert!(confined.epsu < -0.01);

    let s0 = confined.initial_state();
    let r_peak = confined.evaluate(&s0, confined.epsc0)?;
    assert!((r_peak.stress_pa - confined.fpc_pa).abs() < 1.0);
    assert!(r_peak.tangent_pa.abs() < 1.0);

    // Tension softening check.
    let r_ten = confined.evaluate(&s0, 0.5 * (confined.ft_pa / confined.ec_pa + confined.etu))?;
    assert!(r_ten.stress_pa > 0.0 && r_ten.stress_pa < confined.ft_pa);
    assert!(r_ten.tangent_pa < 0.0);
    Ok(())
}

#[test]
fn steel02_bauschinger_cyclic_loop() -> Result<(), Box<dyn std::error::Error>> {
    let steel = Steel02::new(420.0e6, 200.0e9, 0.02)?;
    let mut state = steel.initial_state();

    // Load into tension past yield (eps_y = 0.0021).
    for &eps in &[0.001, 0.0021, 0.005, 0.01] {
        let r = steel.evaluate(&state, eps)?;
        state = r.state;
    }
    assert!(state.stress_pa > 420.0e6);

    // Reverse into compression and verify smooth Bauschinger transition.
    let mut min_stress = 0.0_f64;
    for i in 1..=20 {
        let eps = 0.01 - 0.02 * (i as f64 / 20.0);
        let r = steel.evaluate(&state, eps)?;
        state = r.state;
        min_stress = min_stress.min(r.stress_pa);
    }
    assert!(min_stress < -420.0e6);
    Ok(())
}

#[test]
fn fiber_section_elastic_moments_and_rc_moment_curvature() -> Result<(), Box<dyn std::error::Error>>
{
    // 1. Exact elastic rectangular section inertia check.
    let b = 0.30_f64;
    let h = 0.50_f64;
    let e = 30.0e9_f64;
    let mut el_sec = FiberSection::new(1.0e6)?;
    let mat_id = el_sec.add_material(UniaxialMaterial::LinearElastic {
        elastic_modulus_pa: e,
    })?;
    el_sec.add_rect_patch(-0.5 * b, 0.5 * b, -0.5 * h, 0.5 * h, 20, 30, mat_id)?;
    let k0 = el_sec.initial_tangent()?;
    let ea_exact = e * b * h;
    let eiy_exact = e * b * h.powi(3) / 12.0;
    let eiz_exact = e * h * b.powi(3) / 12.0;
    assert!((k0[0][0] - ea_exact).abs() / ea_exact < 1e-6);
    assert!((k0[1][1] - eiy_exact).abs() / eiy_exact < 1e-2);
    assert!((k0[2][2] - eiz_exact).abs() / eiz_exact < 1e-2);

    // 2. Reinforced concrete column moment-curvature with axial compression P = -400 kN.
    let core = UniaxialMaterial::Concrete02(Concrete02::from_magnitudes(
        38.0e6, 0.0025, 22.0e6, 0.012, 0.1, 2.5e6, 1.5e9,
    )?);
    let cover = UniaxialMaterial::Concrete02(Concrete02::from_magnitudes(
        30.0e6, 0.002, 0.0, 0.004, 0.1, 2.5e6, 1.5e9,
    )?);
    let steel = UniaxialMaterial::Steel02(Steel02::new(420.0e6, 200.0e9, 0.01)?);
    let bar_a = std::f64::consts::PI * 0.010_f64.powi(2); // 20 mm dia bar

    let rc_sec = FiberSection::rectangular_rc(
        0.35, 0.45, 0.045, core, cover, steel, 3, bar_a, 3, bar_a, 8, 12,
    )?;

    let curvatures: Vec<f64> = (1..=40).map(|i| i as f64 * 0.001).collect();
    let mk = rc_sec.moment_curvature(BendingAxis::Y, -400_000.0, &curvatures, 1.0, 30)?;
    assert_eq!(mk.len(), 40);
    for pt in &mk {
        assert!((pt.axial_force_n - (-400_000.0)).abs() <= 2.0);
    }
    let m_cr = mk[0].moment_nm;
    let m_max = mk.iter().map(|p| p.moment_nm).fold(0.0_f64, f64::max);
    assert!(m_max > m_cr && m_max > 150_000.0, "expected RC capacity > 150 kNm, got {m_max}");

    // 3. femr-design RC beam bridge.
    let beam_in = RcBeamInput {
        width_m: 0.30,
        depth_m: 0.50,
        cover_m: 0.03,
        fck_pa: 30.0e6,
        fyk_pa: 500.0e6,
        m_ed_nm: 140_000.0,
        v_ed_n: 80_000.0,
        link_dia_mm: 8.0,
        main_bar_dia_mm: 16.0,
    };
    let design = design_rc_beam(&beam_in, &DesignCodePack::builtin("eurocode-generic")?)?;
    let from_design = FiberSection::from_femr_rc_beam(&beam_in, &design, cover, steel, 6, 10)?;
    assert!(from_design.total_area_m2() > 0.14);
    Ok(())
}

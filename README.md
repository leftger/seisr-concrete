# seisr-concrete

OpenSees-inspired nonlinear reinforced concrete mechanics and solvers built on [`femr`](https://github.com/ml-rust/femr).

## Modules

- **`uniaxial`**: OpenSees-style 1D cyclic constitutive laws with committed/trial state separation:
  - `Concrete01` (Kent-Scott-Park + Karsan-Jirsa unloading/reloading, zero tension)
  - `Concrete02` (Kent-Scott-Park + linear tension softening + Mohd Yassin focal-point hysteresis)
  - `Concrete04` (Popovics compression + exponential tension softening) & `ManderConfinement`
  - `Steel02` (Giuffré-Menegotto-Pinto cyclic reinforcing steel)
- **`section`**: Discretized `FiberSection` (rectangular/circular concrete patches, rebar layers, `femr-design` RC beam conversion) and axial-balanced moment-curvature (`M-kappa`) sweeps.
- **`element`**: 3D distributed-plasticity beam-column elements with Gauss-Lobatto quadrature:
  - `DispBeamColumn` (displacement-based Hermite + axial kinematics)
  - `ForceBeamColumn` (Spacone-Filippou-Taucer flexibility/force-based element with iterative state determination)
- **`continuum`**: 3D `ConcreteDamagedPlasticity` (Lubliner-Lee-Fenves yield surface + non-associative Drucker-Prager hyperbolic flow + unilateral scalar damage) implementing `femr_material::ConstitutiveModel`, plus `TetConcreteProblem` for `femr_solver::solve_nonlinear_static`.
- **`solver`**: `ConcreteFrameModel` + Batoz-Dhatt displacement-controlled pushover & cyclic hysteresis solver (`solve_displacement_control`, `solve_cyclic_displacement`) using `femr_solver::factorize_symmetric_ldlt`.

## Units & Sign Conventions

- Canonical SI units (`m`, `N`, `Pa`, `rad`).
- Tension is positive, compression is negative across uniaxial, fiber, and continuum models (matching OpenSees and `femr-material`).

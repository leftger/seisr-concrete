//! 3D continuum Concrete Damaged Plasticity (CDP) constitutive model implementing
//! `femr_material::ConstitutiveModel` and a `Tet4`/`Tet10` `NonlinearProblem` driver.

pub mod cdp;
pub mod tet_problem;

pub use cdp::{CdpState, ConcreteDamagedPlasticity};
pub use tet_problem::{TetConcreteProblem, solve_tet_concrete_cpu, solve_tet_concrete_newton};

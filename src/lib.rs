//! OpenSees-inspired nonlinear concrete constitutive models, fiber cross-sections,
//! distributed-plasticity beam-columns, 3D Concrete Damaged Plasticity (CDP), and
//! displacement-controlled cyclic/pushover solvers built on `femr`.

#![forbid(unsafe_code)]

mod sparse_util;

pub mod continuum;
pub mod element;
pub mod error;
pub mod section;
pub mod solver;
pub mod uniaxial;

pub use continuum::{
    CdpState, ConcreteDamagedPlasticity, TetConcreteProblem, solve_tet_concrete_cpu,
    solve_tet_concrete_newton,
};
pub use element::{
    BeamElementResponse, DispBeamColumn, DispBeamColumnState, ForceBeamColumn,
    ForceBeamColumnState, gauss_lobatto_01,
};
pub use error::ConcreteError;
pub use section::{
    BendingAxis, Fiber, FiberSection, FiberSectionState, MomentCurvaturePoint, SectionResponse,
};
pub use solver::{
    ConcreteElement, ConcreteElementKind, ConcreteFrameModel, CyclicStepRecord,
    DisplacementControlConfig, DisplacementControlSolution, displacement_control::build_cyclic_protocol,
    solve_cyclic_displacement, solve_displacement_control,
};
pub use uniaxial::{
    Concrete01, Concrete01State, Concrete02, Concrete02State, Concrete04, Concrete04State,
    ManderConfinement, Steel02, Steel02State, UniaxialMaterial, UniaxialModel, UniaxialResponse,
    UniaxialState,
};

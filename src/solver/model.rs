//! 3D nonlinear reinforced concrete frame model builder using `femr-core` nodes,
//! `DofMask`, and `NodalLoad`, combined with `DispBeamColumn` and `ForceBeamColumn` elements.

use std::collections::BTreeMap;

use femr_core::{ElementId, NodalLoad, Node, NodeId};
use femr_solver::SparseCsrMatrix;

use crate::element::{
    DispBeamColumn, DispBeamColumnState, ForceBeamColumn, ForceBeamColumnState,
};
use crate::error::ConcreteError;
use crate::section::FiberSection;
use crate::sparse_util::TripletCsrAccumulator;

/// Nonlinear beam-column element kind inside a [`ConcreteFrameModel`].
#[derive(Debug, Clone, PartialEq)]
pub enum ConcreteElementKind {
    /// Displacement-based distributed-plasticity fiber beam-column (`DispBeamColumn`).
    DispBeamColumn(DispBeamColumn),
    /// Flexibility/force-based distributed-plasticity fiber beam-column (`ForceBeamColumn`).
    ForceBeamColumn(ForceBeamColumn),
}

/// Element entry in a [`ConcreteFrameModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConcreteElement {
    /// Unique element ID.
    pub id: ElementId,
    /// End node IDs `[node_i, node_j]`.
    pub nodes: [NodeId; 2],
    /// Nonlinear element formulation.
    pub kind: ConcreteElementKind,
}

#[derive(Debug, Clone)]
pub(crate) enum ElementState {
    Disp(DispBeamColumnState),
    Force(Box<ForceBeamColumnState>),
}

/// 3D nonlinear structural model for reinforced concrete frames, columns, and shear-wall
/// stick/frame models using `femr-core` nodes and loads.
#[derive(Debug, Clone, Default)]
pub struct ConcreteFrameModel {
    nodes: BTreeMap<NodeId, Node>,
    elements: Vec<ConcreteElement>,
}

impl ConcreteFrameModel {
    /// Creates an empty nonlinear concrete frame model.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a 6-DOF `femr_core::Node` (with optional boundary restraint).
    pub fn add_node(&mut self, node: Node) -> Result<(), ConcreteError> {
        if self.nodes.contains_key(&node.id) {
            return Err(ConcreteError::InvalidParameter(format!(
                "duplicate node ID {}",
                node.id
            )));
        }
        self.nodes.insert(node.id, node);
        Ok(())
    }

    /// Adds a [`DispBeamColumn`] element connecting `node_i` and `node_j`.
    pub fn add_disp_beam_column(
        &mut self,
        id: ElementId,
        nodes: [NodeId; 2],
        ref_vec: Option<[f64; 3]>,
        section: FiberSection,
        n_ip: usize,
    ) -> Result<(), ConcreteError> {
        let p1 = self.node_coords(nodes[0])?;
        let p2 = self.node_coords(nodes[1])?;
        let elem = DispBeamColumn::new(p1, p2, ref_vec, section, n_ip)?;
        self.ensure_unique_element_id(id)?;
        self.elements.push(ConcreteElement {
            id,
            nodes,
            kind: ConcreteElementKind::DispBeamColumn(elem),
        });
        Ok(())
    }

    /// Adds a [`ForceBeamColumn`] element connecting `node_i` and `node_j`.
    pub fn add_force_beam_column(
        &mut self,
        id: ElementId,
        nodes: [NodeId; 2],
        ref_vec: Option<[f64; 3]>,
        section: FiberSection,
        n_ip: usize,
    ) -> Result<(), ConcreteError> {
        let p1 = self.node_coords(nodes[0])?;
        let p2 = self.node_coords(nodes[1])?;
        let elem = ForceBeamColumn::new(p1, p2, ref_vec, section, n_ip)?;
        self.ensure_unique_element_id(id)?;
        self.elements.push(ConcreteElement {
            id,
            nodes,
            kind: ConcreteElementKind::ForceBeamColumn(elem),
        });
        Ok(())
    }

    fn node_coords(&self, id: NodeId) -> Result<[f64; 3], ConcreteError> {
        self.nodes
            .get(&id)
            .map(|n| n.coords_m)
            .ok_or_else(|| ConcreteError::NotFound(format!("node {id} not found")))
    }

    fn ensure_unique_element_id(&self, id: ElementId) -> Result<(), ConcreteError> {
        if self.elements.iter().any(|e| e.id == id) {
            return Err(ConcreteError::InvalidParameter(format!(
                "duplicate element ID {id}"
            )));
        }
        Ok(())
    }

    /// Returns the number of nodes in the model.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of elements in the model.
    #[must_use]
    pub fn num_elements(&self) -> usize {
        self.elements.len()
    }

    /// Returns the elements slice.
    #[must_use]
    pub fn elements(&self) -> &[ConcreteElement] {
        &self.elements
    }

    /// Builds deterministic node -> base DOF offset mapping and free/restrained DOF lists.
    pub(crate) fn build_dof_layout(&self) -> FrameDofLayout {
        let mut node_base = BTreeMap::new();
        let mut free_dofs = Vec::new();
        let mut restrained_dofs = Vec::new();
        for (idx, (&id, node)) in self.nodes.iter().enumerate() {
            let base = idx * 6;
            node_base.insert(id, base);
            let mask = node.restraint.as_array();
            for (local, &fixed) in mask.iter().enumerate() {
                if fixed {
                    restrained_dofs.push(base + local);
                } else {
                    free_dofs.push(base + local);
                }
            }
        }
        FrameDofLayout {
            ndof: self.nodes.len() * 6,
            node_base,
            free_dofs,
            restrained_dofs,
        }
    }

    /// Assembles a global load vector from `NodalLoad` entries.
    pub(crate) fn assemble_nodal_loads(
        &self,
        layout: &FrameDofLayout,
        loads: &[NodalLoad],
    ) -> Result<Vec<f64>, ConcreteError> {
        let mut f = vec![0.0_f64; layout.ndof];
        for load in loads {
            let base = layout.node_base.get(&load.node).copied().ok_or_else(|| {
                ConcreteError::NotFound(format!("load references unknown node {}", load.node))
            })?;
            for (d, &val) in load.forces_nm.iter().enumerate() {
                crate::error::check_finite(val, "nodal load component")?;
                f[base + d] += val;
            }
        }
        Ok(f)
    }

    pub(crate) fn initial_element_states(&self) -> Result<Vec<ElementState>, ConcreteError> {
        let mut states = Vec::with_capacity(self.elements.len());
        for elem in &self.elements {
            let st = match &elem.kind {
                ConcreteElementKind::DispBeamColumn(e) => {
                    ElementState::Disp(e.initial_state()?)
                }
                ConcreteElementKind::ForceBeamColumn(e) => {
                    ElementState::Force(Box::new(e.initial_state()?))
                }
            };
            states.push(st);
        }
        Ok(states)
    }

    /// Assembles global `(K_t, f_int, trial_states)` from `committed` states at global `u`.
    pub(crate) fn assemble_system(
        &self,
        layout: &FrameDofLayout,
        committed: &[ElementState],
        u: &[f64],
    ) -> Result<(SparseCsrMatrix, Vec<f64>, Vec<ElementState>), ConcreteError> {
        let mut acc = TripletCsrAccumulator::new(layout.ndof, layout.ndof);
        let mut f_int = vec![0.0_f64; layout.ndof];
        let mut trial_states = Vec::with_capacity(self.elements.len());

        for (elem, state) in self.elements.iter().zip(committed.iter()) {
            let b1 = layout.node_base[&elem.nodes[0]];
            let b2 = layout.node_base[&elem.nodes[1]];
            let edofs: [usize; 12] = [
                b1,
                b1 + 1,
                b1 + 2,
                b1 + 3,
                b1 + 4,
                b1 + 5,
                b2,
                b2 + 1,
                b2 + 2,
                b2 + 3,
                b2 + 4,
                b2 + 5,
            ];
            let mut u_e = [0.0_f64; 12];
            for (local, &g) in edofs.iter().enumerate() {
                u_e[local] = u[g];
            }

            match (&elem.kind, state) {
                (ConcreteElementKind::DispBeamColumn(e), ElementState::Disp(s)) => {
                    let resp = e.evaluate(s, &u_e)?;
                    for (local, &g) in edofs.iter().enumerate() {
                        f_int[g] += resp.internal_force_global[local];
                    }
                    acc.scatter_dense(&edofs, &resp.tangent_global);
                    trial_states.push(ElementState::Disp(resp.state));
                }
                (ConcreteElementKind::ForceBeamColumn(e), ElementState::Force(s)) => {
                    let resp = e.evaluate(s, &u_e)?;
                    for (local, &g) in edofs.iter().enumerate() {
                        f_int[g] += resp.internal_force_global[local];
                    }
                    acc.scatter_dense(&edofs, &resp.tangent_global);
                    trial_states.push(ElementState::Force(Box::new(resp.state)));
                }
                _ => {
                    return Err(ConcreteError::InvalidParameter(
                        "element and state variant mismatch".to_string(),
                    ));
                }
            }
        }

        Ok((acc.build(), f_int, trial_states))
    }
}

pub(crate) struct FrameDofLayout {
    pub(crate) ndof: usize,
    pub(crate) node_base: BTreeMap<NodeId, usize>,
    pub(crate) free_dofs: Vec<usize>,
    pub(crate) restrained_dofs: Vec<usize>,
}

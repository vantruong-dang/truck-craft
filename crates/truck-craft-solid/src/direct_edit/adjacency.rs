//! Deterministic topology adjacency graph for direct B-rep editing.

use rustc_hash::FxHashMap as HashMap;
use truck_craft_geometry::prelude::*;
use truck_craft_modeling::{
    Curve as ModelCurve, Face as ModelFace, Shell as ModelShell, Surface as ModelSurface,
};
use truck_craft_topology::{EdgeId, FaceId, VertexId};

use super::SolidError;

pub(crate) type ModelFaceId = FaceId<ModelSurface>;
pub(crate) type ModelEdgeId = EdgeId<ModelCurve>;
pub(crate) type ModelVertexId = VertexId<Point3>;
type SolidResult<T> = std::result::Result<T, SolidError>;

/// One face-wire reference to an edge inside a shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EdgeUse {
    pub(crate) face_idx: usize,
    pub(crate) wire_idx: usize,
}

/// Deterministic indexed view of one closed shell.
pub(crate) struct ShellTopology {
    pub(crate) faces: Vec<ModelFace>,
    pub(crate) face_index: HashMap<ModelFaceId, usize>,
    pub(crate) edge_uses: HashMap<ModelEdgeId, Vec<EdgeUse>>,
    pub(crate) vertex_faces: HashMap<ModelVertexId, Vec<usize>>,
}

impl ShellTopology {
    /// Builds an indexed topology view from a shell in canonical traversal order.
    pub(crate) fn from_shell(shell: &ModelShell) -> Self {
        let faces: Vec<ModelFace> = shell.face_iter().cloned().collect();
        let mut face_index: HashMap<ModelFaceId, usize> =
            HashMap::with_capacity_and_hasher(faces.len(), Default::default());
        let mut edge_uses: HashMap<ModelEdgeId, Vec<EdgeUse>> = HashMap::default();
        let mut vertex_faces: HashMap<ModelVertexId, Vec<usize>> = HashMap::default();

        for (face_idx, face) in faces.iter().enumerate() {
            face_index.insert(face.id(), face_idx);
            for (wire_idx, wire) in face.boundaries().iter().enumerate() {
                for edge in wire.edge_iter() {
                    edge_uses
                        .entry(edge.id())
                        .or_default()
                        .push(EdgeUse { face_idx, wire_idx });
                    for vertex in [edge.front(), edge.back()] {
                        let incident = vertex_faces.entry(vertex.id()).or_default();
                        if !incident.contains(&face_idx) {
                            incident.push(face_idx);
                        }
                    }
                }
            }
        }

        Self {
            faces,
            face_index,
            edge_uses,
            vertex_faces,
        }
    }

    /// Resolves a deduplicated slice of [`FaceId`] values to canonical face indices.
    pub(crate) fn resolve_selection(&self, selected: &[ModelFaceId]) -> SolidResult<Vec<usize>> {
        if selected.is_empty() {
            return Err(SolidError::InvalidSelection("face selection is empty"));
        }
        let mut seen: HashMap<ModelFaceId, ()> =
            HashMap::with_capacity_and_hasher(selected.len(), Default::default());
        let mut indices = Vec::with_capacity(selected.len());
        for &face_id in selected {
            if seen.insert(face_id, ()).is_some() {
                return Err(SolidError::InvalidSelection(
                    "face selection contains duplicate face ids",
                ));
            }
            let Some(&idx) = self.face_index.get(&face_id) else {
                return Err(SolidError::InvalidSelection(
                    "face selection contains an unknown face id",
                ));
            };
            indices.push(idx);
        }
        Ok(indices)
    }

    /// Returns a boolean mask marking faces in `selected_indices`.
    pub(crate) fn selection_mask(&self, selected_indices: &[usize]) -> Vec<bool> {
        let mut mask = vec![false; self.faces.len()];
        for &idx in selected_indices {
            if let Some(slot) = mask.get_mut(idx) {
                *slot = true;
            }
        }
        mask
    }

    /// Returns `true` when every edge crossing between `selected` and kept faces
    /// constitutes an entire boundary wire on its incident kept face.
    ///
    /// This characterizes closed inner-loop features such as through-holes,
    /// hole rows, and blind pockets.
    pub(crate) fn is_isolated_inner_loop_feature(&self, selected: &[bool]) -> bool {
        let mut touched_wires: Vec<(usize, usize)> = Vec::new();
        for (face_idx, face) in self.faces.iter().enumerate() {
            if selected[face_idx] {
                continue;
            }
            for (wire_idx, wire) in face.boundaries().iter().enumerate() {
                let mut has_selected = false;
                let mut has_kept = false;
                for edge in wire.edge_iter() {
                    let Some(uses) = self.edge_uses.get(&edge.id()) else {
                        return false;
                    };
                    let touches_selected = uses.iter().any(|u| selected[u.face_idx]);
                    if touches_selected {
                        has_selected = true;
                    } else {
                        has_kept = true;
                    }
                }
                if has_selected && has_kept {
                    return false;
                }
                if has_selected {
                    touched_wires.push((face_idx, wire_idx));
                }
            }
        }
        if touched_wires.is_empty() {
            return false;
        }
        // Every kept face must retain at least one wire after dropping touched wires.
        for (face_idx, face) in self.faces.iter().enumerate() {
            if selected[face_idx] {
                continue;
            }
            let remaining = (0..face.boundaries().len())
                .filter(|wire_idx| !touched_wires.contains(&(face_idx, *wire_idx)))
                .count();
            if remaining == 0 {
                return false;
            }
        }
        true
    }

    /// Computes the `(face_idx, wire_idx)` wires on kept faces whose edges are
    /// all shared with the selected faces.
    pub(crate) fn fully_shared_kept_wires(&self, selected: &[bool]) -> Vec<(usize, usize)> {
        let mut wires = Vec::new();
        for (face_idx, face) in self.faces.iter().enumerate() {
            if selected[face_idx] {
                continue;
            }
            for (wire_idx, wire) in face.boundaries().iter().enumerate() {
                let all_shared = !wire.is_empty()
                    && wire.edge_iter().all(|edge| {
                        self.edge_uses
                            .get(&edge.id())
                            .is_some_and(|uses| uses.iter().any(|u| selected[u.face_idx]))
                    });
                if all_shared {
                    wires.push((face_idx, wire_idx));
                }
            }
        }
        wires
    }

    /// Computes the deterministic bounding-box diagonal of the shell vertices.
    pub(crate) fn bounding_scale(&self) -> f64 {
        let mut bbox = BoundingBox::<Point3>::new();
        for face in &self.faces {
            for wire in face.boundaries() {
                for edge in wire.edge_iter() {
                    bbox.push(edge.front().point());
                    bbox.push(edge.back().point());
                }
            }
        }
        if bbox.is_empty() {
            0.0
        } else {
            bbox.diagonal().magnitude()
        }
    }

    /// Returns the sorted list of kept-face indices adjacent to `selected`.
    pub(crate) fn adjacent_kept_faces(&self, selected: &[bool]) -> Vec<usize> {
        let mut adj = Vec::new();
        for (face_idx, face) in self.faces.iter().enumerate() {
            if !selected[face_idx] {
                continue;
            }
            for wire in face.boundaries() {
                for edge in wire.edge_iter() {
                    if let Some(uses) = self.edge_uses.get(&edge.id()) {
                        for u in uses {
                            if !selected[u.face_idx] && !adj.contains(&u.face_idx) {
                                adj.push(u.face_idx);
                            }
                        }
                    }
                }
            }
        }
        adj.sort_unstable();
        adj
    }

    /// Returns the curve of an edge if it is shared with another face in `self`.
    #[allow(dead_code)]
    pub(crate) fn edge_curve_by_id(&self, edge_id: ModelEdgeId) -> Option<ModelCurve> {
        for face in &self.faces {
            for wire in face.boundaries() {
                if let Some(edge) = wire.edge_iter().find(|edge| edge.id() == edge_id) {
                    return Some(edge.curve());
                }
            }
        }
        None
    }
}

/// Checks whether a shell contains a given face id.
#[allow(dead_code)]
pub(crate) fn shell_contains_face(shell: &ModelShell, face_id: ModelFaceId) -> bool {
    shell.face_iter().any(|face| face.id() == face_id)
}

/// Rebuilds a face keeping the same orientation and surface, replacing its boundary wires.
pub(crate) fn rebuild_face_with_wires(
    original: &ModelFace,
    wires: Vec<truck_craft_modeling::Wire>,
    surface: ModelSurface,
) -> SolidResult<ModelFace> {
    let mut face = ModelFace::try_new(wires, surface)
        .map_err(|_| SolidError::InvalidOutput("failed to rebuild face with updated wires"))?;
    if !original.orientation() {
        face.invert();
    }
    Ok(face)
}

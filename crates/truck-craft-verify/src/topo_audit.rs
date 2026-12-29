//! Topology-first B-Rep audit: Euler-Poincare characteristic, genus,
//! half-edge manifold checks and optional analytic edge-face deviation.
//!
//! The audit works directly on the B-Rep topology and never invokes a
//! tessellator or an external mesher. The topology pass is linear in the
//! number of face-edge uses and is designed to reject broken shells before any
//! expensive geometric work runs.

use crate::FailureTriage;
use crate::measure_edge_face_deviation;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use truck_craft_geometry::prelude::{
    BoundedCurve, ParametricCurve, ParametricSurface, Point3, SearchParameter, SurfaceParameter,
};
use truck_craft_topology::{EdgeId, Shell, VertexId};

/// Summary of one topology-first B-Rep audit.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TopoAuditReport {
    /// Number of supplied shells.
    pub shells: usize,
    /// Number of unique vertices reached by shell edges.
    pub vertices: usize,
    /// Number of unique edges reached by shell boundaries.
    pub edges: usize,
    /// Number of faces across all shells.
    pub faces: usize,
    /// Number of boundary wire loops across all faces.
    pub boundary_wires: usize,
    /// Number of connected components across all supplied shells.
    pub connected_components: usize,
    /// Euler-Poincare characteristic `V - E + sum(2 - loops)`.
    pub euler_characteristic: i128,
    /// Total genus of the closed oriented manifold, when the topology is valid.
    pub genus: Option<i32>,
    /// Expected total genus supplied by the caller, if known.
    pub expected_genus: Option<i32>,
    /// Whether `genus` differs from `expected_genus`.
    pub genus_mismatch: bool,
    /// Edges used by exactly one face-half-edge.
    pub open_edges: usize,
    /// Edges used by more than two face-half-edges.
    pub non_manifold_edges: usize,
    /// Two-use edges whose incident half-edges have the same orientation.
    pub orientation_conflicts: usize,
    /// Boundary wires that are empty or not closed and continuous.
    pub broken_wires: usize,
    /// Vertices whose incident half-edges form more than one fan.
    pub singular_vertices: usize,
    /// Largest sampled edge-to-carrier deviation, when geometry was sampled.
    pub max_edge_face_deviation: Option<f64>,
    /// Largest sampled vertex-to-edge-polyline deviation, when sampled.
    pub max_vertex_edge_deviation: Option<f64>,
}

impl TopoAuditReport {
    /// Whether every half-edge is paired into a closed oriented manifold and
    /// the Euler-Poincare genus is well defined.
    pub fn is_closed_manifold(&self) -> bool {
        self.shells > 0
            && self.faces > 0
            && self.open_edges == 0
            && self.non_manifold_edges == 0
            && self.orientation_conflicts == 0
            && self.broken_wires == 0
            && self.singular_vertices == 0
            && self.genus.is_some()
    }

    /// Whether the topology pass and optional deviation samples pass.
    pub fn passed(&self, tolerance: f64) -> bool {
        let tolerance_ok = tolerance.is_finite() && tolerance > 0.0;
        let topology_ok = self.is_closed_manifold() && !self.genus_mismatch;
        let geometry_ok = match (self.max_edge_face_deviation, self.max_vertex_edge_deviation) {
            (None, None) => true,
            (Some(edge), Some(vertex)) => {
                edge.is_finite() && vertex.is_finite() && edge <= tolerance && vertex <= tolerance
            }
            _ => false,
        };
        tolerance_ok && topology_ok && geometry_ok
    }

    /// Stable triage signature for a genus mismatch.
    pub fn primary_signature(&self) -> Option<FailureTriage> {
        self.genus_mismatch
            .then_some(FailureTriage::TopoGenusMismatch)
    }

    /// Human-readable tagged failure description when the audit fails.
    pub fn failure_message(&self, label: &str) -> Option<String> {
        if self.genus_mismatch {
            Some(format!(
                "[{}] {label}: genus {:?} does not match expected {:?} \
                 (V={}, E={}, F={}, loops={}, components={}, chi={})",
                FailureTriage::TopoGenusMismatch.code(),
                self.genus,
                self.expected_genus,
                self.vertices,
                self.edges,
                self.faces,
                self.boundary_wires,
                self.connected_components,
                self.euler_characteristic
            ))
        } else if !self.is_closed_manifold() {
            Some(format!(
                "{label}: topology audit failed \
                 (open_edges={}, non_manifold_edges={}, orientation_conflicts={}, \
                  broken_wires={}, singular_vertices={}, genus={:?})",
                self.open_edges,
                self.non_manifold_edges,
                self.orientation_conflicts,
                self.broken_wires,
                self.singular_vertices,
                self.genus
            ))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct EdgeUse {
    count: usize,
    orientations: [usize; 2],
}

#[derive(Clone, Debug, Default)]
struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn add(&mut self) -> usize {
        let index = self.parent.len();
        self.parent.push(index);
        self.rank.push(0);
        index
    }

    fn find(&mut self, mut index: usize) -> usize {
        while self.parent[index] != index {
            let parent = self.parent[index];
            self.parent[index] = self.parent[parent];
            index = self.parent[index];
        }
        index
    }

    fn union(&mut self, left: usize, right: usize) {
        let left_root = self.find(left);
        let right_root = self.find(right);
        if left_root == right_root {
            return;
        }
        if self.rank[left_root] < self.rank[right_root] {
            self.parent[left_root] = right_root;
        } else if self.rank[left_root] > self.rank[right_root] {
            self.parent[right_root] = left_root;
        } else {
            self.parent[right_root] = left_root;
            self.rank[left_root] += 1;
        }
    }

    fn component_count(&mut self) -> usize {
        let roots: HashSet<usize> = (0..self.parent.len())
            .map(|index| self.find(index))
            .collect();
        roots.len()
    }
}

fn vertex_slot<P>(
    indices: &mut HashMap<VertexId<P>, usize>,
    set: &mut DisjointSet,
    id: VertexId<P>,
) -> usize {
    if let Some(&index) = indices.get(&id) {
        index
    } else {
        let index = set.add();
        indices.insert(id, index);
        index
    }
}

// INVARIANT (WHY): A closed B-Rep shell with a dropped handle, an extra
// handle, an open edge, or a pinched vertex must be rejected from topology
// alone before expensive sampling, with an exact Euler-Poincare genus.
// Guarded by mutation_21_topo_audit_genus_mismatch_is_caught.
/// Audits the topology of B-Rep shells without tessellating or meshing.
///
/// Counts unique vertices, edges, faces and boundary loops, checks half-edge
/// incidence (open, non-manifold and orientation-conflict edges), checks wire
/// continuity, counts singular vertices, and derives the total genus
/// `(2 * components - chi) / 2` for closed oriented manifolds. When
/// `expected_genus` is supplied, a different measured genus is a
/// `TOPO_GENUS_MISMATCH`.
pub fn topo_audit<P, C, S>(
    shells: &[Shell<P, C, S>],
    expected_genus: Option<i32>,
) -> TopoAuditReport {
    let mut edge_uses: HashMap<EdgeId<C>, EdgeUse> = HashMap::new();
    let mut edge_endpoints: HashMap<EdgeId<C>, (VertexId<P>, VertexId<P>)> = HashMap::new();
    let mut vertex_indices: HashMap<VertexId<P>, usize> = HashMap::new();
    let mut components = DisjointSet::default();
    let mut faces = 0_usize;
    let mut boundary_wires = 0_usize;
    let mut broken_wires = 0_usize;
    let mut face_euler = 0_i128;
    shells.iter().flat_map(Shell::face_iter).for_each(|face| {
        faces += 1;
        let boundary_iters = face.boundary_iters();
        let loop_count = boundary_iters.len();
        boundary_wires += loop_count;
        face_euler += 2_i128 - loop_count as i128;
        let mut face_slot: Option<usize> = None;
        boundary_iters.into_iter().for_each(|wire_iter| {
            let mut first_front: Option<VertexId<P>> = None;
            let mut previous_back: Option<VertexId<P>> = None;
            let mut edge_count = 0_usize;
            let mut broken = false;
            wire_iter.for_each(|edge| {
                edge_count += 1;
                let front_id = edge.front().id();
                let back_id = edge.back().id();
                if let Some(previous) = previous_back
                    && previous != front_id
                {
                    broken = true;
                }
                if first_front.is_none() {
                    first_front = Some(front_id);
                }
                previous_back = Some(back_id);
                let slot = edge_uses.entry(edge.id()).or_default();
                slot.count += 1;
                slot.orientations[usize::from(edge.orientation())] += 1;
                edge_endpoints
                    .entry(edge.id())
                    .or_insert((front_id, back_id));
                let front_slot = vertex_slot(&mut vertex_indices, &mut components, front_id);
                let back_slot = vertex_slot(&mut vertex_indices, &mut components, back_id);
                components.union(front_slot, back_slot);
                // INVARIANT (WHY): Every boundary loop of the same face lies on
                // one connected surface patch, so all loop vertices must share
                // a single DSU component even when boundary circles are
                // edge-disjoint (for example a torus strip with two boundary
                // loops). Guarded by
                // `topo_audit_counts_two_strip_torus_as_one_component_and_genus_one`.
                match face_slot {
                    Some(slot) => components.union(slot, front_slot),
                    None => face_slot = Some(front_slot),
                }
            });
            if edge_count == 0 || first_front != previous_back {
                broken = true;
            }
            if broken {
                broken_wires += 1;
            }
        });
    });
    let open_edges = edge_uses.values().filter(|uses| uses.count == 1).count();
    let non_manifold_edges = edge_uses.values().filter(|uses| uses.count > 2).count();
    let orientation_conflicts = edge_uses
        .values()
        .filter(|uses| uses.count == 2 && (uses.orientations[0] == 2 || uses.orientations[1] == 2))
        .count();
    let singular_vertices: usize = shells
        .iter()
        .map(|shell| shell.singular_vertices().len())
        .sum();
    let vertices = vertex_indices.len();
    let edges = edge_endpoints.len();
    let euler_characteristic = vertices as i128 - edges as i128 + face_euler;
    let connected_components = components.component_count();
    let is_closed_manifold = !shells.is_empty()
        && faces > 0
        && open_edges == 0
        && non_manifold_edges == 0
        && orientation_conflicts == 0
        && broken_wires == 0
        && singular_vertices == 0;
    let genus = if is_closed_manifold
        && connected_components > 0
        && euler_characteristic.rem_euclid(2) == 0
    {
        let numerator = 2 * connected_components as i128 - euler_characteristic;
        (numerator >= 0)
            .then(|| i32::try_from(numerator / 2).ok())
            .flatten()
    } else {
        None
    };
    let genus_mismatch = expected_genus.is_some_and(|expected| genus != Some(expected));
    TopoAuditReport {
        shells: shells.len(),
        vertices,
        edges,
        faces,
        boundary_wires,
        connected_components,
        euler_characteristic,
        genus,
        expected_genus,
        genus_mismatch,
        open_edges,
        non_manifold_edges,
        orientation_conflicts,
        broken_wires,
        singular_vertices,
        max_edge_face_deviation: None,
        max_vertex_edge_deviation: None,
    }
}

// INVARIANT (WHY): The B-Rep audit must also verify that every boundary edge
// samples onto its incident faces, so a shell with valid combinatorial genus
// but displaced edges cannot pass as a closed solid.
// Guarded by topo_audit_with_geometry_samples_edge_face_deviation.
/// Runs [`topo_audit`] and additionally samples analytic edge-face deviation.
///
/// A zero `divisions` count or a shell with no edges fails closed with
/// non-finite deviations.
pub fn topo_audit_with_geometry<C, S>(
    shells: &[Shell<Point3, C, S>],
    expected_genus: Option<i32>,
    divisions: usize,
) -> TopoAuditReport
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3> + Clone,
    S: ParametricSurface<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + Clone,
{
    let mut report = topo_audit(shells, expected_genus);
    let (edge_face, vertex_edge) =
        measure_edge_face_deviation(shells, divisions).unwrap_or((f64::INFINITY, f64::INFINITY));
    report.max_edge_face_deviation = Some(edge_face);
    report.max_vertex_edge_deviation = Some(vertex_edge);
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};
    use truck_craft_geometry::prelude::{Line, Plane};
    use truck_craft_topology::{Edge, Face, Vertex, wire};

    fn tetrahedron_shell() -> Shell<(), (), ()> {
        let vertices = Vertex::from_points([(); 4]);
        let edges = [
            Edge::new(&vertices[0], &vertices[1], ()),
            Edge::new(&vertices[0], &vertices[2], ()),
            Edge::new(&vertices[0], &vertices[3], ()),
            Edge::new(&vertices[1], &vertices[2], ()),
            Edge::new(&vertices[1], &vertices[3], ()),
            Edge::new(&vertices[2], &vertices[3], ()),
        ];
        let mut faces = vec![
            Face::new(vec![wire![&edges[0], &edges[3], &edges[1].inverse()]], ()),
            Face::new(vec![wire![&edges[1], &edges[5], &edges[2].inverse()]], ()),
            Face::new(
                vec![wire![&edges[2], &edges[4].inverse(), &edges[0].inverse()]],
                (),
            ),
            Face::new(vec![wire![&edges[3], &edges[5], &edges[4].inverse()]], ()),
        ];
        faces[3].invert();
        faces.into()
    }

    fn torus_shell(rings_u: usize, rings_v: usize) -> Shell<(), (), ()> {
        let count = rings_u * rings_v;
        let vertices = Vertex::from_points(vec![(); count]);
        let horizontal: Vec<Vec<Edge<(), ()>>> = (0..rings_v)
            .map(|v| {
                (0..rings_u)
                    .map(|u| {
                        let next = (u + 1) % rings_u;
                        Edge::new(
                            &vertices[v * rings_u + u],
                            &vertices[v * rings_u + next],
                            (),
                        )
                    })
                    .collect()
            })
            .collect();
        let vertical: Vec<Vec<Edge<(), ()>>> = (0..rings_v)
            .map(|v| {
                (0..rings_u)
                    .map(|u| {
                        let next = (v + 1) % rings_v;
                        Edge::new(
                            &vertices[v * rings_u + u],
                            &vertices[next * rings_u + u],
                            (),
                        )
                    })
                    .collect()
            })
            .collect();
        (0..rings_v)
            .flat_map(|v| {
                let next_v = (v + 1) % rings_v;
                let horizontal = &horizontal;
                let vertical = &vertical;
                (0..rings_u).map(move |u| {
                    let next_u = (u + 1) % rings_u;
                    let boundary = wire![
                        &horizontal[v][u],
                        &vertical[v][next_u],
                        &horizontal[next_v][u].inverse(),
                        &vertical[v][u].inverse()
                    ];
                    Face::new(vec![boundary], ())
                })
            })
            .collect()
    }

    #[test]
    fn topo_audit_derives_genus_and_checks_half_edges() {
        let tetrahedron = tetrahedron_shell();
        let report = topo_audit(std::slice::from_ref(&tetrahedron), Some(0));
        assert_eq!(report.vertices, 4);
        assert_eq!(report.edges, 6);
        assert_eq!(report.faces, 4);
        assert_eq!(report.boundary_wires, 4);
        assert_eq!(report.connected_components, 1);
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.genus, Some(0));
        assert!(report.is_closed_manifold(), "{report:?}");
        assert!(report.passed(1.0e-6), "{report:?}");
        assert!(report.failure_message("clean").is_none());

        let torus = torus_shell(4, 4);
        let torus_report = topo_audit(std::slice::from_ref(&torus), Some(1));
        assert_eq!(torus_report.vertices, 16);
        assert_eq!(torus_report.edges, 32);
        assert_eq!(torus_report.faces, 16);
        assert_eq!(torus_report.euler_characteristic, 0);
        assert_eq!(torus_report.genus, Some(1));
        assert!(torus_report.passed(1.0e-6), "{torus_report:?}");
    }

    // INVARIANT (WHY): Connectedness of a closed B-Rep surface must be derived
    // from face membership as well as edge incidence; a valid torus represented
    // by two strip faces with disjoint boundary circles is one component and
    // must derive genus 1 instead of inflating to genus 2.
    // Guarded by topo_audit_counts_two_strip_torus_as_one_component_and_genus_one.
    /// WHAT: Builds a closed torus shell from two strip faces whose four
    /// boundary circles use disjoint vertex pairs and runs `topo_audit` with
    /// `expected_genus = Some(1)`.
    /// WHY: The C1c STEP writer splits closed toroidal faces into strip faces
    /// bounded by two disjoint meridian/latitude circles; topological genus
    /// must remain 1 for both ring and horn torus regimes.
    /// ROOT CAUSE: The DSU only unioned vertices across shared edges, so two
    /// edge-disjoint boundary circles on the same face were counted as two
    /// connected components and `(2 * components - chi) / 2` returned genus 2.
    /// INVARIANT: `connected_components == 1`, `euler_characteristic == 0`,
    /// `genus == Some(1)`, `is_closed_manifold()` is true, and the report
    /// passes with no `TOPO_GENUS_MISMATCH`.
    /// GENERALIZATION: Applies to any multi-loop face representation of a
    /// connected closed surface, independent of the number of boundary loops
    /// or tessellation strip count.
    #[test]
    fn topo_audit_counts_two_strip_torus_as_one_component_and_genus_one() {
        let vertices = Vertex::from_points([(); 4]);
        let first_circle = [
            Edge::new(&vertices[0], &vertices[1], ()),
            Edge::new(&vertices[1], &vertices[0], ()),
        ];
        let second_circle = [
            Edge::new(&vertices[2], &vertices[3], ()),
            Edge::new(&vertices[3], &vertices[2], ()),
        ];
        let first_face = Face::new(
            vec![
                wire![&first_circle[0], &first_circle[1]],
                wire![&second_circle[0], &second_circle[1]],
            ],
            (),
        );
        let second_face = Face::new(
            vec![
                wire![&first_circle[0].inverse(), &first_circle[1].inverse()],
                wire![&second_circle[0].inverse(), &second_circle[1].inverse()],
            ],
            (),
        );
        let torus: Shell<(), (), ()> = vec![first_face, second_face].into();
        let report = topo_audit(std::slice::from_ref(&torus), Some(1));
        assert_eq!(report.vertices, 4, "{report:?}");
        assert_eq!(report.edges, 4, "{report:?}");
        assert_eq!(report.faces, 2, "{report:?}");
        assert_eq!(report.boundary_wires, 4, "{report:?}");
        assert_eq!(report.connected_components, 1, "{report:?}");
        assert_eq!(report.euler_characteristic, 0, "{report:?}");
        assert_eq!(report.genus, Some(1), "{report:?}");
        assert!(report.is_closed_manifold(), "{report:?}");
        assert!(report.passed(1.0e-6), "{report:?}");
        assert!(report.primary_signature().is_none(), "{report:?}");
        assert!(
            report.failure_message("two_strip_torus").is_none(),
            "{report:?}"
        );
    }

    #[test]
    fn topo_audit_rejects_open_nonmanifold_and_inconsistent_shells() {
        let tetrahedron = tetrahedron_shell();
        let orientation_conflicts = tetrahedron.face_iter().cloned().collect::<Vec<_>>();
        let mut bad = orientation_conflicts.clone();
        bad[0].invert();
        let bad_shell: Shell<(), (), ()> = bad.into();
        let report = topo_audit(std::slice::from_ref(&bad_shell), None);
        assert_eq!(report.orientation_conflicts, 3, "{report:?}");
        assert!(!report.is_closed_manifold(), "{report:?}");
        assert!(!report.passed(1.0e-6), "{report:?}");

        let open: Shell<(), (), ()> = vec![orientation_conflicts[0].clone()].into();
        let open_report = topo_audit(std::slice::from_ref(&open), None);
        assert_eq!(open_report.open_edges, 3, "{open_report:?}");
        assert_eq!(open_report.genus, None);
        assert!(!open_report.passed(1.0e-6), "{open_report:?}");
    }

    #[test]
    fn topo_audit_is_fast_and_topology_only() {
        let torus = torus_shell(8, 8);
        let started = Instant::now();
        let report = topo_audit(std::slice::from_ref(&torus), Some(1));
        let elapsed = started.elapsed();
        assert!(report.passed(1.0e-6), "{report:?}");
        assert!(
            elapsed < Duration::from_millis(5),
            "topo_audit took {elapsed:?}"
        );
    }

    fn geometric_tetrahedron(offset_edge: bool) -> Shell<Point3, Line<Point3>, Plane> {
        let points = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
        ];
        let vertices = Vertex::from_points(points);
        let edge_points = if offset_edge {
            [Point3::new(0.0, 0.0, 1.0e-2), Point3::new(1.0, 0.0, 1.0e-2)]
        } else {
            [points[0], points[1]]
        };
        let edges = [
            Edge::new(
                &vertices[0],
                &vertices[1],
                Line(edge_points[0], edge_points[1]),
            ),
            Edge::new(&vertices[0], &vertices[2], Line(points[0], points[2])),
            Edge::new(&vertices[0], &vertices[3], Line(points[0], points[3])),
            Edge::new(&vertices[1], &vertices[2], Line(points[1], points[2])),
            Edge::new(&vertices[1], &vertices[3], Line(points[1], points[3])),
            Edge::new(&vertices[2], &vertices[3], Line(points[2], points[3])),
        ];
        let mut faces = vec![
            Face::new(
                vec![wire![&edges[0], &edges[3], &edges[1].inverse()]],
                Plane::new(points[0], points[1], points[2]),
            ),
            Face::new(
                vec![wire![&edges[1], &edges[5], &edges[2].inverse()]],
                Plane::new(points[0], points[2], points[3]),
            ),
            Face::new(
                vec![wire![&edges[2], &edges[4].inverse(), &edges[0].inverse()]],
                Plane::new(points[0], points[3], points[1]),
            ),
            Face::new(
                vec![wire![&edges[3], &edges[5], &edges[4].inverse()]],
                Plane::new(points[1], points[3], points[2]),
            ),
        ];
        faces[3].invert();
        faces.into()
    }

    #[test]
    fn topo_audit_with_geometry_samples_edge_face_deviation() {
        let clean = geometric_tetrahedron(false);
        let clean_report = topo_audit_with_geometry(std::slice::from_ref(&clean), Some(0), 8);
        assert!(clean_report.passed(1.0e-9), "{clean_report:?}");
        assert!(
            clean_report
                .max_edge_face_deviation
                .is_some_and(|value| value <= 1.0e-9)
        );
        let offset = geometric_tetrahedron(true);
        let offset_report = topo_audit_with_geometry(std::slice::from_ref(&offset), Some(0), 8);
        assert!(!offset_report.passed(1.0e-6), "{offset_report:?}");
        assert!(
            offset_report
                .max_edge_face_deviation
                .is_some_and(|value| value > 1.0e-2 - 1.0e-6)
        );
        let zero_divisions = topo_audit_with_geometry(std::slice::from_ref(&clean), Some(0), 0);
        assert!(!zero_divisions.passed(1.0e-6), "{zero_divisions:?}");
    }
}

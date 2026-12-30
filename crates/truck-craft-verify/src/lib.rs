//! Small topology checks with explicit limits and machine-readable receipts.

#![forbid(unsafe_code)]

use serde::Serialize;
use std::{collections::HashSet, fmt::Debug};
use truck_craft_topology::{Shell as TopologyShell, shell::ShellCondition};

pub mod exact_predicates;
mod geometry;
pub mod trimmed_oracle;
pub use geometry::{
    EdgeDihedralGap, FilletC1Report, GeometryMeasurements, MeshDihedralReport, SI_EXACT,
    TriangleMesh, TriangleQualityReport, WatertightnessReport, analytic_g1_edge_gaps,
    audit_fillet_c1_tangency, edge_dihedral_gaps, measure_edge_face_deviation, mesh_dihedral_gaps,
    self_intersection_count, shared_edge_watertightness, triangle_quality,
    unmatched_triangle_edge_count, weld_triangle_mesh,
};
mod measurement;
pub use measurement::{
    MeasuredProperties, MeasurementAudit, MeasurementReference, STEP_MEASUREMENT_TOLERANCE,
    ZeroRegionLoop, audit_brep_measurements, audit_measurements, audit_step_measurements,
    measure_triangle_mesh, zero_area_face_count, zero_region_face_loops,
};
mod triage;
pub use triage::FailureTriage;
mod semantics_oracle;
pub use semantics_oracle::{
    STEINER_MINKOWSKI_RELATIVE_TOLERANCE, SemanticOracleError, SurfaceFamilyCounts,
    audit_analytic_surface_preservation, audit_steiner_minkowski_volume,
};
mod step_orientation;
pub use step_orientation::{
    StepEntityFidelityReport, StepOrientationError, StepOrientationReport,
    audit_step_analytic_entities, audit_step_independent_orientation,
};

/// Returns the `OVER_FACETED` signature when face or triangle budgets explode.
pub fn over_faceted_signature(
    face_count: usize,
    triangle_count: usize,
    expected_faces: Option<usize>,
) -> Option<&'static str> {
    let ratio_blown = face_count > 0 && triangle_count > face_count.saturating_mul(4096);
    let count_blown = expected_faces.is_some_and(|expected| {
        expected > 0 && face_count > expected.saturating_mul(4).max(expected.saturating_add(16))
    });
    (ratio_blown || count_blown).then_some(FailureTriage::OverFaceted.code())
}
mod sweep;
pub use sweep::{
    BoundaryCandidate, BoundarySweepOutcome, BoundarySweepReport, MinimizedRepro,
    audit_fail_closed_sweep, minimize_silent_wrong,
};
mod metamorphic;
pub use metamorphic::{
    METAMORPHIC_EULER_DEGREES, METAMORPHIC_QUATERNION, METAMORPHIC_SCALES, METAMORPHIC_TRANSLATION,
    MetamorphicTransform,
};
mod metrics;
pub use metrics::{
    MeshBRepFidelityReport, OverlapBoundaryReport, SsiSurfaceGapReport, WindingBoundaryProbeReport,
    WindingInvarianceReport, WindingQuery, audit_winding_boundary_probes,
    measure_mesh_brep_fidelity, measure_overlap_boundary_error, measure_ssi_surface_gap,
    measure_winding_direction_invariance,
};
mod thickness;
pub use thickness::{WallThicknessReport, audit_wall_thickness};
mod winding;
pub use winding::{
    AntipodalWindingComponents, AntipodalWindingReport, WindingPurityReport,
    antipodal_winding_components, antipodal_winding_report, audit_winding_purity,
    boundary_solid_angle_residual, exact_ray_winding, generalized_winding_number,
    scale_relative_tolerance, winding_components,
};
mod topo_audit;
pub use topo_audit::{TopoAuditReport, topo_audit, topo_audit_with_geometry};
mod volume;
pub use volume::{
    OperationVolumeSignAudit, PrismatoidVolumeAudit, TWISTED_PRISMATOID_RELATIVE_TOLERANCE,
    VolumeOperation, audit_operation_volume_sign, audit_prismatoid_volume,
    audit_prismatoid_volume_with_tolerance, twisted_prismatoid_volume,
};

/// One measured verification check.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CheckRecord {
    /// Stable check name.
    pub name: String,
    /// Tolerance supplied for the check, when relevant.
    pub tolerance: Option<f64>,
    /// Measured value, when the check produces one.
    pub measured_value: Option<f64>,
    /// Whether the check passed.
    pub passed: bool,
}

/// Counts of unique topology elements encountered across the supplied shells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TopologyCounts {
    /// Number of unique vertices.
    pub vertices: usize,
    /// Number of unique edges.
    pub edges: usize,
    /// Number of faces.
    pub faces: usize,
    /// Number of supplied shells.
    pub shells: usize,
    /// Aggregate Euler characteristic across supplied shells, counting each
    /// face's inner boundary wires as handles (`V - E + sum(2 - wires)`).
    pub euler_characteristic: i128,
}

/// Honest report from the currently implemented topology checks.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct VerificationReceipt {
    /// Human-readable state; this crate never emits `Certified`.
    pub status: String,
    /// Checks executed and their measured outcomes.
    pub checks_run: Vec<CheckRecord>,
    /// Topology counts for the supplied shells.
    pub topology: TopologyCounts,
    /// Aggregate closedness result.
    pub closed: bool,
    /// Aggregate orientation result.
    pub oriented: bool,
    /// Maximum sampled edge-to-adjacent-face distance, when measured.
    pub max_edge_face_deviation: Option<f64>,
    /// Maximum endpoint-to-edge-polyline distance, when measured.
    pub max_vertex_edge_deviation: Option<f64>,
    /// Number of non-adjacent triangle pairs that intersect, when measured.
    pub self_intersection_count: Option<usize>,
    /// Geometry properties not established by this small TCB.
    pub unchecked_limits: Vec<String>,
}

/// Failure category recorded with a rejected receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyFailure {
    /// The caller supplied a non-positive or non-finite tolerance.
    InvalidTolerance,
    /// No shells were provided.
    EmptyShellSet,
    /// At least one supplied shell contains no faces.
    EmptyShell,
    /// At least one shell is not oriented and closed.
    InvalidTopology,
    /// A measured B-rep edge or vertex exceeds the supplied tolerance.
    GeometricDeviation,
    /// The mesh contains non-adjacent intersecting triangles.
    SelfIntersection,
    /// The supplied triangle mesh is empty or has invalid indices/coordinates.
    InvalidTriangleMesh,
}

/// Rejected verification and its measurements.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyError {
    /// Primary reason verification was rejected.
    pub reason: VerifyFailure,
    /// Failed and passed checks observed before rejection.
    pub receipt: Box<VerificationReceipt>,
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.reason {
            VerifyFailure::InvalidTolerance => {
                formatter.write_str("tolerance must be finite and positive")
            }
            VerifyFailure::EmptyShellSet => formatter.write_str("no shells were supplied"),
            VerifyFailure::EmptyShell => formatter.write_str("an empty shell was supplied"),
            VerifyFailure::InvalidTopology => {
                formatter.write_str("shell topology is not closed and oriented")
            }
            VerifyFailure::GeometricDeviation => {
                formatter.write_str("sampled edge or vertex deviation exceeds tolerance")
            }
            VerifyFailure::SelfIntersection => {
                formatter.write_str("non-adjacent mesh triangles self-intersect")
            }
            VerifyFailure::InvalidTriangleMesh => {
                formatter.write_str("triangle mesh is empty or invalid")
            }
        }
    }
}

impl std::error::Error for VerifyError {}

/// Verifies non-emptiness, orientation and closedness of a shell set.
///
/// The tolerance is validated and recorded as context. No geometric deviation
/// check currently consumes it; that limitation is listed in the receipt.
pub fn verify_shells<P: Debug, C: Debug, S: Debug>(
    shells: &[TopologyShell<P, C, S>],
    tolerance: f64,
) -> Result<VerificationReceipt, VerifyError> {
    let edge_uses: Vec<_> = shells.iter().flat_map(TopologyShell::edge_iter).collect();
    let edges: HashSet<_> = edge_uses.iter().map(|edge| edge.id()).collect();
    let vertices: HashSet<_> = edge_uses
        .iter()
        .flat_map(|edge| [edge.front().id(), edge.back().id()])
        .collect();
    let face_count: usize = shells.iter().map(|shell| shell.face_iter().count()).sum();
    let face_euler: i128 = shells
        .iter()
        .flat_map(|shell| shell.face_iter())
        .map(|face| 2 - face.boundaries().len() as i128)
        .sum();
    let counts = TopologyCounts {
        vertices: vertices.len(),
        edges: edges.len(),
        faces: face_count,
        shells: shells.len(),
        euler_characteristic: vertices.len() as i128 - edges.len() as i128 + face_euler,
    };
    let conditions: Vec<_> = shells.iter().map(TopologyShell::shell_condition).collect();
    let non_empty_shell_count = shells
        .iter()
        .filter(|shell| shell.face_iter().next().is_some())
        .count();
    let closed_count = conditions
        .iter()
        .filter(|condition| **condition == ShellCondition::Closed)
        .count();
    let oriented_count = conditions
        .iter()
        .filter(|condition| matches!(condition, ShellCondition::Oriented | ShellCondition::Closed))
        .count();
    let tolerance_valid = tolerance.is_finite() && tolerance > 0.0;
    let non_empty_set = !shells.is_empty();
    let non_empty_shells = non_empty_shell_count == counts.shells;
    let closed = non_empty_set && closed_count == counts.shells;
    let oriented = non_empty_set && oriented_count == counts.shells;
    let euler_characteristic_is_surface_like = counts.euler_characteristic
        <= 2 * counts.shells as i128
        && counts.euler_characteristic.rem_euclid(2) == 0;
    let passed = tolerance_valid
        && non_empty_set
        && non_empty_shells
        && closed
        && oriented
        && euler_characteristic_is_surface_like;

    let receipt = VerificationReceipt {
        status: if passed {
            "TopologyChecked"
        } else {
            "Rejected"
        }
        .to_owned(),
        checks_run: vec![
            CheckRecord {
                name: "positive_finite_tolerance".to_owned(),
                tolerance: tolerance.is_finite().then_some(tolerance),
                measured_value: tolerance.is_finite().then_some(tolerance),
                passed: tolerance_valid,
            },
            CheckRecord {
                name: "non_empty_shell_set".to_owned(),
                tolerance: None,
                measured_value: Some(counts.shells as f64),
                passed: non_empty_set,
            },
            CheckRecord {
                name: "non_empty_shells".to_owned(),
                tolerance: None,
                measured_value: Some(non_empty_shell_count as f64),
                passed: non_empty_shells,
            },
            CheckRecord {
                name: "closed_shells".to_owned(),
                tolerance: None,
                measured_value: Some(closed_count as f64),
                passed: closed,
            },
            CheckRecord {
                name: "oriented_shells".to_owned(),
                tolerance: None,
                measured_value: Some(oriented_count as f64),
                passed: oriented,
            },
            CheckRecord {
                name: "euler_characteristic_surface_constraint".to_owned(),
                tolerance: None,
                measured_value: Some(counts.euler_characteristic as f64),
                passed: euler_characteristic_is_surface_like,
            },
        ],
        topology: counts,
        closed,
        oriented,
        max_edge_face_deviation: None,
        max_vertex_edge_deviation: None,
        self_intersection_count: None,
        unchecked_limits: vec![
            "self_intersection".to_owned(),
            "edge_face_deviation".to_owned(),
            "volume_bounds".to_owned(),
            "geometric_consistency".to_owned(),
        ],
    };
    if passed {
        Ok(receipt)
    } else {
        let reason = if !tolerance_valid {
            VerifyFailure::InvalidTolerance
        } else if !non_empty_set {
            VerifyFailure::EmptyShellSet
        } else if !non_empty_shells {
            VerifyFailure::EmptyShell
        } else {
            VerifyFailure::InvalidTopology
        };
        Err(VerifyError {
            reason,
            receipt: Box::new(receipt),
        })
    }
}

/// Verifies topology, sampled B-rep edge geometry, and triangle self-intersection.
///
/// Face checks use the incident surface carrier; they do not prove containment
/// inside a trimmed face domain. Triangle pairs sharing a topological or
/// tolerance-coincident vertex are excluded as expected boundary adjacency.
pub fn verify_shells_with_geometry<C, S>(
    shells: &[TopologyShell<truck_craft_geometry::prelude::Point3, C, S>],
    mesh: &TriangleMesh,
    tolerance: f64,
) -> Result<VerificationReceipt, VerifyError>
where
    C: truck_craft_geometry::prelude::BoundedCurve<Point = truck_craft_geometry::prelude::Point3>
        + truck_craft_geometry::prelude::ParametricCurve<
            Point = truck_craft_geometry::prelude::Point3,
        > + Clone
        + Debug,
    S: truck_craft_geometry::prelude::ParametricSurface<
            Point = truck_craft_geometry::prelude::Point3,
        > + truck_craft_geometry::prelude::SearchParameter<
            truck_craft_geometry::prelude::SurfaceParameter,
            Point = truck_craft_geometry::prelude::Point3,
        > + Clone
        + Debug,
{
    let mut receipt = verify_shells(shells, tolerance)?;
    let valid_mesh = !mesh.triangles.is_empty()
        && mesh
            .vertices
            .iter()
            .flatten()
            .all(|coordinate| coordinate.is_finite())
        && mesh
            .triangles
            .iter()
            .flatten()
            .all(|index| *index < mesh.vertices.len());
    let deviation =
        measure_edge_face_deviation(shells, 8).unwrap_or((f64::INFINITY, f64::INFINITY));
    let intersections = self_intersection_count(mesh, tolerance);
    receipt.max_edge_face_deviation = Some(deviation.0);
    receipt.max_vertex_edge_deviation = Some(deviation.1);
    receipt.self_intersection_count = Some(intersections);
    receipt.checks_run.extend([
        CheckRecord {
            name: "valid_triangle_mesh".to_owned(),
            tolerance: None,
            measured_value: Some(mesh.triangles.len() as f64),
            passed: valid_mesh,
        },
        CheckRecord {
            name: "edge_face_deviation".to_owned(),
            tolerance: Some(tolerance),
            measured_value: Some(deviation.0),
            passed: deviation.0.is_finite() && deviation.0 <= tolerance,
        },
        CheckRecord {
            name: "vertex_edge_deviation".to_owned(),
            tolerance: Some(tolerance),
            measured_value: Some(deviation.1),
            passed: deviation.1.is_finite() && deviation.1 <= tolerance,
        },
        CheckRecord {
            name: "self_intersection".to_owned(),
            tolerance: Some(tolerance),
            measured_value: Some(intersections as f64),
            passed: intersections == 0,
        },
    ]);
    receipt
        .unchecked_limits
        .retain(|limit| !matches!(limit.as_str(), "self_intersection" | "edge_face_deviation"));
    let deviation_passed = deviation.0.is_finite()
        && deviation.0 <= tolerance
        && deviation.1.is_finite()
        && deviation.1 <= tolerance;
    let passed = valid_mesh && deviation_passed && intersections == 0;
    receipt.status = if passed {
        "GeometryChecked"
    } else {
        "Rejected"
    }
    .to_owned();
    if passed {
        Ok(receipt)
    } else {
        let reason = if !valid_mesh {
            VerifyFailure::InvalidTriangleMesh
        } else if intersections > 0 {
            VerifyFailure::SelfIntersection
        } else {
            VerifyFailure::GeometricDeviation
        };
        Err(VerifyError {
            reason,
            receipt: Box::new(receipt),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use truck_craft_geometry::prelude::{Line, Plane, Point3};
    use truck_craft_topology::{Edge, Face, Vertex, wire};

    fn tetrahedron() -> TopologyShell<(), (), ()> {
        let vertices = Vertex::from_points([(); 4]);
        let edges = [
            Edge::new(&vertices[0], &vertices[1], ()),
            Edge::new(&vertices[0], &vertices[2], ()),
            Edge::new(&vertices[0], &vertices[3], ()),
            Edge::new(&vertices[1], &vertices[2], ()),
            Edge::new(&vertices[1], &vertices[3], ()),
            Edge::new(&vertices[2], &vertices[3], ()),
        ];
        let boundaries = vec![
            wire![&edges[0], &edges[3], &edges[1].inverse()],
            wire![&edges[1], &edges[5], &edges[2].inverse()],
            wire![&edges[2], &edges[4].inverse(), &edges[0].inverse()],
            wire![&edges[3], &edges[5], &edges[4].inverse()],
        ];
        let mut faces: Vec<_> = boundaries
            .into_iter()
            .map(|wire| Face::new(vec![wire], ()))
            .collect();
        faces[3].invert();
        faces.into()
    }

    #[test]
    fn receipt_never_claims_blanket_certification() {
        let receipt = verify_shells(&[tetrahedron()], 1.0e-6).expect("valid topology");
        assert_eq!(receipt.status, "TopologyChecked");
        assert!(receipt.closed && receipt.oriented);
        assert!(
            receipt
                .unchecked_limits
                .contains(&"self_intersection".to_owned())
        );
        assert_eq!(receipt.topology.shells, 1);
        assert_eq!(receipt.topology.faces, 4);
        assert_eq!(receipt.topology.euler_characteristic, 2);
        let json = serde_json::to_string_pretty(&receipt).expect("receipt serializes");
        println!("{json}");
        assert!(json.contains("TopologyChecked"));
        assert!(json.contains("edge_face_deviation"));
    }

    #[test]
    fn open_and_empty_shells_fail_closed() {
        let vertices = Vertex::from_points([(); 3]);
        let edges = [
            Edge::new(&vertices[0], &vertices[1], ()),
            Edge::new(&vertices[1], &vertices[2], ()),
            Edge::new(&vertices[2], &vertices[0], ()),
        ];
        let open: TopologyShell<(), (), ()> =
            vec![Face::new(vec![wire![&edges[0], &edges[1], &edges[2]]], ())].into();
        let open_error = verify_shells(&[open], 1.0e-6).expect_err("open shell rejected");
        assert_eq!(open_error.reason, VerifyFailure::InvalidTopology);
        assert!(
            open_error
                .receipt
                .checks_run
                .iter()
                .any(|check| !check.passed)
        );
        let empty_error = verify_shells(&[TopologyShell::<(), (), ()>::new()], 1.0e-6)
            .expect_err("empty shell rejected");
        assert_eq!(empty_error.reason, VerifyFailure::EmptyShell);
        let no_shell_error =
            verify_shells::<(), (), ()>(&[], 1.0e-6).expect_err("empty shell set rejected");
        assert_eq!(no_shell_error.reason, VerifyFailure::EmptyShellSet);
    }

    #[test]
    fn non_manifold_broken_shell_fails_closed() {
        let vertices = Vertex::from_points([(); 5]);
        let shared = Edge::new(&vertices[0], &vertices[1], ());
        let edges = [
            Edge::new(&vertices[1], &vertices[2], ()),
            Edge::new(&vertices[2], &vertices[0], ()),
            Edge::new(&vertices[1], &vertices[3], ()),
            Edge::new(&vertices[3], &vertices[0], ()),
            Edge::new(&vertices[1], &vertices[4], ()),
            Edge::new(&vertices[4], &vertices[0], ()),
        ];
        let broken: TopologyShell<(), (), ()> = vec![
            Face::new(vec![wire![&shared, &edges[0], &edges[1]]], ()),
            Face::new(vec![wire![&shared, &edges[2], &edges[3]]], ()),
            Face::new(vec![wire![&shared, &edges[4], &edges[5]]], ()),
        ]
        .into();
        let error = verify_shells(&[broken], 1.0e-6).expect_err("non-manifold shell rejected");
        assert_eq!(error.reason, VerifyFailure::InvalidTopology);
        assert!(error.receipt.checks_run.iter().any(|check| !check.passed));
    }

    #[test]
    fn non_positive_and_nan_tolerances_fail_closed() {
        let shell = tetrahedron();
        [-1.0, 0.0, f64::NAN, f64::INFINITY]
            .into_iter()
            .for_each(|tolerance| {
                let error = verify_shells(std::slice::from_ref(&shell), tolerance)
                    .expect_err("invalid tolerance rejected");
                assert_eq!(error.reason, VerifyFailure::InvalidTolerance);
                assert!(!error.receipt.checks_run[0].passed);
                assert!(serde_json::to_string(&error.receipt).is_ok());
            });
    }

    fn geometric_tetrahedron(offset_edge: bool) -> TopologyShell<Point3, Line<Point3>, Plane> {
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

    fn tetrahedron_mesh() -> TriangleMesh {
        TriangleMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]],
        }
    }

    #[test]
    fn geometric_receipt_measures_clean_brep_and_mesh() {
        let receipt = verify_shells_with_geometry(
            &[geometric_tetrahedron(false)],
            &tetrahedron_mesh(),
            1.0e-6,
        )
        .expect("clean geometry passes");
        assert_eq!(receipt.status, "GeometryChecked");
        assert!(
            receipt
                .max_edge_face_deviation
                .is_some_and(|value| value <= 1.0e-6)
        );
        assert!(
            receipt
                .max_vertex_edge_deviation
                .is_some_and(|value| value <= 1.0e-6)
        );
        assert_eq!(receipt.self_intersection_count, Some(0));
        assert!(
            !receipt
                .unchecked_limits
                .contains(&"edge_face_deviation".to_owned())
        );
        assert!(
            !receipt
                .unchecked_limits
                .contains(&"self_intersection".to_owned())
        );
    }

    #[test]
    fn geometric_receipt_rejects_deviated_edge_and_crossing_mesh() {
        let mut mesh = tetrahedron_mesh();
        mesh.vertices
            .extend([[0.2, 0.2, -0.5], [0.8, 0.2, 0.5], [0.2, 0.8, 0.5]]);
        mesh.triangles.push([4, 5, 6]);
        let error = verify_shells_with_geometry(&[geometric_tetrahedron(true)], &mesh, 1.0e-6)
            .expect_err("deviation and self-intersection rejected");
        assert_eq!(error.reason, VerifyFailure::SelfIntersection);
        assert!(error.receipt.max_edge_face_deviation.unwrap_or_default() > 1.0e-2 - 1.0e-8);
        assert!(error.receipt.self_intersection_count.unwrap_or_default() > 0);
        assert_eq!(error.receipt.status, "Rejected");
    }

    #[test]
    fn shared_edge_watertightness_separates_holes_from_t_junctions() {
        let closed = tetrahedron_mesh();
        let report = shared_edge_watertightness(&closed, 1.0e-9);
        assert_eq!(report, WatertightnessReport::default());
        assert!(report.is_watertight());

        let mut hole = closed.clone();
        hole.triangles.pop();
        let report = shared_edge_watertightness(&hole, 1.0e-9);
        assert_eq!(report.open_boundary_edges, 3);
        assert_eq!(report.t_junction_cracks, 0);
        assert!(!report.is_watertight());

        // The long edge (3, 0) is split by vertex 4 on the opposite side.
        let t_junction = TriangleMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.5, 1.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3], [0, 4, 5], [4, 3, 5]],
        };
        let report = shared_edge_watertightness(&t_junction, 1.0e-9);
        assert_eq!(report.open_boundary_edges, 8);
        assert_eq!(report.t_junction_cracks, 1);
        assert!(!report.is_watertight());

        let non_manifold = TriangleMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
        };
        let report = shared_edge_watertightness(&non_manifold, 1.0e-9);
        assert_eq!(report.non_manifold_edges, 1);
        assert!(!report.is_watertight());
    }

    #[test]
    fn clean_cube_and_cylinder_meshes_have_no_self_intersections() {
        let cube = TriangleMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            triangles: vec![
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
        };
        let divisions = 16usize;
        let mut vertices: Vec<_> = (0..divisions)
            .map(|index| {
                let angle = std::f64::consts::TAU * index as f64 / divisions as f64;
                [angle.cos(), angle.sin(), 0.0]
            })
            .chain((0..divisions).map(|index| {
                let angle = std::f64::consts::TAU * index as f64 / divisions as f64;
                [angle.cos(), angle.sin(), 1.0]
            }))
            .collect();
        let bottom_center = vertices.len();
        vertices.push([0.0, 0.0, 0.0]);
        let top_center = vertices.len();
        vertices.push([0.0, 0.0, 1.0]);
        let triangles: Vec<_> = (0..divisions)
            .flat_map(|index| {
                let next = (index + 1) % divisions;
                [
                    [index, next, divisions + next],
                    [index, divisions + next, divisions + index],
                    [bottom_center, next, index],
                    [top_center, divisions + index, divisions + next],
                ]
            })
            .collect();
        assert_eq!(self_intersection_count(&cube, 1.0e-8), 0);
        assert_eq!(unmatched_triangle_edge_count(&cube), 0);
        let open = TriangleMesh {
            vertices: cube.vertices.clone(),
            triangles: cube.triangles[..11].to_vec(),
        };
        assert!(unmatched_triangle_edge_count(&open) > 0);
        assert_eq!(
            self_intersection_count(
                &TriangleMesh {
                    vertices,
                    triangles
                },
                1.0e-8
            ),
            0
        );
    }

    #[test]
    fn wall_thickness_detects_clean_and_thin_shells() {
        fn box_mesh(min: [f64; 3], max: [f64; 3]) -> TriangleMesh {
            let v = [
                [min[0], min[1], min[2]],
                [max[0], min[1], min[2]],
                [max[0], max[1], min[2]],
                [min[0], max[1], min[2]],
                [min[0], min[1], max[2]],
                [max[0], min[1], max[2]],
                [max[0], max[1], max[2]],
                [min[0], max[1], max[2]],
            ];
            let triangles = vec![
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ];
            TriangleMesh {
                vertices: v.to_vec(),
                triangles,
            }
        }
        let outer = box_mesh([0.0; 3], [10.0; 3]);
        let clean = box_mesh([1.0; 3], [9.0; 3]);
        let report = audit_wall_thickness(&outer, &clean, 1.0, 0.8, 256);
        assert!(report.is_acceptable(), "{report:?}");
        assert!((report.min_thickness - 1.0).abs() < 1.0e-9, "{report:?}");
        assert!((report.max_thickness - 1.0).abs() < 1.0e-9, "{report:?}");
        assert!(report.p99_error < 1.0e-9, "{report:?}");
        assert_eq!(report.thin_samples, 0);

        let mut thin = clean.clone();
        thin.vertices.iter_mut().for_each(|point| {
            if point[2] > 8.0 {
                point[2] = 9.7;
            }
        });
        let report = audit_wall_thickness(&outer, &thin, 1.0, 0.8, 256);
        assert!(!report.is_acceptable(), "{report:?}");
        assert!(report.min_thickness < 0.8, "{report:?}");
        assert!(report.thin_samples > 0, "{report:?}");
        assert!(report.p99_error > 0.1, "{report:?}");
    }

    #[test]
    fn weld_dihedral_and_triangle_quality_helpers() {
        let mesh = tetrahedron_mesh();
        assert!(shared_edge_watertightness(&mesh, 1.0e-9).is_watertight());
        let quality = triangle_quality(&mesh);
        assert_eq!(quality.triangles, 4);
        assert_eq!(quality.degenerate_triangles, 0);
        assert!(quality.min_area > 0.0 && quality.min_altitude > 0.0);
        assert!(quality.max_aspect_ratio.is_finite());

        let mut unwelded = TriangleMesh::default();
        for triangle in &mesh.triangles {
            let base = unwelded.vertices.len();
            for &index in triangle {
                unwelded.vertices.push(mesh.vertices[index]);
            }
            unwelded.triangles.push([base, base + 1, base + 2]);
        }
        assert!(!shared_edge_watertightness(&unwelded, 1.0e-9).is_watertight());
        let welded = weld_triangle_mesh(&unwelded, 1.0e-9);
        assert_eq!(
            shared_edge_watertightness(&welded, 1.0e-9),
            WatertightnessReport::default()
        );

        let shell = geometric_tetrahedron(false);
        let gaps = edge_dihedral_gaps(std::slice::from_ref(&shell), 4).expect("dihedral gaps");
        assert_eq!(gaps.len(), 6);
        assert!(gaps.iter().all(|gap| {
            gap.gap_radians.is_finite()
                && gap.gap_radians > 0.0
                && gap.gap_radians <= std::f64::consts::PI
        }));
    }
}

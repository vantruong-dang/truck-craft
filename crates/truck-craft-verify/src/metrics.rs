//! Specification-driven metrics used by the paper benchmark suites.
//!
//! The reports are deterministic, serializable snapshots of geometry checks
//! that are not covered by the small TCB receipt: SSI residual gaps, overlap
//! boundary errors, mesh-to-B-Rep fidelity and winding direction invariance.

use crate::TriangleMesh;
use serde::Serialize;
use truck_craft_geometry::prelude::{
    GeneralSurfacePatch, InnerSpace, MetricSpace, NurbsIntersection, ParametricSurface, Point2,
    Point3, SearchNearestParameter, SsiTopology, SurfaceParameter, Vector3,
};
use truck_craft_topology::Shell;

/// Maximum surface-to-surface distance of every sampled SSI branch or contact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct SsiSurfaceGapReport {
    /// Samples taken from `NurbsIntersection::branches`.
    pub branch_samples: usize,
    /// Samples taken from `NurbsIntersection::singular_points`.
    pub singular_samples: usize,
    /// Samples taken from `NurbsIntersection::isolated_points`.
    pub isolated_samples: usize,
    /// Largest `||S1(u1, v1) - S2(u2, v2)||` over evaluated samples.
    pub max_surface_gap: f64,
    /// Samples whose parameters did not evaluate to finite points.
    pub non_finite_samples: usize,
}

impl SsiSurfaceGapReport {
    /// Total number of inspected intersection samples.
    pub const fn total_samples(&self) -> usize {
        self.branch_samples + self.singular_samples + self.isolated_samples
    }

    /// Whether at least one sample was evaluated and every gap fits `tolerance`.
    pub fn passed(&self, tolerance: f64) -> bool {
        tolerance.is_finite()
            && tolerance > 0.0
            && self.total_samples() > 0
            && self.non_finite_samples == 0
            && self.max_surface_gap.is_finite()
            && self.max_surface_gap <= tolerance
    }
}

/// Evaluates a homogeneous B-spline patch at its parameter pair.
fn evaluate_patch(patch: &GeneralSurfacePatch, uv: Point2) -> Option<Point3> {
    if !uv.x.is_finite() || !uv.y.is_finite() {
        return None;
    }
    let surface = patch.surface();
    let value = surface.subs(uv.x, uv.y);
    if !value.x.is_finite()
        || !value.y.is_finite()
        || !value.z.is_finite()
        || !value.w.is_finite()
        || value.w.abs() <= 1.0e-15
    {
        return None;
    }
    let point = Point3::new(value.x / value.w, value.y / value.w, value.z / value.w);
    (point.x.is_finite() && point.y.is_finite() && point.z.is_finite()).then_some(point)
}

/// Measures `max ||S1(uv_a) - S2(uv_b)||` over all SSI samples.
///
/// A reported 3D point is also required to remain close to both carrier
/// evaluations; the larger of the paired gap and the point residuals is
/// returned.
pub fn measure_ssi_surface_gap(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    intersection: &NurbsIntersection,
) -> SsiSurfaceGapReport {
    let mut report = SsiSurfaceGapReport::default();
    let mut inspect = |point: Point3, uv_a: Point2, uv_b: Point2| {
        let Some(on_a) = evaluate_patch(patch_a, uv_a) else {
            report.non_finite_samples += 1;
            return;
        };
        let Some(on_b) = evaluate_patch(patch_b, uv_b) else {
            report.non_finite_samples += 1;
            return;
        };
        let gap = on_a
            .distance(on_b)
            .max(on_a.distance(point))
            .max(on_b.distance(point));
        if gap.is_finite() {
            report.max_surface_gap = report.max_surface_gap.max(gap);
        } else {
            report.non_finite_samples += 1;
        }
    };
    for branch in &intersection.branches {
        for ((&point, &uv_a), &uv_b) in branch.points.iter().zip(&branch.uv_a).zip(&branch.uv_b) {
            report.branch_samples += 1;
            inspect(point, uv_a, uv_b);
        }
    }
    for entry in &intersection.singular_points {
        report.singular_samples += 1;
        inspect(entry.point, entry.uv_a, entry.uv_b);
    }
    for entry in &intersection.isolated_points {
        report.isolated_samples += 1;
        inspect(entry.point, entry.uv_a, entry.uv_b);
    }
    report
}

/// Boundary-loop fidelity of an overlap-region SSI result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct OverlapBoundaryReport {
    /// Number of boundary loops in the topology result.
    pub loops: usize,
    /// Loops that close onto their first sample within tolerance.
    pub closed_loops: usize,
    /// Total boundary point samples inspected.
    pub samples: usize,
    /// Largest distance between a boundary point and either carrier surface.
    pub max_boundary_error: f64,
    /// Samples that failed to evaluate on one of the carrier surfaces.
    pub non_finite_samples: usize,
}

impl OverlapBoundaryReport {
    /// Whether the topology carries closed loops whose boundary error fits.
    pub fn passed(&self, tolerance: f64) -> bool {
        tolerance.is_finite()
            && tolerance > 0.0
            && self.loops > 0
            && self.closed_loops == self.loops
            && self.samples > 0
            && self.non_finite_samples == 0
            && self.max_boundary_error.is_finite()
            && self.max_boundary_error <= tolerance
    }
}

/// Measures 3D boundary error of `SsiTopology::OverlapRegions` loops.
///
/// Every loop point is compared with both carrier surfaces at its paired UV
/// parameters, and the closing gap is compared with the tolerance-relative
/// closure criterion of each loop.
pub fn measure_overlap_boundary_error(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    topology: &SsiTopology,
    tolerance: f64,
) -> OverlapBoundaryReport {
    let mut report = OverlapBoundaryReport::default();
    let SsiTopology::OverlapRegions { boundary_loops, .. } = topology else {
        return report;
    };
    for boundary in boundary_loops {
        report.loops += 1;
        if boundary_loop_is_closed(boundary, tolerance) {
            report.closed_loops += 1;
        }
        let count = boundary
            .points
            .len()
            .min(boundary.uv_a.len())
            .min(boundary.uv_b.len());
        if boundary.points.len() != count
            || boundary.uv_a.len() != count
            || boundary.uv_b.len() != count
        {
            report.non_finite_samples += 1;
        }
        for index in 0..count {
            report.samples += 1;
            let point = boundary.points[index];
            let uv_a = boundary.uv_a[index];
            let uv_b = boundary.uv_b[index];
            let (Some(on_a), Some(on_b)) =
                (evaluate_patch(patch_a, uv_a), evaluate_patch(patch_b, uv_b))
            else {
                report.non_finite_samples += 1;
                continue;
            };
            let error = point
                .distance(on_a)
                .max(point.distance(on_b))
                .max(on_a.distance(on_b));
            if error.is_finite() {
                report.max_boundary_error = report.max_boundary_error.max(error);
            } else {
                report.non_finite_samples += 1;
            }
        }
    }
    report
}

fn boundary_loop_is_closed(
    boundary: &truck_craft_geometry::prelude::OverlapLoop,
    tolerance: f64,
) -> bool {
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return false;
    }
    boundary.is_closed()
}

/// Winding-number stability under deterministic rigid rotations.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct WindingInvarianceReport {
    /// Number of rotation configurations queried, including the base frame.
    pub samples: usize,
    /// Configurations that produced a non-finite winding value.
    pub nan_samples: usize,
    /// Smallest winding number over all rotated configurations.
    pub min_winding: f64,
    /// Largest winding number over all rotated configurations.
    pub max_winding: f64,
    /// `max |w_i - w_0|` over finite configurations.
    pub max_deviation: f64,
}

impl Default for WindingInvarianceReport {
    fn default() -> Self {
        Self {
            samples: 0,
            nan_samples: 0,
            min_winding: f64::NAN,
            max_winding: f64::NAN,
            max_deviation: 0.0,
        }
    }
}

impl WindingInvarianceReport {
    /// Whether at least two configurations agree within `tolerance`.
    pub fn passed(&self, tolerance: f64) -> bool {
        tolerance.is_finite()
            && tolerance >= 0.0
            && self.samples >= 2
            && self.nan_samples == 0
            && self.max_deviation.is_finite()
            && self.max_deviation <= tolerance
            && self.min_winding.is_finite()
            && self.max_winding.is_finite()
    }
}

fn rotate_point(rotation: &[[f64; 3]; 3], point: [f64; 3]) -> [f64; 3] {
    [
        rotation[0][0] * point[0] + rotation[0][1] * point[1] + rotation[0][2] * point[2],
        rotation[1][0] * point[0] + rotation[1][1] * point[1] + rotation[1][2] * point[2],
        rotation[2][0] * point[0] + rotation[2][1] * point[1] + rotation[2][2] * point[2],
    ]
}

fn rotate_mesh(mesh: &TriangleMesh, rotation: &[[f64; 3]; 3]) -> TriangleMesh {
    TriangleMesh {
        vertices: mesh
            .vertices
            .iter()
            .map(|point| rotate_point(rotation, *point))
            .collect(),
        triangles: mesh.triangles.clone(),
    }
}

/// Measures generalized winding-number invariance under rigid rotations.
///
/// `rotations` are row-major 3x3 matrices applied to both the mesh and query
/// point. The unrotated query is the reference `w_0`; every finite rotated
/// query contributes `|w_i - w_0|` to `max_deviation`. `None` rotations are
/// encoded by non-finite entries and counted as NaN samples.
pub fn measure_winding_direction_invariance(
    mesh: &TriangleMesh,
    point: [f64; 3],
    rotations: &[[[f64; 3]; 3]],
) -> WindingInvarianceReport {
    let base = crate::generalized_winding_number(mesh, point);
    let mut report = WindingInvarianceReport {
        samples: 1,
        nan_samples: 0,
        min_winding: f64::NAN,
        max_winding: f64::NAN,
        max_deviation: 0.0,
    };
    if !base.is_finite() {
        report.nan_samples += 1;
    } else {
        report.min_winding = base;
        report.max_winding = base;
    }
    for rotation in rotations {
        if rotation.iter().flatten().any(|value| !value.is_finite()) {
            report.samples += 1;
            report.nan_samples += 1;
            continue;
        }
        let rotated_mesh = rotate_mesh(mesh, rotation);
        let rotated_point = rotate_point(rotation, point);
        let winding = crate::generalized_winding_number(&rotated_mesh, rotated_point);
        report.samples += 1;
        if !winding.is_finite() {
            report.nan_samples += 1;
            continue;
        }
        report.min_winding = report.min_winding.min(winding);
        report.max_winding = report.max_winding.max(winding);
        if base.is_finite() {
            report.max_deviation = report.max_deviation.max((winding - base).abs());
        }
    }
    report
}

/// One winding query classified against a known inside/outside expectation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindingQuery {
    /// Query position in model space.
    pub point: [f64; 3],
    /// Whether the point is expected to lie inside the closed shell.
    pub expected_inside: bool,
}

/// Boundary-distance winding checks at known inside/outside query points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct WindingBoundaryProbeReport {
    /// Queries evaluated.
    pub probes: usize,
    /// Queries that returned non-finite winding numbers.
    pub non_finite_samples: usize,
    /// Queries that returned the wrong side of the zero/one boundary.
    pub wrong_side_samples: usize,
    /// Largest distance of a winding number to the nearest integer.
    pub max_integer_defect: f64,
    /// Largest `|w|` observed.
    pub max_abs_winding: f64,
}

impl WindingBoundaryProbeReport {
    /// Whether all probes returned finite integer winding consistent with side.
    pub fn passed(&self, tolerance: f64) -> bool {
        tolerance.is_finite()
            && tolerance >= 0.0
            && self.probes > 0
            && self.non_finite_samples == 0
            && self.wrong_side_samples == 0
            && self.max_integer_defect.is_finite()
            && self.max_integer_defect <= tolerance
            && self.max_abs_winding.is_finite()
            && self.max_abs_winding <= 1.0 + tolerance
    }
}

/// Evaluates generalized winding numbers at interior and exterior probes.
pub fn audit_winding_boundary_probes(
    mesh: &TriangleMesh,
    queries: &[WindingQuery],
) -> WindingBoundaryProbeReport {
    let mut report = WindingBoundaryProbeReport::default();
    for query in queries {
        let winding = crate::generalized_winding_number(mesh, query.point);
        report.probes += 1;
        if !winding.is_finite() {
            report.non_finite_samples += 1;
            continue;
        }
        report.max_integer_defect = report
            .max_integer_defect
            .max((winding - winding.round()).abs());
        report.max_abs_winding = report.max_abs_winding.max(winding.abs());
        let inside = winding > 0.5;
        if inside != query.expected_inside {
            report.wrong_side_samples += 1;
        }
    }
    report
}

/// Mesh-to-B-Rep fidelity metrics for one tessellated shell set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct MeshBRepFidelityReport {
    /// Mesh vertices checked against the carrier surfaces.
    pub vertices: usize,
    /// Mesh triangles checked against the carrier normals.
    pub triangles: usize,
    /// Largest minimum distance from a vertex to any carrier surface.
    pub max_vertex_surface_deviation: f64,
    /// Largest minimum distance from a triangle centroid to any carrier surface.
    pub max_centroid_surface_deviation: f64,
    /// Triangles whose area is zero or below the area tolerance.
    pub degenerate_triangles: usize,
    /// Non-degenerate triangles whose normal opposes the nearest B-Rep face.
    pub inverted_triangles: usize,
    /// Triangles whose centroid could not be projected to a carrier surface.
    pub unassigned_triangles: usize,
    /// Vertex or centroid projections that produced non-finite results.
    pub non_finite_samples: usize,
}

impl MeshBRepFidelityReport {
    /// Whether the mesh fits the B-Rep and has no degenerate or inverted faces.
    pub fn passed(&self, deviation_tolerance: f64) -> bool {
        deviation_tolerance.is_finite()
            && deviation_tolerance >= 0.0
            && self.vertices > 0
            && self.triangles > 0
            && self.non_finite_samples == 0
            && self.unassigned_triangles == 0
            && self.degenerate_triangles == 0
            && self.inverted_triangles == 0
            && self.max_vertex_surface_deviation.is_finite()
            && self.max_vertex_surface_deviation <= deviation_tolerance
            && self.max_centroid_surface_deviation.is_finite()
            && self.max_centroid_surface_deviation <= deviation_tolerance
    }
}

fn refine_nearest<S>(surface: &S, point: Point3, face: &SampledFace<S>) -> Option<(f64, f64)>
where
    S: ParametricSurface<Point = Point3, Vector = Vector3> + Clone,
{
    let nearest = face
        .samples
        .iter()
        .min_by(|left, right| point.distance(left.2).total_cmp(&point.distance(right.2)))?;
    let mut u = nearest.0;
    let mut v = nearest.1;
    for _ in 0..24 {
        let current = surface.evaluate(u, v);
        let residual = current - point;
        let du = surface.derivative_u(u, v);
        let dv = surface.derivative_v(u, v);
        let a = du.dot(du);
        let b = du.dot(dv);
        let c = dv.dot(dv);
        let g0 = du.dot(residual);
        let g1 = dv.dot(residual);
        let det = a * c - b * b;
        if !det.is_finite() || det <= 1.0e-30 {
            break;
        }
        let step_u = (-c * g0 + b * g1) / det;
        let step_v = (b * g0 - a * g1) / det;
        if !step_u.is_finite() || !step_v.is_finite() {
            break;
        }
        let next_u = u + step_u;
        let next_v = v + step_v;
        if !(next_u.is_finite() && next_v.is_finite()) {
            break;
        }
        let moved = (next_u - u).abs() + (next_v - v).abs();
        u = next_u;
        v = next_v;
        if moved <= 1.0e-12 {
            break;
        }
    }
    Some((u, v))
}

fn nearest_surface<S>(point: Point3, faces: &[SampledFace<S>]) -> Option<(f64, Option<Vector3>)>
where
    S: ParametricSurface<Point = Point3, Vector = Vector3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>
        + Clone,
{
    let mut best: Option<(f64, Option<Vector3>)> = None;
    for face in faces {
        let surface = &face.surface;
        let Some((u, v)) = refine_nearest(surface, point, face)
            .or_else(|| surface.search_nearest_parameter(point, None, 32))
        else {
            continue;
        };
        if !(u.is_finite() && v.is_finite()) {
            continue;
        }
        let evaluated = surface.evaluate(u, v);
        let distance = point.distance(evaluated);
        if !distance.is_finite() {
            continue;
        }
        let normal = surface.derivative_u(u, v).cross(surface.derivative_v(u, v));
        let magnitude = normal.magnitude();
        let outward = if magnitude.is_finite() && magnitude > 1.0e-15 {
            let unit = normal / magnitude;
            Some(if face.orientation { unit } else { -unit })
        } else {
            None
        };
        if best.is_none_or(|(current, _)| distance < current) {
            best = Some((distance, outward));
        }
    }
    best
}

struct SampledFace<S> {
    surface: S,
    orientation: bool,
    samples: Vec<(f64, f64, Point3)>,
}

fn sample_face<S>(surface: S, orientation: bool) -> SampledFace<S>
where
    S: ParametricSurface<Point = Point3, Vector = Vector3> + Clone,
{
    let mut samples = Vec::new();
    if let (Some(u_range), Some(v_range)) = surface.try_range_tuple()
        && u_range.0.is_finite()
        && u_range.1.is_finite()
        && v_range.0.is_finite()
        && v_range.1.is_finite()
    {
        let divisions = 3usize;
        for i in 0..=divisions {
            let u = u_range.0 + (u_range.1 - u_range.0) * i as f64 / divisions as f64;
            for j in 0..=divisions {
                let v = v_range.0 + (v_range.1 - v_range.0) * j as f64 / divisions as f64;
                let point = surface.evaluate(u, v);
                if point.x.is_finite() && point.y.is_finite() && point.z.is_finite() {
                    samples.push((u, v, point));
                }
            }
        }
    }
    SampledFace {
        surface,
        orientation,
        samples,
    }
}

/// Measures chordal deviation and normal orientation of a mesh against the
/// carrier surfaces of a B-Rep shell set.
///
/// Each vertex and triangle centroid is projected to the nearest carrier
/// surface by a sampled-grid seeded Newton projection; the triangle normal is
/// compared with that face's orientation-adjusted outward normal. Triangles
/// whose area is at or below `area_tolerance` are counted as degenerate and
/// excluded from the inverted test.
pub fn measure_mesh_brep_fidelity<C, S>(
    shells: &[Shell<Point3, C, S>],
    mesh: &TriangleMesh,
    area_tolerance: f64,
) -> MeshBRepFidelityReport
where
    S: ParametricSurface<Point = Point3, Vector = Vector3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>
        + Clone,
{
    let mut report = MeshBRepFidelityReport::default();
    let faces: Vec<SampledFace<S>> = shells
        .iter()
        .flat_map(Shell::face_iter)
        .map(|face| sample_face(face.surface(), face.orientation()))
        .collect();
    if faces.is_empty() || mesh.vertices.is_empty() {
        report.non_finite_samples += 1;
        return report;
    }
    let area_tolerance = if area_tolerance.is_finite() && area_tolerance >= 0.0 {
        area_tolerance
    } else {
        0.0
    };
    for point in &mesh.vertices {
        let point = Point3::new(point[0], point[1], point[2]);
        report.vertices += 1;
        match nearest_surface(point, &faces) {
            Some((distance, _)) if distance.is_finite() => {
                report.max_vertex_surface_deviation =
                    report.max_vertex_surface_deviation.max(distance);
            }
            _ => report.non_finite_samples += 1,
        }
    }
    for indices in &mesh.triangles {
        report.triangles += 1;
        let (Some(a), Some(b), Some(c)) = (
            mesh.vertices.get(indices[0]),
            mesh.vertices.get(indices[1]),
            mesh.vertices.get(indices[2]),
        ) else {
            report.degenerate_triangles += 1;
            continue;
        };
        let edge_ab = subtract(*b, *a);
        let edge_ac = subtract(*c, *a);
        let normal = cross(edge_ab, edge_ac);
        let magnitude = magnitude3(normal);
        if !magnitude.is_finite() || 0.5 * magnitude <= area_tolerance {
            report.degenerate_triangles += 1;
            continue;
        }
        let centroid = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        let centroid_point = Point3::new(centroid[0], centroid[1], centroid[2]);
        match nearest_surface(centroid_point, &faces) {
            Some((distance, Some(outward))) if distance.is_finite() => {
                report.max_centroid_surface_deviation =
                    report.max_centroid_surface_deviation.max(distance);
                let oriented = dot3(normal, [outward.x, outward.y, outward.z]);
                if oriented < -1.0e-9 * magnitude {
                    report.inverted_triangles += 1;
                }
            }
            Some((distance, None)) if distance.is_finite() => {
                report.max_centroid_surface_deviation =
                    report.max_centroid_surface_deviation.max(distance);
                report.non_finite_samples += 1;
            }
            _ => report.unassigned_triangles += 1,
        }
    }
    report
}

fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn dot3(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn magnitude3(vector: [f64; 3]) -> f64 {
    dot3(vector, vector).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use truck_craft_geometry::prelude::{BsplineSurface, KnotVector, Vector4};

    fn flat_patch(offset_x: f64) -> GeneralSurfacePatch {
        let knots = (
            KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]),
            KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]),
        );
        let rows = (0..2)
            .map(|u| {
                (0..2)
                    .map(|v| Vector4::new(offset_x + 2.0 * u as f64, 2.0 * v as f64, 0.0, 1.0))
                    .collect()
            })
            .collect();
        let surface = BsplineSurface::try_new(knots, rows).expect("valid patch");
        let domain =
            truck_craft_geometry::prelude::SurfaceDomain::new(0.0, 1.0, 0.0, 1.0).expect("domain");
        GeneralSurfacePatch::new(surface, domain).expect("valid general patch")
    }

    #[test]
    fn overlap_boundary_rejects_empty_topology_and_missing_loops() {
        let patch_a = flat_patch(0.0);
        let patch_b = flat_patch(0.0);
        let report =
            measure_overlap_boundary_error(&patch_a, &patch_b, &SsiTopology::Disjoint, 1.0e-6);
        assert_eq!(report.loops, 0);
        assert!(!report.passed(1.0e-6));
        let empty = SsiTopology::OverlapRegions {
            boundary_loops: Vec::new(),
            same_sense: true,
        };
        assert!(!measure_overlap_boundary_error(&patch_a, &patch_b, &empty, 1.0e-6).passed(1.0e-6));
    }

    #[test]
    fn winding_invariance_rotates_mesh_and_query_together() {
        let mesh = TriangleMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        };
        let rotations = [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
        ];
        let report = measure_winding_direction_invariance(&mesh, [0.25, 0.25, 0.25], &rotations);
        assert!(report.passed(1.0e-10), "{report:?}");
        assert_eq!(report.samples, 4);
        assert_eq!(report.nan_samples, 0);
        let queries = [
            WindingQuery {
                point: [0.25, 0.25, 0.25],
                expected_inside: true,
            },
            WindingQuery {
                point: [5.0, 5.0, 5.0],
                expected_inside: false,
            },
        ];
        let boundary = audit_winding_boundary_probes(&mesh, &queries);
        assert!(boundary.passed(1.0e-9), "{boundary:?}");
    }
}

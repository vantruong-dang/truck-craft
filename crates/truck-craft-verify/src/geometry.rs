//! Deterministic geometric checks over sampled B-rep curves and triangle meshes.

use crate::exact_predicates::{orient2d, orient3d};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use truck_craft_geometry::prelude::{
    BoundedCurve, InnerSpace, MetricSpace, ParametricCurve, ParametricSurface, Point3,
    SearchParameter, SurfaceParameter, Vector3,
};
use truck_craft_topology::{EdgeId, Shell};

/// The narrow phase of [`self_intersection_count`] is exact.
pub const SI_EXACT: bool = true;

/// Position-indexed triangle mesh used by the self-intersection checker.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriangleMesh {
    /// Cartesian vertex coordinates.
    pub vertices: Vec<[f64; 3]>,
    /// Triangle vertex indices.
    pub triangles: Vec<[usize; 3]>,
}

/// Geometric measurements added to a topology receipt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryMeasurements {
    /// Maximum sampled edge-to-adjacent-face distance.
    pub max_edge_face_deviation: f64,
    /// Maximum endpoint-to-edge-polyline distance.
    pub max_vertex_edge_deviation: f64,
    /// Number of intersecting triangle pairs without shared vertices.
    pub self_intersection_count: usize,
}

/// Counts triangle-mesh edges that do not have exactly two incident triangles.
pub fn unmatched_triangle_edge_count(mesh: &TriangleMesh) -> usize {
    let mut edges = BTreeMap::<(usize, usize), usize>::new();
    mesh.triangles.iter().for_each(|triangle| {
        (0..3).for_each(|index| {
            let a = triangle[index];
            let b = triangle[(index + 1) % 3];
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        });
    });
    edges.values().filter(|uses| **uses != 2).count()
}

/// Shared-edge watertightness of a triangle mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WatertightnessReport {
    /// Edges used by exactly one triangle: a hole or an unsplit seam.
    pub open_boundary_edges: usize,
    /// Edges used by more than two triangles.
    pub non_manifold_edges: usize,
    /// Open edges with a boundary vertex strictly inside them: T-junctions.
    pub t_junction_cracks: usize,
}

impl WatertightnessReport {
    /// Whether the mesh has no open, non-manifold or T-junction edge.
    pub const fn is_watertight(self) -> bool {
        self.open_boundary_edges == 0 && self.non_manifold_edges == 0 && self.t_junction_cracks == 0
    }
}

/// Measures shared-edge watertightness, including T-junction splits between
/// adjacent faces.
///
/// A T-junction is an open edge `(a, b)` whose interior contains the endpoint
/// of another open edge: two faces agree geometrically, but one side is
/// tessellated with an extra vertex, so index-based adjacency reports a crack.
/// Only open edges are tested against open-edge vertices, which keeps the cost
/// quadratic in the boundary size instead of the whole mesh.
///
/// A non-finite or non-positive `tolerance` disables approximate T-junction
/// matching (only exactly collinear vertices are reported).
pub fn shared_edge_watertightness(mesh: &TriangleMesh, tolerance: f64) -> WatertightnessReport {
    let mut uses = BTreeMap::<(usize, usize), usize>::new();
    mesh.triangles.iter().for_each(|triangle| {
        (0..3).for_each(|index| {
            let a = triangle[index];
            let b = triangle[(index + 1) % 3];
            *uses.entry((a.min(b), a.max(b))).or_default() += 1;
        });
    });
    let open: Vec<(usize, usize)> = uses
        .iter()
        .filter(|(_, uses)| **uses == 1)
        .map(|(edge, _)| *edge)
        .collect();
    let non_manifold_edges = uses.values().filter(|uses| **uses > 2).count();
    let boundary_vertices: BTreeSet<usize> = open.iter().flat_map(|(a, b)| [*a, *b]).collect();
    let tolerance = if tolerance.is_finite() && tolerance > 0.0 {
        tolerance
    } else {
        0.0
    };
    let t_junction_cracks = open
        .iter()
        .filter(|(a, b)| {
            let (Some(start), Some(end)) = (mesh.vertices.get(*a), mesh.vertices.get(*b)) else {
                return false;
            };
            boundary_vertices.iter().any(|vertex| {
                vertex != a
                    && vertex != b
                    && mesh.vertices.get(*vertex).is_some_and(|point| {
                        point_strictly_on_segment(*point, *start, *end, tolerance)
                    })
            })
        })
        .count();
    WatertightnessReport {
        open_boundary_edges: open.len(),
        non_manifold_edges,
        t_junction_cracks,
    }
}

/// Tangent-plane kink across one shell edge, sampled at interior points.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeDihedralGap {
    /// Midpoint of the edge curve.
    pub midpoint: [f64; 3],
    /// Largest angle between the two incident outward face normals, radians.
    pub gap_radians: f64,
    /// Index pair of the two incident faces in shell-major face order.
    pub faces: [usize; 2],
}

/// Samples every manifold edge and measures the largest analytic normal angle
/// between its two incident B-Rep faces.
///
/// The normals come from the surface derivatives at the nearest `(u, v)` of
/// sampled points on the shared 3D edge curve, not from a tessellation, so a
/// degenerate mesh cannot hide or invent a tangent kink. A zero gap on a
/// filleted edge is `G1` continuity; edges without exactly two incident faces
/// are skipped.
pub fn analytic_g1_edge_gaps<C, S>(
    shells: &[Shell<Point3, C, S>],
    divisions: usize,
) -> Option<Vec<EdgeDihedralGap>>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3> + Clone,
    S: ParametricSurface<Point = Point3, Vector = Vector3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + Clone,
{
    if divisions == 0 {
        return None;
    }
    let mut incident: HashMap<EdgeId<C>, Vec<(usize, S, bool)>> = HashMap::new();
    let mut face_index = 0usize;
    for shell in shells {
        for face in shell.face_iter() {
            let surface = face.surface();
            let orientation = face.orientation();
            for edge in face.edge_iter() {
                incident.entry(edge.id()).or_default().push((
                    face_index,
                    surface.clone(),
                    orientation,
                ));
            }
            face_index += 1;
        }
    }
    let mut seen = HashSet::new();
    let mut gaps = Vec::new();
    for shell in shells {
        for edge in shell.edge_iter() {
            if !seen.insert(edge.id()) {
                continue;
            }
            let Some(faces) = incident.get(&edge.id()) else {
                continue;
            };
            if faces.len() != 2 {
                continue;
            }
            let curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            let mut max_gap = 0.0_f64;
            let mut valid = true;
            for step in 1..=divisions {
                let t = t0 + (t1 - t0) * step as f64 / (divisions + 1) as f64;
                let point = curve.evaluate(t);
                let normals: Option<Vec<Vector3>> = faces
                    .iter()
                    .map(|(_, surface, orientation)| {
                        let (u, v) = surface.search_parameter(point, None, 50)?;
                        let normal = surface.derivative_u(u, v).cross(surface.derivative_v(u, v));
                        if normal.magnitude2() <= 0.0 {
                            return None;
                        }
                        let normal = normal.normalize();
                        Some(if *orientation { normal } else { -normal })
                    })
                    .collect();
                let Some(normals) = normals else {
                    valid = false;
                    break;
                };
                let cosine = normals[0].dot(normals[1]).clamp(-1.0, 1.0);
                max_gap = max_gap.max(cosine.acos());
            }
            if !valid {
                return None;
            }
            let midpoint = curve.evaluate((t0 + t1) * 0.5);
            gaps.push(EdgeDihedralGap {
                midpoint: [midpoint.x, midpoint.y, midpoint.z],
                gap_radians: max_gap,
                faces: [faces[0].0, faces[1].0],
            });
        }
    }
    Some(gaps)
}

/// C1 tangency continuity report along edges touching selected fillet faces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilletC1Report {
    /// Angular tolerance used to classify violating edges, in radians.
    pub tolerance_radians: f64,
    /// Shared edges sampled between a fillet face and its adjacent face.
    pub edges: usize,
    /// Interior samples evaluated along those shared edges.
    pub samples: usize,
    /// Largest observed normal angle between a fillet face and its neighbor.
    pub max_angle_radians: f64,
    /// Mean of the per-edge maximum normal angles.
    pub mean_angle_radians: f64,
    /// Edges whose maximum normal angle exceeds `tolerance_radians`.
    pub violating_edges: usize,
    /// Edges ignored as perpendicular fillet run-outs into transverse faces.
    pub run_out_edges: usize,
    /// Samples whose nearest surface parameter or normal was invalid.
    pub non_finite_samples: usize,
}

impl FilletC1Report {
    /// Whether at least one fillet edge was sampled and every angle fits tolerance.
    pub fn passed(&self) -> bool {
        self.tolerance_radians.is_finite()
            && self.tolerance_radians > 0.0
            && self.edges > 0
            && self.samples > 0
            && self.non_finite_samples == 0
            && self.violating_edges == 0
            && self.max_angle_radians.is_finite()
            && self.max_angle_radians <= self.tolerance_radians
    }
}

/// Samples normal angles along shared edges incident to fillet faces.
///
/// A face is treated as a fillet face when `is_fillet_face(surface)` returns
/// true. Every manifold edge with exactly two incident faces and at least one
/// selected fillet face is sampled at `divisions` interior curve parameters.
/// The normal angle is measured from the analytic surface derivatives, not
/// from tessellation, so a chamfer or broken-angle fillet is reported directly.
/// Perpendicular run-outs where a fillet terminates on a transverse face are
/// counted in [`FilletC1Report::run_out_edges`] and excluded from tangency
/// violations; a fillet seam is expected to be tangent, while an end run-out
/// meets its transverse cap at roughly a right angle.
pub fn audit_fillet_c1_tangency<C, S, F>(
    shells: &[Shell<Point3, C, S>],
    divisions: usize,
    tolerance_radians: f64,
    is_fillet_face: F,
) -> FilletC1Report
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3> + Clone,
    S: ParametricSurface<Point = Point3, Vector = Vector3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + Clone,
    F: Fn(&S) -> bool,
{
    let mut report = FilletC1Report {
        tolerance_radians,
        edges: 0,
        samples: 0,
        max_angle_radians: 0.0,
        mean_angle_radians: 0.0,
        violating_edges: 0,
        run_out_edges: 0,
        non_finite_samples: 0,
    };
    if divisions == 0 || !(tolerance_radians.is_finite() && tolerance_radians > 0.0) {
        return report;
    }
    let mut incident: HashMap<EdgeId<C>, Vec<(S, bool, bool)>> = HashMap::new();
    for shell in shells {
        for face in shell.face_iter() {
            let surface = face.surface();
            let orientation = face.orientation();
            let selected = is_fillet_face(&surface);
            for edge in face.edge_iter() {
                incident.entry(edge.id()).or_default().push((
                    surface.clone(),
                    orientation,
                    selected,
                ));
            }
        }
    }
    let mut seen = HashSet::new();
    let mut angle_sum = 0.0_f64;
    for shell in shells {
        for edge in shell.edge_iter() {
            if !seen.insert(edge.id()) {
                continue;
            }
            let Some(faces) = incident.get(&edge.id()) else {
                continue;
            };
            if faces.len() != 2 || !(faces[0].2 || faces[1].2) {
                continue;
            }
            let curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            let mut edge_max = 0.0_f64;
            let mut valid = true;
            for step in 1..=divisions {
                let t = t0 + (t1 - t0) * step as f64 / (divisions + 1) as f64;
                let point = curve.evaluate(t);
                let normals: Option<Vec<Vector3>> = faces
                    .iter()
                    .map(|(surface, orientation, _)| {
                        let (u, v) = surface.search_parameter(point, None, 50)?;
                        let normal = surface.derivative_u(u, v).cross(surface.derivative_v(u, v));
                        if normal.magnitude2() <= 0.0 {
                            return None;
                        }
                        let normal = normal.normalize();
                        Some(if *orientation { normal } else { -normal })
                    })
                    .collect();
                let Some(normals) = normals else {
                    report.non_finite_samples += 1;
                    valid = false;
                    continue;
                };
                report.samples += 1;
                let cosine = normals[0].dot(normals[1]).clamp(-1.0, 1.0);
                let angle = cosine.acos();
                if angle.is_finite() {
                    edge_max = edge_max.max(angle);
                } else {
                    report.non_finite_samples += 1;
                    valid = false;
                }
            }
            if !valid || !edge_max.is_finite() {
                continue;
            }
            let right_angle = std::f64::consts::FRAC_PI_2;
            if (edge_max - right_angle).abs() <= tolerance_radians {
                report.run_out_edges += 1;
                continue;
            }
            report.edges += 1;
            report.max_angle_radians = report.max_angle_radians.max(edge_max);
            angle_sum += edge_max;
            if edge_max > tolerance_radians {
                report.violating_edges += 1;
            }
        }
    }
    if report.edges > 0 {
        report.mean_angle_radians = angle_sum / report.edges as f64;
    }
    report
}

/// Backward-compatible alias for [`analytic_g1_edge_gaps`].
pub fn edge_dihedral_gaps<C, S>(
    shells: &[Shell<Point3, C, S>],
    divisions: usize,
) -> Option<Vec<EdgeDihedralGap>>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3> + Clone,
    S: ParametricSurface<Point = Point3, Vector = Vector3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + Clone,
{
    analytic_g1_edge_gaps(shells, divisions)
}

/// Mean and worst dihedral angle between adjacent triangles of a welded mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshDihedralReport {
    /// Interior mesh edges shared by exactly two triangles.
    pub shared_edges: usize,
    /// Largest angle between adjacent triangle normals over all shared edges.
    pub max_gap_radians: f64,
    /// Mean angle between adjacent triangle normals over all shared edges.
    pub mean_gap_radians: f64,
}

/// Measures triangle-normal jumps across a welded triangle mesh.
///
/// This is the tessellation-side statistical view: on a curved patch it shows
/// how much facet noise comes from the mesher itself, separately from the
/// analytic B-Rep G1 gap of [`analytic_g1_edge_gaps`].
pub fn mesh_dihedral_gaps(mesh: &TriangleMesh) -> Option<MeshDihedralReport> {
    let mut normals = Vec::with_capacity(mesh.triangles.len());
    for triangle in &mesh.triangles {
        let (Some(a), Some(b), Some(c)) = (
            mesh.vertices.get(triangle[0]),
            mesh.vertices.get(triangle[1]),
            mesh.vertices.get(triangle[2]),
        ) else {
            return None;
        };
        let normal = cross(subtract(*b, *a), subtract(*c, *a));
        let magnitude = normal_magnitude(normal);
        if !(magnitude.is_finite() && magnitude > 1.0e-15) {
            return None;
        }
        normals.push([
            normal[0] / magnitude,
            normal[1] / magnitude,
            normal[2] / magnitude,
        ]);
    }
    let mut edges: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (triangle_index, triangle) in mesh.triangles.iter().enumerate() {
        for index in 0..3 {
            let a = triangle[index];
            let b = triangle[(index + 1) % 3];
            edges
                .entry((a.min(b), a.max(b)))
                .or_default()
                .push(triangle_index);
        }
    }
    let mut shared_edges = 0usize;
    let mut max_gap = 0.0_f64;
    let mut sum_gap = 0.0_f64;
    for triangles in edges.values() {
        if triangles.len() != 2 {
            continue;
        }
        let cosine = dot(normals[triangles[0]], normals[triangles[1]]).clamp(-1.0, 1.0);
        let gap = cosine.acos();
        shared_edges += 1;
        max_gap = max_gap.max(gap);
        sum_gap += gap;
    }
    (shared_edges > 0).then_some(MeshDihedralReport {
        shared_edges,
        max_gap_radians: max_gap,
        mean_gap_radians: sum_gap / shared_edges as f64,
    })
}

/// Welds coincident vertices of a triangle mesh within `tolerance`.
///
/// A tessellated B-rep keeps one position entry per face, so index-based
/// adjacency sees duplicate seams even on a watertight shell. Welding by
/// position restores shared edge indices deterministically (ordered map and a
/// scan through at most 27 neighbouring cells).
pub fn weld_triangle_mesh(mesh: &TriangleMesh, tolerance: f64) -> TriangleMesh {
    let tolerance = if tolerance.is_finite() && tolerance > 0.0 {
        tolerance
    } else {
        1.0e-9
    };
    let cell = tolerance * 4.0;
    let mut cells: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut remap: Vec<usize> = Vec::with_capacity(mesh.vertices.len());
    for point in &mesh.vertices {
        let key = [
            (point[0] / cell).floor() as i64,
            (point[1] / cell).floor() as i64,
            (point[2] / cell).floor() as i64,
        ];
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(candidates) = cells.get(&[key[0] + dx, key[1] + dy, key[2] + dz]) {
                        for &index in candidates {
                            let other = vertices[index];
                            let distance = ((point[0] - other[0]) * (point[0] - other[0])
                                + (point[1] - other[1]) * (point[1] - other[1])
                                + (point[2] - other[2]) * (point[2] - other[2]))
                                .sqrt();
                            if distance <= tolerance {
                                found = Some(index);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let index = match found {
            Some(index) => index,
            None => {
                let index = vertices.len();
                vertices.push(*point);
                cells.entry(key).or_default().push(index);
                index
            }
        };
        remap.push(index);
    }
    let triangles = mesh
        .triangles
        .iter()
        .filter_map(|triangle| {
            let mapped = [remap[triangle[0]], remap[triangle[1]], remap[triangle[2]]];
            (mapped[0] != mapped[1] && mapped[1] != mapped[2] && mapped[0] != mapped[2])
                .then_some(mapped)
        })
        .collect();
    TriangleMesh {
        vertices,
        triangles,
    }
}

/// Triangle and tessellation quality summary.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TriangleQualityReport {
    /// Number of non-degenerate triangles.
    pub triangles: usize,
    /// Triangles with area at or below `1e-12`.
    pub degenerate_triangles: usize,
    /// Smallest triangle area.
    pub min_area: f64,
    /// Smallest triangle altitude (shortest height).
    pub min_altitude: f64,
    /// Largest longest-edge over shortest-altitude ratio.
    pub max_aspect_ratio: f64,
}

/// Measures triangle area, altitude and aspect quality of a triangle mesh.
pub fn triangle_quality(mesh: &TriangleMesh) -> TriangleQualityReport {
    let mut report = TriangleQualityReport {
        min_area: f64::INFINITY,
        min_altitude: f64::INFINITY,
        ..Default::default()
    };
    for indices in &mesh.triangles {
        let (Some(a), Some(b), Some(c)) = (
            mesh.vertices.get(indices[0]),
            mesh.vertices.get(indices[1]),
            mesh.vertices.get(indices[2]),
        ) else {
            report.degenerate_triangles += 1;
            continue;
        };
        let area = 0.5 * normal_magnitude(cross(subtract(*b, *a), subtract(*c, *a)));
        let longest = distance(*a, *b).max(distance(*b, *c)).max(distance(*c, *a));
        if !(area.is_finite() && area > 1.0e-12 && longest.is_finite() && longest > 0.0) {
            report.degenerate_triangles += 1;
            continue;
        }
        let altitude = 2.0 * area / longest;
        report.triangles += 1;
        report.min_area = report.min_area.min(area);
        report.min_altitude = report.min_altitude.min(altitude);
        report.max_aspect_ratio = report.max_aspect_ratio.max(longest / altitude);
    }
    if report.triangles == 0 {
        report.min_area = 0.0;
        report.min_altitude = 0.0;
    }
    report
}

/// Whether `point` lies in the open segment `(start, end)` within `tolerance`.
fn point_strictly_on_segment(
    point: [f64; 3],
    start: [f64; 3],
    end: [f64; 3],
    tolerance: f64,
) -> bool {
    let direction = subtract(end, start);
    let length_squared = dot(direction, direction);
    if !(length_squared.is_finite() && length_squared > 0.0) {
        return false;
    }
    let parameter = dot(subtract(point, start), direction) / length_squared;
    let margin = (tolerance / length_squared.sqrt()).min(0.25);
    if parameter <= margin || parameter >= 1.0 - margin {
        return false;
    }
    let projected = [
        start[0] + direction[0] * parameter,
        start[1] + direction[1] * parameter,
        start[2] + direction[2] * parameter,
    ];
    normal_magnitude(subtract(point, projected)) <= tolerance
}

#[derive(Clone)]
struct AabbNode {
    bounds: [[f64; 3]; 2],
    children: Option<(usize, usize)>,
    triangles: Vec<usize>,
}

type TriangleRecord = (usize, [usize; 3], [[f64; 3]; 3], [[f64; 3]; 2]);

/// Counts non-adjacent triangle pairs that intersect in 3D.
///
/// The candidate sweep is sorted by X bounds. Pairs sharing a vertex index or
/// a geometrically coincident vertex within `tolerance` are treated as adjacent.
// INVARIANT (WHY): Coplanar overlap, grazing contact and straddling crossings
// must be counted from exact orientation signs regardless of coordinate scale.
// Guarded by mutation_19_si_exact_grazing_coplanar_is_caught.
pub fn self_intersection_count(mesh: &TriangleMesh, tolerance: f64) -> usize {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return 0;
    }
    let triangles: Vec<_> = mesh
        .triangles
        .iter()
        .enumerate()
        .filter_map(|(index, indices)| {
            let points = [
                *mesh.vertices.get(indices[0])?,
                *mesh.vertices.get(indices[1])?,
                *mesh.vertices.get(indices[2])?,
            ];
            points
                .iter()
                .all(|point| point.iter().all(|value| value.is_finite()))
                .then_some((index, *indices, points, bounds(points)))
        })
        .collect();
    let ordered: Vec<_> = (0..triangles.len()).collect();
    let mut nodes = Vec::with_capacity(triangles.len().saturating_mul(2));
    let root = build_aabb_tree(ordered, &triangles, &mut nodes);
    (0..triangles.len())
        .map(|index| {
            let mut candidates = vec![root];
            let mut intersections = 0;
            while let Some(node_index) = candidates.pop() {
                if !bounds_overlap(triangles[index].3, nodes[node_index].bounds, tolerance) {
                    continue;
                }
                if let Some((left, right)) = nodes[node_index].children {
                    candidates.extend([left, right]);
                } else {
                    nodes[node_index]
                        .triangles
                        .iter()
                        .copied()
                        .filter(|other| *other > index)
                        .for_each(|other| {
                            let a = triangles[index];
                            let b = triangles[other];
                            if shares_vertex(a.1, b.1, a.2, b.2, tolerance)
                                || !bounds_overlap(a.3, b.3, tolerance)
                            {
                                return;
                            }
                            if triangles_intersect(a.2, b.2) {
                                intersections += 1;
                            }
                        });
                }
            }
            intersections
        })
        .sum()
}

fn build_aabb_tree(
    mut indices: Vec<usize>,
    triangles: &[TriangleRecord],
    nodes: &mut Vec<AabbNode>,
) -> usize {
    let node_index = nodes.len();
    let node_bounds = indices
        .iter()
        .map(|index| triangles[*index].3)
        .reduce(union_bounds)
        .unwrap_or([[0.0; 3]; 2]);
    nodes.push(AabbNode {
        bounds: node_bounds,
        children: None,
        triangles: Vec::new(),
    });
    if indices.len() <= 8 {
        nodes[node_index].triangles = indices;
        node_index
    } else {
        let axis = (0..3)
            .max_by(|left, right| {
                let left_width = node_bounds[1][*left] - node_bounds[0][*left];
                let right_width = node_bounds[1][*right] - node_bounds[0][*right];
                left_width.total_cmp(&right_width)
            })
            .unwrap_or(0);
        indices.sort_by(|left, right| {
            let left_center = triangles[*left].3[0][axis] + triangles[*left].3[1][axis];
            let right_center = triangles[*right].3[0][axis] + triangles[*right].3[1][axis];
            left_center
                .total_cmp(&right_center)
                .then_with(|| left.cmp(right))
        });
        let right_indices = indices.split_off(indices.len() / 2);
        let left = build_aabb_tree(indices, triangles, nodes);
        let right = build_aabb_tree(right_indices, triangles, nodes);
        nodes[node_index].children = Some((left, right));
        node_index
    }
}

fn union_bounds(left: [[f64; 3]; 2], right: [[f64; 3]; 2]) -> [[f64; 3]; 2] {
    [
        std::array::from_fn(|axis| left[0][axis].min(right[0][axis])),
        std::array::from_fn(|axis| left[1][axis].max(right[1][axis])),
    ]
}

/// Samples every edge and measures its distance to each incident face carrier.
pub fn measure_edge_face_deviation<C, S>(
    shells: &[Shell<Point3, C, S>],
    divisions: usize,
) -> Option<(f64, f64)>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3> + Clone,
    S: ParametricSurface<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + Clone,
{
    if divisions == 0 {
        return None;
    }
    let mut max_edge_face: f64 = 0.0;
    let mut max_vertex_edge: f64 = 0.0;
    let mut edge_count = 0usize;
    let incident_surfaces: HashMap<EdgeId<C>, Vec<S>> = shells
        .iter()
        .flat_map(Shell::face_iter)
        .flat_map(|face| {
            let surface = face.surface().clone();
            face.edge_iter()
                .map(move |edge| (edge.id(), surface.clone()))
        })
        .fold(HashMap::new(), |mut surfaces, (edge_id, surface)| {
            surfaces.entry(edge_id).or_default().push(surface);
            surfaces
        });
    shells.iter().for_each(|shell| {
        shell.edge_iter().for_each(|edge| {
            let curve = edge.curve();
            let (low, high) = curve.range_tuple();
            let points: Vec<_> = (0..=divisions)
                .map(|index| curve.evaluate(low + (high - low) * index as f64 / divisions as f64))
                .collect();
            let front = edge.front().point();
            let back = edge.back().point();
            max_vertex_edge = max_vertex_edge
                .max(distance_to_polyline(front, &points))
                .max(distance_to_polyline(back, &points));
            incident_surfaces
                .get(&edge.id())
                .into_iter()
                .flatten()
                .for_each(|surface| {
                    points.iter().for_each(|point| {
                        let deviation = surface
                            .search_parameter(*point, None, 12)
                            .map(|(u, v)| point.distance(surface.evaluate(u, v)))
                            .unwrap_or(f64::INFINITY);
                        max_edge_face = max_edge_face.max(deviation);
                    });
                });
            edge_count += 1;
        });
    });
    (edge_count > 0).then_some((max_edge_face, max_vertex_edge))
}

fn distance_to_polyline(point: Point3, polyline: &[Point3]) -> f64 {
    polyline
        .windows(2)
        .map(|segment| point_segment_distance(point, segment[0], segment[1]))
        .fold(f64::INFINITY, f64::min)
}

fn point_segment_distance(point: Point3, start: Point3, end: Point3) -> f64 {
    let direction = end - start;
    let length_squared = direction.magnitude2();
    let parameter = if length_squared > 0.0 {
        ((point - start).dot(direction) / length_squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (point - (start + direction * parameter)).magnitude()
}

fn bounds(points: [[f64; 3]; 3]) -> [[f64; 3]; 2] {
    [
        std::array::from_fn(|axis| {
            points
                .iter()
                .map(|point| point[axis])
                .fold(f64::INFINITY, f64::min)
        }),
        std::array::from_fn(|axis| {
            points
                .iter()
                .map(|point| point[axis])
                .fold(f64::NEG_INFINITY, f64::max)
        }),
    ]
}

fn bounds_overlap(left: [[f64; 3]; 2], right: [[f64; 3]; 2], tolerance: f64) -> bool {
    (0..3).all(|axis| {
        left[0][axis] <= right[1][axis] + tolerance && right[0][axis] <= left[1][axis] + tolerance
    })
}

fn shares_vertex(
    left_indices: [usize; 3],
    right_indices: [usize; 3],
    left: [[f64; 3]; 3],
    right: [[f64; 3]; 3],
    tolerance: f64,
) -> bool {
    left_indices
        .iter()
        .zip(left.iter())
        .any(|(left_index, left_point)| {
            right_indices
                .iter()
                .zip(right.iter())
                .any(|(right_index, right_point)| {
                    left_index == right_index || distance(*left_point, *right_point) <= tolerance
                })
        })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjectionAxis {
    X,
    Y,
    Z,
}

fn triangle_projection_axis(triangle: [[f64; 3]; 3]) -> Option<ProjectionAxis> {
    let n_z = orient2d(
        [triangle[0][0], triangle[0][1]],
        [triangle[1][0], triangle[1][1]],
        [triangle[2][0], triangle[2][1]],
    );
    if n_z != 0 {
        return Some(ProjectionAxis::Z);
    }
    let n_x = orient2d(
        [triangle[0][1], triangle[0][2]],
        [triangle[1][1], triangle[1][2]],
        [triangle[2][1], triangle[2][2]],
    );
    if n_x != 0 {
        return Some(ProjectionAxis::X);
    }
    let n_y = orient2d(
        [triangle[0][2], triangle[0][0]],
        [triangle[1][2], triangle[1][0]],
        [triangle[2][2], triangle[2][0]],
    );
    (n_y != 0).then_some(ProjectionAxis::Y)
}

fn project_cyclic(point: [f64; 3], axis: ProjectionAxis) -> [f64; 2] {
    match axis {
        ProjectionAxis::X => [point[1], point[2]],
        ProjectionAxis::Y => [point[2], point[0]],
        ProjectionAxis::Z => [point[0], point[1]],
    }
}

fn point_on_segment_2d(start: [f64; 2], end: [f64; 2], point: [f64; 2]) -> bool {
    let x_min = start[0].min(end[0]);
    let x_max = start[0].max(end[0]);
    let y_min = start[1].min(end[1]);
    let y_max = start[1].max(end[1]);
    point[0] >= x_min && point[0] <= x_max && point[1] >= y_min && point[1] <= y_max
}

fn segments_intersect_2d_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let ab_c = orient2d(a, b, c);
    let ab_d = orient2d(a, b, d);
    let cd_a = orient2d(c, d, a);
    let cd_b = orient2d(c, d, b);
    if ab_c == 0 && point_on_segment_2d(a, b, c) {
        return true;
    }
    if ab_d == 0 && point_on_segment_2d(a, b, d) {
        return true;
    }
    if cd_a == 0 && point_on_segment_2d(c, d, a) {
        return true;
    }
    if cd_b == 0 && point_on_segment_2d(c, d, b) {
        return true;
    }
    let straddle_ab = (ab_c > 0 && ab_d < 0) || (ab_c < 0 && ab_d > 0);
    let straddle_cd = (cd_a > 0 && cd_b < 0) || (cd_a < 0 && cd_b > 0);
    straddle_ab && straddle_cd
}

fn point_in_triangle_2d_exact(point: [f64; 2], triangle: [[f64; 2]; 3]) -> bool {
    let orientation = orient2d(triangle[0], triangle[1], triangle[2]);
    if orientation == 0 {
        return (0..3).any(|index| {
            let start = triangle[index];
            let end = triangle[(index + 1) % 3];
            orient2d(start, end, point) == 0 && point_on_segment_2d(start, end, point)
        });
    }
    (0..3).all(|index| {
        let side = orient2d(triangle[index], triangle[(index + 1) % 3], point);
        side == 0 || side == orientation
    })
}

fn point_in_triangle_coplanar_exact(
    point: [f64; 3],
    triangle: [[f64; 3]; 3],
    axis: ProjectionAxis,
) -> bool {
    let projected = triangle.map(|vertex| project_cyclic(vertex, axis));
    point_in_triangle_2d_exact(project_cyclic(point, axis), projected)
}

fn segment_intersects_triangle_coplanar_2d(
    start: [f64; 2],
    end: [f64; 2],
    triangle: [[f64; 2]; 3],
) -> bool {
    if point_in_triangle_2d_exact(start, triangle) || point_in_triangle_2d_exact(end, triangle) {
        return true;
    }
    (0..3).any(|index| {
        segments_intersect_2d_exact(start, end, triangle[index], triangle[(index + 1) % 3])
    })
}

fn segment_intersects_triangle_exact(
    start: [f64; 3],
    end: [f64; 3],
    triangle: [[f64; 3]; 3],
) -> bool {
    let Some(axis) = triangle_projection_axis(triangle) else {
        return false;
    };
    let side_start = orient3d(triangle[0], triangle[1], triangle[2], start);
    let side_end = orient3d(triangle[0], triangle[1], triangle[2], end);
    if (side_start > 0 && side_end > 0) || (side_start < 0 && side_end < 0) {
        return false;
    }
    if side_start == 0 && side_end == 0 {
        let projected = triangle.map(|vertex| project_cyclic(vertex, axis));
        return segment_intersects_triangle_coplanar_2d(
            project_cyclic(start, axis),
            project_cyclic(end, axis),
            projected,
        );
    }
    if side_start == 0 {
        return point_in_triangle_coplanar_exact(start, triangle, axis);
    }
    if side_end == 0 {
        return point_in_triangle_coplanar_exact(end, triangle, axis);
    }
    (0..3).all(|index| {
        let edge_volume = orient3d(triangle[index], triangle[(index + 1) % 3], start, end);
        edge_volume == 0 || (edge_volume > 0) == (side_end > 0)
    })
}

fn triangles_intersect(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> bool {
    if triangle_projection_axis(left).is_none() || triangle_projection_axis(right).is_none() {
        return false;
    }
    (0..3).any(|index| segment_intersects_triangle_exact(left[index], left[(index + 1) % 3], right))
        || (0..3).any(|index| {
            segment_intersects_triangle_exact(right[index], right[(index + 1) % 3], left)
        })
}

fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn distance(left: [f64; 3], right: [f64; 3]) -> f64 {
    normal_magnitude(subtract(left, right))
}

fn normal_magnitude(vector: [f64; 3]) -> f64 {
    dot(vector, vector).sqrt()
}

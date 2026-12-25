//! Curvature and fidelity detection for coarse trimmed faces.
//!
//! Pathological NURBS faces whose corner/center normals agree can be
//! misclassified as planar by the coarse fast path and tessellated with only
//! two corner triangles. Such a face has at most four triangles and its chordal
//! deviation from the carrier surface exceeds the requested tolerance. This
//! module detects that condition so the caller can retessellate the face with
//! the full curvature-aware parameter-division path.

use super::*;
use rustc_hash::FxHashSet as HashSet;

/// Only faces with a coarse fan (at most four triangles) are candidates.
/// Larger faces already carry a sampled mesh and are left untouched to preserve
/// the locked representative meshing invariants.
const MAX_COARSE_FACE_TRIANGLES: usize = 4;

/// Barycentric subdivision used to sample chordal deviation inside a triangle.
const DEVIATION_SAMPLES: usize = 4;

fn deviation_at_weights<S: PreMeshableSurface>(
    surface: &S,
    uvs: [Vector2; 3],
    points: [Point3; 3],
    weights: [f64; 3],
    tolerance: f64,
) -> bool {
    let [wa, wb, wc] = weights;
    let uv = uvs[0] * wa + uvs[1] * wb + uvs[2] * wc;
    let surface_point = surface.evaluate(uv.x, uv.y);
    let linear_point = Point3::from_vec(
        points[0].to_vec() * wa + points[1].to_vec() * wb + points[2].to_vec() * wc,
    );
    let deviation = surface_point.distance(linear_point);
    !deviation.is_finite() || deviation > tolerance
}

fn triangle_deviation_exceeds<S: PreMeshableSurface>(
    surface: &S,
    triangle: &[StandardVertex; 3],
    mesh: &PolygonMesh,
    tolerance: f64,
) -> Option<bool> {
    let uv0 = mesh.uv_coords()[triangle[0].uv?];
    let uv1 = mesh.uv_coords()[triangle[1].uv?];
    let uv2 = mesh.uv_coords()[triangle[2].uv?];
    let p0 = mesh.positions()[triangle[0].pos];
    let p1 = mesh.positions()[triangle[1].pos];
    let p2 = mesh.positions()[triangle[2].pos];
    if deviation_at_weights(
        surface,
        [uv0, uv1, uv2],
        [p0, p1, p2],
        [1.0 / 3.0; 3],
        tolerance,
    ) {
        return Some(true);
    }
    let samples = DEVIATION_SAMPLES;
    for i in 0..=samples {
        for j in 0..=samples - i {
            let k = samples - i - j;
            if i == samples || j == samples || k == samples {
                continue;
            }
            let wa = i as f64 / samples as f64;
            let wb = j as f64 / samples as f64;
            let wc = k as f64 / samples as f64;
            if deviation_at_weights(
                surface,
                [uv0, uv1, uv2],
                [p0, p1, p2],
                [wa, wb, wc],
                tolerance,
            ) {
                return Some(true);
            }
        }
    }
    Some(false)
}

fn triangle_normal_is_consistent<S: PreMeshableSurface>(
    surface: &S,
    triangle: &[StandardVertex; 3],
    mesh: &PolygonMesh,
) -> bool {
    let p0 = mesh.positions()[triangle[0].pos];
    let p1 = mesh.positions()[triangle[1].pos];
    let p2 = mesh.positions()[triangle[2].pos];
    let geometric = (p1 - p0).cross(p2 - p0);
    let magnitude = geometric.magnitude();
    if !magnitude.is_finite() || magnitude <= TOLERANCE {
        return true;
    }
    let carrier = match (triangle[0].nor, triangle[1].nor, triangle[2].nor) {
        (Some(n0), Some(n1), Some(n2)) => {
            let sum = mesh.normals()[n0] + mesh.normals()[n1] + mesh.normals()[n2];
            if sum.magnitude() > TOLERANCE {
                Some(sum)
            } else {
                None
            }
        }
        _ => None,
    };
    let carrier = match carrier {
        Some(normal) => Some(normal),
        None => match (triangle[0].uv, triangle[1].uv, triangle[2].uv) {
            (Some(u0), Some(u1), Some(u2)) => {
                let uv0 = mesh.uv_coords()[u0];
                let uv1 = mesh.uv_coords()[u1];
                let uv2 = mesh.uv_coords()[u2];
                Some(surface.normal((uv0.x + uv1.x + uv2.x) / 3.0, (uv0.y + uv1.y + uv2.y) / 3.0))
            }
            _ => None,
        },
    };
    carrier.is_none_or(|normal| geometric.dot(normal) > 0.0)
}

fn triangle_needs_refinement<S: PreMeshableSurface>(
    surface: &S,
    triangle: &[StandardVertex; 3],
    mesh: &PolygonMesh,
    fidelity_tolerance: f64,
) -> bool {
    triangle_deviation_exceeds(surface, triangle, mesh, fidelity_tolerance) == Some(true)
        || !triangle_normal_is_consistent(surface, triangle, mesh)
}

/// Maximum boundary-edge count for a coarse face that was misclassified as
/// planar. Faces with richer trims are already sampled and keep their locked
/// baseline tessellation.
const MAX_COARSE_BOUNDARY_EDGES: usize = 8;

/// Maximum uniform boundary/grid sample count per axis for a forced face.
const MAX_DENSE_GRID_DIVISIONS: usize = 128;

/// Minimum sample count per axis for a forced face.
const MIN_DENSE_GRID_DIVISIONS: usize = 8;

/// Detects a simple-boundary face that the legacy five-point planarity test
/// misclassifies as planar, and returns the dense grid resolution needed to
/// recover curvature fidelity.
pub(in crate::tessellation::triangulation) fn dense_grid_divisions<S: PreMeshableSurface>(
    surface: &S,
    boundary_edge_count: usize,
    tolerance: f64,
) -> Option<usize> {
    if !surface.needs_curvature_adaptive_refinement()
        || !tolerance.is_finite()
        || tolerance <= 0.0
        || boundary_edge_count == 0
        || boundary_edge_count > MAX_COARSE_BOUNDARY_EDGES
    {
        return None;
    }
    let (Some((u0, u1)), Some((v0, v1))) = surface.try_range_tuple() else {
        return None;
    };
    if ![u0, u1, v0, v1].into_iter().all(f64::is_finite) {
        return None;
    }
    let center = ((u0 + u1) * 0.5, (v0 + v1) * 0.5);
    let normal = surface.normal(center.0, center.1);
    let corners_and_center = [(u0, v0), (u1, v0), (u0, v1), (u1, v1), center];
    if !corners_and_center
        .into_iter()
        .all(|(u, v)| normal.dot(surface.normal(u, v)) > 1.0 - 1.0e-10)
    {
        return None;
    }
    let p00 = surface.evaluate(u0, v0);
    let p10 = surface.evaluate(u1, v0);
    let p01 = surface.evaluate(u0, v1);
    let p11 = surface.evaluate(u1, v1);
    const SAMPLES: usize = 4;
    let mut max_deviation = 0.0_f64;
    for i in 0..=SAMPLES {
        for j in 0..=SAMPLES {
            let s = i as f64 / SAMPLES as f64;
            let t = j as f64 / SAMPLES as f64;
            let u = u0 + (u1 - u0) * s;
            let v = v0 + (v1 - v0) * t;
            let bottom = p00.to_vec() * (1.0 - s) + p10.to_vec() * s;
            let top = p01.to_vec() * (1.0 - s) + p11.to_vec() * s;
            let bilinear = Point3::from_vec(bottom * (1.0 - t) + top * t);
            let deviation = surface.evaluate(u, v).distance(bilinear);
            if !deviation.is_finite() {
                return None;
            }
            max_deviation = max_deviation.max(deviation);
        }
    }
    if max_deviation <= tolerance {
        return None;
    }
    let (udiv, vdiv) = surface.parameter_division(((u0, u1), (v0, v1)), tolerance);
    let divisions = udiv
        .len()
        .max(vdiv.len())
        .saturating_sub(1)
        .clamp(MIN_DENSE_GRID_DIVISIONS, MAX_DENSE_GRID_DIVISIONS);
    Some(divisions)
}

/// Whether a coarse face mesh fails the carrier fidelity or normal check.
pub(super) fn coarse_face_needs_curvature<S: PreMeshableSurface>(
    surface: &S,
    mesh: &PolygonMesh,
    tolerance: f64,
) -> bool {
    if !surface.needs_curvature_adaptive_refinement()
        || !tolerance.is_finite()
        || tolerance <= 0.0
        || !mesh.quad_faces().is_empty()
        || mesh.tri_faces().is_empty()
        || mesh.tri_faces().len() > MAX_COARSE_FACE_TRIANGLES
    {
        return false;
    }
    mesh.tri_faces().iter().any(|triangle| {
        triangle_deviation_exceeds(surface, triangle, mesh, tolerance) == Some(true)
            || !triangle_normal_is_consistent(surface, triangle, mesh)
    })
}

type UvKey = (u64, u64);
type EdgeKey = (UvKey, UvKey);

/// Upper bound on triangles produced for one face by adaptive fidelity
/// refinement.
const MAX_ADAPTIVE_TRIANGLES_PER_FACE: usize = 120_000;

/// Upper bound on adaptive refinement rounds per face.
const MAX_ADAPTIVE_ROUNDS: usize = 16;

fn coordinate_key(x: f64, y: f64) -> UvKey {
    (
        canonical_coord_bits(spade_round(x)),
        canonical_coord_bits(spade_round(y)),
    )
}

fn uv_key(uv: Vector2) -> UvKey {
    coordinate_key(uv.x, uv.y)
}

fn uv_point_key(uv: Point2) -> UvKey {
    coordinate_key(uv.x, uv.y)
}

fn edge_key(a: UvKey, b: UvKey) -> EdgeKey {
    if a <= b { (a, b) } else { (b, a) }
}

fn vertex_edge_key(
    mesh: &PolygonMesh,
    first: StandardVertex,
    second: StandardVertex,
) -> Option<EdgeKey> {
    let uv0 = mesh.uv_coords()[first.uv?];
    let uv1 = mesh.uv_coords()[second.uv?];
    Some(edge_key(uv_key(uv0), uv_key(uv1)))
}

fn create_edge_midpoint<S: PreMeshableSurface>(
    surface: &S,
    mesh: &mut PolygonMesh,
    first: StandardVertex,
    second: StandardVertex,
) -> Option<StandardVertex> {
    let uv0 = mesh.uv_coords()[first.uv?];
    let uv1 = mesh.uv_coords()[second.uv?];
    let uv = (uv0 + uv1) * 0.5;
    let (position, mut normal) = surface.evaluate_with_normal(uv.x, uv.y);
    if ![
        position.x, position.y, position.z, normal.x, normal.y, normal.z,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return None;
    }
    if let (Some(n0), Some(n1)) = (first.nor, second.nor) {
        let reference = mesh.normals()[n0] + mesh.normals()[n1];
        if reference.dot(normal) < 0.0 {
            normal = -normal;
        }
    }
    let position_index = mesh.positions().len();
    mesh.push_position(position);
    let uv_index = mesh.uv_coords().len();
    mesh.push_uv_coord(uv);
    let normal_index = mesh.normals().len();
    mesh.extend_normals([normal]);
    Some(StandardVertex {
        pos: position_index,
        uv: Some(uv_index),
        nor: Some(normal_index),
    })
}

fn triangle_is_valid_child<S: PreMeshableSurface>(
    surface: &S,
    triangle: &[StandardVertex; 3],
    mesh: &PolygonMesh,
) -> bool {
    let p0 = mesh.positions()[triangle[0].pos];
    let p1 = mesh.positions()[triangle[1].pos];
    let p2 = mesh.positions()[triangle[2].pos];
    let geometric = (p1 - p0).cross(p2 - p0);
    let magnitude = geometric.magnitude();
    let longest_edge2 = (p1 - p0)
        .magnitude2()
        .max((p2 - p1).magnitude2())
        .max((p0 - p2).magnitude2());
    if !magnitude.is_finite()
        || !longest_edge2.is_finite()
        || longest_edge2 <= 0.0
        || magnitude <= longest_edge2 * 1.0e-12
    {
        return false;
    }
    let carrier = match (triangle[0].uv, triangle[1].uv, triangle[2].uv) {
        (Some(u0), Some(u1), Some(u2)) => {
            let uv0 = mesh.uv_coords()[u0];
            let uv1 = mesh.uv_coords()[u1];
            let uv2 = mesh.uv_coords()[u2];
            surface.normal((uv0.x + uv1.x + uv2.x) / 3.0, (uv0.y + uv1.y + uv2.y) / 3.0)
        }
        _ => match (triangle[0].nor, triangle[1].nor, triangle[2].nor) {
            (Some(n0), Some(n1), Some(n2)) => {
                mesh.normals()[n0] + mesh.normals()[n1] + mesh.normals()[n2]
            }
            _ => Vector3::zero(),
        },
    };
    let carrier_magnitude = carrier.magnitude();
    carrier_magnitude.is_finite() && carrier_magnitude > TOLERANCE && geometric.dot(carrier) > 0.0
}

/// Conforming local edge-bisection refinement for fidelity on a sampled face.
///
/// Only interior edges are split, so shared trim boundaries stay fixed and
/// watertight. Red-green triangle splits keep adjacent triangles conforming.
/// A round that would create a degenerate or folded child triangle is rolled
/// back and rejected instead of corrupting the face mesh.
#[optimize(speed)]
pub(super) fn refine_face_for_fidelity<S: PreMeshableSurface>(
    surface: &S,
    mesh: &mut PolygonMesh,
    fidelity_tolerance: f64,
    polyboundary: &PolyBoundary,
) -> bool {
    if !surface.needs_curvature_adaptive_refinement()
        || !fidelity_tolerance.is_finite()
        || fidelity_tolerance <= 0.0
        || !mesh.quad_faces().is_empty()
        || mesh.tri_faces().is_empty()
    {
        return false;
    }
    let boundary_edges: HashSet<EdgeKey> = polyboundary
        .loops
        .iter()
        .flat_map(|curve| {
            let count = curve.len();
            (0..count).map(move |index| {
                edge_key(
                    uv_point_key(curve[index].uv),
                    uv_point_key(curve[(index + 1) % count].uv),
                )
            })
        })
        .collect();
    let mut triangles = mesh.tri_faces().clone();
    let mut refined_any = false;
    for _ in 0..MAX_ADAPTIVE_ROUNDS {
        if triangles.len() >= MAX_ADAPTIVE_TRIANGLES_PER_FACE {
            break;
        }
        let mut marked_edges = HashMap::<EdgeKey, (StandardVertex, StandardVertex)>::default();
        let mut any_violation = false;
        for triangle in &triangles {
            if !triangle_needs_refinement(surface, triangle, mesh, fidelity_tolerance) {
                continue;
            }
            any_violation = true;
            for (first_index, second_index) in [(0, 1), (1, 2), (2, 0)] {
                let first = triangle[first_index];
                let second = triangle[second_index];
                let Some(key) = vertex_edge_key(mesh, first, second) else {
                    continue;
                };
                if boundary_edges.contains(&key) {
                    continue;
                }
                marked_edges.entry(key).or_insert((first, second));
            }
        }
        if !any_violation {
            break;
        }
        let mut sorted_keys: Vec<_> = marked_edges.keys().copied().collect();
        sorted_keys.sort_unstable();
        let (positions_before, uv_before, normals_before) = (
            mesh.positions().len(),
            mesh.uv_coords().len(),
            mesh.normals().len(),
        );
        let mut midpoints = HashMap::<EdgeKey, StandardVertex>::default();
        for key in sorted_keys {
            let Some(&(first, second)) = marked_edges.get(&key) else {
                continue;
            };
            if let Some(midpoint) = create_edge_midpoint(surface, mesh, first, second) {
                midpoints.insert(key, midpoint);
            }
        }
        let mut next = Vec::with_capacity(triangles.len() * 2);
        for triangle in &triangles {
            let edge_keys = [
                vertex_edge_key(mesh, triangle[0], triangle[1]),
                vertex_edge_key(mesh, triangle[1], triangle[2]),
                vertex_edge_key(mesh, triangle[2], triangle[0]),
            ];
            let mids = [
                edge_keys[0].and_then(|key| midpoints.get(&key).copied()),
                edge_keys[1].and_then(|key| midpoints.get(&key).copied()),
                edge_keys[2].and_then(|key| midpoints.get(&key).copied()),
            ];
            let marked = [
                edge_keys[0].is_some_and(|key| midpoints.contains_key(&key)),
                edge_keys[1].is_some_and(|key| midpoints.contains_key(&key)),
                edge_keys[2].is_some_and(|key| midpoints.contains_key(&key)),
            ];
            let count = marked.iter().filter(|&&flag| flag).count();
            match count {
                0 => next.push(*triangle),
                1 => {
                    let edge = marked.iter().position(|&flag| flag).unwrap_or(0);
                    let a = triangle[edge];
                    let b = triangle[(edge + 1) % 3];
                    let c = triangle[(edge + 2) % 3];
                    let Some(m) = mids[edge] else {
                        next.push(*triangle);
                        continue;
                    };
                    next.push([a, m, c]);
                    next.push([m, b, c]);
                }
                2 => {
                    let rotation = if marked[0] && marked[1] {
                        0
                    } else if marked[1] && marked[2] {
                        1
                    } else {
                        2
                    };
                    let a = triangle[rotation];
                    let b = triangle[(rotation + 1) % 3];
                    let c = triangle[(rotation + 2) % 3];
                    let (Some(ab), Some(bc)) = (mids[rotation], mids[(rotation + 1) % 3]) else {
                        next.push(*triangle);
                        continue;
                    };
                    next.push([b, bc, ab]);
                    next.push([a, ab, bc]);
                    next.push([a, bc, c]);
                }
                _ => {
                    let (Some(m0), Some(m1), Some(m2)) = (mids[0], mids[1], mids[2]) else {
                        next.push(*triangle);
                        continue;
                    };
                    next.push([triangle[0], m0, m2]);
                    next.push([triangle[1], m1, m0]);
                    next.push([triangle[2], m2, m1]);
                    next.push([m0, m1, m2]);
                }
            }
        }
        let valid = next.len() <= MAX_ADAPTIVE_TRIANGLES_PER_FACE
            && next
                .iter()
                .all(|triangle| triangle_is_valid_child(surface, triangle, mesh));
        if !valid {
            let editor = mesh.debug_editor();
            editor.attributes.positions.truncate(positions_before);
            editor.attributes.uv_coords.truncate(uv_before);
            editor.attributes.normals.truncate(normals_before);
            break;
        }
        triangles = next;
        refined_any = true;
    }
    if refined_any {
        let editor = mesh.debug_editor();
        *editor.faces = Faces::from_tri_and_quad_faces(triangles, Vec::new());
    }
    refined_any
}

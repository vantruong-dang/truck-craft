//! Curvature and fidelity detection for coarse trimmed faces.
//!
//! Pathological NURBS faces whose corner/center normals agree can be
//! misclassified as planar by the coarse fast path and tessellated with only
//! two corner triangles. Such a face has at most four triangles and its chordal
//! deviation from the carrier surface exceeds the requested tolerance. This
//! module detects that condition so the caller can retessellate the face with
//! the full curvature-aware parameter-division path.

use super::*;

/// Only faces with a coarse fan (at most four triangles) are candidates.
/// Larger faces already carry a sampled mesh and are left untouched to preserve
/// the locked representative meshing invariants.
const MAX_COARSE_FACE_TRIANGLES: usize = 4;

/// Barycentric subdivision used to sample chordal deviation inside a triangle.
const DEVIATION_SAMPLES: usize = 4;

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
            let uv = uv0 * wa + uv1 * wb + uv2 * wc;
            let surface_point = surface.evaluate(uv.x, uv.y);
            let linear_point =
                Point3::from_vec(p0.to_vec() * wa + p1.to_vec() * wb + p2.to_vec() * wc);
            let deviation = surface_point.distance(linear_point);
            if !deviation.is_finite() || deviation > tolerance {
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
    if !tolerance.is_finite()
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
        .all(|(u, v)| normal.dot(surface.normal(u, v)) > 1.0 - 1.0e-6)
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
    if !tolerance.is_finite()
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

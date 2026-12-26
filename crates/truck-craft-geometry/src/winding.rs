//! Generalized winding numbers with the Antipodal method.
//!
//! For a point `p` and a triangle 2-chain the winding number is
//!
//! ```text
//! w(p) = chi(x0) + 1/(4 pi) * sum over directed boundary edges (a, b)
//!        of SignedSphericalTriangleArea(A, B, x1)
//! ```
//!
//! where `x0` is an arbitrary unit ray direction, `x1 = -x0`, `A` and `B`
//! are `a` and `b` projected onto the unit sphere around `p`, and `chi(x0)`
//! is the signed number of intersections of the ray `p + t x0`, `t > 0`,
//! with the triangles (positive when the ray and the triangle normal point
//! the same way). This is the mesh form of the Antipodal method from
//! Martens, Trettner and Bessmeltsev, "The Antipodal Method: Fast, Accurate,
//! and Robust 3D Generalized Winding Numbers", ACM TOG 45(4), 2026.
//!
//! The implementation is pure `f64` arithmetic with deterministic
//! `BTreeMap` iteration and fixed ray directions, so it runs unchanged on
//! `wasm32` and never depends on hashing.
//!
//! The winding number is `1` inside a closed, outward oriented shell, `0`
//! outside, `-1` inside an inward oriented one, and fractional near an open
//! boundary. That is what makes it usable on shells that are only closed up
//! to a microscopic gap: the sign and the nearest integer stay meaningful
//! while a plain ray parity test flips.

use crate::prelude::*;
use std::collections::BTreeMap;

/// Deterministic ray directions tried in order.
///
/// A ray that grazes a triangle edge or vertex is ambiguous (both adjacent
/// triangles would see the hit), so the query retries with the next
/// direction. The constants are fixed so results are reproducible.
const RAY_DIRECTIONS: [[f64; 3]; 4] = [
    [0.234_567_891, 0.543_219_876, 0.789_123_456],
    [-0.361_718_283, 0.829_382_091, 0.182_736_455],
    [0.617_283_945, -0.271_828_183, 0.738_291_827],
    [-0.529_381_726, -0.683_928_172, 0.501_928_371],
];

/// Number of extra deterministic directions used when every fixed direction
/// above is ambiguous. They are sampled from a Fibonacci sphere, so the order
/// and the values are identical on every build and target.
const FALLBACK_RAY_COUNT: usize = 16;

/// Number of directions in the deterministic fallback sequence.
const TOTAL_RAY_COUNT: usize = RAY_DIRECTIONS.len() + FALLBACK_RAY_COUNT;

/// Barycentric slack below which a ray hit is treated as ambiguous.
const HIT_SLACK: f64 = 1.0e-7;

/// Relative slack for deciding that a ray runs tangent to a triangle plane.
const TANGENT_SLACK: f64 = 1.0e-10;

/// Angular slack near the antipodal pole (`-ray_direction`), where the
/// spherical-triangle integral loses precision.
const ANTIPODAL_SLACK: f64 = 1.0e-8;

/// Returns the deterministic ray direction for `index`.
fn ray_direction(index: usize) -> Option<[f64; 3]> {
    if let Some(direction) = RAY_DIRECTIONS.get(index) {
        return normalize(*direction);
    }
    let fallback = index.checked_sub(RAY_DIRECTIONS.len())?;
    if fallback >= FALLBACK_RAY_COUNT {
        return None;
    }
    // Fibonacci sphere with a fixed golden angle: evenly spread, deterministic
    // and independent of platform trigonometry beyond libm's stable constants.
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let z = 1.0 - 2.0 * (fallback as f64 + 0.5) / FALLBACK_RAY_COUNT as f64;
    let radial = (1.0 - z * z).max(0.0).sqrt();
    let theta = golden_angle * fallback as f64;
    normalize([radial * theta.cos(), radial * theta.sin(), z])
}

/// Precomputed geometric data for fast ray-triangle intersection tests.
#[derive(Clone, Copy, Debug)]
struct PreparedTriangle {
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    normal: [f64; 3],
    normal_length: f64,
    edge_scale: f64,
    min: [f64; 3],
    max: [f64; 3],
}

/// A triangle 2-chain prepared for winding-number queries.
///
/// Construction extracts the net directed boundary once (`O(triangles)` with
/// `BTreeMap` ordering), so repeated queries pay only the ray test and the
/// boundary integral.
#[derive(Clone, Debug)]
pub struct WindingMesh {
    vertices: Vec<Point3>,
    triangles: Vec<[usize; 3]>,
    prepared: Box<[PreparedTriangle]>,
    has_invalid_index: bool,
    /// Net directed boundary edges with their multiplicity, sorted.
    boundary: Vec<(usize, usize, i64)>,
}

impl WindingMesh {
    /// Prepares `triangles` over `vertices` for winding-number queries.
    ///
    /// A triangle with an out-of-range index makes every query return `NaN`
    /// rather than silently skipping the triangle.
    pub fn new(vertices: &[Point3], triangles: &[[usize; 3]]) -> Self {
        let mut directed = BTreeMap::<(usize, usize), i64>::new();
        let mut prepared = Vec::with_capacity(triangles.len());
        let mut has_invalid_index = false;
        triangles.iter().for_each(|triangle| {
            (0..3).for_each(|index| {
                *directed
                    .entry((triangle[index], triangle[(index + 1) % 3]))
                    .or_default() += 1;
            });
            if let (Some(&pa), Some(&pb), Some(&pc)) = (
                vertices.get(triangle[0]),
                vertices.get(triangle[1]),
                vertices.get(triangle[2]),
            ) {
                let a = point_array(pa);
                let b = point_array(pb);
                let c = point_array(pc);
                let ab = subtract(b, a);
                let ac = subtract(c, a);
                let bc = subtract(c, b);
                let normal = cross(ab, ac);
                let normal_length = dot(normal, normal).sqrt();
                if normal_length.is_finite() && normal_length > 0.0 {
                    let edge_scale = dot(ab, ab)
                        .sqrt()
                        .max(dot(ac, ac).sqrt())
                        .max(dot(bc, bc).sqrt());
                    let min = [
                        a[0].min(b[0]).min(c[0]),
                        a[1].min(b[1]).min(c[1]),
                        a[2].min(b[2]).min(c[2]),
                    ];
                    let max = [
                        a[0].max(b[0]).max(c[0]),
                        a[1].max(b[1]).max(c[1]),
                        a[2].max(b[2]).max(c[2]),
                    ];
                    prepared.push(PreparedTriangle {
                        a,
                        b,
                        c,
                        normal,
                        normal_length,
                        edge_scale,
                        min,
                        max,
                    });
                }
            } else {
                has_invalid_index = true;
            }
        });
        let boundary = directed
            .iter()
            .filter_map(|(&(start, end), &count)| {
                let reverse = directed.get(&(end, start)).copied().unwrap_or(0);
                (count - reverse > 0).then_some((start, end, count - reverse))
            })
            .collect();
        Self {
            vertices: vertices.to_vec(),
            triangles: triangles.to_vec(),
            prepared: prepared.into_boxed_slice(),
            has_invalid_index,
            boundary,
        }
    }

    /// The vertices this mesh was built from.
    pub fn vertices(&self) -> &[Point3] {
        &self.vertices
    }

    /// The triangles this mesh was built from.
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }

    /// Computes the generalized winding number at `point`.
    ///
    /// A deterministic list of fixed directions is tried in order. A direction
    /// is rejected and the next one selected when the ray grazes or runs
    /// tangent to a triangle edge or vertex, when the ray is ill-conditioned
    /// near the antipodal pole, or when a boundary vertex projects through the
    /// query point. This keeps the integer part from jumping by one on meshes
    /// with grazing contacts.
    ///
    /// Returns `NaN` for an empty mesh, a non-finite point, or a point that
    /// stays ambiguous in every direction (for example a point exactly on a
    /// face).
    #[optimize(speed)]
    pub fn winding_number(&self, point: Point3) -> f64 {
        if self.triangles.is_empty()
            || self.has_invalid_index
            || !(point.x.is_finite() && point.y.is_finite() && point.z.is_finite())
        {
            return f64::NAN;
        }
        let origin = [point.x, point.y, point.z];
        (0..TOTAL_RAY_COUNT)
            .find_map(|index| {
                let direction = ray_direction(index)?;
                self.winding_along(origin, direction)
            })
            .unwrap_or(f64::NAN)
    }

    /// Evaluates the antipodal winding number for one ray direction, or
    /// returns `None` when that direction is ambiguous or ill-conditioned.
    #[optimize(speed)]
    fn winding_along(&self, origin: [f64; 3], direction: [f64; 3]) -> Option<f64> {
        let intersections = self.signed_intersections(origin, direction)?;
        let antipode = [-direction[0], -direction[1], -direction[2]];
        let mut area = 0.0;
        for &(start, end, multiplicity) in &self.boundary {
            if multiplicity <= 0 {
                continue;
            }
            let start = point_array(*self.vertices.get(start)?);
            let end = point_array(*self.vertices.get(end)?);
            let from_start = subtract(start, origin);
            let from_end = subtract(end, origin);
            let start_length = dot(from_start, from_start).sqrt();
            let end_length = dot(from_end, from_end).sqrt();
            if !(start_length.is_finite() && end_length.is_finite()) {
                return None;
            }
            // A boundary vertex at the query point has no direction on the
            // unit sphere; near it the normalized vector has no usable
            // precision either.
            let vertex_slack = 1.0e-12 * (start_length.max(end_length) + 1.0);
            if start_length <= vertex_slack || end_length <= vertex_slack {
                return None;
            }
            let a = normalize(from_start)?;
            let b = normalize(from_end)?;
            if dot(a, antipode) >= 1.0 - ANTIPODAL_SLACK
                || dot(b, antipode) >= 1.0 - ANTIPODAL_SLACK
            {
                return None;
            }
            let term = spherical_triangle_area(a, b, antipode);
            if !term.is_finite() || term.abs() > std::f64::consts::PI + 1.0e-9 {
                return None;
            }
            area += multiplicity as f64 * term;
        }
        let winding = intersections as f64 + area / (4.0 * std::f64::consts::PI);
        (winding.is_finite() && winding.abs() < 1.0e6).then_some(winding)
    }

    /// Signed ray-triangle intersection count, or `None` when the direction
    /// is ambiguous: a hit near a triangle edge or vertex, or a tangent ray
    /// running in a triangle's plane.
    #[optimize(speed)]
    fn signed_intersections(&self, origin: [f64; 3], direction: [f64; 3]) -> Option<i64> {
        self.prepared.iter().try_fold(0i64, |sum, tri| {
            let denominator = dot(tri.normal, direction);
            if denominator.abs() <= TANGENT_SLACK * tri.normal_length {
                // Parallel to the triangle plane: skip a clear miss, but
                // reject the direction when the ray starts close enough
                // to the plane that it may run tangent across the face.
                let plane_distance =
                    dot(tri.normal, subtract(tri.a, origin)).abs() / tri.normal_length;
                if plane_distance <= TANGENT_SLACK * tri.edge_scale.max(1.0) {
                    return None;
                }
                return Some(sum);
            }
            let distance = dot(tri.normal, subtract(tri.a, origin)) / denominator;
            if !(distance.is_finite() && distance > 1.0e-9) {
                return Some(sum);
            }
            let hit = [
                origin[0] + direction[0] * distance,
                origin[1] + direction[1] * distance,
                origin[2] + direction[2] * distance,
            ];
            let margin = tri.edge_scale * 1.0e-3 + 1.0e-9;
            if hit[0] < tri.min[0] - margin
                || hit[0] > tri.max[0] + margin
                || hit[1] < tri.min[1] - margin
                || hit[1] > tri.max[1] + margin
                || hit[2] < tri.min[2] - margin
                || hit[2] > tri.max[2] + margin
            {
                return Some(sum);
            }
            let Some(barycentric) = barycentric_coordinates(hit, tri.a, tri.b, tri.c) else {
                return Some(sum);
            };
            let inside = barycentric.iter().all(|weight| *weight > HIT_SLACK);
            if !inside
                && barycentric.iter().all(|weight| *weight >= -HIT_SLACK)
                && barycentric.iter().any(|weight| *weight <= HIT_SLACK)
            {
                return None;
            }
            // Even a hit comfortably inside the triangle must not be so
            // close to an edge that roundoff can move it to the neighbour.
            if inside && barycentric.iter().any(|weight| *weight <= HIT_SLACK * 10.0) {
                return None;
            }
            Some(if inside {
                sum + if denominator > 0.0 { 1 } else { -1 }
            } else {
                sum
            })
        })
    }
}

/// Computes the generalized winding number of a triangle 2-chain at `point`.
///
/// Convenience wrapper around [`WindingMesh`]: use the prepared mesh when
/// querying the same triangles more than once.
pub fn generalized_winding_number(
    vertices: &[Point3],
    triangles: &[[usize; 3]],
    point: Point3,
) -> f64 {
    WindingMesh::new(vertices, triangles).winding_number(point)
}

/// Barycentric coordinates of `point` in triangle `(a, b, c)`.
fn barycentric_coordinates(
    point: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> Option<[f64; 3]> {
    let v0 = subtract(b, a);
    let v1 = subtract(c, a);
    let v2 = subtract(point, a);
    let d00 = dot(v0, v0);
    let d01 = dot(v0, v1);
    let d11 = dot(v1, v1);
    let d20 = dot(v2, v0);
    let d21 = dot(v2, v1);
    let denominator = d00 * d11 - d01 * d01;
    if denominator.abs() <= f64::EPSILON {
        return None;
    }
    let v = (d11 * d20 - d01 * d21) / denominator;
    let w = (d00 * d21 - d01 * d20) / denominator;
    Some([1.0 - v - w, v, w])
}

/// Signed area of the spherical triangle with unit-vector vertices.
///
/// This is the Van Oosterom--Strackee formula used by the Antipodal method.
fn spherical_triangle_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let numerator = dot(a, cross(b, c));
    let denominator = 1.0 + dot(a, b) + dot(a, c) + dot(b, c);
    2.0 * numerator.atan2(denominator)
}

fn point_array(point: Point3) -> [f64; 3] {
    [point.x, point.y, point.z]
}

fn normalize(vector: [f64; 3]) -> Option<[f64; 3]> {
    let length = dot(vector, vector).sqrt();
    (length.is_finite() && length > 0.0)
        .then(|| [vector[0] / length, vector[1] / length, vector[2] / length])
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

#[cfg(test)]
mod tests {
    use super::*;

    fn tetrahedron() -> (Vec<Point3>, Vec<[usize; 3]>) {
        (
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
                Point3::new(0.0, 0.0, 1.0),
            ],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        )
    }

    fn reversed(triangles: &[[usize; 3]]) -> Vec<[usize; 3]> {
        triangles
            .iter()
            .map(|triangle| [triangle[0], triangle[2], triangle[1]])
            .collect()
    }

    fn assert_near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} is not within {tolerance} of {expected}"
        );
    }

    #[test]
    fn closed_tetrahedron_has_unit_winding_inside_and_zero_outside() {
        let (vertices, triangles) = tetrahedron();
        let mesh = WindingMesh::new(&vertices, &triangles);
        assert_near(
            mesh.winding_number(Point3::new(0.25, 0.25, 0.25)),
            1.0,
            1.0e-12,
        );
        assert_near(
            mesh.winding_number(Point3::new(5.0, 5.0, 5.0)),
            0.0,
            1.0e-12,
        );
    }

    #[test]
    fn flipped_tetrahedron_has_negative_unit_winding_inside() {
        let (vertices, triangles) = tetrahedron();
        let mesh = WindingMesh::new(&vertices, &reversed(&triangles));
        assert_near(
            mesh.winding_number(Point3::new(0.25, 0.25, 0.25)),
            -1.0,
            1.0e-12,
        );
    }

    #[test]
    fn open_tetrahedron_keeps_fractional_winding_near_the_hole() {
        let (vertices, mut triangles) = tetrahedron();
        triangles.remove(0);
        let mesh = WindingMesh::new(&vertices, &triangles);
        let winding = mesh.winding_number(Point3::new(0.25, 0.25, 0.25));
        assert!(winding.is_finite(), "open shell winding must stay finite");
        assert!(
            winding > 0.0 && winding < 1.0,
            "open shell winding {winding} must be fractional, not an integer"
        );
    }

    #[test]
    fn nested_shells_add_up() {
        let (vertices, triangles) = tetrahedron();
        let center = Point3::new(0.25, 0.25, 0.25);
        let offset = vertices.len();
        let mut nested_vertices = vertices.clone();
        nested_vertices.extend(vertices.iter().map(|point| {
            Point3::new(
                center.x + 0.5 * (point.x - center.x),
                center.y + 0.5 * (point.y - center.y),
                center.z + 0.5 * (point.z - center.z),
            )
        }));
        let mut nested_triangles = triangles.clone();
        nested_triangles.extend(
            triangles
                .iter()
                .map(|[a, b, c]| [a + offset, b + offset, c + offset]),
        );
        let mesh = WindingMesh::new(&nested_vertices, &nested_triangles);
        assert_near(mesh.winding_number(center), 2.0, 1.0e-12);
    }

    #[test]
    fn empty_mesh_and_non_finite_points_are_nan() {
        let mesh = WindingMesh::new(&[], &[]);
        assert!(mesh.winding_number(Point3::origin()).is_nan());
        let (vertices, triangles) = tetrahedron();
        let mesh = WindingMesh::new(&vertices, &triangles);
        assert!(
            mesh.winding_number(Point3::new(f64::NAN, 0.0, 0.0))
                .is_nan()
        );
    }
}

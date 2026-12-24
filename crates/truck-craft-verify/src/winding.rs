//! 3D generalized winding numbers with the Antipodal method.
//!
//! For a point `p` the winding number is
//!
//! ```text
//! w(p) = chi(x0) + 1/(4 pi) * sum over directed boundary edges (a, b)
//!        of SignedSphericalTriangleArea(A, B, x1)
//! ```
//!
//! where `x0` is an arbitrary unit ray direction, `x1 = -x0`, `A` and `B`
//! are `a` and `b` projected onto the unit sphere around `p`, and
//! `chi(x0)` is the signed number of intersections of the ray `p + t x0`,
//! `t > 0`, with the mesh (positive when the ray and the triangle normal
//! point the same way). This is the mesh form of the Antipodal method from
//! Martens, Trettner and Bessmeltsev, "The Antipodal Method: Fast, Accurate,
//! and Robust 3D Generalized Winding Numbers", ACM TOG 45(4), 2026.
//!
//! The implementation is pure `f64` arithmetic with deterministic
//! `BTreeMap` iteration, so it runs unchanged on `wasm32`.

use crate::TriangleMesh;
use std::collections::BTreeMap;

/// Deterministic ray directions tried in order.
///
/// A ray that grazes a mesh edge or vertex is ambiguous (both adjacent
/// triangles would see the hit), so the query retries with the next
/// direction. The constants are fixed so results are reproducible.
const RAY_DIRECTIONS: [[f64; 3]; 4] = [
    [0.234_567_891, 0.543_219_876, 0.789_123_456],
    [-0.361_718_283, 0.829_382_091, 0.182_736_455],
    [0.617_283_945, -0.271_828_183, 0.738_291_827],
    [-0.529_381_726, -0.683_928_172, 0.501_928_371],
];

/// Barycentric slack below which a ray hit is treated as ambiguous.
const HIT_SLACK: f64 = 1.0e-12;

/// Winding numbers within this distance of an integer are treated as exact.
const INTEGER_TOLERANCE: f64 = 0.05;

/// Report from antipodal winding probes on sampled mesh faces.
#[derive(Clone, Debug, PartialEq)]
pub struct AntipodalWindingReport {
    /// Number of faces that produced two finite probes.
    pub sampled_faces: usize,
    /// Minimum winding number over every probe.
    pub min_winding: f64,
    /// Maximum winding number over every probe.
    pub max_winding: f64,
    /// Maximum distance of a probe winding number to the nearest integer.
    pub max_integer_defect: f64,
    /// Maximum deviation of an across-face jump from the expected `+1`.
    pub max_pair_jump_defect: f64,
    /// Centroid of the face that produced `max_pair_jump_defect`.
    pub worst_pair_centroid: [f64; 3],
    /// Probes with a negative winding number; a flipped shell gives `-1`.
    pub flipped_samples: usize,
    /// Probes whose winding number is far from an integer.
    pub open_samples: usize,
    /// Probes with `|w| > 1`, i.e. self-nested or overlapping shells.
    pub nested_samples: usize,
}

impl AntipodalWindingReport {
    /// Returns whether every probe is an integer winding value bounded by one
    /// shell, with no negative (flipped) or nested sample.
    ///
    /// `max_pair_jump_defect` is deliberately not gated: at pole fans and
    /// coincident seam triangles the tessellated normal can reverse while
    /// every winding sample stays an exact integer in `[0, 1]`. A flipped
    /// shell is caught by a negative winding, an open shell by the integer
    /// defect, and a nested shell by `|w| > 1`.
    pub fn is_consistent(&self, tolerance: f64) -> bool {
        self.sampled_faces > 0
            && tolerance.is_finite()
            && tolerance > 0.0
            && self.max_integer_defect <= tolerance
            && self.flipped_samples == 0
            && self.open_samples == 0
            && self.nested_samples == 0
    }
}

/// Scale-relative chord tolerance for tessellating a part before winding probes.
///
/// A fixed absolute tolerance distorts small parts: `0.01 mm` on a `0.08 mm`
/// detail is a fifth of its size, and the winding probes then read flipped or
/// open faces that the real solid does not have. The tolerance is
/// `diagonal * 1e-3` (the relative strictness `0.01 mm` already has on a 10 mm
/// part), clamped to `[1e-6, 1e-2]`: never coarser than the old fixed limit for
/// large parts, never below a micrometre for tiny ones.
pub fn scale_relative_tolerance(diagonal: f64) -> f64 {
    if !diagonal.is_finite() || diagonal <= 0.0 {
        return 1.0e-2;
    }
    (diagonal * 1.0e-3).clamp(1.0e-6, 1.0e-2)
}

/// Computes the generalized winding number of `mesh` at `point`.
///
/// Returns `NaN` for an empty mesh, a non-finite point, or a ray that stays
/// ambiguous in every fixed direction (for example a point exactly on a face).
/// The cost is `O(triangles)`.
pub fn generalized_winding_number(mesh: &TriangleMesh, point: [f64; 3]) -> f64 {
    let boundary = boundary_edges(mesh);
    winding_at(mesh, &boundary, point)
}

/// Probes both sides of sampled faces along their normals and reports the
/// winding-number consistency of the mesh.
///
/// `max_faces` bounds the work: faces are sampled with a deterministic stride.
/// `delta` is the offset along the face normal; a non-positive or non-finite
/// value falls back to `1e-3` times the bounding-box diagonal.
pub fn antipodal_winding_report(
    mesh: &TriangleMesh,
    delta: f64,
    max_faces: usize,
) -> AntipodalWindingReport {
    let diagonal = mesh.vertices.iter().fold(
        ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        |(min, max), p| {
            (
                std::array::from_fn(|axis| min[axis].min(p[axis])),
                std::array::from_fn(|axis| max[axis].max(p[axis])),
            )
        },
    );
    let span = (0..3)
        .map(|axis| diagonal.1[axis] - diagonal.0[axis])
        .fold(0.0_f64, f64::max);
    let delta = if delta.is_finite() && delta > 0.0 {
        delta
    } else if span.is_finite() && span > 0.0 {
        span * 1.0e-3
    } else {
        1.0e-3
    };
    let boundary = boundary_edges(mesh);
    let face_count = mesh.triangles.len();
    let stride = face_count.div_ceil(max_faces.max(1)).max(1);
    let mut report = AntipodalWindingReport {
        sampled_faces: 0,
        min_winding: f64::INFINITY,
        max_winding: f64::NEG_INFINITY,
        max_integer_defect: 0.0,
        max_pair_jump_defect: 0.0,
        worst_pair_centroid: [0.0; 3],
        flipped_samples: 0,
        open_samples: 0,
        nested_samples: 0,
    };
    (0..face_count).step_by(stride).for_each(|index| {
        let Some((centroid, normal)) = face_frame(mesh, index) else {
            return;
        };
        let back = winding_at(
            mesh,
            &boundary,
            [
                centroid[0] - normal[0] * delta,
                centroid[1] - normal[1] * delta,
                centroid[2] - normal[2] * delta,
            ],
        );
        let front = winding_at(
            mesh,
            &boundary,
            [
                centroid[0] + normal[0] * delta,
                centroid[1] + normal[1] * delta,
                centroid[2] + normal[2] * delta,
            ],
        );
        if !back.is_finite() || !front.is_finite() {
            report.open_samples += 1;
            return;
        }
        report.sampled_faces += 1;
        [back, front].into_iter().for_each(|winding| {
            report.min_winding = report.min_winding.min(winding);
            report.max_winding = report.max_winding.max(winding);
            let defect = (winding - winding.round()).abs();
            report.max_integer_defect = report.max_integer_defect.max(defect);
            if defect > INTEGER_TOLERANCE {
                report.open_samples += 1;
            }
            if winding < -0.5 {
                report.flipped_samples += 1;
            }
            if winding.abs() > 1.0 + INTEGER_TOLERANCE {
                report.nested_samples += 1;
            }
        });
        let jump_defect = (back - front - 1.0).abs();
        if jump_defect > report.max_pair_jump_defect {
            report.max_pair_jump_defect = jump_defect;
            report.worst_pair_centroid = centroid;
        }
    });
    if report.sampled_faces == 0 {
        report.min_winding = f64::NAN;
        report.max_winding = f64::NAN;
    }
    report
}

/// One directed boundary edge with its net multiplicity.
type BoundaryEdge = (usize, usize, i64);

fn mesh_diagonal(mesh: &TriangleMesh) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in &mesh.vertices {
        (0..3).for_each(|axis| {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        });
    }
    let diagonal = (0..3)
        .map(|axis| (max[axis] - min[axis]).powi(2))
        .sum::<f64>()
        .sqrt();
    if diagonal.is_finite() && diagonal > 0.0 {
        diagonal
    } else {
        1.0
    }
}

/// Signed intersection count plus the boundary line integral.
fn winding_at(mesh: &TriangleMesh, boundary: &[BoundaryEdge], point: [f64; 3]) -> f64 {
    if mesh.triangles.is_empty() || !point.iter().all(|coordinate| coordinate.is_finite()) {
        return f64::NAN;
    }
    // Ray-hit distances must be compared against a scale-relative origin
    // tolerance: an absolute cutoff skips the exit/entry hit for points within
    // 1e-9 of the surface and turns an inside point into winding 0 (or makes an
    // outside point see only the far hit and read winding 1).
    let origin_epsilon = mesh_diagonal(mesh) * f64::EPSILON * 256.0;
    RAY_DIRECTIONS
        .iter()
        .find_map(|raw| {
            let direction = normalize(*raw)?;
            let intersections = signed_intersections(mesh, point, direction, origin_epsilon)?;
            let antipode = [-direction[0], -direction[1], -direction[2]];
            let area: f64 = boundary
                .iter()
                .filter(|(_, _, multiplicity)| *multiplicity > 0)
                .filter_map(|(start, end, multiplicity)| {
                    let a = normalize(subtract(*mesh.vertices.get(*start)?, point))?;
                    let b = normalize(subtract(*mesh.vertices.get(*end)?, point))?;
                    Some(*multiplicity as f64 * spherical_triangle_area(a, b, antipode))
                })
                .sum();
            Some(intersections as f64 + area / (4.0 * std::f64::consts::PI))
        })
        .unwrap_or(f64::NAN)
}

/// Net directed boundary of the triangle 2-chain.
///
/// Edges shared by two consistently oriented triangles cancel; the remainder
/// is the boundary that the boundary integral runs over. An inconsistently
/// oriented closed mesh therefore exposes its mismatched edges, which is what
/// lets the winding number stay fractional there.
fn boundary_edges(mesh: &TriangleMesh) -> Vec<BoundaryEdge> {
    let mut directed = BTreeMap::<(usize, usize), i64>::new();
    mesh.triangles.iter().for_each(|triangle| {
        (0..3).for_each(|index| {
            *directed
                .entry((triangle[index], triangle[(index + 1) % 3]))
                .or_default() += 1;
        });
    });
    directed
        .iter()
        .filter_map(|(&(start, end), &count)| {
            let reverse = directed.get(&(end, start)).copied().unwrap_or(0);
            (count - reverse > 0).then_some((start, end, count - reverse))
        })
        .collect()
}

/// Signed ray-mesh intersection count, or `None` when a hit is ambiguous.
fn signed_intersections(
    mesh: &TriangleMesh,
    origin: [f64; 3],
    direction: [f64; 3],
    origin_epsilon: f64,
) -> Option<i64> {
    mesh.triangles
        .iter()
        .try_fold(0i64, |sum, triangle| {
            let a = *mesh.vertices.get(triangle[0])?;
            let b = *mesh.vertices.get(triangle[1])?;
            let c = *mesh.vertices.get(triangle[2])?;
            let normal = cross(subtract(b, a), subtract(c, a));
            let denominator = dot(normal, direction);
            // Scale-relative parallel test: the triangle normal shrinks with
            // the square of the triangle size, so an absolute epsilon would
            // treat every triangle of a micrometre-scale part as parallel.
            if denominator.abs() <= dot(normal, normal).sqrt() * f64::EPSILON {
                return Some(sum);
            }
            let distance = dot(normal, subtract(a, origin)) / denominator;
            if !distance.is_finite() || distance <= origin_epsilon {
                return Some(sum);
            }
            let hit = [
                origin[0] + direction[0] * distance,
                origin[1] + direction[1] * distance,
                origin[2] + direction[2] * distance,
            ];
            let barycentric = barycentric_coordinates(hit, a, b, c)?;
            let inside = barycentric.iter().all(|weight| *weight > HIT_SLACK);
            let on_boundary = barycentric.iter().all(|weight| *weight > -HIT_SLACK)
                && barycentric.iter().any(|weight| *weight <= HIT_SLACK);
            if on_boundary {
                return None;
            }
            Some(if inside {
                sum + if denominator > 0.0 { 1 } else { -1 }
            } else {
                sum
            })
        })
        .map(Some)?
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
    // The Gram determinant scales with the fourth power of the triangle size;
    // compare it with the product of the squared edge lengths (sin^2 of the
    // corner angle) so tiny but well-shaped triangles are not called
    // degenerate.
    if denominator.abs() <= d00 * d11 * f64::EPSILON {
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

fn face_frame(mesh: &TriangleMesh, index: usize) -> Option<([f64; 3], [f64; 3])> {
    let triangle = *mesh.triangles.get(index)?;
    let a = *mesh.vertices.get(triangle[0])?;
    let b = *mesh.vertices.get(triangle[1])?;
    let c = *mesh.vertices.get(triangle[2])?;
    let normal = normalize(cross(subtract(b, a), subtract(c, a)))?;
    Some((
        [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ],
        normal,
    ))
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

    fn tetrahedron() -> TriangleMesh {
        TriangleMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        }
    }

    fn reversed(mesh: &TriangleMesh) -> TriangleMesh {
        TriangleMesh {
            vertices: mesh.vertices.clone(),
            triangles: mesh
                .triangles
                .iter()
                .map(|triangle| [triangle[0], triangle[2], triangle[1]])
                .collect(),
        }
    }

    fn nested(inner_scale: f64) -> TriangleMesh {
        let outer = tetrahedron();
        let center = [0.25, 0.25, 0.25];
        let offset = outer.vertices.len();
        let mut mesh = outer.clone();
        mesh.vertices.extend(outer.vertices.iter().map(|point| {
            std::array::from_fn(|axis| center[axis] + inner_scale * (point[axis] - center[axis]))
        }));
        mesh.triangles.extend(
            outer
                .triangles
                .iter()
                .map(|[a, b, c]| [a + offset, b + offset, c + offset]),
        );
        mesh
    }

    fn assert_near(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} is not within {tolerance} of {expected}"
        );
    }

    #[test]
    fn scale_relative_tolerance_refines_small_parts_only() {
        // A 0.113 mm detail: 1e-3 of its extent instead of a 12% absolute chord.
        let small = scale_relative_tolerance(0.113);
        assert!((small - 1.13e-4).abs() < 1.0e-7, "{small}");
        // Large parts keep the old strict 0.01 mm cap.
        assert_eq!(scale_relative_tolerance(100.0), 1.0e-2);
        // Tiny or invalid extents fall back to the micrometre floor.
        assert_eq!(scale_relative_tolerance(1.0e-9), 1.0e-6);
        assert_eq!(scale_relative_tolerance(f64::NAN), 1.0e-2);
    }

    #[test]
    fn winding_stays_integral_across_ten_orders_of_scale() {
        let base = tetrahedron();
        let mut scale = 1.0e-5;
        while scale <= 1.0e5 {
            let mesh = TriangleMesh {
                vertices: base
                    .vertices
                    .iter()
                    .map(|point| point.map(|coordinate| coordinate * scale))
                    .collect(),
                triangles: base.triangles.clone(),
            };
            let inside = [0.25 * scale, 0.25 * scale, 0.25 * scale];
            let outside = [5.0 * scale, 5.0 * scale, 5.0 * scale];
            let inside_winding = generalized_winding_number(&mesh, inside);
            let outside_winding = generalized_winding_number(&mesh, outside);
            assert!(
                (inside_winding - 1.0).abs() < 0.05,
                "scale {scale:e}: inside winding {inside_winding}"
            );
            assert!(
                outside_winding.abs() < 0.05,
                "scale {scale:e}: outside winding {outside_winding}"
            );
            // A point just off a face, an edge and a vertex, plus the
            // antipode of the interior point: finite and never outside the
            // [0, 1] range of one shell (an integer sign flip would show).
            let face_probe = [scale / 3.0, scale / 3.0, scale / 3.0 + 1.0e-3 * scale];
            let edge_probe = [0.5 * scale, 0.5 * scale, 1.0e-3 * scale];
            let vertex_probe = [scale * 1.001, 1.0e-3 * scale, 1.0e-3 * scale];
            let antipode = [-inside[0], -inside[1], -inside[2]];
            for probe in [face_probe, edge_probe, vertex_probe, antipode] {
                let winding = generalized_winding_number(&mesh, probe);
                assert!(
                    winding.is_finite(),
                    "scale {scale:e}: probe {probe:?} is not finite"
                );
                assert!(
                    (-0.05..=1.05).contains(&winding),
                    "scale {scale:e}: probe {probe:?} flipped to {winding}"
                );
            }
            // Crossing the face must not reverse the winding order.
            let inward = generalized_winding_number(
                &mesh,
                [scale / 3.0, scale / 3.0, scale / 3.0 - 1.0e-3 * scale],
            );
            let outward = generalized_winding_number(&mesh, face_probe);
            assert!(
                inward + 0.05 >= outward,
                "scale {scale:e}: winding reverses across a face ({inward} < {outward})"
            );
            scale *= 10.0;
        }
    }

    #[test]
    fn valid_tetrahedron_has_unit_winding_inside_and_zero_outside() {
        let mesh = tetrahedron();
        assert_near(
            generalized_winding_number(&mesh, [0.25, 0.25, 0.25]),
            1.0,
            1.0e-12,
        );
        assert_near(
            generalized_winding_number(&mesh, [5.0, 5.0, 5.0]),
            0.0,
            1.0e-12,
        );
        let report = antipodal_winding_report(&mesh, 1.0e-4, 64);
        assert!(report.is_consistent(0.05), "{report:?}");
        assert_eq!(report.flipped_samples, 0);
        assert_eq!(report.open_samples, 0);
        assert_eq!(report.nested_samples, 0);
        assert_near(report.min_winding, 0.0, 1.0e-12);
        assert_near(report.max_winding, 1.0, 1.0e-12);
    }

    #[test]
    fn flipped_shell_reports_negative_winding() {
        let mesh = reversed(&tetrahedron());
        assert_near(
            generalized_winding_number(&mesh, [0.25, 0.25, 0.25]),
            -1.0,
            1.0e-12,
        );
        let report = antipodal_winding_report(&mesh, 1.0e-4, 64);
        assert!(report.flipped_samples > 0, "{report:?}");
        assert!(report.min_winding < -0.5, "{report:?}");
        assert!(!report.is_consistent(0.05));
    }

    #[test]
    fn open_shell_is_flagged_by_non_integer_winding() {
        let mut mesh = tetrahedron();
        mesh.triangles.pop();
        let report = antipodal_winding_report(&mesh, 1.0e-4, 64);
        assert!(report.open_samples > 0, "{report:?}");
        assert!(report.max_integer_defect > 0.05, "{report:?}");
        assert!(!report.is_consistent(0.05));
    }

    #[test]
    fn single_inverted_face_is_flagged() {
        let mut mesh = tetrahedron();
        mesh.triangles[3].swap(1, 2);
        let report = antipodal_winding_report(&mesh, 1.0e-4, 64);
        assert!(report.max_integer_defect > 0.05, "{report:?}");
        assert!(!report.is_consistent(0.05));
    }

    #[test]
    fn nested_shells_exceed_unit_winding() {
        let mesh = nested(0.5);
        assert_near(
            generalized_winding_number(&mesh, [0.25, 0.25, 0.25]),
            2.0,
            1.0e-12,
        );
        let report = antipodal_winding_report(&mesh, 1.0e-4, 64);
        assert!(report.nested_samples > 0, "{report:?}");
        assert!(report.max_winding > 1.5, "{report:?}");
        assert!(!report.is_consistent(0.05));
    }
}

/// Deterministic winding-field purity report for one closed mesh.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct WindingPurityReport {
    /// Face-normal back/front probe pairs evaluated.
    pub face_samples: usize,
    /// Fixed-seed interior/exterior grid probes evaluated.
    pub grid_samples: usize,
    /// Probes whose winding magnitude exceeds 1.5 (double-covered region).
    pub double_cover_samples: usize,
    /// Negative winding or non-positive signed volume samples.
    pub inverted_samples: usize,
    /// Faces whose across-face jump departs from one beyond tolerance.
    pub jump_broken_samples: usize,
    /// Largest across-face jump defect observed.
    pub max_jump_defect: f64,
}

impl WindingPurityReport {
    /// Whether no double cover, inversion or broken jump was observed.
    pub fn passed(&self) -> bool {
        self.double_cover_samples == 0
            && self.inverted_samples == 0
            && self.jump_broken_samples == 0
    }

    /// Stable triage signature at the highest priority, when failing.
    pub fn primary_signature(&self) -> Option<crate::FailureTriage> {
        if self.double_cover_samples > 0 {
            Some(crate::FailureTriage::DoubleCoverOverlap)
        } else if self.inverted_samples > 0 {
            Some(crate::FailureTriage::InvertedShell)
        } else if self.jump_broken_samples > 0 {
            Some(crate::FailureTriage::WindingJumpBroken)
        } else {
            None
        }
    }

    /// All failing signatures in stable priority order.
    pub fn signatures(&self) -> Vec<crate::FailureTriage> {
        let mut signatures = Vec::new();
        if self.double_cover_samples > 0 {
            signatures.push(crate::FailureTriage::DoubleCoverOverlap);
        }
        if self.inverted_samples > 0 {
            signatures.push(crate::FailureTriage::InvertedShell);
        }
        if self.jump_broken_samples > 0 {
            signatures.push(crate::FailureTriage::WindingJumpBroken);
        }
        signatures
    }
}

struct PurityRng {
    state: u64,
}

impl PurityRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// Audits the generalized winding field of a closed mesh.
///
/// Face probes use `centroid +/- epsilon * normal` with epsilon scaled to the
/// face size; fixed-seed SplitMix64 grid points sample interior and exterior
/// of the padded bounding box. Valid probes read winding 0 outside, 1 inside,
/// and a +1 across-face jump. `DOUBLE_COVER_OVERLAP`, `INVERTED_SHELL` and
/// `WINDING_JUMP_BROKEN` are reported separately.
pub fn audit_winding_purity(mesh: &TriangleMesh, seed: u64) -> WindingPurityReport {
    let mut report = WindingPurityReport {
        face_samples: 0,
        grid_samples: 0,
        double_cover_samples: 0,
        inverted_samples: 0,
        jump_broken_samples: 0,
        max_jump_defect: 0.0,
    };
    if mesh.triangles.is_empty() || mesh.vertices.is_empty() {
        return report;
    }
    let signed_volume = crate::measure_triangle_mesh(mesh).map_or(0.0, |m| m.volume);
    if !(signed_volume.is_finite() && signed_volume > 0.0) {
        report.inverted_samples += 1;
    }
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in &mesh.vertices {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    let diagonal =
        ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt();
    let boundary = boundary_edges(mesh);
    let face_count = mesh.triangles.len();
    let stride = face_count.div_ceil(256).max(1);
    (0..face_count).step_by(stride).for_each(|index| {
        let Some((centroid, normal)) = face_frame(mesh, index) else {
            return;
        };
        let triangle = mesh.triangles[index];
        let [a, b, c] = triangle.map(|vertex| mesh.vertices[vertex]);
        let ab = subtract(b, a);
        let ac = subtract(c, a);
        let bc = subtract(c, b);
        let perimeter = dot(ab, ab).sqrt() + dot(bc, bc).sqrt() + dot(ac, ac).sqrt();
        let area2 = {
            let normal = cross(ab, ac);
            dot(normal, normal).sqrt()
        };
        // Use the triangle inradius so a thin face probes a thin neighbourhood
        // instead of sending both probes through the opposite wall.
        let inradius = if perimeter.is_finite() && perimeter > 0.0 && area2.is_finite() {
            area2 / perimeter
        } else {
            0.0
        };
        let epsilon = (inradius * 1.0e-5).max(diagonal * 1.0e-8).max(1.0e-10);
        let inside = winding_at(
            mesh,
            &boundary,
            [
                centroid[0] - normal[0] * epsilon,
                centroid[1] - normal[1] * epsilon,
                centroid[2] - normal[2] * epsilon,
            ],
        );
        let outside = winding_at(
            mesh,
            &boundary,
            [
                centroid[0] + normal[0] * epsilon,
                centroid[1] + normal[1] * epsilon,
                centroid[2] + normal[2] * epsilon,
            ],
        );
        report.face_samples += 1;
        if !inside.is_finite() || !outside.is_finite() {
            report.jump_broken_samples += 1;
            report.max_jump_defect = f64::INFINITY;
            return;
        }
        let double_cover = inside.abs() > 1.5 || outside.abs() > 1.5;
        let inverted = inside < -0.5 || outside < -0.5;
        if double_cover {
            report.double_cover_samples += 1;
        } else if inverted {
            report.inverted_samples += 1;
        }
        let defect = (inside - outside - 1.0).abs();
        report.max_jump_defect = report.max_jump_defect.max(defect);
        if !double_cover && !inverted && defect > 0.05 {
            report.jump_broken_samples += 1;
        }
    });
    let center = [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ];
    let half = [
        (max[0] - min[0]) * 0.5,
        (max[1] - min[1]) * 0.5,
        (max[2] - min[2]) * 0.5,
    ];
    let padding = diagonal.max(1.0) * 0.25;
    let mut rng = PurityRng::new(seed);
    for sample in 0..16 {
        let point = if sample % 2 == 0 {
            [
                center[0] + (2.0 * rng.unit() - 1.0) * half[0] * 0.6,
                center[1] + (2.0 * rng.unit() - 1.0) * half[1] * 0.6,
                center[2] + (2.0 * rng.unit() - 1.0) * half[2] * 0.6,
            ]
        } else {
            let mut point = [
                min[0] + rng.unit() * (max[0] - min[0]),
                min[1] + rng.unit() * (max[1] - min[1]),
                min[2] + rng.unit() * (max[2] - min[2]),
            ];
            let axis = (rng.next_u64() % 3) as usize;
            let offset = padding * (0.25 + 0.75 * rng.unit());
            point[axis] = if rng.next_u64() & 1 == 0 {
                max[axis] + offset
            } else {
                min[axis] - offset
            };
            point
        };
        let winding = winding_at(mesh, &boundary, point);
        report.grid_samples += 1;
        if !winding.is_finite() {
            report.jump_broken_samples += 1;
            continue;
        }
        let double_cover = winding.abs() > 1.5;
        let inverted = winding < -0.5;
        if double_cover {
            report.double_cover_samples += 1;
        } else if inverted {
            report.inverted_samples += 1;
        } else if (winding - winding.round()).abs() > 0.05 {
            report.jump_broken_samples += 1;
        }
    }
    report
}

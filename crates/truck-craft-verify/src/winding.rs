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
use crate::exact_predicates::{
    det2_along_direction, det2_sos_along_direction, orient2d, orient2d_sos_edge, orient3d,
    orient3d_sos_tie_break, welded_vertex_key,
};
use std::collections::{BTreeMap, BTreeSet};

/// Primary antipodal ray direction used by the exact ray winding.
const RAY_DIRECTION: [f64; 3] = [0.0, 0.0, 1.0];

/// Deterministic directions tried when the primary ray is collinear with an
/// open-mesh boundary vertex. Every candidate has positive z component so the
/// projected 2D orientation shares the sign of the 3D determinant.
const RAY_DIRECTIONS: [[f64; 3]; 5] = [
    RAY_DIRECTION,
    [1.0, 2.0, 3.0],
    [2.0, 1.0, 5.0],
    [1.0, 3.0, 7.0],
    [3.0, 2.0, 11.0],
];

/// Winding numbers within this distance of an integer are treated as exact.
const INTEGER_TOLERANCE: f64 = 0.05;

/// Decomposition of an antipodal generalized winding number into its exact
/// integer ray-winding component and its boundary solid-angle residual.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AntipodalWindingComponents {
    /// Exact signed intersection count of the fixed axis-aligned ray.
    pub exact_ray_winding: i32,
    /// Boundary integral divided by `4 * pi`; zero for a closed oriented
    /// 2-chain and nonzero for open or inconsistently oriented boundaries.
    pub boundary_solid_angle_residual: f64,
}

impl AntipodalWindingComponents {
    /// Recombines the two components into the generalized winding number.
    pub fn winding(self) -> f64 {
        f64::from(self.exact_ray_winding) + self.boundary_solid_angle_residual
    }
}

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
    /// Largest `|exact_ray_winding|` observed across the sampled probes.
    pub exact_ray_winding: i32,
    /// Largest `|boundary_solid_angle_residual|` observed across probes.
    pub boundary_solid_angle_residual: f64,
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

// INVARIANT (WHY): The Antipodal winding number must split into an exact
// integer ray winding and a boundary solid-angle residual so a grazing ray
// cannot be silently mistaken for an open shell. Guarded by
// `mutation_20_exact_gwn_boundary_ray_degeneracy_is_caught`.
/// Decomposes the generalized winding number at `point` into exact
/// components.
///
/// Returns an invalid components value with a `NaN` residual for an empty
/// mesh, a non-finite query point, invalid triangle indices, or a boundary
/// edge whose normalized direction vanishes.
pub fn winding_components(mesh: &TriangleMesh, point: [f64; 3]) -> AntipodalWindingComponents {
    Prepared::new(mesh)
        .components(point)
        .unwrap_or(AntipodalWindingComponents {
            exact_ray_winding: 0,
            boundary_solid_angle_residual: f64::NAN,
        })
}

/// Alias for [`winding_components`].
pub fn antipodal_winding_components(
    mesh: &TriangleMesh,
    point: [f64; 3],
) -> AntipodalWindingComponents {
    winding_components(mesh, point)
}

// INVARIANT (WHY): The exact ray winding must use the fixed symbolic
// perturbation and canonical welded keys so every valid triangle set has a
// deterministic integer winding. Guarded by
// `mutation_20_exact_gwn_boundary_ray_degeneracy_is_caught`.
/// Returns the exact integer signed ray winding of `mesh` at `point`.
///
/// Returns `0` when the mesh is empty or invalid; use [`winding_components`]
/// to distinguish an invalid query from a zero winding.
pub fn exact_ray_winding(mesh: &TriangleMesh, point: [f64; 3]) -> i32 {
    Prepared::new(mesh)
        .components(point)
        .map_or(0, |components| components.exact_ray_winding)
}

// INVARIANT (WHY): The boundary solid-angle residual must use the same
// `eps1`/`eps2` symbolic edge signs as the exact ray winding so both
// discontinuities cancel at a grazing boundary. Guarded by
// `mutation_20_exact_gwn_boundary_ray_degeneracy_is_caught`.
/// Returns the boundary solid-angle residual (in units of full turns,
/// `area / (4 pi)`) of `mesh` at `point`.
pub fn boundary_solid_angle_residual(mesh: &TriangleMesh, point: [f64; 3]) -> f64 {
    Prepared::new(mesh)
        .components(point)
        .map_or(f64::NAN, |components| {
            components.boundary_solid_angle_residual
        })
}

/// Computes the generalized winding number of `mesh` at `point`.
///
/// Returns `NaN` for an empty mesh, a non-finite point, or invalid triangle
/// geometry. Grazing rays and points on faces are resolved by symbolic
/// perturbation with exact predicates. The cost is `O(triangles)`.
// INVARIANT (WHY): The total winding must be the exact integer ray winding
// plus the symbolic boundary residual so degeneracies never return `NaN`.
// Guarded by mutation_20_exact_gwn_boundary_ray_degeneracy_is_caught.
pub fn generalized_winding_number(mesh: &TriangleMesh, point: [f64; 3]) -> f64 {
    winding_components(mesh, point).winding()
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
    let prepared = Prepared::new(mesh);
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
        exact_ray_winding: 0,
        boundary_solid_angle_residual: 0.0,
    };
    (0..face_count).step_by(stride).for_each(|index| {
        let Some((centroid, normal)) = face_frame(mesh, index) else {
            return;
        };
        let Some(back_components) = prepared.components([
            centroid[0] - normal[0] * delta,
            centroid[1] - normal[1] * delta,
            centroid[2] - normal[2] * delta,
        ]) else {
            report.open_samples += 1;
            return;
        };
        let Some(front_components) = prepared.components([
            centroid[0] + normal[0] * delta,
            centroid[1] + normal[1] * delta,
            centroid[2] + normal[2] * delta,
        ]) else {
            report.open_samples += 1;
            return;
        };
        let back = back_components.winding();
        let front = front_components.winding();
        if !back.is_finite() || !front.is_finite() {
            report.open_samples += 1;
            return;
        }
        report.sampled_faces += 1;
        [back_components, front_components]
            .into_iter()
            .for_each(|components| {
                report.exact_ray_winding = report
                    .exact_ray_winding
                    .max(components.exact_ray_winding.saturating_abs());
                if components.boundary_solid_angle_residual.is_finite() {
                    report.boundary_solid_angle_residual = report
                        .boundary_solid_angle_residual
                        .max(components.boundary_solid_angle_residual.abs());
                }
            });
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

/// Validated mesh index with cached projected signs and bounding boxes.
struct Prepared<'a> {
    mesh: &'a TriangleMesh,
    valid: bool,
    boundary: Vec<BoundaryEdge>,
    primary_normals: Vec<i8>,
    primary_bboxes: Vec<[f64; 4]>,
}

impl<'a> Prepared<'a> {
    fn new(mesh: &'a TriangleMesh) -> Self {
        let valid = !mesh.triangles.is_empty()
            && !mesh.vertices.is_empty()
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
        if !valid {
            return Self {
                mesh,
                valid,
                boundary: Vec::new(),
                primary_normals: Vec::new(),
                primary_bboxes: Vec::new(),
            };
        }
        let boundary = boundary_edges(mesh);
        let (primary_normals, primary_bboxes) = mesh
            .triangles
            .iter()
            .map(|triangle| {
                let a = mesh.vertices[triangle[0]];
                let b = mesh.vertices[triangle[1]];
                let c = mesh.vertices[triangle[2]];
                let normal = orient2d([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]);
                let bbox = [
                    a[0].min(b[0]).min(c[0]),
                    a[0].max(b[0]).max(c[0]),
                    a[1].min(b[1]).min(c[1]),
                    a[1].max(b[1]).max(c[1]),
                ];
                (normal, bbox)
            })
            .unzip();
        Self {
            mesh,
            valid,
            boundary,
            primary_normals,
            primary_bboxes,
        }
    }

    fn direction_for(&self, point: [f64; 3]) -> [f64; 3] {
        if self.boundary.is_empty() {
            RAY_DIRECTION
        } else {
            RAY_DIRECTIONS
                .iter()
                .copied()
                .find(|&direction| direction_is_safe(self.mesh, &self.boundary, point, direction))
                .unwrap_or(RAY_DIRECTIONS[RAY_DIRECTIONS.len() - 1])
        }
    }

    fn components(&self, point: [f64; 3]) -> Option<AntipodalWindingComponents> {
        if !self.valid || !point.iter().all(|coordinate| coordinate.is_finite()) {
            return None;
        }
        let direction = self.direction_for(point);
        let exact_ray_winding = if direction == RAY_DIRECTION {
            self.primary_ray_winding(point)
        } else {
            exact_ray_winding_direction(self.mesh, point, direction)
        };
        let boundary_solid_angle_residual =
            boundary_residual_direction(self.mesh, &self.boundary, point, direction)?;
        Some(AntipodalWindingComponents {
            exact_ray_winding,
            boundary_solid_angle_residual,
        })
    }

    fn winding(&self, point: [f64; 3]) -> f64 {
        self.components(point)
            .map_or(f64::NAN, AntipodalWindingComponents::winding)
    }

    fn primary_ray_winding(&self, point: [f64; 3]) -> i32 {
        let q2 = [point[0], point[1]];
        let total = self
            .mesh
            .triangles
            .iter()
            .enumerate()
            .filter_map(|(index, triangle)| {
                let normal_z = self.primary_normals[index];
                if normal_z == 0 {
                    return None;
                }
                let bbox = self.primary_bboxes[index];
                if q2[0] < bbox[0] || q2[0] > bbox[1] || q2[1] < bbox[2] || q2[1] > bbox[3] {
                    return None;
                }
                let a = self.mesh.vertices[triangle[0]];
                let b = self.mesh.vertices[triangle[1]];
                let c = self.mesh.vertices[triangle[2]];
                primary_triangle_contribution(a, b, c, point, normal_z)
            })
            .map(i64::from)
            .sum::<i64>();
        total.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }
}

fn direction_is_safe(
    mesh: &TriangleMesh,
    boundary: &[BoundaryEdge],
    point: [f64; 3],
    direction: [f64; 3],
) -> bool {
    boundary.iter().all(|&(start, end, _)| {
        let (Some(&p0), Some(&p1)) = (mesh.vertices.get(start), mesh.vertices.get(end)) else {
            return false;
        };
        det2_along_direction(p0, p1, point, direction) != 0
    })
}

/// Exact signed ray winding with the fixed upward ray and symbolic query
/// perturbation `q_eps = (x + eps1, y + eps2, z + eps3)`.
fn exact_ray_winding_direction(mesh: &TriangleMesh, point: [f64; 3], direction: [f64; 3]) -> i32 {
    let total = mesh
        .triangles
        .iter()
        .filter_map(|triangle| {
            let a = *mesh.vertices.get(triangle[0])?;
            let b = *mesh.vertices.get(triangle[1])?;
            let c = *mesh.vertices.get(triangle[2])?;
            let normal = det2_along_direction(a, b, c, direction);
            if normal == 0 {
                return None;
            }
            let e0 = det2_sos_along_direction(a, b, point, direction);
            let e1 = det2_sos_along_direction(b, c, point, direction);
            let e2 = det2_sos_along_direction(c, a, point, direction);
            if e0 != normal || e1 != normal || e2 != normal {
                return None;
            }
            let side = side_sign(a, b, c, point);
            (side == normal).then_some(i64::from(normal))
        })
        .sum::<i64>();
    total.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

fn primary_triangle_contribution(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    point: [f64; 3],
    normal_z: i8,
) -> Option<i8> {
    let a2 = [a[0], a[1]];
    let b2 = [b[0], b[1]];
    let c2 = [c[0], c[1]];
    let q2 = [point[0], point[1]];
    let e0 = orient2d_sos_edge(a2, b2, q2);
    let e1 = orient2d_sos_edge(b2, c2, q2);
    let e2 = orient2d_sos_edge(c2, a2, q2);
    if e0 != normal_z || e1 != normal_z || e2 != normal_z {
        return None;
    }
    let side = side_sign(a, b, c, point);
    (side == normal_z).then_some(normal_z)
}

fn side_sign(a: [f64; 3], b: [f64; 3], c: [f64; 3], point: [f64; 3]) -> i8 {
    let real = orient3d(a, b, c, point);
    if real != 0 {
        real
    } else {
        orient3d_sos_tie_break(a, b, c)
    }
}

/// Net directed boundary of the triangle 2-chain using canonical globally
/// welded vertex keys so duplicate seam vertices share one perturbation.
fn boundary_edges(mesh: &TriangleMesh) -> Vec<BoundaryEdge> {
    let mut canonical_indices = BTreeMap::new();
    let mut vertices = BTreeMap::new();
    mesh.vertices.iter().enumerate().for_each(|(index, point)| {
        let key = welded_vertex_key(*point);
        let representative = *canonical_indices.entry(key).or_insert(index);
        vertices.insert(index, representative);
    });
    let canonical = |index: usize| -> usize { vertices.get(&index).copied().unwrap_or(index) };
    let mut directed = BTreeMap::<(usize, usize), i64>::new();
    mesh.triangles.iter().for_each(|triangle| {
        let indices = [
            canonical(triangle[0]),
            canonical(triangle[1]),
            canonical(triangle[2]),
        ];
        (0..3).for_each(|index| {
            *directed
                .entry((indices[index], indices[(index + 1) % 3]))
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

/// Counts shared edges whose incident faces are not oppositely oriented.
///
/// Vertices are welded by canonical bit-pattern keys so duplicate seam
/// vertices share the same edge identity. An edge used once is an ordinary
/// boundary edge; an edge used more than once with unbalanced directions is an
/// orientation conflict. Tessellation slivers whose area is at most `1e-4` of
/// the total surface area are ignored, because singular pole fans can emit
/// near-zero-area triangles whose orientation does not change the winding
/// field; a flipped material subface is far above that floor.
fn orientation_conflict_edges(mesh: &TriangleMesh) -> usize {
    let mut canonical_indices = BTreeMap::new();
    mesh.vertices.iter().enumerate().for_each(|(index, point)| {
        let key = welded_vertex_key(*point);
        canonical_indices
            .entry(key)
            .and_modify(|representative: &mut usize| {
                *representative = (*representative).min(index);
            })
            .or_insert(index);
    });
    let canonical = |index: usize| -> usize {
        let Some(point) = mesh.vertices.get(index) else {
            return index;
        };
        canonical_indices
            .get(&welded_vertex_key(*point))
            .copied()
            .unwrap_or(index)
    };
    let triangle_areas: Vec<Option<f64>> = mesh
        .triangles
        .iter()
        .map(|triangle| {
            let [a, b, c] = triangle.map(|index| mesh.vertices.get(index).copied());
            let [Some(a), Some(b), Some(c)] = [a, b, c] else {
                return None;
            };
            let normal = cross(subtract(b, a), subtract(c, a));
            let magnitude = dot(normal, normal).sqrt();
            (magnitude.is_finite() && magnitude > 0.0).then_some(0.5 * magnitude)
        })
        .collect();
    let total_area = triangle_areas.iter().filter_map(|area| *area).sum::<f64>();
    let area_floor = if total_area.is_finite() && total_area > 0.0 {
        total_area * 1.0e-4
    } else {
        return 0;
    };
    let mut directed = BTreeMap::<(usize, usize), usize>::new();
    mesh.triangles
        .iter()
        .zip(triangle_areas.iter())
        .filter(|(_, area)| area.is_some_and(|value| value > area_floor))
        .for_each(|(triangle, _)| {
            let indices = [
                canonical(triangle[0]),
                canonical(triangle[1]),
                canonical(triangle[2]),
            ];
            (0..3).for_each(|index| {
                let start = indices[index];
                let end = indices[(index + 1) % 3];
                if start != end {
                    *directed.entry((start, end)).or_default() += 1;
                }
            });
        });
    let undirected: BTreeSet<(usize, usize)> = directed
        .keys()
        .map(|&(start, end)| (start.min(end), start.max(end)))
        .collect();
    undirected
        .into_iter()
        .filter(|&(start, end)| {
            let forward = directed.get(&(start, end)).copied().unwrap_or(0);
            let reverse = directed.get(&(end, start)).copied().unwrap_or(0);
            forward + reverse > 1 && forward != reverse
        })
        .count()
}

/// Boundary line-integral contribution in units of full turns.
fn boundary_residual_direction(
    mesh: &TriangleMesh,
    boundary: &[BoundaryEdge],
    point: [f64; 3],
    direction: [f64; 3],
) -> Option<f64> {
    if boundary.is_empty() {
        return Some(0.0);
    }
    let direction_length = dot(direction, direction).sqrt();
    if !(direction_length.is_finite() && direction_length > 0.0) {
        return None;
    }
    let antipode = [
        -direction[0] / direction_length,
        -direction[1] / direction_length,
        -direction[2] / direction_length,
    ];
    let mut total = 0.0_f64;
    for &(start, end, multiplicity) in boundary {
        let p0 = *mesh.vertices.get(start)?;
        let p1 = *mesh.vertices.get(end)?;
        let a = normalize(subtract(p0, point))?;
        let b = normalize(subtract(p1, point))?;
        let mut numerator = dot(a, cross(b, antipode));
        let exact_sign = -det2_sos_along_direction(p0, p1, point, direction);
        if exact_sign == 0 {
            numerator = 0.0;
        } else {
            let magnitude = numerator.abs();
            numerator = if magnitude == 0.0 {
                f64::from(exact_sign) * f64::MIN_POSITIVE
            } else if exact_sign > 0 {
                magnitude
            } else {
                -magnitude
            };
        }
        let denominator = 1.0 + dot(a, b) + dot(a, antipode) + dot(b, antipode);
        let area = 2.0 * numerator.atan2(denominator);
        total += multiplicity as f64 * area;
    }
    Some(total / (4.0 * std::f64::consts::PI))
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
    /// Shared edges whose incident faces do not traverse the edge in opposite
    /// directions, counted with canonical welded vertex keys.
    pub orientation_conflict_edges: usize,
}

impl WindingPurityReport {
    /// Whether no double cover, inversion, broken jump or orientation conflict
    /// was observed.
    pub fn passed(&self) -> bool {
        self.double_cover_samples == 0
            && self.inverted_samples == 0
            && self.jump_broken_samples == 0
            && self.orientation_conflict_edges == 0
    }

    /// Stable triage signature at the highest priority, when failing.
    pub fn primary_signature(&self) -> Option<crate::FailureTriage> {
        if self.double_cover_samples > 0 {
            Some(crate::FailureTriage::DoubleCoverOverlap)
        } else if self.inverted_samples > 0 {
            Some(crate::FailureTriage::InvertedShell)
        } else if self.jump_broken_samples > 0 || self.orientation_conflict_edges > 0 {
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
        if self.jump_broken_samples > 0 || self.orientation_conflict_edges > 0 {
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
// INVARIANT (WHY): A single flipped subface can leave local integer winding
// probes unchanged, so shared-edge orientation balance must also be checked.
// Guarded by mutation_13_single_flipped_subface_small_delta.
pub fn audit_winding_purity(mesh: &TriangleMesh, seed: u64) -> WindingPurityReport {
    let mut report = WindingPurityReport {
        face_samples: 0,
        grid_samples: 0,
        double_cover_samples: 0,
        inverted_samples: 0,
        jump_broken_samples: 0,
        max_jump_defect: 0.0,
        orientation_conflict_edges: orientation_conflict_edges(mesh),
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
    let prepared = Prepared::new(mesh);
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
        let inside = prepared.winding([
            centroid[0] - normal[0] * epsilon,
            centroid[1] - normal[1] * epsilon,
            centroid[2] - normal[2] * epsilon,
        ]);
        let outside = prepared.winding([
            centroid[0] + normal[0] * epsilon,
            centroid[1] + normal[1] * epsilon,
            centroid[2] + normal[2] * epsilon,
        ]);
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
        let winding = prepared.winding(point);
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

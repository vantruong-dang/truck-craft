//! Simultaneous three-edge vertex blends (`VertexJunction`).
//!
//! A plain chain fillet processes edges one after another. When three selected
//! edges meet at one convex vertex, the first chain's miter cuts away the
//! third edge before its own strip is built, so this module resolves the
//! whole corner in one surgery instead. The same surgery handles several
//! independent junctions on one shell, including every box edge when all
//! twelve edges are filleted at eight simultaneous corners.
//!
//! Scope: degree-three vertices whose three selected edges are straight and
//! lie on three planar carrier faces forming a convex trihedral corner, with
//! any positive radius per edge. Degree four and curved intersections keep
//! returning [`FilletError::VertexBlendUnsupported`].
//!
//! ## Geometry
//!
//! Write `V` for the vertex, `e_0, e_1, e_2` for the unit edge directions
//! leaving it, and `n_0, n_1, n_2` for the outward unit normals of the three
//! faces `F_i` opposite edge `i`. Each face `F_i` contains the other two edges,
//! so `n_i` is perpendicular to `e_j` for `i != j` and `n_i . e_i < 0`; its
//! absolute determinant must be non-singular. For an orthogonal box corner
//! `n_i = -e_i`, while a 60-degree prism corner has non-orthogonal edge
//! directions and normals.
//!
//! Along edge `i` of radius `r_i`, the rolling-ball cylinder axis is
//! `V + t e_i + q_i`, where the perpendicular offset `q_i` solves
//! `n_j . q_i = n_k . q_i = -r_i` and `e_i . q_i = 0` by a 3x3 linear system.
//! When all three radii agree, the rolling sphere center `O` solves
//! `n_i . (O - V) = -r`; each corner arc lies on that sphere and the three
//! arcs form a spherical triangle. When the radii differ, all strips stop at
//! the common setback station `S = max r_i * (1 + margin)` and rational
//! quadratic setback connectors join the rails on each corner face.
//!
//! Rail `R_{i,a}` is the straight contact line on face `a` between the corner
//! point `P_{i,a}` and either the opposite junction's corner point or the far
//! face trim point `E_{i,a}`. The far face may be oblique to the edge; the end
//! arc is the exact rational quadratic plane-cylinder intersection, and the
//! endpoint rails/neighbor edges are trimmed on that plane.
//!
//! The internal spokes are rational quadratic curves that leave each carrier
//! tangent plane and meet at a common centre normal. The gap between the
//! three corner arcs is closed by three rational Bezier patches: their
//! boundary rows are the exact rational edge curves, and their adjacent
//! control rows are fitted by a truncated-SVD tangent fit so the patch normal
//! stays tangent to the adjacent cylinder, plane, and neighbouring patch all
//! along every boundary. When the radii are equal the spokes are great-circle
//! arcs of the rolling-ball sphere and the patches stay within the rolling-ball
//! triangle.
//!
//! ## Invariants
//!
//! - Every new edge has one canonical [`Edge`] shared by both incident faces
//!   with opposite traversal direction, so the shell stays `Closed`.
//! - All boundary curves are exact rational arcs, conic slices, or lines lying
//!   on their carrier surfaces; no sampled approximations.
//! - Invalid input (non-planar faces, a singular normal matrix, curved edges,
//!   a radius larger than the edge, a setback collision between two junctions,
//!   or non-convex orientation) returns an error before the shell is touched.

pub(crate) mod mixed;
pub(crate) mod valence_n;

use std::collections::BTreeMap;
use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;

use super::error::FilletError;
use super::params::{FilletOptions, FilletProfile};
use super::types::*;

type Result<T> = std::result::Result<T, FilletError>;

const STRAIGHT_TOLERANCE: f64 = 1.0e-6;
const PLANAR_TOLERANCE: f64 = 1.0e-5;
const MERGE_TOLERANCE: f64 = 1.0e-7;
/// Unequal radii stop slightly past the largest radius so every setback
/// segment has non-zero length and the three patches share full edges.
const UNEQUAL_SETBACK_MARGIN: f64 = 1.0e-2;
/// Polynomial degree of the rational corner patches. The interior degrees of
/// freedom of an adjacent control row per boundary give enough room to fit
/// tangent continuity along every arc, setback connector, and internal spoke.
const PATCH_DEGREE: usize = 7;

/// Rational quadratic spoke curve with the normal field shared by both
/// neighbouring patches.
struct SpokeCurve {
    cps: [Vector4; 3],
    start_normal: Vector3,
    end_normal: Vector3,
}

impl SpokeCurve {
    fn point_and_tangent(&self, t: f64) -> Result<(Point3, Vector3)> {
        let w = |i: usize| self.cps[i].w;
        let p = |i: usize| {
            Point3::new(
                self.cps[i].x / self.cps[i].w,
                self.cps[i].y / self.cps[i].w,
                self.cps[i].z / self.cps[i].w,
            )
        };
        let b0 = (1.0 - t) * (1.0 - t);
        let b1 = 2.0 * t * (1.0 - t);
        let b2 = t * t;
        let weight = b0 * w(0) + b1 * w(1) + b2 * w(2);
        if !(weight.is_finite() && weight > TOLERANCE) {
            return Err(failed("spoke curve weight"));
        }
        let position = (p(0).to_vec() * (b0 * w(0))
            + p(1).to_vec() * (b1 * w(1))
            + p(2).to_vec() * (b2 * w(2)))
            / weight;
        // Homogeneous derivative: H'(t) = 2[(1-t)(H1-H0) + t(H2-H1)].
        let d0 = self.cps[1] - self.cps[0];
        let d1 = self.cps[2] - self.cps[1];
        let h_derivative = d0 * (2.0 * (1.0 - t)) + d1 * (2.0 * t);
        let w_derivative = h_derivative.w;
        let derivative = Vector3::new(
            h_derivative.x - position.x * w_derivative,
            h_derivative.y - position.y * w_derivative,
            h_derivative.z - position.z * w_derivative,
        );
        Ok((Point3::new(position.x, position.y, position.z), derivative))
    }

    /// Unit normal perpendicular to the spoke tangent, blending the carrier
    /// normal at the hexagon endpoint into the common centre normal.
    fn normal_at(&self, t: f64) -> Vector3 {
        let (_, tangent) = match self.point_and_tangent(t) {
            Ok(value) => value,
            Err(_) => return self.start_normal,
        };
        let length = tangent.magnitude();
        if !(length.is_finite() && length > TOLERANCE) {
            return self.start_normal;
        }
        let unit_tangent = tangent / length;
        let blend = self.start_normal * (1.0 - t) + self.end_normal * t;
        let blend_length = blend.magnitude();
        if !(blend_length.is_finite() && blend_length > TOLERANCE) {
            return self.start_normal;
        }
        let base = blend / blend_length;
        let projected = base - unit_tangent * base.dot(unit_tangent);
        let projected_length = projected.magnitude();
        if !(projected_length.is_finite() && projected_length > TOLERANCE) {
            return base;
        }
        projected / projected_length
    }
}

fn homogeneous(point: Point3, weight: f64) -> Vector4 {
    Vector4::new(point.x * weight, point.y * weight, point.z * weight, weight)
}

fn dehomogenize(point: Vector4) -> Point3 {
    Point3::new(point.x / point.w, point.y / point.w, point.z / point.w)
}

fn failed(context: &'static str) -> FilletError {
    FilletError::GeometryFailed { context }
}

/// Solves a 3x3 system `rows[i] . x = rhs[i]`.
fn solve_linear3(rows: [Vector3; 3], rhs: [f64; 3]) -> Option<Vector3> {
    let determinant = rows[0].dot(rows[1].cross(rows[2]));
    if !determinant.is_finite() || determinant.abs() <= 1.0e-9 {
        return None;
    }
    let column0 = rows[1].cross(rows[2]);
    let column1 = rows[2].cross(rows[0]);
    let column2 = rows[0].cross(rows[1]);
    let solution = (column0 * rhs[0] + column1 * rhs[1] + column2 * rhs[2]) / determinant;
    (solution.x.is_finite() && solution.y.is_finite() && solution.z.is_finite()).then_some(solution)
}

/// Solves the unique insphere center offset `q` satisfying
/// `n_i . q = -radius` for three linearly independent outward unit normals.
///
/// INVARIANT (WHY): The rolling-ball center for any convex trihedral corner
/// with equal radius is the solution of `M q = (-r, -r, -r)` with rows
/// `n_i^T`, independent of corner angles or coordinate axes. Guarding with
/// `|det(M)| > 1e-6` and inverting through `Matrix3::invert` keeps the solve
/// stable at 1e-15 and reduces exactly to `M^T` for orthogonal boxes. Guarded
/// by `stage3a_hotfix_fillet_corner::analytic_spherical_corner_matrix`.
fn solve_insphere_center_offset(normals: [Vector3; 3], radius: f64) -> Option<Vector3> {
    let determinant = normals[0].dot(normals[1].cross(normals[2]));
    if !determinant.is_finite() || determinant.abs() <= 1.0e-6 {
        return None;
    }
    let matrix = Matrix3::from_cols(normals[0], normals[1], normals[2]).transpose();
    let inverse = matrix.invert()?;
    let solution = inverse * Vector3::new(-radius, -radius, -radius);
    (solution.x.is_finite() && solution.y.is_finite() && solution.z.is_finite()).then_some(solution)
}

fn validate_arc_radials(start: Vector3, end: Vector3) -> Result<()> {
    let dot = start.dot(end).clamp(-1.0, 1.0);
    if !dot.is_finite() || 1.0 + dot <= 1.0e-9 {
        return Err(FilletError::VertexBlendUnsupported);
    }
    Ok(())
}

/// Validated geometric data of one convex three-edge planar corner.
struct JunctionSeed {
    vertex: Vertex,
    directions: [Vector3; 3],
    normals: [Vector3; 3],
    radii: [f64; 3],
    selected_ids: [EdgeId; 3],
    corner_faces: [usize; 3],
    equal_radii: bool,
    stations: [f64; 3],
    arc_centers: [Point3; 3],
    center_point: Point3,
    center_normal: Vector3,
    arc_full_cps: [Vec<Vector4>; 3],
    corner_points: [[Point3; 3]; 3],
    interior_point: Point3,
}

/// Built edges and central faces of one corner blend around a junction.
struct JunctionGeometry {
    seed: JunctionSeed,
    vertices: [[Vertex; 3]; 3],
    connectors: [Option<Edge>; 3],
    arc_edges: [Option<Edge>; 3],
    half_arcs: [[Option<Edge>; 2]; 3],
    patch_faces: Vec<Face>,
}

/// End data for one selected edge terminating at a concave two-edge corner
/// resolved by a quarter horn-torus blend.
struct HornEnd {
    shared_face: usize,
    top_vertex: Vertex,
    pinch_vertex: Vertex,
    meridian_edge: Edge,
}

/// Solves a full-rank dense least-squares system with Householder QR.
fn solve_least_squares(mut columns: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Result<Vec<f64>> {
    let variable_count = columns.len();
    let row_count = rhs.len();
    if variable_count == 0
        || row_count < variable_count
        || columns.iter().any(|column| column.len() != row_count)
    {
        return Err(failed("horn torus least-squares shape"));
    }
    for step in 0..variable_count {
        let norm_squared = columns[step][step..]
            .iter()
            .map(|value| value * value)
            .sum::<f64>();
        let norm = norm_squared.sqrt();
        if !(norm.is_finite() && norm > f64::MIN_POSITIVE) {
            return Err(failed("horn torus least-squares rank"));
        }
        let first = columns[step][step];
        let alpha = if first >= 0.0 { -norm } else { norm };
        let mut reflector = vec![0.0; row_count];
        reflector[step] = first - alpha;
        reflector[(step + 1)..].copy_from_slice(&columns[step][(step + 1)..]);
        let reflector_squared = reflector.iter().map(|value| value * value).sum::<f64>();
        if reflector_squared > 0.0 {
            for column in columns.iter_mut().skip(step + 1) {
                let dot = (step..row_count)
                    .map(|row| reflector[row] * column[row])
                    .sum::<f64>();
                let factor = 2.0 * dot / reflector_squared;
                for row in step..row_count {
                    column[row] -= factor * reflector[row];
                }
            }
            let dot = (step..row_count)
                .map(|row| reflector[row] * rhs[row])
                .sum::<f64>();
            let factor = 2.0 * dot / reflector_squared;
            for row in step..row_count {
                rhs[row] -= factor * reflector[row];
            }
        }
        columns[step][step] = alpha;
        columns[step][(step + 1)..].fill(0.0);
    }
    let mut solution = vec![0.0; variable_count];
    for row in (0..variable_count).rev() {
        let mut value = rhs[row];
        for column in (row + 1)..variable_count {
            value -= columns[column][row] * solution[column];
        }
        let diagonal = columns[row][row];
        if !(diagonal.is_finite() && diagonal.abs() > f64::MIN_POSITIVE) {
            return Err(failed("horn torus least-squares back substitution"));
        }
        solution[row] = value / diagonal;
    }
    Ok(solution)
}

/// Builds a smooth regular rational Bezier carrier for the horn-torus patch
/// with four boundary edges `P->A->M->B->P` and positive weights everywhere.
///
/// The horn torus pinches to a singular point at `P`; a standard revolution
/// parameterization collapses its whole inner parameter edge onto `P`, which
/// leaves an open boundary loop in surface parameter space and breaks trimming
/// tessellation. Splitting the top contact arc at the exact rational direction
/// `3/5 d0 + 4/5 d1` turns the patch into a regular quadrilateral whose
/// boundary rows are the exact edge curves. Interior control points are fitted
/// to exact torus samples at a deterministic grid with fixed positive weights,
/// converging to <1e-7 volume error at degree 8.
///
/// INVARIANT (WHY): Positive corner weights and a non-degenerate parameter
/// edge keep `is_geometric_consistent`, `0/0/0` watertightness, and `SI == 0`
/// while reproducing the analytic horn-torus volume within 1e-6. Guarded by
/// `stage3a_hotfix_fillet_corner::analytic_spherical_corner_matrix`.
fn concave_horn_surface(
    loop_edges: &[Edge],
    pinch_point: Point3,
    axis: Vector3,
    d0: Vector3,
    d1: Vector3,
    radius: f64,
) -> Result<NurbsSurface<Vector4>> {
    const DEGREE: usize = 8;
    const SAMPLES: usize = 18;
    if loop_edges.len() != 4 {
        return Err(failed("horn torus patch loop"));
    }
    let mut boundary: Vec<Vec<Vector4>> = Vec::with_capacity(4);
    for edge in loop_edges {
        let cps = edge_bezier_cps(edge, DEGREE)?;
        if cps.len() != DEGREE + 1 {
            return Err(failed("horn torus boundary degree"));
        }
        boundary.push(cps);
    }
    let mut world_net = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); DEGREE + 1]; DEGREE + 1];
    // Loop edges run P->A->M->B->P. Patch rows run bottom P->A, right A->M,
    // top B->M (reverse of M->B), and left P->B (reverse of B->P).
    let mut local_boundary: Vec<Vec<Vector4>> = Vec::with_capacity(4);
    for cps in &boundary {
        let mut local = Vec::with_capacity(cps.len());
        for cp in cps {
            let rel = Vector3::new(
                cp.x - pinch_point.x * cp.w,
                cp.y - pinch_point.y * cp.w,
                cp.z - pinch_point.z * cp.w,
            );
            local.push(Vector4::new(
                rel.dot(d0) / radius,
                rel.dot(d1) / radius,
                rel.dot(axis) / radius,
                cp.w,
            ));
        }
        local_boundary.push(local);
    }
    for i in 0..=DEGREE {
        world_net[i][0] = boundary[0][i];
        world_net[i][DEGREE] = boundary[2][DEGREE - i];
        world_net[0][i] = boundary[3][DEGREE - i];
        world_net[DEGREE][i] = boundary[1][i];
    }
    let mut net = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); DEGREE + 1]; DEGREE + 1];
    for i in 0..=DEGREE {
        net[i][0] = local_boundary[0][i];
        net[i][DEGREE] = local_boundary[2][DEGREE - i];
        net[0][i] = local_boundary[3][DEGREE - i];
        net[DEGREE][i] = local_boundary[1][i];
    }
    let corner_scale = radius.max(1.0);
    for (i, j) in [(0, 0), (DEGREE, 0), (DEGREE, DEGREE), (0, DEGREE)] {
        let cp = world_net[i][j];
        if !(cp.w.is_finite()
            && cp.w > TOLERANCE
            && cp.x.is_finite()
            && cp.y.is_finite()
            && cp.z.is_finite())
        {
            return Err(failed("horn torus boundary corner"));
        }
    }
    let corner_close = |lhs: Vector4, rhs: Vector4| -> bool {
        !(lhs.w < TOLERANCE || rhs.w < TOLERANCE)
            && (dehomogenize(lhs) - dehomogenize(rhs)).magnitude() <= 1.0e-6 * corner_scale
    };
    if !corner_close(boundary[0][0], boundary[3][DEGREE])
        || !corner_close(boundary[1][0], boundary[0][DEGREE])
        || !corner_close(boundary[2][0], boundary[1][DEGREE])
        || !corner_close(boundary[3][0], boundary[2][DEGREE])
    {
        return Err(failed("horn torus boundary corners"));
    }
    // Exact stereographic azimuth map matching the standard rational arc
    // parameterizations of both split top-arc halves.
    let m_dir = (d0 * 3.0 + d1 * 4.0) / 5.0;
    let m = m_dir.normalize();
    let q_rt = m.dot(d1) / (1.0 + m.dot(d0));
    let w_rt = ((1.0 + d0.dot(m)) * 0.5).sqrt();
    let k_r = w_rt * q_rt;
    let q_t = m.dot(d0) / (1.0 + m.dot(d1));
    let w_t = ((1.0 + d1.dot(m)) * 0.5).sqrt();
    let k_t = w_t * q_t;
    let l_t = -(1.0 - w_t);
    let a_coeff = l_t - k_t;
    let b_coeff = l_t + k_t;
    let denom_u = (1.0 + a_coeff) / k_r;
    let denom_uv = b_coeff - denom_u;
    let we = std::f64::consts::FRAC_1_SQRT_2;
    let interior: Vec<(usize, usize)> = (1..DEGREE)
        .flat_map(|i| (1..DEGREE).map(move |j| (i, j)))
        .collect();
    let variable_count = interior.len();
    let row_count = SAMPLES * SAMPLES;
    let mut columns = vec![vec![0.0_f64; row_count]; variable_count];
    let mut rhs_x = vec![0.0_f64; row_count];
    let mut rhs_y = vec![0.0_f64; row_count];
    let mut rhs_z = vec![0.0_f64; row_count];
    let mut basis_u = vec![vec![0.0_f64; DEGREE + 1]; SAMPLES];
    let mut basis_v = vec![vec![0.0_f64; DEGREE + 1]; SAMPLES];
    for sample in 0..SAMPLES {
        let t = (sample as f64 + 0.5) / SAMPLES as f64;
        basis_u[sample] = bernstein_basis(DEGREE, t);
        basis_v[sample] = basis_u[sample].clone();
    }
    for (su, bu) in basis_u.iter().enumerate() {
        let u = (su as f64 + 0.5) / SAMPLES as f64;
        for (sv, bv) in basis_v.iter().enumerate() {
            let v = (sv as f64 + 0.5) / SAMPLES as f64;
            let row = su * SAMPLES + sv;
            let target_t = u + v - u * v;
            let weight_profile = (1.0 - target_t) * (1.0 - target_t)
                + 2.0 * we * target_t * (1.0 - target_t)
                + target_t * target_t;
            if !(weight_profile.is_finite() && weight_profile > TOLERANCE) {
                return Err(failed("horn torus profile weight"));
            }
            let radial = target_t * target_t / weight_profile;
            let axial = target_t * (2.0 * we * (1.0 - target_t) + target_t) / weight_profile;
            let denom = denom_u * u + v + denom_uv * u * v;
            if !(denom.is_finite() && denom > TOLERANCE) {
                return Err(failed("horn torus azimuth denominator"));
            }
            let p_value = v * (1.0 + a_coeff * u) / denom;
            let p2 = p_value * p_value;
            let dir_x = (1.0 - p2) / (1.0 + p2);
            let dir_y = 2.0 * p_value / (1.0 + p2);
            let target = Vector3::new(radial * dir_x, radial * dir_y, axial);
            if !(target.x.is_finite() && target.y.is_finite() && target.z.is_finite()) {
                return Err(failed("horn torus target sample"));
            }
            let mut fixed = Vector3::zero();
            let mut denom_weight = 0.0_f64;
            for i in 0..=DEGREE {
                for j in 0..=DEGREE {
                    let coeff = bu[i] * bv[j];
                    let cp = net[i][j];
                    if i == 0 || i == DEGREE || j == 0 || j == DEGREE {
                        let w = cp.w;
                        denom_weight += coeff * w;
                        fixed += Vector3::new(cp.x, cp.y, cp.z) * coeff;
                    } else {
                        denom_weight += coeff;
                    }
                }
            }
            rhs_x[row] = target.x * denom_weight - fixed.x;
            rhs_y[row] = target.y * denom_weight - fixed.y;
            rhs_z[row] = target.z * denom_weight - fixed.z;
            for (slot, &(i, j)) in interior.iter().enumerate() {
                columns[slot][row] = bu[i] * bv[j];
            }
        }
    }
    let sol_x = solve_least_squares(columns.clone(), rhs_x)?;
    let sol_y = solve_least_squares(columns.clone(), rhs_y)?;
    let sol_z = solve_least_squares(columns, rhs_z)?;
    for (slot, &(i, j)) in interior.iter().enumerate() {
        let local = Point3::new(sol_x[slot], sol_y[slot], sol_z[slot]);
        let world = Point3::from_vec(
            pinch_point.to_vec()
                + d0 * (local.x * radius)
                + d1 * (local.y * radius)
                + axis * (local.z * radius),
        );
        world_net[i][j] = Vector4::new(world.x, world.y, world.z, 1.0);
    }
    if world_net.iter().flatten().any(|cp| {
        !(cp.x.is_finite()
            && cp.y.is_finite()
            && cp.z.is_finite()
            && cp.w.is_finite()
            && cp.w > TOLERANCE)
    }) {
        return Err(failed("horn torus control net"));
    }
    let knot = KnotVector::bezier_knot(DEGREE);
    Ok(NurbsSurface::new(BsplineSurface::new(
        (knot.clone(), knot),
        world_net,
    )))
}

/// Detects and builds the exact rolling-ball horn-torus blend at a degree-three
/// vertex where two selected convex edges meet one unselected concave edge.
///
/// Returns `Ok(None)` when the local geometry does not match the orthogonal
/// shared-plane / two perpendicular side-plane class, letting the legacy miter
/// path handle it unchanged.
///
/// INVARIANT (WHY): Two radius-`r` rolling-ball cylinders meeting at a concave
/// edge whose two side planes are perpendicular leave a quarter horn-torus gap
/// rather than a planar miter; the exact torus patch recovers the missing
/// sliver volume `(1 - pi/4)(5/3 - pi/2)` per concave-edge end and closes the
/// top/bottom face with its exact quarter-circle contact arc. Guarded by
/// `stage3a_hotfix_fillet_corner::analytic_spherical_corner_matrix` (L-prism
/// analytic volume).
#[allow(clippy::too_many_arguments)]
fn try_build_concave_horn_end(
    shell: &Shell,
    vertex_id: VertexId,
    vertex_point: Point3,
    pair_ids: &[EdgeId],
    radius_lookup: &std::collections::HashMap<EdgeId, f64>,
    edge_lookup: &std::collections::HashMap<EdgeId, Edge>,
    edge_face_map: &std::collections::HashMap<EdgeId, Vec<usize>>,
    pool: &mut VertexPool,
    gap_edges_by_face: &mut BTreeMap<usize, Vec<Edge>>,
    neighbor_trims: &mut Vec<(EdgeId, Vec<(VertexId, Vertex)>)>,
    horn_faces: &mut Vec<Face>,
) -> Result<Option<Vec<(EdgeId, HornEnd)>>> {
    if pair_ids.len() != 2 {
        return Ok(None);
    }
    let mut ordered = pair_ids.to_vec();
    ordered.sort_by_key(|id| {
        edge_lookup.get(id).map_or([u64::MAX; 6], |edge| {
            let (front, back) = edge.ends();
            let a = [
                front.point().x.to_bits(),
                front.point().y.to_bits(),
                front.point().z.to_bits(),
            ];
            let b = [
                back.point().x.to_bits(),
                back.point().y.to_bits(),
                back.point().z.to_bits(),
            ];
            let (first, second) = if a <= b { (a, b) } else { (b, a) };
            [
                first[0], first[1], first[2], second[0], second[1], second[2],
            ]
        })
    });
    let e1_id = ordered[0];
    let e2_id = ordered[1];
    let e1 = edge_lookup.get(&e1_id).ok_or(FilletError::EdgeNotFound)?;
    let e2 = edge_lookup.get(&e2_id).ok_or(FilletError::EdgeNotFound)?;
    let r1 = *radius_lookup.get(&e1_id).ok_or(FilletError::EdgeNotFound)?;
    let r2 = *radius_lookup.get(&e2_id).ok_or(FilletError::EdgeNotFound)?;
    if (r1 - r2).abs() > 1.0e-7 * r1.max(1.0) {
        return Ok(None);
    }
    let radius = r1;
    let faces1 = edge_face_map.get(&e1_id).ok_or(FilletError::EdgeNotFound)?;
    let faces2 = edge_face_map.get(&e2_id).ok_or(FilletError::EdgeNotFound)?;
    if faces1.len() != 2 || faces2.len() != 2 {
        return Ok(None);
    }
    let shared_candidates: Vec<usize> = faces1
        .iter()
        .copied()
        .filter(|face| faces2.contains(face))
        .collect();
    if shared_candidates.len() != 1 {
        return Ok(None);
    }
    let shared_face = shared_candidates[0];
    let Some(side1_face) = faces1.iter().copied().find(|face| *face != shared_face) else {
        return Ok(None);
    };
    let Some(side2_face) = faces2.iter().copied().find(|face| *face != shared_face) else {
        return Ok(None);
    };
    if side1_face == side2_face {
        return Ok(None);
    }
    let mut unselected: Option<Edge> = None;
    for edge in shell.edge_iter() {
        let (front, back) = edge.ends();
        let incidents = front.id() == vertex_id || back.id() == vertex_id;
        if incidents && !pair_ids.contains(&edge.id()) {
            if let Some(known) = &unselected {
                if known.id() != edge.id() {
                    return Ok(None);
                }
            } else {
                unselected = Some(edge.clone());
            }
        }
    }
    let Some(unselected_edge) = unselected else {
        return Ok(None);
    };
    let unselected_faces = edge_face_map
        .get(&unselected_edge.id())
        .ok_or(FilletError::EdgeNotFound)?;
    if !(unselected_faces.contains(&side1_face) && unselected_faces.contains(&side2_face)) {
        return Ok(None);
    }
    let (u_front, u_back) = unselected_edge.ends();
    let far_u = if u_front.id() == vertex_id {
        u_back.point()
    } else if u_back.id() == vertex_id {
        u_front.point()
    } else {
        return Ok(None);
    };
    let un_vec = far_u - vertex_point;
    let un_len = un_vec.magnitude();
    if !(un_len.is_finite() && un_len > TOLERANCE) {
        return Ok(None);
    }
    let un_dir = un_vec / un_len;
    let Ok(n_shared) = planar_outward_normal(&shell[shared_face], vertex_point) else {
        return Ok(None);
    };
    let Ok(n1) = planar_outward_normal(&shell[side1_face], vertex_point) else {
        return Ok(None);
    };
    let Ok(n2) = planar_outward_normal(&shell[side2_face], vertex_point) else {
        return Ok(None);
    };
    let ortho_tol = 1.0e-5;
    if n_shared.dot(n1).abs() > ortho_tol
        || n_shared.dot(n2).abs() > ortho_tol
        || n1.dot(n2).abs() > ortho_tol
    {
        return Ok(None);
    }
    if (un_dir + n_shared).magnitude() > ortho_tol {
        return Ok(None);
    }
    let other_end = |edge: &Edge| -> Option<Point3> {
        let (front, back) = edge.ends();
        if front.id() == vertex_id {
            Some(back.point())
        } else if back.id() == vertex_id {
            Some(front.point())
        } else {
            None
        }
    };
    let Some(other1) = other_end(e1) else {
        return Ok(None);
    };
    let Some(other2) = other_end(e2) else {
        return Ok(None);
    };
    let dir1_vec = other1 - vertex_point;
    let dir2_vec = other2 - vertex_point;
    let dir1_len = dir1_vec.magnitude();
    let dir2_len = dir2_vec.magnitude();
    if !(dir1_len.is_finite()
        && dir2_len.is_finite()
        && dir1_len > TOLERANCE
        && dir2_len > TOLERANCE)
    {
        return Ok(None);
    }
    let dir1 = dir1_vec / dir1_len;
    let dir2 = dir2_vec / dir2_len;
    if n_shared.dot(dir1).abs() > ortho_tol
        || n_shared.dot(dir2).abs() > ortho_tol
        || n1.dot(dir1).abs() > ortho_tol
        || n2.dot(dir2).abs() > ortho_tol
    {
        return Ok(None);
    }
    let pinch_point = vertex_point - n_shared * radius;
    let top1_point = vertex_point - n1 * radius;
    let top2_point = vertex_point - n2 * radius;
    let pinch_vertex = pool.vertex(pinch_point);
    let top1_vertex = pool.vertex(top1_point);
    let top2_vertex = pool.vertex(top2_point);
    let center1 = vertex_point - n_shared * radius - n1 * radius;
    let center2 = vertex_point - n_shared * radius - n2 * radius;
    let d0 = -n1;
    let d1 = -n2;
    let mid_dir = (d0 * 3.0 + d1 * 4.0) / 5.0;
    let mid_point = vertex_point + mid_dir * radius;
    let mid_vertex = pool.vertex(mid_point);
    let meridian1 = make_curve_edge(
        &top1_vertex,
        &pinch_vertex,
        rational_arc_curve(center1, radius, n_shared, n1),
        "concave horn meridian 1",
    )?;
    let meridian2 = make_curve_edge(
        &top2_vertex,
        &pinch_vertex,
        rational_arc_curve(center2, radius, n_shared, n2),
        "concave horn meridian 2",
    )?;
    let top_half1 = make_curve_edge(
        &top1_vertex,
        &mid_vertex,
        rational_arc_curve(vertex_point, radius, d0, mid_dir),
        "concave horn top arc half 1",
    )?;
    let top_half2 = make_curve_edge(
        &mid_vertex,
        &top2_vertex,
        rational_arc_curve(vertex_point, radius, mid_dir, d1),
        "concave horn top arc half 2",
    )?;
    let loop_edges = vec![
        meridian1.inverse(),
        top_half1.clone(),
        top_half2.clone(),
        meridian2.clone(),
    ];
    let surface = concave_horn_surface(&loop_edges, pinch_point, n_shared, d0, d1, radius)?;
    let probe_origin = pinch_point;
    let probe_axis = n_shared;
    let probe = move |point: Point3| -> Vector3 {
        let rel = point - probe_origin;
        let axial = rel.dot(probe_axis);
        let radial = rel - probe_axis * axial;
        let length = radial.magnitude();
        if length.is_finite() && length > TOLERANCE {
            let tube_center = probe_origin + (radial / length) * radius;
            point - tube_center
        } else {
            probe_axis
        }
    };
    let horn_face = make_oriented_face(loop_edges, surface, probe, "concave horn torus face")?;
    horn_faces.push(horn_face);
    let gaps = gap_edges_by_face.entry(shared_face).or_default();
    gaps.push(top_half1);
    gaps.push(top_half2);
    let trim_vertex = pinch_vertex.clone();
    if let Some(entry) = neighbor_trims
        .iter_mut()
        .find(|(id, _)| *id == unselected_edge.id())
    {
        if !entry.1.iter().any(|(vid, _)| *vid == vertex_id) {
            entry.1.push((vertex_id, trim_vertex));
        }
    } else {
        neighbor_trims.push((unselected_edge.id(), vec![(vertex_id, trim_vertex)]));
    }
    Ok(Some(vec![
        (
            e1_id,
            HornEnd {
                shared_face,
                top_vertex: top1_vertex,
                pinch_vertex: pinch_vertex.clone(),
                meridian_edge: meridian1,
            },
        ),
        (
            e2_id,
            HornEnd {
                shared_face,
                top_vertex: top2_vertex,
                pinch_vertex,
                meridian_edge: meridian2,
            },
        ),
    ]))
}

/// Entry point from `fillet_edges`: handles one or more three-edge corners.
///
/// Returns `Ok(false)` when the selected edges do not form a vertex cluster,
/// `Err(FilletError::VertexBlendUnsupported)` when a cluster needs a feature
/// this phase does not implement, and `Ok(true)` after the shell has been
/// updated in place.
pub(super) fn try_fillet_vertex_blend(
    shell: &mut Shell,
    edge_entries: &[(EdgeId, f64)],
    options: &FilletOptions,
) -> Result<bool> {
    if !matches!(options.profile, FilletProfile::Round) {
        return Err(FilletError::VertexBlendUnsupported);
    }
    let mut seen_edges: Vec<EdgeId> = Vec::with_capacity(edge_entries.len());
    let mut radius_lookup: std::collections::HashMap<EdgeId, f64> =
        std::collections::HashMap::with_capacity(edge_entries.len());
    for &(edge_id, radius) in edge_entries {
        if seen_edges.contains(&edge_id) {
            return Err(FilletError::VertexBlendUnsupported);
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(FilletError::GeometryFailed {
                context: "vertex blend radius must be finite and positive",
            });
        }
        seen_edges.push(edge_id);
        radius_lookup.insert(edge_id, radius);
    }
    let mut selected_edges: Vec<Edge> = Vec::with_capacity(seen_edges.len());
    for &edge_id in &seen_edges {
        let edge = shell
            .edge_iter()
            .find(|edge| edge.id() == edge_id)
            .ok_or(FilletError::EdgeNotFound)?;
        selected_edges.push(edge);
    }
    let mut vertex_selected: std::collections::HashMap<VertexId, Vec<EdgeId>> =
        std::collections::HashMap::new();
    for edge in &selected_edges {
        let (front, back) = edge.ends();
        for vertex in [front, back] {
            vertex_selected
                .entry(vertex.id())
                .or_default()
                .push(edge.id());
        }
    }
    if vertex_selected.values().any(|edges| edges.len() > 3) {
        return Err(FilletError::VertexBlendUnsupported);
    }
    let mut junction_vertices: Vec<(Point3, VertexId)> = Vec::new();
    for (vertex_id, edges) in &vertex_selected {
        if edges.len() != 3 {
            continue;
        }
        let point = selected_edges
            .iter()
            .flat_map(|edge| {
                let (front, back) = edge.ends();
                [front, back]
            })
            .find(|vertex| vertex.id() == *vertex_id)
            .map(|vertex| vertex.point())
            .ok_or(FilletError::EdgeNotFound)?;
        junction_vertices.push((point, *vertex_id));
    }
    if junction_vertices.is_empty() {
        return Err(FilletError::VertexBlendUnsupported);
    }
    for edge in &selected_edges {
        let (front, back) = edge.ends();
        let front_junction = vertex_selected
            .get(&front.id())
            .is_some_and(|edges| edges.len() == 3);
        let back_junction = vertex_selected
            .get(&back.id())
            .is_some_and(|edges| edges.len() == 3);
        if !front_junction && !back_junction {
            return Err(FilletError::VertexBlendUnsupported);
        }
    }
    junction_vertices
        .sort_by_key(|(point, _)| [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()]);
    let face_map = build_face_map(shell);
    let vertex_faces = build_vertex_faces(shell);
    let edge_face_map = face_map;
    let mut seeds: Vec<JunctionSeed> = Vec::with_capacity(junction_vertices.len());
    for (_, vertex_id) in &junction_vertices {
        let incident_ids: Vec<EdgeId> = vertex_selected
            .get(vertex_id)
            .ok_or(FilletError::VertexBlendUnsupported)?
            .clone();
        let mut local_edges: Vec<(Edge, f64)> = Vec::with_capacity(3);
        for edge_id in incident_ids {
            let edge = selected_edges
                .iter()
                .find(|edge| edge.id() == edge_id)
                .ok_or(FilletError::EdgeNotFound)?
                .clone();
            let radius = *radius_lookup
                .get(&edge_id)
                .ok_or(FilletError::EdgeNotFound)?;
            local_edges.push((edge, radius));
        }
        let key = |edge: &Edge, radius: f64| -> [u64; 7] {
            let (front, back) = edge.ends();
            [
                radius.to_bits(),
                front.point().x.to_bits(),
                front.point().y.to_bits(),
                front.point().z.to_bits(),
                back.point().x.to_bits(),
                back.point().y.to_bits(),
                back.point().z.to_bits(),
            ]
        };
        local_edges.sort_by_key(|(edge, radius)| key(edge, *radius));
        let seed = JunctionSeed::analyze(shell, *vertex_id, &local_edges, &edge_face_map)?;
        seeds.push(seed);
    }
    let mut junction_lookup: std::collections::HashMap<VertexId, usize> =
        std::collections::HashMap::new();
    for (index, seed) in seeds.iter().enumerate() {
        junction_lookup.insert(seed.vertex.id(), index);
    }
    // Validate edge lengths and setback collisions before building geometry.
    let mut strip_order: Vec<(EdgeId, f64)> = seen_edges
        .iter()
        .map(|&edge_id| {
            let radius = *radius_lookup
                .get(&edge_id)
                .ok_or(FilletError::EdgeNotFound)?;
            Ok((edge_id, radius))
        })
        .collect::<Result<Vec<_>>>()?;
    strip_order.sort_by_key(|&(edge_id, radius)| {
        let edge = selected_edges
            .iter()
            .find(|edge| edge.id() == edge_id)
            .expect("selected edge exists");
        let (front, back) = edge.ends();
        let (a, b) = (front.point(), back.point());
        let point_key = |point: Point3| [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()];
        let ka = point_key(a);
        let kb = point_key(b);
        let (first, second) = if ka <= kb { (ka, kb) } else { (kb, ka) };
        [
            radius.to_bits(),
            first[0],
            first[1],
            first[2],
            second[0],
            second[1],
            second[2],
        ]
    });
    // INVARIANT (WHY): Obtuse trihedral corners (such as the 3 bevel vertices
    // of a corner-cut block) can have `start_station <= 0` and bevel edge length
    // slightly below `2r` while `start_station + end_station < length` still
    // leaves a strictly positive cylinder strip. Checking `start_station +
    // end_station < length - tolerance` enforces true geometric non-collision
    // without falsely rejecting obtuse corners. Guarded by
    // `stage3a_fillet_acid::edge_consumption_short_curved_edge_and_full_round`
    // and `tests::vertex_blend::fillet_box_short_edge_setback_collision_fails_closed`.
    for &(edge_id, radius) in &strip_order {
        let edge = selected_edges
            .iter()
            .find(|edge| edge.id() == edge_id)
            .ok_or(FilletError::EdgeNotFound)?;
        let (front, back) = edge.ends();
        let length = (back.point() - front.point()).magnitude();
        if !length.is_finite() || length <= TOLERANCE || !radius.is_finite() || radius <= 0.0 {
            return Err(FilletError::DegenerateEdge);
        }
        let start_vertex = if junction_lookup.contains_key(&front.id()) {
            front
        } else {
            back
        };
        let end_vertex = if start_vertex.id() == front.id() {
            back
        } else {
            front
        };
        if let (Some(&start_index), Some(&end_index)) = (
            junction_lookup.get(&start_vertex.id()),
            junction_lookup.get(&end_vertex.id()),
        ) {
            let start_seed = &seeds[start_index];
            let end_seed = &seeds[end_index];
            let start_local = start_seed
                .selected_ids
                .iter()
                .position(|id| *id == edge_id)
                .ok_or(FilletError::EdgeNotFound)?;
            let end_local = end_seed
                .selected_ids
                .iter()
                .position(|id| *id == edge_id)
                .ok_or(FilletError::EdgeNotFound)?;
            let start_station = start_seed.stations[start_local];
            let end_station = end_seed.stations[end_local];
            let tolerance = 1.0e-9 * length.max(1.0);
            if start_station + end_station >= length - tolerance {
                return Err(FilletError::DegenerateEdge);
            }
        } else if let Some(&start_index) = junction_lookup.get(&start_vertex.id()) {
            let start_seed = &seeds[start_index];
            let start_local = start_seed
                .selected_ids
                .iter()
                .position(|id| *id == edge_id)
                .ok_or(FilletError::EdgeNotFound)?;
            if start_seed.stations[start_local] >= length - TOLERANCE || length <= 2.0 * radius {
                return Err(FilletError::DegenerateEdge);
            }
        } else {
            return Err(FilletError::VertexBlendUnsupported);
        }
    }

    let mut pool = VertexPool::new(seeds[0].vertex.point());
    let mut geometries: Vec<JunctionGeometry> = Vec::with_capacity(seeds.len());
    for seed in seeds {
        geometries.push(JunctionGeometry::build(seed, &mut pool)?);
    }
    let mut gap_edges_by_face: BTreeMap<usize, Vec<Edge>> = BTreeMap::new();
    for geometry in &geometries {
        for (local_face, connector) in geometry.connectors.iter().enumerate() {
            if let Some(connector) = connector {
                gap_edges_by_face
                    .entry(geometry.seed.corner_faces[local_face])
                    .or_default()
                    .push(connector.clone());
            }
        }
    }
    let mut rail_map: std::collections::HashMap<(usize, EdgeId), RailInfo> =
        std::collections::HashMap::new();
    let mut neighbor_trims: Vec<(EdgeId, Vec<(VertexId, Vertex)>)> = Vec::new();
    let mut miter_arc_cache: Vec<(VertexId, Edge)> = Vec::new();
    let mut cylinder_faces: Vec<Face> = Vec::new();
    let mut horn_faces: Vec<Face> = Vec::new();
    let edge_lookup: std::collections::HashMap<EdgeId, Edge> = selected_edges
        .iter()
        .cloned()
        .map(|edge| (edge.id(), edge))
        .collect();
    let selected_id_list: Vec<EdgeId> = selected_edges.iter().map(Edge::id).collect();

    // Resolve every degree-three concave two-edge vertex with an exact
    // rolling-ball horn torus before building the strips, so both incident
    // cylinders share the same canonical meridian arcs and top contact arc.
    let mut horn_ends: std::collections::HashMap<(VertexId, EdgeId), HornEnd> =
        std::collections::HashMap::new();
    let mut horn_candidates: Vec<(VertexId, Point3)> = Vec::new();
    for (vertex_id, ids) in &vertex_selected {
        if ids.len() != 2 {
            continue;
        }
        let point = selected_edges
            .iter()
            .flat_map(|edge| {
                let (front, back) = edge.ends();
                [front, back]
            })
            .find(|vertex| vertex.id() == *vertex_id)
            .map(|vertex| vertex.point());
        if let Some(point) = point {
            horn_candidates.push((*vertex_id, point));
        }
    }
    horn_candidates
        .sort_by_key(|(_, point)| [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()]);
    for (vertex_id, point) in horn_candidates {
        let ids = vertex_selected
            .get(&vertex_id)
            .ok_or(FilletError::EdgeNotFound)?
            .clone();
        if let Some(entries) = try_build_concave_horn_end(
            shell,
            vertex_id,
            point,
            &ids,
            &radius_lookup,
            &edge_lookup,
            &edge_face_map,
            &mut pool,
            &mut gap_edges_by_face,
            &mut neighbor_trims,
            &mut horn_faces,
        )? {
            for (edge_id, horn_end) in entries {
                horn_ends.insert((vertex_id, edge_id), horn_end);
            }
        }
    }
    for &(edge_id, _) in &strip_order {
        let edge = edge_lookup.get(&edge_id).ok_or(FilletError::EdgeNotFound)?;
        let (front, back) = edge.ends();
        let start_vertex = if junction_lookup.contains_key(&front.id()) {
            front
        } else {
            back
        };
        let end_vertex = if start_vertex.id() == front.id() {
            back
        } else {
            front
        };
        let start_point = start_vertex.point();
        let end_point = end_vertex.point();
        let chord = end_point - start_point;
        let length = chord.magnitude();
        let direction = chord / length;
        if !(junction_lookup.contains_key(&start_vertex.id())
            || junction_lookup.contains_key(&end_vertex.id()))
        {
            return Err(FilletError::VertexBlendUnsupported);
        }
        let start_seed_index = junction_lookup.get(&start_vertex.id()).copied();
        let geometry_index = match start_seed_index {
            Some(index) => index,
            None => {
                // The strip direction is oriented away from the junction, so
                // flip the chosen start/end when the junction is at the other
                // original edge endpoint.
                continue;
            }
        };
        let start_geometry = &geometries[geometry_index];
        let start_seed = &start_geometry.seed;
        let local_i = start_seed
            .selected_ids
            .iter()
            .position(|id| *id == edge_id)
            .ok_or(FilletError::EdgeNotFound)?;
        if start_seed.directions[local_i].dot(direction) < 1.0 - 1.0e-6 {
            return Err(FilletError::VertexBlendUnsupported);
        }
        let local_j = (local_i + 1) % 3;
        let local_k = (local_i + 2) % 3;
        let face_j = start_seed.corner_faces[local_j];
        let face_k = start_seed.corner_faces[local_k];
        let start_j = start_geometry.vertices[local_i][local_j].clone();
        let start_k = start_geometry.vertices[local_i][local_k].clone();
        let s_start = start_seed.stations[local_i];
        let arc_cps = start_seed.arc_full_cps[local_i].clone();
        let end_geometry_index = junction_lookup.get(&end_vertex.id()).copied();
        let end_vertices_j: Vertex;
        let end_vertices_k: Vertex;
        let end_chain: Vec<Edge>;
        let s_end: f64;
        if let Some(end_index) = end_geometry_index {
            let end_geometry = &geometries[end_index];
            let end_seed = &end_geometry.seed;
            let end_local = end_seed
                .selected_ids
                .iter()
                .position(|id| *id == edge_id)
                .ok_or(FilletError::EdgeNotFound)?;
            if end_seed.directions[end_local].dot(direction) > -1.0 + 1.0e-6 {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let end_j = (end_local + 1) % 3;
            let end_k = (end_local + 2) % 3;
            let end_face_j = end_seed.corner_faces[end_j];
            let end_face_k = end_seed.corner_faces[end_k];
            if !(end_face_j == face_j && end_face_k == face_k)
                && !(end_face_j == face_k && end_face_k == face_j)
            {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let find_end_vertex = |target_face: usize| -> Result<Vertex> {
                for a in 0..3 {
                    if a == end_local {
                        continue;
                    }
                    if end_seed.corner_faces[a] == target_face {
                        return Ok(end_geometry.vertices[end_local][a].clone());
                    }
                }
                Err(FilletError::VertexBlendUnsupported)
            };
            end_vertices_j = find_end_vertex(face_j)?;
            end_vertices_k = find_end_vertex(face_k)?;
            let chain = junction_arc_chain(end_geometry, end_local)?;
            end_chain = if end_face_j == face_j {
                reverse_chain(&chain)
            } else {
                chain
            };
            s_end = length - end_seed.stations[end_local];
            if s_end <= s_start + TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
        } else if let Some(horn) = horn_ends.get(&(end_vertex.id(), edge_id)) {
            // INVARIANT (WHY): At a concave degree-three vertex whose shared
            // face is perpendicular to the unselected edge and whose two side
            // planes are perpendicular, the exact rolling-ball blend is the
            // quarter horn torus built above; each cylinder terminates on its
            // meridian arc at the vertex plane and the shared face receives the
            // top contact arc gap, recovering the analytic L-prism volume.
            // Guarded by
            // `stage3a_hotfix_fillet_corner::analytic_spherical_corner_matrix`.
            if face_j == horn.shared_face {
                end_vertices_j = horn.top_vertex.clone();
                end_vertices_k = horn.pinch_vertex.clone();
                end_chain = vec![horn.meridian_edge.inverse()];
            } else if face_k == horn.shared_face {
                end_vertices_j = horn.pinch_vertex.clone();
                end_vertices_k = horn.top_vertex.clone();
                end_chain = vec![horn.meridian_edge.clone()];
            } else {
                return Err(FilletError::VertexBlendUnsupported);
            }
            s_end = length;
            if s_end <= s_start + TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
        } else if vertex_selected
            .get(&end_vertex.id())
            .is_some_and(|edges| edges.len() == 2)
        {
            // INVARIANT (WHY): When two selected convex edges meet at a degree-3
            // vertex whose third edge is unselected (e.g. the re-entrant inner
            // corners of an L-prism when all convex edges are rounded), both
            // rolling-ball cylinders intersect cleanly along the exact planar
            // bisector through the shared contact vertex and unselected edge trim
            // vertex, sharing one canonical elliptical miter arc without needing
            // a flat end wall. Guarded by
            // `stage3a_fillet_acid::hole_waist_and_l_prism_fillet`.
            let pair_ids = vertex_selected
                .get(&end_vertex.id())
                .ok_or(FilletError::VertexBlendUnsupported)?;
            let other_eid = pair_ids
                .iter()
                .copied()
                .find(|&id| id != edge_id)
                .ok_or(FilletError::VertexBlendUnsupported)?;
            let my_radius = *radius_lookup
                .get(&edge_id)
                .ok_or(FilletError::EdgeNotFound)?;
            let other_radius = *radius_lookup
                .get(&other_eid)
                .ok_or(FilletError::EdgeNotFound)?;
            if (my_radius - other_radius).abs() > 1.0e-7 * my_radius.max(1.0) {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let other_faces = edge_face_map
                .get(&other_eid)
                .ok_or(FilletError::EdgeNotFound)?;
            let shared_face = [face_j, face_k]
                .into_iter()
                .find(|fi| other_faces.contains(fi))
                .ok_or(FilletError::VertexBlendUnsupported)?;
            let my_side_face = if shared_face == face_j {
                face_k
            } else {
                face_j
            };
            let other_side_face = other_faces
                .iter()
                .copied()
                .find(|&fi| fi != shared_face)
                .ok_or(FilletError::VertexBlendUnsupported)?;
            let n_shared = planar_outward_normal(&shell[shared_face], end_point)?;
            let n_my_side = planar_outward_normal(&shell[my_side_face], end_point)?;
            let n_other_side = planar_outward_normal(&shell[other_side_face], end_point)?;
            let q_miter = solve_linear3(
                [n_shared, n_my_side, n_other_side],
                [-my_radius, -my_radius, -my_radius],
            )
            .ok_or(FilletError::VertexBlendUnsupported)?;
            let p_shared = end_point + q_miter + n_shared * my_radius;
            let start_on_side = if my_side_face == face_j {
                start_j.point()
            } else {
                start_k.point()
            };
            let denom_side = n_other_side.dot(direction);
            if !denom_side.is_finite() || denom_side.abs() <= 1.0e-7 {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let dist_side = -n_other_side.dot(start_on_side - end_point) / denom_side;
            if !dist_side.is_finite() || dist_side <= TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
            let p_unselected = start_on_side + direction * dist_side;
            let miter_cross = (p_shared - end_point).cross(p_unselected - end_point);
            let miter_len = miter_cross.magnitude();
            if !(miter_len.is_finite() && miter_len > TOLERANCE) {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let miter_normal = miter_cross / miter_len;
            let projection = miter_normal.dot(direction);
            if !projection.is_finite() || projection.abs() <= 1.0e-7 {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let plane_offset = miter_normal.dot(end_point.to_vec());
            let mut sliced = Vec::with_capacity(arc_cps.len());
            for cp in &arc_cps {
                let weight = cp.w;
                if !(weight.is_finite() && weight > TOLERANCE) {
                    return Err(failed("miter slice control weight"));
                }
                let point_dot = miter_normal.dot(Vector3::new(cp.x, cp.y, cp.z));
                let shift = (weight * plane_offset - point_dot) / projection;
                if !shift.is_finite() {
                    return Err(failed("miter slice plane shift"));
                }
                let moved = direction * shift;
                sliced.push(Vector4::new(
                    cp.x + moved.x,
                    cp.y + moved.y,
                    cp.z + moved.z,
                    weight,
                ));
            }
            let v_shared = pool.vertex(p_shared);
            let v_unselected = pool.vertex(p_unselected);
            if shared_face == face_j {
                end_vertices_j = v_shared.clone();
                end_vertices_k = v_unselected.clone();
            } else {
                end_vertices_j = v_unselected.clone();
                end_vertices_k = v_shared.clone();
            }
            let miter_edge = if let Some((_, cached)) = miter_arc_cache
                .iter()
                .find(|(vid, _)| *vid == end_vertex.id())
            {
                if cached.front().id() == end_vertices_j.id()
                    && cached.back().id() == end_vertices_k.id()
                {
                    cached.clone()
                } else {
                    cached.inverse()
                }
            } else {
                let curve = NurbsCurve::new(BsplineCurve::new(KnotVector::bezier_knot(2), sliced));
                let created =
                    make_curve_edge(&end_vertices_j, &end_vertices_k, curve, "2-edge miter arc")?;
                miter_arc_cache.push((end_vertex.id(), created.clone()));
                created
            };
            let curve_ref = miter_edge.curve();
            let (t0, t1) = curve_ref.range_tuple();
            let mut max_station = f64::NEG_INFINITY;
            for sample in 0..=16 {
                let t = t0 + (t1 - t0) * sample as f64 / 16.0;
                let station = (curve_ref.evaluate(t) - start_point).dot(direction);
                max_station = max_station.max(station);
            }
            if !max_station.is_finite() || max_station <= s_start + TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
            s_end = max_station;
            // Shorten the unselected edge shared by `my_side_face` and `other_side_face`.
            if let Some(unselected_edge) = shell[my_side_face].edge_iter().find(|candidate| {
                let (cf, cb) = candidate.ends();
                !selected_id_list.contains(&candidate.id())
                    && (cf.id() == end_vertex.id() || cb.id() == end_vertex.id())
            }) {
                if let Some(entry) = neighbor_trims
                    .iter_mut()
                    .find(|(known, _)| *known == unselected_edge.id())
                {
                    if !entry.1.iter().any(|(vid, _)| *vid == end_vertex.id()) {
                        entry.1.push((end_vertex.id(), v_unselected.clone()));
                    }
                } else {
                    neighbor_trims.push((
                        unselected_edge.id(),
                        vec![(end_vertex.id(), v_unselected.clone())],
                    ));
                }
            }
            end_chain = reverse_chain(std::slice::from_ref(&miter_edge));
        } else {
            let end_faces = vertex_faces
                .get(&end_vertex.id())
                .ok_or(FilletError::VertexBlendUnsupported)?;
            let adjacent = [face_j, face_k];
            let end_face = end_faces
                .iter()
                .copied()
                .find(|face| !adjacent.contains(face) && *face != start_seed.corner_faces[local_i])
                .ok_or(FilletError::VertexBlendUnsupported)?;
            let end_normal = planar_outward_normal(&shell[end_face], end_point)?;
            if !all_vertices_on_plane(&shell[end_face], end_point, end_normal, length.max(1.0)) {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let projection = end_normal.dot(direction);
            if !projection.is_finite() || projection <= 1.0e-7 {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let plane_offset = end_normal.dot(end_point.to_vec());
            let mut end_points: [Point3; 2] = [Point3::origin(); 2];
            let mut end_raw: [Vertex; 2] = [start_j.clone(), start_k.clone()];
            for (slot, start_contact) in [&start_j, &start_k].into_iter().enumerate() {
                let distance =
                    (plane_offset - end_normal.dot(start_contact.point().to_vec())) / projection;
                if !distance.is_finite() || distance <= TOLERANCE {
                    return Err(FilletError::DegenerateEdge);
                }
                let point = start_contact.point() + direction * distance;
                if (point - start_point).dot(direction) <= s_start + TOLERANCE {
                    return Err(FilletError::DegenerateEdge);
                }
                end_points[slot] = point;
            }
            end_raw[0] = pool.vertex(end_points[0]);
            end_raw[1] = pool.vertex(end_points[1]);
            end_vertices_j = end_raw[0].clone();
            end_vertices_k = end_raw[1].clone();
            let mut sliced = Vec::with_capacity(arc_cps.len());
            for cp in &arc_cps {
                let weight = cp.w;
                if !(weight.is_finite() && weight > TOLERANCE) {
                    return Err(failed("slice control weight"));
                }
                let point_dot = end_normal.dot(Vector3::new(cp.x, cp.y, cp.z));
                let shift = (weight * plane_offset - point_dot) / projection;
                if !shift.is_finite() {
                    return Err(failed("slice plane shift"));
                }
                let moved = direction * shift;
                sliced.push(Vector4::new(
                    cp.x + moved.x,
                    cp.y + moved.y,
                    cp.z + moved.z,
                    weight,
                ));
            }
            let curve = NurbsCurve::new(BsplineCurve::new(KnotVector::bezier_knot(2), sliced));
            let end_arc = make_curve_edge(&end_vertices_j, &end_vertices_k, curve, "end arc")?;
            // Validate the sliced curve stays on the far plane and compute the
            // maximum axial station so the cylinder carrier covers the trim.
            let curve_ref = end_arc.curve();
            let (t0, t1) = curve_ref.range_tuple();
            let mut min_station = f64::INFINITY;
            let mut max_station = f64::NEG_INFINITY;
            for sample in 0..=16 {
                let t = t0 + (t1 - t0) * sample as f64 / 16.0;
                let point = curve_ref.evaluate(t);
                let station = (point - start_point).dot(direction);
                min_station = min_station.min(station);
                max_station = max_station.max(station);
            }
            if !(min_station.is_finite() && max_station.is_finite())
                || max_station <= s_start + TOLERANCE
                || min_station < s_start - 1.0e-5 * length.max(1.0)
            {
                return Err(FilletError::DegenerateEdge);
            }
            s_end = max_station;
            // Register the far face gap and shorten the two neighbor edges.
            gap_edges_by_face
                .entry(end_face)
                .or_default()
                .push(end_arc.clone());
            for (slot, adjacent_face) in [face_j, face_k].into_iter().enumerate() {
                let neighbor = shell[adjacent_face]
                    .edge_iter()
                    .find(|candidate| {
                        let (candidate_front, candidate_back) = candidate.ends();
                        !selected_id_list.contains(&candidate.id())
                            && (candidate_front.id() == end_vertex.id()
                                || candidate_back.id() == end_vertex.id())
                    })
                    .ok_or(FilletError::VertexBlendUnsupported)?;
                let (nfront, nback) = neighbor.ends();
                let other = if nfront.id() == end_vertex.id() {
                    nback
                } else {
                    nfront
                };
                let chord = other.point() - end_point;
                let chord_length = chord.magnitude();
                if !chord_length.is_finite() || chord_length <= TOLERANCE {
                    return Err(FilletError::DegenerateEdge);
                }
                let axis = chord / chord_length;
                let neighbor_curve = neighbor.oriented_curve();
                let (ct0, ct1) = neighbor_curve.range_tuple();
                for sample in 0..=2 {
                    let t = ct0 + (ct1 - ct0) * sample as f64 / 2.0;
                    let point = neighbor_curve.evaluate(t);
                    let along = (point - end_point).dot(axis);
                    let off = (point - end_point) - axis * along;
                    if off.magnitude() > STRAIGHT_TOLERANCE * chord_length.max(1.0) {
                        return Err(FilletError::VertexBlendUnsupported);
                    }
                }
                let delta = end_points[slot] - end_point;
                let along = delta.dot(axis);
                let off = delta - axis * along;
                if off.magnitude() > PLANAR_TOLERANCE * chord_length.max(1.0) {
                    return Err(FilletError::VertexBlendUnsupported);
                }
                let parameter = along / chord_length;
                if !(parameter > 1.0e-7 && parameter < 1.0 - 1.0e-7) {
                    return Err(FilletError::DegenerateEdge);
                }
                if let Some(entry) = neighbor_trims
                    .iter_mut()
                    .find(|(known, _)| *known == neighbor.id())
                {
                    if let Some((_, existing)) = entry
                        .1
                        .iter()
                        .find(|(vertex_id, _)| *vertex_id == end_vertex.id())
                    {
                        if existing.point().distance(end_raw[slot].point()) > TOLERANCE {
                            return Err(FilletError::VertexBlendUnsupported);
                        }
                    } else {
                        entry.1.push((end_vertex.id(), end_raw[slot].clone()));
                    }
                } else {
                    neighbor_trims.push((
                        neighbor.id(),
                        vec![(end_vertex.id(), end_raw[slot].clone())],
                    ));
                }
            }
            end_chain = reverse_chain(std::slice::from_ref(&end_arc));
        }
        let rail_j = make_line_edge(&start_j, &end_vertices_j, "rail edge endpoints")?;
        let rail_k = make_line_edge(&start_k, &end_vertices_k, "rail edge endpoints")?;
        let rail_check = |rail: &Edge, expect_start: &Vertex, expect_end: &Vertex| -> Result<()> {
            let (rf, rb) = rail.ends();
            if rf.id() != expect_start.id() || rb.id() != expect_end.id() {
                return Err(failed("rail edge orientation"));
            }
            let delta = expect_end.point() - expect_start.point();
            let along = delta.dot(direction);
            let off = delta - direction * along;
            if !(along.is_finite() && along > TOLERANCE)
                || off.magnitude() > 1.0e-5 * length.max(1.0)
            {
                return Err(failed("rail edge alignment"));
            }
            Ok(())
        };
        rail_check(&rail_j, &start_j, &end_vertices_j)?;
        rail_check(&rail_k, &start_k, &end_vertices_k)?;
        let axis_delta = direction * (s_end - s_start);
        if !(axis_delta.magnitude().is_finite() && axis_delta.magnitude() > TOLERANCE) {
            return Err(FilletError::DegenerateEdge);
        }
        let surface = cylinder_surface(&arc_cps, axis_delta);
        let mut loop_edges: Vec<Edge> = Vec::new();
        loop_edges.extend(junction_arc_chain(start_geometry, local_i)?);
        loop_edges.push(rail_k.clone());
        loop_edges.extend(end_chain);
        loop_edges.push(rail_j.inverse());
        let center = start_seed.arc_centers[local_i] + axis_delta * 0.5;
        let face = make_oriented_face(
            loop_edges,
            surface,
            move |point| point - center,
            "cylinder face",
        )?;
        cylinder_faces.push(face);
        let start_vertex_id = start_vertex.id();
        rail_map.insert(
            (face_j, edge_id),
            RailInfo {
                start_vertex_id,
                rail: rail_j,
            },
        );
        rail_map.insert(
            (face_k, edge_id),
            RailInfo {
                start_vertex_id,
                rail: rail_k,
            },
        );
    }

    // Build shortened neighbor edges (possibly trimmed at both endpoints).
    let mut neighbor_replacements: std::collections::HashMap<EdgeId, NeighborReplacement> =
        std::collections::HashMap::new();
    let mut trim_order: Vec<EdgeId> = neighbor_trims.iter().map(|(id, _)| *id).collect();
    trim_order.sort_by_key(|edge_id| {
        let edge = shell
            .edge_iter()
            .find(|edge| edge.id() == *edge_id)
            .expect("neighbor edge exists");
        let (front, back) = edge.ends();
        let point_key = |point: Point3| [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()];
        let ka = point_key(front.point());
        let kb = point_key(back.point());
        let (first, second) = if ka <= kb { (ka, kb) } else { (kb, ka) };
        [
            first[0], first[1], first[2], second[0], second[1], second[2],
        ]
    });
    for old_edge_id in trim_order {
        let old_edge = shell
            .edge_iter()
            .find(|edge| edge.id() == old_edge_id)
            .ok_or(FilletError::EdgeNotFound)?;
        let trims = neighbor_trims
            .iter()
            .find(|(id, _)| *id == old_edge_id)
            .map(|(_, trims)| trims)
            .ok_or(FilletError::EdgeNotFound)?;
        let old_front = old_edge.absolute_front().clone();
        let old_back = old_edge.absolute_back().clone();
        let new_front = trims
            .iter()
            .find(|(vertex_id, _)| *vertex_id == old_front.id())
            .map(|(_, vertex)| vertex.clone())
            .unwrap_or_else(|| old_front.clone());
        let new_back = trims
            .iter()
            .find(|(vertex_id, _)| *vertex_id == old_back.id())
            .map(|(_, vertex)| vertex.clone())
            .unwrap_or_else(|| old_back.clone());
        if new_front.point().distance(new_back.point()) <= TOLERANCE {
            return Err(FilletError::DegenerateEdge);
        }
        let new_edge = make_line_edge(&new_front, &new_back, "shortened neighbor edge")?;
        neighbor_replacements.insert(
            old_edge_id,
            NeighborReplacement {
                original_front_id: old_front.id(),
                original_back_id: old_back.id(),
                new_edge,
            },
        );
    }

    // Rebuild the original faces once with shared rails/connectors/arcs.
    let mut rebuilt: BTreeMap<usize, Face> = BTreeMap::new();
    for (face_index, old_face) in shell.iter().enumerate() {
        let gaps: &[Edge] = gap_edges_by_face
            .get(&face_index)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let new_face = rebuild_face(old_face, gaps, |old| {
            if let Some(info) = rail_map.get(&(face_index, old.id())) {
                return Ok(if old.front().id() == info.start_vertex_id {
                    info.rail.clone()
                } else {
                    info.rail.inverse()
                });
            }
            if let Some(replacement) = neighbor_replacements.get(&old.id()) {
                return Ok(if old.front().id() == replacement.original_front_id {
                    replacement.new_edge.clone()
                } else if old.front().id() == replacement.original_back_id {
                    replacement.new_edge.inverse()
                } else {
                    replacement.new_edge.clone()
                });
            }
            Ok(old.clone())
        })?;
        rebuilt.insert(face_index, new_face);
    }
    let mut result = shell.clone();
    for (index, face) in rebuilt {
        result[index] = face;
    }
    result.extend(cylinder_faces);
    result.extend(horn_faces);
    for geometry in geometries {
        result.extend(geometry.patch_faces);
    }
    if result.shell_condition() != ShellCondition::Closed {
        return Err(failed("vertex blend produced a non-closed shell"));
    }
    *shell = result;
    Ok(true)
}

struct RailInfo {
    start_vertex_id: VertexId,
    rail: Edge,
}

struct NeighborReplacement {
    original_front_id: VertexId,
    original_back_id: VertexId,
    new_edge: Edge,
}

fn reverse_chain(chain: &[Edge]) -> Vec<Edge> {
    chain.iter().rev().map(Edge::inverse).collect()
}

fn junction_arc_chain(geometry: &JunctionGeometry, local_i: usize) -> Result<Vec<Edge>> {
    if geometry.seed.equal_radii {
        Ok(vec![
            geometry.half_arcs[local_i][0]
                .as_ref()
                .ok_or_else(|| failed("first half arc"))?
                .clone(),
            geometry.half_arcs[local_i][1]
                .as_ref()
                .ok_or_else(|| failed("second half arc"))?
                .clone(),
        ])
    } else {
        Ok(vec![
            geometry.arc_edges[local_i]
                .as_ref()
                .ok_or_else(|| failed("corner arc"))?
                .clone(),
        ])
    }
}

impl JunctionSeed {
    fn analyze(
        shell: &Shell,
        vertex_id: VertexId,
        ordered: &[(Edge, f64)],
        edge_face_map: &std::collections::HashMap<EdgeId, Vec<usize>>,
    ) -> Result<Self> {
        if ordered.len() != 3 {
            return Err(FilletError::VertexBlendUnsupported);
        }
        let vertex = shell
            .edge_iter()
            .find_map(|edge| {
                let (front, back) = edge.ends();
                if front.id() == vertex_id {
                    Some(front.clone())
                } else if back.id() == vertex_id {
                    Some(back.clone())
                } else {
                    None
                }
            })
            .ok_or(FilletError::EdgeNotFound)?;
        let v = vertex.point();
        let mut directions = [Vector3::zero(); 3];
        let mut lengths = [0.0_f64; 3];
        let mut radii = [0.0_f64; 3];
        let mut far_vertices: Vec<Vertex> = Vec::with_capacity(3);
        let mut selected_ids = [ordered[0].0.id(); 3];
        for i in 0..3 {
            let (edge, radius) = &ordered[i];
            if !radius.is_finite() || *radius <= 0.0 {
                return Err(FilletError::GeometryFailed {
                    context: "vertex blend radius must be finite and positive",
                });
            }
            let (front, back) = edge.ends();
            let far = if front.id() == vertex_id {
                back
            } else if back.id() == vertex_id {
                front
            } else {
                return Err(FilletError::VertexBlendUnsupported);
            };
            let delta = far.point() - v;
            let length = delta.magnitude();
            if !length.is_finite() || length <= TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
            let direction = delta / length;
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for sample in 0..=4 {
                let t = t0 + (t1 - t0) * sample as f64 / 4.0;
                let point = curve.evaluate(t);
                let along = (point - v).dot(direction);
                let off = (point - v) - direction * along;
                if off.magnitude() > STRAIGHT_TOLERANCE * length.max(1.0) {
                    return Err(FilletError::VertexBlendUnsupported);
                }
            }
            directions[i] = direction;
            lengths[i] = length;
            radii[i] = *radius;
            far_vertices.push(far.clone());
            selected_ids[i] = edge.id();
        }
        let mut unique_faces: Vec<usize> = Vec::new();
        for &selected_id in &selected_ids {
            let faces = edge_face_map
                .get(&selected_id)
                .ok_or(FilletError::EdgeNotFound)?;
            if faces.len() != 2 {
                return Err(FilletError::NonManifoldEdge(faces.len()));
            }
            for &face in faces {
                if !unique_faces.contains(&face) {
                    unique_faces.push(face);
                }
            }
        }
        if unique_faces.len() != 3 {
            return Err(FilletError::VertexBlendUnsupported);
        }
        let mut corner_faces = [usize::MAX; 3];
        for i in 0..3 {
            let adjacent = edge_face_map
                .get(&selected_ids[i])
                .ok_or(FilletError::EdgeNotFound)?;
            let opposite = unique_faces
                .iter()
                .copied()
                .find(|face| !adjacent.contains(face))
                .ok_or(FilletError::VertexBlendUnsupported)?;
            corner_faces[i] = opposite;
        }
        if corner_faces[0] == corner_faces[1]
            || corner_faces[1] == corner_faces[2]
            || corner_faces[0] == corner_faces[2]
        {
            return Err(FilletError::VertexBlendUnsupported);
        }
        let mut normals = [Vector3::zero(); 3];
        for i in 0..3 {
            let face = &shell[corner_faces[i]];
            let normal = planar_outward_normal(face, v)?;
            if !normal.magnitude().is_finite() || (normal.magnitude() - 1.0).abs() > 1.0e-5 {
                return Err(FilletError::VertexBlendUnsupported);
            }
            if !all_vertices_on_plane(face, v, normal, lengths[i].max(1.0)) {
                return Err(FilletError::VertexBlendUnsupported);
            }
            normals[i] = normal;
        }
        let determinant = normals[0].dot(normals[1].cross(normals[2])).abs();
        if !determinant.is_finite() || determinant <= 1.0e-6 {
            return Err(FilletError::VertexBlendUnsupported);
        }
        for i in 0..3 {
            if normals[i].dot(directions[i]) >= -STRAIGHT_TOLERANCE {
                return Err(FilletError::VertexBlendUnsupported);
            }
            for (j, other_direction) in directions.iter().enumerate() {
                if i != j && normals[i].dot(*other_direction).abs() > PLANAR_TOLERANCE {
                    return Err(FilletError::VertexBlendUnsupported);
                }
            }
        }
        for (i, far) in far_vertices.iter().enumerate() {
            for (j, other) in far_vertices.iter().enumerate().skip(i + 1) {
                if far.id() == other.id() {
                    return Err(FilletError::VertexBlendUnsupported);
                }
                let _ = j;
            }
        }
        let max_radius = radii.iter().copied().fold(0.0_f64, f64::max);
        let min_radius = radii.iter().copied().fold(f64::INFINITY, f64::min);
        let equal_radii = (max_radius - min_radius) <= 1.0e-9 * max_radius.max(1.0);
        let mean_radius = radii.iter().sum::<f64>() / 3.0;
        let target_radius = if equal_radii { max_radius } else { mean_radius };
        let q_center = solve_insphere_center_offset(normals, target_radius)
            .ok_or(FilletError::VertexBlendUnsupported)?;
        let q_length = q_center.magnitude();
        if !q_length.is_finite() || q_length <= target_radius + TOLERANCE {
            return Err(FilletError::VertexBlendUnsupported);
        }
        // INVARIANT (WHY): For an obtuse trihedral corner (such as the 3 bevel
        // vertices of a corner-cut block), `-q_center / q_length` can lie
        // outside the spherical triangle spanned by `(n0, n1, n2)`, folding one
        // of the 3 spherical patches back over an adjacent cylinder and creating
        // self-intersections. Using the positive-cone centroid `(n0 + n1 + n2)`
        // normalized for `equal_radii` keeps the center vertex strictly inside
        // the spherical triangle for all acute, orthogonal, and obtuse corners
        // while staying identical to `-q_center / q_length` on orthogonal cubes.
        // Guarded by
        // `stage3a_fillet_acid::edge_consumption_short_curved_edge_and_full_round`.
        let (center_point, center_normal) = if equal_radii {
            let n_sum = normals[0] + normals[1] + normals[2];
            let n_len = n_sum.magnitude();
            if !(n_len.is_finite() && n_len > TOLERANCE) {
                return Err(FilletError::VertexBlendUnsupported);
            }
            let c_norm = n_sum / n_len;
            (v + q_center + c_norm * target_radius, c_norm)
        } else {
            (
                v + q_center * (1.0 - target_radius / q_length),
                -q_center / q_length,
            )
        };
        let mut stations = [0.0_f64; 3];
        let mut arc_centers = [Point3::origin(); 3];
        if equal_radii {
            let sphere_center = v + q_center;
            for i in 0..3 {
                let station = directions[i].dot(q_center);
                if !station.is_finite() {
                    return Err(FilletError::DegenerateEdge);
                }
                stations[i] = station;
                arc_centers[i] = sphere_center;
            }
        } else {
            let station = max_radius * (1.0 + UNEQUAL_SETBACK_MARGIN);
            for i in 0..3 {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                let q_edge = solve_linear3(
                    [normals[j], normals[k], directions[i]],
                    [-radii[i], -radii[i], 0.0],
                )
                .ok_or(FilletError::VertexBlendUnsupported)?;
                stations[i] = station;
                arc_centers[i] = v + directions[i] * station + q_edge;
            }
        }
        let mut arc_full_cps: [Vec<Vector4>; 3] = Default::default();
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            validate_arc_radials(normals[j], normals[k])?;
            arc_full_cps[i] =
                quarter_arc_control_points(arc_centers[i], radii[i], normals[j], normals[k]);
        }
        let mut corner_points = [[Point3::origin(); 3]; 3];
        for i in 0..3 {
            for a in 0..3 {
                if i == a {
                    corner_points[i][a] = v;
                } else {
                    corner_points[i][a] = arc_centers[i] + normals[a] * radii[i];
                }
            }
        }
        let mut interior_offset = Vector3::zero();
        for i in 0..3 {
            interior_offset += directions[i] * lengths[i];
        }
        let interior_point = v + interior_offset * 0.25;
        Ok(Self {
            vertex,
            directions,
            normals,
            radii,
            selected_ids,
            corner_faces,
            equal_radii,
            stations,
            arc_centers,
            center_point,
            center_normal,
            arc_full_cps,
            corner_points,
            interior_point,
        })
    }
}

impl JunctionGeometry {
    fn build(seed: JunctionSeed, pool: &mut VertexPool) -> Result<Self> {
        let placeholder = pool.vertex(seed.vertex.point());
        let mut vertices: [[Vertex; 3]; 3] = std::array::from_fn(|_| {
            [
                placeholder.clone(),
                placeholder.clone(),
                placeholder.clone(),
            ]
        });
        for i in 0..3 {
            for a in 0..3 {
                if i != a {
                    vertices[i][a] = pool.vertex(seed.corner_points[i][a]);
                }
            }
        }
        let mut connectors: [Option<Edge>; 3] = Default::default();
        if !seed.equal_radii {
            for f in 0..3 {
                let u = (f + 1) % 3;
                let v = (f + 2) % 3;
                let from = vertices[u][f].clone();
                let to = vertices[v][f].clone();
                if from.id() != to.id() {
                    let p_from = from.point();
                    let p_to = to.point();
                    let delta = p_to - p_from;
                    let eu = seed.directions[u];
                    let ev = seed.directions[v];
                    let a11 = eu.dot(eu);
                    let a12 = eu.dot(ev);
                    let a22 = ev.dot(ev);
                    let determinant = a11 * a22 - a12 * a12;
                    if !(determinant.is_finite() && determinant > 1.0e-12) {
                        return Err(FilletError::VertexBlendUnsupported);
                    }
                    let b1 = delta.dot(eu);
                    let b2 = delta.dot(ev);
                    let cu = (b1 * a22 - b2 * a12) / determinant;
                    let cv = (a11 * b2 - a12 * b1) / determinant;
                    let control = p_from + eu * cu;
                    let control_other = p_to - ev * cv;
                    if control.distance(control_other)
                        > 1.0e-6 * control.to_vec().magnitude().max(1.0)
                    {
                        return Err(failed("setback connector control"));
                    }
                    let curve = NurbsCurve::new(BsplineCurve::new(
                        KnotVector::bezier_knot(2),
                        vec![
                            homogeneous(p_from, 1.0),
                            homogeneous(control, 1.0),
                            homogeneous(p_to, 1.0),
                        ],
                    ));
                    connectors[f] = Some(make_curve_edge(
                        &from,
                        &to,
                        curve,
                        "setback connector curve",
                    )?);
                }
            }
        }
        let mut arc_edges: [Option<Edge>; 3] = Default::default();
        let mut half_arcs: [[Option<Edge>; 2]; 3] = Default::default();
        let mut mid_vertices: [Option<Vertex>; 3] = Default::default();
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let center = seed.arc_centers[i];
            if seed.equal_radii {
                let sum = seed.normals[j] + seed.normals[k];
                let length = sum.magnitude();
                if !length.is_finite() || length <= TOLERANCE {
                    return Err(FilletError::VertexBlendUnsupported);
                }
                let mid_direction = sum / length;
                let mid_point = center + mid_direction * seed.radii[i];
                let mid = pool.vertex(mid_point);
                mid_vertices[i] = Some(mid.clone());
                let first =
                    rational_arc_curve(center, seed.radii[i], seed.normals[j], mid_direction);
                let second =
                    rational_arc_curve(center, seed.radii[i], mid_direction, seed.normals[k]);
                half_arcs[i][0] = Some(make_curve_edge(
                    &vertices[i][j],
                    &mid,
                    first,
                    "first half arc",
                )?);
                half_arcs[i][1] = Some(make_curve_edge(
                    &mid,
                    &vertices[i][k],
                    second,
                    "second half arc",
                )?);
            } else {
                let full =
                    rational_arc_curve(center, seed.radii[i], seed.normals[j], seed.normals[k]);
                arc_edges[i] = Some(make_curve_edge(
                    &vertices[i][j],
                    &vertices[i][k],
                    full,
                    "corner arc",
                )?);
            }
        }
        let center_vertex = pool.vertex(seed.center_point);
        let mut spokes: [Option<Edge>; 3] = Default::default();
        let mut spoke_curves: Vec<SpokeCurve> = Vec::with_capacity(3);
        if seed.equal_radii {
            let sphere_center = seed.arc_centers[0];
            let radius = seed.radii[0];
            for i in 0..3 {
                let mid = mid_vertices[i]
                    .as_ref()
                    .ok_or_else(|| failed("arc midpoint"))?;
                let cps = great_circle_arc_cps(
                    sphere_center,
                    radius,
                    mid.point(),
                    center_vertex.point(),
                )?;
                let start_normal = (mid.point() - sphere_center).normalize();
                if !start_normal.magnitude().is_finite() || start_normal.magnitude() <= TOLERANCE {
                    return Err(failed("spoke start normal"));
                }
                let curve =
                    NurbsCurve::new(BsplineCurve::new(KnotVector::bezier_knot(2), cps.to_vec()));
                spokes[i] = Some(make_curve_edge(mid, &center_vertex, curve, "patch spoke")?);
                spoke_curves.push(SpokeCurve {
                    cps,
                    start_normal,
                    end_normal: seed.center_normal,
                });
            }
        } else {
            for i in 0..3 {
                let j = (i + 1) % 3;
                let start = &vertices[i][j];
                let start_normal = seed.normals[j];
                let cps = spoke_curve_cps(
                    start.point(),
                    center_vertex.point(),
                    start_normal,
                    seed.center_normal,
                )?;
                let curve =
                    NurbsCurve::new(BsplineCurve::new(KnotVector::bezier_knot(2), cps.to_vec()));
                spokes[i] = Some(make_curve_edge(
                    start,
                    &center_vertex,
                    curve,
                    "patch spoke",
                )?);
                spoke_curves.push(SpokeCurve {
                    cps,
                    start_normal,
                    end_normal: seed.center_normal,
                });
            }
        }
        let spoke_curves: [SpokeCurve; 3] = spoke_curves
            .try_into()
            .map_err(|_| failed("spoke curves"))?;
        let mut patch_faces = Vec::new();
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let (loop_edges, surface) = if seed.equal_radii {
                let prev = k;
                let half_first = half_arcs[i][0]
                    .as_ref()
                    .ok_or_else(|| failed("first half arc"))?;
                let half_second = half_arcs[prev][1]
                    .as_ref()
                    .ok_or_else(|| failed("previous half arc"))?;
                let spoke_next = spokes[i].as_ref().ok_or_else(|| failed("spoke"))?;
                let spoke_prev = spokes[prev].as_ref().ok_or_else(|| failed("spoke"))?;
                let sphere_center = seed.arc_centers[0];
                let loop_edges = vec![
                    half_first.clone(),
                    spoke_next.clone(),
                    spoke_prev.inverse(),
                    half_second.clone(),
                ];
                let surface = spherical_patch(&loop_edges, sphere_center, seed.radii[0])?;
                (loop_edges, surface)
            } else {
                let arc = arc_edges[i].as_ref().ok_or_else(|| failed("corner arc"))?;
                let connector = connectors[k]
                    .as_ref()
                    .ok_or_else(|| failed("setback connector"))?;
                let spoke_current = spokes[i].as_ref().ok_or_else(|| failed("spoke"))?;
                let spoke_next = spokes[j].as_ref().ok_or_else(|| failed("next spoke"))?;
                let center_i = seed.arc_centers[i];
                let plane_normal = seed.normals[k];
                let spokes_ref = &spoke_curves;
                let bottom = move |_: f64, point: Point3| point - center_i;
                let right = move |_: f64, _: Point3| plane_normal;
                let top = move |t: f64, _: Point3| spokes_ref[j].normal_at(1.0 - t);
                let left = move |t: f64, _: Point3| spokes_ref[i].normal_at(t);
                let loop_edges = vec![
                    arc.clone(),
                    connector.clone(),
                    spoke_next.clone(),
                    spoke_current.inverse(),
                ];
                let plane_offset = plane_normal.dot(seed.vertex.point().to_vec());
                let surface = g1_patch(
                    &loop_edges,
                    [&bottom, &right, &top, &left],
                    Some((plane_normal, plane_offset)),
                )?;
                (loop_edges, surface)
            };
            let interior = seed.interior_point;
            let probe = |point: Point3| point - interior;
            patch_faces.push(make_oriented_face(
                loop_edges,
                surface,
                probe,
                "corner patch face",
            )?);
        }
        Ok(Self {
            seed,
            vertices,
            connectors,
            arc_edges,
            half_arcs,
            patch_faces,
        })
    }
}

/// Builds the quarter-circle rational quadratic control points from `start`
/// direction to `end` direction around `center` at `radius`.
fn quarter_arc_control_points(
    center: Point3,
    radius: f64,
    start: Vector3,
    end: Vector3,
) -> Vec<Vector4> {
    let start = start.normalize();
    let end = end.normalize();
    let dot = start.dot(end).clamp(-1.0, 1.0);
    let half_weight = ((1.0 + dot) * 0.5).sqrt();
    let tangent = center + (start + end) * (radius / (1.0 + dot));
    let p0 = center + start * radius;
    let p1 = center + end * radius;
    vec![
        Vector4::new(p0.x, p0.y, p0.z, 1.0),
        Vector4::new(
            tangent.x * half_weight,
            tangent.y * half_weight,
            tangent.z * half_weight,
            half_weight,
        ),
        Vector4::new(p1.x, p1.y, p1.z, 1.0),
    ]
}

pub(super) fn rational_arc_curve(
    center: Point3,
    radius: f64,
    start: Vector3,
    end: Vector3,
) -> NurbsCurve<Vector4> {
    let cps = quarter_arc_control_points(center, radius, start, end);
    NurbsCurve::new(BsplineCurve::new(KnotVector::bezier_knot(2), cps))
}

fn line_curve(from: Point3, to: Point3) -> NurbsCurve<Vector4> {
    NurbsCurve::new(BsplineCurve::new(
        KnotVector::bezier_knot(1),
        vec![
            Vector4::new(from.x, from.y, from.z, 1.0),
            Vector4::new(to.x, to.y, to.z, 1.0),
        ],
    ))
}

fn make_line_edge(from: &Vertex, to: &Vertex, context: &'static str) -> Result<Edge> {
    let curve = line_curve(from.point(), to.point());
    make_curve_edge(from, to, curve, context)
}

pub(super) fn make_curve_edge(
    from: &Vertex,
    to: &Vertex,
    curve: NurbsCurve<Vector4>,
    context: &'static str,
) -> Result<Edge> {
    consistent_edge(from, to, Curve::NurbsCurve(curve)).ok_or(failed(context))
}

/// Builds a rational cylinder strip from an arc control polygon at station S,
/// translating the second row by `axis_delta` along the edge.
fn cylinder_surface(arc_cps_at_start: &[Vector4], axis_delta: Vector3) -> NurbsSurface<Vector4> {
    let row0 = arc_cps_at_start.to_vec();
    let row1 = arc_cps_at_start
        .iter()
        .map(|cp| {
            Vector4::new(
                cp.x + axis_delta.x * cp.w,
                cp.y + axis_delta.y * cp.w,
                cp.z + axis_delta.z * cp.w,
                cp.w,
            )
        })
        .collect();
    let surface = BsplineSurface::new(
        (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
        vec![row0, row1],
    );
    NurbsSurface::new(surface)
}

fn edge_rational_curve(edge: &Edge) -> Result<BsplineCurve<Vector4>> {
    match edge.oriented_curve() {
        Curve::NurbsCurve(curve) => Ok(curve.into()),
        _ => Err(failed("blend edge is not a rational NURBS curve")),
    }
}

/// Rational quadratic control points of the great-circle arc on the sphere
/// `(center, radius)` from `start` to `end`.
pub(super) fn great_circle_arc_cps(
    center: Point3,
    radius: f64,
    start: Point3,
    end: Point3,
) -> Result<[Vector4; 3]> {
    let a = (start - center) / radius;
    let b = (end - center) / radius;
    let dot = a.dot(b).clamp(-1.0, 1.0);
    if !dot.is_finite() || dot <= -1.0 + 1.0e-9 || !radius.is_finite() || radius <= TOLERANCE {
        return Err(failed("degenerate sphere arc"));
    }
    let tangent = center + (a + b) * (radius / (1.0 + dot));
    let weight = ((1.0 + dot) * 0.5).sqrt();
    Ok([
        homogeneous(start, 1.0),
        homogeneous(tangent, weight),
        homogeneous(end, 1.0),
    ])
}

/// Rational quadratic control points of a spoke from `start` to `end` whose
/// tangent at `start` lies in both carrier tangent planes and whose tangent at
/// `end` is perpendicular to `end_normal`.
fn spoke_curve_cps(
    start: Point3,
    end: Point3,
    start_normal: Vector3,
    end_normal: Vector3,
) -> Result<[Vector4; 3]> {
    let n1 = start_normal.normalize();
    let n2 = end_normal.normalize();
    let d1 = start.to_vec().dot(n1);
    let d2 = end.to_vec().dot(n2);
    let coupling = n1.dot(n2);
    let denominator = 1.0 - coupling * coupling;
    if !(denominator.is_finite() && denominator > 1.0e-9) {
        return Err(failed("degenerate spoke tangent planes"));
    }
    let base =
        n1 * ((d1 - d2 * coupling) / denominator) + n2 * ((d2 - d1 * coupling) / denominator);
    let axis = n1.cross(n2);
    let axis_length = axis.magnitude();
    if !(axis_length.is_finite() && axis_length > TOLERANCE) {
        return Err(failed("degenerate spoke axis"));
    }
    let axis = axis / axis_length;
    let midpoint = (start.to_vec() + end.to_vec()) * 0.5;
    let control = base + axis * (midpoint - base).dot(axis);
    let control_point = Point3::new(control.x, control.y, control.z);
    Ok([
        homogeneous(start, 1.0),
        homogeneous(control_point, 1.0),
        homogeneous(end, 1.0),
    ])
}

fn binomial(degree: usize, index: usize) -> f64 {
    let mut value = 1.0;
    for step in 0..index {
        value = value * (degree - step) as f64 / (step + 1) as f64;
    }
    value
}

fn bernstein_basis(degree: usize, t: f64) -> Vec<f64> {
    let complement = 1.0 - t;
    (0..=degree)
        .map(|index| {
            binomial(degree, index)
                * t.powi(index as i32)
                * complement.powi((degree - index) as i32)
        })
        .collect()
}

fn evaluate_homogeneous(cps: &[Vector4], basis: &[f64]) -> Vector4 {
    cps.iter()
        .zip(basis)
        .fold(Vector4::new(0.0, 0.0, 0.0, 0.0), |sum, (cp, weight)| {
            sum + *cp * *weight
        })
}

/// Returns the exact degree-`degree` rational Bezier control points of an edge
/// curve, oriented as the edge. Both linear and rational quadratic edges are
/// degree-elevated in homogeneous coordinates without sampling.
fn edge_bezier_cps(edge: &Edge, degree: usize) -> Result<Vec<Vector4>> {
    let curve = edge_rational_curve(edge)?;
    let (knot_vector, mut cps) = curve.destruct();
    let curve_degree = knot_vector.len() - cps.len() - 1;
    if knot_vector.len() != 2 * curve_degree + 2 || cps.len() != curve_degree + 1 {
        return Err(failed("patch boundary edge is not a Bezier curve"));
    }
    if curve_degree > degree {
        return Err(failed("patch boundary degree exceeds patch degree"));
    }
    if cps.iter().any(|cp| !(cp.w.is_finite() && cp.w > TOLERANCE)) {
        return Err(failed("non-positive boundary weight"));
    }
    while cps.len() - 1 < degree {
        let current_degree = cps.len() - 1;
        let next_degree = current_degree + 1;
        let mut elevated = Vec::with_capacity(next_degree + 1);
        elevated.push(cps[0]);
        for index in 1..=current_degree {
            let alpha = index as f64 / next_degree as f64;
            elevated.push(cps[index - 1] * alpha + cps[index] * (1.0 - alpha));
        }
        elevated.push(cps[current_degree]);
        cps = elevated;
    }
    Ok(cps)
}

fn smooth_weight(weight: f64) -> f64 {
    if weight.is_finite() && weight > 0.05 {
        weight
    } else {
        1.0
    }
}

/// Solves `A (target + delta) = rhs` for the minimum-norm correction `delta`
/// using a one-sided Jacobi SVD. Directions not constrained by tangency (the
/// tangential derivative components) keep their smooth target; near-null
/// Bernstein modes are truncated to keep the control net well behaved.
fn solve_tangent_linear_system(
    mut columns: Vec<Vec<f64>>,
    rhs: &[f64],
    target: &[f64],
) -> Result<Vec<f64>> {
    let columns_count = columns.len();
    let rows = rhs.len();
    if columns_count == 0 || rows == 0 {
        return Err(failed("empty tangent fit"));
    }
    let mut residual = rhs.to_vec();
    for (column, target_value) in columns.iter().zip(target) {
        for (row, value) in column.iter().enumerate() {
            residual[row] -= value * target_value;
        }
    }
    let mut right_vectors: Vec<Vec<f64>> = (0..columns_count)
        .map(|index| {
            let mut basis = vec![0.0; columns_count];
            basis[index] = 1.0;
            basis
        })
        .collect();
    let dot =
        |left: &[f64], right: &[f64]| -> f64 { left.iter().zip(right).map(|(a, b)| a * b).sum() };
    for _sweep in 0..60 {
        let mut worst = 0.0_f64;
        for left in 0..columns_count {
            for right in (left + 1)..columns_count {
                let alpha = dot(&columns[left], &columns[left]);
                let beta = dot(&columns[right], &columns[right]);
                let gamma = dot(&columns[left], &columns[right]);
                let scale = (alpha * beta).sqrt();
                if !(scale.is_finite() && scale > 0.0) {
                    continue;
                }
                let correlation = gamma.abs() / scale;
                if correlation > worst {
                    worst = correlation;
                }
                if correlation <= 1.0e-14 {
                    continue;
                }
                // Orthogonal rotation `up' = c up - s uq`, `uq' = s up + c uq`
                // zeroes the cross term; choose the smaller root for stability.
                let zeta = (beta - alpha) / (2.0 * gamma);
                let root = (1.0 + zeta * zeta).sqrt();
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + root)
                } else {
                    -1.0 / (-zeta + root)
                };
                let cosine = 1.0 / (1.0 + t * t).sqrt();
                let sine = cosine * t;
                let (left_column, right_column) = {
                    let (head, tail) = columns.split_at_mut(right);
                    (&mut head[left], &mut tail[0])
                };
                for row in 0..rows {
                    let old_left = left_column[row];
                    let old_right = right_column[row];
                    left_column[row] = cosine * old_left - sine * old_right;
                    right_column[row] = sine * old_left + cosine * old_right;
                }
                let (left_vector, right_vector) = {
                    let (head, tail) = right_vectors.split_at_mut(right);
                    (&mut head[left], &mut tail[0])
                };
                for row in 0..columns_count {
                    let old_left = left_vector[row];
                    let old_right = right_vector[row];
                    left_vector[row] = cosine * old_left - sine * old_right;
                    right_vector[row] = sine * old_left + cosine * old_right;
                }
            }
        }
        if worst <= 1.0e-14 {
            break;
        }
    }
    let singular_values: Vec<f64> = columns
        .iter()
        .map(|column| dot(column, column).sqrt())
        .collect();
    let largest = singular_values.iter().copied().fold(0.0_f64, f64::max);
    if !(largest.is_finite() && largest > 1.0e-12) {
        return Err(failed("rank-zero tangent fit"));
    }
    // Bernstein collocation modes with tiny singular values are high-order
    // control oscillations: applying them to cancel a sampled residual would
    // require enormous control point excursions. Truncate them; the remaining
    // singular subspace still carries the carrier tangency.
    let cutoff = largest * 1.0e-3;
    let mut delta = vec![0.0; columns_count];
    for (index, &sigma) in singular_values.iter().enumerate() {
        if !(sigma.is_finite() && sigma > cutoff) {
            continue;
        }
        let projection = dot(&columns[index], &residual) / (sigma * sigma);
        let right_vector = &right_vectors[index];
        for (slot, value) in delta.iter_mut().enumerate() {
            *value += projection * right_vector[slot];
        }
    }
    Ok(target
        .iter()
        .zip(&delta)
        .map(|(base, correction)| base + correction)
        .collect())
}

/// Solves for the homogeneous control points adjacent to one patch boundary
/// so that the transverse derivative stays perpendicular to the adjacent
/// carrier normal along the whole boundary:
/// `n(t) . sum_i B_i(t) w_i (p_i - S(t)) = 0`.
fn solve_tangent_controls(
    boundary: &[Vector4],
    normal: &dyn Fn(f64, Point3) -> Vector3,
    known: &[(usize, Vector4)],
    unknowns: &[(usize, f64, Point3)],
    point_constraints: &[(usize, Vector3, f64)],
) -> Result<Vec<Vector4>> {
    let degree = boundary.len() - 1;
    let known_map: BTreeMap<usize, Vector4> = known.iter().copied().collect();
    let weight_map: BTreeMap<usize, f64> = unknowns
        .iter()
        .map(|&(index, weight, _)| (index, weight))
        .collect();
    let target_map: BTreeMap<usize, Point3> = unknowns
        .iter()
        .map(|&(index, _, target)| (index, target))
        .collect();
    let unknown_indices: Vec<usize> = weight_map.keys().copied().collect();
    let variable_count = unknown_indices.len() * 3;
    let tangency_rows = variable_count + 8;
    let rows = tangency_rows + point_constraints.len();
    let mut columns_data = vec![vec![0.0; rows]; variable_count];
    let mut rhs = vec![0.0; rows];
    for row in 0..tangency_rows {
        let angle = PI * (row as f64 + 0.5) / rows as f64;
        let t = 0.5 * (1.0 - angle.cos());
        let basis = bernstein_basis(degree, t);
        let boundary_homogeneous = evaluate_homogeneous(boundary, &basis);
        if !(boundary_homogeneous.w.is_finite() && boundary_homogeneous.w > TOLERANCE) {
            return Err(failed("boundary weight evaluation"));
        }
        let surface_point = dehomogenize(boundary_homogeneous);
        let normal_vector = normal(t, surface_point);
        let normal_length = normal_vector.magnitude();
        if !(normal_length.is_finite() && normal_length > TOLERANCE) {
            return Err(failed("degenerate boundary normal"));
        }
        let mut total_weight = 0.0;
        let mut known_sum = Vector3::zero();
        for (index, basis_value) in basis.iter().copied().enumerate() {
            let weight = if let Some(cp) = known_map.get(&index) {
                cp.w
            } else {
                *weight_map
                    .get(&index)
                    .ok_or_else(|| failed("missing tangent control weight"))?
            };
            let coefficient = basis_value * weight;
            total_weight += coefficient;
            if let Some(cp) = known_map.get(&index) {
                known_sum += dehomogenize(*cp).to_vec() * coefficient;
            }
        }
        for (slot, &index) in unknown_indices.iter().enumerate() {
            let weight = weight_map[&index];
            let factor = basis[index] * weight;
            columns_data[3 * slot][row] = factor * normal_vector.x;
            columns_data[3 * slot + 1][row] = factor * normal_vector.y;
            columns_data[3 * slot + 2][row] = factor * normal_vector.z;
        }
        rhs[row] = normal_vector.dot(surface_point.to_vec() * total_weight - known_sum);
    }
    for (constraint_index, &(cp_index, constraint_normal, constraint_offset)) in
        point_constraints.iter().enumerate()
    {
        let slot = unknown_indices
            .iter()
            .position(|&index| index == cp_index)
            .ok_or_else(|| failed("point constraint on fixed control"))?;
        let row = tangency_rows + constraint_index;
        columns_data[3 * slot][row] = constraint_normal.x;
        columns_data[3 * slot + 1][row] = constraint_normal.y;
        columns_data[3 * slot + 2][row] = constraint_normal.z;
        rhs[row] = constraint_offset;
    }
    let mut target = vec![0.0; variable_count];
    for (slot, &index) in unknown_indices.iter().enumerate() {
        let point = target_map
            .get(&index)
            .ok_or_else(|| failed("missing tangent control target"))?;
        target[3 * slot] = point.x;
        target[3 * slot + 1] = point.y;
        target[3 * slot + 2] = point.z;
    }
    let solution = solve_tangent_linear_system(columns_data, &rhs, &target)?;
    let mut result = vec![Vector4::new(0.0, 0.0, 0.0, 1.0); degree + 1];
    for (&index, cp) in &known_map {
        result[index] = *cp;
    }
    for (slot, &index) in unknown_indices.iter().enumerate() {
        let position = Vector3::new(
            solution[3 * slot],
            solution[3 * slot + 1],
            solution[3 * slot + 2],
        );
        let weight = weight_map[&index];
        result[index] = Vector4::new(
            position.x * weight,
            position.y * weight,
            position.z * weight,
            weight,
        );
    }
    Ok(result)
}

fn corner_close(a: Vector4, b: Vector4, scale: f64) -> bool {
    (dehomogenize(a) - dehomogenize(b)).magnitude() <= 1.0e-6 * scale.max(1.0)
        && (a.w - b.w).abs() <= 1.0e-6
}

/// Multiplies two degree-(2, 2) Bernstein scalar nets into an exact
/// degree-(4, 4) net.
fn mul_bernstein_2x2(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 5]; 5] {
    const B2: [f64; 3] = [1.0, 2.0, 1.0];
    const B4: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
    let mut out = [[0.0_f64; 5]; 5];
    for i1 in 0..3 {
        for i2 in 0..3 {
            let fi = (B2[i1] * B2[i2]) / B4[i1 + i2];
            for j1 in 0..3 {
                for j2 in 0..3 {
                    let fj = (B2[j1] * B2[j2]) / B4[j1 + j2];
                    out[i1 + i2][j1 + j2] += fi * fj * a[i1][j1] * b[i2][j2];
                }
            }
        }
    }
    out
}

/// Projects a 3D homogeneous rational control point onto the stereographic
/// plane of `(center, radius)` with pole `+e3`.
fn stereographic_planar_cp(
    cp: Vector4,
    center: Point3,
    radius: f64,
    e1: Vector3,
    e2: Vector3,
    e3: Vector3,
) -> Result<[f64; 3]> {
    if !(cp.w.is_finite() && cp.w > TOLERANCE) {
        return Err(failed("spherical patch boundary weight"));
    }
    let rel = Vector3::new(
        cp.x - center.x * cp.w,
        cp.y - center.y * cp.w,
        cp.z - center.z * cp.w,
    );
    let x = rel.dot(e1);
    let y = rel.dot(e2);
    let w = radius * cp.w + rel.dot(e3);
    if !(x.is_finite() && y.is_finite() && w.is_finite() && w > TOLERANCE * radius.max(1.0)) {
        return Err(failed("spherical patch stereographic weight"));
    }
    Ok([x, y, w])
}

fn planar_homogeneous_point(cp: [f64; 3]) -> Option<Point2> {
    let w = cp[2];
    (w.is_finite() && w > TOLERANCE).then(|| Point2::new(cp[0] / w, cp[1] / w))
}

/// Rescales one boundary curve so its control point `index` matches `target`
/// projectively, returning an error when the shared corner does not agree.
fn rescale_boundary_corner(cps: &mut [[f64; 3]; 3], index: usize, target: [f64; 3]) -> Result<()> {
    let source_w = cps[index][2];
    if !(source_w.is_finite() && source_w > TOLERANCE) {
        return Err(failed("spherical patch boundary corner weight"));
    }
    let scale = target[2] / source_w;
    if !(scale.is_finite() && scale > TOLERANCE) {
        return Err(failed("spherical patch boundary corner scale"));
    }
    for cp in cps.iter_mut() {
        for value in cp.iter_mut() {
            *value *= scale;
        }
    }
    let tolerance = 1.0e-7 * target[2].abs().max(1.0e-12);
    let candidate = cps[index];
    if candidate
        .iter()
        .zip(target.iter())
        .any(|(value, reference)| (*value - *reference).abs() > tolerance)
    {
        return Err(failed("spherical patch boundary corners"));
    }
    Ok(())
}

fn planar_quadratic_mid(cps: &[[f64; 3]; 3]) -> Option<Point2> {
    let mixed = [
        0.25 * cps[0][0] + 0.5 * cps[1][0] + 0.25 * cps[2][0],
        0.25 * cps[0][1] + 0.5 * cps[1][1] + 0.25 * cps[2][1],
        0.25 * cps[0][2] + 0.5 * cps[1][2] + 0.25 * cps[2][2],
    ];
    planar_homogeneous_point(mixed)
}

/// Builds an exact rational spherical patch for an equal-radius corner.
///
/// The four boundary curves are exact rational quadratic arcs on the rolling-
/// ball sphere, elevated to the patch degree. Each boundary is mapped through
/// a stereographic projection centered on the patch into exact rational
/// quadratic planar arcs. A regular rational biquadratic planar Bezier patch
/// matching those four boundary arcs is then lifted through the inverse
/// stereographic projection, which is a quadratic rational identity: the
/// resulting degree-(4, 4) rational Bezier carrier lies exactly on the sphere
/// everywhere and matches every boundary arc without fitting error.
///
/// INVARIANT (WHY): The previous degree-7 least-squares spherical patch only
/// enforced the sphere equation at an interior sample grid, leaving ~0.02%
/// radial volume error on L-prism corners. The stereographic lift satisfies
/// `||P - center|| == radius` algebraically for every parameter value. Guarded
/// by `stage3a_hotfix_fillet_corner::analytic_spherical_corner_matrix`.
pub(super) fn spherical_patch(
    loop_edges: &[Edge],
    sphere_center: Point3,
    radius: f64,
) -> Result<NurbsSurface<Vector4>> {
    if loop_edges.len() != 4 {
        return Err(failed("spherical patch loop"));
    }
    if !(radius.is_finite() && radius > TOLERANCE) {
        return Err(failed("spherical patch radius"));
    }
    let mut raw_boundary: Vec<[Vector4; 3]> = Vec::with_capacity(4);
    for edge in loop_edges {
        let cps = edge_bezier_cps(edge, 2)?;
        let cps: [Vector4; 3] = cps
            .try_into()
            .map_err(|_| failed("spherical patch boundary degree"))?;
        raw_boundary.push(cps);
    }
    let mut direction_sum = Vector3::zero();
    for cps in &raw_boundary {
        for cp in cps {
            if !(cp.w.is_finite() && cp.w > TOLERANCE) {
                return Err(failed("spherical patch boundary weight"));
            }
            let point = dehomogenize(*cp);
            let rel = point - sphere_center;
            let length = rel.magnitude();
            if !(length.is_finite() && length > TOLERANCE) {
                return Err(failed("spherical patch boundary radius"));
            }
            direction_sum += rel / length;
        }
    }
    let direction_length = direction_sum.magnitude();
    if !(direction_length.is_finite() && direction_length > TOLERANCE) {
        return Err(failed("spherical patch projection axis"));
    }
    let e3 = direction_sum / direction_length;
    let seed = if e3.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = seed.cross(e3).normalize();
    let e2 = e3.cross(e1).normalize();
    if !(e1.magnitude().is_finite()
        && e2.magnitude().is_finite()
        && (e1.magnitude() - 1.0).abs() < 1.0e-6
        && (e2.magnitude() - 1.0).abs() < 1.0e-6)
    {
        return Err(failed("spherical patch frame"));
    }
    let project = |cps: &[Vector4; 3]| -> Result<[[f64; 3]; 3]> {
        let mut out = [[0.0_f64; 3]; 3];
        for (slot, cp) in cps.iter().enumerate() {
            out[slot] = stereographic_planar_cp(*cp, sphere_center, radius, e1, e2, e3)?;
        }
        Ok(out)
    };
    let bottom = project(&raw_boundary[0])?;
    let mut right = project(&raw_boundary[1])?;
    let raw_top = project(&raw_boundary[2])?;
    let mut top = [raw_top[2], raw_top[1], raw_top[0]];
    let raw_left = project(&raw_boundary[3])?;
    let mut left = [raw_left[2], raw_left[1], raw_left[0]];

    // Share projectively identical corner control points around the loop so
    // all four boundary rows agree exactly at the patch corners.
    rescale_boundary_corner(&mut right, 0, bottom[2])?;
    rescale_boundary_corner(&mut top, 2, right[2])?;
    rescale_boundary_corner(&mut left, 2, top[0])?;
    let corner_gap = left[0]
        .iter()
        .zip(bottom[0].iter())
        .map(|(value, reference)| (*value - *reference).abs())
        .fold(0.0_f64, f64::max);
    if corner_gap > 1.0e-7 * bottom[0][2].abs().max(1.0e-12) {
        return Err(failed("spherical patch boundary corners"));
    }

    let mut net = [[[0.0_f64; 3]; 3]; 3];
    for i in 0..3 {
        net[i][0] = bottom[i];
        net[i][2] = top[i];
    }
    net[0].copy_from_slice(&left);
    net[2].copy_from_slice(&right);
    let corner00 =
        planar_homogeneous_point(bottom[0]).ok_or_else(|| failed("spherical patch corner00"))?;
    let corner10 =
        planar_homogeneous_point(bottom[2]).ok_or_else(|| failed("spherical patch corner10"))?;
    let corner11 =
        planar_homogeneous_point(right[2]).ok_or_else(|| failed("spherical patch corner11"))?;
    let corner01 =
        planar_homogeneous_point(top[0]).ok_or_else(|| failed("spherical patch corner01"))?;
    let mid_bottom =
        planar_quadratic_mid(&bottom).ok_or_else(|| failed("spherical patch bottom midpoint"))?;
    let mid_right =
        planar_quadratic_mid(&right).ok_or_else(|| failed("spherical patch right midpoint"))?;
    let mid_top =
        planar_quadratic_mid(&top).ok_or_else(|| failed("spherical patch top midpoint"))?;
    let mid_left =
        planar_quadratic_mid(&left).ok_or_else(|| failed("spherical patch left midpoint"))?;
    let coons_x = 0.5 * (mid_bottom.x + mid_top.x + mid_left.x + mid_right.x)
        - 0.25 * (corner00.x + corner10.x + corner11.x + corner01.x);
    let coons_y = 0.5 * (mid_bottom.y + mid_top.y + mid_left.y + mid_right.y)
        - 0.25 * (corner00.y + corner10.y + corner11.y + corner01.y);
    if !(coons_x.is_finite() && coons_y.is_finite()) {
        return Err(failed("spherical patch planar center"));
    }
    let w11 = 0.25 * (bottom[1][2] + right[1][2] + top[1][2] + left[1][2]);
    if !(w11.is_finite() && w11 > TOLERANCE) {
        return Err(failed("spherical patch center weight"));
    }
    let basis = [0.25_f64, 0.5, 0.25];
    let mut fixed = [0.0_f64; 3];
    for i in 0..3 {
        for j in 0..3 {
            if i == 1 && j == 1 {
                continue;
            }
            let coefficient = basis[i] * basis[j];
            for k in 0..3 {
                fixed[k] += net[i][j][k] * coefficient;
            }
        }
    }
    let total_weight = fixed[2] + 0.25 * w11;
    if !(total_weight.is_finite() && total_weight > TOLERANCE) {
        return Err(failed("spherical patch total center weight"));
    }
    net[1][1] = [
        4.0 * (coons_x * total_weight - fixed[0]),
        4.0 * (coons_y * total_weight - fixed[1]),
        w11,
    ];
    if net.iter().flatten().any(|cp| {
        !(cp[0].is_finite() && cp[1].is_finite() && cp[2].is_finite() && cp[2] > TOLERANCE)
    }) {
        return Err(failed("spherical patch planar control net"));
    }

    let mut px = [[0.0_f64; 3]; 3];
    let mut py = [[0.0_f64; 3]; 3];
    let mut pw = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            px[i][j] = net[i][j][0];
            py[i][j] = net[i][j][1];
            pw[i][j] = net[i][j][2];
        }
    }
    let px_pw = mul_bernstein_2x2(&px, &pw);
    let py_pw = mul_bernstein_2x2(&py, &pw);
    let px2 = mul_bernstein_2x2(&px, &px);
    let py2 = mul_bernstein_2x2(&py, &py);
    let pw2 = mul_bernstein_2x2(&pw, &pw);
    let rows: Vec<Vec<Vector4>> = (0..5)
        .map(|i| {
            (0..5)
                .map(|j| {
                    let hx = 2.0 * radius * px_pw[i][j];
                    let hy = 2.0 * radius * py_pw[i][j];
                    let hz = radius * (pw2[i][j] - px2[i][j] - py2[i][j]);
                    let hw = pw2[i][j] + px2[i][j] + py2[i][j];
                    if !(hx.is_finite()
                        && hy.is_finite()
                        && hz.is_finite()
                        && hw.is_finite()
                        && hw > TOLERANCE)
                    {
                        return Vector4::new(f64::NAN, f64::NAN, f64::NAN, hw);
                    }
                    let p = sphere_center.to_vec() * hw + e1 * hx + e2 * hy + e3 * hz;
                    Vector4::new(p.x, p.y, p.z, hw)
                })
                .collect()
        })
        .collect();
    if rows
        .iter()
        .flatten()
        .any(|cp| !(cp.x.is_finite() && cp.y.is_finite() && cp.z.is_finite() && cp.w > TOLERANCE))
    {
        return Err(failed("spherical patch lifted control net"));
    }
    let knot_vector = KnotVector::bezier_knot(4);
    let surface = BsplineSurface::new((knot_vector.clone(), knot_vector), rows);
    Ok(NurbsSurface::new(surface))
}

/// Builds a rational Bezier patch from a four-edge loop `Q0->Q1->Q2->Q3->Q0`
/// whose boundary rows are the exact rational edge curves and whose adjacent
/// control rows are tangent-matched to the carriers in `normals` (ordered
/// bottom, right, top, left).
fn g1_patch(
    loop_edges: &[Edge],
    normals: [&dyn Fn(f64, Point3) -> Vector3; 4],
    plane: Option<(Vector3, f64)>,
) -> Result<NurbsSurface<Vector4>> {
    if loop_edges.len() != 4 {
        return Err(failed("patch loop"));
    }
    let degree = PATCH_DEGREE;
    let bottom = edge_bezier_cps(&loop_edges[0], degree)?;
    let right = edge_bezier_cps(&loop_edges[1], degree)?;
    let mut top = edge_bezier_cps(&loop_edges[2], degree)?;
    top.reverse();
    let mut left = edge_bezier_cps(&loop_edges[3], degree)?;
    left.reverse();
    let scale = bottom
        .iter()
        .chain(right.iter())
        .chain(top.iter())
        .chain(left.iter())
        .map(|cp| dehomogenize(*cp).to_vec().magnitude())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    if !corner_close(bottom[0], left[0], scale)
        || !corner_close(bottom[degree], right[0], scale)
        || !corner_close(top[degree], right[degree], scale)
        || !corner_close(top[0], left[degree], scale)
    {
        return Err(failed("patch boundary corners do not meet"));
    }
    let corner00 = bottom[0];
    let corner10 = bottom[degree];
    let corner01 = top[0];
    let corner11 = top[degree];
    let mut net = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); degree + 1]; degree + 1];
    for (b, row) in net.iter_mut().enumerate() {
        let v = b as f64 / degree as f64;
        for (a, slot) in row.iter_mut().enumerate() {
            let u = a as f64 / degree as f64;
            let bilinear_corner = corner00 * ((1.0 - u) * (1.0 - v))
                + corner10 * (u * (1.0 - v))
                + corner01 * ((1.0 - u) * v)
                + corner11 * (u * v);
            *slot = bottom[a] * (1.0 - v) + top[a] * v + left[b] * (1.0 - u) + right[b] * u
                - bilinear_corner;
        }
    }
    net[0].clone_from_slice(&bottom);
    net[degree].clone_from_slice(&top);
    for (row, (&left_cp, &right_cp)) in net.iter_mut().zip(left.iter().zip(right.iter())) {
        row[0] = left_cp;
        row[degree] = right_cp;
    }
    // A plane boundary requires every adjacent control point (all Bernstein
    // coefficients of the transverse derivative) to lie in the plane, so the
    // corner-adjacent control points shared with the row solves carry the
    // same point constraint.
    let row_constraints: Vec<(usize, Vector3, f64)> = match plane {
        Some((normal, offset)) => vec![(degree - 1, normal, offset)],
        None => Vec::new(),
    };
    let none_constraints: Vec<(usize, Vector3, f64)> = Vec::new();
    // Bottom adjacent row (v = 1/degree).
    let bottom_unknown: Vec<(usize, f64, Point3)> = (1..degree)
        .map(|a| (a, smooth_weight(net[1][a].w), dehomogenize(net[1][a])))
        .collect();
    let bottom_row = solve_tangent_controls(
        &bottom,
        normals[0],
        &[(0, left[1]), (degree, right[1])],
        &bottom_unknown,
        &row_constraints,
    )?;
    net[1].clone_from_slice(&bottom_row);
    // Top adjacent row (v = (degree-1)/degree).
    let top_unknown: Vec<(usize, f64, Point3)> = (1..degree)
        .map(|a| {
            (
                a,
                smooth_weight(net[degree - 1][a].w),
                dehomogenize(net[degree - 1][a]),
            )
        })
        .collect();
    let top_row = solve_tangent_controls(
        &top,
        normals[2],
        &[(0, left[degree - 1]), (degree, right[degree - 1])],
        &top_unknown,
        &row_constraints,
    )?;
    net[degree - 1].clone_from_slice(&top_row);
    // Left adjacent column (u = 1/degree).
    let left_unknown: Vec<(usize, f64, Point3)> = (2..=degree - 2)
        .map(|b| (b, smooth_weight(net[b][1].w), dehomogenize(net[b][1])))
        .collect();
    let left_column = solve_tangent_controls(
        &left,
        normals[3],
        &[
            (0, net[0][1]),
            (1, net[1][1]),
            (degree - 1, net[degree - 1][1]),
            (degree, net[degree][1]),
        ],
        &left_unknown,
        &none_constraints,
    )?;
    for (b, row) in net.iter_mut().enumerate().take(degree - 1).skip(2) {
        row[1] = left_column[b];
    }
    // Right adjacent column (u = (degree-1)/degree).
    if let Some((plane_normal, plane_offset)) = plane {
        let squared = plane_normal.magnitude2();
        if !(squared.is_finite() && squared > TOLERANCE) {
            return Err(failed("degenerate plane constraint"));
        }
        for row in net.iter_mut() {
            let cp = row[degree - 1];
            let point = dehomogenize(cp);
            let normal_offset = (point.to_vec().dot(plane_normal) - plane_offset) / squared;
            let fixed = Point3::new(
                point.x - plane_normal.x * normal_offset,
                point.y - plane_normal.y * normal_offset,
                point.z - plane_normal.z * normal_offset,
            );
            let weight = if cp.w.is_finite() && cp.w > 0.05 {
                cp.w
            } else {
                1.0
            };
            row[degree - 1] =
                Vector4::new(fixed.x * weight, fixed.y * weight, fixed.z * weight, weight);
        }
    } else {
        let right_unknown: Vec<(usize, f64, Point3)> = (2..=degree - 2)
            .map(|b| {
                (
                    b,
                    smooth_weight(net[b][degree - 1].w),
                    dehomogenize(net[b][degree - 1]),
                )
            })
            .collect();
        let right_column = solve_tangent_controls(
            &right,
            normals[1],
            &[
                (0, net[0][degree - 1]),
                (1, net[1][degree - 1]),
                (degree - 1, net[degree - 1][degree - 1]),
                (degree, net[degree][degree - 1]),
            ],
            &right_unknown,
            &none_constraints,
        )?;
        for (b, row) in net.iter_mut().enumerate().take(degree - 1).skip(2) {
            row[degree - 1] = right_column[b];
        }
    }
    if net
        .iter()
        .flatten()
        .any(|cp| !(cp.w.is_finite() && cp.w > TOLERANCE))
    {
        return Err(failed("non-positive fitted patch weight"));
    }
    let knot_vector = KnotVector::bezier_knot(degree);
    // `BsplineSurface` indexes control points as `[u][v]`; `net` is stored
    // as `[b][a]` with `b` the v-index, so transpose when handing it over.
    let control_points: Vec<Vec<Vector4>> = (0..=degree)
        .map(|a| (0..=degree).map(|b| net[b][a]).collect())
        .collect();
    let surface = BsplineSurface::new((knot_vector.clone(), knot_vector), control_points);
    Ok(NurbsSurface::new(surface))
}

/// Builds a face from an outward surface and a boundary loop.
///
/// The surface is swapped if its normal disagrees with `outward_probe` at the
/// parameter centre, then the loop is reversed when its winding disagrees.
pub(super) fn make_oriented_face(
    mut loop_edges: Vec<Edge>,
    mut surface: NurbsSurface<Vector4>,
    outward_probe: impl Fn(Point3) -> Vector3,
    context: &'static str,
) -> Result<Face> {
    let (u0, u1) = surface.range_tuple().0;
    let (v0, v1) = surface.range_tuple().1;
    let center_u = (u0 + u1) * 0.5;
    let center_v = (v0 + v1) * 0.5;
    let sample = surface.subs(center_u, center_v);
    let mut normal = surface.normal(center_u, center_v).normalize();
    if normal.dot(outward_probe(sample)) < 0.0 {
        surface.invert();
        let (u0, u1) = surface.range_tuple().0;
        let (v0, v1) = surface.range_tuple().1;
        normal = surface.normal((u0 + u1) * 0.5, (v0 + v1) * 0.5).normalize();
    }
    let mut newell = Vector3::zero();
    let mut points = Vec::new();
    for edge in &loop_edges {
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        for k in 0..=2 {
            let t = t0 + (t1 - t0) * k as f64 / 2.0;
            points.push(curve.subs(t));
        }
    }
    for i in 0..points.len() {
        let a = points[i].to_vec();
        let b = points[(i + 1) % points.len()].to_vec();
        newell += a.cross(b);
    }
    if newell.dot(normal) < 0.0 {
        loop_edges.reverse();
        loop_edges.iter_mut().for_each(|edge| {
            edge.invert();
        });
    }
    if loop_edges.is_empty() {
        return Err(failed(context));
    }
    let wire: Wire = loop_edges.into();
    Face::try_new(vec![wire], surface).map_err(|_| failed(context))
}

/// Rebuilds a face's wires through an edge replacement map, closing gaps with
/// the supplied replacement edges (for the setback connector and end arc).
fn rebuild_face(
    face: &Face,
    gap_edges: &[Edge],
    map: impl Fn(&Edge) -> Result<Edge>,
) -> Result<Face> {
    let mut new_wires: Vec<Wire> = Vec::new();
    for wire in face.boundaries() {
        let edges: Vec<Edge> = wire.edge_iter().map(&map).collect::<Result<Vec<_>>>()?;
        if edges.is_empty() {
            return Err(failed("empty boundary wire"));
        }
        let mut with_gaps = Vec::with_capacity(edges.len() + 2);
        let n = edges.len();
        for i in 0..n {
            let current = &edges[i];
            with_gaps.push(current.clone());
            let mut current_id = current.back().id();
            let next_start_id = edges[(i + 1) % n].front().id();
            if current_id != next_start_id {
                let mut used = vec![false; gap_edges.len()];
                let mut steps = 0usize;
                while current_id != next_start_id {
                    if steps > gap_edges.len() {
                        return Err(failed("unmatched vertex blend gap"));
                    }
                    let mut found = None;
                    for (index, gap) in gap_edges.iter().enumerate() {
                        if used[index] {
                            continue;
                        }
                        if gap.front().id() == current_id {
                            found = Some((index, gap.clone()));
                            break;
                        }
                        if gap.back().id() == current_id {
                            found = Some((index, gap.inverse()));
                            break;
                        }
                    }
                    let Some((index, next)) = found else {
                        return Err(failed("unmatched vertex blend gap"));
                    };
                    used[index] = true;
                    current_id = next.back().id();
                    with_gaps.push(next);
                    steps += 1;
                }
            }
        }
        new_wires.push(Wire::from(with_gaps));
    }
    Face::try_new(new_wires, face.oriented_surface()).map_err(|_| failed("rebuilt face"))
}

/// Vertex pool merging vertices that coincide within a small tolerance, so
/// that the equal-radius corner's tangent points are shared.
struct VertexPool {
    points: Vec<Point3>,
    vertices: Vec<Vertex>,
    tolerance: f64,
}

impl VertexPool {
    fn new(origin: Point3) -> Self {
        let tolerance = MERGE_TOLERANCE * origin.to_vec().magnitude().max(1.0);
        Self {
            points: Vec::new(),
            vertices: Vec::new(),
            tolerance,
        }
    }

    fn vertex(&mut self, point: Point3) -> Vertex {
        if let Some(index) = self
            .points
            .iter()
            .position(|known| (*known - point).magnitude() <= self.tolerance)
        {
            return self.vertices[index].clone();
        }
        let vertex = Vertex::new(point);
        self.points.push(point);
        self.vertices.push(vertex.clone());
        vertex
    }
}

fn build_face_map(shell: &Shell) -> std::collections::HashMap<EdgeId, Vec<usize>> {
    let mut map: std::collections::HashMap<EdgeId, Vec<usize>> = std::collections::HashMap::new();
    shell.iter().enumerate().for_each(|(face_index, face)| {
        face.edge_iter().for_each(|edge| {
            let entry = map.entry(edge.id()).or_default();
            if !entry.contains(&face_index) {
                entry.push(face_index);
            }
        });
    });
    map
}

fn build_vertex_faces(shell: &Shell) -> std::collections::HashMap<VertexId, Vec<usize>> {
    let mut map: std::collections::HashMap<VertexId, Vec<usize>> = std::collections::HashMap::new();
    shell.iter().enumerate().for_each(|(face_index, face)| {
        face.edge_iter().for_each(|edge| {
            let (front, back) = edge.ends();
            for vertex in [front, back] {
                let entry = map.entry(vertex.id()).or_default();
                if !entry.contains(&face_index) {
                    entry.push(face_index);
                }
            }
        });
    });
    map
}

/// Finds the outward unit normal of a planar face through `point`.
fn planar_outward_normal(face: &Face, point: Point3) -> Result<Vector3> {
    let surface = face.oriented_surface();
    let (u, v) = surface
        .search_nearest_parameter(point, None, 100)
        .or_else(|| surface.search_parameter(point, None, 100))
        .ok_or_else(|| failed("planar face parameter"))?;
    let (u0, u1) = surface.range_tuple().0;
    let (v0, v1) = surface.range_tuple().1;
    let du = ((u1 - u0) * 1.0e-4).max(1.0e-6);
    let dv = ((v1 - v0) * 1.0e-4).max(1.0e-6);
    let ua = (u - du).max(u0);
    let ub = (u + du).min(u1);
    let va = (v - dv).max(v0);
    let vb = (v + dv).min(v1);
    if (ub - ua).abs() <= TOLERANCE || (vb - va).abs() <= TOLERANCE {
        return Err(failed("degenerate planar parameter"));
    }
    let uder = (surface.subs(ub, v) - surface.subs(ua, v)) / (ub - ua);
    let vder = (surface.subs(u, vb) - surface.subs(u, va)) / (vb - va);
    let normal = uder.cross(vder);
    let magnitude = normal.magnitude();
    if !magnitude.is_finite() || magnitude <= TOLERANCE {
        return Err(failed("degenerate planar normal"));
    }
    let normal = normal / magnitude;
    if !surface_point_is_planar(&surface, point, normal) {
        return Err(FilletError::VertexBlendUnsupported);
    }
    Ok(normal)
}

fn surface_point_is_planar(
    surface: &NurbsSurface<Vector4>,
    origin: Point3,
    normal: Vector3,
) -> bool {
    let (u0, u1) = surface.range_tuple().0;
    let (v0, v1) = surface.range_tuple().1;
    for iu in 0..=4 {
        for iv in 0..=4 {
            let u = u0 + (u1 - u0) * iu as f64 / 4.0;
            let v = v0 + (v1 - v0) * iv as f64 / 4.0;
            let p = surface.subs(u, v);
            if normal.dot(p - origin).abs() > PLANAR_TOLERANCE * (u1 - u0).max(v1 - v0).max(1.0) {
                return false;
            }
        }
    }
    true
}

fn all_vertices_on_plane(face: &Face, origin: Point3, normal: Vector3, length: f64) -> bool {
    face.edge_iter().all(|edge| {
        let (front, back) = edge.ends();
        let distance = normal.dot(front.point() - origin).abs();
        let distance_back = normal.dot(back.point() - origin).abs();
        distance <= PLANAR_TOLERANCE * length.max(1.0)
            && distance_back <= PLANAR_TOLERANCE * length.max(1.0)
    })
}

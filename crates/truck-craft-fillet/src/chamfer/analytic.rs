//! Analytic chamfer builders for straight-planar edges, coaxial circular
//! revolution edges (conical frustum), and general curved edges.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;
use truck_craft_traits::{BoundedCurve, BoundedSurface, ParametricCurve, ParametricSurface};

use super::{
    ChamferSpec, build_edge_face_map, line_nurbs_curve, planar_face_normal, quad_nurbs_surface,
};
use crate::error::FilletError;
use crate::types::{Curve, Edge, EdgeId, Face, Shell, Vertex, Wire, consistent_edge};

type Result<T> = std::result::Result<T, FilletError>;

const STRAIGHT_TOL: f64 = 1.0e-6;
const AXIS_TOL: f64 = 1.0e-5;
const MERIDIAN_TOL: f64 = 1.0e-10;

/// Dispatches single-edge chamfering by local edge/face geometry.
pub(super) fn chamfer_single_edge(
    shell: &mut Shell,
    edge_id: EdgeId,
    spec: ChamferSpec,
) -> Result<()> {
    let edge_face_map = build_edge_face_map(shell);
    let faces = edge_face_map
        .get(&edge_id)
        .ok_or(FilletError::EdgeNotFound)?;
    if faces.len() != 2 {
        return Err(FilletError::NonManifoldEdge(faces.len()));
    }
    let f1_idx = faces[0];
    let f2_idx = faces[1];

    let edge = shell[f1_idx]
        .edge_iter()
        .find(|e| e.id() == edge_id)
        .ok_or(FilletError::EdgeNotFound)?;

    if is_edge_straight(&edge)
        && let (Some((p1, n1)), Some((p2, n2))) = (
            planar_face_normal(&shell[f1_idx]),
            planar_face_normal(&shell[f2_idx]),
        )
        && planar_chamfer_neighborhood_is_straight(shell, f1_idx, f2_idx, &edge, &edge_face_map)
    {
        return chamfer_straight_planar(shell, f1_idx, f2_idx, &edge, (p1, n1), (p2, n2), spec);
    }

    if let Some(axis) = detect_coaxial_circle(shell, f1_idx, f2_idx, &edge) {
        let checkpoint = shell.clone();
        match chamfer_coaxial_revolution(shell, f1_idx, f2_idx, &edge, axis, spec) {
            Ok(()) => return Ok(()),
            Err(FilletError::GeometryFailed {
                context: "coaxial revolution chamfer requires pole-terminated meridians",
            }) => {
                *shell = checkpoint;
            }
            Err(err) => return Err(err),
        }
    }

    chamfer_general_trimmed(shell, f1_idx, f2_idx, &edge, spec)
}

/// Checks that all four edges adjacent to `edge` on `f1_idx`/`f2_idx` are
/// straight and both incident side faces (if present) are planar.
// INVARIANT (WHY): `chamfer_straight_planar` trims adjacent edges as straight
// lines and builds straight end caps; when a prior fillet left a curved arc
// neighbor or cylindrical side face at either endpoint, using the line trimmer
// detaches the arc from its curved carrier. Routing mixed/curved neighborhoods
// to `chamfer_general_trimmed` preserves curved arcs and side-face conformance.
// Guarded by `stage3a_fillet_acid::chained_fillet_then_micro_chamfer`.
fn planar_chamfer_neighborhood_is_straight(
    shell: &Shell,
    f1_idx: usize,
    f2_idx: usize,
    edge: &Edge,
    edge_face_map: &rustc_hash::FxHashMap<EdgeId, smallvec::SmallVec<[usize; 2]>>,
) -> bool {
    let Ok((f1_prev, f1_next)) = find_adjacent_edges(&shell[f1_idx], edge.id()) else {
        return false;
    };
    let Ok((f2_prev, f2_next)) = find_adjacent_edges(&shell[f2_idx], edge.id()) else {
        return false;
    };
    if !is_edge_straight(&f1_prev)
        || !is_edge_straight(&f1_next)
        || !is_edge_straight(&f2_prev)
        || !is_edge_straight(&f2_next)
    {
        return false;
    }
    let (v_front, v_back) = edge.ends();
    for vid in [v_front.id(), v_back.id()] {
        if let Some(side_idx) = find_side_face(shell, f1_idx, f2_idx, vid, edge_face_map)
            && planar_face_normal(&shell[side_idx]).is_none()
        {
            return false;
        }
    }
    true
}

/// Checks if an edge's oriented curve is a straight line segment.
pub(super) fn is_edge_straight(edge: &Edge) -> bool {
    let curve = edge.oriented_curve();
    let (front, back) = edge.ends();
    let chord = back.point() - front.point();
    let length = chord.magnitude();
    if !(length.is_finite() && length > TOLERANCE) {
        return false;
    }
    let dir = chord / length;
    let (t0, t1) = curve.range_tuple();
    (0..=8).all(|i| {
        let t = t0 + (t1 - t0) * i as f64 / 8.0;
        let p = curve.evaluate(t);
        let d = p - front.point();
        let off = d - dir * d.dot(dir);
        off.magnitude() <= STRAIGHT_TOL * length.max(1.0)
    })
}

/// Computes the two setback distances `(d1, d2)` on planar faces meeting along
/// a straight edge with outward unit normals `n1` and `n2`.
pub(super) fn planar_chamfer_distances(
    edge_dir: Vector3,
    n1: Vector3,
    n2: Vector3,
    spec: ChamferSpec,
) -> Result<(f64, f64)> {
    // In-plane unit vector on face 1 pointing away from the edge into face 1.
    let mut t1 = n1.cross(edge_dir);
    let len1 = t1.magnitude();
    if !(len1.is_finite() && len1 > TOLERANCE) {
        return Err(FilletError::GeometryFailed {
            context: "degenerate edge tangent on face 1",
        });
    }
    t1 /= len1;
    // Ensure t1 points into the side behind face 2 (negative n2 side for convex).
    if t1.dot(n2) > 0.0 {
        t1 = -t1;
    }

    let mut t2 = n2.cross(edge_dir);
    let len2 = t2.magnitude();
    if !(len2.is_finite() && len2 > TOLERANCE) {
        return Err(FilletError::GeometryFailed {
            context: "degenerate edge tangent on face 2",
        });
    }
    t2 /= len2;
    if t2.dot(n1) > 0.0 {
        t2 = -t2;
    }

    match spec {
        ChamferSpec::Symmetric(d) => Ok((d, d)),
        ChamferSpec::TwoDistances { d1, d2 } => Ok((d1, d2)),
        ChamferSpec::DistanceAngle {
            distance,
            angle_rad,
        } => {
            // Slanted chamfer direction from C1 = d1 * t1 into the solid at angle theta
            // to face 1's tangent plane: g = cos(theta) * (-t1) - sin(theta) * n1.
            let (sin_a, cos_a) = angle_rad.sin_cos();
            let g = -t1 * cos_a - n1 * sin_a;
            // Intersect C1 + u * g with face 2 plane (n2 . (x - p) = 0).
            let denom = n2.dot(g);
            if !denom.is_finite() || denom.abs() <= 1.0e-12 {
                return Err(FilletError::GeometryFailed {
                    context: "distance-angle chamfer plane is parallel to face 2",
                });
            }
            let c1 = t1 * distance;
            let u = -n2.dot(c1) / denom;
            if !u.is_finite() || u <= TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
            let c2 = c1 + g * u;
            let d2 = c2.dot(t2);
            if !d2.is_finite() || d2 <= TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
            Ok((distance, d2))
        }
    }
}

/// Computes the exact planar chamfer on a single straight edge shared by two planar faces.
fn chamfer_straight_planar(
    shell: &mut Shell,
    f1_idx: usize,
    f2_idx: usize,
    edge: &Edge,
    (_p1, n1): (Point3, Vector3),
    (_p2, n2): (Point3, Vector3),
    spec: ChamferSpec,
) -> Result<()> {
    let (v_front, v_back) = edge.ends();
    let p_front = v_front.point();
    let p_back = v_back.point();
    let chord = p_back - p_front;
    let edge_len = chord.magnitude();
    if !(edge_len.is_finite() && edge_len > TOLERANCE) {
        return Err(FilletError::DegenerateEdge);
    }
    let edge_dir = chord / edge_len;

    let (d1, d2) = planar_chamfer_distances(edge_dir, n1, n2, spec)?;

    // In-plane unit vectors pointing away from edge into F1 and F2.
    let mut t1 = n1.cross(edge_dir).normalize();
    if t1.dot(n2) > 0.0 {
        t1 = -t1;
    }
    let mut t2 = n2.cross(edge_dir).normalize();
    if t2.dot(n1) > 0.0 {
        t2 = -t2;
    }

    // Contact lines C1 on F1 and C2 on F2.
    let c1_front_pt = p_front + t1 * d1;
    let c1_back_pt = p_back + t1 * d1;
    let c2_front_pt = p_front + t2 * d2;
    let c2_back_pt = p_back + t2 * d2;

    // Validate adjacent edges on F1 and F2 can accommodate d1 and d2.
    let (f1_prev, f1_next) = find_adjacent_edges(&shell[f1_idx], edge.id())?;
    let (f2_prev, f2_next) = find_adjacent_edges(&shell[f2_idx], edge.id())?;

    let touches =
        |e: &Edge, vid: crate::types::VertexId| e.front().id() == vid || e.back().id() == vid;
    let (f1_front_edge, f1_back_edge) = if touches(&f1_prev, v_front.id()) {
        (f1_prev, f1_next)
    } else {
        (f1_next, f1_prev)
    };
    let (f2_front_edge, f2_back_edge) = if touches(&f2_prev, v_front.id()) {
        (f2_prev, f2_next)
    } else {
        (f2_next, f2_prev)
    };

    // Find side faces (if any) at v_front and v_back.
    let edge_face_map = build_edge_face_map(shell);
    let side_front_idx = find_side_face(shell, f1_idx, f2_idx, v_front.id(), &edge_face_map);
    let side_back_idx = find_side_face(shell, f1_idx, f2_idx, v_back.id(), &edge_face_map);

    // Intersect contact lines with actual adjacent edge lines for non-orthogonal faces.
    let c1_front_pt = trim_point_on_line_edge(&f1_front_edge, v_front.id(), c1_front_pt, edge_dir)?;
    let c1_back_pt = trim_point_on_line_edge(&f1_back_edge, v_back.id(), c1_back_pt, edge_dir)?;
    let c2_front_pt = trim_point_on_line_edge(&f2_front_edge, v_front.id(), c2_front_pt, edge_dir)?;
    let c2_back_pt = trim_point_on_line_edge(&f2_back_edge, v_back.id(), c2_back_pt, edge_dir)?;

    let v1_front = Vertex::new(c1_front_pt);
    let v1_back = Vertex::new(c1_back_pt);
    let v2_front = Vertex::new(c2_front_pt);
    let v2_back = Vertex::new(c2_back_pt);

    let new_f1_front = trim_line_edge(&f1_front_edge, v_front.id(), &v1_front)?;
    let new_f1_back = trim_line_edge(&f1_back_edge, v_back.id(), &v1_back)?;
    let new_f2_front = trim_line_edge(&f2_front_edge, v_front.id(), &v2_front)?;
    let new_f2_back = trim_line_edge(&f2_back_edge, v_back.id(), &v2_back)?;

    let c1_edge = consistent_edge(
        &v1_front,
        &v1_back,
        Curve::NurbsCurve(line_nurbs_curve(c1_front_pt, c1_back_pt)),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "create chamfer edge C1",
    })?;
    let c2_edge = consistent_edge(
        &v2_front,
        &v2_back,
        Curve::NurbsCurve(line_nurbs_curve(c2_front_pt, c2_back_pt)),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "create chamfer edge C2",
    })?;
    let end_front_edge = consistent_edge(
        &v1_front,
        &v2_front,
        Curve::NurbsCurve(line_nurbs_curve(c1_front_pt, c2_front_pt)),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "create chamfer front cap edge",
    })?;
    let end_back_edge = consistent_edge(
        &v1_back,
        &v2_back,
        Curve::NurbsCurve(line_nurbs_curve(c1_back_pt, c2_back_pt)),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "create chamfer back cap edge",
    })?;

    // Rebuild face 1 and face 2.
    let new_f1 = replace_edge_and_neighbors(
        &shell[f1_idx],
        edge.id(),
        &c1_edge,
        &f1_front_edge,
        &new_f1_front,
        &f1_back_edge,
        &new_f1_back,
    )?;
    let new_f2 = replace_edge_and_neighbors(
        &shell[f2_idx],
        edge.id(),
        &c2_edge,
        &f2_front_edge,
        &new_f2_front,
        &f2_back_edge,
        &new_f2_back,
    )?;

    // Build chamfer face oriented outward (normal agrees with -(t1 + t2) or n1 + n2).
    let mut chamfer_surface = quad_nurbs_surface(c1_front_pt, c1_back_pt, c2_back_pt, c2_front_pt);
    let expected_normal = (c1_back_pt - c1_front_pt).cross(c2_front_pt - c1_front_pt);
    let outward_hint = n1 + n2;
    let chamfer_loop = if expected_normal.dot(outward_hint) >= 0.0 {
        vec![
            c1_edge.clone(),
            end_back_edge.clone(),
            c2_edge.inverse(),
            end_front_edge.inverse(),
        ]
    } else {
        chamfer_surface.invert();
        vec![
            end_front_edge.clone(),
            c2_edge.clone(),
            end_back_edge.inverse(),
            c1_edge.inverse(),
        ]
    };
    let chamfer_face =
        Face::try_new(vec![Wire::from(chamfer_loop)], chamfer_surface).map_err(|_| {
            FilletError::GeometryFailed {
                context: "build chamfer face",
            }
        })?;

    // Update side faces if present.
    if let Some(si) = side_front_idx {
        let updated = update_side_face(
            &shell[si],
            v_front.id(),
            f1_front_edge.id(),
            &new_f1_front,
            f2_front_edge.id(),
            &new_f2_front,
            &end_front_edge,
        )?;
        shell[si] = updated;
    }
    if let Some(si) = side_back_idx {
        let updated = update_side_face(
            &shell[si],
            v_back.id(),
            f1_back_edge.id(),
            &new_f1_back,
            f2_back_edge.id(),
            &new_f2_back,
            &end_back_edge,
        )?;
        shell[si] = updated;
    }

    shell[f1_idx] = new_f1;
    shell[f2_idx] = new_f2;
    shell.push(chamfer_face);
    Ok(())
}

fn find_adjacent_edges(face: &Face, edge_id: EdgeId) -> Result<(Edge, Edge)> {
    for boundary in face.boundary_iters() {
        let edges: Vec<Edge> = boundary.collect();
        let n = edges.len();
        if let Some(pos) = edges.iter().position(|e| e.id() == edge_id) {
            return Ok((
                edges[(pos + n - 1) % n].clone(),
                edges[(pos + 1) % n].clone(),
            ));
        }
    }
    Err(FilletError::EdgeNotFound)
}

fn find_side_face(
    shell: &Shell,
    f1_idx: usize,
    f2_idx: usize,
    vertex_id: crate::types::VertexId,
    edge_face_map: &rustc_hash::FxHashMap<EdgeId, smallvec::SmallVec<[usize; 2]>>,
) -> Option<usize> {
    [f1_idx, f2_idx].into_iter().find_map(|fi| {
        shell[fi].edge_iter().find_map(|edge| {
            let (front, back) = edge.ends();
            if front.id() == vertex_id || back.id() == vertex_id {
                edge_face_map
                    .get(&edge.id())
                    .and_then(|faces| faces.iter().copied().find(|&f| f != f1_idx && f != f2_idx))
            } else {
                None
            }
        })
    })
}

/// Finds the intersection of an adjacent straight edge line with the line
/// `contact_pt + s * edge_dir` (projected into the plane of the edge).
fn trim_point_on_line_edge(
    adj: &Edge,
    shared_vid: crate::types::VertexId,
    contact_pt: Point3,
    edge_dir: Vector3,
) -> Result<Point3> {
    let (front, back) = adj.ends();
    let (p0, p1) = if front.id() == shared_vid {
        (front.point(), back.point())
    } else {
        (back.point(), front.point())
    };
    let d = p1 - p0;
    let len = d.magnitude();
    if !(len.is_finite() && len > TOLERANCE) {
        return Err(FilletError::DegenerateEdge);
    }
    let u = d / len;
    // Closest point on line p0 + t*u to line contact_pt + s*edge_dir.
    let w0 = p0 - contact_pt;
    let b = u.dot(edge_dir);
    let denom = 1.0 - b * b;
    let t = if denom.abs() <= 1.0e-12 {
        return Err(FilletError::GeometryFailed {
            context: "adjacent edge is parallel to chamfered edge",
        });
    } else {
        let e = edge_dir.dot(w0);
        let c = u.dot(w0);
        (b * e - c) / denom
    };
    let min_clear = (TOLERANCE * 1.0e-3 * len)
        .min(TOLERANCE * 0.5)
        .max(1.0e-12 * len.max(1.0));
    if !t.is_finite() || t <= min_clear || t >= len - min_clear {
        return Err(FilletError::DegenerateEdge);
    }
    Ok(p0 + u * t)
}

fn trim_line_edge(
    adj: &Edge,
    old_vid: crate::types::VertexId,
    new_vertex: &Vertex,
) -> Result<Edge> {
    let abs_front = adj.absolute_front();
    let abs_back = adj.absolute_back();
    let orig_len = abs_front.point().distance(abs_back.point());
    let min_clear = (TOLERANCE * 1.0e-3 * orig_len)
        .min(TOLERANCE * 0.5)
        .max(1.0e-12 * orig_len.max(1.0));
    let (new_front, new_back) = if abs_front.id() == old_vid {
        (new_vertex.clone(), abs_back.clone())
    } else if abs_back.id() == old_vid {
        (abs_front.clone(), new_vertex.clone())
    } else {
        return Err(FilletError::GeometryFailed {
            context: "vertex not found on adjacent edge",
        });
    };
    if new_front.point().distance(new_back.point()) <= min_clear {
        return Err(FilletError::DegenerateEdge);
    }
    let mut edge = Edge::try_new(
        &new_front,
        &new_back,
        Curve::NurbsCurve(line_nurbs_curve(new_front.point(), new_back.point())),
    )
    .map_err(|_| FilletError::GeometryFailed {
        context: "trim adjacent edge",
    })?;
    if !adj.orientation() {
        edge.invert();
    }
    Ok(edge)
}

fn orient_matching(edge: &Edge, start_id: crate::types::VertexId) -> Edge {
    if edge.front().id() == start_id {
        edge.clone()
    } else {
        edge.inverse()
    }
}

fn replace_edge_and_neighbors(
    face: &Face,
    old_edge_id: EdgeId,
    new_contact: &Edge,
    old_front: &Edge,
    new_front: &Edge,
    old_back: &Edge,
    new_back: &Edge,
) -> Result<Face> {
    let mut new_boundaries: Vec<Wire> = Vec::new();
    for boundary in face.boundaries() {
        let edges: Vec<Edge> = boundary.edge_iter().cloned().collect();
        if edges.iter().any(|e| e.id() == old_edge_id) {
            let mut updated: Vec<Edge> = edges
                .iter()
                .map(|e| {
                    if e.id() == old_front.id() {
                        if e.orientation() == new_front.orientation() {
                            new_front.clone()
                        } else {
                            new_front.inverse()
                        }
                    } else if e.id() == old_back.id() {
                        if e.orientation() == new_back.orientation() {
                            new_back.clone()
                        } else {
                            new_back.inverse()
                        }
                    } else if e.id() == old_edge_id {
                        new_contact.clone()
                    } else {
                        e.clone()
                    }
                })
                .collect();
            // Orient new_contact to bridge the previous edge's back to next edge's front.
            let n = updated.len();
            if let Some(pos) = edges.iter().position(|e| e.id() == old_edge_id) {
                let prev_back = updated[(pos + n - 1) % n].back().id();
                updated[pos] = orient_matching(new_contact, prev_back);
            }
            new_boundaries.push(Wire::from(updated));
        } else {
            new_boundaries.push(boundary.clone());
        }
    }
    Face::try_new(new_boundaries, face.oriented_surface()).map_err(|_| {
        FilletError::GeometryFailed {
            context: "rebuild chamfered adjacent face",
        }
    })
}

fn update_side_face(
    side: &Face,
    corner_vid: crate::types::VertexId,
    old_e1_id: EdgeId,
    new_e1: &Edge,
    old_e2_id: EdgeId,
    new_e2: &Edge,
    cap_edge: &Edge,
) -> Result<Face> {
    let mut new_boundaries: Vec<Wire> = Vec::new();
    for boundary in side.boundaries() {
        let orig: Vec<Edge> = boundary.edge_iter().cloned().collect();
        let n = orig.len();
        let touches_corner = orig.iter().any(|e| e.back().id() == corner_vid);
        if !touches_corner {
            new_boundaries.push(boundary.clone());
            continue;
        }
        let mut rebuilt: Vec<Edge> = Vec::with_capacity(n + 1);
        for e in &orig {
            let mapped = if e.id() == old_e1_id {
                let start = if e.front().id() == corner_vid {
                    if new_e1.front().id() == cap_edge.front().id()
                        || new_e1.front().id() == cap_edge.back().id()
                    {
                        new_e1.front().id()
                    } else {
                        new_e1.back().id()
                    }
                } else {
                    e.front().id()
                };
                orient_matching(new_e1, start)
            } else if e.id() == old_e2_id {
                let start = if e.front().id() == corner_vid {
                    if new_e2.front().id() == cap_edge.front().id()
                        || new_e2.front().id() == cap_edge.back().id()
                    {
                        new_e2.front().id()
                    } else {
                        new_e2.back().id()
                    }
                } else {
                    e.front().id()
                };
                orient_matching(new_e2, start)
            } else {
                e.clone()
            };
            rebuilt.push(mapped);
            if e.back().id() == corner_vid {
                let prev_end = rebuilt.last().map(|last| last.back().id());
                if let Some(end_id) = prev_end {
                    rebuilt.push(orient_matching(cap_edge, end_id));
                }
            }
        }
        new_boundaries.push(Wire::from(rebuilt));
    }
    Face::try_new(new_boundaries, side.oriented_surface()).map_err(|_| {
        FilletError::GeometryFailed {
            context: "update chamfer side face",
        }
    })
}

/// Symmetry axis `(origin, unit_dir)` of a coaxial circular revolution edge.
#[derive(Debug, Clone, Copy)]
struct RevolutionAxis {
    origin: Point3,
    dir: Vector3,
    radius: f64,
    z0: f64,
}

/// Meridian profile sample in cylindrical `(r, z)` coordinates around an axis.
#[derive(Debug, Clone, Copy)]
struct MeridianSample {
    r: f64,
    z: f64,
}

/// Analytic classification of a revolution surface meridian in `(r, z)`.
#[derive(Debug, Clone)]
enum MeridianKind {
    /// Straight meridian (cone, cylinder, or planar disk) from `start` to `end`.
    Line {
        start: (f64, f64),
        end: (f64, f64),
        dir: (f64, f64),
        length: f64,
    },
    /// Circular-arc meridian (sphere or torus) centered at `(rc, zc)` of radius `radius`.
    CircleArc {
        center: (f64, f64),
        radius: f64,
        theta_start: f64,
        theta_end: f64,
    },
    /// Fallback sampled polyline meridian.
    Polyline,
}

/// Parametric meridian extracted from a surface of revolution.
#[derive(Debug, Clone)]
struct MeridianProfile {
    samples: Vec<MeridianSample>,
    arc_lengths: Vec<f64>,
    rim_index: usize,
    total_length: f64,
    kind: MeridianKind,
}

fn fit_circle_2d(p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)) -> Option<((f64, f64), f64)> {
    let ax = p1.0 - p0.0;
    let ay = p1.1 - p0.1;
    let bx = p2.0 - p0.0;
    let by = p2.1 - p0.1;
    let det = 2.0 * (ax * by - ay * bx);
    if !det.is_finite() || det.abs() <= 1.0e-12 {
        return None;
    }
    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let cx = p0.0 + (by * a2 - ay * b2) / det;
    let cy = p0.1 + (ax * b2 - bx * a2) / det;
    let r = (p0.0 - cx).hypot(p0.1 - cy);
    if !(r.is_finite() && r > TOLERANCE) {
        return None;
    }
    Some(((cx, cy), r))
}

/// Multiplies two degree-(2, 2) Bernstein scalar nets into an exact degree-(4, 4) net.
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

/// Multiplies two degree-(1, 2) Bernstein scalar nets into an exact degree-(2, 4) net.
fn mul_bernstein_1x2(a: &[[f64; 3]; 2], b: &[[f64; 3]; 2]) -> [[f64; 5]; 3] {
    const B1: [f64; 2] = [1.0, 1.0];
    const B2: [f64; 3] = [1.0, 2.0, 1.0];
    const B4: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
    let mut out = [[0.0_f64; 5]; 3];
    for i1 in 0..2 {
        for i2 in 0..2 {
            let fi = (B1[i1] * B1[i2]) / B2[i1 + i2];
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

/// Builds a 5-patch butterfly (inner degree-(4,4) square + 4 degree-(2,4)
/// collars) exact pole-free spherical cap via inverse stereographic projection,
/// bounded by `ring_edges` with strictly non-singular Jacobians at every corner.
///
/// INVARIANT (WHY): A single biquadratic disk or stereographic spherical cap
/// patch has antiparallel boundary tangents (`du = -dv`, `du x dv = 0`) at all
/// four corners, causing `NurbsSurface::search_parameter` to fail
/// `is_geometric_consistent()` on the boundary ring curves. The 5-patch
/// butterfly decomposition keeps all corner angles in `[45 deg, 90 deg]` with
/// strictly non-singular Jacobians everywhere while preserving exact spherical
/// volume and surface area. Guarded by
/// `stage2g_2b_fillet_chamfer_roots::chamfer_cone_sphere_rim_matrix`.
fn build_butterfly_spherical_cap_faces(
    axis: RevolutionAxis,
    z_center: f64,
    sphere_radius: f64,
    (r_rim, z_rim): (f64, f64),
    pole_sign: f64,
    need_ring_fwd: bool,
    (v_ring, ring_edges): (&[Vertex; 4], &[Edge; 4]),
) -> Result<Vec<Face>> {
    let e3 = axis.dir;
    let seed = if e3.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = seed.cross(e3).normalize();
    let e2 = e3.cross(e1).normalize();
    let sphere_center = axis.origin + e3 * z_center;

    let a = r_rim / (sphere_radius + pole_sign * (z_rim - z_center));
    let b = 0.45 * a;
    let we = std::f64::consts::FRAC_1_SQRT_2;
    let s_knot = if r_rim < 1.0e-2 {
        (2.0 * r_rim).clamp(1.0e-6, 1.0)
    } else {
        1.0
    };
    let kv2 = KnotVector::from(vec![0.0, 0.0, 0.0, s_knot, s_knot, s_knot]);
    let kv4 = KnotVector::from(vec![
        0.0, 0.0, 0.0, 0.0, 0.0, s_knot, s_knot, s_knot, s_knot, s_knot,
    ]);

    let lift_pt = |x: f64, y: f64| -> Point3 {
        let r2 = x * x + y * y;
        let denom = 1.0 + r2;
        sphere_center
            + e1 * (2.0 * sphere_radius * x / denom)
            + e2 * (2.0 * sphere_radius * y / denom)
            + e3 * (pole_sign * sphere_radius * (1.0 - r2) / denom)
    };

    // Inner square corners in stereographic plane at azimuths -pi/4, +pi/4, +3pi/4, -3pi/4.
    let in_xy = [(b, -b), (b, b), (-b, b), (-b, -b)];
    let v_in: [Vertex; 4] = std::array::from_fn(|q| Vertex::new(lift_pt(in_xy[q].0, in_xy[q].1)));

    // Inner square in stereographic plane using weights [1, we, 1] x [1, we, 1]
    // so its lifted degree-(4,4) boundaries match the collar inner edges bit-for-bit.
    let w1d = [1.0, we, 1.0];
    let c1d = [-b, 0.0, b];
    let mut px_sq = [[0.0_f64; 3]; 3];
    let mut py_sq = [[0.0_f64; 3]; 3];
    let mut pw_sq = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let w = w1d[i] * w1d[j];
            px_sq[i][j] = c1d[i] * w;
            py_sq[i][j] = c1d[j] * w;
            pw_sq[i][j] = w;
        }
    }
    let px_w = mul_bernstein_2x2(&px_sq, &pw_sq);
    let py_w = mul_bernstein_2x2(&py_sq, &pw_sq);
    let px2 = mul_bernstein_2x2(&px_sq, &px_sq);
    let py2 = mul_bernstein_2x2(&py_sq, &py_sq);
    let pw2 = mul_bernstein_2x2(&pw_sq, &pw_sq);
    let mut sq_rows: Vec<Vec<Vector4>> = (0..5)
        .map(|i| {
            (0..5)
                .map(|j| {
                    let hx = 2.0 * sphere_radius * px_w[i][j];
                    let hy = 2.0 * sphere_radius * py_w[i][j];
                    let hz = pole_sign * sphere_radius * (pw2[i][j] - px2[i][j] - py2[i][j]);
                    let hw = pw2[i][j] + px2[i][j] + py2[i][j];
                    let p = sphere_center * hw + e1 * hx + e2 * hy + e3 * hz;
                    Vector4::new(p.x, p.y, p.z, hw)
                })
                .collect()
        })
        .collect();
    if !need_ring_fwd {
        let mut transposed = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); 5]; 5];
        for i in 0..5 {
            for j in 0..5 {
                transposed[j][i] = sq_rows[i][j];
            }
        }
        sq_rows = transposed;
    }
    let sq_surf = NurbsSurface::new(BsplineSurface::new((kv4.clone(), kv4.clone()), sq_rows));

    // 4 collar patches lifting degree-(1,2) stereographic collars to exact degree-(2,4) patches.
    let out_xy = [
        (
            (a * we, -a * we),
            (a * std::f64::consts::SQRT_2, 0.0),
            (a * we, a * we),
        ),
        (
            (a * we, a * we),
            (0.0, a * std::f64::consts::SQRT_2),
            (-a * we, a * we),
        ),
        (
            (-a * we, a * we),
            (-a * std::f64::consts::SQRT_2, 0.0),
            (-a * we, -a * we),
        ),
        (
            (-a * we, -a * we),
            (0.0, -a * std::f64::consts::SQRT_2),
            (a * we, -a * we),
        ),
    ];

    let mut collar_surfs: Vec<NurbsSurface<Vector4>> = Vec::with_capacity(4);
    for q in 0..4 {
        let qn = (q + 1) % 4;
        let p_in0 = in_xy[q];
        let p_in1 = in_xy[qn];
        let p_in_mid = (0.5 * (p_in0.0 + p_in1.0), 0.5 * (p_in0.1 + p_in1.1));
        let (p_out0, p_out_mid, p_out1) = out_xy[q];

        let px = [
            [p_in0.0, p_in_mid.0 * we, p_in1.0],
            [p_out0.0, p_out_mid.0 * we, p_out1.0],
        ];
        let py = [
            [p_in0.1, p_in_mid.1 * we, p_in1.1],
            [p_out0.1, p_out_mid.1 * we, p_out1.1],
        ];
        let pw = [[1.0, we, 1.0], [1.0, we, 1.0]];

        let c_px_w = mul_bernstein_1x2(&px, &pw);
        let c_py_w = mul_bernstein_1x2(&py, &pw);
        let c_px2 = mul_bernstein_1x2(&px, &px);
        let c_py2 = mul_bernstein_1x2(&py, &py);
        let c_pw2 = mul_bernstein_1x2(&pw, &pw);

        let rows: Vec<Vec<Vector4>> = (0..3)
            .map(|i| {
                (0..5)
                    .map(|j| {
                        let hx = 2.0 * sphere_radius * c_px_w[i][j];
                        let hy = 2.0 * sphere_radius * c_py_w[i][j];
                        let hz =
                            pole_sign * sphere_radius * (c_pw2[i][j] - c_px2[i][j] - c_py2[i][j]);
                        let hw = c_pw2[i][j] + c_px2[i][j] + c_py2[i][j];
                        let p = sphere_center * hw + e1 * hx + e2 * hy + e3 * hz;
                        Vector4::new(p.x, p.y, p.z, hw)
                    })
                    .collect()
            })
            .collect();
        let surf = NurbsSurface::new(BsplineSurface::new((kv2.clone(), kv4.clone()), rows));
        collar_surfs.push(surf);
    }

    let inner_edges: [Edge; 4] = std::array::from_fn(|q| {
        let qn = (q + 1) % 4;
        Edge::new(
            &v_in[q],
            &v_in[qn],
            Curve::NurbsCurve(collar_surfs[q].curve_v(0)),
        )
    });
    let radial_seams: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_in[q],
            &v_ring[q],
            Curve::NurbsCurve(collar_surfs[q].curve_u(0)),
        )
    });

    if !need_ring_fwd {
        for surf in &mut collar_surfs {
            surf.invert();
        }
    }

    let mut faces = Vec::with_capacity(5);
    let sq_wire = if need_ring_fwd {
        Wire::from(vec![
            inner_edges[0].clone(),
            inner_edges[1].clone(),
            inner_edges[2].clone(),
            inner_edges[3].clone(),
        ])
    } else {
        Wire::from(vec![
            inner_edges[3].inverse(),
            inner_edges[2].inverse(),
            inner_edges[1].inverse(),
            inner_edges[0].inverse(),
        ])
    };
    faces.push(
        Face::try_new(vec![sq_wire], sq_surf).map_err(|_| FilletError::GeometryFailed {
            context: "build butterfly spherical cap center face",
        })?,
    );

    for (q, surf) in collar_surfs.into_iter().enumerate() {
        let qn = (q + 1) % 4;
        let wire = if need_ring_fwd {
            Wire::from(vec![
                radial_seams[q].clone(),
                ring_edges[q].clone(),
                radial_seams[qn].inverse(),
                inner_edges[q].inverse(),
            ])
        } else {
            Wire::from(vec![
                inner_edges[q].clone(),
                radial_seams[qn].clone(),
                ring_edges[q].inverse(),
                radial_seams[q].inverse(),
            ])
        };
        faces.push(
            Face::try_new(vec![wire], surf).map_err(|_| FilletError::GeometryFailed {
                context: "build butterfly spherical cap collar face",
            })?,
        );
    }
    Ok(faces)
}

/// Builds one 90-degree quadrant (`q in 0..4`, starting at `-pi/4 + q * pi/2`)
/// of an exact rational revolution surface from a meridian profile `(r, z, w_u)`.
fn build_quarter_revolution_surface_from_profile(
    axis: RevolutionAxis,
    profile_rzw: &[(f64, f64, f64)],
    knot_u: KnotVector,
    quadrant: usize,
) -> NurbsSurface<Vector4> {
    let e3 = axis.dir;
    let seed = if e3.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = seed.cross(e3).normalize();
    let e2 = e3.cross(e1).normalize();
    let a0 = -std::f64::consts::FRAC_PI_4 + (quadrant as f64) * std::f64::consts::FRAC_PI_2;
    let a1 = a0 + std::f64::consts::FRAC_PI_2;
    let a_mid = 0.5 * (a0 + a1);
    let w_mid = std::f64::consts::FRAC_1_SQRT_2;
    let d0 = e1 * a0.cos() + e2 * a0.sin();
    let dm = (e1 * a_mid.cos() + e2 * a_mid.sin()) * std::f64::consts::SQRT_2;
    let d1 = e1 * a1.cos() + e2 * a1.sin();

    let rows: Vec<Vec<Vector4>> = profile_rzw
        .iter()
        .map(|&(r, z, w_u)| {
            let c = axis.origin + e3 * z;
            let ring = [(c + d0 * r, 1.0), (c + dm * r, w_mid), (c + d1 * r, 1.0)];
            ring.into_iter()
                .map(|(p, w_v)| {
                    let wt = w_u * w_v;
                    Vector4::new(p.x * wt, p.y * wt, p.z * wt, wt)
                })
                .collect()
        })
        .collect();
    let knot_v = KnotVector::bezier_knot(2);
    NurbsSurface::new(BsplineSurface::new((knot_u, knot_v), rows))
}

fn build_half_revolution_surface_from_profile(
    axis: RevolutionAxis,
    profile_rzw: &[(f64, f64, f64)],
    knot_u: KnotVector,
    second_half: bool,
) -> NurbsSurface<Vector4> {
    let e3 = axis.dir;
    let seed = if e3.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = seed.cross(e3).normalize();
    let e2 = e3.cross(e1).normalize();
    let w_circ = std::f64::consts::FRAC_1_SQRT_2;
    let rows: Vec<Vec<Vector4>> = profile_rzw
        .iter()
        .map(|&(r, z, w_u)| {
            let c = axis.origin + e3 * z;
            let ring = if !second_half {
                [
                    (c + e1 * r, 1.0),
                    (c + (e1 + e2) * r, w_circ),
                    (c + e2 * r, 1.0),
                    (c + (-e1 + e2) * r, w_circ),
                    (c - e1 * r, 1.0),
                ]
            } else {
                [
                    (c - e1 * r, 1.0),
                    (c + (-e1 - e2) * r, w_circ),
                    (c - e2 * r, 1.0),
                    (c + (e1 - e2) * r, w_circ),
                    (c + e1 * r, 1.0),
                ]
            };
            ring.into_iter()
                .map(|(p, w_v)| {
                    let wt = w_u * w_v;
                    Vector4::new(p.x * wt, p.y * wt, p.z * wt, wt)
                })
                .collect()
        })
        .collect();
    let knot_v = KnotVector::from(vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]);
    NurbsSurface::new(BsplineSurface::new((knot_u, knot_v), rows))
}

fn build_revolution_surface_from_profile(
    axis: RevolutionAxis,
    profile_rzw: &[(f64, f64, f64)],
    knot_u: KnotVector,
) -> NurbsSurface<Vector4> {
    build_half_revolution_surface_from_profile(axis, profile_rzw, knot_u, false)
}

impl MeridianProfile {
    /// Extracts the trimmed meridian of `face` starting at the rim `(axis.radius, axis.z0)`
    /// and marching into the trimmed interior of `face` along `n_face x t_edge`.
    ///
    /// INVARIANT (WHY): Analytic revolution surfaces such as full `Sphere` (`u in [0, pi]`)
    /// carry an untrimmed parameter domain extending past the rim wire to both poles.
    /// Computing the inward meridian direction from `n_face x t_edge` on the face's
    /// oriented rim edge guarantees we select the true trimmed branch and pole regardless
    /// of SE(3) orientation or surface parameterization. Guarded by
    /// `stage2g_2b_fillet_chamfer_roots::chamfer_cone_sphere_rim_matrix`.
    fn from_face(face: &Face, rim_edge_ids: &[EdgeId], axis: RevolutionAxis) -> Option<Self> {
        let surface = face.oriented_surface();
        let inward_rz = face
            .boundary_iters()
            .into_iter()
            .flatten()
            .find(|e| rim_edge_ids.is_empty() || rim_edge_ids.contains(&e.id()))
            .and_then(|edge| {
                let curve = edge.oriented_curve();
                let (t0, t1) = curve.range_tuple();
                let t_mid = 0.5 * (t0 + t1);
                let p = curve.evaluate(t_mid);
                let der = curve.der(t_mid);
                let der_len = der.magnitude();
                if !(der_len.is_finite() && der_len > TOLERANCE) {
                    return None;
                }
                let t_edge = der / der_len;
                let (u, v) = surface.search_nearest_parameter(p, None, 64)?;
                let n = surface.normal(u, v);
                let n_len = n.magnitude();
                if !(n_len.is_finite() && n_len > TOLERANCE) {
                    return None;
                }
                let n_hat = n / n_len;
                let inward_3d = n_hat.cross(t_edge);
                let d = p - axis.origin;
                let z = d.dot(axis.dir);
                let radial = d - axis.dir * z;
                let r_len = radial.magnitude();
                if !(r_len.is_finite() && r_len > TOLERANCE) {
                    return None;
                }
                let e_r = radial / r_len;
                let dr = inward_3d.dot(e_r);
                let dz = inward_3d.dot(axis.dir);
                let mag = dr.hypot(dz);
                (mag.is_finite() && mag > 1.0e-9).then_some((dr / mag, dz / mag))
            });
        Self::from_surface_with_inward(&surface, axis, inward_rz)
    }

    fn from_surface_with_inward(
        surface: &NurbsSurface<Vector4>,
        axis: RevolutionAxis,
        inward_rz: Option<(f64, f64)>,
    ) -> Option<Self> {
        let ((u0, u1), (v0, v1)) = surface.range_tuple();
        // Identify which parameter varies along the meridian (r or z changes)
        // vs around the circle (only angle changes).
        let steps = 48;
        let to_rz = |p: Point3| -> (f64, f64) {
            let d = p - axis.origin;
            let z = d.dot(axis.dir);
            let radial = d - axis.dir * z;
            (radial.magnitude(), z)
        };
        let u_var: f64 = (0..=8)
            .map(|i| {
                let u = u0 + (u1 - u0) * i as f64 / 8.0;
                let (r, z) = to_rz(surface.subs(u, (v0 + v1) * 0.5));
                let (ra, za) = to_rz(surface.subs(u0, (v0 + v1) * 0.5));
                ((r - ra).powi(2) + (z - za).powi(2)).sqrt()
            })
            .fold(0.0_f64, f64::max);
        let v_var: f64 = (0..=8)
            .map(|i| {
                let v = v0 + (v1 - v0) * i as f64 / 8.0;
                let (r, z) = to_rz(surface.subs((u0 + u1) * 0.5, v));
                let (ra, za) = to_rz(surface.subs((u0 + u1) * 0.5, v0));
                ((r - ra).powi(2) + (z - za).powi(2)).sqrt()
            })
            .fold(0.0_f64, f64::max);

        let mut samples: Vec<MeridianSample> = if u_var >= v_var {
            (0..=steps)
                .map(|i| {
                    let u = u0 + (u1 - u0) * i as f64 / steps as f64;
                    let (r, z) = to_rz(surface.subs(u, (v0 + v1) * 0.5));
                    MeridianSample { r, z }
                })
                .collect()
        } else {
            (0..=steps)
                .map(|i| {
                    let v = v0 + (v1 - v0) * i as f64 / steps as f64;
                    let (r, z) = to_rz(surface.subs((u0 + u1) * 0.5, v));
                    MeridianSample { r, z }
                })
                .collect()
        };

        // Orient meridian so index 0 is closest to the rim (r0, z0).
        let d_start = (samples[0].r - axis.radius).hypot(samples[0].z - axis.z0);
        let d_end = (samples[steps].r - axis.radius).hypot(samples[steps].z - axis.z0);
        if d_end < d_start {
            samples.reverse();
        }
        let rim_index = 0;

        let p_start = (samples[0].r, samples[0].z);
        let p_mid = (samples[steps / 2].r, samples[steps / 2].z);
        let p_end = (samples[steps].r, samples[steps].z);
        let chord_r = p_end.0 - p_start.0;
        let chord_z = p_end.1 - p_start.1;
        let chord_len = chord_r.hypot(chord_z);
        let is_line = chord_len > MERIDIAN_TOL
            && samples.iter().all(|s| {
                let dr = s.r - p_start.0;
                let dz = s.z - p_start.1;
                let cross = (dr * chord_z - dz * chord_r).abs() / chord_len;
                cross <= 1.0e-7 * chord_len.max(1.0)
            });

        let kind = if is_line {
            let rim_pt = (axis.radius, axis.z0);
            let mut start = p_start;
            let mut end = p_end;
            let unit = (chord_r / chord_len, chord_z / chord_len);
            if let Some(inw) = inward_rz {
                // If the untrimmed line extends past the rim, trim to start at the rim
                // and march toward the endpoint in the `inward_rz` direction.
                let dist_to_start = (start.0 - rim_pt.0).hypot(start.1 - rim_pt.1);
                if dist_to_start > 1.0e-5 * axis.radius.max(1.0) {
                    let dot_fwd = unit.0 * inw.0 + unit.1 * inw.1;
                    start = rim_pt;
                    end = if dot_fwd >= 0.0 { p_end } else { p_start };
                } else {
                    let dot_fwd = unit.0 * inw.0 + unit.1 * inw.1;
                    if dot_fwd < 0.0 {
                        std::mem::swap(&mut start, &mut end);
                    }
                }
            }
            let dr = end.0 - start.0;
            let dz = end.1 - start.1;
            let length = dr.hypot(dz);
            if length <= MERIDIAN_TOL {
                return None;
            }
            samples = (0..=steps)
                .map(|i| {
                    let t = i as f64 / steps as f64;
                    MeridianSample {
                        r: start.0 + dr * t,
                        z: start.1 + dz * t,
                    }
                })
                .collect();
            MeridianKind::Line {
                start,
                end,
                dir: (dr / length, dz / length),
                length,
            }
        } else if let Some((center, radius)) = fit_circle_2d(p_start, p_mid, p_end) {
            let is_circle = samples.iter().all(|s| {
                ((s.r - center.0).hypot(s.z - center.1) - radius).abs() <= 1.0e-7 * radius.max(1.0)
            });
            if is_circle {
                let wrap = |a: f64, base: f64| -> f64 {
                    let mut d = a - base;
                    while d > PI {
                        d -= 2.0 * PI;
                    }
                    while d < -PI {
                        d += 2.0 * PI;
                    }
                    base + d
                };
                let mut theta_start = (p_start.1 - center.1).atan2(p_start.0 - center.0);
                let theta_mid = (p_mid.1 - center.1).atan2(p_mid.0 - center.0);
                let mut theta_end = (p_end.1 - center.1).atan2(p_end.0 - center.0);
                let tm = wrap(theta_mid, theta_start);
                theta_end = wrap(theta_end, tm);

                // If the untrimmed circle extends past the rim (e.g. full Sphere
                // `u in [0, pi]` trimmed to a polar cap), start exactly at the rim
                // and march along the branch selected by `inward_rz`.
                let rim_pt = (axis.radius, axis.z0);
                let rim_on_circle = ((rim_pt.0 - center.0).hypot(rim_pt.1 - center.1) - radius)
                    .abs()
                    <= 1.0e-4 * radius.max(1.0);
                let dist_to_start = (p_start.0 - rim_pt.0).hypot(p_start.1 - rim_pt.1);
                if rim_on_circle
                    && let Some(inw) = inward_rz
                    && dist_to_start > 1.0e-5 * radius.max(1.0)
                {
                    let theta_rim = (rim_pt.1 - center.1).atan2(rim_pt.0 - center.0);
                    let tan_plus = (-theta_rim.sin(), theta_rim.cos());
                    let sign = if tan_plus.0 * inw.0 + tan_plus.1 * inw.1 >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let th_lo = theta_start.min(theta_end);
                    let th_hi = theta_start.max(theta_end);
                    let theta_rim_u = wrap(theta_rim, 0.5 * (th_lo + th_hi));
                    theta_start = theta_rim_u;
                    theta_end = if center.0.abs() <= 1.0e-5 {
                        // Pole-terminated spherical meridian: stop at the nearest pole (`r = 0`)
                        // in direction `sign`.
                        if sign > 0.0 {
                            let mut pole = std::f64::consts::FRAC_PI_2;
                            while pole <= theta_start + 1.0e-9 {
                                pole += PI;
                            }
                            pole
                        } else {
                            let mut pole = -std::f64::consts::FRAC_PI_2;
                            while pole >= theta_start - 1.0e-9 {
                                pole -= PI;
                            }
                            pole
                        }
                    } else if sign > 0.0 {
                        th_hi
                    } else {
                        th_lo
                    };
                    samples = (0..=steps)
                        .map(|i| {
                            let th =
                                theta_start + (theta_end - theta_start) * (i as f64 / steps as f64);
                            MeridianSample {
                                r: (center.0 + radius * th.cos()).max(0.0),
                                z: center.1 + radius * th.sin(),
                            }
                        })
                        .collect();
                } else if (theta_end - theta_start).abs() > 2.0 * PI {
                    theta_start = (p_start.1 - center.1).atan2(p_start.0 - center.0);
                }
                MeridianKind::CircleArc {
                    center,
                    radius,
                    theta_start,
                    theta_end,
                }
            } else {
                MeridianKind::Polyline
            }
        } else {
            MeridianKind::Polyline
        };

        let mut arc_lengths = Vec::with_capacity(samples.len());
        arc_lengths.push(0.0);
        let mut total = 0.0;
        for w in samples.windows(2) {
            total += (w[1].r - w[0].r).hypot(w[1].z - w[0].z);
            arc_lengths.push(total);
        }
        if total <= MERIDIAN_TOL {
            return None;
        }

        let exact_total = match kind {
            MeridianKind::Line { length, .. } => length,
            MeridianKind::CircleArc {
                radius,
                theta_start,
                theta_end,
                ..
            } => radius * (theta_end - theta_start).abs(),
            MeridianKind::Polyline => total,
        };

        Some(Self {
            samples,
            arc_lengths,
            rim_index,
            total_length: exact_total,
            kind,
        })
    }

    /// Evaluates `(r, z)` and unit tangent (pointing away from rim) at arc length `s`.
    fn at_arc_length(&self, s: f64) -> Option<((f64, f64), (f64, f64))> {
        if !s.is_finite() || s < 0.0 || s > self.total_length {
            return None;
        }
        match self.kind {
            MeridianKind::Line { start, dir, .. } => {
                Some(((start.0 + dir.0 * s, start.1 + dir.1 * s), dir))
            }
            MeridianKind::CircleArc {
                center,
                radius,
                theta_start,
                theta_end,
            } => {
                let sign = if theta_end >= theta_start { 1.0 } else { -1.0 };
                let theta = theta_start + sign * (s / radius);
                let (sin_t, cos_t) = theta.sin_cos();
                let pt = (center.0 + radius * cos_t, center.1 + radius * sin_t);
                let tan = (-sin_t * sign, cos_t * sign);
                Some((pt, tan))
            }
            MeridianKind::Polyline => {
                let idx = self
                    .arc_lengths
                    .partition_point(|&a| a < s)
                    .clamp(1, self.samples.len() - 1);
                let a0 = self.arc_lengths[idx - 1];
                let a1 = self.arc_lengths[idx];
                let span = (a1 - a0).max(MERIDIAN_TOL);
                let t = ((s - a0) / span).clamp(0.0, 1.0);
                let p0 = self.samples[idx - 1];
                let p1 = self.samples[idx];
                let r = p0.r + (p1.r - p0.r) * t;
                let z = p0.z + (p1.z - p0.z) * t;
                let dr = p1.r - p0.r;
                let dz = p1.z - p0.z;
                let len = dr.hypot(dz).max(MERIDIAN_TOL);
                let _ = self.rim_index;
                Some(((r, z), (dr / len, dz / len)))
            }
        }
    }

    /// Returns the far endpoint `(r, z)` of this meridian away from the rim.
    fn far_endpoint(&self) -> (f64, f64) {
        let last = self.samples[self.samples.len() - 1];
        (last.r, last.z)
    }

    /// Builds an exact rational 180-degree half-revolution surface spanning
    /// between `c_start` and the meridian's far endpoint around `axis`.
    ///
    /// When `from_far_to_cut` is `true`, `u = 0` is the far endpoint and `u = 1`
    /// is `c_start`; otherwise `u = 0` is `c_start` and `u = 1` is the far endpoint.
    fn build_trimmed_half_surface(
        &self,
        axis: RevolutionAxis,
        c_start: (f64, f64),
        from_far_to_cut: bool,
        second_half: bool,
    ) -> Result<NurbsSurface<Vector4>> {
        match self.kind {
            MeridianKind::Line { end, .. } => {
                let pts = if from_far_to_cut {
                    vec![(end.0, end.1, 1.0), (c_start.0, c_start.1, 1.0)]
                } else {
                    vec![(c_start.0, c_start.1, 1.0), (end.0, end.1, 1.0)]
                };
                Ok(build_half_revolution_surface_from_profile(
                    axis,
                    &pts,
                    KnotVector::bezier_knot(1),
                    second_half,
                ))
            }
            MeridianKind::CircleArc {
                center,
                radius,
                theta_start,
                theta_end,
            } => {
                let mut t_cut = (c_start.1 - center.1).atan2(c_start.0 - center.0);
                // Unwrap t_cut to lie between theta_start and theta_end.
                let t_mid_ref = 0.5 * (theta_start + theta_end);
                while t_cut - t_mid_ref > PI {
                    t_cut -= 2.0 * PI;
                }
                while t_cut - t_mid_ref < -PI {
                    t_cut += 2.0 * PI;
                }
                let (t_a, t_b) = if from_far_to_cut {
                    (theta_end, t_cut)
                } else {
                    (t_cut, theta_end)
                };
                let span = t_b - t_a;
                let segs = ((span.abs() / (std::f64::consts::FRAC_PI_2)).ceil() as usize).max(1);
                let mut profile: Vec<(f64, f64, f64)> = Vec::with_capacity(2 * segs + 1);
                for seg in 0..segs {
                    let a0 = t_a + span * seg as f64 / segs as f64;
                    let a1 = t_a + span * (seg + 1) as f64 / segs as f64;
                    let half = 0.5 * (a1 - a0);
                    let w_mid = half.cos();
                    let a_mid = 0.5 * (a0 + a1);
                    let r_mid_tan = radius / w_mid;
                    let p0 = (center.0 + radius * a0.cos(), center.1 + radius * a0.sin());
                    let pm = (
                        center.0 + r_mid_tan * a_mid.cos(),
                        center.1 + r_mid_tan * a_mid.sin(),
                    );
                    let p1 = (center.0 + radius * a1.cos(), center.1 + radius * a1.sin());
                    if seg == 0 {
                        profile.push((p0.0, p0.1, 1.0));
                    }
                    profile.push((pm.0, pm.1, w_mid));
                    profile.push((p1.0, p1.1, 1.0));
                }
                let mut knots = vec![0.0, 0.0, 0.0];
                for seg in 1..segs {
                    let k = seg as f64 / segs as f64;
                    knots.push(k);
                    knots.push(k);
                }
                knots.extend_from_slice(&[1.0, 1.0, 1.0]);
                Ok(build_half_revolution_surface_from_profile(
                    axis,
                    &profile,
                    KnotVector::from(knots),
                    second_half,
                ))
            }
            MeridianKind::Polyline => {
                let mut pts: Vec<(f64, f64, f64)> = vec![(c_start.0, c_start.1, 1.0)];
                let d_start = (c_start.0 - self.samples[0].r).hypot(c_start.1 - self.samples[0].z);
                for s in &self.samples {
                    let d = (s.r - self.samples[0].r).hypot(s.z - self.samples[0].z);
                    if d > d_start + 1.0e-9 {
                        pts.push((s.r, s.z, 1.0));
                    }
                }
                if pts.len() < 2 {
                    let far = self.far_endpoint();
                    pts.push((far.0, far.1, 1.0));
                }
                if from_far_to_cut {
                    pts.reverse();
                }
                let knot_u = KnotVector::uniform_knot(1, pts.len() - 1);
                Ok(build_half_revolution_surface_from_profile(
                    axis,
                    &pts,
                    knot_u,
                    second_half,
                ))
            }
        }
    }

    /// Intersects the ray `(r0, z0) + u * (gr, gz)` (`u > 0`) with this meridian.
    fn intersect_ray(&self, origin: (f64, f64), dir: (f64, f64)) -> Option<(f64, f64)> {
        match self.kind {
            MeridianKind::Line { start, end, .. } => {
                let sx = end.0 - start.0;
                let sy = end.1 - start.1;
                let denom = dir.0 * sy - dir.1 * sx;
                if denom.abs() <= 1.0e-12 {
                    return None;
                }
                let wx = start.0 - origin.0;
                let wy = start.1 - origin.1;
                let u = (wx * sy - wy * sx) / denom;
                let v = (wx * dir.1 - wy * dir.0) / denom;
                if u > 1.0e-9 && (-1.0e-9..=1.0 + 1.0e-9).contains(&v) {
                    Some((origin.0 + u * dir.0, origin.1 + u * dir.1))
                } else {
                    None
                }
            }
            MeridianKind::CircleArc {
                center,
                radius,
                theta_start,
                theta_end,
            } => {
                let ox = origin.0 - center.0;
                let oy = origin.1 - center.1;
                let a = dir.0 * dir.0 + dir.1 * dir.1;
                let b = 2.0 * (ox * dir.0 + oy * dir.1);
                let c = ox * ox + oy * oy - radius * radius;
                let disc = b * b - 4.0 * a * c;
                if disc < 0.0 || a <= 1.0e-15 {
                    return None;
                }
                let sqrt_d = disc.sqrt();
                let lo = theta_start.min(theta_end) - 1.0e-7;
                let hi = theta_start.max(theta_end) + 1.0e-7;
                let t_mid = 0.5 * (theta_start + theta_end);
                let mut best_u = f64::INFINITY;
                let mut best_pt = None;
                for u in [(-b - sqrt_d) / (2.0 * a), (-b + sqrt_d) / (2.0 * a)] {
                    if u <= 1.0e-9 || u >= best_u {
                        continue;
                    }
                    let pt = (origin.0 + u * dir.0, origin.1 + u * dir.1);
                    if pt.0 < -1.0e-9 {
                        continue;
                    }
                    let mut th = (pt.1 - center.1).atan2(pt.0 - center.0);
                    while th - t_mid > PI {
                        th -= 2.0 * PI;
                    }
                    while th - t_mid < -PI {
                        th += 2.0 * PI;
                    }
                    if th >= lo && th <= hi {
                        best_u = u;
                        best_pt = Some(pt);
                    }
                }
                best_pt
            }
            MeridianKind::Polyline => {
                let mut best_u = f64::INFINITY;
                let mut best_pt = None;
                for w in self.samples.windows(2) {
                    let (ax, ay) = (w[0].r, w[0].z);
                    let (bx, by) = (w[1].r, w[1].z);
                    let sx = bx - ax;
                    let sy = by - ay;
                    let denom = dir.0 * sy - dir.1 * sx;
                    if denom.abs() <= 1.0e-12 {
                        continue;
                    }
                    let wx = ax - origin.0;
                    let wy = ay - origin.1;
                    let u = (wx * sy - wy * sx) / denom;
                    let v = (wx * dir.1 - wy * dir.0) / denom;
                    if u > 1.0e-9 && (-1.0e-9..=1.0 + 1.0e-9).contains(&v) && u < best_u {
                        best_u = u;
                        best_pt = Some((origin.0 + u * dir.0, origin.1 + u * dir.1));
                    }
                }
                best_pt
            }
        }
    }
}

/// Detects whether an edge is a circle and both adjacent faces are coaxial
/// surfaces of revolution sharing that circle's axis.
fn detect_coaxial_circle(
    shell: &Shell,
    f1_idx: usize,
    f2_idx: usize,
    edge: &Edge,
) -> Option<RevolutionAxis> {
    let curve = edge.oriented_curve();
    let (t0, t1) = curve.range_tuple();
    let p0 = curve.evaluate(t0);
    let p1 = curve.evaluate(t0 + (t1 - t0) * 0.25);
    let p2 = curve.evaluate(t0 + (t1 - t0) * 0.5);
    let (center, axis_dir, radius) = fit_circle_3pts(p0, p1, p2)?;

    // Verify all sampled points lie on this circle.
    let circle_ok = (0..=8).all(|i| {
        let t = t0 + (t1 - t0) * i as f64 / 8.0;
        let d = curve.evaluate(t) - center;
        let z = d.dot(axis_dir);
        let r = (d - axis_dir * z).magnitude();
        z.abs() <= AXIS_TOL * radius.max(1.0) && (r - radius).abs() <= AXIS_TOL * radius.max(1.0)
    });
    if !circle_ok {
        return None;
    }

    // Verify both faces are rotationally symmetric about `(center, axis_dir)`.
    let s1 = shell[f1_idx].oriented_surface();
    let s2 = shell[f2_idx].oriented_surface();
    if !is_surface_of_revolution(&s1, center, axis_dir)
        || !is_surface_of_revolution(&s2, center, axis_dir)
    {
        return None;
    }

    Some(RevolutionAxis {
        origin: center,
        dir: axis_dir,
        radius,
        z0: 0.0,
    })
}

fn fit_circle_3pts(p0: Point3, p1: Point3, p2: Point3) -> Option<(Point3, Vector3, f64)> {
    let a = p1 - p0;
    let b = p2 - p0;
    let n = a.cross(b);
    let n_len = n.magnitude();
    if !(n_len.is_finite() && n_len > 1.0e-9) {
        return None;
    }
    let axis = n / n_len;
    let a2 = a.magnitude2();
    let b2 = b.magnitude2();
    let denom = 2.0 * n_len * n_len;
    let center = p0 + n.cross(a * b2 - b * a2) / denom;
    let radius = (p0 - center).magnitude();
    if !(radius.is_finite() && radius > TOLERANCE) {
        return None;
    }
    Some((center, axis, radius))
}

fn is_surface_of_revolution(
    surface: &NurbsSurface<Vector4>,
    origin: Point3,
    axis: Vector3,
) -> bool {
    let ((u0, u1), (v0, v1)) = surface.range_tuple();
    // Every surface normal must intersect the axis (i.e. (p - origin) x normal . axis == 0).
    (0..=4).all(|iu| {
        let u = u0 + (u1 - u0) * iu as f64 / 4.0;
        (0..=4).all(|iv| {
            let v = v0 + (v1 - v0) * iv as f64 / 4.0;
            let p = surface.subs(u, v);
            let n = surface.derivative_u(u, v).cross(surface.derivative_v(u, v));
            let n_len = n.magnitude();
            if n_len <= 1.0e-9 {
                return true;
            }
            let r_vec = p - origin;
            let triple = r_vec.cross(n / n_len).dot(axis).abs();
            triple <= 1.0e-3 * r_vec.magnitude().max(1.0)
        })
    })
}

/// Builds an exact rational conical frustum surface between two coaxial circles
/// `(r1, z1)` and `(r2, z2)` around `axis`.
fn build_conical_frustum_surface(
    axis: RevolutionAxis,
    (r1, z1): (f64, f64),
    (r2, z2): (f64, f64),
) -> Result<NurbsSurface<Vector4>> {
    let e3 = axis.dir;
    let seed = if e3.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = seed.cross(e3).normalize();
    let e2 = e3.cross(e1).normalize();

    let w = std::f64::consts::FRAC_1_SQRT_2;
    let circle_ring = |r: f64, z: f64| -> Vec<Vector4> {
        let c = axis.origin + e3 * z;
        let pts = [
            (c + e1 * r, 1.0),
            (c + (e1 + e2) * r, w),
            (c + e2 * r, 1.0),
            (c + (-e1 + e2) * r, w),
            (c - e1 * r, 1.0),
            (c + (-e1 - e2) * r, w),
            (c - e2 * r, 1.0),
            (c + (e1 - e2) * r, w),
            (c + e1 * r, 1.0),
        ];
        pts.into_iter()
            .map(|(p, wt)| Vector4::new(p.x * wt, p.y * wt, p.z * wt, wt))
            .collect()
    };

    let knot_u = KnotVector::bezier_knot(1);
    let knot_v = KnotVector::from(vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ]);
    let row0 = circle_ring(r1, z1);
    let row1 = circle_ring(r2, z2);
    Ok(NurbsSurface::new(BsplineSurface::new(
        (knot_u, knot_v),
        vec![row0, row1],
    )))
}

/// Detects whether `edge_ids` form a closed circular rim loop between two
/// coaxial revolution face groups (for example, 2 cone half-faces and 2 sphere
/// half-faces sharing 2 semicircular rim edges) and chamfers the entire rim
/// analytically in one closed surgery.
pub(super) fn try_chamfer_coaxial_rim_loop(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    spec: ChamferSpec,
) -> Result<bool> {
    if edge_ids.is_empty() {
        return Ok(false);
    }
    let edge_face_map = build_edge_face_map(shell);
    let first_faces = edge_face_map
        .get(&edge_ids[0])
        .ok_or(FilletError::EdgeNotFound)?;
    if first_faces.len() != 2 {
        return Ok(false);
    }
    let first_edge = shell[first_faces[0]]
        .edge_iter()
        .find(|e| e.id() == edge_ids[0])
        .ok_or(FilletError::EdgeNotFound)?;
    let Some(axis) = detect_coaxial_circle(shell, first_faces[0], first_faces[1], &first_edge)
    else {
        return Ok(false);
    };

    // Collect all faces on side 1 and side 2 of this circular rim.
    let mut all_rim_faces: Vec<usize> = Vec::new();
    for &eid in edge_ids {
        let faces = edge_face_map.get(&eid).ok_or(FilletError::EdgeNotFound)?;
        if faces.len() != 2 {
            return Ok(false);
        }
        let edge = shell[faces[0]]
            .edge_iter()
            .find(|e| e.id() == eid)
            .ok_or(FilletError::EdgeNotFound)?;
        let Some(e_axis) = detect_coaxial_circle(shell, faces[0], faces[1], &edge) else {
            return Ok(false);
        };
        if (e_axis.origin - axis.origin).magnitude() > AXIS_TOL * axis.radius.max(1.0)
            || e_axis.dir.dot(axis.dir).abs() < 1.0 - AXIS_TOL
            || (e_axis.radius - axis.radius).abs() > AXIS_TOL * axis.radius.max(1.0)
        {
            return Ok(false);
        }
        for &fi in faces {
            if !all_rim_faces.contains(&fi) {
                all_rim_faces.push(fi);
            }
        }
    }

    // Only replace the rim faces directly when they cover the entire shell
    // (e.g. cone + sphere cap with pole endpoints).
    if all_rim_faces.len() != shell.len() {
        return Ok(false);
    }

    chamfer_coaxial_revolution_group(
        shell,
        first_faces[0],
        first_faces[1],
        &all_rim_faces,
        edge_ids,
        axis,
        spec,
    )?;
    Ok(true)
}

/// Computes the exact analytic chamfer conical frustum for a coaxial circular edge.
fn chamfer_coaxial_revolution(
    shell: &mut Shell,
    f1_idx: usize,
    f2_idx: usize,
    edge: &Edge,
    axis: RevolutionAxis,
    spec: ChamferSpec,
) -> Result<()> {
    let all: Vec<usize> = vec![f1_idx, f2_idx];
    chamfer_coaxial_revolution_group(shell, f1_idx, f2_idx, &all, &[edge.id()], axis, spec)
}

/// Replaces a coaxial revolution rim between face groups represented by
/// `f1_idx` and `f2_idx` with 4x90-degree exact rational revolution faces
/// (trimmed f1, conical frustum chamfer, trimmed f2).
fn chamfer_coaxial_revolution_group(
    shell: &mut Shell,
    f1_idx: usize,
    f2_idx: usize,
    replaced_faces: &[usize],
    rim_edge_ids: &[EdgeId],
    axis: RevolutionAxis,
    spec: ChamferSpec,
) -> Result<()> {
    let s1 = shell[f1_idx].oriented_surface();
    let m1 = MeridianProfile::from_face(&shell[f1_idx], rim_edge_ids, axis).ok_or(
        FilletError::GeometryFailed {
            context: "extract meridian profile of face 1",
        },
    )?;
    let m2 = MeridianProfile::from_face(&shell[f2_idx], rim_edge_ids, axis).ok_or(
        FilletError::GeometryFailed {
            context: "extract meridian profile of face 2",
        },
    )?;

    let (c1, t1_away) = match spec {
        ChamferSpec::Symmetric(d) => m1.at_arc_length(d).ok_or(FilletError::DegenerateEdge)?,
        ChamferSpec::TwoDistances { d1, .. } => {
            m1.at_arc_length(d1).ok_or(FilletError::DegenerateEdge)?
        }
        ChamferSpec::DistanceAngle { distance, .. } => m1
            .at_arc_length(distance)
            .ok_or(FilletError::DegenerateEdge)?,
    };

    let e3 = axis.dir;
    let seed = if e3.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = seed.cross(e3).normalize();
    let sample_n1 = {
        let ((u0, u1), (v0, v1)) = s1.range_tuple();
        let p_mid = s1.subs(0.5 * (u0 + u1), 0.5 * (v0 + v1));
        let d_mid = p_mid - axis.origin;
        let rad_mid = d_mid - e3 * d_mid.dot(e3);
        let e_probe = if rad_mid.magnitude() > TOLERANCE {
            rad_mid.normalize()
        } else {
            e1
        };
        let p_c1 = axis.origin + e3 * c1.1 + e_probe * c1.0;
        let (u, v) =
            s1.search_nearest_parameter(p_c1, None, 50)
                .ok_or(FilletError::GeometryFailed {
                    context: "project c1 onto face 1 for normal",
                })?;
        let n = s1.normal(u, v).normalize();
        (n.dot(e_probe), n.dot(e3))
    };

    let c2 = match spec {
        ChamferSpec::Symmetric(d) => m2.at_arc_length(d).ok_or(FilletError::DegenerateEdge)?.0,
        ChamferSpec::TwoDistances { d2, .. } => {
            m2.at_arc_length(d2).ok_or(FilletError::DegenerateEdge)?.0
        }
        ChamferSpec::DistanceAngle { angle_rad, .. } => {
            let t1_rim = (-t1_away.0, -t1_away.1);
            let (sin_a, cos_a) = angle_rad.sin_cos();
            let n_cand = (t1_rim.1, -t1_rim.0);
            let n_out = if n_cand.0 * sample_n1.0 + n_cand.1 * sample_n1.1 >= 0.0 {
                n_cand
            } else {
                (-n_cand.0, -n_cand.1)
            };
            let g_in = (
                t1_rim.0 * cos_a - n_out.0 * sin_a,
                t1_rim.1 * cos_a - n_out.1 * sin_a,
            );
            let g_alt = (
                t1_rim.0 * cos_a + n_out.0 * sin_a,
                t1_rim.1 * cos_a + n_out.1 * sin_a,
            );
            m2.intersect_ray(c1, g_in)
                .or_else(|| m2.intersect_ray(c1, g_alt))
                .ok_or(FilletError::GeometryFailed {
                    context: "distance-angle chamfer ray missed face 2 meridian",
                })?
        }
    };

    if c1.0 < -TOLERANCE || c2.0 < -TOLERANCE {
        return Err(FilletError::DegenerateEdge);
    }

    let far1 = m1.far_endpoint();
    let far2 = m2.far_endpoint();
    if far1.0 > 1.0e-5 || far2.0 > 1.0e-5 {
        return Err(FilletError::GeometryFailed {
            context: "coaxial revolution chamfer requires pole-terminated meridians",
        });
    }

    // Orient `u` so that `du x dv` points outward on every surface.
    let dr_f = c2.0 - c1.0;
    let dz_f = c2.1 - c1.1;
    let frustum_n_c1_to_c2 = (-dz_f, dr_f);
    let frustum_u_from_c1_to_c2 =
        frustum_n_c1_to_c2.0 * sample_n1.0 + frustum_n_c1_to_c2.1 * sample_n1.1 >= 0.0;

    let frustum_prof = if frustum_u_from_c1_to_c2 {
        [(c1.0, c1.1, 1.0), (c2.0, c2.1, 1.0)]
    } else {
        [(c2.0, c2.1, 1.0), (c1.0, c1.1, 1.0)]
    };

    let e2 = e3.cross(e1).normalize();
    let ring_vertices = |r: f64, z: f64| -> [Vertex; 4] {
        std::array::from_fn(|q| {
            let ang = -std::f64::consts::FRAC_PI_4 + (q as f64) * std::f64::consts::FRAC_PI_2;
            let p = axis.origin + e3 * z + (e1 * ang.cos() + e2 * ang.sin()) * r;
            Vertex::new(p)
        })
    };

    let frustum_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
        build_quarter_revolution_surface_from_profile(
            axis,
            &frustum_prof,
            KnotVector::bezier_knot(1),
            q,
        )
    });

    let v1 = ring_vertices(c1.0, c1.1);
    let v2 = ring_vertices(c2.0, c2.1);

    let ring1_edges: [Edge; 4] = std::array::from_fn(|q| {
        let row = if frustum_u_from_c1_to_c2 { 0 } else { 1 };
        Edge::new(
            &v1[q],
            &v1[(q + 1) % 4],
            Curve::NurbsCurve(frustum_surfs[q].curve_v(row)),
        )
    });
    let ring2_edges: [Edge; 4] = std::array::from_fn(|q| {
        let row = if frustum_u_from_c1_to_c2 { 1 } else { 0 };
        Edge::new(
            &v2[q],
            &v2[(q + 1) % 4],
            Curve::NurbsCurve(frustum_surfs[q].curve_v(row)),
        )
    });

    let frustum_seams: [Edge; 4] = std::array::from_fn(|q| {
        let (vf, vb) = if frustum_u_from_c1_to_c2 {
            (&v1[q], &v2[q])
        } else {
            (&v2[q], &v1[q])
        };
        Edge::new(vf, vb, Curve::NurbsCurve(frustum_surfs[q].curve_u(0)))
    });

    let (ring1_used_fwd_in_chamfer, ring2_used_fwd_in_chamfer) = if frustum_u_from_c1_to_c2 {
        (false, true)
    } else {
        (true, false)
    };

    let mut new_faces: Vec<Face> = shell
        .iter()
        .enumerate()
        .filter(|(idx, _)| !replaced_faces.contains(idx))
        .map(|(_, f)| f.clone())
        .collect();

    for q in 0..4 {
        let qn = (q + 1) % 4;
        let wire = if frustum_u_from_c1_to_c2 {
            Wire::from(vec![
                frustum_seams[q].clone(),
                ring2_edges[q].clone(),
                frustum_seams[qn].inverse(),
                ring1_edges[q].inverse(),
            ])
        } else {
            Wire::from(vec![
                frustum_seams[q].clone(),
                ring1_edges[q].clone(),
                frustum_seams[qn].inverse(),
                ring2_edges[q].inverse(),
            ])
        };
        let face = Face::try_new(vec![wire], frustum_surfs[q].clone()).map_err(|_| {
            FilletError::GeometryFailed {
                context: "build conical frustum quadrant face",
            }
        })?;
        new_faces.push(face);
    }

    // Build pole-free faces for each pole-terminated meridian:
    // - Spherical cap: single exact pole-free stereographic degree-(4, 4) Bezier patch.
    // - Sharp cone: 4 non-singular quarter-cone quads truncated at r_apex = 1e-6
    //   (volume/area impact ~1e-12) closed by a single exact biquadratic planar disk.
    let mut build_pole_side = |meridian: &MeridianProfile,
                               c_pt: (f64, f64),
                               far_pt: (f64, f64),
                               need_ring_fwd: bool,
                               v_ring: &[Vertex; 4],
                               ring_edges: &[Edge; 4]|
     -> Result<()> {
        match meridian.kind {
            MeridianKind::CircleArc { center, radius, .. } if center.0.abs() <= 1.0e-5 => {
                // Exact pole-free, corner-non-singular 5-patch butterfly spherical cap.
                let pole_sign = if far_pt.1 >= center.1 { 1.0 } else { -1.0 };
                let cap_faces = build_butterfly_spherical_cap_faces(
                    axis,
                    center.1,
                    radius,
                    c_pt,
                    pole_sign,
                    need_ring_fwd,
                    (v_ring, ring_edges),
                )?;
                new_faces.extend(cap_faces);
                Ok(())
            }
            _ => {
                // Non-singular 4-quadrant exact cone + bilinear planar micro-apex cap
                // (`r_apex = 1.5e-5`): exact cone revolution keeps volume/area error
                // below `5e-10`, vertices stay distinct above `1e-5` quantization, and
                // the slightly padded degree-(1,1) square surface (`1.05 * r_apex`)
                // with arc-length knots has constant unit orthogonal Jacobian so
                // `disk_face.is_geometric_consistent()` is guaranteed `true`.
                let r_apex = (1.5e-5_f64).min(c_pt.0 * 1.0e-3);
                let t_apex = if c_pt.0 > TOLERANCE {
                    r_apex / c_pt.0
                } else {
                    0.0
                };
                let z_apex = far_pt.1 + (c_pt.1 - far_pt.1) * t_apex;
                let apex_pt = (r_apex, z_apex);
                let prof = if need_ring_fwd {
                    [(apex_pt.0, apex_pt.1, 1.0), (c_pt.0, c_pt.1, 1.0)]
                } else {
                    [(c_pt.0, c_pt.1, 1.0), (apex_pt.0, apex_pt.1, 1.0)]
                };
                let cone_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
                    build_quarter_revolution_surface_from_profile(
                        axis,
                        &prof,
                        KnotVector::bezier_knot(1),
                        q,
                    )
                });
                let v_apex = ring_vertices(apex_pt.0, apex_pt.1);
                let apex_row = if need_ring_fwd { 0 } else { 1 };
                let apex_ring: [Edge; 4] = std::array::from_fn(|q| {
                    Edge::new(
                        &v_apex[q],
                        &v_apex[(q + 1) % 4],
                        Curve::NurbsCurve(cone_surfs[q].curve_v(apex_row)),
                    )
                });
                let seams: [Edge; 4] = std::array::from_fn(|q| {
                    let (vf, vb) = if need_ring_fwd {
                        (&v_apex[q], &v_ring[q])
                    } else {
                        (&v_ring[q], &v_apex[q])
                    };
                    Edge::new(vf, vb, Curve::NurbsCurve(cone_surfs[q].curve_u(0)))
                });
                for q in 0..4 {
                    let qn = (q + 1) % 4;
                    let wire = if need_ring_fwd {
                        Wire::from(vec![
                            seams[q].clone(),
                            ring_edges[q].clone(),
                            seams[qn].inverse(),
                            apex_ring[q].inverse(),
                        ])
                    } else {
                        Wire::from(vec![
                            seams[q].clone(),
                            apex_ring[q].clone(),
                            seams[qn].inverse(),
                            ring_edges[q].inverse(),
                        ])
                    };
                    let face = Face::try_new(vec![wire], cone_surfs[q].clone()).map_err(|_| {
                        FilletError::GeometryFailed {
                            context: "build cone quadrant face",
                        }
                    })?;
                    new_faces.push(face);
                }
                let c_apex_center = axis.origin + e3 * apex_pt.1;
                let h = apex_pt.0 * 1.05;
                let s_knot = (2.0 * h).clamp(1.0e-6, 1.0);
                let kv = KnotVector::from(vec![0.0, 0.0, s_knot, s_knot]);
                let p00 = c_apex_center - e1 * h - e2 * h;
                let p01 = c_apex_center - e1 * h + e2 * h;
                let p10 = c_apex_center + e1 * h - e2 * h;
                let p11 = c_apex_center + e1 * h + e2 * h;
                let to_h = |p: Point3| Vector4::new(p.x, p.y, p.z, 1.0);
                let sq_rows = if need_ring_fwd {
                    vec![vec![to_h(p00), to_h(p01)], vec![to_h(p10), to_h(p11)]]
                } else {
                    vec![vec![to_h(p00), to_h(p10)], vec![to_h(p01), to_h(p11)]]
                };
                let disk_surf = NurbsSurface::new(BsplineSurface::new((kv.clone(), kv), sq_rows));
                let disk_wire = if need_ring_fwd {
                    Wire::from(vec![
                        apex_ring[0].clone(),
                        apex_ring[1].clone(),
                        apex_ring[2].clone(),
                        apex_ring[3].clone(),
                    ])
                } else {
                    Wire::from(vec![
                        apex_ring[3].inverse(),
                        apex_ring[2].inverse(),
                        apex_ring[1].inverse(),
                        apex_ring[0].inverse(),
                    ])
                };
                let disk_face = Face::try_new(vec![disk_wire], disk_surf).map_err(|_| {
                    FilletError::GeometryFailed {
                        context: "build cone micro-apex planar cap face",
                    }
                })?;
                new_faces.push(disk_face);
                Ok(())
            }
        }
    };

    build_pole_side(&m1, c1, far1, !ring1_used_fwd_in_chamfer, &v1, &ring1_edges)?;
    build_pole_side(&m2, c2, far2, !ring2_used_fwd_in_chamfer, &v2, &ring2_edges)?;

    *shell = new_faces.into();
    let _ = (
        ShellCondition::Closed,
        build_revolution_surface_from_profile,
        build_conical_frustum_surface,
        MeridianProfile::build_trimmed_half_surface,
    );
    Ok(())
}

/// General trimmed ruled chamfer builder for curved edges and edges adjacent to
/// curved fillet faces.
type ChamferGeneralResult = Result<(Face, Face, Face, Option<Face>, Option<Face>)>;

// INVARIANT (WHY): Previously `chamfer_general_ruled` pushed a floating chamfer
// patch without trimming `f1_idx`, `f2_idx`, or side faces, guaranteeing an
// open/non-manifold shell on curved or post-fillet edges. Computing a ruled
// chamfer surface on both carriers and running `cut_face_by_bezier` plus
// `create_new_side` trims every incident face watertight. Guarded by
// `stage3a_fillet_acid::chained_fillet_then_micro_chamfer`.
fn chamfer_general_trimmed(
    shell: &mut Shell,
    f1_idx: usize,
    f2_idx: usize,
    edge: &Edge,
    spec: ChamferSpec,
) -> Result<()> {
    let face0 = shell[f1_idx].clone();
    let face1 = shell[f2_idx].clone();
    let edge_id = edge.id();
    let edge_face_map = build_edge_face_map(shell);
    let (v_front, v_back) = edge.ends();
    let side0_idx = find_side_face(shell, f1_idx, f2_idx, v_front.id(), &edge_face_map);
    let side1_idx = find_side_face(shell, f1_idx, f2_idx, v_back.id(), &edge_face_map);
    let side0 = side0_idx.map(|idx| shell[idx].clone());
    let side1 = side1_idx.map(|idx| shell[idx].clone());

    let attempt = |flip_side: bool| -> ChamferGeneralResult {
        let surface0 = face0.oriented_surface();
        let surface1 = face1.oriented_surface();
        let curve = edge.oriented_curve();
        let chamfer_surface = crate::geometry::chamfer_surface_for_spec(
            &surface0, &surface1, &curve, 5, spec, true, flip_side,
        )
        .or_else(|| {
            crate::geometry::chamfer_surface_for_spec(
                &surface0, &surface1, &curve, 5, spec, false, flip_side,
            )
        })
        .ok_or(FilletError::GeometryFailed {
            context: "general chamfer surface computation",
        })?;

        if !crate::topology::surface_matches_carrier_normals(&chamfer_surface, &surface0, &surface1)
        {
            return Err(FilletError::GeometryFailed {
                context: "general chamfer normal disagrees with carrier faces",
            });
        }

        let (new_face0, chamfer_edge0) = {
            let bezier = chamfer_surface.curve_v(0);
            crate::topology::cut_face_by_bezier(&face0, bezier, edge_id).ok_or(
                FilletError::GeometryFailed {
                    context: "cut face0 for general chamfer",
                },
            )?
        };
        let (new_face1, chamfer_edge1) = {
            let last_row = chamfer_surface.control_points().len() - 1;
            let bezier = chamfer_surface.curve_v(last_row);
            crate::topology::cut_face_by_bezier(&face1, bezier.inverse(), edge_id).ok_or(
                FilletError::GeometryFailed {
                    context: "cut face1 for general chamfer",
                },
            )?
        };

        let ((u0, u1), (v0_p, v1_p)) = chamfer_surface.range_tuple();
        let ((v0, v1), (v2, v3)) = (chamfer_edge0.ends(), chamfer_edge1.ends());
        let cap0 = crate::topology::create_pcurve_edge(
            (v0, (u0, v0_p)),
            (v3, (u1, v0_p)),
            &chamfer_surface,
        )
        .ok_or(FilletError::GeometryFailed {
            context: "create general chamfer cap edge0",
        })?;
        let cap1 = crate::topology::create_pcurve_edge(
            (v2, (u1, v1_p)),
            (v1, (u0, v1_p)),
            &chamfer_surface,
        )
        .ok_or(FilletError::GeometryFailed {
            context: "create general chamfer cap edge1",
        })?;
        let chamfer_face = Face::new_unchecked(
            vec![[chamfer_edge0.inverse(), cap0, chamfer_edge1.inverse(), cap1].into()],
            chamfer_surface,
        );

        let (front_edge0, back_edge0) = crate::topology::find_adjacent_edge(
            &new_face0,
            chamfer_face.absolute_boundaries()[0][0].id(),
        )
        .ok_or(FilletError::GeometryFailed {
            context: "adjacent edge in chamfered face0",
        })?;
        let (front_edge1, back_edge1) = crate::topology::find_adjacent_edge(
            &new_face1,
            chamfer_face.absolute_boundaries()[0][2].id(),
        )
        .ok_or(FilletError::GeometryFailed {
            context: "adjacent edge in chamfered face1",
        })?;

        let new_side0 = side0.as_ref().and_then(|s0| {
            let cap = &chamfer_face.absolute_boundaries()[0][1];
            crate::topology::create_new_side(s0, cap, v_front.id(), &front_edge0, &back_edge1)
        });
        let new_side1 = side1.as_ref().and_then(|s1| {
            let cap = &chamfer_face.absolute_boundaries()[0][3];
            crate::topology::create_new_side(s1, cap, v_back.id(), &front_edge1, &back_edge0)
        });
        if side0_idx.is_some() && new_side0.is_none() {
            return Err(FilletError::GeometryFailed {
                context: "update side0 for general chamfer",
            });
        }
        if side1_idx.is_some() && new_side1.is_none() {
            return Err(FilletError::GeometryFailed {
                context: "update side1 for general chamfer",
            });
        }
        Ok((new_face0, new_face1, chamfer_face, new_side0, new_side1))
    };

    let (new_face0, new_face1, chamfer_face, new_side0, new_side1) =
        attempt(false).or_else(|_| attempt(true))?;
    shell[f1_idx] = new_face0;
    shell[f2_idx] = new_face1;
    if let (Some(idx), Some(face)) = (side0_idx, new_side0) {
        shell[idx] = face;
    }
    if let (Some(idx), Some(face)) = (side1_idx, new_side1) {
        shell[idx] = face;
    }
    shell.push(chamfer_face);
    Ok(())
}

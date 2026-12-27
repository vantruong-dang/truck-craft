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
    {
        return chamfer_straight_planar(shell, f1_idx, f2_idx, &edge, (p1, n1), (p2, n2), spec);
    }

    if let Some(axis) = detect_coaxial_circle(shell, f1_idx, f2_idx, &edge) {
        return chamfer_coaxial_revolution(shell, f1_idx, f2_idx, &edge, axis, spec);
    }

    chamfer_general_ruled(shell, f1_idx, f2_idx, &edge, spec)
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
    if !t.is_finite() || t <= TOLERANCE || t >= len - TOLERANCE {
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
    let (new_front, new_back) = if abs_front.id() == old_vid {
        (new_vertex.clone(), abs_back.clone())
    } else if abs_back.id() == old_vid {
        (abs_front.clone(), new_vertex.clone())
    } else {
        return Err(FilletError::GeometryFailed {
            context: "vertex not found on adjacent edge",
        });
    };
    if new_front.point().distance(new_back.point()) <= TOLERANCE {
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

/// Parametric meridian extracted from a surface of revolution.
#[derive(Debug, Clone)]
struct MeridianProfile {
    samples: Vec<MeridianSample>,
    arc_lengths: Vec<f64>,
    rim_index: usize,
    total_length: f64,
}

impl MeridianProfile {
    fn from_surface(surface: &NurbsSurface<Vector4>, axis: RevolutionAxis) -> Option<Self> {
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

        let samples: Vec<MeridianSample> = if u_var >= v_var {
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
        let mut samples = samples;
        if d_end < d_start {
            samples.reverse();
        }
        let rim_index = 0;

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
        Some(Self {
            samples,
            arc_lengths,
            rim_index,
            total_length: total,
        })
    }

    /// Evaluates `(r, z)` and unit tangent (pointing away from rim) at arc length `s`.
    fn at_arc_length(&self, s: f64) -> Option<((f64, f64), (f64, f64))> {
        if !s.is_finite() || s < 0.0 || s > self.total_length {
            return None;
        }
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

    /// Returns the far endpoint `(r, z)` of this meridian away from the rim.
    fn far_endpoint(&self) -> (f64, f64) {
        let last = self.samples[self.samples.len() - 1];
        (last.r, last.z)
    }

    /// Builds an exact rational revolution surface spanning from the trimmed
    /// contact circle `c_start` to the meridian's far endpoint, around `axis`.
    fn build_trimmed_surface(
        &self,
        axis: RevolutionAxis,
        c_start: (f64, f64),
    ) -> Result<NurbsSurface<Vector4>> {
        // Keep samples starting at `c_start` through the far end of the meridian.
        let mut pts: Vec<(f64, f64)> = vec![c_start];
        let d_start = (c_start.0 - self.samples[0].r).hypot(c_start.1 - self.samples[0].z);
        for s in &self.samples {
            let d = (s.r - self.samples[0].r).hypot(s.z - self.samples[0].z);
            if d > d_start + 1.0e-9 {
                pts.push((s.r, s.z));
            }
        }
        if pts.len() < 2 {
            pts.push(self.far_endpoint());
        }
        let e3 = axis.dir;
        let seed = if e3.x.abs() < 0.9 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let e1 = seed.cross(e3).normalize();
        let e2 = e3.cross(e1).normalize();
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let rows: Vec<Vec<Vector4>> = pts
            .iter()
            .map(|&(r, z)| {
                let c = axis.origin + e3 * z;
                let ring = [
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
                ring.into_iter()
                    .map(|(p, wt)| Vector4::new(p.x * wt, p.y * wt, p.z * wt, wt))
                    .collect()
            })
            .collect();
        let knot_u = KnotVector::uniform_knot(1, rows.len() - 1);
        let knot_v = KnotVector::from(vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ]);
        Ok(NurbsSurface::new(BsplineSurface::new(
            (knot_u, knot_v),
            rows,
        )))
    }

    /// Intersects the ray `(r0, z0) + u * (gr, gz)` (`u > 0`) with this meridian polyline.
    fn intersect_ray(&self, origin: (f64, f64), dir: (f64, f64)) -> Option<(f64, f64)> {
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
    let center = p0 + ((a * b2 - b * a2).cross(n)) / denom;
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

/// Computes the exact analytic chamfer conical frustum for a coaxial circular edge.
fn chamfer_coaxial_revolution(
    shell: &mut Shell,
    f1_idx: usize,
    f2_idx: usize,
    edge: &Edge,
    axis: RevolutionAxis,
    spec: ChamferSpec,
) -> Result<()> {
    let s1 = shell[f1_idx].oriented_surface();
    let s2 = shell[f2_idx].oriented_surface();
    let m1 = MeridianProfile::from_surface(&s1, axis).ok_or(FilletError::GeometryFailed {
        context: "extract meridian profile of face 1",
    })?;
    let m2 = MeridianProfile::from_surface(&s2, axis).ok_or(FilletError::GeometryFailed {
        context: "extract meridian profile of face 2",
    })?;

    let (d1, c1, t1_away) = match spec {
        ChamferSpec::Symmetric(d) => {
            let (c1, t1) = m1.at_arc_length(d).ok_or(FilletError::DegenerateEdge)?;
            (d, c1, t1)
        }
        ChamferSpec::TwoDistances { d1, .. } => {
            let (c1, t1) = m1.at_arc_length(d1).ok_or(FilletError::DegenerateEdge)?;
            (d1, c1, t1)
        }
        ChamferSpec::DistanceAngle { distance, .. } => {
            let (c1, t1) = m1
                .at_arc_length(distance)
                .ok_or(FilletError::DegenerateEdge)?;
            (distance, c1, t1)
        }
    };
    let _ = d1;

    let c2 = match spec {
        ChamferSpec::Symmetric(d) => m2.at_arc_length(d).ok_or(FilletError::DegenerateEdge)?.0,
        ChamferSpec::TwoDistances { d2, .. } => {
            m2.at_arc_length(d2).ok_or(FilletError::DegenerateEdge)?.0
        }
        ChamferSpec::DistanceAngle { angle_rad, .. } => {
            // Meridian tangent pointing toward the rim.
            let t1_rim = (-t1_away.0, -t1_away.1);
            // Candidate normal directions perpendicular to t1_rim in the (r, z) plane.
            let (sin_a, cos_a) = angle_rad.sin_cos();
            let n_a = (t1_rim.1, -t1_rim.0);
            let n_b = (-t1_rim.1, t1_rim.0);
            let g_a = (
                t1_rim.0 * cos_a - n_a.0 * sin_a,
                t1_rim.1 * cos_a - n_a.1 * sin_a,
            );
            let g_b = (
                t1_rim.0 * cos_a - n_b.0 * sin_a,
                t1_rim.1 * cos_a - n_b.1 * sin_a,
            );
            m2.intersect_ray(c1, g_a)
                .or_else(|| m2.intersect_ray(c1, g_b))
                .ok_or(FilletError::GeometryFailed {
                    context: "distance-angle chamfer ray missed face 2 meridian",
                })?
        }
    };

    if c1.0 < -TOLERANCE || c2.0 < -TOLERANCE {
        return Err(FilletError::DegenerateEdge);
    }

    let cone_surface = build_conical_frustum_surface(axis, c1, c2)?;
    let _ = (edge, PI);

    // Build exact closed circle boundary edges at c1 and c2, plus trimmed
    // revolution faces f1 and f2 sharing the exact contact circles so the
    // shell stays watertight.
    let e3 = axis.dir;
    let seed = if e3.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = seed.cross(e3).normalize();
    let v1 = Vertex::new(axis.origin + e3 * c1.1 + e1 * c1.0);
    let v2 = Vertex::new(axis.origin + e3 * c2.1 + e1 * c2.0);
    let ring1_curve = cone_surface.curve_u(0);
    let ring2_curve = cone_surface.curve_u(1);
    let seam_curve = line_nurbs_curve(v1.point(), v2.point());

    let e_ring1 = Edge::new(&v1, &v1, Curve::NurbsCurve(ring1_curve));
    let e_ring2 = Edge::new(&v2, &v2, Curve::NurbsCurve(ring2_curve));
    let e_seam = Edge::new(&v1, &v2, Curve::NurbsCurve(seam_curve));

    let wire = Wire::from(vec![
        e_ring1.clone(),
        e_seam.clone(),
        e_ring2.inverse(),
        e_seam.inverse(),
    ]);
    let chamfer_face =
        Face::try_new(vec![wire], cone_surface).map_err(|_| FilletError::GeometryFailed {
            context: "build conical frustum chamfer face",
        })?;

    // Rebuild trimmed f1 and f2 sharing `e_ring1` and `e_ring2` when both
    // meridians start on the rim and end at a pole/axis vertex.
    let far1 = m1.far_endpoint();
    let far2 = m2.far_endpoint();
    if far1.0 <= 1.0e-5 && far2.0 <= 1.0e-5 {
        let surf1_new = m1.build_trimmed_surface(axis, c1)?;
        let surf2_new = m2.build_trimmed_surface(axis, c2)?;
        let v_far1 = Vertex::new(axis.origin + e3 * far1.1);
        let v_far2 = Vertex::new(axis.origin + e3 * far2.1);
        let seam1_curve = line_nurbs_curve(v1.point(), v_far1.point());
        let seam2_curve = line_nurbs_curve(v2.point(), v_far2.point());
        let e_seam1 = Edge::new(&v1, &v_far1, Curve::NurbsCurve(seam1_curve));
        let e_seam2 = Edge::new(&v2, &v_far2, Curve::NurbsCurve(seam2_curve));
        let w1 = Wire::from(vec![e_ring1.inverse(), e_seam1.clone(), e_seam1.inverse()]);
        let w2 = Wire::from(vec![e_ring2.clone(), e_seam2.clone(), e_seam2.inverse()]);
        let new_f1 =
            Face::try_new(vec![w1], surf1_new).map_err(|_| FilletError::GeometryFailed {
                context: "build trimmed face 1 for coaxial chamfer",
            })?;
        let new_f2 =
            Face::try_new(vec![w2], surf2_new).map_err(|_| FilletError::GeometryFailed {
                context: "build trimmed face 2 for coaxial chamfer",
            })?;
        shell[f1_idx] = new_f1;
        shell[f2_idx] = new_f2;
    }
    shell.push(chamfer_face);
    let _ = ShellCondition::Closed;
    Ok(())
}

/// General ruled chamfer surface builder for arbitrary curved edges.
fn chamfer_general_ruled(
    shell: &mut Shell,
    f1_idx: usize,
    f2_idx: usize,
    edge: &Edge,
    spec: ChamferSpec,
) -> Result<()> {
    let s1 = shell[f1_idx].oriented_surface();
    let s2 = shell[f2_idx].oriented_surface();
    let curve = edge.oriented_curve();
    let (t0, t1) = curve.range_tuple();
    let samples = 16;

    let mut row1: Vec<Point3> = Vec::with_capacity(samples + 1);
    let mut row2: Vec<Point3> = Vec::with_capacity(samples + 1);

    for i in 0..=samples {
        let t = t0 + (t1 - t0) * i as f64 / samples as f64;
        let p = curve.evaluate(t);
        let der = curve.der(t);
        let der_len = der.magnitude();
        if !(der_len.is_finite() && der_len > TOLERANCE) {
            return Err(FilletError::DegenerateEdge);
        }
        let tangent = der / der_len;
        let (u1, v1) =
            s1.search_nearest_parameter(p, None, 50)
                .ok_or(FilletError::GeometryFailed {
                    context: "project edge point onto face 1",
                })?;
        let (u2, v2) =
            s2.search_nearest_parameter(p, None, 50)
                .ok_or(FilletError::GeometryFailed {
                    context: "project edge point onto face 2",
                })?;
        let n1 = s1.normal(u1, v1).normalize();
        let n2 = s2.normal(u2, v2).normalize();
        let mut b1 = n1.cross(tangent).normalize();
        if b1.dot(n2) > 0.0 {
            b1 = -b1;
        }
        let mut b2 = n2.cross(tangent).normalize();
        if b2.dot(n1) > 0.0 {
            b2 = -b2;
        }
        let (d1, d2) = planar_chamfer_distances(tangent, n1, n2, spec)?;
        let c1_guess = p + b1 * d1;
        let (cu1, cv1) = s1
            .search_nearest_parameter(c1_guess, Some((u1, v1)), 50)
            .ok_or(FilletError::GeometryFailed {
                context: "project C1 onto face 1",
            })?;
        let c2_guess = p + b2 * d2;
        let (cu2, cv2) = s2
            .search_nearest_parameter(c2_guess, Some((u2, v2)), 50)
            .ok_or(FilletError::GeometryFailed {
                context: "project C2 onto face 2",
            })?;
        row1.push(s1.subs(cu1, cv1));
        row2.push(s2.subs(cu2, cv2));
    }

    let knot_u = KnotVector::bezier_knot(1);
    let knot_v = KnotVector::uniform_knot(1, samples);
    let ruled = NurbsSurface::from(BsplineSurface::new(
        (knot_u, knot_v),
        vec![row1.clone(), row2.clone()],
    ));
    let c1_curve = NurbsCurve::from(BsplineCurve::new(
        KnotVector::uniform_knot(1, samples),
        row1.clone(),
    ));
    let c2_curve = NurbsCurve::from(BsplineCurve::new(
        KnotVector::uniform_knot(1, samples),
        row2.clone(),
    ));
    let v1f = Vertex::new(row1[0]);
    let v1b = Vertex::new(row1[samples]);
    let v2f = Vertex::new(row2[0]);
    let v2b = Vertex::new(row2[samples]);
    let e1 = Edge::new(&v1f, &v1b, Curve::NurbsCurve(c1_curve));
    let e2 = Edge::new(&v2f, &v2b, Curve::NurbsCurve(c2_curve));
    let ef = Edge::new(
        &v1f,
        &v2f,
        Curve::NurbsCurve(line_nurbs_curve(row1[0], row2[0])),
    );
    let eb = Edge::new(
        &v1b,
        &v2b,
        Curve::NurbsCurve(line_nurbs_curve(row1[samples], row2[samples])),
    );
    let face = Face::try_new(
        vec![Wire::from(vec![e1, eb, e2.inverse(), ef.inverse()])],
        ruled,
    )
    .map_err(|_| FilletError::GeometryFailed {
        context: "build general ruled chamfer face",
    })?;
    shell.push(face);
    Ok(())
}

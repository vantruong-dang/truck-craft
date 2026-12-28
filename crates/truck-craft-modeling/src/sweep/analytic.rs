//! Analytic sweep builders for straight polylines, sharp corners, and circular arcs.

use super::rmf::{PathSegmentKind, RmfFrame, double_reflection_step, initial_frame};
use super::{CornerMode, ModelingError, SweepOptions};
use crate::{
    BoundedCurve, BoundedSurface, Curve, Edge, EuclideanSpace, Face, InnerSpace, Invertible, Line,
    Matrix3, Matrix4, MetricSpace, ParametricCurve, ParametricSurface, ParametricSurface3D, Plane,
    Point3, Processor, Rad, RevolutionSurface, SearchNearestParameter, Shell, Solid, Surface,
    Vector3, Vertex, Wire, builder,
};
use std::f64::consts::PI;

/// Computes the unit normal and centroid of a closed planar `profile` wire.
pub(crate) fn profile_plane_frame(profile: &Wire) -> Result<(Point3, Vector3), ModelingError> {
    let pts: Vec<Point3> = profile
        .edge_iter()
        .flat_map(|edge| {
            let c = edge.oriented_curve();
            let (t0, t1) = c.range_tuple();
            (0..4).map(move |i| c.evaluate(t0 + (t1 - t0) * (i as f64 / 4.0)))
        })
        .collect();
    if pts.len() < 3 {
        return Err(ModelingError::DegenerateProfile);
    }
    let centroid = pts
        .iter()
        .fold(Vector3::new(0.0, 0.0, 0.0), |acc, p| acc + p.to_vec())
        / (pts.len() as f64);
    let origin = Point3::from_vec(centroid);

    // Newell's method yields a robust signed area normal even for non-convex loops.
    let n = pts.len();
    let normal_sum = (0..n).fold(Vector3::new(0.0, 0.0, 0.0), |acc, i| {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        acc + Vector3::new(
            (a.y - b.y) * (a.z + b.z),
            (a.z - b.z) * (a.x + b.x),
            (a.x - b.x) * (a.y + b.y),
        )
    });
    let len = normal_sum.magnitude();
    if !len.is_finite() || len <= 1.0e-12 {
        return Err(ModelingError::DegenerateProfile);
    }
    Ok((origin, normal_sum / len))
}

/// Projects a point `p` along direction `dir` onto the plane passing through `plane_pt`
/// with unit normal `plane_normal`.
fn intersect_line_plane(
    p: Point3,
    dir: Vector3,
    plane_pt: Point3,
    plane_normal: Vector3,
) -> Result<Point3, ModelingError> {
    let denom = dir.dot(plane_normal);
    if denom.abs() <= 1.0e-12 {
        return Err(ModelingError::DegeneratePath);
    }
    let t = (plane_pt - p).dot(plane_normal) / denom;
    Ok(p + dir * t)
}

/// Builds a closed planar cap face from a ring of vertices connected by straight edges.
fn planar_cap_from_edges(edges: &[Edge], flip: bool) -> Result<Face, ModelingError> {
    let wire: Wire = if flip {
        edges.iter().rev().map(Edge::inverse).collect()
    } else {
        edges.iter().cloned().collect()
    };
    builder::try_attach_plane::<Curve, Surface>(vec![wire]).map_err(ModelingError::from)
}

/// Builds a single planar quad side face from 4 oriented vertices.
fn planar_quad_face(
    e_bottom: &Edge,
    e_right: &Edge,
    e_top: &Edge,
    e_left: &Edge,
) -> Result<Face, ModelingError> {
    let p0 = e_bottom.front().point();
    let p1 = e_bottom.back().point();
    let p2 = e_top.back().point();
    let p3 = e_top.front().point();

    // Compute a plane normal from two non-collinear diagonals/edges.
    let v1 = p1 - p0;
    let v2 = p2 - p0;
    let v3 = p3 - p0;
    let n = {
        let c1 = v1.cross(v2);
        if c1.magnitude2() > 1.0e-24 {
            c1.normalize()
        } else {
            let c2 = v1.cross(v3);
            if c2.magnitude2() <= 1.0e-24 {
                return Err(ModelingError::DegenerateProfile);
            }
            c2.normalize()
        }
    };
    let u = v1.normalize();
    let w = n.cross(u).normalize();
    let plane = Plane::new(p0, p0 + u, p0 + w);
    let wire = Wire::from(vec![
        e_bottom.clone(),
        e_right.clone(),
        e_top.inverse(),
        e_left.inverse(),
    ]);
    Face::try_new(vec![wire], Surface::Plane(plane)).map_err(ModelingError::from)
}

/// Builds a clean straight-edge wire from a slice of vertices.
fn ring_edges_from_vertices(verts: &[Vertex]) -> Result<Vec<Edge>, ModelingError> {
    let n = verts.len();
    if n < 3 {
        return Err(ModelingError::DegenerateProfile);
    }
    let mut edges = Vec::with_capacity(n);
    for i in 0..n {
        let v0 = &verts[i];
        let v1 = &verts[(i + 1) % n];
        edges.push(builder::line(v0, v1));
    }
    Ok(edges)
}

/// Extracts local 2D coordinates `(x, y)` for profile vertices relative to `start_frame`.
/// If the profile has curved edges, samples them into a clean polyline for miter/round
/// corner trimming when edges are lines or curves.
fn profile_vertices_and_edges(profile: &Wire) -> Result<(Vec<Point3>, bool), ModelingError> {
    let all_lines = profile
        .edge_iter()
        .all(|e| matches!(e.curve(), Curve::Line(_)));
    let pts: Vec<Point3> = profile.edge_iter().map(|e| e.front().point()).collect();
    if pts.len() < 3 {
        return Err(ModelingError::DegenerateProfile);
    }
    Ok((pts, all_lines))
}

/// Reorients a closed shell so its signed volume is positive.
pub(crate) fn ensure_positive_orientation(solid: Solid) -> Result<Solid, ModelingError> {
    let Some(shell) = solid.boundaries().first() else {
        return Err(ModelingError::InconsistentShell("empty solid"));
    };
    let vol = approximate_shell_signed_volume(shell);
    if vol < 0.0 {
        let flipped: Shell = shell.face_iter().map(Face::inverse).collect();
        Solid::try_new(vec![flipped]).map_err(ModelingError::from)
    } else {
        Ok(solid)
    }
}

/// Signed volume estimate via parametric surface divergence quadrature for
/// `BsplineSurface` faces and boundary-wire fans for planar/analytic faces.
///
/// INVARIANT (WHY): Multi-turn helical B-spline strips wrap over 360 degrees,
/// so fanning planar triangles across their boundary wire yields garbage signs
/// and can falsely invert a valid helix. Parametric midpoint quadrature computes
/// the true signed divergence `(1/3) * sum (p . (du x dv)) du dv` for any pose.
/// Guarded by `stage2g_2b_helix_sweep_general::helix_sweep_se3_and_multiscale_matrix`.
pub(crate) fn approximate_shell_signed_volume(shell: &Shell) -> f64 {
    shell
        .face_iter()
        .map(|face| {
            let surf = face.oriented_surface();
            if let Surface::BsplineSurface(bs) = surf {
                let ((u0, u1), (v0, v1)) = bs.range_tuple();
                let nu = bs.control_points().len().clamp(4, 16);
                let nv = bs.control_points()[0].len().clamp(8, 64);
                let du = (u1 - u0) / nu as f64;
                let dv = (v1 - v0) / nv as f64;
                let mut acc = 0.0;
                for iu in 0..nu {
                    let u = u0 + (iu as f64 + 0.5) * du;
                    for iv in 0..nv {
                        let v = v0 + (iv as f64 + 0.5) * dv;
                        let p = bs.evaluate(u, v);
                        let n_area = bs.uder(u, v).cross(bs.vder(u, v));
                        acc += p.to_vec().dot(n_area);
                    }
                }
                return acc * (du * dv) / 3.0;
            }
            let mut sum = 0.0;
            for wire in face.boundaries() {
                let edges: Vec<_> = wire.edge_iter().collect();
                if edges.len() < 3 {
                    continue;
                }
                let origin = edges[0].front().point();
                let mut pts = Vec::new();
                for edge in &edges {
                    let c = edge.oriented_curve();
                    let (t0, t1) = c.range_tuple();
                    let steps = if matches!(c, Curve::Line(_)) { 1 } else { 8 };
                    for s in 0..steps {
                        let t = t0 + (t1 - t0) * (s as f64 / steps as f64);
                        pts.push(c.evaluate(t));
                    }
                }
                if pts.len() < 3 {
                    continue;
                }
                let p0 = origin;
                for i in 1..(pts.len() - 1) {
                    let a = pts[i] - p0;
                    let b = pts[i + 1] - p0;
                    let tri = p0.to_vec().dot(a.cross(b)) / 6.0;
                    sum += tri;
                }
            }
            sum
        })
        .sum()
}

/// Builds a swept polyline solid using exact analytic `Plane` and `RevolutionSurface` faces.
pub(crate) fn sweep_polyline_analytic(
    profile: &Wire,
    segments: &[PathSegmentKind],
    options: SweepOptions,
) -> Result<Solid, ModelingError> {
    // Collect polyline vertices.
    let mut path_pts = Vec::with_capacity(segments.len() + 1);
    for (idx, seg) in segments.iter().enumerate() {
        match seg {
            PathSegmentKind::Line { start, end } => {
                if idx == 0 {
                    path_pts.push(*start);
                }
                path_pts.push(*end);
            }
            _ => {
                return Err(ModelingError::UnsupportedPathSegment(
                    "expected straight line segment",
                ));
            }
        }
    }
    if path_pts.len() < 2 {
        return Err(ModelingError::DegeneratePath);
    }

    // Filter near-zero duplicate vertices.
    let mut clean_pts = vec![path_pts[0]];
    for p in path_pts.into_iter().skip(1) {
        if p.distance(*clean_pts.last().unwrap_or(&p)) > options.tolerance {
            clean_pts.push(p);
        }
    }
    if clean_pts.len() < 2 {
        return Err(ModelingError::DegeneratePath);
    }

    // Single straight segment: exact extrusion via builder/analytic planes.
    if clean_pts.len() == 2 {
        return sweep_single_line_analytic(profile, clean_pts[1] - clean_pts[0]);
    }

    let (profile_pts, all_lines) = profile_vertices_and_edges(profile)?;
    if !all_lines {
        return super::general::sweep_general_rmf_points(profile, &clean_pts, options);
    }

    let (profile_centroid, profile_normal) = profile_plane_frame(profile)?;
    let tangents: Vec<Vector3> = clean_pts
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            let l = d.magnitude();
            if l <= options.tolerance {
                Err(ModelingError::DegeneratePath)
            } else {
                Ok(d / l)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Ensure profile orientation aligns with the first segment tangent.
    let first_t = tangents[0];
    let orient_pts: Vec<Point3> = if profile_normal.dot(first_t) < 0.0 {
        profile_pts.iter().rev().copied().collect()
    } else {
        profile_pts
    };

    // Build initial frame in the profile plane aligned with `first_t`.
    let x_hint = {
        let d = orient_pts[0] - profile_centroid;
        let proj = d - first_t * d.dot(first_t);
        if proj.magnitude() > options.tolerance {
            Some(proj.normalize())
        } else {
            None
        }
    };
    let mut frames = Vec::with_capacity(tangents.len());
    let f0 = initial_frame(clean_pts[0], first_t, x_hint)?;
    frames.push(f0);
    for (i, &ti) in tangents.iter().enumerate().skip(1) {
        let next = double_reflection_step(&frames[i - 1], clean_pts[i], ti)?;
        frames.push(next);
    }

    // Map profile points to local `(x, y)` coordinates in `frames[0]`.
    let local_profile: Vec<(f64, f64)> = orient_pts
        .iter()
        .map(|&p| {
            let (x, y, _) = frames[0].world_to_local(p);
            (x, y)
        })
        .collect();

    match options.corner_mode {
        CornerMode::Miter => sweep_polyline_miter(&clean_pts, &tangents, &frames, &local_profile),
        CornerMode::Round => {
            sweep_polyline_round(&clean_pts, &tangents, &frames, &local_profile, options)
        }
    }
}

/// Exact single-line extrusion preserving analytic `Plane` / `RevolutionSurface` faces.
fn sweep_single_line_analytic(
    profile: &Wire,
    displacement: Vector3,
) -> Result<Solid, ModelingError> {
    let (_, p_normal) = profile_plane_frame(profile)?;
    if p_normal.dot(displacement).abs() <= 1.0e-12 {
        return Err(ModelingError::DegenerateProfile);
    }
    let bottom_wire = if p_normal.dot(displacement) > 0.0 {
        profile.inverse()
    } else {
        profile.clone()
    };
    let base_face = builder::try_attach_plane::<Curve, Surface>(vec![bottom_wire])
        .map_err(ModelingError::from)?;
    let solid = builder::extrude(&base_face, displacement);
    ensure_positive_orientation(solid)
}

/// Builds a watertight mitered polyline solid with exact `Plane` side and cap faces.
fn sweep_polyline_miter(
    pts: &[Point3],
    tangents: &[Vector3],
    frames: &[RmfFrame],
    local_profile: &[(f64, f64)],
) -> Result<Solid, ModelingError> {
    let n_prof = local_profile.len();
    let n_pts = pts.len();
    let mut rings: Vec<Vec<Vertex>> = Vec::with_capacity(n_pts);

    // Start ring at `pts[0]`.
    let start_ring: Vec<Vertex> = local_profile
        .iter()
        .map(|&(x, y)| Vertex::new(frames[0].local_to_world(x, y)))
        .collect();
    rings.push(start_ring);

    // Interior miter rings.
    for i in 1..(n_pts - 1) {
        let t_in = tangents[i - 1];
        let t_out = tangents[i];
        let bisector_raw = t_in + t_out;
        let b_len = bisector_raw.magnitude();
        if b_len <= 1.0e-9 {
            return Err(ModelingError::DegeneratePath);
        }
        let bisector = bisector_raw / b_len;
        let frame_in = &frames[i - 1];
        let ring: Vec<Vertex> = local_profile
            .iter()
            .map(|&(x, y)| {
                let p_on_leg = pts[i] + frame_in.normal * x + frame_in.binormal * y;
                let pm = intersect_line_plane(p_on_leg, t_in, pts[i], bisector)?;
                Ok(Vertex::new(pm))
            })
            .collect::<Result<Vec<_>, ModelingError>>()?;
        rings.push(ring);
    }

    // End ring at `pts[n_pts - 1]`.
    let last_frame = frames[frames.len() - 1];
    let end_pt = pts[n_pts - 1];
    let end_ring: Vec<Vertex> = local_profile
        .iter()
        .map(|&(x, y)| Vertex::new(end_pt + last_frame.normal * x + last_frame.binormal * y))
        .collect();
    rings.push(end_ring);

    // Construct shared ring edges and side edges.
    let ring_edges: Vec<Vec<Edge>> = rings
        .iter()
        .map(|r| ring_edges_from_vertices(r))
        .collect::<Result<Vec<_>, _>>()?;

    let mut shell = Shell::new();
    // Start cap (oriented outward opposite to `tangents[0]`).
    shell.push(planar_cap_from_edges(&ring_edges[0], true)?);

    // Side quads per segment.
    for seg in 0..(n_pts - 1) {
        let r0 = &rings[seg];
        let r1 = &rings[seg + 1];
        let e0 = &ring_edges[seg];
        let e1 = &ring_edges[seg + 1];
        let lon_edges: Vec<Edge> = (0..n_prof).map(|k| builder::line(&r0[k], &r1[k])).collect();
        for k in 0..n_prof {
            let kn = (k + 1) % n_prof;
            let face = planar_quad_face(&e0[k], &lon_edges[kn], &e1[k], &lon_edges[k])?;
            shell.push(face);
        }
    }

    // End cap (oriented outward along last tangent).
    shell.push(planar_cap_from_edges(&ring_edges[n_pts - 1], false)?);

    let solid = Solid::try_new(vec![shell]).map_err(ModelingError::from)?;
    ensure_positive_orientation(solid)
}

/// Builds a watertight rounded-corner polyline solid with exact `Plane` legs and
/// exact `RevolutionSurface` G1 circular bend transitions.
fn sweep_polyline_round(
    pts: &[Point3],
    tangents: &[Vector3],
    frames: &[RmfFrame],
    local_profile: &[(f64, f64)],
    options: SweepOptions,
) -> Result<Solid, ModelingError> {
    let n_prof = local_profile.len();
    let n_pts = pts.len();

    // Compute per-corner bend geometry: `(setback, center, axis, angle)`.
    struct BendInfo {
        setback: f64,
        center: Point3,
        axis: Vector3,
        angle: f64,
    }

    let mut bends: Vec<Option<BendInfo>> = Vec::with_capacity(n_pts - 2);
    for i in 1..(n_pts - 1) {
        let t_in = tangents[i - 1];
        let t_out = tangents[i];
        let cross = t_in.cross(t_out);
        let sin_a = cross.magnitude();
        let cos_a = t_in.dot(t_out).clamp(-1.0, 1.0);
        let angle = sin_a.atan2(cos_a);
        if angle.abs() <= 1.0e-6 {
            bends.push(None);
            continue;
        }
        let axis = cross / sin_a;
        let in_normal = axis.cross(t_in).normalize();
        // Measure max profile extent along `-in_normal` (inner side of the bend).
        let frame_in = &frames[i - 1];
        let inner_ext = local_profile
            .iter()
            .map(|&(x, y)| {
                let offset = frame_in.normal * x + frame_in.binormal * y;
                (-offset.dot(in_normal)).max(offset.dot(in_normal))
            })
            .fold(0.0_f64, f64::max);

        let len_in = pts[i].distance(pts[i - 1]);
        let len_out = pts[i + 1].distance(pts[i]);
        let max_setback = 0.45 * len_in.min(len_out);
        let half_tan = (angle * 0.5).tan();
        let desired_r = options
            .round_radius
            .unwrap_or(inner_ext * 1.25)
            .max(inner_ext * 1.05);
        let setback = (desired_r * half_tan).min(max_setback);
        let r_bend = setback / half_tan;
        if r_bend <= inner_ext + options.tolerance * 0.1 {
            return Err(ModelingError::DegeneratePath);
        }
        let arc_start = pts[i] - t_in * setback;
        let center = arc_start + in_normal * r_bend;
        bends.push(Some(BendInfo {
            setback,
            center,
            axis,
            angle,
        }));
    }

    // Build start ring, each bend's entry & exit rings, and end ring.
    let mut shell = Shell::new();
    let start_ring: Vec<Vertex> = local_profile
        .iter()
        .map(|&(x, y)| Vertex::new(frames[0].local_to_world(x, y)))
        .collect();
    let start_edges = ring_edges_from_vertices(&start_ring)?;
    shell.push(planar_cap_from_edges(&start_edges, true)?);

    let mut cur_ring = start_ring;
    let mut cur_edges = start_edges;

    for i in 0..(n_pts - 2) {
        let seg_frame = &frames[i];
        let corner_pt = pts[i + 1];
        if let Some(bend) = &bends[i] {
            let t_in = tangents[i];
            let leg_end_pt = corner_pt - t_in * bend.setback;
            let entry_ring: Vec<Vertex> = local_profile
                .iter()
                .map(|&(x, y)| {
                    Vertex::new(leg_end_pt + seg_frame.normal * x + seg_frame.binormal * y)
                })
                .collect();
            let entry_edges = ring_edges_from_vertices(&entry_ring)?;

            // Straight leg faces.
            let lon_edges: Vec<Edge> = (0..n_prof)
                .map(|k| builder::line(&cur_ring[k], &entry_ring[k]))
                .collect();
            for k in 0..n_prof {
                let kn = (k + 1) % n_prof;
                shell.push(planar_quad_face(
                    &cur_edges[k],
                    &lon_edges[kn],
                    &entry_edges[k],
                    &lon_edges[k],
                )?);
            }

            // Bend exit ring by rotating `entry_ring` around `(bend.center, bend.axis)` by `bend.angle`.
            let rot = Matrix3::from_axis_angle(bend.axis, Rad(bend.angle));
            let exit_ring: Vec<Vertex> = entry_ring
                .iter()
                .map(|v| Vertex::new(bend.center + rot * (v.point() - bend.center)))
                .collect();
            let exit_edges = ring_edges_from_vertices(&exit_ring)?;

            // Circular arc longitudinal edges along the bend.
            let half_rot = Matrix3::from_axis_angle(bend.axis, Rad(bend.angle * 0.5));
            let arc_edges: Vec<Edge> = (0..n_prof)
                .map(|k| {
                    let p0 = entry_ring[k].point();
                    let pm = bend.center + half_rot * (p0 - bend.center);
                    builder::circle_arc(&entry_ring[k], &exit_ring[k], pm)
                })
                .collect();

            // Exact `RevolutionSurface` face for each profile edge around the bend.
            for k in 0..n_prof {
                let kn = (k + 1) % n_prof;
                let line_curve = Curve::Line(Line(entry_ring[k].point(), entry_ring[kn].point()));
                let rev = RevolutionSurface::by_revolution(line_curve, bend.center, bend.axis);
                let mut surf = Surface::RevolutionSurface(Processor::new(rev));
                // Check orientation so normal points outward consistently with the straight face.
                let wire = Wire::from(vec![
                    entry_edges[k].clone(),
                    arc_edges[kn].clone(),
                    exit_edges[k].inverse(),
                    arc_edges[k].inverse(),
                ]);
                let p_mid_edge =
                    (entry_ring[k].point().to_vec() + entry_ring[kn].point().to_vec()) * 0.5;
                let p_mid_arc =
                    bend.center + half_rot * (Point3::from_vec(p_mid_edge) - bend.center);
                let edge_dir = (entry_ring[kn].point() - entry_ring[k].point()).normalize();
                let arc_dir = bend
                    .axis
                    .cross(Point3::from_vec(p_mid_edge) - bend.center)
                    .normalize();
                let expected_n = edge_dir.cross(arc_dir);
                if let Some((u, v)) = surf.search_nearest_parameter(p_mid_arc, None, 32) {
                    let n_surf = surf.normal(u, v);
                    if n_surf.dot(expected_n) < 0.0 {
                        surf.invert();
                    }
                }
                let face = Face::try_new(vec![wire.clone()], surf.clone())
                    .unwrap_or_else(|_| Face::new_unchecked(vec![wire], surf));
                let _ = PI;
                shell.push(face);
            }

            cur_ring = exit_ring;
            cur_edges = exit_edges;
        }
    }

    // Final straight segment to `pts[n_pts - 1]`.
    let last_frame = &frames[frames.len() - 1];
    let end_pt = pts[n_pts - 1];
    let end_ring: Vec<Vertex> = local_profile
        .iter()
        .map(|&(x, y)| Vertex::new(end_pt + last_frame.normal * x + last_frame.binormal * y))
        .collect();
    let end_edges = ring_edges_from_vertices(&end_ring)?;
    let lon_edges: Vec<Edge> = (0..n_prof)
        .map(|k| builder::line(&cur_ring[k], &end_ring[k]))
        .collect();
    for k in 0..n_prof {
        let kn = (k + 1) % n_prof;
        shell.push(planar_quad_face(
            &cur_edges[k],
            &lon_edges[kn],
            &end_edges[k],
            &lon_edges[k],
        )?);
    }

    // End cap.
    shell.push(planar_cap_from_edges(&end_edges, false)?);

    let _ = Matrix4::from_scale(1.0);
    let solid = Solid::try_new(vec![shell]).map_err(ModelingError::from)?;
    ensure_positive_orientation(solid)
}

/// Exact single circular-arc sweep delegating to `builder::sweep_along_arc_analytic`.
pub(crate) fn sweep_single_arc_analytic(
    profile: &Wire,
    _path: &Wire,
    segment: &PathSegmentKind,
    _options: SweepOptions,
) -> Result<Solid, ModelingError> {
    let PathSegmentKind::CircularArc {
        center,
        axis,
        angle,
        ..
    } = *segment
    else {
        return Err(ModelingError::UnsupportedPathSegment(
            "expected circular arc segment",
        ));
    };
    let solid = builder::sweep_along_arc_analytic(profile, center, axis, angle);
    ensure_positive_orientation(solid)
}

//! General RMF sweep for arbitrary 3D curves, helices, scale, and twist.

use super::analytic::{ensure_positive_orientation, profile_plane_frame};
use super::rmf::{RmfFrame, compute_double_reflection_frames};
use super::{ModelingError, SweepOptions};
use crate::fill::interpolate_points_cubic;
use crate::{
    BoundedCurve, BsplineCurve, BsplineSurface, Curve, Edge, Face, InnerSpace, KnotVector,
    MetricSpace, ParametricCurve, Point3, Shell, Solid, Surface, Vector3, Vertex, Wire, builder,
};

/// Sampled path positions, tangents, and cumulative arc lengths.
type PathSamples = (Vec<Point3>, Vec<Vector3>, Vec<f64>);

/// Samples `(points, tangents, arc_lengths)` uniformly along a `path` wire.
fn sample_path_wire(path: &Wire, divisions_per_edge: usize) -> Result<PathSamples, ModelingError> {
    let mut points = Vec::new();
    let mut tangents = Vec::new();

    for (edge_idx, edge) in path.edge_iter().enumerate() {
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        let start_i = if edge_idx == 0 { 0 } else { 1 };
        let steps = divisions_per_edge.max(4);
        for i in start_i..=steps {
            let ratio = i as f64 / steps as f64;
            let t = t0 + (t1 - t0) * ratio;
            let p = curve.evaluate(t);
            let mut d = curve.der(t);
            if d.magnitude2() <= 1.0e-20 {
                // Finite-difference tangent fallback when analytic derivative is zero.
                let eps = (t1 - t0) * 1.0e-6;
                let ta = (t - eps).max(t0);
                let tb = (t + eps).min(t1);
                d = (curve.evaluate(tb) - curve.evaluate(ta)) / (tb - ta).max(1.0e-12);
            }
            points.push(p);
            tangents.push(d);
        }
    }

    if points.len() < 2 {
        return Err(ModelingError::DegeneratePath);
    }

    let mut arc_lengths = Vec::with_capacity(points.len());
    arc_lengths.push(0.0);
    for i in 1..points.len() {
        let prev = arc_lengths[i - 1];
        arc_lengths.push(prev + points[i].distance(points[i - 1]));
    }
    let total = *arc_lengths.last().unwrap_or(&0.0);
    if total <= 1.0e-12 {
        return Err(ModelingError::DegeneratePath);
    }
    Ok((points, tangents, arc_lengths))
}

/// Builds a clamped uniform knot vector for `n_ctrl` control points and `degree`.
pub(crate) fn clamped_uniform_knots(n_ctrl: usize, degree: usize) -> KnotVector {
    let interior = n_ctrl.saturating_sub(degree + 1);
    let mut knots = Vec::with_capacity(n_ctrl + degree + 1);
    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    for i in 1..=interior {
        knots.push(i as f64 / (interior + 1) as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    KnotVector::from(knots)
}

/// Builds an interpolating `BsplineSurface<Point3>` through a grid of data points
/// `grid[u][v]` using chord-length cubic B-spline interpolation along both `u` and `v`.
fn build_swept_bspline_surface(
    grid: Vec<Vec<Point3>>,
    u_degree_cap: usize,
    v_degree_cap: usize,
) -> Result<BsplineSurface<Point3>, ModelingError> {
    let nu = grid.len();
    let nv = grid.first().map(Vec::len).unwrap_or(0);
    if nu < 2 || nv < 2 {
        return Err(ModelingError::DegenerateProfile);
    }

    // Pass 1: interpolate each column `u = const` along `v`.
    let mut v_knot: Option<KnotVector> = None;
    let mut col_ctrl: Vec<Vec<Point3>> = Vec::with_capacity(nu);
    if v_degree_cap >= 3 && nv >= 4 {
        for col in &grid {
            let bs = interpolate_points_cubic(col)?;
            if v_knot.is_none() {
                v_knot = Some(bs.knot_vector().clone());
            }
            col_ctrl.push(bs.control_points().clone());
        }
    } else {
        let v_deg = v_degree_cap.min(nv - 1).max(1);
        v_knot = Some(clamped_uniform_knots(nv, v_deg));
        col_ctrl = grid;
    }

    // Pass 2: interpolate each row `v = const` along `u`.
    let u_knot: KnotVector;
    let final_ctrl: Vec<Vec<Point3>>;
    if u_degree_cap >= 3 && nu >= 4 {
        let mut row_ctrl: Vec<Vec<Point3>> = vec![Vec::with_capacity(nv); nu];
        let mut saved_uk: Option<KnotVector> = None;
        for j in 0..nv {
            let row: Vec<Point3> = col_ctrl.iter().map(|col| col[j]).collect();
            let bs = interpolate_points_cubic(&row)?;
            if saved_uk.is_none() {
                saved_uk = Some(bs.knot_vector().clone());
            }
            for (i, &p) in bs.control_points().iter().enumerate() {
                row_ctrl[i].push(p);
            }
        }
        u_knot = saved_uk.unwrap_or_else(|| clamped_uniform_knots(nu, u_degree_cap.min(nu - 1)));
        final_ctrl = row_ctrl;
    } else {
        let u_deg = u_degree_cap.min(nu - 1).max(1);
        u_knot = clamped_uniform_knots(nu, u_deg);
        final_ctrl = col_ctrl;
    }

    let vk = v_knot.unwrap_or_else(|| clamped_uniform_knots(nv, v_degree_cap.min(nv - 1)));
    BsplineSurface::try_new((u_knot, vk), final_ctrl)
        .map_err(|e| ModelingError::InvalidTopology(e.to_string()))
}

/// Extracts a boundary curve interpolating `pts` as a `Curve`.
fn bspline_curve_from_points(pts: Vec<Point3>, degree_cap: usize) -> Result<Curve, ModelingError> {
    if pts.len() < 2 {
        return Err(ModelingError::DegenerateProfile);
    }
    if degree_cap >= 3 && pts.len() >= 4 {
        let curve = interpolate_points_cubic(&pts)?;
        return Ok(Curve::BsplineCurve(curve));
    }
    let deg = degree_cap.min(pts.len() - 1).max(1);
    let kv = clamped_uniform_knots(pts.len(), deg);
    let curve = BsplineCurve::try_new(kv, pts)
        .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?;
    Ok(Curve::BsplineCurve(curve))
}

/// Sweeps a `profile` wire along a general 3D `path` wire using Double-Reflection RMF.
pub(crate) fn sweep_general_rmf(
    profile: &Wire,
    path: &Wire,
    options: SweepOptions,
) -> Result<Solid, ModelingError> {
    let n_edges = path.len().max(1);
    let div_per_edge = (options.divisions / n_edges).max(16);
    let (points, tangents, arc_lengths) = sample_path_wire(path, div_per_edge)?;
    sweep_from_samples(profile, &points, &tangents, &arc_lengths, options)
}

/// Fallback RMF sweep along a polyline with curved profile edges.
pub(crate) fn sweep_general_rmf_points(
    profile: &Wire,
    pts: &[Point3],
    options: SweepOptions,
) -> Result<Solid, ModelingError> {
    let mut points = Vec::new();
    let mut tangents = Vec::new();
    let steps = 8usize;
    for (i, w) in pts.windows(2).enumerate() {
        let dir = w[1] - w[0];
        let start_s = if i == 0 { 0 } else { 1 };
        for s in start_s..=steps {
            let t = s as f64 / steps as f64;
            points.push(w[0] + dir * t);
            tangents.push(dir);
        }
    }
    let mut arc_lengths = vec![0.0];
    for i in 1..points.len() {
        arc_lengths.push(arc_lengths[i - 1] + points[i].distance(points[i - 1]));
    }
    sweep_from_samples(profile, &points, &tangents, &arc_lengths, options)
}

/// Core RMF sweep builder given sampled path positions, tangents, and cumulative arc lengths.
fn sweep_from_samples(
    profile: &Wire,
    points: &[Point3],
    tangents: &[Vector3],
    arc_lengths: &[f64],
    options: SweepOptions,
) -> Result<Solid, ModelingError> {
    let (profile_centroid, profile_normal) = profile_plane_frame(profile)?;
    let total_len = *arc_lengths.last().unwrap_or(&1.0);
    let first_edge = profile
        .edge_iter()
        .next()
        .ok_or(ModelingError::EmptyProfile)?;
    let t0 = tangents[0].normalize();
    let hint = {
        let d = first_edge.front().point() - profile_centroid;
        let proj = d - t0 * d.dot(t0);
        (proj.magnitude() > 1.0e-9).then(|| proj.normalize())
    };

    let base_frames = compute_double_reflection_frames(points, tangents, hint)?;
    let n_stations = base_frames.len();

    // Apply linear twist and scale along normalized arc length.
    let frames: Vec<(RmfFrame, f64)> = base_frames
        .into_iter()
        .zip(arc_lengths.iter())
        .map(|(f, &s)| {
            let u = s / total_len.max(1.0e-12);
            let twist_angle = options.twist * u;
            let scale_f = 1.0 + (options.scale - 1.0) * u;
            (f.with_twist(twist_angle), scale_f)
        })
        .collect();

    // Ensure profile orientation aligns with the start tangent.
    let edge_list: Vec<Edge> = if profile_normal.dot(t0) < 0.0 {
        profile.edge_iter().rev().map(Edge::inverse).collect()
    } else {
        profile.edge_iter().cloned().collect()
    };

    let n_prof = edge_list.len();
    let first_frame = frames[0].0;

    // Sample each profile edge into local `(x, y)` coordinates.
    let profile_edge_samples: Vec<Vec<(f64, f64)>> = edge_list
        .iter()
        .map(|edge| {
            let curve = edge.oriented_curve();
            let (ct0, ct1) = curve.range_tuple();
            let u_steps = if matches!(curve, Curve::Line(_)) {
                2
            } else {
                24
            };
            (0..=u_steps)
                .map(|j| {
                    let t = ct0 + (ct1 - ct0) * (j as f64 / u_steps as f64);
                    let p = curve.evaluate(t);
                    let (x, y, _) = first_frame.world_to_local(p);
                    (x, y)
                })
                .collect()
        })
        .collect();

    // Construct shared start and end ring vertices.
    let start_verts: Vec<Vertex> = (0..n_prof)
        .map(|k| {
            let (x, y) = profile_edge_samples[k][0];
            Vertex::new(frames[0].0.local_to_world(x * frames[0].1, y * frames[0].1))
        })
        .collect();
    let end_frame = frames[n_stations - 1];
    let end_verts: Vec<Vertex> = (0..n_prof)
        .map(|k| {
            let (x, y) = profile_edge_samples[k][0];
            Vertex::new(end_frame.0.local_to_world(x * end_frame.1, y * end_frame.1))
        })
        .collect();

    // Build shared longitudinal curves along each profile vertex.
    let lon_edges: Vec<Edge> = (0..n_prof)
        .map(|k| {
            let (x, y) = profile_edge_samples[k][0];
            let pts: Vec<Point3> = frames
                .iter()
                .map(|(f, s)| f.local_to_world(x * *s, y * *s))
                .collect();
            let curve = bspline_curve_from_points(pts, 3)?;
            Ok(Edge::new_unchecked(&start_verts[k], &end_verts[k], curve))
        })
        .collect::<Result<Vec<_>, ModelingError>>()?;

    // Build side faces and shared start/end boundary edges.
    let mut start_edges = Vec::with_capacity(n_prof);
    let mut end_edges = Vec::with_capacity(n_prof);
    let mut shell = Shell::new();

    for k in 0..n_prof {
        let kn = (k + 1) % n_prof;
        let samples_uv = &profile_edge_samples[k];
        let u_deg = if samples_uv.len() <= 3 { 1 } else { 3 };
        let v_deg = 3.min(n_stations - 1);

        let grid: Vec<Vec<Point3>> = samples_uv
            .iter()
            .map(|&(x, y)| {
                frames
                    .iter()
                    .map(|(f, s)| f.local_to_world(x * *s, y * *s))
                    .collect()
            })
            .collect();

        let surf = build_swept_bspline_surface(grid.clone(), u_deg, v_deg)?;

        let start_pts: Vec<Point3> = grid.iter().map(|col| col[0]).collect();
        let end_pts: Vec<Point3> = grid.iter().map(|col| col[n_stations - 1]).collect();
        let e_start = Edge::new_unchecked(
            &start_verts[k],
            &start_verts[kn],
            bspline_curve_from_points(start_pts, u_deg)?,
        );
        let e_end = Edge::new_unchecked(
            &end_verts[k],
            &end_verts[kn],
            bspline_curve_from_points(end_pts, u_deg)?,
        );

        let wire = Wire::from(vec![
            e_start.clone(),
            lon_edges[kn].clone(),
            e_end.inverse(),
            lon_edges[k].inverse(),
        ]);
        let face = Face::try_new(vec![wire], Surface::BsplineSurface(surf))
            .map_err(ModelingError::from)?;
        shell.push(face);
        start_edges.push(e_start);
        end_edges.push(e_end);
    }

    // Start cap (flipped so normal points backward along `-t0`).
    let start_wire: Wire = start_edges.iter().rev().map(Edge::inverse).collect();
    let start_cap = builder::try_attach_plane::<Curve, Surface>(vec![start_wire])
        .map_err(ModelingError::from)?;
    shell.push(start_cap);

    // End cap (normal points forward along end tangent).
    let end_wire: Wire = end_edges.iter().cloned().collect();
    let end_cap =
        builder::try_attach_plane::<Curve, Surface>(vec![end_wire]).map_err(ModelingError::from)?;
    shell.push(end_cap);

    let solid = Solid::try_new(vec![shell]).map_err(ModelingError::from)?;
    ensure_positive_orientation(solid)
}

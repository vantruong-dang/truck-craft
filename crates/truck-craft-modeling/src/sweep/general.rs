//! General RMF sweep for arbitrary 3D curves, helices, scale, and twist.

use truck_craft_geometry::spine::{CanonicalFrame, LocalPoint};

use super::analytic::{ensure_positive_orientation, profile_plane_frame};
use super::rmf::{RmfFrame, compute_double_reflection_frames};
use super::{ModelingError, SweepOptions};
use crate::{
    BoundedCurve, BsplineCurve, BsplineSurface, Curve, Edge, Face, InnerSpace, KnotVector,
    MetricSpace, ParametricCurve, Point3, Shell, Solid, Surface, Vector3, Vertex, Wire, builder,
};

/// Sampled path positions, tangents, and cumulative arc lengths.
type PathSamples = (Vec<Point3>, Vec<Vector3>, Vec<f64>);

/// Local 2D samples `(x, y)` and normalized chord parameters along one profile edge.
type ProfileEdgeSample = (Vec<(f64, f64)>, Vec<f64>);

/// Estimates the total turning angle (radians) along `path` so multi-turn
/// helices and high-curvature paths receive sufficient RMF stations.
fn estimate_path_turning_angle(path: &Wire) -> f64 {
    let mut total_angle = 0.0_f64;
    let probe_steps = 32usize;
    let mut prev_tan: Option<Vector3> = None;
    for edge in path.edge_iter() {
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        for i in 0..=probe_steps {
            let t = t0 + (t1 - t0) * (i as f64 / probe_steps as f64);
            let d = curve.der(t);
            let len = d.magnitude();
            if len > 1.0e-12 {
                let tan = d / len;
                if let Some(prev) = prev_tan {
                    let cos_a = prev.dot(tan).clamp(-1.0, 1.0);
                    total_angle += cos_a.acos();
                }
                prev_tan = Some(tan);
            }
        }
    }
    total_angle
}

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

/// Builds a strictly increasing normalized parameter vector in `[0, 1]` from
/// cumulative distances (falling back to uniform spacing if degenerate).
fn normalized_params_from_cumulative(cum: &[f64]) -> Vec<f64> {
    let n = cum.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let total = cum[n - 1] - cum[0];
    if !(total.is_finite() && total > 1.0e-15) {
        return (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    }
    let mut params: Vec<f64> = cum.iter().map(|&c| (c - cum[0]) / total).collect();
    params[0] = 0.0;
    params[n - 1] = 1.0;
    // Enforce strict monotonicity so Piegl-Tiller knot averaging stays valid.
    for i in 1..(n - 1) {
        let lo = params[i - 1] + 1.0e-12;
        let hi = 1.0 - (n - 1 - i) as f64 * 1.0e-12;
        if params[i] < lo {
            params[i] = lo.min(hi);
        }
    }
    params
}

/// Builds a clamped cubic (or lower-degree when `pts.len() < 4`) B-spline curve
/// interpolating `pts` at the exact caller-supplied parameter values `params`.
fn interpolate_curve_with_params(
    pts: &[Point3],
    params: &[f64],
    degree_cap: usize,
) -> Result<BsplineCurve<Point3>, ModelingError> {
    let n = pts.len();
    if n < 2 || params.len() != n {
        return Err(ModelingError::DegenerateProfile);
    }
    if degree_cap <= 1 || n == 2 {
        let mut knots = Vec::with_capacity(n + 2);
        knots.push(0.0);
        knots.extend_from_slice(params);
        knots.push(1.0);
        let kv = KnotVector::try_from(knots)
            .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?;
        return BsplineCurve::try_new(kv, pts.to_vec())
            .map_err(|e| ModelingError::InvalidTopology(e.to_string()));
    }
    let p = degree_cap.min(3).min(n - 1);
    let m = n - 1;
    let mut knots = Vec::with_capacity(n + p + 1);
    knots.extend(std::iter::repeat_n(0.0, p + 1));
    for j in 1..=(m - p) {
        let avg = params[j..(j + p)].iter().sum::<f64>() / (p as f64);
        knots.push(avg);
    }
    knots.extend(std::iter::repeat_n(1.0, p + 1));
    let kv =
        KnotVector::try_from(knots).map_err(|e| ModelingError::InvalidTopology(e.to_string()))?;
    let param_pts: Vec<(f64, Point3)> = params.iter().copied().zip(pts.iter().copied()).collect();
    BsplineCurve::try_interpolate(kv, param_pts)
        .map_err(|e| ModelingError::InvalidTopology(e.to_string()))
}

/// Builds an interpolating `BsplineSurface<Point3>` through a grid of data points
/// `grid[u][v]` using ONE shared `u_params` across all rows and ONE shared
/// `v_params` across all columns.
///
/// INVARIANT (WHY): Sharing one `v_params` across every column and one
/// `u_params` across every row guarantees that the clamped B-spline surface's
/// `u = 0`, `u = 1`, `v = 0`, and `v = 1` boundary isocurves are bit-for-bit
/// identical to `lon_edges[k]`, `lon_edges[kn]`, `e_start`, and `e_end`,
/// preventing `is_geometric_consistent()` failures on curved helical sweeps.
/// Guarded by `stage2g_2b_helix_sweep_general::helix_sweep_chain_d_and_multiparam_matrix`.
fn build_swept_bspline_surface_shared(
    grid: &[Vec<Point3>],
    u_params: &[f64],
    v_params: &[f64],
    u_degree_cap: usize,
    v_degree_cap: usize,
) -> Result<BsplineSurface<Point3>, ModelingError> {
    let nu = grid.len();
    let nv = grid.first().map(Vec::len).unwrap_or(0);
    if nu < 2 || nv < 2 || u_params.len() != nu || v_params.len() != nv {
        return Err(ModelingError::DegenerateProfile);
    }

    // Pass 1: interpolate every column `u = const` along `v` with the shared `v_params`.
    let mut v_knot: Option<KnotVector> = None;
    let mut col_ctrl: Vec<Vec<Point3>> = Vec::with_capacity(nu);
    for col in grid {
        let bs = interpolate_curve_with_params(col, v_params, v_degree_cap)?;
        if v_knot.is_none() {
            v_knot = Some(bs.knot_vector().clone());
        }
        col_ctrl.push(bs.control_points().clone());
    }

    // Pass 2: interpolate every row `v = const` along `u` with the shared `u_params`.
    let mut u_knot: Option<KnotVector> = None;
    let mut row_ctrl: Vec<Vec<Point3>> = vec![Vec::with_capacity(nv); nu];
    for j in 0..nv {
        let row: Vec<Point3> = col_ctrl.iter().map(|col| col[j]).collect();
        let bs = interpolate_curve_with_params(&row, u_params, u_degree_cap)?;
        if u_knot.is_none() {
            u_knot = Some(bs.knot_vector().clone());
        }
        for (i, &p) in bs.control_points().iter().enumerate() {
            row_ctrl[i].push(p);
        }
    }

    let uk = u_knot.ok_or(ModelingError::DegenerateProfile)?;
    let vk = v_knot.ok_or(ModelingError::DegeneratePath)?;
    BsplineSurface::try_new((uk, vk), row_ctrl)
        .map_err(|e| ModelingError::InvalidTopology(e.to_string()))
}

/// Builds a [`CanonicalFrame`] normalizing the swept path and profile into
/// unit-scale local coordinates (`[-1, 1]^3`) with local `+Z` aligned to the
/// path's principal axis (end-to-start displacement or initial tangent).
fn build_sweep_canonical_frame(
    points: &[Point3],
    tangents: &[Vector3],
    profile: &Wire,
) -> Option<CanonicalFrame> {
    let mut min_pt = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max_pt = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut extend = |p: Point3| {
        min_pt.x = min_pt.x.min(p.x);
        min_pt.y = min_pt.y.min(p.y);
        min_pt.z = min_pt.z.min(p.z);
        max_pt.x = max_pt.x.max(p.x);
        max_pt.y = max_pt.y.max(p.y);
        max_pt.z = max_pt.z.max(p.z);
    };
    for &p in points {
        extend(p);
    }
    for edge in profile.edge_iter() {
        let c = edge.oriented_curve();
        let (t0, t1) = c.range_tuple();
        for frac in [0.0, 0.5, 1.0] {
            extend(c.evaluate(t0 + (t1 - t0) * frac));
        }
    }
    if !(min_pt.x.is_finite() && max_pt.x.is_finite()) {
        return None;
    }
    let half = (max_pt - min_pt) * 0.5;
    let scale = [half.x, half.y, half.z]
        .into_iter()
        .max_by(f64::total_cmp)?
        .max(1.0e-12);
    let origin = min_pt + half;
    let span = points[points.len() - 1] - points[0];
    let axis = if span.magnitude() > 1.0e-9 * scale {
        span
    } else {
        tangents[0]
    };
    CanonicalFrame::from_axis_origin(origin, axis, scale)
        .or_else(|| CanonicalFrame::from_bbox(min_pt, max_pt))
}

/// Sweeps a `profile` wire along a general 3D `path` wire using Double-Reflection RMF.
pub(crate) fn sweep_general_rmf(
    profile: &Wire,
    path: &Wire,
    options: SweepOptions,
) -> Result<Solid, ModelingError> {
    let n_edges = path.len().max(1);
    let turn_angle = estimate_path_turning_angle(path);
    // Guarantee at least 16 stations per full turn (2*pi) so multi-turn helices
    // keep accurate RMF frames and reliable `search_parameter` convergence.
    let curvature_min = ((turn_angle / (std::f64::consts::PI / 8.0)).ceil() as usize).max(16);
    let total_divs = options.divisions.max(curvature_min);
    let div_per_edge = total_divs.div_ceil(n_edges).max(16);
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
    let (profile_centroid_world, profile_normal_world) = profile_plane_frame(profile)?;
    let total_len = *arc_lengths.last().unwrap_or(&1.0);
    let first_edge = profile
        .edge_iter()
        .next()
        .ok_or(ModelingError::EmptyProfile)?;

    // INVARIANT (WHY): Normalizing the path and profile into a right-handed
    // `CanonicalFrame` removes translation/rotation/scale conditioning bias
    // before RMF propagation and cubic B-spline interpolation; affine invariance
    // of B-spline bases guarantees exact world-space boundary consistency when
    // control points map back via `to_world_point`. Guarded by
    // `stage2g_2b_helix_sweep_general::helix_sweep_se3_and_multiscale_matrix`.
    let canonical = build_sweep_canonical_frame(points, tangents, profile)
        .ok_or(ModelingError::DegeneratePath)?;
    let local_points: Vec<Point3> = points
        .iter()
        .map(|&p| canonical.to_local_point(p).0)
        .collect();
    let local_tangents: Vec<Vector3> = tangents
        .iter()
        .map(|&t| canonical.to_local_vec(t).0)
        .collect();
    let profile_centroid = canonical.to_local_point(profile_centroid_world).0;
    let profile_normal = canonical.to_local_vec(profile_normal_world).0.normalize();

    let t0 = local_tangents[0].normalize();
    let hint = {
        let d = canonical.to_local_point(first_edge.front().point()).0 - profile_centroid;
        let proj = d - t0 * d.dot(t0);
        (proj.magnitude() > 1.0e-9).then(|| proj.normalize())
    };

    let base_frames = compute_double_reflection_frames(&local_points, &local_tangents, hint)?;
    let n_stations = base_frames.len();
    // INVARIANT (WHY): Centripetal parameterization (`ds^0.5`, Lee 1989) shared
    // across all longitudinal edges and surface columns avoids endpoint overshoot
    // on clamped cubic B-spline paths (keeping exact volume `< 1e-6`) while
    // keeping every boundary isocurve identical to its topological edge.
    // Guarded by `stage2c_sweep_loft_swept::sweep_pipe_along_helix_exact_volume`
    // and `stage2g_2b_helix_sweep_general::helix_sweep_chain_d_and_multiparam_matrix`.
    let mut cent = Vec::with_capacity(n_stations);
    cent.push(0.0_f64);
    for w in arc_lengths.windows(2) {
        let prev = cent[cent.len() - 1];
        cent.push(prev + (w[1] - w[0]).max(0.0).sqrt());
    }
    let v_params = normalized_params_from_cumulative(&cent);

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

    // Ensure profile orientation aligns with the start tangent so `du x dv` points outward.
    let edge_list: Vec<Edge> = if profile_normal.dot(t0) < 0.0 {
        profile.edge_iter().rev().map(Edge::inverse).collect()
    } else {
        profile.edge_iter().cloned().collect()
    };

    let n_prof = edge_list.len();
    let first_frame = frames[0].0;

    // Sample each profile edge into local `(x, y)` coordinates and compute its shared `u_params`.
    let multi_turn = n_stations > 40;
    let profile_edge_samples: Vec<ProfileEdgeSample> = edge_list
        .iter()
        .map(|edge| {
            let curve = edge.oriented_curve();
            let (ct0, ct1) = curve.range_tuple();
            let u_steps = if matches!(curve, Curve::Line(_)) {
                1
            } else if multi_turn {
                12
            } else {
                24
            };
            let samples: Vec<(f64, f64)> = (0..=u_steps)
                .map(|j| {
                    let t = ct0 + (ct1 - ct0) * (j as f64 / u_steps as f64);
                    let p = canonical.to_local_point(curve.evaluate(t)).0;
                    let (x, y, _) = first_frame.world_to_local(p);
                    (x, y)
                })
                .collect();
            let mut cum = Vec::with_capacity(samples.len());
            cum.push(0.0);
            for w in samples.windows(2) {
                let prev = cum[cum.len() - 1];
                cum.push(prev + (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1));
            }
            let u_params = normalized_params_from_cumulative(&cum);
            (samples, u_params)
        })
        .collect();

    let to_world_curve = |local_curve: BsplineCurve<Point3>| -> Result<Curve, ModelingError> {
        let kv = local_curve.knot_vector().clone();
        let world_cps: Vec<Point3> = local_curve
            .control_points()
            .iter()
            .map(|&p| canonical.to_world_point(LocalPoint(p)))
            .collect();
        let world_bs = BsplineCurve::try_new(kv, world_cps)
            .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?;
        Ok(Curve::BsplineCurve(world_bs))
    };

    let to_world_surface =
        |local_surf: BsplineSurface<Point3>| -> Result<BsplineSurface<Point3>, ModelingError> {
            let (uk, vk) = local_surf.knot_vectors().clone();
            let world_cps: Vec<Vec<Point3>> = local_surf
                .control_points()
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|&p| canonical.to_world_point(LocalPoint(p)))
                        .collect()
                })
                .collect();
            BsplineSurface::try_new((uk, vk), world_cps)
                .map_err(|e| ModelingError::InvalidTopology(e.to_string()))
        };

    // INVARIANT (WHY): Multi-turn periodic/helical sweeps (`n_stations > 40`,
    // >~2.5 turns) must be pitch-stratified into <=180-degree half-turn
    // segments (`STATIONS_PER_SEGMENT = 8` at 16 stations/turn) sharing exact
    // ring vertices and cross-section edges. Keeping each segment <= 180 deg
    // gives tight non-wrapping AABBs for Boolean broadphase, avoids C0 join
    // triangulation self-intersections, and eliminates 25x249 monolithic
    // B-spline faces whose SSI and tessellation explode quadratically.
    // Guarded by `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
    let segment_ranges: Vec<(usize, usize)> = if multi_turn {
        const STATIONS_PER_SEGMENT: usize = 8;
        let last = n_stations - 1;
        let mut ranges = Vec::new();
        let mut start = 0usize;
        while start < last {
            let remaining = last - start;
            let end = if remaining <= STATIONS_PER_SEGMENT + STATIONS_PER_SEGMENT / 2 {
                last
            } else {
                start + STATIONS_PER_SEGMENT
            };
            ranges.push((start, end));
            start = end;
        }
        ranges
    } else {
        vec![(0, n_stations - 1)]
    };

    // Build shared cross-section ring vertices and ring edges at every segment boundary.
    let n_rings = segment_ranges.len() + 1;
    let ring_station_indices: Vec<usize> = std::iter::once(0usize)
        .chain(segment_ranges.iter().map(|&(_, end)| end))
        .collect();
    let ring_verts: Vec<Vec<Vertex>> = ring_station_indices
        .iter()
        .map(|&station| {
            let (frame, scale) = frames[station];
            (0..n_prof)
                .map(|k| {
                    let (x, y) = profile_edge_samples[k].0[0];
                    let local_p = frame.local_to_world(x * scale, y * scale);
                    Vertex::new(canonical.to_world_point(LocalPoint(local_p)))
                })
                .collect()
        })
        .collect();
    let ring_edges: Vec<Vec<Edge>> = ring_station_indices
        .iter()
        .enumerate()
        .map(|(ring_idx, &station)| {
            let (frame, scale) = frames[station];
            (0..n_prof)
                .map(|k| {
                    let kn = (k + 1) % n_prof;
                    let (samples_uv, u_params) = &profile_edge_samples[k];
                    let u_deg = if samples_uv.len() <= 2 { 1 } else { 3 };
                    let pts: Vec<Point3> = samples_uv
                        .iter()
                        .map(|&(x, y)| frame.local_to_world(x * scale, y * scale))
                        .collect();
                    let curve =
                        to_world_curve(interpolate_curve_with_params(&pts, u_params, u_deg)?)?;
                    Ok(Edge::new_unchecked(
                        &ring_verts[ring_idx][k],
                        &ring_verts[ring_idx][kn],
                        curve,
                    ))
                })
                .collect::<Result<Vec<_>, ModelingError>>()
        })
        .collect::<Result<Vec<_>, ModelingError>>()?;

    let mut shell = Shell::new();
    for (seg_idx, &(seg_start, seg_end)) in segment_ranges.iter().enumerate() {
        let seg_frames = &frames[seg_start..=seg_end];
        let seg_stations = seg_frames.len();
        let seg_v_params = if segment_ranges.len() == 1 {
            v_params.clone()
        } else {
            normalized_params_from_cumulative(&cent[seg_start..=seg_end])
        };
        let v_deg = 3.min(seg_stations - 1);

        let lon_edges: Vec<Edge> = (0..n_prof)
            .map(|k| {
                let (x, y) = profile_edge_samples[k].0[0];
                let pts: Vec<Point3> = seg_frames
                    .iter()
                    .map(|(f, s)| f.local_to_world(x * *s, y * *s))
                    .collect();
                let local_curve = interpolate_curve_with_params(&pts, &seg_v_params, v_deg)?;
                let curve = to_world_curve(local_curve)?;
                Ok(Edge::new_unchecked(
                    &ring_verts[seg_idx][k],
                    &ring_verts[seg_idx + 1][k],
                    curve,
                ))
            })
            .collect::<Result<Vec<_>, ModelingError>>()?;

        for k in 0..n_prof {
            let kn = (k + 1) % n_prof;
            let (samples_uv, u_params) = &profile_edge_samples[k];
            let u_deg = if samples_uv.len() <= 2 { 1 } else { 3 };
            let grid: Vec<Vec<Point3>> = samples_uv
                .iter()
                .map(|&(x, y)| {
                    seg_frames
                        .iter()
                        .map(|(f, s)| f.local_to_world(x * *s, y * *s))
                        .collect()
                })
                .collect();
            let local_surf =
                build_swept_bspline_surface_shared(&grid, u_params, &seg_v_params, u_deg, v_deg)?;
            let surf = to_world_surface(local_surf)?;

            let wire = Wire::from(vec![
                ring_edges[seg_idx][k].clone(),
                lon_edges[kn].clone(),
                ring_edges[seg_idx + 1][k].inverse(),
                lon_edges[k].inverse(),
            ]);
            let face = Face::try_new(vec![wire], Surface::BsplineSurface(surf))
                .map_err(ModelingError::from)?;
            shell.push(face);
        }
    }

    // Start cap (flipped so normal points backward along `-t0`).
    let start_wire: Wire = ring_edges[0].iter().rev().map(Edge::inverse).collect();
    let start_cap = builder::try_attach_plane::<Curve, Surface>(vec![start_wire])
        .map_err(ModelingError::from)?;
    shell.push(start_cap);

    // End cap (normal points forward along end tangent).
    let end_wire: Wire = ring_edges[n_rings - 1].iter().cloned().collect();
    let end_cap =
        builder::try_attach_plane::<Curve, Surface>(vec![end_wire]).map_err(ModelingError::from)?;
    shell.push(end_cap);

    let solid = Solid::try_new(vec![shell]).map_err(ModelingError::from)?;
    ensure_positive_orientation(solid)
}

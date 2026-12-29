//! Clips canonical analytic intersection curves to both trimmed faces.
//!
//! The marching backend only knows the tessellated face polygons, so grazing
//! intersections near a tangency can produce incomplete loops and an open
//! output shell. When both carriers are in the canonical analytic table we
//! instead evaluate the exact intersection branches and trim them in each
//! face's parameter domain, producing exact open arcs or closed loops for the
//! classic loops store. Runs lying entirely on a face trim boundary are dropped
//! so the exact branches do not duplicate the existing boundary loops.

use truck_craft_geometry::analytic_ssi::AnalyticIntersection;
use truck_craft_geometry::analytic_ssi::CanonicalSurface;
use truck_craft_geometry::analytic_ssi::Cylinder;
use truck_craft_geometry::analytic_ssi::IntersectionBranch;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_topology::*;

type Polyline = PolylineCurve<Point3>;
pub(super) struct ClippedCurve<S> {
    pub(super) polyline: Polyline,
    pub(super) curve: IntersectionCurve<Polyline, S, S>,
    pub(super) on_face0_boundary: bool,
    pub(super) on_face1_boundary: bool,
}

const BOUNDARY_CHORD_TOLERANCE: f64 = 2.0e-5;
const EDGE_NEAREST_COARSE_SAMPLES: usize = 16;
const TRANSVERSE_BOUNDARY_CROSSING_SINE_FLOOR: f64 = 1.0e-2;
const SINGULAR_SURFACE_TOLERANCE_FACTOR: f64 = 2.0;
const OPEN_LINE_SAMPLES: usize = 256;
const LINE_SEED_PROXIMITY_FACTOR: f64 = 1.0e-3;
const ENDPOINT_OUT_OF_TRIM_WEIGHT: f64 = 2.0;
const CROSS_SEAM_BISECTION_STEPS: usize = 40;
const STRICT_TRIM_UV_TOL: f64 = 1.0e-9;
const SHORT_BRIDGE_MIN_LENGTH_FACTOR: f64 = 2.0;
const SHORT_BRIDGE_AUDIT_LENGTH_FACTOR: f64 = 100.0;
const MIDPOINT_WORLD_VIOLATION_FACTOR: f64 = 2.0;
const GENERAL_MIDPOINT_WORLD_VIOLATION_FACTOR: f64 = 10.0;
const VERTEX_WORLD_VIOLATION_FACTOR: f64 = 4.0;

fn wrapping_period(
    polygon: &[Point2],
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> Option<(usize, f64)> {
    let first = *polygon.first()?;
    let last = *polygon.last()?;
    [(0usize, period_u), (1usize, period_v)]
        .into_iter()
        .find_map(|(axis, period)| {
            let period = period?;
            let ratio = (last[axis] - first[axis]) / period;
            (ratio.abs() >= 0.5 && (ratio - ratio.round()).abs() <= 1.0e-4)
                .then_some((axis, period))
        })
}

/// Re-cuts a periodic boundary polyline `poly` (which winds by `delta` with
/// `|delta| ≈ period` along `axis`) at `start_coord` so the returned polyline
/// begins at `axis == start_coord` and ends at `axis == start_coord + delta`.
// INVARIANT (WHY): Periodic band polygons must re-cut the second boundary at
// `start_coord` over a tiled copy so seam-crossing holes never invert or fold
// the band wrap interval. Guarded by
// `stage2f_1b_boolean_seam::root_a_acid7_cone_6_radial_holes` and
// `stage2f_1b_boolean_seam::root_a_acid8_cylinder_24_radial_holes`.
fn align_periodic_boundary(
    poly: &[Point2],
    axis: usize,
    period: f64,
    start_coord: f64,
    delta: f64,
) -> Option<Vec<Point2>> {
    if poly.len() < 2 {
        return None;
    }
    let dir = if delta >= 0.0 { 1.0 } else { -1.0 };
    // Build a 3-period tiled copy of `poly` (excluding the duplicate closing
    // vertex at each period join) so the target interval
    // `[start_coord, start_coord + dir * period]` is always covered by one
    // contiguous slice regardless of where `poly` originally started.
    let base_shift = ((start_coord - poly[0][axis]) / period).floor() * period;
    let ring: Vec<Point2> = poly[..poly.len() - 1]
        .iter()
        .map(|&p| {
            let mut q = p;
            q[axis] += base_shift;
            q
        })
        .collect();
    if ring.is_empty() {
        return None;
    }
    let mut tiled: Vec<Point2> = Vec::with_capacity(ring.len() * 4 + 1);
    for k in -1_i32..=2 {
        let shift = f64::from(k) * dir * period;
        for &p in &ring {
            let mut q = p;
            q[axis] += shift;
            tiled.push(q);
        }
    }
    let mut last = ring[0];
    last[axis] += 3.0 * dir * period;
    tiled.push(last);

    let end_coord = start_coord + dir * period;
    let progress = |coord: f64| (coord - start_coord) * dir;
    let mut result: Vec<Point2> = Vec::with_capacity(ring.len() + 2);
    for pair in tiled.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let pa = progress(a[axis]);
        let pb = progress(b[axis]);
        if result.is_empty() {
            if pa <= 0.0 && pb >= 0.0 {
                let denom = pb - pa;
                let t = if denom.abs() > 1.0e-15 {
                    (-pa / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let mut start_pt = a + (b - a) * t;
                start_pt[axis] = start_coord;
                result.push(start_pt);
                if pb > 1.0e-12 && pb < period - 1.0e-12 {
                    result.push(b);
                } else if pb >= period - 1.0e-12 {
                    let t_end = if denom.abs() > 1.0e-15 {
                        ((period - pa) / denom).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let mut end_pt = a + (b - a) * t_end;
                    end_pt[axis] = end_coord;
                    result.push(end_pt);
                    break;
                }
            }
        } else if pb >= period {
            let denom = pb - pa;
            let t = if denom.abs() > 1.0e-15 {
                ((period - pa) / denom).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let mut end_pt = a + (b - a) * t;
            end_pt[axis] = end_coord;
            if result
                .last()
                .is_none_or(|prev| prev.distance(end_pt) > 1.0e-12)
            {
                result.push(end_pt);
            }
            break;
        } else if result.last().is_none_or(|prev| prev.distance(b) > 1.0e-12) {
            result.push(b);
        }
    }
    (result.len() >= 2).then_some(result)
}

fn band_polygon(
    polygon0: &[Point2],
    polygon1: &[Point2],
    axis: usize,
    period: f64,
) -> Option<Vec<Point2>> {
    let mut first_boundary = polygon0.to_vec();
    let mut second_boundary = polygon1.to_vec();
    let first_delta = first_boundary.last()?[axis] - first_boundary.first()?[axis];
    let mut second_delta = second_boundary.last()?[axis] - second_boundary.first()?[axis];
    if first_delta.abs() < 0.5 * period || second_delta.abs() < 0.5 * period {
        return None;
    }
    if first_delta * second_delta > 0.0 {
        second_boundary.reverse();
        second_delta = -second_delta;
    }
    if (first_delta + second_delta).abs() > 0.25 * period {
        return None;
    }
    let start_coord = first_boundary.last()?[axis];
    let aligned_second =
        align_periodic_boundary(&second_boundary, axis, period, start_coord, second_delta)?;
    first_boundary.extend(aligned_second);
    Some(first_boundary)
}

fn within_parameter_tolerance(distance: Vector2, tol: Point2) -> bool {
    let x = distance.x / tol.x.max(1.0e-300);
    let y = distance.y / tol.y.max(1.0e-300);
    x * x + y * y <= 1.0
}

fn point_in_polygon(
    polygons: &[Vec<Point2>],
    bounds: &[(Point2, Point2)],
    parameter: Point2,
    tol: Point2,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> bool {
    let mut inside = false;
    for (polygon, (min, max)) in polygons.iter().zip(bounds.iter()) {
        let center = Point2::new((min.x + max.x) * 0.5, (min.y + max.y) * 0.5);
        let point = shift_to_near(parameter, center, period_u, period_v);
        if point.x < min.x - tol.x
            || point.x > max.x + tol.x
            || point.y < min.y - tol.y
            || point.y > max.y + tol.y
        {
            continue;
        }
        let n = polygon.len();
        if n < 3 {
            continue;
        }
        for i in 0..n {
            let a = polygon[i];
            let b = polygon[(i + 1) % n];
            let ab = b - a;
            let t = ((point - a).dot(ab) / ab.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
            if within_parameter_tolerance(a + ab * t - point, tol) {
                return true;
            }
            if (a.y > point.y) != (b.y > point.y) {
                let x = a.x + (point.y - a.y) / (b.y - a.y) * (b.x - a.x);
                if x > point.x {
                    inside = !inside;
                }
            }
        }
    }
    inside
}

enum FastMap {
    Plane(Plane),
    Extrusion(HomogeneousExtrusionSurface),
}

pub(super) struct FaceTrim {
    loops: Vec<Vec<Point2>>,
    loop_bounds: Vec<(Point2, Point2)>,
    edge_bounds: Vec<(Point3, Point3)>,
    bounds: BoundingBox<Point3>,
    param_tol: Point2,
    period_u: Option<f64>,
    period_v: Option<f64>,
    fast: Option<FastMap>,
    /// A closed face without boundary wires covers its entire carrier surface.
    full: bool,
    /// A periodic face bounded only by clockwise holes covers the complement
    /// of those holes on the closed carrier surface.
    complement: bool,
}

// Periodic face trims are stored on one unwrapped parameter branch.
// Queries shift to the nearest equivalent branch before polygon tests.
fn periodic_periods<S: ParametricSurface3D<Point = Point3>>(
    surface: &S,
) -> (Option<f64>, Option<f64>) {
    let valid = |period: Option<f64>| period.filter(|value| value.is_finite() && *value > 1.0e-12);
    (valid(surface.period_u()), valid(surface.period_v()))
}

fn shift_to_near(
    mut parameter: Point2,
    reference: Point2,
    period_u: Option<f64>,
    period_v: Option<f64>,
) -> Point2 {
    if let Some(period) = period_u {
        parameter.x += ((reference.x - parameter.x) / period).round() * period;
    }
    if let Some(period) = period_v {
        parameter.y += ((reference.y - parameter.y) / period).round() * period;
    }
    parameter
}

fn homogeneous_point(point: Vector4) -> Option<Point3> {
    (!point.w.so_small()).then_some(Point3::new(
        point.x / point.w,
        point.y / point.w,
        point.z / point.w,
    ))
}

fn fast_extrusion_parameter(
    extrusion: &HomogeneousExtrusionSurface,
    point: Point3,
    hint: Option<(f64, f64)>,
    clamp: bool,
) -> Option<Point2> {
    let vector = extrusion.vector;
    let length2 = vector.magnitude2();
    if length2 <= 1.0e-24 {
        return None;
    }
    let (t0, t1) = extrusion.curve_range;
    let (v0, v1) = extrusion.extrusion_range;
    let (u_lo, u_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
    let (v_lo, v_hi) = if v0 <= v1 { (v0, v1) } else { (v1, v0) };
    let base = homogeneous_point(extrusion.curve.evaluate((t0 + t1) * 0.5))?;
    let mut fraction = (point - base).dot(vector) / length2;
    if clamp && (v1 - v0).abs() > 1.0e-15 {
        let fraction_lo = (v_lo - v0) / (v1 - v0);
        let fraction_hi = (v_hi - v0) / (v1 - v0);
        fraction = fraction.clamp(fraction_lo.min(fraction_hi), fraction_lo.max(fraction_hi));
    }
    let v = v0 + fraction * (v1 - v0);
    let target = point - vector * fraction;
    let u_hint = hint.map(|(u, v)| match extrusion.curve_axis {
        SurfaceParameterAxis::U => u,
        SurfaceParameterAxis::V => v,
    });
    let solve = |mut u: f64| -> f64 {
        if clamp {
            u = u.clamp(u_lo, u_hi);
        }
        for _ in 0..12 {
            let [h, h1, h2] = extrusion.curve.derivatives(2, u).to_array::<3>();
            let w = h.w;
            if w.abs() <= 1.0e-14 {
                break;
            }
            let position = Point3::new(h.x / w, h.y / w, h.z / w);
            let difference = position - target;
            let w2 = w * w;
            let d1 = Vector3::new(
                (h1.x * w - h.x * h1.w) / w2,
                (h1.y * w - h.y * h1.w) / w2,
                (h1.z * w - h.z * h1.w) / w2,
            );
            let d2 = Vector3::new(
                (h2.x - position.x * h2.w) / w - 2.0 * h1.w / w * d1.x,
                (h2.y - position.y * h2.w) / w - 2.0 * h1.w / w * d1.y,
                (h2.z - position.z * h2.w) / w - 2.0 * h1.w / w * d1.z,
            );
            let gradient = difference.dot(d1);
            let curvature = d1.dot(d1) + difference.dot(d2);
            if curvature.abs() <= 1.0e-18 {
                break;
            }
            let next = if clamp {
                (u - gradient / curvature).clamp(u_lo, u_hi)
            } else {
                u - gradient / curvature
            };
            let converged = (next - u).abs() <= 1.0e-12;
            u = next;
            if converged {
                break;
            }
        }
        u
    };
    let curve_residual = |u: f64| -> f64 {
        homogeneous_point(extrusion.curve.evaluate(u))
            .map_or(f64::INFINITY, |position| position.distance(target))
    };
    let first = u_hint.unwrap_or((t0 + t1) * 0.5);
    let mut u = solve(first);
    let tolerance = 1.0e-8 * (1.0 + length2.sqrt());
    // INVARIANT (WHY): Closed circular extrusions have a stationary antipode at
    // `0.5` for points near `t0`/`t1`; re-seed Newton from an 8-point ring so
    // parameter inversion never gets trapped on the wrong side of the seam.
    // Guarded by `stage2f_1b_boolean_seam::root_a_acid8_cylinder_24_radial_holes`.
    if curve_residual(u) > tolerance {
        // Closed circular extrusions have a stationary antipode at `0.5` for
        // points at `t0`/`t1`; seed Newton from the nearest of an 8-point ring
        // (including endpoints) before refining.
        let mut best = (curve_residual(u), u);
        for step in 0..=8 {
            let seed = t0 + (t1 - t0) * (step as f64 / 8.0);
            let candidate = solve(seed);
            let residual = curve_residual(candidate);
            if residual < best.0 {
                best = (residual, candidate);
            }
        }
        u = best.1;
    }
    Some(match (extrusion.curve_axis, extrusion.extrusion_axis) {
        (SurfaceParameterAxis::U, SurfaceParameterAxis::V) => Point2::new(u, v),
        (SurfaceParameterAxis::V, SurfaceParameterAxis::U) => Point2::new(v, u),
        _ => return None,
    })
}

fn fast_map_parameter(
    map: &FastMap,
    point: Point3,
    hint: Option<(f64, f64)>,
    clamp: bool,
) -> Option<Point2> {
    match map {
        FastMap::Plane(plane) => plane.search_parameter(point, None, 1).map(Point2::from),
        FastMap::Extrusion(extrusion) => fast_extrusion_parameter(extrusion, point, hint, clamp),
    }
}

fn fast_nearest_parameter(
    map: &FastMap,
    point: Point3,
    hint: Option<(f64, f64)>,
) -> Option<Point2> {
    match map {
        FastMap::Plane(plane) => plane
            .search_nearest_parameter(point, None, 1)
            .map(Point2::from),
        FastMap::Extrusion(extrusion) => fast_extrusion_parameter(extrusion, point, hint, false),
    }
}

fn build_fast_map<S>(surface: &S) -> Option<FastMap>
where
    S: ParametricSurface3D<Point = Point3> + TryIntoAnalyticSurfaceKind,
{
    let kind = surface.try_into_analytic_surface_kind()?;
    let map = match kind {
        AnalyticSurfaceKind::Plane(plane) => FastMap::Plane(plane),
        AnalyticSurfaceKind::HomogeneousExtrusion(extrusion) => FastMap::Extrusion(extrusion),
        AnalyticSurfaceKind::SphericalRevolution(_)
        | AnalyticSurfaceKind::Toroidal(_)
        | AnalyticSurfaceKind::ConicalRevolution(_)
        | AnalyticSurfaceKind::Cylindrical(_)
        | AnalyticSurfaceKind::Conical(_)
        | AnalyticSurfaceKind::Spherical(_) => {
            return None;
        }
    };
    for (u, v) in [
        (0.37, 0.61),
        (0.05, 0.95),
        (0.95, 0.05),
        (0.5, 0.5),
        (0.99, 0.01),
    ] {
        let sample = surface.evaluate(u, v);
        let parameter = fast_map_parameter(&map, sample, None, true)?;
        if parameter.distance(Point2::new(u, v)) > 1.0e-6
            || surface.evaluate(parameter.x, parameter.y).distance(sample) > 1.0e-6
        {
            return None;
        }
    }
    Some(map)
}

fn point_parameter_fast<S>(
    surface: &S,
    fast: Option<&FastMap>,
    point: Point3,
    hint: Option<(f64, f64)>,
    surface_tol: f64,
) -> Option<Point2>
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    if let Some(map) = fast {
        let parameter = fast_map_parameter(map, point, hint, true)?;
        return (surface.evaluate(parameter.x, parameter.y).distance(point) <= surface_tol)
            .then_some(parameter);
    }
    // A hinted solve can fail or drift branches at a seam or collapsed pole.
    // Retry without the hint and let presearch seed it.
    let project = |hint: Option<(f64, f64)>| -> Option<Point2> {
        let parameter: Point2 = surface.search_parameter(point, hint, 100)?.into();
        (surface.evaluate(parameter.x, parameter.y).distance(point) <= surface_tol)
            .then_some(parameter)
    };
    project(hint)
        .or_else(|| hint.and_then(|_| project(None)))
        .or_else(|| {
            if surface.period_u().is_none() && surface.period_v().is_none() {
                return None;
            }
            let parameter: Point2 = surface.search_nearest_parameter(point, hint, 100)?.into();
            (surface.evaluate(parameter.x, parameter.y).distance(point) <= surface_tol)
                .then_some(parameter)
        })
}

/// Detects when a 4-edge non-analytic tensor-product face covers its full
/// rectangular parameter domain `[u0, u1] x [v0, v1]` (such as a swept
/// B-spline patch whose 4 edges are exact boundary isocurves), avoiding
/// thousands of `search_parameter` inversions per edge in `face_trim`.
// INVARIANT (WHY): Swept/lofted B-spline faces have boundary wires coinciding
// with `[u0, u1] x [v0, v1]` isocurves; verifying all 4 corners and edge
// midpoints directly in O(1) replaces 4000-point `search_parameter` scans and
// collapses the UV trim polygon from 8000 vertices to 4 while remaining exact.
// Guarded by `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
fn full_domain_quad_uv<C, S>(face: &Face<Point3, C, S>, surface: &S) -> Option<Vec<Point2>>
where
    C: Clone + BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
    S: ParametricSurface3D<Point = Point3> + TryIntoAnalyticSurfaceKind,
{
    if surface.try_into_analytic_surface_kind().is_some() {
        return None;
    }
    let wires = face.absolute_boundaries();
    if wires.len() != 1 || wires[0].len() != 4 {
        return None;
    }
    let (u_range, v_range) = surface.parameter_range();
    let bound_val = |b: std::ops::Bound<f64>| match b {
        std::ops::Bound::Included(val) | std::ops::Bound::Excluded(val) => Some(val),
        std::ops::Bound::Unbounded => None,
    };
    let (u0, u1) = (bound_val(u_range.0)?, bound_val(u_range.1)?);
    let (v0, v1) = (bound_val(v_range.0)?, bound_val(v_range.1)?);
    if !(u1 > u0 && v1 > v0 && u0.is_finite() && u1.is_finite() && v0.is_finite() && v1.is_finite())
    {
        return None;
    }
    let corners_uv = [
        Point2::new(u0, v0),
        Point2::new(u1, v0),
        Point2::new(u1, v1),
        Point2::new(u0, v1),
    ];
    let corners_3d = corners_uv.map(|uv| surface.evaluate(uv.x, uv.y));
    let tol = TOLERANCE * 10.0;
    let mut matched_uv = Vec::with_capacity(4);
    for edge in wires[0].edge_iter() {
        let front = edge.front().point();
        let back = edge.back().point();
        let f_idx = corners_3d.iter().position(|c| c.distance(front) <= tol)?;
        let b_idx = corners_3d.iter().position(|c| c.distance(back) <= tol)?;
        let uv_a = corners_uv[f_idx];
        let uv_b = corners_uv[b_idx];
        // Edge must run along one constant-u or constant-v boundary.
        let same_u = (uv_a.x - uv_b.x).abs() <= 1.0e-12;
        let same_v = (uv_a.y - uv_b.y).abs() <= 1.0e-12;
        if !(same_u ^ same_v) {
            return None;
        }
        // Verify 3 interior edge samples lie on the matching boundary isocurve.
        let matches_iso = edge.with_curve(|curve| {
            let (t0, t1) = curve.range_tuple();
            let (s0, s1) = if edge.orientation() {
                (t0, t1)
            } else {
                (t1, t0)
            };
            [0.25, 0.5, 0.75].into_iter().all(|frac| {
                let p_edge = curve.evaluate(s0 + (s1 - s0) * frac);
                let uv = Point2::new(
                    uv_a.x + (uv_b.x - uv_a.x) * frac,
                    uv_a.y + (uv_b.y - uv_a.y) * frac,
                );
                surface.evaluate(uv.x, uv.y).distance(p_edge) <= tol * 10.0
            })
        });
        if !matches_iso {
            return None;
        }
        matched_uv.push(uv_a);
    }
    Some(matched_uv)
}

pub(super) fn face_trim<C, S>(face: &Face<Point3, C, S>, surface: &S) -> Option<FaceTrim>
where
    C: Clone
        + BoundedCurve<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>
        + ParameterDivision1D<Point = Point3>
        + ParameterBoundary2D<S>,
    S: ParametricSurface3D<Point = Point3>
        + TryIntoAnalyticSurfaceKind
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let fast = build_fast_map(surface);
    let allow_exact_boundaries = matches!(
        surface.try_into_analytic_surface_kind(),
        Some(AnalyticSurfaceKind::Plane(_) | AnalyticSurfaceKind::HomogeneousExtrusion(_))
    );
    let (period_u, period_v) = periodic_periods(surface);
    if face.edge_iter().next().is_none() {
        let bounds = full_surface_bounds(surface)?;
        return Some(FaceTrim {
            loops: Vec::new(),
            loop_bounds: Vec::new(),
            edge_bounds: Vec::new(),
            bounds,
            param_tol: Point2::new(1.0e-9, 1.0e-9),
            period_u,
            period_v,
            fast,
            full: true,
            complement: false,
        });
    }
    let mut loops = Vec::new();
    let mut loop_bounds = Vec::new();
    let mut edge_bounds = Vec::new();
    let mut bounds = BoundingBox::<Point3>::new();
    let mut edge_endpoints = BoundingBox::<Point3>::new();
    let mut saw_wire = false;
    let mut complement_candidate = period_u.is_some() || period_v.is_some();
    for edge in face.edge_iter() {
        let (start, end) = edge.with_curve(|curve| {
            let (t0, t1) = curve.range_tuple();
            (curve.evaluate(t0), curve.evaluate(t1))
        });
        edge_endpoints.push(start);
        edge_endpoints.push(end);
    }
    let chord_tol = if edge_endpoints.is_empty() {
        BOUNDARY_CHORD_TOLERANCE
    } else {
        (BOUNDARY_CHORD_TOLERANCE * edge_endpoints.diameter().max(1.0e-6)).max(TOLERANCE)
    };
    for edge in face.edge_iter() {
        let points = edge.with_curve(|curve| {
            let mut points = curve.parameter_division(curve.range_tuple(), chord_tol).1;
            if points.len() < 2 {
                let (t0, t1) = curve.range_tuple();
                points = vec![curve.evaluate(t0), curve.evaluate(t1)];
            }
            points
        });
        if let Some(&first) = points.first() {
            let mut min = first;
            let mut max = first;
            for &point in &points[1..] {
                min.x = min.x.min(point.x);
                min.y = min.y.min(point.y);
                min.z = min.z.min(point.z);
                max.x = max.x.max(point.x);
                max.y = max.y.max(point.y);
                max.z = max.z.max(point.z);
            }
            edge_bounds.push((min, max));
            points.iter().for_each(|&point| bounds.push(point));
        }
    }
    let mut ready_loops: Vec<Vec<Point2>> = Vec::new();
    let mut wrapping: Vec<(usize, f64, Vec<Point2>, f64)> = Vec::new();
    if let Some(quad_uv) = full_domain_quad_uv(face, surface) {
        saw_wire = true;
        complement_candidate = false;
        ready_loops.push(quad_uv);
    } else {
        for wire in face.absolute_boundaries() {
            let mut polygon: Vec<Point2> = Vec::new();
            let mut hint: Option<(f64, f64)> = None;
            let mut previous: Option<Point2> = None;
            for edge in wire.edge_iter() {
                let mut points = edge.with_curve(|curve| {
                    let mut points = curve.parameter_division(curve.range_tuple(), chord_tol).1;
                    if points.len() < 2 {
                        let (t0, t1) = curve.range_tuple();
                        points = vec![curve.evaluate(t0), curve.evaluate(t1)];
                    }
                    points
                });
                // INVARIANT (WHY): Verify that `parameter_boundary_2d` agrees
                // with `surface.evaluate` at the edge endpoints and midpoint
                // before trusting it in `FaceTrim`. Trimmed rational quadratic
                // extrusion arcs can return linear-angle parameters (`theta/pi`)
                // instead of the carrier's rational B-spline `u`, skewing the
                // UV trim polygon by >0.3 units and detaching cylinder-cylinder
                // cross-bore intersections (`acid-4`). Guarded by
                // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
                let exact_verify_tol = chord_tol.max(TOLERANCE * 10.0);
                let exact = allow_exact_boundaries
                    .then(|| {
                        edge.with_curve(|curve| {
                            let uv_pts = curve.parameter_boundary_2d(surface, chord_tol)?;
                            if uv_pts.len() < 2 {
                                return None;
                            }
                            let (t0, t1) = curve.range_tuple();
                            let first_uv = uv_pts[0];
                            let last_uv = uv_pts[uv_pts.len() - 1];
                            let front_ok = surface
                                .evaluate(first_uv.x, first_uv.y)
                                .distance(curve.evaluate(t0))
                                <= exact_verify_tol;
                            let back_ok = surface
                                .evaluate(last_uv.x, last_uv.y)
                                .distance(curve.evaluate(t1))
                                <= exact_verify_tol;
                            (front_ok && back_ok).then_some(uv_pts)
                        })
                    })
                    .flatten();
                if let Some(mut exact) = exact {
                    if !edge.orientation() {
                        exact.reverse();
                    }
                    // `parameter_boundary_2d` returns a continuously unwrapped UV
                    // chain for this edge. Shift the entire chain as one rigid
                    // periodic translation so its start meets `previous` instead
                    // of re-wrapping internal half-period steps (e.g. 2-point
                    // semicircles where `±pi` is equidistant under `round`).
                    let offset = previous.map_or(Vector2::zero(), |reference| {
                        shift_to_near(exact[0], reference, period_u, period_v) - exact[0]
                    });
                    let skip = usize::from(!polygon.is_empty());
                    for raw in exact.into_iter().skip(skip) {
                        let parameter = raw + offset;
                        previous = Some(parameter);
                        hint = Some((parameter.x, parameter.y));
                        polygon.push(parameter);
                    }
                    continue;
                }
                if !edge.orientation() {
                    points.reverse();
                }
                let skip = usize::from(!polygon.is_empty());
                for point in points.into_iter().skip(skip) {
                    let raw = point_parameter_fast(
                        surface,
                        fast.as_ref(),
                        point,
                        hint,
                        TOLERANCE * 10.0,
                    )?;
                    let parameter = previous.map_or(raw, |reference| {
                        shift_to_near(raw, reference, period_u, period_v)
                    });
                    previous = Some(parameter);
                    hint = Some((parameter.x, parameter.y));
                    polygon.push(parameter);
                }
            }
            if polygon.len() >= 2 {
                saw_wire = true;
                if let Some((axis, period)) = wrapping_period(&polygon, period_u, period_v) {
                    complement_candidate = false;
                    let other = 1 - axis;
                    let center = polygon.iter().map(|point| point[other]).sum::<f64>()
                        / polygon.len() as f64;
                    wrapping.push((axis, period, polygon, center));
                } else {
                    if polygon.len() >= 3
                        && polygon
                            .first()
                            .zip(polygon.last())
                            .is_some_and(|(a, b)| a.distance(*b) < 1.0e-12)
                    {
                        polygon.pop();
                    }
                    if polygon.len() >= 3 {
                        if signed_parameter_area(&polygon) >= 0.0 {
                            complement_candidate = false;
                        }
                        ready_loops.push(polygon);
                    } else {
                        complement_candidate = false;
                    }
                }
            }
        }
    }
    wrapping.sort_by(|lhs, rhs| {
        lhs.0
            .cmp(&rhs.0)
            .then(lhs.3.total_cmp(&rhs.3))
            .then(lhs.1.total_cmp(&rhs.1))
    });
    let mut start = 0;
    while start < wrapping.len() {
        let end = start
            + wrapping[start..]
                .iter()
                .take_while(|entry| entry.0 == wrapping[start].0 && entry.1 == wrapping[start].1)
                .count();
        let group = &wrapping[start..end];
        if group.len() == 1 {
            // INVARIANT (WHY): A single periodic wrapping loop on a closed
            // pole-bounded carrier (such as a Ø1000 sphere clipped once near
            // its pole) bounds a spherical cap between the loop and the
            // opposite domain pole; closing it to that pole via `band_polygon`
            // keeps `face_trim` exact so analytic SSI resolves the face
            // directly without falling back to polygon-shell marching. Guarded
            // by `stage2g_4a_acid3_acid6_timeouts::large_sphere_high_ratio_cut_3axis_matrix`.
            let (axis, period, ref polygon, center) = group[0];
            let other = 1 - axis;
            let (u_range, v_range) = surface.parameter_range();
            let other_range = if other == 0 { u_range } else { v_range };
            let bound_val = |b: std::ops::Bound<f64>| match b {
                std::ops::Bound::Included(val) | std::ops::Bound::Excluded(val) => Some(val),
                std::ops::Bound::Unbounded => None,
            };
            if let (Some(other_min), Some(other_max)) =
                (bound_val(other_range.0), bound_val(other_range.1))
                && other_min.is_finite()
                && other_max.is_finite()
                && other_max > other_min
                && let (Some(first), Some(last)) = (polygon.first(), polygon.last())
            {
                let delta = last[axis] - first[axis];
                let is_lower = (axis == 0) == (delta > 0.0);
                let other_cap = if is_lower { other_max } else { other_min };
                let make_pt = |a_val: f64, o_val: f64| {
                    if axis == 0 {
                        Point2::new(a_val, o_val)
                    } else {
                        Point2::new(o_val, a_val)
                    }
                };
                let cap_boundary = [
                    make_pt(last[axis], other_cap),
                    make_pt(first[axis], other_cap),
                ];
                if let Some(band) = band_polygon(polygon, &cap_boundary, axis, period) {
                    ready_loops.push(band);
                    for o_step in 1..=4 {
                        let o_val = center + (other_cap - center) * (o_step as f64 / 4.0);
                        for a_step in 0..8 {
                            let a_val = first[axis] + delta * (a_step as f64 / 8.0);
                            let uv = make_pt(a_val, o_val);
                            let pt = surface.evaluate(uv.x, uv.y);
                            if pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite() {
                                bounds.push(pt);
                            }
                        }
                    }
                }
            }
        } else {
            for pair in group.as_chunks::<2>().0 {
                if let Some(polygon) = band_polygon(&pair[0].2, &pair[1].2, pair[0].0, pair[0].1) {
                    ready_loops.push(polygon);
                }
            }
        }
        start = end;
    }
    let mut param_min = Point2::new(f64::INFINITY, f64::INFINITY);
    let mut param_max = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
    for polygon in ready_loops {
        let min = polygon
            .iter()
            .fold(Point2::new(f64::INFINITY, f64::INFINITY), |min, p| {
                Point2::new(min.x.min(p.x), min.y.min(p.y))
            });
        let max = polygon.iter().fold(
            Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
            |max, p| Point2::new(max.x.max(p.x), max.y.max(p.y)),
        );
        param_min.x = param_min.x.min(min.x);
        param_min.y = param_min.y.min(min.y);
        param_max.x = param_max.x.max(max.x);
        param_max.y = param_max.y.max(max.y);
        loops.push(polygon);
        loop_bounds.push((min, max));
    }
    if loops.is_empty() || bounds.is_empty() {
        return None;
    }
    let complement = saw_wire && complement_candidate;
    let param_span = (param_max.x - param_min.x)
        .abs()
        .max((param_max.y - param_min.y).abs())
        .max(1.0e-6);
    let fallback_tol = (chord_tol * 8.0 * param_span / bounds.diameter().max(1.0e-12))
        .max(param_span * 1.0e-10)
        .max(1.0e-12);
    let mut scale_u = Vec::new();
    let mut scale_v = Vec::new();
    for polygon in &loops {
        for &parameter in polygon {
            let du = surface.derivative_u(parameter.x, parameter.y).magnitude();
            let dv = surface.derivative_v(parameter.x, parameter.y).magnitude();
            if du.is_finite() && du > 1.0e-15 {
                scale_u.push(du);
            }
            if dv.is_finite() && dv > 1.0e-15 {
                scale_v.push(dv);
            }
        }
    }
    let median = |values: &mut Vec<f64>| -> Option<f64> {
        if values.is_empty() {
            return None;
        }
        values.sort_by(|lhs, rhs| lhs.total_cmp(rhs));
        Some(values[values.len() / 2])
    };
    let world_tol = chord_tol * 4.0;
    let param_tol = Point2::new(
        median(&mut scale_u)
            .map(|scale| world_tol / scale)
            .unwrap_or(fallback_tol)
            .max(1.0e-12),
        median(&mut scale_v)
            .map(|scale| world_tol / scale)
            .unwrap_or(fallback_tol)
            .max(1.0e-12),
    );
    let bounds = if complement {
        full_surface_bounds(surface).unwrap_or(bounds)
    } else {
        bounds
    };
    Some(FaceTrim {
        loops,
        loop_bounds,
        edge_bounds,
        bounds,
        param_tol,
        period_u,
        period_v,
        fast,
        full: false,
        complement,
    })
}

fn signed_parameter_area(polygon: &[Point2]) -> f64 {
    let count = polygon.len();
    (0..count)
        .map(|index| {
            let p = polygon[index];
            let q = polygon[(index + 1) % count];
            (q.x + p.x) * (q.y - p.y)
        })
        .sum::<f64>()
        * 0.5
}

/// Bounding box of a closed face whose carrier covers its full parameter range.
fn full_surface_bounds<S>(surface: &S) -> Option<BoundingBox<Point3>>
where
    S: ParametricSurface3D<Point = Point3>,
{
    let (urange, vrange) = surface.parameter_range();
    let bound_value = |bound: std::ops::Bound<f64>, fallback: f64| -> f64 {
        match bound {
            std::ops::Bound::Included(value) | std::ops::Bound::Excluded(value) => value,
            std::ops::Bound::Unbounded => fallback,
        }
    };
    let (u0, u1) = (bound_value(urange.0, 0.0), bound_value(urange.1, 0.0));
    let (v0, v1) = (bound_value(vrange.0, 0.0), bound_value(vrange.1, 0.0));
    if ![u0, u1, v0, v1].into_iter().all(f64::is_finite) {
        return None;
    }
    let mut bounds = BoundingBox::<Point3>::new();
    const DIVISIONS: usize = 16;
    for i in 0..=DIVISIONS {
        let u = u0 + (u1 - u0) * i as f64 / DIVISIONS as f64;
        for j in 0..=DIVISIONS {
            let v = v0 + (v1 - v0) * j as f64 / DIVISIONS as f64;
            bounds.push(surface.evaluate(u, v));
        }
    }
    if bounds.is_empty() {
        return None;
    }
    let margin = 1.0e-6 * (1.0 + bounds.diameter());
    let (min, max) = (bounds.min(), bounds.max());
    let mut expanded = BoundingBox::<Point3>::new();
    for index in 0..8 {
        expanded.push(Point3::new(
            if index & 1 == 0 {
                min.x - margin
            } else {
                max.x + margin
            },
            if index & 2 == 0 {
                min.y - margin
            } else {
                max.y + margin
            },
            if index & 4 == 0 {
                min.z - margin
            } else {
                max.z + margin
            },
        ));
    }
    Some(expanded)
}

fn inside_trim<S>(
    trim: &FaceTrim,
    surface: &S,
    point: Point3,
    hint: &mut Option<(f64, f64)>,
    surface_tol: f64,
) -> bool
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    if trim.full {
        return true;
    }
    // `trim.bounds` is the bounding box of the boundary edges in 3D, which for
    // a curved surface (a wavy B-spline cap, for example) need not contain the
    // surface interior: its boundary can lie in one plane while the face
    // bulges out of it. Containment is therefore decided in parameter space
    // below, where the trim polygon lives.
    let Some(parameter) =
        point_parameter_fast(surface, trim.fast.as_ref(), point, *hint, surface_tol)
    else {
        return false;
    };
    *hint = Some((parameter.x, parameter.y));
    let inside = point_in_polygon(
        &trim.loops,
        &trim.loop_bounds,
        parameter,
        trim.param_tol,
        trim.period_u,
        trim.period_v,
    );
    if trim.complement { !inside } else { inside }
}

fn clip_segment_to_bounds(
    start: Point3,
    end: Point3,
    min: Point3,
    max: Point3,
    epsilon: f64,
) -> Option<(Point3, Point3)> {
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let direction = end - start;
    for axis in 0..3 {
        let origin = start[axis];
        let delta = direction[axis];
        let lo = min[axis] - epsilon;
        let hi = max[axis] + epsilon;
        if delta.abs() <= f64::EPSILON {
            if origin < lo || origin > hi {
                return None;
            }
            continue;
        }
        let mut a = (lo - origin) / delta;
        let mut b = (hi - origin) / delta;
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        t0 = t0.max(a);
        t1 = t1.min(b);
        if t0 > t1 {
            return None;
        }
    }
    Some((start + direction * t0, start + direction * t1))
}

fn branch_samples(
    branch: &IntersectionBranch,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    extra_seed_points: &[Point3],
) -> Option<(Vec<Point3>, bool)> {
    if branch.closed {
        return Some((branch.points.clone(), true));
    }
    if branch.points.len() > 2 {
        return Some((branch.points.clone(), false));
    }
    let (p0, p1) = (*branch.points.first()?, *branch.points.last()?);
    if branch.points.len() < 2 {
        return Some((vec![p0], false));
    }
    let margin0 = 1.0e-4 * (1.0 + trim0.bounds.diameter());
    let margin1 = 1.0e-4 * (1.0 + trim1.bounds.diameter());
    let min = Point3::new(
        trim0.bounds.min().x.max(trim1.bounds.min().x) - margin0.min(margin1),
        trim0.bounds.min().y.max(trim1.bounds.min().y) - margin0.min(margin1),
        trim0.bounds.min().z.max(trim1.bounds.min().z) - margin0.min(margin1),
    );
    let max = Point3::new(
        trim0.bounds.max().x.min(trim1.bounds.max().x) + margin0.min(margin1),
        trim0.bounds.max().y.min(trim1.bounds.max().y) + margin0.min(margin1),
        trim0.bounds.max().z.min(trim1.bounds.max().z) + margin0.min(margin1),
    );
    if (0..3).any(|axis| min[axis] > max[axis]) {
        return Some((Vec::new(), false));
    }
    let (a, b) =
        clip_segment_to_bounds(p0, p1, min, max, 1.0e-7 * (1.0 + max.to_vec().magnitude()))?;
    let ab = b - a;
    let ab_len2 = ab.magnitude2();
    let mut ts: Vec<f64> = (0..=OPEN_LINE_SAMPLES)
        .map(|index| index as f64 / OPEN_LINE_SAMPLES as f64)
        .collect();
    // INVARIANT (WHY): When a straight intersection line (e.g. parallel
    // cylinder-cylinder or plane-cylinder) crosses a narrow trim sliver
    // bounded by existing face vertices narrower than `1 / OPEN_LINE_SAMPLES`
    // (such as the `2e-5` quadruple-bore sliver in `acid-4`), projecting near-
    // line face vertices onto `a..b` and sampling their midpoints guarantees
    // at least one sample lands inside the sliver. Guarded by
    // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
    if ab_len2 > TOLERANCE * TOLERANCE && !extra_seed_points.is_empty() {
        let near_tol = (trim0.bounds.diameter().max(trim1.bounds.diameter())
            * LINE_SEED_PROXIMITY_FACTOR)
            .max(TOLERANCE * 100.0);
        let mut vertex_ts: Vec<f64> = Vec::new();
        for &pt in extra_seed_points {
            let t = (pt - a).dot(ab) / ab_len2;
            if (0.0..=1.0).contains(&t) {
                let proj = a + ab * t;
                if proj.distance(pt) <= near_tol {
                    vertex_ts.push(t);
                }
            }
        }
        if !vertex_ts.is_empty() {
            vertex_ts.sort_by(f64::total_cmp);
            let step = (TOLERANCE * 2.0 / ab_len2.sqrt()).min(1.0e-4);
            for &vt in &vertex_ts {
                ts.push((vt - step).clamp(0.0, 1.0));
                ts.push(vt);
                ts.push((vt + step).clamp(0.0, 1.0));
            }
            for pair in vertex_ts.windows(2) {
                ts.push(0.5 * (pair[0] + pair[1]));
            }
            ts.sort_by(f64::total_cmp);
            ts.dedup_by(|x, y| (*x - *y).abs() <= 1.0e-12);
        }
    }
    let points = ts.into_iter().map(|t| a + ab * t).collect();
    Some((points, false))
}

#[allow(clippy::too_many_arguments)]
fn project_to_surface_intersection<S>(
    mut point: Point3,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    surface0: &S,
    surface1: &S,
    hint0: &mut Option<(f64, f64)>,
    hint1: &mut Option<(f64, f64)>,
    surface_tol: f64,
) -> Point3
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let project_tol = surface_tol.max(1.0);
    for _ in 0..4 {
        let Some(uv0) =
            point_parameter_fast(surface0, trim0.fast.as_ref(), point, *hint0, project_tol)
        else {
            break;
        };
        let Some(uv1) =
            point_parameter_fast(surface1, trim1.fast.as_ref(), point, *hint1, project_tol)
        else {
            break;
        };
        *hint0 = Some((uv0.x, uv0.y));
        *hint1 = Some((uv1.x, uv1.y));
        let q0 = surface0.evaluate(uv0.x, uv0.y);
        let q1 = surface1.evaluate(uv1.x, uv1.y);
        if q0.distance(point) <= TOLERANCE * 0.1 && q1.distance(point) <= TOLERANCE * 0.1 {
            break;
        }
        let n0_raw = surface0.normal(uv0.x, uv0.y);
        let n1_raw = surface1.normal(uv1.x, uv1.y);
        let len0 = n0_raw.magnitude();
        let len1 = n1_raw.magnitude();
        if len0 <= 1.0e-12 || len1 <= 1.0e-12 {
            break;
        }
        let n0 = n0_raw / len0;
        let n1 = n1_raw / len1;
        let c = n0.dot(n1);
        let det = 1.0 - c * c;
        if det <= 1.0e-6 {
            break;
        }
        let r0 = (q0 - point).dot(n0);
        let r1 = (q1 - point).dot(n1);
        let alpha = (r0 - c * r1) / det;
        let beta = (r1 - c * r0) / det;
        let step = n0 * alpha + n1 * beta;
        if !step.x.is_finite() || !step.y.is_finite() || !step.z.is_finite() {
            break;
        }
        point += step;
        if step.magnitude() <= 1.0e-11 {
            break;
        }
    }
    point
}

#[allow(clippy::too_many_arguments)]
fn refine_boundary<S>(
    inside_point: Point3,
    outside_point: Point3,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    surface0: &S,
    surface1: &S,
    hint00: &mut Option<(f64, f64)>,
    hint01: &mut Option<(f64, f64)>,
    surface_tol: f64,
) -> Point3
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let mut inside = inside_point;
    let mut outside = outside_point;
    for _ in 0..48 {
        let chord_mid = inside.midpoint(outside);
        let chord_len = inside.distance(outside);
        let middle = if chord_len > 0.1 {
            let projected = project_to_surface_intersection(
                chord_mid,
                trim0,
                trim1,
                surface0,
                surface1,
                hint00,
                hint01,
                surface_tol.max(chord_len),
            );
            if projected.distance(chord_mid) <= chord_len * 0.5 {
                projected
            } else {
                chord_mid
            }
        } else {
            chord_mid
        };
        let still_inside = inside_trim(trim0, surface0, middle, hint00, surface_tol)
            && inside_trim(trim1, surface1, middle, hint01, surface_tol);
        if still_inside {
            inside = middle;
        } else {
            outside = middle;
        }
        if inside.distance(outside) <= 1.0e-10 {
            break;
        }
    }
    inside.midpoint(outside)
}

#[allow(clippy::too_many_arguments)]
fn inside_trim_with_uv<S>(
    trim: &FaceTrim,
    surface: &S,
    point: Point3,
    known_uv: Option<Point2>,
    hint: &mut Option<(f64, f64)>,
    surface_tol: f64,
) -> bool
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    if trim.full {
        return true;
    }
    // INVARIANT (WHY): NURBS SSI tracing already produces exact `(u, v)`
    // coordinates on both surfaces; verifying `known_uv` via a single
    // `surface.evaluate` before falling back to `point_parameter_fast` avoids
    // thousands of full-grid `search_parameter` scans on multi-turn helical
    // B-spline faces. Guarded by
    // `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
    if let Some(uv) = known_uv
        && uv.x.is_finite()
        && uv.y.is_finite()
        && surface.evaluate(uv.x, uv.y).distance(point) <= surface_tol
    {
        *hint = Some((uv.x, uv.y));
        let inside = point_in_polygon(
            &trim.loops,
            &trim.loop_bounds,
            uv,
            trim.param_tol,
            trim.period_u,
            trim.period_v,
        );
        return if trim.complement { !inside } else { inside };
    }
    inside_trim(trim, surface, point, hint, surface_tol)
}

#[allow(clippy::too_many_arguments)]
fn clip_branch<S>(
    branch: &IntersectionBranch,
    uv_hints: Option<(&[Point2], &[Point2])>,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    surface0: &S,
    surface1: &S,
    open_surface_tol: f64,
    extra_seed_points: &[Point3],
) -> Vec<Vec<Point3>>
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let Some((points, closed)) = branch_samples(branch, trim0, trim1, extra_seed_points) else {
        return Vec::new();
    };
    if points.len() < 2 {
        return Vec::new();
    }
    let sample_bounds: BoundingBox<Point3> = points.iter().copied().collect();
    let surface_tol = if closed {
        TOLERANCE * 10.0 + 3.0e-4 * sample_bounds.diameter().max(1.0e-3)
    } else {
        open_surface_tol
    };
    let mut hint00 = None;
    let mut hint01 = None;
    let (uv0_slice, uv1_slice) = match uv_hints {
        Some((u0, u1)) if u0.len() == points.len() && u1.len() == points.len() => {
            (Some(u0), Some(u1))
        }
        _ => (None, None),
    };
    let inside_pair: Vec<(bool, bool)> = points
        .iter()
        .enumerate()
        .map(|(idx, &point)| {
            let known0 = uv0_slice.map(|s| s[idx]);
            let known1 = uv1_slice.map(|s| s[idx]);
            let in0 = inside_trim_with_uv(trim0, surface0, point, known0, &mut hint00, surface_tol);
            let in1 = inside_trim_with_uv(trim1, surface1, point, known1, &mut hint01, surface_tol);
            (in0, in1)
        })
        .collect();
    let all_inside = inside_pair.iter().all(|&(in0, in1)| in0 && in1);
    if all_inside {
        if closed {
            let mut loop_points = points;
            loop_points.push(loop_points[0]);
            return vec![loop_points];
        }
        return vec![points];
    }
    if closed {
        let Some(start) = inside_pair.iter().position(|&(in0, in1)| !(in0 && in1)) else {
            return Vec::new();
        };
        let n = points.len();
        let mut ordered_points = Vec::with_capacity(n + 1);
        let mut ordered_inside = Vec::with_capacity(n + 1);
        for step in 0..=n {
            let index = (start + step) % n;
            ordered_points.push(points[index]);
            ordered_inside.push(inside_pair[index]);
        }
        return clip_open_sequence(
            &ordered_points,
            &ordered_inside,
            trim0,
            trim1,
            surface0,
            surface1,
            &mut hint00,
            &mut hint01,
            surface_tol,
        );
    }
    clip_open_sequence(
        &points,
        &inside_pair,
        trim0,
        trim1,
        surface0,
        surface1,
        &mut hint00,
        &mut hint01,
        surface_tol,
    )
}

/// Checks whether a point lies strictly inside `trim` (with tight UV tolerance)
/// after projecting onto `surface`.
fn strict_inside_trim<S>(
    trim: &FaceTrim,
    surface: &S,
    point: Point3,
    hint: &mut Option<(f64, f64)>,
) -> bool
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    if trim.full {
        return true;
    }
    let Some(parameter) =
        point_parameter_fast(surface, trim.fast.as_ref(), point, *hint, TOLERANCE * 100.0)
    else {
        return false;
    };
    *hint = Some((parameter.x, parameter.y));
    if surface.evaluate(parameter.x, parameter.y).distance(point)
        > TOLERANCE * MIDPOINT_WORLD_VIOLATION_FACTOR
    {
        return false;
    }
    let tight = Point2::new(STRICT_TRIM_UV_TOL, STRICT_TRIM_UV_TOL);
    let inside = point_in_polygon(
        &trim.loops,
        &trim.loop_bounds,
        parameter,
        tight,
        trim.period_u,
        trim.period_v,
    );
    if trim.complement { !inside } else { inside }
}

/// Recovers a short intersection run spanning `[t_enter, t_exit]` inside a
/// single branch segment `[p0, p1]` when `trim0` and `trim1` transition in
/// opposite directions across the segment (for example two cylinder seams
/// offset by `1e-5` whose overlap band is narrower than the branch sample
/// spacing).
#[allow(clippy::too_many_arguments)]
fn recover_cross_seam_overlap<S>(
    p0: Point3,
    p1: Point3,
    in0_start: bool,
    in1_start: bool,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    surface0: &S,
    surface1: &S,
    hint00: &mut Option<(f64, f64)>,
    hint01: &mut Option<(f64, f64)>,
) -> Option<Vec<Point3>>
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let eval_on_curve =
        |t: f64, h0: &mut Option<(f64, f64)>, h1: &mut Option<(f64, f64)>| -> Point3 {
            let seed = p0 + (p1 - p0) * t;
            project_to_surface_intersection(
                seed,
                trim0,
                trim1,
                surface0,
                surface1,
                h0,
                h1,
                TOLERANCE * 10.0,
            )
        };
    let bisect_transition = |use_trim0: bool,
                             start_val: bool,
                             h0: &mut Option<(f64, f64)>,
                             h1: &mut Option<(f64, f64)>|
     -> f64 {
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        for _ in 0..CROSS_SEAM_BISECTION_STEPS {
            let mid = 0.5 * (lo + hi);
            let pt = eval_on_curve(mid, h0, h1);
            let flag = if use_trim0 {
                strict_inside_trim(trim0, surface0, pt, h0)
            } else {
                strict_inside_trim(trim1, surface1, pt, h1)
            };
            if flag == start_val {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let t0 = bisect_transition(true, in0_start, hint00, hint01);
    let t1 = bisect_transition(false, in1_start, hint00, hint01);
    let (t_enter, t_exit) = if !in0_start && in1_start {
        (t0, t1)
    } else {
        (t1, t0)
    };
    if t_exit <= t_enter {
        return None;
    }
    let start_pt = eval_on_curve(t_enter, hint00, hint01);
    let end_pt = eval_on_curve(t_exit, hint00, hint01);
    if start_pt.distance(end_pt) <= TOLERANCE {
        return None;
    }
    let mid_pt = eval_on_curve(0.5 * (t_enter + t_exit), hint00, hint01);
    if !strict_inside_trim(trim0, surface0, mid_pt, hint00)
        || !strict_inside_trim(trim1, surface1, mid_pt, hint01)
    {
        return None;
    }
    Some(vec![start_pt, mid_pt, end_pt])
}

#[allow(clippy::too_many_arguments)]
fn clip_open_sequence<S>(
    points: &[Point3],
    inside_pair: &[(bool, bool)],
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    surface0: &S,
    surface1: &S,
    hint00: &mut Option<(f64, f64)>,
    hint01: &mut Option<(f64, f64)>,
    surface_tol: f64,
) -> Vec<Vec<Point3>>
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let mut runs = Vec::new();
    let mut current: Option<Vec<Point3>> = None;
    if inside_pair
        .first()
        .copied()
        .is_some_and(|(in0, in1)| in0 && in1)
    {
        current = Some(vec![points[0]]);
    }
    for index in 0..points.len().saturating_sub(1) {
        let (in0_a, in1_a) = inside_pair[index];
        let (in0_b, in1_b) = inside_pair[index + 1];
        let (a, b) = (in0_a && in1_a, in0_b && in1_b);
        match (a, b) {
            (true, true) => {
                if let Some(run) = &mut current {
                    run.push(points[index + 1]);
                }
            }
            (true, false) => {
                if let Some(mut run) = current.take() {
                    let end = refine_boundary(
                        points[index],
                        points[index + 1],
                        trim0,
                        trim1,
                        surface0,
                        surface1,
                        &mut *hint00,
                        &mut *hint01,
                        surface_tol,
                    );
                    run.push(end);
                    if run.len() >= 2 {
                        runs.push(run);
                    }
                }
            }
            (false, true) => {
                let start = refine_boundary(
                    points[index + 1],
                    points[index],
                    trim0,
                    trim1,
                    surface0,
                    surface1,
                    &mut *hint00,
                    &mut *hint01,
                    surface_tol,
                );
                current = Some(vec![start, points[index + 1]]);
            }
            (false, false) => {
                // INVARIANT (WHY): When `trim0` and `trim1` flip in opposite
                // directions across one coarse branch segment (e.g. cylinder
                // seams offset by `1e-5` in `acid-4`), a real overlap bridge
                // narrower than the sample spacing can sit strictly inside the
                // segment; bisecting both trim transitions recovers the bridge
                // while rejecting disjoint faces. Guarded by
                // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
                if in0_a != in0_b
                    && in1_a != in1_b
                    && in0_a != in1_a
                    && let Some(bridge) = recover_cross_seam_overlap(
                        points[index],
                        points[index + 1],
                        in0_a,
                        in1_a,
                        trim0,
                        trim1,
                        surface0,
                        surface1,
                        &mut *hint00,
                        &mut *hint01,
                    )
                {
                    runs.push(bridge);
                }
            }
        }
    }
    if let Some(run) = current
        && run.len() >= 2
    {
        runs.push(run);
    }
    runs.into_iter()
        .map(simplify_polyline)
        .filter(|run| {
            run.len() >= 2
                && run
                    .windows(2)
                    .map(|pair| pair[0].distance(pair[1]))
                    .sum::<f64>()
                    > TOLERANCE
        })
        .collect()
}

fn simplify_polyline(points: Vec<Point3>) -> Vec<Point3> {
    let mut out: Vec<Point3> = Vec::with_capacity(points.len());
    for point in points {
        out.push(point);
        while out.len() >= 3 {
            let a = out[out.len() - 3];
            let b = out[out.len() - 2];
            let c = out[out.len() - 1];
            let ac = c - a;
            let len2 = ac.magnitude2();
            if len2 <= f64::EPSILON {
                break;
            }
            let t = ((b - a).dot(ac) / len2).clamp(0.0, 1.0);
            let distance = (a + ac * t).distance(b);
            if distance <= TOLERANCE * 0.01 && t > 0.0 && t < 1.0 {
                let _ = out.try_remove(out.len() - 2);
            } else {
                break;
            }
        }
    }
    out
}

fn refine_on_face_boundary<C, S>(
    point: Point3,
    face: &Face<Point3, C, S>,
    face_trim: &FaceTrim,
    other_surface: &S,
    other_fast: Option<&FastMap>,
) -> Option<Point3>
where
    C: Clone
        + BoundedCurve<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>
        + SearchNearestParameter<CurveParameter, Point = Point3>,
    S: ParametricSurface3D<Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let mut best: Option<(f64, Point3)> = None;
    let gate_tolerance = 1.0e-2 * (1.0 + point.to_vec().magnitude());
    let near_tolerance = 2.0e-2 * (1.0 + point.to_vec().magnitude());
    for (edge_index, edge) in face.edge_iter().enumerate() {
        if let Some((min, max)) = face_trim.edge_bounds.get(edge_index)
            && (point.x < min.x - near_tolerance
                || point.x > max.x + near_tolerance
                || point.y < min.y - near_tolerance
                || point.y > max.y + near_tolerance
                || point.z < min.z - near_tolerance
                || point.z > max.z + near_tolerance)
        {
            continue;
        }
        let curve = edge.curve();
        let (t0, t1) = curve.range_tuple();
        let (t_lo, t_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        let front = curve.evaluate(t0);
        let mut previous = front;
        let mut prev_t = t0;
        let mut best_prox = (f64::INFINITY, t0);
        const PROXIMITY_SAMPLES: usize = 16;
        for index in 1..=PROXIMITY_SAMPLES {
            let parameter = t0 + (t1 - t0) * index as f64 / PROXIMITY_SAMPLES as f64;
            let sample = curve.evaluate(parameter);
            let segment = sample - previous;
            let length2 = segment.magnitude2();
            let ratio = if length2 > 0.0 {
                ((point - previous).dot(segment) / length2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dist = (point - (previous + segment * ratio)).magnitude();
            if dist < best_prox.0 {
                best_prox = (dist, prev_t + (parameter - prev_t) * ratio);
            }
            previous = sample;
            prev_t = parameter;
        }
        if best_prox.0 > near_tolerance {
            continue;
        }
        let mut t = curve
            .search_nearest_parameter(point, Some(best_prox.1), 100)
            .or_else(|| curve.search_nearest_parameter(point, None, 100))
            .unwrap_or(best_prox.1)
            .clamp(t_lo, t_hi);
        let fd_step = ((t_hi - t_lo) * 1.0e-7).max(1.0e-9);
        let mut neg_bracket: Option<(f64, f64, Point3)> = None;
        let mut pos_bracket: Option<(f64, f64, Point3)> = None;
        for _ in 0..32 {
            let q = curve.evaluate(t);
            let parameter2 = if let Some(map) = other_fast {
                match fast_nearest_parameter(map, q, None) {
                    Some(parameter) => parameter,
                    None => match other_surface.search_nearest_parameter(q, None, 100) {
                        Some(parameter) => parameter.into(),
                        None => break,
                    },
                }
            } else {
                let Some(parameter) = other_surface.search_nearest_parameter(q, None, 100) else {
                    break;
                };
                parameter.into()
            };
            let projected = other_surface.evaluate(parameter2.x, parameter2.y);
            let normal = other_surface.normal(parameter2.x, parameter2.y);
            let signed_error = (projected - q).dot(normal);
            if signed_error < 0.0
                && neg_bracket.is_none_or(|(tn, _, _)| {
                    pos_bracket.is_none_or(|(tp, _, _)| (t - tp).abs() < (tn - tp).abs())
                })
            {
                neg_bracket = Some((t, signed_error, q));
            } else if signed_error > 0.0
                && pos_bracket.is_none_or(|(tp, _, _)| {
                    neg_bracket.is_none_or(|(tn, _, _)| (t - tn).abs() < (tp - tn).abs())
                })
            {
                pos_bracket = Some((t, signed_error, q));
            }
            let raw_tangent = curve.derivative(t);
            let tangent = if raw_tangent.x.is_finite()
                && raw_tangent.y.is_finite()
                && raw_tangent.z.is_finite()
                && raw_tangent.magnitude2() > 0.0
            {
                raw_tangent
            } else {
                // Seam `SurfaceCurve`/`ParameterCurve` edges can return `NaN`
                // from analytic `derivative` at knot/seam transitions; fall
                // back to a bounded central difference on `[t_lo, t_hi]`.
                let ta = (t - fd_step).max(t_lo);
                let tb = (t + fd_step).min(t_hi);
                if tb - ta <= 1.0e-15 {
                    break;
                }
                (curve.evaluate(tb) - curve.evaluate(ta)) / (tb - ta)
            };
            let denominator = tangent.dot(normal);
            if !denominator.is_finite() || denominator.abs() <= 1.0e-14 {
                break;
            }
            let delta = signed_error / denominator;
            if !delta.is_finite() {
                break;
            }
            let mut next = (t + delta).clamp(t_lo, t_hi);
            // INVARIANT (WHY): When Newton oscillates across a sign change
            // (for example an endpoint-snap discontinuity of `SurfaceCurve`
            // within `TOLERANCE` of `t_lo`/`t_hi` in `acid-4`), bisect the
            // opposite-sign bracket so convergence is guaranteed without a
            // 2-cycle. Guarded by
            // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
            if let (Some((tn, _, _)), Some((tp, _, _))) = (neg_bracket, pos_bracket) {
                let (b_lo, b_hi) = if tn < tp { (tn, tp) } else { (tp, tn) };
                if next <= b_lo || next >= b_hi {
                    next = 0.5 * (b_lo + b_hi);
                }
            }
            if (next - t).abs() <= 1.0e-13 {
                t = next;
                break;
            }
            t = next;
        }
        let mut q = curve.evaluate(t);
        let other_dist = |cand: Point3| -> Option<f64> {
            let parameter = if let Some(map) = other_fast {
                fast_nearest_parameter(map, cand, None).or_else(|| {
                    other_surface
                        .search_nearest_parameter(cand, None, 100)
                        .map(Into::into)
                })?
            } else {
                other_surface
                    .search_nearest_parameter(cand, None, 100)?
                    .into()
            };
            Some(
                other_surface
                    .evaluate(parameter.x, parameter.y)
                    .distance(cand),
            )
        };
        let Some(mut surface_dist) = other_dist(q) else {
            continue;
        };
        // INVARIANT (WHY): A `SurfaceCurve` edge can snap `evaluate(t)` to its
        // endpoint for `|t - t_end| <= TOLERANCE`, creating a step jump across
        // `other_surface` where no `t` satisfies `dist <= TOLERANCE` even
        // though the curve genuinely crosses `other_surface` right beside the
        // endpoint vertex (`acid-4` quadruple bore intersection). When a
        // converged opposite-sign bracket straddles that endpoint jump,
        // linearly interpolate along the jump chord `qn -> qp` and project onto
        // `other_surface` along that chord so the crossing lies within
        // `TOLERANCE` of BOTH carrier surfaces (passing strict
        // `Face::is_geometric_consistent`). Guarded by
        // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
        if surface_dist > TOLERANCE
            && let (Some((tn, err_n, qn)), Some((tp, err_p, qp))) = (neg_bracket, pos_bracket)
            && (tp - tn).abs() <= TOLERANCE * 2.0
            && (err_p - err_n).abs() > 1.0e-18
        {
            let chord = qp - qn;
            let chord_len = chord.magnitude();
            if chord_len > 1.0e-15 {
                let chord_dir = chord / chord_len;
                let alpha = (-err_n / (err_p - err_n)).clamp(0.0, 1.0);
                let mut cand = qn + chord * alpha;
                for _ in 0..4 {
                    let param = if let Some(map) = other_fast {
                        fast_nearest_parameter(map, cand, None).or_else(|| {
                            other_surface
                                .search_nearest_parameter(cand, None, 100)
                                .map(Into::into)
                        })
                    } else {
                        other_surface
                            .search_nearest_parameter(cand, None, 100)
                            .map(Into::into)
                    };
                    let Some(param) = param else {
                        break;
                    };
                    let proj = other_surface.evaluate(param.x, param.y);
                    let nrm = other_surface.normal(param.x, param.y);
                    let denom = chord_dir.dot(nrm);
                    if !denom.is_finite() || denom.abs() <= 1.0e-12 {
                        break;
                    }
                    let step = (proj - cand).dot(nrm) / denom;
                    if !step.is_finite() {
                        break;
                    }
                    cand += chord_dir * step;
                }
                if let Some(cand_dist) = other_dist(cand)
                    && cand_dist <= TOLERANCE
                {
                    q = cand;
                    surface_dist = cand_dist;
                }
            }
        }
        if surface_dist > TOLERANCE {
            continue;
        }
        let distance = q.distance(point);
        if best.as_ref().is_none_or(|(known, _)| distance < *known) {
            best = Some((distance, q));
        }
    }
    best.and_then(|(distance, q)| (distance <= gate_tolerance).then_some(q))
}

fn snap_endpoint_to_trim_boundary<S>(point: Point3, surface: &S, trim: &FaceTrim) -> Option<Point3>
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let parameter =
        point_parameter_fast(surface, trim.fast.as_ref(), point, None, TOLERANCE * 100.0)?;
    let mut best: Option<(f64, Point2)> = None;
    for (polygon, (min, max)) in trim.loops.iter().zip(trim.loop_bounds.iter()) {
        let center = Point2::new((min.x + max.x) * 0.5, (min.y + max.y) * 0.5);
        let shifted = shift_to_near(parameter, center, trim.period_u, trim.period_v);
        let n = polygon.len();
        for index in 0..n {
            let a = polygon[index];
            let b = polygon[(index + 1) % n];
            let along = b - a;
            let t = ((shifted - a).dot(along) / along.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
            let candidate = a + along * t;
            let distance = shifted.distance(candidate);
            if best.is_none_or(|(known, _)| distance < known) {
                best = Some((distance, candidate));
            }
        }
    }
    let (distance, snapped) = best?;
    let tolerance = trim.param_tol.x.max(trim.param_tol.y) * 32.0;
    (distance <= tolerance).then(|| surface.evaluate(snapped.x, snapped.y))
}

fn point_on_surface<S>(surface: &S, trim: &FaceTrim, point: Point3) -> bool
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let tolerance = TOLERANCE * 10.0;
    let fast_ok = point_parameter_fast(surface, trim.fast.as_ref(), point, None, tolerance)
        .is_some_and(|parameter| {
            surface.evaluate(parameter.x, parameter.y).distance(point) <= tolerance
        });
    if fast_ok {
        return true;
    }
    surface
        .search_nearest_parameter(point, None, 100)
        .is_some_and(|(u, v)| surface.evaluate(u, v).distance(point) <= tolerance)
}

fn trim_violation<S>(surface: &S, trim: &FaceTrim, point: Point3) -> f64
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    if trim.full {
        return 0.0;
    }
    let Some(parameter) =
        point_parameter_fast(surface, trim.fast.as_ref(), point, None, TOLERANCE * 1000.0)
    else {
        return f64::INFINITY;
    };
    // INVARIANT (WHY): On bounded partial surfaces (such as half-cylinder
    // `ExtrudedCurve` faces in `acid-4`), `search_nearest_parameter` clamps
    // exterior points to the domain edge `u = 0` or `u = 1` where
    // `point_in_polygon` reports `inside == true`. Include the 3D residual
    // `surface_dist` so points past a bounded domain seam are never reported as
    // zero-violation interior points. Guarded by
    // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
    let surface_dist = surface.evaluate(parameter.x, parameter.y).distance(point);
    let world_tol =
        (BOUNDARY_CHORD_TOLERANCE * trim.bounds.diameter().max(1.0e-6)).max(TOLERANCE) * 4.0;
    let clamped_violation = if surface_dist > TOLERANCE {
        surface_dist / world_tol
    } else {
        0.0
    };
    let tight = Point2::new(STRICT_TRIM_UV_TOL, STRICT_TRIM_UV_TOL);
    let inside = point_in_polygon(
        &trim.loops,
        &trim.loop_bounds,
        parameter,
        tight,
        trim.period_u,
        trim.period_v,
    );
    let inside = if trim.complement { !inside } else { inside };
    if inside {
        return clamped_violation;
    }
    trim.loops
        .iter()
        .zip(trim.loop_bounds.iter())
        .flat_map(|(polygon, (min, max))| {
            let center = Point2::new((min.x + max.x) * 0.5, (min.y + max.y) * 0.5);
            let shifted = shift_to_near(parameter, center, trim.period_u, trim.period_v);
            let n = polygon.len();
            (0..n).map(move |index| {
                let a = polygon[index];
                let b = polygon[(index + 1) % n];
                let along = b - a;
                let t =
                    ((shifted - a).dot(along) / along.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
                let delta = shifted - (a + along * t);
                (delta.x / trim.param_tol.x.max(1.0e-12))
                    .hypot(delta.y / trim.param_tol.y.max(1.0e-12))
            })
        })
        .fold(f64::INFINITY, f64::min)
        .max(clamped_violation)
}

/// World-space distance from `point` to the nearest trim boundary segment when
/// `point` lies outside the face trim, or `0.0` when it is inside/full.
fn trim_boundary_world_violation<S>(surface: &S, trim: &FaceTrim, point: Point3) -> f64
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    if trim.full {
        return 0.0;
    }
    let Some(parameter) =
        point_parameter_fast(surface, trim.fast.as_ref(), point, None, TOLERANCE * 1000.0)
    else {
        return f64::INFINITY;
    };
    let surface_dist = surface.evaluate(parameter.x, parameter.y).distance(point);
    let clamped_world = if surface_dist > TOLERANCE {
        surface_dist
    } else {
        0.0
    };
    let tight = Point2::new(STRICT_TRIM_UV_TOL, STRICT_TRIM_UV_TOL);
    let inside = point_in_polygon(
        &trim.loops,
        &trim.loop_bounds,
        parameter,
        tight,
        trim.period_u,
        trim.period_v,
    );
    let inside = if trim.complement { !inside } else { inside };
    if inside {
        return clamped_world;
    }
    trim.loops
        .iter()
        .zip(trim.loop_bounds.iter())
        .flat_map(|(polygon, (min, max))| {
            let center = Point2::new((min.x + max.x) * 0.5, (min.y + max.y) * 0.5);
            let shifted = shift_to_near(parameter, center, trim.period_u, trim.period_v);
            let n = polygon.len();
            (0..n).map(move |index| {
                let a = polygon[index];
                let b = polygon[(index + 1) % n];
                let along = b - a;
                let t =
                    ((shifted - a).dot(along) / along.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
                let boundary = a + along * t;
                let boundary_parameter =
                    shift_to_near(boundary, parameter, trim.period_u, trim.period_v);
                surface
                    .evaluate(boundary_parameter.x, boundary_parameter.y)
                    .distance(point)
            })
        })
        .filter(|distance| distance.is_finite())
        .fold(f64::INFINITY, f64::min)
        .max(clamped_world)
}

#[derive(Clone, Copy)]
struct EndpointCandidateRank {
    excess: f64,
    correction: f64,
    violation_sum: f64,
    distance: f64,
}

impl EndpointCandidateRank {
    fn is_better_than(&self, known: &Self) -> bool {
        known
            .excess
            .total_cmp(&self.excess)
            .then_with(|| {
                let tie =
                    32.0 * f64::EPSILON * (1.0 + known.correction.abs().max(self.correction.abs()));
                if (known.correction - self.correction).abs() > tie {
                    known.correction.total_cmp(&self.correction)
                } else {
                    known
                        .violation_sum
                        .total_cmp(&self.violation_sum)
                        .then_with(|| known.distance.total_cmp(&self.distance))
                }
            })
            .is_gt()
    }
}

fn refine_endpoint<C, S>(
    point: Point3,
    face0: &Face<Point3, C, S>,
    surface0: &S,
    trim0: &FaceTrim,
    face1: &Face<Point3, C, S>,
    surface1: &S,
    trim1: &FaceTrim,
) -> Point3
where
    C: Clone
        + BoundedCurve<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>
        + SearchNearestParameter<CurveParameter, Point = Point3>,
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let mut best: Option<(EndpointCandidateRank, Point3)> = None;
    // INVARIANT (WHY): An endpoint inside the trim tolerance band must minimize
    // total geometric correction -- displacement from the raw SSI endpoint plus
    // world-space distance outside either face trim -- rather than either raw
    // parameter violation alone (which snaps curved rims to distant interior
    // seams) or raw point proximity alone (which keeps an unsnapped point just
    // outside a planar rim and leaves the shell open). Tied corrections prefer
    // the candidate with smaller trim violation so exact boundary snaps win.
    // Guarded by
    // `stage2g_2a_ram_and_transversal::cross_holes_4_then_boolean_bounded_and_closed`
    // and `stage2c_direct_edit_draft::edit_push_pull_and_move_bore_through_rim`.
    let mut consider = |candidate: Point3| {
        let violation0 = trim_violation(surface0, trim0, candidate);
        let violation1 = trim_violation(surface1, trim1, candidate);
        if !violation0.is_finite() || !violation1.is_finite() {
            return;
        }
        let world0 = if violation0 > 0.0 {
            trim_boundary_world_violation(surface0, trim0, candidate)
        } else {
            0.0
        };
        let world1 = if violation1 > 0.0 {
            trim_boundary_world_violation(surface1, trim1, candidate)
        } else {
            0.0
        };
        let distance = candidate.distance(point);
        // INVARIANT (WHY): Weight out-of-trim world violation by
        // `ENDPOINT_OUT_OF_TRIM_WEIGHT = 2.0` so, by the triangle inequality,
        // snapping `w` units outside one face onto a nearby offset seam (e.g.
        // `1e-5` Z-offset in `acid-4`) can never beat the exact in-trim
        // boundary crossing while distant interior seams still lose. Guarded
        // by `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
        let key = EndpointCandidateRank {
            excess: (violation0 - 1.0).max(0.0) + (violation1 - 1.0).max(0.0),
            correction: distance + ENDPOINT_OUT_OF_TRIM_WEIGHT * (world0 + world1),
            violation_sum: violation0 + violation1,
            distance,
        };
        if best.is_none_or(|(known, _)| key.is_better_than(&known)) {
            best = Some((key, candidate));
        }
    };
    let candidate0 = refine_on_face_boundary(point, face0, trim0, surface1, trim1.fast.as_ref());
    let candidate1 = refine_on_face_boundary(point, face1, trim1, surface0, trim0.fast.as_ref());
    if let Some(candidate) = candidate0
        && point_on_surface(surface1, trim1, candidate)
    {
        consider(candidate);
    }
    if let Some(candidate) = candidate1
        && point_on_surface(surface0, trim0, candidate)
    {
        consider(candidate);
    }
    if best.is_none() {
        // Preserve the legacy boundary refinement when neither candidate
        // passes the strict other-surface check; coarse curved overlaps rely
        // on the best boundary snap even when its residual is above the
        // point-on-surface tolerance.
        return match (candidate0, candidate1) {
            (Some(a), Some(b)) => {
                if a.distance(point) <= b.distance(point) {
                    a
                } else {
                    b
                }
            }
            (Some(candidate), None) | (None, Some(candidate)) => candidate,
            (None, None) => point,
        };
    }
    if let Some((rank, candidate)) = best
        && rank.excess > 0.0
    {
        // Fallback for a boundary-touching curve clipped inside the tolerance
        // band: snap in the carrier's own parameter space to the trim edge and
        // keep the candidate only when it still lies on the other surface.
        let mut best_snap: Option<((f64, f64, f64), Point3)> = None;
        let mut consider_snap = |candidate: Point3| {
            let violation0 = trim_violation(surface0, trim0, candidate);
            let violation1 = trim_violation(surface1, trim1, candidate);
            if !violation0.is_finite() || !violation1.is_finite() {
                return;
            }
            let snap_excess = (violation0 - 1.0).max(0.0) + (violation1 - 1.0).max(0.0);
            let key = (
                snap_excess,
                candidate.distance(point),
                violation0 + violation1,
            );
            if best_snap.is_none_or(|(known, _)| {
                key.0 < known.0
                    || (key.0 == known.0
                        && (key.1 < known.1 || (key.1 == known.1 && key.2 < known.2)))
            }) {
                best_snap = Some((key, candidate));
            }
        };
        if let Some(snapped) = snap_endpoint_to_trim_boundary(point, surface0, trim0)
            && point_on_surface(surface1, trim1, snapped)
        {
            consider_snap(snapped);
        }
        if let Some(snapped) = snap_endpoint_to_trim_boundary(point, surface1, trim1)
            && point_on_surface(surface0, trim0, snapped)
        {
            consider_snap(snapped);
        }
        if let Some(((_, _, snap_violation), snapped)) = best_snap
            && snap_violation < rank.violation_sum
        {
            return snapped;
        }
        return candidate;
    }
    best.map_or(point, |(_, candidate)| candidate)
}

/// Evaluates the orientation sign used by the loop status classifier directly
/// from the curve midpoint and the face trim parameter maps.
pub(super) fn curve_normal_side<S>(
    point: Point3,
    derivative: Vector3,
    trim0: Option<&FaceTrim>,
    surface0: &S,
    trim1: Option<&FaceTrim>,
    surface1: &S,
) -> Option<bool>
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let trim0 = trim0?;
    let trim1 = trim1?;
    let parameter0 = point_parameter_fast(
        surface0,
        trim0.fast.as_ref(),
        point,
        None,
        TOLERANCE * 100.0,
    )?;
    let parameter1 = point_parameter_fast(
        surface1,
        trim1.fast.as_ref(),
        point,
        None,
        TOLERANCE * 100.0,
    )?;
    let normal0 = surface0.normal(parameter0.x, parameter0.y);
    let normal1 = surface1.normal(parameter1.x, parameter1.y);
    Some(normal0.cross(derivative).dot(normal1) > 0.0)
}

const MAX_INTERPOLATION_SAMPLES: usize = 128;

/// Selects at most `max_points` samples spaced in chord length, keeping both
/// endpoints. Cubic interpolation stays fourth-order accurate in the sample
/// spacing, and bounding the count keeps the interpolation solve cheap when a
/// trace returns hundreds of closely spaced nodes.
fn decimate_by_chord_length(points: &[Point3], max_points: usize) -> Vec<Point3> {
    if points.len() <= max_points || max_points < 2 {
        return points.to_vec();
    }
    let mut cumulative = Vec::with_capacity(points.len());
    let mut total = 0.0;
    cumulative.push(0.0);
    for window in points.windows(2) {
        total += window[0].distance(window[1]);
        cumulative.push(total);
    }
    if !(total.is_finite() && total > 0.0) {
        return points.to_vec();
    }
    let step = total / (max_points - 1) as f64;
    let mut selected = Vec::with_capacity(max_points);
    selected.push(points[0]);
    let mut next_target = step;
    for (index, &point) in points.iter().enumerate().take(points.len() - 1).skip(1) {
        if cumulative[index] >= next_target && selected.len() < max_points - 1 {
            selected.push(point);
            while next_target <= cumulative[index] {
                next_target += step;
            }
        }
    }
    selected.push(*points.last().expect("points has at least two entries"));
    selected
}

/// Chord-length parameters of a sampled curve, normalized to `[0, 1]`.
///
/// A cubic B-spline interpolant of a smooth sampled curve converges at fourth
/// order in the sample spacing, while a linear B-spline through the same
/// samples keeps the polyline's chord error. Chord length tracks Euclidean
/// arc length on the physical curve rather than the sampler's internal
/// parameter, so the interpolant stays well-conditioned across variable speed.
fn chord_length_parameters(points: &[Point3]) -> Option<Vec<f64>> {
    let mut parameters = Vec::with_capacity(points.len());
    let mut total = 0.0;
    parameters.push(0.0);
    for window in points.windows(2) {
        let step = window[0].distance(window[1]);
        if !step.is_finite() {
            return None;
        }
        total += step;
        parameters.push(total);
    }
    if !(total.is_finite() && total > 0.0) {
        return None;
    }
    parameters.iter_mut().for_each(|t| *t /= total);
    Some(parameters)
}

/// Clamped interpolation knot vector for `parameters` and `degree`.
fn interpolation_knot_vector(parameters: &[f64], degree: usize) -> Option<KnotVector> {
    let n = parameters.len();
    if degree == 0 || n <= degree {
        return None;
    }
    let mut knots = Vec::with_capacity(n + degree + 1);
    knots.extend(std::iter::repeat_n(parameters[0], degree + 1));
    for index in 1..n - degree {
        let average = parameters[index..index + degree].iter().sum::<f64>() / degree as f64;
        knots.push(average);
    }
    knots.extend(std::iter::repeat_n(*parameters.last()?, degree + 1));
    if knots.windows(2).any(|pair| pair[0] > pair[1]) {
        return None;
    }
    Some(KnotVector::from(knots))
}

/// Interpolates `points` with a clamped rational-free B-spline of up to cubic
/// degree in the supplied chord-length parameters.
fn interpolating_bspline(
    points: &[Point3],
    parameters: &[f64],
    knot_vec: &KnotVector,
    degree: usize,
) -> Option<BsplineCurve<Point3>> {
    if points.len() != parameters.len() || points.len() <= degree {
        return None;
    }
    let mut samples: Vec<(f64, Point3)> = parameters
        .iter()
        .copied()
        .zip(points.iter().copied())
        .collect();
    let curve = BsplineCurve::try_interpolate(knot_vec.clone(), &mut samples).ok()?;
    if curve
        .control_points()
        .iter()
        .any(|point| !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite())
    {
        return None;
    }
    Some(curve)
}

/// Inserts projected surface-intersection midpoints into a coarse curved
/// polyline (`4 <= len < 64`) so the cubic B-spline interpolant stays well
/// within `TOLERANCE` of both carrier surfaces.
fn densify_coarse_intersection_points<S>(
    surface0: &S,
    surface1: &S,
    mut points: Vec<Point3>,
) -> Vec<Point3>
where
    S: ParametricSurface3D<Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let project_mid = |mut p: Point3, max_shift: f64| -> Option<Point3> {
        let start = p;
        let mut h0 = None;
        let mut h1 = None;
        for _ in 0..6 {
            let (u0, v0) = surface0.search_nearest_parameter(p, h0, 20)?;
            let (u1, v1) = surface1.search_nearest_parameter(p, h1, 20)?;
            h0 = Some((u0, v0));
            h1 = Some((u1, v1));
            let q0 = surface0.evaluate(u0, v0);
            let q1 = surface1.evaluate(u1, v1);
            if q0.distance(p) <= TOLERANCE * 0.1 && q1.distance(p) <= TOLERANCE * 0.1 {
                return (p.distance(start) <= max_shift).then_some(p);
            }
            let n0_raw = surface0.normal(u0, v0);
            let n1_raw = surface1.normal(u1, v1);
            let len0 = n0_raw.magnitude();
            let len1 = n1_raw.magnitude();
            if len0 <= 1.0e-12 || len1 <= 1.0e-12 {
                return None;
            }
            let n0 = n0_raw / len0;
            let n1 = n1_raw / len1;
            let c = n0.dot(n1);
            let det = 1.0 - c * c;
            if det <= 1.0e-6 {
                return None;
            }
            let r0 = (q0 - p).dot(n0);
            let r1 = (q1 - p).dot(n1);
            let alpha = (r0 - c * r1) / det;
            let beta = (r1 - c * r0) / det;
            let step = n0 * alpha + n1 * beta;
            if !step.x.is_finite() || !step.y.is_finite() || !step.z.is_finite() {
                return None;
            }
            p += step;
            if step.magnitude() <= 1.0e-11 {
                break;
            }
        }
        let (u0, v0) = surface0.search_nearest_parameter(p, h0, 20)?;
        let (u1, v1) = surface1.search_nearest_parameter(p, h1, 20)?;
        (p.distance(start) <= max_shift
            && surface0.evaluate(u0, v0).distance(p) <= TOLERANCE
            && surface1.evaluate(u1, v1).distance(p) <= TOLERANCE)
            .then_some(p)
    };
    for _ in 0..2 {
        if points.len() < 4 || points.len() >= 64 {
            break;
        }
        let mut refined = Vec::with_capacity(points.len() * 2);
        let mut inserted = false;
        for pair in points.windows(2) {
            refined.push(pair[0]);
            let chord = pair[0].distance(pair[1]);
            if chord > TOLERANCE * 100.0
                && let Some(mid) = project_mid(pair[0].midpoint(pair[1]), chord * 0.25)
                && mid.distance(pair[0].midpoint(pair[1])) > TOLERANCE * 0.5
            {
                refined.push(mid);
                inserted = true;
            }
        }
        if let Some(&last) = points.last() {
            refined.push(last);
        }
        points = refined;
        if !inserted {
            break;
        }
    }
    points
}

/// Converts a classic intersection-curve seed into the pipeline curve carrier,
/// preserving exact face-local parameter trims when available.
pub(super) fn curve_from_intersection<C, S>(
    intersection_curve: IntersectionCurve<Polyline, S, S>,
) -> Option<C>
where
    C: From<
        SurfaceCurve<
            BsplineCurve<Point3>,
            S,
            S,
            ParameterCurve<BoundaryCurve2D, S>,
            ParameterCurve<BoundaryCurve2D, S>,
        >,
    >,
    S: Clone
        + ParametricSurface3D<Point = Point3>
        + TryIntoAnalyticSurfaceKind
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let (surface0, surface1, leader) = intersection_curve.destruct();
    let mut points = leader.0;
    points.dedup_by(|lhs, rhs| (*lhs).near(&*rhs));
    if points.len() < 2 {
        return None;
    }
    let fit_smooth = |pts: &[Point3]| {
        let parameters = chord_length_parameters(pts)?;
        let degree = pts.len().saturating_sub(1).min(3);
        let knots = interpolation_knot_vector(&parameters, degree)?;
        let curve = interpolating_bspline(pts, &parameters, &knots, degree)?;
        Some((parameters, knots, curve))
    };
    let fits_both_surfaces = |params: &[f64], curve: &BsplineCurve<Point3>| -> bool {
        let on_surface = |surface: &S, p: Point3| {
            surface
                .search_nearest_parameter(p, None, 20)
                .is_some_and(|(u, v)| surface.evaluate(u, v).distance(p) <= TOLERANCE)
        };
        params.windows(2).all(|w| {
            let p = curve.subs(0.5 * (w[0] + w[1]));
            on_surface(&surface0, p) && on_surface(&surface1, p)
        })
    };
    let mut points = decimate_by_chord_length(&points, MAX_INTERPOLATION_SAMPLES);
    // INVARIANT (WHY): Fit the original SSI polyline first and only densify
    // coarse polylines when the fitted B-spline actually bows off either
    // carrier surface beyond `TOLERANCE`. Unconditional densification perturbs
    // already-consistent NURBS intersection curves and shifts downstream mesh
    // volume, while skipping densification leaves coarse oblique curves
    // inconsistent. Guarded by
    // `meshing_optimization_regression::five_representative_solids_keep_meshing_invariants`
    // and `stage2f_1b_boolean_seam::root_a_acid4_four_oblique_cross_holes`.
    let mut smooth = fit_smooth(&points);
    if points.len() >= 4
        && points.len() < 64
        && smooth
            .as_ref()
            .is_some_and(|(params, _, curve)| !fits_both_surfaces(params, curve))
    {
        let densified = densify_coarse_intersection_points(&surface0, &surface1, points.clone());
        if densified.len() > points.len() {
            points = decimate_by_chord_length(&densified, MAX_INTERPOLATION_SAMPLES);
            smooth = fit_smooth(&points);
        }
    }
    let degree = points.len().saturating_sub(1).min(3);
    let closed_loop = points
        .first()
        .zip(points.last())
        .is_some_and(|(first, last)| first.distance(*last) <= TOLERANCE);
    let simplify_uv = |points: Vec<Point2>| -> Vec<Point2> {
        if points.len() <= 2 || closed_loop {
            return points;
        }
        let first = points[0];
        let last = points[points.len() - 1];
        let chord = last - first;
        let length = chord.magnitude();
        if length <= 1.0e-12 {
            return points;
        }
        let tolerance = 1.0e-8 * (1.0 + length);
        let collinear = points.iter().all(|point| {
            ((*point - first).x * chord.y - (*point - first).y * chord.x).abs() / length
                <= tolerance
        });
        if collinear { vec![first, last] } else { points }
    };
    let uv0 = polyline_parameters(&surface0, &points).map(simplify_uv);
    let uv1 = polyline_parameters(&surface1, &points).map(simplify_uv);
    // The traced points lie on both carrier surfaces; interpolating them with
    // a smooth cubic spline keeps the trace's surface accuracy instead of the
    // polyline's chord error.
    let bspline = match &smooth {
        Some((_, _, curve)) => curve.clone(),
        None => {
            let denominator = (points.len() - 1) as f64;
            let knot_vec = KnotVector::from(
                std::iter::once(0.0)
                    .chain((0..points.len()).map(|index| index as f64 / denominator))
                    .chain(std::iter::once(1.0))
                    .collect::<Vec<_>>(),
            );
            BsplineCurve::new(knot_vec, points)
        }
    };
    let smooth_parameters = smooth.as_ref().map(|(parameters, _, _)| parameters);
    let smooth_knots = smooth.as_ref().map(|(_, knots, _)| knots);
    let make_boundary = |surface: &S, uv: Vec<Point2>| {
        if uv.len() < 2 {
            return None;
        }
        if uv.len() == 2 {
            return Some(ParameterCurve::new(
                BoundaryCurve2D::Line(Line(uv[0], uv[1])),
                surface.clone(),
            ));
        }
        if let (Some(parameters), Some(knots)) = (smooth_parameters, smooth_knots)
            && uv.len() == parameters.len()
            && uv.len() > degree
        {
            let mut samples: Vec<(f64, Point2)> =
                parameters.iter().copied().zip(uv.iter().copied()).collect();
            if let Ok(curve) = BsplineCurve::try_interpolate(knots.clone(), &mut samples) {
                return Some(ParameterCurve::new(
                    BoundaryCurve2D::BsplineCurve(curve),
                    surface.clone(),
                ));
            }
        }
        let denominator = (uv.len() - 1) as f64;
        let knots = KnotVector::from(
            std::iter::once(0.0)
                .chain((0..uv.len()).map(|index| index as f64 / denominator))
                .chain(std::iter::once(1.0))
                .collect::<Vec<_>>(),
        );
        Some(ParameterCurve::new(
            BoundaryCurve2D::BsplineCurve(BsplineCurve::new(knots, uv)),
            surface.clone(),
        ))
    };
    let boundary0 = uv0.and_then(|uv| make_boundary(&surface0, uv));
    let boundary1 = uv1.and_then(|uv| make_boundary(&surface1, uv));
    Some(SurfaceCurve::with_boundaries(surface0, surface1, bspline, boundary0, boundary1).into())
}

/// Result of clipping an analytic or NURBS intersection against two faces.
pub(super) struct ClippedSsiResult<S> {
    pub(super) curves: Vec<ClippedCurve<S>>,
    pub(super) singular_points: Vec<Point3>,
}

fn split_branch_at_singular_points(
    branch: IntersectionBranch,
    singular_points: &[Point3],
    tol: f64,
) -> Vec<IntersectionBranch> {
    if singular_points.is_empty() || branch.points.len() < 3 {
        return vec![branch];
    }
    let pts = &branch.points;
    let n = pts.len();
    let mut hits: Vec<(usize, Point3)> = Vec::new();
    for (i, &p) in pts.iter().enumerate() {
        let mut best: Option<(f64, Point3)> = None;
        for &sp in singular_points {
            let d = p.distance(sp);
            if d <= tol && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, sp));
            }
        }
        let Some((d, sp)) = best else {
            continue;
        };
        let prev_d = if i > 0 {
            pts[i - 1].distance(sp)
        } else if branch.closed {
            pts[n - 1].distance(sp)
        } else {
            f64::INFINITY
        };
        let next_d = if i + 1 < n {
            pts[i + 1].distance(sp)
        } else if branch.closed {
            pts[0].distance(sp)
        } else {
            f64::INFINITY
        };
        if d <= prev_d
            && d <= next_d
            && hits
                .last()
                .is_none_or(|&(li, lsp)| lsp.distance(sp) > tol || i.saturating_sub(li) > 4)
        {
            hits.push((i, sp));
        }
    }
    if hits.is_empty() {
        return vec![branch];
    }
    if branch.closed {
        if hits.len() == 1 {
            let (idx, sp) = hits[0];
            let mut ring = Vec::with_capacity(n + 1);
            ring.push(sp);
            for step in 1..n {
                ring.push(pts[(idx + step) % n]);
            }
            ring.push(sp);
            // Split single-node loop at midpoint so Edge endpoints are distinct.
            let mid = ring.len() / 2;
            return vec![
                IntersectionBranch {
                    points: ring[..=mid].to_vec(),
                    closed: false,
                },
                IntersectionBranch {
                    points: ring[mid..].to_vec(),
                    closed: false,
                },
            ];
        }
        let mut out = Vec::with_capacity(hits.len());
        for w in 0..hits.len() {
            let (i0, sp0) = hits[w];
            let (i1, sp1) = hits[(w + 1) % hits.len()];
            let mut seg = Vec::new();
            seg.push(sp0);
            let mut k = (i0 + 1) % n;
            while k != i1 {
                seg.push(pts[k]);
                k = (k + 1) % n;
            }
            seg.push(sp1);
            if seg.len() >= 2 {
                out.push(IntersectionBranch {
                    points: seg,
                    closed: false,
                });
            }
        }
        return out;
    }
    let mut out = Vec::new();
    let mut start = 0_usize;
    let mut start_sp: Option<Point3> = None;
    for (idx, sp) in hits {
        if idx > start {
            let mut seg = Vec::new();
            if let Some(s) = start_sp {
                seg.push(s);
                seg.extend_from_slice(&pts[start + 1..idx]);
            } else {
                seg.extend_from_slice(&pts[start..idx]);
            }
            seg.push(sp);
            if seg.len() >= 2 {
                out.push(IntersectionBranch {
                    points: seg,
                    closed: false,
                });
            }
        }
        start = idx;
        start_sp = Some(sp);
    }
    if start + 1 < n {
        let mut seg = Vec::new();
        if let Some(s) = start_sp {
            seg.push(s);
            seg.extend_from_slice(&pts[start + 1..]);
        } else {
            seg.extend_from_slice(&pts[start..]);
        }
        if seg.len() >= 2 {
            out.push(IntersectionBranch {
                points: seg,
                closed: false,
            });
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn clipped_branches_to_curves<C, S>(
    face0: &Face<Point3, C, S>,
    face1: &Face<Point3, C, S>,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    surface0: &S,
    surface1: &S,
    branches: Vec<IntersectionBranch>,
    branch_uvs: Option<&[(Vec<Point2>, Vec<Point2>)]>,
    singular_points: &[Point3],
    open_surface_tol: f64,
) -> Option<Vec<ClippedCurve<S>>>
where
    C: Clone
        + BoundedCurve<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>
        + SearchNearestParameter<CurveParameter, Point = Point3>,
    S: Clone
        + ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let scale = trim0
        .bounds
        .diameter()
        .max(trim1.bounds.diameter())
        .max(1.0);
    let sp_tol = 1.0e-3 * scale;
    let sp_exact_tol = 1.0e-5 * scale;
    let near_singular = |p: Point3| {
        singular_points
            .iter()
            .copied()
            .find(|&sp| sp.distance(p) <= sp_exact_tol)
    };
    let vertex_snap_tolerance = 2.0
        * BOUNDARY_CHORD_TOLERANCE
        * trim0
            .bounds
            .diameter()
            .max(trim1.bounds.diameter())
            .max(1.0e-6);
    let on_other_surface = |surface: &S, trim: &FaceTrim, vertex: Point3| -> bool {
        let Some(parameter) =
            point_parameter_fast(surface, trim.fast.as_ref(), vertex, None, TOLERANCE * 10.0)
        else {
            return false;
        };
        surface.evaluate(parameter.x, parameter.y).distance(vertex) <= TOLERANCE * 4.0
            && trim_violation(surface, trim, vertex) <= 4.0
            && trim_boundary_world_violation(surface, trim, vertex)
                <= TOLERANCE * VERTEX_WORLD_VIOLATION_FACTOR
    };
    let mut snap_vertices: Vec<Point3> = Vec::new();
    let face0_vertices: Vec<Point3> = face0.vertex_iter().map(|vertex| vertex.point()).collect();
    let face1_vertices: Vec<Point3> = face1.vertex_iter().map(|vertex| vertex.point()).collect();
    let mut all_face_vertices: Vec<Point3> =
        Vec::with_capacity(face0_vertices.len() + face1_vertices.len());
    all_face_vertices.extend_from_slice(&face0_vertices);
    all_face_vertices.extend_from_slice(&face1_vertices);
    for vertex in face0_vertices
        .into_iter()
        .filter(|vertex| on_other_surface(surface1, trim1, *vertex))
        .chain(
            face1_vertices
                .into_iter()
                .filter(|vertex| on_other_surface(surface0, trim0, *vertex)),
        )
    {
        if !snap_vertices.iter().any(|q| q.distance(vertex) == 0.0) {
            snap_vertices.push(vertex);
        }
    }
    let snap_to_vertex = |point: Point3| -> Option<Point3> {
        snap_vertices
            .iter()
            .copied()
            .filter(|vertex| vertex.distance(point) <= vertex_snap_tolerance)
            .min_by(|a, b| a.distance(point).total_cmp(&b.distance(point)))
    };
    let mut curves = Vec::new();
    for (raw_idx, raw_branch) in branches.into_iter().enumerate() {
        let raw_uv = branch_uvs
            .and_then(|list| list.get(raw_idx))
            .map(|(u0, u1)| (u0.as_slice(), u1.as_slice()));
        let split = split_branch_at_singular_points(raw_branch, singular_points, sp_tol);
        let use_uv = (split.len() == 1).then_some(raw_uv).flatten();
        for branch in split {
            for mut run in clip_branch(
                &branch,
                use_uv,
                trim0,
                trim1,
                surface0,
                surface1,
                open_surface_tol,
                &all_face_vertices,
            ) {
                if run.len() < 2 {
                    continue;
                }
                let run_length: f64 = run.windows(2).map(|pair| pair[0].distance(pair[1])).sum();
                if run_length <= TOLERANCE * SHORT_BRIDGE_MIN_LENGTH_FACTOR {
                    continue;
                }
                let closed_run = run.len() > 2 && run[0].distance(*run.last().unwrap()) <= 1.0e-9;
                if closed_run {
                    if run[0].distance(*run.last().unwrap()) > 0.0 {
                        let first = run[0];
                        let last = run.len() - 1;
                        run[last] = first;
                    }
                } else {
                    if run[0].distance(*run.last().unwrap()) <= TOLERANCE {
                        continue;
                    }
                    let front = near_singular(run[0])
                        .or_else(|| snap_to_vertex(run[0]))
                        .unwrap_or_else(|| {
                            refine_endpoint(run[0], face0, surface0, trim0, face1, surface1, trim1)
                        });
                    let back = near_singular(*run.last().unwrap())
                        .or_else(|| snap_to_vertex(*run.last().unwrap()))
                        .unwrap_or_else(|| {
                            refine_endpoint(
                                *run.last().unwrap(),
                                face0,
                                surface0,
                                trim0,
                                face1,
                                surface1,
                                trim1,
                            )
                        });
                    if front.distance(back) <= TOLERANCE {
                        continue;
                    }
                    run[0] = front;
                    let last = run.len() - 1;
                    run[last] = back;
                }
                let within_strict_trim = |point: Point3| {
                    trim_violation(surface0, trim0, point) <= 1.0e-6
                        && trim_violation(surface1, trim1, point) <= 1.0e-6
                };
                if run.len() > 2 {
                    let interior = &run[1..run.len() - 1];
                    let mut lead = 0usize;
                    while lead < interior.len() && !within_strict_trim(interior[lead]) {
                        lead += 1;
                    }
                    let mut trail = interior.len();
                    while trail > lead && !within_strict_trim(interior[trail - 1]) {
                        trail -= 1;
                    }
                    if lead > 0 || trail < interior.len() {
                        let mut cleaned =
                            Vec::with_capacity(run.len() - (interior.len() - (trail - lead)));
                        cleaned.push(run[0]);
                        cleaned.extend_from_slice(&interior[lead..trail]);
                        cleaned.push(*run.last().unwrap());
                        run = cleaned;
                    }
                }
                if !closed_run {
                    // INVARIANT (WHY): When two face trims are disjoint across
                    // a `1e-5` offset smaller than `trim.param_tol`, coarse
                    // clipping can emit a phantom run whose endpoints snap to
                    // opposite seams while its midpoint lies outside at least
                    // one face. Reject short runs whose projected midpoint
                    // violates either face trim in world space, while keeping
                    // genuine micro-bridge runs whose midpoint lies inside
                    // both faces. Guarded by
                    // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
                    let mid_probe = if run.len() > 2 {
                        run[run.len() / 2]
                    } else {
                        let raw_mid = run[0].midpoint(run[1]);
                        let mut hint0 = None;
                        let mut hint1 = None;
                        project_to_surface_intersection(
                            raw_mid,
                            trim0,
                            trim1,
                            surface0,
                            surface1,
                            &mut hint0,
                            &mut hint1,
                            TOLERANCE * 10.0,
                        )
                    };
                    let max_mid_world_violation =
                        trim_boundary_world_violation(surface0, trim0, mid_probe)
                            .max(trim_boundary_world_violation(surface1, trim1, mid_probe));
                    let final_length: f64 =
                        run.windows(2).map(|pair| pair[0].distance(pair[1])).sum();
                    let short_violation = max_mid_world_violation
                        > TOLERANCE * MIDPOINT_WORLD_VIOLATION_FACTOR
                        && (final_length <= TOLERANCE * SHORT_BRIDGE_AUDIT_LENGTH_FACTOR
                            || run.len() == 2);
                    let exterior_grazing_violation = max_mid_world_violation
                        > TOLERANCE * GENERAL_MIDPOINT_WORLD_VIOLATION_FACTOR;
                    if short_violation || exterior_grazing_violation {
                        continue;
                    }
                }
                // INVARIANT (WHY): Test candidate intersection runs directly
                // against actual face edges instead of coarse trim polygons,
                // seeding `search_nearest_parameter` with a coarse uniform
                // bracket when unseeded search fails on long meridian edges
                // (`acid-8`), so curved seam/boundary contacts are never
                // misclassified as interior cuts. Guarded by
                // `stage2f_1b_boolean_seam::root_a_acid1_acid11_revolve_ring_seam_notch`
                // and `stage3a_boolean_deep_cuts::radial_hole_drum_then_secondary_cut`.
                let exact_tol = TOLERANCE * 2.0;
                let on_face_edges =
                    |face: &Face<Point3, C, S>, trim: &FaceTrim, point: Point3, tol: f64| -> bool {
                        face.edge_iter().enumerate().any(|(edge_index, edge)| {
                            if let Some((min, max)) = trim.edge_bounds.get(edge_index)
                                && (point.x < min.x - tol
                                    || point.x > max.x + tol
                                    || point.y < min.y - tol
                                    || point.y > max.y + tol
                                    || point.z < min.z - tol
                                    || point.z > max.z + tol)
                            {
                                return false;
                            }
                            edge.with_curve(|curve| {
                                if curve
                                    .search_nearest_parameter(point, None, 32)
                                    .is_some_and(|t| curve.evaluate(t).distance(point) <= tol)
                                {
                                    return true;
                                }
                                let (t0, t1) = curve.range_tuple();
                                let mut prev_pt = curve.evaluate(t0);
                                let mut prev_t = t0;
                                let mut best = (prev_pt.distance(point), t0);
                                for step in 1..=EDGE_NEAREST_COARSE_SAMPLES {
                                    let t = t0
                                        + (t1 - t0) * step as f64
                                            / EDGE_NEAREST_COARSE_SAMPLES as f64;
                                    let pt = curve.evaluate(t);
                                    let seg = pt - prev_pt;
                                    let len2 = seg.magnitude2();
                                    let ratio = if len2 > 0.0 {
                                        ((point - prev_pt).dot(seg) / len2).clamp(0.0, 1.0)
                                    } else {
                                        0.0
                                    };
                                    let t_proj = prev_t + (t - prev_t) * ratio;
                                    let dist = (prev_pt + seg * ratio).distance(point);
                                    if dist < best.0 {
                                        best = (dist, t_proj);
                                    }
                                    prev_pt = pt;
                                    prev_t = t;
                                }
                                if curve.evaluate(best.1).distance(point) <= tol {
                                    return true;
                                }
                                curve
                                    .search_nearest_parameter(point, Some(best.1), 32)
                                    .is_some_and(|t| curve.evaluate(t).distance(point) <= tol)
                            })
                        })
                    };
                let all_on_boundary = |face: &Face<Point3, C, S>, trim: &FaceTrim| {
                    if trim.full {
                        return false;
                    }
                    if !run
                        .iter()
                        .all(|&point| on_face_edges(face, trim, point, exact_tol))
                    {
                        return false;
                    }
                    let curved = run.len() > 2;
                    run.windows(2).all(|pair| {
                        let mid = pair[0].midpoint(pair[1]);
                        let mid_tol = if curved {
                            exact_tol.max(0.02 * pair[0].distance(pair[1]))
                        } else {
                            exact_tol
                        };
                        on_face_edges(face, trim, mid, mid_tol)
                    })
                };
                let on_b0 = all_on_boundary(face0, trim0);
                let on_b1 = all_on_boundary(face1, trim1);
                if on_b0 && on_b1 {
                    continue;
                }
                // INVARIANT (WHY): An open run lying entirely on one face's
                // boundary (`on_b0 ^ on_b1`) is a genuine 1D edge-in-face cut
                // only if both endpoints terminate at a vertex of that boundary
                // face, on the opposing face's boundary, or at a transversal
                // crossing of a boundary edge with the opposing surface (such
                // as the `2e-5` quadruple-bore bridge in `acid-4`); an endpoint
                // strictly inside both the boundary edge and the opposing face
                // where the edge is tangent to the opposing surface proves the
                // curve only grazed the edge from the face's exterior (0D
                // contact, e.g. `acid-8` radial hole tangent to a meridian
                // seam) and must be discarded. Guarded by
                // `stage3a_boolean_deep_cuts::radial_hole_drum_then_secondary_cut`
                // and `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
                if !closed_run && (on_b0 != on_b1) {
                    let (b_face, b_trim, o_face, o_trim, o_surface) = if on_b0 {
                        (face0, trim0, face1, trim1, surface1)
                    } else {
                        (face1, trim1, face0, trim0, surface0)
                    };
                    let is_transverse_edge_crossing = |pt: Point3| -> bool {
                        let Some(o_param) = point_parameter_fast(
                            o_surface,
                            o_trim.fast.as_ref(),
                            pt,
                            None,
                            TOLERANCE * 10.0,
                        ) else {
                            return false;
                        };
                        let o_normal = o_surface.normal(o_param.x, o_param.y);
                        let o_norm_len = o_normal.magnitude();
                        if !o_norm_len.is_finite() || o_norm_len <= 1.0e-12 {
                            return false;
                        }
                        let o_normal_unit = o_normal / o_norm_len;
                        b_face.edge_iter().enumerate().any(|(edge_index, edge)| {
                            if let Some((min, max)) = b_trim.edge_bounds.get(edge_index)
                                && (pt.x < min.x - exact_tol
                                    || pt.x > max.x + exact_tol
                                    || pt.y < min.y - exact_tol
                                    || pt.y > max.y + exact_tol
                                    || pt.z < min.z - exact_tol
                                    || pt.z > max.z + exact_tol)
                            {
                                return false;
                            }
                            edge.with_curve(|curve| {
                                let (t0, t1) = curve.range_tuple();
                                let hit_t = curve
                                    .search_nearest_parameter(pt, None, 32)
                                    .filter(|&t| curve.evaluate(t).distance(pt) <= exact_tol)
                                    .or_else(|| {
                                        let mut prev_pt = curve.evaluate(t0);
                                        let mut prev_t = t0;
                                        let mut best = (prev_pt.distance(pt), t0);
                                        for step in 1..=EDGE_NEAREST_COARSE_SAMPLES {
                                            let t = t0
                                                + (t1 - t0) * step as f64
                                                    / EDGE_NEAREST_COARSE_SAMPLES as f64;
                                            let cur = curve.evaluate(t);
                                            let seg = cur - prev_pt;
                                            let len2 = seg.magnitude2();
                                            let ratio = if len2 > 0.0 {
                                                ((pt - prev_pt).dot(seg) / len2).clamp(0.0, 1.0)
                                            } else {
                                                0.0
                                            };
                                            let t_proj = prev_t + (t - prev_t) * ratio;
                                            let dist = (prev_pt + seg * ratio).distance(pt);
                                            if dist < best.0 {
                                                best = (dist, t_proj);
                                            }
                                            prev_pt = cur;
                                            prev_t = t;
                                        }
                                        curve
                                            .search_nearest_parameter(pt, Some(best.1), 32)
                                            .or(Some(best.1))
                                            .filter(|&t| {
                                                curve.evaluate(t).distance(pt) <= exact_tol
                                            })
                                    });
                                let Some(t) = hit_t else {
                                    return false;
                                };
                                let raw_tan = curve.derivative(t);
                                let tan_len = raw_tan.magnitude();
                                if !tan_len.is_finite() || tan_len <= 1.0e-12 {
                                    return false;
                                }
                                (raw_tan / tan_len).dot(o_normal_unit).abs()
                                    > TRANSVERSE_BOUNDARY_CROSSING_SINE_FLOOR
                            })
                        })
                    };
                    let endpoint_valid = |pt: Point3| {
                        b_face
                            .vertex_iter()
                            .any(|vertex| vertex.point().distance(pt) <= exact_tol)
                            || (!o_trim.full && on_face_edges(o_face, o_trim, pt, exact_tol))
                            || is_transverse_edge_crossing(pt)
                    };
                    let first_ok = run.first().is_some_and(|&pt| endpoint_valid(pt));
                    let last_ok = run.last().is_some_and(|&pt| endpoint_valid(pt));
                    if !first_ok || !last_ok {
                        continue;
                    }
                }

                let polyline = PolylineCurve(run);
                let curve =
                    IntersectionCurve::new(surface0.clone(), surface1.clone(), polyline.clone());
                curves.push(ClippedCurve {
                    polyline,
                    curve,
                    on_face0_boundary: on_b0,
                    on_face1_boundary: on_b1,
                });
            }
        }
    }
    Some(curves)
}

fn cross2_parameter(a: Vector2, b: Vector2) -> f64 {
    a.x * b.y - a.y * b.x
}

fn point_on_trim_boundary(trim: &FaceTrim, point: Point2) -> bool {
    trim.loops.iter().any(|polygon| {
        let n = polygon.len();
        (0..n).any(|index| {
            let a = polygon[index];
            let b = polygon[(index + 1) % n];
            let along = b - a;
            let t = ((point - a).dot(along) / along.magnitude2().max(1.0e-300)).clamp(0.0, 1.0);
            within_parameter_tolerance(a + along * t - point, trim.param_tol)
        })
    })
}

fn point_in_trim_strict(trim: &FaceTrim, point: Point2) -> bool {
    if trim.full {
        return true;
    }
    if point_on_trim_boundary(trim, point) {
        return false;
    }
    let mut inside = false;
    for polygon in &trim.loops {
        let n = polygon.len();
        for index in 0..n {
            let a = polygon[index];
            let b = polygon[(index + 1) % n];
            if (a.y > point.y) != (b.y > point.y) {
                let x = a.x + (point.y - a.y) / (b.y - a.y) * (b.x - a.x);
                if x > point.x {
                    inside = !inside;
                }
            }
        }
    }
    if trim.complement { !inside } else { inside }
}

struct PlaneLineIntervals {
    closed: Vec<(f64, f64)>,
    strict: Vec<(f64, f64)>,
}

fn plane_line_intervals<S>(
    trim: &FaceTrim,
    surface: &S,
    origin: Point3,
    direction: Vector3,
) -> Option<PlaneLineIntervals>
where
    S: ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let uv0 = point_parameter_fast(surface, trim.fast.as_ref(), origin, None, TOLERANCE * 100.0)?;
    let uv1 = point_parameter_fast(
        surface,
        trim.fast.as_ref(),
        origin + direction,
        None,
        TOLERANCE * 100.0,
    )?;
    let delta = uv1 - uv0;
    let delta2 = delta.magnitude2();
    if !delta2.is_finite() || delta2 <= 1.0e-24 {
        return None;
    }
    let delta_len = delta.magnitude();
    let scale = (uv0.to_vec().magnitude() + uv1.to_vec().magnitude() + 1.0).max(1.0);
    let mut cuts: Vec<f64> = Vec::new();
    for polygon in &trim.loops {
        let n = polygon.len();
        for index in 0..n {
            let a = polygon[index];
            let b = polygon[(index + 1) % n];
            let along = b - a;
            let denom = cross2_parameter(delta, along);
            let w = a - uv0;
            if denom.abs() <= 1.0e-14 * delta_len * along.magnitude().max(1.0e-300) {
                let distance = cross2_parameter(w, delta).abs() / delta_len;
                if distance <= trim.param_tol.x.max(trim.param_tol.y) {
                    cuts.push(w.dot(delta) / delta2);
                    cuts.push((b - uv0).dot(delta) / delta2);
                }
                continue;
            }
            let t = cross2_parameter(w, along) / denom;
            let s = cross2_parameter(w, delta) / denom;
            if (-1.0e-10..=1.0 + 1.0e-10).contains(&s) {
                cuts.push(t);
            }
        }
    }
    if cuts.is_empty() {
        return Some(PlaneLineIntervals {
            closed: Vec::new(),
            strict: Vec::new(),
        });
    }
    cuts.sort_by(|lhs, rhs| lhs.total_cmp(rhs));
    let mut unique: Vec<f64> = Vec::new();
    for cut in cuts {
        if unique
            .last()
            .is_none_or(|previous| (cut - previous).abs() > 1.0e-12 * scale)
        {
            unique.push(cut);
        }
    }
    let mut closed = Vec::new();
    let mut strict = Vec::new();
    for window in unique.windows(2) {
        let (start, end) = (window[0], window[1]);
        if end <= start {
            continue;
        }
        let middle = 0.5 * (start + end);
        let point = uv0 + delta * middle;
        if point_on_trim_boundary(trim, point) {
            closed.push((start, end));
        } else if point_in_trim_strict(trim, point) {
            closed.push((start, end));
            strict.push((start, end));
        }
    }
    Some(PlaneLineIntervals { closed, strict })
}

#[allow(clippy::too_many_arguments)]
fn clipped_plane_plane_curves<C, S>(
    first: Plane,
    second: Plane,
    face0: &Face<Point3, C, S>,
    face1: &Face<Point3, C, S>,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    surface0: &S,
    surface1: &S,
) -> Option<Vec<ClippedCurve<S>>>
where
    C: Clone
        + BoundedCurve<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>
        + SearchNearestParameter<CurveParameter, Point = Point3>,
    S: Clone
        + ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let (normal0, normal1) = (first.normal().normalize(), second.normal().normalize());
    let cross = normal0.cross(normal1);
    let cross_len2 = cross.magnitude2();
    if cross_len2 <= 1.0e-20 {
        return Some(Vec::new());
    }
    let direction = cross / cross_len2.sqrt();
    let d0 = normal0.dot(first.origin().to_vec());
    let d1 = normal1.dot(second.origin().to_vec());
    // INVARIANT (WHY): The plane-plane intersection origin formula
    // `((n1 x cross) d0 + (cross x n0) d1) / |cross|^2` requires the
    // unnormalized cross product `cross = n0 x n1` so `n0 . origin == d0` and
    // `n1 . origin == d1` for non-orthogonal planes. Normalizing before
    // computing `origin` shifts the line off both planes by `d * (1 - sin(theta))`.
    // Guarded by
    // `stage2g_2a_ram_and_transversal::cross_holes_4_then_boolean_bounded_and_closed`.
    let origin =
        Point3::from_vec((normal1.cross(cross) * d0 + cross.cross(normal0) * d1) / cross_len2);
    let PlaneLineIntervals {
        closed: closed0,
        strict: strict0,
    } = plane_line_intervals(trim0, surface0, origin, direction)?;
    let PlaneLineIntervals {
        closed: closed1,
        strict: strict1,
    } = plane_line_intervals(trim1, surface1, origin, direction)?;
    let scale = trim0
        .bounds
        .diameter()
        .max(trim1.bounds.diameter())
        .max(1.0);
    let minimum_length = 1.0e-9 * scale;
    let mut raw_intervals: Vec<(f64, f64)> = Vec::new();
    for &(start0, end0) in &closed0 {
        for &(start1, end1) in &closed1 {
            let start = start0.max(start1);
            let end = end0.min(end1);
            if end - start <= minimum_length {
                continue;
            }
            for &(strict_start, strict_end) in strict0.iter().chain(strict1.iter()) {
                let valid_start = start.max(strict_start);
                let valid_end = end.min(strict_end);
                if valid_end - valid_start > minimum_length {
                    raw_intervals.push((valid_start, valid_end));
                }
            }
        }
    }
    raw_intervals.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (start, end) in raw_intervals {
        if let Some(last) = merged.last_mut()
            && start <= last.1 + minimum_length
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    let mut curves = Vec::new();
    for (start, end) in merged {
        if end - start <= minimum_length {
            continue;
        }
        let raw_start = origin + direction * start;
        let raw_end = origin + direction * end;
        let snapped_start =
            refine_endpoint(raw_start, face0, surface0, trim0, face1, surface1, trim1);
        let snapped_end = refine_endpoint(raw_end, face0, surface0, trim0, face1, surface1, trim1);
        if snapped_start.distance(snapped_end) <= minimum_length {
            continue;
        }
        let points: Vec<Point3> = (0..=8)
            .map(|index| {
                let u = index as f64 / 8.0;
                snapped_start + (snapped_end - snapped_start) * u
            })
            .collect();
        let polyline = PolylineCurve(points);
        let curve = IntersectionCurve::new(surface0.clone(), surface1.clone(), polyline.clone());
        curves.push(ClippedCurve {
            polyline,
            curve,
            on_face0_boundary: false,
            on_face1_boundary: false,
        });
    }
    Some(curves)
}

/// Resamples a grazing `Cylinder x Plane` ellipse densely inside the overlap
/// bounding box when the uniform 256-point closed ellipse step is too coarse
/// to resolve short arcs on a trimmed face.
// INVARIANT (WHY): Uniform sampling of a tall grazing ellipse can skip short
// intersection arcs across a trimmed face and drop closing wires. Guarded by
// `stage2f_1b_boolean_seam::root_a_acid4_four_oblique_cross_holes`.
fn refine_grazing_cylinder_plane_branches(
    canonical0: CanonicalSurface,
    canonical1: CanonicalSurface,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    branches: Vec<IntersectionBranch>,
) -> Vec<IntersectionBranch> {
    let (cyl, plane) = match (canonical0, canonical1) {
        (CanonicalSurface::Cylinder(c), CanonicalSurface::Plane(p))
        | (CanonicalSurface::Plane(p), CanonicalSurface::Cylinder(c)) => (c, p),
        _ => return branches,
    };
    let overlap_diam = trim0
        .bounds
        .diameter()
        .min(trim1.bounds.diameter())
        .max(1.0e-3);
    let needs_refine = branches.iter().any(|b| {
        b.closed
            && b.points.len() >= 4
            && b.points
                .windows(2)
                .map(|w| w[0].distance(w[1]))
                .fold(0.0_f64, f64::max)
                > 0.05 * overlap_diam
    });
    if !needs_refine {
        return branches;
    }
    let axis = cyl.axis().normalize();
    let n = plane.normal().normalize();
    let dn = axis.dot(n);
    if dn.abs() <= 1.0e-12 || dn.abs() >= 1.0 - 1.0e-9 {
        return branches;
    }
    let helper = if axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u = axis.cross(helper).normalize();
    let v = axis.cross(u);
    let origin = cyl.origin();
    let radius = cyl.radius();
    let un = u.dot(n);
    let vn = v.dot(n);
    let amp = (radius * un.hypot(vn)) / dn.abs();
    if amp <= 1.0e-12 {
        return branches;
    }
    let h0 = (plane.origin() - origin).dot(n) / dn;
    let coeff_cos = -radius * un / dn;
    let coeff_sin = -radius * vn / dn;
    let phi0 = coeff_sin.atan2(coeff_cos);
    // Project the overlap of both face bounding boxes onto the cylinder axis.
    let bb_min = Point3::new(
        trim0.bounds.min().x.max(trim1.bounds.min().x),
        trim0.bounds.min().y.max(trim1.bounds.min().y),
        trim0.bounds.min().z.max(trim1.bounds.min().z),
    );
    let bb_max = Point3::new(
        trim0.bounds.max().x.min(trim1.bounds.max().x),
        trim0.bounds.max().y.min(trim1.bounds.max().y),
        trim0.bounds.max().z.min(trim1.bounds.max().z),
    );
    let pad = 0.25 * overlap_diam + 1.0;
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let corner = Point3::new(
                    if ix == 0 { bb_min.x } else { bb_max.x },
                    if iy == 0 { bb_min.y } else { bb_max.y },
                    if iz == 0 { bb_min.z } else { bb_max.z },
                );
                let h = (corner - origin).dot(axis);
                h_min = h_min.min(h);
                h_max = h_max.max(h);
            }
        }
    }
    h_min -= pad;
    h_max += pad;
    let c_lo = ((h_min - h0) / amp).clamp(-1.0, 1.0);
    let c_hi = ((h_max - h0) / amp).clamp(-1.0, 1.0);
    if c_lo >= 1.0 - 1.0e-12 && c_hi >= 1.0 - 1.0e-12 {
        return Vec::new();
    }
    if c_lo <= -1.0 + 1.0e-12 && c_hi <= -1.0 + 1.0e-12 {
        return Vec::new();
    }
    if c_lo <= -1.0 + 1.0e-12 && c_hi >= 1.0 - 1.0e-12 {
        return branches;
    }
    // `cos(alpha) in [c_lo, c_hi]` for `alpha = theta - phi0 in [-pi, pi]`.
    // INVARIANT (WHY): When the clipped range reaches either ellipse apex
    // (`c_hi >= 1` or `c_lo <= -1`), the two symmetric halves meet at an
    // interior apex of the ellipse and MUST be emitted as one continuous arc
    // instead of splitting at `phi0` or `phi0 ± pi` (which leaves an
    // unattached open endpoint inside the face and opens the shell). Guarded
    // by `stage2g_2a_ram_and_transversal::cross_holes_4_then_boolean_bounded_and_closed`.
    let a_start = c_hi.acos();
    let a_end = c_lo.acos();
    if !(a_start.is_finite() && a_end.is_finite() && a_end > a_start + 1.0e-12) {
        return branches;
    }
    let eval_theta = |theta: f64| -> Point3 {
        let (s, c) = theta.sin_cos();
        let h = h0 + coeff_cos * c + coeff_sin * s;
        origin + u * (radius * c) + v * (radius * s) + axis * h
    };
    let sample_arc = |lo: f64, hi: f64, samples: usize| -> IntersectionBranch {
        let points = (0..=samples)
            .map(|k| eval_theta(lo + (hi - lo) * (k as f64 / samples as f64)))
            .collect();
        IntersectionBranch {
            points,
            closed: false,
        }
    };
    if c_hi >= 1.0 - 1.0e-12 {
        vec![sample_arc(phi0 - a_end, phi0 + a_end, 512)]
    } else if c_lo <= -1.0 + 1.0e-12 {
        vec![sample_arc(
            phi0 + a_start,
            phi0 + std::f64::consts::TAU - a_start,
            512,
        )]
    } else {
        vec![
            sample_arc(phi0 + a_start, phi0 + a_end, 256),
            sample_arc(phi0 - a_end, phi0 - a_start, 256),
        ]
    }
}

/// Returns `Some` when the carrier pair is in the analytic table. The returned
/// curves (possibly empty after trimming) replace marching for that pair.
#[allow(clippy::too_many_arguments)]
pub(super) fn clipped_analytic_curves<C, S>(
    face0: &Face<Point3, C, S>,
    face1: &Face<Point3, C, S>,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    surface0: &S,
    surface1: &S,
    canonical0: CanonicalSurface,
    canonical1: CanonicalSurface,
) -> Option<ClippedSsiResult<S>>
where
    C: Clone
        + BoundedCurve<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>
        + SearchNearestParameter<CurveParameter, Point = Point3>,
    S: Clone
        + ParametricSurface3D<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    if let (CanonicalSurface::Plane(first), CanonicalSurface::Plane(second)) =
        (canonical0, canonical1)
    {
        return clipped_plane_plane_curves(
            first, second, face0, face1, trim0, trim1, surface0, surface1,
        )
        .map(|curves| ClippedSsiResult {
            curves,
            singular_points: Vec::new(),
        });
    }
    // INVARIANT (WHY): `intersect_canonical` solves all `Plane x Torus`
    // orientations (horizontal, meridian, offset-vertical, and oblique)
    // analytically in the torus `CanonicalFrame`, so rotated tori never fall
    // back to 4D NURBS subdivision. Guarded by
    // `stage2g_2a_ram_and_transversal::se3_rotated_torus_seam_cut_matches_canonical`.
    // INVARIANT (WHY): `intersect_canonical` scales its cylinder-cylinder
    // quadratic discriminant tolerance by `(|a.origin - b.origin| + r_a + r_b)`
    // and `|q_0|^2`. When two non-parallel cylinders have origins far along
    // their axes from the intersection zone (e.g. `x = +10` vs `x = -10` in
    // `acid-4` or any SE(3)-translated part), `|q_0|^3` inflates the tolerance
    // past a `1e-5` skew offset and falsely collapses smooth hyperbolic arches
    // into a singular point. Translating each cylinder origin along its own
    // axis to the exact pair of closest-approach points `(p_a, p_b)` leaves
    // both infinite cylinders identical while minimizing `|q_0|` to the true
    // skew distance (100% SE(3)- and translation-invariant). Guarded by
    // `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
    let (centered0, centered1) = match (canonical0, canonical1) {
        (CanonicalSurface::Cylinder(cyl0), CanonicalSurface::Cylinder(cyl1)) => {
            let axis0 = cyl0.axis();
            let axis1 = cyl1.axis();
            let dot = axis0.dot(axis1);
            let denom = 1.0 - dot * dot;
            if denom > 1.0e-12 {
                let w0 = cyl0.origin() - cyl1.origin();
                let d0 = axis0.dot(w0);
                let d1 = axis1.dot(w0);
                let s = (dot * d1 - d0) / denom;
                let t = (d1 - dot * d0) / denom;
                let p0 = cyl0.origin() + axis0 * s;
                let p1 = cyl1.origin() + axis1 * t;
                match (
                    Cylinder::new(p0, axis0, cyl0.radius()),
                    Cylinder::new(p1, axis1, cyl1.radius()),
                ) {
                    (Some(c0), Some(c1)) => (
                        CanonicalSurface::Cylinder(c0),
                        CanonicalSurface::Cylinder(c1),
                    ),
                    _ => (canonical0, canonical1),
                }
            } else {
                (canonical0, canonical1)
            }
        }
        other => other,
    };
    let result = intersect_canonical(centered0, centered1)
        .or_else(|| intersect_canonical(canonical0, canonical1))?;
    if result.branches.is_empty() && result.singular_points.is_empty() {
        return Some(ClippedSsiResult {
            curves: Vec::new(),
            singular_points: Vec::new(),
        });
    }
    let AnalyticIntersection {
        branches,
        singular_points,
    } = result;
    // INVARIANT (WHY): Equal-radius orthogonal cylinders offset by a micro-gap
    // (such as `dz = 1e-5` in `acid-4`) have two smooth disjoint hyperbolic
    // arches rather than an X-crossing, yet `intersect_canonical` can report an
    // approximate saddle point whose distance to one cylinder exceeds
    // `TOLERANCE`. Splitting smooth branches at a phantom off-surface singular
    // point introduces open `0.07`-unit gaps when `clip_branch` rejects the
    // off-surface node. Retain only singular points that genuinely lie on both
    // carrier surfaces within `TOLERANCE * SINGULAR_SURFACE_TOLERANCE_FACTOR`.
    // Guarded by `stage3a_boolean_deep_cuts::intersecting_cross_bores_general`.
    let singular_tol = TOLERANCE * SINGULAR_SURFACE_TOLERANCE_FACTOR;
    let on_carrier = |surface: &S, trim: &FaceTrim, point: Point3| -> bool {
        point_parameter_fast(surface, trim.fast.as_ref(), point, None, singular_tol)
            .is_some_and(|uv| surface.evaluate(uv.x, uv.y).distance(point) <= singular_tol)
            || surface
                .search_nearest_parameter(point, None, 100)
                .is_some_and(|(u, v)| surface.evaluate(u, v).distance(point) <= singular_tol)
    };
    let singular_points: Vec<Point3> = singular_points
        .into_iter()
        .filter(|&sp| on_carrier(surface0, trim0, sp) && on_carrier(surface1, trim1, sp))
        .collect();
    let branches =
        refine_grazing_cylinder_plane_branches(canonical0, canonical1, trim0, trim1, branches);
    let curves = clipped_branches_to_curves(
        face0,
        face1,
        trim0,
        trim1,
        surface0,
        surface1,
        branches,
        None,
        &singular_points,
        TOLERANCE * 0.1,
    )?;
    Some(ClippedSsiResult {
        curves,
        singular_points,
    })
}

// WHAT: Clip a patch to the face trim's UV bounds when narrower than the knot domain.
// WHY: NURBS SSI subdivision then only searches the visible face instead of the full net.
fn trimmed_parameter_domain(full: SurfaceDomain, trim: &FaceTrim) -> SurfaceDomain {
    let Some(mut bounds) = trim.loop_bounds.first().copied() else {
        return full;
    };
    for &(min, max) in &trim.loop_bounds[1..] {
        bounds.0.x = bounds.0.x.min(min.x);
        bounds.0.y = bounds.0.y.min(min.y);
        bounds.1.x = bounds.1.x.max(max.x);
        bounds.1.y = bounds.1.y.max(max.y);
    }
    if bounds.0.x < full.u.0
        || bounds.1.x > full.u.1
        || bounds.0.y < full.v.0
        || bounds.1.y > full.v.1
    {
        // Periodic trims may be stored on an unwrapped branch outside the full
        // knot domain, so only clip when the trim bounds are fully contained.
        return full;
    }
    let pad_u = (bounds.1.x - bounds.0.x).abs().max(1.0) * 1.0e-9;
    let pad_v = (bounds.1.y - bounds.0.y).abs().max(1.0) * 1.0e-9;
    SurfaceDomain::new(
        (bounds.0.x - pad_u).max(full.u.0),
        (bounds.1.x + pad_u).min(full.u.1),
        (bounds.0.y - pad_v).max(full.v.0),
        (bounds.1.y + pad_v).min(full.v.1),
    )
    .unwrap_or(full)
}

fn ssi_patch<S>(surface: &S, trim: &FaceTrim) -> Option<GeneralSurfacePatch>
where
    S: TryIntoAnalyticSurfaceKind + TryIntoHomogeneousBsplineSurface + ?Sized,
{
    if let Some(AnalyticSurfaceKind::Plane(plane)) = surface.try_into_analytic_surface_kind() {
        let (min, max) = (trim.bounds.min(), trim.bounds.max());
        let xs = [min.x, max.x];
        let ys = [min.y, max.y];
        let zs = [min.z, max.z];
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    let parameter = plane.parameter(Point3::new(x, y, z));
                    u_min = u_min.min(parameter.x);
                    u_max = u_max.max(parameter.x);
                    v_min = v_min.min(parameter.y);
                    v_max = v_max.max(parameter.y);
                }
            }
        }
        let pad_u = (u_max - u_min).abs().max(1.0) * 1.0e-9;
        let pad_v = (v_max - v_min).abs().max(1.0) * 1.0e-9;
        let domain =
            SurfaceDomain::new(u_min - pad_u, u_max + pad_u, v_min - pad_v, v_max + pad_v).ok()?;
        return plane.to_ssi_patch(domain).ok();
    }
    let homogeneous = surface.try_into_homogeneous_bspline_surface()?;
    let full = SurfaceDomain::full(&homogeneous).ok()?;
    let domain = trimmed_parameter_domain(full, trim);
    GeneralSurfacePatch::new(homogeneous, domain).ok()
}

/// Exact intersection curves for non-analytic (free-form NURBS/B-spline)
/// surface pairs, clipped through the same face-trim machinery as the analytic
/// table. Returns `None` only when the carriers cannot be converted to
/// homogeneous B-spline patches, so callers can keep the marching fallback.
/// Truncates a redundant second lap when a closed NURBS SSI trace marches
/// around the same loop twice (returning near `points[0]` halfway through).
// INVARIANT (WHY): Only truncate when the tail midpoint retraces the first lap
// so genuine figure-eight two-lobe curves (such as tangent sphere-cylinder
// Viviani curves) are never cut in half. Guarded by
// `hybrid_boolean_1a4::tangent_sphere_cylinder_inclusion_exclusion`.
fn trim_repeated_closed_lap(mut points: Vec<Point3>) -> Vec<Point3> {
    let n = points.len();
    if n < 16 {
        return points;
    }
    let start = points[0];
    let total_len: f64 = points.windows(2).map(|w| w[0].distance(w[1])).sum();
    if !(total_len.is_finite() && total_len > 0.0) {
        return points;
    }
    let avg_step = total_len / (n - 1) as f64;
    let max_dist = points
        .iter()
        .map(|p| p.distance(start))
        .fold(0.0_f64, f64::max);
    if max_dist <= avg_step * 6.0 {
        return points;
    }
    let close_tol = (avg_step * 2.5).min(max_dist * 0.15);
    let mut far_seen = false;
    let mut first_return: Option<usize> = None;
    for i in 4..n.saturating_sub(8) {
        let d = points[i].distance(start);
        if d >= max_dist * 0.5 {
            far_seen = true;
            continue;
        }
        if far_seen && d <= close_tol {
            let prev_d = points[i - 1].distance(start);
            let next_d = points[i + 1].distance(start);
            if d <= prev_d && d <= next_d {
                first_return = Some(i);
                break;
            }
        }
    }
    if let Some(cut) = first_return
        && cut >= 8
        && cut <= (3 * n) / 4
    {
        // Confirm the remaining tail retraces the loop rather than heading to
        // a different lobe: its midpoint must be near the first lap.
        let tail_mid = points[cut + (n - cut) / 2];
        let near_first_lap = points[..cut]
            .iter()
            .any(|p| p.distance(tail_mid) <= close_tol * 4.0);
        if near_first_lap {
            points.truncate(cut);
        }
    }
    points
}

/// Exact NURBS/B-spline intersection curves clipped through the face-trim machinery.
///
/// Reuses the worker-local `SsiScratch` allocated by the caller's `map_init`.
#[allow(clippy::too_many_arguments)]
pub(super) fn clipped_nurbs_curves<C, S>(
    face0: &Face<Point3, C, S>,
    face1: &Face<Point3, C, S>,
    trim0: &FaceTrim,
    trim1: &FaceTrim,
    surface0: &S,
    surface1: &S,
    tolerance: f64,
    scratch: &mut SsiScratch,
) -> Option<ClippedSsiResult<S>>
where
    C: Clone
        + BoundedCurve<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>
        + SearchNearestParameter<CurveParameter, Point = Point3>,
    S: Clone
        + ParametricSurface3D<Point = Point3>
        + TryIntoAnalyticSurfaceKind
        + TryIntoHomogeneousBsplineSurface
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let patch0 = ssi_patch(surface0, trim0)?;
    let patch1 = ssi_patch(surface1, trim1)?;
    let solver_tolerance = tolerance.clamp(1.0e-15, 1.0e-8);
    let result =
        intersect_surface_patches_with_scratch(&patch0, &patch1, solver_tolerance, scratch).ok()?;
    if result.has_coincident_region && result.branches.is_empty() {
        return None;
    }
    let singular_points: Vec<Point3> = result.singular_points.iter().map(|p| p.point).collect();
    let mut branches = Vec::with_capacity(result.branches.len());
    let mut branch_uvs: Vec<(Vec<Point2>, Vec<Point2>)> = Vec::with_capacity(result.branches.len());
    for branch in result.branches {
        let orig_len = branch.points.len();
        let points = if branch.closed {
            trim_repeated_closed_lap(branch.points)
        } else {
            branch.points
        };
        let keep_len = points.len();
        let (mut uv_a, mut uv_b) = (branch.uv_a, branch.uv_b);
        if keep_len <= orig_len {
            uv_a.truncate(keep_len);
            uv_b.truncate(keep_len);
        }
        branch_uvs.push((uv_a, uv_b));
        branches.push(IntersectionBranch {
            points,
            closed: branch.closed,
        });
    }
    let curves = clipped_branches_to_curves(
        face0,
        face1,
        trim0,
        trim1,
        surface0,
        surface1,
        branches,
        Some(&branch_uvs),
        &singular_points,
        TOLERANCE * 10.0,
    )?;
    Some(ClippedSsiResult {
        curves,
        singular_points,
    })
}

/// Projects a polyline of surface points back to the carrier's own parameter
/// frame, reusing the previous parameter as the next search hint so extended
/// intersections do not pay a fresh global presearch for every vertex.
fn unchecked_fast_map<S>(surface: &S) -> Option<FastMap>
where
    S: TryIntoAnalyticSurfaceKind,
{
    match surface.try_into_analytic_surface_kind()? {
        AnalyticSurfaceKind::Plane(plane) => Some(FastMap::Plane(plane)),
        AnalyticSurfaceKind::HomogeneousExtrusion(extrusion) => Some(FastMap::Extrusion(extrusion)),
        AnalyticSurfaceKind::SphericalRevolution(_)
        | AnalyticSurfaceKind::Toroidal(_)
        | AnalyticSurfaceKind::ConicalRevolution(_)
        | AnalyticSurfaceKind::Cylindrical(_)
        | AnalyticSurfaceKind::Conical(_)
        | AnalyticSurfaceKind::Spherical(_) => None,
    }
}

pub(super) fn polyline_parameters<S>(surface: &S, points: &[Point3]) -> Option<Vec<Point2>>
where
    S: ParametricSurface3D<Point = Point3>
        + TryIntoAnalyticSurfaceKind
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    let fast = unchecked_fast_map(surface);
    let mut hint: Option<(f64, f64)> = None;
    let mut result = Vec::with_capacity(points.len());
    for &point in points {
        let parameter = if let Some(map) = fast.as_ref() {
            let mapped = fast_map_parameter(map, point, hint, true)?;
            if surface.evaluate(mapped.x, mapped.y).distance(point) <= TOLERANCE * 10.0 {
                mapped
            } else {
                let (u, v) = surface.search_nearest_parameter(point, hint, 100)?;
                Point2::new(u, v)
            }
        } else {
            let (u, v) = surface.search_nearest_parameter(point, hint, 100)?;
            Point2::new(u, v)
        };
        hint = Some((parameter.x, parameter.y));
        result.push(parameter);
    }
    Some(result)
}

/// Reports whether a carrier can supply a patch to the NURBS SSI backend.
pub(super) fn has_nurbs_patch<S>(surface: &S) -> bool
where
    S: TryIntoAnalyticSurfaceKind + TryIntoHomogeneousBsplineSurface + ?Sized,
{
    surface.try_into_analytic_surface_kind().is_some()
        || surface.try_into_homogeneous_bspline_surface().is_some()
}

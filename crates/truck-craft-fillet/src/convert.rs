use std::cell::RefCell;
use std::f64::consts::PI;

use truck_craft_core::tolerance::Tolerance;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;
use truck_craft_traits::{BoundedCurve, ParametricCurve, ParametricSurface};

use super::error::FilletError;
use super::types::{self, Curve, ParameterCurveLinear};

type InternalShell = types::Shell;
const CURVE_APPROX_TOL: f64 = 1.0e-9;
const MAX_CURVE_SEGMENTS: usize = 256;
const SURFACE_SAMPLE_COUNT: usize = 24;
const MAX_SURFACE_SAMPLE_COUNT: usize = 48;

/// Intersection curve type used internally by fillet operations.
pub type FilletIntersectionCurve =
    IntersectionCurve<ParameterCurveLinear, Box<NurbsSurface<Vector4>>, Box<NurbsSurface<Vector4>>>;

/// Surface types that can participate in fillet operations.
///
/// Automatically implemented for any type satisfying the bounds.
pub trait FilletableSurface:
    Clone
    + ParametricSurface<Point = Point3, Vector = Vector3>
    + TryInto<NurbsSurface<Vector4>>
    + From<NurbsSurface<Vector4>>
{
    /// Converts this surface to a NURBS surface used by internal fillet logic.
    ///
    /// Tries exact conversion first (planes, B-splines, NURBS, spheres, tori),
    /// then falls back to exact planar fitting or accurate bicubic `C2` B-spline
    /// interpolation for revolution, cone, and general parametric surfaces.
    fn to_nurbs_surface(&self) -> Option<NurbsSurface<Vector4>> {
        self.clone()
            .try_into()
            .ok()
            .or_else(|| sample_surface_to_nurbs(self, SURFACE_SAMPLE_COUNT))
    }
}

impl<T> FilletableSurface for T where
    T: Clone
        + ParametricSurface<Point = Point3, Vector = Vector3>
        + TryInto<NurbsSurface<Vector4>>
        + From<NurbsSurface<Vector4>>
{
}

/// Curve types that can participate in fillet operations.
///
/// Automatically implemented for any type satisfying the bounds.
pub trait FilletableCurve:
    Clone
    + ParametricCurve<Point = Point3>
    + BoundedCurve
    + TryInto<NurbsCurve<Vector4>>
    + From<NurbsCurve<Vector4>>
    + From<ParameterCurveLinear>
    + From<FilletIntersectionCurve>
{
    /// Converts this curve to the exact NURBS curve used by internal fillet
    /// logic, or `None` when the curve has no exact NURBS representation.
    ///
    /// Refusal surfaces as [`FilletError::UnsupportedGeometry`] from
    /// [`fillet_edges_generic`](super::fillet_edges_generic); it must never
    /// be papered over with a sampled approximation, or exact boolean seam
    /// leaders would silently degrade into polylines.
    fn to_nurbs_curve(&self) -> Option<NurbsCurve<Vector4>> {
        self.clone().try_into().ok()
    }

    /// Converts this curve to a NURBS curve, trying exact conversion first and
    /// falling back to an exact line/arc detector or `1e-9` accurate adaptive
    /// cubic B-spline approximation for `ParameterCurve` / `IntersectionCurve`
    /// edges produced by chained fillet steps.
    fn to_nurbs_curve_approx(&self) -> Option<NurbsCurve<Vector4>> {
        self.to_nurbs_curve()
            .or_else(|| approximate_curve_to_nurbs(self, CURVE_APPROX_TOL))
    }
}

impl<T> FilletableCurve for T where
    T: Clone
        + ParametricCurve<Point = Point3>
        + BoundedCurve
        + TryInto<NurbsCurve<Vector4>>
        + From<NurbsCurve<Vector4>>
        + From<ParameterCurveLinear>
        + From<FilletIntersectionCurve>
{
}

fn is_finite_point(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

fn is_finite_vec(v: Vector3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn point_dist(a: Point3, b: Point3) -> f64 {
    (a - b).magnitude()
}

fn homogeneous(p: Point3, w: f64) -> Vector4 {
    Vector4::new(p.x * w, p.y * w, p.z * w, w)
}

/// Checks whether a curve is a straight line segment within `tol`.
fn try_exact_line<C: ParametricCurve<Point = Point3> + BoundedCurve>(
    curve: &C,
    t0: f64,
    t1: f64,
    tol: f64,
) -> Option<NurbsCurve<Vector4>> {
    let p0 = curve.evaluate(t0);
    let p1 = curve.evaluate(t1);
    if !is_finite_point(p0) || !is_finite_point(p1) {
        return None;
    }
    let chord = p1 - p0;
    let len = chord.magnitude();
    if !(len.is_finite() && len > 1.0e-12) {
        return None;
    }
    let dir = chord / len;
    let line_tol = tol * len.max(1.0);
    for i in 1..=7 {
        let t = t0 + (t1 - t0) * (i as f64) / 8.0;
        let p = curve.evaluate(t);
        if !is_finite_point(p) {
            return None;
        }
        let d = p - p0;
        let proj = d.dot(dir);
        let perp = (d - dir * proj).magnitude();
        if perp > line_tol || proj < -line_tol || proj > len + line_tol {
            return None;
        }
    }
    let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p0, p1]);
    Some(NurbsCurve::from(bsp))
}

/// Fits a circle through three points, returning `(center, unit_normal, radius)`.
fn fit_circle_3pts(p0: Point3, p1: Point3, p2: Point3) -> Option<(Point3, Vector3, f64)> {
    let a = p1 - p0;
    let b = p2 - p0;
    let n = a.cross(b);
    let n_len = n.magnitude();
    if !(n_len.is_finite() && n_len > 1.0e-12) {
        return None;
    }
    let axis = n / n_len;
    let a2 = a.magnitude2();
    let b2 = b.magnitude2();
    let denom = 2.0 * n_len * n_len;
    let center = p0 + n.cross(a * b2 - b * a2) / denom;
    let radius = point_dist(p0, center);
    if !(radius.is_finite() && radius > 1.0e-12) || !is_finite_point(center) {
        return None;
    }
    Some((center, axis, radius))
}

/// Builds an exact rational quadratic NURBS circular arc spanning `angle`
/// around `axis` from unit radial `u` to unit radial `v`.
fn exact_rational_arc(
    center: Point3,
    radius: f64,
    axis: Vector3,
    start_radial: Vector3,
    total_angle: f64,
) -> Option<NurbsCurve<Vector4>> {
    if !(total_angle.is_finite() && total_angle.abs() > 1.0e-9) {
        return None;
    }
    let max_seg_angle = PI * 0.5;
    let seg_count = ((total_angle.abs() / max_seg_angle).ceil() as usize).clamp(1, 4);
    let seg_angle = total_angle / (seg_count as f64);
    let half = 0.5 * seg_angle;
    let w_mid = half.cos();
    let tan_half = half.tan();
    if !(w_mid.is_finite() && w_mid > 1.0e-6 && tan_half.is_finite()) {
        return None;
    }

    let u0 = start_radial.normalize();
    let v0 = axis.cross(u0).normalize();
    if !is_finite_vec(u0) || !is_finite_vec(v0) {
        return None;
    }

    let radial_at = |theta: f64| u0 * theta.cos() + v0 * theta.sin();
    let tangent_at = |theta: f64| -u0 * theta.sin() + v0 * theta.cos();

    let mut cps = Vec::with_capacity(2 * seg_count + 1);
    cps.push(homogeneous(center + radial_at(0.0) * radius, 1.0));
    for i in 0..seg_count {
        let a0 = (i as f64) * seg_angle;
        let a1 = ((i + 1) as f64) * seg_angle;
        let p_mid = center + radial_at(a0) * radius + tangent_at(a0) * (radius * tan_half);
        let p_end = center + radial_at(a1) * radius;
        cps.push(homogeneous(p_mid, w_mid));
        cps.push(homogeneous(p_end, 1.0));
    }

    let mut knots = Vec::with_capacity(2 * seg_count + 4);
    knots.extend([0.0, 0.0, 0.0]);
    for i in 1..seg_count {
        let kv = (i as f64) / (seg_count as f64);
        knots.push(kv);
        knots.push(kv);
    }
    knots.extend([1.0, 1.0, 1.0]);
    let knot_vec = KnotVector::try_from(knots).ok()?;
    Some(NurbsCurve::new(BsplineCurve::new(knot_vec, cps)))
}

/// Checks whether a curve is an exact circular arc within `tol`.
fn try_exact_arc<C: ParametricCurve<Point = Point3> + BoundedCurve>(
    curve: &C,
    t0: f64,
    t1: f64,
    tol: f64,
) -> Option<NurbsCurve<Vector4>> {
    let p0 = curve.evaluate(t0);
    let pm = curve.evaluate(0.5 * (t0 + t1));
    let p1 = curve.evaluate(t1);
    if !is_finite_point(p0) || !is_finite_point(pm) || !is_finite_point(p1) {
        return None;
    }
    let (center, axis, radius) = fit_circle_3pts(p0, pm, p1)?;
    let arc_tol = tol * radius.max(1.0);
    let u0 = (p0 - center).normalize();
    let v0 = axis.cross(u0).normalize();

    let mut prev_angle = 0.0_f64;
    let mut total_angle = 0.0_f64;
    let samples = 16usize;
    for i in 1..=samples {
        let t = t0 + (t1 - t0) * (i as f64) / (samples as f64);
        let p = curve.evaluate(t);
        if !is_finite_point(p) {
            return None;
        }
        let rel = p - center;
        let out_of_plane = rel.dot(axis).abs();
        let rad = (rel - axis * rel.dot(axis)).magnitude();
        if out_of_plane > arc_tol || (rad - radius).abs() > arc_tol {
            return None;
        }
        let mut ang = rel.dot(v0).atan2(rel.dot(u0));
        while ang - prev_angle > PI {
            ang -= 2.0 * PI;
        }
        while ang - prev_angle < -PI {
            ang += 2.0 * PI;
        }
        if i == 1 && ang < 0.0 {
            total_angle = ang;
            prev_angle = ang;
        } else {
            let delta = ang - prev_angle;
            if (total_angle > 0.0 && delta < -1.0e-6) || (total_angle < 0.0 && delta > 1.0e-6) {
                return None;
            }
            total_angle += delta;
            prev_angle = ang;
        }
    }
    if total_angle.abs() > 2.0 * PI + 1.0e-6 {
        return None;
    }
    exact_rational_arc(center, radius, axis, u0, total_angle)
}

/// Builds a clamped `C2` cubic B-spline interpolating `points` at parameter
/// values `params` (strictly increasing, `params[0] == 0`, last `== 1`).
fn interpolate_cubic_bspline(params: &[f64], points: &[Point3]) -> Option<BsplineCurve<Point3>> {
    let n = points.len();
    if n < 2 || params.len() != n {
        return None;
    }
    let degree = (n - 1).min(3);
    let interior = n - 1 - degree;
    let mut knots = vec![0.0_f64; degree + 1];
    knots.extend((1..=interior).map(|j| {
        let sum: f64 = params[j..j + degree].iter().sum();
        sum / degree as f64
    }));
    knots.extend(vec![1.0_f64; degree + 1]);
    let knot_vec = KnotVector::try_from(knots).ok()?;
    let parameter_points: Vec<(f64, Point3)> =
        params.iter().copied().zip(points.iter().copied()).collect();
    BsplineCurve::try_interpolate(knot_vec, parameter_points).ok()
}
/// Approximates an arbitrary bounded 3D curve as a NURBS curve within `tol`.
///
/// Detects exact straight lines and circular arcs first, then applies adaptive
/// `C2` cubic B-spline interpolation.
pub(super) fn approximate_curve_to_nurbs<C: ParametricCurve<Point = Point3> + BoundedCurve>(
    curve: &C,
    tol: f64,
) -> Option<NurbsCurve<Vector4>> {
    let (t0, t1) = curve.range_tuple();
    if !(t0.is_finite() && t1.is_finite() && (t1 - t0).abs() > 1.0e-15) {
        return None;
    }
    if let Some(line) = try_exact_line(curve, t0, t1, tol) {
        return Some(line);
    }
    if let Some(arc) = try_exact_arc(curve, t0, t1, tol) {
        return Some(arc);
    }

    let mut segs = 8usize;
    let mut best: Option<(f64, BsplineCurve<Point3>)> = None;
    while segs <= MAX_CURVE_SEGMENTS {
        let mut pts = Vec::with_capacity(segs + 1);
        let mut ts = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let t = t0 + (t1 - t0) * (i as f64) / (segs as f64);
            let p = curve.evaluate(t);
            if !is_finite_point(p) {
                return None;
            }
            pts.push(p);
            ts.push(t);
        }
        // Chord-length parameterization normalized to [0, 1].
        let mut params = vec![0.0_f64; segs + 1];
        for i in 1..=segs {
            params[i] = params[i - 1] + point_dist(pts[i - 1], pts[i]).max(1.0e-12);
        }
        let total = params[segs];
        if !(total.is_finite() && total > 1.0e-15) {
            return None;
        }
        for u in &mut params {
            *u /= total;
        }
        params[segs] = 1.0;

        let bsp = interpolate_cubic_bspline(&params, &pts)?;
        let mut max_err = 0.0_f64;
        for i in 0..segs {
            for k in 1..=3 {
                let frac = (k as f64) / 4.0;
                let t = ts[i] + (ts[i + 1] - ts[i]) * frac;
                let u = params[i] + (params[i + 1] - params[i]) * frac;
                let err = point_dist(curve.evaluate(t), bsp.evaluate(u));
                if err.is_finite() {
                    max_err = max_err.max(err);
                } else {
                    max_err = f64::INFINITY;
                }
            }
        }

        let target = tol * total.max(1.0);
        if max_err <= target {
            return Some(NurbsCurve::from(bsp));
        }
        let is_better = best.as_ref().is_none_or(|(e, _)| max_err < *e);
        if is_better {
            best = Some((max_err, bsp));
        }
        segs *= 2;
    }

    best.map(|(_, bsp)| NurbsCurve::from(bsp))
}

/// Checks whether a sampled surface is planar within `1e-9 * scale` and returns
/// an exact bilinear `NurbsSurface` when so.
fn try_exact_plane<S: ParametricSurface<Point = Point3, Vector = Vector3>>(
    surface: &S,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
) -> Option<NurbsSurface<Vector4>> {
    let cu = 0.5 * (u0 + u1);
    let cv = 0.5 * (v0 + v1);
    let origin = surface.evaluate(cu, cv);
    if !is_finite_point(origin) {
        return None;
    }
    let du = surface.derivative_u(cu, cv);
    let dv = surface.derivative_v(cu, cv);
    let n = du.cross(dv);
    let n_len = n.magnitude();
    if !(n_len.is_finite() && n_len > 1.0e-12) {
        return None;
    }
    let normal = n / n_len;
    let p00 = surface.evaluate(u0, v0);
    let p01 = surface.evaluate(u0, v1);
    let p10 = surface.evaluate(u1, v0);
    let p11 = surface.evaluate(u1, v1);
    let scale = point_dist(p00, p11)
        .max(point_dist(p01, p10))
        .max(origin.to_vec().magnitude())
        .max(1.0);
    let tol = 1.0e-9 * scale;
    for iu in 0..=4 {
        let u = u0 + (u1 - u0) * (iu as f64) / 4.0;
        for iv in 0..=4 {
            let v = v0 + (v1 - v0) * (iv as f64) / 4.0;
            let p = surface.evaluate(u, v);
            if !is_finite_point(p) || (p - origin).dot(normal).abs() > tol {
                return None;
            }
        }
    }
    let kv = KnotVector::bezier_knot(1);
    let bsp = BsplineSurface::new((kv.clone(), kv), vec![vec![p00, p01], vec![p10, p11]]);
    Some(NurbsSurface::from(bsp))
}

/// Samples a smooth surface into a bicubic (`C2`) interpolated B-spline surface
/// with adaptive grid refinement when the initial sample count exceeds `1e-8`.
fn sample_surface_to_nurbs<S: ParametricSurface<Point = Point3, Vector = Vector3>>(
    surface: &S,
    initial_count: usize,
) -> Option<NurbsSurface<Vector4>> {
    let (u_range, v_range) = surface.try_range_tuple();
    let ((u0, u1), (v0, v1)) = u_range.zip(v_range)?;
    if !(u0.is_finite()
        && u1.is_finite()
        && v0.is_finite()
        && v1.is_finite()
        && (u1 - u0).abs() > 1.0e-15
        && (v1 - v0).abs() > 1.0e-15)
    {
        return None;
    }

    if let Some(plane) = try_exact_plane(surface, u0, u1, v0, v1) {
        return Some(plane);
    }

    let mut count = initial_count.max(4);
    let mut best: Option<(f64, BsplineSurface<Point3>)> = None;

    while count <= MAX_SURFACE_SAMPLE_COUNT {
        let u_params: Vec<f64> = (0..=count).map(|i| (i as f64) / (count as f64)).collect();
        let v_params: Vec<f64> = (0..=count).map(|i| (i as f64) / (count as f64)).collect();

        // Step 1: evaluate grid and interpolate along v for each u row.
        let mut row_curves: Vec<Vec<Point3>> = Vec::with_capacity(count + 1);
        let mut v_kv_opt: Option<KnotVector> = None;
        let mut scale = 1.0_f64;
        for &su in &u_params {
            let u = u0 + (u1 - u0) * su;
            let mut row = Vec::with_capacity(count + 1);
            for &sv in &v_params {
                let v = v0 + (v1 - v0) * sv;
                let p = surface.evaluate(u, v);
                if !is_finite_point(p) {
                    return None;
                }
                scale = scale.max(p.to_vec().magnitude());
                row.push(p);
            }
            let bsp_v = interpolate_cubic_bspline(&v_params, &row)?;
            if v_kv_opt.is_none() {
                v_kv_opt = Some(bsp_v.knot_vector().clone());
            }
            row_curves.push(bsp_v.control_points().to_vec());
        }

        // Step 2: interpolate along u for each v control column.
        let nv = row_curves[0].len();
        let mut col_curves: Vec<Vec<Point3>> = Vec::with_capacity(nv);
        let mut u_kv_opt: Option<KnotVector> = None;
        for iv in 0..nv {
            let col: Vec<Point3> = row_curves.iter().map(|row| row[iv]).collect();
            let bsp_u = interpolate_cubic_bspline(&u_params, &col)?;
            if u_kv_opt.is_none() {
                u_kv_opt = Some(bsp_u.knot_vector().clone());
            }
            col_curves.push(bsp_u.control_points().to_vec());
        }

        let u_kv = u_kv_opt?;
        let nu = col_curves[0].len();
        let v_kv = v_kv_opt?;

        let control_points: Vec<Vec<Point3>> = (0..nu)
            .map(|iu| (0..nv).map(|iv| col_curves[iv][iu]).collect())
            .collect();
        let bsp = BsplineSurface::new((u_kv, v_kv), control_points);

        // Check midpoint error against the true surface.
        let mut max_err = 0.0_f64;
        let check_step = (count / 8).max(1);
        for iu in (0..count).step_by(check_step) {
            let su = ((iu as f64) + 0.5) / (count as f64);
            let u = u0 + (u1 - u0) * su;
            for iv in (0..count).step_by(check_step) {
                let sv = ((iv as f64) + 0.5) / (count as f64);
                let v = v0 + (v1 - v0) * sv;
                let err = point_dist(surface.evaluate(u, v), bsp.evaluate(su, sv));
                if err.is_finite() {
                    max_err = max_err.max(err);
                } else {
                    max_err = f64::INFINITY;
                }
            }
        }
        let target = 1.0e-8 * scale;
        if max_err <= target {
            return Some(NurbsSurface::from(bsp));
        }
        let is_better = best.as_ref().is_none_or(|(e, _)| max_err < *e);
        if is_better {
            best = Some((max_err, bsp));
        }
        if count >= MAX_SURFACE_SAMPLE_COUNT {
            break;
        }
        count = (count * 2).min(MAX_SURFACE_SAMPLE_COUNT);
    }

    best.map(|(_, bsp)| NurbsSurface::from(bsp))
}

// TryFrom for extracting NurbsCurve from internal Curve type.
impl TryFrom<Curve> for NurbsCurve<Vector4> {
    type Error = ();
    fn try_from(curve: Curve) -> std::result::Result<Self, ()> {
        match curve {
            Curve::NurbsCurve(c) => Ok(c),
            _ => Err(()),
        }
    }
}

/// The curves and surfaces of a shell before conversion, each beside its NURBS form, so
/// [`convert_shell_out`] can give back the original wherever the fillet left it untouched.
pub(super) struct Originals<C, S> {
    curves: Vec<(NurbsCurve<Vector4>, C)>,
    surfaces: Vec<(NurbsSurface<Vector4>, S)>,
}

/// The internal shell, the internal ids of the selected edges, and the originals.
pub(super) type ConvertedShell<C, S> = (InternalShell, Vec<types::EdgeId>, Originals<C, S>);

/// Convert an external shell to internal fillet types without curve approximation.
///
/// Kept for callers (such as mixed/valence-N wrappers) that require exact curves.
pub(super) fn convert_shell_in<C: FilletableCurve, S: FilletableSurface>(
    shell: &truck_craft_topology::Shell<Point3, C, S>,
    edges: &[truck_craft_topology::Edge<Point3, C>],
) -> std::result::Result<ConvertedShell<C, S>, FilletError> {
    convert_shell_in_with_options(shell, edges, false)
}

/// Convert an external shell to internal fillet types.
///
/// When `allow_curve_approx` is `true` (used for closed shells and chained
/// fillet calls), curves without an exact `TryInto<NurbsCurve<Vector4>>`
/// implementation (such as `ParameterCurve` and `IntersectionCurve` with
/// parameter-curve leaders emitted by a previous fillet step) are converted via
/// exact line/arc detection or adaptive `C2` cubic B-spline approximation
/// accurate to `1e-9`.
pub(super) fn convert_shell_in_with_options<C: FilletableCurve, S: FilletableSurface>(
    shell: &truck_craft_topology::Shell<Point3, C, S>,
    edges: &[truck_craft_topology::Edge<Point3, C>],
    allow_curve_approx: bool,
) -> std::result::Result<ConvertedShell<C, S>, FilletError> {
    // Collect endpoint and midpoint signatures for requested edges so distinct
    // curved arcs sharing endpoints (e.g. two semicircular rim edges) match
    // unambiguously.
    let edge_signatures: Vec<(Point3, Point3, Point3)> = edges
        .iter()
        .map(|e| {
            let curve = e.curve();
            let (t0, t1) = curve.range_tuple();
            let mid = curve.evaluate(0.5 * (t0 + t1));
            (e.absolute_front().point(), mid, e.absolute_back().point())
        })
        .collect();

    let originals = RefCell::new(Originals {
        curves: Vec::new(),
        surfaces: Vec::new(),
    });
    let allow_approx = allow_curve_approx || shell.shell_condition() == ShellCondition::Closed;
    let internal_shell: InternalShell = shell
        .try_mapped(
            |p| Some(*p),
            |c| {
                let nurbs = if allow_approx {
                    c.to_nurbs_curve_approx()?
                } else {
                    c.to_nurbs_curve()?
                };
                originals
                    .borrow_mut()
                    .curves
                    .push((nurbs.clone(), c.clone()));
                Some(Curve::NurbsCurve(nurbs))
            },
            |s| {
                let nurbs = s.to_nurbs_surface()?;
                originals
                    .borrow_mut()
                    .surfaces
                    .push((nurbs.clone(), s.clone()));
                Some(nurbs)
            },
        )
        .ok_or(FilletError::UnsupportedGeometry {
            context: "failed to convert shell curves or surfaces to NURBS",
        })?;

    // Match external edges to internal edges by endpoints and curve midpoint.
    let internal_edge_ids: Vec<types::EdgeId> = edge_signatures
        .iter()
        .map(|(ext_front, ext_mid, ext_back)| {
            internal_shell
                .edge_iter()
                .find(|ie| {
                    let f = ie.absolute_front().point();
                    let b = ie.absolute_back().point();
                    let endpoints_match = (f.near(ext_front) && b.near(ext_back))
                        || (f.near(ext_back) && b.near(ext_front));
                    if !endpoints_match {
                        return false;
                    }
                    let c = ie.curve();
                    let (t0, t1) = c.range_tuple();
                    let m = c.evaluate(0.5 * (t0 + t1));
                    m.near(ext_mid)
                })
                .map(|ie| ie.id())
                .ok_or(FilletError::EdgeNotFound)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;

    Ok((internal_shell, internal_edge_ids, originals.into_inner()))
}

/// Convert an internal fillet shell back to external types.
pub(super) fn convert_shell_out<C: FilletableCurve, S: FilletableSurface>(
    shell: &InternalShell,
    originals: &Originals<C, S>,
) -> std::result::Result<truck_craft_topology::Shell<Point3, C, S>, FilletError> {
    shell
        .try_mapped(
            |p| Some(*p),
            |c| {
                Some(match c {
                    Curve::NurbsCurve(nc) => originals
                        .curves
                        .iter()
                        .find(|(nurbs, _)| nurbs == nc)
                        .map(|(_, original)| original.clone())
                        .unwrap_or_else(|| C::from(nc.clone())),
                    Curve::ParameterCurve(pc) => C::from(pc.clone()),
                    Curve::IntersectionCurve(ic) => C::from(ic.clone()),
                })
            },
            |s| {
                Some(
                    originals
                        .surfaces
                        .iter()
                        .find(|(nurbs, _)| nurbs == s)
                        .map(|(_, original)| original.clone())
                        .unwrap_or_else(|| S::from(s.clone())),
                )
            },
        )
        .ok_or(FilletError::UnsupportedGeometry {
            context: "failed to convert internal shell back to external types",
        })
}

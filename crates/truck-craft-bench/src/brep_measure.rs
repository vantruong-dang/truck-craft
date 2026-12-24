//! High-accuracy B-Rep face quadrature and loop checks for `brep-bench`
//! measurement audits.
//!
//! Planar faces are integrated by Green's theorem along their boundary curves,
//! split at B-spline/NURBS knots. Curved faces whose trimmed parameter domain
//! is an axis-aligned rectangle are integrated with tensor Gauss-Legendre
//! quadrature, likewise split at surface knots. Parameter-space boundary loops
//! are also checked for clockwise orientation and vanishing enclosed area.

use truck_craft_geometry::prelude::{
    BoundedCurve, InnerSpace, ParametricCurve, ParametricSurface, SearchNearestParameter,
    SearchParameter,
};
use truck_craft_meshing::prelude::{MeshableShape, MeshedShape};
use truck_craft_modeling::*;
use truck_craft_verify::{
    MeasuredProperties, MeasurementAudit, MeasurementReference, audit_brep_measurements,
    zero_region_face_loops,
};

#[derive(Debug)]
struct FaceContribution {
    volume: f64,
    area: f64,
    moment: [f64; 3],
}

/// One parameter-space loop that encloses no positive region of its face.
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterLoopIssue {
    /// Face index in shell-major face order.
    pub face_index: usize,
    /// Boundary wire index inside the face.
    pub wire_index: usize,
    /// Signed parameter-space area of the loop.
    pub signed_area: f64,
    /// Parameter-space perimeter of the loop.
    pub perimeter: f64,
    /// Whether the face orientation matches the surface normal.
    pub face_orientation: bool,
    /// Human-readable description.
    pub detail: String,
}

fn gauss_legendre(order: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0_f64; order];
    let mut weights = vec![0.0_f64; order];
    for i in 0..order {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (order as f64 + 0.5)).cos();
        for _ in 0..64 {
            let mut p0 = 1.0_f64;
            let mut p1 = x;
            for k in 2..=order {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let dp = order as f64 * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1.0e-15 {
                break;
            }
        }
        weights[i] = 2.0
            / ((1.0 - x * x) * {
                let mut p0 = 1.0_f64;
                let mut p1 = x;
                for k in 2..=order {
                    let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                let dp = order as f64 * (x * p1 - p0) / (x * x - 1.0);
                dp * dp
            });
        nodes[i] = x;
    }
    let mut pairs: Vec<_> = nodes.into_iter().zip(weights).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    pairs.into_iter().unzip()
}

fn knot_breaks<I>(knots: I, start: f64, end: f64) -> Vec<f64>
where
    I: IntoIterator<Item = f64>,
{
    let span = (end - start).abs().max(1.0);
    let mut breaks = vec![start, end];
    for knot in knots {
        if knot.is_finite() && knot > start + 1.0e-11 * span && knot < end - 1.0e-11 * span {
            breaks.push(knot);
        }
    }
    breaks.sort_by(f64::total_cmp);
    breaks.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-11 * span);
    breaks
}

fn uniform_breaks(start: f64, end: f64, panels: usize) -> Vec<f64> {
    let panels = panels.max(1);
    (0..=panels)
        .map(|index| start + (end - start) * index as f64 / panels as f64)
        .collect()
}

fn curve2d_breaks(curve: &Curve2D, start: f64, end: f64) -> Vec<f64> {
    match curve {
        Curve2D::Line(_) => vec![start, end],
        Curve2D::BsplineCurve(curve) => {
            knot_breaks(curve.knot_vector().iter().copied(), start, end)
        }
        Curve2D::NurbsCurve(curve) => knot_breaks(curve.knot_vector().iter().copied(), start, end),
        _ => uniform_breaks(start, end, 8),
    }
}

fn curve_breaks(curve: &Curve, start: f64, end: f64) -> Vec<f64> {
    match curve {
        Curve::Line(_) => vec![start, end],
        Curve::BsplineCurve(curve) => knot_breaks(curve.knot_vector().iter().copied(), start, end),
        Curve::NurbsCurve(curve) => knot_breaks(curve.knot_vector().iter().copied(), start, end),
        Curve::ParameterCurve(curve) => curve2d_breaks(curve.curve(), start, end),
        Curve::IntersectionCurve(curve) => curve_breaks(curve.leader().as_ref(), start, end),
    }
}

fn gauss_over_intervals(
    interval_breaks: &[f64],
    nodes: &[f64],
    weights: &[f64],
    mut accumulate: impl FnMut(f64, f64),
) {
    for window in interval_breaks.windows(2) {
        let (start, end) = (window[0], window[1]);
        if !end.is_finite() || !start.is_finite() || end <= start {
            continue;
        }
        let half = 0.5 * (end - start);
        let mid = 0.5 * (start + end);
        for (&node, &weight) in nodes.iter().zip(weights.iter()) {
            accumulate(mid + half * node, half * weight);
        }
    }
}

fn curve_tangent(curve: &Curve, t: f64) -> Vector3 {
    let derivative = match curve {
        Curve::IntersectionCurve(intersection) => curve_tangent(intersection.leader().as_ref(), t),
        _ => curve.derivative(t),
    };
    if derivative.x.is_finite() && derivative.y.is_finite() && derivative.z.is_finite() {
        return derivative;
    }
    let (start, end) = curve.range_tuple();
    let (low, high) = if start <= end {
        (start, end)
    } else {
        (end, start)
    };
    let span = (high - low).abs().max(1.0);
    let step = 1.0e-6 * span;
    let a = (t - step).max(low);
    let b = (t + step).min(high);
    if b > a {
        (curve.evaluate(b) - curve.evaluate(a)) / (b - a)
    } else {
        Vector3::zero()
    }
}

fn boundary_loops(face: &Face) -> Vec<Vec<Point3>> {
    let mut loops = Vec::new();
    for wire in face.boundaries() {
        let mut points = Vec::new();
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (start, end) = curve.range_tuple();
            for step in 0..16 {
                let t = start + (end - start) * step as f64 / 16.0;
                points.push(curve.evaluate(t));
            }
        }
        if !points.is_empty() {
            loops.push(points);
        }
    }
    loops
}

fn loops_newell_vector(loops: &[Vec<Point3>]) -> Vector3 {
    let mut vector = Vector3::zero();
    for points in loops {
        for index in 0..points.len() {
            let a = points[index].to_vec();
            let b = points[(index + 1) % points.len()].to_vec();
            vector += a.cross(b);
        }
    }
    vector
}

fn loops_perimeter(loops: &[Vec<Point3>]) -> f64 {
    loops
        .iter()
        .map(|points| {
            (0..points.len())
                .map(|index| (points[(index + 1) % points.len()] - points[index]).magnitude())
                .sum::<f64>()
        })
        .sum()
}

fn loops_scale(loops: &[Vec<Point3>]) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in loops.iter().flatten() {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt()
}

fn loops_are_planar(loops: &[Vec<Point3>], normal: Vector3, scale: f64) -> bool {
    let Some(reference) = loops.first().and_then(|points| points.first()) else {
        return false;
    };
    let tolerance = 1.0e-7 * scale.max(1.0e-12);
    loops
        .iter()
        .flatten()
        .all(|point| ((*point - *reference).dot(normal)).abs() <= tolerance)
}

fn planar_contribution(
    face: &Face,
    origin: Point3,
    normal: Vector3,
    reference: Point3,
) -> FaceContribution {
    let normal = normal.normalize();
    let mut e1 = Vector3::unit_x();
    e1 = e1 - normal * e1.dot(normal);
    if e1.magnitude2() <= 1.0e-20 {
        e1 = Vector3::unit_y();
        e1 = e1 - normal * e1.dot(normal);
    }
    let e1 = e1.normalize();
    let e2 = normal.cross(e1).normalize();
    let (nodes, weights) = gauss_legendre(16);
    let mut signed_area = 0.0_f64;
    let mut first_x = 0.0_f64;
    let mut first_y = 0.0_f64;
    for wire in face.boundaries() {
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (start, end) = curve.range_tuple();
            let breaks = curve_breaks(&curve, start, end);
            gauss_over_intervals(&breaks, &nodes, &weights, |t, dt| {
                let point = curve.evaluate(t);
                let tangent = curve_tangent(&curve, t);
                let x = point.to_vec().dot(e1);
                let y = point.to_vec().dot(e2);
                let dx = tangent.dot(e1);
                let dy = tangent.dot(e2);
                signed_area += 0.5 * (x * dy - y * dx) * dt;
                first_x += 0.5 * x * x * dy * dt;
                first_y -= 0.5 * y * y * dx * dt;
            });
        }
    }
    let orientation_sign = if signed_area >= 0.0 { 1.0 } else { -1.0 };
    let area = signed_area.abs();
    let plane_offset = origin.to_vec().dot(normal);
    let first_moment = e1 * (first_x * orientation_sign)
        + e2 * (first_y * orientation_sign)
        + normal * (plane_offset * area);
    let local_offset = (origin - reference).dot(normal);
    let local_moment = (first_moment - reference.to_vec() * area) * (local_offset / 4.0);
    FaceContribution {
        volume: local_offset * area / 3.0,
        area,
        moment: [local_moment.x, local_moment.y, local_moment.z],
    }
}

fn zero_face_contribution() -> FaceContribution {
    FaceContribution {
        volume: 0.0,
        area: 0.0,
        moment: [0.0; 3],
    }
}

/// Whether the carrier surface (not merely its boundary loop) lies in the
/// plane through `origin` with unit `normal`.
fn face_surface_is_planar(surface: &Surface, origin: Point3, normal: Vector3, scale: f64) -> bool {
    let tolerance = 1.0e-7 * scale.max(1.0e-12);
    let in_plane = |point: Point3| ((point - origin).dot(normal)).abs() <= tolerance;
    match surface {
        Surface::Plane(_) => true,
        Surface::BsplineSurface(surface) => surface
            .control_points()
            .iter()
            .flat_map(|row| row.iter())
            .all(|point| in_plane(*point)),
        Surface::NurbsSurface(surface) => surface
            .control_points()
            .iter()
            .flat_map(|row| row.iter())
            .all(|point| {
                point.w.is_finite()
                    && point.w.abs() > 1.0e-12
                    && in_plane(Point3::new(
                        point.x / point.w,
                        point.y / point.w,
                        point.z / point.w,
                    ))
            }),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug)]
struct UvKnot {
    t: f64,
    u: f64,
    v: f64,
    du: f64,
    dv: f64,
}

#[derive(Clone, Debug)]
struct UvEdge {
    knots: Vec<UvKnot>,
    collapsed: bool,
}

#[derive(Clone, Debug)]
struct UvWire {
    edges: Vec<UvEdge>,
}

impl UvEdge {
    fn intersections_at_u(&self, target: f64) -> Vec<f64> {
        let mut values = Vec::new();
        if self.collapsed || self.knots.len() < 2 {
            return values;
        }
        for index in 0..self.knots.len() - 1 {
            let first = &self.knots[index];
            let second = &self.knots[index + 1];
            let low = first.u.min(second.u);
            let high = first.u.max(second.u);
            if !(low <= target && target < high) {
                continue;
            }
            if target == low {
                values.push(if first.u <= second.u {
                    first.v
                } else {
                    second.v
                });
                continue;
            }
            let mut low_t = first.t;
            let mut high_t = second.t;
            let mut low_value = first.u - target;
            for _ in 0..48 {
                let mid_t = 0.5 * (low_t + high_t);
                let value = hermite_at(first, second, mid_t).0 - target;
                if value == 0.0 {
                    low_t = mid_t;
                    high_t = mid_t;
                    break;
                }
                if (low_value < 0.0) == (value < 0.0) {
                    low_t = mid_t;
                    low_value = value;
                } else {
                    high_t = mid_t;
                }
                let tolerance = 1.0e-15 * first.t.abs().max(second.t.abs()).max(1.0);
                if (high_t - low_t).abs() <= tolerance {
                    break;
                }
            }
            let (_, v) = hermite_at(first, second, 0.5 * (low_t + high_t));
            if v.is_finite() {
                values.push(v);
            }
        }
        values
    }

    fn critical_u_values(&self, output: &mut Vec<f64>) {
        if self.collapsed || self.knots.len() < 2 {
            return;
        }
        if let Some(first) = self.knots.first() {
            output.push(first.u);
        }
        if let Some(last) = self.knots.last() {
            output.push(last.u);
        }
        for index in 0..self.knots.len() - 1 {
            let first = &self.knots[index];
            let second = &self.knots[index + 1];
            if first.du.is_finite()
                && second.du.is_finite()
                && (first.du == 0.0 || first.du * second.du < 0.0)
            {
                if first.du == 0.0 {
                    output.push(first.u);
                    continue;
                }
                let mut low_t = first.t;
                let mut high_t = second.t;
                let mut low_value = hermite_u_derivative(first, second, low_t);
                for _ in 0..48 {
                    let mid_t = 0.5 * (low_t + high_t);
                    let value = hermite_u_derivative(first, second, mid_t);
                    if value == 0.0 {
                        low_t = mid_t;
                        high_t = mid_t;
                        break;
                    }
                    if (low_value < 0.0) == (value < 0.0) {
                        low_t = mid_t;
                        low_value = value;
                    } else {
                        high_t = mid_t;
                    }
                    if (high_t - low_t).abs()
                        <= 1.0e-15_f64 * first.t.abs().max(second.t.abs()).max(1.0)
                    {
                        break;
                    }
                }
                let (u, _) = hermite_at(first, second, 0.5 * (low_t + high_t));
                if u.is_finite() {
                    output.push(u);
                }
            }
        }
    }
}

fn hermite_at(first: &UvKnot, second: &UvKnot, t: f64) -> (f64, f64) {
    let span = second.t - first.t;
    if !(span.is_finite() && span > 0.0) {
        return (first.u, first.v);
    }
    let s = ((t - first.t) / span).clamp(0.0, 1.0);
    let s2 = s * s;
    let s3 = s2 * s;
    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    let h10 = s3 - 2.0 * s2 + s;
    let h01 = -2.0 * s3 + 3.0 * s2;
    let h11 = s3 - s2;
    let u = h00 * first.u + h10 * span * first.du + h01 * second.u + h11 * span * second.du;
    let v = h00 * first.v + h10 * span * first.dv + h01 * second.v + h11 * span * second.dv;
    (u, v)
}

fn hermite_u_derivative(first: &UvKnot, second: &UvKnot, t: f64) -> f64 {
    let span = second.t - first.t;
    if !(span.is_finite() && span > 0.0) {
        return 0.0;
    }
    let s = ((t - first.t) / span).clamp(0.0, 1.0);
    let s2 = s * s;
    (6.0 * s2 - 6.0 * s) * first.u
        + (3.0 * s2 - 4.0 * s + 1.0) * span * first.du
        + (-6.0 * s2 + 6.0 * s) * second.u
        + (3.0 * s2 - 2.0 * s) * span * second.du
}

const UV_EDGE_SAMPLES: usize = 384;

fn surface_condition_at(surface: &Surface, point: Point3) -> f64 {
    let Some(uv) = surface
        .search_parameter(point, None, 256)
        .and_then(|uv| valid_surface_uv(surface, uv))
        .or_else(|| {
            surface
                .search_nearest_parameter(point, None, 256)
                .and_then(|uv| valid_surface_uv(surface, uv))
        })
    else {
        return 0.0;
    };
    let jacobian = surface
        .derivative_u(uv.0, uv.1)
        .cross(surface.derivative_v(uv.0, uv.1))
        .magnitude();
    if jacobian.is_finite() && jacobian > 0.0 {
        jacobian
    } else {
        0.0
    }
}

fn build_uv_edge(
    surface: &Surface,
    curve: &Curve,
    start: f64,
    end: f64,
    scale: f64,
    periods: (Option<f64>, Option<f64>),
) -> Option<UvEdge> {
    let (low, high) = if start <= end {
        (start, end)
    } else {
        (end, start)
    };
    if !(low.is_finite() && high.is_finite() && high > low) {
        return None;
    }
    let first_point = curve.evaluate(low);
    let mut extent = 0.0_f64;
    for step in 1..=4 {
        let t = low + (high - low) * step as f64 / 4.0;
        extent = extent.max((curve.evaluate(t) - first_point).magnitude());
    }
    if extent <= 1.0e-9 * scale.max(1.0e-12) {
        return Some(UvEdge {
            knots: Vec::new(),
            collapsed: true,
        });
    }
    let breaks = curve_breaks(curve, low, high);
    let spans = breaks.len().saturating_sub(1).max(1);
    let per_span = (UV_EDGE_SAMPLES / spans).clamp(12, 96);
    let start_point = curve.evaluate(low);
    let end_point = curve.evaluate(high);
    let reverse = surface_condition_at(surface, start_point)
        < 0.25 * surface_condition_at(surface, end_point);
    let mut times = Vec::new();
    for (span_index, window) in breaks.windows(2).enumerate() {
        let (start_t, end_t) = (window[0], window[1]);
        if !(end_t.is_finite() && start_t.is_finite() && end_t > start_t) {
            continue;
        }
        let first_step = usize::from(span_index > 0);
        for step in first_step..=per_span {
            times.push(start_t + (end_t - start_t) * step as f64 / per_span as f64);
        }
    }
    if reverse {
        times.reverse();
    }
    let mut knots: Vec<UvKnot> = Vec::new();
    let mut hint: Option<(f64, f64)> = None;
    let mut previous: Option<(f64, f64)> = None;
    for t in times {
        let point = curve.evaluate(t);
        let Some(mut uv) = surface
            .search_parameter(point, hint, 64)
            .and_then(|uv| valid_surface_uv(surface, uv))
            .or_else(|| {
                surface
                    .search_parameter(point, None, 256)
                    .and_then(|uv| valid_surface_uv(surface, uv))
            })
            .or_else(|| {
                surface
                    .search_nearest_parameter(point, hint, 64)
                    .and_then(|uv| valid_surface_uv(surface, uv))
            })
            .or_else(|| {
                surface
                    .search_nearest_parameter(point, None, 256)
                    .and_then(|uv| valid_surface_uv(surface, uv))
            })
        else {
            knots.push(UvKnot {
                t,
                u: f64::NAN,
                v: f64::NAN,
                du: 0.0,
                dv: 0.0,
            });
            continue;
        };
        if let Some((previous_u, previous_v)) = previous {
            if let Some(period) = periods.0 {
                uv.0 -= period * ((uv.0 - previous_u) / period).round();
            }
            if let Some(period) = periods.1 {
                uv.1 -= period * ((uv.1 - previous_v) / period).round();
            }
        }
        if let Some(((natural_umin, natural_umax), (natural_vmin, natural_vmax))) =
            surface_parameter_bounds(surface)
        {
            if periods.0.is_none() {
                uv.0 = uv.0.clamp(natural_umin, natural_umax);
            }
            if periods.1.is_none() {
                uv.1 = uv.1.clamp(natural_vmin, natural_vmax);
            }
        }
        previous = Some(uv);
        hint = Some(uv);
        knots.push(UvKnot {
            t,
            u: uv.0,
            v: uv.1,
            du: 0.0,
            dv: 0.0,
        });
    }
    if reverse {
        knots.reverse();
    }
    let valid: Vec<usize> = (0..knots.len())
        .filter(|&index| knots[index].u.is_finite() && knots[index].v.is_finite())
        .collect();
    if valid.len() < 2 {
        return None;
    }
    for index in 0..knots.len() {
        if knots[index].u.is_finite() && knots[index].v.is_finite() {
            continue;
        }
        let position = valid.partition_point(|&valid_index| valid_index < index);
        let (first, second) = if position == 0 {
            (valid[0], valid[1])
        } else if position == valid.len() {
            (valid[valid.len() - 2], valid[valid.len() - 1])
        } else {
            (valid[position - 1], valid[position])
        };
        let t_first = knots[first].t;
        let t_second = knots[second].t;
        let span = t_second - t_first;
        if !(span.is_finite() && span > 0.0) {
            return None;
        }
        let ratio = (knots[index].t - t_first) / span;
        knots[index].u = knots[first].u + (knots[second].u - knots[first].u) * ratio;
        knots[index].v = knots[first].v + (knots[second].v - knots[first].v) * ratio;
        if let Some(((natural_umin, natural_umax), (natural_vmin, natural_vmax))) =
            surface_parameter_bounds(surface)
        {
            if periods.0.is_none() {
                knots[index].u = knots[index].u.clamp(natural_umin, natural_umax);
            }
            if periods.1.is_none() {
                knots[index].v = knots[index].v.clamp(natural_vmin, natural_vmax);
            }
        }
    }
    let knot_count = knots.len();
    for index in 0..knot_count {
        let (du, dv) = if index == 0 {
            let dt = knots[1].t - knots[0].t;
            if dt > 0.0 {
                (
                    (knots[1].u - knots[0].u) / dt,
                    (knots[1].v - knots[0].v) / dt,
                )
            } else {
                (0.0, 0.0)
            }
        } else if index + 1 == knot_count {
            let dt = knots[index].t - knots[index - 1].t;
            if dt > 0.0 {
                (
                    (knots[index].u - knots[index - 1].u) / dt,
                    (knots[index].v - knots[index - 1].v) / dt,
                )
            } else {
                (0.0, 0.0)
            }
        } else {
            let previous = knots[index - 1];
            let current = knots[index];
            let next = knots[index + 1];
            let dt_previous = current.t - previous.t;
            let dt_next = next.t - current.t;
            let total = next.t - previous.t;
            if dt_previous > 0.0 && dt_next > 0.0 && total > 0.0 {
                let slope_previous = (current.u - previous.u) / dt_previous;
                let slope_next = (next.u - current.u) / dt_next;
                let du = (slope_previous * dt_next + slope_next * dt_previous) / total;
                let slope_previous_v = (current.v - previous.v) / dt_previous;
                let slope_next_v = (next.v - current.v) / dt_next;
                let dv = (slope_previous_v * dt_next + slope_next_v * dt_previous) / total;
                (du, dv)
            } else {
                (0.0, 0.0)
            }
        };
        knots[index].du = du;
        knots[index].dv = dv;
    }
    Some(UvEdge {
        knots,
        collapsed: false,
    })
}

fn face_uv_wires(face: &Face, surface: &Surface, scale: f64) -> Option<Vec<UvWire>> {
    let periods = (surface.period_u(), surface.period_v());
    let closure_tolerance = 1.0e-5 * scale.max(1.0e-12);
    let mut wires = Vec::new();
    for wire in face.boundaries() {
        let mut edges = Vec::new();
        let mut previous_end: Option<(f64, f64)> = None;
        let mut wire_start: Option<(f64, f64)> = None;
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (start, end) = curve.range_tuple();
            let mut uv_edge = build_uv_edge(surface, &curve, start, end, scale, periods)?;
            if !uv_edge.collapsed {
                if let Some((previous_u, previous_v)) = previous_end {
                    if let Some(first) = uv_edge.knots.first().copied() {
                        let shift_u = periods.0.map_or(0.0, |period| {
                            period * ((previous_u - first.u) / period).round()
                        });
                        let shift_v = periods.1.map_or(0.0, |period| {
                            period * ((previous_v - first.v) / period).round()
                        });
                        for knot in &mut uv_edge.knots {
                            knot.u += shift_u;
                            knot.v += shift_v;
                        }
                        if let Some(knot) = uv_edge.knots.first_mut() {
                            knot.u = previous_u;
                            knot.v = previous_v;
                        }
                    }
                } else if let Some(first) = uv_edge.knots.first().copied() {
                    wire_start = Some((first.u, first.v));
                }
                previous_end = uv_edge.knots.last().map(|knot| (knot.u, knot.v));
            }
            edges.push(uv_edge);
        }
        if let (Some((start_u, start_v)), Some(last_edge)) = (
            wire_start,
            edges.iter_mut().rev().find(|edge| !edge.collapsed),
        ) && let Some(last) = last_edge.knots.last_mut()
        {
            let shift_u = periods
                .0
                .map_or(0.0, |period| period * ((start_u - last.u) / period).round());
            let shift_v = periods
                .1
                .map_or(0.0, |period| period * ((start_v - last.v) / period).round());
            if (start_u - (last.u + shift_u)).abs() <= closure_tolerance
                && (start_v - (last.v + shift_v)).abs() <= closure_tolerance
            {
                let delta_u = start_u - last.u;
                let delta_v = start_v - last.v;
                let knot_count = last_edge.knots.len().max(1) as f64;
                for (index, knot) in last_edge.knots.iter_mut().enumerate() {
                    let ratio = (index + 1) as f64 / knot_count;
                    knot.u += delta_u * ratio;
                    knot.v += delta_v * ratio;
                }
            }
        }
        if edges.iter().any(|edge| !edge.collapsed) {
            wires.push(UvWire { edges });
        }
    }
    (!wires.is_empty()).then_some(wires)
}

fn sample_side_degenerate(
    surface: &Surface,
    side: usize,
    rect: (f64, f64, f64, f64),
    scale: f64,
) -> bool {
    let (umin, umax, vmin, vmax) = rect;
    let first = match side {
        0 => surface.evaluate(umin, vmin),
        1 => surface.evaluate(umax, vmin),
        2 => surface.evaluate(umin, vmin),
        _ => surface.evaluate(umin, vmax),
    };
    let tolerance = 1.0e-8 * scale.max(1.0e-12);
    (1..=8).all(|step| {
        let ratio = step as f64 / 8.0;
        let point = match side {
            0 => surface.evaluate(umin, vmin + (vmax - vmin) * ratio),
            1 => surface.evaluate(umax, vmin + (vmax - vmin) * ratio),
            2 => surface.evaluate(umin + (umax - umin) * ratio, vmin),
            _ => surface.evaluate(umin + (umax - umin) * ratio, vmax),
        };
        (point - first).magnitude() <= tolerance
    })
}

fn surface_parameter_bounds(surface: &Surface) -> Option<((f64, f64), (f64, f64))> {
    match surface {
        Surface::BsplineSurface(surface) => {
            let ku = surface.knot_vector_u();
            let kv = surface.knot_vector_v();
            let (u0, u1) = (*ku.first()?, *ku.last()?);
            let (v0, v1) = (*kv.first()?, *kv.last()?);
            (u0.is_finite()
                && u1.is_finite()
                && v0.is_finite()
                && v1.is_finite()
                && u1 > u0
                && v1 > v0)
                .then_some(((u0, u1), (v0, v1)))
        }
        Surface::NurbsSurface(surface) => {
            let ku = surface.knot_vector_u();
            let kv = surface.knot_vector_v();
            let (u0, u1) = (*ku.first()?, *ku.last()?);
            let (v0, v1) = (*kv.first()?, *kv.last()?);
            (u0.is_finite()
                && u1.is_finite()
                && v0.is_finite()
                && v1.is_finite()
                && u1 > u0
                && v1 > v0)
                .then_some(((u0, u1), (v0, v1)))
        }
        _ => None,
    }
}

fn surface_axis_breaks(surface: &Surface, u_axis: bool) -> Vec<f64> {
    match surface {
        Surface::BsplineSurface(surface) => {
            if u_axis {
                surface.knot_vector_u().iter().copied().collect()
            } else {
                surface.knot_vector_v().iter().copied().collect()
            }
        }
        Surface::NurbsSurface(surface) => {
            if u_axis {
                surface.knot_vector_u().iter().copied().collect()
            } else {
                surface.knot_vector_v().iter().copied().collect()
            }
        }
        _ => Vec::new(),
    }
}

fn valid_surface_uv(surface: &Surface, uv: (f64, f64)) -> Option<(f64, f64)> {
    if !(uv.0.is_finite() && uv.1.is_finite()) {
        return None;
    }
    if let Some(((umin, umax), (vmin, vmax))) = surface_parameter_bounds(surface) {
        let u_margin = (umax - umin).max(1.0e-12) * 0.5;
        let v_margin = (vmax - vmin).max(1.0e-12) * 0.5;
        if uv.0 < umin - u_margin
            || uv.0 > umax + u_margin
            || uv.1 < vmin - v_margin
            || uv.1 > vmax + v_margin
        {
            return None;
        }
    }
    Some(uv)
}

fn face_untrimmed_rectangle(
    surface: &Surface,
    wires: &[UvWire],
    scale: f64,
) -> Option<(f64, f64, f64, f64)> {
    let mut umin = f64::INFINITY;
    let mut umax = f64::NEG_INFINITY;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut samples = 0usize;
    for wire in wires {
        for edge in &wire.edges {
            if edge.collapsed {
                continue;
            }
            for knot in &edge.knots {
                if !(knot.u.is_finite() && knot.v.is_finite()) {
                    return None;
                }
                umin = umin.min(knot.u);
                umax = umax.max(knot.u);
                vmin = vmin.min(knot.v);
                vmax = vmax.max(knot.v);
                samples += 1;
            }
        }
    }
    if samples < 4 || !(umax > umin && vmax > vmin) {
        return None;
    }
    let mut rect = (umin, umax, vmin, vmax);
    let span = (umax - umin).max(vmax - vmin).max(1.0e-12);
    let snap_tolerance = 2.0e-4 * span;
    let snap_axis = |value: &mut f64, u_axis: bool| {
        let mut candidates = surface_axis_breaks(surface, u_axis);
        if let Some(((natural_umin, natural_umax), (natural_vmin, natural_vmax))) =
            surface_parameter_bounds(surface)
        {
            if u_axis {
                candidates.extend([natural_umin, natural_umax]);
            } else {
                candidates.extend([natural_vmin, natural_vmax]);
            }
        }
        if let Some(nearest) = candidates
            .into_iter()
            .filter(|candidate| candidate.is_finite())
            .min_by(|left, right| (*value - *left).abs().total_cmp(&(*value - *right).abs()))
            && (*value - nearest).abs() <= snap_tolerance
        {
            *value = nearest;
        }
    };
    snap_axis(&mut rect.0, true);
    snap_axis(&mut rect.1, true);
    snap_axis(&mut rect.2, false);
    snap_axis(&mut rect.3, false);
    let (umin, umax, vmin, vmax) = rect;
    let tolerance = 2.0e-4 * span;
    for wire in wires {
        for edge in &wire.edges {
            if edge.collapsed {
                continue;
            }
            for knot in &edge.knots {
                let du = (knot.u - umin).abs().min((knot.u - umax).abs());
                let dv = (knot.v - vmin).abs().min((knot.v - vmax).abs());
                if du > tolerance && dv > tolerance {
                    return None;
                }
            }
        }
    }
    for side in 0..4 {
        if sample_side_degenerate(surface, side, rect, scale) {
            continue;
        }
        let (side_length, aligned) = match side {
            0 | 1 => (vmax - vmin, if side == 0 { umin } else { umax }),
            _ => (umax - umin, if side == 2 { vmin } else { vmax }),
        };
        let mut intervals: Vec<(f64, f64)> = Vec::new();
        for wire in wires {
            for edge in &wire.edges {
                if edge.collapsed {
                    continue;
                }
                for window in edge.knots.windows(2) {
                    let (first, second) = (&window[0], &window[1]);
                    let on_side = |knot: &UvKnot| match side {
                        0 | 1 => (knot.u - aligned).abs() <= tolerance,
                        _ => (knot.v - aligned).abs() <= tolerance,
                    };
                    if on_side(first) && on_side(second) {
                        let a = if side < 2 { first.v } else { first.u };
                        let b = if side < 2 { second.v } else { second.u };
                        intervals.push((a.min(b), a.max(b)));
                    }
                }
            }
        }
        intervals.sort_by(|left, right| left.0.total_cmp(&right.0));
        let mut covered = 0.0_f64;
        let mut current_start: Option<f64> = None;
        let mut current_end = 0.0_f64;
        for (start, end) in intervals {
            if let Some(open_start) = current_start {
                if start <= current_end {
                    current_end = current_end.max(end);
                    continue;
                }
                covered += (current_end - open_start).max(0.0);
            }
            current_start = Some(start);
            current_end = end;
        }
        if let Some(open_start) = current_start {
            covered += (current_end - open_start).max(0.0);
        }
        if side_length <= 0.0 || covered < 0.995 * side_length {
            return None;
        }
    }
    Some(rect)
}

fn surface_breaks(
    surface: &Surface,
    umin: f64,
    umax: f64,
    vmin: f64,
    vmax: f64,
) -> (Vec<f64>, Vec<f64>) {
    match surface {
        Surface::BsplineSurface(surface) => (
            knot_breaks(surface.knot_vector_u().iter().copied(), umin, umax),
            knot_breaks(surface.knot_vector_v().iter().copied(), vmin, vmax),
        ),
        Surface::NurbsSurface(surface) => (
            knot_breaks(surface.knot_vector_u().iter().copied(), umin, umax),
            knot_breaks(surface.knot_vector_v().iter().copied(), vmin, vmax),
        ),
        _ => (uniform_breaks(umin, umax, 8), uniform_breaks(vmin, vmax, 8)),
    }
}

fn rectangular_face(
    face: &Face,
    surface: &Surface,
    rect: (f64, f64, f64, f64),
    reference: Point3,
) -> Option<FaceContribution> {
    let (umin, umax, vmin, vmax) = rect;
    let (u_breaks, v_breaks) = surface_breaks(surface, umin, umax, vmin, vmax);
    let (nodes, weights) = gauss_legendre(32);
    let sign = if face.orientation() { 1.0 } else { -1.0 };
    let mut volume = 0.0_f64;
    let mut area = 0.0_f64;
    let mut moment = [0.0_f64; 3];
    for u_window in u_breaks.windows(2) {
        let (ua, ub) = (u_window[0], u_window[1]);
        if !ub.is_finite() || !ua.is_finite() || ub <= ua {
            continue;
        }
        let half_u = 0.5 * (ub - ua);
        let mid_u = 0.5 * (ua + ub);
        for (iu, &node_u) in nodes.iter().enumerate() {
            let u = mid_u + half_u * node_u;
            let weight_u = half_u * weights[iu];
            for v_window in v_breaks.windows(2) {
                let (va, vb) = (v_window[0], v_window[1]);
                if !vb.is_finite() || !va.is_finite() || vb <= va {
                    continue;
                }
                let half_v = 0.5 * (vb - va);
                let mid_v = 0.5 * (va + vb);
                for (iv, &node_v) in nodes.iter().enumerate() {
                    let v = mid_v + half_v * node_v;
                    let weight = weight_u * half_v * weights[iv];
                    let point = surface.evaluate(u, v);
                    let du = surface.derivative_u(u, v);
                    let dv = surface.derivative_v(u, v);
                    let mut cross = du.cross(dv);
                    cross *= sign;
                    area += cross.magnitude() * weight;
                    let y = point - reference;
                    let offset = y.dot(cross);
                    volume += offset * weight / 3.0;
                    let moment_weight = offset * weight / 4.0;
                    moment[0] += y.x * moment_weight;
                    moment[1] += y.y * moment_weight;
                    moment[2] += y.z * moment_weight;
                }
            }
        }
    }
    Some(FaceContribution {
        volume,
        area,
        moment,
    })
}

fn trimmed_face_contribution(
    face: &Face,
    surface: &Surface,
    wires: &[UvWire],
    reference: Point3,
) -> Option<FaceContribution> {
    let edges: Vec<&UvEdge> = wires
        .iter()
        .flat_map(|wire| wire.edges.iter())
        .filter(|edge| !edge.collapsed && edge.knots.len() >= 2)
        .collect();
    if edges.is_empty() {
        return None;
    }
    let mut critical = Vec::new();
    for edge in &edges {
        edge.critical_u_values(&mut critical);
    }
    critical.retain(|value| value.is_finite());
    let surface_knots_u: Vec<f64> = match surface {
        Surface::BsplineSurface(surface) => surface.knot_vector_u().iter().copied().collect(),
        Surface::NurbsSurface(surface) => surface.knot_vector_u().iter().copied().collect(),
        _ => Vec::new(),
    };
    if let (Some(low), Some(high)) = (
        critical.iter().copied().reduce(f64::min),
        critical.iter().copied().reduce(f64::max),
    ) {
        let margin = (high - low).abs().max(1.0e-12) * 1.0e-9;
        critical.extend(
            surface_knots_u
                .into_iter()
                .filter(|knot| knot.is_finite() && *knot > low + margin && *knot < high - margin),
        );
    }
    critical.sort_by(f64::total_cmp);
    let mut breaks: Vec<f64> = Vec::new();
    if let (Some(first), Some(last)) = (critical.first().copied(), critical.last().copied()) {
        let span = (last - first).max(1.0e-12);
        let tolerance = 1.0e-9 * span;
        for value in critical {
            if breaks
                .last()
                .is_none_or(|previous: &f64| (value - *previous).abs() > tolerance)
            {
                breaks.push(value);
            }
        }
    }
    if breaks.len() < 2 {
        return None;
    }
    let (u_nodes, u_weights) = gauss_legendre(32);
    let (v_nodes, v_weights) = gauss_legendre(24);
    let sign = if face.orientation() { 1.0 } else { -1.0 };
    let mut volume = 0.0_f64;
    let mut area = 0.0_f64;
    let mut moment = [0.0_f64; 3];
    for window in breaks.windows(2) {
        let (ua, ub) = (window[0], window[1]);
        if ub <= ua {
            continue;
        }
        let mid_u = 0.5 * (ua + ub);
        let half_u = 0.5 * (ub - ua);
        for (&node_u, &weight_u) in u_nodes.iter().zip(u_weights.iter()) {
            let phi = 0.5 * std::f64::consts::PI * (node_u + 1.0);
            let u = mid_u - half_u * phi.cos();
            let jacobian_u = half_u * phi.sin() * (0.5 * std::f64::consts::PI) * weight_u;
            if !(jacobian_u.is_finite() && jacobian_u > 0.0) {
                continue;
            }
            let mut crossings = Vec::new();
            for edge in &edges {
                crossings.extend(edge.intersections_at_u(u));
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(f64::total_cmp);
            if crossings.len() % 2 != 0 {
                return None;
            }
            for pair in crossings.as_chunks::<2>().0 {
                let (vmin, vmax) = (pair[0], pair[1]);
                if vmax <= vmin {
                    continue;
                }
                let v_breaks = match surface {
                    Surface::BsplineSurface(surface) => {
                        knot_breaks(surface.knot_vector_v().iter().copied(), vmin, vmax)
                    }
                    Surface::NurbsSurface(surface) => {
                        knot_breaks(surface.knot_vector_v().iter().copied(), vmin, vmax)
                    }
                    _ => vec![vmin, vmax],
                };
                for v_window in v_breaks.windows(2) {
                    let (va, vb) = (v_window[0], v_window[1]);
                    if vb <= va {
                        continue;
                    }
                    let mid_v = 0.5 * (va + vb);
                    let half_v = 0.5 * (vb - va);
                    for (&node_v, &weight_v) in v_nodes.iter().zip(v_weights.iter()) {
                        let v = mid_v + half_v * node_v;
                        let weight = jacobian_u * half_v * weight_v;
                        let point = surface.evaluate(u, v);
                        let du = surface.derivative_u(u, v);
                        let dv = surface.derivative_v(u, v);
                        let mut cross = du.cross(dv);
                        cross *= sign;
                        area += cross.magnitude() * weight;
                        let y = point - reference;
                        let offset = y.dot(cross);
                        volume += offset * weight / 3.0;
                        let moment_weight = offset * weight / 4.0;
                        moment[0] += y.x * moment_weight;
                        moment[1] += y.y * moment_weight;
                        moment[2] += y.z * moment_weight;
                    }
                }
            }
        }
    }
    Some(FaceContribution {
        volume,
        area,
        moment,
    })
}

fn solid_reference(solid: &Solid) -> Option<Point3> {
    let mut sum = Vector3::zero();
    let mut count = 0usize;
    for vertex in solid.vertex_iter() {
        let point = vertex.point();
        if point.x.is_finite() && point.y.is_finite() && point.z.is_finite() {
            sum += point.to_vec();
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let scale = count as f64;
    Some(Point3::new(sum.x / scale, sum.y / scale, sum.z / scale))
}

/// Measures a solid from its B-Rep faces, or returns `None` when a face needs
/// a trimmed curved quadrature that could not be completed.
pub fn measure_brep_solid(solid: &Solid) -> Option<MeasuredProperties> {
    let reference = solid_reference(solid)?;
    let mut volume = 0.0_f64;
    let mut area = 0.0_f64;
    let mut moment = [0.0_f64; 3];
    for face in solid.face_iter() {
        let loops = boundary_loops(face);
        let newell = loops_newell_vector(&loops);
        let perimeter = loops_perimeter(&loops);
        let scale = loops_scale(&loops);
        let area_magnitude = 0.5 * newell.magnitude();
        if !(area_magnitude.is_finite() && perimeter.is_finite() && scale.is_finite()) {
            return None;
        }
        let contribution = if area_magnitude <= 1.0e-12 * perimeter.max(1.0e-12).powi(2) {
            zero_face_contribution()
        } else {
            let normal = newell.normalize();
            let origin = loops.iter().flatten().next().copied()?;
            let surface = face.surface();
            if face_surface_is_planar(&surface, origin, normal, scale)
                && loops_are_planar(&loops, normal, scale)
            {
                planar_contribution(face, origin, normal, reference)
            } else {
                let wires = face_uv_wires(face, &surface, scale)?;
                if let Some(rect) = face_untrimmed_rectangle(&surface, &wires, scale) {
                    rectangular_face(face, &surface, rect, reference)?
                } else {
                    trimmed_face_contribution(face, &surface, &wires, reference)?
                }
            }
        };
        volume += contribution.volume;
        area += contribution.area;
        for axis in 0..3 {
            moment[axis] += contribution.moment[axis];
        }
    }
    if !(volume.is_finite() && volume.abs() > f64::MIN_POSITIVE && area.is_finite()) {
        return None;
    }
    Some(MeasuredProperties {
        volume,
        surface_area: area,
        centroid: [
            reference.x + moment[0] / volume,
            reference.y + moment[1] / volume,
            reference.z + moment[2] / volume,
        ],
    })
}

/// Finds parameter-space boundary loops that run clockwise about the surface
/// normal or enclose no measurable region.
pub fn parameter_space_zero_region_loops(solid: &Solid) -> Vec<ParameterLoopIssue> {
    let mut issues = Vec::new();
    for (face_index, face) in solid.face_iter().enumerate() {
        let surface = face.surface();
        let mut wires = Vec::new();
        for (wire_index, wire) in face.boundaries().iter().enumerate() {
            let mut points = Vec::new();
            let mut hint = None;
            for edge in wire.iter() {
                let curve = edge.oriented_curve();
                let (start, end) = curve.range_tuple();
                for step in 0..24 {
                    let t = start + (end - start) * step as f64 / 24.0;
                    let point = curve.evaluate(t);
                    let uv = surface
                        .search_parameter(point, hint, 256)
                        .or_else(|| surface.search_parameter(point, None, 1024));
                    if let Some((u, v)) = uv {
                        hint = Some((u, v));
                        points.push((u, v));
                    }
                }
            }
            if points.len() < 3 {
                continue;
            }
            let mut signed_area = 0.0_f64;
            let mut perimeter = 0.0_f64;
            for index in 0..points.len() {
                let (u0, v0) = points[index];
                let (u1, v1) = points[(index + 1) % points.len()];
                signed_area += 0.5 * (u0 * v1 - u1 * v0);
                perimeter += ((u1 - u0).powi(2) + (v1 - v0).powi(2)).sqrt();
            }
            wires.push((wire_index, signed_area, perimeter));
        }
        let Some(&(outer_wire, outer_area, outer_perimeter)) =
            wires.iter().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        else {
            continue;
        };
        let region_scale = (outer_perimeter * outer_perimeter).max(1.0e-18);
        let expected_sign = if face.orientation() { 1.0 } else { -1.0 };
        let oriented_area = outer_area * expected_sign;
        if oriented_area < -1.0e-9 * region_scale {
            issues.push(ParameterLoopIssue {
                face_index,
                wire_index: outer_wire,
                signed_area: outer_area,
                perimeter: outer_perimeter,
                face_orientation: face.orientation(),
                detail: "outer boundary loop runs counter to the face orientation in surface parameter space (zero-region face loop)".to_owned(),
            });
        } else if outer_area.abs() <= 1.0e-10 * region_scale {
            issues.push(ParameterLoopIssue {
                face_index,
                wire_index: outer_wire,
                signed_area: outer_area,
                perimeter: outer_perimeter,
                face_orientation: face.orientation(),
                detail: "outer boundary loop encloses zero area in surface parameter space (zero-region face loop)".to_owned(),
            });
        }
    }
    issues
}

/// Audits a solid against analytic reference measures at the `brep-bench`
/// relative tolerance, including zero-region loop checks on the B-Rep.
pub fn audit_solid_measurements(
    solid: &Solid,
    reference: &MeasurementReference,
    tolerance: f64,
) -> MeasurementAudit {
    let face_count = solid.face_iter().count();
    let zero_area_face_count = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        truck_craft_verify::zero_area_face_count(solid.boundaries(), 8)
    }))
    .unwrap_or(0);
    let triangle_count = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::check::time_phase(crate::check::PhaseKind::Tess, || {
            solid
                .triangulation(0.01)
                .to_polygon()
                .faces()
                .triangle_iter()
                .count()
        })
    }))
    .ok();
    crate::check::record_solid_metrics_parts(face_count, triangle_count, zero_area_face_count);
    let mut audit = match measure_brep_solid(solid) {
        Some(measured) => {
            audit_brep_measurements(solid.boundaries(), &measured, reference, tolerance, 16)
        }
        None => {
            let loops = zero_region_face_loops(solid.boundaries(), 16);
            let mut failures =
                vec!["B-Rep measurement could not integrate a trimmed curved face".to_owned()];
            for item in &loops {
                failures.push(format!(
                    "zero-region face loop: face {} wire {} (area {:.3e}, perimeter {:.3e})",
                    item.face_index, item.wire_index, item.area, item.perimeter
                ));
            }
            MeasurementAudit {
                measured: None,
                tolerance,
                volume_relative_error: None,
                surface_area_relative_error: None,
                centroid_relative_error: None,
                zero_region_face_loops: loops.len(),
                failures,
                passed: false,
            }
        }
    };
    let parameter_issues = parameter_space_zero_region_loops(solid);
    if !parameter_issues.is_empty() {
        let mut flagged = audit.zero_region_face_loops;
        for issue in parameter_issues {
            flagged += 1;
            audit.failures.push(format!(
                "zero-region face loop (parameter space): face {} wire {} signed area {:.6e}, perimeter {:.6e}: {}",
                issue.face_index, issue.wire_index, issue.signed_area, issue.perimeter, issue.detail
            ));
        }
        audit.zero_region_face_loops = flagged;
        audit.passed = false;
    }
    audit
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::cuboid;
    use truck_craft_verify::STEP_MEASUREMENT_TOLERANCE;

    #[test]
    fn planar_box_measure_is_exact() {
        let cube = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let measured = measure_brep_solid(&cube).expect("cube measured");
        assert!((measured.volume - 1000.0).abs() < 1.0e-9, "{measured:?}");
        assert!(
            (measured.surface_area - 600.0).abs() < 1.0e-9,
            "{measured:?}"
        );
        assert!((measured.centroid[0] - 5.0).abs() < 1.0e-9, "{measured:?}");
        assert!((measured.centroid[1] - 5.0).abs() < 1.0e-9, "{measured:?}");
        assert!((measured.centroid[2] - 5.0).abs() < 1.0e-9, "{measured:?}");
    }

    fn relative_error(actual: f64, expected: f64) -> f64 {
        (actual - expected).abs() / expected.abs().max(1.0e-300)
    }

    fn two_balls_lens(offset: [f64; 3], outer_radius: f64, inner_radius: f64) -> (Solid, f64, f64) {
        use crate::cases::suite_i::{v011_boolean_tolerance, v011_sphere};
        use crate::check::boolean_and;
        let outer = v011_sphere([0.0, 0.0, 0.0], outer_radius).expect("outer sphere");
        let inner = v011_sphere(offset, inner_radius).expect("inner sphere");
        let tolerance = v011_boolean_tolerance(&outer, &inner);
        let solid = boolean_and(&outer, &inner, tolerance).expect("lens intersection");
        let distance =
            (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
        let t = (distance * distance + outer_radius * outer_radius - inner_radius * inner_radius)
            / (2.0 * distance.max(1.0e-12));
        let h1 = (outer_radius - t).clamp(0.0, 2.0 * outer_radius);
        let h2 = (inner_radius - (distance - t)).clamp(0.0, 2.0 * inner_radius);
        let volume = std::f64::consts::PI * h1 * h1 * (3.0 * outer_radius - h1) / 3.0
            + std::f64::consts::PI * h2 * h2 * (3.0 * inner_radius - h2) / 3.0;
        let area = 2.0 * std::f64::consts::PI * outer_radius * h1
            + 2.0 * std::f64::consts::PI * inner_radius * h2;
        (solid, volume, area)
    }

    #[test]
    fn two_sphere_lens_matches_analytic_caps() {
        let (solid, volume, area) =
            two_balls_lens([-8.810_344, 0.249_710_436_1, 0.191_082_142_2], 5.511, 3.317);
        let measured = measure_brep_solid(&solid).expect("lens measured");
        assert!(
            measured.volume > 0.0,
            "lens volume must be positive: {measured:?}"
        );
        assert!(
            relative_error(measured.volume, volume) <= 1.0e-4,
            "lens volume {:.12} vs analytic {volume:.12} (relative {:.3e})",
            measured.volume,
            relative_error(measured.volume, volume)
        );
        assert!(
            relative_error(measured.surface_area, area) <= 1.0e-4,
            "lens area {:.12} vs analytic {area:.12} (relative {:.3e})",
            measured.surface_area,
            relative_error(measured.surface_area, area)
        );
        let reloaded = crate::check::step_roundtrip_clean("brep_measure_lens_roundtrip", &solid)
            .expect("lens STEP round-trip");
        let reloaded_measured = measure_brep_solid(&reloaded).expect("reloaded lens measured");
        assert!(
            relative_error(reloaded_measured.volume, volume) <= 1.0e-4,
            "reloaded lens volume {:.12} vs analytic {volume:.12} (relative {:.3e})",
            reloaded_measured.volume,
            relative_error(reloaded_measured.volume, volume)
        );
        assert!(
            relative_error(reloaded_measured.surface_area, area) <= 1.0e-4,
            "reloaded lens area {:.12} vs analytic {area:.12} (relative {:.3e})",
            reloaded_measured.surface_area,
            relative_error(reloaded_measured.surface_area, area)
        );
    }

    #[test]
    fn oblique_cylinder_cut_matches_analytic_volume_and_area() {
        use crate::cases::suite_i::{v011_boolean_tolerance, v011_cylinder};
        use crate::check::{boolean_difference, cuboid};
        let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let tilt_deg = 18.0_f64;
        let radius = 1.926_118_566_f64;
        let height = 10.0_f64;
        let tilt = tilt_deg.to_radians();
        let turn = std::f64::consts::FRAC_PI_2;
        let axis = [tilt.sin() * turn.cos(), tilt.sin() * turn.sin(), tilt.cos()];
        let length = 2.0 * ((height / 2.0 + radius * tilt.sin()) / tilt.cos() + 1.0);
        let center = [5.0_f64, 5.0, height / 2.0];
        let origin = [
            center[0] - axis[0] * length / 2.0,
            center[1] - axis[1] * length / 2.0,
            center[2] - axis[2] * length / 2.0,
        ];
        let drill = v011_cylinder(origin, axis, radius, length).expect("tilted drill");
        let tolerance = v011_boolean_tolerance(&block, &drill);
        let solid = boolean_difference(&block, &drill, tolerance).expect("oblique cut");
        let cos_tilt = tilt.cos();
        let volume = 1000.0 - std::f64::consts::PI * radius * radius * height / cos_tilt;
        let area = 600.0 - 2.0 * std::f64::consts::PI * radius * radius / cos_tilt
            + 2.0 * std::f64::consts::PI * radius * height / cos_tilt;
        let measured = measure_brep_solid(&solid).expect("oblique cut measured");
        assert!(measured.volume > 0.0, "oblique cut volume: {measured:?}");
        assert!(
            relative_error(measured.volume, volume) <= 1.0e-4,
            "oblique volume {:.12} vs analytic {volume:.12} (relative {:.3e})",
            measured.volume,
            relative_error(measured.volume, volume)
        );
        assert!(
            relative_error(measured.surface_area, area) <= 1.0e-4,
            "oblique area {:.12} vs analytic {area:.12} (relative {:.3e})",
            measured.surface_area,
            relative_error(measured.surface_area, area)
        );
    }

    #[test]
    fn standard_solids_match_analytic_and_tessellated_volume() {
        use crate::cases::suite_i::{v011_cylinder, v011_sphere};
        use truck_craft_meshing::analyzers::CalcVolume;
        let solids = [
            (
                "sphere",
                v011_sphere([0.0, 0.0, 0.0], 5.0).expect("sphere"),
                4.0 / 3.0 * std::f64::consts::PI * 125.0,
            ),
            (
                "cylinder",
                v011_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 3.0, 10.0).expect("cylinder"),
                std::f64::consts::PI * 9.0 * 10.0,
            ),
        ];
        for (label, solid, expected) in solids {
            let measured = measure_brep_solid(&solid).expect("standard solid measured");
            assert!(
                relative_error(measured.volume, expected) <= 1.0e-4,
                "{label}: B-Rep volume {:.9} vs analytic {expected:.9} (relative {:.3e})",
                measured.volume,
                relative_error(measured.volume, expected)
            );
            let polygon = solid.triangulation(0.002).to_polygon();
            let mesh_volume = polygon.volume();
            assert!(
                relative_error(measured.volume, mesh_volume) <= 1.0e-2,
                "{label}: B-Rep volume {:.9} vs mesh {mesh_volume:.9} (relative {:.3e})",
                measured.volume,
                relative_error(measured.volume, mesh_volume)
            );
        }
    }

    #[test]
    fn audit_default_uses_one_part_per_million() {
        assert!((STEP_MEASUREMENT_TOLERANCE - 1.0e-6).abs() < f64::EPSILON);
    }
}

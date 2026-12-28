//! High-accuracy B-Rep face quadrature and loop checks for `brep-bench`
//! measurement audits.
//!
//! Planar faces are integrated by Green's theorem along their boundary curves,
//! split at B-spline/NURBS knots. Curved faces whose trimmed parameter domain
//! is an axis-aligned rectangle are integrated with tensor Gauss-Legendre
//! quadrature, likewise split at surface knots. Parameter-space boundary loops
//! are also checked for clockwise orientation and vanishing enclosed area.

use std::ops::Bound;
use truck_craft_geometry::prelude::{
    BoundedCurve, InnerSpace, ParametricCurve, ParametricSurface, SearchNearestParameter,
    SearchParameter,
};
use truck_craft_meshing::prelude::{MeshableShape, MeshedShape};
use truck_craft_modeling::*;
use truck_craft_verify::trimmed_oracle::{Bezier2D, Loop2D, PeriodicDomain, Point2};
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

fn hermite_component(first: &UvKnot, second: &UvKnot, t: f64, u_axis: bool) -> f64 {
    let (u, v) = hermite_at(first, second, t);
    if u_axis { u } else { v }
}

fn hermite_component_derivative(first: &UvKnot, second: &UvKnot, t: f64, u_axis: bool) -> f64 {
    let span = second.t - first.t;
    if !(span.is_finite() && span > 0.0) {
        return 0.0;
    }
    let s = ((t - first.t) / span).clamp(0.0, 1.0);
    let s2 = s * s;
    let first_derivative = if u_axis { first.du } else { first.dv };
    let second_derivative = if u_axis { second.du } else { second.dv };
    let first_value = if u_axis { first.u } else { first.v };
    let second_value = if u_axis { second.u } else { second.v };
    (6.0 * s2 - 6.0 * s) * first_value
        + (3.0 * s2 - 4.0 * s + 1.0) * span * first_derivative
        + (-6.0 * s2 + 6.0 * s) * second_value
        + (3.0 * s2 - 2.0 * s) * span * second_derivative
}

impl UvEdge {
    fn intersections_at_s(&self, target: f64, scan_u: bool) -> Vec<(f64, f64)> {
        let mut values = Vec::new();
        if self.collapsed || self.knots.len() < 2 {
            return values;
        }
        for index in 0..self.knots.len() - 1 {
            let first = &self.knots[index];
            let second = &self.knots[index + 1];
            let first_s = if scan_u { first.u } else { first.v };
            let second_s = if scan_u { second.u } else { second.v };
            let low = first_s.min(second_s);
            let high = first_s.max(second_s);
            if !(low <= target && target < high) {
                continue;
            }
            if target == low {
                let derivative = if first_s <= second_s {
                    if scan_u { first.du } else { first.dv }
                } else if scan_u {
                    second.du
                } else {
                    second.dv
                };
                let value = if scan_u {
                    if first_s <= second_s {
                        first.v
                    } else {
                        second.v
                    }
                } else if first_s <= second_s {
                    first.u
                } else {
                    second.u
                };
                if value.is_finite() && derivative.is_finite() {
                    values.push((value, derivative));
                }
                continue;
            }
            let mut low_t = first.t;
            let mut high_t = second.t;
            let mut low_value = first_s - target;
            for _ in 0..48 {
                let mid_t = 0.5 * (low_t + high_t);
                let value = hermite_component(first, second, mid_t, scan_u) - target;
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
            let mid_t = 0.5 * (low_t + high_t);
            let value = hermite_component(first, second, mid_t, !scan_u);
            let derivative = hermite_component_derivative(first, second, mid_t, scan_u);
            if value.is_finite() && derivative.is_finite() {
                values.push((value, derivative));
            }
        }
        values
    }

    fn critical_s_values(&self, output: &mut Vec<f64>, scan_u: bool) {
        if self.collapsed || self.knots.len() < 2 {
            return;
        }
        if let Some(first) = self.knots.first() {
            output.push(if scan_u { first.u } else { first.v });
        }
        if let Some(last) = self.knots.last() {
            output.push(if scan_u { last.u } else { last.v });
        }
        for index in 0..self.knots.len() - 1 {
            let first = &self.knots[index];
            let second = &self.knots[index + 1];
            let first_derivative = if scan_u { first.du } else { first.dv };
            let second_derivative = if scan_u { second.du } else { second.dv };
            if first_derivative.is_finite()
                && second_derivative.is_finite()
                && (first_derivative == 0.0 || first_derivative * second_derivative < 0.0)
            {
                if first_derivative == 0.0 {
                    output.push(if scan_u { first.u } else { first.v });
                    continue;
                }
                let mut low_t = first.t;
                let mut high_t = second.t;
                let mut low_value = hermite_component_derivative(first, second, low_t, scan_u);
                for _ in 0..48 {
                    let mid_t = 0.5 * (low_t + high_t);
                    let value = hermite_component_derivative(first, second, mid_t, scan_u);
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
                let value = hermite_component(first, second, 0.5 * (low_t + high_t), scan_u);
                if value.is_finite() {
                    output.push(value);
                }
            }
        }
    }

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
            && !matches!(surface, Surface::RevolutionSurface(_))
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
            && !matches!(surface, Surface::RevolutionSurface(_))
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
            let target_u = periods.0.map_or(start_u, |period| {
                start_u + period * ((last.u - start_u) / period).round()
            });
            let target_v = periods.1.map_or(start_v, |period| {
                start_v + period * ((last.v - start_v) / period).round()
            });
            if (last.u - target_u).abs() <= closure_tolerance
                && (last.v - target_v).abs() <= closure_tolerance
            {
                last.u = target_u;
                last.v = target_v;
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
        Surface::SphericalSurface(surface) => {
            let (urange, vrange) = surface.parameter_range();
            bounded_parameter_range(urange, vrange)
        }
        Surface::ToroidalSurface(surface) => {
            let (urange, vrange) = surface.parameter_range();
            bounded_parameter_range(urange, vrange)
        }
        Surface::RevolutionSurface(surface) => {
            let (urange, vrange) = surface.parameter_range();
            bounded_parameter_range(urange, vrange)
        }
        _ => None,
    }
}

fn bounded_parameter_range(
    urange: (Bound<f64>, Bound<f64>),
    vrange: (Bound<f64>, Bound<f64>),
) -> Option<((f64, f64), (f64, f64))> {
    let bound_value = |bound: Bound<f64>| match bound {
        Bound::Included(value) | Bound::Excluded(value) => Some(value),
        Bound::Unbounded => None,
    };
    let (u0, u1) = (bound_value(urange.0)?, bound_value(urange.1)?);
    let (v0, v1) = (bound_value(vrange.0)?, bound_value(vrange.1)?);
    (u0.is_finite() && u1.is_finite() && v0.is_finite() && v1.is_finite() && u1 > u0 && v1 > v0)
        .then_some(((u0, u1), (v0, v1)))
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
    if matches!(surface, Surface::RevolutionSurface(_)) {
        return Some(uv);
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

fn uv_polygon_signed_area(wires: &[UvWire]) -> Option<f64> {
    let mut total = 0.0_f64;
    let mut any = false;
    for wire in wires {
        let mut points: Vec<(f64, f64)> = Vec::new();
        for edge in &wire.edges {
            if edge.collapsed {
                continue;
            }
            for knot in &edge.knots {
                if !(knot.u.is_finite() && knot.v.is_finite()) {
                    return None;
                }
                let duplicate = points.last().is_some_and(|previous| {
                    (previous.0 - knot.u).abs() <= 1.0e-12 && (previous.1 - knot.v).abs() <= 1.0e-12
                });
                if !duplicate {
                    points.push((knot.u, knot.v));
                }
            }
        }
        if points.len() < 3 {
            continue;
        }
        any = true;
        let mut area = 0.0_f64;
        for index in 0..points.len() {
            let (u0, v0) = points[index];
            let (u1, v1) = points[(index + 1) % points.len()];
            area += 0.5 * (u0 * v1 - u1 * v0);
        }
        total += area;
    }
    any.then_some(total)
}

fn periodic_wrapping_transitions(
    wires: &[UvWire],
    scan_u: bool,
    period: f64,
    s_span: f64,
    orientation_sign: f64,
) -> Vec<(f64, bool)> {
    let swap_sign = if scan_u { 1.0 } else { -1.0 };
    let s_tolerance = 1.0e-4 * s_span.max(1.0e-3);
    let mut transitions = Vec::new();
    for wire in wires {
        let knots: Vec<&UvKnot> = wire
            .edges
            .iter()
            .filter(|edge| !edge.collapsed)
            .flat_map(|edge| edge.knots.iter())
            .collect();
        let (Some(first), Some(last)) = (knots.first(), knots.last()) else {
            continue;
        };
        let mut s_min = f64::INFINITY;
        let mut s_max = f64::NEG_INFINITY;
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for knot in &knots {
            let (s, t) = if scan_u {
                (knot.u, knot.v)
            } else {
                (knot.v, knot.u)
            };
            s_min = s_min.min(s);
            s_max = s_max.max(s);
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }
        let first_t = if scan_u { first.v } else { first.u };
        let last_t = if scan_u { last.v } else { last.u };
        let direction = if last_t >= first_t { 1.0 } else { -1.0 };
        if (t_max - t_min) >= 0.995 * period
            && (s_max - s_min) <= s_tolerance
            && (last_t - first_t).abs() >= 0.995 * period
        {
            let s_edge = 0.5 * (s_min + s_max);
            let right_side_face = -swap_sign * orientation_sign * direction > 0.0;
            transitions.push((s_edge, right_side_face));
        }
    }
    transitions.sort_by(|left, right| left.0.total_cmp(&right.0));
    transitions
}

fn periodic_window_full_state(
    s_mid: f64,
    transitions: &[(f64, bool)],
    scan_period: Option<f64>,
    default_full: Option<bool>,
) -> Option<bool> {
    if transitions.is_empty() {
        return default_full;
    }
    match scan_period {
        Some(period) if period > 0.0 => {
            let mut best: Option<(f64, bool)> = None;
            for &(s_edge, right_face) in transitions {
                let mut distance = (s_mid - s_edge).rem_euclid(period);
                if distance <= 1.0e-12 * period {
                    distance += period;
                }
                if best.is_none_or(|(current, _)| distance < current) {
                    best = Some((distance, right_face));
                }
            }
            best.map(|(_, right_face)| right_face)
        }
        _ => {
            let mut previous: Option<(f64, bool)> = None;
            for &(s_edge, right_face) in transitions {
                if s_edge <= s_mid {
                    previous = Some((s_edge, right_face));
                }
            }
            match previous {
                Some((_, right_face)) => Some(right_face),
                None => transitions.first().map(|(_, right_face)| !*right_face),
            }
        }
    }
}

struct FaceIntegral {
    volume: f64,
    area: f64,
    moment: [f64; 3],
}

impl FaceIntegral {
    fn new() -> Self {
        Self {
            volume: 0.0,
            area: 0.0,
            moment: [0.0; 3],
        }
    }

    fn into_contribution(self) -> FaceContribution {
        FaceContribution {
            volume: self.volume,
            area: self.area,
            moment: self.moment,
        }
    }
}

struct PatchIntegrator<'a> {
    surface: &'a Surface,
    scan_u: bool,
    sign: f64,
    reference: Point3,
    nodes: &'a [f64],
    weights: &'a [f64],
}

impl PatchIntegrator<'_> {
    fn integrate(
        &self,
        s: f64,
        t_start: f64,
        t_end: f64,
        outer_weight: f64,
        integral: &mut FaceIntegral,
    ) -> Option<()> {
        if !(t_start.is_finite() && t_end.is_finite() && t_end > t_start) {
            return None;
        }
        let mid = 0.5 * (t_start + t_end);
        let half = 0.5 * (t_end - t_start);
        for (&node, &weight) in self.nodes.iter().zip(self.weights.iter()) {
            let t = mid + half * node;
            let weight = outer_weight * half * weight;
            let (u, v) = if self.scan_u { (s, t) } else { (t, s) };
            let point = self.surface.evaluate(u, v);
            let du = self.surface.derivative_u(u, v);
            let dv = self.surface.derivative_v(u, v);
            let mut cross = du.cross(dv);
            cross *= self.sign;
            let area_element = cross.magnitude();
            if !(area_element.is_finite() && weight.is_finite()) {
                return None;
            }
            integral.area += area_element * weight;
            let offset = (point - self.reference).dot(cross);
            if !offset.is_finite() {
                return None;
            }
            let patch_volume = offset * weight / 3.0;
            integral.volume += patch_volume;
            let moment_weight = offset * weight / 4.0;
            let y = point - self.reference;
            integral.moment[0] += y.x * moment_weight;
            integral.moment[1] += y.y * moment_weight;
            integral.moment[2] += y.z * moment_weight;
        }
        Some(())
    }
}

fn periodic_face_contribution(
    face: &Face,
    surface: &Surface,
    wires: &[UvWire],
    reference: Point3,
) -> Option<FaceContribution> {
    let ((u0, u1), (v0, v1)) = surface_parameter_bounds(surface)?;
    let period_u = surface.period_u();
    let period_v = surface.period_v();
    let scan_u = match (period_u, period_v) {
        (_, Some(_)) => true,
        (Some(_), None) => false,
        (None, None) => return None,
    };
    let (mut s0, mut s1, circle_period, circle_start, scan_period) = if scan_u {
        (u0, u1, period_v?, v0, period_u)
    } else {
        (v0, v1, period_u?, u0, period_v)
    };
    if matches!(surface, Surface::RevolutionSurface(_)) {
        for wire in wires {
            for edge in &wire.edges {
                for knot in &edge.knots {
                    let value = if scan_u { knot.u } else { knot.v };
                    if value.is_finite() {
                        s0 = s0.min(value);
                        s1 = s1.max(value);
                    }
                }
            }
        }
    }
    if !(s1 > s0 && circle_period.is_finite() && circle_period > 0.0) {
        return None;
    }
    let orientation_sign = if face.orientation() { 1.0 } else { -1.0 };
    let swap_sign = if scan_u { 1.0 } else { -1.0 };
    let transitions =
        periodic_wrapping_transitions(wires, scan_u, circle_period, s1 - s0, orientation_sign);
    let signed_area = uv_polygon_signed_area(wires);
    let area_tolerance = 1.0e-12 * circle_period * circle_period;
    let default_full = signed_area.and_then(|signed| {
        let oriented = signed * orientation_sign;
        if oriented < -area_tolerance {
            Some(true)
        } else if oriented > area_tolerance {
            Some(false)
        } else {
            None
        }
    });
    let mut critical = vec![s0, s1];
    for wire in wires {
        for edge in &wire.edges {
            edge.critical_s_values(&mut critical, scan_u);
        }
    }
    critical.retain(|value| value.is_finite() && *value >= s0 && *value <= s1);
    critical.sort_by(f64::total_cmp);
    let mut breaks: Vec<f64> = Vec::new();
    let span = (s1 - s0).max(1.0e-12);
    for value in critical {
        if breaks
            .last()
            .is_none_or(|previous: &f64| (value - *previous).abs() > 1.0e-9 * span)
        {
            breaks.push(value);
        }
    }
    if breaks.len() < 2 {
        return None;
    }
    let (s_nodes, s_weights) = gauss_legendre(32);
    let (t_nodes, t_weights) = gauss_legendre(32);
    let integrator = PatchIntegrator {
        surface,
        scan_u,
        sign: orientation_sign,
        reference,
        nodes: &t_nodes,
        weights: &t_weights,
    };
    let mut integral = FaceIntegral::new();
    let mut active_windows = 0usize;
    for window in breaks.windows(2) {
        let (sa, sb) = (window[0], window[1]);
        if sb <= sa + 1.0e-12 * span {
            continue;
        }
        active_windows += 1;
        let s_mid = 0.5 * (sa + sb);
        let default_state =
            periodic_window_full_state(s_mid, &transitions, scan_period, default_full);
        let half_s = 0.5 * (sb - sa);
        let mid_s = 0.5 * (sa + sb);
        for (&node_s, &weight_s) in s_nodes.iter().zip(s_weights.iter()) {
            let s = mid_s + half_s * node_s;
            let outer_weight = half_s * weight_s;
            let mut crossings: Vec<(f64, bool)> = Vec::new();
            for wire in wires {
                for edge in &wire.edges {
                    if edge.collapsed || edge.knots.len() < 2 {
                        continue;
                    }
                    let mut s_min = f64::INFINITY;
                    let mut s_max = f64::NEG_INFINITY;
                    for knot in &edge.knots {
                        let value = if scan_u { knot.u } else { knot.v };
                        s_min = s_min.min(value);
                        s_max = s_max.max(value);
                    }
                    let mut target_shifts = vec![0.0_f64];
                    if let Some(scan_period) = scan_period
                        && scan_period.is_finite()
                        && scan_period > 0.0
                    {
                        let low_k = ((s_min - s) / scan_period).ceil() as i64;
                        let high_k = ((s_max - s) / scan_period).floor() as i64;
                        if low_k <= high_k && high_k - low_k < 8 {
                            for k in low_k..=high_k {
                                if k != 0 {
                                    target_shifts.push(k as f64 * scan_period);
                                }
                            }
                        }
                    }
                    for shift in target_shifts {
                        let target_s = s + shift;
                        for (t_value, derivative_s) in edge.intersections_at_s(target_s, scan_u) {
                            if !(t_value.is_finite() && derivative_s.is_finite()) {
                                return None;
                            }
                            let mut t =
                                circle_start + (t_value - circle_start).rem_euclid(circle_period);
                            if t >= circle_start + circle_period - 1.0e-12 * circle_period {
                                t = circle_start;
                            }
                            let enter = swap_sign * orientation_sign * derivative_s > 0.0;
                            crossings.push((t, enter));
                        }
                    }
                }
            }
            crossings.sort_by(|left, right| left.0.total_cmp(&right.0));
            let mut deduplicated: Vec<(f64, bool)> = Vec::new();
            for crossing in crossings {
                if deduplicated.last().is_some_and(|previous| {
                    (previous.0 - crossing.0).abs() <= 1.0e-8 * circle_period
                        && previous.1 == crossing.1
                }) {
                    continue;
                }
                deduplicated.push(crossing);
            }
            let crossings = deduplicated;
            if crossings.len() % 2 != 0 {
                return None;
            }
            if crossings.is_empty() {
                if default_state == Some(true) {
                    integrator.integrate(
                        s,
                        circle_start,
                        circle_start + circle_period,
                        outer_weight,
                        &mut integral,
                    )?;
                }
            } else {
                let count = crossings.len();
                for index in 0..count {
                    let (t_start, enter) = crossings[index];
                    let t_end = if index + 1 < count {
                        crossings[index + 1].0
                    } else {
                        crossings[0].0 + circle_period
                    };
                    if enter && t_end > t_start + 1.0e-12 * circle_period {
                        integrator.integrate(s, t_start, t_end, outer_weight, &mut integral)?;
                    }
                }
            }
        }
    }
    if active_windows == 0 {
        return None;
    }
    Some(integral.into_contribution())
}

fn untrimmed_surface_contribution(
    face: &Face,
    surface: &Surface,
    reference: Point3,
) -> Option<FaceContribution> {
    if !matches!(
        surface,
        Surface::SphericalSurface(_)
            | Surface::ToroidalSurface(_)
            | Surface::BsplineSurface(_)
            | Surface::NurbsSurface(_)
    ) {
        return None;
    }
    let ((u0, u1), (v0, v1)) = surface_parameter_bounds(surface)?;
    rectangular_face(face, surface, (u0, u1, v0, v1), reference)
}

/// Measures a solid from its B-Rep faces, or returns `None` when a face needs
/// a trimmed curved quadrature that could not be completed.
pub fn measure_brep_solid(solid: &Solid) -> Option<MeasuredProperties> {
    let reference = solid_reference(solid).unwrap_or_else(Point3::origin);
    let mut volume = 0.0_f64;
    let mut area = 0.0_f64;
    let mut moment = [0.0_f64; 3];
    for face in solid.face_iter() {
        let surface = face.surface();
        let face_is_periodic = matches!(
            surface,
            Surface::SphericalSurface(_)
                | Surface::ToroidalSurface(_)
                | Surface::RevolutionSurface(_)
        );
        let contribution = if face.boundaries().is_empty() {
            untrimmed_surface_contribution(face, &surface, reference)?
        } else {
            let loops = boundary_loops(face);
            let newell = loops_newell_vector(&loops);
            let perimeter = loops_perimeter(&loops);
            let scale = loops_scale(&loops);
            let area_magnitude = 0.5 * newell.magnitude();
            if !(area_magnitude.is_finite() && perimeter.is_finite() && scale.is_finite()) {
                return None;
            }
            let loop_area_zero = area_magnitude <= 1.0e-12 * perimeter.max(1.0e-12).powi(2);
            if loop_area_zero && matches!(surface, Surface::Plane(_)) {
                zero_face_contribution()
            } else {
                let origin = loops.iter().flatten().next().copied()?;
                let planar = !loop_area_zero && {
                    let normal = newell.normalize();
                    face_surface_is_planar(&surface, origin, normal, scale)
                        && loops_are_planar(&loops, normal, scale)
                };
                if planar {
                    let normal = newell.normalize();
                    planar_contribution(face, origin, normal, reference)
                } else {
                    let wires = face_uv_wires(face, &surface, scale)?;
                    if face_is_periodic {
                        periodic_face_contribution(face, &surface, &wires, reference)?
                    } else if let Some(rect) = face_untrimmed_rectangle(&surface, &wires, scale) {
                        rectangular_face(face, &surface, rect, reference)?
                    } else {
                        trimmed_face_contribution(face, &surface, &wires, reference)?
                    }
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
        let periods: (Option<f64>, Option<f64>) = (surface.period_u(), surface.period_v());
        let periodic_surface = periods.0.is_some() || periods.1.is_some();
        let mut wires = Vec::new();
        for (wire_index, wire) in face.boundaries().iter().enumerate() {
            let mut raw_points: Vec<(f64, f64)> = Vec::new();
            let mut spatial_points = Vec::new();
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
                        raw_points.push((u, v));
                        spatial_points.push(point);
                    }
                }
            }
            if raw_points.len() < 3 {
                continue;
            }
            let mut points: Vec<(f64, f64)> = Vec::with_capacity(raw_points.len());
            for raw in raw_points {
                let mut uv = raw;
                if let Some(&(previous_u, previous_v)) = points.last() {
                    if let Some(period) = periods.0 {
                        uv.0 -= period * ((uv.0 - previous_u) / period).round();
                    }
                    if let Some(period) = periods.1 {
                        uv.1 -= period * ((uv.1 - previous_v) / period).round();
                    }
                }
                points.push(uv);
            }
            let spatial_extent = spatial_points.first().map_or(0.0, |first| {
                spatial_points
                    .iter()
                    .map(|point| (*point - *first).magnitude())
                    .fold(0.0_f64, f64::max)
            });
            let mut periodic_winding = false;
            if spatial_extent > 1.0e-12
                && let (Some(first), Some(last)) = (points.first(), points.last())
            {
                for (axis, period) in [(0usize, periods.0), (1usize, periods.1)] {
                    if let Some(period) = period {
                        let (first_value, last_value) = if axis == 0 {
                            (first.0, last.0)
                        } else {
                            (first.1, last.1)
                        };
                        let delta = last_value - first_value;
                        let winding = (delta / period).round();
                        if winding.abs() >= 0.5 && (delta - winding * period).abs() <= 0.25 * period
                        {
                            periodic_winding = true;
                        }
                    }
                }
            }
            let mut signed_area = 0.0_f64;
            let mut perimeter = 0.0_f64;
            for index in 0..points.len() {
                let (u0, v0) = points[index];
                let (u1, v1) = points[(index + 1) % points.len()];
                signed_area += 0.5 * (u0 * v1 - u1 * v0);
                perimeter += ((u1 - u0).powi(2) + (v1 - v0).powi(2)).sqrt();
            }
            wires.push((wire_index, signed_area, perimeter, periodic_winding));
        }
        let Some(&(outer_wire, outer_area, outer_perimeter, outer_winding)) =
            wires.iter().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        else {
            continue;
        };
        if outer_winding {
            continue;
        }
        let region_scale = (outer_perimeter * outer_perimeter).max(1.0e-18);
        let expected_sign = if face.orientation() { 1.0 } else { -1.0 };
        let oriented_area = outer_area * expected_sign;
        if oriented_area < -1.0e-9 * region_scale && !periodic_surface {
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

// INVARIANT (WHY): The trim oracle needs an explicit covering-space topology
// before it can unwrap seam-crossing boundary loops or classify UV triangles.
// Guarded by `gen/periodic_seam_torture` oracle cross-checks.
/// Maps a periodic model surface onto the matching `PeriodicDomain`.
pub(crate) fn periodic_domain_of(surface: &Surface) -> Option<PeriodicDomain> {
    let u_period = surface.period_u();
    let v_period = surface.period_v();
    match surface {
        Surface::SphericalSurface(_) => {
            let (_, (v_min, v_max)) = surface_parameter_bounds(surface)?;
            Some(PeriodicDomain::Spherical {
                u_period: u_period?,
                v_min,
                v_max,
            })
        }
        Surface::ToroidalSurface(_) => Some(PeriodicDomain::Toroidal {
            u_period: u_period?,
            v_period: v_period?,
        }),
        Surface::RevolutionSurface(_) => Some(PeriodicDomain::Cylindrical {
            u_period: u_period?,
        }),
        _ => None,
    }
}

fn uv_to_point(uv: (f64, f64)) -> Point2 {
    Point2::new(uv.0, uv.1)
}

fn point_segment_distance_2d(point: Point2, start: Point2, end: Point2) -> f64 {
    let du = end.u - start.u;
    let dv = end.v - start.v;
    let length2 = du * du + dv * dv;
    if length2 <= 0.0 {
        return (point.u - start.u).hypot(point.v - start.v);
    }
    let projection = ((point.u - start.u) * du + (point.v - start.v) * dv) / length2;
    let ratio = projection.clamp(0.0, 1.0);
    (point.u - (start.u + ratio * du)).hypot(point.v - (start.v + ratio * dv))
}

fn simplify_uv_chain(points: &[Point2], tolerance: f64) -> Vec<Point2> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let last_index = points.len() - 1;
    let mut keep = vec![false; points.len()];
    keep[0] = true;
    keep[last_index] = true;
    let mut stack = vec![(0usize, last_index)];
    while let Some((low, high)) = stack.pop() {
        let start = points[low];
        let end = points[high];
        let mut farthest = 0.0_f64;
        let mut farthest_index = low;
        for (index, point) in points.iter().enumerate().take(high).skip(low + 1) {
            let distance = point_segment_distance_2d(*point, start, end);
            if distance > farthest {
                farthest = distance;
                farthest_index = index;
            }
        }
        if farthest > tolerance && farthest_index > low && farthest_index < high {
            keep[farthest_index] = true;
            stack.push((low, farthest_index));
            stack.push((farthest_index, high));
        }
    }
    points
        .iter()
        .enumerate()
        .filter(|(index, _)| keep[*index])
        .map(|(_, point)| *point)
        .collect()
}

fn uv_loop_from_points(points: &[Point2], tolerance: f64) -> Option<Loop2D> {
    let mut chain: Vec<Point2> = Vec::new();
    for point in points {
        if chain.last().is_some_and(|previous| {
            (previous.u - point.u).abs() <= 1.0e-11 && (previous.v - point.v).abs() <= 1.0e-11
        }) {
            continue;
        }
        chain.push(*point);
    }
    if chain.len() >= 2
        && chain.first().is_some_and(|first| {
            (first.u - chain[chain.len() - 1].u).abs() <= 1.0e-10
                && (first.v - chain[chain.len() - 1].v).abs() <= 1.0e-10
        })
    {
        chain.pop();
    }
    if chain.len() < 3 {
        return None;
    }
    let mut closed_chain = chain.clone();
    if let Some(first) = chain.first().copied() {
        closed_chain.push(first);
    }
    let simplified = simplify_uv_chain(&closed_chain, tolerance);
    let mut simplified = simplified;
    if simplified.len() >= 2
        && simplified.first().is_some_and(|first| {
            let last = simplified[simplified.len() - 1];
            (first.u - last.u).abs() <= 1.0e-10 && (first.v - last.v).abs() <= 1.0e-10
        })
    {
        simplified.pop();
    }
    if simplified.len() < 3 {
        return None;
    }
    let count = simplified.len();
    let segments = (0..count)
        .map(|index| Bezier2D {
            ctrl: vec![simplified[index], simplified[(index + 1) % count]],
            weights: None,
        })
        .collect();
    Some(Loop2D { segments })
}

// INVARIANT (WHY): The trim-oracle loops must be simplified uniformly from
// the exact surface-parameter boundary samples so that winding and
// self-intersection checks stay independent of the core mesher while keeping
// the geometric deviation below the oracle tolerance.
// Guarded by `gen/periodic_seam_torture` oracle cross-checks.
/// Builds closed 2D Bezier loops from a face's parameter-space trim wires.
pub(crate) fn face_oracle_loop2d(face: &Face, scale: f64) -> Option<Vec<Loop2D>> {
    let surface = face.surface();
    let wires = face_uv_wires(face, &surface, scale)?;
    let mut loops = Vec::new();
    for wire in wires {
        let points: Vec<Point2> = wire
            .edges
            .iter()
            .filter(|edge| !edge.collapsed)
            .flat_map(|edge| edge.knots.iter())
            .map(|knot| Point2::new(knot.u, knot.v))
            .collect();
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for point in &points {
            u_min = u_min.min(point.u);
            u_max = u_max.max(point.u);
            v_min = v_min.min(point.v);
            v_max = v_max.max(point.v);
        }
        let span = (u_max - u_min).max(v_max - v_min);
        if !(span.is_finite() && span > 0.0) {
            continue;
        }
        if let Some(loop2d) = uv_loop_from_points(&points, 2.0e-4 * span) {
            loops.push(loop2d);
        }
    }
    (!loops.is_empty()).then_some(loops)
}

fn project_surface_uv(
    surface: &Surface,
    point: Point3,
    hint: Option<(f64, f64)>,
) -> Option<(f64, f64)> {
    surface
        .search_parameter(point, hint, 256)
        .or_else(|| surface.search_parameter(point, None, 256))
        .or_else(|| surface.search_nearest_parameter(point, hint, 256))
        .or_else(|| surface.search_nearest_parameter(point, None, 256))
        .and_then(|uv| valid_surface_uv(surface, uv))
}

fn lift_periodic_uv(uv: (f64, f64), reference: (f64, f64), surface: &Surface) -> (f64, f64) {
    let mut u = uv.0;
    let mut v = uv.1;
    if let Some(period) = surface.period_u() {
        u -= period * ((u - reference.0) / period).round();
    }
    if let Some(period) = surface.period_v() {
        v -= period * ((v - reference.1) / period).round();
    }
    (u, v)
}

// INVARIANT (WHY): A face's UV mesh triangles must be reconstructed by
// projecting its independent tessellation back to the carrier surface and
// lifting each vertex by integer periods relative to the first vertex, so
// seam-crossing triangles remain coherent before oracle classification.
// Guarded by `gen/periodic_seam_torture` oracle cross-checks.
/// Projects one face's tessellation into coherent 2D parameter triangles.
pub(crate) fn face_oracle_uv_triangles(
    face: &Face,
    tolerance: f64,
    scale: f64,
) -> Option<Vec<[Point2; 3]>> {
    let surface = face.surface();
    let single_shell = Shell::from(vec![face.clone()]);
    let meshed = single_shell.triangulation(tolerance);
    let mesh = meshed.face_iter().next()?.surface()?;
    let positions = mesh.positions();
    let mut triangles = Vec::new();
    for triangle in mesh.faces().triangle_iter() {
        let points = triangle.map(|vertex| positions[vertex.pos]);
        let mut uv = [(0.0_f64, 0.0_f64); 3];
        let mut valid = true;
        for (index, point) in points.iter().enumerate() {
            let hint = if index == 0 {
                None
            } else {
                Some(uv[index - 1])
            };
            let Some(projected) = project_surface_uv(&surface, *point, hint) else {
                valid = false;
                break;
            };
            uv[index] = if index == 0 {
                projected
            } else {
                lift_periodic_uv(projected, uv[0], &surface)
            };
        }
        if !valid {
            continue;
        }
        let double_area =
            (uv[1].0 - uv[0].0) * (uv[2].1 - uv[0].1) - (uv[1].1 - uv[0].1) * (uv[2].0 - uv[0].0);
        if double_area.abs() <= 1.0e-14 * scale.max(1.0) {
            continue;
        }
        triangles.push([uv_to_point(uv[0]), uv_to_point(uv[1]), uv_to_point(uv[2])]);
    }
    (!triangles.is_empty()).then_some(triangles)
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

    fn closed_periodic_solid(surface: Surface) -> Solid {
        let face = Face::new_unchecked(Vec::new(), surface);
        Solid::new_unchecked(vec![Shell::from(vec![face])])
    }

    #[test]
    fn periodic_closed_sphere_and_torus_measure_analytically() {
        let radius = 5.0_f64;
        let sphere = closed_periodic_solid(Surface::SphericalSurface(Processor::new(Sphere::new(
            Point3::origin(),
            radius,
        ))));
        let measured = measure_brep_solid(&sphere).expect("closed sphere measured");
        let volume = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
        let area = 4.0 * std::f64::consts::PI * radius * radius;
        assert!(measured.volume > 0.0, "{measured:?}");
        assert!(
            relative_error(measured.volume, volume) <= 1.0e-4,
            "{measured:?}"
        );
        assert!(
            relative_error(measured.surface_area, area) <= 1.0e-4,
            "{measured:?}"
        );

        let (major, minor) = (10.0_f64, 2.0_f64);
        let torus = closed_periodic_solid(Surface::ToroidalSurface(Processor::new(Torus::new(
            Point3::origin(),
            major,
            minor,
        ))));
        let measured = measure_brep_solid(&torus).expect("closed torus measured");
        let volume = 2.0 * std::f64::consts::PI.powi(2) * major * minor * minor;
        let area = 4.0 * std::f64::consts::PI.powi(2) * major * minor;
        assert!(measured.volume > 0.0, "{measured:?}");
        assert!(
            relative_error(measured.volume, volume) <= 1.0e-4,
            "{measured:?}"
        );
        assert!(
            relative_error(measured.surface_area, area) <= 1.0e-4,
            "{measured:?}"
        );
    }

    #[test]
    fn closed_periodic_sphere_audit_has_no_zero_region_loops() {
        let radius = 3.0_f64;
        let sphere = closed_periodic_solid(Surface::SphericalSurface(Processor::new(Sphere::new(
            Point3::new(1.0, -2.0, 3.0),
            radius,
        ))));
        let reference = MeasurementReference {
            volume: Some(4.0 / 3.0 * std::f64::consts::PI * radius.powi(3)),
            surface_area: Some(4.0 * std::f64::consts::PI * radius * radius),
            centroid: Some([1.0, -2.0, 3.0]),
        };
        let audit = audit_solid_measurements(&sphere, &reference, STEP_MEASUREMENT_TOLERANCE);
        assert!(audit.passed, "{:?}", audit.failures);
        assert_eq!(audit.zero_region_face_loops, 0);
    }

    fn spherical_complement_cut_solid() -> (Solid, f64, f64) {
        use truck_craft_modeling::primitive;
        let radius = 4.0_f64;
        let polar = 0.6_f64;
        let z0 = radius * polar.cos();
        let ring = radius * polar.sin();
        let center = Point3::new(0.0, 0.0, z0);
        let sphere_wire: Wire = primitive::circle(
            Point3::new(ring, 0.0, z0),
            Point3::origin(),
            -Vector3::unit_z(),
            4,
        );
        let sphere_face = Face::new_unchecked(
            vec![sphere_wire],
            Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), radius))),
        );
        let plane = Plane::new(center, Point3::new(1.0, 0.0, z0), Point3::new(0.0, 1.0, z0));
        let disk_wire: Wire =
            primitive::circle(Point3::new(ring, 0.0, z0), center, Vector3::unit_z(), 4);
        let disk_face = Face::new_unchecked(vec![disk_wire], Surface::Plane(plane));
        let solid = Solid::new_unchecked(vec![Shell::from(vec![sphere_face, disk_face])]);
        let cap_height = radius - z0;
        let cap_volume =
            std::f64::consts::PI * cap_height * cap_height * (3.0 * radius - cap_height) / 3.0;
        let volume = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3) - cap_volume;
        let sphere_area = 2.0 * std::f64::consts::PI * radius * radius * (1.0 + polar.cos());
        let disk_area = std::f64::consts::PI * ring * ring;
        (solid, volume, sphere_area + disk_area)
    }

    #[test]
    fn periodic_complement_and_seam_faces_measure_analytically() {
        let (solid, volume, area) = spherical_complement_cut_solid();
        let measured = measure_brep_solid(&solid).expect("complement sphere measured");
        assert!(measured.volume > 0.0, "{measured:?}");
        assert!(
            relative_error(measured.volume, volume) <= 1.0e-4,
            "complement sphere volume {:.12} vs {volume:.12} ({:.3e})",
            measured.volume,
            relative_error(measured.volume, volume)
        );
        assert!(
            relative_error(measured.surface_area, area) <= 1.0e-4,
            "complement sphere area {:.12} vs {area:.12} ({:.3e})",
            measured.surface_area,
            relative_error(measured.surface_area, area)
        );
        assert!(
            parameter_space_zero_region_loops(&solid).is_empty(),
            "{:?}",
            parameter_space_zero_region_loops(&solid)
        );
        let reference = MeasurementReference {
            volume: Some(volume),
            surface_area: Some(area),
            centroid: None,
        };
        let audit = audit_solid_measurements(&solid, &reference, STEP_MEASUREMENT_TOLERANCE);
        assert!(audit.passed, "{:?}", audit.failures);
        assert_eq!(audit.zero_region_face_loops, 0);
    }

    fn torus_half_cut_solid() -> (Solid, f64, f64) {
        use truck_craft_modeling::primitive;
        let major = 10.0_f64;
        let minor = 2.0_f64;
        let outer: Wire = primitive::circle(
            Point3::new(major + minor, 0.0, 0.0),
            Point3::origin(),
            Vector3::unit_z(),
            4,
        );
        let inner: Wire = primitive::circle(
            Point3::new(major - minor, 0.0, 0.0),
            Point3::origin(),
            -Vector3::unit_z(),
            4,
        );
        let torus_face = Face::new_unchecked(
            vec![outer, inner],
            Surface::ToroidalSurface(Processor::new(Torus::new(Point3::origin(), major, minor))),
        );
        let plane = Plane::new(
            Point3::origin(),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, -1.0, 0.0),
        );
        let base_outer: Wire = primitive::circle(
            Point3::new(major + minor, 0.0, 0.0),
            Point3::origin(),
            -Vector3::unit_z(),
            4,
        );
        let base_inner: Wire = primitive::circle(
            Point3::new(major - minor, 0.0, 0.0),
            Point3::origin(),
            Vector3::unit_z(),
            4,
        );
        let base_face = Face::new_unchecked(vec![base_outer, base_inner], Surface::Plane(plane));
        let solid = Solid::new_unchecked(vec![Shell::from(vec![torus_face, base_face])]);
        let volume = std::f64::consts::PI.powi(2) * major * minor * minor;
        let torus_area = 2.0 * std::f64::consts::PI.powi(2) * major * minor;
        let annulus_area =
            std::f64::consts::PI * ((major + minor).powi(2) - (major - minor).powi(2));
        (solid, volume, torus_area + annulus_area)
    }

    #[test]
    fn torus_cut_seam_face_measures_analytically() {
        let (solid, volume, area) = torus_half_cut_solid();
        let measured = measure_brep_solid(&solid).expect("half torus measured");
        assert!(measured.volume > 0.0, "{measured:?}");
        assert!(
            relative_error(measured.volume, volume) <= 1.0e-4,
            "half torus volume {:.12} vs {volume:.12} ({:.3e})",
            measured.volume,
            relative_error(measured.volume, volume)
        );
        assert!(
            relative_error(measured.surface_area, area) <= 1.0e-4,
            "half torus area {:.12} vs {area:.12} ({:.3e})",
            measured.surface_area,
            relative_error(measured.surface_area, area)
        );
        assert!(
            parameter_space_zero_region_loops(&solid).is_empty(),
            "{:?}",
            parameter_space_zero_region_loops(&solid)
        );
        let reference = MeasurementReference {
            volume: Some(volume),
            surface_area: Some(area),
            centroid: None,
        };
        let audit = audit_solid_measurements(&solid, &reference, STEP_MEASUREMENT_TOLERANCE);
        assert!(audit.passed, "{:?}", audit.failures);
        assert_eq!(audit.zero_region_face_loops, 0);
    }
}

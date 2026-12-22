//! High-accuracy B-Rep face quadrature and loop checks for `brep-bench`
//! measurement audits.
//!
//! Planar faces are integrated by Green's theorem along their boundary curves,
//! split at B-spline/NURBS knots. Curved faces whose trimmed parameter domain
//! is an axis-aligned rectangle are integrated with tensor Gauss-Legendre
//! quadrature, likewise split at surface knots. Parameter-space boundary loops
//! are also checked for clockwise orientation and vanishing enclosed area.

use truck_craft_geometry::prelude::{
    BoundedCurve, InnerSpace, ParametricCurve, ParametricSurface, SearchParameter,
};
use truck_craft_meshing::prelude::{MeshableShape, MeshedShape};
use truck_craft_modeling::*;
use truck_craft_verify::{
    MeasuredProperties, MeasurementAudit, MeasurementReference, audit_brep_measurements,
    zero_region_face_loops,
};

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

fn planar_contribution(face: &Face, origin: Point3, normal: Vector3) -> FaceContribution {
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
    let moment = first_moment * (plane_offset / 4.0);
    FaceContribution {
        volume: plane_offset * area / 3.0,
        area,
        moment: [moment.x, moment.y, moment.z],
    }
}

fn zero_face_contribution() -> FaceContribution {
    FaceContribution {
        volume: 0.0,
        area: 0.0,
        moment: [0.0; 3],
    }
}

fn natural_surface_ranges(surface: &Surface) -> Option<((f64, f64), (f64, f64))> {
    let knots = match surface {
        Surface::BsplineSurface(surface) => (
            surface.knot_vector_u().iter().copied().collect::<Vec<_>>(),
            surface.knot_vector_v().iter().copied().collect::<Vec<_>>(),
        ),
        Surface::NurbsSurface(surface) => (
            surface.knot_vector_u().iter().copied().collect::<Vec<_>>(),
            surface.knot_vector_v().iter().copied().collect::<Vec<_>>(),
        ),
        _ => return None,
    };
    let range = |values: &[f64]| {
        let first = *values.first()?;
        let last = *values.last()?;
        (last > first).then_some((first, last))
    };
    Some((range(&knots.0)?, range(&knots.1)?))
}

fn surface_u_period(surface: &Surface) -> Option<f64> {
    match surface {
        Surface::RevolutionSurface(_) => Some(std::f64::consts::TAU),
        _ => None,
    }
}

fn face_parameter_rectangle(face: &Face) -> Option<(f64, f64, f64, f64)> {
    let surface = face.surface();
    let u_period = surface_u_period(&surface);
    let mut samples: Vec<(f64, f64)> = Vec::new();
    let mut previous_u: Option<f64> = None;
    for wire in face.boundaries() {
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (start, end) = curve.range_tuple();
            let mut hint = None;
            for step in 0..=24 {
                let t = start + (end - start) * step as f64 / 24.0;
                let point = curve.evaluate(t);
                let uv = surface
                    .search_parameter(point, hint, 128)
                    .or_else(|| surface.search_parameter(point, None, 512));
                if let Some((mut u, v)) = uv {
                    if let Some(period) = u_period
                        && let Some(previous) = previous_u
                    {
                        while u - previous > 0.5 * period {
                            u -= period;
                        }
                        while previous - u > 0.5 * period {
                            u += period;
                        }
                    }
                    previous_u = Some(u);
                    hint = Some((u, v));
                    samples.push((u, v));
                }
            }
        }
    }
    if samples.len() < 4 {
        return None;
    }
    let mut umin = samples.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
    let mut umax = samples
        .iter()
        .map(|s| s.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut vmin = samples.iter().map(|s| s.1).fold(f64::INFINITY, f64::min);
    let mut vmax = samples
        .iter()
        .map(|s| s.1)
        .fold(f64::NEG_INFINITY, f64::max);
    if let Some(((nu0, nu1), (nv0, nv1))) = natural_surface_ranges(&surface) {
        umin = umin.max(nu0);
        umax = umax.min(nu1);
        vmin = vmin.max(nv0);
        vmax = vmax.min(nv1);
    }
    if !(umin.is_finite() && umax.is_finite() && vmin.is_finite() && vmax.is_finite()) {
        return None;
    }
    if umax - umin <= 1.0e-9 || vmax - vmin <= 1.0e-9 {
        return None;
    }
    Some((umin, umax, vmin, vmax))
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

fn rectangular_face(face: &Face) -> Option<FaceContribution> {
    let surface = face.surface();
    let (umin, umax, vmin, vmax) = face_parameter_rectangle(face)?;
    let (u_breaks, v_breaks) = surface_breaks(&surface, umin, umax, vmin, vmax);
    let (nodes, weights) = gauss_legendre(16);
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
                    let offset = point.to_vec().dot(cross);
                    volume += offset * weight / 3.0;
                    for axis in 0..3 {
                        moment[axis] += point[axis] * offset * weight / 4.0;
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

/// Measures a solid from its B-Rep faces, or returns `None` when a face needs
/// a trimmed curved quadrature that is not implemented.
pub fn measure_brep_solid(solid: &Solid) -> Option<MeasuredProperties> {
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
            if loops_are_planar(&loops, normal, scale) {
                let origin = loops[0][0];
                planar_contribution(face, origin, normal)
            } else {
                rectangular_face(face)?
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
        centroid: [moment[0] / volume, moment[1] / volume, moment[2] / volume],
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

    #[test]
    fn audit_default_uses_one_part_per_million() {
        assert!((STEP_MEASUREMENT_TOLERANCE - 1.0e-6).abs() < f64::EPSILON);
    }
}

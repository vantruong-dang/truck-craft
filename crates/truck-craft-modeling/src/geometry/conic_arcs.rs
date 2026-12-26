//! Exact rational quadratic arcs for ellipse, parabola and hyperbola segments.
//!
//! Every helper returns a degree-2 rational NURBS curve (for an ellipse arc,
//! possibly with several quadratic spans when the swept angle exceeds a
//! quadrant). The conic weights are the exact projective weights of the arc,
//! so the curve is not a polyline approximation.

use super::*;

/// Builds a single rational quadratic Bezier arc with weights `1, w1, 1`.
fn rational_quadratic_bezier(p0: Point3, p1: Point3, p2: Point3, w1: f64) -> NurbsCurve<Vector4> {
    let control_points = vec![
        Vector4::new(p0.x, p0.y, p0.z, 1.0),
        Vector4::new(p1.x * w1, p1.y * w1, p1.z * w1, w1),
        Vector4::new(p2.x, p2.y, p2.z, 1.0),
    ];
    NurbsCurve::new(BsplineCurve::new_unchecked(
        KnotVector::bezier_knot(2),
        control_points,
    ))
}

fn weighted_point(point: Point3, weight: f64) -> Vector4 {
    Vector4::new(point.x * weight, point.y * weight, point.z * weight, weight)
}

/// Unit vectors used as the local frame of a conic.
fn normalized_frame(axis: Vector3, other: Vector3) -> Option<(Vector3, Vector3)> {
    let first = (axis.magnitude2() > TOLERANCE * TOLERANCE).then(|| axis.normalize())?;
    let second = (other.magnitude2() > TOLERANCE * TOLERANCE).then(|| other.normalize())?;
    Some((first, second))
}

/// Exact rational quadratic arc of an ellipse.
///
/// The ellipse is `center + major_axis * rx * cos(t) + minor_axis * ry * sin(t)`
/// with `major_axis` and `minor_axis` interpreted as directions. `t0` and `t1`
/// are angles in radians. A span is split into rational quadratic spans of at
/// most a quarter turn; each span carries the exact middle weight
/// `cos((t_next - t_current) / 2)`.
#[must_use]
pub fn ellipse_arc(
    center: Point3,
    major_axis: Vector3,
    minor_axis: Vector3,
    rx: f64,
    ry: f64,
    t0: f64,
    t1: f64,
) -> Curve {
    let Some((u, v)) = normalized_frame(major_axis, minor_axis) else {
        return Curve::Line(Line(center, center));
    };
    if !rx.is_finite() || !ry.is_finite() || rx <= 0.0 || ry <= 0.0 {
        return Curve::Line(Line(center, center));
    }
    let evaluate = |angle: f64| center + u * (rx * angle.cos()) + v * (ry * angle.sin());
    let forward = |start: f64, end: f64| -> Curve {
        let span = end - start;
        if !span.is_finite() || span.abs() <= TOLERANCE {
            let point = evaluate(start);
            return Curve::Line(Line(point, point));
        }
        let segments = ((span.abs() / std::f64::consts::FRAC_PI_2).ceil() as usize).max(1);
        let step = span / segments as f64;
        let mut control_points = Vec::with_capacity(segments * 2 + 1);
        let mut weights = Vec::with_capacity(segments * 2 + 1);
        control_points.push(evaluate(start));
        weights.push(1.0);
        let mut segment_start = start;
        let mut segment_end;
        for index in 0..segments {
            segment_end = start + step * (index + 1) as f64;
            let middle = 0.5 * (segment_start + segment_end);
            let half = 0.5 * step;
            let weight = half.cos();
            let control =
                center + u * (rx * middle.cos() / weight) + v * (ry * middle.sin() / weight);
            control_points.push(control);
            weights.push(weight);
            control_points.push(evaluate(segment_end));
            weights.push(1.0);
            segment_start = segment_end;
        }
        let mut knots = vec![0.0; 3];
        for index in 1..segments {
            let knot = index as f64 / segments as f64;
            knots.push(knot);
            knots.push(knot);
        }
        knots.extend([1.0; 3]);
        let homogeneous: Vec<Vector4> = control_points
            .into_iter()
            .zip(weights)
            .map(|(point, weight)| weighted_point(point, weight))
            .collect();
        Curve::NurbsCurve(NurbsCurve::new(BsplineCurve::new_unchecked(
            KnotVector::from(knots),
            homogeneous,
        )))
    };
    if t1 >= t0 {
        forward(t0, t1)
    } else {
        let mut curve = forward(t1, t0);
        Invertible::invert(&mut curve);
        curve
    }
}

/// Exact rational quadratic arc of a parabola.
///
/// The parabola is `vertex + axis * focal_length * t^2 + transverse * 2 * focal_length * t`,
/// matching the geometry of [`UnitParabola`] scaled by the focal length. A
/// finite parabola segment has middle weight exactly `1`, so the rational
/// quadratic reduces to a polynomial quadratic Bezier.
#[must_use]
pub fn parabola_segment(
    vertex: Point3,
    axis: Vector3,
    transverse: Vector3,
    focal_length: f64,
    t0: f64,
    t1: f64,
) -> Curve {
    let Some((axis, transverse)) = normalized_frame(axis, transverse) else {
        return Curve::Line(Line(vertex, vertex));
    };
    if !focal_length.is_finite() || focal_length <= 0.0 || !(t0.is_finite() && t1.is_finite()) {
        return Curve::Line(Line(vertex, vertex));
    }
    let (start, end, reverse) = if t1 >= t0 {
        (t0, t1, false)
    } else {
        (t1, t0, true)
    };
    if (end - start).abs() <= TOLERANCE {
        return Curve::Line(Line(vertex, vertex));
    }
    let evaluate = |parameter: f64| {
        vertex
            + axis * (focal_length * parameter * parameter)
            + transverse * (2.0 * focal_length * parameter)
    };
    let p0 = evaluate(start);
    let p2 = evaluate(end);
    let midpoint = evaluate(0.5 * (start + end));
    let control = Point3::from_vec(midpoint.to_vec() * 2.0 - (p0.to_vec() + p2.to_vec()) * 0.5);
    let (p0, control, p2) = if reverse {
        (p2, control, p0)
    } else {
        (p0, control, p2)
    };
    Curve::NurbsCurve(rational_quadratic_bezier(p0, control, p2, 1.0))
}

/// Exact rational quadratic arc of one branch of a hyperbola.
///
/// The hyperbola is
/// `center + transverse_axis * a * cosh(t) + conjugate_axis * b * sinh(t)`.
/// A finite segment has middle rational weight `cosh((t1 - t0) / 2)`; the
/// control point follows from the midpoint value.
#[must_use]
pub fn hyperbola_segment(
    center: Point3,
    transverse_axis: Vector3,
    conjugate_axis: Vector3,
    semi_transverse: f64,
    semi_conjugate: f64,
    t0: f64,
    t1: f64,
) -> Curve {
    let Some((across, along)) = normalized_frame(transverse_axis, conjugate_axis) else {
        return Curve::Line(Line(center, center));
    };
    if !semi_transverse.is_finite()
        || !semi_conjugate.is_finite()
        || semi_transverse <= 0.0
        || semi_conjugate <= 0.0
        || !(t0.is_finite() && t1.is_finite())
    {
        return Curve::Line(Line(center, center));
    }
    let (start, end, reverse) = if t1 >= t0 {
        (t0, t1, false)
    } else {
        (t1, t0, true)
    };
    if (end - start).abs() <= TOLERANCE {
        return Curve::Line(Line(center, center));
    }
    let evaluate = |parameter: f64| {
        center
            + across * (semi_transverse * parameter.cosh())
            + along * (semi_conjugate * parameter.sinh())
    };
    let weight = (0.5 * (end - start)).cosh();
    let p0 = evaluate(start);
    let p2 = evaluate(end);
    let midpoint = evaluate(0.5 * (start + end));
    let control = Point3::from_vec(
        (midpoint.to_vec() * (2.0 + 2.0 * weight) - p0.to_vec() - p2.to_vec()) / (2.0 * weight),
    );
    let (p0, control, p2) = if reverse {
        (p2, control, p0)
    } else {
        (p0, control, p2)
    };
    Curve::NurbsCurve(rational_quadratic_bezier(p0, control, p2, weight))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn near(left: f64, right: f64, tolerance: f64, label: &str) {
        assert!(
            (left - right).abs() <= tolerance,
            "{label}: {left} vs {right}"
        );
    }

    fn near_point(left: Point3, right: Point3, tolerance: f64, label: &str) {
        assert!(
            left.distance(right) <= tolerance,
            "{label}: {left:?} vs {right:?}"
        );
    }

    fn nurbs(curve: &Curve) -> &NurbsCurve<Vector4> {
        match curve {
            Curve::NurbsCurve(curve) => curve,
            _ => panic!("conic arc must be a rational quadratic NURBS"),
        }
    }

    #[test]
    fn ellipse_arcs_are_exact_rational_quadratics() {
        let center = Point3::new(1.0, 2.0, 3.0);
        let u = Vector3::unit_x();
        let v = Vector3::unit_z();
        let rx = 4.0_f64;
        let ry = 2.0_f64;
        let arc = ellipse_arc(center, u, v, rx, ry, 0.0, std::f64::consts::FRAC_PI_2);
        let curve = nurbs(&arc);
        assert_eq!(curve.degree(), 2);
        assert_eq!(curve.control_points().len(), 3);
        let expected_weight = std::f64::consts::FRAC_1_SQRT_2;
        near(
            curve.control_points()[1].weight(),
            expected_weight,
            1.0e-15,
            "quarter ellipse weight",
        );
        near_point(
            arc.evaluate(0.0),
            center + u * rx,
            1.0e-14,
            "quarter ellipse start",
        );
        near_point(
            arc.evaluate(1.0),
            center + v * ry,
            1.0e-14,
            "quarter ellipse end",
        );
        let mid_angle = std::f64::consts::FRAC_PI_4;
        near_point(
            arc.evaluate(0.5),
            center + u * (rx * mid_angle.cos()) + v * (ry * mid_angle.sin()),
            1.0e-13,
            "quarter ellipse midpoint",
        );

        let half = ellipse_arc(center, u, v, rx, ry, 0.0, PI);
        let half_curve = nurbs(&half);
        assert_eq!(half_curve.control_points().len(), 5);
        for sample in 0..=16 {
            let t = sample as f64 / 16.0;
            let point = half.evaluate(t) - center;
            let x = point.dot(u) / rx;
            let z = point.dot(v) / ry;
            near(x * x + z * z, 1.0, 1.0e-12, "ellipse implicit equation");
        }
        near_point(
            half.evaluate(0.5),
            center + v * ry,
            1.0e-13,
            "half ellipse midpoint",
        );
        near_point(
            half.evaluate(1.0),
            center - u * rx,
            1.0e-13,
            "half ellipse end",
        );

        let reversed = ellipse_arc(center, u, v, rx, ry, PI, 0.0);
        near_point(
            reversed.evaluate(0.0),
            half.evaluate(1.0),
            1.0e-13,
            "reversed ellipse start",
        );
        near_point(
            reversed.evaluate(1.0),
            half.evaluate(0.0),
            1.0e-13,
            "reversed ellipse end",
        );
    }

    #[test]
    fn parabola_segments_have_unit_weight_and_exact_points() {
        let vertex = Point3::new(1.0, 0.0, -2.0);
        let axis = Vector3::unit_x();
        let transverse = Vector3::unit_z();
        let focal_length = 2.0_f64;
        let (t0, t1) = (-1.0_f64, 2.0_f64);
        let segment = parabola_segment(vertex, axis, transverse, focal_length, t0, t1);
        let curve = nurbs(&segment);
        assert_eq!(curve.degree(), 2);
        assert_eq!(curve.control_points().len(), 3);
        for point in curve.control_points() {
            assert_eq!(point.weight(), 1.0, "parabola control weights must be one");
        }
        let evaluate =
            |t: f64| vertex + axis * (focal_length * t * t) + transverse * (2.0 * focal_length * t);
        near_point(
            segment.evaluate(0.0),
            evaluate(t0),
            1.0e-13,
            "parabola start",
        );
        near_point(segment.evaluate(1.0), evaluate(t1), 1.0e-13, "parabola end");
        for sample in 1..8 {
            let u = sample as f64 / 8.0;
            let expected = evaluate(t0 + (t1 - t0) * u);
            near_point(segment.evaluate(u), expected, 1.0e-12, "parabola sample");
        }
        let start_tangent = evaluate(t0 + 1.0e-6) - evaluate(t0);
        let curve_tangent = segment.derivative(0.0);
        near(
            start_tangent.normalize().dot(curve_tangent.normalize()),
            1.0,
            1.0e-8,
            "parabola start tangent",
        );
    }

    #[test]
    fn hyperbola_segments_carry_exact_weights_and_tangents() {
        let center = Point3::new(0.5, -1.0, 2.0);
        let across = Vector3::unit_x();
        let along = Vector3::unit_z();
        let a = 3.0_f64;
        let b = 2.0_f64;
        let (t0, t1) = (-0.7_f64, 1.1_f64);
        let segment = hyperbola_segment(center, across, along, a, b, t0, t1);
        let curve = nurbs(&segment);
        assert_eq!(curve.degree(), 2);
        assert_eq!(curve.control_points().len(), 3);
        near(
            curve.control_points()[1].weight(),
            (0.5 * (t1 - t0)).cosh(),
            1.0e-12,
            "hyperbola middle weight",
        );
        let evaluate = |t: f64| center + across * (a * t.cosh()) + along * (b * t.sinh());
        let derivative = |t: f64| across * (a * t.sinh()) + along * (b * t.cosh());
        near_point(
            segment.evaluate(0.0),
            evaluate(t0),
            1.0e-12,
            "hyperbola start",
        );
        near_point(
            segment.evaluate(1.0),
            evaluate(t1),
            1.0e-12,
            "hyperbola end",
        );
        let midpoint_t = 0.5 * (t0 + t1);
        near_point(
            segment.evaluate(0.5),
            evaluate(midpoint_t),
            1.0e-12,
            "hyperbola midpoint",
        );
        for sample in 0..=16 {
            let u = sample as f64 / 16.0;
            let point = segment.evaluate(u) - center;
            let x = point.dot(across) / a;
            let z = point.dot(along) / b;
            near(x * x - z * z, 1.0, 1.0e-11, "hyperbola implicit equation");
        }
        near(
            derivative(t0)
                .normalize()
                .dot(segment.derivative(0.0).normalize()),
            1.0,
            1.0e-9,
            "hyperbola start tangent",
        );
        near(
            derivative(t1)
                .normalize()
                .dot(segment.derivative(1.0).normalize()),
            1.0,
            1.0e-9,
            "hyperbola end tangent",
        );
        let reversed = hyperbola_segment(center, across, along, a, b, t1, t0);
        near_point(
            reversed.evaluate(0.0),
            segment.evaluate(1.0),
            1.0e-12,
            "reversed hyperbola start",
        );
        near_point(
            reversed.evaluate(1.0),
            segment.evaluate(0.0),
            1.0e-12,
            "reversed hyperbola end",
        );
    }
}

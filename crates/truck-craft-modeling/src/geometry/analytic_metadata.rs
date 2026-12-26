//! Exact analytic carrier metadata for B-rep faces and edges.

use super::*;
use std::f64::consts::TAU;

fn face_surface_kind(surface: &Surface) -> Option<AnalyticSurfaceKind> {
    surface.try_into_analytic_surface_kind()
}

fn canonical_surface(surface: &Surface) -> Option<CanonicalSurface> {
    let kind = face_surface_kind(surface)?;
    match kind {
        AnalyticSurfaceKind::Cylindrical(cylinder) => Some(CanonicalSurface::Cylinder(cylinder)),
        AnalyticSurfaceKind::Conical(cone) => Some(CanonicalSurface::Cone(cone)),
        AnalyticSurfaceKind::Spherical(sphere) => Some(CanonicalSurface::Sphere(sphere)),
        other => CanonicalSurface::from_analytic_kind(other),
    }
}

/// Returns the canonical analytic carrier metadata of a face, if recognized.
pub fn face_analytic_carrier(face: &Face) -> Option<AnalyticSurfaceKind> {
    let kind = face.with_surface(face_surface_kind)?;
    Some(match kind {
        AnalyticSurfaceKind::Plane(plane) => AnalyticSurfaceKind::Plane(plane),
        AnalyticSurfaceKind::Cylindrical(cylinder) => AnalyticSurfaceKind::Cylindrical(cylinder),
        AnalyticSurfaceKind::Conical(cone) => AnalyticSurfaceKind::Conical(cone),
        AnalyticSurfaceKind::Spherical(sphere) => AnalyticSurfaceKind::Spherical(sphere),
        AnalyticSurfaceKind::Toroidal(torus) => AnalyticSurfaceKind::Toroidal(torus),
        AnalyticSurfaceKind::SphericalRevolution(sphere) => {
            AnalyticSurfaceKind::Spherical(Sphere::new(sphere.center, sphere.radius))
        }
        AnalyticSurfaceKind::ConicalRevolution(cone) => {
            let canonical = Cone::new(cone.apex, cone.axis, cone.half_angle)?
                .with_height_range(cone.height_range);
            AnalyticSurfaceKind::Conical(canonical)
        }
        AnalyticSurfaceKind::HomogeneousExtrusion(extrusion) => {
            match CanonicalSurface::from_analytic_kind(AnalyticSurfaceKind::HomogeneousExtrusion(
                extrusion.clone(),
            )) {
                Some(CanonicalSurface::Cylinder(cylinder)) => {
                    AnalyticSurfaceKind::Cylindrical(cylinder)
                }
                _ => AnalyticSurfaceKind::HomogeneousExtrusion(extrusion),
            }
        }
    })
}

fn samples_of_curve(curve: &Curve) -> Vec<Point3> {
    let (t0, t1) = curve.range_tuple();
    (0..=32)
        .map(|index| {
            let t = t0 + (t1 - t0) * index as f64 / 32.0;
            curve.evaluate(t)
        })
        .collect()
}

fn points_collinear(points: &[Point3], tol: f64) -> Option<(Point3, Point3)> {
    let start = *points.first()?;
    let end = *points.last()?;
    let chord = end - start;
    let length = chord.magnitude();
    if !(length.is_finite() && length > tol) {
        return None;
    }
    let direction = chord / length;
    points
        .iter()
        .all(|point| {
            let relative = *point - start;
            let perpendicular = relative - direction * relative.dot(direction);
            perpendicular.magnitude() <= tol
        })
        .then_some((start, end))
}

fn circumcircle_center(p0: Point3, p1: Point3, p2: Point3) -> Option<(Point3, Vector3)> {
    let a = p1 - p0;
    let b = p2 - p0;
    let normal = a.cross(b);
    let normal2 = normal.magnitude2();
    let chord2 = a.magnitude2() * b.magnitude2();
    if !normal2.is_finite() || normal2 <= 1.0e-20 * chord2 || chord2 <= 0.0 {
        return None;
    }
    let center = p0
        + (b.cross(normal) * a.magnitude2() + normal.cross(a) * b.magnitude2()) / (2.0 * normal2);
    Some((center, normal.normalize()))
}

fn circle_from_samples(points: &[Point3], tol: f64) -> Option<AnalyticCircle> {
    let p0 = *points.first()?;
    let last = *points.last()?;
    let p1 = points
        .iter()
        .copied()
        .max_by(|lhs, rhs| lhs.distance2(p0).total_cmp(&rhs.distance2(p0)))?;
    if p1.distance(p0) <= tol {
        return None;
    }
    let p2 = points.iter().copied().max_by(|lhs, rhs| {
        let lhs_area = (p1 - p0).cross(*lhs - p0).magnitude2();
        let rhs_area = (p1 - p0).cross(*rhs - p0).magnitude2();
        lhs_area.total_cmp(&rhs_area)
    })?;
    let (center, mut axis) = circumcircle_center(p0, p1, p2)?;
    let radius = center.distance(p0);
    if !radius.is_finite() || radius <= tol {
        return None;
    }
    if points.iter().any(|point| {
        let relative = *point - center;
        (relative.magnitude() - radius).abs() > tol || relative.dot(axis).abs() > tol
    }) {
        return None;
    }
    let x_direction = (p0 - center) / radius;
    let mut y_direction = axis.cross(x_direction).normalize();
    let mid_point = points[points.len() / 2];
    let mid_relative = mid_point - center;
    let mid_angle = mid_relative
        .dot(y_direction)
        .atan2(mid_relative.dot(x_direction));
    if mid_angle < -1.0e-9 {
        axis = -axis;
        y_direction = axis.cross(x_direction).normalize();
    }
    let closed = p0.distance(last) <= tol * 8.0;
    let mut end_angle = 0.0_f64;
    let mut previous = 0.0_f64;
    for point in points.iter().skip(1) {
        let relative = *point - center;
        let mut angle = relative.dot(y_direction).atan2(relative.dot(x_direction));
        while angle < previous - std::f64::consts::PI {
            angle += TAU;
        }
        while angle > previous + std::f64::consts::PI {
            angle -= TAU;
        }
        if angle < previous - 1.0e-9 && previous < 1.0e-9 {
            angle += TAU;
        }
        previous = angle;
        end_angle = angle;
    }
    if closed {
        end_angle = TAU;
    } else if end_angle <= 0.0 {
        end_angle += TAU;
    }
    Some(AnalyticCircle {
        center,
        axis,
        radius,
        x_direction,
        y_direction,
        start_angle: 0.0,
        end_angle,
        closed,
    })
}

fn solve_linear(mut matrix: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let size = matrix.len();
    for column in 0..size {
        let mut pivot_row = column;
        let mut pivot_abs = 0.0_f64;
        for (row, row_values) in matrix.iter().enumerate().skip(column) {
            let value = row_values[column].abs();
            if value > pivot_abs {
                pivot_abs = value;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1.0e-18 {
            return None;
        }
        if pivot_row != column {
            matrix.swap(column, pivot_row);
        }
        let pivot = matrix[column][column];
        for row in column + 1..size {
            let factor = matrix[row][column] / pivot;
            for entry in column..=size {
                matrix[row][entry] -= factor * matrix[column][entry];
            }
        }
    }
    let mut solution = vec![0.0_f64; size];
    for row in (0..size).rev() {
        let mut value = matrix[row][size];
        for column in row + 1..size {
            value -= matrix[row][column] * solution[column];
        }
        solution[row] = value / matrix[row][row];
    }
    solution
        .iter()
        .all(|value| value.is_finite())
        .then_some(solution)
}

fn ellipse_from_samples(points: &[Point3], tol: f64) -> Option<AnalyticEllipse> {
    if points.len() < 6 {
        return None;
    }
    let p0 = *points.first()?;
    let p1 = points
        .iter()
        .copied()
        .max_by(|lhs, rhs| lhs.distance2(p0).total_cmp(&rhs.distance2(p0)))?;
    if p1.distance(p0) <= tol {
        return None;
    }
    let p2 = points.iter().copied().max_by(|lhs, rhs| {
        let lhs_area = (p1 - p0).cross(*lhs - p0).magnitude2();
        let rhs_area = (p1 - p0).cross(*rhs - p0).magnitude2();
        lhs_area.total_cmp(&rhs_area)
    })?;
    let normal = (p1 - p0).cross(p2 - p0);
    if normal.magnitude2() <= 1.0e-18 * (p1 - p0).magnitude2() * (p2 - p0).magnitude2() {
        return None;
    }
    let normal = normal.normalize();
    let u = (p1 - p0).normalize();
    let v = normal.cross(u).normalize();
    let mean = points
        .iter()
        .fold(Vector3::zero(), |sum, point| sum + (point - p0))
        / points.len() as f64;
    let origin = p0 + mean;
    let coords: Vec<(f64, f64)> = points
        .iter()
        .map(|point| {
            let relative = *point - origin;
            (relative.dot(u), relative.dot(v))
        })
        .collect();
    let mut normal_matrix = vec![vec![0.0_f64; 5]; 5];
    let mut rhs = [0.0_f64; 5];
    for &(x, y) in &coords {
        let row = [x * x, x * y, y * y, x, y];
        for i in 0..5 {
            rhs[i] -= row[i];
            for j in 0..5 {
                normal_matrix[i][j] += row[i] * row[j];
            }
        }
    }
    let mut system: Vec<Vec<f64>> = normal_matrix
        .into_iter()
        .zip(rhs)
        .map(|(mut row, value)| {
            row.push(value);
            row
        })
        .collect();
    let coefficients = solve_linear(std::mem::take(&mut system))?;
    let [a, b, c, d, e]: [f64; 5] = coefficients.try_into().ok()?;
    let det = 4.0 * a * c - b * b;
    if det.abs() <= 1.0e-18 {
        return None;
    }
    let center_x = (b * e - 2.0 * c * d) / det;
    let center_y = (b * d - 2.0 * a * e) / det;
    let constant = 1.0 + 0.5 * (d * center_x + e * center_y);
    // Shift the conic to its center: A x^2 + B xy + C y^2 + constant = 0.
    let q_xx = a;
    let q_xy = 0.5 * b;
    let q_yy = c;
    let trace = q_xx + q_yy;
    let diff = q_xx - q_yy;
    let radius_term = (diff * diff + 4.0 * q_xy * q_xy).sqrt();
    let lambda1 = 0.5 * (trace - radius_term);
    let lambda2 = 0.5 * (trace + radius_term);
    if lambda1.abs() <= 1.0e-18 || lambda2.abs() <= 1.0e-18 {
        return None;
    }
    let theta = 0.5 * (2.0 * q_xy).atan2(q_xx - q_yy);
    let dir0 = Vector3::new(theta.cos(), theta.sin(), 0.0);
    let dir1 = Vector3::new(-theta.sin(), theta.cos(), 0.0);
    let eig = |direction: Vector3| {
        q_xx * direction.x * direction.x
            + 2.0 * q_xy * direction.x * direction.y
            + q_yy * direction.y * direction.y
    };
    let eig0 = eig(dir0);
    let eig1 = eig(dir1);
    if eig0.abs() <= 1.0e-18 || eig1.abs() <= 1.0e-18 {
        return None;
    }
    let radius0_sq = -constant / eig0;
    let radius1_sq = -constant / eig1;
    if !(radius0_sq.is_finite() && radius1_sq.is_finite() && radius0_sq > 0.0 && radius1_sq > 0.0) {
        return None;
    }
    let (major_2d, tangent_2d, major2, minor2) = if radius0_sq >= radius1_sq {
        (dir0, dir1, radius0_sq, radius1_sq)
    } else {
        (dir1, dir0, radius1_sq, radius0_sq)
    };
    let major_radius = major2.sqrt();
    let minor_radius = minor2.sqrt();
    if (major_radius - minor_radius) <= tol {
        return None;
    }
    let center = origin + u * center_x + v * center_y;
    let major_direction = (u * major_2d.x + v * major_2d.y).normalize();
    let mut tangent_direction = (u * tangent_2d.x + v * tangent_2d.y).normalize();
    let mut axis = major_direction.cross(tangent_direction).normalize();
    let mut minor_direction = tangent_direction;
    let angle_at = |point: Point3, center: Point3, major: Vector3, minor: Vector3| -> f64 {
        let relative = point - center;
        (relative.dot(minor) / minor_radius).atan2(relative.dot(major) / major_radius)
    };
    let mid = points[points.len() / 2];
    let mid_angle = angle_at(mid, center, major_direction, minor_direction);
    if mid_angle < 0.0 {
        axis = -axis;
        tangent_direction = -tangent_direction;
        minor_direction = tangent_direction;
    }
    let start_angle = angle_at(p0, center, major_direction, minor_direction).rem_euclid(TAU);
    let mut end_angle = angle_at(*points.last()?, center, major_direction, minor_direction);
    while end_angle < start_angle {
        end_angle += TAU;
    }
    let closed = p0.distance(*points.last()?) <= tol * 8.0;
    if closed {
        end_angle = start_angle + TAU;
    }
    let residual = points.iter().all(|point| {
        let relative = *point - center;
        let x = relative.dot(major_direction) / major_radius;
        let y = relative.dot(minor_direction) / minor_radius;
        let plane = relative.dot(axis).abs();
        ((x * x + y * y - 1.0).abs() <= 1.0e-3) && (plane <= tol * 4.0)
    });
    residual.then_some(AnalyticEllipse {
        center,
        axis,
        major_direction,
        major_radius,
        minor_direction,
        minor_radius,
        start_angle,
        end_angle,
        closed,
    })
}

fn curve_to_bspline(curve: &Curve) -> BsplineCurve<Point3> {
    let homogeneous = curve.lift_up();
    let points: Vec<Point3> = homogeneous
        .control_points()
        .iter()
        .map(|point| {
            if point.w.abs() > f64::EPSILON {
                Point3::new(point.x / point.w, point.y / point.w, point.z / point.w)
            } else {
                Point3::origin()
            }
        })
        .collect();
    BsplineCurve::new(homogeneous.knot_vector().clone(), points)
}

fn recognize_curve(curve: &Curve) -> AnalyticCurveKind {
    let points = samples_of_curve(curve);
    let bounds: BoundingBox<Point3> = points.iter().copied().collect();
    let scale = bounds.diameter().max(1.0);
    let line_tol = 1.0e-6 * scale;
    if let Some((start, end)) = points_collinear(&points, line_tol) {
        return AnalyticCurveKind::Line(Line(start, end));
    }
    if let Some(circle) = circle_from_samples(&points, 1.0e-5 * scale) {
        return AnalyticCurveKind::Circle(circle);
    }
    if let Some(ellipse) = ellipse_from_samples(&points, 1.0e-5 * scale) {
        return AnalyticCurveKind::Ellipse(ellipse);
    }
    AnalyticCurveKind::BSpline(curve_to_bspline(curve))
}

fn circle_on_plane_cylinder(
    plane: Plane,
    cylinder: Cylinder,
    start: Point3,
    end: Point3,
    tol: f64,
) -> Option<AnalyticCircle> {
    let normal = plane.normal().normalize();
    let axis = cylinder.axis();
    let denominator = normal.dot(axis);
    if denominator.abs() <= 1.0e-6 || denominator.abs() < 1.0 - 1.0e-6 {
        return None;
    }
    let t = normal.dot(plane.origin() - cylinder.origin()) / denominator;
    let center = cylinder.origin() + axis * t;
    let radius = cylinder.radius();
    let closed = start.distance(end) <= tol * 8.0;
    if start.distance(center) < radius * 0.5 || end.distance(center) < radius * 0.5 {
        return None;
    }
    let mut direction = (start - center) - axis * (start - center).dot(axis);
    if direction.magnitude() <= tol {
        return None;
    }
    direction = direction.normalize();
    let x_direction = direction;
    let y_direction = axis.cross(x_direction).normalize();
    let angle_of = |point: Point3| -> f64 {
        let relative = point - center;
        relative.dot(y_direction).atan2(relative.dot(x_direction))
    };
    let mut end_angle = angle_of(end);
    if closed {
        end_angle = TAU;
    } else {
        while end_angle < 0.0 {
            end_angle += TAU;
        }
        if end_angle <= 1.0e-9 {
            end_angle += TAU;
        }
    }
    Some(AnalyticCircle {
        center,
        axis,
        radius,
        x_direction,
        y_direction,
        start_angle: 0.0,
        end_angle,
        closed,
    })
}

fn ellipse_on_plane_cylinder(
    plane: Plane,
    cylinder: Cylinder,
    start: Point3,
    end: Point3,
    tol: f64,
) -> Option<AnalyticEllipse> {
    let normal = plane.normal().normalize();
    let axis = cylinder.axis();
    let denominator = normal.dot(axis);
    if denominator.abs() <= 1.0e-6 || denominator.abs() >= 1.0 - 1.0e-6 {
        return None;
    }
    let t = normal.dot(plane.origin() - cylinder.origin()) / denominator;
    let center = cylinder.origin() + axis * t;
    let radius = cylinder.radius();
    let minor_radius = radius;
    let major_radius = radius / denominator.abs();
    let projected = axis - normal * axis.dot(normal);
    let major_direction = projected.normalize();
    let minor_direction = normal.cross(major_direction).normalize();
    let angle_of = |point: Point3| -> f64 {
        let relative = point - center;
        let x = relative.dot(major_direction) / major_radius;
        let y = relative.dot(minor_direction) / minor_radius;
        let mut angle = y.atan2(x);
        if angle < 0.0 {
            angle += TAU;
        }
        angle
    };
    let start_relative = start - center;
    let start_residual = ((start_relative.dot(major_direction) / major_radius).powi(2)
        + (start_relative.dot(minor_direction) / minor_radius).powi(2)
        - 1.0)
        .abs();
    let end_relative = end - center;
    let end_residual = ((end_relative.dot(major_direction) / major_radius).powi(2)
        + (end_relative.dot(minor_direction) / minor_radius).powi(2)
        - 1.0)
        .abs();
    if start_residual > 1.0e-3 || end_residual > 1.0e-3 {
        return None;
    }
    let closed = start.distance(end) <= tol * 8.0;
    let mut end_angle = angle_of(end);
    if closed {
        end_angle = TAU;
    } else if end_angle <= 1.0e-9 {
        end_angle += TAU;
    }
    Some(AnalyticEllipse {
        center,
        axis: normal,
        major_direction,
        major_radius,
        minor_direction,
        minor_radius,
        start_angle: 0.0,
        end_angle,
        closed,
    })
}

fn circle_on_plane_sphere(
    plane: Plane,
    sphere: Sphere,
    start: Point3,
    end: Point3,
    tol: f64,
) -> Option<AnalyticCircle> {
    let normal = plane.normal().normalize();
    let center = sphere.center();
    let signed = (center - plane.origin()).dot(normal);
    let radius2 = sphere.radius() * sphere.radius() - signed * signed;
    if radius2 <= tol * tol {
        return None;
    }
    let center = center - normal * signed;
    let radius = radius2.sqrt();
    if start.distance(center) < radius * 0.5 || end.distance(center) < radius * 0.5 {
        return None;
    }
    let x_direction = ((start - center) - normal * (start - center).dot(normal)).normalize();
    let y_direction = normal.cross(x_direction).normalize();
    let angle_of = |point: Point3| -> f64 {
        let relative = point - center;
        relative.dot(y_direction).atan2(relative.dot(x_direction))
    };
    let closed = start.distance(end) <= tol * 8.0;
    let mut end_angle = angle_of(end);
    if closed {
        end_angle = TAU;
    } else {
        while end_angle < 0.0 {
            end_angle += TAU;
        }
        if end_angle <= 1.0e-9 {
            end_angle += TAU;
        }
    }
    Some(AnalyticCircle {
        center,
        axis: normal,
        radius,
        x_direction,
        y_direction,
        start_angle: 0.0,
        end_angle,
        closed,
    })
}

fn analytic_intersection_curve(
    curve: &Curve,
    start: Point3,
    end: Point3,
    tol: f64,
) -> Option<AnalyticCurveKind> {
    let Curve::IntersectionCurve(intersection) = curve else {
        return None;
    };
    let first = canonical_surface(intersection.surface0().as_ref())?;
    let second = canonical_surface(intersection.surface1().as_ref())?;
    match (first, second) {
        (CanonicalSurface::Plane(plane), CanonicalSurface::Cylinder(cylinder))
        | (CanonicalSurface::Cylinder(cylinder), CanonicalSurface::Plane(plane)) => {
            circle_on_plane_cylinder(plane, cylinder, start, end, tol)
                .map(AnalyticCurveKind::Circle)
                .or_else(|| {
                    ellipse_on_plane_cylinder(plane, cylinder, start, end, tol)
                        .map(AnalyticCurveKind::Ellipse)
                })
        }
        (CanonicalSurface::Plane(plane), CanonicalSurface::Sphere(sphere))
        | (CanonicalSurface::Sphere(sphere), CanonicalSurface::Plane(plane)) => {
            circle_on_plane_sphere(plane, sphere, start, end, tol).map(AnalyticCurveKind::Circle)
        }
        (CanonicalSurface::Plane(a), CanonicalSurface::Plane(b)) => {
            let direction = a.normal().cross(b.normal());
            if direction.magnitude() <= 1.0e-8 {
                None
            } else {
                Some(AnalyticCurveKind::Line(Line(start, end)))
            }
        }
        _ => None,
    }
}

/// Returns the canonical analytic curve metadata of an edge, if recognized.
pub fn edge_analytic_curve(edge: &Edge) -> Option<AnalyticCurveKind> {
    let curve = edge.oriented_curve();
    let start = edge.front().point();
    let end = edge.back().point();
    if let Curve::Line(line) = edge.curve() {
        let line = if edge.orientation() {
            line
        } else {
            Line(line.1, line.0)
        };
        return Some(AnalyticCurveKind::Line(line));
    }
    let bounds: BoundingBox<Point3> = vec![start, end].into_iter().collect();
    let scale = bounds.diameter().max(1.0);
    let tol = 1.0e-6 * scale;
    if let Some(kind) = analytic_intersection_curve(&curve, start, end, tol) {
        return Some(kind);
    }
    let points = samples_of_curve(&curve);
    let bounds: BoundingBox<Point3> = points.iter().copied().collect();
    let scale = bounds.diameter().max(1.0);
    if let Some((line_start, line_end)) = points_collinear(&points, 1.0e-6 * scale) {
        return Some(AnalyticCurveKind::Line(Line(line_start, line_end)));
    }
    circle_from_samples(&points, 1.0e-5 * scale)
        .map(AnalyticCurveKind::Circle)
        .or_else(|| ellipse_from_samples(&points, 1.0e-5 * scale).map(AnalyticCurveKind::Ellipse))
        .or_else(|| Some(recognize_curve(&curve)))
}

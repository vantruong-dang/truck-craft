//! Exact analytic revolutions and circular-arc sweeps.
//!
//! The builders in this module keep one B-Rep face per analytic profile
//! segment instead of subdividing the sweep angle. A line profile becomes a
//! plane, cylinder or cone surface of revolution, a closed circular profile
//! becomes one toroidal surface, and every other profile carrier becomes one
//! surface of revolution.

use crate::geom_impls;
use crate::*;
use std::f64::consts::{PI, TAU};
use truck_craft_topology::{Edge, Face, Shell, Solid, Vertex, Wire};

/// Revolve or sweep angle accepted by [`revolve_analytic`] and
/// [`sweep_along_arc_analytic`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticRevolveAngle(pub f64);

impl From<f64> for AnalyticRevolveAngle {
    fn from(angle: f64) -> Self {
        Self(angle)
    }
}

impl From<Rad<f64>> for AnalyticRevolveAngle {
    fn from(angle: Rad<f64>) -> Self {
        Self(angle.0)
    }
}

impl From<builder::SweepAngle> for AnalyticRevolveAngle {
    fn from(angle: builder::SweepAngle) -> Self {
        match angle {
            builder::SweepAngle::Closed => Self(TAU),
            builder::SweepAngle::Partial(radians) => Self(radians.0),
        }
    }
}

type ModelingSolid = Solid<Point3, Curve, Surface>;
type ModelingWire = Wire<Point3, Curve>;
type ModelingEdge = Edge<Point3, Curve>;

/// A planar profile boundary accepted by [`revolve_analytic`] and
/// [`sweep_along_arc_analytic`].
pub trait ArcSweepProfile {
    /// Returns the profile boundary wires.
    fn arc_sweep_wires(&self) -> Vec<ModelingWire>;
}

impl ArcSweepProfile for ModelingWire {
    fn arc_sweep_wires(&self) -> Vec<ModelingWire> {
        vec![self.clone()]
    }
}

impl ArcSweepProfile for Face<Point3, Curve, Surface> {
    fn arc_sweep_wires(&self) -> Vec<ModelingWire> {
        self.absolute_boundaries().clone()
    }
}

#[derive(Clone)]
struct ProfileSegment {
    start: Point3,
    end: Point3,
    curve: Curve,
}

#[derive(Clone, Copy)]
struct CircleProfile {
    center: Point3,
    radius: f64,
    normal: Vector3,
}

fn radial_parts(point: Point3, origin: Point3, axis: Vector3) -> (Vector3, f64) {
    let offset = point - origin;
    let axial = offset.dot(axis);
    let radial = offset - axis * axial;
    (radial, axial)
}

fn on_axis(point: Point3, origin: Point3, axis: Vector3) -> bool {
    let (radial, _) = radial_parts(point, origin, axis);
    radial.magnitude() <= TOLERANCE * 1.0e3 * (1.0 + point.to_vec().magnitude())
}

fn rotate_point(point: Point3, origin: Point3, axis: Vector3, angle: f64) -> Point3 {
    let rotation = Matrix3::from_axis_angle(axis, Rad(angle));
    origin + rotation * (point - origin)
}

fn rotate_vector(vector: Vector3, axis: Vector3, angle: f64) -> Vector3 {
    Matrix3::from_axis_angle(axis, Rad(angle)) * vector
}

fn rotation_transform(origin: Point3, axis: Vector3, angle: f64) -> Matrix4 {
    Matrix4::from_translation(origin.to_vec())
        * Matrix4::from_axis_angle(axis, Rad(angle))
        * Matrix4::from_translation(-origin.to_vec())
}

fn curve_samples(curve: &Curve, steps: usize) -> Vec<Point3> {
    let (t0, t1) = curve.range_tuple();
    (0..=steps)
        .map(|index| curve.evaluate(t0 + (t1 - t0) * index as f64 / steps as f64))
        .collect()
}

fn curve_on_axis(curve: &Curve, origin: Point3, axis: Vector3) -> bool {
    curve_samples(curve, 8)
        .into_iter()
        .all(|point| on_axis(point, origin, axis))
}

fn circle_through_three(
    first: Point3,
    second: Point3,
    third: Point3,
) -> Option<(Point3, Vector3, f64)> {
    let v0 = second - first;
    let v1 = third - first;
    let normal = v0.cross(v1);
    let det = normal.magnitude2();
    if det <= f64::EPSILON {
        return None;
    }
    let a2 = v0.magnitude2();
    let ab = v0.dot(v1);
    let b2 = v1.magnitude2();
    let center_alpha = b2 * (a2 - ab) / (2.0 * det);
    let center_beta = a2 * (b2 - ab) / (2.0 * det);
    let center = first + v0 * center_alpha + v1 * center_beta;
    let radius = center.distance(first);
    let normal = normal.normalize();
    (radius.is_finite() && radius > TOLERANCE).then_some((center, normal, radius))
}

fn detect_circle_wire(wire: &ModelingWire) -> Option<CircleProfile> {
    if !wire.is_closed() {
        return None;
    }
    let mut points = Vec::new();
    for edge in wire.edge_iter() {
        points.extend(curve_samples(&edge.curve(), 8));
    }
    let first = *points.first()?;
    let second = *points
        .iter()
        .max_by(|a, b| a.distance2(first).total_cmp(&b.distance2(first)))?;
    if first.distance(second) <= TOLERANCE {
        return None;
    }
    let chord = second - first;
    let third = *points.iter().max_by(|a, b| {
        let da = (*a - first).cross(chord).magnitude2();
        let db = (*b - first).cross(chord).magnitude2();
        da.total_cmp(&db)
    })?;
    let (center, normal, radius) = circle_through_three(first, second, third)?;
    let tolerance = 1.0e-6 * (1.0 + radius);
    let all_on_circle = points.iter().all(|point| {
        let offset = *point - center;
        (offset.magnitude() - radius).abs() <= tolerance && offset.dot(normal).abs() <= tolerance
    });
    all_on_circle.then_some(CircleProfile {
        center,
        radius,
        normal,
    })
}

fn closed_circle_wire(center: Point3, normal: Vector3, start_point: Point3) -> ModelingWire {
    let opposite = rotate_point(start_point, center, normal, PI);
    let first_vertex = Vertex::new(start_point);
    let second_vertex = Vertex::new(opposite);
    let first_curve: Curve =
        geom_impls::circle_arc(start_point, center, normal, Rad(PI)).to_same_geometry();
    let second_curve: Curve =
        geom_impls::circle_arc(opposite, center, normal, Rad(PI)).to_same_geometry();
    let first_edge = Edge::new_unchecked(&first_vertex, &second_vertex, first_curve);
    let second_edge = Edge::new_unchecked(&second_vertex, &first_vertex, second_curve);
    ModelingWire::from(vec![first_edge, second_edge])
}

fn try_revolve_circle_profile(
    circle: CircleProfile,
    origin: Point3,
    axis: Vector3,
    sweep: f64,
    full: bool,
) -> Option<ModelingSolid> {
    if circle.normal.dot(axis).abs() > 1.0e-5 {
        return None;
    }
    let (radial, _) = radial_parts(circle.center, origin, axis);
    let major = radial.magnitude();
    if major <= TOLERANCE || major <= circle.radius + TOLERANCE {
        return None;
    }
    let radial_unit = radial / major;
    if circle.normal.dot(radial_unit).abs() > 1.0e-5 {
        return None;
    }
    let foot = circle.center - radial;
    let tangent = axis.cross(radial_unit);
    let transform = Matrix4::from_cols(
        radial_unit.extend(0.0),
        tangent.extend(0.0),
        axis.extend(0.0),
        foot.to_homogeneous(),
    );
    let surface = Surface::ToroidalSurface(Processor::with_transform(
        Torus::new(Point3::origin(), major, circle.radius),
        transform,
    ));
    if full {
        let face = Face::new_unchecked(Vec::new(), surface);
        return Some(Solid::new_unchecked(vec![Shell::from(vec![face])]));
    }
    let start_normal = radial_unit.cross(axis);
    let start_outer = circle.center + radial_unit * circle.radius;
    let start_circle = closed_circle_wire(circle.center, start_normal, start_outer);
    let end_center = rotate_point(circle.center, origin, axis, sweep);
    let end_radial = rotate_vector(radial_unit, axis, sweep);
    let end_normal = end_radial.cross(axis);
    let end_outer = end_center + end_radial * circle.radius;
    let end_circle = closed_circle_wire(end_center, end_normal, end_outer);

    let mut torus_start = start_circle.clone();
    torus_start.invert();
    let torus_face = Face::new_unchecked(vec![torus_start, end_circle.clone()], surface);
    let start_plane: Surface = Plane::new(
        circle.center,
        circle.center + radial_unit,
        circle.center + axis,
    )
    .to_same_geometry();
    let start_cap = Face::new_unchecked(vec![start_circle], start_plane);
    let end_plane: Surface =
        Plane::new(end_center, end_center + end_radial, end_center - axis).to_same_geometry();
    let mut end_cap_wire = end_circle;
    end_cap_wire.invert();
    let end_cap = Face::new_unchecked(vec![end_cap_wire], end_plane);
    Some(Solid::new_unchecked(vec![Shell::from(vec![
        torus_face, start_cap, end_cap,
    ])]))
}

fn profile_segments(profile: &ModelingWire) -> Option<(Vec<ProfileSegment>, bool)> {
    let segments: Vec<ProfileSegment> = profile
        .edge_iter()
        .map(|edge| ProfileSegment {
            start: edge.front().point(),
            end: edge.back().point(),
            curve: edge.oriented_curve(),
        })
        .collect();
    if segments.is_empty() {
        return None;
    }
    let closed = profile.is_closed();
    Some((segments, closed))
}

fn close_profile_segments(
    mut segments: Vec<ProfileSegment>,
    closed: bool,
    origin: Point3,
    axis: Vector3,
) -> Option<Vec<ProfileSegment>> {
    if !closed {
        let first = segments.first()?.start;
        let last = segments.last()?.end;
        let foot_last = origin + axis * (last - origin).dot(axis);
        let foot_first = origin + axis * (first - origin).dot(axis);
        let mut current = last;
        for next in [foot_last, foot_first, first] {
            let distance = current.distance(next);
            if distance > TOLERANCE {
                segments.push(ProfileSegment {
                    start: current,
                    end: next,
                    curve: Curve::Line(Line(current, next)),
                });
                current = next;
            }
        }
        if current.distance(first) > TOLERANCE * 10.0 {
            return None;
        }
    }
    let first_start = segments.first()?.start;
    let last_end = segments.last()?.end;
    if first_start.distance(last_end) > TOLERANCE * 100.0 * (1.0 + first_start.to_vec().magnitude())
    {
        return None;
    }
    Some(segments)
}

fn profile_area(
    segments: &[ProfileSegment],
    origin: Point3,
    axis: Vector3,
    radial: Vector3,
) -> f64 {
    let mut area = 0.0;
    let mut previous: Option<(f64, f64)> = None;
    let mut first: Option<(f64, f64)> = None;
    for segment in segments {
        let (t0, t1) = segment.curve.range_tuple();
        for index in 0..=8 {
            let point = segment.curve.evaluate(t0 + (t1 - t0) * index as f64 / 8.0);
            let relative = point - origin;
            let coordinate = (relative.dot(radial), relative.dot(axis));
            if let Some(previous) = previous {
                area += previous.0 * coordinate.1 - previous.1 * coordinate.0;
            } else {
                first = Some(coordinate);
            }
            previous = Some(coordinate);
        }
    }
    if let (Some(first), Some(last)) = (first, previous) {
        area += last.0 * first.1 - last.1 * first.0;
    }
    area * 0.5
}

fn reverse_profile(segments: &mut [ProfileSegment]) {
    segments.reverse();
    for segment in segments.iter_mut() {
        std::mem::swap(&mut segment.start, &mut segment.end);
        segment.curve.invert();
    }
}

fn profile_is_meridian_planar(
    segments: &[ProfileSegment],
    origin: Point3,
    axis: Vector3,
    radial: Vector3,
) -> bool {
    let tolerance = TOLERANCE * 1.0e3;
    segments.iter().all(|segment| {
        curve_samples(&segment.curve, 4).into_iter().all(|point| {
            let relative = point - origin;
            let normal_offset =
                relative - radial * relative.dot(radial) - axis * relative.dot(axis);
            normal_offset.magnitude() <= tolerance * (1.0 + point.to_vec().magnitude())
        })
    })
}

fn surface_for_profile_segment(curve: &Curve, origin: Point3, axis: Vector3) -> Option<Surface> {
    if let Curve::Line(line) = curve {
        let direction = line.1 - line.0;
        let length = direction.magnitude();
        if length <= TOLERANCE {
            return None;
        }
        let unit_direction = direction / length;
        if unit_direction.dot(axis).abs() <= 1.0e-9 {
            let radial0 = radial_parts(line.0, origin, axis).0;
            let radial1 = radial_parts(line.1, origin, axis).0;
            let radial_reference = if radial0.magnitude() > radial1.magnitude() {
                radial0
            } else {
                radial1
            };
            if radial_reference.magnitude() <= TOLERANCE {
                return None;
            }
            let radial_unit = radial_reference.normalize();
            if radial0.magnitude() > TOLERANCE
                && radial0.normalize().cross(radial_unit).magnitude() > 1.0e-5
            {
                return None;
            }
            if radial1.magnitude() > TOLERANCE
                && radial1.normalize().cross(radial_unit).magnitude() > 1.0e-5
            {
                return None;
            }
            let radial_step = direction.dot(radial_unit);
            if radial_step.abs() <= TOLERANCE * length {
                return None;
            }
            let normal = if radial_step > 0.0 { axis } else { -axis };
            let plane_origin = origin + axis * (line.0 - origin).dot(axis);
            let second_axis = normal.cross(radial_unit);
            return Some(
                Plane::new(
                    plane_origin,
                    plane_origin + radial_unit,
                    plane_origin + second_axis,
                )
                .to_same_geometry(),
            );
        }
    }
    let revolution = RevolutionSurface::by_revolution(curve.clone(), origin, axis);
    Some(revolution.to_same_geometry())
}

fn orbit_wire(point: Point3, origin: Point3, axis: Vector3) -> ModelingWire {
    let opposite = rotate_point(point, origin, axis, PI);
    let first_vertex = Vertex::new(point);
    let second_vertex = Vertex::new(opposite);
    let first_curve: Curve =
        geom_impls::circle_arc(point, origin, axis, Rad(PI)).to_same_geometry();
    let second_curve: Curve =
        geom_impls::circle_arc(opposite, origin, axis, Rad(PI)).to_same_geometry();
    let first_edge = Edge::new_unchecked(&first_vertex, &second_vertex, first_curve);
    let second_edge = Edge::new_unchecked(&second_vertex, &first_vertex, second_curve);
    ModelingWire::from(vec![first_edge, second_edge])
}

fn try_revolve_full_profile(
    segments: &[ProfileSegment],
    origin: Point3,
    axis: Vector3,
) -> Option<ModelingSolid> {
    let count = segments.len();
    let knots: Vec<Point3> = segments.iter().map(|segment| segment.start).collect();
    let on_axis: Vec<bool> = knots
        .iter()
        .map(|point| on_axis(*point, origin, axis))
        .collect();
    let orbits: Vec<Option<ModelingWire>> = knots
        .iter()
        .enumerate()
        .map(|(index, point)| (!on_axis[index]).then(|| orbit_wire(*point, origin, axis)))
        .collect();
    let mut faces = Vec::new();
    for index in 0..count {
        let segment = &segments[index];
        if curve_on_axis(&segment.curve, origin, axis) {
            continue;
        }
        let surface = surface_for_profile_segment(&segment.curve, origin, axis)?;
        let mut wires = Vec::new();
        if let Some(orbit) = &orbits[index] {
            let mut inverted = orbit.clone();
            inverted.invert();
            wires.push(inverted);
        }
        if let Some(orbit) = &orbits[(index + 1) % count] {
            wires.push(orbit.clone());
        }
        faces.push(Face::new_unchecked(wires, surface));
    }
    (!faces.is_empty()).then(|| Solid::new_unchecked(vec![Shell::from(faces)]))
}

fn try_revolve_partial_profile(
    segments: &[ProfileSegment],
    origin: Point3,
    axis: Vector3,
    sweep: f64,
    radial: Vector3,
) -> Option<ModelingSolid> {
    if !profile_is_meridian_planar(segments, origin, axis, radial) {
        return None;
    }
    let count = segments.len();
    let knots: Vec<Point3> = segments.iter().map(|segment| segment.start).collect();
    let on_axis: Vec<bool> = knots
        .iter()
        .map(|point| on_axis(*point, origin, axis))
        .collect();
    let start_vertices: Vec<Vertex<Point3>> =
        knots.iter().map(|point| Vertex::new(*point)).collect();
    let end_vertices: Vec<Vertex<Point3>> = knots
        .iter()
        .enumerate()
        .map(|(index, point)| {
            if on_axis[index] {
                start_vertices[index].clone()
            } else {
                Vertex::new(rotate_point(*point, origin, axis, sweep))
            }
        })
        .collect();
    let orbits: Vec<Option<ModelingEdge>> = knots
        .iter()
        .enumerate()
        .map(|(index, point)| {
            if on_axis[index] {
                return None;
            }
            let curve: Curve =
                geom_impls::circle_arc(*point, origin, axis, Rad(sweep)).to_same_geometry();
            Some(Edge::new_unchecked(
                &start_vertices[index],
                &end_vertices[index],
                curve,
            ))
        })
        .collect();
    let transform = rotation_transform(origin, axis, sweep);
    let mut start_edges = Vec::with_capacity(count);
    let mut end_edges = Vec::with_capacity(count);
    for index in 0..count {
        let segment = &segments[index];
        let next = (index + 1) % count;
        let start_edge = Edge::new_unchecked(
            &start_vertices[index],
            &start_vertices[next],
            segment.curve.clone(),
        );
        let end_edge = if curve_on_axis(&segment.curve, origin, axis) {
            start_edge.clone()
        } else {
            let rotated: Curve = segment.curve.clone().transformed(transform);
            Edge::new_unchecked(&end_vertices[index], &end_vertices[next], rotated)
        };
        start_edges.push(start_edge);
        end_edges.push(end_edge);
    }
    let mut faces = Vec::new();
    for index in 0..count {
        let segment = &segments[index];
        if curve_on_axis(&segment.curve, origin, axis) {
            continue;
        }
        let surface = surface_for_profile_segment(&segment.curve, origin, axis)?;
        let next = (index + 1) % count;
        let mut edges = Vec::new();
        edges.push(start_edges[index].clone());
        if let Some(orbit) = &orbits[next] {
            edges.push(orbit.clone());
        }
        edges.push(end_edges[index].inverse());
        if let Some(orbit) = &orbits[index] {
            edges.push(orbit.inverse());
        }
        let wire = ModelingWire::from(edges);
        faces.push(Face::new_unchecked(vec![wire], surface));
    }
    let start_loop_wire = ModelingWire::from(start_edges);
    let end_loop_wire = ModelingWire::from(end_edges);
    let start_plane: Surface =
        Plane::new(origin, origin + radial, origin + axis).to_same_geometry();
    let mut start_cap_wire = start_loop_wire;
    start_cap_wire.invert();
    let start_cap = Face::new_unchecked(vec![start_cap_wire], start_plane);
    let end_radial = rotate_vector(radial, axis, sweep);
    let end_plane: Surface =
        Plane::new(origin, origin + end_radial, origin - axis).to_same_geometry();
    let end_cap = Face::new_unchecked(vec![end_loop_wire], end_plane);
    faces.push(start_cap);
    faces.push(end_cap);
    Some(Solid::new_unchecked(vec![Shell::from(faces)]))
}

fn try_revolve_analytic(
    profile: &ModelingWire,
    origin: Point3,
    axis: Vector3,
    angle: f64,
) -> Option<ModelingSolid> {
    if !angle.is_finite() || axis.magnitude2() <= TOLERANCE * TOLERANCE {
        return None;
    }
    let axis = axis.normalize();
    let magnitude = angle.abs();
    if magnitude <= TOLERANCE {
        return None;
    }
    if magnitude > TAU + TOLERANCE * 1.0e3 {
        return None;
    }
    let full = (magnitude - TAU).abs() <= TOLERANCE * 1.0e3;
    let sweep = if full { TAU } else { magnitude };
    let axis = if angle < 0.0 { -axis } else { axis };

    if profile.is_closed()
        && let Some(circle) = detect_circle_wire(profile)
        && let Some(solid) = try_revolve_circle_profile(circle, origin, axis, sweep, full)
    {
        return Some(solid);
    }

    let (segments, closed) = profile_segments(profile)?;
    let mut segments = close_profile_segments(segments, closed, origin, axis)?;
    let mut reference = None;
    let mut maximum_radius = 0.0_f64;
    for segment in &segments {
        for point in curve_samples(&segment.curve, 8) {
            let (radial, _) = radial_parts(point, origin, axis);
            let radius = radial.magnitude();
            if radius > maximum_radius {
                maximum_radius = radius;
                reference = Some(radial);
            }
        }
    }
    let radial = reference?;
    if maximum_radius <= TOLERANCE {
        return None;
    }
    let radial = radial / maximum_radius;
    if !profile_is_meridian_planar(&segments, origin, axis, radial) {
        return None;
    }
    let area = profile_area(&segments, origin, axis, radial);
    if !area.is_finite() || area.abs() <= TOLERANCE {
        return None;
    }
    if area > 0.0 {
        reverse_profile(&mut segments);
    }
    if full {
        try_revolve_full_profile(&segments, origin, axis)
    } else {
        try_revolve_partial_profile(&segments, origin, axis, sweep, radial)
    }
}

/// Revolves a planar wire or face around `(origin, axis)` into analytic
/// B-Rep faces.
///
/// Full revolutions keep one face per profile segment (or one toroidal face
/// for a circular profile), while partial revolutions add planar meridian
/// caps. The angle accepts radians (`f64` or [`Rad`]) or [`builder::SweepAngle`].
pub fn revolve_analytic<P, A>(profile: &P, origin: Point3, axis: Vector3, angle: A) -> ModelingSolid
where
    P: ArcSweepProfile + ?Sized,
    A: Into<AnalyticRevolveAngle>,
{
    let wires = profile.arc_sweep_wires();
    if wires.len() != 1 {
        return Solid::new_unchecked(vec![Shell::new()]);
    }
    match try_revolve_analytic(&wires[0], origin, axis, angle.into().0) {
        Some(solid) => solid,
        None => Solid::new_unchecked(vec![Shell::new()]),
    }
}

/// Sweeps a planar wire or face along a circular arc around `(center, axis)`.
///
/// A circular cross-section produces exactly one toroidal face plus two planar
/// disk caps for a partial turn (or one toroidal face for a full turn).
pub fn sweep_along_arc_analytic<P, A>(
    profile: &P,
    center: Point3,
    axis: Vector3,
    angle: A,
) -> ModelingSolid
where
    P: ArcSweepProfile + ?Sized,
    A: Into<AnalyticRevolveAngle>,
{
    let wires = profile.arc_sweep_wires();
    if wires.len() != 1 {
        return Solid::new_unchecked(vec![Shell::new()]);
    }
    match try_revolve_analytic(&wires[0], center, axis, angle.into().0) {
        Some(solid) => solid,
        None => Solid::new_unchecked(vec![Shell::new()]),
    }
}

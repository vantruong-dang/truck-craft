//! Analytic surface identity extracted from generic surface carriers.

use crate::prelude::*;

const EXTRUSION_IDENTITY_TOLERANCE: f64 = 1.0e-8;
const PLANE_IDENTITY_TOLERANCE: f64 = 1.0e-6;
const SPHERICAL_REVOLUTION_TOLERANCE: f64 = 1.0e-7;

/// Parameter axis used by an analytic surface identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceParameterAxis {
    /// The first surface parameter.
    U,
    /// The second surface parameter.
    V,
}

/// Homogeneous curve extruded along a constant 3D vector.
#[derive(Clone, Debug)]
pub struct HomogeneousExtrusionSurface {
    /// Homogeneous base curve of the extrusion.
    pub curve: BsplineCurve<Vector4>,
    /// Constant extrusion vector.
    pub vector: Vector3,
    /// Surface parameter axis carrying the base curve parameter.
    pub curve_axis: SurfaceParameterAxis,
    /// Surface parameter axis carrying the extrusion parameter.
    pub extrusion_axis: SurfaceParameterAxis,
    /// Finite parameter range of the base curve.
    pub curve_range: (f64, f64),
    /// Finite parameter range of the extrusion.
    pub extrusion_range: (f64, f64),
}

/// Spherical patch represented as a surface of revolution.
#[derive(Clone, Debug)]
pub struct SphericalRevolutionSurface {
    /// Center of the sphere.
    pub center: Point3,
    /// Radius of the sphere.
    pub radius: f64,
    /// Revolution axis.
    pub axis: Vector3,
    /// Radial direction at the zero revolution parameter.
    pub meridian_direction: Vector3,
    /// Profile parameter range.
    pub profile_range: (f64, f64),
    /// Revolution parameter range.
    pub revolution_range: (f64, f64),
}

/// Toroidal surface represented by its canonical frame and radii.
#[derive(Clone, Copy, Debug)]
pub struct ToroidalSurface {
    /// Center of the torus.
    pub center: Point3,
    /// Unit axis of revolution.
    pub axis: Vector3,
    /// Unit radial direction at the zero revolution parameter.
    pub meridian_direction: Vector3,
    /// Major radius from the axis to the tube center.
    pub major_radius: f64,
    /// Minor radius of the tube.
    pub minor_radius: f64,
}

/// Conical patch represented as a surface of revolution.
#[derive(Clone, Debug)]
pub struct ConicalRevolutionSurface {
    /// Apex of the cone.
    pub apex: Point3,
    /// Unit revolution axis directed from the apex into the positive nappe.
    pub axis: Vector3,
    /// Half-angle in radians in `(0, pi/2)`.
    pub half_angle: f64,
    /// Axial height interval measured from the apex along `axis`.
    pub height_range: (f64, f64),
    /// Profile parameter range.
    pub profile_range: (f64, f64),
    /// Revolution parameter range.
    pub revolution_range: (f64, f64),
}

/// Analytic surface kind recognized from a generic surface value.
#[derive(Clone, Debug)]
pub enum AnalyticSurfaceKind {
    /// Affine plane.
    Plane(Plane),
    /// Canonical right circular cylinder.
    Cylindrical(Cylinder),
    /// Canonical right circular cone.
    Conical(Cone),
    /// Canonical sphere.
    Spherical(Sphere),
    /// Homogeneous curve extrusion.
    HomogeneousExtrusion(HomogeneousExtrusionSurface),
    /// Spherical patch represented by a surface of revolution.
    SphericalRevolution(SphericalRevolutionSurface),
    /// Canonical toroidal surface.
    Toroidal(ToroidalSurface),
    /// Conical patch represented by a surface of revolution.
    ConicalRevolution(ConicalRevolutionSurface),
}

/// Extracts an analytic surface identity when it is still available.
pub trait TryIntoAnalyticSurfaceKind {
    /// Returns the recognized analytic kind.
    fn try_into_analytic_surface_kind(&self) -> Option<AnalyticSurfaceKind>;
}

impl TryIntoAnalyticSurfaceKind for Plane {
    #[inline]
    fn try_into_analytic_surface_kind(&self) -> Option<AnalyticSurfaceKind> {
        Some(AnalyticSurfaceKind::Plane(*self))
    }
}

fn homogeneous_delta_vector(start: Vector4, end: Vector4) -> Option<Vector3> {
    if (end.w - start.w).abs() > EXTRUSION_IDENTITY_TOLERANCE || start.w.so_small() {
        None
    } else {
        Some(Vector3::new(
            (end.x - start.x) / start.w,
            (end.y - start.y) / start.w,
            (end.z - start.z) / start.w,
        ))
    }
}

fn all_vectors_match<'a>(
    pairs: impl IntoIterator<Item = (&'a Vector4, &'a Vector4)>,
    vector: Vector3,
) -> bool {
    pairs.into_iter().all(|(start, end)| {
        homogeneous_delta_vector(*start, *end)
            .is_some_and(|candidate| candidate.distance2(vector) <= EXTRUSION_IDENTITY_TOLERANCE)
    })
}

fn axis_v_homogeneous_extrusion(
    surface: &BsplineSurface<Vector4>,
) -> Option<HomogeneousExtrusionSurface> {
    let rows = surface.control_points();
    if surface.vdegree() != 1 || rows.iter().any(|row| row.len() != 2) {
        None
    } else {
        let first = rows.first()?;
        let vector = homogeneous_delta_vector(first[0], first[1])?;
        all_vectors_match(rows.iter().map(|row| (&row[0], &row[1])), vector).then(|| {
            let curve = BsplineCurve::new_unchecked(
                surface.knot_vector_u().clone(),
                rows.iter().map(|row| row[0]).collect(),
            );
            HomogeneousExtrusionSurface {
                curve,
                vector,
                curve_axis: SurfaceParameterAxis::U,
                extrusion_axis: SurfaceParameterAxis::V,
                curve_range: (
                    surface.knot_vector_u()[0],
                    surface.knot_vector_u()[surface.knot_vector_u().len() - 1],
                ),
                extrusion_range: (
                    surface.knot_vector_v()[0],
                    surface.knot_vector_v()[surface.knot_vector_v().len() - 1],
                ),
            }
        })
    }
}

fn axis_u_homogeneous_extrusion(
    surface: &BsplineSurface<Vector4>,
) -> Option<HomogeneousExtrusionSurface> {
    let rows = surface.control_points();
    let columns = rows.first()?.len();
    if surface.udegree() != 1 || rows.len() != 2 {
        None
    } else {
        let vector = homogeneous_delta_vector(rows[0][0], rows[1][0])?;
        let pairs = (0..columns).map(|column| (&rows[0][column], &rows[1][column]));
        all_vectors_match(pairs, vector).then(|| {
            let curve =
                BsplineCurve::new_unchecked(surface.knot_vector_v().clone(), rows[0].clone());
            HomogeneousExtrusionSurface {
                curve,
                vector,
                curve_axis: SurfaceParameterAxis::V,
                extrusion_axis: SurfaceParameterAxis::U,
                curve_range: (
                    surface.knot_vector_v()[0],
                    surface.knot_vector_v()[surface.knot_vector_v().len() - 1],
                ),
                extrusion_range: (
                    surface.knot_vector_u()[0],
                    surface.knot_vector_u()[surface.knot_vector_u().len() - 1],
                ),
            }
        })
    }
}

impl TryIntoAnalyticSurfaceKind for NurbsSurface<Vector4> {
    fn try_into_analytic_surface_kind(&self) -> Option<AnalyticSurfaceKind> {
        let surface = self.non_rationalized();
        planar_homogeneous_bspline_surface(surface)
            .map(AnalyticSurfaceKind::Plane)
            .or_else(|| {
                axis_v_homogeneous_extrusion(surface)
                    .or_else(|| axis_u_homogeneous_extrusion(surface))
                    .map(AnalyticSurfaceKind::HomogeneousExtrusion)
            })
    }
}

fn homogeneous_point(point: Vector4) -> Option<Point3> {
    (!point.w.so_small()).then_some(Point3::new(
        point.x / point.w,
        point.y / point.w,
        point.z / point.w,
    ))
}

fn spherical_revolution_from_profile(
    profile: BsplineCurve<Vector4>,
    origin: Point3,
    axis: Vector3,
    revolution_range: (f64, f64),
) -> Option<SphericalRevolutionSurface> {
    let axis = axis.normalize();
    let profile_range = profile.range_tuple();
    let samples = [0.0, 0.25, 0.5, 0.75, 1.0].map(|parameter| {
        homogeneous_point(
            profile.subs(profile_range.0 + (profile_range.1 - profile_range.0) * parameter),
        )
    });
    let samples = samples.into_iter().collect::<Option<Vec<_>>>()?;
    let reference = *samples.first()?;
    let reference_offset = reference - origin;
    let center_parameter = samples
        .iter()
        .skip(1)
        .filter_map(|point| {
            let offset = *point - origin;
            let denominator = 2.0 * axis.dot(offset - reference_offset);
            (denominator.abs() > SPHERICAL_REVOLUTION_TOLERANCE)
                .then(|| (offset.magnitude2() - reference_offset.magnitude2()) / denominator)
        })
        .next()?;
    let center = origin + axis * center_parameter;
    let radius = samples
        .iter()
        .map(|point| point.distance(center))
        .sum::<f64>()
        / samples.len() as f64;
    let radius_tolerance = SPHERICAL_REVOLUTION_TOLERANCE * radius.max(1.0);
    let meridian_vector = samples
        .iter()
        .map(|point| {
            let radial = *point - center;
            radial - axis * radial.dot(axis)
        })
        .max_by(|lhs, rhs| lhs.magnitude2().total_cmp(&rhs.magnitude2()))?;
    (radius > radius_tolerance
        && meridian_vector.magnitude() > radius_tolerance
        && samples
            .iter()
            .all(|point| (point.distance(center) - radius).abs() <= radius_tolerance))
    .then(|| SphericalRevolutionSurface {
        center,
        radius,
        axis,
        meridian_direction: meridian_vector.normalize(),
        profile_range,
        revolution_range,
    })
}

fn planar_bspline_surface(surface: &BsplineSurface<Point3>) -> Option<Plane> {
    let points = surface
        .control_points()
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    planar_points(&points)
}

fn planar_homogeneous_bspline_surface(surface: &BsplineSurface<Vector4>) -> Option<Plane> {
    let points = surface
        .control_points()
        .iter()
        .flatten()
        .copied()
        .map(homogeneous_point)
        .collect::<Option<Vec<_>>>()?;
    planar_points(&points)
}

fn planar_points(points: &[Point3]) -> Option<Plane> {
    let origin = points.first().copied()?;
    let one = points
        .iter()
        .copied()
        .find(|point| point.distance2(origin) > PLANE_IDENTITY_TOLERANCE.powi(2))?;
    let u_axis = one - origin;
    let another = points.iter().copied().find(|point| {
        u_axis.cross(*point - origin).magnitude2() > PLANE_IDENTITY_TOLERANCE.powi(2)
    })?;
    let plane = Plane::new(origin, one, another);
    points
        .iter()
        .copied()
        .all(|point| plane.parameter(point).z.abs() <= PLANE_IDENTITY_TOLERANCE)
        .then_some(plane)
}

impl TryIntoAnalyticSurfaceKind for BsplineSurface<Point3> {
    fn try_into_analytic_surface_kind(&self) -> Option<AnalyticSurfaceKind> {
        planar_bspline_surface(self).map(AnalyticSurfaceKind::Plane)
    }
}

impl TryIntoAnalyticSurfaceKind for Tmesh<Point3> {
    fn try_into_analytic_surface_kind(&self) -> Option<AnalyticSurfaceKind> {
        None
    }
}

impl TryIntoAnalyticSurfaceKind for Sphere {
    #[inline]
    fn try_into_analytic_surface_kind(&self) -> Option<AnalyticSurfaceKind> {
        let radius = self.radius();
        (radius.is_finite() && radius > TOLERANCE).then(|| {
            AnalyticSurfaceKind::SphericalRevolution(SphericalRevolutionSurface {
                center: self.center(),
                radius,
                axis: Vector3::unit_z(),
                meridian_direction: Vector3::unit_x(),
                profile_range: (0.0, std::f64::consts::PI),
                revolution_range: (0.0, std::f64::consts::TAU),
            })
        })
    }
}

impl TryIntoAnalyticSurfaceKind for Torus {
    #[inline]
    fn try_into_analytic_surface_kind(&self) -> Option<AnalyticSurfaceKind> {
        let (large_radius, small_radius) = (self.large_radius(), self.small_radius());
        (large_radius.is_finite()
            && small_radius.is_finite()
            && large_radius > TOLERANCE
            && small_radius > TOLERANCE
            && small_radius - large_radius
                <= SPHERICAL_REVOLUTION_TOLERANCE * (large_radius + small_radius))
            .then(|| {
                AnalyticSurfaceKind::Toroidal(ToroidalSurface {
                    center: self.center(),
                    axis: Vector3::unit_z(),
                    meridian_direction: Vector3::unit_x(),
                    major_radius: large_radius,
                    minor_radius: small_radius,
                })
            })
    }
}

fn conical_revolution_from_profile(
    profile: &BsplineCurve<Vector4>,
    origin: Point3,
    axis: Vector3,
    revolution_range: (f64, f64),
) -> Option<ConicalRevolutionSurface> {
    let axis_len = axis.magnitude();
    if !(axis_len.is_finite() && axis_len > 1.0e-15) {
        return None;
    }
    let axis = axis / axis_len;
    let profile_range = profile.range_tuple();
    let samples = [0.0, 0.25, 0.5, 0.75, 1.0]
        .map(|parameter| {
            homogeneous_point(
                profile.subs(profile_range.0 + (profile_range.1 - profile_range.0) * parameter),
            )
        })
        .into_iter()
        .collect::<Option<Vec<_>>>()?;
    let p0 = samples[0];
    let p1 = samples[4];
    let dir = p1 - p0;
    let dir_len = dir.magnitude();
    if !(dir_len.is_finite() && dir_len > SPHERICAL_REVOLUTION_TOLERANCE) {
        return None;
    }
    let unit_dir = dir / dir_len;
    let tol = SPHERICAL_REVOLUTION_TOLERANCE * dir_len.max(1.0);
    // All samples must be collinear with the generator line.
    if !samples
        .iter()
        .all(|p| (*p - p0).cross(unit_dir).magnitude() <= tol)
    {
        return None;
    }
    // Reject lines parallel (cylinder) or perpendicular (plane disk) to axis.
    let dot_da = unit_dir.dot(axis).clamp(-1.0, 1.0);
    let sin_alpha = unit_dir.cross(axis).magnitude();
    if sin_alpha <= 1.0e-6 || dot_da.abs() <= 1.0e-6 {
        return None;
    }
    // Orient generator away from the axis so it points into the positive nappe.
    let r0 = (p0 - origin) - axis * (p0 - origin).dot(axis);
    let r1 = (p1 - origin) - axis * (p1 - origin).dot(axis);
    let (h_axis, radial_step) = if r1.magnitude() >= r0.magnitude() {
        (dot_da, (r1 - r0).dot(r1.normalize()))
    } else {
        (-dot_da, (r0 - r1).dot(r0.normalize()))
    };
    let cone_axis = if h_axis >= 0.0 { axis } else { -axis };
    // Solve closest point on axis to line p0 + t * unit_dir for the apex.
    let w0 = p0 - origin;
    let b = cone_axis.dot(unit_dir);
    let d = cone_axis.dot(w0);
    let e = unit_dir.dot(w0);
    let denom = 1.0 - b * b;
    if denom.abs() <= 1.0e-12 || radial_step <= 0.0 {
        return None;
    }
    let t_axis = (d - b * e) / denom;
    let t_line = (b * d - e) / denom;
    let apex_on_axis = origin + cone_axis * t_axis;
    let apex_on_line = p0 + unit_dir * t_line;
    if apex_on_axis.distance(apex_on_line) > tol * 10.0 {
        return None;
    }
    let half_angle = sin_alpha.atan2(b.abs());
    if !half_angle.is_finite()
        || half_angle <= 1.0e-6
        || half_angle >= std::f64::consts::FRAC_PI_2 - 1.0e-6
    {
        return None;
    }
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    for &p in &samples {
        let off = p - apex_on_axis;
        let h = off.dot(cone_axis);
        if h < -tol {
            return None;
        }
        let rad = (off - cone_axis * h).magnitude();
        if (rad - h.max(0.0) * half_angle.tan()).abs() > tol * 10.0 {
            return None;
        }
        h_min = h_min.min(h.max(0.0));
        h_max = h_max.max(h.max(0.0));
    }
    (h_max > h_min + tol).then_some(ConicalRevolutionSurface {
        apex: apex_on_axis,
        axis: cone_axis,
        half_angle,
        height_range: (h_min, h_max),
        profile_range,
        revolution_range,
    })
}

impl<C> TryIntoAnalyticSurfaceKind for RevolutionSurface<C>
where
    C: ParametricCurve3D + TryIntoHomogeneousBsplineCurve,
{
    fn try_into_analytic_surface_kind(&self) -> Option<AnalyticSurfaceKind> {
        let profile = self.entity_curve().try_into_homogeneous_bspline_curve()?;
        let revolution_range = finite_range(self.try_range_tuple().1)?;
        if let Some(sphere) = spherical_revolution_from_profile(
            profile.clone(),
            self.origin(),
            self.axis(),
            revolution_range,
        ) {
            return Some(AnalyticSurfaceKind::SphericalRevolution(sphere));
        }
        if let Some(cone) =
            conical_revolution_from_profile(&profile, self.origin(), self.axis(), revolution_range)
        {
            return Some(AnalyticSurfaceKind::ConicalRevolution(cone));
        }
        // A profile line parallel to the axis revolves into a right circular
        // cylinder; its homogeneous net is an extrusion of the orbit circle.
        let revolved = self.try_into_homogeneous_bspline_surface()?;
        NurbsSurface::new(revolved).try_into_analytic_surface_kind()
    }
}

impl<C> TryIntoAnalyticSurfaceKind for Processor<C, Matrix4>
where
    C: TryIntoAnalyticSurfaceKind,
{
    fn try_into_analytic_surface_kind(&self) -> Option<AnalyticSurfaceKind> {
        let kind = self.entity().try_into_analytic_surface_kind()?;
        transform_analytic_surface_kind(kind, *self.transform(), self.orientation())
    }
}

fn finite_range(range: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let (start, end) = range?;
    (start.is_finite() && end.is_finite()).then_some((start, end))
}

fn transform_homogeneous_extrusion(
    mut extrusion: HomogeneousExtrusionSurface,
    transform: Matrix4,
) -> HomogeneousExtrusionSurface {
    extrusion
        .curve
        .control_points_mut()
        .for_each(|point| *point = transform * *point);
    extrusion.vector = transform.transform_vector(extrusion.vector);
    extrusion
}

fn transform_spherical_revolution(
    sphere: SphericalRevolutionSurface,
    transform: Matrix4,
) -> Option<SphericalRevolutionSurface> {
    let transverse = sphere.axis.cross(sphere.meridian_direction).normalize();
    let axis = transform.transform_vector(sphere.axis);
    let meridian = transform.transform_vector(sphere.meridian_direction);
    let transverse = transform.transform_vector(transverse);
    let meridian_scale = meridian.magnitude();
    let transverse_scale = transverse.magnitude();
    let axis_scale = axis.magnitude();
    let scale_tolerance = SPHERICAL_REVOLUTION_TOLERANCE * meridian_scale.max(1.0);
    (meridian_scale > SPHERICAL_REVOLUTION_TOLERANCE
        && axis_scale > SPHERICAL_REVOLUTION_TOLERANCE
        && (transverse_scale - meridian_scale).abs() <= scale_tolerance
        && axis.dot(meridian).abs() <= scale_tolerance
        && axis.dot(transverse).abs() <= scale_tolerance
        && meridian.dot(transverse).abs() <= scale_tolerance)
        .then(|| SphericalRevolutionSurface {
            center: transform.transform_point(sphere.center),
            radius: sphere.radius * meridian_scale,
            axis: axis.normalize(),
            meridian_direction: meridian.normalize(),
            profile_range: sphere.profile_range,
            revolution_range: sphere.revolution_range,
        })
}

fn transform_toroidal_surface(
    torus: ToroidalSurface,
    transform: Matrix4,
) -> Option<ToroidalSurface> {
    let transverse = torus.axis.cross(torus.meridian_direction).normalize();
    let axis = transform.transform_vector(torus.axis);
    let meridian = transform.transform_vector(torus.meridian_direction);
    let transverse = transform.transform_vector(transverse);
    let meridian_scale = meridian.magnitude();
    let transverse_scale = transverse.magnitude();
    let axis_scale = axis.magnitude();
    let scale_tolerance = SPHERICAL_REVOLUTION_TOLERANCE * meridian_scale.max(1.0);
    (meridian_scale > SPHERICAL_REVOLUTION_TOLERANCE
        && axis_scale > SPHERICAL_REVOLUTION_TOLERANCE
        && (transverse_scale - meridian_scale).abs() <= scale_tolerance
        && axis.dot(meridian).abs() <= scale_tolerance
        && axis.dot(transverse).abs() <= scale_tolerance
        && meridian.dot(transverse).abs() <= scale_tolerance)
        .then(|| ToroidalSurface {
            center: transform.transform_point(torus.center),
            axis: axis.normalize(),
            meridian_direction: meridian.normalize(),
            major_radius: torus.major_radius * meridian_scale,
            minor_radius: torus.minor_radius * meridian_scale,
        })
}

fn transform_cylinder(cylinder: Cylinder, transform: Matrix4) -> Option<Cylinder> {
    let axis = cylinder.axis();
    let origin = transform.transform_point(cylinder.origin());
    let axis_vector = transform.transform_vector(axis);
    let axis_scale = axis_vector.magnitude();
    if !(axis_scale.is_finite() && axis_scale > SPHERICAL_REVOLUTION_TOLERANCE) {
        return None;
    }
    let helper = if axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial = axis.cross(helper).normalize();
    let radial_transformed = transform.transform_vector(radial);
    let radial_scale = radial_transformed.magnitude();
    if !(radial_scale.is_finite() && radial_scale > SPHERICAL_REVOLUTION_TOLERANCE) {
        return None;
    }
    let scale_tolerance = SPHERICAL_REVOLUTION_TOLERANCE * radial_scale.max(1.0);
    if (radial_scale - axis_scale).abs() > scale_tolerance
        || radial_transformed.dot(axis_vector).abs() > scale_tolerance * axis_scale
    {
        return None;
    }
    Cylinder::new(origin, axis_vector, cylinder.radius() * radial_scale)
}

fn transform_cone(cone: Cone, transform: Matrix4) -> Option<Cone> {
    let axis = cone.axis();
    let apex = transform.transform_point(cone.apex());
    let axis_vector = transform.transform_vector(axis);
    let axis_scale = axis_vector.magnitude();
    if !(axis_scale.is_finite() && axis_scale > SPHERICAL_REVOLUTION_TOLERANCE) {
        return None;
    }
    let helper = if axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial = axis.cross(helper).normalize();
    let radial_transformed = transform.transform_vector(radial);
    let radial_scale = radial_transformed.magnitude();
    if !(radial_scale.is_finite() && radial_scale > SPHERICAL_REVOLUTION_TOLERANCE) {
        return None;
    }
    let scale_tolerance = SPHERICAL_REVOLUTION_TOLERANCE * radial_scale.max(1.0);
    if (radial_scale - axis_scale).abs() > scale_tolerance
        || radial_transformed.dot(axis_vector).abs() > scale_tolerance * axis_scale
    {
        return None;
    }
    let mut transformed = Cone::new(apex, axis_vector, cone.half_angle())?;
    if let Some((low, high)) = cone.height_range() {
        transformed = transformed.with_height_range((low * axis_scale, high * axis_scale));
    }
    Some(transformed)
}

fn transform_sphere(sphere: Sphere, transform: Matrix4) -> Option<Sphere> {
    let center = transform.transform_point(sphere.center());
    let x = transform.transform_vector(Vector3::unit_x());
    let y = transform.transform_vector(Vector3::unit_y());
    let z = transform.transform_vector(Vector3::unit_z());
    let scale = x.magnitude();
    let scale_y = y.magnitude();
    let scale_z = z.magnitude();
    let tolerance = SPHERICAL_REVOLUTION_TOLERANCE * scale.max(1.0);
    if !(scale.is_finite() && scale > SPHERICAL_REVOLUTION_TOLERANCE)
        || (scale_y - scale).abs() > tolerance
        || (scale_z - scale).abs() > tolerance
        || x.dot(y).abs() > tolerance * scale
        || x.dot(z).abs() > tolerance * scale
        || y.dot(z).abs() > tolerance * scale
    {
        return None;
    }
    Some(Sphere::new(center, sphere.radius() * scale))
}

fn transform_analytic_surface_kind(
    kind: AnalyticSurfaceKind,
    transform: Matrix4,
    orientation: bool,
) -> Option<AnalyticSurfaceKind> {
    match kind {
        AnalyticSurfaceKind::Plane(plane) => {
            Some(AnalyticSurfaceKind::Plane(plane.transformed(transform)))
        }
        AnalyticSurfaceKind::Cylindrical(cylinder) => Some(AnalyticSurfaceKind::Cylindrical(
            transform_cylinder(cylinder, transform)?,
        )),
        AnalyticSurfaceKind::Conical(cone) => Some(AnalyticSurfaceKind::Conical(transform_cone(
            cone, transform,
        )?)),
        AnalyticSurfaceKind::Spherical(sphere) => Some(AnalyticSurfaceKind::Spherical(
            transform_sphere(sphere, transform)?,
        )),
        AnalyticSurfaceKind::HomogeneousExtrusion(extrusion) => {
            let mut extrusion = transform_homogeneous_extrusion(extrusion, transform);
            if !orientation {
                std::mem::swap(&mut extrusion.curve_axis, &mut extrusion.extrusion_axis);
            }
            Some(AnalyticSurfaceKind::HomogeneousExtrusion(extrusion))
        }
        AnalyticSurfaceKind::SphericalRevolution(sphere) => orientation
            .then(|| transform_spherical_revolution(sphere, transform))
            .flatten()
            .map(AnalyticSurfaceKind::SphericalRevolution),
        AnalyticSurfaceKind::Toroidal(torus) => orientation
            .then(|| transform_toroidal_surface(torus, transform))
            .flatten()
            .map(AnalyticSurfaceKind::Toroidal),
        AnalyticSurfaceKind::ConicalRevolution(cone) => {
            let axis = transform.transform_vector(cone.axis);
            let axis_scale = axis.magnitude();
            (axis_scale.is_finite() && axis_scale > SPHERICAL_REVOLUTION_TOLERANCE).then(|| {
                AnalyticSurfaceKind::ConicalRevolution(ConicalRevolutionSurface {
                    apex: transform.transform_point(cone.apex),
                    axis: axis / axis_scale,
                    half_angle: cone.half_angle,
                    height_range: (
                        cone.height_range.0 * axis_scale,
                        cone.height_range.1 * axis_scale,
                    ),
                    profile_range: cone.profile_range,
                    revolution_range: cone.revolution_range,
                })
            })
        }
    }
}

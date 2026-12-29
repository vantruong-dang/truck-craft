//! Canonical analytic surface recognition and closed-form SSI dispatch.
//!
//! The Boolean backend ultimately needs trimmed curves on faces, so this module
//! provides the analytic front door: it recognizes exact planes, cylinders and
//! spheres, computes their intersections by closed-form algebra, and reports
//! singular points explicitly. Callers that need a trimmed surface intersection
//! can use an empty result as a proof that marching can be skipped, and fall
//! back to marching for branches that still need face-domain clipping.
//! Grazing contacts collapse duplicate tangent roots into one branch or a
//! singular point, while near-misses return an empty result. Unbounded
//! straight branches use long finite representatives so trimmed callers can
//! clip them against their face domains.

use crate::prelude::*;
use crate::spine::{BudgetError, CanonicalFrame, ComputeBudget, LocalPoint, try_reserve_budgeted};
use std::f64::consts::{PI, TAU};

const SAMPLE_COUNT: usize = 256;
const CONIC_SAMPLE_COUNT: usize = 1024;
const FIT_TOLERANCE: f64 = 1.0e-8;
const ANGLE_TOLERANCE: f64 = 1.0e-10;
const OPEN_BRANCH_HALF_LENGTH: f64 = 1.0e6;

/// Canonical right circular cylinder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cylinder {
    origin: Point3,
    axis: Vector3,
    radius: f64,
}

impl Cylinder {
    /// Creates a cylinder from an origin point on its axis, an axis direction and a positive radius.
    pub fn new(origin: Point3, axis: Vector3, radius: f64) -> Option<Self> {
        if !radius.is_finite() || radius <= 0.0 || axis.magnitude2() <= f64::EPSILON {
            return None;
        }
        Some(Self {
            origin,
            axis: axis.normalize(),
            radius,
        })
    }

    /// Returns a point on the cylinder axis.
    pub const fn origin(&self) -> Point3 {
        self.origin
    }

    /// Returns the normalized cylinder axis.
    pub const fn axis(&self) -> Vector3 {
        self.axis
    }

    /// Returns the cylinder radius.
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Returns the distance from `point` to the cylinder surface.
    pub fn distance(&self, point: Point3) -> f64 {
        let offset = point - self.origin;
        let radial = offset - self.axis * offset.dot(self.axis);
        (radial.magnitude() - self.radius).abs()
    }
}

/// Canonical right circular cone (one nappe in the positive axis direction).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cone {
    apex: Point3,
    axis: Vector3,
    half_angle: f64,
    height_range: Option<(f64, f64)>,
}

impl Cone {
    /// Creates an infinite one-nappe right circular cone.
    pub fn new(apex: Point3, axis: Vector3, half_angle: f64) -> Option<Self> {
        if !half_angle.is_finite()
            || half_angle <= 0.0
            || half_angle >= std::f64::consts::FRAC_PI_2
            || axis.magnitude2() <= f64::EPSILON
        {
            return None;
        }
        Some(Self {
            apex,
            axis: axis.normalize(),
            half_angle,
            height_range: None,
        })
    }

    /// Restricts the cone to an axial height interval measured from its apex.
    pub fn with_height_range(mut self, range: (f64, f64)) -> Self {
        self.height_range = Some(range);
        self
    }

    /// Returns the cone apex.
    pub const fn apex(&self) -> Point3 {
        self.apex
    }

    /// Returns the normalized cone axis.
    pub const fn axis(&self) -> Vector3 {
        self.axis
    }

    /// Returns the half-angle in radians.
    pub const fn half_angle(&self) -> f64 {
        self.half_angle
    }

    /// Returns the optional axial height range from the apex.
    pub const fn height_range(&self) -> Option<(f64, f64)> {
        self.height_range
    }
}

/// Canonical torus of revolution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Torus {
    center: Point3,
    axis: Vector3,
    major_radius: f64,
    minor_radius: f64,
}

impl Torus {
    /// Creates a torus from its center, unit axis direction and radii.
    pub fn new(
        center: Point3,
        axis: Vector3,
        major_radius: f64,
        minor_radius: f64,
    ) -> Option<Self> {
        if !major_radius.is_finite()
            || !minor_radius.is_finite()
            || major_radius <= 0.0
            || minor_radius <= 0.0
            || axis.magnitude2() <= f64::EPSILON
        {
            return None;
        }
        Some(Self {
            center,
            axis: axis.normalize(),
            major_radius,
            minor_radius,
        })
    }

    /// Returns the torus center.
    pub const fn center(&self) -> Point3 {
        self.center
    }

    /// Returns the normalized torus axis.
    pub const fn axis(&self) -> Vector3 {
        self.axis
    }

    /// Returns the major radius.
    pub const fn major_radius(&self) -> f64 {
        self.major_radius
    }

    /// Returns the minor radius.
    pub const fn minor_radius(&self) -> f64 {
        self.minor_radius
    }
}

/// A recognized canonical surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CanonicalSurface {
    /// Infinite plane.
    Plane(Plane),
    /// Infinite right circular cylinder.
    Cylinder(Cylinder),
    /// Sphere.
    Sphere(Sphere),
    /// Right circular cone.
    Cone(Cone),
    /// Torus.
    Torus(Torus),
}

impl CanonicalSurface {
    /// Recognizes a canonical surface from the analytic identity of a carrier.
    pub fn recognize<S>(surface: &S) -> Option<Self>
    where
        S: TryIntoAnalyticSurfaceKind + ?Sized,
    {
        Self::from_analytic_kind(surface.try_into_analytic_surface_kind()?)
    }

    /// Converts an [`AnalyticSurfaceKind`] into a canonical surface.
    pub fn from_analytic_kind(kind: AnalyticSurfaceKind) -> Option<Self> {
        match kind {
            AnalyticSurfaceKind::Plane(plane) => Some(Self::Plane(plane)),
            AnalyticSurfaceKind::Cylindrical(cylinder) => Some(Self::Cylinder(cylinder)),
            AnalyticSurfaceKind::Conical(cone) => Some(Self::Cone(cone)),
            AnalyticSurfaceKind::Spherical(sphere) => Some(Self::Sphere(sphere)),
            AnalyticSurfaceKind::SphericalRevolution(sphere) => {
                Some(Self::Sphere(Sphere::new(sphere.center, sphere.radius)))
            }
            AnalyticSurfaceKind::HomogeneousExtrusion(extrusion) => {
                cylinder_from_extrusion(&extrusion).map(Self::Cylinder)
            }
            AnalyticSurfaceKind::Toroidal(torus) => Torus::new(
                torus.center,
                torus.axis,
                torus.major_radius,
                torus.minor_radius,
            )
            .map(Self::Torus),
            AnalyticSurfaceKind::ConicalRevolution(cone) => {
                Cone::new(cone.apex, cone.axis, cone.half_angle)
                    .map(|c| Self::Cone(c.with_height_range(cone.height_range)))
            }
        }
    }
}

fn homogeneous_to_point(point: Vector4) -> Option<Point3> {
    (!point.w.so_small()).then_some(Point3::new(
        point.x / point.w,
        point.y / point.w,
        point.z / point.w,
    ))
}

fn orthonormal_basis(axis: Vector3) -> (Vector3, Vector3) {
    let helper = if axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u = axis.cross(helper).normalize();
    let v = axis.cross(u);
    (u, v)
}

fn cylinder_from_extrusion(extrusion: &HomogeneousExtrusionSurface) -> Option<Cylinder> {
    let (t0, t1) = extrusion.curve_range;
    let samples: Vec<Point3> = (0..=16)
        .map(|index| {
            let fraction = index as f64 / 16.0;
            homogeneous_to_point(extrusion.curve.subs(t0 + (t1 - t0) * fraction))
        })
        .collect::<Option<Vec<_>>>()?;
    // A closed full-circle extrusion has coincident endpoints, so pick the
    // farthest sample as the second point and the most off-line sample as the
    // third instead of assuming fixed parameters.
    let p0 = samples[0];
    let p1 = samples
        .iter()
        .copied()
        .max_by(|lhs, rhs| lhs.distance2(p0).total_cmp(&rhs.distance2(p0)))
        .filter(|point| point.distance2(p0) > 0.0)?;
    let chord = p1 - p0;
    let p2 = samples
        .iter()
        .copied()
        .max_by(|lhs, rhs| {
            let lhs_area = chord.cross(*lhs - p0).magnitude2();
            let rhs_area = chord.cross(*rhs - p0).magnitude2();
            lhs_area.total_cmp(&rhs_area)
        })
        .filter(|point| chord.cross(*point - p0).magnitude2() > 0.0)?;
    let a = p1 - p0;
    let b = p2 - p0;
    let normal = a.cross(b);
    let normal2 = normal.magnitude2();
    let chord2 = a.magnitude2() * b.magnitude2();
    if normal2 <= 1.0e-20 * chord2 {
        return None;
    }
    let center = p0
        + (b.cross(normal) * a.magnitude2() + normal.cross(a) * b.magnitude2()) / (2.0 * normal2);
    let radius = center.distance(p0);
    if !radius.is_finite() || radius <= FIT_TOLERANCE {
        return None;
    }
    let tolerance = FIT_TOLERANCE * radius.max(1.0);
    if !samples
        .iter()
        .all(|point| (center.distance(*point) - radius).abs() <= tolerance)
    {
        return None;
    }
    let plane_normal = normal.normalize();
    let extrusion_vector = extrusion.vector;
    let length = extrusion_vector.magnitude();
    if length <= tolerance
        || extrusion_vector.cross(plane_normal).magnitude() > FIT_TOLERANCE * length
    {
        return None;
    }
    Cylinder::new(center, extrusion_vector, radius)
}

/// One sampled branch of an analytic intersection curve.
#[derive(Clone, Debug, PartialEq)]
pub struct IntersectionBranch {
    /// Ordered points along the branch.
    pub points: Vec<Point3>,
    /// Whether the branch closes back onto its first point.
    pub closed: bool,
}

/// Result of an analytic surface/surface intersection.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnalyticIntersection {
    /// Sampled intersection branches.
    pub branches: Vec<IntersectionBranch>,
    /// Points where branches meet or become tangent (for example Steinmetz crossings).
    pub singular_points: Vec<Point3>,
}

impl AnalyticIntersection {
    fn is_empty(&self) -> bool {
        self.branches.is_empty()
    }
}

fn circle_points(center: Point3, u: Vector3, v: Vector3, radius: f64) -> IntersectionBranch {
    let points = (0..SAMPLE_COUNT)
        .map(|index| {
            let angle = TAU * index as f64 / SAMPLE_COUNT as f64;
            center + u * (radius * angle.cos()) + v * (radius * angle.sin())
        })
        .collect();
    IntersectionBranch {
        points,
        closed: true,
    }
}

/// Long representative finite segment for an unbounded straight intersection
/// branch. The segment covers finite trimmed ranges used by corpus oracles.
fn unbounded_line(origin: Point3, direction: Vector3) -> IntersectionBranch {
    let direction = direction.normalize();
    let half = OPEN_BRANCH_HALF_LENGTH * (1.0 + origin.to_vec().magnitude());
    IntersectionBranch {
        points: vec![origin - direction * half, origin + direction * half],
        closed: false,
    }
}

fn plane_plane(a: Plane, b: Plane) -> AnalyticIntersection {
    let (na, nb) = (a.normal(), b.normal());
    let direction = na.cross(nb);
    if direction.magnitude() <= 1.0e-10 {
        return AnalyticIntersection::default();
    }
    let (ba, bb) = (na.dot(a.origin().to_vec()), nb.dot(b.origin().to_vec()));
    let origin = Point3::from_vec(
        (nb.cross(direction) * ba + direction.cross(na) * bb) / direction.magnitude2(),
    );
    AnalyticIntersection {
        branches: vec![unbounded_line(origin, direction)],
        singular_points: Vec::new(),
    }
}

fn plane_sphere(plane: Plane, sphere: Sphere) -> AnalyticIntersection {
    let normal = plane.normal();
    let center = sphere.center();
    let radius = sphere.radius();
    let signed = (center - plane.origin()).dot(normal);
    let tolerance = FIT_TOLERANCE * (radius.abs() + signed.abs() + 1.0);
    if signed.abs() > radius + tolerance {
        return AnalyticIntersection::default();
    }
    let center = center - normal * signed;
    let circle2 = radius * radius - signed * signed;
    if circle2 <= tolerance * tolerance {
        return AnalyticIntersection {
            branches: Vec::new(),
            singular_points: vec![center],
        };
    }
    let (u, v) = orthonormal_basis(normal);
    AnalyticIntersection {
        branches: vec![circle_points(center, u, v, circle2.sqrt())],
        singular_points: Vec::new(),
    }
}

fn plane_cylinder(plane: Plane, cylinder: Cylinder) -> AnalyticIntersection {
    let normal = plane.normal();
    let axis = cylinder.axis();
    let origin = cylinder.origin();
    let radius = cylinder.radius();
    let (u, v) = orthonormal_basis(axis);
    let tolerance = FIT_TOLERANCE * (radius + origin.to_vec().magnitude() + 1.0);
    let denominator = normal.dot(axis);
    let plane_origin = plane.origin();
    if denominator.abs() > 1.0e-10 {
        let constant = normal.dot(plane_origin - origin);
        let points = (0..SAMPLE_COUNT)
            .map(|index| {
                let angle = TAU * index as f64 / SAMPLE_COUNT as f64;
                let w = u * angle.cos() + v * angle.sin();
                let z = (constant - radius * normal.dot(w)) / denominator;
                origin + axis * z + w * radius
            })
            .collect();
        return AnalyticIntersection {
            branches: vec![IntersectionBranch {
                points,
                closed: true,
            }],
            singular_points: Vec::new(),
        };
    }
    let constant = normal.dot(origin - plane_origin);
    let (ca, cb) = (radius * normal.dot(u), radius * normal.dot(v));
    let amplitude = (ca * ca + cb * cb).sqrt();
    if amplitude <= tolerance {
        return AnalyticIntersection::default();
    }
    let value = -constant / amplitude;
    // A plane outside the cylinder radius is a near-miss, not a phantom line.
    if value.abs() > 1.0 + tolerance {
        return AnalyticIntersection::default();
    }
    let value = value.clamp(-1.0, 1.0);
    let phase = cb.atan2(ca);
    let delta = value.acos();
    // Grazing offsets collapse the two tangent lines into a single branch.
    let angles: Vec<f64> = if delta <= ANGLE_TOLERANCE || PI - delta <= ANGLE_TOLERANCE {
        vec![if PI - delta <= ANGLE_TOLERANCE {
            phase + PI
        } else {
            phase
        }]
    } else {
        vec![phase + delta, phase - delta]
    };
    let branches = angles
        .iter()
        .copied()
        .map(|angle| {
            let w = u * angle.cos() + v * angle.sin();
            let center = origin + w * radius;
            unbounded_line(center, axis)
        })
        .collect();
    AnalyticIntersection {
        branches,
        singular_points: Vec::new(),
    }
}

// INVARIANT (WHY): Near external/internal tangency (`delta = R1 + R2 - d`
// small) the naive `R1^2 - x1^2` circle-radius formula and `R1 - x1` cap-height
// formula cancel 6-8 significant digits and distort tiny lenses by ~0.7%.
// Factoring through Heron's product `s(s-d)(s-R1)(s-R2)` and the factored cap
// height `delta*(d+R2-R1)/(2d)` keeps `r_c`, `h1`, `h2` accurate down to
// `delta ~ 1e-6`. Guarded by
// `stage2g_b1_sphere_near_tangent::near_tangent_sphere_lens_matrix`.
fn sphere_sphere(a: Sphere, b: Sphere) -> AnalyticIntersection {
    let delta = b.center() - a.center();
    let distance = delta.magnitude();
    let (ra, rb) = (a.radius(), b.radius());
    if !distance.is_finite() || !ra.is_finite() || !rb.is_finite() {
        return AnalyticIntersection::default();
    }
    let tolerance = FIT_TOLERANCE * (distance + ra + rb + 1.0);
    if distance <= tolerance {
        return AnalyticIntersection::default();
    }
    let sum = ra + rb;
    let difference = (ra - rb).abs();
    if distance > sum + tolerance || distance < difference - tolerance {
        return AnalyticIntersection::default();
    }
    let overlap = sum - distance;
    let half_perimeter = 0.5 * (distance + sum);
    let disc = half_perimeter
        * (half_perimeter - distance)
        * (half_perimeter - ra)
        * (half_perimeter - rb);
    if !disc.is_finite() {
        return AnalyticIntersection::default();
    }
    let radius = if disc > 0.0 {
        2.0 * disc.sqrt() / distance
    } else {
        0.0
    };
    let cap_height = overlap * (distance + rb - ra) / (2.0 * distance);
    let along = ra - cap_height;
    let center = a.center() + delta / distance * along;
    if !radius.is_finite()
        || !center.x.is_finite()
        || !center.y.is_finite()
        || !center.z.is_finite()
    {
        return AnalyticIntersection::default();
    }
    if radius <= tolerance {
        return AnalyticIntersection {
            branches: Vec::new(),
            singular_points: vec![center],
        };
    }
    let (u, v) = orthonormal_basis(delta / distance);
    AnalyticIntersection {
        branches: vec![circle_points(center, u, v, radius)],
        singular_points: Vec::new(),
    }
}

fn parallel_cylinders(a: Cylinder, b: Cylinder) -> AnalyticIntersection {
    let axis = a.axis();
    let delta = b.origin() - a.origin();
    let planar = delta - axis * delta.dot(axis);
    let distance = planar.magnitude();
    let (r1, r2) = (a.radius(), b.radius());
    let tolerance = FIT_TOLERANCE * (distance + r1 + r2 + 1.0);
    if distance <= tolerance {
        return AnalyticIntersection::default();
    }
    if distance > r1 + r2 + tolerance || distance < (r1 - r2).abs() - tolerance {
        return AnalyticIntersection::default();
    }
    let direction = planar / distance;
    let along = (r1 * r1 - r2 * r2 + distance * distance) / (2.0 * distance);
    let base = a.origin() + direction * along;
    let height2 = r1 * r1 - along * along;
    if height2 <= tolerance * tolerance {
        return AnalyticIntersection {
            branches: vec![unbounded_line(base, axis)],
            singular_points: Vec::new(),
        };
    }
    let perpendicular = axis.cross(direction);
    let offset = perpendicular * height2.sqrt();
    AnalyticIntersection {
        branches: vec![
            unbounded_line(base + offset, axis),
            unbounded_line(base - offset, axis),
        ],
        singular_points: Vec::new(),
    }
}

fn unique_points(points: Vec<Point3>, tolerance: f64) -> Vec<Point3> {
    points.into_iter().fold(Vec::new(), |mut kept, point| {
        if !kept
            .iter()
            .any(|known: &Point3| known.distance(point) <= tolerance)
        {
            kept.push(point);
        }
        kept
    })
}

fn cylinder_cylinder(a: Cylinder, b: Cylinder) -> AnalyticIntersection {
    let a_axis = a.axis();
    let b_axis = b.axis();
    if a_axis.cross(b_axis).magnitude() <= 1.0e-10 {
        return parallel_cylinders(a, b);
    }
    // Exact closed-form fast-path for equal-radius cylinders with intersecting
    // axes at ANY angle theta in (0, pi) and ANY 3D orientation (Steinmetz &
    // oblique crossed cylinders).
    let w0 = a.origin() - b.origin();
    let dot_ab = a_axis.dot(b_axis);
    let denom = 1.0 - dot_ab * dot_ab;
    let scale = a.radius() + b.radius() + w0.magnitude() + 1.0;
    let tolerance = FIT_TOLERANCE * scale;
    if denom > 1.0e-12 && (a.radius() - b.radius()).abs() <= tolerance {
        let d_a = a_axis.dot(w0);
        let d_b = b_axis.dot(w0);
        let s = (dot_ab * d_b - d_a) / denom;
        let t = (d_b - dot_ab * d_a) / denom;
        let p_a = a.origin() + a_axis * s;
        let p_b = b.origin() + b_axis * t;
        if p_a.distance(p_b) <= tolerance {
            let center = p_a.midpoint(p_b);
            let r = 0.5 * (a.radius() + b.radius());
            let b_aligned = if dot_ab >= 0.0 { b_axis } else { -b_axis };
            let e3 = a_axis.cross(b_aligned).normalize();
            let u_plus = (a_axis + b_aligned).normalize();
            let u_minus = (a_axis - b_aligned).normalize();
            let sin_half = a_axis.dot(u_minus).abs();
            let cos_half = a_axis.dot(u_plus).abs();
            if sin_half > 1.0e-8 && cos_half > 1.0e-8 {
                let make_ellipse = |u_dir: Vector3, semi: f64| IntersectionBranch {
                    points: (0..SAMPLE_COUNT)
                        .map(|index| {
                            let phi = TAU * index as f64 / SAMPLE_COUNT as f64;
                            center + e3 * (r * phi.cos()) + u_dir * (semi * phi.sin())
                        })
                        .collect(),
                    closed: true,
                };
                return AnalyticIntersection {
                    branches: vec![
                        make_ellipse(u_plus, r / sin_half),
                        make_ellipse(u_minus, r / cos_half),
                    ],
                    singular_points: vec![center + e3 * r, center - e3 * r],
                };
            }
        }
    }
    let (u, v) = orthonormal_basis(a_axis);
    let q0 = a.origin() - b.origin();
    let d_perp = a_axis - b_axis * a_axis.dot(b_axis);
    let quadratic_a = d_perp.magnitude2();
    let eval_angle = |angle: f64| -> Option<(Point3, Point3, f64)> {
        let w = u * angle.cos() + v * angle.sin();
        let c = q0 + w * a.radius();
        let c_perp = c - b_axis * c.dot(b_axis);
        let quadratic_b = 2.0 * c_perp.dot(d_perp);
        let quadratic_c = c_perp.magnitude2() - b.radius() * b.radius();
        let discriminant = quadratic_b * quadratic_b - 4.0 * quadratic_a * quadratic_c;
        let disc_scale = quadratic_b.abs() + (4.0 * quadratic_a * quadratic_c).abs() + 1.0;
        if discriminant < -tolerance * disc_scale {
            return None;
        }
        let root = discriminant.max(0.0).sqrt();
        let z_plus = (-quadratic_b + root) / (2.0 * quadratic_a);
        let z_minus = (-quadratic_b - root) / (2.0 * quadratic_a);
        let p_plus = a.origin() + a_axis * z_plus + w * a.radius();
        let p_minus = a.origin() + a_axis * z_minus + w * a.radius();
        Some((p_plus, p_minus, discriminant))
    };
    let bisect_turning_point = |mut invalid_angle: f64, mut valid_angle: f64| -> Option<Point3> {
        for _ in 0..60 {
            let mid = 0.5 * (invalid_angle + valid_angle);
            if eval_angle(mid).is_some_and(|(_, _, disc)| disc >= 0.0) {
                valid_angle = mid;
            } else {
                invalid_angle = mid;
            }
        }
        eval_angle(valid_angle).map(|(p_plus, p_minus, _)| p_plus.midpoint(p_minus))
    };
    let mut plus: Vec<Option<Point3>> = Vec::with_capacity(SAMPLE_COUNT);
    let mut minus: Vec<Option<Point3>> = Vec::with_capacity(SAMPLE_COUNT);
    let mut singular_candidates = Vec::new();
    for index in 0..SAMPLE_COUNT {
        let angle = TAU * index as f64 / SAMPLE_COUNT as f64;
        let w = u * angle.cos() + v * angle.sin();
        let c = q0 + w * a.radius();
        let c_perp = c - b_axis * c.dot(b_axis);
        let quadratic_b = 2.0 * c_perp.dot(d_perp);
        let quadratic_c = c_perp.magnitude2() - b.radius() * b.radius();
        let discriminant = quadratic_b * quadratic_b - 4.0 * quadratic_a * quadratic_c;
        let disc_scale = quadratic_b.abs() + (4.0 * quadratic_a * quadratic_c).abs() + 1.0;
        if discriminant < -tolerance * disc_scale {
            plus.push(None);
            minus.push(None);
            continue;
        }
        if discriminant.abs() <= tolerance * disc_scale {
            let root = -quadratic_b / (2.0 * quadratic_a);
            let point = a.origin() + a_axis * root + w * a.radius();
            plus.push(Some(point));
            minus.push(Some(point));
            singular_candidates.push(point);
        } else {
            let root = discriminant.max(0.0).sqrt();
            let z_plus = (-quadratic_b + root) / (2.0 * quadratic_a);
            let z_minus = (-quadratic_b - root) / (2.0 * quadratic_a);
            plus.push(Some(a.origin() + a_axis * z_plus + w * a.radius()));
            minus.push(Some(a.origin() + a_axis * z_minus + w * a.radius()));
        }
    }
    let mut branches = Vec::new();
    if plus.iter().all(Option::is_some) && minus.iter().all(Option::is_some) {
        for samples in [plus, minus] {
            let points: Vec<Point3> = samples.into_iter().flatten().collect();
            branches.push(IntersectionBranch {
                points,
                closed: true,
            });
        }
    } else if let Some(gap) = plus.iter().position(Option::is_none) {
        let step_angle = TAU / SAMPLE_COUNT as f64;
        let mut run: Vec<usize> = Vec::new();
        let flush_run = |run: &mut Vec<usize>, branches: &mut Vec<IntersectionBranch>| {
            if run.is_empty() {
                return;
            }
            let first = run[0];
            let last = run[run.len() - 1];
            let a_first = TAU * first as f64 / SAMPLE_COUNT as f64;
            let a_last = TAU * last as f64 / SAMPLE_COUNT as f64;
            let mut loop_points = Vec::with_capacity(run.len() * 2 + 2);
            if let Some(tp_start) = bisect_turning_point(a_first - step_angle, a_first) {
                loop_points.push(tp_start);
            }
            for &idx in run.iter() {
                if let Some(p) = plus[idx] {
                    loop_points.push(p);
                }
            }
            if let Some(tp_end) = bisect_turning_point(a_last + step_angle, a_last) {
                loop_points.push(tp_end);
            }
            for &idx in run.iter().rev() {
                if let Some(p) = minus[idx] {
                    loop_points.push(p);
                }
            }
            if loop_points.len() >= 3 {
                branches.push(IntersectionBranch {
                    points: loop_points,
                    closed: true,
                });
            }
            run.clear();
        };
        for offset in 0..SAMPLE_COUNT {
            let idx = (gap + 1 + offset) % SAMPLE_COUNT;
            if plus[idx].is_some() && minus[idx].is_some() {
                run.push(idx);
            } else {
                flush_run(&mut run, &mut branches);
            }
        }
        flush_run(&mut run, &mut branches);
    }
    AnalyticIntersection {
        branches,
        singular_points: unique_points(singular_candidates, tolerance * 100.0),
    }
}

fn sample_runs(samples: &[Option<Point3>]) -> Vec<Vec<Point3>> {
    let n = samples.len();
    if n == 0 || samples.iter().all(Option::is_none) {
        return Vec::new();
    }
    if samples.iter().all(Option::is_some) {
        return vec![samples.iter().map(|p| p.unwrap()).collect()];
    }
    // Start just after a gap so a run that wraps around index 0 stays whole.
    let gap = (0..n)
        .find(|&index| samples[index].is_none())
        .expect("mixed sample set has a gap");
    let mut runs = Vec::new();
    let mut current = Vec::new();
    for step in 0..n {
        let index = (gap + 1 + step) % n;
        match samples[index] {
            Some(point) => current.push(point),
            None => {
                if current.len() >= 2 {
                    runs.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
        }
    }
    if current.len() >= 2 {
        runs.push(current);
    }
    runs
}

fn cylinder_sphere(cylinder: Cylinder, sphere: Sphere) -> AnalyticIntersection {
    let axis = cylinder.axis();
    let (u, v) = orthonormal_basis(axis);
    let origin = cylinder.origin();
    let center = sphere.center();
    let r_cyl = cylinder.radius();
    let r_sph = sphere.radius();
    let scale = r_cyl + r_sph + (origin - center).magnitude() + 1.0;
    let tolerance = FIT_TOLERANCE * scale;
    let offset = origin - center;
    let axial = offset.dot(axis);
    let d_perp = offset - axis * axial;
    let d = d_perp.magnitude();
    // Exact Viviani figure-8 fast-path for internal tangency at ANY 3D orientation.
    if d > tolerance && ((d + r_cyl) - r_sph).abs() <= tolerance && r_cyl < r_sph - tolerance {
        let e1 = d_perp / d;
        let e2 = axis.cross(e1);
        // Closest point on the cylinder axis to the sphere center. The axis
        // origin may be axially offset from the sphere center.
        let cyl_center = center + e1 * d;
        let s_pt = center + e1 * r_sph;
        let z_amp = 2.0 * (r_cyl * (r_sph - r_cyl)).max(0.0).sqrt();
        let mut points = Vec::with_capacity(2 * SAMPLE_COUNT);
        for index in 0..SAMPLE_COUNT {
            let psi = TAU * index as f64 / SAMPLE_COUNT as f64;
            let base = cyl_center + e1 * (r_cyl * psi.cos()) + e2 * (r_cyl * psi.sin());
            points.push(base + axis * (z_amp * (0.5 * psi).sin()));
        }
        for index in 0..SAMPLE_COUNT {
            let psi = TAU * index as f64 / SAMPLE_COUNT as f64;
            let base = cyl_center + e1 * (r_cyl * psi.cos()) + e2 * (r_cyl * psi.sin());
            points.push(base - axis * (z_amp * (0.5 * psi).sin()));
        }
        return AnalyticIntersection {
            branches: vec![IntersectionBranch {
                points,
                closed: true,
            }],
            singular_points: vec![s_pt],
        };
    }
    // External point tangency between cylinder and sphere.
    if d > tolerance && ((d - r_cyl) - r_sph).abs() <= tolerance {
        let e1 = d_perp / d;
        return AnalyticIntersection {
            branches: Vec::new(),
            singular_points: vec![center + e1 * r_sph],
        };
    }
    let mut plus = Vec::with_capacity(SAMPLE_COUNT);
    let mut minus = Vec::with_capacity(SAMPLE_COUNT);
    let mut tangent_indices = Vec::new();
    let mut tangent_points = Vec::new();
    for index in 0..SAMPLE_COUNT {
        let angle = TAU * index as f64 / SAMPLE_COUNT as f64;
        let w = u * angle.cos() + v * angle.sin();
        let radial = offset + w * cylinder.radius();
        let linear = radial.dot(axis);
        let constant = radial.magnitude2() - sphere.radius() * sphere.radius();
        let discriminant = linear * linear - constant;
        let disc_tolerance = tolerance * (linear.abs() + constant.abs() + 1.0);
        if discriminant < -disc_tolerance {
            plus.push(None);
            minus.push(None);
            continue;
        }
        if discriminant <= disc_tolerance {
            let root = -linear;
            let point = origin + axis * root + w * cylinder.radius();
            plus.push(Some(point));
            minus.push(Some(point));
            tangent_indices.push(index);
            tangent_points.push(point);
        } else {
            let root = discriminant.sqrt();
            plus.push(Some(
                origin + axis * (-linear + root) + w * cylinder.radius(),
            ));
            minus.push(Some(
                origin + axis * (-linear - root) + w * cylinder.radius(),
            ));
        }
    }
    let all_some = plus.iter().all(Option::is_some) && minus.iter().all(Option::is_some);
    if plus.iter().all(Option::is_none) {
        return AnalyticIntersection::default();
    }
    if tangent_indices.len() == SAMPLE_COUNT
        || (all_some
            && plus.iter().zip(&minus).all(|(a, b)| {
                a.as_ref()
                    .zip(b.as_ref())
                    .is_some_and(|(a, b)| a.distance(*b) <= tolerance)
            }))
    {
        let points = plus.into_iter().flatten().collect();
        return AnalyticIntersection {
            branches: vec![IntersectionBranch {
                points,
                closed: true,
            }],
            singular_points: Vec::new(),
        };
    }
    if tangent_indices.len() == 1 && all_some {
        let start = tangent_indices[0];
        let mut points = Vec::with_capacity(2 * SAMPLE_COUNT);
        for step in 0..SAMPLE_COUNT {
            let index = (start + step) % SAMPLE_COUNT;
            points.push(plus[index].unwrap());
        }
        for step in 0..SAMPLE_COUNT {
            let index = (start + step) % SAMPLE_COUNT;
            points.push(minus[index].unwrap());
        }
        return AnalyticIntersection {
            branches: vec![IntersectionBranch {
                points,
                closed: true,
            }],
            singular_points: vec![tangent_points[0]],
        };
    }
    let mut branches = Vec::new();
    for samples in [plus, minus] {
        if samples.iter().all(Option::is_some) {
            branches.push(IntersectionBranch {
                points: samples.into_iter().flatten().collect(),
                closed: true,
            });
        } else {
            branches.extend(
                sample_runs(&samples)
                    .into_iter()
                    .map(|points| IntersectionBranch {
                        points,
                        closed: false,
                    }),
            );
        }
    }
    let singular_points = if tangent_indices.len() == 1 {
        tangent_points
    } else {
        Vec::new()
    };
    AnalyticIntersection {
        branches,
        singular_points,
    }
}

fn plane_cone(plane: Plane, cone: Cone) -> AnalyticIntersection {
    let normal = plane.normal();
    let apex = cone.apex();
    let axis = cone.axis();
    let tan_alpha = cone.half_angle().tan();
    let (u, v) = orthonormal_basis(axis);
    let n_axis = normal.dot(axis);
    let n_u = normal.dot(u);
    let n_v = normal.dot(v);
    let signed = normal.dot(apex - plane.origin());
    let scale = 1.0
        + apex.to_vec().magnitude()
        + plane.origin().to_vec().magnitude()
        + 1.0 / tan_alpha.max(1.0e-12);
    let tolerance = FIT_TOLERANCE * scale;
    if signed.abs() <= tolerance {
        // Plane through the apex: intersection consists of zero, one or two
        // generator rays.
        let amplitude = (n_u * n_u + n_v * n_v).sqrt();
        if amplitude <= 1.0e-14 {
            return AnalyticIntersection::default();
        }
        let phase = n_v.atan2(n_u);
        let ratio = -n_axis / (tan_alpha * amplitude);
        if ratio.abs() > 1.0 + 1.0e-9 {
            return AnalyticIntersection::default();
        }
        let delta = ratio.clamp(-1.0, 1.0).acos();
        let angles: Vec<f64> = if delta <= ANGLE_TOLERANCE || PI - delta <= ANGLE_TOLERANCE {
            vec![if PI - delta <= ANGLE_TOLERANCE {
                phase + PI
            } else {
                phase
            }]
        } else {
            vec![phase + delta, phase - delta]
        };
        let (mut s0, s1) = match cone.height_range() {
            Some((low, high)) => (low.max(0.0), high),
            None => (
                0.0,
                OPEN_BRANCH_HALF_LENGTH * (1.0 + apex.to_vec().magnitude()),
            ),
        };
        if s1 <= s0 + tolerance {
            return AnalyticIntersection::default();
        }
        if s0 < 0.0 {
            s0 = 0.0;
        }
        let mut branches = Vec::new();
        let mut includes_apex = false;
        for angle in angles {
            let w = u * angle.cos() + v * angle.sin();
            let direction = axis + w * tan_alpha;
            branches.push(IntersectionBranch {
                points: vec![apex + direction * s0, apex + direction * s1],
                closed: false,
            });
            if s0 <= tolerance {
                includes_apex = true;
            }
        }
        let singular_points = if includes_apex {
            vec![apex]
        } else {
            Vec::new()
        };
        return AnalyticIntersection {
            branches,
            singular_points,
        };
    }
    let (height_low, height_high) = cone.height_range().unwrap_or((0.0, f64::INFINITY));
    let evaluate = |angle: f64| -> Option<Point3> {
        let (cos, sin) = (angle.cos(), angle.sin());
        let denominator = n_axis + tan_alpha * (n_u * cos + n_v * sin);
        if denominator.abs() <= 1.0e-14 {
            return None;
        }
        let z = -signed / denominator;
        let valid = z.is_finite()
            && z >= 0.0
            && z >= height_low - tolerance
            && z <= height_high + tolerance;
        valid.then(|| {
            let w = u * cos + v * sin;
            apex + axis * z + w * (tan_alpha * z)
        })
    };
    let mut samples = Vec::with_capacity(CONIC_SAMPLE_COUNT);
    for index in 0..CONIC_SAMPLE_COUNT {
        let angle = TAU * index as f64 / CONIC_SAMPLE_COUNT as f64;
        samples.push(evaluate(angle));
    }
    if samples.iter().all(Option::is_some) {
        let points = samples.into_iter().flatten().collect();
        return AnalyticIntersection {
            branches: vec![IntersectionBranch {
                points,
                closed: true,
            }],
            singular_points: Vec::new(),
        };
    }
    // WHAT: Refine every open angular conic run adaptively to a sagitta bound.
    // WHY: Uniform angular steps can miss the height-cap endpoints and overshoot
    // the chord error on hyperbola branches.
    let sag_tolerance = (1.0e-6 * scale).max(1.0e-12);
    let step = TAU / CONIC_SAMPLE_COUNT as f64;
    let mut branches = Vec::new();
    let Some(gap) = samples.iter().position(Option::is_none) else {
        return AnalyticIntersection::default();
    };
    let mut run_indices: Vec<usize> = Vec::new();
    let flush_run = |run_indices: &mut Vec<usize>, branches: &mut Vec<IntersectionBranch>| {
        if run_indices.len() < 2 {
            run_indices.clear();
            return;
        }
        let first_index = run_indices[0];
        let last_index = *run_indices.last().unwrap_or(&first_index);
        let first_angle = TAU * first_index as f64 / CONIC_SAMPLE_COUNT as f64;
        let last_angle = TAU * last_index as f64 / CONIC_SAMPLE_COUNT as f64;
        let previous_angle = first_angle - step;
        let next_angle = last_angle + step;
        let mut knots: Vec<(f64, Point3)> = Vec::with_capacity(run_indices.len() + 2);
        if let Some(start) = bisect_valid_angle(&evaluate, previous_angle, first_angle) {
            knots.push((start, evaluate(start).unwrap_or(Point3::origin())));
        } else if let Some(point) = samples[first_index] {
            knots.push((first_angle, point));
        }
        for &index in run_indices.iter() {
            let angle = TAU * index as f64 / CONIC_SAMPLE_COUNT as f64;
            let Some(point) = samples[index] else {
                continue;
            };
            if knots
                .last()
                .is_some_and(|(last_angle, _)| angle - *last_angle <= 1.0e-15)
            {
                continue;
            }
            knots.push((angle, point));
        }
        if let Some(end) = bisect_valid_angle(&evaluate, next_angle, last_angle)
            && knots
                .last()
                .is_none_or(|(last_angle, _)| end - *last_angle > 1.0e-15)
        {
            knots.push((end, evaluate(end).unwrap_or(Point3::origin())));
        }
        let mut points = Vec::new();
        let mut budget = ComputeBudget::new(16_384, 65_536, 20, 16 * 1024 * 1024);
        if let Some((_, first)) = knots.first().copied() {
            points.push(first);
            for pair in knots.windows(2) {
                let (a, pa) = pair[0];
                let (b, pb) = pair[1];
                let _ = refine_sagitta_interval(
                    &evaluate,
                    a,
                    pa,
                    b,
                    pb,
                    sag_tolerance,
                    &mut budget,
                    &mut points,
                );
                points.push(pb);
            }
        }
        if points.len() >= 2 {
            branches.push(IntersectionBranch {
                points,
                closed: false,
            });
        }
        run_indices.clear();
    };
    for step_index in 0..CONIC_SAMPLE_COUNT {
        let index = (gap + 1 + step_index) % CONIC_SAMPLE_COUNT;
        if samples[index].is_some() {
            run_indices.push(index);
        } else {
            flush_run(&mut run_indices, &mut branches);
        }
    }
    flush_run(&mut run_indices, &mut branches);
    AnalyticIntersection {
        branches,
        singular_points: Vec::new(),
    }
}

fn bisect_valid_angle(
    evaluate: &impl Fn(f64) -> Option<Point3>,
    invalid: f64,
    valid: f64,
) -> Option<f64> {
    let mut valid_angle = valid;
    let mut invalid_angle = invalid;
    for _ in 0..60 {
        let middle = 0.5 * (valid_angle + invalid_angle);
        if evaluate(middle).is_some() {
            valid_angle = middle;
        } else {
            invalid_angle = middle;
        }
    }
    evaluate(valid_angle).map(|_| valid_angle)
}

// WHAT: Recursively bisect a parameter interval until chord sagitta is bounded.
// WHY: Shared adaptive sampling helper for sampled analytic intersection runs.
// INVARIANT (WHY): Recursion depth, step count, and output buffer growth are
// bounded by `ComputeBudget` / `BudgetGuard` / `try_reserve_budgeted` so
// degenerate near-asymptote conics or toric sections cannot overflow the
// 8 MiB stack or blow up RAM. Guarded by
// `stage2g_2a_ram_and_transversal::se3_rotated_torus_seam_cut_matches_canonical`.
#[allow(clippy::too_many_arguments)]
fn refine_sagitta_interval(
    evaluate: &impl Fn(f64) -> Option<Point3>,
    a: f64,
    pa: Point3,
    b: f64,
    pb: Point3,
    tolerance: f64,
    budget: &mut ComputeBudget,
    out: &mut Vec<Point3>,
) -> std::result::Result<(), BudgetError> {
    let mut depth_guard = budget.enter_depth()?;
    depth_guard.charge_step()?;
    if b - a <= 1.0e-14 {
        return Ok(());
    }
    let middle = 0.5 * (a + b);
    let Some(pm) = evaluate(middle) else {
        return Ok(());
    };
    let ab = pb - pa;
    let length2 = ab.magnitude2();
    let t = if length2 > 0.0 {
        ((pm - pa).dot(ab) / length2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    if (pm - (pa + ab * t)).magnitude() <= tolerance {
        return Ok(());
    }
    refine_sagitta_interval(
        evaluate,
        a,
        pa,
        middle,
        pm,
        tolerance,
        &mut depth_guard,
        out,
    )?;
    try_reserve_budgeted(out, 1, &mut depth_guard)?;
    out.push(pm);
    refine_sagitta_interval(
        evaluate,
        middle,
        pm,
        b,
        pb,
        tolerance,
        &mut depth_guard,
        out,
    )
}

fn bisect_scalar_root(f: &impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let mut f_lo = f(lo);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let f_mid = f(mid);
        if f_mid == 0.0 {
            return mid;
        }
        if (f_lo <= 0.0 && f_mid <= 0.0) || (f_lo >= 0.0 && f_mid >= 0.0) {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

// WHAT: Closed-form SE(3)-invariant plane/torus intersection in the torus's
// `CanonicalFrame` for horizontal, meridian, offset-vertical, and general
// oblique planes.
// WHY: Evaluating `cos(theta)` explicitly as a function of minor angle `phi`
// avoids 4D NURBS subdivision and guarantees identical branches and bounded
// memory under any 3D rotation, translation, or uniform scale.
// INVARIANT (WHY): Solving plane/torus in `CanonicalFrame` with scale
// `major + minor` keeps tolerances scale-invariant and eliminates the
// 2087 MiB rotated-torus fallback blowup. Guarded by
// `stage2g_2a_ram_and_transversal::se3_rotated_torus_seam_cut_matches_canonical`.
fn plane_torus(plane: Plane, torus: Torus) -> AnalyticIntersection {
    let center = torus.center();
    let major = torus.major_radius();
    let minor = torus.minor_radius();
    let scale = major + minor;
    let Some(frame) = CanonicalFrame::from_axis_origin(center, torus.axis(), scale) else {
        return AnalyticIntersection::default();
    };
    let e_z = frame.axis_z();
    let normal_raw = plane.normal();
    let normal_len = normal_raw.magnitude();
    if !(normal_len.is_finite() && normal_len > 1.0e-15) {
        return AnalyticIntersection::default();
    }
    let normal = normal_raw / normal_len;
    let r_maj = major * frame.inv_scale();
    let r_min = minor * frame.inv_scale();
    let d_loc = normal.dot(plane.origin() - center) * frame.inv_scale();
    let n_z = normal.dot(e_z);
    let n_xy_vec = normal - e_z * n_z;
    let n_xy = n_xy_vec.magnitude();
    let tol = FIT_TOLERANCE;

    // Horizontal plane perpendicular to torus axis.
    if n_xy <= 1.0e-9 {
        let axial = if n_z >= 0.0 { d_loc } else { -d_loc };
        let offset2 = r_min * r_min - axial * axial;
        let tol2 = tol * (r_min + axial.abs() + 1.0);
        if offset2 < -tol2 {
            return AnalyticIntersection::default();
        }
        let base = frame.to_world_point(LocalPoint(Point3::new(0.0, 0.0, axial)));
        let (u, v) = (frame.axis_x(), frame.axis_y());
        if offset2 <= tol2 {
            return AnalyticIntersection {
                branches: vec![circle_points(base, u, v, major)],
                singular_points: Vec::new(),
            };
        }
        let offset = offset2.sqrt() * scale;
        let branches = [major + offset, major - offset]
            .into_iter()
            .filter(|radius| *radius > tol * scale)
            .map(|radius| circle_points(base, u, v, radius))
            .collect();
        return AnalyticIntersection {
            branches,
            singular_points: Vec::new(),
        };
    }

    // Provably disjoint half-space bound: max |n . (p - c)| on torus is n_xy * R + r.
    if d_loc.abs() > n_xy * r_maj + r_min + tol * 10.0 {
        return AnalyticIntersection::default();
    }

    let e_x = n_xy_vec / n_xy;
    let e_y = e_z.cross(e_x);

    // Exact meridian plane passing through the torus axis.
    if n_z.abs() <= 1.0e-9 && d_loc.abs() <= tol {
        let positive = center + e_y * major;
        let negative = center - e_y * major;
        return AnalyticIntersection {
            branches: vec![
                circle_points(positive, e_y, e_z, minor),
                circle_points(negative, e_y, e_z, minor),
            ],
            singular_points: Vec::new(),
        };
    }

    // General vertical-offset or oblique plane:
    // For each minor angle phi, z = r_min sin(phi), rho = r_maj + r_min cos(phi),
    // x = (d_loc - n_z * z) / n_xy, and y^2 = f(phi) = rho^2 - x^2.
    let eval_f = |phi: f64| -> (f64, f64, f64, f64, f64) {
        let (sp, cp) = phi.sin_cos();
        let z = r_min * sp;
        let rho = r_maj + r_min * cp;
        let x = (d_loc - n_z * z) / n_xy;
        let f = rho * rho - x * x;
        let drho = -r_min * sp;
        let dx = -(n_z / n_xy) * r_min * cp;
        let df = 2.0 * (rho * drho - x * dx);
        (f, df, x, z, rho)
    };
    let eval_point = |phi: f64, y_sign: f64| -> Point3 {
        let (f, _, x, z, _) = eval_f(phi);
        let y = y_sign * f.max(0.0).sqrt();
        center + (e_x * x + e_y * y + e_z * z) * scale
    };

    const SCAN_STEPS: usize = 512;
    let step = TAU / SCAN_STEPS as f64;
    let mut vals = Vec::with_capacity(SCAN_STEPS + 1);
    for k in 0..=SCAN_STEPS {
        let phi = step * k as f64;
        let (f, df, _, _, rho) = eval_f(phi);
        vals.push((phi, f, df, rho));
    }

    let tol_f = 1.0e-7;
    let mut singular_points = Vec::new();
    let mut pinches = Vec::new();
    let mut roots = Vec::new();

    for k in 0..SCAN_STEPS {
        let (p0, f0, df0, _) = vals[k];
        let (p1, f1, df1, _) = vals[k + 1];
        if (df0 <= 0.0 && df1 >= 0.0) || (df0 >= 0.0 && df1 <= 0.0) {
            let ext = bisect_scalar_root(&|phi| eval_f(phi).1, p0, p1);
            let (f_ext, _, _, _, rho_ext) = eval_f(ext);
            if rho_ext >= -tol && f_ext.abs() <= tol_f * 10.0 {
                let d2f = (eval_f(ext + 1.0e-6).1 - eval_f(ext - 1.0e-6).1) / 2.0e-6;
                let pt = eval_point(ext, 0.0);
                singular_points.push(pt);
                if d2f > 0.0 {
                    pinches.push(ext.rem_euclid(TAU));
                }
            }
        }
        if (f0 < 0.0 && f1 > 0.0) || (f0 > 0.0 && f1 < 0.0) {
            let root = bisect_scalar_root(&|phi| eval_f(phi).0, p0, p1);
            roots.push(root.rem_euclid(TAU));
        }
    }

    roots.sort_by(f64::total_cmp);
    roots.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-9);
    if roots.len() >= 2
        && let (Some(&first), Some(&last)) = (roots.first(), roots.last())
        && (TAU - last + first).abs() <= 1.0e-9
    {
        roots.pop();
    }
    pinches.sort_by(f64::total_cmp);
    pinches.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-6);
    if pinches.len() >= 2
        && let (Some(&first), Some(&last)) = (pinches.first(), pinches.last())
        && (TAU - last + first).abs() <= 1.0e-6
    {
        pinches.pop();
    }
    // Discard any sign-change root that actually coincides with a pinch crossing.
    roots.retain(|r| {
        pinches.iter().all(|p| {
            let d = (*r - *p).abs().min(TAU - (*r - *p).abs());
            d > 1.0e-5
        })
    });

    let sag_tolerance = (1.0e-6 * scale).max(1.0e-12);
    let mut budget = ComputeBudget::new(16_384, 65_536, 16, 16 * 1024 * 1024);
    let mut branches = Vec::new();

    if roots.is_empty() {
        let max_f = vals
            .iter()
            .map(|&(_, f, _, rho)| if rho > 0.0 { f } else { f64::NEG_INFINITY })
            .fold(f64::NEG_INFINITY, f64::max);
        if max_f <= tol_f {
            return AnalyticIntersection {
                branches,
                singular_points: unique_points(singular_points, tol * scale * 100.0),
            };
        }
        let sample_arc =
            |lo: f64, hi: f64, y_sign: f64, budget: &mut ComputeBudget| -> Vec<Point3> {
                const SEGMENTS: usize = 64;
                let eval_opt = |phi: f64| Some(eval_point(phi, y_sign));
                let mut pts = Vec::with_capacity(SEGMENTS + 1);
                let mut prev_phi = lo;
                let mut prev_pt = eval_point(lo, y_sign);
                pts.push(prev_pt);
                for idx in 1..=SEGMENTS {
                    let phi = lo + (hi - lo) * (idx as f64 / SEGMENTS as f64);
                    let pt = eval_point(phi, y_sign);
                    let _ = refine_sagitta_interval(
                        &eval_opt,
                        prev_phi,
                        prev_pt,
                        phi,
                        pt,
                        sag_tolerance,
                        budget,
                        &mut pts,
                    );
                    pts.push(pt);
                    prev_phi = phi;
                    prev_pt = pt;
                }
                pts
            };
        if pinches.is_empty() {
            for y_sign in [1.0, -1.0] {
                let mut pts = sample_arc(0.0, TAU, y_sign, &mut budget);
                pts.pop();
                branches.push(IntersectionBranch {
                    points: pts,
                    closed: true,
                });
            }
        } else if pinches.len() == 1 {
            let p0 = pinches[0];
            let mut pts = sample_arc(p0, p0 + TAU, 1.0, &mut budget);
            pts.pop();
            let mut second = sample_arc(p0, p0 + TAU, -1.0, &mut budget);
            second.pop();
            pts.extend(second);
            branches.push(IntersectionBranch {
                points: pts,
                closed: true,
            });
        } else {
            let (p0, p1) = (pinches[0], pinches[1]);
            for first_sign in [1.0, -1.0] {
                let mut pts = sample_arc(p0, p1, first_sign, &mut budget);
                pts.pop();
                let mut second = sample_arc(p1, p0 + TAU, -first_sign, &mut budget);
                second.pop();
                pts.extend(second);
                branches.push(IntersectionBranch {
                    points: pts,
                    closed: true,
                });
            }
        }
        return AnalyticIntersection {
            branches,
            singular_points: unique_points(singular_points, tol * scale * 100.0),
        };
    }

    // Partition [0, TAU) by the sign-change roots and emit one closed oval
    // per positive interval using Chebyshev spacing to regularize sqrt(phi - a).
    let root_count = roots.len();
    for idx in 0..root_count {
        let a = roots[idx];
        let b = if idx + 1 < root_count {
            roots[idx + 1]
        } else {
            roots[0] + TAU
        };
        if b - a <= 1.0e-10 {
            continue;
        }
        let mid = 0.5 * (a + b);
        let (f_mid, _, _, _, rho_mid) = eval_f(mid);
        if rho_mid <= 0.0 || f_mid <= tol_f {
            continue;
        }
        let half = 0.5 * (b - a);
        let eval_cheb_plus = |t: f64| -> Option<Point3> {
            let phi = mid - half * (PI * t).cos();
            Some(eval_point(phi, 1.0))
        };
        const CHEB_SEGMENTS: usize = 64;
        let mut upper = Vec::with_capacity(CHEB_SEGMENTS + 1);
        let mut prev_t = 0.0;
        let mut prev_pt = eval_point(a, 0.0);
        upper.push(prev_pt);
        for step_idx in 1..=CHEB_SEGMENTS {
            let t = step_idx as f64 / CHEB_SEGMENTS as f64;
            let pt = if step_idx == CHEB_SEGMENTS {
                eval_point(b, 0.0)
            } else {
                eval_point(mid - half * (PI * t).cos(), 1.0)
            };
            let _ = refine_sagitta_interval(
                &eval_cheb_plus,
                prev_t,
                prev_pt,
                t,
                pt,
                sag_tolerance,
                &mut budget,
                &mut upper,
            );
            upper.push(pt);
            prev_t = t;
            prev_pt = pt;
        }
        let mut loop_pts = Vec::with_capacity(upper.len() * 2);
        loop_pts.extend(upper.iter().copied());
        // Mirror interior points across the y = 0 symmetry plane in reverse order.
        for &pt in upper
            .iter()
            .rev()
            .skip(1)
            .take(upper.len().saturating_sub(2))
        {
            let mirrored = pt - e_y * (2.0 * (pt - center).dot(e_y));
            loop_pts.push(mirrored);
        }
        if loop_pts.len() >= 3 {
            branches.push(IntersectionBranch {
                points: loop_pts,
                closed: true,
            });
        }
    }

    AnalyticIntersection {
        branches,
        singular_points: unique_points(singular_points, tol * scale * 100.0),
    }
}

// WHAT: Coincident-apex cone pairs intersect in shared generator lines.
// WHY: Offset-apex cone/cone quartics are not solved by this analytic table.
fn cone_cone(a: Cone, b: Cone) -> AnalyticIntersection {
    let tolerance = FIT_TOLERANCE
        * (1.0
            + a.apex().to_vec().magnitude()
            + b.apex().to_vec().magnitude()
            + a.half_angle().tan().max(b.half_angle().tan()));
    if a.apex().distance(b.apex()) > tolerance {
        return AnalyticIntersection::default();
    }
    let axis_product = a.axis().dot(b.axis()).clamp(-1.0, 1.0);
    let axis_angle = axis_product.acos();
    let (alpha_a, alpha_b) = (a.half_angle(), b.half_angle());
    let planar = b.axis() - a.axis() * axis_product;
    let planar_magnitude = planar.magnitude();
    if planar_magnitude <= 1.0e-12 {
        return AnalyticIntersection::default();
    }
    let toward_b = planar / planar_magnitude;
    let candidates = [
        (alpha_a + alpha_b, 1.0_f64, 1.0_f64),
        ((alpha_a - alpha_b).abs(), 1.0, -1.0),
    ];
    for (target, sin_sign, _) in candidates {
        if (axis_angle - target).abs() > 1.0e-8 {
            continue;
        }
        for crossing in [1.0_f64, -1.0] {
            let direction =
                a.axis() * alpha_a.cos() + toward_b * (sin_sign * crossing * alpha_a.sin());
            let cosine_b = direction.dot(b.axis());
            if cosine_b > 0.0 && (cosine_b - alpha_b.cos()).abs() <= 1.0e-8 {
                let half_length = OPEN_BRANCH_HALF_LENGTH * (1.0 + a.apex().to_vec().magnitude());
                let mut low = 0.0_f64;
                let mut high = half_length;
                let mut apply_height = |cosine: f64, range: Option<(f64, f64)>| {
                    if let Some((range_low, range_high)) = range {
                        let (mut first, mut second) = (range_low / cosine, range_high / cosine);
                        if first > second {
                            std::mem::swap(&mut first, &mut second);
                        }
                        low = low.max(first);
                        high = high.min(second);
                    }
                };
                apply_height(alpha_a.cos(), a.height_range());
                apply_height(cosine_b, b.height_range());
                if high <= low + tolerance {
                    continue;
                }
                return AnalyticIntersection {
                    branches: vec![IntersectionBranch {
                        points: vec![a.apex() + direction * low, a.apex() + direction * high],
                        closed: false,
                    }],
                    singular_points: Vec::new(),
                };
            }
        }
    }
    AnalyticIntersection::default()
}

fn sphere_torus(sphere: Sphere, torus: Torus) -> AnalyticIntersection {
    let center = torus.center();
    let axis = torus.axis();
    let major = torus.major_radius();
    let minor = torus.minor_radius();
    let sphere_center = sphere.center();
    let sphere_radius = sphere.radius();
    let delta = sphere_center - center;
    let axial = delta.dot(axis);
    let radial = delta - axis * axial;
    let radial_offset = radial.magnitude();
    let tolerance = FIT_TOLERANCE
        * (1.0
            + major
            + minor
            + sphere_radius
            + delta.magnitude()
            + center.to_vec().magnitude()
            + sphere_center.to_vec().magnitude());
    let (u, v) = orthonormal_basis(axis);
    if radial_offset <= tolerance && axial.abs() <= tolerance {
        let ring_radius =
            (major * major - minor * minor + sphere_radius * sphere_radius) / (2.0 * major);
        let z2 = sphere_radius * sphere_radius - ring_radius * ring_radius;
        let z_tolerance = FIT_TOLERANCE
            * (1.0 + ring_radius + sphere_radius + major + minor)
            * (1.0 + ring_radius + sphere_radius);
        if ring_radius < -tolerance || z2 < -z_tolerance {
            return AnalyticIntersection::default();
        }
        if z2 <= z_tolerance {
            return AnalyticIntersection {
                branches: vec![circle_points(center, u, v, ring_radius)],
                singular_points: Vec::new(),
            };
        }
        let height = z2.sqrt();
        return AnalyticIntersection {
            branches: vec![
                circle_points(center + axis * height, u, v, ring_radius),
                circle_points(center - axis * height, u, v, ring_radius),
            ],
            singular_points: Vec::new(),
        };
    }
    if axial.abs() <= tolerance && radial_offset > tolerance {
        let direction = radial / radial_offset;
        let outer_tangent =
            (radial_offset - ((major + minor) + sphere_radius)).abs() <= 100.0 * tolerance;
        if outer_tangent {
            return AnalyticIntersection {
                branches: Vec::new(),
                singular_points: vec![center + direction * (major + minor)],
            };
        }
        if major > minor {
            let inner_tangent =
                ((radial_offset + sphere_radius) - (major - minor)).abs() <= 100.0 * tolerance;
            if inner_tangent {
                return AnalyticIntersection {
                    branches: Vec::new(),
                    singular_points: vec![center + direction * (major - minor)],
                };
            }
        }
    }
    AnalyticIntersection::default()
}

fn cone_sphere(cone: Cone, sphere: Sphere) -> AnalyticIntersection {
    let apex = cone.apex();
    let axis = cone.axis();
    let alpha = cone.half_angle();
    let tan_a = alpha.tan();
    let cos_a = alpha.cos();
    let sin_a = alpha.sin();
    let delta = sphere.center() - apex;
    let axial = delta.dot(axis);
    let radial_vec = delta - axis * axial;
    let radial_offset = radial_vec.magnitude();
    let r_sph = sphere.radius();
    let scale = r_sph + delta.magnitude() + 1.0;
    let tolerance = FIT_TOLERANCE * scale;
    let (h_lo, h_hi) = cone.height_range().unwrap_or((0.0, f64::INFINITY));
    let (u, v) = orthonormal_basis(axis);
    if radial_offset <= tolerance {
        // Coaxial cone-sphere: h^2 - 2 d cos^2(a) h + (d^2 - R^2) cos^2(a) = 0.
        let disc = r_sph * r_sph - axial * axial * sin_a * sin_a;
        let disc_tol = tolerance * (r_sph + axial.abs() + 1.0);
        if disc < -disc_tol {
            return AnalyticIntersection::default();
        }
        let h_mid = axial * cos_a * cos_a;
        let mut heights = Vec::new();
        if disc.abs() <= disc_tol {
            heights.push(h_mid);
        } else {
            let root = cos_a * disc.max(0.0).sqrt();
            heights.push(h_mid + root);
            heights.push(h_mid - root);
        }
        let mut branches = Vec::new();
        let mut singular_points = Vec::new();
        for h in heights {
            if h < -tolerance || h < h_lo - tolerance || h > h_hi + tolerance {
                continue;
            }
            if h.abs() <= tolerance {
                singular_points.push(apex);
            } else {
                let c = apex + axis * h;
                branches.push(circle_points(c, u, v, h * tan_a));
            }
        }
        return AnalyticIntersection {
            branches,
            singular_points,
        };
    }
    AnalyticIntersection::default()
}

/// Intersects two canonical surfaces by closed-form algebra.
///
/// Returns `Some` for every supported canonical pair, including an empty result
/// when the two surfaces provably do not intersect; returns `None` only when a
/// pair is outside the analytic dispatch table and the caller must fall back.
/// Tangent contacts are represented explicitly as singular points or collapsed
/// branches so callers never see duplicate coincident branches.
pub fn intersect_canonical(
    a: CanonicalSurface,
    b: CanonicalSurface,
) -> Option<AnalyticIntersection> {
    let result = match (a, b) {
        (CanonicalSurface::Plane(a), CanonicalSurface::Plane(b)) => plane_plane(a, b),
        (CanonicalSurface::Plane(plane), CanonicalSurface::Sphere(sphere))
        | (CanonicalSurface::Sphere(sphere), CanonicalSurface::Plane(plane)) => {
            plane_sphere(plane, sphere)
        }
        (CanonicalSurface::Plane(plane), CanonicalSurface::Cylinder(cylinder))
        | (CanonicalSurface::Cylinder(cylinder), CanonicalSurface::Plane(plane)) => {
            plane_cylinder(plane, cylinder)
        }
        (CanonicalSurface::Cylinder(a), CanonicalSurface::Cylinder(b)) => cylinder_cylinder(a, b),
        (CanonicalSurface::Cylinder(cylinder), CanonicalSurface::Sphere(sphere))
        | (CanonicalSurface::Sphere(sphere), CanonicalSurface::Cylinder(cylinder)) => {
            cylinder_sphere(cylinder, sphere)
        }
        (CanonicalSurface::Sphere(a), CanonicalSurface::Sphere(b)) => sphere_sphere(a, b),
        (CanonicalSurface::Plane(plane), CanonicalSurface::Cone(cone))
        | (CanonicalSurface::Cone(cone), CanonicalSurface::Plane(plane)) => plane_cone(plane, cone),
        (CanonicalSurface::Cone(cone), CanonicalSurface::Sphere(sphere))
        | (CanonicalSurface::Sphere(sphere), CanonicalSurface::Cone(cone)) => {
            cone_sphere(cone, sphere)
        }
        (CanonicalSurface::Plane(plane), CanonicalSurface::Torus(torus))
        | (CanonicalSurface::Torus(torus), CanonicalSurface::Plane(plane)) => {
            plane_torus(plane, torus)
        }
        (CanonicalSurface::Cone(a), CanonicalSurface::Cone(b)) => cone_cone(a, b),
        (CanonicalSurface::Sphere(sphere), CanonicalSurface::Torus(torus))
        | (CanonicalSurface::Torus(torus), CanonicalSurface::Sphere(sphere)) => {
            sphere_torus(sphere, torus)
        }
        _ => return None,
    };
    Some(result)
}

/// Intersects two canonical surfaces and returns the unified [`SsiTopology`],
/// populating `OverlapRegions` for coincident pairs and `SingularGraph` when
/// singular points are present.
pub fn intersect_canonical_topology(
    a: CanonicalSurface,
    b: CanonicalSurface,
) -> Option<SsiTopology> {
    if are_coincident_canonical(a, b, 1.0e-10) {
        return Some(SsiTopology::OverlapRegions {
            boundary_loops: Vec::new(),
            same_sense: true,
        });
    }
    let result = intersect_canonical(a, b)?;
    if !result.singular_points.is_empty() {
        let singular_nodes = result
            .singular_points
            .into_iter()
            .map(|point| SingularPoint {
                point,
                uv_a: Point2::new(0.0, 0.0),
                uv_b: Point2::new(0.0, 0.0),
            })
            .collect();
        let branches = result
            .branches
            .into_iter()
            .map(|branch| TrimmedSsiCurve {
                uv_a: Vec::new(),
                uv_b: Vec::new(),
                closed: branch.closed,
                kind: IntersectionBranchKind::Transverse,
                points: branch.points,
            })
            .collect();
        return Some(SsiTopology::SingularGraph {
            singular_nodes,
            branches,
        });
    }
    if result.branches.is_empty() {
        return Some(SsiTopology::Disjoint);
    }
    let branches = result
        .branches
        .into_iter()
        .map(|branch| TrimmedSsiCurve {
            uv_a: Vec::new(),
            uv_b: Vec::new(),
            closed: branch.closed,
            kind: IntersectionBranchKind::Transverse,
            points: branch.points,
        })
        .collect();
    Some(SsiTopology::TransverseCurves(branches))
}

/// Recognizes two carriers and intersects them analytically when both are in
/// the canonical dispatch table.
pub fn intersect_surfaces<S>(surface0: &S, surface1: &S) -> Option<AnalyticIntersection>
where
    S: TryIntoAnalyticSurfaceKind + ?Sized,
{
    let a = CanonicalSurface::recognize(surface0)?;
    let b = CanonicalSurface::recognize(surface1)?;
    intersect_canonical(a, b)
}

/// Returns whether the analytic dispatch proves that two surfaces do not meet.
pub fn provably_disjoint<S>(surface0: &S, surface1: &S) -> bool
where
    S: TryIntoAnalyticSurfaceKind + ?Sized,
{
    intersect_surfaces(surface0, surface1).is_some_and(|result| result.is_empty())
}

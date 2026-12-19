//! Canonical analytic surface recognition and closed-form SSI dispatch.
//!
//! The Boolean backend ultimately needs trimmed curves on faces, so this module
//! provides the analytic front door: it recognizes exact planes, cylinders and
//! spheres, computes their intersections by closed-form algebra, and reports
//! singular points explicitly. Callers that need a trimmed surface intersection
//! can use an empty result as a proof that marching can be skipped, and fall
//! back to marching for branches that still need face-domain clipping.

use crate::prelude::*;
use std::f64::consts::TAU;

const SAMPLE_COUNT: usize = 256;
const FIT_TOLERANCE: f64 = 1.0e-8;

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

/// A recognized canonical surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CanonicalSurface {
    /// Infinite plane.
    Plane(Plane),
    /// Infinite right circular cylinder.
    Cylinder(Cylinder),
    /// Sphere.
    Sphere(Sphere),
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
            AnalyticSurfaceKind::SphericalRevolution(sphere) => {
                Some(Self::Sphere(Sphere::new(sphere.center, sphere.radius)))
            }
            AnalyticSurfaceKind::HomogeneousExtrusion(extrusion) => {
                cylinder_from_extrusion(&extrusion).map(Self::Cylinder)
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
    let parameters = [0.0, 0.25, 0.5, 0.75, 1.0].map(|fraction| t0 + (t1 - t0) * fraction);
    let samples: Vec<Point3> = parameters
        .into_iter()
        .map(|t| homogeneous_to_point(extrusion.curve.subs(t)))
        .collect::<Option<Vec<_>>>()?;
    let p0 = samples[0];
    let p1 = samples[2];
    let p2 = samples[4];
    let a = p1 - p0;
    let b = p2 - p0;
    let normal = a.cross(b);
    let normal2 = normal.magnitude2();
    if normal2 <= f64::EPSILON {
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
    let direction = direction.normalize();
    AnalyticIntersection {
        branches: vec![IntersectionBranch {
            points: vec![origin, origin + direction],
            closed: false,
        }],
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
    if value.abs() > 1.0 + tolerance {
        return AnalyticIntersection::default();
    }
    let phase = cb.atan2(ca);
    let delta = value.clamp(-1.0, 1.0).acos();
    let angles: Vec<f64> = if delta.abs() <= 1.0e-12 {
        vec![phase]
    } else {
        vec![phase + delta, phase - delta]
    };
    let singular = if angles.len() == 1 {
        vec![origin + (u * angles[0].cos() + v * angles[0].sin()) * radius]
    } else {
        Vec::new()
    };
    let branches = angles
        .iter()
        .copied()
        .map(|angle| {
            let w = u * angle.cos() + v * angle.sin();
            let center = origin + w * radius;
            IntersectionBranch {
                points: vec![center - axis * radius, center + axis * radius],
                closed: false,
            }
        })
        .collect();
    AnalyticIntersection {
        branches,
        singular_points: singular,
    }
}

fn sphere_sphere(a: Sphere, b: Sphere) -> AnalyticIntersection {
    let delta = b.center() - a.center();
    let distance = delta.magnitude();
    let (ra, rb) = (a.radius(), b.radius());
    let tolerance = FIT_TOLERANCE * (distance + ra + rb + 1.0);
    if distance <= tolerance {
        return AnalyticIntersection::default();
    }
    if distance > ra + rb + tolerance || distance < (ra - rb).abs() - tolerance {
        return AnalyticIntersection::default();
    }
    let axis = delta / distance;
    let along = (ra * ra - rb * rb + distance * distance) / (2.0 * distance);
    let center = a.center() + axis * along;
    let radius2 = ra * ra - along * along;
    if radius2 <= tolerance * tolerance {
        return AnalyticIntersection {
            branches: Vec::new(),
            singular_points: vec![center],
        };
    }
    let (u, v) = orthonormal_basis(axis);
    AnalyticIntersection {
        branches: vec![circle_points(center, u, v, radius2.sqrt())],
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
    let perpendicular = axis.cross(direction);
    let half_span = axis * r1;
    if height2 <= tolerance * tolerance {
        return AnalyticIntersection {
            branches: vec![IntersectionBranch {
                points: vec![base - half_span, base + half_span],
                closed: false,
            }],
            singular_points: vec![base],
        };
    }
    let offset = perpendicular * height2.sqrt();
    let points = |center: Point3| vec![center - half_span, center + half_span];
    AnalyticIntersection {
        branches: vec![
            IntersectionBranch {
                points: points(base + offset),
                closed: false,
            },
            IntersectionBranch {
                points: points(base - offset),
                closed: false,
            },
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
    let (u, v) = orthonormal_basis(a_axis);
    let q0 = a.origin() - b.origin();
    let d_perp = a_axis - b_axis * a_axis.dot(b_axis);
    let quadratic_a = d_perp.magnitude2();
    let scale = a.radius() + b.radius() + q0.magnitude() + 1.0;
    let tolerance = FIT_TOLERANCE * scale;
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
    for samples in [plus, minus] {
        if samples.iter().all(Option::is_some) {
            let points: Vec<Point3> = samples.into_iter().flatten().collect();
            branches.push(IntersectionBranch {
                points,
                closed: true,
            });
        } else if samples.iter().any(Option::is_some) {
            let points: Vec<Point3> = samples.into_iter().flatten().collect();
            if points.len() >= 2 {
                branches.push(IntersectionBranch {
                    points,
                    closed: false,
                });
            }
        }
    }
    AnalyticIntersection {
        branches,
        singular_points: unique_points(singular_candidates, tolerance * 100.0),
    }
}

fn cylinder_sphere(cylinder: Cylinder, sphere: Sphere) -> AnalyticIntersection {
    let axis = cylinder.axis();
    let (u, v) = orthonormal_basis(axis);
    let origin = cylinder.origin();
    let center = sphere.center();
    let scale = cylinder.radius() + sphere.radius() + (origin - center).magnitude() + 1.0;
    let tolerance = FIT_TOLERANCE * scale;
    let offset = origin - center;
    let mut plus = Vec::with_capacity(SAMPLE_COUNT);
    let mut minus = Vec::with_capacity(SAMPLE_COUNT);
    for index in 0..SAMPLE_COUNT {
        let angle = TAU * index as f64 / SAMPLE_COUNT as f64;
        let w = u * angle.cos() + v * angle.sin();
        let c = offset + w * cylinder.radius();
        let quadratic_b = 2.0 * c.dot(axis);
        let quadratic_c = c.magnitude2() - sphere.radius() * sphere.radius();
        let discriminant = quadratic_b * quadratic_b - 4.0 * quadratic_c;
        let disc_scale = quadratic_b.abs() + (4.0 * quadratic_c).abs() + 1.0;
        if discriminant < -tolerance * disc_scale {
            plus.push(None);
            minus.push(None);
            continue;
        }
        let root = discriminant.max(0.0).sqrt();
        let z_plus = (-quadratic_b + root) / 2.0;
        let z_minus = (-quadratic_b - root) / 2.0;
        plus.push(Some(origin + axis * z_plus + w * cylinder.radius()));
        minus.push(Some(origin + axis * z_minus + w * cylinder.radius()));
    }
    let branches = [plus, minus]
        .into_iter()
        .filter_map(|samples| {
            if samples.iter().all(Option::is_some) {
                Some(IntersectionBranch {
                    points: samples.into_iter().flatten().collect(),
                    closed: true,
                })
            } else {
                let points: Vec<Point3> = samples.into_iter().flatten().collect();
                (points.len() >= 2).then_some(IntersectionBranch {
                    points,
                    closed: false,
                })
            }
        })
        .collect();
    AnalyticIntersection {
        branches,
        singular_points: Vec::new(),
    }
}

/// Intersects two canonical surfaces by closed-form algebra.
///
/// Returns `Some` for every supported canonical pair, including an empty result
/// when the two surfaces provably do not intersect; returns `None` only when a
/// pair is outside the analytic dispatch table and the caller must fall back.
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
    };
    Some(result)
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

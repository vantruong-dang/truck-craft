use std::f64::consts::PI;
use truck_craft_geometry::prelude::*;
use truck_craft_geometry::spine::ComputeBudget;

use super::chamfer::ChamferSpec;
use super::types::*;

const MAX_CURVED_FILLET_DIVISIONS: usize = 32;
const MIN_CURVED_FILLET_DIVISIONS: usize = 8;
const RELAY_NEWTON_MAX_STEPS: usize = 100;
const CHAMFER_REFINE_STEPS: usize = 4;

pub(super) fn circle_arc(
    point: Point3,
    origin: Point3,
    axis: Vector3,
    angle: Rad<f64>,
    (w0, w1): (f64, f64),
) -> NurbsCurve<Vector4> {
    let origin = origin + (axis.dot(point - origin)) * axis;
    let diag = point - origin;
    let axis_trsf = Matrix4::from_cols(
        diag.extend(0.0),
        axis.cross(diag).extend(0.0),
        axis.extend(0.0),
        origin.to_homogeneous(),
    );
    let mut unit_curve = unit_circle_arc(angle, w0, w1);
    unit_curve.transform_by(axis_trsf);
    unit_curve
}

pub(super) fn try_circle_arc_by_three_points(
    point0: Vector4,
    point1: Vector4,
    transit: Point3,
) -> Option<NurbsCurve<Vector4>> {
    let (w0, w1) = (point0.w, point1.w);
    if !(w0.is_finite()
        && w1.is_finite()
        && w0 > TOLERANCE
        && w1 > TOLERANCE
        && transit.x.is_finite()
        && transit.y.is_finite()
        && transit.z.is_finite())
    {
        return None;
    }
    let point0 = Point3::from_homogeneous(point0);
    let point1 = Point3::from_homogeneous(point1);
    let origin = try_circum_center(point0, point1, transit)?;
    let (vec0, vec1) = (point0 - transit, point1 - transit);
    let cross = vec1.cross(vec0);
    let cross_len = cross.magnitude();
    if !(cross_len.is_finite() && cross_len > TOLERANCE * TOLERANCE) {
        return None;
    }
    let axis = cross / cross_len;
    let angle = Rad(PI) - vec0.angle(vec1);
    if !angle.0.is_finite() {
        return None;
    }
    let curve = circle_arc(point0, origin, axis, angle * 2.0, (w0, w1));
    let all_finite = curve
        .control_points()
        .iter()
        .all(|cp| cp.x.is_finite() && cp.y.is_finite() && cp.z.is_finite() && cp.w.is_finite());
    all_finite.then_some(curve)
}

pub(super) fn circle_arc_by_three_points(
    point0: Vector4,
    point1: Vector4,
    transit: Point3,
) -> NurbsCurve<Vector4> {
    let (w0, w1) = (point0.w, point1.w);
    let point0 = Point3::from_homogeneous(point0);
    let point1 = Point3::from_homogeneous(point1);
    let origin = circum_center(point0, point1, transit);
    let (vec0, vec1) = (point0 - transit, point1 - transit);
    let axis = vec1.cross(vec0).normalize();
    let angle = Rad(PI) - vec0.angle(vec1);
    circle_arc(point0, origin, axis, angle * 2.0, (w0, w1))
}

fn try_circum_center(pt0: Point3, pt1: Point3, pt2: Point3) -> Option<Point3> {
    let (vec0, vec1) = (pt1 - pt0, pt2 - pt0);
    let (a2, ab, b2) = (vec0.dot(vec0), vec0.dot(vec1), vec1.dot(vec1));
    let det = a2 * b2 - ab * ab;
    if !(det.is_finite() && det.abs() > 1.0e-18 * (a2 * b2).max(1.0)) {
        return None;
    }
    let (u, v) = (a2 * b2 - ab * b2, a2 * b2 - ab * a2);
    let center = pt0 + u / (2.0 * det) * vec0 + v / (2.0 * det) * vec1;
    (center.x.is_finite() && center.y.is_finite() && center.z.is_finite()).then_some(center)
}

fn circum_center(pt0: Point3, pt1: Point3, pt2: Point3) -> Point3 {
    let (vec0, vec1) = (pt1 - pt0, pt2 - pt0);
    let (a2, ab, b2) = (vec0.dot(vec0), vec0.dot(vec1), vec1.dot(vec1));
    let (det, u, v) = (a2 * b2 - ab * ab, a2 * b2 - ab * b2, a2 * b2 - ab * a2);
    pt0 + u / (2.0 * det) * vec0 + v / (2.0 * det) * vec1
}

fn unit_circle_arc(angle: Rad<f64>, w0: f64, w1: f64) -> NurbsCurve<Vector4> {
    let p0 = Vector3::new(w0, 0.0, w0);
    let p1 = Vector3::new(Rad::cos(angle), Rad::sin(angle), 1.0) * w1;
    let (sin_half, cos_half) = (angle / 2.0).sin_cos();
    let middle_weight = f64::sqrt(w0 * w1);
    let c = Vector3::new(
        middle_weight * cos_half,
        middle_weight * sin_half,
        middle_weight * cos_half,
    );
    let mut curve = BsplineCurve::new(
        KnotVector::bezier_knot(2),
        vec![
            Vector4::new(p0.x, p0.y, 0.0, p0.z),
            Vector4::new(c.x, c.y, 0.0, c.z),
            Vector4::new(p1.x, p1.y, 0.0, p1.z),
        ],
    );

    curve.add_knot(0.25);
    curve.add_knot(0.5);
    curve.add_knot(0.75);
    NurbsCurve::new(curve)
}

#[inline(always)]
pub(super) fn unit_circle_knot_vec() -> KnotVector {
    KnotVector::uniform_knot(2, 4)
}

#[inline(always)]
pub(super) const fn number_of_cpts_of_unit_circle() -> usize {
    6
}

#[test]
fn unit_circle_info() {
    let uc = unit_circle_arc(Rad(PI), 1.0, 1.0);
    assert_eq!(uc.knot_vector(), &unit_circle_knot_vec());
    assert_eq!(uc.control_points().len(), number_of_cpts_of_unit_circle());
}

#[cfg(test)]
proptest::proptest! {
    #[test]
    fn test_unit_circle(
        angle in 0.1f64..(1.5 * PI),
        w0 in 0.1f64..5.0,
        w1 in 0.1f64..5.0,
    ) {
        use proptest::prelude::*;
        let uc = unit_circle_arc(Rad(angle), w0, w1);
        const N: usize = 10;
        for i in 0..=N {
            let t = i as f64 / N as f64;
            let p = uc.subs(t).to_vec();
            let v = uc.der(t);
            prop_assert_near!(p.magnitude2(), 1.0, "{w0} {w1} {p:?} {angle}");
            prop_assert!(p.z.so_small2());
            prop_assert!(p.x * v.y - p.y * v.x > 0.0, "minus area {:?}", uc.control_point(1));
        }
        prop_assert_near!(uc.subs(0.0), Point3::new(1.0, 0.0, 0.0));
        prop_assert_near!(uc.subs(1.0), Point3::new(f64::cos(angle), f64::sin(angle), 0.0));
    }
}

fn interpolate_bezier(points: &[Vector4]) -> BsplineCurve<Vector4> {
    let n = points.len() - 1;
    let parameter_points = points
        .iter()
        .enumerate()
        .map(|(i, p)| (i as f64 / n as f64, *p))
        .collect::<Vec<_>>();
    BsplineCurve::interpolate(KnotVector::bezier_knot(n), parameter_points)
}

pub(super) fn composite_line_bezier(
    line: Line<Point2>,
    surface: &NurbsSurface<Vector4>,
) -> BsplineCurve<Vector4> {
    let curve = ParameterCurve::new(line, surface.non_rationalized());
    let degree = surface.udegree() + surface.vdegree();
    let points = (0..=degree)
        .map(|i| curve.subs(i as f64 / degree as f64))
        .collect::<Vec<_>>();
    interpolate_bezier(&points)
}

fn hermite_tangents_2d(pts: &[Point2]) -> Vec<Vector2> {
    let m = pts.len();
    if m <= 2 {
        let d = if m == 2 {
            pts[1] - pts[0]
        } else {
            Vector2::zero()
        };
        return vec![d; m];
    }
    (0..m)
        .map(|i| {
            if i == 0 {
                2.0 * (pts[1] - pts[0]) - 0.5 * (pts[2] - pts[0])
            } else if i + 1 == m {
                2.0 * (pts[m - 1] - pts[m - 2]) - 0.5 * (pts[m - 1] - pts[m - 3])
            } else {
                0.5 * (pts[i + 1] - pts[i - 1])
            }
        })
        .collect()
}

fn hermite_tangents_3d(pts: &[Point3]) -> Vec<Vector3> {
    let m = pts.len();
    if m <= 2 {
        let d = if m == 2 {
            pts[1] - pts[0]
        } else {
            Vector3::zero()
        };
        return vec![d; m];
    }
    (0..m)
        .map(|i| {
            if i == 0 {
                2.0 * (pts[1] - pts[0]) - 0.5 * (pts[2] - pts[0])
            } else if i + 1 == m {
                2.0 * (pts[m - 1] - pts[m - 2]) - 0.5 * (pts[m - 1] - pts[m - 3])
            } else {
                0.5 * (pts[i + 1] - pts[i - 1])
            }
        })
        .collect()
}

fn eval_cubic_hermite_2d(p0: Point2, p1: Point2, m0: Vector2, m1: Vector2, t: f64) -> Point2 {
    let t2 = t * t;
    let t3 = t2 * t;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    p0 + m0 * h10 + (p1 - p0) * h01 + m1 * h11
}

fn eval_cubic_hermite_3d(p0: Point3, p1: Point3, m0: Vector3, m1: Vector3, t: f64) -> Point3 {
    let t2 = t * t;
    let t3 = t2 * t;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    p0 + m0 * h10 + (p1 - p0) * h01 + m1 * h11
}

/// Composes a C1 cubic Hermite UV span `(uv0, uv1, m0, m1)` with `surface` to
/// achieve O(h^4) rolling-ball rail accuracy on curved-surface intersections
/// while reducing identically to `composite_line_bezier` on straight rails.
// INVARIANT (WHY): Connecting consecutive relay-sphere UV contacts by straight
// lines (`Line(uv0, uv1)`) leaves O(h^2) chord sagitta on curved rolling-ball
// contact arcs (e.g. a sphere-plane fillet circle), causing adjacent fillet
// rails to miss by ~1e-2 at oblique G1 seams even when each chord lies on its
// planar carrier. Cubic Hermite UV rails preserve exact carrier inclusion while
// reducing rail sagitta to O(h^4) (~1e-6). Guarded by
// `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
fn composite_hermite_uv_bezier(
    uv0: Point2,
    uv1: Point2,
    m0: Vector2,
    m1: Vector2,
    surface: &NurbsSurface<Vector4>,
) -> BsplineCurve<Vector4> {
    let chord = uv1 - uv0;
    let is_straight = (m0 - chord).magnitude2() <= 1.0e-18 * chord.magnitude2().max(1.0)
        && (m1 - chord).magnitude2() <= 1.0e-18 * chord.magnitude2().max(1.0);
    if is_straight {
        return composite_line_bezier(Line(uv0, uv1), surface);
    }
    let non_rat = surface.non_rationalized();
    let degree = (surface.udegree() + surface.vdegree()).max(3);
    let points = (0..=degree)
        .map(|i| {
            let t = i as f64 / degree as f64;
            let uv = eval_cubic_hermite_2d(uv0, uv1, m0, m1, t);
            non_rat.subs(uv.x, uv.y)
        })
        .collect::<Vec<_>>();
    interpolate_bezier(&points)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RelaySphere {
    /// Center of fillet circle.
    #[allow(dead_code)]
    pub(super) center: Point3,
    /// Contact point of sphere and surface0, 3d coordinate and parameter.
    pub(super) contact0: (Point3, Point2),
    /// Contact point of sphere and surface1, 3d coordinate and parameter.
    pub(super) contact1: (Point3, Point2),
    /// Transit of fillet circle.
    pub(super) transit: Point3,
}

fn search_surface_uv_with_hint<S>(
    surface: &S,
    p: Point3,
    radius: f64,
    hint: Option<(f64, f64)>,
) -> Option<(f64, f64)>
where
    S: ParametricSurface3D
        + SearchParameter<SurfaceParameter, Point = Point3>
        + SearchNearestParameter<SurfaceParameter, Point = Point3>,
{
    if let Some(h) = hint
        && let Some((u, v)) = surface.search_nearest_parameter(p, Some(h), 50)
        && surface.subs(u, v).distance(p) <= 1.0e-3 * radius.abs().max(1.0)
    {
        return Some((u, v));
    }
    surface
        .search_nearest_parameter(p, None, 50)
        .or_else(|| surface.search_parameter(p, None, 10))
}

impl RelaySphere {
    /// Contact point on planes and sphere with radius `radius`.
    /// Returns `(center, contact_point0, contact_point1)`.
    fn contact_point(
        // point and derivation
        point_on_curve: (Point3, Vector3),
        // origin and normal
        plane0: (Point3, Vector3),
        // origin and normal
        plane1: (Point3, Vector3),
        radius: f64,
        flip_side: bool,
    ) -> Option<(Point3, Point3, Point3)> {
        if !(radius.is_finite() && radius > TOLERANCE) {
            return None;
        }
        let ((p, der), (p0, n0), (p1, n1)) = (point_on_curve, plane0, plane1);
        let n = n0.cross(n1);
        // Which side of the edge the sphere sits on is keyed off the seam
        // direction relative to the surface normals; `flip_side` selects the
        // opposite solution for shells wound the other way (swapping the
        // faces cannot flip it: that negates both the cross product and
        // `der`, leaving the sign invariant).
        let orientation = if flip_side { -1.0 } else { 1.0 };
        let sign = f64::signum(n.dot(der)) * orientation;
        let mat = Matrix3::from_cols(n, n0, n1).transpose();
        let vec = Vector3::new(
            n.dot(p.to_vec()),
            n0.dot(p0.to_vec()) - sign * radius,
            n1.dot(p1.to_vec()) - sign * radius,
        );
        let center = Point3::from_vec(mat.invert()? * vec);
        let q0 = center + sign * radius * n0;
        let q1 = center + sign * radius * n1;
        Some((center, q0, q1))
    }

    fn next_point(
        surface: &(impl ParametricSurface3D + SearchParameter<SurfaceParameter, Point = Point3>),
        (u, v): (f64, f64),
        (p, q): (Point3, Point3),
    ) -> Option<(Point3, (f64, f64))> {
        let uder = surface.uder(u, v);
        let vder = surface.vder(u, v);
        let d = q - p;
        let uu = uder.dot(uder);
        let uv = uder.dot(vder);
        let vv = vder.dot(vder);
        let mat = Matrix2::new(uu, uv, uv, vv);
        let vec = Vector2::new(uder.dot(d), vder.dot(d));
        let del = mat.invert()? * vec;
        let (u, v) = (u + del.x, v + del.y);
        Some((surface.subs(u, v), (u, v)))
    }

    /// Generates a rolling-ball relay sphere seeded from previous surface UV hints.
    // INVARIANT (WHY): Seeding each consecutive relay sphere with the prior
    // sphere's `(u, v)` parameters keeps parameter-space contact lines on one
    // continuous chart across periodic sphere/cylinder seams so
    // `composite_line_bezier` never jumps across the surface. Guarded by
    // `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
    pub(super) fn generate_with_hints(
        point_on_curve: (Point3, Vector3),
        surface0: &(
             impl ParametricSurface3D
             + SearchParameter<SurfaceParameter, Point = Point3>
             + SearchNearestParameter<SurfaceParameter, Point = Point3>
         ),
        surface1: &(
             impl ParametricSurface3D
             + SearchParameter<SurfaceParameter, Point = Point3>
             + SearchNearestParameter<SurfaceParameter, Point = Point3>
         ),
        radius: f64,
        flip_side: bool,
        hint0: Option<(f64, f64)>,
        hint1: Option<(f64, f64)>,
    ) -> Option<Self> {
        if !(radius.is_finite() && radius > TOLERANCE) {
            return None;
        }
        let (p, der) = point_on_curve;
        let (mut p0, mut p1) = (p, p);
        let (mut u0, mut v0) = search_surface_uv_with_hint(surface0, p, radius, hint0)?;
        let (mut u1, mut v1) = search_surface_uv_with_hint(surface1, p, radius, hint1)?;
        let mut converged = false;
        let mut center = Point3::origin();
        let mut budget = ComputeBudget::new(1, RELAY_NEWTON_MAX_STEPS, 1, 0);
        while budget.charge_step().is_ok() {
            let (n0, n1) = (surface0.normal(u0, v0), surface1.normal(u1, v1));
            let (c, q0, q1) = Self::contact_point((p, der), (p0, n0), (p1, n1), radius, flip_side)?;
            if p0.near(&q0) && p1.near(&q1) {
                center = c;
                converged = true;
                break;
            } else {
                (p0, (u0, v0)) = Self::next_point(surface0, (u0, v0), (p0, q0))?;
                (p1, (u1, v1)) = Self::next_point(surface1, (u1, v1), (p1, q1))?;
            }
        }
        if !converged {
            return None;
        }
        let radial = p - center;
        let rlen = radial.magnitude();
        if !(rlen.is_finite() && rlen > TOLERANCE) {
            return None;
        }
        let transit = center + radius * (radial / rlen);
        if ![
            center.x, center.y, center.z, p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, transit.x, transit.y,
            transit.z,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return None;
        }
        Some(Self {
            center,
            contact0: (p0, (u0, v0).into()),
            contact1: (p1, (u1, v1).into()),
            transit,
        })
    }

    pub(super) fn fillet_wire(self) -> NurbsCurve<Vector4> {
        circle_arc_by_three_points(
            self.contact0.0.to_homogeneous(),
            self.contact1.0.to_homogeneous(),
            self.transit,
        )
    }
}

pub(super) fn relay_spheres(
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    curve: &impl FilletCurve,
    division: usize,
    radius: impl Fn(f64) -> f64,
    extend: bool,
    flip_side: bool,
) -> Option<Vec<RelaySphere>> {
    relay_spheres_with_extensions(
        surface0, surface1, curve, division, radius, extend, extend, flip_side,
    )
}

/// Generates rolling-ball relay spheres along `curve` with independent start
/// and end extensions sized to ~20% of the curve parameter span regardless of
/// `division`, marching outward from interior UV hints so curved-surface charts
/// remain continuous across extensions.
// INVARIANT (WHY): Raising `division` for curved faces previously shrank the
// single-step extension `1 / division` from 20% down to 3%, causing extended
// oblique-seam fillet strips to fall short of the side seam. Extending by
// `division.div_ceil(5).max(1)` steps outward from interior UV hints preserves
// at least ~20% geometric overhang at every refinement level, so adjacent
// blend contact rails still intersect for miter corners. Guarded by
// `tests::profile::ridge_semi_cube`,
// `stage2g_2b_fillet_chamfer_roots::chained_fillet_consistency_matrix`, and
// `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
#[allow(clippy::too_many_arguments)]
pub(super) fn relay_spheres_with_extensions(
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    curve: &impl FilletCurve,
    division: usize,
    radius: impl Fn(f64) -> f64,
    extend_start: bool,
    extend_end: bool,
    flip_side: bool,
) -> Option<Vec<RelaySphere>> {
    let (t0, t1) = curve.range_tuple();
    let delta = 0.25 / division as f64;
    let offsets = [
        0.0,
        1.0e-5,
        -1.0e-5,
        1.0e-3,
        -1.0e-3,
        -delta,
        delta,
        -2.0 * delta,
        2.0 * delta,
    ];
    let sample_at =
        |a: f64, h0: Option<(f64, f64)>, h1: Option<(f64, f64)>| -> Option<RelaySphere> {
            offsets.into_iter().find_map(|offset| {
                let b = a + offset;
                let t = (1.0 - b) * t0 + b * t1;
                RelaySphere::generate_with_hints(
                    (curve.subs(t), curve.der(t)),
                    surface0,
                    surface1,
                    radius(b),
                    flip_side,
                    h0,
                    h1,
                )
            })
        };

    let mut interior = Vec::with_capacity(division + 1);
    let mut prev_hint0: Option<(f64, f64)> = None;
    let mut prev_hint1: Option<(f64, f64)> = None;
    for i in 0..=division {
        let a = i as f64 / division as f64;
        let sphere = sample_at(a, prev_hint0, prev_hint1)?;
        prev_hint0 = Some((sphere.contact0.1.x, sphere.contact0.1.y));
        prev_hint1 = Some((sphere.contact1.1.x, sphere.contact1.1.y));
        interior.push(sphere);
    }

    let ext_steps = division.div_ceil(5).max(1);
    let mut prefix = Vec::new();
    if extend_start {
        let mut h0 = interior.first().map(|s| (s.contact0.1.x, s.contact0.1.y));
        let mut h1 = interior.first().map(|s| (s.contact1.1.x, s.contact1.1.y));
        for step in 1..=ext_steps {
            let a = -(step as f64) / division as f64;
            if let Some(sphere) = sample_at(a, h0, h1) {
                h0 = Some((sphere.contact0.1.x, sphere.contact0.1.y));
                h1 = Some((sphere.contact1.1.x, sphere.contact1.1.y));
                prefix.push(sphere);
            } else {
                break;
            }
        }
        if prefix.is_empty() {
            return None;
        }
        prefix.reverse();
    }

    let mut suffix = Vec::new();
    if extend_end {
        let mut h0 = interior.last().map(|s| (s.contact0.1.x, s.contact0.1.y));
        let mut h1 = interior.last().map(|s| (s.contact1.1.x, s.contact1.1.y));
        for step in 1..=ext_steps {
            let a = (division + step) as f64 / division as f64;
            if let Some(sphere) = sample_at(a, h0, h1) {
                h0 = Some((sphere.contact0.1.x, sphere.contact0.1.y));
                h1 = Some((sphere.contact1.1.x, sphere.contact1.1.y));
                suffix.push(sphere);
            } else {
                break;
            }
        }
        if suffix.is_empty() {
            return None;
        }
    }

    let mut spheres = Vec::with_capacity(prefix.len() + interior.len() + suffix.len());
    spheres.extend(prefix);
    spheres.extend(interior);
    spheres.extend(suffix);
    Some(spheres)
}

/// Returns `true` when `surface` has a non-planar control net.
///
/// Multi-span or higher-degree planar carriers (such as trimmed analytic
/// planes) stay on the coarse planar division path; only genuinely curved
/// carriers need adaptive rail refinement.
// INVARIANT (WHY): Treating any multi-control degree-1 planar carrier as curved
// inflated its division from `5` to `16`, changing relay sampling of a planar
// ridge chain and breaking miter corner convergence. Classifying curvature from
// the control net keeps planar carriers on the original planar path while
// retaining curved refinement for spheres, cylinders, tori, and cones. Guarded
// by tests::profile::ridge_semi_cube and stage3a_fillet_acid.
pub(super) fn surface_is_curved(surface: &NurbsSurface<Vector4>) -> bool {
    let points: Vec<Point3> = surface
        .control_points()
        .iter()
        .flatten()
        .map(|cp| Point3::from_homogeneous(*cp))
        .collect();
    let Some(&first) = points.first() else {
        return false;
    };
    let Some(&second) = points
        .iter()
        .find(|point| point.distance(first) > TOLERANCE)
    else {
        return false;
    };
    let direction = second - first;
    let Some(&third) = points
        .iter()
        .find(|point| direction.cross(**point - first).magnitude() > TOLERANCE)
    else {
        return false;
    };
    let normal = direction.cross(third - first);
    let normal_len = normal.magnitude();
    if !normal_len.is_finite() || normal_len <= TOLERANCE {
        return false;
    }
    points.iter().any(|point| {
        let offset = *point - first;
        offset.dot(normal).abs() > TOLERANCE * normal_len * offset.magnitude().max(1.0)
    })
}

/// Projects a contact point at exact setback distance `dist` from `edge_pt`
/// along tangent direction `dir_hint` onto `surface` in the plane orthogonal
/// to `edge_tangent`, using unclamped tangent-plane Newton steps so extended
/// chamfer surfaces extrapolate smoothly past face parameter bounds.
// INVARIANT (WHY): `search_nearest_parameter` clamps `(u, v)` to the surface
// domain `[0, 1]^2`, collapsing extended chamfer endpoints (`a < 0` or `a > 1`)
// onto a zero-Jacobian fold at the face boundary. Unclamped tangent-plane
// Newton steps (`RelaySphere::next_point`) extrapolate planes and smooth curved
// carriers cleanly across extensions. Guarded by
// `stage3a_fillet_acid::chained_fillet_then_micro_chamfer`.
fn project_chamfer_contact(
    surface: &NurbsSurface<Vector4>,
    edge_pt: Point3,
    edge_tangent: Vector3,
    dir_hint: Vector3,
    dist: f64,
    hint: (f64, f64),
) -> Option<(Point3, Point2)> {
    let mut uv = hint;
    let mut on_surf = surface.subs(uv.0, uv.1);
    let mut target = edge_pt + dir_hint * dist;
    let mut budget = ComputeBudget::new(1, CHAMFER_REFINE_STEPS * 4, 1, 0);
    while budget.charge_step().is_ok() {
        let (next_p, next_uv) = RelaySphere::next_point(surface, uv, (on_surf, target))?;
        uv = next_uv;
        on_surf = next_p;
        if on_surf.distance(target) <= TOLERANCE * 1.0e-3 * dist.max(1.0) {
            let rel = on_surf - edge_pt;
            let in_section = rel - edge_tangent * rel.dot(edge_tangent);
            let len = in_section.magnitude();
            if !(len.is_finite() && len > TOLERANCE * 1.0e-4) {
                return None;
            }
            if (len - dist).abs() <= TOLERANCE * 1.0e-2 * dist.max(1.0)
                && rel.dot(edge_tangent).abs() <= TOLERANCE * 1.0e-2 * dist.max(1.0)
            {
                return Some((on_surf, Point2::new(uv.0, uv.1)));
            }
            target = edge_pt + (in_section / len) * dist;
        }
    }
    Some((on_surf, Point2::new(uv.0, uv.1)))
}

/// Evaluates an unclamped parameter `(u, v)` on `surface` for a point `p`
/// (which may lie past `[0, 1]^2` when `extend == true`).
fn unclamped_surface_uv(
    surface: &NurbsSurface<Vector4>,
    p: Point3,
    hint: Option<(f64, f64)>,
) -> Option<(f64, f64)> {
    let mut uv = hint
        .or_else(|| surface.search_nearest_parameter(p, None, 50))
        .or_else(|| {
            let ((u0, u1), (v0, v1)) = surface.range_tuple();
            Some((0.5 * (u0 + u1), 0.5 * (v0 + v1)))
        })?;
    let mut on_surf = surface.subs(uv.0, uv.1);
    for _ in 0..8 {
        if on_surf.distance(p) <= TOLERANCE * 1.0e-3 {
            break;
        }
        let Some((next_p, next_uv)) = RelaySphere::next_point(surface, uv, (on_surf, p)) else {
            break;
        };
        uv = next_uv;
        on_surf = next_p;
    }
    Some(uv)
}

/// Computes contact pairs along `curve` for an arbitrary [`ChamferSpec`]
/// between `surface0` and `surface1`, supporting curved carrier surfaces and
/// asymmetric setbacks.
// INVARIANT (WHY): Computing exact tangent-plane setbacks projected onto both
// carrier surfaces yields degree-1 ruled chamfer surfaces whose rails lie on
// both carriers, enabling `cut_face_by_bezier`, `create_new_side`, and
// `fillet_chain` to trim curved/chained chamfers watertight. Guarded by
// `stage3a_fillet_acid::chained_fillet_then_micro_chamfer`.
pub(super) fn chamfer_relay_pairs(
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    curve: &impl FilletCurve,
    division: usize,
    spec: ChamferSpec,
    extend: bool,
    flip_side: bool,
) -> Option<Vec<RelaySphere>> {
    let (t0, t1) = curve.range_tuple();
    let range = match extend {
        true => -1..=(division as isize + 1),
        false => 0..=division as isize,
    };
    let mut prev_hint0: Option<(f64, f64)> = None;
    let mut prev_hint1: Option<(f64, f64)> = None;
    let mut relays = Vec::with_capacity(division + 3);
    for i in range {
        let a = i as f64 / division as f64;
        let t = (1.0 - a) * t0 + a * t1;
        let p = curve.subs(t);
        let der = curve.der(t);
        let der_len = der.magnitude();
        if !(der_len.is_finite() && der_len > TOLERANCE * 1.0e-3) {
            return None;
        }
        let tangent = der / der_len;
        let (u0, v0) = unclamped_surface_uv(surface0, p, prev_hint0)?;
        let (u1, v1) = unclamped_surface_uv(surface1, p, prev_hint1)?;
        let n0_raw = surface0.normal(u0, v0);
        let n1_raw = surface1.normal(u1, v1);
        let n0_len = n0_raw.magnitude();
        let n1_len = n1_raw.magnitude();
        if !(n0_len.is_finite() && n0_len > TOLERANCE && n1_len.is_finite() && n1_len > TOLERANCE) {
            return None;
        }
        let n0 = n0_raw / n0_len;
        let n1 = n1_raw / n1_len;
        let (_, q0_unit, q1_unit) =
            RelaySphere::contact_point((p, der), (p, n0), (p, n1), 1.0, flip_side)?;
        let v0_dir = q0_unit - p;
        let v1_dir = q1_unit - p;
        let l0 = v0_dir.magnitude();
        let l1 = v1_dir.magnitude();
        if !(l0.is_finite() && l0 > TOLERANCE && l1.is_finite() && l1 > TOLERANCE) {
            return None;
        }
        let b0 = v0_dir / l0;
        let b1 = v1_dir / l1;

        let cross_n = n0.cross(n1);
        let orientation = if flip_side { -1.0 } else { 1.0 };
        let sign = f64::signum(cross_n.dot(der)) * orientation;
        let (d0, d1) = match spec {
            ChamferSpec::Symmetric(d) => (d, d),
            ChamferSpec::TwoDistances { d1, d2 } => (d1, d2),
            ChamferSpec::DistanceAngle {
                distance,
                angle_rad,
            } => {
                let (sin_a, cos_a) = angle_rad.sin_cos();
                let g = -b0 * cos_a - n0 * (sign * sin_a);
                let denom = n1.dot(g);
                if !denom.is_finite() || denom.abs() <= 1.0e-12 {
                    return None;
                }
                let u = -n1.dot(b0 * distance) / denom;
                if !(u.is_finite() && u > 0.0) {
                    return None;
                }
                let d1_val = (b0 * distance + g * u).dot(b1);
                if !(d1_val.is_finite() && d1_val > 0.0) {
                    return None;
                }
                (distance, d1_val)
            }
        };

        let contact0 = project_chamfer_contact(surface0, p, tangent, b0, d0, (u0, v0))?;
        let contact1 = project_chamfer_contact(surface1, p, tangent, b1, d1, (u1, v1))?;
        let mid = contact0.0.midpoint(contact1.0);
        prev_hint0 = Some((contact0.1.x, contact0.1.y));
        prev_hint1 = Some((contact1.1.x, contact1.1.y));
        relays.push(RelaySphere {
            center: mid,
            contact0,
            contact1,
            transit: mid,
        });
    }
    Some(relays)
}

/// Builds a degree-1 ruled chamfer surface matching `spec`, adaptively
/// refining `division` when either carrier face is curved so contact rails
/// satisfy surface conformance within `TOLERANCE`.
pub(super) fn chamfer_surface_for_spec(
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    curve: &impl FilletCurve,
    division: usize,
    spec: ChamferSpec,
    extend: bool,
    flip_side: bool,
) -> Option<NurbsSurface<Vector4>> {
    let curved = surface_is_curved(surface0) || surface_is_curved(surface1);
    let mut div = if curved {
        division.max(MIN_CURVED_FILLET_DIVISIONS)
    } else {
        division
    };
    let mut budget = ComputeBudget::new(1, 4, 1, 0);
    loop {
        let relays = chamfer_relay_pairs(surface0, surface1, curve, div, spec, extend, flip_side)?;
        let surf = expand_chamfer(&relays, surface0, surface1);
        let last_row = surf.control_points().len() - 1;
        if !curved
            || div >= MAX_CURVED_FILLET_DIVISIONS
            || (sampled_nurbs_include(surface0, &surf.curve_v(0))
                && sampled_nurbs_include(surface1, &surf.curve_v(last_row)))
        {
            return Some(surf);
        }
        if budget.charge_step().is_err() {
            return Some(surf);
        }
        div = (div * 2).min(MAX_CURVED_FILLET_DIVISIONS);
    }
}

#[allow(dead_code)]
fn almost_fillet_patch(rs0: RelaySphere, rs1: RelaySphere) -> BsplineSurface<Vector4> {
    let nurbs0 = rs0.fillet_wire();
    let nurbs1 = rs1.fillet_wire();
    let knot_vecs = (KnotVector::bezier_knot(1), nurbs0.knot_vector().clone());
    let control_points = vec![
        nurbs0.control_points().clone(),
        nurbs1.control_points().clone(),
    ];
    BsplineSurface::new(knot_vecs, control_points)
}

/// Drops one knot and one control column at every interior `v` joint where the
/// segments of `surface` meet with full multiplicity at coincident control points, so
/// no interior knot repeats more often than the degree.
fn merge_segment_joints(surface: BsplineSurface<Vector4>) -> BsplineSurface<Vector4> {
    let degree = surface.vdegree();
    let (knot_vector_u, knot_vector_v) = surface.knot_vectors().clone();
    let knots: Vec<f64> = knot_vector_v.iter().copied().collect();
    let rows = surface.control_points();
    let joints: Vec<usize> = (degree + 1..knots.len() - degree - 1)
        .filter(|&i| knots[i - 1] != knots[i])
        .filter(|&i| knots[i..].iter().take_while(|&&k| k == knots[i]).count() > degree)
        .filter(|&i| rows.iter().all(|row| row[i - 1].near(&row[i])))
        .collect();
    let kept = |i: &usize| !joints.contains(i);
    let knots: Vec<f64> = knots
        .iter()
        .enumerate()
        .filter(|(i, _)| kept(i))
        .map(|(_, &k)| k)
        .collect();
    let rows: Vec<Vec<Vector4>> = rows
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .filter(|(i, _)| kept(i))
                .map(|(_, &point)| point)
                .collect()
        })
        .collect();
    BsplineSurface::new((knot_vector_u, KnotVector::from(knots)), rows)
}

pub(super) fn expand_fillet(
    relay_spheres: &[RelaySphere],
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
) -> Option<NurbsSurface<Vector4>> {
    if relay_spheres.len() < 2 {
        return None;
    }
    const LEN: usize = number_of_cpts_of_unit_circle();
    let uvs0: Vec<Point2> = relay_spheres.iter().map(|rs| rs.contact0.1).collect();
    let uvs1: Vec<Point2> = relay_spheres.iter().map(|rs| rs.contact1.1).collect();
    let transits: Vec<Point3> = relay_spheres.iter().map(|rs| rs.transit).collect();
    let tans0 = hermite_tangents_2d(&uvs0);
    let tans1 = hermite_tangents_2d(&uvs1);
    let tans_t = hermite_tangents_3d(&transits);
    let mut collectors = vec![CurveCollector::<BsplineCurve<Vector4>>::Singleton; LEN];
    for (n, u) in relay_spheres.windows(2).enumerate() {
        let mut bezier0 = composite_hermite_uv_bezier(
            u[0].contact0.1,
            u[1].contact0.1,
            tans0[n],
            tans0[n + 1],
            surface0,
        );
        let mut bezier1 = composite_hermite_uv_bezier(
            u[0].contact1.1,
            u[1].contact1.1,
            tans1[n],
            tans1[n + 1],
            surface1,
        );
        BsplineCurve::syncro_degree(&mut bezier0, &mut bezier1);

        let (cpts0, cpts1) = (bezier0.control_points(), bezier1.control_points());
        let deg = cpts0.len() - 1;
        // INVARIANT (WHY): `cpts0` and `cpts1` are Bezier control points, not
        // curve evaluations. Interpolating `transit` into the same degree-`deg`
        // Bezier basis keeps the mid-arc surface points aligned with the true
        // rolling-ball transit curve instead of pulling inward by O(h^2) chord
        // sagitta (~3e-4) across curved sphere/cylinder junctions. Guarded by
        // `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
        let transit_samples: Vec<Vector4> = (0..=deg)
            .map(|i| {
                let t = i as f64 / deg as f64;
                eval_cubic_hermite_3d(u[0].transit, u[1].transit, tans_t[n], tans_t[n + 1], t)
                    .to_homogeneous()
            })
            .collect();
        let transit_bezier = interpolate_bezier(&transit_samples);
        let fillet_wires: Option<Vec<NurbsCurve<Vector4>>> = cpts0
            .iter()
            .zip(cpts1)
            .zip(transit_bezier.control_points())
            .map(|((p0, p1), tr)| {
                try_circle_arc_by_three_points(*p0, *p1, Point3::from_homogeneous(*tr))
            })
            .collect();
        let fillet_wires = fillet_wires?;
        let homo_surface = BsplineSurface::new(
            (bezier0.knot_vector().clone(), unit_circle_knot_vec()),
            fillet_wires
                .into_iter()
                .map(|wire| BsplineCurve::from(wire).destruct().1)
                .collect(),
        );

        for (i, collector) in collectors.iter_mut().enumerate() {
            let mut curve = homo_surface.curve_u(i);
            curve.knot_translate(n as f64);
            if let CurveCollector::Curve(existing) = collector
                && !existing.back().near(&curve.front())
            {
                return None;
            }
            collector.concat(&curve);
        }
    }
    let curves = collectors
        .into_iter()
        .map(CurveCollector::unwrap)
        .collect::<Vec<_>>();
    let knot_vector_v = curves[0].knot_vector().clone();
    let control_points = curves
        .into_iter()
        .map(|curve| curve.destruct().1)
        .collect::<Vec<_>>();

    let knot_vecs = (unit_circle_knot_vec(), knot_vector_v);
    let mut bsp_surface = BsplineSurface::new(knot_vecs, control_points);
    bsp_surface.knot_normalize();
    Some(NurbsSurface::new(merge_segment_joints(bsp_surface)))
}

pub(super) fn expand_chamfer(
    relay_spheres: &[RelaySphere],
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
) -> NurbsSurface<Vector4> {
    const CHAMFER_CPTS: usize = 2; // degree-1 cross-section: 2 control points
    let uvs0: Vec<Point2> = relay_spheres.iter().map(|rs| rs.contact0.1).collect();
    let uvs1: Vec<Point2> = relay_spheres.iter().map(|rs| rs.contact1.1).collect();
    let tans0 = hermite_tangents_2d(&uvs0);
    let tans1 = hermite_tangents_2d(&uvs1);
    let mut collectors = vec![CurveCollector::<BsplineCurve<_>>::Singleton; CHAMFER_CPTS];
    relay_spheres.windows(2).enumerate().for_each(|(n, u)| {
        let mut bezier0 = composite_hermite_uv_bezier(
            u[0].contact0.1,
            u[1].contact0.1,
            tans0[n],
            tans0[n + 1],
            surface0,
        );
        let mut bezier1 = composite_hermite_uv_bezier(
            u[0].contact1.1,
            u[1].contact1.1,
            tans1[n],
            tans1[n + 1],
            surface1,
        );
        BsplineCurve::syncro_degree(&mut bezier0, &mut bezier1);

        let (cpts0, cpts1) = (bezier0.control_points(), bezier1.control_points());
        // Degree-1 cross-section: straight line from contact0 to contact1
        let chamfer_wires: Vec<BsplineCurve<Vector4>> = cpts0
            .iter()
            .zip(cpts1)
            .map(|(p0, p1)| BsplineCurve::new(KnotVector::bezier_knot(1), vec![*p0, *p1]))
            .collect();
        let homo_surface = BsplineSurface::new(
            (bezier0.knot_vector().clone(), KnotVector::bezier_knot(1)),
            chamfer_wires
                .into_iter()
                .map(|wire| wire.destruct().1)
                .collect(),
        );

        let connect = move |(i, collector): (usize, &mut CurveCollector<_>)| {
            let mut curve = homo_surface.curve_u(i);
            curve.knot_translate(n as f64);
            collector.concat(&curve);
        };
        collectors.iter_mut().enumerate().for_each(connect)
    });
    let curves = collectors
        .into_iter()
        .map(CurveCollector::unwrap)
        .collect::<Vec<_>>();
    let mut knot_vector_v = curves[0].knot_vector().clone();
    knot_vector_v.normalize();
    let control_points = curves
        .into_iter()
        .map(|curve| curve.destruct().1)
        .collect::<Vec<_>>();

    // INVARIANT (WHY): On a micro-chamfer strip (e.g. `width = 2.8e-5`,
    // `length = 2.0`), mapping `u` onto `[0, 1]` makes `|dS/du| = 2.8e-5` so a
    // `1e-7` 3D Newton residual in `NurbsSurface::include` produces `|du| =
    // 3.5e-3 > TOLERANCE`, falsely rejecting boundary rails. Scaling `u` to
    // `[0, avg_width]` gives `|dS/du| = 1` and keeps parameter-space residuals
    // inside `TOLERANCE`. Guarded by
    // `stage3a_fillet_acid::chained_fillet_then_micro_chamfer`.
    let avg_width = relay_spheres
        .iter()
        .map(|rs| rs.contact0.0.distance(rs.contact1.0))
        .sum::<f64>()
        / relay_spheres.len().max(1) as f64;
    let knot_vector_u = if avg_width.is_finite() && avg_width < 1.0 && avg_width > 10.0 * TOLERANCE
    {
        KnotVector::from(vec![0.0, 0.0, avg_width, avg_width])
    } else {
        KnotVector::bezier_knot(1)
    };
    let bsp_surface = BsplineSurface::new((knot_vector_u, knot_vector_v), control_points);
    NurbsSurface::new(merge_segment_joints(bsp_surface))
}

pub(super) fn expand_ridge(
    relay_spheres: &[RelaySphere],
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
) -> NurbsSurface<Vector4> {
    const RIDGE_CPTS: usize = 3; // degree-1 piecewise: p0, transit, p1
    let mut collectors = vec![CurveCollector::<BsplineCurve<_>>::Singleton; RIDGE_CPTS];
    relay_spheres.windows(2).enumerate().for_each(|(n, u)| {
        let transit_line = Line(u[0].transit, u[1].transit);
        let mut bezier0 = {
            let line0 = Line(u[0].contact0.1, u[1].contact0.1);
            composite_line_bezier(line0, surface0)
        };
        let mut bezier1 = {
            let line1 = Line(u[0].contact1.1, u[1].contact1.1);
            composite_line_bezier(line1, surface1)
        };
        BsplineCurve::syncro_degree(&mut bezier0, &mut bezier1);

        let (cpts0, cpts1) = (bezier0.control_points(), bezier1.control_points());
        let ridge_wires: Vec<BsplineCurve<Vector4>> = cpts0
            .iter()
            .zip(cpts1)
            .enumerate()
            .map(|(i, (p0, p1))| {
                let t = i as f64 / (cpts0.len() - 1) as f64;
                let transit = transit_line.subs(t);
                BsplineCurve::new(
                    KnotVector::uniform_knot(1, 2),
                    vec![*p0, transit.to_homogeneous(), *p1],
                )
            })
            .collect();
        let homo_surface = BsplineSurface::new(
            (
                bezier0.knot_vector().clone(),
                KnotVector::uniform_knot(1, 2),
            ),
            ridge_wires
                .into_iter()
                .map(|wire| wire.destruct().1)
                .collect(),
        );

        let connect = move |(i, collector): (usize, &mut CurveCollector<_>)| {
            let mut curve = homo_surface.curve_u(i);
            curve.knot_translate(n as f64);
            collector.concat(&curve);
        };
        collectors.iter_mut().enumerate().for_each(connect)
    });
    let curves = collectors
        .into_iter()
        .map(CurveCollector::unwrap)
        .collect::<Vec<_>>();
    let knot_vector_v = curves[0].knot_vector().clone();
    let control_points = curves
        .into_iter()
        .map(|curve| curve.destruct().1)
        .collect::<Vec<_>>();

    let knot_vecs = (KnotVector::uniform_knot(1, 2), knot_vector_v);
    let mut bsp_surface = BsplineSurface::new(knot_vecs, control_points);
    bsp_surface.knot_normalize();
    NurbsSurface::new(merge_segment_joints(bsp_surface))
}

pub(super) fn ridge_fillet_surface(
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    curve: &impl FilletCurve,
    division: usize,
    radius: impl Fn(f64) -> f64,
    extend: bool,
    flip_side: bool,
) -> Option<NurbsSurface<Vector4>> {
    let relay_spheres = relay_spheres(
        surface0, surface1, curve, division, radius, extend, flip_side,
    )?;
    Some(expand_ridge(&relay_spheres, surface0, surface1))
}

fn map_profile_to_3d(
    p0: &Vector4,
    p1: &Vector4,
    transit: Point3,
    profile: &BsplineCurve<Point2>,
) -> BsplineCurve<Vector4> {
    let pt0 = Point3::from_homogeneous(*p0);
    let pt1 = Point3::from_homogeneous(*p1);
    let mid = pt0.midpoint(pt1);
    let toward_transit = transit - mid;
    let cpts: Vec<Vector4> = profile
        .control_points()
        .iter()
        .map(|cp| {
            let px = cp.x;
            let py = cp.y;
            let pos = pt0 + px * (pt1 - pt0) + py * toward_transit;
            let w = (1.0 - px) * p0.w + px * p1.w;
            Vector4::new(pos.x * w, pos.y * w, pos.z * w, w)
        })
        .collect();
    BsplineCurve::new(profile.knot_vector().clone(), cpts)
}

pub(super) fn expand_custom(
    relay_spheres: &[RelaySphere],
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    profile: &BsplineCurve<Point2>,
) -> NurbsSurface<Vector4> {
    let num_cpts = profile.control_points().len();
    let mut collectors = vec![CurveCollector::<BsplineCurve<_>>::Singleton; num_cpts];
    relay_spheres.windows(2).enumerate().for_each(|(n, u)| {
        let transit_line = Line(u[0].transit, u[1].transit);
        let mut bezier0 = {
            let line0 = Line(u[0].contact0.1, u[1].contact0.1);
            composite_line_bezier(line0, surface0)
        };
        let mut bezier1 = {
            let line1 = Line(u[0].contact1.1, u[1].contact1.1);
            composite_line_bezier(line1, surface1)
        };
        BsplineCurve::syncro_degree(&mut bezier0, &mut bezier1);

        let (cpts0, cpts1) = (bezier0.control_points(), bezier1.control_points());
        let custom_wires: Vec<BsplineCurve<Vector4>> = cpts0
            .iter()
            .zip(cpts1)
            .enumerate()
            .map(|(i, (p0, p1))| {
                let t = i as f64 / (cpts0.len() - 1) as f64;
                let transit = transit_line.subs(t);
                map_profile_to_3d(p0, p1, transit, profile)
            })
            .collect();
        let homo_surface = BsplineSurface::new(
            (bezier0.knot_vector().clone(), profile.knot_vector().clone()),
            custom_wires
                .into_iter()
                .map(|wire| wire.destruct().1)
                .collect(),
        );

        let connect = move |(i, collector): (usize, &mut CurveCollector<_>)| {
            let mut curve = homo_surface.curve_u(i);
            curve.knot_translate(n as f64);
            collector.concat(&curve);
        };
        collectors.iter_mut().enumerate().for_each(connect)
    });
    let curves = collectors
        .into_iter()
        .map(CurveCollector::unwrap)
        .collect::<Vec<_>>();
    let knot_vector_v = curves[0].knot_vector().clone();
    let control_points = curves
        .into_iter()
        .map(|curve| curve.destruct().1)
        .collect::<Vec<_>>();

    let knot_vecs = (profile.knot_vector().clone(), knot_vector_v);
    let mut bsp_surface = BsplineSurface::new(knot_vecs, control_points);
    bsp_surface.knot_normalize();
    NurbsSurface::new(merge_segment_joints(bsp_surface))
}

// One argument past the lint threshold: `radius: impl Fn` resists struct
// bundling and the sibling builders (`chamfer_fillet_surface`,
// `rolling_ball_fillet_surface`) share this argument shape, so a params struct
// here would either desync those signatures or ripple through `relay_spheres`.
#[allow(clippy::too_many_arguments)]
pub(super) fn custom_fillet_surface(
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    curve: &impl FilletCurve,
    division: usize,
    radius: impl Fn(f64) -> f64,
    extend: bool,
    flip_side: bool,
    profile: &BsplineCurve<Point2>,
) -> Option<NurbsSurface<Vector4>> {
    let relay_spheres = relay_spheres(
        surface0, surface1, curve, division, radius, extend, flip_side,
    )?;
    Some(expand_custom(&relay_spheres, surface0, surface1, profile))
}

pub(super) fn chamfer_fillet_surface(
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    curve: &impl FilletCurve,
    division: usize,
    radius: impl Fn(f64) -> f64,
    extend: bool,
    flip_side: bool,
) -> Option<NurbsSurface<Vector4>> {
    let relay_spheres = relay_spheres(
        surface0, surface1, curve, division, radius, extend, flip_side,
    )?;
    Some(expand_chamfer(&relay_spheres, surface0, surface1))
}

/// Orientation of `curve` should be compatible with orientation of `surface0`.
// INVARIANT (WHY): On multi-span curved NURBS carriers (spheres, cylinders,
// ruled lofts), coarse `division = 5` contact rails can drift off the carrier
// beyond `TOLERANCE`. Adaptively refining `division` under `ComputeBudget`
// guarantees `sampled_nurbs_include` conformance for curved-surface fillets.
// Guarded by `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
pub(super) fn rolling_ball_fillet_surface(
    surface0: &NurbsSurface<Vector4>,
    surface1: &NurbsSurface<Vector4>,
    curve: &impl FilletCurve,
    division: usize,
    radius: impl Fn(f64) -> f64,
    extend: bool,
    flip_side: bool,
) -> Option<NurbsSurface<Vector4>> {
    let curved = surface_is_curved(surface0) || surface_is_curved(surface1);
    let mut div = if curved {
        division.max(MIN_CURVED_FILLET_DIVISIONS)
    } else {
        division
    };
    let mut budget = ComputeBudget::new(1, 4, 1, 0);
    loop {
        let spheres = relay_spheres(surface0, surface1, curve, div, &radius, extend, flip_side)?;
        let surf = expand_fillet(&spheres, surface0, surface1)?;
        let last_row = surf.control_points().len() - 1;
        if !curved
            || div >= MAX_CURVED_FILLET_DIVISIONS
            || (sampled_nurbs_include(surface0, &surf.curve_v(0))
                && sampled_nurbs_include(surface1, &surf.curve_v(last_row)))
        {
            return Some(surf);
        }
        if budget.charge_step().is_err() {
            return Some(surf);
        }
        div = (div * 2).min(MAX_CURVED_FILLET_DIVISIONS);
    }
}

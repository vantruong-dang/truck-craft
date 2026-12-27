//! Shared analytic surface constraints, vertex solvers, and shell rebuilders
//! for direct B-rep editing and face drafting.

use std::collections::BTreeMap;

use rustc_hash::FxHashMap as HashMap;
use smallvec::SmallVec;
use truck_craft_core::tolerance::TOLERANCE;
use truck_craft_geometry::prelude::*;
use truck_craft_modeling::{
    AnalyticSurfaceKind, Curve as ModelCurve, Edge as ModelEdge, Face as ModelFace,
    Shell as ModelShell, Surface as ModelSurface, Vertex as ModelVertex, face_analytic_carrier,
};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::SolidError;
use super::adjacency::{ModelEdgeId, ModelVertexId, ShellTopology};

type SolidResult<T> = std::result::Result<T, SolidError>;

/// Analytic signed-distance constraint representing a target face surface.
#[derive(Clone, Debug)]
pub(crate) enum SurfaceConstraint {
    /// Infinite plane defined by an origin point and a unit normal.
    Plane { origin: Point3, normal: Vector3 },
    /// Infinite circular cylinder defined by an axis point, unit axis, and radius.
    Cylinder {
        center: Point3,
        axis: Vector3,
        radius: f64,
    },
    /// Infinite right circular cone defined by apex, unit axis (pointing from apex
    /// toward the open cone), and half-angle in radians.
    Cone {
        apex: Point3,
        axis: Vector3,
        half_angle: f64,
    },
    /// Sphere defined by center and radius.
    Sphere { center: Point3, radius: f64 },
    /// General surface fallback solved via parameter search projection.
    General(Box<ModelSurface>),
}

impl SurfaceConstraint {
    /// Extracts a constraint matching a face's current carrier surface.
    pub(crate) fn from_face(face: &ModelFace) -> Self {
        if let Some(kind) = face_analytic_carrier(face) {
            return Self::from_analytic_kind(&kind);
        }
        Self::General(Box::new(face.surface()))
    }

    /// Extracts a constraint from canonical analytic carrier metadata.
    pub(crate) fn from_analytic_kind(kind: &AnalyticSurfaceKind) -> Self {
        match kind {
            AnalyticSurfaceKind::Plane(plane) => Self::Plane {
                origin: plane.origin(),
                normal: plane.normal().normalize(),
            },
            AnalyticSurfaceKind::Cylindrical(cyl) => Self::Cylinder {
                center: cyl.origin(),
                axis: cyl.axis().normalize(),
                radius: cyl.radius(),
            },
            AnalyticSurfaceKind::Conical(cone) => Self::Cone {
                apex: cone.apex(),
                axis: cone.axis().normalize(),
                half_angle: cone.half_angle(),
            },
            AnalyticSurfaceKind::Spherical(sphere) => Self::Sphere {
                center: sphere.center(),
                radius: sphere.radius(),
            },
            AnalyticSurfaceKind::SphericalRevolution(sphere) => Self::Sphere {
                center: sphere.center,
                radius: sphere.radius,
            },
            AnalyticSurfaceKind::ConicalRevolution(cone) => Self::Cone {
                apex: cone.apex,
                axis: cone.axis.normalize(),
                half_angle: cone.half_angle,
            },
            AnalyticSurfaceKind::Toroidal(_) | AnalyticSurfaceKind::HomogeneousExtrusion(_) => {
                // Handled by caller fallback if needed.
                Self::Plane {
                    origin: Point3::origin(),
                    normal: Vector3::unit_z(),
                }
            }
        }
    }

    /// Returns a constraint from a target [`ModelSurface`], using analytic form when recognized.
    pub(crate) fn from_surface(surface: &ModelSurface) -> Self {
        match surface {
            ModelSurface::Plane(plane) => Self::Plane {
                origin: plane.origin(),
                normal: plane.normal().normalize(),
            },
            ModelSurface::SphericalSurface(sphere) => {
                let mat = sphere.transform();
                let center = mat.transform_point(Point3::origin());
                let rx = mat.transform_vector(Vector3::unit_x()).magnitude();
                let ry = mat.transform_vector(Vector3::unit_y()).magnitude();
                let rz = mat.transform_vector(Vector3::unit_z()).magnitude();
                let radius = (rx + ry + rz) / 3.0;
                Self::Sphere { center, radius }
            }
            _ => {
                if let Some(kind) = surface.try_into_analytic_surface_kind() {
                    match kind {
                        AnalyticSurfaceKind::Plane(_)
                        | AnalyticSurfaceKind::Cylindrical(_)
                        | AnalyticSurfaceKind::Conical(_)
                        | AnalyticSurfaceKind::Spherical(_)
                        | AnalyticSurfaceKind::SphericalRevolution(_)
                        | AnalyticSurfaceKind::ConicalRevolution(_) => {
                            return Self::from_analytic_kind(&kind);
                        }
                        AnalyticSurfaceKind::Toroidal(_)
                        | AnalyticSurfaceKind::HomogeneousExtrusion(_) => {}
                    }
                }
                Self::General(Box::new(surface.clone()))
            }
        }
    }

    /// Evaluates signed distance `f(p)` and unit gradient `∇f(p)` at `p`.
    pub(crate) fn eval(&self, point: Point3) -> (f64, Vector3) {
        match self {
            Self::Plane { origin, normal } => ((point - *origin).dot(*normal), *normal),
            Self::Cylinder {
                center,
                axis,
                radius,
            } => {
                let rel = point - *center;
                let radial = rel - *axis * rel.dot(*axis);
                let dist = radial.magnitude();
                if dist <= 1.0e-15 {
                    (dist - *radius, Vector3::zero())
                } else {
                    (dist - *radius, radial / dist)
                }
            }
            Self::Cone {
                apex,
                axis,
                half_angle,
            } => {
                let rel = point - *apex;
                let axial = rel.dot(*axis);
                let radial_vec = rel - *axis * axial;
                let r = radial_vec.magnitude();
                let cos_a = half_angle.cos();
                let sin_a = half_angle.sin();
                // Signed distance to the nappe of the cone.
                let f = r * cos_a - axial * sin_a;
                let grad = if r <= 1.0e-15 {
                    -*axis * sin_a
                } else {
                    (radial_vec / r) * cos_a - *axis * sin_a
                };
                (f, grad)
            }
            Self::Sphere { center, radius } => {
                let rel = point - *center;
                let dist = rel.magnitude();
                if dist <= 1.0e-15 {
                    (-*radius, Vector3::zero())
                } else {
                    (dist - *radius, rel / dist)
                }
            }
            Self::General(surface) => {
                let Some((u, v)) = surface.search_nearest_parameter(point, None, 100) else {
                    return (0.0, Vector3::zero());
                };
                let (closest, normal) = surface.evaluate_with_normal(u, v);
                let n = if normal.magnitude2() > 1.0e-30 {
                    normal.normalize()
                } else {
                    Vector3::zero()
                };
                ((point - closest).dot(n), n)
            }
        }
    }
}

/// Translates a [`ModelSurface`] by `delta`.
pub(crate) fn translate_surface(surface: &ModelSurface, delta: Vector3) -> ModelSurface {
    let mat = Matrix4::from_translation(delta);
    let mut translated = surface.clone();
    translated.transform_by(mat);
    translated
}

/// Translates a [`ModelCurve`] by `delta`.
pub(crate) fn translate_curve(curve: &ModelCurve, delta: Vector3) -> ModelCurve {
    let mat = Matrix4::from_translation(delta);
    let mut translated = curve.clone();
    translated.transform_by(mat);
    translated
}

/// Constructs an exact [`Plane`] with origin `origin` and outward normal `unit_normal`
/// (taking face `orientation` into account so `face.normal()` matches `unit_normal`).
pub(crate) fn plane_from_origin_and_normal(origin: Point3, unit_normal: Vector3) -> Plane {
    let n = unit_normal.normalize();
    let ref_vec = if n.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u = ref_vec.cross(n).normalize();
    let v = n.cross(u).normalize();
    Plane::new(origin, origin + u, origin + v)
}

/// Solves a 3x3 linear system `A * x = b` using Cramer's rule.
fn solve_3x3(rows: [Vector3; 3], b: [f64; 3]) -> Option<Vector3> {
    let det = rows[0].dot(rows[1].cross(rows[2]));
    if !det.is_finite() || det.abs() <= 1.0e-18 {
        return None;
    }
    let inv = 1.0 / det;
    let c0 = rows[1].cross(rows[2]);
    let c1 = rows[2].cross(rows[0]);
    let c2 = rows[0].cross(rows[1]);
    let x = c0.x * b[0] + c1.x * b[1] + c2.x * b[2];
    let y = c0.y * b[0] + c1.y * b[1] + c2.y * b[2];
    let z = c0.z * b[0] + c1.z * b[1] + c2.z * b[2];
    let result = Vector3::new(x * inv, y * inv, z * inv);
    if result.x.is_finite() && result.y.is_finite() && result.z.is_finite() {
        Some(result)
    } else {
        None
    }
}

/// Solves the intersection point of multiple surface constraints near `seed`.
pub(crate) fn solve_vertex_intersection(
    seed: Point3,
    constraints: &[&SurfaceConstraint],
    scale: f64,
) -> SolidResult<Point3> {
    if constraints.is_empty() {
        return Ok(seed);
    }
    // Fast exact closed-form for 3 independent planes.
    if constraints.len() == 3
        && let (
            SurfaceConstraint::Plane {
                origin: o0,
                normal: n0,
            },
            SurfaceConstraint::Plane {
                origin: o1,
                normal: n1,
            },
            SurfaceConstraint::Plane {
                origin: o2,
                normal: n2,
            },
        ) = (constraints[0], constraints[1], constraints[2])
        && let Some(p) = solve_3x3(
            [*n0, *n1, *n2],
            [
                o0.to_vec().dot(*n0),
                o1.to_vec().dot(*n1),
                o2.to_vec().dot(*n2),
            ],
        )
    {
        return Ok(Point3::from_vec(p));
    }

    // Damped Gauss-Newton over the analytic signed-distance residuals.
    let tol = (scale * 1.0e-12).max(1.0e-13);
    let mut p = seed;
    for _ in 0..64 {
        let mut residuals: SmallVec<[f64; 8]> = SmallVec::with_capacity(constraints.len());
        let mut grads: SmallVec<[Vector3; 8]> = SmallVec::with_capacity(constraints.len());
        let mut max_err = 0.0_f64;
        for c in constraints {
            let (f, g) = c.eval(p);
            max_err = max_err.max(f.abs());
            residuals.push(f);
            grads.push(g);
        }
        if max_err <= tol {
            return Ok(p);
        }
        // Build J^T J and -J^T r.
        let mut a = [[0.0_f64; 3]; 3];
        let mut b = [0.0_f64; 3];
        for (f, g) in residuals.iter().zip(grads.iter()) {
            let gv = [g.x, g.y, g.z];
            for i in 0..3 {
                b[i] -= gv[i] * f;
                for j in 0..3 {
                    a[i][j] += gv[i] * gv[j];
                }
            }
        }
        // Tiny Levenberg-Marquardt damping for rank-deficient cases (e.g. 2 tangent surfaces).
        let diag = (a[0][0] + a[1][1] + a[2][2]).max(1.0) * 1.0e-12;
        for (i, row) in a.iter_mut().enumerate() {
            row[i] += diag;
        }
        let rows = [
            Vector3::new(a[0][0], a[0][1], a[0][2]),
            Vector3::new(a[1][0], a[1][1], a[1][2]),
            Vector3::new(a[2][0], a[2][1], a[2][2]),
        ];
        let Some(step) = solve_3x3(rows, b) else {
            return Err(SolidError::IntersectionFailed(
                "singular normal matrix while solving vertex intersection",
            ));
        };
        if !step.x.is_finite() || !step.y.is_finite() || !step.z.is_finite() {
            return Err(SolidError::IntersectionFailed(
                "non-finite step while solving vertex intersection",
            ));
        }
        // Limit step size per iteration to stay on the intended branch.
        let max_step = scale.max(1.0) * 0.5;
        let step_mag = step.magnitude();
        let damped = if step_mag > max_step {
            step * (max_step / step_mag)
        } else {
            step
        };
        p += damped;
        if step_mag <= tol {
            break;
        }
    }

    let final_err = constraints
        .iter()
        .map(|c| c.eval(p).0.abs())
        .fold(0.0_f64, f64::max);
    let accept_tol = (scale * 1.0e-7).max(TOLERANCE * 10.0);
    if final_err <= accept_tol {
        Ok(p)
    } else {
        Err(SolidError::IntersectionFailed(
            "vertex intersection did not converge onto incident surfaces",
        ))
    }
}

/// Projects a point simultaneously onto two surfaces using damped Newton steps.
fn project_to_pair(seed: Point3, c0: &SurfaceConstraint, c1: &SurfaceConstraint) -> Option<Point3> {
    let mut p = seed;
    for _ in 0..16 {
        let (f0, g0) = c0.eval(p);
        let (f1, g1) = c1.eval(p);
        if f0.abs().max(f1.abs()) <= 1.0e-13 {
            return Some(p);
        }
        let m00 = g0.dot(g0);
        let m01 = g0.dot(g1);
        let m11 = g1.dot(g1);
        let det = m00 * m11 - m01 * m01;
        if !det.is_finite() || det.abs() <= 1.0e-20 {
            return None;
        }
        let inv = 1.0 / det;
        let l0 = (-f0 * m11 + f1 * m01) * inv;
        let l1 = (f0 * m01 - f1 * m00) * inv;
        p += g0 * l0 + g1 * l1;
    }
    Some(p)
}

/// Builds a circle or circular arc curve lying on a plane perpendicular to `axis`
/// passing from `p0` to `p1` (or closed full circle when `p0 == p1`).
fn build_plane_cone_circle_curve(
    plane: (Point3, Vector3),
    cone: (Point3, Vector3, f64),
    p0: Point3,
    p1: Point3,
    original_curve: &ModelCurve,
) -> Option<ModelCurve> {
    let (plane_origin, plane_normal) = plane;
    let (cone_apex, cone_axis, cone_half_angle) = cone;
    // Only exact circle when plane normal is parallel to cone axis.
    if plane_normal.cross(cone_axis).magnitude() > 1.0e-6 {
        return None;
    }
    let t_center = (plane_origin - cone_apex).dot(plane_normal) / cone_axis.dot(plane_normal);
    let center = cone_apex + cone_axis * t_center;
    let radius = t_center.abs() * cone_half_angle.tan();
    if !radius.is_finite() || radius <= 1.0e-12 {
        return None;
    }
    let r0 = p0 - center;
    let r0_proj = r0 - cone_axis * r0.dot(cone_axis);
    if r0_proj.magnitude() <= 1.0e-12 {
        return None;
    }
    let u = r0_proj.normalize();
    let v = cone_axis.cross(u).normalize();

    let (t0, t1) = original_curve.range_tuple();
    let mid_orig = original_curve.subs(0.5 * (t0 + t1));
    let closed = p0.distance(p1) <= 1.0e-9 * radius.max(1.0);
    if closed {
        // Determine sign from midpoint.
        let m_rel = mid_orig - center;
        let angle_mid = m_rel.dot(v).atan2(m_rel.dot(u));
        let sign = if angle_mid >= 0.0 { 1.0 } else { -1.0 };
        let v_dir = v * sign;
        let arc_end = 2.0 * std::f64::consts::PI;
        let circle = UnitCircle::<Point3>::new();
        let trimmed = TrimmedCurve::new(circle, (0.0, arc_end));
        let mat = Matrix4::from_cols(
            (u * radius).extend(0.0),
            (v_dir * radius).extend(0.0),
            cone_axis.extend(0.0),
            center.to_vec().extend(1.0),
        );
        let processed = Processor::with_transform(trimmed, mat);
        // Convert to exact rational NURBS curve.
        let nurbs: NurbsCurve<Vector4> = processed.to_same_geometry();
        return Some(ModelCurve::NurbsCurve(nurbs));
    }

    let r1 = p1 - center;
    let r1_proj = r1 - cone_axis * r1.dot(cone_axis);
    if r1_proj.magnitude() <= 1.0e-12 {
        return None;
    }
    let end_angle = r1_proj.dot(v).atan2(r1_proj.dot(u));
    let mid_rel = mid_orig - center;
    let mid_angle = mid_rel.dot(v).atan2(mid_rel.dot(u));
    let end_pos = if end_angle < 0.0 {
        end_angle + std::f64::consts::TAU
    } else {
        end_angle
    };
    let mid_pos = if mid_angle < 0.0 {
        mid_angle + std::f64::consts::TAU
    } else {
        mid_angle
    };
    let (v_dir, sweep) = if mid_pos <= end_pos {
        (v, end_pos)
    } else {
        (-v, std::f64::consts::TAU - end_pos)
    };
    if sweep <= 1.0e-9 {
        return None;
    }
    let circle = UnitCircle::<Point3>::new();
    let trimmed = TrimmedCurve::new(circle, (0.0, sweep));
    let mat = Matrix4::from_cols(
        (u * radius).extend(0.0),
        (v_dir * radius).extend(0.0),
        cone_axis.extend(0.0),
        center.to_vec().extend(1.0),
    );
    let processed = Processor::with_transform(trimmed, mat);
    let nurbs: NurbsCurve<Vector4> = processed.to_same_geometry();
    Some(ModelCurve::NurbsCurve(nurbs))
}

/// Builds a replacement curve for an edge lying on the intersection of `c0` and `c1`
/// with exact endpoints `p0` and `p1`.
pub(crate) fn rebuild_intersection_curve(
    original_curve: &ModelCurve,
    c0: &SurfaceConstraint,
    c1: &SurfaceConstraint,
    p0: Point3,
    p1: Point3,
) -> SolidResult<ModelCurve> {
    // Two planes intersect in an exact straight line.
    if matches!(
        (c0, c1),
        (
            SurfaceConstraint::Plane { .. },
            SurfaceConstraint::Plane { .. }
        )
    ) {
        return Ok(ModelCurve::Line(Line(p0, p1)));
    }
    // Plane perpendicular to cone/cylinder axis yields an exact rational circle arc.
    match (c0, c1) {
        (
            SurfaceConstraint::Plane { origin, normal },
            SurfaceConstraint::Cone {
                apex,
                axis,
                half_angle,
            },
        )
        | (
            SurfaceConstraint::Cone {
                apex,
                axis,
                half_angle,
            },
            SurfaceConstraint::Plane { origin, normal },
        ) => {
            if let Some(curve) = build_plane_cone_circle_curve(
                (*origin, *normal),
                (*apex, *axis, *half_angle),
                p0,
                p1,
                original_curve,
            ) {
                return Ok(curve);
            }
        }
        (
            SurfaceConstraint::Plane { origin, normal },
            SurfaceConstraint::Cylinder {
                center,
                axis,
                radius,
            },
        )
        | (
            SurfaceConstraint::Cylinder {
                center,
                axis,
                radius,
            },
            SurfaceConstraint::Plane { origin, normal },
        ) if normal.cross(*axis).magnitude() <= 1.0e-6 => {
            let t_c = (*origin - *center).dot(*normal) / axis.dot(*normal);
            let circle_center = *center + *axis * t_c;
            let r0 = p0 - circle_center;
            let r0_proj = r0 - *axis * r0.dot(*axis);
            if r0_proj.magnitude() > 1.0e-12 && *radius > 1.0e-12 {
                let u = r0_proj.normalize();
                let v = axis.cross(u).normalize();
                let (t0, t1) = original_curve.range_tuple();
                let mid = original_curve.subs(0.5 * (t0 + t1));
                let closed = p0.distance(p1) <= 1.0e-9 * radius.max(1.0);
                let (v_dir, sweep) = if closed {
                    let m_rel = mid - circle_center;
                    let sign = if m_rel.dot(v) >= 0.0 { 1.0 } else { -1.0 };
                    (v * sign, std::f64::consts::TAU)
                } else {
                    let r1 = p1 - circle_center;
                    let r1_proj = r1 - *axis * r1.dot(*axis);
                    let mut end_a = r1_proj.dot(v).atan2(r1_proj.dot(u));
                    let mut mid_a = (mid - circle_center)
                        .dot(v)
                        .atan2((mid - circle_center).dot(u));
                    if end_a < 0.0 {
                        end_a += std::f64::consts::TAU;
                    }
                    if mid_a < 0.0 {
                        mid_a += std::f64::consts::TAU;
                    }
                    if mid_a <= end_a {
                        (v, end_a)
                    } else {
                        (-v, std::f64::consts::TAU - end_a)
                    }
                };
                if sweep > 1.0e-9 {
                    let trimmed = TrimmedCurve::new(UnitCircle::<Point3>::new(), (0.0, sweep));
                    let mat = Matrix4::from_cols(
                        (u * *radius).extend(0.0),
                        (v_dir * *radius).extend(0.0),
                        axis.extend(0.0),
                        circle_center.to_vec().extend(1.0),
                    );
                    let processed = Processor::with_transform(trimmed, mat);
                    let nurbs: NurbsCurve<Vector4> = processed.to_same_geometry();
                    return Ok(ModelCurve::NurbsCurve(nurbs));
                }
            }
        }
        _ => {}
    }

    // If the original curve is a straight line, check if a straight line between p0 and p1 lies on both surfaces.
    if matches!(original_curve, ModelCurve::Line(_)) {
        let mid = Point3::from_vec((p0.to_vec() + p1.to_vec()) * 0.5);
        if c0.eval(mid).0.abs() <= 1.0e-9 && c1.eval(mid).0.abs() <= 1.0e-9 {
            return Ok(ModelCurve::Line(Line(p0, p1)));
        }
    }

    // General intersection curve: sample original curve, linearly blend endpoints,
    // and project every interior sample onto both target constraints.
    const SAMPLES: usize = 33;
    let (t0, t1) = original_curve.range_tuple();
    let orig_p0 = original_curve.subs(t0);
    let orig_p1 = original_curve.subs(t1);
    let dp0 = p0 - orig_p0;
    let dp1 = p1 - orig_p1;
    let mut points = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let alpha = i as f64 / (SAMPLES - 1) as f64;
        if i == 0 {
            points.push(p0);
        } else if i == SAMPLES - 1 {
            points.push(p1);
        } else {
            let t = t0 + (t1 - t0) * alpha;
            let seed = original_curve.subs(t) + dp0 * (1.0 - alpha) + dp1 * alpha;
            let projected = project_to_pair(seed, c0, c1).ok_or(SolidError::IntersectionFailed(
                "failed to project intersection curve sample onto adjacent surfaces",
            ))?;
            points.push(projected);
        }
    }
    // Fit a smooth cubic B-spline interpolating the projected intersection samples.
    let mut param_pts: Vec<(f64, Point3)> = Vec::with_capacity(SAMPLES);
    let mut accum = 0.0_f64;
    for (i, &pt) in points.iter().enumerate() {
        if i > 0 {
            accum += pt.distance(points[i - 1]);
        }
        param_pts.push((accum, pt));
    }
    let total = accum.max(1.0e-12);
    for (u, _) in &mut param_pts {
        *u /= total;
    }
    if let Some((last_u, _)) = param_pts.last_mut() {
        *last_u = 1.0;
    }
    let degree = 3_usize.min(param_pts.len() - 1);
    let mut knots = vec![0.0; degree + 1];
    let interior_count = param_pts.len() - degree - 1;
    for i in 1..=interior_count {
        let sum: f64 = param_pts[i..i + degree].iter().map(|(u, _)| *u).sum();
        knots.push(sum / degree as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    let knot_vec = KnotVector::from(knots);
    let bspline = BsplineCurve::try_interpolate(knot_vec, param_pts)
        .map_err(|_| SolidError::IntersectionFailed("failed to fit intersection curve"))?;
    Ok(ModelCurve::BsplineCurve(bspline))
}

/// Deterministic specification for rebuilding every vertex, edge, and face of a shell
/// under per-face target surfaces and constraints.
pub(crate) fn rebuild_shell_with_targets(
    topology: &ShellTopology,
    target_surfaces: &[ModelSurface],
    constraints: &[SurfaceConstraint],
    rigid_moved_mask: Option<&[bool]>,
    rigid_delta: Vector3,
    scale: f64,
) -> SolidResult<ModelShell> {
    let n_faces = topology.faces.len();
    if target_surfaces.len() != n_faces || constraints.len() != n_faces {
        return Err(SolidError::InvalidOutput("target surface count mismatch"));
    }

    // Collect vertices and edges in deterministic traversal order (using BTreeMap by index).
    let mut vertex_order: Vec<ModelVertex> = Vec::new();
    let mut vertex_map: HashMap<ModelVertexId, usize> = HashMap::default();
    let mut edge_order: Vec<ModelEdge> = Vec::new();
    let mut edge_map: HashMap<ModelEdgeId, usize> = HashMap::default();

    for face in &topology.faces {
        for wire in face.absolute_boundaries() {
            for edge in wire.edge_iter() {
                if let std::collections::hash_map::Entry::Vacant(entry) = edge_map.entry(edge.id())
                {
                    entry.insert(edge_order.len());
                    edge_order.push(edge.clone());
                }
                for v in [edge.front(), edge.back()] {
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        vertex_map.entry(v.id())
                    {
                        entry.insert(vertex_order.len());
                        vertex_order.push(v.clone());
                    }
                }
            }
        }
    }

    // Precompute deterministic sorted incident-face index lists for each vertex.
    let vertex_incidents: Vec<SmallVec<[usize; 6]>> = vertex_order
        .iter()
        .map(|v| {
            let mut inc: SmallVec<[usize; 6]> = topology
                .vertex_faces
                .get(&v.id())
                .map(|list| list.iter().copied().collect())
                .unwrap_or_default();
            inc.sort_unstable();
            inc
        })
        .collect();

    // Solve vertex positions deterministically (parallel on native, sequential on wasm).
    let solve_one_vertex = |idx: usize| -> SolidResult<Point3> {
        let orig_pt = vertex_order[idx].point();
        let inc = &vertex_incidents[idx];
        if let Some(mask) = rigid_moved_mask {
            let all_moved = inc.iter().all(|&f| mask[f]);
            let all_static = inc.iter().all(|&f| !mask[f]);
            if all_static {
                return Ok(orig_pt);
            }
            if all_moved {
                return Ok(orig_pt + rigid_delta);
            }
            // Seed closer to moved or static average.
            let moved_count = inc.iter().filter(|&&f| mask[f]).count();
            let ratio = moved_count as f64 / inc.len().max(1) as f64;
            let seed = orig_pt + rigid_delta * ratio;
            let active: SmallVec<[&SurfaceConstraint; 6]> =
                inc.iter().map(|&f| &constraints[f]).collect();
            return solve_vertex_intersection(seed, &active, scale);
        }
        let active: SmallVec<[&SurfaceConstraint; 6]> =
            inc.iter().map(|&f| &constraints[f]).collect();
        solve_vertex_intersection(orig_pt, &active, scale)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let new_positions: Vec<Point3> = (0..vertex_order.len())
        .into_par_iter()
        .map(solve_one_vertex)
        .collect::<SolidResult<Vec<_>>>()?;
    #[cfg(target_arch = "wasm32")]
    let new_positions: Vec<Point3> = (0..vertex_order.len())
        .map(solve_one_vertex)
        .collect::<SolidResult<Vec<_>>>()?;

    let new_vertices: Vec<ModelVertex> = new_positions
        .iter()
        .map(|&pt| ModelVertex::new(pt))
        .collect();

    // Precompute deterministic sorted adjacent-face index lists for each edge.
    let edge_incidents: Vec<SmallVec<[usize; 2]>> = edge_order
        .iter()
        .map(|e| {
            let mut inc: SmallVec<[usize; 2]> = topology
                .edge_uses
                .get(&e.id())
                .map(|uses| {
                    let mut v: SmallVec<[usize; 2]> = SmallVec::new();
                    for u in uses {
                        if !v.contains(&u.face_idx) {
                            v.push(u.face_idx);
                        }
                    }
                    v
                })
                .unwrap_or_default();
            inc.sort_unstable();
            inc
        })
        .collect();

    // Build edge curves deterministically (parallel on native, sequential on wasm).
    let build_one_curve = |idx: usize| -> SolidResult<Option<ModelCurve>> {
        let edge = &edge_order[idx];
        let inc = &edge_incidents[idx];
        let v0_idx = *vertex_map
            .get(&edge.front().id())
            .ok_or(SolidError::InvalidOutput("missing edge front vertex"))?;
        let v1_idx = *vertex_map
            .get(&edge.back().id())
            .ok_or(SolidError::InvalidOutput("missing edge back vertex"))?;
        let p0 = new_positions[v0_idx];
        let p1 = new_positions[v1_idx];

        let orig_closed = edge.front().id() == edge.back().id();
        if !orig_closed && p0.distance(p1) <= (scale * 1.0e-9).max(TOLERANCE * 0.1) {
            return Err(SolidError::InvalidOutput(
                "operation collapsed an edge to zero length",
            ));
        }

        if let Some(mask) = rigid_moved_mask {
            let orig_p0 = vertex_order[v0_idx].point();
            let orig_p1 = vertex_order[v1_idx].point();
            let v_tol = (scale * 1.0e-12).max(1.0e-13);
            let all_static = inc.iter().all(|&f| !mask[f]);
            if all_static && p0.distance(orig_p0) <= v_tol && p1.distance(orig_p1) <= v_tol {
                let mut c = edge.curve();
                if !edge.orientation() {
                    c.invert();
                }
                return Ok(Some(c));
            }
            let all_moved = inc.iter().all(|&f| mask[f]);
            if all_moved
                && p0.distance(orig_p0 + rigid_delta) <= v_tol
                && p1.distance(orig_p1 + rigid_delta) <= v_tol
            {
                let mut c = translate_curve(&edge.curve(), rigid_delta);
                if !edge.orientation() {
                    c.invert();
                }
                return Ok(Some(c));
            }
        }

        if inc.len() >= 2 {
            let curve = rebuild_intersection_curve(
                &edge.curve(),
                &constraints[inc[0]],
                &constraints[inc[1]],
                p0,
                p1,
            )?;
            Ok(Some(curve))
        } else if let Some(&f0) = inc.first() {
            let curve = rebuild_intersection_curve(
                &edge.curve(),
                &constraints[f0],
                &constraints[f0],
                p0,
                p1,
            )?;
            Ok(Some(curve))
        } else {
            Ok(Some(edge.curve()))
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let new_curves: Vec<Option<ModelCurve>> = (0..edge_order.len())
        .into_par_iter()
        .map(build_one_curve)
        .collect::<SolidResult<Vec<_>>>()?;
    #[cfg(target_arch = "wasm32")]
    let new_curves: Vec<Option<ModelCurve>> = (0..edge_order.len())
        .map(build_one_curve)
        .collect::<SolidResult<Vec<_>>>()?;

    // Build each canonical edge oriented from `edge.front()` to `edge.back()` as
    // first seen in `edge_order`. References with opposite orientation invert the handle.
    let new_edges: Vec<ModelEdge> = edge_order
        .iter()
        .zip(new_curves)
        .map(|(edge, curve_opt)| {
            let v0_idx = vertex_map.get(&edge.front().id()).copied().unwrap_or(0);
            let v1_idx = vertex_map.get(&edge.back().id()).copied().unwrap_or(0);
            let v0 = &new_vertices[v0_idx];
            let v1 = &new_vertices[v1_idx];
            let curve = curve_opt.unwrap_or_else(|| edge.curve());
            ModelEdge::new_unchecked(v0, v1, curve)
        })
        .collect();

    // Preserve exact original orientation flags when mapping edge references into faces.
    let mut edge_base_orient: BTreeMap<usize, bool> = BTreeMap::new();
    for (idx, edge) in edge_order.iter().enumerate() {
        edge_base_orient.insert(idx, edge.orientation());
    }

    let mut new_faces = Vec::with_capacity(n_faces);
    for (face_idx, orig_face) in topology.faces.iter().enumerate() {
        let mut new_wires = Vec::with_capacity(orig_face.absolute_boundaries().len());
        for wire in orig_face.absolute_boundaries() {
            let mut edges_in_wire = Vec::with_capacity(wire.len());
            for edge in wire.edge_iter() {
                let &e_idx = edge_map.get(&edge.id()).ok_or(SolidError::InvalidOutput(
                    "missing edge during face rebuild",
                ))?;
                let mut e_handle = new_edges[e_idx].clone();
                let base_orient = edge_base_orient.get(&e_idx).copied().unwrap_or(true);
                if edge.orientation() != base_orient {
                    e_handle.invert();
                }
                edges_in_wire.push(e_handle);
            }
            new_wires.push(truck_craft_modeling::Wire::from(edges_in_wire));
        }
        let mut face = ModelFace::new_unchecked(new_wires, target_surfaces[face_idx].clone());
        if !orig_face.orientation() {
            face.invert();
        }
        new_faces.push(face);
    }

    Ok(ModelShell::from(new_faces))
}

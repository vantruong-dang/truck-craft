//! Double-Reflection Rotation-Minimizing Frame (Bishop frame) and path classification.

use super::ModelingError;
use crate::{BoundedCurve, Curve, InnerSpace, MetricSpace, ParametricCurve, Point3, Vector3, Wire};

/// An orthonormal right-handed frame `(tangent, normal, binormal)` anchored at `point`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmfFrame {
    /// Position on the path curve.
    pub point: Point3,
    /// Unit tangent vector along the path.
    pub tangent: Vector3,
    /// Unit reference normal vector (rotation-minimizing `r`).
    pub normal: Vector3,
    /// Unit binormal vector `tangent x normal` (rotation-minimizing `s`).
    pub binormal: Vector3,
}

impl RmfFrame {
    /// Maps a local 2D offset `(x, y)` in the `(normal, binormal)` plane into 3D space.
    #[inline]
    pub fn local_to_world(&self, x: f64, y: f64) -> Point3 {
        self.point + self.normal * x + self.binormal * y
    }

    /// Projects a world-space point into local `(normal, binormal, tangent)` coordinates.
    #[inline]
    pub fn world_to_local(&self, p: Point3) -> (f64, f64, f64) {
        let d = p - self.point;
        (
            d.dot(self.normal),
            d.dot(self.binormal),
            d.dot(self.tangent),
        )
    }

    /// Rotates `(normal, binormal)` around `tangent` by `angle` radians.
    #[inline]
    pub fn with_twist(self, angle: f64) -> Self {
        if angle.abs() <= f64::EPSILON {
            return self;
        }
        let (s, c) = angle.sin_cos();
        let normal = (self.normal * c + self.binormal * s).normalize();
        let binormal = self.tangent.cross(normal).normalize();
        Self {
            point: self.point,
            tangent: self.tangent,
            normal,
            binormal,
        }
    }
}

/// Returns an arbitrary unit vector orthogonal to unit vector `t` in a deterministic way.
pub(crate) fn deterministic_ortho(t: Vector3) -> Vector3 {
    let ref_axis = if t.x.abs() < 0.8 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let n = ref_axis - t * ref_axis.dot(t);
    let len = n.magnitude();
    if len <= f64::EPSILON {
        Vector3::unit_z()
    } else {
        n / len
    }
}

/// Builds an initial orthonormal frame at `point` with unit tangent `tangent` and optional
/// preferred normal hint (for example the profile plane's horizontal axis).
pub(crate) fn initial_frame(
    point: Point3,
    tangent: Vector3,
    hint_normal: Option<Vector3>,
) -> Result<RmfFrame, ModelingError> {
    let t_len = tangent.magnitude();
    if !t_len.is_finite() || t_len <= 1.0e-12 {
        return Err(ModelingError::DegeneratePath);
    }
    let t = tangent / t_len;
    let raw_n = hint_normal
        .map(|h| h - t * h.dot(t))
        .filter(|v| v.magnitude() > 1.0e-9)
        .unwrap_or_else(|| deterministic_ortho(t));
    let n = raw_n.normalize();
    let b = t.cross(n).normalize();
    Ok(RmfFrame {
        point,
        tangent: t,
        normal: n,
        binormal: b,
    })
}

/// Propagates a single Rotation-Minimizing Frame step using the Wang et al. (2008)
/// double-reflection method.
pub(crate) fn double_reflection_step(
    prev: &RmfFrame,
    next_point: Point3,
    next_tangent_raw: Vector3,
) -> Result<RmfFrame, ModelingError> {
    let t_len = next_tangent_raw.magnitude();
    if !t_len.is_finite() || t_len <= 1.0e-12 {
        return Err(ModelingError::DegeneratePath);
    }
    let next_tangent = next_tangent_raw / t_len;

    let v1 = next_point - prev.point;
    let c1 = v1.dot(v1);
    let (r_l, t_l) = if c1 > 1.0e-24 {
        let scale_r = (2.0 / c1) * v1.dot(prev.normal);
        let scale_t = (2.0 / c1) * v1.dot(prev.tangent);
        (prev.normal - v1 * scale_r, prev.tangent - v1 * scale_t)
    } else {
        (prev.normal, prev.tangent)
    };

    let v2 = next_tangent - t_l;
    let c2 = v2.dot(v2);
    let r_next_raw = if c2 > 1.0e-24 {
        let scale_r2 = (2.0 / c2) * v2.dot(r_l);
        r_l - v2 * scale_r2
    } else {
        r_l
    };

    // Re-orthogonalize against `next_tangent` to eliminate floating-point drift.
    let r_orth = r_next_raw - next_tangent * r_next_raw.dot(next_tangent);
    let r_len = r_orth.magnitude();
    let normal = if r_len > 1.0e-12 {
        r_orth / r_len
    } else {
        deterministic_ortho(next_tangent)
    };
    let binormal = next_tangent.cross(normal).normalize();

    Ok(RmfFrame {
        point: next_point,
        tangent: next_tangent,
        normal,
        binormal,
    })
}

/// Computes a sequence of Rotation-Minimizing Frames along sampled `(point, tangent)` pairs.
///
/// Uses the double-reflection Bishop frame algorithm, avoiding Frenet-Serret flips at
/// inflection points and preserving minimal twist along helices and general 3D curves.
///
/// # Errors
///
/// Returns [`ModelingError::DegeneratePath`] if fewer than one sample is supplied or
/// any tangent vector has near-zero length.
pub fn compute_double_reflection_frames(
    points: &[Point3],
    tangents: &[Vector3],
    initial_normal: Option<Vector3>,
) -> Result<Vec<RmfFrame>, ModelingError> {
    if points.is_empty() || points.len() != tangents.len() {
        return Err(ModelingError::DegeneratePath);
    }
    let first = initial_frame(points[0], tangents[0], initial_normal)?;
    let mut frames = Vec::with_capacity(points.len());
    frames.push(first);
    for i in 1..points.len() {
        let prev = &frames[i - 1];
        let next = double_reflection_step(prev, points[i], tangents[i])?;
        frames.push(next);
    }
    Ok(frames)
}

/// Classified geometric kind of a path wire edge.
#[derive(Debug, Clone)]
pub(crate) enum PathSegmentKind {
    /// Exact straight line segment.
    Line { start: Point3, end: Point3 },
    /// Exact circular arc segment.
    CircularArc {
        center: Point3,
        axis: Vector3,
        angle: f64,
    },
    /// General smooth 3D curve segment.
    General,
}

/// Checks whether a curve is geometrically collinear with the chord between its endpoints.
fn is_straight_curve(curve: &Curve, tol: f64) -> Option<(Point3, Point3)> {
    let (t0, t1) = curve.range_tuple();
    let p0 = curve.evaluate(t0);
    let p1 = curve.evaluate(t1);
    let chord = p1 - p0;
    let len = chord.magnitude();
    if len <= tol {
        return None;
    }
    if matches!(curve, Curve::Line(_)) {
        return Some((p0, p1));
    }
    let dir = chord / len;
    let is_collinear = (1..=7).all(|i| {
        let t = t0 + (t1 - t0) * (i as f64 / 8.0);
        let p = curve.evaluate(t);
        let d = p - p0;
        let perp = d - dir * d.dot(dir);
        perp.magnitude() <= tol * (1.0 + len)
    });
    is_collinear.then_some((p0, p1))
}

/// Circumscribes three non-collinear points to find `(center, unit_normal, radius)`.
fn circle_from_three(p0: Point3, p1: Point3, p2: Point3) -> Option<(Point3, Vector3, f64)> {
    let v0 = p1 - p0;
    let v1 = p2 - p0;
    let n = v0.cross(v1);
    let det = n.magnitude2();
    if det <= 1.0e-20 {
        return None;
    }
    let a2 = v0.magnitude2();
    let ab = v0.dot(v1);
    let b2 = v1.magnitude2();
    let alpha = b2 * (a2 - ab) / (2.0 * det);
    let beta = a2 * (b2 - ab) / (2.0 * det);
    let center = p0 + v0 * alpha + v1 * beta;
    let radius = center.distance(p0);
    let axis = n.normalize();
    (radius.is_finite() && radius > 1.0e-9).then_some((center, axis, radius))
}

/// Detects whether a curve is a circular arc within `tol`.
fn is_circular_arc(curve: &Curve, tol: f64) -> Option<(Point3, Vector3, f64, f64)> {
    if matches!(curve, Curve::Line(_)) {
        return None;
    }
    let (t0, t1) = curve.range_tuple();
    let p0 = curve.evaluate(t0);
    let pm = curve.evaluate((t0 + t1) * 0.5);
    let p1 = curve.evaluate(t1);
    let (center, axis, radius) = circle_from_three(p0, pm, p1)?;

    // Verify intermediate points lie on the same circle and plane.
    let samples = 12usize;
    let scale = 1.0 + radius;
    let on_circle = (0..=samples).all(|i| {
        let t = t0 + (t1 - t0) * (i as f64 / samples as f64);
        let p = curve.evaluate(t);
        let off = p - center;
        let axial = off.dot(axis).abs();
        let radial_err = (off.magnitude() - radius).abs();
        axial <= tol * scale && radial_err <= tol * scale
    });
    if !on_circle {
        return None;
    }

    // Compute signed sweep angle along the arc using fine steps.
    let mut total_angle = 0.0;
    let mut prev_r = (p0 - center).normalize();
    for i in 1..=samples {
        let t = t0 + (t1 - t0) * (i as f64 / samples as f64);
        let cur_r = (curve.evaluate(t) - center).normalize();
        let sin_a = axis.dot(prev_r.cross(cur_r));
        let cos_a = prev_r.dot(cur_r).clamp(-1.0, 1.0);
        total_angle += sin_a.atan2(cos_a);
        prev_r = cur_r;
    }
    (total_angle.abs() > tol).then_some((center, axis, radius, total_angle))
}

/// Classifies each oriented edge of `path`.
pub(crate) fn classify_path_segments(
    path: &Wire,
    tol: f64,
) -> Result<Vec<PathSegmentKind>, ModelingError> {
    let mut out = Vec::with_capacity(path.len());
    for edge in path.edge_iter() {
        let curve = edge.oriented_curve();
        if let Some((start, end)) = is_straight_curve(&curve, tol) {
            out.push(PathSegmentKind::Line { start, end });
        } else if let Some((center, axis, _radius, angle)) = is_circular_arc(&curve, tol) {
            out.push(PathSegmentKind::CircularArc {
                center,
                axis,
                angle,
            });
        } else {
            out.push(PathSegmentKind::General);
        }
    }
    if out.is_empty() {
        return Err(ModelingError::EmptyPath);
    }
    Ok(out)
}

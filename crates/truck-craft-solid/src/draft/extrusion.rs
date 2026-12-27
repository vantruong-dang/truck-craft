//! Drafting of ruled faces whose rulings are parallel to the pull direction.
//!
//! Extruded B-spline and NURBS side walls are ruled along a constant vector.
//! When that vector is parallel to `pull_dir` the face can be drafted by
//! replacing every ruling with a line pivoted at the ruling's intersection
//! with the neutral plane and tilted by `angle_rad`. The drafted carrier is a
//! ruled B-spline surface fitted through the exact drafted boundary curves.

use truck_craft_geometry::prelude::*;
use truck_craft_modeling::{Face as ModelFace, Surface as ModelSurface};

use crate::direct_edit::SolidError;
use crate::direct_edit::geometry::SurfaceConstraint;

type SolidResult<T> = std::result::Result<T, SolidError>;

/// Parameter axis of a surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParamAxis {
    /// The first surface parameter.
    U,
    /// The second surface parameter.
    V,
}

/// Detected extrusion layout of a ruled face.
#[derive(Clone, Copy, Debug)]
struct RuledExtrusion {
    curve_axis: ParamAxis,
    curve_range: (f64, f64),
    ext_range: (f64, f64),
}

/// Number of samples used to fit the drafted boundary curves.
const DRAFT_SAMPLES: usize = 65;

/// Degree of the fitted drafted boundary curves.
const DRAFT_DEGREE: usize = 3;

fn surface_point(surface: &ModelSurface, axis: ParamAxis, curve: f64, ext: f64) -> Point3 {
    match axis {
        ParamAxis::U => surface.evaluate(curve, ext),
        ParamAxis::V => surface.evaluate(ext, curve),
    }
}

fn surface_normal(surface: &ModelSurface, axis: ParamAxis, curve: f64, ext: f64) -> Vector3 {
    match axis {
        ParamAxis::U => surface.normal(curve, ext),
        ParamAxis::V => surface.normal(ext, curve),
    }
}

fn param_range(surface: &ModelSurface) -> ((f64, f64), (f64, f64)) {
    let (u, v) = surface.try_range_tuple();
    (u.unwrap_or((0.0, 1.0)), v.unwrap_or((0.0, 1.0)))
}

fn detect_extrusion_axis(
    surface: &ModelSurface,
    ranges: ((f64, f64), (f64, f64)),
    curve_axis: ParamAxis,
    ext_range: (f64, f64),
    pull_unit: Vector3,
    scale: f64,
) -> Option<RuledExtrusion> {
    let curve_range = match curve_axis {
        ParamAxis::U => ranges.0,
        ParamAxis::V => ranges.1,
    };
    let ext_len = (ext_range.1 - ext_range.0).abs();
    if !(curve_range.0.is_finite()
        && curve_range.1.is_finite()
        && ext_len.is_finite()
        && ext_len > 1.0e-12)
    {
        return None;
    }
    let tol = scale.max(1.0) * 1.0e-6;
    let mut reference_height: Option<f64> = None;
    let mut worst_height = 0.0_f64;
    for index in 0..5 {
        let curve = curve_range.0 + (curve_range.1 - curve_range.0) * (index as f64 / 4.0);
        let p_lo = surface_point(surface, curve_axis, curve, ext_range.0);
        let p_hi = surface_point(surface, curve_axis, curve, ext_range.1);
        let delta = p_hi - p_lo;
        let length = delta.magnitude();
        if !length.is_finite() || length <= tol.abs() {
            return None;
        }
        let side = delta.cross(pull_unit).magnitude() / length;
        if !side.is_finite() || side > 1.0e-6 {
            return None;
        }
        let height = delta.dot(pull_unit);
        if !height.is_finite() || height.abs() <= tol.abs() {
            return None;
        }
        let reference = match reference_height {
            Some(value) => value,
            None => {
                reference_height = Some(height);
                height
            }
        };
        worst_height = worst_height.max((height - reference).abs());
        if worst_height > tol.abs() {
            return None;
        }
        for fraction in [0.25, 0.5, 0.75] {
            let ext = ext_range.0 + (ext_range.1 - ext_range.0) * fraction;
            let point = surface_point(surface, curve_axis, curve, ext);
            let relative = point - p_lo;
            let along = relative.dot(delta) / delta.magnitude2();
            let perpendicular = relative - delta * along;
            let distance = perpendicular.magnitude();
            if !distance.is_finite() || distance > tol {
                return None;
            }
        }
    }
    let mid_curve = 0.5 * (curve_range.0 + curve_range.1);
    let mid_ext = 0.5 * (ext_range.0 + ext_range.1);
    let normal = surface_normal(surface, curve_axis, mid_curve, mid_ext);
    if !normal.magnitude().is_finite() || normal.magnitude() <= 0.5 {
        return None;
    }
    let unit_normal = normal.normalize();
    let horizontal = unit_normal - pull_unit * unit_normal.dot(pull_unit);
    if horizontal.magnitude() <= 0.1 {
        return None;
    }
    Some(RuledExtrusion {
        curve_axis,
        curve_range,
        ext_range,
    })
}

fn detect_ruled_extrusion(
    surface: &ModelSurface,
    ranges: ((f64, f64), (f64, f64)),
    pull_unit: Vector3,
    scale: f64,
) -> SolidResult<RuledExtrusion> {
    let candidates: Vec<RuledExtrusion> = [
        detect_extrusion_axis(surface, ranges, ParamAxis::U, ranges.1, pull_unit, scale),
        detect_extrusion_axis(surface, ranges, ParamAxis::V, ranges.0, pull_unit, scale),
    ]
    .into_iter()
    .flatten()
    .collect();
    match candidates.as_slice() {
        [] => Err(SolidError::UnsupportedSurface(
            "draft_faces supports planar, coaxial cylindrical and pull-parallel ruled faces",
        )),
        [only] => Ok(*only),
        [_, _] => Err(SolidError::UnsupportedSurface(
            "draft face has an ambiguous ruling axis along pull_dir",
        )),
        _ => Err(SolidError::UnsupportedSurface(
            "draft_faces supports planar, coaxial cylindrical and pull-parallel ruled faces",
        )),
    }
}

fn interpolate_curve(points: &[Point3]) -> SolidResult<BsplineCurve<Point3>> {
    let count = points.len();
    if count < 2 {
        return Err(SolidError::InvalidOutput(
            "drafted boundary curve has too few samples",
        ));
    }
    let degree = DRAFT_DEGREE.min(count - 1);
    let params: Vec<f64> = (0..count)
        .map(|index| index as f64 / (count - 1) as f64)
        .collect();
    let mut knots = vec![0.0; degree + 1];
    let interior_count = count - degree - 1;
    for index in 1..=interior_count {
        let sum: f64 = params[index..index + degree].iter().sum();
        knots.push(sum / degree as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    let knot_vector = KnotVector::from(knots);
    let parameter_points: Vec<(f64, Point3)> =
        params.iter().copied().zip(points.iter().copied()).collect();
    BsplineCurve::try_interpolate(knot_vector, parameter_points)
        .map_err(|_| SolidError::IntersectionFailed("failed to fit drafted boundary curve"))
}

/// Drafts a ruled face whose rulings are parallel to `pull_unit`.
pub(crate) fn draft_extrusion_face(
    face: &ModelFace,
    pull_unit: Vector3,
    np_origin: Point3,
    np_normal: Vector3,
    angle_rad: f64,
    scale: f64,
) -> SolidResult<(ModelSurface, SurfaceConstraint)> {
    let surface = face.surface();
    let ranges = param_range(&surface);
    let extrusion = detect_ruled_extrusion(&surface, ranges, pull_unit, scale)?;
    let denom = pull_unit.dot(np_normal);
    if !denom.is_finite() || denom.abs() <= 1.0e-12 {
        return Err(SolidError::InvalidParameter(
            "neutral plane is parallel to the extrusion rulings",
        ));
    }
    let tan_a = angle_rad.tan();
    let orientation = if face.orientation() { 1.0 } else { -1.0 };
    let mid_ext = 0.5 * (extrusion.ext_range.0 + extrusion.ext_range.1);
    let mid_curve = 0.5 * (extrusion.curve_range.0 + extrusion.curve_range.1);
    let raw_normal = surface_normal(&surface, extrusion.curve_axis, mid_curve, mid_ext);
    if !raw_normal.magnitude().is_finite() || raw_normal.magnitude() <= 0.5 {
        return Err(SolidError::InvalidParameter(
            "drafted ruled face has a degenerate normal",
        ));
    }
    let outward_reference = raw_normal.normalize() * orientation;

    let mut lower_points = Vec::with_capacity(DRAFT_SAMPLES);
    let mut upper_points = Vec::with_capacity(DRAFT_SAMPLES);
    for index in 0..DRAFT_SAMPLES {
        let fraction = index as f64 / (DRAFT_SAMPLES - 1) as f64;
        let curve = extrusion.curve_range.0
            + (extrusion.curve_range.1 - extrusion.curve_range.0) * fraction;
        let lower = surface_point(&surface, extrusion.curve_axis, curve, extrusion.ext_range.0);
        let upper = surface_point(&surface, extrusion.curve_axis, curve, extrusion.ext_range.1);
        let normal = surface_normal(&surface, extrusion.curve_axis, curve, mid_ext);
        if !normal.magnitude().is_finite() || normal.magnitude() <= 0.5 {
            return Err(SolidError::InvalidParameter(
                "drafted ruled face has a degenerate normal",
            ));
        }
        let outward = normal.normalize() * orientation;
        let horizontal = outward - pull_unit * outward.dot(pull_unit);
        let horizontal_len = horizontal.magnitude();
        if !horizontal_len.is_finite() || horizontal_len <= 1.0e-6 {
            return Err(SolidError::InvalidParameter(
                "cannot draft a face whose normal is parallel to pull_dir",
            ));
        }
        let horizontal_outward = horizontal / horizontal_len;
        let pivot = lower + pull_unit * ((np_origin - lower).dot(np_normal) / denom);
        let height_lower = (lower - pivot).dot(pull_unit);
        let height_upper = (upper - pivot).dot(pull_unit);
        let direction = pull_unit - horizontal_outward * tan_a;
        lower_points.push(pivot + direction * height_lower);
        upper_points.push(pivot + direction * height_upper);
    }
    let lower_curve = interpolate_curve(&lower_points)?;
    let upper_curve = interpolate_curve(&upper_points)?;
    if lower_curve.control_points().len() != upper_curve.control_points().len() {
        return Err(SolidError::InvalidOutput(
            "drafted boundary curves have mismatched control counts",
        ));
    }
    let control_points: Vec<Vec<Point3>> = lower_curve
        .control_points()
        .iter()
        .zip(upper_curve.control_points().iter())
        .map(|(lower, upper)| vec![*lower, *upper])
        .collect();
    let u_knots = lower_curve.knot_vector().clone();
    let v_knots = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
    let mut built = BsplineSurface::try_new((u_knots, v_knots), control_points)
        .map_err(|_| SolidError::InvalidOutput("failed to build drafted ruled surface"))?;
    let probe = ModelSurface::BsplineSurface(built.clone());
    let probe_normal = probe.normal(0.5, 0.5);
    if !probe_normal.magnitude().is_finite() || probe_normal.magnitude() <= 0.5 {
        return Err(SolidError::InvalidOutput(
            "drafted ruled surface has a degenerate normal",
        ));
    }
    if probe_normal.normalize().dot(outward_reference) < 0.0 {
        built.invert();
    }
    let drafted = ModelSurface::BsplineSurface(built);
    let constraint = SurfaceConstraint::from_surface(&drafted);
    Ok((drafted, constraint))
}

//! Drafting of ruled faces whose rulings are parallel to the pull direction.
//!
//! Extruded B-spline and NURBS side walls are ruled along a constant vector.
//! When that vector is parallel to `pull_dir` the face can be drafted by
//! replacing every ruling with a line pivoted at the ruling's intersection
//! with the neutral plane and tilted by `angle_rad`. The drafted carrier is a
//! ruled B-spline surface fitted through the exact drafted boundary curves.
//! All sampling, tolerance checks, and pivot math run in the canonical frame
//! aligned with `pull_dir`.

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

/// Dimensionless local tolerance for ruling-parallelism checks.
const LOCAL_TOLERANCE: f64 = 1.0e-6;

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

fn normalize_direction(vector: Vector3) -> Option<Vector3> {
    let length = vector.magnitude();
    (length.is_finite() && length > 1.0e-15).then(|| vector / length)
}

fn world_dir_to_local(frame: &CanonicalFrame, world: Vector3) -> Option<Vector3> {
    normalize_direction(Vector3::new(
        frame.axis_x().dot(world),
        frame.axis_y().dot(world),
        frame.axis_z().dot(world),
    ))
}

fn local_point(frame: &CanonicalFrame, world: Point3) -> Point3 {
    frame.to_local_point(world).0
}

fn world_point(frame: &CanonicalFrame, local: Point3) -> Point3 {
    frame.to_world_point(LocalPoint(local))
}

fn detect_extrusion_axis(
    surface: &ModelSurface,
    ranges: ((f64, f64), (f64, f64)),
    curve_axis: ParamAxis,
    ext_range: (f64, f64),
    frame: &CanonicalFrame,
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
    let tol = LOCAL_TOLERANCE;
    let pull_axis = Vector3::unit_z();
    let mut reference_height: Option<f64> = None;
    let mut worst_height = 0.0_f64;
    for index in 0..5 {
        let curve = curve_range.0 + (curve_range.1 - curve_range.0) * (index as f64 / 4.0);
        let p_lo = local_point(
            frame,
            surface_point(surface, curve_axis, curve, ext_range.0),
        );
        let p_hi = local_point(
            frame,
            surface_point(surface, curve_axis, curve, ext_range.1),
        );
        let delta = p_hi - p_lo;
        let length = delta.magnitude();
        if !length.is_finite() || length <= tol {
            return None;
        }
        let side = delta.cross(pull_axis).magnitude() / length;
        if !side.is_finite() || side > LOCAL_TOLERANCE {
            return None;
        }
        let height = delta.dot(pull_axis);
        if !height.is_finite() || height.abs() <= tol {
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
        if worst_height > tol {
            return None;
        }
        for fraction in [0.25, 0.5, 0.75] {
            let ext = ext_range.0 + (ext_range.1 - ext_range.0) * fraction;
            let point = local_point(frame, surface_point(surface, curve_axis, curve, ext));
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
    let normal_magnitude = normal.magnitude();
    if !normal_magnitude.is_finite() || normal_magnitude <= 0.5 {
        return None;
    }
    let unit_normal = normal / normal_magnitude;
    let local_normal = world_dir_to_local(frame, unit_normal)?;
    let horizontal = local_normal - pull_axis * local_normal.dot(pull_axis);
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
    frame: &CanonicalFrame,
) -> SolidResult<RuledExtrusion> {
    let candidates: Vec<RuledExtrusion> = [
        detect_extrusion_axis(surface, ranges, ParamAxis::U, ranges.1, frame),
        detect_extrusion_axis(surface, ranges, ParamAxis::V, ranges.0, frame),
    ]
    .into_iter()
    .flatten()
    .collect();
    match candidates.as_slice() {
        [] => Err(SolidError::UnsupportedSurface(
            "draft_faces rejects doubly curved or non-pull-parallel ruled faces",
        )),
        [only] => Ok(*only),
        [_, _] => Err(SolidError::UnsupportedSurface(
            "draft face has an ambiguous ruling axis along pull_dir",
        )),
        _ => Err(SolidError::UnsupportedSurface(
            "draft_faces rejects doubly curved or non-pull-parallel ruled faces",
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

// INVARIANT (WHY): Pull-parallel ruled faces are drafted in the canonical
// frame by pivoting each ruling at its intersection with the neutral plane and
// tilting it by `angle_rad` along the lateral outward normal; fitting the
// exact drafted boundaries as a ruled B-spline preserves the face trim. The
// canonical frame keeps the result invariant under SE(3) and scaling. Guarded
// by the parameter, SE(3), and scale tests in `stage2g_1b_audit_and_draft`.
pub(crate) fn draft_extrusion_face(
    face: &ModelFace,
    frame: &CanonicalFrame,
    np_normal: Vector3,
    angle_rad: f64,
) -> SolidResult<(ModelSurface, SurfaceConstraint)> {
    let surface = face.surface();
    let ranges = param_range(&surface);
    let extrusion = detect_ruled_extrusion(&surface, ranges, frame)?;
    let plane_normal_local = world_dir_to_local(frame, np_normal).ok_or(
        SolidError::InvalidParameter("neutral plane has a degenerate normal"),
    )?;
    let pull_axis = Vector3::unit_z();
    let denom = pull_axis.dot(plane_normal_local);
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
    let reference_magnitude = raw_normal.magnitude();
    if !reference_magnitude.is_finite() || reference_magnitude <= 0.5 {
        return Err(SolidError::InvalidParameter(
            "drafted ruled face has a degenerate normal",
        ));
    }
    let outward_reference = (raw_normal / reference_magnitude) * orientation;

    let mut lower_points = Vec::with_capacity(DRAFT_SAMPLES);
    let mut upper_points = Vec::with_capacity(DRAFT_SAMPLES);
    for index in 0..DRAFT_SAMPLES {
        let fraction = index as f64 / (DRAFT_SAMPLES - 1) as f64;
        let curve = extrusion.curve_range.0
            + (extrusion.curve_range.1 - extrusion.curve_range.0) * fraction;
        let lower = local_point(
            frame,
            surface_point(&surface, extrusion.curve_axis, curve, extrusion.ext_range.0),
        );
        let upper = local_point(
            frame,
            surface_point(&surface, extrusion.curve_axis, curve, extrusion.ext_range.1),
        );
        let normal = surface_normal(&surface, extrusion.curve_axis, curve, mid_ext);
        let normal_magnitude = normal.magnitude();
        if !normal_magnitude.is_finite() || normal_magnitude <= 0.5 {
            return Err(SolidError::InvalidParameter(
                "drafted ruled face has a degenerate normal",
            ));
        }
        let unit_normal = normal / normal_magnitude;
        let normal_local = world_dir_to_local(frame, unit_normal).ok_or(
            SolidError::InvalidParameter("drafted ruled face has a degenerate normal"),
        )?;
        let outward = normal_local * orientation;
        let horizontal = outward - pull_axis * outward.dot(pull_axis);
        let horizontal_len = horizontal.magnitude();
        if !horizontal_len.is_finite() || horizontal_len <= LOCAL_TOLERANCE {
            return Err(SolidError::InvalidParameter(
                "cannot draft a face whose normal is parallel to pull_dir",
            ));
        }
        let horizontal_outward = horizontal / horizontal_len;
        let height_to_plane = -(lower.to_vec().dot(plane_normal_local)) / denom;
        let pivot = lower + pull_axis * height_to_plane;
        let height_lower = (lower - pivot).dot(pull_axis);
        let height_upper = (upper - pivot).dot(pull_axis);
        let direction = pull_axis - horizontal_outward * tan_a;
        lower_points.push(world_point(frame, pivot + direction * height_lower));
        upper_points.push(world_point(frame, pivot + direction * height_upper));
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

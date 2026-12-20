//! Independent Red-Team scoring adapter for `monstertruck_geometry::nurbs_ssi`.

use crate::SsiCaseRecord;
use monstertruck_geometry::{
    nurbs_ssi::{
        GeneralSurfacePatch, NurbsIntersection, SsiSurfaceSource, SurfaceDomain,
        intersect_surface_patches,
    },
    prelude::{
        BsplineSurface, InnerSpace, KnotVector, MetricSpace, ParametricSurface, Plane, Point2,
        Point3, Sphere, Torus, Vector3, Vector4,
    },
};
use serde_json::Value;

/// Scores one SSI corpus case through `monstertruck_geometry::nurbs_ssi`.
pub(super) fn score_case(id: &str, family: &str, case: &Value) -> SsiCaseRecord {
    let Some(surfaces) = case.get("surfaces").and_then(Value::as_array) else {
        return record(
            id,
            family,
            "fail",
            (0, 0, None, None),
            "case is missing a `surfaces` array".to_owned(),
        );
    };
    if surfaces.len() != 2 {
        return record(
            id,
            family,
            "skip",
            (0, 0, None, None),
            format!("expected 2 surfaces, found {}", surfaces.len()),
        );
    }
    let patch_a = match parse_surface(&surfaces[0]) {
        Ok(patch) => patch,
        Err(reason) => {
            return record(
                id,
                family,
                "skip",
                (0, 0, None, None),
                format!("surface 0 unsupported by NURBS SSI adapter: {reason}"),
            );
        }
    };
    let patch_b = match parse_surface(&surfaces[1]) {
        Ok(patch) => patch,
        Err(reason) => {
            return record(
                id,
                family,
                "skip",
                (0, 0, None, None),
                format!("surface 1 unsupported by NURBS SSI adapter: {reason}"),
            );
        }
    };
    let coverage_tolerance = case.get("cov_tol").and_then(Value::as_f64);
    let solver_tolerance = coverage_tolerance
        .filter(|value| value.is_finite() && *value > 0.0)
        .map_or(1.0e-7, |value| value.min(1.0e-7));
    match intersect_surface_patches(&patch_a, &patch_b, solver_tolerance) {
        Ok(result) => compare_truth(id, family, case, &patch_a, &patch_b, result),
        Err(error) => record(
            id,
            family,
            "fail",
            (0, 0, None, coverage_tolerance),
            format!("nurbs_ssi returned error: {error}"),
        ),
    }
}

fn parse_surface(surface: &Value) -> Result<GeneralSurfacePatch, String> {
    let kind = surface
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing surface `type`".to_owned())?;
    match kind {
        "nurbs" => parse_nurbs(surface),
        "plane" => parse_plane(surface),
        "cylinder" => parse_cylinder(surface),
        "sphere" => parse_sphere(surface),
        "torus" => parse_torus(surface),
        other => Err(format!("unknown surface type `{other}`")),
    }
}

fn parse_nurbs(surface: &Value) -> Result<GeneralSurfacePatch, String> {
    let knots_u = number_array(surface, "knots_u")?;
    let knots_v = number_array(surface, "knots_v")?;
    let nu = index_field(surface, "nu")?;
    let nv = index_field(surface, "nv")?;
    let points = surface
        .get("points")
        .and_then(Value::as_array)
        .ok_or_else(|| "NURBS missing `points`".to_owned())?;
    if points.len() != nu.saturating_mul(nv) {
        return Err(format!(
            "NURBS control point count {} != {nu}*{nv}",
            points.len()
        ));
    }
    let weights = match surface.get("weights") {
        Some(value) => {
            let list = value
                .as_array()
                .ok_or_else(|| "NURBS `weights` is not an array".to_owned())?;
            if list.len() != points.len() {
                return Err(format!(
                    "NURBS weight count {} != control point count {}",
                    list.len(),
                    points.len()
                ));
            }
            let parsed = list
                .iter()
                .map(|entry| {
                    let weight = entry
                        .as_f64()
                        .ok_or_else(|| "NURBS weight is not a finite number".to_owned())?;
                    if !weight.is_finite() || weight <= 0.0 {
                        return Err(format!("NURBS weight {weight} must be finite and positive"));
                    }
                    Ok(weight)
                })
                .collect::<Result<Vec<_>, String>>()?;
            Some(parsed)
        }
        None => None,
    };
    let rows = (0..nu)
        .map(|row_index| {
            (0..nv)
                .map(|column_index| {
                    let flat = row_index * nv + column_index;
                    let position = point(&points[flat])
                        .ok_or_else(|| format!("invalid NURBS control point at index {flat}"))?;
                    let weight = weights.as_ref().map_or(1.0, |list| list[flat]);
                    Ok(Vector4::new(
                        position.x * weight,
                        position.y * weight,
                        position.z * weight,
                        weight,
                    ))
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .collect::<Result<Vec<_>, String>>()?;
    let knot_u = KnotVector::try_from(knots_u)
        .map_err(|error| format!("invalid NURBS `knots_u`: {error}"))?;
    let knot_v = KnotVector::try_from(knots_v)
        .map_err(|error| format!("invalid NURBS `knots_v`: {error}"))?;
    let bspline = BsplineSurface::try_new((knot_u, knot_v), rows)
        .map_err(|error| format!("invalid B-spline surface: {error}"))?;
    let domain = SurfaceDomain::full(&bspline)
        .map_err(|error| format!("invalid full NURBS domain: {error}"))?;
    GeneralSurfacePatch::new(bspline, domain)
        .map_err(|error| format!("could not build NURBS patch: {error}"))
}

fn parse_plane(surface: &Value) -> Result<GeneralSurfacePatch, String> {
    let origin = required_point(surface, "origin")?;
    let x_axis = required_vector(surface, "xaxis")?;
    let y_axis = required_vector(surface, "yaxis")?;
    let (u0, u1) = required_pair(surface, "u")?;
    let (v0, v1) = required_pair(surface, "v")?;
    let plane = Plane::new(origin, origin + x_axis, origin + y_axis);
    let domain = SurfaceDomain::new(u0, u1, v0, v1)
        .map_err(|error| format!("invalid plane domain: {error}"))?;
    plane
        .to_ssi_patch(domain)
        .map_err(|error| format!("could not build plane patch: {error}"))
}

fn parse_cylinder(surface: &Value) -> Result<GeneralSurfacePatch, String> {
    let origin = required_point(surface, "origin")?;
    let x_raw = required_vector(surface, "xaxis")?;
    let y_hint = required_vector(surface, "yaxis")?;
    if x_raw.magnitude2() <= 1.0e-24 {
        return Err("cylinder `xaxis` is degenerate".to_owned());
    }
    let x_axis = x_raw.normalize();
    let axis_raw = x_axis.cross(y_hint);
    if axis_raw.magnitude2() <= 1.0e-24 {
        return Err("cylinder frame is degenerate".to_owned());
    }
    let axis = axis_raw.normalize();
    let y_axis = axis.cross(x_axis).normalize();
    let radius = required_positive_number(surface, "radius")?;
    let (angle0, angle1) = required_pair(surface, "angle")?;
    let (h0, h1) = required_pair(surface, "height")?;
    if angle1 <= angle0 || h1 <= h0 {
        return Err("cylinder trim interval is empty".to_owned());
    }
    let weight = std::f64::consts::FRAC_1_SQRT_2;
    let circle = [
        (1.0, 0.0, 1.0),
        (1.0, 1.0, weight),
        (0.0, 1.0, 1.0),
        (-1.0, 1.0, weight),
        (-1.0, 0.0, 1.0),
        (-1.0, -1.0, weight),
        (0.0, -1.0, 1.0),
        (1.0, -1.0, weight),
        (1.0, 0.0, 1.0),
    ];
    let rows = circle
        .iter()
        .map(|&(cos_a, sin_a, w)| {
            let radial = x_axis * (radius * cos_a) + y_axis * (radius * sin_a);
            let base = origin + radial;
            [base + axis * h0, base + axis * h1]
                .into_iter()
                .map(|p| Vector4::new(p.x * w, p.y * w, p.z * w, w))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let knot_u = KnotVector::from(vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ]);
    let knot_v = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
    let bspline = BsplineSurface::try_new((knot_u, knot_v), rows)
        .map_err(|error| format!("invalid rational cylinder surface: {error}"))?;
    let domain = SurfaceDomain::new(angle0 / 360.0, angle1 / 360.0, 0.0, 1.0)
        .map_err(|error| format!("invalid cylinder domain: {error}"))?;
    GeneralSurfacePatch::new(bspline, domain)
        .map_err(|error| format!("could not build cylinder patch: {error}"))
}

fn parse_sphere(surface: &Value) -> Result<GeneralSurfacePatch, String> {
    assert_canonical_frame(surface, "sphere")?;
    let center = required_point(surface, "center")?;
    let radius = required_positive_number(surface, "radius")?;
    let (lon0, lon1) = required_pair(surface, "lon")?;
    let (lat0, lat1) = required_pair(surface, "lat")?;
    let sphere = Sphere::new(center, radius);
    let domain = SurfaceDomain::new(
        (90.0 - lat1) / 180.0,
        (90.0 - lat0) / 180.0,
        lon0 / 360.0,
        lon1 / 360.0,
    )
    .map_err(|error| format!("invalid sphere domain: {error}"))?;
    sphere
        .to_ssi_patch(domain)
        .map_err(|error| format!("could not build sphere patch: {error}"))
}

fn parse_torus(surface: &Value) -> Result<GeneralSurfacePatch, String> {
    assert_canonical_frame(surface, "torus")?;
    if let Some((major0, major1)) = surface.get("major").and_then(number_pair)
        && ((major0 - 0.0).abs() > 1.0e-12 || (major1 - 360.0).abs() > 1.0e-12)
    {
        return Err(format!(
            "trimmed torus major range [{major0}, {major1}] is unsupported"
        ));
    }
    if let Some((minor0, minor1)) = surface.get("minor").and_then(number_pair)
        && ((minor0 - 0.0).abs() > 1.0e-12 || (minor1 - 360.0).abs() > 1.0e-12)
    {
        return Err(format!(
            "trimmed torus minor range [{minor0}, {minor1}] is unsupported"
        ));
    }
    let center = required_point(surface, "center")?;
    let major = required_positive_number(surface, "R")?;
    let minor = required_positive_number(surface, "r")?;
    let torus = Torus::new(center, major, minor);
    let full = SurfaceDomain::new(0.0, 1.0, 0.0, 1.0)
        .map_err(|error| format!("invalid torus domain: {error}"))?;
    torus
        .to_ssi_patch(full)
        .map_err(|error| format!("could not build torus patch: {error}"))
}

fn assert_canonical_frame(surface: &Value, label: &str) -> Result<(), String> {
    if let Some(x_axis) = surface.get("xaxis").and_then(vector)
        && (x_axis - Vector3::unit_x()).magnitude() > 1.0e-12
    {
        return Err(format!(
            "non-canonical {label} xaxis {:?} is unsupported",
            x_axis
        ));
    }
    if let Some(y_axis) = surface.get("yaxis").and_then(vector)
        && (y_axis - Vector3::unit_y()).magnitude() > 1.0e-12
    {
        return Err(format!(
            "non-canonical {label} yaxis {:?} is unsupported",
            y_axis
        ));
    }
    Ok(())
}

fn compare_truth(
    id: &str,
    family: &str,
    case: &Value,
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    result: NurbsIntersection,
) -> SsiCaseRecord {
    let expected = case.get("expected").unwrap_or(&Value::Null);
    let branches = expected
        .get("branches")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let expected_closed = branches
        .iter()
        .filter(|branch| branch.get("closed").and_then(Value::as_bool) == Some(true))
        .count();
    let actual_closed = result
        .branches
        .iter()
        .filter(|branch| branch.closed)
        .count();
    let expected_singular = expected
        .get("singular_points")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let expected_isolated = expected
        .get("isolated_points")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let tolerance = case.get("cov_tol").and_then(Value::as_f64);
    let expected_points = branches
        .iter()
        .flat_map(|branch| {
            branch
                .get("points")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .chain(
            ["singular_points", "isolated_points"]
                .iter()
                .filter_map(|name| expected.get(name).and_then(Value::as_array))
                .flatten(),
        )
        .filter_map(point)
        .collect::<Vec<_>>();
    let segments = result
        .branches
        .iter()
        .flat_map(|branch| {
            let mut branch_segments = branch
                .points
                .windows(2)
                .map(|pair| (pair[0], pair[1]))
                .collect::<Vec<_>>();
            if branch.closed
                && let (Some(first), Some(last)) = (branch.points.first(), branch.points.last())
            {
                branch_segments.push((*last, *first));
            }
            branch_segments
        })
        .chain(
            result
                .singular_points
                .iter()
                .map(|entry| (entry.point, entry.point)),
        )
        .chain(
            result
                .isolated_points
                .iter()
                .map(|entry| (entry.point, entry.point)),
        )
        .collect::<Vec<_>>();
    let max_deviation = if expected_points.is_empty() {
        None
    } else if segments.is_empty() {
        Some(f64::INFINITY)
    } else {
        expected_points
            .iter()
            .map(|truth| {
                segments
                    .iter()
                    .map(|(start, end)| point_segment_distance(*truth, *start, *end))
                    .fold(f64::INFINITY, f64::min)
            })
            .reduce(f64::max)
    };
    let (all_finite, max_surface_residual, max_uv_overflow) =
        measure_sample_residuals(patch_a, patch_b, &result);
    let topology_matches = branches.len() == result.branches.len()
        && expected_closed == actual_closed
        && expected_singular == result.singular_points.len()
        && expected_isolated == result.isolated_points.len();
    let geometry_matches = match (max_deviation, tolerance) {
        (Some(deviation), Some(tol)) => deviation.is_finite() && deviation <= tol,
        (None, _) => expected_points.is_empty() && segments.is_empty(),
        _ => false,
    };
    let pcurve_gap = measure_pcurve_gap(patch_a, patch_b, &result);
    let pcurve_matches =
        pcurve_gap.is_finite() && tolerance.is_some_and(|value| pcurve_gap <= value);
    let passed = topology_matches && geometry_matches && all_finite && pcurve_matches;
    let detail = if passed {
        format!(
            "nurbs_ssi match; exp=({},cl={},sg={},iso={}) got=({},cl={},sg={},iso={}); coinc={}; surf_res={max_surface_residual:.3e}; pcurve_gap={pcurve_gap:.3e}; uv_ovf={max_uv_overflow:.3e}",
            branches.len(),
            expected_closed,
            expected_singular,
            expected_isolated,
            result.branches.len(),
            actual_closed,
            result.singular_points.len(),
            result.isolated_points.len(),
            result.has_coincident_region,
        )
    } else {
        format!(
            "topology_match={topology_matches}; geometry_match={geometry_matches}; pcurve_match={pcurve_matches}; all_finite={all_finite}; exp=({},cl={},sg={},iso={}) got=({},cl={},sg={},iso={}); coinc={}; surf_res={max_surface_residual:.3e}; pcurve_gap={pcurve_gap:.3e}; uv_ovf={max_uv_overflow:.3e}",
            branches.len(),
            expected_closed,
            expected_singular,
            expected_isolated,
            result.branches.len(),
            actual_closed,
            result.singular_points.len(),
            result.isolated_points.len(),
            result.has_coincident_region,
        )
    };
    let mut scored = record(
        id,
        family,
        if passed { "pass" } else { "fail" },
        (
            branches.len(),
            result.branches.len(),
            max_deviation,
            tolerance,
        ),
        detail,
    );
    scored.max_pcurve_gap = pcurve_gap.is_finite().then_some(pcurve_gap);
    scored
}

fn measure_pcurve_gap(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    result: &NurbsIntersection,
) -> f64 {
    let branch_gaps = result.branches.iter().flat_map(|branch| {
        branch
            .uv_a
            .iter()
            .zip(&branch.uv_b)
            .filter_map(|(&uv_a, &uv_b)| {
                Some(
                    eval_patch_checked(patch_a, uv_a)?.distance(eval_patch_checked(patch_b, uv_b)?),
                )
            })
    });
    let singular_gaps = result.singular_points.iter().filter_map(|entry| {
        Some(
            eval_patch_checked(patch_a, entry.uv_a)?
                .distance(eval_patch_checked(patch_b, entry.uv_b)?),
        )
    });
    let isolated_gaps = result.isolated_points.iter().filter_map(|entry| {
        Some(
            eval_patch_checked(patch_a, entry.uv_a)?
                .distance(eval_patch_checked(patch_b, entry.uv_b)?),
        )
    });
    branch_gaps
        .chain(singular_gaps)
        .chain(isolated_gaps)
        .fold(0.0_f64, f64::max)
}

fn measure_sample_residuals(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    result: &NurbsIntersection,
) -> (bool, f64, f64) {
    let mut all_finite = true;
    let mut max_residual = 0.0_f64;
    let mut max_uv_overflow = 0.0_f64;
    let domain_a = patch_a.domain();
    let domain_b = patch_b.domain();
    let mut inspect = |point: Point3, uv_a: Point2, uv_b: Point2| {
        if !point.x.is_finite()
            || !point.y.is_finite()
            || !point.z.is_finite()
            || !uv_a.x.is_finite()
            || !uv_a.y.is_finite()
            || !uv_b.x.is_finite()
            || !uv_b.y.is_finite()
        {
            all_finite = false;
            return;
        }
        let overflow_a = uv_overflow(domain_a, uv_a.x, uv_a.y);
        let overflow_b = uv_overflow(domain_b, uv_b.x, uv_b.y);
        max_uv_overflow = max_uv_overflow.max(overflow_a).max(overflow_b);
        let Some(pa) = eval_patch_checked(patch_a, uv_a) else {
            all_finite = false;
            return;
        };
        let Some(pb) = eval_patch_checked(patch_b, uv_b) else {
            all_finite = false;
            return;
        };
        max_residual = max_residual.max(point.distance(pa)).max(point.distance(pb));
    };
    for branch in &result.branches {
        for ((&point, &uv_a), &uv_b) in branch
            .points
            .iter()
            .zip(branch.uv_a.iter())
            .zip(branch.uv_b.iter())
        {
            inspect(point, uv_a, uv_b);
        }
    }
    for entry in &result.singular_points {
        inspect(entry.point, entry.uv_a, entry.uv_b);
    }
    for entry in &result.isolated_points {
        inspect(entry.point, entry.uv_a, entry.uv_b);
    }
    (all_finite, max_residual, max_uv_overflow)
}

fn eval_patch_checked(patch: &GeneralSurfacePatch, uv: Point2) -> Option<Point3> {
    let surface = patch.surface();
    let ku = surface.knot_vector_u();
    let kv = surface.knot_vector_v();
    if ku.is_empty() || kv.is_empty() {
        return None;
    }
    let u = uv.x.clamp(ku[0], ku[ku.len() - 1]);
    let v = uv.y.clamp(kv[0], kv[kv.len() - 1]);
    project_homogeneous(surface.subs(u, v))
}

fn project_homogeneous(value: Vector4) -> Option<Point3> {
    if !value.w.is_finite() || value.w.abs() <= 1.0e-15 {
        return None;
    }
    let point = Point3::new(value.x / value.w, value.y / value.w, value.z / value.w);
    (point.x.is_finite() && point.y.is_finite() && point.z.is_finite()).then_some(point)
}

fn uv_overflow(domain: SurfaceDomain, u: f64, v: f64) -> f64 {
    let du = (domain.u.0 - u).max(u - domain.u.1).max(0.0);
    let dv = (domain.v.0 - v).max(v - domain.v.1).max(0.0);
    du.max(dv)
}

fn point_segment_distance(point: Point3, start: Point3, end: Point3) -> f64 {
    let direction = end - start;
    let length_squared = direction.magnitude2();
    let parameter = if length_squared > 0.0 {
        ((point - start).dot(direction) / length_squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (point - (start + direction * parameter)).magnitude()
}

fn number_array(object: &Value, key: &str) -> Result<Vec<f64>, String> {
    object
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array `{key}`"))?
        .iter()
        .map(|entry| {
            entry
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| format!("non-finite entry in `{key}`"))
        })
        .collect()
}

fn index_field(object: &Value, key: &str) -> Result<usize, String> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("invalid index field `{key}`"))
}

fn required_positive_number(object: &Value, key: &str) -> Result<f64, String> {
    let value = object
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("missing numeric field `{key}`"))?;
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("field `{key}` must be finite and positive"))
    }
}

fn required_pair(object: &Value, key: &str) -> Result<(f64, f64), String> {
    object
        .get(key)
        .and_then(number_pair)
        .filter(|(low, high)| low.is_finite() && high.is_finite() && high > low)
        .ok_or_else(|| format!("missing or invalid interval `{key}`"))
}

fn required_point(object: &Value, key: &str) -> Result<Point3, String> {
    object
        .get(key)
        .and_then(point)
        .filter(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite())
        .ok_or_else(|| format!("missing or invalid point `{key}`"))
}

fn required_vector(object: &Value, key: &str) -> Result<Vector3, String> {
    object
        .get(key)
        .and_then(vector)
        .filter(|v| v.x.is_finite() && v.y.is_finite() && v.z.is_finite())
        .ok_or_else(|| format!("missing or invalid vector `{key}`"))
}

fn number_pair(value: &Value) -> Option<(f64, f64)> {
    let values = value.as_array()?;
    Some((values.first()?.as_f64()?, values.get(1)?.as_f64()?))
}

fn point(value: &Value) -> Option<Point3> {
    let values = value.as_array()?;
    Some(Point3::new(
        values.first()?.as_f64()?,
        values.get(1)?.as_f64()?,
        values.get(2)?.as_f64()?,
    ))
}

fn vector(value: &Value) -> Option<Vector3> {
    let values = value.as_array()?;
    Some(Vector3::new(
        values.first()?.as_f64()?,
        values.get(1)?.as_f64()?,
        values.get(2)?.as_f64()?,
    ))
}

fn record(
    id: &str,
    family: &str,
    outcome: &str,
    measurements: (usize, usize, Option<f64>, Option<f64>),
    detail: String,
) -> SsiCaseRecord {
    let (expected_branches, actual_branches, max_truth_deviation, coverage_tolerance) =
        measurements;
    SsiCaseRecord {
        id: id.to_owned(),
        family: family.to_owned(),
        outcome: outcome.to_owned(),
        expected_branches,
        actual_branches,
        max_truth_deviation,
        coverage_tolerance,
        max_pcurve_gap: None,
        detail,
    }
}

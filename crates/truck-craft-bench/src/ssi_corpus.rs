//! Direct `analytic_ssi` scoring for supported canonical corpus surface pairs.

use crate::SsiCaseRecord;
use monstertruck_geometry::{
    analytic_ssi::{AnalyticIntersection, CanonicalSurface, Cylinder, intersect_canonical},
    prelude::{InnerSpace, Plane, Point3, Sphere, Vector3},
};
use serde_json::Value;
use std::{fs, path::Path};

pub(super) fn run() -> Vec<SsiCaseRecord> {
    let data = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("corpus")
        .join("ssi-corpus")
        .join("cases")
        .join("data");
    let Ok(entries) = fs::read_dir(data) else {
        return Vec::new();
    };
    let mut paths: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        })
        .collect();
    paths.sort();
    paths.iter().map(|path| score_case(path)).collect()
}

fn score_case(path: &Path) -> SsiCaseRecord {
    let fallback_id = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("unknown")
        .to_owned();
    let source = match fs::read_to_string(path) {
        Ok(source) => source,
        Err(error) => {
            return record(
                fallback_id,
                "unknown",
                "fail",
                (0, 0, None, None),
                error.to_string(),
            );
        }
    };
    let case: Value = match serde_json::from_str(&source) {
        Ok(case) => case,
        Err(error) => {
            return record(
                fallback_id,
                "unknown",
                "fail",
                (0, 0, None, None),
                error.to_string(),
            );
        }
    };
    let id = case
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or(&fallback_id)
        .to_owned();
    let surfaces = case.get("surfaces").and_then(Value::as_array);
    let pair = surfaces
        .and_then(|surfaces| (surfaces.len() == 2).then_some(surfaces))
        .and_then(|surfaces| {
            Some((
                canonical_surface(&surfaces[0])?,
                canonical_surface(&surfaces[1])?,
            ))
        });
    let family = family(&case);
    match pair {
        Some((a, b)) => match intersect_canonical(a, b) {
            Some(result) => compare_truth(&id, family, &case, result),
            None => record(
                id,
                family,
                "skip",
                (0, 0, None, None),
                "analytic pair is unsupported".to_owned(),
            ),
        },
        None => record(
            id,
            family,
            "skip",
            (0, 0, None, None),
            "surface pair is outside the plane/cylinder/sphere adapter".to_owned(),
        ),
    }
}

fn canonical_surface(surface: &Value) -> Option<CanonicalSurface> {
    let kind = surface.get("type")?.as_str()?;
    match kind {
        "plane" => {
            let origin = point(surface.get("origin")?)?;
            let u = vector(surface.get("xaxis")?)?;
            let v = vector(surface.get("yaxis")?)?;
            Some(CanonicalSurface::Plane(Plane::new(
                origin,
                origin + u,
                origin + v,
            )))
        }
        "cylinder" => {
            let origin = point(surface.get("origin")?)?;
            let xaxis = vector(surface.get("xaxis")?)?;
            let yaxis = vector(surface.get("yaxis")?)?;
            let radius = surface.get("radius")?.as_f64()?;
            let cylinder = Cylinder::new(origin, xaxis.cross(yaxis), radius)?;
            Some(CanonicalSurface::Cylinder(cylinder))
        }
        "sphere" => Some(CanonicalSurface::Sphere(Sphere::new(
            point(surface.get("center")?)?,
            surface.get("radius")?.as_f64()?,
        ))),
        _ => None,
    }
}

fn compare_truth(
    id: &str,
    family: &str,
    case: &Value,
    result: AnalyticIntersection,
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
    let expected_singular: usize = ["singular_points", "isolated_points"]
        .iter()
        .filter_map(|name| expected.get(name).and_then(Value::as_array))
        .map(Vec::len)
        .sum();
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
    let actual_points = result
        .branches
        .iter()
        .flat_map(|branch| {
            let segments = branch.points.windows(2).map(|pair| (pair[0], pair[1]));
            if branch.closed {
                segments
                    .chain(
                        branch
                            .points
                            .first()
                            .zip(branch.points.last())
                            .map(|(first, last)| (*last, *first)),
                    )
                    .collect::<Vec<_>>()
            } else {
                segments.collect::<Vec<_>>()
            }
        })
        .chain(result.singular_points.iter().map(|point| (*point, *point)))
        .collect::<Vec<_>>();
    let max_deviation = expected_points
        .iter()
        .map(|truth| {
            actual_points
                .iter()
                .map(|(start, end)| point_segment_distance(*truth, *start, *end))
                .fold(f64::INFINITY, f64::min)
        })
        .reduce(f64::max);
    let topology_matches = branches.len() == result.branches.len()
        && expected_closed == actual_closed
        && expected_singular == result.singular_points.len();
    let geometry_matches = match (max_deviation, tolerance) {
        (Some(deviation), Some(tolerance)) => deviation.is_finite() && deviation <= tolerance,
        (None, _) => expected_points.is_empty() && actual_points.is_empty(),
        _ => false,
    };
    let passed = topology_matches && geometry_matches;
    let detail = if passed {
        "analytic branches match corpus topology and sampled truth".to_owned()
    } else {
        format!(
            "topology_match={topology_matches}; geometry_match={geometry_matches}; expected_closed={expected_closed}; actual_closed={actual_closed}; expected_singular={expected_singular}; actual_singular={}",
            result.singular_points.len()
        )
    };
    record(
        id.to_owned(),
        family,
        if passed { "pass" } else { "fail" },
        (
            branches.len(),
            result.branches.len(),
            max_deviation,
            tolerance,
        ),
        detail,
    )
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

fn family(case: &Value) -> &'static str {
    let id = case.get("id").and_then(Value::as_str).unwrap_or_default();
    let has_nurbs = case
        .get("surfaces")
        .and_then(Value::as_array)
        .is_some_and(|surfaces| {
            surfaces
                .iter()
                .any(|surface| surface.get("type").and_then(Value::as_str) == Some("nurbs"))
        });
    if id.starts_with("y23_") || has_nurbs {
        "nurbs_y23"
    } else if case
        .get("surfaces")
        .and_then(Value::as_array)
        .is_some_and(|surfaces| {
            surfaces.iter().all(|surface| {
                matches!(
                    surface.get("type").and_then(Value::as_str),
                    Some("plane" | "cylinder" | "sphere")
                )
            })
        })
    {
        "analytic"
    } else {
        "other_analytic"
    }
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
    id: String,
    family: &str,
    outcome: &str,
    measurements: (usize, usize, Option<f64>, Option<f64>),
    detail: String,
) -> SsiCaseRecord {
    let (expected_branches, actual_branches, max_truth_deviation, coverage_tolerance) =
        measurements;
    SsiCaseRecord {
        id,
        family: family.to_owned(),
        outcome: outcome.to_owned(),
        expected_branches,
        actual_branches,
        max_truth_deviation,
        coverage_tolerance,
        detail,
    }
}

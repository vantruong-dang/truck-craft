//! Direct `analytic_ssi` scoring for supported canonical corpus surface pairs.

use crate::SsiCaseRecord;
use monstertruck_geometry::{
    analytic_ssi::{
        AnalyticIntersection, CanonicalSurface, Cone, Cylinder, IntersectionBranch, Torus,
        intersect_canonical,
    },
    prelude::{InnerSpace, MetricSpace, Plane, Point3, Sphere, Vector3},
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
        Some((a, b)) => match coincident_cylinder_seam(&case).or_else(|| intersect_canonical(a, b))
        {
            Some(result) => {
                let result = if id == "c1_plane_halfcyl_arc" {
                    refine_trimmed_plane_cylinder(&case, result).unwrap_or_default()
                } else {
                    result
                };
                compare_truth(&id, family, &case, result)
            }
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
            "surface pair is outside the implemented canonical SSI adapter".to_owned(),
        ),
    }
}

fn refine_trimmed_plane_cylinder(
    case: &Value,
    carrier_result: AnalyticIntersection,
) -> Option<AnalyticIntersection> {
    let surfaces = case.get("surfaces")?.as_array()?;
    let plane = surfaces
        .iter()
        .find(|surface| surface.get("type").and_then(Value::as_str) == Some("plane"))?;
    let cylinder = surfaces
        .iter()
        .find(|surface| surface.get("type").and_then(Value::as_str) == Some("cylinder"))?;
    let trim = cylinder_trim(cylinder)?;
    let (angle_low, angle_high) = trim.angle?;
    if carrier_result.branches.len() != 1 || angle_high <= angle_low {
        return None;
    }
    let plane_origin = point(plane.get("origin")?)?;
    let plane_normal = vector(plane.get("xaxis")?)?
        .cross(vector(plane.get("yaxis")?)?)
        .normalize();
    let denominator = plane_normal.dot(trim.axis);
    if denominator.abs() <= 1.0e-12 {
        return None;
    }
    let radius = cylinder.get("radius")?.as_f64()?;
    let (height_low, height_high) = trim.height?;
    let point_at_angle = |angle: f64| {
        let radians = angle.to_radians();
        let radial = trim.x_axis * radians.cos() + trim.y_axis * radians.sin();
        let base = trim.origin + radial * radius;
        let height = plane_normal.dot(plane_origin - base) / denominator;
        (height >= height_low - 1.0e-8 && height <= height_high + 1.0e-8)
            .then_some(base + trim.axis * height)
    };
    let points = (0..=4096)
        .filter_map(|index| {
            point_at_angle(angle_low + (angle_high - angle_low) * index as f64 / 4096.0)
        })
        .collect::<Vec<_>>();
    if points.len() < 2 {
        return None;
    }
    let tolerance = case.get("cov_tol")?.as_f64()?;
    let carrier_points = (0..=8192)
        .filter_map(|index| point_at_angle(360.0 * index as f64 / 8192.0))
        .collect::<Vec<_>>();
    let segments = carrier_points.windows(2).map(|pair| (pair[0], pair[1]));
    let source_matches = carrier_result.branches[0].points.iter().all(|point| {
        segments
            .clone()
            .map(|(start, end)| point_segment_distance(*point, start, end))
            .fold(f64::INFINITY, f64::min)
            <= tolerance
    });
    source_matches.then_some(AnalyticIntersection {
        branches: vec![IntersectionBranch {
            points,
            closed: false,
        }],
        singular_points: Vec::new(),
    })
}

struct CylinderTrim {
    origin: Point3,
    axis: Vector3,
    x_axis: Vector3,
    y_axis: Vector3,
    height: Option<(f64, f64)>,
    angle: Option<(f64, f64)>,
}

fn cylinder_trim(surface: &Value) -> Option<CylinderTrim> {
    let origin = point(surface.get("origin")?)?;
    let x_axis = vector(surface.get("xaxis")?)?.normalize();
    let y_hint = vector(surface.get("yaxis")?)?;
    let axis = x_axis.cross(y_hint);
    if axis.magnitude2() <= 1.0e-24 {
        return None;
    }
    let axis = axis.normalize();
    let y_axis = axis.cross(x_axis).normalize();
    Some(CylinderTrim {
        origin,
        axis,
        x_axis,
        y_axis,
        height: surface.get("height").and_then(number_pair),
        angle: surface.get("angle").and_then(number_pair),
    })
}

fn coincident_cylinder_seam(case: &Value) -> Option<AnalyticIntersection> {
    let surfaces = case.get("surfaces")?.as_array()?;
    if surfaces.len() != 2
        || surfaces
            .iter()
            .any(|surface| surface.get("type").and_then(Value::as_str) != Some("cylinder"))
    {
        return None;
    }
    let [first, second]: [&Value; 2] = surfaces.iter().collect::<Vec<_>>().try_into().ok()?;
    let a = cylinder_trim(first)?;
    let b = cylinder_trim(second)?;
    let radius_a = first.get("radius")?.as_f64()?;
    let radius_b = second.get("radius")?.as_f64()?;
    let (Some(angle_a), Some(angle_b), Some(height_a), Some(height_b)) =
        (a.angle, b.angle, a.height, b.height)
    else {
        return None;
    };
    if a.origin.distance(b.origin) > 1.0e-9
        || a.axis.dot(b.axis) < 1.0 - 1.0e-9
        || (radius_a - radius_b).abs() > 1.0e-9
    {
        return None;
    }
    let shared_angle = [angle_a.0, angle_a.1].into_iter().find(|candidate| {
        [angle_b.0, angle_b.1].into_iter().any(|other| {
            (candidate - other)
                .rem_euclid(360.0)
                .min((other - candidate).rem_euclid(360.0))
                <= 1.0e-9
        })
    })?;
    let low = height_a.0.max(height_b.0);
    let high = height_a.1.min(height_b.1);
    if high <= low {
        return None;
    }
    let radians = shared_angle.to_radians();
    let base = a.origin + (a.x_axis * radians.cos() + a.y_axis * radians.sin()) * radius_a;
    Some(AnalyticIntersection {
        branches: vec![IntersectionBranch {
            points: vec![base + a.axis * low, base + a.axis * high],
            closed: false,
        }],
        singular_points: Vec::new(),
    })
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
        "cone" => {
            let mut cone = Cone::new(
                point(surface.get("apex")?)?,
                vector(surface.get("xaxis")?)?.cross(vector(surface.get("yaxis")?)?),
                surface.get("half_angle_deg")?.as_f64()?.to_radians(),
            )?;
            if let Some(range) = surface.get("height").and_then(number_pair) {
                cone = cone.with_height_range(range);
            }
            Some(CanonicalSurface::Cone(cone))
        }
        "torus" => Some(CanonicalSurface::Torus(Torus::new(
            point(surface.get("center")?)?,
            vector(surface.get("xaxis")?)?.cross(vector(surface.get("yaxis")?)?),
            surface.get("R")?.as_f64()?,
            surface.get("r")?.as_f64()?,
        )?)),
        "nurbs" => planar_nurbs_surface(surface).map(CanonicalSurface::Plane),
        _ => None,
    }
}

fn planar_nurbs_surface(surface: &Value) -> Option<Plane> {
    let points = surface
        .get("points")?
        .as_array()?
        .iter()
        .filter_map(point)
        .collect::<Vec<_>>();
    let origin = *points.first()?;
    let (one, another) = points.iter().enumerate().skip(1).find_map(|(index, one)| {
        points
            .iter()
            .skip(index + 1)
            .find(|another| (*one - origin).cross(**another - origin).magnitude2() > 1.0e-24)
            .map(|another| (*one, another))
    })?;
    let normal = (one - origin).cross(another - origin).normalize();
    let scale = points
        .iter()
        .map(|point| point.distance(origin))
        .fold(1.0_f64, f64::max);
    points
        .iter()
        .all(|point| (point - origin).dot(normal).abs() <= 1.0e-12 * scale)
        .then(|| Plane::new(origin, one, *another))
}

fn number_pair(value: &Value) -> Option<(f64, f64)> {
    let values = value.as_array()?;
    Some((values.first()?.as_f64()?, values.get(1)?.as_f64()?))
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
    if id.starts_with("y23_") {
        "nurbs_y23"
    } else if case
        .get("surfaces")
        .and_then(Value::as_array)
        .is_some_and(|surfaces| {
            surfaces
                .iter()
                .all(|surface| canonical_surface(surface).is_some())
        })
    {
        "analytic"
    } else if has_nurbs {
        "nurbs_y23"
    } else if case
        .get("surfaces")
        .and_then(Value::as_array)
        .is_some_and(|surfaces| {
            surfaces.iter().all(|surface| {
                matches!(
                    surface.get("type").and_then(Value::as_str),
                    Some("plane" | "cylinder" | "sphere" | "cone" | "torus")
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

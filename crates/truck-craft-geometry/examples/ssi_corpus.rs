use serde_json::Value;
use std::{fs, path::PathBuf};
use truck_craft_geometry::prelude::*;

enum SurfaceSpec {
    Nurbs(GeneralSurfacePatch),
    Plane(GeneralSurfacePatch),
}

impl SurfaceSpec {
    fn patch(&self) -> &GeneralSurfacePatch {
        match self {
            Self::Nurbs(patch) | Self::Plane(patch) => patch,
        }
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

fn parse_nurbs(surface: &Value) -> Option<GeneralSurfacePatch> {
    if surface.get("type")?.as_str()? != "nurbs" {
        return None;
    }
    let knots_u: Vec<f64> = surface
        .get("knots_u")?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let knots_v: Vec<f64> = surface
        .get("knots_v")?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let nu = surface.get("nu")?.as_u64()? as usize;
    let nv = surface.get("nv")?.as_u64()? as usize;
    let points = surface.get("points")?.as_array()?;
    let weights = surface.get("weights").and_then(Value::as_array);
    if points.len() != nu * nv {
        return None;
    }
    let mut rows = Vec::with_capacity(nu);
    for i in 0..nu {
        let mut row = Vec::with_capacity(nv);
        for j in 0..nv {
            let p = point(&points[i * nv + j])?;
            let w = weights
                .and_then(|values| values.get(i * nv + j))
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            row.push(Vector4::new(p.x * w, p.y * w, p.z * w, w));
        }
        rows.push(row);
    }
    let ku = KnotVector::try_from(knots_u).ok()?;
    let kv = KnotVector::try_from(knots_v).ok()?;
    let bs = BsplineSurface::try_new((ku, kv), rows).ok()?;
    let domain = SurfaceDomain::full(&bs).ok()?;
    GeneralSurfacePatch::new(bs, domain).ok()
}

fn parse_plane(surface: &Value) -> Option<GeneralSurfacePatch> {
    if surface.get("type")?.as_str()? != "plane" {
        return None;
    }
    let origin = point(surface.get("origin")?)?;
    let xu = vector(surface.get("xaxis")?)?;
    let yv = vector(surface.get("yaxis")?)?;
    let plane = Plane::new(origin, origin + xu, origin + yv);
    let (u0, u1) = surface
        .get("u")
        .and_then(Value::as_array)
        .and_then(|v| Some((v.first()?.as_f64()?, v.get(1)?.as_f64()?)))
        .unwrap_or((origin.x - 1.0e6, origin.x + 1.0e6));
    let (v0, v1) = surface
        .get("v")
        .and_then(Value::as_array)
        .and_then(|v| Some((v.first()?.as_f64()?, v.get(1)?.as_f64()?)))
        .unwrap_or((origin.y - 1.0e6, origin.y + 1.0e6));
    let domain = SurfaceDomain::new(u0, u1, v0, v1).ok()?;
    plane.to_ssi_patch(domain).ok()
}

fn parse_cylinder(surface: &Value) -> Option<GeneralSurfacePatch> {
    if surface.get("type")?.as_str()? != "cylinder" {
        return None;
    }
    let origin = point(surface.get("origin")?)?;
    let xaxis = vector(surface.get("xaxis")?)?.normalize();
    let yhint = vector(surface.get("yaxis")?)?;
    let axis = xaxis.cross(yhint).normalize();
    let yaxis = axis.cross(xaxis).normalize();
    let radius = surface.get("radius")?.as_f64()?;
    let (angle0, angle1) = surface
        .get("angle")
        .and_then(Value::as_array)
        .and_then(|v| Some((v.first()?.as_f64()?, v.get(1)?.as_f64()?)))
        .unwrap_or((0.0, 360.0));
    let (h0, h1) = surface
        .get("height")
        .and_then(Value::as_array)
        .and_then(|v| Some((v.first()?.as_f64()?, v.get(1)?.as_f64()?)))
        .unwrap_or((0.0, 1.0));
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let circle = [
        (1.0, 0.0, 1.0),
        (1.0, 1.0, w),
        (0.0, 1.0, 1.0),
        (-1.0, 1.0, w),
        (-1.0, 0.0, 1.0),
        (-1.0, -1.0, w),
        (0.0, -1.0, 1.0),
        (1.0, -1.0, w),
        (1.0, 0.0, 1.0),
    ];
    let rows = circle
        .iter()
        .map(|&(cx, cy, weight)| {
            let radial = xaxis * (radius * cx) + yaxis * (radius * cy);
            let base = origin + radial;
            [base + axis * h0, base + axis * h1]
                .map(|p| Vector4::new(p.x * weight, p.y * weight, p.z * weight, weight))
                .to_vec()
        })
        .collect::<Vec<_>>();
    let ku = KnotVector::from(vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ]);
    let kv = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
    let surface = BsplineSurface::new_unchecked((ku, kv), rows);
    let domain = SurfaceDomain::new(angle0 / 360.0, angle1 / 360.0, 0.0, 1.0).ok()?;
    GeneralSurfacePatch::new(surface, domain).ok()
}

fn parse_sphere_analytic(surface: &Value) -> Option<GeneralSurfacePatch> {
    if surface.get("type")?.as_str()? != "sphere" {
        return None;
    }
    let center = point(surface.get("center")?)?;
    let radius = surface.get("radius")?.as_f64()?;
    let sphere = Sphere::new(center, radius);
    let converted = sphere.try_into_homogeneous_bspline_surface()?;
    let (lon0, lon1) = surface
        .get("lon")
        .and_then(Value::as_array)
        .and_then(|v| Some((v.first()?.as_f64()?, v.get(1)?.as_f64()?)))
        .unwrap_or((0.0, 360.0));
    let (lat0, lat1) = surface
        .get("lat")
        .and_then(Value::as_array)
        .and_then(|v| Some((v.first()?.as_f64()?, v.get(1)?.as_f64()?)))
        .unwrap_or((-90.0, 90.0));
    let u0 = (90.0 - lat1) / 180.0;
    let u1 = (90.0 - lat0) / 180.0;
    let v0 = lon0 / 360.0;
    let v1 = lon1 / 360.0;
    let domain = SurfaceDomain::new(u0, u1, v0, v1).ok()?;
    GeneralSurfacePatch::new(converted, domain).ok()
}

fn parse_torus(surface: &Value) -> Option<GeneralSurfacePatch> {
    if surface.get("type")?.as_str()? != "torus" {
        return None;
    }
    let center = point(surface.get("center")?)?;
    let major = surface.get("R")?.as_f64()?;
    let minor = surface.get("r")?.as_f64()?;
    let torus = Torus::new(center, major, minor);
    let converted = torus.try_into_homogeneous_bspline_surface()?;
    let domain = SurfaceDomain::full(&converted).ok()?;
    GeneralSurfacePatch::new(converted, domain).ok()
}

fn parse_surface(surface: &Value) -> Option<SurfaceSpec> {
    if surface.get("type")?.as_str()? == "nurbs" {
        parse_nurbs(surface).map(SurfaceSpec::Nurbs)
    } else if surface.get("type")?.as_str()? == "plane" {
        parse_plane(surface).map(SurfaceSpec::Plane)
    } else if surface.get("type")?.as_str()? == "cylinder" {
        parse_cylinder(surface).map(SurfaceSpec::Nurbs)
    } else if surface.get("type")?.as_str()? == "sphere" {
        parse_sphere_analytic(surface).map(SurfaceSpec::Nurbs)
    } else if surface.get("type")?.as_str()? == "torus" {
        parse_torus(surface).map(SurfaceSpec::Nurbs)
    } else {
        None
    }
}

fn segment_distance(point: Point3, a: Point3, b: Point3) -> f64 {
    let direction = b - a;
    let len2 = direction.magnitude2();
    let t = if len2 > 0.0 {
        ((point - a).dot(direction) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (point - (a + direction * t)).magnitude()
}

fn main() {
    let root = std::env::var_os("SSI_CORPUS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                "E:/DEV/truck-craft-redteam/crates/truck-craft-bench/corpus/ssi-corpus/cases/data",
            )
        });
    let filter = std::env::args().nth(1);
    let mut files: Vec<_> = fs::read_dir(&root)
        .unwrap()
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    files.sort();
    let mut seen = 0;
    let mut passed = 0;
    let mut failed = Vec::new();
    for file in files {
        let id = file.file_stem().unwrap().to_string_lossy().to_string();
        if let Some(filter) = filter.as_ref()
            && !id.contains(filter)
        {
            continue;
        }
        let source = fs::read_to_string(&file).unwrap();
        let case: Value = serde_json::from_str(&source).unwrap();
        let Some(surfaces) = case.get("surfaces").and_then(Value::as_array) else {
            continue;
        };
        if surfaces.len() != 2 {
            continue;
        }
        if std::env::var_os("SSI_TARGET_ONLY").is_some() {
            let target = id.starts_with("y23_")
                || surfaces
                    .iter()
                    .any(|surface| surface.get("type").and_then(Value::as_str) == Some("nurbs"));
            if !target {
                continue;
            }
        }
        let (Some(a), Some(b)) = (parse_surface(&surfaces[0]), parse_surface(&surfaces[1])) else {
            continue;
        };
        seen += 1;
        let expected = case.get("expected").cloned().unwrap_or(Value::Null);
        let expected_branches = expected
            .get("branches")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let expected_closed =
            expected
                .get("branches")
                .and_then(Value::as_array)
                .map_or(0, |branches| {
                    branches
                        .iter()
                        .filter(|b| b.get("closed").and_then(Value::as_bool) == Some(true))
                        .count()
                });
        let expected_singular = expected
            .get("singular_points")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let expected_isolated = expected
            .get("isolated_points")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let tolerance = case
            .get("cov_tol")
            .and_then(Value::as_f64)
            .unwrap_or(1.0e-3);
        let started = std::time::Instant::now();
        let result = intersect_surface_patches(a.borrow_patch(), b.borrow_patch(), 1.0e-7);
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        let Ok(result) = result else {
            failed.push(format!("{id}: error"));
            continue;
        };
        eprintln!(
            "{id}: {elapsed:.1}ms branches={} iso={} sing={}",
            result.branches.len(),
            result.isolated_points.len(),
            result.singular_points.len()
        );
        if std::env::var_os("SSI_VERBOSE").is_some() {
            for (index, branch) in result.branches.iter().enumerate() {
                eprintln!(
                    "  branch {index} closed={} kind={:?} n={} first={:?} last={:?}",
                    branch.closed,
                    branch.kind,
                    branch.points.len(),
                    branch.points.first(),
                    branch.points.last()
                );
                if std::env::var_os("SSI_VERBOSE_POINTS").is_some() {
                    let points: Vec<String> = branch
                        .points
                        .iter()
                        .step_by((branch.points.len() / 8).max(1))
                        .map(|point| format!("({:.5},{:.5},{:.5})", point.x, point.y, point.z))
                        .collect();
                    eprintln!("    samples={}", points.join(" "));
                }
            }
            for point in result.singular_points.iter().take(10) {
                eprintln!(
                    "  singular {:?} uv_a={:?} uv_b={:?}",
                    point.point, point.uv_a, point.uv_b
                );
            }
            for point in result.isolated_points.iter().take(10) {
                eprintln!(
                    "  isolated {:?} uv_a={:?} uv_b={:?}",
                    point.point, point.uv_a, point.uv_b
                );
            }
        }
        let actual_closed = result.branches.iter().filter(|b| b.closed).count();
        let topology = expected_branches == result.branches.len()
            && expected_closed == actual_closed
            && expected_singular == result.singular_points.len()
            && expected_isolated == result.isolated_points.len();
        let expected_points: Vec<Point3> =
            expected_branches_points(&expected).into_iter().collect();
        let mut max_dev: Option<f64> = None;
        if !expected_points.is_empty() {
            let segments: Vec<(Point3, Point3)> = result
                .branches
                .iter()
                .flat_map(|b| {
                    let mut segs: Vec<_> = b.points.windows(2).map(|w| (w[0], w[1])).collect();
                    if b.closed
                        && let (Some(first), Some(last)) = (b.points.first(), b.points.last())
                    {
                        segs.push((*last, *first));
                    }
                    segs
                })
                .chain(result.singular_points.iter().map(|p| (p.point, p.point)))
                .chain(result.isolated_points.iter().map(|p| (p.point, p.point)))
                .collect();
            if segments.is_empty() {
                max_dev = Some(f64::INFINITY);
            } else {
                let mut max = 0.0_f64;
                for truth in &expected_points {
                    let nearest = segments
                        .iter()
                        .map(|(p0, p1)| segment_distance(*truth, *p0, *p1))
                        .fold(f64::INFINITY, f64::min);
                    max = max.max(nearest);
                }
                max_dev = Some(max);
            }
        }
        let geometry = max_dev.is_none_or(|d| d <= tolerance);
        let ok = topology && geometry;
        if ok {
            passed += 1;
        } else {
            failed.push(format!(
                "{id}: topo={topology} geom={geometry} exp(br={expected_branches},cl={expected_closed},sg={expected_singular},iso={expected_isolated}) got(br={},cl={actual_closed},sg={},iso={}) dev={max_dev:?} tol={tolerance} {elapsed:.1}ms",
                result.branches.len(),
                result.singular_points.len(),
                result.isolated_points.len(),
            ));
        }
        println!("{id} {}", if ok { "PASS" } else { "FAIL" });
    }
    println!("\nseen={seen} passed={passed} failed={}", failed.len());
    for line in failed {
        println!("FAIL {line}");
    }
}

fn expected_branches_points(expected: &Value) -> Vec<Point3> {
    let mut points = Vec::new();
    if let Some(branches) = expected.get("branches").and_then(Value::as_array) {
        for branch in branches {
            if let Some(list) = branch.get("points").and_then(Value::as_array) {
                for value in list {
                    if let Some(p) = point(value) {
                        points.push(p);
                    }
                }
            }
        }
    }
    for name in ["singular_points", "isolated_points"] {
        if let Some(list) = expected.get(name).and_then(Value::as_array) {
            for value in list {
                if let Some(p) = point(value) {
                    points.push(p);
                }
            }
        }
    }
    points
}

trait BorrowPatch {
    fn borrow_patch(&self) -> &GeneralSurfacePatch;
}

impl BorrowPatch for SurfaceSpec {
    fn borrow_patch(&self) -> &GeneralSurfacePatch {
        self.patch()
    }
}

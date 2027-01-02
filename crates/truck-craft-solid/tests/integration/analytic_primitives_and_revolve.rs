//! Tests for exact analytic primitive surfaces and STEP round-trip.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::time::{Duration, Instant};

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::Solid as TopologySolid;
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;

fn step_text(solid: &TSolid) -> String {
    let compressed = solid.compress();
    CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-test".to_owned(),
            ..Default::default()
        },
    )
    .to_string()
}

fn assert_closed(solid: &TSolid, label: &str) {
    assert_eq!(solid.boundaries().len(), 1, "{label}: one shell");
    let shell = &solid.boundaries()[0];
    assert_eq!(
        shell.shell_condition(),
        ShellCondition::Closed,
        "{label}: shell must be closed"
    );
    assert!(
        solid.is_geometric_consistent(),
        "{label}: geometric consistency"
    );
    let polygon = solid.triangulation(0.01).to_polygon();
    assert!(polygon.volume() > 0.0, "{label}: positive volume");
}

fn line_profile(points: &[Point3]) -> Wire {
    let vertices: Vec<Vertex> = points.iter().map(|point| Vertex::new(*point)).collect();
    let edges: Vec<Edge> = (0..points.len() - 1)
        .map(|index| builder::line(&vertices[index], &vertices[index + 1]))
        .collect();
    Wire::from(edges)
}

fn closed_line_profile(points: &[Point3]) -> Wire {
    let vertices: Vec<Vertex> = points.iter().map(|point| Vertex::new(*point)).collect();
    let count = points.len();
    let edges: Vec<Edge> = (0..count)
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % count]))
        .collect();
    Wire::from(edges)
}

fn conic_profile(curve: Curve) -> Wire {
    let (t0, t1) = curve.range_tuple();
    let front = Vertex::new(curve.evaluate(t0));
    let back = Vertex::new(curve.evaluate(t1));
    Wire::from(vec![Edge::new_unchecked(&front, &back, curve)])
}

fn load_step_solid(text: &str) -> TSolid {
    let table = Table::from_step(text).expect("emitted STEP must parse");
    let holder = table
        .manifold_solid_brep
        .values()
        .next()
        .expect("emitted STEP must contain one solid");
    let compressed = table
        .to_compressed_solid(holder)
        .expect("emitted STEP solid must compress");
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> =
        TopologySolid::extract(compressed).expect("emitted STEP solid must extract");
    extracted
        .try_mapped(
            |point| Some(*point),
            |curve: &Curve3D| Curve::try_from(curve).ok(),
            |surface: &StepSurface| Surface::try_from(surface).ok(),
        )
        .expect("emitted STEP solid must map to modeling geometry")
}

fn mesh_area(polygon: &PolygonMesh) -> f64 {
    polygon
        .faces()
        .triangle_iter()
        .map(|triangle| {
            let [a, b, c] = triangle.map(|vertex| polygon.positions()[vertex.pos]);
            (b - a).cross(c - a).magnitude() * 0.5
        })
        .sum()
}

fn assert_non_faceted_solid(
    label: &str,
    solid: &TSolid,
    expected_faces: usize,
    expected_volume: f64,
    expected_area: f64,
) -> TSolid {
    assert_eq!(
        solid.face_iter().count(),
        expected_faces,
        "{label}: face count"
    );
    assert_eq!(solid.boundaries().len(), 1, "{label}: one shell");
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{label}: shell must be closed"
    );
    assert!(
        solid.is_geometric_consistent(),
        "{label}: geometric consistency"
    );
    let polygon = merged_polygon(solid, 0.01);
    let volume = polygon.volume();
    assert!(
        volume.is_finite()
            && volume > 0.0
            && (volume - expected_volume).abs() <= expected_volume * 0.01,
        "{label}: mesh volume {volume} against analytic {expected_volume}"
    );
    let area = mesh_area(&polygon);
    assert!(
        area.is_finite() && (area - expected_area).abs() <= expected_area * 0.01,
        "{label}: mesh area {area} against analytic {expected_area}"
    );
    assert_eq!(
        edge_watertightness(&polygon),
        (0, 0, 0),
        "{label}: mesh is not watertight"
    );
    assert!(
        !has_self_intersection(&polygon, 0.01),
        "{label}: mesh has self-intersections"
    );
    let reloaded = load_step_solid(&step_text(solid));
    assert_eq!(
        reloaded.face_iter().count(),
        expected_faces,
        "{label}: STEP round-trip face count"
    );
    assert!(
        reloaded.is_geometric_consistent(),
        "{label}: STEP round-trip geometric consistency"
    );
    let reloaded_polygon = merged_polygon(&reloaded, 0.01);
    let reloaded_volume = reloaded_polygon.volume();
    assert!(
        reloaded_volume.is_finite()
            && reloaded_volume > 0.0
            && (reloaded_volume - expected_volume).abs() <= expected_volume * 0.015,
        "{label}: STEP round-trip volume {reloaded_volume} against analytic {expected_volume}"
    );
    assert_eq!(
        edge_watertightness(&reloaded_polygon),
        (0, 0, 0),
        "{label}: STEP round-trip mesh is not watertight"
    );
    reloaded
}

#[test]
fn primitive_face_counts_and_step_roundtrip() {
    let sphere: TSolid = primitive::sphere(Point3::origin(), 5.0);
    assert_eq!(sphere.boundaries()[0].len(), 1, "sphere is one face");
    assert_closed(&sphere, "sphere");
    let sphere_step = step_text(&sphere);
    assert!(sphere_step.contains("SPHERICAL_SURFACE"));
    let sphere_table = Table::from_step(&sphere_step).expect("sphere STEP parses");
    assert_eq!(sphere_table.spherical_surface.len(), 1);
    let sphere_polygon = sphere.triangulation(0.001).to_polygon();
    let sphere_volume = sphere_polygon.volume();
    let expected_sphere = 4.0 * PI * 125.0 / 3.0;
    assert!(
        (sphere_volume / expected_sphere - 1.0).abs() < 1.0e-3,
        "sphere volume {sphere_volume} vs {expected_sphere}"
    );

    let torus: TSolid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
    assert_eq!(torus.boundaries()[0].len(), 1, "torus is one face");
    assert_closed(&torus, "torus");
    let torus_step = step_text(&torus);
    assert!(torus_step.contains("TOROIDAL_SURFACE"));
    let torus_table = Table::from_step(&torus_step).expect("torus STEP parses");
    assert_eq!(torus_table.toroidal_surface.len(), 1);

    let sharp: TSolid = primitive::cone(Point3::origin(), Vector3::unit_z(), 4.0, 0.0, 6.0);
    assert_eq!(sharp.boundaries()[0].len(), 2, "sharp cone has 2 faces");
    assert_closed(&sharp, "sharp cone");
    let sharp_step = step_text(&sharp);
    assert!(sharp_step.contains("CONICAL_SURFACE"));
    assert!(sharp_step.contains("CIRCLE"));
    let sharp_table = Table::from_step(&sharp_step).expect("cone STEP parses");
    assert_eq!(sharp_table.conical_surface.len(), 1);

    let frustum: TSolid = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 2.0, 7.0);
    assert_eq!(frustum.boundaries()[0].len(), 3, "frustum has 3 faces");
    assert_closed(&frustum, "frustum");

    let cone_volume = sharp.triangulation(0.001).to_polygon().volume();
    let expected_cone = PI * 4.0 * 4.0 * 6.0 / 3.0;
    assert!(
        (cone_volume / expected_cone - 1.0).abs() < 1.0e-3,
        "cone volume {cone_volume} vs {expected_cone}"
    );

    let ellipsoid: TSolid = primitive::ellipsoid(Point3::new(1.0, -2.0, 3.0), 4.0, 3.0, 2.0);
    assert_eq!(ellipsoid.boundaries()[0].len(), 1);
    assert_closed(&ellipsoid, "ellipsoid");
}

fn canonical_bits(value: f64) -> u64 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::default();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::default();
    for triangle in mesh.faces().triangle_iter() {
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = (
                canonical_bits(point.x),
                canonical_bits(point.y),
                canonical_bits(point.z),
            );
            let next = nodes.len();
            *nodes.entry(key).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        for (from, to) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let forward = from < to;
            let key = if forward { (from, to) } else { (to, from) };
            let entry = edges.entry(key).or_default();
            if forward {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    let mut open = 0;
    let mut non_manifold = 0;
    let mut inverted = 0;
    for &(forward, backward) in edges.values() {
        let uses = forward + backward;
        if uses == 1 {
            open += 1;
        } else if uses > 2 {
            non_manifold += 1;
        } else if forward != 1 || backward != 1 {
            inverted += 1;
        }
    }
    (open, non_manifold, inverted)
}

fn merged_polygon(solid: &TSolid, tolerance: f64) -> PolygonMesh {
    let mut polygon = solid.triangulation(tolerance).to_polygon();
    polygon.put_together_same_attrs(TOLERANCE * 2.0);
    polygon.remove_degenerate_faces();
    polygon
}

fn segments_intersect_2d(a: Point2, b: Point2, c: Point2, d: Point2, eps: f64) -> bool {
    let ab = b - a;
    let cd = d - c;
    let ac = c - a;
    let det = ab.x * cd.y - ab.y * cd.x;
    if det.abs() <= eps * ab.magnitude() * cd.magnitude() {
        return false;
    }
    let t = (ac.x * cd.y - ac.y * cd.x) / det;
    let u = (ac.x * ab.y - ac.y * ab.x) / det;
    t > eps && t < 1.0 - eps && u > eps && u < 1.0 - eps
}

fn point_in_triangle_2d(point: Point2, triangle: [Point2; 3], eps: f64) -> bool {
    let side = |a: Point2, b: Point2| (b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x);
    let s0 = side(triangle[0], triangle[1]);
    let s1 = side(triangle[1], triangle[2]);
    let s2 = side(triangle[2], triangle[0]);
    (s0 > eps && s1 > eps && s2 > eps) || (s0 < -eps && s1 < -eps && s2 < -eps)
}

fn coplanar_overlap(tri0: [Point3; 3], tri1: [Point3; 3], eps: f64) -> bool {
    let normal = (tri0[1] - tri0[0]).cross(tri0[2] - tri0[0]);
    let abs = [normal.x.abs(), normal.y.abs(), normal.z.abs()];
    let (u_axis, v_axis) = if abs[0] >= abs[1] && abs[0] >= abs[2] {
        (1, 2)
    } else if abs[1] >= abs[2] {
        (2, 0)
    } else {
        (0, 1)
    };
    let project = |point: Point3| {
        let coordinates = [point.x, point.y, point.z];
        Point2::new(coordinates[u_axis], coordinates[v_axis])
    };
    let p0 = tri0.map(project);
    let p1 = tri1.map(project);
    let scale = p0
        .iter()
        .chain(p1.iter())
        .map(|point| point.x.abs().max(point.y.abs()))
        .fold(1.0, f64::max);
    let threshold = eps * scale;
    for (index, triangle) in [p0, p1].into_iter().enumerate() {
        let other = if index == 0 { p1 } else { p0 };
        for k in 0..3 {
            let a = triangle[k];
            let b = triangle[(k + 1) % 3];
            for m in 0..3 {
                if segments_intersect_2d(a, b, other[m], other[(m + 1) % 3], threshold) {
                    return true;
                }
            }
            if point_in_triangle_2d(a, other, threshold) {
                return true;
            }
        }
    }
    false
}

fn segment_intersects_triangle(a: Point3, b: Point3, tri: [Point3; 3], eps: f64) -> bool {
    let direction = b - a;
    let edge0 = tri[1] - tri[0];
    let edge1 = tri[2] - tri[0];
    let pvec = direction.cross(edge1);
    let det = edge0.dot(pvec);
    let scale = direction.magnitude() * edge0.cross(edge1).magnitude();
    if scale <= 0.0 || det.abs() <= eps * scale {
        return false;
    }
    let inverse = 1.0 / det;
    let from = a - tri[0];
    let u = from.dot(pvec) * inverse;
    let qvec = from.cross(edge0);
    let v = direction.dot(qvec) * inverse;
    let t = edge1.dot(qvec) * inverse;
    u >= -eps && v >= -eps && u + v <= 1.0 + eps && t >= -eps && t <= 1.0 + eps
}

fn triangles_intersect(tri0: [Point3; 3], tri1: [Point3; 3], eps: f64, scale: f64) -> bool {
    let bounds = |tri: [Point3; 3]| {
        let min = Point3::new(
            tri[0].x.min(tri[1].x).min(tri[2].x) - scale * eps,
            tri[0].y.min(tri[1].y).min(tri[2].y) - scale * eps,
            tri[0].z.min(tri[1].z).min(tri[2].z) - scale * eps,
        );
        let max = Point3::new(
            tri[0].x.max(tri[1].x).max(tri[2].x) + scale * eps,
            tri[0].y.max(tri[1].y).max(tri[2].y) + scale * eps,
            tri[0].z.max(tri[1].z).max(tri[2].z) + scale * eps,
        );
        (min, max)
    };
    let (min0, max0) = bounds(tri0);
    let (min1, max1) = bounds(tri1);
    if max0.x < min1.x
        || max1.x < min0.x
        || max0.y < min1.y
        || max1.y < min0.y
        || max0.z < min1.z
        || max1.z < min0.z
    {
        return false;
    }
    let normal0 = (tri0[1] - tri0[0]).cross(tri0[2] - tri0[0]);
    let normal1 = (tri1[1] - tri1[0]).cross(tri1[2] - tri1[0]);
    let parallel = normal0.cross(normal1).magnitude()
        <= eps
            * normal0.magnitude().max(f64::MIN_POSITIVE)
            * normal1.magnitude().max(f64::MIN_POSITIVE);
    if parallel && normal0.normalize().dot(tri1[0] - tri0[0]).abs() <= eps * scale {
        return coplanar_overlap(tri0, tri1, eps);
    }
    [
        (tri0[0], tri0[1], tri1),
        (tri0[1], tri0[2], tri1),
        (tri0[2], tri0[0], tri1),
        (tri1[0], tri1[1], tri0),
        (tri1[1], tri1[2], tri0),
        (tri1[2], tri1[0], tri0),
    ]
    .into_iter()
    .any(|(a, b, tri)| segment_intersects_triangle(a, b, tri, eps))
}

fn has_self_intersection(mesh: &PolygonMesh, tolerance: f64) -> bool {
    let mut node_ids = HashMap::<(u64, u64, u64), usize>::default();
    let mut triangles = Vec::<([usize; 3], [Point3; 3])>::new();
    for triangle in mesh.faces().triangle_iter() {
        let points = triangle.map(|vertex| mesh.positions()[vertex.pos]);
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = (
                canonical_bits(point.x),
                canonical_bits(point.y),
                canonical_bits(point.z),
            );
            let next = node_ids.len();
            *node_ids.entry(key).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        let normal = (points[1] - points[0]).cross(points[2] - points[0]);
        if normal.magnitude() <= f64::EPSILON * tolerance {
            continue;
        }
        triangles.push((ids, points));
    }
    if triangles.is_empty() {
        return false;
    }
    let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (_, tri) in &triangles {
        for &point in tri {
            min.x = min.x.min(point.x);
            min.y = min.y.min(point.y);
            min.z = min.z.min(point.z);
            max.x = max.x.max(point.x);
            max.y = max.y.max(point.y);
            max.z = max.z.max(point.z);
        }
    }
    let max_extent = (max.x - min.x)
        .max(max.y - min.y)
        .max(max.z - min.z)
        .max(f64::MIN_POSITIVE);
    let resolution = ((triangles.len() as f64).cbrt() * 2.0)
        .ceil()
        .clamp(4.0, 112.0) as usize;
    let cell_size = max_extent / resolution as f64;
    let cell_of =
        |value: f64, origin: f64| -> i32 { ((value - origin) / cell_size).floor() as i32 };
    let eps = 1.0e-9;
    let mut cells = HashMap::<(i32, i32, i32), Vec<usize>>::default();
    for (index, (_, tri)) in triangles.iter().enumerate() {
        let tri_min = Point3::new(
            tri[0].x.min(tri[1].x).min(tri[2].x),
            tri[0].y.min(tri[1].y).min(tri[2].y),
            tri[0].z.min(tri[1].z).min(tri[2].z),
        );
        let tri_max = Point3::new(
            tri[0].x.max(tri[1].x).max(tri[2].x),
            tri[0].y.max(tri[1].y).max(tri[2].y),
            tri[0].z.max(tri[1].z).max(tri[2].z),
        );
        let x0 = cell_of(tri_min.x, min.x);
        let y0 = cell_of(tri_min.y, min.y);
        let z0 = cell_of(tri_min.z, min.z);
        let x1 = cell_of(tri_max.x, min.x);
        let y1 = cell_of(tri_max.y, min.y);
        let z1 = cell_of(tri_max.z, min.z);
        for x in x0..=x1 {
            for y in y0..=y1 {
                for z in z0..=z1 {
                    cells.entry((x, y, z)).or_default().push(index);
                }
            }
        }
    }
    for candidates in cells.values() {
        for i in 0..candidates.len() {
            let a = candidates[i];
            for &b in candidates.iter().skip(i + 1) {
                let (ids0, tri0) = triangles[a];
                let (ids1, tri1) = triangles[b];
                if ids0.iter().any(|id| ids1.contains(id)) {
                    continue;
                }
                if triangles_intersect(tri0, tri1, eps, max_extent) {
                    return true;
                }
            }
        }
    }
    false
}

type Fingerprint = (u64, u64, usize, usize, usize);

fn solid_fingerprint(solid: &TSolid, tolerance: f64) -> Fingerprint {
    let polygon = merged_polygon(solid, tolerance);
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for point in polygon.positions() {
        for value in [point.x, point.y, point.z] {
            feed(&value.to_bits().to_le_bytes());
        }
    }
    for uv in polygon.uv_coords() {
        for value in [uv.x, uv.y] {
            feed(&value.to_bits().to_le_bytes());
        }
    }
    for normal in polygon.normals() {
        for value in [normal.x, normal.y, normal.z] {
            feed(&value.to_bits().to_le_bytes());
        }
    }
    let mut triangle_count = 0usize;
    for triangle in polygon.faces().triangle_iter() {
        triangle_count += 1;
        for vertex in triangle {
            for index in [
                vertex.pos,
                vertex.uv.unwrap_or(usize::MAX),
                vertex.nor.unwrap_or(usize::MAX),
            ] {
                feed(&index.to_le_bytes());
            }
        }
    }
    (
        polygon.volume().to_bits(),
        hash,
        solid.face_iter().count(),
        solid
            .boundaries()
            .iter()
            .map(|shell| shell.edge_iter().count())
            .sum(),
        triangle_count,
    )
}

fn build_ring_union() -> TSolid {
    let center_radius = 3.0_f64;
    let ball_radius = 1.0_f64;
    let balls: Vec<TSolid> = (0..12)
        .map(|index| {
            let angle = 2.0 * PI * index as f64 / 12.0;
            let center = Point3::new(
                center_radius * angle.cos(),
                center_radius * angle.sin(),
                0.0,
            );
            primitive::sphere(center, ball_radius)
        })
        .collect();
    let mut union = balls[0].clone();
    for ball in &balls[1..] {
        union = truck_craft_solid::or(&union, ball, 0.01).expect("ring of balls union step");
    }
    union
}

fn torus_x_cap_volume(x0: f64, major: f64, minor: f64) -> f64 {
    let rho_max = major + minor;
    let integrand = |rho: f64| {
        let angle = (x0 / rho).clamp(-1.0, 1.0).acos();
        let vertical = (minor * minor - (rho - major).powi(2)).max(0.0).sqrt();
        4.0 * angle * vertical * rho
    };
    const INTERVALS: usize = 4096;
    let step = (rho_max - x0) / INTERVALS as f64;
    let mut sum = integrand(x0) + integrand(rho_max);
    for index in 1..INTERVALS {
        let weight = if index % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * integrand(x0 + step * index as f64);
    }
    sum * step / 3.0
}

#[test]
fn two_balls_common_tiny_overlap_1face() {
    let distance = 1.999_f64;
    let cases = [
        ("ordinary", Point3::origin()),
        ("x_probe", Point3::new(-8.810_344, 0.0, 0.0)),
        ("y_probe", Point3::new(0.0, 7.748_030_903, 0.0)),
    ];
    let expected = PI * (4.0 + distance) * (2.0 - distance).powi(2) / 12.0;
    for (label, center) in cases {
        let start = Instant::now();
        let first: TSolid = primitive::sphere(center, 1.0);
        let second: TSolid = primitive::sphere(center + Vector3::unit_x() * distance, 1.0);
        assert_eq!(first.boundaries()[0].len(), 1, "{label}: one face sphere");
        assert_eq!(second.boundaries()[0].len(), 1, "{label}: one face sphere");
        let common = truck_craft_solid::and(&first, &second, 0.001)
            .unwrap_or_else(|error| panic!("{label}: tiny common failed: {error}"));
        assert_eq!(common.boundaries().len(), 1, "{label}: one shell");
        assert_eq!(
            common.boundaries()[0].shell_condition(),
            ShellCondition::Closed,
            "{label}: shell is not closed"
        );
        let polygon = merged_polygon(&common, 0.0001);
        let measured = polygon.volume();
        assert!(
            measured.is_finite() && measured > 0.0,
            "{label}: signed volume must be positive, got {measured}"
        );
        assert!(
            (measured - expected).abs() <= expected * 0.01,
            "{label}: lens volume {measured:.9} vs analytic {expected:.9}"
        );
        let (open, non_manifold, inverted) = edge_watertightness(&polygon);
        assert_eq!(
            (open, non_manifold, inverted),
            (0, 0, 0),
            "{label}: lens mesh is not watertight"
        );
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "{label}: tiny lens took {:?}",
            start.elapsed()
        );
        let step = step_text(&common);
        let reloaded = load_step_solid(&step);
        assert!(
            reloaded.is_geometric_consistent(),
            "{label}: reloaded lens B-rep must stay geometrically consistent"
        );
        let reloaded_polygon = merged_polygon(&reloaded, 0.0001);
        let reloaded_volume = reloaded_polygon.volume();
        assert!(
            reloaded_volume.is_finite()
                && reloaded_volume > 0.0
                && (reloaded_volume - expected).abs() <= expected * 0.01,
            "{label}: STEP round-trip lens volume {reloaded_volume:.12} must stay positive near {expected:.12}"
        );
        assert_eq!(
            edge_watertightness(&reloaded_polygon),
            (0, 0, 0),
            "{label}: reloaded lens mesh is not watertight"
        );
    }
}

#[test]
fn ring_of_balls_12_exact_union() {
    let start = Instant::now();
    let union = build_ring_union();
    assert_eq!(
        union.face_iter().count(),
        12,
        "one complement face per ball"
    );
    assert_eq!(
        union.boundaries().len(),
        1,
        "ring union has one closed shell"
    );
    assert_eq!(
        union.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "ring union shell is not closed"
    );
    let polygon = merged_polygon(&union, 0.01);
    let (open, non_manifold, inverted) = edge_watertightness(&polygon);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "ring union mesh is not watertight"
    );
    let center_radius = 3.0_f64;
    let ball_radius = 1.0_f64;
    let separation = 2.0 * center_radius * (PI / 12.0).sin();
    let lens =
        PI * (4.0 * ball_radius + separation) * (2.0 * ball_radius - separation).powi(2) / 12.0;
    let expected = 12.0 * (4.0 / 3.0) * PI * ball_radius.powi(3) - 12.0 * lens;
    let measured = polygon.volume();
    assert!(
        (measured - expected).abs() <= expected * 0.01,
        "ring union volume {measured:.6} vs analytic {expected:.6}"
    );
    assert!(
        !has_self_intersection(&polygon, 0.01),
        "ring union mesh has self-intersections"
    );
    let triangles: Vec<[usize; 3]> = polygon
        .faces()
        .triangle_iter()
        .map(|triangle| triangle.map(|vertex| vertex.pos))
        .collect();
    let winding =
        WindingMesh::new(polygon.positions(), &triangles).winding_number(Point3::origin());
    assert!(
        winding.is_finite() && winding.abs() < 1.0e-3,
        "antipodal GWN at the ring centre must be zero, got {winding}"
    );
    assert!(
        start.elapsed() < Duration::from_secs(60),
        "ring union took {:?}",
        start.elapsed()
    );
}

#[test]
fn torus_1face_boolean_cut() {
    let torus: TSolid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
    assert_eq!(torus.boundaries()[0].len(), 1, "torus starts as one face");
    let box_top: TSolid = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(-20.0, -20.0, 0.0),
        Point3::new(20.0, 20.0, 20.0),
    ]));
    let half =
        truck_craft_solid::and(&torus, &box_top, 0.05).expect("torus band cut across the tube");
    assert_eq!(half.face_iter().count(), 2, "band cut yields two faces");
    assert_eq!(
        half.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "torus band shell is not closed"
    );
    let half_polygon = merged_polygon(&half, 0.01);
    let (open, non_manifold, inverted) = edge_watertightness(&half_polygon);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "torus band mesh is not watertight"
    );
    let half_expected = 40.0 * PI * PI;
    let half_measured = half_polygon.volume();
    assert!(
        (half_measured - half_expected).abs() <= half_expected * 0.01,
        "torus band volume {half_measured:.6} vs analytic {half_expected:.6}"
    );
    assert!(
        !has_self_intersection(&half_polygon, 0.01),
        "torus band mesh has self-intersections"
    );

    let box_patch: TSolid = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(11.5, -5.0, -5.0),
        Point3::new(13.0, 5.0, 5.0),
    ]));
    let cut = truck_craft_solid::difference(&torus, &box_patch, 0.05)
        .expect("torus contractible patch cut");
    assert_eq!(cut.face_iter().count(), 2, "patch cut yields two faces");
    assert_eq!(
        cut.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "torus patch cut shell is not closed"
    );
    let cut_polygon = merged_polygon(&cut, 0.01);
    let (open, non_manifold, inverted) = edge_watertightness(&cut_polygon);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "torus patch cut mesh is not watertight"
    );
    let cut_expected = 2.0 * PI * PI * 10.0 * 2.0 * 2.0 - torus_x_cap_volume(11.5, 10.0, 2.0);
    let cut_measured = cut_polygon.volume();
    assert!(
        (cut_measured - cut_expected).abs() <= cut_expected * 0.015,
        "torus patch cut volume {cut_measured:.6} vs analytic {cut_expected:.6}"
    );
    assert!(
        !has_self_intersection(&cut_polygon, 0.01),
        "torus patch cut mesh has self-intersections"
    );
}

#[test]
fn non_faceted_revolve_and_arc_sweep_face_counts() {
    let shaft_profile = line_profile(&[
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(4.0, 0.0, 0.0),
        Point3::new(4.0, 0.0, 3.0),
        Point3::new(2.5, 0.0, 3.0),
        Point3::new(2.5, 0.0, 5.0),
        Point3::new(1.5, 0.0, 8.0),
        Point3::new(1.5, 0.0, 10.0),
        Point3::new(0.0, 0.0, 10.0),
    ]);
    let shaft: TSolid = builder::revolve_analytic(
        &shaft_profile,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
    );
    let shaft_volume = PI * (48.0 + 12.5 + 12.25 + 4.5);
    let shaft_area = PI * 68.0 + 4.0 * PI * 10.0_f64.sqrt();
    assert_non_faceted_solid("turned shaft", &shaft, 7, shaft_volume, shaft_area);
    let shaft_step = step_text(&shaft);
    let shaft_table = Table::from_step(&shaft_step).expect("shaft STEP parses");
    assert!(shaft_step.contains("CYLINDRICAL_SURFACE"));
    assert!(shaft_step.contains("CONICAL_SURFACE"));
    assert!(shaft_step.contains("PLANE("));
    assert_eq!(shaft_table.cylindrical_surface.len(), 3);
    assert_eq!(shaft_table.conical_surface.len(), 1);
    assert_eq!(shaft_table.plane.len(), 3);
    assert!(shaft_table.surface_of_revolution.is_empty());

    let pulley_profile = closed_line_profile(&[
        Point3::new(4.0, 0.0, 0.0),
        Point3::new(10.0, 0.0, 0.0),
        Point3::new(10.0, 0.0, 2.0),
        Point3::new(7.0, 0.0, 3.0),
        Point3::new(10.0, 0.0, 4.0),
        Point3::new(10.0, 0.0, 6.0),
        Point3::new(4.0, 0.0, 6.0),
    ]);
    let pulley: TSolid = builder::revolve_analytic(
        &pulley_profile,
        Point3::origin(),
        Vector3::unit_z(),
        Rad(2.0 * PI),
    );
    let pulley_volume = PI * (600.0 - 96.0 - 54.0);
    let pulley_area = PI * 296.0 + 34.0 * PI * 10.0_f64.sqrt();
    assert_non_faceted_solid("v-belt pulley", &pulley, 7, pulley_volume, pulley_area);
    let pulley_step = step_text(&pulley);
    let pulley_table = Table::from_step(&pulley_step).expect("pulley STEP parses");
    assert!(pulley_step.contains("CYLINDRICAL_SURFACE"));
    assert!(pulley_step.contains("CONICAL_SURFACE"));
    assert_eq!(pulley_table.cylindrical_surface.len(), 3);
    assert_eq!(pulley_table.conical_surface.len(), 2);
    assert_eq!(pulley_table.plane.len(), 2);

    let hyperbola = hyperbola_segment(
        Point3::origin(),
        Vector3::unit_x(),
        Vector3::unit_z(),
        3.0,
        4.0,
        -0.8,
        0.8,
    );
    let hyperboloid_profile = conic_profile(hyperbola);
    let hyperboloid: TSolid = builder::revolve_analytic(
        &hyperboloid_profile,
        Point3::origin(),
        Vector3::unit_z(),
        2.0 * PI,
    );
    let a = 3.0_f64;
    let b = 4.0_f64;
    let t_end = 0.8_f64;
    let hyperboloid_volume = 2.0 * PI * a * a * b * (t_end.sinh() + t_end.sinh().powi(3) / 3.0);
    let intervals = 4096usize;
    let step = 2.0 * t_end / intervals as f64;
    let lateral_integrand = |t: f64| {
        let dr = a * t.cosh();
        let ds = ((a * t.sinh()).powi(2) + (b * t.cosh()).powi(2)).sqrt();
        2.0 * PI * dr * ds
    };
    let mut simpson = lateral_integrand(-t_end) + lateral_integrand(t_end);
    for index in 1..intervals {
        let t = -t_end + step * index as f64;
        let coefficient = if index % 2 == 0 { 2.0 } else { 4.0 };
        simpson += coefficient * lateral_integrand(t);
    }
    let lateral_area = simpson * step / 3.0;
    let cap_radius = a * t_end.cosh();
    let hyperboloid_area = lateral_area + 2.0 * PI * cap_radius * cap_radius;
    assert_non_faceted_solid(
        "hyperboloid",
        &hyperboloid,
        3,
        hyperboloid_volume,
        hyperboloid_area,
    );
    let hyperboloid_step = step_text(&hyperboloid);
    let hyperboloid_table = Table::from_step(&hyperboloid_step).expect("hyperboloid STEP parses");
    assert!(hyperboloid_step.contains("SURFACE_OF_REVOLUTION"));
    assert!(hyperboloid_step.contains("RATIONAL_B_SPLINE_CURVE"));
    assert_eq!(hyperboloid_table.surface_of_revolution.len(), 1);
    assert_eq!(hyperboloid_table.plane.len(), 2);

    let sweep_angle = 350.0_f64.to_radians();
    let profile_center = Point3::new(10.0, 0.0, 0.0);
    let profile_start = Point3::new(12.0, 0.0, 0.0);
    let profile_circle: Wire =
        primitive::circle(profile_start, profile_center, Vector3::unit_y(), 2);
    let sweep: TSolid = builder::sweep_along_arc_analytic(
        &profile_circle,
        Point3::origin(),
        Vector3::unit_z(),
        Rad(sweep_angle),
    );
    let fraction = sweep_angle / (2.0 * PI);
    let sweep_volume = 2.0 * PI * PI * 10.0 * 4.0 * fraction;
    let sweep_area = 4.0 * PI * PI * 10.0 * 2.0 * fraction + 2.0 * PI * 4.0;
    assert_non_faceted_solid(
        "350 degree circle sweep",
        &sweep,
        3,
        sweep_volume,
        sweep_area,
    );
    assert_eq!(
        sweep
            .face_iter()
            .filter(|face| matches!(face.surface(), Surface::ToroidalSurface(_)))
            .count(),
        1,
        "circle sweep must keep one toroidal face"
    );
    assert_eq!(
        sweep
            .face_iter()
            .filter(|face| matches!(face.surface(), Surface::Plane(_)))
            .count(),
        2,
        "circle sweep must keep two planar caps"
    );
    let sweep_step = step_text(&sweep);
    let sweep_table = Table::from_step(&sweep_step).expect("sweep STEP parses");
    assert!(sweep_step.contains("TOROIDAL_SURFACE"));
    assert_eq!(sweep_table.toroidal_surface.len(), 1);
    assert_eq!(sweep_table.plane.len(), 2);

    let profile_face = builder::try_attach_plane::<Curve, Surface>(vec![profile_circle.clone()])
        .expect("circular profile plane");
    let sweep_from_face: TSolid = builder::sweep_along_arc_analytic(
        &profile_face,
        Point3::origin(),
        Vector3::unit_z(),
        Rad(sweep_angle),
    );
    assert_eq!(sweep_from_face.face_iter().count(), 3);
    assert_eq!(
        solid_fingerprint(&sweep, 0.01),
        solid_fingerprint(&sweep_from_face, 0.01),
        "wire and face sweep inputs must produce the same solid"
    );
}

#[test]
fn primitives_boolean_parallel_bit_exact() {
    let run = |threads: usize| -> (Fingerprint, Fingerprint, Fingerprint) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool");
        pool.install(|| {
            let ring = build_ring_union();
            let torus: TSolid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
            let box_top: TSolid = primitive::cuboid(BoundingBox::from_iter([
                Point3::new(-20.0, -20.0, 0.0),
                Point3::new(20.0, 20.0, 20.0),
            ]));
            let half =
                truck_craft_solid::and(&torus, &box_top, 0.05).expect("parallel torus band cut");
            let box_patch: TSolid = primitive::cuboid(BoundingBox::from_iter([
                Point3::new(11.5, -5.0, -5.0),
                Point3::new(13.0, 5.0, 5.0),
            ]));
            let cut = truck_craft_solid::difference(&torus, &box_patch, 0.05)
                .expect("parallel torus patch cut");
            (
                solid_fingerprint(&ring, 0.01),
                solid_fingerprint(&half, 0.01),
                solid_fingerprint(&cut, 0.01),
            )
        })
    };
    let one = run(1);
    let many = run(4);
    assert_eq!(
        one, many,
        "primitive Boolean outputs must be bit-identical across thread counts"
    );
}

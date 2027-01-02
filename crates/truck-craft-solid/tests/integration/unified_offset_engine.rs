//! Acceptance tests for the unified analytic offset/thickening/shelling engine.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{
    OffsetSide, ShellError, ShellSide, offset_solid, offset_surface, shell_solid_with_side,
    thicken_surface,
};
use truck_craft_topology::Solid as TopologySolid;
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;
type TWire = truck_craft_modeling::Wire;
type TEdge = truck_craft_modeling::Edge;

fn step_text(solid: &TSolid) -> String {
    let compressed = solid.compress();
    CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-offset-test".to_owned(),
            ..Default::default()
        },
    )
    .to_string()
}

fn load_step_solid(text: &str) -> TSolid {
    let table = Table::from_step(text).expect("emitted STEP parses");
    let holder = table
        .manifold_solid_brep
        .values()
        .next()
        .expect("emitted STEP contains one solid");
    let compressed = table
        .to_compressed_solid(holder)
        .expect("emitted STEP solid compresses");
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> =
        TopologySolid::extract(compressed).expect("emitted STEP solid extracts");
    extracted
        .try_mapped(
            |point| Some(*point),
            |curve: &Curve3D| Curve::try_from(curve).ok(),
            |surface: &StepSurface| Surface::try_from(surface).ok(),
        )
        .expect("emitted STEP solid maps to modeling geometry")
}

fn merged_polygon(solid: &TSolid, tolerance: f64) -> PolygonMesh {
    let mut polygon = solid.triangulation(tolerance).to_polygon();
    polygon.put_together_same_attrs(TOLERANCE * 2.0);
    polygon.remove_degenerate_faces();
    polygon
}

fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::default();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::default();
    let bits = |value: f64| {
        if value == 0.0 { 0 } else { value.to_bits() }
    };
    for triangle in mesh.faces().triangle_iter() {
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = (bits(point.x), bits(point.y), bits(point.z));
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
    let (mut open, mut non_manifold, mut inverted) = (0, 0, 0);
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

fn has_self_intersection(mesh: &PolygonMesh, tolerance: f64) -> bool {
    let mut node_ids = HashMap::<(u64, u64, u64), usize>::default();
    let bits = |value: f64| {
        if value == 0.0 { 0 } else { value.to_bits() }
    };
    let mut triangles = Vec::<([usize; 3], [Point3; 3])>::new();
    for triangle in mesh.faces().triangle_iter() {
        let points = triangle.map(|vertex| mesh.positions()[vertex.pos]);
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = (bits(point.x), bits(point.y), bits(point.z));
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

fn point_in_triangle_2d(point: Point2, triangle: [Point2; 3], eps: f64) -> bool {
    let sign = |a: Point2, b: Point2| (b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x);
    let d0 = sign(triangle[0], triangle[1]);
    let d1 = sign(triangle[1], triangle[2]);
    let d2 = sign(triangle[2], triangle[0]);
    (d0 >= -eps && d1 >= -eps && d2 >= -eps) || (d0 <= eps && d1 <= eps && d2 <= eps)
}

fn coplanar_overlap(tri0: [Point3; 3], tri1: [Point3; 3], eps: f64) -> bool {
    let normal = (tri0[1] - tri0[0]).cross(tri0[2] - tri0[0]);
    let length = normal.magnitude();
    if length <= eps {
        return false;
    }
    let normal = normal / length;
    if tri1
        .iter()
        .any(|point| (*point - tri0[0]).dot(normal).abs() > eps)
    {
        return false;
    }
    let u = (tri0[1] - tri0[0]).normalize();
    let v = normal.cross(u).normalize();
    let project = |point: Point3| {
        let relative = point - tri0[0];
        Point2::new(relative.dot(u), relative.dot(v))
    };
    let a = tri0.map(project);
    let b = tri1.map(project);
    let edges = [
        (b[0], b[1]),
        (b[1], b[2]),
        (b[2], b[0]),
        (a[0], a[1]),
        (a[1], a[2]),
        (a[2], a[0]),
    ];
    for (p0, p1) in edges {
        for triangle in [a, b] {
            for index in 0..3 {
                let q0 = triangle[index];
                let q1 = triangle[(index + 1) % 3];
                let d = p1 - p0;
                let e = q1 - q0;
                let denominator = d.x * e.y - d.y * e.x;
                if denominator.abs() > eps {
                    let t = ((q0.x - p0.x) * e.y - (q0.y - p0.y) * e.x) / denominator;
                    let s = ((q0.x - p0.x) * d.y - (q0.y - p0.y) * d.x) / denominator;
                    if t > eps && t < 1.0 - eps && s > eps && s < 1.0 - eps {
                        return true;
                    }
                }
            }
        }
    }
    a.iter().any(|&point| point_in_triangle_2d(point, b, eps))
        || b.iter().any(|&point| point_in_triangle_2d(point, a, eps))
}

fn point_triangle_distance(point: Point3, triangle: [Point3; 3]) -> f64 {
    let [a, b, c] = triangle;
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return point.distance(a);
    }
    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return point.distance(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return point.distance(a + ab * v);
    }
    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return point.distance(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return point.distance(a + ac * w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return point.distance(b + (c - b) * w);
    }
    let denominator = 1.0 / (va + vb + vc);
    let v = vb * denominator;
    let w = vc * denominator;
    point.distance(a + ab * v + ac * w)
}

fn segment_triangle_intersect(a: Point3, b: Point3, tri: [Point3; 3], eps: f64) -> bool {
    let [p0, p1, p2] = tri;
    let normal = (p1 - p0).cross(p2 - p0);
    let length = normal.magnitude();
    if length <= eps {
        return false;
    }
    let normal = normal / length;
    let da = (a - p0).dot(normal);
    let db = (b - p0).dot(normal);
    if (da > eps && db > eps) || (da < -eps && db < -eps) {
        return false;
    }
    if da.abs() <= eps && db.abs() <= eps {
        return coplanar_overlap([a, b, p0], tri, eps);
    }
    let t = da / (da - db);
    if t < -eps || t > 1.0 + eps {
        return false;
    }
    let point = a + (b - a) * t;
    let u = (p1 - p0).normalize();
    let v = normal.cross(u).normalize();
    let project = |value: Point3| {
        let relative = value - p0;
        Point2::new(relative.dot(u), relative.dot(v))
    };
    point_in_triangle_2d(project(point), tri.map(project), eps)
}

fn triangles_intersect(tri0: [Point3; 3], tri1: [Point3; 3], eps: f64, scale: f64) -> bool {
    let eps = eps * scale;
    let mut distance = f64::INFINITY;
    for &point in &tri0 {
        for index in 0..3 {
            let tri = [tri1[0], tri1[index], tri1[(index + 1) % 3]];
            distance = distance.min(point_triangle_distance(point, tri));
        }
    }
    for &point in &tri1 {
        for index in 0..3 {
            let tri = [tri0[0], tri0[index], tri0[(index + 1) % 3]];
            distance = distance.min(point_triangle_distance(point, tri));
        }
    }
    if distance > eps {
        return false;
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
    .any(|(a, b, tri)| segment_triangle_intersect(a, b, tri, eps))
}

fn assert_clean_solid(label: &str, solid: &TSolid, tolerance: f64) {
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{label}: shell is not closed"
    );
    assert!(
        solid.is_geometric_consistent(),
        "{label}: B-rep is not geometrically consistent"
    );
    let polygon = merged_polygon(solid, tolerance);
    assert!(
        polygon.volume().is_finite() && polygon.volume() > 0.0,
        "{label}: volume {} is not positive",
        polygon.volume()
    );
    assert_eq!(
        edge_watertightness(&polygon),
        (0, 0, 0),
        "{label}: mesh is not watertight"
    );
    assert!(
        !has_self_intersection(&polygon, tolerance),
        "{label}: mesh has self intersections"
    );
}

fn assert_step_positive(label: &str, solid: &TSolid) {
    let text = step_text(solid);
    let reloaded = load_step_solid(&text);
    assert!(
        reloaded.is_geometric_consistent(),
        "{label}: STEP round-trip is not consistent"
    );
    let polygon = merged_polygon(&reloaded, 0.01);
    assert!(
        polygon.volume().is_finite() && polygon.volume() > 0.0,
        "{label}: STEP round-trip volume {} is not positive",
        polygon.volume()
    );
}

fn cuboid(min: [f64; 3], max: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64, division: usize) -> TSolid {
    let origin = Point3::new(cx, cy, z0);
    let rim: TWire = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        division,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * height)
}

fn sphere_hemisphere(center: Point3, radius: f64) -> TSolid {
    let sphere_surface: Surface =
        Surface::SphericalSurface(Processor::new(Sphere::new(center, radius)));
    let circle: TWire = primitive::circle(
        center + Vector3::unit_x() * radius,
        center,
        Vector3::unit_z(),
        8,
    );
    let dome = Face::new_unchecked(vec![circle.clone()], sphere_surface);
    let plane = Plane::new(
        center,
        center + Vector3::unit_x(),
        center - Vector3::unit_y(),
    );
    let cap = Face::new_unchecked(vec![circle.inverse()], plane.into());
    let shell = Shell::from(vec![dome, cap]);
    TSolid::try_new(vec![shell]).expect("hemisphere solid")
}

#[test]
fn thicken_sphere_skin() {
    let radius = 10.0_f64;
    let thickness = 2.0_f64;
    let sphere_surface: Surface =
        Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), radius)));
    let circle: TWire = primitive::circle(
        Point3::new(radius, 0.0, 0.0),
        Point3::origin(),
        Vector3::unit_z(),
        8,
    );
    let skin = Face::new_unchecked(vec![circle], sphere_surface);
    let solid = thicken_surface(&skin, thickness, OffsetSide::Outward).expect("sphere skin");
    let expected = 0.5 * 4.0 / 3.0 * PI * ((radius + thickness).powi(3) - radius.powi(3));
    let volume = merged_polygon(&solid, 0.01).volume();
    assert!(
        (volume - expected).abs() <= expected * 0.01,
        "sphere skin volume {volume} against {expected}"
    );
    assert_clean_solid("thicken sphere skin", &solid, 0.01);
    assert_step_positive("thicken sphere skin", &solid);
}

#[test]
fn thicken_torus_inner_half() {
    let center = Point3::origin();
    let axis = Vector3::unit_z();
    let major = 10.0_f64;
    let minor = 2.0_f64;
    let thickness = 1.0_f64;
    let profile: TWire = primitive::circle(
        Point3::new(major + minor, 0.0, 0.0),
        Point3::new(major, 0.0, 0.0),
        Vector3::unit_y(),
        4,
    );
    let half_torus: TSolid = builder::sweep_along_arc_analytic(&profile, center, axis, Rad(PI));
    let torus_face = half_torus
        .face_iter()
        .find(|face| matches!(face.surface(), Surface::ToroidalSurface(_)))
        .expect("toroidal face")
        .clone();
    let solid =
        thicken_surface(&torus_face, thickness, OffsetSide::Outward).expect("torus half skin");
    let expected = PI * PI * major * ((minor + thickness).powi(2) - minor.powi(2));
    let volume = merged_polygon(&solid, 0.01).volume();
    assert!(
        (volume - expected).abs() <= expected * 0.02,
        "torus half volume {volume} against {expected}"
    );
    assert_clean_solid("thicken torus inner half", &solid, 0.01);
}

#[test]
fn thicken_nurbs_patch_watertight() {
    let count = 6usize;
    let degree = 3usize;
    let mut knots = vec![0.0; degree + 1];
    (1..count - degree).for_each(|index| {
        knots.push(index as f64 / (count - degree) as f64);
    });
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    let knots = KnotVector::from(knots);
    let rows = (0..count)
        .map(|row| {
            (0..count)
                .map(|column| {
                    let u = row as f64 / 5.0;
                    let v = column as f64 / 5.0;
                    Point3::new(20.0 * u, 20.0 * v, 0.5 * (TAU * u).sin() * (TAU * v).sin())
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let surface = BsplineSurface::try_new((knots.clone(), knots), rows).expect("wavy surface");
    let vertices = builder::vertices([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(20.0, 0.0, 0.0),
        Point3::new(20.0, 20.0, 0.0),
        Point3::new(0.0, 20.0, 0.0),
    ]);
    let wire: TWire = wire![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
        builder::line(&vertices[2], &vertices[3]),
        builder::line(&vertices[3], &vertices[0]),
    ];
    let face = Face::new(vec![wire], surface.into());
    let solid = thicken_surface(&face, 1.0, OffsetSide::Outward).expect("nurbs patch thicken");
    assert_clean_solid("thicken nurbs patch", &solid, 0.02);
    assert!(
        merged_polygon(&solid, 0.02).volume() > 100.0,
        "nurbs patch thickened volume must be positive"
    );
}

#[test]
fn outward_shell_box_cylinder_and_sphere() {
    let thickness = 1.5_f64;
    let box_solid = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let top = box_solid
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 9.9))
        .expect("box top face")
        .id();
    let outward_box = shell_solid_with_side(&box_solid, &[top], thickness, ShellSide::Outward)
        .expect("outward box shell");
    let expected_box = (20.0 + 2.0 * thickness) * (20.0 + 2.0 * thickness) * (10.0 + thickness)
        - 20.0 * 20.0 * 10.0;
    let box_volume = merged_polygon(&outward_box, 0.01).volume();
    assert!(
        (box_volume - expected_box).abs() <= expected_box * 0.005,
        "outward box volume {box_volume} against {expected_box}"
    );
    assert_clean_solid("outward box", &outward_box, 0.01);

    let cylinder = cylinder_z(0.0, 0.0, 0.0, 8.0, 20.0, 8);
    let top = cylinder
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 19.9))
        .expect("cylinder top")
        .id();
    let outward_cylinder = shell_solid_with_side(&cylinder, &[top], thickness, ShellSide::Outward)
        .expect("outward cylinder shell");
    let expected_cylinder =
        PI * ((8.0 + thickness).powi(2) * (20.0 + thickness) - 8.0_f64.powi(2) * 20.0);
    let cylinder_volume = merged_polygon(&outward_cylinder, 0.01).volume();
    assert!(
        (cylinder_volume - expected_cylinder).abs() <= expected_cylinder * 0.01,
        "outward cylinder volume {cylinder_volume} against {expected_cylinder}"
    );
    assert_clean_solid("outward cylinder", &outward_cylinder, 0.02);

    let radius = 10.0_f64;
    let sphere = sphere_hemisphere(Point3::origin(), radius);
    let open = sphere
        .face_iter()
        .find(|face| matches!(face.surface(), Surface::Plane(_)))
        .expect("hemisphere cut face")
        .id();
    let outward_sphere = shell_solid_with_side(&sphere, &[open], thickness, ShellSide::Outward)
        .expect("outward sphere shell");
    let expected_sphere = 0.5 * 4.0 / 3.0 * PI * ((radius + thickness).powi(3) - radius.powi(3));
    let sphere_volume = merged_polygon(&outward_sphere, 0.01).volume();
    assert!(
        (sphere_volume - expected_sphere).abs() <= expected_sphere * 0.01,
        "outward sphere volume {sphere_volume} against {expected_sphere}"
    );
    assert_clean_solid("outward sphere", &outward_sphere, 0.01);
}

#[test]
fn offset_solid_analytic_box_and_cylinder() {
    for distance in [1.0_f64, -1.0] {
        let block = cuboid([0.0, 0.0, 0.0], [10.0, 20.0, 30.0]);
        let offset = offset_solid(&block, distance).expect("offset box");
        let (rx, ry, rz) = (
            10.0 + 2.0 * distance,
            20.0 + 2.0 * distance,
            30.0 + 2.0 * distance,
        );
        let expected = rx * ry * rz;
        let volume = merged_polygon(&offset, 0.01).volume();
        assert!(
            (volume - expected).abs() <= expected * 0.005,
            "offset box {distance} volume {volume} against {expected}"
        );
        assert!(
            offset
                .face_iter()
                .all(|face| matches!(face.surface(), Surface::Plane(_))),
            "offset box must keep analytic planes"
        );
        assert_eq!(offset.face_iter().count(), 6);
        assert_clean_solid("offset box", &offset, 0.01);
    }

    for distance in [1.0_f64, -1.0] {
        let cylinder: TSolid = primitive::cone(Point3::origin(), Vector3::unit_z(), 4.0, 4.0, 10.0);
        let offset = offset_solid(&cylinder, distance).expect("offset cylinder");
        let expected = PI * (4.0 + distance).powi(2) * (10.0 + 2.0 * distance);
        let volume = merged_polygon(&offset, 0.01).volume();
        assert!(
            (volume - expected).abs() <= expected * 0.01,
            "offset cylinder {distance} volume {volume} against {expected}"
        );
        assert!(
            offset
                .face_iter()
                .all(|face| face.surface().try_into_analytic_surface_kind().is_some()),
            "offset cylinder must keep analytic faces"
        );
        assert_clean_solid("offset cylinder", &offset, 0.01);
    }
}

#[test]
fn offset_surface_core_reports_vanishing_and_analytic_offsets() {
    let plane = Surface::Plane(Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    ));
    assert!(matches!(
        offset_surface(&plane, 2.0).expect("plane offset"),
        truck_craft_solid::OffsetSurface::Analytic(Surface::Plane(_))
    ));
    let sphere = Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), 2.0)));
    assert!(matches!(
        offset_surface(&sphere, -3.0).expect("sphere vanish"),
        truck_craft_solid::OffsetSurface::Vanished
    ));
    let cylinder = Surface::RevolutionSurface(Processor::new(RevolutionSurface::by_revolution(
        Curve::Line(Line(Point3::new(2.0, 0.0, 1.0), Point3::new(2.0, 0.0, 0.0))),
        Point3::origin(),
        Vector3::unit_z(),
    )));
    assert!(matches!(
        offset_surface(&cylinder, -1.0).expect("cylinder one"),
        truck_craft_solid::OffsetSurface::Analytic(Surface::RevolutionSurface(_))
    ));
    assert!(matches!(
        offset_surface(&cylinder, -2.0).expect("cylinder vanish"),
        truck_craft_solid::OffsetSurface::Vanished
    ));
}

fn solid_fingerprint(solid: &TSolid, tolerance: f64) -> (u64, u64, usize, usize) {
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
    let triangle_count = polygon.faces().triangle_iter().count();
    for triangle in polygon.faces().triangle_iter() {
        for vertex in triangle {
            feed(&vertex.pos.to_le_bytes());
        }
    }
    (
        polygon.volume().to_bits(),
        hash,
        solid.face_iter().count(),
        triangle_count,
    )
}

fn unique_edges(shell: &Shell) -> Vec<TEdge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &TEdge| known.id() == edge.id()) {
            edges.push(edge.clone());
        }
        edges
    })
}

fn filleted_corner_cube() -> TSolid {
    let cube: TSolid = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]);
    let mut shell = cube.boundaries()[0].clone();
    let corner = Point3::new(100.0, 100.0, 100.0);
    let edges: Vec<TEdge> = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            (front.point() - corner).magnitude() < 1.0e-9
                || (back.point() - corner).magnitude() < 1.0e-9
        })
        .collect();
    assert_eq!(edges.len(), 3);
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(vec![5.0, 5.0, 5.0]),
        ..Default::default()
    };
    fillet_edges(&mut shell, &edges, Some(&options)).expect("3-edge corner fillet");
    TSolid::try_new(vec![shell]).expect("filleted solid")
}

#[test]
fn shell_adjacent_open_faces_2_and_3() {
    let thickness = 1.0_f64;
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let top = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 9.9))
        .expect("top face")
        .id();
    let front = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().y < 0.1))
        .expect("front face")
        .id();
    let left = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().x < 0.1))
        .expect("left face")
        .id();
    let two_open = shell_solid_with_side(&block, &[top, front], thickness, ShellSide::Inward)
        .expect("two adjacent open faces");
    let expected_two =
        20.0 * 20.0 * 10.0 - (20.0 - 2.0 * thickness) * (20.0 - thickness) * (10.0 - thickness);
    let volume_two = merged_polygon(&two_open, 0.01).volume();
    assert!(
        (volume_two - expected_two).abs() <= expected_two * 0.01,
        "two adjacent open faces volume {volume_two} against {expected_two}"
    );
    assert_clean_solid("two adjacent open faces", &two_open, 0.01);

    let three_open =
        shell_solid_with_side(&block, &[top, front, left], thickness, ShellSide::Inward)
            .expect("three adjacent open faces");
    let expected_three = 20.0 * 20.0 * 10.0 - (20.0 - thickness).powi(2) * (10.0 - thickness);
    let volume_three = merged_polygon(&three_open, 0.01).volume();
    assert!(
        (volume_three - expected_three).abs() <= expected_three * 0.01,
        "three adjacent open faces volume {volume_three} against {expected_three}"
    );
    assert_clean_solid("three adjacent open faces", &three_open, 0.01);
}

#[test]
fn shell_sphere_open_at_cut() {
    let radius = 10.0_f64;
    let thickness = 1.0_f64;
    let sphere = sphere_hemisphere(Point3::origin(), radius);
    let open = sphere
        .face_iter()
        .find(|face| matches!(face.surface(), Surface::Plane(_)))
        .expect("cut face")
        .id();
    let hollow = shell_solid_with_side(&sphere, &[open], thickness, ShellSide::Inward)
        .expect("sphere open at cut");
    let expected = 0.5 * 4.0 / 3.0 * PI * (radius.powi(3) - (radius - thickness).powi(3));
    let volume = merged_polygon(&hollow, 0.01).volume();
    assert!(
        (volume - expected).abs() <= expected * 0.01,
        "sphere open shell volume {volume} against {expected}"
    );
    assert_clean_solid("sphere open shell", &hollow, 0.01);
    assert_step_positive("sphere open shell", &hollow);
}

#[test]
fn shell_after_3edge_fillet_both_regimes() {
    let filleted = filleted_corner_cube();
    let open = filleted
        .face_iter()
        .filter(|face| face.vertex_iter().all(|vertex| vertex.point().z > 99.0))
        .max_by_key(|face| face.vertex_iter().count())
        .expect("top open face")
        .id();
    let original_volume = merged_polygon(&filleted, 0.005).volume();
    let keep_inner_fillet = shell_solid_with_side(&filleted, &[open], 2.0, ShellSide::Inward)
        .expect("shell with surviving inner fillet");
    assert_clean_solid("fillet shell t < r", &keep_inner_fillet, 0.02);
    let thin_volume = merged_polygon(&keep_inner_fillet, 0.02).volume();
    assert!(
        thin_volume > 0.0 && thin_volume < original_volume,
        "fillet shell t < r volume {thin_volume} must stay inside input {original_volume}"
    );
    let vanished_fillet = shell_solid_with_side(&filleted, &[open], 6.0, ShellSide::Inward)
        .expect("shell with vanished inner fillet");
    assert_clean_solid("fillet shell t >= r", &vanished_fillet, 0.02);
    let cavity_volume = (100.0_f64 - 12.0).powi(2) * 94.0_f64;
    let expected = original_volume - cavity_volume;
    let thick_volume = merged_polygon(&vanished_fillet, 0.02).volume();
    assert!(
        (thick_volume - expected).abs() <= expected * 0.01,
        "fillet shell t >= r volume {thick_volume} against {expected}"
    );
    let error = shell_solid_with_side(&filleted, &[open], 51.0, ShellSide::Inward)
        .expect_err("wall too thick must fail closed");
    assert!(matches!(error, ShellError::WallTooThick), "{error}");
}

#[test]
fn offset_solid_vanished_fillet_face() {
    let filleted = filleted_corner_cube();
    let offset = offset_solid(&filleted, -6.0).expect("vanished fillet offset");
    assert_eq!(offset.face_iter().count(), 6, "sharp offset has six planes");
    assert!(
        offset
            .face_iter()
            .all(|face| matches!(face.surface(), Surface::Plane(_))),
        "vanished fillet offset must be planar"
    );
    let expected = 88.0_f64.powi(3);
    let volume = merged_polygon(&offset, 0.02).volume();
    assert!(
        (volume - expected).abs() <= expected * 0.005,
        "vanished fillet offset volume {volume} against {expected}"
    );
    assert_clean_solid("vanished fillet offset", &offset, 0.02);
}

type Fingerprint = (u64, u64, usize, usize);

#[test]
fn unified_offset_parallel_bit_exact() {
    let run = |threads: usize| -> (Fingerprint, Fingerprint) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool");
        pool.install(|| {
            let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
            let top = block
                .face_iter()
                .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 9.9))
                .expect("top")
                .id();
            let outward = shell_solid_with_side(&block, &[top], 1.5, ShellSide::Outward)
                .expect("outward shell");
            let offset = offset_solid(&block, 1.0).expect("offset");
            (
                solid_fingerprint(&outward, 0.01),
                solid_fingerprint(&offset, 0.01),
            )
        })
    };
    assert_eq!(
        run(1),
        run(4),
        "offset engine must be bit-exact across thread counts"
    );
}

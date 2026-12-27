//! Stage 2E-2 acceptance tests: vanished-face offset topology collapse,
//! deep multi-solid / skew curved Booleans, and dense disjoint-tool patterns.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::time::Instant;

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{difference, offset_solid, or};
use truck_craft_topology::Solid as TopologySolid;
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;
type TWire = truck_craft_modeling::Wire;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylinder_along(origin: Point3, axis: Vector3, radius: f64, height: f64) -> TSolid {
    primitive::cone(origin, axis, radius, radius, height)
}

fn cone_along(origin: Point3, axis: Vector3, r0: f64, r1: f64, height: f64) -> TSolid {
    primitive::cone(origin, axis, r0, r1, height)
}

fn merged_polygon(solid: &TSolid, tolerance: f64) -> PolygonMesh {
    let mut polygon = solid.triangulation(tolerance).to_polygon();
    polygon.put_together_same_attrs(TOLERANCE * 2.0);
    polygon.remove_degenerate_faces();
    polygon
}

fn mesh_area(mesh: &PolygonMesh) -> f64 {
    mesh.faces()
        .triangle_iter()
        .map(|tri| {
            let [a, b, c] = tri.map(|v| mesh.positions()[v.pos]);
            0.5 * (b - a).cross(c - a).magnitude()
        })
        .sum()
}

fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::default();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::default();
    let bits = |value: f64| if value == 0.0 { 0 } else { value.to_bits() };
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

fn point_in_triangle_2d(point: Point2, triangle: [Point2; 3], eps: f64) -> bool {
    let sign = |a: Point2, b: Point2| (b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x);
    let d0 = sign(triangle[0], triangle[1]);
    let d1 = sign(triangle[1], triangle[2]);
    let d2 = sign(triangle[2], triangle[0]);
    (d0 >= -eps && d1 >= -eps && d2 >= -eps) || (d0 <= eps && d1 <= eps && d2 <= eps)
}

fn segment_triangle_coplanar_2d(a: Point2, b: Point2, tri: [Point2; 3], eps: f64) -> bool {
    if point_in_triangle_2d(a, tri, -eps) || point_in_triangle_2d(b, tri, -eps) {
        return true;
    }
    let mid = a + (b - a) * 0.5;
    if point_in_triangle_2d(mid, tri, -eps) {
        return true;
    }
    let d = b - a;
    for index in 0..3 {
        let q0 = tri[index];
        let q1 = tri[(index + 1) % 3];
        let e = q1 - q0;
        let denom = d.x * e.y - d.y * e.x;
        if denom.abs() > eps {
            let t = ((q0.x - a.x) * e.y - (q0.y - a.y) * e.x) / denom;
            let s = ((q0.x - a.x) * d.y - (q0.y - a.y) * d.x) / denom;
            if t > eps && t < 1.0 - eps && s > eps && s < 1.0 - eps {
                return true;
            }
        }
    }
    false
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
    let u = (p1 - p0).normalize();
    let v = normal.cross(u).normalize();
    let project = |value: Point3| {
        let relative = value - p0;
        Point2::new(relative.dot(u), relative.dot(v))
    };
    if da.abs() <= eps && db.abs() <= eps {
        return segment_triangle_coplanar_2d(project(a), project(b), tri.map(project), eps);
    }
    let t = da / (da - db);
    if t <= eps || t >= 1.0 - eps {
        return false;
    }
    let point = a + (b - a) * t;
    point_in_triangle_2d(project(point), tri.map(project), -eps)
}

fn triangles_intersect(tri0: [Point3; 3], tri1: [Point3; 3], eps: f64, scale: f64) -> bool {
    let eps = eps * scale;
    let tri0_min = [
        tri0[0].x.min(tri0[1].x).min(tri0[2].x),
        tri0[0].y.min(tri0[1].y).min(tri0[2].y),
        tri0[0].z.min(tri0[1].z).min(tri0[2].z),
    ];
    let tri0_max = [
        tri0[0].x.max(tri0[1].x).max(tri0[2].x),
        tri0[0].y.max(tri0[1].y).max(tri0[2].y),
        tri0[0].z.max(tri0[1].z).max(tri0[2].z),
    ];
    let tri1_min = [
        tri1[0].x.min(tri1[1].x).min(tri1[2].x),
        tri1[0].y.min(tri1[1].y).min(tri1[2].y),
        tri1[0].z.min(tri1[1].z).min(tri1[2].z),
    ];
    let tri1_max = [
        tri1[0].x.max(tri1[1].x).max(tri1[2].x),
        tri1[0].y.max(tri1[1].y).max(tri1[2].y),
        tri1[0].z.max(tri1[1].z).max(tri1[2].z),
    ];
    if (0..3).any(|a| tri0_max[a] + eps < tri1_min[a] || tri1_max[a] + eps < tri0_min[a]) {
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

fn has_self_intersection(mesh: &PolygonMesh, tolerance: f64) -> bool {
    let mut node_ids = HashMap::<(u64, u64, u64), usize>::default();
    let bits = |value: f64| if value == 0.0 { 0 } else { value.to_bits() };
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

fn assert_clean_solid(label: &str, solid: &TSolid, tolerance: f64) -> PolygonMesh {
    for shell in solid.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell is not closed"
        );
    }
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
    polygon
}

fn assert_step_roundtrip(label: &str, solid: &TSolid) {
    let compressed = solid.compress();
    let text = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-stage2e-test".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    let table = Table::from_step(&text).unwrap_or_else(|e| panic!("{label}: STEP parse: {e:?}"));
    let holder = table
        .manifold_solid_brep
        .values()
        .next()
        .unwrap_or_else(|| panic!("{label}: STEP missing solid"));
    let reloaded_compressed = table
        .to_compressed_solid(holder)
        .unwrap_or_else(|e| panic!("{label}: STEP compress: {e:?}"));
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> =
        TopologySolid::extract(reloaded_compressed)
            .unwrap_or_else(|e| panic!("{label}: STEP extract: {e:?}"));
    let reloaded: TSolid = extracted
        .try_mapped(
            |point| Some(*point),
            |curve: &Curve3D| Curve::try_from(curve).ok(),
            |surface: &StepSurface| Surface::try_from(surface).ok(),
        )
        .unwrap_or_else(|| panic!("{label}: STEP map to modeling"));
    assert!(
        reloaded.is_geometric_consistent(),
        "{label}: STEP round-trip not consistent"
    );
    let polygon = merged_polygon(&reloaded, 0.05);
    assert!(
        polygon.volume().is_finite() && polygon.volume() > 0.0,
        "{label}: STEP round-trip non-positive volume {}",
        polygon.volume()
    );
}

fn build_turned_post() -> TSolid {
    // Profile in XZ plane revolved around Z:
    // Bottom (0,0,0) -> (5,0,0), cylinder to (5,0,17/3),
    // torus round r=1 centered at (4,0,17/3) to (4.8,0,94/15),
    // cone frustum to (2,0,10), top cap to (0,0,10).
    let z_cyl_top = 17.0 / 3.0;
    let r_cone_bot = 4.8;
    let z_cone_bot = 94.0 / 15.0;
    let v0 = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let v1 = builder::vertex(Point3::new(5.0, 0.0, 0.0));
    let v2 = builder::vertex(Point3::new(5.0, 0.0, z_cyl_top));
    let v3 = builder::vertex(Point3::new(r_cone_bot, 0.0, z_cone_bot));
    let v4 = builder::vertex(Point3::new(2.0, 0.0, 10.0));
    let v5 = builder::vertex(Point3::new(0.0, 0.0, 10.0));
    // Quarter-like arc of radius 1 centered at (4, 0, 17/3) in XZ plane from angle 0 to atan2(3, 4).
    let arc_angle = 3.0_f64.atan2(4.0);
    let round_curve = truck_craft_modeling::ellipse_arc(
        Point3::new(4.0, 0.0, z_cyl_top),
        Vector3::unit_x(),
        Vector3::unit_z(),
        1.0,
        1.0,
        0.0,
        arc_angle,
    );
    let round_edge = Edge::new_unchecked(&v2, &v3, round_curve);
    let profile: TWire = Wire::from(vec![
        builder::line(&v0, &v1),
        builder::line(&v1, &v2),
        round_edge,
        builder::line(&v3, &v4),
        builder::line(&v4, &v5),
    ]);
    builder::revolve_analytic(&profile, Point3::origin(), Vector3::unit_z(), TAU)
}

#[test]
fn offset_vanished_round_collapses_to_sharp_edge() {
    let post = build_turned_post();
    let shrunk = offset_solid(&post, -1.5).expect("turned-post shrunk past r=1 round");
    let polygon = assert_clean_solid("turned-post-shrunk", &shrunk, 0.01);

    // Verify exact analytic surfaces and closed-form volume/area.
    let mut cyl_radius = None;
    let mut z_bot = None;
    let mut z_top = None;
    let mut z_int = None;
    let mut r_top = None;
    for face in shrunk.face_iter() {
        match CanonicalSurface::recognize(&face.surface()) {
            Some(CanonicalSurface::Cylinder(cyl)) => {
                cyl_radius = Some(cyl.radius());
                for v in face.vertex_iter() {
                    let z = v.point().z;
                    z_int = Some(z_int.map_or(z, |cur: f64| cur.max(z)));
                }
            }
            Some(CanonicalSurface::Plane(plane)) => {
                let z = plane.origin().z;
                if z < 5.0 {
                    z_bot = Some(z);
                } else {
                    z_top = Some(z);
                    for v in face.vertex_iter() {
                        let r = v.point().x.hypot(v.point().y);
                        r_top = Some(r_top.map_or(r, |cur: f64| cur.max(r)));
                    }
                }
            }
            Some(CanonicalSurface::Cone(_)) => {}
            other => panic!("unexpected surviving surface kind: {other:?}"),
        }
    }
    let rp = cyl_radius.expect("surviving cylinder");
    let zb = z_bot.expect("surviving bottom plane");
    let zt = z_top.expect("surviving top plane");
    let zi = z_int.expect("sharp cylinder-cone edge");
    let rt = r_top.expect("top cone radius");
    let h1 = zi - zb;
    let h2 = zt - zi;
    let analytic_vol = PI * rp * rp * h1 + PI * h2 / 3.0 * (rp * rp + rp * rt + rt * rt);
    let slant = h2.hypot(rp - rt);
    let analytic_area = PI * rp * rp + 2.0 * PI * rp * h1 + PI * (rp + rt) * slant + PI * rt * rt;
    let expected_vol = 211.0757564_f64;
    let expected_area = 187.317462_f64;
    assert!(
        (analytic_vol - expected_vol).abs() <= 1.0e-6,
        "analytic volume {analytic_vol:.9} vs {expected_vol:.9}"
    );
    assert!(
        (analytic_area - expected_area).abs() <= 1.0e-6,
        "analytic area {analytic_area:.9} vs {expected_area:.9}"
    );
    // Also verify tessellated mesh matches closely.
    let mesh_vol = polygon.volume();
    let mesh_a = mesh_area(&polygon);
    assert!(
        (mesh_vol - expected_vol).abs() <= expected_vol * 0.005,
        "mesh volume {mesh_vol} vs {expected_vol}"
    );
    assert!(
        (mesh_a - expected_area).abs() <= expected_area * 0.005,
        "mesh area {mesh_a} vs {expected_area}"
    );
}

#[test]
fn skew_cylinders_and_countersink_counterbore() {
    // 1. Skew cylinders united: Z-cylinder at (0,0,0) + tilted/offset cylinder.
    let cyl_a = cylinder_along(Point3::new(0.0, 0.0, -5.0), Vector3::unit_z(), 2.0, 10.0);
    let skew_axis = Vector3::new(1.0, 0.0, 0.5).normalize();
    let cyl_b = cylinder_along(Point3::new(-5.0, 0.8, -2.5), skew_axis, 1.5, 12.0);
    let united = or(&cyl_a, &cyl_b, 0.05).expect("skew-cylinders-united");
    assert_clean_solid("skew-cylinders-united", &united, 0.05);
    assert_step_roundtrip("skew-cylinders-united", &united);

    // 2. Countersink undercutting a counterbore.
    let block = cuboid([-10.0, -10.0, 0.0], [10.0, 10.0, 10.0]);
    let countersink = cone_along(
        Point3::new(0.0, 0.0, 10.5),
        -Vector3::unit_z(),
        6.5,
        1.5,
        6.5,
    );
    let counterbore = cylinder_along(Point3::new(0.0, 0.0, 5.0), Vector3::unit_z(), 4.0, 6.0);
    let s1 = difference(&block, &countersink, 0.05).expect("countersink");
    let s2 = difference(&s1, &counterbore, 0.05).expect("countersink undercutting counterbore");
    assert_clean_solid("countersink-counterbore", &s2, 0.05);
    assert_step_roundtrip("countersink-counterbore", &s2);
}

#[test]
fn clevis_pocketed_tray_and_eye_across_bar() {
    // 1. Clevis: base block minus center fork slot, minus transverse pin bore through both ears.
    let body = cuboid([0.0, 0.0, 0.0], [20.0, 12.0, 14.0]);
    let slot = cuboid([8.0, 3.0, -1.0], [21.0, 9.0, 15.0]);
    let pin = cylinder_along(Point3::new(15.0, -1.0, 7.0), Vector3::unit_y(), 2.5, 14.0);
    let clevis_fork = difference(&body, &slot, 0.05).expect("clevis slot");
    let clevis = difference(&clevis_fork, &pin, 0.05).expect("clevis pin bore");
    let clevis_poly = assert_clean_solid("clevis", &clevis, 0.02);
    let expected_clevis = 20.0 * 12.0 * 14.0 - 12.0 * 6.0 * 14.0 - PI * 2.5 * 2.5 * 6.0;
    assert!(
        (clevis_poly.volume() - expected_clevis).abs() <= expected_clevis * 0.005,
        "clevis vol {} vs {expected_clevis}",
        clevis_poly.volume()
    );

    // 2. Pocketed tray: outer block minus two stepped pockets.
    let tray_outer = cuboid([0.0, 0.0, 0.0], [30.0, 20.0, 8.0]);
    let pocket_a = cuboid([2.0, 2.0, 3.0], [14.0, 18.0, 9.0]);
    let pocket_b = cuboid([16.0, 2.0, 2.0], [28.0, 18.0, 9.0]);
    let tray1 = difference(&tray_outer, &pocket_a, 0.05).expect("tray pocket a");
    let tray = difference(&tray1, &pocket_b, 0.05).expect("tray pocket b");
    let tray_poly = assert_clean_solid("pocketed-tray", &tray, 0.02);
    let expected_tray = 30.0 * 20.0 * 8.0 - 12.0 * 16.0 * 5.0 - 12.0 * 16.0 * 6.0;
    assert!(
        (tray_poly.volume() - expected_tray).abs() <= 1.0e-6,
        "pocketed-tray vol {} vs {expected_tray}",
        tray_poly.volume()
    );

    // 3. Eye across a bar: rectangular bar united with transverse cylinder boss, minus axial bore.
    let bar = cuboid([-15.0, -3.0, -2.0], [15.0, 3.0, 2.0]);
    let boss = cylinder_along(Point3::new(0.0, 0.0, -4.0), Vector3::unit_z(), 5.0, 8.0);
    let bore = cylinder_along(Point3::new(0.0, 0.0, -5.0), Vector3::unit_z(), 2.5, 10.0);
    let bar_boss = or(&bar, &boss, 0.05).expect("eye-across-bar union");
    let eye_bar = difference(&bar_boss, &bore, 0.05).expect("eye-across-bar bore");
    let eye_poly = assert_clean_solid("eye-across-bar", &eye_bar, 0.02);
    let y0 = 3.0_f64;
    let r = 5.0_f64;
    let chord_half_x = (r * r - y0 * y0).sqrt();
    let overlap_area_xy = 2.0 * (y0 * chord_half_x + r * r * (y0 / r).asin());
    let expected_eye =
        30.0 * 6.0 * 4.0 + PI * r * r * 8.0 - overlap_area_xy * 4.0 - PI * 2.5 * 2.5 * 8.0;
    assert!(
        (eye_poly.volume() - expected_eye).abs() <= expected_eye * 0.005,
        "eye-across-bar vol {} vs {expected_eye}",
        eye_poly.volume()
    );
}

fn build_slotted_panel_108() -> (TSolid, f64) {
    // 12 x 9 = 108 disjoint rectangular through-slots in a flat panel.
    let nx = 12usize;
    let ny = 9usize;
    let pitch_x = 10.0;
    let pitch_y = 10.0;
    let slot_w = 4.0;
    let slot_h = 4.0;
    let panel_x = nx as f64 * pitch_x + 4.0;
    let panel_y = ny as f64 * pitch_y + 4.0;
    let thick = 2.0;
    let mut panel = cuboid([0.0, 0.0, 0.0], [panel_x, panel_y, thick]);
    for ix in 0..nx {
        for iy in 0..ny {
            let x0 = 4.0 + ix as f64 * pitch_x;
            let y0 = 4.0 + iy as f64 * pitch_y;
            let slot = cuboid([x0, y0, -1.0], [x0 + slot_w, y0 + slot_h, thick + 1.0]);
            panel = difference(&panel, &slot, 0.05)
                .unwrap_or_else(|e| panic!("slot ({ix},{iy}) failed: {e:?}"));
        }
    }
    let expected = panel_x * panel_y * thick - (nx * ny) as f64 * slot_w * slot_h * thick;
    (panel, expected)
}

fn build_pin_fin_150() -> (TSolid, f64) {
    // 15 x 10 = 150 disjoint rectangular pin-fins on a heat sink base.
    let nx = 15usize;
    let ny = 10usize;
    let pitch_x = 6.0;
    let pitch_y = 6.0;
    let pin_w = 2.0;
    let pin_h = 8.0;
    let base_x = nx as f64 * pitch_x + 4.0;
    let base_y = ny as f64 * pitch_y + 4.0;
    let base_z = 3.0;
    let mut sink = cuboid([0.0, 0.0, 0.0], [base_x, base_y, base_z]);
    for ix in 0..nx {
        for iy in 0..ny {
            let x0 = 3.0 + ix as f64 * pitch_x;
            let y0 = 3.0 + iy as f64 * pitch_y;
            let pin = cuboid([x0, y0, base_z], [x0 + pin_w, y0 + pin_w, base_z + pin_h]);
            sink =
                or(&sink, &pin, 0.05).unwrap_or_else(|e| panic!("pin ({ix},{iy}) failed: {e:?}"));
        }
    }
    let expected = base_x * base_y * base_z + (nx * ny) as f64 * pin_w * pin_w * pin_h;
    (sink, expected)
}

#[test]
fn dense_pattern_slotted_panel_108_and_pin_fin_150() {
    let t0 = Instant::now();
    let (panel, expected_panel) = build_slotted_panel_108();
    let dt_panel = t0.elapsed();
    let panel_poly = assert_clean_solid("slotted-panel-108", &panel, 0.05);
    assert!(
        (panel_poly.volume() - expected_panel).abs() <= 1.0e-9 * expected_panel.max(1.0),
        "slotted-panel-108 vol {:.12} vs {:.12} (elapsed {dt_panel:?})",
        panel_poly.volume(),
        expected_panel
    );

    let t1 = Instant::now();
    let (sink, expected_sink) = build_pin_fin_150();
    let dt_sink = t1.elapsed();
    let sink_poly = assert_clean_solid("pin-fin-150", &sink, 0.05);
    assert!(
        (sink_poly.volume() - expected_sink).abs() <= 1.0e-9 * expected_sink.max(1.0),
        "pin-fin-150 vol {:.12} vs {:.12} (elapsed {dt_sink:?})",
        sink_poly.volume(),
        expected_sink
    );
    eprintln!("dense_pattern timings: 108 slots={dt_panel:?}, 150 pins={dt_sink:?}");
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

#[test]
fn stage2e_boolean_patterns_parallel_bit_exact() {
    let run_suite = || {
        let post = build_turned_post();
        let shrunk = offset_solid(&post, -1.5).expect("turned-post");
        let fp_post = solid_fingerprint(&shrunk, 0.02);

        let body = cuboid([0.0, 0.0, 0.0], [20.0, 12.0, 14.0]);
        let slot = cuboid([8.0, 3.0, -1.0], [21.0, 9.0, 15.0]);
        let pin = cylinder_along(Point3::new(15.0, -1.0, 7.0), Vector3::unit_y(), 2.5, 14.0);
        let clevis =
            difference(&difference(&body, &slot, 0.05).expect("slot"), &pin, 0.05).expect("clevis");
        let fp_clevis = solid_fingerprint(&clevis, 0.05);

        (fp_post, fp_clevis)
    };

    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool");
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread pool");

    let fp1 = pool1.install(run_suite);
    let fp4 = pool4.install(run_suite);
    assert_eq!(fp1, fp4, "threads=1 vs threads=4 must be bit-identical");
}

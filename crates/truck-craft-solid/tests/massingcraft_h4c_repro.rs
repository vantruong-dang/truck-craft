//! Regression tests for the MassingCraft H4c chained multi-hole baffle.

use std::collections::HashMap;
use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{difference_normalized, section_solid_by_plane};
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

fn cuboid(min: [f64; 3], max: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn revolved_cylinder_y(
    cx: f64,
    y0: f64,
    cz: f64,
    radius: f64,
    depth: f64,
    division: usize,
) -> TSolid {
    let origin = Point3::new(cx, y0, cz);
    let seed = builder::vertex(Point3::new(cx + radius, y0, cz));
    let rim: TWire = builder::revolve(
        &seed,
        origin,
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        division,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cap");
    builder::extrude(&base, Vector3::unit_y() * depth)
}

fn inverted_polygon_cylinder_y(
    cx: f64,
    y0: f64,
    cz: f64,
    radius: f64,
    depth: f64,
    sides: usize,
) -> TSolid {
    let vertices = builder::vertices((0..sides).map(|index| {
        let angle = 2.0 * PI * index as f64 / sides as f64;
        Point3::new(cx + radius * angle.cos(), y0, cz + radius * angle.sin())
    }));
    let wire: TWire = (0..sides)
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % sides]))
        .collect();
    let base = builder::try_attach_plane(&[wire]).expect("planar cap");
    builder::extrude(&base, Vector3::unit_y() * depth)
}

fn mk_plane(origin: Point3, normal: Vector3) -> Plane {
    let normal = normal.normalize();
    let helper = if normal.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u = normal.cross(helper).normalize();
    let v = normal.cross(u).normalize();
    Plane::new(origin, origin + u, origin + v)
}

fn recessed_baffle() -> TSolid {
    let cabinet = cuboid([0.0, 0.0, 0.0], [220.0, 260.0, 360.0]);
    let recess = cuboid([15.0, 0.0, 20.0], [205.0, 6.0, 340.0]);
    difference_normalized(&cabinet, &recess).expect("front recess")
}

fn recessed_baffle_with_three_holes() -> TSolid {
    let mut solid = recessed_baffle();
    let cutters = [
        revolved_cylinder_y(110.0, -5.0, 150.0, 65.0, 30.0, 4),
        revolved_cylinder_y(110.0, -5.0, 275.0, 25.0, 30.0, 4),
        revolved_cylinder_y(110.0, -5.0, 55.0, 20.0, 30.0, 4),
    ];
    for cutter in &cutters {
        solid = difference_normalized(&solid, cutter).expect("chained horn hole");
    }
    solid
}

#[test]
fn chained_multi_hole_recessed_baffle() {
    let solid = recessed_baffle_with_three_holes();
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "chained holes must keep a closed shell"
    );
    assert!(
        solid.is_geometric_consistent(),
        "chained holes must keep a consistent B-rep"
    );
    let polygon = merged_polygon(&solid, 0.02);
    assert_eq!(
        edge_watertightness(&polygon),
        (0, 0, 0),
        "chained holes mesh must be 0/0/0 watertight"
    );
    assert!(
        !has_self_intersection(&polygon, 0.02),
        "chained holes mesh must be self-intersection free"
    );
    let recessed_volume = 220.0 * 260.0 * 360.0 - 190.0 * 6.0 * 320.0;
    let holes_volume = PI * (65.0_f64.powi(2) + 25.0_f64.powi(2) + 20.0_f64.powi(2)) * 19.0;
    let expected = recessed_volume - holes_volume;
    let measured = polygon.volume();
    assert!(
        (measured - expected).abs() <= expected * 0.01,
        "baffle volume {measured} against expected {expected}"
    );

    let mut cylindrical_radii = Vec::new();
    let mut cylindrical_count = 0usize;
    for face in solid.face_iter() {
        match face_analytic_carrier(face) {
            Some(AnalyticSurfaceKind::Plane(_)) => {}
            Some(AnalyticSurfaceKind::Cylindrical(cylinder)) => {
                cylindrical_count += 1;
                assert!(
                    cylinder.axis().dot(Vector3::unit_y()).abs() >= 1.0 - 1.0e-6,
                    "hole cylinder axis must stay parallel to +Y"
                );
                cylindrical_radii.push(cylinder.radius());
            }
            other => panic!("unexpected analytic face carrier: {other:?}"),
        }
    }
    assert!(
        cylindrical_count >= 3,
        "all three hole cylinders must keep exact cylindrical carriers"
    );
    for radius in [65.0_f64, 25.0, 20.0] {
        assert!(
            cylindrical_radii
                .iter()
                .any(|candidate| (candidate - radius).abs() <= 1.0e-4),
            "missing cylindrical carrier radius {radius}"
        );
    }

    let unique_edges: Vec<TEdge> = solid.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &TEdge| known.id() == edge.id()) {
            edges.push(edge);
        }
        edges
    });
    let mut circular_radii = Vec::new();
    for edge in &unique_edges {
        match edge_analytic_curve(edge) {
            Some(AnalyticCurveKind::Line(_)) => {}
            Some(AnalyticCurveKind::Circle(circle)) => {
                assert!(
                    circle.axis.dot(Vector3::unit_y()).abs() >= 1.0 - 1.0e-5,
                    "hole rim circle axis must stay parallel to +Y"
                );
                circular_radii.push(circle.radius);
            }
            other => panic!("unexpected analytic edge curve: {other:?}"),
        }
    }
    for radius in [65.0_f64, 25.0, 20.0] {
        assert!(
            circular_radii
                .iter()
                .any(|candidate| (candidate - radius).abs() <= 1.0e-4),
            "missing circular rim edge radius {radius}"
        );
    }

    let section_plane = mk_plane(Point3::new(0.0, 15.0, 0.0), Vector3::unit_y());
    let section = section_solid_by_plane(&solid, section_plane).expect("planar section");
    let lines: Vec<&Line<Point3>> = section
        .iter()
        .filter_map(|curve| match curve {
            AnalyticCurveKind::Line(line) => Some(line),
            _ => None,
        })
        .collect();
    let circles: Vec<&AnalyticCircle> = section
        .iter()
        .filter_map(|curve| match curve {
            AnalyticCurveKind::Circle(circle) => Some(circle),
            _ => None,
        })
        .collect();
    assert_eq!(lines.len(), 4, "section frame must have four border lines");
    assert_eq!(circles.len(), 3, "section must cut all three horn holes");
    for radius in [65.0_f64, 25.0, 20.0] {
        assert!(
            circles
                .iter()
                .any(|circle| (circle.radius - radius).abs() <= 1.0e-4),
            "missing sectional circle radius {radius}"
        );
    }

    let step = step_text(&solid);
    let reloaded = load_step_solid(&step);
    assert!(reloaded.is_geometric_consistent());
    assert!(merged_polygon(&reloaded, 0.02).volume() > 0.0);
}

#[test]
fn inverted_operand_orientation_still_cuts() {
    let mut solid = recessed_baffle();
    for (center_z, radius, sides) in [(150.0, 65.0, 32), (275.0, 25.0, 32), (55.0, 20.0, 32)] {
        let cutter = inverted_polygon_cylinder_y(110.0, -5.0, center_z, radius, 30.0, sides);
        assert!(
            cutter.triangulation(0.05).to_polygon().volume() < 0.0,
            "regression setup must supply an inverted cutter shell"
        );
        solid = difference_normalized(&solid, &cutter).expect("inverted cutter difference");
    }
    assert_eq!(solid.boundaries().len(), 1);
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let polygon = merged_polygon(&solid, 0.05);
    assert_eq!(edge_watertightness(&polygon), (0, 0, 0));
    assert!(polygon.volume() > 0.0);
    assert!(polygon.volume() < 220.0 * 260.0 * 360.0);
}

#[test]
fn analytic_edge_classifier_recognizes_conics_and_splines() {
    let center = Point3::new(1.0, 2.0, 3.0);
    let ellipse = ellipse_arc(
        center,
        Vector3::unit_x(),
        Vector3::unit_y(),
        5.0,
        2.0,
        0.0,
        1.4,
    );
    let (t0, t1) = ellipse.range_tuple();
    let front = Vertex::new(ellipse.evaluate(t0));
    let back = Vertex::new(ellipse.evaluate(t1));
    let ellipse_edge = Edge::new_unchecked(&front, &back, ellipse);
    match edge_analytic_curve(&ellipse_edge) {
        Some(AnalyticCurveKind::Ellipse(fitted)) => {
            assert!((fitted.major_radius - 5.0).abs() <= 1.0e-4);
            assert!((fitted.minor_radius - 2.0).abs() <= 1.0e-4);
            assert!(fitted.center.distance(center) <= 1.0e-4);
        }
        other => panic!("expected ellipse classification, got {other:?}"),
    }

    let spline = BsplineCurve::new(
        KnotVector::bezier_knot(3),
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(4.0, 0.5, 1.5),
            Point3::new(6.0, 4.0, 0.5),
            Point3::new(9.0, 5.0, 3.0),
        ],
    );
    let front = Vertex::new(spline.evaluate(0.0));
    let back = Vertex::new(spline.evaluate(1.0));
    let spline_edge = Edge::new_unchecked(&front, &back, Curve::BsplineCurve(spline));
    assert!(matches!(
        edge_analytic_curve(&spline_edge),
        Some(AnalyticCurveKind::BSpline(_))
    ));
}

#[test]
fn normalized_boolean_tolerance_tracks_aabb_scale() {
    for scale in [0.001_f64, 1.0, 1000.0] {
        let plate = cuboid([0.0, 0.0, 0.0], [40.0 * scale, 4.0 * scale, 30.0 * scale]);
        let drill = revolved_cylinder_y(
            20.0 * scale,
            -scale,
            15.0 * scale,
            6.0 * scale,
            6.0 * scale,
            8,
        );
        let solid = difference_normalized(&plate, &drill).expect("scaled plate hole");
        let expected = (40.0 * 30.0 * 4.0 - PI * 36.0 * 4.0) * scale.powi(3);
        let measured = merged_polygon(&solid, 0.002 * scale).volume();
        assert!(
            (measured - expected).abs() <= expected.abs() * 0.01,
            "scale {scale}: volume {measured} against {expected}"
        );
        assert_eq!(
            solid.boundaries()[0].shell_condition(),
            ShellCondition::Closed
        );
    }
}

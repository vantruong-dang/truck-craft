//! Regression locks for the 1B.2b pole, thin-wall and micro-penetration fixes.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn boolean_tolerance(a: &Solid, b: &Solid) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in a
        .vertex_iter()
        .chain(b.vertex_iter())
        .map(|vertex| vertex.point())
    {
        min[0] = min[0].min(point.x);
        min[1] = min[1].min(point.y);
        min[2] = min[2].min(point.z);
        max[0] = max[0].max(point.x);
        max[1] = max[1].max(point.y);
        max[2] = max[2].max(point.z);
    }
    let diagonal =
        ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt();
    (1.0e-5 * diagonal).clamp(1.0e-6, 0.05)
}

fn v011_sphere(origin: [f64; 3], radius: f64) -> Solid {
    let center = Point3::new(origin[0], origin[1], origin[2]);
    let vertex = builder::vertex(Point3::new(origin[0], origin[1] + radius, origin[2]));
    let wire: Wire = builder::revolve(
        &vertex,
        center,
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let shell: Shell = builder::revolve_wire(
        &wire,
        center,
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        4,
    );
    Solid::try_new(vec![shell]).expect("sphere shell")
}

#[test]
fn sphere_thin_wall_keeps_clean_watertight_mesh_at_all_gaps() {
    for gap in [1.0e-2_f64, 1.0e-3, 1.0e-4] {
        let outer = v011_sphere([0.0, 0.0, 0.0], 0.1);
        let inner = v011_sphere([0.0, 0.0, 0.0], 0.1 - gap);
        let tolerance = boolean_tolerance(&outer, &inner);
        let solid = truck_craft_solid::difference(&outer, &inner, tolerance)
            .unwrap_or_else(|error| panic!("sphere thin wall gap={gap:.0e} refused: {error}"));
        let mesh_tolerance = (gap * 0.25).clamp(1.0e-7, 1.0e-2);
        let mesh = solid.triangulation(mesh_tolerance).to_polygon();
        assert!(
            mesh.faces().triangle_iter().count() > 0,
            "gap={gap:.0e}: empty mesh"
        );
        for triangle in mesh.faces().triangle_iter() {
            let points = triangle.map(|vertex| mesh.positions()[vertex.pos]);
            let normal = (points[1] - points[0]).cross(points[2] - points[0]);
            let area = 0.5 * normal.magnitude();
            assert!(
                area.is_finite() && area > 1.0e-16,
                "gap={gap:.0e}: degenerate triangle area={area:.3e}"
            );
            let centroid = Point3::from_vec(
                (points[0].to_vec() + points[1].to_vec() + points[2].to_vec()) / 3.0,
            );
            let radial = centroid.to_vec();
            let outer_shell = points[0].distance(Point3::origin()) > 0.1 - 0.5 * gap;
            let oriented = normal.dot(radial);
            let slack = 1.0e-9 * normal.magnitude() * radial.magnitude();
            assert!(
                if outer_shell {
                    oriented >= -slack
                } else {
                    oriented <= slack
                },
                "gap={gap:.0e}: inverted triangle on {} shell oriented={oriented:.3e} slack={slack:.3e}",
                if outer_shell { "outer" } else { "inner" }
            );
            assert!(
                2.0 * area * gap > 1.0e-10,
                "gap={gap:.0e}: sliver triangle area={area:.3e} below coplanar guard"
            );
        }
        let mut nodes = HashMap::<(i64, i64, i64), usize>::default();
        let mut edges = HashMap::<(usize, usize), usize>::default();
        for triangle in mesh.faces().triangle_iter() {
            let ids = triangle.map(|vertex| {
                let point = mesh.positions()[vertex.pos];
                let key = (
                    (point.x / 1.0e-8).round() as i64,
                    (point.y / 1.0e-8).round() as i64,
                    (point.z / 1.0e-8).round() as i64,
                );
                let next = nodes.len();
                *nodes.entry(key).or_insert(next)
            });
            for index in 0..3 {
                let a = ids[index];
                let b = ids[(index + 1) % 3];
                *edges.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        assert!(
            edges.values().all(|&uses| uses == 2),
            "gap={gap:.0e}: thin-wall mesh is not closed"
        );
    }
}

fn wavy_block(origin: [f64; 3], size: f64, amplitude: f64, height: f64) -> Solid {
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
                    Point3::new(
                        origin[0] + size * u,
                        origin[1] + size * v,
                        origin[2] + amplitude * (TAU * u).sin() * (TAU * v).sin(),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let surface = BsplineSurface::try_new((knots.clone(), knots), rows).expect("wavy surface");
    let vertices = builder::vertices([
        Point3::new(origin[0], origin[1], origin[2]),
        Point3::new(origin[0] + size, origin[1], origin[2]),
        Point3::new(origin[0] + size, origin[1] + size, origin[2]),
        Point3::new(origin[0], origin[1] + size, origin[2]),
    ]);
    let wire = wire![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
        builder::line(&vertices[2], &vertices[3]),
        builder::line(&vertices[3], &vertices[0]),
    ];
    let face = Face::new(vec![wire], surface.into());
    builder::extrude(&face, Vector3::unit_z() * height)
}

#[test]
fn micro_penetration_parallel_sheets_share_one_mesh_layout() {
    let size = 1.0_f64;
    let amplitude = 0.05_f64;
    let height = 0.4_f64;
    let delta = 1.0e-5_f64;
    let lower = wavy_block([0.0, 0.0, -height], size, amplitude, height);
    let upper_base = wavy_block([0.0, 0.0, 0.0], size, amplitude, height);
    let upper = builder::translated(&upper_base, Vector3::unit_z() * (-delta));
    let tolerance = boolean_tolerance(&lower, &upper);
    let solid =
        truck_craft_solid::and(&lower, &upper, tolerance).expect("micro-penetration intersection");
    let triangulated = solid.triangulation(2.5e-6);
    let mut big_faces = Vec::new();
    for face in triangulated.face_iter() {
        let Some(polygon) = face.surface() else {
            continue;
        };
        if polygon.faces().triangle_iter().count() > 1000 {
            big_faces.push(polygon.clone());
        }
    }
    assert_eq!(big_faces.len(), 2, "expected two wavy slab faces");
    let triangles: Vec<_> = big_faces
        .iter()
        .map(|mesh| mesh.faces().triangle_iter().count())
        .collect();
    let vertices: Vec<_> = big_faces
        .iter()
        .map(|mesh| mesh.positions().len())
        .collect();
    assert_eq!(
        triangles[0], triangles[1],
        "parallel wavy sheets tessellated with different triangle counts"
    );
    assert_eq!(
        vertices[0], vertices[1],
        "parallel wavy sheets tessellated with different vertex counts"
    );
    for mesh in &big_faces {
        for triangle in mesh.faces().triangle_iter() {
            let points = triangle.map(|vertex| mesh.positions()[vertex.pos]);
            let area = 0.5
                * (points[1] - points[0])
                    .cross(points[2] - points[0])
                    .magnitude();
            assert!(
                area.is_finite() && area > 1.0e-18,
                "degenerate slab triangle"
            );
        }
    }
}

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64, division: usize) -> Solid {
    let origin = Point3::new(cx, cy, z0);
    let rim = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        division,
    );
    let base = builder::try_attach_plane(&[rim]).expect("cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * height)
}

#[test]
fn scale_and_rigid_boolean_invariance_holds_across_orders_of_magnitude() {
    let plate = cuboid([-4.0, -3.0, -2.0], [6.0, 5.0, 3.0]);
    let tool = cylinder_z(1.5, -2.0, 0.0, 3.0, 7.0, 12);
    let reference = truck_craft_solid::difference(&plate, &tool, 0.05).expect("base cut");
    let reference_volume = reference.triangulation(0.01).to_polygon().volume();
    let reference_faces = reference.face_iter().count();
    for scale in [0.1_f64, 1.0, 10.0, 500.0] {
        let rotation = Matrix4::from_axis_angle(Vector3::unit_z(), Rad(0.37))
            * Matrix4::from_axis_angle(Vector3::unit_x(), Rad(-0.23));
        let matrix = Matrix4::from_translation(Vector3::new(1.3, -2.1, 0.7) * scale)
            * rotation
            * Matrix4::from_nonuniform_scale(scale, scale, scale);
        let scaled_plate = builder::transformed(&plate, matrix);
        let scaled_tool = builder::transformed(&tool, matrix);
        let tolerance = (0.05 * scale).clamp(1.0e-5, 1.0);
        let cut = truck_craft_solid::difference(&scaled_plate, &scaled_tool, tolerance)
            .unwrap_or_else(|error| panic!("scale {scale}: difference refused: {error}"));
        let mesh_tolerance = (0.01 * scale).max(1.0e-6);
        let polygon = cut.triangulation(mesh_tolerance).to_polygon();
        let expected = reference_volume * scale.powi(3);
        let residual = (polygon.volume() - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
        assert!(
            residual <= 1.0e-4,
            "scale {scale}: volume residual {residual:.3e}"
        );
        assert_eq!(
            cut.face_iter().count(),
            reference_faces,
            "scale {scale}: face count changed"
        );
    }
}

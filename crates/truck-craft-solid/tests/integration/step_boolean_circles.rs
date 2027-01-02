//! Regression guards for exact STEP circles on Boolean intersection curves.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{difference, or};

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

fn step_table(text: &str) -> Table {
    Table::from_step(text).unwrap_or_else(|error| {
        panic!(
            "emitted STEP must parse: {error}\n{}",
            &text[..text.len().min(400)]
        )
    })
}

fn mesh_volume(solid: &TSolid, tol: f64) -> f64 {
    solid.triangulation(tol).to_polygon().volume().abs()
}

fn sphere(radius: f64) -> TSolid {
    let origin = Point3::origin();
    let seed = builder::vertex(Point3::new(0.0, radius, 0.0));
    let wire: Wire = builder::revolve(
        &seed,
        origin,
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let shell: Shell = builder::revolve_wire(
        &wire,
        origin,
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        4,
    );
    TSolid::try_new(vec![shell]).expect("sphere shell must form a solid")
}

fn sphere_at(origin: [f64; 3], radius: f64) -> TSolid {
    let o = Point3::new(origin[0], origin[1], origin[2]);
    let seed = builder::vertex(Point3::new(origin[0], origin[1] + radius, origin[2]));
    let wire: Wire = builder::revolve(
        &seed,
        o,
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let shell: Shell =
        builder::revolve_wire(&wire, o, Vector3::unit_y(), builder::SweepAngle::Closed, 4);
    TSolid::try_new(vec![shell]).expect("sphere shell must form a solid")
}

fn block(min: [f64; 3], max: [f64; 3]) -> TSolid {
    let bbox = BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]);
    primitive::cuboid(bbox)
}

fn cylinder(origin: [f64; 3], axis: [f64; 3], radius: f64, height: f64) -> TSolid {
    let axis = Vector3::new(axis[0], axis[1], axis[2]).normalize();
    let origin = Point3::new(origin[0], origin[1], origin[2]);
    let candidate = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    let perpendicular = axis.cross(candidate).normalize();
    let start = origin + perpendicular * radius;
    let wire: Wire = primitive::circle(start, origin, axis, 2);
    let face: Face = builder::try_attach_plane(&[wire]).unwrap();
    builder::extrude(&face, axis * height)
}

fn boolean_tol(a: &TSolid, b: &TSolid) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in a.vertex_iter().chain(b.vertex_iter()).map(|v| v.point()) {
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

#[test]
fn boolean_step_round_trip_uses_exact_circles_and_preserves_volume() {
    let cube = block([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let drill = cylinder([5.0, 5.0, -1.0], [0.0, 0.0, 1.0], 3.0, 12.0);
    let box_minus_cylinder = difference(&cube, &drill, boolean_tol(&cube, &drill)).unwrap();

    let mut plate = block([0.0, 0.0, 0.0], [100.0, 20.0, 10.0]);
    for index in 1..=9 {
        let hole = cylinder(
            [10.0 * index as f64, 10.0, -1.0],
            [0.0, 0.0, 1.0],
            2.0,
            12.0,
        );
        plate = difference(&plate, &hole, boolean_tol(&plate, &hole)).unwrap();
    }

    let a = sphere(5.0);
    let b = sphere_at([7.0, 0.0, 0.0], 4.0);
    let c = sphere_at([10.0, 4.0, 0.0], 3.0);
    let ab = or(&a, &b, boolean_tol(&a, &b)).unwrap();
    let balls = or(&ab, &c, boolean_tol(&ab, &c)).unwrap();

    let cases: Vec<(&str, TSolid, f64, usize, Option<f64>)> = vec![
        (
            "box_minus_through_cylinder",
            box_minus_cylinder,
            1000.0 - PI * 9.0 * 10.0,
            4,
            Some(3.0),
        ),
        ("chain_of_three_balls", balls, 859.7791094624371, 1, None),
        (
            "drilled_plate",
            plate,
            100.0 * 20.0 * 10.0 - 9.0 * PI * 4.0 * 10.0,
            36,
            Some(2.0),
        ),
    ];
    for (name, solid, expected, min_circles, expected_radius) in cases {
        let volume = mesh_volume(&solid, 2.0e-3);
        assert!(
            (volume / expected - 1.0).abs() < 2.0e-3,
            "{name}: mesh volume {volume} against analytic {expected}"
        );
        let step = step_text(&solid);
        let table = step_table(&step);
        let shell = {
            let shell = table
                .shell
                .values()
                .next()
                .expect("emitted STEP must contain a shell");
            table
                .to_compressed_trimmed_shell(shell)
                .expect("emitted STEP shell must convert")
        };
        assert_eq!(
            shell.faces.len(),
            solid.face_iter().count(),
            "{name}: face count"
        );
        assert!(
            table.circle.len() >= min_circles,
            "{name}: expected at least {min_circles} exact CIRCLE entities, found {}",
            table.circle.len()
        );
        if let Some(radius) = expected_radius {
            assert!(
                table
                    .circle
                    .values()
                    .all(|circle| (circle.radius - radius).abs() < 1.0e-9),
                "{name}: circular intersection radius drifted"
            );
        } else {
            assert!(
                table
                    .circle
                    .values()
                    .all(|circle| circle.radius.is_finite() && circle.radius > 0.0),
                "{name}: invalid CIRCLE radius"
            );
        }
        assert!(
            shell.faces.iter().all(|face| !face.boundaries.is_empty()),
            "{name}: STEP round-trip produced a face with no boundary loop"
        );
        assert!(
            shell
                .faces
                .iter()
                .all(|face| face.boundaries.iter().all(|wire| wire.len() >= 2)),
            "{name}: STEP round-trip produced a loop with fewer than two edges"
        );
    }
}

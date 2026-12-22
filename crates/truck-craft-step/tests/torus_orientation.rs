//! Regression guards for STEP export orientation of revolved solids.

use std::f64::consts::PI;

use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_step::load::Table;
use truck_craft_step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};

type TSolid = truck_craft_modeling::Solid;

fn step_text(solid: &TSolid) -> String {
    let compressed = solid.compress();
    CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-test".to_owned(),
            time_stamp: "2026-01-01 00:00:00".to_owned(),
            ..Default::default()
        },
    )
    .to_string()
}

fn roundtrip_signed_volume(solid: &TSolid) -> f64 {
    let text = step_text(solid);
    let table =
        Table::from_step(&text).unwrap_or_else(|error| panic!("emitted STEP must parse: {error}"));
    let mut volume = 0.0;
    for shell in table.shell.values() {
        let compressed = table
            .to_compressed_trimmed_shell(shell)
            .expect("emitted STEP shell must convert");
        for face in &compressed.faces {
            let sign = if face.orientation { 1.0 } else { -1.0 };
            for wire in &face.boundaries {
                let mut points: Vec<Point3> = Vec::new();
                let mut push = |point: Point3| {
                    if points
                        .last()
                        .is_none_or(|last| last.distance2(point) > 1.0e-24)
                    {
                        points.push(point);
                    }
                };
                for edge_use in wire {
                    let edge = &compressed.edges[edge_use.index];
                    let (start_index, end_index) = if edge_use.orientation {
                        edge.vertices
                    } else {
                        (edge.vertices.1, edge.vertices.0)
                    };
                    let start = compressed.vertices[start_index];
                    let end = compressed.vertices[end_index];
                    let curve = &edge.curve;
                    let (t0, t1) = curve.range_tuple();
                    let mut samples: Vec<Point3> = (0..=32)
                        .map(|index| curve.evaluate(t0 + (t1 - t0) * index as f64 / 32.0))
                        .collect();
                    let first = *samples.first().expect("samples are non-empty");
                    let last = *samples.last().expect("samples are non-empty");
                    let forward = first.distance2(start) + last.distance2(end);
                    let reverse = first.distance2(end) + last.distance2(start);
                    if reverse < forward {
                        samples.reverse();
                    }
                    samples.into_iter().for_each(&mut push);
                }
                if points.len() >= 2
                    && points
                        .first()
                        .zip(points.last())
                        .is_some_and(|(first, last)| first.distance2(*last) <= 1.0e-24)
                {
                    points.pop();
                }
                if points.len() >= 3 {
                    let p0 = points[0];
                    for index in 1..points.len() - 1 {
                        let p1 = points[index];
                        let p2 = points[index + 1];
                        volume += sign * p0.to_vec().dot(p1.to_vec().cross(p2.to_vec())) / 6.0;
                    }
                }
            }
        }
    }
    volume
}

fn assert_positive_volume(label: &str, solid: &TSolid, expected: f64) {
    let mesh_volume = solid.triangulation(0.05).to_polygon().volume().abs();
    assert!(
        (mesh_volume / expected - 1.0).abs() < 5.0e-2,
        "{label}: source mesh volume {mesh_volume}, expected {expected}"
    );
    let volume = roundtrip_signed_volume(solid);
    assert!(
        volume > 0.0,
        "{label}: STEP round-trip signed volume must be positive, got {volume}"
    );
    assert!(
        volume > mesh_volume * 0.05,
        "{label}: STEP round-trip signed volume {volume} is degenerate against {mesh_volume}"
    );
}

fn torus(center: [f64; 3], major: f64, minor: f64) -> TSolid {
    let c = Point3::new(center[0], center[1], center[2]);
    let seed = builder::vertex(Point3::new(center[0] + major, center[1], center[2] + minor));
    let wire: Wire = builder::revolve(
        &seed,
        Point3::new(center[0] + major, center[1], center[2]),
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        2,
    );
    let shell: Shell =
        builder::revolve_wire(&wire, c, Vector3::unit_z(), builder::SweepAngle::Closed, 4);
    TSolid::new(vec![shell])
}

fn cone_frustum_z(r0: f64, r1: f64, height: f64) -> TSolid {
    let a = builder::vertex(Point3::new(r0, 0.0, 0.0));
    let b = builder::vertex(Point3::new(r1, 0.0, height));
    let c = builder::vertex(Point3::new(0.0, 0.0, height));
    let d = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let wire: Wire = Wire::from(vec![
        builder::line(&a, &b),
        builder::line(&b, &c),
        builder::line(&c, &d),
        builder::line(&d, &a),
    ]);
    let shell: Shell = builder::revolve_wire(
        &wire,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        4,
    );
    let mut solid = TSolid::new(vec![shell]);
    solid.not();
    solid
}

fn profile_washer(r0: f64, r1: f64, height: f64) -> Face {
    let verts = builder::vertices([
        Point3::new(r0, 0.0, 0.0),
        Point3::new(r1, 0.0, 0.0),
        Point3::new(r1, 0.0, height),
        Point3::new(r0, 0.0, height),
    ]);
    let wire: Wire = Wire::from(vec![
        builder::line(&verts[3], &verts[2]),
        builder::line(&verts[2], &verts[1]),
        builder::line(&verts[1], &verts[0]),
        builder::line(&verts[0], &verts[3]),
    ]);
    builder::try_attach_plane(&[wire]).unwrap()
}

fn revolved_washer() -> TSolid {
    let face = profile_washer(6.0, 10.0, 4.0);
    let mut solid: TSolid = builder::revolve(
        &face,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        4,
    );
    solid.not();
    solid
}

fn revolved_sector() -> TSolid {
    let face = profile_washer(6.0, 10.0, 4.0);
    let mut solid: TSolid = builder::revolve(
        &face,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Partial(Rad(std::f64::consts::FRAC_PI_2)),
        2,
    );
    solid.not();
    solid
}

#[test]
fn torus_exports_positive_signed_volume() {
    let horn = torus([0.0; 3], 5.0, 5.0);
    assert_positive_volume("horn_torus", &horn, 2.0 * PI * PI * 5.0 * 25.0);

    let outer = torus([0.0; 3], 6.0, 2.0);
    let inner = torus([0.0; 3], 6.0, 1.5);
    let hollowed = truck_craft_solid::difference(&outer, &inner, 0.05)
        .expect("hollowed torus difference must succeed");
    assert_positive_volume(
        "torus_hollowed",
        &hollowed,
        2.0 * PI * PI * 6.0 * (4.0 - 2.25),
    );
}

#[test]
fn inward_revolved_solids_still_export_positive_signed_volume() {
    assert_positive_volume(
        "cone_frustum",
        &cone_frustum_z(5.0, 2.0, 6.0),
        PI * 6.0 / 3.0 * (25.0 + 10.0 + 4.0),
    );
    assert_positive_volume(
        "revolved_washer",
        &revolved_washer(),
        PI * (100.0 - 36.0) * 4.0,
    );
    assert_positive_volume(
        "revolved_sector",
        &revolved_sector(),
        0.5 * PI / 2.0 * (100.0 - 36.0) * 4.0,
    );
}

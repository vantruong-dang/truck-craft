//! Regression for constant-radius fillet end edges staying on the exact round arc.

use monstertruck_io::step::load::Table;
use monstertruck_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use monstertruck_meshing::prelude::*;
use monstertruck_modeling::*;
use std::f64::consts::PI;

fn radial_deviation(shell: &Shell, z: f64, cx: f64, cy: f64, radius: f64) -> Option<f64> {
    shell
        .edge_iter()
        .filter_map(|edge| {
            let curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            let points: Vec<Point3> = (0..=200)
                .map(|i| curve.evaluate(t0 + (t1 - t0) * i as f64 / 200.0))
                .collect();
            let radial_distance =
                |point: Point3| ((point.x - cx).powi(2) + (point.y - cy).powi(2)).sqrt();
            let is_end_edge = points.iter().all(|point| {
                (point.z - z).abs() < 1.0e-9
                    && (radial_distance(*point) - radius).abs() < radius * 0.25
            });
            is_end_edge.then(|| {
                points
                    .iter()
                    .map(|point| (radial_distance(*point) - radius).abs())
                    .fold(0.0, f64::max)
            })
        })
        .reduce(f64::max)
}

#[test]
fn constant_radius_fillet_end_edges_are_circular() {
    let v = builder::vertex(Point3::origin());
    let e = builder::extrude(&v, Vector3::unit_x() * 10.0);
    let f = builder::extrude(&e, Vector3::unit_y() * 10.0);
    let cube: Solid = builder::extrude(&f, Vector3::unit_z() * 10.0);

    let mut shell = cube.boundaries()[0].clone();
    let edge = shell
        .edge_iter()
        .find(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            [a, b]
                .iter()
                .all(|p| (p.x - 10.0).abs() < 1.0e-9 && (p.y - 10.0).abs() < 1.0e-9)
        })
        .expect("vertical corner edge at x = y = 10");
    fillet_edges(&mut shell, &[edge], Some(&FilletOptions::constant(2.0))).expect("fillet");

    let end_deviation =
        radial_deviation(&shell, 0.0, 8.0, 8.0, 2.0).expect("bottom end edge of the round");
    let top_deviation =
        radial_deviation(&shell, 10.0, 8.0, 8.0, 2.0).expect("top end edge of the round");
    assert!(
        end_deviation <= 1.0e-6,
        "bottom end edge deviates from the exact radius by {end_deviation:.3e}"
    );
    assert!(
        top_deviation <= 1.0e-6,
        "top end edge deviates from the exact radius by {top_deviation:.3e}"
    );

    let expected_volume = 1000.0 - (4.0 - PI) * 10.0;
    let volume = shell.triangulation(0.0005).to_polygon().volume();
    assert!(
        (volume - expected_volume).abs() <= expected_volume * 5.0e-6,
        "volume {volume:.9} differs from exact {expected_volume:.9}"
    );

    let solid = Solid::try_new(vec![shell]).expect("blended shell is a solid");
    let compressed = solid.compress_with_parameter_curves(0.005);
    let step = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "fillet-edge-accuracy".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    let table = Table::from_step(&step).expect("filleted STEP export must parse");
    let step_shell = table
        .shell
        .values()
        .next()
        .expect("filleted STEP export must contain a shell");
    let reloaded = table
        .to_compressed_shell(step_shell)
        .expect("filleted STEP shell must reload");
    assert!(!reloaded.faces.is_empty(), "reloaded fillet has no faces");
}

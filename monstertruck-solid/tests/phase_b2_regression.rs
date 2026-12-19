//! Regression coverage for the Phase B.2 classic-boolean fixes.

use monstertruck_meshing::prelude::*;
use monstertruck_modeling::*;
use monstertruck_topology::shell::ShellCondition;
use std::collections::HashSet;
use std::f64::consts::PI;

const TOL: f64 = 0.05;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64, division: usize) -> Solid {
    let origin = Point3::new(cx, cy, z0);
    let rim: Wire = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        division,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * height)
}

fn euler(shell: &monstertruck_topology::Shell<Point3, Curve, Surface>) -> i128 {
    let vertices: HashSet<_> = shell.vertex_iter().map(|vertex| vertex.id()).collect();
    let edges: HashSet<_> = shell.edge_iter().map(|edge| edge.id()).collect();
    let faces = shell.face_iter().count() as i128;
    vertices.len() as i128 - edges.len() as i128 + faces
}

fn assert_closed_disk_complex(label: &str, solid: &Solid, expected_euler: Option<i128>) -> f64 {
    assert!(
        !solid.boundaries().is_empty(),
        "{label}: no boundary shells"
    );
    for shell in solid.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell is not closed and oriented"
        );
        let characteristic = euler(shell);
        assert!(
            characteristic <= 2 && characteristic.rem_euclid(2) == 0,
            "{label}: non-surface Euler characteristic {characteristic}"
        );
        if let Some(expected) = expected_euler {
            assert_eq!(
                characteristic, expected,
                "{label}: Euler characteristic {characteristic}, expected {expected}"
            );
        }
    }
    solid.triangulation(0.01).to_polygon().volume()
}

fn assert_volume(label: &str, actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= expected.abs() * relative,
        "{label}: volume {actual:.6}, expected {expected:.6} within {:.2}%",
        relative * 100.0
    );
}

#[test]
fn suite_a_coplanar_shapes_are_closed_and_disk_like() {
    let plate = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);

    let stack = cuboid([2.5, 2.5, 10.0], [7.5, 7.5, 15.0]);
    let union = monstertruck_solid::or(&plate, &stack, TOL).expect("centered stack union");
    let volume = assert_closed_disk_complex("centered stack union", &union, Some(2));
    assert_volume("centered stack union", volume, 1125.0, 1.0e-3);

    let notch = cuboid([0.0, 0.0, 8.0], [4.0, 4.0, 12.0]);
    let notched = monstertruck_solid::difference(&plate, &notch, TOL).expect("top-corner notch");
    let volume = assert_closed_disk_complex("top-corner notch", &notched, Some(2));
    assert_volume("top-corner notch", volume, 968.0, 1.0e-3);

    let pocket = cuboid([3.0, 3.0, 8.0], [7.0, 7.0, 12.0]);
    let pocketed = monstertruck_solid::difference(&plate, &pocket, TOL).expect("top-center pocket");
    let volume = assert_closed_disk_complex("top-center pocket", &pocketed, Some(2));
    assert_volume("top-center pocket", volume, 968.0, 1.0e-3);
}

#[test]
fn annular_boss_union_is_closed_and_disk_like() {
    let plate = cuboid([-10.0, -10.0, 0.0], [10.0, 10.0, 2.0]);
    let outer = cylinder_z(0.0, 0.0, 2.0, 5.0, 3.0, 8);
    let inner = cylinder_z(0.0, 0.0, 1.9, 2.0, 3.2, 8);
    let ring = monstertruck_solid::difference(&outer, &inner, TOL).expect("ring difference");
    assert_closed_disk_complex("ring difference", &ring, None);
    let result = monstertruck_solid::or(&plate, &ring, TOL).expect("annular boss union");
    let volume = assert_closed_disk_complex("annular boss union", &result, Some(2));
    assert_volume(
        "annular boss union",
        volume,
        800.0 + PI * (25.0 - 4.0) * 3.0,
        5.0e-3,
    );
}

#[test]
fn small_hole_at_small_scale_is_not_empty() {
    let scale = 0.01;
    let plate = cuboid([0.0, 0.0, 0.0], [80.0 * scale, 50.0 * scale, 2.0 * scale]);
    let drill = cylinder_z(
        40.0 * scale,
        25.0 * scale,
        -0.1 * scale,
        0.4 * scale,
        2.2 * scale,
        8,
    );
    let solid = monstertruck_solid::difference(&plate, &drill, 0.05 * scale)
        .expect("scaled small hole difference");
    assert_closed_disk_complex("scaled small hole", &solid, None);
}

#[test]
fn grazing_cylinder_plane_offsets_and_near_misses() {
    for offset in [0.99, 0.999, 0.9999] {
        let cylinder = cylinder_z(0.0, 0.0, 0.0, 1.0, 2.0, 64);
        let half_space = cuboid([-2.0, offset, -0.1], [2.0, 1.2, 2.1]);
        let result = monstertruck_solid::and(&cylinder, &half_space, TOL)
            .unwrap_or_else(|error| panic!("grazing offset {offset}: {error}"));
        let volume = assert_closed_disk_complex(&format!("grazing {offset}"), &result, None);
        assert!(volume > 0.0, "grazing offset {offset}: empty volume");
    }
    for offset in [1.0, 1.0001, 1.001, 1.01] {
        let cylinder = cylinder_z(0.0, 0.0, 0.0, 1.0, 2.0, 64);
        let half_space = cuboid([-2.0, offset, -0.1], [2.0, 1.2, 2.1]);
        assert!(
            monstertruck_solid::and(&cylinder, &half_space, TOL).is_err(),
            "zero-volume/near-miss offset {offset} must fail closed"
        );
    }
}

#[test]
fn disjoint_boolean_results_fail_closed_or_keep_both_shells() {
    let left = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let right = cuboid([2.0, 0.0, 0.0], [3.0, 1.0, 1.0]);

    assert!(
        monstertruck_solid::and(&left, &right, TOL).is_err(),
        "disjoint intersection must fail closed"
    );
    let union = monstertruck_solid::or(&left, &right, TOL).expect("disjoint union");
    assert_eq!(
        union.boundaries().len(),
        2,
        "disjoint union keeps both shells"
    );
    for shell in union.boundaries() {
        assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    }
    assert!(
        monstertruck_solid::difference(&left, &left, TOL).is_err(),
        "empty self-difference must fail closed"
    );
}

#[test]
fn sliver_union_and_near_miss_gaps() {
    let width = 1.0e-6;
    let left = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let right = cuboid([1.0 - width, 0.0, 0.0], [2.0 - width, 1.0, 1.0]);
    let sliver = monstertruck_solid::or(&left, &right, TOL).expect("sliver union");
    let volume = assert_closed_disk_complex("sliver union", &sliver, None);
    assert_volume("sliver union", volume, 2.0 - width, 1.0e-4);

    for gap in [1.0e-8, 2.0e-16] {
        let a = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        let start = 1.0 + gap;
        let b = cuboid([start, 0.0, 0.0], [start + 1.0, 1.0, 1.0]);
        let result = monstertruck_solid::or(&a, &b, TOL).expect("near-miss gap union");
        assert!(
            !result.boundaries().is_empty(),
            "near-miss gap {gap:e}: empty union"
        );
        for shell in result.boundaries() {
            assert_eq!(shell.shell_condition(), ShellCondition::Closed);
        }
        assert_eq!(
            result.boundaries().len(),
            2,
            "near-miss gap {gap:e}: one-ULP scale gap must keep both shells"
        );
    }
}

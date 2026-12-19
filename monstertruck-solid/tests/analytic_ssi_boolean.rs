//! Boolean regressions for analytic Plane/Cylinder/Sphere intersections.

use monstertruck_meshing::prelude::*;
use monstertruck_modeling::*;
use monstertruck_topology::shell::ShellCondition;
use std::f64::consts::PI;

const TOL: f64 = 0.05;

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64) -> Solid {
    let origin = Point3::new(cx, cy, z0);
    let rim: Wire = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        8,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * height)
}

fn cylinder_x(x0: f64, cy: f64, cz: f64, radius: f64, height: f64) -> Solid {
    let origin = Point3::new(x0, cy, cz);
    let rim: Wire = primitive::circle(
        Point3::new(x0, cy + radius, cz),
        origin,
        Vector3::unit_x(),
        8,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_x() * height)
}

fn assert_solid(label: &str, solid: &Solid, expected: f64) {
    assert!(
        solid.is_geometric_consistent(),
        "{label}: inconsistent geometry"
    );
    for shell in solid.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell is not closed"
        );
    }
    let volume = solid.triangulation(0.005).to_polygon().volume();
    let allowed = expected.abs() * 5.0e-3;
    assert!(
        (volume - expected).abs() <= allowed,
        "{label}: volume {volume:.6}, expected {expected:.6}"
    );
}

#[test]
fn cylinder_cylinder_tee_intersection_and_union() {
    let vertical = cylinder_z(0.0, 0.0, 0.0, 2.0, 10.0);
    let horizontal = cylinder_x(-5.0, 0.0, 5.0, 2.0, 10.0);
    let steinmetz = 16.0 * 2.0_f64.powi(3) / 3.0;

    let intersection =
        monstertruck_solid::and(&vertical, &horizontal, TOL).expect("tee intersection");
    assert_solid("tee intersection", &intersection, steinmetz);

    let cylinder_volume = PI * 4.0 * 10.0;
    let union = monstertruck_solid::or(&vertical, &horizontal, TOL).expect("tee union");
    assert_solid("tee union", &union, 2.0 * cylinder_volume - steinmetz);
}

#[test]
fn cylinder_through_plate_intersection() {
    let cylinder = cylinder_z(0.0, 0.0, 2.0, 3.0, 8.0);
    let plate = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(-4.0, -4.0, 0.0),
        Point3::new(4.0, 4.0, 10.0),
    ]));
    let intersection =
        monstertruck_solid::and(&cylinder, &plate, TOL).expect("cylinder-plate intersection");
    assert_solid("cylinder-plate intersection", &intersection, PI * 9.0 * 8.0);
}

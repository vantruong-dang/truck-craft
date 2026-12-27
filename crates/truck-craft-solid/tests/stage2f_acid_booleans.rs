//! Stage 2F-1 acceptance tests: seam / one-face curved Booleans, micro caps,
//! micro penetrations and related acid scenarios.

use truck_craft_geometry::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{clip_half_space_z, difference, or};
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;

fn cylinder_along(origin: Point3, axis: Vector3, radius: f64, height: f64) -> TSolid {
    primitive::cone(origin, axis, radius, radius, height)
}

fn assert_closed(label: &str, solid: &TSolid) {
    assert!(!solid.boundaries().is_empty(), "{label}: no shells");
    solid.boundaries().iter().for_each(|shell| {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell is not closed"
        );
    });
    assert!(
        solid.is_geometric_consistent(),
        "{label}: B-rep is not geometrically consistent"
    );
}

#[test]
fn acid6_sphere_1000_micro_cap_clip() {
    let sphere: TSolid = primitive::sphere(Point3::origin(), 500.0);
    let clip = Matrix4::from_translation(Vector3::new(0.0, 0.0, -499.99975));
    let cap = clip_half_space_z(&sphere, clip, true, 0.05).expect("micro cap clip");
    assert_closed("acid6 micro cap", &cap);
}

#[test]
fn acid10_micro_penetration_2e5_union() {
    let slab = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(-50.0, -50.0, 0.0),
        Point3::new(50.0, 50.0, 10.0),
    ]));
    let cyl = cylinder_along(Point3::new(0.0, 0.0, 10.0 - 0.00002), Vector3::unit_z(), 10.0, 50.0);
    let joined = or(&slab, &cyl, 0.05).expect("micro penetration union");
    assert_closed("acid10", &joined);
}

fn radial_hole(angle: f64, z: f64, radius: f64, start: f64, length: f64) -> TSolid {
    let dir = Vector3::new(angle.cos(), angle.sin(), 0.0);
    cylinder_along(Point3::new(0.0, 0.0, z) + dir * start, dir, radius, length)
}

#[test]
fn acid7_cone_6_holes_and_acid8_drum_24_holes() {
    let cone = primitive::cone(Point3::origin(), Vector3::unit_z(), 60.0, 30.0, 80.0);
    let holed = (0..6).fold(cone, |acc, i| {
        let a = std::f64::consts::TAU * f64::from(i) / 6.0;
        difference(&acc, &radial_hole(a, 40.0, 5.0, 15.0, 50.0), 0.05).expect("cone hole")
    });
    assert_closed("acid7", &holed);

    let drum = cylinder_along(Point3::origin(), Vector3::unit_z(), 30.0, 60.0);
    let drilled = (0..24).fold(drum, |acc, i| {
        let a = std::f64::consts::TAU * f64::from(i) / 24.0;
        difference(&acc, &radial_hole(a, 30.0, 3.0, 20.0, 20.0), 0.05).expect("drum hole")
    });
    assert_closed("acid8", &drilled);
}
#[test]
fn acid4_four_oblique_cross_holes() {
    let body = cylinder_along(Point3::origin(), Vector3::unit_z(), 25.0, 60.0);
    let drilled = (0..4).fold(body, |acc, i| {
        let a = std::f64::consts::FRAC_PI_2 * f64::from(i) + 0.3;
        let hole = cylinder_along(
            Point3::new(0.0, 0.0, 20.0 + 6.0 * f64::from(i)),
            Vector3::new(a.cos(), a.sin(), 0.2),
            4.0,
            40.0,
        );
        difference(&acc, &hole, 0.05).expect("oblique hole")
    });
    assert_closed("acid4", &drilled);
}
#[test]
fn probe_sequential() {
    let drum = cylinder_along(Point3::origin(), Vector3::unit_z(), 30.0, 60.0);
    let cone = primitive::cone(Point3::origin(), Vector3::unit_z(), 60.0, 30.0, 80.0);
    for (name, body, z, r, s, l, n) in [("cone5", cone, 40.0, 5.0, 15.0, 50.0, 6), ("drum3", drum, 30.0, 3.0, 20.0, 20.0, 24)] {
        let mut acc = body;
        for i in 0..n {
            let a = std::f64::consts::TAU * f64::from(i) / f64::from(n);
            match difference(&acc, &radial_hole(a, z, r, s, l), 0.05) {
                Ok(next) => acc = next,
                Err(e) => {
                    eprintln!("PROBE {name} hole {i} angle {a}: {e:?} faces {}", acc.face_iter().count());
                    break;
                }
            }
        }
    }
}
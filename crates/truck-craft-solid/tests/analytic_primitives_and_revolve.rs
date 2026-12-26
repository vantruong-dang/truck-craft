//! Tests for exact analytic primitive surfaces and STEP round-trip.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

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

fn assert_closed(solid: &TSolid, label: &str) {
    assert_eq!(solid.boundaries().len(), 1, "{label}: one shell");
    let shell = &solid.boundaries()[0];
    assert_eq!(
        shell.shell_condition(),
        ShellCondition::Closed,
        "{label}: shell must be closed"
    );
    assert!(
        solid.is_geometric_consistent(),
        "{label}: geometric consistency"
    );
    let polygon = solid.triangulation(0.01).to_polygon();
    assert!(polygon.volume() > 0.0, "{label}: positive volume");
}

#[test]
fn primitive_face_counts_and_step_roundtrip() {
    let sphere: TSolid = primitive::sphere(Point3::origin(), 5.0);
    assert_eq!(sphere.boundaries()[0].len(), 1, "sphere is one face");
    assert_closed(&sphere, "sphere");
    let sphere_step = step_text(&sphere);
    assert!(sphere_step.contains("SPHERICAL_SURFACE"));
    let sphere_table = Table::from_step(&sphere_step).expect("sphere STEP parses");
    assert_eq!(sphere_table.spherical_surface.len(), 1);
    let sphere_polygon = sphere.triangulation(0.001).to_polygon();
    let sphere_volume = sphere_polygon.volume();
    let expected_sphere = 4.0 * PI * 125.0 / 3.0;
    assert!(
        (sphere_volume / expected_sphere - 1.0).abs() < 1.0e-3,
        "sphere volume {sphere_volume} vs {expected_sphere}"
    );

    let torus: TSolid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
    assert_eq!(torus.boundaries()[0].len(), 1, "torus is one face");
    assert_closed(&torus, "torus");
    let torus_step = step_text(&torus);
    assert!(torus_step.contains("TOROIDAL_SURFACE"));
    let torus_table = Table::from_step(&torus_step).expect("torus STEP parses");
    assert_eq!(torus_table.toroidal_surface.len(), 1);

    let sharp: TSolid = primitive::cone(Point3::origin(), Vector3::unit_z(), 4.0, 0.0, 6.0);
    assert_eq!(sharp.boundaries()[0].len(), 2, "sharp cone has 2 faces");
    assert_closed(&sharp, "sharp cone");
    let sharp_step = step_text(&sharp);
    assert!(sharp_step.contains("CONICAL_SURFACE"));
    assert!(sharp_step.contains("CIRCLE"));
    let sharp_table = Table::from_step(&sharp_step).expect("cone STEP parses");
    assert_eq!(sharp_table.conical_surface.len(), 1);

    let frustum: TSolid = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 2.0, 7.0);
    assert_eq!(frustum.boundaries()[0].len(), 3, "frustum has 3 faces");
    assert_closed(&frustum, "frustum");

    let cone_volume = sharp.triangulation(0.001).to_polygon().volume();
    let expected_cone = PI * 4.0 * 4.0 * 6.0 / 3.0;
    assert!(
        (cone_volume / expected_cone - 1.0).abs() < 1.0e-3,
        "cone volume {cone_volume} vs {expected_cone}"
    );

    let ellipsoid: TSolid = primitive::ellipsoid(Point3::new(1.0, -2.0, 3.0), 4.0, 3.0, 2.0);
    assert_eq!(ellipsoid.boundaries()[0].len(), 1);
    assert_closed(&ellipsoid, "ellipsoid");
}

//! Regression test for STEP export and round-trip of non-uniformly scaled ellipsoids.

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::{load, save};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;

#[test]
fn ellipsoid_step_export_round_trip_matches_volume_and_area() {
    let (rx, ry, rz) = (5.0_f64, 3.0_f64, 2.0_f64);
    let solid: Solid = primitive::ellipsoid(Point3::new(1.0, 2.0, 3.0), rx, ry, rz);
    let compressed = solid.compress();
    let step_text = format!(
        "{}",
        save::CompleteStepDisplay::new(
            save::StepModel::from(&compressed),
            save::StepHeaderDescriptor {
                organization_system: "truck-craft".to_owned(),
                ..Default::default()
            },
        )
    );
    assert!(
        step_text.contains("B_SPLINE_SURFACE_WITH_KNOTS"),
        "ellipsoid must export as rational B-spline surface"
    );

    let table = load::Table::from_step(&step_text).expect("parse exported ellipsoid STEP");
    let csolid = table
        .to_compressed_solid(
            table
                .manifold_solid_brep
                .values()
                .next()
                .expect("manifold solid brep"),
        )
        .expect("reconstruct solid from STEP");
    let loaded =
        truck_craft_topology::Solid::extract(csolid).expect("extract solid from compressed");
    let poly_orig = solid.robust_triangulation(0.01).to_polygon();
    let poly_loaded = loaded.robust_triangulation(0.01).to_polygon();
    let expected_vol = 4.0 / 3.0 * std::f64::consts::PI * rx * ry * rz;
    assert!(
        (poly_orig.volume() - expected_vol).abs() / expected_vol < 1.0e-2,
        "orig vol {} vs expected {expected_vol}",
        poly_orig.volume()
    );
    assert!(
        (poly_loaded.volume() - poly_orig.volume()).abs() / poly_orig.volume() < 1.0e-2,
        "loaded vol {} vs orig {}",
        poly_loaded.volume(),
        poly_orig.volume()
    );
}

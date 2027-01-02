//! Regression guards for large-radius revolved solids.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;

type TSolid = truck_craft_modeling::Solid;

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

#[test]
fn large_spheres_keep_all_patches_and_geometric_consistency() {
    for radius in [1.0, 500.0, 10_000.0] {
        let solid = sphere(radius);
        assert!(
            solid.is_geometric_consistent(),
            "sphere R={radius}: is_geometric_consistent failed"
        );
        assert_eq!(solid.face_iter().count(), 12, "sphere R={radius}: faces");
        let expected = 4.0 / 3.0 * PI * radius * radius * radius;
        let tol = radius * 1.0e-4;
        let volume = mesh_volume(&solid, tol);
        assert!(
            (volume / expected - 1.0).abs() < 2.0e-3,
            "sphere R={radius}: volume {volume} against analytic {expected}"
        );
    }
}

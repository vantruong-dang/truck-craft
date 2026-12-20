//! Modeling a sphere
//!
//! Generated json file can be visualized by `simple-shape-viewer`, an example of `truck-craft-render`.

use std::f64::consts::PI;
use truck_craft_modeling::*;

fn main() {
    let v0 = builder::vertex(Point3::new(0.0, 0.5, 0.0));
    let wire: Wire = builder::revolve(
        &v0,
        Point3::origin(),
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let shell = builder::revolve_wire(
        &wire,
        Point3::origin(),
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        4,
    );
    let sphere = Solid::new(vec![shell]);
    let json = serde_json::to_vec_pretty(&sphere).unwrap();
    std::fs::write("sphere.json", json).unwrap();
}

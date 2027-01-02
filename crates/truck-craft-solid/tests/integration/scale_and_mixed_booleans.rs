//! Scale-invariant Boolean regression for Paper 1 (`1D.1`).

use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn boolean_tolerance(a: &Solid, b: &Solid) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in a
        .vertex_iter()
        .chain(b.vertex_iter())
        .map(|vertex| vertex.point())
    {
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

fn transform(angles_degrees: [f64; 3], translation: [f64; 3], scale: f64) -> Matrix4 {
    let [rx, ry, rz] = angles_degrees.map(f64::to_radians);
    let rotation = Matrix4::from_axis_angle(Vector3::unit_z(), Rad(rz))
        * Matrix4::from_axis_angle(Vector3::unit_y(), Rad(ry))
        * Matrix4::from_axis_angle(Vector3::unit_x(), Rad(rx));
    Matrix4::from_translation(Vector3::new(translation[0], translation[1], translation[2]))
        * rotation
        * Matrix4::from_nonuniform_scale(scale, scale, scale)
}

fn chain_inputs() -> [Solid; 5] {
    [
        cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
        cuboid([5.0, 0.0, 2.0], [14.0, 6.0, 8.0]),
        cuboid([3.0, 3.0, -1.0], [4.2, 4.2, 11.0]),
        cuboid([1.0, 1.0, 1.0], [9.0, 9.0, 9.0]),
        cuboid([0.0, 0.0, 0.0], [2.5, 2.5, 2.5]),
    ]
}

fn run_chain(inputs: &[Solid; 5], mesh_tolerance: f64) -> Solid {
    let mut solid = inputs[0].clone();
    for (index, tool) in inputs.iter().enumerate().skip(1) {
        let tolerance = boolean_tolerance(&solid, tool);
        solid = match index {
            1 => truck_craft_solid::or(&solid, tool, tolerance),
            2 => truck_craft_solid::difference(&solid, tool, tolerance),
            3 => truck_craft_solid::and(&solid, tool, tolerance),
            4 => truck_craft_solid::difference(&solid, tool, tolerance),
            _ => unreachable!(),
        }
        .unwrap_or_else(|error| panic!("chain step {index} refused: {error}"));
    }
    let polygon = solid.triangulation(mesh_tolerance).to_polygon();
    let mut merged = polygon;
    merged
        .put_together_same_attrs(TOLERANCE * 2.0)
        .remove_degenerate_faces()
        .remove_unused_attrs();
    assert_eq!(
        merged.shell_condition(),
        ShellCondition::Closed,
        "chain output must stay closed"
    );
    solid
}

fn volume(solid: &Solid, tolerance: f64) -> f64 {
    solid.triangulation(tolerance).to_polygon().volume()
}

#[test]
fn chained_boolean_invariance_multiscale() {
    let inputs = chain_inputs();
    let reference = run_chain(&inputs, 1.0e-2);
    let reference_volume = volume(&reference, 1.0e-2);
    let angles = [37.0_f64, 53.0, 19.0];
    for scale in [1.0e-3_f64, 1.0, 1.0e3] {
        let translation = [1.3 * scale, -2.1 * scale, 0.7 * scale];
        let matrix = transform(angles, translation, scale);
        let transformed: [Solid; 5] =
            std::array::from_fn(|index| builder::transformed(&inputs[index], matrix));
        let mesh_tolerance = (1.0e-2 * scale).max(1.0e-6);
        let solid = run_chain(&transformed, mesh_tolerance);
        let measured = volume(&solid, mesh_tolerance);
        let expected = reference_volume * scale.powi(3);
        let residual = (measured - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
        assert!(
            residual <= 1.0e-6,
            "scale {scale:.0e}: volume {measured:.9e} vs {expected:.9e}, relative {residual:.3e}"
        );
    }
}

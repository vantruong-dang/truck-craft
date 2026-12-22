//! Regression coverage for planar overlap Booleans with coplanar faces.

use truck_craft_geometry::prelude::WindingMesh;
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

const TOL: f64 = 0.05;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn mesh_volume(solid: &Solid, tol: f64) -> f64 {
    solid.triangulation(tol).to_polygon().volume()
}

fn step_text(solid: &Solid) -> String {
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

fn antipodal_gwn_audit(solid: &Solid, tol: f64) -> (usize, usize, usize) {
    let polygon = solid.triangulation(tol).to_polygon();
    let positions = polygon.positions();
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup = std::collections::BTreeMap::<[i64; 3], usize>::new();
    let triangles: Vec<[usize; 3]> = polygon
        .faces()
        .triangle_iter()
        .map(|triangle| {
            triangle.map(|vertex| {
                let point = positions[vertex.pos];
                let key = [
                    (point.x * 1.0e6).round() as i64,
                    (point.y * 1.0e6).round() as i64,
                    (point.z * 1.0e6).round() as i64,
                ];
                *lookup.entry(key).or_insert_with(|| {
                    vertices.push(point);
                    vertices.len() - 1
                })
            })
        })
        .collect();
    let winding = WindingMesh::new(&vertices, &triangles);
    let bounds: BoundingBox<Point3> = vertices.iter().copied().collect();
    let delta = (bounds.diameter() * 1.0e-3).max(1.0e-6);
    let stride = triangles.len().div_ceil(256).max(1);
    let mut flipped = 0usize;
    let mut open = 0usize;
    let mut nested = 0usize;
    for triangle in triangles.iter().step_by(stride) {
        let [a, b, c] = triangle.map(|index| vertices[index]);
        let normal = (b - a).cross(c - a);
        let length = normal.magnitude();
        if !length.is_finite() || length <= 0.0 {
            continue;
        }
        let normal = normal / length;
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        for side in [-1.0, 1.0] {
            let value = winding.winding_number(centroid + normal * (delta * side));
            if !value.is_finite() || (value - value.round()).abs() > 0.05 {
                open += 1;
            }
            if value < -0.5 {
                flipped += 1;
            }
            if value.abs() > 1.05 {
                nested += 1;
            }
        }
    }
    (flipped, open, nested)
}

fn assert_valid(label: &str, solid: &Solid, expected_volume: f64) {
    assert_eq!(
        solid.boundaries().len(),
        1,
        "{label}: expected one boundary shell"
    );
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{label}: shell must be closed and oriented"
    );
    assert!(
        solid.is_geometric_consistent(),
        "{label}: B-rep must be geometrically consistent"
    );
    let volume = mesh_volume(solid, 0.01);
    assert!(
        (volume - expected_volume).abs() <= expected_volume * 1.0e-6,
        "{label}: volume {volume}, expected {expected_volume}"
    );
    assert_eq!(
        antipodal_gwn_audit(solid, 0.01),
        (0, 0, 0),
        "{label}: antipodal GWN audit must be clean"
    );
}

fn assert_deterministic(
    label: &str,
    min_a: [f64; 3],
    max_a: [f64; 3],
    min_b: [f64; 3],
    max_b: [f64; 3],
    operation: fn(
        &Solid,
        &Solid,
        f64,
    ) -> std::result::Result<Solid, truck_craft_solid::ShapeOpsError>,
    expected_volume: f64,
) {
    let mut outputs = Vec::new();
    for _ in 0..3 {
        let a = cuboid(min_a, max_a);
        let b = cuboid(min_b, max_b);
        let result = operation(&a, &b, TOL)
            .unwrap_or_else(|error| panic!("{label}: Boolean failed: {error}"));
        assert_valid(label, &result, expected_volume);
        outputs.push(step_text(&result));
    }
    assert!(
        outputs[0] == outputs[1] && outputs[1] == outputs[2],
        "{label}: repeated runs must be bit-exact"
    );
}

#[test]
fn boxes_common_cut_and_union_on_two_axes() {
    let min_a = [0.0, 0.0, 0.0];
    let max_a = [10.0, 10.0, 10.0];
    let min_b = [5.0, 5.0, 0.0];
    let max_b = [15.0, 15.0, 10.0];
    assert_deterministic(
        "boxes_common",
        min_a,
        max_a,
        min_b,
        max_b,
        truck_craft_solid::and,
        250.0,
    );
    assert_deterministic(
        "boxes_cut",
        min_a,
        max_a,
        min_b,
        max_b,
        truck_craft_solid::difference,
        750.0,
    );
    assert_deterministic(
        "boxes_union",
        min_a,
        max_a,
        min_b,
        max_b,
        truck_craft_solid::or,
        1750.0,
    );
}

#[test]
fn boxes_common_cut_and_union_on_one_axis() {
    let min_a = [0.0, 0.0, 0.0];
    let max_a = [10.0, 10.0, 10.0];
    let min_b = [5.0, 0.0, 0.0];
    let max_b = [15.0, 10.0, 10.0];
    assert_deterministic(
        "boxes_common_one_axis",
        min_a,
        max_a,
        min_b,
        max_b,
        truck_craft_solid::and,
        500.0,
    );
    assert_deterministic(
        "boxes_cut_one_axis",
        min_a,
        max_a,
        min_b,
        max_b,
        truck_craft_solid::difference,
        500.0,
    );
    assert_deterministic(
        "boxes_union_one_axis",
        min_a,
        max_a,
        min_b,
        max_b,
        truck_craft_solid::or,
        1500.0,
    );
}

#[test]
fn nested_box_touching_one_face() {
    let min_a = [0.0, 0.0, 0.0];
    let max_a = [10.0, 10.0, 10.0];
    let min_b = [2.0, 2.0, 5.0];
    let max_b = [8.0, 8.0, 10.0];
    assert_deterministic(
        "nested_common",
        min_a,
        max_a,
        min_b,
        max_b,
        truck_craft_solid::and,
        180.0,
    );
    assert_deterministic(
        "nested_cut",
        min_a,
        max_a,
        min_b,
        max_b,
        truck_craft_solid::difference,
        820.0,
    );
    assert_deterministic(
        "nested_union",
        min_a,
        max_a,
        min_b,
        max_b,
        truck_craft_solid::or,
        1000.0,
    );
}

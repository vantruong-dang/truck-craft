//! Regression coverage for curved half-solid cuts through seams and poles.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::WindingMesh;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

fn block(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn sphere(origin: [f64; 3], radius: f64) -> Solid {
    let o = Point3::new(origin[0], origin[1], origin[2]);
    let seed = builder::vertex(Point3::new(origin[0], origin[1] + radius, origin[2]));
    let wire: Wire = builder::revolve(
        &seed,
        o,
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let shell: Shell =
        builder::revolve_wire(&wire, o, Vector3::unit_y(), builder::SweepAngle::Closed, 4);
    Solid::new(vec![shell])
}

fn torus(center: [f64; 3], major: f64, minor: f64) -> Solid {
    let c = Point3::new(center[0], center[1], center[2]);
    let seed = builder::vertex(Point3::new(center[0] + major, center[1], center[2] + minor));
    let wire: Wire = builder::revolve(
        &seed,
        Point3::new(center[0] + major, center[1], center[2]),
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        2,
    );
    let shell: Shell =
        builder::revolve_wire(&wire, c, Vector3::unit_z(), builder::SweepAngle::Closed, 4);
    Solid::new(vec![shell])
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

fn roundtrip_shell(
    text: &str,
) -> truck_craft_topology::compress::CompressedTrimmedShell<
    Point3,
    truck_craft_io::step::load::step_geometry::Curve3D,
    truck_craft_io::step::load::step_geometry::Surface,
    truck_craft_io::step::load::step_geometry::StepParameterCurve,
> {
    let table =
        Table::from_step(text).unwrap_or_else(|error| panic!("emitted STEP must parse: {error}"));
    let shell = table
        .shell
        .values()
        .next()
        .expect("emitted STEP must contain a shell");
    table
        .to_compressed_trimmed_shell(shell)
        .expect("emitted STEP shell must convert")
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

fn assert_half_solid(label: &str, solid: Solid, expected_volume: f64) {
    let solid = Solid::try_new(solid.into_boundaries())
        .unwrap_or_else(|error| panic!("{label}: Solid::try_new failed: {error}"));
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
    let volume = solid.triangulation(0.01).to_polygon().volume();
    assert!(
        (volume / expected_volume - 1.0).abs() < 5.0e-3,
        "{label}: volume {volume}, expected {expected_volume}"
    );
    assert_eq!(
        antipodal_gwn_audit(&solid, 0.02),
        (0, 0, 0),
        "{label}: antipodal GWN audit must be clean"
    );
    let step = step_text(&solid);
    let shell = roundtrip_shell(&step);
    assert_eq!(
        shell.faces.len(),
        solid.face_iter().count(),
        "{label}: STEP face count"
    );
    assert!(
        shell.faces.iter().all(|face| !face.boundaries.is_empty()),
        "{label}: STEP round-trip produced a face with no boundary loop"
    );
    assert!(
        shell
            .faces
            .iter()
            .all(|face| face.boundaries.iter().all(|wire| wire.len() >= 2)),
        "{label}: STEP round-trip produced a loop with fewer than two edges"
    );
}

#[test]
fn hemisphere_cut_through_sphere_seam() {
    let ball = sphere([0.0; 3], 5.0);
    let below = block([-10.0, -10.0, -10.0], [10.0, 10.0, 0.0]);
    let result =
        truck_craft_solid::difference(&ball, &below, 0.05).expect("hemisphere cut must succeed");
    assert_half_solid("hemisphere", result, 2.0 / 3.0 * PI * 5.0_f64.powi(3));
}

#[test]
fn half_torus_cut_through_torus_seam() {
    let ring = torus([0.0; 3], 10.0, 2.0);
    let half = block([-20.0, -20.0, -10.0], [0.0, 20.0, 10.0]);
    let result =
        truck_craft_solid::difference(&ring, &half, 0.05).expect("half torus cut must succeed");
    assert_half_solid("half_torus", result, PI * PI * 10.0 * 4.0);
}

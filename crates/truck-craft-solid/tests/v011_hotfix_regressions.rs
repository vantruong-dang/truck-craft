//! Regression guards for the v0.1.1 hotfix Boolean regressions.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::WindingMesh;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;

fn block(min: [f64; 3], size: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(min[0] + size[0], min[1] + size[1], min[2] + size[2]),
    ]))
}

fn block_center(center: [f64; 3], size: [f64; 3]) -> TSolid {
    block(
        [
            center[0] - size[0] * 0.5,
            center[1] - size[1] * 0.5,
            center[2] - size[2] * 0.5,
        ],
        size,
    )
}

fn cylinder(base: [f64; 3], dir: [f64; 3], radius: f64, height: f64) -> TSolid {
    let axis = Vector3::new(dir[0], dir[1], dir[2]).normalize();
    let origin = Point3::new(base[0], base[1], base[2]);
    let candidate = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    let perpendicular = axis.cross(candidate).normalize();
    let start = origin + perpendicular * radius;
    let wire: Wire = primitive::circle(start, origin, axis, 2);
    let face: Face = builder::try_attach_plane(&[wire]).unwrap();
    builder::extrude(&face, axis * height)
}

fn boolean_tol(a: &TSolid, b: &TSolid) -> f64 {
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
    (diagonal * 1.0e-5).clamp(1.0e-6, 0.05)
}

fn antipodal_gwn_audit(solid: &TSolid, tol: f64) -> (usize, usize, usize) {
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

fn assert_clean_solid(label: &str, solid: &TSolid, expected_volume: f64, volume_tol: f64) {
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
    let volume = solid.triangulation(0.02).to_polygon().volume();
    assert!(
        (volume / expected_volume - 1.0).abs() < volume_tol,
        "{label}: volume {volume}, expected {expected_volume}"
    );
    assert_eq!(
        antipodal_gwn_audit(solid, 0.02),
        (0, 0, 0),
        "{label}: antipodal GWN audit must be clean"
    );
}

/// WHY: Prevent recurring `NotClosedShell` regression on a half-cylinder boss
/// tangent to a planar cube face.
/// ROOT CAUSE: `coplanar::arrangement::same_place` checked only one direction
/// and omitted segment midpoints, misclassifying a straight edge and a curved
/// arc sharing endpoints as coincident.
/// INVARIANT: `same_place` requires symmetric polyline containment including
/// segment midpoints, keeping tangent boss unions `Closed`, consistent, and
/// GWN-clean.
/// GENERALIZATION: GENERAL (applies to any coplanar arrangement containing
/// straight and curved edges sharing endpoints).
#[test]
fn half_cylinder_boss_tangent_union() {
    let cube = block([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let boss = cylinder([10.0, 5.0, 0.0], [0.0, 0.0, 1.0], 5.0, 10.0);
    let result = truck_craft_solid::or(&cube, &boss, boolean_tol(&cube, &boss))
        .expect("tangent half-cylinder boss union must succeed");
    assert_clean_solid(
        "half_cylinder_boss_tangent",
        &result,
        1000.0 + 0.5 * PI * 25.0 * 10.0,
        5.0e-3,
    );
}

/// WHY: Guard multi-pad coplanar union on a planar block top face (`acid-3`
/// stage 2) against regressions in coplanar imprinting and arrangement.
/// ROOT CAUSE: Historical coplanar splitting/classification drift dropped or
/// misoriented pad boundary loops during sequential unions.
/// INVARIANT: All 6 sequential coplanar pad unions remain `Closed`, consistent,
/// GWN-clean, and match the exact analytical volume `144108.0`.
/// GENERALIZATION: GENERAL (applies to any sequential disjoint coplanar pad
/// union).
#[test]
fn acid3_stage2_union() {
    let mut part = block([0.0, 0.0, 0.0], [80.0, 60.0, 30.0]);
    for i in 0..3 {
        for j in 0..2 {
            let center = [20.0 + 20.0 * i as f64, 20.0 + 20.0 * j as f64, 31.0];
            let pad = block_center(center, [3.0, 3.0, 2.0]);
            part = truck_craft_solid::or(&part, &pad, boolean_tol(&part, &pad))
                .unwrap_or_else(|error| panic!("pad ({i},{j}) union failed: {error}"));
        }
    }
    assert_clean_solid("acid3_stage2", &part, 144108.0, 1.0e-5);
}

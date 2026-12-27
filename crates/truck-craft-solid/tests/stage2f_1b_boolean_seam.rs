//! Stage 2F-1b acceptance tests: micro-scale local tolerance (Root B) and
//! seam-crossing / sequential multi-hole curved Booleans (Root A).

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use truck_craft_geometry::prelude::{WindingMesh, *};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{clip_half_space_z, difference, or};
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;
type TWire = truck_craft_modeling::Wire;

fn cylinder_along(origin: Point3, axis: Vector3, radius: f64, height: f64) -> TSolid {
    primitive::cone(origin, axis, radius, radius, height)
}

fn radial_hole(angle: f64, z: f64, radius: f64, start: f64, length: f64) -> TSolid {
    let dir = Vector3::new(angle.cos(), angle.sin(), 0.0);
    cylinder_along(Point3::new(0.0, 0.0, z) + dir * start, dir, radius, length)
}

fn revolved_ring(r_in: f64, r_out: f64, height: f64) -> TSolid {
    let v0 = builder::vertex(Point3::new(r_in, 0.0, 0.0));
    let v1 = builder::vertex(Point3::new(r_out, 0.0, 0.0));
    let v2 = builder::vertex(Point3::new(r_out, 0.0, height));
    let v3 = builder::vertex(Point3::new(r_in, 0.0, height));
    let profile: TWire = Wire::from(vec![
        builder::line(&v0, &v1),
        builder::line(&v1, &v2),
        builder::line(&v2, &v3),
        builder::line(&v3, &v0),
    ]);
    builder::revolve_analytic(&profile, Point3::origin(), Vector3::unit_z(), TAU)
}

fn merged_polygon(solid: &TSolid, tolerance: f64) -> PolygonMesh {
    let mut polygon = solid.triangulation(tolerance).to_polygon();
    polygon.put_together_same_attrs(TOLERANCE * 2.0);
    polygon.remove_degenerate_faces();
    polygon
}

fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::default();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::default();
    let bits = |value: f64| if value == 0.0 { 0 } else { value.to_bits() };
    for triangle in mesh.faces().triangle_iter() {
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = (bits(point.x), bits(point.y), bits(point.z));
            let next = nodes.len();
            *nodes.entry(key).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        for (from, to) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let forward = from < to;
            let key = if forward { (from, to) } else { (to, from) };
            let entry = edges.entry(key).or_default();
            if forward {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    let (mut open, mut non_manifold, mut inverted) = (0, 0, 0);
    for &(forward, backward) in edges.values() {
        let uses = forward + backward;
        if uses == 1 {
            open += 1;
        } else if uses > 2 {
            non_manifold += 1;
        } else if forward != 1 || backward != 1 {
            inverted += 1;
        }
    }
    (open, non_manifold, inverted)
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

fn assert_valid_solid(label: &str, solid: &TSolid, mesh_tol: f64) -> PolygonMesh {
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
    let mesh = merged_polygon(solid, mesh_tol);
    let (open, non_manifold, inverted) = edge_watertightness(&mesh);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "{label}: mesh not watertight (open={open}, non_manifold={non_manifold}, inverted={inverted})"
    );
    assert_eq!(
        antipodal_gwn_audit(solid, mesh_tol),
        (0, 0, 0),
        "{label}: antipodal GWN audit not clean"
    );
    mesh
}

#[test]
fn root_b_acid6_sphere_1000_micro_cap_clip() {
    let sphere: TSolid = primitive::sphere(Point3::origin(), 500.0);
    let clip = Matrix4::from_translation(Vector3::new(0.0, 0.0, -499.99975));
    let cap = clip_half_space_z(&sphere, clip, true, 0.05).expect("acid-6 micro cap clip");
    assert!(!cap.boundaries().is_empty(), "acid-6: no shells");
    cap.boundaries().iter().for_each(|shell| {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "acid-6: shell not closed"
        );
    });
    assert!(cap.is_geometric_consistent(), "acid-6: not consistent");
    let h = 2.5e-4_f64;
    let r = 500.0_f64;
    let expected_vol = (PI / 3.0) * h * h * (3.0 * r - h);
    let vol = cap.triangulation(1.0e-5).to_polygon().volume();
    assert!(
        (vol / expected_vol - 1.0).abs() < 0.05,
        "acid-6: volume {vol:.9e} vs expected {expected_vol:.9e}"
    );
}

#[test]
fn root_b_acid10_micro_penetration_2e5_union() {
    let slab = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(-50.0, -50.0, 0.0),
        Point3::new(50.0, 50.0, 10.0),
    ]));
    let cyl = cylinder_along(
        Point3::new(0.0, 0.0, 10.0 - 2.0e-5),
        Vector3::unit_z(),
        10.0,
        50.0,
    );
    let joined = or(&slab, &cyl, 0.05).expect("acid-10 micro penetration union");
    let mesh = assert_valid_solid("acid-10", &joined, 0.05);
    let expected_vol = 100.0 * 100.0 * 10.0 + PI * 100.0 * (50.0 - 2.0e-5);
    let vol = mesh.volume();
    assert!(
        (vol / expected_vol - 1.0).abs() < 5.0e-3,
        "acid-10: volume {vol:.6} vs expected {expected_vol:.6}"
    );
}

#[test]
fn root_a_acid1_acid11_revolve_ring_seam_notch() {
    let ring = revolved_ring(10.0, 15.0, 8.0);
    // Radial notch Ø1.4 x 3 crossing the outer seam u = 0 / 2pi.
    let radial_notch = radial_hole(0.0, 4.0, 0.7, 13.5, 3.0);
    let notched = difference(&ring, &radial_notch, 0.05).expect("acid-1/11 radial seam notch");
    let mesh = assert_valid_solid("acid-1/11 radial seam notch", &notched, 0.05);
    assert!(mesh.volume() > 0.0);

    // Axial notch Ø1.4 x 3 crossing both the outer seam u = 0 / 2pi and the top rim.
    let axial_notch = cylinder_along(Point3::new(15.0, 0.0, 5.0), Vector3::unit_z(), 0.7, 3.0);
    let notched_top = difference(&ring, &axial_notch, 0.05).expect("acid-1/11 axial seam notch");
    let mesh_top = assert_valid_solid("acid-1/11 axial seam notch", &notched_top, 0.05);
    assert!(mesh_top.volume() > 0.0);
}

#[test]
fn root_a_acid7_cone_6_radial_holes() {
    let cone = primitive::cone(Point3::origin(), Vector3::unit_z(), 60.0, 30.0, 80.0);
    let holed = (0..6).fold(cone, |acc, i| {
        let a = TAU * f64::from(i) / 6.0;
        difference(&acc, &radial_hole(a, 40.0, 5.0, 15.0, 50.0), 0.05)
            .unwrap_or_else(|e| panic!("acid-7 cone hole {i} failed: {e}"))
    });
    let mesh = assert_valid_solid("acid-7", &holed, 0.1);
    assert!(mesh.volume() > 0.0);
}

#[test]
fn root_a_acid8_cylinder_24_radial_holes() {
    let drum = cylinder_along(Point3::origin(), Vector3::unit_z(), 30.0, 60.0);
    let drilled = (0..24).fold(drum, |acc, i| {
        let a = TAU * f64::from(i) / 24.0;
        difference(&acc, &radial_hole(a, 30.0, 3.0, 20.0, 20.0), 0.05)
            .unwrap_or_else(|e| panic!("acid-8 drum hole {i} failed: {e}"))
    });
    let mesh = assert_valid_solid("acid-8", &drilled, 0.1);
    assert!(mesh.volume() > 0.0);
}

#[test]
fn root_a_acid4_four_oblique_cross_holes() {
    let body = cylinder_along(Point3::origin(), Vector3::unit_z(), 25.0, 60.0);
    let drilled = (0..4).fold(body, |acc, i| {
        let a = FRAC_PI_2 * f64::from(i) + 0.3;
        let hole = cylinder_along(
            Point3::new(0.0, 0.0, 20.0 + 6.0 * f64::from(i)),
            Vector3::new(a.cos(), a.sin(), 0.2),
            4.0,
            40.0,
        );
        difference(&acc, &hole, 0.05)
            .unwrap_or_else(|e| panic!("acid-4 oblique hole {i} failed: {e}"))
    });
    let mesh = assert_valid_solid("acid-4", &drilled, 0.1);
    assert!(mesh.volume() > 0.0);
}

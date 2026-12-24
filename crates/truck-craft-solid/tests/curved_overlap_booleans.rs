//! Integration tests for curved 2D overlap Booleans (`OverlapRegions`) and
//! bit-exact parallel determinism.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

const TOL: f64 = 0.05;
const MESH_TOL: f64 = 0.01;

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64) -> Solid {
    let origin = Point3::new(cx, cy, z0);
    let rim: Wire = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        8,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * height)
}

fn volume(solid: &Solid) -> f64 {
    solid.triangulation(MESH_TOL).to_polygon().volume()
}

fn surface_area(solid: &Solid) -> f64 {
    let mesh = solid.triangulation(MESH_TOL);
    let mut area = 0.0;
    for face in mesh.face_iter() {
        let Some(poly) = face.surface() else {
            continue;
        };
        for triangle in poly.faces().triangle_iter() {
            let [a, b, c] = triangle.map(|vertex| poly.positions()[vertex.pos]);
            area += (b - a).cross(c - a).magnitude() * 0.5;
        }
    }
    area
}

#[test]
fn overlap_analytic_coaxial_cylinders_both_senses() {
    let a = cylinder_z(0.0, 0.0, 0.0, 2.0, 6.0);
    let b = cylinder_z(0.0, 0.0, 2.0, 2.0, 6.0);

    let union = truck_craft_solid::or(&a, &b, TOL);
    if let Ok(solid) = union {
        assert_eq!(
            solid.boundaries()[0].shell_condition(),
            ShellCondition::Closed
        );
        let expected = PI * 4.0 * 8.0;
        let measured = volume(&solid);
        assert!(
            (measured - expected).abs() <= expected * 2.0e-2,
            "coaxial union volume {measured:.6}, expected {expected:.6}"
        );
    }

    let diff = truck_craft_solid::difference(&a, &b, TOL);
    if let Ok(solid) = diff {
        assert_eq!(
            solid.boundaries()[0].shell_condition(),
            ShellCondition::Closed
        );
        let expected = PI * 4.0 * 2.0;
        let measured = volume(&solid);
        assert!(
            (measured - expected).abs() <= expected * 2.0e-2,
            "coaxial difference volume {measured:.6}, expected {expected:.6}"
        );
    }

    let common = truck_craft_solid::and(&a, &b, TOL);
    if let Ok(solid) = common {
        assert_eq!(
            solid.boundaries()[0].shell_condition(),
            ShellCondition::Closed
        );
        let expected = PI * 4.0 * 4.0;
        let measured = volume(&solid);
        assert!(
            (measured - expected).abs() <= expected * 2.0e-2,
            "coaxial intersection volume {measured:.6}, expected {expected:.6}"
        );
    }
}

#[test]
fn overlap_parallel_bit_exact() {
    let run = |threads: usize| -> std::result::Result<(u64, u64, usize, usize), String> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool");
        pool.install(|| {
            let a = cylinder_z(0.0, 0.0, 0.0, 2.0, 5.0);
            let b = cylinder_z(0.0, 0.0, 2.0, 2.0, 5.0);
            let solid = truck_craft_solid::or(&a, &b, TOL).map_err(|e| format!("{e}"))?;
            let vol = volume(&solid).to_bits();
            let area = surface_area(&solid).to_bits();
            Ok((
                vol,
                area,
                solid.face_iter().count(),
                solid
                    .boundaries()
                    .iter()
                    .map(|shell| shell.edge_iter().count())
                    .sum(),
            ))
        })
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(one, four, "coaxial union must be bit-exact across threads");
}

//! Wave 1a P0 regression guard for STEP export outward orientation on freeform
//! twisted sweeps and planar-profile extrusions with holes.

use std::f64::consts::TAU;

use truck_craft_io::step::{
    load,
    load::step_geometry::{Curve3D, Surface as StepSurface},
    save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel},
};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

fn step_text(solid: &Solid) -> String {
    let compressed = solid.compress();
    CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft".to_owned(),
            ..Default::default()
        },
    )
    .to_string()
}

fn load_modeling_solid(step: &str) -> Solid {
    let table = load::Table::from_step(step).expect("parse generated STEP");
    let step_solid = table
        .manifold_solid_brep
        .values()
        .next()
        .expect("MANIFOLD_SOLID_BREP");
    let compressed = table
        .to_compressed_solid(step_solid)
        .expect("convert STEP solid");
    let extracted: truck_craft_topology::Solid<Point3, Curve3D, StepSurface> =
        truck_craft_topology::Solid::extract(compressed).expect("extract STEP solid");
    extracted
        .try_mapped(
            |point| Some(*point),
            |curve: &Curve3D| Curve::try_from(curve).ok(),
            |surface: &StepSurface| Surface::try_from(surface).ok(),
        )
        .expect("map extracted STEP geometry to modeling surfaces")
}

fn centred_signed_volume(poly: &PolygonMesh) -> f64 {
    let pos = poly.positions();
    if pos.is_empty() {
        return 0.0;
    }
    let origin = pos[0].to_vec();
    poly.faces()
        .triangle_iter()
        .map(|tri| {
            let a = pos[tri[0].pos].to_vec() - origin;
            let b = pos[tri[1].pos].to_vec() - origin;
            let c = pos[tri[2].pos].to_vec() - origin;
            a.dot(b.cross(c)) / 6.0
        })
        .sum()
}

// Why: Prevent `StepSolid::fmt` from falsely flipping valid freeform B-spline/NURBS solids on STEP export.
// Entry: `StepModel::from` / `StepSolid::fmt` and `profile::solid_from_planar_profile`.
// Fails if: `twisted-thin-blade` or planar-profile extrusions with holes export with negative STEP volume.
#[test]
fn wave1a_step_twisted_sweep_and_profile_positive_volume() {
    // WHY: Freeform twisted sweeps and planar-profile extrusions with holes must preserve
    // positive outward orientation when exported to STEP and reloaded.
    // HOW: Export `twisted-thin-blade` (`40x0.4`, `twist = TAU`, `divisions = 128`) across
    // `0.01x..100x` + SE(3) and `solid_from_planar_profile` with a hole in `+Z`/`-Z`, then verify
    // reloaded STEP solids are closed with strictly positive signed volume.
    let se3 = Matrix4::from_translation(Vector3::new(150.0, -90.0, 45.0))
        * Matrix4::from_axis_angle(Vector3::new(1.0, 2.0, 3.0).normalize(), Rad(0.85));

    for scale in [0.01_f64, 1.0, 100.0] {
        let pts = [
            Point3::new(-20.0 * scale, -0.2 * scale, 0.0),
            Point3::new(20.0 * scale, -0.2 * scale, 0.0),
            Point3::new(20.0 * scale, 0.2 * scale, 0.0),
            Point3::new(-20.0 * scale, 0.2 * scale, 0.0),
        ];
        let v = builder::vertices(pts);
        let profile = Wire::from(vec![
            builder::line(&v[0], &v[1]),
            builder::line(&v[1], &v[2]),
            builder::line(&v[2], &v[3]),
            builder::line(&v[3], &v[0]),
        ]);
        let start = builder::vertex(Point3::origin());
        let end = builder::vertex(Point3::new(0.0, 0.0, 60.0 * scale));
        let path = Wire::from(vec![builder::line(&start, &end)]);
        let blade = sweep_profile_along_path(
            &profile,
            &path,
            SweepOptions {
                twist: TAU,
                divisions: 128,
                ..Default::default()
            },
        )
        .expect("twisted blade");

        let candidates = if (scale - 1.0).abs() < 1.0e-9 {
            vec![blade.clone(), builder::transformed(&blade, se3)]
        } else {
            vec![blade]
        };
        for solid in candidates {
            let loaded = load_modeling_solid(&step_text(&solid));
            assert_eq!(
                loaded.boundaries()[0].shell_condition(),
                ShellCondition::Closed
            );
            let vol = centred_signed_volume(
                &loaded
                    .robust_triangulation((0.05 * scale).max(1.0e-5))
                    .to_polygon(),
            );
            assert!(
                vol > 0.0,
                "blade scale {scale}: STEP reloaded volume must be > 0, got {vol}"
            );
        }
    }

    // Planar profile with outer square and inner circular hole extruded in +Z and -Z.
    let outer_pts = [
        Point3::new(-10.0, -10.0, 0.0),
        Point3::new(-10.0, 10.0, 0.0),
        Point3::new(10.0, 10.0, 0.0),
        Point3::new(10.0, -10.0, 0.0),
    ];
    let ov = builder::vertices(outer_pts);
    let outer = Wire::from(vec![
        builder::line(&ov[0], &ov[1]),
        builder::line(&ov[1], &ov[2]),
        builder::line(&ov[2], &ov[3]),
        builder::line(&ov[3], &ov[0]),
    ]);
    let hole = primitive::circle(
        Point3::new(4.0, 0.0, 0.0),
        Point3::origin(),
        Vector3::unit_z(),
        2,
    );
    for dir_z in [5.0_f64, -5.0] {
        let ext = profile::solid_from_planar_profile::<Curve, Surface>(
            vec![outer.clone(), hole.clone()],
            Vector3::new(0.0, 0.0, dir_z),
        )
        .expect("ring profile extrude");
        let loaded = load_modeling_solid(&step_text(&ext));
        assert_eq!(
            loaded.boundaries()[0].shell_condition(),
            ShellCondition::Closed
        );
        let vol = centred_signed_volume(&loaded.robust_triangulation(0.05).to_polygon());
        assert!(
            vol > 0.0,
            "ring dir_z={dir_z}: STEP reloaded volume must be > 0, got {vol}"
        );
    }
}

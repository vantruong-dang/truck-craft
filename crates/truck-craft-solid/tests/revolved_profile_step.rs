//! Regression guards for STEP export of straight-profile revolved solids.

use std::f64::consts::{FRAC_PI_2, PI};

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;

type TSolid = truck_craft_modeling::Solid;

fn step_text(solid: &TSolid) -> String {
    let compressed = solid.compress();
    CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-test".to_owned(),
            ..Default::default()
        },
    )
    .to_string()
}

fn step_table(text: &str) -> Table {
    Table::from_step(text).unwrap_or_else(|error| {
        panic!(
            "emitted STEP must parse: {error}\n{}",
            &text[..text.len().min(400)]
        )
    })
}

fn roundtrip_shell(
    text: &str,
) -> truck_craft_topology::compress::CompressedTrimmedShell<
    Point3,
    truck_craft_io::step::load::step_geometry::Curve3D,
    truck_craft_io::step::load::step_geometry::Surface,
    truck_craft_io::step::load::step_geometry::StepParameterCurve,
> {
    let table = step_table(text);
    let shell = table
        .shell
        .values()
        .next()
        .expect("emitted STEP must contain a shell");
    table
        .to_compressed_trimmed_shell(shell)
        .expect("emitted STEP shell must convert")
}

fn mesh_volume(solid: &TSolid, tol: f64) -> f64 {
    solid.triangulation(tol).to_polygon().volume().abs()
}

fn cone_frustum_z(r0: f64, r1: f64, height: f64) -> TSolid {
    let a = builder::vertex(Point3::new(r0, 0.0, 0.0));
    let b = builder::vertex(Point3::new(r1, 0.0, height));
    let c = builder::vertex(Point3::new(0.0, 0.0, height));
    let d = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let wire: Wire = Wire::from(vec![
        builder::line(&a, &b),
        builder::line(&b, &c),
        builder::line(&c, &d),
        builder::line(&d, &a),
    ]);
    let shell: Shell = builder::revolve_wire(
        &wire,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        4,
    );
    let mut solid = TSolid::new(vec![shell]);
    solid.not();
    solid
}

fn profile_washer(r0: f64, r1: f64, height: f64) -> Face {
    let verts = builder::vertices([
        Point3::new(r0, 0.0, 0.0),
        Point3::new(r1, 0.0, 0.0),
        Point3::new(r1, 0.0, height),
        Point3::new(r0, 0.0, height),
    ]);
    let wire: Wire = Wire::from(vec![
        builder::line(&verts[3], &verts[2]),
        builder::line(&verts[2], &verts[1]),
        builder::line(&verts[1], &verts[0]),
        builder::line(&verts[0], &verts[3]),
    ]);
    builder::try_attach_plane(&[wire]).unwrap()
}

fn revolved_washer() -> TSolid {
    let face = profile_washer(6.0, 10.0, 4.0);
    let mut solid: TSolid = builder::revolve(
        &face,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        4,
    );
    solid.not();
    solid
}

fn revolved_sector() -> TSolid {
    let face = profile_washer(6.0, 10.0, 4.0);
    let mut solid: TSolid = builder::revolve(
        &face,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Partial(Rad(FRAC_PI_2)),
        2,
    );
    solid.not();
    solid
}

fn zero_area_face_count(solid: &TSolid) -> usize {
    solid
        .face_iter()
        .filter(|face| {
            face.boundaries().iter().any(|wire| {
                let mut points = Vec::new();
                for edge in wire.iter() {
                    let curve = edge.oriented_curve();
                    let (start, end) = curve.range_tuple();
                    (0..8).for_each(|step| {
                        let t = start + (end - start) * step as f64 / 8.0;
                        points.push(curve.evaluate(t));
                    });
                }
                if points.len() < 3 {
                    return true;
                }
                let mut normal = Vector3::zero();
                let mut perimeter = 0.0;
                for index in 0..points.len() {
                    let a = points[index];
                    let b = points[(index + 1) % points.len()];
                    normal += a.to_vec().cross(b.to_vec());
                    perimeter += a.distance(b);
                }
                let area = 0.5 * normal.magnitude();
                !(area.is_finite()
                    && perimeter.is_finite()
                    && perimeter > 0.0
                    && area > 1.0e-12 * perimeter * perimeter)
            })
        })
        .count()
}

#[test]
fn revolved_straight_profile_solids_are_consistent_and_round_trip() {
    let cases: Vec<(&str, TSolid, f64)> = vec![
        (
            "cone_frustum",
            cone_frustum_z(5.0, 2.0, 6.0),
            PI * 6.0 / 3.0 * (25.0 + 10.0 + 4.0),
        ),
        (
            "cone_apex_revolution",
            cone_frustum_z(5.0, 0.0, 6.0),
            PI * 6.0 / 3.0 * 25.0,
        ),
        (
            "revolved_washer",
            revolved_washer(),
            PI * (100.0 - 36.0) * 4.0,
        ),
        (
            "revolved_sector",
            revolved_sector(),
            FRAC_PI_2 * 0.5 * (100.0 - 36.0) * 4.0,
        ),
    ];
    for (name, solid, expected) in cases {
        assert!(
            solid.is_geometric_consistent(),
            "{name}: inconsistent B-rep"
        );
        let solid = TSolid::try_new(solid.into_boundaries())
            .unwrap_or_else(|error| panic!("{name}: Solid::try_new failed: {error}"));
        assert_eq!(
            zero_area_face_count(&solid),
            0,
            "{name}: zero-area face loop"
        );
        let volume = mesh_volume(&solid, 2.0e-3);
        assert!(
            (volume / expected - 1.0).abs() < 2.0e-3,
            "{name}: mesh volume {volume} against analytic {expected}"
        );

        let step = step_text(&solid);
        let shell = roundtrip_shell(&step);
        assert_eq!(
            shell.faces.len(),
            solid.face_iter().count(),
            "{name}: face count"
        );
    }
}

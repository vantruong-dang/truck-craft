// Why: A conical surface of revolution whose profile line reaches the revolution axis at its apex must export as an analytic `CONICAL_SURFACE`, not a raw `SURFACE_OF_REVOLUTION` with a seam-crossing loop that readers reject.
// Entry: `truck_craft_io::step::save::StepModel` -> `step::save::geometry::conical_surface_from_revolution`.
// Fails if: The apex endpoint has zero radial distance and the detector returns `None`, emitting `SURFACE_OF_REVOLUTION` or breaking the closed round-trip.
// WHAT: Exports apex-terminated cones across SE(3) placements and scales and checks the analytic STEP entity plus closed round-trip.
// WHY: `countersink` cones have their profile line starting on the revolution axis; the old detector required `profile.0` to have nonzero radius and fell back to `SURFACE_OF_REVOLUTION`.
// ROOT CAUSE: `conical_surface_from_revolution` sorted endpoints by axial coordinate and always took the lower endpoint as radial reference, which is the zero-radius apex.
// INVARIANT: Every apex-terminated cone emits `CONICAL_SURFACE`, zero `SURFACE_OF_REVOLUTION`, reloads as a closed solid with positive volume equal to `1/3*pi*r^2*h`, under rotation, translation, and uniform scale.
// GENERALIZATION: Covers identity and off-axis SE(3) rotation/translation at 0.01x, 1x, and 100x scale.
#![forbid(unsafe_code)]

use std::f64::consts::PI;

use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::{load, save};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

fn off_axis_se3() -> Matrix4 {
    let axis = Vector3::new(1.0, -2.0, 3.0).normalize();
    Matrix4::from_translation(Vector3::new(17.5, -41.25, 9.75))
        * Matrix4::from_axis_angle(axis, Rad(0.83))
}

fn scale_matrix(scale: f64) -> Matrix4 {
    Matrix4::from_nonuniform_scale(scale, scale, scale)
}

fn step_text(solid: &Solid) -> String {
    let compressed = solid.compress();
    format!(
        "{}",
        save::CompleteStepDisplay::new(
            save::StepModel::from(&compressed),
            save::StepHeaderDescriptor {
                organization_system: "truck-craft-stage3a-revolution-seam".to_owned(),
                ..Default::default()
            },
        )
    )
}

fn load_modeling_solid(step: &str) -> Solid {
    let table = load::Table::from_step(step).expect("parse exported revolution STEP");
    let holder = table
        .manifold_solid_brep
        .values()
        .next()
        .expect("manifold solid brep");
    let compressed = table
        .to_compressed_solid(holder)
        .expect("reconstruct compressed STEP solid");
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

fn centred_volume(mesh: &PolygonMesh) -> f64 {
    let positions = mesh.positions();
    let (min, max) = positions.iter().fold(
        ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
        |(mut min, mut max), point| {
            min[0] = min[0].min(point.x);
            min[1] = min[1].min(point.y);
            min[2] = min[2].min(point.z);
            max[0] = max[0].max(point.x);
            max[1] = max[1].max(point.y);
            max[2] = max[2].max(point.z);
            (min, max)
        },
    );
    let center = Point3::new(
        0.5 * (min[0] + max[0]),
        0.5 * (min[1] + max[1]),
        0.5 * (min[2] + max[2]),
    );
    mesh.faces()
        .triangle_iter()
        .map(|triangle| {
            let [a, b, c] = triangle.map(|vertex| positions[vertex.pos] - center);
            a.dot((b - a).cross(c - a)) / 6.0
        })
        .sum()
}

#[test]
fn apex_cone_step_uses_conical_surface_and_closed_roundtrip() {
    let radius = 4.0;
    let height = 4.0;
    let base = primitive::cone(
        Point3::new(59.9, 0.0, -4.0),
        Vector3::unit_z(),
        0.0,
        radius,
        height,
    );
    for (pose_label, pose) in [("identity", Matrix4::identity()), ("se3", off_axis_se3())] {
        for scale in [0.01_f64, 1.0, 100.0] {
            let label = format!("apex cone {pose_label} scale {scale}");
            let solid = builder::transformed(&base, pose * scale_matrix(scale));
            let step = step_text(&solid);
            assert!(
                step.contains("CONICAL_SURFACE"),
                "{label}: apex cone must export analytic CONICAL_SURFACE"
            );
            assert!(
                !step.contains("SURFACE_OF_REVOLUTION"),
                "{label}: apex cone must not fall back to SURFACE_OF_REVOLUTION"
            );
            let loaded = load_modeling_solid(&step);
            assert_eq!(loaded.boundaries().len(), 1, "{label}: expected one shell");
            assert_eq!(
                loaded.boundaries()[0].shell_condition(),
                ShellCondition::Closed,
                "{label}: round-tripped cone must stay closed"
            );
            let mesh_tol = (1.0e-3 * scale).max(1.0e-6);
            let volume = centred_volume(&loaded.robust_triangulation(mesh_tol).to_polygon());
            let expected = PI * radius * radius * height * scale.powi(3) / 3.0;
            assert!(
                volume.is_finite() && (volume - expected).abs() <= 0.02 * expected,
                "{label}: volume {volume} vs expected {expected}"
            );
        }
    }
}

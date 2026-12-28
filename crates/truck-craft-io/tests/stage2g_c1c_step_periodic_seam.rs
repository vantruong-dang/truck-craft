//! Stage 2G-C1c acceptance tests: closed periodic analytic STEP faces must use
//! `EDGE_LOOP` boundaries rather than degenerate `VERTEX_LOOP` entities.

use std::f64::consts::PI;

use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::{load, save};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

fn rotation_about_pivot(axis: Vector3, angle: f64, pivot: Point3) -> Matrix4 {
    Matrix4::from_translation(pivot.to_vec())
        * Matrix4::from_axis_angle(axis, Rad(angle))
        * Matrix4::from_translation(-pivot.to_vec())
}

fn se3_matrix() -> Matrix4 {
    let pivot = Point3::new(1.0, 2.0, 3.0);
    let axis = Vector3::new(0.3, -0.5, 0.8).normalize();
    Matrix4::from_translation(Vector3::new(17.3, -42.1, 8.9))
        * rotation_about_pivot(axis, 0.73, pivot)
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
                organization_system: "truck-craft-stage2g-c1c".to_owned(),
                ..Default::default()
            },
        )
    )
}

fn load_modeling_solid(step: &str) -> Solid {
    let table = load::Table::from_step(step).expect("parse exported periodic STEP");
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

fn exact_periodic_volume(solid: &Solid) -> Option<f64> {
    let face = solid.face_iter().next()?;
    match face_analytic_carrier(face)? {
        AnalyticSurfaceKind::Spherical(sphere) => Some(4.0 / 3.0 * PI * sphere.radius().powi(3)),
        AnalyticSurfaceKind::Toroidal(torus) => {
            Some(2.0 * PI * PI * torus.major_radius * torus.minor_radius.powi(2))
        }
        _ => None,
    }
}

fn centred_volume(mesh: &PolygonMesh) -> f64 {
    let positions = mesh.positions();
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in positions {
        min[0] = min[0].min(point.x);
        min[1] = min[1].min(point.y);
        min[2] = min[2].min(point.z);
        max[0] = max[0].max(point.x);
        max[1] = max[1].max(point.y);
        max[2] = max[2].max(point.z);
    }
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

fn assert_closed_positive_face_count(solid: &Solid, max_faces: usize, label: &str) {
    assert!(
        !solid.boundaries().is_empty(),
        "{label}: round-tripped solid has no shells"
    );
    assert!(
        solid.boundaries().len() == 1,
        "{label}: expected one closed shell, got {}",
        solid.boundaries().len()
    );
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{label}: round-tripped shell must be closed"
    );
    assert!(
        solid.face_iter().count() <= max_faces,
        "{label}: expected at most {max_faces} faces, got {}",
        solid.face_iter().count()
    );
}

/// WHAT: Exports spheres over radius, pose, and scale matrices and requires
/// every STEP file to contain `SPHERICAL_SURFACE` faces bounded by `EDGE_LOOP`
/// with no `VERTEX_LOOP`, then reloads the solid and checks closedness and
/// positive analytic volume.
/// WHY: A single closed spherical surface written with a `VERTEX_LOOP` cannot
/// be integrated by an ISO-10303 boundary-loop mass reader, while splitting it
/// into two analytic patch faces with shared equator edges preserves the
/// analytic entity and gives exact volume and area.
/// ROOT CAUSE: The STEP writer previously emitted `FACE_BOUND -> VERTEX_LOOP
/// -> POINT_ON_SURFACE(0,0)` for every 0-boundary face, which collapses the
/// sphere boundary at a pole and makes the boundary integral fail to converge.
/// INVARIANT: Every radius/pose/scale combination produces STEP text with
/// `SPHERICAL_SURFACE` and `EDGE_LOOP`, zero `VERTEX_LOOP`, at most four
/// `ADVANCED_FACE`s, and a closed round-tripped solid with positive volume
/// matching `4/3*pi*r^3*s^3` within the triangulation tolerance.
/// GENERALIZATION: GENERAL (three radii, SE(3) rigid placement, 0.01x/1x/100x
/// uniform scales; preserves the analytic surface entity).
#[test]
fn sphere_step_uses_edge_loop_across_radii_pose_and_scale() {
    let pose = se3_matrix();
    for radius in [0.5_f64, 5.0, 25.0] {
        for (pose_label, matrix) in [("identity", Matrix4::identity()), ("se3", pose)] {
            for scale in [1.0_f64, 0.01, 100.0] {
                let base: Solid = primitive::sphere(Point3::origin(), radius);
                let solid = builder::transformed(&base, matrix * scale_matrix(scale));
                let label = format!("sphere r={radius} {pose_label} s={scale}");
                let step = step_text(&solid);
                assert!(
                    step.contains("SPHERICAL_SURFACE"),
                    "{label}: analytic spherical surface entity must be preserved"
                );
                assert!(
                    step.contains("EDGE_LOOP"),
                    "{label}: closed spherical face must use EDGE_LOOP"
                );
                assert!(
                    !step.contains("VERTEX_LOOP"),
                    "{label}: closed spherical face must not emit VERTEX_LOOP"
                );
                let advanced_faces = step.matches("ADVANCED_FACE").count();
                assert!(
                    (1..=4).contains(&advanced_faces),
                    "{label}: expected at most 4 analytic faces, got {advanced_faces}"
                );
                let loaded = load_modeling_solid(&step);
                assert_closed_positive_face_count(&loaded, 4, &label);
                let mesh_tol = (1.0e-4 * radius * scale).max(1.0e-6);
                let volume = centred_volume(&loaded.robust_triangulation(mesh_tol).to_polygon());
                let expected = 4.0 / 3.0 * PI * radius.powi(3) * scale.powi(3);
                let exact = exact_periodic_volume(&loaded)
                    .unwrap_or_else(|| panic!("{label}: loaded sphere carrier was not analytic"));
                assert!(
                    (exact - expected).abs() <= 1.0e-9 * expected,
                    "{label}: exact analytic volume {exact} vs expected {expected}"
                );
                assert!(
                    volume.is_finite() && volume > 0.0,
                    "{label}: non-positive volume {volume}"
                );
                assert!(
                    (volume - expected).abs() <= 2.0e-3 * expected,
                    "{label}: volume {volume} vs expected {expected}"
                );
            }
        }
    }
}

/// WHAT: Exports ring and horn tori over radius configuration, pose, and scale
/// matrices and requires every STEP file to contain `TOROIDAL_SURFACE` faces
/// bounded by `EDGE_LOOP` with no `VERTEX_LOOP`, then reloads the solid and
/// checks closedness and positive analytic volume.
/// WHY: Splitting a closed torus into two analytic half-tori along its two
/// meridian circles gives every face regular circular boundary loops for all
/// three torus regimes, including the horn pinch where an inner-equator circle
/// would collapse to a point.
/// ROOT CAUSE: The STEP writer previously emitted one `VERTEX_LOOP` face for a
/// closed `TOROIDAL_SURFACE`, making the ISO-10303 boundary integral
/// degenerate instead of integrating the periodic torus surface.
/// INVARIANT: Every torus configuration produces STEP text with
/// `TOROIDAL_SURFACE` and `EDGE_LOOP`, zero `VERTEX_LOOP`, at most four
/// `ADVANCED_FACE`s, and a closed round-tripped solid with positive volume
/// matching `2*pi^2*R*r^2*s^3` within the triangulation tolerance.
/// GENERALIZATION: GENERAL (ring, horn, and near-horn radii, SE(3) rigid
/// placement, 0.01x/1x/100x uniform scales; preserves the analytic torus
/// entity).
#[test]
fn torus_step_uses_edge_loop_across_radii_pose_and_scale() {
    let pose = se3_matrix();
    for &(major, minor) in &[(5.0_f64, 1.5_f64), (3.0, 3.0), (8.0, 2.0)] {
        for (pose_label, matrix) in [("identity", Matrix4::identity()), ("se3", pose)] {
            for scale in [1.0_f64, 0.01, 100.0] {
                let base: Solid =
                    primitive::torus(Point3::origin(), Vector3::unit_z(), major, minor);
                let solid = builder::transformed(&base, matrix * scale_matrix(scale));
                let label = format!("torus R={major} r={minor} {pose_label} s={scale}");
                let step = step_text(&solid);
                assert!(
                    step.contains("TOROIDAL_SURFACE"),
                    "{label}: analytic toroidal surface entity must be preserved"
                );
                assert!(
                    step.contains("EDGE_LOOP"),
                    "{label}: closed toroidal face must use EDGE_LOOP"
                );
                assert!(
                    !step.contains("VERTEX_LOOP"),
                    "{label}: closed toroidal face must not emit VERTEX_LOOP"
                );
                let advanced_faces = step.matches("ADVANCED_FACE").count();
                assert!(
                    (1..=4).contains(&advanced_faces),
                    "{label}: expected at most 4 analytic faces, got {advanced_faces}"
                );
                let loaded = load_modeling_solid(&step);
                assert_closed_positive_face_count(&loaded, 4, &label);
                let mesh_tol = (1.0e-4 * (major + minor) * scale).max(1.0e-6);
                let volume = centred_volume(&loaded.robust_triangulation(mesh_tol).to_polygon());
                let expected = 2.0 * PI * PI * major * minor * minor * scale.powi(3);
                let exact = exact_periodic_volume(&loaded)
                    .unwrap_or_else(|| panic!("{label}: loaded torus carrier was not analytic"));
                assert!(
                    (exact - expected).abs() <= 1.0e-9 * expected,
                    "{label}: exact analytic volume {exact} vs expected {expected}"
                );
                assert!(
                    volume.is_finite() && volume > 0.0,
                    "{label}: non-positive volume {volume}"
                );
                assert!(
                    (volume - expected).abs() <= 2.0e-3 * expected,
                    "{label}: volume {volume} vs expected {expected}"
                );
            }
        }
    }
}

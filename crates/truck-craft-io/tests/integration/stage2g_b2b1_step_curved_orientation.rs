//! Stage 2G-B2b1 acceptance tests: curved solids exported to STEP must never
//! be inverted by the flat boundary-loop fan-triangulation orientation check.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::{load, save};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

fn off_axis_se3_matrix() -> Matrix4 {
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    let rotation = Matrix4::from_axis_angle(axis, Rad(0.87));
    Matrix4::from_translation(Vector3::new(500.0, -300.0, 200.0)) * rotation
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
                organization_system: "truck-craft-stage2g-b2b1".to_owned(),
                ..Default::default()
            },
        )
    )
}

fn load_modeling_solid(step: &str) -> Solid {
    let table = load::Table::from_step(step).expect("parse exported STEP");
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

/// Parses `ADVANCED_FACE` `same_sense` flags paired with their referenced
/// surface entity type name.
fn advanced_face_same_sense_by_surface(step: &str) -> Vec<(String, bool)> {
    let mut surface_types: BTreeMap<usize, String> = BTreeMap::new();
    let mut faces: Vec<(usize, bool)> = Vec::new();
    for chunk in step.split(';') {
        let trimmed = chunk.trim();
        let Some(rest) = trimmed.strip_prefix('#') else {
            continue;
        };
        let Some(eq) = rest.find('=') else {
            continue;
        };
        let Ok(id) = rest[..eq].trim().parse::<usize>() else {
            continue;
        };
        let after = rest[eq + 1..].trim_start();
        let Some(paren) = after.find('(') else {
            continue;
        };
        let ty = after[..paren].trim();
        if matches!(
            ty,
            "SPHERICAL_SURFACE"
                | "CYLINDRICAL_SURFACE"
                | "CONICAL_SURFACE"
                | "TOROIDAL_SURFACE"
                | "PLANE"
                | "B_SPLINE_SURFACE"
                | "B_SPLINE_SURFACE_WITH_KNOTS"
                | "SURFACE_OF_REVOLUTION"
        ) {
            surface_types.insert(id, ty.to_owned());
        } else if ty == "ADVANCED_FACE" {
            let Some(args) = after[paren + 1..].strip_suffix(')') else {
                continue;
            };
            let parts: Vec<&str> = args.rsplitn(3, ',').collect();
            if parts.len() == 3 {
                let same_sense = parts[0].trim() == ".T.";
                if let Some(surface_id) = parts[1]
                    .trim()
                    .strip_prefix('#')
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    faces.push((surface_id, same_sense));
                }
            }
        }
    }
    faces
        .into_iter()
        .filter_map(|(id, flag)| surface_types.get(&id).cloned().map(|ty| (ty, flag)))
        .collect()
}

#[derive(Clone, Copy)]
struct BoreSpec {
    sphere_r: f64,
    bore_r: f64,
    eccentricity: f64,
}

fn sphere_cylinder_arc(
    spec: BoreSpec,
    upper: bool,
    theta_start: f64,
    theta_end: f64,
    v_start: &Vertex,
    v_end: &Vertex,
) -> Edge {
    let BoreSpec {
        sphere_r,
        bore_r,
        eccentricity,
    } = spec;
    let divisions = 24usize;
    let degree = 3usize;
    let count = divisions + degree;
    let z_sign = if upper { 1.0 } else { -1.0 };
    let mut param_points: Vec<(f64, Point3)> = (0..count)
        .map(|i| {
            let t = i as f64 / (count - 1) as f64;
            let theta = theta_start + (theta_end - theta_start) * t;
            let x = eccentricity + bore_r * theta.cos();
            let y = bore_r * theta.sin();
            let z = z_sign * (sphere_r * sphere_r - x * x - y * y).max(0.0).sqrt();
            (t, Point3::new(x, y, z))
        })
        .collect();
    if let Some(first) = param_points.first_mut() {
        first.1 = v_start.point();
    }
    if let Some(last) = param_points.last_mut() {
        last.1 = v_end.point();
    }
    let knot_vec = KnotVector::uniform_knot(degree, divisions);
    let bsp = BsplineCurve::interpolate(knot_vec, param_points);
    Edge::new(v_start, v_end, Curve::BsplineCurve(bsp))
}

fn sphere_with_cylindrical_bore(sphere_r: f64, bore_r: f64, eccentricity: f64) -> Solid {
    let spec = BoreSpec {
        sphere_r,
        bore_r,
        eccentricity,
    };
    let x0 = eccentricity + bore_r;
    let z0 = (sphere_r * sphere_r - x0 * x0).sqrt();
    let x1 = eccentricity - bore_r;
    let z1 = (sphere_r * sphere_r - x1 * x1).sqrt();

    let top_0 = builder::vertex(Point3::new(x0, 0.0, z0));
    let top_pi = builder::vertex(Point3::new(x1, 0.0, z1));
    let bot_0 = builder::vertex(Point3::new(x0, 0.0, -z0));
    let bot_pi = builder::vertex(Point3::new(x1, 0.0, -z1));

    let e_top_front = sphere_cylinder_arc(spec, true, 0.0, PI, &top_0, &top_pi);
    let e_top_back = sphere_cylinder_arc(spec, true, PI, 2.0 * PI, &top_pi, &top_0);
    let e_bot_front = sphere_cylinder_arc(spec, false, 0.0, PI, &bot_0, &bot_pi);
    let e_bot_back = sphere_cylinder_arc(spec, false, PI, 2.0 * PI, &bot_pi, &bot_0);
    let e_seam_0 = builder::line(&bot_0, &top_0);
    let e_seam_pi = builder::line(&bot_pi, &top_pi);

    let sphere_surface =
        Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), sphere_r)));
    let sphere_top_wire = Wire::from(vec![e_top_back.inverse(), e_top_front.inverse()]);
    let sphere_bot_wire = Wire::from(vec![e_bot_front.clone(), e_bot_back.clone()]);
    let sphere_face = Face::new(vec![sphere_top_wire, sphere_bot_wire], sphere_surface);

    let bore_half_h = sphere_r;
    let profile = Curve::Line(Line(
        Point3::new(eccentricity + bore_r, 0.0, bore_half_h),
        Point3::new(eccentricity + bore_r, 0.0, -bore_half_h),
    ));
    let cyl_surface = Surface::RevolutionSurface(Processor::new(RevolutionSurface::by_revolution(
        profile,
        Point3::new(eccentricity, 0.0, 0.0),
        Vector3::unit_z(),
    )));
    let front_wire = Wire::from(vec![
        e_top_front,
        e_seam_pi.inverse(),
        e_bot_front.inverse(),
        e_seam_0.clone(),
    ]);
    let back_wire = Wire::from(vec![
        e_top_back,
        e_seam_0.inverse(),
        e_bot_back.inverse(),
        e_seam_pi,
    ]);
    let mut front_cyl = Face::new(vec![front_wire.inverse()], cyl_surface.clone());
    front_cyl.invert();
    let mut back_cyl = Face::new(vec![back_wire.inverse()], cyl_surface);
    back_cyl.invert();

    Solid::new(vec![Shell::from(vec![sphere_face, front_cyl, back_cyl])])
}

fn two_sphere_union(radius: f64, center_offset: f64) -> Solid {
    let cx = 0.5 * center_offset;
    let rho = (radius * radius - cx * cx).sqrt();
    let v0 = builder::vertex(Point3::new(cx, rho, 0.0));
    let v1 = builder::vertex(Point3::new(cx, -rho, 0.0));

    let e0 = builder::circle_arc(&v0, &v1, Point3::new(cx, 0.0, rho));
    let e1 = builder::circle_arc(&v1, &v0, Point3::new(cx, 0.0, -rho));

    let left_surface =
        Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), radius)));
    let right_surface = Surface::SphericalSurface(Processor::new(Sphere::new(
        Point3::new(center_offset, 0.0, 0.0),
        radius,
    )));

    let left_wire = Wire::from(vec![e1.inverse(), e0.inverse()]);
    let right_wire = Wire::from(vec![e0, e1]);

    let left_face = Face::new(vec![left_wire], left_surface);
    let right_face = Face::new(vec![right_wire], right_surface);
    Solid::new(vec![Shell::from(vec![left_face, right_face])])
}

fn unit_box() -> Solid {
    let v = builder::vertex(Point3::origin());
    let e = builder::extrude(&v, Vector3::unit_x());
    let f = builder::extrude(&e, Vector3::unit_y());
    builder::extrude(&f, Vector3::unit_z())
}

fn assert_curved_solid_not_flipped(
    solid: &Solid,
    expected_sphere_faces: usize,
    scale: f64,
    char_len: f64,
    label: &str,
) {
    let step = step_text(solid);
    let faces = advanced_face_same_sense_by_surface(&step);
    let sphere_flags: Vec<bool> = faces
        .iter()
        .filter_map(|(ty, flag)| (ty == "SPHERICAL_SURFACE").then_some(*flag))
        .collect();
    assert_eq!(
        sphere_flags.len(),
        expected_sphere_faces,
        "{label}: expected {expected_sphere_faces} SPHERICAL_SURFACE ADVANCED_FACEs, got {faces:?}"
    );
    assert!(
        sphere_flags.iter().all(|&flag| flag),
        "{label}: outer SPHERICAL_SURFACE ADVANCED_FACE same_sense was flipped: {faces:?}"
    );

    let loaded = load_modeling_solid(&step);
    assert_eq!(loaded.boundaries().len(), 1, "{label}: expected 1 shell");
    assert_eq!(
        loaded.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{label}: reloaded shell must be closed"
    );

    let mesh_tol = (5.0e-3 * char_len * scale).max(1.0e-6);
    let volume = centred_volume(&loaded.robust_triangulation(mesh_tol).to_polygon());
    assert!(
        volume.is_finite() && volume > 0.0,
        "{label}: expected positive reloaded tessellated volume, got {volume}"
    );
}

/// WHAT: Exports curved analytic solids (1-face sphere with off-center and
/// concentric cylindrical bores, union of two 1-face spheres) and all-planar
/// solids (normal and inverted boxes) across parameter variations, SE(3)
/// off-axis rotation + far translation, and 0.01x/1x/100x uniform scales, then
/// verifies `ADVANCED_FACE` `same_sense` and reloaded signed volume.
/// WHY: Curved B-Rep solids exported to STEP were being globally inverted when
/// `signed_volume_of_loops` produced negative cancellation/loop-order noise.
/// ROOT CAUSE: `signed_volume_of_loops` applied flat polygonal fan triangulation
/// of boundary `EDGE_LOOP`s to shells containing curved faces, which omits
/// surface curvature and makes non-planar loops depend on starting vertex,
/// flipping every `ADVANCED_FACE` and `FACE_BOUND` when the residual is negative.
/// INVARIANT: `StepSolid::fmt` only invokes `signed_volume_of_loops` when every
/// face in the shell is exact-planar (`StepSurface::is_planar() == true`),
/// never flips any curved solid based on flat boundary-loop fan triangulation,
/// and preserves automatic outward normalization for inverted all-planar solids
/// across SE(3) placements and uniform scales.
/// GENERALIZATION: GENERAL (multiple bore radii and eccentricities, concentric
/// bore, two-sphere union, normal and inverted all-planar solids; off-axis
/// `(1, 2, 3)` SE(3) pose with far translation `(500, -300, 200)`; `0.01x`,
/// `1x`, and `100x` uniform scales).
#[test]
fn step_curved_solid_orientation_generalized_3axis() {
    let poses = [
        ("identity", Matrix4::identity()),
        ("se3_far", off_axis_se3_matrix()),
    ];
    let scales = [0.01_f64, 1.0, 100.0];

    // 1. 1-face sphere with off-center cylindrical bore across radii & eccentricities.
    for &(sphere_r, bore_r, eccentricity) in &[
        (20.0_f64, 6.0_f64, 5.0_f64),
        (20.0, 4.0, 8.0),
        (15.0, 5.0, 3.0),
    ] {
        let base = sphere_with_cylindrical_bore(sphere_r, bore_r, eccentricity);
        for (pose_label, pose) in poses {
            for scale in scales {
                let solid = builder::transformed(&base, pose * scale_matrix(scale));
                let label = format!(
                    "offset-hole-sphere R={sphere_r} r={bore_r} d={eccentricity} {pose_label} s={scale}"
                );
                assert_curved_solid_not_flipped(&solid, 1, scale, sphere_r, &label);
            }
        }
    }

    // 2. 1-face sphere with concentric cylindrical bore.
    {
        let base = sphere_with_cylindrical_bore(20.0, 6.0, 0.0);
        for (pose_label, pose) in poses {
            for scale in scales {
                let solid = builder::transformed(&base, pose * scale_matrix(scale));
                let label = format!("concentric-hole-sphere {pose_label} s={scale}");
                assert_curved_solid_not_flipped(&solid, 1, scale, 20.0, &label);
            }
        }
    }

    // 3. Union of two 1-face spheres.
    {
        let base = two_sphere_union(10.0, 12.0);
        for (pose_label, pose) in poses {
            for scale in scales {
                let solid = builder::transformed(&base, pose * scale_matrix(scale));
                let label = format!("two-sphere-union {pose_label} s={scale}");
                assert_curved_solid_not_flipped(&solid, 2, scale, 10.0, &label);
            }
        }
    }

    // 4. All-planar solid (both normal and inverted keep positive volume).
    for (orient_label, invert) in [("normal", false), ("inverted", true)] {
        let mut base = unit_box();
        if invert {
            base.not();
        }
        for (pose_label, pose) in poses {
            for scale in scales {
                let solid = builder::transformed(&base, pose * scale_matrix(scale));
                let label = format!("planar-box {orient_label} {pose_label} s={scale}");
                let step = step_text(&solid);
                let loaded = load_modeling_solid(&step);
                assert_eq!(
                    loaded.boundaries()[0].shell_condition(),
                    ShellCondition::Closed,
                    "{label}: reloaded planar shell must be closed"
                );
                let mesh_tol = (1.0e-3 * scale).max(1.0e-6);
                let volume = centred_volume(&loaded.robust_triangulation(mesh_tol).to_polygon());
                let expected = scale.powi(3);
                assert!(
                    volume.is_finite() && volume > 0.0,
                    "{label}: expected positive volume {expected}, got {volume}"
                );
                assert!(
                    (volume - expected).abs() <= 1.0e-6 * expected,
                    "{label}: volume {volume} vs expected {expected}"
                );
            }
        }
    }
}

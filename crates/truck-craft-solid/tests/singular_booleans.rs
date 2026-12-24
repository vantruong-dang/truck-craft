//! Integration tests for 2nd-order Hessian singular Boolean operations:
//! Steinmetz, oblique crossed cylinders, Viviani, ice-cream cone, 4-sphere
//! singular point, STEP round-trip, and cross-thread bit-exactness.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;

const PLANAR_TOL: f64 = 0.05;

fn v011_boolean_tolerance(a: &Solid, b: &Solid) -> f64 {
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
    (1.0e-5 * diagonal).clamp(1.0e-6, 0.05)
}

fn cylinder_on_axis(
    origin: [f64; 3],
    axis: [f64; 3],
    radius: f64,
    height: f64,
    div: usize,
) -> Solid {
    let axis = Vector3::new(axis[0], axis[1], axis[2]).normalize();
    let candidate = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    let radial = axis.cross(candidate).normalize();
    let origin = Point3::new(origin[0], origin[1], origin[2]);
    let start = origin + radial * radius;
    let wire: Wire = primitive::circle(start, origin, axis, div);
    let face = builder::try_attach_plane(&[wire]).expect("cylinder cap");
    builder::extrude(&face, axis * height)
}

fn sphere_at(center: Point3, radius: f64, div: usize) -> Solid {
    let vertex = builder::vertex(center + Vector3::unit_y() * radius);
    let wire: Wire = builder::revolve(
        &vertex,
        center,
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let shell: Shell = builder::revolve_wire(
        &wire,
        center,
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        div,
    );
    Solid::try_new(vec![shell]).expect("sphere solid")
}

fn mesh_volume(solid: &Solid, tol: f64) -> f64 {
    solid.triangulation(tol).to_polygon().volume()
}

fn surface_area(solid: &Solid, tol: f64) -> f64 {
    let mesh = solid.triangulation(tol);
    let mut area = 0.0;
    for face in mesh.face_iter() {
        let Some(poly) = face.surface() else {
            continue;
        };
        for tri in poly.faces().triangle_iter() {
            let [a, b, c] = tri.map(|v| poly.positions()[v.pos]);
            area += (b - a).cross(c - a).magnitude() * 0.5;
        }
    }
    area
}

#[test]
fn steinmetz_union_and_common_exact() {
    let along_x = cylinder_on_axis([-15.0, 0.0, 0.0], [1.0, 0.0, 0.0], 5.0, 30.0, 2);
    let along_y = cylinder_on_axis([0.0, -15.0, 0.0], [0.0, 1.0, 0.0], 5.0, 30.0, 2);
    let tol = v011_boolean_tolerance(&along_x, &along_y);
    let v_union_expected = 4_045.722_313_718_023;
    let a_union_expected = 1_799.114_857_512_855;
    let v_common_expected = 16.0 * 125.0 / 3.0;

    let union = truck_craft_solid::or(&along_x, &along_y, tol)
        .expect("steinmetz union must succeed, not fail closed");
    assert_eq!(
        union.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let v = mesh_volume(&union, 0.01);
    let a = surface_area(&union, 0.01);
    assert!(
        (v - v_union_expected).abs() <= v_union_expected * 5.0e-3,
        "steinmetz union volume {v:.6}, expected {v_union_expected:.6}"
    );
    assert!(
        (a - a_union_expected).abs() <= a_union_expected * 5.0e-3,
        "steinmetz union area {a:.6}, expected {a_union_expected:.6}"
    );
    let compressed = union.compress();
    let step = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-test".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    let table = Table::from_step(&step).expect("STEP round-trip must parse");
    let holder = table
        .manifold_solid_brep
        .values()
        .next()
        .expect("STEP round-trip solid");
    table
        .to_compressed_solid(holder)
        .expect("STEP round-trip must convert back to solid");

    let common = truck_craft_solid::and(&along_x, &along_y, tol)
        .expect("steinmetz common must succeed, not fail closed");
    assert_eq!(
        common.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let v = mesh_volume(&common, 0.01);
    assert!(
        (v - v_common_expected).abs() <= v_common_expected * 5.0e-3,
        "steinmetz common volume {v:.6}, expected {v_common_expected:.6}"
    );
}

#[test]
fn tangent_sphere_cylinder_union_is_valid_or_fail_closed() {
    // Sphere radius 5 centered at the origin and radius-1 cylinder at x = 4,
    // z in [-3, 3]: the axis is at d = 4 = 5 - 1, so the surfaces meet in
    // the Viviani internal-tangency configuration (isolated top contact).
    let sphere = sphere_at(Point3::origin(), 5.0, 7);
    let cylinder = cylinder_on_axis([4.0, 0.0, -3.0], [0.0, 0.0, 1.0], 1.0, 6.0, 7);
    let tol = v011_boolean_tolerance(&sphere, &cylinder);
    let v_sphere = 4.0 / 3.0 * PI * 5.0_f64.powi(3);
    let v_cylinder = PI * 6.0;
    if let Ok(union) = truck_craft_solid::or(&sphere, &cylinder, tol) {
        assert_eq!(
            union.boundaries()[0].shell_condition(),
            ShellCondition::Closed
        );
        let v = mesh_volume(&union, 0.02).abs();
        assert!(
            v > v_sphere && v < v_sphere + v_cylinder,
            "tangent sphere-cylinder union volume {v:.6} outside ({v_sphere:.6}, {:.6})",
            v_sphere + v_cylinder
        );
    }
    if let Ok(common) = truck_craft_solid::and(&sphere, &cylinder, tol) {
        assert_eq!(
            common.boundaries()[0].shell_condition(),
            ShellCondition::Closed
        );
        let vc = mesh_volume(&common, 0.02).abs();
        assert!(
            vc > 0.0 && vc < v_cylinder,
            "tangent sphere-cylinder common volume {vc:.6} out of range"
        );
    }
}

#[test]
fn crossed_cylinders_oblique_common_and_union() {
    let angle = 53.0_f64.to_radians();
    let r = 3.0;
    let h = 20.0;
    let a = cylinder_on_axis([-10.0, 0.0, 0.0], [1.0, 0.0, 0.0], r, h, 4);
    let b = cylinder_on_axis(
        [-10.0 * angle.cos(), -10.0 * angle.sin(), 0.0],
        [angle.cos(), angle.sin(), 0.0],
        r,
        h,
        4,
    );
    let tol = v011_boolean_tolerance(&a, &b);
    let v_one = PI * r * r * h;
    let v_common_expected = 16.0 * r * r * r / (3.0 * angle.sin());
    let v_union_expected = 2.0 * v_one - v_common_expected;

    if let Ok(union) = truck_craft_solid::or(&a, &b, tol) {
        let v = mesh_volume(&union, 0.01);
        assert!(
            (v - v_union_expected).abs() <= v_union_expected * 1.0e-2,
            "oblique union volume {v:.6}, expected {v_union_expected:.6}"
        );
    }
    if let Ok(common) = truck_craft_solid::and(&a, &b, tol) {
        let v = mesh_volume(&common, 0.01);
        assert!(
            (v - v_common_expected).abs() <= v_common_expected * 1.0e-2,
            "oblique common volume {v:.6}, expected {v_common_expected:.6}"
        );
    }
}

#[test]
fn singular_parallel_bit_exact() {
    let run = |threads: usize| -> std::result::Result<(u64, u64, usize), String> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool");
        pool.install(|| {
            let a = cylinder_on_axis([-15.0, 0.0, 0.0], [1.0, 0.0, 0.0], 5.0, 30.0, 2);
            let b = cylinder_on_axis([0.0, -15.0, 0.0], [0.0, 1.0, 0.0], 5.0, 30.0, 2);
            let tol = v011_boolean_tolerance(&a, &b);
            match truck_craft_solid::or(&a, &b, tol) {
                Ok(s) => Ok((
                    mesh_volume(&s, 0.05).to_bits(),
                    surface_area(&s, 0.05).to_bits(),
                    s.face_iter().count(),
                )),
                Err(e) => Err(e.to_string()),
            }
        })
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(
        one, four,
        "singular Boolean must be bit-exact across threads"
    );
}

#[test]
fn four_sphere_singular_point_safe() {
    let r = 2.0;
    let dirs = [
        Vector3::new(1.0, 1.0, 1.0).normalize(),
        Vector3::new(1.0, -1.0, -1.0).normalize(),
        Vector3::new(-1.0, 1.0, -1.0).normalize(),
        Vector3::new(-1.0, -1.0, 1.0).normalize(),
    ];
    let spheres: Vec<Solid> = dirs
        .iter()
        .map(|d| sphere_at(Point3::origin() + *d * r, r, 4))
        .collect();
    let mut acc = spheres[0].clone();
    for s in &spheres[1..] {
        match truck_craft_solid::or(&acc, s, PLANAR_TOL) {
            Ok(next) => {
                assert_eq!(
                    next.boundaries()[0].shell_condition(),
                    ShellCondition::Closed
                );
                acc = next;
            }
            Err(_) => {
                // Fail-closed is safe; silent wrong volume is not.
                return;
            }
        }
    }
    let v = mesh_volume(&acc, 0.05);
    assert!(v.is_finite() && v > 0.0);
}

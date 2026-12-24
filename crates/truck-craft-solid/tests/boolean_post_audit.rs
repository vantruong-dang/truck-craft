//! Fail-closed Boolean post-audit and bit-exact parallel regression tests.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;

const TOL: f64 = 0.05;
const MESH_TOL: f64 = 0.01;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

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

fn cylinder_x(x0: f64, cy: f64, cz: f64, radius: f64, height: f64) -> Solid {
    let origin = Point3::new(x0, cy, cz);
    let rim: Wire = primitive::circle(
        Point3::new(x0, cy + radius, cz),
        origin,
        Vector3::unit_x(),
        8,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_x() * height)
}

fn sphere(center: Point3, radius: f64) -> Solid {
    let seed = builder::vertex(center + Vector3::unit_y() * radius);
    let wire: Wire = builder::revolve(
        &seed,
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
        4,
    );
    Solid::try_new(vec![shell]).expect("sphere shell must form a solid")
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
fn two_balls_common_tiny() {
    // Centers are separated by slightly less than two radii, so the common
    // lens is tiny; an accepted result must still be positively oriented.
    let center = Point3::new(-8.810344, 0.0, 0.0);
    let ball0 = sphere(center, 1.0);
    let ball1 = sphere(center + Vector3::unit_x() * 1.999, 1.0);
    match truck_craft_solid::and(&ball0, &ball1, TOL) {
        Ok(common) => {
            let measured = volume(&common);
            assert!(
                measured.is_finite() && measured > 0.0,
                "two balls common must never return non-positive volume {measured}"
            );
            assert!(
                measured < 1.0e-2,
                "two balls common returned implausibly large volume {measured}"
            );
        }
        Err(error) => {
            // Fail-closed refusal is the other permitted outcome.
            let _ = error;
        }
    }
}

#[test]
fn steinmetz_union_fail_closed() {
    let vertical = cylinder_z(0.0, 0.0, 0.0, 2.0, 10.0);
    let horizontal = cylinder_x(-5.0, 0.0, 5.0, 2.0, 10.0);
    let one_volume = PI * 2.0 * 2.0 * 10.0;
    let steinmetz = 16.0 * 2.0_f64.powi(3) / 3.0;
    let expected_union = 2.0 * one_volume - steinmetz;
    match truck_craft_solid::or(&vertical, &horizontal, TOL) {
        Ok(union) => {
            let measured = volume(&union);
            assert!(
                (measured - expected_union).abs() <= expected_union * 5.0e-3,
                "steinmetz union volume {measured:.6} must subtract the common \
                 intersection {steinmetz:.6}; got {measured:.6}, expected {expected_union:.6}"
            );
            assert!(
                (measured - 2.0 * one_volume).abs() > one_volume * 0.1,
                "steinmetz union must never silently return V1 + V2"
            );
        }
        Err(error) => {
            // Fail-closed refusal is acceptable; returning V1 + V2 is not.
            let _ = error;
        }
    }
}

#[test]
fn boolean_parallel_bit_exact() {
    let run = |threads: usize| -> (u64, u64, usize, usize) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool");
        pool.install(|| {
            let mut solid = cuboid([0.0, 0.0, 0.0], [80.0, 50.0, 2.0]);
            for x in [16.0, 32.0, 48.0, 64.0] {
                for y in [10.0, 20.0, 30.0, 40.0] {
                    let drill = cylinder_z(x, y, -0.1, 0.4, 2.2);
                    solid = truck_craft_solid::difference(&solid, &drill, TOL)
                        .expect("hole difference");
                }
            }
            let mesh = solid.triangulation(MESH_TOL).to_polygon();
            let volume_bits = mesh.volume().to_bits();
            let area_bits = surface_area(&solid).to_bits();
            (
                volume_bits,
                area_bits,
                solid.face_iter().count(),
                solid
                    .boundaries()
                    .iter()
                    .map(|shell| shell.edge_iter().count())
                    .sum(),
            )
        })
    };

    let one = run(1);
    let many = run(4);
    assert_eq!(
        one.0, many.0,
        "volume must be bit-identical across thread counts"
    );
    assert_eq!(
        one.1, many.1,
        "area must be bit-identical across thread counts"
    );
    assert_eq!(one.2, many.2, "face count must match across thread counts");
    assert_eq!(one.3, many.3, "edge count must match across thread counts");
    let volume = f64::from_bits(one.0);
    let expected = 80.0 * 50.0 * 2.0 - 16.0 * PI * 0.4 * 0.4 * 2.0;
    assert!(
        (volume - expected).abs() < 1.0,
        "16-hole plate volume {volume:.6} against expected {expected:.6}"
    );
}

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

fn v011_cylinder(origin: [f64; 3], axis: [f64; 3], radius: f64, height: f64) -> Solid {
    let axis = Vector3::new(axis[0], axis[1], axis[2]).normalize();
    let candidate = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    let radial = axis.cross(candidate).normalize();
    let origin = Point3::new(origin[0], origin[1], origin[2]);
    let start = origin + radial * radius;
    let wire: Wire = primitive::circle(start, origin, axis, 2);
    let face = builder::try_attach_plane(&[wire]).expect("v011 cylinder base");
    builder::extrude(&face, axis * height)
}

fn v011_sphere(center: [f64; 3], radius: f64) -> Solid {
    let c = Point3::new(center[0], center[1], center[2]);
    let vertex = builder::vertex(Point3::new(center[0], center[1] + radius, center[2]));
    let wire: Wire = builder::revolve(
        &vertex,
        c,
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let shell: Shell =
        builder::revolve_wire(&wire, c, Vector3::unit_y(), builder::SweepAngle::Closed, 4);
    Solid::try_new(vec![shell]).expect("v011 sphere")
}

#[test]
fn brep410_two_balls_common_tiny_probe_orientation() {
    let outer = v011_sphere([0.0, 0.0, 0.0], 5.511);
    let inner = v011_sphere([-8.810_344, 0.249_710_436_1, 0.191_082_142_2], 3.317);
    let tol = v011_boolean_tolerance(&outer, &inner);
    match truck_craft_solid::and(&outer, &inner, tol) {
        Ok(solid) => {
            let measured = solid.triangulation(0.001).to_polygon().volume();
            assert!(
                measured.is_finite() && measured > 0.0,
                "two_balls_probe_0 must have positive signed volume, got {measured}"
            );
            assert!(
                (measured - 0.000_943_549).abs() < 2.0e-4,
                "two_balls_probe_0 volume {measured:.9} deviates from ~0.000943549"
            );
        }
        Err(_) => {
            // Fail-closed refusal is allowed.
        }
    }
}

#[test]
fn brep410_steinmetz_union_never_returns_sum_of_volumes() {
    let along_x = v011_cylinder([-15.0, 0.0, 0.0], [1.0, 0.0, 0.0], 5.0, 30.0);
    let along_y = v011_cylinder([0.0, -15.0, 0.0], [0.0, 1.0, 0.0], 5.0, 30.0);
    let tol = v011_boolean_tolerance(&along_x, &along_y);
    let v_sum = 2.0 * PI * 25.0 * 30.0;
    let v_expected = v_sum - 16.0 * 125.0 / 3.0;
    match truck_craft_solid::or(&along_x, &along_y, tol) {
        Ok(union) => {
            let measured = volume(&union);
            assert!(
                (measured - v_sum).abs() > 200.0,
                "brep410_steinmetz_union MUST NOT return V1 + V2 ({measured:.3} vs {v_sum:.3})"
            );
            assert!(
                (measured - v_expected).abs() <= v_expected * 5.0e-3,
                "brep410_steinmetz_union volume {measured:.3}, expected {v_expected:.3}"
            );
        }
        Err(_) => {
            // Fail-closed refusal is the required safe outcome until 1A.3.
        }
    }
}

#[test]
fn brep410_plate_cross_drilled_audit() {
    let mut plate = cuboid([0.0, 0.0, 0.0], [14.0, 8.0, 4.0]);
    let h1 = v011_cylinder([3.5, 4.0, -1.0], [0.0, 0.0, 1.0], 1.25, 6.0);
    plate = truck_craft_solid::difference(&plate, &h1, v011_boolean_tolerance(&plate, &h1))
        .expect("first z-hole");
    let h2 = v011_cylinder([10.5, 4.0, -1.0], [0.0, 0.0, 1.0], 1.25, 6.0);
    plate = truck_craft_solid::difference(&plate, &h2, v011_boolean_tolerance(&plate, &h2))
        .expect("second z-hole");
    let bore = v011_cylinder([-1.0, 4.5, 2.0], [1.0, 0.0, 0.0], 1.4, 16.0);
    match truck_craft_solid::difference(&plate, &bore, v011_boolean_tolerance(&plate, &bore)) {
        Ok(solid) => {
            let measured = volume(&solid);
            let expected = 343.842_328_308_811_2;
            assert!(
                (measured - expected).abs() <= expected * 2.0e-2,
                "plate_cross_drilled returned wrong volume {measured:.6} (expected {expected:.6})"
            );
        }
        Err(_) => {
            // Fail-closed refusal is permitted instead of wrong volume 322.525.
        }
    }
}

#[test]
fn complement_and_audit_allows_difference_and_rejects_noop() {
    let plate = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 4.0]);
    let mut bore = cylinder_z(10.0, 10.0, -1.0, 1.0, 6.0);
    bore.not();
    let result = truck_craft_solid::and(&plate, &bore, TOL)
        .expect("complement-and with positive plate > |tool| must succeed");
    let measured = volume(&result);
    let expected = 20.0 * 20.0 * 4.0 - PI * 1.0 * 1.0 * 4.0;
    assert!(
        (measured - expected).abs() <= expected * 1.0e-2,
        "complement-and volume {measured:.4}, expected {expected:.4}"
    );
}

#[test]
fn brep410_aslant_drill_turn90_audit() {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let tilt_deg = 18.0_f64;
    let tilt = tilt_deg.to_radians();
    let radius = 1.926_118_566_f64;
    let height = 10.0_f64;
    let length = 2.0 * ((height / 2.0 + radius * tilt.sin()) / tilt.cos() + 1.0);
    let center = [5.0_f64, 5.0, height / 2.0];
    let cos_tilt = tilt.cos();
    let expected_volume = 1000.0 - PI * radius * radius * height / cos_tilt;
    for turn_deg in [90.0_f64, 89.999_91, 90.000_09] {
        let turn = turn_deg.to_radians();
        let axis = [tilt.sin() * turn.cos(), tilt.sin() * turn.sin(), tilt.cos()];
        let origin = [
            center[0] - axis[0] * length / 2.0,
            center[1] - axis[1] * length / 2.0,
            center[2] - axis[2] * length / 2.0,
        ];
        let drill = v011_cylinder(origin, axis, radius, length);
        let tol = v011_boolean_tolerance(&block, &drill);
        let solid = truck_craft_solid::difference(&block, &drill, tol)
            .unwrap_or_else(|e| panic!("aslant drill turn {turn_deg:.5} failed: {e}"));
        assert_eq!(
            solid.boundaries()[0].shell_condition(),
            truck_craft_topology::shell::ShellCondition::Closed,
            "aslant drill turn {turn_deg:.5} must be Closed"
        );
        let measured = volume(&solid);
        assert!(
            (measured - expected_volume).abs() <= expected_volume * 2.0e-3,
            "aslant drill turn {turn_deg:.5}: volume {measured:.4}, expected {expected_volume:.4}"
        );
    }
}

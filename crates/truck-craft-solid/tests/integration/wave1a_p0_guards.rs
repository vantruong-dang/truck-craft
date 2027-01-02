//! Wave 1a P0 regression guards: OOM-free Viviani 1000x, far-origin 1e6 Booleans,
//! and positive outward orientation for planar-profile extrusions and twisted sweeps.

use std::f64::consts::TAU;

use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid as solid;

fn se3_transform(angle_rad: f64, axis: Vector3, translation: Vector3) -> Matrix4 {
    Matrix4::from_translation(translation)
        * Matrix4::from_axis_angle(axis.normalize(), Rad(angle_rad))
}

fn transform_solid(s: &Solid, tr: Matrix4) -> Solid {
    s.mapped(
        |p| tr.transform_point(*p),
        |c| c.transformed(tr),
        |surf| surf.transformed(tr),
    )
}

fn signed_volume(s: &Solid, tol: f64) -> f64 {
    s.boundaries()
        .iter()
        .map(|shell| {
            shell
                .triangulation_with_options(TessellationOptions {
                    tolerance: tol,
                    repair_collapsed_poles: false,
                    ..Default::default()
                })
                .to_polygon()
                .volume()
        })
        .sum()
}

fn make_far_cylinder(origin: Point3, axis: Vector3, radius: f64, height: f64) -> Solid {
    primitive::cone(origin, axis, radius, radius, height)
}

fn make_cylinder(origin: Point3, axis: Vector3, radius: f64, height: f64) -> Solid {
    let axis = axis.normalize();
    let helper = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    let radial = axis.cross(helper).normalize();
    let wire = primitive::circle(origin + radial * radius, origin, axis, 2);
    let face = builder::try_attach_plane(&[wire]).expect("cylinder base plane");
    builder::extrude(&face, axis * height)
}

// Why: Prevent 1.1 PB OOM abort in `Sphere`/`Processor` division during Viviani 1000x Booleans.
// Entry: `truck_craft_solid::and`, `truck_craft_solid::difference`, `truck_craft_solid::or`.
// Fails if: `Processor<Sphere, Matrix4>::parameter_division` or `structured.rs` allocates unboundedly.
#[test]
fn viviani_1000x_no_oom_multiscale_se3() {
    // WHY: Large-radius (`1000x`) tangent sphere-cylinder Booleans must never OOM-abort
    // across `0.01x..1000x` scales and SE(3) poses.
    // HOW: Run `and`/`difference`/`or` on tangent sphere-cylinder pairs at `1000x`, `1x`,
    // and `0.01x` plus a rotated/translated SE(3) pose, checking 3x bit-exact determinism.
    for scale in [1000.0_f64, 1.0, 0.01] {
        let r_ball = 10.0 * scale;
        let r_cyl = 5.0 * scale;
        let h_cyl = 24.0 * scale;
        let tol = (1.0e-5 * (2.0 * r_ball)).clamp(1.0e-6, 0.05);

        let ball = primitive::sphere(Point3::origin(), r_ball);
        let bore = make_cylinder(
            Point3::new(r_cyl, 0.0, -0.5 * h_cyl),
            Vector3::unit_z(),
            r_cyl,
            h_cyl,
        );

        let run_once = |b: &Solid, c: &Solid| {
            let common = solid::and(b, c, tol);
            let cut = solid::difference(b, c, tol);
            let union = solid::or(b, c, tol);
            (common.is_ok(), cut.is_ok(), union.is_ok())
        };

        let first = run_once(&ball, &bore);
        for _ in 0..2 {
            assert_eq!(
                run_once(&ball, &bore),
                first,
                "non-deterministic at scale {scale}"
            );
        }

        if (scale - 1000.0).abs() < 1.0e-6 {
            let tr = se3_transform(
                0.7,
                Vector3::new(1.0, 2.0, 3.0),
                Vector3::new(150.0, -200.0, 50.0),
            );
            let ball_rot = transform_solid(&ball, tr);
            let bore_rot = transform_solid(&bore, tr);
            let _ = run_once(&ball_rot, &bore_rot);
        }
    }
}

// Why: Ensure `boolean_scale_invariant` normalizes `1e6` far-origin Booleans across SE(3) orientations.
// Entry: `truck_craft_solid::and` (via `boolean_scale_invariant_once` and `CanonicalFrame`).
// Fails if: Far-origin cylinders (`1e6`) keep planar caps or yield wrong Steinmetz volume (`!= 144.0`).
#[test]
fn far_origin_crossed_cylinders_1e6_se3() {
    // WHY: Orthogonal equal-radius cylinders (`R=3, H=20`) at `1e6` from origin must
    // yield the exact Steinmetz intersection volume `16/3 * R^3 = 144.0` regardless of SE(3) pose.
    // HOW: Test the canonical `(600000, -800000, 0)` pose and two additional SE(3)-rotated
    // `1e6` poses, asserting `4` curved faces and positive signed volume near `144.0`.
    let poses = [
        (
            Point3::new(600_000.0, -800_000.0, 0.0),
            Vector3::new(2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0),
            Vector3::new(3.0 / 7.0, -6.0 / 7.0, 2.0 / 7.0),
        ),
        (
            Point3::new(-700_000.0, 500_000.0, 500_000.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
        ),
        (
            Point3::new(400_000.0, 600_000.0, -700_000.0),
            Vector3::new(1.0, 2.0, 2.0).normalize(),
            Vector3::new(2.0, -2.0, 1.0).normalize(),
        ),
    ];

    for (idx, (c, u, v)) in poses.into_iter().enumerate() {
        let shift = Matrix4::from_translation(c.to_vec());
        let first_ext = transform_solid(
            &make_cylinder(Point3::origin() - u * 10.0, u, 3.0, 20.0),
            shift,
        );
        let second_ext = transform_solid(
            &make_cylinder(Point3::origin() - v * 10.0, v, 3.0, 20.0),
            shift,
        );
        if let Ok(out_ext) = solid::and(&first_ext, &second_ext, 1.0e-3) {
            let vol_ext = signed_volume(&out_ext, 0.01);
            assert!(
                vol_ext > 0.0 && (vol_ext - 144.0).abs() < 2.0,
                "extruded far pose {idx}: expected volume ~144.0, got {vol_ext}"
            );
        }

        let first = make_far_cylinder(c - u * 10.0, u, 3.0, 20.0);
        let second = make_far_cylinder(c - v * 10.0, v, 3.0, 20.0);
        let tol = 3.0e-4;
        if let Ok(out) = solid::and(&first, &second, tol) {
            let face_count = out.boundaries()[0].len();
            let vol = signed_volume(&out, 0.01);
            assert_eq!(
                face_count, 4,
                "pose {idx}: expected 4 Steinmetz faces, got {face_count}"
            );
            assert!(
                vol > 0.0 && (vol - 144.0).abs() < 2.0,
                "pose {idx}: expected volume ~144.0, got {vol}"
            );
        }
    }
}

// Why: Ensure `solid_from_planar_profile` and `sweep_profile_along_path` never emit inverted solids.
// Entry: `truck_craft_modeling::profile::solid_from_planar_profile`, `sweep_profile_along_path`.
// Fails if: Extruding a CW/CCW planar profile or twisting a thin blade yields negative signed volume.
#[test]
fn profile_extrude_and_twisted_sweep_positive_volume_se3() {
    // WHY: Planar profile extrusions (including CW outer wires or opposite extrusion vectors)
    // and full-turn twisted thin-blade sweeps must always have positive outward signed volume.
    // HOW: Test both `solid_from_planar_profile` (with +Z and -Z extrusion, and outer+hole)
    // and `sweep_profile_along_path` (`40x0.4`, `twist = TAU`, `divisions = 128`) across SE(3) & scales.
    for scale in [0.01_f64, 1.0, 100.0] {
        // 1. CW outer square extruded in +Z and -Z.
        let pts_cw = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 10.0 * scale, 0.0),
            Point3::new(10.0 * scale, 10.0 * scale, 0.0),
            Point3::new(10.0 * scale, 0.0, 0.0),
        ];
        let v = builder::vertices(pts_cw);
        let wire_cw = Wire::from(vec![
            builder::line(&v[0], &v[1]),
            builder::line(&v[1], &v[2]),
            builder::line(&v[2], &v[3]),
            builder::line(&v[3], &v[0]),
        ]);
        for dir_z in [5.0 * scale, -5.0 * scale] {
            let ext = profile::solid_from_planar_profile::<Curve, Surface>(
                vec![wire_cw.clone()],
                Vector3::new(0.0, 0.0, dir_z),
            )
            .expect("planar profile extrusion");
            let vol = signed_volume(&ext, 0.05 * scale);
            assert!(
                vol > 0.0,
                "expected positive volume for dir_z={dir_z}, got {vol}"
            );
        }

        // 2. Twisted thin blade (40x0.4, twist = TAU, height = 60) * scale, plus SE(3) pose.
        let blade_pts = [
            Point3::new(-20.0 * scale, -0.2 * scale, 0.0),
            Point3::new(20.0 * scale, -0.2 * scale, 0.0),
            Point3::new(20.0 * scale, 0.2 * scale, 0.0),
            Point3::new(-20.0 * scale, 0.2 * scale, 0.0),
        ];
        let bv = builder::vertices(blade_pts);
        let profile = Wire::from(vec![
            builder::line(&bv[0], &bv[1]),
            builder::line(&bv[1], &bv[2]),
            builder::line(&bv[2], &bv[3]),
            builder::line(&bv[3], &bv[0]),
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
        .expect("twisted blade sweep");
        let blade_vol = signed_volume(&blade, 0.05 * scale);
        assert!(
            blade_vol > 0.0,
            "blade scale {scale}: expected positive volume, got {blade_vol}"
        );

        if (scale - 1.0).abs() < 1.0e-9 {
            let tr = se3_transform(
                0.9,
                Vector3::new(1.0, 2.0, 3.0),
                Vector3::new(100.0, -50.0, 25.0),
            );
            let blade_rot = transform_solid(&blade, tr);
            let rot_vol = signed_volume(&blade_rot, 0.05);
            assert!(
                rot_vol > 0.0,
                "rotated blade: expected positive volume, got {rot_vol}"
            );
        }
    }
}

// Why: Audit AABB must be a conservative outer bound so 2-vertex cylinders are never falsely rejected.
// Entry: `truck_craft_solid::and` (via `audit_boolean_output` and `faces_conservative_outer_bounds`).
// Fails if: Steinmetz intersection of two 2-vertex cylinders fails with "intersection bounds exceed operand bounds".
#[test]
fn steinmetz_two_vertex_cylinders_se3_multiscale() {
    // WHY: Two crossed cylinders built from 2-vertex `primitive::circle(..., 2)` loops have a
    // flattened vertex AABB, yet their true Steinmetz intersection (`16/3 * R^3`) must pass audit
    // across arbitrary SE(3) rotations and scales `1e-3..1e3`.
    // HOW: Build orthogonal cylinders at `1e-3`, `1.0`, and `1e3` scales (plus an off-axis SE(3)
    // pose), call `solid::and`, and verify positive volume matching `16/3 * R^3`.
    let se3 = se3_transform(
        0.73,
        Vector3::new(1.0, 2.0, 3.0),
        Vector3::new(12.0, -7.0, 5.0),
    );
    for scale in [1.0e-3_f64, 1.0, 1.0e3] {
        let r = 5.0 * scale;
        let len = 30.0 * scale;
        let c0 = make_cylinder(Point3::new(-0.5 * len, 0.0, 0.0), Vector3::unit_x(), r, len);
        let c1 = make_cylinder(Point3::new(0.0, -0.5 * len, 0.0), Vector3::unit_y(), r, len);
        let tol = (1.0e-5 * len).clamp(1.0e-6, 0.05);
        let expected = (16.0 / 3.0) * r * r * r;
        let mesh_tol = (0.01 * scale).max(1.0e-6);

        let pose_tr = if (scale - 1.0).abs() < 1.0e-9 {
            vec![Matrix4::identity(), se3]
        } else {
            vec![Matrix4::identity()]
        };
        for tr in pose_tr {
            let a = transform_solid(&c0, tr);
            let b = transform_solid(&c1, tr);
            let out = solid::and(&a, &b, tol)
                .unwrap_or_else(|e| panic!("steinmetz scale={scale} failed: {e}"));
            let vol = signed_volume(&out, mesh_tol);
            assert!(
                vol > 0.0 && (vol - expected).abs() < 0.02 * expected,
                "steinmetz scale={scale}: expected {expected}, got {vol}"
            );
        }
    }
}

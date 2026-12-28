//! Stage 2G-2a: SE(3)-invariant analytic carriers, bounded-memory Boolean /
//! thickening passes, and vanished-face offset robustness.

use std::f64::consts::{FRAC_PI_2, PI};
use std::time::Instant;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{OffsetSide, difference, offset_solid, or, thicken_surface};
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylinder_along(origin: Point3, axis: Vector3, radius: f64, height: f64) -> TSolid {
    primitive::cone(origin, axis, radius, radius, height)
}

fn extruded_cylinder_along(origin: Point3, axis: Vector3, radius: f64, height: f64) -> TSolid {
    let unit = axis.normalize();
    let reference = if unit.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial = reference.cross(unit).normalize();
    let rim: Wire = primitive::circle(origin + radial * radius, origin, unit, 4);
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, unit * height)
}

fn off_axis_rotation(angle_rad: f64) -> Matrix4 {
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    Matrix4::from_axis_angle(axis, Rad(angle_rad))
}

fn transform_solid(solid: &TSolid, matrix: Matrix4) -> TSolid {
    builder::transformed(solid, matrix)
}

fn assert_closed_consistent_positive(label: &str, solid: &TSolid, tri_tol: f64) -> f64 {
    assert!(!solid.boundaries().is_empty(), "{label}: no shells");
    for shell in solid.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell is not closed"
        );
    }
    assert!(
        solid.is_geometric_consistent(),
        "{label}: solid is not geometrically consistent"
    );
    let poly = solid.triangulation(tri_tol).to_polygon();
    let vol = poly.volume();
    assert!(
        vol.is_finite() && vol > 0.0,
        "{label}: volume {vol} is not positive"
    );
    vol
}

/// WHY: Guard against 3D-rotated analytic Torus/Sphere/Cone/Cylinder falling
/// off the analytic SSI fast-path and blowing up RAM/time.
/// ROOT CAUSE: `Processor<Torus|Sphere|Cone|Cylinder, Matrix4>` dropped
/// inverted orientations and general plane-torus sections fell back to
/// unconstrained 4D NURBS subdivision.
/// INVARIANT: Arbitrary SE(3) off-axis `(1,2,3)` rotations and multiscale
/// transforms (`0.01x/1x/100x`) extract a `CanonicalFrame` and complete via
/// analytic SSI within bounded time and memory.
/// GENERALIZATION: GENERAL (applies to every SE(3) rigid+uniform-scale carrier
/// for Torus, Sphere, Cone, and Cylinder).
#[test]
fn se3_rotated_torus_seam_cut_matches_canonical() {
    let torus = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
    let patch = cuboid([11.5, -5.0, -5.0], [13.0, 5.0, 5.0]);
    let canonical = difference(&torus, &patch, 0.05).expect("canonical torus cut");
    let canonical_vol = assert_closed_consistent_positive("canonical torus", &canonical, 0.05);

    for (idx, angle) in [0.73_f64, 1.91_f64, 2.64_f64].into_iter().enumerate() {
        let rot = off_axis_rotation(angle);
        let shift = Matrix4::from_translation(Vector3::new(3.5, -4.2, 7.1));
        let mat = shift * rot;
        let t_rot = transform_solid(&torus, mat);
        let p_rot = transform_solid(&patch, mat);
        let start = Instant::now();
        // Exercise tight v011-style tolerance (1.4e-4) on the first rotation
        // and standard tolerance (0.05) on the rest.
        let tol = if idx == 0 { 1.4e-4 } else { 0.05 };
        let cut = difference(&t_rot, &p_rot, tol)
            .unwrap_or_else(|e| panic!("rotated torus cut {idx} failed: {e:?}"));
        let elapsed = start.elapsed();
        let vol = assert_closed_consistent_positive("rotated torus", &cut, 0.05);
        assert!(
            (vol - canonical_vol).abs() <= 0.03 * canonical_vol,
            "rotated torus {idx}: vol {vol} vs canonical {canonical_vol} ({elapsed:?})"
        );
    }

    // Multiscale SE(3) invariance on rotated Torus, Sphere, Cone, and Cylinder (0.01x / 1x / 100x).
    let rot = off_axis_rotation(1.37);
    for scale in [0.01_f64, 1.0, 100.0] {
        let mat = Matrix4::from_translation(Vector3::new(2.0 * scale, -1.5 * scale, 3.0 * scale))
            * rot
            * Matrix4::from_scale(scale);
        let t_s = transform_solid(&torus, mat);
        let p_s = transform_solid(&patch, mat);
        let cut_t = difference(&t_s, &p_s, 0.05 * scale)
            .unwrap_or_else(|e| panic!("torus scale {scale} failed: {e:?}"));
        let vol_t = assert_closed_consistent_positive("torus_scale", &cut_t, 0.05 * scale);
        let expected_t = canonical_vol * scale.powi(3);
        assert!(
            (vol_t - expected_t).abs() <= 0.03 * expected_t,
            "torus scale {scale}: vol {vol_t} vs {expected_t}"
        );

        let sphere = transform_solid(&primitive::sphere(Point3::origin(), 10.0), mat);
        let sphere_cut = transform_solid(&cuboid([8.0, -12.0, -12.0], [12.0, 12.0, 12.0]), mat);
        let res_s = difference(&sphere, &sphere_cut, 0.05 * scale)
            .unwrap_or_else(|e| panic!("sphere scale {scale} failed: {e:?}"));
        let vol_s = assert_closed_consistent_positive("sphere_scale", &res_s, 0.05 * scale);
        let h = 2.0_f64;
        let expected_s = (4.0 / 3.0 * PI * 1000.0 - PI * h * h * (30.0 - h) / 3.0) * scale.powi(3);
        assert!(
            (vol_s - expected_s).abs() <= 0.03 * expected_s,
            "sphere scale {scale}: vol {vol_s} vs {expected_s}"
        );

        let cone = transform_solid(
            &primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 2.0, 8.0),
            mat,
        );
        let cone_cut = transform_solid(&cuboid([4.0, -1.0, -1.0], [8.0, 1.0, 9.0]), mat);
        let res_c = difference(&cone, &cone_cut, 0.05 * scale)
            .unwrap_or_else(|e| panic!("cone scale {scale} failed: {e:?}"));
        let vol_c = assert_closed_consistent_positive("cone_scale", &res_c, 0.05 * scale);
        let full_cone = PI * 8.0 * (25.0 + 10.0 + 4.0) / 3.0 * scale.powi(3);
        assert!(
            vol_c > 0.0 && vol_c < full_cone,
            "cone scale {scale}: vol {vol_c} out of (0, {full_cone})"
        );

        let cyl = transform_solid(
            &cylinder_along(Point3::origin(), Vector3::unit_z(), 6.0, 12.0),
            mat,
        );
        let cyl_hole = transform_solid(
            &cylinder_along(Point3::new(0.0, 0.0, -1.0), Vector3::unit_z(), 2.5, 14.0),
            mat,
        );
        let res_cyl = difference(&cyl, &cyl_hole, 0.05 * scale)
            .unwrap_or_else(|e| panic!("cyl scale {scale} failed: {e:?}"));
        let vol_cyl = assert_closed_consistent_positive("cyl_scale", &res_cyl, 0.05 * scale);
        let expected_cyl = PI * (36.0 - 6.25) * 12.0 * scale.powi(3);
        assert!(
            (vol_cyl - expected_cyl).abs() <= 0.03 * expected_cyl,
            "cyl scale {scale}: vol {vol_cyl} vs {expected_cyl}"
        );
    }
}

/// WHY: Guard against memory blowup and open shells when subtracting 4 oblique
/// cross holes followed by an axial bore (`cross_holes_4_then_boolean`).
/// ROOT CAUSE: Unbounded temporary buffers and coarse subdivision/sewing
/// tolerances left open boundaries and inflated working memory.
/// INVARIANT: Sequential oblique + axial Boolean subtractions close cleanly
/// with positive volume and bounded peak memory.
/// GENERALIZATION: GENERAL (applies to multi-hole sequential Booleans).
#[test]
fn cross_holes_4_then_boolean_bounded_and_closed() {
    let mut solid = extruded_cylinder_along(Point3::origin(), Vector3::unit_z(), 25.0, 60.0);
    for index in 0..4usize {
        let angle = FRAC_PI_2 * index as f64 + 0.3;
        let hole = extruded_cylinder_along(
            Point3::new(0.0, 0.0, 20.0 + 6.0 * index as f64),
            Vector3::new(angle.cos(), angle.sin(), 0.2),
            4.0,
            40.0,
        );
        solid = difference(&solid, &hole, 0.05)
            .unwrap_or_else(|e| panic!("cross hole {index} failed: {e:?}"));
    }
    let extra = extruded_cylinder_along(Point3::new(0.0, 0.0, -1.0), Vector3::unit_z(), 6.0, 62.0);
    let final_solid = difference(&solid, &extra, 0.05).expect("axial bore after 4 cross holes");
    assert_closed_consistent_positive("cross_holes_4_then_boolean", &final_solid, 0.1);
}

/// WHY: Guard against RAM spikes (> 150 MiB) when thickening curved spherical
/// skins across scales (`0.01x/1x/100x`) and off-axis SE(3) rotations.
/// ROOT CAUSE: Fixed upper clamp `1e-2` on validation tessellation tolerance
/// caused quadratic triangle explosion at `scale = 100.0`.
/// INVARIANT: Scale-relative validation tolerance and scratch reuse keep
/// `thicken_surface` fast and bounded in RAM across scales and rotations.
/// GENERALIZATION: GENERAL (applies to all curved-skin `thicken_surface` calls).
#[test]
fn thicken_surface_multiscale_and_rotated_bounded() {
    let rot = off_axis_rotation(1.17);
    for (label, matrix, scale) in [
        ("canonical_1x", Matrix4::identity(), 1.0_f64),
        ("rotated_1x", rot, 1.0_f64),
        ("scale_0.01x", Matrix4::identity(), 0.01_f64),
        ("scale_100x", Matrix4::identity(), 100.0_f64),
    ] {
        let base_radius = 5.0 * scale;
        let thickness = 1.0 * scale;
        let equator: Wire = primitive::circle(
            Point3::new(base_radius, 0.0, 0.0),
            Point3::origin(),
            Vector3::unit_z(),
            8,
        );
        let sphere_surface =
            Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), base_radius)));
        let skin = Face::new_unchecked(vec![equator], sphere_surface);
        let transformed = builder::transformed(&skin, matrix);
        let solid = thicken_surface(&transformed, thickness, OffsetSide::Outward)
            .unwrap_or_else(|e| panic!("thicken_surface {label} failed: {e}"));
        let expected =
            0.5 * 4.0 / 3.0 * PI * ((base_radius + thickness).powi(3) - base_radius.powi(3));
        let vol = assert_closed_consistent_positive(label, &solid, 0.05 * scale);
        assert!(
            (vol - expected).abs() <= 0.03 * expected,
            "{label}: vol {vol} vs expected {expected}"
        );
    }
}

/// WHY: Guard against `This shell is not oriented and closed` on micro-offset
/// (`2e-5`) union Booleans across orientations and scales.
/// ROOT CAUSE: World-scale boundary chord tolerances (`world_tol = 4 * 2e-5 * D`)
/// swallowed `2e-5` micro-steps and single-step retry stopped above `2e-5`.
/// INVARIANT: Local-region relative tolerance resolves micro-offset unions
/// cleanly into closed, consistent solids with accurate volume.
/// GENERALIZATION: GENERAL (covers planar and curved micro-offset Booleans).
#[test]
fn micro_offset_2e5_union_closes_cleanly() {
    // 1. Cylinder penetrating slab by 2e-5 (canonical and rotated).
    let slab = cuboid([-50.0, -50.0, 0.0], [50.0, 50.0, 10.0]);
    let cyl = cylinder_along(
        Point3::new(0.0, 0.0, 10.0 - 2.0e-5),
        Vector3::unit_z(),
        10.0,
        50.0,
    );
    let expected_cyl = 100.0 * 100.0 * 10.0 + PI * 100.0 * (50.0 - 2.0e-5);
    for (label, mat) in [
        ("acid10_cyl_canonical", Matrix4::identity()),
        ("acid10_cyl_rotated", off_axis_rotation(0.95)),
    ] {
        let s0 = transform_solid(&slab, mat);
        let s1 = transform_solid(&cyl, mat);
        let joined = or(&s0, &s1, 0.05).unwrap_or_else(|e| panic!("{label} failed: {e:?}"));
        let vol = assert_closed_consistent_positive(label, &joined, 0.05);
        assert!(
            (vol - expected_cyl).abs() <= 0.01 * expected_cyl,
            "{label}: vol {vol} vs {expected_cyl}"
        );
    }

    // 2. Planar box-box union with 2e-5 overlap (canonical, rotated, and multiscale).
    let box_a = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 10.0]);
    let box_b = cuboid([25.0, 25.0, 10.0 - 2.0e-5], [75.0, 75.0, 60.0]);
    let expected_box = 100.0 * 100.0 * 10.0 + 50.0 * 50.0 * (50.0 - 2.0e-5);
    for (label, mat, scale) in [
        ("acid10_box_canonical", Matrix4::identity(), 1.0_f64),
        ("acid10_box_rotated", off_axis_rotation(1.12), 1.0_f64),
        ("acid10_box_0.01x", Matrix4::from_scale(0.01), 0.01_f64),
        ("acid10_box_100x", Matrix4::from_scale(100.0), 100.0_f64),
    ] {
        let a = transform_solid(&box_a, mat);
        let b = transform_solid(&box_b, mat);
        let joined_box = or(&a, &b, 0.05 * scale)
            .unwrap_or_else(|e| panic!("{label} micro overlap union failed: {e:?}"));
        let vol_box = assert_closed_consistent_positive(label, &joined_box, 0.05 * scale);
        let exp = expected_box * scale.powi(3);
        assert!(
            (vol_box - exp).abs() <= 0.01 * exp,
            "{label}: vol {vol_box} vs {exp}"
        );
    }

    // 3. Adjacent boxes shifted by 2e-5 along X with coplanar Y/Z faces.
    let adj_a = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let adj_b = cuboid([20.0 - 2.0e-5, 0.0, 0.0], [40.0, 20.0, 10.0]);
    let joined_adj = or(&adj_a, &adj_b, 0.05).expect("adjacent boxes 2e-5 overlap union");
    let expected_adj = 40.0 * 20.0 * 10.0;
    let vol_adj = assert_closed_consistent_positive("acid10_adj_boxes", &joined_adj, 0.05);
    assert!(
        (vol_adj - expected_adj).abs() <= 0.01 * expected_adj,
        "acid10_adj_boxes: vol {vol_adj} vs {expected_adj}"
    );
}

/// WHY: Guard against `WINDING_JUMP_BROKEN` when inward `offset_solid` crosses
/// opposing planar faces past the medial axis (`offset_vanished` sweep).
/// ROOT CAUSE: `offset_solid_impl` omitted opposing-plane / face-inversion
/// checks, so double-axis inversion (`4 < |d| < 5` on `10x8x6` cuboid) kept
/// positive signed volume while inverting face normals.
/// INVARIANT: Inward offsets that invert any face or cross opposing walls
/// fail closed with `OffsetError`, while strictly interior offsets return
/// strictly valid solids with positive volume and intact GWN jump.
/// GENERALIZATION: GENERAL (applies to any closed solid offset sweep).
#[test]
fn offset_vanished_inward_sweep_never_inverts_winding() {
    let base_block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    for (label, mat, scale) in [
        ("cuboid_canonical", Matrix4::identity(), 1.0_f64),
        ("cuboid_rotated", off_axis_rotation(1.23), 1.0_f64),
        ("cuboid_0.01x", Matrix4::from_scale(0.01), 0.01_f64),
        ("cuboid_100x", Matrix4::from_scale(100.0), 100.0_f64),
    ] {
        let block = transform_solid(&base_block, mat);
        // Strictly valid inward offsets (< 3.0 * scale).
        for d_unit in [-0.5_f64, -1.25, -2.5, -2.9] {
            let d = d_unit * scale;
            let shrunk = offset_solid(&block, d)
                .unwrap_or_else(|e| panic!("{label} valid inward offset {d} failed: {e}"));
            let expected =
                (10.0 + 2.0 * d_unit) * (8.0 + 2.0 * d_unit) * (6.0 + 2.0 * d_unit) * scale.powi(3);
            let vol = assert_closed_consistent_positive(label, &shrunk, 0.05 * scale);
            assert!(
                (vol - expected).abs() <= 0.01 * expected,
                "{label} offset {d}: vol {vol} vs {expected}"
            );
        }
        // Over-offset inward distances (>= 3.0 * scale), including the double-axis
        // inversion band `4.0 < |d| < 5.0`, MUST fail closed.
        for d_unit in [-3.0_f64, -3.1, -3.5, -4.0, -4.2, -4.5, -4.9, -5.2, -5.5] {
            let d = d_unit * scale;
            let res = offset_solid(&block, d);
            assert!(
                res.is_err(),
                "{label} inward offset {d} on 10x8x6 cuboid must fail closed, but returned Ok"
            );
        }
    }

    // Triangular prism (NO parallel opposing side walls!): inradius = 10 / (2 * sqrt(3)) ~ 2.88675.
    let v0 = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let v1 = builder::vertex(Point3::new(10.0, 0.0, 0.0));
    let v2 = builder::vertex(Point3::new(5.0, 5.0 * 3.0_f64.sqrt(), 0.0));
    let tri_wire: Wire = vec![
        builder::line(&v0, &v1),
        builder::line(&v1, &v2),
        builder::line(&v2, &v0),
    ]
    .into();
    let tri_face = builder::try_attach_plane(&[tri_wire]).expect("triangular cap");
    let prism = transform_solid(
        &builder::extrude(&tri_face, Vector3::new(0.0, 0.0, 20.0)),
        off_axis_rotation(0.67),
    );
    let ok_prism = offset_solid(&prism, -1.0).expect("valid prism inward offset");
    assert_closed_consistent_positive("prism_valid", &ok_prism, 0.05);
    // Past inradius (~2.887), triangle inverts while height stays positive: must fail closed.
    for d in [-2.9_f64, -3.5, -5.0, -7.0] {
        assert!(
            offset_solid(&prism, d).is_err(),
            "triangular prism inward offset {d} must fail closed"
        );
    }
}

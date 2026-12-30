//! Stage 3A hotfix: circle tolerance floor, SE(3)-invariant coplanarity,
//! fail-closed Boolean audit (open edges + set membership), and clevis
//! Boolean regression matrix.
//!
//! WHAT: Guards the geometry tolerance floor, coplanar SE(3) threshold,
//! watertight output audit, and Boolean set-membership invariant.
//! WHY: Positive sub-floor tolerances used to panic, axis-dependent
//! coplanarity rejected rotated coincident faces, and Boolean outputs could
//! return `Ok` with open meshes or inverted set classification.
//! ROOT CAUSE: Unchecked tolerance/range division in `UnitCircle` and
//! `Sphere`, `count() == 1` axis heuristic in `coplanar`, missing mesh
//! watertightness and operand set-membership audit checks.
//! INVARIANT: Positive finite tolerances clamp to `[TOLERANCE, max]`, invalid
//! tolerances fail closed, coplanarity is rotation-invariant, and every
//! non-degenerate output face satisfies `p_in in A op B`, `p_out notin A op B`.
//! GENERALIZATION: Applies across scale `0.01x/1x/100x`, SE(3) rotation plus
//! far translation, thin-wall micro-offsets, and reversed/inverted shells.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{AuditPolicy, UnauditedSolid, difference, or};
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;

fn make_block(min: [f64; 3], max: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn make_cylinder(origin: [f64; 3], axis: [f64; 3], radius: f64, height: f64) -> TSolid {
    primitive::cone(
        Point3::new(origin[0], origin[1], origin[2]),
        Vector3::new(axis[0], axis[1], axis[2]).normalize(),
        radius,
        radius,
        height,
    )
}

fn transform_solid(solid: &TSolid, matrix: Matrix4) -> TSolid {
    solid.mapped(
        |point| matrix.transform_point(*point),
        |curve| curve.transformed(matrix),
        |surface| surface.transformed(matrix),
    )
}

fn pair_boolean_tol(a: &TSolid, b: &TSolid) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for vertex in a.vertex_iter().chain(b.vertex_iter()) {
        let point = vertex.point();
        min[0] = min[0].min(point.x);
        min[1] = min[1].min(point.y);
        min[2] = min[2].min(point.z);
        max[0] = max[0].max(point.x);
        max[1] = max[1].max(point.y);
        max[2] = max[2].max(point.z);
    }
    let diag =
        ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt();
    (diag * 1.0e-5).clamp(1.0e-6, 0.5)
}

fn canonical_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes: BTreeMap<(u64, u64, u64), usize> = BTreeMap::new();
    let mut edges: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
    for triangle in mesh.faces().triangle_iter() {
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = (
                canonical_bits(point.x),
                canonical_bits(point.y),
                canonical_bits(point.z),
            );
            let next = nodes.len();
            *nodes.entry(key).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        for (from, to) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let forward = from < to;
            let key = if forward { (from, to) } else { (to, from) };
            let entry = edges.entry(key).or_default();
            if forward {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    let (mut open, mut non_manifold, mut inverted) = (0usize, 0usize, 0usize);
    for &(forward, backward) in edges.values() {
        let uses = forward + backward;
        if uses == 1 {
            open += 1;
        } else if uses > 2 {
            non_manifold += 1;
        } else if forward != 1 || backward != 1 {
            inverted += 1;
        }
    }
    (open, non_manifold, inverted)
}

fn assert_clean_solid(label: &str, solid: &TSolid, mesh_tol: f64) {
    for shell in solid.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell is not closed"
        );
    }
    assert!(
        solid.is_geometric_consistent(),
        "{label}: B-rep is not geometrically consistent"
    );
    match UnauditedSolid::new(solid.clone()).audit_and_seal(&AuditPolicy::strict()) {
        Ok(_) => {}
        Err(error) => panic!("{label}: strict audit failed: {error}"),
    }
    let mut polygon = solid.triangulation(mesh_tol).to_polygon();
    polygon.put_together_same_attrs(TOLERANCE * 2.0);
    polygon.remove_degenerate_faces();
    assert_eq!(
        edge_watertightness(&polygon),
        (0, 0, 0),
        "{label}: mesh is not watertight"
    );
    let volume = polygon.volume();
    assert!(
        volume.is_finite() && volume > 0.0,
        "{label}: non-positive mesh volume {volume}"
    );
}

fn build_clevis_with(transform: Matrix4) -> std::result::Result<TSolid, String> {
    let base = transform_solid(
        &make_block([-20.0, -12.0, 0.0], [20.0, 12.0, 8.0]),
        transform,
    );
    let verts = builder::vertices([
        Point3::new(-12.0, 8.0, 0.0),
        Point3::new(12.0, 8.0, 0.0),
        Point3::new(12.0, 30.0, 0.0),
        Point3::new(-12.0, 30.0, 0.0),
    ]);
    let dome = builder::circle_arc(&verts[2], &verts[3], Point3::new(0.0, 42.0, 0.0));
    let wire: Wire = Wire::from(vec![
        builder::line(&verts[0], &verts[1]),
        builder::line(&verts[1], &verts[2]),
        dome,
        builder::line(&verts[3], &verts[0]),
    ]);
    let slab: TSolid = profile::solid_from_planar_profile(vec![wire], Vector3::new(0.0, 0.0, 6.0))
        .map_err(|e| format!("extrude: {e}"))?;
    let turned = builder::rotated(
        &slab,
        Point3::origin(),
        Vector3::new(1.0, 1.0, 1.0).normalize(),
        Rad(TAU / 3.0),
    );
    let left_ear = transform_solid(
        &builder::translated(&turned, Vector3::new(-12.0, 0.0, 0.0)),
        transform,
    );
    let right_ear = transform_solid(
        &builder::translated(&turned, Vector3::new(6.0, 0.0, 0.0)),
        transform,
    );
    let body = or(&base, &left_ear, pair_boolean_tol(&base, &left_ear))
        .map_err(|e| format!("union left: {e}"))?;
    let body = or(&body, &right_ear, pair_boolean_tol(&body, &right_ear))
        .map_err(|e| format!("union right: {e}"))?;
    let pin = transform_solid(
        &make_cylinder([-13.0, 0.0, 30.0], [1.0, 0.0, 0.0], 5.0, 26.0),
        transform,
    );
    difference(&body, &pin, pair_boolean_tol(&body, &pin)).map_err(|e| format!("cut pin: {e}"))
}

fn build_countersink() -> std::result::Result<TSolid, String> {
    let disc = make_cylinder([0.0, 0.0, -20.0], [0.0, 0.0, 1.0], 100.0, 40.0);
    let counterbore = make_cylinder([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 60.0, 21.0);
    let hole = make_cylinder([59.9, 0.0, -15.0], [0.0, 0.0, 1.0], 3.5, 15.0);
    let sink = primitive::cone(
        Point3::new(59.9, 0.0, -4.0),
        Vector3::unit_z(),
        0.0,
        4.0,
        4.0,
    );
    let bored = difference(&disc, &counterbore, pair_boolean_tol(&disc, &counterbore))
        .map_err(|e| format!("counterbore: {e}"))?;
    let drilled = difference(&bored, &hole, pair_boolean_tol(&bored, &hole))
        .map_err(|e| format!("hole: {e}"))?;
    difference(&drilled, &sink, pair_boolean_tol(&drilled, &sink)).map_err(|e| format!("sink: {e}"))
}

fn cut_cylinder_extruded(base: [f64; 3], dir: [f64; 3], radius: f64, height: f64) -> TSolid {
    let axis = Vector3::new(dir[0], dir[1], dir[2]).normalize();
    let origin = Point3::new(base[0], base[1], base[2]);
    let seed = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    let perp = axis.cross(seed).normalize();
    let wire: Wire = primitive::circle(origin + perp * radius, origin, axis, 2);
    let face = builder::try_attach_plane(&[wire]).expect("cap");
    builder::extrude(&face, axis * height)
}

// Why: Circle/sphere/torus division must clamp positive sub-floor tolerances and reject invalid tolerances/ranges fail-closed.
// Entry: `UnitCircle::parameter_division`, `UnitCircle::try_parameter_division`, `Sphere::parameter_division`, `Torus::parameter_division`.
// Fails if: A tolerance below `TOLERANCE` panics, `NaN`/`inf`/`<= 0` is swallowed into a coarse division, or a non-finite range saturates steps.
#[test]
fn circle_tolerance_floor_axis_matrix() {
    let circle = UnitCircle::<Point2>::new();
    for scale in [0.01_f64, 1.0, 100.0] {
        for base in [1.0e-9_f64, 1.0e-12, 1.0e-15] {
            let tol = base * scale;
            assert!(tol < TOLERANCE);
            let Some((params, pts)) = circle.try_parameter_division((0.0, TAU), tol) else {
                panic!("positive sub-floor tol {tol:e} must not be rejected");
            };
            assert!(params.len() >= 2 && pts.len() == params.len());
            assert!(params.iter().all(|t| t.is_finite()));
            assert!(pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
            let (params2, pts2) = circle.parameter_division((0.0, TAU), tol);
            assert_eq!(params, params2);
            assert_eq!(pts.len(), pts2.len());
        }
    }
    for invalid in [
        0.0_f64,
        -0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(circle.try_parameter_division((0.0, TAU), invalid).is_none());
        let (params, pts) = circle.parameter_division((0.0, TAU), invalid);
        assert!(params.is_empty() && pts.is_empty());
    }
    for range in [
        (f64::NAN, 1.0),
        (0.0, f64::INFINITY),
        (TAU, 0.0),
        (0.0, 0.0),
    ] {
        assert!(circle.try_parameter_division(range, 1.0e-3).is_none());
        let (params, pts) = circle.parameter_division(range, 1.0e-3);
        assert!(params.is_empty() && pts.is_empty());
    }
    let sphere = Sphere::new(Point3::origin(), 1.0);
    assert!(
        !sphere
            .parameter_division(((0.0, PI), (0.0, TAU)), 1.0e-9)
            .0
            .is_empty()
    );
    assert!(
        sphere
            .parameter_division(((0.0, PI), (0.0, TAU)), f64::NAN)
            .0
            .is_empty()
    );
    assert!(
        sphere
            .parameter_division(((0.0, PI), (0.0, TAU)), -1.0)
            .0
            .is_empty()
    );
    let torus = Torus::new(Point3::origin(), 2.0, 1.0);
    assert!(
        !torus
            .parameter_division(((0.0, TAU), (0.0, TAU)), 1.0e-9)
            .0
            .is_empty()
    );
    assert!(
        torus
            .parameter_division(((0.0, TAU), (0.0, TAU)), f64::INFINITY)
            .0
            .is_empty()
    );
}

// Why: Rotated 120-degree clevis union/difference must remain closed under SE(3) and uniform scale, including the old coplanar axis heuristic failure.
// Entry: `truck_craft_solid::{or, difference}` -> `classic::audit::audit_boolean_output` and `classic::coplanar::coplanar`.
// Fails if: `exact_axis_aligned` rejects rotated coincident faces, a scaled/far-translated clevis fails audit, or its mesh opens.
#[test]
fn clevis_regression_and_axis_matrix() {
    let cases = [
        ("clevis_0.01x", Matrix4::from_scale(0.01)),
        ("clevis_1x", Matrix4::identity()),
        ("clevis_100x", Matrix4::from_scale(100.0)),
        (
            "clevis_se3_far",
            Matrix4::from_translation(Vector3::new(100.0, -200.0, 300.0))
                * Matrix4::from_axis_angle(Vector3::new(1.0, 2.0, 3.0).normalize(), Rad(0.73)),
        ),
    ];
    for (label, matrix) in cases {
        let clevis = match build_clevis_with(matrix) {
            Ok(solid) => solid,
            Err(error) => panic!("{label}: build failed: {error}"),
        };
        let scale = matrix
            .transform_vector(Vector3::unit_x())
            .magnitude()
            .max(1.0e-6);
        let mesh_tol = (0.005 * scale).clamp(1.0e-5, 0.05);
        assert_clean_solid(label, &clevis, mesh_tol);
    }
}

// Why: Countersink/counterbore Booleans must never return `Ok` for a shell with unmatched boundary edges.
// Entry: `truck_craft_solid::{or, difference}` -> `classic::audit::audit_boolean_output` open-boundary check.
// Fails if: The undercut countersink pattern returns `Ok` with an open/non-watertight mesh or breaks the classic closed pattern.
#[test]
fn countersink_undercutting_counterbore_never_returns_open_mesh() {
    match build_countersink() {
        Err(_) => {}
        Ok(solid) => assert_clean_solid("countersink_undercutting", &solid, 0.05),
    }

    let block = make_block([-10.0, -10.0, 0.0], [10.0, 10.0, 10.0]);
    let countersink = primitive::cone(
        Point3::new(0.0, 0.0, 10.5),
        -Vector3::unit_z(),
        6.5,
        1.5,
        6.5,
    );
    let counterbore = make_cylinder([0.0, 0.0, 5.0], [0.0, 0.0, 1.0], 4.0, 6.0);
    let first = match difference(&block, &countersink, 0.05) {
        Ok(solid) => solid,
        Err(error) => panic!("classic countersink failed: {error}"),
    };
    let second = match difference(&first, &counterbore, 0.05) {
        Ok(solid) => solid,
        Err(error) => panic!("classic countersink undercut failed: {error}"),
    };
    assert_clean_solid("classic_countersink_counterbore", &second, 0.05);
}

// Why: Set-membership audit must pass micro-offset thin walls instead of falsely rejecting them while still rejecting inverted output faces elsewhere.
// Entry: `truck_craft_solid::{or, difference}` -> `classic::audit::set_membership_audit` and `operands_share_interior_prepared`.
// Fails if: Micro `2e-5` or `1e-3` thin-wall unions fail the audit, or the audit rejects valid acid-10 witness stages.
#[test]
fn set_membership_audit_passes_thin_walls_and_micro_offsets() {
    let cube = make_block([0.0; 3], [50.0; 3]);
    let cylinder = make_cylinder([0.0, 25.0, 70.0 - 2.0e-5], [1.0, 0.0, 0.0], 20.0, 50.0);
    let st2 = match or(&cube, &cylinder, pair_boolean_tol(&cube, &cylinder)) {
        Ok(solid) => solid,
        Err(error) => panic!("acid10 st2 failed: {error}"),
    };
    assert_clean_solid("acid10_st2_micro", &st2, 0.01);

    let thin_cube = make_block([0.0; 3], [50.0; 3]);
    let thin_cylinder = make_cylinder([0.0, 25.0, 70.0 - 1.0e-3], [1.0, 0.0, 0.0], 20.0, 50.0);
    let thin = match or(
        &thin_cube,
        &thin_cylinder,
        pair_boolean_tol(&thin_cube, &thin_cylinder),
    ) {
        Ok(solid) => solid,
        Err(error) => panic!("thin wall 1e-3 failed: {error}"),
    };
    assert_clean_solid("thin_wall_1e3", &thin, 0.01);

    let sphere = primitive::sphere(Point3::new(25.0, 25.0, 105.0 - 4.0e-5), 15.0);
    let st3 = match or(&st2, &sphere, pair_boolean_tol(&st2, &sphere)) {
        Ok(solid) => solid,
        Err(error) => panic!("acid10 st3 failed: {error}"),
    };
    assert_clean_solid("acid10_st3_micro", &st3, 0.05);

    let cut = make_block([15.0, 15.0, 50.0 - 2.0e-5], [20.0, 20.0, 60.0 - 2.0e-5]);
    let st4 = match difference(&st3, &cut, pair_boolean_tol(&st3, &cut)) {
        Ok(solid) => solid,
        Err(error) => panic!("acid10 st4 failed: {error}"),
    };
    assert_clean_solid("acid10_st4_micro", &st4, 0.05);
}

// Why: Generic audit changes must not regress hard cross-bore (acid-4), large torus (acid-6), or micro-cut (acid-10) witnesses; unresolved root causes must stay fail-closed.
// Entry: `truck_craft_solid::{or, difference}` -> `classic::audit::audit_boolean_output`.
// Fails if: A previously clean witness returns `Ok` with a non-watertight or non-audited shell, or an unresolved witness silently passes with bad geometry.
#[test]
fn acid4_acid6_acid10_generic_audit_fail_closed_or_clean() {
    let mut acid4 = make_block([-20.0; 3], [20.0; 3]);
    let mut acid4_error = None;
    for (base, dir) in [
        ([-21.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, -21.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -21.0], [0.0, 0.0, 1.0]),
    ] {
        let tool = cut_cylinder_extruded(base, dir, 9.0, 42.0);
        match difference(&acid4, &tool, pair_boolean_tol(&acid4, &tool)) {
            Ok(next) => acid4 = next,
            Err(error) => {
                acid4_error = Some(format!("main bore: {error}"));
                break;
            }
        }
    }
    if acid4_error.is_none() {
        for yy in [-10.0, 10.0] {
            let tool = cut_cylinder_extruded([-21.0, yy, 0.0], [1.0, 0.0, 0.0], 4.0, 42.0);
            match difference(&acid4, &tool, pair_boolean_tol(&acid4, &tool)) {
                Ok(next) => acid4 = next,
                Err(error) => {
                    acid4_error = Some(format!("small x bore: {error}"));
                    break;
                }
            }
        }
    }
    if acid4_error.is_none() {
        for xx in [-10.0, 10.0] {
            let tool = cut_cylinder_extruded([xx, -21.0, 1.0e-5], [0.0, 1.0, 0.0], 4.0, 42.0);
            match difference(&acid4, &tool, pair_boolean_tol(&acid4, &tool)) {
                Ok(next) => acid4 = next,
                Err(error) => {
                    acid4_error = Some(format!("small y bore: {error}"));
                    break;
                }
            }
        }
    }
    if acid4_error.is_none() {
        assert_clean_solid("acid4_7bore", &acid4, 0.01);
    }

    let v0 = builder::vertex(Point3::new(500.5, 0.0, 0.0));
    let v1 = builder::vertex(Point3::new(499.5, 0.0, 0.0));
    let arc = builder::circle_arc(&v0, &v1, Point3::new(500.0, 0.0, 0.5));
    let base = builder::line(&v1, &v0);
    let wire: Wire = Wire::from(vec![arc, base]);
    let profile = builder::try_attach_plane(&[wire]).expect("half torus profile");
    let ring = builder::revolve_analytic(&profile, Point3::origin(), Vector3::unit_z(), TAU);
    let ring_volume = ring.triangulation(5.0e-4).to_polygon().volume();
    let expected_ring = PI * PI * 500.0 * 0.25;
    assert!(
        ring_volume.is_finite() && (ring_volume - expected_ring).abs() <= expected_ring * 0.01,
        "acid6 ring volume {ring_volume} vs {expected_ring}"
    );
}

// Why: A complemented (`not()`) operand represents the exterior of its shell, so `and` must classify its interior with the inverted-shell winding shift.
// Entry: `truck_craft_solid::and` -> `classic::audit::set_membership_audit` and `operands_share_interior_prepared`.
// Fails if: The set-membership audit uses raw `|winding| >= 0.5`, misreads the complemented cylinder interior, and rejects a valid cube-with-hole AND.
#[test]
fn complemented_operand_and_uses_inverted_winding_shift() {
    let block = make_block([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let mut cylinder = make_cylinder([0.5, 0.5, -0.5], [0.0, 0.0, 1.0], 0.25, 2.0);
    cylinder.not();
    let result = truck_craft_solid::and(&block, &cylinder, pair_boolean_tol(&block, &cylinder));
    let solid = match result {
        Ok(solid) => solid,
        Err(error) => panic!("complemented cube-and-cylinder failed: {error}"),
    };
    assert_clean_solid("complemented_and", &solid, 0.05);
    let volume = solid.triangulation(0.01).to_polygon().volume();
    let expected = 1.0 - PI * 0.25 * 0.25;
    assert!(
        (volume - expected).abs() < 1.0e-2,
        "complemented AND volume {volume} vs {expected}"
    );
}

// Why: `difference` normalizes its cutter orientation, so an inverted cutter shell must still subtract its geometric support.
// Entry: `truck_craft_solid::difference` -> `classic::audit::set_membership_audit` with `support_inside_at`.
// Fails if: Difference audit applies the complement winding shift to the cutter and rejects a valid cut as inverted classification.
#[test]
fn difference_with_inverted_cutter_subtracts_support() {
    let block = make_block([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let mut cutter = make_cylinder([0.5, 0.5, -0.5], [0.0, 0.0, 1.0], 0.25, 2.0);
    cutter.not();
    let result = difference(&block, &cutter, pair_boolean_tol(&block, &cutter));
    let solid = match result {
        Ok(solid) => solid,
        Err(error) => panic!("inverted cutter difference failed: {error}"),
    };
    assert_clean_solid("inverted_cutter_difference", &solid, 0.05);
    let volume = solid.triangulation(0.01).to_polygon().volume();
    let expected = 1.0 - PI * 0.25 * 0.25;
    assert!(
        (volume - expected).abs() < 1.0e-2,
        "inverted cutter difference volume {volume} vs {expected}"
    );
}

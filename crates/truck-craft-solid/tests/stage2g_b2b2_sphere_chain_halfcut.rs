//! Stage 2G-B2b2: sphere-sphere-plane triple-intersection halfcut on analytic
//! 1-face spheres.
//!
//! WHAT: Guards Boolean cuts (`difference`, `and`, `clip_half_space_z`) of
//! multi-sphere analytic unions (`or` of 1-face `primitive::sphere` solids) by
//! equatorial, offset, and oblique planes across geometry/parameter, SE(3), and
//! `0.01x/1x/100x` multiscale axes.
//!
//! WHY: Cutting a union of analytic 1-face spheres by a plane crossing existing
//! sphere-sphere intersection circles creates sphere-sphere-plane
//! triple-intersection vertices on periodic complement faces, which previously
//! failed with `EmptyOutputShell` (`difference`/`and`) or `NotClosedShell`
//! (`clip_half_space_z`).
//!
//! ROOT CAUSE: (1) `divide_closed_face` in `classic/divide_face.rs` assumed
//! every winding loop on a closed/complement periodic face pairs with an
//! identical-geometry inverse loop via `same_loop_geometry` and rejected any
//! untouched contractible hole alongside winding loops; splitting a hole loop
//! at triple-intersection vertices produces two geometrically distinct winding
//! loops (north and south notched caps) that failed `same_loop_geometry`.
//! (2) `face_interior_point` treated winding cap boundaries as closed 2D
//! polygons, risking probes in the opposite hemisphere. (3) `solid_bounds` in
//! `transversal/integrate/mod.rs` only included analytic sphere/torus extents
//! for boundary-free faces, so trimmed complement spheres whose vertices lie
//! only on internal intersection circles produced undersized clip cuboids in
//! `clip_half_space_z`.
//!
//! INVARIANT: Every valid halfcut across the 3-axis matrix returns a strict
//! sealed solid (`AuditPolicy::strict()`, including `EdgeSurfaceDeviation`),
//! `0/0/0` manifold watertight mesh, `SI == 0`, analytic equator volume within
//! `1e-4` relative error (and complementary offset/oblique halves summing to
//! exact union volume), and positive STEP round-trip volume.
//!
//! GENERALIZATION: GENERAL (applies to arbitrary unions of periodic 1-face
//! spheres with 1 or more holes cut by arbitrary equatorial, offset, or oblique
//! planes under SE(3) rigid placement and uniform positive scale, with no
//! hardcoded plane, radius, axis, or sphere count).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{AuditPolicy, UnauditedSolid, and, clip_half_space_z, difference, or};
use truck_craft_topology::Solid as TopologySolid;

type TSolid = truck_craft_modeling::Solid;

fn sphere_volume(r: f64) -> f64 {
    (4.0 / 3.0) * PI * r * r * r
}

fn lens_volume(r1: f64, r2: f64, d: f64) -> f64 {
    if d >= r1 + r2 {
        return 0.0;
    }
    let delta = r1 + r2 - d;
    let h1 = delta * (d + r2 - r1) / (2.0 * d);
    let h2 = delta * (d + r1 - r2) / (2.0 * d);
    (PI / 3.0) * (h1 * h1 * (3.0 * r1 - h1) + h2 * h2 * (3.0 * r2 - h2))
}

fn ab_exact_volume(scale: f64) -> f64 {
    let r1 = 5.0 * scale;
    let r2 = 4.0 * scale;
    let d12 = 7.0 * scale;
    sphere_volume(r1) + sphere_volume(r2) - lens_volume(r1, r2, d12)
}

fn chain_exact_volume(scale: f64) -> f64 {
    let r1 = 5.0 * scale;
    let r2 = 4.0 * scale;
    let r3 = 3.0 * scale;
    let d12 = 7.0 * scale;
    let d23 = 5.0 * scale;
    // Sphere a=[0,0,0] R=5 and c=[10,4,0] R=3 are separated (d13 = sqrt(116) > 8).
    sphere_volume(r1) + sphere_volume(r2) + sphere_volume(r3)
        - lens_volume(r1, r2, d12)
        - lens_volume(r2, r3, d23)
}

fn transform_solid(solid: &TSolid, matrix: Matrix4) -> TSolid {
    solid.mapped(
        |p| matrix.transform_point(*p),
        |c| c.transformed(matrix),
        |s| s.transformed(matrix),
    )
}

fn step_text(solid: &TSolid) -> String {
    let compressed = solid.compress();
    CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-b2b2".to_owned(),
            ..Default::default()
        },
    )
    .to_string()
}

fn load_step_solid(text: &str) -> Option<TSolid> {
    let table = Table::from_step(text).ok()?;
    let holder = table.manifold_solid_brep.values().next()?;
    let compressed = table.to_compressed_solid(holder).ok()?;
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> =
        TopologySolid::extract(compressed).ok()?;
    extracted.try_mapped(
        |point| Some(*point),
        |curve: &Curve3D| Curve::try_from(curve).ok(),
        |surface: &StepSurface| Surface::try_from(surface).ok(),
    )
}

fn canonical_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

fn merged_polygon(solid: &TSolid, tolerance: f64) -> PolygonMesh {
    let mut polygon = solid.triangulation(tolerance).to_polygon();
    polygon.put_together_same_attrs((TOLERANCE * 2.0).min(tolerance * 0.1));
    polygon.remove_degenerate_faces();
    polygon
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
    let (mut open, mut non_manifold, mut inverted) = (0, 0, 0);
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

fn segment_intersects_triangle(a: Point3, b: Point3, tri: [Point3; 3], eps: f64) -> bool {
    let dir = b - a;
    let e1 = tri[1] - tri[0];
    let e2 = tri[2] - tri[0];
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() <= eps {
        return false;
    }
    let inv_det = 1.0 / det;
    let tvec = a - tri[0];
    let u = tvec.dot(p) * inv_det;
    if u <= eps || u >= 1.0 - eps {
        return false;
    }
    let q = tvec.cross(e1);
    let v = dir.dot(q) * inv_det;
    if v <= eps || u + v >= 1.0 - eps {
        return false;
    }
    let t = e2.dot(q) * inv_det;
    t > eps && t < 1.0 - eps
}

fn triangles_strictly_intersect(t0: [Point3; 3], t1: [Point3; 3], eps: f64) -> bool {
    [
        (t0[0], t0[1], t1),
        (t0[1], t0[2], t1),
        (t0[2], t0[0], t1),
        (t1[0], t1[1], t0),
        (t1[1], t1[2], t0),
        (t1[2], t1[0], t0),
    ]
    .into_iter()
    .any(|(a, b, tri)| segment_intersects_triangle(a, b, tri, eps))
}

fn self_intersection_count(mesh: &PolygonMesh, tolerance: f64) -> usize {
    let mut node_ids: BTreeMap<(u64, u64, u64), usize> = BTreeMap::new();
    let mut triangles = Vec::<([usize; 3], [Point3; 3], Point3, Point3)>::new();
    for triangle in mesh.faces().triangle_iter() {
        let points = triangle.map(|vertex| mesh.positions()[vertex.pos]);
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = (
                canonical_bits(point.x),
                canonical_bits(point.y),
                canonical_bits(point.z),
            );
            let next = node_ids.len();
            *node_ids.entry(key).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        let normal = (points[1] - points[0]).cross(points[2] - points[0]);
        if normal.magnitude() <= f64::EPSILON * tolerance {
            continue;
        }
        let min = Point3::new(
            points[0].x.min(points[1].x).min(points[2].x),
            points[0].y.min(points[1].y).min(points[2].y),
            points[0].z.min(points[1].z).min(points[2].z),
        );
        let max = Point3::new(
            points[0].x.max(points[1].x).max(points[2].x),
            points[0].y.max(points[1].y).max(points[2].y),
            points[0].z.max(points[1].z).max(points[2].z),
        );
        triangles.push((ids, points, min, max));
    }
    let eps = 1.0e-7;
    let mut count = 0usize;
    for i in 0..triangles.len() {
        let (ids0, pts0, min0, max0) = triangles[i];
        for &(ids1, pts1, min1, max1) in &triangles[i + 1..] {
            if max0.x < min1.x
                || max1.x < min0.x
                || max0.y < min1.y
                || max1.y < min0.y
                || max0.z < min1.z
                || max1.z < min0.z
            {
                continue;
            }
            if ids0.iter().any(|id| ids1.contains(id)) {
                continue;
            }
            if triangles_strictly_intersect(pts0, pts1, eps) {
                count += 1;
            }
        }
    }
    count
}

fn verify_sealed_solid(
    label: &str,
    solid: TSolid,
    scale: f64,
    expected_volume: Option<f64>,
) -> f64 {
    let sealed = UnauditedSolid::new(solid)
        .audit_and_seal(&AuditPolicy::strict())
        .unwrap_or_else(|err| panic!("{label}: strict audit_and_seal failed: {err}"));

    let mesh_tol = (5.0e-3 * scale).max(5.0e-5);
    let poly = merged_polygon(&sealed, mesh_tol);
    let (open, non_manifold, inverted) = edge_watertightness(&poly);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "{label}: expected 0/0/0 manifold mesh, got {open}/{non_manifold}/{inverted}"
    );
    let si = self_intersection_count(&poly, mesh_tol);
    assert_eq!(si, 0, "{label}: expected SI == 0, got {si}");

    // Fine triangulation for volume accuracy check (< 1e-4 relative on spheres).
    let fine_tol = (5.0e-5 * scale).max(1.0e-6);
    let vol = sealed.triangulation(fine_tol).to_polygon().volume();
    assert!(
        vol.is_finite() && vol > 0.0,
        "{label}: non-positive B-Rep volume {vol:e}"
    );
    if let Some(expected) = expected_volume {
        let rel = (vol - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
        assert!(
            rel < 1.0e-4,
            "{label}: volume {vol:.8e} vs expected {expected:.8e} (rel={rel:.4e})"
        );
    }

    // STEP round-trip must succeed with positive volume matching B-Rep.
    let step = step_text(&sealed);
    let reloaded =
        load_step_solid(&step).unwrap_or_else(|| panic!("{label}: STEP round-trip load failed"));
    let step_vol = reloaded.triangulation(mesh_tol).to_polygon().volume();
    assert!(
        step_vol.is_finite() && step_vol > 0.0,
        "{label}: STEP round-trip volume must be positive, got {step_vol:e}"
    );
    let step_rel = (step_vol - vol).abs() / vol.abs().max(f64::MIN_POSITIVE);
    assert!(
        step_rel < 5.0e-3,
        "{label}: STEP round-trip volume {step_vol:.6e} diverged from B-Rep {vol:.6e} (rel={step_rel:.3e})"
    );
    vol
}

fn make_sphere_chains(scale: f64, tol: f64) -> (TSolid, TSolid) {
    let a: TSolid = primitive::sphere(Point3::new(0.0, 0.0, 0.0) * scale, 5.0 * scale);
    let b: TSolid = primitive::sphere(Point3::new(7.0, 0.0, 0.0) * scale, 4.0 * scale);
    let c: TSolid = primitive::sphere(Point3::new(10.0, 4.0, 0.0) * scale, 3.0 * scale);
    let ab = or(&a, &b, tol).expect("or(a, b)");
    let chain = or(&ab, &c, tol).expect("or(ab, c)");
    (ab, chain)
}

fn plane_frame(origin: Point3, normal: Vector3) -> Matrix4 {
    let n = normal.normalize();
    let helper = if n.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u = n.cross(helper).normalize();
    let v = n.cross(u).normalize();
    Matrix4::from_cols(
        u.extend(0.0),
        v.extend(0.0),
        n.extend(0.0),
        origin.to_homogeneous(),
    )
}

#[test]
fn sphere_chain_halfcut_generalized_3axis() {
    // 1. Geometry / parameter axis (scale = 1.0)
    let tol = 1.0e-4;
    let (ab, chain) = make_sphere_chains(1.0, tol);
    let v_ab = ab_exact_volume(1.0);
    let v_chain = chain_exact_volume(1.0);

    let half_box = |z_min: f64, z_max: f64| -> TSolid {
        primitive::cuboid(BoundingBox::from_iter([
            Point3::new(-25.0, -25.0, z_min),
            Point3::new(35.0, 25.0, z_max),
        ]))
    };

    // 1a. Equator cuts (z = 0): difference, and, clip_half_space_z (both sides)
    let below_z0 = half_box(-25.0, 0.0);
    let above_z0 = half_box(0.0, 25.0);

    for (name, solid, expected_half) in [("ab", &ab, 0.5 * v_ab), ("chain", &chain, 0.5 * v_chain)]
    {
        let diff_res = difference(solid, &below_z0, tol)
            .unwrap_or_else(|e| panic!("{name} difference below_z0 failed: {e}"));
        verify_sealed_solid(
            &format!("{name}_diff_z0"),
            diff_res,
            1.0,
            Some(expected_half),
        );

        let and_res = and(solid, &above_z0, tol)
            .unwrap_or_else(|e| panic!("{name} and above_z0 failed: {e}"));
        verify_sealed_solid(&format!("{name}_and_z0"), and_res, 1.0, Some(expected_half));

        let clip_neg = clip_half_space_z(solid, Matrix4::identity(), false, tol)
            .unwrap_or_else(|e| panic!("{name} clip_half_space_z(false) failed: {e}"));
        verify_sealed_solid(
            &format!("{name}_clip_z0_neg"),
            clip_neg,
            1.0,
            Some(expected_half),
        );

        let clip_pos = clip_half_space_z(solid, Matrix4::identity(), true, tol)
            .unwrap_or_else(|e| panic!("{name} clip_half_space_z(true) failed: {e}"));
        verify_sealed_solid(
            &format!("{name}_clip_z0_pos"),
            clip_pos,
            1.0,
            Some(expected_half),
        );
    }

    // 1b. Offset cuts (z = +1.0, z = -1.5, and z = +2.6 where an untouched hole
    // coexists with a split-hole winding loop on sphere b).
    for z_cut in [1.0_f64, -1.5_f64, 2.6_f64] {
        let below = half_box(-25.0, z_cut);
        let above = half_box(z_cut, 25.0);
        let world_to_clip = Matrix4::from_translation(Vector3::new(0.0, 0.0, -z_cut));
        for (name, solid, total_vol) in [("ab", &ab, v_ab), ("chain", &chain, v_chain)] {
            let upper = difference(solid, &below, tol)
                .unwrap_or_else(|e| panic!("{name} diff z={z_cut} failed: {e}"));
            let v_upper = verify_sealed_solid(&format!("{name}_diff_z{z_cut}"), upper, 1.0, None);
            let lower = and(solid, &below, tol)
                .unwrap_or_else(|e| panic!("{name} and z={z_cut} failed: {e}"));
            let v_lower =
                verify_sealed_solid(&format!("{name}_and_below_z{z_cut}"), lower, 1.0, None);
            let sum_rel = ((v_upper + v_lower) - total_vol).abs() / total_vol;
            assert!(
                sum_rel < 1.0e-4,
                "{name} z={z_cut}: upper({v_upper:.6}) + lower({v_lower:.6}) vs total({total_vol:.6}), rel={sum_rel:.4e}"
            );

            let clip_up = clip_half_space_z(solid, world_to_clip, true, tol)
                .unwrap_or_else(|e| panic!("{name} clip(true) z={z_cut} failed: {e}"));
            let v_clip_up = verify_sealed_solid(
                &format!("{name}_clip_pos_z{z_cut}"),
                clip_up,
                1.0,
                Some(v_upper),
            );
            let _ = v_clip_up;
            let _ = &above;
        }
    }

    // 1c. Oblique plane normal = (1, 1, 2) passing through (3.5, 0.0, 0.0)
    // so it crosses the sphere-sphere circles obliquely.
    let oblique_frame = plane_frame(Point3::new(3.5, 0.0, 0.0), Vector3::new(1.0, 1.0, 2.0));
    let oblique_world_to_clip = oblique_frame.invert().expect("invertible oblique frame");
    let oblique_below = transform_solid(&below_z0, oblique_frame);
    let oblique_above = transform_solid(&above_z0, oblique_frame);
    for (name, solid, total_vol) in [("ab", &ab, v_ab), ("chain", &chain, v_chain)] {
        let up = difference(solid, &oblique_below, tol)
            .unwrap_or_else(|e| panic!("{name} oblique diff failed: {e}"));
        let v_up = verify_sealed_solid(&format!("{name}_oblique_diff"), up, 1.0, None);
        let down = and(solid, &oblique_below, tol)
            .unwrap_or_else(|e| panic!("{name} oblique and failed: {e}"));
        let v_down = verify_sealed_solid(&format!("{name}_oblique_and"), down, 1.0, None);
        let sum_rel = ((v_up + v_down) - total_vol).abs() / total_vol;
        assert!(
            sum_rel < 1.0e-4,
            "{name} oblique: up({v_up:.6}) + down({v_down:.6}) vs total({total_vol:.6}), rel={sum_rel:.4e}"
        );
        let clip_res = clip_half_space_z(solid, oblique_world_to_clip, true, tol)
            .unwrap_or_else(|e| panic!("{name} oblique clip failed: {e}"));
        verify_sealed_solid(&format!("{name}_oblique_clip"), clip_res, 1.0, Some(v_up));
        let _ = &oblique_above;
    }

    // 2. SE(3) axis: off-axis (1, 2, 3) rotation + translation (25, -40, 15)
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    let se3 = Matrix4::from_translation(Vector3::new(25.0, -40.0, 15.0))
        * Matrix4::from_axis_angle(axis, Rad(0.85));
    let se3_inv = se3.invert().expect("invertible SE(3)");
    let ab_se3 = transform_solid(&ab, se3);
    let chain_se3 = transform_solid(&chain, se3);
    let below_se3 = transform_solid(&below_z0, se3);
    for (name, solid, expected_half) in [
        ("ab_se3", &ab_se3, 0.5 * v_ab),
        ("chain_se3", &chain_se3, 0.5 * v_chain),
    ] {
        let diff_res = difference(solid, &below_se3, tol)
            .unwrap_or_else(|e| panic!("{name} diff failed: {e}"));
        verify_sealed_solid(&format!("{name}_diff"), diff_res, 1.0, Some(expected_half));

        let clip_res = clip_half_space_z(solid, se3_inv, false, tol)
            .unwrap_or_else(|e| panic!("{name} clip failed: {e}"));
        verify_sealed_solid(&format!("{name}_clip"), clip_res, 1.0, Some(expected_half));
    }

    // 3. Multiscale axis: 0.01x, 1x, 100x
    for scale in [0.01_f64, 1.0_f64, 100.0_f64] {
        let s_tol = (1.0e-4 * scale).max(1.0e-6);
        let (s_ab, s_chain) = make_sphere_chains(scale, s_tol);
        let s_below: TSolid = primitive::cuboid(BoundingBox::from_iter([
            Point3::new(-25.0, -25.0, -25.0) * scale,
            Point3::new(35.0, 25.0, 0.0) * scale,
        ]));
        for (name, solid, expected_half) in [
            ("ab", &s_ab, 0.5 * ab_exact_volume(scale)),
            ("chain", &s_chain, 0.5 * chain_exact_volume(scale)),
        ] {
            let diff_res = difference(solid, &s_below, s_tol)
                .unwrap_or_else(|e| panic!("{name} scale={scale} diff failed: {e}"));
            verify_sealed_solid(
                &format!("{name}_scale{scale}_diff"),
                diff_res,
                scale,
                Some(expected_half),
            );

            let clip_res = clip_half_space_z(solid, Matrix4::identity(), false, s_tol)
                .unwrap_or_else(|e| panic!("{name} scale={scale} clip failed: {e}"));
            verify_sealed_solid(
                &format!("{name}_scale{scale}_clip"),
                clip_res,
                scale,
                Some(expected_half),
            );
        }
    }
}

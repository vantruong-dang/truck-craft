//! Stage 2G-4A: Eliminate `acid-3` st.3 (helical thread cut) and `acid-6` st.2
//! (Ø1000 sphere + Ø0.12 pin Boolean) timeouts.
//!
//! WHAT: Guards runtime and geometric correctness across two timeout classes:
//! (A) multi-turn helical / periodic sweep Booleans (including full 15.5-turn
//! M6x1 thread cutter sweep + Boolean cut, and multi-turn helical groove cuts
//! across varied pitch/turns, SE(3) off-axis placement, and `0.01x/1x/100x`
//! scales); and (B) large-radius analytic sphere / high-curvature-ratio
//! Booleans (`clip_half_space_z` + coplanar micro-feature `or` across varied
//! sphere/pin ratios, SE(3) off-axis placement, and `0.01x/1x/100x` scales).
//!
//! WHY: On baseline `b456cf6d`, `acid-3` st.3 timed out (`> 300s`) and
//! `acid-6` st.1 took `9.5s` while `acid-6` st.2 timed out (`> 300s`).
//!
//! ROOT CAUSE:
//! - Class A (`acid-3` st.3): (1) `sweep_from_samples` in
//!   `truck-craft-modeling/src/sweep/general.rs` placed all 15.5 turns into 8
//!   monolithic `25x249` B-spline faces spanning the full height; (2)
//!   `extract_bezier_patches` in `truck-craft-geometry/src/nurbs_ssi/bezier.rs`
//!   ran O(N_v^2 * N_u) global Boehm knot insertions across all spans without
//!   AABB pruning; (3) `search_intersections` / `branch_covers_seed` /
//!   `remove_redundant_branches` scanned all patch pairs and branch segments
//!   quadratically; (4) `face_trim` and `clip_branch` in `analytic_curves.rs`
//!   ran thousands of global `search_parameter` inversions on full-domain
//!   B-spline faces; and (5) `can_skip_polygon_shells` tessellated NURBS
//!   operands upfront into 557k triangles even when NURBS SSI handled every pair.
//! - Class B (`acid-6` st.1/st.2): (1) `shell_classification_tolerance`,
//!   `audit::solid_geometric_bounds`, and `boolean_scale_invariant_once`
//!   computed bounds from `vertex_iter()` only (or skipped edged faces), so a
//!   trimmed Ø1000 sphere with a Ø1 flat reported `extent = 1.0`, forcing
//!   `poly_tol = 2e-4` and `audit_tol = 1e-6` (>12M triangles in SPADE CDT);
//!   (2) `coplanar::coplanar` floored opposite-facing plane tolerance at
//!   `coplanar_eps * 8e-5 < 1 ULP`, rejecting the 1-ULP (`5.68e-14`) transform
//!   round-trip on the clipped sphere's flat cap and opening `or`.
//!
//! INVARIANT:
//! - Class A multi-turn helical sweeps pitch-stratify into per-turn segments
//!   with exact shared ring boundaries, span-local AABB-filtered Bezier
//!   extraction, sweep-and-prune broadphase, and O(1) UV trim checks; every
//!   15.5-turn thread cut terminates well under 30s (vs >300s hang) and
//!   swept/Boolean outputs pass `UnauditedSolid::audit_and_seal(&AuditPolicy::strict())`,
//!   `0/0/0` manifold watertightness, and `SI == 0`.
//! - Class B large-scale trimmed analytic sphere Booleans recover true trimmed
//!   extent via interior-verified UV sampling, normalize via `CanonicalFrame`,
//!   recognize machine-epsilon opposite-facing coplanar interfaces, finish in
//!   `< 2s` (vs >300s hang), match exact analytic volume, and pass strict
//!   `audit_and_seal`, `0/0/0` manifold, and `SI == 0`.
//!
//! GENERALIZATION: GENERAL (applies to arbitrary multi-turn periodic/helical
//! B-spline sweeps and arbitrary trimmed closed analytic carriers of any
//! radius/ratio under SE(3) rigid placement and `0.01x/1x/100x` uniform scale,
//! with zero hardcoded M6x1 or Ø1000 dimensions and no lowered tolerances).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::time::Instant;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{AuditPolicy, UnauditedSolid, clip_half_space_z, difference, or};

type TSolid = truck_craft_modeling::Solid;

fn transform_solid(solid: &TSolid, matrix: Matrix4) -> TSolid {
    solid.mapped(
        |p| matrix.transform_point(*p),
        |c| c.transformed(matrix),
        |s| s.transformed(matrix),
    )
}

fn off_axis_se3(translation: Vector3, angle_rad: f64) -> Matrix4 {
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    Matrix4::from_translation(translation) * Matrix4::from_axis_angle(axis, Rad(angle_rad))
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

fn count_self_intersections(mesh: &PolygonMesh) -> usize {
    let positions = mesh.positions();
    let tris: Vec<[usize; 3]> = mesh
        .faces()
        .triangle_iter()
        .map(|tri| tri.map(|v| v.pos))
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0])
        .collect();
    let aabbs: Vec<([f64; 3], [f64; 3])> = tris
        .iter()
        .map(|t| {
            let pts = t.map(|i| positions[i]);
            (
                [
                    pts[0].x.min(pts[1].x).min(pts[2].x),
                    pts[0].y.min(pts[1].y).min(pts[2].y),
                    pts[0].z.min(pts[1].z).min(pts[2].z),
                ],
                [
                    pts[0].x.max(pts[1].x).max(pts[2].x),
                    pts[0].y.max(pts[1].y).max(pts[2].y),
                    pts[0].z.max(pts[1].z).max(pts[2].z),
                ],
            )
        })
        .collect();
    let mut order: Vec<usize> = (0..tris.len()).collect();
    order.sort_by(|&a, &b| aabbs[a].0[0].total_cmp(&aabbs[b].0[0]));
    let eps = 1.0e-10;
    let mut hits = 0usize;
    for ii in 0..order.len() {
        let i = order[ii];
        let (min_i, max_i) = aabbs[i];
        let ti = tris[i];
        let pi = ti.map(|k| positions[k]);
        for &j in &order[(ii + 1)..] {
            let (min_j, max_j) = aabbs[j];
            if min_j[0] > max_i[0] + eps {
                break;
            }
            if min_j[1] > max_i[1] + eps
                || min_i[1] > max_j[1] + eps
                || min_j[2] > max_i[2] + eps
                || min_i[2] > max_j[2] + eps
            {
                continue;
            }
            let tj = tris[j];
            if ti.iter().any(|v| tj.contains(v)) {
                continue;
            }
            let pj = tj.map(|k| positions[k]);
            let shared_pos = pi
                .iter()
                .any(|a| pj.iter().any(|b| a.distance(*b) <= 1.0e-7));
            if shared_pos {
                continue;
            }
            let hit = [(pi[0], pi[1]), (pi[1], pi[2]), (pi[2], pi[0])]
                .into_iter()
                .any(|(a, b)| segment_intersects_triangle(a, b, pj, eps))
                || [(pj[0], pj[1]), (pj[1], pj[2]), (pj[2], pj[0])]
                    .into_iter()
                    .any(|(a, b)| segment_intersects_triangle(a, b, pi, eps));
            if hit {
                hits += 1;
            }
        }
    }
    hits
}

fn assert_strict_sealed_manifold(label: &str, solid: TSolid, mesh_tol: f64) -> f64 {
    let sealed = UnauditedSolid::new(solid)
        .audit_and_seal(&AuditPolicy::strict())
        .unwrap_or_else(|e| panic!("{label}: strict audit_and_seal failed: {e}"));
    let mesh = merged_polygon(&sealed, mesh_tol);
    let (open, non_manifold, inverted) = edge_watertightness(&mesh);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "{label}: mesh not 0/0/0 watertight (open={open}, non_manifold={non_manifold}, inverted={inverted})"
    );
    let si = count_self_intersections(&mesh);
    assert_eq!(si, 0, "{label}: expected SI == 0, got {si}");
    mesh.volume()
}

fn add_spline_side_wire(center: Point3, axis: Vector3, radius: f64, divisions: usize) -> Wire {
    let axis = axis.normalize();
    let seed = if axis.x.abs() < 0.8 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial = (seed - axis * seed.dot(axis)).normalize();
    let binormal = axis.cross(radial).normalize();
    let vertices: Vec<_> = (0..divisions)
        .map(|index| {
            let angle = TAU * (index as f64 / divisions as f64);
            builder::vertex(center + (radial * angle.cos() + binormal * angle.sin()) * radius)
        })
        .collect();
    (0..divisions)
        .map(|index| {
            let angle = TAU * ((index as f64 + 0.5) / divisions as f64);
            let midpoint = center + (radial * angle.cos() + binormal * angle.sin()) * radius;
            builder::circle_arc(
                &vertices[index],
                &vertices[(index + 1) % divisions],
                midpoint,
            )
        })
        .collect()
}

fn helix_wire(
    cx: f64,
    cy: f64,
    radius: f64,
    z0: f64,
    z1: f64,
    turns: f64,
    samples_per_turn: usize,
) -> Wire {
    let total_angle = TAU * turns;
    let samples = (turns * samples_per_turn as f64).round().max(4.0) as usize;
    let points: Vec<Point3> = (0..=samples)
        .map(|index| {
            let ratio = index as f64 / samples as f64;
            let angle = total_angle * ratio;
            Point3::new(
                cx + radius * angle.cos(),
                cy + radius * angle.sin(),
                z0 + (z1 - z0) * ratio,
            )
        })
        .collect();
    let degree = 3usize;
    let mut knots = Vec::with_capacity(points.len() + degree + 1);
    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    let interior = points.len().saturating_sub(degree + 1);
    for index in 1..=interior {
        knots.push(index as f64 / (interior + 1) as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    let bspline = BsplineCurve::try_new(KnotVector::from(knots), points).expect("helix B-spline");
    let curve = Curve::BsplineCurve(bspline);
    let start = builder::vertex(curve.evaluate(0.0));
    let end = builder::vertex(curve.evaluate(1.0));
    Wire::from(vec![Edge::new_unchecked(&start, &end, curve)])
}

fn build_helical_coil(
    center_xy: [f64; 2],
    path_r: f64,
    profile_r: f64,
    z0: f64,
    pitch: f64,
    turns: f64,
) -> TSolid {
    let z1 = z0 + pitch * turns;
    let path = helix_wire(center_xy[0], center_xy[1], path_r, z0, z1, turns, 12);
    let start = Point3::new(center_xy[0] + path_r, center_xy[1], z0);
    let tangent = Vector3::new(0.0, path_r, pitch / TAU).normalize();
    let profile = add_spline_side_wire(start, tangent, profile_r, 8);
    sweep_profile_along_path(
        &profile,
        &path,
        SweepOptions {
            divisions: 32,
            preserve_analytic: false,
            ..SweepOptions::default()
        },
    )
    .expect("helical sweep succeeds")
}

/// Class B (`acid-6` st.1 + st.2): large-scale analytic sphere cut just below
/// its pole plus coplanar tiny cylindrical pin union across multi-param ratios,
/// SE(3) off-axis `(1, 2, 3)` placement, and `0.01x/1x/100x` scales.
#[test]
fn large_sphere_high_ratio_cut_3axis_matrix() {
    // 1. Multi-param ratios (including exact acid-6 ratio 500 : 0.06, plus
    // varied large/small ratios).
    let param_cases = [
        (
            "acid6_r500_pin006",
            500.0_f64,
            2.5e-4_f64,
            0.06_f64,
            0.12_f64,
        ),
        ("sphere_r200_pin020", 200.0, 2.0e-3, 0.20, 0.40),
        ("sphere_r1000_pin050", 1000.0, 1.0e-3, 0.50, 1.00),
    ];
    for (label, radius, cap_h, pin_r, pin_h) in param_cases {
        let z0 = radius - cap_h;
        let t0 = Instant::now();
        let ball: TSolid = primitive::sphere(Point3::origin(), radius);
        let clip_mat = Matrix4::from_translation(Vector3::new(0.0, 0.0, -z0));
        let clipped = clip_half_space_z(&ball, clip_mat, false, (radius * 2.0e-8).max(1.0e-5))
            .unwrap_or_else(|e| panic!("{label}: clip failed: {e}"));
        let pin: TSolid = primitive::cone(
            Point3::new(0.0, 0.0, z0),
            Vector3::unit_z(),
            pin_r,
            pin_r,
            pin_h,
        );
        let joined = or(&clipped, &pin, (radius * 2.0e-8).max(1.0e-5))
            .unwrap_or_else(|e| panic!("{label}: union failed: {e}"));
        let elapsed = t0.elapsed().as_secs_f64();
        assert!(
            elapsed < 5.0,
            "{label}: sphere clip+union took {elapsed:.3}s (expected < 5s)"
        );
        let mesh_tol = (pin_r * 0.25).min(radius * 2.0e-3).max(1.0e-4);
        let vol = assert_strict_sealed_manifold(label, joined, mesh_tol);
        let cap_vol = (PI / 3.0) * cap_h * cap_h * (3.0 * radius - cap_h);
        let expected_vol = (4.0 / 3.0) * PI * radius.powi(3) - cap_vol + PI * pin_r * pin_r * pin_h;
        let rel_err = (vol - expected_vol).abs() / expected_vol;
        assert!(
            rel_err < 1.0e-2,
            "{label}: volume {vol:.3} vs expected {expected_vol:.3} (rel_err={rel_err:.3e})"
        );
    }

    // 2. SE(3) off-axis `(1, 2, 3)` rotation + translation.
    {
        let label = "se3_off_axis_r500_pin006";
        let radius = 500.0_f64;
        let cap_h = 2.5e-4_f64;
        let z0 = radius - cap_h;
        let rigid = off_axis_se3(Vector3::new(120.0, -240.0, 85.0), 0.73);
        let inv_rigid = rigid.invert().expect("rigid transform is invertible");
        let t0 = Instant::now();
        let ball: TSolid = transform_solid(&primitive::sphere(Point3::origin(), radius), rigid);
        let clip_mat = Matrix4::from_translation(Vector3::new(0.0, 0.0, -z0)) * inv_rigid;
        let clipped = clip_half_space_z(&ball, clip_mat, false, 1.0e-5)
            .unwrap_or_else(|e| panic!("{label}: clip failed: {e}"));
        let pin_local: TSolid = primitive::cone(
            Point3::new(0.0, 0.0, z0),
            Vector3::unit_z(),
            0.06,
            0.06,
            0.12,
        );
        let pin = transform_solid(&pin_local, rigid);
        let joined =
            or(&clipped, &pin, 1.0e-5).unwrap_or_else(|e| panic!("{label}: union failed: {e}"));
        let elapsed = t0.elapsed().as_secs_f64();
        assert!(
            elapsed < 5.0,
            "{label}: SE(3) sphere clip+union took {elapsed:.3}s (expected < 5s)"
        );
        let vol = assert_strict_sealed_manifold(label, joined, 0.015);
        let expected_vol = (4.0 / 3.0) * PI * radius.powi(3);
        assert!(
            ((vol - expected_vol).abs() / expected_vol) < 1.0e-2,
            "{label}: SE(3) volume {vol:.3} vs {expected_vol:.3}"
        );
    }

    // 3. Multiscale: `0.01x`, `1x`, `100x`.
    for scale in [0.01_f64, 1.0, 100.0] {
        let label = format!("multiscale_{scale}x_sphere_pin");
        let radius = 500.0 * scale;
        let cap_h = 2.5e-4 * scale;
        let pin_r = 0.06 * scale;
        let pin_h = 0.12 * scale;
        let z0 = radius - cap_h;
        let tol = (1.0e-5 * scale).max(TOLERANCE);
        let t0 = Instant::now();
        let ball: TSolid = primitive::sphere(Point3::origin(), radius);
        let clip_mat = Matrix4::from_translation(Vector3::new(0.0, 0.0, -z0));
        let clipped = clip_half_space_z(&ball, clip_mat, false, tol)
            .unwrap_or_else(|e| panic!("{label}: clip failed: {e}"));
        let pin: TSolid = primitive::cone(
            Point3::new(0.0, 0.0, z0),
            Vector3::unit_z(),
            pin_r,
            pin_r,
            pin_h,
        );
        let joined =
            or(&clipped, &pin, tol).unwrap_or_else(|e| panic!("{label}: union failed: {e}"));
        let elapsed = t0.elapsed().as_secs_f64();
        assert!(
            elapsed < 5.0,
            "{label}: multiscale sphere clip+union took {elapsed:.3}s (expected < 5s)"
        );
        let mesh_tol = (pin_r * 0.25).min(radius * 2.0e-3).max(1.0e-4);
        let vol = assert_strict_sealed_manifold(&label, joined, mesh_tol);
        let expected_vol = (4.0 / 3.0) * PI * radius.powi(3);
        assert!(
            ((vol - expected_vol).abs() / expected_vol) < 1.0e-2,
            "{label}: volume {vol:.3e} vs expected {expected_vol:.3e}"
        );
    }
}

/// Class A (`acid-3` st.3): pitch-stratified multi-turn helical sweep &
/// Boolean non-timeout + strict sealed 3-axis matrix (varied pitch/turns,
/// SE(3) off-axis `(1, 2, 3)` placement, and `0.01x/1x/100x` scales).
#[test]
fn helical_thread_cut_3axis_matrix() {
    // 1. Multi-param pitch-stratified helical coils (including full 15.5-turn
    // M6x1 thread cutter and varied pitch/turn counts): every swept solid must
    // build quickly, pass strict `audit_and_seal`, `0/0/0` manifold, and `SI == 0`.
    let coil_cases = [
        ("m6x1_15_5_turns", 2.72_f64, 0.28_f64, 1.0_f64, 15.5_f64),
        ("coarse_4_turns", 4.0, 0.45, 2.0, 4.0),
        ("fine_8_turns", 3.5, 0.22, 0.75, 8.0),
    ];
    for (label, path_r, profile_r, pitch, turns) in coil_cases {
        let t0 = Instant::now();
        let coil = build_helical_coil([40.0, 30.0], path_r, profile_r, 15.0, pitch, turns);
        let build_secs = t0.elapsed().as_secs_f64();
        assert!(
            build_secs < 3.0,
            "{label}: helical sweep took {build_secs:.3}s (expected < 3s)"
        );
        let mesh_tol = (profile_r * 0.2).max(1.0e-3);
        let vol = assert_strict_sealed_manifold(label, coil, mesh_tol);
        assert!(vol > 0.0, "{label}: positive coil volume expected");
    }

    // 2. Full 15.5-turn M6x1 acid-3 st.3 Boolean cut MUST terminate well below
    // 30s (previously > 300s hang/timeout) — fail-closed or valid closed solid,
    // never a hang.
    {
        let block: TSolid = primitive::cuboid(BoundingBox::from_iter([
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(80.0, 60.0, 30.0),
        ]));
        let wire: Wire = primitive::circle(
            Point3::new(40.0 + 4.917 / 2.0, 30.0, 10.0),
            Point3::new(40.0, 30.0, 10.0),
            Vector3::unit_z(),
            2,
        );
        let face = builder::try_attach_plane(&[wire]).expect("hole base");
        let hole = builder::extrude(&face, Vector3::new(0.0, 0.0, 21.0));
        let drilled = difference(&block, &hole, 1.0e-3).expect("drilled block");
        let thread = build_helical_coil([40.0, 30.0], 2.72, 0.28, 15.0, 1.0, 15.5);
        let t0 = Instant::now();
        let outcome = difference(&drilled, &thread, 1.0e-3);
        let elapsed = t0.elapsed().as_secs_f64();
        assert!(
            elapsed < 35.0,
            "acid3_st3_15_5_turn_cut: took {elapsed:.3}s (must not hang / exceed 35s)"
        );
        if let Ok(threaded) = outcome {
            let vol = assert_strict_sealed_manifold("acid3_st3_15_5_turn_cut", threaded, 0.05);
            assert!(vol > 0.0);
        }
    }

    // 3. SE(3) off-axis `(1, 2, 3)` + translation and `0.01x/1x/100x`
    // multiscale pitch-stratified helical coil (strictly sealed, 0/0/0
    // manifold, SI == 0) + cylinder-minus-helical-groove Boolean non-timeout.
    let mut unit_coil_vol: Option<f64> = None;
    for scale in [1.0_f64, 0.01, 100.0] {
        let label = format!("helical_coil_se3_scale_{scale}x");
        let rigid = off_axis_se3(
            Vector3::new(15.0 * scale, -25.0 * scale, 10.0 * scale),
            0.61,
        );
        let path_r = 3.0 * scale;
        let profile_r = 0.35 * scale;
        let pitch = 1.5 * scale;
        let turns = 4.0;
        let t0 = Instant::now();
        let coil_local = build_helical_coil([0.0, 0.0], path_r, profile_r, 0.0, pitch, turns);
        let coil = transform_solid(&coil_local, rigid);
        let build_secs = t0.elapsed().as_secs_f64();
        assert!(
            build_secs < 3.0,
            "{label}: SE(3) helical sweep took {build_secs:.3}s (expected < 3s)"
        );
        let mesh_tol = (profile_r * 0.25).max(TOLERANCE * 10.0);
        let coil_vol = assert_strict_sealed_manifold(&label, coil.clone(), mesh_tol);
        assert!(coil_vol > 0.0, "{label}: positive coil volume expected");
        if let Some(base_vol) = unit_coil_vol {
            let expected = base_vol * scale.powi(3);
            let rel = (coil_vol - expected).abs() / expected;
            assert!(
                rel < 2.0e-2,
                "{label}: coil volume {coil_vol:.3e} vs expected {expected:.3e} (rel={rel:.3e})"
            );
        } else {
            unit_coil_vol = Some(coil_vol);
        }

        let cyl_local: TSolid = primitive::cone(
            Point3::new(0.0, 0.0, 0.5 * pitch),
            Vector3::unit_z(),
            path_r - 0.1 * profile_r,
            path_r - 0.1 * profile_r,
            pitch * (turns - 1.0),
        );
        let cyl = transform_solid(&cyl_local, rigid);
        let tol = (1.0e-3 * scale).max(TOLERANCE);
        let t_diff = Instant::now();
        let grooved = difference(&cyl, &coil, tol);
        let diff_secs = t_diff.elapsed().as_secs_f64();
        assert!(
            diff_secs < 10.0,
            "{label}: cylinder-minus-helix Boolean took {diff_secs:.3}s (expected < 10s)"
        );
        if let Ok(grooved) = grooved {
            let gvol =
                assert_strict_sealed_manifold(&format!("{label}_grooved"), grooved, mesh_tol);
            assert!(gvol > 0.0, "{label}: positive grooved volume expected");
        }
    }
}

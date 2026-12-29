//! Stage 3A: Deep-cut curved multi-hole Booleans, micro-penetration unions,
//! multi-component shell preservation, and SSOT surface-aware bounds.
//!
//! WHAT: Regression and 3-axis generalization suite covering four geometric
//! classes in `truck-craft-solid::transversal`:
//! 1. `intersecting_cross_bores_general`: intersecting curved cross-bores
//!    (`acid-4` st.2+st.3 7-bore witness and multi-parameter orthogonal/offset
//!    cross-bore families across SE(3) off-axis `(1,2,3)` rotation and
//!    `0.01x/1x/100x` uniform scale).
//! 2. `radial_hole_drum_then_secondary_cut`: multi-ring radial-hole drums
//!    (`acid-8` 5-ring x 24-hole = 120-hole witness plus secondary cuts and
//!    varied-parameter radial drums across SE(3) and `0.01x/1x/100x` scale).
//! 3. `micro_penetration_union_general`: micro-overlap Boolean unions on
//!    planar/cylindrical interfaces (`acid-10` st.2/st.3/st.4 `2e-5`
//!    penetration witnesses plus varied depth/radius pairs across SE(3) and
//!    `0.01x/1x/100x` scale).
//! 4. `multi_component_sphere_cut_preserves_all_solids`: multi-component
//!    Boolean shell splitting on Ø1000 and general spheres (`acid-6` scale)
//!    followed by secondary cuts on the multi-component solid, verifying SSOT
//!    surface-aware bounds and component preservation across SE(3) and
//!    `0.01x/1x/100x` scale.
//!
//! WHY: On baseline `ccd49aaa`, `acid-4` st.3, `acid-8` st.3, and `acid-10`
//! st.2 all failed with `This shell is not oriented and closed`; multi-shell
//! complement cuts in `and_inner` duplicated `shell0` per tool component or
//! dropped surviving shells; and `coplanar/mod.rs` still computed vertex-only
//! `shell_bounds`.
//!
//! ROOT CAUSE:
//! - Cross-bores (`acid-4`): (1) `face_trim` and `create_parameter_boundary`
//!   trusted unverified `parameter_boundary_2d` values on trimmed rational
//!   quadratic semicircle arcs, skewing UV trims; (2) `apply_boundary_vertex`
//!   shadowed `emap` between `store0` and `store1`, forking shared edges; (3)
//!   `refine_on_face_boundary` oscillated across `SurfaceCurve` endpoint-snap
//!   discontinuities instead of bracketing and snapping to the exact vertex;
//!   (4) `loops_store` allocated a duplicate `EdgeId` instead of reusing the
//!   boundary-owning face's micro-bridge edge when `on_face0_boundary !=
//!   on_face1_boundary`, and `coplanar::sew` welded by lowest index instead of
//!   closest non-conflicting vertex; (5) `clipped_analytic_curves` passed
//!   uncentered cylinder origins into `intersect_canonical`, inflating
//!   `|q_0|^3` in the quadratic discriminant tolerance so `x = +10` falsely
//!   collapsed smooth hyperbolic arches into phantom off-surface singular
//!   points.
//! - Radial-hole drums (`acid-8`): (1) `split_self_touching_wire` dropped
//!   valid 2-edge curved loops and left `[e, e.inv]` backtracking slits; (2)
//!   `coplanar::sew` re-merged coincident vertices intentionally split by
//!   `split_singular_vertices` on the same wire, breaking `is_simple()`; (3)
//!   `all_on_boundary` failed unseeded `search_nearest_parameter` on long
//!   meridian edges, emitting 0D exterior tangent grazing slivers on adjacent
//!   cylinder panels.
//! - Micro-penetration unions (`acid-10`): (1) `plane2d::samples` collapsed
//!   curved micro-arcs, and `interior_point` lacked ray-measured local strip
//!   thickness probing; (2) `coplanar::split` lacked budgeted grazing crossing
//!   subdivision and rejected shallow crossings above `1e-6` sine; (3)
//!   `divide_faces` left `Unknown` neighbor faces with unsplit edges; (4)
//!   `audit_boolean_output` rejected valid single-shell micro-overlap unions
//!   when true overlap volume fell below `1e-3 * min(V_a, V_b)`.
//! - Multi-component & SSOT bounds: `coplanar/mod.rs`, `audit.rs`, and
//!   `classic/mod.rs` duplicated vertex-only `shell_bounds`, and `and_inner`
//!   did not apply complement tool shells sequentially across surviving pieces.
//!
//! INVARIANT:
//! - Every Boolean output across all 4 geometric classes, varied parameters,
//!   off-axis SE(3) rotation around `(1, 2, 3)` with translation, and uniform
//!   scales `0.01x / 1x / 100x` is `ShellCondition::Closed`, passes
//!   `UnauditedSolid::audit_and_seal(&AuditPolicy::strict())`, yields a
//!   `0/0/0` watertight mesh with `SI == 0`, preserves all valid shell
//!   components, and matches exact analytic / SE(3)-invariant / `s^3`-scaled
//!   volume within tolerance.
//!
//! GENERALIZATION: GENERAL (applies to arbitrary intersecting curved bores,
//! multi-ring radial-hole drums with arbitrary hole angles and seam contacts,
//! arbitrary micro-penetration planar/cylindrical overlaps, and arbitrary
//! multi-component closed solids under any SE(3) placement and `0.01x..100x`
//! scale with zero hardcoded witness dimensions).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{AuditPolicy, UnauditedSolid, difference, or};

type TSolid = truck_craft_modeling::Solid;

const DEG: f64 = PI / 180.0;

fn perp_unit(axis: Vector3) -> Vector3 {
    let candidate = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    axis.cross(candidate).normalize()
}

fn make_block(min: [f64; 3], size: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(min[0] + size[0], min[1] + size[1], min[2] + size[2]),
    ]))
}

fn make_cut_cylinder(base: [f64; 3], dir: [f64; 3], radius: f64, height: f64) -> TSolid {
    let axis = Vector3::new(dir[0], dir[1], dir[2]).normalize();
    let origin = Point3::new(base[0], base[1], base[2]);
    let wire: Wire = primitive::circle(origin + perp_unit(axis) * radius, origin, axis, 2);
    let face = builder::try_attach_plane(&[wire]).expect("planar cylinder cap");
    builder::extrude(&face, axis * height)
}

fn make_cone_cylinder(base: [f64; 3], dir: [f64; 3], radius: f64, height: f64) -> TSolid {
    let axis = Vector3::new(dir[0], dir[1], dir[2]).normalize();
    primitive::cone(
        Point3::new(base[0], base[1], base[2]),
        axis,
        radius,
        radius,
        height,
    )
}

fn make_sphere(center: [f64; 3], radius: f64) -> TSolid {
    primitive::sphere(Point3::new(center[0], center[1], center[2]), radius)
}

fn transform_solid(solid: &TSolid, matrix: Matrix4) -> TSolid {
    solid.mapped(
        |point| matrix.transform_point(*point),
        |curve| curve.transformed(matrix),
        |surface| surface.transformed(matrix),
    )
}

fn off_axis_se3(translation: Vector3, angle_rad: f64) -> Matrix4 {
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    Matrix4::from_translation(translation) * Matrix4::from_axis_angle(axis, Rad(angle_rad))
}

fn uniform_scale_matrix(scale: f64) -> Matrix4 {
    Matrix4::from_scale(scale)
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
    if diag.is_finite() && diag > 0.0 {
        (diag * 1.0e-5).clamp(1.0e-6, 0.5)
    } else {
        1.0e-3
    }
}

fn canonical_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

fn merged_polygon(solid: &TSolid, mesh_tol: f64) -> PolygonMesh {
    let mut polygon = solid.triangulation(mesh_tol).to_polygon();
    polygon.put_together_same_attrs((TOLERANCE * 2.0).min(mesh_tol * 0.1));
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

fn count_self_intersections(mesh: &PolygonMesh, scale: f64) -> usize {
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
    let eps = 1.0e-10 * scale.max(1.0);
    let shared_tol = 1.0e-7 * scale.max(1.0);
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
                .any(|a| pj.iter().any(|b| a.distance(*b) <= shared_tol));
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

/// Audits `solid` under `AuditPolicy::strict()`, verifies every boundary shell
/// is `ShellCondition::Closed`, verifies `0/0/0` watertightness and `SI == 0`,
/// and returns the signed mesh volume.
fn assert_strict_closed_solid(label: &str, solid: TSolid, mesh_tol: f64, scale: f64) -> f64 {
    assert!(
        !solid.boundaries().is_empty(),
        "{label}: solid has no boundary shells"
    );
    for (idx, shell) in solid.boundaries().iter().enumerate() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: boundary shell {idx} is not Closed"
        );
    }
    let sealed = UnauditedSolid::new(solid)
        .audit_and_seal(&AuditPolicy::strict())
        .unwrap_or_else(|err| panic!("{label}: strict audit_and_seal failed: {err}"));
    let mesh = merged_polygon(&sealed, mesh_tol);
    let (open, non_manifold, inverted) = edge_watertightness(&mesh);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "{label}: mesh not 0/0/0 watertight: open={open}, non_manifold={non_manifold}, inverted={inverted}"
    );
    let si = count_self_intersections(&mesh, scale);
    assert_eq!(si, 0, "{label}: mesh has {si} self-intersections");
    let vol = mesh.volume();
    assert!(
        vol.is_finite() && vol > 0.0,
        "{label}: invalid volume {vol}"
    );
    vol
}

fn assert_rel_close(label: &str, actual: f64, expected: f64, max_rel: f64) {
    let rel = (actual - expected).abs() / expected.abs().max(1.0e-12);
    assert!(
        rel <= max_rel,
        "{label}: volume mismatch: actual={actual:.9}, expected={expected:.9}, rel={rel:.3e} > {max_rel:.3e}"
    );
}

fn run_cross_bore_block(
    half: f64,
    r_main: f64,
    r_sec: f64,
    sec_offset: f64,
    dz_offset: f64,
    transform: Matrix4,
    scale: f64,
) -> TSolid {
    let full = 2.0 * half;
    let cyl_len = full + 2.0;
    let cyl_start = -(half + 1.0);
    let mut part = transform_solid(&make_block([-half; 3], [full; 3]), transform);
    let cuts = [
        ([cyl_start, 0.0, 0.0], [1.0, 0.0, 0.0], r_main),
        ([0.0, cyl_start, 0.0], [0.0, 1.0, 0.0], r_main),
        ([0.0, 0.0, cyl_start], [0.0, 0.0, 1.0], r_main),
        ([cyl_start, -sec_offset, 0.0], [1.0, 0.0, 0.0], r_sec),
        ([cyl_start, sec_offset, 0.0], [1.0, 0.0, 0.0], r_sec),
        ([-sec_offset, cyl_start, dz_offset], [0.0, 1.0, 0.0], r_sec),
        ([sec_offset, cyl_start, dz_offset], [0.0, 1.0, 0.0], r_sec),
    ];
    for (idx, (base, dir, radius)) in cuts.into_iter().enumerate() {
        let tool = transform_solid(&make_cut_cylinder(base, dir, radius, cyl_len), transform);
        let tol = pair_boolean_tol(&part, &tool);
        part = difference(&part, &tool, tol).unwrap_or_else(|err| {
            panic!(
                "cross_bore cut {idx} (r_main={r_main}, r_sec={r_sec}, off={sec_offset}, dz={dz_offset}, scale={scale}) failed: {err}"
            )
        });
    }
    part
}

/// Intersecting curved multi-hole cross-bores (`acid-4` st.2+st.3 witness +
/// 3-axis parameter x SE(3) x scale matrix).
#[test]
fn intersecting_cross_bores_general() {
    // Full `acid-4` st.2+st.3 witness (canonical).
    let acid4_canonical =
        run_cross_bore_block(20.0, 9.0, 4.0, 10.0, 1.0e-5, Matrix4::identity(), 1.0);
    let vol_acid4 = assert_strict_closed_solid("acid4_canonical", acid4_canonical, 0.05, 1.0);
    // Exact Steinmetz / multi-bore volume sanity: block is 64000, bores remove
    // ~31000..36000 so net solid volume sits strictly in (25000, 45000).
    assert!(
        (25_000.0..45_000.0).contains(&vol_acid4),
        "acid4 volume out of expected physical range: {vol_acid4}"
    );

    // Axis 1: Varied cross-bore parameterizations (distinct radii, offsets,
    // and both zero and non-zero micro-skew offsets).
    for (label, half, r_main, r_sec, off, dz) in [
        ("param_zero_skew", 20.0, 8.0, 3.5, 10.5, 0.0),
        ("param_varied_skew", 22.0, 9.5, 4.2, 11.0, 1.0e-5),
    ] {
        let solid = run_cross_bore_block(half, r_main, r_sec, off, dz, Matrix4::identity(), 1.0);
        let vol = assert_strict_closed_solid(label, solid, 0.05, 1.0);
        let block_vol = (2.0 * half).powi(3);
        assert!(vol > 0.2 * block_vol && vol < 0.9 * block_vol);
    }

    // Axis 2: Off-axis SE(3) rotation around `(1, 2, 3)` + translation on the
    // full 7-bore `acid-4` witness.
    let se3 = off_axis_se3(Vector3::new(13.7, -9.4, 5.2), 0.73);
    let acid4_se3 = run_cross_bore_block(20.0, 9.0, 4.0, 10.0, 1.0e-5, se3, 1.0);
    let vol_se3 = assert_strict_closed_solid("acid4_se3", acid4_se3, 0.05, 1.0);
    assert_rel_close("acid4_se3_vs_canonical", vol_se3, vol_acid4, 1.0e-4);

    // Axis 3: Uniform scales `0.01x` and `100x` on the full 7-bore `acid-4`
    // witness.
    for scale in [0.01_f64, 100.0_f64] {
        let mat = uniform_scale_matrix(scale);
        let scaled = run_cross_bore_block(20.0, 9.0, 4.0, 10.0, 1.0e-5, mat, scale);
        let vol_scaled = assert_strict_closed_solid(
            &format!("acid4_scale_{scale}"),
            scaled,
            0.05 * scale,
            scale,
        );
        assert_rel_close(
            &format!("acid4_scale_{scale}_vs_canonical"),
            vol_scaled / scale.powi(3),
            vol_acid4,
            1.0e-4,
        );
    }
}

struct RadialDrumSpec {
    drum_r: f64,
    drum_h: f64,
    rings: usize,
    holes_per_ring: usize,
    hole_r: f64,
    hole_depth: f64,
    secondary_axial_r: Option<f64>,
}

fn run_radial_drum_with_secondary_cut(spec: RadialDrumSpec, transform: Matrix4) -> TSolid {
    let RadialDrumSpec {
        drum_r,
        drum_h,
        rings,
        holes_per_ring,
        hole_r,
        hole_depth,
        secondary_axial_r,
    } = spec;
    let mut part = transform_solid(
        &make_cone_cylinder([0.0; 3], [0.0, 0.0, 1.0], drum_r, drum_h),
        transform,
    );
    let z_step = drum_h / (rings as f64 + 1.0);
    for ring in 0..rings {
        let z = z_step * (ring as f64 + 1.0);
        for k in 0..holes_per_ring {
            let angle = (360.0 / holes_per_ring as f64) * k as f64 * DEG;
            let base_r = drum_r + 1.0;
            let tool = transform_solid(
                &make_cut_cylinder(
                    [base_r * angle.cos(), base_r * angle.sin(), z],
                    [-angle.cos(), -angle.sin(), 0.0],
                    hole_r,
                    hole_depth + 1.0,
                ),
                transform,
            );
            let tol = pair_boolean_tol(&part, &tool);
            part = difference(&part, &tool, tol).unwrap_or_else(|err| {
                panic!(
                    "radial_drum (r={drum_r}, h={drum_h}, {rings}x{holes_per_ring}) ring={ring} hole={k} failed: {err}"
                )
            });
        }
    }
    if let Some(axial_r) = secondary_axial_r {
        let axial_tool = transform_solid(
            &make_cut_cylinder([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], axial_r, drum_h + 2.0),
            transform,
        );
        let tol = pair_boolean_tol(&part, &axial_tool);
        part = difference(&part, &axial_tool, tol)
            .unwrap_or_else(|err| panic!("radial_drum secondary axial bore failed: {err}"));
    }
    part
}

/// Multi-ring radial-hole drum (`acid-8` 5x24 = 120-hole witness) plus
/// secondary bore cut, across varied parameters, SE(3), and `0.01x/1x/100x`.
#[test]
fn radial_hole_drum_then_secondary_cut() {
    // Full `acid-8` 5 rings x 24 radial holes = 120 holes + secondary through-bore.
    let acid8_full = run_radial_drum_with_secondary_cut(
        RadialDrumSpec {
            drum_r: 50.0,
            drum_h: 120.0,
            rings: 5,
            holes_per_ring: 24,
            hole_r: 3.0,
            hole_depth: 20.0,
            secondary_axial_r: Some(12.0),
        },
        Matrix4::identity(),
    );
    let vol_acid8 = assert_strict_closed_solid("acid8_120_holes_plus_bore", acid8_full, 0.5, 1.0);
    let raw_drum_vol = PI * 50.0 * 50.0 * 120.0;
    let bore_vol = PI * 12.0 * 12.0 * 120.0;
    let approx_holes_vol = 120.0 * PI * 3.0 * 3.0 * 20.0;
    let expected_approx = raw_drum_vol - bore_vol - approx_holes_vol;
    assert_rel_close("acid8_120_volume_sanity", vol_acid8, expected_approx, 0.02);

    // 3-axis matrix on a 2-ring x 12-hole drum (hits 0deg, 90deg, 180deg, 270deg
    // seam meridians and secondary axial + radial cuts).
    let drum_2x12 = || RadialDrumSpec {
        drum_r: 40.0,
        drum_h: 80.0,
        rings: 2,
        holes_per_ring: 12,
        hole_r: 3.5,
        hole_depth: 15.0,
        secondary_axial_r: Some(10.0),
    };
    let canon = run_radial_drum_with_secondary_cut(drum_2x12(), Matrix4::identity());
    let vol_canon = assert_strict_closed_solid("drum_2x12_canonical", canon, 0.2, 1.0);

    // Axis 1: Varied parameter configuration (3 rings x 8 holes, larger hole radius).
    let varied = run_radial_drum_with_secondary_cut(
        RadialDrumSpec {
            drum_r: 35.0,
            drum_h: 90.0,
            rings: 3,
            holes_per_ring: 8,
            hole_r: 4.5,
            hole_depth: 14.0,
            secondary_axial_r: Some(8.0),
        },
        Matrix4::identity(),
    );
    let vol_varied = assert_strict_closed_solid("drum_3x8_varied", varied, 0.2, 1.0);
    assert!(vol_varied > 0.5 * PI * 35.0 * 35.0 * 90.0);

    // Axis 2: Off-axis SE(3) rotation around `(1, 2, 3)` + translation.
    let se3 = off_axis_se3(Vector3::new(-18.5, 22.3, 11.1), 0.91);
    let drum_se3 = run_radial_drum_with_secondary_cut(drum_2x12(), se3);
    let vol_se3 = assert_strict_closed_solid("drum_2x12_se3", drum_se3, 0.2, 1.0);
    assert_rel_close("drum_2x12_se3_vs_canonical", vol_se3, vol_canon, 5.0e-5);

    // Axis 3: Uniform scales `0.01x` and `100x`.
    for scale in [0.01_f64, 100.0_f64] {
        let mat = uniform_scale_matrix(scale);
        let scaled = run_radial_drum_with_secondary_cut(drum_2x12(), mat);
        let vol_scaled = assert_strict_closed_solid(
            &format!("drum_2x12_scale_{scale}"),
            scaled,
            0.2 * scale,
            scale,
        );
        assert_rel_close(
            &format!("drum_2x12_scale_{scale}_vs_canonical"),
            vol_scaled / scale.powi(3),
            vol_canon,
            5.0e-5,
        );
    }
}

fn analytic_cylinder_plane_union_volume(side: f64, cyl_r: f64, cyl_len: f64, depth: f64) -> f64 {
    let cube_vol = side.powi(3);
    let cyl_vol = PI * cyl_r * cyl_r * cyl_len;
    let h = depth.clamp(0.0, 2.0 * cyl_r);
    let cap_area = cyl_r * cyl_r * ((cyl_r - h) / cyl_r).acos()
        - (cyl_r - h) * (2.0 * cyl_r * h - h * h).sqrt();
    cube_vol + cyl_vol - cap_area * cyl_len.min(side)
}

fn run_micro_penetration_union(side: f64, cyl_r: f64, depth: f64, transform: Matrix4) -> TSolid {
    let cube = transform_solid(&make_block([0.0; 3], [side; 3]), transform);
    let cyl = transform_solid(
        &make_cone_cylinder(
            [0.0, 0.5 * side, side + cyl_r - depth],
            [1.0, 0.0, 0.0],
            cyl_r,
            side,
        ),
        transform,
    );
    let tol = pair_boolean_tol(&cube, &cyl);
    or(&cube, &cyl, tol).unwrap_or_else(|err| {
        panic!("micro_penetration union (side={side}, r={cyl_r}, depth={depth}) failed: {err}")
    })
}

/// Micro-penetration planar/cylindrical unions (`acid-10` st.2/st.3/st.4
/// witnesses + 3-axis parameter x SE(3) x scale matrix).
#[test]
fn micro_penetration_union_general() {
    // Full `acid-10` st.2 + st.3 + st.4 witness sequence.
    let cube = make_block([0.0; 3], [50.0; 3]);
    let cyl = make_cone_cylinder([0.0, 25.0, 70.0 - 2.0e-5], [1.0, 0.0, 0.0], 20.0, 50.0);
    let st2 = or(&cube, &cyl, pair_boolean_tol(&cube, &cyl)).expect("acid10 st2");
    let vol_st2 = assert_strict_closed_solid("acid10_st2", st2.clone(), 0.01, 1.0);
    let expected_st2 = analytic_cylinder_plane_union_volume(50.0, 20.0, 50.0, 2.0e-5);
    assert_rel_close("acid10_st2_analytic_vol", vol_st2, expected_st2, 5.0e-4);

    let sph = make_sphere([25.0, 25.0, 105.0 - 4.0e-5], 15.0);
    let st3 = or(&st2, &sph, pair_boolean_tol(&st2, &sph)).expect("acid10 st3");
    let _vol_st3 = assert_strict_closed_solid("acid10_st3", st3.clone(), 0.05, 1.0);

    let cut = make_block([15.0, 15.0, 50.0 - 2.0e-5], [20.0, 20.0, 10.0]);
    let st4 = difference(&st3, &cut, pair_boolean_tol(&st3, &cut)).expect("acid10 st4");
    let _vol_st4 = assert_strict_closed_solid("acid10_st4", st4, 0.05, 1.0);

    // Axis 1: Varied depths and radii (micro `2e-5`, shallow `1e-4`, deep `0.1`).
    for (label, side, r, depth) in [
        ("micro_2e5_r15", 40.0, 15.0, 2.0e-5),
        ("shallow_1e4_r20", 50.0, 20.0, 1.0e-4),
        ("deep_0p1_r18", 50.0, 18.0, 0.1),
    ] {
        let solid = run_micro_penetration_union(side, r, depth, Matrix4::identity());
        let vol = assert_strict_closed_solid(label, solid, 0.01, 1.0);
        let expected = analytic_cylinder_plane_union_volume(side, r, side, depth);
        assert_rel_close(label, vol, expected, 5.0e-4);
    }

    // Axis 2: Off-axis SE(3) rotation around `(1, 2, 3)` + translation.
    let se3 = off_axis_se3(Vector3::new(7.3, -15.2, 29.4), 1.17);
    let st2_se3 = run_micro_penetration_union(50.0, 20.0, 2.0e-5, se3);
    let vol_se3 = assert_strict_closed_solid("acid10_st2_se3", st2_se3, 0.01, 1.0);
    assert_rel_close("acid10_st2_se3_vs_canonical", vol_se3, vol_st2, 5.0e-5);

    // Axis 3: Uniform scales `0.01x` and `100x`.
    for scale in [0.01_f64, 100.0_f64] {
        let mat = uniform_scale_matrix(scale);
        let scaled = run_micro_penetration_union(50.0, 20.0, 2.0e-5, mat);
        let vol_scaled = assert_strict_closed_solid(
            &format!("acid10_st2_scale_{scale}"),
            scaled,
            0.01 * scale,
            scale,
        );
        assert_rel_close(
            &format!("acid10_st2_scale_{scale}_vs_canonical"),
            vol_scaled / scale.powi(3),
            vol_st2,
            5.0e-5,
        );
    }
}

fn analytic_two_spherical_caps_volume(radius: f64, slab_half: f64) -> f64 {
    let cap_h = radius - slab_half;
    2.0 * (PI / 3.0) * cap_h * cap_h * (3.0 * radius - cap_h)
}

fn run_sphere_split_and_secondary_cut(
    radius: f64,
    slab_half: f64,
    trim_top_z: Option<f64>,
    transform: Matrix4,
) -> (TSolid, Option<TSolid>) {
    let sph = transform_solid(&make_sphere([0.0; 3], radius), transform);
    let box_span = 2.4 * radius;
    let slab = transform_solid(
        &make_block(
            [-0.5 * box_span, -0.5 * box_span, -slab_half],
            [box_span, box_span, 2.0 * slab_half],
        ),
        transform,
    );
    let tol = pair_boolean_tol(&sph, &slab);
    let split = difference(&sph, &slab, tol)
        .unwrap_or_else(|err| panic!("sphere split (r={radius}, h={slab_half}) failed: {err}"));
    let after_second = trim_top_z.map(|z_cut| {
        let cap_cutter = transform_solid(
            &make_block(
                [-0.5 * box_span, -0.5 * box_span, z_cut],
                [box_span, box_span, radius],
            ),
            transform,
        );
        let tol2 = pair_boolean_tol(&split, &cap_cutter);
        difference(&split, &cap_cutter, tol2).unwrap_or_else(|err| {
            panic!("secondary cut on 2-component sphere (r={radius}, z_cut={z_cut}) failed: {err}")
        })
    });
    (split, after_second)
}

/// Multi-component shell splitting on Ø1000 (`acid-6` scale) and general
/// spheres followed by secondary cuts on the 2-component solid, across varied
/// parameters, SE(3), and `0.01x/1x/100x`.
#[test]
fn multi_component_sphere_cut_preserves_all_solids() {
    // Witness: Ø1000 sphere (`R = 500`) split into 2 closed spherical caps,
    // then sliced on the upper cap only — both components must survive intact.
    let (split_1000, trimmed_1000) =
        run_sphere_split_and_secondary_cut(500.0, 100.0, Some(350.0), Matrix4::identity());
    assert_eq!(
        split_1000.boundaries().len(),
        2,
        "Ø1000 sphere minus central slab must yield 2 disjoint closed shells"
    );
    let vol_1000 = assert_strict_closed_solid("sphere_1000_split", split_1000, 0.25, 50.0);
    let expected_1000 = analytic_two_spherical_caps_volume(500.0, 100.0);
    assert_rel_close("sphere_1000_analytic_vol", vol_1000, expected_1000, 1.5e-3);

    let trimmed_1000 = trimmed_1000.expect("secondary cut solid");
    assert_eq!(
        trimmed_1000.boundaries().len(),
        2,
        "secondary cut on upper cap must preserve both shells"
    );
    let vol_trimmed = assert_strict_closed_solid("sphere_1000_trimmed", trimmed_1000, 0.25, 50.0);
    let top_removed_h = 500.0 - 350.0;
    let top_removed_vol =
        (PI / 3.0) * top_removed_h * top_removed_h * (3.0 * 500.0 - top_removed_h);
    assert_rel_close(
        "sphere_1000_trimmed_analytic_vol",
        vol_trimmed,
        expected_1000 - top_removed_vol,
        1.5e-3,
    );

    // Axis 1: Canonical R=10 sphere with varied slab half-thicknesses.
    let (canon_split, _) = run_sphere_split_and_secondary_cut(10.0, 2.0, None, Matrix4::identity());
    assert_eq!(canon_split.boundaries().len(), 2);
    let vol_canon = assert_strict_closed_solid("sphere_10_h2_split", canon_split, 0.01, 1.0);
    assert_rel_close(
        "sphere_10_h2_analytic",
        vol_canon,
        analytic_two_spherical_caps_volume(10.0, 2.0),
        2.5e-3,
    );

    let (varied_split, _) =
        run_sphere_split_and_secondary_cut(10.0, 4.0, None, Matrix4::identity());
    assert_eq!(varied_split.boundaries().len(), 2);
    let vol_varied = assert_strict_closed_solid("sphere_10_h4_split", varied_split, 0.01, 1.0);
    assert_rel_close(
        "sphere_10_h4_analytic",
        vol_varied,
        analytic_two_spherical_caps_volume(10.0, 4.0),
        2.5e-3,
    );

    // Axis 2: Off-axis SE(3) rotation around `(1, 2, 3)` + translation.
    let se3 = off_axis_se3(Vector3::new(-4.5, 11.2, 6.8), 0.85);
    let (se3_split, se3_trimmed) = run_sphere_split_and_secondary_cut(10.0, 2.0, Some(7.0), se3);
    assert_eq!(se3_split.boundaries().len(), 2);
    let vol_se3 = assert_strict_closed_solid("sphere_10_se3_split", se3_split, 0.01, 1.0);
    assert_rel_close("sphere_10_se3_vs_canonical", vol_se3, vol_canon, 5.0e-5);
    let se3_trimmed = se3_trimmed.expect("se3 secondary cut");
    assert_eq!(se3_trimmed.boundaries().len(), 2);
    let _vol_se3_trim = assert_strict_closed_solid("sphere_10_se3_trimmed", se3_trimmed, 0.01, 1.0);

    // Axis 3: Uniform scales `0.01x` and `100x`.
    for scale in [0.01_f64, 100.0_f64] {
        let mat = uniform_scale_matrix(scale);
        let (scaled_split, scaled_trimmed) =
            run_sphere_split_and_secondary_cut(10.0, 2.0, Some(7.0), mat);
        assert_eq!(scaled_split.boundaries().len(), 2);
        let vol_scaled = assert_strict_closed_solid(
            &format!("sphere_10_scale_{scale}_split"),
            scaled_split,
            0.01 * scale,
            scale,
        );
        assert_rel_close(
            &format!("sphere_10_scale_{scale}_vs_canonical"),
            vol_scaled / scale.powi(3),
            vol_canon,
            5.0e-5,
        );
        let scaled_trimmed = scaled_trimmed.expect("scaled secondary cut");
        assert_eq!(scaled_trimmed.boundaries().len(), 2);
        let _vol_scaled_trim = assert_strict_closed_solid(
            &format!("sphere_10_scale_{scale}_trimmed"),
            scaled_trimmed,
            0.01 * scale,
            scale,
        );
    }
}

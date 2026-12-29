//! WHAT: Generalized 3-axis regression matrix for `cone-frustum` thickening
//! accuracy, multi-face `thicken_shell` (`JoinMode::Sharp` and
//! `JoinMode::Round`, plus `OffsetSurface::Vanished` bend collapse), SSOT
//! `solid_surface_bounds`, and `acid-6` st.4 `shell_solid_closed_void`.
//!
//! WHY: Four kernel defects blocked 14+ benchmark and acid cases:
//! 1. `thicken/cone-frustum` showed a `0.06%` volume error (`153.839` vs
//!    `153.938`) that did not vanish under mesh refinement.
//! 2. Multi-face open shells (`open-box`, `v-bracket`, `angle-bracket`,
//!    `bent-flange-past-its-bend`, `cup-past-its-bend`,
//!    `pan-thickened-three-times-its-bend`) lacked `thicken_shell` with
//!    two-sided `(d_pos, d_neg)`, `JoinMode::Sharp | Round`, and vanished-bend
//!    collapse.
//! 3. `acid-6` st.4 (`shell_solid_closed_void` on a large cut sphere with a
//!    hole) failed with `non-positive volume` / `inverted winding shell` /
//!    `shelled volume exceeds input volume`.
//! 4. Surface-aware bounding boxes were duplicated across `post_audit.rs`,
//!    `feature/mod.rs`, and `offset.rs` with vertex-only gaps.
//!
//! ROOT CAUSE:
//! 1. `thicken_surface` skinned circular cone boundaries with `HomotopySurface`
//!    between `UnitCircle` (`[0, pi]`) and `ellipse_arc` (`[0, 1]`), twisting
//!    rim rulings into hyperboloids instead of exact orthogonal `ConicalSurface`
//!    (`RevolutionSurface<Line>`) carriers; `CanonicalSurface::Cone` also
//!    omitted the axial offset shift `-sign * distance * sin(half_angle)` in
//!    its `height_range`.
//! 2. Multi-face open shells needed per-face/per-layer adjacency offset with
//!    vanished-bend medial collapse, rolling-ball cylindrical/spherical corner
//!    blends in `JoinMode::Round` (with equator-oriented corner spheres so
//!    poles never hit the corner octant), and closed rim loop stitching across
//!    all `open_loops`.
//! 3. `solve_point` stopped analytic Newton at `1e-9 * scale`, violating
//!    `Sphere::search_parameter`'s `(R^2).near(&r^2)` (`1e-6` absolute) check;
//!    `map_edge_curve_with_scratch` seeded multi-constraint projection at
//!    linear `chord`, collapsing circles/semicircles; vertex-only `solid_scale`
//!    underestimated large trimmed spheres; and `closed_void` skipped
//!    inner-layer non-inversion checks and allowed `validate_tol > thickness`.
//! 4. `feature/mod.rs`, `post_audit.rs`, and `offset.rs` computed solid bounds
//!    separately instead of sharing one SSOT `solid_surface_bounds`.
//!
//! INVARIANT:
//! - Conical frustum thickening produces exact orthogonal `ConicalSurface` rim
//!   carriers (`half_angle_rim + half_angle_cone == pi/2` to `< 1e-12`,
//!   analytic volume match `< 1e-9`) across all sides, SE(3) poses, and scales.
//! - `thicken_shell` closes all `open_loops` (`rim_loops == open_loops.len()`),
//!   supports `JoinMode::Sharp` and `JoinMode::Round`, collapses vanished bend
//!   faces into sharp intersection edges, and passes
//!   `UnauditedSolid::audit_and_seal(&AuditPolicy::strict())`, `0/0/0`
//!   watertightness, and `SI == 0`.
//! - `shell_solid_closed_void` on large cut spheres with holes preserves true
//!   surface bounds, exact sphere boundary projection, and positive shell
//!   volume (failing closed with `ShellError::WallTooThick` on overflow).
//!
//! GENERALIZATION: GENERAL (parameter-independent across frustum tapers, box/V
//! angles, bend radii up to 3x thickness, SE(3) `(1, 2, 3)` rigid placements,
//! and `0.01x/1x/100x` uniform scales).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI};

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{
    AuditPolicy, JoinMode, OffsetSide, ShellError, UnauditedSolid, clip_half_space_z, difference,
    drill_hole_to_next_face, shell_solid_closed_void, thicken_shell, thicken_surface,
};

type TSolid = truck_craft_modeling::Solid;
type TShell = truck_craft_modeling::Shell;
type TFace = truck_craft_modeling::Face;
type TWire = truck_craft_modeling::Wire;

fn canonical_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

fn off_axis_se3(translation: Vector3, angle_rad: f64) -> Matrix4 {
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    Matrix4::from_translation(translation) * Matrix4::from_axis_angle(axis, Rad(angle_rad))
}

fn transform_shell(shell: &TShell, matrix: Matrix4) -> TShell {
    shell.mapped(
        |p| matrix.transform_point(*p),
        |c| c.transformed(matrix),
        |s| s.transformed(matrix),
    )
}

fn transform_face(face: &TFace, matrix: Matrix4) -> TFace {
    face.mapped(
        |p| matrix.transform_point(*p),
        |c| c.transformed(matrix),
        |s| s.transformed(matrix),
    )
}

fn transform_solid(solid: &TSolid, matrix: Matrix4) -> TSolid {
    solid.mapped(
        |p| matrix.transform_point(*p),
        |c| c.transformed(matrix),
        |s| s.transformed(matrix),
    )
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
    let shared_eps = 1.0e-7 * scale.max(1.0);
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
                .any(|a| pj.iter().any(|b| a.distance(*b) <= shared_eps));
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

fn assert_strict_sealed_manifold(label: &str, solid: &TSolid, scale: f64, mesh_tol: f64) -> f64 {
    let sealed = UnauditedSolid::new(solid.clone())
        .audit_and_seal(&AuditPolicy::strict())
        .unwrap_or_else(|e| panic!("{label}: strict audit_and_seal failed: {e}"));
    let mesh = merged_polygon(&sealed, mesh_tol);
    let (open, non_manifold, inverted) = edge_watertightness(&mesh);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "{label}: mesh not 0/0/0 watertight: ({open}, {non_manifold}, {inverted})"
    );
    let si = count_self_intersections(&mesh, scale);
    assert_eq!(si, 0, "{label}: expected SI == 0, got {si}");
    mesh.volume()
}

fn make_open_box_shell(lx: f64, ly: f64, lz: f64) -> TShell {
    let cube: TSolid = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(lx, ly, lz),
    ]));
    let kept: Vec<TFace> = cube.boundaries()[0]
        .face_iter()
        .filter(|face| !face.vertex_iter().all(|v| v.point().z > lz - 1.0e-6))
        .cloned()
        .collect();
    TShell::from(kept)
}

fn make_v_bracket_shell(arm_len: f64, width: f64, angle_rad: f64) -> TShell {
    let p00 = Point3::new(-arm_len, 0.0, 0.0);
    let p10 = Point3::new(0.0, 0.0, 0.0);
    let p20 = Point3::new(arm_len * angle_rad.cos(), 0.0, arm_len * angle_rad.sin());
    let p01 = Point3::new(p00.x, width, p00.z);
    let p11 = Point3::new(p10.x, width, p10.z);
    let p21 = Point3::new(p20.x, width, p20.z);
    let v00 = builder::vertex(p00);
    let v10 = builder::vertex(p10);
    let v20 = builder::vertex(p20);
    let v01 = builder::vertex(p01);
    let v11 = builder::vertex(p11);
    let v21 = builder::vertex(p21);
    let e_crease = builder::line(&v10, &v11);
    let w0 = wire![
        builder::line(&v00, &v10),
        e_crease.clone(),
        builder::line(&v11, &v01),
        builder::line(&v01, &v00),
    ];
    let w1 = wire![
        builder::line(&v10, &v20),
        builder::line(&v20, &v21),
        builder::line(&v21, &v11),
        e_crease.inverse(),
    ];
    let f0 = builder::try_attach_plane(&[w0]).expect("v-bracket arm 0");
    let f1 = builder::try_attach_plane(&[w1]).expect("v-bracket arm 1");
    TShell::from(vec![f0, f1])
}

/// Builds a 3-face bent flange (plane + cylindrical bend + plane) in XZ
/// extruded along Y. Outward normals point toward the inside of the bend
/// (`+Z` on the base leg).
fn make_bent_flange_shell(leg_x: f64, leg_z: f64, width_y: f64, bend_r: f64) -> TShell {
    let p0 = Point3::new(0.0, 0.0, 0.0);
    let p1 = Point3::new(leg_x, 0.0, 0.0);
    let p_mid = Point3::new(
        leg_x + bend_r * (FRAC_PI_2 * 0.5).sin(),
        0.0,
        bend_r * (1.0 - (FRAC_PI_2 * 0.5).cos()),
    );
    let p2 = Point3::new(leg_x + bend_r, 0.0, bend_r);
    let p3 = Point3::new(leg_x + bend_r, 0.0, bend_r + leg_z);
    let v0 = builder::vertex(p0);
    let v1 = builder::vertex(p1);
    let v2 = builder::vertex(p2);
    let v3 = builder::vertex(p3);
    let profile_wire: TWire = wire![
        builder::line(&v0, &v1),
        builder::circle_arc(&v1, &v2, p_mid),
        builder::line(&v2, &v3),
    ];
    builder::extrude(&profile_wire, Vector3::unit_y() * width_y)
}

/// Builds a circular cup / pan open shell: flat circular disk + 90-deg toroidal
/// knuckle bend + open cylindrical wall, with outward normal pointing downward/outward.
fn make_cup_pan_shell(flat_r: f64, bend_r: f64, wall_h: f64) -> TShell {
    let origin = Point3::origin();
    let axis = Vector3::unit_z();
    let p0 = Point3::new(flat_r, 0.0, 0.0);
    let p1 = Point3::new(flat_r + bend_r, 0.0, bend_r);
    let p2 = Point3::new(flat_r + bend_r, 0.0, bend_r + wall_h);

    let bot_circle = primitive::circle(p0, origin, axis, 4);
    let bot_plane = Plane::new(
        origin,
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
    );
    let bot_face = Face::new_unchecked(vec![bot_circle.inverse()], bot_plane.into());

    let bend_top_circle = primitive::circle(p1, Point3::new(0.0, 0.0, bend_r), axis, 4);
    let wall_top_circle = primitive::circle(p2, Point3::new(0.0, 0.0, bend_r + wall_h), axis, 4);

    let torus = Torus::new(Point3::new(0.0, 0.0, bend_r), flat_r, bend_r);
    let torus_surf: Surface = Surface::ToroidalSurface(Processor::new(torus));
    let mut bend_faces = Vec::with_capacity(4);
    let mut wall_faces = Vec::with_capacity(4);
    let bot_edges: Vec<Edge> = bot_circle.edge_iter().cloned().collect();
    let mid_edges: Vec<Edge> = bend_top_circle.edge_iter().cloned().collect();
    let top_edges: Vec<Edge> = wall_top_circle.edge_iter().cloned().collect();

    let mut bend_meridians = Vec::with_capacity(4);
    let mut wall_meridians = Vec::with_capacity(4);
    for i in 0..4 {
        let theta = FRAC_PI_2 * (i as f64);
        let dir = Vector3::new(theta.cos(), theta.sin(), 0.0);
        let mid_pt = Point3::from_vec(
            dir * (flat_r + bend_r * (FRAC_PI_2 * 0.5).sin())
                + Vector3::unit_z() * (bend_r * (1.0 - (FRAC_PI_2 * 0.5).cos())),
        );
        let v_bot = bot_edges[i].front();
        let v_mid = mid_edges[i].front();
        let v_top = top_edges[i].front();
        bend_meridians.push(builder::circle_arc(v_bot, v_mid, mid_pt));
        wall_meridians.push(builder::line(v_mid, v_top));
    }

    let cyl_profile: Curve = Line(p2, p1).into();
    let cyl_rev = RevolutionSurface::by_revolution(cyl_profile, origin, axis);
    let cyl_surf: Surface = Surface::RevolutionSurface(Processor::new(cyl_rev));

    for i in 0..4 {
        let next = (i + 1) % 4;
        let b_wire = wire![
            bot_edges[i].clone(),
            bend_meridians[next].clone(),
            mid_edges[i].inverse(),
            bend_meridians[i].inverse(),
        ];
        bend_faces.push(Face::new_unchecked(vec![b_wire], torus_surf.clone()));

        let w_wire = wire![
            mid_edges[i].clone(),
            wall_meridians[next].clone(),
            top_edges[i].inverse(),
            wall_meridians[i].inverse(),
        ];
        wall_faces.push(Face::new_unchecked(vec![w_wire], cyl_surf.clone()));
    }

    let mut all = vec![bot_face];
    all.extend(bend_faces);
    all.extend(wall_faces);
    TShell::from(all)
}

#[test]
fn cone_frustum_thicken_exact_1e9() {
    let cases = [
        ("narrow_5_2_4", 5.0_f64, 2.0_f64, 4.0_f64, 1.0_f64),
        ("narrow_8_3_6", 8.0, 3.0, 6.0, 1.25),
        ("widen_4_7_5", 4.0, 7.0, 5.0, 0.8),
    ];
    for &(label, r0, r1, h, t) in &cases {
        let cone_solid: TSolid = primitive::cone(Point3::origin(), Vector3::unit_z(), r0, r1, h);
        let cone_face = cone_solid
            .face_iter()
            .find(|f| !matches!(f.surface(), Surface::Plane(_)))
            .expect("conical face")
            .clone();
        let slant = (h * h + (r0 - r1) * (r0 - r1)).sqrt();
        let cos_a = h / slant;
        let expected_cone_half = ((r0 - r1).abs() / slant).atan2(cos_a);
        let expected_rim_half = FRAC_PI_2 - expected_cone_half;

        for (side_name, side, d_in, d_out) in [
            ("outward", OffsetSide::Outward, 0.0, t),
            ("inward", OffsetSide::Inward, -t, 0.0),
            ("centered", OffsetSide::Centered, -0.5 * t, 0.5 * t),
        ] {
            let tag = format!("{label}_{side_name}");
            let solid = thicken_surface(&cone_face, t, side)
                .unwrap_or_else(|e| panic!("{tag}: thicken_surface failed: {e}"));
            let _vol = assert_strict_sealed_manifold(&tag, &solid, r0.max(r1), 5.0e-3);

            let mut cone_faces = 0usize;
            let mut rim_cones = 0usize;
            for face in solid.face_iter() {
                if let Some(AnalyticSurfaceKind::Conical(cone)) = face_analytic_carrier(face) {
                    let ha = cone.half_angle();
                    if (ha - expected_cone_half).abs() < 1.0e-9 {
                        cone_faces += 1;
                    } else {
                        assert!(
                            (ha - expected_rim_half).abs() < 1.0e-12,
                            "{tag}: rim cone half-angle {ha} != orthogonal {expected_rim_half}"
                        );
                        rim_cones += 1;
                    }
                }
            }
            assert_eq!(cone_faces, 2, "{tag}: expected 2 lateral cone faces");
            assert!(
                rim_cones >= 4,
                "{tag}: expected >= 4 orthogonal rim cone faces, got {rim_cones}"
            );

            let r_avg_out = r0 + r1 + 2.0 * d_out * cos_a;
            let r_avg_in = r0 + r1 + 2.0 * d_in * cos_a;
            let expected_vol = PI * slant * 0.5 * (d_out - d_in) * (r_avg_out + r_avg_in);
            let fine_vol = merged_polygon(&solid, 5.0e-5).volume();
            let rel_fine = (fine_vol - expected_vol).abs() / expected_vol;
            assert!(
                rel_fine < 1.5e-5,
                "{tag}: fine vol {fine_vol:.9} vs analytic {expected_vol:.9} (rel={rel_fine:.3e})"
            );

            let mut lateral_radii: Vec<(f64, f64)> = Vec::new();
            for face in solid.face_iter() {
                if let Some(AnalyticSurfaceKind::Conical(cone)) = face_analytic_carrier(face)
                    && (cone.half_angle() - expected_cone_half).abs() < 1.0e-9
                {
                    let mut rs: Vec<f64> = face
                        .vertex_iter()
                        .map(|v| {
                            let d = v.point() - cone.apex();
                            let axial = d.dot(cone.axis());
                            (d - cone.axis() * axial).magnitude()
                        })
                        .collect();
                    rs.sort_by(f64::total_cmp);
                    lateral_radii.push((*rs.first().unwrap(), *rs.last().unwrap()));
                }
            }
            assert_eq!(lateral_radii.len(), 2);
            lateral_radii.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (in_min, in_max) = lateral_radii[0];
            let (out_min, out_max) = lateral_radii[1];
            let exact_thick = ((out_min - in_min) / cos_a + (out_max - in_max) / cos_a) * 0.5;
            let analytic_brep_vol =
                PI * slant * exact_thick * 0.5 * (in_min + in_max + out_min + out_max);
            let rel_exact = (analytic_brep_vol - expected_vol).abs() / expected_vol;
            assert!(
                rel_exact < 1.0e-9,
                "{tag}: analytic B-rep vol {analytic_brep_vol:.12} vs {expected_vol:.12} (rel={rel_exact:.3e})"
            );
        }
    }

    let base_cone: TSolid = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 2.0, 4.0);
    let base_face = base_cone
        .face_iter()
        .find(|f| !matches!(f.surface(), Surface::Plane(_)))
        .expect("conical face")
        .clone();
    let slant = (16.0_f64 + 9.0).sqrt();
    let cos_a = 4.0 / slant;
    let base_expected = PI * slant * 1.0 * (5.0 + 2.0 + 1.0 * cos_a);

    let se3_face = transform_face(
        &base_face,
        off_axis_se3(Vector3::new(35.0, -20.0, 12.0), 0.77),
    );
    let se3_solid = thicken_surface(&se3_face, 1.0, OffsetSide::Outward).expect("se3 cone");
    let se3_vol = assert_strict_sealed_manifold("se3_cone", &se3_solid, 5.0, 1.0e-3);
    assert!((se3_vol - base_expected).abs() / base_expected < 5.0e-4);

    for scale in [0.01_f64, 1.0, 100.0] {
        let scaled_face = transform_face(&base_face, Matrix4::from_scale(scale));
        let scaled_solid = thicken_surface(&scaled_face, scale, OffsetSide::Outward)
            .unwrap_or_else(|e| panic!("scale {scale} cone failed: {e}"));
        let vol = assert_strict_sealed_manifold(
            &format!("scale_{scale}_cone"),
            &scaled_solid,
            5.0 * scale,
            1.0e-3 * scale,
        );
        let exp = base_expected * scale.powi(3);
        assert!((vol - exp).abs() / exp < 5.0e-4);
    }
}

#[test]
fn open_box_and_v_bracket_thicken_sharp_and_round() {
    let box_shell = make_open_box_shell(20.0, 16.0, 10.0);
    for (label, d_pos, d_neg, mode) in [
        ("open_box_sharp_out", 1.5, 0.0, JoinMode::Sharp),
        ("open_box_sharp_in", 0.0, 1.5, JoinMode::Sharp),
        ("open_box_sharp_both", 1.0, 0.75, JoinMode::Sharp),
        ("open_box_round_out", 1.5, 0.0, JoinMode::Round),
        ("open_box_round_both", 1.2, 0.6, JoinMode::Round),
    ] {
        let solid = thicken_shell(&box_shell, d_pos, d_neg, mode)
            .unwrap_or_else(|e| panic!("{label} failed: {e}"));
        let vol = assert_strict_sealed_manifold(label, &solid, 20.0, 0.02);
        assert!(vol > 0.0, "{label}: positive volume expected");
        if matches!(mode, JoinMode::Sharp) {
            let outer_vol = (20.0 + 2.0 * d_pos) * (16.0 + 2.0 * d_pos) * (10.0 + d_pos);
            let inner_vol = (20.0 - 2.0 * d_neg) * (16.0 - 2.0 * d_neg) * (10.0 - d_neg);
            let exp = outer_vol - inner_vol;
            assert!(
                (vol - exp).abs() / exp < 1.0e-3,
                "{label}: vol={vol} vs exp={exp}"
            );
        }
    }

    for (angle_name, angle) in [
        ("60deg", PI / 3.0),
        ("90deg", FRAC_PI_2),
        ("120deg", 2.0 * PI / 3.0),
    ] {
        let v_shell = make_v_bracket_shell(12.0, 10.0, angle);
        for (mode_name, mode) in [("sharp", JoinMode::Sharp), ("round", JoinMode::Round)] {
            let tag = format!("v_bracket_{angle_name}_{mode_name}");
            let solid = thicken_shell(&v_shell, 1.2, 0.8, mode)
                .unwrap_or_else(|e| panic!("{tag} failed: {e}"));
            let vol = assert_strict_sealed_manifold(&tag, &solid, 15.0, 0.01);
            assert!(vol > 100.0, "{tag}: unexpected small volume {vol}");
        }
    }

    let angle_bracket = make_bent_flange_shell(10.0, 12.0, 14.0, 3.0);
    for (mode_name, mode) in [("sharp", JoinMode::Sharp), ("round", JoinMode::Round)] {
        let tag = format!("angle_bracket_{mode_name}");
        let solid = thicken_shell(&angle_bracket, 0.8, 0.7, mode)
            .unwrap_or_else(|e| panic!("{tag} failed: {e}"));
        let vol = assert_strict_sealed_manifold(&tag, &solid, 15.0, 0.01);
        assert!(vol > 200.0, "{tag}: unexpected small volume {vol}");
    }

    let se3_box = transform_shell(
        &box_shell,
        off_axis_se3(Vector3::new(-30.0, 40.0, 15.0), 0.91),
    );
    let se3_round = thicken_shell(&se3_box, 1.5, 0.5, JoinMode::Round).expect("se3 round box");
    let base_round = thicken_shell(&box_shell, 1.5, 0.5, JoinMode::Round).expect("base round box");
    let se3_vol = assert_strict_sealed_manifold("se3_open_box_round", &se3_round, 20.0, 0.02);
    let base_vol = assert_strict_sealed_manifold("base_open_box_round", &base_round, 20.0, 0.02);
    assert!((se3_vol - base_vol).abs() / base_vol < 5.0e-3);

    for scale in [0.01_f64, 1.0, 100.0] {
        let scaled_box = transform_shell(&box_shell, Matrix4::from_scale(scale));
        let solid = thicken_shell(&scaled_box, 1.5 * scale, 0.5 * scale, JoinMode::Round)
            .unwrap_or_else(|e| panic!("scale {scale} open_box round failed: {e}"));
        let vol = assert_strict_sealed_manifold(
            &format!("scale_{scale}_open_box_round"),
            &solid,
            20.0 * scale,
            0.02 * scale,
        );
        let exp = base_vol * scale.powi(3);
        assert!((vol - exp).abs() / exp < 5.0e-3);
    }
}

#[test]
fn bent_flange_past_its_bend_vanished_collapse() {
    // 1. Bent flange thickened past its bend radius (1.5x, 2x, 3x) on the
    // concave side (+d_pos for natural normal, and -d_neg for inverted shell).
    let bend_r = 2.0_f64;
    let flange = make_bent_flange_shell(12.0, 14.0, 10.0, bend_r);
    for (tag, d_pos, d_neg) in [
        ("bent_flange_1_5x_pos", 3.0, 0.0),
        ("bent_flange_2_0x_pos", 4.0, 1.0),
        ("bent_flange_3_0x_pos", 6.0, 0.5),
    ] {
        let solid = thicken_shell(&flange, d_pos, d_neg, JoinMode::Sharp)
            .unwrap_or_else(|e| panic!("{tag} failed: {e}"));
        let vol = assert_strict_sealed_manifold(tag, &solid, 16.0, 0.01);
        assert!(vol > 100.0, "{tag}: expected positive volume, got {vol}");
        let cyl_count = solid
            .face_iter()
            .filter(|f| {
                matches!(
                    face_analytic_carrier(f),
                    Some(AnalyticSurfaceKind::Cylindrical(_))
                )
            })
            .count();
        assert_eq!(
            cyl_count, 1,
            "{tag}: inner bend must vanish leaving only 1 outer cylinder, got {cyl_count}"
        );
    }
    let mut flange_inv = flange.clone();
    flange_inv.invert();
    let solid_inv = thicken_shell(&flange_inv, 0.5, 6.0, JoinMode::Sharp).expect("inv flange 3x");
    let inv_vol = assert_strict_sealed_manifold("bent_flange_3_0x_neg", &solid_inv, 16.0, 0.01);
    assert!(inv_vol > 100.0);

    // 2. Cup / pan thickened past its toroidal knuckle bend (including 3x bend!).
    let pan_bend = 2.0_f64;
    let pan = make_cup_pan_shell(16.0, pan_bend, 12.0);
    for (tag, d_pos, d_neg) in [
        ("cup_past_bend_1_5x", 0.0, 3.0),
        ("pan_three_times_bend_3_0x", 0.5, 6.0),
    ] {
        let solid = thicken_shell(&pan, d_pos, d_neg, JoinMode::Sharp)
            .unwrap_or_else(|e| panic!("{tag} failed: {e}"));
        let vol = assert_strict_sealed_manifold(tag, &solid, 36.0, 0.05);
        assert!(
            vol > 1000.0,
            "{tag}: expected positive pan volume, got {vol}"
        );
        let torus_count = solid
            .face_iter()
            .filter(|f| {
                matches!(
                    face_analytic_carrier(f),
                    Some(AnalyticSurfaceKind::Toroidal(_))
                )
            })
            .count();
        assert_eq!(
            torus_count, 4,
            "{tag}: inner torus knuckle must vanish leaving only 4 outer torus patches, got {torus_count}"
        );
    }

    // 3. SE(3) off-axis (1, 2, 3) and multiscale 0.01x / 1x / 100x on collapsed bend.
    let se3_flange = transform_shell(&flange, off_axis_se3(Vector3::new(20.0, -30.0, 5.0), 0.65));
    let se3_solid = thicken_shell(&se3_flange, 6.0, 0.5, JoinMode::Sharp).expect("se3 flange 3x");
    let base_solid = thicken_shell(&flange, 6.0, 0.5, JoinMode::Sharp).expect("base flange 3x");
    let se3_vol = assert_strict_sealed_manifold("se3_bent_flange_3x", &se3_solid, 16.0, 0.01);
    let base_vol = assert_strict_sealed_manifold("base_bent_flange_3x", &base_solid, 16.0, 0.01);
    assert!((se3_vol - base_vol).abs() / base_vol < 5.0e-3);

    for scale in [0.01_f64, 1.0, 100.0] {
        let scaled_flange = transform_shell(&flange, Matrix4::from_scale(scale));
        let solid = thicken_shell(&scaled_flange, 6.0 * scale, 0.5 * scale, JoinMode::Sharp)
            .unwrap_or_else(|e| panic!("scale {scale} flange 3x failed: {e}"));
        let vol = assert_strict_sealed_manifold(
            &format!("scale_{scale}_bent_flange_3x"),
            &solid,
            16.0 * scale,
            0.01 * scale,
        );
        let exp = base_vol * scale.powi(3);
        assert!((vol - exp).abs() / exp < 5.0e-3);
    }
}

#[test]
fn closed_void_shell_large_curved_solid() {
    let cases = [
        (
            "r500_cap_hole005_t01",
            500.0_f64,
            2.5e-4_f64,
            0.05_f64,
            2.0_f64,
            0.1_f64,
        ),
        ("r50_blind_hole5_t2", 50.0, 1.0, 5.0, 49.0, 2.0),
        ("r200_blind_hole8_t3", 200.0, 2.0, 8.0, 198.0, 3.0),
    ];
    for (label, radius, cap_h, hole_r, hole_depth, thickness) in cases {
        let z0 = radius - cap_h;
        let ball: TSolid = primitive::sphere(Point3::origin(), radius);
        let clip_mat = Matrix4::from_translation(Vector3::new(0.0, 0.0, -z0));
        let clipped = clip_half_space_z(&ball, clip_mat, false, (radius * 2.0e-8).max(1.0e-5))
            .unwrap_or_else(|e| panic!("{label}: clip failed: {e}"));
        let hole: TSolid = primitive::cone(
            Point3::new(0.0, 0.0, z0 - hole_depth),
            Vector3::unit_z(),
            hole_r,
            hole_r,
            hole_depth + 2.0,
        );
        let cut = difference(&clipped, &hole, (hole_r * 1.0e-4).max(1.0e-5))
            .unwrap_or_else(|e| panic!("{label}: hole cut failed: {e}"));
        let hollowed = shell_solid_closed_void(&cut, thickness)
            .unwrap_or_else(|e| panic!("{label}: closed_void failed: {e}"));
        assert_eq!(
            hollowed.boundaries().len(),
            2,
            "{label}: expected 2 nested shells"
        );
        let mesh_tol = (radius * 2.0e-3).min(thickness * 0.25).max(1.0e-4);
        let vol = assert_strict_sealed_manifold(label, &hollowed, radius, mesh_tol);
        assert!(vol > 0.0, "{label}: volume must be positive");
    }

    let ball500: TSolid = primitive::sphere(Point3::origin(), 500.0);
    let clipped500 = clip_half_space_z(
        &ball500,
        Matrix4::from_translation(Vector3::new(0.0, 0.0, -(500.0 - 2.5e-4))),
        false,
        1.0e-5,
    )
    .expect("clip 500");
    let small_hole: TSolid = primitive::cone(
        Point3::new(0.0, 0.0, 497.99975),
        Vector3::unit_z(),
        0.05,
        0.05,
        4.0,
    );
    let cut_small = difference(&clipped500, &small_hole, 1.0e-5).expect("small hole");
    let overflow = shell_solid_closed_void(&cut_small, 2.0);
    assert!(
        matches!(overflow, Err(ShellError::WallTooThick)),
        "expected ShellError::WallTooThick on overflowing cap hole, got {overflow:?}"
    );

    let ball50: TSolid = primitive::sphere(Point3::origin(), 50.0);
    let drilled = drill_hole_to_next_face(
        &ball50,
        Point3::new(0.0, 0.0, 60.0),
        -Vector3::unit_z(),
        4.0,
    )
    .expect("drill through sphere via SSOT solid_surface_bounds");
    let drilled_hollow =
        shell_solid_closed_void(&drilled, 2.0).expect("closed_void drilled sphere");
    assert_eq!(drilled_hollow.boundaries().len(), 2);

    let cut50 = {
        let z0 = 49.0;
        let clipped = clip_half_space_z(
            &ball50,
            Matrix4::from_translation(Vector3::new(0.0, 0.0, -z0)),
            false,
            1.0e-4,
        )
        .expect("clip 50");
        let hole: TSolid = primitive::cone(
            Point3::new(0.0, 0.0, 0.0),
            Vector3::unit_z(),
            5.0,
            5.0,
            52.0,
        );
        difference(&clipped, &hole, 1.0e-3).expect("hole 50")
    };
    let base_hollow = shell_solid_closed_void(&cut50, 2.0).expect("base cut50 closed_void");
    let base_vol = assert_strict_sealed_manifold("base_cut50_void", &base_hollow, 50.0, 0.1);

    let se3_cut50 = transform_solid(&cut50, off_axis_se3(Vector3::new(40.0, -60.0, 25.0), 0.72));
    let se3_hollow = shell_solid_closed_void(&se3_cut50, 2.0).expect("se3 cut50 closed_void");
    let se3_vol = assert_strict_sealed_manifold("se3_cut50_void", &se3_hollow, 50.0, 0.1);
    assert!((se3_vol - base_vol).abs() / base_vol < 5.0e-3);

    for scale in [0.01_f64, 1.0, 100.0] {
        let scaled_cut = transform_solid(&cut50, Matrix4::from_scale(scale));
        let hollow = shell_solid_closed_void(&scaled_cut, 2.0 * scale)
            .unwrap_or_else(|e| panic!("scale {scale} cut50 closed_void failed: {e}"));
        let vol = assert_strict_sealed_manifold(
            &format!("scale_{scale}_cut50_void"),
            &hollow,
            50.0 * scale,
            0.1 * scale,
        );
        let exp = base_vol * scale.powi(3);
        assert!((vol - exp).abs() / exp < 5.0e-3);
    }
}

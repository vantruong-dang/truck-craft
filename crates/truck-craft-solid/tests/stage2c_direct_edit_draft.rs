//! Integration tests for Stage 2C-2: Direct B-Rep Editing (`delete_faces`,
//! `push_pull_face`, `move_faces`) and General `draft_faces`.

use std::collections::HashMap;
use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{delete_faces, difference, draft_faces, move_faces, push_pull_face};
use truck_craft_topology::shell::ShellCondition;
use truck_craft_topology::{FaceId, Solid as TopologySolid};

type TSolid = truck_craft_modeling::Solid;
type TFaceId = FaceId<Surface>;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylinder_along(origin: Point3, axis: Vector3, radius: f64, height: f64) -> TSolid {
    let u = axis.normalize();
    let ref_v = if u.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial = ref_v.cross(u).normalize();
    let rim: Wire = primitive::circle(origin + radial * radius, origin, u, 4);
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, u * height)
}

fn box_with_window_hole(outer: [f64; 6], window: [f64; 4]) -> TSolid {
    let [x0, x1, y0, y1, z0, z1] = outer;
    let [wx0, wx1, wz0, wz1] = window;
    // Build a block extruded along +Y with a rectangular window hole through Y.
    // Outer wire is CCW when viewed from +Y (normal = +Y); inner wire is CW.
    let v0 = builder::vertex(Point3::new(x0, y0, z0));
    let v1 = builder::vertex(Point3::new(x0, y0, z1));
    let v2 = builder::vertex(Point3::new(x1, y0, z1));
    let v3 = builder::vertex(Point3::new(x1, y0, z0));
    let outer = Wire::from(vec![
        builder::line(&v0, &v1),
        builder::line(&v1, &v2),
        builder::line(&v2, &v3),
        builder::line(&v3, &v0),
    ]);
    let w0 = builder::vertex(Point3::new(wx0, y0, wz0));
    let w1 = builder::vertex(Point3::new(wx1, y0, wz0));
    let w2 = builder::vertex(Point3::new(wx1, y0, wz1));
    let w3 = builder::vertex(Point3::new(wx0, y0, wz1));
    let inner = Wire::from(vec![
        builder::line(&w0, &w1),
        builder::line(&w1, &w2),
        builder::line(&w2, &w3),
        builder::line(&w3, &w0),
    ]);
    let base = builder::try_attach_plane(&[outer, inner]).expect("planar face with window hole");
    builder::extrude(&base, Vector3::new(0.0, y1 - y0, 0.0))
}

fn face_center(face: &Face) -> Point3 {
    let mut sum = Vector3::zero();
    let mut count = 0usize;
    for wire in face.boundaries() {
        for edge in wire.edge_iter() {
            let (t0, t1) = edge.curve().range_tuple();
            sum += edge.curve().subs(0.5 * (t0 + t1)).to_vec();
            count += 1;
        }
    }
    Point3::from_vec(sum / count.max(1) as f64)
}

fn face_outward_normal(face: &Face) -> Option<Vector3> {
    match face_analytic_carrier(face)? {
        AnalyticSurfaceKind::Plane(plane) => {
            let mut n = plane.normal().normalize();
            if !face.orientation() {
                n = -n;
            }
            Some(n)
        }
        _ => None,
    }
}

/// Exact volume and surface area of a solid bounded entirely by planar faces
/// with straight-line edges.
fn exact_polyhedral_volume_area(solid: &TSolid) -> (f64, f64) {
    let mut vol6 = 0.0_f64;
    let mut area = 0.0_f64;
    for shell in solid.boundaries() {
        for face in shell.face_iter() {
            let Some(out_n) = face_outward_normal(face) else {
                panic!("expected planar face for exact polyhedral measurement");
            };
            let ref_pt = face_center(face);
            for wire in face.boundaries() {
                let pts: Vec<Point3> = wire.edge_iter().map(|e| e.front().point()).collect();
                if pts.len() < 3 {
                    continue;
                }
                let mut signed_area2 = Vector3::zero();
                let mut wire_vol6 = 0.0_f64;
                let n = pts.len();
                for i in 0..n {
                    let a = pts[i];
                    let b = pts[(i + 1) % n];
                    // Respect face orientation for signed wire area and volume contribution.
                    signed_area2 += (a - ref_pt).cross(b - ref_pt);
                    wire_vol6 += a.to_vec().dot(b.to_vec().cross(ref_pt.to_vec()));
                }
                if !face.orientation() {
                    signed_area2 = -signed_area2;
                    wire_vol6 = -wire_vol6;
                }
                let signed_wire_area = 0.5 * signed_area2.dot(out_n);
                area += signed_wire_area;
                vol6 += wire_vol6;
            }
        }
    }
    (vol6 / 6.0, area)
}

fn step_roundtrip(solid: &TSolid) -> TSolid {
    let compressed = solid.compress();
    let text = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-stage2c-test".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    let table = Table::from_step(&text).expect("emitted STEP parses");
    let holder = table
        .manifold_solid_brep
        .values()
        .next()
        .expect("emitted STEP contains one solid");
    let compressed_back = table
        .to_compressed_solid(holder)
        .expect("emitted STEP solid compresses");
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> =
        TopologySolid::extract(compressed_back).expect("emitted STEP solid extracts");
    extracted
        .try_mapped(
            |point| Some(*point),
            |curve: &Curve3D| Curve::try_from(curve).ok(),
            |surface: &StepSurface| Surface::try_from(surface).ok(),
        )
        .expect("emitted STEP solid maps to modeling geometry")
}

fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::new();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::new();
    let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
    for tri in mesh.faces().triangle_iter() {
        let ids = tri.map(|v| {
            let p = mesh.positions()[v.pos];
            let k = (bits(p.x), bits(p.y), bits(p.z));
            let next = nodes.len();
            *nodes.entry(k).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let fwd = a < b;
            let key = if fwd { (a, b) } else { (b, a) };
            let entry = edges.entry(key).or_default();
            if fwd {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    let (mut open, mut non_manifold, mut inverted) = (0, 0, 0);
    for &(f, b) in edges.values() {
        let u = f + b;
        if u == 1 {
            open += 1;
        } else if u > 2 {
            non_manifold += 1;
        } else if f != 1 || b != 1 {
            inverted += 1;
        }
    }
    (open, non_manifold, inverted)
}

fn triangle_self_intersections(mesh: &PolygonMesh, tol: f64) -> usize {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::new();
    let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
    let mut tris = Vec::<([usize; 3], [Point3; 3], [f64; 3], [f64; 3])>::new();
    for tri in mesh.faces().triangle_iter() {
        let pts = tri.map(|v| mesh.positions()[v.pos]);
        let ids = tri.map(|v| {
            let p = mesh.positions()[v.pos];
            let k = (bits(p.x), bits(p.y), bits(p.z));
            let next = nodes.len();
            *nodes.entry(k).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        let min = [
            pts[0].x.min(pts[1].x).min(pts[2].x) - tol,
            pts[0].y.min(pts[1].y).min(pts[2].y) - tol,
            pts[0].z.min(pts[1].z).min(pts[2].z) - tol,
        ];
        let max = [
            pts[0].x.max(pts[1].x).max(pts[2].x) + tol,
            pts[0].y.max(pts[1].y).max(pts[2].y) + tol,
            pts[0].z.max(pts[1].z).max(pts[2].z) + tol,
        ];
        tris.push((ids, pts, min, max));
    }

    let seg_tri_intersect = |a: Point3, b: Point3, t: [Point3; 3]| -> bool {
        let d = b - a;
        let e1 = t[1] - t[0];
        let e2 = t[2] - t[0];
        let p = d.cross(e2);
        let det = e1.dot(p);
        if det.abs() <= 1.0e-12 {
            return false;
        }
        let inv = 1.0 / det;
        let s = a - t[0];
        let u = s.dot(p) * inv;
        if u <= 1.0e-6 || u >= 1.0 - 1.0e-6 {
            return false;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv;
        if v <= 1.0e-6 || u + v >= 1.0 - 1.0e-6 {
            return false;
        }
        let w = e2.dot(q) * inv;
        w > 1.0e-6 && w < 1.0 - 1.0e-6
    };

    let mut count = 0usize;
    for i in 0..tris.len() {
        for j in (i + 1)..tris.len() {
            let (id_a, pa, min_a, max_a) = tris[i];
            let (id_b, pb, min_b, max_b) = tris[j];
            if max_a[0] < min_b[0]
                || max_b[0] < min_a[0]
                || max_a[1] < min_b[1]
                || max_b[1] < min_a[1]
                || max_a[2] < min_b[2]
                || max_b[2] < min_a[2]
            {
                continue;
            }
            if id_a.iter().any(|x| id_b.contains(x)) {
                continue;
            }
            let hit = seg_tri_intersect(pa[0], pa[1], pb)
                || seg_tri_intersect(pa[1], pa[2], pb)
                || seg_tri_intersect(pa[2], pa[0], pb)
                || seg_tri_intersect(pb[0], pb[1], pa)
                || seg_tri_intersect(pb[1], pb[2], pa)
                || seg_tri_intersect(pb[2], pb[0], pa);
            if hit {
                count += 1;
            }
        }
    }
    count
}

fn assert_watertight_zero_si(solid: &TSolid, tol: f64) {
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    assert!(solid.is_geometric_consistent());
    let mut poly = solid.triangulation(tol).to_polygon();
    poly.put_together_same_attrs(TOLERANCE * 2.0);
    poly.remove_degenerate_faces();
    let (open, nm, inv) = edge_watertightness(&poly);
    assert_eq!((open, nm, inv), (0, 0, 0), "expected 0/0/0 watertight mesh");
    let si = triangle_self_intersections(&poly, tol * 0.25);
    assert_eq!(si, 0, "expected SI == 0, got {si}");
}

#[test]
fn edit_delete_aslant_through_hole_restores_exact_block() {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let expected_vol = 10.0 * 8.0 * 6.0;
    let axis = Vector3::new(0.25, 0.0, 1.0).normalize();
    let hole_origin = Point3::new(4.2, 4.0, -2.0);
    let hole = cylinder_along(hole_origin, axis, 1.0, 12.0);
    let with_hole = difference(&block, &hole, 0.05).expect("cut aslant through-hole");

    let shell = &with_hole.boundaries()[0];
    let hole_faces: Vec<TFaceId> = shell
        .face_iter()
        .filter(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            )
        })
        .map(|face| face.id())
        .collect();
    assert!(!hole_faces.is_empty(), "expected cylindrical hole faces");

    let restored = delete_faces(&with_hole, &hole_faces).expect("delete aslant through-hole");
    assert_eq!(restored.boundaries()[0].len(), 6);
    assert_watertight_zero_si(&restored, 0.05);

    let (vol, area) = exact_polyhedral_volume_area(&restored);
    assert!(
        (vol - expected_vol).abs() < 1.0e-12,
        "restored volume {vol} != {expected_vol}"
    );
    let expected_area = 2.0 * (10.0 * 8.0 + 10.0 * 6.0 + 8.0 * 6.0);
    assert!(
        (area - expected_area).abs() < 1.0e-12,
        "restored area {area} != {expected_area}"
    );

    let rt = step_roundtrip(&restored);
    assert_eq!(rt.boundaries()[0].len(), 6);
    let (rt_vol, _) = exact_polyhedral_volume_area(&rt);
    assert!(
        (rt_vol - expected_vol).abs() < 1.0e-9,
        "STEP round-trip volume {rt_vol} != {expected_vol}"
    );
}

#[test]
fn edit_delete_subset_of_hole_row() {
    let mut plate = cuboid([0.0, 0.0, 0.0], [30.0, 8.0, 4.0]);
    let centers_x = [4.0, 9.5, 15.0, 20.5, 26.0];
    let radius = 1.25;
    for &cx in &centers_x {
        let cyl = cylinder_along(Point3::new(cx, 4.0, -1.0), Vector3::unit_z(), radius, 6.0);
        plate = difference(&plate, &cyl, 0.05).expect("drill hole in row");
    }

    // Select the 2 middle holes at x = 9.5 and x = 20.5.
    let shell = &plate.boundaries()[0];
    let to_delete: Vec<TFaceId> = shell
        .face_iter()
        .filter(|face| {
            let Some(AnalyticSurfaceKind::Cylindrical(cyl)) = face_analytic_carrier(face) else {
                return false;
            };
            (cyl.origin().x - 9.5).abs() < 0.2 || (cyl.origin().x - 20.5).abs() < 0.2
        })
        .map(|face| face.id())
        .collect();
    assert!(!to_delete.is_empty(), "expected faces for 2 middle holes");

    let edited = delete_faces(&plate, &to_delete).expect("delete 2 middle holes");
    assert_watertight_zero_si(&edited, 0.05);

    // Count remaining distinct cylinder centers (should be 3: x = 4.0, 15.0, 26.0).
    let mut remaining_x: Vec<i64> = edited.boundaries()[0]
        .face_iter()
        .filter_map(|face| match face_analytic_carrier(face) {
            Some(AnalyticSurfaceKind::Cylindrical(cyl)) => {
                Some((cyl.origin().x * 10.0).round() as i64)
            }
            _ => None,
        })
        .collect();
    remaining_x.sort_unstable();
    remaining_x.dedup();
    assert_eq!(
        remaining_x.len(),
        3,
        "expected 3 remaining holes, got {remaining_x:?}"
    );

    let expected_vol = 30.0 * 8.0 * 4.0 - 3.0 * PI * radius * radius * 4.0;
    let mesh_vol = edited.triangulation(0.01).to_polygon().volume();
    assert!(
        (mesh_vol - expected_vol).abs() < 0.15,
        "3-hole volume {mesh_vol} differs too much from {expected_vol}"
    );
}

/// WHAT: Pushes a planar windowed face and moves a cylindrical through-bore
/// across the +X rim of a `10 x 8 x 5` block, producing a closed half-cylinder
/// notch with exact analytic work-material volume.
/// WHY: Moving a bore through a planar rim must convert the hole to a notch
/// while preserving a closed, oriented, geometrically consistent shell whose
/// mesh is watertight with zero self-intersections.
/// ROOT CAUSE: The 2G-2a endpoint refinement ranked within-band candidates by
/// raw `point` proximity alone, retaining an unsnapped point just outside a
/// planar rim tolerance band instead of the boundary-projected candidate.
/// INVARIANT: A within-band endpoint candidate must minimize total geometric
/// correction (distance from the raw SSI point plus world-space trim-boundary
/// violation), with lower trim violation breaking equal-correction ties.
/// GENERALIZATION: GENERAL (applies to all hole-to-notch Boolean conversions).
#[test]
fn edit_push_pull_and_move_bore_through_rim() {
    // Part 1: push-pull planar face that contains the internal rectangular window hole.
    let window_block = box_with_window_hole([0.0, 10.0, 0.0, 6.0, 0.0, 8.0], [3.0, 7.0, 2.0, 6.0]);
    let front_y_face = window_block.boundaries()[0]
        .face_iter()
        .find(|face| face.boundaries().len() == 2 && face_center(face).y > 5.5)
        .expect("front +Y face with window hole")
        .id();
    let pulled = push_pull_face(&window_block, front_y_face, 3.0).expect("push-pull +Y face");
    assert_watertight_zero_si(&pulled, 0.05);
    let (pulled_vol, _) = exact_polyhedral_volume_area(&pulled);
    let expected_pulled_vol = 10.0 * 9.0 * 8.0 - 4.0 * 9.0 * 4.0;
    assert!(
        (pulled_vol - expected_pulled_vol).abs() < 1.0e-12,
        "pulled volume {pulled_vol} != {expected_pulled_vol}"
    );

    // Part 2: move cylindrical bore right through the +X rim to form a notch.
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 5.0]);
    let radius = 1.5;
    let cyl = cylinder_along(Point3::new(5.0, 4.0, -1.0), Vector3::unit_z(), radius, 7.0);
    let with_bore = difference(&block, &cyl, 0.05).expect("cut bore");
    let bore_faces: Vec<TFaceId> = with_bore.boundaries()[0]
        .face_iter()
        .filter(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            )
        })
        .map(|face| face.id())
        .collect();
    assert!(!bore_faces.is_empty());

    // Shift bore center from x=5.0 to x=10.0 (half-cylinder notch in +X face).
    let notched = move_faces(&with_bore, &bore_faces, Vector3::new(5.0, 0.0, 0.0))
        .expect("move bore through rim");
    assert_watertight_zero_si(&notched, 0.05);
    let expected_notch_vol = 10.0 * 8.0 * 5.0 - 0.5 * PI * radius * radius * 5.0;
    let notch_vol = notched.triangulation(0.01).to_polygon().volume();
    assert!(
        (notch_vol - expected_notch_vol).abs() < 0.2,
        "notch volume {notch_vol} differs too much from {expected_notch_vol}"
    );
}

/// WHAT: Moves a cylindrical through-bore across a planar rim for three
/// penetration depths (`25%`, `50%`, `75%` of radius), two SE(3) placements
/// (canonical and rotated about `(1, 2, 3)` with an offset translation), and
/// three scales (`0.01x`, `1x`, `100x`), producing closed notched blocks.
/// WHY: Guards the hole-to-notch conversion invariant against regressions in
/// endpoint trim ranking across arbitrary rigid motion and model scale.
/// ROOT CAUSE: Ranking within-tolerance endpoint candidates by raw proximity
/// ignored trim-boundary violation, leaving the shell open on a planar rim.
/// INVARIANT: The notched solid is closed, geometrically consistent, has a
/// `0/0/0` watertight mesh with `SI == 0`, and its volume matches the analytic
/// block-minus-circular-segment volume to better than `1e-6` relative error.
/// GENERALIZATION: GENERAL (parameter depth, SE(3) pose, and scale invariant).
#[test]
fn move_bore_through_rim_generalized_3axis() {
    let placements = [
        ("canonical", Matrix4::identity()),
        (
            "se3_rotated_translated",
            Matrix4::from_translation(Vector3::new(3.5, -2.25, 1.75))
                * Matrix4::from_axis_angle(Vector3::new(1.0, 2.0, 3.0).normalize(), Rad(0.73)),
        ),
    ];
    for (placement_label, rotation) in placements {
        for scale in [0.01_f64, 1.0, 100.0] {
            for penetration_fraction in [0.25_f64, 0.5, 0.75] {
                let matrix = rotation * Matrix4::from_scale(scale);
                let label =
                    format!("{placement_label}_scale{scale}_penetration{penetration_fraction}");
                let radius = 1.5;
                let penetration = penetration_fraction * radius;
                let block_local = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 5.0]);
                let cylinder_local =
                    cylinder_along(Point3::new(5.0, 4.0, -1.0), Vector3::unit_z(), radius, 7.0);
                let with_bore_local =
                    difference(&block_local, &cylinder_local, 0.05).expect("cut bore");
                let with_bore = builder::transformed(&with_bore_local, matrix);
                let bore_faces: Vec<TFaceId> = with_bore.boundaries()[0]
                    .face_iter()
                    .filter(|face| {
                        matches!(
                            face_analytic_carrier(face),
                            Some(AnalyticSurfaceKind::Cylindrical(_))
                        )
                    })
                    .map(|face| face.id())
                    .collect();
                assert!(!bore_faces.is_empty(), "{label}: no cylindrical bore faces");
                let local_delta = Vector3::new(5.0 + radius - penetration, 0.0, 0.0);
                let delta = matrix.transform_vector(local_delta);
                let notched = move_faces(&with_bore, &bore_faces, delta)
                    .unwrap_or_else(|error| panic!("{label}: move bore failed: {error}"));
                assert_watertight_zero_si(&notched, 0.05 * scale);
                let chord_distance = radius - penetration;
                let segment_area = radius * radius * (chord_distance / radius).acos()
                    - chord_distance * (radius * radius - chord_distance * chord_distance).sqrt();
                let expected_local_volume = 10.0 * 8.0 * 5.0 - segment_area * 5.0;
                let inverse = matrix
                    .invert()
                    .unwrap_or_else(|| panic!("{label}: placement matrix must be invertible"));
                let normalized_notched = builder::transformed(&notched, inverse);
                let measured_volume = normalized_notched
                    .triangulation(1.0e-5)
                    .to_polygon()
                    .volume();
                let relative_error = (measured_volume - expected_local_volume).abs()
                    / expected_local_volume.max(1.0e-12);
                assert!(
                    relative_error < 1.0e-6,
                    "{label}: volume {measured_volume} vs analytic {expected_local_volume} \
                     (relative error {relative_error:e})"
                );
            }
        }
    }
}

#[test]
fn draft_box_all_four_sides_and_partial_sides() {
    let w = 10.0_f64;
    let d = 8.0_f64;
    let h = 6.0_f64;
    let z_neutral = 2.0_f64;
    let angle = 5.0_f64.to_radians();
    let tan_a = angle.tan();
    let box_solid = cuboid([0.0, 0.0, 0.0], [w, d, h]);
    let neutral_plane = Plane::new(
        Point3::new(0.0, 0.0, z_neutral),
        Point3::new(1.0, 0.0, z_neutral),
        Point3::new(0.0, 1.0, z_neutral),
    );
    let pull_dir = Vector3::unit_z();

    let side_faces: Vec<TFaceId> = box_solid.boundaries()[0]
        .face_iter()
        .filter(|face| face_outward_normal(face).is_some_and(|n| n.z.abs() < 0.1))
        .map(|face| face.id())
        .collect();
    assert_eq!(side_faces.len(), 4);

    // 4/4 drafted sides -> exact rectangular frustum.
    let drafted4 = draft_faces(&box_solid, &side_faces, pull_dir, neutral_plane, angle)
        .expect("draft 4 sides");
    assert_watertight_zero_si(&drafted4, 0.05);

    let dx_bot = z_neutral * tan_a;
    let dx_top = -(h - z_neutral) * tan_a;
    let w_bot = w + 2.0 * dx_bot;
    let d_bot = d + 2.0 * dx_bot;
    let w_top = w + 2.0 * dx_top;
    let d_top = d + 2.0 * dx_top;
    let a_bot = w_bot * d_bot;
    let a_top = w_top * d_top;
    // Exact volume of a frustum with linear cross-section width/depth:
    // integral_0^h (w_bot + (w_top - w_bot) t/h)(d_bot + (d_top - d_bot) t/h) dt.
    let expected_vol4 =
        (h / 6.0) * (2.0 * w_bot * d_bot + w_bot * d_top + w_top * d_bot + 2.0 * w_top * d_top);
    let slant = h / angle.cos();
    let expected_area4 =
        a_bot + a_top + 2.0 * 0.5 * (w_bot + w_top) * slant + 2.0 * 0.5 * (d_bot + d_top) * slant;
    let (vol4, area4) = exact_polyhedral_volume_area(&drafted4);
    assert!(
        (vol4 - expected_vol4).abs() < 1.0e-12,
        "draft4 volume {vol4} != {expected_vol4}"
    );
    assert!(
        (area4 - expected_area4).abs() < 1.0e-12,
        "draft4 area {area4} != {expected_area4}"
    );

    let rt4 = step_roundtrip(&drafted4);
    let (rt4_vol, rt4_area) = exact_polyhedral_volume_area(&rt4);
    assert!((rt4_vol - expected_vol4).abs() < 1.0e-9);
    assert!((rt4_area - expected_area4).abs() < 1.0e-9);

    // 2/4 drafted sides (the two X-facing sides: +X and -X).
    let two_sides: Vec<TFaceId> = box_solid.boundaries()[0]
        .face_iter()
        .filter(|face| face_outward_normal(face).is_some_and(|n| n.x.abs() > 0.9))
        .map(|face| face.id())
        .collect();
    assert_eq!(two_sides.len(), 2);
    let drafted2 =
        draft_faces(&box_solid, &two_sides, pull_dir, neutral_plane, angle).expect("draft 2 sides");
    assert_watertight_zero_si(&drafted2, 0.05);
    let expected_vol2 = 0.5 * (w_bot + w_top) * d * h;
    let expected_area2 = (w_bot + w_top) * d + 2.0 * (0.5 * (w_bot + w_top) * h) + 2.0 * d * slant;
    let (vol2, area2) = exact_polyhedral_volume_area(&drafted2);
    assert!(
        (vol2 - expected_vol2).abs() < 1.0e-12,
        "draft2 volume {vol2} != {expected_vol2}"
    );
    assert!(
        (area2 - expected_area2).abs() < 1.0e-12,
        "draft2 area {area2} != {expected_area2}"
    );
}

#[test]
fn direct_edit_and_draft_parallel_bit_exact() {
    let run_once = |threads: usize| -> (u64, u64, u64, u64) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("build rayon pool");
        pool.install(|| {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
            let side_faces: Vec<TFaceId> = block.boundaries()[0]
                .face_iter()
                .filter(|face| face_outward_normal(face).is_some_and(|n| n.z.abs() < 0.1))
                .map(|face| face.id())
                .collect();
            let neutral = Plane::new(
                Point3::new(0.0, 0.0, 2.0),
                Point3::new(1.0, 0.0, 2.0),
                Point3::new(0.0, 1.0, 2.0),
            );
            let drafted = draft_faces(&block, &side_faces, Vector3::unit_z(), neutral, 0.1)
                .expect("draft in pool");
            let (dv, da) = exact_polyhedral_volume_area(&drafted);

            let win = box_with_window_hole([0.0, 10.0, 0.0, 6.0, 0.0, 8.0], [3.0, 7.0, 2.0, 6.0]);
            let front = win.boundaries()[0]
                .face_iter()
                .find(|f| f.boundaries().len() == 2 && face_center(f).y > 5.5)
                .expect("front face with window hole")
                .id();
            let moved = push_pull_face(&win, front, 2.5).expect("push-pull in pool");
            let (mv, ma) = exact_polyhedral_volume_area(&moved);
            (dv.to_bits(), da.to_bits(), mv.to_bits(), ma.to_bits())
        })
    };

    let t1 = run_once(1);
    let t4 = run_once(4);
    assert_eq!(
        t1, t4,
        "expected bit-identical results across threads=1 and threads=4"
    );
}

//! Stage 2G-C1a acceptance tests for the generic feature operators
//! `extrude_up_to_face` and `drill_hole_to_next_face`.

use std::collections::HashMap;
use std::f64::consts::PI;

use truck_craft_core::tolerance::TOLERANCE;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{SolidError, drill_hole_to_next_face, extrude_up_to_face};
use truck_craft_topology::FaceId;
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;
type TFaceId = FaceId<Surface>;

const SIN_30: f64 = 0.5;
const COS_30: f64 = 0.866_025_403_784_438_6;

fn rotation_about_pivot(axis: Vector3, angle: f64, pivot: Point3) -> Matrix4 {
    Matrix4::from_translation(pivot.to_vec())
        * Matrix4::from_axis_angle(axis, Rad(angle))
        * Matrix4::from_translation(-pivot.to_vec())
}

fn se3_matrix() -> Matrix4 {
    let pivot = Point3::new(1.0, 2.0, 3.0);
    let axis = Vector3::new(0.3, -0.5, 0.8).normalize();
    Matrix4::from_translation(Vector3::new(4.5, -2.25, 7.5))
        * rotation_about_pivot(axis, 0.63, pivot)
}

fn scale_matrix(scale: f64) -> Matrix4 {
    Matrix4::from_nonuniform_scale(scale, scale, scale)
}

fn axis_placement(axis: Vector3) -> Matrix4 {
    let z = axis.normalize();
    let helper = if z.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let x = helper.cross(z).normalize();
    let y = z.cross(x).normalize();
    Matrix4::from_cols(
        x.extend(0.0),
        y.extend(0.0),
        z.extend(0.0),
        Vector4::new(0.0, 0.0, 0.0, 1.0),
    )
}

fn polygon_wire(points: &[Point3]) -> Wire {
    let vertices: Vec<Vertex> = points.iter().map(|&point| builder::vertex(point)).collect();
    let edges: Vec<Edge> = (0..vertices.len())
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % vertices.len()]))
        .collect();
    Wire::from(edges)
}

fn polygon_face(points: &[Point3]) -> Face {
    profile::attach_plane_normalized::<Curve, Surface>(vec![polygon_wire(points)])
        .expect("planar polygon face")
}

fn solid_volume(solid: &TSolid, tol: f64) -> f64 {
    solid.triangulation(tol).to_polygon().volume()
}

fn positive_extrusion(points: &[Point3], vector: Vector3) -> TSolid {
    let face = polygon_face(points);
    let mut solid: TSolid = builder::extrude(&face, vector);
    if solid_volume(&solid, 0.05) < 0.0 {
        solid.not();
    }
    solid
}

fn cylinder_along(origin: Point3, axis: Vector3, radius: f64, height: f64) -> TSolid {
    primitive::cone(origin, axis, radius, radius, height)
}

fn cube(min: [f64; 3], max: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylindrical_face_id(solid: &TSolid) -> TFaceId {
    solid
        .face_iter()
        .find(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            )
        })
        .map(Face::id)
        .expect("cylindrical face")
}

fn plane_face_id(solid: &TSolid, origin: Point3, normal: Vector3) -> TFaceId {
    let expected = normal.normalize();
    solid
        .face_iter()
        .find(|face| {
            let Some(AnalyticSurfaceKind::Plane(plane)) = face_analytic_carrier(face) else {
                return false;
            };
            let actual = plane.normal().normalize();
            actual.cross(expected).magnitude() <= 1.0e-6
                && (plane.origin() - origin).dot(expected).abs() <= 1.0e-6
        })
        .map(Face::id)
        .expect("matching plane face")
}

fn welded_polygon(solid: &TSolid, tol: f64) -> PolygonMesh {
    let mut poly = solid.robust_triangulation(tol).to_polygon();
    poly.put_together_same_attrs(TOLERANCE * 2.0);
    poly.remove_degenerate_faces();
    poly
}

fn quantization_step(mesh: &PolygonMesh) -> f64 {
    let positions = mesh.positions();
    if positions.is_empty() {
        return 1.0;
    }
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in positions {
        min[0] = min[0].min(point.x);
        min[1] = min[1].min(point.y);
        min[2] = min[2].min(point.z);
        max[0] = max[0].max(point.x);
        max[1] = max[1].max(point.y);
        max[2] = max[2].max(point.z);
    }
    let extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]);
    (extent * 1.0e-9).max(1.0e-12)
}

fn point_key(point: Point3, step: f64) -> (i64, i64, i64) {
    (
        (point.x / step).round() as i64,
        (point.y / step).round() as i64,
        (point.z / step).round() as i64,
    )
}

fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(i64, i64, i64), usize>::new();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::new();
    let step = quantization_step(mesh);
    for triangle in mesh.faces().triangle_iter() {
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = point_key(point, step);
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

fn triangle_self_intersections(mesh: &PolygonMesh, tol: f64) -> usize {
    let mut nodes = HashMap::<(i64, i64, i64), usize>::new();
    let step = quantization_step(mesh);
    let mut triangles = Vec::<([usize; 3], [Point3; 3], [f64; 3], [f64; 3])>::new();
    for triangle in mesh.faces().triangle_iter() {
        let points = triangle.map(|vertex| mesh.positions()[vertex.pos]);
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = point_key(point, step);
            let next = nodes.len();
            *nodes.entry(key).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        let min = [
            points[0].x.min(points[1].x).min(points[2].x) - tol,
            points[0].y.min(points[1].y).min(points[2].y) - tol,
            points[0].z.min(points[1].z).min(points[2].z) - tol,
        ];
        let max = [
            points[0].x.max(points[1].x).max(points[2].x) + tol,
            points[0].y.max(points[1].y).max(points[2].y) + tol,
            points[0].z.max(points[1].z).max(points[2].z) + tol,
        ];
        triangles.push((ids, points, min, max));
    }
    let segment_hits = |a: Point3, b: Point3, tri: [Point3; 3]| -> bool {
        let direction = b - a;
        let e1 = tri[1] - tri[0];
        let e2 = tri[2] - tri[0];
        let p = direction.cross(e2);
        let det = e1.dot(p);
        let det_scale = e1.magnitude() * e2.magnitude() * direction.magnitude();
        if !det.is_finite() || det_scale <= 0.0 || det.abs() <= 1.0e-12 * det_scale {
            return false;
        }
        let inv = 1.0 / det;
        let s = a - tri[0];
        let u = s.dot(p) * inv;
        if u <= 1.0e-6 || u >= 1.0 - 1.0e-6 {
            return false;
        }
        let q = s.cross(e1);
        let v = direction.dot(q) * inv;
        if v <= 1.0e-6 || u + v >= 1.0 - 1.0e-6 {
            return false;
        }
        let w = e2.dot(q) * inv;
        w > 1.0e-6 && w < 1.0 - 1.0e-6
    };
    let mut count = 0usize;
    for i in 0..triangles.len() {
        for j in (i + 1)..triangles.len() {
            let (ids_a, pa, min_a, max_a) = triangles[i];
            let (ids_b, pb, min_b, max_b) = triangles[j];
            if max_a[0] < min_b[0]
                || max_b[0] < min_a[0]
                || max_a[1] < min_b[1]
                || max_b[1] < min_a[1]
                || max_a[2] < min_b[2]
                || max_b[2] < min_a[2]
            {
                continue;
            }
            if ids_a.iter().any(|id| ids_b.contains(id)) {
                continue;
            }
            let hit = segment_hits(pa[0], pa[1], pb)
                || segment_hits(pa[1], pa[2], pb)
                || segment_hits(pa[2], pa[0], pb)
                || segment_hits(pb[0], pb[1], pa)
                || segment_hits(pb[1], pb[2], pa)
                || segment_hits(pb[2], pb[0], pa);
            if hit {
                count += 1;
            }
        }
    }
    count
}

fn assert_clean_solid(solid: &TSolid, tol: f64, label: &str) -> PolygonMesh {
    for shell in solid.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell must be closed"
        );
    }
    assert!(
        solid.is_geometric_consistent(),
        "{label}: solid must be geometrically consistent"
    );
    let polygon = welded_polygon(solid, tol);
    let (open, non_manifold, inverted) = edge_watertightness(&polygon);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "{label}: mesh not watertight"
    );
    let volume = polygon.volume();
    assert!(
        volume.is_finite() && volume > 0.0,
        "{label}: non-positive volume {volume}"
    );
    let si = triangle_self_intersections(&polygon, tol * 0.25);
    assert_eq!(si, 0, "{label}: expected SI == 0, got {si}");
    polygon
}

fn assert_volume_close(measured: f64, expected: f64, rel_tol: f64, label: &str) {
    let error = (measured - expected).abs();
    let limit = rel_tol * expected.abs().max(1.0e-12);
    assert!(
        error <= limit,
        "{label}: volume {measured:.8} != expected {expected:.8} (err {error:.3e} > {limit:.3e})"
    );
}

fn cylinder_pad_params(radius: f64, half_width: f64, profile_z: f64, length: f64) -> TSolid {
    let profile = [
        Point3::new(-half_width, -half_width, profile_z),
        Point3::new(half_width, -half_width, profile_z),
        Point3::new(half_width, half_width, profile_z),
        Point3::new(-half_width, half_width, profile_z),
    ];
    let face = polygon_face(&profile);
    let target = cylinder_along(
        Point3::new(-0.5 * length, 0.0, 0.0),
        Vector3::unit_x(),
        radius,
        length,
    );
    let target_face = cylindrical_face_id(&target);
    extrude_up_to_face(&face, -Vector3::unit_z(), &target, target_face)
        .unwrap_or_else(|error| panic!("cylindrical pad failed: {error}"))
}

fn cylinder_pad_expected(radius: f64, half_width: f64, profile_z: f64, length: f64) -> f64 {
    let a = half_width;
    let cap_area = a * (radius * radius - a * a).sqrt() + radius * radius * (a / radius).asin();
    PI * radius * radius * length + 2.0 * a * (2.0 * a * profile_z - cap_area)
}

fn wedge_target() -> TSolid {
    let points = [
        Point3::new(-10.0, -10.0, 0.0),
        Point3::new(10.0, -10.0, 0.0),
        Point3::new(10.0, -10.0, 14.0),
        Point3::new(-10.0, -10.0, 10.0),
    ];
    positive_extrusion(&points, Vector3::new(0.0, 20.0, 0.0))
}

fn u_bracket(width: f64, back: f64, lower: f64, gap: f64, upper: f64, length: f64) -> TSolid {
    let top = lower + gap + upper;
    let points = [
        Point3::new(0.0, -0.5 * length, 0.0),
        Point3::new(width, -0.5 * length, 0.0),
        Point3::new(width, -0.5 * length, lower),
        Point3::new(back, -0.5 * length, lower),
        Point3::new(back, -0.5 * length, lower + gap),
        Point3::new(width, -0.5 * length, lower + gap),
        Point3::new(width, -0.5 * length, top),
        Point3::new(0.0, -0.5 * length, top),
    ];
    positive_extrusion(&points, Vector3::new(0.0, length, 0.0))
}

/// WHAT: Extrudes a square pad down to a cylindrical target across x/y/z axis
/// placements and varying cylinder radii, and extrudes a rectangular pad down
/// to an oblique planar target across the same axis placements.
/// WHY: `extrude_up_to_face` must terminate on a curved or oblique target face
/// over the whole profile footprint instead of emitting a stray overrun or only
/// a detached pad, and must be invariant under rigid 3-axis placement.
/// ROOT CAUSE: A naive extrusion-to-fixed-depth or a profile-only result either
/// penetrates the target body, misses the oblique/cylindrical boundary, or
/// fails to fuse the pad with the target body.
/// INVARIANT: Every accepted result is a closed, geometrically consistent,
/// `(0,0,0)` watertight solid with `SI == 0` and positive signed volume equal
/// to the analytic target-plus-pad volume within `2e-3`; selecting a rear face
/// or an extrusion that misses the target returns a clean `Err`.
/// GENERALIZATION: GENERAL (3 axes, cylindrical target radii, oblique planar
/// target, SE(3) and uniform scales).
#[test]
fn extrude_up_to_face_generalized_3axis() {
    for (axis_label, axis) in [
        ("x", Vector3::unit_x()),
        ("y", Vector3::unit_y()),
        ("z", Vector3::unit_z()),
    ] {
        let placement = axis_placement(axis);
        for &(radius, half_width, profile_z, length) in &[
            (10.0_f64, 3.0_f64, 15.0_f64, 40.0_f64),
            (12.0, 4.0, 18.0, 36.0),
        ] {
            let profile_points = [
                Point3::new(-half_width, -half_width, profile_z),
                Point3::new(half_width, -half_width, profile_z),
                Point3::new(half_width, half_width, profile_z),
                Point3::new(-half_width, half_width, profile_z),
            ];
            let profile = builder::transformed(&polygon_face(&profile_points), placement);
            let target_canonical = cylinder_along(
                Point3::new(-0.5 * length, 0.0, 0.0),
                Vector3::unit_x(),
                radius,
                length,
            );
            let target = builder::transformed(&target_canonical, placement);
            let target_face = cylindrical_face_id(&target);
            let direction = placement.transform_vector(-Vector3::unit_z());
            let label = format!("cylinder pad axis {axis_label} R={radius}");
            let result = extrude_up_to_face(&profile, direction, &target, target_face)
                .unwrap_or_else(|error| panic!("{label} failed: {error}"));
            let tol = 0.02;
            assert_clean_solid(&result, tol, &label);
            let measured = solid_volume(&result, 2.0e-4);
            let expected = cylinder_pad_expected(radius, half_width, profile_z, length);
            assert_volume_close(measured, expected, 2.0e-3, &label);
        }

        let target_canonical = wedge_target();
        let profile_points = [
            Point3::new(-3.0, -2.0, 16.0),
            Point3::new(3.0, -2.0, 16.0),
            Point3::new(3.0, 2.0, 16.0),
            Point3::new(-3.0, 2.0, 16.0),
        ];
        let profile = builder::transformed(&polygon_face(&profile_points), placement);
        let target = builder::transformed(&target_canonical, placement);
        let face_origin = placement.transform_point(Point3::new(0.0, 0.0, 12.0));
        let face_normal = placement.transform_vector(Vector3::new(-0.2, 0.0, 1.0));
        let target_face = plane_face_id(&target, face_origin, face_normal);
        let direction = placement.transform_vector(-Vector3::unit_z());
        let label = format!("wedge pad axis {axis_label}");
        let result = extrude_up_to_face(&profile, direction, &target, target_face)
            .unwrap_or_else(|error| panic!("{label} failed: {error}"));
        assert_clean_solid(&result, 0.02, &label);
        let measured = solid_volume(&result, 2.0e-4);
        let expected = 4800.0 + 24.0 * (16.0 - 12.0);
        assert_volume_close(measured, expected, 2.0e-3, &label);
    }

    let target = wedge_target();
    let profile = polygon_face(&[
        Point3::new(-3.0, -2.0, 16.0),
        Point3::new(3.0, -2.0, 16.0),
        Point3::new(3.0, 2.0, 16.0),
        Point3::new(-3.0, 2.0, 16.0),
    ]);
    let rear_face = plane_face_id(&target, Point3::new(0.0, 0.0, 0.0), Vector3::unit_z());
    let rear = extrude_up_to_face(&profile, -Vector3::unit_z(), &target, rear_face);
    assert!(
        matches!(
            rear,
            Err(SolidError::InvalidParameter(_) | SolidError::IntersectionFailed(_))
        ),
        "rear target face must fail closed, got {rear:?}"
    );
    let shifted = builder::translated(&target, Vector3::new(80.0, 0.0, 0.0));
    let shifted_face = plane_face_id(&shifted, Point3::new(0.0, 0.0, 0.0), Vector3::unit_z());
    let miss = extrude_up_to_face(&profile, -Vector3::unit_z(), &shifted, shifted_face);
    assert!(
        matches!(
            miss,
            Err(SolidError::InvalidParameter(_) | SolidError::IntersectionFailed(_))
        ),
        "missed target must fail closed, got {miss:?}"
    );
}

/// WHAT: Drills a hole through the upper arm of a U-shaped bracket across x/y/z
/// placements with varying arm thicknesses and radii, plus an oblique drill
/// through a block whose axis meets the top and bottom faces aslant.
/// WHY: `drill_hole_to_next_face` must stop in the free gap after the first
/// wall across the full circular footprint, never cutting a second bracket arm,
/// and must extend the tool behind an oblique mouth so the whole ellipse opens.
/// ROOT CAUSE: A fixed-depth drill or a tool starting on the top plane leaves a
/// partial elliptical mouth, while extending to the far side pierces the lower
/// arm; ray interval classification must handle rays that begin inside material
/// on the oblique mouth side and cavity gaps.
/// INVARIANT: Every accepted result is a closed `(0,0,0)` watertight solid with
/// `SI == 0` and volume equal to the analytic drilled volume within `2e-3`;
/// missing solids, out-of-footprint axes, and invalid radii/directions fail
/// closed.
/// GENERALIZATION: GENERAL (3 axes, arm thickness/radius parameters, oblique
/// aslant drill, SE(3) and uniform scales).
#[test]
fn drill_hole_to_next_face_generalized_3axis() {
    let width = 40.0_f64;
    let back = 6.0_f64;
    let lower = 6.0_f64;
    let gap = 18.0_f64;
    let length = 20.0_f64;
    for (axis_label, axis, upper, radius) in [
        ("x", Vector3::unit_x(), 6.0_f64, 4.0_f64),
        ("y", Vector3::unit_y(), 8.0, 3.0),
        ("z", Vector3::unit_z(), 6.0, 4.0),
    ] {
        let placement = axis_placement(axis);
        let bracket_canonical = u_bracket(width, back, lower, gap, upper, length);
        let bracket = builder::transformed(&bracket_canonical, placement);
        let top = lower + gap + upper;
        let origin = placement.transform_point(Point3::new(28.0, 0.0, top));
        let direction = placement.transform_vector(-Vector3::unit_z());
        let label = format!("U-bracket drill axis {axis_label} T={upper} r={radius}");
        let result = drill_hole_to_next_face(&bracket, origin, direction, radius)
            .unwrap_or_else(|error| panic!("{label} failed: {error}"));
        assert_clean_solid(&result, 0.02, &label);
        let measured = solid_volume(&result, 2.0e-4);
        let section_area = width * lower + back * gap + width * upper;
        let expected = section_area * length - PI * radius * radius * upper;
        assert_volume_close(measured, expected, 2.0e-3, &label);
    }

    let block = cube([0.0, 0.0, 0.0], [40.0, 20.0, 12.0]);
    let radius = 4.0_f64;
    let origin = Point3::new(12.0, 10.0, 12.0);
    let direction = Vector3::new(SIN_30, 0.0, -COS_30);
    let oblique =
        drill_hole_to_next_face(&block, origin, direction, radius).expect("oblique through hole");
    assert_clean_solid(&oblique, 0.02, "oblique block drill");
    let measured = solid_volume(&oblique, 2.0e-4);
    let expected = 40.0 * 20.0 * 12.0 - PI * radius * radius * 12.0 / COS_30;
    assert_volume_close(measured, expected, 2.0e-3, "oblique block drill");

    let miss = drill_hole_to_next_face(
        &block,
        Point3::new(100.0, 10.0, 12.0),
        -Vector3::unit_z(),
        radius,
    );
    assert!(
        matches!(miss, Err(SolidError::InvalidParameter(_))),
        "drill miss must fail closed, got {miss:?}"
    );
    let bad_radius = drill_hole_to_next_face(
        &block,
        Point3::new(12.0, 10.0, 12.0),
        -Vector3::unit_z(),
        0.0,
    );
    assert!(
        matches!(bad_radius, Err(SolidError::InvalidParameter(_))),
        "zero drill radius must fail closed, got {bad_radius:?}"
    );
}

/// WHAT: Verifies SE(3) rigid-motion invariance and `0.01x`/`1x`/`100x`
/// uniform-scale invariance for both feature operators.
/// WHY: Running through `CanonicalFrame` keeps length thresholds, frame
/// normalization, and Boolean tolerances stable under arbitrary rotation,
/// translation, and scaling rather than fixed world-axis assumptions.
/// ROOT CAUSE: World-space tolerances drift under scaling, and computing the
/// tool or overrun from unnormalized world extents makes rotated or scaled
/// feature calls fail or change volume.
/// INVARIANT: Moved and scaled solids remain closed `(0,0,0)` with `SI == 0`,
/// SE(3) volumes match the canonical volume within `2e-3`, and scaled volumes
/// divided by `s^3` match the canonical volume within `2e-3`.
/// GENERALIZATION: GENERAL (arbitrary SE(3) placement and positive uniform
/// scale).
#[test]
fn feature_operators_se3_and_scale_invariance() {
    let radius = 10.0_f64;
    let half_width = 3.0_f64;
    let profile_z = 15.0_f64;
    let length = 40.0_f64;
    let profile_points = [
        Point3::new(-half_width, -half_width, profile_z),
        Point3::new(half_width, -half_width, profile_z),
        Point3::new(half_width, half_width, profile_z),
        Point3::new(-half_width, half_width, profile_z),
    ];
    let profile_face = polygon_face(&profile_points);
    let target = cylinder_along(
        Point3::new(-0.5 * length, 0.0, 0.0),
        Vector3::unit_x(),
        radius,
        length,
    );
    let canonical = cylinder_pad_params(radius, half_width, profile_z, length);
    assert_clean_solid(&canonical, 0.02, "pad canonical");
    let canonical_volume = solid_volume(&canonical, 2.0e-4);
    let expected = cylinder_pad_expected(radius, half_width, profile_z, length);
    assert_volume_close(canonical_volume, expected, 2.0e-3, "pad canonical");

    let matrix = se3_matrix();
    let moved_face = builder::transformed(&profile_face, matrix);
    let moved_target = builder::transformed(&target, matrix);
    let moved_face_id = cylindrical_face_id(&moved_target);
    let moved_dir = matrix.transform_vector(-Vector3::unit_z());
    let moved = extrude_up_to_face(&moved_face, moved_dir, &moved_target, moved_face_id)
        .expect("SE(3) pad");
    assert_clean_solid(&moved, 0.02, "pad SE(3)");
    let moved_volume = solid_volume(&moved, 2.0e-4);
    assert_volume_close(moved_volume, canonical_volume, 2.0e-3, "pad SE(3)");

    for &scale in &[0.01_f64, 1.0, 100.0] {
        let matrix = scale_matrix(scale);
        let scaled_face = builder::transformed(&profile_face, matrix);
        let scaled_target = builder::transformed(&target, matrix);
        let scaled_face_id = cylindrical_face_id(&scaled_target);
        let scaled_dir = matrix.transform_vector(-Vector3::unit_z());
        let scaled = extrude_up_to_face(&scaled_face, scaled_dir, &scaled_target, scaled_face_id)
            .unwrap_or_else(|error| panic!("pad scale {scale} failed: {error}"));
        let label = format!("pad scale {scale}");
        assert_clean_solid(&scaled, 0.02 * scale, &label);
        let normalized = solid_volume(&scaled, 2.0e-4 * scale) / scale.powi(3);
        assert_volume_close(normalized, canonical_volume, 2.0e-3, &label);
    }

    let width = 40.0_f64;
    let back = 6.0_f64;
    let lower = 6.0_f64;
    let gap = 18.0_f64;
    let upper = 6.0_f64;
    let bracket_length = 20.0_f64;
    let drill_radius = 4.0_f64;
    let top = lower + gap + upper;
    let bracket = u_bracket(width, back, lower, gap, upper, bracket_length);
    let origin = Point3::new(28.0, 0.0, top);
    let direction = -Vector3::unit_z();
    let canonical_drill = drill_hole_to_next_face(&bracket, origin, direction, drill_radius)
        .expect("canonical U-bracket drill");
    assert_clean_solid(&canonical_drill, 0.02, "drill canonical");
    let canonical_drill_volume = solid_volume(&canonical_drill, 2.0e-4);
    let expected_drill = (width * lower + back * gap + width * upper) * bracket_length
        - PI * drill_radius * drill_radius * upper;
    assert_volume_close(
        canonical_drill_volume,
        expected_drill,
        2.0e-3,
        "drill canonical",
    );

    let moved_bracket = builder::transformed(&bracket, matrix);
    let moved_origin = matrix.transform_point(origin);
    let moved_direction = matrix.transform_vector(direction);
    let moved_drill =
        drill_hole_to_next_face(&moved_bracket, moved_origin, moved_direction, drill_radius)
            .expect("SE(3) U-bracket drill");
    assert_clean_solid(&moved_drill, 0.02, "drill SE(3)");
    let moved_drill_volume = solid_volume(&moved_drill, 2.0e-4);
    assert_volume_close(
        moved_drill_volume,
        canonical_drill_volume,
        2.0e-3,
        "drill SE(3)",
    );

    for &scale in &[0.01_f64, 1.0, 100.0] {
        let matrix = scale_matrix(scale);
        let scaled_bracket = builder::transformed(&bracket, matrix);
        let scaled_origin = matrix.transform_point(origin);
        let scaled_direction = matrix.transform_vector(direction);
        let scaled = drill_hole_to_next_face(
            &scaled_bracket,
            scaled_origin,
            scaled_direction,
            drill_radius * scale,
        )
        .unwrap_or_else(|error| panic!("drill scale {scale} failed: {error}"));
        let label = format!("drill scale {scale}");
        assert_clean_solid(&scaled, 0.02 * scale, &label);
        let normalized = solid_volume(&scaled, 2.0e-4 * scale) / scale.powi(3);
        assert_volume_close(normalized, canonical_drill_volume, 2.0e-3, &label);
    }
}

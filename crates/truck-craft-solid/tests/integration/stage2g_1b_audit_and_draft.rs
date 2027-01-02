//! Stage 2G-1b acceptance tests: strict kernel-spine audit wiring and
//! canonical-frame conical/spline drafting.

use std::collections::HashMap;
use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{ShellError, SolidError, draft_faces, shell_solid};
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;
type TFaceId = FaceId;

const DEG: f64 = PI / 180.0;

/// Cubic Bezier profile used to build a curved extruded B-spline solid.
const SPLINE_BEZIER: [[[f64; 2]; 4]; 8] = [
    [
        [60.0, 0.0],
        [60.2990388147, 11.5622806966],
        [51.9793578748, 23.0940512294],
        [42.0, 30.0],
    ],
    [
        [42.0, 30.0],
        [29.684987912, 38.5222760477],
        [14.842493956, 40.0],
        [0.0, 40.0],
    ],
    [
        [0.0, 40.0],
        [-14.842493956, 40.0],
        [-29.684987912, 38.5222760477],
        [-42.0, 30.0],
    ],
    [
        [-42.0, 30.0],
        [-51.9793578748, 23.0940512294],
        [-60.2990388147, 11.5622806966],
        [-60.0, 0.0],
    ],
    [
        [-60.0, 0.0],
        [-59.715483974, -11.0007597434],
        [-51.6290549675, -22.0291381645],
        [-42.0, -28.0],
    ],
    [
        [-42.0, -28.0],
        [-29.6827803053, -35.6377606362],
        [-14.8413901526, -35.0],
        [0.0, -35.0],
    ],
    [
        [0.0, -35.0],
        [14.8413901526, -35.0],
        [29.6827803053, -35.6377606362],
        [42.0, -28.0],
    ],
    [
        [42.0, -28.0],
        [51.6290549675, -22.0291381645],
        [59.715483974, -11.0007597434],
        [60.0, 0.0],
    ],
];

fn spline_outline_solid(height: f64) -> TSolid {
    let vertices: Vec<Vertex> = SPLINE_BEZIER
        .iter()
        .map(|segment| builder::vertex(Point3::new(segment[0][0], segment[0][1], 0.0)))
        .collect();
    let edges: Vec<Edge> = SPLINE_BEZIER
        .iter()
        .enumerate()
        .map(|(index, segment)| {
            let v0 = &vertices[index];
            let v1 = &vertices[(index + 1) % SPLINE_BEZIER.len()];
            let p1 = Point3::new(segment[1][0], segment[1][1], 0.0);
            let p2 = Point3::new(segment[2][0], segment[2][1], 0.0);
            builder::bezier(v0, v1, vec![p1, p2])
        })
        .collect();
    let wire: Wire = Wire::from(edges);
    profile::solid_from_planar_profile::<Curve, Surface>(vec![wire], Vector3::new(0.0, 0.0, height))
        .expect("spline profile extrusion")
}

fn conical_solid() -> TSolid {
    primitive::cone(Point3::origin(), Vector3::unit_z(), 6.0, 5.0, 20.0)
}

fn non_planar_faces(solid: &TSolid) -> Vec<TFaceId> {
    solid
        .face_iter()
        .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
        .map(|face| face.id())
        .collect()
}

fn neutral_plane_at(z: f64) -> Plane {
    Plane::new(
        Point3::new(0.0, 0.0, z),
        Point3::new(1.0, 0.0, z),
        Point3::new(0.0, 1.0, z),
    )
}

fn transform_plane(plane: Plane, matrix: Matrix4) -> Plane {
    let origin = matrix.transform_point(plane.origin());
    let u = matrix.transform_vector(plane.axis_u());
    let v = matrix.transform_vector(plane.axis_v());
    Plane::new(origin, origin + u, origin + v)
}

fn rotation_about_pivot(axis: Vector3, angle: f64, pivot: Point3) -> Matrix4 {
    Matrix4::from_translation(pivot.to_vec())
        * Matrix4::from_axis_angle(axis, Rad(angle))
        * Matrix4::from_translation(-pivot.to_vec())
}

fn se3_matrix() -> Matrix4 {
    let pivot = Point3::new(1.0, 2.0, 3.0);
    let axis = Vector3::new(0.3, -0.5, 0.8).normalize();
    Matrix4::from_translation(Vector3::new(4.5, -2.25, 7.5))
        * rotation_about_pivot(axis, 0.73, pivot)
}

fn scale_matrix(scale: f64) -> Matrix4 {
    Matrix4::from_nonuniform_scale(scale, scale, scale)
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
            points[1].y.max(points[2].y).max(points[0].y) + tol,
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

fn drafted_volume(solid: &TSolid, tol: f64) -> f64 {
    welded_polygon(solid, tol).volume()
}

// WHY: A coaxial conical face must draft analytically for negative and
// positive angles alike, and an over-limit angle must fail closed rather than
// collapse or invert the cone.
// ROOT CAUSE: `draft_faces` previously only handled planar, cylindrical, and
// extruded ruled carriers; conical faces were rejected as unsupported and had
// no canonical-frame half-angle update.
// INVARIANT: Every valid parameter gives a closed watertight 0/0/0 solid with
// SI == 0 and positive volume; an over-limit angle returns a clean `Err`.
// GENERALIZATION: Covers the whole coaxial cone family (`ConicalSurface` /
// `ConicalRevolution`) independent of angle sign, plus apex/geometry collapse.
#[test]
fn conical_draft_parameter_matrix_and_overlimit() {
    let body = conical_solid();
    let faces = non_planar_faces(&body);
    assert_eq!(faces.len(), 1);
    let neutral = neutral_plane_at(10.0);
    let pull = Vector3::unit_z();
    for degrees in [-7.0_f64, 3.0, 8.0, 12.0] {
        let label = format!("conical draft {degrees} deg");
        let drafted = draft_faces(&body, &faces, pull, neutral, degrees * DEG)
            .unwrap_or_else(|error| panic!("{label} failed: {error}"));
        assert_clean_solid(&drafted, 0.02, &label);
    }
    let over_limit = draft_faces(&body, &faces, pull, neutral, 80.0 * DEG);
    assert!(
        matches!(over_limit, Err(SolidError::InvalidParameter(_))),
        "over-limit conical draft must fail closed, got {over_limit:?}"
    );
}

// WHY: Conical drafting must be invariant under rigid motions and uniform
// scaling, proving the construction runs in `CanonicalFrame`.
// ROOT CAUSE: World-space axis/angle and tolerance math drifts under SE(3)
// rotation, translation, and scale; canonical local coordinates remove that.
// INVARIANT: SE(3) volume matches the canonical volume within 1e-6 with the
// same clean 0/0/0 and SI == 0 mesh; scaled volume divided by s^3 matches
// within 1e-5.
// GENERALIZATION: Applies to arbitrary rigid placements and positive scales,
// not a fixed axis or single size.
#[test]
fn conical_draft_se3_and_scale_invariance() {
    let body = conical_solid();
    let faces = non_planar_faces(&body);
    let neutral = neutral_plane_at(10.0);
    let pull = Vector3::unit_z();
    let angle = 8.0 * DEG;
    let canonical = draft_faces(&body, &faces, pull, neutral, angle).expect("canonical conical");
    let canonical_poly = assert_clean_solid(&canonical, 0.02, "conical canonical");
    let canonical_volume = canonical_poly.volume();

    let matrix = se3_matrix();
    let moved_body = builder::transformed(&body, matrix);
    let moved_faces = non_planar_faces(&moved_body);
    let moved_plane = transform_plane(neutral, matrix);
    let moved_pull = matrix.transform_vector(pull);
    let moved = draft_faces(&moved_body, &moved_faces, moved_pull, moved_plane, angle)
        .expect("SE(3) conical draft");
    let moved_poly = assert_clean_solid(&moved, 0.02, "conical SE(3)");
    let moved_volume = moved_poly.volume();
    let canonical_fine = drafted_volume(&canonical, 0.0002);
    let moved_fine = drafted_volume(&moved, 0.0002);
    assert!(
        (moved_fine - canonical_fine).abs() <= 1.0e-6 * canonical_fine.abs().max(1.0),
        "conical SE(3) fine volume {moved_fine} != canonical {canonical_fine} (coarse {canonical_volume} {moved_volume})"
    );

    for scale in [0.01_f64, 1.0, 100.0] {
        let matrix = scale_matrix(scale);
        let scaled_body = builder::transformed(&body, matrix);
        let scaled_faces = non_planar_faces(&scaled_body);
        let scaled_plane = transform_plane(neutral, matrix);
        let scaled = draft_faces(&scaled_body, &scaled_faces, pull, scaled_plane, angle)
            .unwrap_or_else(|error| panic!("conical scale {scale} failed: {error}"));
        let tol = 0.02 * scale;
        let poly = assert_clean_solid(&scaled, tol, &format!("conical scale {scale}"));
        let normalized = poly.volume() / scale.powi(3);
        let residual = (normalized - canonical_volume).abs() / canonical_volume.abs().max(1.0);
        assert!(
            residual <= 1.0e-5,
            "conical scale {scale}: V/s^3 {normalized} vs {canonical_volume}, residual {residual}"
        );
    }
}

/// WHAT: Drafts finite cone frustums in both taper directions at four positive
/// and negative draft angles across canonical, rotated/translated SE(3), and
/// `0.01x`/`1x`/`100x` scaled placements.
/// WHY: Drafting a conical face must set its absolute draft inclination from
/// the pull direction, preserve finite-span apex validity, and reject only
/// angles that collapse the cone inside the real face height.
/// ROOT CAUSE: `draft_coaxial_face` added the draft angle to the cone's
/// existing generator angle, so an already-tapered frustum over-tilted and
/// falsely reported apex collapse inside its finite axial span.
/// INVARIANT: Outer conical faces satisfy `r(z) = r_n - (z - z_n) tan(theta)`
/// with a closed, watertight `(0,0,0)` mesh, `SI == 0`, and volume matching the
/// closed frustum formula within `1e-6`; scales match `V(s)/s^3` within `1e-5`;
/// angles collapsing the radius inside `[z_min, z_max]` return `InvalidParameter`.
/// GENERALIZATION: GENERAL (two taper directions, both angle signs, arbitrary
/// SE(3) placement and uniform scale).
#[test]
fn draft_cone_frustum_generalized_3axis() {
    let height = 20.0_f64;
    let z_neutral = 4.0_f64;
    let neutral = neutral_plane_at(z_neutral);
    let pull = Vector3::unit_z();
    let tapers = [
        ("narrowing_up", 7.0_f64, 5.0_f64),
        ("widening_up", 5.0, 7.0),
    ];
    let angles_deg = [-6.0_f64, -2.0, 3.0, 8.0];
    let radius_at = |bottom: f64, top: f64, degrees: f64, z_local: f64| -> f64 {
        let neutral_radius = bottom + (top - bottom) * (z_neutral / height);
        neutral_radius - z_local * (degrees * DEG).tan()
    };
    let expected_volume = |bottom: f64, top: f64, degrees: f64| -> f64 {
        let r_bottom = radius_at(bottom, top, degrees, -z_neutral);
        let r_top = radius_at(bottom, top, degrees, height - z_neutral);
        PI * height / 3.0 * (r_bottom * r_bottom + r_bottom * r_top + r_top * r_top)
    };

    for &(taper_label, bottom, top) in &tapers {
        let body = primitive::cone(Point3::origin(), Vector3::unit_z(), bottom, top, height);
        let faces = non_planar_faces(&body);
        assert_eq!(faces.len(), 1, "{taper_label}: expected one conical face");

        let mut canonical_volumes = Vec::new();
        for &degrees in &angles_deg {
            let label = format!("{taper_label} canonical {degrees} deg");
            let drafted = draft_faces(&body, &faces, pull, neutral, degrees * DEG)
                .unwrap_or_else(|error| panic!("{label} failed: {error}"));
            assert_clean_solid(&drafted, 0.02, &label);
            let measured = drafted.triangulation(2.0e-6).to_polygon().volume();
            let expected = expected_volume(bottom, top, degrees);
            let residual = (measured - expected).abs() / expected.abs().max(1.0e-12);
            assert!(
                residual < 1.0e-6,
                "{label}: volume {measured} vs analytic {expected}, residual {residual:e}"
            );
            canonical_volumes.push((degrees, drafted));
        }

        let over_limit = draft_faces(&body, &faces, pull, neutral, 30.0 * DEG);
        assert!(
            matches!(over_limit, Err(SolidError::InvalidParameter(_))),
            "{taper_label}: angle collapsing finite apex must fail closed, got {over_limit:?}"
        );

        let matrix = se3_matrix();
        let moved_body = builder::transformed(&body, matrix);
        let moved_faces = non_planar_faces(&moved_body);
        let moved_neutral = transform_plane(neutral, matrix);
        let moved_pull = matrix.transform_vector(pull);
        for (degrees, canonical) in &canonical_volumes {
            let label = format!("{taper_label} SE(3) {degrees} deg");
            let moved = draft_faces(
                &moved_body,
                &moved_faces,
                moved_pull,
                moved_neutral,
                degrees * DEG,
            )
            .unwrap_or_else(|error| panic!("{label} failed: {error}"));
            assert_clean_solid(&moved, 0.02, &label);
            let canonical_fine = drafted_volume(canonical, 2.0e-4);
            let moved_fine = drafted_volume(&moved, 2.0e-4);
            let residual = (moved_fine - canonical_fine).abs() / canonical_fine.abs().max(1.0e-12);
            assert!(
                residual <= 1.0e-6,
                "{label}: volume {moved_fine} vs canonical {canonical_fine}, residual {residual:e}"
            );
        }

        for scale in [0.01_f64, 1.0, 100.0] {
            let matrix = scale_matrix(scale);
            let scaled_body = builder::transformed(&body, matrix);
            let scaled_faces = non_planar_faces(&scaled_body);
            let scaled_neutral = transform_plane(neutral, matrix);
            for (degrees, canonical) in &canonical_volumes {
                let label = format!("{taper_label} scale {scale} {degrees} deg");
                let scaled = draft_faces(
                    &scaled_body,
                    &scaled_faces,
                    pull,
                    scaled_neutral,
                    degrees * DEG,
                )
                .unwrap_or_else(|error| panic!("{label} failed: {error}"));
                let poly = assert_clean_solid(&scaled, 0.02 * scale, &label);
                let canonical_poly = welded_polygon(canonical, 0.02);
                let normalized = poly.volume() / scale.powi(3);
                let residual = (normalized - canonical_poly.volume()).abs()
                    / canonical_poly.volume().abs().max(1.0e-12);
                assert!(
                    residual <= 1.0e-5,
                    "{label}: V/s^3 {normalized} vs canonical {}, residual {residual:e}",
                    canonical_poly.volume()
                );
            }
        }
    }
}

// WHY: Pull-parallel ruled spline faces must draft analytically for negative
// and positive angles and reject an over-limit angle cleanly.
// ROOT CAUSE: Spline/extruded drafting previously used world-space checks and
// lacked canonical-frame tolerance scaling and explicit failure separation.
// INVARIANT: Every valid parameter yields a closed watertight 0/0/0 solid with
// SI == 0; an over-limit angle returns a clean `Err` rather than an invalid
// shell.
// GENERALIZATION: Covers all B-spline/NURBS extruded faces whose rulings are
// parallel to `pull_dir`, without shape-specific constants.
#[test]
fn spline_draft_parameter_matrix_and_overlimit() {
    let body = spline_outline_solid(25.0);
    let faces = non_planar_faces(&body);
    assert!(!faces.is_empty());
    let neutral = neutral_plane_at(0.0);
    let pull = Vector3::unit_z();
    for degrees in [-7.0_f64, 3.0, 8.0, 12.0] {
        let label = format!("spline draft {degrees} deg");
        let drafted = draft_faces(&body, &faces, pull, neutral, degrees * DEG)
            .unwrap_or_else(|error| panic!("{label} failed: {error}"));
        assert_clean_solid(&drafted, 0.05, &label);
    }
    let over_limit = draft_faces(&body, &faces, pull, neutral, 89.99999 * DEG);
    assert!(
        over_limit.is_err(),
        "over-limit spline draft must fail closed, got {over_limit:?}"
    );
}

// WHY: Spline drafting must produce the same geometry under SE(3) motion and
// uniform scaling.
// ROOT CAUSE: Ruling-parallelism tolerances and pivot math in world space
// depend on placement and magnitude; canonical local coordinates normalize
// both.
// INVARIANT: Rotated/translated drafting matches canonical volume within 1e-6
// with clean 0/0/0 and SI == 0; scaled V(s)/s^3 matches within 1e-5.
// GENERALIZATION: Holds for arbitrary rotations about any pivot, translations,
// and scales across the spline face family.
#[test]
fn spline_draft_se3_and_scale_invariance() {
    let body = spline_outline_solid(25.0);
    let faces = non_planar_faces(&body);
    let neutral = neutral_plane_at(0.0);
    let pull = Vector3::unit_z();
    let angle = 3.0 * DEG;
    let canonical = draft_faces(&body, &faces, pull, neutral, angle).expect("canonical spline");
    assert_clean_solid(&canonical, 0.02, "canonical spline fine");
    let canonical_volume = drafted_volume(&canonical, 0.02);

    let matrix = se3_matrix();
    let moved_body = builder::transformed(&body, matrix);
    let moved_faces = non_planar_faces(&moved_body);
    let moved_plane = transform_plane(neutral, matrix);
    let moved_pull = matrix.transform_vector(pull);
    let moved = draft_faces(&moved_body, &moved_faces, moved_pull, moved_plane, angle)
        .expect("SE(3) spline draft");
    let moved_poly = assert_clean_solid(&moved, 0.02, "spline SE(3)");
    let moved_volume = moved_poly.volume();
    assert!(
        (moved_volume - canonical_volume).abs() <= 1.0e-6 * canonical_volume.abs().max(1.0),
        "spline SE(3) volume {moved_volume} != canonical {canonical_volume}"
    );

    for scale in [0.01_f64, 1.0, 100.0] {
        let matrix = scale_matrix(scale);
        let scaled_body = builder::transformed(&body, matrix);
        let scaled_faces = non_planar_faces(&scaled_body);
        let scaled_plane = transform_plane(neutral, matrix);
        let scaled = draft_faces(&scaled_body, &scaled_faces, pull, scaled_plane, angle)
            .unwrap_or_else(|error| panic!("spline scale {scale} failed: {error}"));
        let tol = 0.05 * scale;
        let poly = assert_clean_solid(&scaled, tol, &format!("spline scale {scale}"));
        let normalized = poly.volume() / scale.powi(3);
        let residual = (normalized - canonical_volume).abs() / canonical_volume.abs().max(1.0);
        assert!(
            residual <= 1.0e-5,
            "spline scale {scale}: V/s^3 {normalized} vs {canonical_volume}, residual {residual}"
        );
    }
}

// WHY: The witness chain `spline -> draft -> shell` previously leaked an open
// mesh (open=46, non_manifold=6, t_junction=18) as a successful result.
// ROOT CAUSE: Draft and shell outputs were validated with weaker checks than
// the strict kernel-spine audit, allowing open/non-manifold topology through.
// INVARIANT: The chain must either return a clean watertight Ok solid with
// 0/0/0 mesh topology or a clean fail-closed Err; it can never leak an open
// boundary.
// GENERALIZATION: Every public draft/shell operator seals its result through
// `UnauditedSolid::audit_and_seal(&AuditPolicy::strict())`, so defects become
// typed errors rather than silent wrong solids.
#[test]
fn spline_draft_then_shell_safety_belt() {
    let body = spline_outline_solid(25.0);
    let faces = non_planar_faces(&body);
    let neutral = neutral_plane_at(0.0);
    let pull = Vector3::unit_z();
    let drafted =
        draft_faces(&body, &faces, pull, neutral, 3.0 * DEG).expect("spline draft for shell chain");
    assert_clean_solid(&drafted, 0.05, "drafted chain input");

    let top = drafted
        .face_iter()
        .find(|face| {
            matches!(face.surface(), Surface::Plane(_))
                && face.vertex_iter().all(|vertex| vertex.point().z > 24.0)
        })
        .map(|face| face.id())
        .expect("top cap of drafted spline body");
    match shell_solid(&drafted, &[top], 2.0) {
        Ok(shelled) => {
            let polygon = assert_clean_solid(&shelled, 0.05, "spline draft -> shell");
            assert!(
                polygon.volume().is_finite() && polygon.volume() > 0.0,
                "shelled chain must have positive volume"
            );
        }
        Err(ShellError::InvalidOutput(_))
        | Err(ShellError::WallTooThick)
        | Err(ShellError::UnsupportedSurface)
        | Err(ShellError::NotClosed)
        | Err(ShellError::InvalidOpenFaces)
        | Err(ShellError::InvalidThickness) => {}
    }
}

// WHY: Closed analytic carriers with zero boundary vertices (sphere, torus) are
// valid solids that still must pass strict sealing after shelling.
// ROOT CAUSE: `solid_vertex_extent` previously sampled only boundary vertices,
// so wire-free analytic carriers had extent 0 and were rejected as
// non-positive volume before triangulation.
// INVARIANT: A closed 0-vertex carrier has positive sampled extent, so
// `shell_solid_closed_void` succeeds and seals cleanly.
// GENERALIZATION: Surface-domain sampling in `solid_vertex_extent` covers all
// closed 0-vertex analytic carriers (`Sphere`, `Torus`, `Ellipsoid`) without
// hardcoding shape or face counts.
#[test]
fn closed_void_zero_vertex_carriers_pass_strict_audit() {
    let sphere = primitive::sphere(Point3::origin(), 10.0);
    let hollow_sphere = truck_craft_solid::draft::shell_solid_closed_void(&sphere, 2.0)
        .expect("closed-void sphere");
    assert_eq!(hollow_sphere.boundaries().len(), 2);
    assert_clean_solid(&hollow_sphere, 0.02, "closed-void sphere");

    let torus = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 3.0);
    let hollow_torus =
        truck_craft_solid::draft::shell_solid_closed_void(&torus, 0.5).expect("closed-void torus");
    assert_eq!(hollow_torus.boundaries().len(), 2);
    assert_clean_solid(&hollow_torus, 0.05, "closed-void torus");
}

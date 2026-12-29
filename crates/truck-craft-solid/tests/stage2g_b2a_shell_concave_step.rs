//! Stage 2G-B2a: shelling L-blocks open at their concave reflex step.
//!
//! WHAT: Exercises `shell_solid_with_side` in both inward and outward modes
//! on L-shaped polyhedra whose open face touches a concave reflex edge.
//! WHY: Naive per-edge rim skinning overlaps the planar rim quads when the
//! offset inner loop crosses the outer loop at a reflex edge.
//! ROOT CAUSE: The unified offset shell engine skinned outer and inner open
//! wires without splitting their planar crossings or keeping only the
//! symmetric-difference rim cells.
//! INVARIANT: Volume and total surface area match the closed analytic formulas
//! within `1e-6` relative error, strict sealing succeeds, watertightness is
//! `0/0/0`, `SI == 0`, and the result is SE(3) and uniform-scale invariant.
//! GENERALIZATION: GENERAL (all L-block dimensions supporting the wall
//! thickness, both shell sides, arbitrary SE(3) pose and uniform scale).

#![forbid(unsafe_code)]

use std::collections::HashMap;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{AuditPolicy, ShellSide, UnauditedSolid, shell_solid_with_side};
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;

#[derive(Clone, Copy)]
struct LShape {
    width: f64,
    height: f64,
    leg_width: f64,
    bar_height: f64,
    depth: f64,
}

const SHAPES: [(&str, LShape); 4] = [
    (
        "classic",
        LShape {
            width: 20.0,
            height: 20.0,
            leg_width: 5.0,
            bar_height: 5.0,
            depth: 20.0,
        },
    ),
    (
        "compact",
        LShape {
            width: 18.0,
            height: 22.0,
            leg_width: 6.0,
            bar_height: 6.0,
            depth: 16.0,
        },
    ),
    (
        "balanced",
        LShape {
            width: 24.0,
            height: 20.0,
            leg_width: 8.0,
            bar_height: 7.0,
            depth: 18.0,
        },
    ),
    (
        "wide",
        LShape {
            width: 32.0,
            height: 26.0,
            leg_width: 9.0,
            bar_height: 8.0,
            depth: 24.0,
        },
    ),
];

const THICKNESSES: [f64; 3] = [0.5, 1.5, 2.5];
const SCALES: [f64; 3] = [0.01, 1.0, 100.0];

fn indexed_polyhedron(points: &[Point3], face_indices: &[&[usize]]) -> TSolid {
    let vertices = Vertex::from_points(points);
    let mut edge_map: HashMap<(usize, usize), Edge> = HashMap::default();
    let mut faces = Vec::with_capacity(face_indices.len());
    for indices in face_indices {
        let mut oriented = Vec::with_capacity(indices.len());
        for position in 0..indices.len() {
            let a = indices[position];
            let b = indices[(position + 1) % indices.len()];
            let key = (a.min(b), a.max(b));
            let edge = edge_map
                .entry(key)
                .or_insert_with(|| builder::line::<Curve>(&vertices[key.0], &vertices[key.1]));
            oriented.push(if a < b { edge.clone() } else { edge.inverse() });
        }
        let wire: Wire = oriented.into();
        let area_normal =
            indices
                .iter()
                .enumerate()
                .fold(Vector3::zero(), |sum, (position, &a)| {
                    let b = indices[(position + 1) % indices.len()];
                    sum + points[a].to_vec().cross(points[b].to_vec())
                });
        let mut plane = None;
        for window in indices.windows(3) {
            let candidate = Plane::new(points[window[0]], points[window[1]], points[window[2]]);
            if candidate.normal().magnitude() > 1.0e-9 {
                plane = Some(if candidate.normal().dot(area_normal) < 0.0 {
                    Plane::new(points[window[0]], points[window[2]], points[window[1]])
                } else {
                    candidate
                });
                break;
            }
        }
        let plane = plane.expect("non-degenerate planar face");
        faces.push(Face::new(vec![wire], plane.into()));
    }
    TSolid::try_new(vec![faces.into()]).expect("valid polyhedron")
}

fn l_block(shape: LShape) -> TSolid {
    let outline = [
        (0.0, 0.0),
        (shape.width, 0.0),
        (shape.width, shape.height),
        (shape.width - shape.leg_width, shape.height),
        (shape.width - shape.leg_width, shape.bar_height),
        (0.0, shape.bar_height),
    ];
    let points: Vec<Point3> = [0.0_f64, shape.depth]
        .into_iter()
        .flat_map(|z| outline.iter().map(move |(x, y)| Point3::new(*x, *y, z)))
        .collect();
    let bottom = [5, 4, 3, 2, 1, 0];
    let top = [6, 7, 8, 9, 10, 11];
    let side_01 = [0, 1, 7, 6];
    let side_12 = [1, 2, 8, 7];
    let side_23 = [2, 3, 9, 8];
    let side_34 = [3, 4, 10, 9];
    let side_45 = [4, 5, 11, 10];
    let side_50 = [5, 0, 6, 11];
    indexed_polyhedron(
        &points,
        &[
            &bottom, &top, &side_01, &side_12, &side_23, &side_34, &side_45, &side_50,
        ],
    )
}

fn pose_matrix(pose: usize, scale: f64) -> Matrix4 {
    let scale_matrix = Matrix4::from_nonuniform_scale(scale, scale, scale);
    match pose {
        0 => scale_matrix,
        _ => {
            let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
            Matrix4::from_translation(Vector3::new(7.3, -4.1, 8.9))
                * Matrix4::from_axis_angle(axis, Rad(0.83))
                * scale_matrix
        }
    }
}

fn find_open_face(solid: &TSolid, shape: LShape, scale: f64, pose: usize) -> FaceId {
    let matrix = pose_matrix(pose, scale);
    let origin = matrix.transform_point(Point3::new(0.0, shape.bar_height, 0.0));
    let normal = matrix.transform_vector(Vector3::unit_y()).normalize();
    let extent = shape.width.max(shape.height).max(shape.depth) * scale;
    let tolerance = 1.0e-7 * extent.max(1.0e-9);
    solid
        .face_iter()
        .find(|face| {
            face.vertex_iter().all(|vertex| {
                let point = vertex.point();
                (point - origin).dot(normal).abs() <= tolerance
            })
        })
        .expect("open face on transformed step plane")
        .id()
}

fn mesh_surface_area(mesh: &PolygonMesh) -> f64 {
    let positions = mesh.positions();
    mesh.faces()
        .triangle_iter()
        .map(|triangle| {
            let points = triangle.map(|vertex| positions[vertex.pos]);
            0.5 * (points[1] - points[0])
                .cross(points[2] - points[0])
                .magnitude()
        })
        .sum()
}

fn analytic_l_block_measure(shape: LShape, thickness: f64, side: ShellSide) -> (f64, f64) {
    let LShape {
        width,
        height,
        leg_width,
        bar_height,
        depth,
    } = shape;
    let cross_section = width * height - (width - leg_width) * (height - bar_height);
    let perimeter = 2.0 * (width + height);
    let original_volume = cross_section * depth;
    let original_area = 2.0 * cross_section + perimeter * depth;
    let open_area = (width - leg_width) * depth;
    let outer_kept = original_area - open_area;
    match side {
        ShellSide::Inward => {
            let cavity_cross_section = (width - 2.0 * thickness) * (bar_height - thickness)
                + (leg_width - 2.0 * thickness) * (height - bar_height - thickness);
            let cavity_height = depth - 2.0 * thickness;
            let volume = original_volume - cavity_cross_section * cavity_height;
            let inner_wall_lengths = (bar_height - thickness)
                + (height - 2.0 * thickness)
                + (width - 2.0 * thickness)
                + (leg_width - 2.0 * thickness)
                + (height - bar_height - thickness);
            let inner_kept = 2.0 * cavity_cross_section + inner_wall_lengths * cavity_height;
            let foot = thickness * cavity_height;
            let rim = (width - leg_width) * depth
                - (width - leg_width - thickness) * (depth - 2.0 * thickness);
            (outer_kept + inner_kept + foot + rim, volume)
        }
        ShellSide::Outward => {
            let outer_cross_section = (width + 2.0 * thickness) * (height + 2.0 * thickness)
                - (width - leg_width) * (height + thickness - bar_height);
            let outer_height = depth + 2.0 * thickness;
            let outer_volume = outer_cross_section * outer_height;
            let outer_faces = 2.0 * outer_cross_section
                + ((width + 2.0 * thickness)
                    + (height + 2.0 * thickness)
                    + (leg_width + 2.0 * thickness)
                    + (height + thickness - bar_height)
                    + (bar_height + thickness))
                    * outer_height;
            let foot = thickness * depth;
            let rim = thickness * (depth + 2.0 * (width - leg_width));
            (
                outer_faces + outer_kept + foot + rim,
                outer_volume - original_volume,
            )
        }
        ShellSide::Centered => panic!("centered shelling is outside this matrix"),
    }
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
    let mut nodes = HashMap::<(i64, i64, i64), usize>::default();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::default();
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

fn triangle_self_intersections(mesh: &PolygonMesh, tolerance: f64) -> usize {
    let mut nodes = HashMap::<(i64, i64, i64), usize>::default();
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
            points[0].x.min(points[1].x).min(points[2].x) - tolerance,
            points[0].y.min(points[1].y).min(points[2].y) - tolerance,
            points[0].z.min(points[1].z).min(points[2].z) - tolerance,
        ];
        let max = [
            points[0].x.max(points[1].x).max(points[2].x) + tolerance,
            points[0].y.max(points[1].y).max(points[2].y) + tolerance,
            points[0].z.max(points[1].z).max(points[2].z) + tolerance,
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
        if !(1.0e-6..1.0 - 1.0e-6).contains(&u) {
            return false;
        }
        let q = s.cross(e1);
        let v = direction.dot(q) * inv;
        if !(1.0e-6..1.0 - 1.0e-6).contains(&v) || u + v >= 1.0 - 1.0e-6 {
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

fn solid_extent(solid: &TSolid) -> f64 {
    let mut bounds = BoundingBox::<Point3>::new();
    for vertex in solid.vertex_iter() {
        bounds.push(vertex.point());
    }
    if bounds.is_empty() {
        1.0
    } else {
        bounds.diameter().max(1.0e-9)
    }
}

/// WHAT: Shells L-blocks open at their concave step across wall thicknesses
/// `{0.5, 1.5, 2.5}`, both `Inward` and `Outward` sides, four L geometries,
/// canonical and rotated/translated `SE(3)` poses, and `0.01x/1x/100x` scales.
/// WHY: The reflex step makes the offset inner loop extend past the outer
/// opening boundary; un-split rim skinning overlaps at the concave edge and
/// corrupts total area while leaving volume positive.
/// ROOT CAUSE: The unified offset engine lacked planar rim-crossing splitting
/// and symmetric-difference cell selection for concave open-face boundaries.
/// INVARIANT: Every result seals strictly, is closed and geometrically
/// consistent, has a watertight `0/0/0` zero-self-intersection mesh, matches
/// analytic area and volume within `1e-6` relative error, and preserves
/// `A(s)/s^2` and `V(s)/s^3` under uniform scaling.
/// GENERALIZATION: GENERAL (all L-block dimensions, wall sides, rigid motions,
/// and uniform positive scales where the wall fits).
#[test]
fn shell_lblock_concave_step_matrix() {
    let sides = [
        ("inward", ShellSide::Inward),
        ("outward", ShellSide::Outward),
    ];
    let mut checked = 0usize;
    for (shape_name, shape) in SHAPES {
        for thickness in THICKNESSES {
            let valid = 2.0 * thickness < shape.leg_width
                && thickness < shape.bar_height
                && thickness < shape.height - shape.bar_height
                && 2.0 * thickness < shape.width.min(shape.depth)
                && thickness < shape.width - shape.leg_width;
            if !valid {
                continue;
            }
            let base = l_block(shape);
            for (side_name, side) in sides {
                let (base_area, base_volume) = analytic_l_block_measure(shape, thickness, side);
                for pose in 0..2 {
                    let mut scaled_results = Vec::new();
                    for scale in SCALES {
                        let matrix = pose_matrix(pose, scale);
                        let transformed = builder::transformed(&base, matrix);
                        let open = find_open_face(&transformed, shape, scale, pose);
                        let label = format!(
                            "shape={shape_name} t={thickness} side={side_name} pose={pose} scale={scale}"
                        );
                        let shell =
                            shell_solid_with_side(&transformed, &[open], thickness * scale, side)
                                .unwrap_or_else(|error| panic!("{label}: shell failed: {error}"));
                        let sealed = UnauditedSolid::new(shell)
                            .audit_and_seal(&AuditPolicy::strict())
                            .unwrap_or_else(|error| panic!("{label}: strict seal failed: {error}"));
                        for boundary in sealed.boundaries() {
                            assert_eq!(
                                boundary.shell_condition(),
                                ShellCondition::Closed,
                                "{label}: shell must be closed"
                            );
                        }
                        assert!(
                            sealed.is_geometric_consistent(),
                            "{label}: B-rep must be geometrically consistent"
                        );
                        let extent = solid_extent(&sealed);
                        let mesh_tolerance = (extent * 2.0e-3).clamp(1.0e-5, 0.05);
                        let mut polygon = sealed.robust_triangulation(mesh_tolerance).to_polygon();
                        polygon.put_together_same_attrs(TOLERANCE * 2.0);
                        polygon.remove_degenerate_faces();
                        let watertight = edge_watertightness(&polygon);
                        assert_eq!(
                            watertight,
                            (0, 0, 0),
                            "{label}: mesh must be watertight and orientation-consistent"
                        );
                        let si = triangle_self_intersections(&polygon, mesh_tolerance * 0.25);
                        assert_eq!(si, 0, "{label}: expected SI == 0, got {si}");
                        let area = mesh_surface_area(&polygon);
                        let volume = polygon.volume();
                        let expected_area = base_area * scale * scale;
                        let expected_volume = base_volume * scale * scale * scale;
                        let area_error = (area - expected_area).abs()
                            / expected_area.abs().max(f64::MIN_POSITIVE);
                        let volume_error = (volume - expected_volume).abs()
                            / expected_volume.abs().max(f64::MIN_POSITIVE);
                        assert!(
                            area_error < 1.0e-6,
                            "{label}: area {area:e} vs analytic {expected_area:e} (rel={area_error:e})"
                        );
                        assert!(
                            volume_error < 1.0e-6,
                            "{label}: volume {volume:e} vs analytic {expected_volume:e} (rel={volume_error:e})"
                        );
                        scaled_results.push((
                            scale,
                            area / (scale * scale),
                            volume / (scale * scale * scale),
                        ));
                        checked += 1;
                    }
                    let unit = scaled_results
                        .iter()
                        .find(|(scale, _, _)| (*scale - 1.0).abs() <= 1.0e-12)
                        .expect("unit scale result");
                    for &(scale, normalized_area, normalized_volume) in &scaled_results {
                        let area_drift =
                            (normalized_area - unit.1).abs() / unit.1.abs().max(f64::MIN_POSITIVE);
                        let volume_drift = (normalized_volume - unit.2).abs()
                            / unit.2.abs().max(f64::MIN_POSITIVE);
                        assert!(
                            area_drift < 1.0e-6,
                            "shape={shape_name} t={thickness} side={side_name} pose={pose} scale={scale}: A(s)/s^2 drift {area_drift:e}"
                        );
                        assert!(
                            volume_drift < 1.0e-6,
                            "shape={shape_name} t={thickness} side={side_name} pose={pose} scale={scale}: V(s)/s^3 drift {volume_drift:e}"
                        );
                    }
                }
            }
        }
    }
    assert!(checked >= 100, "matrix covered too few cases: {checked}");
}

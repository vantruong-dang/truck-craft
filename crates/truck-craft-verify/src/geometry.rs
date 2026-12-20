//! Deterministic geometric checks over sampled B-rep curves and triangle meshes.

use monstertruck_geometry::prelude::{
    BoundedCurve, InnerSpace, MetricSpace, ParametricCurve, ParametricSurface, Point3,
    SearchParameter, SurfaceParameter,
};
use monstertruck_topology::{EdgeId, Shell};
use std::collections::{BTreeMap, HashMap};

/// Position-indexed triangle mesh used by the self-intersection checker.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriangleMesh {
    /// Cartesian vertex coordinates.
    pub vertices: Vec<[f64; 3]>,
    /// Triangle vertex indices.
    pub triangles: Vec<[usize; 3]>,
}

/// Geometric measurements added to a topology receipt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryMeasurements {
    /// Maximum sampled edge-to-adjacent-face distance.
    pub max_edge_face_deviation: f64,
    /// Maximum endpoint-to-edge-polyline distance.
    pub max_vertex_edge_deviation: f64,
    /// Number of intersecting triangle pairs without shared vertices.
    pub self_intersection_count: usize,
}

/// Counts triangle-mesh edges that do not have exactly two incident triangles.
pub fn unmatched_triangle_edge_count(mesh: &TriangleMesh) -> usize {
    let mut edges = BTreeMap::<(usize, usize), usize>::new();
    mesh.triangles.iter().for_each(|triangle| {
        (0..3).for_each(|index| {
            let a = triangle[index];
            let b = triangle[(index + 1) % 3];
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        });
    });
    edges.values().filter(|uses| **uses != 2).count()
}

#[derive(Clone)]
struct AabbNode {
    bounds: [[f64; 3]; 2],
    children: Option<(usize, usize)>,
    triangles: Vec<usize>,
}

type TriangleRecord = (usize, [usize; 3], [[f64; 3]; 3], [[f64; 3]; 2]);

/// Counts non-adjacent triangle pairs that intersect in 3D.
///
/// The candidate sweep is sorted by X bounds. Pairs sharing a vertex index or
/// a geometrically coincident vertex within `tolerance` are treated as adjacent.
pub fn self_intersection_count(mesh: &TriangleMesh, tolerance: f64) -> usize {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return 0;
    }
    let triangles: Vec<_> = mesh
        .triangles
        .iter()
        .enumerate()
        .filter_map(|(index, indices)| {
            let points = [
                *mesh.vertices.get(indices[0])?,
                *mesh.vertices.get(indices[1])?,
                *mesh.vertices.get(indices[2])?,
            ];
            points
                .iter()
                .all(|point| point.iter().all(|value| value.is_finite()))
                .then_some((index, *indices, points, bounds(points)))
        })
        .collect();
    let ordered: Vec<_> = (0..triangles.len()).collect();
    let mut nodes = Vec::with_capacity(triangles.len().saturating_mul(2));
    let root = build_aabb_tree(ordered, &triangles, &mut nodes);
    (0..triangles.len())
        .map(|index| {
            let mut candidates = vec![root];
            let mut intersections = 0;
            while let Some(node_index) = candidates.pop() {
                if !bounds_overlap(triangles[index].3, nodes[node_index].bounds, tolerance) {
                    continue;
                }
                if let Some((left, right)) = nodes[node_index].children {
                    candidates.extend([left, right]);
                } else {
                    nodes[node_index]
                        .triangles
                        .iter()
                        .copied()
                        .filter(|other| *other > index)
                        .for_each(|other| {
                            let a = triangles[index];
                            let b = triangles[other];
                            if shares_vertex(a.1, b.1, a.2, b.2, tolerance)
                                || !bounds_overlap(a.3, b.3, tolerance)
                            {
                                return;
                            }
                            intersections += usize::from(triangles_intersect(a.2, b.2));
                        });
                }
            }
            intersections
        })
        .sum()
}

fn build_aabb_tree(
    mut indices: Vec<usize>,
    triangles: &[TriangleRecord],
    nodes: &mut Vec<AabbNode>,
) -> usize {
    let node_index = nodes.len();
    let node_bounds = indices
        .iter()
        .map(|index| triangles[*index].3)
        .reduce(union_bounds)
        .unwrap_or([[0.0; 3]; 2]);
    nodes.push(AabbNode {
        bounds: node_bounds,
        children: None,
        triangles: Vec::new(),
    });
    if indices.len() <= 8 {
        nodes[node_index].triangles = indices;
        node_index
    } else {
        let axis = (0..3)
            .max_by(|left, right| {
                let left_width = node_bounds[1][*left] - node_bounds[0][*left];
                let right_width = node_bounds[1][*right] - node_bounds[0][*right];
                left_width.total_cmp(&right_width)
            })
            .unwrap_or(0);
        indices.sort_by(|left, right| {
            let left_center = triangles[*left].3[0][axis] + triangles[*left].3[1][axis];
            let right_center = triangles[*right].3[0][axis] + triangles[*right].3[1][axis];
            left_center
                .total_cmp(&right_center)
                .then_with(|| left.cmp(right))
        });
        let right_indices = indices.split_off(indices.len() / 2);
        let left = build_aabb_tree(indices, triangles, nodes);
        let right = build_aabb_tree(right_indices, triangles, nodes);
        nodes[node_index].children = Some((left, right));
        node_index
    }
}

fn union_bounds(left: [[f64; 3]; 2], right: [[f64; 3]; 2]) -> [[f64; 3]; 2] {
    [
        std::array::from_fn(|axis| left[0][axis].min(right[0][axis])),
        std::array::from_fn(|axis| left[1][axis].max(right[1][axis])),
    ]
}

/// Samples every edge and measures its distance to each incident face carrier.
pub fn measure_edge_face_deviation<C, S>(
    shells: &[Shell<Point3, C, S>],
    divisions: usize,
) -> Option<(f64, f64)>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3> + Clone,
    S: ParametricSurface<Point = Point3>
        + SearchParameter<SurfaceParameter, Point = Point3>
        + Clone,
{
    if divisions == 0 {
        return None;
    }
    let mut max_edge_face: f64 = 0.0;
    let mut max_vertex_edge: f64 = 0.0;
    let mut edge_count = 0usize;
    let incident_surfaces: HashMap<EdgeId<C>, Vec<S>> = shells
        .iter()
        .flat_map(Shell::face_iter)
        .flat_map(|face| {
            let surface = face.surface().clone();
            face.edge_iter()
                .map(move |edge| (edge.id(), surface.clone()))
        })
        .fold(HashMap::new(), |mut surfaces, (edge_id, surface)| {
            surfaces.entry(edge_id).or_default().push(surface);
            surfaces
        });
    shells.iter().for_each(|shell| {
        shell.edge_iter().for_each(|edge| {
            let curve = edge.curve();
            let (low, high) = curve.range_tuple();
            let points: Vec<_> = (0..=divisions)
                .map(|index| curve.evaluate(low + (high - low) * index as f64 / divisions as f64))
                .collect();
            let front = edge.front().point();
            let back = edge.back().point();
            max_vertex_edge = max_vertex_edge
                .max(distance_to_polyline(front, &points))
                .max(distance_to_polyline(back, &points));
            incident_surfaces
                .get(&edge.id())
                .into_iter()
                .flatten()
                .for_each(|surface| {
                    points.iter().for_each(|point| {
                        let deviation = surface
                            .search_parameter(*point, None, 12)
                            .map(|(u, v)| point.distance(surface.evaluate(u, v)))
                            .unwrap_or(f64::INFINITY);
                        max_edge_face = max_edge_face.max(deviation);
                    });
                });
            edge_count += 1;
        });
    });
    (edge_count > 0).then_some((max_edge_face, max_vertex_edge))
}

fn distance_to_polyline(point: Point3, polyline: &[Point3]) -> f64 {
    polyline
        .windows(2)
        .map(|segment| point_segment_distance(point, segment[0], segment[1]))
        .fold(f64::INFINITY, f64::min)
}

fn point_segment_distance(point: Point3, start: Point3, end: Point3) -> f64 {
    let direction = end - start;
    let length_squared = direction.magnitude2();
    let parameter = if length_squared > 0.0 {
        ((point - start).dot(direction) / length_squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (point - (start + direction * parameter)).magnitude()
}

fn bounds(points: [[f64; 3]; 3]) -> [[f64; 3]; 2] {
    [
        std::array::from_fn(|axis| {
            points
                .iter()
                .map(|point| point[axis])
                .fold(f64::INFINITY, f64::min)
        }),
        std::array::from_fn(|axis| {
            points
                .iter()
                .map(|point| point[axis])
                .fold(f64::NEG_INFINITY, f64::max)
        }),
    ]
}

fn bounds_overlap(left: [[f64; 3]; 2], right: [[f64; 3]; 2], tolerance: f64) -> bool {
    (0..3).all(|axis| {
        left[0][axis] <= right[1][axis] + tolerance && right[0][axis] <= left[1][axis] + tolerance
    })
}

fn shares_vertex(
    left_indices: [usize; 3],
    right_indices: [usize; 3],
    left: [[f64; 3]; 3],
    right: [[f64; 3]; 3],
    tolerance: f64,
) -> bool {
    left_indices
        .iter()
        .zip(left.iter())
        .any(|(left_index, left_point)| {
            right_indices
                .iter()
                .zip(right.iter())
                .any(|(right_index, right_point)| {
                    left_index == right_index || distance(*left_point, *right_point) <= tolerance
                })
        })
}

fn triangles_intersect(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> bool {
    (0..3).any(|index| segment_intersects_triangle(left[index], left[(index + 1) % 3], right))
        || (0..3)
            .any(|index| segment_intersects_triangle(right[index], right[(index + 1) % 3], left))
        || coplanar_triangles_intersect(left, right, 1.0e-10)
}

fn segment_intersects_triangle(start: [f64; 3], end: [f64; 3], triangle: [[f64; 3]; 3]) -> bool {
    let direction = subtract(end, start);
    let edge1 = subtract(triangle[1], triangle[0]);
    let edge2 = subtract(triangle[2], triangle[0]);
    let p = cross(direction, edge2);
    let determinant = dot(edge1, p);
    let numeric_epsilon = 1.0e-10;
    if determinant.abs() <= numeric_epsilon {
        return false;
    }
    let inverse = determinant.recip();
    let offset = subtract(start, triangle[0]);
    let u = dot(offset, p) * inverse;
    let q = cross(offset, edge1);
    let v = dot(direction, q) * inverse;
    let t = dot(edge2, q) * inverse;
    u > numeric_epsilon
        && v > numeric_epsilon
        && u + v < 1.0 - numeric_epsilon
        && t > numeric_epsilon
        && t < 1.0 - numeric_epsilon
}

fn coplanar_triangles_intersect(left: [[f64; 3]; 3], right: [[f64; 3]; 3], tolerance: f64) -> bool {
    let normal = cross(subtract(left[1], left[0]), subtract(left[2], left[0]));
    if normal_magnitude(normal) <= tolerance
        || (0..3).any(|index| dot(normal, subtract(right[index], left[0])).abs() > tolerance)
    {
        return false;
    }
    let axis = (0..3)
        .max_by(|left_axis, right_axis| {
            normal[*left_axis]
                .abs()
                .total_cmp(&normal[*right_axis].abs())
        })
        .unwrap_or(2);
    let project = |point: [f64; 3]| match axis {
        0 => [point[1], point[2]],
        1 => [point[0], point[2]],
        _ => [point[0], point[1]],
    };
    let a = left.map(project);
    let b = right.map(project);
    (0..3).any(|index| {
        (0..3).any(|other| {
            segments_intersect_2d(
                a[index],
                a[(index + 1) % 3],
                b[other],
                b[(other + 1) % 3],
                tolerance,
            )
        })
    }) || point_in_triangle_2d(a[0], b, tolerance)
        || point_in_triangle_2d(b[0], a, tolerance)
}

fn segments_intersect_2d(
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    d: [f64; 2],
    tolerance: f64,
) -> bool {
    let orient = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let (ab_c, ab_d, cd_a, cd_b) = (
        orient(a, b, c),
        orient(a, b, d),
        orient(c, d, a),
        orient(c, d, b),
    );
    let epsilon = tolerance.min(1.0e-10);
    (ab_c > epsilon && ab_d < -epsilon || ab_c < -epsilon && ab_d > epsilon)
        && (cd_a > epsilon && cd_b < -epsilon || cd_a < -epsilon && cd_b > epsilon)
}

fn point_in_triangle_2d(point: [f64; 2], triangle: [[f64; 2]; 3], tolerance: f64) -> bool {
    signs_all_strictly_inside(point, triangle, tolerance)
}

fn signs_all_strictly_inside(point: [f64; 2], triangle: [[f64; 2]; 3], tolerance: f64) -> bool {
    let orientations: Vec<_> = (0..3)
        .map(|index| {
            let a = triangle[index];
            let b = triangle[(index + 1) % 3];
            (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
        })
        .collect();
    orientations.iter().all(|value| *value > tolerance)
        || orientations.iter().all(|value| *value < -tolerance)
}

fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn distance(left: [f64; 3], right: [f64; 3]) -> f64 {
    normal_magnitude(subtract(left, right))
}

fn normal_magnitude(vector: [f64; 3]) -> f64 {
    dot(vector, vector).sqrt()
}

//! General twisted-loft accuracy coverage for the whole bilinear saddle class.
//!
//! Each case lofts two convex-polygon cross-sections with a nonzero twist so
//! every side face is a non-planar bilinear hyperbolic paraboloid (`S_uv != 0`,
//! `K < 0`). The mesh must reproduce the exact B-Rep volume and closed form,
//! stay watertight with zero self-intersections, and resist sign, rigid-motion
//! and scale bias.

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::{PI, TAU};

use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

const MESH_TOLERANCE: f64 = 0.01;

/// 4-point Gauss-Legendre nodes on `[-1, 1]`.
const GP: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_3,
    0.339_981_043_584_856_3,
    0.861_136_311_594_052_6,
];

/// 4-point Gauss-Legendre weights on `[-1, 1]`.
const GW: [f64; 4] = [
    0.347_854_845_137_453_8,
    0.652_145_154_862_546_1,
    0.652_145_154_862_546_1,
    0.347_854_845_137_453_8,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CrossSection {
    Square,
    Rectangle,
    Pentagon,
}

impl CrossSection {
    fn points(self) -> Vec<(f64, f64)> {
        match self {
            Self::Square => vec![(-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)],
            Self::Rectangle => vec![(-15.0, -12.0), (15.0, -12.0), (15.0, 12.0), (-15.0, 12.0)],
            Self::Pentagon => (0..5)
                .map(|index| {
                    let angle = TAU * index as f64 / 5.0;
                    (20.0 * angle.cos(), 20.0 * angle.sin())
                })
                .collect(),
        }
    }

    fn height(self) -> f64 {
        match self {
            Self::Square => 100.0,
            Self::Rectangle => 70.0,
            Self::Pentagon => 80.0,
        }
    }

    fn closed_form_volume(self, twist_degrees: f64) -> Option<f64> {
        let symmetry_order = match self {
            Self::Square => 4usize,
            Self::Pentagon => 5usize,
            Self::Rectangle => return None,
        };
        let points = self.points();
        let area = polygon_area(&points);
        let step = TAU / symmetry_order as f64;
        let theta = twist_degrees.to_radians();
        let effective = (theta + 0.5 * step).rem_euclid(step) - 0.5 * step;
        Some(area * self.height() * (2.0 + effective.cos()) / 3.0)
    }
}

fn polygon_area(points: &[(f64, f64)]) -> f64 {
    (0..points.len())
        .map(|index| {
            let (x0, y0) = points[index];
            let (x1, y1) = points[(index + 1) % points.len()];
            x0 * y1 - y0 * x1
        })
        .sum::<f64>()
        * 0.5
}

fn rotated_polygon_wire(points: &[(f64, f64)], z: f64, angle: f64) -> Wire {
    let (s, c) = angle.sin_cos();
    let vertices: Vec<_> = points
        .iter()
        .map(|&(x, y)| builder::vertex((x * c - y * s, x * s + y * c, z)))
        .collect();
    (0..vertices.len())
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % vertices.len()]))
        .collect()
}

fn twisted_loft(shape: CrossSection, twist_degrees: f64) -> Solid {
    let points = shape.points();
    let bottom = rotated_polygon_wire(&points, 0.0, 0.0);
    let top = rotated_polygon_wire(&points, shape.height(), twist_degrees.to_radians());
    // INVARIANT (WHY): `closed_form_volume` evaluates the minimum-twist branch
    // (`rem_euclid(step)`), whereas `LoftOptions::default()` uses `PreserveOrder`
    // after L1; pass `MinTwist` explicitly to test the minimum-twist mode.
    loft_sections(
        &[LoftSection::Wire(bottom), LoftSection::Wire(top)],
        LoftOptions {
            seam_alignment: LoftSeamAlignment::MinTwist,
            ..Default::default()
        },
    )
    .expect("twisted loft succeeds")
}

fn triangulated_mesh(solid: &Solid, tolerance: f64) -> PolygonMesh {
    let mut mesh = solid.triangulation(tolerance).to_polygon();
    mesh.put_together_same_attrs(TOLERANCE * 2.0)
        .remove_degenerate_faces()
        .remove_unused_attrs();
    mesh
}

/// Computes the exact B-Rep solid volume via the divergence theorem.
fn exact_solid_volume(solid: &Solid) -> f64 {
    solid.boundaries()[0]
        .face_iter()
        .map(face_divergence_contribution)
        .sum()
}

fn face_divergence_contribution(face: &Face) -> f64 {
    let surf = face.oriented_surface();
    match surf {
        Surface::Plane(plane) => {
            let normal = plane.normal().normalize();
            let origin = plane.origin();
            let offset = origin.to_vec().dot(normal);
            face.boundaries()
                .iter()
                .map(|wire| {
                    let signed_area = wire
                        .edge_iter()
                        .map(|edge| {
                            let curve = edge.oriented_curve();
                            let (t0, t1) = curve.range_tuple();
                            let delta = t1 - t0;
                            let steps = if matches!(curve, Curve::Line(_)) {
                                1
                            } else {
                                8
                            };
                            let sub = delta / steps as f64;
                            (0..steps)
                                .map(|step| {
                                    let center = t0 + (step as f64 + 0.5) * sub;
                                    GP.iter()
                                        .zip(GW.iter())
                                        .map(|(&node, &weight)| {
                                            let t = center + 0.5 * sub * node;
                                            let r = curve.evaluate(t) - origin;
                                            let dr = curve.der(t);
                                            weight * 0.5 * sub * r.cross(dr).dot(normal)
                                        })
                                        .sum::<f64>()
                                })
                                .sum::<f64>()
                        })
                        .sum::<f64>();
                    offset * 0.5 * signed_area / 3.0
                })
                .sum()
        }
        Surface::BsplineSurface(surface) => {
            let ((u0, u1), (v0, v1)) = surface.range_tuple();
            let sum = GP
                .iter()
                .zip(GW.iter())
                .map(|(&gu, &wu)| {
                    let u = 0.5 * (u0 + u1) + 0.5 * (u1 - u0) * gu;
                    GP.iter()
                        .zip(GW.iter())
                        .map(|(&gv, &wv)| {
                            let v = 0.5 * (v0 + v1) + 0.5 * (v1 - v0) * gv;
                            let point = surface.evaluate(u, v);
                            let area_normal = surface.uder(u, v).cross(surface.vder(u, v));
                            wu * wv * point.to_vec().dot(area_normal)
                        })
                        .sum::<f64>()
                })
                .sum::<f64>();
            sum * 0.25 * (u1 - u0) * (v1 - v0) / 3.0
        }
        _ => 0.0,
    }
}

fn boundary_defect_counts(shell: &Shell) -> (usize, usize, usize) {
    let mut map: HashMap<_, (usize, usize)> = HashMap::new();
    for face in shell.face_iter() {
        for wire in face.boundaries() {
            for edge in wire.edge_iter() {
                let entry = map.entry(edge.id()).or_insert((0, 0));
                if edge.orientation() {
                    entry.0 += 1;
                } else {
                    entry.1 += 1;
                }
            }
        }
    }
    let mut open = 0;
    let mut non_manifold = 0;
    let mut inconsistent = 0;
    for &(forward, reverse) in map.values() {
        let uses = forward + reverse;
        if uses == 1 {
            open += 1;
        } else if uses > 2 {
            non_manifold += 1;
        } else if forward != 1 || reverse != 1 {
            inconsistent += 1;
        }
    }
    (open, non_manifold, inconsistent)
}

fn canonical_bits(value: f64) -> u64 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn point_key(point: Point3) -> (u64, u64, u64) {
    (
        canonical_bits(point.x),
        canonical_bits(point.y),
        canonical_bits(point.z),
    )
}

/// Counts `(open, non_manifold, inverted)` edges on a triangulated mesh.
fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::default();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::default();
    for triangle in mesh.faces().triangle_iter() {
        let ids = triangle.map(|vertex| {
            let key = point_key(mesh.positions()[vertex.pos]);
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
    let mut open = 0;
    let mut non_manifold = 0;
    let mut inverted = 0;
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

/// Counts open edges that contain another welded vertex strictly inside.
fn t_junction_count(mesh: &PolygonMesh, tolerance: f64) -> usize {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::default();
    let mut points = Vec::<Point3>::new();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::default();
    for triangle in mesh.faces().triangle_iter() {
        let ids = triangle.map(|vertex| {
            let point = mesh.positions()[vertex.pos];
            let key = point_key(point);
            if let Some(&index) = nodes.get(&key) {
                index
            } else {
                let index = points.len();
                nodes.insert(key, index);
                points.push(point);
                index
            }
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
    let open: Vec<(usize, usize)> = edges
        .iter()
        .filter(|&(_, &(forward, backward))| forward + backward == 1)
        .map(|(&edge, _)| edge)
        .collect();
    let boundary_vertices: BTreeSet<usize> = open.iter().flat_map(|&(a, b)| [a, b]).collect();
    open.iter()
        .filter(|&&(a, b)| {
            let start = points[a];
            let end = points[b];
            let ab = [end.x - start.x, end.y - start.y, end.z - start.z];
            let length_squared = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if !(length_squared.is_finite() && length_squared > 0.0) {
                return false;
            }
            let length = length_squared.sqrt();
            let margin = (tolerance / length).min(0.25);
            boundary_vertices.iter().any(|&vertex| {
                vertex != a && vertex != b && {
                    let point = points[vertex];
                    let ap = [point.x - start.x, point.y - start.y, point.z - start.z];
                    let parameter =
                        (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / length_squared;
                    if parameter <= margin || parameter >= 1.0 - margin {
                        false
                    } else {
                        let projected = [
                            start.x + ab[0] * parameter,
                            start.y + ab[1] * parameter,
                            start.z + ab[2] * parameter,
                        ];
                        let delta = [
                            point.x - projected[0],
                            point.y - projected[1],
                            point.z - projected[2],
                        ];
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt()
                            <= tolerance
                    }
                }
            })
        })
        .count()
}

fn segments_intersect_2d(a: Point2, b: Point2, c: Point2, d: Point2, eps: f64) -> bool {
    let ab = b - a;
    let cd = d - c;
    let ac = c - a;
    let det = ab.x * cd.y - ab.y * cd.x;
    if det.abs() <= eps * ab.magnitude() * cd.magnitude() {
        return false;
    }
    let t = (ac.x * cd.y - ac.y * cd.x) / det;
    let u = (ac.x * ab.y - ac.y * ab.x) / det;
    t > eps && t < 1.0 - eps && u > eps && u < 1.0 - eps
}

fn point_in_triangle_2d(point: Point2, triangle: [Point2; 3], eps: f64) -> bool {
    let side = |a: Point2, b: Point2| (b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x);
    let s0 = side(triangle[0], triangle[1]);
    let s1 = side(triangle[1], triangle[2]);
    let s2 = side(triangle[2], triangle[0]);
    (s0 > eps && s1 > eps && s2 > eps) || (s0 < -eps && s1 < -eps && s2 < -eps)
}

fn coplanar_overlap(tri0: [Point3; 3], tri1: [Point3; 3], eps: f64) -> bool {
    let normal = (tri0[1] - tri0[0]).cross(tri0[2] - tri0[0]);
    let abs = [normal.x.abs(), normal.y.abs(), normal.z.abs()];
    let (u_axis, v_axis) = if abs[0] >= abs[1] && abs[0] >= abs[2] {
        (1, 2)
    } else if abs[1] >= abs[2] {
        (2, 0)
    } else {
        (0, 1)
    };
    let project = |point: Point3| {
        let coordinates = [point.x, point.y, point.z];
        Point2::new(coordinates[u_axis], coordinates[v_axis])
    };
    let p0 = tri0.map(project);
    let p1 = tri1.map(project);
    let scale = p0
        .iter()
        .chain(p1.iter())
        .map(|point| point.x.abs().max(point.y.abs()))
        .fold(1.0, f64::max);
    let threshold = eps * scale;
    for (index, triangle) in [p0, p1].into_iter().enumerate() {
        let other = if index == 0 { p1 } else { p0 };
        for k in 0..3 {
            let a = triangle[k];
            let b = triangle[(k + 1) % 3];
            for m in 0..3 {
                if segments_intersect_2d(a, b, other[m], other[(m + 1) % 3], threshold) {
                    return true;
                }
            }
            if point_in_triangle_2d(a, other, threshold) {
                return true;
            }
        }
    }
    false
}

fn segment_intersects_triangle(a: Point3, b: Point3, tri: [Point3; 3], eps: f64) -> bool {
    let direction = b - a;
    let edge0 = tri[1] - tri[0];
    let edge1 = tri[2] - tri[0];
    let pvec = direction.cross(edge1);
    let det = edge0.dot(pvec);
    let scale = direction.magnitude() * edge0.cross(edge1).magnitude();
    if scale <= 0.0 || det.abs() <= eps * scale {
        return false;
    }
    let inverse = 1.0 / det;
    let from = a - tri[0];
    let u = from.dot(pvec) * inverse;
    let qvec = from.cross(edge0);
    let v = direction.dot(qvec) * inverse;
    let t = edge1.dot(qvec) * inverse;
    u >= -eps && v >= -eps && u + v <= 1.0 + eps && t >= -eps && t <= 1.0 + eps
}

fn triangles_intersect(tri0: [Point3; 3], tri1: [Point3; 3], eps: f64, scale: f64) -> bool {
    let bounds = |tri: [Point3; 3]| {
        let min = Point3::new(
            tri[0].x.min(tri[1].x).min(tri[2].x) - scale * eps,
            tri[0].y.min(tri[1].y).min(tri[2].y) - scale * eps,
            tri[0].z.min(tri[1].z).min(tri[2].z) - scale * eps,
        );
        let max = Point3::new(
            tri[0].x.max(tri[1].x).max(tri[2].x) + scale * eps,
            tri[0].y.max(tri[1].y).max(tri[2].y) + scale * eps,
            tri[0].z.max(tri[1].z).max(tri[2].z) + scale * eps,
        );
        (min, max)
    };
    let (min0, max0) = bounds(tri0);
    let (min1, max1) = bounds(tri1);
    if max0.x < min1.x
        || max1.x < min0.x
        || max0.y < min1.y
        || max1.y < min0.y
        || max0.z < min1.z
        || max1.z < min0.z
    {
        return false;
    }
    let normal0 = (tri0[1] - tri0[0]).cross(tri0[2] - tri0[0]);
    let normal1 = (tri1[1] - tri1[0]).cross(tri1[2] - tri1[0]);
    let parallel = normal0.cross(normal1).magnitude()
        <= eps
            * normal0.magnitude().max(f64::MIN_POSITIVE)
            * normal1.magnitude().max(f64::MIN_POSITIVE);
    if parallel && normal0.normalize().dot(tri1[0] - tri0[0]).abs() <= eps * scale {
        return coplanar_overlap(tri0, tri1, eps);
    }
    [
        (tri0[0], tri0[1], tri1),
        (tri0[1], tri0[2], tri1),
        (tri0[2], tri0[0], tri1),
        (tri1[0], tri1[1], tri0),
        (tri1[1], tri1[2], tri0),
        (tri1[2], tri1[0], tri0),
    ]
    .into_iter()
    .any(|(a, b, tri)| segment_intersects_triangle(a, b, tri, eps))
}

fn has_self_intersection(mesh: &PolygonMesh, tolerance: f64) -> bool {
    let mut node_ids = HashMap::<(u64, u64, u64), usize>::default();
    let mut triangles = Vec::<([usize; 3], [Point3; 3])>::new();
    for triangle in mesh.faces().triangle_iter() {
        let points = triangle.map(|vertex| mesh.positions()[vertex.pos]);
        let ids = triangle.map(|vertex| {
            let key = point_key(mesh.positions()[vertex.pos]);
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
        triangles.push((ids, points));
    }
    if triangles.is_empty() {
        return false;
    }
    let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (_, tri) in &triangles {
        for &point in tri {
            min.x = min.x.min(point.x);
            min.y = min.y.min(point.y);
            min.z = min.z.min(point.z);
            max.x = max.x.max(point.x);
            max.y = max.y.max(point.y);
            max.z = max.z.max(point.z);
        }
    }
    let max_extent = (max.x - min.x)
        .max(max.y - min.y)
        .max(max.z - min.z)
        .max(f64::MIN_POSITIVE);
    let resolution = ((triangles.len() as f64).cbrt() * 2.0)
        .ceil()
        .clamp(4.0, 112.0) as usize;
    let cell_size = max_extent / resolution as f64;
    let cell_of =
        |value: f64, origin: f64| -> i32 { ((value - origin) / cell_size).floor() as i32 };
    let eps = 1.0e-9;
    let mut cells = HashMap::<(i32, i32, i32), Vec<usize>>::default();
    for (index, (_, tri)) in triangles.iter().enumerate() {
        let tri_min = Point3::new(
            tri[0].x.min(tri[1].x).min(tri[2].x),
            tri[0].y.min(tri[1].y).min(tri[2].y),
            tri[0].z.min(tri[1].z).min(tri[2].z),
        );
        let tri_max = Point3::new(
            tri[0].x.max(tri[1].x).max(tri[2].x),
            tri[0].y.max(tri[1].y).max(tri[2].y),
            tri[0].z.max(tri[1].z).max(tri[2].z),
        );
        let x0 = cell_of(tri_min.x, min.x);
        let y0 = cell_of(tri_min.y, min.y);
        let z0 = cell_of(tri_min.z, min.z);
        let x1 = cell_of(tri_max.x, min.x);
        let y1 = cell_of(tri_max.y, min.y);
        let z1 = cell_of(tri_max.z, min.z);
        for x in x0..=x1 {
            for y in y0..=y1 {
                for z in z0..=z1 {
                    cells.entry((x, y, z)).or_default().push(index);
                }
            }
        }
    }
    for candidates in cells.values() {
        for i in 0..candidates.len() {
            let a = candidates[i];
            for &b in candidates.iter().skip(i + 1) {
                let (ids0, tri0) = triangles[a];
                let (ids1, tri1) = triangles[b];
                if ids0.iter().any(|id| ids1.contains(id)) {
                    continue;
                }
                if triangles_intersect(tri0, tri1, eps, max_extent) {
                    return true;
                }
            }
        }
    }
    false
}

fn tri_solid_angle(origin: Point3, p0: Point3, p1: Point3, p2: Point3) -> f64 {
    let a = p0 - origin;
    let b = p1 - origin;
    let c = p2 - origin;
    let la = a.magnitude();
    let lb = b.magnitude();
    let lc = c.magnitude();
    let num = a.dot(b.cross(c));
    let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    2.0 * num.atan2(den)
}

fn point_inside_mesh(mesh: &PolygonMesh, probe: Point3) -> bool {
    let total: f64 = mesh
        .faces()
        .triangle_iter()
        .map(|triangle| {
            let points = triangle.map(|vertex| mesh.positions()[vertex.pos]);
            tri_solid_angle(probe, points[0], points[1], points[2])
        })
        .sum();
    (total / (4.0 * PI)).abs() > 0.5
}

fn assert_brep_closed(label: &str, solid: &Solid) {
    let shell = &solid.boundaries()[0];
    assert_eq!(
        shell.shell_condition(),
        ShellCondition::Closed,
        "{label}: B-Rep shell is not closed"
    );
    assert_eq!(
        boundary_defect_counts(shell),
        (0, 0, 0),
        "{label}: B-Rep shell has open/non-manifold/inconsistent edges"
    );
}

fn assert_mesh_invariants(label: &str, solid: &Solid, mesh: &PolygonMesh, tolerance: f64) {
    assert_brep_closed(label, solid);
    let (open, non_manifold, inverted_edges) = edge_watertightness(mesh);
    let t_junctions = t_junction_count(mesh, tolerance);
    assert_eq!(
        (open, non_manifold, t_junctions),
        (0, 0, 0),
        "{label}: expected 0/0/0 watertight topology, got open={open} non_manifold={non_manifold} t_junctions={t_junctions}"
    );
    assert_eq!(
        inverted_edges, 0,
        "{label}: expected inverted == 0, got {inverted_edges}"
    );
    assert!(
        mesh.volume() > 0.0,
        "{label}: mesh volume must be positively oriented"
    );
    assert!(
        !has_self_intersection(mesh, tolerance),
        "{label}: expected SI == 0, found self-intersecting triangles"
    );
}

fn assert_probes_inside(label: &str, mesh: &PolygonMesh, probes: &[Point3]) {
    for &probe in probes {
        assert!(
            point_inside_mesh(mesh, probe),
            "{label}: interior probe {probe:?} is outside the mesh"
        );
    }
}

fn axis_probes(height: f64) -> [Point3; 3] {
    [
        Point3::new(0.0, 0.0, 0.25 * height),
        Point3::new(0.0, 0.0, 0.5 * height),
        Point3::new(0.0, 0.0, 0.75 * height),
    ]
}

/// WHY: Twisted bilinear lofts previously carried a same-sign diagonal volume
/// bias that flipped with twist sign and exceeded `1e-4` relative error.
///
/// ROOT CAUSE: The structured mesher split every safe grid cell along one fixed
/// diagonal even when the cell was a non-planar saddle whose true surface
/// centre lay off that diagonal plane.
///
/// INVARIANT: Every convex-polygon twisted loft in the parameter matrix reaches
/// relative mesh-volume error below `1e-4`, exact closed-form B-Rep volume
/// where defined, `0/0/0` watertight with `inverted == 0`, `SI == 0`, and all
/// interior probes inside for both negative and positive twist angles.
///
/// GENERALIZATION: GENERAL -- the check varies cross-section shape, twist angle
/// sign and magnitude, and validates against both exact B-Rep and closed form.
#[test]
fn twisted_loft_parameter_matrix_matches_exact_volume() {
    let angles = [-37.0_f64, -15.0, 15.0, 23.0, 30.0, 45.0, 60.0];
    let shapes = [
        CrossSection::Square,
        CrossSection::Rectangle,
        CrossSection::Pentagon,
    ];
    let mut signed_relative_errors = Vec::new();
    for shape in shapes {
        for &degrees in &angles {
            let label = format!("{shape:?} theta={degrees}deg");
            let solid = twisted_loft(shape, degrees);
            assert_brep_closed(&label, &solid);
            let brep_volume = exact_solid_volume(&solid);
            assert!(
                brep_volume.is_finite() && brep_volume > 0.0,
                "{label}: B-Rep volume must be finite and positive, got {brep_volume}"
            );
            if let Some(closed_form) = shape.closed_form_volume(degrees) {
                let brep_error = (brep_volume - closed_form).abs() / closed_form;
                assert!(
                    brep_error < 1.0e-6,
                    "{label}: B-Rep volume {brep_volume:.6} vs closed form {closed_form:.6}, rel_err={brep_error:.3e}"
                );
            }
            let mesh = triangulated_mesh(&solid, MESH_TOLERANCE);
            assert_mesh_invariants(&label, &solid, &mesh, MESH_TOLERANCE);
            let mesh_volume = mesh.volume();
            let signed_error = (mesh_volume - brep_volume) / brep_volume;
            let rel_err = signed_error.abs();
            assert!(
                rel_err < 1.0e-4,
                "{label}: mesh volume {mesh_volume:.6} vs B-Rep {brep_volume:.6}, rel_err={rel_err:.3e}"
            );
            signed_relative_errors.push((degrees, signed_error));
            assert_probes_inside(&label, &mesh, &axis_probes(shape.height()));
        }
    }
    let positive_max = signed_relative_errors
        .iter()
        .filter(|(degrees, _)| *degrees > 0.0)
        .map(|(_, error)| error.abs())
        .fold(0.0_f64, f64::max);
    let negative_max = signed_relative_errors
        .iter()
        .filter(|(degrees, _)| *degrees < 0.0)
        .map(|(_, error)| error.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        positive_max < 1.0e-4 && negative_max < 1.0e-4,
        "two-sided sign bias: positive_twist_max={positive_max:.3e}, negative_twist_max={negative_max:.3e}"
    );
}

/// WHY: Twisted face tessellation must depend only on intrinsic shape, not on
/// absolute placement, so the SE(3) copy must reproduce the canonical volume.
///
/// ROOT CAUSE: Parameter divisions and twist classification could drift under
/// rotation and translation if tuned to world-axis extents or coordinates.
///
/// INVARIANT: Rotating by `1.1` rad about `(1, 2, 3)` and translating by
/// `(17.3, -42.1, 8.9)` preserves the watertight zero-SI mesh volume within
/// `1e-6` and keeps transformed interior probes inside.
///
/// GENERALIZATION: GENERAL -- applies to any rigid SE(3) placement of the whole
/// bilinear twisted-loft class.
#[test]
fn twisted_loft_se3_rigid_motion_preserves_volume() {
    let shape = CrossSection::Rectangle;
    let degrees = 30.0_f64;
    let solid = twisted_loft(shape, degrees);
    let canonical_mesh = triangulated_mesh(&solid, MESH_TOLERANCE);
    assert_mesh_invariants("canonical", &solid, &canonical_mesh, MESH_TOLERANCE);
    let canonical_volume = canonical_mesh.volume();
    assert_probes_inside("canonical", &canonical_mesh, &axis_probes(shape.height()));

    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    let placement = Matrix4::from_translation(Vector3::new(17.3, -42.1, 8.9))
        * Matrix4::from_axis_angle(axis, Rad(1.1));
    let transformed = builder::transformed(&solid, placement);
    let transformed_mesh = triangulated_mesh(&transformed, MESH_TOLERANCE);
    assert_mesh_invariants(
        "transformed",
        &transformed,
        &transformed_mesh,
        MESH_TOLERANCE,
    );
    let transformed_volume = transformed_mesh.volume();
    let rel_err = (transformed_volume - canonical_volume).abs() / canonical_volume;
    assert!(
        rel_err < 1.0e-6,
        "SE(3) volume mismatch: canonical={canonical_volume:.6}, transformed={transformed_volume:.6}, rel_err={rel_err:.3e}"
    );
    let probes = axis_probes(shape.height()).map(|probe| placement.transform_point(probe));
    assert_probes_inside("transformed", &transformed_mesh, &probes);
}

/// WHY: Accuracy and watertightness must be invariant under uniform scaling of
/// the geometry, including scales far below and above the mesh tolerance.
///
/// ROOT CAUSE: Absolute-tolerance parameter densification could coarsen a small
/// twisted loft while scaled quadrature expectations divide by `s^3`.
///
/// INVARIANT: For `0.01x`, `1.0x`, and `100.0x` the normalized mesh volume
/// `V(s) / s^3` matches `V(1)` within `1e-5`, with zero-SI watertight meshes and
/// scaled interior probes inside.
///
/// GENERALIZATION: GENERAL -- the scale covariance check covers the full
/// bilinear twisted-loft class rather than one fixed dimension.
#[test]
fn twisted_loft_scale_covariance() {
    let shape = CrossSection::Pentagon;
    let degrees = 30.0_f64;
    let solid = twisted_loft(shape, degrees);
    let reference_mesh = triangulated_mesh(&solid, MESH_TOLERANCE);
    assert_mesh_invariants("scale=1.0", &solid, &reference_mesh, MESH_TOLERANCE);
    let reference_volume = reference_mesh.volume();
    for scale in [0.01_f64, 1.0, 100.0] {
        let label = format!("scale={scale}");
        let scaled = builder::scaled(&solid, Point3::origin(), Vector3::new(scale, scale, scale));
        let mesh = triangulated_mesh(&scaled, MESH_TOLERANCE);
        assert_mesh_invariants(&label, &scaled, &mesh, MESH_TOLERANCE);
        let volume = mesh.volume();
        let normalized = volume / (scale * scale * scale);
        let rel_err = (normalized - reference_volume).abs() / reference_volume;
        assert!(
            rel_err < 1.0e-5,
            "{label}: V(s)/s^3={normalized:.6} vs V(1)={reference_volume:.6}, rel_err={rel_err:.3e}"
        );
        let probes = axis_probes(shape.height())
            .map(|probe| Point3::new(probe.x * scale, probe.y * scale, probe.z * scale));
        assert_probes_inside(&label, &mesh, &probes);
    }
}

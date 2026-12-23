//! Regression locks for the five representative watertight-mesher cases.
//!
//! Each case checks the mesh topology (no open, non-manifold or inverted
//! edges), volume and area against the pre-optimization baseline, triangle
//! count, absence of triangle self-intersections, and bit-exact determinism
//! across three independent tessellations.

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::time::Instant;

use truck_craft_meshing::analyzers::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

const TESS_TOL: f64 = 0.01;
const BOOL_TOL: f64 = 1.0e-3;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylinder_z(x: f64, y: f64, z: f64, radius: f64, height: f64, divisions: usize) -> Solid {
    let origin = Point3::new(x, y, z);
    let rim = primitive::circle(
        origin + Vector3::unit_x() * radius,
        origin,
        Vector3::unit_z(),
        divisions,
    );
    let base = builder::try_attach_plane(&[rim]).expect("cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * height)
}

fn sphere(center: Point3, radius: f64, divisions: usize) -> Solid {
    let north = builder::vertex(center + Vector3::unit_z() * radius);
    let south = builder::vertex(center - Vector3::unit_z() * radius);
    let arc: Edge = builder::circle_arc(&north, &south, Vector3::unit_x());
    let wire: Wire = vec![arc].into();
    let mut shell: Shell = builder::revolve_wire(
        &wire,
        center,
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        divisions,
    );
    let mut solid = Solid::try_new(vec![shell.clone()]).expect("sphere");
    if solid.triangulation(TESS_TOL).to_polygon().volume() < 0.0 {
        shell.iter_mut().for_each(|face| {
            face.invert();
        });
        solid = Solid::try_new(vec![shell]).expect("sphere");
    }
    solid
}

fn unique_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &Edge| known.id() == edge.id()) {
            edges.push(edge.clone());
        }
        edges
    })
}

fn acid_block() -> Solid {
    let block = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 40.0]);
    let drill = cylinder_z(50.0, 50.0, -1.0, 10.0, 42.0, 32);
    let drilled = truck_craft_solid::difference(&block, &drill, BOOL_TOL).expect("block drill");
    let mut shell = drilled.boundaries()[0].clone();
    let edges = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a - Point3::origin()).magnitude() < 1.0e-9
                || (b - Point3::origin()).magnitude() < 1.0e-9
        })
        .collect::<Vec<_>>();
    assert_eq!(edges.len(), 3);
    fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(5.0)))
        .expect("block corner blend");
    let filleted = Solid::try_new(vec![shell]).expect("blended block");
    let pocket = cuboid([65.0, 15.0, 20.0], [85.0, 35.0, 50.0]);
    truck_craft_solid::difference(&filleted, &pocket, BOOL_TOL).expect("pocket cut")
}

fn acid_loft() -> Solid {
    let sections = [(10.0, 0.0), (6.0, 15.0), (8.0, 30.0)];
    let wires = sections
        .iter()
        .map(|(radius, z)| {
            primitive::circle(
                Point3::new(*radius, 0.0, *z),
                Point3::new(0.0, 0.0, *z),
                Vector3::unit_z(),
                16,
            )
        })
        .collect::<Vec<_>>();
    let side = builder::try_skin_wires(&wires).expect("loft side");
    let bottom = builder::try_attach_plane(&[wires[0].clone()]).expect("loft bottom");
    let top = builder::try_attach_plane(&[wires[2].clone()]).expect("loft top");
    let loft = [false, true]
        .into_iter()
        .flat_map(|invert_bottom| [false, true].map(move |invert_top| (invert_bottom, invert_top)))
        .find_map(|(invert_bottom, invert_top)| {
            let mut shell = side.clone();
            let mut bottom = bottom.clone();
            let mut top = top.clone();
            if invert_bottom {
                bottom.invert();
            }
            if invert_top {
                top.invert();
            }
            shell.push(bottom);
            shell.push(top);
            Solid::try_new(vec![shell]).ok()
        })
        .expect("loft solid");
    let core = cylinder_z(0.0, 0.0, -1.0, 3.0, 32.0, 16);
    let hollow = truck_craft_solid::difference(&loft, &core, BOOL_TOL).expect("loft core cut");
    let slot = cuboid([0.0, -1.0, 5.0], [25.0, 1.0, 25.0]);
    truck_craft_solid::difference(&hollow, &slot, BOOL_TOL).expect("loft slot recut")
}

fn fillet_box_all_edges() -> Solid {
    let block = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]);
    let mut shell = block.boundaries()[0].clone();
    let edges = unique_edges(&shell);
    assert_eq!(edges.len(), 12);
    fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(5.0)))
        .expect("all-12 box fillet");
    Solid::try_new(vec![shell]).expect("filleted box")
}

fn rounded_pocket_cut() -> Solid {
    let block = cuboid([0.0, 0.0, 0.0], [40.0, 40.0, 20.0]);
    let tool = cuboid([10.0, 10.0, 8.0], [30.0, 30.0, 25.0]);
    let mut shell = tool.boundaries()[0].clone();
    let edges = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a.z - b.z).abs() > 1.0
        })
        .collect::<Vec<_>>();
    assert_eq!(edges.len(), 4);
    fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(3.0)))
        .expect("pocket corner fillet");
    let tool = Solid::try_new(vec![shell]).expect("pocket tool");
    let pocketed = truck_craft_solid::difference(&block, &tool, BOOL_TOL).expect("rounded pocket");
    let drill = cylinder_z(20.0, 20.0, -1.0, 5.0, 22.0, 32);
    let cut = truck_craft_solid::difference(&pocketed, &drill, BOOL_TOL).expect("pocket drill");
    let scaled = builder::scaled(&cut, Point3::origin(), Vector3::new(0.5, 0.5, 0.5));
    let rotation = Matrix4::from_axis_angle(Vector3::unit_z(), Rad(0.37));
    builder::transformed(&scaled, rotation)
}

fn wavy_block(size: f64, amplitude: f64, height: f64) -> Solid {
    let count = 6usize;
    let degree = 3usize;
    let mut knots = vec![0.0; degree + 1];
    (1..count - degree).for_each(|index| knots.push(index as f64 / (count - degree) as f64));
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    let knots = KnotVector::from(knots);
    let rows = (0..count)
        .map(|row| {
            (0..count)
                .map(|column| {
                    let u = row as f64 / 5.0;
                    let v = column as f64 / 5.0;
                    let z = amplitude * (TAU * u).sin() * (TAU * v).sin();
                    Point3::new(size * u, size * v, z)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let surface = BsplineSurface::try_new((knots.clone(), knots), rows).expect("wavy surface");
    let vertices = builder::vertices([
        Point3::origin(),
        Point3::new(size, 0.0, 0.0),
        Point3::new(size, size, 0.0),
        Point3::new(0.0, size, 0.0),
    ]);
    let wire = wire![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
        builder::line(&vertices[2], &vertices[3]),
        builder::line(&vertices[3], &vertices[0]),
    ];
    let face = Face::new(vec![wire], surface.into());
    builder::extrude(&face, Vector3::unit_z() * height)
}

fn curved_grid() -> Solid {
    let height = 12.0;
    let mut solid = wavy_block(20.0, 0.6, height);
    for (x, y) in [(4.0, 4.0), (16.0, 4.0), (4.0, 16.0), (16.0, 16.0)] {
        let drill = cylinder_z(x, y, -1.0, 1.2, height + 2.0, 16);
        solid = truck_craft_solid::difference(&solid, &drill, BOOL_TOL).expect("wavy drill");
    }
    for (x, y) in [(10.0, 6.0), (10.0, 14.0)] {
        let ball = sphere(Point3::new(x, y, height / 2.0), 1.5, 8);
        solid = truck_craft_solid::difference(&solid, &ball, BOOL_TOL).expect("wavy sphere");
    }
    solid
}

fn mesh_stats(mesh: &PolygonMesh) -> (usize, f64, f64) {
    let triangles = mesh.faces().triangle_iter().count();
    let volume = mesh.volume();
    let area = mesh
        .faces()
        .triangle_iter()
        .map(|triangle| {
            let p = triangle.map(|vertex| mesh.positions()[vertex.pos]);
            (p[1] - p[0]).cross(p[2] - p[0]).magnitude() * 0.5
        })
        .sum();
    (triangles, volume, area)
}

fn hash_mesh(mesh: &PolygonMesh) -> u64 {
    fn feed(hash: &mut u64, bytes: &[u8]) {
        bytes.iter().for_each(|byte| {
            *hash ^= u64::from(*byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        });
    }
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for point in mesh.positions() {
        [point.x, point.y, point.z]
            .into_iter()
            .for_each(|value| feed(&mut hash, &value.to_bits().to_le_bytes()));
    }
    for normal in mesh.normals() {
        [normal.x, normal.y, normal.z]
            .into_iter()
            .for_each(|value| feed(&mut hash, &value.to_bits().to_le_bytes()));
    }
    for uv in mesh.uv_coords() {
        [uv.x, uv.y]
            .into_iter()
            .for_each(|value| feed(&mut hash, &value.to_bits().to_le_bytes()));
    }
    for triangle in mesh.faces().triangle_iter() {
        triangle
            .into_iter()
            .for_each(|vertex| feed(&mut hash, &vertex.pos.to_le_bytes()));
    }
    hash
}

fn canonical_bits(value: f64) -> u64 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::default();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::default();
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

struct Expected {
    triangles: usize,
    volume: f64,
    area: f64,
}

fn check_case(label: &str, solid: &Solid, expected: Expected, tolerance: f64) {
    let mut hashes = Vec::new();
    let mut first = None;
    let mut total = std::time::Duration::ZERO;
    for _ in 0..3 {
        let start = Instant::now();
        let polygon = solid.triangulation(tolerance).to_polygon();
        total += start.elapsed();
        hashes.push(hash_mesh(&polygon));
        first.get_or_insert(polygon);
    }
    assert_eq!(
        hashes[0], hashes[1],
        "{label}: run 1 and 2 are not bit-exact"
    );
    assert_eq!(
        hashes[1], hashes[2],
        "{label}: run 2 and 3 are not bit-exact"
    );
    let mesh = first.expect("triangulation produced a mesh");
    eprintln!(
        "{label}: mean total={:.2}ms tris={} hash={:016x}",
        total.as_secs_f64() * 1000.0 / 3.0,
        mesh.faces().triangle_iter().count(),
        hashes[0]
    );
    let (triangles, volume, area) = mesh_stats(&mesh);
    assert_eq!(
        triangles, expected.triangles,
        "{label}: triangle count drifted from the baseline"
    );
    assert!(
        (volume - expected.volume).abs() <= expected.volume.abs().max(1.0) * 1.0e-6,
        "{label}: volume {volume:.9}, expected {:.9}",
        expected.volume
    );
    assert!(
        (area - expected.area).abs() <= expected.area.abs().max(1.0) * 1.0e-6,
        "{label}: area {area:.9}, expected {:.9}",
        expected.area
    );
    let mut polygon = mesh;
    polygon
        .put_together_same_attrs(TOLERANCE * 2.0)
        .remove_degenerate_faces()
        .remove_unused_attrs();
    assert_eq!(
        polygon.shell_condition(),
        ShellCondition::Closed,
        "{label}: merged mesh is not closed"
    );
    let (open, non_manifold, inverted) = edge_watertightness(&polygon);
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "{label}: mesh is not watertight"
    );
    assert!(
        !has_self_intersection(&polygon, tolerance),
        "{label}: tessellation has self-intersecting triangles"
    );
}

#[test]
fn five_representative_solids_keep_meshing_invariants() {
    let cases = [
        (
            "acid_block",
            acid_block(),
            Expected {
                triangles: 122_966,
                volume: 378_165.294_343_315,
                area: 38_950.236_443_091,
            },
            TESS_TOL,
        ),
        (
            "acid_loft",
            acid_loft(),
            Expected {
                triangles: 86_562,
                volume: 4_393.834_826_158,
                area: 2_571.919_726_435,
            },
            TESS_TOL,
        ),
        (
            "fillet_box_all_edges",
            fillet_box_all_edges(),
            Expected {
                triangles: 141_732,
                volume: 993_720.450_164_570,
                area: 57_395.549_689_646,
            },
            TESS_TOL,
        ),
        (
            "rounded_pocket_cut_scaled_rigid",
            rounded_pocket_cut(),
            Expected {
                triangles: 32_296,
                volume: 3_333.070_616_279,
                area: 1_848.119_404_157,
            },
            TESS_TOL * 0.5,
        ),
        (
            "curved_grid_nurbs",
            curved_grid(),
            Expected {
                triangles: 36_518,
                volume: 4_571.576_680_828,
                area: 2_145.804_821_958,
            },
            TESS_TOL,
        ),
    ];
    for (label, solid, expected, tolerance) in cases {
        check_case(label, &solid, expected, tolerance);
    }
}

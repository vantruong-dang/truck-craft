use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{ShellError, shell_solid};
use truck_craft_topology::shell::ShellCondition;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64, division: usize) -> Solid {
    let origin = Point3::new(cx, cy, z0);
    let rim: Wire = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        division,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * height)
}

fn shell_counts(solid: &Solid) -> (usize, usize, usize) {
    let shell = &solid.boundaries()[0];
    let mut vertices: Vec<_> = Vec::new();
    let mut edges: Vec<_> = Vec::new();
    for edge in shell.edge_iter() {
        if !edges.iter().any(|id| *id == edge.id()) {
            edges.push(edge.id());
        }
        for vertex in [edge.front(), edge.back()] {
            if !vertices.iter().any(|id| *id == vertex.id()) {
                vertices.push(vertex.id());
            }
        }
    }
    (vertices.len(), edges.len(), shell.face_iter().count())
}

fn mesh_volume(solid: &Solid) -> f64 {
    solid.triangulation(0.005).to_polygon().volume()
}

fn winding_at(solid: &Solid, point: Point3) -> f64 {
    use std::collections::BTreeMap;
    let triangulated = solid.triangulation(0.005);
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    for shell in triangulated.boundaries() {
        for face in shell.face_iter() {
            let Some(mesh) = face.surface() else {
                continue;
            };
            let local: Vec<usize> = mesh
                .positions()
                .iter()
                .map(|point| {
                    let key = [
                        (point.x * 1.0e6).round() as i64,
                        (point.y * 1.0e6).round() as i64,
                        (point.z * 1.0e6).round() as i64,
                    ];
                    *lookup.entry(key).or_insert_with(|| {
                        vertices.push(*point);
                        vertices.len() - 1
                    })
                })
                .collect();
            let flip = !face.orientation();
            for triangle in mesh.faces().triangle_iter() {
                let [a, b, c] = triangle.map(|vertex| local[vertex.pos]);
                triangles.push(if flip { [a, c, b] } else { [a, b, c] });
            }
        }
    }
    truck_craft_geometry::prelude::WindingMesh::new(&vertices, &triangles).winding_number(point)
}

fn assert_winding(solid: &Solid, point: Point3, expected: f64) {
    let winding = winding_at(solid, point);
    assert!(
        (winding - expected).abs() < 0.05,
        "winding at {point:?} = {winding}, expected {expected}"
    );
}

#[derive(Clone, Debug, Default)]
struct AuditMesh {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
}

fn raw_audit_mesh(solid: &Solid, tolerance: f64) -> AuditMesh {
    let polygon = solid.triangulation(tolerance).to_polygon();
    AuditMesh {
        vertices: polygon
            .positions()
            .iter()
            .map(|point| [point.x, point.y, point.z])
            .collect(),
        triangles: polygon
            .faces()
            .triangle_iter()
            .map(|triangle| triangle.map(|vertex| vertex.pos))
            .collect(),
    }
}

fn weld_audit_mesh(mesh: &AuditMesh, tolerance: f64) -> AuditMesh {
    let cell = tolerance * 4.0;
    let mut cells: std::collections::BTreeMap<[i64; 3], Vec<usize>> =
        std::collections::BTreeMap::new();
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut remap: Vec<usize> = Vec::with_capacity(mesh.vertices.len());
    for point in &mesh.vertices {
        let key = [
            (point[0] / cell).floor() as i64,
            (point[1] / cell).floor() as i64,
            (point[2] / cell).floor() as i64,
        ];
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(candidates) = cells.get(&[key[0] + dx, key[1] + dy, key[2] + dz]) {
                        for &index in candidates {
                            let other = vertices[index];
                            let distance = ((point[0] - other[0]).powi(2)
                                + (point[1] - other[1]).powi(2)
                                + (point[2] - other[2]).powi(2))
                            .sqrt();
                            if distance <= tolerance {
                                found = Some(index);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let index = match found {
            Some(index) => index,
            None => {
                let index = vertices.len();
                vertices.push(*point);
                cells.entry(key).or_default().push(index);
                index
            }
        };
        remap.push(index);
    }
    let triangles = mesh
        .triangles
        .iter()
        .filter_map(|triangle| {
            let mapped = [remap[triangle[0]], remap[triangle[1]], remap[triangle[2]]];
            (mapped[0] != mapped[1] && mapped[1] != mapped[2] && mapped[0] != mapped[2])
                .then_some(mapped)
        })
        .collect();
    AuditMesh {
        vertices,
        triangles,
    }
}

fn audit_watertightness(mesh: &AuditMesh, tolerance: f64) -> (usize, usize, usize) {
    let mut uses: std::collections::BTreeMap<(usize, usize), usize> =
        std::collections::BTreeMap::new();
    for triangle in &mesh.triangles {
        for index in 0..3 {
            let a = triangle[index];
            let b = triangle[(index + 1) % 3];
            *uses.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let open: Vec<(usize, usize)> = uses
        .iter()
        .filter(|(_, count)| **count == 1)
        .map(|(edge, _)| *edge)
        .collect();
    let non_manifold = uses.values().filter(|count| **count > 2).count();
    let boundary_vertices: std::collections::BTreeSet<usize> =
        open.iter().flat_map(|(a, b)| [*a, *b]).collect();
    let t_junction = open
        .iter()
        .filter(|(a, b)| {
            let (start, end) = (mesh.vertices[*a], mesh.vertices[*b]);
            let ab = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
            let length_squared = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if !(length_squared.is_finite() && length_squared > 0.0) {
                return false;
            }
            let length = length_squared.sqrt();
            let margin = (tolerance / length).min(0.25);
            boundary_vertices.iter().any(|&vertex| {
                vertex != *a && vertex != *b && {
                    let point = mesh.vertices[vertex];
                    let ap = [
                        point[0] - start[0],
                        point[1] - start[1],
                        point[2] - start[2],
                    ];
                    let parameter =
                        (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / length_squared;
                    if parameter <= margin || parameter >= 1.0 - margin {
                        false
                    } else {
                        let projected = [
                            start[0] + ab[0] * parameter,
                            start[1] + ab[1] * parameter,
                            start[2] + ab[2] * parameter,
                        ];
                        let delta = [
                            point[0] - projected[0],
                            point[1] - projected[1],
                            point[2] - projected[2],
                        ];
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt()
                            <= tolerance
                    }
                }
            })
        })
        .count();
    (open.len(), non_manifold, t_junction)
}

fn audit_antipodal_winding(mesh: &AuditMesh) -> (usize, usize, usize) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in &mesh.vertices {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    let span = (0..3)
        .map(|axis| max[axis] - min[axis])
        .fold(0.0_f64, f64::max);
    let delta = if span.is_finite() && span > 0.0 {
        span * 1.0e-3
    } else {
        1.0e-3
    };
    let vertices: Vec<Point3> = mesh
        .vertices
        .iter()
        .map(|point| Point3::new(point[0], point[1], point[2]))
        .collect();
    let winding_mesh = truck_craft_geometry::prelude::WindingMesh::new(&vertices, &mesh.triangles);
    let stride = mesh.triangles.len().div_ceil(256).max(1);
    let mut flipped = 0usize;
    let mut open = 0usize;
    let mut nested = 0usize;
    for index in (0..mesh.triangles.len()).step_by(stride) {
        let [a, b, c] = mesh.triangles[index].map(|vertex| mesh.vertices[vertex]);
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if !(length.is_finite() && length > 0.0) {
            continue;
        }
        let normal = [normal[0] / length, normal[1] / length, normal[2] / length];
        let centroid = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        for side in [-1.0_f64, 1.0_f64] {
            let probe = Point3::new(
                centroid[0] + normal[0] * delta * side,
                centroid[1] + normal[1] * delta * side,
                centroid[2] + normal[2] * delta * side,
            );
            let winding = winding_mesh.winding_number(probe);
            if !winding.is_finite() || (winding - winding.round()).abs() > 0.05 {
                open += 1;
            }
            if winding < -0.5 {
                flipped += 1;
            }
            if winding.abs() > 1.05 {
                nested += 1;
            }
        }
    }
    (flipped, open, nested)
}

fn append_sampled_surface(
    surface: &Surface,
    vertices: &mut Vec<[f64; 3]>,
    triangles: &mut Vec<[usize; 3]>,
) {
    const STEPS: usize = 64;
    let (u_range, v_range) = surface.try_range_tuple();
    let ((u0, u1), (v0, v1)) = (
        u_range.expect("curved surface needs u range"),
        v_range.expect("curved surface needs v range"),
    );
    let offset = vertices.len();
    for i in 0..=STEPS {
        let u = u0 + (u1 - u0) * i as f64 / STEPS as f64;
        for j in 0..=STEPS {
            let v = v0 + (v1 - v0) * j as f64 / STEPS as f64;
            let point = surface.evaluate(u, v);
            vertices.push([point.x, point.y, point.z]);
        }
    }
    let row = STEPS + 1;
    for i in 0..STEPS {
        for j in 0..STEPS {
            let a = offset + i * row + j;
            let b = offset + i * row + j + 1;
            let c = offset + (i + 1) * row + j + 1;
            let d = offset + (i + 1) * row + j;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
}

fn faces_audit_mesh(faces: &[Face], tolerance: f64) -> AuditMesh {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for face in faces {
        let sub: Shell = vec![face.clone()].into();
        let meshed = sub.robust_triangulation(tolerance);
        let polygon = meshed
            .face_iter()
            .next()
            .and_then(|face| face.surface())
            .expect("face tessellation");
        let kernel_triangles = polygon.faces().triangle_iter().count();
        let curved_patch = matches!(
            face.surface(),
            Surface::BsplineSurface(_) | Surface::NurbsSurface(_)
        );
        if curved_patch && kernel_triangles < 32 {
            append_sampled_surface(&face.surface(), &mut vertices, &mut triangles);
            continue;
        }
        let offset = vertices.len();
        vertices.extend(
            polygon
                .positions()
                .iter()
                .map(|point| [point.x, point.y, point.z]),
        );
        triangles.extend(
            polygon
                .faces()
                .triangle_iter()
                .map(|triangle| triangle.map(|vertex| vertex.pos + offset)),
        );
    }
    AuditMesh {
        vertices,
        triangles,
    }
}

fn point_triangle_distance(point: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let subtract = |left: [f64; 3], right: [f64; 3]| {
        [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
    };
    let dot = |left: [f64; 3], right: [f64; 3]| {
        left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
    };
    let segment_distance = |point: [f64; 3], start: [f64; 3], end: [f64; 3]| {
        let direction = subtract(end, start);
        let length_squared = dot(direction, direction);
        let t = if length_squared > 0.0 {
            (dot(subtract(point, start), direction) / length_squared).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let closest = [
            start[0] + direction[0] * t,
            start[1] + direction[1] * t,
            start[2] + direction[2] * t,
        ];
        let delta = subtract(point, closest);
        dot(delta, delta).sqrt()
    };
    let ab = subtract(b, a);
    let ac = subtract(c, a);
    let ap = subtract(point, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dot(ap, ap).sqrt();
    }
    let bp = subtract(point, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dot(bp, bp).sqrt();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let closest = [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
        let delta = subtract(point, closest);
        return dot(delta, delta).sqrt();
    }
    let cp = subtract(point, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dot(cp, cp).sqrt();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let closest = [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
        let delta = subtract(point, closest);
        return dot(delta, delta).sqrt();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = subtract(c, b);
        let closest = [b[0] + bc[0] * w, b[1] + bc[1] * w, b[2] + bc[2] * w];
        let delta = subtract(point, closest);
        return dot(delta, delta).sqrt();
    }
    let denom = va + vb + vc;
    if !(denom.is_finite() && denom.abs() > f64::MIN_POSITIVE) {
        return segment_distance(point, a, b)
            .min(segment_distance(point, b, c))
            .min(segment_distance(point, c, a));
    }
    let v = vb / denom;
    let w = vc / denom;
    let closest = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    let delta = subtract(point, closest);
    dot(delta, delta).sqrt()
}

fn min_wall_thickness(outer: &AuditMesh, inner: &AuditMesh) -> f64 {
    let stride = inner.triangles.len().div_ceil(512).max(1);
    let mut minimum = f64::INFINITY;
    for triangle in inner.triangles.iter().step_by(stride) {
        let [a, b, c] = triangle.map(|index| inner.vertices[index]);
        let centroid = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        let mut nearest = f64::INFINITY;
        for outer_triangle in &outer.triangles {
            let [oa, ob, oc] = outer_triangle.map(|index| outer.vertices[index]);
            nearest = nearest.min(point_triangle_distance(centroid, oa, ob, oc));
        }
        minimum = minimum.min(nearest);
    }
    minimum
}

#[test]
fn shelling_box_hollow() {
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let top = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 5.0))
        .expect("top face")
        .id();
    let hollow = shell_solid(&block, &[top], 1.5).expect("hollow box");
    assert_eq!(
        hollow.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    assert!(hollow.is_geometric_consistent());
    let (vertices, edges, faces) = shell_counts(&hollow);
    assert_eq!((vertices, edges, faces), (16, 24, 11));
    let volume = mesh_volume(&hollow);
    assert!((volume - 1543.5).abs() < 1.0e-3, "volume {volume}");
    assert_winding(&hollow, Point3::new(0.75, 10.0, 5.0), 1.0);
    assert_winding(&hollow, Point3::new(10.0, 10.0, 5.0), 0.0);
    assert_winding(&hollow, Point3::new(25.0, 10.0, 5.0), 0.0);
}

#[test]
fn shelling_cylinder_hollow() {
    let cylinder = cylinder_z(0.0, 0.0, 0.0, 8.0, 20.0, 8);
    let top = cylinder
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 10.0))
        .expect("top face")
        .id();
    let hollow = shell_solid(&cylinder, &[top], 1.5).expect("hollow cylinder");
    assert_eq!(
        hollow.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let (vertices, edges, faces) = shell_counts(&hollow);
    println!("cylinder counts V={vertices} E={edges} F={faces}");
    let volume = mesh_volume(&hollow);
    println!("cylinder volume {volume}");
    let analytic = std::f64::consts::PI * 8.0_f64.powi(2) * 20.0
        - std::f64::consts::PI * 6.5_f64.powi(2) * 18.5;
    assert!(
        (volume - analytic).abs() < 0.01 * analytic,
        "volume {volume} vs analytic {analytic}"
    );
    assert_winding(&hollow, Point3::new(7.25, 0.0, 10.0), 1.0);
    assert_winding(&hollow, Point3::new(0.0, 0.0, 10.0), 0.0);
}

#[test]
fn shelling_through_hole() {
    let block = cuboid([0.0, 0.0, 0.0], [60.0, 40.0, 20.0]);
    let drill = cylinder_z(30.0, 20.0, -1.0, 6.0, 22.0, 16);
    let drilled = truck_craft_solid::difference(&block, &drill, 0.05).expect("drilled");
    let top = drilled
        .face_iter()
        .filter(|face| face.vertex_iter().all(|vertex| vertex.point().z > 15.0))
        .max_by_key(|face| face.vertex_iter().count())
        .expect("top face")
        .id();
    let hollow = shell_solid(&drilled, &[top], 2.0).expect("hollow drilled");
    assert_eq!(
        hollow.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let (vertices, edges, faces) = shell_counts(&hollow);
    println!("hole counts V={vertices} E={edges} F={faces}");
    let volume = mesh_volume(&hollow);
    println!("hole volume {volume}");
    assert!((volume - 13069.168).abs() < 0.005 * 13069.168);
    assert_winding(&hollow, Point3::new(1.0, 1.0, 10.0), 1.0);
    assert_winding(&hollow, Point3::new(30.0, 20.0, 10.0), 0.0);
    assert_winding(&hollow, Point3::new(30.0, 20.0, 1.0), 0.0);
}

#[test]
fn shelling_nurbs_wavy_block() {
    use std::f64::consts::TAU;
    let count = 6usize;
    let degree = 3usize;
    let mut knots = vec![0.0; degree + 1];
    (1..count - degree).for_each(|index| {
        knots.push(index as f64 / (count - degree) as f64);
    });
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    let knots = KnotVector::from(knots);
    let rows = (0..count)
        .map(|row| {
            (0..count)
                .map(|column| {
                    let u = row as f64 / 5.0;
                    let v = column as f64 / 5.0;
                    Point3::new(20.0 * u, 20.0 * v, 0.5 * (TAU * u).sin() * (TAU * v).sin())
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let surface = BsplineSurface::try_new((knots.clone(), knots), rows).expect("wavy surface");
    let vertices = builder::vertices([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(20.0, 0.0, 0.0),
        Point3::new(20.0, 20.0, 0.0),
        Point3::new(0.0, 20.0, 0.0),
    ]);
    let wire = wire![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
        builder::line(&vertices[2], &vertices[3]),
        builder::line(&vertices[3], &vertices[0]),
    ];
    let face = Face::new(vec![wire], surface.into());
    let block = builder::extrude(&face, Vector3::unit_z() * 10.0);
    let top = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 9.0))
        .expect("top wavy face")
        .id();
    let first = shell_solid(&block, &[top], 0.5).expect("hollow wavy block");
    assert_eq!(
        first.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    assert!(first.is_geometric_consistent());
    let volume = mesh_volume(&first);
    println!("wavy volume {volume}");
    // Wall thickness: the inner bottom offset carrier must stay ~0.5 mm from
    // the original wavy bottom carrier across the interior.
    let bottom_surface = block
        .face_iter()
        .find(|face| {
            face.vertex_iter()
                .all(|vertex| vertex.point().z.abs() < 1.0e-9)
        })
        .expect("bottom wavy face")
        .surface();
    let inner_surface = first
        .face_iter()
        .find_map(|face| match face.surface() {
            Surface::NurbsSurface(surface) => Some(surface),
            _ => None,
        })
        .expect("inner offset NURBS face");
    let mut max_error = 0.0_f64;
    let mut min_thickness = f64::INFINITY;
    let mut max_thickness = 0.0_f64;
    for i in 0..=8 {
        for j in 0..=8 {
            let u = 0.15 + 0.7 * i as f64 / 8.0;
            let v = 0.15 + 0.7 * j as f64 / 8.0;
            let point = inner_surface.subs(u, v);
            let (bu, bv) = bottom_surface
                .search_nearest_parameter(point, None, 64)
                .expect("project onto bottom surface");
            let thickness = point.distance(bottom_surface.subs(bu, bv));
            let error = (thickness - 0.5).abs();
            max_error = max_error.max(error);
            min_thickness = min_thickness.min(thickness);
            max_thickness = max_thickness.max(thickness);
        }
    }
    println!("wavy thickness min={min_thickness} max={max_thickness} max_error={max_error}");
    assert!(max_error < 0.02, "wavy wall error {max_error}");
    let raw_mesh = raw_audit_mesh(&first, 0.005);
    let welded = weld_audit_mesh(&raw_mesh, 0.005 * 0.05);
    let (open, non_manifold, t_junction) = audit_watertightness(&welded, 0.005);
    assert_eq!(
        (open, non_manifold, t_junction),
        (0, 0, 0),
        "wavy shelled mesh is not watertight: open={open}, non-manifold={non_manifold}, t-junction={t_junction}"
    );
    let (flipped, gwn_open, nested) = audit_antipodal_winding(&welded);
    assert_eq!(
        (flipped, gwn_open, nested),
        (0, 0, 0),
        "wavy shelled GWN is not clean: flipped={flipped}, open={gwn_open}, nested={nested}"
    );
    let source_shell = &block.boundaries()[0];
    let source_face_ids: Vec<_> = source_shell.face_iter().map(|face| face.id()).collect();
    let source_edge_ids: Vec<_> = source_shell.edge_iter().map(|edge| edge.id()).collect();
    let mut outer_faces = Vec::new();
    let mut inner_faces = Vec::new();
    for face in first.boundaries()[0].face_iter() {
        if source_face_ids.contains(&face.id()) {
            outer_faces.push(face.clone());
        } else if !face
            .edge_iter()
            .any(|edge| source_edge_ids.contains(&edge.id()))
        {
            inner_faces.push(face.clone());
        }
    }
    let outer_mesh = faces_audit_mesh(&outer_faces, 0.005);
    let inner_mesh = faces_audit_mesh(&inner_faces, 0.005);
    let minimum_wall = min_wall_thickness(&outer_mesh, &inner_mesh);
    println!("wavy audit min wall {minimum_wall}");
    assert!(
        minimum_wall >= 0.48,
        "wavy shelled minimum wall {minimum_wall} is below 0.48"
    );
    // Determinism: repeat three times and compare volume bits and counts.
    let mut reference_volume = volume.to_bits();
    let reference_faces = first.face_iter().count();
    for _ in 0..2 {
        let repeat = shell_solid(&block, &[top], 0.5).expect("repeat");
        let repeat_volume = repeat.triangulation(0.005).to_polygon().volume();
        assert_eq!(repeat_volume.to_bits(), reference_volume);
        assert_eq!(repeat.face_iter().count(), reference_faces);
        reference_volume = repeat_volume.to_bits();
    }
}

#[test]
fn shelling_overflow_boundary() {
    let block = cuboid([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]);
    let top = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 10.0))
        .expect("top face")
        .id();
    let hollow = shell_solid(&block, &[top], 14.9).expect("14.9 wall");
    assert_eq!(
        hollow.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let volume = mesh_volume(&hollow);
    println!("overflow 14.9 volume {volume}");
    assert!((volume - 23989.596).abs() < 0.005 * 23989.596);
    let error = shell_solid(&block, &[top], 15.1).expect_err("15.1 wall must fail");
    assert!(matches!(error, ShellError::WallTooThick), "{error}");
    // Near-overflow case from the SolidCraft reference (9.9 mm wall).
    let near = shell_solid(&block, &[top], 9.9).expect("9.9 wall");
    let near_volume = mesh_volume(&near);
    assert!(
        (near_volume - 21918.996).abs() < 0.005 * 21918.996,
        "near volume {near_volume}"
    );
}

#[test]
fn shelling_box_hole_ratio_boundaries() {
    let block = cuboid([0.0, 0.0, 0.0], [60.0, 40.0, 20.0]);
    let drill = cylinder_z(30.0, 20.0, -1.0, 6.0, 22.0, 16);
    let drilled = truck_craft_solid::difference(&block, &drill, 0.05).expect("drilled");
    let top = drilled
        .face_iter()
        .filter(|face| face.vertex_iter().all(|vertex| vertex.point().z > 15.0))
        .max_by_key(|face| face.vertex_iter().count())
        .expect("top face")
        .id();
    for ratio in [0.95, 1.0, 1.05] {
        let thickness = ratio * 7.0;
        let outcome = shell_solid(&drilled, &[top], thickness);
        if ratio < 1.0 {
            let hollow =
                outcome.unwrap_or_else(|error| panic!("ratio {ratio} must shell: {error}"));
            assert_eq!(
                hollow.boundaries()[0].shell_condition(),
                ShellCondition::Closed
            );
            assert!(hollow.is_geometric_consistent());
            assert!(mesh_volume(&hollow) > 0.0);
        } else {
            let error = outcome.expect_err("box-hole at or past limit must fail closed");
            assert!(
                matches!(error, ShellError::WallTooThick),
                "ratio {ratio}: unexpected error {error}"
            );
        }
    }
}

#[test]
fn shelling_invalid_inputs_fail_closed() {
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let top = block
        .face_iter()
        .find(|face| face.vertex_iter().all(|vertex| vertex.point().z > 5.0))
        .expect("top face")
        .id();
    for thickness in [f64::NAN, f64::INFINITY, 0.0, -1.0, 1.0e-9] {
        let error = shell_solid(&block, &[top], thickness).expect_err("invalid thickness");
        assert!(matches!(error, ShellError::InvalidThickness), "{error}");
    }
    let error = shell_solid(&block, &[], 1.0).expect_err("missing open face");
    assert!(matches!(error, ShellError::InvalidOpenFaces), "{error}");
    let error = shell_solid(&block, &[top, top], 1.0).expect_err("duplicate open face");
    assert!(matches!(error, ShellError::InvalidOpenFaces), "{error}");
    let other = cuboid([100.0, 0.0, 0.0], [120.0, 20.0, 10.0]);
    let foreign = other.face_iter().next().expect("foreign face").id();
    let error = shell_solid(&block, &[foreign], 1.0).expect_err("foreign open face");
    assert!(matches!(error, ShellError::InvalidOpenFaces), "{error}");
    let mut open_shell = block.boundaries()[0].clone();
    open_shell.pop();
    let open_solid = Solid::new_unchecked(vec![open_shell]);
    let error = shell_solid(&open_solid, &[top], 1.0).expect_err("closed shell required");
    assert!(matches!(error, ShellError::NotClosed), "{error}");
}

//! Fidelity, watertightness, bit-exactness and span-map regressions for the
//! curvature-adaptive tessellation path.

use std::collections::HashMap;
use std::f64::consts::TAU;

use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

const TESS_TOL: f64 = 0.01;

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

fn wavy_block(origin: [f64; 3], size: f64, amplitude: f64, height: f64) -> Solid {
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
                    Point3::new(origin[0] + size * u, origin[1] + size * v, origin[2] + z)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let surface = BsplineSurface::try_new((knots.clone(), knots), rows).expect("wavy surface");
    let vertices = builder::vertices([
        Point3::new(origin[0], origin[1], origin[2]),
        Point3::new(origin[0] + size, origin[1], origin[2]),
        Point3::new(origin[0] + size, origin[1] + size, origin[2]),
        Point3::new(origin[0], origin[1] + size, origin[2]),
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

const PINCH_SIZE: f64 = 0.4;
const PINCH_HEIGHT: f64 = 0.2;
const PINCH_WAVE: f64 = 0.02;
const PINCH_UV_SCALE: f64 = 7.0;

fn pinch_surface(clearance: f64, top: bool) -> BsplineSurface<Point3> {
    let degree = 3usize;
    let count = 9usize;
    let spans = count - degree;
    let mut knots = vec![0.0_f64; degree + 1];
    (1..spans).for_each(|index| knots.push(index as f64 / spans as f64));
    knots.extend(std::iter::repeat_n(1.0_f64, degree + 1));
    let knots = if top {
        knots.into_iter().map(|k| k * PINCH_UV_SCALE).collect()
    } else {
        knots
    };
    let scaled_knots = KnotVector::from(knots);
    let bump_profile = [0.0, 0.0, 0.15, 1.0, 1.0, 1.0, 0.15, 0.0, 0.0];
    let rows = (0..count)
        .map(|row| {
            (0..count)
                .map(|column| {
                    let x = row as f64 / (count - 1) as f64;
                    let y = column as f64 / (count - 1) as f64;
                    let wave = PINCH_WAVE * (TAU * x).sin() * (TAU * y).sin();
                    let z = if top {
                        let bump = bump_profile[row] * bump_profile[column];
                        wave + PINCH_HEIGHT - (PINCH_HEIGHT - clearance) * bump
                    } else {
                        wave
                    };
                    Point3::new(PINCH_SIZE * x, PINCH_SIZE * y, z)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    BsplineSurface::try_new((scaled_knots.clone(), scaled_knots), rows).expect("pinch surface")
}

fn pinched_solid(clearance: f64) -> Solid {
    let bottom = pinch_surface(clearance, false);
    let top = pinch_surface(clearance, true);
    let corners = builder::vertices([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(PINCH_SIZE, 0.0, 0.0),
        Point3::new(PINCH_SIZE, PINCH_SIZE, 0.0),
        Point3::new(0.0, PINCH_SIZE, 0.0),
    ]);
    let wire = wire![
        builder::line(&corners[0], &corners[1]),
        builder::line(&corners[1], &corners[2]),
        builder::line(&corners[2], &corners[3]),
        builder::line(&corners[3], &corners[0]),
    ];
    let face = Face::new(vec![wire], bottom.into());
    let block: Solid = builder::extrude(&face, Vector3::unit_z() * PINCH_HEIGHT);
    let shell = block.boundaries().first().cloned().expect("pinched shell");
    let top_face = shell
        .face_iter()
        .find(|face| {
            face.vertex_iter()
                .all(|vertex| (vertex.point().z - PINCH_HEIGHT).abs() <= 1.0e-9)
        })
        .expect("top cap");
    top_face.set_surface(Surface::BsplineSurface(top));
    Solid::try_new(vec![shell]).expect("pinched solid")
}

fn boolean_tolerance(a: &Solid, b: &Solid) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in a
        .vertex_iter()
        .chain(b.vertex_iter())
        .map(|vertex| vertex.point())
    {
        min[0] = min[0].min(point.x);
        min[1] = min[1].min(point.y);
        min[2] = min[2].min(point.z);
        max[0] = max[0].max(point.x);
        max[1] = max[1].max(point.y);
        max[2] = max[2].max(point.z);
    }
    let diagonal =
        ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt();
    (1.0e-5 * diagonal).clamp(1.0e-6, 0.05)
}

fn assert_fidelity(label: &str, solid: &Solid, tolerance: f64, deviation_tolerance: f64) {
    let mesh = solid.triangulation(tolerance);
    let polygon = mesh.to_polygon();
    let mut merged = polygon.clone();
    merged
        .put_together_same_attrs(TOLERANCE * 2.0)
        .remove_degenerate_faces()
        .remove_unused_attrs();
    assert_eq!(
        merged.shell_condition(),
        ShellCondition::Closed,
        "{label}: tessellation must stay closed"
    );
    assert_eq!(
        edge_watertightness(&merged),
        (0, 0, 0),
        "{label}: tessellation must be watertight"
    );
    let mut total = 0usize;
    let mut max_deviation = 0.0_f64;
    let mut inverted = 0usize;
    for (carrier, face) in solid.face_iter().zip(mesh.face_iter()) {
        let surface = carrier.surface();
        let Some(poly) = face.surface() else {
            continue;
        };
        for triangle in poly.faces().triangle_iter() {
            total += 1;
            let (Some(u0), Some(u1), Some(u2)) = (
                triangle[0].uv.map(|index| poly.uv_coords()[index]),
                triangle[1].uv.map(|index| poly.uv_coords()[index]),
                triangle[2].uv.map(|index| poly.uv_coords()[index]),
            ) else {
                continue;
            };
            let p0 = poly.positions()[triangle[0].pos];
            let p1 = poly.positions()[triangle[1].pos];
            let p2 = poly.positions()[triangle[2].pos];
            let centroid = Point3::from_vec((p0.to_vec() + p1.to_vec() + p2.to_vec()) / 3.0);
            let um = (u0.x + u1.x + u2.x) / 3.0;
            let vm = (u0.y + u1.y + u2.y) / 3.0;
            let deviation = centroid.distance(surface.evaluate(um, vm));
            max_deviation = max_deviation.max(deviation);
            let triangle_normal = (p1 - p0).cross(p2 - p0);
            let surface_normal = surface
                .derivative_u(um, vm)
                .cross(surface.derivative_v(um, vm));
            if triangle_normal.dot(surface_normal) < 0.0 {
                inverted += 1;
            }
        }
    }
    assert!(total > 0, "{label}: tessellation produced no triangles");
    assert!(
        max_deviation <= deviation_tolerance,
        "{label}: max centroid deviation {max_deviation:.3e} exceeds {deviation_tolerance:.3e} (triangles={total})"
    );
    assert_eq!(inverted, 0, "{label}: inverted triangles remain");
}

#[test]
fn pinched_grazing_nurbs_sheets_fidelity() {
    for clearance in [1.0e-3_f64, 1.0e-4] {
        let solid = pinched_solid(clearance);
        let mesh_tolerance = (clearance * 0.25).clamp(1.0e-6, 1.0e-2);
        let deviation_tolerance = (mesh_tolerance * 4.0).max(1.0e-6);
        assert_fidelity(
            &format!("pinched grazing clearance {clearance:.0e}"),
            &solid,
            mesh_tolerance,
            deviation_tolerance,
        );
    }
}

#[test]
fn wavy_nurbs_thin_wall_fidelity() {
    for gap in [1.0e-2_f64, 1.0e-3, 1.0e-4] {
        let outer = wavy_block([-0.2, -0.2, -0.2], 0.4, 0.01, 0.4);
        let factor = 1.0 - gap / 0.2;
        let inner = builder::scaled(
            &outer,
            Point3::origin(),
            Vector3::new(factor, factor, factor),
        );
        let boolean_tolerance = boolean_tolerance(&outer, &inner);
        let solid = truck_craft_solid::difference(&outer, &inner, boolean_tolerance)
            .unwrap_or_else(|error| panic!("thin wall gap {gap:.0e} refused: {error}"));
        let mesh_tolerance = (gap * 0.25).clamp(1.0e-6, 1.0e-2);
        let deviation_tolerance = (mesh_tolerance * 4.0).max(1.0e-6);
        assert_fidelity(
            &format!("wavy NURBS thin wall gap {gap:.0e}"),
            &solid,
            mesh_tolerance,
            deviation_tolerance,
        );
    }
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

#[test]
fn meshing_parallel_bit_exact_and_spans() {
    let solid = wavy_block([0.0, 0.0, 0.0], 4.0, 0.05, 1.0);
    let shell = solid.boundaries()[0].clone();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool");
        pool.install(|| triangulate_with_spans(&shell, TESS_TOL))
    };
    let single = run(1);
    let multi = run(4);
    let single_polygon = single.shell.to_polygon();
    let multi_polygon = multi.shell.to_polygon();
    assert_eq!(
        hash_mesh(&single_polygon),
        hash_mesh(&multi_polygon),
        "single-thread and multi-thread meshes must be bit-exact"
    );

    let triangle_count = single_polygon.faces().triangle_iter().count();
    let mut triangle_cursor = 0usize;
    for span in &single.spans.face_triangles {
        assert_eq!(span.tri_range.start, triangle_cursor);
        assert!(span.tri_range.end >= span.tri_range.start);
        triangle_cursor = span.tri_range.end;
    }
    assert_eq!(
        triangle_cursor, triangle_count,
        "face triangle spans must cover every merged triangle exactly once"
    );

    let mut point_cursor = 0usize;
    for span in &single.spans.edge_polylines {
        assert_eq!(span.point_range.start, point_cursor);
        assert!(span.point_range.end >= span.point_range.start);
        point_cursor = span.point_range.end;
    }
    assert!(
        point_cursor > 0,
        "edge polyline spans must cover the shared edge polylines"
    );
    assert_eq!(
        single.spans.face_triangles.len(),
        single.shell.face_iter().count()
    );
    assert_eq!(
        single
            .spans
            .face_triangles
            .iter()
            .map(|span| span.tri_range.len())
            .sum::<usize>(),
        triangle_count
    );
}

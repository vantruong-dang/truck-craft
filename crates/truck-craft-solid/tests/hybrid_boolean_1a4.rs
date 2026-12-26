//! Regression locks for generalized Hybrid Boolean classification (`1A.4`):
//! tangent/singular contacts, mixed coplanar/curved shared boundaries,
//! micro-scale commons, near-touching grooves, thin shells, and edge/vertex
//! contact contracts.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::time::Instant;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn triangle_mesh_volume(mesh: &PolygonMesh) -> f64 {
    mesh.volume()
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

fn cylinder_on_axis(
    origin: Point3,
    axis: Vector3,
    radius: f64,
    height: f64,
    twist_rad: f64,
    division: usize,
) -> Solid {
    let axis = axis.normalize();
    let helper = if axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u0 = axis.cross(helper).normalize();
    let v0 = axis.cross(u0).normalize();
    let radial = u0 * twist_rad.cos() + v0 * twist_rad.sin();
    let rim: Wire = primitive::circle(origin + radial * radius, origin, axis, division);
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, axis * height)
}

fn v011_cylinder(origin: [f64; 3], axis: [f64; 3], radius: f64, height: f64) -> Solid {
    let axis = Vector3::new(axis[0], axis[1], axis[2]).normalize();
    let candidate = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    let radial = axis.cross(candidate).normalize();
    let origin = Point3::new(origin[0], origin[1], origin[2]);
    let wire: Wire = primitive::circle(origin + radial * radius, origin, axis, 2);
    let face = builder::try_attach_plane(&[wire]).expect("planar cylinder cap");
    builder::extrude(&face, axis * height)
}

fn revolved_sphere(center: Point3, radius: f64) -> Solid {
    let vertex = builder::vertex(Point3::new(center.x, center.y + radius, center.z));
    let wire: Wire = builder::revolve(
        &vertex,
        center,
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let mut shell: Shell = builder::revolve_wire(
        &wire,
        center,
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        4,
    );
    let mut solid = Solid::try_new(vec![shell.clone()]).expect("revolved sphere shell");
    if solid.triangulation(0.01).to_polygon().volume() < 0.0 {
        shell.iter_mut().for_each(|face| {
            face.invert();
        });
        solid = Solid::try_new(vec![shell]).expect("revolved sphere shell");
    }
    solid
}

fn wavy_block(origin: [f64; 3], size: f64, amplitude: f64, height: f64) -> Solid {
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
                    Point3::new(
                        origin[0] + size * u,
                        origin[1] + size * v,
                        origin[2] + amplitude * (TAU * u).sin() * (TAU * v).sin(),
                    )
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

fn gauss_legendre(order: usize) -> Vec<(f64, f64)> {
    let mut nodes = vec![(0.0, 0.0); order];
    for (index, slot) in nodes.iter_mut().enumerate() {
        let mut z = (PI * (index as f64 + 0.75) / (order as f64 + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..64 {
            let (mut p1, mut p2) = (1.0, 0.0);
            for degree in 1..=order {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * degree - 1) as f64 * z * p2 - (degree - 1) as f64 * p3) / degree as f64;
            }
            derivative = order as f64 * (z * p1 - p2) / (z * z - 1.0);
            let next = z - p1 / derivative;
            if (next - z).abs() <= 1.0e-15 {
                z = next;
                break;
            }
            z = next;
        }
        let weight = 2.0 / ((1.0 - z * z) * derivative * derivative);
        *slot = (z, weight);
    }
    nodes.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
    nodes
}

fn project(surface: &Surface, point: Point3, hint: &mut Option<(f64, f64)>) -> Option<(f64, f64)> {
    let uv = surface.search_nearest_parameter(point, *hint, 100)?;
    *hint = Some(uv);
    Some(uv)
}

fn integrate_face_volume(
    surface: &Surface,
    face: &Face,
    gauss: &[(f64, f64)],
    panels: usize,
    inner_gauss: &[(f64, f64)],
) -> Option<f64> {
    let mut signed_area = 0.0;
    let mut min_v = f64::INFINITY;
    for wire in face.boundaries() {
        let mut polygon = Vec::new();
        let mut hint = None;
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for sample in 0..=8 {
                let t = t0 + (t1 - t0) * sample as f64 / 8.0;
                polygon.push(project(surface, curve.evaluate(t), &mut hint)?);
            }
        }
        for window in polygon.windows(2) {
            signed_area += 0.5 * (window[0].0 * window[1].1 - window[1].0 * window[0].1);
        }
        if let (Some(first), Some(last)) = (polygon.first(), polygon.last()) {
            signed_area += 0.5 * (last.0 * first.1 - first.0 * last.1);
        }
        for &(_, v) in &polygon {
            min_v = min_v.min(v);
        }
    }
    let v_ref = min_v;
    let flip = if signed_area < 0.0 { -1.0 } else { 1.0 };
    let mut total = 0.0;
    for wire in face.boundaries() {
        let mut hint = None;
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for panel in 0..panels {
                let a = t0 + (t1 - t0) * panel as f64 / panels as f64;
                let b = t0 + (t1 - t0) * (panel + 1) as f64 / panels as f64;
                let mid = 0.5 * (a + b);
                let half = 0.5 * (b - a);
                for &(x, w) in gauss {
                    let t = mid + half * x;
                    let uv = project(surface, curve.evaluate(t), &mut hint)?;
                    let su = surface.derivative_u(uv.0, uv.1);
                    let sv = surface.derivative_v(uv.0, uv.1);
                    let raw_tangent = curve.derivative(t);
                    let tangent = if raw_tangent.x.is_finite()
                        && raw_tangent.y.is_finite()
                        && raw_tangent.z.is_finite()
                    {
                        raw_tangent
                    } else {
                        let h = ((b - a) * 1.0e-5).max(1.0e-9);
                        let ta = (t - h).max(t0);
                        let tb = (t + h).min(t1);
                        (curve.evaluate(tb) - curve.evaluate(ta)) / (tb - ta)
                    };
                    let a11 = su.dot(su);
                    let a12 = su.dot(sv);
                    let a22 = sv.dot(sv);
                    let rhs1 = su.dot(tangent);
                    let rhs2 = sv.dot(tangent);
                    let det = a11 * a22 - a12 * a12;
                    if !det.is_finite() || det.abs() <= 1.0e-24 {
                        return None;
                    }
                    let u_prime = (a22 * rhs1 - a12 * rhs2) / det;
                    let inner_mid = 0.5 * (v_ref + uv.1);
                    let inner_half = 0.5 * (uv.1 - v_ref);
                    let mut antiderivative = 0.0;
                    for &(y, wy) in inner_gauss {
                        let wv = inner_mid + inner_half * y;
                        let fu = surface.derivative_u(uv.0, wv);
                        let fv = surface.derivative_v(uv.0, wv);
                        let normal = fu.cross(fv);
                        let integrand = surface.evaluate(uv.0, wv).to_vec().dot(normal) / 3.0;
                        antiderivative += wy * integrand;
                    }
                    antiderivative *= inner_half;
                    total -= antiderivative * u_prime * w * half;
                }
            }
        }
    }
    let orientation = if face.orientation() { 1.0 } else { -1.0 };
    Some(total * flip * orientation)
}

fn exact_brep_volume(solid: &Solid) -> f64 {
    let gauss = gauss_legendre(8);
    let inner = gauss_legendre(8);
    let mut volume = 0.0;
    for face in solid.face_iter() {
        let surface = face.surface();
        volume += integrate_face_volume(&surface, face, &gauss, 4, &inner)
            .expect("B-Rep volume integral");
    }
    volume.abs()
}

fn gwn_audit(
    solid: &Solid,
    mesh_tolerance: f64,
    probe_delta: f64,
    weld_tolerance: f64,
) -> (usize, usize, usize) {
    let mesh = solid.triangulation(mesh_tolerance).to_polygon();
    let positions = mesh.positions();
    let triangles: Vec<[usize; 3]> = mesh
        .faces()
        .triangle_iter()
        .map(|triangle| triangle.map(|vertex| vertex.pos))
        .collect();
    let mut welded: Vec<Point3> = Vec::new();
    let mut lookup = BTreeMap::<[i64; 3], usize>::new();
    let inverse = 1.0 / weld_tolerance.max(1.0e-15);
    let tri: Vec<[usize; 3]> = triangles
        .iter()
        .map(|triangle| {
            triangle.map(|index| {
                let point = positions[index];
                let key = [
                    (point.x * inverse).round() as i64,
                    (point.y * inverse).round() as i64,
                    (point.z * inverse).round() as i64,
                ];
                *lookup.entry(key).or_insert_with(|| {
                    welded.push(point);
                    welded.len() - 1
                })
            })
        })
        .collect();
    let winding = WindingMesh::new(&welded, &tri);
    let stride = tri.len().div_ceil(128).max(1);
    let (mut open, mut flipped, mut nested) = (0usize, 0usize, 0usize);
    for triangle in tri.iter().step_by(stride) {
        let [a, b, c] = triangle.map(|index| welded[index]);
        let normal = (b - a).cross(c - a);
        let length = normal.magnitude();
        if !length.is_finite() || length <= 0.0 {
            continue;
        }
        let unit = normal / length;
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        for side in [-1.0, 1.0] {
            let value = winding.winding_number(centroid + unit * (probe_delta * side));
            if !value.is_finite() || (value - value.round()).abs() > 0.05 {
                open += 1;
            }
            if value < -0.5 {
                flipped += 1;
            }
            if value.abs() > 1.05 {
                nested += 1;
            }
        }
    }
    (open, flipped, nested)
}

fn assert_valid_solid(label: &str, solid: &Solid, mesh_tol: f64, delta: f64, weld_tol: f64) {
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{label}: shell must be closed"
    );
    assert!(
        solid.is_geometric_consistent(),
        "{label}: geometric consistency failed"
    );
    assert_eq!(
        gwn_audit(solid, mesh_tol, delta, weld_tol),
        (0, 0, 0),
        "{label}: Antipodal GWN audit failed"
    );
}

fn assert_inclusion_exclusion(
    label: &str,
    a: &Solid,
    b: &Solid,
    mesh_tol: f64,
    delta: f64,
    weld_tol: f64,
) {
    let tolerance = boolean_tolerance(a, b);
    let union = truck_craft_solid::or(a, b, tolerance)
        .unwrap_or_else(|error| panic!("{label}: union refused: {error}"));
    let common = truck_craft_solid::and(a, b, tolerance)
        .unwrap_or_else(|error| panic!("{label}: intersection refused: {error}"));
    let difference = truck_craft_solid::difference(a, b, tolerance)
        .unwrap_or_else(|error| panic!("{label}: difference refused: {error}"));
    let partition = truck_craft_solid::or(&difference, &common, tolerance)
        .unwrap_or_else(|error| panic!("{label}: partition refused: {error}"));
    for (name, solid) in [
        ("union", &union),
        ("common", &common),
        ("difference", &difference),
        ("partition", &partition),
    ] {
        assert_valid_solid(&format!("{label} {name}"), solid, mesh_tol, delta, weld_tol);
    }
    let va = exact_brep_volume(a);
    let vb = exact_brep_volume(b);
    let vu = exact_brep_volume(&union);
    let vi = exact_brep_volume(&common);
    let vd = exact_brep_volume(&difference);
    let vp = exact_brep_volume(&partition);
    let inclusion = ((vu + vi) - (va + vb)).abs() / (va + vb).abs().max(f64::MIN_POSITIVE);
    assert!(
        inclusion <= 1.0e-6,
        "{label}: inclusion-exclusion residual {inclusion:.3e} (A={va:.9}, B={vb:.9}, U={vu:.9}, I={vi:.9})"
    );
    let partition_residual = (vp - va).abs() / va.abs().max(f64::MIN_POSITIVE);
    assert!(
        partition_residual <= 1.0e-6,
        "{label}: partition residual {partition_residual:.3e} (A={va:.9}, D={vd:.9}, I={vi:.9}, P={vp:.9})"
    );
}

fn mesh_hash(solid: &Solid, tolerance: f64) -> u64 {
    let mesh = solid.triangulation(tolerance).to_polygon();
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    let mut feed = |bytes: &[u8]| {
        bytes.iter().for_each(|byte| {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        });
    };
    for point in mesh.positions() {
        [point.x, point.y, point.z]
            .into_iter()
            .for_each(|value| feed(&value.to_bits().to_le_bytes()));
    }
    for triangle in mesh.faces().triangle_iter() {
        triangle
            .into_iter()
            .for_each(|vertex| feed(&(vertex.pos as u64).to_le_bytes()));
    }
    hash
}

#[test]
fn tangent_sphere_cylinder_inclusion_exclusion() {
    let sphere = revolved_sphere(Point3::origin(), 5.0);
    let cylinder = v011_cylinder([4.0, 0.0, -3.0], [0.0, 0.0, 1.0], 1.0, 6.0);
    assert_inclusion_exclusion(
        "tangent sphere-cylinder",
        &sphere,
        &cylinder,
        0.02,
        0.01,
        0.001,
    );
}

#[test]
fn mixed_coplanar_curved_corner_inclusion_exclusion() {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 5.0]);
    let corner = v011_cylinder([10.0, 8.0, 0.0], [0.0, 0.0, 1.0], 2.0, 5.0);
    assert_inclusion_exclusion(
        "mixed coplanar+curved corner",
        &block,
        &corner,
        0.05,
        0.01,
        0.001,
    );
    let tolerance = boolean_tolerance(&block, &corner);
    let single = {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("single thread pool");
        pool.install(|| truck_craft_solid::or(&block, &corner, tolerance).expect("single union"))
    };
    let multi = {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("four thread pool");
        pool.install(|| truck_craft_solid::or(&block, &corner, tolerance).expect("multi union"))
    };
    assert_eq!(
        mesh_hash(&single, 0.05),
        mesh_hash(&multi, 0.05),
        "mixed shared union must be bit-exact between 1 and 4 threads"
    );
}

#[test]
fn small_cylinder_raised_a_hundredth_common_exact() {
    let radius = 0.00075;
    let height = 0.0015;
    let lift = 0.000015;
    let lower = cylinder_on_axis(Point3::origin(), Vector3::unit_z(), radius, height, 0.0, 64);
    let raised = cylinder_on_axis(
        Point3::new(0.0, 0.0, lift),
        Vector3::unit_z(),
        radius,
        height,
        0.0,
        64,
    );
    let common = truck_craft_solid::and(&lower, &raised, 1.0e-6)
        .expect("micro cylinder common must succeed");
    assert_valid_solid("micro cylinder common", &common, 2.0e-6, 5.0e-7, 1.0e-7);
    let expected = PI * radius * radius * (height - lift);
    let measured = triangle_mesh_volume(&common.triangulation(2.0e-6).to_polygon());
    let relative = (measured - expected).abs() / expected;
    assert!(
        relative <= 5.0e-3,
        "micro cylinder common volume {measured:.9e} vs {expected:.9e} (relative {relative:.3e})"
    );
    let brep = exact_brep_volume(&common);
    let brep_relative = (brep - expected).abs() / expected;
    assert!(
        brep_relative <= 1.0e-4,
        "micro cylinder common B-Rep volume {brep:.9e} vs {expected:.9e} (relative {brep_relative:.3e})"
    );
}

#[test]
fn near_touching_grooves_and_thin_sphere_difference() {
    for gap in [1.0e-3_f64, 1.0e-4] {
        let block = cuboid([0.0, 0.0, 0.0], [1.2, 0.6, 0.4]);
        let first = v011_cylinder([0.3, -0.2, 0.4], [0.0, 1.0, 0.0], 0.1, 1.0);
        let second_center = 0.3 + 0.2 + gap;
        let second = v011_cylinder([second_center, -0.2, 0.4], [0.0, 1.0, 0.0], 0.1, 1.0);
        let tolerance = boolean_tolerance(&block, &first).min(boolean_tolerance(&first, &second));
        let first_cut = truck_craft_solid::difference(&block, &first, tolerance)
            .unwrap_or_else(|error| panic!("groove 1 gap={gap:.0e} refused: {error}"));
        let cut = truck_craft_solid::difference(&first_cut, &second, tolerance)
            .unwrap_or_else(|error| panic!("groove 2 gap={gap:.0e} refused: {error}"));
        assert_valid_solid(
            &format!("near-touching grooves gap={gap:.0e}"),
            &cut,
            (gap * 0.5).clamp(1.0e-5, 1.0e-2),
            gap * 0.1,
            (gap * 0.05).max(1.0e-6),
        );
    }

    let outer = revolved_sphere(Point3::origin(), 0.1);
    let inner = revolved_sphere(Point3::origin(), 0.1 - 1.0e-4);
    let tolerance = boolean_tolerance(&outer, &inner);
    let shell = truck_craft_solid::difference(&outer, &inner, tolerance)
        .expect("thin sphere difference must succeed");
    assert_valid_solid("thin sphere difference", &shell, 2.5e-5, 1.0e-5, 1.2e-6);
    let expected = 4.0 / 3.0 * PI * (0.1_f64.powi(3) - (0.1 - 1.0e-4_f64).powi(3));
    let measured = exact_brep_volume(&shell);
    let relative = (measured - expected).abs() / expected;
    assert!(
        relative <= 1.0e-5,
        "thin sphere difference volume {measured:.9e} vs {expected:.9e} (relative {relative:.3e})"
    );
}

#[test]
fn edge_and_vertex_shared_cubes_contract() {
    let base = cuboid([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
    let edge = cuboid([2.0, 2.0, 0.0], [4.0, 4.0, 2.0]);
    let vertex = cuboid([2.0, 2.0, 2.0], [4.0, 4.0, 4.0]);
    for (label, other) in [("edge-shared", &edge), ("vertex-shared", &vertex)] {
        let tolerance = boolean_tolerance(&base, other);
        assert!(
            truck_craft_solid::and(&base, other, tolerance).is_err(),
            "{label}: zero-volume intersection must fail closed"
        );
        let difference = truck_craft_solid::difference(&base, other, tolerance)
            .unwrap_or_else(|error| panic!("{label}: A minus B refused: {error}"));
        assert_valid_solid(
            &format!("{label} difference"),
            &difference,
            0.05,
            0.01,
            0.001,
        );
        let base_volume = triangle_mesh_volume(&base.triangulation(0.05).to_polygon());
        let difference_volume = triangle_mesh_volume(&difference.triangulation(0.05).to_polygon());
        assert!(
            (difference_volume - base_volume).abs() <= 1.0e-9,
            "{label}: A minus B changed volume ({difference_volume} vs {base_volume})"
        );
        let union = truck_craft_solid::or(&base, other, tolerance)
            .unwrap_or_else(|error| panic!("{label}: A union B refused: {error}"));
        assert_eq!(
            union.boundaries().len(),
            2,
            "{label}: union must keep both shells"
        );
        union.boundaries().iter().for_each(|shell| {
            assert_eq!(shell.shell_condition(), ShellCondition::Closed);
        });
    }
}

#[test]
fn nurbs_thin_wall_broadphase_perf_sanity() {
    let outer = wavy_block([-0.2, -0.2, -0.2], 0.4, 0.01, 0.4);
    let inner = builder::scaled(&outer, Point3::origin(), Vector3::new(0.95, 0.95, 0.95));
    let tolerance = boolean_tolerance(&outer, &inner);
    let started = Instant::now();
    let shell = truck_craft_solid::difference(&outer, &inner, tolerance)
        .expect("NURBS thin wall difference must succeed");
    let elapsed = started.elapsed();
    assert!(
        elapsed.as_secs_f64() < 60.0,
        "NURBS thin wall Boolean exceeded sanity budget: {elapsed:?}"
    );
    assert_valid_solid("NURBS thin wall", &shell, 0.0025, 0.001, 0.0002);
}

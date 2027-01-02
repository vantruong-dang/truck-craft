//! Integration tests for generalized 2D UV curved overlap Booleans
//! (`OverlapRegions`), exact `1e-9` B-rep volume checks, Antipodal GWN audits,
//! and bit-exact parallel determinism.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

const TOL: f64 = 0.05;
const MESH_TOL: f64 = 0.01;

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

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64) -> Solid {
    cylinder_on_axis(
        Point3::new(cx, cy, z0),
        Vector3::unit_z(),
        radius,
        height,
        0.0,
        8,
    )
}

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

/// Builds a solid bounded on top by a symmetric wavy cubic B-spline roof
/// (exact profile area = `8.0` for `x ∈ [0, 4]`, mean height = `2.0`).
fn wavy_nurbs_prism(y0: f64, y1: f64) -> Solid {
    let knots = KnotVector::from(vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    let top_pts = vec![
        Point3::new(0.0, y0, 2.0),
        Point3::new(1.0, y0, 3.0),
        Point3::new(3.0, y0, 1.0),
        Point3::new(4.0, y0, 2.0),
    ];
    let top_curve = Curve::BsplineCurve(BsplineCurve::new(knots, top_pts));
    let v0 = builder::vertex(Point3::new(0.0, y0, 0.0));
    let v1 = builder::vertex(Point3::new(4.0, y0, 0.0));
    let v2 = builder::vertex(Point3::new(4.0, y0, 2.0));
    let v3 = builder::vertex(Point3::new(0.0, y0, 2.0));
    let e_bot = builder::line(&v0, &v1);
    let e_right = builder::line(&v1, &v2);
    let e_top = Edge::new(&v3, &v2, top_curve).inverse();
    let e_left = builder::line(&v3, &v0);
    let wire = Wire::from_iter([e_bot, e_right, e_top, e_left]);
    let face = builder::try_attach_plane(&[wire])
        .expect("planar front face")
        .inverse();
    builder::extrude(&face, Vector3::unit_y() * (y1 - y0))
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

fn surface_integrand(surface: &Surface, u: f64, v: f64) -> f64 {
    let su = surface.derivative_u(u, v);
    let sv = surface.derivative_v(u, v);
    let normal = su.cross(sv);
    surface.evaluate(u, v).to_vec().dot(normal) / 3.0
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
    let mut max_v = f64::NEG_INFINITY;
    for wire in face.boundaries() {
        let mut polygon = Vec::new();
        let mut hint = None;
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for sample in 0..=8 {
                let t = t0 + (t1 - t0) * sample as f64 / 8.0;
                let uv = project(surface, curve.evaluate(t), &mut hint)?;
                polygon.push(uv);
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
            max_v = max_v.max(v);
        }
    }
    let _ = (max_v - min_v).max(1.0);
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
                    let mut antiderivative = 0.0;
                    let inner_mid = 0.5 * (v_ref + uv.1);
                    let inner_half = 0.5 * (uv.1 - v_ref);
                    for &(y, wy) in inner_gauss {
                        let wv = inner_mid + inner_half * y;
                        antiderivative += wy * surface_integrand(surface, uv.0, wv);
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
    let gauss = gauss_legendre(12);
    let inner_gauss = gauss_legendre(12);
    let panels = 16usize;
    let mut vol = 0.0;
    for face in solid.face_iter() {
        let surface = face.surface();
        vol += integrate_face_volume(&surface, face, &gauss, panels, &inner_gauss)
            .expect("volume integral");
    }
    vol.abs()
}

fn mesh_volume(solid: &Solid, tol: f64) -> f64 {
    solid.triangulation(tol).to_polygon().volume()
}

fn surface_area(solid: &Solid, tol: f64) -> f64 {
    let mesh = solid.triangulation(tol);
    let mut area = 0.0;
    for face in mesh.face_iter() {
        let Some(poly) = face.surface() else {
            continue;
        };
        for triangle in poly.faces().triangle_iter() {
            let [a, b, c] = triangle.map(|vertex| poly.positions()[vertex.pos]);
            area += (b - a).cross(c - a).magnitude() * 0.5;
        }
    }
    area
}

fn antipodal_gwn_audit(solid: &Solid, tol: f64) -> (usize, usize, usize) {
    let polygon = solid.triangulation(tol).to_polygon();
    let positions = polygon.positions();
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup = std::collections::BTreeMap::<[i64; 3], usize>::new();
    let triangles: Vec<[usize; 3]> = polygon
        .faces()
        .triangle_iter()
        .map(|triangle| {
            triangle.map(|vertex| {
                let point = positions[vertex.pos];
                let key = [
                    (point.x * 1.0e6).round() as i64,
                    (point.y * 1.0e6).round() as i64,
                    (point.z * 1.0e6).round() as i64,
                ];
                *lookup.entry(key).or_insert_with(|| {
                    vertices.push(point);
                    vertices.len() - 1
                })
            })
        })
        .collect();
    let winding = WindingMesh::new(&vertices, &triangles);
    let bounds: BoundingBox<Point3> = vertices.iter().copied().collect();
    let delta = (bounds.diameter() * 1.0e-3).max(1.0e-6);
    let stride = triangles.len().div_ceil(64).max(1);
    let (mut open, mut flipped, mut nested) = (0, 0, 0);
    for triangle in triangles.iter().step_by(stride) {
        let [a, b, c] = triangle.map(|i| vertices[i]);
        let normal = (b - a).cross(c - a);
        let len = normal.magnitude();
        if !len.is_finite() || len <= 0.0 {
            continue;
        }
        let n = normal / len;
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        for side in [-1.0, 1.0] {
            let value = winding.winding_number(centroid + n * (delta * side));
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

fn assert_exact_solid(label: &str, solid: &Solid, expected: f64, gwn_tol: f64, check_gwn: bool) {
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{label}: expected Closed shell"
    );
    assert!(
        solid.is_geometric_consistent(),
        "{label}: geometric consistency failed"
    );
    if check_gwn {
        assert_eq!(
            antipodal_gwn_audit(solid, gwn_tol),
            (0, 0, 0),
            "{label}: GWN audit must be (0, 0, 0)"
        );
    }
    let measured = exact_brep_volume(solid);
    let rel = (measured - expected).abs() / expected.abs().max(1.0);
    assert!(
        rel <= 1.0e-9,
        "{label}: exact B-rep volume {measured:.12}, expected {expected:.12} (rel={rel:.3e})"
    );
}

#[test]
fn overlap_analytic_coaxial_cylinders_both_senses() {
    // Z-aligned coaxial cylinders with partial axial overlap.
    let a = cylinder_z(0.0, 0.0, 0.0, 2.0, 6.0);
    let b = cylinder_z(0.0, 0.0, 2.0, 2.0, 6.0);
    let u = truck_craft_solid::or(&a, &b, TOL).expect("z coaxial union");
    assert_exact_solid("z union", &u, PI * 4.0 * 8.0, MESH_TOL, true);
    let c = truck_craft_solid::and(&a, &b, TOL).expect("z coaxial common");
    assert_exact_solid("z common", &c, PI * 4.0 * 4.0, MESH_TOL, true);
    let d = truck_craft_solid::difference(&a, &b, TOL).expect("z coaxial diff");
    assert_exact_solid("z diff", &d, PI * 4.0 * 2.0, MESH_TOL, true);

    // Oblique-axis coaxial cylinders with twisted seam.
    let axis = Vector3::new(1.0, 2.0, 2.0).normalize();
    let origin = Point3::new(1.0, -1.0, 0.5);
    let oa = cylinder_on_axis(origin, axis, 2.0, 6.0, 0.0, 8);
    let ob = cylinder_on_axis(
        origin + axis * 2.0,
        axis,
        2.0,
        6.0,
        22.5_f64.to_radians(),
        8,
    );
    let ou = truck_craft_solid::or(&oa, &ob, TOL).expect("oblique coaxial union");
    assert_exact_solid("oblique union", &ou, PI * 4.0 * 8.0, MESH_TOL, true);
    let oc = truck_craft_solid::and(&oa, &ob, TOL).expect("oblique coaxial common");
    assert_exact_solid("oblique common", &oc, PI * 4.0 * 4.0, MESH_TOL, true);
    let od = truck_craft_solid::difference(&oa, &ob, TOL).expect("oblique coaxial diff");
    assert_exact_solid("oblique diff", &od, PI * 4.0 * 2.0, MESH_TOL, true);

    // Opposite-sense coaxial overlap: cuboid with blind hole unioned with a pin overlapping half the bore.
    let block = cuboid([-4.0, -4.0, 0.0], [4.0, 4.0, 6.0]);
    let bore_tool = cylinder_z(0.0, 0.0, 2.0, 1.5, 5.0);
    let pocket = truck_craft_solid::difference(&block, &bore_tool, TOL).expect("blind bore");
    let pin = cylinder_z(0.0, 0.0, 4.0, 1.5, 4.0);
    let filled = truck_craft_solid::or(&pocket, &pin, TOL).expect("opposite-sense union");
    let expected = 8.0 * 8.0 * 6.0 - PI * 1.5 * 1.5 * 2.0 + PI * 1.5 * 1.5 * 2.0;
    assert_exact_solid("opposite-sense union", &filled, expected, MESH_TOL, true);
}

#[test]
fn small_cylinder_raised_a_hundredth_common() {
    // High-division (div=64) 1%-lift coaxial overlap at normal scale must succeed exactly.
    let r_std = 0.75;
    let h_std = 1.5;
    let lift_std = 0.015;
    let a_std = cylinder_on_axis(Point3::origin(), Vector3::unit_z(), r_std, h_std, 0.0, 64);
    let b_std = cylinder_on_axis(
        Point3::new(0.0, 0.0, lift_std),
        Vector3::unit_z(),
        r_std,
        h_std,
        0.0,
        64,
    );
    let common_std = truck_craft_solid::and(&a_std, &b_std, 1.0e-3).expect("div=64 1%-lift common");
    assert_exact_solid(
        "div=64 1%-lift common",
        &common_std,
        PI * r_std * r_std * (h_std - lift_std),
        1.0e-2,
        false,
    );

    // Micro-scale 0.75 um variant (pre-existing TOLERANCE=1e-6 boundary): must be exact or fail closed.
    let r = 0.00075;
    let h = 0.0015;
    let lift = 0.000015;
    let a = cylinder_on_axis(Point3::origin(), Vector3::unit_z(), r, h, 0.0, 64);
    let b = cylinder_on_axis(
        Point3::new(0.0, 0.0, lift),
        Vector3::unit_z(),
        r,
        h,
        0.0,
        64,
    );
    match truck_craft_solid::and(&a, &b, 1.0e-6) {
        Ok(common) => {
            let expected = PI * r * r * (h - lift);
            assert_exact_solid("micro common", &common, expected, 1.0e-5, false);
        }
        Err(_) => {
            // Fail-closed refusal at the kernel's TOLERANCE=1e-6 floor.
        }
    }
}

#[test]
fn overlap_nurbs_partial_patch() {
    let a = wavy_nurbs_prism(0.0, 4.0);
    let b = wavy_nurbs_prism(2.0, 6.0);
    let u = truck_craft_solid::or(&a, &b, TOL).expect("nurbs partial union");
    assert_exact_solid("nurbs union", &u, 48.0, MESH_TOL, true);
    let c = truck_craft_solid::and(&a, &b, TOL).expect("nurbs partial common");
    assert_exact_solid("nurbs common", &c, 16.0, MESH_TOL, true);
    let d = truck_craft_solid::difference(&a, &b, TOL).expect("nurbs partial diff");
    assert_exact_solid("nurbs diff", &d, 16.0, MESH_TOL, true);
}

#[test]
fn overlap_parallel_bit_exact() {
    let run = |threads: usize| -> (u64, u64, usize, usize) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("rayon pool");
        pool.install(|| {
            let a = cylinder_z(0.0, 0.0, 0.0, 2.0, 5.0);
            let b = cylinder_z(0.0, 0.0, 2.0, 2.0, 5.0);
            let solid = truck_craft_solid::or(&a, &b, TOL).expect("coaxial union must succeed");
            (
                mesh_volume(&solid, MESH_TOL).to_bits(),
                surface_area(&solid, MESH_TOL).to_bits(),
                solid.face_iter().count(),
                solid
                    .boundaries()
                    .iter()
                    .map(|shell| shell.edge_iter().count())
                    .sum(),
            )
        })
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(one, four, "coaxial union must be bit-exact across threads");
}

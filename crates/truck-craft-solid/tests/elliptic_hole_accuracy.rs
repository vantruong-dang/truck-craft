//! Accuracy lock for a block pierced by a scaled cylinder (elliptic hole).
//!
//! The block `[-12, 12] x [-8, 8] x [0, 8]` is cut by the elliptic cylinder
//! `x^2 / 36 + y^2 / 9 < 1` running along z. Closed-form volume and area are
//! checked at relative tolerance `1e-6` from the solid's own boundary surfaces
//! and trim loops, not from a fixed tessellation tolerance.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::WindingMesh;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::shell::ShellCondition;

const RELATIVE_TOLERANCE: f64 = 1.0e-6;

/// Complete elliptic integral of the second kind `E(m)` by the AGM.
fn elliptic_e(m: f64) -> f64 {
    let mut a = 1.0;
    let mut b = (1.0 - m).sqrt();
    let mut c = m.sqrt();
    let mut sum = 0.5 * c * c;
    let mut power = 0.5;
    while c > 1.0e-16 {
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        c = 0.5 * (a - b);
        a = next_a;
        b = next_b;
        power *= 2.0;
        sum += power * c * c;
    }
    let k = PI / (2.0 * a);
    k * (1.0 - sum)
}

fn elliptic_hole() -> Solid {
    let block = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(-12.0, -8.0, 0.0),
        Point3::new(12.0, 8.0, 8.0),
    ]));
    let origin = Point3::new(0.0, 0.0, -1.0);
    let rim: Wire = primitive::circle(Point3::new(0.0, 1.0, -1.0), origin, Vector3::unit_z(), 2);
    let base = builder::try_attach_plane(&[rim]).expect("cylinder base plane");
    let round = builder::extrude(&base, Vector3::unit_z() * 10.0);
    let elliptic = builder::scaled(
        &round,
        Point3::new(0.0, 0.0, 0.0),
        Vector3::new(6.0, 3.0, 1.0),
    );
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for p in block
        .vertex_iter()
        .chain(elliptic.vertex_iter())
        .map(|v| v.point())
    {
        min[0] = min[0].min(p.x);
        min[1] = min[1].min(p.y);
        min[2] = min[2].min(p.z);
        max[0] = max[0].max(p.x);
        max[1] = max[1].max(p.y);
        max[2] = max[2].max(p.z);
    }
    let diag =
        ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt();
    let tol = (1.0e-5 * diag).clamp(1.0e-6, 0.05);
    truck_craft_solid::difference(&block, &elliptic, tol).expect("elliptic hole difference")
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

fn surface_integrand(surface: &Surface, u: f64, v: f64, area: bool) -> f64 {
    let su = surface.derivative_u(u, v);
    let sv = surface.derivative_v(u, v);
    let normal = su.cross(sv);
    if area {
        normal.magnitude()
    } else {
        surface.evaluate(u, v).to_vec().dot(normal) / 3.0
    }
}

fn project(surface: &Surface, point: Point3, hint: &mut Option<(f64, f64)>) -> Option<(f64, f64)> {
    let uv = surface.search_nearest_parameter(point, *hint, 100)?;
    *hint = Some(uv);
    Some(uv)
}

/// Integrates `g` over a parametric face with Green's theorem in parameter
/// space, using the face's own trim loops and the reported face orientation.
fn integrate_face(
    surface: &Surface,
    face: &Face,
    area: bool,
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
                let point = curve.evaluate(t);
                let uv = project(surface, point, &mut hint)?;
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
    let span = (max_v - min_v).max(1.0);
    let v_ref = min_v - 0.05 * span;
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
                    let point = curve.evaluate(t);
                    let uv = project(surface, point, &mut hint)?;
                    let su = surface.derivative_u(uv.0, uv.1);
                    let sv = surface.derivative_v(uv.0, uv.1);
                    let tangent = curve.derivative(t);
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
                        antiderivative += wy * surface_integrand(surface, uv.0, wv, area);
                    }
                    antiderivative *= inner_half;
                    total -= antiderivative * u_prime * w * half;
                }
            }
        }
    }
    let orientation = if area || face.orientation() {
        1.0
    } else {
        -1.0
    };
    Some(total * flip * orientation)
}

fn solid_volume_and_area(solid: &Solid) -> (f64, f64) {
    let gauss = gauss_legendre(12);
    let inner_gauss = gauss_legendre(12);
    let panels = 24usize;
    let mut volume = 0.0;
    let mut area = 0.0;
    for face in solid.face_iter() {
        let surface = face.surface();
        area += integrate_face(&surface, face, true, &gauss, panels, &inner_gauss)
            .expect("area integral");
        volume += integrate_face(&surface, face, false, &gauss, panels, &inner_gauss)
            .expect("volume integral");
    }
    (volume.abs(), area)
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
    let mut flipped = 0usize;
    let mut open = 0usize;
    let mut nested = 0usize;
    for triangle in triangles.iter().step_by(stride) {
        let [a, b, c] = triangle.map(|index| vertices[index]);
        let normal = (b - a).cross(c - a);
        let length = normal.magnitude();
        if !length.is_finite() || length <= 0.0 {
            continue;
        }
        let normal = normal / length;
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        for side in [-1.0, 1.0] {
            let value = winding.winding_number(centroid + normal * (delta * side));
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
    (flipped, open, nested)
}

#[test]
fn elliptic_hole_volume_and_area_match_closed_form() {
    let elliptic_e_three_quarters = elliptic_e(0.75);
    assert!(
        (elliptic_e_three_quarters - 1.2110560275684595).abs() < 1.0e-14,
        "AGM E(3/4) = {elliptic_e_three_quarters}"
    );
    let expected_volume = 24.0 * 16.0 * 8.0 - PI * 6.0 * 3.0 * 8.0;
    let expected_area = 2.0 * (24.0 * 16.0 - PI * 6.0 * 3.0)
        + 2.0 * 8.0 * (24.0 + 16.0)
        + 8.0 * 4.0 * 6.0 * elliptic_e_three_quarters;

    let solid = elliptic_hole();
    assert!(
        solid.is_geometric_consistent(),
        "elliptic hole B-rep must be geometrically consistent"
    );
    assert_eq!(solid.boundaries().len(), 1, "elliptic hole has one shell");
    for shell in solid.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "elliptic hole shell must be closed and oriented"
        );
    }
    let (volume, area) = solid_volume_and_area(&solid);
    let volume_relative = (volume - expected_volume).abs() / expected_volume;
    let area_relative = (area - expected_area).abs() / expected_area;
    assert!(
        volume_relative <= RELATIVE_TOLERANCE,
        "volume {volume:.9} vs {expected_volume:.9} (relative {volume_relative:.3e})"
    );
    assert!(
        area_relative <= RELATIVE_TOLERANCE,
        "area {area:.9} vs {expected_area:.9} (relative {area_relative:.3e})"
    );
    assert_eq!(
        antipodal_gwn_audit(&solid, 0.02),
        (0, 0, 0),
        "elliptic hole antipodal GWN audit must be clean"
    );
}

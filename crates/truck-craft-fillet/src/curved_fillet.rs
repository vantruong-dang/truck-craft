//! Analytic curved-face filleting for coaxial circular rims (`Cylinder`,
//! `Sphere`, `Cone`, `Torus`), planar-hole rims (`hole-waist`), thin-slab
//! full-round edge consumption (`slab-half-round`), and closed cylinder-cylinder
//! Steinmetz tee intersections (`fillet_steinmetz_tee`).

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, SQRT_2};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::shell::ShellCondition;
use truck_craft_traits::{BoundedCurve, BoundedSurface, ParametricCurve, ParametricSurface};

use crate::error::FilletError;
use crate::types::{Curve, Edge, EdgeId, Face, Shell, Vertex, VertexId, Wire, consistent_edge};

type Result<T> = std::result::Result<T, FilletError>;

const AXIS_TOL: f64 = 1.0e-4;
const CONSUMPTION_TOL: f64 = 1.0e-5;

/// Detected analytic cylinder `(origin, unit_axis, radius, outward_radial_sign)`.
#[derive(Debug, Clone, Copy)]
struct AnalyticCylinder {
    origin: Point3,
    axis: Vector3,
    radius: f64,
    /// `+1.0` for an exterior cylinder wall, `-1.0` for an interior hole wall.
    radial_sign: f64,
    z_min: f64,
    z_max: f64,
}

/// Detected analytic plane `(origin, outward_unit_normal)`.
#[derive(Debug, Clone, Copy)]
struct AnalyticPlane {
    origin: Point3,
    normal: Vector3,
}

fn build_edge_face_map(shell: &Shell) -> FxHashMap<EdgeId, SmallVec<[usize; 2]>> {
    let mut map: FxHashMap<EdgeId, SmallVec<[usize; 2]>> = FxHashMap::default();
    for (face_idx, face) in shell.iter().enumerate() {
        for edge in face.edge_iter() {
            let entry = map.entry(edge.id()).or_default();
            if !entry.contains(&face_idx) {
                entry.push(face_idx);
            }
        }
    }
    map
}

fn ortho_frame(axis: Vector3) -> (Vector3, Vector3) {
    let seed = if axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = seed.cross(axis).normalize();
    let e2 = axis.cross(e1).normalize();
    (e1, e2)
}

fn fit_circle_3pts(p0: Point3, p1: Point3, p2: Point3) -> Option<(Point3, Vector3, f64)> {
    let a = p1 - p0;
    let b = p2 - p0;
    let n = a.cross(b);
    let n_len = n.magnitude();
    if !(n_len.is_finite() && n_len > 1.0e-9) {
        return None;
    }
    let axis = n / n_len;
    let a2 = a.magnitude2();
    let b2 = b.magnitude2();
    let denom = 2.0 * n_len * n_len;
    let center = p0 + n.cross(a * b2 - b * a2) / denom;
    let radius = (p0 - center).magnitude();
    if !(radius.is_finite() && radius > TOLERANCE) {
        return None;
    }
    Some((center, axis, radius))
}

fn detect_plane(face: &Face) -> Option<AnalyticPlane> {
    let surf = face.oriented_surface();
    let ((u0, u1), (v0, v1)) = surf.range_tuple();
    let cu = 0.5 * (u0 + u1);
    let cv = 0.5 * (v0 + v1);
    let origin = surf.subs(cu, cv);
    let n = surf.derivative_u(cu, cv).cross(surf.derivative_v(cu, cv));
    let n_len = n.magnitude();
    if !(n_len.is_finite() && n_len > 1.0e-9) {
        return None;
    }
    let normal = n / n_len;
    let scale = (u1 - u0)
        .abs()
        .max((v1 - v0).abs())
        .max(origin.to_vec().magnitude())
        .max(1.0);
    for iu in 0..=4 {
        let u = u0 + (u1 - u0) * iu as f64 / 4.0;
        for iv in 0..=4 {
            let v = v0 + (v1 - v0) * iv as f64 / 4.0;
            let p = surf.subs(u, v);
            if normal.dot(p - origin).abs() > 1.0e-5 * scale {
                return None;
            }
        }
    }
    Some(AnalyticPlane { origin, normal })
}

fn detect_cylinder_about_axis(
    face: &Face,
    origin: Point3,
    axis: Vector3,
    expected_radius: f64,
) -> Option<AnalyticCylinder> {
    let surf = face.oriented_surface();
    let ((u0, u1), (v0, v1)) = surf.range_tuple();
    let mut surf_z_min = f64::INFINITY;
    let mut surf_z_max = f64::NEG_INFINITY;
    let mut sign_sum = 0.0_f64;
    for iu in 0..=4 {
        let u = u0 + (u1 - u0) * iu as f64 / 4.0;
        for iv in 0..=4 {
            let v = v0 + (v1 - v0) * iv as f64 / 4.0;
            let p = surf.subs(u, v);
            let d = p - origin;
            let z = d.dot(axis);
            let rad_vec = d - axis * z;
            let r = rad_vec.magnitude();
            if (r - expected_radius).abs() > 1.0e-4 * expected_radius.max(1.0) {
                return None;
            }
            surf_z_min = surf_z_min.min(z);
            surf_z_max = surf_z_max.max(z);
            let n = surf.derivative_u(u, v).cross(surf.derivative_v(u, v));
            let n_len = n.magnitude();
            if n_len > 1.0e-9 && r > 1.0e-9 {
                let n_hat = n / n_len;
                let r_hat = rad_vec / r;
                if n_hat.dot(axis).abs() > 1.0e-3 {
                    return None;
                }
                sign_sum += n_hat.dot(r_hat);
            }
        }
    }
    // INVARIANT (WHY): Boolean-trimmed cylindrical faces retain their original
    // untrimmed tool surface parameter domain (e.g. drill height extending past
    // the plate). Measuring `[z_min, z_max]` from the face's trimmed boundary
    // edges rather than `surf.range_tuple()` keeps rebuilt cylinder rings seated
    // on the actual top/bottom planar faces so `is_geometric_consistent()` holds.
    // Guarded by `stage2g_2b_fillet_chamfer_roots::boolean_hole_rim_fillet_matrix`.
    let mut edge_z_min = f64::INFINITY;
    let mut edge_z_max = f64::NEG_INFINITY;
    for edge in face.edge_iter() {
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        for frac in [0.0, 0.5, 1.0] {
            let p = curve.evaluate(t0 + (t1 - t0) * frac);
            let z = (p - origin).dot(axis);
            edge_z_min = edge_z_min.min(z);
            edge_z_max = edge_z_max.max(z);
        }
    }
    let (z_min, z_max) = if edge_z_min.is_finite()
        && edge_z_max.is_finite()
        && edge_z_max > edge_z_min + TOLERANCE
    {
        (edge_z_min, edge_z_max)
    } else {
        (surf_z_min, surf_z_max)
    };
    if !z_max.is_finite()
        || !z_min.is_finite()
        || z_max <= z_min + TOLERANCE
        || sign_sum.abs() < 1.0e-6
    {
        return None;
    }
    Some(AnalyticCylinder {
        origin,
        axis,
        radius: expected_radius,
        radial_sign: if sign_sum >= 0.0 { 1.0 } else { -1.0 },
        z_min,
        z_max,
    })
}

/// Detects an arbitrary cylinder face from its surface samples (for general
/// cylinder-cylinder intersections such as a Steinmetz tee).
fn detect_general_cylinder(face: &Face) -> Option<AnalyticCylinder> {
    let surf = face.oriented_surface();
    let ((u0, u1), (v0, v1)) = surf.range_tuple();
    // Sample normals at interior points; on a cylinder all normals lie in a
    // plane perpendicular to the cylinder axis.
    let mut normals: Vec<Vector3> = Vec::with_capacity(9);
    for iu in [0.2, 0.5, 0.8] {
        let u = u0 + (u1 - u0) * iu;
        for iv in [0.2, 0.5, 0.8] {
            let v = v0 + (v1 - v0) * iv;
            let n = surf.derivative_u(u, v).cross(surf.derivative_v(u, v));
            let l = n.magnitude();
            if l > 1.0e-9 {
                normals.push(n / l);
            }
        }
    }
    // Find two non-parallel normals whose cross product gives the cylinder axis.
    let mut axis = None;
    for i in 0..normals.len() {
        for j in (i + 1)..normals.len() {
            let c = normals[i].cross(normals[j]);
            let l = c.magnitude();
            if l > 0.05 {
                axis = Some(c / l);
                break;
            }
        }
        if axis.is_some() {
            break;
        }
    }
    let axis = axis?;
    // Project 3 non-collinear sample points perpendicular to `axis` to fit the circle.
    let (e1, e2) = ortho_frame(axis);
    let proj = |p: Point3| -> Point3 {
        let x = p.to_vec().dot(e1);
        let y = p.to_vec().dot(e2);
        Point3::new(x, y, 0.0)
    };
    let mut pts = Vec::new();
    for &u in &[0.1, 0.5, 0.9] {
        for &v in &[0.1, 0.5, 0.9] {
            pts.push(surf.subs(u0 + (u1 - u0) * u, v0 + (v1 - v0) * v));
        }
    }
    let mut circle = None;
    'outer: for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            for k in (j + 1)..pts.len() {
                if let Some((c2, _, r)) = fit_circle_3pts(proj(pts[i]), proj(pts[j]), proj(pts[k]))
                {
                    circle = Some((c2, r));
                    break 'outer;
                }
            }
        }
    }
    let (c2, radius) = circle?;
    let origin = Point3::from_vec(e1 * c2.x + e2 * c2.y);
    detect_cylinder_about_axis(face, origin, axis, radius)
}

/// Multiplies two degree-(2, 2) Bernstein scalar nets into an exact degree-(4, 4) net.
fn mul_bernstein_2x2(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 5]; 5] {
    const B2: [f64; 3] = [1.0, 2.0, 1.0];
    const B4: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
    let mut out = [[0.0_f64; 5]; 5];
    for i1 in 0..3 {
        for i2 in 0..3 {
            let fi = (B2[i1] * B2[i2]) / B4[i1 + i2];
            for j1 in 0..3 {
                for j2 in 0..3 {
                    let fj = (B2[j1] * B2[j2]) / B4[j1 + j2];
                    out[i1 + i2][j1 + j2] += fi * fj * a[i1][j1] * b[i2][j2];
                }
            }
        }
    }
    out
}

/// Builds an exact pole-free degree-(2, 2) rational Bezier planar disk of
/// radius `r` at axial coordinate `z` around `(origin, axis)`, with corners
/// at azimuths `-pi/4, +pi/4, +3pi/4, -3pi/4` and outward normal `outward_sign * axis`.
fn build_exact_planar_disk_patch(
    origin: Point3,
    axis: Vector3,
    r: f64,
    z: f64,
    outward_sign: f64,
) -> NurbsSurface<Vector4> {
    let (e1, e2) = ortho_frame(axis);
    let center = origin + axis * z;
    let c = r * FRAC_1_SQRT_2;
    let s = r * SQRT_2;
    let we = FRAC_1_SQRT_2;

    let raw: [[(f64, f64, f64); 3]; 3] = [
        [(c, -c, 1.0), (s, 0.0, we), (c, c, 1.0)],
        [(0.0, -s, we), (0.0, 0.0, 1.0), (0.0, s, we)],
        [(-c, -c, 1.0), (-s, 0.0, we), (-c, c, 1.0)],
    ];
    let mut rows: Vec<Vec<Vector4>> = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| {
                    let (x, y, w) = raw[i][j];
                    let p = center + e1 * x + e2 * y;
                    Vector4::new(p.x * w, p.y * w, p.z * w, w)
                })
                .collect()
        })
        .collect();
    if outward_sign > 0.0 {
        let mut transposed = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                transposed[j][i] = rows[i][j];
            }
        }
        rows = transposed;
    }
    let s_knot = if r < 1.0e-2 {
        (2.0 * r).clamp(1.0e-6, 1.0)
    } else {
        1.0
    };
    let kv = KnotVector::from(vec![0.0, 0.0, 0.0, s_knot, s_knot, s_knot]);
    NurbsSurface::new(BsplineSurface::new((kv.clone(), kv), rows))
}

/// Builds an exact pole-free degree-(4, 4) rational Bezier spherical cap
/// of radius `radius` centered at `origin + axis * z_center`, bounded by the
/// latitude circle `(r_cap, z_cap)` with pole at `z_center + pole_sign * radius`.
fn build_exact_spherical_cap_patch(
    origin: Point3,
    axis: Vector3,
    z_center: f64,
    radius: f64,
    (r_cap, z_cap): (f64, f64),
    pole_sign: f64,
) -> NurbsSurface<Vector4> {
    let (e1, e2) = ortho_frame(axis);
    let sphere_center = origin + axis * z_center;
    let a = r_cap / (radius + pole_sign * (z_cap - z_center));
    let c = a * FRAC_1_SQRT_2;
    let s = a * SQRT_2;
    let we = FRAC_1_SQRT_2;

    let px: [[f64; 3]; 3] = [[c, s * we, c], [0.0, 0.0, 0.0], [-c, -s * we, -c]];
    let py: [[f64; 3]; 3] = [[-c, 0.0, c], [-s * we, 0.0, s * we], [-c, 0.0, c]];
    let pw: [[f64; 3]; 3] = [[1.0, we, 1.0], [we, 1.0, we], [1.0, we, 1.0]];

    let px_w = mul_bernstein_2x2(&px, &pw);
    let py_w = mul_bernstein_2x2(&py, &pw);
    let px2 = mul_bernstein_2x2(&px, &px);
    let py2 = mul_bernstein_2x2(&py, &py);
    let pw2 = mul_bernstein_2x2(&pw, &pw);

    let mut rows: Vec<Vec<Vector4>> = (0..5)
        .map(|i| {
            (0..5)
                .map(|j| {
                    let hx = 2.0 * radius * px_w[i][j];
                    let hy = 2.0 * radius * py_w[i][j];
                    let hz = pole_sign * radius * (pw2[i][j] - px2[i][j] - py2[i][j]);
                    let hw = pw2[i][j] + px2[i][j] + py2[i][j];
                    let p = sphere_center * hw + e1 * hx + e2 * hy + axis * hz;
                    Vector4::new(p.x, p.y, p.z, hw)
                })
                .collect()
        })
        .collect();
    if pole_sign > 0.0 {
        let mut transposed = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); 5]; 5];
        for i in 0..5 {
            for j in 0..5 {
                transposed[j][i] = rows[i][j];
            }
        }
        rows = transposed;
    }
    let s_knot = if r_cap < 1.0e-2 {
        (2.0 * r_cap).clamp(1.0e-6, 1.0)
    } else {
        1.0
    };
    let kv = KnotVector::from(vec![
        0.0, 0.0, 0.0, 0.0, 0.0, s_knot, s_knot, s_knot, s_knot, s_knot,
    ]);
    NurbsSurface::new(BsplineSurface::new((kv.clone(), kv), rows))
}

/// Builds one 90-degree quadrant (`q in 0..4`, azimuth `[-pi/4 + q*pi/2, +pi/4 + q*pi/2]`)
/// of an exact rational surface of revolution from a meridian profile `(r, z, w_u)`.
fn build_quarter_revolution_surface(
    origin: Point3,
    axis: Vector3,
    profile_rzw: &[(f64, f64, f64)],
    knot_u: KnotVector,
    quadrant: usize,
) -> NurbsSurface<Vector4> {
    let (e1, e2) = ortho_frame(axis);
    let a0 = -FRAC_PI_4 + (quadrant as f64) * FRAC_PI_2;
    let a1 = a0 + FRAC_PI_2;
    let a_mid = 0.5 * (a0 + a1);
    let d0 = e1 * a0.cos() + e2 * a0.sin();
    let dm = (e1 * a_mid.cos() + e2 * a_mid.sin()) * SQRT_2;
    let d1 = e1 * a1.cos() + e2 * a1.sin();

    let rows: Vec<Vec<Vector4>> = profile_rzw
        .iter()
        .map(|&(r, z, w_u)| {
            let c = origin + axis * z;
            let ring = [
                (c + d0 * r, 1.0),
                (c + dm * r, FRAC_1_SQRT_2),
                (c + d1 * r, 1.0),
            ];
            ring.into_iter()
                .map(|(p, w_v)| {
                    let wt = w_u * w_v;
                    Vector4::new(p.x * wt, p.y * wt, p.z * wt, wt)
                })
                .collect()
        })
        .collect();
    let knot_v = KnotVector::bezier_knot(2);
    NurbsSurface::new(BsplineSurface::new((knot_u, knot_v), rows))
}

/// Attempts to fillet a coaxial circular rim (cylinder top/bottom rim,
/// cylinder-rim-to-dome full consumption, or circular hole rim on a planar face).
///
/// Returns `Ok(true)` when handled, `Ok(false)` when `edge_ids` do not form a
/// coaxial circular rim, or `Err(...)` when the radius exceeds valid geometry.
pub(crate) fn try_fillet_coaxial_circular_rim(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    radius: f64,
) -> Result<bool> {
    if edge_ids.is_empty() || !radius.is_finite() || radius <= 0.0 {
        return Ok(false);
    }
    let edge_face_map = build_edge_face_map(shell);

    // Check that every selected edge lies on the same circle `(center, axis, r_rim)`.
    let mut ref_circle: Option<(Point3, Vector3, f64)> = None;
    let mut plane_faces: Vec<usize> = Vec::new();
    let mut cyl_faces: Vec<usize> = Vec::new();

    for &eid in edge_ids {
        let Some(faces) = edge_face_map.get(&eid) else {
            return Ok(false);
        };
        if faces.len() != 2 {
            return Ok(false);
        }
        let edge = shell[faces[0]]
            .edge_iter()
            .find(|e| e.id() == eid)
            .ok_or(FilletError::EdgeNotFound)?;
        let curve = edge.oriented_curve();
        let (t0, t1) = curve.range_tuple();
        let p0 = curve.evaluate(t0);
        let p1 = curve.evaluate(t0 + (t1 - t0) * 0.25);
        let p2 = curve.evaluate(t0 + (t1 - t0) * 0.5);
        let Some((c, ax, r)) = fit_circle_3pts(p0, p1, p2) else {
            return Ok(false);
        };
        let circle_ok = (0..=8).all(|i| {
            let t = t0 + (t1 - t0) * i as f64 / 8.0;
            let d = curve.evaluate(t) - c;
            let z = d.dot(ax);
            let rad = (d - ax * z).magnitude();
            z.abs() <= AXIS_TOL * r.max(1.0) && (rad - r).abs() <= AXIS_TOL * r.max(1.0)
        });
        if !circle_ok {
            return Ok(false);
        }
        if let Some((rc, rax, rr)) = ref_circle {
            if (c - rc).magnitude() > AXIS_TOL * rr.max(1.0)
                || ax.dot(rax).abs() < 1.0 - AXIS_TOL
                || (r - rr).abs() > AXIS_TOL * rr.max(1.0)
            {
                return Ok(false);
            }
        } else {
            ref_circle = Some((c, ax, r));
        }

        let (f0, f1) = (faces[0], faces[1]);
        let p0_plane = detect_plane(&shell[f0]);
        let p1_plane = detect_plane(&shell[f1]);
        match (p0_plane, p1_plane) {
            (Some(_), None) => {
                if !plane_faces.contains(&f0) {
                    plane_faces.push(f0);
                }
                if !cyl_faces.contains(&f1) {
                    cyl_faces.push(f1);
                }
            }
            (None, Some(_)) => {
                if !plane_faces.contains(&f1) {
                    plane_faces.push(f1);
                }
                if !cyl_faces.contains(&f0) {
                    cyl_faces.push(f0);
                }
            }
            _ => return Ok(false),
        }
    }

    let Some((center, raw_axis, r_rim)) = ref_circle else {
        return Ok(false);
    };
    if plane_faces.len() != 1 || cyl_faces.is_empty() {
        return Ok(false);
    }

    let plane_idx = plane_faces[0];
    let plane = detect_plane(&shell[plane_idx]).ok_or(FilletError::GeometryFailed {
        context: "circular rim planar face",
    })?;
    // Align axis with the planar face's outward normal and seat `center`
    // directly on `plane` so rebuilt top rings lie on `plane` to machine epsilon.
    let _ = raw_axis;
    let axis = plane.normal;
    let center = center - axis * (center - plane.origin).dot(axis);

    let mut cyl = detect_cylinder_about_axis(&shell[cyl_faces[0]], center, axis, r_rim)
        .ok_or(FilletError::VertexBlendUnsupported)?;
    for &ci in cyl_faces.iter().skip(1) {
        if let Some(other) = detect_cylinder_about_axis(&shell[ci], center, axis, r_rim) {
            cyl.z_min = cyl.z_min.min(other.z_min);
            cyl.z_max = cyl.z_max.max(other.z_max);
        }
    }
    let cyl_height = cyl.z_max - cyl.z_min;
    if radius >= cyl_height - TOLERANCE {
        return Err(FilletError::DegenerateEdge);
    }

    if cyl.radial_sign > 0.0 {
        // Exterior cylinder rim: `cylinder-rim` (r < R) or `cylinder-rim-to-dome` (r == R).
        fillet_exterior_cylinder_rim(
            shell, plane_idx, &cyl_faces, center, axis, r_rim, cyl, radius,
        )
    } else {
        // Interior hole rim on a planar face: `hole-waist`.
        fillet_planar_hole_rim(
            shell, plane_idx, &cyl_faces, edge_ids, center, axis, r_rim, cyl, radius,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn fillet_exterior_cylinder_rim(
    shell: &mut Shell,
    plane_idx: usize,
    cyl_faces: &[usize],
    center: Point3,
    axis: Vector3,
    r_rim: f64,
    cyl: AnalyticCylinder,
    radius: f64,
) -> Result<bool> {
    let tol = CONSUMPTION_TOL * r_rim.max(1.0);
    if radius > r_rim + tol {
        return Err(FilletError::DegenerateEdge);
    }
    let to_dome = (r_rim - radius).abs() <= tol;
    let z_bot = cyl.z_min;
    let z_cut = -radius;

    // Identify the bottom planar cap (if any) so we rebuild a clean 4-quadrant
    // watertight cylinder + torus/dome + bottom disk.
    let mut replaced: Vec<usize> = vec![plane_idx];
    replaced.extend_from_slice(cyl_faces);
    for (idx, face) in shell.iter().enumerate() {
        if replaced.contains(&idx) {
            continue;
        }
        if let Some(p) = detect_plane(face)
            && p.normal.dot(axis) < -1.0 + 1.0e-5
            && ((p.origin - center).dot(axis) - z_bot).abs() <= 1.0e-4 * r_rim.max(1.0)
        {
            replaced.push(idx);
        }
    }
    if replaced.len() != shell.len() {
        return Ok(false);
    }

    let (e1, e2) = ortho_frame(axis);
    let ring_vertices = |r: f64, z: f64| -> [Vertex; 4] {
        std::array::from_fn(|q| {
            let ang = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
            let p = center + axis * z + (e1 * ang.cos() + e2 * ang.sin()) * r;
            Vertex::new(p)
        })
    };

    // Lower cylinder from z_cut (u=0) down to z_bot (u=1) -> du goes -axis -> outward du x dv!
    let cyl_prof = [(r_rim, z_cut, 1.0), (r_rim, z_bot, 1.0)];
    let cyl_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
        build_quarter_revolution_surface(center, axis, &cyl_prof, KnotVector::bezier_knot(1), q)
    });

    let v_cut = ring_vertices(r_rim, z_cut);
    let v_bot = ring_vertices(r_rim, z_bot);
    let cut_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_cut[q],
            &v_cut[(q + 1) % 4],
            Curve::NurbsCurve(cyl_surfs[q].curve_v(0)),
        )
    });
    let bot_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_bot[q],
            &v_bot[(q + 1) % 4],
            Curve::NurbsCurve(cyl_surfs[q].curve_v(1)),
        )
    });
    let cyl_seams: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_cut[q],
            &v_bot[q],
            Curve::NurbsCurve(cyl_surfs[q].curve_u(0)),
        )
    });

    let mut new_faces: Vec<Face> = Vec::with_capacity(10);

    // 4 quarter-cylinder faces.
    for q in 0..4 {
        let qn = (q + 1) % 4;
        let wire = Wire::from(vec![
            cyl_seams[q].clone(),
            bot_ring[q].clone(),
            cyl_seams[qn].inverse(),
            cut_ring[q].inverse(),
        ]);
        let face = Face::try_new(vec![wire], cyl_surfs[q].clone()).map_err(|_| {
            FilletError::GeometryFailed {
                context: "build trimmed cylinder quadrant",
            }
        })?;
        new_faces.push(face);
    }

    // Exact pole-free bottom planar disk (normal -axis, wire CW around +axis = bot_ring.inverse).
    let bot_disk_surf = build_exact_planar_disk_patch(center, axis, r_rim, z_bot, -1.0);
    let bot_disk_wire = Wire::from(vec![
        bot_ring[3].inverse(),
        bot_ring[2].inverse(),
        bot_ring[1].inverse(),
        bot_ring[0].inverse(),
    ]);
    new_faces.push(
        Face::try_new(vec![bot_disk_wire], bot_disk_surf).map_err(|_| {
            FilletError::GeometryFailed {
                context: "build cylinder bottom disk",
            }
        })?,
    );

    if to_dome {
        // Full-round edge consumption: top planar disk is consumed and replaced
        // by an exact hemisphere split into 4 equatorial spherical bands
        // (latitude 0..45 deg) + 1 pole-free stereographic polar cap (45..90 deg)
        // so every corner has a non-singular Jacobian and zero self-intersections.
        let r_lat = r_rim * FRAC_1_SQRT_2;
        let z_lat = z_cut + r_rim * FRAC_1_SQRT_2;
        // Exact rational quadratic meridian arc from latitude 45 deg (u=0) down
        // to equator 0 deg (u=1): half-angle = pi/8, w_mid = cos(pi/8).
        let a_mid = std::f64::consts::FRAC_PI_8;
        let w_mid = a_mid.cos();
        let r_mid = (r_rim / w_mid) * a_mid.cos();
        let z_mid = z_cut + (r_rim / w_mid) * a_mid.sin();
        let band_prof = [
            (r_lat, z_lat, 1.0),
            (r_mid, z_mid, w_mid),
            (r_rim, z_cut, 1.0),
        ];
        let band_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
            build_quarter_revolution_surface(
                center,
                axis,
                &band_prof,
                KnotVector::bezier_knot(2),
                q,
            )
        });
        let v_lat = ring_vertices(r_lat, z_lat);
        let lat_ring: [Edge; 4] = std::array::from_fn(|q| {
            Edge::new(
                &v_lat[q],
                &v_lat[(q + 1) % 4],
                Curve::NurbsCurve(band_surfs[q].curve_v(0)),
            )
        });
        let band_seams: [Edge; 4] = std::array::from_fn(|q| {
            Edge::new(
                &v_lat[q],
                &v_cut[q],
                Curve::NurbsCurve(band_surfs[q].curve_u(0)),
            )
        });
        for q in 0..4 {
            let qn = (q + 1) % 4;
            let wire = Wire::from(vec![
                band_seams[q].clone(),
                cut_ring[q].clone(),
                band_seams[qn].inverse(),
                lat_ring[q].inverse(),
            ]);
            new_faces.push(
                Face::try_new(vec![wire], band_surfs[q].clone()).map_err(|_| {
                    FilletError::GeometryFailed {
                        context: "build cylinder dome equatorial band",
                    }
                })?,
            );
        }
        let cap_surf =
            build_exact_spherical_cap_patch(center, axis, z_cut, r_rim, (r_lat, z_lat), 1.0);
        let cap_wire = Wire::from(vec![
            lat_ring[0].clone(),
            lat_ring[1].clone(),
            lat_ring[2].clone(),
            lat_ring[3].clone(),
        ]);
        new_faces.push(Face::try_new(vec![cap_wire], cap_surf).map_err(|_| {
            FilletError::GeometryFailed {
                context: "build cylinder dome polar cap",
            }
        })?);
    } else {
        // Exact analytic quarter-torus from top ring (r_top, 0) at u=0 down to cut ring (r_rim, -r) at u=1.
        // du goes down (-axis) and outward (+r), so du x dv = r*(dr*axis - dz*e_r) points outward (+r, +axis)!
        let r_top = r_rim - radius;
        let torus_prof = [
            (r_top, 0.0, 1.0),
            (r_rim, 0.0, FRAC_1_SQRT_2),
            (r_rim, z_cut, 1.0),
        ];
        let torus_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
            build_quarter_revolution_surface(
                center,
                axis,
                &torus_prof,
                KnotVector::bezier_knot(2),
                q,
            )
        });
        let v_top = ring_vertices(r_top, 0.0);
        let top_ring: [Edge; 4] = std::array::from_fn(|q| {
            Edge::new(
                &v_top[q],
                &v_top[(q + 1) % 4],
                Curve::NurbsCurve(torus_surfs[q].curve_v(0)),
            )
        });
        let torus_seams: [Edge; 4] = std::array::from_fn(|q| {
            Edge::new(
                &v_top[q],
                &v_cut[q],
                Curve::NurbsCurve(torus_surfs[q].curve_u(0)),
            )
        });
        for q in 0..4 {
            let qn = (q + 1) % 4;
            let wire = Wire::from(vec![
                torus_seams[q].clone(),
                cut_ring[q].clone(),
                torus_seams[qn].inverse(),
                top_ring[q].inverse(),
            ]);
            new_faces.push(
                Face::try_new(vec![wire], torus_surfs[q].clone()).map_err(|_| {
                    FilletError::GeometryFailed {
                        context: "build cylinder rim quarter-torus",
                    }
                })?,
            );
        }
        // Exact pole-free trimmed top planar disk of radius `r_top`.
        let top_disk_surf = build_exact_planar_disk_patch(center, axis, r_top, 0.0, 1.0);
        let top_disk_wire = Wire::from(vec![
            top_ring[0].clone(),
            top_ring[1].clone(),
            top_ring[2].clone(),
            top_ring[3].clone(),
        ]);
        new_faces.push(
            Face::try_new(vec![top_disk_wire], top_disk_surf).map_err(|_| {
                FilletError::GeometryFailed {
                    context: "build cylinder trimmed top disk",
                }
            })?,
        );
    }

    let result: Shell = new_faces.into();
    if result.shell_condition() != ShellCondition::Closed {
        return Err(FilletError::GeometryFailed {
            context: "cylinder rim fillet produced non-closed shell",
        });
    }
    *shell = result;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn fillet_planar_hole_rim(
    shell: &mut Shell,
    plane_idx: usize,
    cyl_faces: &[usize],
    selected_edge_ids: &[EdgeId],
    center: Point3,
    axis: Vector3,
    r_hole: f64,
    cyl: AnalyticCylinder,
    radius: f64,
) -> Result<bool> {
    let _z_bot_initial = cyl.z_min;
    let z_cut = -radius;
    let r_top = r_hole + radius;

    // Locate the inner hole boundary wire on `plane_idx` containing `selected_edge_ids`,
    // and verify that the enlarged circle `r_top` stays inside the outer boundary.
    let plane_face = &shell[plane_idx];
    let boundaries = plane_face.boundaries();
    if boundaries.len() < 2 {
        return Ok(false);
    }
    let hole_wire_idx = boundaries
        .iter()
        .position(|w| w.edge_iter().any(|e| selected_edge_ids.contains(&e.id())))
        .ok_or(FilletError::EdgeNotFound)?;

    // Check clearance against all other boundary wires on `plane_idx`.
    for (wi, wire) in boundaries.iter().enumerate() {
        if wi == hole_wire_idx {
            continue;
        }
        for edge in wire.edge_iter() {
            let (f, b) = edge.ends();
            let pf = f.point() - center;
            let pb = b.point() - center;
            let af = pf - axis * pf.dot(axis);
            let ab = pb - axis * pb.dot(axis);
            let seg = ab - af;
            let seg_len2 = seg.magnitude2();
            let t = if seg_len2 > 1.0e-12 {
                (-af.dot(seg) / seg_len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest_dist = (af + seg * t).magnitude();
            if closest_dist <= r_top + TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
        }
    }

    // Find the bottom planar face sharing the bottom hole wire with `cyl_faces`.
    let edge_face_map = build_edge_face_map(shell);
    let mut bottom_plane_idx: Option<usize> = None;
    let mut bottom_hole_edge_ids: Vec<EdgeId> = Vec::new();
    for &ci in cyl_faces {
        for edge in shell[ci].edge_iter() {
            if selected_edge_ids.contains(&edge.id()) {
                continue;
            }
            if let Some(adj) = edge_face_map.get(&edge.id()) {
                for &fi in adj {
                    if fi != ci
                        && !cyl_faces.contains(&fi)
                        && fi != plane_idx
                        && let Some(p) = detect_plane(&shell[fi])
                        && p.normal.dot(axis) < -1.0 + 1.0e-5
                    {
                        bottom_plane_idx = Some(fi);
                        if !bottom_hole_edge_ids.contains(&edge.id()) {
                            bottom_hole_edge_ids.push(edge.id());
                        }
                    }
                }
            }
        }
    }
    let Some(bot_plane_idx) = bottom_plane_idx else {
        return Ok(false);
    };
    let bot_plane = detect_plane(&shell[bot_plane_idx]).ok_or(FilletError::GeometryFailed {
        context: "hole rim bottom planar face",
    })?;
    let z_bot = (bot_plane.origin - center).dot(axis);
    if !z_bot.is_finite() || z_bot >= -radius - TOLERANCE {
        return Err(FilletError::DegenerateEdge);
    }

    let (e1, e2) = ortho_frame(axis);
    let ring_vertices = |r: f64, z: f64| -> [Vertex; 4] {
        std::array::from_fn(|q| {
            let ang = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
            let p = center + axis * z + (e1 * ang.cos() + e2 * ang.sin()) * r;
            Vertex::new(p)
        })
    };

    // For an inward-facing hole cylinder (normal `-e_r`), `u` goes UP from `z_bot` (u=0)
    // to `z_cut` (u=1) so `du = +axis` and `du x dv = r * (-dz * e_r) = -r * e_r` (INWARD into hole)!
    let cyl_prof = [(r_hole, z_bot, 1.0), (r_hole, z_cut, 1.0)];
    let cyl_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
        build_quarter_revolution_surface(center, axis, &cyl_prof, KnotVector::bezier_knot(1), q)
    });

    // Inward-facing quarter-torus from `(r_hole, z_cut)` (u=0) UP and OUTWARD to `(r_top, 0)` (u=1):
    // `du` has `dr > 0, dz > 0`, so `du x dv = r * (+dr * axis - dz * e_r)` points `+axis` and `-e_r`
    // (OUTWARD from the solid into the hole/above the top plane)!
    let torus_prof = [
        (r_hole, z_cut, 1.0),
        (r_hole, 0.0, FRAC_1_SQRT_2),
        (r_top, 0.0, 1.0),
    ];
    let torus_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
        build_quarter_revolution_surface(center, axis, &torus_prof, KnotVector::bezier_knot(2), q)
    });

    let v_bot = ring_vertices(r_hole, z_bot);
    let v_cut = ring_vertices(r_hole, z_cut);
    let v_top = ring_vertices(r_top, 0.0);

    let bot_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_bot[q],
            &v_bot[(q + 1) % 4],
            Curve::NurbsCurve(cyl_surfs[q].curve_v(0)),
        )
    });
    let cut_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_cut[q],
            &v_cut[(q + 1) % 4],
            Curve::NurbsCurve(cyl_surfs[q].curve_v(1)),
        )
    });
    let top_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_top[q],
            &v_top[(q + 1) % 4],
            Curve::NurbsCurve(torus_surfs[q].curve_v(2)),
        )
    });
    let cyl_seams: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_bot[q],
            &v_cut[q],
            Curve::NurbsCurve(cyl_surfs[q].curve_u(0)),
        )
    });
    let torus_seams: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_cut[q],
            &v_top[q],
            Curve::NurbsCurve(torus_surfs[q].curve_u(0)),
        )
    });

    // Update top planar face: replace its inner hole wire with CW `top_ring.inverse()`.
    let mut top_wires = plane_face.boundaries();
    top_wires[hole_wire_idx] = Wire::from(vec![
        top_ring[3].inverse(),
        top_ring[2].inverse(),
        top_ring[1].inverse(),
        top_ring[0].inverse(),
    ]);
    let new_top_plane = Face::try_new(top_wires, plane_face.oriented_surface()).map_err(|_| {
        FilletError::GeometryFailed {
            context: "rebuild top planar face with filleted hole",
        }
    })?;

    // Update bottom planar face: replace its inner hole wire with CCW `bot_ring` (CW around -axis).
    let bot_face = &shell[bot_plane_idx];
    let mut bot_wires = bot_face.boundaries();
    let bot_hole_idx = bot_wires
        .iter()
        .position(|w| {
            w.edge_iter()
                .any(|e| bottom_hole_edge_ids.contains(&e.id()))
        })
        .ok_or(FilletError::EdgeNotFound)?;
    bot_wires[bot_hole_idx] = Wire::from(vec![
        bot_ring[0].clone(),
        bot_ring[1].clone(),
        bot_ring[2].clone(),
        bot_ring[3].clone(),
    ]);
    let new_bot_plane = Face::try_new(bot_wires, bot_face.oriented_surface()).map_err(|_| {
        FilletError::GeometryFailed {
            context: "rebuild bottom planar face with 4-quadrant hole",
        }
    })?;

    let mut new_faces: Vec<Face> = Vec::with_capacity(shell.len() + 8);
    for (idx, face) in shell.iter().enumerate() {
        if cyl_faces.contains(&idx) {
            continue;
        }
        if idx == plane_idx {
            new_faces.push(new_top_plane.clone());
        } else if idx == bot_plane_idx {
            new_faces.push(new_bot_plane.clone());
        } else {
            new_faces.push(face.clone());
        }
    }

    for q in 0..4 {
        let qn = (q + 1) % 4;
        let cyl_wire = Wire::from(vec![
            cyl_seams[q].clone(),
            cut_ring[q].clone(),
            cyl_seams[qn].inverse(),
            bot_ring[q].inverse(),
        ]);
        new_faces.push(
            Face::try_new(vec![cyl_wire], cyl_surfs[q].clone()).map_err(|_| {
                FilletError::GeometryFailed {
                    context: "build trimmed hole cylinder quadrant",
                }
            })?,
        );

        let torus_wire = Wire::from(vec![
            torus_seams[q].clone(),
            top_ring[q].clone(),
            torus_seams[qn].inverse(),
            cut_ring[q].inverse(),
        ]);
        new_faces.push(
            Face::try_new(vec![torus_wire], torus_surfs[q].clone()).map_err(|_| {
                FilletError::GeometryFailed {
                    context: "build hole waist quarter-torus",
                }
            })?,
        );
    }

    let result: Shell = new_faces.into();
    if result.shell_condition() != ShellCondition::Closed {
        return Err(FilletError::GeometryFailed {
            context: "hole waist fillet produced non-closed shell",
        });
    }
    *shell = result;
    Ok(true)
}

/// Attempts to fillet a closed Steinmetz tee intersection loop between two
/// perpendicular exterior cylinders (`R_branch < R_main`) on a closed shell.
///
/// Uses the exact rolling-ball offset intersection curve on both cylinders
/// (projected onto the main and branch cylinders) and 4 smooth rational
/// fillet patches around the saddle loop.
pub(crate) fn try_fillet_steinmetz_tee(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    radius: f64,
) -> Result<bool> {
    if edge_ids.is_empty()
        || !radius.is_finite()
        || radius <= 0.0
        || shell.shell_condition() != ShellCondition::Closed
    {
        return Ok(false);
    }
    let edge_face_map = build_edge_face_map(shell);

    // Collect the two distinct cylinder groups on either side of the selected loop.
    let mut main_cyl: Option<AnalyticCylinder> = None;
    let mut branch_cyl: Option<AnalyticCylinder> = None;
    let mut side_a_faces: Vec<usize> = Vec::new();
    let mut side_b_faces: Vec<usize> = Vec::new();

    for &eid in edge_ids {
        let Some(faces) = edge_face_map.get(&eid) else {
            return Ok(false);
        };
        if faces.len() != 2 {
            return Ok(false);
        }
        let Some(c0) = detect_general_cylinder(&shell[faces[0]]) else {
            return Ok(false);
        };
        let Some(c1) = detect_general_cylinder(&shell[faces[1]]) else {
            return Ok(false);
        };
        if c0.axis.dot(c1.axis).abs() > 1.0e-3 {
            return Ok(false);
        }
        let (big, small, big_idx, small_idx) = if c0.radius >= c1.radius {
            (c0, c1, faces[0], faces[1])
        } else {
            (c1, c0, faces[1], faces[0])
        };
        if main_cyl.is_none() {
            main_cyl = Some(big);
            branch_cyl = Some(small);
        }
        if !side_a_faces.contains(&big_idx) {
            side_a_faces.push(big_idx);
        }
        if !side_b_faces.contains(&small_idx) {
            side_b_faces.push(small_idx);
        }
    }

    let (Some(main), Some(branch)) = (main_cyl, branch_cyl) else {
        return Ok(false);
    };
    if branch.radius >= main.radius - TOLERANCE {
        return Err(FilletError::DegenerateEdge);
    }

    // Build orthonormal frame centered at the axes' intersection:
    // ez = main.axis, ex = branch.axis (pointing toward the branch), ey = ez x ex.
    let ez = main.axis.normalize();
    let mut ex = branch.axis.normalize();
    // Orient ex toward the branch centroid.
    let branch_mid = {
        let f = &shell[side_b_faces[0]];
        let s = f.oriented_surface();
        let ((u0, u1), (v0, v1)) = s.range_tuple();
        s.subs(0.5 * (u0 + u1), 0.5 * (v0 + v1))
    };
    let origin = {
        // Intersection of main axis line and branch axis line.
        let z_proj = (branch.origin - main.origin).dot(ez);
        main.origin + ez * z_proj
    };
    if (branch_mid - origin).dot(ex) < 0.0 {
        ex = -ex;
    }
    let ey = ez.cross(ex).normalize();

    let r_m = main.radius;
    let r_b = branch.radius;

    // Verify branch length and main height accommodate the fillet radius.
    let x_max = side_b_faces
        .iter()
        .flat_map(|&fi| shell[fi].edge_iter())
        .map(|e| (e.front().point() - origin).dot(ex))
        .fold(f64::NEG_INFINITY, f64::max);
    let x_saddle_max = ((r_m + radius).powi(2) - 0.0_f64).sqrt();
    if x_saddle_max >= x_max - TOLERANCE {
        return Err(FilletError::DegenerateEdge);
    }

    // Evaluate exact rolling-ball contact points and arc midpoint at angle `theta`
    // around the branch axis (`y = r cos(theta), z = r sin(theta)`).
    let eval_station = |theta: f64| -> (Point3, Point3, Point3, f64) {
        let (sin_t, cos_t) = theta.sin_cos();
        let yc = (r_b + radius) * cos_t;
        let zc = (r_b + radius) * sin_t;
        let xc = ((r_m + radius).powi(2) - yc * yc).max(0.0).sqrt();
        let center = origin + ex * xc + ey * yc + ez * zc;

        let scale_m = r_m / (r_m + radius);
        let p_main = origin + ex * (xc * scale_m) + ey * (yc * scale_m) + ez * zc;
        let p_branch = origin + ex * xc + ey * (r_b * cos_t) + ez * (r_b * sin_t);

        let u_m = (p_main - center) / radius;
        let u_b = (p_branch - center) / radius;
        let dot = u_m.dot(u_b).clamp(-1.0, 1.0);
        let w = ((1.0 + dot) * 0.5).sqrt();
        let p_mid = center + (u_m + u_b) * (radius / (1.0 + dot).max(1.0e-9));
        (p_main, p_mid, p_branch, w)
    };

    // Build 4 smooth quadrants around the saddle loop (`theta` in 4 x 90-deg spans).
    const SAMPLES_PER_QUAD: usize = 8;
    let quad_starts = [-FRAC_PI_4, FRAC_PI_4, 3.0 * FRAC_PI_4, 5.0 * FRAC_PI_4];

    let v_main: [Vertex; 4] = std::array::from_fn(|q| Vertex::new(eval_station(quad_starts[q]).0));
    let v_branch: [Vertex; 4] =
        std::array::from_fn(|q| Vertex::new(eval_station(quad_starts[q]).2));

    let mut fillet_surfs: Vec<NurbsSurface<Vector4>> = Vec::with_capacity(4);
    let mut main_loop_edges: Vec<Edge> = Vec::with_capacity(4);
    let mut branch_loop_edges: Vec<Edge> = Vec::with_capacity(4);
    let mut fillet_seams: Vec<Edge> = Vec::with_capacity(4);

    for q in 0..4 {
        let th0 = quad_starts[q];
        let mut row0: Vec<Vector4> = Vec::with_capacity(SAMPLES_PER_QUAD + 1);
        let mut row1: Vec<Vector4> = Vec::with_capacity(SAMPLES_PER_QUAD + 1);
        let mut row2: Vec<Vector4> = Vec::with_capacity(SAMPLES_PER_QUAD + 1);
        for s in 0..=SAMPLES_PER_QUAD {
            let th = th0 + FRAC_PI_2 * (s as f64 / SAMPLES_PER_QUAD as f64);
            let (pm, pmid, pb, w) = eval_station(th);
            row0.push(Vector4::new(pm.x, pm.y, pm.z, 1.0));
            row1.push(Vector4::new(pmid.x * w, pmid.y * w, pmid.z * w, w));
            row2.push(Vector4::new(pb.x, pb.y, pb.z, 1.0));
        }
        let knot_u = KnotVector::bezier_knot(2);
        let knot_v = KnotVector::uniform_knot(1, SAMPLES_PER_QUAD);
        let surf = NurbsSurface::new(BsplineSurface::new(
            (knot_u, knot_v),
            vec![row0, row1, row2],
        ));
        let qn = (q + 1) % 4;
        let e_main = consistent_edge(&v_main[q], &v_main[qn], Curve::NurbsCurve(surf.curve_v(0)))
            .ok_or(FilletError::GeometryFailed {
            context: "steinmetz main contact edge",
        })?;
        let e_branch = consistent_edge(
            &v_branch[q],
            &v_branch[qn],
            Curve::NurbsCurve(surf.curve_v(2)),
        )
        .ok_or(FilletError::GeometryFailed {
            context: "steinmetz branch contact edge",
        })?;
        let e_seam = consistent_edge(&v_main[q], &v_branch[q], Curve::NurbsCurve(surf.curve_u(0)))
            .ok_or(FilletError::GeometryFailed {
                context: "steinmetz fillet seam edge",
            })?;
        fillet_surfs.push(surf);
        main_loop_edges.push(e_main);
        branch_loop_edges.push(e_branch);
        fillet_seams.push(e_seam);
    }

    // Check outward normal of fillet_surfs[0]: at theta = 0, u goes main -> branch
    // (+ex, -ey/ez), v goes +theta (+ez). `du x dv` at theta=0: (+ex) x (+ez) = -ey?
    // Wait: at theta=0, p_main is at (x_m, r_b+r, 0), p_branch is at (x_c, r_b, 0),
    // so du points (+x, -y, 0) and dv points (0, 0, +z). `du x dv` points (-y, -x, 0)
    // which points INWARD toward the main cylinder! So invert fillet_surfs!
    let mut fillet_faces: Vec<Face> = Vec::with_capacity(4);
    for q in 0..4 {
        let qn = (q + 1) % 4;
        let mut surf = fillet_surfs[q].clone();
        // Probe normal at (0.5, 0.5) against outward direction (ex + ey*cos + ez*sin).
        let th_mid = quad_starts[q] + FRAC_PI_4;
        let outward_hint = ex + ey * th_mid.cos() + ez * th_mid.sin();
        let n = surf.normal(0.5, 0.5);
        let wire = if n.dot(outward_hint) >= 0.0 {
            Wire::from(vec![
                fillet_seams[q].clone(),
                branch_loop_edges[q].clone(),
                fillet_seams[qn].inverse(),
                main_loop_edges[q].inverse(),
            ])
        } else {
            surf.invert();
            Wire::from(vec![
                main_loop_edges[q].clone(),
                fillet_seams[qn].clone(),
                branch_loop_edges[q].inverse(),
                fillet_seams[q].inverse(),
            ])
        };
        fillet_faces.push(Face::try_new(vec![wire], surf).map_err(|_| {
            FilletError::GeometryFailed {
                context: "build steinmetz fillet face",
            }
        })?);
    }

    // Rebuild the main cylinder face(s) containing the inner saddle hole wire
    // (replacing the original saddle wire with `main_loop_edges`), and rebuild
    // the branch cylinder faces (replacing their saddle end edges with `branch_loop_edges`).
    // When `side_a_faces` has 1 face with an inner hole wire, replace that inner wire directly!
    if side_a_faces.len() != 1 {
        return Ok(false);
    }
    let main_face_idx = side_a_faces[0];
    let main_face = &shell[main_face_idx];
    let mut main_wires = main_face.boundaries();
    let hole_idx = main_wires
        .iter()
        .position(|w| w.edge_iter().any(|e| edge_ids.contains(&e.id())))
        .ok_or(FilletError::EdgeNotFound)?;

    // Determine whether fillet_faces used `main_loop_edges` forward or backward.
    let main_used_fwd_in_fillet = fillet_faces[0]
        .edge_iter()
        .find(|e| e.id() == main_loop_edges[0].id())
        .map(|e| e.orientation() == main_loop_edges[0].orientation())
        .unwrap_or(true);
    let main_hole_wire = if main_used_fwd_in_fillet {
        Wire::from(vec![
            main_loop_edges[3].inverse(),
            main_loop_edges[2].inverse(),
            main_loop_edges[1].inverse(),
            main_loop_edges[0].inverse(),
        ])
    } else {
        Wire::from(vec![
            main_loop_edges[0].clone(),
            main_loop_edges[1].clone(),
            main_loop_edges[2].clone(),
            main_loop_edges[3].clone(),
        ])
    };
    main_wires[hole_idx] = main_hole_wire;
    let new_main_face = Face::try_new(main_wires, main_face.oriented_surface()).map_err(|_| {
        FilletError::GeometryFailed {
            context: "rebuild steinmetz main cylinder face",
        }
    })?;

    // Find the branch end cap planar face at `x_max` and rebuild the 4 branch
    // cylinder quadrants cleanly from `branch_loop_edges` to the end cap!
    let mut branch_cap_idx: Option<usize> = None;
    for (idx, face) in shell.iter().enumerate() {
        if side_b_faces.contains(&idx) || idx == main_face_idx {
            continue;
        }
        if let Some(p) = detect_plane(face)
            && p.normal.dot(ex) > 1.0 - 1.0e-5
            && ((p.origin - origin).dot(ex) - x_max).abs() <= 1.0e-4 * r_b.max(1.0)
        {
            branch_cap_idx = Some(idx);
            break;
        }
    }
    let Some(cap_idx) = branch_cap_idx else {
        return Ok(false);
    };

    // Build 4 exact rational branch cylinder quadrants covering `[x_min_sad, x_max]`
    // trimmed by `branch_loop_edges` and `cap_edges`, plus an exact planar end cap at `x_max`.
    let v_cap: [Vertex; 4] = std::array::from_fn(|q| {
        let th = quad_starts[q];
        let p = origin + ex * x_max + ey * (r_b * th.cos()) + ez * (r_b * th.sin());
        Vertex::new(p)
    });
    // Build planar end cap at `x_max` in `(ey, ez)` frame with outward normal `+ex`.
    let cap_disk_surf = {
        let c = r_b * FRAC_1_SQRT_2;
        let s = r_b * SQRT_2;
        let we = FRAC_1_SQRT_2;
        let raw: [[(f64, f64, f64); 3]; 3] = [
            [(c, -c, 1.0), (s, 0.0, we), (c, c, 1.0)],
            [(0.0, -s, we), (0.0, 0.0, 1.0), (0.0, s, we)],
            [(-c, -c, 1.0), (-s, 0.0, we), (-c, c, 1.0)],
        ];
        let mut rows = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let (y, z, w) = raw[i][j];
                let p = origin + ex * x_max + ey * y + ez * z;
                rows[j][i] = Vector4::new(p.x * w, p.y * w, p.z * w, w);
            }
        }
        let kv = KnotVector::bezier_knot(2);
        NurbsSurface::new(BsplineSurface::new((kv.clone(), kv), rows))
    };

    let mut branch_faces: Vec<Face> = Vec::with_capacity(4);
    let mut cap_edges: Vec<Edge> = Vec::with_capacity(4);
    let mut branch_seams: Vec<Edge> = Vec::with_capacity(4);
    let mut branch_surfs: Vec<NurbsSurface<Vector4>> = Vec::with_capacity(4);

    let branch_used_fwd_in_fillet = fillet_faces[0]
        .edge_iter()
        .find(|e| e.id() == branch_loop_edges[0].id())
        .map(|e| e.orientation() == branch_loop_edges[0].orientation())
        .unwrap_or(false);

    let x_min_sad = ((r_m + radius).powi(2) - (r_b + radius).powi(2))
        .max(0.0)
        .sqrt()
        - 0.25 * r_b;

    for q in 0..4 {
        let th0 = quad_starts[q];
        let th1 = th0 + FRAC_PI_2;
        let thm = 0.5 * (th0 + th1);
        let d0 = ey * th0.cos() + ez * th0.sin();
        let dm = (ey * thm.cos() + ez * thm.sin()) * SQRT_2;
        let d1 = ey * th1.cos() + ez * th1.sin();
        let ring = |x: f64| -> Vec<Vector4> {
            let c = origin + ex * x;
            [
                (c + d0 * r_b, 1.0),
                (c + dm * r_b, FRAC_1_SQRT_2),
                (c + d1 * r_b, 1.0),
            ]
            .into_iter()
            .map(|(p, w)| Vector4::new(p.x * w, p.y * w, p.z * w, w))
            .collect()
        };
        // Exact rational cylinder surface: u=0 at x_max, u=1 at x_min_sad -> du = -ex,
        // dv = +theta -> `du x dv` points radially outward!
        let surf = NurbsSurface::new(BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
            vec![ring(x_max), ring(x_min_sad)],
        ));
        let qn = (q + 1) % 4;
        let e_cap = consistent_edge(&v_cap[q], &v_cap[qn], Curve::NurbsCurve(surf.curve_v(0)))
            .ok_or(FilletError::GeometryFailed {
                context: "steinmetz branch cap edge",
            })?;
        let line_seam = NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(1),
            vec![
                Vector4::new(
                    v_cap[q].point().x,
                    v_cap[q].point().y,
                    v_cap[q].point().z,
                    1.0,
                ),
                Vector4::new(
                    v_branch[q].point().x,
                    v_branch[q].point().y,
                    v_branch[q].point().z,
                    1.0,
                ),
            ],
        ));
        let e_seam = consistent_edge(&v_cap[q], &v_branch[q], Curve::NurbsCurve(line_seam)).ok_or(
            FilletError::GeometryFailed {
                context: "steinmetz branch seam edge",
            },
        )?;
        cap_edges.push(e_cap);
        branch_seams.push(e_seam);
        branch_surfs.push(surf);
    }

    for q in 0..4 {
        let qn = (q + 1) % 4;
        let mut surf = branch_surfs[q].clone();
        let wire = if !branch_used_fwd_in_fillet {
            // Fillet used branch_loop_edges backward -> branch cylinder uses it forward!
            Wire::from(vec![
                branch_seams[q].clone(),
                branch_loop_edges[q].clone(),
                branch_seams[qn].inverse(),
                cap_edges[q].inverse(),
            ])
        } else {
            surf.invert();
            Wire::from(vec![
                cap_edges[q].clone(),
                branch_seams[qn].clone(),
                branch_loop_edges[q].inverse(),
                branch_seams[q].inverse(),
            ])
        };
        branch_faces.push(Face::try_new(vec![wire], surf).map_err(|_| {
            FilletError::GeometryFailed {
                context: "build steinmetz branch cylinder quadrant",
            }
        })?);
    }

    let cap_wire = if !branch_used_fwd_in_fillet {
        Wire::from(vec![
            cap_edges[0].clone(),
            cap_edges[1].clone(),
            cap_edges[2].clone(),
            cap_edges[3].clone(),
        ])
    } else {
        Wire::from(vec![
            cap_edges[3].inverse(),
            cap_edges[2].inverse(),
            cap_edges[1].inverse(),
            cap_edges[0].inverse(),
        ])
    };
    let cap_face =
        Face::try_new(vec![cap_wire], cap_disk_surf).map_err(|_| FilletError::GeometryFailed {
            context: "build steinmetz branch end cap",
        })?;

    let mut new_faces: Vec<Face> = Vec::with_capacity(shell.len() + 8);
    for (idx, face) in shell.iter().enumerate() {
        if side_b_faces.contains(&idx) || idx == cap_idx {
            continue;
        }
        if idx == main_face_idx {
            new_faces.push(new_main_face.clone());
        } else {
            new_faces.push(face.clone());
        }
    }
    new_faces.extend(fillet_faces);
    new_faces.extend(branch_faces);
    new_faces.push(cap_face);

    let result: Shell = new_faces.into();
    if result.shell_condition() != ShellCondition::Closed {
        return Err(FilletError::GeometryFailed {
            context: "steinmetz tee fillet produced non-closed shell",
        });
    }
    *shell = result;
    Ok(true)
}

/// Attempts full-round edge consumption on a thin planar slab when two parallel
/// selected edges bound a narrow planar face of width `W == 2 * radius`.
pub(crate) fn try_fillet_slab_full_round(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    radius: f64,
) -> Result<bool> {
    if edge_ids.len() != 2 || !radius.is_finite() || radius <= 0.0 {
        return Ok(false);
    }
    let edge_face_map = build_edge_face_map(shell);
    let Some(f0) = edge_face_map.get(&edge_ids[0]) else {
        return Ok(false);
    };
    let Some(f1) = edge_face_map.get(&edge_ids[1]) else {
        return Ok(false);
    };
    if f0.len() != 2 || f1.len() != 2 {
        return Ok(false);
    }

    // Find the shared narrow face between the two selected edges.
    let Some(&narrow_idx) = f0.iter().find(|fi| f1.contains(fi)) else {
        return Ok(false);
    };
    let top_idx = *f0
        .iter()
        .find(|&&fi| fi != narrow_idx)
        .ok_or(FilletError::EdgeNotFound)?;
    let bot_idx = *f1
        .iter()
        .find(|&&fi| fi != narrow_idx)
        .ok_or(FilletError::EdgeNotFound)?;
    if top_idx == bot_idx {
        return Ok(false);
    }

    let (Some(p_narrow), Some(p_top), Some(p_bot)) = (
        detect_plane(&shell[narrow_idx]),
        detect_plane(&shell[top_idx]),
        detect_plane(&shell[bot_idx]),
    ) else {
        return Ok(false);
    };
    // `top` and `bot` must be parallel opposite faces perpendicular to `narrow`.
    if p_top.normal.dot(p_bot.normal) > -1.0 + 1.0e-5
        || p_top.normal.dot(p_narrow.normal).abs() > 1.0e-5
    {
        return Ok(false);
    }

    let width = (p_top.origin - p_bot.origin).dot(p_top.normal).abs();
    let tol = CONSUMPTION_TOL * width.max(1.0);
    if (2.0 * radius - width).abs() > tol {
        return Ok(false);
    }

    let e_top = shell[narrow_idx]
        .edge_iter()
        .find(|e| e.id() == edge_ids[0])
        .ok_or(FilletError::EdgeNotFound)?;
    let e_bot = shell[narrow_idx]
        .edge_iter()
        .find(|e| e.id() == edge_ids[1])
        .ok_or(FilletError::EdgeNotFound)?;

    let (vt0, vt1) = e_top.ends();
    let (vb_a, vb_b) = e_bot.ends();
    let (vb0, vb1) = if vt0.point().distance(vb_a.point()) <= vt0.point().distance(vb_b.point()) {
        (vb_a, vb_b)
    } else {
        (vb_b, vb_a)
    };

    // Inward direction into top/bot faces is `-p_narrow.normal`.
    let t_in = -p_narrow.normal;
    let vt0_new = Vertex::new(vt0.point() + t_in * radius);
    let vt1_new = Vertex::new(vt1.point() + t_in * radius);
    let vb0_new = Vertex::new(vb0.point() + t_in * radius);
    let vb1_new = Vertex::new(vb1.point() + t_in * radius);
    let vm0 = Vertex::new(0.5 * (vt0.point().to_vec() + vb0.point().to_vec()).into_point());
    let vm1 = Vertex::new(0.5 * (vt1.point().to_vec() + vb1.point().to_vec()).into_point());

    let line = |a: Point3, b: Point3| {
        NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(1),
            vec![
                Vector4::new(a.x, a.y, a.z, 1.0),
                Vector4::new(b.x, b.y, b.z, 1.0),
            ],
        ))
    };
    let quarter_arc = |center: Point3, u0: Vector3, u1: Vector3| -> Vec<Vector4> {
        let p0 = center + u0 * radius;
        let pm = center + (u0 + u1) * radius;
        let p1 = center + u1 * radius;
        let w = FRAC_1_SQRT_2;
        vec![
            Vector4::new(p0.x, p0.y, p0.z, 1.0),
            Vector4::new(pm.x * w, pm.y * w, pm.z * w, w),
            Vector4::new(p1.x, p1.y, p1.z, 1.0),
        ]
    };

    let c0 = Point3::from_vec(0.5 * (vt0_new.point().to_vec() + vb0_new.point().to_vec()));
    let c1 = Point3::from_vec(0.5 * (vt1_new.point().to_vec() + vb1_new.point().to_vec()));
    let n_top = p_top.normal;
    let n_mid = p_narrow.normal;
    let n_bot = p_bot.normal;

    let arc_top0 = quarter_arc(c0, n_top, n_mid);
    let arc_top1 = quarter_arc(c1, n_top, n_mid);
    let arc_bot0 = quarter_arc(c0, n_mid, n_bot);
    let arc_bot1 = quarter_arc(c1, n_mid, n_bot);

    let cyl_top_surf = NurbsSurface::new(BsplineSurface::new(
        (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
        vec![arc_top0.clone(), arc_top1.clone()],
    ));
    let cyl_bot_surf = NurbsSurface::new(BsplineSurface::new(
        (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
        vec![arc_bot0.clone(), arc_bot1.clone()],
    ));

    let e_rail_top = consistent_edge(
        &vt0_new,
        &vt1_new,
        Curve::NurbsCurve(line(vt0_new.point(), vt1_new.point())),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "slab full-round top rail",
    })?;
    let e_rail_mid = consistent_edge(
        &vm0,
        &vm1,
        Curve::NurbsCurve(line(vm0.point(), vm1.point())),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "slab full-round mid rail",
    })?;
    let e_rail_bot = consistent_edge(
        &vb0_new,
        &vb1_new,
        Curve::NurbsCurve(line(vb0_new.point(), vb1_new.point())),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "slab full-round bot rail",
    })?;

    let e_arc_top0 = consistent_edge(
        &vt0_new,
        &vm0,
        Curve::NurbsCurve(NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(2),
            arc_top0,
        ))),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "slab full-round arc top 0",
    })?;
    let e_arc_top1 = consistent_edge(
        &vt1_new,
        &vm1,
        Curve::NurbsCurve(NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(2),
            arc_top1,
        ))),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "slab full-round arc top 1",
    })?;
    let e_arc_bot0 = consistent_edge(
        &vm0,
        &vb0_new,
        Curve::NurbsCurve(NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(2),
            arc_bot0,
        ))),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "slab full-round arc bot 0",
    })?;
    let e_arc_bot1 = consistent_edge(
        &vm1,
        &vb1_new,
        Curve::NurbsCurve(NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(2),
            arc_bot1,
        ))),
    )
    .ok_or(FilletError::GeometryFailed {
        context: "slab full-round arc bot 1",
    })?;

    let orient_cyl = |mut surf: NurbsSurface<Vector4>,
                      mut loop_edges: Vec<Edge>,
                      outward: Vector3|
     -> Result<Face> {
        let n = surf.normal(0.5, 0.5);
        if n.dot(outward) < 0.0 {
            surf.invert();
            loop_edges.reverse();
            loop_edges.iter_mut().for_each(|e| {
                e.invert();
            });
        }
        Face::try_new(vec![Wire::from(loop_edges)], surf).map_err(|_| FilletError::GeometryFailed {
            context: "slab full-round cylinder face",
        })
    };

    // Verify wire orientation matches surface normal using Newell normal.
    let build_cyl_face = |mut surf: NurbsSurface<Vector4>,
                          mut loop_edges: Vec<Edge>,
                          outward: Vector3|
     -> Result<Face> {
        if surf.normal(0.5, 0.5).dot(outward) < 0.0 {
            surf.invert();
        }
        let mut newell = Vector3::zero();
        let pts: Vec<Point3> = loop_edges
            .iter()
            .flat_map(|e| {
                let c = e.oriented_curve();
                let (t0, t1) = c.range_tuple();
                [c.subs(t0), c.subs(0.5 * (t0 + t1))]
            })
            .collect();
        for i in 0..pts.len() {
            newell += pts[i].to_vec().cross(pts[(i + 1) % pts.len()].to_vec());
        }
        if newell.dot(outward) < 0.0 {
            loop_edges.reverse();
            loop_edges.iter_mut().for_each(|e| {
                e.invert();
            });
        }
        let _ = orient_cyl;
        Face::try_new(vec![Wire::from(loop_edges)], surf).map_err(|_| FilletError::GeometryFailed {
            context: "slab full-round cylinder face",
        })
    };

    let cyl_top_face = build_cyl_face(
        cyl_top_surf,
        vec![
            e_rail_top.clone(),
            e_arc_top1.clone(),
            e_rail_mid.inverse(),
            e_arc_top0.inverse(),
        ],
        (n_top + n_mid).normalize(),
    )?;
    let cyl_bot_face = build_cyl_face(
        cyl_bot_surf,
        vec![
            e_rail_mid.clone(),
            e_arc_bot1.clone(),
            e_rail_bot.inverse(),
            e_arc_bot0.inverse(),
        ],
        (n_mid + n_bot).normalize(),
    )?;

    // Build shortened edge replacements for the 4 edges incident to vt0, vt1, vb0, vb1
    // on `top_idx` and `bot_idx`, and locate the 2 vanished width edges on `narrow_idx`.
    let narrow_width_ids: Vec<EdgeId> = shell[narrow_idx]
        .edge_iter()
        .filter(|e| e.id() != edge_ids[0] && e.id() != edge_ids[1])
        .map(|e| e.id())
        .collect();

    let mut shortened: FxHashMap<EdgeId, (VertexId, VertexId, Edge)> = FxHashMap::default();
    let trim_specs = [
        (top_idx, edge_ids[0], vt0.id(), &vt0_new),
        (top_idx, edge_ids[0], vt1.id(), &vt1_new),
        (bot_idx, edge_ids[1], vb0.id(), &vb0_new),
        (bot_idx, edge_ids[1], vb1.id(), &vb1_new),
    ];
    for (fi, skip_eid, old_vid, new_v) in trim_specs {
        for edge in shell[fi].edge_iter() {
            if edge.id() == skip_eid {
                continue;
            }
            let af = edge.absolute_front();
            let ab = edge.absolute_back();
            let (nf, nb) = if af.id() == old_vid {
                (new_v.clone(), ab.clone())
            } else if ab.id() == old_vid {
                (af.clone(), new_v.clone())
            } else {
                continue;
            };
            if nf.point().distance(nb.point()) <= TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
            let new_e = consistent_edge(&nf, &nb, Curve::NurbsCurve(line(nf.point(), nb.point())))
                .ok_or(FilletError::GeometryFailed {
                    context: "slab shortened neighbor edge",
                })?;
            shortened.insert(edge.id(), (af.id(), ab.id(), new_e));
        }
    }

    let orient_matching = |e: &Edge, start_id: VertexId| -> Edge {
        if e.front().id() == start_id {
            e.clone()
        } else {
            e.inverse()
        }
    };

    let mut new_faces: Vec<Face> = Vec::with_capacity(shell.len() + 1);
    for (idx, face) in shell.iter().enumerate() {
        if idx == narrow_idx {
            // Consumed narrow face is removed.
            continue;
        }
        let mut new_wires: Vec<Wire> = Vec::new();
        for boundary in face.boundaries() {
            let orig: Vec<Edge> = boundary.edge_iter().cloned().collect();
            let mut out: Vec<Edge> = Vec::with_capacity(orig.len() + 1);
            for e in &orig {
                if e.id() == edge_ids[0] {
                    let start = if e.front().id() == vt0.id() {
                        vt0_new.id()
                    } else {
                        vt1_new.id()
                    };
                    out.push(orient_matching(&e_rail_top, start));
                } else if e.id() == edge_ids[1] {
                    let start = if e.front().id() == vb0.id() {
                        vb0_new.id()
                    } else {
                        vb1_new.id()
                    };
                    out.push(orient_matching(&e_rail_bot, start));
                } else if narrow_width_ids.contains(&e.id()) {
                    // Replace vanished width edge on side face with the 2 quarter-circle arcs.
                    let is_side0 = e.front().id() == vt0.id() || e.back().id() == vt0.id();
                    let (a_top, a_bot) = if is_side0 {
                        (&e_arc_top0, &e_arc_bot0)
                    } else {
                        (&e_arc_top1, &e_arc_bot1)
                    };
                    if e.front().id() == vt0.id() || e.front().id() == vt1.id() {
                        out.push(a_top.clone());
                        out.push(a_bot.clone());
                    } else {
                        out.push(a_bot.inverse());
                        out.push(a_top.inverse());
                    }
                } else if let Some((orig_f, orig_b, rep)) = shortened.get(&e.id()) {
                    if e.front().id() == *orig_f {
                        out.push(rep.clone());
                    } else if e.front().id() == *orig_b {
                        out.push(rep.inverse());
                    } else {
                        out.push(rep.clone());
                    }
                } else {
                    out.push(e.clone());
                }
            }
            new_wires.push(Wire::from(out));
        }
        let rebuilt = Face::try_new(new_wires, face.oriented_surface()).map_err(|_| {
            FilletError::GeometryFailed {
                context: "rebuild face after slab full-round consumption",
            }
        })?;
        new_faces.push(rebuilt);
    }
    new_faces.push(cyl_top_face);
    new_faces.push(cyl_bot_face);

    let result: Shell = new_faces.into();
    if result.shell_condition() != ShellCondition::Closed {
        return Err(FilletError::GeometryFailed {
            context: "slab full-round fillet produced non-closed shell",
        });
    }
    *shell = result;
    Ok(true)
}

trait IntoPoint3 {
    fn into_point(self) -> Point3;
}

impl IntoPoint3 for Vector3 {
    fn into_point(self) -> Point3 {
        Point3::new(self.x, self.y, self.z)
    }
}

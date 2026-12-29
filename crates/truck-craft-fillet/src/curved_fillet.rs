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
use crate::types::{
    Curve, Edge, EdgeId, Face, Shell, Vertex, VertexId, Wire, consistent_edge,
    shell_is_geometrically_consistent,
};
use crate::vertex_blend::{
    great_circle_arc_cps, make_curve_edge, make_oriented_face, rational_arc_curve, spherical_patch,
};
use truck_craft_geometry::spine::CanonicalFrame;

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

/// Attempts to fillet one or two coaxial circular rims (cylinder top/bottom
/// rim, cylinder-rim-to-dome full consumption, single planar-hole rim, or
/// double-rim / full-round `hole-waist` through-hole).
///
/// Returns `Ok(true)` when handled, `Ok(false)` when `edge_ids` do not form a
/// coaxial circular rim configuration, or `Err(...)` when the radius exceeds
/// valid geometry.
pub(crate) fn try_fillet_coaxial_circular_rim(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    radius: f64,
) -> Result<bool> {
    if edge_ids.is_empty() || !radius.is_finite() || radius <= 0.0 {
        return Ok(false);
    }
    let edge_face_map = build_edge_face_map(shell);

    // Group selected circular plane-cylinder edges by their circle `(center, axis, r_rim)`.
    struct RimGroup {
        center: Point3,
        axis: Vector3,
        r_rim: f64,
        plane_idx: usize,
        cyl_faces: Vec<usize>,
        edge_ids: Vec<EdgeId>,
    }

    let mut groups: Vec<RimGroup> = Vec::new();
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

        let (f0, f1) = (faces[0], faces[1]);
        let (plane_idx, cyl_idx) = match (detect_plane(&shell[f0]), detect_plane(&shell[f1])) {
            (Some(_), None) => (f0, f1),
            (None, Some(_)) => (f1, f0),
            _ => return Ok(false),
        };

        if let Some(group) = groups.iter_mut().find(|g| {
            g.plane_idx == plane_idx
                && (c - g.center).magnitude() <= AXIS_TOL * g.r_rim.max(1.0)
                && ax.dot(g.axis).abs() >= 1.0 - AXIS_TOL
                && (r - g.r_rim).abs() <= AXIS_TOL * g.r_rim.max(1.0)
        }) {
            if !group.cyl_faces.contains(&cyl_idx) {
                group.cyl_faces.push(cyl_idx);
            }
            if !group.edge_ids.contains(&eid) {
                group.edge_ids.push(eid);
            }
        } else {
            groups.push(RimGroup {
                center: c,
                axis: ax,
                r_rim: r,
                plane_idx,
                cyl_faces: vec![cyl_idx],
                edge_ids: vec![eid],
            });
        }
    }

    // INVARIANT (WHY): Selecting both top and bottom rims of a through-hole
    // (`fillet/hole-waist`) produces two coaxial opposite-plane rim groups
    // sharing the same hole cylinder faces. Handling both `2*r < H` (double-rim
    // hole fillet) and `2*r == H` (full-round hourglass waist consuming the
    // cylinder wall) analytically guarantees closed `0/0/0`, zero-SI, and
    // geometrically consistent output. Guarded by
    // `stage3a_fillet_acid::hole_waist_and_l_prism_fillet`.
    if groups.len() == 2 {
        let g0 = &groups[0];
        let g1 = &groups[1];
        let same_radius = (g0.r_rim - g1.r_rim).abs() <= AXIS_TOL * g0.r_rim.max(1.0);
        let share_cyl = g0.cyl_faces.iter().any(|c| g1.cyl_faces.contains(c));
        if same_radius && share_cyl && g0.plane_idx != g1.plane_idx {
            let Some(p0) = detect_plane(&shell[g0.plane_idx]) else {
                return Ok(false);
            };
            let Some(p1) = detect_plane(&shell[g1.plane_idx]) else {
                return Ok(false);
            };
            if p0.normal.dot(p1.normal) <= -1.0 + 1.0e-5 {
                let axis = p0.normal;
                let center_top = g0.center - axis * (g0.center - p0.origin).dot(axis);
                let mut cyl_faces = g0.cyl_faces.clone();
                for &ci in &g1.cyl_faces {
                    if !cyl_faces.contains(&ci) {
                        cyl_faces.push(ci);
                    }
                }
                if let Some(cyl) =
                    detect_cylinder_about_axis(&shell[cyl_faces[0]], center_top, axis, g0.r_rim)
                    && cyl.radial_sign < 0.0
                {
                    return fillet_double_planar_hole_waist(
                        shell,
                        g0.plane_idx,
                        g1.plane_idx,
                        &cyl_faces,
                        &g0.edge_ids,
                        &g1.edge_ids,
                        center_top,
                        axis,
                        g0.r_rim,
                        radius,
                    );
                }
            }
        }
        return Ok(false);
    }

    if groups.len() != 1 {
        return Ok(false);
    }
    let group = &groups[0];
    let plane_idx = group.plane_idx;
    let cyl_faces = &group.cyl_faces;
    let r_rim = group.r_rim;
    let plane = detect_plane(&shell[plane_idx]).ok_or(FilletError::GeometryFailed {
        context: "circular rim planar face",
    })?;
    let axis = plane.normal;
    let center = group.center - axis * (group.center - plane.origin).dot(axis);

    let mut cyl = detect_cylinder_about_axis(&shell[cyl_faces[0]], center, axis, r_rim)
        .ok_or(FilletError::VertexBlendUnsupported)?;
    for &ci in cyl_faces.iter().skip(1) {
        if let Some(other) = detect_cylinder_about_axis(&shell[ci], center, axis, r_rim) {
            cyl.z_min = cyl.z_min.min(other.z_min);
            cyl.z_max = cyl.z_max.max(other.z_max);
        }
    }
    let cyl_height = cyl.z_max - cyl.z_min;
    let height_tol = CONSUMPTION_TOL * cyl_height.max(1.0);
    if radius > cyl_height + height_tol {
        return Err(FilletError::DegenerateEdge);
    }

    if cyl.radial_sign > 0.0 {
        if radius >= cyl_height - height_tol {
            return Err(FilletError::DegenerateEdge);
        }
        // Exterior cylinder rim: `cylinder-rim` (r < R) or `cylinder-rim-to-dome` (r == R).
        fillet_exterior_cylinder_rim(
            shell, plane_idx, cyl_faces, center, axis, r_rim, cyl, radius,
        )
    } else {
        // Interior hole rim on a planar face: `hole-waist` (including sequential 2nd rim).
        fillet_planar_hole_rim(
            shell,
            plane_idx,
            cyl_faces,
            &group.edge_ids,
            center,
            axis,
            r_rim,
            cyl,
            radius,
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
    if result.shell_condition() != ShellCondition::Closed
        || !shell_is_geometrically_consistent(&result)
    {
        return Err(FilletError::GeometryFailed {
            context: "hole waist fillet produced non-closed shell",
        });
    }
    *shell = result;
    Ok(true)
}

/// Fillets both top and bottom circular rims of a through-hole simultaneously.
///
/// When `2 * radius == height`, the cylindrical hole wall is consumed cleanly
/// and the upper and lower quarter-tori meet directly along a shared equatorial
/// waist ring (`fillet/hole-waist`). When `2 * radius < height`, a trimmed
/// 4-quadrant middle cylinder connects the two quarter-tori.
#[allow(clippy::too_many_arguments)]
fn fillet_double_planar_hole_waist(
    shell: &mut Shell,
    top_plane_idx: usize,
    bot_plane_idx: usize,
    cyl_faces: &[usize],
    top_edge_ids: &[EdgeId],
    bot_edge_ids: &[EdgeId],
    center_top: Point3,
    axis: Vector3,
    r_hole: f64,
    radius: f64,
) -> Result<bool> {
    let top_face = &shell[top_plane_idx];
    let bot_face = &shell[bot_plane_idx];
    let bot_plane = detect_plane(bot_face).ok_or(FilletError::GeometryFailed {
        context: "double hole waist bottom plane",
    })?;
    let z_bot = (bot_plane.origin - center_top).dot(axis);
    let height = -z_bot;
    if !(height.is_finite() && height > TOLERANCE) {
        return Err(FilletError::DegenerateEdge);
    }
    let tol = CONSUMPTION_TOL * height.max(1.0);
    if 2.0 * radius > height + tol {
        return Err(FilletError::DegenerateEdge);
    }
    let full_waist = (2.0 * radius - height).abs() <= tol;
    let r_enlarged = r_hole + radius;

    let check_plane_clearance =
        |plane_face: &Face, hole_edge_ids: &[EdgeId], z_plane: f64| -> Result<usize> {
            let boundaries = plane_face.boundaries();
            if boundaries.len() < 2 {
                return Err(FilletError::EdgeNotFound);
            }
            let hole_wire_idx = boundaries
                .iter()
                .position(|w| w.edge_iter().any(|e| hole_edge_ids.contains(&e.id())))
                .ok_or(FilletError::EdgeNotFound)?;
            let plane_center = center_top + axis * z_plane;
            for (wi, wire) in boundaries.iter().enumerate() {
                if wi == hole_wire_idx {
                    continue;
                }
                for edge in wire.edge_iter() {
                    let (f, b) = edge.ends();
                    let pf = f.point() - plane_center;
                    let pb = b.point() - plane_center;
                    let af = pf - axis * pf.dot(axis);
                    let ab = pb - axis * pb.dot(axis);
                    let seg = ab - af;
                    let seg_len2 = seg.magnitude2();
                    let t = if seg_len2 > 1.0e-12 {
                        (-af.dot(seg) / seg_len2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    if (af + seg * t).magnitude() <= r_enlarged + TOLERANCE {
                        return Err(FilletError::DegenerateEdge);
                    }
                }
            }
            Ok(hole_wire_idx)
        };

    let top_hole_idx = check_plane_clearance(top_face, top_edge_ids, 0.0)?;
    let bot_hole_idx = check_plane_clearance(bot_face, bot_edge_ids, z_bot)?;

    let (e1, e2) = ortho_frame(axis);
    let ring_vertices = |r: f64, z: f64| -> [Vertex; 4] {
        std::array::from_fn(|q| {
            let ang = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
            let p = center_top + axis * z + (e1 * ang.cos() + e2 * ang.sin()) * r;
            Vertex::new(p)
        })
    };

    let z_cut_top = if full_waist { 0.5 * z_bot } else { -radius };
    let z_cut_bot = if full_waist {
        0.5 * z_bot
    } else {
        z_bot + radius
    };

    // Upper inward quarter-torus: u=0 at `(r_hole, z_cut_top)` -> u=1 at `(r_enlarged, 0.0)`.
    let top_torus_prof = [
        (r_hole, z_cut_top, 1.0),
        (r_hole, 0.0, FRAC_1_SQRT_2),
        (r_enlarged, 0.0, 1.0),
    ];
    let top_torus_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
        build_quarter_revolution_surface(
            center_top,
            axis,
            &top_torus_prof,
            KnotVector::bezier_knot(2),
            q,
        )
    });

    // Lower inward quarter-torus: u=0 at `(r_enlarged, z_bot)` -> u=1 at `(r_hole, z_cut_bot)`.
    // `du` has `dr < 0, dz > 0`, so `du x dv = r * (dr * axis - dz * e_r)` points `-axis` and `-e_r`
    // (outward from the solid into the hole and below the bottom plane).
    let bot_torus_prof = [
        (r_enlarged, z_bot, 1.0),
        (r_hole, z_bot, FRAC_1_SQRT_2),
        (r_hole, z_cut_bot, 1.0),
    ];
    let bot_torus_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
        build_quarter_revolution_surface(
            center_top,
            axis,
            &bot_torus_prof,
            KnotVector::bezier_knot(2),
            q,
        )
    });

    let v_top = ring_vertices(r_enlarged, 0.0);
    let v_bot = ring_vertices(r_enlarged, z_bot);
    let v_cut_top = ring_vertices(r_hole, z_cut_top);
    let v_cut_bot = if full_waist {
        v_cut_top.clone()
    } else {
        ring_vertices(r_hole, z_cut_bot)
    };

    let top_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_top[q],
            &v_top[(q + 1) % 4],
            Curve::NurbsCurve(top_torus_surfs[q].curve_v(2)),
        )
    });
    let cut_top_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_cut_top[q],
            &v_cut_top[(q + 1) % 4],
            Curve::NurbsCurve(top_torus_surfs[q].curve_v(0)),
        )
    });
    let bot_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_bot[q],
            &v_bot[(q + 1) % 4],
            Curve::NurbsCurve(bot_torus_surfs[q].curve_v(0)),
        )
    });
    let cut_bot_ring: [Edge; 4] = if full_waist {
        cut_top_ring.clone()
    } else {
        std::array::from_fn(|q| {
            Edge::new(
                &v_cut_bot[q],
                &v_cut_bot[(q + 1) % 4],
                Curve::NurbsCurve(bot_torus_surfs[q].curve_v(2)),
            )
        })
    };

    let top_torus_seams: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_cut_top[q],
            &v_top[q],
            Curve::NurbsCurve(top_torus_surfs[q].curve_u(0)),
        )
    });
    let bot_torus_seams: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &v_bot[q],
            &v_cut_bot[q],
            Curve::NurbsCurve(bot_torus_surfs[q].curve_u(0)),
        )
    });

    let mut top_wires = top_face.boundaries();
    top_wires[top_hole_idx] = Wire::from(vec![
        top_ring[3].inverse(),
        top_ring[2].inverse(),
        top_ring[1].inverse(),
        top_ring[0].inverse(),
    ]);
    let new_top_plane = Face::try_new(top_wires, top_face.oriented_surface()).map_err(|_| {
        FilletError::GeometryFailed {
            context: "rebuild top plane for double hole waist",
        }
    })?;

    let mut bot_wires = bot_face.boundaries();
    bot_wires[bot_hole_idx] = Wire::from(vec![
        bot_ring[0].clone(),
        bot_ring[1].clone(),
        bot_ring[2].clone(),
        bot_ring[3].clone(),
    ]);
    let new_bot_plane = Face::try_new(bot_wires, bot_face.oriented_surface()).map_err(|_| {
        FilletError::GeometryFailed {
            context: "rebuild bottom plane for double hole waist",
        }
    })?;

    let mut new_faces: Vec<Face> = Vec::with_capacity(shell.len() + 12);
    for (idx, face) in shell.iter().enumerate() {
        if cyl_faces.contains(&idx) {
            continue;
        }
        if idx == top_plane_idx {
            new_faces.push(new_top_plane.clone());
        } else if idx == bot_plane_idx {
            new_faces.push(new_bot_plane.clone());
        } else {
            new_faces.push(face.clone());
        }
    }

    for q in 0..4 {
        let qn = (q + 1) % 4;
        let top_wire = Wire::from(vec![
            top_torus_seams[q].clone(),
            top_ring[q].clone(),
            top_torus_seams[qn].inverse(),
            cut_top_ring[q].inverse(),
        ]);
        new_faces.push(
            Face::try_new(vec![top_wire], top_torus_surfs[q].clone()).map_err(|_| {
                FilletError::GeometryFailed {
                    context: "build upper hole-waist torus quadrant",
                }
            })?,
        );
        let bot_wire = Wire::from(vec![
            bot_torus_seams[q].clone(),
            cut_bot_ring[q].clone(),
            bot_torus_seams[qn].inverse(),
            bot_ring[q].inverse(),
        ]);
        new_faces.push(
            Face::try_new(vec![bot_wire], bot_torus_surfs[q].clone()).map_err(|_| {
                FilletError::GeometryFailed {
                    context: "build lower hole-waist torus quadrant",
                }
            })?,
        );
    }

    if !full_waist {
        let mid_cyl_prof = [(r_hole, z_cut_bot, 1.0), (r_hole, z_cut_top, 1.0)];
        let mid_cyl_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
            build_quarter_revolution_surface(
                center_top,
                axis,
                &mid_cyl_prof,
                KnotVector::bezier_knot(1),
                q,
            )
        });
        let mid_seams: [Edge; 4] = std::array::from_fn(|q| {
            Edge::new(
                &v_cut_bot[q],
                &v_cut_top[q],
                Curve::NurbsCurve(mid_cyl_surfs[q].curve_u(0)),
            )
        });
        for q in 0..4 {
            let qn = (q + 1) % 4;
            let cyl_wire = Wire::from(vec![
                mid_seams[q].clone(),
                cut_top_ring[q].clone(),
                mid_seams[qn].inverse(),
                cut_bot_ring[q].inverse(),
            ]);
            new_faces.push(
                Face::try_new(vec![cyl_wire], mid_cyl_surfs[q].clone()).map_err(|_| {
                    FilletError::GeometryFailed {
                        context: "build middle hole-waist cylinder quadrant",
                    }
                })?,
            );
        }
    }

    let result: Shell = new_faces.into();
    if result.shell_condition() != ShellCondition::Closed
        || !shell_is_geometrically_consistent(&result)
    {
        return Err(FilletError::GeometryFailed {
            context: "double hole waist fillet produced non-closed or inconsistent shell",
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

/// Attempts full-round edge consumption on a thin planar slab when parallel
/// selected edges bound narrow planar side face(s) of width `W == 2 * radius`.
///
/// Handles single-side full-round (`2` edges), multi-side independent full-round
/// (`2k` edges on opposite sides), and closed full-perimeter / all-12-edge plate
/// full-round (`plate-full-round`) with exact half-cylinders and non-singular
/// 3-patch spherical octant corners.
pub(crate) fn try_fillet_slab_full_round(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    radius: f64,
) -> Result<bool> {
    if edge_ids.len() < 2 || !radius.is_finite() || radius <= 0.0 {
        return Ok(false);
    }
    if edge_ids.len() > 2 {
        return try_fillet_multi_slab_full_round(shell, edge_ids, radius);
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
    if result.shell_condition() != ShellCondition::Closed
        || !shell_is_geometrically_consistent(&result)
    {
        return Err(FilletError::GeometryFailed {
            context: "slab full-round fillet produced non-closed shell",
        });
    }
    *shell = result;
    Ok(true)
}

/// Handles multi-pair and closed-perimeter plate full-round consumption
/// (`plate-full-round`, including 4 opposite edges, 8 perimeter edges, or all
/// 12 edges of a `2 * radius`-thick box).
// INVARIANT (WHY): Rounding all top and bottom perimeter edges (or all 12
// edges) of a plate of thickness `2R` consumes every vertical side face cleanly
// into upper/lower quarter-cylinders joined at convex corners by exact
// non-singular 3-patch spherical octants, keeping the shell closed, zero-SI,
// and geometrically consistent. Guarded by
// `stage3a_fillet_acid::edge_consumption_short_curved_edge_and_full_round`.
fn try_fillet_multi_slab_full_round(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    radius: f64,
) -> Result<bool> {
    let edge_face_map = build_edge_face_map(shell);

    // Find a pair of parallel opposite planar faces separated by exactly `2 * radius`.
    let mut planes: Vec<(usize, AnalyticPlane)> = Vec::new();
    for (idx, face) in shell.iter().enumerate() {
        if let Some(p) = detect_plane(face) {
            planes.push((idx, p));
        }
    }
    let mut top_bot: Option<(usize, AnalyticPlane, usize, AnalyticPlane)> = None;
    let tol = CONSUMPTION_TOL * (2.0 * radius).max(1.0);
    'outer: for i in 0..planes.len() {
        for j in (i + 1)..planes.len() {
            let (fi, pi) = planes[i];
            let (fj, pj) = planes[j];
            if pi.normal.dot(pj.normal) <= -1.0 + 1.0e-5 {
                let thickness = (pi.origin - pj.origin).dot(pi.normal).abs();
                if (thickness - 2.0 * radius).abs() <= tol {
                    // Check how many selected edges lie on `fi` and `fj`.
                    let on_i = shell[fi]
                        .edge_iter()
                        .filter(|e| edge_ids.contains(&e.id()))
                        .count();
                    let on_j = shell[fj]
                        .edge_iter()
                        .filter(|e| edge_ids.contains(&e.id()))
                        .count();
                    if on_i >= 2 && on_j >= 2 {
                        top_bot = Some((fi, pi, fj, pj));
                        break 'outer;
                    }
                }
            }
        }
    }
    let Some((top_idx, p_top, bot_idx, p_bot)) = top_bot else {
        return Ok(false);
    };

    // Collect narrow side faces whose both top and bottom edges are in `edge_ids`.
    let mut narrow_pairs: Vec<(usize, EdgeId, EdgeId)> = Vec::new();
    for (idx, face) in shell.iter().enumerate() {
        if idx == top_idx || idx == bot_idx {
            continue;
        }
        let Some(p_side) = detect_plane(face) else {
            continue;
        };
        if p_side.normal.dot(p_top.normal).abs() > 1.0e-5 {
            continue;
        }
        let mut e_top = None;
        let mut e_bot = None;
        for edge in face.edge_iter() {
            if !edge_ids.contains(&edge.id()) {
                continue;
            }
            if let Some(adj) = edge_face_map.get(&edge.id()) {
                if adj.contains(&top_idx) {
                    e_top = Some(edge.id());
                } else if adj.contains(&bot_idx) {
                    e_bot = Some(edge.id());
                }
            }
        }
        if let (Some(et), Some(eb)) = (e_top, e_bot) {
            narrow_pairs.push((idx, et, eb));
        }
    }
    if narrow_pairs.is_empty() {
        return Ok(false);
    }

    // Subcase 1: non-adjacent independent pairs (e.g. 2 opposite sides of a plate).
    let shares_side_vertex = |a: usize, b: usize| -> bool {
        shell[a]
            .vertex_iter()
            .any(|va| shell[b].vertex_iter().any(|vb| va.id() == vb.id()))
    };
    let all_independent = (0..narrow_pairs.len()).all(|i| {
        ((i + 1)..narrow_pairs.len())
            .all(|j| !shares_side_vertex(narrow_pairs[i].0, narrow_pairs[j].0))
    });
    if all_independent && narrow_pairs.len() * 2 == edge_ids.len() {
        let checkpoint = shell.clone();
        for &(_, et, eb) in &narrow_pairs {
            if !try_fillet_slab_full_round(shell, &[et, eb], radius)? {
                *shell = checkpoint;
                return Ok(false);
            }
        }
        return Ok(true);
    }

    // Subcase 2: full closed perimeter of a convex planar plate (all `2k` top+bottom
    // edges, or all `3k` edges including vertical edges of length `2 * radius`).
    let top_bounds = shell[top_idx].boundaries();
    if top_bounds.len() != 1 || bot_idx >= shell.len() || shell[bot_idx].boundaries().len() != 1 {
        return Ok(false);
    }
    let top_edges: Vec<Edge> = top_bounds[0].edge_iter().cloned().collect();
    let k = top_edges.len();
    if k < 3 || narrow_pairs.len() != k {
        return Ok(false);
    }
    // Verify every selected edge is either a top/bottom perimeter edge or a vertical edge.
    let mut allowed_ids: Vec<EdgeId> = Vec::with_capacity(3 * k);
    for &(side_idx, _, _) in &narrow_pairs {
        for e in shell[side_idx].edge_iter() {
            if !allowed_ids.contains(&e.id()) {
                allowed_ids.push(e.id());
            }
        }
    }
    if !edge_ids.iter().all(|eid| allowed_ids.contains(eid)) {
        return Ok(false);
    }

    // Build canonical frame on top plane (`+Z = p_top.normal`).
    let Some(frame) = CanonicalFrame::from_axis_origin(p_top.origin, p_top.normal, radius) else {
        return Ok(false);
    };
    let n_top = p_top.normal;
    let n_bot = p_bot.normal;

    // Extract ordered perimeter vertices `v_top[i]` and outward side normals `m[i]`.
    let mut side_normals: Vec<Vector3> = Vec::with_capacity(k);
    let mut top_pts: Vec<Point3> = Vec::with_capacity(k);
    for e in &top_edges {
        top_pts.push(e.front().point());
        let Some(adj) = edge_face_map.get(&e.id()) else {
            return Ok(false);
        };
        let Some(&side_idx) = adj.iter().find(|&&fi| fi != top_idx) else {
            return Ok(false);
        };
        let Some(p_side) = detect_plane(&shell[side_idx]) else {
            return Ok(false);
        };
        side_normals.push(p_side.normal);
    }

    // Compute inset corner centers `c[i]` at midplane `z = -radius` solving
    // `m[prev] . (c - top_pts[i]) = -radius`, `m[i] . (c - top_pts[i]) = -radius`,
    // `n_top . (c - top_pts[i]) = -radius`.
    let mut centers: Vec<Point3> = Vec::with_capacity(k);
    for i in 0..k {
        let prev = (i + k - 1) % k;
        let m_prev = side_normals[prev];
        let m_curr = side_normals[i];
        // Verify strictly convex corner (`(m_prev x m_curr) . n_top > 0`).
        let det = n_top.dot(m_prev.cross(m_curr));
        if !(det.is_finite() && det > 1.0e-5) {
            return Ok(false);
        }
        let c0 = m_prev.cross(m_curr);
        let c1 = m_curr.cross(n_top);
        let c2 = n_top.cross(m_prev);
        let q = (c0 * (-radius) + c1 * (-radius) + c2 * (-radius)) / det;
        centers.push(top_pts[i] + q);
    }
    // Verify all inset side lengths are strictly positive.
    for i in 0..k {
        let next = (i + 1) % k;
        let edge_dir = (top_pts[next] - top_pts[i]).normalize();
        if (centers[next] - centers[i]).dot(edge_dir) <= TOLERANCE {
            return Err(FilletError::DegenerateEdge);
        }
    }

    let line = |a: Point3, b: Point3| {
        NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(1),
            vec![
                Vector4::new(a.x, a.y, a.z, 1.0),
                Vector4::new(b.x, b.y, b.z, 1.0),
            ],
        ))
    };

    let v_t: Vec<Vertex> = (0..k)
        .map(|i| Vertex::new(centers[i] + n_top * radius))
        .collect();
    let v_b: Vec<Vertex> = (0..k)
        .map(|i| Vertex::new(centers[i] + n_bot * radius))
        .collect();
    // Equatorial vertices at each corner `i` on the left (`m[prev]`) and right (`m[i]`).
    let v_m_left: Vec<Vertex> = (0..k)
        .map(|i| {
            let prev = (i + k - 1) % k;
            Vertex::new(centers[i] + side_normals[prev] * radius)
        })
        .collect();
    let v_m_right: Vec<Vertex> = (0..k)
        .map(|i| Vertex::new(centers[i] + side_normals[i] * radius))
        .collect();

    // Inset top and bottom rail edges.
    let mut top_rails: Vec<Edge> = Vec::with_capacity(k);
    let mut bot_rails: Vec<Edge> = Vec::with_capacity(k);
    let mut mid_rails: Vec<Edge> = Vec::with_capacity(k);
    for i in 0..k {
        let next = (i + 1) % k;
        top_rails.push(
            consistent_edge(
                &v_t[i],
                &v_t[next],
                Curve::NurbsCurve(line(v_t[i].point(), v_t[next].point())),
            )
            .ok_or(FilletError::GeometryFailed {
                context: "plate full-round top rail",
            })?,
        );
        bot_rails.push(
            consistent_edge(
                &v_b[i],
                &v_b[next],
                Curve::NurbsCurve(line(v_b[i].point(), v_b[next].point())),
            )
            .ok_or(FilletError::GeometryFailed {
                context: "plate full-round bot rail",
            })?,
        );
        mid_rails.push(
            consistent_edge(
                &v_m_right[i],
                &v_m_left[next],
                Curve::NurbsCurve(line(v_m_right[i].point(), v_m_left[next].point())),
            )
            .ok_or(FilletError::GeometryFailed {
                context: "plate full-round mid rail",
            })?,
        );
    }

    // Corner arcs split at exact midpoints so cylinder ends match the 3-patch octants!
    let mut top_left_halves: Vec<(Edge, Edge)> = Vec::with_capacity(k);
    let mut top_right_halves: Vec<(Edge, Edge)> = Vec::with_capacity(k);
    let mut bot_left_halves: Vec<(Edge, Edge)> = Vec::with_capacity(k);
    let mut bot_right_halves: Vec<(Edge, Edge)> = Vec::with_capacity(k);
    let mut eq_halves: Vec<(Edge, Edge)> = Vec::with_capacity(k);
    let mut new_faces: Vec<Face> = Vec::with_capacity(2 + 2 * k + 6 * k);

    let split_arc = |c: Point3,
                     u0: Vector3,
                     u1: Vector3,
                     vf: &Vertex,
                     vb: &Vertex|
     -> Result<(Edge, Edge, Vertex, Vector3)> {
        let m_dir = (u0 + u1).normalize();
        let vm = Vertex::new(c + m_dir * radius);
        let h0 = make_curve_edge(
            vf,
            &vm,
            rational_arc_curve(c, radius, u0, m_dir),
            "octant arc h0",
        )?;
        let h1 = make_curve_edge(
            &vm,
            vb,
            rational_arc_curve(c, radius, m_dir, u1),
            "octant arc h1",
        )?;
        Ok((h0, h1, vm, m_dir))
    };

    for i in 0..k {
        let prev = (i + k - 1) % k;
        let m_prev = side_normals[prev];
        let m_curr = side_normals[i];
        let c = centers[i];

        // Shared split arcs around corner `i`:
        // Upper octant vertices in CCW order around `n_top + m_prev + m_curr`:
        // `v_t[i]` (`n_top`) -> `v_m_left[i]` (`m_prev`) -> `v_m_right[i]` (`m_curr`).
        let (tl0, tl1, v_tl_m, _) = split_arc(c, n_top, m_prev, &v_t[i], &v_m_left[i])?;
        let (eq0, eq1, v_eq_m, _) = split_arc(c, m_prev, m_curr, &v_m_left[i], &v_m_right[i])?;
        let (tr0, tr1, v_tr_m, _) = split_arc(c, m_curr, n_top, &v_m_right[i], &v_t[i])?;
        // Lower octant vertices in CCW order around `n_bot + m_prev + m_curr`:
        // `v_b[i]` (`n_bot`) -> `v_m_right[i]` (`m_curr`) -> `v_m_left[i]` (`m_prev`).
        let (br0, br1, v_br_m, _) = split_arc(c, n_bot, m_curr, &v_b[i], &v_m_right[i])?;
        let (bl0, bl1, v_bl_m, _) = split_arc(c, m_prev, n_bot, &v_m_left[i], &v_b[i])?;

        // Build 3-patch upper octant reusing `tl0,tl1`, `eq0,eq1`, `tr0,tr1`.
        let u_center_dir = (n_top + m_prev + m_curr).normalize();
        let v_u_center = Vertex::new(c + u_center_dir * radius);
        let u_spokes = [
            make_curve_edge(
                &v_tl_m,
                &v_u_center,
                NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(2),
                    great_circle_arc_cps(c, radius, v_tl_m.point(), v_u_center.point())?.to_vec(),
                )),
                "upper octant spoke 0",
            )?,
            make_curve_edge(
                &v_eq_m,
                &v_u_center,
                NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(2),
                    great_circle_arc_cps(c, radius, v_eq_m.point(), v_u_center.point())?.to_vec(),
                )),
                "upper octant spoke 1",
            )?,
            make_curve_edge(
                &v_tr_m,
                &v_u_center,
                NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(2),
                    great_circle_arc_cps(c, radius, v_tr_m.point(), v_u_center.point())?.to_vec(),
                )),
                "upper octant spoke 2",
            )?,
        ];
        let u_loops = [
            vec![
                tl0.clone(),
                u_spokes[0].clone(),
                u_spokes[2].inverse(),
                tr1.clone(),
            ],
            vec![
                eq0.clone(),
                u_spokes[1].clone(),
                u_spokes[0].inverse(),
                tl1.clone(),
            ],
            vec![
                tr0.clone(),
                u_spokes[2].clone(),
                u_spokes[1].inverse(),
                eq1.clone(),
            ],
        ];
        for loop_edges in u_loops {
            let surf = spherical_patch(&loop_edges, c, radius)?;
            new_faces.push(make_oriented_face(
                loop_edges,
                surf,
                |p| p - c,
                "plate upper spherical octant patch",
            )?);
        }

        // Build 3-patch lower octant reusing `br0,br1`, `eq1.inv,eq0.inv`, `bl0,bl1`.
        let l_center_dir = (n_bot + m_prev + m_curr).normalize();
        let v_l_center = Vertex::new(c + l_center_dir * radius);
        let l_spokes = [
            make_curve_edge(
                &v_br_m,
                &v_l_center,
                NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(2),
                    great_circle_arc_cps(c, radius, v_br_m.point(), v_l_center.point())?.to_vec(),
                )),
                "lower octant spoke 0",
            )?,
            make_curve_edge(
                &v_eq_m,
                &v_l_center,
                NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(2),
                    great_circle_arc_cps(c, radius, v_eq_m.point(), v_l_center.point())?.to_vec(),
                )),
                "lower octant spoke 1",
            )?,
            make_curve_edge(
                &v_bl_m,
                &v_l_center,
                NurbsCurve::new(BsplineCurve::new(
                    KnotVector::bezier_knot(2),
                    great_circle_arc_cps(c, radius, v_bl_m.point(), v_l_center.point())?.to_vec(),
                )),
                "lower octant spoke 2",
            )?,
        ];
        let l_loops = [
            vec![
                br0.clone(),
                l_spokes[0].clone(),
                l_spokes[2].inverse(),
                bl1.clone(),
            ],
            vec![
                eq1.inverse(),
                l_spokes[1].clone(),
                l_spokes[0].inverse(),
                br1.clone(),
            ],
            vec![
                bl0.clone(),
                l_spokes[2].clone(),
                l_spokes[1].inverse(),
                eq0.inverse(),
            ],
        ];
        for loop_edges in l_loops {
            let surf = spherical_patch(&loop_edges, c, radius)?;
            new_faces.push(make_oriented_face(
                loop_edges,
                surf,
                |p| p - c,
                "plate lower spherical octant patch",
            )?);
        }

        top_left_halves.push((tl0, tl1));
        top_right_halves.push((tr0, tr1));
        bot_left_halves.push((bl0, bl1));
        bot_right_halves.push((br0, br1));
        eq_halves.push((eq0, eq1));
    }

    // Quarter-cylinder strips along each side `i` (upper: `n_top -> m[i]`, lower: `m[i] -> n_bot`).
    let quarter_arc = |c: Point3, u0: Vector3, u1: Vector3| -> Vec<Vector4> {
        let p0 = c + u0 * radius;
        let pm = c + (u0 + u1) * radius;
        let p1 = c + u1 * radius;
        let w = FRAC_1_SQRT_2;
        vec![
            Vector4::new(p0.x, p0.y, p0.z, 1.0),
            Vector4::new(pm.x * w, pm.y * w, pm.z * w, w),
            Vector4::new(p1.x, p1.y, p1.z, 1.0),
        ]
    };
    for i in 0..k {
        let next = (i + 1) % k;
        let m = side_normals[i];
        let upper_surf = NurbsSurface::new(BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
            vec![
                quarter_arc(centers[i], n_top, m),
                quarter_arc(centers[next], n_top, m),
            ],
        ));
        // Upper cylinder loop: `top_rails[i]` (`v_t[i]->v_t[next]`), then `top_left_halves[next]`
        // (`v_t[next]->v_m_left[next]`), `mid_rails[i].inverse()` (`v_m_left[next]->v_m_right[i]`),
        // `top_right_halves[i]` (`v_m_right[i]->v_t[i]`).
        let upper_loop = vec![
            top_rails[i].clone(),
            top_left_halves[next].0.clone(),
            top_left_halves[next].1.clone(),
            mid_rails[i].inverse(),
            top_right_halves[i].0.clone(),
            top_right_halves[i].1.clone(),
        ];
        new_faces.push(make_oriented_face(
            upper_loop,
            upper_surf,
            |_| (n_top + m).normalize(),
            "plate full-round upper cylinder",
        )?);

        let lower_surf = NurbsSurface::new(BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
            vec![
                quarter_arc(centers[i], m, n_bot),
                quarter_arc(centers[next], m, n_bot),
            ],
        ));
        // Lower cylinder loop: `mid_rails[i]` (`v_m_right[i]->v_m_left[next]`),
        // `bot_left_halves[next]` (`v_m_left[next]->v_b[next]`),
        // `bot_rails[i].inverse()` (`v_b[next]->v_b[i]`),
        // `bot_right_halves[i]` (`v_b[i]->v_m_right[i]`).
        let lower_loop = vec![
            mid_rails[i].clone(),
            bot_left_halves[next].0.clone(),
            bot_left_halves[next].1.clone(),
            bot_rails[i].inverse(),
            bot_right_halves[i].0.clone(),
            bot_right_halves[i].1.clone(),
        ];
        new_faces.push(make_oriented_face(
            lower_loop,
            lower_surf,
            |_| (n_bot + m).normalize(),
            "plate full-round lower cylinder",
        )?);
    }

    // Rebuilt inset top and bottom planar faces.
    let top_wire = Wire::from(top_rails);
    let bot_wire: Wire = bot_rails.iter().rev().map(Edge::inverse).collect();
    new_faces.push(
        Face::try_new(vec![top_wire], shell[top_idx].oriented_surface()).map_err(|_| {
            FilletError::GeometryFailed {
                context: "rebuild inset top face for plate full-round",
            }
        })?,
    );
    new_faces.push(
        Face::try_new(vec![bot_wire], shell[bot_idx].oriented_surface()).map_err(|_| {
            FilletError::GeometryFailed {
                context: "rebuild inset bot face for plate full-round",
            }
        })?,
    );

    let _ = (frame, eq_halves);
    let result: Shell = new_faces.into();
    if result.shell_condition() != ShellCondition::Closed
        || !shell_is_geometrically_consistent(&result)
    {
        return Err(FilletError::GeometryFailed {
            context: "multi-side plate full-round produced non-closed or inconsistent shell",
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

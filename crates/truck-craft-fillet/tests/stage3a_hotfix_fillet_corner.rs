//! WHAT: Stage 3A hotfix-2 regression anchor for exact analytic spherical
//! corner blends and Chain B fillet performance.
//! WHY: `fillet/l-prism-convex-edges` deviated -0.023% from its analytic
//! volume due to degree-7 fitted spherical patches and a planar miter at the
//! concave edge ends, while Chain B fillet spent too long in projection loops.
//! ROOT CAUSE: The corner carrier was a least-squares rational Bezier fit to
//! the rolling-ball sphere instead of an exact sphere identity, and the
//! concave two-edge end used a planar miter instead of the exact horn torus.
//! INVARIANT: Every convex three-plane equal-radius corner carries exact
//! rational spherical faces, every shape closes with 0/0/0 watertightness,
//! SI == 0, strict audit checks, and analytic volumes within 1e-6; Chain B
//! succeeds in release under 10 s with 0/0/0 watertightness.
//! GENERALIZATION: Three-axis matrix (shape/radius, off-axis SE(3) rotation
//! and translation, 0.01x/1x/100x scales) with no hardcoded shape or axis.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

use truck_craft_fillet::{
    FilletIntersectionCurve, FilletOptions, ParameterCurveLinear, fillet_edges_with_options,
};
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;

#[derive(
    Clone,
    Debug,
    ParametricCurve,
    BoundedCurve,
    ParameterDivision1D,
    Cut,
    Invertible,
    SearchParameterD1,
    SearchNearestParameterD1,
)]
enum TestCurve {
    Nurbs(NurbsCurve<Vector4>),
    Param(ParameterCurveLinear),
    Inter(FilletIntersectionCurve),
}

impl From<NurbsCurve<Vector4>> for TestCurve {
    fn from(c: NurbsCurve<Vector4>) -> Self {
        Self::Nurbs(c)
    }
}

impl From<ParameterCurveLinear> for TestCurve {
    fn from(c: ParameterCurveLinear) -> Self {
        Self::Param(c)
    }
}

impl From<FilletIntersectionCurve> for TestCurve {
    fn from(c: FilletIntersectionCurve) -> Self {
        Self::Inter(c)
    }
}

impl TryFrom<TestCurve> for NurbsCurve<Vector4> {
    type Error = ();

    fn try_from(c: TestCurve) -> std::result::Result<Self, ()> {
        match c {
            TestCurve::Nurbs(nc) => Ok(nc),
            _ => Err(()),
        }
    }
}

#[derive(Clone, Debug, Invertible)]
enum TestSurface {
    Plane(Plane),
    Nurbs(NurbsSurface<Vector4>),
}

impl From<NurbsSurface<Vector4>> for TestSurface {
    fn from(s: NurbsSurface<Vector4>) -> Self {
        Self::Nurbs(s)
    }
}

impl TryFrom<TestSurface> for NurbsSurface<Vector4> {
    type Error = ();

    fn try_from(s: TestSurface) -> std::result::Result<Self, ()> {
        match s {
            TestSurface::Nurbs(ns) => Ok(ns),
            _ => Err(()),
        }
    }
}

impl ParametricSurface for TestSurface {
    type Point = Point3;
    type Vector = Vector3;

    fn evaluate(&self, u: f64, v: f64) -> Point3 {
        match self {
            Self::Plane(p) => p.evaluate(u, v),
            Self::Nurbs(n) => n.evaluate(u, v),
        }
    }

    fn derivative_u(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_u(u, v),
            Self::Nurbs(n) => n.derivative_u(u, v),
        }
    }

    fn derivative_v(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_v(u, v),
            Self::Nurbs(n) => n.derivative_v(u, v),
        }
    }

    fn derivative_uu(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_uu(u, v),
            Self::Nurbs(n) => n.derivative_uu(u, v),
        }
    }

    fn derivative_uv(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_uv(u, v),
            Self::Nurbs(n) => n.derivative_uv(u, v),
        }
    }

    fn derivative_vv(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_vv(u, v),
            Self::Nurbs(n) => n.derivative_vv(u, v),
        }
    }

    fn derivative_mn(&self, m: usize, n: usize, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_mn(m, n, u, v),
            Self::Nurbs(ns) => ns.derivative_mn(m, n, u, v),
        }
    }

    fn try_range_tuple(&self) -> (Option<(f64, f64)>, Option<(f64, f64)>) {
        match self {
            Self::Plane(p) => p.try_range_tuple(),
            Self::Nurbs(n) => n.try_range_tuple(),
        }
    }
}

impl ParametricSurface3D for TestSurface {
    fn normal(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.normal(),
            Self::Nurbs(n) => n.normal(u, v),
        }
    }
}

impl SearchParameter<D2> for TestSurface {
    type Point = Point3;

    fn search_parameter<H: Into<<D2 as SearchParameterDimension>::Hint>>(
        &self,
        point: Point3,
        hint: H,
        trials: usize,
    ) -> Option<(f64, f64)> {
        let hint = hint.into();
        match self {
            Self::Plane(p) => p.search_parameter(point, hint, trials),
            Self::Nurbs(n) => n.search_parameter(point, hint, trials),
        }
    }
}

impl SearchNearestParameter<D2> for TestSurface {
    type Point = Point3;

    fn search_nearest_parameter<H: Into<<D2 as SearchParameterDimension>::Hint>>(
        &self,
        point: Point3,
        hint: H,
        trials: usize,
    ) -> Option<(f64, f64)> {
        let hint = hint.into();
        match self {
            Self::Plane(p) => p.search_nearest_parameter(point, hint, trials),
            Self::Nurbs(n) => n.search_nearest_parameter(point, hint, trials),
        }
    }
}

impl ParameterDivision2D for TestSurface {
    fn parameter_division(
        &self,
        range: ((f64, f64), (f64, f64)),
        tol: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        match self {
            Self::Plane(p) => p.parameter_division(range, tol),
            Self::Nurbs(n) => n.parameter_division(range, tol),
        }
    }
}

impl IncludeCurve<TestCurve> for TestSurface {
    fn include(&self, curve: &TestCurve) -> bool {
        match (self, curve) {
            (Self::Plane(p), TestCurve::Nurbs(c)) => p.include(c),
            (Self::Nurbs(n), TestCurve::Nurbs(c)) => {
                n.include(c) || {
                    let (t0, t1) = c.range_tuple();
                    (0..=16).all(|i| {
                        let t = t0 + (t1 - t0) * (i as f64 / 16.0);
                        let pt = c.evaluate(t);
                        n.search_nearest_parameter(pt, None, 64)
                            .is_some_and(|(u, v)| n.evaluate(u, v).near(&pt))
                    })
                }
            }
            _ => {
                let (t0, t1) = curve.range_tuple();
                (0..=16).all(|i| {
                    let t = t0 + (t1 - t0) * (i as f64 / 16.0);
                    let pt = curve.evaluate(t);
                    self.search_nearest_parameter(pt, None, 64)
                        .is_some_and(|(u, v)| self.evaluate(u, v).near(&pt))
                })
            }
        }
    }
}

truck_craft_topology::prelude!(Point3, TestCurve, TestSurface);

fn off_axis_se3(angle_rad: f64, shift: Vector3) -> Matrix4 {
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    Matrix4::from_translation(shift) * Matrix4::from_axis_angle(axis, Rad(angle_rad))
}

fn transform_point(m: Matrix4, p: Point3) -> Point3 {
    let h = m * p.to_homogeneous();
    Point3::new(h.x / h.w, h.y / h.w, h.z / h.w)
}

fn invert_rigid(m: Matrix4) -> Matrix4 {
    match m.invert() {
        Some(inv) => inv,
        None => panic!("rigid pose must be invertible"),
    }
}

fn must_ok<T, E: std::fmt::Display>(res: std::result::Result<T, E>, context: &str) -> T {
    match res {
        Ok(value) => value,
        Err(error) => panic!("{context}: {error}"),
    }
}

fn watertight_counts(poly: &PolygonMesh, quant_scale: f64) -> (usize, usize, usize) {
    let pos = poly.positions();
    let quant = |p: Point3| {
        [
            (p.x * quant_scale).round() as i64,
            (p.y * quant_scale).round() as i64,
            (p.z * quant_scale).round() as i64,
        ]
    };
    let mut counts: BTreeMap<([i64; 3], [i64; 3]), (usize, usize)> = BTreeMap::new();
    for tri in poly.faces().triangle_iter() {
        let ks = [
            quant(pos[tri[0].pos]),
            quant(pos[tri[1].pos]),
            quant(pos[tri[2].pos]),
        ];
        if ks[0] == ks[1] || ks[1] == ks[2] || ks[2] == ks[0] {
            continue;
        }
        for e in 0..3 {
            let a = ks[e];
            let b = ks[(e + 1) % 3];
            let (lo, hi, fwd) = if a < b { (a, b, true) } else { (b, a, false) };
            let entry = counts.entry((lo, hi)).or_insert((0, 0));
            if fwd {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    let mut open = 0usize;
    let mut non_manifold = 0usize;
    let mut inverted = 0usize;
    for &(f, bk) in counts.values() {
        let total = f + bk;
        if total == 1 {
            open += 1;
        } else if total > 2 {
            non_manifold += 1;
        } else if f != 1 || bk != 1 {
            inverted += 1;
        }
    }
    (open, non_manifold, inverted)
}

fn triangles_intersect(t0: [Point3; 3], t1: [Point3; 3], scale: f64) -> bool {
    let eps = 1.0e-7 * scale.max(1.0);
    for axis in 0..3 {
        let c = |p: Point3| match axis {
            0 => p.x,
            1 => p.y,
            _ => p.z,
        };
        let min0 = c(t0[0]).min(c(t0[1])).min(c(t0[2]));
        let max0 = c(t0[0]).max(c(t0[1])).max(c(t0[2]));
        let min1 = c(t1[0]).min(c(t1[1])).min(c(t1[2]));
        let max1 = c(t1[0]).max(c(t1[1])).max(c(t1[2]));
        if max0 < min1 - eps || max1 < min0 - eps {
            return false;
        }
    }
    let n0 = (t0[1] - t0[0]).cross(t0[2] - t0[0]);
    let n0_len = n0.magnitude();
    let n1 = (t1[1] - t1[0]).cross(t1[2] - t1[0]);
    let n1_len = n1.magnitude();
    if n0_len <= 1.0e-12 * scale * scale || n1_len <= 1.0e-12 * scale * scale {
        return false;
    }
    let n0 = n0 / n0_len;
    let n1 = n1 / n1_len;
    let d1 = [
        n0.dot(t1[0] - t0[0]),
        n0.dot(t1[1] - t0[0]),
        n0.dot(t1[2] - t0[0]),
    ];
    if (d1[0] > eps && d1[1] > eps && d1[2] > eps) || (d1[0] < -eps && d1[1] < -eps && d1[2] < -eps)
    {
        return false;
    }
    let d0 = [
        n1.dot(t0[0] - t1[0]),
        n1.dot(t0[1] - t1[0]),
        n1.dot(t0[2] - t1[0]),
    ];
    if (d0[0] > eps && d0[1] > eps && d0[2] > eps) || (d0[0] < -eps && d0[1] < -eps && d0[2] < -eps)
    {
        return false;
    }
    let line_dir = n0.cross(n1);
    let line_len = line_dir.magnitude();
    if line_len <= 1.0e-9 {
        return false;
    }
    let line_dir = line_dir / line_len;
    let interval = |tri: [Point3; 3], dists: [f64; 3]| -> Option<(f64, f64)> {
        let mut pts = [0.0_f64; 3];
        let mut count = 0usize;
        for i in 0..3 {
            let j = (i + 1) % 3;
            let da = dists[i];
            let db = dists[j];
            if da.abs() <= eps {
                pts[count] = line_dir.dot(tri[i].to_vec());
                count += 1;
            } else if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                let s = da / (da - db);
                let p = tri[i] + (tri[j] - tri[i]) * s;
                pts[count] = line_dir.dot(p.to_vec());
                count += 1;
            }
            if count == 3 {
                break;
            }
        }
        if count < 2 {
            return None;
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &pts[..count] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        Some((lo, hi))
    };
    let (Some((a0, b0)), Some((a1, b1))) = (interval(t0, d0), interval(t1, d1)) else {
        return false;
    };
    b0.min(b1) - a0.max(a1) > 1.0e-4 * scale
}

fn count_self_intersections(poly: &PolygonMesh, quant_scale: f64, scale: f64) -> usize {
    let pos = poly.positions();
    let quant = |p: Point3| {
        [
            (p.x * quant_scale).round() as i64,
            (p.y * quant_scale).round() as i64,
            (p.z * quant_scale).round() as i64,
        ]
    };
    let tris: Vec<([Point3; 3], [[i64; 3]; 3])> = poly
        .faces()
        .triangle_iter()
        .map(|tri| {
            let pts = [pos[tri[0].pos], pos[tri[1].pos], pos[tri[2].pos]];
            let ks = [quant(pts[0]), quant(pts[1]), quant(pts[2])];
            (pts, ks)
        })
        .collect();
    let mut si = 0usize;
    for i in 0..tris.len() {
        let (t0, k0) = tris[i];
        for &(t1, k1) in &tris[(i + 1)..] {
            if k0.iter().any(|a| k1.contains(a)) {
                continue;
            }
            if triangles_intersect(t0, t1, scale) {
                si += 1;
            }
        }
    }
    si
}

fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    // Deterministic Gauss-Legendre nodes/weights on [-1, 1] via Newton on P_n.
    let mut nodes = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let m = n.div_ceil(2);
    for i in 0..m {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut pp = 0.0;
        for _ in 0..64 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 0..n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * j + 1) as f64 * z * p2 - j as f64 * p3) / (j + 1) as f64;
            }
            pp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
            let z1 = z;
            z = z1 - p1 / pp;
            if (z - z1).abs() < 1.0e-15 {
                break;
            }
        }
        nodes[i] = -z;
        nodes[n - 1 - i] = z;
        let w = 2.0 / ((1.0 - z * z) * pp * pp);
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
    (nodes, weights)
}

fn project_to_nurbs_boundary(
    surface: &NurbsSurface<Vector4>,
    point: Point3,
    tangent: Option<Vector3>,
) -> Option<((f64, f64), f64)> {
    let (u_range, v_range) = surface.try_range_tuple();
    let ((u0, u1), (v0, v1)) = (u_range?, v_range?);
    let mut best: Option<((f64, f64), f64, f64)> = None;
    for side in 0..4usize {
        let is_u_side = side < 2;
        let (a0, a1) = if is_u_side { (u0, u1) } else { (v0, v1) };
        let fixed = match side {
            0 => v0,
            1 => v1,
            2 => u0,
            _ => u1,
        };
        let eval_at = |a: f64| -> (Point3, Vector3) {
            if is_u_side {
                (surface.evaluate(a, fixed), surface.derivative_u(a, fixed))
            } else {
                (surface.evaluate(fixed, a), surface.derivative_v(fixed, a))
            }
        };
        let mut param = 0.5 * (a0 + a1);
        let mut best_local = param;
        let mut best_dist = f64::INFINITY;
        for k in 0..=8 {
            let a = a0 + (a1 - a0) * k as f64 / 8.0;
            let (p, _) = eval_at(a);
            let d = p.distance(point);
            if d < best_dist {
                best_dist = d;
                best_local = a;
            }
        }
        param = best_local;
        for _ in 0..32 {
            let (p, d) = eval_at(param);
            let residual = point - p;
            if residual.magnitude() <= 1.0e-13 {
                break;
            }
            let denom = d.dot(d);
            if !(denom.is_finite() && denom > 1.0e-24) {
                break;
            }
            let step = residual.dot(d) / denom;
            let next = (param + step).clamp(a0, a1);
            let done = (next - param).abs() <= 1.0e-15;
            param = next;
            if done {
                break;
            }
        }
        let (p, d) = eval_at(param);
        let dist = p.distance(point);
        if dist > 1.0e-6 {
            continue;
        }
        let (uv, du_dt) = if is_u_side {
            let rate = match tangent {
                Some(q) if d.dot(d) > 1.0e-24 => d.dot(q) / d.dot(d),
                _ => 0.0,
            };
            ((param, fixed), rate)
        } else {
            ((fixed, param), 0.0)
        };
        if best.as_ref().is_none_or(|entry| dist < entry.1) {
            best = Some((uv, dist, du_dt));
        }
    }
    best.map(|(uv, _, du_dt)| (uv, du_dt))
}

fn project_to_nurbs(
    surface: &NurbsSurface<Vector4>,
    point: Point3,
    _hint: Option<(f64, f64)>,
) -> Option<(f64, f64)> {
    project_to_nurbs_boundary(surface, point, None).map(|(uv, _)| uv)
}

fn nurbs_face_integrand(surface: &NurbsSurface<Vector4>, u: f64, v: f64) -> f64 {
    let p = surface.evaluate(u, v);
    let du = surface.derivative_u(u, v);
    let dv = surface.derivative_v(u, v);
    p.to_vec().dot(du.cross(dv)) / 3.0
}

fn nurbs_face_volume_integral(surface: &NurbsSurface<Vector4>, face: &Face) -> Option<f64> {
    let (u_range, v_range) = surface.try_range_tuple();
    let ((_u0, _u1), (v0, _v1)) = (u_range?, v_range?);
    // Build the ordered boundary wire(s); each generated face has one outer loop.
    let wires: Vec<Vec<Edge>> = face
        .boundaries()
        .iter()
        .map(|w| w.edge_iter().cloned().collect::<Vec<_>>())
        .collect();
    let (gn, gw) = gauss_legendre(12);
    let mut total = 0.0;
    for wire in wires {
        if wire.is_empty() {
            continue;
        }
        // Orientation of the projected loop in (u, v) parameter space.
        let mut polygon: Vec<(f64, f64)> = Vec::new();
        for edge in &wire {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            let mut hint = polygon.last().copied();
            for k in 0..16 {
                let t = t0 + (t1 - t0) * k as f64 / 16.0;
                let pt = curve.evaluate(t);
                let uv = project_to_nurbs(surface, pt, hint)?;
                hint = Some(uv);
                polygon.push(uv);
            }
        }
        let mut signed_area = 0.0;
        if polygon.len() >= 3 {
            for i in 0..polygon.len() {
                let a = polygon[i];
                let b = polygon[(i + 1) % polygon.len()];
                signed_area += a.0 * b.1 - a.1 * b.0;
            }
            signed_area *= 0.5;
        }
        let sign = if signed_area < 0.0 { -1.0 } else { 1.0 };
        let mut line_integral = 0.0;
        for edge in &wire {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            let half = 0.5 * (t1 - t0);
            let mid = 0.5 * (t1 + t0);
            for (&z, &w) in gn.iter().zip(gw.iter()) {
                let t = mid + half * z;
                let pt = curve.evaluate(t);
                let q = curve.der(t);
                let ((u, v), du_dt) = project_to_nurbs_boundary(surface, pt, Some(q))?;
                // F(u, v) = integral from v0 to v of integrand du dv.
                let mut f_value = 0.0;
                let vh = 0.5 * (v - v0);
                let vm = 0.5 * (v + v0);
                for (&zz, &ww) in gn.iter().zip(gw.iter()) {
                    let tau = vm + vh * zz;
                    f_value += ww * vh * nurbs_face_integrand(surface, u, tau);
                }
                line_integral += -w * half * f_value * du_dt;
            }
        }
        total += sign * line_integral;
    }
    Some(total)
}

fn analytic_shell_volume(shell: &Shell) -> Option<f64> {
    let mut total = 0.0;
    for face in shell.iter() {
        let surface = face.oriented_surface();
        match surface {
            TestSurface::Nurbs(surf) => {
                total += nurbs_face_volume_integral(&surf, face)?;
            }
            TestSurface::Plane(plane) => {
                let normal = plane.normal().normalize();
                let origin = plane.evaluate(0.0, 0.0);
                let mut area_vec = Vector3::zero();
                let mut points = Vec::new();
                for edge in face.edge_iter() {
                    let curve = edge.oriented_curve();
                    let (t0, t1) = curve.range_tuple();
                    for k in 0..=64 {
                        let t = t0 + (t1 - t0) * k as f64 / 64.0;
                        points.push(curve.evaluate(t));
                    }
                }
                for i in 0..points.len() {
                    let a = points[i].to_vec();
                    let b = points[(i + 1) % points.len()].to_vec();
                    area_vec += a.cross(b);
                }
                area_vec *= 0.5;
                let oriented = if area_vec.dot(normal) < 0.0 {
                    -area_vec
                } else {
                    area_vec
                };
                total += origin.to_vec().dot(oriented) / 3.0;
            }
        }
    }
    Some(total)
}

fn assert_clean_shell(shell: &Shell, scale: f64, chord_factor: f64, label: &str) -> f64 {
    assert_eq!(
        shell.shell_condition(),
        ShellCondition::Closed,
        "{label}: shell must be closed"
    );
    assert!(
        shell.is_geometric_consistent(),
        "{label}: shell must be geometrically consistent"
    );
    let chord = chord_factor * scale;
    let meshed = shell.robust_triangulation(chord);
    let poly = meshed.to_polygon();
    let quant = 1.0e4 / scale;
    let counts = watertight_counts(&poly, quant);
    assert_eq!(counts, (0, 0, 0), "{label}: mesh counts={counts:?}");
    let si = count_self_intersections(&poly, quant, scale);
    assert_eq!(si, 0, "{label}: mesh has {si} self-intersections");
    let vol = poly.volume();
    assert!(vol.is_finite() && vol > 0.0, "{label}: invalid vol {vol}");
    vol
}

fn build_polyhedron_se3(raw_pts: &[Point3], face_indices: &[&[usize]], pose: Matrix4) -> Shell {
    let points: Vec<Point3> = raw_pts.iter().map(|&p| transform_point(pose, p)).collect();
    let vertices = Vertex::from_points(&points);
    let mut edge_map: BTreeMap<(usize, usize), Edge> = BTreeMap::new();
    let mut faces = Vec::with_capacity(face_indices.len());
    for indices in face_indices {
        let mut oriented = Vec::with_capacity(indices.len());
        for pos in 0..indices.len() {
            let a = indices[pos];
            let b = indices[(pos + 1) % indices.len()];
            let key = (a.min(b), a.max(b));
            let edge = edge_map.entry(key).or_insert_with(|| {
                let bsp = BsplineCurve::new(
                    KnotVector::bezier_knot(1),
                    vec![points[key.0], points[key.1]],
                );
                Edge::new(
                    &vertices[key.0],
                    &vertices[key.1],
                    TestCurve::Nurbs(NurbsCurve::from(bsp)),
                )
            });
            oriented.push(if a < b { edge.clone() } else { edge.inverse() });
        }
        let wire: Wire = oriented.into();
        let area_normal = indices
            .iter()
            .enumerate()
            .fold(Vector3::zero(), |sum, (pos, &a)| {
                let b = indices[(pos + 1) % indices.len()];
                sum + points[a].to_vec().cross(points[b].to_vec())
            });
        let mut chosen_plane = None;
        for w in indices.windows(3) {
            let cand = Plane::new(points[w[0]], points[w[1]], points[w[2]]);
            if cand.normal().magnitude() > 1.0e-9 {
                chosen_plane = Some(if cand.normal().dot(area_normal) < 0.0 {
                    Plane::new(points[w[0]], points[w[2]], points[w[1]])
                } else {
                    cand
                });
                break;
            }
        }
        let Some(plane) = chosen_plane else {
            panic!("polyhedron face must be non-degenerate");
        };
        faces.push(Face::new(vec![wire], TestSurface::Plane(plane)));
    }
    faces.into()
}

fn build_l_prism_witness(scale: f64, pose: Matrix4) -> Shell {
    let outline = [
        (0.0, 0.0),
        (9.0 * scale, 0.0),
        (9.0 * scale, 3.0 * scale),
        (3.0 * scale, 3.0 * scale),
        (3.0 * scale, 7.0 * scale),
        (0.0, 7.0 * scale),
    ];
    let points: Vec<Point3> = [0.0_f64, 5.0 * scale]
        .into_iter()
        .flat_map(|z| outline.iter().map(move |(x, y)| Point3::new(*x, *y, z)))
        .collect();
    let faces: [&[usize]; 8] = [
        &[5, 4, 3, 2, 1, 0],
        &[6, 7, 8, 9, 10, 11],
        &[0, 1, 7, 6],
        &[1, 2, 8, 7],
        &[2, 3, 9, 8],
        &[3, 4, 10, 9],
        &[4, 5, 11, 10],
        &[5, 0, 6, 11],
    ];
    build_polyhedron_se3(&points, &faces, pose)
}

fn build_prism_se3(outline: &[(f64, f64)], height: f64, scale: f64, pose: Matrix4) -> Shell {
    let n = outline.len();
    let points: Vec<Point3> = [0.0_f64, height]
        .into_iter()
        .flat_map(|z| {
            outline
                .iter()
                .map(move |(x, y)| Point3::new(x * scale, y * scale, z * scale))
        })
        .collect();
    let mut faces: Vec<Vec<usize>> = Vec::new();
    faces.push((0..n).rev().collect());
    faces.push((n..2 * n).collect());
    for i in 0..n {
        let j = (i + 1) % n;
        faces.push(vec![i, j, n + j, n + i]);
    }
    let face_refs: Vec<&[usize]> = faces.iter().map(Vec::as_slice).collect();
    build_polyhedron_se3(&points, &face_refs, pose)
}

fn analytic_spherical_surface(surface: &NurbsSurface<Vector4>) -> Option<(Point3, f64)> {
    let (u_range, v_range) = surface.try_range_tuple();
    let ((u0, u1), (v0, v1)) = (u_range?, v_range?);
    let mut points = Vec::with_capacity(25);
    let mut normals = Vec::with_capacity(25);
    for iu in 0..5 {
        for iv in 0..5 {
            let su = 0.15 + 0.7 * iu as f64 / 4.0;
            let sv = 0.15 + 0.7 * iv as f64 / 4.0;
            let u = u0 + (u1 - u0) * su;
            let v = v0 + (v1 - v0) * sv;
            points.push(surface.evaluate(u, v));
            normals.push(surface.normal(u, v));
        }
    }
    let normal0 = normals[0].normalize();
    if normals
        .iter()
        .all(|n| n.normalize().dot(normal0).abs() > 1.0 - 1.0e-10)
    {
        return None;
    }
    let p0 = points[0];
    let mut center_candidate = None;
    'search: for i in 1..points.len() {
        for j in (i + 1)..points.len() {
            for k in (j + 1)..points.len() {
                let a = points[i] - p0;
                let b = points[j] - p0;
                let c = points[k] - p0;
                let det = a.dot(b.cross(c));
                if !(det.is_finite() && det.abs() > 1.0e-18) {
                    continue;
                }
                let matrix = Matrix3::from_cols(a, b, c).transpose();
                let inv = matrix.invert()?;
                let r0 = points[i].to_vec().magnitude2() - p0.to_vec().magnitude2();
                let r1 = points[j].to_vec().magnitude2() - p0.to_vec().magnitude2();
                let r2 = points[k].to_vec().magnitude2() - p0.to_vec().magnitude2();
                let rhs = Vector3::new(r0, r1, r2) * 0.5;
                center_candidate = Some(Point3::from_vec(inv * rhs));
                break 'search;
            }
        }
    }
    let center = center_candidate?;
    let radii: Vec<f64> = points.iter().map(|p| p.distance(center)).collect();
    let radius = radii.iter().sum::<f64>() / radii.len() as f64;
    if !(radius.is_finite() && radius > 1.0e-9) {
        return None;
    }
    let tolerance = 2.0e-7 * radius.max(1.0e-6) + 1.0e-11;
    if radii
        .iter()
        .any(|value| (*value - radius).abs() > tolerance)
    {
        return None;
    }
    for (point, normal) in points.iter().zip(normals.iter()) {
        let radial = (*point - center) / radius;
        if radial.magnitude() <= 0.5 || normal.normalize().dot(radial) < 0.999999 {
            return None;
        }
    }
    Some((center, radius))
}

fn face_plane_normal(face: &Face) -> Option<Vector3> {
    match face.oriented_surface() {
        TestSurface::Plane(plane) => {
            let n = plane.normal();
            let len = n.magnitude();
            (len.is_finite() && len > 1.0e-12).then(|| n / len)
        }
        TestSurface::Nurbs(surface) => {
            let (u_range, v_range) = surface.try_range_tuple();
            let ((u0, u1), (v0, v1)) = (u_range?, v_range?);
            let mut normal = None;
            let scale = (u1 - u0).abs().max((v1 - v0).abs()).max(1.0);
            for iu in 0..=3 {
                for iv in 0..=3 {
                    let u = u0 + (u1 - u0) * iu as f64 / 3.0;
                    let v = v0 + (v1 - v0) * iv as f64 / 3.0;
                    let n = surface.derivative_u(u, v).cross(surface.derivative_v(u, v));
                    let len = n.magnitude();
                    if !(len.is_finite() && len > 1.0e-12) {
                        return None;
                    }
                    let unit = n / len;
                    match normal {
                        Some(reference) if unit.dot(reference) < 1.0 - 1.0e-7 => return None,
                        Some(_) => {}
                        None => normal = Some(unit),
                    }
                }
            }
            let n = normal?;
            let origin = surface.evaluate(0.5 * (u0 + u1), 0.5 * (v0 + v1));
            for iu in 0..=3 {
                for iv in 0..=3 {
                    let u = u0 + (u1 - u0) * iu as f64 / 3.0;
                    let v = v0 + (v1 - v0) * iv as f64 / 3.0;
                    if n.dot(surface.evaluate(u, v) - origin).abs() > 1.0e-5 * scale {
                        return None;
                    }
                }
            }
            Some(n)
        }
    }
}

fn expected_corner_centers(shell: &Shell, selected_edges: &[Edge], radius: f64) -> Vec<Point3> {
    let mut edge_faces: std::collections::HashMap<EdgeId, Vec<usize>> =
        std::collections::HashMap::new();
    for (face_index, face) in shell.iter().enumerate() {
        for edge in face.edge_iter() {
            edge_faces.entry(edge.id()).or_default().push(face_index);
        }
    }
    let mut selected_ids = std::collections::HashSet::new();
    let mut incident: std::collections::HashMap<VertexId, Vec<Edge>> =
        std::collections::HashMap::new();
    for edge in selected_edges {
        if !selected_ids.insert(edge.id()) {
            continue;
        }
        let (front, back) = edge.ends();
        for vertex in [front, back] {
            incident.entry(vertex.id()).or_default().push(edge.clone());
        }
    }
    let mut centers = Vec::new();
    for (&vertex_id, edges) in &incident {
        if edges.len() != 3 {
            continue;
        }
        let vertex = edges[0].ends().0;
        let vertex_point = if vertex.id() == vertex_id {
            vertex.point()
        } else {
            let (_, back) = edges[0].ends();
            if back.id() != vertex_id {
                continue;
            }
            back.point()
        };
        let mut faces: Vec<usize> = Vec::new();
        for edge in edges {
            if let Some(adj) = edge_faces.get(&edge.id()) {
                for &face in adj {
                    if !faces.contains(&face) {
                        faces.push(face);
                    }
                }
            }
        }
        if faces.len() != 3 {
            continue;
        }
        let mut normals = [Vector3::zero(); 3];
        let mut ok = true;
        for (slot, &face_index) in faces.iter().enumerate() {
            match face_plane_normal(&shell[face_index]) {
                Some(normal) => normals[slot] = normal,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let det = normals[0].dot(normals[1].cross(normals[2]));
        if !(det.is_finite() && det.abs() > 1.0e-6) {
            continue;
        }
        let matrix = Matrix3::from_cols(normals[0], normals[1], normals[2]).transpose();
        if let Some(inv) = matrix.invert() {
            let offset = inv * Vector3::new(-radius, -radius, -radius);
            centers.push(Point3::from_vec(vertex_point.to_vec() + offset));
        }
    }
    centers.sort_by_key(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]);
    centers
}

fn assert_spherical_carriers(
    shell: &Shell,
    expected_centers: &[Point3],
    radius: f64,
    scale: f64,
    label: &str,
) {
    let mut detected = Vec::new();
    for face in shell.iter() {
        if let TestSurface::Nurbs(surface) = face.oriented_surface()
            && let Some((center, detected_radius)) = analytic_spherical_surface(&surface)
        {
            detected.push((center, detected_radius));
        }
    }
    assert_eq!(
        detected.len(),
        expected_centers.len() * 3,
        "{label}: expected {} exact spherical carrier faces, found {}",
        expected_centers.len() * 3,
        detected.len()
    );
    let center_tol = 2.0e-5 * scale.max(1.0e-2);
    for expected in expected_centers {
        let matches: Vec<&(Point3, f64)> = detected
            .iter()
            .filter(|(center, _)| center.distance(*expected) <= center_tol)
            .collect();
        assert_eq!(
            matches.len(),
            3,
            "{label}: expected 3 spherical patches at center {expected:?}, found {}",
            matches.len()
        );
        for (_, detected_radius) in matches {
            assert!(
                (detected_radius - radius).abs() <= 2.0e-5 * radius.max(1.0e-9),
                "{label}: spherical carrier radius {detected_radius} != {radius}"
            );
        }
    }
}

fn uniform_prism_volume(area_p: f64, perimeter_p: f64, height_p: f64, radius: f64) -> f64 {
    let mean_curvature = 0.5 * std::f64::consts::PI * perimeter_p + std::f64::consts::PI * height_p;
    area_p * height_p
        + (2.0 * area_p + perimeter_p * height_p) * radius
        + mean_curvature * radius * radius
        + (4.0 * std::f64::consts::PI / 3.0) * radius.powi(3)
}

fn triangle_prism_volume(side: f64, height: f64, radius: f64) -> f64 {
    let side_p = side - 2.0 * 3.0_f64.sqrt() * radius;
    let height_p = height - 2.0 * radius;
    let area_p = 3.0_f64.sqrt() / 4.0 * side_p * side_p;
    let perimeter_p = 3.0 * side_p;
    uniform_prism_volume(area_p, perimeter_p, height_p, radius)
}

fn hex_prism_volume(side: f64, height: f64, radius: f64) -> f64 {
    let side_p = side - 2.0 * radius / 3.0_f64.sqrt();
    let height_p = height - 2.0 * radius;
    let area_p = 3.0 * 3.0_f64.sqrt() / 2.0 * side_p * side_p;
    let perimeter_p = 6.0 * side_p;
    uniform_prism_volume(area_p, perimeter_p, height_p, radius)
}

fn build_corner_cut_block_se3(side: f64, cut: f64, pose: Matrix4) -> Shell {
    let s = side;
    let c = side - cut;
    let pts = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(s, 0.0, 0.0),
        Point3::new(s, s, 0.0),
        Point3::new(0.0, s, 0.0),
        Point3::new(0.0, 0.0, s),
        Point3::new(s, 0.0, s),
        Point3::new(0.0, s, s),
        Point3::new(s, s, c),
        Point3::new(s, c, s),
        Point3::new(c, s, s),
    ];
    let faces: [&[usize]; 7] = [
        &[0, 3, 2, 1],
        &[4, 5, 8, 9, 6],
        &[0, 1, 5, 4],
        &[1, 2, 7, 8, 5],
        &[2, 3, 6, 9, 7],
        &[3, 0, 4, 6],
        &[7, 9, 8],
    ];
    build_polyhedron_se3(&pts, &faces, pose)
}

fn unique_edges(shell: &Shell) -> Vec<Edge> {
    let mut edges: Vec<Edge> = Vec::new();
    for edge in shell.edge_iter() {
        if !edges.iter().any(|known| known.id() == edge.id()) {
            edges.push(edge.clone());
        }
    }
    edges
}

fn build_twisted_tower_se3(
    side: f64,
    height: f64,
    twist_rad: f64,
    pose: Matrix4,
) -> (Shell, Vec<Edge>) {
    let half = 0.5 * side;
    let base_local = [
        Point3::new(-half, -half, 0.0),
        Point3::new(half, -half, 0.0),
        Point3::new(half, half, 0.0),
        Point3::new(-half, half, 0.0),
    ];
    let (s, c) = twist_rad.sin_cos();
    let top_local: [Point3; 4] = std::array::from_fn(|i| {
        let p = base_local[i];
        Point3::new(p.x * c - p.y * s, p.x * s + p.y * c, height)
    });
    let bot_p: [Point3; 4] = std::array::from_fn(|i| transform_point(pose, base_local[i]));
    let top_p: [Point3; 4] = std::array::from_fn(|i| transform_point(pose, top_local[i]));
    let vb: [Vertex; 4] = std::array::from_fn(|i| Vertex::new(bot_p[i]));
    let vt: [Vertex; 4] = std::array::from_fn(|i| Vertex::new(top_p[i]));
    let line = |a: &Vertex, b: &Vertex| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![a.point(), b.point()]);
        Edge::new(a, b, TestCurve::Nurbs(NurbsCurve::from(bsp)))
    };
    let bot_edges: [Edge; 4] = std::array::from_fn(|i| line(&vb[i], &vb[(i + 1) % 4]));
    let top_edges: [Edge; 4] = std::array::from_fn(|i| line(&vt[i], &vt[(i + 1) % 4]));
    let side_edges: [Edge; 4] = std::array::from_fn(|i| line(&vb[i], &vt[i]));
    let mut faces = Vec::with_capacity(6);
    let bot_wire = Wire::from(vec![
        bot_edges[3].inverse(),
        bot_edges[2].inverse(),
        bot_edges[1].inverse(),
        bot_edges[0].inverse(),
    ]);
    faces.push(Face::new(
        vec![bot_wire],
        TestSurface::Plane(Plane::new(bot_p[0], bot_p[3], bot_p[1])),
    ));
    let top_wire = Wire::from(vec![
        top_edges[0].clone(),
        top_edges[1].clone(),
        top_edges[2].clone(),
        top_edges[3].clone(),
    ]);
    faces.push(Face::new(
        vec![top_wire],
        TestSurface::Plane(Plane::new(top_p[0], top_p[1], top_p[3])),
    ));
    let kv = KnotVector::bezier_knot(1);
    for i in 0..4 {
        let j = (i + 1) % 4;
        let bsp = BsplineSurface::new(
            (kv.clone(), kv.clone()),
            vec![vec![bot_p[i], top_p[i]], vec![bot_p[j], top_p[j]]],
        );
        let wire = Wire::from(vec![
            bot_edges[i].clone(),
            side_edges[j].clone(),
            top_edges[i].inverse(),
            side_edges[i].inverse(),
        ]);
        faces.push(Face::new(
            vec![wire],
            TestSurface::Nurbs(NurbsSurface::from(bsp)),
        ));
    }
    let shell = Shell::from(faces);
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert!(shell.is_geometric_consistent());
    (shell, side_edges.to_vec())
}

fn fillet_rounded_edges(shell: &mut Shell, edges: &[Edge], radius: f64, label: &str) {
    must_ok(
        fillet_edges_with_options(
            shell,
            edges,
            &FilletOptions::constant(radius)
                .with_allow_vertex_blends(true)
                .with_allow_curve_approximation(true),
        ),
        label,
    );
}

fn assert_analytic_volume(shell: &Shell, expected: f64, label: &str) {
    let volume = analytic_shell_volume(shell)
        .unwrap_or_else(|| panic!("{label}: analytic B-rep volume integration failed"));
    let relative = (volume - expected).abs() / expected.abs();
    assert!(
        relative < 1.0e-6,
        "{label}: analytic volume {volume:.12} vs expected {expected:.12} (rel {relative:.3e})"
    );
}

/// WHAT: Generalization matrix for exact analytic spherical corner caps over
/// shape family, radius, off-axis SE(3) pose, and `0.01x`/`1x`/`100x` scale.
// Why: Exact spherical corner blends and horn-torus ends must match analytic volumes and close 0/0/0 at any scale/pose.
// Entry: `truck_craft_fillet::fillet_edges_with_options` -> `vertex_blend::try_fillet_vertex_blend`.
// Fails if: Fitted spherical/horn carriers, wrong insphere solve, or miter fallback leaks volume or self-intersections.
/// WHY: Proves the insphere solve `M(c - v) = (-r, -r, -r)` and stereographic
/// sphere carrier work for arbitrary convex trihedral primes, not just boxes.
/// ROOT CAUSE: The previous fitted degree-7 Bezier corner patch and miter
/// fallback deviated from analytic solid volumes on non-orthogonal corners.
/// INVARIANT: Every convex three-plane equal-radius corner emits exact
/// `SphericalSurface` carriers with the analytic center/radius, 0/0/0
/// watertight meshes, SI == 0, strict seal checks, and analytic volume error
/// below 1e-6.
/// GENERALIZATION: L-prism witness, 60-degree and 120-degree prisms, oblique
/// bevel-block, multiple radii, SE(3) rotation about `(1,2,3)` with far
/// translation, and 0.01x/1x/100x scales.
#[test]
fn analytic_spherical_corner_matrix() {
    let unit_pose = Matrix4::identity();
    let se3 = off_axis_se3(0.91, Vector3::new(-8.0, 5.0, 11.0));
    let se3_small = off_axis_se3(0.37, Vector3::new(0.04, 0.07, -0.06));
    let se3_large = off_axis_se3(1.17, Vector3::new(-140.0, 90.0, 120.0));

    // L-prism witness (all 17 convex edges, concave vertical edge sharp).
    let l_exact_unit = 126.0 + 187.0 * PI / 12.0 + PI * PI / 4.0;
    let l_cases: &[(&str, f64, Matrix4)] = &[
        ("l_prism_1x", 1.0, unit_pose),
        ("l_prism_se3_1x", 1.0, se3),
        ("l_prism_0_01x", 0.01, se3_small),
        ("l_prism_100x", 100.0, se3_large),
    ];
    for &(label, scale, pose) in l_cases {
        let radius = scale;
        let mut shell = build_l_prism_witness(scale, pose);
        let inv = invert_rigid(pose);
        let to_local = |point: Point3| transform_point(inv, point);
        let mut edges = Vec::new();
        for edge in unique_edges(&shell) {
            let a = to_local(edge.front().point());
            let b = to_local(edge.back().point());
            let concave = (a.x - 3.0 * scale).abs() < 1.0e-3 * scale
                && (a.y - 3.0 * scale).abs() < 1.0e-3 * scale
                && (b.x - 3.0 * scale).abs() < 1.0e-3 * scale
                && (b.y - 3.0 * scale).abs() < 1.0e-3 * scale;
            if !concave {
                edges.push(edge);
            }
        }
        assert_eq!(edges.len(), 17, "{label}: expected 17 convex edges");
        let centers = expected_corner_centers(&shell, &edges, radius);
        assert_eq!(centers.len(), 10, "{label}: expected 10 convex corners");
        fillet_rounded_edges(&mut shell, &edges, radius, label);
        assert_clean_shell(&shell, scale, 0.02, label);
        assert_analytic_volume(&shell, l_exact_unit * scale.powi(3), label);
        assert_spherical_carriers(&shell, &centers, radius, scale, label);
    }

    // Triangular prism (60-degree corners) across multiple radii and poses.
    let tri_side = 12.0_f64;
    let tri_height = 12.0_f64;
    let tri_outline = [
        (0.0, 0.0),
        (tri_side, 0.0),
        (0.5 * tri_side, 0.5 * 3.0_f64.sqrt() * tri_side),
    ];
    let tri_cases: &[(&str, f64, f64, Matrix4)] = &[
        ("tri_60deg_r0_5", 1.0, 0.5, unit_pose),
        ("tri_60deg_r1_5", 1.0, 1.5, unit_pose),
        ("tri_60deg_se3", 1.0, 1.0, se3),
        ("tri_60deg_0_01x", 0.01, 1.0, se3_small),
        ("tri_60deg_100x", 100.0, 1.0, se3_large),
    ];
    for &(label, scale, r_unit, pose) in tri_cases {
        let radius = r_unit * scale;
        let mut shell = build_prism_se3(&tri_outline, tri_height, scale, pose);
        let edges = unique_edges(&shell);
        assert_eq!(edges.len(), 9, "{label}: expected 9 edges");
        let centers = expected_corner_centers(&shell, &edges, radius);
        assert_eq!(centers.len(), 6, "{label}: expected 6 corners");
        fillet_rounded_edges(&mut shell, &edges, radius, label);
        assert_clean_shell(&shell, scale, 0.02, label);
        let expected = triangle_prism_volume(tri_side * scale, tri_height * scale, radius);
        assert_analytic_volume(&shell, expected, label);
        assert_spherical_carriers(&shell, &centers, radius, scale, label);
    }

    // Hexagonal prism (120-degree corners) across multiple radii and poses.
    let hex_side = 8.0_f64;
    let hex_height = 12.0_f64;
    let hex_outline: Vec<(f64, f64)> = (0..6)
        .map(|i| {
            let angle = std::f64::consts::TAU * i as f64 / 6.0;
            (hex_side * angle.cos(), hex_side * angle.sin())
        })
        .collect();
    let hex_cases: &[(&str, f64, f64, Matrix4)] = &[
        ("hex_120deg_r0_5", 1.0, 0.5, unit_pose),
        ("hex_120deg_r2", 1.0, 2.0, unit_pose),
        ("hex_120deg_se3", 1.0, 1.0, se3),
        ("hex_120deg_0_01x", 0.01, 1.0, se3_small),
        ("hex_120deg_100x", 100.0, 1.0, se3_large),
    ];
    for &(label, scale, r_unit, pose) in hex_cases {
        let radius = r_unit * scale;
        let mut shell = build_prism_se3(&hex_outline, hex_height, scale, pose);
        let edges = unique_edges(&shell);
        assert_eq!(edges.len(), 18, "{label}: expected 18 edges");
        let centers = expected_corner_centers(&shell, &edges, radius);
        assert_eq!(centers.len(), 12, "{label}: expected 12 corners");
        fillet_rounded_edges(&mut shell, &edges, radius, label);
        assert_clean_shell(&shell, scale, 0.02, label);
        let expected = hex_prism_volume(hex_side * scale, hex_height * scale, radius);
        assert_analytic_volume(&shell, expected, label);
        assert_spherical_carriers(&shell, &centers, radius, scale, label);
    }

    // Oblique corner-cut block: 3 bevel faces non-orthogonal, all 15 edges.
    let cut_cases: &[(&str, f64, f64, Matrix4)] = &[
        ("corner_cut_r0_6", 1.0, 0.6, unit_pose),
        ("corner_cut_r1", 1.0, 1.0, unit_pose),
        ("corner_cut_se3", 1.0, 0.8, se3),
        ("corner_cut_0_01x", 0.01, 0.8, se3_small),
        ("corner_cut_100x", 100.0, 0.8, se3_large),
    ];
    for &(label, scale, r_unit, pose) in cut_cases {
        let radius = r_unit * scale;
        let mut shell = build_corner_cut_block_se3(10.0 * scale, 4.0 * scale, pose);
        let edges = unique_edges(&shell);
        assert_eq!(edges.len(), 15, "{label}: expected 15 edges");
        let centers = expected_corner_centers(&shell, &edges, radius);
        assert_eq!(centers.len(), 10, "{label}: expected 10 corners");
        let volume_before = analytic_shell_volume(&shell)
            .unwrap_or_else(|| panic!("{label}: initial analytic volume failed"));
        must_ok(
            fillet_edges_with_options(
                &mut shell,
                &edges,
                &FilletOptions::constant(radius)
                    .with_allow_vertex_blends(true)
                    .with_allow_edge_consumption(true)
                    .with_allow_curve_approximation(true),
            ),
            label,
        );
        assert_clean_shell(&shell, scale, 0.02, label);
        let volume_after = analytic_shell_volume(&shell)
            .unwrap_or_else(|| panic!("{label}: final analytic volume failed"));
        assert!(
            volume_after.is_finite() && volume_after > 0.0 && volume_after < volume_before,
            "{label}: volume {volume_after:.9} must reduce from {volume_before:.9}"
        );
        assert_spherical_carriers(&shell, &centers, radius, scale, label);
    }
}

// Why: Chain B fillet must stay under the 10 s release budget without losing watertightness.
// Entry: `fillet_rounded_edges` -> `truck_craft_fillet::fillet_edges_with_options`.
// Fails if: Release fillet exceeds 10 s, opens the shell, or produces non-0/0/0 watertight counts.
/// WHAT: Chain B fillet-phase timing and watertightness anchor on the twisted
/// loft tower equivalent to `twisted loft -> drill -> fillet`.
/// WHY: Keeps the rolling-ball projection loops under the 10 s release budget
/// without weakening any inclusion or audit check.
/// ROOT CAUSE: Repeated global surface searches, un-warm-started Newton
/// projection, and over-refined adaptive divisions dominated Chain B fillet.
/// INVARIANT: `--release` fillet completes in under 10 s and preserves
/// `Closed`, `is_geometric_consistent()`, and 0/0/0 watertightness.
/// GENERALIZATION: Matches the Chain B cross-section, height, 45-degree twist,
/// and radius; full-loft Boolean drill and seal are covered by
/// `truck-craft-solid` `stage2g_3_chaining_acid_audit`.
#[test]
fn chain_b_twisted_loft_fillet_release_budget() {
    let label = "chain_b_twisted_loft_fillet";
    let (mut shell, side_edges) =
        build_twisted_tower_se3(40.0, 100.0, 45.0_f64.to_radians(), Matrix4::identity());
    let volume_before = assert_clean_shell(&shell, 1.0, 0.02, "chain_b_twisted_before");
    let started = Instant::now();
    fillet_rounded_edges(&mut shell, &[side_edges[0].clone()], 1.5, label);
    let elapsed = started.elapsed();
    let volume_after = assert_clean_shell(&shell, 1.0, 0.02, label);
    assert!(
        volume_after > 0.0 && volume_after < volume_before,
        "{label}: fillet volume {volume_after} not below {volume_before}"
    );
    if !cfg!(debug_assertions) {
        assert!(
            elapsed.as_secs_f64() < 10.0,
            "{label}: release fillet took {:.3} s (budget 10 s)",
            elapsed.as_secs_f64()
        );
    }
}

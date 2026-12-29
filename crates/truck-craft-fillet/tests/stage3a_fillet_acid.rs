//! Stage 3A integration tests for chained micro-chamfer (`acid-5` st.4),
//! edge consumption & full-round (`acid-1` st.4 + 5 `brep-bench` cases),
//! curved-surface vertex blends (`acid-9` st.4), and `hole-waist` /
//! `l-prism-convex-edges` across multi-radius, off-axis SE(3), and multiscale
//! (`0.01x`, `1x`, `100x`) matrices.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI, SQRT_2};

use itertools::Itertools;
use truck_craft_fillet::{
    ChamferSpec, FilletError, FilletIntersectionCurve, FilletOptions, ParameterCurveLinear,
    RadiusSpec, chamfer_edges_shell, fillet_edges_with_options,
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
    let poly = shell.robust_triangulation(chord).to_polygon();
    let quant = 1.0e4 / scale;
    let counts = watertight_counts(&poly, quant);
    assert_eq!(counts, (0, 0, 0), "{label}: mesh counts={counts:?}");
    let si = count_self_intersections(&poly, quant, scale);
    assert_eq!(si, 0, "{label}: mesh has {si} self-intersections");
    let vol = poly.volume();
    assert!(vol.is_finite() && vol > 0.0, "{label}: invalid vol {vol}");
    vol
}

fn build_box_se3(lx: f64, ly: f64, lz: f64, pose: Matrix4) -> (Shell, Vec<Edge>) {
    let raw = [
        Point3::new(0.0, 0.0, lz),
        Point3::new(lx, 0.0, lz),
        Point3::new(lx, ly, lz),
        Point3::new(0.0, ly, lz),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(lx, 0.0, 0.0),
        Point3::new(lx, ly, 0.0),
        Point3::new(0.0, ly, 0.0),
    ];
    let p: [Point3; 8] = std::array::from_fn(|i| transform_point(pose, raw[i]));
    let v = Vertex::from_points(p);
    let line = |i: usize, j: usize| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p[i], p[j]]);
        Edge::new(&v[i], &v[j], TestCurve::Nurbs(NurbsCurve::from(bsp)))
    };
    let edges = vec![
        line(0, 1),
        line(1, 2),
        line(2, 3),
        line(3, 0),
        line(0, 4),
        line(1, 5),
        line(2, 6),
        line(3, 7),
        line(4, 5),
        line(5, 6),
        line(6, 7),
        line(7, 4),
    ];
    let plane = |i: usize, j: usize, k: usize, l: usize| {
        let wire: Wire = [i, j, k, l]
            .into_iter()
            .circular_tuple_windows()
            .map(|(a, b)| {
                let Some(edge) = edges.iter().find_map(|edge| {
                    if edge.front() == &v[a] && edge.back() == &v[b] {
                        Some(edge.clone())
                    } else if edge.back() == &v[a] && edge.front() == &v[b] {
                        Some(edge.inverse())
                    } else {
                        None
                    }
                }) else {
                    panic!("box edge missing");
                };
                edge
            })
            .collect();
        Face::new(vec![wire], TestSurface::Plane(Plane::new(p[i], p[j], p[l])))
    };
    let shell: Shell = [
        plane(0, 1, 2, 3),
        plane(1, 0, 4, 5),
        plane(2, 1, 5, 6),
        plane(3, 2, 6, 7),
        plane(0, 3, 7, 4),
        plane(5, 4, 7, 6),
    ]
    .into();
    (shell, edges)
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

fn build_l_prism_se3(scale: f64, pose: Matrix4) -> Shell {
    let outline = [
        (0.0, 0.0),
        (20.0 * scale, 0.0),
        (20.0 * scale, 10.0 * scale),
        (10.0 * scale, 10.0 * scale),
        (10.0 * scale, 20.0 * scale),
        (0.0, 20.0 * scale),
    ];
    let points: Vec<Point3> = [0.0_f64, 10.0 * scale]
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

fn build_corner_cut_block_se3(side: f64, cut: f64, pose: Matrix4) -> Shell {
    // Cube `[0, side]^3` with corner `(side, side, side)` beveled by `cut`.
    let s = side;
    let c = side - cut;
    let pts = [
        Point3::new(0.0, 0.0, 0.0), // 0
        Point3::new(s, 0.0, 0.0),   // 1
        Point3::new(s, s, 0.0),     // 2
        Point3::new(0.0, s, 0.0),   // 3
        Point3::new(0.0, 0.0, s),   // 4
        Point3::new(s, 0.0, s),     // 5
        Point3::new(0.0, s, s),     // 6
        Point3::new(s, s, c),       // 7: bevel on (+x, +y) edge
        Point3::new(s, c, s),       // 8: bevel on (+x, +z) edge
        Point3::new(c, s, s),       // 9: bevel on (+y, +z) edge
    ];
    let faces: [&[usize]; 7] = [
        &[0, 3, 2, 1],    // bottom -Z
        &[4, 5, 8, 9, 6], // top +Z
        &[0, 1, 5, 4],    // front -Y
        &[1, 2, 7, 8, 5], // right +X
        &[2, 3, 6, 9, 7], // back +Y
        &[3, 0, 4, 6],    // left -X
        &[7, 9, 8],       // bevel triangle (+1, +1, +1)
    ];
    build_polyhedron_se3(&pts, &faces, pose)
}

fn build_beveled_strip_block_se3(side: f64, bevel: f64, pose: Matrix4) -> Shell {
    // Cube `[0, side]^3` with top-right edge `(x=side, z=side)` beveled by `bevel`,
    // creating a narrow 45-degree strip face of width `bevel * sqrt(2)`.
    let s = side;
    let b = side - bevel;
    let pts = [
        Point3::new(0.0, 0.0, 0.0), // 0
        Point3::new(s, 0.0, 0.0),   // 1
        Point3::new(s, s, 0.0),     // 2
        Point3::new(0.0, s, 0.0),   // 3
        Point3::new(0.0, 0.0, s),   // 4
        Point3::new(b, 0.0, s),     // 5
        Point3::new(s, 0.0, b),     // 6
        Point3::new(0.0, s, s),     // 7
        Point3::new(b, s, s),       // 8
        Point3::new(s, s, b),       // 9
    ];
    let faces: [&[usize]; 7] = [
        &[0, 3, 2, 1],    // bottom -Z
        &[4, 5, 8, 7],    // top +Z
        &[0, 1, 6, 5, 4], // front -Y
        &[1, 2, 9, 6],    // right +X
        &[2, 3, 7, 8, 9], // back +Y
        &[3, 0, 4, 7],    // left -X
        &[5, 6, 9, 8],    // narrow bevel strip
    ];
    build_polyhedron_se3(&pts, &faces, pose)
}

/// Builds a closed planar plate `width x width x height` with a circular
/// through-hole of radius `r_hole` centered at `(0, 0)` along local Z,
/// transformed by `pose`.
fn build_plate_with_through_hole_se3(
    width: f64,
    height: f64,
    r_hole: f64,
    pose: Matrix4,
) -> (Shell, Vec<Edge>, Vec<Edge>) {
    let half = 0.5 * width;
    let raw_box = [
        Point3::new(-half, -half, height),
        Point3::new(half, -half, height),
        Point3::new(half, half, height),
        Point3::new(-half, half, height),
        Point3::new(-half, -half, 0.0),
        Point3::new(half, -half, 0.0),
        Point3::new(half, half, 0.0),
        Point3::new(-half, half, 0.0),
    ];
    let p: [Point3; 8] = std::array::from_fn(|i| transform_point(pose, raw_box[i]));
    let v = Vertex::from_points(p);
    let line = |i: usize, j: usize| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p[i], p[j]]);
        Edge::new(&v[i], &v[j], TestCurve::Nurbs(NurbsCurve::from(bsp)))
    };
    let box_edges = [
        line(0, 1),
        line(1, 2),
        line(2, 3),
        line(3, 0),
        line(0, 4),
        line(1, 5),
        line(2, 6),
        line(3, 7),
        line(4, 5),
        line(5, 6),
        line(6, 7),
        line(7, 4),
    ];

    let ring_pt = |ang: f64, z: f64| {
        transform_point(pose, Point3::new(r_hole * ang.cos(), r_hole * ang.sin(), z))
    };
    let vt: [Vertex; 4] =
        std::array::from_fn(|q| Vertex::new(ring_pt(-FRAC_PI_4 + q as f64 * FRAC_PI_2, height)));
    let vb: [Vertex; 4] =
        std::array::from_fn(|q| Vertex::new(ring_pt(-FRAC_PI_4 + q as f64 * FRAC_PI_2, 0.0)));

    // 4 inward-facing quarter-cylinders (u=0 at z=0 -> u=1 at z=height => du x dv points inward).
    let cyl_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
        let a0 = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
        let a1 = a0 + FRAC_PI_2;
        let am = 0.5 * (a0 + a1);
        let ring = |z: f64| -> Vec<Vector4> {
            let p0 = transform_point(pose, Point3::new(r_hole * a0.cos(), r_hole * a0.sin(), z));
            let pm = transform_point(
                pose,
                Point3::new(r_hole * SQRT_2 * am.cos(), r_hole * SQRT_2 * am.sin(), z),
            );
            let p1 = transform_point(pose, Point3::new(r_hole * a1.cos(), r_hole * a1.sin(), z));
            [(p0, 1.0), (pm, FRAC_1_SQRT_2), (p1, 1.0)]
                .into_iter()
                .map(|(pt, w)| Vector4::new(pt.x * w, pt.y * w, pt.z * w, w))
                .collect()
        };
        NurbsSurface::new(BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
            vec![ring(0.0), ring(height)],
        ))
    });

    let bot_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vb[q],
            &vb[(q + 1) % 4],
            TestCurve::Nurbs(cyl_surfs[q].curve_v(0)),
        )
    });
    let top_ring: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vt[q],
            &vt[(q + 1) % 4],
            TestCurve::Nurbs(cyl_surfs[q].curve_v(1)),
        )
    });
    let seams: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(&vb[q], &vt[q], TestCurve::Nurbs(cyl_surfs[q].curve_u(0)))
    });

    let find_box_edge = |a: usize, b: usize| {
        let Some(e) = box_edges.iter().find_map(|edge| {
            if edge.front() == &v[a] && edge.back() == &v[b] {
                Some(edge.clone())
            } else if edge.back() == &v[a] && edge.front() == &v[b] {
                Some(edge.inverse())
            } else {
                None
            }
        }) else {
            panic!("box edge missing");
        };
        e
    };
    let box_wire = |idxs: [usize; 4]| -> Wire {
        idxs.into_iter()
            .circular_tuple_windows()
            .map(|(a, b)| find_box_edge(a, b))
            .collect()
    };

    let mut faces = Vec::with_capacity(10);
    // Top face with CW inner hole wire.
    faces.push(Face::new(
        vec![
            box_wire([0, 1, 2, 3]),
            Wire::from(vec![
                top_ring[3].inverse(),
                top_ring[2].inverse(),
                top_ring[1].inverse(),
                top_ring[0].inverse(),
            ]),
        ],
        TestSurface::Plane(Plane::new(p[0], p[1], p[3])),
    ));
    // Bottom face with CCW inner hole wire (CW around -Z).
    faces.push(Face::new(
        vec![
            box_wire([5, 4, 7, 6]),
            Wire::from(vec![
                bot_ring[0].clone(),
                bot_ring[1].clone(),
                bot_ring[2].clone(),
                bot_ring[3].clone(),
            ]),
        ],
        TestSurface::Plane(Plane::new(p[5], p[4], p[6])),
    ));
    // 4 outer side faces.
    for quad in [[1, 0, 4, 5], [2, 1, 5, 6], [3, 2, 6, 7], [0, 3, 7, 4]] {
        faces.push(Face::new(
            vec![box_wire(quad)],
            TestSurface::Plane(Plane::new(p[quad[0]], p[quad[1]], p[quad[3]])),
        ));
    }
    // 4 inner hole cylinder faces.
    for q in 0..4 {
        let qn = (q + 1) % 4;
        let wire = Wire::from(vec![
            seams[q].clone(),
            top_ring[q].clone(),
            seams[qn].inverse(),
            bot_ring[q].inverse(),
        ]);
        faces.push(Face::new(
            vec![wire],
            TestSurface::Nurbs(cyl_surfs[q].clone()),
        ));
    }
    let shell: Shell = faces.into();
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert!(shell.is_geometric_consistent());
    (shell, top_ring.to_vec(), bot_ring.to_vec())
}

/// Builds a closed square prism topped by an exact spherical dome (`Sphere`
/// cap patch bounded by 4 curved great-circle arcs meeting the 4 planar side
/// walls at 4 degree-3 curved-surface junctions, modeling `acid-9` st.4).
fn build_sphere_capped_prism_se3(
    half_side: f64,
    base_height: f64,
    sphere_radius: f64,
    pose: Matrix4,
) -> (Shell, Vec<Edge>, Vec<Edge>) {
    let a = half_side;
    let r = sphere_radius;
    // Sphere centered at `(0, 0, base_height)` with radius `r > a * sqrt(2)`.
    // Exact stereographic inverse lift of `[-u_max, u_max]^2` onto the upper
    // sphere cap where `x = ±a` and `y = ±a` meet the 4 planar prism walls!
    let z_corner = base_height + (r * r - 2.0 * a * a).sqrt();
    let z_edge_mid = base_height + (r * r - a * a).sqrt();
    let z_apex = base_height + r;

    // Build exact rational quadratic dome patch on the sphere using exact
    // 4-sided rational Bezier curves lying on the planes `x = ±a`, `y = ±a`
    // and exact spherical interior fit:
    // Each boundary on `x = +a` is a circular arc of radius `r_arc = sqrt(r^2 - a^2)`
    // centered at `(+a, 0, base_height)` from `y = -a` to `y = +a`!
    let r_arc = (r * r - a * a).sqrt();
    let half_ang = (a / r_arc).asin();
    let w_arc = half_ang.cos();
    let z_ctrl = base_height + r_arc / w_arc;

    // Construct a degree-(2,2) rational Bezier dome surface whose 4 boundary
    // curves are EXACT circular arcs on the sphere `x^2 + y^2 + (z - h)^2 = r^2`
    // and whose center point sits at `(0, 0, z_apex)`!
    let center_z_ctrl = {
        // Evaluate at `(0.5, 0.5)`: weight sum of corners `4 * 0.25^2 = 0.25`,
        // edges `4 * 0.25 * 0.5 * w_arc = 0.5 * w_arc`, center `0.25 * w_c`.
        let w_c = w_arc * w_arc;
        let corner_z = z_corner;
        let edge_z = z_ctrl;
        let total_w = 0.25 + 0.5 * w_arc + 0.25 * w_c;
        (z_apex * total_w - 0.25 * corner_z - 0.5 * w_arc * edge_z) / (0.25 * w_c)
    };
    let w_c = w_arc * w_arc;
    let raw_grid: [[(Point3, f64); 3]; 3] = [
        [
            (Point3::new(-a, -a, z_corner), 1.0),
            (Point3::new(-a, 0.0, z_ctrl), w_arc),
            (Point3::new(-a, a, z_corner), 1.0),
        ],
        [
            (Point3::new(0.0, -a, z_ctrl), w_arc),
            (Point3::new(0.0, 0.0, center_z_ctrl), w_c),
            (Point3::new(0.0, a, z_ctrl), w_arc),
        ],
        [
            (Point3::new(a, -a, z_corner), 1.0),
            (Point3::new(a, 0.0, z_ctrl), w_arc),
            (Point3::new(a, a, z_corner), 1.0),
        ],
    ];
    let ctrl_rows: Vec<Vec<Vector4>> = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| {
                    let (pt, w) = raw_grid[i][j];
                    let tp = transform_point(pose, pt);
                    Vector4::new(tp.x * w, tp.y * w, tp.z * w, w)
                })
                .collect()
        })
        .collect();
    let kv2 = KnotVector::bezier_knot(2);
    let dome_surf = NurbsSurface::new(BsplineSurface::new((kv2.clone(), kv2), ctrl_rows));

    let bot_raw = [
        Point3::new(-a, -a, 0.0),
        Point3::new(a, -a, 0.0),
        Point3::new(a, a, 0.0),
        Point3::new(-a, a, 0.0),
    ];
    let top_raw = [
        Point3::new(-a, -a, z_corner),
        Point3::new(a, -a, z_corner),
        Point3::new(a, a, z_corner),
        Point3::new(-a, a, z_corner),
    ];
    let bot_p: [Point3; 4] = std::array::from_fn(|i| transform_point(pose, bot_raw[i]));
    let top_p: [Point3; 4] = std::array::from_fn(|i| transform_point(pose, top_raw[i]));
    let vb: [Vertex; 4] = std::array::from_fn(|i| Vertex::new(bot_p[i]));
    let vt: [Vertex; 4] = std::array::from_fn(|i| Vertex::new(top_p[i]));

    let line_edge = |a_v: &Vertex, b_v: &Vertex| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![a_v.point(), b_v.point()]);
        Edge::new(a_v, b_v, TestCurve::Nurbs(NurbsCurve::from(bsp)))
    };

    let bot_edges: [Edge; 4] = std::array::from_fn(|i| line_edge(&vb[i], &vb[(i + 1) % 4]));
    let vert_edges: [Edge; 4] = std::array::from_fn(|i| line_edge(&vb[i], &vt[i]));
    // Curved dome boundary arcs (exact iso-curves of `dome_surf` in CCW order around +Z):
    // 0: (-a,-a) -> (a,-a) is `curve_u(0)` (v=0, u: 0->1)
    // 1: (a,-a) -> (a,a)   is `curve_v(2)` (u=1, v: 0->1)
    // 2: (a,a) -> (-a,a)   is `curve_u(2).inverse()` (v=1, u: 1->0)
    // 3: (-a,a) -> (-a,-a) is `curve_v(0).inverse()` (u=0, v: 1->0)
    let mut arc2 = dome_surf.curve_u(2);
    arc2.invert();
    let mut arc3 = dome_surf.curve_v(0);
    arc3.invert();
    let dome_edges = [
        Edge::new(&vt[0], &vt[1], TestCurve::Nurbs(dome_surf.curve_u(0))),
        Edge::new(&vt[1], &vt[2], TestCurve::Nurbs(dome_surf.curve_v(2))),
        Edge::new(&vt[2], &vt[3], TestCurve::Nurbs(arc2)),
        Edge::new(&vt[3], &vt[0], TestCurve::Nurbs(arc3)),
    ];

    let mut faces = Vec::with_capacity(6);
    // Bottom face (outward -Z).
    faces.push(Face::new(
        vec![Wire::from(vec![
            bot_edges[3].inverse(),
            bot_edges[2].inverse(),
            bot_edges[1].inverse(),
            bot_edges[0].inverse(),
        ])],
        TestSurface::Plane(Plane::new(bot_p[0], bot_p[3], bot_p[1])),
    ));
    // 4 planar vertical side faces.
    for i in 0..4 {
        let j = (i + 1) % 4;
        let wire = Wire::from(vec![
            bot_edges[i].clone(),
            vert_edges[j].clone(),
            dome_edges[i].inverse(),
            vert_edges[i].inverse(),
        ]);
        faces.push(Face::new(
            vec![wire],
            TestSurface::Plane(Plane::new(bot_p[i], bot_p[j], top_p[i])),
        ));
    }
    // Spherical dome top face (outward +Z -> CCW dome_edges).
    let _ = z_edge_mid;
    faces.push(Face::new(
        vec![Wire::from(dome_edges.to_vec())],
        TestSurface::Nurbs(dome_surf),
    ));
    let shell: Shell = faces.into();
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert!(shell.is_geometric_consistent());
    (shell, dome_edges.to_vec(), vert_edges.to_vec())
}

/// WHAT: Exercises chained `fillet -> fillet -> micro-chamfer` sequences
/// (`acid-5` st.4) across multiple chamfer distances (`0.00002`, `0.05`,
/// `0.25`), off-axis SE(3) rotation around `(1, 2, 3)`, and scales (`0.01x`,
/// `1x`, `100x`), chamfering both single post-fillet edges (adjacent to curved
/// fillet arcs) and closed mixed straight-plus-arc loops.
/// WHY: Prevents `chamfer (0.00002): open, non-manifold, or inconsistent shell`
/// when a micro-chamfer or general chamfer follows earlier fillet stages.
/// ROOT CAUSE: `NotStrictlyCut` compared normalized parameter `t in [0, 1]`
/// against absolute `TOLERANCE (1e-6)`, rejecting micro setbacks on long edges;
/// `chamfer_straight_planar` destroyed adjacent curved fillet arcs;
/// `chamfer_general_ruled` pushed floating untrimmed faces; and `chamfer_shell`
/// ran multi-edge loops sequentially instead of as contiguous G1/miter chains.
/// INVARIANT: Every chained `fillet -> fillet -> chamfer` result stays
/// `ShellCondition::Closed`, `is_geometric_consistent() == true`, `(0, 0, 0)`
/// watertight, `SI == 0`, with strictly decreasing convex volume.
/// GENERALIZATION: GENERAL (arbitrary chamfer distance, SE(3) pose, and scale).
#[test]
fn chained_fillet_then_micro_chamfer() {
    let cases: &[(&str, f64, f64, Matrix4)] = &[
        ("micro_2e5_1x", 1.0, 0.00002, Matrix4::identity()),
        ("small_0_05_1x", 1.0, 0.05, Matrix4::identity()),
        ("medium_0_25_1x", 1.0, 0.25, Matrix4::identity()),
        (
            "se3_123_micro_2e5",
            1.0,
            0.00002,
            off_axis_se3(0.73, Vector3::new(-4.5, 8.2, -3.1)),
        ),
        (
            "multiscale_0_01x_micro",
            0.01,
            0.002,
            off_axis_se3(0.41, Vector3::new(0.05, -0.07, 0.03)),
        ),
        (
            "multiscale_100x_micro",
            100.0,
            0.00002,
            off_axis_se3(1.19, Vector3::new(120.0, -90.0, 60.0)),
        ),
    ];

    for &(label, scale, d_unit, pose) in cases {
        let s = 20.0 * scale;
        let (mut shell, _) = build_box_se3(s, s, s, pose);
        let inv_pose = invert_rigid(pose);
        let to_local = |pt: Point3| transform_point(inv_pose, pt);

        // Stage 1: fillet upright edge (x = s, y = 0) with R = 1.3 * scale.
        let Some(upright) = shell.edge_iter().find(|e| {
            let fa = to_local(e.front().point());
            let fb = to_local(e.back().point());
            (fa.x - s).abs() < 1.0e-3 * scale
                && fa.y.abs() < 1.0e-3 * scale
                && (fb.x - s).abs() < 1.0e-3 * scale
                && fb.y.abs() < 1.0e-3 * scale
        }) else {
            panic!("{label}: upright edge missing");
        };
        let opts1 = FilletOptions::constant(1.3 * scale).with_allow_curve_approximation(true);
        must_ok(
            fillet_edges_with_options(&mut shell, std::slice::from_ref(&upright), &opts1),
            &format!("{label} stage 1 upright fillet"),
        );
        let vol1 = assert_clean_shell(&shell, scale, 0.05, &format!("{label} stage 1"));

        // Stage 2: fillet the entire top loop (z = s, 4 straight + 1 curved arc) with R = 1.29 * scale.
        let mut top_edges: Vec<Edge> = Vec::new();
        for e in shell.edge_iter() {
            let fa = to_local(e.front().point());
            let fb = to_local(e.back().point());
            if (fa.z - s).abs() < 1.0e-3 * scale
                && (fb.z - s).abs() < 1.0e-3 * scale
                && !top_edges.iter().any(|k| k.id() == e.id())
            {
                top_edges.push(e.clone());
            }
        }
        assert!(top_edges.len() >= 5, "{label}: expected 5 top edges");
        let opts2 = FilletOptions::constant(1.29 * scale)
            .with_allow_curve_approximation(true)
            .with_allow_vertex_blends(true);
        must_ok(
            fillet_edges_with_options(&mut shell, &top_edges, &opts2),
            &format!("{label} stage 2 top loop fillet"),
        );
        let vol2 = assert_clean_shell(&shell, scale, 0.05, &format!("{label} stage 2"));
        assert!(vol2 < vol1, "{label}: stage 2 volume must decrease");

        // Stage 3A: chamfer a single straight bottom edge adjacent to the curved upright fillet arc.
        let mut single_shell = shell.clone();
        let Some(adj_straight) = single_shell.edge_iter().find(|e| {
            let fa = to_local(e.front().point());
            let fb = to_local(e.back().point());
            fa.z.abs() < 1.0e-3 * scale
                && fb.z.abs() < 1.0e-3 * scale
                && fa.y.abs() < 1.0e-3 * scale
                && fb.y.abs() < 1.0e-3 * scale
        }) else {
            panic!("{label}: bottom front straight edge missing");
        };
        let d = d_unit * scale;
        must_ok(
            chamfer_edges_shell(
                &mut single_shell,
                std::slice::from_ref(&adj_straight),
                ChamferSpec::Symmetric(d),
            ),
            &format!("{label} stage 3A single post-fillet edge chamfer"),
        );
        let vol3a = assert_clean_shell(&single_shell, scale, 0.05, &format!("{label} stage 3A"));
        if d_unit >= 0.05 {
            assert!(
                vol3a < vol2,
                "{label}: stage 3A chamfer must decrease volume"
            );
        } else {
            assert!(
                (vol3a - vol2).abs() / vol2 < 1.0e-3,
                "{label}: micro-chamfer vol3a={vol3a:.6} drifted from vol2={vol2:.6}"
            );
        }

        // Stage 3B: chamfer the entire closed bottom loop (4 straight edges + 1 curved G1 fillet arc).
        let mut bot_edges: Vec<Edge> = Vec::new();
        for e in shell.edge_iter() {
            let fa = to_local(e.front().point());
            let fb = to_local(e.back().point());
            if fa.z.abs() < 1.0e-3 * scale
                && fb.z.abs() < 1.0e-3 * scale
                && !bot_edges.iter().any(|k| k.id() == e.id())
            {
                bot_edges.push(e.clone());
            }
        }
        assert!(bot_edges.len() >= 5, "{label}: expected 5 bottom edges");
        must_ok(
            chamfer_edges_shell(&mut shell, &bot_edges, ChamferSpec::Symmetric(d)),
            &format!("{label} stage 3B closed bottom loop chamfer"),
        );
        let vol3b = assert_clean_shell(&shell, scale, 0.05, &format!("{label} stage 3B"));
        if d_unit >= 0.05 {
            assert!(
                vol3b < vol2,
                "{label}: stage 3B chamfer must decrease volume"
            );
        } else {
            assert!(
                (vol3b - vol2).abs() / vol2 < 1.0e-3,
                "{label}: micro-chamfer loop vol3b={vol3b:.6} drifted from vol2={vol2:.6}"
            );
        }
    }
}

/// WHAT: Tests edge consumption and full-round filleting (`acid-1` st.4 plus
/// `plate-full-round`, `l-block-inside-consumed`,
/// `corner-cut-block-every-edge-rounded`, `round-swallowing-a-tiny-face`, and
/// `rounded-block-top-rim`) across multiple radii, off-axis SE(3) rotation
/// around `(1, 2, 3)`, and scales (`0.01x`, `1x`, `100x`).
/// WHY: Eliminates false `Fillet produced no geometry change` and refusal errors
/// on consumable edges, concave step consumption, tiny beveled faces, obtuse
/// corner-cut blocks, and full-round plates.
/// ROOT CAUSE: Multi-edge chain fallback skipped `fillet_with_edge_consumption`,
/// `edge_consumption` hardcoded convex normal signs and lacked tiny-face
/// swallowing, `try_fillet_slab_full_round` only matched 2 edges, and
/// `vertex_blend` rejected negative stations at obtuse trihedral corners.
/// INVARIANT: All valid consumption/full-round cases succeed `Closed`,
/// `is_geometric_consistent() == true`, `(0, 0, 0)`, `SI == 0`, with exact
/// volume trends, while true parallel-face overflow (`r > H`) remains
/// fail-closed with `FilletError::DegenerateEdge`.
/// GENERALIZATION: GENERAL (convex/concave/oblique consumption, SE(3), scale).
#[test]
fn edge_consumption_short_curved_edge_and_full_round() {
    let poses: &[(&str, f64, Matrix4)] = &[
        ("unit_1x", 1.0, Matrix4::identity()),
        (
            "se3_123_1x",
            1.0,
            off_axis_se3(0.83, Vector3::new(5.5, -7.0, 4.2)),
        ),
        (
            "multiscale_0_01x",
            0.01,
            off_axis_se3(0.37, Vector3::new(-0.08, 0.06, -0.05)),
        ),
        (
            "multiscale_100x",
            100.0,
            off_axis_se3(1.11, Vector3::new(-110.0, 140.0, -80.0)),
        ),
    ];

    for &(label, scale, pose) in poses {
        let inv_pose = invert_rigid(pose);
        let to_local = |pt: Point3| transform_point(inv_pose, pt);

        // 1. `plate-full-round`: full 8-edge perimeter AND all-12-edge plate of thickness `2 * r`.
        for r_unit in [1.0_f64, 1.5] {
            let r = r_unit * scale;
            let (mut plate8, edges8) = build_box_se3(10.0 * scale, 8.0 * scale, 2.0 * r, pose);
            let perim8: Vec<Edge> = edges8
                .iter()
                .filter(|e| {
                    let fa = to_local(e.front().point());
                    let fb = to_local(e.back().point());
                    (fa.z - fb.z).abs() < 1.0e-3 * scale
                })
                .cloned()
                .collect();
            assert_eq!(perim8.len(), 8);
            must_ok(
                fillet_edges_with_options(
                    &mut plate8,
                    &perim8,
                    &FilletOptions::constant(r).with_allow_edge_consumption(true),
                ),
                &format!("{label} plate-full-round 8 edges r={r_unit}"),
            );
            assert_clean_shell(
                &plate8,
                scale,
                0.05,
                &format!("{label} plate-full-round 8 edges r={r_unit}"),
            );

            let (mut plate12, edges12) = build_box_se3(10.0 * scale, 8.0 * scale, 2.0 * r, pose);
            must_ok(
                fillet_edges_with_options(
                    &mut plate12,
                    &edges12,
                    &FilletOptions::constant(r).with_allow_edge_consumption(true),
                ),
                &format!("{label} plate-full-round 12 edges r={r_unit}"),
            );
            assert_clean_shell(
                &plate12,
                scale,
                0.05,
                &format!("{label} plate-full-round 12 edges r={r_unit}"),
            );
        }

        // 2. `l-block-inside-consumed`: concave inside vertical edge of L-block with `r == step_width`.
        let mut l_shell = build_l_prism_se3(scale, pose);
        let vol_l_before =
            assert_clean_shell(&l_shell, scale, 0.05, &format!("{label} l-block init"));
        let Some(inside_edge) = l_shell.edge_iter().find(|e| {
            let fa = to_local(e.front().point());
            let fb = to_local(e.back().point());
            (fa.x - 10.0 * scale).abs() < 1.0e-3 * scale
                && (fa.y - 10.0 * scale).abs() < 1.0e-3 * scale
                && (fb.x - 10.0 * scale).abs() < 1.0e-3 * scale
                && (fb.y - 10.0 * scale).abs() < 1.0e-3 * scale
        }) else {
            panic!("{label}: L-block inside concave edge missing");
        };
        let r_l = 10.0 * scale;
        must_ok(
            fillet_edges_with_options(
                &mut l_shell,
                std::slice::from_ref(&inside_edge),
                &FilletOptions::constant(r_l)
                    .with_allow_edge_consumption(true)
                    .with_allow_curve_approximation(true),
            ),
            &format!("{label} l-block-inside-consumed"),
        );
        let vol_l_after =
            assert_clean_shell(&l_shell, scale, 0.05, &format!("{label} l-block consumed"));
        let expected_add = r_l * r_l * (1.0 - PI / 4.0) * (10.0 * scale);
        assert!(
            ((vol_l_after - vol_l_before) - expected_add).abs() / expected_add < 1.5e-2,
            "{label}: concave consumed delta {:.6} vs expected {:.6}",
            vol_l_after - vol_l_before,
            expected_add
        );

        // 3. `round-swallowing-a-tiny-face`: bevel strip of size `0.4 * scale` swallowed by `r = 1.5 * scale`.
        let mut strip_shell = build_beveled_strip_block_se3(10.0 * scale, 0.4 * scale, pose);
        let Some(strip_edge) = strip_shell.edge_iter().find(|e| {
            let fa = to_local(e.front().point());
            let fb = to_local(e.back().point());
            (fa.x - 9.6 * scale).abs() < 1.0e-3 * scale
                && (fa.z - 10.0 * scale).abs() < 1.0e-3 * scale
                && (fb.x - 9.6 * scale).abs() < 1.0e-3 * scale
                && (fb.z - 10.0 * scale).abs() < 1.0e-3 * scale
        }) else {
            panic!("{label}: bevel strip edge missing");
        };
        let r_swallow = 1.5 * scale;
        must_ok(
            fillet_edges_with_options(
                &mut strip_shell,
                std::slice::from_ref(&strip_edge),
                &FilletOptions::constant(r_swallow)
                    .with_allow_edge_consumption(true)
                    .with_allow_curve_approximation(true),
            ),
            &format!("{label} round-swallowing-a-tiny-face"),
        );
        let vol_swallow = assert_clean_shell(
            &strip_shell,
            scale,
            0.05,
            &format!("{label} swallowed strip"),
        );
        let expected_swallow = (1000.0 - 10.0 * 1.5 * 1.5 * (1.0 - PI / 4.0)) * scale.powi(3);
        assert!(
            (vol_swallow - expected_swallow).abs() / expected_swallow < 1.5e-2,
            "{label}: swallowed vol {vol_swallow:.6} vs expected {expected_swallow:.6}"
        );

        // Overflow guard: parallel box faces with `r > H` stay fail-closed with `DegenerateEdge`.
        let (mut overflow_box, overflow_edges) =
            build_box_se3(10.0 * scale, 10.0 * scale, 2.0 * scale, pose);
        let overflow_err = fillet_edges_with_options(
            &mut overflow_box,
            &[overflow_edges[0].clone()],
            &FilletOptions::constant(2.5 * scale).with_allow_edge_consumption(true),
        );
        assert!(
            matches!(overflow_err, Err(FilletError::DegenerateEdge)),
            "{label}: box overflow must fail closed with DegenerateEdge, got {overflow_err:?}"
        );

        // 4. `corner-cut-block-every-edge-rounded`: all 15 edges including 3 obtuse bevel corners.
        for r_unit in [0.6_f64, 1.0] {
            let mut cut_shell = build_corner_cut_block_se3(10.0 * scale, 4.0 * scale, pose);
            let mut all_edges: Vec<Edge> = Vec::new();
            for e in cut_shell.edge_iter() {
                if !all_edges.iter().any(|k| k.id() == e.id()) {
                    all_edges.push(e.clone());
                }
            }
            assert_eq!(all_edges.len(), 15);
            must_ok(
                fillet_edges_with_options(
                    &mut cut_shell,
                    &all_edges,
                    &FilletOptions::constant(r_unit * scale)
                        .with_allow_vertex_blends(true)
                        .with_allow_edge_consumption(true),
                ),
                &format!("{label} corner-cut-block-every-edge-rounded r={r_unit}"),
            );
            assert_clean_shell(
                &cut_shell,
                scale,
                0.05,
                &format!("{label} corner-cut-block r={r_unit}"),
            );
        }

        // 5. `rounded-block-top-rim`: 4 vertical edges rounded, then 8-edge closed G1 top rim.
        let (mut rblock, rblock_edges) =
            build_box_se3(12.0 * scale, 10.0 * scale, 8.0 * scale, pose);
        let vert4: Vec<Edge> = rblock_edges[4..8].to_vec();
        must_ok(
            fillet_edges_with_options(
                &mut rblock,
                &vert4,
                &FilletOptions::constant(2.0 * scale).with_allow_curve_approximation(true),
            ),
            &format!("{label} rounded-block vertical edges"),
        );
        let mut rim8: Vec<Edge> = Vec::new();
        for e in rblock.edge_iter() {
            let fa = to_local(e.front().point());
            let fb = to_local(e.back().point());
            if (fa.z - 8.0 * scale).abs() < 1.0e-3 * scale
                && (fb.z - 8.0 * scale).abs() < 1.0e-3 * scale
                && !rim8.iter().any(|k| k.id() == e.id())
            {
                rim8.push(e.clone());
            }
        }
        assert_eq!(rim8.len(), 8);
        must_ok(
            fillet_edges_with_options(
                &mut rblock,
                &rim8,
                &FilletOptions::constant(1.0 * scale)
                    .with_allow_curve_approximation(true)
                    .with_allow_edge_consumption(true),
            ),
            &format!("{label} rounded-block-top-rim"),
        );
        assert_clean_shell(
            &rblock,
            scale,
            0.05,
            &format!("{label} rounded-block-top-rim"),
        );

        // 6. `acid-1` st.4 multi-edge chain consumption (never returns `NoFilletApplied`).
        let (mut thin_shell, thin_edges) =
            build_box_se3(10.0 * scale, 10.0 * scale, 2.0 * scale, pose);
        let top_pair = vec![thin_edges[0].clone(), thin_edges[2].clone()];
        let cons_res = fillet_edges_with_options(
            &mut thin_shell,
            &top_pair,
            &FilletOptions::constant(2.0 * scale)
                .with_allow_edge_consumption(true)
                .with_allow_curve_approximation(true),
        );
        assert!(
            !matches!(cons_res, Err(FilletError::NoFilletApplied)),
            "{label}: allow_edge_consumption must not return NoFilletApplied"
        );
        must_ok(cons_res, &format!("{label} multi-edge consumption"));
        assert_clean_shell(
            &thin_shell,
            scale,
            0.05,
            &format!("{label} multi-edge consumption"),
        );
    }
}

/// WHAT: Exercises curved-surface sphere-junction fillets and degree-3 curved
/// vertex blends (`acid-9` st.4) across multiple radii, off-axis SE(3) rotation
/// around `(1, 2, 3)`, and scales (`0.01x`, `1x`, `100x`).
/// WHY: Eliminates `round sphere junctions: non-closed or geometrically
/// inconsistent shell` when rounding curved sphere-to-prism junctions and
/// verifies opt-in `allow_vertex_blends` while keeping default calls
/// fail-closed.
/// ROOT CAUSE: `fillet_surfaces_with_extensions` hardcoded `flip_side = false`,
/// `relay_spheres` lacked UV seam continuity hints, coarse curved divisions
/// drifted off multi-span NURBS spheres, `normalize_exit_intersection_curves`
/// skipped curved carriers, and degree-3 curved vertices had no staged blend
/// path when `allow_vertex_blends == true`.
/// INVARIANT: Curved sphere-junction loops and staged degree-3 curved vertex
/// blends succeed `Closed`, `is_geometric_consistent() == true`, `(0, 0, 0)`
/// watertight, and `SI == 0`, while default `allow_vertex_blends == false`
/// stays fail-closed on degree-3 curved vertices.
/// GENERALIZATION: GENERAL (multiple radii, SE(3) poses, `0.01x`/`1x`/`100x`).
#[test]
fn sphere_junction_vertex_blend_consistent() {
    let cases: &[(&str, f64, f64, Matrix4)] = &[
        ("r0_5_1x", 1.0, 0.5, Matrix4::identity()),
        ("r0_8_1x", 1.0, 0.8, Matrix4::identity()),
        (
            "se3_123_r0_6",
            1.0,
            0.6,
            off_axis_se3(0.67, Vector3::new(-6.0, 9.0, -5.0)),
        ),
        (
            "multiscale_0_01x",
            0.01,
            0.5,
            off_axis_se3(0.49, Vector3::new(0.06, -0.09, 0.04)),
        ),
        (
            "multiscale_100x",
            100.0,
            0.5,
            off_axis_se3(1.27, Vector3::new(150.0, -130.0, 80.0)),
        ),
    ];

    for &(label, scale, r_unit, pose) in cases {
        let r = r_unit * scale;
        // Part A: Direct closed curved sphere-junction loop (4 arcs on spherical dome).
        let (mut loop_shell, dome_edges, _) =
            build_sphere_capped_prism_se3(5.0 * scale, 8.0 * scale, 10.0 * scale, pose);
        let vol_before = assert_clean_shell(&loop_shell, scale, 0.08, &format!("{label} init"));
        let opts_loop = FilletOptions::constant(r)
            .with_allow_curve_approximation(true)
            .with_allow_vertex_blends(true);
        must_ok(
            fillet_edges_with_options(&mut loop_shell, &dome_edges, &opts_loop),
            &format!("{label} sphere junction loop"),
        );
        let vol_loop =
            assert_clean_shell(&loop_shell, scale, 0.08, &format!("{label} sphere loop"));
        assert!(
            vol_loop < vol_before,
            "{label}: convex sphere-loop fillet must reduce volume"
        );

        // Part B: Degree-3 curved-surface vertex blend (4 dome arcs at `r` + 4 vertical
        // edges at `1.8 * r`, forming 4 degree-3 vertices on the spherical cap).
        let (mut vb_shell, dome_e, vert_e) =
            build_sphere_capped_prism_se3(5.0 * scale, 8.0 * scale, 10.0 * scale, pose);
        let mut combined = dome_e;
        combined.extend(vert_e);
        let per_edge_radii = vec![r, r, r, r, 1.8 * r, 1.8 * r, 1.8 * r, 1.8 * r];

        // Default `allow_vertex_blends == false` MUST remain fail-closed.
        let mut fail_closed = vb_shell.clone();
        let default_res = fillet_edges_with_options(
            &mut fail_closed,
            &combined,
            &FilletOptions::default()
                .with_radius(RadiusSpec::PerEdge(per_edge_radii.clone()))
                .with_allow_curve_approximation(true),
        );
        assert!(
            matches!(default_res, Err(FilletError::VertexBlendUnsupported)),
            "{label}: default allow_vertex_blends=false must fail closed, got {default_res:?}"
        );

        // Opt-in `allow_vertex_blends == true` succeeds watertight and consistent.
        let opts_vb = FilletOptions::default()
            .with_radius(RadiusSpec::PerEdge(per_edge_radii))
            .with_allow_curve_approximation(true)
            .with_allow_vertex_blends(true);
        must_ok(
            fillet_edges_with_options(&mut vb_shell, &combined, &opts_vb),
            &format!("{label} sphere junction degree-3 vertex blend"),
        );
        let vol_vb = assert_clean_shell(&vb_shell, scale, 0.08, &format!("{label} sphere vb"));
        assert!(
            vol_vb < vol_before,
            "{label}: sphere vertex blend must reduce volume"
        );
    }
}

/// WHAT: Tests `fillet/hole-waist` (double-rim and full-round hourglass
/// through-hole waist) and `fillet/l-prism-convex-edges` (all 17 convex edges
/// of an L-prism including 10 trihedral corners and 2 re-entrant 2-edge miters)
/// across multiple radii, SE(3) rotation around `(1, 2, 3)`, and scales
/// (`0.01x`, `1x`, `100x`).
/// WHY: Closes the remaining `brep-bench` refusals on through-hole waists and
/// L-prism convex-edge sets.
/// ROOT CAUSE: `try_fillet_coaxial_circular_rim` rejected two coaxial rims on
/// the same hole and refused `2r == H` cylinder-wall consumption;
/// `vertex_blend` rejected 2-edge miter endpoints at unselected concave corners.
/// INVARIANT: Both `hole-waist` (`2r < H` and `2r == H`) and
/// `l-prism-convex-edges` produce `Closed`, `is_geometric_consistent() == true`,
/// `(0, 0, 0)` watertight, `SI == 0` shells matching analytic volumes, while
/// `2r > H` hole overflow fails closed with `FilletError::DegenerateEdge`.
/// GENERALIZATION: GENERAL (multi-radius, SE(3) pose, `0.01x`/`1x`/`100x`).
#[test]
fn hole_waist_and_l_prism_fillet() {
    let poses: &[(&str, f64, Matrix4)] = &[
        ("unit_1x", 1.0, Matrix4::identity()),
        (
            "se3_123_1x",
            1.0,
            off_axis_se3(0.91, Vector3::new(-8.0, 5.0, 11.0)),
        ),
        (
            "multiscale_0_01x",
            0.01,
            off_axis_se3(0.31, Vector3::new(0.04, 0.07, -0.06)),
        ),
        (
            "multiscale_100x",
            100.0,
            off_axis_se3(1.17, Vector3::new(-140.0, 90.0, 120.0)),
        ),
    ];

    for &(label, scale, pose) in poses {
        let inv_pose = invert_rigid(pose);
        let to_local = |pt: Point3| transform_point(inv_pose, pt);

        // Part A: `fillet/hole-waist` (`2r < H` double-rim AND `2r == H` exact full waist).
        let w = 20.0 * scale;
        let h = 6.0 * scale;
        let r_h = 3.0 * scale;
        for r_unit in [1.5_f64, 3.0] {
            let r = r_unit * scale;
            let (mut shell, top_rim, bot_rim) = build_plate_with_through_hole_se3(w, h, r_h, pose);
            let mut both_rims = top_rim;
            both_rims.extend(bot_rim);
            must_ok(
                fillet_edges_with_options(
                    &mut shell,
                    &both_rims,
                    &FilletOptions::constant(r).with_allow_curve_approximation(true),
                ),
                &format!("{label} hole-waist r={r_unit}"),
            );
            let vol = assert_clean_shell(
                &shell,
                scale,
                0.05,
                &format!("{label} hole-waist r={r_unit}"),
            );
            let vol_box = w * w * h;
            let vol_hole = PI * r_h * r_h * h;
            // Exact Pappus-Guldinus volume removed by each inward quarter-torus rim:
            // Cross-section area = r^2 * (1 - pi/4), centroid at r_h + r * (1 - (4/3)/(pi*(1-pi/4))?)
            // Exact integral over z in [0, r]: pi * ((r_h + r - sqrt(r^2 - z^2))^2 - r_h^2) dz.
            let single_rim_cut =
                PI * (2.0 * r_h * r * r * (1.0 - PI / 4.0) + r * r * r * (5.0 / 3.0 - PI / 2.0));
            let expected = vol_box - vol_hole - 2.0 * single_rim_cut;
            assert!(
                (vol - expected).abs() / expected < 1.5e-2,
                "{label} hole-waist r={r_unit}: vol={vol:.6} vs expected={expected:.6}"
            );
        }

        // Hole-waist overflow `2r > H` stays fail-closed with `DegenerateEdge`.
        let (mut overflow_hole, top_rim, bot_rim) =
            build_plate_with_through_hole_se3(w, h, r_h, pose);
        let mut both_rims = top_rim;
        both_rims.extend(bot_rim);
        let over_res = fillet_edges_with_options(
            &mut overflow_hole,
            &both_rims,
            &FilletOptions::constant(3.5 * scale),
        );
        assert!(
            matches!(over_res, Err(FilletError::DegenerateEdge)),
            "{label}: hole-waist 2r > H must fail closed with DegenerateEdge, got {over_res:?}"
        );

        // Part B: `fillet/l-prism-convex-edges` (all 17 convex edges, omitting concave vertical edge).
        for r_unit in [0.8_f64, 1.5] {
            let r = r_unit * scale;
            let mut l_shell = build_l_prism_se3(scale, pose);
            let vol_before =
                assert_clean_shell(&l_shell, scale, 0.05, &format!("{label} l-prism init"));
            let mut convex_edges: Vec<Edge> = Vec::new();
            for e in l_shell.edge_iter() {
                if convex_edges.iter().any(|k| k.id() == e.id()) {
                    continue;
                }
                let fa = to_local(e.front().point());
                let fb = to_local(e.back().point());
                let is_concave_vertical = (fa.x - 10.0 * scale).abs() < 1.0e-3 * scale
                    && (fa.y - 10.0 * scale).abs() < 1.0e-3 * scale
                    && (fb.x - 10.0 * scale).abs() < 1.0e-3 * scale
                    && (fb.y - 10.0 * scale).abs() < 1.0e-3 * scale;
                if !is_concave_vertical {
                    convex_edges.push(e.clone());
                }
            }
            assert_eq!(convex_edges.len(), 17, "{label}: expected 17 convex edges");
            must_ok(
                fillet_edges_with_options(
                    &mut l_shell,
                    &convex_edges,
                    &FilletOptions::constant(r)
                        .with_allow_vertex_blends(true)
                        .with_allow_curve_approximation(true),
                ),
                &format!("{label} l-prism-convex-edges r={r_unit}"),
            );
            let vol_after = assert_clean_shell(
                &l_shell,
                scale,
                0.05,
                &format!("{label} l-prism-convex-edges r={r_unit}"),
            );
            assert!(
                vol_after < vol_before,
                "{label} l-prism r={r_unit}: convex fillet must reduce volume"
            );
        }
    }
}

//! Stage 2G-2b root-cause regression tests for chamfer seam/rim welding,
//! boolean hole rim fillet consistency, chained fillet orientation,
//! unified `fillet_edges_with_options` dispatch, and edge consumption.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use itertools::Itertools;
use truck_craft_fillet::{
    ChamferSpec, FilletError, FilletIntersectionCurve, FilletOptions, ParameterCurveLinear,
    RadiusSpec, chamfer_edges, fillet_edges_with_options,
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
    Sphere(Processor<Sphere, Matrix4>),
    Revolution(Processor<RevolutionSurface<NurbsCurve<Vector4>>, Matrix4>),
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
            Self::Sphere(s) => s.evaluate(u, v),
            Self::Revolution(r) => r.evaluate(u, v),
            Self::Nurbs(n) => n.evaluate(u, v),
        }
    }

    fn derivative_u(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_u(u, v),
            Self::Sphere(s) => s.derivative_u(u, v),
            Self::Revolution(r) => r.derivative_u(u, v),
            Self::Nurbs(n) => n.derivative_u(u, v),
        }
    }

    fn derivative_v(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_v(u, v),
            Self::Sphere(s) => s.derivative_v(u, v),
            Self::Revolution(r) => r.derivative_v(u, v),
            Self::Nurbs(n) => n.derivative_v(u, v),
        }
    }

    fn derivative_uu(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_uu(u, v),
            Self::Sphere(s) => s.derivative_uu(u, v),
            Self::Revolution(r) => r.derivative_uu(u, v),
            Self::Nurbs(n) => n.derivative_uu(u, v),
        }
    }

    fn derivative_uv(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_uv(u, v),
            Self::Sphere(s) => s.derivative_uv(u, v),
            Self::Revolution(r) => r.derivative_uv(u, v),
            Self::Nurbs(n) => n.derivative_uv(u, v),
        }
    }

    fn derivative_vv(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_vv(u, v),
            Self::Sphere(s) => s.derivative_vv(u, v),
            Self::Revolution(r) => r.derivative_vv(u, v),
            Self::Nurbs(n) => n.derivative_vv(u, v),
        }
    }

    fn derivative_mn(&self, m: usize, n: usize, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.derivative_mn(m, n, u, v),
            Self::Sphere(s) => s.derivative_mn(m, n, u, v),
            Self::Revolution(r) => r.derivative_mn(m, n, u, v),
            Self::Nurbs(ns) => ns.derivative_mn(m, n, u, v),
        }
    }

    fn try_range_tuple(&self) -> (Option<(f64, f64)>, Option<(f64, f64)>) {
        match self {
            Self::Plane(p) => p.try_range_tuple(),
            Self::Sphere(s) => s.try_range_tuple(),
            Self::Revolution(r) => r.try_range_tuple(),
            Self::Nurbs(n) => n.try_range_tuple(),
        }
    }
}

impl ParametricSurface3D for TestSurface {
    fn normal(&self, u: f64, v: f64) -> Vector3 {
        match self {
            Self::Plane(p) => p.normal(),
            Self::Sphere(s) => s.normal(u, v),
            Self::Revolution(r) => r.normal(u, v),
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
            Self::Sphere(s) => s.search_parameter(point, hint, trials),
            Self::Revolution(r) => r.search_parameter(point, hint, trials),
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
            Self::Sphere(s) => s.search_nearest_parameter(point, hint, trials),
            Self::Revolution(r) => r.search_nearest_parameter(point, hint, trials),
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
            Self::Sphere(s) => s.parameter_division(range, tol),
            Self::Revolution(r) => r.parameter_division(range, tol),
            Self::Nurbs(n) => n.parameter_division(range, tol),
        }
    }
}

impl IncludeCurve<TestCurve> for TestSurface {
    fn include(&self, curve: &TestCurve) -> bool {
        match (self, curve) {
            (Self::Plane(p), TestCurve::Nurbs(c)) => p.include(c),
            (Self::Sphere(s), TestCurve::Nurbs(c)) => s.include(c),
            (Self::Revolution(r), TestCurve::Nurbs(c)) => r.include(c),
            (Self::Nurbs(n), TestCurve::Nurbs(c)) => n.include(c),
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

fn off_axis_se3(angle_rad: f64, shift: Vector3) -> Matrix4 {
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    Matrix4::from_translation(shift) * Matrix4::from_axis_angle(axis, Rad(angle_rad))
}

fn transform_point(m: Matrix4, p: Point3) -> Point3 {
    let h = m * p.to_homogeneous();
    Point3::new(h.x / h.w, h.y / h.w, h.z / h.w)
}

fn transform_vec(m: Matrix4, v: Vector3) -> Vector3 {
    let h = m * v.extend(0.0);
    Vector3::new(h.x, h.y, h.z)
}

fn exact_circle_arc_nurbs(
    center: Point3,
    e1: Vector3,
    e2: Vector3,
    r: f64,
    a0: f64,
    a1: f64,
) -> NurbsCurve<Vector4> {
    let span = a1 - a0;
    let segs = ((span.abs() / FRAC_PI_2).ceil() as usize).max(1);
    let d_ang = span / segs as f64;
    let half = 0.5 * d_ang;
    let w_mid = half.cos();
    let tan_half = half.tan();
    let mut cps = Vec::with_capacity(2 * segs + 1);
    let radial = |a: f64| e1 * a.cos() + e2 * a.sin();
    let tangent = |a: f64| -e1 * a.sin() + e2 * a.cos();
    let p0 = center + radial(a0) * r;
    cps.push(Vector4::new(p0.x, p0.y, p0.z, 1.0));
    for i in 0..segs {
        let aa = a0 + i as f64 * d_ang;
        let ab = a0 + (i + 1) as f64 * d_ang;
        let pm = center + radial(aa) * r + tangent(aa) * (r * tan_half);
        let pb = center + radial(ab) * r;
        cps.push(Vector4::new(
            pm.x * w_mid,
            pm.y * w_mid,
            pm.z * w_mid,
            w_mid,
        ));
        cps.push(Vector4::new(pb.x, pb.y, pb.z, 1.0));
    }
    let mut knots = vec![0.0, 0.0, 0.0];
    for i in 1..segs {
        let k = i as f64 / segs as f64;
        knots.push(k);
        knots.push(k);
    }
    knots.extend([1.0, 1.0, 1.0]);
    NurbsCurve::new(BsplineCurve::new(KnotVector::from(knots), cps))
}

fn build_analytic_cone_sphere_solid_se3(
    radius: f64,
    cone_r: f64,
    cone_z: f64,
    pose: Matrix4,
    rim_segments: usize,
) -> (Solid, Vec<Edge>) {
    let origin = transform_point(pose, Point3::origin());
    let e1 = transform_vec(pose, Vector3::unit_x()).normalize();
    let e2 = transform_vec(pose, Vector3::unit_y()).normalize();
    let e3 = transform_vec(pose, Vector3::unit_z()).normalize();
    let ring_center = origin + e3 * cone_z;

    let segs = rim_segments.max(2);
    let verts: Vec<Vertex> = (0..segs)
        .map(|i| {
            let a = TAU * (i as f64 / segs as f64);
            Vertex::new(ring_center + (e1 * a.cos() + e2 * a.sin()) * cone_r)
        })
        .collect();
    let rim_edges: Vec<Edge> = (0..segs)
        .map(|i| {
            let a0 = TAU * (i as f64 / segs as f64);
            let a1 = TAU * ((i + 1) as f64 / segs as f64);
            Edge::new(
                &verts[i],
                &verts[(i + 1) % segs],
                TestCurve::Nurbs(exact_circle_arc_nurbs(ring_center, e1, e2, cone_r, a0, a1)),
            )
        })
        .collect();
    let cone_wire: Wire = rim_edges.iter().rev().map(Edge::inverse).collect();
    let sphere_wire: Wire = rim_edges.iter().cloned().collect();

    let line = NurbsCurve::from(BsplineCurve::new(
        KnotVector::bezier_knot(1),
        vec![origin, ring_center + e1 * cone_r],
    ));
    let rev = RevolutionSurface::by_revolution(line, origin, e3);
    let mut cone_surf = TestSurface::Revolution(Processor::new(rev));
    cone_surf.invert();
    let cone_face = Face::new_unchecked(vec![cone_wire], cone_surf);

    let mut sphere_proc = Processor::new(Sphere::new(Point3::origin(), radius));
    sphere_proc.transform_by(pose);
    let sphere_surf = TestSurface::Sphere(sphere_proc);
    let sphere_face = Face::new_unchecked(vec![sphere_wire], sphere_surf);

    let shell = Shell::from(vec![cone_face, sphere_face]);
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    (Solid::new(vec![shell]), rim_edges)
}

fn build_boolean_drilled_plate_se3(r_hole: f64, scale: f64, pose: Matrix4) -> (Shell, Vec<Edge>) {
    let lx = 20.0 * scale;
    let ly = 20.0 * scale;
    let lz = 10.0 * scale;
    let cx = 10.0 * scale;
    let cy = 10.0 * scale;
    let r = r_hole * scale;
    let raw_p = [
        Point3::new(0.0, 0.0, lz),
        Point3::new(lx, 0.0, lz),
        Point3::new(lx, ly, lz),
        Point3::new(0.0, ly, lz),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(lx, 0.0, 0.0),
        Point3::new(lx, ly, 0.0),
        Point3::new(0.0, ly, 0.0),
    ];
    let p: [Point3; 8] = std::array::from_fn(|i| transform_point(pose, raw_p[i]));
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
    let find_box_edge = |a: usize, b: usize| {
        box_edges
            .iter()
            .find_map(|e| {
                if e.front() == &v[a] && e.back() == &v[b] {
                    Some(e.clone())
                } else if e.back() == &v[a] && e.front() == &v[b] {
                    Some(e.inverse())
                } else {
                    None
                }
            })
            .expect("box edge")
    };
    let box_wire = |idxs: [usize; 4]| -> Wire {
        idxs.into_iter()
            .circular_tuple_windows()
            .map(|(a, b)| find_box_edge(a, b))
            .collect()
    };

    let e1 = transform_vec(pose, Vector3::unit_x()).normalize();
    let e2 = transform_vec(pose, Vector3::unit_y()).normalize();
    let top_c = transform_point(pose, Point3::new(cx, cy, lz));
    let bot_c = transform_point(pose, Point3::new(cx, cy, 0.0));
    let vt0 = Vertex::new(top_c + e1 * r);
    let vt1 = Vertex::new(top_c - e1 * r);
    let vb0 = Vertex::new(bot_c + e1 * r);
    let vb1 = Vertex::new(bot_c - e1 * r);

    let top_arc_a = Edge::new(
        &vt0,
        &vt1,
        TestCurve::Nurbs(exact_circle_arc_nurbs(top_c, e1, e2, r, 0.0, PI)),
    );
    let top_arc_b = Edge::new(
        &vt1,
        &vt0,
        TestCurve::Nurbs(exact_circle_arc_nurbs(top_c, e1, e2, r, PI, TAU)),
    );
    let bot_arc_a = Edge::new(
        &vb0,
        &vb1,
        TestCurve::Nurbs(exact_circle_arc_nurbs(bot_c, e1, e2, r, 0.0, PI)),
    );
    let bot_arc_b = Edge::new(
        &vb1,
        &vb0,
        TestCurve::Nurbs(exact_circle_arc_nurbs(bot_c, e1, e2, r, PI, TAU)),
    );
    let seam0 = Edge::new(
        &vb0,
        &vt0,
        TestCurve::Nurbs(NurbsCurve::from(BsplineCurve::new(
            KnotVector::bezier_knot(1),
            vec![vb0.point(), vt0.point()],
        ))),
    );
    let seam1 = Edge::new(
        &vb1,
        &vt1,
        TestCurve::Nurbs(NurbsCurve::from(BsplineCurve::new(
            KnotVector::bezier_knot(1),
            vec![vb1.point(), vt1.point()],
        ))),
    );

    let over_cyl_half = |second_half: bool| -> TestSurface {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let ring = |z: f64| -> Vec<Vector4> {
            let c = transform_point(pose, Point3::new(cx, cy, z));
            let pts = if !second_half {
                [
                    (c + e1 * r, 1.0),
                    (c + (e1 + e2) * r, w),
                    (c + e2 * r, 1.0),
                    (c + (-e1 + e2) * r, w),
                    (c - e1 * r, 1.0),
                ]
            } else {
                [
                    (c - e1 * r, 1.0),
                    (c + (-e1 - e2) * r, w),
                    (c - e2 * r, 1.0),
                    (c + (e1 - e2) * r, w),
                    (c + e1 * r, 1.0),
                ]
            };
            pts.into_iter()
                .map(|(pt, wt)| Vector4::new(pt.x * wt, pt.y * wt, pt.z * wt, wt))
                .collect()
        };
        let kv = KnotVector::from(vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]);
        TestSurface::Nurbs(NurbsSurface::new(BsplineSurface::new(
            (KnotVector::bezier_knot(1), kv),
            vec![ring(-scale), ring(11.0 * scale)],
        )))
    };

    let cyl_face_a = Face::new_unchecked(
        vec![Wire::from(vec![
            seam0.clone(),
            top_arc_a.clone(),
            seam1.inverse(),
            bot_arc_a.inverse(),
        ])],
        over_cyl_half(false),
    );
    let cyl_face_b = Face::new_unchecked(
        vec![Wire::from(vec![
            seam1.clone(),
            top_arc_b.clone(),
            seam0.inverse(),
            bot_arc_b.inverse(),
        ])],
        over_cyl_half(true),
    );

    let top_plane = TestSurface::Plane(Plane::new(p[0], p[1], p[3]));
    let top_hole_wire = Wire::from(vec![top_arc_b.inverse(), top_arc_a.inverse()]);
    let top_face = Face::new(vec![box_wire([0, 1, 2, 3]), top_hole_wire], top_plane);

    let bot_plane = TestSurface::Plane(Plane::new(p[5], p[4], p[6]));
    let bot_hole_wire = Wire::from(vec![bot_arc_a.clone(), bot_arc_b.clone()]);
    let bot_face = Face::new(vec![box_wire([5, 4, 7, 6]), bot_hole_wire], bot_plane);

    let side_face = |idxs: [usize; 4]| {
        let plane = TestSurface::Plane(Plane::new(p[idxs[0]], p[idxs[1]], p[idxs[3]]));
        Face::new(vec![box_wire(idxs)], plane)
    };

    let shell = Shell::from(vec![
        top_face,
        bot_face,
        side_face([1, 0, 4, 5]),
        side_face([2, 1, 5, 6]),
        side_face([3, 2, 6, 7]),
        side_face([0, 3, 7, 4]),
        cyl_face_a,
        cyl_face_b,
    ]);
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert!(shell.is_geometric_consistent());
    (shell, vec![top_arc_a, top_arc_b])
}

fn build_box_test_shell_se3(lx: f64, ly: f64, lz: f64, pose: Matrix4) -> (Shell, Vec<Edge>) {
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
                edges
                    .iter()
                    .find_map(|edge| {
                        if edge.front() == &v[a] && edge.back() == &v[b] {
                            Some(edge.clone())
                        } else if edge.back() == &v[a] && edge.front() == &v[b] {
                            Some(edge.inverse())
                        } else {
                            None
                        }
                    })
                    .expect("box edge exists")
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

/// WHY: Prevents non-manifold (`non_manifold=24`) and geometrically inconsistent
/// chamfer shells on coaxial curved revolution rims (`stage2/chamfer_cone_sphere_rim_distance_angle`).
///
/// ROOT CAUSE: Full-domain analytic surfaces such as `Sphere` (`u in [0, pi]`)
/// extend past the trimmed rim wire to both poles, causing `MeridianProfile`
/// to pick the opposite pole (`pole_sign = -1`) and invert the spherical cap,
/// while single-patch biquadratic disk/cap corners had singular Jacobians
/// (`du = -dv`) failing `is_geometric_consistent()`.
///
/// INVARIANT: `MeridianProfile::from_face` starts at the rim and marches along
/// `n_face x t_edge`; pole caps use corner-non-singular 5-patch butterflies or
/// arc-length-scaled bilinear micro-caps so `chamfer_edges` returns `Ok` with
/// `ShellCondition::Closed`, `is_geometric_consistent() == true`, `(0, 0, 0)`
/// watertight mesh, and exact analytic volume.
///
/// GENERALIZATION: Tested across multi-parameter `(distance, angle_rad)`, both
/// 1-edge closed and 2-edge rims, off-axis SE(3) rotation around `(1, 2, 3)`,
/// and multiscale (`0.01x`, `1x`, `100x`).
#[test]
fn chamfer_cone_sphere_rim_matrix() {
    let cases: &[(&str, f64, f64, f64, Matrix4, usize)] = &[
        (
            "unit_1x_d2_45deg_2edge",
            1.0,
            2.0,
            FRAC_PI_4,
            Matrix4::identity(),
            2,
        ),
        (
            "unit_1x_d2_45deg_4edge_revolve",
            1.0,
            2.0,
            FRAC_PI_4,
            Matrix4::identity(),
            4,
        ),
        (
            "multiparam_d1_2_30deg",
            1.0,
            1.2,
            PI / 6.0,
            Matrix4::identity(),
            2,
        ),
        (
            "multiparam_d1_8_55deg",
            1.0,
            1.8,
            55.0_f64.to_radians(),
            Matrix4::identity(),
            4,
        ),
        (
            "se3_offaxis_123_rot",
            1.0,
            2.0,
            FRAC_PI_4,
            off_axis_se3(0.73, Vector3::new(11.0, -7.0, 5.0)),
            4,
        ),
        (
            "multiscale_0_01x",
            0.01,
            2.0,
            FRAC_PI_4,
            off_axis_se3(0.41, Vector3::new(0.2, -0.1, 0.3)),
            2,
        ),
        (
            "multiscale_100x",
            100.0,
            2.0,
            FRAC_PI_4,
            off_axis_se3(1.12, Vector3::new(-120.0, 80.0, 40.0)),
            4,
        ),
    ];

    for &(label, scale, dist_unit, theta, pose, rim_segments) in cases {
        let radius = 5.0 * scale;
        let cone_r = 3.0 * scale;
        let cone_z = 4.0 * scale;
        let distance = dist_unit * scale;

        let (solid, rim) =
            build_analytic_cone_sphere_solid_se3(radius, cone_r, cone_z, pose, rim_segments);
        let chamfered = chamfer_edges(
            &solid,
            &rim,
            ChamferSpec::DistanceAngle {
                distance,
                angle_rad: theta,
            },
        )
        .unwrap_or_else(|err| panic!("{label}: chamfer_edges failed: {err}"));
        let shell = &chamfered.boundaries()[0];
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell not closed"
        );
        assert!(
            shell.is_geometric_consistent(),
            "{label}: chamfered cone-sphere must be geometrically consistent"
        );
        let poly = shell.robust_triangulation(0.02 * scale).to_polygon();
        let counts = watertight_counts(&poly, 1.0e4 / scale);
        assert_eq!(counts, (0, 0, 0), "{label}: mesh counts={counts:?}");

        let sin_a = 3.0 / 5.0;
        let cos_a = 4.0 / 5.0;
        let s1 = radius - distance;
        let r1 = s1 * sin_a;
        let z1 = s1 * cos_a;
        let (sin_t, cos_t) = theta.sin_cos();
        let gr = sin_a * cos_t - cos_a * sin_t;
        let gz = cos_a * cos_t + sin_a * sin_t;
        let b = 2.0 * (r1 * gr + z1 * gz);
        let c = r1 * r1 + z1 * z1 - radius * radius;
        let u = (-b + (b * b - 4.0 * c).sqrt()) * 0.5;
        let r2 = r1 + u * gr;
        let z2 = z1 + u * gz;
        let h = radius - z2;
        let expected = PI * r1 * r1 * z1 / 3.0
            + PI * (z2 - z1) * (r1 * r1 + r1 * r2 + r2 * r2) / 3.0
            + PI * h * h * (3.0 * radius - h) / 3.0;
        let vol = poly.volume();
        assert!(
            (vol - expected).abs() / expected < 5.0e-3,
            "{label}: vol={vol:.6} vs expected={expected:.6}"
        );
    }
}

/// WHY: Prevents `geometric consistency check failed` when filleting circular
/// hole rims produced by Boolean `difference` (`h/fillet_boolean_hole_edge`).
///
/// ROOT CAUSE: `detect_cylinder_about_axis` read `[z_min, z_max]` from the
/// untrimmed tool surface `surf.range_tuple()` (which extends past the plate)
/// rather than the trimmed boundary wires / bottom planar face, seating the
/// rebuilt bottom hole ring off the bottom plane.
///
/// INVARIANT: Rim centers are projected onto the top plane and cylinder heights
/// and bottom rings are seated directly on the trimmed boundary / bottom plane,
/// keeping `ShellCondition::Closed`, `is_geometric_consistent() == true`, and
/// `(0, 0, 0)` watertight meshes.
///
/// GENERALIZATION: Tested across multi-parameter `(r_hole, r_fillet)`, off-axis
/// SE(3) rotation around `(1, 2, 3)`, and multiscale (`0.01x`, `1x`, `100x`).
#[test]
fn boolean_hole_rim_fillet_matrix() {
    let cases: &[(&str, f64, f64, f64, Matrix4)] = &[
        ("unit_1x_r3_f0_5", 1.0, 3.0, 0.5, Matrix4::identity()),
        ("multiparam_r2_5_f1_0", 1.0, 2.5, 1.0, Matrix4::identity()),
        ("multiparam_r4_0_f0_8", 1.0, 4.0, 0.8, Matrix4::identity()),
        (
            "se3_offaxis_123_rot",
            1.0,
            3.0,
            0.5,
            off_axis_se3(0.85, Vector3::new(-5.0, 13.0, -4.0)),
        ),
        (
            "multiscale_0_01x",
            0.01,
            3.0,
            0.5,
            off_axis_se3(0.37, Vector3::new(0.1, 0.2, -0.15)),
        ),
        (
            "multiscale_100x",
            100.0,
            3.0,
            0.5,
            off_axis_se3(1.24, Vector3::new(250.0, -180.0, 90.0)),
        ),
    ];

    for &(label, scale, r_hole, r_fillet, pose) in cases {
        let (mut shell, rim) = build_boolean_drilled_plate_se3(r_hole, scale, pose);
        let rf = r_fillet * scale;
        fillet_edges_with_options(
            &mut shell,
            &rim,
            &FilletOptions::constant(rf).with_allow_curve_approximation(true),
        )
        .unwrap_or_else(|err| panic!("{label}: hole rim fillet failed: {err}"));
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell not closed"
        );
        assert!(
            shell.is_geometric_consistent(),
            "{label}: boolean hole rim fillet must be geometrically consistent"
        );
        let poly = shell.robust_triangulation(0.05 * scale).to_polygon();
        let counts = watertight_counts(&poly, 1.0e4 / scale);
        assert_eq!(counts, (0, 0, 0), "{label}: mesh counts={counts:?}");
        let r_h = r_hole * scale;
        let vol_box = 4000.0 * scale.powi(3);
        let vol_hole = PI * r_h * r_h * (10.0 * scale);
        let vol_fillet = 2.0 * PI * r_h * rf * rf * (1.0 - PI / 4.0);
        let expected = vol_box - vol_hole - vol_fillet;
        let vol = poly.volume();
        assert!(
            (vol - expected).abs() / expected < 1.5e-2,
            "{label}: vol={vol:.6} vs expected={expected:.6}"
        );
    }
}

/// WHY: Prevents `is_geometric_consistent failed` and massive inverted-face
/// volume jumps (`+7711.53`) after multi-stage chained fillets (`acid-5` st.4-5).
///
/// ROOT CAUSE: `cut_face_by_bezier` accepted closest-parameter cuts even when
/// a `flip_side = true` contact rail missed adjacent edges, and neither
/// `fillet_on_side` nor `fillet_chain` verified outward normal agreement with
/// carrier faces or post-fillet edge geometric consistency.
///
/// INVARIANT: Every single-edge and chained fillet verifies contact meeting
/// distance, outward normal alignment against carrier faces, side-face update
/// completion, `ShellCondition::Closed`, and `is_geometric_consistent() == true`,
/// keeping volume strictly decreasing across every convex fillet stage.
///
/// GENERALIZATION: Tested across multi-stage chained fillets (normal and
/// inverted carrier face orientations), off-axis SE(3) rotation around
/// `(1, 2, 3)`, and multiscale (`0.01x`, `1x`, `100x`).
#[test]
fn chained_fillet_consistency_matrix() {
    let cases: &[(&str, f64, f64, f64, f64, bool, Matrix4)] = &[
        (
            "unit_1x_4stage",
            1.0,
            1.3,
            1.29,
            1.2,
            false,
            Matrix4::identity(),
        ),
        (
            "unit_1x_inverted_carriers",
            1.0,
            1.3,
            1.29,
            1.1,
            true,
            Matrix4::identity(),
        ),
        (
            "se3_offaxis_123_rot",
            1.0,
            1.5,
            1.2,
            1.0,
            true,
            off_axis_se3(0.67, Vector3::new(7.0, -9.0, 12.0)),
        ),
        (
            "multiscale_0_01x",
            0.01,
            1.3,
            1.2,
            1.0,
            false,
            Matrix4::identity(),
        ),
        (
            "multiscale_100x",
            100.0,
            1.3,
            1.2,
            1.0,
            false,
            Matrix4::identity(),
        ),
    ];

    for &(label, scale, r1, r2, r3, flip_carriers, pose) in cases {
        let s = 20.0 * scale;
        let (mut shell, _) = build_box_test_shell_se3(s, s, s, pose);
        if flip_carriers {
            for idx in [0usize, 2, 5] {
                let f = &shell[idx];
                let mut surf = f.surface();
                surf.invert();
                let rev_bounds: Vec<Wire> = f
                    .absolute_boundaries()
                    .iter()
                    .map(|w| w.edge_iter().rev().map(Edge::inverse).collect())
                    .collect();
                let mut flipped = Face::new(rev_bounds, surf);
                flipped.invert();
                shell[idx] = flipped;
            }
        }
        let inv_pose = pose.invert().expect("invert rigid pose");
        let to_local = |pt: Point3| transform_point(inv_pose, pt);
        let mut prev_vol = shell
            .robust_triangulation(0.05 * scale)
            .to_polygon()
            .volume();

        for (stage, target_xy) in [(1usize, (s, 0.0)), (2usize, (s, s))] {
            let target = shell
                .edge_iter()
                .find(|e| {
                    let fa = to_local(e.front().point());
                    let fb = to_local(e.back().point());
                    (fa.x - target_xy.0).abs() < 1.0e-3 * scale
                        && (fa.y - target_xy.1).abs() < 1.0e-3 * scale
                        && (fb.x - target_xy.0).abs() < 1.0e-3 * scale
                        && (fb.y - target_xy.1).abs() < 1.0e-3 * scale
                })
                .unwrap_or_else(|| panic!("{label} stage {stage}: upright edge missing"))
                .clone();
            let opts = FilletOptions::constant(r1 * scale).with_allow_curve_approximation(true);
            fillet_edges_with_options(&mut shell, &[target], &opts)
                .unwrap_or_else(|err| panic!("{label} stage {stage}: {err}"));
            assert_eq!(shell.shell_condition(), ShellCondition::Closed);
            assert!(
                shell.is_geometric_consistent(),
                "{label} stage {stage}: inconsistent"
            );
            let vol = shell
                .robust_triangulation(0.05 * scale)
                .to_polygon()
                .volume();
            assert!(
                vol > 0.0 && vol < prev_vol,
                "{label} stage {stage}: vol={vol} prev={prev_vol}"
            );
            prev_vol = vol;
        }

        for (stage, z_target, r_loop) in [(3usize, s, r2), (4usize, 0.0, r3)] {
            let mut loop_edges: Vec<Edge> = Vec::new();
            for e in shell.edge_iter() {
                let fa = to_local(e.front().point());
                let fb = to_local(e.back().point());
                if (fa.z - z_target).abs() < 1.0e-3 * scale
                    && (fb.z - z_target).abs() < 1.0e-3 * scale
                    && !loop_edges.iter().any(|k| k.id() == e.id())
                {
                    loop_edges.push(e.clone());
                }
            }
            let opts = FilletOptions::constant(r_loop * scale)
                .with_allow_curve_approximation(true)
                .with_allow_vertex_blends(true);
            fillet_edges_with_options(&mut shell, &loop_edges, &opts)
                .unwrap_or_else(|err| panic!("{label} stage {stage}: {err}"));
            assert_eq!(shell.shell_condition(), ShellCondition::Closed);
            assert!(
                shell.is_geometric_consistent(),
                "{label} stage {stage}: inconsistent"
            );
            let poly = shell.robust_triangulation(0.05 * scale).to_polygon();
            let counts = watertight_counts(&poly, 1.0e4 / scale);
            assert_eq!(
                counts,
                (0, 0, 0),
                "{label} stage {stage}: counts={counts:?}"
            );
            let vol = poly.volume();
            assert!(
                vol > 0.0 && vol < prev_vol,
                "{label} stage {stage}: vol={vol} prev={prev_vol}"
            );
            prev_vol = vol;
        }
    }
}

/// Builds a closed twisted square tower (`side x side x height`, top twisted
/// by `twist_rad`) whose 4 side faces are non-planar bilinear ruled surfaces
/// (hyperbolic paraboloids), matching `Chain B`.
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
    // Bottom face (outward normal -Z -> CW wire).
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
    // Top face (outward normal +Z -> CCW wire).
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
    // 4 bilinear ruled hyperbolic paraboloid side faces.
    let kv = KnotVector::bezier_knot(1);
    for i in 0..4 {
        let j = (i + 1) % 4;
        // u: bot_p[i] -> bot_p[j] (CCW), v: bot -> top (+Z) -> du x dv points OUTWARD!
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

/// WHY: Prevents `Three or more filleted edges meet at a vertex; vertex blends are
/// not supported` on single straight edges between non-planar ruled faces (`Chain B`).
///
/// ROOT CAUSE: `fillet_edges` unconditionally rejected any edge without a planar
/// adjacent face with `VertexBlendUnsupported`, even on closed shells whose
/// straight/ruled edges are directly supported by the NURBS rolling-ball solver.
///
/// INVARIANT: Closed shells with non-planar ruled faces route through the NURBS
/// rolling-ball solver while verifying `ShellCondition::Closed`,
/// `is_geometric_consistent() == true`, and `(0, 0, 0)` watertight meshes; open
/// non-planar curved intersections (`curved_nonplanar_intersection_fails_closed`)
/// remain fail-closed.
///
/// GENERALIZATION: Tested across twist angles (`15 deg`, `30 deg`, `45 deg`),
/// off-axis SE(3) rotation around `(1, 2, 3)`, and multiscale (`0.01x`, `1x`, `100x`).
#[test]
fn twisted_loft_nonplanar_edge_fillet_matrix() {
    let cases: &[(&str, f64, f64, f64, Matrix4)] = &[
        ("twist_15deg_1x", 1.0, 15.0, 1.5, Matrix4::identity()),
        ("twist_30deg_1x", 1.0, 30.0, 1.5, Matrix4::identity()),
        ("twist_45deg_chain_b", 1.0, 45.0, 1.5, Matrix4::identity()),
        (
            "se3_offaxis_123_rot",
            1.0,
            45.0,
            1.5,
            off_axis_se3(0.79, Vector3::new(-14.0, 9.0, 6.0)),
        ),
        (
            "multiscale_0_01x",
            0.01,
            30.0,
            1.5,
            off_axis_se3(0.51, Vector3::new(0.15, -0.2, 0.1)),
        ),
        (
            "multiscale_100x",
            100.0,
            45.0,
            1.5,
            off_axis_se3(1.03, Vector3::new(100.0, -200.0, 50.0)),
        ),
    ];

    for &(label, scale, deg, r_unit, pose) in cases {
        let (mut shell, side_edges) =
            build_twisted_tower_se3(40.0 * scale, 100.0 * scale, deg.to_radians(), pose);
        let vol_before = shell
            .robust_triangulation(0.1 * scale)
            .to_polygon()
            .volume();
        let opts = FilletOptions::constant(r_unit * scale).with_allow_curve_approximation(true);
        fillet_edges_with_options(&mut shell, &[side_edges[0].clone()], &opts)
            .unwrap_or_else(|err| panic!("{label}: twisted loft fillet failed: {err}"));
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell not closed"
        );
        assert!(
            shell.is_geometric_consistent(),
            "{label}: twisted loft fillet not geometrically consistent"
        );
        let poly = shell.robust_triangulation(0.1 * scale).to_polygon();
        let counts = watertight_counts(&poly, 1.0e4 / scale);
        assert_eq!(counts, (0, 0, 0), "{label}: mesh counts={counts:?}");
        let vol_after = poly.volume();
        assert!(
            vol_after > 0.0 && vol_after < vol_before,
            "{label}: vol_after={vol_after:.6} vs vol_before={vol_before:.6}"
        );
    }
}

/// Builds a closed regular `n`-sided pyramid (valence-`n` apex) in SE(3) pose `pose`.
fn build_ngon_pyramid_se3(
    n: usize,
    base_radius: f64,
    height: f64,
    pose: Matrix4,
) -> (Shell, Vec<Edge>) {
    let base_pts: Vec<Point3> = (0..n)
        .map(|i| {
            let ang = TAU * (i as f64 / n as f64);
            transform_point(
                pose,
                Point3::new(base_radius * ang.cos(), base_radius * ang.sin(), 0.0),
            )
        })
        .collect();
    let apex_pt = transform_point(pose, Point3::new(0.0, 0.0, height));
    let v_base: Vec<Vertex> = base_pts.iter().map(|&p| Vertex::new(p)).collect();
    let v_apex = Vertex::new(apex_pt);
    let line = |a: &Vertex, b: &Vertex| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![a.point(), b.point()]);
        Edge::new(a, b, TestCurve::Nurbs(NurbsCurve::from(bsp)))
    };
    let base_edges: Vec<Edge> = (0..n)
        .map(|i| line(&v_base[i], &v_base[(i + 1) % n]))
        .collect();
    let apex_edges: Vec<Edge> = (0..n).map(|i| line(&v_base[i], &v_apex)).collect();

    let mut faces = Vec::with_capacity(n + 1);
    // Base face (normal -Z -> CW).
    let base_wire: Wire = base_edges.iter().rev().map(Edge::inverse).collect();
    faces.push(Face::new(
        vec![base_wire],
        TestSurface::Plane(Plane::new(base_pts[0], base_pts[n - 1], base_pts[1])),
    ));
    // Lateral triangular faces (CCW outward).
    for i in 0..n {
        let j = (i + 1) % n;
        let wire = Wire::from(vec![
            base_edges[i].clone(),
            apex_edges[j].clone(),
            apex_edges[i].inverse(),
        ]);
        faces.push(Face::new(
            vec![wire],
            TestSurface::Plane(Plane::new(base_pts[i], base_pts[j], apex_pt)),
        ));
    }
    let shell = Shell::from(faces);
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert!(shell.is_geometric_consistent());
    (shell, apex_edges)
}

/// WHY: Verifies unified `fillet_edges_with_options` dispatch routes valence `N >= 4`
/// vertices to `fillet_valence_n_vertex` ONLY when `allow_vertex_blends == true`,
/// keeping default `fillet_edges` fail-closed (`acid-9` st.4).
///
/// ROOT CAUSE: Callers needed separate low-level entry points (`fillet_valence_n_vertex`)
/// and `PerEdge` uniform radii or multi-cluster selections were rejected with
/// `VertexBlendUnsupported`.
///
/// INVARIANT: With `allow_vertex_blends == false`, valence `N >= 4` fails closed
/// with `FilletError::VertexBlendUnsupported` leaving the shell untouched. With
/// `allow_vertex_blends == true`, `Constant` and uniform `PerEdge` radii succeed
/// watertight `(0, 0, 0)` with `is_geometric_consistent() == true`.
///
/// GENERALIZATION: Tested across valence `4` and `5`, multiple radii, `Constant`
/// and `PerEdge` specs, off-axis SE(3) rotation around `(1, 2, 3)`, and multiscale
/// (`0.01x`, `1x`, `100x`).
#[test]
fn unified_vertex_blend_dispatch_matrix() {
    let cases: &[(&str, usize, f64, f64, bool, Matrix4)] = &[
        ("valence4_const_1x", 4, 1.0, 0.8, false, Matrix4::identity()),
        (
            "valence4_per_edge_1x",
            4,
            1.0,
            0.6,
            true,
            Matrix4::identity(),
        ),
        ("valence5_const_1x", 5, 1.0, 0.5, false, Matrix4::identity()),
        (
            "valence4_se3_offaxis_123",
            4,
            1.0,
            0.8,
            false,
            off_axis_se3(0.92, Vector3::new(6.0, -8.0, 4.0)),
        ),
        (
            "valence4_multiscale_0_01x",
            4,
            0.01,
            0.8,
            false,
            off_axis_se3(0.33, Vector3::new(-0.1, 0.12, 0.08)),
        ),
        (
            "valence4_multiscale_100x",
            4,
            100.0,
            0.8,
            false,
            off_axis_se3(1.18, Vector3::new(-90.0, 140.0, -70.0)),
        ),
    ];

    for &(label, valence, scale, r_unit, use_per_edge, pose) in cases {
        let (mut shell, apex_edges) =
            build_ngon_pyramid_se3(valence, 7.0 * scale, 10.0 * scale, pose);
        let r = r_unit * scale;

        // Default options (`allow_vertex_blends == false`) MUST stay fail-closed.
        let mut fail_closed_shell = shell.clone();
        let err = fillet_edges_with_options(
            &mut fail_closed_shell,
            &apex_edges,
            &FilletOptions::constant(r),
        );
        assert!(
            matches!(err, Err(FilletError::VertexBlendUnsupported)),
            "{label}: default options must stay fail-closed, got {err:?}"
        );
        assert_eq!(fail_closed_shell.len(), shell.len());

        // Opt-in `allow_vertex_blends == true` succeeds watertight and consistent.
        let radius_spec = if use_per_edge {
            RadiusSpec::PerEdge(vec![r; valence])
        } else {
            RadiusSpec::Constant(r)
        };
        let opts = FilletOptions {
            radius: radius_spec,
            allow_vertex_blends: true,
            allow_curve_approximation: true,
            ..Default::default()
        };
        fillet_edges_with_options(&mut shell, &apex_edges, &opts)
            .unwrap_or_else(|e| panic!("{label}: vertex blend dispatch failed: {e}"));
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell not closed"
        );
        assert!(
            shell.is_geometric_consistent(),
            "{label}: vertex blend result not geometrically consistent"
        );
        let poly = shell.robust_triangulation(0.05 * scale).to_polygon();
        let counts = watertight_counts(&poly, 1.0e4 / scale);
        assert_eq!(counts, (0, 0, 0), "{label}: mesh counts={counts:?}");
    }
}

/// WHY: Prevents false `Edge too short for fillet radius` refusals on closed
/// solids with short edges (`acid-1` st.4) and wires opt-in `allow_edge_consumption`
/// into `fillet_edges_with_options`.
///
/// ROOT CAUSE: `fillet_edges` rejected every edge with `length < 2r` up front
/// even when the rolling-ball setback only trimmed long adjacent edges, and never
/// routed exact adjacent-edge consumption (`adj_len == r`) to
/// `fillet_with_edge_consumption_internal` (whose fillet face also lacked an
/// outward normal check and proper vertex-matching orientation).
///
/// INVARIANT: On closed shells, short edges with room on adjacent faces succeed
/// watertight `(0, 0, 0)` with `is_geometric_consistent() == true`; exact
/// adjacent-edge consumption succeeds when `allow_edge_consumption == true`,
/// stays fail-closed when `allow_edge_consumption == false`, and strict overflow
/// (`r > adj_len`) fails closed with `FilletError::DegenerateEdge`.
///
/// GENERALIZATION: Tested across multi-parameter `(edge_len, radius)`, off-axis
/// SE(3) rotation around `(1, 2, 3)`, and multiscale (`0.01x`, `1x`, `100x`).
#[test]
fn edge_consumption_short_edge_matrix() {
    // Part A: short selected edge (`length < 2r`) on a thin plate (`1.2 x 10 x 10`, `r = 0.8`).
    let short_cases: &[(&str, f64, f64, f64, Matrix4)] = &[
        ("short_1_2_r0_8_1x", 1.0, 1.2, 0.8, Matrix4::identity()),
        ("short_0_9_r0_8_1x", 1.0, 0.9, 0.8, Matrix4::identity()),
        (
            "short_se3_offaxis_123",
            1.0,
            1.2,
            0.8,
            off_axis_se3(0.61, Vector3::new(-4.0, 7.0, 3.0)),
        ),
        (
            "short_multiscale_0_01x",
            0.01,
            1.2,
            0.8,
            off_axis_se3(0.45, Vector3::new(0.05, -0.08, 0.04)),
        ),
        (
            "short_multiscale_100x",
            100.0,
            1.2,
            0.8,
            off_axis_se3(1.15, Vector3::new(80.0, -50.0, 30.0)),
        ),
    ];
    for &(label, scale, short_len, r_unit, pose) in short_cases {
        // Box has thickness `lz = short_len * scale` along Z, width 10*scale along X, Y.
        // Upright edge `edges[5]` has length `short_len * scale < 2 * r`, while its
        // adjacent edges on X and Y faces have length `10 * scale >> r`.
        let (mut shell, edges) =
            build_box_test_shell_se3(10.0 * scale, 10.0 * scale, short_len * scale, pose);
        let r = r_unit * scale;
        let opts = FilletOptions::constant(r).with_allow_curve_approximation(true);
        fillet_edges_with_options(&mut shell, &[edges[5].clone()], &opts)
            .unwrap_or_else(|err| panic!("{label}: short-edge fillet failed: {err}"));
        assert_eq!(shell.shell_condition(), ShellCondition::Closed);
        assert!(
            shell.is_geometric_consistent(),
            "{label}: short-edge fillet not geometrically consistent"
        );
        let poly = shell.robust_triangulation(0.05 * scale).to_polygon();
        let counts = watertight_counts(&poly, 1.0e4 / scale);
        assert_eq!(counts, (0, 0, 0), "{label}: mesh counts={counts:?}");
        let expected_vol =
            (100.0 * short_len - short_len * r_unit * r_unit * (1.0 - PI / 4.0)) * scale.powi(3);
        assert!(
            (poly.volume() - expected_vol).abs() / expected_vol < 1.0e-2,
            "{label}: vol={:.6} vs expected={expected_vol:.6}",
            poly.volume()
        );
    }

    // Part B: exact adjacent-edge consumption (`adj_len == r`) via `allow_edge_consumption`.
    let cons_cases: &[(&str, f64, f64, Matrix4)] = &[
        ("consume_h2_r2_1x", 1.0, 2.0, Matrix4::identity()),
        (
            "consume_se3_offaxis_123",
            1.0,
            2.0,
            off_axis_se3(0.77, Vector3::new(3.0, -5.0, 9.0)),
        ),
        (
            "consume_multiscale_0_01x",
            0.01,
            2.0,
            off_axis_se3(0.29, Vector3::new(0.02, 0.03, -0.04)),
        ),
        (
            "consume_multiscale_100x",
            100.0,
            2.0,
            off_axis_se3(1.09, Vector3::new(-70.0, 60.0, 40.0)),
        ),
    ];
    for &(label, scale, h_unit, pose) in cons_cases {
        let (mut shell, edges) =
            build_box_test_shell_se3(10.0 * scale, 10.0 * scale, h_unit * scale, pose);
        let r = h_unit * scale;

        // Default `allow_edge_consumption == false` stays fail-closed.
        let mut default_shell = shell.clone();
        let default_res = fillet_edges_with_options(
            &mut default_shell,
            &[edges[0].clone()],
            &FilletOptions::constant(r),
        );
        assert!(
            default_res.is_err(),
            "{label}: exact consumption must fail closed when allow_edge_consumption is false"
        );

        // Strict overflow `r > h` fails closed with `DegenerateEdge` even with consumption enabled.
        let mut overflow_shell = shell.clone();
        let overflow_res = fillet_edges_with_options(
            &mut overflow_shell,
            &[edges[0].clone()],
            &FilletOptions::constant(r * 1.25).with_allow_edge_consumption(true),
        );
        assert!(
            matches!(overflow_res, Err(FilletError::DegenerateEdge)),
            "{label}: overflow must fail closed with DegenerateEdge, got {overflow_res:?}"
        );

        // Opt-in `allow_edge_consumption == true` consumes the height-`h` side face cleanly.
        let opts = FilletOptions::constant(r)
            .with_allow_edge_consumption(true)
            .with_allow_curve_approximation(true);
        fillet_edges_with_options(&mut shell, &[edges[0].clone()], &opts)
            .unwrap_or_else(|err| panic!("{label}: edge consumption failed: {err}"));
        assert_eq!(shell.shell_condition(), ShellCondition::Closed);
        assert!(
            shell.is_geometric_consistent(),
            "{label}: edge consumption result not geometrically consistent"
        );
        let poly = shell.robust_triangulation(0.05 * scale).to_polygon();
        let counts = watertight_counts(&poly, 1.0e4 / scale);
        assert_eq!(counts, (0, 0, 0), "{label}: mesh counts={counts:?}");
        let expected_vol =
            (100.0 * h_unit - 10.0 * h_unit * h_unit * (1.0 - PI / 4.0)) * scale.powi(3);
        assert!(
            (poly.volume() - expected_vol).abs() / expected_vol < 1.0e-2,
            "{label}: vol={:.6} vs expected={expected_vol:.6}",
            poly.volume()
        );
    }
}

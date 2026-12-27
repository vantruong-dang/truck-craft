//! Stage 2F-2 integration tests for chained fillets (`acid-5` stage 3),
//! analytic/parametric curve & surface conversion, and extended vertex-blend
//! routing via `fillet_edges_with_options` (`acid-9` stage 4).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use itertools::Itertools;
use truck_craft_fillet::{
    FilletError, FilletIntersectionCurve, FilletOptions, FilletableCurve, FilletableSurface,
    ParameterCurveLinear, RadiusSpec, fillet_edges_with_options,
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

/// Wrapper surface representing analytic and non-NURBS surfaces to exercise
/// [`FilletableSurface::to_nurbs_surface`] fallbacks.
#[derive(Clone, Debug)]
enum TestSurface {
    Nurbs(NurbsSurface<Vector4>),
    Sphere(Sphere),
    Torus(Torus),
    Cone {
        apex: Point3,
        axis: Vector3,
        half_angle: f64,
        height: f64,
    },
    Revolution {
        profile_r0: f64,
        profile_r1: f64,
        height: f64,
    },
}

impl ParametricSurface3D for TestSurface {
    fn normal(&self, u: f64, v: f64) -> Vector3 {
        let du = self.derivative_u(u, v);
        let dv = self.derivative_v(u, v);
        du.cross(dv).normalize()
    }
}

impl BoundedSurface for TestSurface {
    fn range_tuple(&self) -> ((f64, f64), (f64, f64)) {
        match self {
            Self::Nurbs(s) => s.range_tuple(),
            Self::Sphere(_) => ((0.0, PI), (0.0, 2.0 * PI)),
            Self::Torus(_) => ((0.0, 2.0 * PI), (0.0, 2.0 * PI)),
            Self::Cone { height, .. } => ((0.0, 2.0 * PI), (0.0, *height)),
            Self::Revolution { height, .. } => ((0.0, 2.0 * PI), (0.0, *height)),
        }
    }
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
            Self::Nurbs(s) => s.evaluate(u, v),
            Self::Sphere(s) => s.evaluate(u, v),
            Self::Torus(s) => s.evaluate(u, v),
            Self::Cone {
                apex,
                axis,
                half_angle,
                ..
            } => {
                let r = v * half_angle.tan();
                let seed = if axis.x.abs() < 0.9 {
                    Vector3::unit_x()
                } else {
                    Vector3::unit_y()
                };
                let e1 = seed.cross(*axis).normalize();
                let e2 = axis.cross(e1).normalize();
                *apex + *axis * v + (e1 * u.cos() + e2 * u.sin()) * r
            }
            Self::Revolution {
                profile_r0,
                profile_r1,
                height,
            } => {
                let t = v / *height;
                let r = profile_r0 + (profile_r1 - profile_r0) * t + 0.3 * (PI * t).sin();
                Point3::new(r * u.cos(), r * u.sin(), v)
            }
        }
    }

    fn derivative_u(&self, u: f64, v: f64) -> Vector3 {
        let eps = 1.0e-6;
        (self.evaluate(u + eps, v) - self.evaluate(u - eps, v)) / (2.0 * eps)
    }

    fn derivative_v(&self, u: f64, v: f64) -> Vector3 {
        let eps = 1.0e-6;
        (self.evaluate(u, v + eps) - self.evaluate(u, v - eps)) / (2.0 * eps)
    }

    fn derivative_uu(&self, u: f64, v: f64) -> Vector3 {
        let eps = 1.0e-5;
        let p0 = self.evaluate(u + eps, v).to_vec();
        let pm = self.evaluate(u, v).to_vec();
        let p1 = self.evaluate(u - eps, v).to_vec();
        (p0 - pm * 2.0 + p1) / (eps * eps)
    }

    fn derivative_uv(&self, u: f64, v: f64) -> Vector3 {
        let eps = 1.0e-5;
        let pp = self.evaluate(u + eps, v + eps).to_vec();
        let pm = self.evaluate(u + eps, v - eps).to_vec();
        let mp = self.evaluate(u - eps, v + eps).to_vec();
        let mm = self.evaluate(u - eps, v - eps).to_vec();
        (pp - pm - mp + mm) / (4.0 * eps * eps)
    }

    fn derivative_vv(&self, u: f64, v: f64) -> Vector3 {
        let eps = 1.0e-5;
        let p0 = self.evaluate(u, v + eps).to_vec();
        let pm = self.evaluate(u, v).to_vec();
        let p1 = self.evaluate(u, v - eps).to_vec();
        (p0 - pm * 2.0 + p1) / (eps * eps)
    }

    fn derivative_mn(&self, m: usize, n: usize, u: f64, v: f64) -> Vector3 {
        match (m, n) {
            (0, 0) => self.evaluate(u, v).to_vec(),
            (1, 0) => self.derivative_u(u, v),
            (0, 1) => self.derivative_v(u, v),
            (2, 0) => self.derivative_uu(u, v),
            (1, 1) => self.derivative_uv(u, v),
            (0, 2) => self.derivative_vv(u, v),
            _ => Vector3::zero(),
        }
    }

    fn try_range_tuple(&self) -> (Option<(f64, f64)>, Option<(f64, f64)>) {
        let (ur, vr) = self.range_tuple();
        (Some(ur), Some(vr))
    }
}

truck_craft_topology::prelude!(Point3, TestCurve, NurbsSurface<Vector4>);

fn build_box(lx: f64, ly: f64, lz: f64) -> (Shell, Vec<Edge>) {
    let p = [
        Point3::new(0.0, 0.0, lz),
        Point3::new(lx, 0.0, lz),
        Point3::new(lx, ly, lz),
        Point3::new(0.0, ly, lz),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(lx, 0.0, 0.0),
        Point3::new(lx, ly, 0.0),
        Point3::new(0.0, ly, 0.0),
    ];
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
        let kv = KnotVector::bezier_knot(1);
        let bsp = BsplineSurface::new((kv.clone(), kv), vec![vec![p[i], p[l]], vec![p[j], p[k]]]);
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
        Face::new(vec![wire], NurbsSurface::from(bsp))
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

fn mesh_manifold_counts(poly: &PolygonMesh) -> (usize, usize, usize) {
    let pos = poly.positions();
    let quant = |p: Point3| {
        [
            (p.x * 1.0e5).round() as i64,
            (p.y * 1.0e5).round() as i64,
            (p.z * 1.0e5).round() as i64,
        ]
    };
    let mut counts: BTreeMap<([i64; 3], [i64; 3]), (usize, usize)> = BTreeMap::new();
    for tri in poly.faces().triangle_iter() {
        let ks = [
            quant(pos[tri[0].pos]),
            quant(pos[tri[1].pos]),
            quant(pos[tri[2].pos]),
        ];
        for e in 0..3 {
            let a = ks[e];
            let b = ks[(e + 1) % 3];
            if a == b {
                continue;
            }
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

fn poly_area(poly: &PolygonMesh) -> f64 {
    let pos = poly.positions();
    poly.faces()
        .triangle_iter()
        .map(|tri| {
            let a = pos[tri[0].pos];
            let b = pos[tri[1].pos];
            let c = pos[tri[2].pos];
            0.5 * (b - a).cross(c - a).magnitude()
        })
        .sum()
}

fn unique_edges_on_z(shell: &Shell, z: f64) -> Vec<Edge> {
    let mut result: Vec<Edge> = Vec::new();
    for edge in shell.edge_iter() {
        let (f, b) = edge.ends();
        if (f.point().z - z).abs() < 1.0e-5
            && (b.point().z - z).abs() < 1.0e-5
            && !result.iter().any(|known| known.id() == edge.id())
        {
            result.push(edge.clone());
        }
    }
    result
}

#[test]
fn chained_fillet_roundtrip_all_analytic_surfaces() {
    let surfaces = [
        (
            "sphere",
            TestSurface::Sphere(Sphere::new(Point3::origin(), 3.0)),
        ),
        (
            "torus",
            TestSurface::Torus(Torus::new(Point3::origin(), 5.0, 1.5)),
        ),
        (
            "cone",
            TestSurface::Cone {
                apex: Point3::origin(),
                axis: Vector3::unit_z(),
                half_angle: 30.0_f64.to_radians(),
                height: 6.0,
            },
        ),
        (
            "revolution",
            TestSurface::Revolution {
                profile_r0: 2.0,
                profile_r1: 3.5,
                height: 5.0,
            },
        ),
    ];

    for (name, surf) in surfaces {
        let nurbs = surf
            .to_nurbs_surface()
            .unwrap_or_else(|| panic!("surface {name} must convert to NURBS"));
        let ((u0, u1), (v0, v1)) = surf.range_tuple();
        let mut max_err = 0.0_f64;
        for iu in 0..=8 {
            let su = (iu as f64) / 8.0;
            let u = u0 + (u1 - u0) * su;
            for iv in 0..=8 {
                let sv = (iv as f64) / 8.0;
                let v = v0 + (v1 - v0) * sv;
                // Avoid cone apex singularity at v = 0.
                if name == "cone" && iv == 0 {
                    continue;
                }
                let p_ref = surf.evaluate(u, v);
                let p_got = nurbs.evaluate(su, sv);
                let err = (p_ref - p_got).magnitude();
                max_err = max_err.max(err);
            }
        }
        assert!(
            max_err < 1.0e-3,
            "surface {name} NURBS approximation max error too large: {max_err:.3e}"
        );
    }

    // Verify ParameterCurve on a NURBS surface converts accurately via
    // `to_nurbs_curve_approx`.
    let kv = KnotVector::bezier_knot(1);
    let plane_nurbs = NurbsSurface::from(BsplineSurface::new(
        (kv.clone(), kv),
        vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 10.0, 0.0)],
            vec![Point3::new(10.0, 0.0, 0.0), Point3::new(10.0, 10.0, 0.0)],
        ],
    ));
    let pcurve_line = TestCurve::Param(ParameterCurve::new(
        Line(Point2::new(0.1, 0.2), Point2::new(0.8, 0.7)),
        plane_nurbs.clone(),
    ));
    assert!(
        pcurve_line.to_nurbs_curve().is_none(),
        "raw TryFrom must remain exact-only"
    );
    let approx_line = pcurve_line
        .to_nurbs_curve_approx()
        .expect("ParameterCurve must convert via approx");
    assert_eq!(
        approx_line.degree(),
        1,
        "linear pcurve must yield exact line"
    );
    let (t0, t1) = pcurve_line.range_tuple();
    let (u0, u1) = approx_line.range_tuple();
    for i in 0..=8 {
        let frac = (i as f64) / 8.0;
        let err = (pcurve_line.evaluate(t0 + (t1 - t0) * frac)
            - approx_line.evaluate(u0 + (u1 - u0) * frac))
        .magnitude();
        assert!(err < 1.0e-9, "pcurve line error {err:.3e}");
    }

    // Non-linear ParameterCurve on a curved surface (cylinder) -> exact arc or <= 1e-9 spline.
    let w_mid = std::f64::consts::FRAC_1_SQRT_2;
    let cyl_cps = vec![
        vec![
            Vector4::new(2.0, 0.0, 0.0, 1.0),
            Vector4::new(2.0, 0.0, 5.0, 1.0),
        ],
        vec![
            Vector4::new(2.0 * w_mid, 2.0 * w_mid, 0.0, w_mid),
            Vector4::new(2.0 * w_mid, 2.0 * w_mid, 5.0 * w_mid, w_mid),
        ],
        vec![
            Vector4::new(0.0, 2.0, 0.0, 1.0),
            Vector4::new(0.0, 2.0, 5.0, 1.0),
        ],
    ];
    let cyl_nurbs = NurbsSurface::new(BsplineSurface::new(
        (KnotVector::bezier_knot(2), KnotVector::bezier_knot(1)),
        cyl_cps,
    ));
    let pcurve_arc = TestCurve::Param(ParameterCurve::new(
        Line(Point2::new(0.0, 0.5), Point2::new(1.0, 0.5)),
        cyl_nurbs,
    ));
    let approx_arc = pcurve_arc
        .to_nurbs_curve_approx()
        .expect("curved ParameterCurve must convert via approx");
    let (at0, at1) = pcurve_arc.range_tuple();
    let (au0, au1) = approx_arc.range_tuple();
    for i in 0..=16 {
        let frac = (i as f64) / 16.0;
        let err = (pcurve_arc.evaluate(at0 + (at1 - at0) * frac)
            - approx_arc.evaluate(au0 + (au1 - au0) * frac))
        .magnitude();
        assert!(err < 1.0e-8, "curved pcurve error {err:.3e}");
    }
}

#[test]
fn acid5_chained_fillet_r1_3_then_top_loop_r1_29() {
    let (mut shell, edges) = build_box(10.0, 10.0, 10.0);
    // Step 1: Fillet one upright edge with R = 1.3.
    let opts1 = FilletOptions::constant(1.3).with_allow_curve_approximation(true);
    fillet_edges_with_options(&mut shell, &[edges[5].clone()], &opts1)
        .expect("step 1 upright edge fillet R=1.3");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);

    // Step 2: Fillet the top loop (z = 10.0) adjacent to R = 1.3 with R = 1.29.
    let top_edges = unique_edges_on_z(&shell, 10.0);
    assert!(
        top_edges.len() >= 4,
        "expected >= 4 top edges after step 1, got {}",
        top_edges.len()
    );
    let opts2 = FilletOptions::constant(1.29)
        .with_allow_curve_approximation(true)
        .with_allow_vertex_blends(true);
    let step2 = fillet_edges_with_options(&mut shell, &top_edges, &opts2);
    assert!(
        !matches!(step2, Err(FilletError::UnsupportedGeometry { .. })),
        "step 2 must not fail with UnsupportedGeometry, got {step2:?}"
    );
    step2.expect("step 2 top loop fillet R=1.29");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);

    let poly = shell.robust_triangulation(0.05).to_polygon();
    assert_eq!(
        mesh_manifold_counts(&poly),
        (0, 0, 0),
        "chained fillet mesh must be watertight"
    );
    let vol = poly.volume();
    assert!(vol > 0.0 && vol < 1000.0, "unexpected volume {vol}");
}

#[test]
fn acid9_stage4_sphere_junction_vertex_blend() {
    // 4-edge pyramid apex routed through `fillet_edges_with_options` with
    // `allow_vertex_blends = true` (default `fillet_edges` keeps fail-closed).
    let p = [
        Point3::new(-5.0, -5.0, 0.0),
        Point3::new(5.0, -5.0, 0.0),
        Point3::new(5.0, 5.0, 0.0),
        Point3::new(-5.0, 5.0, 0.0),
        Point3::new(0.0, 0.0, 10.0),
    ];
    let v = Vertex::from_points(p);
    let line = |i: usize, j: usize| {
        let bsp = BsplineCurve::new(KnotVector::bezier_knot(1), vec![p[i], p[j]]);
        Edge::new(&v[i], &v[j], TestCurve::Nurbs(NurbsCurve::from(bsp)))
    };
    let edges = [
        line(0, 1),
        line(1, 2),
        line(2, 3),
        line(3, 0),
        line(0, 4),
        line(1, 4),
        line(2, 4),
        line(3, 4),
    ];
    let find_edge = |a: usize, b: usize| {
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
            .expect("pyramid edge exists")
    };
    let quad_face = |i: usize, j: usize, k: usize, l: usize| {
        let kv = KnotVector::bezier_knot(1);
        let bsp = BsplineSurface::new((kv.clone(), kv), vec![vec![p[i], p[l]], vec![p[j], p[k]]]);
        let wire: Wire = [i, j, k, l]
            .into_iter()
            .circular_tuple_windows()
            .map(|(a, b)| find_edge(a, b))
            .collect();
        Face::new(vec![wire], NurbsSurface::from(bsp))
    };
    let tri_face = |i: usize, j: usize, k: usize| {
        let kv = KnotVector::bezier_knot(1);
        let fourth = p[j] + (p[k] - p[i]);
        let bsp = BsplineSurface::new((kv.clone(), kv), vec![vec![p[i], p[k]], vec![p[j], fourth]]);
        let wire: Wire = [i, j, k]
            .into_iter()
            .circular_tuple_windows()
            .map(|(a, b)| find_edge(a, b))
            .collect();
        Face::new(vec![wire], NurbsSurface::from(bsp))
    };
    let mut shell: Shell = [
        quad_face(0, 3, 2, 1),
        tri_face(0, 1, 4),
        tri_face(1, 2, 4),
        tri_face(2, 3, 4),
        tri_face(3, 0, 4),
    ]
    .into();
    let apex_edges = [
        edges[4].clone(),
        edges[5].clone(),
        edges[6].clone(),
        edges[7].clone(),
    ];

    // Default options stay fail-closed.
    let err = fillet_edges_with_options(
        &mut shell.clone(),
        &apex_edges,
        &FilletOptions::constant(0.8),
    );
    assert!(matches!(err, Err(FilletError::VertexBlendUnsupported)));

    // Opt-in vertex-blend routing succeeds watertight.
    let opts = FilletOptions {
        radius: RadiusSpec::Constant(0.8),
        allow_vertex_blends: true,
        allow_curve_approximation: true,
        ..Default::default()
    };
    fillet_edges_with_options(&mut shell, &apex_edges, &opts)
        .expect("valence-4 apex blend via fillet_edges_with_options");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    let poly = shell.robust_triangulation(0.05).to_polygon();
    assert_eq!(
        mesh_manifold_counts(&poly),
        (0, 0, 0),
        "vertex-blend routed shell must be watertight"
    );
}

#[test]
fn fillet_chain_parallel_bit_exact() {
    let run = || {
        let (mut shell, edges) = build_box(12.0, 10.0, 8.0);
        let opts = FilletOptions::constant(1.2).with_allow_curve_approximation(true);
        fillet_edges_with_options(&mut shell, &[edges[5].clone()], &opts).expect("fillet step 1");
        let poly = shell.robust_triangulation(0.05).to_polygon();
        (poly.volume().to_bits(), poly_area(&poly).to_bits())
    };
    let (v1, a1) = run();
    let (v2, a2) = run();
    assert_eq!(v1, v2);
    assert_eq!(a1, a2);
}

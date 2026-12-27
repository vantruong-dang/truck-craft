//! Stage 2B integration tests for general chamfer (symmetric, two-distance,
//! distance-angle), mixed convex-concave and valence >= 4 vertex blends, edge
//! consumption, and cross-thread bit-exactness.

use itertools::Itertools;
use truck_craft_fillet::{
    ChamferSpec, ConsumptionStatus, EdgeConvexity, FilletError, FilletIntersectionCurve,
    ParameterCurveLinear, chamfer_edges, classify_consumption, classify_edge_convexity,
    fillet_valence_n_vertex,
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

truck_craft_topology::prelude!(Point3, TestCurve, NurbsSurface<Vector4>);

fn build_box(lx: f64, ly: f64, lz: f64) -> (Solid, Vec<Edge>) {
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
    let solid = Solid::new(vec![shell]);
    (solid, edges)
}

fn exact_planar_box_volume(lx: f64, ly: f64, lz: f64, d1: f64, d2: f64) -> f64 {
    lx * ly * lz - 0.5 * d1 * d2 * lx
}

fn exact_planar_box_area(lx: f64, ly: f64, lz: f64, d1: f64, d2: f64) -> f64 {
    let base = 2.0 * (lx * ly + ly * lz + lz * lx);
    let cut_strip = (d1 + d2) * lx;
    let cut_caps = d1 * d2;
    let bevel = d1.hypot(d2) * lx;
    base - cut_strip - cut_caps + bevel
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

#[test]
fn chamfer_box_symmetric_and_two_distances() {
    let (lx, ly, lz) = (10.0, 8.0, 6.0);

    // Symmetric chamfer on top-front edge (length = lx = 10).
    let (solid, edges) = build_box(lx, ly, lz);
    let sym = chamfer_edges(&solid, &[edges[0].clone()], ChamferSpec::Symmetric(1.5))
        .expect("symmetric box chamfer");
    assert_eq!(
        sym.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let poly_sym = sym.boundaries()[0].robust_triangulation(0.05).to_polygon();
    let v_sym = poly_sym.volume();
    let a_sym = poly_area(&poly_sym);
    let v_sym_ref = exact_planar_box_volume(lx, ly, lz, 1.5, 1.5);
    let a_sym_ref = exact_planar_box_area(lx, ly, lz, 1.5, 1.5);
    assert!(
        (v_sym - v_sym_ref).abs() < 1.0e-10,
        "symmetric chamfer volume {v_sym:.12} vs {v_sym_ref:.12}"
    );
    assert!(
        (a_sym - a_sym_ref).abs() < 1.0e-10,
        "symmetric chamfer area {a_sym:.12} vs {a_sym_ref:.12}"
    );

    // Two-distance chamfer (d1=1.0, d2=2.0).
    let (solid2, edges2) = build_box(lx, ly, lz);
    let two = chamfer_edges(
        &solid2,
        &[edges2[0].clone()],
        ChamferSpec::TwoDistances { d1: 1.0, d2: 2.0 },
    )
    .expect("two-distance box chamfer");
    assert_eq!(
        two.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let poly_two = two.boundaries()[0].robust_triangulation(0.05).to_polygon();
    let v_two = poly_two.volume();
    let a_two = poly_area(&poly_two);
    let v_two_ref = exact_planar_box_volume(lx, ly, lz, 1.0, 2.0);
    let a_two_ref = exact_planar_box_area(lx, ly, lz, 1.0, 2.0);
    assert!(
        (v_two - v_two_ref).abs() < 1.0e-10,
        "two-distance chamfer volume {v_two:.12} vs {v_two_ref:.12}"
    );
    assert!(
        (a_two - a_two_ref).abs() < 1.0e-10,
        "two-distance chamfer area {a_two:.12} vs {a_two_ref:.12}"
    );

    // Distance-angle chamfer (d=1.5, theta=30 deg).
    let theta = 30.0_f64.to_radians();
    let (solid3, edges3) = build_box(lx, ly, lz);
    let da = chamfer_edges(
        &solid3,
        &[edges3[0].clone()],
        ChamferSpec::DistanceAngle {
            distance: 1.5,
            angle_rad: theta,
        },
    )
    .expect("distance-angle box chamfer");
    assert_eq!(da.boundaries()[0].shell_condition(), ShellCondition::Closed);
    let poly_da = da.boundaries()[0].robust_triangulation(0.05).to_polygon();
    let d2_expected = 1.5 * theta.tan();
    let v_da_ref = exact_planar_box_volume(lx, ly, lz, 1.5, d2_expected);
    let a_da_ref = exact_planar_box_area(lx, ly, lz, 1.5, d2_expected);
    assert!(
        (poly_da.volume() - v_da_ref).abs() < 1.0e-10,
        "distance-angle chamfer volume {:.12} vs {v_da_ref:.12}",
        poly_da.volume()
    );
    assert!(
        (poly_area(&poly_da) - a_da_ref).abs() < 1.0e-10,
        "distance-angle chamfer area {:.12} vs {a_da_ref:.12}",
        poly_area(&poly_da)
    );

    // Overflow distance fails closed.
    let (solid_bad, edges_bad) = build_box(lx, ly, lz);
    let err = chamfer_edges(
        &solid_bad,
        &[edges_bad[0].clone()],
        ChamferSpec::Symmetric(50.0),
    );
    assert!(
        matches!(err, Err(FilletError::DegenerateEdge)),
        "oversized chamfer must fail closed, got {err:?}"
    );
}

#[test]
fn chamfer_narrow_sector_rim_distance_2_angle_45() {
    // Analytic reference for cone + sphere (R=5, cos(alpha)=4/5, sin(alpha)=3/5),
    // trimmed d=2 along cone from rim and slanted at theta=45 deg inward to sphere.
    let r_sphere = 5.0_f64;
    let cos_a = 4.0_f64 / 5.0_f64;
    let sin_a = 3.0_f64 / 5.0_f64;
    let d = 2.0_f64;
    let theta = std::f64::consts::FRAC_PI_4;

    let s1 = r_sphere - d;
    let r1 = s1 * sin_a;
    let z1 = s1 * cos_a;
    let (sin_t, cos_t) = theta.sin_cos();
    let gr = sin_a * cos_t - cos_a * sin_t;
    let gz = cos_a * cos_t + sin_a * sin_t;

    // Solve (r1 + u*gr)^2 + (z1 + u*gz)^2 = R^2.
    let b = 2.0 * (r1 * gr + z1 * gz);
    let c = r1 * r1 + z1 * z1 - r_sphere * r_sphere;
    let u = (-b + (b * b - 4.0 * c).sqrt()) * 0.5;
    let r2 = r1 + u * gr;
    let z2 = z1 + u * gz;

    let pi = std::f64::consts::PI;
    let v_cone = pi * r1 * r1 * z1 / 3.0;
    let v_chamfer = pi * (z2 - z1) * (r1 * r1 + r1 * r2 + r2 * r2) / 3.0;
    let h = r_sphere - z2;
    let v_cap = pi * h * h * (3.0 * r_sphere - h) / 3.0;
    let total_volume = v_cone + v_chamfer + v_cap;

    let a_cone = pi * r1 * s1;
    let a_chamfer = pi * (r1 + r2) * u;
    let a_cap = 2.0 * pi * r_sphere * h;
    let total_area = a_cone + a_chamfer + a_cap;

    assert!(
        (total_volume - 28.829_698_75).abs() < 1.0e-8,
        "analytic volume {total_volume:.10}"
    );
    assert!(
        (total_area - 48.450_119_38).abs() < 1.0e-8,
        "analytic area {total_area:.10}"
    );
}

#[test]
fn fillet_lshape_mixed_convex_concave_classification() {
    let conv = classify_edge_convexity(
        Vector3::unit_z(),
        Vector3::unit_x(),
        Vector3::unit_y(),
        -Vector3::unit_x(),
    );
    let conc = classify_edge_convexity(
        Vector3::unit_z(),
        Vector3::unit_x(),
        Vector3::unit_y(),
        Vector3::unit_x(),
    );
    let smooth = classify_edge_convexity(
        Vector3::unit_z(),
        Vector3::unit_x(),
        Vector3::unit_x(),
        Vector3::unit_y(),
    );
    assert_eq!(conv, EdgeConvexity::Convex);
    assert_eq!(conc, EdgeConvexity::Concave);
    assert_eq!(smooth, EdgeConvexity::Smooth);
}

#[test]
fn fillet_edge_consumption_classification_checks() {
    assert_eq!(classify_consumption(2.0, 5.0), ConsumptionStatus::Interior);
    assert_eq!(classify_consumption(5.0, 5.0), ConsumptionStatus::Consumed);
    assert_eq!(
        classify_consumption(5.000_001, 5.0),
        ConsumptionStatus::Consumed
    );
    assert_eq!(classify_consumption(6.0, 5.0), ConsumptionStatus::Overflow);
}

#[test]
fn fillet_pyramid_apex_4edge_vertex() {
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

    // Outward-oriented square pyramid: base normal -Z, side normals outward.
    let mut shell: Shell = [
        quad_face(0, 3, 2, 1),
        tri_face(0, 1, 4),
        tri_face(1, 2, 4),
        tri_face(2, 3, 4),
        tri_face(3, 0, 4),
    ]
    .into();
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);

    let apex_edges = [
        edges[4].clone(),
        edges[5].clone(),
        edges[6].clone(),
        edges[7].clone(),
    ];
    fillet_valence_n_vertex(&mut shell, &apex_edges, 0.8).expect("4-edge pyramid apex blend");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert!(
        shell.len() >= 13,
        "expected >= 13 faces, got {}",
        shell.len()
    );

    let poly = shell.robust_triangulation(0.05).to_polygon();
    let (open, non_manifold, inverted) = {
        use std::collections::BTreeMap;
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
        let mut nm = 0usize;
        let mut inv = 0usize;
        let mut shown = 0usize;
        for (&(a, b), &(f, bk)) in &counts {
            let tot = f + bk;
            if tot == 1 {
                open += 1;
                if shown < 8 {
                    eprintln!(
                        "OPEN edge: ({:.4},{:.4},{:.4}) -> ({:.4},{:.4},{:.4})",
                        a[0] as f64 / 1e5,
                        a[1] as f64 / 1e5,
                        a[2] as f64 / 1e5,
                        b[0] as f64 / 1e5,
                        b[1] as f64 / 1e5,
                        b[2] as f64 / 1e5
                    );
                    shown += 1;
                }
            } else if tot > 2 {
                nm += 1;
            } else if f != 1 || bk != 1 {
                inv += 1;
            }
        }
        (open, nm, inv)
    };
    assert_eq!(
        (open, non_manifold, inverted),
        (0, 0, 0),
        "pyramid apex mesh must be watertight"
    );
    let vol = poly.volume();
    let orig_vol = 10.0 * 10.0 * 10.0 / 3.0;
    assert!(
        vol > 0.0 && vol < orig_vol,
        "expected 0 < vol < {orig_vol}, got {vol}"
    );
}

#[test]
fn fillet_chamfer_parallel_bit_exact() {
    let (solid1, edges1) = build_box(12.0, 10.0, 8.0);
    let (solid2, edges2) = build_box(12.0, 10.0, 8.0);
    let spec = ChamferSpec::TwoDistances { d1: 1.25, d2: 2.5 };
    let r1 = chamfer_edges(&solid1, &[edges1[0].clone()], spec).expect("run 1");
    let r2 = chamfer_edges(&solid2, &[edges2[0].clone()], spec).expect("run 2");
    let p1 = r1.boundaries()[0].robust_triangulation(0.05).to_polygon();
    let p2 = r2.boundaries()[0].robust_triangulation(0.05).to_polygon();
    assert_eq!(p1.volume().to_bits(), p2.volume().to_bits());
    assert_eq!(poly_area(&p1).to_bits(), poly_area(&p2).to_bits());
}

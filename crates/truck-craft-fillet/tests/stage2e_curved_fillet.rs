//! Stage 2E-1 integration tests: zero-SI valence-4 pyramid apex, curved-face
//! fillet (`Cylinder`, `Sphere`, `Cone`, `Torus`), full-round edge consumption,
//! mixed convex-concave corner, exact curved cone-sphere chamfer, and
//! cross-thread bit-exactness.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI, SQRT_2};

use itertools::Itertools;
use truck_craft_fillet::{
    ChamferSpec, FilletError, FilletIntersectionCurve, FilletOptions, ParameterCurveLinear,
    chamfer_edges, fillet_edges_generic, fillet_mixed_convex_concave_corner,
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

/// Returns `(open, non_manifold, inverted)` edge counts for a polygon mesh.
fn watertight_counts(poly: &PolygonMesh) -> (usize, usize, usize) {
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
        let tot = f + bk;
        if tot == 1 {
            open += 1;
        } else if tot > 2 {
            non_manifold += 1;
        } else if f != 1 || bk != 1 {
            inverted += 1;
        }
    }
    (open, non_manifold, inverted)
}

/// Checks whether two triangles that do not share any vertex intersect strictly
/// in their interiors (Möller 1997 separating-axis / interval-overlap test).
fn triangles_intersect(t0: [Point3; 3], t1: [Point3; 3]) -> bool {
    const EPS: f64 = 1.0e-7;
    // Quick AABB reject.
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
        if max0 < min1 - EPS || max1 < min0 - EPS {
            return false;
        }
    }

    let n0 = (t0[1] - t0[0]).cross(t0[2] - t0[0]);
    let n0_len = n0.magnitude();
    let n1 = (t1[1] - t1[0]).cross(t1[2] - t1[0]);
    let n1_len = n1.magnitude();
    if n0_len <= 1.0e-12 || n1_len <= 1.0e-12 {
        return false;
    }
    let n0 = n0 / n0_len;
    let n1 = n1 / n1_len;

    let d1 = [
        n0.dot(t1[0] - t0[0]),
        n0.dot(t1[1] - t0[0]),
        n0.dot(t1[2] - t0[0]),
    ];
    if (d1[0] > EPS && d1[1] > EPS && d1[2] > EPS) || (d1[0] < -EPS && d1[1] < -EPS && d1[2] < -EPS)
    {
        return false;
    }
    let d0 = [
        n1.dot(t0[0] - t1[0]),
        n1.dot(t0[1] - t1[0]),
        n1.dot(t0[2] - t1[0]),
    ];
    if (d0[0] > EPS && d0[1] > EPS && d0[2] > EPS) || (d0[0] < -EPS && d0[1] < -EPS && d0[2] < -EPS)
    {
        return false;
    }

    let line_dir = n0.cross(n1);
    let line_len = line_dir.magnitude();
    if line_len <= 1.0e-9 {
        // Coplanar triangles: ignore grazing boundary touches; check strict interior overlap.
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
            if da.abs() <= EPS {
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

    let Some((a0, b0)) = interval(t0, d0) else {
        return false;
    };
    let Some((a1, b1)) = interval(t1, d1) else {
        return false;
    };
    let lo = a0.max(a1);
    let hi = b0.min(b1);
    hi - lo > 1.0e-5
}

/// Counts self-intersecting non-adjacent triangle pairs in a polygon mesh.
fn count_self_intersections(poly: &PolygonMesh) -> usize {
    let pos = poly.positions();
    let quant = |p: Point3| {
        [
            (p.x * 1.0e5).round() as i64,
            (p.y * 1.0e5).round() as i64,
            (p.z * 1.0e5).round() as i64,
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
            let shares_vertex = k0.iter().any(|a| k1.contains(a));
            if shares_vertex {
                continue;
            }
            if triangles_intersect(t0, t1) {
                si += 1;
            }
        }
    }
    si
}

#[test]
fn valence4_pyramid_apex_zero_self_intersection() {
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
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);

    let apex_edges = [
        edges[4].clone(),
        edges[5].clone(),
        edges[6].clone(),
        edges[7].clone(),
    ];
    fillet_valence_n_vertex(&mut shell, &apex_edges, 0.8).expect("4-edge pyramid apex blend");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);

    for tol in [0.05, 0.01] {
        let poly = shell.robust_triangulation(tol).to_polygon();
        let (open, nm, inv) = watertight_counts(&poly);
        assert_eq!(
            (open, nm, inv),
            (0, 0, 0),
            "pyramid apex tol={tol} not watertight: ({open}, {nm}, {inv})"
        );
        let si = count_self_intersections(&poly);
        assert_eq!(
            si, 0,
            "pyramid apex tol={tol} has {si} self-intersecting triangle pairs"
        );
    }
}

/// Computes exact volume and surface area of a closed NURBS shell whose faces
/// span their full parameter domains via 8-point Gauss-Legendre quadrature per
/// knot span (Divergence Theorem for volume).
fn exact_nurbs_shell_volume_and_area(shell: &Shell) -> (f64, f64) {
    const NODES: [f64; 8] = [
        -0.960_289_856_497_536_3,
        -0.796_666_477_413_626_7,
        -0.525_532_409_916_329,
        -0.183_434_642_495_649_8,
        0.183_434_642_495_649_8,
        0.525_532_409_916_329,
        0.796_666_477_413_626_7,
        0.960_289_856_497_536_3,
    ];
    const WEIGHTS: [f64; 8] = [
        0.101_228_536_290_376_26,
        0.222_381_034_453_374_47,
        0.313_706_645_877_887_3,
        0.362_683_783_378_362,
        0.362_683_783_378_362,
        0.313_706_645_877_887_3,
        0.222_381_034_453_374_47,
        0.101_228_536_290_376_26,
    ];

    let mut total_vol = 0.0_f64;
    let mut total_area = 0.0_f64;
    for face in shell.face_iter() {
        let surf = face.oriented_surface();
        let (ku, kv) = surf.knot_vectors();
        let u_spans: Vec<(f64, f64)> = ku
            .iter()
            .copied()
            .collect::<Vec<_>>()
            .windows(2)
            .filter(|w| w[1] > w[0] + 1.0e-12)
            .map(|w| (w[0], w[1]))
            .collect();
        let v_spans: Vec<(f64, f64)> = kv
            .iter()
            .copied()
            .collect::<Vec<_>>()
            .windows(2)
            .filter(|w| w[1] > w[0] + 1.0e-12)
            .map(|w| (w[0], w[1]))
            .collect();
        for &(ua0, ub0) in &u_spans {
            const SUB: usize = 4;
            for su in 0..SUB {
                let ua = ua0 + (ub0 - ua0) * (su as f64 / SUB as f64);
                let ub = ua0 + (ub0 - ua0) * ((su + 1) as f64 / SUB as f64);
                let hu = 0.5 * (ub - ua);
                let mu = 0.5 * (ua + ub);
                for &(va0, vb0) in &v_spans {
                    for sv in 0..SUB {
                        let va = va0 + (vb0 - va0) * (sv as f64 / SUB as f64);
                        let vb = va0 + (vb0 - va0) * ((sv + 1) as f64 / SUB as f64);
                        let hv = 0.5 * (vb - va);
                        let mv = 0.5 * (va + vb);
                        for i in 0..8 {
                            let u = mu + hu * NODES[i];
                            let wu = hu * WEIGHTS[i];
                            for j in 0..8 {
                                let v = mv + hv * NODES[j];
                                let wv = hv * WEIGHTS[j];
                                let p = surf.subs(u, v);
                                let n = surf.derivative_u(u, v).cross(surf.derivative_v(u, v));
                                let wt = wu * wv;
                                total_vol += (p.to_vec().dot(n) / 3.0) * wt;
                                total_area += n.magnitude() * wt;
                            }
                        }
                    }
                }
            }
        }
    }
    (total_vol, total_area)
}

fn build_half_revolution_surface(
    profile_rzw: &[(f64, f64, f64)],
    knot_u: KnotVector,
    second_half: bool,
) -> NurbsSurface<Vector4> {
    let w_circ = std::f64::consts::FRAC_1_SQRT_2;
    let rows: Vec<Vec<Vector4>> = profile_rzw
        .iter()
        .map(|&(r, z, w_u)| {
            let ring = if !second_half {
                [
                    (Point3::new(r, 0.0, z), 1.0),
                    (Point3::new(r, r, z), w_circ),
                    (Point3::new(0.0, r, z), 1.0),
                    (Point3::new(-r, r, z), w_circ),
                    (Point3::new(-r, 0.0, z), 1.0),
                ]
            } else {
                [
                    (Point3::new(-r, 0.0, z), 1.0),
                    (Point3::new(-r, -r, z), w_circ),
                    (Point3::new(0.0, -r, z), 1.0),
                    (Point3::new(r, -r, z), w_circ),
                    (Point3::new(r, 0.0, z), 1.0),
                ]
            };
            ring.into_iter()
                .map(|(p, w_v)| {
                    let wt = w_u * w_v;
                    Vector4::new(p.x * wt, p.y * wt, p.z * wt, wt)
                })
                .collect()
        })
        .collect();
    let knot_v = KnotVector::from(vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]);
    NurbsSurface::new(BsplineSurface::new((knot_u, knot_v), rows))
}

/// Builds a closed cone + spherical cap ("ice-cream cone" narrow sector) solid:
/// cone apex at `(0, 0, 0)` to rim at `r = 3, z = 4` (`R = 5`, `sin(alpha) = 3/5`,
/// `cos(alpha) = 4/5`), topped by spherical cap of radius `R = 5` centered at `(0, 0, 0)`.
fn build_cone_sphere_sector_solid() -> (Solid, Vec<Edge>) {
    let r_sphere = 5.0_f64;
    let r_rim = 3.0_f64;
    let z_rim = 4.0_f64;

    let cone_prof = [(r_rim, z_rim, 1.0), (0.0, 0.0, 1.0)];
    let cone_a = build_half_revolution_surface(&cone_prof, KnotVector::bezier_knot(1), false);
    let cone_b = build_half_revolution_surface(&cone_prof, KnotVector::bezier_knot(1), true);

    let a0 = std::f64::consts::FRAC_PI_2;
    let a1 = z_rim.atan2(r_rim);
    let half = 0.5 * (a1 - a0);
    let w_mid = half.cos();
    let a_mid = 0.5 * (a0 + a1);
    let r_mid = r_sphere / w_mid;
    let sphere_prof = [
        (0.0, r_sphere, 1.0),
        (r_mid * a_mid.cos(), r_mid * a_mid.sin(), w_mid),
        (r_rim, z_rim, 1.0),
    ];
    let sphere_a = build_half_revolution_surface(&sphere_prof, KnotVector::bezier_knot(2), false);
    let sphere_b = build_half_revolution_surface(&sphere_prof, KnotVector::bezier_knot(2), true);

    let v_rim_a = Vertex::new(Point3::new(r_rim, 0.0, z_rim));
    let v_rim_b = Vertex::new(Point3::new(-r_rim, 0.0, z_rim));
    let v_apex = Vertex::new(Point3::new(0.0, 0.0, 0.0));
    let v_pole = Vertex::new(Point3::new(0.0, 0.0, r_sphere));

    let e_rim_a = Edge::new(&v_rim_a, &v_rim_b, TestCurve::Nurbs(cone_a.curve_v(0)));
    let e_rim_b = Edge::new(&v_rim_b, &v_rim_a, TestCurve::Nurbs(cone_b.curve_v(0)));

    let e_cone_seam_a = Edge::new(&v_rim_a, &v_apex, TestCurve::Nurbs(cone_a.curve_u(0)));
    let e_cone_seam_b = Edge::new(&v_rim_b, &v_apex, TestCurve::Nurbs(cone_b.curve_u(0)));

    let e_sphere_seam_a = Edge::new(&v_pole, &v_rim_a, TestCurve::Nurbs(sphere_a.curve_u(0)));
    let e_sphere_seam_b = Edge::new(&v_pole, &v_rim_b, TestCurve::Nurbs(sphere_b.curve_u(0)));

    let cone_face_a = Face::new(
        vec![Wire::from(vec![
            e_cone_seam_a.clone(),
            e_cone_seam_b.inverse(),
            e_rim_a.inverse(),
        ])],
        cone_a,
    );
    let cone_face_b = Face::new(
        vec![Wire::from(vec![
            e_cone_seam_b.clone(),
            e_cone_seam_a.inverse(),
            e_rim_b.inverse(),
        ])],
        cone_b,
    );
    let sphere_face_a = Face::new(
        vec![Wire::from(vec![
            e_sphere_seam_a.clone(),
            e_rim_a.clone(),
            e_sphere_seam_b.inverse(),
        ])],
        sphere_a,
    );
    let sphere_face_b = Face::new(
        vec![Wire::from(vec![
            e_sphere_seam_b.clone(),
            e_rim_b.clone(),
            e_sphere_seam_a.inverse(),
        ])],
        sphere_b,
    );
    let shell: Shell = vec![cone_face_a, cone_face_b, sphere_face_a, sphere_face_b].into();
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    (Solid::new(vec![shell]), vec![e_rim_a, e_rim_b])
}

#[test]
fn chamfer_cone_sphere_rim_closed_exact() {
    let (solid, rim_edges) = build_cone_sphere_sector_solid();
    let spec = ChamferSpec::DistanceAngle {
        distance: 2.0,
        angle_rad: std::f64::consts::FRAC_PI_4,
    };
    let chamfered =
        chamfer_edges(&solid, &rim_edges, spec).expect("cone-sphere distance-angle chamfer");
    let shell = &chamfered.boundaries()[0];
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert!(shell.len() >= 6, "2 cone + 2 frustum + 2 sphere cap faces");

    let (vol, area) = exact_nurbs_shell_volume_and_area(shell);
    // Exact analytic reference for R=5, cos(alpha)=4/5, sin(alpha)=3/5, d=2, theta=45 deg:
    let r_sphere = 5.0_f64;
    let cos_a = 4.0_f64 / 5.0_f64;
    let sin_a = 3.0_f64 / 5.0_f64;
    let s1 = r_sphere - 2.0;
    let r1 = s1 * sin_a;
    let z1 = s1 * cos_a;
    let (sin_t, cos_t) = FRAC_PI_4.sin_cos();
    let gr = sin_a * cos_t - cos_a * sin_t;
    let gz = cos_a * cos_t + sin_a * sin_t;
    let b = 2.0 * (r1 * gr + z1 * gz);
    let c = r1 * r1 + z1 * z1 - r_sphere * r_sphere;
    let u = (-b + (b * b - 4.0 * c).sqrt()) * 0.5;
    let r2 = r1 + u * gr;
    let z2 = z1 + u * gz;
    let h = r_sphere - z2;
    let expected_vol = PI * r1 * r1 * z1 / 3.0
        + PI * (z2 - z1) * (r1 * r1 + r1 * r2 + r2 * r2) / 3.0
        + PI * h * h * (3.0 * r_sphere - h) / 3.0;
    let expected_area = PI * r1 * s1 + PI * (r1 + r2) * u + 2.0 * PI * r_sphere * h;
    assert!(
        (vol - expected_vol).abs() < 1.0e-9,
        "cone-sphere chamfer volume {vol:.12} vs expected {expected_vol:.12}"
    );
    assert!(
        (area - expected_area).abs() < 1.0e-9,
        "cone-sphere chamfer area {area:.12} vs expected {expected_area:.12}"
    );

    let poly = shell.robust_triangulation(0.05).to_polygon();
    let (open, nm, inv) = watertight_counts(&poly);
    assert_eq!(
        (open, nm, inv),
        (0, 0, 0),
        "cone-sphere chamfer mesh not watertight: ({open}, {nm}, {inv})"
    );
    let si = count_self_intersections(&poly);
    assert_eq!(
        si, 0,
        "cone-sphere chamfer mesh has {si} self-intersecting triangle pairs"
    );
}

fn build_lshape_shell() -> Shell {
    let outline = [
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 10.0),
        (10.0, 10.0),
        (10.0, 20.0),
        (0.0, 20.0),
    ];
    let points: Vec<Point3> = [0.0_f64, 10.0]
        .into_iter()
        .flat_map(|z| outline.iter().map(move |(x, y)| Point3::new(*x, *y, z)))
        .collect();
    let face_indices: [&[usize]; 8] = [
        &[5, 4, 3, 2, 1, 0],
        &[6, 7, 8, 9, 10, 11],
        &[0, 1, 7, 6],
        &[1, 2, 8, 7],
        &[2, 3, 9, 8],
        &[3, 4, 10, 9],
        &[4, 5, 11, 10],
        &[5, 0, 6, 11],
    ];
    let vertices = Vertex::from_points(&points);
    let mut edge_map: BTreeMap<(usize, usize), Edge> = BTreeMap::new();
    let mut faces = Vec::with_capacity(face_indices.len());
    for indices in face_indices {
        let mut oriented = Vec::with_capacity(indices.len());
        for position in 0..indices.len() {
            let a = indices[position];
            let b = indices[(position + 1) % indices.len()];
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
        let area_normal =
            indices
                .iter()
                .enumerate()
                .fold(Vector3::zero(), |sum, (position, &a)| {
                    let b = indices[(position + 1) % indices.len()];
                    sum + points[a].to_vec().cross(points[b].to_vec())
                });
        let mut plane = None;
        for window in indices.windows(3) {
            let candidate = Plane::new(points[window[0]], points[window[1]], points[window[2]]);
            if candidate.normal().magnitude() > 1.0e-9 {
                plane = Some(if candidate.normal().dot(area_normal) < 0.0 {
                    Plane::new(points[window[0]], points[window[2]], points[window[1]])
                } else {
                    candidate
                });
                break;
            }
        }
        let plane = plane.expect("non-degenerate planar face");
        let surface: NurbsSurface<Vector4> = BsplineSurface::<Point3>::from(plane).into();
        faces.push(Face::new(vec![wire], surface));
    }
    faces.into()
}

fn build_cylinder_shell(radius: f64, height: f64) -> (Shell, Vec<Edge>) {
    let build_quad_cyl = |q: usize| -> NurbsSurface<Vector4> {
        let a0 = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
        let a1 = a0 + FRAC_PI_2;
        let am = 0.5 * (a0 + a1);
        let d0 = Vector3::new(a0.cos(), a0.sin(), 0.0);
        let dm = Vector3::new(am.cos(), am.sin(), 0.0) * SQRT_2;
        let d1 = Vector3::new(a1.cos(), a1.sin(), 0.0);
        let ring = |z: f64| -> Vec<Vector4> {
            let c = Point3::new(0.0, 0.0, z);
            [
                (c + d0 * radius, 1.0),
                (c + dm * radius, FRAC_1_SQRT_2),
                (c + d1 * radius, 1.0),
            ]
            .into_iter()
            .map(|(p, w)| Vector4::new(p.x * w, p.y * w, p.z * w, w))
            .collect()
        };
        NurbsSurface::new(BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
            vec![ring(height), ring(0.0)],
        ))
    };
    let build_disk = |z: f64, outward_z: f64| -> NurbsSurface<Vector4> {
        let c = radius * FRAC_1_SQRT_2;
        let s = radius * SQRT_2;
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
                        Vector4::new(x * w, y * w, z * w, w)
                    })
                    .collect()
            })
            .collect();
        if outward_z > 0.0 {
            let mut tr = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    tr[j][i] = rows[i][j];
                }
            }
            rows = tr;
        }
        let kv = KnotVector::bezier_knot(2);
        NurbsSurface::new(BsplineSurface::new((kv.clone(), kv), rows))
    };

    let surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(build_quad_cyl);
    let ring_verts = |z: f64| -> [Vertex; 4] {
        std::array::from_fn(|q| {
            let a = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
            Vertex::new(Point3::new(radius * a.cos(), radius * a.sin(), z))
        })
    };
    let vt = ring_verts(height);
    let vb = ring_verts(0.0);
    let top_edges: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vt[q],
            &vt[(q + 1) % 4],
            TestCurve::Nurbs(surfs[q].curve_v(0)),
        )
    });
    let bot_edges: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vb[q],
            &vb[(q + 1) % 4],
            TestCurve::Nurbs(surfs[q].curve_v(1)),
        )
    });
    let seams: [Edge; 4] =
        std::array::from_fn(|q| Edge::new(&vt[q], &vb[q], TestCurve::Nurbs(surfs[q].curve_u(0))));

    let mut faces: Vec<Face> = Vec::with_capacity(6);
    for q in 0..4 {
        let qn = (q + 1) % 4;
        faces.push(Face::new(
            vec![Wire::from(vec![
                seams[q].clone(),
                bot_edges[q].clone(),
                seams[qn].inverse(),
                top_edges[q].inverse(),
            ])],
            surfs[q].clone(),
        ));
    }
    faces.push(Face::new(
        vec![Wire::from(vec![
            top_edges[0].clone(),
            top_edges[1].clone(),
            top_edges[2].clone(),
            top_edges[3].clone(),
        ])],
        build_disk(height, 1.0),
    ));
    faces.push(Face::new(
        vec![Wire::from(vec![
            bot_edges[3].inverse(),
            bot_edges[2].inverse(),
            bot_edges[1].inverse(),
            bot_edges[0].inverse(),
        ])],
        build_disk(0.0, -1.0),
    ));
    let shell: Shell = faces.into();
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    (shell, top_edges.to_vec())
}

#[test]
fn cylinder_rim_fillet_and_dome() {
    let r_cyl = 5.0_f64;
    let height = 10.0_f64;

    // Case 1: cylinder top rim fillet with r = 1.5 < R.
    let r_fil = 1.5_f64;
    let (mut shell, top_edges) = build_cylinder_shell(r_cyl, height);
    fillet_edges_generic(
        &mut shell,
        &top_edges,
        Some(&FilletOptions::constant(r_fil)),
    )
    .expect("cylinder rim fillet r < R");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    let (vol, _) = exact_nurbs_shell_volume_and_area(&shell);
    let r_flat = r_cyl - r_fil;
    let expected_vol = PI * r_cyl * r_cyl * (height - r_fil)
        + PI * (r_flat * r_flat * r_fil
            + 0.5 * PI * r_flat * r_fil * r_fil
            + (2.0 / 3.0) * r_fil.powi(3));
    assert!(
        (vol - expected_vol).abs() < 1.0e-9,
        "cylinder rim volume {vol:.12} vs expected {expected_vol:.12}"
    );
    let poly = shell.robust_triangulation(0.05).to_polygon();
    assert_eq!(
        watertight_counts(&poly),
        (0, 0, 0),
        "cylinder rim not watertight"
    );
    assert_eq!(count_self_intersections(&poly), 0, "cylinder rim has SI");

    // Case 2: cylinder rim up to full hemisphere dome (r == R).
    let (mut dome_shell, dome_edges) = build_cylinder_shell(r_cyl, height);
    fillet_edges_generic(
        &mut dome_shell,
        &dome_edges,
        Some(&FilletOptions::constant(r_cyl)),
    )
    .expect("cylinder rim-to-dome fillet r == R");
    assert_eq!(dome_shell.shell_condition(), ShellCondition::Closed);
    let (dome_vol, _) = exact_nurbs_shell_volume_and_area(&dome_shell);
    let expected_dome_vol =
        PI * r_cyl * r_cyl * (height - r_cyl) + (2.0 / 3.0) * PI * r_cyl.powi(3);
    assert!(
        (dome_vol - expected_dome_vol).abs() < 1.0e-9,
        "cylinder dome volume {dome_vol:.12} vs expected {expected_dome_vol:.12}"
    );
    let dome_poly = dome_shell.robust_triangulation(0.05).to_polygon();
    assert_eq!(
        watertight_counts(&dome_poly),
        (0, 0, 0),
        "cylinder dome not watertight"
    );
    assert_eq!(
        count_self_intersections(&dome_poly),
        0,
        "cylinder dome has SI"
    );

    // Case 3: overflow radius > R fails closed.
    let (mut bad_shell, bad_edges) = build_cylinder_shell(r_cyl, height);
    let err = fillet_edges_generic(
        &mut bad_shell,
        &bad_edges,
        Some(&FilletOptions::constant(r_cyl + 1.0)),
    );
    assert!(
        matches!(err, Err(FilletError::DegenerateEdge)),
        "oversized cylinder rim fillet must fail closed, got {err:?}"
    );
}

fn build_box_shell(lx: f64, ly: f64, lz: f64) -> (Shell, Vec<Edge>) {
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

fn build_plate_with_through_hole(half_size: f64, height: f64, hole_r: f64) -> (Shell, Vec<Edge>) {
    let p = [
        Point3::new(-half_size, -half_size, height),
        Point3::new(half_size, -half_size, height),
        Point3::new(half_size, half_size, height),
        Point3::new(-half_size, half_size, height),
        Point3::new(-half_size, -half_size, 0.0),
        Point3::new(half_size, -half_size, 0.0),
        Point3::new(half_size, half_size, 0.0),
        Point3::new(-half_size, half_size, 0.0),
    ];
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
            .find_map(|edge| {
                if edge.front() == &v[a] && edge.back() == &v[b] {
                    Some(edge.clone())
                } else if edge.back() == &v[a] && edge.front() == &v[b] {
                    Some(edge.inverse())
                } else {
                    None
                }
            })
            .expect("plate edge exists")
    };
    let plane_surf = |i: usize, j: usize, k: usize, l: usize| {
        let kv = KnotVector::bezier_knot(1);
        NurbsSurface::from(BsplineSurface::new(
            (kv.clone(), kv),
            vec![vec![p[i], p[l]], vec![p[j], p[k]]],
        ))
    };

    // Inward-facing hole cylinder: u=0 at z=0, u=1 at z=height -> du = +Z -> du x dv = -e_r (inward).
    let hole_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(|q| {
        let a0 = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
        let a1 = a0 + FRAC_PI_2;
        let am = 0.5 * (a0 + a1);
        let d0 = Vector3::new(a0.cos(), a0.sin(), 0.0);
        let dm = Vector3::new(am.cos(), am.sin(), 0.0) * SQRT_2;
        let d1 = Vector3::new(a1.cos(), a1.sin(), 0.0);
        let ring = |z: f64| -> Vec<Vector4> {
            let c = Point3::new(0.0, 0.0, z);
            [
                (c + d0 * hole_r, 1.0),
                (c + dm * hole_r, FRAC_1_SQRT_2),
                (c + d1 * hole_r, 1.0),
            ]
            .into_iter()
            .map(|(pt, w)| Vector4::new(pt.x * w, pt.y * w, pt.z * w, w))
            .collect()
        };
        NurbsSurface::new(BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
            vec![ring(0.0), ring(height)],
        ))
    });
    let ring_verts = |z: f64| -> [Vertex; 4] {
        std::array::from_fn(|q| {
            let a = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
            Vertex::new(Point3::new(hole_r * a.cos(), hole_r * a.sin(), z))
        })
    };
    let vh_b = ring_verts(0.0);
    let vh_t = ring_verts(height);
    let bot_hole: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vh_b[q],
            &vh_b[(q + 1) % 4],
            TestCurve::Nurbs(hole_surfs[q].curve_v(0)),
        )
    });
    let top_hole: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vh_t[q],
            &vh_t[(q + 1) % 4],
            TestCurve::Nurbs(hole_surfs[q].curve_v(1)),
        )
    });
    let hole_seams: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vh_b[q],
            &vh_t[q],
            TestCurve::Nurbs(hole_surfs[q].curve_u(0)),
        )
    });

    let wire_from = |idx: [usize; 4]| -> Wire {
        idx.into_iter()
            .circular_tuple_windows()
            .map(|(a, b)| find_box_edge(a, b))
            .collect()
    };

    let top_face = Face::new(
        vec![
            wire_from([0, 1, 2, 3]),
            Wire::from(vec![
                top_hole[3].inverse(),
                top_hole[2].inverse(),
                top_hole[1].inverse(),
                top_hole[0].inverse(),
            ]),
        ],
        plane_surf(0, 1, 2, 3),
    );
    let bot_face = Face::new(
        vec![
            wire_from([5, 4, 7, 6]),
            Wire::from(vec![
                bot_hole[0].clone(),
                bot_hole[1].clone(),
                bot_hole[2].clone(),
                bot_hole[3].clone(),
            ]),
        ],
        plane_surf(5, 4, 7, 6),
    );
    let mut faces = vec![
        top_face,
        Face::new(vec![wire_from([1, 0, 4, 5])], plane_surf(1, 0, 4, 5)),
        Face::new(vec![wire_from([2, 1, 5, 6])], plane_surf(2, 1, 5, 6)),
        Face::new(vec![wire_from([3, 2, 6, 7])], plane_surf(3, 2, 6, 7)),
        Face::new(vec![wire_from([0, 3, 7, 4])], plane_surf(0, 3, 7, 4)),
        bot_face,
    ];
    for q in 0..4 {
        let qn = (q + 1) % 4;
        faces.push(Face::new(
            vec![Wire::from(vec![
                hole_seams[q].clone(),
                top_hole[q].clone(),
                hole_seams[qn].inverse(),
                bot_hole[q].inverse(),
            ])],
            hole_surfs[q].clone(),
        ));
    }
    let shell: Shell = faces.into();
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    (shell, top_hole.to_vec())
}

#[test]
fn slab_half_round_and_hole_waist_fillet() {
    // Part 1: full half-round on thin slab (width = 2.0, r = 1.0 -> 2r == width).
    let (mut slab, slab_edges) = build_box_shell(10.0, 8.0, 2.0);
    // Front face y = 0 has top edge edges[0] (0->1) and bottom edge edges[8] (4->5).
    fillet_edges_generic(
        &mut slab,
        &[slab_edges[0].clone(), slab_edges[8].clone()],
        Some(&FilletOptions::constant(1.0)),
    )
    .expect("slab full half-round fillet");
    assert_eq!(slab.shell_condition(), ShellCondition::Closed);
    let slab_poly = slab.robust_triangulation(0.05).to_polygon();
    assert_eq!(
        watertight_counts(&slab_poly),
        (0, 0, 0),
        "slab half-round not watertight"
    );
    assert_eq!(
        count_self_intersections(&slab_poly),
        0,
        "slab half-round has SI"
    );

    // Part 2: hole waist rim fillet on planar plate with through-hole.
    let (mut plate, hole_edges) = build_plate_with_through_hole(8.0, 4.0, 2.0);
    fillet_edges_generic(&mut plate, &hole_edges, Some(&FilletOptions::constant(0.8)))
        .expect("hole waist rim fillet");
    assert_eq!(plate.shell_condition(), ShellCondition::Closed);
    let plate_poly = plate.robust_triangulation(0.05).to_polygon();
    assert_eq!(
        watertight_counts(&plate_poly),
        (0, 0, 0),
        "hole waist not watertight"
    );
    assert_eq!(
        count_self_intersections(&plate_poly),
        0,
        "hole waist has SI"
    );
}

/// Builds a closed Steinmetz tee solid: main cylinder of radius `r_main` along Z
/// (`z in [-half_h, half_h]`) intersected by a branch cylinder of radius `r_branch < r_main`
/// along `+X` (`x in [x_saddle, branch_len]`).
fn build_steinmetz_tee_shell(
    r_main: f64,
    half_h: f64,
    r_branch: f64,
    branch_len: f64,
) -> (Shell, Vec<Edge>) {
    // Build the main cylinder as 4 quadrants around Z; the +X quadrant (`phi in [-pi/4, pi/4]`)
    // contains the inner saddle hole wire!
    let build_main_quad = |q: usize| -> NurbsSurface<Vector4> {
        let a0 = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
        let a1 = a0 + FRAC_PI_2;
        let am = 0.5 * (a0 + a1);
        let d0 = Vector3::new(a0.cos(), a0.sin(), 0.0);
        let dm = Vector3::new(am.cos(), am.sin(), 0.0) * SQRT_2;
        let d1 = Vector3::new(a1.cos(), a1.sin(), 0.0);
        let ring = |z: f64| -> Vec<Vector4> {
            let c = Point3::new(0.0, 0.0, z);
            [
                (c + d0 * r_main, 1.0),
                (c + dm * r_main, FRAC_1_SQRT_2),
                (c + d1 * r_main, 1.0),
            ]
            .into_iter()
            .map(|(pt, w)| Vector4::new(pt.x * w, pt.y * w, pt.z * w, w))
            .collect()
        };
        NurbsSurface::new(BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
            vec![ring(half_h), ring(-half_h)],
        ))
    };
    let build_disk_z = |r: f64, z: f64, outward_z: f64| -> NurbsSurface<Vector4> {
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
                        Vector4::new(x * w, y * w, z * w, w)
                    })
                    .collect()
            })
            .collect();
        if outward_z > 0.0 {
            let mut tr = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    tr[j][i] = rows[i][j];
                }
            }
            rows = tr;
        }
        let kv = KnotVector::bezier_knot(2);
        NurbsSurface::new(BsplineSurface::new((kv.clone(), kv), rows))
    };

    let main_surfs: [NurbsSurface<Vector4>; 4] = std::array::from_fn(build_main_quad);
    let main_ring_verts = |z: f64| -> [Vertex; 4] {
        std::array::from_fn(|q| {
            let a = -FRAC_PI_4 + (q as f64) * FRAC_PI_2;
            Vertex::new(Point3::new(r_main * a.cos(), r_main * a.sin(), z))
        })
    };
    let vm_t = main_ring_verts(half_h);
    let vm_b = main_ring_verts(-half_h);
    let m_top: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vm_t[q],
            &vm_t[(q + 1) % 4],
            TestCurve::Nurbs(main_surfs[q].curve_v(0)),
        )
    });
    let m_bot: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vm_b[q],
            &vm_b[(q + 1) % 4],
            TestCurve::Nurbs(main_surfs[q].curve_v(1)),
        )
    });
    let m_seams: [Edge; 4] = std::array::from_fn(|q| {
        Edge::new(
            &vm_t[q],
            &vm_b[q],
            TestCurve::Nurbs(main_surfs[q].curve_u(0)),
        )
    });

    // Build branch cylinder (4 quadrants around +X, from x_cap = branch_len to saddle curve).
    const N_SAMP: usize = 8;
    let quad_starts = [-FRAC_PI_4, FRAC_PI_4, 3.0 * FRAC_PI_4, 5.0 * FRAC_PI_4];
    let saddle_pt = |th: f64| -> Point3 {
        let y = r_branch * th.cos();
        let z = r_branch * th.sin();
        let x = (r_main * r_main - y * y).max(0.0).sqrt();
        Point3::new(x, y, z)
    };
    let vb_cap: [Vertex; 4] = std::array::from_fn(|q| {
        let th = quad_starts[q];
        Vertex::new(Point3::new(
            branch_len,
            r_branch * th.cos(),
            r_branch * th.sin(),
        ))
    });
    let vb_sad: [Vertex; 4] = std::array::from_fn(|q| Vertex::new(saddle_pt(quad_starts[q])));

    let mut b_surfs: Vec<NurbsSurface<Vector4>> = Vec::with_capacity(4);
    let mut b_cap_edges: Vec<Edge> = Vec::with_capacity(4);
    let mut b_sad_edges: Vec<Edge> = Vec::with_capacity(4);
    let mut b_seams: Vec<Edge> = Vec::with_capacity(4);
    let x_min_sad = (r_main * r_main - r_branch * r_branch).max(0.0).sqrt() - 0.5;
    for q in 0..4 {
        let th0 = quad_starts[q];
        let th1 = th0 + FRAC_PI_2;
        let thm = 0.5 * (th0 + th1);
        let d0 = Vector3::new(0.0, th0.cos(), th0.sin());
        let dm = Vector3::new(0.0, thm.cos(), thm.sin()) * SQRT_2;
        let d1 = Vector3::new(0.0, th1.cos(), th1.sin());
        let ring = |x: f64| -> Vec<Vector4> {
            let c = Point3::new(x, 0.0, 0.0);
            [
                (c + d0 * r_branch, 1.0),
                (c + dm * r_branch, FRAC_1_SQRT_2),
                (c + d1 * r_branch, 1.0),
            ]
            .into_iter()
            .map(|(pt, w)| Vector4::new(pt.x * w, pt.y * w, pt.z * w, w))
            .collect()
        };
        let surf = NurbsSurface::new(BsplineSurface::new(
            (KnotVector::bezier_knot(1), KnotVector::bezier_knot(2)),
            vec![ring(branch_len), ring(x_min_sad)],
        ));
        let mut r_sad = Vec::with_capacity(N_SAMP + 1);
        for s in 0..=N_SAMP {
            let th = th0 + FRAC_PI_2 * (s as f64 / N_SAMP as f64);
            let ps = saddle_pt(th);
            r_sad.push(Vector4::new(ps.x, ps.y, ps.z, 1.0));
        }
        let sad_curve = NurbsCurve::new(BsplineCurve::new(
            KnotVector::uniform_knot(1, N_SAMP),
            r_sad,
        ));
        let qn = (q + 1) % 4;
        b_cap_edges.push(Edge::new(
            &vb_cap[q],
            &vb_cap[qn],
            TestCurve::Nurbs(surf.curve_v(0)),
        ));
        b_sad_edges.push(Edge::new(
            &vb_sad[q],
            &vb_sad[qn],
            TestCurve::Nurbs(sad_curve),
        ));
        let seam_curve = NurbsCurve::new(BsplineCurve::new(
            KnotVector::bezier_knot(1),
            vec![
                Vector4::new(
                    vb_cap[q].point().x,
                    vb_cap[q].point().y,
                    vb_cap[q].point().z,
                    1.0,
                ),
                Vector4::new(
                    vb_sad[q].point().x,
                    vb_sad[q].point().y,
                    vb_sad[q].point().z,
                    1.0,
                ),
            ],
        ));
        b_seams.push(Edge::new(
            &vb_cap[q],
            &vb_sad[q],
            TestCurve::Nurbs(seam_curve),
        ));
        b_surfs.push(surf);
    }

    // Branch end cap at x = branch_len (normal +X).
    let b_cap_surf = {
        let c = r_branch * FRAC_1_SQRT_2;
        let s = r_branch * SQRT_2;
        let we = FRAC_1_SQRT_2;
        let raw: [[(f64, f64, f64); 3]; 3] = [
            [(c, -c, 1.0), (s, 0.0, we), (c, c, 1.0)],
            [(0.0, -s, we), (0.0, 0.0, 1.0), (0.0, s, we)],
            [(-c, -c, 1.0), (-s, 0.0, we), (-c, c, 1.0)],
        ];
        // Map (y, z) -> (branch_len, y, z) transposed so du x dv = +X.
        let mut rows = vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let (y, z, w) = raw[i][j];
                rows[j][i] = Vector4::new(branch_len * w, y * w, z * w, w);
            }
        }
        let kv = KnotVector::bezier_knot(2);
        NurbsSurface::new(BsplineSurface::new((kv.clone(), kv), rows))
    };

    let mut faces: Vec<Face> = Vec::with_capacity(11);
    for q in 0..4 {
        let qn = (q + 1) % 4;
        let outer = Wire::from(vec![
            m_seams[q].clone(),
            m_bot[q].clone(),
            m_seams[qn].inverse(),
            m_top[q].inverse(),
        ]);
        if q == 0 {
            // +X quadrant carries the inner saddle hole wire (CW around +X = b_sad_edges.inverse()).
            let hole = Wire::from(vec![
                b_sad_edges[3].inverse(),
                b_sad_edges[2].inverse(),
                b_sad_edges[1].inverse(),
                b_sad_edges[0].inverse(),
            ]);
            faces.push(Face::new(vec![outer, hole], main_surfs[q].clone()));
        } else {
            faces.push(Face::new(vec![outer], main_surfs[q].clone()));
        }
    }
    faces.push(Face::new(
        vec![Wire::from(vec![
            m_top[0].clone(),
            m_top[1].clone(),
            m_top[2].clone(),
            m_top[3].clone(),
        ])],
        build_disk_z(r_main, half_h, 1.0),
    ));
    faces.push(Face::new(
        vec![Wire::from(vec![
            m_bot[3].inverse(),
            m_bot[2].inverse(),
            m_bot[1].inverse(),
            m_bot[0].inverse(),
        ])],
        build_disk_z(r_main, -half_h, -1.0),
    ));
    for q in 0..4 {
        let qn = (q + 1) % 4;
        faces.push(Face::new(
            vec![Wire::from(vec![
                b_seams[q].clone(),
                b_sad_edges[q].clone(),
                b_seams[qn].inverse(),
                b_cap_edges[q].inverse(),
            ])],
            b_surfs[q].clone(),
        ));
    }
    faces.push(Face::new(
        vec![Wire::from(vec![
            b_cap_edges[0].clone(),
            b_cap_edges[1].clone(),
            b_cap_edges[2].clone(),
            b_cap_edges[3].clone(),
        ])],
        b_cap_surf,
    ));
    let shell: Shell = faces.into();
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    (shell, b_sad_edges)
}

#[test]
fn fillet_steinmetz_tee_and_lshape_mixed() {
    // Part 1: Steinmetz tee (R_main = 5.0, R_branch = 2.0, fillet r = 0.5).
    let (mut tee, saddle_edges) = build_steinmetz_tee_shell(5.0, 8.0, 2.0, 9.0);
    fillet_edges_generic(&mut tee, &saddle_edges, Some(&FilletOptions::constant(0.5)))
        .expect("steinmetz tee fillet");
    assert_eq!(tee.shell_condition(), ShellCondition::Closed);
    let tee_poly = tee.robust_triangulation(0.05).to_polygon();
    assert_eq!(
        watertight_counts(&tee_poly),
        (0, 0, 0),
        "steinmetz tee not watertight"
    );
    assert_eq!(
        count_self_intersections(&tee_poly),
        0,
        "steinmetz tee has SI"
    );

    // Part 2: L-shape mixed convex-concave corner.
    let mut shell = build_lshape_shell();
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    let corner = Point3::new(10.0, 10.0, 10.0);
    let mut corner_edges: Vec<Edge> = Vec::new();
    for edge in shell.edge_iter() {
        if corner_edges.iter().any(|e| e.id() == edge.id()) {
            continue;
        }
        let (f, b) = edge.ends();
        if (f.point() - corner).magnitude() < 1.0e-9 || (b.point() - corner).magnitude() < 1.0e-9 {
            corner_edges.push(edge);
        }
    }
    assert_eq!(corner_edges.len(), 3);
    fillet_mixed_convex_concave_corner(&mut shell, &corner_edges, 1.0)
        .expect("mixed convex-concave L-shape corner blend");
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);

    let poly = shell.robust_triangulation(0.05).to_polygon();
    let (open, nm, inv) = watertight_counts(&poly);
    assert_eq!(
        (open, nm, inv),
        (0, 0, 0),
        "L-shape mixed corner not watertight: ({open}, {nm}, {inv})"
    );
    let si = count_self_intersections(&poly);
    assert_eq!(
        si, 0,
        "L-shape mixed corner has {si} self-intersecting triangle pairs"
    );
}

#[test]
fn curved_fillet_parallel_bit_exact() {
    let run_once = || -> (u64, u64, u64, u64) {
        let (mut cyl, cyl_edges) = build_cylinder_shell(5.0, 10.0);
        fillet_edges_generic(&mut cyl, &cyl_edges, Some(&FilletOptions::constant(1.5)))
            .expect("cylinder rim");
        let (cv, ca) = exact_nurbs_shell_volume_and_area(&cyl);

        let (solid, rim_edges) = build_cone_sphere_sector_solid();
        let ch = chamfer_edges(
            &solid,
            &rim_edges,
            ChamferSpec::DistanceAngle {
                distance: 2.0,
                angle_rad: FRAC_PI_4,
            },
        )
        .expect("cone-sphere chamfer");
        let (chv, cha) = exact_nurbs_shell_volume_and_area(&ch.boundaries()[0]);
        (cv.to_bits(), ca.to_bits(), chv.to_bits(), cha.to_bits())
    };

    let single = run_once();
    let handles: Vec<_> = (0..4).map(|_| std::thread::spawn(run_once)).collect();
    for h in handles {
        let res = h.join().expect("worker thread");
        assert_eq!(
            res, single,
            "curved fillet/chamfer must be bit-exact across threads"
        );
    }
}

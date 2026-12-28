//! Stage 2G-A2 regression tests for 12-edge fillet performance, chained-fillet
//! geometry invariants, and fail-closed sealing of the public fillet API.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

use itertools::Itertools;
use truck_craft_fillet::{
    FilletError, FilletIntersectionCurve, FilletOptions, ParameterCurveLinear,
    fillet_edges_with_options,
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

fn off_axis_se3(angle_rad: f64, shift: Vector3) -> Matrix4 {
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    Matrix4::from_translation(shift) * Matrix4::from_axis_angle(axis, Rad(angle_rad))
}

fn transform_point(m: Matrix4, p: Point3) -> Point3 {
    let h = m * p.to_homogeneous();
    Point3::new(h.x / h.w, h.y / h.w, h.z / h.w)
}

fn build_box_shell_se3(lx: f64, ly: f64, lz: f64, pose: Matrix4) -> (Shell, Vec<Edge>) {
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
    faces.push(Face::new(
        vec![Wire::from(vec![
            bot_edges[3].inverse(),
            bot_edges[2].inverse(),
            bot_edges[1].inverse(),
            bot_edges[0].inverse(),
        ])],
        TestSurface::Plane(Plane::new(bot_p[0], bot_p[3], bot_p[1])),
    ));
    faces.push(Face::new(
        vec![Wire::from(vec![
            top_edges[0].clone(),
            top_edges[1].clone(),
            top_edges[2].clone(),
            top_edges[3].clone(),
        ])],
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
    (Shell::from(faces), side_edges.to_vec())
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

fn rounded_box_volume(extent: f64, radius: f64) -> f64 {
    let inner = extent - 2.0 * radius;
    inner.powi(3)
        + 6.0 * inner.powi(2) * radius
        + 3.0 * inner * PI * radius * radius
        + 4.0 / 3.0 * PI * radius.powi(3)
}

fn assert_clean_shell(shell: &Shell, tolerance: f64, label: &str) -> f64 {
    assert_eq!(
        shell.shell_condition(),
        ShellCondition::Closed,
        "{label}: shell must be closed"
    );
    assert!(
        shell.is_geometric_consistent(),
        "{label}: shell must be geometrically consistent"
    );
    let polygon = shell.robust_triangulation(tolerance).to_polygon();
    let counts = watertight_counts(&polygon, 1.0e4 / tolerance.max(1.0e-6));
    assert_eq!(counts, (0, 0, 0), "{label}: mesh counts={counts:?}");
    let volume = polygon.volume();
    assert!(
        volume.is_finite() && volume > 0.0,
        "{label}: non-positive volume {volume}"
    );
    volume
}

/// WHAT: Fillets all 12 edges of a box at three convex radii across canonical,
/// rotated/translated SE(3), and `0.01x`/`1x`/`100x` scaled placements.
/// WHY: Guards the performance budget and clean topology of the all-12 corner
/// blend family under every orientation and scale.
/// ROOT CAUSE: The 2G-2b vertex-blend dispatch and conversion path must avoid
/// repeated work and must not leak open or inconsistent shells.
/// INVARIANT: Each release fillet completes in under five seconds, stays
/// closed and geometrically consistent with a `0/0/0` watertight mesh, matches
/// the rounded-box analytic volume, and scales as `V(s)/s^3`.
/// GENERALIZATION: GENERAL (radius, SE(3) pose, and uniform scale invariant).
#[test]
fn fillet_box_12_edges_generalized_3axis_perf_and_clean() {
    let extent = 10.0_f64;
    let canonical_volumes = [0.5_f64, 1.0, 1.8].map(|radius| {
        let (mut shell, edges) = build_box_shell_se3(extent, extent, extent, Matrix4::identity());
        let edge_ids: Vec<_> = edges.iter().map(Edge::id).collect();
        let options = FilletOptions::constant(radius);
        let started = Instant::now();
        fillet_edges_with_options(&mut shell, &edges, &options)
            .unwrap_or_else(|error| panic!("canonical radius {radius}: {error}"));
        let elapsed = started.elapsed();
        assert!(
            elapsed.as_secs_f64() < 5.0,
            "canonical radius {radius}: took {elapsed:?}"
        );
        assert_eq!(edge_ids.len(), 12);
        let volume = assert_clean_shell(&shell, 0.01, &format!("canonical radius {radius}"));
        let expected = rounded_box_volume(extent, radius);
        let residual = (volume - expected).abs() / expected;
        assert!(
            residual < 2.0e-3,
            "canonical radius {radius}: volume {volume} vs {expected} ({residual:e})"
        );
        volume
    });

    let pose = off_axis_se3(0.73, Vector3::new(3.5, -2.25, 7.5));
    let (mut moved_shell, moved_edges) = build_box_shell_se3(extent, extent, extent, pose);
    let started = Instant::now();
    fillet_edges_with_options(
        &mut moved_shell,
        &moved_edges,
        &FilletOptions::constant(1.0),
    )
    .expect("SE(3) all-12 fillet");
    let elapsed = started.elapsed();
    assert!(elapsed.as_secs_f64() < 5.0, "SE(3): took {elapsed:?}");
    let moved_volume = assert_clean_shell(&moved_shell, 0.01, "SE(3) radius 1.0");
    let canonical = canonical_volumes[1];
    let residual = (moved_volume - canonical).abs() / canonical;
    assert!(
        residual <= 1.0e-6,
        "SE(3) volume {moved_volume} vs canonical {canonical} ({residual:e})"
    );

    for scale in [0.01_f64, 100.0] {
        let (mut scaled_shell, scaled_edges) = build_box_shell_se3(
            extent * scale,
            extent * scale,
            extent * scale,
            Matrix4::identity(),
        );
        let started = Instant::now();
        fillet_edges_with_options(
            &mut scaled_shell,
            &scaled_edges,
            &FilletOptions::constant(scale),
        )
        .unwrap_or_else(|error| panic!("scale {scale}: {error}"));
        let elapsed = started.elapsed();
        assert!(
            elapsed.as_secs_f64() < 5.0,
            "scale {scale}: took {elapsed:?}"
        );
        let volume = assert_clean_shell(&scaled_shell, 0.01 * scale, &format!("scale {scale}"));
        let normalized = volume / scale.powi(3);
        let residual = (normalized - canonical).abs() / canonical;
        assert!(
            residual <= 1.0e-5,
            "scale {scale}: V/s^3 {normalized} vs {canonical} ({residual:e})"
        );
    }
}

/// WHAT: Runs a three-stage chained convex fillet on a box and attempts a
/// non-planar twisted-loft edge fillet through the public options entry point.
/// WHY: Guards the public fillet exit against silent-wrong open, non-manifold,
/// or geometrically inconsistent shells while preserving successful chains.
/// ROOT CAUSE: Early-return vertex-blend and chained paths in 2G-2b could
/// bypass post-fillet shell validation and leak inconsistent results.
/// INVARIANT: Every `Ok` result is closed, manifold, geometrically consistent,
/// watertight `(0,0,0)`, and strictly reduces convex volume; the twisted edge
/// either succeeds cleanly or fails with a typed `Err`, never a silent wrong.
/// GENERALIZATION: GENERAL (applies to all closed-shell fillet API callers).
#[test]
fn chained_and_twisted_fillet_seals_silent_wrong() {
    let extent = 20.0_f64;
    let (mut shell, edges) = build_box_shell_se3(extent, extent, extent, Matrix4::identity());
    let mut previous_volume = assert_clean_shell(&shell, 0.05, "initial box");

    let mut upright_edges = Vec::new();
    for edge in &edges {
        let (a, b) = edge.ends();
        if (a.point().x - extent).abs() < 1.0e-6
            && (b.point().x - extent).abs() < 1.0e-6
            && (a.point().y - b.point().y).abs() < 1.0e-6
        {
            upright_edges.push(edge.clone());
        }
    }
    upright_edges.sort_by_key(|edge| edge.front().point().y.to_bits());
    assert!(upright_edges.len() >= 2, "expected two upright box edges");
    for (stage, edge) in upright_edges.iter().take(2).enumerate() {
        let options = FilletOptions::constant(1.3).with_allow_curve_approximation(true);
        let target = shell
            .edge_iter()
            .find(|candidate| {
                let (a, b) = (candidate.front().point(), candidate.back().point());
                let (ea, eb) = (edge.front().point(), edge.back().point());
                a.near(&ea) && b.near(&eb) || a.near(&eb) && b.near(&ea)
            })
            .unwrap_or_else(|| panic!("stage {stage}: upright edge missing"))
            .clone();
        fillet_edges_with_options(&mut shell, &[target], &options)
            .unwrap_or_else(|error| panic!("stage {stage}: {error}"));
        let volume = assert_clean_shell(&shell, 0.05, &format!("chain stage {stage}"));
        assert!(
            volume < previous_volume,
            "stage {stage}: volume {volume} did not decrease from {previous_volume}"
        );
        previous_volume = volume;
    }

    let top_edges: Vec<Edge> = shell
        .edge_iter()
        .filter(|edge| {
            (edge.front().point().z - extent).abs() < 1.0e-6
                && (edge.back().point().z - extent).abs() < 1.0e-6
        })
        .collect();
    let options = FilletOptions::constant(1.0)
        .with_allow_curve_approximation(true)
        .with_allow_vertex_blends(true);
    fillet_edges_with_options(&mut shell, &top_edges, &options).expect("stage 3 top loop");
    let final_volume = assert_clean_shell(&shell, 0.05, "chain stage 3");
    assert!(
        final_volume < previous_volume,
        "stage 3: volume {final_volume} did not decrease from {previous_volume}"
    );

    let (mut twisted, side_edges) =
        build_twisted_tower_se3(40.0, 100.0, 45.0_f64.to_radians(), Matrix4::identity());
    let initial = assert_clean_shell(&twisted, 0.1, "twisted tower");
    let options = FilletOptions::constant(1.5).with_allow_curve_approximation(true);
    match fillet_edges_with_options(&mut twisted, &[side_edges[0].clone()], &options) {
        Ok(()) => {
            let volume = assert_clean_shell(&twisted, 0.1, "twisted fillet");
            assert!(
                volume > 0.0 && volume < initial,
                "twisted fillet volume {volume} must be in (0, {initial})"
            );
        }
        Err(
            FilletError::GeometryFailed { .. }
            | FilletError::VertexBlendUnsupported
            | FilletError::UnsupportedGeometry { .. }
            | FilletError::FilletSurfaceComputationFailed,
        ) => {}
        Err(other) => panic!("twisted fillet returned unexpected error: {other}"),
    }
}

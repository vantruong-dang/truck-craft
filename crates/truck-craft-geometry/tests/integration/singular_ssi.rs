//! Tests for exact 2x2 determinants, Hessian singular branching, analytic
//! singular fast-paths, small closed loop detection, and SSI budgets.

use std::f64::consts::TAU;
use truck_craft_geometry::analytic_ssi::{
    CanonicalSurface, Cone, Cylinder, intersect_canonical_topology,
};
use truck_craft_geometry::nurbs_ssi::{
    HessianKind, analyze_hessian, converge_singular_point, det2x2_exact, detect_small_closed_loop,
    extract_singular_graph, solve_saddle_directions,
};
use truck_craft_geometry::prelude::*;

fn cylinder_on_axis(origin: Point3, axis: Vector3, radius: f64) -> CanonicalSurface {
    CanonicalSurface::Cylinder(Cylinder::new(origin, axis, radius).expect("valid cylinder"))
}

fn rotate_vec(v: Vector3, axis: Vector3, angle: f64) -> Vector3 {
    let k = axis.normalize();
    let (s, c) = angle.sin_cos();
    v * c + k.cross(v) * s + k * (k.dot(v) * (1.0 - c))
}

#[test]
fn exact_det_and_saddle_directions_no_cancellation() {
    // Exact dyadic rationals where naive f64 cancels: (1 + 2^-26)(1 - 2^-26) - 1 == -2^-52.
    let eps = 2.0_f64.powi(-26);
    let a = 1.0_f64 + eps;
    let d = 1.0_f64 - eps;
    let b = 1.0_f64;
    let det = det2x2_exact(a, b, b, d);
    let expected = -(eps * eps);
    assert!(det < 0.0, "exact det must be negative, got {det:e}");
    assert!(
        (det - expected).abs() < 1.0e-30,
        "exact det {det:e} expected {expected:e}"
    );

    // Saddle directions satisfy d^T H d == 0 across various symmetric forms.
    for (h_uu, h_uv, h_vv) in [
        (1.0_f64, 0.0_f64, -1.0_f64),
        (0.0, 2.5, 0.0),
        (3.0, 1.5, -2.0),
        (-4.0, 0.5, 1.0),
        (2.0, 10.0, -3.0),
    ] {
        let dirs = solve_saddle_directions(h_uu, h_uv, h_vv).expect("saddle directions");
        for d in dirs {
            let norm = (d[0] * d[0] + d[1] * d[1]).sqrt();
            assert!((norm - 1.0).abs() < 1.0e-14);
            let q = h_uu * d[0] * d[0] + 2.0 * h_uv * d[0] * d[1] + h_vv * d[1] * d[1];
            let scale = h_uu.abs() + h_uv.abs() + h_vv.abs();
            assert!(
                q.abs() <= 1.0e-13 * scale,
                "residual {q:e} for ({h_uu}, {h_uv}, {h_vv})"
            );
        }
    }

    // Elliptic and parabolic Hessians return None.
    assert!(solve_saddle_directions(1.0, 0.0, 1.0).is_none());
    assert!(solve_saddle_directions(1.0, 1.0, 1.0).is_none());
}

#[test]
fn hessian_saddle_and_analytic_fast_path_steinmetz_and_oblique() {
    let r = 5.0;
    // Perpendicular Steinmetz cylinders.
    let cx = cylinder_on_axis(Point3::origin(), Vector3::unit_x(), r);
    let cy = cylinder_on_axis(Point3::origin(), Vector3::unit_y(), r);
    let topo = intersect_canonical_topology(cx, cy).expect("steinmetz topology");
    match topo {
        SsiTopology::SingularGraph {
            singular_nodes,
            branches,
        } => {
            assert_eq!(singular_nodes.len(), 2);
            assert_eq!(branches.len(), 2);
        }
        other => panic!("expected SingularGraph, got {other:?}"),
    }

    // Oblique 53-degree cylinders rotated arbitrarily in 3D.
    let angle = 53.0_f64.to_radians();
    let rot_axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    let rot_angle = 0.71_f64;
    let axis_a = rotate_vec(Vector3::unit_x(), rot_axis, rot_angle);
    let axis_b = rotate_vec(
        Vector3::new(angle.cos(), angle.sin(), 0.0),
        rot_axis,
        rot_angle,
    );
    let center = Point3::new(1.5, -2.0, 0.75);
    let oa = cylinder_on_axis(center, axis_a, 3.0);
    let ob = cylinder_on_axis(center, axis_b, 3.0);
    let topo = intersect_canonical_topology(oa, ob).expect("oblique crossed topology");
    match topo {
        SsiTopology::SingularGraph {
            singular_nodes,
            branches,
        } => {
            assert_eq!(singular_nodes.len(), 2);
            assert_eq!(branches.len(), 2);
        }
        other => panic!("expected SingularGraph, got {other:?}"),
    }

    // Generic SurfaceJet2 Hessian classification at a Steinmetz node (0, r, 0).
    let state = [
        3.0 * std::f64::consts::FRAC_PI_2,
        0.0,
        std::f64::consts::FRAC_PI_2,
        0.0,
    ];
    let c1 =
        CanonicalSurface::Cylinder(Cylinder::new(Point3::origin(), Vector3::unit_z(), r).unwrap());
    let c2 =
        CanonicalSurface::Cylinder(Cylinder::new(Point3::origin(), Vector3::unit_x(), r).unwrap());
    let j1 = c1.eval_jet2(state[0], state[1]).expect("infallible");
    let d1 = SurfaceDomain::new(0.0, TAU, -10.0, 10.0).expect("domain");
    let d2 = SurfaceDomain::new(0.0, TAU, -10.0, 10.0).expect("domain");
    let pt = converge_singular_point(&c1, d1, &c2, d2, state, 1.0e-9, 32)
        .expect("no error")
        .expect("converged singular point");
    let analysis = analyze_hessian(&c1, &c2, [pt.uv_a.x, pt.uv_a.y, pt.uv_b.x, pt.uv_b.y], r)
        .expect("no error")
        .expect("hessian analysis");
    let _ = j1;
    assert!(
        matches!(analysis.kind, HessianKind::Saddle { .. }),
        "expected Saddle Hessian at Steinmetz node, got {:?}",
        analysis.kind
    );
}

#[test]
fn analytic_viviani_and_cone_sphere_singular_topology() {
    // Rotated Viviani cylinder-sphere.
    let rot_axis = Vector3::new(0.3, -0.7, 0.6).normalize();
    let cyl_axis = rotate_vec(Vector3::unit_z(), rot_axis, 0.5);
    let perp = rotate_vec(Vector3::unit_x(), rot_axis, 0.5);
    let sphere = CanonicalSurface::Sphere(Sphere::new(Point3::origin(), 10.0));
    let cyl = cylinder_on_axis(Point3::origin() + perp * 5.0, cyl_axis, 5.0);
    let topo = intersect_canonical_topology(sphere, cyl).expect("viviani topology");
    match topo {
        SsiTopology::SingularGraph {
            singular_nodes,
            branches,
        } => {
            assert_eq!(singular_nodes.len(), 1);
            assert_eq!(branches.len(), 1);
            assert!(branches[0].closed);
        }
        other => panic!("expected SingularGraph, got {other:?}"),
    }

    // Coaxial tangent cone-sphere (ice cream cone).
    let cone = CanonicalSurface::Cone(
        Cone::new(
            Point3::new(0.0, 0.0, -25.0),
            Vector3::unit_z(),
            12.0_f64.atan2(16.0),
        )
        .expect("valid cone")
        .with_height_range((0.0, 16.0)),
    );
    let ball = CanonicalSurface::Sphere(Sphere::new(Point3::origin(), 15.0));
    let topo = intersect_canonical_topology(cone, ball).expect("ice cream cone topology");
    match topo {
        SsiTopology::TransverseCurves(branches) => {
            assert_eq!(branches.len(), 1);
            assert!(branches[0].closed);
            for &p in &branches[0].points {
                assert!((p.z - (-9.0)).abs() < 1.0e-7);
                assert!(((p.x * p.x + p.y * p.y).sqrt() - 12.0).abs() < 1.0e-7);
            }
        }
        other => panic!("expected tangent circle branch, got {other:?}"),
    }
}

#[test]
fn paraboloid_tiny_closed_loop_has_no_spurious_isolated_point() {
    // Same construction as the paper-2 r=1e-6 small-loop probe: a NURBS
    // paraboloid meeting a horizontal plane one radius 1e-6 above its minimum.
    // The near-tangent center lies within acceptance tolerance and used to be
    // reported as an extra isolated point, turning the valid closed loop into a
    // fake SingularGraph once isolated points map into SsiTopology.
    let half_width = 0.03_f64;
    let linear = [-half_width, -half_width / 3.0, half_width / 3.0, half_width];
    let square = {
        let s = half_width * half_width;
        [s, -s / 3.0, -s / 3.0, s]
    };
    let rows = (0..4)
        .map(|row| {
            (0..4)
                .map(|column| {
                    Vector4::new(
                        linear[row],
                        linear[column],
                        0.5 * (square[row] + square[column]),
                        1.0,
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let paraboloid_surface = BsplineSurface::try_new(
        (KnotVector::bezier_knot(3), KnotVector::bezier_knot(3)),
        rows,
    )
    .expect("valid paraboloid patch");
    let domain = SurfaceDomain::new(0.0, 1.0, 0.0, 1.0).expect("domain");
    let paraboloid = GeneralSurfacePatch::new(paraboloid_surface, domain).expect("general patch");
    let radius = 1.0e-6_f64;
    let height = 0.5 * radius * radius;
    let plane_rows = (0..4)
        .map(|row| {
            (0..4)
                .map(|column| Vector4::new(linear[row], linear[column], height, 1.0))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let plane_surface = BsplineSurface::try_new(
        (KnotVector::bezier_knot(3), KnotVector::bezier_knot(3)),
        plane_rows,
    )
    .expect("valid plane patch");
    let plane = GeneralSurfacePatch::new(plane_surface, domain).expect("plane patch");
    let result =
        intersect_surface_patches_with_scratch(&paraboloid, &plane, 1.0e-7, &mut SsiScratch::new())
            .expect("tiny closed loop intersects");
    assert_eq!(result.branches.len(), 1, "one closed circle branch");
    assert!(result.branches[0].closed);
    assert!(
        result.isolated_points.is_empty(),
        "near-tangent loop center must not be reported as an isolated contact: {:?}",
        result.isolated_points
    );
    let topology = SsiTopology::from_nurbs_intersection(result);
    assert!(
        matches!(topology, SsiTopology::TransverseCurves(ref branches) if branches.len() == 1),
        "tiny closed loop must stay TransverseCurves, got {topology:?}"
    );
}

#[test]
fn small_closed_loop_detection_on_elliptic_extremum() {
    let plane = Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    );
    for depth in [1.0e-4_f64, 1.0e-6_f64] {
        // Paraboloid z = x^2 + y^2 - depth intersecting z = 0 in a small circle.
        let knots = (KnotVector::bezier_knot(2), KnotVector::bezier_knot(2));
        let half = (depth.sqrt() * 3.0).max(1.0e-2);
        let cps = vec![
            vec![
                Point3::new(-half, -half, 2.0 * half * half - depth),
                Point3::new(-half, 0.0, -depth),
                Point3::new(-half, half, 2.0 * half * half - depth),
            ],
            vec![
                Point3::new(0.0, -half, -depth),
                Point3::new(0.0, 0.0, -2.0 * half * half - depth),
                Point3::new(0.0, half, -depth),
            ],
            vec![
                Point3::new(half, -half, 2.0 * half * half - depth),
                Point3::new(half, 0.0, -depth),
                Point3::new(half, half, 2.0 * half * half - depth),
            ],
        ];
        let surf = BsplineSurface::new(knots, cps);
        let d_a = SurfaceDomain::new(0.0, 1.0, 0.0, 1.0).expect("domain");
        let d_b = SurfaceDomain::new(-half * 2.0, half * 2.0, -half * 2.0, half * 2.0)
            .expect("plane domain");
        let found = detect_small_closed_loop(
            &surf,
            d_a,
            d_a,
            &plane,
            d_b,
            d_b,
            [0.5, 0.5, 0.0, 0.0],
            1.0e-9,
            SsiBudget::default(),
        )
        .expect("no error");
        let loop_curve = found.expect("must detect small closed loop");
        assert!(loop_curve.closed);
        assert!(loop_curve.points.len() >= 16);
    }
}

#[test]
fn singular_budget_fail_closed() {
    let c1 = CanonicalSurface::Cylinder(
        Cylinder::new(Point3::origin(), Vector3::unit_z(), 2.0).unwrap(),
    );
    let c2 = CanonicalSurface::Cylinder(
        Cylinder::new(Point3::origin(), Vector3::unit_x(), 2.0).unwrap(),
    );
    let domain = SurfaceDomain::new(0.0, TAU, -5.0, 5.0).expect("domain");
    let cells = [
        CellKey::new(2, 0, 0, 0, 0).expect("cell 0"),
        CellKey::new(2, 1, 0, 0, 0).expect("cell 1"),
    ];
    let budget = SsiBudget {
        max_subdivision_cells: 1,
        max_depth: 4,
        max_overlap_cells: 1,
        max_boundary_steps: 4,
    };
    let mut scratch = SsiScratch::new();
    let result = extract_singular_graph(
        &c1,
        domain,
        &c2,
        domain,
        &cells,
        1.0e-6,
        budget,
        &mut scratch,
    );
    assert_eq!(result, Err(SsiError::BudgetExceeded));
    assert!(scratch.is_empty(), "DropGuard must clear scratch on error");
}

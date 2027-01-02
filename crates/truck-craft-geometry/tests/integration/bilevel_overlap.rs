//! Tests for bilevel 4D subdivision, quantized `CellKey`, analytic overlap,
//! and budget fail-closed behavior.

use std::f64::consts::TAU;
use truck_craft_geometry::analytic_ssi::{CanonicalSurface, Cylinder};
use truck_craft_geometry::prelude::*;

#[test]
fn cell_key_quantization_roundtrip_and_parent_inverse() {
    let domain_a = SurfaceDomain::new(-3.0, 5.0, 0.25, 4.75).expect("domain a");
    let domain_b = SurfaceDomain::new(1.0, 9.0, -2.5, 2.5).expect("domain b");

    for level in 0_u8..=8 {
        let max_idx = (1_u32 << level) - 1;
        let samples = [0, max_idx / 2, max_idx];
        for &u1 in &samples {
            for &v1 in &samples {
                for &u2 in &samples {
                    for &v2 in &samples {
                        let key = CellKey::new(level, u1, v1, u2, v2).expect("valid cell key");
                        let center = key.center_params(domain_a, domain_b);
                        let located = CellKey::locate(level, center, domain_a, domain_b);
                        assert_eq!(
                            located,
                            Some(key),
                            "locate(center(k)) == k at level {level}"
                        );
                        if level < 8 {
                            let child = key.child(u1 & 1, v1 & 1, u2 & 1, v2 & 1).expect("child");
                            assert_eq!(child.parent(), Some(key));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(CellKey::root().parent(), None);
}

#[test]
fn overlap_analytic_coaxial_cylinders_and_planes() {
    let cyl_a = CanonicalSurface::Cylinder(
        Cylinder::new(Point3::origin(), Vector3::unit_z(), 2.0).expect("cyl a"),
    );
    let cyl_b = CanonicalSurface::Cylinder(
        Cylinder::new(Point3::new(0.0, 0.0, 1.0), Vector3::unit_z(), 2.0).expect("cyl b"),
    );
    let dom_a = SurfaceDomain::new(0.0, TAU, 0.0, 5.0).expect("dom a");
    let dom_b = SurfaceDomain::new(0.0, TAU, 1.0, 6.0).expect("dom b");

    assert!(are_coincident_canonical(cyl_a, cyl_b, 1.0e-12));
    let topo = try_analytic_overlap(cyl_a, dom_a, cyl_b, dom_b, 1.0e-12)
        .expect("coaxial cylinders produce analytic overlap");
    match topo {
        SsiTopology::OverlapRegions {
            boundary_loops,
            same_sense,
        } => {
            assert!(same_sense);
            assert_eq!(
                boundary_loops.len(),
                2,
                "full circle overlap has 2 cap loops"
            );
            for lp in &boundary_loops {
                assert!(lp.is_closed());
            }
        }
        other => panic!("expected OverlapRegions, got {other:?}"),
    }

    let disjoint_b = SurfaceDomain::new(0.0, TAU, 10.0, 15.0).expect("disjoint b");
    assert_eq!(
        try_analytic_overlap(cyl_a, dom_a, cyl_b, disjoint_b, 1.0e-12),
        Some(SsiTopology::Disjoint)
    );

    let plane_a = CanonicalSurface::Plane(Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    ));
    let plane_b = CanonicalSurface::Plane(Plane::new(
        Point3::origin(),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
    ));
    let pdom = SurfaceDomain::new(-2.0, 2.0, -2.0, 2.0).expect("plane domain");
    let ptopo = try_analytic_overlap(plane_a, pdom, plane_b, pdom, 1.0e-12)
        .expect("coplanar planes produce analytic overlap");
    match ptopo {
        SsiTopology::OverlapRegions {
            boundary_loops,
            same_sense,
        } => {
            assert!(!same_sense, "swapped axes invert plane normal");
            assert_eq!(boundary_loops.len(), 1);
            assert!(boundary_loops[0].is_closed());
        }
        other => panic!("expected OverlapRegions, got {other:?}"),
    }
}

fn wavy_bspline(u_lo: f64, u_hi: f64, v_lo: f64, v_hi: f64) -> BsplineSurface<Point3> {
    let knots = (
        KnotVector::from(vec![u_lo, u_lo, u_lo, u_hi, u_hi, u_hi]),
        KnotVector::from(vec![v_lo, v_lo, v_lo, v_hi, v_hi, v_hi]),
    );
    let eval_z = |u: f64, v: f64| 0.25 * u * v + 0.1 * (u - 0.5) * (u - 0.5);
    let u_pts = [u_lo, 0.5 * (u_lo + u_hi), u_hi];
    let v_pts = [v_lo, 0.5 * (v_lo + v_hi), v_hi];
    let rows = u_pts
        .iter()
        .map(|&u| {
            v_pts
                .iter()
                .map(|&v| Point3::new(u, v, eval_z(u, v)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    BsplineSurface::new(knots, rows)
}

#[test]
fn overlap_nurbs_partial_patch() {
    let s1 = wavy_bspline(0.0, 2.0, 0.0, 2.0);
    let s2 = wavy_bspline(0.0, 2.0, 0.0, 2.0);
    let dom1 = SurfaceDomain::new(0.0, 2.0, 0.0, 2.0).expect("dom1");
    let dom2 = SurfaceDomain::new(0.5, 1.5, 0.5, 1.5).expect("dom2");
    let mut scratch = SsiScratch::new();
    let result = extract_bilevel_overlap(
        &s1,
        dom1,
        &s2,
        dom2,
        1.0e-5,
        SsiBudget::default(),
        &mut scratch,
    )
    .expect("bilevel overlap succeeds");
    assert!(scratch.is_empty(), "DropGuard clears scratch on return");
    match result {
        Some(SsiTopology::OverlapRegions {
            boundary_loops,
            same_sense,
        }) => {
            assert!(same_sense);
            assert!(!boundary_loops.is_empty());
            assert!(boundary_loops.iter().all(OverlapLoop::is_closed));
        }
        other => panic!("expected OverlapRegions, got {other:?}"),
    }
}

#[test]
fn overlap_budget_fail_closed() {
    let s1 = wavy_bspline(0.0, 2.0, 0.0, 2.0);
    let s2 = wavy_bspline(0.0, 2.0, 0.0, 2.0);
    let dom = SurfaceDomain::new(0.0, 2.0, 0.0, 2.0).expect("dom");
    let mut scratch = SsiScratch::new();
    let tiny = SsiBudget {
        max_subdivision_cells: 2,
        max_depth: 10,
        max_overlap_cells: 4,
        max_boundary_steps: 10,
    };
    let err = extract_bilevel_overlap(&s1, dom, &s2, dom, 1.0e-6, tiny, &mut scratch);
    assert_eq!(err, Err(SsiError::BudgetExceeded));
    assert!(
        scratch.is_empty(),
        "DropGuard must clear scratch even on BudgetExceeded"
    );
}

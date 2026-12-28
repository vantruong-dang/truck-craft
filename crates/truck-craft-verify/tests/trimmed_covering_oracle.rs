//! Universal covering-space and trim-mesh agreement oracle tests.

use std::f64::consts::TAU;
use truck_craft_verify::trimmed_oracle::{
    Bezier2D, Containment2D, CoveringWinding, Loop2D, PeriodicDomain, Point2, TrimOracleError,
    audit_periodic_winding, audit_trim_mesh_agreement, periodic_point_containment,
    unwrap_periodic_loop,
};

fn p(u: f64, v: f64) -> Point2 {
    Point2::new(u, v)
}

fn line(start: Point2, end: Point2) -> Bezier2D {
    Bezier2D {
        ctrl: vec![start, end],
        weights: None,
    }
}

fn polygon_loop(points: &[Point2]) -> Loop2D {
    let count = points.len();
    Loop2D {
        segments: (0..count)
            .map(|index| line(points[index], points[(index + 1) % count]))
            .collect(),
    }
}

fn cylinder_domain() -> PeriodicDomain {
    PeriodicDomain::Cylindrical { u_period: TAU }
}

fn sphere_domain() -> PeriodicDomain {
    PeriodicDomain::Spherical {
        u_period: TAU,
        v_min: -1.5,
        v_max: 1.5,
    }
}

fn torus_domain() -> PeriodicDomain {
    PeriodicDomain::Toroidal {
        u_period: TAU,
        v_period: 2.0,
    }
}

fn seam_cylinder_local_loop() -> Loop2D {
    Loop2D {
        segments: vec![
            line(p(TAU - 0.4, 0.5), p(TAU, 0.5)),
            line(p(0.0, 0.5), p(0.4, 0.5)),
            line(p(0.4, 0.5), p(0.4, 1.5)),
            line(p(0.4, 1.5), p(0.0, 1.5)),
            line(p(TAU, 1.5), p(TAU - 0.4, 1.5)),
            line(p(TAU - 0.4, 1.5), p(TAU - 0.4, 0.5)),
        ],
    }
}

fn latitude_loop(v: f64, wu: i32) -> Loop2D {
    if wu > 0 {
        Loop2D {
            segments: vec![line(p(0.0, v), p(TAU, v))],
        }
    } else {
        Loop2D {
            segments: vec![line(p(TAU, v), p(0.0, v))],
        }
    }
}

fn seam_torus_local_loop() -> Loop2D {
    Loop2D {
        segments: vec![
            line(p(TAU - 0.3, 1.8), p(TAU, 1.8)),
            line(p(0.0, -0.2), p(0.3, -0.2)),
            line(p(0.3, -0.2), p(0.3, 0.2)),
            line(p(0.3, 0.2), p(0.0, 0.2)),
            line(p(TAU, 0.2), p(TAU - 0.3, 0.2)),
            line(p(TAU - 0.3, 0.2), p(TAU - 0.3, -0.2)),
        ],
    }
}

fn rectangle_loop(min_u: f64, min_v: f64, max_u: f64, max_v: f64, ccw: bool) -> Loop2D {
    if ccw {
        polygon_loop(&[
            p(min_u, min_v),
            p(max_u, min_v),
            p(max_u, max_v),
            p(min_u, max_v),
        ])
    } else {
        polygon_loop(&[
            p(min_u, min_v),
            p(min_u, max_v),
            p(max_u, max_v),
            p(max_u, min_v),
        ])
    }
}

/// WHAT: A cylindrical local hole crossing the `u = 2*pi` seam unwraps
/// continuously with zero winding and classifies points on both seam sides.
/// WHY: Trim loops on periodic faces can cross the seam, so containment must be
/// independent of which periodic copy of a coordinate is supplied.
/// ROOT CAUSE: Evaluating the wrapped loop only in the fundamental rectangle
/// misclassifies points across the seam or counts seam copies twice.
/// INVARIANT: `unwrap_periodic_loop` returns `CoveringWinding { wu: 0, wv: 0 }`
/// and all interior queries on both sides of the seam report `Inside(1)` while
/// exterior queries report `Outside`.
/// GENERALIZATION: GENERAL: applies to every contractible trim loop crossing a
/// periodic seam.
#[test]
fn seam_crossing_cylinder_loop_unwraps_and_classifies_both_sides() {
    let domain = cylinder_domain();
    let loop2d = seam_cylinder_local_loop();
    let (lifted, winding) =
        unwrap_periodic_loop(&domain, &loop2d, 1.0e-9).expect("seam-crossing loop must unwrap");
    assert_eq!(winding, CoveringWinding { wu: 0, wv: 0 });
    assert_eq!(lifted.segments.len(), loop2d.segments.len());
    assert_eq!(
        audit_periodic_winding(&domain, &loop2d, 1.0e-9),
        Ok(CoveringWinding { wu: 0, wv: 0 })
    );

    let loops = vec![loop2d];
    for inside in [
        p(6.1, 1.0),
        p(-0.183185307179586, 1.0),
        p(0.2, 1.0),
        p(0.0, 1.0),
    ] {
        assert_eq!(
            periodic_point_containment(&domain, &loops, inside, 1.0e-9),
            Ok(Containment2D::Inside(1)),
            "inside query {inside:?}"
        );
    }
    for outside in [p(5.5, 1.0), p(0.8, 1.0), p(0.2, 2.0), p(0.2, 0.1)] {
        assert_eq!(
            periodic_point_containment(&domain, &loops, outside, 1.0e-9),
            Ok(Containment2D::Outside),
            "outside query {outside:?}"
        );
    }
}

/// WHAT: Spherical polar caps with `wu = +1` and `wu = -1` and a spherical
/// band between opposite-winding latitude loops classify inside and outside.
/// WHY: Spherical trim faces may bound polar caps or equatorial bands that wind
/// once around the periodic `u` direction.
/// ROOT CAUSE: Non-contractible lifted loops are open in the covering plane and
/// cannot be passed directly to 2D winding without polar closure handling.
/// INVARIANT: Points inside each polar cap are `Inside(1)`, points in the band
/// are `Inside(1)`, and points outside the caps or band are `Outside`, including
/// on the seam coordinate `u = 0`.
/// GENERALIZATION: GENERAL: applies to every `|wu| == 1` spherical trim loop and
/// every opposite-sign latitude band.
#[test]
fn spherical_polar_caps_and_band_classify_correctly() {
    let domain = sphere_domain();
    let north_cap = latitude_loop(0.5, 1);
    assert_eq!(
        audit_periodic_winding(&domain, &north_cap, 1.0e-9),
        Ok(CoveringWinding { wu: 1, wv: 0 })
    );
    for inside in [p(0.0, 1.0), p(2.4, 1.2), p(-0.7, 0.8)] {
        assert_eq!(
            periodic_point_containment(&domain, std::slice::from_ref(&north_cap), inside, 1.0e-9),
            Ok(Containment2D::Inside(1)),
            "north cap inside {inside:?}"
        );
    }
    for outside in [p(0.0, 0.0), p(1.0, -0.4)] {
        assert_eq!(
            periodic_point_containment(&domain, std::slice::from_ref(&north_cap), outside, 1.0e-9),
            Ok(Containment2D::Outside),
            "north cap outside {outside:?}"
        );
    }

    let south_cap = latitude_loop(-0.5, -1);
    assert_eq!(
        audit_periodic_winding(&domain, &south_cap, 1.0e-9),
        Ok(CoveringWinding { wu: -1, wv: 0 })
    );
    assert_eq!(
        periodic_point_containment(
            &domain,
            std::slice::from_ref(&south_cap),
            p(0.0, -1.0),
            1.0e-9
        ),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        periodic_point_containment(
            &domain,
            std::slice::from_ref(&south_cap),
            p(0.0, 0.0),
            1.0e-9
        ),
        Ok(Containment2D::Outside)
    );

    let band = vec![latitude_loop(0.5, -1), latitude_loop(-0.5, 1)];
    for inside in [p(0.0, 0.0), p(1.3, 0.2), p(TAU, -0.1)] {
        assert_eq!(
            periodic_point_containment(&domain, &band, inside, 1.0e-9),
            Ok(Containment2D::Inside(1)),
            "band inside {inside:?}"
        );
    }
    for outside in [p(0.0, 1.0), p(0.0, -1.0), p(1.3, 1.2)] {
        assert_eq!(
            periodic_point_containment(&domain, &band, outside, 1.0e-9),
            Ok(Containment2D::Outside),
            "band outside {outside:?}"
        );
    }
}

/// WHAT: A toroidal local hole crossing both the `u` and `v` seams unwraps
/// with zero winding and classifies points wrapped in either period.
/// WHY: Trim loops on a torus can cross both periodic identifications at once.
/// ROOT CAUSE: Handling only one periodic axis leaves multi-seam toroidal holes
/// disconnected or misclassified across the second seam.
/// INVARIANT: `unwrap_periodic_loop` returns `(0, 0)` and inside queries modulo
/// both periods report `Inside(1)` while outside queries report `Outside`.
/// GENERALIZATION: GENERAL: applies to every contractible loop crossing any
/// subset of periodic seams in a rectangular fundamental domain.
#[test]
fn torus_double_seam_loop_classifies_wrapped_points() {
    let domain = torus_domain();
    let loop2d = seam_torus_local_loop();
    let (_, winding) =
        unwrap_periodic_loop(&domain, &loop2d, 1.0e-9).expect("torus double-seam loop must unwrap");
    assert_eq!(winding, CoveringWinding { wu: 0, wv: 0 });
    let loops = vec![loop2d];
    for inside in [
        p(6.1, 2.0),
        p(6.1 - TAU, 2.0 - 2.0),
        p(0.1, 0.1),
        p(-0.183185307179586, 0.0),
    ] {
        assert_eq!(
            periodic_point_containment(&domain, &loops, inside, 1.0e-9),
            Ok(Containment2D::Inside(1)),
            "inside query {inside:?}"
        );
    }
    for outside in [p(1.0, 1.0), p(0.1, 0.5), p(6.1, 1.0), p(-0.5, -0.5)] {
        assert_eq!(
            periodic_point_containment(&domain, &loops, outside, 1.0e-9),
            Ok(Containment2D::Outside),
            "outside query {outside:?}"
        );
    }
}

/// WHAT: Non-closed loops, wrong cylinder winding multiples, and invalid
/// periodic domains fail closed with typed errors and stable diagnostic codes.
/// WHY: Periodic topology invariants must reject loops that would silently
/// announce a non-existent face or an impossible winding number.
/// ROOT CAUSE: Snapping endpoints regardless of residual or accepting arbitrary
/// integer winding hides malformed trim loops and corrupts containment.
/// INVARIANT: A double-winding cylinder loop yields
/// `PeriodicWindingMismatch { wu: 2, wv: 0, .. }`, an open periodic loop yields
/// `PeriodicWindingMismatch`, consecutive segment gaps and planar gaps yield
/// `OpenLoop`, and invalid periods yield `InvalidTolerance`.
/// GENERALIZATION: GENERAL: applies to every malformed periodic or planar trim
/// loop before any winding evaluation.
#[test]
fn wrong_cylinder_winding_and_open_loops_fail_closed() {
    let cylinder = cylinder_domain();
    let double_wrap = Loop2D {
        segments: vec![line(p(0.0, 0.0), p(2.0 * TAU, 0.0))],
    };
    let error = audit_periodic_winding(&cylinder, &double_wrap, 1.0e-9)
        .expect_err("double winding around cylinder must fail");
    assert!(
        matches!(
            error,
            TrimOracleError::PeriodicWindingMismatch { wu: 2, wv: 0, .. }
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("PERIODIC_WINDING_MISMATCH"));
    assert_eq!(error.code(), "PERIODIC_WINDING_MISMATCH");

    let open_shift = Loop2D {
        segments: vec![line(p(0.0, 0.0), p(0.5, 0.0))],
    };
    assert!(matches!(
        unwrap_periodic_loop(&cylinder, &open_shift, 1.0e-9),
        Err(TrimOracleError::PeriodicWindingMismatch { .. })
    ));

    let gap_segments = Loop2D {
        segments: vec![
            line(p(0.0, 0.0), p(0.5, 0.0)),
            line(p(0.6, 0.0), p(0.5, 0.0)),
            line(p(0.6, 0.0), p(0.0, 0.0)),
        ],
    };
    assert_eq!(
        unwrap_periodic_loop(&cylinder, &gap_segments, 1.0e-9),
        Err(TrimOracleError::OpenLoop)
    );

    let planar_open = rectangle_loop(0.0, 0.0, 1.0, 1.0, true);
    let mut broken = planar_open.segments;
    broken.pop();
    assert_eq!(
        unwrap_periodic_loop(
            &PeriodicDomain::Planar,
            &Loop2D { segments: broken },
            1.0e-9,
        ),
        Err(TrimOracleError::OpenLoop)
    );
    assert_eq!(
        PeriodicDomain::Cylindrical { u_period: 0.0 }.validate(),
        Err(TrimOracleError::InvalidTolerance)
    );
    assert_eq!(
        PeriodicDomain::Spherical {
            u_period: TAU,
            v_min: 1.0,
            v_max: -1.0,
        }
        .validate(),
        Err(TrimOracleError::InvalidTolerance)
    );
}

fn planar_trim_loops() -> Vec<Loop2D> {
    vec![
        rectangle_loop(0.0, 0.0, 3.0, 3.0, true),
        rectangle_loop(1.0, 1.0, 2.0, 2.0, false),
    ]
}

fn planar_mesh_with_hole() -> Vec<[Point2; 3]> {
    let mut triangles = Vec::new();
    for ix in 0..3 {
        for iy in 0..3 {
            if ix == 1 && iy == 1 {
                continue;
            }
            let x0 = ix as f64;
            let x1 = (ix + 1) as f64;
            let y0 = iy as f64;
            let y1 = (iy + 1) as f64;
            triangles.push([p(x0, y0), p(x1, y0), p(x1, y1)]);
            triangles.push([p(x0, y0), p(x1, y1), p(x0, y1)]);
        }
    }
    triangles
}

/// WHAT: A valid planar UV mesh around a rectangular hole reports zero leaked
/// triangles while a triangle leaking into the hole or beyond the outer seam
/// fails with `TrimMeshDisagreement`.
/// WHY: Trim-mesh agreement must accept every triangle whose centroid is inside
/// the trimmed region and reject both hole filling and outside protrusions.
/// ROOT CAUSE: Point-in-outer-loop tests alone ignore holes and miss triangles
/// that fill a hole; slack distance checks miss small leaks.
/// INVARIANT: The valid mesh yields `checked_triangles == 16`,
/// `leaked_triangles == 0`, `max_leak_distance == 0.0`, and `None`; adding one
/// hole triangle or one exterior triangle yields `TRIM_MESH_DISAGREEMENT`.
/// GENERALIZATION: GENERAL: applies to every UV triangulation audited against
/// closed planar trim loops with holes.
#[test]
fn planar_mesh_with_hole_accepts_valid_and_catches_leaks() {
    let domain = PeriodicDomain::Planar;
    let loops = planar_trim_loops();
    let valid_mesh = planar_mesh_with_hole();
    let report = audit_trim_mesh_agreement(&domain, &loops, &valid_mesh, 1.0e-9)
        .expect("valid planar mesh must agree");
    assert_eq!(report.checked_triangles, 16);
    assert_eq!(report.leaked_triangles, 0);
    assert_eq!(report.max_leak_distance, 0.0);
    assert_eq!(report.first_leaked_index, None);

    let mut hole_leak = valid_mesh.clone();
    hole_leak.push([p(1.2, 1.2), p(1.8, 1.2), p(1.2, 1.8)]);
    let hole_error = audit_trim_mesh_agreement(&domain, &loops, &hole_leak, 1.0e-9)
        .expect_err("hole leak must be caught");
    assert_eq!(
        hole_error,
        TrimOracleError::TrimMeshDisagreement {
            leaked_triangles: 1,
            first_leaked_index: 16,
        }
    );
    assert!(hole_error.to_string().contains("TRIM_MESH_DISAGREEMENT"));
    assert_eq!(hole_error.code(), "TRIM_MESH_DISAGREEMENT");

    let mut outside_leak = valid_mesh;
    outside_leak.push([p(3.2, 1.0), p(3.8, 1.0), p(3.2, 1.5)]);
    assert_eq!(
        audit_trim_mesh_agreement(&domain, &loops, &outside_leak, 1.0e-9),
        Err(TrimOracleError::TrimMeshDisagreement {
            leaked_triangles: 1,
            first_leaked_index: 16,
        })
    );
}

fn seam_cylinder_outer_loop() -> Loop2D {
    Loop2D {
        segments: vec![
            line(p(TAU - 1.0, 0.0), p(TAU, 0.0)),
            line(p(0.0, 0.0), p(1.0, 0.0)),
            line(p(1.0, 0.0), p(1.0, 1.0)),
            line(p(1.0, 1.0), p(0.0, 1.0)),
            line(p(TAU, 1.0), p(TAU - 1.0, 1.0)),
            line(p(TAU - 1.0, 1.0), p(TAU - 1.0, 0.0)),
        ],
    }
}

fn seam_cylinder_hole_loop() -> Loop2D {
    Loop2D {
        segments: vec![
            line(p(TAU - 0.4, 0.3), p(TAU - 0.4, 0.7)),
            line(p(TAU - 0.4, 0.7), p(TAU, 0.7)),
            line(p(0.0, 0.7), p(0.4, 0.7)),
            line(p(0.4, 0.7), p(0.4, 0.3)),
            line(p(0.4, 0.3), p(0.0, 0.3)),
            line(p(TAU, 0.3), p(TAU - 0.4, 0.3)),
        ],
    }
}

fn seam_cylinder_mesh() -> Vec<[Point2; 3]> {
    let left_u = [TAU - 1.0, TAU - 0.4, TAU];
    let right_u = [0.0, 0.4, 1.0];
    let v_lines = [0.0, 0.3, 0.7, 1.0];
    let mut triangles = Vec::new();
    for (side, u_lines) in [left_u, right_u].iter().enumerate() {
        for i in 0..2 {
            for j in 0..3 {
                let in_hole = (side == 0 && i == 1 && j == 1) || (side == 1 && i == 0 && j == 1);
                if in_hole {
                    continue;
                }
                let x0 = u_lines[i];
                let x1 = u_lines[i + 1];
                let y0 = v_lines[j];
                let y1 = v_lines[j + 1];
                triangles.push([p(x0, y0), p(x1, y0), p(x1, y1)]);
                triangles.push([p(x0, y0), p(x1, y1), p(x0, y1)]);
            }
        }
    }
    triangles
}

/// WHAT: A cylindrical UV mesh around a seam-crossing hole agrees with the
/// outer and hole trim loops, while one triangle leaking into the hole or
/// beyond the outer seam raises `TrimMeshDisagreement`.
/// WHY: Seam-crossing holes are the hardest trim-mesh agreement case because
/// both mesh triangles and trim loops wrap across periodic coordinates.
/// ROOT CAUSE: Auditing only unwrapped local coordinates misses leaks across
/// the seam or misclassifies triangles on the neighboring periodic copy.
/// INVARIANT: The valid seam mesh has `checked_triangles == 20` and zero leaks;
/// adding one hole-centroid triangle or one outside-seam triangle yields
/// `TrimMeshDisagreement` starting at index 20.
/// GENERALIZATION: GENERAL: applies to every periodic UV mesh audited against
/// trim loops that cross one or more periodic seams.
#[test]
fn cylinder_seam_mesh_accepts_valid_and_catches_leaks() {
    let domain = cylinder_domain();
    let loops = vec![seam_cylinder_outer_loop(), seam_cylinder_hole_loop()];
    assert_eq!(
        audit_periodic_winding(&domain, &loops[0], 1.0e-9),
        Ok(CoveringWinding { wu: 0, wv: 0 })
    );
    assert_eq!(
        audit_periodic_winding(&domain, &loops[1], 1.0e-9),
        Ok(CoveringWinding { wu: 0, wv: 0 })
    );
    let valid_mesh = seam_cylinder_mesh();
    let report = audit_trim_mesh_agreement(&domain, &loops, &valid_mesh, 1.0e-9)
        .expect("valid seam-crossing cylinder mesh must agree");
    assert_eq!(report.checked_triangles, 20);
    assert_eq!(report.leaked_triangles, 0);
    assert_eq!(report.max_leak_distance, 0.0);
    assert_eq!(report.first_leaked_index, None);

    let mut hole_leak = valid_mesh.clone();
    hole_leak.push([p(TAU - 0.35, 0.35), p(TAU - 0.1, 0.35), p(TAU - 0.35, 0.6)]);
    assert_eq!(
        audit_trim_mesh_agreement(&domain, &loops, &hole_leak, 1.0e-9),
        Err(TrimOracleError::TrimMeshDisagreement {
            leaked_triangles: 1,
            first_leaked_index: 20,
        })
    );

    let mut seam_leak = valid_mesh;
    seam_leak.push([p(1.2, 0.4), p(1.5, 0.4), p(1.2, 0.6)]);
    assert_eq!(
        audit_trim_mesh_agreement(&domain, &loops, &seam_leak, 1.0e-9),
        Err(TrimOracleError::TrimMeshDisagreement {
            leaked_triangles: 1,
            first_leaked_index: 20,
        })
    );
}

/// WHAT: A cylindrical loop winding once around the axis classifies the two
/// sides of the wrapping curve according to the sign of `wu`.
/// WHY: Cylindrical faces may be bounded by a loop that wraps the entire axis
/// rather than closing locally in the parameter rectangle.
/// ROOT CAUSE: Rejecting every non-zero cylindrical winding or evaluating the
/// open lifted curve directly cannot assign a side to wrapping loop queries.
/// INVARIANT: A `wu == +1` loop at `v == 0` reports `Inside(1)` above and
/// `Outside` below, while a `wu == -1` loop reports `Inside(1)` below and
/// `Outside` above.
/// GENERALIZATION: GENERAL: applies to every `|wu| == 1` cylindrical trim loop.
#[test]
fn cylindrical_wrapping_loop_classifies_both_sides() {
    let domain = cylinder_domain();
    let upward = Loop2D {
        segments: vec![line(p(0.0, 0.0), p(TAU, 0.0))],
    };
    assert_eq!(
        audit_periodic_winding(&domain, &upward, 1.0e-9),
        Ok(CoveringWinding { wu: 1, wv: 0 })
    );
    assert_eq!(
        periodic_point_containment(&domain, std::slice::from_ref(&upward), p(0.0, 1.0), 1.0e-9),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        periodic_point_containment(&domain, std::slice::from_ref(&upward), p(0.0, -1.0), 1.0e-9),
        Ok(Containment2D::Outside)
    );
    let downward = Loop2D {
        segments: vec![line(p(TAU, 0.0), p(0.0, 0.0))],
    };
    assert_eq!(
        audit_periodic_winding(&domain, &downward, 1.0e-9),
        Ok(CoveringWinding { wu: -1, wv: 0 })
    );
    assert_eq!(
        periodic_point_containment(
            &domain,
            std::slice::from_ref(&downward),
            p(0.0, -1.0),
            1.0e-9
        ),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        periodic_point_containment(
            &domain,
            std::slice::from_ref(&downward),
            p(0.0, 1.0),
            1.0e-9
        ),
        Ok(Containment2D::Outside)
    );
}

/// WHAT: Mesh triangles whose centroid lies within the trim boundary tolerance
/// are skipped instead of reported as leaks, while empty loop sets and
/// non-finite triangle vertices fail closed.
/// WHY: Boundary-straddling centroids are ambiguous probes and must not create
/// false trim-mesh disagreements, whereas malformed audits must be rejected.
/// ROOT CAUSE: Counting an `OnBoundary` centroid as `Outside` creates false
/// positives when a mesh edge aligns with the trim curve.
/// INVARIANT: A triangle with centroid exactly on the outer boundary yields
/// `checked_triangles == 1` and zero leaks; empty loops yield `EmptyLoop` and a
/// `NaN` vertex yields `NonFiniteWinding`.
/// GENERALIZATION: GENERAL: applies to every UV mesh audit with boundary-band
/// centroids and malformed input triangles.
#[test]
fn mesh_boundary_centroid_is_ignored_and_invalid_inputs_fail_closed() {
    let domain = PeriodicDomain::Planar;
    let loops = vec![rectangle_loop(0.0, 0.0, 2.0, 2.0, true)];
    let boundary_triangle = [[p(0.5, 1.5), p(1.5, 1.5), p(1.0, 3.0)]];
    let report = audit_trim_mesh_agreement(&domain, &loops, &boundary_triangle, 1.0e-9)
        .expect("boundary-band centroid must be skipped");
    assert_eq!(report.checked_triangles, 1);
    assert_eq!(report.leaked_triangles, 0);
    assert_eq!(report.max_leak_distance, 0.0);
    assert_eq!(report.first_leaked_index, None);
    assert_eq!(
        audit_trim_mesh_agreement(&domain, &[], &boundary_triangle, 1.0e-9),
        Err(TrimOracleError::EmptyLoop)
    );
    let non_finite = [[p(f64::NAN, 0.0), p(1.0, 0.0), p(0.0, 1.0)]];
    assert_eq!(
        audit_trim_mesh_agreement(&domain, &loops, &non_finite, 1.0e-9),
        Err(TrimOracleError::NonFiniteWinding)
    );
}

/// WHAT: Queries lying within tolerance of real periodic trim segments report
/// `OnBoundary` for both contractible seam loops and polar cap loops.
/// WHY: Periodic lifting adds copies and artificial polar closure segments, and
/// only the real trim curve should control boundary classification.
/// ROOT CAUSE: Summing winding over shifted copies can turn boundary points
/// into interior points, while artificial closure lines can create false
/// `OnBoundary` reports across the whole seam.
/// INVARIANT: A query on the seam-crossing rectangle boundary and a query on a
/// spherical latitude cap boundary both report `OnBoundary`.
/// GENERALIZATION: GENERAL: applies to every periodic containment query tested
/// against real trim segments across shifted copies or polar closures.
#[test]
fn periodic_boundary_probe_returns_on_boundary() {
    let cylinder = cylinder_domain();
    let seam_loop = seam_cylinder_local_loop();
    assert_eq!(
        periodic_point_containment(
            &cylinder,
            std::slice::from_ref(&seam_loop),
            p(0.2, 0.5),
            1.0e-9,
        ),
        Ok(Containment2D::OnBoundary)
    );
    assert_eq!(
        periodic_point_containment(&cylinder, &[seam_loop], p(TAU - 0.2, 0.5), 1.0e-9),
        Ok(Containment2D::OnBoundary)
    );
    let sphere = sphere_domain();
    let cap = latitude_loop(0.5, 1);
    assert_eq!(
        periodic_point_containment(&sphere, std::slice::from_ref(&cap), p(1.0, 0.5), 1.0e-9),
        Ok(Containment2D::OnBoundary)
    );
    assert_eq!(
        periodic_point_containment(&sphere, std::slice::from_ref(&cap), p(0.0, 0.5), 1.0e-9),
        Ok(Containment2D::OnBoundary)
    );
}

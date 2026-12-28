//! 2D Bao ellipse-bound winding and p-curve self-intersection oracle tests.

use truck_craft_verify::trimmed_oracle::{
    Bezier2D, Containment2D, Loop2D, Point2, TrimOracleError, bao_winding_number,
    bao_winding_number_with_stats, detect_pcurve_self_intersection,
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

fn quadratic(start: Point2, control: Point2, end: Point2) -> Bezier2D {
    Bezier2D {
        ctrl: vec![start, control, end],
        weights: None,
    }
}

fn cubic(start: Point2, c1: Point2, c2: Point2, end: Point2) -> Bezier2D {
    Bezier2D {
        ctrl: vec![start, c1, c2, end],
        weights: None,
    }
}

fn rational_quadratic(start: Point2, control: Point2, end: Point2, weight: f64) -> Bezier2D {
    Bezier2D {
        ctrl: vec![start, control, end],
        weights: Some(vec![1.0, weight, 1.0]),
    }
}

fn polygon_loop(points: &[Point2]) -> Loop2D {
    let segments = (0..points.len())
        .map(|index| line(points[index], points[(index + 1) % points.len()]))
        .collect();
    Loop2D { segments }
}

fn reverse_segment(segment: &Bezier2D) -> Bezier2D {
    let mut ctrl = segment.ctrl.clone();
    ctrl.reverse();
    let weights = segment.weights.as_ref().map(|weights| {
        let mut reversed = weights.clone();
        reversed.reverse();
        reversed
    });
    Bezier2D { ctrl, weights }
}

fn reverse_loop(loop2d: &Loop2D) -> Loop2D {
    let segments = loop2d.segments.iter().rev().map(reverse_segment).collect();
    Loop2D { segments }
}

fn square_ccw() -> Loop2D {
    polygon_loop(&[p(-1.0, -1.0), p(1.0, -1.0), p(1.0, 1.0), p(-1.0, 1.0)])
}

fn concave_l_shape_ccw() -> Loop2D {
    polygon_loop(&[
        p(0.0, 0.0),
        p(2.0, 0.0),
        p(2.0, 1.0),
        p(1.0, 1.0),
        p(1.0, 2.0),
        p(0.0, 2.0),
    ])
}

fn quadratic_lens_ccw() -> Loop2D {
    Loop2D {
        segments: vec![
            quadratic(p(-1.0, 0.0), p(0.0, -1.0), p(1.0, 0.0)),
            quadratic(p(1.0, 0.0), p(0.0, 1.0), p(-1.0, 0.0)),
        ],
    }
}

fn cubic_lens_ccw() -> Loop2D {
    Loop2D {
        segments: vec![
            cubic(p(-1.0, 0.0), p(-0.5, -1.0), p(0.5, -1.0), p(1.0, 0.0)),
            cubic(p(1.0, 0.0), p(0.5, 1.0), p(-0.5, 1.0), p(-1.0, 0.0)),
        ],
    }
}

fn rational_circle_ccw() -> Loop2D {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    Loop2D {
        segments: vec![
            rational_quadratic(p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0), w),
            rational_quadratic(p(0.0, 1.0), p(-1.0, 1.0), p(-1.0, 0.0), w),
            rational_quadratic(p(-1.0, 0.0), p(-1.0, -1.0), p(0.0, -1.0), w),
            rational_quadratic(p(0.0, -1.0), p(1.0, -1.0), p(1.0, 0.0), w),
        ],
    }
}

fn transform_point(point: Point2, angle: f64, translation: Point2, scale: f64) -> Point2 {
    let rotated_u = point.u * angle.cos() - point.v * angle.sin();
    let rotated_v = point.u * angle.sin() + point.v * angle.cos();
    p(
        scale * rotated_u + translation.u,
        scale * rotated_v + translation.v,
    )
}

fn transform_loop(loop2d: &Loop2D, angle: f64, translation: Point2, scale: f64) -> Loop2D {
    let segments = loop2d
        .segments
        .iter()
        .map(|segment| Bezier2D {
            ctrl: segment
                .ctrl
                .iter()
                .map(|point| transform_point(*point, angle, translation, scale))
                .collect(),
            weights: segment.weights.clone(),
        })
        .collect();
    Loop2D { segments }
}

fn figure_eight() -> Loop2D {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    Loop2D {
        segments: vec![
            rational_quadratic(p(0.0, 0.0), p(0.0, 1.0), p(-1.0, 1.0), w),
            rational_quadratic(p(-1.0, 1.0), p(-2.0, 1.0), p(-2.0, 0.0), w),
            rational_quadratic(p(-2.0, 0.0), p(-2.0, -1.0), p(-1.0, -1.0), w),
            rational_quadratic(p(-1.0, -1.0), p(0.0, -1.0), p(0.0, 0.0), w),
            rational_quadratic(p(0.0, 0.0), p(0.0, 1.0), p(1.0, 1.0), w),
            rational_quadratic(p(1.0, 1.0), p(2.0, 1.0), p(2.0, 0.0), w),
            rational_quadratic(p(2.0, 0.0), p(2.0, -1.0), p(1.0, -1.0), w),
            rational_quadratic(p(1.0, -1.0), p(0.0, -1.0), p(0.0, 0.0), w),
        ],
    }
}

/// WHAT: Degree-1 polygon loops classify convex and concave regions with the
/// correct signed winding number.
/// WHY: The winding oracle must handle polygonal trims before curved trims.
/// ROOT CAUSE: Naive point-in-polygon tests lose winding sign and concave
/// exterior classification.
/// INVARIANT: Counter-clockwise interiors report `Inside(1)`, clockwise
/// interiors report `Inside(-1)`, and exterior or notch points report `Outside`.
/// GENERALIZATION: GENERAL: applies to every closed degree-1 polygon loop.
#[test]
fn polygon_line_segments_classify_convex_and_concave_winding() {
    let square = square_ccw();
    assert_eq!(
        bao_winding_number(p(0.2, 0.1), &square, 1.0e-9),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        bao_winding_number(p(2.0, 0.0), &square, 1.0e-9),
        Ok(Containment2D::Outside)
    );
    let reversed = reverse_loop(&square);
    assert_eq!(
        bao_winding_number(p(0.2, 0.1), &reversed, 1.0e-9),
        Ok(Containment2D::Inside(-1))
    );

    let concave = concave_l_shape_ccw();
    assert_eq!(
        bao_winding_number(p(0.5, 0.5), &concave, 1.0e-9),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        bao_winding_number(p(0.5, 1.5), &concave, 1.0e-9),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        bao_winding_number(p(1.5, 1.5), &concave, 1.0e-9),
        Ok(Containment2D::Outside)
    );
    let concave_reversed = reverse_loop(&concave);
    assert_eq!(
        bao_winding_number(p(0.5, 0.5), &concave_reversed, 1.0e-9),
        Ok(Containment2D::Inside(-1))
    );
}

/// WHAT: Quadratic, cubic, and rational quadratic circle loops classify their
/// interiors and exteriors with exact winding signs.
/// WHY: Trim loops in CAD parameter space use curved Bezier arcs, including
/// rational conic arcs.
/// ROOT CAUSE: A polynomial-only or line-chord implementation misclassifies
/// rational conic arcs and curved boundary regions.
/// INVARIANT: CCW loops report `Inside(1)`, reversed loops `Inside(-1)`, and
/// exterior points `Outside`.
/// GENERALIZATION: GENERAL: applies to every closed polynomial or rational
/// Bezier loop built from degree 1, 2, or 3 segments.
#[test]
fn quadratic_cubic_and_rational_circle_curves_match_winding() {
    let quadratic = quadratic_lens_ccw();
    assert_eq!(
        bao_winding_number(p(0.0, 0.2), &quadratic, 1.0e-9),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        bao_winding_number(p(0.0, 1.5), &quadratic, 1.0e-9),
        Ok(Containment2D::Outside)
    );
    assert_eq!(
        bao_winding_number(p(0.0, 0.2), &reverse_loop(&quadratic), 1.0e-9),
        Ok(Containment2D::Inside(-1))
    );

    let cubic = cubic_lens_ccw();
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &cubic, 1.0e-9),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        bao_winding_number(p(2.0, 0.0), &cubic, 1.0e-9),
        Ok(Containment2D::Outside)
    );
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &reverse_loop(&cubic), 1.0e-9),
        Ok(Containment2D::Inside(-1))
    );

    let circle = rational_circle_ccw();
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &circle, 1.0e-9),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        bao_winding_number(p(2.0, 2.0), &circle, 1.0e-9),
        Ok(Containment2D::Outside)
    );
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &reverse_loop(&circle), 1.0e-9),
        Ok(Containment2D::Inside(-1))
    );
}

/// WHAT: The exact midpoint of a rational quadratic quarter-circle arc lies on
/// the unit circle.
/// WHY: Rational De Casteljau subdivision must be performed in homogeneous
/// coordinates, not by midpointing points with unit weights.
/// ROOT CAUSE: Midpointing rational control points without weights moves the
/// 45-degree arc midpoint off the circle by a large fraction of the radius.
/// INVARIANT: The 45-degree query is classified `OnBoundary` at tolerance
/// `1e-12` for the unit circle.
/// GENERALIZATION: GENERAL: applies to every positive-weight rational Bezier
/// segment above degree 1.
#[test]
fn rational_quarter_arc_midpoint_is_on_unit_circle() {
    let circle = rational_circle_ccw();
    let midpoint = p(
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
    );
    assert_eq!(
        bao_winding_number(midpoint, &circle, 1.0e-12),
        Ok(Containment2D::OnBoundary)
    );
}

/// WHAT: Curved winding near a curved boundary subdivides and still returns
/// the exact integer winding number.
/// WHY: Near a curved arc the ellipse exclusion test cannot always short
/// circuit, so the De Casteljau recursion must converge correctly.
/// ROOT CAUSE: An implementation that stops at the first flat check or uses a
/// wrong chord-angle shortcut can lose the winding sign near curved boundaries.
/// INVARIANT: A point near the quadratic lens tip reports `Inside(1)` after a
/// positive number of De Casteljau splits.
/// GENERALIZATION: GENERAL: applies to every curved trim loop queried close to
/// its boundary.
#[test]
fn curved_loop_subdivision_converges_to_exact_winding() {
    let lens = quadratic_lens_ccw();
    let (containment, stats) =
        bao_winding_number_with_stats(p(0.0, 0.49), &lens, 1.0e-7).expect("lens winding evaluates");
    assert_eq!(containment, Containment2D::Inside(1));
    assert!(stats.de_casteljau_splits > 0, "{stats:?}");
}

/// WHAT: Winding classification is invariant under 2D rotation, translation,
/// and uniform scale from 1e-3 to 1e3.
/// WHY: Trim loops live in parameter spaces with arbitrary origins, axes, and
/// units, so the oracle must be SE(2) and scale invariant.
/// ROOT CAUSE: Hard-coded axis assumptions or absolute tolerances drift when a
/// trim loop is rotated or rescaled.
/// INVARIANT: For every tested transform, interior CCW/CW queries keep their
/// winding sign, exterior queries stay `Outside`, and near-boundary offsets
/// classify identically.
/// GENERALIZATION: GENERAL: applies to every closed trim loop under any rigid
/// 2D motion and uniform positive scale.
#[test]
fn se2_and_scale_invariance_hold_for_all_tolerances() {
    let scales = [1.0e-3, 1.0, 1.0e3];
    let angles = [0.0, 0.7, 2.4];
    let shapes = [
        ("square", square_ccw(), p(0.2, 0.1), p(3.0, -2.0)),
        ("quadratic", quadratic_lens_ccw(), p(0.0, 0.2), p(3.0, -2.0)),
        (
            "rational_circle",
            rational_circle_ccw(),
            p(0.0, 0.0),
            p(3.0, -2.0),
        ),
    ];
    for scale in scales {
        let tolerance = 1.0e-7 * scale;
        for angle in angles {
            let translation = p(2.5 * scale, -1.5 * scale);
            for (name, shape, inside_point, outside_point) in &shapes {
                let transformed = transform_loop(shape, angle, translation, scale);
                let inside = transform_point(*inside_point, angle, translation, scale);
                let outside = transform_point(*outside_point, angle, translation, scale);
                assert_eq!(
                    bao_winding_number(inside, &transformed, tolerance),
                    Ok(Containment2D::Inside(1)),
                    "{name} inside scale={scale} angle={angle}"
                );
                assert_eq!(
                    bao_winding_number(outside, &transformed, tolerance),
                    Ok(Containment2D::Outside),
                    "{name} outside scale={scale} angle={angle}"
                );
                let reversed = reverse_loop(&transformed);
                assert_eq!(
                    bao_winding_number(inside, &reversed, tolerance),
                    Ok(Containment2D::Inside(-1)),
                    "{name} reversed scale={scale} angle={angle}"
                );
            }
            let concave = transform_loop(&concave_l_shape_ccw(), angle, translation, scale);
            let notch = transform_point(p(1.5, 1.5), angle, translation, scale);
            assert_eq!(
                bao_winding_number(notch, &concave, tolerance),
                Ok(Containment2D::Outside),
                "concave notch scale={scale} angle={angle}"
            );
        }
    }
}

/// WHAT: Near-boundary offsets classify as `OnBoundary` inside the boundary
/// band and as `Inside`/`Outside` just outside it across all scales.
/// WHY: Boundary tolerance must behave consistently under scaling and rotation
/// so trim probes on the p-curve boundary are detected.
/// ROOT CAUSE: Comparing chord distances against an unscaled tolerance or
/// ignoring curved subdivision shifts boundary decisions with scale.
/// INVARIANT: For tolerance `1e-7 * scale`, offsets of `1e-9 * scale` report
/// `OnBoundary`, while inward/outward offsets of `1e-6 * scale` report
/// `Inside(1)` and `Outside`.
/// GENERALIZATION: GENERAL: applies to every boundary-adjacent query on any
/// closed polynomial or rational trim loop.
#[test]
fn boundary_band_classifies_offsets_consistently() {
    let base = rational_circle_ccw();
    let directions = [
        p(1.0, 0.0),
        p(
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ),
    ];
    for scale in [1.0e-3, 1.0, 1.0e3] {
        let tolerance = 1.0e-7 * scale;
        for angle in [0.0, 0.7, 2.4] {
            let translation = p(2.5 * scale, -1.5 * scale);
            let transformed = transform_loop(&base, angle, translation, scale);
            for direction in directions {
                let local_point = |radius: f64| p(direction.u * radius, direction.v * radius);
                let boundary = transform_point(local_point(1.0), angle, translation, scale);
                assert_eq!(
                    bao_winding_number(boundary, &transformed, tolerance),
                    Ok(Containment2D::OnBoundary),
                    "boundary scale={scale} angle={angle}"
                );
                for offset in [1.0e-9, -1.0e-9] {
                    let point =
                        transform_point(local_point(1.0 + offset), angle, translation, scale);
                    assert_eq!(
                        bao_winding_number(point, &transformed, tolerance),
                        Ok(Containment2D::OnBoundary),
                        "small offset {offset} scale={scale} angle={angle}"
                    );
                }
                let outside = transform_point(local_point(1.0 + 1.0e-6), angle, translation, scale);
                assert_eq!(
                    bao_winding_number(outside, &transformed, tolerance),
                    Ok(Containment2D::Outside),
                    "outside offset scale={scale} angle={angle}"
                );
                let inside = transform_point(local_point(1.0 - 1.0e-6), angle, translation, scale);
                assert_eq!(
                    bao_winding_number(inside, &transformed, tolerance),
                    Ok(Containment2D::Inside(1)),
                    "inside offset scale={scale} angle={angle}"
                );
            }
        }
    }
}

/// WHAT: A far-away query resolves every circle segment through the Bao
/// ellipse exclusion test with zero De Casteljau splits.
/// WHY: The ellipse shortcut is the performance foundation of the Bao oracle.
/// ROOT CAUSE: A per-segment flatness loop without an ellipse exclusion test
/// subdivides every curved segment even when the query is far away.
/// INVARIANT: For query `(10, 10)` and four rational quarter arcs,
/// `de_casteljau_splits == 0`, `ellipse_shortcuts == 4`, and the containment is
/// `Outside`.
/// GENERALIZATION: GENERAL: applies to every Bezier segment and every query
/// outside its exclusion ellipse.
#[test]
fn far_point_uses_zero_de_casteljau_splits() {
    let circle = rational_circle_ccw();
    let (containment, stats) = bao_winding_number_with_stats(p(10.0, 10.0), &circle, 1.0e-9)
        .expect("far point winding evaluates");
    assert_eq!(containment, Containment2D::Outside);
    assert_eq!(stats.de_casteljau_splits, 0, "{stats:?}");
    assert_eq!(stats.ellipse_shortcuts, 4, "{stats:?}");

    let lens = quadratic_lens_ccw();
    let (containment, stats) = bao_winding_number_with_stats(p(8.0, -9.0), &lens, 1.0e-9)
        .expect("far point lens winding evaluates");
    assert_eq!(containment, Containment2D::Outside);
    assert_eq!(stats.de_casteljau_splits, 0, "{stats:?}");
    assert_eq!(stats.ellipse_shortcuts, 2, "{stats:?}");
}

/// WHAT: Open loops, empty loops, malformed segments, and invalid tolerances
/// fail closed with typed errors.
/// WHY: Callers must distinguish a non-closed trim loop from a valid loop with
/// zero winding number.
/// ROOT CAUSE: Treating a missing closing segment as a regular boundary shift
/// returns `Outside` instead of rejecting the p-curve.
/// INVARIANT: Gaps larger than tolerance return `OpenLoop`; invalid tolerances,
/// malformed Beziers, and empty loops return their dedicated errors.
/// GENERALIZATION: GENERAL: applies to every malformed or open 2D trim loop.
#[test]
fn open_loop_and_invalid_inputs_fail_closed() {
    let mut open = square_ccw();
    let last = open.segments.len() - 1;
    let mut last_segment = open.segments[last].clone();
    if let Some(end) = last_segment.ctrl.last_mut() {
        end.u += 1.0e-3;
    }
    open.segments[last] = last_segment;
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &open, 1.0e-6),
        Err(TrimOracleError::OpenLoop)
    );
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &square_ccw(), 0.0),
        Err(TrimOracleError::InvalidTolerance)
    );
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &square_ccw(), f64::NAN),
        Err(TrimOracleError::InvalidTolerance)
    );
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &Loop2D { segments: vec![] }, 1.0e-6),
        Err(TrimOracleError::EmptyLoop)
    );
    let bad_weights = Loop2D {
        segments: vec![Bezier2D {
            ctrl: vec![p(0.0, 0.0), p(1.0, 0.0), p(0.0, 1.0)],
            weights: Some(vec![1.0, -1.0, 1.0]),
        }],
    };
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &bad_weights, 1.0e-6),
        Err(TrimOracleError::InvalidBezier)
    );
    let short_ctrl = Loop2D {
        segments: vec![Bezier2D {
            ctrl: vec![p(0.0, 0.0)],
            weights: None,
        }],
    };
    assert_eq!(
        bao_winding_number(p(0.0, 0.0), &short_ctrl, 1.0e-6),
        Err(TrimOracleError::InvalidBezier)
    );
}

/// WHAT: A closed figure-eight built from rational quadratic arcs reports a
/// self-intersection at the center while its two wings have opposite winding.
/// WHY: A p-curve that crosses itself cannot be a valid simple trim loop, and
/// its winding field must still be exact on both sides of the crossing.
/// ROOT CAUSE: Ignoring cross-segment intersections or computing a single
/// parity bit would miss the crossing or lose the opposite winding signs.
/// INVARIANT: The detector reports `has_self_intersection == true` with
/// `crossing_count >= 1`, and winding is `Inside(1)` left, `Inside(-1)` right,
/// and `Outside` far away.
/// GENERALIZATION: GENERAL: applies to every closed self-intersecting Bezier
/// p-curve.
#[test]
fn figure_eight_detects_center_crossing() {
    let loop2d = figure_eight();
    let report = detect_pcurve_self_intersection(&loop2d, 1.0e-4);
    assert!(
        report.has_self_intersection,
        "figure eight must self-intersect: {report:?}"
    );
    assert!(report.crossing_count >= 1, "{report:?}");
    let crossing = report.first_crossing.expect("first crossing point");
    assert!(
        (crossing.u * crossing.u + crossing.v * crossing.v).sqrt() < 1.0e-6,
        "first crossing must be near the center: {report:?}"
    );
    assert_eq!(
        bao_winding_number(p(-1.0, 0.0), &loop2d, 1.0e-9),
        Ok(Containment2D::Inside(1))
    );
    assert_eq!(
        bao_winding_number(p(1.0, 0.0), &loop2d, 1.0e-9),
        Ok(Containment2D::Inside(-1))
    );
    assert_eq!(
        bao_winding_number(p(0.0, 2.0), &loop2d, 1.0e-9),
        Ok(Containment2D::Outside)
    );
}

/// WHAT: Simple convex and curved loops report no p-curve self-intersection.
/// WHY: The self-intersection detector must not flag a valid simple trim loop.
/// ROOT CAUSE: Treating closure adjacency as an intersection or failing to
/// exclude consecutive chords flags ordinary polygon vertices and smooth arcs.
/// INVARIANT: Square, concave L-shape, quadratic lens, and rational circle all
/// report `has_self_intersection == false`, `crossing_count == 0`, and no
/// `first_crossing`.
/// GENERALIZATION: GENERAL: applies to every simple closed Bezier loop.
#[test]
fn simple_loops_report_no_self_intersection() {
    let loops = [
        ("square", square_ccw()),
        ("concave", concave_l_shape_ccw()),
        ("quadratic", quadratic_lens_ccw()),
        ("circle", rational_circle_ccw()),
    ];
    for (name, loop2d) in loops {
        let report = detect_pcurve_self_intersection(&loop2d, 1.0e-5);
        assert!(!report.has_self_intersection, "{name}: {report:?}");
        assert_eq!(report.crossing_count, 0, "{name}: {report:?}");
        assert!(report.first_crossing.is_none(), "{name}: {report:?}");
    }
}

/// WHAT: A consecutive chord pair folded back 180 degrees is reported as a
/// self-intersection at the shared vertex.
/// WHY: Adjacent chords are normally excluded from intersection tests, but a
/// reversal retraces the same segment and is a real trim degeneracy.
/// ROOT CAUSE: Excluding every adjacent pair without checking collinear
/// opposite directions misses zero-area spike p-curves.
/// INVARIANT: A polygonal loop with a retraced spike reports
/// `has_self_intersection == true` and its first crossing is the fold vertex.
/// GENERALIZATION: GENERAL: applies to every adjacent pair of flattened chords
/// sharing a vertex.
#[test]
fn adjacent_fold_back_segment_is_caught() {
    let spike = polygon_loop(&[
        p(0.0, 0.0),
        p(1.0, 0.0),
        p(0.5, 0.0),
        p(0.5, 1.0),
        p(0.5, 1.0),
        p(0.0, 1.0),
    ]);
    let report = detect_pcurve_self_intersection(&spike, 1.0e-6);
    assert!(
        report.has_self_intersection,
        "fold-back spike must be caught: {report:?}"
    );
    let first = report.first_crossing.expect("fold-back crossing");
    assert!(
        (first.u - 1.0).abs() < 1.0e-9 && first.v.abs() < 1.0e-9,
        "first fold-back crossing must be the shared vertex: {first:?}"
    );
}

/// WHAT: A non-adjacent collinear overlap in a closed polygonal loop is caught
/// by the exact orientation branch.
/// WHY: Collinear retraced segments have zero signed area and can escape slack
/// based crossing tests.
/// ROOT CAUSE: Testing only strict sign changes misses collinear endpoint
/// touches and overlaps.
/// INVARIANT: The overlapping loop reports `has_self_intersection == true` and
/// `first_crossing` near the first overlap point `(0.5, 0)`.
/// GENERALIZATION: GENERAL: applies to every pair of non-adjacent collinear
/// chords with overlapping projections.
#[test]
fn non_adjacent_collinear_overlap_is_caught() {
    let overlap = polygon_loop(&[
        p(0.0, 0.0),
        p(2.0, 0.0),
        p(2.0, 2.0),
        p(0.0, 2.0),
        p(0.5, 2.0),
        p(0.5, 0.0),
        p(1.5, 0.0),
        p(0.0, 0.0),
    ]);
    let report = detect_pcurve_self_intersection(&overlap, 1.0e-6);
    assert!(
        report.has_self_intersection,
        "collinear overlap must be caught: {report:?}"
    );
    let first = report.first_crossing.expect("overlap crossing point");
    assert!(
        (first.u - 0.5).abs() < 1.0e-9 && first.v.abs() < 1.0e-9,
        "first overlap crossing must be near (0.5, 0): {first:?}"
    );
}

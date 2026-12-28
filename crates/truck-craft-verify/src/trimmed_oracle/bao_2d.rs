//! Bao et al. (2025) ellipse-bound winding number for 2D Bezier trim loops,
//! plus an exact orientation-based p-curve self-intersection detector.
//!
//! # Algorithm overview
//!
//! For one Bezier segment `C(t), t in [0, 1]` with endpoints `P0 = C(0)` and
//! `P1 = C(1)`, an upper bound `L_max` on the arc length is built from the
//! control polygon (scaled by `(w_max / w_min)^2` for rational curves).
//! Every point of the curve is inside the ellipse with foci `P0`, `P1` and
//! major axis `L_max`. If a query point `q` lies outside that ellipse, the
//! signed angle swept by `C` around `q` equals the principal angle between
//! `P0 - q` and `P1 - q`, so no subdivision is needed. Otherwise the segment
//! is split at `t = 0.5` by De Casteljau in homogeneous space for rational
//! curves, and the recursion continues until either the ellipse test
//! succeeds, the segment is flat and far from `q`, or a boundary/recursion
//! limit is reached.
//!
//! All arithmetic is plain IEEE binary64 (no fused multiply-add) and every
//! traversal order is deterministic.

use crate::exact_predicates::orient2d;
use std::fmt;

/// Maximum recursion depth while subdividing a segment for winding number.
const MAX_WINDING_DEPTH: usize = 32;
/// Maximum recursion depth while flattening a segment for self-intersection.
const MAX_FLATTEN_DEPTH: usize = 12;
/// Maximum allowed deviation of the accumulated angle from an integer turn.
const NON_INTEGER_WINDING_TOLERANCE: f64 = 1.0e-3;
/// Internal flatness safety factor relative to the caller tolerance.
const FLATNESS_STOP_FACTOR: f64 = 0.5;

type HomogeneousPoint = [f64; 3];
type HomogeneousSplit = (Vec<HomogeneousPoint>, Vec<HomogeneousPoint>);

/// A point in 2D parameter space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point2 {
    /// First parameter coordinate.
    pub u: f64,
    /// Second parameter coordinate.
    pub v: f64,
}

impl Point2 {
    /// Constructs a 2D point.
    pub const fn new(u: f64, v: f64) -> Self {
        Self { u, v }
    }
}

/// A 2D Bezier segment of degree `d >= 1`.
///
/// When `weights` is `None`, the segment is a polynomial Bezier curve. When it
/// is `Some(w)`, all weights must be finite and strictly positive and the
/// segment is a rational Bezier curve with the same control points.
#[derive(Clone, Debug, PartialEq)]
pub struct Bezier2D {
    /// Control points in ascending index order.
    pub ctrl: Vec<Point2>,
    /// Optional rational weights, one per control point.
    pub weights: Option<Vec<f64>>,
}

/// A closed 2D loop made of consecutive Bezier segments.
#[derive(Clone, Debug, PartialEq)]
pub struct Loop2D {
    /// Segments in traversal order; the last endpoint must meet the first
    /// starting point within the supplied tolerance.
    pub segments: Vec<Bezier2D>,
}

/// Classification of a query point relative to a closed 2D loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Containment2D {
    /// The winding number is non-zero. Positive is counter-clockwise.
    Inside(i32),
    /// The winding number is zero.
    Outside,
    /// The query lies within the boundary tolerance of the loop.
    OnBoundary,
}

/// Report of a 2D p-curve self-intersection scan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcurveSelfIntersectionReport {
    /// Whether at least one self-intersection or adjacent fold-back exists.
    pub has_self_intersection: bool,
    /// Number of distinct self-intersection points found.
    pub crossing_count: usize,
    /// First self-intersection point in deterministic scan order.
    pub first_crossing: Option<Point2>,
}

/// Counters recorded while evaluating a Bao winding number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BaoWindingStats {
    /// Number of De Casteljau subdivisions performed.
    pub de_casteljau_splits: usize,
    /// Number of segments resolved by the ellipse exclusion test.
    pub ellipse_shortcuts: usize,
    /// Number of segments resolved by the boundary test.
    pub boundary_hits: usize,
}

/// Fail-closed errors emitted by the 2D trim oracle.
#[derive(Clone, Debug, PartialEq)]
pub enum TrimOracleError {
    /// The loop has no segments.
    EmptyLoop,
    /// Two consecutive segment endpoints do not meet within the tolerance.
    OpenLoop,
    /// A segment has fewer than two control points or invalid weights.
    InvalidBezier,
    /// The supplied tolerance is non-finite or non-positive.
    InvalidTolerance,
    /// The accumulated angle is not close to an integer number of turns.
    NonIntegerWinding(f64),
    /// An intermediate distance, bound, or angle was non-finite.
    NonFiniteWinding,
    /// The loop winding is incompatible with the periodic domain topology.
    PeriodicWindingMismatch {
        /// Rounded periodic winding along `u`.
        wu: i32,
        /// Rounded periodic winding along `v`.
        wv: i32,
        /// Human-readable diagnosis of the violated invariant.
        detail: String,
    },
    /// Mesh triangles leaked outside the trimmed parameter region.
    TrimMeshDisagreement {
        /// Number of triangles whose centroids were outside the trim region.
        leaked_triangles: usize,
        /// Zero-based index of the first leaked triangle.
        first_leaked_index: usize,
    },
}

impl fmt::Display for TrimOracleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TrimOracleError::EmptyLoop => formatter.write_str("trim loop has no segments"),
            TrimOracleError::OpenLoop => {
                formatter.write_str("trim loop endpoints do not close within tolerance")
            }
            TrimOracleError::InvalidBezier => formatter.write_str("Bezier segment is malformed"),
            TrimOracleError::InvalidTolerance => {
                formatter.write_str("tolerance must be finite and positive")
            }
            TrimOracleError::NonIntegerWinding(value) => {
                write!(formatter, "winding number {value} is not integral")
            }
            TrimOracleError::NonFiniteWinding => {
                formatter.write_str("winding evaluation produced a non-finite value")
            }
            TrimOracleError::PeriodicWindingMismatch { wu, wv, detail } => {
                write!(
                    formatter,
                    "PERIODIC_WINDING_MISMATCH: (wu={wu}, wv={wv}) {detail}"
                )
            }
            TrimOracleError::TrimMeshDisagreement {
                leaked_triangles,
                first_leaked_index,
            } => write!(
                formatter,
                "TRIM_MESH_DISAGREEMENT: {leaked_triangles} leaked triangles (first index {first_leaked_index})"
            ),
        }
    }
}

impl TrimOracleError {
    /// Returns the stable machine-readable diagnostic code for this error.
    // INVARIANT (WHY): Callers must be able to branch on periodic winding and
    // trim-mesh disagreement codes without parsing free-form detail text.
    // Guarded by wrong_cylinder_winding_and_open_loops_fail_closed.
    pub fn code(&self) -> &'static str {
        match self {
            TrimOracleError::EmptyLoop => "EMPTY_LOOP",
            TrimOracleError::OpenLoop => "OPEN_LOOP",
            TrimOracleError::InvalidBezier => "INVALID_BEZIER",
            TrimOracleError::InvalidTolerance => "INVALID_TOLERANCE",
            TrimOracleError::NonIntegerWinding(_) => "NON_INTEGER_WINDING",
            TrimOracleError::NonFiniteWinding => "NON_FINITE_WINDING",
            TrimOracleError::PeriodicWindingMismatch { .. } => "PERIODIC_WINDING_MISMATCH",
            TrimOracleError::TrimMeshDisagreement { .. } => "TRIM_MESH_DISAGREEMENT",
        }
    }
}

impl std::error::Error for TrimOracleError {}

fn sub(a: Point2, b: Point2) -> Point2 {
    Point2::new(a.u - b.u, a.v - b.v)
}

fn dot(a: Point2, b: Point2) -> f64 {
    a.u * b.u + a.v * b.v
}

fn cross(a: Point2, b: Point2) -> f64 {
    a.u * b.v - a.v * b.u
}

fn distance(a: Point2, b: Point2) -> f64 {
    let delta = sub(a, b);
    (delta.u * delta.u + delta.v * delta.v).sqrt()
}

/// Distance from `point` to the closed segment `start -- end`.
fn point_segment_distance(point: Point2, start: Point2, end: Point2) -> f64 {
    let direction = sub(end, start);
    let length_squared = dot(direction, direction);
    if length_squared == 0.0 {
        return distance(point, start);
    }
    let projection = dot(sub(point, start), direction) / length_squared;
    let clamped = projection.clamp(0.0, 1.0);
    let closest = Point2::new(
        start.u + clamped * direction.u,
        start.v + clamped * direction.v,
    );
    distance(point, closest)
}

fn xy(point: Point2) -> [f64; 2] {
    [point.u, point.v]
}

/// Validates a positive, finite tolerance.
// INVARIANT (WHY): Non-finite or non-positive tolerances would make every
// closure and boundary comparison meaningless.
// Guarded by open_loop_and_invalid_inputs_fail_closed.
fn validate_tolerance(tolerance: f64) -> Result<(), TrimOracleError> {
    if tolerance.is_finite() && tolerance > 0.0 {
        Ok(())
    } else {
        Err(TrimOracleError::InvalidTolerance)
    }
}

/// Validates one Bezier segment before any geometric evaluation.
// INVARIANT (WHY): Every control point and rational weight must be finite and
// every weight strictly positive so the convex hull and arc-length bounds hold.
// Guarded by open_loop_and_invalid_inputs_fail_closed.
fn validate_bezier(bezier: &Bezier2D) -> Result<(), TrimOracleError> {
    if bezier.ctrl.len() < 2 {
        return Err(TrimOracleError::InvalidBezier);
    }
    let finite_ctrl = bezier
        .ctrl
        .iter()
        .all(|point| point.u.is_finite() && point.v.is_finite());
    if !finite_ctrl {
        return Err(TrimOracleError::InvalidBezier);
    }
    if let Some(weights) = &bezier.weights {
        let valid = weights.len() == bezier.ctrl.len()
            && weights
                .iter()
                .all(|weight| weight.is_finite() && *weight > 0.0);
        if !valid {
            return Err(TrimOracleError::InvalidBezier);
        }
    }
    Ok(())
}

/// Validates a closed loop, including endpoint continuity and segment shape.
// INVARIANT (WHY): An open or malformed trim loop cannot have a meaningful
// integer winding number, so it must fail closed with `OpenLoop` or
// `InvalidBezier`.
// Guarded by open_loop_and_invalid_inputs_fail_closed.
fn validate_loop(loop2d: &Loop2D, tolerance: f64) -> Result<(), TrimOracleError> {
    validate_tolerance(tolerance)?;
    if loop2d.segments.is_empty() {
        return Err(TrimOracleError::EmptyLoop);
    }
    loop2d.segments.iter().try_for_each(validate_bezier)?;
    let count = loop2d.segments.len();
    (0..count).try_for_each(|index| {
        let end = segment_end(&loop2d.segments[index])?;
        let next_start = segment_start(&loop2d.segments[(index + 1) % count])?;
        if distance(end, next_start) > tolerance {
            Err(TrimOracleError::OpenLoop)
        } else {
            Ok(())
        }
    })
}

fn segment_start(bezier: &Bezier2D) -> Result<Point2, TrimOracleError> {
    bezier
        .ctrl
        .first()
        .copied()
        .ok_or(TrimOracleError::InvalidBezier)
}

fn segment_end(bezier: &Bezier2D) -> Result<Point2, TrimOracleError> {
    bezier
        .ctrl
        .last()
        .copied()
        .ok_or(TrimOracleError::InvalidBezier)
}

/// Upper bound on the arc length of a Bezier segment.
///
/// For polynomial curves this is the control-polygon length. For rational
/// curves the control polygon is multiplied by `(w_max / w_min)^2`, which
/// bounds the rational speed-up over the polynomial control polygon.
// INVARIANT (WHY): The exclusion ellipse is only sound when its major axis is
// a true upper bound on every point's distance sum from the endpoints.
// Guarded by far_point_uses_zero_de_casteljau_splits.
fn arc_length_upper_bound(bezier: &Bezier2D) -> Result<f64, TrimOracleError> {
    let polygon_length = bezier
        .ctrl
        .windows(2)
        .map(|pair| {
            if let [first, second] = pair {
                distance(*first, *second)
            } else {
                0.0
            }
        })
        .sum::<f64>();
    let scale = match &bezier.weights {
        None => 1.0,
        Some(weights) => {
            let min = weights.iter().copied().fold(f64::INFINITY, f64::min);
            let max = weights.iter().copied().fold(0.0_f64, f64::max);
            if !(min.is_finite() && min > 0.0 && max.is_finite() && max > 0.0) {
                return Err(TrimOracleError::InvalidBezier);
            }
            let ratio = max / min;
            ratio * ratio
        }
    };
    let bound = polygon_length * scale;
    if bound.is_finite() {
        Ok(bound)
    } else {
        Err(TrimOracleError::NonFiniteWinding)
    }
}

/// Maximum distance of the control polygon from the chord segment.
///
/// Positive weights keep a rational Bezier curve inside the convex hull of its
/// control points, and distance to a convex set is convex, so this value also
/// bounds the distance of the curve itself from the chord.
// INVARIANT (WHY): A flatness estimate must be a sound bound on curve deviation
// so a chord shortcut can never skip a segment that wraps around the query.
// Guarded by curved_loop_subdivision_converges_to_exact_winding.
fn bezier_flatness(bezier: &Bezier2D) -> Result<f64, TrimOracleError> {
    let start = segment_start(bezier)?;
    let end = segment_end(bezier)?;
    let flatness = bezier
        .ctrl
        .iter()
        .skip(1)
        .take(bezier.ctrl.len().saturating_sub(2))
        .map(|point| point_segment_distance(*point, start, end))
        .fold(0.0_f64, f64::max);
    if flatness.is_finite() {
        Ok(flatness)
    } else {
        Err(TrimOracleError::NonFiniteWinding)
    }
}

fn segment_angle(start: Point2, end: Point2, query: Point2) -> f64 {
    let a = sub(start, query);
    let b = sub(end, query);
    cross(a, b).atan2(dot(a, b))
}

/// Splits a polynomial control polygon at `t = 0.5` by De Casteljau.
// INVARIANT (WHY): Subdivision must preserve the exact convex combination of
// control points at every level, including the shared midpoint endpoint.
// Guarded by curved_loop_subdivision_converges_to_exact_winding.
fn subdivide_polygon(points: &[Point2]) -> Result<(Vec<Point2>, Vec<Point2>), TrimOracleError> {
    if points.len() < 2 {
        return Err(TrimOracleError::InvalidBezier);
    }
    let mut levels = Vec::with_capacity(points.len());
    let mut current = points.to_vec();
    while current.len() > 1 {
        let next = current
            .windows(2)
            .map(|pair| {
                if let [first, second] = pair {
                    Point2::new(0.5 * (first.u + second.u), 0.5 * (first.v + second.v))
                } else {
                    Point2::new(0.0, 0.0)
                }
            })
            .collect::<Vec<_>>();
        levels.push(current);
        current = next;
    }
    let midpoint = current
        .first()
        .copied()
        .ok_or(TrimOracleError::InvalidBezier)?;
    let mut left: Vec<Point2> = levels
        .iter()
        .filter_map(|level| level.first().copied())
        .collect();
    left.push(midpoint);
    let mut right: Vec<Point2> = levels
        .iter()
        .filter_map(|level| level.last().copied())
        .collect();
    right.reverse();
    right.insert(0, midpoint);
    Ok((left, right))
}

/// Splits a homogeneous rational control polygon `[w*u, w*v, w]` at `t = 0.5`.
// INVARIANT (WHY): Rational subdivision must happen in homogeneous space so
// the resulting weights are the exact Bernstein weights, not unit weights.
// Guarded by rational_quarter_arc_midpoint_is_on_unit_circle.
fn subdivide_homogeneous(points: &[HomogeneousPoint]) -> Result<HomogeneousSplit, TrimOracleError> {
    if points.len() < 2 {
        return Err(TrimOracleError::InvalidBezier);
    }
    let mut levels = Vec::with_capacity(points.len());
    let mut current = points.to_vec();
    while current.len() > 1 {
        let next = current
            .windows(2)
            .map(|pair| {
                if let [first, second] = pair {
                    [
                        0.5 * (first[0] + second[0]),
                        0.5 * (first[1] + second[1]),
                        0.5 * (first[2] + second[2]),
                    ]
                } else {
                    [0.0, 0.0, 0.0]
                }
            })
            .collect::<Vec<_>>();
        levels.push(current);
        current = next;
    }
    let midpoint = current
        .first()
        .copied()
        .ok_or(TrimOracleError::InvalidBezier)?;
    let mut left: Vec<HomogeneousPoint> = levels
        .iter()
        .filter_map(|level| level.first().copied())
        .collect();
    left.push(midpoint);
    let mut right: Vec<HomogeneousPoint> = levels
        .iter()
        .filter_map(|level| level.last().copied())
        .collect();
    right.reverse();
    right.insert(0, midpoint);
    Ok((left, right))
}

fn homogeneous_to_bezier(points: Vec<HomogeneousPoint>) -> Result<Bezier2D, TrimOracleError> {
    let mut ctrl = Vec::with_capacity(points.len());
    let mut weights = Vec::with_capacity(points.len());
    for [x, y, weight] in points {
        if !(weight.is_finite() && weight > 0.0) {
            return Err(TrimOracleError::InvalidBezier);
        }
        let point = Point2::new(x / weight, y / weight);
        if !(point.u.is_finite() && point.v.is_finite()) {
            return Err(TrimOracleError::NonFiniteWinding);
        }
        ctrl.push(point);
        weights.push(weight);
    }
    Ok(Bezier2D {
        ctrl,
        weights: Some(weights),
    })
}

/// Splits one Bezier segment at `t = 0.5`.
// INVARIANT (WHY): Polynomial and rational segments must share the same split
// contract so winding and flattening recursion see exact sub-curves.
// Guarded by rational_quarter_arc_midpoint_is_on_unit_circle.
fn subdivide_half(bezier: &Bezier2D) -> Result<(Bezier2D, Bezier2D), TrimOracleError> {
    match &bezier.weights {
        None => {
            let (left, right) = subdivide_polygon(&bezier.ctrl)?;
            Ok((
                Bezier2D {
                    ctrl: left,
                    weights: None,
                },
                Bezier2D {
                    ctrl: right,
                    weights: None,
                },
            ))
        }
        Some(weights) => {
            if weights.len() != bezier.ctrl.len() {
                return Err(TrimOracleError::InvalidBezier);
            }
            let homogeneous = bezier
                .ctrl
                .iter()
                .zip(weights.iter())
                .map(|(point, weight)| [point.u * weight, point.v * weight, *weight])
                .collect::<Vec<_>>();
            let (left, right) = subdivide_homogeneous(&homogeneous)?;
            Ok((homogeneous_to_bezier(left)?, homogeneous_to_bezier(right)?))
        }
    }
}

/// Signed angular contribution of one Bezier segment around `query`.
///
/// `Ok(None)` means the query is within the boundary band of this segment.
// INVARIANT (WHY): The ellipse shortcut must be taken without subdivision when
// the query is provably outside the segment's exclusion ellipse, and a
// boundary hit must short-circuit every enclosing recursion level.
// Guarded by far_point_uses_zero_de_casteljau_splits.
fn segment_contribution(
    bezier: &Bezier2D,
    query: Point2,
    tolerance: f64,
    depth: usize,
    check_boundary: bool,
    stats: &mut BaoWindingStats,
) -> Result<Option<f64>, TrimOracleError> {
    let start = segment_start(bezier)?;
    let end = segment_end(bezier)?;
    let start_distance = distance(query, start);
    let end_distance = distance(query, end);
    if check_boundary && (start_distance <= tolerance || end_distance <= tolerance) {
        stats.boundary_hits += 1;
        return Ok(None);
    }
    let length_bound = arc_length_upper_bound(bezier)?;
    let distance_sum = start_distance + end_distance;
    let eps_guard = tolerance * (1.0 + length_bound);
    if !(distance_sum.is_finite() && eps_guard.is_finite()) {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    if distance_sum > length_bound + 4.0 * eps_guard {
        stats.ellipse_shortcuts += 1;
        return Ok(Some(segment_angle(start, end, query)));
    }
    let flatness = bezier_flatness(bezier)?;
    let chord_distance = point_segment_distance(query, start, end);
    let flat_stop = tolerance * FLATNESS_STOP_FACTOR;
    if flatness <= flat_stop || depth >= MAX_WINDING_DEPTH {
        if check_boundary && chord_distance <= tolerance {
            stats.boundary_hits += 1;
            return Ok(None);
        }
        if check_boundary && depth >= MAX_WINDING_DEPTH {
            let near_control = bezier
                .ctrl
                .iter()
                .any(|point| distance(query, *point) <= tolerance);
            if near_control {
                stats.boundary_hits += 1;
                return Ok(None);
            }
        }
        return Ok(Some(segment_angle(start, end, query)));
    }
    let (left, right) = subdivide_half(bezier)?;
    stats.de_casteljau_splits += 1;
    let Some(left_angle) =
        segment_contribution(&left, query, tolerance, depth + 1, check_boundary, stats)?
    else {
        return Ok(None);
    };
    let Some(right_angle) =
        segment_contribution(&right, query, tolerance, depth + 1, check_boundary, stats)?
    else {
        return Ok(None);
    };
    Ok(Some(left_angle + right_angle))
}

/// Evaluates the Bao ellipse-bound winding number of `query` around `loop2d`.
///
/// Returns [`Containment2D::OnBoundary`] when the query lies within `tolerance`
/// of the loop, [`Containment2D::Inside`] with the signed integer winding
/// number otherwise (positive for counter-clockwise loops), and
/// [`TrimOracleError::OpenLoop`] if consecutive segments do not close.
// INVARIANT (WHY): The winding number must be an exact signed integer for every
// closed polynomial or rational loop, independent of SE(2) placement and
// uniform scale.
// Guarded by se2_and_scale_invariance_hold_for_all_tolerances.
pub fn bao_winding_number(
    query: Point2,
    loop2d: &Loop2D,
    tolerance: f64,
) -> Result<Containment2D, TrimOracleError> {
    bao_winding_number_with_stats(query, loop2d, tolerance).map(|(containment, _)| containment)
}

/// Evaluates the Bao winding number and returns the subdivision counters.
///
/// The counters make the ellipse shortcut observable in tests and receipts
/// without changing the classification semantics of [`bao_winding_number`].
// INVARIANT (WHY): Far queries must resolve every segment through the ellipse
// exclusion test with zero De Casteljau splits.
// Guarded by far_point_uses_zero_de_casteljau_splits.
pub fn bao_winding_number_with_stats(
    query: Point2,
    loop2d: &Loop2D,
    tolerance: f64,
) -> Result<(Containment2D, BaoWindingStats), TrimOracleError> {
    evaluate_winding_masked(query, loop2d, tolerance, None)
}

/// Evaluates winding while optionally disabling boundary classification for
/// artificial closure segments introduced by periodic covering-space lifting.
// INVARIANT (WHY): Artificial seam or pole closure segments must contribute
// winding angle without turning an interior query into `OnBoundary`; real trim
// segments still retain full boundary tolerance classification.
// Guarded by spherical_polar_caps_and_band_classify_correctly.
pub(crate) fn evaluate_winding_masked(
    query: Point2,
    loop2d: &Loop2D,
    tolerance: f64,
    boundary_mask: Option<&[bool]>,
) -> Result<(Containment2D, BaoWindingStats), TrimOracleError> {
    validate_loop(loop2d, tolerance)?;
    if let Some(mask) = boundary_mask
        && mask.len() != loop2d.segments.len()
    {
        return Err(TrimOracleError::InvalidBezier);
    }
    if !(query.u.is_finite() && query.v.is_finite()) {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    let mut stats = BaoWindingStats::default();
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    let mut on_boundary = false;
    for (index, segment) in loop2d.segments.iter().enumerate() {
        let check_boundary = boundary_mask
            .and_then(|mask| mask.get(index).copied())
            .unwrap_or(true);
        let contribution =
            segment_contribution(segment, query, tolerance, 0, check_boundary, &mut stats)?;
        let Some(angle) = contribution else {
            on_boundary = true;
            break;
        };
        if !angle.is_finite() {
            return Err(TrimOracleError::NonFiniteWinding);
        }
        let next = sum + angle;
        if sum.abs() >= angle.abs() {
            compensation += (sum - next) + angle;
        } else {
            compensation += (angle - next) + sum;
        }
        sum = next;
    }
    if on_boundary {
        return Ok((Containment2D::OnBoundary, stats));
    }
    let total = sum + compensation;
    let winding = total / std::f64::consts::TAU;
    if !winding.is_finite() {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    let rounded = winding.round();
    let in_integer_range = rounded >= i32::MIN as f64 && rounded <= i32::MAX as f64;
    if !in_integer_range || (winding - rounded).abs() > NON_INTEGER_WINDING_TOLERANCE {
        return Err(TrimOracleError::NonIntegerWinding(winding));
    }
    let value = rounded as i32;
    let containment = if value == 0 {
        Containment2D::Outside
    } else {
        Containment2D::Inside(value)
    };
    Ok((containment, stats))
}

/// One flattened chord of a 2D Bezier loop.
#[derive(Clone, Copy, Debug)]
struct SubSegment {
    start: Point2,
    end: Point2,
}

fn points_within(first: Point2, second: Point2, tolerance: f64) -> bool {
    if tolerance <= 0.0 {
        first.u == second.u && first.v == second.v
    } else {
        distance(first, second) <= tolerance
    }
}

/// Adaptively flattens one Bezier segment into chords.
// INVARIANT (WHY): Flattening must stop at the requested flatness tolerance or
// the fixed depth limit, and must never emit zero-length chords that would
// create spurious endpoint intersections.
// Guarded by figure_eight_detects_center_crossing.
fn flatten_segment(
    bezier: &Bezier2D,
    flatness_tolerance: f64,
    depth: usize,
    output: &mut Vec<SubSegment>,
) {
    let (Some(start), Some(end)) = (bezier.ctrl.first().copied(), bezier.ctrl.last().copied())
    else {
        return;
    };
    let Ok(flatness) = bezier_flatness(bezier) else {
        return;
    };
    if depth >= MAX_FLATTEN_DEPTH || flatness <= flatness_tolerance {
        if start.u != end.u || start.v != end.v {
            output.push(SubSegment { start, end });
        }
        return;
    }
    if let Ok((left, right)) = subdivide_half(bezier) {
        flatten_segment(&left, flatness_tolerance, depth + 1, output);
        flatten_segment(&right, flatness_tolerance, depth + 1, output);
    }
}

fn aabb_overlap(first: SubSegment, second: SubSegment) -> bool {
    let first_min_u = first.start.u.min(first.end.u);
    let first_max_u = first.start.u.max(first.end.u);
    let first_min_v = first.start.v.min(first.end.v);
    let first_max_v = first.start.v.max(first.end.v);
    let second_min_u = second.start.u.min(second.end.u);
    let second_max_u = second.start.u.max(second.end.u);
    let second_min_v = second.start.v.min(second.end.v);
    let second_max_v = second.start.v.max(second.end.v);
    first_min_u <= second_max_u
        && second_min_u <= first_max_u
        && first_min_v <= second_max_v
        && second_min_v <= first_max_v
}

fn point_on_segment(point: Point2, start: Point2, end: Point2) -> bool {
    orient2d(xy(start), xy(end), xy(point)) == 0
        && point.u >= start.u.min(end.u)
        && point.u <= start.u.max(end.u)
        && point.v >= start.v.min(end.v)
        && point.v <= start.v.max(end.v)
}

/// Exact intersection test between two closed 2D segments.
// INVARIANT (WHY): Crossing, endpoint touch, and collinear overlap must all be
// recognized with exact orientation signs rather than a floating-point slack.
// Guarded by non_adjacent_collinear_overlap_is_caught.
fn segment_intersection(
    first_start: Point2,
    first_end: Point2,
    second_start: Point2,
    second_end: Point2,
) -> Option<Point2> {
    let first_side_start = orient2d(xy(first_start), xy(first_end), xy(second_start));
    let first_side_end = orient2d(xy(first_start), xy(first_end), xy(second_end));
    let second_side_start = orient2d(xy(second_start), xy(second_end), xy(first_start));
    let second_side_end = orient2d(xy(second_start), xy(second_end), xy(first_end));
    let proper_crossing =
        first_side_start * first_side_end < 0 && second_side_start * second_side_end < 0;
    if proper_crossing {
        let first_direction = sub(first_end, first_start);
        let second_direction = sub(second_end, second_start);
        let denominator = cross(first_direction, second_direction);
        if denominator == 0.0 || !denominator.is_finite() {
            return None;
        }
        let parameter = cross(sub(second_start, first_start), second_direction) / denominator;
        let point = Point2::new(
            first_start.u + parameter * first_direction.u,
            first_start.v + parameter * first_direction.v,
        );
        return (point.u.is_finite() && point.v.is_finite()).then_some(point);
    }
    if point_on_segment(second_start, first_start, first_end) {
        return Some(second_start);
    }
    if point_on_segment(second_end, first_start, first_end) {
        return Some(second_end);
    }
    if point_on_segment(first_start, second_start, second_end) {
        return Some(first_start);
    }
    if point_on_segment(first_end, second_start, second_end) {
        return Some(first_end);
    }
    None
}

/// Detects an adjacent pair of chords that folds back 180 degrees over itself.
// INVARIANT (WHY): Two consecutive flattened chords that retrace the same
// straight line must count as a self-overlap even though they share a vertex.
// Guarded by adjacent_fold_back_segment_is_caught.
fn adjacent_fold_back(first: SubSegment, second: SubSegment, tolerance: f64) -> Option<Point2> {
    if !points_within(first.end, second.start, tolerance) {
        return None;
    }
    let first_direction = sub(first.end, first.start);
    let second_direction = sub(second.end, second.start);
    let first_length = dot(first_direction, first_direction).sqrt();
    let second_length = dot(second_direction, second_direction).sqrt();
    if first_length == 0.0 || second_length == 0.0 {
        return None;
    }
    if orient2d(xy(first.start), xy(first.end), xy(second.end)) != 0 {
        return None;
    }
    (dot(first_direction, second_direction) < 0.0).then_some(first.end)
}

fn record_crossing(crossings: &mut Vec<Point2>, point: Point2, merge_tolerance: f64) {
    let duplicate = crossings
        .iter()
        .any(|existing| points_within(*existing, point, merge_tolerance));
    if !duplicate {
        crossings.push(point);
    }
}

/// Detects self-intersections of a 2D Bezier trim loop.
///
/// Each segment is adaptively flattened to at most `flatness_tolerance`
/// deviation (depth limited to 12). Non-adjacent chords whose bounding boxes
/// overlap are tested with the exact orientation predicate, covering proper
/// crossings, endpoint touches, and collinear overlaps. Consecutive chords are
/// tested separately for a 180-degree fold-back. Invalid input or a non-positive
/// tolerance fails closed by reporting a self-intersection.
// INVARIANT (WHY): A self-intersecting p-curve must be flagged from exact
// predicate signs so it cannot be silently accepted as a simple trim loop.
// Guarded by figure_eight_detects_center_crossing.
pub fn detect_pcurve_self_intersection(
    loop2d: &Loop2D,
    flatness_tolerance: f64,
) -> PcurveSelfIntersectionReport {
    let invalid = PcurveSelfIntersectionReport {
        has_self_intersection: true,
        crossing_count: 1,
        first_crossing: None,
    };
    if loop2d.segments.is_empty() {
        return PcurveSelfIntersectionReport {
            has_self_intersection: false,
            crossing_count: 0,
            first_crossing: None,
        };
    }
    if !(flatness_tolerance.is_finite() && flatness_tolerance > 0.0) {
        return invalid;
    }
    if loop2d
        .segments
        .iter()
        .any(|segment| validate_bezier(segment).is_err())
    {
        return invalid;
    }
    let mut chords = Vec::new();
    for segment in &loop2d.segments {
        flatten_segment(segment, flatness_tolerance, 0, &mut chords);
    }
    let count = chords.len();
    if count < 2 {
        return PcurveSelfIntersectionReport {
            has_self_intersection: false,
            crossing_count: 0,
            first_crossing: None,
        };
    }
    let merge_tolerance = flatness_tolerance * 0.25;
    let mut crossings: Vec<Point2> = Vec::new();
    for first_index in 0..count {
        for second_index in (first_index + 1)..count {
            let first = chords[first_index];
            let second = chords[second_index];
            let adjacent =
                second_index == first_index + 1 || (first_index == 0 && second_index + 1 == count);
            if adjacent {
                let (before, after) = if second_index == first_index + 1 {
                    (first, second)
                } else {
                    (second, first)
                };
                if let Some(point) = adjacent_fold_back(before, after, flatness_tolerance) {
                    record_crossing(&mut crossings, point, merge_tolerance);
                }
            } else if aabb_overlap(first, second)
                && let Some(point) =
                    segment_intersection(first.start, first.end, second.start, second.end)
            {
                record_crossing(&mut crossings, point, merge_tolerance);
            }
        }
    }
    let crossing_count = crossings.len();
    PcurveSelfIntersectionReport {
        has_self_intersection: crossing_count > 0,
        crossing_count,
        first_crossing: crossings.first().copied(),
    }
}

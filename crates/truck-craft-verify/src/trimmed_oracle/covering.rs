//! Universal covering-space lifting and trim-mesh agreement for parameter-space
//! trim loops on planar, cylindrical, spherical, and toroidal domains.
//!
//! A trim loop on a periodic domain is lifted segment by segment to the
//! universal covering space `R^2` by translating each following Bezier segment
//! by an integer multiple of the domain period. The net endpoint displacement
//! of the lifted chain is the integer winding vector `(wu, wv)`. Containment
//! queries on local loops sum Bouligand--Bao winding numbers over the lattice
//! translates of the lifted loop, while non-contractible polar-cap loops are
//! closed at the polar boundary with artificial segments whose boundary band is
//! disabled so only real trim segments can produce `OnBoundary`.

use super::bao_2d::{
    Bezier2D, Containment2D, Loop2D, Point2, TrimOracleError, evaluate_winding_masked,
};
use std::fmt;

/// Maximum number of lattice copies considered for one query point.
const MAX_LATTICE_COPIES: usize = 256;
/// Explanatory phrase for unsupported non-contractible containment queries.
const UNSUPPORTED_NON_CONTRACTIBLE: &str =
    "non-contractible loop winding is not supported for containment queries";

/// Parameter domain topology on which trim loops live.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PeriodicDomain {
    /// An ordinary non-periodic 2D parameter plane.
    Planar,
    /// A cylinder periodic in `u` with no compactification in `v`.
    Cylindrical {
        /// Positive `u` period.
        u_period: f64,
    },
    /// A sphere parameterized by periodic `u` and latitude-like `v` bounds.
    Spherical {
        /// Positive `u` period.
        u_period: f64,
        /// Lower polar boundary in `v`.
        v_min: f64,
        /// Upper polar boundary in `v`.
        v_max: f64,
    },
    /// A torus periodic in both `u` and `v`.
    Toroidal {
        /// Positive `u` period.
        u_period: f64,
        /// Positive `v` period.
        v_period: f64,
    },
}

impl PeriodicDomain {
    /// Returns the `u` period when the domain is periodic in `u`.
    pub fn u_period(&self) -> Option<f64> {
        match self {
            PeriodicDomain::Planar => None,
            PeriodicDomain::Cylindrical { u_period }
            | PeriodicDomain::Spherical { u_period, .. }
            | PeriodicDomain::Toroidal { u_period, .. } => Some(*u_period),
        }
    }

    /// Returns the `v` period when the domain is periodic in `v`.
    pub fn v_period(&self) -> Option<f64> {
        match self {
            PeriodicDomain::Toroidal { v_period, .. } => Some(*v_period),
            PeriodicDomain::Planar
            | PeriodicDomain::Cylindrical { .. }
            | PeriodicDomain::Spherical { .. } => None,
        }
    }

    /// Validates the period and bound values of the domain.
    // INVARIANT (WHY): Non-positive or non-finite periods make lattice shifts
    // undefined, and invalid spherical bounds make polar closures impossible.
    // Guarded by wrong_cylinder_winding_and_open_loops_fail_closed.
    pub fn validate(&self) -> Result<(), TrimOracleError> {
        match self {
            PeriodicDomain::Planar => Ok(()),
            PeriodicDomain::Cylindrical { u_period } => validate_period(*u_period),
            PeriodicDomain::Spherical {
                u_period,
                v_min,
                v_max,
            } => {
                validate_period(*u_period)?;
                if v_min.is_finite() && v_max.is_finite() && v_min < v_max {
                    Ok(())
                } else {
                    Err(TrimOracleError::InvalidTolerance)
                }
            }
            PeriodicDomain::Toroidal { u_period, v_period } => {
                validate_period(*u_period)?;
                validate_period(*v_period)
            }
        }
    }
}

impl fmt::Display for PeriodicDomain {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PeriodicDomain::Planar => formatter.write_str("planar"),
            PeriodicDomain::Cylindrical { .. } => formatter.write_str("cylindrical"),
            PeriodicDomain::Spherical { .. } => formatter.write_str("spherical"),
            PeriodicDomain::Toroidal { .. } => formatter.write_str("toroidal"),
        }
    }
}

/// Integer winding vector of a trim loop on a periodic domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoveringWinding {
    /// Signed winding along the periodic `u` axis.
    pub wu: i32,
    /// Signed winding along the periodic `v` axis.
    pub wv: i32,
}

/// Agreement report between UV mesh triangles and the trimmed parameter region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrimMeshAgreementReport {
    /// Number of mesh triangles examined.
    pub checked_triangles: usize,
    /// Number of triangles whose centroid leaked outside the trim region.
    pub leaked_triangles: usize,
    /// Largest leak depth among leaked triangle centroids.
    pub max_leak_distance: f64,
    /// Zero-based index of the first leaked triangle, if any.
    pub first_leaked_index: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct Bounds2 {
    min_u: f64,
    max_u: f64,
    min_v: f64,
    max_v: f64,
}

fn validate_period(period: f64) -> Result<(), TrimOracleError> {
    if period.is_finite() && period > 0.0 {
        Ok(())
    } else {
        Err(TrimOracleError::InvalidTolerance)
    }
}

fn validate_tolerance(tolerance: f64) -> Result<(), TrimOracleError> {
    if tolerance.is_finite() && tolerance > 0.0 {
        Ok(())
    } else {
        Err(TrimOracleError::InvalidTolerance)
    }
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

fn validate_segment(bezier: &Bezier2D) -> Result<(), TrimOracleError> {
    if bezier.ctrl.len() < 2
        || bezier
            .ctrl
            .iter()
            .any(|point| !(point.u.is_finite() && point.v.is_finite()))
    {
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

// INVARIANT (WHY): Empty or malformed trim loops cannot be lifted to a closed
// covering-space cycle or used as mesh trim boundaries.
// Guarded by wrong_cylinder_winding_and_open_loops_fail_closed.
fn validate_input_loop(loop2d: &Loop2D) -> Result<(), TrimOracleError> {
    if loop2d.segments.is_empty() {
        return Err(TrimOracleError::EmptyLoop);
    }
    loop2d.segments.iter().try_for_each(validate_segment)
}

fn translate_point(point: Point2, du: f64, dv: f64) -> Point2 {
    Point2::new(point.u + du, point.v + dv)
}

fn translate_segment(segment: &Bezier2D, du: f64, dv: f64) -> Bezier2D {
    Bezier2D {
        ctrl: segment
            .ctrl
            .iter()
            .map(|point| translate_point(*point, du, dv))
            .collect(),
        weights: segment.weights.clone(),
    }
}

fn translate_loop(loop2d: &Loop2D, du: f64, dv: f64) -> Loop2D {
    Loop2D {
        segments: loop2d
            .segments
            .iter()
            .map(|segment| translate_segment(segment, du, dv))
            .collect(),
    }
}

fn linear_segment(start: Point2, end: Point2) -> Bezier2D {
    Bezier2D {
        ctrl: vec![start, end],
        weights: None,
    }
}

fn distance(first: Point2, second: Point2) -> f64 {
    let du = first.u - second.u;
    let dv = first.v - second.v;
    (du * du + dv * dv).sqrt()
}

fn point_segment_distance(point: Point2, start: Point2, end: Point2) -> f64 {
    let direction_u = end.u - start.u;
    let direction_v = end.v - start.v;
    let length_squared = direction_u * direction_u + direction_v * direction_v;
    if length_squared == 0.0 {
        return distance(point, start);
    }
    let offset_u = point.u - start.u;
    let offset_v = point.v - start.v;
    let projection = (offset_u * direction_u + offset_v * direction_v) / length_squared;
    let clamped = projection.clamp(0.0, 1.0);
    let closest = Point2::new(
        start.u + clamped * direction_u,
        start.v + clamped * direction_v,
    );
    distance(point, closest)
}

// INVARIANT (WHY): Lattice shifts must be rounded to exact integers and the
// residual checked against tolerance so non-matching endpoints fail closed
// rather than being silently snapped onto the wrong period.
// Guarded by seam_crossing_cylinder_loop_unwraps_and_classifies_both_sides.
fn rounded_lattice(delta: f64, period: f64) -> Result<(i64, f64), TrimOracleError> {
    let ratio = delta / period;
    if !ratio.is_finite() {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    let rounded = ratio.round();
    if rounded < i64::MIN as f64 || rounded > i64::MAX as f64 {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    let shift = rounded as i64;
    let residual = (delta - rounded * period).abs();
    if residual.is_finite() {
        Ok((shift, residual))
    } else {
        Err(TrimOracleError::NonFiniteWinding)
    }
}

fn period_offset(shift: i64, period: f64) -> Result<f64, TrimOracleError> {
    let offset = shift as f64 * period;
    if offset.is_finite() {
        Ok(offset)
    } else {
        Err(TrimOracleError::NonFiniteWinding)
    }
}

fn clamp_i32(value: i64) -> i32 {
    if value > i32::MAX as i64 {
        i32::MAX
    } else if value < i32::MIN as i64 {
        i32::MIN
    } else {
        value as i32
    }
}

fn checked_winding(value: i64) -> Result<i32, TrimOracleError> {
    if value >= i32::MIN as i64 && value <= i32::MAX as i64 {
        Ok(value as i32)
    } else {
        Err(TrimOracleError::NonFiniteWinding)
    }
}

// INVARIANT (WHY): The loop must be lifted continuously segment by segment;
// discontinuity beyond tolerance in any coordinate means the input is not a
// closed trim loop on the requested covering space.
// Guarded by seam_crossing_cylinder_loop_unwraps_and_classifies_both_sides.
pub fn unwrap_periodic_loop(
    domain: &PeriodicDomain,
    loop2d: &Loop2D,
    tolerance: f64,
) -> Result<(Loop2D, CoveringWinding), TrimOracleError> {
    domain.validate()?;
    validate_tolerance(tolerance)?;
    validate_input_loop(loop2d)?;
    let u_period = domain.u_period();
    let v_period = domain.v_period();
    let mut segments = loop2d.segments.iter();
    let Some(first) = segments.next() else {
        return Err(TrimOracleError::EmptyLoop);
    };
    let start_point = segment_start(first)?;
    let mut previous_end = segment_end(first)?;
    let mut unwrapped = Vec::with_capacity(loop2d.segments.len());
    unwrapped.push(first.clone());
    for segment in segments {
        let current_start = segment_start(segment)?;
        let (du, residual_u) = match u_period {
            Some(period) => {
                let (shift, residual) = rounded_lattice(previous_end.u - current_start.u, period)?;
                (period_offset(shift, period)?, residual)
            }
            None => (0.0, (previous_end.u - current_start.u).abs()),
        };
        let (dv, residual_v) = match v_period {
            Some(period) => {
                let (shift, residual) = rounded_lattice(previous_end.v - current_start.v, period)?;
                (period_offset(shift, period)?, residual)
            }
            None => (0.0, (previous_end.v - current_start.v).abs()),
        };
        if residual_u > tolerance || residual_v > tolerance {
            return Err(TrimOracleError::OpenLoop);
        }
        let shifted = translate_segment(segment, du, dv);
        previous_end = segment_end(&shifted)?;
        unwrapped.push(shifted);
    }
    let (wu_shift, residual_u) = match u_period {
        Some(period) => rounded_lattice(previous_end.u - start_point.u, period)?,
        None => (0, (previous_end.u - start_point.u).abs()),
    };
    let (wv_shift, residual_v) = match v_period {
        Some(period) => rounded_lattice(previous_end.v - start_point.v, period)?,
        None => (0, (previous_end.v - start_point.v).abs()),
    };
    let u_periodic = u_period.is_some();
    let v_periodic = v_period.is_some();
    let closure_error =
        (u_periodic && residual_u > tolerance) || (v_periodic && residual_v > tolerance);
    if closure_error {
        return Err(TrimOracleError::PeriodicWindingMismatch {
            wu: clamp_i32(wu_shift),
            wv: clamp_i32(wv_shift),
            detail: format!("lifted loop endpoint residual exceeds tolerance {tolerance:e}"),
        });
    }
    if (!u_periodic && residual_u > tolerance) || (!v_periodic && residual_v > tolerance) {
        return Err(TrimOracleError::OpenLoop);
    }
    let winding = CoveringWinding {
        wu: checked_winding(wu_shift)?,
        wv: checked_winding(wv_shift)?,
    };
    Ok((
        Loop2D {
            segments: unwrapped,
        },
        winding,
    ))
}

// INVARIANT (WHY): Domain topology restricts which integer winding vectors can
// bound a local face; violating loops must fail with an explicit mismatch.
// Guarded by wrong_cylinder_winding_and_open_loops_fail_closed.
fn validate_topology_winding(
    domain: &PeriodicDomain,
    winding: CoveringWinding,
) -> Result<(), TrimOracleError> {
    match domain {
        PeriodicDomain::Planar => {
            if winding.wu == 0 && winding.wv == 0 {
                Ok(())
            } else {
                Err(TrimOracleError::PeriodicWindingMismatch {
                    wu: winding.wu,
                    wv: winding.wv,
                    detail: "planar loops must have zero winding".to_string(),
                })
            }
        }
        PeriodicDomain::Cylindrical { .. } => {
            if winding.wv != 0 {
                Err(TrimOracleError::PeriodicWindingMismatch {
                    wu: winding.wu,
                    wv: winding.wv,
                    detail: "cylindrical loops cannot wind in v".to_string(),
                })
            } else if winding.wu.unsigned_abs() > 1 {
                Err(TrimOracleError::PeriodicWindingMismatch {
                    wu: winding.wu,
                    wv: winding.wv,
                    detail: "cylindrical loops may wind at most once around the axis".to_string(),
                })
            } else {
                Ok(())
            }
        }
        PeriodicDomain::Spherical { .. } => {
            if winding.wv != 0 {
                Err(TrimOracleError::PeriodicWindingMismatch {
                    wu: winding.wu,
                    wv: winding.wv,
                    detail: "spherical loops cannot wind in v".to_string(),
                })
            } else if winding.wu.unsigned_abs() > 1 {
                Err(TrimOracleError::PeriodicWindingMismatch {
                    wu: winding.wu,
                    wv: winding.wv,
                    detail: "spherical polar loops may wind at most once in u".to_string(),
                })
            } else {
                Ok(())
            }
        }
        PeriodicDomain::Toroidal { .. } => Ok(()),
    }
}

// INVARIANT (WHY): Every periodic loop must be unwrapped and checked against
// the domain topology so invalid winding vectors are rejected before any
// containment or mesh-agreement query uses them.
// Guarded by wrong_cylinder_winding_and_open_loops_fail_closed.
pub fn audit_periodic_winding(
    domain: &PeriodicDomain,
    loop2d: &Loop2D,
    tolerance: f64,
) -> Result<CoveringWinding, TrimOracleError> {
    let (_, winding) = unwrap_periodic_loop(domain, loop2d, tolerance)?;
    validate_topology_winding(domain, winding)?;
    Ok(winding)
}
fn loop_bounds(loop2d: &Loop2D) -> Result<Bounds2, TrimOracleError> {
    let mut points = loop2d
        .segments
        .iter()
        .flat_map(|segment| segment.ctrl.iter().copied());
    let Some(first) = points.next() else {
        return Err(TrimOracleError::EmptyLoop);
    };
    let bounds = points.fold(
        Bounds2 {
            min_u: first.u,
            max_u: first.u,
            min_v: first.v,
            max_v: first.v,
        },
        |current, point| Bounds2 {
            min_u: current.min_u.min(point.u),
            max_u: current.max_u.max(point.u),
            min_v: current.min_v.min(point.v),
            max_v: current.max_v.max(point.v),
        },
    );
    let finite = bounds.min_u.is_finite()
        && bounds.max_u.is_finite()
        && bounds.min_v.is_finite()
        && bounds.max_v.is_finite();
    if finite {
        Ok(bounds)
    } else {
        Err(TrimOracleError::NonFiniteWinding)
    }
}

fn bounds_extent(bounds: Bounds2) -> f64 {
    bounds
        .min_u
        .abs()
        .max(bounds.max_u.abs())
        .max(bounds.min_v.abs())
        .max(bounds.max_v.abs())
}

// INVARIANT (WHY): Lattice copy indices must cover every translated closed
// curve whose bounding box can contain the query within tolerance, without
// iterating an unbounded number of copies for malformed spans.
// Guarded by seam_crossing_cylinder_loop_unwraps_and_classifies_both_sides.
fn shift_range(
    query_coordinate: f64,
    min_coordinate: f64,
    max_coordinate: f64,
    margin: f64,
    period: Option<f64>,
) -> Result<(i64, i64), TrimOracleError> {
    let Some(period) = period else {
        let inside = query_coordinate >= min_coordinate - margin
            && query_coordinate <= max_coordinate + margin;
        return Ok(if inside { (0, 0) } else { (1, 0) });
    };
    let lower = ((query_coordinate - max_coordinate - margin) / period).ceil();
    let upper = ((query_coordinate - min_coordinate + margin) / period).floor();
    if !(lower.is_finite() && upper.is_finite()) {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    if lower > upper {
        return Ok((1, 0));
    }
    if lower < i64::MIN as f64 || upper > i64::MAX as f64 {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    let lower_index = lower as i64;
    let upper_index = upper as i64;
    let count = upper_index
        .checked_sub(lower_index)
        .and_then(|span| span.checked_add(1))
        .ok_or(TrimOracleError::NonFiniteWinding)?;
    if count <= 0 || count as usize > MAX_LATTICE_COPIES {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    Ok((lower_index, upper_index))
}

fn add_winding(total: &mut i32, contribution: i32) -> Result<(), TrimOracleError> {
    *total = total
        .checked_add(contribution)
        .ok_or(TrimOracleError::NonFiniteWinding)?;
    Ok(())
}

/// Evaluates a closed Bezier loop on a periodic domain by summing Bao winding
/// numbers over all lattice translates that can contain `query`.
// INVARIANT (WHY): A seam-crossing local loop must give the same containment
// regardless of which periodic copy of the query coordinate is used, and only
// real trim segments may trigger `OnBoundary`.
// Guarded by seam_crossing_cylinder_loop_unwraps_and_classifies_both_sides.
fn evaluate_closed_loop_copies(
    domain: &PeriodicDomain,
    closed_loop: &Loop2D,
    boundary_mask: Option<&[bool]>,
    query: Point2,
    tolerance: f64,
) -> Result<Containment2D, TrimOracleError> {
    let bounds = loop_bounds(closed_loop)?;
    let margin = tolerance * 16.0 + 1.0e-12 * (1.0 + bounds_extent(bounds));
    let (u_low, u_high) = shift_range(
        query.u,
        bounds.min_u,
        bounds.max_u,
        margin,
        domain.u_period(),
    )?;
    let (v_low, v_high) = shift_range(
        query.v,
        bounds.min_v,
        bounds.max_v,
        margin,
        domain.v_period(),
    )?;
    if u_low > u_high || v_low > v_high {
        return Ok(Containment2D::Outside);
    }
    let evaluation_query = if boundary_mask.is_some() {
        Point2::new(query.u + tolerance * 1.0e-3, query.v)
    } else {
        query
    };
    let mut total = 0_i32;
    for ku in u_low..=u_high {
        let du = match domain.u_period() {
            Some(period) => period_offset(ku, period)?,
            None => 0.0,
        };
        for kv in v_low..=v_high {
            let dv = match domain.v_period() {
                Some(period) => period_offset(kv, period)?,
                None => 0.0,
            };
            let shifted = translate_loop(closed_loop, du, dv);
            let (containment, _) =
                evaluate_winding_masked(evaluation_query, &shifted, tolerance, boundary_mask)?;
            match containment {
                Containment2D::OnBoundary => return Ok(Containment2D::OnBoundary),
                Containment2D::Outside => {}
                Containment2D::Inside(value) => add_winding(&mut total, value)?,
            }
        }
    }
    Ok(if total == 0 {
        Containment2D::Outside
    } else {
        Containment2D::Inside(total)
    })
}

/// Closes a lifted non-contractible loop along the polar wall `wall_v`.
// INVARIANT (WHY): A winding-once loop is open in the covering plane, so a
// deterministic closure path to the polar wall is required before Bao winding
// can classify its enclosed cap or band region.
// Guarded by spherical_polar_caps_and_band_classify_correctly.
fn close_loop_at_wall(
    lifted: &Loop2D,
    wall_v: f64,
) -> Result<(Loop2D, Vec<bool>), TrimOracleError> {
    let first = lifted.segments.first().ok_or(TrimOracleError::EmptyLoop)?;
    let last = lifted.segments.last().ok_or(TrimOracleError::EmptyLoop)?;
    let start = segment_start(first)?;
    let end = segment_end(last)?;
    let mut segments = lifted.segments.clone();
    let mut mask = vec![true; segments.len()];
    segments.push(linear_segment(end, Point2::new(end.u, wall_v)));
    segments.push(linear_segment(
        Point2::new(end.u, wall_v),
        Point2::new(start.u, wall_v),
    ));
    segments.push(linear_segment(Point2::new(start.u, wall_v), start));
    mask.extend([false, false, false]);
    Ok((Loop2D { segments }, mask))
}

fn nonzero_loop_extent(lifts: &[(Loop2D, CoveringWinding)]) -> Result<(f64, f64), TrimOracleError> {
    let min_v = lifts
        .iter()
        .filter(|(_, winding)| winding.wu != 0 || winding.wv != 0)
        .flat_map(|(loop2d, _)| loop2d.segments.iter())
        .flat_map(|segment| segment.ctrl.iter().map(|point| point.v))
        .fold(f64::INFINITY, f64::min);
    let max_v = lifts
        .iter()
        .filter(|(_, winding)| winding.wu != 0 || winding.wv != 0)
        .flat_map(|(loop2d, _)| loop2d.segments.iter())
        .flat_map(|segment| segment.ctrl.iter().map(|point| point.v))
        .fold(f64::NEG_INFINITY, f64::max);
    if !min_v.is_finite() && !max_v.is_finite() {
        Ok((0.0, 0.0))
    } else if min_v.is_finite() && max_v.is_finite() {
        Ok((min_v, max_v))
    } else {
        Err(TrimOracleError::NonFiniteWinding)
    }
}

// INVARIANT (WHY): Polar closure must select a deterministic boundary wall so
// that cap loops enclose their pole side and opposite-sign band loops cancel
// outside the band while keeping caps outside.
// Guarded by spherical_polar_caps_and_band_classify_correctly.
fn closure_wall(
    domain: &PeriodicDomain,
    wu: i32,
    common_wall: bool,
    extent: (f64, f64),
    tolerance: f64,
) -> Result<f64, TrimOracleError> {
    let (min_v, max_v) = extent;
    let wall = match domain {
        PeriodicDomain::Spherical { v_min, v_max, .. } => {
            let up = v_max + 8.0 * tolerance;
            let down = v_min - 8.0 * tolerance;
            if common_wall || wu > 0 { up } else { down }
        }
        PeriodicDomain::Cylindrical { u_period } => {
            let span = (max_v - min_v).max(*u_period).max(1.0);
            if common_wall || wu > 0 {
                max_v + span
            } else {
                min_v - span
            }
        }
        PeriodicDomain::Planar | PeriodicDomain::Toroidal { .. } => max_v,
    };
    if wall.is_finite() {
        Ok(wall)
    } else {
        Err(TrimOracleError::NonFiniteWinding)
    }
}

/// Classifies a parameter-space point against a set of trim loops on a
/// periodic domain.
///
/// Contractible local loops are evaluated on every relevant lattice translate
/// of their lifted copy. Polar cap loops with `|wu| == 1` on cylindrical and
/// spherical domains are closed along the polar boundary selected by their
/// winding sign (or a common boundary when opposite-sign band loops are
/// present) and evaluated in the covering plane.
// INVARIANT (WHY): Periodic trim faces must classify seam-crossing holes,
// polar caps, spherical bands, and toroidal multi-seam holes identically to
// their fundamental-domain representations without double-counting winding.
// Guarded by spherical_polar_caps_and_band_classify_correctly.
pub fn periodic_point_containment(
    domain: &PeriodicDomain,
    loops: &[Loop2D],
    point: Point2,
    tolerance: f64,
) -> Result<Containment2D, TrimOracleError> {
    domain.validate()?;
    validate_tolerance(tolerance)?;
    if !(point.u.is_finite() && point.v.is_finite()) {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    if loops.is_empty() {
        return Err(TrimOracleError::EmptyLoop);
    }
    let mut lifts = Vec::with_capacity(loops.len());
    for loop2d in loops {
        let (lift, winding) = unwrap_periodic_loop(domain, loop2d, tolerance)?;
        validate_topology_winding(domain, winding)?;
        lifts.push((lift, winding));
    }
    let has_positive = lifts
        .iter()
        .any(|(_, winding)| winding.wu > 0 && winding.wv == 0);
    let has_negative = lifts
        .iter()
        .any(|(_, winding)| winding.wu < 0 && winding.wv == 0);
    let common_wall = has_positive && has_negative;
    let extent = nonzero_loop_extent(&lifts)?;
    let mut total = 0_i32;
    for (lift, winding) in &lifts {
        let containment = if winding.wu == 0 && winding.wv == 0 {
            evaluate_closed_loop_copies(domain, lift, None, point, tolerance)?
        } else if matches!(
            domain,
            PeriodicDomain::Cylindrical { .. } | PeriodicDomain::Spherical { .. }
        ) && winding.wv == 0
            && winding.wu.unsigned_abs() == 1
        {
            let wall_v = closure_wall(domain, winding.wu, common_wall, extent, tolerance)?;
            let (closed, mask) = close_loop_at_wall(lift, wall_v)?;
            evaluate_closed_loop_copies(domain, &closed, Some(&mask), point, tolerance)?
        } else {
            return Err(TrimOracleError::PeriodicWindingMismatch {
                wu: winding.wu,
                wv: winding.wv,
                detail: UNSUPPORTED_NON_CONTRACTIBLE.to_string(),
            });
        };
        match containment {
            Containment2D::OnBoundary => return Ok(Containment2D::OnBoundary),
            Containment2D::Outside => {}
            Containment2D::Inside(value) => add_winding(&mut total, value)?,
        }
    }
    Ok(if total == 0 {
        Containment2D::Outside
    } else {
        Containment2D::Inside(total)
    })
}

// INVARIANT (WHY): Leak distance must be measured in the periodic metric so a
// centroid leaking across a seam still reports the shortest boundary distance.
// Guarded by planar_mesh_with_hole_accepts_valid_and_catches_leaks.
fn distance_to_trim_boundary(
    domain: &PeriodicDomain,
    loops: &[Loop2D],
    point: Point2,
) -> Result<f64, TrimOracleError> {
    let mut best = f64::INFINITY;
    for loop2d in loops {
        for segment in &loop2d.segments {
            for pair in segment.ctrl.windows(2) {
                if let [start, end] = pair {
                    let mid_u = 0.5 * (start.u + end.u);
                    let mid_v = 0.5 * (start.v + end.v);
                    let base_ku = match domain.u_period() {
                        Some(period) => {
                            let (shift, _) = rounded_lattice(point.u - mid_u, period)?;
                            shift
                        }
                        None => 0,
                    };
                    let base_kv = match domain.v_period() {
                        Some(period) => {
                            let (shift, _) = rounded_lattice(point.v - mid_v, period)?;
                            shift
                        }
                        None => 0,
                    };
                    for ku in (base_ku - 1)..=(base_ku + 1) {
                        let du = match domain.u_period() {
                            Some(period) => period_offset(ku, period)?,
                            None => 0.0,
                        };
                        for kv in (base_kv - 1)..=(base_kv + 1) {
                            let dv = match domain.v_period() {
                                Some(period) => period_offset(kv, period)?,
                                None => 0.0,
                            };
                            let shifted_start = translate_point(*start, du, dv);
                            let shifted_end = translate_point(*end, du, dv);
                            let candidate =
                                point_segment_distance(point, shifted_start, shifted_end);
                            best = best.min(candidate);
                        }
                    }
                }
            }
        }
    }
    if best.is_finite() {
        Ok(best)
    } else {
        Err(TrimOracleError::NonFiniteWinding)
    }
}

/// Audits agreement between UV mesh triangles and the trimmed parameter region.
///
/// Each triangle is checked at its centroid. Centroids classified as
/// `OnBoundary` are ignored to avoid false positives; every `Outside` centroid
/// counts as a leak and causes a fail-closed `TrimMeshDisagreement` error.
// INVARIANT (WHY): A mesh triangle whose centroid falls outside the trim loops
// or inside a hole is an invalid UV tessellation and must never be accepted as
// agreeing with the trim boundary.
// Guarded by planar_mesh_with_hole_accepts_valid_and_catches_leaks.
pub fn audit_trim_mesh_agreement(
    domain: &PeriodicDomain,
    loops: &[Loop2D],
    mesh_uv_triangles: &[[Point2; 3]],
    tolerance: f64,
) -> Result<TrimMeshAgreementReport, TrimOracleError> {
    domain.validate()?;
    validate_tolerance(tolerance)?;
    if loops.is_empty() {
        return Err(TrimOracleError::EmptyLoop);
    }
    let all_finite = mesh_uv_triangles.iter().all(|triangle| {
        triangle
            .iter()
            .all(|point| point.u.is_finite() && point.v.is_finite())
    });
    if !all_finite {
        return Err(TrimOracleError::NonFiniteWinding);
    }
    let mut checked_triangles = 0_usize;
    let mut leaked_triangles = 0_usize;
    let mut max_leak_distance = 0.0_f64;
    let mut first_leaked_index: Option<usize> = None;
    for (index, triangle) in mesh_uv_triangles.iter().enumerate() {
        checked_triangles += 1;
        let centroid = Point2::new(
            (triangle[0].u + triangle[1].u + triangle[2].u) / 3.0,
            (triangle[0].v + triangle[1].v + triangle[2].v) / 3.0,
        );
        if !(centroid.u.is_finite() && centroid.v.is_finite()) {
            return Err(TrimOracleError::NonFiniteWinding);
        }
        let containment = periodic_point_containment(domain, loops, centroid, tolerance)?;
        if containment == Containment2D::Outside {
            leaked_triangles += 1;
            first_leaked_index.get_or_insert(index);
            let leak_distance = distance_to_trim_boundary(domain, loops, centroid)?;
            if leak_distance > max_leak_distance {
                max_leak_distance = leak_distance;
            }
        }
    }
    if let Some(first_index) = first_leaked_index {
        return Err(TrimOracleError::TrimMeshDisagreement {
            leaked_triangles,
            first_leaked_index: first_index,
        });
    }
    Ok(TrimMeshAgreementReport {
        checked_triangles,
        leaked_triangles,
        max_leak_distance,
        first_leaked_index: None,
    })
}

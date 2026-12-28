//! General RMF path sweep with analytic surface preservation and corner modes.

#![forbid(unsafe_code)]

mod analytic;
mod general;
mod rmf;

use crate::{BoundedCurve, MetricSpace, ParametricCurve, Solid, TOLERANCE, Wire};
use rmf::{PathSegmentKind, classify_path_segments};

pub use rmf::{RmfFrame, compute_double_reflection_frames};

/// Errors returned by sweep, loft, fill, and swept-volume operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ModelingError {
    /// The input profile wire is empty.
    #[error("profile wire must not be empty.")]
    EmptyProfile,
    /// The input path wire is empty.
    #[error("path wire must not be empty.")]
    EmptyPath,
    /// A wire expected to be closed is open.
    #[error("wire must be closed.")]
    OpenWire,
    /// The path geometry is degenerate (zero length or undefined tangent).
    #[error("path geometry is degenerate.")]
    DegeneratePath,
    /// The profile geometry is degenerate (zero area or zero-length edge).
    #[error("profile geometry is degenerate.")]
    DegenerateProfile,
    /// A path segment cannot be processed by the requested mode.
    #[error("unsupported path segment: {0}")]
    UnsupportedPathSegment(&'static str),
    /// Fewer than two sections were provided to a loft operation.
    #[error("loft requires at least two sections.")]
    InsufficientSections,
    /// A loft section is invalid.
    #[error("invalid loft section: {0}")]
    InvalidSection(&'static str),
    /// A boundary wire cannot be filled.
    #[error("invalid boundary wire: {0}")]
    InvalidBoundaryWire(&'static str),
    /// A swept-volume displacement vector is zero or non-finite.
    #[error("swept-volume displacement must be finite and non-zero.")]
    ZeroDisplacement,
    /// The input solid is empty or degenerate.
    #[error("solid is empty or degenerate.")]
    DegenerateSolid,
    /// A surface type is not supported by this analytical operation.
    #[error("unsupported surface: {0}")]
    UnsupportedSurface(&'static str),
    /// The constructed shell failed watertightness or geometric consistency checks.
    #[error("inconsistent shell: {0}")]
    InconsistentShell(&'static str),
    /// Underlying topology or modeling error.
    #[error("topology error: {0}")]
    InvalidTopology(String),
}

impl From<crate::errors::Error> for ModelingError {
    fn from(err: crate::errors::Error) -> Self {
        Self::InvalidTopology(err.to_string())
    }
}

impl From<truck_craft_topology::errors::Error> for ModelingError {
    fn from(err: truck_craft_topology::errors::Error) -> Self {
        Self::InvalidTopology(err.to_string())
    }
}

/// Strategy used to join consecutive segments at sharp path corners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CornerMode {
    /// Trim adjacent segments against the corner bisector plane.
    #[default]
    Miter,
    /// Insert a G1 circular bend transition between adjacent segments.
    Round,
}

/// Configuration for [`sweep_profile_along_path`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepOptions {
    /// How sharp corners between path segments are joined.
    pub corner_mode: CornerMode,
    /// Minimum number of RMF stations sampled along a smooth curved path.
    pub divisions: usize,
    /// Uniform profile scale factor at the end of the sweep (`1.0` keeps constant size).
    pub scale: f64,
    /// Total twist angle in radians applied linearly along the path.
    pub twist: f64,
    /// Geometric tolerance for degeneracy and plane checks.
    pub tolerance: f64,
    /// When `true`, emit exact analytic `Plane`/`RevolutionSurface`/`ToroidalSurface` faces
    /// for straight-line and circular-arc path segments.
    pub preserve_analytic: bool,
    /// Optional bend radius override for [`CornerMode::Round`].
    pub round_radius: Option<f64>,
}

impl Default for SweepOptions {
    fn default() -> Self {
        Self {
            corner_mode: CornerMode::Miter,
            divisions: 64,
            scale: 1.0,
            twist: 0.0,
            tolerance: TOLERANCE.max(1.0e-7),
            preserve_analytic: true,
            round_radius: None,
        }
    }
}

/// Sweeps a closed planar `profile` wire along an arbitrary 3D `path` wire using
/// a Double-Reflection Rotation-Minimizing Frame (Bishop frame).
///
/// Straight-line and circular-arc path segments preserve exact analytic surfaces
/// when `options.preserve_analytic` is `true`. Sharp corners between straight
/// segments are joined according to [`CornerMode::Miter`] or [`CornerMode::Round`].
///
/// # Errors
///
/// Returns [`ModelingError`] if `profile` is empty or open, `path` is empty or
/// degenerate, or the resulting shell is not watertight and consistent.
pub fn sweep_profile_along_path(
    profile: &Wire,
    path: &Wire,
    options: SweepOptions,
) -> Result<Solid, ModelingError> {
    if profile.is_empty() {
        return Err(ModelingError::EmptyProfile);
    }
    if !profile.is_closed() {
        return Err(ModelingError::OpenWire);
    }
    if path.is_empty() {
        return Err(ModelingError::EmptyPath);
    }
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 {
        return Err(ModelingError::InvalidSection("tolerance must be positive"));
    }

    // Reject degenerate zero-length profile edges before constructing frames.
    let profile_valid = profile.edge_iter().any(|edge| {
        let curve = edge.curve();
        let (t0, t1) = curve.range_tuple();
        curve.evaluate(t0).distance2(curve.evaluate(t1)) > options.tolerance * options.tolerance
            || (t1 - t0).abs() > options.tolerance
    });
    if !profile_valid {
        return Err(ModelingError::DegenerateProfile);
    }

    let segments = classify_path_segments(path, options.tolerance)?;
    let all_lines = segments
        .iter()
        .all(|seg| matches!(seg, PathSegmentKind::Line { .. }));
    let single_arc = segments.len() == 1
        && matches!(segments.first(), Some(PathSegmentKind::CircularArc { .. }));

    let solid = if options.preserve_analytic
        && (options.scale - 1.0).abs() <= options.tolerance
        && options.twist.abs() <= options.tolerance
        && all_lines
    {
        analytic::sweep_polyline_analytic(profile, &segments, options)?
    } else if options.preserve_analytic
        && (options.scale - 1.0).abs() <= options.tolerance
        && options.twist.abs() <= options.tolerance
        && single_arc
    {
        analytic::sweep_single_arc_analytic(profile, path, &segments[0], options)?
    } else {
        general::sweep_general_rmf(profile, path, options)?
    };

    // Ensure every returned solid is closed and geometrically consistent.
    if let Some(shell) = solid.boundaries().first() {
        let cond = shell.shell_condition();
        if cond != truck_craft_topology::shell::ShellCondition::Closed {
            return Err(ModelingError::InconsistentShell(
                "swept solid shell is not closed",
            ));
        }
        if !solid.is_geometric_consistent() {
            return Err(ModelingError::InconsistentShell(
                "swept solid is not geometrically consistent",
            ));
        }
    } else {
        return Err(ModelingError::InconsistentShell("swept solid has no shell"));
    }

    Ok(solid)
}

/// Crate-internal helper to ensure a closed solid has positive signed volume orientation.
pub(crate) fn ensure_positive_orientation_public(solid: Solid) -> Result<Solid, ModelingError> {
    analytic::ensure_positive_orientation(solid)
}

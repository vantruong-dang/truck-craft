//! Semantic geometry oracles for CAD conventions that topology validity alone
//! cannot establish.
//!
//! Two independent conventions are checked here:
//! - positive offsets of a convex body must follow the Minkowski rolling-ball
//!   Steiner volume;
//! - analytic carriers (sphere, cylinder, cone, torus, plane, B-spline) must
//!   not silently downgrade to a different family during offset, shell or
//!   thickness operations.

use serde::Serialize;
use std::fmt;
use truck_craft_geometry::prelude::AnalyticSurfaceKind;

/// Relative tolerance used by [`audit_steiner_minkowski_volume`] callers.
pub const STEINER_MINKOWSKI_RELATIVE_TOLERANCE: f64 = 1.0e-3;

/// Failure returned by a semantic geometry oracle.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SemanticOracleError {
    /// The caller supplied a non-finite or out-of-domain oracle input.
    InvalidInput {
        /// Explanatory detail for the rejected input.
        detail: &'static str,
    },
    /// A positive offset volume violated the Minkowski rolling-ball Steiner
    /// formula.
    SemanticOffsetMismatch {
        /// Volume measured on the accepted solid.
        measured_vol: f64,
        /// Volume predicted by the Steiner formula.
        expected: f64,
        /// Relative error `|measured - expected| / expected`.
        rel_err: f64,
    },
    /// An output solid lost one or more analytic carriers of an expected
    /// surface family.
    SurfaceTypeDowngrade {
        /// Surface family that was lost.
        family: &'static str,
        /// Number of faces of this family expected from the input.
        expected: u32,
        /// Number of faces of this family actually present on the output.
        actual: u32,
    },
}

impl SemanticOracleError {
    /// Stable uppercase triage label for reports and minimized reproducers.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidInput { .. } => "SEMANTIC_ORACLE_INVALID_INPUT",
            Self::SemanticOffsetMismatch { .. } => "SEMANTIC_OFFSET_MISMATCH",
            Self::SurfaceTypeDowngrade { .. } => "SURFACE_TYPE_DOWNGRADE",
        }
    }
}

impl fmt::Display for SemanticOracleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { detail } => {
                write!(formatter, "[{}] {detail}", self.code())
            }
            Self::SemanticOffsetMismatch {
                measured_vol,
                expected,
                rel_err,
            } => write!(
                formatter,
                "[{}] measured volume {measured_vol:.9} against Steiner expected {expected:.9} (relative error {rel_err:.6e})",
                self.code()
            ),
            Self::SurfaceTypeDowngrade {
                family,
                expected,
                actual,
            } => write!(
                formatter,
                "[{}] {family} face count downgraded from expected {expected} to actual {actual}",
                self.code()
            ),
        }
    }
}

impl std::error::Error for SemanticOracleError {}

/// Counts of output faces grouped by analytic surface family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SurfaceFamilyCounts {
    /// Faces carried by a sphere or spherical revolution.
    pub spherical: u32,
    /// Faces carried by a circular cylinder.
    pub cylindrical: u32,
    /// Faces carried by a cone or conical revolution.
    pub conical: u32,
    /// Faces carried by a torus.
    pub toroidal: u32,
    /// Faces carried by an affine plane.
    pub planar: u32,
    /// Free-form B-spline, NURBS, T-spline or unrecognized extrusion faces.
    pub bspline: u32,
}

impl SurfaceFamilyCounts {
    /// Records one face carrier into its analytic family bucket.
    // INVARIANT (WHY): Every face maps to exactly one of the six families so
    // expected and actual totals stay comparable across operators. Guarded by
    // `mutation_25_sphere_downgraded_to_cone_skin_is_caught`.
    pub fn record_carrier(&mut self, carrier: Option<&AnalyticSurfaceKind>) {
        match carrier {
            Some(AnalyticSurfaceKind::Plane(_)) => {
                self.planar = self.planar.saturating_add(1);
            }
            Some(AnalyticSurfaceKind::Cylindrical(_)) => {
                self.cylindrical = self.cylindrical.saturating_add(1);
            }
            Some(AnalyticSurfaceKind::Conical(_))
            | Some(AnalyticSurfaceKind::ConicalRevolution(_)) => {
                self.conical = self.conical.saturating_add(1);
            }
            Some(AnalyticSurfaceKind::Spherical(_))
            | Some(AnalyticSurfaceKind::SphericalRevolution(_)) => {
                self.spherical = self.spherical.saturating_add(1);
            }
            Some(AnalyticSurfaceKind::Toroidal(_)) => {
                self.toroidal = self.toroidal.saturating_add(1);
            }
            Some(AnalyticSurfaceKind::HomogeneousExtrusion(_)) | None => {
                self.bspline = self.bspline.saturating_add(1);
            }
        }
    }

    /// Total number of counted faces.
    pub const fn total(self) -> u32 {
        self.spherical
            .saturating_add(self.cylindrical)
            .saturating_add(self.conical)
            .saturating_add(self.toroidal)
            .saturating_add(self.planar)
            .saturating_add(self.bspline)
    }
}

/// Audits a positive offset volume against the Minkowski rolling-ball Steiner
/// formula `V0 + A0*d + M0*d^2 + (4/3)*PI*d^3`.
///
/// For a convex box `a x b x c`, callers pass `v0 = a*b*c`,
/// `a0 = 2*(a*b + b*c + c*a)` and `m0 = PI*(a + b + c)`. A sharp-miter offset
/// volume `(a + 2*d)*(b + 2*d)*(c + 2*d)` exceeds the rounded Minkowski
/// volume and is rejected with [`SemanticOracleError::SemanticOffsetMismatch`].
// INVARIANT (WHY): Any accepted positive offset must match the rounded
// Minkowski Steiner volume within `rel_tol`, not a sharp-miter box volume.
// Guarded by `mutation_24_sharp_offset_box_caught_by_steiner`.
pub fn audit_steiner_minkowski_volume(
    measured_vol: f64,
    v0: f64,
    a0: f64,
    m0: f64,
    d: f64,
    rel_tol: f64,
) -> Result<(), SemanticOracleError> {
    let finite = [measured_vol, v0, a0, m0, d, rel_tol]
        .into_iter()
        .all(f64::is_finite);
    if !finite || rel_tol <= 0.0 || v0 <= 0.0 || a0 < 0.0 || m0 < 0.0 || d < 0.0 {
        return Err(SemanticOracleError::InvalidInput {
            detail: "Steiner oracle requires finite measured/v0/a0/m0/d/rel_tol with positive volume and tolerance",
        });
    }
    let expected = v0 + a0 * d + m0 * d * d + (4.0 / 3.0) * std::f64::consts::PI * d * d * d;
    if !(expected.is_finite() && expected > 0.0) {
        return Err(SemanticOracleError::InvalidInput {
            detail: "Steiner expected volume is not finite and positive",
        });
    }
    let rel_err = (measured_vol - expected).abs() / expected.abs();
    if !rel_err.is_finite() || rel_err > rel_tol {
        return Err(SemanticOracleError::SemanticOffsetMismatch {
            measured_vol,
            expected,
            rel_err,
        });
    }
    Ok(())
}

/// Audits that an operator output preserves every analytic surface family
/// present in the input by family face count.
///
/// A spherical face silently replaced by a conical or B-spline carrier reduces
/// `actual.spherical` below `expected.spherical` and returns
/// [`SemanticOracleError::SurfaceTypeDowngrade`].
// INVARIANT (WHY): Analytic carriers are part of the CAD contract, so an
// accepted output must retain at least the expected count of every family.
// Guarded by `mutation_25_sphere_downgraded_to_cone_skin_is_caught`.
pub fn audit_analytic_surface_preservation(
    expected_counts: &SurfaceFamilyCounts,
    actual_counts: &SurfaceFamilyCounts,
) -> Result<(), SemanticOracleError> {
    let families = [
        (
            "Spherical",
            expected_counts.spherical,
            actual_counts.spherical,
        ),
        (
            "Cylindrical",
            expected_counts.cylindrical,
            actual_counts.cylindrical,
        ),
        ("Conical", expected_counts.conical, actual_counts.conical),
        ("Toroidal", expected_counts.toroidal, actual_counts.toroidal),
        ("Planar", expected_counts.planar, actual_counts.planar),
        ("BSpline", expected_counts.bspline, actual_counts.bspline),
    ];
    for (family, expected, actual) in families {
        if actual < expected {
            return Err(SemanticOracleError::SurfaceTypeDowngrade {
                family,
                expected,
                actual,
            });
        }
    }
    Ok(())
}

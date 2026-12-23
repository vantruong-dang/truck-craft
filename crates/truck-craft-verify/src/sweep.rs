//! Fail-closed audit for a one-dimensional sweep of boundary parameters.
//!
//! Each parameter point is either refused (an explicit fail-closed `Err`) or
//! returns a candidate measure snapshot. A candidate only passes when its
//! signed volume is positive, its volume and area stay within the relative
//! tolerance of the expected values, and its antipodal winding check is clean.
//! Any `Ok` that violates one of those rules is a silent wrong answer and fails
//! the whole sweep with the `SILENT_WRONG_BOUNDARY` triage label.

use crate::FailureTriage;
use std::fmt::Display;

/// Measured snapshot returned by a sweep point that built a solid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryCandidate {
    /// Signed volume of the candidate solid; must be positive.
    pub signed_volume: f64,
    /// Surface area of the candidate solid.
    pub surface_area: f64,
    /// Whether the candidate passed the antipodal generalized-winding audit.
    pub gwn_clean: bool,
}

impl BoundaryCandidate {
    /// Creates a candidate snapshot.
    pub const fn new(signed_volume: f64, surface_area: f64, gwn_clean: bool) -> Self {
        Self {
            signed_volume,
            surface_area,
            gwn_clean,
        }
    }
}

/// Outcome for one boundary parameter point.
#[derive(Clone, Debug, PartialEq)]
pub enum BoundarySweepOutcome<P = f64> {
    /// The point built a solid that passed every invariant.
    Accepted {
        /// The boundary parameter value.
        point: P,
        /// Signed candidate volume.
        volume: f64,
        /// Candidate surface area.
        area: f64,
    },
    /// The point explicitly returned `Err`; this is an allowed fail-closed result.
    Refused {
        /// The boundary parameter value.
        point: P,
        /// Why the builder refused the point.
        reason: String,
    },
    /// The point returned `Ok` but violated sign, measure or shell invariants.
    SilentWrong {
        /// The boundary parameter value.
        point: P,
        /// Which invariant failed.
        reason: String,
    },
}

impl<P> BoundarySweepOutcome<P> {
    /// Stable triage tag for this outcome, or `None` when acceptable.
    pub const fn triage_tag(&self) -> Option<&'static str> {
        match self {
            Self::SilentWrong { .. } => Some(FailureTriage::SilentWrongBoundary.code()),
            Self::Accepted { .. } | Self::Refused { .. } => None,
        }
    }
}

/// Result of auditing every boundary point in one sweep.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundarySweepReport<P = f64> {
    /// Per-point outcomes in input order.
    pub outcomes: Vec<BoundarySweepOutcome<P>>,
}

impl<P: Display> BoundarySweepReport<P> {
    /// Number of `Ok` points that failed an invariant.
    pub fn silent_wrong(&self) -> usize {
        self.outcomes
            .iter()
            .filter(|outcome| matches!(outcome, BoundarySweepOutcome::SilentWrong { .. }))
            .count()
    }

    /// Whether no boundary point was silently wrong.
    pub fn passed(&self) -> bool {
        self.silent_wrong() == 0
    }

    /// Returns a tagged failure message when any point was silently wrong.
    pub fn failure_message(&self, label: &str) -> Option<String> {
        let failures: Vec<String> =
            self.outcomes
                .iter()
                .filter_map(|outcome| match outcome {
                    BoundarySweepOutcome::SilentWrong { point, reason } => {
                        Some(format!("point {point}: {reason}"))
                    }
                    BoundarySweepOutcome::Accepted { .. }
                    | BoundarySweepOutcome::Refused { .. } => None,
                })
                .collect();
        let accepted = self
            .outcomes
            .iter()
            .filter(|outcome| matches!(outcome, BoundarySweepOutcome::Accepted { .. }))
            .count();
        let refused = self
            .outcomes
            .iter()
            .filter(|outcome| matches!(outcome, BoundarySweepOutcome::Refused { .. }))
            .count();
        (!failures.is_empty()).then(|| {
            format!(
                "[{}] {label}: accepted={accepted} refused={refused} silent_wrong={} ({} boundary point(s) returned Ok but failed invariants: {})",
                FailureTriage::SilentWrongBoundary.code(),
                failures.len(),
                failures.len(),
                failures.join("; ")
            )
        })
    }

    /// Converts the report into a case result tagged for failure triage.
    pub fn into_result(self, label: &str) -> Result<(), String> {
        match self.failure_message(label) {
            Some(message) => Err(message),
            None => Ok(()),
        }
    }
}

/// Audits a sweep of boundary parameters against fail-closed invariants.
///
/// `build` returns either `Err` (explicitly refused and accepted as
/// fail-closed) or `Ok((candidate, (expected_volume, expected_area)))`. An
/// `Ok` candidate is accepted only when its signed volume is positive, both
/// relative errors stay at or below `relative_tolerance`, and `gwn_clean` is
/// true.
pub fn audit_fail_closed_sweep<P: Copy + Display>(
    points: &[P],
    relative_tolerance: f64,
    mut build: impl FnMut(P) -> Result<(BoundaryCandidate, (f64, f64)), String>,
) -> Result<BoundarySweepReport<P>, String> {
    if points.is_empty() {
        return Err("boundary sweep needs at least one point".to_owned());
    }
    if !(relative_tolerance.is_finite() && relative_tolerance > 0.0) {
        return Err("relative tolerance must be finite and positive".to_owned());
    }
    let outcomes = points
        .iter()
        .copied()
        .map(|point| match build(point) {
            Err(reason) => BoundarySweepOutcome::Refused { point, reason },
            Ok((candidate, (expected_volume, expected_area))) => audit_candidate(
                point,
                candidate,
                expected_volume,
                expected_area,
                relative_tolerance,
            ),
        })
        .collect();
    Ok(BoundarySweepReport { outcomes })
}

fn audit_candidate<P: Display>(
    point: P,
    candidate: BoundaryCandidate,
    expected_volume: f64,
    expected_area: f64,
    tolerance: f64,
) -> BoundarySweepOutcome<P> {
    let signed_ok = candidate.signed_volume.is_finite() && candidate.signed_volume > 0.0;
    if !signed_ok {
        return BoundarySweepOutcome::SilentWrong {
            point,
            reason: format!("signed_volume={} is not positive", candidate.signed_volume),
        };
    }
    if !(expected_volume.is_finite()
        && expected_volume > 0.0
        && expected_area.is_finite()
        && expected_area > 0.0)
    {
        return BoundarySweepOutcome::SilentWrong {
            point,
            reason: format!(
                "expected measures are invalid (volume={expected_volume}, area={expected_area})"
            ),
        };
    }
    if !candidate.surface_area.is_finite() {
        return BoundarySweepOutcome::SilentWrong {
            point,
            reason: format!("surface_area={} is not finite", candidate.surface_area),
        };
    }
    let volume_error = (candidate.signed_volume - expected_volume).abs()
        / expected_volume.abs().max(f64::MIN_POSITIVE);
    let area_error =
        (candidate.surface_area - expected_area).abs() / expected_area.abs().max(f64::MIN_POSITIVE);
    if volume_error > tolerance {
        return BoundarySweepOutcome::SilentWrong {
            point,
            reason: format!(
                "volume relative error {volume_error:.3e} > {tolerance:.3e} (measured {:.12}, expected {expected_volume:.12})",
                candidate.signed_volume
            ),
        };
    }
    if area_error > tolerance {
        return BoundarySweepOutcome::SilentWrong {
            point,
            reason: format!(
                "area relative error {area_error:.3e} > {tolerance:.3e} (measured {:.12}, expected {expected_area:.12})",
                candidate.surface_area
            ),
        };
    }
    if !candidate.gwn_clean {
        return BoundarySweepOutcome::SilentWrong {
            point,
            reason: "antipodal winding report is not clean".to_owned(),
        };
    }
    BoundarySweepOutcome::Accepted {
        point,
        volume: candidate.signed_volume,
        area: candidate.surface_area,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid_and_refused_points() {
        let report = audit_fail_closed_sweep(&[0.5, 0.99, 1.01], 1.0e-6, |point| {
            if point > 1.0 {
                Err("wall too thick".to_owned())
            } else {
                Ok((BoundaryCandidate::new(100.0, 120.0, true), (100.0, 120.0)))
            }
        })
        .expect("sweep");
        assert_eq!(report.outcomes.len(), 3);
        assert!(report.passed());
        assert_eq!(report.silent_wrong(), 0);
        assert!(matches!(
            report.outcomes[0],
            BoundarySweepOutcome::Accepted { .. }
        ));
        assert!(matches!(
            report.outcomes[2],
            BoundarySweepOutcome::Refused { .. }
        ));
        assert!(report.into_result("box").is_ok());
    }

    #[test]
    fn rejects_ok_points_with_wrong_sign_or_measures_or_gwn() {
        let cases = [
            (BoundaryCandidate::new(-100.0, 120.0, true), "not positive"),
            (BoundaryCandidate::new(100.1, 120.0, true), "volume"),
            (BoundaryCandidate::new(100.0, 120.1, true), "area"),
            (BoundaryCandidate::new(100.0, 120.0, false), "winding"),
        ];
        for (candidate, needle) in cases {
            let report =
                audit_fail_closed_sweep(&[0.5], 1.0e-6, |_| Ok((candidate, (100.0, 120.0))))
                    .expect("sweep");
            assert!(!report.passed());
            assert_eq!(report.silent_wrong(), 1);
            let outcome = &report.outcomes[0];
            assert_eq!(
                outcome.triage_tag(),
                Some(FailureTriage::SilentWrongBoundary.code())
            );
            let message = report.failure_message("box").expect("failure message");
            assert!(message.starts_with("[SILENT_WRONG_BOUNDARY] "));
            assert!(message.contains(needle), "{message}");
        }
    }

    #[test]
    fn one_silent_wrong_point_fails_the_whole_sweep() {
        let report = audit_fail_closed_sweep(&[0.0, 1.0, 2.0], 1.0e-6, |point| match point {
            0.0 => Err("refused".to_owned()),
            1.0 => Ok((BoundaryCandidate::new(10.0, 20.0, true), (10.0, 20.0))),
            _ => Ok((BoundaryCandidate::new(-10.0, 20.0, true), (10.0, 20.0))),
        })
        .expect("sweep");
        assert_eq!(report.silent_wrong(), 1);
        assert!(report.into_result("mixed").is_err());
    }

    #[test]
    fn rejects_invalid_sweep_arguments() {
        assert!(
            audit_fail_closed_sweep(&[0.0_f64; 0], 1.0e-6, |_| Ok((
                BoundaryCandidate::new(1.0, 1.0, true),
                (1.0, 1.0)
            )))
            .is_err()
        );
        assert!(
            audit_fail_closed_sweep(&[0.0], 0.0, |_| Ok((
                BoundaryCandidate::new(1.0, 1.0, true),
                (1.0, 1.0)
            )))
            .is_err()
        );
    }
}

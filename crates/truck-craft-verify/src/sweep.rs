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
    /// Optional structural signature such as `DOUBLE_COVER_OVERLAP` or `OVER_FACETED`.
    pub failure_signature: Option<&'static str>,
}

impl BoundaryCandidate {
    /// Creates a candidate snapshot.
    pub const fn new(signed_volume: f64, surface_area: f64, gwn_clean: bool) -> Self {
        Self {
            signed_volume,
            surface_area,
            gwn_clean,
            failure_signature: None,
        }
    }

    /// Attaches a structural failure signature to this candidate.
    pub const fn with_failure_signature(mut self, signature: Option<&'static str>) -> Self {
        self.failure_signature = signature;
        self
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
        let joined = failures.join("; ");
        let classified = FailureTriage::classify(&joined, None);
        let triage = if classified == FailureTriage::Unclassified {
            FailureTriage::SilentWrongBoundary
        } else {
            classified
        };
        (!failures.is_empty()).then(|| {
            format!(
                "[{}] {label}: accepted={accepted} refused={refused} silent_wrong={} ({} boundary point(s) returned Ok but failed invariants: {})",
                triage.code(),
                failures.len(),
                failures.len(),
                joined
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

/// Parameter, seed and signature of one bounded auto-minimized failing probe.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MinimizedRepro {
    /// Display form of the minimized probe parameters.
    pub parameter: String,
    /// Fixed seed of the probe family or probe stream.
    pub seed: u64,
    /// Triage signature reproduced by the minimized probe.
    pub signature: String,
    /// Number of candidate probe rebuild/evaluations spent minimizing.
    pub steps: usize,
}

/// Bounded binary-search/delta minimizer for a failing probe.
///
/// `coordinates` holds each numeric probe coordinate paired with whether it
/// may be moved toward zero. For each shrinkable coordinate the minimizer
/// first tries zero, then runs at most four binary-search steps between zero
/// and the current value while requiring the same failure signature. The total
/// number of probe evaluations never exceeds `max_steps`.
pub fn minimize_silent_wrong<P: Copy>(
    initial: P,
    seed: u64,
    max_steps: usize,
    coordinates: Vec<(f64, bool)>,
    mut rebuild: impl FnMut(&[f64]) -> Option<P>,
    mut failure_signature: impl FnMut(P) -> Option<String>,
    mut display: impl FnMut(P) -> String,
) -> Option<MinimizedRepro> {
    let signature = failure_signature(initial)?;
    let mut current = initial;
    let shrinkable: Vec<bool> = coordinates
        .iter()
        .map(|(_, shrinkable)| *shrinkable)
        .collect();
    let mut fields: Vec<f64> = coordinates.into_iter().map(|(value, _)| value).collect();
    let mut steps = 0usize;
    if max_steps > 0 && !fields.is_empty() {
        let active: Vec<usize> = (0..fields.len())
            .filter(|&index| {
                shrinkable.get(index).copied().unwrap_or(false)
                    && fields[index].is_finite()
                    && fields[index] != 0.0
            })
            .collect();
        for index in active {
            if steps >= max_steps {
                break;
            }
            let original = fields[index];
            let mut working = fields.clone();
            let mut evaluate =
                |value: f64, working: &mut Vec<f64>, steps: &mut usize| -> Option<P> {
                    if *steps >= max_steps {
                        return None;
                    }
                    let previous = working[index];
                    working[index] = value;
                    let candidate = match rebuild(working) {
                        Some(candidate) => candidate,
                        None => {
                            working[index] = previous;
                            return None;
                        }
                    };
                    *steps += 1;
                    if failure_signature(candidate).as_deref() == Some(signature.as_str()) {
                        Some(candidate)
                    } else {
                        working[index] = previous;
                        None
                    }
                };
            if let Some(candidate) = evaluate(0.0, &mut working, &mut steps) {
                current = candidate;
                fields = working;
                continue;
            }
            let mut low = 0.0_f64;
            let mut high = 1.0_f64;
            let mut best: Option<(P, Vec<f64>)> = None;
            for _ in 0..4 {
                if steps >= max_steps {
                    break;
                }
                let mid = (low + high) * 0.5;
                let mut working = fields.clone();
                if let Some(candidate) = evaluate(original * mid, &mut working, &mut steps) {
                    high = mid;
                    best = Some((candidate, working));
                } else {
                    low = mid;
                }
            }
            if let Some((candidate, new_fields)) = best {
                current = candidate;
                fields = new_fields;
            }
        }
    }
    Some(MinimizedRepro {
        parameter: display(current),
        seed,
        signature,
        steps,
    })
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
    if let Some(signature) = candidate.failure_signature {
        return BoundarySweepOutcome::SilentWrong {
            point,
            reason: format!(
                "{signature}: structural audit failed (signed_volume={}, surface_area={}, gwn_clean={})",
                candidate.signed_volume, candidate.surface_area, candidate.gwn_clean
            ),
        };
    }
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

    #[test]
    fn structural_signatures_are_triaged_ahead_of_generic_silent_wrong() {
        let double_cover = audit_fail_closed_sweep(&[0.5], 1.0e-6, |_| {
            Ok((
                BoundaryCandidate::new(100.0, 120.0, true)
                    .with_failure_signature(Some(FailureTriage::DoubleCoverOverlap.code())),
                (100.0, 120.0),
            ))
        })
        .expect("sweep");
        let message = double_cover.failure_message("purity").expect("message");
        assert!(message.starts_with("[DOUBLE_COVER_OVERLAP] "), "{message}");
        assert_eq!(
            FailureTriage::classify(&message, None),
            FailureTriage::DoubleCoverOverlap
        );

        let over_faceted = audit_fail_closed_sweep(&[0.5], 1.0e-6, |_| {
            Ok((
                BoundaryCandidate::new(100.0, 120.0, true)
                    .with_failure_signature(Some(FailureTriage::OverFaceted.code())),
                (100.0, 120.0),
            ))
        })
        .expect("sweep");
        let message = over_faceted.failure_message("purity").expect("message");
        assert!(message.starts_with("[OVER_FACETED] "), "{message}");
        assert_eq!(
            FailureTriage::classify(&message, None),
            FailureTriage::OverFaceted
        );
    }

    #[test]
    fn minimizer_shrinks_a_failing_probe_with_bounded_steps() {
        let repro = minimize_silent_wrong(
            1.0_f64,
            0x1234,
            8,
            vec![(1.0, true), (0.5, false)],
            |fields| Some(fields[0]),
            |value| (value > 0.3).then(|| FailureTriage::SilentWrongBoundary.code().to_owned()),
            |value| format!("value={value:.6}"),
        )
        .expect("reproduced failure");
        assert_eq!(repro.seed, 0x1234);
        assert_eq!(repro.signature, "SILENT_WRONG_BOUNDARY");
        assert!(repro.steps <= 5, "steps={}", repro.steps);
        assert!(repro.parameter.starts_with("value="));
        let value: f64 = repro
            .parameter
            .trim_start_matches("value=")
            .parse()
            .expect("value");
        assert!((0.3..0.45).contains(&value), "minimized value {value}");
    }
}

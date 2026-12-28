//! Closed-form volume oracles for twisted lofts and operator volume deltas.
//!
//! These audits fail closed on non-finite or invalid reference measures and
//! attach the `SILENT_WRONG_BOUNDARY` triage signature when an accepted result
//! drifts beyond its analytic envelope.

use serde::Serialize;

use crate::{FailureTriage, MinimizedRepro};

/// Relative tolerance applied to closed-form twisted prismatoid volumes.
pub const TWISTED_PRISMATOID_RELATIVE_TOLERANCE: f64 = 1.0e-4;

/// Analytic volume of a square-to-square twisted prismatoid.
///
/// For a prismatoid with height `h`, square side `s` and relative twist
/// `theta`, the closed-form volume is `h * s^2 * (2 + cos(theta)) / 3`.
pub fn twisted_prismatoid_volume(height: f64, side: f64, twist_radians: f64) -> f64 {
    height * side * side * (2.0 + twist_radians.cos()) / 3.0
}

/// Result of auditing a measured twisted-loft volume against its analytic
/// prismatoid volume.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PrismatoidVolumeAudit {
    /// Measured volume of the accepted solid.
    pub measured_volume: f64,
    /// Closed-form prismatoid volume.
    pub expected_volume: f64,
    /// Signed volume delta `measured - expected`.
    pub volume_delta: f64,
    /// Relative volume error `|delta| / expected`.
    pub relative_error: f64,
    /// Relative tolerance applied to the audit.
    pub tolerance: f64,
    /// Whether the volume fit the closed-form bound.
    pub passed: bool,
}

impl PrismatoidVolumeAudit {
    /// Returns the tagged `SILENT_WRONG_BOUNDARY` message when the audit failed.
    pub fn failure_message(&self, label: &str) -> Option<String> {
        (!self.passed).then(|| {
            format!(
                "[{}] {label}: twisted loft volume {:.9} vs prismatoid {:.9} (vol_delta={:+.6}, relative error {:.6e} > tolerance {:.3e})",
                FailureTriage::SilentWrongBoundary.code(),
                self.measured_volume,
                self.expected_volume,
                self.volume_delta,
                self.relative_error,
                self.tolerance
            )
        })
    }

    /// Returns a minimized reproducer when the audit failed.
    pub fn minimized_repro(&self, label: &str, seed: u64) -> Option<MinimizedRepro> {
        (!self.passed).then(|| MinimizedRepro {
            parameter: format!(
                "{label}: measured={:.9} expected={:.9} rel_err={:.6e}",
                self.measured_volume, self.expected_volume, self.relative_error
            ),
            seed,
            signature: FailureTriage::SilentWrongBoundary.code().to_owned(),
            steps: 1,
        })
    }
}

/// Audits a measured twisted-loft volume at the tightened `1e-4` tolerance.
// INVARIANT (WHY): A twisted loft whose analytic prismatoid volume is known
// must never accept a sub-percent drift such as +0.022% as Ok; the audit must
// return `passed == false` with the `SILENT_WRONG_BOUNDARY` signature.
// Guarded by mutation_16_twisted_loft_subtle_volume_drift_is_caught.
pub fn audit_prismatoid_volume(
    measured_volume: f64,
    expected_volume: f64,
) -> PrismatoidVolumeAudit {
    audit_prismatoid_volume_with_tolerance(
        measured_volume,
        expected_volume,
        TWISTED_PRISMATOID_RELATIVE_TOLERANCE,
    )
}

/// Audits a measured twisted-loft volume at an explicit relative tolerance.
// INVARIANT (WHY): Invalid references or non-finite measures must fail closed,
// and a relative error strictly above `tolerance` must fail the audit.
// Guarded by volume_audit_rejects_invalid_reference_and_precision_drift.
pub fn audit_prismatoid_volume_with_tolerance(
    measured_volume: f64,
    expected_volume: f64,
    tolerance: f64,
) -> PrismatoidVolumeAudit {
    let valid = tolerance.is_finite()
        && tolerance > 0.0
        && measured_volume.is_finite()
        && expected_volume.is_finite()
        && expected_volume > 0.0;
    let volume_delta = measured_volume - expected_volume;
    let relative_error = if valid {
        volume_delta.abs() / expected_volume.abs().max(f64::MIN_POSITIVE)
    } else {
        f64::INFINITY
    };
    PrismatoidVolumeAudit {
        measured_volume,
        expected_volume,
        volume_delta,
        relative_error,
        tolerance,
        passed: valid && relative_error.is_finite() && relative_error <= tolerance,
    }
}

/// Geometric operation class used by [`audit_operation_volume_sign`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub enum VolumeOperation {
    /// Convex edge fillet with a radius and total filleted edge length.
    ConvexFillet {
        /// Fillet radius.
        radius: f64,
        /// Sum of the filleted convex edge lengths.
        edge_length: f64,
    },
    /// Convex edge chamfer with a distance and total chamfered edge length.
    ConvexChamfer {
        /// Chamfer distance.
        distance: f64,
        /// Sum of the chamfered convex edge lengths.
        edge_length: f64,
    },
    /// Concave edge fillet, which adds material to the solid.
    ConcaveFillet {
        /// Fillet radius.
        radius: f64,
        /// Sum of the filleted concave edge lengths.
        edge_length: f64,
    },
    /// Mixed convex/concave corner blend bounded by both edge classes.
    MixedFillet {
        /// Fillet radius.
        radius: f64,
        /// Sum of convex edge lengths.
        convex_edge_length: f64,
        /// Sum of concave edge lengths.
        concave_edge_length: f64,
    },
    /// Boolean difference `A \ B`.
    BooleanDifference,
    /// Boolean intersection `A ∩ B` with the other operand's volume.
    BooleanIntersection {
        /// Volume of operand `B`.
        other_volume: f64,
    },
}

impl VolumeOperation {
    /// Stable human-readable operation name for diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ConvexFillet { .. } => "convex_fillet",
            Self::ConvexChamfer { .. } => "convex_chamfer",
            Self::ConcaveFillet { .. } => "concave_fillet",
            Self::MixedFillet { .. } => "mixed_fillet",
            Self::BooleanDifference => "boolean_difference",
            Self::BooleanIntersection { .. } => "boolean_intersection",
        }
    }
}

/// Result of auditing the sign and magnitude of one operation's volume delta.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OperationVolumeSignAudit {
    /// Operation class being audited.
    pub operation: VolumeOperation,
    /// Whether the output solid reported geometric consistency.
    pub geometric_consistent: bool,
    /// Volume before the operation.
    pub before_volume: f64,
    /// Volume after the operation.
    pub after_volume: f64,
    /// Signed volume delta `after - before`.
    pub volume_delta: f64,
    /// Allowed absolute delta bound for fillet/chamfer classes.
    pub allowed_abs_delta: Option<f64>,
    /// Whether every sign, magnitude and consistency rule passed.
    pub passed: bool,
    /// Human-readable failure reasons; empty on success.
    pub failures: Vec<String>,
}

impl OperationVolumeSignAudit {
    /// Returns the tagged `SILENT_WRONG_BOUNDARY` message when the audit failed.
    pub fn failure_message(&self, label: &str) -> Option<String> {
        (!self.passed).then(|| {
            format!(
                "[{}] {label}: {} vol_delta={:+.6} (before={:.9}, after={:.9}): {}",
                FailureTriage::SilentWrongBoundary.code(),
                self.operation.label(),
                self.volume_delta,
                self.before_volume,
                self.after_volume,
                self.failures.join("; ")
            )
        })
    }

    /// Returns a minimized reproducer when the audit failed.
    pub fn minimized_repro(&self, label: &str, seed: u64) -> Option<MinimizedRepro> {
        (!self.passed).then(|| MinimizedRepro {
            parameter: format!(
                "{label}: {} before={:.9} after={:.9} vol_delta={:+.6}",
                self.operation.label(),
                self.before_volume,
                self.after_volume,
                self.volume_delta
            ),
            seed,
            signature: FailureTriage::SilentWrongBoundary.code().to_owned(),
            steps: 1,
        })
    }

    /// Converts a failed audit into the tagged error string.
    pub fn into_result(self, label: &str) -> Result<Self, String> {
        match self.failure_message(label) {
            Some(message) => Err(message),
            None => Ok(self),
        }
    }
}

fn bounded_delta_ok(delta: f64, bound: f64, epsilon: f64) -> bool {
    delta.is_finite() && bound.is_finite() && bound >= 0.0 && delta.abs() <= bound + epsilon
}

/// Audits geometric consistency and the signed volume delta of an operator.
///
/// Convex fillets and chamfers must remove volume (`delta < 0`) and stay
/// within `radius^2 * edge_length`; concave fillets must add volume within the
/// same physical bound. Boolean differences must satisfy
/// `0 <= after <= before + eps`, and intersections must satisfy
/// `0 <= after <= min(before, other) + eps`. A non-consistent output solid or
/// any non-finite measure fails closed.
// INVARIANT (WHY): A convex fillet that increases volume, a concave fillet
// that removes it, or a Boolean that exceeds its operand bounds is a silent
// wrong result even when the output shell is closed; the oracle must flag it.
// Guarded by mutation_17_fillet_wrong_volume_sign_is_caught.
pub fn audit_operation_volume_sign(
    operation: VolumeOperation,
    before_volume: f64,
    after_volume: f64,
    is_geometric_consistent: bool,
) -> OperationVolumeSignAudit {
    let mut failures = Vec::new();
    if !is_geometric_consistent {
        failures.push("solid is not geometrically consistent".to_owned());
    }
    let finite_volumes = before_volume.is_finite() && after_volume.is_finite();
    if !(finite_volumes && before_volume > 0.0 && after_volume >= 0.0) {
        failures.push(format!(
            "volumes must be finite with before>0 and after>=0 (before={before_volume}, after={after_volume})"
        ));
    }
    let delta = after_volume - before_volume;
    let epsilon = 1.0e-9 * before_volume.abs().max(1.0);
    let mut allowed_abs_delta = None;
    if finite_volumes {
        match operation {
            VolumeOperation::ConvexFillet {
                radius,
                edge_length,
            } => {
                let bound = radius * radius * edge_length;
                allowed_abs_delta =
                    (bound.is_finite() && radius.is_finite() && edge_length.is_finite())
                        .then_some(bound);
                if !delta.is_finite() || delta >= 0.0 {
                    failures.push(format!(
                        "convex fillet must remove volume but delta={delta:+.6}"
                    ));
                }
                if !(bound.is_finite() && radius > 0.0 && edge_length > 0.0) {
                    failures.push(format!(
                        "invalid convex fillet bound radius={radius}, edge_length={edge_length}"
                    ));
                } else if !bounded_delta_ok(delta, bound, epsilon) {
                    failures.push(format!(
                        "convex fillet |delta|={:.6} exceeds geometric bound {bound:.6}",
                        delta.abs()
                    ));
                }
            }
            VolumeOperation::ConvexChamfer {
                distance,
                edge_length,
            } => {
                let bound = distance * distance * edge_length;
                allowed_abs_delta =
                    (bound.is_finite() && distance.is_finite() && edge_length.is_finite())
                        .then_some(bound);
                if !delta.is_finite() || delta >= 0.0 {
                    failures.push(format!(
                        "convex chamfer must remove volume but delta={delta:+.6}"
                    ));
                }
                if !(bound.is_finite() && distance > 0.0 && edge_length > 0.0) {
                    failures.push(format!(
                        "invalid convex chamfer bound distance={distance}, edge_length={edge_length}"
                    ));
                } else if !bounded_delta_ok(delta, bound, epsilon) {
                    failures.push(format!(
                        "convex chamfer |delta|={:.6} exceeds geometric bound {bound:.6}",
                        delta.abs()
                    ));
                }
            }
            VolumeOperation::ConcaveFillet {
                radius,
                edge_length,
            } => {
                let bound = radius * radius * edge_length;
                allowed_abs_delta =
                    (bound.is_finite() && radius.is_finite() && edge_length.is_finite())
                        .then_some(bound);
                if !delta.is_finite() || delta <= 0.0 {
                    failures.push(format!(
                        "concave fillet must add volume but delta={delta:+.6}"
                    ));
                }
                if !(bound.is_finite() && radius > 0.0 && edge_length > 0.0) {
                    failures.push(format!(
                        "invalid concave fillet bound radius={radius}, edge_length={edge_length}"
                    ));
                } else if !bounded_delta_ok(delta, bound, epsilon) {
                    failures.push(format!(
                        "concave fillet |delta|={:.6} exceeds geometric bound {bound:.6}",
                        delta.abs()
                    ));
                }
            }
            VolumeOperation::MixedFillet {
                radius,
                convex_edge_length,
                concave_edge_length,
            } => {
                let convex_bound = radius * radius * convex_edge_length;
                let concave_bound = radius * radius * concave_edge_length;
                let valid_bound = convex_bound.is_finite()
                    && concave_bound.is_finite()
                    && radius.is_finite()
                    && radius > 0.0
                    && convex_edge_length >= 0.0
                    && concave_edge_length >= 0.0
                    && convex_edge_length + concave_edge_length > 0.0;
                allowed_abs_delta = valid_bound.then_some(convex_bound.max(concave_bound));
                if !valid_bound {
                    failures.push(format!(
                        "invalid mixed fillet bound radius={radius}, convex_length={convex_edge_length}, concave_length={concave_edge_length}"
                    ));
                } else if !(delta <= concave_bound + epsilon && delta >= -convex_bound - epsilon) {
                    failures.push(format!(
                        "mixed fillet delta={delta:+.6} outside [-{convex_bound:.6}, +{concave_bound:.6}]"
                    ));
                }
            }
            VolumeOperation::BooleanDifference => {
                if !delta.is_finite() || delta > 0.0 {
                    failures.push(format!(
                        "boolean difference must not increase volume but delta={delta:+.6}"
                    ));
                }
                if after_volume > before_volume + epsilon {
                    failures.push(format!(
                        "boolean difference after={after_volume:.9} exceeds before={before_volume:.9}"
                    ));
                }
            }
            VolumeOperation::BooleanIntersection { other_volume } => {
                let upper = before_volume.min(other_volume);
                if !(other_volume.is_finite() && other_volume > 0.0) {
                    failures.push(format!(
                        "invalid intersection operand volume {other_volume}"
                    ));
                } else if after_volume > upper + epsilon {
                    failures.push(format!(
                        "boolean intersection after={after_volume:.9} exceeds min(before, other)={upper:.9}"
                    ));
                }
            }
        }
    }
    OperationVolumeSignAudit {
        operation,
        geometric_consistent: is_geometric_consistent,
        before_volume,
        after_volume,
        volume_delta: delta,
        allowed_abs_delta,
        passed: failures.is_empty(),
        failures,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prismatoid_45deg_matches_closed_form() {
        let expected = twisted_prismatoid_volume(100.0, 40.0, 45.0_f64.to_radians());
        assert!((expected - 144_379.028_329_95).abs() < 1.0e-6, "{expected}");
        let audit = audit_prismatoid_volume(expected, expected);
        assert!(audit.passed, "{audit:?}");
        assert_eq!(audit.relative_error, 0.0);
    }

    #[test]
    fn volume_audit_rejects_invalid_reference_and_precision_drift() {
        let expected = twisted_prismatoid_volume(100.0, 40.0, 45.0_f64.to_radians());
        let drifted = audit_prismatoid_volume(expected * 1.00022, expected);
        assert!(!drifted.passed, "{drifted:?}");
        let message = drifted.failure_message("loft").expect("failure message");
        assert!(message.starts_with("[SILENT_WRONG_BOUNDARY] "), "{message}");
        assert_eq!(
            FailureTriage::classify(&message, None),
            FailureTriage::SilentWrongBoundary
        );
        assert!(drifted.minimized_repro("loft", 7).is_some());
        let invalid = audit_prismatoid_volume(1.0, 0.0);
        assert!(!invalid.passed);
    }

    #[test]
    fn operation_volume_sign_classifies_operator_bounds() {
        let convex_ok = audit_operation_volume_sign(
            VolumeOperation::ConvexFillet {
                radius: 1.0,
                edge_length: 10.0,
            },
            100.0,
            97.0,
            true,
        );
        assert!(convex_ok.passed, "{convex_ok:?}");
        let convex_bad = audit_operation_volume_sign(
            VolumeOperation::ConvexFillet {
                radius: 1.0,
                edge_length: 10.0,
            },
            100.0,
            101.0,
            true,
        );
        assert!(!convex_bad.passed);
        let inconsistent = audit_operation_volume_sign(
            VolumeOperation::ConcaveFillet {
                radius: 1.0,
                edge_length: 10.0,
            },
            100.0,
            101.0,
            false,
        );
        assert!(!inconsistent.passed);
        let diff_ok =
            audit_operation_volume_sign(VolumeOperation::BooleanDifference, 100.0, 40.0, true);
        assert!(diff_ok.passed, "{diff_ok:?}");
        let diff_bad =
            audit_operation_volume_sign(VolumeOperation::BooleanDifference, 100.0, 100.5, true);
        assert!(!diff_bad.passed);
        let and_ok = audit_operation_volume_sign(
            VolumeOperation::BooleanIntersection { other_volume: 20.0 },
            100.0,
            15.0,
            true,
        );
        assert!(and_ok.passed, "{and_ok:?}");
        let and_bad = audit_operation_volume_sign(
            VolumeOperation::BooleanIntersection { other_volume: 20.0 },
            100.0,
            25.0,
            true,
        );
        assert!(!and_bad.passed);
    }
}

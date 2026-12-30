//! One-line structured triage labels for failed benchmark cases.
//!
//! The label is a stable uppercase code that can be parsed from both JSON
//! detail strings and terminal output without guessing from free-form errors.

use serde::Serialize;

/// Structural failure category attached to a failed case or oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FailureTriage {
    /// An oracle or sub-check panicked instead of returning a verdict.
    OraclePanic,
    /// The STEP round-trip inverted a solid whose in-memory volume is positive.
    StepInverted,
    /// The second STEP pass drifted in volume, surface area or face count.
    StepRtDrift,
    /// The STEP round-trip changed orientation or created degenerate faces.
    StepRtOrientation,
    /// A degenerate axis/pole face produced a zero-region or zero-area loop.
    DegenerateAxisFace,
    /// In-memory trimming or TCB verification cracked while STEP still parsed.
    InMemTrimCrack,
    /// A boundary sweep point returned Ok but failed sign, measure or shell checks.
    SilentWrongBoundary,
    /// Winding field shows a region covered twice (w approximately 2).
    DoubleCoverOverlap,
    /// Winding field or signed volume shows an inverted shell (w approximately -1).
    InvertedShell,
    /// The across-face winding jump differs from one beyond tolerance.
    WindingJumpBroken,
    /// A positive offset volume violated the Minkowski rolling-ball Steiner
    /// volume.
    SemanticOffsetMismatch,
    /// An operator output lost an expected analytic surface family.
    SurfaceTypeDowngrade,
    /// A tessellation exploded in face or triangle count versus expectation.
    OverFaceted,
    /// A new operator passed canonical axes but failed a rotated or scaled transform.
    NonGeneralHardcode,
    /// STEP export silently downgraded or lost a required analytic entity.
    StepEntityLoss,
    /// One case worker exceeded the single-case memory budget.
    RamBloat,
    /// The isolated case worker was killed by the hard timeout watchdog.
    TimeoutBlowup,
    /// The case failed because of a budget timeout or excessive bloat.
    PerfBloat,
    /// A Boolean result had no boundary shells at all.
    BooleanNoBoundary,
    /// A Boolean result had an open or inconsistently oriented shell.
    BooleanOpenShell,
    /// A closed shell's Euler-Poincare genus differs from the expected genus.
    TopoGenusMismatch,
    /// No more specific structural label matched.
    Unclassified,
}

impl FailureTriage {
    /// Stable uppercase label emitted in details and reports.
    pub const fn code(self) -> &'static str {
        match self {
            Self::OraclePanic => "ORACLE_PANIC",
            Self::StepInverted => "STEP_INVERTED",
            Self::StepRtDrift => "STEP_RT_DRIFT",
            Self::StepRtOrientation => "STEP_RT_ORIENTATION",
            Self::DegenerateAxisFace => "DEGENERATE_AXIS_FACE",
            Self::InMemTrimCrack => "IN_MEM_TRIM_CRACK",
            Self::SilentWrongBoundary => "SILENT_WRONG_BOUNDARY",
            Self::DoubleCoverOverlap => "DOUBLE_COVER_OVERLAP",
            Self::InvertedShell => "INVERTED_SHELL",
            Self::WindingJumpBroken => "WINDING_JUMP_BROKEN",
            Self::SemanticOffsetMismatch => "SEMANTIC_OFFSET_MISMATCH",
            Self::SurfaceTypeDowngrade => "SURFACE_TYPE_DOWNGRADE",
            Self::OverFaceted => "OVER_FACETED",
            Self::NonGeneralHardcode => "NON_GENERAL_HARDCODE",
            Self::StepEntityLoss => "STEP_ENTITY_LOSS",
            Self::RamBloat => "RAM_BLOAT",
            Self::TimeoutBlowup => "TIMEOUT_BLOWUP",
            Self::PerfBloat => "PERF_BLOAT",
            Self::BooleanNoBoundary => "BOOLEAN_NO_BOUNDARY",
            Self::BooleanOpenShell => "BOOLEAN_OPEN_SHELL",
            Self::TopoGenusMismatch => "TOPO_GENUS_MISMATCH",
            Self::Unclassified => "UNCLASSIFIED",
        }
    }

    /// Classifies a failure detail and optional B-Rep metric snapshot.
    pub fn classify(detail: &str, zero_area_face_count: Option<usize>) -> Self {
        let lower = detail.to_ascii_lowercase();
        if lower.contains("panicked") || lower.contains("[panic]") || lower.contains("oracle_panic")
        {
            Self::OraclePanic
        } else if lower.contains("step_rt_drift") {
            Self::StepRtDrift
        } else if lower.contains("step_rt_orientation") {
            Self::StepRtOrientation
        } else if lower.contains("double_cover_overlap") {
            Self::DoubleCoverOverlap
        } else if lower.contains("inverted_shell") {
            Self::InvertedShell
        } else if lower.contains("winding_jump_broken") {
            Self::WindingJumpBroken
        } else if lower.contains("semantic_offset_mismatch")
            || lower.contains("semantic offset mismatch")
            || lower.contains("steiner")
        {
            Self::SemanticOffsetMismatch
        } else if lower.contains("surface_type_downgrade")
            || lower.contains("surface type downgrade")
        {
            Self::SurfaceTypeDowngrade
        } else if lower.contains("over_faceted") {
            Self::OverFaceted
        } else if lower.contains("non_general_hardcode") || lower.contains("non-general hardcode") {
            Self::NonGeneralHardcode
        } else if lower.contains("step_entity_loss") || lower.contains("step entity loss") {
            Self::StepEntityLoss
        } else if lower.contains("timeout_blowup") || lower.contains("timeout blowup") {
            Self::TimeoutBlowup
        } else if lower.contains("ram_bloat") || lower.contains("ram bloat") {
            Self::RamBloat
        } else if lower.contains("topo_genus_mismatch") || lower.contains("genus mismatch") {
            Self::TopoGenusMismatch
        } else if lower.contains("silent_wrong_boundary") {
            Self::SilentWrongBoundary
        } else if lower.contains("inside out")
            || lower.contains("inside-out")
            || lower.contains("is inverted")
            || lower.contains("faces face into it")
        {
            Self::StepInverted
        } else if lower.contains("zero-region")
            || lower.contains("zero area")
            || lower.contains("zero-area")
            || zero_area_face_count.is_some_and(|count| count > 0)
        {
            Self::DegenerateAxisFace
        } else if lower.contains("tcb geometric verification failed")
            || lower.contains("in-memory trim")
            || lower.contains("trim crack")
            || (lower.contains("in-memory")
                && (lower.contains("open")
                    || lower.contains("non-manifold")
                    || lower.contains("t-junction")))
        {
            Self::InMemTrimCrack
        } else if lower.contains("timeout")
            || lower.contains("exceeded")
            || lower.contains("budget")
            || lower.contains("quadratic slowdown")
        {
            Self::PerfBloat
        } else if lower.contains("no boundary shell") {
            Self::BooleanNoBoundary
        } else if lower.contains("invalid output shell")
            || lower.contains("not oriented and closed")
            || lower.contains("open shell")
            || lower.contains("not closed")
        {
            Self::BooleanOpenShell
        } else {
            Self::Unclassified
        }
    }

    /// Prefixes `detail` once with its structural tag.
    pub fn tag_detail(self, detail: &str) -> String {
        let prefix = format!("[{}]", self.code());
        if self == Self::Unclassified || detail.starts_with(&prefix) {
            detail.to_owned()
        } else {
            format!("{prefix} {detail}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_all_triage_labels() {
        assert_eq!(
            FailureTriage::classify("[PANIC] tolerance must be no less than 1e-6", None),
            FailureTriage::OraclePanic
        );
        assert_eq!(
            FailureTriage::classify("its STEP's solid is inside out", None),
            FailureTriage::StepInverted
        );
        assert_eq!(
            FailureTriage::classify("STEP reload measurement audit failed", Some(4)),
            FailureTriage::DegenerateAxisFace
        );
        assert_eq!(
            FailureTriage::classify("zero-region face loop: face 2 wire 0", None),
            FailureTriage::DegenerateAxisFace
        );
        assert_eq!(
            FailureTriage::classify("TCB geometric verification failed: max deviation", None),
            FailureTriage::InMemTrimCrack
        );
        assert_eq!(
            FailureTriage::classify("case exceeded 15 second timeout", None),
            FailureTriage::PerfBloat
        );
        assert_eq!(
            FailureTriage::classify("invalid output shell for and: no boundary shells", None),
            FailureTriage::BooleanNoBoundary
        );
        assert_eq!(
            FailureTriage::classify(
                "invalid output shell for or: This shell is not oriented and closed.",
                None
            ),
            FailureTriage::BooleanOpenShell
        );
        assert_eq!(
            FailureTriage::classify("[STEP_RT_DRIFT] pass 2 volume drifted", None),
            FailureTriage::StepRtDrift
        );
        assert_eq!(
            FailureTriage::classify("[STEP_RT_ORIENTATION] pass 2 zero-region faces", None),
            FailureTriage::StepRtOrientation
        );
        assert_eq!(
            FailureTriage::classify("[SILENT_WRONG_BOUNDARY] point returned Ok", None),
            FailureTriage::SilentWrongBoundary
        );
        assert_eq!(
            FailureTriage::classify("[DOUBLE_COVER_OVERLAP] w=2", None),
            FailureTriage::DoubleCoverOverlap
        );
        assert_eq!(
            FailureTriage::classify("[INVERTED_SHELL] w=-1", None),
            FailureTriage::InvertedShell
        );
        assert_eq!(
            FailureTriage::classify("[WINDING_JUMP_BROKEN] jump", None),
            FailureTriage::WindingJumpBroken
        );
        assert_eq!(
            FailureTriage::classify("[OVER_FACETED] triangles", None),
            FailureTriage::OverFaceted
        );
        assert_eq!(
            FailureTriage::classify("[OVER_FACETED] sphere", None),
            FailureTriage::OverFaceted
        );
        assert_eq!(
            FailureTriage::classify("[NON_GENERAL_HARDCODE] rotated", None),
            FailureTriage::NonGeneralHardcode
        );
        assert_eq!(
            FailureTriage::classify("[STEP_ENTITY_LOSS] downgraded", None),
            FailureTriage::StepEntityLoss
        );
        assert_eq!(
            FailureTriage::classify("[RAM_BLOAT] 557 MiB", None),
            FailureTriage::RamBloat
        );
        assert_eq!(
            FailureTriage::classify("[TIMEOUT_BLOWUP] killed at 30.0s", None),
            FailureTriage::TimeoutBlowup
        );
        assert_eq!(
            FailureTriage::classify("[TOPO_GENUS_MISMATCH] genus 1 expected 0", None),
            FailureTriage::TopoGenusMismatch
        );
        assert_eq!(
            FailureTriage::TopoGenusMismatch.code(),
            "TOPO_GENUS_MISMATCH"
        );
        assert_eq!(
            FailureTriage::classify("something unexpected", None),
            FailureTriage::Unclassified
        );
    }

    #[test]
    fn tags_detail_once() {
        let tagged = FailureTriage::BooleanNoBoundary
            .tag_detail("invalid output shell for and: no boundary shells");
        assert_eq!(
            tagged,
            "[BOOLEAN_NO_BOUNDARY] invalid output shell for and: no boundary shells"
        );
        assert_eq!(FailureTriage::BooleanNoBoundary.tag_detail(&tagged), tagged);
        assert_eq!(FailureTriage::Unclassified.tag_detail("plain"), "plain");
    }
}

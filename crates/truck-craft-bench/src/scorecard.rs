//! Paper readiness scorecard shared by benchmark reports and diffs.
//!
//! Cases are tagged to the four specification-driven paper groups from a
//! static identifier mapping, without requiring older JSON reports to carry
//! explicit `paper_tags` metadata. The rendered table always has exactly four
//! data rows and reports pass counts, silent-wrong failures, fail-closed
//! refusals, self-intersection detections, median latency and peak RSS.

use crate::{CaseRecord, GeneralizationSplit, Outcome, RAM_BLOAT_THRESHOLD_MB, SsiCaseRecord};
use serde::Serialize;
use truck_craft_verify::FailureTriage;

/// One of the four paper suites measured by the scorecard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Paper {
    /// Paper 1: hybrid Boolean surfaces and inclusion-exclusion laws.
    Paper1,
    /// Paper 2: NURBS surface/surface intersection overlap and singularities.
    Paper2,
    /// Paper 3: Antipodal generalized winding numbers.
    Paper3,
    /// Paper 4: self-intersection-free meshing and extreme geometry.
    Paper4,
}

impl Paper {
    /// All four papers in display order.
    pub const ALL: [Self; 4] = [Self::Paper1, Self::Paper2, Self::Paper3, Self::Paper4];

    /// Stable short tag written into JSON metadata when present.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Paper1 => "paper1_hybrid_boolean",
            Self::Paper2 => "paper2_nurbs_ssi",
            Self::Paper3 => "paper3_antipodal_gwn",
            Self::Paper4 => "paper4_si_free_tessellation",
        }
    }

    /// Human-readable row label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Paper1 => "Paper 1 (Hybrid Boolean)",
            Self::Paper2 => "Paper 2 (NURBS SSI)",
            Self::Paper3 => "Paper 3 (Antipodal GWN)",
            Self::Paper4 => "Paper 4 (SI-Free Tessellation)",
        }
    }
}

fn add_tag(tags: &mut Vec<Paper>, paper: Paper) {
    if !tags.contains(&paper) {
        tags.push(paper);
    }
}

/// Infers the paper tags for one case or SSI corpus identifier.
///
/// The mapping intentionally covers the dedicated `paper/...` cases plus the
/// existing related cases (`ssi-corpus`, Steinmetz, thin-wall torture and
/// other stress probes) so legacy reports without explicit tags still produce
/// a stable scorecard.
pub fn paper_tags(case_id: &str) -> Vec<Paper> {
    let mut tags = Vec::new();
    if let Some(name) = case_id.strip_prefix("paper/") {
        if name.contains("paper1") {
            add_tag(&mut tags, Paper::Paper1);
        }
        if name.contains("paper2") {
            add_tag(&mut tags, Paper::Paper2);
        }
        if name.contains("paper3") {
            add_tag(&mut tags, Paper::Paper3);
        }
        if name.contains("paper4") {
            add_tag(&mut tags, Paper::Paper4);
        }
        return tags;
    }
    if case_id.starts_with("ssi/") {
        add_tag(&mut tags, Paper::Paper2);
        return tags;
    }
    let family = case_id.split('/').next().unwrap_or("");
    let name = case_id
        .rsplit('/')
        .next()
        .unwrap_or(case_id)
        .to_ascii_lowercase();
    match family {
        "a" => {
            if name.starts_with("coplanar") || name == "annular_boss_union" {
                add_tag(&mut tags, Paper::Paper1);
            }
        }
        "b" => {
            if name.starts_with("ssi")
                || name == "cylinder_cylinder_tee_intersection"
                || name == "cylinder_through_plate_intersection"
            {
                add_tag(&mut tags, Paper::Paper2);
            }
            if name.starts_with("tangent_cylinder")
                || name == "cylinder_cylinder_tee_union"
                || name == "cylinder_through_plate_intersection"
            {
                add_tag(&mut tags, Paper::Paper1);
            }
        }
        "c" => {
            if name == "cylinder_cross_seam" {
                add_tag(&mut tags, Paper::Paper1);
            }
        }
        "e" => {
            if name.starts_with("chain_union") {
                add_tag(&mut tags, Paper::Paper1);
            }
            if name.starts_with("sliver_union") {
                add_tag(&mut tags, Paper::Paper4);
            }
        }
        "g" => {
            if name.ends_with("_boolean_cut") {
                add_tag(&mut tags, Paper::Paper1);
            }
        }
        "h" => {
            if name.contains("steinmetz") {
                add_tag(&mut tags, Paper::Paper1);
                add_tag(&mut tags, Paper::Paper3);
            }
            if name.starts_with("shell") {
                add_tag(&mut tags, Paper::Paper4);
            }
            if name == "shell_sphere_cone_open" {
                add_tag(&mut tags, Paper::Paper3);
            }
        }
        "i" => {
            if name.starts_with("boolean")
                || name.starts_with("brep410")
                || name.starts_with("v011")
                || matches!(
                    name.as_str(),
                    "box_pocket_rounded_then_cut"
                        | "curved_grid_boolean_stress"
                        | "ice_cream_cone"
                        | "small_cylinder_raised_a_hundredth_common"
                        | "viviani_common"
                )
            {
                add_tag(&mut tags, Paper::Paper1);
            }
            if name.starts_with("nurbs") {
                add_tag(&mut tags, Paper::Paper2);
            }
            if name.starts_with("tess") {
                add_tag(&mut tags, Paper::Paper4);
            }
            if matches!(
                name.as_str(),
                "brep410_steinmetz_union" | "brep410_two_balls_common_tiny"
            ) {
                add_tag(&mut tags, Paper::Paper3);
            }
        }
        "k" => {
            if name.starts_with("acid") {
                add_tag(&mut tags, Paper::Paper1);
            }
        }
        "m" => match name.as_str() {
            "boolean_algebra_laws"
            | "scale_rigid_invariance"
            | "stepped_tower_coplanar_union"
            | "bspline_loft_core_cut" => add_tag(&mut tags, Paper::Paper1),
            "cut_spherical_dome_roof" => {
                add_tag(&mut tags, Paper::Paper1);
                add_tag(&mut tags, Paper::Paper3);
            }
            _ => {}
        },
        "matrix" => match name.as_str() {
            "boolean_slant_and_overlap" | "multi_stage_acid" => add_tag(&mut tags, Paper::Paper1),
            "ssi_topology_contract" => add_tag(&mut tags, Paper::Paper2),
            "shell_offset_boundaries" | "thin_wall_mesh_torture" => {
                add_tag(&mut tags, Paper::Paper3);
                add_tag(&mut tags, Paper::Paper4);
            }
            _ => {}
        },
        _ => {}
    }
    tags
}

/// One case snapshot consumed by the scorecard aggregator.
#[derive(Clone, Debug)]
pub struct ScorecardCase {
    /// Stable case or corpus identifier.
    pub id: String,
    /// Outcome text (`pass`, `fail` or `skip`).
    pub outcome: String,
    /// Failure detail text.
    pub detail: String,
    /// Wall-clock duration in milliseconds, when recorded.
    pub duration_ms: Option<f64>,
    /// Peak resident set size in MiB, when recorded.
    pub peak_rss_mb: Option<f64>,
    /// Public/holdout split recorded by generalization matrices.
    pub generalization: Option<GeneralizationSplit>,
    /// Whether the case attached an auto-minimized reproducer.
    pub has_minimized_repro: bool,
    /// Full auto-minimized reproducer when one was recorded.
    pub minimized_repro: Option<truck_craft_verify::MinimizedRepro>,
}

impl ScorecardCase {
    /// Creates a scorecard snapshot from raw fields.
    pub fn new(
        id: impl Into<String>,
        outcome: impl Into<String>,
        detail: impl Into<String>,
        duration_ms: Option<f64>,
        peak_rss_mb: Option<f64>,
    ) -> Self {
        Self {
            id: id.into(),
            outcome: outcome.into(),
            detail: detail.into(),
            duration_ms,
            peak_rss_mb,
            generalization: None,
            has_minimized_repro: false,
            minimized_repro: None,
        }
    }
}

/// Builds scorecard cases from benchmark case records and optional SSI corpus
/// comparisons.
pub fn scorecard_cases(records: &[CaseRecord], ssi_corpus: &[SsiCaseRecord]) -> Vec<ScorecardCase> {
    let cases = records.iter().map(|record| {
        let outcome = match record.outcome {
            Outcome::Pass => "pass",
            Outcome::Fail => "fail",
            Outcome::Skip => "skip",
        };
        let mut case = ScorecardCase::new(
            record.id,
            outcome,
            record.detail.clone(),
            Some(record.duration.as_secs_f64() * 1_000.0),
            record.peak_rss_mb,
        );
        case.generalization = record.generalization.clone();
        case.has_minimized_repro = record.minimized_repro.is_some();
        case.minimized_repro = record.minimized_repro.clone();
        case
    });
    let ssi = ssi_corpus.iter().map(|record| {
        ScorecardCase::new(
            format!("ssi/{}", record.id),
            record.outcome.clone(),
            record.detail.clone(),
            None,
            None,
        )
    });
    cases.chain(ssi).collect()
}

/// One builder-priority bug entry for the console and JSON reports.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PriorityBugEntry {
    /// Stable case identifier.
    pub case_id: String,
    /// Structural triage label.
    pub triage: String,
    /// Exact metric extracted from the case (ms, MiB, vol_delta or non_manifold).
    pub exact_metric: String,
    /// Minimized reproducer seed/parameter or the isolated worker command.
    pub minimized_repro_seed_or_cmd: String,
}

fn extract_token_after(text: &str, marker: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let index = lower.find(marker)? + marker.len();
    let tail = text[index..].trim_start_matches(|character: char| {
        character.is_whitespace() || matches!(character, '=' | ':')
    });
    let token: String = tail
        .chars()
        .take_while(|character| {
            !character.is_whitespace() && !matches!(character, ',' | ';' | ')' | ']' | '}')
        })
        .collect();
    (!token.is_empty()).then_some(token)
}

fn priority_ram_bloat(case: &ScorecardCase) -> bool {
    case.peak_rss_mb
        .is_some_and(|value| value.is_finite() && value > RAM_BLOAT_THRESHOLD_MB)
        || case.detail.to_ascii_uppercase().contains("RAM_BLOAT")
        || case.generalization.as_ref().is_some_and(|split| {
            split.details.iter().any(|detail| {
                detail
                    .peak_rss_mb
                    .is_some_and(|value| value.is_finite() && value > RAM_BLOAT_THRESHOLD_MB)
                    || detail.detail.to_ascii_uppercase().contains("RAM_BLOAT")
            })
        })
}

/// Independent trim-oracle and compute-budget triage codes recognized by the
/// benchmark scorecard, matching `TrimOracleError::code()` plus the budget
/// determinism contract.
pub const ORACLE_TRIAGE_CODES: [&str; 4] = [
    "PCURVE_SELF_INTERSECTING",
    "PERIODIC_WINDING_MISMATCH",
    "TRIM_MESH_DISAGREEMENT",
    "NON_DETERMINISTIC_BUDGET",
];

/// Classifies a failure detail using the bench-local oracle codes first and
/// the shared `FailureTriage` labels as fallback.
pub fn bench_triage_code(detail: &str) -> &'static str {
    let upper = detail.to_ascii_uppercase();
    for code in ORACLE_TRIAGE_CODES {
        if upper.contains(code) {
            return code;
        }
    }
    FailureTriage::classify(detail, None).code()
}

fn priority_triages(case: &ScorecardCase) -> Vec<(u8, &'static str)> {
    if case.outcome == "skip" {
        return Vec::new();
    }
    let failed = case.outcome == "fail";
    let code = bench_triage_code(&case.detail);
    let upper = case.detail.to_ascii_uppercase();
    let mut entries = Vec::new();
    if failed
        && (SILENT_WRONG_CODES.contains(&code)
            || upper.contains("SILENT_WRONG_BOUNDARY")
            || upper.contains("STEP_INVERTED"))
    {
        let triage = if upper.contains("STEP_INVERTED") {
            "STEP_INVERTED"
        } else if upper.contains("SILENT_WRONG_BOUNDARY")
            || code == "UNCLASSIFIED"
            || code == "NON_DETERMINISTIC_BUDGET"
        {
            "SILENT_WRONG_BOUNDARY"
        } else {
            code
        };
        entries.push((1, triage));
    }
    if failed && (code == "TIMEOUT_BLOWUP" || upper.contains("TIMEOUT_BLOWUP")) {
        entries.push((2, "TIMEOUT_BLOWUP"));
    }
    if priority_ram_bloat(case) {
        entries.push((3, "RAM_BLOAT"));
    }
    if failed
        && (code == "NON_GENERAL_HARDCODE"
            || upper.contains("NON_GENERAL_HARDCODE")
            || upper.contains("NON-GENERAL HARDCODE"))
    {
        entries.push((4, "NON_GENERAL_HARDCODE"));
    }
    entries
}

fn priority_peak_rss(case: &ScorecardCase) -> Option<f64> {
    let detail_peak = case.generalization.as_ref().and_then(|split| {
        split
            .details
            .iter()
            .filter_map(|detail| detail.peak_rss_mb)
            .filter(|value| value.is_finite())
            .reduce(f64::max)
    });
    match (case.peak_rss_mb, detail_peak) {
        (Some(case_peak), Some(detail_peak)) => Some(case_peak.max(detail_peak)),
        (Some(case_peak), None) => Some(case_peak),
        (None, Some(detail_peak)) => Some(detail_peak),
        (None, None) => None,
    }
}

fn priority_exact_metric(case: &ScorecardCase, triage: &str) -> String {
    if triage == "RAM_BLOAT" {
        return priority_peak_rss(case)
            .map_or_else(|| "RAM_BLOAT".to_owned(), |value| format!("{value:.1} MiB"));
    }
    if triage == "TIMEOUT_BLOWUP" {
        return case
            .duration_ms
            .map_or_else(|| "timeout".to_owned(), |value| format!("{value:.1} ms"));
    }
    let mut parts = Vec::new();
    if let Some(value) = extract_token_after(&case.detail, "non_manifold_edges")
        .or_else(|| extract_token_after(&case.detail, "non_manifold"))
    {
        parts.push(format!("non_manifold={value}"));
    }
    if let Some(value) = extract_token_after(&case.detail, "vol_delta") {
        parts.push(format!("vol_delta={value}"));
    }
    if parts.is_empty() {
        case.duration_ms
            .map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1} ms"))
    } else {
        parts.join("; ")
    }
}

fn priority_repro(case: &ScorecardCase) -> String {
    match &case.minimized_repro {
        Some(repro) => format!(
            "seed={:#x} parameter={}",
            repro.seed,
            repro.parameter.replace('|', "\\|").replace('\n', " ")
        ),
        None => format!(
            "cargo run --release -p truck-craft-bench -- --case-worker {}",
            case.id
        ),
    }
}

/// Builds the ordered `Priority Bug Queue for Builder` from scorecard cases.
///
/// Clean fail-closed refusals are excluded; real bugs are grouped in the fixed
/// order `SILENT_WRONG_BOUNDARY/STEP_INVERTED`, `TIMEOUT_BLOWUP`,
/// `RAM_BLOAT (> 150 MiB)`, then `NON_GENERAL_HARDCODE`.
pub fn priority_bug_queue(cases: &[ScorecardCase]) -> Vec<PriorityBugEntry> {
    let mut ranked: Vec<(u8, &str, PriorityBugEntry)> = cases
        .iter()
        .flat_map(|case| {
            priority_triages(case).into_iter().map(|(rank, triage)| {
                (
                    rank,
                    case.id.as_str(),
                    PriorityBugEntry {
                        case_id: case.id.clone(),
                        triage: triage.to_owned(),
                        exact_metric: priority_exact_metric(case, triage),
                        minimized_repro_seed_or_cmd: priority_repro(case),
                    },
                )
            })
        })
        .collect();
    ranked.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.cmp(right.1))
            .then_with(|| left.2.triage.cmp(&right.2.triage))
    });
    ranked.into_iter().map(|(_, _, entry)| entry).collect()
}

/// Renders the `## Priority Bug Queue for Builder` Markdown table.
pub fn render_priority_bug_queue(entries: &[PriorityBugEntry]) -> String {
    let mut output = String::from(
        "## Priority Bug Queue for Builder\n\n| Case | Triage | Exact Metric | Minimized Repro Seed / Command |\n| --- | --- | --- | --- |\n",
    );
    if entries.is_empty() {
        output.push_str("| - | - | - | - |\n");
    }
    for entry in entries {
        output.push_str(&format!(
            "| `{}` | {} | {} | {} |\n",
            entry.case_id,
            entry.triage,
            entry.exact_metric.replace('|', "\\|").replace('\n', " "),
            entry
                .minimized_repro_seed_or_cmd
                .replace('|', "\\|")
                .replace('\n', " ")
        ));
    }
    output
}

/// One rendered scorecard row.
#[derive(Clone, Debug, PartialEq)]
pub struct ScorecardRow {
    /// Paper group.
    pub paper: Paper,
    /// Tagged cases with a passing outcome.
    pub pass: usize,
    /// All tagged cases.
    pub total: usize,
    /// Failed cases carrying a silent-wrong signature.
    pub silent_wrong: usize,
    /// Failed cases explicitly refused without a silent-wrong signature.
    pub fail_closed: usize,
    /// Cases whose detail reports a positive self-intersection count.
    pub si_positive: usize,
    /// Median duration over tagged cases, in milliseconds.
    pub median_ms: Option<f64>,
    /// Largest peak RSS over tagged cases, in MiB.
    pub peak_rss_mb: Option<f64>,
    /// Pass delta against the shared baseline cases, or `N/A`.
    pub delta: String,
}

const SILENT_WRONG_CODES: [&str; 14] = [
    "SILENT_WRONG_BOUNDARY",
    "DOUBLE_COVER_OVERLAP",
    "INVERTED_SHELL",
    "WINDING_JUMP_BROKEN",
    "SEMANTIC_OFFSET_MISMATCH",
    "SURFACE_TYPE_DOWNGRADE",
    "OVER_FACETED",
    "STEP_INVERTED",
    "STEP_RT_ORIENTATION",
    "TOPO_GENUS_MISMATCH",
    "PCURVE_SELF_INTERSECTING",
    "PERIODIC_WINDING_MISMATCH",
    "TRIM_MESH_DISAGREEMENT",
    "NON_DETERMINISTIC_BUDGET",
];

fn is_silent_wrong(detail: &str) -> bool {
    SILENT_WRONG_CODES.contains(&bench_triage_code(detail))
}

fn parse_number_after(lower: &str, marker: &str) -> bool {
    lower.match_indices(marker).any(|(index, _)| {
        let tail = &lower[index + marker.len()..];
        let trimmed = tail.trim_start_matches(|character: char| {
            character.is_whitespace() || matches!(character, '=' | ':' | '[' | '(' | ']' | ')')
        });
        let digits: String = trimmed
            .chars()
            .take_while(|character| character.is_ascii_digit())
            .collect();
        digits.parse::<u64>().is_ok_and(|value| value > 0)
    })
}

fn parse_number_before(lower: &str, marker: &str) -> bool {
    lower.match_indices(marker).any(|(index, _)| {
        let head = &lower[..index];
        let digits: String = head
            .chars()
            .rev()
            .take_while(|character| character.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        digits.parse::<u64>().is_ok_and(|value| value > 0)
    })
}

/// Returns whether a failure detail reports at least one self-intersection.
pub fn detail_si_positive(detail: &str) -> bool {
    let lower = detail.to_ascii_lowercase();
    [
        "self-intersection count",
        "self_intersection_count",
        "self-intersections",
        "self_intersection",
        "self-intersection",
    ]
    .into_iter()
    .any(|marker| parse_number_after(&lower, marker))
        || ["self-intersecting triangle pairs", "self-intersecting"]
            .into_iter()
            .any(|marker| parse_number_before(&lower, marker))
}

fn median_ms(cases: &[&ScorecardCase]) -> Option<f64> {
    let mut values: Vec<f64> = cases
        .iter()
        .filter_map(|case| case.duration_ms)
        .filter(|value| value.is_finite())
        .collect();
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        Some((values[middle - 1] + values[middle]) * 0.5)
    } else {
        Some(values[middle])
    }
}

fn peak_rss(cases: &[&ScorecardCase]) -> Option<f64> {
    cases
        .iter()
        .filter_map(|case| case.peak_rss_mb)
        .filter(|value| value.is_finite())
        .reduce(f64::max)
}

/// Computes exactly four scorecard rows from head (and optional baseline) cases.
pub fn scorecard_rows(head: &[ScorecardCase], base: Option<&[ScorecardCase]>) -> Vec<ScorecardRow> {
    let base_by_id: std::collections::BTreeMap<&str, &ScorecardCase> = base
        .map(|cases| cases.iter().map(|case| (case.id.as_str(), case)).collect())
        .unwrap_or_default();
    Paper::ALL
        .into_iter()
        .map(|paper| {
            let tagged: Vec<&ScorecardCase> = head
                .iter()
                .filter(|case| paper_tags(&case.id).contains(&paper))
                .collect();
            let total = tagged.len();
            let pass = tagged.iter().filter(|case| case.outcome == "pass").count();
            let failed: Vec<&&ScorecardCase> = tagged
                .iter()
                .filter(|case| case.outcome == "fail")
                .collect();
            let silent_wrong = failed
                .iter()
                .filter(|case| is_silent_wrong(&case.detail))
                .count();
            let fail_closed = failed
                .iter()
                .filter(|case| {
                    let code = bench_triage_code(&case.detail);
                    !SILENT_WRONG_CODES.contains(&code) && code != "ORACLE_PANIC"
                })
                .count();
            let si_positive = tagged
                .iter()
                .filter(|case| detail_si_positive(&case.detail))
                .count();
            let delta = match base {
                None => "N/A".to_owned(),
                Some(_) => {
                    let shared_head: Vec<&ScorecardCase> = tagged
                        .iter()
                        .copied()
                        .filter(|case| base_by_id.contains_key(case.id.as_str()))
                        .collect();
                    if shared_head.is_empty() {
                        let new_count = tagged
                            .iter()
                            .filter(|case| !base_by_id.contains_key(case.id.as_str()))
                            .count();
                        if new_count > 0 {
                            format!("N/A (+{new_count} new)")
                        } else {
                            "N/A".to_owned()
                        }
                    } else {
                        let base_shared_pass = shared_head
                            .iter()
                            .filter(|case| {
                                base_by_id
                                    .get(case.id.as_str())
                                    .is_some_and(|entry| entry.outcome == "pass")
                            })
                            .count();
                        let head_shared_pass = shared_head
                            .iter()
                            .filter(|case| case.outcome == "pass")
                            .count();
                        let delta = head_shared_pass as i64 - base_shared_pass as i64;
                        let new_head = tagged
                            .iter()
                            .filter(|case| !base_by_id.contains_key(case.id.as_str()))
                            .count();
                        if new_head > 0 {
                            format!("{delta:+} (+{new_head} new)")
                        } else {
                            format!("{delta:+}")
                        }
                    }
                }
            };
            ScorecardRow {
                paper,
                pass,
                total,
                silent_wrong,
                fail_closed,
                si_positive,
                median_ms: median_ms(&tagged),
                peak_rss_mb: peak_rss(&tagged),
                delta,
            }
        })
        .collect()
}

/// Renders the four-row `## Paper Readiness Scorecard` Markdown table.
pub fn render_scorecard(rows: &[ScorecardRow]) -> String {
    let mut output = String::from(
        "## Paper Readiness Scorecard\n\n| Paper | Cases (Pass/Total) | Silent-Wrong | Fail-Closed | SI>0 | Median ms | Peak RSS | Delta vs Base |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for row in rows {
        let median = row
            .median_ms
            .map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1}"));
        let rss = row
            .peak_rss_mb
            .map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1} MiB"));
        output.push_str(&format!(
            "| {} | {}/{} | {} | {} | {} | {} | {} | {} |\n",
            row.paper.label(),
            row.pass,
            row.total,
            row.silent_wrong,
            row.fail_closed,
            row.si_positive,
            median,
            rss,
            row.delta
        ));
    }
    output
}

/// One Stage 2 readiness axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage2Axis {
    /// 2A.1 analytic primitives.
    AnalyticPrimitives,
    /// 2A.2 unified offset/shell/thicken engine.
    UnifiedOffsetShellThicken,
    /// 2B general fillet/chamfer.
    GeneralFilletChamfer,
    /// 2C/2D direct edit and sweep/loft.
    DirectEditSweepLoft,
}

impl Stage2Axis {
    /// All four Stage 2 axes in display order.
    pub const ALL: [Self; 4] = [
        Self::AnalyticPrimitives,
        Self::UnifiedOffsetShellThicken,
        Self::GeneralFilletChamfer,
        Self::DirectEditSweepLoft,
    ];
    /// Human-readable row label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::AnalyticPrimitives => "2A.1 Analytic Primitives",
            Self::UnifiedOffsetShellThicken => "2A.2 Unified Offset/Shell/Thicken",
            Self::GeneralFilletChamfer => "2B General Fillet/Chamfer",
            Self::DirectEditSweepLoft => "2C/2D Direct Edit & Sweep/Loft",
        }
    }
}

fn add_stage2_tag(tags: &mut Vec<Stage2Axis>, axis: Stage2Axis) {
    if !tags.contains(&axis) {
        tags.push(axis);
    }
}

/// Tags a case identifier for the Stage 2 readiness axes.
pub fn stage2_tags(case_id: &str) -> Vec<Stage2Axis> {
    let mut tags = Vec::new();
    let name = case_id.rsplit('/').next().unwrap_or(case_id);
    if case_id.starts_with("stage2/") {
        if name.starts_with("offset_") || name.starts_with("shell_") || name.starts_with("thicken_")
        {
            add_stage2_tag(&mut tags, Stage2Axis::UnifiedOffsetShellThicken);
        }
        if name.starts_with("fillet_") || name.starts_with("chamfer_") {
            add_stage2_tag(&mut tags, Stage2Axis::GeneralFilletChamfer);
        }
        if name.starts_with("analytic_")
            || name.starts_with("primitive_")
            || name.starts_with("primitives_")
            || name.starts_with("periodic_")
        {
            add_stage2_tag(&mut tags, Stage2Axis::AnalyticPrimitives);
        }
        if name.starts_with("direct_")
            || name.starts_with("sweep_")
            || name.starts_with("loft_")
            || name.starts_with("fill_")
            || name.starts_with("draft_")
            || name.contains("sweep")
            || name.contains("loft")
            || name.contains("thicken")
            || name.contains("parallel_bit_exact")
        {
            add_stage2_tag(&mut tags, Stage2Axis::DirectEditSweepLoft);
        }
        if name.contains("parallel_bit_exact") {
            add_stage2_tag(&mut tags, Stage2Axis::GeneralFilletChamfer);
        }
    }
    if case_id.starts_with("matrix/shell_") || case_id.starts_with("h/shell") {
        add_stage2_tag(&mut tags, Stage2Axis::UnifiedOffsetShellThicken);
    }
    if case_id.starts_with("matrix/fillet_") || case_id.starts_with("h/fillet") {
        add_stage2_tag(&mut tags, Stage2Axis::GeneralFilletChamfer);
    }
    if case_id.starts_with("paper/paper1")
        || case_id == "matrix/shell_curved_analytic_sweep"
        || case_id.starts_with("stage2/analytic_")
        || case_id.starts_with("stage2/primitive_")
        || case_id.starts_with("stage2/primitives_")
        || case_id.starts_with("stage2/periodic_")
    {
        add_stage2_tag(&mut tags, Stage2Axis::AnalyticPrimitives);
    }
    if name.contains("sweep") || name.contains("loft") || name.contains("thicken") {
        add_stage2_tag(&mut tags, Stage2Axis::DirectEditSweepLoft);
    }
    tags
}

/// One rendered Stage 2 scorecard row.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage2ScorecardRow {
    /// Stage 2 axis.
    pub axis: Stage2Axis,
    /// Tagged cases with a passing outcome.
    pub pass: usize,
    /// All tagged cases.
    pub total: usize,
    /// Failed cases carrying a silent-wrong signature.
    pub silent_wrong: usize,
    /// Failed cases explicitly refused without a silent-wrong signature.
    pub fail_closed: usize,
    /// Cases whose detail reports a positive self-intersection count.
    pub si_positive: usize,
    /// Median duration over tagged cases, in milliseconds.
    pub median_ms: Option<f64>,
    /// Largest peak RSS over tagged cases, in MiB.
    pub peak_rss_mb: Option<f64>,
    /// Pass delta against the shared baseline cases, or `N/A`.
    pub delta: String,
}

/// Computes the four Stage 2 readiness rows from head and optional baseline cases.
pub fn stage2_scorecard_rows(
    head: &[ScorecardCase],
    base: Option<&[ScorecardCase]>,
) -> Vec<Stage2ScorecardRow> {
    let base_by_id: std::collections::BTreeMap<&str, &ScorecardCase> = base
        .map(|cases| cases.iter().map(|case| (case.id.as_str(), case)).collect())
        .unwrap_or_default();
    Stage2Axis::ALL
        .into_iter()
        .map(|axis| {
            let tagged: Vec<&ScorecardCase> = head
                .iter()
                .filter(|case| stage2_tags(&case.id).contains(&axis))
                .collect();
            let total = tagged.len();
            let pass = tagged.iter().filter(|case| case.outcome == "pass").count();
            let failed: Vec<&&ScorecardCase> = tagged
                .iter()
                .filter(|case| case.outcome == "fail")
                .collect();
            let silent_wrong = failed
                .iter()
                .filter(|case| is_silent_wrong(&case.detail))
                .count();
            let fail_closed = failed
                .iter()
                .filter(|case| {
                    let code = bench_triage_code(&case.detail);
                    !SILENT_WRONG_CODES.contains(&code) && code != "ORACLE_PANIC"
                })
                .count();
            let si_positive = tagged
                .iter()
                .filter(|case| detail_si_positive(&case.detail))
                .count();
            let delta = match base {
                None => "N/A".to_owned(),
                Some(_) => {
                    let shared: Vec<&ScorecardCase> = tagged
                        .iter()
                        .copied()
                        .filter(|case| base_by_id.contains_key(case.id.as_str()))
                        .collect();
                    if shared.is_empty() {
                        let new_count = tagged
                            .iter()
                            .filter(|case| !base_by_id.contains_key(case.id.as_str()))
                            .count();
                        if new_count > 0 {
                            format!("N/A (+{new_count} new)")
                        } else {
                            "N/A".to_owned()
                        }
                    } else {
                        let base_pass = shared
                            .iter()
                            .filter(|case| {
                                base_by_id
                                    .get(case.id.as_str())
                                    .is_some_and(|entry| entry.outcome == "pass")
                            })
                            .count();
                        let head_pass = shared.iter().filter(|case| case.outcome == "pass").count();
                        let delta = head_pass as i64 - base_pass as i64;
                        let new_head = tagged
                            .iter()
                            .filter(|case| !base_by_id.contains_key(case.id.as_str()))
                            .count();
                        if new_head > 0 {
                            format!("{delta:+} (+{new_head} new)")
                        } else {
                            format!("{delta:+}")
                        }
                    }
                }
            };
            Stage2ScorecardRow {
                axis,
                pass,
                total,
                silent_wrong,
                fail_closed,
                si_positive,
                median_ms: median_ms(&tagged),
                peak_rss_mb: peak_rss(&tagged),
                delta,
            }
        })
        .collect()
}

/// Renders the four-row `## Stage 2 Readiness Scorecard` Markdown table.
pub fn render_stage2_scorecard(rows: &[Stage2ScorecardRow]) -> String {
    let mut output = String::from(
        "## Stage 2 Readiness Scorecard\n\n| Axis | Cases (Pass/Total) | Silent-Wrong | Fail-Closed | SI>0 | Median ms | Peak RSS | Delta vs Base |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for row in rows {
        let median = row
            .median_ms
            .map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1}"));
        let rss = row
            .peak_rss_mb
            .map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1} MiB"));
        output.push_str(&format!(
            "| {} | {}/{} | {} | {} | {} | {} | {} | {} |\n",
            row.axis.label(),
            row.pass,
            row.total,
            row.silent_wrong,
            row.fail_closed,
            row.si_positive,
            median,
            rss,
            row.delta
        ));
    }
    output
}

/// One generalization torture matrix in the Stage 2 v2 anti-overfitting suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GeneralizationAxis {
    /// Periodic seam crossing on sphere, torus, cone and revolved ring.
    PeriodicSeamTorture,
    /// Sub-tolerance cuts, shallow booleans and edge probes.
    SubToleranceAndEdgeProbes,
    /// Chained multi-operator acid pipelines.
    OperatorChainingAcid,
    /// Curved block/cylinder `y-bore` classification and analytic volume.
    YBoreClassificationAudit,
    /// 3D rigid rotation and multiscale invariance.
    Metamorphic3dAndMultiscale,
    /// SplitMix64 public vs holdout parameter sweeps.
    HoldoutParameterSweeps,
    /// Analytic STEP entity fidelity and facet budgets.
    StepFidelityAndFacetGuard,
    /// Deterministic fail-closed behavior under a tight `ComputeBudget`.
    ComputeBudgetDeterminism,
    /// Bilevel SSI overlap monotonicity across tolerance levels.
    OverlapMonotonicityOracle,
    /// Offset and shell topological events (vanished face, merge, pinch, collapse).
    OffsetTopologicalEvents,
    /// Draft, offset, and shell topological event contracts.
    TopologicalEventsContract,
    /// Twelve-step chained operator drift with set-algebra identities.
    LongChainDrift,
}

impl GeneralizationAxis {
    /// All generalization matrices in display order.
    pub const ALL: [Self; 12] = [
        Self::PeriodicSeamTorture,
        Self::SubToleranceAndEdgeProbes,
        Self::OperatorChainingAcid,
        Self::YBoreClassificationAudit,
        Self::Metamorphic3dAndMultiscale,
        Self::HoldoutParameterSweeps,
        Self::StepFidelityAndFacetGuard,
        Self::ComputeBudgetDeterminism,
        Self::OverlapMonotonicityOracle,
        Self::OffsetTopologicalEvents,
        Self::TopologicalEventsContract,
        Self::LongChainDrift,
    ];

    /// Human-readable row label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::PeriodicSeamTorture => "Periodic Seam Torture",
            Self::SubToleranceAndEdgeProbes => "Sub-Tolerance & Edge Probes",
            Self::OperatorChainingAcid => "Operator Chaining Acid",
            Self::YBoreClassificationAudit => "Y-Bore Classification Audit",
            Self::Metamorphic3dAndMultiscale => "Metamorphic 3D & Multiscale",
            Self::HoldoutParameterSweeps => "Holdout Parameter Sweeps",
            Self::StepFidelityAndFacetGuard => "STEP Fidelity & Facet Guard",
            Self::ComputeBudgetDeterminism => "ComputeBudget Determinism",
            Self::OverlapMonotonicityOracle => "Overlap Monotonicity Oracle",
            Self::OffsetTopologicalEvents => "Offset Topological Events",
            Self::TopologicalEventsContract => "Topological Events Contract",
            Self::LongChainDrift => "Long Chain Drift",
        }
    }
}

/// Tags a `gen/*` case identifier for the generalization scorecard.
pub fn generalization_tags(case_id: &str) -> Vec<GeneralizationAxis> {
    let name = case_id.rsplit('/').next().unwrap_or(case_id);
    if !case_id.starts_with("gen/") {
        return Vec::new();
    }
    let axis = if name.contains("periodic_seam") {
        Some(GeneralizationAxis::PeriodicSeamTorture)
    } else if name.contains("sub_tolerance") {
        Some(GeneralizationAxis::SubToleranceAndEdgeProbes)
    } else if name.contains("operator_chaining") {
        Some(GeneralizationAxis::OperatorChainingAcid)
    } else if name.contains("y_bore_classification_audit") {
        Some(GeneralizationAxis::YBoreClassificationAudit)
    } else if name.contains("metamorphic") {
        Some(GeneralizationAxis::Metamorphic3dAndMultiscale)
    } else if name.contains("holdout") {
        Some(GeneralizationAxis::HoldoutParameterSweeps)
    } else if name.contains("step_fidelity") {
        Some(GeneralizationAxis::StepFidelityAndFacetGuard)
    } else if name.contains("budget_determinism") {
        Some(GeneralizationAxis::ComputeBudgetDeterminism)
    } else if name.contains("overlap_monotonicity") {
        Some(GeneralizationAxis::OverlapMonotonicityOracle)
    } else if name.contains("offset_topological_events") {
        Some(GeneralizationAxis::OffsetTopologicalEvents)
    } else if name.contains("topological_events_contract") {
        Some(GeneralizationAxis::TopologicalEventsContract)
    } else if name.contains("long_chain_drift") {
        Some(GeneralizationAxis::LongChainDrift)
    } else if name.contains("stress") && name.contains("subtol") {
        Some(GeneralizationAxis::SubToleranceAndEdgeProbes)
    } else if name.contains("stress") {
        Some(GeneralizationAxis::OperatorChainingAcid)
    } else {
        None
    };
    axis.into_iter().collect()
}

fn parse_ratio_after(text: &str, marker: &str) -> Option<(u32, u32)> {
    let start = text.find(marker)? + marker.len();
    let tail = &text[start..];
    let tail = tail.trim_start_matches([' ', ':', '=']);
    let slash = tail.find('/')?;
    let pass = tail[..slash].trim().parse::<u32>().ok()?;
    let rest = &tail[slash + 1..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let total = digits.parse::<u32>().ok()?;
    (total > 0 && pass <= total).then_some((pass, total))
}

fn scorecard_generalization_split(case: &ScorecardCase) -> GeneralizationSplit {
    if let Some(split) = &case.generalization {
        return split.clone();
    }
    let public = parse_ratio_after(&case.detail, "PUBLIC_PASS=");
    let holdout = parse_ratio_after(&case.detail, "HOLDOUT_PASS=");
    if let (Some((public_pass, public_total)), Some((holdout_pass, holdout_total))) =
        (public, holdout)
    {
        return GeneralizationSplit {
            public_pass,
            public_total,
            holdout_pass,
            holdout_total,
            ok: public_pass + holdout_pass,
            fail_closed: 0,
            bug: 0,
            details: Vec::new(),
        };
    }
    let pass = u32::from(case.outcome == "pass");
    GeneralizationSplit {
        public_pass: pass,
        public_total: 1,
        holdout_pass: pass,
        holdout_total: 1,
        ok: pass,
        fail_closed: 0,
        bug: u32::from(case.outcome == "fail"),
        details: Vec::new(),
    }
}

/// One rendered Generalization scorecard row.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralizationScorecardRow {
    /// Generalization matrix axis.
    pub axis: GeneralizationAxis,
    /// Tagged cases with a passing outcome.
    pub pass: usize,
    /// All tagged cases.
    pub total: usize,
    /// Public-seed passing probes.
    pub public_pass: u32,
    /// Public-seed attempted probes.
    pub public_total: u32,
    /// Holdout-seed passing probes.
    pub holdout_pass: u32,
    /// Holdout-seed attempted probes.
    pub holdout_total: u32,
    /// Matrix-level verified `Ok` count.
    pub ok: u32,
    /// Matrix-level clean fail-closed `Err` count.
    pub fail_closed: u32,
    /// Matrix-level bug count.
    pub bug: u32,
    /// True when `public_pass_rate - holdout_pass_rate > 20%`.
    pub gap_warning: bool,
    /// Failed cases carrying a silent-wrong signature.
    pub silent_wrong: usize,
    /// Failed cases carrying `NON_GENERAL_HARDCODE`.
    pub non_general_hardcode: usize,
    /// Failed cases carrying `STEP_ENTITY_LOSS`.
    pub step_entity_loss: usize,
    /// Cases with `RAM_BLOAT` or RSS above the threshold.
    pub ram_bloat: usize,
    /// Failed cases carrying `OVER_FACETED`.
    pub over_faceted: usize,
    /// Cases whose detail reports a positive self-intersection count.
    pub si_positive: usize,
    /// Median duration over tagged cases, in milliseconds.
    pub median_ms: Option<f64>,
    /// Largest peak RSS over tagged cases, in MiB.
    pub peak_rss_mb: Option<f64>,
    /// Number of tagged cases with a minimized reproducer.
    pub minimized_repros: usize,
}

/// Returns whether one scorecard case triggers a `RAM_BLOAT` warning.
pub fn is_ram_bloat_case(peak_rss_mb: Option<f64>, detail: &str) -> bool {
    peak_rss_mb.is_some_and(|value| value.is_finite() && value >= RAM_BLOAT_THRESHOLD_MB)
        || detail.to_ascii_uppercase().contains("RAM_BLOAT")
}

fn case_is_ram_bloat(case: &ScorecardCase) -> bool {
    is_ram_bloat_case(case.peak_rss_mb, &case.detail)
        || case.generalization.as_ref().is_some_and(|split| {
            split
                .details
                .iter()
                .any(|detail| is_ram_bloat_case(detail.peak_rss_mb, &detail.detail))
        })
}

/// Computes the Generalization scorecard rows from head cases.
pub fn generalization_scorecard_rows(
    head: &[ScorecardCase],
    base: Option<&[ScorecardCase]>,
) -> Vec<GeneralizationScorecardRow> {
    let _ = base;
    GeneralizationAxis::ALL
        .into_iter()
        .map(|axis| {
            let tagged: Vec<&ScorecardCase> = head
                .iter()
                .filter(|case| generalization_tags(&case.id).contains(&axis))
                .collect();
            let total = tagged.len();
            let pass = tagged.iter().filter(|case| case.outcome == "pass").count();
            let failed: Vec<&&ScorecardCase> = tagged
                .iter()
                .filter(|case| case.outcome == "fail")
                .collect();
            let code_count = |code: &str| {
                failed
                    .iter()
                    .filter(|case| bench_triage_code(&case.detail) == code)
                    .count()
            };
            let mut public_pass = 0u32;
            let mut public_total = 0u32;
            let mut holdout_pass = 0u32;
            let mut holdout_total = 0u32;
            let mut ok = 0u32;
            let mut fail_closed = 0u32;
            let mut bug = 0u32;
            for case in &tagged {
                let split = scorecard_generalization_split(case);
                public_pass += split.public_pass;
                public_total += split.public_total;
                holdout_pass += split.holdout_pass;
                holdout_total += split.holdout_total;
                ok += split.ok;
                fail_closed += split.fail_closed;
                bug += split.bug;
            }
            if ok == 0 && fail_closed == 0 && bug == 0 {
                ok = pass as u32;
                bug = failed.len() as u32;
            }
            let public_rate = if public_total > 0 {
                f64::from(public_pass) / f64::from(public_total)
            } else {
                0.0
            };
            let holdout_rate = if holdout_total > 0 {
                f64::from(holdout_pass) / f64::from(holdout_total)
            } else {
                0.0
            };
            let detail_peak_rss = tagged
                .iter()
                .filter_map(|case| case.generalization.as_ref())
                .flat_map(|split| split.details.iter())
                .filter_map(|detail| detail.peak_rss_mb)
                .filter(|value| value.is_finite())
                .reduce(f64::max);
            let peak_rss_mb = match (peak_rss(&tagged), detail_peak_rss) {
                (Some(case_peak), Some(detail_peak)) => Some(case_peak.max(detail_peak)),
                (Some(case_peak), None) => Some(case_peak),
                (None, Some(detail_peak)) => Some(detail_peak),
                (None, None) => None,
            };
            GeneralizationScorecardRow {
                axis,
                pass,
                total,
                public_pass,
                public_total,
                holdout_pass,
                holdout_total,
                ok,
                fail_closed,
                bug,
                gap_warning: public_total > 0
                    && holdout_total > 0
                    && public_rate - holdout_rate > 0.20,
                silent_wrong: failed
                    .iter()
                    .filter(|case| {
                        matches!(
                            bench_triage_code(&case.detail),
                            "SILENT_WRONG_BOUNDARY"
                                | "STEP_INVERTED"
                                | "INVERTED_SHELL"
                                | "DOUBLE_COVER_OVERLAP"
                                | "WINDING_JUMP_BROKEN"
                                | "PCURVE_SELF_INTERSECTING"
                                | "PERIODIC_WINDING_MISMATCH"
                                | "TRIM_MESH_DISAGREEMENT"
                                | "NON_DETERMINISTIC_BUDGET"
                        )
                    })
                    .count(),
                non_general_hardcode: code_count("NON_GENERAL_HARDCODE"),
                step_entity_loss: code_count("STEP_ENTITY_LOSS"),
                ram_bloat: tagged.iter().filter(|case| case_is_ram_bloat(case)).count(),
                over_faceted: code_count("OVER_FACETED"),
                si_positive: tagged
                    .iter()
                    .filter(|case| detail_si_positive(&case.detail))
                    .count(),
                median_ms: median_ms(&tagged),
                peak_rss_mb,
                minimized_repros: tagged
                    .iter()
                    .filter(|case| case.has_minimized_repro)
                    .count(),
            }
        })
        .collect()
}

/// Renders the `## Generalization Scorecard` Markdown table.
pub fn render_generalization_scorecard(rows: &[GeneralizationScorecardRow]) -> String {
    let mut output = String::from(
        "## Generalization Scorecard\n\n| Matrix | Cases (Pass/Total) | Ok | Fail-Closed | Bug | Public Pass | Holdout Pass | Gap >20% | Silent-Wrong | Non-General | Step-Loss | Ram-Bloat | Over-Faceted | SI>0 | Median ms | Peak RSS | Repro |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for row in rows {
        let median = row
            .median_ms
            .map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1}"));
        let rss = row
            .peak_rss_mb
            .map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1} MiB"));
        let gap = if row.gap_warning { "WARN" } else { "ok" };
        output.push_str(&format!(
            "| {} | {}/{} | {} | {} | {} | {}/{} | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            row.axis.label(),
            row.pass,
            row.total,
            row.ok,
            row.fail_closed,
            row.bug,
            row.public_pass,
            row.public_total,
            row.holdout_pass,
            row.holdout_total,
            gap,
            row.silent_wrong,
            row.non_general_hardcode,
            row.step_entity_loss,
            row.ram_bloat,
            row.over_faceted,
            row.si_positive,
            median,
            rss,
            row.minimized_repros
        ));
    }
    output
}

/// Renders the named per-family / per-operator / per-chain breakdown table.
pub fn render_generalization_details(cases: &[ScorecardCase]) -> Option<String> {
    let mut rows: Vec<(&str, &crate::GeneralizationCounter)> = Vec::new();
    for case in cases {
        if let Some(split) = &case.generalization {
            for detail in &split.details {
                rows.push((case.id.as_str(), detail));
            }
        }
    }
    if rows.is_empty() {
        return None;
    }
    rows.sort_by(|left, right| {
        left.0
            .cmp(right.0)
            .then_with(|| left.1.name.cmp(&right.1.name))
    });
    let mut output = String::from(
        "## Generalization Details\n\n| Case | Probe / Operator / Chain | Ok | Fail-Closed | Bug | Peak RSS | Detail |\n| --- | --- | ---: | ---: | ---: | ---: | --- |\n",
    );
    for (case_id, detail) in rows {
        let rss = detail
            .peak_rss_mb
            .map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1} MiB"));
        let clean = detail.detail.replace('|', "\\|");
        output.push_str(&format!(
            "| `{case_id}` | {} | {} | {} | {} | {} | {} |\n",
            detail.name, detail.ok, detail.fail_closed, detail.bug, rss, clean
        ));
    }
    Some(output)
}

/// Renders a `## RAM_BLOAT Warnings` section for scorecards when needed.
pub fn render_ram_bloat_warnings(cases: &[ScorecardCase]) -> Option<String> {
    struct WarningRow<'a> {
        case_id: &'a str,
        probe: &'a str,
        rss_mb: Option<f64>,
        detail: &'a str,
    }
    let mut rows = Vec::new();
    for case in cases {
        if is_ram_bloat_case(case.peak_rss_mb, &case.detail) {
            rows.push(WarningRow {
                case_id: case.id.as_str(),
                probe: "case",
                rss_mb: case.peak_rss_mb,
                detail: case.detail.as_str(),
            });
        }
        if let Some(split) = &case.generalization {
            for detail in &split.details {
                if is_ram_bloat_case(detail.peak_rss_mb, &detail.detail) {
                    rows.push(WarningRow {
                        case_id: case.id.as_str(),
                        probe: detail.name.as_str(),
                        rss_mb: detail.peak_rss_mb,
                        detail: detail.detail.as_str(),
                    });
                }
            }
        }
    }
    if rows.is_empty() {
        return None;
    }
    rows.sort_by(|left, right| {
        left.case_id
            .cmp(right.case_id)
            .then_with(|| left.probe.cmp(right.probe))
    });
    let mut output = format!(
        "## RAM_BLOAT Warnings\n\nSingle-case peak RSS threshold: {RAM_BLOAT_THRESHOLD_MB:.0} MiB.\n\n| Case | Probe | Peak RSS | Detail |\n| --- | --- | ---: | --- |\n"
    );
    for row in rows {
        let rss = row
            .rss_mb
            .map_or_else(|| "N/A".to_owned(), |value| format!("{value:.1} MiB"));
        output.push_str(&format!(
            "| `{}` | {} | {} | {} |\n",
            row.case_id,
            row.probe,
            rss,
            row.detail.replace('|', "\\|")
        ));
    }
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_mapping_covers_paper_and_related_cases() {
        assert_eq!(
            paper_tags("paper/paper1_inclusion_exclusion"),
            vec![Paper::Paper1]
        );
        assert_eq!(paper_tags("ssi/c1_plane_sphere"), vec![Paper::Paper2]);
        assert!(paper_tags("i/brep410_steinmetz_union").contains(&Paper::Paper1));
        assert!(paper_tags("matrix/thin_wall_mesh_torture").contains(&Paper::Paper4));
        assert!(paper_tags("b/ssi_corpus_external").contains(&Paper::Paper2));
        assert!(paper_tags("unknown/case").is_empty());
    }

    #[test]
    fn scorecard_marks_silent_wrong_and_fail_closed() {
        let head = vec![
            ScorecardCase::new("paper/paper1_a", "pass", "", Some(10.0), Some(32.0)),
            ScorecardCase::new(
                "paper/paper1_b",
                "fail",
                "[SILENT_WRONG_BOUNDARY] bad boundary",
                Some(30.0),
                Some(64.0),
            ),
            ScorecardCase::new(
                "paper/paper1_c",
                "fail",
                "invalid output shell for or: no boundary shells",
                Some(20.0),
                Some(48.0),
            ),
            ScorecardCase::new(
                "paper/paper1_d",
                "fail",
                "self-intersection count 2 at chord 0.01",
                Some(40.0),
                Some(16.0),
            ),
        ];
        let rows = scorecard_rows(&head, None);
        assert_eq!(rows.len(), 4);
        let paper1 = &rows[0];
        assert_eq!(paper1.pass, 1);
        assert_eq!(paper1.total, 4);
        assert_eq!(paper1.silent_wrong, 1);
        assert_eq!(paper1.fail_closed, 2);
        assert_eq!(paper1.si_positive, 1);
        assert_eq!(paper1.median_ms, Some(25.0));
        assert_eq!(paper1.peak_rss_mb, Some(64.0));
        assert_eq!(paper1.delta, "N/A");
        let markdown = render_scorecard(&rows);
        assert!(markdown.starts_with("## Paper Readiness Scorecard\n\n"));
        assert_eq!(
            markdown
                .lines()
                .filter(|line| { line.starts_with("| Paper ") && !line.starts_with("| Paper |") })
                .count(),
            4
        );
    }

    #[test]
    fn scorecard_delta_reports_shared_cases_and_new_ones() {
        let base = vec![ScorecardCase::new(
            "i/brep410_steinmetz_union",
            "fail",
            "invalid output shell",
            Some(10.0),
            None,
        )];
        let head = vec![
            ScorecardCase::new("i/brep410_steinmetz_union", "pass", "", Some(10.0), None),
            ScorecardCase::new("paper/paper1_a", "pass", "", Some(10.0), None),
        ];
        let rows = scorecard_rows(&head, Some(&base));
        assert_eq!(rows[0].delta, "+1 (+1 new)");
        let legacy_base: Vec<ScorecardCase> = Vec::new();
        let rows = scorecard_rows(&head, Some(&legacy_base));
        assert_eq!(rows[0].delta, "N/A (+2 new)");
    }

    #[test]
    fn stage2_tags_cover_four_axes_and_legacy_cases() {
        assert_eq!(
            stage2_tags("stage2/offset_adjacent_open_faces"),
            vec![Stage2Axis::UnifiedOffsetShellThicken]
        );
        assert_eq!(
            stage2_tags("stage2/fillet_chamfer_valence_contract"),
            vec![Stage2Axis::GeneralFilletChamfer]
        );
        assert!(
            stage2_tags("matrix/shell_curved_analytic_sweep")
                .contains(&Stage2Axis::AnalyticPrimitives)
        );
        assert!(
            stage2_tags("matrix/shell_curved_analytic_sweep")
                .contains(&Stage2Axis::UnifiedOffsetShellThicken)
        );
        assert!(
            stage2_tags("matrix/shell_curved_analytic_sweep")
                .contains(&Stage2Axis::DirectEditSweepLoft)
        );
        assert!(
            stage2_tags("h/fillet_box_all_12_edges").contains(&Stage2Axis::GeneralFilletChamfer)
        );
        assert!(
            stage2_tags("h/shelling_box_hollow").contains(&Stage2Axis::UnifiedOffsetShellThicken)
        );
        assert_eq!(
            stage2_tags("stage2/primitives_1face_and_revolve_contract"),
            vec![Stage2Axis::AnalyticPrimitives]
        );
        assert_eq!(
            stage2_tags("stage2/periodic_boolean_ring_and_torus"),
            vec![Stage2Axis::AnalyticPrimitives]
        );
        assert_eq!(
            stage2_tags("stage2/thicken_curved_sheet_and_outward_offset"),
            vec![
                Stage2Axis::UnifiedOffsetShellThicken,
                Stage2Axis::DirectEditSweepLoft,
            ]
        );
        assert!(stage2_tags("unknown/case").is_empty());
    }

    #[test]
    fn stage2_scorecard_renders_four_rows_and_legacy_delta() {
        let head = vec![
            ScorecardCase::new(
                "stage2/fillet_chamfer_valence_contract",
                "pass",
                "",
                Some(10.0),
                Some(32.0),
            ),
            ScorecardCase::new(
                "stage2/offset_adjacent_open_faces",
                "fail",
                "stage2 offset: fail-closed: adjacent open faces",
                Some(2.0),
                Some(16.0),
            ),
            ScorecardCase::new(
                "stage2/offset_curved_shells_and_rims",
                "fail",
                "[SILENT_WRONG_BOUNDARY] bad shell boundary",
                Some(4.0),
                Some(24.0),
            ),
        ];
        let rows = stage2_scorecard_rows(&head, None);
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].axis, Stage2Axis::AnalyticPrimitives);
        assert_eq!(rows[1].total, 2);
        assert_eq!(rows[1].pass, 0);
        assert_eq!(rows[1].silent_wrong, 1);
        assert_eq!(rows[1].fail_closed, 1);
        assert_eq!(rows[2].pass, 1);
        assert_eq!(rows[2].total, 1);
        let markdown = render_stage2_scorecard(&rows);
        assert!(markdown.starts_with("## Stage 2 Readiness Scorecard\n\n"));
        assert_eq!(
            markdown
                .lines()
                .filter(|line| line.starts_with("| 2"))
                .count(),
            4
        );
        let legacy = stage2_scorecard_rows(&head, Some(&Vec::new()));
        assert_eq!(legacy[1].delta, "N/A (+2 new)");
    }

    #[test]
    fn priority_bug_queue_orders_real_bugs_and_excludes_fail_closed() {
        let mut silent = ScorecardCase::new(
            "stage2/chamfer_cone_sphere_rim_distance_angle",
            "fail",
            "[SILENT_WRONG_BOUNDARY] stage2 chamfer: WatertightnessReport { open_boundary_edges: 0, non_manifold_edges: 24, t_junction_cracks: 0 }",
            Some(125.0),
            Some(80.0),
        );
        silent.minimized_repro = Some(truck_craft_verify::MinimizedRepro {
            parameter: "stage2/chamfer_cone_sphere_rim: distance=2".to_owned(),
            seed: 0x2bc05e,
            signature: "SILENT_WRONG_BOUNDARY".to_owned(),
            steps: 1,
        });
        let head = vec![
            ScorecardCase::new(
                "gen/holdout_parameter_sweeps",
                "fail",
                "[NON_GENERAL_HARDCODE] public - holdout gap",
                Some(30.0),
                Some(40.0),
            ),
            ScorecardCase::new(
                "gen/stress/multi_hole_24_then_boolean",
                "fail",
                "[TIMEOUT_BLOWUP] case exceeded 30.0s timeout: killed after 30.0s (>30.0s budget)",
                Some(30_050.0),
                Some(20.0),
            ),
            ScorecardCase::new(
                "gen/ram_case",
                "pass",
                "Ok but heavy",
                Some(50.0),
                Some(210.0),
            ),
            silent,
            ScorecardCase::new(
                "stage2/offset_adjacent_open_faces",
                "fail",
                "stage2 offset: fail-closed: adjacent open faces",
                Some(2.0),
                Some(16.0),
            ),
        ];
        let queue = priority_bug_queue(&head);
        let triages: Vec<_> = queue.iter().map(|entry| entry.triage.as_str()).collect();
        assert_eq!(
            triages,
            vec![
                "SILENT_WRONG_BOUNDARY",
                "TIMEOUT_BLOWUP",
                "RAM_BLOAT",
                "NON_GENERAL_HARDCODE"
            ]
        );
        assert_eq!(queue[0].exact_metric, "non_manifold=24");
        assert!(
            queue[0]
                .minimized_repro_seed_or_cmd
                .contains("seed=0x2bc05e")
        );
        assert!(queue[1].exact_metric.contains("ms"), "{:?}", queue[1]);
        assert!(queue[2].exact_metric.contains("MiB"), "{:?}", queue[2]);
        assert!(
            queue[3]
                .minimized_repro_seed_or_cmd
                .contains("--case-worker")
        );
        let rendered = render_priority_bug_queue(&queue);
        assert!(rendered.starts_with("## Priority Bug Queue for Builder\n\n"));
        assert!(rendered.contains("`stage2/chamfer_cone_sphere_rim_distance_angle` | SILENT_WRONG_BOUNDARY | non_manifold=24"));
        assert!(!rendered.contains("offset_adjacent_open_faces"));
    }
}

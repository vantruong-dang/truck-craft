//! Regression and performance diff between two benchmark JSON reports.

use crate::scorecard::{
    ScorecardCase, generalization_scorecard_rows, is_ram_bloat_case,
    render_generalization_scorecard, render_scorecard, render_stage2_scorecard, scorecard_rows,
    stage2_scorecard_rows,
};
use crate::{GeneralizationSplit, PhaseTimings, RAM_BLOAT_THRESHOLD_MB};
use serde_json::Value;
use std::collections::BTreeMap;
use truck_craft_verify::FailureTriage;

/// Minimum absolute runtime change that can be flagged as a perf delta.
const PERF_MIN_ABSOLUTE_MS: f64 = 20.0;
/// Minimum relative runtime change that can be flagged as a perf delta.
const PERF_MIN_PERCENT: f64 = 15.0;
/// Minimum slowdown ratio for a severe perf regression.
const SEVERE_PERF_RATIO: f64 = 2.5;
/// Minimum absolute slowdown for a severe perf regression.
const SEVERE_PERF_MIN_DELTA_MS: f64 = 25.0;
/// Factor above which counted geometry is considered bloated.
const BLOAT_RATIO: f64 = 2.0;
/// Minimum triangle growth before Bloat Guard flags it.
const BLOAT_MIN_TRIANGLE_GROWTH: u64 = 100;
/// Minimum face growth before Bloat Guard flags it.
const BLOAT_MIN_FACE_GROWTH: u64 = 10;
/// Absolute peak-RSS growth that enters the diff summary on its own.
const RSS_GATE_MB: f64 = 32.0;
/// Relative peak-RSS growth that enters the summary when paired with a delta.
const RSS_GATE_RATIO: f64 = 1.25;
/// Minimum peak-RSS growth for the relative ratio gate.
const RSS_GATE_MIN_DELTA_MB: f64 = 16.0;

/// One case that crossed the severe perf gate in a report diff.
#[derive(Clone, Debug, PartialEq)]
pub struct SeverePerfRegression {
    /// Stable case identifier.
    pub id: String,
    /// Baseline duration in milliseconds.
    pub base_ms: f64,
    /// Head duration in milliseconds.
    pub new_ms: f64,
}

/// Structured diff result with gate-relevant counts.
#[derive(Clone, Debug, PartialEq)]
pub struct DiffReport {
    /// Rendered Markdown report.
    pub markdown: String,
    /// Number of cases that crossed the severe perf gate.
    pub severe_perf_regressions: usize,
    /// Number of bloat warnings emitted.
    pub bloat_warnings: usize,
    /// Suspected severe perf regressions in canonical case order.
    pub suspected_perf: Vec<SeverePerfRegression>,
    /// Number of head failure signatures absent from the baseline failures.
    pub new_failure_signatures: usize,
    /// Number of head cases over the per-case RAM_BLOAT threshold.
    pub ram_bloat_warnings: usize,
}

/// Returns `(delta_ms, percent_change)` only when both the absolute and the
/// relative noise gates are met.
fn perf_delta(base_ms: f64, new_ms: f64) -> Option<(f64, f64)> {
    if !(base_ms.is_finite() && new_ms.is_finite() && base_ms > 0.0) {
        return None;
    }
    let delta_ms = new_ms - base_ms;
    let percent = delta_ms / base_ms * 100.0;
    (delta_ms.abs() >= PERF_MIN_ABSOLUTE_MS && percent.abs() >= PERF_MIN_PERCENT)
        .then_some((delta_ms, percent))
}

/// Returns `(delta_ms, ratio)` when a case slowed by more than 2.5x and 25 ms.
pub(crate) fn severe_perf_regression(base_ms: f64, new_ms: f64) -> Option<(f64, f64)> {
    if !(base_ms.is_finite() && new_ms.is_finite() && base_ms > 0.0 && new_ms > 0.0) {
        return None;
    }
    let delta_ms = new_ms - base_ms;
    let ratio = new_ms / base_ms;
    (ratio > SEVERE_PERF_RATIO && delta_ms > SEVERE_PERF_MIN_DELTA_MS).then_some((delta_ms, ratio))
}

fn read_json(path: &str) -> Result<Value, String> {
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("could not read {path}: {error}"))?;
    serde_json::from_str(&text).map_err(|error| format!("invalid JSON in {path}: {error}"))
}

fn duration_ms(value: &Value) -> Option<f64> {
    let duration = value.get("duration")?;
    if let Some(ms) = duration.as_f64() {
        return Some(ms);
    }
    let secs = duration.get("secs")?.as_f64()?;
    let nanos = duration.get("nanos")?.as_f64()?;
    Some(secs * 1000.0 + nanos / 1_000_000.0)
}

#[derive(Clone, Debug)]
struct CaseSnapshot {
    outcome: String,
    detail: String,
    duration: Option<f64>,
    output_face_count: Option<u64>,
    output_triangle_count: Option<u64>,
    zero_area_face_count: Option<u64>,
    phase_ms: Option<PhaseTimings>,
    peak_rss_mb: Option<f64>,
    generalization: Option<GeneralizationSplit>,
    has_minimized_repro: bool,
}

impl CaseSnapshot {
    fn from_value(case: &Value) -> Option<Self> {
        case.get("id").and_then(Value::as_str)?;
        Some(Self {
            outcome: case
                .get("outcome")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_owned(),
            detail: case
                .get("detail")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            duration: duration_ms(case),
            output_face_count: case.get("output_face_count").and_then(Value::as_u64),
            output_triangle_count: case.get("output_triangle_count").and_then(Value::as_u64),
            zero_area_face_count: case.get("zero_area_face_count").and_then(Value::as_u64),
            phase_ms: case
                .get("phase_ms")
                .cloned()
                .and_then(|value| serde_json::from_value::<PhaseTimings>(value).ok()),
            peak_rss_mb: case.get("peak_rss_mb").and_then(Value::as_f64),
            generalization: case
                .get("generalization")
                .cloned()
                .and_then(|value| serde_json::from_value::<GeneralizationSplit>(value).ok()),
            has_minimized_repro: case.get("minimized_repro").is_some(),
        })
    }
}

const PHASE_LABELS: [&str; 5] = ["build", "bool", "step", "tess", "gwn"];

fn phase_values(phase: &PhaseTimings) -> [Option<f64>; 5] {
    [
        phase.build_ms,
        phase.boolean_ms,
        phase.step_rt_ms,
        phase.tess_ms,
        phase.gwn_ms,
    ]
}

fn phase_breakdown(phase: &PhaseTimings) -> String {
    let mut parts: Vec<(f64, &'static str)> = phase_values(phase)
        .into_iter()
        .zip(PHASE_LABELS)
        .filter_map(|(value, label)| {
            value
                .filter(|value| value.is_finite() && *value > 0.0)
                .map(|value| (value, label))
        })
        .collect();
    parts.sort_by(|left, right| right.0.total_cmp(&left.0));
    parts
        .into_iter()
        .map(|(value, label)| format!("{label}={value:.1}ms"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn dominant_phase(totals: &[f64; PHASE_LABELS.len()]) -> Option<&'static str> {
    let mut best_label = None;
    let mut best_value = 0.0_f64;
    for (total, label) in totals.iter().zip(PHASE_LABELS) {
        if total.is_finite() && *total > best_value {
            best_value = *total;
            best_label = Some(label);
        }
    }
    best_label
}

fn cluster_family(case_id: &str) -> &'static str {
    let name = case_id.rsplit('/').next().unwrap_or(case_id);
    let lower = name.to_ascii_lowercase();
    if lower.contains("near_miss") {
        "near_miss"
    } else if lower.contains("seed") {
        "seed"
    } else if lower.contains("chain_union") {
        "chain_union"
    } else if lower.contains("tangent_cylinder") {
        "tangent_cylinder"
    } else if lower.contains("shelling") {
        "shelling"
    } else if lower.contains("tess") {
        "tess"
    } else if lower.contains("coplanar") {
        "coplanar"
    } else {
        "other"
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ClusterStats {
    count: usize,
    max_ratio: f64,
    total_delta_ms: f64,
    phase_totals: [f64; PHASE_LABELS.len()],
    has_phase: bool,
}

#[derive(Clone, Debug)]
struct SeverePerfCase {
    id: String,
    base_ms: f64,
    new_ms: f64,
    delta_ms: f64,
    ratio: f64,
    head_phase: Option<PhaseTimings>,
    base_phase: Option<PhaseTimings>,
}

fn collect_outcomes(
    root: &Value,
    cases: &mut BTreeMap<String, CaseSnapshot>,
    ssi: &mut BTreeMap<String, String>,
    oracles: &mut BTreeMap<String, String>,
) {
    if let Some(array) = root.get("cases").and_then(Value::as_array) {
        for case in array {
            let Some(id) = case.get("id").and_then(Value::as_str) else {
                continue;
            };
            if let Some(snapshot) = CaseSnapshot::from_value(case) {
                cases.insert(id.to_owned(), snapshot);
            }
        }
    }
    if let Some(array) = root.get("ssi_corpus").and_then(Value::as_array) {
        for case in array {
            let Some(id) = case.get("id").and_then(Value::as_str) else {
                continue;
            };
            let outcome = case
                .get("outcome")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_owned();
            ssi.insert(id.to_owned(), outcome);
        }
    }
    if let Some(array) = root.get("oracles").and_then(Value::as_array) {
        for oracle in array {
            let name = oracle
                .get("oracle")
                .and_then(Value::as_str)
                .unwrap_or("oracle");
            let input = oracle.get("input").and_then(Value::as_str).unwrap_or("");
            let key = format!("{name} [{input}]");
            let outcome = oracle
                .get("outcome")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_owned();
            oracles.insert(key, outcome);
        }
    }
}

fn classify_transitions(
    label: &str,
    base: &BTreeMap<String, String>,
    head: &BTreeMap<String, String>,
    fixed: &mut Vec<String>,
    regressed: &mut Vec<String>,
) {
    let mut keys: Vec<&String> = base.keys().chain(head.keys()).collect();
    keys.sort();
    keys.dedup();
    for key in keys {
        let before = base.get(key).map(String::as_str);
        let after = head.get(key).map(String::as_str);
        let before_pass = before == Some("pass");
        let after_pass = after == Some("pass");
        if after_pass && !before_pass {
            fixed.push(format!(
                "| `{label}{key}` | {} | pass |",
                before.unwrap_or("absent")
            ));
        } else if !after_pass && before_pass {
            regressed.push(format!(
                "| `{label}{key}` | pass | {} |",
                after.unwrap_or("absent")
            ));
        }
    }
}

fn vertex_audit_table(
    fixed: &mut Vec<String>,
    regressed: &mut Vec<String>,
    base: &[Value],
    head: &[Value],
) {
    let key = |record: &Value| -> String {
        record
            .get("radii")
            .and_then(Value::as_array)
            .map(|radii| {
                radii
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|r| format!("{r}"))
                    .collect::<Vec<_>>()
                    .join("/")
            })
            .unwrap_or_else(|| "unknown".to_owned())
    };
    let pass = |record: &Value| -> bool {
        record
            .get("thresholds_pass")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    };
    let base_map: BTreeMap<String, bool> = base.iter().map(|r| (key(r), pass(r))).collect();
    let head_map: BTreeMap<String, bool> = head.iter().map(|r| (key(r), pass(r))).collect();
    let mut keys: Vec<&String> = base_map.keys().chain(head_map.keys()).collect();
    keys.sort();
    keys.dedup();
    for key in keys {
        let before = base_map.get(key).copied();
        let after = head_map.get(key).copied();
        match (before, after) {
            (Some(false), Some(true)) => {
                fixed.push(format!("| `vertex-audit ({key})` | FAIL | PASS |"))
            }
            (Some(true), Some(false)) => {
                regressed.push(format!("| `vertex-audit ({key})` | PASS | FAIL |"))
            }
            (None, Some(true)) => fixed.push(format!("| `vertex-audit ({key})` | absent | PASS |")),
            (Some(true), None) => {
                regressed.push(format!("| `vertex-audit ({key})` | PASS | absent |"))
            }
            _ => {}
        }
    }
}

fn bloat_rows(
    base_cases: &BTreeMap<String, CaseSnapshot>,
    head_cases: &BTreeMap<String, CaseSnapshot>,
) -> Vec<String> {
    let mut rows = Vec::new();
    for (id, base) in base_cases {
        let Some(head) = head_cases.get(id) else {
            continue;
        };
        if let (Some(before), Some(after)) =
            (base.output_triangle_count, head.output_triangle_count)
            && before > 0
            && after >= before.saturating_add(BLOAT_MIN_TRIANGLE_GROWTH)
            && after as f64 > BLOAT_RATIO * before as f64
        {
            rows.push(format!(
                "| `{id}` | `output_triangle_count` | {before} | {after} | {:.2}x (+{}) |",
                after as f64 / before as f64,
                after - before
            ));
        }
        if let (Some(before), Some(after)) = (base.output_face_count, head.output_face_count)
            && before > 0
            && after >= before.saturating_add(BLOAT_MIN_FACE_GROWTH)
            && after as f64 > BLOAT_RATIO * before as f64
        {
            rows.push(format!(
                "| `{id}` | `output_face_count` | {before} | {after} | {:.2}x (+{}) |",
                after as f64 / before as f64,
                after - before
            ));
        }
        if let Some(after) = head.zero_area_face_count {
            let before = base.zero_area_face_count;
            let before_value = before.unwrap_or(0);
            if after > before_value {
                let before_label =
                    before.map_or_else(|| "absent".to_owned(), |value| value.to_string());
                rows.push(format!(
                    "| `{id}` | `zero_area_face_count` | {before_label} | {after} | +{} |",
                    after - before_value
                ));
            }
        }
    }
    rows
}

fn short_detail(detail: &str) -> String {
    let cleaned = detail.replace(['|', '\n', '\r'], " ");
    let mut chars = cleaned.chars();
    let head: String = chars.by_ref().take(120).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct FailureSignature {
    triage: &'static str,
    stage: &'static str,
    prefix: String,
}

#[derive(Clone, Debug)]
struct FailureCluster {
    count: usize,
    representative: String,
    representative_ms: Option<f64>,
}

fn failing_stage(detail: &str) -> &'static str {
    let lower = detail.to_ascii_lowercase();
    if lower.contains("silent_wrong_boundary") {
        "boundary-sweep"
    } else if lower.contains("step reload") || lower.contains("step re-import") {
        "step-reload"
    } else if lower.contains("in-memory measurement") {
        "in-memory-measurement"
    } else if lower.contains("measurement audit") {
        "measurement"
    } else if lower.contains("antipodal") || lower.contains("gwn") || lower.contains("winding") {
        "gwn"
    } else if lower.contains("invalid output shell") || lower.contains("boolean") {
        "boolean"
    } else if lower.contains("shell_solid") || lower.contains("shelling") {
        "shell"
    } else if lower.contains("fillet") {
        "fillet"
    } else if lower.contains("tessellation") || lower.contains("triangul") {
        "tessellation"
    } else if lower.contains("step") {
        "step"
    } else {
        "general"
    }
}

fn canonical_error_prefix(lower: &str) -> Option<&'static str> {
    if lower.contains("not oriented and closed") {
        Some("boolean invalid output shell not oriented and closed")
    } else if lower.contains("no boundary shells") {
        Some("boolean invalid output shell no boundary shells")
    } else if lower.contains("three or more filleted edges meet at a vertex") {
        Some("fillet vertex blend unsupported")
    } else if lower.contains("fillet produced no geometry change") {
        Some("fillet produced no geometry change")
    } else if lower.contains("silent_wrong_boundary") {
        if lower.contains("signed_volume=") {
            Some("silent wrong boundary signed volume not positive")
        } else if lower.contains("volume relative error") {
            Some("silent wrong boundary volume mismatch")
        } else if lower.contains("area relative error") {
            Some("silent wrong boundary area mismatch")
        } else if lower.contains("expected measures are invalid") {
            Some("silent wrong boundary invalid expected measures")
        } else {
            Some("silent wrong boundary invariant")
        }
    } else if lower.contains("in-memory measurement audit failed") {
        Some("measurement audit in-memory failed")
    } else if lower.contains("step reload measurement audit failed") {
        Some("measurement audit step reload failed")
    } else if lower.contains("adjacent open faces") {
        Some("shelling adjacent open faces unsupported")
    } else if lower.contains("point projection onto offset surface failed") {
        Some("shelling offset surface projection failed")
    } else if lower.contains("wall may be too thick") {
        Some("shelling wall too thick")
    } else {
        None
    }
}

fn normalize_error_prefix(detail: &str) -> String {
    let trimmed = detail.trim();
    if let Some(canonical) = canonical_error_prefix(&trimmed.to_ascii_lowercase()) {
        return canonical.to_owned();
    }
    let without_tag = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.find(']').map(|end| &rest[end + 1..]))
        .unwrap_or(trimmed);
    let mut tokens: Vec<String> = Vec::new();
    for raw in without_tag.split_whitespace() {
        let cleaned = raw.trim_matches(|character: char| {
            matches!(
                character,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | ':' | ';' | ',' | '.' | '!' | '?'
            )
        });
        if cleaned.is_empty() {
            continue;
        }
        let token = if cleaned.chars().any(|character| character.is_ascii_digit())
            || cleaned.starts_with('#')
            || cleaned.contains("target\\")
            || cleaned.contains("target/")
        {
            "<n>".to_owned()
        } else {
            cleaned
                .chars()
                .map(|character| {
                    if character.is_ascii_alphanumeric() || matches!(character, '_' | '-') {
                        character.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .collect()
        };
        if token == "<n>" && tokens.last().is_some_and(|previous| previous == "<n>") {
            continue;
        }
        if !token.is_empty() {
            tokens.push(token);
        }
        if tokens.len() >= 8 {
            break;
        }
    }
    let prefix = if tokens.is_empty() {
        "<empty>".to_owned()
    } else {
        tokens.join(" ")
    };
    prefix.chars().take(96).collect()
}

fn failure_signature(snapshot: &CaseSnapshot) -> FailureSignature {
    let triage = FailureTriage::classify(
        &snapshot.detail,
        snapshot.zero_area_face_count.map(|value| value as usize),
    );
    FailureSignature {
        triage: triage.code(),
        stage: failing_stage(&snapshot.detail),
        prefix: normalize_error_prefix(&snapshot.detail),
    }
}

fn collect_failure_clusters(
    cases: &BTreeMap<String, CaseSnapshot>,
) -> BTreeMap<FailureSignature, FailureCluster> {
    let mut clusters: BTreeMap<FailureSignature, FailureCluster> = BTreeMap::new();
    for (id, snapshot) in cases {
        if snapshot.outcome != "fail" {
            continue;
        }
        let signature = failure_signature(snapshot);
        let cluster = clusters.entry(signature).or_insert_with(|| FailureCluster {
            count: 0,
            representative: id.clone(),
            representative_ms: snapshot.duration,
        });
        cluster.count += 1;
        let faster = snapshot
            .duration
            .zip(cluster.representative_ms)
            .is_some_and(|(new, old)| new < old);
        if faster
            || (snapshot.duration.is_some() && cluster.representative_ms.is_none())
            || (cluster.representative_ms.is_none()
                && snapshot.duration.is_none()
                && id < &cluster.representative)
        {
            cluster.representative = id.clone();
            cluster.representative_ms = snapshot.duration;
        }
    }
    clusters
}

fn failure_clusters_markdown(clusters: &BTreeMap<FailureSignature, FailureCluster>) -> String {
    let mut output = String::new();
    if clusters.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str(
            "| Triage | Stage | Normalized error prefix | Cases | Representative |\n| --- | --- | --- | ---: | --- |\n",
        );
        for (signature, cluster) in clusters {
            let representative = match cluster.representative_ms {
                Some(ms) => format!("`{}` ({ms:.1} ms)", cluster.representative),
                None => format!("`{}`", cluster.representative),
            };
            output.push_str(&format!(
                "| `{}` | `{}` | `{}` | {} | {representative} |\n",
                signature.triage, signature.stage, signature.prefix, cluster.count
            ));
        }
    }
    output
}

fn snapshot_ram_bloat_rows(snapshot: &CaseSnapshot) -> Vec<(String, Option<f64>, String)> {
    let mut rows = Vec::new();
    if is_ram_bloat_case(snapshot.peak_rss_mb, &snapshot.detail) {
        rows.push((
            "case".to_owned(),
            snapshot.peak_rss_mb,
            snapshot.detail.clone(),
        ));
    }
    if let Some(split) = &snapshot.generalization {
        for detail in &split.details {
            if is_ram_bloat_case(detail.peak_rss_mb, &detail.detail) {
                rows.push((
                    detail.name.clone(),
                    detail.peak_rss_mb,
                    detail.detail.clone(),
                ));
            }
        }
    }
    rows
}

fn case_has_ram_bloat(snapshot: &CaseSnapshot) -> bool {
    !snapshot_ram_bloat_rows(snapshot).is_empty()
}

fn ram_bloat_markdown(head_cases: &BTreeMap<String, CaseSnapshot>) -> (String, usize) {
    let mut rows: Vec<(String, f64, String)> = Vec::new();
    for (id, snapshot) in head_cases {
        for (probe, rss, detail) in snapshot_ram_bloat_rows(snapshot) {
            let label = if probe == "case" {
                id.clone()
            } else {
                format!("{id}::{probe}")
            };
            rows.push((label, rss.unwrap_or(f64::NAN), detail));
        }
    }
    if rows.is_empty() {
        return (String::new(), 0);
    }
    rows.sort_by(|left, right| left.0.cmp(&right.0));
    let mut output = format!(
        "\n### RAM_BLOAT >= {RAM_BLOAT_THRESHOLD_MB:.0} MiB\n\n| Case / Probe | Peak RSS MiB | Detail |\n| --- | ---: | --- |\n"
    );
    for (id, rss, detail) in &rows {
        let rss_text = if rss.is_finite() {
            format!("{rss:.1}")
        } else {
            "N/A".to_owned()
        };
        let clean = detail.replace('|', "\\|");
        output.push_str(&format!("| `{id}` | {rss_text} | {clean} |\n"));
    }
    (output, rows.len())
}

fn render_rss_summary(
    base_cases: &BTreeMap<String, CaseSnapshot>,
    head_cases: &BTreeMap<String, CaseSnapshot>,
) -> String {
    let (bloat_warnings, _) = ram_bloat_markdown(head_cases);
    let base_has_rss = base_cases
        .values()
        .any(|snapshot| snapshot.peak_rss_mb.is_some());
    if !base_has_rss {
        return format!("Peak RSS: N/A (baseline lacks peak_rss_mb)\n{bloat_warnings}");
    }
    let mut compared = 0usize;
    let mut total_delta = 0.0_f64;
    let mut max_head = f64::NEG_INFINITY;
    let mut rows: Vec<(String, f64, f64, f64)> = Vec::new();
    for (id, head) in head_cases {
        let Some(base) = base_cases.get(id) else {
            continue;
        };
        let (Some(base_rss), Some(head_rss)) = (base.peak_rss_mb, head.peak_rss_mb) else {
            continue;
        };
        if !(base_rss.is_finite() && head_rss.is_finite() && base_rss > 0.0 && head_rss > 0.0) {
            continue;
        }
        compared += 1;
        let delta = head_rss - base_rss;
        total_delta += delta;
        max_head = max_head.max(head_rss);
        let ratio = head_rss / base_rss;
        if delta >= RSS_GATE_MB || (ratio >= RSS_GATE_RATIO && delta >= RSS_GATE_MIN_DELTA_MB) {
            rows.push((id.clone(), base_rss, head_rss, ratio));
        }
    }
    if compared == 0 {
        return format!("Peak RSS: N/A (no shared peak_rss_mb cases)\n{bloat_warnings}");
    }
    rows.sort_by(|left, right| {
        (right.2 - right.1)
            .total_cmp(&(left.2 - left.1))
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut output = format!(
        "Peak RSS: {compared} case(s) compared, max head {max_head:.1} MiB, total delta {total_delta:+.1} MiB, {} over gate (>={RSS_GATE_MB:.1} MiB or >={RSS_GATE_RATIO:.2}x with +{RSS_GATE_MIN_DELTA_MB:.1} MiB).\n",
        rows.len()
    );
    if rows.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str(
            "| Case | Base MiB | Head MiB | Delta MiB | Ratio |\n| --- | ---: | ---: | ---: | ---: |\n",
        );
        for (id, base_rss, head_rss, ratio) in rows {
            output.push_str(&format!(
                "| `{id}` | {base_rss:.1} | {head_rss:.1} | {:+.1} | {ratio:.2}x |\n",
                head_rss - base_rss
            ));
        }
    }
    output.push_str(&bloat_warnings);
    output
}

fn scorecard_snapshot(
    cases: &BTreeMap<String, CaseSnapshot>,
    ssi: &BTreeMap<String, String>,
) -> Vec<ScorecardCase> {
    let cases = cases.iter().map(|(id, snapshot)| {
        let mut case = ScorecardCase::new(
            id.clone(),
            snapshot.outcome.clone(),
            snapshot.detail.clone(),
            snapshot.duration,
            snapshot.peak_rss_mb,
        );
        case.generalization = snapshot.generalization.clone();
        case.has_minimized_repro = snapshot.has_minimized_repro;
        case
    });
    let ssi = ssi.iter().map(|(id, outcome)| {
        ScorecardCase::new(
            format!("ssi/{id}"),
            outcome.clone(),
            String::new(),
            None,
            None,
        )
    });
    cases.chain(ssi).collect()
}

fn build_diff_report(base: &Value, head: &Value) -> DiffReport {
    let mut fixed: Vec<String> = Vec::new();
    let mut regressed: Vec<String> = Vec::new();
    let mut perf: Vec<String> = Vec::new();
    let mut severe_perf: Vec<SeverePerfCase> = Vec::new();
    let mut bloat: Vec<String> = Vec::new();
    let mut triage: Vec<String> = Vec::new();
    let mut failure_clusters: BTreeMap<FailureSignature, FailureCluster> = BTreeMap::new();
    let mut new_failure_signatures: Vec<FailureSignature> = Vec::new();
    let mut base_has_bloat_fields = false;
    let mut rss_markdown: Option<String> = None;
    let mut filtered_perf = 0usize;
    let mut scorecard_head: Vec<ScorecardCase> = Vec::new();
    let mut scorecard_base: Vec<ScorecardCase> = Vec::new();
    let mut ram_bloat_warnings = 0usize;

    if base.is_array() && head.is_array() {
        vertex_audit_table(
            &mut fixed,
            &mut regressed,
            base.as_array().map_or(&[][..], Vec::as_slice),
            head.as_array().map_or(&[][..], Vec::as_slice),
        );
    } else {
        let mut base_cases = BTreeMap::new();
        let mut head_cases = BTreeMap::new();
        let mut base_ssi = BTreeMap::new();
        let mut head_ssi = BTreeMap::new();
        let mut base_oracles = BTreeMap::new();
        let mut head_oracles = BTreeMap::new();
        collect_outcomes(base, &mut base_cases, &mut base_ssi, &mut base_oracles);
        collect_outcomes(head, &mut head_cases, &mut head_ssi, &mut head_oracles);
        scorecard_head = scorecard_snapshot(&head_cases, &head_ssi);
        scorecard_base = scorecard_snapshot(&base_cases, &base_ssi);
        failure_clusters = collect_failure_clusters(&head_cases);
        let base_signatures: std::collections::BTreeSet<FailureSignature> =
            collect_failure_clusters(&base_cases).into_keys().collect();
        new_failure_signatures = failure_clusters
            .keys()
            .filter(|signature| !base_signatures.contains(*signature))
            .cloned()
            .collect();
        base_has_bloat_fields = base_cases.values().any(|case| {
            case.output_face_count.is_some()
                || case.output_triangle_count.is_some()
                || case.zero_area_face_count.is_some()
        });
        let base_outcomes: BTreeMap<String, String> = base_cases
            .iter()
            .map(|(id, snapshot)| (id.clone(), snapshot.outcome.clone()))
            .collect();
        let head_outcomes: BTreeMap<String, String> = head_cases
            .iter()
            .map(|(id, snapshot)| (id.clone(), snapshot.outcome.clone()))
            .collect();
        classify_transitions(
            "",
            &base_outcomes,
            &head_outcomes,
            &mut fixed,
            &mut regressed,
        );
        classify_transitions("ssi/", &base_ssi, &head_ssi, &mut fixed, &mut regressed);
        classify_transitions(
            "oracle/",
            &base_oracles,
            &head_oracles,
            &mut fixed,
            &mut regressed,
        );
        bloat = bloat_rows(&base_cases, &head_cases);
        ram_bloat_warnings = head_cases
            .values()
            .filter(|snapshot| case_has_ram_bloat(snapshot))
            .count();
        rss_markdown = Some(render_rss_summary(&base_cases, &head_cases));
        for (id, head_case) in &head_cases {
            if head_case.outcome == "fail" {
                let label = FailureTriage::classify(
                    &head_case.detail,
                    head_case.zero_area_face_count.map(|value| value as usize),
                );
                triage.push(format!(
                    "| `{id}` | `{}` | {} |",
                    label.code(),
                    short_detail(&head_case.detail)
                ));
            }
        }
        for (id, base_case) in &base_cases {
            let Some(head_case) = head_cases.get(id) else {
                continue;
            };
            if base_case.outcome != "pass" || head_case.outcome != "pass" {
                continue;
            }
            let (Some(base_duration), Some(head_duration)) =
                (base_case.duration, head_case.duration)
            else {
                continue;
            };
            if let Some((delta_ms, ratio)) = severe_perf_regression(base_duration, head_duration) {
                severe_perf.push(SeverePerfCase {
                    id: id.clone(),
                    base_ms: base_duration,
                    new_ms: head_duration,
                    delta_ms,
                    ratio,
                    head_phase: head_case.phase_ms,
                    base_phase: base_case.phase_ms,
                });
            }
            match perf_delta(base_duration, head_duration) {
                Some((_, delta)) => perf.push(format!(
                    "| `{id}` | {base_duration:.1} | {head_duration:.1} | {delta:+.1}% |"
                )),
                None if (head_duration - base_duration).abs() > 0.0 => filtered_perf += 1,
                None => {}
            }
        }
    }

    let mut clusters: BTreeMap<String, ClusterStats> = BTreeMap::new();
    for case in &severe_perf {
        let stats = clusters
            .entry(cluster_family(&case.id).to_owned())
            .or_default();
        stats.count += 1;
        stats.max_ratio = stats.max_ratio.max(case.ratio);
        stats.total_delta_ms += case.delta_ms;
        if let Some(phase) = case.head_phase.as_ref().or(case.base_phase.as_ref()) {
            stats.has_phase = true;
            for (total, value) in stats.phase_totals.iter_mut().zip(phase_values(phase)) {
                if let Some(value) = value.filter(|value| value.is_finite() && *value > 0.0) {
                    *total += value;
                }
            }
        }
    }

    let scorecard = render_scorecard(&scorecard_rows(&scorecard_head, Some(&scorecard_base)));
    let stage2_scorecard = render_stage2_scorecard(&stage2_scorecard_rows(
        &scorecard_head,
        Some(&scorecard_base),
    ));
    let generalization_scorecard = render_generalization_scorecard(&generalization_scorecard_rows(
        &scorecard_head,
        Some(&scorecard_base),
    ));
    let mut output = String::new();
    output.push_str(&scorecard);
    output.push('\n');
    output.push_str(&stage2_scorecard);
    output.push('\n');
    output.push_str(&generalization_scorecard);
    output.push_str("\n## Fixed\n\n");
    if fixed.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str("| Item | Before | After |\n| --- | --- | --- |\n");
        fixed.iter().for_each(|row| {
            output.push_str(row);
            output.push('\n');
        });
    }
    output.push_str("\n## Regressed\n\n");
    output.push_str("### NEW_SIGNATURE\n\n");
    if new_failure_signatures.is_empty() {
        output.push_str("_NEW_SIGNATURE: (none)_\n");
    } else {
        output.push_str(&format!(
            "**NEW_SIGNATURE: {} new failure root-cause signature(s) absent from baseline.**\n\n",
            new_failure_signatures.len()
        ));
        output.push_str("| Label | Triage | Stage | Normalized error prefix | Cases | Representative |\n| --- | --- | --- | --- | ---: | --- |\n");
        for signature in &new_failure_signatures {
            if let Some(cluster) = failure_clusters.get(signature) {
                let representative = match cluster.representative_ms {
                    Some(ms) => format!("`{}` ({ms:.1} ms)", cluster.representative),
                    None => format!("`{}`", cluster.representative),
                };
                output.push_str(&format!(
                    "| `NEW_SIGNATURE` | `{}` | `{}` | `{}` | {} | {representative} |\n",
                    signature.triage, signature.stage, signature.prefix, cluster.count
                ));
            }
        }
    }
    output.push('\n');
    if regressed.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str("| Item | Before | After |\n| --- | --- | --- |\n");
        regressed.iter().for_each(|row| {
            output.push_str(row);
            output.push('\n');
        });
    }
    output.push_str("\n## Failure Triage\n\n");
    if triage.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str("| Case | Triage | Detail |\n| --- | --- | --- |\n");
        triage.iter().for_each(|row| {
            output.push_str(row);
            output.push('\n');
        });
    }
    output.push_str("\n## Failure Clusters\n\n");
    output.push_str(&failure_clusters_markdown(&failure_clusters));
    output.push_str("\n## Bloat\n\n");
    if !base_has_bloat_fields {
        output.push_str("Bloat: N/A (baseline lacks bloat metric fields)\n");
    } else if bloat.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str(
            "| Case | Metric | Before | After | Change |\n| --- | --- | ---: | ---: | ---: |\n",
        );
        bloat.iter().for_each(|row| {
            output.push_str(row);
            output.push('\n');
        });
    }
    output.push_str("\n## Peak RSS\n\n");
    output.push_str(
        rss_markdown
            .as_deref()
            .unwrap_or("Peak RSS: N/A (array report)\n"),
    );
    output.push_str(&format!(
        "\n## Perf Delta (>= {PERF_MIN_ABSOLUTE_MS:.1} ms and >= {PERF_MIN_PERCENT:.1}%)\n\n"
    ));
    if perf.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str("| Case | Base ms | New ms | Delta |\n| --- | ---: | ---: | ---: |\n");
        perf.iter().for_each(|row| {
            output.push_str(row);
            output.push('\n');
        });
    }
    output.push_str(&format!(
        "\n## Severe Perf Regression (>{SEVERE_PERF_RATIO:.1}x and >{SEVERE_PERF_MIN_DELTA_MS:.1} ms)\n\n"
    ));
    if severe_perf.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str(
            "### Cluster Summary\n\n| Cluster | Cases | Max ratio | Total delta ms | Dominant phase |\n| --- | ---: | ---: | ---: | --- |\n",
        );
        for (cluster, stats) in &clusters {
            let phase = if stats.has_phase {
                dominant_phase(&stats.phase_totals).unwrap_or("n/a")
            } else {
                "n/a"
            };
            output.push_str(&format!(
                "| `{cluster}` | {} | {:.2}x | {:+.1} | {phase} |\n",
                stats.count, stats.max_ratio, stats.total_delta_ms
            ));
        }
        output.push_str(
            "\n### Cases\n\n| Case | Base ms | New ms | Delta ms | Ratio | Phase breakdown |\n| --- | ---: | ---: | ---: | ---: | --- |\n",
        );
        for case in &severe_perf {
            let phases = case
                .head_phase
                .as_ref()
                .map(phase_breakdown)
                .filter(|text| !text.is_empty())
                .unwrap_or_else(|| "?".to_owned());
            output.push_str(&format!(
                "| `{}` | {:.1} | {:.1} | {:+.1} | {:.2}x | {phases} |\n",
                case.id, case.base_ms, case.new_ms, case.delta_ms, case.ratio
            ));
        }
    }
    output.push_str(&format!(
        "\n_{filtered_perf} perf delta(s) filtered below the {PERF_MIN_ABSOLUTE_MS:.1} ms / {PERF_MIN_PERCENT:.1}% noise gate._\n"
    ));
    DiffReport {
        markdown: output,
        severe_perf_regressions: severe_perf.len(),
        bloat_warnings: bloat.len(),
        suspected_perf: severe_perf
            .iter()
            .map(|case| SeverePerfRegression {
                id: case.id.clone(),
                base_ms: case.base_ms,
                new_ms: case.new_ms,
            })
            .collect(),
        new_failure_signatures: new_failure_signatures.len(),
        ram_bloat_warnings,
    }
}

#[cfg(test)]
fn diff_reports(base: &Value, head: &Value) -> String {
    build_diff_report(base, head).markdown
}

/// Compares two reports and returns the compact Markdown diff.
pub fn diff_files(base_path: &str, head_path: &str) -> Result<String, String> {
    diff_files_report(base_path, head_path).map(|report| report.markdown)
}

/// Compares two reports and returns the Markdown plus gate-relevant counts.
pub fn diff_files_report(base_path: &str, head_path: &str) -> Result<DiffReport, String> {
    let base = read_json(base_path)?;
    let head = read_json(head_path)?;
    Ok(build_diff_report(&base, &head))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn case(id: &str, millis: u64) -> Value {
        json!({
            "id": id,
            "outcome": "pass",
            "duration": {"secs": millis / 1000, "nanos": (millis % 1000) * 1_000_000}
        })
    }

    fn case_with_metrics(
        id: &str,
        millis: u64,
        faces: u64,
        triangles: u64,
        zero_area: u64,
    ) -> Value {
        json!({
            "id": id,
            "outcome": "pass",
            "duration": {"secs": millis / 1000, "nanos": (millis % 1000) * 1_000_000},
            "output_face_count": faces,
            "output_triangle_count": triangles,
            "zero_area_face_count": zero_area
        })
    }

    #[test]
    fn perf_delta_requires_both_noise_gates() {
        assert_eq!(perf_delta(10.0, 30.0), Some((20.0, 200.0)));
        assert_eq!(perf_delta(100.0, 50.0), Some((-50.0, -50.0)));
        assert_eq!(perf_delta(100.0, 120.0), Some((20.0, 20.0)));
        // Large relative jump on a short case: filtered by the absolute gate.
        assert_eq!(perf_delta(10.0, 14.0), None);
        assert_eq!(perf_delta(10.0, 29.9), None);
        // Large absolute jump with a small relative change: filtered by percent.
        assert_eq!(perf_delta(300.0, 340.0), None);
        assert_eq!(perf_delta(400.0, 459.0), None);
        assert_eq!(perf_delta(100.0, 100.0), None);
        assert_eq!(perf_delta(0.0, 100.0), None);
    }

    #[test]
    fn severe_perf_regression_requires_ratio_and_delta() {
        assert_eq!(severe_perf_regression(10.0, 40.0), Some((30.0, 4.0)));
        assert_eq!(severe_perf_regression(10.0, 25.0), None);
        assert_eq!(severe_perf_regression(20.0, 75.0), Some((55.0, 3.75)));
        assert_eq!(severe_perf_regression(20.0, 50.0), None);
        assert_eq!(severe_perf_regression(100.0, 200.0), None);
        assert_eq!(severe_perf_regression(100.0, 250.0), None);
        assert_eq!(severe_perf_regression(0.0, 100.0), None);
        assert_eq!(severe_perf_regression(100.0, 0.0), None);
    }

    #[test]
    fn diff_report_filters_noise_and_counts_filtered_cases() {
        let base = json!({
            "cases": [
                case("a/large_gain", 10),
                case("a/too_small_abs", 10),
                case("a/too_small_pct", 300),
                case("a/large_drop", 100),
                case("a/boundary_both", 100),
                case("a/boundary_abs_only", 100),
                case("a/boundary_pct_only", 400),
                case("a/unchanged", 50),
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [
                case("a/large_gain", 30),
                case("a/too_small_abs", 14),
                case("a/too_small_pct", 340),
                case("a/large_drop", 50),
                case("a/boundary_both", 120),
                case("a/boundary_abs_only", 115),
                case("a/boundary_pct_only", 459),
                case("a/unchanged", 50),
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = diff_reports(&base, &head);
        assert!(report.contains("| `a/large_gain` | 10.0 | 30.0 | +200.0% |"));
        assert!(report.contains("| `a/large_drop` | 100.0 | 50.0 | -50.0% |"));
        assert!(report.contains("| `a/boundary_both` | 100.0 | 120.0 | +20.0% |"));
        assert!(!report.contains("`a/too_small_abs`"));
        assert!(!report.contains("`a/too_small_pct`"));
        assert!(!report.contains("`a/boundary_abs_only`"));
        assert!(!report.contains("`a/boundary_pct_only`"));
        assert!(!report.contains("`a/unchanged`"));
        assert!(report.contains("4 perf delta(s) filtered"));
        assert!(report.contains("## Perf Delta (>= 20.0 ms and >= 15.0%)"));
    }

    #[test]
    fn diff_report_flags_bloat_and_counts_warnings() {
        let base = json!({
            "cases": [
                case_with_metrics("a/triangles", 10, 10, 100, 0),
                case_with_metrics("a/faces", 10, 10, 200, 0),
                case_with_metrics("a/zero_area", 10, 10, 200, 0),
                case_with_metrics("a/stable", 10, 10, 200, 0),
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [
                case_with_metrics("a/triangles", 10, 10, 250, 0),
                case_with_metrics("a/faces", 10, 25, 210, 0),
                case_with_metrics("a/zero_area", 10, 10, 200, 3),
                case_with_metrics("a/stable", 10, 19, 299, 0),
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert_eq!(report.bloat_warnings, 3);
        assert_eq!(report.severe_perf_regressions, 0);
        assert!(
            report
                .markdown
                .contains("| `a/triangles` | `output_triangle_count` | 100 | 250 | 2.50x (+150) |")
        );
        assert!(
            report
                .markdown
                .contains("| `a/faces` | `output_face_count` | 10 | 25 | 2.50x (+15) |")
        );
        assert!(
            report
                .markdown
                .contains("| `a/zero_area` | `zero_area_face_count` | 0 | 3 | +3 |")
        );
        assert!(!report.markdown.contains("`a/stable`"));
    }

    #[test]
    fn diff_report_handles_legacy_reports_without_bloat_fields() {
        let base = json!({
            "cases": [case("a/legacy", 10)],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [case_with_metrics("a/legacy", 10, 12, 300, 0)],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert_eq!(report.bloat_warnings, 0);
        assert!(report.markdown.contains("## Bloat"));
        assert!(
            report
                .markdown
                .contains("Bloat: N/A (baseline lacks bloat metric fields)")
        );
        assert!(!report.markdown.contains("Bloat\n\n_(none)_"));
    }

    #[test]
    fn legacy_case_json_without_phase_or_bloat_fields_deserializes() {
        let legacy = case("a/legacy", 10);
        let snapshot = CaseSnapshot::from_value(&legacy).expect("snapshot");
        assert!(snapshot.phase_ms.is_none());
        assert!(snapshot.output_face_count.is_none());
        assert!(snapshot.output_triangle_count.is_none());
        assert!(snapshot.zero_area_face_count.is_none());
        let partial: PhaseTimings =
            serde_json::from_str(r#"{"boolean_ms":12.5}"#).expect("partial phase JSON");
        assert_eq!(partial.boolean_ms, Some(12.5));
        assert!(partial.build_ms.is_none());
        assert!(partial.step_rt_ms.is_none());
        let with_phase = json!({
            "id": "a/phase",
            "outcome": "pass",
            "duration": {"secs": 0, "nanos": 25_000_000},
            "phase_ms": {"boolean_ms": 12.5, "tess_ms": 4.0}
        });
        let snapshot = CaseSnapshot::from_value(&with_phase).expect("snapshot");
        assert_eq!(snapshot.phase_ms.unwrap().boolean_ms, Some(12.5));
    }

    #[test]
    fn cluster_family_groups_known_prefixes_and_falls_back_to_other() {
        assert_eq!(cluster_family("c/near_miss_overlap_1e4"), "near_miss");
        assert_eq!(cluster_family("f/seed_5eed0008"), "seed");
        assert_eq!(cluster_family("e/chain_union_10"), "chain_union");
        assert_eq!(cluster_family("b/tangent_cylinder_101"), "tangent_cylinder");
        assert_eq!(cluster_family("h/shelling_near_overflow"), "shelling");
        assert_eq!(cluster_family("i/tess_non_monotone_boundary"), "tess");
        assert_eq!(cluster_family("a/coplanar_gap_2e16"), "coplanar");
        assert_eq!(cluster_family("d/repeat_union_determinism"), "other");
    }

    #[test]
    fn severe_perf_clusters_are_sorted_and_show_phase_breakdown() {
        let base = json!({
            "cases": [
                phase_case("c/near_miss_overlap_1e4", 10, None),
                phase_case("c/near_miss_gap_1e4", 20, None),
                phase_case("f/seed_5eed0008", 10, None),
                phase_case("d/repeat_union_determinism", 10, None),
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [
                phase_case("c/near_miss_overlap_1e4", 100, Some((5.0, 85.0, None, None, None))),
                phase_case("c/near_miss_gap_1e4", 110, Some((1.0, 70.0, None, Some(15.0), None))),
                phase_case("f/seed_5eed0008", 60, Some((2.0, 40.0, None, None, None))),
                phase_case("d/repeat_union_determinism", 50, Some((0.0, 30.0, Some(5.0), Some(2.0), Some(0.5)))),
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert_eq!(report.severe_perf_regressions, 4);
        let markdown = report.markdown;
        assert!(markdown.contains("### Cluster Summary"));
        assert!(markdown.contains("| `near_miss` | 2 | 10.00x | +180.0 | bool |"));
        assert!(markdown.contains("| `seed` | 1 | 6.00x | +50.0 | bool |"));
        assert!(markdown.contains("| `other` | 1 | 5.00x | +40.0 | bool |"));
        let near = markdown.find("| `near_miss` |").expect("near_miss cluster");
        let other = markdown.find("| `other` |").expect("other cluster");
        let seed = markdown.find("| `seed` |").expect("seed cluster");
        assert!(near < other && other < seed);
        assert!(markdown.contains(
            "| `c/near_miss_overlap_1e4` | 10.0 | 100.0 | +90.0 | 10.00x | bool=85.0ms, build=5.0ms |"
        ));
        assert!(markdown.contains(
            "| `c/near_miss_gap_1e4` | 20.0 | 110.0 | +90.0 | 5.50x | bool=70.0ms, tess=15.0ms, build=1.0ms |"
        ));
        assert!(markdown.contains(
            "| `d/repeat_union_determinism` | 10.0 | 50.0 | +40.0 | 5.00x | bool=30.0ms, step=5.0ms, tess=2.0ms, gwn=0.5ms |"
        ));
    }

    type PhaseTuple = (f64, f64, Option<f64>, Option<f64>, Option<f64>);

    fn phase_case(id: &str, millis: u64, phases: Option<PhaseTuple>) -> Value {
        let mut value = json!({
            "id": id,
            "outcome": "pass",
            "duration": {"secs": millis / 1000, "nanos": (millis % 1000) * 1_000_000}
        });
        if let Some((build, boolean, step, tess, gwn)) = phases {
            let mut phase = serde_json::Map::new();
            if build > 0.0 {
                phase.insert("build_ms".to_owned(), json!(build));
            }
            if boolean > 0.0 {
                phase.insert("boolean_ms".to_owned(), json!(boolean));
            }
            if let Some(step) = step {
                phase.insert("step_rt_ms".to_owned(), json!(step));
            }
            if let Some(tess) = tess {
                phase.insert("tess_ms".to_owned(), json!(tess));
            }
            if let Some(gwn) = gwn {
                phase.insert("gwn_ms".to_owned(), json!(gwn));
            }
            value["phase_ms"] = Value::Object(phase);
        }
        value
    }

    #[test]
    fn diff_report_lists_failure_triage_for_head_failures() {
        let base = json!({
            "cases": [{"id": "a/old", "outcome": "pass", "duration": {"secs": 0, "nanos": 10_000_000}}],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [
                {"id": "a/old", "outcome": "fail", "detail": "invalid output shell for `or`: no boundary shells", "duration": {"secs": 0, "nanos": 10_000_000}},
                {"id": "a/inv", "outcome": "fail", "detail": "its STEP's solid is inside out", "duration": {"secs": 0, "nanos": 10_000_000}},
                {"id": "a/zero", "outcome": "fail", "detail": "STEP reload measurement audit failed", "zero_area_face_count": 4, "duration": {"secs": 0, "nanos": 10_000_000}},
                {"id": "a/panic", "outcome": "fail", "detail": "[ORACLE_PANIC] tolerance must be no less than 1e-6", "duration": {"secs": 0, "nanos": 10_000_000}}
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert!(report.markdown.contains("## Failure Triage"));
        assert!(
            report
                .markdown
                .contains("| `a/old` | `BOOLEAN_NO_BOUNDARY` |")
        );
        assert!(report.markdown.contains("| `a/inv` | `STEP_INVERTED` |"));
        assert!(
            report
                .markdown
                .contains("| `a/zero` | `DEGENERATE_AXIS_FACE` |")
        );
        assert!(report.markdown.contains("| `a/panic` | `ORACLE_PANIC` |"));
    }

    #[test]
    fn diff_report_flags_severe_perf_regression() {
        let base = json!({
            "cases": [case("a/slow", 20), case("a/fast", 10)],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [case("a/slow", 80), case("a/fast", 20)],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert_eq!(report.severe_perf_regressions, 1);
        assert_eq!(
            report.suspected_perf,
            vec![SeverePerfRegression {
                id: "a/slow".to_owned(),
                base_ms: 20.0,
                new_ms: 80.0,
            }]
        );
        assert!(
            report
                .markdown
                .contains("| `a/slow` | 20.0 | 80.0 | +60.0 | 4.00x | ? |")
        );
        assert!(
            report
                .markdown
                .contains("| `other` | 1 | 4.00x | +60.0 | n/a |")
        );
        assert!(
            !report
                .markdown
                .contains("| `a/fast` | 10.0 | 20.0 | +10.0 | 2.00x |")
        );
        assert!(
            report
                .markdown
                .contains("## Severe Perf Regression (>2.5x and >25.0 ms)")
        );
    }

    #[test]
    fn normalizes_error_prefixes_and_groups_failures_by_signature() {
        let left = "brep410 l-block: STEP reload measurement audit failed at relative tolerance 1e-6 (volume=1448.000001, area=2970.0)";
        let right = "brep410 l-block: STEP reload measurement audit failed at relative tolerance 1e-6 (volume=1450.123456, area=3000.0)";
        let left_prefix = normalize_error_prefix(left);
        let right_prefix = normalize_error_prefix(right);
        assert_eq!(left_prefix, right_prefix);
        assert_eq!(left_prefix, "measurement audit step reload failed");
        let numeric_left =
            normalize_error_prefix("mystery failure at vertex_0006 with 12.500 units");
        let numeric_right =
            normalize_error_prefix("mystery failure at vertex_0042 with 99.125 units");
        assert_eq!(numeric_left, numeric_right);
        assert!(numeric_left.contains("<n>"));
        assert_eq!(failing_stage(left), "step-reload");
        let base = json!({"cases": [], "oracles": [], "ssi_corpus": []});
        let head = json!({
            "cases": [
                {"id": "h/one", "outcome": "fail", "detail": left, "duration": {"secs": 0, "nanos": 50_000_000}},
                {"id": "h/two", "outcome": "fail", "detail": right, "duration": {"secs": 0, "nanos": 10_000_000}},
                {"id": "h/three", "outcome": "fail", "detail": "invalid output shell for `and`: no boundary shells", "duration": {"secs": 0, "nanos": 5_000_000}}
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert_eq!(report.new_failure_signatures, 2);
        assert!(report.markdown.contains("## Failure Clusters"));
        assert!(report.markdown.contains("`h/two` (10.0 ms)"));
        assert!(report.markdown.contains("`BOOLEAN_NO_BOUNDARY`"));
        let clusters = collect_failure_clusters(&case_map(&head));
        let step_cluster = clusters
            .iter()
            .find(|(signature, _)| signature.stage == "step-reload")
            .expect("step-reload cluster");
        assert_eq!(step_cluster.1.count, 2);
        assert_eq!(step_cluster.1.representative, "h/two");
    }

    #[test]
    fn flags_new_failure_signatures_absent_from_baseline() {
        let base = json!({
            "cases": [
                {"id": "g/old", "outcome": "fail", "detail": "invalid output shell for `and`: no boundary shells", "duration": {"secs": 0, "nanos": 1_000_000}}
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [
                {"id": "g/old", "outcome": "fail", "detail": "invalid output shell for `and`: no boundary shells", "duration": {"secs": 0, "nanos": 1_000_000}},
                {"id": "g/new", "outcome": "fail", "detail": "STEP reload measurement audit failed at relative tolerance 1e-6 (volume=12.3, area=45.6)", "duration": {"secs": 0, "nanos": 2_000_000}}
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert_eq!(report.new_failure_signatures, 1);
        assert!(report.markdown.contains(
            "**NEW_SIGNATURE: 1 new failure root-cause signature(s) absent from baseline.**"
        ));
        assert!(
            report
                .markdown
                .contains("| `NEW_SIGNATURE` | `UNCLASSIFIED` | `step-reload` |")
        );
        let head_two = json!({
            "cases": [head["cases"][0].clone()],
            "oracles": [],
            "ssi_corpus": []
        });
        let no_new = build_diff_report(&base, &head_two);
        assert_eq!(no_new.new_failure_signatures, 0);
        assert!(no_new.markdown.contains("_NEW_SIGNATURE: (none)_"));
    }

    fn case_map(root: &Value) -> BTreeMap<String, CaseSnapshot> {
        let mut map = BTreeMap::new();
        collect_outcomes(root, &mut map, &mut BTreeMap::new(), &mut BTreeMap::new());
        map
    }
    #[test]
    fn diff_report_summarizes_peak_rss() {
        let base = json!({
            "cases": [{
                "id": "a/rss",
                "outcome": "pass",
                "duration": {"secs": 1, "nanos": 0},
                "peak_rss_mb": 100.0
            }],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [{
                "id": "a/rss",
                "outcome": "pass",
                "duration": {"secs": 1, "nanos": 0},
                "peak_rss_mb": 180.0
            }],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert!(report.markdown.contains("## Peak RSS"));
        assert!(report.markdown.contains("Peak RSS: 1 case(s) compared"));
        assert!(
            report
                .markdown
                .contains("| `a/rss` | 100.0 | 180.0 | +80.0 | 1.80x |")
        );

        let legacy = json!({
            "cases": [{
                "id": "a/rss",
                "outcome": "pass",
                "duration": {"secs": 1, "nanos": 0}
            }],
            "oracles": [],
            "ssi_corpus": []
        });
        let legacy_report = build_diff_report(&legacy, &head);
        assert!(
            legacy_report
                .markdown
                .contains("baseline lacks peak_rss_mb")
        );
    }

    #[test]
    fn diff_report_renders_paper_scorecard_with_legacy_baseline() {
        let base = json!({
            "cases": [{
                "id": "i/brep410_steinmetz_union",
                "outcome": "fail",
                "detail": "invalid output shell",
                "duration": {"secs": 0, "nanos": 10_000_000}
            }],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [
                {
                    "id": "i/brep410_steinmetz_union",
                    "outcome": "pass",
                    "detail": "",
                    "duration": {"secs": 0, "nanos": 10_000_000}
                },
                {
                    "id": "paper/paper1_inclusion_exclusion_curved",
                    "outcome": "fail",
                    "detail": "[SILENT_WRONG_BOUNDARY] bad boundary",
                    "duration": {"secs": 0, "nanos": 20_000_000},
                    "peak_rss_mb": 64.0
                }
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert!(report.markdown.contains("## Paper Readiness Scorecard"));
        assert!(report.markdown.contains(
            "| Paper 1 (Hybrid Boolean) | 1/2 | 1 | 0 | 0 | 15.0 | 64.0 MiB | +1 (+1 new) |"
        ));
        let section = report
            .markdown
            .split("## Paper Readiness Scorecard")
            .nth(1)
            .unwrap_or("")
            .split("## Fixed")
            .next()
            .unwrap_or("")
            .lines()
            .filter(|line| line.starts_with("| Paper ") && !line.starts_with("| Paper |"))
            .count();
        assert_eq!(section, 4);
        assert!(report.markdown.contains("## Stage 2 Readiness Scorecard"));
        assert!(report.markdown.contains(
            "| 2A.1 Analytic Primitives | 0/1 | 1 | 0 | 0 | 20.0 | 64.0 MiB | N/A (+1 new) |"
        ));

        let empty_base = json!({"cases": [], "oracles": [], "ssi_corpus": []});
        let legacy_report = build_diff_report(&empty_base, &head);
        assert!(legacy_report.markdown.contains(
            "| Paper 1 (Hybrid Boolean) | 1/2 | 1 | 0 | 0 | 15.0 | 64.0 MiB | N/A (+2 new) |"
        ));
        assert!(
            legacy_report
                .markdown
                .contains("| Paper 2 (NURBS SSI) | 0/0 | 0 | 0 | 0 | N/A | N/A | N/A |")
        );
    }

    #[test]
    fn fixed_and_failed_cases_are_excluded_from_perf_deltas() {
        let base = json!({
            "cases": [
                {
                    "id": "i/fixed",
                    "outcome": "fail",
                    "detail": "invalid output shell",
                    "duration": {"secs": 0, "nanos": 20_000_000}
                },
                {
                    "id": "i/regressed",
                    "outcome": "pass",
                    "duration": {"secs": 0, "nanos": 20_000_000}
                }
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let head = json!({
            "cases": [
                {
                    "id": "i/fixed",
                    "outcome": "pass",
                    "duration": {"secs": 0, "nanos": 80_000_000}
                },
                {
                    "id": "i/regressed",
                    "outcome": "fail",
                    "detail": "invalid output shell",
                    "duration": {"secs": 0, "nanos": 80_000_000}
                }
            ],
            "oracles": [],
            "ssi_corpus": []
        });
        let report = build_diff_report(&base, &head);
        assert_eq!(report.severe_perf_regressions, 0);
        assert!(report.suspected_perf.is_empty());
        assert!(!report.markdown.contains("| `i/fixed` | 20.0 | 80.0 |"));
        assert!(!report.markdown.contains("| `i/regressed` | 20.0 | 80.0 |"));
    }
}

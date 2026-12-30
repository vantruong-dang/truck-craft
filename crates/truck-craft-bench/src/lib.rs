//! Baseline and regression benchmark harness for `truck-craft`.
//!
//! The harness groups cases into eleven suites:
//!
//! - `A` -- coplanar and small-hole regressions.
//! - `B` -- analytic and curved SSI cases.
//! - `C` -- stress and near-miss cases.
//! - `D` -- STEP round-trip, determinism and fail-closed gates.
//! - `E` -- chained Boolean stability.
//! - `F` -- deterministic perturbation fuzzing.
//! - `G` -- real-world STEP ingestion.
//! - `H` -- multi-edge fillet, shelling/thickening and scale stress.
//! - `I` -- research-derived NURBS overlap and curved Boolean probes.
//! - `M` -- MassingCraft architectural massing cases.
//! - `K` -- multi-stage acid tests and tangent-contact probes across one body.
//! - `paper` -- specification-driven Paper 1--4 red-team suites.
//! - `gen` -- generalization torture matrices (seam, chaining, metamorphic, holdout, STEP fidelity, compute budget).
//!
//! Every case returns `Ok(())` only after the `Ok` result has passed the
//! invariant checks in [`check::assert_valid_solid`] and the expected volume
//! or round-trip gate.

#![forbid(unsafe_code)]

mod brep_measure;
pub mod cases;
pub mod check;
mod confirm;
mod diff;

#[cfg(test)]
mod metamorphic;
pub mod scorecard;
mod shelling_audit;
mod ssi_corpus;
mod ssi_nurbs;
mod step_load;
pub mod vertex_audit;

pub use confirm::{
    CONFIRM_REPEATS, PerfConfirmation, confirm_report_suspects, confirmation_markdown,
};
pub use diff::{DiffReport, SeverePerfRegression, diff_files, diff_files_report};
pub use scorecard::{
    GeneralizationAxis, GeneralizationScorecardRow, Paper, PriorityBugEntry, ScorecardCase,
    ScorecardRow, Stage2Axis, Stage2ScorecardRow, detail_si_positive,
    generalization_scorecard_rows, generalization_tags, is_ram_bloat_case, paper_tags,
    priority_bug_queue, render_generalization_details, render_generalization_scorecard,
    render_priority_bug_queue, render_ram_bloat_warnings, render_scorecard,
    render_stage2_scorecard, scorecard_cases, scorecard_rows, stage2_scorecard_rows, stage2_tags,
};

/// Single-case peak RSS threshold above which `RAM_BLOAT` warnings are emitted.
pub const RAM_BLOAT_THRESHOLD_MB: f64 = 150.0;

/// One named breakdown row inside a generalization matrix, such as a holdout
/// family or an individual metamorphic operator / chain stage.
#[derive(Clone, Debug, Default, PartialEq, Serialize, serde::Deserialize)]
pub struct GeneralizationCounter {
    /// Stable row or probe-family label.
    pub name: String,
    /// Probes verified as `Ok` (accepted and analytically sound).
    pub ok: u32,
    /// Probes that failed closed with an explicit clean `Err`.
    pub fail_closed: u32,
    /// Probes that returned `Ok` but violated a contract, or a hardcode bug.
    pub bug: u32,
    /// Optional per-row peak RSS in MiB, for isolated operator measurements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_rss_mb: Option<f64>,
    /// Human-readable stage/outcome trace.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

/// Public vs holdout pass counts and Ok/Fail-Closed/Bug breakdown recorded by
/// the generalization matrices.
#[derive(Clone, Debug, Default, PartialEq, Serialize, serde::Deserialize)]
pub struct GeneralizationSplit {
    /// Public-seed probes verified as `Ok` (fail-closed refusals excluded).
    pub public_pass: u32,
    /// Public-seed probes attempted.
    pub public_total: u32,
    /// Holdout-seed probes verified as `Ok` (fail-closed refusals excluded).
    pub holdout_pass: u32,
    /// Holdout-seed probes attempted.
    pub holdout_total: u32,
    /// Matrix-level verified `Ok` count.
    #[serde(default)]
    pub ok: u32,
    /// Matrix-level clean fail-closed `Err` count.
    #[serde(default)]
    pub fail_closed: u32,
    /// Matrix-level bug count (accepted invalid result or non-general hardcode).
    #[serde(default)]
    pub bug: u32,
    /// Named per-family / per-operator / per-chain breakdown rows.
    #[serde(default)]
    pub details: Vec<GeneralizationCounter>,
}

use serde::Serialize;
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};
use truck_craft_verify::MinimizedRepro;

#[cfg(all(feature = "external-oracles", not(target_arch = "wasm32")))]
mod oracle;

/// The benchmark suites.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Suite {
    /// Coplanar, flush-face and small-hole regressions.
    A,
    /// Analytic and curved surface intersections.
    B,
    /// Stress, near-miss and timing regressions.
    C,
    /// STEP round-trip, determinism and fail-closed gates.
    D,
    /// Chained Boolean operations and sliver sensitivity.
    E,
    /// Seeded geometry perturbation cases.
    F,
    /// Real-world STEP ingestion cases.
    G,
    /// Multi-edge fillet, shelling/thickening and scale stress cases.
    H,
    /// Research-derived NURBS overlap and curved Boolean probes.
    I,
    /// MassingCraft architectural massing cases.
    M,
    /// Multi-stage acid tests over one body.
    K,
    /// Parameterized public and holdout family matrix.
    Matrix,
    /// Specification-driven Paper 1--4 red-team suites.
    Paper,
    /// Generalization torture matrices for seam, chaining, holdout and STEP fidelity.
    Generalization,
    /// Stage 2 offset/shell/fillet specification contracts.
    Stage2,
}

impl Suite {
    /// Stable label used by the report and the command line filter.
    pub const fn label(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
            Self::E => "E",
            Self::F => "F",
            Self::G => "G",
            Self::H => "H",
            Self::I => "I",
            Self::M => "M",
            Self::K => "K",
            Self::Matrix => "matrix",
            Self::Paper => "paper",
            Self::Generalization => "gen",
            Self::Stage2 => "stage2",
        }
    }

    /// Human-readable suite name.
    pub const fn title(self) -> &'static str {
        match self {
            Self::A => "Coplanar and small-hole regressions",
            Self::B => "Analytic and curved SSI",
            Self::C => "Stress and near-miss",
            Self::D => "STEP round-trip and fail-closed",
            Self::E => "Chained Boolean stability",
            Self::F => "Deterministic perturbation fuzzing",
            Self::G => "Real-world STEP ingestion",
            Self::H => "Multi-edge fillet, shelling/thickening and scale stress",
            Self::I => "Research adversarial NURBS and curved Boolean probes",
            Self::M => "MassingCraft architectural massing",
            Self::K => "Multi-stage acid tests",
            Self::Matrix => "Parameterized family matrix",
            Self::Paper => "Specification-driven paper suites",
            Self::Generalization => "Generalization torture matrices",
            Self::Stage2 => "Stage 2 offset, shell and fillet contracts",
        }
    }

    /// Parses a suite label such as `A` or `a`.
    pub fn parse(label: &str) -> Option<Self> {
        match label.trim().to_ascii_uppercase().as_str() {
            "A" => Some(Self::A),
            "B" => Some(Self::B),
            "C" => Some(Self::C),
            "D" => Some(Self::D),
            "E" => Some(Self::E),
            "F" => Some(Self::F),
            "G" => Some(Self::G),
            "H" => Some(Self::H),
            "I" => Some(Self::I),
            "M" => Some(Self::M),
            "K" => Some(Self::K),
            "MATRIX" => Some(Self::Matrix),
            "PAPER" => Some(Self::Paper),
            "GEN" | "GENERALIZATION" => Some(Self::Generalization),
            "STAGE2" => Some(Self::Stage2),
            _ => None,
        }
    }
}

/// One benchmark case.
#[derive(Clone, Copy, Debug)]
pub struct BenchCase {
    /// Stable identifier such as `a/coplanar_stack_equal`.
    pub id: &'static str,
    /// Suite the case belongs to.
    pub suite: Suite,
    /// Short description of the scenario.
    pub description: &'static str,
    /// Case body.
    pub run: fn() -> Result<(), String>,
}

/// Result of running one case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The case passed all checks.
    Pass,
    /// The case returned an error or violated an invariant.
    Fail,
    /// The case needs an external corpus or implementation not present yet.
    Skip,
}

/// Optional wall-clock phase breakdown for one benchmark case.
///
/// Every field records only a phase that actually executed on the case worker
/// thread; missing phases stay `None` so old reports remain readable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, serde::Deserialize)]
pub struct PhaseTimings {
    /// Constructing the input solids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_ms: Option<f64>,
    /// Boolean operations (`and`, `or`, `difference`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boolean_ms: Option<f64>,
    /// STEP export and clean re-import.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_rt_ms: Option<f64>,
    /// Tessellation and triangulation for audits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tess_ms: Option<f64>,
    /// Antipodal generalized-winding-number probes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gwn_ms: Option<f64>,
}

/// Recorded result for one case.
#[derive(Clone, Debug, Serialize)]
pub struct CaseRecord {
    /// Stable case id.
    pub id: &'static str,
    /// Suite the case belongs to.
    pub suite: Suite,
    /// Short description of the scenario.
    pub description: &'static str,
    /// Case outcome.
    pub outcome: Outcome,
    /// Failure message or skip reason; empty on success.
    pub detail: String,
    /// Wall-clock time spent in the case body.
    pub duration: Duration,
    /// Number of B-Rep faces on the audited output solid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_face_count: Option<usize>,
    /// Number of tessellation triangles on the audited output solid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_triangle_count: Option<usize>,
    /// Number of faces with a zero-area or zero-region boundary loop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_area_face_count: Option<usize>,
    /// Optional per-phase timing breakdown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_ms: Option<PhaseTimings>,
    /// Peak resident set size of the case worker in MiB, when supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_rss_mb: Option<f64>,
    /// Bounded auto-minimized reproducer for a failing matrix probe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimized_repro: Option<MinimizedRepro>,
    /// Public/holdout split recorded by generalization matrices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generalization: Option<GeneralizationSplit>,
}

/// Peak resident set size of an arbitrary live process in MiB.
#[cfg(not(target_arch = "wasm32"))]
pub fn process_peak_rss_mb(pid: u32) -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let mut parts = rest.split_whitespace();
                let value = parts.next()?.parse::<f64>().ok()?;
                let scale = match parts.next().unwrap_or("kB") {
                    "MB" | "mB" => 1.0,
                    _ => 1.0 / 1024.0,
                };
                let megabytes = value * scale;
                return (megabytes.is_finite() && megabytes > 0.0).then_some(megabytes);
            }
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
        let script = format!("(Get-Process -Id {pid}).PeakWorkingSet64");
        let output = Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let bytes = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<f64>()
            .ok()?;
        if !(bytes.is_finite() && bytes > 0.0) {
            return None;
        }
        let megabytes = bytes / (1024.0 * 1024.0);
        (megabytes.is_finite() && megabytes > 0.0).then_some(megabytes)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = pid;
        None
    }
}

/// Peak resident set size of the current process in MiB when the platform
/// exposes it (`/proc/self/status` `VmHWM` on Linux, PowerShell
/// `PeakWorkingSet64` on Windows, otherwise `None`).
pub fn peak_rss_mb() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let mut parts = rest.split_whitespace();
                let value = parts.next()?.parse::<f64>().ok()?;
                let scale = match parts.next().unwrap_or("kB") {
                    "MB" | "mB" => 1.0,
                    _ => 1.0 / 1024.0,
                };
                let megabytes = value * scale;
                return (megabytes.is_finite() && megabytes > 0.0).then_some(megabytes);
            }
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
        // Windows PeakWorkingSet64 is a per-process lifetime high-water mark;
        // only query it in a fresh isolated worker so a light case cannot
        // inherit a previous heavy case's peak.
        std::env::var_os("TRUCK_CRAFT_ISOLATE_RSS")?;
        let pid = std::process::id();
        let script = format!("(Get-Process -Id {pid}).PeakWorkingSet64");
        let output = Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let bytes = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<f64>()
            .ok()?;
        if !(bytes.is_finite() && bytes > 0.0) {
            return None;
        }
        let megabytes = bytes / (1024.0 * 1024.0);
        (megabytes.is_finite() && megabytes > 0.0).then_some(megabytes)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Result of one optional external oracle invocation.
#[derive(Clone, Debug, Serialize)]
pub struct OracleRecord {
    /// Oracle name.
    pub oracle: String,
    /// Input STEP file, when one was supplied.
    pub input: Option<String>,
    /// `pass`, `fail`, or `skip`.
    pub outcome: String,
    /// Measurement or reason.
    pub detail: String,
    /// Measured mesh volume, when available.
    pub volume: Option<f64>,
    /// Watertightness reported by a B-Rep oracle, when available.
    pub watertight: Option<bool>,
}

/// Full machine-readable benchmark output.
#[derive(Clone, Debug, Serialize)]
pub struct JsonReport<'a> {
    /// Individual benchmark cases, sorted by case ID.
    pub cases: &'a [CaseRecord],
    /// Optional external oracle results.
    pub oracles: &'a [OracleRecord],
    /// Direct analytic SSI comparisons against the fetched corpus, when requested.
    pub ssi_corpus: &'a [SsiCaseRecord],
    /// Real bugs ordered by builder priority, excluding clean fail-closed refusals.
    pub priority_bug_queue: Vec<PriorityBugEntry>,
}

/// One direct analytic SSI comparison against an upstream corpus case.
#[derive(Clone, Debug, Serialize)]
pub struct SsiCaseRecord {
    /// Corpus case identifier.
    pub id: String,
    /// Surface family used for grouping.
    pub family: String,
    /// `pass`, `fail`, or `skip`.
    pub outcome: String,
    /// Expected closed/open branch count.
    pub expected_branches: usize,
    /// Branch count returned by the analytic API.
    pub actual_branches: usize,
    /// Maximum nearest-sample distance from corpus truth to analytic samples.
    pub max_truth_deviation: Option<f64>,
    /// Corpus coverage tolerance.
    pub coverage_tolerance: Option<f64>,
    /// Maximum 3D disagreement between paired surface evaluations at SSI UV samples.
    pub max_pcurve_gap: Option<f64>,
    /// Explanation or unsupported geometry reason.
    pub detail: String,
}

/// All registered cases in deterministic order.
pub fn all_cases() -> Vec<BenchCase> {
    let mut cases = Vec::new();
    cases.extend(cases::suite_a::cases());
    cases.extend(cases::suite_b::cases());
    cases.extend(cases::suite_c::cases());
    cases.extend(cases::suite_d::cases());
    cases.extend(cases::suite_e::cases());
    cases.extend(cases::suite_f::cases());
    cases.extend(cases::suite_g::cases());
    cases.extend(cases::suite_h::cases());
    cases.extend(cases::suite_i::cases());
    cases.extend(cases::suite_m::cases());
    cases.extend(cases::suite_k::cases());
    cases.extend(cases::suite_matrix::cases());
    cases.extend(cases::suite_paper::cases());
    cases.extend(cases::suite_generalization::cases());
    cases.extend(cases::suite_stage2::cases());
    cases
}

/// Runs the selected suites and returns one record per case.
pub fn run_suites(suites: &[Suite]) -> Vec<CaseRecord> {
    let selected: Vec<_> = all_cases()
        .into_iter()
        .filter(|case| suites.contains(&case.suite))
        .collect();
    #[cfg(not(target_arch = "wasm32"))]
    let mut records: Vec<_> = {
        use rayon::prelude::*;
        selected.par_iter().map(run_case).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let mut records: Vec<_> = selected.iter().map(run_case).collect();
    records.sort_by_key(|record| record.id);
    records
}

/// Default per-case hard timeout for isolated workers.
///
/// Release builds enforce 30 seconds for `--generalization-gate` and
/// `--isolate-rss`; debug builds keep the longer 180-second budget.
pub fn default_case_timeout(isolate_rss: bool, generalization_gate: bool) -> Duration {
    if cfg!(not(debug_assertions)) && (isolate_rss || generalization_gate) {
        Duration::from_secs(30)
    } else {
        Duration::from_secs(180)
    }
}

fn run_cases_isolated(
    cases: Vec<BenchCase>,
    isolate_rss: bool,
    timeout: Duration,
) -> Vec<CaseRecord> {
    #[cfg(not(target_arch = "wasm32"))]
    let mut records: Vec<_> = {
        use rayon::prelude::*;
        cases
            .par_iter()
            .map(|case| run_case_isolated(case, isolate_rss, timeout))
            .collect()
    };
    #[cfg(target_arch = "wasm32")]
    let mut records: Vec<_> = {
        let _ = (isolate_rss, timeout);
        cases.iter().map(run_case).collect()
    };
    records.sort_by_key(|record| record.id);
    records
}

/// Runs native cases in child processes so panics and hung operations are isolated.
pub fn run_suites_isolated(suites: &[Suite]) -> Vec<CaseRecord> {
    run_suites_isolated_with_rss(suites, false)
}

/// Like [`run_suites_isolated`], optionally reading per-worker peak RSS once
/// before each isolated worker exits.
pub fn run_suites_isolated_with_rss(suites: &[Suite], isolate_rss: bool) -> Vec<CaseRecord> {
    run_suites_isolated_with_rss_timeout(
        suites,
        isolate_rss,
        default_case_timeout(isolate_rss, false),
    )
}

/// Like [`run_suites_isolated_with_rss`], with an explicit per-worker timeout.
pub fn run_suites_isolated_with_rss_timeout(
    suites: &[Suite],
    isolate_rss: bool,
    timeout: Duration,
) -> Vec<CaseRecord> {
    let cases = all_cases()
        .into_iter()
        .filter(|case| suites.contains(&case.suite))
        .collect();
    run_cases_isolated(cases, isolate_rss, timeout)
}

/// Hotspot cases selected by the fast `--paper-gate` command.
pub const PAPER_GATE_HOTSPOT_IDS: &[&str] = &[
    "m/scale_rigid_invariance",
    "m/step_roundtrip_two_pass_revolved",
    "i/brep410_steinmetz_union",
    "i/brep410_aslant_drill_turn90",
    "i/small_cylinder_raised_a_hundredth_common",
    "matrix/shell_offset_boundaries",
];

/// Cases selected by `--paper-gate`: the paper suite plus named hotspots.
pub fn paper_gate_cases() -> Vec<BenchCase> {
    let mut cases: Vec<_> = all_cases()
        .into_iter()
        .filter(|case| case.suite == Suite::Paper || PAPER_GATE_HOTSPOT_IDS.contains(&case.id))
        .collect();
    cases.sort_by_key(|case| case.id);
    cases
}

/// Runs the `--paper-gate` selection with isolated case workers.
pub fn run_paper_gate_isolated() -> Vec<CaseRecord> {
    run_cases_isolated(
        paper_gate_cases(),
        false,
        default_case_timeout(false, false),
    )
}

/// Cases selected by `--stage2-gate`: Stage 2 contracts plus Stage 2 matrix and
/// suite H hotspots.
pub fn stage2_gate_cases() -> Vec<BenchCase> {
    let mut cases: Vec<_> = all_cases()
        .into_iter()
        .filter(|case| {
            case.suite == Suite::Stage2
                || case.id.starts_with("matrix/shell_")
                || case.id.starts_with("matrix/fillet_")
                || case.id.starts_with("h/shell")
                || case.id.starts_with("h/fillet")
        })
        .collect();
    cases.sort_by_key(|case| case.id);
    cases
}

/// Runs the `--stage2-gate` selection with isolated case workers.
pub fn run_stage2_gate_isolated() -> Vec<CaseRecord> {
    run_cases_isolated(
        stage2_gate_cases(),
        false,
        default_case_timeout(false, false),
    )
}

/// Cases selected by `--generalization-gate`: the ten `gen/*` matrices plus stress cases.
pub fn generalization_gate_cases() -> Vec<BenchCase> {
    let mut cases: Vec<BenchCase> = all_cases()
        .into_iter()
        .filter(|case| case.suite == Suite::Generalization)
        .collect();
    cases.sort_by_key(|case| case.id);
    cases
}

// INVARIANT (WHY): Generalization workers spawn inner Rayon meshing pools, so
// launching several workers at once oversubscribes the machine and pushes
// near-30s cases such as periodic seam torture, holdout sweeps and long-chain
// drift past the hard watchdog budget; running the outer worker pool one case
// at a time keeps every isolated case within its 30s timeout.
// Guarded by `--generalization-gate --case-timeout-secs 30` gate runs.
#[cfg(not(target_arch = "wasm32"))]
const GENERALIZATION_WORKERS: usize = 3;

#[cfg(not(target_arch = "wasm32"))]
fn run_cases_isolated_bounded(
    cases: Vec<BenchCase>,
    isolate_rss: bool,
    timeout: Duration,
    workers: usize,
) -> Vec<CaseRecord> {
    use rayon::prelude::*;
    let run = || {
        cases
            .par_iter()
            .map(|case| run_case_isolated(case, isolate_rss, timeout))
            .collect::<Vec<_>>()
    };
    let mut records = match rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()
    {
        Ok(pool) => pool.install(run),
        Err(_) => run(),
    };
    records.sort_by_key(|record| record.id);
    records
}

/// Runs the `--generalization-gate` selection with isolated case workers
/// under a bounded worker pool to avoid inner Rayon oversubscription.
pub fn run_generalization_gate_isolated() -> Vec<CaseRecord> {
    let cases = generalization_gate_cases();
    let timeout = default_case_timeout(true, true);
    #[cfg(not(target_arch = "wasm32"))]
    {
        run_cases_isolated_bounded(cases, true, timeout, GENERALIZATION_WORKERS)
    }
    #[cfg(target_arch = "wasm32")]
    {
        run_cases_isolated(cases, true, timeout)
    }
}

/// Cases selected by the fast `--semantics-gate`: the 6x6 surface-pair
/// semantics matrix only.
// INVARIANT (WHY): The semantics gate must run exactly one isolated matrix
// case so a core fix is validated in seconds without running the whole suite.
// Guarded by `--semantics-gate` gate runs.
pub fn semantics_gate_cases() -> Vec<BenchCase> {
    all_cases()
        .into_iter()
        .filter(|case| case.id == "gen/surface_pair_semantics_matrix")
        .collect()
}

/// Runs the `--semantics-gate` selection with one isolated 30s worker and
/// per-worker peak RSS measurement.
// INVARIANT (WHY): The matrix must run under the hard 30s watchdog and report
// `RAM_BLOAT` above 150 MiB, matching the generalization gate isolation rules.
// Guarded by `--semantics-gate` gate runs.
pub fn run_semantics_gate_isolated() -> Vec<CaseRecord> {
    run_cases_isolated(semantics_gate_cases(), true, Duration::from_secs(30))
}

/// Runs the union of the requested gate selections with isolated workers.
pub fn run_gates_isolated(paper: bool, stage2: bool, generalization: bool) -> Vec<CaseRecord> {
    run_gates_isolated_with_rss(paper, stage2, generalization, generalization)
}

/// Like [`run_gates_isolated`], with an explicit per-worker RSS isolation flag.
pub fn run_gates_isolated_with_rss(
    paper: bool,
    stage2: bool,
    generalization: bool,
    isolate_rss: bool,
) -> Vec<CaseRecord> {
    run_gates_isolated_with_rss_timeout(
        paper,
        stage2,
        generalization,
        isolate_rss,
        default_case_timeout(isolate_rss, generalization),
    )
}

/// Like [`run_gates_isolated_with_rss`], with an explicit per-worker timeout.
pub fn run_gates_isolated_with_rss_timeout(
    paper: bool,
    stage2: bool,
    generalization: bool,
    isolate_rss: bool,
    timeout: Duration,
) -> Vec<CaseRecord> {
    let mut ids = std::collections::BTreeSet::new();
    let mut cases = Vec::new();
    if paper {
        for case in paper_gate_cases() {
            if ids.insert(case.id) {
                cases.push(case);
            }
        }
    }
    if stage2 {
        for case in stage2_gate_cases() {
            if ids.insert(case.id) {
                cases.push(case);
            }
        }
    }
    if generalization {
        for case in generalization_gate_cases() {
            if ids.insert(case.id) {
                cases.push(case);
            }
        }
    }
    cases.sort_by_key(|case| case.id);
    if !paper && !stage2 && generalization {
        #[cfg(not(target_arch = "wasm32"))]
        {
            return run_cases_isolated_bounded(cases, isolate_rss, timeout, GENERALIZATION_WORKERS);
        }
    }
    run_cases_isolated(cases, isolate_rss, timeout)
}

/// Canary cases selected for the pre-push smoke gate.
pub const CANARY_IDS: &[&str] = &[
    "g/abc_0006_boolean_cut",
    "k/acid_loft_cut_recut",
    "c/near_miss_overlap_1e4",
    "a/coplanar_gap_2e16",
    "d/repeat_union_determinism",
    "i/v011_boxes_common",
    "i/v011_boxes_cut",
    "i/v011_boxes_union",
    "i/v011_hemisphere",
    "i/v011_half_torus",
    "i/v011_cone_frustum",
    "i/v011_box_minus_through_cylinder",
    "i/v011_acid6_sphere_r500",
    "i/v011_acid7_revolved_cone",
    "h/fillet_box_3edge_unequal_3_5_8",
    "h/shelling_nurbs_curved",
    "m/cut_spherical_dome_roof",
    "c/cylinder_cross_seam",
    "i/curved_grid_boolean_stress",
];

/// Per-case wall-clock budget of the canary smoke gate.
#[cfg(not(target_arch = "wasm32"))]
pub const CANARY_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum concurrent canary workers so heavy cases keep whole cores.
#[cfg(not(target_arch = "wasm32"))]
const CANARY_WORKERS: usize = 8;

/// All cases selected by `--canary`, in canonical order.
pub fn canary_cases() -> Vec<BenchCase> {
    let mut cases: Vec<_> = all_cases()
        .into_iter()
        .filter(|case| CANARY_IDS.contains(&case.id))
        .collect();
    cases.sort_by_key(|case| case.id);
    cases
}

/// Runs the canary smoke gate in parallel with a tight per-case timeout.
pub fn run_canary_isolated() -> Vec<CaseRecord> {
    #[cfg(not(target_arch = "wasm32"))]
    let mut records: Vec<_> = {
        use rayon::prelude::*;
        let cases = canary_cases();
        match rayon::ThreadPoolBuilder::new()
            .num_threads(CANARY_WORKERS)
            .build()
        {
            Ok(pool) => pool.install(|| {
                cases
                    .par_iter()
                    .map(|case| run_case_isolated_with_timeout(case, CANARY_TIMEOUT, false))
                    .collect()
            }),
            Err(_) => cases
                .iter()
                .map(|case| run_case_isolated_with_timeout(case, CANARY_TIMEOUT, false))
                .collect(),
        }
    };
    #[cfg(target_arch = "wasm32")]
    let mut records: Vec<_> = canary_cases().iter().map(run_case).collect();
    records.sort_by_key(|record| record.id);
    records
}

/// Tags a failed detail string with its structured triage label.
pub fn triage_detail(
    outcome: Outcome,
    detail: String,
    zero_area_face_count: Option<usize>,
) -> String {
    if outcome == Outcome::Fail {
        let triage = truck_craft_verify::FailureTriage::classify(&detail, zero_area_face_count);
        triage.tag_detail(&detail)
    } else {
        detail
    }
}

/// Runs one case by stable identifier for the subprocess worker entry point.
pub fn run_case_by_id(id: &str) -> Option<CaseRecord> {
    all_cases()
        .into_iter()
        .find(|case| case.id == id)
        .map(|case| run_case(&case))
}

fn run_case(case: &BenchCase) -> CaseRecord {
    check::reset_case_metrics();
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(case.run))
        .unwrap_or_else(|payload| Err(format!("case panicked: {}", panic_detail(payload))));
    let metrics = check::take_case_metrics();
    let phases = check::take_case_phases();
    let mut minimized_repro = check::take_minimized_repro();
    let generalization = check::take_generalization_split();
    let duration = started.elapsed();
    let peak_rss_mb = peak_rss_mb();
    if peak_rss_mb.is_some_and(|peak| peak >= RAM_BLOAT_THRESHOLD_MB) && minimized_repro.is_none() {
        minimized_repro = Some(MinimizedRepro {
            parameter: case.id.to_owned(),
            seed: 0,
            signature: "RAM_BLOAT".to_owned(),
            steps: 1,
        });
    }
    let (outcome, detail) = classify(result);
    let detail = triage_detail(
        outcome,
        detail,
        metrics.map(|metrics| metrics.zero_area_face_count),
    );
    CaseRecord {
        id: case.id,
        suite: case.suite,
        description: case.description,
        outcome,
        detail,
        duration,
        output_face_count: metrics.map(|metrics| metrics.output_face_count),
        output_triangle_count: metrics.and_then(|metrics| metrics.output_triangle_count),
        zero_area_face_count: metrics.map(|metrics| metrics.zero_area_face_count),
        phase_ms: phases,
        peak_rss_mb,
        minimized_repro,
        generalization,
    }
}

/// Outcome of a child process run under the hard timeout watchdog.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub struct WatchdogOutcome {
    /// Whether the child was killed for exceeding the timeout.
    pub timed_out: bool,
    /// Whether the child exited successfully before the timeout.
    pub success: bool,
    /// Wall-clock duration until exit or kill.
    pub elapsed: Duration,
    /// Last observed peak RSS in MiB before a timeout kill, when available.
    pub peak_rss_mb: Option<f64>,
    /// Tagged `TIMEOUT_BLOWUP` detail when the watchdog fired.
    pub detail: String,
}

#[cfg(not(target_arch = "wasm32"))]
enum ChildWaitOutcome {
    Exited(ExitStatus),
    TimedOut {
        elapsed: Duration,
        peak_rss_mb: Option<f64>,
    },
    Error(String),
}

#[cfg(not(target_arch = "wasm32"))]
fn timeout_blowup_detail(timeout: Duration, elapsed: Duration, peak_rss_mb: Option<f64>) -> String {
    let budget = timeout.as_secs_f64();
    let killed = elapsed.as_secs_f64();
    let peak = peak_rss_mb.map_or_else(
        || "PeakWorkingSet64=unavailable".to_owned(),
        |value| format!("PeakWorkingSet64={value:.1} MiB"),
    );
    format!(
        "[{}] case exceeded {budget:.1}s timeout: killed after {killed:.1}s (>{budget:.1}s budget), {peak}",
        truck_craft_verify::FailureTriage::TimeoutBlowup.code()
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn wait_child_with_timeout(
    child: &mut Child,
    timeout: Duration,
    started: Instant,
) -> ChildWaitOutcome {
    let deadline = started + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return ChildWaitOutcome::Exited(status),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            Ok(None) => {
                let elapsed = started.elapsed();
                let peak_rss_mb = process_peak_rss_mb(child.id());
                let _ = child.kill();
                let _ = child.wait();
                return ChildWaitOutcome::TimedOut {
                    elapsed,
                    peak_rss_mb,
                };
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return ChildWaitOutcome::Error(format!(
                    "failed while waiting for case worker: {error}"
                ));
            }
        }
    }
}

/// Runs an arbitrary child command under the same hard timeout watchdog used
/// by isolated case workers.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_command_under_watchdog(
    command: &mut Command,
    timeout: Duration,
) -> Result<WatchdogOutcome, String> {
    let started = Instant::now();
    let mut child = command
        .spawn()
        .map_err(|error| format!("could not start watchdog child: {error}"))?;
    match wait_child_with_timeout(&mut child, timeout, started) {
        ChildWaitOutcome::Exited(status) => Ok(WatchdogOutcome {
            timed_out: false,
            success: status.success(),
            elapsed: started.elapsed(),
            peak_rss_mb: None,
            detail: String::new(),
        }),
        ChildWaitOutcome::TimedOut {
            elapsed,
            peak_rss_mb,
        } => Ok(WatchdogOutcome {
            timed_out: true,
            success: false,
            elapsed,
            peak_rss_mb,
            detail: timeout_blowup_detail(timeout, elapsed, peak_rss_mb),
        }),
        ChildWaitOutcome::Error(error) => Err(error),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_case_isolated(case: &BenchCase, isolate_rss: bool, timeout: Duration) -> CaseRecord {
    run_case_isolated_with_timeout(case, timeout, isolate_rss)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_case_isolated_with_timeout(
    case: &BenchCase,
    timeout: Duration,
    isolate_rss: bool,
) -> CaseRecord {
    let started = Instant::now();
    let mut command = Command::new(std::env::current_exe().unwrap_or_default());
    command
        .arg("--case-worker")
        .arg(case.id)
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if isolate_rss {
        command.env("TRUCK_CRAFT_ISOLATE_RSS", "1");
    }
    match command.spawn() {
        Ok(mut child) => match wait_child_with_timeout(&mut child, timeout, started) {
            ChildWaitOutcome::TimedOut {
                elapsed,
                peak_rss_mb,
            } => {
                let detail = timeout_blowup_detail(timeout, elapsed, peak_rss_mb);
                failed_record_with_peak(case, elapsed, detail, peak_rss_mb, true)
            }
            ChildWaitOutcome::Error(error) => failed_record(case, started.elapsed(), error),
            ChildWaitOutcome::Exited(_) => {
                let duration = started.elapsed();
                match child.wait_with_output() {
                    Ok(output) => {
                        match serde_json::from_slice::<WorkerCaseResult>(&output.stdout) {
                            Ok(result) => CaseRecord {
                                id: case.id,
                                suite: case.suite,
                                description: case.description,
                                outcome: result.outcome,
                                detail: result.detail,
                                duration: result.duration,
                                output_face_count: result.output_face_count,
                                output_triangle_count: result.output_triangle_count,
                                zero_area_face_count: result.zero_area_face_count,
                                phase_ms: result.phase_ms,
                                peak_rss_mb: result.peak_rss_mb,
                                minimized_repro: result.minimized_repro,
                                generalization: result.generalization,
                            },
                            Err(error) => failed_record(
                                case,
                                duration,
                                format!("case worker exited without a valid result: {error}"),
                            ),
                        }
                    }
                    Err(error) => failed_record(
                        case,
                        duration,
                        format!("could not collect case worker: {error}"),
                    ),
                }
            }
        },
        Err(error) => failed_record(
            case,
            started.elapsed(),
            format!("could not start case worker: {error}"),
        ),
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct WorkerCaseResult {
    /// Worker outcome.
    pub outcome: Outcome,
    /// Worker detail text.
    pub detail: String,
    /// Time spent executing the case body, excluding process startup.
    pub duration: Duration,
    /// Optional B-Rep face count.
    #[serde(default)]
    pub output_face_count: Option<usize>,
    /// Optional tessellation triangle count.
    #[serde(default)]
    pub output_triangle_count: Option<usize>,
    /// Optional zero-area face count.
    #[serde(default)]
    pub zero_area_face_count: Option<usize>,
    /// Optional phase breakdown.
    #[serde(default)]
    pub phase_ms: Option<PhaseTimings>,
    /// Optional peak resident set size in MiB.
    #[serde(default)]
    pub peak_rss_mb: Option<f64>,
    /// Optional auto-minimized failing matrix probe.
    #[serde(default)]
    pub minimized_repro: Option<MinimizedRepro>,
    /// Optional public/holdout split recorded by generalization matrices.
    #[serde(default)]
    pub generalization: Option<GeneralizationSplit>,
}

#[cfg(not(target_arch = "wasm32"))]
fn failed_record(case: &BenchCase, duration: Duration, detail: String) -> CaseRecord {
    failed_record_with_peak(case, duration, detail, peak_rss_mb(), false)
}

#[cfg(not(target_arch = "wasm32"))]
fn failed_record_with_peak(
    case: &BenchCase,
    duration: Duration,
    detail: String,
    peak_rss_mb: Option<f64>,
    timed_out: bool,
) -> CaseRecord {
    let detail = triage_detail(Outcome::Fail, detail, None);
    let minimized_repro = timed_out.then(|| MinimizedRepro {
        parameter: format!("case={} timeout_kill", case.id),
        seed: 0,
        signature: truck_craft_verify::FailureTriage::TimeoutBlowup
            .code()
            .to_owned(),
        steps: 1,
    });
    CaseRecord {
        id: case.id,
        suite: case.suite,
        description: case.description,
        outcome: Outcome::Fail,
        detail,
        duration,
        output_face_count: None,
        output_triangle_count: None,
        zero_area_face_count: None,
        phase_ms: None,
        peak_rss_mb,
        minimized_repro,
        generalization: None,
    }
}

fn panic_detail(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|message| (*message).to_owned())
        })
        .unwrap_or_else(|| "non-string panic payload".to_owned())
}

/// Runs optional STEP oracles, producing explicit skips when unavailable.
pub fn run_oracles(step_files: &[String]) -> Vec<OracleRecord> {
    #[cfg(all(feature = "external-oracles", not(target_arch = "wasm32")))]
    let records = oracle::run(step_files);
    #[cfg(not(all(feature = "external-oracles", not(target_arch = "wasm32"))))]
    let records = step_files
        .iter()
        .flat_map(|path| {
            ["solidcraft-cli", "wsl-gmsh"]
                .into_iter()
                .map(|name| OracleRecord {
                    oracle: name.to_owned(),
                    input: Some(path.clone()),
                    outcome: "skip".to_owned(),
                    detail: "external oracle support is disabled for this build".to_owned(),
                    volume: None,
                    watertight: None,
                })
        })
        .collect();
    records
}

/// Serializes the cases and oracle results as stable, pretty-printed JSON.
pub fn json_report(
    cases: &[CaseRecord],
    oracles: &[OracleRecord],
    ssi_corpus: &[SsiCaseRecord],
) -> Result<String, serde_json::Error> {
    let scorecard_cases = scorecard_cases(cases, ssi_corpus);
    let queue = priority_bug_queue(&scorecard_cases);
    serde_json::to_string_pretty(&JsonReport {
        cases,
        oracles,
        ssi_corpus,
        priority_bug_queue: queue,
    })
}

/// Runs direct canonical analytic SSI cases found in the local fetched corpus.
pub fn run_ssi_corpus() -> Vec<SsiCaseRecord> {
    ssi_corpus::run()
}

/// Runs every registered case.
pub fn run_all() -> Vec<CaseRecord> {
    run_suites(&[
        Suite::A,
        Suite::B,
        Suite::C,
        Suite::D,
        Suite::E,
        Suite::F,
        Suite::G,
        Suite::H,
        Suite::I,
        Suite::M,
        Suite::K,
        Suite::Matrix,
        Suite::Paper,
    ])
}

const SKIP_PREFIX: &str = "SKIP: ";

fn classify(result: Result<(), String>) -> (Outcome, String) {
    match result {
        Ok(()) => (Outcome::Pass, String::new()),
        Err(detail) if detail.starts_with(SKIP_PREFIX) => (
            Outcome::Skip,
            detail.trim_start_matches(SKIP_PREFIX).to_owned(),
        ),
        Err(detail) => (Outcome::Fail, detail),
    }
}

/// Counts outcomes for one suite.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Passed cases.
    pub pass: usize,
    /// Failed cases.
    pub fail: usize,
    /// Skipped cases.
    pub skip: usize,
}

impl Tally {
    /// Total number of cases.
    pub const fn total(self) -> usize {
        self.pass + self.fail + self.skip
    }

    /// Passed cases as a percentage of non-skipped cases.
    pub fn pass_rate(self) -> Option<f64> {
        let executed = self.pass + self.fail;
        (executed > 0).then_some(100.0 * self.pass as f64 / executed as f64)
    }
}

/// Tallies records for one suite.
pub fn tally(records: &[CaseRecord], suite: Suite) -> Tally {
    records.iter().filter(|record| record.suite == suite).fold(
        Tally::default(),
        |mut tally, record| {
            match record.outcome {
                Outcome::Pass => tally.pass += 1,
                Outcome::Fail => tally.fail += 1,
                Outcome::Skip => tally.skip += 1,
            }
            tally
        },
    )
}

/// Formats records as a Markdown scoreboard.
pub fn markdown_report(records: &[CaseRecord]) -> String {
    markdown_report_with_ssi(records, &[])
}

/// Formats records and optional SSI corpus comparisons as a Markdown
/// scoreboard with a trailing `## Paper Readiness Scorecard` table.
pub fn markdown_report_with_ssi(records: &[CaseRecord], ssi_corpus: &[SsiCaseRecord]) -> String {
    let mut report = String::from(
        "| Case | Suite | Outcome | Time (ms) | Detail |\n| --- | --- | --- | ---: | --- |\n",
    );
    for record in records {
        let outcome = match record.outcome {
            Outcome::Pass => "PASS",
            Outcome::Fail => "FAIL",
            Outcome::Skip => "SKIP",
        };
        let detail = record.detail.replace('|', "\\|").replace('\n', " ");
        report.push_str(&format!(
            "| `{}` | {} | {} | {:.1} | {} |\n",
            record.id,
            record.suite.label(),
            outcome,
            record.duration.as_secs_f64() * 1_000.0,
            detail
        ));
    }
    let cases = scorecard_cases(records, ssi_corpus);
    let rows = scorecard_rows(&cases, None);
    report.push('\n');
    report.push_str(&render_scorecard(&rows));
    report.push('\n');
    report.push_str(&render_stage2_scorecard(&stage2_scorecard_rows(
        &cases, None,
    )));
    report.push('\n');
    report.push_str(&render_generalization_scorecard(
        &generalization_scorecard_rows(&cases, None),
    ));
    if let Some(details) = render_generalization_details(&cases) {
        report.push('\n');
        report.push_str(&details);
    }
    if let Some(warnings) = scorecard::render_ram_bloat_warnings(&cases) {
        report.push('\n');
        report.push_str(&warnings);
    }
    report.push('\n');
    report.push_str(&render_priority_bug_queue(&priority_bug_queue(&cases)));
    report
}

/// Formats per-suite and overall totals.
pub fn summary_report(records: &[CaseRecord]) -> String {
    let mut summary = String::from(
        "| Suite | Pass | Fail | Skip | Pass rate |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut overall = Tally::default();
    for suite in [
        Suite::A,
        Suite::B,
        Suite::C,
        Suite::D,
        Suite::E,
        Suite::F,
        Suite::G,
        Suite::H,
        Suite::I,
        Suite::M,
        Suite::K,
        Suite::Matrix,
        Suite::Paper,
        Suite::Generalization,
        Suite::Stage2,
    ] {
        if !records.iter().any(|record| record.suite == suite) {
            continue;
        }
        let tally = tally(records, suite);
        overall.pass += tally.pass;
        overall.fail += tally.fail;
        overall.skip += tally.skip;
        summary.push_str(&format!(
            "| {} -- {} | {} | {} | {} | {} |\n",
            suite.label(),
            suite.title(),
            tally.pass,
            tally.fail,
            tally.skip,
            format_pass_rate(tally)
        ));
    }
    summary.push_str(&format!(
        "| **Total** | **{}** | **{}** | **{}** | **{}** |\n",
        overall.pass,
        overall.fail,
        overall.skip,
        format_pass_rate(overall)
    ));
    summary
}

fn format_pass_rate(tally: Tally) -> String {
    tally
        .pass_rate()
        .map_or_else(|| "n/a".to_owned(), |rate| format!("{rate:.1}%"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_suite_label() {
        assert_eq!(Suite::parse("a"), Some(Suite::A));
        assert_eq!(Suite::parse("D"), Some(Suite::D));
        assert_eq!(Suite::parse("stage2"), Some(Suite::Stage2));
        assert_eq!(Suite::parse("Z"), None);
    }

    #[test]
    fn stage2_gate_selection_has_all_stage2_axes_and_is_sorted() {
        let cases = stage2_gate_cases();
        let ids: Vec<_> = cases.iter().map(|case| case.id).collect();
        for wanted in [
            "stage2/offset_adjacent_open_faces",
            "stage2/offset_vanished_face_topology",
            "stage2/offset_curved_shells_and_rims",
            "stage2/fillet_chamfer_valence_contract",
            "matrix/shell_offset_boundaries",
            "matrix/shell_curved_analytic_sweep",
            "matrix/fillet_radius_boundaries",
            "matrix/fillet_c1_vertex_blend_contract",
            "h/shelling_box_hollow",
            "h/fillet_box_all_12_edges",
        ] {
            assert!(ids.contains(&wanted), "stage2 gate lacks {wanted}");
        }
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.suite == Suite::Stage2)
                .count(),
            all_cases()
                .iter()
                .filter(|case| case.suite == Suite::Stage2)
                .count()
        );
        assert!(cases.iter().all(|case| {
            case.suite == Suite::Stage2
                || case.id.starts_with("matrix/shell_")
                || case.id.starts_with("matrix/fillet_")
                || case.id.starts_with("h/shell")
                || case.id.starts_with("h/fillet")
        }));
        assert!(cases.windows(2).all(|window| window[0].id <= window[1].id));
    }

    #[test]
    fn case_ids_are_unique_and_prefixed_by_suite() {
        let cases = all_cases();
        let mut ids = cases.iter().map(|case| case.id).collect::<Vec<_>>();
        let total = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), total, "case ids must be unique");
        for case in cases {
            let prefix = format!("{}/", case.suite.label().to_ascii_lowercase());
            assert!(
                case.id.starts_with(&prefix),
                "{} lacks prefix {prefix}",
                case.id
            );
        }
    }

    #[test]
    fn repeated_booleans_are_bit_exact() {
        let base = check::cuboid([0.0; 3], [10.0; 3]);
        let tool = check::cuboid([5.0, 5.0, -1.0], [15.0, 15.0, 5.0]);
        let run = || {
            let result = truck_craft_solid::or(&base, &tool, check::PLANAR_TOL).expect("union");
            let audit = check::audit_solid("determinism", &result, 0.01).expect("audit");
            let faces = result.face_iter().count();
            let mut edges: Vec<[u64; 6]> = result
                .boundaries()
                .iter()
                .flat_map(|shell| shell.edge_iter())
                .map(|edge| {
                    let (a, b) = (edge.front().point(), edge.back().point());
                    [
                        a.x.to_bits(),
                        a.y.to_bits(),
                        a.z.to_bits(),
                        b.x.to_bits(),
                        b.y.to_bits(),
                        b.z.to_bits(),
                    ]
                })
                .collect();
            edges.sort_unstable();
            edges.dedup();
            (audit.volume.to_bits(), faces, edges)
        };
        let reference = run();
        (0..4).for_each(|_| {
            assert_eq!(
                run(),
                reference,
                "boolean result is not deterministic across repeats"
            )
        });
    }

    #[test]
    fn canary_selection_is_complete_and_compact() {
        let cases = canary_cases();
        assert!((15..=20).contains(&cases.len()), "{} canaries", cases.len());
        let ids: Vec<_> = cases.iter().map(|case| case.id).collect();
        for wanted in CANARY_IDS {
            assert!(ids.contains(wanted), "canary {wanted} is not registered");
        }
        assert!(cases.windows(2).all(|window| window[0].id <= window[1].id));
    }

    #[test]
    fn paper_gate_selection_is_paper_plus_hotspots() {
        let cases = paper_gate_cases();
        let ids: Vec<_> = cases.iter().map(|case| case.id).collect();
        for wanted in PAPER_GATE_HOTSPOT_IDS {
            assert!(
                ids.contains(wanted),
                "paper-gate hotspot {wanted} is not registered"
            );
        }
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.suite == Suite::Paper)
                .count(),
            all_cases()
                .iter()
                .filter(|case| case.suite == Suite::Paper)
                .count()
        );
        assert!(cases.iter().all(|case| {
            case.suite == Suite::Paper || PAPER_GATE_HOTSPOT_IDS.contains(&case.id)
        }));
        assert!(cases.windows(2).all(|window| window[0].id <= window[1].id));
    }

    #[test]
    fn case_record_metrics_are_optional_in_json() {
        let record = CaseRecord {
            id: "a/test",
            suite: Suite::A,
            description: "test",
            outcome: Outcome::Pass,
            detail: String::new(),
            duration: Duration::from_millis(1),
            output_face_count: None,
            output_triangle_count: None,
            zero_area_face_count: None,
            phase_ms: None,
            peak_rss_mb: None,
            minimized_repro: None,
            generalization: None,
        };
        let value = serde_json::to_value(&record).expect("serialize");
        assert!(value.get("output_face_count").is_none());
        assert!(value.get("phase_ms").is_none());
        assert!(value.get("peak_rss_mb").is_none());
        assert!(value.get("minimized_repro").is_none());
        let record = CaseRecord {
            output_face_count: Some(12),
            output_triangle_count: Some(250),
            zero_area_face_count: Some(1),
            phase_ms: Some(PhaseTimings {
                build_ms: Some(1.5),
                boolean_ms: Some(12.25),
                ..PhaseTimings::default()
            }),
            ..record
        };
        let value = serde_json::to_value(&record).expect("serialize");
        assert_eq!(value["output_face_count"], 12);
        assert_eq!(value["output_triangle_count"], 250);
        assert_eq!(value["zero_area_face_count"], 1);
        assert_eq!(value["phase_ms"]["build_ms"], 1.5);
        assert!(value["phase_ms"].get("tess_ms").is_none());
        let record = CaseRecord {
            peak_rss_mb: Some(123.5),
            minimized_repro: Some(MinimizedRepro {
                parameter: "probe(scale=1e-3)".to_owned(),
                seed: 0x1234,
                signature: "SILENT_WRONG_BOUNDARY".to_owned(),
                steps: 3,
            }),
            ..record
        };
        let value = serde_json::to_value(&record).expect("serialize");
        assert_eq!(value["peak_rss_mb"], 123.5);
        assert_eq!(value["minimized_repro"]["parameter"], "probe(scale=1e-3)");
        assert_eq!(value["minimized_repro"]["seed"], 0x1234);
        assert_eq!(
            value["minimized_repro"]["signature"],
            "SILENT_WRONG_BOUNDARY"
        );
        assert_eq!(value["minimized_repro"]["steps"], 3);
    }

    #[test]
    fn legacy_worker_json_without_phase_or_bloat_fields_deserializes() {
        let legacy: WorkerCaseResult = serde_json::from_str(
            r#"{"outcome":"pass","detail":"","duration":{"secs":1,"nanos":0}}"#,
        )
        .expect("legacy worker JSON must deserialize");
        assert_eq!(legacy.outcome, Outcome::Pass);
        assert!(legacy.output_face_count.is_none());
        assert!(legacy.output_triangle_count.is_none());
        assert!(legacy.zero_area_face_count.is_none());
        assert!(legacy.phase_ms.is_none());
        assert!(legacy.peak_rss_mb.is_none());
        assert!(legacy.minimized_repro.is_none());
        let partial: PhaseTimings =
            serde_json::from_str(r#"{"build_ms":2.5}"#).expect("partial phase JSON");
        assert_eq!(partial.build_ms, Some(2.5));
        assert!(partial.boolean_ms.is_none());
        assert!(partial.gwn_ms.is_none());
    }

    #[test]
    fn classify_separates_skip_from_fail() {
        assert_eq!(classify(Ok(())), (Outcome::Pass, String::new()));
        assert_eq!(
            classify(Err("SKIP: corpus missing".to_owned())),
            (Outcome::Skip, "corpus missing".to_owned())
        );
        assert_eq!(
            classify(Err("boom".to_owned())),
            (Outcome::Fail, "boom".to_owned())
        );
    }

    #[test]
    fn parse_paper_suite_label_and_markdown_scorecard() {
        assert_eq!(Suite::parse("paper"), Some(Suite::Paper));
        assert_eq!(Suite::Paper.label(), "paper");
        let records = vec![CaseRecord {
            id: "paper/paper1_inclusion_exclusion_curved",
            suite: Suite::Paper,
            description: "paper",
            outcome: Outcome::Pass,
            detail: String::new(),
            duration: Duration::from_millis(20),
            output_face_count: None,
            output_triangle_count: None,
            zero_area_face_count: None,
            phase_ms: None,
            peak_rss_mb: Some(64.0),
            minimized_repro: None,
            generalization: None,
        }];
        let markdown = markdown_report(&records);
        assert!(markdown.contains("## Paper Readiness Scorecard"));
        assert!(markdown.contains("## Stage 2 Readiness Scorecard"));
        assert!(
            markdown
                .contains("| 2A.1 Analytic Primitives | 1/1 | 0 | 0 | 0 | 20.0 | 64.0 MiB | N/A |")
        );
        let section = markdown
            .split("## Paper Readiness Scorecard")
            .nth(1)
            .unwrap_or("")
            .lines()
            .filter(|line| line.starts_with("| Paper ") && !line.starts_with("| Paper |"))
            .count();
        assert_eq!(section, 4);
        assert!(
            markdown
                .contains("| Paper 1 (Hybrid Boolean) | 1/1 | 0 | 0 | 0 | 20.0 | 64.0 MiB | N/A |")
        );
        let ssi = vec![SsiCaseRecord {
            id: "c1_cone_plane_ellipse".to_owned(),
            family: "analytic".to_owned(),
            outcome: "pass".to_owned(),
            expected_branches: 1,
            actual_branches: 1,
            max_truth_deviation: None,
            coverage_tolerance: None,
            max_pcurve_gap: None,
            detail: String::new(),
        }];
        let markdown = markdown_report_with_ssi(&records, &ssi);
        assert!(markdown.contains("| Paper 2 (NURBS SSI) | 1/1 |"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn sleeping_child_command() -> Command {
        #[cfg(target_os = "windows")]
        {
            let mut command = Command::new("ping");
            command
                .args(["-n", "6", "127.0.0.1"])
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            command
        }
        #[cfg(not(target_os = "windows"))]
        {
            let mut command = Command::new("sleep");
            command.arg("5").stdout(Stdio::null()).stderr(Stdio::null());
            command
        }
    }

    /// WHY: A hung case worker must be killed by a hard wall-clock watchdog so
    /// one pathological case cannot stall the whole benchmark suite.
    /// ROOT CAUSE: The isolated runner waited without a hard kill deadline and
    /// reported generic perf bloat instead of a watchdog triage.
    /// INVARIANT: A child exceeding a short 1s timeout is killed cleanly and
    /// reported as `TIMEOUT_BLOWUP` within 3s.
    /// GENERALIZATION: Applies to every isolated worker timeout, including the
    /// three >300s acid stress cases in the generalization gate.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn mutation_18_case_timeout_watchdog_is_caught() {
        let started = Instant::now();
        let mut command = sleeping_child_command();
        let outcome = run_command_under_watchdog(&mut command, Duration::from_secs(1))
            .expect("watchdog runs sleeping child");
        let elapsed = started.elapsed();
        assert!(outcome.timed_out, "watchdog did not time out: {outcome:?}");
        assert!(!outcome.success);
        assert!(
            elapsed < Duration::from_secs(3),
            "watchdog took {elapsed:?}, expected < 3s"
        );
        assert!(
            outcome.detail.starts_with("[TIMEOUT_BLOWUP] "),
            "timeout detail lacks tag: {}",
            outcome.detail
        );
        assert!(
            outcome.detail.contains(">1.0s"),
            "timeout detail lacks elapsed marker: {}",
            outcome.detail
        );
        assert_eq!(
            truck_craft_verify::FailureTriage::classify(&outcome.detail, None),
            truck_craft_verify::FailureTriage::TimeoutBlowup
        );
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn watchdog_kills_timed_out_child_cleanly() {
        let mut command = sleeping_child_command();
        let outcome = run_command_under_watchdog(&mut command, Duration::from_millis(250))
            .expect("watchdog runs sleeping child");
        assert!(outcome.timed_out, "{outcome:?}");
        assert!(outcome.elapsed < Duration::from_secs(3), "{outcome:?}");
    }
}

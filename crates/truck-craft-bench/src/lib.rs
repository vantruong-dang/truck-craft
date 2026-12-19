//! Baseline and regression benchmark harness for `truck-craft`.
//!
//! The harness groups cases into four suites:
//!
//! - `A` -- coplanar and small-hole regressions.
//! - `B` -- analytic and curved SSI cases.
//! - `C` -- stress and near-miss cases.
//! - `D` -- STEP round-trip, determinism and fail-closed gates.
//!
//! Every case returns `Ok(())` only after the `Ok` result has passed the
//! invariant checks in [`check::assert_valid_solid`] and the expected volume
//! or round-trip gate.

pub mod cases;
pub mod check;

use serde::Serialize;
use std::time::{Duration, Instant};

#[cfg(all(feature = "external-oracles", not(target_arch = "wasm32")))]
mod oracle;

/// The four benchmark tiers.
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
}

impl Suite {
    /// Stable label used by the report and the command line filter.
    pub const fn label(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
        }
    }

    /// Human-readable suite name.
    pub const fn title(self) -> &'static str {
        match self {
            Self::A => "Coplanar and small-hole regressions",
            Self::B => "Analytic and curved SSI",
            Self::C => "Stress and near-miss",
            Self::D => "STEP round-trip and fail-closed",
        }
    }

    /// Parses a suite label such as `A` or `a`.
    pub fn parse(label: &str) -> Option<Self> {
        match label.trim().to_ascii_uppercase().as_str() {
            "A" => Some(Self::A),
            "B" => Some(Self::B),
            "C" => Some(Self::C),
            "D" => Some(Self::D),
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The case passed all checks.
    Pass,
    /// The case returned an error or violated an invariant.
    Fail,
    /// The case needs an external corpus or implementation not present yet.
    Skip,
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
}

/// All registered cases in deterministic order.
pub fn all_cases() -> Vec<BenchCase> {
    let mut cases = Vec::new();
    cases.extend(cases::suite_a::cases());
    cases.extend(cases::suite_b::cases());
    cases.extend(cases::suite_c::cases());
    cases.extend(cases::suite_d::cases());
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

fn run_case(case: &BenchCase) -> CaseRecord {
    let started = Instant::now();
    let result = (case.run)();
    let duration = started.elapsed();
    let (outcome, detail) = classify(result);
    CaseRecord {
        id: case.id,
        suite: case.suite,
        description: case.description,
        outcome,
        detail,
        duration,
    }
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
) -> Result<String, serde_json::Error> {
    serde_json::to_string_pretty(&JsonReport { cases, oracles })
}

/// Runs every registered case.
pub fn run_all() -> Vec<CaseRecord> {
    run_suites(&[Suite::A, Suite::B, Suite::C, Suite::D])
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
    report
}

/// Formats per-suite and overall totals.
pub fn summary_report(records: &[CaseRecord]) -> String {
    let mut summary = String::from(
        "| Suite | Pass | Fail | Skip | Pass rate |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut overall = Tally::default();
    for suite in [Suite::A, Suite::B, Suite::C, Suite::D] {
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
        assert_eq!(Suite::parse("Z"), None);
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
}

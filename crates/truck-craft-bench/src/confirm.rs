//! Sequential isolated confirmation of suspected severe performance regressions.

use crate::SeverePerfRegression;
#[cfg(not(target_arch = "wasm32"))]
use crate::WorkerCaseResult;
#[cfg(not(target_arch = "wasm32"))]
use crate::diff::severe_perf_regression;
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Command, Stdio};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

/// Number of isolated repeats used to confirm a suspected severe perf case.
pub const CONFIRM_REPEATS: usize = 3;

/// Per-case wall-clock timeout for one isolated confirmation worker.
#[cfg(not(target_arch = "wasm32"))]
const CONFIRM_TIMEOUT: Duration = Duration::from_secs(120);

/// One suspected severe perf case rechecked in isolation.
#[derive(Clone, Debug, PartialEq)]
pub struct PerfConfirmation {
    /// Stable case identifier.
    pub id: String,
    /// Baseline duration in milliseconds.
    pub base_ms: f64,
    /// Head duration in milliseconds from the report under test.
    pub reported_ms: f64,
    /// Duration of each isolated repeat in milliseconds.
    pub runs_ms: Vec<f64>,
    /// Median isolated duration in milliseconds.
    pub median_ms: Option<f64>,
    /// Whether the median still crosses the severe perf gate.
    pub confirmed: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn median_ms(runs_ms: &[f64]) -> Option<f64> {
    if runs_ms.is_empty() || runs_ms.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut sorted = runs_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some((sorted[middle - 1] + sorted[middle]) / 2.0)
    } else {
        Some(sorted[middle])
    }
}

/// Rechecks suspected severe perf cases sequentially and keeps only medians
/// that still cross the severe perf gate.
#[cfg(not(target_arch = "wasm32"))]
pub fn confirm_suspected_perf_regressions<F>(
    suspects: &[SeverePerfRegression],
    repeats: usize,
    mut run: F,
) -> Result<Vec<PerfConfirmation>, String>
where
    F: FnMut(&str) -> Result<f64, String>,
{
    if repeats == 0 {
        return Err("confirmation repeats must be at least 1".to_owned());
    }
    let mut ordered: Vec<&SeverePerfRegression> = suspects.iter().collect();
    ordered.sort_by(|left, right| left.id.cmp(&right.id));
    ordered
        .into_iter()
        .map(|suspect| {
            let runs_ms = (0..repeats)
                .map(|_| run(&suspect.id))
                .collect::<Result<Vec<_>, String>>()?;
            let median_ms = median_ms(&runs_ms);
            let confirmed = median_ms
                .and_then(|median| severe_perf_regression(suspect.base_ms, median))
                .is_some();
            Ok(PerfConfirmation {
                id: suspect.id.clone(),
                base_ms: suspect.base_ms,
                reported_ms: suspect.new_ms,
                runs_ms,
                median_ms,
                confirmed,
            })
        })
        .collect()
}

/// Renders the isolated confirmation table appended to a strict diff report.
pub fn confirmation_markdown(confirmations: &[PerfConfirmation]) -> String {
    let confirmed = confirmations.iter().filter(|entry| entry.confirmed).count();
    let mut output =
        format!("\n## Severe Perf Confirmation (isolated, jobs=1, {CONFIRM_REPEATS}x median)\n\n");
    if confirmations.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str(
            "| Case | Base ms | Reported ms | Isolated runs ms | Isolated median ms | Verdict |\n| --- | ---: | ---: | --- | ---: | --- |\n",
        );
        confirmations.iter().for_each(|entry| {
            let runs = entry
                .runs_ms
                .iter()
                .map(|value| format!("{value:.1}"))
                .collect::<Vec<_>>()
                .join(", ");
            let median = entry
                .median_ms
                .map_or_else(|| "?".to_owned(), |value| format!("{value:.1}"));
            let verdict = if entry.confirmed {
                "confirmed severe"
            } else {
                "not confirmed (noise)"
            };
            output.push_str(&format!(
                "| `{}` | {:.1} | {:.1} | {runs} | {median} | {verdict} |\n",
                entry.id, entry.base_ms, entry.reported_ms
            ));
        });
    }
    output.push_str(&format!(
        "\nConfirmed severe perf regressions: {confirmed} of {} suspected.\n",
        confirmations.len()
    ));
    output
}

/// Rechecks report suspects with the current bench binary in isolated workers.
pub fn confirm_report_suspects(
    suspects: &[SeverePerfRegression],
) -> Result<Vec<PerfConfirmation>, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        confirm_suspected_perf_regressions(suspects, CONFIRM_REPEATS, isolated_case_ms)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = suspects;
        Err("perf confirmation requires a native bench binary".to_owned())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn isolated_case_ms(id: &str) -> Result<f64, String> {
    let executable = std::env::current_exe()
        .map_err(|error| format!("could not resolve current bench executable: {error}"))?;
    let started = Instant::now();
    let mut child = Command::new(executable)
        .arg("--case-worker")
        .arg(id)
        .env("RAYON_NUM_THREADS", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("could not start isolated worker for {id}: {error}"))?;
    let deadline = started + CONFIRM_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(format!(
                    "isolated worker for {id} exceeded {:.0} second timeout",
                    CONFIRM_TIMEOUT.as_secs_f64()
                ));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(format!(
                    "failed while waiting for isolated worker for {id}: {error}"
                ));
            }
        }
    };
    let status = status?;
    if !status.success() {
        return Err(format!("isolated worker for {id} exited with {status}"));
    }
    let output = child
        .wait_with_output()
        .map_err(|error| format!("could not collect isolated worker for {id}: {error}"))?;
    let result: WorkerCaseResult = serde_json::from_slice(&output.stdout)
        .map_err(|error| format!("isolated worker for {id} returned invalid JSON: {error}"))?;
    let duration_ms = result.duration.as_secs_f64() * 1000.0;
    if duration_ms.is_finite() && duration_ms >= 0.0 {
        Ok(duration_ms)
    } else {
        Err(format!(
            "isolated worker for {id} returned non-finite duration"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn suspect(id: &str, base_ms: f64, new_ms: f64) -> SeverePerfRegression {
        SeverePerfRegression {
            id: id.to_owned(),
            base_ms,
            new_ms,
        }
    }

    #[test]
    fn median_handles_odd_even_empty_and_non_finite_inputs() {
        assert_eq!(median_ms(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median_ms(&[1.0, 4.0, 2.0, 3.0]), Some(2.5));
        assert_eq!(median_ms(&[]), None);
        assert_eq!(median_ms(&[1.0, f64::NAN]), None);
        assert_eq!(median_ms(&[1.0, f64::INFINITY]), None);
    }

    #[test]
    fn confirmation_filters_noise_in_canonical_order() {
        let suspects = vec![
            suspect("a/z_noise", 100.0, 300.0),
            suspect("a/a_real", 10.0, 80.0),
        ];
        let mut calls = Vec::new();
        let confirmations = confirm_suspected_perf_regressions(&suspects, 3, |id| {
            calls.push(id.to_owned());
            match id {
                "a/a_real" => Ok(42.0),
                "a/z_noise" => Ok(115.0),
                other => Err(format!("unexpected case {other}")),
            }
        })
        .expect("confirmation must succeed");
        let expected_calls = vec![
            "a/a_real",
            "a/a_real",
            "a/a_real",
            "a/z_noise",
            "a/z_noise",
            "a/z_noise",
        ];
        assert_eq!(calls, expected_calls);
        assert_eq!(
            confirmations
                .iter()
                .map(|entry| entry.id.as_str())
                .collect::<Vec<_>>(),
            vec!["a/a_real", "a/z_noise"]
        );
        assert!(confirmations[0].confirmed);
        assert_eq!(confirmations[0].runs_ms, vec![42.0, 42.0, 42.0]);
        assert_eq!(confirmations[0].median_ms, Some(42.0));
        assert!(!confirmations[1].confirmed);
        assert_eq!(confirmations[1].runs_ms, vec![115.0, 115.0, 115.0]);
        assert_eq!(confirmations[1].median_ms, Some(115.0));
    }

    #[test]
    fn confirmation_uses_median_of_varying_runs() {
        let mut sequence = [90.0, 42.0, 41.0].into_iter();
        let confirmations =
            confirm_suspected_perf_regressions(&[suspect("a/var", 10.0, 80.0)], 3, |_| {
                sequence
                    .next()
                    .ok_or_else(|| "unexpected extra repeat".to_owned())
            })
            .expect("confirmation must succeed");
        assert_eq!(confirmations[0].runs_ms, vec![90.0, 42.0, 41.0]);
        assert_eq!(confirmations[0].median_ms, Some(42.0));
        assert!(confirmations[0].confirmed);
    }

    #[test]
    fn confirmation_requires_strict_severe_boundary() {
        let confirmations =
            confirm_suspected_perf_regressions(&[suspect("a/edge", 20.0, 80.0)], 3, |_| Ok(50.0))
                .expect("confirmation must succeed");
        assert_eq!(confirmations[0].median_ms, Some(50.0));
        assert!(!confirmations[0].confirmed);
    }

    #[test]
    fn confirmation_propagates_runner_errors() {
        let error = confirm_suspected_perf_regressions(&[suspect("a/bad", 10.0, 80.0)], 2, |_| {
            Err("worker failed".to_owned())
        })
        .expect_err("runner failure must surface");
        assert_eq!(error, "worker failed");
    }

    #[test]
    fn confirmation_rejects_zero_repeats() {
        let error = confirm_suspected_perf_regressions(&[], 0, |_| Ok(1.0))
            .expect_err("zero repeats must fail");
        assert!(error.contains("at least 1"));
    }

    #[test]
    fn confirmation_markdown_reports_runs_verdicts_and_count() {
        let marked = confirmation_markdown(&[]);
        assert!(marked.contains("## Severe Perf Confirmation (isolated, jobs=1, 3x median)"));
        assert!(marked.contains("_(none)_"));
        assert!(marked.contains("Confirmed severe perf regressions: 0 of 0 suspected."));
        let confirmations = vec![
            PerfConfirmation {
                id: "a/real".to_owned(),
                base_ms: 10.0,
                reported_ms: 80.0,
                runs_ms: vec![42.0, 41.5, 42.5],
                median_ms: Some(42.0),
                confirmed: true,
            },
            PerfConfirmation {
                id: "a/noise".to_owned(),
                base_ms: 100.0,
                reported_ms: 300.0,
                runs_ms: vec![115.0, 114.0, 116.0],
                median_ms: Some(115.0),
                confirmed: false,
            },
        ];
        let marked = confirmation_markdown(&confirmations);
        assert!(
            marked.contains(
                "| `a/real` | 10.0 | 80.0 | 42.0, 41.5, 42.5 | 42.0 | confirmed severe |"
            )
        );
        assert!(marked.contains(
            "| `a/noise` | 100.0 | 300.0 | 115.0, 114.0, 116.0 | 115.0 | not confirmed (noise) |"
        ));
        assert!(marked.contains("Confirmed severe perf regressions: 1 of 2 suspected."));
    }
}

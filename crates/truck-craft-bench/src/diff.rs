//! Regression and performance diff between two benchmark JSON reports.

use serde_json::Value;
use std::collections::BTreeMap;

/// Minimum absolute runtime change that can be flagged as a perf delta.
const PERF_MIN_ABSOLUTE_MS: f64 = 20.0;
/// Minimum relative runtime change that can be flagged as a perf delta.
const PERF_MIN_PERCENT: f64 = 15.0;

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

fn collect_outcomes(
    root: &Value,
    cases: &mut BTreeMap<String, (String, Option<f64>)>,
    ssi: &mut BTreeMap<String, String>,
    oracles: &mut BTreeMap<String, String>,
) {
    if let Some(array) = root.get("cases").and_then(Value::as_array) {
        for case in array {
            let Some(id) = case.get("id").and_then(Value::as_str) else {
                continue;
            };
            let outcome = case
                .get("outcome")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_owned();
            cases.insert(id.to_owned(), (outcome, duration_ms(case)));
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

/// Compares two reports and returns a compact Markdown diff.
pub fn diff_files(base_path: &str, head_path: &str) -> Result<String, String> {
    let base = read_json(base_path)?;
    let head = read_json(head_path)?;
    Ok(diff_reports(&base, &head))
}

fn diff_reports(base: &Value, head: &Value) -> String {
    let mut fixed: Vec<String> = Vec::new();
    let mut regressed: Vec<String> = Vec::new();
    let mut perf: Vec<String> = Vec::new();
    let mut filtered_perf = 0usize;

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
        let base_outcomes: BTreeMap<String, String> = base_cases
            .iter()
            .map(|(id, (outcome, _))| (id.clone(), outcome.clone()))
            .collect();
        let head_outcomes: BTreeMap<String, String> = head_cases
            .iter()
            .map(|(id, (outcome, _))| (id.clone(), outcome.clone()))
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
        for (id, (_, base_duration)) in &base_cases {
            let Some((_, Some(head_duration))) = head_cases.get(id) else {
                continue;
            };
            let Some(base_duration) = base_duration else {
                continue;
            };
            match perf_delta(*base_duration, *head_duration) {
                Some((_, delta)) => perf.push(format!(
                    "| `{id}` | {base_duration:.1} | {head_duration:.1} | {delta:+.1}% |"
                )),
                None if (*head_duration - *base_duration).abs() > 0.0 => filtered_perf += 1,
                None => {}
            }
        }
    }

    let mut output = String::new();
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
    if regressed.is_empty() {
        output.push_str("_(none)_\n");
    } else {
        output.push_str("| Item | Before | After |\n| --- | --- | --- |\n");
        regressed.iter().for_each(|row| {
            output.push_str(row);
            output.push('\n');
        });
    }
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
        "\n_{filtered_perf} perf delta(s) filtered below the {PERF_MIN_ABSOLUTE_MS:.1} ms / {PERF_MIN_PERCENT:.1}% noise gate._\n"
    ));
    output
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
}

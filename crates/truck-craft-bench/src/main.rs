//! Command-line entry point for the `truck-craft` benchmark harness.

#![forbid(unsafe_code)]

use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use truck_craft_bench::run_canary_isolated;
#[cfg(not(target_arch = "wasm32"))]
use truck_craft_bench::run_suites_isolated_with_rss_timeout;
use truck_craft_bench::{
    Outcome, SsiCaseRecord, Suite, WorkerCaseResult, json_report, markdown_report_with_ssi,
    run_case_by_id, run_oracles, run_semantics_gate_isolated, run_ssi_corpus, summary_report,
};
#[cfg(target_arch = "wasm32")]
use truck_craft_bench::{run_all, run_suites};

fn main() -> std::process::ExitCode {
    let raw_arguments: Vec<_> = std::env::args().skip(1).collect();
    if raw_arguments
        .first()
        .is_some_and(|argument| argument == "--case-worker")
    {
        let Some(id) = raw_arguments.get(1) else {
            return std::process::ExitCode::from(2);
        };
        let Some(record) = run_case_by_id(id) else {
            return std::process::ExitCode::from(2);
        };
        let response = WorkerCaseResult {
            outcome: record.outcome,
            detail: record.detail,
            duration: record.duration,
            output_face_count: record.output_face_count,
            output_triangle_count: record.output_triangle_count,
            zero_area_face_count: record.zero_area_face_count,
            phase_ms: record.phase_ms,
            peak_rss_mb: record.peak_rss_mb,
            minimized_repro: record.minimized_repro,
            generalization: record.generalization,
        };
        return match serde_json::to_string(&response) {
            Ok(json) => {
                println!("{json}");
                std::process::ExitCode::SUCCESS
            }
            Err(_) => std::process::ExitCode::FAILURE,
        };
    }
    let mut suites = Vec::new();
    let mut strict = false;
    let mut json_path = None;
    let mut oracle_steps = Vec::new();
    let mut oracle_requested = false;
    let mut ssi_requested = false;
    let mut scaling = false;
    let mut vertex_audit = false;
    let mut canary = false;
    let mut paper_gate = false;
    let mut stage2_gate = false;
    let mut generalization_gate = false;
    let mut semantics_gate = false;
    let mut isolate_rss = false;
    let mut case_timeout_secs: Option<u64> = None;
    let mut confirm_suspect = false;
    let mut diff_paths: Option<(String, String)> = None;
    let mut arguments = raw_arguments.into_iter();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--strict" => strict = true,
            "--confirm-suspect" => confirm_suspect = true,
            "--json" => match arguments.next() {
                Some(path) => json_path = Some(PathBuf::from(path)),
                None => {
                    eprintln!("--json requires an output path");
                    return std::process::ExitCode::from(2);
                }
            },
            "--oracles" => oracle_requested = true,
            "--ssi-corpus" => ssi_requested = true,
            "--scaling" => scaling = true,
            "--vertex-audit" => vertex_audit = true,
            "--canary" => canary = true,
            "--paper-gate" => paper_gate = true,
            "--stage2-gate" => stage2_gate = true,
            "--generalization-gate" => generalization_gate = true,
            "--semantics-gate" => semantics_gate = true,
            "--isolate-rss" => isolate_rss = true,
            "--case-timeout-secs" => match arguments.next() {
                Some(raw) => match raw.parse::<u64>() {
                    Ok(seconds) if seconds > 0 => case_timeout_secs = Some(seconds),
                    _ => {
                        eprintln!("--case-timeout-secs requires a positive integer");
                        return std::process::ExitCode::from(2);
                    }
                },
                None => {
                    eprintln!("--case-timeout-secs requires a positive integer");
                    return std::process::ExitCode::from(2);
                }
            },
            "--diff" => {
                let Some(base) = arguments.next() else {
                    eprintln!("--diff requires <base.json> <head.json>");
                    return std::process::ExitCode::from(2);
                };
                let Some(head) = arguments.next() else {
                    eprintln!("--diff requires <base.json> <head.json>");
                    return std::process::ExitCode::from(2);
                };
                diff_paths = Some((base, head));
            }
            "--oracle-step" => match arguments.next() {
                Some(path) => {
                    oracle_steps.push(path);
                    oracle_requested = true;
                }
                None => {
                    eprintln!("--oracle-step requires a STEP path");
                    return std::process::ExitCode::from(2);
                }
            },
            "--help" | "-h" => {
                print_help();
                return std::process::ExitCode::SUCCESS;
            }
            label => match Suite::parse(label) {
                Some(suite) => suites.push(suite),
                None => {
                    eprintln!("unknown argument: {label}");
                    print_help();
                    return std::process::ExitCode::from(2);
                }
            },
        }
    }
    if confirm_suspect && diff_paths.is_none() {
        eprintln!("--confirm-suspect requires --diff <base.json> <head.json>");
        return std::process::ExitCode::from(2);
    }
    if let Some((base, head)) = diff_paths {
        return match truck_craft_bench::diff_files_report(&base, &head) {
            Ok(report) => {
                let (markdown, severe_perf_regressions) = if confirm_suspect {
                    match truck_craft_bench::confirm_report_suspects(&report.suspected_perf) {
                        Ok(confirmations) => (
                            format!(
                                "{}{}",
                                report.markdown,
                                truck_craft_bench::confirmation_markdown(&confirmations)
                            ),
                            confirmations.iter().filter(|entry| entry.confirmed).count(),
                        ),
                        Err(error) => {
                            println!("{}", report.markdown);
                            eprintln!("perf confirmation failed: {error}");
                            return std::process::ExitCode::FAILURE;
                        }
                    }
                } else {
                    (report.markdown, report.severe_perf_regressions)
                };
                println!("{markdown}");
                if strict && severe_perf_regressions > 0 {
                    if confirm_suspect {
                        eprintln!(
                            "strict diff gate: {severe_perf_regressions} confirmed severe perf regression(s)"
                        );
                    } else {
                        eprintln!(
                            "strict diff gate: {} severe perf regression(s)",
                            report.severe_perf_regressions
                        );
                    }
                    std::process::ExitCode::FAILURE
                } else {
                    std::process::ExitCode::SUCCESS
                }
            }
            Err(error) => {
                eprintln!("diff failed: {error}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    if scaling {
        print!("{}", truck_craft_bench::cases::suite_i::scaling_table());
        return std::process::ExitCode::SUCCESS;
    }
    if vertex_audit {
        return match truck_craft_bench::vertex_audit::run() {
            Ok(records) => match serde_json::to_string_pretty(&records) {
                Ok(json) => {
                    println!("{json}");
                    let failed = records
                        .iter()
                        .filter(|record| !record.thresholds_pass)
                        .count();
                    if failed == 0 {
                        std::process::ExitCode::SUCCESS
                    } else {
                        eprintln!(
                            "vertex audit thresholds: {failed}/{} corners failed (G1 <= {:.1} deg, patch aspect <= {:.0})",
                            records.len(),
                            truck_craft_bench::vertex_audit::ANALYTIC_G1_LIMIT_DEG,
                            truck_craft_bench::vertex_audit::PATCH_ASPECT_LIMIT
                        );
                        std::process::ExitCode::FAILURE
                    }
                }
                Err(error) => {
                    eprintln!("vertex audit serialization failed: {error}");
                    std::process::ExitCode::FAILURE
                }
            },
            Err(error) => {
                eprintln!("vertex audit failed: {error}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    let has_explicit_oracle_steps =
        !oracle_steps.is_empty() || std::env::var_os("TRUCK_CRAFT_ORACLE_STEP").is_some();
    if oracle_requested && !has_explicit_oracle_steps {
        // Stale round-trip exports must not be mistaken for fresh oracle inputs.
        if let Ok(entries) = std::fs::read_dir("target") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if name.to_string_lossy().starts_with("roundtrip_") {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    let mut records = if canary {
        run_canary_isolated()
    } else if semantics_gate {
        run_semantics_gate_isolated()
    } else if paper_gate || stage2_gate || generalization_gate {
        let isolate_rss_effective = isolate_rss || generalization_gate;
        let timeout = case_timeout_secs
            .map(Duration::from_secs)
            .unwrap_or_else(|| {
                truck_craft_bench::default_case_timeout(isolate_rss_effective, generalization_gate)
            });
        truck_craft_bench::run_gates_isolated_with_rss_timeout(
            paper_gate,
            stage2_gate,
            generalization_gate,
            isolate_rss_effective,
            timeout,
        )
    } else {
        let timeout = case_timeout_secs
            .map(Duration::from_secs)
            .unwrap_or_else(|| truck_craft_bench::default_case_timeout(isolate_rss, false));
        run_suites_isolated_with_rss_timeout(
            if suites.is_empty() {
                &[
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
                ]
            } else {
                &suites
            },
            isolate_rss,
            timeout,
        )
    };
    #[cfg(target_arch = "wasm32")]
    let _ = case_timeout_secs;
    #[cfg(target_arch = "wasm32")]
    let mut records = if canary {
        truck_craft_bench::run_canary_isolated()
    } else if semantics_gate {
        run_semantics_gate_isolated()
    } else if paper_gate || stage2_gate || generalization_gate {
        truck_craft_bench::run_gates_isolated_with_rss(
            paper_gate,
            stage2_gate,
            generalization_gate,
            isolate_rss || generalization_gate,
        )
    } else if suites.is_empty() {
        run_all()
    } else {
        run_suites(&suites)
    };
    let oracle_steps = if oracle_steps.is_empty() && oracle_requested {
        std::env::var("TRUCK_CRAFT_ORACLE_STEP")
            .ok()
            .map(|paths| {
                paths
                    .split(';')
                    .filter(|path| !path.is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_else(discover_roundtrip_steps)
    } else {
        oracle_steps
    };
    let oracles = if oracle_requested {
        if oracle_steps.is_empty() {
            run_oracles(&[String::new()])
                .into_iter()
                .map(|mut record| {
                    record.input = None;
                    record.detail =
                        "no STEP files supplied; pass --oracle-step or set TRUCK_CRAFT_ORACLE_STEP"
                            .to_owned();
                    record
                })
                .collect()
        } else {
            run_oracles(&oracle_steps)
        }
    } else {
        Vec::new()
    };
    if oracle_requested {
        apply_external_volume_gate(&mut records, &oracles);
    }
    let ssi_corpus = if ssi_requested || paper_gate {
        run_ssi_corpus()
    } else {
        Vec::new()
    };
    println!("{}", summary_report(&records));
    println!();
    println!("{}", markdown_report_with_ssi(&records, &ssi_corpus));
    for record in &records {
        if let Some(repro) = &record.minimized_repro {
            println!(
                "- minimized_repro {}: parameter={} seed={:#x} signature={} steps={}",
                record.id, repro.parameter, repro.seed, repro.signature, repro.steps
            );
        }
    }
    if !oracles.is_empty() {
        println!("\nExternal oracles:");
        oracles.iter().for_each(|record| {
            println!(
                "- {} {} [{}]: {}",
                record.outcome.to_uppercase(),
                record.oracle,
                record.input.as_deref().unwrap_or("no input"),
                record.detail
            );
        });
    }
    if !ssi_corpus.is_empty() {
        print_ssi_summary(&ssi_corpus);
    }
    if let Some(path) = json_path {
        match json_report(&records, &oracles, &ssi_corpus)
            .and_then(|json| std::fs::write(&path, json).map_err(serde_json::Error::io))
        {
            Ok(()) => println!("\nJSON report: {}", path.display()),
            Err(error) => {
                eprintln!("could not write JSON report {}: {error}", path.display());
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    let case_failures = records
        .iter()
        .filter(|record| record.outcome == Outcome::Fail)
        .count();
    let oracle_failures = oracles
        .iter()
        .filter(|record| record.outcome == "fail")
        .count();
    let ssi_failures = ssi_corpus
        .iter()
        .filter(|record| record.outcome == "fail")
        .count();
    let failures = case_failures + oracle_failures + ssi_failures;
    if strict && failures > 0 {
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}

fn apply_external_volume_gate(
    records: &mut [truck_craft_bench::CaseRecord],
    oracles: &[truck_craft_bench::OracleRecord],
) {
    records
        .iter_mut()
        .filter(|record| record.suite == Suite::G && record.outcome == Outcome::Pass)
        .for_each(|record| {
            let Some(token) = record.id.strip_prefix("g/") else {
                return;
            };
            let expected = format!("roundtrip_{token}.step").to_ascii_lowercase();
            let matching: Vec<_> = oracles
                .iter()
                .filter(|oracle| {
                    oracle.input.as_deref().is_some_and(|input| {
                        std::path::Path::new(input)
                            .file_name()
                            .is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case(&expected))
                    })
                })
                .collect();
            if matching.is_empty() {
                return;
            }
            let positive_volume = matching.iter().any(|oracle| {
                oracle.outcome == "pass"
                    && oracle
                        .volume
                        .is_some_and(|volume| volume.is_finite() && volume > 0.0)
            });
            let attempted = matching.iter().any(|oracle| oracle.outcome != "skip");
            if !positive_volume && attempted {
                let summary = matching
                    .iter()
                    .map(|oracle| format!("{}={}", oracle.oracle, oracle.outcome))
                    .collect::<Vec<_>>()
                    .join(", ");
                record.outcome = Outcome::Fail;
                record.detail = format!(
                    "external-oracle gate: no oracle read a positive finite volume from {expected} ({summary}); TCB alone is not sufficient"
                );
            }
        });
}

fn print_ssi_summary(records: &[SsiCaseRecord]) {
    println!(
        "\nSSI corpus comparison (analytic_ssi for canonical pairs; nurbs_ssi for NURBS/y23_* pairs):"
    );
    ["analytic", "other_analytic", "nurbs_y23"]
        .iter()
        .for_each(|family| {
            let grouped: Vec<_> = records
                .iter()
                .filter(|record| record.family == *family)
                .collect();
            if grouped.is_empty() {
                return;
            }
            let pass = grouped
                .iter()
                .filter(|record| record.outcome == "pass")
                .count();
            let fail = grouped
                .iter()
                .filter(|record| record.outcome == "fail")
                .count();
            let skip = grouped
                .iter()
                .filter(|record| record.outcome == "skip")
                .count();
            println!(
                "- {family}: {pass} pass, {fail} fail, {skip} skip / {}",
                grouped.len()
            );
            grouped
                .iter()
                .filter(|record| record.outcome != "pass")
                .for_each(|record| {
                    println!(
                        "  - {} {}: {}",
                        record.outcome.to_uppercase(),
                        record.id,
                        record.detail
                    )
                });
        });
}

fn discover_roundtrip_steps() -> Vec<String> {
    let Ok(entries) = std::fs::read_dir("target") else {
        return Vec::new();
    };
    let mut paths: Vec<String> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with("roundtrip_"))
                && path
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("step"))
        })
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    paths.sort();
    paths
}

fn print_help() {
    println!(
        "truck-craft-bench [A|B|C|D|E|F|G|H|I|M|K|matrix|paper|stage2 ...] [--strict] [--json PATH] [--canary] [--paper-gate] [--stage2-gate] [--generalization-gate] [--semantics-gate] [--case-timeout-secs N] [--ssi-corpus] [--oracles] [--oracle-step STEP]... [--scaling] [--vertex-audit] [--diff BASE NEW] [--confirm-suspect]\n\n\
         Runs the selected suites and prints a Markdown scoreboard.\n\
         `--json PATH` writes structured results; `--oracles` enables optional STEP checks,\n\
         and `--ssi-corpus` runs supported canonical pairs in the fetched SSI corpus.\n\
         and `--oracle-step STEP` supplies a STEP file (repeatable).\n\
         `--paper-gate` runs only the paper suite, SSI corpus and named readiness hotspots.\n\
         `--stage2-gate` runs Stage 2 offset/shell/fillet contracts and prints the Stage 2 scorecard.\n\
         `--generalization-gate` runs the `gen/*` anti-overfitting torture matrices (including 16 metamorphic operators, compute-budget determinism, overlap monotonicity, offset topological events and long-chain drift) and prints the Generalization scorecard.\n\
         `--semantics-gate` runs only the isolated 6x6 surface-pair semantics matrix (Steiner Minkowski volume + analytic surface-type preservation oracles) under a 30s watchdog.\n\
         `--case-timeout-secs N` sets the hard per-worker watchdog timeout (release default: 30s for `--generalization-gate`/`--isolate-rss`, else 180s).\n\
         `--isolate-rss` reads PeakWorkingSet64 once per isolated worker for per-case RAM_BLOAT detection.\n\
         `--canary` runs a compact parallel smoke selection; `--strict` exits non-zero\n\
         when any case fails or a strict `--diff` sees a severe perf regression.\n\
         `--confirm-suspect` with `--diff` rechecks suspected severe perf cases\n\
         sequentially in isolated single-threaded workers (3x median) and only fails\n\
         a strict diff gate for regressions that remain severe.\n\
         Without explicit STEP inputs `--oracles` checks every round-trip export written to\n\
         `target/roundtrip_*.step` by the suites.\n\
         With no suite labels every suite runs."
    );
}

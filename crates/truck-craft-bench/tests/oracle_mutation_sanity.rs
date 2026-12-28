//! Bench-side mutation sanity checks for the hard timeout watchdog.

#![cfg(not(target_arch = "wasm32"))]

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use truck_craft_bench::run_command_under_watchdog;
use truck_craft_verify::FailureTriage;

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
        FailureTriage::classify(&outcome.detail, None),
        FailureTriage::TimeoutBlowup
    );
}

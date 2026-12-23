use std::fs;
use std::path::PathBuf;
use std::process::Command;

const BENCH: &str = env!("CARGO_BIN_EXE_truck-craft-bench");

fn report_path(label: &str, id: &str, millis: u64) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "truck-craft-bench-confirm-{}-{label}.json",
        std::process::id()
    ));
    let secs = millis / 1000;
    let nanos = (millis % 1000) * 1_000_000;
    let contents = format!(
        r#"{{"cases":[{{"id":"{id}","outcome":"pass","duration":{{"secs":{secs},"nanos":{nanos}}}}}],"oracles":[],"ssi_corpus":[]}}"#
    );
    fs::write(&path, contents).expect("write report fixture");
    path
}

fn clean_up(paths: &[&PathBuf]) {
    paths
        .iter()
        .for_each(|path| std::fs::remove_file(path).expect("remove report fixture"));
}

#[test]
fn default_strict_diff_still_fails_without_confirmation_flag() {
    let base = report_path("default-base", "a/coplanar_stack_equal", 1000);
    let head = report_path("default-head", "a/coplanar_stack_equal", 5000);
    let output = Command::new(BENCH)
        .arg("--strict")
        .arg("--diff")
        .arg(&base)
        .arg(&head)
        .output()
        .expect("run default strict diff");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(stdout.contains("## Severe Perf Regression"));
    assert!(!stdout.contains("## Severe Perf Confirmation"));
    assert!(stderr.contains("strict diff gate: 1 severe perf regression(s)"));
    clean_up(&[&base, &head]);
}

#[test]
fn confirm_suspect_clears_isolated_noise_under_strict_diff() {
    let base = report_path("confirm-base", "a/coplanar_stack_equal", 1000);
    let head = report_path("confirm-head", "a/coplanar_stack_equal", 5000);
    let output = Command::new(BENCH)
        .arg("--strict")
        .arg("--diff")
        .arg(&base)
        .arg(&head)
        .arg("--confirm-suspect")
        .output()
        .expect("run confirmed strict diff");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success());
    assert!(stdout.contains("## Severe Perf Confirmation (isolated, jobs=1, 3x median)"));
    assert!(stdout.contains("| `a/coplanar_stack_equal` | 1000.0 | 5000.0 |"));
    assert!(stdout.contains("| not confirmed (noise) |"));
    assert!(stdout.contains("Confirmed severe perf regressions: 0 of 1 suspected."));
    assert!(!stderr.contains("strict diff gate"));
    clean_up(&[&base, &head]);
}

#[test]
fn confirm_suspect_requires_diff_flag() {
    let output = Command::new(BENCH)
        .arg("--confirm-suspect")
        .output()
        .expect("run flag validation");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr.contains("--confirm-suspect requires --diff"));
}

#[test]
fn help_documents_confirm_suspect() {
    let output = Command::new(BENCH)
        .arg("--help")
        .output()
        .expect("run help");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success());
    assert!(stdout.contains("--confirm-suspect"));
    assert!(stdout.contains("isolated single-threaded workers (3x median)"));
}

//! Command-line entry point for the `truck-craft` benchmark harness.

use truck_craft_bench::{Outcome, Suite, markdown_report, run_all, run_suites, summary_report};

fn main() -> std::process::ExitCode {
    let mut suites = Vec::new();
    let mut strict = false;
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--strict" => strict = true,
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
    let records = if suites.is_empty() {
        run_all()
    } else {
        run_suites(&suites)
    };
    println!("{}", summary_report(&records));
    println!();
    println!("{}", markdown_report(&records));
    let failures = records
        .iter()
        .filter(|record| record.outcome == Outcome::Fail)
        .count();
    if strict && failures > 0 {
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}

fn print_help() {
    println!(
        "truck-craft-bench [A|B|C|D ...] [--strict]\n\n\
         Runs the selected suites and prints a Markdown scoreboard.\n\
         With no suite labels every suite runs. `--strict` exits non-zero when any case fails."
    );
}

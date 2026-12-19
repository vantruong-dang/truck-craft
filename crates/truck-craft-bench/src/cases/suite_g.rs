//! Suite G: public STEP corpus ingestion.

use crate::{BenchCase, Suite};
use monstertruck_io::step::load::Table;
use std::{path::PathBuf, result::Result};

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("g/", $name),
            suite: Suite::G,
            description: $description,
            run: $run,
        }
    };
}

/// Returns four real-world STEP ingestion cases from the configured corpus.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!("abc_0000", "ABC Dataset STEP import: abc-0000", || {
            parse_step("abc-0000.step")
        }),
        case!("abc_0006", "ABC Dataset STEP import: abc-0006", || {
            parse_step("abc-0006.step")
        }),
        case!("abc_0008", "ABC Dataset STEP import: abc-0008", || {
            parse_step("abc-0008.step")
        }),
        case!("abc_0035", "ABC Dataset STEP import: abc-0035", || {
            parse_step("abc-0035.step")
        }),
    ]
}

fn parse_step(name: &str) -> Result<(), String> {
    let Some(root) = std::env::var_os("TRUCK_CRAFT_STEP_CORPUS") else {
        return Err(
            "SKIP: set TRUCK_CRAFT_STEP_CORPUS to a directory containing the ABC STEP fixtures"
                .to_owned(),
        );
    };
    let path = PathBuf::from(root).join(name);
    if !path.is_file() {
        return Err(format!(
            "SKIP: STEP fixture is not present: {}",
            path.display()
        ));
    }
    let source = std::fs::read_to_string(&path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    let table = Table::from_step(&source)
        .map_err(|error| format!("{} failed STEP parsing: {error}", path.display()))?;
    if table.shell.is_empty() {
        Err(format!("{} parsed without any shells", path.display()))
    } else {
        Ok(())
    }
}

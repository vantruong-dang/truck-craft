//! Suite F: deterministic seeded perturbation fuzzing.

use super::super::check::{PLANAR_TOL, assert_valid_solid, cuboid, describe_error};
use crate::check::boolean_or as or;
use crate::{BenchCase, Suite};
use std::result::Result;

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("f/", $name),
            suite: Suite::F,
            description: $description,
            run: $run,
        }
    };
}

/// Returns twelve reproducible perturbed box-union cases from a fixed LCG seed.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "seed_5eed0001",
            "LCG seed 0x5eed0001; three-axis translated box union",
            || perturbed_union(0x5eed_0001)
        ),
        case!(
            "seed_5eed0002",
            "LCG seed 0x5eed0002; three-axis translated box union",
            || perturbed_union(0x5eed_0002)
        ),
        case!(
            "seed_5eed0003",
            "LCG seed 0x5eed0003; three-axis translated box union",
            || perturbed_union(0x5eed_0003)
        ),
        case!(
            "seed_5eed0004",
            "LCG seed 0x5eed0004; three-axis translated box union",
            || perturbed_union(0x5eed_0004)
        ),
        case!(
            "seed_5eed0005",
            "LCG seed 0x5eed0005; three-axis translated box union",
            || perturbed_union(0x5eed_0005)
        ),
        case!(
            "seed_5eed0006",
            "LCG seed 0x5eed0006; three-axis translated box union",
            || perturbed_union(0x5eed_0006)
        ),
        case!(
            "seed_5eed0007",
            "LCG seed 0x5eed0007; three-axis translated box union",
            || perturbed_union(0x5eed_0007)
        ),
        case!(
            "seed_5eed0008",
            "LCG seed 0x5eed0008; three-axis translated box union",
            || perturbed_union(0x5eed_0008)
        ),
        case!(
            "seed_5eed0009",
            "LCG seed 0x5eed0009; three-axis translated box union",
            || perturbed_union(0x5eed_0009)
        ),
        case!(
            "seed_5eed000a",
            "LCG seed 0x5eed000a; three-axis translated box union",
            || perturbed_union(0x5eed_000a)
        ),
        case!(
            "seed_5eed000b",
            "LCG seed 0x5eed000b; three-axis translated box union",
            || perturbed_union(0x5eed_000b)
        ),
        case!(
            "seed_5eed000c",
            "LCG seed 0x5eed000c; three-axis translated box union",
            || perturbed_union(0x5eed_000c)
        ),
    ]
}

fn perturbed_union(seed: u64) -> Result<(), String> {
    let mut state = seed;
    let [dx, dy, dz] = std::array::from_fn(|_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        0.1 + ((state >> 32) as u32 as f64 / u32::MAX as f64) * 0.8
    });
    let left = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let right = cuboid([dx, dy, dz], [dx + 1.0, dy + 1.0, dz + 1.0]);
    let intersection = (1.0 - dx) * (1.0 - dy) * (1.0 - dz);
    let expected = 2.0 - intersection;
    let result = or(&left, &right, PLANAR_TOL)
        .map_err(|error| format!("seed {seed:#x}: union failed: {}", describe_error(&error)))?;
    assert_valid_solid(
        &format!("seed {seed:#x} offsets ({dx:.9}, {dy:.9}, {dz:.9})"),
        &result,
        expected,
        0.03,
        0.005,
    )
}

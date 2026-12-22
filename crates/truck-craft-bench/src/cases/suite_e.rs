//! Suite E: chained Boolean stability and thin-sliver sensitivity.

use super::super::check::{PLANAR_TOL, assert_valid_solid, cuboid, describe_error};
use crate::check::boolean_or as or;
use crate::{BenchCase, Suite};
use std::result::Result;

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("e/", $name),
            suite: Suite::E,
            description: $description,
            run: $run,
        }
    };
}

/// Returns sequential union cases with increasing chain length.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "chain_union_03",
            "3 sequential overlapping box unions",
            || chained_union(3)
        ),
        case!(
            "chain_union_04",
            "4 sequential overlapping box unions",
            || chained_union(4)
        ),
        case!(
            "chain_union_05",
            "5 sequential overlapping box unions",
            || chained_union(5)
        ),
        case!(
            "chain_union_06",
            "6 sequential overlapping box unions",
            || chained_union(6)
        ),
        case!(
            "chain_union_07",
            "7 sequential overlapping box unions",
            || chained_union(7)
        ),
        case!(
            "chain_union_08",
            "8 sequential overlapping box unions",
            || chained_union(8)
        ),
        case!(
            "chain_union_09",
            "9 sequential overlapping box unions",
            || chained_union(9)
        ),
        case!(
            "chain_union_10",
            "10 sequential overlapping box unions",
            || chained_union(10)
        ),
        case!(
            "sliver_union_1e2",
            "box union with a 1e-2 mm sliver overlap",
            || sliver_union(1.0e-2)
        ),
        case!(
            "sliver_union_1e3",
            "box union with a 1e-3 mm sliver overlap",
            || sliver_union(1.0e-3)
        ),
        case!(
            "sliver_union_1e4",
            "box union with a 1e-4 mm sliver overlap",
            || sliver_union(1.0e-4)
        ),
        case!(
            "sliver_union_1e6",
            "box union with a 1e-6 mm sliver overlap",
            || sliver_union(1.0e-6)
        ),
    ]
}

fn sliver_union(width: f64) -> Result<(), String> {
    let left = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let right = cuboid([1.0 - width, 0.0, 0.0], [2.0 - width, 1.0, 1.0]);
    let result = or(&left, &right, PLANAR_TOL).map_err(|error| {
        format!(
            "overlap width {width:.3e} mm union failed: {}",
            describe_error(&error)
        )
    })?;
    assert_valid_solid(
        &format!("sliver overlap width {width:.3e} mm"),
        &result,
        2.0 - width,
        1.0e-5,
        0.002,
    )
}

fn chained_union(count: usize) -> Result<(), String> {
    let solids = (0..count)
        .map(|index| {
            let x = index as f64 * 0.8;
            cuboid([x, 0.0, 0.0], [x + 1.0, 1.0, 1.0])
        })
        .collect::<Vec<_>>();
    let first = solids
        .first()
        .cloned()
        .ok_or_else(|| "chain has no seed solid".to_owned())?;
    let result = solids.iter().skip(1).try_fold(first, |current, next| {
        or(&current, next, PLANAR_TOL)
            .map_err(|error| format!("union step failed: {}", describe_error(&error)))
    })?;
    let expected = 1.0 + 0.8 * (count - 1) as f64;
    assert_valid_solid(
        &format!("{count}-step chained union"),
        &result,
        expected,
        0.02,
        0.005,
    )
}

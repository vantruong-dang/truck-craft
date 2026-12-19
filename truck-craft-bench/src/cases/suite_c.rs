//! Suite C: stress, near-miss and timing regressions.

use super::super::check::{PLANAR_TOL, assert_valid_solid, cuboid, cylinder_z, describe_error};
use crate::BenchCase;
use crate::Suite;
use monstertruck_solid::{difference, or};
use std::f64::consts::PI;
use std::result::Result;

/// Returns all Suite C cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        BenchCase {
            id: "c/plate_grid_holes_16",
            suite: Suite::C,
            description: "16 sequential small holes through a large plate",
            run: plate_grid_holes,
        },
        BenchCase {
            id: "c/near_miss_gap_1e4",
            suite: Suite::C,
            description: "two cubes separated by a 1e-4 mm gap",
            run: || near_miss_gap(1.0e-4),
        },
        BenchCase {
            id: "c/near_miss_gap_5e4",
            suite: Suite::C,
            description: "two cubes separated by a 5e-4 mm gap",
            run: || near_miss_gap(5.0e-4),
        },
        BenchCase {
            id: "c/near_miss_gap_1e3",
            suite: Suite::C,
            description: "two cubes separated by a 1e-3 mm gap",
            run: || near_miss_gap(1.0e-3),
        },
        BenchCase {
            id: "c/near_miss_overlap_1e4",
            suite: Suite::C,
            description: "two cubes overlapping by 1e-4 mm",
            run: || near_miss_overlap(1.0e-4),
        },
        BenchCase {
            id: "c/cylinder_cross_seam",
            suite: Suite::C,
            description: "box subtraction crossing the Z cylinder seam",
            run: cylinder_cross_seam,
        },
    ]
}

fn plate_grid_holes() -> Result<(), String> {
    let mut solid = cuboid([0.0, 0.0, 0.0], [80.0, 50.0, 2.0]);
    let radius = 0.4;
    let xs = [16.0, 32.0, 48.0, 64.0];
    let ys = [10.0, 20.0, 30.0, 40.0];
    for x in xs {
        for y in ys {
            let drill = cylinder_z(x, y, -0.1, radius, 2.2, 8)?;
            solid = difference(&solid, &drill, PLANAR_TOL).map_err(|error| {
                format!("hole at ({x}, {y}) failed: {}", describe_error(&error))
            })?;
        }
    }
    let hole_volume = 16.0 * PI * radius * radius * 2.0;
    let expected = 80.0 * 50.0 * 2.0 - hole_volume;
    let relative_tolerance = 0.02 * hole_volume / expected;
    assert_valid_solid(
        "16-hole plate",
        &solid,
        expected,
        relative_tolerance,
        0.0005,
    )
}

fn near_miss_gap(gap: f64) -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([10.0 + gap, 0.0, 0.0], [20.0 + gap, 10.0, 10.0]);
    let result = or(&a, &b, PLANAR_TOL).map_err(|error| {
        format!(
            "near-miss gap {gap:e} union failed: {}",
            describe_error(&error)
        )
    })?;
    assert_valid_solid(
        &format!("near-miss gap {gap:e}"),
        &result,
        2000.0,
        1.0e-6,
        0.01,
    )
}

fn near_miss_overlap(overlap: f64) -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([10.0 - overlap, 0.0, 0.0], [20.0 - overlap, 10.0, 10.0]);
    let expected = 2000.0 - 100.0 * overlap;
    let result = or(&a, &b, PLANAR_TOL).map_err(|error| {
        format!(
            "near-miss overlap {overlap:e} union failed: {}",
            describe_error(&error)
        )
    })?;
    // Allow the kernel's own merge tolerance to absorb the sliver.
    assert_valid_solid(
        &format!("near-miss overlap {overlap:e}"),
        &result,
        expected,
        1.0e-5,
        0.01,
    )
}

fn cylinder_cross_seam() -> Result<(), String> {
    let cylinder = cylinder_z(0.0, 0.0, 0.0, 5.0, 10.0, 8)?;
    let tool = cuboid([0.0, -2.0, 3.0], [10.0, 2.0, 7.0]);
    let half_chord_integral = 2.0 * 21.0_f64.sqrt() + 25.0 * 0.4_f64.asin();
    let removed = 4.0 * half_chord_integral;
    let expected = PI * 25.0 * 10.0 - removed;
    let result = difference(&cylinder, &tool, PLANAR_TOL)
        .map_err(|error| format!("cylinder seam cut failed: {}", describe_error(&error)))?;
    assert_valid_solid("cylinder seam cut", &result, expected, 5.0e-3, 0.01)
}

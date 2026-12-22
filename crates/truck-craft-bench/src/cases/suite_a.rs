//! Suite A: coplanar, flush-face and small-hole regressions.

use super::super::check::{PLANAR_TOL, assert_valid_solid, cuboid, cylinder_z, describe_error};
use crate::BenchCase;
use crate::Suite;
use crate::check::{boolean_difference as difference, boolean_or as or};
use std::f64::consts::PI;
use std::result::Result;
use truck_craft_modeling::*;

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("a/", $name),
            suite: Suite::A,
            description: $description,
            run: $run,
        }
    };
}

/// Returns all Suite A cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "coplanar_stack_equal",
            "union of equal cubes sharing a full face",
            stack_equal
        ),
        case!(
            "coplanar_stack_smaller_centered",
            "smaller cube stacked on the centre of a shared face",
            stack_smaller_centered
        ),
        case!(
            "coplanar_stack_flush_edges",
            "smaller cube stacked flush to two side faces",
            stack_flush_edges
        ),
        case!(
            "coplanar_notch_top_corner",
            "notch cut through the top face flush to two side faces",
            notch_top_corner
        ),
        case!(
            "coplanar_pocket_top_center",
            "pocket cut through the top face away from all side faces",
            pocket_top_center
        ),
        case!(
            "coplanar_tunnel_flush_side",
            "through tunnel flush to one side face",
            tunnel_flush_side
        ),
        case!(
            "small_hole_scale_0_01",
            "0.8 mm hole through an 80x50x2 plate at scale 0.01",
            || small_hole(0.01)
        ),
        case!(
            "small_hole_scale_1",
            "0.8 mm hole through an 80x50x2 plate at scale 1",
            || small_hole(1.0)
        ),
        case!(
            "small_hole_scale_100",
            "0.8 mm hole through an 80x50x2 plate at scale 100",
            || small_hole(100.0)
        ),
        case!(
            "annular_boss_union",
            "annular boss unioned onto a plate face",
            annular_boss_union
        ),
        case!(
            "coplanar_gap_2e16",
            "two cubes separated by a 2e-16 gap",
            || near_coplanar_shift(2.0e-16)
        ),
        case!(
            "coplanar_overlap_2e16",
            "two cubes overlapping by 2e-16",
            || near_coplanar_shift(-2.0e-16)
        ),
    ]
}

fn union_checked(
    label: &str,
    a: &Solid,
    b: &Solid,
    expected_volume: f64,
    relative_tolerance: f64,
    tol: f64,
    mesh_tolerance: f64,
) -> Result<(), String> {
    let result = or(a, b, tol)
        .map_err(|error| format!("{label}: union failed: {}", describe_error(&error)))?;
    assert_valid_solid(
        label,
        &result,
        expected_volume,
        relative_tolerance,
        mesh_tolerance,
    )
}

fn difference_checked(
    label: &str,
    a: &Solid,
    b: &Solid,
    expected_volume: f64,
    relative_tolerance: f64,
    tol: f64,
    mesh_tolerance: f64,
) -> Result<(), String> {
    let result = difference(a, b, tol)
        .map_err(|error| format!("{label}: difference failed: {}", describe_error(&error)))?;
    assert_valid_solid(
        label,
        &result,
        expected_volume,
        relative_tolerance,
        mesh_tolerance,
    )
}

fn stack_equal() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([0.0, 0.0, 10.0], [10.0, 10.0, 20.0]);
    union_checked(
        "equal stacked cubes",
        &a,
        &b,
        2000.0,
        1.0e-6,
        PLANAR_TOL,
        0.01,
    )
}

fn stack_smaller_centered() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([2.5, 2.5, 10.0], [7.5, 7.5, 15.0]);
    union_checked(
        "centered smaller stacked cube",
        &a,
        &b,
        1125.0,
        1.0e-6,
        PLANAR_TOL,
        0.01,
    )
}

fn stack_flush_edges() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([0.0, 0.0, 10.0], [4.0, 6.0, 14.0]);
    union_checked(
        "edge-flush stacked cube",
        &a,
        &b,
        1096.0,
        1.0e-6,
        PLANAR_TOL,
        0.01,
    )
}

fn notch_top_corner() -> Result<(), String> {
    let plate = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let tool = cuboid([0.0, 0.0, 8.0], [4.0, 4.0, 12.0]);
    difference_checked(
        "top-corner notch",
        &plate,
        &tool,
        968.0,
        1.0e-6,
        PLANAR_TOL,
        0.01,
    )
}

fn pocket_top_center() -> Result<(), String> {
    let plate = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let tool = cuboid([3.0, 3.0, 8.0], [7.0, 7.0, 12.0]);
    difference_checked(
        "top-centre pocket",
        &plate,
        &tool,
        968.0,
        1.0e-6,
        PLANAR_TOL,
        0.01,
    )
}

fn tunnel_flush_side() -> Result<(), String> {
    let plate = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let tool = cuboid([0.0, 3.0, 3.0], [12.0, 7.0, 7.0]);
    difference_checked(
        "side-flush tunnel",
        &plate,
        &tool,
        840.0,
        1.0e-6,
        PLANAR_TOL,
        0.01,
    )
}

fn small_hole(scale: f64) -> Result<(), String> {
    let thickness = 2.0 * scale;
    let radius = 0.4 * scale;
    let plate = cuboid([0.0, 0.0, 0.0], [80.0 * scale, 50.0 * scale, thickness]);
    let drill = cylinder_z(
        40.0 * scale,
        25.0 * scale,
        -0.1 * scale,
        radius,
        thickness + 0.2 * scale,
        8,
    )?;
    let hole_volume = PI * radius * radius * thickness;
    let expected = 80.0 * 50.0 * 2.0 * scale.powi(3) - hole_volume;
    let relative_tolerance = 0.01 * hole_volume / expected;
    difference_checked(
        &format!("small hole at scale {scale}"),
        &plate,
        &drill,
        expected,
        relative_tolerance,
        0.05 * scale,
        0.0005 * scale,
    )
}

fn annular_boss_union() -> Result<(), String> {
    let plate = cuboid([-10.0, -10.0, 0.0], [10.0, 10.0, 2.0]);
    let outer = cylinder_z(0.0, 0.0, 2.0, 5.0, 3.0, 8)?;
    let inner = cylinder_z(0.0, 0.0, 1.9, 2.0, 3.2, 8)?;
    let ring = difference(&outer, &inner, PLANAR_TOL)
        .map_err(|error| format!("annular boss ring failed: {}", describe_error(&error)))?;
    let expected = 800.0 + PI * (25.0 - 4.0) * 3.0;
    union_checked(
        "annular boss union",
        &plate,
        &ring,
        expected,
        2.0e-3,
        PLANAR_TOL,
        0.01,
    )
}

fn near_coplanar_shift(offset: f64) -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([10.0 + offset, 0.0, 0.0], [20.0 + offset, 10.0, 10.0]);
    let label = if offset >= 0.0 {
        "2e-16 coplanar gap"
    } else {
        "2e-16 coplanar overlap"
    };
    union_checked(label, &a, &b, 2000.0, 1.0e-6, PLANAR_TOL, 0.01)
}

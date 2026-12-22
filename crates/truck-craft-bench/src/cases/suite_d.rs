//! Suite D: STEP round-trip, determinism and fail-closed gates.

use super::super::check::{PLANAR_TOL, assert_valid_solid, cuboid, cylinder_z, describe_error};
use crate::BenchCase;
use crate::Suite;
use crate::check::{boolean_difference as difference, boolean_or as or};
use std::f64::consts::PI;
use std::result::Result;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::ShapeOpsError;

/// Returns all Suite D cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        BenchCase {
            id: "d/step_roundtrip_cube",
            suite: Suite::D,
            description: "cube compresses, saves to STEP and reloads a shell",
            run: step_roundtrip_cube,
        },
        BenchCase {
            id: "d/step_roundtrip_punched_cube",
            suite: Suite::D,
            description: "boolean punched cube survives STEP save and reload",
            run: step_roundtrip_punched_cube,
        },
        BenchCase {
            id: "d/fail_closed_invalid_tolerance",
            suite: Suite::D,
            description: "non-positive boolean tolerance must return a typed error",
            run: fail_closed_invalid_tolerance,
        },
        BenchCase {
            id: "d/repeat_union_determinism",
            suite: Suite::D,
            description: "repeating the same union gives identical counts and volume",
            run: repeat_union_determinism,
        },
    ]
}

fn roundtrip(label: &str, solid: &Solid) -> Result<(usize, usize), String> {
    let compressed = solid.compress();
    let step = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-bench".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    if !step.starts_with("ISO-10303-21;") {
        return Err(format!(
            "{label}: STEP output lacks the ISO-10303-21 header"
        ));
    }
    if !step.contains("MANIFOLD_SOLID_BREP") {
        return Err(format!("{label}: STEP output has no MANIFOLD_SOLID_BREP"));
    }
    let table = Table::from_step(&step)
        .map_err(|error| format!("{label}: emitted STEP does not parse: {error}"))?;
    let shell = table
        .shell
        .values()
        .next()
        .ok_or_else(|| format!("{label}: reloaded STEP table contains no shell"))?;
    let reloaded = table
        .to_compressed_shell(shell)
        .map_err(|error| format!("{label}: reloaded STEP shell does not convert: {error}"))?;
    if reloaded.faces.is_empty() {
        return Err(format!("{label}: reloaded STEP shell has no faces"));
    }
    Ok((table.shell.len(), reloaded.faces.len()))
}

fn step_roundtrip_cube() -> Result<(), String> {
    let cube = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let (shells, faces) = roundtrip("cube", &cube)?;
    if shells != 1 || faces != 6 {
        return Err(format!(
            "cube round-trip changed topology: shells {shells}, faces {faces}, expected 1 and 6"
        ));
    }
    Ok(())
}

fn step_roundtrip_punched_cube() -> Result<(), String> {
    let cube = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let drill = cylinder_z(5.0, 5.0, -1.0, 3.0, 12.0, 8)?;
    let punched = difference(&cube, &drill, PLANAR_TOL)
        .map_err(|error| format!("punched cube boolean failed: {}", describe_error(&error)))?;
    let expected = 1000.0 - PI * 9.0 * 10.0;
    assert_valid_solid("punched cube", &punched, expected, 5.0e-3, 0.01)?;
    let (shells, faces) = roundtrip("punched cube", &punched)?;
    if shells == 0 || faces == 0 {
        return Err(format!(
            "punched cube round-trip is empty: shells {shells}, faces {faces}"
        ));
    }
    Ok(())
}

fn fail_closed_invalid_tolerance() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([5.0, 5.0, 5.0], [15.0, 15.0, 15.0]);
    match or(&a, &b, 0.0) {
        Err(ShapeOpsError::InvalidTolerance) => Ok(()),
        Err(other) => Err(format!(
            "zero tolerance returned the wrong error: {}",
            describe_error(&other)
        )),
        Ok(solid) => Err(format!(
            "zero tolerance returned Ok with {} shells instead of a typed error",
            solid.boundaries().len()
        )),
    }
}

fn solid_signature(solid: &Solid) -> (usize, usize, usize, usize, u64) {
    let faces = solid.face_iter().count();
    let edges = solid.edge_iter().count();
    let vertices = solid.vertex_iter().count();
    let volume = solid.triangulation(0.01).to_polygon().volume();
    (
        solid.boundaries().len(),
        faces,
        edges,
        vertices,
        volume.to_bits(),
    )
}

fn repeat_union_determinism() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([5.0, 0.0, 0.0], [20.0, 10.0, 10.0]);
    let first = union_once(&a, &b, "first")?;
    let second = union_once(&a, &b, "second")?;
    let first_signature = solid_signature(&first);
    let second_signature = solid_signature(&second);
    if first_signature != second_signature {
        return Err(format!(
            "repeated union differed: {first_signature:?} vs {second_signature:?}"
        ));
    }
    Ok(())
}

fn union_once(a: &Solid, b: &Solid, label: &str) -> Result<Solid, String> {
    let solid = or(a, b, PLANAR_TOL)
        .map_err(|error| format!("{label} union failed: {}", describe_error(&error)))?;
    assert_valid_solid(label, &solid, 2000.0, 1.0e-6, 0.01)?;
    Ok(solid)
}

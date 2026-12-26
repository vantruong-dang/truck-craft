//! Suite Stage2: specification-first contracts for the Stage 2 operators.
//!
//! Cases use only the public 0.1.2 API. A missing operator is reported as an
//! explicit fail-closed failure; an accepted result that violates the volume
//! or boundary contract is reported with the silent-wrong signature.

use super::super::check::{assert_valid_solid, cuboid, cylinder_z};
use super::suite_h::planar_face_on_plane;
use super::suite_matrix;
use crate::{BenchCase, Suite};
use std::f64::consts::PI;
use std::result::Result;
use truck_craft_solid::shell_solid;

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("stage2/", $name),
            suite: Suite::Stage2,
            description: $description,
            run: $run,
        }
    };
}

/// Returns all Stage 2 specification cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "offset_adjacent_open_faces",
            "2A.2: inward shell of a block with two adjacent open faces sharing an edge",
            offset_adjacent_open_faces
        ),
        case!(
            "offset_vanished_face_topology",
            "2A.2: shell thickness collapses the inner cavity to a vanished face",
            offset_vanished_face_topology
        ),
        case!(
            "offset_curved_shells_and_rims",
            "2A.2: curved cylinder shell and rim thickness contract",
            offset_curved_shells_and_rims
        ),
        case!(
            "fillet_chamfer_valence_contract",
            "2B: valence-3/4 vertex blends and chamfer C1 contract",
            fillet_chamfer_valence_contract
        ),
    ]
}

fn require_shell_result(
    label: &str,
    result: Result<truck_craft_modeling::Solid, truck_craft_solid::ShellError>,
    expected_volume: f64,
    tolerance: f64,
) -> Result<(), String> {
    match result {
        Err(error) => Err(format!("{label}: fail-closed: {error}")),
        Ok(solid) => assert_valid_solid(label, &solid, expected_volume, tolerance, 0.02)
            .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {label}: {error}")),
    }
}

fn offset_adjacent_open_faces() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let top = planar_face_on_plane(&block, "stage2 box top", 2, 6.0)?;
    let front = planar_face_on_plane(&block, "stage2 box front", 1, 0.0)?;
    let result = shell_solid(&block, &[top, front], 1.0);
    require_shell_result("stage2 offset_adjacent_open_faces", result, 200.0, 1.0e-3)
}

fn offset_vanished_face_topology() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let top = planar_face_on_plane(&block, "stage2 vanished box top", 2, 6.0)?;
    let result = shell_solid(&block, &[top], 4.0);
    require_shell_result(
        "stage2 offset_vanished_face_topology",
        result,
        480.0,
        2.0e-3,
    )
}

fn offset_curved_shells_and_rims() -> Result<(), String> {
    let cylinder = cylinder_z(0.0, 0.0, 0.0, 5.0, 10.0, 16)?;
    let top = planar_face_on_plane(&cylinder, "stage2 cylinder top", 2, 10.0)?;
    let result = shell_solid(&cylinder, &[top], 1.0);
    let expected_volume = PI * (25.0 * 10.0 - 16.0 * 9.0);
    require_shell_result(
        "stage2 offset_curved_shells_and_rims",
        result,
        expected_volume,
        2.0e-3,
    )
}

fn fillet_chamfer_valence_contract() -> Result<(), String> {
    suite_matrix::fillet_c1_vertex_blend_contract()
}

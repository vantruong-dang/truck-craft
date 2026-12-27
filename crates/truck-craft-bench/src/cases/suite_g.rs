//! Suite G: real-world STEP ingestion plus ABC STEP Boolean and Fillet round-trip.
//!
//! The first four cases import the ABC Dataset STEP fixtures. The next four cut a
//! box or cylinder through a valid intersection zone of each loaded ABC model and
//! re-export the result to STEP for cross-checking against `solidcraft-cli 0.68.0`
//! and `wsl gmsh` (round-trip files live in `target/roundtrip_*.step`). The last
//! two fillet a multi-edge chain and round-trip through STEP.
use super::super::check::{audit_solid, cuboid, cylinder_z, describe_error, unique_edges};
use crate::check::boolean_difference as difference;
use crate::step_load::load_step_bodies;
use crate::{BenchCase, Suite};
use std::path::{Path, PathBuf};
use std::result::Result;
use truck_craft_io::step::load::Table;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;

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

/// Returns all Suite G cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        // Keep the four original ABC STEP ingestion cases exactly as they were.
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
        // ABC STEP Boolean round-trip: cut a box or cylinder through the loaded model.
        case!(
            "abc_0000_boolean_cut",
            "ABC abc-0000: box cut through the model centre, round-trip to STEP",
            || abc_boolean_cut("abc-0000.step", true)
        ),
        case!(
            "abc_0006_boolean_cut",
            "ABC abc-0006: box cut through the model centre, round-trip to STEP",
            || abc_boolean_cut("abc-0006.step", true)
        ),
        case!(
            "abc_0008_boolean_cut",
            "ABC abc-0008: cylinder cut through the model centre, round-trip to STEP",
            || abc_boolean_cut("abc-0008.step", false)
        ),
        case!(
            "abc_0035_boolean_cut",
            "ABC abc-0035: box cut through the model centre, round-trip to STEP",
            || abc_boolean_cut("abc-0035.step", true)
        ),
        // STEP / multi-face fillet round-trip.
        case!(
            "step_fillet_multi_edge_roundtrip",
            "plate with all four top edges filleted, exported and re-imported",
            step_fillet_multi_edge_roundtrip
        ),
        case!(
            "abc_0006_fillet_roundtrip",
            "ABC abc-0006: fillet the top-face edge loop, round-trip to STEP",
            || abc_fillet_roundtrip("abc-0006.step")
        ),
    ]
}

fn fixture(name: &str) -> Result<PathBuf, String> {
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
    Ok(path)
}

/// The original STEP ingestion gate: the table parses and exposes shells.
fn parse_step(name: &str) -> Result<(), String> {
    let path = fixture(name)?;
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

/// Cuts a box or cylinder through the model centre, then re-exports the result
/// to STEP in `target/` for external oracle cross-checking.
fn abc_boolean_cut(name: &str, use_box: bool) -> Result<(), String> {
    let path = fixture(name)?;
    let solids = load_step_bodies(&path)?;
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for solid in &solids {
        let mesh = solid.triangulation(0.01).to_polygon();
        for p in mesh.positions() {
            min[0] = min[0].min(p.x);
            min[1] = min[1].min(p.y);
            min[2] = min[2].min(p.z);
            max[0] = max[0].max(p.x);
            max[1] = max[1].max(p.y);
            max[2] = max[2].max(p.z);
        }
    }
    let cx = (min[0] + max[0]) / 2.0;
    let cy = (min[1] + max[1]) / 2.0;
    let dx = (max[0] - min[0]).max(f64::MIN_POSITIVE);
    let dy = (max[1] - min[1]).max(f64::MIN_POSITIVE);
    let dz = (max[2] - min[2]).max(f64::MIN_POSITIVE);
    let characteristic = dx.max(dy).max(dz);
    let combined = Solid::try_new(
        solids
            .into_iter()
            .flat_map(|solid| solid.into_boundaries())
            .collect::<Vec<_>>(),
    )
    .map_err(|error| format!("{name}: merged solid is invalid: {error:?}"))?;
    // Source geometry is dirty third-party STEP: measure it by tessellation only.
    let original_volume = mesh_volume(&combined);
    let tool = if use_box {
        cuboid(
            [cx - dx * 0.25, cy - dy * 0.25, min[2] - dz * 0.1],
            [cx + dx * 0.25, cy + dy * 0.25, max[2] + dz * 0.1],
        )
    } else {
        cylinder_z(cx, cy, min[2] - dz * 0.1, dx.min(dy) * 0.25, dz * 1.2, 16)?
    };
    let tool_volume = mesh_volume(&tool);
    // ABC models carry metre-scale coordinates, so absolute tolerances are
    // meaningless; scale the boolean tolerance to the model and try a ladder.
    let tolerances = [
        characteristic * 1.0e-3,
        characteristic * 3.0e-3,
        characteristic * 1.0e-4,
        characteristic * 1.0e-5,
    ];
    let mut result = None;
    let mut errors = Vec::new();
    for tolerance in tolerances {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            difference(&combined, &tool, tolerance)
        }));
        match outcome {
            Ok(Ok(cut)) => {
                result = Some(cut);
                break;
            }
            Ok(Err(error)) => {
                errors.push(format!("tol={tolerance:.3e}: {}", describe_error(&error)))
            }
            Err(payload) => {
                let detail = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| {
                        payload
                            .downcast_ref::<&str>()
                            .map(|text| (*text).to_owned())
                    })
                    .unwrap_or_else(|| "non-string panic payload".to_owned());
                errors.push(format!("tol={tolerance:.3e}: PANIC {detail}"));
            }
        }
    }
    let Some(result) = result else {
        return Err(format!(
            "{name}: boolean cut failed at every tolerance ({})",
            errors.join("; ")
        ));
    };
    let export = write_step(&format!("{}_boolean_cut", step_token(name)), &result);
    let audit = audit_solid(&format!("{name} boolean cut"), &result, 0.01).map_err(|error| {
        format!(
            "{error} (shells={}, mesh_volume={:.9e}, source_volume={:.9e}, {})",
            result.boundaries().len(),
            mesh_volume(&result),
            original_volume,
            match &export {
                Ok(path) => format!("exported {}", path.display()),
                Err(error) => format!("export skipped: {error}"),
            }
        )
    })?;
    let cut_volume = audit.volume;
    let removed = original_volume - cut_volume;
    if removed <= 0.0 {
        return Err(format!(
            "{name}: boolean cut removed no material (volume {cut_volume:.9e}, original {original_volume:.9e})"
        ));
    }
    if removed > tool_volume * 1.02 {
        return Err(format!(
            "{name}: boolean cut removed {removed:.9e}, more than the tool volume {tool_volume:.9e}"
        ));
    }
    if !audit.geometrically_consistent {
        return Err(format!(
            "{name}: boolean cut is closed and TCB-valid (volume {cut_volume:.9e}, removed {removed:.9e}) but fails is_geometric_consistent"
        ));
    }
    export?;
    Ok(())
}

/// Fillets all four top edges of a plate as one closed multi-edge chain, checks
/// the expected material removal, then exports and re-imports the STEP.
fn step_fillet_multi_edge_roundtrip() -> Result<(), String> {
    let plate = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let shell = plate.boundaries()[0].clone();
    let top_edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a.z - 10.0).abs() < 1.0e-9 && (b.z - 10.0).abs() < 1.0e-9
        })
        .collect();
    if top_edges.len() != 4 {
        return Err(format!(
            "expected 4 top edges on the plate, found {}",
            top_edges.len()
        ));
    }
    let radius = 2.0;
    let mut shell = shell;
    fillet_edges(
        &mut shell,
        &top_edges,
        Some(&FilletOptions::constant(radius)),
    )
    .map_err(|error| format!("plate top-loop fillet failed: {error}"))?;
    let filleted = Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))?;
    let expected = 4000.0 - 4.0 * 20.0 * radius * radius * (1.0 - std::f64::consts::PI / 4.0);
    let audit = audit_solid("plate multi-edge fillet", &filleted, 0.01)?;
    let export_note = write_step("step_fillet_multi_edge_roundtrip", &filleted)
        .and_then(|path| {
            let reloaded = load_step_bodies(&path)?;
            let reloaded_volume = reloaded
                .first()
                .map(mesh_volume)
                .ok_or_else(|| "re-imported STEP has no bodies".to_owned())?;
            Ok((path, reloaded.len(), reloaded_volume))
        })
        .map(|(path, bodies, reloaded_volume)| {
            format!(
                "exported {} ({} bodies re-imported, volume {:.3})",
                path.display(),
                bodies,
                reloaded_volume
            )
        });
    if (audit.volume - expected).abs() > 0.02 * expected {
        return Err(format!(
            "plate multi-edge fillet: volume {:.6}, expected {expected:.6}",
            audit.volume
        ));
    }
    let export_detail = match export_note {
        Ok(note) => note,
        Err(error) => {
            return Err(format!(
                "plate multi-edge fillet STEP round-trip failed: {error}"
            ));
        }
    };
    if !audit.geometrically_consistent {
        return Err(format!(
            "plate multi-edge fillet: closed and TCB-valid (faces={}, volume {:.3} vs expected {expected:.3}), {export_detail}, but fails is_geometric_consistent (fillet edges have curve parameter direction opposite to vertex order)",
            filleted.face_iter().count(),
            audit.volume
        ));
    }
    Ok(())
}

/// Fillets the edge loop bounding the top face of an ABC model and round-trips
/// the result through STEP.
fn abc_fillet_roundtrip(name: &str) -> Result<(), String> {
    let path = fixture(name)?;
    let solids = load_step_bodies(&path)?;
    let solid = solids
        .into_iter()
        .next()
        .ok_or_else(|| format!("{name} has no bodies"))?;
    let original_volume = mesh_volume(&solid);
    let shell = solid.boundaries()[0].clone();
    let max_z = unique_edges(&shell)
        .into_iter()
        .map(|edge| edge.front().point().z.max(edge.back().point().z))
        .fold(f64::NEG_INFINITY, f64::max);
    let size = max_z.abs().max(f64::MIN_POSITIVE);
    let top_edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a.z - max_z).abs() < 1.0e-6 * size && (b.z - max_z).abs() < 1.0e-6 * size
        })
        .collect();
    if top_edges.is_empty() {
        return Err(format!("{name}: no top-plane edges found for fillet"));
    }
    let mut shell = shell;
    let radius = 0.05 * size;
    fillet_edges(
        &mut shell,
        &top_edges,
        Some(&FilletOptions::constant(radius)),
    )
    .map_err(|error| {
        format!(
            "{name}: top-loop fillet ({} edges, r={radius:.6}) failed: {error}",
            top_edges.len()
        )
    })?;
    let filleted = Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))?;
    let volume = mesh_volume(&filleted);
    let exported = write_step(&format!("{}_fillet_roundtrip", step_token(name)), &filleted)?;
    let reloaded = load_step_bodies(&exported)?;
    let reloaded_volume = reloaded.first().map(mesh_volume).unwrap_or(0.0);
    if volume >= original_volume {
        return Err(format!(
            "{name}: fillet on {} top-plane edges returned Ok but no material was removed (faces={}, volume {volume:.9e}, source {original_volume:.9e}): silent no-op",
            top_edges.len(),
            filleted.face_iter().count()
        ));
    }
    if reloaded.is_empty() || (reloaded_volume - volume).abs() > 0.02 * volume {
        return Err(format!(
            "{name} fillet round-trip: re-imported {} bodies with volume {reloaded_volume:.9e}, original {volume:.9e}",
            reloaded.len()
        ));
    }
    let audit = audit_solid(&format!("{name} fillet"), &filleted, 0.01)?;
    if !audit.geometrically_consistent {
        return Err(format!(
            "{name} fillet: {} top edges filleted, closed and TCB-valid (volume {volume:.9e} from {original_volume:.9e}), round-trip volume {reloaded_volume:.9e}, but fails is_geometric_consistent (curve direction opposite to vertex order)",
            top_edges.len()
        ));
    }
    Ok(())
}

fn mesh_volume(solid: &Solid) -> f64 {
    solid.triangulation(0.01).to_polygon().volume()
}

/// Turns a STEP fixture file name into the case-id token used for exports.
fn step_token(name: &str) -> String {
    name.trim_end_matches(".step").replace('-', "_")
}

pub(crate) fn write_step(name: &str, solid: &Solid) -> Result<PathBuf, String> {
    crate::check::time_phase(crate::check::PhaseKind::StepRt, || {
        write_step_inner(name, solid)
    })
}

fn write_step_inner(name: &str, solid: &Solid) -> Result<PathBuf, String> {
    use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
    let compressed = solid.compress();
    let step = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        CompleteStepDisplay::new(
            StepModel::from(&compressed),
            StepHeaderDescriptor {
                organization_system: "truck-craft-bench".to_owned(),
                ..Default::default()
            },
        )
        .to_string()
    }))
    .map_err(|_| format!("could not write {name}: STEP display serialization failed"))?;
    let out = Path::new("target").join(format!("roundtrip_{name}.step"));
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    }
    std::fs::write(&out, &step)
        .map_err(|error| format!("could not write {}: {error}", out.display()))?;
    Ok(out)
}

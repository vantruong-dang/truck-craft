//! Loads real-world STEP fixtures into [`Solid`]s for Suite G / Suite H.
//!
//! The kernel's `Solid::new` demands closed, oriented shells. STEP files coming
//! from other CAD systems routinely arrive short of faces or with inward-facing
//! orientation, so every load goes through the healing path
//! [`truck_craft_healing::extract_healed_trimmed_solid`] and is mapped back to
//! `truck_craft_modeling` geometry. Any face class the loader or the mapping
//! cannot represent yields an explicit `SKIP`/`FAIL` -- never a silent pass.

use truck_craft_io::step::load::{
    Table,
    step_geometry::{Curve3D, Surface as StepSurface},
};
use truck_craft_modeling::*;
use truck_craft_topology::Solid as TopologySolid;

/// Healing tolerances tried per body, from the coarsest common CAD gap down.
const HEALING_TOLERANCES: [f64; 4] = [1.0e-4, 1.0e-3, 1.0e-5, 1.0e-6];

/// Loads one STEP file and returns every solid body it holds, in file order.
///
/// Each body is verified to be a closed oriented shell before it is returned.
pub fn load_step_bodies(path: &std::path::Path) -> std::result::Result<Vec<Solid>, String> {
    crate::check::time_phase(crate::check::PhaseKind::StepRt, || {
        load_step_bodies_inner(path)
    })
}

fn load_step_bodies_inner(path: &std::path::Path) -> std::result::Result<Vec<Solid>, String> {
    let source = std::fs::read_to_string(path)
        .map_err(|error| format!("could not read STEP {path:?}: {error}"))?;
    let table = Table::from_step(&source)
        .map_err(|error| format!("STEP {path:?} did not table-parse: {error}"))?;
    if table.manifold_solid_brep.is_empty() {
        return Err(format!("STEP {path:?} has no MANIFOLD_SOLID_BREP"));
    }
    let mut solids = Vec::new();
    for (index, (entity_id, holder)) in table.manifold_solid_brep.iter().enumerate() {
        let csolid = table.to_compressed_trimmed_solid(holder).map_err(|error| {
            format!("STEP {path:?} solid {index} (#{entity_id}) compress error: {error}")
        })?;
        let mut healed = None;
        let mut last_error = String::new();
        for tolerance in HEALING_TOLERANCES {
            match truck_craft_healing::extract_healed_trimmed_solid(csolid.clone(), tolerance) {
                Ok(trimmed) => {
                    healed = Some(trimmed);
                    break;
                }
                Err(error) => last_error = format!("{error:?}"),
            }
        }
        let solid = healed
            .ok_or_else(|| {
                format!(
                    "STEP {path:?} solid {index} (#{entity_id}) healing failed at all tolerances; last: {last_error}"
                )
            })?
            .erase_trims()
            .try_mapped(
                |point| Some(*point),
                |curve: &Curve3D| Curve::try_from(curve).ok(),
                |surface: &StepSurface| Surface::try_from(surface).ok(),
            )
            .ok_or_else(|| format!("STEP {path:?} solid {index}: STEP-to-modeling mapping failed"))?;
        solids.push(solid);
    }
    Ok(solids)
}

/// Loads a STEP file written by this harness without running the healing
/// tolerance sweep.
///
/// The exported file already carries a closed, oriented B-rep, so extracting
/// the compressed solid directly avoids repeating the expensive healing search
/// at every audit stage.
pub fn load_step_bodies_clean(path: &std::path::Path) -> std::result::Result<Vec<Solid>, String> {
    crate::check::time_phase(crate::check::PhaseKind::StepRt, || {
        load_step_bodies_clean_inner(path)
    })
}

fn load_step_bodies_clean_inner(path: &std::path::Path) -> std::result::Result<Vec<Solid>, String> {
    let source = std::fs::read_to_string(path)
        .map_err(|error| format!("could not read STEP {path:?}: {error}"))?;
    let table = Table::from_step(&source)
        .map_err(|error| format!("STEP {path:?} did not table-parse: {error}"))?;
    if table.manifold_solid_brep.is_empty() {
        return Err(format!("STEP {path:?} has no MANIFOLD_SOLID_BREP"));
    }
    let mut solids = Vec::new();
    for (index, (entity_id, holder)) in table.manifold_solid_brep.iter().enumerate() {
        let csolid = table.to_compressed_solid(holder).map_err(|error| {
            format!("STEP {path:?} solid {index} (#{entity_id}) compress error: {error}")
        })?;
        let extracted: TopologySolid<Point3, Curve3D, StepSurface> = TopologySolid::extract(csolid)
            .map_err(|error| {
                format!("STEP {path:?} solid {index} (#{entity_id}) extract error: {error:?}")
            })?;
        let solid: Solid = extracted
            .try_mapped(
                |point| Some(*point),
                |curve: &Curve3D| Curve::try_from(curve).ok(),
                |surface: &StepSurface| Surface::try_from(surface).ok(),
            )
            .ok_or_else(|| {
                format!("STEP {path:?} solid {index}: STEP-to-modeling mapping failed")
            })?;
        solids.push(solid);
    }
    Ok(solids)
}

/// Returns the bodies of one STEP file merged into a single `Solid` when there
/// is exactly one body, or every body as separate solids otherwise.
#[cfg(test)]
pub fn load_step(path: &std::path::Path) -> std::result::Result<Solid, String> {
    let solids = load_step_bodies(path)?;
    match solids.len() {
        0 => Err(format!("STEP {path:?} yielded no bodies")),
        1 => Ok(solids.into_iter().next().unwrap()),
        _ => {
            let boundaries = solids
                .into_iter()
                .flat_map(|solid| solid.into_boundaries())
                .collect();
            Solid::try_new(boundaries)
                .map_err(|error| format!("STEP {path:?} merged solid is invalid: {error:?}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("truck-craft")
            .join("resources")
            .join("step")
            .join(name)
    }

    #[test]
    fn loads_abc_0006_single_body() {
        let solid = load_step(&fixture("abc-0006.step")).expect("abc-0006 must load");
        assert!(!solid.boundaries().is_empty());
        for shell in solid.boundaries() {
            assert_eq!(
                shell.shell_condition(),
                truck_craft_topology::shell::ShellCondition::Closed
            );
        }
    }

    #[test]
    fn loads_abc_0035_many_bodies() {
        let solids = load_step_bodies(&fixture("abc-0035.step")).expect("abc-0035 must load");
        assert!(!solids.is_empty());
    }
}

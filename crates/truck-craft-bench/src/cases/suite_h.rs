//! Suite H: multi-edge fillet, shelling/thickening and scale stress.
//!
//! These cases exercise kernel capabilities that are intentionally honest about
//! their current support: `VertexBlendUnsupported` is reported as a real `FAIL`
//! (three edges meeting at one vertex needs a vertex blend, which the fillet
//! backend does not implement), and shelling/thickening is reported as `SKIP`
//! (`unimplemented`) because `truck-craft-solid` has no shell/thicken backend
//! yet. Nothing here pretends to pass.
use super::super::check::{
    PLANAR_TOL, assert_valid_solid, audit_solid, audit_vertex_blend, cuboid, cylinder_z,
    describe_error, unique_edges,
};
use crate::{BenchCase, Suite};
use std::f64::consts::PI;
use std::panic::AssertUnwindSafe;
use std::result::Result;
use std::time::Instant;
use truck_craft_geometry::prelude::{InnerSpace, Point3, Vector3};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{difference, or};

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("h/", $name),
            suite: Suite::H,
            description: $description,
            run: $run,
        }
    };
}

/// Returns all Suite H cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "fillet_box_3edge_corner",
            "three edges meeting at one cube corner: simultaneous VertexJunction blend",
            fillet_box_3edge_corner
        ),
        case!(
            "fillet_boolean_hole_edge",
            "cylinder hole through a plate, then fillet the circular hole rim",
            fillet_boolean_hole_edge
        ),
        case!(
            "fillet_near_overflow",
            "single top edge of a plate, radius swept to the overflow boundary",
            fillet_near_overflow
        ),
        case!(
            "fillet_steinmetz_tee",
            "two perpendicular cylinders: union, then fillet a curved intersection edge",
            fillet_steinmetz_tee
        ),
        case!(
            "shelling_box_hollow",
            "hollow out a closed box by removing one face (shelling unimplemented)",
            shelling_box_hollow
        ),
        case!(
            "shelling_curved_spline",
            "hollow out a curved cylinder block (shelling unimplemented)",
            shelling_curved_spline
        ),
        case!(
            "fillet_box_3edge_unequal_radii",
            "three-edge cube corner with radii (5, 5, 10) in one command",
            fillet_box_3edge_unequal_radii
        ),
        case!(
            "fillet_box_3edge_unequal_3_5_8",
            "three-edge cube corner with three distinct radii (3, 5, 8) in one command",
            fillet_box_3edge_unequal_3_5_8
        ),
        case!(
            "fillet_box_3edge_radius_overflow",
            "three-edge corner radius exceeding the edge length must fail closed",
            fillet_box_3edge_radius_overflow
        ),
        case!(
            "shelling_block_with_through_hole",
            "hollow a block with a through hole, top face removed",
            shelling_block_with_through_hole
        ),
        case!(
            "shelling_near_overflow",
            "hollow a block with near half-height wall thickness",
            shelling_near_overflow
        ),
        case!(
            "fillet_pyramid_apex_4edge_vertex",
            "square pyramid apex with four converging edges: four-edge vertex blend",
            fillet_pyramid_apex_4edge_vertex
        ),
        case!(
            "shelling_sharp_corner_overflow",
            "hollow a sharp-cornered block past the offset self-intersection limit",
            shelling_sharp_corner_overflow
        ),
        case!(
            "shelling_nurbs_curved",
            "hollow a curved NURBS block",
            shelling_nurbs_curved
        ),
        case!(
            "plate_grid_holes_64",
            "plate with 64 sequential holes: O(n^2) stress and timing mark",
            plate_grid_holes_64
        ),
    ]
}

/// Fillets three cube edges that meet at one vertex with equal radius and runs
/// the full TCB + Antipodal GWN + shared-edge watertightness audit.
fn fillet_box_3edge_corner() -> Result<(), String> {
    let cube = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let shell = cube.boundaries()[0].clone();
    let corner = Point3::new(0.0, 0.0, 0.0);
    let edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|e| {
            let (a, b) = (e.front().point(), e.back().point());
            (a - corner).magnitude() < 1.0e-9 || (b - corner).magnitude() < 1.0e-9
        })
        .collect();
    if edges.len() != 3 {
        return Err(format!(
            "expected 3 edges at cube corner, found {}",
            edges.len()
        ));
    }
    let mut shell = shell;
    match fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(1.0))) {
        Ok(()) => {
            let result =
                Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))?;
            let audit = audit_vertex_blend("3-edge corner fillet", &result, 0.01)?;
            let expected = 1000.0 - 3.0 * 10.0 * (1.0 - PI / 4.0);
            if (audit.solid.volume - expected).abs() > 5.0e-3 * expected {
                return Err(format!(
                    "3-edge corner fillet: volume {:.6}, expected {expected:.6}",
                    audit.solid.volume
                ));
            }
            Ok(())
        }
        Err(error) => Err(format!(
            "FAIL (vertex blend unsupported): 3-edge corner fillet refused: {error}"
        )),
    }
}

/// Drills a cylinder hole through a plate, then fillets the circular rim.
fn fillet_boolean_hole_edge() -> Result<(), String> {
    let plate = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let drill = cylinder_z(10.0, 10.0, -1.0, 3.0, 12.0, 8)?;
    let drilled = difference(&plate, &drill, PLANAR_TOL)
        .map_err(|error| format!("hole drill failed: {}", describe_error(&error)))?;
    let shell = drilled.boundaries()[0].clone();
    let center = Point3::new(10.0, 10.0, 10.0);
    let rim: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|e| {
            let (a, b) = (e.front().point(), e.back().point());
            (a.z - 10.0).abs() < 1e-6
                && (b.z - 10.0).abs() < 1e-6
                && (a - center).magnitude() < 4.0
                && (b - center).magnitude() < 4.0
        })
        .collect();
    if rim.is_empty() {
        return Err("no rim edges found on the drilled hole".to_owned());
    }
    let fillet_radius = 0.5;
    let rim_length = 2.0 * PI * 3.0;
    let mut shell = shell;
    fillet_edges(
        &mut shell,
        &rim,
        Some(&FilletOptions::constant(fillet_radius)),
    )
    .map_err(|error| format!("hole rim fillet failed: {error:?}"))?;
    let result = Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))?;
    let expected =
        4000.0 - PI * 9.0 * 10.0 - rim_length * fillet_radius * fillet_radius * (1.0 - PI / 4.0);
    assert_valid_solid(
        "drilled plate with filleted hole rim",
        &result,
        expected,
        2.0e-2,
        0.01,
    )
}

/// Sweeps a single top-edge fillet radius up to and past the overflow boundary.
fn fillet_near_overflow() -> Result<(), String> {
    let plate = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let shell = plate.boundaries()[0].clone();
    let top_edge: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|e| {
            let (a, b) = (e.front().point(), e.back().point());
            (a.y - 20.0).abs() < 1e-9
                && (b.y - 20.0).abs() < 1e-9
                && (a.z - 10.0).abs() < 1e-9
                && (b.z - 10.0).abs() < 1e-9
        })
        .collect();
    if top_edge.is_empty() {
        return Err("no top edge found".to_owned());
    }
    let plate_volume = 4000.0;
    let edge_length = 20.0;
    // Radii below, at, and above the overflow limit (plate height = 10 mm).
    // The sweep runs every radius and reports the whole record so a refusal,
    // silent no-op or invariant failure is never hidden behind the first stop.
    let mut findings = Vec::new();
    let mut failed = false;
    for radius in [9.5, 9.9, 9.99, 10.0, 10.01, 10.5] {
        let mut shell = shell.clone();
        match fillet_edges(
            &mut shell,
            &top_edge,
            Some(&FilletOptions::constant(radius)),
        ) {
            Ok(()) => {
                let result = match Solid::try_new(vec![shell]) {
                    Ok(result) => result,
                    Err(error) => {
                        findings.push(format!("r={radius}: try_new {error:?}"));
                        failed = true;
                        continue;
                    }
                };
                let expected = plate_volume - edge_length * radius * radius * (1.0 - PI / 4.0);
                let volume = mesh_volume(&result);
                let faces = result.face_iter().count();
                let audit = audit_solid(&format!("near overflow radius {radius}"), &result, 0.01);
                if radius < 10.0 {
                    match audit {
                        Ok(report) => {
                            if (report.volume - expected).abs() > 2.0e-2 * expected {
                                findings.push(format!(
                                    "r={radius}: volume {:.3} expected {expected:.3}",
                                    report.volume
                                ));
                                failed = true;
                            } else if !report.geometrically_consistent {
                                findings.push(format!(
                                    "r={radius}: Ok, closed, TCB-valid, volume {:.3} (expected {expected:.3}), faces={faces}, but fails is_geometric_consistent",
                                    report.volume
                                ));
                                failed = true;
                            } else {
                                findings
                                    .push(format!("r={radius}: OK volume {:.3}", report.volume));
                            }
                        }
                        Err(error) => {
                            findings.push(format!("r={radius}: {error}"));
                            failed = true;
                        }
                    }
                } else if (volume - plate_volume).abs() < 1.0e-6 {
                    findings.push(format!(
                        "r={radius}: SILENT NO-OP (Ok but volume unchanged at {volume:.3}, faces={faces})"
                    ));
                    failed = true;
                } else {
                    findings.push(format!(
                        "r={radius}: Ok volume {volume:.3} faces={faces} consistent={}",
                        result.is_geometric_consistent()
                    ));
                }
            }
            Err(error) => {
                if radius < 10.0 {
                    findings.push(format!("r={radius}: unexpected refusal ({error})"));
                    failed = true;
                } else {
                    findings.push(format!("r={radius}: refused ({error})"));
                }
            }
        }
    }
    if failed {
        Err(format!("near-overflow sweep: {}", findings.join("; ")))
    } else {
        Ok(())
    }
}

/// Unions two perpendicular cylinders (Steinmetz tee) then fillets one curved
/// intersection edge. Curved intersection edges meet at vertices, so this
/// exercises the open-chain path against non-planar junction geometry.
fn fillet_steinmetz_tee() -> Result<(), String> {
    let vertical = cylinder_z(0.0, 0.0, 0.0, 2.0, 10.0, 8)?;
    let horizontal = cylinder_x(-5.0, 0.0, 5.0, 2.0, 10.0, 8)?;
    let tee = or(&vertical, &horizontal, PLANAR_TOL)
        .map_err(|error| format!("tee union failed: {}", describe_error(&error)))?;
    let shell = tee.boundaries()[0].clone();
    let near_vertical = |p: Point3| (p.x * p.x + p.y * p.y - 4.0).abs() < 1e-3;
    let near_horizontal = |p: Point3| (p.y * p.y + (p.z - 5.0) * (p.z - 5.0) - 4.0).abs() < 1e-3;
    let curved: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|e| {
            let (t0, t1) = e.curve().range_tuple();
            let samples: Vec<Point3> = (0..=8)
                .map(|i| e.curve().subs(t0 + (t1 - t0) * i as f64 / 8.0))
                .collect();
            samples.len() >= 2
                && samples
                    .iter()
                    .all(|&p| near_vertical(p) && near_horizontal(p))
        })
        .collect();
    if curved.is_empty() {
        return Err("tee: no curved intersection edges found".to_owned());
    }
    let expected = 2.0 * PI * 4.0 * 10.0 - 16.0 * 8.0 / 3.0;
    let mut attempts = Vec::new();
    // Single curved edge.
    {
        let mut shell = shell.clone();
        match fillet_edges(
            &mut shell,
            std::slice::from_ref(&curved[0]),
            Some(&FilletOptions::constant(0.4)),
        ) {
            Ok(()) => match Solid::try_new(vec![shell]) {
                Ok(result) => {
                    return assert_valid_solid(
                        "steinmetz tee single-edge fillet",
                        &result,
                        expected,
                        2.0e-2,
                        0.01,
                    );
                }
                Err(error) => attempts.push(format!("single edge: try_new {error:?}")),
            },
            Err(error) => attempts.push(format!("single edge: {error}")),
        }
    }
    // Full curved loop (all curved intersection edges at once).
    {
        let mut shell = shell.clone();
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
            fillet_edges(&mut shell, &curved, Some(&FilletOptions::constant(0.4)))
        }));
        match outcome {
            Ok(Ok(())) => match Solid::try_new(vec![shell]) {
                Ok(result) => {
                    return assert_valid_solid(
                        "steinmetz tee loop fillet",
                        &result,
                        expected,
                        2.0e-2,
                        0.01,
                    );
                }
                Err(error) => attempts.push(format!(
                    "full curved loop ({} edges): try_new {error:?}",
                    curved.len()
                )),
            },
            Ok(Err(error)) => attempts.push(format!(
                "full curved loop ({} edges): {error}",
                curved.len()
            )),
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
                attempts.push(format!(
                    "full curved loop ({} edges) panicked: {}",
                    curved.len(),
                    detail.lines().next().unwrap_or("")
                ));
            }
        }
    }
    Err(format!("tee fillet refused: {}", attempts.join("; ")))
}

/// Shelling a closed box by removing one face. `truck-craft-solid` has no
/// shell/thicken backend yet, so this reports `SKIP (unimplemented)` honestly
/// with the SolidCraft reference measurement.
fn shelling_box_hollow() -> Result<(), String> {
    let box_solid = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let volume = mesh_volume(&box_solid);
    Err(format!(
        "SKIP: shelling/thickening is unimplemented in truck-craft-solid (no shell/thicken API); \
         Builder box 20x20x10 volume={volume:.3} mm^3; SolidCraft 0.68.0 reference: shell thickness 1.5 inside, \
         top face removed -> closed=true volume=1543.5 mm^3, V=16 E=24 F=11, timeline Box 10.29 ms + Shell 103.71 ms"
    ))
}

/// Shelling a curved cylinder block. Also unimplemented: honest `SKIP` with
/// the SolidCraft reference measurement.
fn shelling_curved_spline() -> Result<(), String> {
    let block = cylinder_z(0.0, 0.0, 0.0, 8.0, 20.0, 8)?;
    let volume = mesh_volume(&block);
    Err(format!(
        "SKIP: shelling/thickening is unimplemented in truck-craft-solid (no shell/thicken API); \
         Builder cylinder r=8 h=20 volume={volume:.3} mm^3; SolidCraft 0.68.0 reference: shell thickness 1.5 inside, \
         top face removed -> closed=true volume=1565.691 mm^3, V=4 E=6 F=5, timeline Cylinder 32.33 ms + Shell 248.21 ms"
    ))
}

fn corner_edges_at(shell: &Shell, corner: Point3) -> Vec<Edge> {
    unique_edges(shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a - corner).magnitude() < 1.0e-9 || (b - corner).magnitude() < 1.0e-9
        })
        .collect()
}

pub(crate) fn filleted_box_corner(radii: &[f64]) -> Result<Solid, String> {
    let block = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]);
    let mut shell = block
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "vertex blend source has no shell".to_owned())?;
    let edges = corner_edges_at(&shell, Point3::new(100.0, 100.0, 100.0));
    if edges.len() != 3 {
        return Err(format!(
            "expected 3 edges at the 100 mm cube corner, found {}",
            edges.len()
        ));
    }
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(radii.to_vec()),
        ..Default::default()
    };
    fillet_edges(&mut shell, &edges, Some(&options))
        .map_err(|error| format!("three-edge vertex blend failed: {error}"))?;
    Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))
}

/// Fillets a cube corner with radii (5, 5, 10) in a single command.
///
/// SolidCraft 0.68.0 reference on a 100 mm cube: two top edges filleted
/// together at r=5 and the vertical corner edge at r=10 gives
/// volume=996813.411 mm^3, V/E/F=14/22/10 (Box 10.88 ms, TopBothR5 89.85 ms,
/// VerticalR10 121.13 ms). Three distinct radii in one corner are not
/// reachable through SolidCraft's single-radius fillet command either.
fn fillet_box_3edge_unequal_radii() -> Result<(), String> {
    let result = filleted_box_corner(&[5.0, 5.0, 10.0])?;
    let audit = audit_vertex_blend("3-edge unequal-radius fillet (5,5,10)", &result, 0.01)?;
    let reference = 996_813.411_473_705_8;
    if (audit.solid.volume - reference).abs() > 5.0e-3 * reference {
        return Err(format!(
            "3-edge (5,5,10) fillet: volume {:.6}, SolidCraft reference {reference:.6}",
            audit.solid.volume
        ));
    }
    Ok(())
}

/// Fillets a cube corner with three distinct radii (3, 5, 8) in one command.
///
/// Runs the complete TCB + Antipodal GWN + shared-edge watertightness +
/// self-intersection audit, repeats the build for a bit-exact volume/face
/// check, and round-trips the solid through STEP and re-audits the reloaded
/// solid.
fn fillet_box_3edge_unequal_3_5_8() -> Result<(), String> {
    let result = filleted_box_corner(&[3.0, 5.0, 8.0])?;
    let audit = audit_vertex_blend("3-edge unequal-radius fillet (3,5,8)", &result, 0.01)?;
    if !audit.solid.volume.is_finite() || audit.solid.volume <= 0.0 {
        return Err(format!(
            "3-edge (3,5,8) fillet: non-positive volume {}",
            audit.solid.volume
        ));
    }
    let repeat = filleted_box_corner(&[3.0, 5.0, 8.0])?;
    let repeat_volume = repeat.triangulation(0.01).to_polygon().volume();
    if repeat_volume.to_bits() != audit.solid.volume.to_bits()
        || repeat.face_iter().count() != result.face_iter().count()
    {
        return Err(format!(
            "3-edge (3,5,8) fillet is not deterministic: volume bits {:.9} vs {:.9}",
            repeat_volume, audit.solid.volume
        ));
    }
    let path = super::suite_g::write_step("g_fillet_box_3edge_unequal_3_5_8", &result)?;
    let reloaded = crate::step_load::load_step_bodies(&path)?;
    let reloaded = reloaded
        .first()
        .ok_or_else(|| "re-imported (3,5,8) STEP has no bodies".to_owned())?;
    let reloaded_audit = audit_vertex_blend(
        "re-imported 3-edge unequal-radius fillet (3,5,8)",
        reloaded,
        0.01,
    )?;
    let relative = (reloaded_audit.solid.volume - audit.solid.volume).abs()
        / audit.solid.volume.abs().max(f64::MIN_POSITIVE);
    if relative > 1.0e-4 {
        return Err(format!(
            "re-imported (3,5,8) STEP volume {:.6} differs from original {:.6} by {:.3e}",
            reloaded_audit.solid.volume, audit.solid.volume, relative
        ));
    }
    Ok(())
}

/// A corner radius past the edge limit must return an error and leave the
/// shell untouched, never an open shell.
fn fillet_box_3edge_radius_overflow() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]);
    let shell = block
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "overflow source has no shell".to_owned())?;
    let edges = corner_edges_at(&shell, Point3::new(100.0, 100.0, 100.0));
    if edges.len() != 3 {
        return Err(format!("expected 3 corner edges, found {}", edges.len()));
    }
    let mut attempt = shell.clone();
    let options = FilletOptions::constant(60.0);
    match fillet_edges(&mut attempt, &edges, Some(&options)) {
        Err(FilletError::DegenerateEdge) => {
            if attempt.len() != shell.len()
                || attempt.shell_condition() != truck_craft_topology::shell::ShellCondition::Closed
            {
                return Err(
                    "overflow refusal mutated the shell instead of leaving it closed".to_owned(),
                );
            }
            Ok(())
        }
        Err(other) => Err(format!(
            "overflow expected DegenerateEdge refusal, got {other}"
        )),
        Ok(()) => {
            Err("radius past the edge limit returned Ok instead of failing closed".to_owned())
        }
    }
}

/// Shelling a block that has a through hole, with the top face removed.
///
/// SolidCraft 0.68.0 reference on a 60 x 40 x 20 block with a 12 mm through
/// hole and a 2 mm shell: volume=13069.168 mm^3, V/E/F=20/30/14, closed
/// (Box 165.06 ms, Hole 81.11 ms, Shell 288.07 ms).
fn shelling_block_with_through_hole() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [60.0, 40.0, 20.0]);
    let drill = cylinder_z(30.0, 20.0, -1.0, 6.0, 22.0, 16)?;
    let drilled = difference(&block, &drill, PLANAR_TOL)
        .map_err(|error| format!("through-hole block failed: {}", describe_error(&error)))?;
    let volume = mesh_volume(&drilled);
    Err(format!(
        "SKIP: shelling/thickening is unimplemented in truck-craft-solid (no shell/thicken API); \
         Builder drilled block volume={volume:.3} mm^3; SolidCraft 0.68.0 reference: shell thickness 2 inside, \
         top face removed -> closed=true volume=13069.168 mm^3, V=20 E=30 F=14, timeline Box 165.06 ms + Hole 81.11 ms + Shell 288.07 ms"
    ))
}

/// Shelling with a wall thickness close to half the block height.
///
/// SolidCraft 0.68.0 reference on a 40 x 30 x 20 block, 9.9 mm shell, top face
/// removed: closed=true volume=21918.996 mm^3, V/E/F=16/24/11 (Box 163.08 ms,
/// Shell 88.44 ms) with no self-intersection report.
fn shelling_near_overflow() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]);
    let volume = mesh_volume(&block);
    Err(format!(
        "SKIP: shelling/thickening is unimplemented in truck-craft-solid (no shell/thicken API); \
         Builder block volume={volume:.3} mm^3; SolidCraft 0.68.0 reference: shell thickness 9.9 inside, \
         top face removed -> closed=true volume=21918.996 mm^3, V=16 E=24 F=11, timeline Box 163.08 ms + Shell 88.44 ms, no self-intersection"
    ))
}

/// 64 sequential holes through a plate: O(n^2) stress and timing mark.
fn plate_grid_holes_64() -> Result<(), String> {
    let mut solid = cuboid([0.0, 0.0, 0.0], [80.0, 50.0, 2.0]);
    let radius = 0.3;
    let division = 8usize;
    let xs = [8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0];
    let ys = [6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0];
    let budget = std::time::Duration::from_secs(40);
    let started = Instant::now();
    let mut drilled = 0usize;
    for x in xs {
        for y in ys {
            let drill = cylinder_z(x, y, -0.1, radius, 2.2, division)?;
            solid = difference(&solid, &drill, PLANAR_TOL).map_err(|error| {
                format!(
                    "hole {} at ({x}, {y}) failed after {:?}: {}",
                    drilled + 1,
                    started.elapsed(),
                    describe_error(&error)
                )
            })?;
            drilled += 1;
            if started.elapsed() > budget && drilled < 64 {
                let elapsed = started.elapsed();
                return Err(format!(
                    "64-hole plate: {drilled}/64 holes took {elapsed:?} (budget {} s, avg {:.1} ms/hole): quadratic Boolean slowdown",
                    budget.as_secs(),
                    elapsed.as_secs_f64() * 1000.0 / drilled as f64
                ));
            }
        }
    }
    let polygon_area = 0.5 * division as f64 * radius * radius * (2.0 * PI / division as f64).sin();
    let expected = 80.0 * 50.0 * 2.0 - 64.0 * polygon_area * 2.0;
    assert_valid_solid("64-hole plate", &solid, expected, 5.0e-3, 0.001)
}

/// Fillets the four lateral edges that meet at the apex of a square pyramid.
///
/// Four edges at one vertex is the D.2 vertex-blend case the current backend
/// rejects; an `Ok` result is still audited against the pyramid volume.
fn fillet_pyramid_apex_4edge_vertex() -> Result<(), String> {
    let corners = Vertex::from_points([
        Point3::new(-5.0, -5.0, 0.0),
        Point3::new(5.0, -5.0, 0.0),
        Point3::new(5.0, 5.0, 0.0),
        Point3::new(-5.0, 5.0, 0.0),
    ]);
    let apex = builder::vertex(Point3::new(0.0, 0.0, 10.0));
    let base_edges: Vec<Edge> = (0..4)
        .map(|index| builder::line(&corners[index], &corners[(index + 1) % 4]))
        .collect();
    let lateral_edges: Vec<Edge> = (0..4)
        .map(|index| builder::line(&corners[index], &apex))
        .collect();
    let mut faces: Vec<Face> = (0..4)
        .map(|index| {
            let wire: Wire = wire![
                base_edges[index].clone(),
                lateral_edges[(index + 1) % 4].clone(),
                lateral_edges[index].inverse(),
            ];
            let plane = Plane::new(
                corners[index].point(),
                corners[(index + 1) % 4].point(),
                apex.point(),
            );
            Face::new(vec![wire], plane.into())
        })
        .collect();
    let base_wire: Wire = wire![
        base_edges[0].clone(),
        base_edges[1].clone(),
        base_edges[2].clone(),
        base_edges[3].clone(),
    ];
    let mut base = Face::new(
        vec![base_wire],
        Plane::new(corners[0].point(), corners[1].point(), corners[2].point()).into(),
    );
    base.invert();
    faces.push(base);
    let pyramid = Solid::try_new(vec![faces.into()])
        .map_err(|error| format!("square pyramid is invalid: {error:?}"))?;
    let shell = pyramid
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "square pyramid has no shell".to_owned())?;
    let apex_point = apex.point();
    let apex_edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a - apex_point).magnitude() < 1.0e-9 || (b - apex_point).magnitude() < 1.0e-9
        })
        .collect();
    if apex_edges.len() != 4 {
        return Err(format!(
            "expected 4 edges at the pyramid apex, found {}",
            apex_edges.len()
        ));
    }
    let mut shell = shell;
    match fillet_edges(&mut shell, &apex_edges, Some(&FilletOptions::constant(1.0))) {
        Ok(()) => {
            let result =
                Solid::try_new(vec![shell]).map_err(|error| format!("try_new: {error:?}"))?;
            let audit = audit_solid("four-edge pyramid apex fillet", &result, 0.01)?;
            let original = 100.0 * 10.0 / 3.0;
            if audit.volume >= original || audit.volume <= 0.5 * original {
                Err(format!(
                    "four-edge pyramid apex fillet: volume {:.6}, expected between {:.3} and {original:.3}",
                    audit.volume,
                    0.5 * original
                ))
            } else {
                Ok(())
            }
        }
        Err(error) => Err(format!(
            "FAIL (vertex blend unsupported): 4-edge pyramid apex fillet refused: {error}"
        )),
    }
}

/// Shelling a sharp-cornered block where the inward offset runs out of room.
///
/// SolidCraft 0.68.0 reference on a 40 x 30 x 20 block, top face removed:
/// thickness 14.9 mm gives closed=true volume=23989.596 mm^3, V/E/F=16/24/11;
/// thickness 15.1 mm is refused fail-closed with "the wall may be too thick:
/// no room for a cavity could be shown inside the body".
fn shelling_sharp_corner_overflow() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]);
    let volume = mesh_volume(&block);
    Err(format!(
        "SKIP: shelling/thickening is unimplemented in truck-craft-solid (no shell/thicken API); \
         Builder block volume={volume:.3} mm^3; SolidCraft 0.68.0 reference: 14.9 mm wall -> closed=true volume=23989.596 mm^3, V=16 E=24 F=11; \
         15.1 mm wall -> fail-closed (\"the wall may be too thick: no room for a cavity could be shown inside the body\")"
    ))
}

/// Shelling a curved NURBS block.
///
/// SolidCraft 0.68.0 documents that shelling refuses bodies with lofted or
/// swept faces ("offset: only bodies with planes, cylinders, cones, spheres and
/// tori"), so the expected reference behaviour here is an explicit refusal.
fn shelling_nurbs_curved() -> Result<(), String> {
    let block = crate::cases::suite_i::wavy_block([0.0, 0.0, 0.0], 20.0, 0.5, 10.0)?;
    let volume = mesh_volume(&block);
    Err(format!(
        "SKIP: shelling/thickening is unimplemented in truck-craft-solid (no shell/thicken API); \
         Builder NURBS block volume={volume:.3} mm^3; SolidCraft 0.68.0 reference: shell refuses lofted/swept faces \
         (\"offset: only bodies with planes, cylinders, cones, spheres and tori\"), so the expected outcome is an explicit refusal"
    ))
}

fn mesh_volume(solid: &Solid) -> f64 {
    solid.triangulation(0.01).to_polygon().volume()
}

fn cylinder_x(
    x0: f64,
    cy: f64,
    cz: f64,
    radius: f64,
    height: f64,
    division: usize,
) -> Result<Solid, String> {
    let origin = Point3::new(x0, cy, cz);
    let rim: Wire = primitive::circle(
        Point3::new(x0, cy + radius, cz),
        origin,
        Vector3::unit_x(),
        division,
    );
    let base = builder::try_attach_plane(&[rim])
        .map_err(|error| format!("failed to attach planar cap to X cylinder: {error:?}"))?;
    Ok(builder::extrude(&base, Vector3::unit_x() * height))
}

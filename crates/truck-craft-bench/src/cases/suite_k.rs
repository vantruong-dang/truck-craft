//! Suite K: multi-stage acid tests modelled after `cad-acid-tests`.
//!
//! Each case applies a chain of operations to one body and audits every stage:
//! hand-computed volume, `Solid::try_new`, Antipodal GWN, shared-edge
//! watertightness, self-intersection count and a STEP round-trip. A stage that
//! the current kernel refuses is reported as an explicit failure naming that
//! stage instead of dropping the whole case silently.

use super::super::check::{
    PLANAR_TOL, audit_vertex_blend, cuboid, cylinder_x, cylinder_z, describe_error, unique_edges,
};
use crate::check::{boolean_difference as difference, boolean_or as or};
use crate::shelling_audit::{ShellingAuditOptions, audit_shelled, step_roundtrip, top_open_face};
use crate::step_load::load_step_bodies_clean;
use crate::{BenchCase, Suite};
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::result::Result;
use truck_craft_geometry::prelude::{InnerSpace, Point3, Vector3};
use truck_craft_modeling::*;
use truck_craft_solid::shell_solid;

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("k/", $name),
            suite: Suite::K,
            description: $description,
            run: $run,
        }
    };
}

/// Returns all Suite K cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "acid_block_cut_fillet_pocket",
            "block -> through hole -> 3-edge vertex blend -> coplanar step pocket -> STEP",
            acid_block_cut_fillet_pocket
        ),
        case!(
            "acid_cylinders_union_cross_drill",
            "perpendicular cylinder union -> eccentric seam-crossing drills -> STEP/oracles",
            acid_cylinders_union_cross_drill
        ),
        case!(
            "acid_loft_cut_recut",
            "B-spline loft -> lift core -> crossing second slot, NURBS carrier preserved",
            acid_loft_cut_recut
        ),
        case!(
            "acid_fillet_3edge_shell",
            "3-edge vertex blend (5,5,5) -> shell_solid; fail-closed if fillet+shell unsupported",
            acid_fillet_3edge_shell
        ),
    ]
}

fn write_stage_step(name: &str, solid: &Solid) -> Result<PathBuf, String> {
    use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
    let compressed = solid.compress();
    let step = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-bench".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    let out = Path::new("target").join(format!("acid_{name}.step"));
    std::fs::write(&out, &step)
        .map_err(|error| format!("could not write {}: {error}", out.display()))?;
    Ok(out)
}

fn audit_stage(
    label: &str,
    solid: &Solid,
    expected: Option<f64>,
    relative_tolerance: f64,
    step_name: &str,
) -> Result<f64, String> {
    let audit = audit_vertex_blend(label, solid, 0.01)?;
    let volume = audit.solid.volume;
    if let Some(expected) = expected {
        let allowed = relative_tolerance * expected.abs().max(1.0);
        if (volume - expected).abs() > allowed {
            return Err(format!(
                "{label}: volume {volume:.9}, expected {expected:.9} (allowed {allowed:.3e})"
            ));
        }
    }
    let path = write_stage_step(step_name, solid)?;
    let bodies = load_step_bodies_clean(&path)?;
    let reloaded = bodies
        .first()
        .ok_or_else(|| format!("{label}: STEP round-trip produced no bodies"))?;
    let reloaded_audit = audit_vertex_blend(&format!("{label} (STEP re-import)"), reloaded, 0.01)?;
    let relative =
        (reloaded_audit.solid.volume - volume).abs() / volume.abs().max(f64::MIN_POSITIVE);
    if relative > 1.0e-4 {
        return Err(format!(
            "{label}: STEP round-trip volume {:.9} differs from {volume:.9} by {relative:.3e}",
            reloaded_audit.solid.volume
        ));
    }
    Ok(volume)
}

fn edges_at_point(shell: &Shell, point: Point3) -> Vec<Edge> {
    unique_edges(shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a - point).magnitude() < 1.0e-9 || (b - point).magnitude() < 1.0e-9
        })
        .collect()
}

fn non_planar_face_count(solid: &Solid) -> usize {
    solid
        .face_iter()
        .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
        .count()
}

/// Block -> through hole -> equal-radius 3-edge vertex blend -> coplanar step
/// pocket -> STEP round-trip at every stage.
fn acid_block_cut_fillet_pocket() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 40.0]);
    audit_stage(
        "acid block stage 0 block",
        &block,
        Some(400_000.0),
        1.0e-4,
        "block_0",
    )?;

    let drill = cylinder_z(50.0, 50.0, -1.0, 10.0, 42.0, 32)?;
    let drilled = difference(&block, &drill, PLANAR_TOL).map_err(|error| {
        format!(
            "acid block stage 1 through hole: {}",
            describe_error(&error)
        )
    })?;
    let volume1 = 400_000.0 - PI * 100.0 * 40.0;
    audit_stage(
        "acid block stage 1 through hole",
        &drilled,
        Some(volume1),
        2.0e-3,
        "block_1",
    )?;

    let mut shell = drilled
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "acid block stage 2: drilled solid has no shell".to_owned())?;
    let corner = Point3::new(0.0, 0.0, 0.0);
    let edges = edges_at_point(&shell, corner);
    if edges.len() != 3 {
        return Err(format!(
            "acid block stage 2: expected 3 edges at corner, found {}",
            edges.len()
        ));
    }
    fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(5.0)))
        .map_err(|error| format!("acid block stage 2 3-edge vertex blend: {error}"))?;
    let filleted = Solid::try_new(vec![shell])
        .map_err(|error| format!("acid block stage 2 try_new: {error:?}"))?;
    let removed = (95.0 + 95.0 + 35.0) * 25.0 * (1.0 - PI / 4.0) + 125.0 * (1.0 - PI / 6.0);
    let volume2 = volume1 - removed;
    audit_stage(
        "acid block stage 2 3-edge vertex blend",
        &filleted,
        Some(volume2),
        2.0e-3,
        "block_2",
    )?;

    let pocket_tool = cuboid([65.0, 15.0, 20.0], [85.0, 35.0, 50.0]);
    let cut = difference(&filleted, &pocket_tool, PLANAR_TOL).map_err(|error| {
        format!(
            "acid block stage 3 coplanar step pocket: {}",
            describe_error(&error)
        )
    })?;
    let volume3 = volume2 - 20.0 * 20.0 * 20.0;
    audit_stage(
        "acid block stage 3 coplanar step pocket",
        &cut,
        Some(volume3),
        2.0e-3,
        "block_3",
    )?;
    super::suite_g::write_step("k_acid_block_cut_fillet_pocket", &cut)?;
    Ok(())
}

/// Area shared by two circles of radii `ra`, `rb` with centres `distance`
/// apart.
fn circle_intersection_area(ra: f64, rb: f64, distance: f64) -> f64 {
    if distance >= ra + rb {
        return 0.0;
    }
    if distance <= (ra - rb).abs() {
        return PI * ra.min(rb).powi(2);
    }
    let a = ((distance * distance + ra * ra - rb * rb) / (2.0 * distance * ra))
        .clamp(-1.0, 1.0)
        .acos();
    let b = ((distance * distance + rb * rb - ra * ra) / (2.0 * distance * rb))
        .clamp(-1.0, 1.0)
        .acos();
    let product =
        (-distance + ra + rb) * (distance + ra - rb) * (distance - ra + rb) * (distance + ra + rb);
    ra * ra * a + rb * rb * b - 0.5 * product.max(0.0).sqrt()
}

/// Deterministic midpoint integration of the eccentric vertical drill's
/// overlap with the union of two perpendicular equal cylinders.
fn eccentric_drill_removed_volume(radius: f64, center_x: f64, drill_radius: f64) -> f64 {
    const HEIGHT: f64 = 10.0;
    const SAMPLES: usize = 900;
    let step = 2.0 * drill_radius / SAMPLES as f64;
    let cell = step * step;
    let mut sum = 0.0;
    for ix in 0..SAMPLES {
        let x = center_x - drill_radius + (ix as f64 + 0.5) * step;
        for iy in 0..SAMPLES {
            let y = -drill_radius + (iy as f64 + 0.5) * step;
            if (x - center_x).powi(2) + y * y > drill_radius * drill_radius {
                continue;
            }
            let inside_vertical = x * x + y * y <= radius * radius;
            let vertical = if inside_vertical {
                HEIGHT
            } else if x.abs() <= 5.0 && y.abs() <= radius {
                let half = (radius * radius - y * y).max(0.0).sqrt();
                ((5.0 + half).min(HEIGHT) - (5.0 - half).max(0.0)).max(0.0)
            } else {
                0.0
            };
            sum += vertical * cell;
        }
    }
    sum
}

/// Perpendicular equal-cylinder union -> eccentric blind hole crossing the
/// vertical cylinder seam -> deepening to a through cross-seam hole.
///
/// The blind stage exports a STEP under `roundtrip_` so `--oracles` compares
/// it with SolidCraft and Gmsh order 2. The through-hole stage is kept honest:
/// if the kernel refuses the seam-crossing cut, the case fails naming that
/// stage.
fn acid_cylinders_union_cross_drill() -> Result<(), String> {
    let vertical = cylinder_z(0.0, 0.0, 0.0, 2.0, 10.0, 8)?;
    let horizontal = cylinder_x(-5.0, 0.0, 5.0, 2.0, 10.0, 8)?;
    let tee = or(&vertical, &horizontal, PLANAR_TOL)
        .map_err(|error| format!("acid cylinders stage 0 union: {}", describe_error(&error)))?;
    let volume0 = 2.0 * PI * 4.0 * 10.0 - 16.0 * 8.0 / 3.0;
    audit_stage(
        "acid cylinders stage 0 union",
        &tee,
        Some(volume0),
        2.0e-3,
        "cylinders_0",
    )?;

    // Eccentric blind drill from the top: it spans x = 1.2..2.2, so it cuts
    // across the vertical cylinder's x = 2 seam while ending at z = 7.5.
    let blind_tool = cylinder_z(1.7, 0.0, 7.5, 0.5, 3.5, 8)?;
    let blind = difference(&tee, &blind_tool, PLANAR_TOL).map_err(|error| {
        format!(
            "acid cylinders stage 1 eccentric seam-crossing blind drill: {}",
            describe_error(&error)
        )
    })?;
    let lens = circle_intersection_area(2.0, 0.5, 1.7);
    let volume1 = volume0 - lens * (10.0 - 7.5);
    audit_stage(
        "acid cylinders stage 1 eccentric seam-crossing blind drill",
        &blind,
        Some(volume1),
        2.0e-3,
        "cylinders_1",
    )?;
    // Discovered by `--oracles` and compared with SolidCraft and Gmsh order 2.
    super::suite_g::write_step("k_acid_cylinders_union_cross_drill", &blind)?;

    // Deepen the hole through the whole tee; this crosses the seam in both
    // cylinder shells and is the stage that previously surfaced a kernel
    // intersection defect.
    let through_tool = cylinder_z(1.7, 0.0, -1.0, 0.5, 12.0, 8)?;
    let drilled = difference(&blind, &through_tool, PLANAR_TOL).map_err(|error| {
        format!(
            "acid cylinders stage 2 eccentric through seam-crossing drill: {}",
            describe_error(&error)
        )
    })?;
    let volume2 = volume0 - eccentric_drill_removed_volume(2.0, 1.7, 0.5);
    audit_stage(
        "acid cylinders stage 2 eccentric through seam-crossing drill",
        &drilled,
        Some(volume2),
        1.0e-3,
        "cylinders_2",
    )?;
    super::suite_g::write_step("k_acid_cylinders_union_cross_drill_final", &drilled)?;
    Ok(())
}

fn loft_solid() -> Result<Solid, String> {
    let sections = [(10.0, 0.0), (6.0, 15.0), (8.0, 30.0)];
    let wires: Vec<Wire> = sections
        .iter()
        .map(|(radius, z)| {
            primitive::circle(
                Point3::new(*radius, 0.0, *z),
                Point3::new(0.0, 0.0, *z),
                Vector3::unit_z(),
                16,
            )
        })
        .collect();
    let side: Shell =
        builder::try_skin_wires(&wires).map_err(|error| format!("acid loft skin: {error:?}"))?;
    let bottom = builder::try_attach_plane(&[wires[0].clone()])
        .map_err(|error| format!("acid loft bottom cap: {error:?}"))?;
    let top = builder::try_attach_plane(&[wires[2].clone()])
        .map_err(|error| format!("acid loft top cap: {error:?}"))?;
    [false, true]
        .into_iter()
        .flat_map(|invert_bottom| [false, true].map(move |invert_top| (invert_bottom, invert_top)))
        .find_map(|(invert_bottom, invert_top)| {
            let mut shell = side.clone();
            let mut bottom = bottom.clone();
            let mut top = top.clone();
            if invert_bottom {
                bottom.invert();
            }
            if invert_top {
                top.invert();
            }
            shell.push(bottom);
            shell.push(top);
            Solid::try_new(vec![shell]).ok()
        })
        .ok_or_else(|| "acid loft shell is not closed and oriented".to_owned())
}

fn outer_radius_at(z: f64) -> f64 {
    if z <= 15.0 {
        10.0 - 4.0 * z / 15.0
    } else {
        6.0 + 2.0 * (z - 15.0) / 15.0
    }
}

/// `F(a) = integral_{-1}^{1} sqrt(a^2 - y^2) dy` for `a >= 1`.
fn circular_slice_integral(a: f64) -> f64 {
    (a * a - 1.0).max(0.0).sqrt() + a * a * (1.0 / a).asin()
}

fn simpson(f: impl Fn(f64) -> f64, start: f64, end: f64, intervals: usize) -> f64 {
    let dx = (end - start) / intervals as f64;
    let sum = (1..intervals).fold(f(start) + f(end), |sum, index| {
        let z = start + index as f64 * dx;
        sum + if index % 2 == 0 { 2.0 } else { 4.0 } * f(z)
    });
    sum * dx / 3.0
}

/// Second slot crossing the core boundary: at height z the slot removes
/// `F(R(z)) - F(3)` from the annulus; integrate over `[start, end]` split at
/// the mid-station `z = 15`.
fn second_slot_removed_volume(start: f64, end: f64) -> f64 {
    let integrand =
        |z: f64| circular_slice_integral(outer_radius_at(z)) - circular_slice_integral(3.0);
    let middle = 15.0_f64.clamp(start, end);
    simpson(integrand, start, middle, 1024) + simpson(integrand, middle, end, 1024)
}

/// B-spline loft -> lift core -> second slot crossing the old cut boundary ->
/// STEP; carrier and volume accumulated across all stages.
fn acid_loft_cut_recut() -> Result<(), String> {
    let loft = loft_solid()?;
    let volume0 = PI * 1720.0;
    audit_stage(
        "acid loft stage 0 loft",
        &loft,
        Some(volume0),
        2.0e-3,
        "loft_0",
    )?;
    if non_planar_face_count(&loft) == 0 {
        return Err("acid loft stage 0: loft lost its curved carrier".to_owned());
    }

    let core = cylinder_z(0.0, 0.0, -1.0, 3.0, 32.0, 16)?;
    let hollow = difference(&loft, &core, PLANAR_TOL)
        .map_err(|error| format!("acid loft stage 1 core: {}", describe_error(&error)))?;
    let volume1 = volume0 - PI * 9.0 * 30.0;
    audit_stage(
        "acid loft stage 1 lift core",
        &hollow,
        Some(volume1),
        2.0e-3,
        "loft_1",
    )?;
    if non_planar_face_count(&hollow) == 0 {
        return Err("acid loft stage 1: lift core cut lost the loft carrier".to_owned());
    }

    let slot = cuboid([0.0, -1.0, 5.0], [25.0, 1.0, 25.0]);
    let recut = difference(&hollow, &slot, PLANAR_TOL).map_err(|error| {
        format!(
            "acid loft stage 2 crossing slot: {}",
            describe_error(&error)
        )
    })?;
    let volume2 = volume1 - second_slot_removed_volume(5.0, 25.0);
    audit_stage(
        "acid loft stage 2 crossing second slot",
        &recut,
        Some(volume2),
        2.0e-3,
        "loft_2",
    )?;
    if non_planar_face_count(&recut) == 0 {
        return Err("acid loft stage 2: second slot lost the loft carrier".to_owned());
    }
    super::suite_g::write_step("k_acid_loft_cut_recut", &recut)?;
    Ok(())
}

/// Filleted three-edge cube corner `(5,5,5)` then `shell_solid` on the top
/// face with a 2 mm wall. A clean refusal is reported as an explicit
/// fail-closed failure rather than dropping the chain.
fn acid_fillet_3edge_shell() -> Result<(), String> {
    let filleted = super::suite_h::filleted_box_corner(&[5.0, 5.0, 5.0])?;
    let open = top_open_face(&filleted, 99.0)?;
    let thickness = 2.0;
    let shelled = match shell_solid(&filleted, &[open], thickness) {
        Ok(solid) => solid,
        Err(error) => {
            return Err(format!(
                "acid fillet shell stage 1 shell_solid refused fail-closed: {error}"
            ));
        }
    };
    super::suite_g::write_step("k_acid_fillet_3edge_shell", &shelled)?;
    let audit = audit_shelled(
        "acid fillet 3-edge shell",
        &filleted,
        &shelled,
        &ShellingAuditOptions {
            target_thickness: thickness,
            min_allowed: thickness * 0.99,
            mesh_tolerance: 0.01,
            wall_tolerance: 0.01,
            max_samples: 512,
        },
    )?;
    let wall_summary = format!(
        "volume={:.6}, wall samples={} min={:.6} max={:.6} mean={:.6} p99_error={:.3e} thin={}",
        audit.volume,
        audit.wall.samples,
        audit.wall.min_thickness,
        audit.wall.max_thickness,
        audit.wall.mean_thickness,
        audit.wall.p99_error,
        audit.wall.thin_samples
    );
    if !audit.geometrically_consistent
        || !audit.gwn_consistent
        || audit.gwn_flipped != 0
        || audit.gwn_open != 0
        || audit.gwn_nested != 0
        || !audit.watertight
        || audit.self_intersections != 0
    {
        return Err(format!(
            "acid fillet shell audit failed (consistent={}, gwn={}/{}/{}/{}, watertight={:?}, si={}); {wall_summary}",
            audit.geometrically_consistent,
            audit.gwn_consistent,
            audit.gwn_flipped,
            audit.gwn_open,
            audit.gwn_nested,
            audit.watertightness,
            audit.self_intersections
        ));
    }
    if !audit.wall.is_acceptable() {
        return Err(format!(
            "acid fillet shell wall thickness rejected (target={thickness}): {wall_summary}"
        ));
    }
    let step = step_roundtrip(
        "acid fillet 3-edge shell",
        "k_acid_fillet_3edge_shell",
        &shelled,
        audit.volume,
        0.01,
    )?;
    if !step.gwn_consistent
        || !step.watertight
        || step.self_intersections != 0
        || step.relative_volume_delta > 5.0e-4
    {
        return Err(format!(
            "acid fillet shell STEP round-trip failed (gwn={}, watertight={}, si={}, delta={:.3e})",
            step.gwn_consistent,
            step.watertight,
            step.self_intersections,
            step.relative_volume_delta
        ));
    }
    Ok(())
}

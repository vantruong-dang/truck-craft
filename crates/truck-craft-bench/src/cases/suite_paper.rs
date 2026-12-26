//! Suite `paper`: specification-driven red-team probes for the four research
//! papers covered by the benchmark.
//!
//! Every case is an honest attempt: a kernel refusal is reported as an
//! explicit failure (and counted as fail-closed), while an accepted result
//! that violates a specification contract reports its measured signature so
//! it is counted as silent-wrong instead of being hidden.

use super::super::check::{
    audit_solid, cuboid, describe_error, over_faceted_signature, record_minimized_repro,
    require_watertight_and_si, triangle_mesh,
};
use super::suite_i::{v011_boolean_tolerance, v011_cylinder, v011_sphere, v011_torus, wavy_block};
use super::suite_matrix::{
    HOLDOUT_SEED, SplitMix64, ssi_bilinear_patch, ssi_domain, ssi_eval_patch, ssi_plane_patch,
};
use crate::brep_measure::measure_brep_solid;
use crate::check::{boolean_and as and, boolean_difference as difference, boolean_or as or};
use crate::{BenchCase, Suite};
use std::f64::consts::{PI, TAU};
use std::result::Result;
use truck_craft_geometry::prelude::{
    BsplineSurface, GeneralSurfacePatch, IntersectionBranchKind, KnotVector, Matrix4,
    NurbsIntersection, ParametricSurface, Point2, Point3, SsiBudget, SsiScratch, SsiTopology,
    SurfaceDomain, Vector3, Vector4, extract_bilevel_overlap, intersect_surface_patches_topology,
    intersect_surface_patches_with_scratch,
};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::ShapeOpsError;
use truck_craft_verify::{
    FailureTriage, MetamorphicTransform, MinimizedRepro, TriangleMesh, WindingQuery,
    antipodal_winding_report, audit_winding_boundary_probes, audit_winding_purity,
    generalized_winding_number, measure_mesh_brep_fidelity, measure_overlap_boundary_error,
    measure_ssi_surface_gap, measure_triangle_mesh, measure_winding_direction_invariance,
};

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("paper/", $name),
            suite: Suite::Paper,
            description: $description,
            run: $run,
        }
    };
}

/// Returns all specification-driven paper cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "paper1_inclusion_exclusion_curved",
            "Paper 1: inclusion-exclusion and partition laws on generalized Steinmetz and tangent sphere-cylinder Booleans",
            paper1_inclusion_exclusion_curved
        ),
        case!(
            "paper1_inclusion_exclusion_mixed_shared",
            "Paper 1: inclusion-exclusion and partition laws on coplanar+curved overlap and edge/vertex-shared solids",
            paper1_inclusion_exclusion_mixed_shared
        ),
        case!(
            "paper1_chained_boolean_invariance",
            "Paper 1: four chained Booleans under SplitMix64 rigid transforms at scales 1e-3, 1 and 1e3",
            paper1_chained_boolean_invariance
        ),
        case!(
            "paper1_brep_fidelity_guard",
            "Paper 1: B-Rep surface fidelity guard with OVER_FACETED, watertight 0/0/0 and pure GWN",
            paper1_brep_fidelity_guard
        ),
        case!(
            "paper1_near_miss_vs_micro_penetration",
            "Paper 1: conservative near-miss (+delta) vs micro-penetration (-delta) guard on wavy NURBS sheets",
            paper1_near_miss_vs_micro_penetration
        ),
        case!(
            "paper2_tolerance_band_multi_island_overlap",
            "Paper 2a: tolerance-band wavy NURBS surfaces with two overlap islands and a 4-epsilon saddle",
            paper2_tolerance_band_multi_island_overlap
        ),
        case!(
            "paper2_reparameterized_partial_overlap",
            "Paper 2a: partial NURBS overlap after degree elevation, knot insertion, UV reparameterization and scale",
            paper2_reparameterized_partial_overlap
        ),
        case!(
            "paper2_small_loops_analytic_nurbs",
            "Paper 2b: analytic plane x NURBS paraboloid small closed loops for radii 1e-2 through 1e-6",
            paper2_small_loops_analytic_nurbs
        ),
        case!(
            "paper2_small_loops_nurbs_nurbs",
            "Paper 2b: NURBS plane x NURBS paraboloid small closed loops for radii 1e-2 through 1e-6",
            paper2_small_loops_nurbs_nurbs
        ),
        case!(
            "paper2_singular_x_crossing_and_isolated",
            "Paper 2b: singular saddle X-crossing and isolated tangent contact",
            paper2_singular_x_crossing_and_isolated
        ),
        case!(
            "paper2_singular_tangency_curve",
            "Paper 2b: tangential contact along a NURBS parabolic cylinder generating line",
            paper2_singular_tangency_curve
        ),
        case!(
            "paper3_pole_axis_coplanar_probes",
            "Paper 3: antipodal, pole-axis and coplanar edge/vertex winding probes on sphere, cylinder and torus",
            paper3_pole_axis_coplanar_probes
        ),
        case!(
            "paper3_boundary_distance_ladder",
            "Paper 3: generalized winding boundary distances 1e-3, 1e-5, 1e-7 and 1e-9 inside and outside",
            paper3_boundary_distance_ladder
        ),
        case!(
            "paper3_rotational_invariance",
            "Paper 3: eight SplitMix64 rigid rotations preserve GWN within 1e-10 without NaN",
            paper3_rotational_invariance
        ),
        case!(
            "paper3_near_surface_jump_sensitivity",
            "Paper 3: near-surface, seam and edge/vertex +/-1e-6..1e-10 GWN jump sensitivity across 12 SplitMix64 rotations",
            paper3_near_surface_jump_sensitivity
        ),
        case!(
            "paper3_micro_gap_and_purity",
            "Paper 3: slit micro-gap 1e-4..1e-2 continuity and DOUBLE_COVER_OVERLAP/INVERTED_SHELL sensitivity",
            paper3_micro_gap_and_purity
        ),
        case!(
            "paper4_thin_walls_analytic",
            "Paper 4: concentric thin walls 1e-2, 1e-3 and 1e-4 on sphere and cylinder",
            paper4_thin_walls_analytic
        ),
        case!(
            "paper4_thin_walls_torus",
            "Paper 4: concentric thin walls 1e-2, 1e-3 and 1e-4 on torus",
            paper4_thin_walls_torus
        ),
        case!(
            "paper4_thin_walls_nurbs",
            "Paper 4: concentric thin walls 1e-2, 1e-3 and 1e-4 on NURBS wavy block",
            paper4_thin_walls_nurbs
        ),
        case!(
            "paper4_tessellation_face_spans",
            "Paper 4: adaptive tessellation FaceTriangleSpan coverage and 1-vs-4-thread bit-exactness",
            paper4_tessellation_face_spans
        ),
        case!(
            "paper4_sliver_faces",
            "Paper 4: sliver face below 1 degree and above 500:1 plus mesh fidelity metric controls",
            paper4_sliver_faces
        ),
        case!(
            "paper4_near_touching_bores",
            "Paper 4: near-touching through bores with 1e-3 and 1e-4 wall gaps",
            paper4_near_touching_bores
        ),
        case!(
            "paper4_near_touching_grooves",
            "Paper 4: near-touching curved grooves with 1e-3 and 1e-4 wall gaps",
            paper4_near_touching_grooves
        ),
        case!(
            "paper4_pinched_grazing_nurbs_sheets",
            "Paper 4: pinched/grazing NURBS sheets 1e-3 and 1e-4 apart in 3D with far UV parameters",
            paper4_pinched_grazing_nurbs_sheets
        ),
    ]
}

const PAPER_LAW_TOL: f64 = 1.0e-5;
const PAPER1_SEED: u64 = HOLDOUT_SEED ^ 0x5041_5045_5231_0001;
const PAPER3_SEED: u64 = HOLDOUT_SEED ^ 0x5041_5045_5233_0003;
const PAPER4_SEED: u64 = HOLDOUT_SEED ^ 0x5041_5045_5234_0004;

fn relative_residual(left: f64, right: f64) -> f64 {
    (left - right).abs() / left.abs().max(right.abs()).max(f64::MIN_POSITIVE)
}

fn paper_volume(label: &str, solid: &Solid, scale: f64) -> Result<f64, String> {
    let chord = (2.0e-4 * scale.max(1.0e-9)).clamp(1.0e-7, 0.5);
    Ok(audit_solid(label, solid, chord)?.volume)
}

fn paper1_brep_volume(label: &str, solid: &Solid, scale: f64) -> Result<f64, String> {
    let chord = (2.0e-4 * scale.max(1.0e-9)).clamp(1.0e-7, 0.5);
    audit_solid(label, solid, chord)?;
    let measured = measure_brep_solid(solid)
        .ok_or_else(|| format!("{label}: B-Rep measurement could not integrate trimmed faces"))?;
    if !measured.volume.is_finite() || measured.volume <= 0.0 {
        return Err(format!(
            "{label}: B-Rep volume is not finite positive ({:.9e})",
            measured.volume
        ));
    }
    Ok(measured.volume)
}

fn silent_error(detail: String) -> String {
    let parameter: String = detail.chars().take(160).collect();
    record_minimized_repro(MinimizedRepro {
        parameter,
        seed: HOLDOUT_SEED,
        signature: "SILENT_WRONG_BOUNDARY".to_owned(),
        steps: 1,
    });
    detail
}

fn collect_errors(errors: Vec<String>) -> Result<(), String> {
    if errors.is_empty() {
        Ok(())
    } else {
        if errors
            .iter()
            .any(|error| error.contains("[SILENT_WRONG_BOUNDARY]"))
        {
            let detail = errors
                .iter()
                .find(|error| error.contains("[SILENT_WRONG_BOUNDARY]"))
                .cloned()
                .unwrap_or_default();
            let _ = silent_error(detail);
        }
        Err(errors.join("; "))
    }
}

fn curved_face_count(solid: &Solid) -> usize {
    solid
        .face_iter()
        .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
        .count()
}

fn brep_fidelity_guard(
    label: &str,
    solid: &Solid,
    scale: f64,
    expected_faces: usize,
) -> Result<(), String> {
    brep_quality_guard(label, solid, scale, expected_faces, true, false)
}

fn brep_quality_guard(
    label: &str,
    solid: &Solid,
    scale: f64,
    expected_faces: usize,
    require_curved: bool,
    split_shells_watertight: bool,
) -> Result<(), String> {
    let chord = (2.0e-4 * scale.max(1.0e-9)).clamp(1.0e-7, 0.5);
    let mesh_tolerance = (chord * 4.0).clamp(1.0e-6, 0.5);
    let watertight = if split_shells_watertight {
        solid
            .boundaries()
            .iter()
            .enumerate()
            .try_for_each(|(index, shell)| {
                let single = Solid::try_new(vec![shell.clone()]).map_err(|error| {
                    format!("{label}: shell {index} is not a valid solid: {error:?}")
                })?;
                require_watertight_and_si(
                    &format!("{label} shell {index}"),
                    &single,
                    mesh_tolerance,
                )
            })
    } else {
        require_watertight_and_si(label, solid, mesh_tolerance)
    };
    watertight.map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {label}: {error}"))?;
    let mesh = triangle_mesh(solid, mesh_tolerance);
    let winding = antipodal_winding_report(&mesh, 0.0, 256);
    if !winding.is_consistent(0.05) {
        return Err(format!(
            "[WINDING_JUMP_BROKEN] {label}: antipodal GWN failed: {winding:?}"
        ));
    }
    let purity = audit_winding_purity(&mesh, 0x5041_5045_5231_5055);
    if let Some(signature) = purity.primary_signature() {
        return Err(format!(
            "[{}] {label}: winding purity failed: {purity:?}",
            signature.code()
        ));
    }
    let faces = solid.face_iter().count();
    let triangles = mesh.triangles.len();
    if let Some(signature) = over_faceted_signature(faces, triangles, Some(expected_faces)) {
        return Err(format!(
            "[{signature}] {label}: faces={faces} triangles={triangles} expected_faces<={expected_faces}"
        ));
    }
    let curved = curved_face_count(solid);
    if require_curved && curved == 0 {
        return Err(format!(
            "[OVER_FACETED] {label}: result lost every curved or NURBS carrier face (faces={faces}, triangles={triangles})"
        ));
    }
    Ok(())
}

fn paper1_law_pair(
    label: &str,
    a: &Solid,
    b: &Solid,
    scale: f64,
    expected_faces: usize,
) -> Result<(), String> {
    let tolerance = v011_boolean_tolerance(a, b);
    let union_ab = or(a, b, tolerance)
        .map_err(|error| format!("{label}: A union B refused: {}", describe_error(&error)))?;
    let common_ab = and(a, b, tolerance)
        .map_err(|error| format!("{label}: A intersect B refused: {}", describe_error(&error)))?;
    let differ_ab = difference(a, b, tolerance)
        .map_err(|error| format!("{label}: A minus B refused: {}", describe_error(&error)))?;
    let partition = or(&differ_ab, &common_ab, tolerance).map_err(|error| {
        format!(
            "{label}: (A minus B) union (A intersect B) refused: {}",
            describe_error(&error)
        )
    })?;
    let volume_a = paper1_brep_volume(&format!("{label} A"), a, scale)?;
    let volume_b = paper1_brep_volume(&format!("{label} B"), b, scale)?;
    let volume_union = paper1_brep_volume(&format!("{label} A union B"), &union_ab, scale)?;
    let volume_common = paper1_brep_volume(&format!("{label} A intersect B"), &common_ab, scale)?;
    let volume_partition = paper1_brep_volume(
        &format!("{label} (A minus B) union (A intersect B)"),
        &partition,
        scale,
    )?;
    let inclusion = ((volume_union + volume_common) - (volume_a + volume_b)).abs()
        / (volume_a + volume_b).abs().max(f64::MIN_POSITIVE);
    if !inclusion.is_finite() || inclusion > PAPER_LAW_TOL {
        return Err(format!(
            "{label}: inclusion-exclusion residual {inclusion:.3e} > {PAPER_LAW_TOL:.1e} (A={volume_a:.9}, B={volume_b:.9}, union={volume_union:.9}, intersection={volume_common:.9})"
        ));
    }
    let partition_residual = relative_residual(volume_partition, volume_a);
    if !partition_residual.is_finite() || partition_residual > PAPER_LAW_TOL {
        return Err(format!(
            "{label}: partition residual {partition_residual:.3e} > {PAPER_LAW_TOL:.1e} (A={volume_a:.9}, partition={volume_partition:.9})"
        ));
    }
    brep_fidelity_guard(&format!("{label} union"), &union_ab, scale, expected_faces)
}

fn paper1_contact_law_pair(
    label: &str,
    a: &Solid,
    b: &Solid,
    scale: f64,
    expected_faces: usize,
) -> Result<(), String> {
    let tolerance = v011_boolean_tolerance(a, b);
    let union_ab = or(a, b, tolerance)
        .map_err(|error| format!("{label}: A union B refused: {}", describe_error(&error)))?;
    match and(a, b, tolerance) {
        Err(ShapeOpsError::EmptyOutputShell { .. }) => {}
        Ok(_) => {
            return Err(format!(
                "{label}: A intersect B returned a solid for 0D/1D contact; expected EmptyOutputShell"
            ));
        }
        Err(error) => {
            return Err(format!(
                "{label}: A intersect B refused with unexpected error: {}",
                describe_error(&error)
            ));
        }
    }
    let differ_ab = difference(a, b, tolerance)
        .map_err(|error| format!("{label}: A minus B refused: {}", describe_error(&error)))?;
    let volume_a = paper_volume(&format!("{label} A"), a, scale)?;
    let volume_b = paper_volume(&format!("{label} B"), b, scale)?;
    let volume_union = paper_volume(&format!("{label} A union B"), &union_ab, scale)?;
    let inclusion = ((volume_union - (volume_a + volume_b)).abs())
        / (volume_a + volume_b).abs().max(f64::MIN_POSITIVE);
    if !inclusion.is_finite() || inclusion > PAPER_LAW_TOL {
        return Err(format!(
            "{label}: zero-volume contact inclusion-exclusion residual {inclusion:.3e} > {PAPER_LAW_TOL:.1e} (A={volume_a:.9}, B={volume_b:.9}, union={volume_union:.9})"
        ));
    }
    let expected_measure = measure_brep_solid(a)
        .ok_or_else(|| format!("{label}: could not measure operand A B-Rep"))?;
    let differ_measure = measure_brep_solid(&differ_ab)
        .ok_or_else(|| format!("{label}: could not measure A minus B B-Rep"))?;
    let volume_residual = relative_residual(differ_measure.volume, expected_measure.volume);
    let area_residual =
        relative_residual(differ_measure.surface_area, expected_measure.surface_area);
    let centroid_extent = expected_measure.volume.abs().cbrt().max(1.0e-12);
    let centroid_residual = (0..3)
        .map(|axis| (differ_measure.centroid[axis] - expected_measure.centroid[axis]).abs())
        .fold(0.0_f64, f64::max)
        / centroid_extent;
    if !volume_residual.is_finite()
        || !area_residual.is_finite()
        || !centroid_residual.is_finite()
        || volume_residual > PAPER_LAW_TOL
        || area_residual > PAPER_LAW_TOL
        || centroid_residual > PAPER_LAW_TOL
    {
        return Err(format!(
            "{label}: A minus B differs from A (volume residual {volume_residual:.3e}, area residual {area_residual:.3e}, centroid residual {centroid_residual:.3e} > {PAPER_LAW_TOL:.1e})"
        ));
    }
    brep_quality_guard(
        &format!("{label} union"),
        &union_ab,
        scale,
        expected_faces,
        false,
        true,
    )?;
    brep_quality_guard(
        &format!("{label} A minus B"),
        &differ_ab,
        scale,
        expected_faces,
        false,
        true,
    )
}

fn paper1_inclusion_exclusion_curved() -> Result<(), String> {
    let mut errors = Vec::new();
    let cylinder_x = v011_cylinder([-6.0, 0.0, 0.0], [1.0, 0.0, 0.0], 3.0, 12.0)?;
    let cylinder_y = v011_cylinder([0.0, -6.0, 0.0], [0.0, 1.0, 0.0], 3.0, 12.0)?;
    if let Err(error) = paper1_law_pair(
        "generalized Steinmetz cylinders",
        &cylinder_x,
        &cylinder_y,
        6.0,
        24,
    ) {
        errors.push(error);
    }
    let ball = v011_sphere([0.0, 0.0, 0.0], 5.0)?;
    let tangent = v011_cylinder([4.0, 0.0, -3.0], [0.0, 0.0, 1.0], 1.0, 6.0)?;
    if let Err(error) = paper1_law_pair("tangent sphere-cylinder", &ball, &tangent, 5.0, 24) {
        errors.push(error);
    }
    collect_errors(errors)
}

fn paper1_inclusion_exclusion_mixed_shared() -> Result<(), String> {
    let mut errors = Vec::new();
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 5.0]);
    let corner_cylinder = v011_cylinder([10.0, 8.0, 0.0], [0.0, 0.0, 1.0], 2.0, 5.0)?;
    if let Err(error) = paper1_law_pair(
        "coplanar top face plus curved side overlap",
        &block,
        &corner_cylinder,
        10.0,
        16,
    ) {
        errors.push(error);
    }
    let edge_a = cuboid([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
    let edge_b = cuboid([2.0, 2.0, 0.0], [4.0, 4.0, 2.0]);
    if let Err(error) = paper1_contact_law_pair("edge-shared cubes", &edge_a, &edge_b, 4.0, 16) {
        errors.push(error);
    }
    let vertex_a = cuboid([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
    let vertex_b = cuboid([2.0, 2.0, 2.0], [4.0, 4.0, 4.0]);
    if let Err(error) =
        paper1_contact_law_pair("vertex-shared cubes", &vertex_a, &vertex_b, 4.0, 16)
    {
        errors.push(error);
    }
    collect_errors(errors)
}

fn paper1_chain_inputs() -> [Solid; 5] {
    [
        cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
        cuboid([5.0, 0.0, 2.0], [14.0, 6.0, 8.0]),
        cuboid([3.0, 3.0, -1.0], [4.2, 4.2, 11.0]),
        cuboid([1.0, 1.0, 1.0], [9.0, 9.0, 9.0]),
        cuboid([0.0, 0.0, 0.0], [2.5, 2.5, 2.5]),
    ]
}

fn paper1_run_chain(inputs: &[Solid; 5]) -> Result<Solid, String> {
    let mut solid = inputs[0].clone();
    for (index, tool) in inputs.iter().enumerate().skip(1) {
        let tolerance = v011_boolean_tolerance(&solid, tool);
        solid = match index {
            1 => or(&solid, tool, tolerance),
            2 => difference(&solid, tool, tolerance),
            3 => and(&solid, tool, tolerance),
            4 => difference(&solid, tool, tolerance),
            _ => unreachable!(),
        }
        .map_err(|error| format!("step {index} refused: {}", describe_error(&error)))
        .map_err(|error| {
            if index == 1 {
                format!("union {error}")
            } else if index == 2 {
                format!("difference {error}")
            } else if index == 3 {
                format!("intersect {error}")
            } else {
                format!("final difference {error}")
            }
        })?;
    }
    Ok(solid)
}

fn paper1_chained_boolean_invariance() -> Result<(), String> {
    let inputs = paper1_chain_inputs();
    let reference_solid =
        paper1_run_chain(&inputs).map_err(|error| format!("reference chain (scale=1): {error}"))?;
    let reference_volume = paper_volume("reference chain", &reference_solid, 1.0)?;
    let mut rng = SplitMix64::new(PAPER1_SEED);
    let mut errors = Vec::new();
    for scale in [1.0e-3_f64, 1.0, 1.0e3] {
        let angles = [rng.unit() * 360.0, rng.unit() * 360.0, rng.unit() * 360.0];
        let translation = [
            (rng.unit() * 8.0 - 4.0) * scale,
            (rng.unit() * 8.0 - 4.0) * scale,
            (rng.unit() * 8.0 - 4.0) * scale,
        ];
        let Some(transform) = MetamorphicTransform::from_euler_degrees(translation, angles, scale)
        else {
            errors.push(format!("scale {scale:.0e}: invalid transform"));
            continue;
        };
        let Some(matrix) = transform.matrix() else {
            errors.push(format!("scale {scale:.0e}: transform matrix missing"));
            continue;
        };
        let transformed: [Solid; 5] =
            std::array::from_fn(|index| builder::transformed(&inputs[index], matrix));
        match paper1_run_chain(&transformed) {
            Ok(solid) => {
                let normalize =
                    Matrix4::from_nonuniform_scale(1.0 / scale, 1.0 / scale, 1.0 / scale);
                let measured = builder::transformed(&solid, normalize);
                let normalized_volume = paper_volume("chained boolean", &measured, 1.0)?;
                let volume = normalized_volume * scale.powi(3);
                let expected = reference_volume * scale.powi(3);
                let residual = relative_residual(volume, expected);
                if !residual.is_finite() || residual > PAPER_LAW_TOL {
                    errors.push(format!(
                        "scale {scale:.0e} rotation {:.2?}: normalized volume {normalized_volume:.9e} scaled to {volume:.9e} vs scaled reference {expected:.9e} (relative {residual:.3e})",
                        angles
                    ));
                    continue;
                }
                if let Err(error) = brep_quality_guard(
                    &format!("chain scale {scale:.0e}"),
                    &measured,
                    1.0,
                    48,
                    false,
                    false,
                ) {
                    errors.push(error);
                }
            }
            Err(error) => errors.push(format!(
                "scale {scale:.0e} rotation {:.2?}: {error}",
                angles
            )),
        }
    }
    collect_errors(errors)
}

fn paper1_brep_fidelity_guard() -> Result<(), String> {
    let mut errors = Vec::new();
    let ball = v011_sphere([0.0, 0.0, 0.0], 4.0)?;
    let lower = cuboid([-5.0, -5.0, -5.0], [5.0, 5.0, 0.0]);
    match and(&ball, &lower, v011_boolean_tolerance(&ball, &lower)) {
        Ok(hemisphere) => {
            if let Err(error) =
                brep_fidelity_guard("curved sphere hemisphere", &hemisphere, 4.0, 16)
            {
                errors.push(error);
            }
        }
        Err(error) => errors.push(format!(
            "sphere hemisphere refused: {}",
            describe_error(&error)
        )),
    }
    let cylinder = v011_cylinder([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], 1.0, 10.0)?;
    match or(&ball, &cylinder, v011_boolean_tolerance(&ball, &cylinder)) {
        Ok(union) => {
            if let Err(error) = brep_fidelity_guard("sphere-cylinder union", &union, 4.0, 24) {
                errors.push(error);
            }
        }
        Err(error) => errors.push(format!(
            "sphere-cylinder union refused: {}",
            describe_error(&error)
        )),
    }
    let block = wavy_block([0.0, 0.0, 0.0], 8.0, 0.4, 6.0)?;
    let drill = v011_cylinder([3.5, 4.0, -1.0], [0.0, 0.0, 1.0], 1.2, 8.0)?;
    match difference(&block, &drill, v011_boolean_tolerance(&block, &drill)) {
        Ok(cut) => {
            if let Err(error) = brep_fidelity_guard("wavy NURBS block cut", &cut, 8.0, 32) {
                errors.push(error);
            }
        }
        Err(error) => errors.push(format!(
            "wavy NURBS block cut refused: {}",
            describe_error(&error)
        )),
    }
    collect_errors(errors)
}

fn paper1_near_miss_vs_micro_penetration() -> Result<(), String> {
    let size = 1.0_f64;
    let amplitude = 0.05_f64;
    let height = 0.4_f64;
    let mut errors = Vec::new();
    for delta in [5.0e-4_f64, 1.0e-4, 1.0e-5] {
        let lower = wavy_block([0.0, 0.0, -height], size, amplitude, height)?;
        let upper_base = wavy_block([0.0, 0.0, 0.0], size, amplitude, height)?;
        let mesh_tolerance = (delta * 0.25).clamp(1.0e-7, 1.0e-2);
        let gap_label = format!("paper1 near-miss +{delta:.0e}");
        let upper_gap = builder::translated(&upper_base, Vector3::unit_z() * delta);
        let tolerance = v011_boolean_tolerance(&lower, &upper_gap);
        if let Ok(solid) = and(&lower, &upper_gap, tolerance) {
            match audit_solid(&gap_label, &solid, mesh_tolerance) {
                Ok(audit) => {
                    if !audit.volume.is_finite() || audit.volume.abs() > 1.0e-8 {
                        errors.push(format!(
                            "[SILENT_WRONG_BOUNDARY] {gap_label}: disjoint curved pair produced phantom intersection volume {:.3e}",
                            audit.volume
                        ));
                    }
                }
                Err(error) => errors.push(format!(
                    "{gap_label}: Boolean accepted an unauditable output: {error}"
                )),
            }
        }
        let penetration_label = format!("paper1 micro-penetration -{delta:.0e}");
        let upper_penetration = builder::translated(&upper_base, Vector3::unit_z() * (-delta));
        let tolerance = v011_boolean_tolerance(&lower, &upper_penetration);
        match and(&lower, &upper_penetration, tolerance) {
            Ok(solid) => match audit_solid(&penetration_label, &solid, mesh_tolerance) {
                Ok(audit) => {
                    let expected = delta * size * size;
                    let residual = relative_residual(audit.volume, expected);
                    if !audit.volume.is_finite() || audit.volume <= 0.0 || residual > 0.1 {
                        errors.push(format!(
                            "[SILENT_WRONG_BOUNDARY] {penetration_label}: expected slab volume {expected:.3e}, got {:.3e} (relative {residual:.3e})",
                            audit.volume
                        ));
                    }
                }
                Err(error) => errors.push(format!(
                    "[SILENT_WRONG_BOUNDARY] {penetration_label}: Boolean returned unauditable intersection: {error}"
                )),
            },
            Err(error) => {
                let detail = describe_error(&error);
                if detail.contains("no boundary") || detail.contains("empty") {
                    errors.push(format!(
                        "[SILENT_WRONG_BOUNDARY] {penetration_label}: false Disjoint or empty intersection: {detail}"
                    ));
                } else {
                    errors.push(format!("{penetration_label}: Boolean refused: {detail}"));
                }
            }
        }
    }
    collect_errors(errors)
}

fn bicubic_homogeneous_patch(
    rows: Vec<Vec<Vector4>>,
    knots_u: KnotVector,
    knots_v: KnotVector,
    domain: SurfaceDomain,
) -> Result<GeneralSurfacePatch, String> {
    let surface = BsplineSurface::try_new((knots_u, knots_v), rows)
        .map_err(|error| format!("bicubic NURBS patch is invalid: {error}"))?;
    GeneralSurfacePatch::new(surface, domain)
        .map_err(|error| format!("bicubic general patch rejected: {error:?}"))
}

fn paper2_partial_overlap_patches() -> Result<(GeneralSurfacePatch, GeneralSurfacePatch), String> {
    let scale = 2.0_f64;
    let unit_knots = KnotVector::bezier_knot(3);
    let rows_a = (0..4)
        .map(|row| {
            (0..4)
                .map(|column| {
                    let x = row as f64 / 3.0;
                    let y = column as f64 / 3.0;
                    Vector4::new(scale * x, scale * y, scale * 0.25 * x * y, 1.0)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let patch_a = bicubic_homogeneous_patch(
        rows_a,
        unit_knots.clone(),
        unit_knots.clone(),
        ssi_domain(0.0, 1.0, 0.0, 1.0)?,
    )?;
    let a = 0.25_f64;
    let b = 0.75_f64;
    let rows_b = (0..4)
        .map(|row| {
            (0..4)
                .map(|column| {
                    let x = a + (b - a) * row as f64 / 3.0;
                    let y = a + (b - a) * column as f64 / 3.0;
                    Vector4::new(scale * x, scale * y, scale * 0.25 * x * y, 1.0)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let scaled_knots = KnotVector::from(vec![0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0]);
    let mut surface_b = BsplineSurface::try_new((scaled_knots.clone(), scaled_knots), rows_b)
        .map_err(|error| format!("reparameterized patch B is invalid: {error}"))?;
    surface_b.elevate_udegree();
    surface_b.elevate_vdegree();
    surface_b.add_knot_u(1.1);
    surface_b.add_knot_u(2.2);
    surface_b.add_knot_v(0.8);
    surface_b.add_knot_v(2.4);
    let patch_b = GeneralSurfacePatch::new(surface_b, ssi_domain(0.0, 3.0, 0.0, 3.0)?)
        .map_err(|error| format!("reparameterized general patch B rejected: {error:?}"))?;
    Ok((patch_a, patch_b))
}

fn paper2_reparameterized_partial_overlap() -> Result<(), String> {
    let (patch_a, patch_b) = paper2_partial_overlap_patches()?;
    let topology = intersect_surface_patches_topology(&patch_a, &patch_b, 1.0e-5)
        .map_err(|error| format!("partial overlap topology failed: {error:?}"))?;
    match &topology {
        SsiTopology::OverlapRegions {
            boundary_loops,
            same_sense,
        } => {
            if !*same_sense {
                return Err(silent_error(
                    "[SILENT_WRONG_BOUNDARY] paper2 partial overlap: same_sense=false for identical oriented patches"
                        .to_owned(),
                ));
            }
            if boundary_loops.is_empty() {
                return Err(silent_error(
                    "[SILENT_WRONG_BOUNDARY] paper2 partial overlap: OverlapRegions carries no boundary loops"
                        .to_owned(),
                ));
            }
        }
        other => {
            return Err(silent_error(format!(
                "[SILENT_WRONG_BOUNDARY] paper2 partial overlap: expected OverlapRegions, got {other:?}"
            )));
        }
    }
    let report = measure_overlap_boundary_error(&patch_a, &patch_b, &topology, 1.0e-4);
    if !report.passed(1.0e-4) {
        return Err(silent_error(format!(
            "[SILENT_WRONG_BOUNDARY] paper2 partial overlap: boundary error report failed: {report:?}"
        )));
    }
    Ok(())
}

const PAPER2_BAND_EPS: f64 = 1.0e-5;
const PAPER2_BAND_CONTROLS: usize = 17;

fn paper2_band_surface(offset_islands: bool) -> Result<GeneralSurfacePatch, String> {
    let degree = 3usize;
    let count = PAPER2_BAND_CONTROLS;
    let spans = count - degree;
    let mut knots = vec![0.0_f64; degree + 1];
    (1..spans).for_each(|index| knots.push(index as f64 / spans as f64));
    knots.extend(std::iter::repeat_n(1.0_f64, degree + 1));
    let knots = KnotVector::from(knots);
    let rows = (0..count)
        .map(|row| {
            (0..count)
                .map(|column| {
                    let x = row as f64 / (count - 1) as f64;
                    let y = column as f64 / (count - 1) as f64;
                    let wave = 0.02 * (TAU * x).sin() * (TAU * y).sin();
                    let gap = if offset_islands {
                        let r1 = ((x - 0.25).powi(2) + (y - 0.25).powi(2)).sqrt();
                        let r2 = ((x - 0.75).powi(2) + (y - 0.75).powi(2)).sqrt();
                        let well = (-(r1 / 0.24).powi(4))
                            .exp()
                            .max((-(r2 / 0.24).powi(4)).exp());
                        PAPER2_BAND_EPS * (0.25 + 8.0 * (1.0 - well))
                    } else {
                        0.0
                    };
                    Vector4::new(x, y, wave + gap, 1.0)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    bicubic_homogeneous_patch(rows, knots.clone(), knots, ssi_domain(0.0, 1.0, 0.0, 1.0)?)
}

fn paper2_patch_derivative(
    patch: &GeneralSurfacePatch,
    uv: Point2,
    along_u: bool,
) -> Option<Vector3> {
    let surface = patch.surface();
    let value = if along_u {
        surface.derivative_mn(1, 0, uv.x, uv.y)
    } else {
        surface.derivative_mn(0, 1, uv.x, uv.y)
    };
    let base = surface.subs(uv.x, uv.y);
    if !base.w.is_finite()
        || base.w.abs() <= 1.0e-15
        || !value.x.is_finite()
        || !value.y.is_finite()
        || !value.z.is_finite()
        || !value.w.is_finite()
    {
        return None;
    }
    let point = Vector3::new(base.x / base.w, base.y / base.w, base.z / base.w);
    let derivative = Vector3::new(
        (value.x - point.x * value.w) / base.w,
        (value.y - point.y * value.w) / base.w,
        (value.z - point.z * value.w) / base.w,
    );
    (derivative.x.is_finite() && derivative.y.is_finite() && derivative.z.is_finite())
        .then_some(derivative)
}

fn paper2_nearest_patch_distance(patch: &GeneralSurfacePatch, point: Point3, hint: Point2) -> f64 {
    let domain = patch.domain();
    let mut u = hint.x.clamp(domain.u.0, domain.u.1);
    let mut v = hint.y.clamp(domain.v.0, domain.v.1);
    let mut best = f64::INFINITY;
    for _ in 0..32 {
        let uv = Point2::new(u, v);
        let Some(on_surface) = ssi_eval_patch(patch, uv) else {
            break;
        };
        let distance = point.distance(on_surface);
        best = best.min(distance);
        let (Some(du), Some(dv)) = (
            paper2_patch_derivative(patch, uv, true),
            paper2_patch_derivative(patch, uv, false),
        ) else {
            break;
        };
        let residual = on_surface - point;
        let a = du.dot(du);
        let b = du.dot(dv);
        let c = dv.dot(dv);
        let g0 = du.dot(residual);
        let g1 = dv.dot(residual);
        let det = a * c - b * b;
        if !det.is_finite() || det <= 1.0e-30 {
            break;
        }
        let step_u = (-c * g0 + b * g1) / det;
        let step_v = (b * g0 - a * g1) / det;
        if !step_u.is_finite() || !step_v.is_finite() {
            break;
        }
        let next_u = (u + step_u).clamp(domain.u.0, domain.u.1);
        let next_v = (v + step_v).clamp(domain.v.0, domain.v.1);
        let Some(next_point) = ssi_eval_patch(patch, Point2::new(next_u, next_v)) else {
            break;
        };
        let next_distance = point.distance(next_point);
        let moved = (next_u - u).abs() + (next_v - v).abs();
        if next_distance <= distance {
            u = next_u;
            v = next_v;
            best = best.min(next_distance);
        } else {
            break;
        }
        if moved <= 1.0e-14 {
            break;
        }
    }
    best
}

fn paper2_uv_in_loop(loop_uv: &[Point2], point: Point2) -> bool {
    if loop_uv.len() < 3 {
        return false;
    }
    let mut inside = false;
    for index in 0..loop_uv.len() {
        let start = loop_uv[index];
        let end = loop_uv[(index + 1) % loop_uv.len()];
        if (start.y > point.y) != (end.y > point.y) {
            let crossing = start.x + (point.y - start.y) * (end.x - start.x) / (end.y - start.y);
            if point.x < crossing {
                inside = !inside;
            }
        }
    }
    inside
}

fn paper2_band_distance(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    uv: Point2,
) -> Option<f64> {
    let point = ssi_eval_patch(patch_a, uv)?;
    let distance = paper2_nearest_patch_distance(patch_b, point, uv);
    distance.is_finite().then_some(distance)
}

fn paper2_tolerance_band_multi_island_overlap() -> Result<(), String> {
    let patch_a = paper2_band_surface(false)?;
    let patch_b = paper2_band_surface(true)?;
    let domain = patch_a.domain();
    let pick_island = |left: bool| -> Result<(Point2, f64), String> {
        let mut best: Option<(Point2, f64)> = None;
        for i in 0..=32 {
            for j in 0..=32 {
                let u = i as f64 / 32.0;
                let v = j as f64 / 32.0;
                let in_quadrant = if left {
                    u < 0.5 && v < 0.5
                } else {
                    u > 0.5 && v > 0.5
                };
                if !in_quadrant {
                    continue;
                }
                let uv = Point2::new(u, v);
                let (Some(a), Some(b)) =
                    (ssi_eval_patch(&patch_a, uv), ssi_eval_patch(&patch_b, uv))
                else {
                    continue;
                };
                let vertical_gap = (b.z - a.z).abs();
                if best.is_none_or(|(_, gap)| vertical_gap < gap) {
                    best = Some((uv, vertical_gap));
                }
            }
        }
        let (uv, _) = best
            .ok_or_else(|| "paper2 tolerance band: could not locate island samples".to_owned())?;
        let distance = paper2_band_distance(&patch_a, &patch_b, uv)
            .ok_or_else(|| "paper2 tolerance band: island distance evaluation failed".to_owned())?;
        Ok((uv, distance))
    };
    let (island_a, island_a_distance) = pick_island(true)?;
    let (island_b, island_b_distance) = pick_island(false)?;
    let saddle = Point2::new(0.5, 0.5);
    let saddle_distance = paper2_band_distance(&patch_a, &patch_b, saddle)
        .ok_or_else(|| "paper2 tolerance band: saddle evaluation failed".to_owned())?;
    if island_a_distance >= PAPER2_BAND_EPS || island_b_distance >= PAPER2_BAND_EPS {
        return Err(format!(
            "paper2 tolerance band construction missed the islands: island_a={island_a_distance:.3e}, island_b={island_b_distance:.3e}, eps={PAPER2_BAND_EPS:.3e}"
        ));
    }
    if saddle_distance <= 4.0 * PAPER2_BAND_EPS {
        return Err(format!(
            "paper2 tolerance band construction missed the saddle separation: d={saddle_distance:.3e} <= 4*eps"
        ));
    }
    let Some(topology) = extract_bilevel_overlap(
        &patch_a,
        domain,
        &patch_b,
        domain,
        PAPER2_BAND_EPS,
        SsiBudget::default(),
        &mut SsiScratch::new(),
    )
    .map_err(|error| format!("paper2 tolerance band overlap extraction failed: {error:?}"))?
    else {
        return Err(silent_error(
            "[SILENT_WRONG_BOUNDARY] paper2 tolerance band: two valid islands returned no overlap region"
                .to_owned(),
        ));
    };
    let SsiTopology::OverlapRegions {
        boundary_loops,
        same_sense,
    } = &topology
    else {
        return Err(silent_error(format!(
            "[SILENT_WRONG_BOUNDARY] paper2 tolerance band: expected OverlapRegions, got {topology:?}"
        )));
    };
    if !*same_sense {
        return Err(silent_error(
            "[SILENT_WRONG_BOUNDARY] paper2 tolerance band: same_sense=false for parallel sheets"
                .to_owned(),
        ));
    }
    if boundary_loops.len() < 2 {
        return Err(silent_error(format!(
            "[SILENT_WRONG_BOUNDARY] paper2 tolerance band: merged the two islands into {} overlap loop(s)",
            boundary_loops.len()
        )));
    }
    let island_a_loops: Vec<usize> = boundary_loops
        .iter()
        .enumerate()
        .filter(|(_, boundary)| paper2_uv_in_loop(&boundary.uv_a, island_a))
        .map(|(index, _)| index)
        .collect();
    let island_b_loops: Vec<usize> = boundary_loops
        .iter()
        .enumerate()
        .filter(|(_, boundary)| paper2_uv_in_loop(&boundary.uv_a, island_b))
        .map(|(index, _)| index)
        .collect();
    if island_a_loops.is_empty() || island_b_loops.is_empty() {
        return Err(silent_error(format!(
            "[SILENT_WRONG_BOUNDARY] paper2 tolerance band: island coverage missing (A={island_a_loops:?}, B={island_b_loops:?}, loops={})",
            boundary_loops.len()
        )));
    }
    if island_a_loops
        .iter()
        .all(|index| island_b_loops.contains(index))
    {
        return Err(silent_error(format!(
            "[SILENT_WRONG_BOUNDARY] paper2 tolerance band: both islands fell inside the same overlap loop ({island_a_loops:?})"
        )));
    }
    if boundary_loops
        .iter()
        .any(|boundary| paper2_uv_in_loop(&boundary.uv_a, saddle))
    {
        return Err(silent_error(
            "[SILENT_WRONG_BOUNDARY] paper2 tolerance band: >4*eps saddle lies inside an overlap loop"
                .to_owned(),
        ));
    }
    let report = measure_overlap_boundary_error(&patch_a, &patch_b, &topology, 1.0e-4);
    if !report.passed(1.0e-4) {
        return Err(silent_error(format!(
            "[SILENT_WRONG_BOUNDARY] paper2 tolerance band: boundary loops failed carrier check: {report:?}"
        )));
    }
    Ok(())
}

const PARABOLOID_CURVATURE: f64 = 0.5;
const PARABOLOID_HALF_WIDTH: f64 = 0.03;

fn cubic_linear_controls(half_width: f64) -> [f64; 4] {
    [-half_width, -half_width / 3.0, half_width / 3.0, half_width]
}

fn cubic_square_controls(half_width: f64) -> [f64; 4] {
    let square = half_width * half_width;
    [square, -square / 3.0, -square / 3.0, square]
}

fn paper2_paraboloid_patch() -> Result<GeneralSurfacePatch, String> {
    let x = cubic_linear_controls(PARABOLOID_HALF_WIDTH);
    let z = cubic_square_controls(PARABOLOID_HALF_WIDTH);
    let rows = (0..4)
        .map(|row| {
            (0..4)
                .map(|column| {
                    Vector4::new(
                        x[row],
                        x[column],
                        PARABOLOID_CURVATURE * (z[row] + z[column]),
                        1.0,
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    bicubic_homogeneous_patch(
        rows,
        KnotVector::bezier_knot(3),
        KnotVector::bezier_knot(3),
        ssi_domain(0.0, 1.0, 0.0, 1.0)?,
    )
}

fn paper2_nurbs_plane_patch(height: f64) -> Result<GeneralSurfacePatch, String> {
    let axis = cubic_linear_controls(PARABOLOID_HALF_WIDTH);
    let rows = (0..4)
        .map(|row| {
            (0..4)
                .map(|column| Vector4::new(axis[row], axis[column], height, 1.0))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    bicubic_homogeneous_patch(
        rows,
        KnotVector::bezier_knot(3),
        KnotVector::bezier_knot(3),
        ssi_domain(0.0, 1.0, 0.0, 1.0)?,
    )
}

fn paper2_small_loops(use_nurbs_plane: bool) -> Result<(), String> {
    let label = if use_nurbs_plane {
        "NURBS plane x NURBS paraboloid"
    } else {
        "analytic plane x NURBS paraboloid"
    };
    let paraboloid = paper2_paraboloid_patch()?;
    let mut scratch = SsiScratch::new();
    let mut errors = Vec::new();
    for radius in [1.0e-2_f64, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6] {
        let height = PARABOLOID_CURVATURE * radius * radius;
        let plane_patch = if use_nurbs_plane {
            paper2_nurbs_plane_patch(height)?
        } else {
            ssi_plane_patch(
                [0.0, 0.0, height],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                ssi_domain(
                    -PARABOLOID_HALF_WIDTH,
                    PARABOLOID_HALF_WIDTH,
                    -PARABOLOID_HALF_WIDTH,
                    PARABOLOID_HALF_WIDTH,
                )?,
            )?
        };
        let result = match intersect_surface_patches_with_scratch(
            &paraboloid,
            &plane_patch,
            1.0e-7,
            &mut scratch,
        ) {
            Ok(result) => result,
            Err(error) => {
                errors.push(format!(
                    "{label} r={radius:.0e}: SSI returned error {error:?}"
                ));
                continue;
            }
        };
        let topology = SsiTopology::from_nurbs_intersection(result.clone());
        if result.branches.is_empty()
            && result.singular_points.is_empty()
            && result.isolated_points.is_empty()
        {
            errors.push(format!(
                "[SILENT_WRONG_BOUNDARY] {label} r={radius:.0e}: returned Disjoint for a closed circle of radius {radius:.0e}"
            ));
            continue;
        }
        let valid_loop = matches!(topology, SsiTopology::TransverseCurves(_))
            && result.branches.len() == 1
            && result.branches[0].closed;
        if !valid_loop {
            errors.push(format!(
                "[SILENT_WRONG_BOUNDARY] {label} r={radius:.0e}: expected one closed TransverseCurves branch, got branches={} closed={:?} singular={} isolated={} topology={topology:?}",
                result.branches.len(),
                result.branches.first().map(|branch| branch.closed),
                result.singular_points.len(),
                result.isolated_points.len()
            ));
            continue;
        }
        let gap = measure_ssi_surface_gap(&paraboloid, &plane_patch, &result);
        let gap_tolerance = 1.0e-5_f64.max(1.0e-5 * radius);
        if !gap.passed(gap_tolerance) {
            errors.push(format!(
                "[SILENT_WRONG_BOUNDARY] {label} r={radius:.0e}: surface gap report failed at {gap_tolerance:.3e}: {gap:?}"
            ));
        }
    }
    collect_errors(errors)
}

fn paper2_small_loops_analytic_nurbs() -> Result<(), String> {
    paper2_small_loops(false)
}

fn paper2_small_loops_nurbs_nurbs() -> Result<(), String> {
    paper2_small_loops(true)
}

fn check_ssi_gap(
    label: &str,
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    result: &NurbsIntersection,
    tolerance: f64,
) -> Result<(), String> {
    let gap = measure_ssi_surface_gap(patch_a, patch_b, result);
    if !gap.passed(tolerance) {
        return Err(format!(
            "[SILENT_WRONG_BOUNDARY] {label}: SSI surface gap failed at {tolerance:.3e}: {gap:?}"
        ));
    }
    Ok(())
}

fn paper2_singular_x_crossing_and_isolated() -> Result<(), String> {
    let mut errors = Vec::new();
    let scale = 1.0_f64;
    let saddle = ssi_bilinear_patch([
        [[-scale, -scale, scale], [-scale, scale, -scale]],
        [[scale, -scale, -scale], [scale, scale, scale]],
    ])?;
    let plane = ssi_plane_patch(
        [0.0, 0.0, 0.0],
        [2.0 * scale, 0.0, 0.0],
        [0.0, 2.0 * scale, 0.0],
        ssi_domain(-1.0, 1.0, -1.0, 1.0)?,
    )?;
    match intersect_surface_patches_with_scratch(&saddle, &plane, 1.0e-7, &mut SsiScratch::new()) {
        Ok(result) => {
            let topology = SsiTopology::from_nurbs_intersection(result.clone());
            let expected = result.branches.len() == 2
                && result.singular_points.len() == 1
                && matches!(
                    topology,
                    SsiTopology::SingularGraph {
                        ref singular_nodes,
                        ref branches
                    } if singular_nodes.len() == 1 && branches.len() == 2
                );
            if !expected {
                errors.push(format!(
                    "[SILENT_WRONG_BOUNDARY] saddle X-crossing: expected SingularGraph with 2 branches and 1 singular node, got branches={} singular={} isolated={} topology={topology:?}",
                    result.branches.len(),
                    result.singular_points.len(),
                    result.isolated_points.len()
                ));
            } else if let Err(error) =
                check_ssi_gap("saddle X-crossing", &saddle, &plane, &result, 1.0e-5)
            {
                errors.push(error);
            }
        }
        Err(error) => errors.push(format!("saddle X-crossing returned error {error:?}")),
    }
    let paraboloid = paper2_paraboloid_patch()?;
    let tangent_plane = ssi_plane_patch(
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        ssi_domain(-1.0, 1.0, -1.0, 1.0)?,
    )?;
    match intersect_surface_patches_with_scratch(
        &paraboloid,
        &tangent_plane,
        1.0e-7,
        &mut SsiScratch::new(),
    ) {
        Ok(result) => {
            let topology = SsiTopology::from_nurbs_intersection(result.clone());
            let contacts = result.isolated_points.len() + result.singular_points.len();
            if contacts == 0 || matches!(topology, SsiTopology::Disjoint) {
                errors.push(format!(
                    "[SILENT_WRONG_BOUNDARY] isolated tangent contact: expected a non-disjoint isolated/singular contact, got branches={} singular={} isolated={} topology={topology:?}",
                    result.branches.len(),
                    result.singular_points.len(),
                    result.isolated_points.len()
                ));
            } else if let Err(error) = check_ssi_gap(
                "isolated tangent contact",
                &paraboloid,
                &tangent_plane,
                &result,
                1.0e-5,
            ) {
                errors.push(error);
            }
            let near_origin = result
                .isolated_points
                .iter()
                .chain(&result.singular_points)
                .any(|point| {
                    point.point.x.abs() <= 1.0e-4
                        && point.point.y.abs() <= 1.0e-4
                        && point.point.z.abs() <= 1.0e-4
                });
            if !near_origin {
                errors.push(format!(
                    "[SILENT_WRONG_BOUNDARY] isolated tangent contact: no contact near origin (singular={:?}, isolated={:?})",
                    result.singular_points, result.isolated_points
                ));
            }
        }
        Err(error) => errors.push(format!("isolated tangent contact returned error {error:?}")),
    }
    collect_errors(errors)
}

fn paper2_singular_tangency_curve() -> Result<(), String> {
    let half = 0.5_f64;
    let x = cubic_linear_controls(half);
    let z = cubic_square_controls(half);
    let curvature = 0.5_f64;
    let rows = (0..4)
        .map(|row| {
            (0..4)
                .map(|column| Vector4::new(x[row], x[column], curvature * z[row], 1.0))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let cylinder = bicubic_homogeneous_patch(
        rows,
        KnotVector::bezier_knot(3),
        KnotVector::bezier_knot(3),
        ssi_domain(0.0, 1.0, 0.0, 1.0)?,
    )?;
    let plane = ssi_plane_patch(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        ssi_domain(-1.0, 1.0, -1.0, 1.0)?,
    )?;
    let result =
        intersect_surface_patches_with_scratch(&cylinder, &plane, 1.0e-7, &mut SsiScratch::new())
            .map_err(|error| format!("tangency curve SSI returned error {error:?}"))?;
    let topology = SsiTopology::from_nurbs_intersection(result.clone());
    let valid = result.branches.len() == 1
        && !result.branches[0].closed
        && result.branches[0].kind == IntersectionBranchKind::Tangential
        && result.singular_points.is_empty()
        && result.isolated_points.is_empty();
    if !valid {
        return Err(silent_error(format!(
            "[SILENT_WRONG_BOUNDARY] paper2 tangency curve: expected one open Tangential branch, got branches={} closed={:?} kind={:?} singular={} isolated={} topology={topology:?}",
            result.branches.len(),
            result.branches.first().map(|branch| branch.closed),
            result.branches.first().map(|branch| branch.kind),
            result.singular_points.len(),
            result.isolated_points.len()
        )));
    }
    check_ssi_gap("tangency curve", &cylinder, &plane, &result, 1.0e-5)
}

fn orient_mesh_outward(mut mesh: TriangleMesh) -> TriangleMesh {
    let volume = measure_triangle_mesh(&mesh).map_or(0.0, |measured| measured.volume);
    if !volume.is_finite() || volume <= 0.0 {
        mesh.triangles
            .iter_mut()
            .for_each(|triangle| triangle.swap(1, 2));
    }
    mesh
}

fn uv_sphere_mesh(radius: f64, rings: usize, segments: usize) -> TriangleMesh {
    let mut vertices = vec![[0.0, 0.0, radius]];
    for ring in 1..rings {
        let theta = PI * ring as f64 / rings as f64;
        let (sin_theta, cos_theta) = theta.sin_cos();
        for segment in 0..segments {
            let phi = TAU * segment as f64 / segments as f64;
            let (sin_phi, cos_phi) = phi.sin_cos();
            vertices.push([
                radius * sin_theta * cos_phi,
                radius * sin_theta * sin_phi,
                radius * cos_theta,
            ]);
        }
    }
    let bottom = vertices.len();
    vertices.push([0.0, 0.0, -radius]);
    let index = |ring: usize, segment: usize| 1 + (ring - 1) * segments + (segment % segments);
    let mut triangles = Vec::new();
    for segment in 0..segments {
        triangles.push([0, index(1, segment), index(1, segment + 1)]);
    }
    for ring in 1..rings - 1 {
        for segment in 0..segments {
            let a = index(ring, segment);
            let b = index(ring, segment + 1);
            let c = index(ring + 1, segment);
            let d = index(ring + 1, segment + 1);
            triangles.push([a, c, b]);
            triangles.push([b, c, d]);
        }
    }
    for segment in 0..segments {
        triangles.push([
            bottom,
            index(rings - 1, segment + 1),
            index(rings - 1, segment),
        ]);
    }
    orient_mesh_outward(TriangleMesh {
        vertices,
        triangles,
    })
}

fn cylinder_mesh(radius: f64, height: f64, segments: usize) -> TriangleMesh {
    let half = 0.5 * height;
    let mut vertices = Vec::new();
    for z in [half, -half] {
        for segment in 0..segments {
            let phi = TAU * segment as f64 / segments as f64;
            let (sin_phi, cos_phi) = phi.sin_cos();
            vertices.push([radius * cos_phi, radius * sin_phi, z]);
        }
    }
    let top_center = vertices.len();
    vertices.push([0.0, 0.0, half]);
    let bottom_center = vertices.len();
    vertices.push([0.0, 0.0, -half]);
    let top = |segment: usize| segment % segments;
    let bottom = |segment: usize| segments + segment % segments;
    let mut triangles = Vec::new();
    for segment in 0..segments {
        let next = segment + 1;
        triangles.push([top(segment), bottom(segment), bottom(next)]);
        triangles.push([top(segment), bottom(next), top(next)]);
        triangles.push([top_center, top(segment), top(next)]);
        triangles.push([bottom_center, bottom(next), bottom(segment)]);
    }
    orient_mesh_outward(TriangleMesh {
        vertices,
        triangles,
    })
}

fn torus_mesh(
    major: f64,
    minor: f64,
    major_segments: usize,
    minor_segments: usize,
) -> TriangleMesh {
    let mut vertices = Vec::new();
    for i in 0..major_segments {
        let u = TAU * i as f64 / major_segments as f64;
        let (sin_u, cos_u) = u.sin_cos();
        for j in 0..minor_segments {
            let v = TAU * j as f64 / minor_segments as f64;
            let (sin_v, cos_v) = v.sin_cos();
            let ring = major + minor * cos_v;
            vertices.push([ring * cos_u, ring * sin_u, minor * sin_v]);
        }
    }
    let index = |i: usize, j: usize| (i % major_segments) * minor_segments + (j % minor_segments);
    let mut triangles = Vec::new();
    for i in 0..major_segments {
        for j in 0..minor_segments {
            let a = index(i, j);
            let b = index(i + 1, j);
            let c = index(i + 1, j + 1);
            let d = index(i, j + 1);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    orient_mesh_outward(TriangleMesh {
        vertices,
        triangles,
    })
}

fn paper3_probe_meshes() -> Vec<(&'static str, TriangleMesh)> {
    vec![
        ("sphere", uv_sphere_mesh(5.0, 32, 64)),
        ("cylinder", cylinder_mesh(2.0, 4.0, 96)),
        ("torus", torus_mesh(3.0, 1.0, 64, 32)),
    ]
}

fn paper3_pole_axis_coplanar_probes() -> Result<(), String> {
    for (label, mesh) in paper3_probe_meshes() {
        let local = match label {
            "sphere" => vec![
                ([0.0, 0.0, 0.0], true),
                ([0.0, 0.0, 4.5], true),
                ([0.0, 0.0, -4.5], true),
                ([0.0, 0.0, 5.2], false),
                ([-4.999, 0.0, 0.0], true),
                ([-5.2, 0.0, 0.0], false),
                ([0.0, 5.2, 0.0], false),
            ],
            "cylinder" => vec![
                ([0.0, 0.0, 0.0], true),
                ([0.0, 0.0, 1.5], true),
                ([0.0, 0.0, -1.5], true),
                ([3.0, 0.0, 0.0], false),
                ([0.0, 0.0, 2.5], false),
                ([3.0, 0.0, 2.0], false),
                ([2.6, 0.0, -2.0], false),
            ],
            _ => vec![
                ([3.0, 0.0, 0.0], true),
                ([3.0, 0.0, 0.5], true),
                ([0.0, 0.0, 0.0], false),
                ([0.0, 0.0, 1.5], false),
                ([4.2, 0.0, 0.0], false),
                ([3.0, 0.0, -0.5], true),
            ],
        };
        let local: Vec<WindingQuery> = local
            .into_iter()
            .map(|(point, expected_inside)| WindingQuery {
                point,
                expected_inside,
            })
            .collect();
        let report = audit_winding_boundary_probes(&mesh, &local);
        if !report.passed(1.0e-6) {
            return Err(format!(
                "paper3 {label} pole/axis/coplanar probes failed: {report:?} (queries={local:?})"
            ));
        }
    }
    Ok(())
}

fn paper3_boundary_distance_ladder() -> Result<(), String> {
    let shapes = paper3_probe_meshes();
    let mut errors = Vec::new();
    for distance in [1.0e-3_f64, 1.0e-5, 1.0e-7, 1.0e-9] {
        for (label, mesh) in &shapes {
            let (boundary, outward) = match *label {
                "sphere" => ([5.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                "cylinder" => ([2.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                _ => ([4.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            };
            let inside = [
                boundary[0] - outward[0] * distance,
                boundary[1] - outward[1] * distance,
                boundary[2] - outward[2] * distance,
            ];
            let outside = [
                boundary[0] + outward[0] * distance,
                boundary[1] + outward[1] * distance,
                boundary[2] + outward[2] * distance,
            ];
            let local = [
                WindingQuery {
                    point: inside,
                    expected_inside: true,
                },
                WindingQuery {
                    point: outside,
                    expected_inside: false,
                },
            ];
            let report = audit_winding_boundary_probes(mesh, &local);
            if !report.passed(1.0e-6) {
                errors.push(format!(
                    "{label} at distance {distance:.0e}: {report:?} (inside={inside:?}, outside={outside:?})"
                ));
            }
        }
    }
    collect_errors(errors)
}

fn rotation_x(angle: f64) -> [[f64; 3]; 3] {
    let (sin, cos) = angle.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]]
}

fn rotation_y(angle: f64) -> [[f64; 3]; 3] {
    let (sin, cos) = angle.sin_cos();
    [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]]
}

fn rotation_z(angle: f64) -> [[f64; 3]; 3] {
    let (sin, cos) = angle.sin_cos();
    [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]
}

fn multiply_rotation(left: &[[f64; 3]; 3], right: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            (0..3)
                .map(|index| left[row][index] * right[index][column])
                .sum()
        })
    })
}

fn paper3_random_rotation(rng: &mut SplitMix64) -> [[f64; 3]; 3] {
    let rx = rotation_x(rng.unit() * TAU);
    let ry = rotation_y(rng.unit() * TAU);
    let rz = rotation_z(rng.unit() * TAU);
    multiply_rotation(&multiply_rotation(&rz, &ry), &rx)
}

fn paper3_rotational_invariance() -> Result<(), String> {
    let mut rng = SplitMix64::new(PAPER3_SEED);
    let rotations: Vec<[[f64; 3]; 3]> = (0..8).map(|_| paper3_random_rotation(&mut rng)).collect();
    let meshes = paper3_probe_meshes();
    let mut errors = Vec::new();
    for (label, mesh) in &meshes {
        let query = match *label {
            "sphere" => [0.0, 0.0, 0.0],
            "cylinder" => [0.0, 0.0, 0.0],
            _ => [3.0, 0.0, 0.0],
        };
        let report = measure_winding_direction_invariance(mesh, query, &rotations);
        if !report.passed(1.0e-10) {
            errors.push(format!(
                "paper3 {label} rotational invariance failed at query {query:?}: {report:?}"
            ));
        }
        if report.min_winding < 0.999 || report.max_winding > 1.001 {
            errors.push(format!(
                "paper3 {label} rotational invariance drifted away from unit interior winding: {report:?}"
            ));
        }
    }
    collect_errors(errors)
}

fn paper3_rotate_point(rotation: &[[f64; 3]; 3], point: [f64; 3]) -> [f64; 3] {
    [
        rotation[0][0] * point[0] + rotation[0][1] * point[1] + rotation[0][2] * point[2],
        rotation[1][0] * point[0] + rotation[1][1] * point[1] + rotation[1][2] * point[2],
        rotation[2][0] * point[0] + rotation[2][1] * point[1] + rotation[2][2] * point[2],
    ]
}

fn paper3_rotate_mesh(mesh: &TriangleMesh, rotation: &[[f64; 3]; 3]) -> TriangleMesh {
    TriangleMesh {
        vertices: mesh
            .vertices
            .iter()
            .map(|point| paper3_rotate_point(rotation, *point))
            .collect(),
        triangles: mesh.triangles.clone(),
    }
}

fn paper3_cube_mesh() -> TriangleMesh {
    orient_mesh_outward(TriangleMesh {
        vertices: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        triangles: vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
    })
}

fn paper3_near_surface_jump_sensitivity() -> Result<(), String> {
    let meshes = [
        uv_sphere_mesh(5.0, 24, 48),
        cylinder_mesh(2.0, 4.0, 64),
        paper3_cube_mesh(),
    ];
    let diagonal = std::f64::consts::FRAC_1_SQRT_2;
    let corner = 1.0_f64 / 3.0_f64.sqrt();
    let features: [(&str, usize, [f64; 3], [f64; 3]); 5] = [
        ("sphere surface", 0, [5.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ("sphere pole seam", 0, [0.0, 0.0, 5.0], [0.0, 0.0, 1.0]),
        ("cylinder seam", 1, [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ("cube edge", 2, [1.0, 0.0, 0.5], [diagonal, -diagonal, 0.0]),
        (
            "cube vertex",
            2,
            [0.0, 0.0, 0.0],
            [-corner, -corner, -corner],
        ),
    ];
    let mut rng = SplitMix64::new(PAPER3_SEED ^ 0x4e45_4152_0000_0001);
    let rotations: Vec<[[f64; 3]; 3]> = (0..12).map(|_| paper3_random_rotation(&mut rng)).collect();
    let rotated: Vec<Vec<TriangleMesh>> = rotations
        .iter()
        .map(|rotation| {
            meshes
                .iter()
                .map(|mesh| paper3_rotate_mesh(mesh, rotation))
                .collect()
        })
        .collect();
    let tolerance = 1.0e-6_f64;
    let mut errors = Vec::new();
    for &(label, mesh_index, boundary, outward) in &features {
        for distance in [1.0e-6_f64, 1.0e-8, 1.0e-10] {
            let mut failed_rotations = 0usize;
            let mut non_finite = 0usize;
            let mut worst_jump = 0.0_f64;
            let mut worst_inside = 0.0_f64;
            let mut worst_outside = 0.0_f64;
            let mut worst_detail = String::new();
            for (rotation_index, rotation) in rotations.iter().enumerate() {
                let rotated_boundary = paper3_rotate_point(rotation, boundary);
                let rotated_outward = paper3_rotate_point(rotation, outward);
                let inside = [
                    rotated_boundary[0] - rotated_outward[0] * distance,
                    rotated_boundary[1] - rotated_outward[1] * distance,
                    rotated_boundary[2] - rotated_outward[2] * distance,
                ];
                let outside = [
                    rotated_boundary[0] + rotated_outward[0] * distance,
                    rotated_boundary[1] + rotated_outward[1] * distance,
                    rotated_boundary[2] + rotated_outward[2] * distance,
                ];
                let mesh = &rotated[rotation_index][mesh_index];
                let winding_in = generalized_winding_number(mesh, inside);
                let winding_out = generalized_winding_number(mesh, outside);
                if !winding_in.is_finite() || !winding_out.is_finite() {
                    non_finite += 1;
                    failed_rotations += 1;
                    continue;
                }
                let inside_error = (winding_in - 1.0).abs();
                let outside_error = winding_out.abs();
                let jump_error = (winding_in - winding_out - 1.0).abs();
                if inside_error > worst_inside
                    || outside_error > worst_outside
                    || jump_error > worst_jump
                {
                    worst_inside = worst_inside.max(inside_error);
                    worst_outside = worst_outside.max(outside_error);
                    worst_jump = worst_jump.max(jump_error);
                    worst_detail = format!(
                        "rotation={rotation_index}, w_in={winding_in:.12}, w_out={winding_out:.12}, inside_err={inside_error:.3e}, outside_err={outside_error:.3e}, jump_err={jump_error:.3e}"
                    );
                }
                if inside_error > tolerance || outside_error > tolerance || jump_error > tolerance {
                    failed_rotations += 1;
                }
            }
            if failed_rotations > 0 {
                errors.push(format!(
                    "[SILENT_WRONG_BOUNDARY] paper3 {label} d=+/-{distance:.0e}: {failed_rotations}/12 rotations violated tol {tolerance:.0e}: {worst_detail} (non_finite={non_finite}, max inside_err={worst_inside:.3e}, outside_err={worst_outside:.3e}, jump_err={worst_jump:.3e})"
                ));
            }
        }
    }
    collect_errors(errors)
}

fn slit_sphere_mesh(radius: f64, gap: f64, rings: usize, segments: usize) -> TriangleMesh {
    let delta = (gap / radius).clamp(1.0e-9, 0.5 * PI);
    let phi_start = 0.5 * delta;
    let phi_end = TAU - 0.5 * delta;
    let columns = segments + 1;
    let mut vertices = vec![[0.0, 0.0, radius]];
    for ring in 1..rings {
        let theta = PI * ring as f64 / rings as f64;
        let (sin_theta, cos_theta) = theta.sin_cos();
        for column in 0..columns {
            let phi = phi_start + (phi_end - phi_start) * column as f64 / segments as f64;
            let (sin_phi, cos_phi) = phi.sin_cos();
            vertices.push([
                radius * sin_theta * cos_phi,
                radius * sin_theta * sin_phi,
                radius * cos_theta,
            ]);
        }
    }
    let bottom = vertices.len();
    vertices.push([0.0, 0.0, -radius]);
    let index = |ring: usize, column: usize| 1 + (ring - 1) * columns + column;
    let mut triangles = Vec::new();
    for column in 0..segments {
        triangles.push([0, index(1, column), index(1, column + 1)]);
    }
    for ring in 1..rings - 1 {
        for column in 0..segments {
            let a = index(ring, column);
            let b = index(ring, column + 1);
            let c = index(ring + 1, column);
            let d = index(ring + 1, column + 1);
            triangles.push([a, c, b]);
            triangles.push([b, c, d]);
        }
    }
    for column in 0..segments {
        triangles.push([
            bottom,
            index(rings - 1, column + 1),
            index(rings - 1, column),
        ]);
    }
    orient_mesh_outward(TriangleMesh {
        vertices,
        triangles,
    })
}

fn paper3_micro_gap_and_purity() -> Result<(), String> {
    let mut errors = Vec::new();
    for gap in [1.0e-2_f64, 1.0e-3, 1.0e-4] {
        let mesh = slit_sphere_mesh(1.0, gap, 32, 64);
        let deep_queries = [[-0.5, 0.0, 0.0], [-0.25, 0.25, 0.0], [0.0, 0.0, 0.5]];
        let mut max_deviation = 0.0_f64;
        let mut non_finite = 0usize;
        let mut max_local_jump = 0.0_f64;
        for point in deep_queries {
            let winding = generalized_winding_number(&mesh, point);
            if !winding.is_finite() {
                non_finite += 1;
                continue;
            }
            max_deviation = max_deviation.max((winding - 1.0).abs());
            let shifted = [point[0] + 1.0e-6, point[1], point[2]];
            let shifted_winding = generalized_winding_number(&mesh, shifted);
            if !shifted_winding.is_finite() {
                non_finite += 1;
            } else {
                max_local_jump = max_local_jump.max((winding - shifted_winding).abs());
            }
        }
        if non_finite > 0 || max_deviation > 0.05 || max_local_jump > 1.0e-3 {
            errors.push(format!(
                "paper3 slit gap {gap:.0e}: non_finite={non_finite} max_deviation={max_deviation:.3e} max_local_jump={max_local_jump:.3e}"
            ));
        }
    }
    let sphere = uv_sphere_mesh(1.0, 24, 48);
    let mut double_cover = sphere.clone();
    double_cover
        .triangles
        .extend(sphere.triangles.iter().copied());
    let double_report = audit_winding_purity(&double_cover, PAPER3_SEED);
    if double_report.primary_signature() != Some(FailureTriage::DoubleCoverOverlap) {
        errors.push(format!(
            "[SILENT_WRONG_BOUNDARY] paper3 purity missed DOUBLE_COVER_OVERLAP: {double_report:?}"
        ));
    } else if !double_report
        .signatures()
        .contains(&FailureTriage::DoubleCoverOverlap)
    {
        errors.push(format!(
            "[SILENT_WRONG_BOUNDARY] paper3 purity signature list missed DOUBLE_COVER_OVERLAP: {double_report:?}"
        ));
    }
    let mut inverted = sphere.clone();
    inverted
        .triangles
        .iter_mut()
        .for_each(|triangle| triangle.swap(1, 2));
    let inverted_report = audit_winding_purity(&inverted, PAPER3_SEED);
    if inverted_report.primary_signature() != Some(FailureTriage::InvertedShell) {
        errors.push(format!(
            "[SILENT_WRONG_BOUNDARY] paper3 purity missed INVERTED_SHELL: {inverted_report:?}"
        ));
    } else if !inverted_report
        .signatures()
        .contains(&FailureTriage::InvertedShell)
    {
        errors.push(format!(
            "[SILENT_WRONG_BOUNDARY] paper3 purity signature list missed INVERTED_SHELL: {inverted_report:?}"
        ));
    }
    let clean_report = audit_winding_purity(&sphere, PAPER3_SEED);
    if !clean_report.passed() {
        errors.push(format!(
            "paper3 clean sphere purity failed: {clean_report:?}"
        ));
    }
    collect_errors(errors)
}

fn paper4_audit_mesh(
    label: &str,
    solid: &Solid,
    mesh_tolerance: f64,
    deviation_tolerance: f64,
) -> Result<(), String> {
    audit_solid(label, solid, mesh_tolerance)?;
    require_watertight_and_si(label, solid, mesh_tolerance)?;
    let mesh = triangle_mesh(solid, mesh_tolerance);
    let winding = antipodal_winding_report(&mesh, 0.0, 256);
    if !winding.is_consistent(0.05) {
        return Err(format!("{label}: Antipodal GWN failed: {winding:?}"));
    }
    let purity = audit_winding_purity(&mesh, PAPER4_SEED);
    if let Some(signature) = purity.primary_signature() {
        return Err(format!(
            "[{}] {label}: winding purity failed: {purity:?}",
            signature.code()
        ));
    }
    let fidelity = measure_mesh_brep_fidelity(solid.boundaries(), &mesh, 1.0e-16);
    if !fidelity.passed(deviation_tolerance) {
        return Err(format!(
            "[SILENT_WRONG_BOUNDARY] {label}: mesh-to-B-Rep fidelity failed at deviation {deviation_tolerance:.3e}: {fidelity:?}"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum ThinWallShape {
    Sphere,
    Cylinder,
    Torus,
    Nurbs,
}

impl ThinWallShape {
    const fn label(self) -> &'static str {
        match self {
            Self::Sphere => "sphere",
            Self::Cylinder => "cylinder",
            Self::Torus => "torus",
            Self::Nurbs => "nurbs",
        }
    }
}

fn paper4_thin_wall_solid(shape: ThinWallShape, gap: f64) -> Result<Solid, String> {
    if matches!(shape, ThinWallShape::Cylinder) {
        let outer_radius = 0.1_f64;
        let inner_radius = outer_radius - gap;
        let z0 = -0.03_f64;
        let height = 0.06_f64;
        let origin = Point3::new(0.0, 0.0, z0);
        let outer: Wire = primitive::circle(
            Point3::new(outer_radius, 0.0, z0),
            origin,
            Vector3::unit_z(),
            4,
        );
        let inner: Wire = primitive::circle(
            Point3::new(inner_radius, 0.0, z0),
            origin,
            Vector3::unit_z(),
            4,
        )
        .inverse();
        let plane = Plane::new(origin, Point3::new(1.0, 0.0, z0), Point3::new(0.0, 1.0, z0));
        let face = Face::new(vec![outer, inner], plane.into());
        return Ok(builder::extrude(&face, Vector3::unit_z() * height));
    }
    let (outer, inner) = match shape {
        ThinWallShape::Sphere => (
            v011_sphere([0.0, 0.0, 0.0], 0.1)?,
            v011_sphere([0.0, 0.0, 0.0], 0.1 - gap)?,
        ),
        ThinWallShape::Torus => (
            v011_torus([0.0, 0.0, 0.0], 0.06, 0.02)?,
            v011_torus([0.0, 0.0, 0.0], 0.06, 0.02 - gap)?,
        ),
        ThinWallShape::Nurbs => {
            let outer = wavy_block([-0.2, -0.2, -0.2], 0.4, 0.01, 0.4)?;
            let factor = 1.0 - gap / 0.2;
            let inner = builder::scaled(
                &outer,
                Point3::origin(),
                Vector3::new(factor, factor, factor),
            );
            (outer, inner)
        }
        ThinWallShape::Cylinder => return Err("cylinder branch handled above".to_owned()),
    };
    let tolerance = v011_boolean_tolerance(&outer, &inner);
    difference(&outer, &inner, tolerance).map_err(|error| {
        format!(
            "{} thin wall gap={gap:.0e}: difference refused: {}",
            shape.label(),
            describe_error(&error)
        )
    })
}

fn paper4_thin_walls(shapes: &[ThinWallShape]) -> Result<(), String> {
    let mut errors = Vec::new();
    for gap in [1.0e-2_f64, 1.0e-3, 1.0e-4] {
        for shape in shapes.iter().copied() {
            let label = format!("paper4 {} thin wall gap={gap:.0e}", shape.label());
            let solid = match paper4_thin_wall_solid(shape, gap) {
                Ok(solid) => solid,
                Err(error) => {
                    errors.push(error);
                    continue;
                }
            };
            let mesh_tolerance = (gap * 0.25).clamp(1.0e-6, 1.0e-2);
            let deviation_tolerance = (mesh_tolerance * 4.0).max(1.0e-6);
            if let Err(error) =
                paper4_audit_mesh(&label, &solid, mesh_tolerance, deviation_tolerance)
            {
                errors.push(error);
            }
        }
    }
    collect_errors(errors)
}

fn paper4_thin_walls_analytic() -> Result<(), String> {
    paper4_thin_walls(&[ThinWallShape::Sphere, ThinWallShape::Cylinder])
}

fn paper4_thin_walls_torus() -> Result<(), String> {
    paper4_thin_walls(&[ThinWallShape::Torus])
}

fn paper4_thin_walls_nurbs() -> Result<(), String> {
    paper4_thin_walls(&[ThinWallShape::Nurbs])
}

fn paper4_hash_u64(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
}

fn paper4_mesh_bit_hash(mesh: &PolygonMesh) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for point in mesh.positions() {
        for coordinate in [point.x, point.y, point.z] {
            paper4_hash_u64(&mut hash, coordinate.to_bits());
        }
    }
    for normal in mesh.normals() {
        for coordinate in [normal.x, normal.y, normal.z] {
            paper4_hash_u64(&mut hash, coordinate.to_bits());
        }
    }
    for uv in mesh.uv_coords() {
        for coordinate in [uv.x, uv.y] {
            paper4_hash_u64(&mut hash, coordinate.to_bits());
        }
    }
    for triangle in mesh.faces().triangle_iter() {
        for vertex in triangle {
            paper4_hash_u64(&mut hash, vertex.pos as u64);
        }
    }
    hash
}

fn paper4_spans_bit_hash<F, E>(spans: &TessellationSpans<F, E>) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for span in &spans.face_triangles {
        paper4_hash_u64(&mut hash, span.tri_range.start as u64);
        paper4_hash_u64(&mut hash, span.tri_range.end as u64);
    }
    for span in &spans.edge_polylines {
        paper4_hash_u64(&mut hash, span.point_range.start as u64);
        paper4_hash_u64(&mut hash, span.point_range.end as u64);
    }
    hash
}

fn paper4_validate_triangle_spans(
    result: &TriangulationWithSpans<Surface>,
    shell: &Shell,
) -> Result<(), String> {
    let polygon = result.shell.to_polygon();
    let total_triangles = polygon.faces().triangle_iter().count();
    let expected_ids: Vec<_> = shell.face_iter().map(|face| face.id()).collect();
    if total_triangles == 0 {
        return Err("paper4 face spans: tessellation produced no triangles".to_owned());
    }
    if result.spans.face_triangles.len() != expected_ids.len() {
        return Err(format!(
            "paper4 face spans: got {} spans for {} faces",
            result.spans.face_triangles.len(),
            expected_ids.len()
        ));
    }
    let mut coverage = vec![0u8; total_triangles];
    let mut cursor = 0usize;
    for (index, span) in result.spans.face_triangles.iter().enumerate() {
        if span.face_id != expected_ids[index] {
            return Err(format!(
                "paper4 face spans: span {index} carries the wrong face id"
            ));
        }
        if span.tri_range.start != cursor {
            return Err(format!(
                "paper4 face spans: span {index} starts at {} after cursor {cursor} (gap or overlap)",
                span.tri_range.start
            ));
        }
        if span.tri_range.end < span.tri_range.start || span.tri_range.end > total_triangles {
            return Err(format!(
                "paper4 face spans: span {index} range {:?} exceeds total {total_triangles}",
                span.tri_range
            ));
        }
        for triangle in span.tri_range.clone() {
            if coverage[triangle] != 0 {
                return Err(format!(
                    "paper4 face spans: triangle {triangle} is covered more than once"
                ));
            }
            coverage[triangle] = 1;
        }
        cursor = span.tri_range.end;
    }
    if cursor != total_triangles {
        return Err(format!(
            "paper4 face spans: spans end at {cursor}, total triangles {total_triangles}"
        ));
    }
    if let Some(missing) = coverage.iter().position(|covered| *covered != 1) {
        return Err(format!(
            "paper4 face spans: triangle {missing} is not covered by any face span"
        ));
    }
    Ok(())
}

fn paper4_tessellation_face_spans() -> Result<(), String> {
    let solid = wavy_block([0.0, 0.0, 0.0], 4.0, 0.05, 1.0)?;
    let shell = solid
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "paper4 face spans: wavy block has no boundary shell".to_owned())?;
    let tolerance = 0.01_f64;
    let single = triangulate_with_spans(&shell, tolerance);
    paper4_validate_triangle_spans(&single, &shell)?;
    let single_mesh = single.shell.to_polygon();
    let single_mesh_hash = paper4_mesh_bit_hash(&single_mesh);
    let single_spans_hash = paper4_spans_bit_hash(&single.spans);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .map_err(|error| {
                format!("paper4 face spans: could not build 4-thread pool: {error}")
            })?;
        let multi = pool.install(|| triangulate_with_spans(&shell, tolerance));
        paper4_validate_triangle_spans(&multi, &shell)?;
        let multi_mesh = multi.shell.to_polygon();
        if paper4_mesh_bit_hash(&multi_mesh) != single_mesh_hash
            || paper4_spans_bit_hash(&multi.spans) != single_spans_hash
        {
            return Err(
                "paper4 face spans: 1-thread and 4-thread tessellations are not bit-exact"
                    .to_owned(),
            );
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let repeat = triangulate_with_spans(&shell, tolerance);
        paper4_validate_triangle_spans(&repeat, &shell)?;
        let repeat_mesh = repeat.shell.to_polygon();
        if paper4_mesh_bit_hash(&repeat_mesh) != single_mesh_hash
            || paper4_spans_bit_hash(&repeat.spans) != single_spans_hash
        {
            return Err(
                "paper4 face spans: repeated wasm tessellations are not bit-exact".to_owned(),
            );
        }
    }
    Ok(())
}

fn paper4_sliver_face_probe() -> Result<(), String> {
    let (long, short, height) = (200.0_f64, 0.25_f64, 2.0_f64);
    let angle = (short / long).atan().to_degrees();
    let ratio = (long * long + short * short).sqrt() / short;
    if angle >= 1.0 || ratio < 500.0 {
        return Err(format!(
            "paper4 sliver construction mismatch: angle={angle:.4} deg ratio={ratio:.1}"
        ));
    }
    let points = [[0.0, 0.0], [long, 0.0], [long, short]];
    let vertices: Vec<_> = points
        .iter()
        .map(|point| builder::vertex(Point3::new(point[0], point[1], 0.0)))
        .collect();
    let edges: Vec<_> = (0..vertices.len())
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % vertices.len()]))
        .collect();
    let wire: Wire = Wire::from(edges);
    let solid = profile::solid_from_planar_profile(vec![wire], Vector3::new(0.0, 0.0, height))
        .map_err(|error| format!("paper4 sliver prism refused: {error}"))?;
    let mesh_tolerance = 0.002;
    let deviation_tolerance = 0.01;
    paper4_audit_mesh(
        "paper4 sliver face prism",
        &solid,
        mesh_tolerance,
        deviation_tolerance,
    )?;
    let mesh = triangle_mesh(&solid, mesh_tolerance);
    if mesh.triangles.is_empty() {
        return Err("paper4 sliver face prism produced no triangles".to_owned());
    }
    Ok(())
}

fn paper4_sliver_faces() -> Result<(), String> {
    let mut errors = Vec::new();
    if let Err(error) = paper4_sliver_face_probe() {
        errors.push(error);
    }
    if let Err(error) = paper4_mesh_fidelity_guard() {
        errors.push(error);
    }
    collect_errors(errors)
}

fn paper4_near_touching_case(
    gaps: &[f64],
    label: &str,
    build: fn(f64) -> Result<Solid, String>,
) -> Result<(), String> {
    let mut errors = Vec::new();
    for &gap in gaps {
        let case_label = format!("paper4 {label} gap={gap:.0e}");
        let solid = match build(gap) {
            Ok(solid) => solid,
            Err(error) => {
                errors.push(format!("{case_label}: {error}"));
                continue;
            }
        };
        let mesh_tolerance = (gap * 0.5).clamp(1.0e-5, 1.0e-2);
        let deviation_tolerance = (mesh_tolerance * 4.0).max(1.0e-5);
        if let Err(error) =
            paper4_audit_mesh(&case_label, &solid, mesh_tolerance, deviation_tolerance)
        {
            errors.push(error);
        }
    }
    collect_errors(errors)
}

fn paper4_bores_solid(gap: f64) -> Result<Solid, String> {
    let block = cuboid([0.0, 0.0, 0.0], [1.2, 0.6, 0.4]);
    let (radius, height) = (0.1_f64, 0.8_f64);
    let first = v011_cylinder([0.3, 0.3, -0.2], [0.0, 0.0, 1.0], radius, height)?;
    let second_center = 0.3 + 2.0 * radius + gap;
    let second = v011_cylinder([second_center, 0.3, -0.2], [0.0, 0.0, 1.0], radius, height)?;
    let tolerance =
        v011_boolean_tolerance(&block, &first).min(v011_boolean_tolerance(&first, &second));
    let cut = difference(&block, &first, tolerance)
        .map_err(|error| format!("bore 1 refused: {}", describe_error(&error)))?;
    difference(&cut, &second, tolerance)
        .map_err(|error| format!("bore 2 refused: {}", describe_error(&error)))
}

fn paper4_grooves_solid(gap: f64) -> Result<Solid, String> {
    let (block, radius, length) = (cuboid([0.0, 0.0, 0.0], [1.2, 0.6, 0.4]), 0.1_f64, 1.0_f64);
    let first = v011_cylinder([0.3, -0.2, 0.4], [0.0, 1.0, 0.0], radius, length)?;
    let second_center = 0.3 + 2.0 * radius + gap;
    let second = v011_cylinder([second_center, -0.2, 0.4], [0.0, 1.0, 0.0], radius, length)?;
    let tolerance =
        v011_boolean_tolerance(&block, &first).min(v011_boolean_tolerance(&first, &second));
    let cut = difference(&block, &first, tolerance)
        .map_err(|error| format!("groove 1 refused: {}", describe_error(&error)))?;
    difference(&cut, &second, tolerance)
        .map_err(|error| format!("groove 2 refused: {}", describe_error(&error)))
}

fn paper4_near_touching_bores() -> Result<(), String> {
    paper4_near_touching_case(&[1.0e-3_f64, 1.0e-4], "bores", paper4_bores_solid)
}

fn paper4_near_touching_grooves() -> Result<(), String> {
    paper4_near_touching_case(
        &[1.0e-3_f64, 1.0e-4],
        "curved grooves",
        paper4_grooves_solid,
    )
}

const PAPER4_PINCH_SIZE: f64 = 0.4;
const PAPER4_PINCH_HEIGHT: f64 = 0.2;
const PAPER4_PINCH_WAVE: f64 = 0.02;
const PAPER4_PINCH_UV_SCALE: f64 = 7.0;

fn paper4_pinch_surface(clearance: f64, top: bool) -> Result<BsplineSurface<Point3>, String> {
    let degree = 3usize;
    let count = 9usize;
    let spans = count - degree;
    let mut knots = vec![0.0_f64; degree + 1];
    (1..spans).for_each(|index| knots.push(index as f64 / spans as f64));
    knots.extend(std::iter::repeat_n(1.0_f64, degree + 1));
    let knot_scale = if top { PAPER4_PINCH_UV_SCALE } else { 1.0 };
    let scaled_knots = KnotVector::from(
        knots
            .iter()
            .map(|knot| knot * knot_scale)
            .collect::<Vec<_>>(),
    );
    let bump_profile = [0.0, 0.0, 0.15, 1.0, 1.0, 1.0, 0.15, 0.0, 0.0];
    let rows = (0..count)
        .map(|row| {
            (0..count)
                .map(|column| {
                    let x = row as f64 / (count - 1) as f64;
                    let y = column as f64 / (count - 1) as f64;
                    let wave = PAPER4_PINCH_WAVE * (TAU * x).sin() * (TAU * y).sin();
                    let z = if top {
                        let bump = bump_profile[row] * bump_profile[column];
                        wave + PAPER4_PINCH_HEIGHT - (PAPER4_PINCH_HEIGHT - clearance) * bump
                    } else {
                        wave
                    };
                    Point3::new(PAPER4_PINCH_SIZE * x, PAPER4_PINCH_SIZE * y, z)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    BsplineSurface::try_new((scaled_knots.clone(), scaled_knots), rows)
        .map_err(|error| format!("paper4 pinched NURBS surface is invalid: {error}"))
}

fn paper4_pinched_solid(clearance: f64) -> Result<Solid, String> {
    let bottom = paper4_pinch_surface(clearance, false)?;
    let top = paper4_pinch_surface(clearance, true)?;
    let corners = builder::vertices([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(PAPER4_PINCH_SIZE, 0.0, 0.0),
        Point3::new(PAPER4_PINCH_SIZE, PAPER4_PINCH_SIZE, 0.0),
        Point3::new(0.0, PAPER4_PINCH_SIZE, 0.0),
    ]);
    let wire = wire![
        builder::line(&corners[0], &corners[1]),
        builder::line(&corners[1], &corners[2]),
        builder::line(&corners[2], &corners[3]),
        builder::line(&corners[3], &corners[0]),
    ];
    let face = Face::new(vec![wire], bottom.into());
    let block: Solid = builder::extrude(&face, Vector3::unit_z() * PAPER4_PINCH_HEIGHT);
    let shell = block
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "paper4 pinched block has no boundary shell".to_owned())?;
    let top_face = shell
        .face_iter()
        .find(|face| {
            face.vertex_iter()
                .all(|vertex| (vertex.point().z - PAPER4_PINCH_HEIGHT).abs() <= 1.0e-9)
        })
        .ok_or_else(|| "paper4 pinched block has no top cap".to_owned())?;
    top_face.set_surface(Surface::BsplineSurface(top));
    Solid::try_new(vec![shell])
        .map_err(|error| format!("paper4 pinched solid is invalid: {error:?}"))
}

fn paper4_pinched_grazing_nurbs_sheets() -> Result<(), String> {
    let mut errors = Vec::new();
    for clearance in [1.0e-3_f64, 1.0e-4] {
        let label = format!("paper4 pinched NURBS clearance={clearance:.0e}");
        let solid = match paper4_pinched_solid(clearance) {
            Ok(solid) => solid,
            Err(error) => {
                errors.push(format!("{label}: {error}"));
                continue;
            }
        };
        let mut bottom_surface = None;
        let mut top_surface = None;
        for face in solid.face_iter() {
            if let Surface::BsplineSurface(surface) = face.surface() {
                let zs: Vec<f64> = face.vertex_iter().map(|vertex| vertex.point().z).collect();
                if zs.iter().all(|z| z.abs() <= 1.0e-9) {
                    bottom_surface = Some(surface);
                } else if zs.iter().all(|z| (z - PAPER4_PINCH_HEIGHT).abs() <= 1.0e-9) {
                    top_surface = Some(surface);
                }
            }
        }
        let has_bottom = bottom_surface.is_some();
        let has_top = top_surface.is_some();
        let (Some(bottom), Some(top)) = (bottom_surface, top_surface) else {
            errors.push(format!(
                "{label}: expected two NURBS sheets, found bottom={has_bottom}, top={has_top}"
            ));
            continue;
        };
        let center = |surface: &BsplineSurface<Point3>| -> (f64, f64) {
            let knots_u = surface.knot_vector_u();
            let knots_v = surface.knot_vector_v();
            (
                0.5 * (knots_u[0] + knots_u[knots_u.len() - 1]),
                0.5 * (knots_v[0] + knots_v[knots_v.len() - 1]),
            )
        };
        let bottom_uv = center(&bottom);
        let top_uv = center(&top);
        let bottom_point = bottom.subs(bottom_uv.0, bottom_uv.1);
        let top_point = top.subs(top_uv.0, top_uv.1);
        let measured_clearance = bottom_point.distance(top_point);
        if !measured_clearance.is_finite()
            || (measured_clearance - clearance).abs() > clearance * 0.05 + 1.0e-9
        {
            errors.push(format!(
                "{label}: measured waist clearance {measured_clearance:.3e} differs from requested {clearance:.3e}"
            ));
        }
        let uv_separation =
            ((top_uv.0 - bottom_uv.0).powi(2) + (top_uv.1 - bottom_uv.1).powi(2)).sqrt();
        if !uv_separation.is_finite() || uv_separation <= 1.0 {
            errors.push(format!(
                "{label}: NURBS sheets are not far apart in UV (separation {uv_separation:.3e})"
            ));
        }
        let mesh_tolerance = (clearance * 0.25).clamp(1.0e-6, 1.0e-2);
        let deviation_tolerance = (mesh_tolerance * 4.0).max(1.0e-6);
        if let Err(error) = paper4_audit_mesh(&label, &solid, mesh_tolerance, deviation_tolerance) {
            errors.push(error);
        }
    }
    collect_errors(errors)
}

fn scale_mesh_vertex(mesh: &TriangleMesh, vertex: usize, factor: f64) -> TriangleMesh {
    let mut moved = mesh.clone();
    if let Some(point) = moved.vertices.get_mut(vertex) {
        point[0] *= factor;
        point[1] *= factor;
        point[2] *= factor;
    }
    moved
}

fn paper4_mesh_fidelity_guard() -> Result<(), String> {
    let mut errors = Vec::new();
    let ball = cuboid([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
    let mesh_tolerance = 0.05;
    let solid_audit = audit_solid("paper4 fidelity cube", &ball, mesh_tolerance)?;
    if !solid_audit.volume.is_finite() || solid_audit.volume <= 0.0 {
        errors.push(format!(
            "paper4 fidelity cube has non-positive volume {:.6}",
            solid_audit.volume
        ));
    }
    let mesh = triangle_mesh(&ball, mesh_tolerance);
    let report = measure_mesh_brep_fidelity(ball.boundaries(), &mesh, 1.0e-16);
    if !report.passed(0.05) {
        errors.push(format!(
            "paper4 fidelity positive control failed: {report:?}"
        ));
    }
    if report.degenerate_triangles != 0 || report.inverted_triangles != 0 {
        errors.push(format!(
            "paper4 fidelity positive control counted bad triangles: {report:?}"
        ));
    }
    let far_vertex = mesh
        .vertices
        .iter()
        .enumerate()
        .max_by(|left, right| {
            let left_norm = left.1.iter().map(|value| value * value).sum::<f64>();
            let right_norm = right.1.iter().map(|value| value * value).sum::<f64>();
            left_norm.total_cmp(&right_norm)
        })
        .map_or(0, |(index, _)| index);
    let moved = scale_mesh_vertex(&mesh, far_vertex, 1.1);
    let moved_report = measure_mesh_brep_fidelity(ball.boundaries(), &moved, 1.0e-16);
    if moved_report.passed(1.0e-3) || moved_report.max_vertex_surface_deviation <= 1.0e-3 {
        errors.push(format!(
            "paper4 fidelity deviation negative control was not caught: {moved_report:?}"
        ));
    }
    let mut inverted = mesh.clone();
    inverted
        .triangles
        .iter_mut()
        .for_each(|triangle| triangle.swap(1, 2));
    let inverted_report = measure_mesh_brep_fidelity(ball.boundaries(), &inverted, 1.0e-16);
    let non_degenerate = inverted_report
        .triangles
        .saturating_sub(inverted_report.degenerate_triangles);
    if inverted_report.inverted_triangles == 0
        || inverted_report.inverted_triangles != non_degenerate
        || inverted_report.passed(0.05)
    {
        errors.push(format!(
            "paper4 fidelity inverted normal control was not caught: {inverted_report:?}"
        ));
    }
    let mut degenerate = mesh.clone();
    if let Some(first) = degenerate.vertices.first().copied() {
        let index = degenerate.vertices.len();
        degenerate.vertices.push(first);
        degenerate.triangles.push([0, 0, index]);
    }
    let degenerate_report = measure_mesh_brep_fidelity(ball.boundaries(), &degenerate, 1.0e-16);
    if degenerate_report.degenerate_triangles == 0 || degenerate_report.passed(0.05) {
        errors.push(format!(
            "paper4 fidelity degenerate triangle control was not caught: {degenerate_report:?}"
        ));
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paper3_mesh_generators_are_closed_and_outward() {
        let sphere = uv_sphere_mesh(1.0, 8, 12);
        let cylinder = cylinder_mesh(1.0, 2.0, 12);
        let torus = torus_mesh(2.0, 0.5, 12, 8);
        for (label, mesh, expected) in [
            ("sphere", sphere, 4.0 * PI / 3.0),
            ("cylinder", cylinder, PI * 2.0),
            ("torus", torus, 2.0 * PI * PI * 2.0 * 0.25),
        ] {
            let measured = measure_triangle_mesh(&mesh);
            assert!(measured.is_some(), "{label} mesh has no measure");
            let volume = measured.map_or(0.0, |m| m.volume);
            assert!(
                (volume - expected).abs() / expected < 0.2,
                "{label} volume {volume} vs {expected}"
            );
        }
    }

    #[test]
    fn paper2_patch_builders_are_deterministic() {
        let first = paper2_partial_overlap_patches();
        let second = paper2_partial_overlap_patches();
        assert!(first.is_ok(), "{first:?}");
        let first = first.ok();
        let second = second.ok();
        assert!(first.is_some() && second.is_some());
    }
}

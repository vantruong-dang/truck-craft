//! Suite M: MassingCraft architectural massing cases.
//!
//! These are the shapes an architectural massing adapter (`.mscraft`) sends to
//! the kernel: stacked floors with coplanar joints, a spherical dome cut flat,
//! and a B-spline lofted tower with a lift core. Each case measures the TCB
//! volume checks, the Antipodal winding probes and its own release wall time
//! (recorded by the harness as `duration`).

use super::super::check::{
    PLANAR_TOL, PhaseKind, audit_solid, audit_vertex_blend, audit_winding, boolean_and as and,
    boolean_difference as difference, boolean_or as or, cuboid, cylinder_z, describe_error,
    solid_extent, sphere, time_phase, triangle_mesh,
};
use crate::cases::suite_g::write_step;
use crate::step_load::load_step_bodies_clean;
use crate::{BenchCase, Suite};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;
use std::result::Result;
use truck_craft_geometry::prelude::{Point3, Vector3};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_verify::{
    METAMORPHIC_EULER_DEGREES, MetamorphicTransform, measure_triangle_mesh, zero_area_face_count,
};

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("m/", $name),
            suite: Suite::M,
            description: $description,
            run: $run,
        }
    };
}

/// Returns all Suite M cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "stepped_tower_coplanar_union",
            "four coplanar stacked floors unioned into one tower",
            stepped_tower_coplanar_union
        ),
        case!(
            "cut_spherical_dome_roof",
            "spherical dome roof cut flat, analytic carrier must survive",
            cut_spherical_dome_roof
        ),
        case!(
            "bspline_loft_core_cut",
            "B-spline lofted tower ring with a through lift core",
            bspline_loft_core_cut
        ),
        case!(
            "boolean_algebra_laws",
            "inclusion-exclusion, partition and symmetry laws on box and cylinder-box booleans",
            boolean_algebra_laws
        ),
        case!(
            "scale_rigid_invariance",
            "uniform scale and non-axis-aligned rigid invariance of volume, area, faces and centroid",
            scale_rigid_invariance
        ),
        case!(
            "step_roundtrip_two_pass_boolean_arcs",
            "two-pass STEP roundtrip of a plate with a circular hole stays measure- and orientation-invariant",
            step_roundtrip_two_pass_boolean_arcs
        ),
        case!(
            "step_roundtrip_two_pass_revolved",
            "two-pass STEP roundtrip of a revolved sphere stays measure- and orientation-invariant",
            step_roundtrip_two_pass_revolved
        ),
        case!(
            "step_roundtrip_two_pass_complex",
            "two-pass STEP roundtrip of a wavy NURBS block cut by a cylinder stays measure- and orientation-invariant",
            step_roundtrip_two_pass_complex
        ),
    ]
}

/// Relative tolerance for self-checked metamorphic law residuals.
const LAW_RELATIVE_TOLERANCE: f64 = 1.0e-4;
/// Absolute slack for the strict `min_w >= 0` winding check.
const WINDING_MIN_SLACK: f64 = 1.0e-6;

fn relative_difference(left: f64, right: f64) -> f64 {
    (left - right).abs() / left.abs().max(right.abs()).max(f64::MIN_POSITIVE)
}

fn precise_volume(label: &str, solid: &Solid) -> Result<f64, String> {
    // Fine tessellation keeps the 1e-4 inclusion-exclusion residual well
    // inside tolerance without relying on trimmed-surface quadrature.
    Ok(audit_solid(label, solid, 0.001)?.volume)
}

fn check_boolean_algebra(label: &str, a: &Solid, b: &Solid) -> Result<(), String> {
    let union_ab = or(a, b, PLANAR_TOL)
        .map_err(|error| format!("{label}: A?B failed: {}", describe_error(&error)))?;
    let common_ab = and(a, b, PLANAR_TOL)
        .map_err(|error| format!("{label}: A?B failed: {}", describe_error(&error)))?;
    let differ_ab = difference(a, b, PLANAR_TOL)
        .map_err(|error| format!("{label}: A-B failed: {}", describe_error(&error)))?;
    let partition = or(&differ_ab, &common_ab, PLANAR_TOL)
        .map_err(|error| format!("{label}: (A-B)?(A?B) failed: {}", describe_error(&error)))?;
    let union_ba = or(b, a, PLANAR_TOL)
        .map_err(|error| format!("{label}: B?A failed: {}", describe_error(&error)))?;
    let common_ba = and(b, a, PLANAR_TOL)
        .map_err(|error| format!("{label}: B?A failed: {}", describe_error(&error)))?;

    let vol_a = precise_volume(&format!("{label} A"), a)?;
    let vol_b = precise_volume(&format!("{label} B"), b)?;
    let vol_union_ab = precise_volume(&format!("{label} A?B"), &union_ab)?;
    let vol_common_ab = precise_volume(&format!("{label} A?B"), &common_ab)?;
    let vol_partition = precise_volume(&format!("{label} (A-B)?(A?B)"), &partition)?;
    let vol_union_ba = precise_volume(&format!("{label} B?A"), &union_ba)?;
    let vol_common_ba = precise_volume(&format!("{label} B?A"), &common_ba)?;

    let inclusion_residual =
        ((vol_union_ab + vol_common_ab) - (vol_a + vol_b)).abs() / (vol_a + vol_b).abs().max(1.0);
    if inclusion_residual > LAW_RELATIVE_TOLERANCE {
        return Err(format!(
            "{label}: inclusion-exclusion residual {inclusion_residual:.3e} > {LAW_RELATIVE_TOLERANCE:.1e} (A={vol_a:.9}, B={vol_b:.9}, A?B={vol_union_ab:.9}, A?B={vol_common_ab:.9})"
        ));
    }
    let partition_residual = relative_difference(vol_partition, vol_a);
    if partition_residual > LAW_RELATIVE_TOLERANCE {
        return Err(format!(
            "{label}: partition identity residual {partition_residual:.3e} > {LAW_RELATIVE_TOLERANCE:.1e} (A={vol_a:.9}, (A-B)?(A?B)={vol_partition:.9})"
        ));
    }
    let union_symmetry = relative_difference(vol_union_ab, vol_union_ba);
    if union_symmetry > LAW_RELATIVE_TOLERANCE {
        return Err(format!(
            "{label}: union symmetry residual {union_symmetry:.3e} > {LAW_RELATIVE_TOLERANCE:.1e} (A?B={vol_union_ab:.9}, B?A={vol_union_ba:.9})"
        ));
    }
    let common_symmetry = relative_difference(vol_common_ab, vol_common_ba);
    if common_symmetry > LAW_RELATIVE_TOLERANCE {
        return Err(format!(
            "{label}: intersection symmetry residual {common_symmetry:.3e} > {LAW_RELATIVE_TOLERANCE:.1e} (A?B={vol_common_ab:.9}, B?A={vol_common_ba:.9})"
        ));
    }
    Ok(())
}

fn boolean_algebra_laws() -> Result<(), String> {
    let box_a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let box_b = cuboid([5.0, 5.0, 5.0], [15.0, 15.0, 15.0]);
    check_boolean_algebra("box pair", &box_a, &box_b)?;

    let cylinder = cylinder_z(0.0, 0.0, 0.0, 5.0, 10.0, 24)?;
    let slab = cuboid([2.0, 2.0, 4.0], [8.0, 8.0, 7.0]);
    check_boolean_algebra("cylinder-box pair", &cylinder, &slab)
}

#[derive(Clone, Copy, Debug)]
struct TessellatedShape {
    volume: f64,
    surface_area: f64,
    centroid: [f64; 3],
    faces: usize,
}

fn tessellated_shape(
    label: &str,
    solid: &Solid,
    tolerance: f64,
) -> Result<TessellatedShape, String> {
    audit_solid(label, solid, tolerance)?;
    let mesh = triangle_mesh(solid, tolerance);
    let measured = measure_triangle_mesh(&mesh)
        .ok_or_else(|| format!("{label}: tessellated shape could not be measured"))?;
    Ok(TessellatedShape {
        volume: measured.volume,
        surface_area: measured.surface_area,
        centroid: measured.centroid,
        faces: solid.face_iter().count(),
    })
}

fn check_scale_rigid(label: &str, solid: &Solid) -> Result<(), String> {
    let base_tolerance = 0.01;
    let base = tessellated_shape(&format!("{label} [base]"), solid, base_tolerance)?;
    let base_extent = solid_extent(solid).max(1.0);

    for scale in [0.1, 10.0, 500.0] {
        let transform = MetamorphicTransform::from_euler_degrees([0.0; 3], [0.0; 3], scale)
            .ok_or_else(|| format!("{label}: invalid scale {scale} transform"))?;
        let matrix = transform
            .matrix()
            .ok_or_else(|| format!("{label}: scale {scale} matrix missing"))?;
        let scaled: Solid = builder::transformed(solid, matrix);
        let measured = tessellated_shape(
            &format!("{label} [scale {scale}]"),
            &scaled,
            base_tolerance * scale,
        )?;
        let volume_error = relative_difference(measured.volume, base.volume * scale.powi(3));
        if volume_error > LAW_RELATIVE_TOLERANCE {
            return Err(format!(
                "{label} [scale {scale}]: volume {:.9} vs scaled base {:.9} (relative {volume_error:.3e})",
                measured.volume,
                base.volume * scale.powi(3)
            ));
        }
        let area_error =
            relative_difference(measured.surface_area, base.surface_area * scale * scale);
        if area_error > LAW_RELATIVE_TOLERANCE {
            return Err(format!(
                "{label} [scale {scale}]: area {:.9} vs scaled base {:.9} (relative {area_error:.3e})",
                measured.surface_area,
                base.surface_area * scale * scale
            ));
        }
        if measured.faces != base.faces {
            return Err(format!(
                "{label} [scale {scale}]: face count {} differs from base {}",
                measured.faces, base.faces
            ));
        }
        let expected_centroid = transform
            .apply_point(base.centroid)
            .ok_or_else(|| format!("{label}: scale {scale} centroid map failed"))?;
        let centroid_error = distance(measured.centroid, expected_centroid);
        let centroid_limit = 1.0e-3 * base_extent * scale;
        if centroid_error > centroid_limit {
            return Err(format!(
                "{label} [scale {scale}]: centroid {:?} vs expected {:?} (error {centroid_error:.3e} > {centroid_limit:.3e})",
                measured.centroid, expected_centroid
            ));
        }
    }

    let rigid = MetamorphicTransform::from_euler_degrees(
        [13.0, -7.0, 22.0],
        METAMORPHIC_EULER_DEGREES,
        1.0,
    )
    .ok_or_else(|| format!("{label}: invalid rigid transform"))?;
    let matrix = rigid
        .matrix()
        .ok_or_else(|| format!("{label}: rigid matrix missing"))?;
    let moved: Solid = builder::transformed(solid, matrix);
    let measured = tessellated_shape(&format!("{label} [rigid]"), &moved, base_tolerance)?;
    let volume_error = relative_difference(measured.volume, base.volume);
    if volume_error > LAW_RELATIVE_TOLERANCE {
        return Err(format!(
            "{label} [rigid]: volume {:.9} vs base {:.9} (relative {volume_error:.3e})",
            measured.volume, base.volume
        ));
    }
    let area_error = relative_difference(measured.surface_area, base.surface_area);
    if area_error > LAW_RELATIVE_TOLERANCE {
        return Err(format!(
            "{label} [rigid]: area {:.9} vs base {:.9} (relative {area_error:.3e})",
            measured.surface_area, base.surface_area
        ));
    }
    if measured.faces != base.faces {
        return Err(format!(
            "{label} [rigid]: face count {} differs from base {}",
            measured.faces, base.faces
        ));
    }
    let expected_centroid = rigid
        .apply_point(base.centroid)
        .ok_or_else(|| format!("{label}: rigid centroid map failed"))?;
    let centroid_error = distance(measured.centroid, expected_centroid);
    let centroid_limit = 1.0e-3 * base_extent;
    if centroid_error > centroid_limit {
        return Err(format!(
            "{label} [rigid]: centroid {:?} vs expected {:?} (error {centroid_error:.3e} > {centroid_limit:.3e})",
            measured.centroid, expected_centroid
        ));
    }
    Ok(())
}

fn distance(left: [f64; 3], right: [f64; 3]) -> f64 {
    ((left[0] - right[0]).powi(2) + (left[1] - right[1]).powi(2) + (left[2] - right[2]).powi(2))
        .sqrt()
}

/// Builds a hollow revolved tube from the closed rectangular profile
/// `r in [2, 3]`, `z in [0, 5]` around the Z axis. No profile edge lies on
/// the axis, so the revolved faces have no pole or degenerate axis loop.
fn revolved_tube() -> Result<Solid, String> {
    time_phase(PhaseKind::Build, || {
        let p0 = builder::vertex(Point3::new(2.0, 0.0, 0.0));
        let p1 = builder::vertex(Point3::new(3.0, 0.0, 0.0));
        let p2 = builder::vertex(Point3::new(3.0, 0.0, 5.0));
        let p3 = builder::vertex(Point3::new(2.0, 0.0, 5.0));
        let wire: Wire = vec![
            builder::line(&p0, &p1),
            builder::line(&p1, &p2),
            builder::line(&p2, &p3),
            builder::line(&p3, &p0),
        ]
        .into();
        let mut shell: Shell = builder::revolve_wire(
            &wire,
            Point3::origin(),
            Vector3::unit_z(),
            builder::SweepAngle::Closed,
            16,
        );
        let mut solid = Solid::try_new(vec![shell.clone()])
            .map_err(|error| format!("revolved tube shell is invalid: {error:?}"))?;
        if solid.triangulation(0.01).to_polygon().volume() < 0.0 {
            shell.iter_mut().for_each(|face| {
                face.invert();
            });
            solid = Solid::try_new(vec![shell])
                .map_err(|error| format!("inverted revolved tube shell is invalid: {error:?}"))?;
        }
        Ok(solid)
    })
}

fn scale_rigid_invariance() -> Result<(), String> {
    let box_shape = cuboid([-4.0, -3.0, -2.0], [6.0, 5.0, 3.0]);
    let cylinder = cylinder_z(1.5, -2.0, 0.0, 3.0, 7.0, 12)?;
    let revolved = revolved_tube()?;
    check_scale_rigid("box", &box_shape)?;
    check_scale_rigid("cylinder", &cylinder)?;
    check_scale_rigid("revolved-tube", &revolved)
}

#[derive(Clone, Copy, Debug)]
struct StepPassMetrics {
    volume: f64,
    surface_area: f64,
    faces: usize,
}

fn load_step_pass(label: &str, path: &Path) -> Result<(Solid, StepPassMetrics), String> {
    let bodies = load_step_bodies_clean(path).map_err(|error| {
        format!("[STEP_RT_DRIFT] {label}: clean STEP re-import failed: {error}")
    })?;
    if bodies.len() != 1 {
        return Err(format!(
            "[STEP_RT_DRIFT] {label}: clean re-import produced {} bodies, expected 1",
            bodies.len()
        ));
    }
    let solid = bodies
        .into_iter()
        .next()
        .ok_or_else(|| format!("[STEP_RT_DRIFT] {label}: clean re-import produced no body"))?;
    let zero_area = zero_area_face_count(solid.boundaries(), 8);
    if zero_area > 0 {
        return Err(format!(
            "[STEP_RT_ORIENTATION] {label}: re-imported zero_area_face_count={zero_area}"
        ));
    }
    let audit = audit_vertex_blend(label, &solid, 0.01).map_err(|error| {
        format!("[STEP_RT_ORIENTATION] {label}: re-imported topology/GWN audit failed: {error}")
    })?;
    if audit.winding.min_winding < -WINDING_MIN_SLACK || !audit.winding.is_consistent(0.05) {
        return Err(format!(
            "[STEP_RT_ORIENTATION] {label}: antipodal min_w={:.6}, integer_defect={:.3e}, flipped={}, open={}, nested={}",
            audit.winding.min_winding,
            audit.winding.max_integer_defect,
            audit.winding.flipped_samples,
            audit.winding.open_samples,
            audit.winding.nested_samples
        ));
    }
    let mesh = triangle_mesh(&solid, 0.01);
    let measured = measure_triangle_mesh(&mesh)
        .ok_or_else(|| format!("[STEP_RT_ORIENTATION] {label}: re-imported mesh unmeasurable"))?;
    let faces = solid.face_iter().count();
    Ok((
        solid,
        StepPassMetrics {
            volume: audit.solid.volume,
            surface_area: measured.surface_area,
            faces,
        },
    ))
}

fn run_two_pass_step(label: &str, solid: &Solid) -> Result<(), String> {
    let first_path = write_step(&format!("m_two_pass_{label}_pass1"), solid)?;
    let (first, first_metrics) = load_step_pass(&format!("{label} [pass 1]"), &first_path)?;
    let second_path = write_step(&format!("m_two_pass_{label}_pass2"), &first)?;
    let (_second, second_metrics) = load_step_pass(&format!("{label} [pass 2]"), &second_path)?;

    if first_metrics.faces != second_metrics.faces {
        return Err(format!(
            "[STEP_RT_DRIFT] {label}: face count pass1={} vs pass2={}",
            first_metrics.faces, second_metrics.faces
        ));
    }
    let volume_drift = relative_difference(first_metrics.volume, second_metrics.volume);
    if volume_drift > LAW_RELATIVE_TOLERANCE {
        return Err(format!(
            "[STEP_RT_DRIFT] {label}: volume pass1={:.9} vs pass2={:.9} (relative {volume_drift:.3e})",
            first_metrics.volume, second_metrics.volume
        ));
    }
    let area_drift = relative_difference(first_metrics.surface_area, second_metrics.surface_area);
    if area_drift > LAW_RELATIVE_TOLERANCE {
        return Err(format!(
            "[STEP_RT_DRIFT] {label}: surface area pass1={:.9} vs pass2={:.9} (relative {area_drift:.3e})",
            first_metrics.surface_area, second_metrics.surface_area
        ));
    }
    Ok(())
}

fn step_roundtrip_two_pass_boolean_arcs() -> Result<(), String> {
    let plate = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let drill = cylinder_z(10.0, 10.0, -1.0, 3.0, 12.0, 16)?;
    let solid = difference(&plate, &drill, PLANAR_TOL)
        .map_err(|error| format!("plate-hole shape failed: {}", describe_error(&error)))?;
    run_two_pass_step("boolean_arcs", &solid)
}

fn step_roundtrip_two_pass_revolved() -> Result<(), String> {
    let solid = revolved_tube()?;
    run_two_pass_step("revolved", &solid)
}

fn step_roundtrip_two_pass_complex() -> Result<(), String> {
    let block = time_phase(PhaseKind::Build, || {
        crate::cases::suite_i::wavy_block([0.0, 0.0, 0.0], 10.0, 0.5, 10.0)
    })?;
    let drill = cylinder_z(5.0, 5.0, -1.0, 1.5, 12.0, 16)?;
    let solid = difference(&block, &drill, PLANAR_TOL)
        .map_err(|error| format!("complex NURBS cut failed: {}", describe_error(&error)))?;
    run_two_pass_step("complex", &solid)
}

/// Four floors stacked on coplanar faces. The union must keep every tier and
/// the total volume is the exact sum (the tiers only share faces).
fn stepped_tower_coplanar_union() -> Result<(), String> {
    let tiers = [
        ([-20.0, -20.0, 0.0], [20.0, 20.0, 10.0]),
        ([-15.0, -15.0, 10.0], [15.0, 15.0, 20.0]),
        ([-10.0, -10.0, 20.0], [10.0, 10.0, 30.0]),
        ([-5.0, -5.0, 30.0], [5.0, 5.0, 40.0]),
    ];
    let mut tower = cuboid(tiers[0].0, tiers[0].1);
    for (index, (min, max)) in tiers.iter().enumerate().skip(1) {
        tower = or(&tower, &cuboid(*min, *max), PLANAR_TOL).map_err(|error| {
            format!(
                "stepped tower union failed at tier {index}: {}",
                describe_error(&error)
            )
        })?;
    }
    let audit = audit_solid("stepped tower", &tower, 0.01)?;
    let expected = tiers
        .iter()
        .map(|(min, max)| (max[0] - min[0]) * (max[1] - min[1]) * (max[2] - min[2]))
        .sum::<f64>();
    let allowed = 1.0e-3 * expected;
    if (audit.volume - expected).abs() > allowed {
        return Err(format!(
            "stepped tower: volume {:.6}, expected {expected:.6} (a tier was lost or duplicated)",
            audit.volume
        ));
    }
    audit_winding("stepped tower", &tower, 0.01).map(|_| ())
}

/// A hemisphere-like dome roof cut flat at `z = 10`. The cut must keep the
/// analytic spherical carrier instead of replacing it with a spline net.
fn cut_spherical_dome_roof() -> Result<(), String> {
    let radius = 20.0;
    let cut_height = 10.0;
    let ball = sphere(Point3::origin(), radius, 12)?;
    let upper_half_space = cuboid(
        [-radius - 1.0, -radius - 1.0, cut_height],
        [radius + 1.0, radius + 1.0, radius + 1.0],
    );
    let dome = and(&ball, &upper_half_space, PLANAR_TOL)
        .map_err(|error| format!("dome roof flat cut failed: {}", describe_error(&error)))?;
    let audit = audit_solid("dome roof", &dome, 0.01)?;
    let expected = PI * cut_height * cut_height * (3.0 * radius - cut_height) / 3.0;
    let allowed = 5.0e-3 * expected;
    if (audit.volume - expected).abs() > allowed {
        return Err(format!(
            "dome roof: volume {:.6}, expected {expected:.6}",
            audit.volume
        ));
    }
    let carriers = carrier_summary(&dome);
    let analytic = carriers.get("revolution").copied().unwrap_or(0)
        + carriers.get("spherical").copied().unwrap_or(0);
    let spline =
        carriers.get("bspline").copied().unwrap_or(0) + carriers.get("nurbs").copied().unwrap_or(0);
    if analytic == 0 {
        return Err(format!(
            "dome roof: the analytic spherical carrier was lost ({carriers:?})"
        ));
    }
    if spline > 0 {
        return Err(format!(
            "dome roof: the spherical carrier was converted to a spline net ({carriers:?})"
        ));
    }
    audit_winding("dome roof", &dome, 0.01).map(|_| ())
}

/// A lofted tower ring (radii 10, 6, 8 at z 0, 15, 30) with a 3 mm-radius lift
/// core cut through it. The loft's NURBS carrier must survive the cut.
fn bspline_loft_core_cut() -> Result<(), String> {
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
        builder::try_skin_wires(&wires).map_err(|error| format!("loft skin failed: {error:?}"))?;
    let bottom = builder::try_attach_plane(&[wires[0].clone()])
        .map_err(|error| format!("loft bottom cap failed: {error:?}"))?;
    let top = builder::try_attach_plane(&[wires[2].clone()])
        .map_err(|error| format!("loft top cap failed: {error:?}"))?;
    let solid = [false, true]
        .into_iter()
        .flat_map(|invert_bottom| {
            [false, true]
                .into_iter()
                .map(move |invert_top| (invert_bottom, invert_top))
        })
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
        .ok_or_else(|| {
            "loft shell with caps is not closed and oriented in any cap orientation".to_owned()
        })?;
    let before = carrier_summary(&solid);
    if before.get("bspline").copied().unwrap_or(0) + before.get("nurbs").copied().unwrap_or(0) == 0
    {
        return Err(format!("loft body has no NURBS carrier: {before:?}"));
    }
    let core = cylinder_z(0.0, 0.0, -1.0, 3.0, 32.0, 16)?;
    let result = difference(&solid, &core, PLANAR_TOL)
        .map_err(|error| format!("lift core cut failed: {}", describe_error(&error)))?;
    let audit = audit_solid("lofted tower with lift core", &result, 0.01)?;
    // Exact ring volume from the linear section radii, minus the core.
    let expected = PI * 1720.0 - PI * 9.0 * 30.0;
    let allowed = 2.0e-2 * expected;
    if (audit.volume - expected).abs() > allowed {
        return Err(format!(
            "lofted tower with lift core: volume {:.6}, expected {expected:.6}",
            audit.volume
        ));
    }
    let after = carrier_summary(&result);
    if after.get("bspline").copied().unwrap_or(0) + after.get("nurbs").copied().unwrap_or(0) == 0 {
        return Err(format!(
            "lift core cut lost the loft NURBS carrier: before={before:?} after={after:?}"
        ));
    }
    audit_winding("lofted tower with lift core", &result, 0.01).map(|_| ())
}

/// Counts faces by the kind of carrier surface they keep.
fn carrier_summary(solid: &Solid) -> BTreeMap<&'static str, usize> {
    solid
        .face_iter()
        .fold(BTreeMap::new(), |mut summary, face| {
            *summary.entry(carrier_name(&face.surface())).or_default() += 1;
            summary
        })
}

/// Short stable name of a surface carrier kind.
fn carrier_name(surface: &Surface) -> &'static str {
    match surface {
        Surface::Plane(_) => "plane",
        Surface::BsplineSurface(_) => "bspline",
        Surface::NurbsSurface(_) => "nurbs",
        Surface::RevolutionSurface(_) => "revolution",
        Surface::TsplineSurface(_) => "tspline",
        Surface::SphericalSurface(_) => "spherical",
        Surface::ToroidalSurface(_) => "torus",
    }
}

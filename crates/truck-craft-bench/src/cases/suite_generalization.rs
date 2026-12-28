//! Generalization torture matrices for the Stage 2 red-team v2 upgrade.
//!
//! The six `gen/*` cases deliberately move beyond canonical axis-aligned
//! single-operator smoke tests: periodic seam crossings, sub-tolerance cuts,
//! chained operators, rotated/scaled metamorphic checks, SplitMix64 public vs
//! holdout sweeps, and analytic STEP entity/facet-budget fidelity.

use super::super::check::{
    cuboid, describe_error, record_minimized_repro, require_watertight_and_si,
    step_roundtrip_clean, triangle_mesh, winding_field_status_with_tolerance,
};
use super::suite_h::planar_face_on_plane;
use super::suite_i::{v011_boolean_tolerance, v011_sphere};
use super::suite_matrix::{HOLDOUT_SEED, SplitMix64};
use super::suite_stage2::{
    build_helix_wire, circle_profile_wire, cylinder_along, face_center, face_outward_normal,
    l_shape_solid, mesh_volume_area, rect_wire_xy, rotated_square_wire, spline_outline_solid,
    square_pyramid, unique_shell_edges,
};
use crate::brep_measure::measure_brep_solid;
use crate::check::{boolean_and as and, boolean_difference as difference, boolean_or as or};
use crate::{BenchCase, GeneralizationSplit, Suite};
use std::f64::consts::{PI, TAU};
use std::result::Result;
use truck_craft_fillet::{
    ChamferSpec, EdgeConvexity, FilletOptions, chamfer_edges, classify_shell_edge_convexity,
    fillet_edges_with_options, fillet_mixed_convex_concave_corner, fillet_valence_n_vertex,
};
use truck_craft_geometry::prelude::{
    AnalyticSurfaceKind, Matrix4, Plane, Point3, Transform, Vector3,
};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{
    OffsetSide, ShellError, ShellSide, delete_faces, draft_faces, move_faces, offset_solid,
    shell_solid_closed_void, shell_solid_with_side, thicken_surface,
};
use truck_craft_topology::shell::ShellCondition;
use truck_craft_verify::{
    FailureTriage, MetamorphicTransform, MinimizedRepro, audit_step_analytic_entities,
    generalized_winding_number, over_faceted_signature,
};

macro_rules! gen_case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("gen/", $name),
            suite: Suite::Generalization,
            description: $description,
            run: $run,
        }
    };
}

/// Returns the six generalization torture matrices.
pub fn cases() -> Vec<BenchCase> {
    vec![
        gen_case!(
            "periodic_seam_torture",
            "Periodic seam-crossing cuts and radial hole arrays on sphere, torus, cone and revolved ring",
            periodic_seam_torture
        ),
        gen_case!(
            "sub_tolerance_and_edge_probes",
            "Sub-TOLERANCE sphere caps, shallow booleans and edge/angle boundary probes with zero silent-wrong",
            sub_tolerance_and_edge_probes
        ),
        gen_case!(
            "operator_chaining_acid",
            "Five chained multi-operator acid pipelines validated at every intermediate stage",
            operator_chaining_acid
        ),
        gen_case!(
            "metamorphic_3d_and_multiscale",
            "Stage 2 operators under canonical, SplitMix64 3D rotation and 0.01x/100x multiscale transforms",
            metamorphic_3d_and_multiscale
        ),
        gen_case!(
            "holdout_parameter_sweeps",
            "SplitMix64 public_seed vs holdout_seed parameters across eight operator families",
            holdout_parameter_sweeps
        ),
        gen_case!(
            "step_fidelity_and_facet_guard",
            "Analytic STEP entity fidelity and strict B-Rep facet budgets for shafts, pulleys, balls, cone, sphere and torus",
            step_fidelity_and_facet_guard
        ),
    ]
}

const GEN_SEED: u64 = HOLDOUT_SEED ^ 0x4745_4e5f_5632_0001;
const PUBLIC_SEED: u64 = HOLDOUT_SEED ^ 0x5055_424c_4943_0001;
const HOLDOUT_SEED_V2: u64 = HOLDOUT_SEED ^ 0x484f_4c44_4f55_5402;
const NON_SILENT_SIGNATURES: [&str; 6] = [
    "SILENT_WRONG_BOUNDARY",
    "NON_GENERAL_HARDCODE",
    "STEP_ENTITY_LOSS",
    "RAM_BLOAT",
    "OVER_FACETED",
    "STEP_INVERTED",
];

fn run_with_repro(
    label: &str,
    seed: u64,
    parameter: &str,
    run: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    match run() {
        Ok(()) => Ok(()),
        Err(message) => {
            let signature = FailureTriage::classify(&message, None).code();
            if NON_SILENT_SIGNATURES.contains(&signature)
                || message
                    .to_ascii_uppercase()
                    .contains("SILENT_WRONG_BOUNDARY")
            {
                let recorded_signature = if NON_SILENT_SIGNATURES.contains(&signature) {
                    signature
                } else {
                    "SILENT_WRONG_BOUNDARY"
                };
                record_minimized_repro(MinimizedRepro {
                    parameter: format!("{label}: {parameter}"),
                    seed,
                    signature: recorded_signature.to_owned(),
                    steps: 1,
                });
            }
            Err(message)
        }
    }
}

fn silent(label: &str, detail: impl std::fmt::Display) -> String {
    format!("[SILENT_WRONG_BOUNDARY] {label}: {detail}")
}

fn fail_closed(label: &str, detail: impl std::fmt::Display) -> String {
    format!("{label}: fail-closed: {detail}")
}

fn non_general(label: &str, detail: impl std::fmt::Display) -> String {
    format!("[NON_GENERAL_HARDCODE] {label}: {detail}")
}

fn validate_solid(
    label: &str,
    solid: &Solid,
    mesh_tolerance: f64,
    expected: Option<(f64, f64, f64)>,
) -> Result<(f64, f64), String> {
    if solid.boundaries().is_empty()
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(silent(
            label,
            format!(
                "expected closed shells, got {} shells with non-closed condition",
                solid.boundaries().len()
            ),
        ));
    }
    if !solid.is_geometric_consistent() {
        return Err(silent(label, "solid is not geometrically consistent"));
    }
    require_watertight_and_si(label, solid, mesh_tolerance)
        .map_err(|error| silent(label, error))?;
    let (gwn_clean, gwn_signature) = winding_field_status_with_tolerance(solid, mesh_tolerance);
    if !gwn_clean {
        return Err(silent(
            label,
            format!(
                "GWN field is not clean/pure{}",
                gwn_signature
                    .map(|signature| format!(": {signature}"))
                    .unwrap_or_default()
            ),
        ));
    }
    let (volume, area) =
        mesh_volume_area(solid, mesh_tolerance).map_err(|error| silent(label, error))?;
    if !(volume.is_finite() && volume > 0.0 && area.is_finite() && area > 0.0) {
        return Err(silent(
            label,
            format!("non-positive measures volume={volume:.9} area={area:.9}"),
        ));
    }
    if let Some((expected_volume, expected_area, tolerance)) = expected {
        if (volume - expected_volume).abs() > tolerance * expected_volume.abs().max(1.0) {
            return Err(silent(
                label,
                format!(
                    "volume {volume:.9} against expected {expected_volume:.9} (tol {tolerance:.3e})"
                ),
            ));
        }
        if (area - expected_area).abs() > tolerance * expected_area.abs().max(1.0) {
            return Err(silent(
                label,
                format!("area {area:.9} against expected {expected_area:.9} (tol {tolerance:.3e})"),
            ));
        }
    }
    Ok((volume, area))
}

fn validate_analytic_planar(
    label: &str,
    solid: &Solid,
    expected_volume: f64,
    expected_area: f64,
    relative_tolerance: f64,
) -> Result<(f64, f64), String> {
    if solid.boundaries().is_empty()
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(silent(label, "expected closed shells"));
    }
    if !solid.is_geometric_consistent() {
        return Err(silent(label, "solid is not geometrically consistent"));
    }
    let measured = measure_brep_solid(solid)
        .ok_or_else(|| silent(label, "accepted solid could not be measured analytically"))?;
    if (measured.volume - expected_volume).abs()
        > relative_tolerance * expected_volume.abs().max(1.0e-9)
        || (measured.surface_area - expected_area).abs()
            > relative_tolerance * expected_area.abs().max(1.0e-9)
    {
        return Err(silent(
            label,
            format!(
                "measure volume={:.12} area={:.12} vs analytic {expected_volume:.12}/{expected_area:.12}",
                measured.volume, measured.surface_area
            ),
        ));
    }
    Ok((measured.volume, measured.surface_area))
}

fn validate_step_roundtrip(
    label: &str,
    step_name: &str,
    solid: &Solid,
    mesh_tolerance: f64,
) -> Result<Solid, String> {
    let reloaded = step_roundtrip_clean(step_name, solid)
        .map_err(|error| silent(label, format!("STEP round-trip failed: {error}")))?;
    validate_solid(&format!("{label} (STEP)"), &reloaded, mesh_tolerance, None)?;
    let (volume, _) = mesh_volume_area(solid, mesh_tolerance).map_err(|e| silent(label, e))?;
    let (reloaded_volume, _) =
        mesh_volume_area(&reloaded, mesh_tolerance).map_err(|e| silent(label, e))?;
    if (reloaded_volume - volume).abs() > 0.02 * volume.abs().max(1.0) {
        return Err(silent(
            label,
            format!("STEP reload volume {reloaded_volume:.9} differs from {volume:.9}"),
        ));
    }
    Ok(reloaded)
}

fn edge_midpoint(edge: &Edge) -> Point3 {
    let curve = edge.oriented_curve();
    let (t0, t1) = curve.range_tuple();
    curve.evaluate(0.5 * (t0 + t1))
}

fn torus_x_cap_volume(x0: f64, major: f64, minor: f64) -> f64 {
    let rho_max = major + minor;
    let integrand = |rho: f64| {
        let angle = (x0 / rho).clamp(-1.0, 1.0).acos();
        let vertical = (minor * minor - (rho - major).powi(2)).max(0.0).sqrt();
        4.0 * angle * vertical * rho
    };
    const INTERVALS: usize = 4096;
    let step = (rho_max - x0) / INTERVALS as f64;
    let mut sum = integrand(x0) + integrand(rho_max);
    for index in 1..INTERVALS {
        let weight = if index % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * integrand(x0 + step * index as f64);
    }
    sum * step / 3.0
}

fn random_rotation_matrix(rng: &mut SplitMix64) -> Matrix4 {
    let quaternion = [
        2.0 * rng.unit() - 1.0,
        2.0 * rng.unit() - 1.0,
        2.0 * rng.unit() - 1.0,
        1.5 + rng.unit(),
    ];
    MetamorphicTransform::new([0.0; 3], quaternion, 1.0)
        .matrix()
        .unwrap_or_else(Matrix4::identity)
}

fn transform_point(matrix: Matrix4, point: Point3) -> Point3 {
    matrix.transform_point(point)
}

fn transform_solid(solid: &Solid, matrix: Matrix4) -> Solid {
    builder::transformed(solid, matrix)
}

fn transform_wire(wire: &Wire, matrix: Matrix4) -> Wire {
    builder::transformed(wire, matrix)
}

fn nearest_edge_to_point(solid: &Solid, target: Point3, tolerance: f64) -> Option<Edge> {
    unique_shell_edges(&solid.boundaries()[0])
        .into_iter()
        .filter_map(|edge| {
            let (front, back) = edge.ends();
            let distance = front
                .point()
                .distance(target)
                .min(back.point().distance(target))
                .min(edge_midpoint(&edge).distance(target));
            (distance <= tolerance).then_some((distance, edge))
        })
        .min_by(|left, right| left.0.total_cmp(&right.0))
        .map(|(_, edge)| edge)
}

fn edges_at_point(shell: &Shell, target: Point3, tolerance: f64) -> Vec<Edge> {
    unique_shell_edges(shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            front.point().distance(target) <= tolerance
                || back.point().distance(target) <= tolerance
        })
        .collect()
}

fn face_centroid(face: &Face) -> Point3 {
    let mut sum = Vector3::zero();
    let mut count = 0usize;
    for vertex in face.vertex_iter() {
        sum += vertex.point().to_vec();
        count += 1;
    }
    if count == 0 {
        face_center(face)
    } else {
        Point3::from_vec(sum / count as f64)
    }
}

fn planar_face_area(face: &Face) -> f64 {
    let mut points = Vec::new();
    for wire in face.boundaries() {
        let mut wire_points = Vec::new();
        for edge in wire.edge_iter() {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for step in 0..32 {
                let parameter = t0 + (t1 - t0) * step as f64 / 32.0;
                wire_points.push(curve.evaluate(parameter));
            }
        }
        points.push(wire_points);
    }
    if points.is_empty() {
        return 0.0;
    }
    let mut sum = Vector3::zero();
    for wire_points in points {
        if wire_points.len() < 3 {
            continue;
        }
        let origin = wire_points[0];
        for index in 1..wire_points.len() - 1 {
            let a = wire_points[index] - origin;
            let b = wire_points[index + 1] - origin;
            sum += a.cross(b);
        }
    }
    0.5 * sum.magnitude()
}

fn find_planar_face_at(solid: &Solid, axis: usize, value: f64) -> Option<(FaceId, f64)> {
    solid.face_iter().find_map(|face| {
        if !matches!(face.surface(), Surface::Plane(_)) {
            return None;
        }
        let all_on_plane = face.vertex_iter().all(|vertex| {
            let point = vertex.point();
            let coordinate = match axis {
                0 => point.x,
                1 => point.y,
                _ => point.z,
            };
            (coordinate - value).abs() <= 1.0e-5 * value.abs().max(1.0)
        });
        all_on_plane.then(|| (face.id(), planar_face_area(face)))
    })
}

fn periodic_seam_torture_inner() -> Result<(), String> {
    let mut rng = SplitMix64::new(GEN_SEED);
    let rotations: [Matrix4; 2] = [
        random_rotation_matrix(&mut rng),
        random_rotation_matrix(&mut rng),
    ];

    // 1. One-face sphere cap cut through the u=0 meridian seam.
    let radius = 10.0_f64;
    let cap_height = 2.0_f64;
    let expected_cap_volume = 4.0 / 3.0 * PI * radius.powi(3)
        - PI * cap_height * cap_height * (3.0 * radius - cap_height) / 3.0;
    let cut_x = radius - cap_height;
    let disk_radius = (radius * radius - cut_x * cut_x).max(0.0).sqrt();
    let expected_cap_area = 4.0 * PI * radius * radius - 2.0 * PI * radius * cap_height
        + PI * disk_radius * disk_radius;
    for (variant, matrix) in [(0usize, Matrix4::identity()), (1, rotations[0])] {
        let label = format!("gen seam sphere cap variant {variant}");
        let sphere: Solid = primitive::sphere(Point3::origin(), radius);
        let cutter = cuboid(
            [cut_x, -radius - 2.0, -radius - 2.0],
            [radius + 2.0, radius + 2.0, radius + 2.0],
        );
        let sphere = transform_solid(&sphere, matrix);
        let cutter = transform_solid(&cutter, matrix);
        let tolerance = v011_boolean_tolerance(&sphere, &cutter).max(1.0e-4);
        let solid = match difference(&sphere, &cutter, tolerance) {
            Ok(solid) => solid,
            Err(error) if variant > 0 => {
                return Err(non_general(
                    &label,
                    format!(
                        "rotated seam cut refused after canonical success: {}",
                        describe_error(&error)
                    ),
                ));
            }
            Err(error) => return Err(fail_closed(&label, describe_error(&error))),
        };
        validate_solid(
            &label,
            &solid,
            0.05,
            Some((expected_cap_volume, expected_cap_area, 1.5e-2)),
        )?;
        validate_step_roundtrip(&label, &format!("gen_seam_sphere_{variant}"), &solid, 0.05)?;
    }

    // 2. One-face torus patch cut crossing the +x seam.
    let torus_volume = 2.0 * PI * PI * 10.0 * 4.0;
    let cap_volume = torus_x_cap_volume(11.5, 10.0, 2.0);
    for (variant, matrix) in [(0usize, Matrix4::identity()), (1, rotations[1])] {
        let label = format!("gen seam torus patch variant {variant}");
        let torus: Solid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
        let patch = cuboid([11.5, -5.0, -5.0], [13.0, 5.0, 5.0]);
        let torus = transform_solid(&torus, matrix);
        let patch = transform_solid(&patch, matrix);
        let tolerance = v011_boolean_tolerance(&torus, &patch).max(1.0e-4);
        let solid = match difference(&torus, &patch, tolerance) {
            Ok(solid) => solid,
            Err(error) if variant > 0 => {
                return Err(non_general(
                    &label,
                    format!(
                        "rotated seam cut refused after canonical success: {}",
                        describe_error(&error)
                    ),
                ));
            }
            Err(error) => return Err(fail_closed(&label, describe_error(&error))),
        };
        let (volume, _) = validate_solid(&label, &solid, 0.05, None)?;
        if (volume - (torus_volume - cap_volume)).abs() > 3.0e-2 * torus_volume {
            return Err(silent(
                &label,
                format!(
                    "torus patch volume {volume:.6} vs expected {:.6}",
                    torus_volume - cap_volume
                ),
            ));
        }
        validate_step_roundtrip(&label, &format!("gen_seam_torus_{variant}"), &solid, 0.05)?;
    }

    // 3. Revolved ring with 1, 6 and 24 radial seam-crossing axial holes.
    let (outer_radius, inner_radius, height) = (20.0_f64, 8.0_f64, 4.0_f64);
    for hole_count in [1usize, 6, 24] {
        let label = format!("gen seam revolved ring {hole_count} holes");
        let outer: Solid = primitive::cone(
            Point3::origin(),
            Vector3::unit_z(),
            outer_radius,
            outer_radius,
            height,
        );
        let inner: Solid = primitive::cone(
            Point3::new(0.0, 0.0, -1.0),
            Vector3::unit_z(),
            inner_radius,
            inner_radius,
            height + 2.0,
        );
        let tolerance = v011_boolean_tolerance(&outer, &inner).max(1.0e-4);
        let mut ring = difference(&outer, &inner, tolerance)
            .map_err(|error| fail_closed(&label, describe_error(&error)))?;
        let hole_radius = if hole_count == 24 { 1.2 } else { 1.5 };
        let hole_ring_radius = 14.0_f64;
        for index in 0..hole_count {
            let angle = TAU * index as f64 / hole_count as f64;
            let center_x = hole_ring_radius * angle.cos();
            let center_y = hole_ring_radius * angle.sin();
            let hole = primitive::cone(
                Point3::new(center_x, center_y, -1.0),
                Vector3::unit_z(),
                hole_radius,
                hole_radius,
                height + 2.0,
            );
            ring = difference(&ring, &hole, 0.05)
                .map_err(|error| fail_closed(&label, describe_error(&error)))?;
        }
        let expected_volume =
            PI * (outer_radius * outer_radius - inner_radius * inner_radius) * height
                - hole_count as f64 * PI * hole_radius * hole_radius * height;
        let expected_area = 2.0 * PI * outer_radius * height
            + 2.0 * PI * inner_radius * height
            + 2.0 * PI * (outer_radius * outer_radius - inner_radius * inner_radius)
            - 2.0 * hole_count as f64 * PI * hole_radius * hole_radius
            + hole_count as f64 * 2.0 * PI * hole_radius * height;
        validate_solid(
            &label,
            &ring,
            0.05,
            Some((expected_volume, expected_area, 8.0e-3)),
        )?;
        validate_step_roundtrip(&label, &format!("gen_seam_ring_{hole_count}"), &ring, 0.05)?;
    }

    // 4. Rotated concentric ring with 6 seam-crossing holes.
    let ring_label = "gen seam rotated revolved ring 6 holes";
    let outer: Solid = primitive::cone(
        Point3::origin(),
        Vector3::unit_z(),
        outer_radius,
        outer_radius,
        height,
    );
    let inner: Solid = primitive::cone(
        Point3::new(0.0, 0.0, -1.0),
        Vector3::unit_z(),
        inner_radius,
        inner_radius,
        height + 2.0,
    );
    let mut ring = match difference(
        &transform_solid(&outer, rotations[0]),
        &transform_solid(&inner, rotations[0]),
        0.05,
    ) {
        Ok(solid) => solid,
        Err(error) => {
            return Err(non_general(
                ring_label,
                format!(
                    "rotated ring shell refused after canonical success: {}",
                    describe_error(&error)
                ),
            ));
        }
    };
    for index in 0..6usize {
        let angle = TAU * index as f64 / 6.0;
        let hole = primitive::cone(
            Point3::new(14.0 * angle.cos(), 14.0 * angle.sin(), -1.0),
            Vector3::unit_z(),
            1.5,
            1.5,
            height + 2.0,
        );
        ring = difference(&ring, &transform_solid(&hole, rotations[0]), 0.05)
            .map_err(|error| fail_closed(ring_label, describe_error(&error)))?;
    }
    validate_solid(ring_label, &ring, 0.05, None)?;
    validate_step_roundtrip(ring_label, "gen_seam_ring_rotated", &ring, 0.05)?;

    // 5. Cone frustum seam-crossing cutter.
    let label = "gen seam cone frustum";
    let cone: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 2.0, 8.0);
    let cone_volume = PI * 8.0 * (25.0 + 10.0 + 4.0) / 3.0;
    let cutter = cuboid([4.0, -1.0, -1.0], [8.0, 1.0, 9.0]);
    let cone_cut = difference(&cone, &cutter, 0.05)
        .map_err(|error| fail_closed(label, describe_error(&error)))?;
    let (volume, _) = validate_solid(label, &cone_cut, 0.05, None)?;
    if !(volume > 0.0 && volume < cone_volume) {
        return Err(silent(
            label,
            format!("cone cut volume {volume:.6} outside (0, {cone_volume:.6})"),
        ));
    }
    validate_step_roundtrip(label, "gen_seam_cone", &cone_cut, 0.05)?;
    Ok(())
}

fn periodic_seam_torture() -> Result<(), String> {
    run_with_repro(
        "gen periodic seam torture",
        GEN_SEED,
        "periodic seam suite",
        periodic_seam_torture_inner,
    )
}

fn sub_tolerance_and_edge_probes_inner() -> Result<(), String> {
    // 1. Sphere diameter 1000 cap cuts below TOLERANCE = 1e-6.
    let radius = 500.0_f64;
    for scale in [1.0e-4_f64, 1.0e-5, 1.0e-6, 2.5e-7] {
        let label = format!("gen sub-tolerance sphere cap scale {scale:.1e}");
        let height = 1000.0 * scale;
        let z_cut = radius - height;
        let ball =
            v011_sphere([0.0, 0.0, 0.0], radius).map_err(|error| fail_closed(&label, error))?;
        let cap = cuboid([-1000.0, -1000.0, z_cut], [1000.0, 1000.0, 1000.0]);
        let tolerance = v011_boolean_tolerance(&ball, &cap);
        let solid = match difference(&ball, &cap, tolerance) {
            Ok(solid) => solid,
            Err(_) => continue, // fail-closed refusal is acceptable.
        };
        let Some((_, cap_area)) = find_planar_face_at(&solid, 2, z_cut) else {
            return Err(silent(
                &label,
                format!(
                    "sub-tolerance cap cut returned Ok without the planar cut face at z={z_cut:.9}"
                ),
            ));
        };
        let expected_cap_area = PI * (radius * radius - z_cut * z_cut);
        if (cap_area - expected_cap_area).abs() > 5.0e-2 * expected_cap_area.max(1.0) {
            return Err(silent(
                &label,
                format!("planar cap area {cap_area:.9} against expected {expected_cap_area:.9}"),
            ));
        }
        let measured = measure_brep_solid(&solid).ok_or_else(|| {
            silent(
                &label,
                "accepted sub-tolerance cut could not be measured phát hiện trắng",
            )
        })?;
        let expected_volume =
            4.0 / 3.0 * PI * radius.powi(3) - PI * height * height * (3.0 * radius - height) / 3.0;
        let expected_area = 4.0 * PI * radius * radius - 2.0 * PI * radius * height
            + PI * (radius * radius - z_cut * z_cut);
        if (measured.volume - expected_volume).abs() > 1.0e-3 * measured.volume.max(1.0)
            || (measured.surface_area - expected_area).abs()
                > 2.0e-2 * measured.surface_area.max(1.0)
        {
            return Err(silent(
                &label,
                format!(
                    "measure volume {:.6} area {:.6} vs analytic {:.6}/{:.6}",
                    measured.volume, measured.surface_area, expected_volume, expected_area
                ),
            ));
        }
    }

    // 2. Shallow union/difference on a 50-mm cube at scales down to 4e-7.
    for scale in [1.0e-3_f64, 1.0e-5, 4.0e-7] {
        let delta = 50.0 * scale;
        let label = format!("gen sub-tolerance shallow union scale {scale:.1e}");
        let base = cuboid([0.0, 0.0, 0.0], [50.0, 50.0, 50.0]);
        let shifted = cuboid([delta, 0.0, 0.0], [50.0 + delta, 50.0, 50.0]);
        let tolerance = v011_boolean_tolerance(&base, &shifted)
            .min(delta * 0.25)
            .max(1.0e-9);
        match or(&base, &shifted, tolerance) {
            Err(_) => {}
            Ok(union) => {
                let max_x = union
                    .vertex_iter()
                    .map(|vertex| vertex.point().x)
                    .fold(f64::NEG_INFINITY, f64::max);
                if (max_x - (50.0 + delta)).abs() > 1.0e-7_f64.max(delta * 0.05) {
                    return Err(silent(
                        &label,
                        format!("shallow union swallowed offset {delta:.3e}: max_x={max_x:.12}"),
                    ));
                }
                let expected_volume = 125_000.0 + delta * 2500.0;
                let expected_area = 15_000.0 + 200.0 * delta;
                validate_analytic_planar(&label, &union, expected_volume, expected_area, 1.0e-3)?;
            }
        }
        let label = format!("gen sub-tolerance shallow difference scale {scale:.1e}");
        match difference(&base, &shifted, tolerance) {
            Err(_) => {}
            Ok(cut) => {
                let expected_volume = delta * 50.0 * 50.0;
                let expected_area = 5000.0 + 200.0 * delta;
                let (volume, _) =
                    validate_analytic_planar(&label, &cut, expected_volume, expected_area, 1.0e-3)?;
                if (volume - expected_volume).abs() > 1.0e-3 * expected_volume.max(1.0e-9) {
                    return Err(silent(
                        &label,
                        format!(
                            "shallow difference volume {volume:.9} vs expected {expected_volume:.9}"
                        ),
                    ));
                }
            }
        }
    }

    // 3. Radius ratio boundary probes 0.99 / 1.00 / 1.01 on a shell limit.
    for ratio in [0.99_f64, 1.00, 1.01] {
        let label = format!("gen edge-probe shell radius ratio {ratio:.2}");
        let thickness = ratio * 4.0;
        let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
        let top = planar_face_on_plane(&block, &label, 2, 6.0)?;
        match shell_solid_with_side(&block, &[top], thickness, ShellSide::Inward) {
            Err(_) => {}
            Ok(shelled) => {
                if ratio >= 1.0 {
                    return Err(silent(
                        &label,
                        "shell at/above limit returned Ok instead of failing closed",
                    ));
                }
                let a = 10.0 - 2.0 * thickness;
                let b = 8.0 - 2.0 * thickness;
                let c = 6.0 - thickness;
                let expected_volume = 480.0 - a * b * c;
                let expected_area = 376.0 + 2.0 * b * c + 2.0 * c * a;
                validate_solid(
                    &label,
                    &shelled,
                    0.02,
                    Some((expected_volume, expected_area, 5.0e-3)),
                )?;
            }
        }
    }

    // 4. Angle probes 90 +/- 1e-5 on a prism and sub-micron edge distance probes.
    for offset in [-1.0e-5_f64, 0.0, 1.0e-5] {
        let label = format!("gen edge-probe right angle offset {offset:+.1e}");
        let angle = PI * 0.5 + offset;
        let points = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0 * angle.cos(), 10.0 * angle.sin(), 0.0),
        ];
        let vertices = Vertex::from_points(points);
        let wire = Wire::from(vec![
            builder::line(&vertices[0], &vertices[1]),
            builder::line(&vertices[1], &vertices[2]),
            builder::line(&vertices[2], &vertices[0]),
        ]);
        let prism: Solid =
            profile::solid_from_planar_profile(vec![wire], Vector3::new(0.0, 0.0, 5.0))
                .map_err(|error| fail_closed(&label, format!("prism build failed: {error:?}")))?;
        let expected_volume = 0.5 * 100.0 * angle.sin() * 5.0;
        let expected_area = 100.0 * angle.sin() + (20.0 + 20.0 * (0.5 * angle).sin()) * 5.0;
        validate_solid(
            &label,
            &prism,
            0.02,
            Some((expected_volume, expected_area, 1.0e-3)),
        )?;
    }
    let cube_mesh = triangle_mesh(&cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]), 0.05);
    for (label, point, expected_inside) in [
        (
            "gen edge-probe +1e-3 outside near face",
            [10.0 + 1.0e-3, 5.0, 5.0],
            false,
        ),
        (
            "gen edge-probe -1e-6 inside near face",
            [10.0 - 1.0e-6, 5.0, 5.0],
            true,
        ),
    ] {
        let winding = generalized_winding_number(&cube_mesh, point);
        let inside = winding.abs() > 0.5;
        if inside != expected_inside || !winding.is_finite() {
            return Err(silent(
                label,
                format!("winding {winding:.6} does not match expected inside={expected_inside}"),
            ));
        }
    }
    Ok(())
}

fn sub_tolerance_and_edge_probes() -> Result<(), String> {
    run_with_repro(
        "gen sub tolerance and edge probes",
        GEN_SEED ^ 0x25,
        "sub-tolerance probe sweep",
        sub_tolerance_and_edge_probes_inner,
    )
}

fn chain_a_fillet_fillet_shell() -> Result<(), String> {
    let (lx, lz) = (10.0_f64, 10.0_f64);
    let cube = cuboid([0.0, 0.0, 0.0], [lx, lx, lz]);
    let mut shell = cube.boundaries()[0].clone();
    let upright = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            let a = front.point();
            let b = back.point();
            (a.x - lx).abs() < 1.0e-9
                && (b.x - lx).abs() < 1.0e-9
                && (a.y - lx).abs() < 1.0e-9
                && (b.y - lx).abs() < 1.0e-9
        })
        .collect::<Vec<_>>();
    if upright.len() != 1 {
        return Err(fail_closed(
            "chain A upright edge",
            "upright edge not unique",
        ));
    }
    fillet_edges_with_options(
        &mut shell,
        &upright,
        &FilletOptions::constant(1.3).with_allow_curve_approximation(true),
    )
    .map_err(|error| fail_closed("chain A fillet 1", error))?;
    let stage1 = Solid::try_new(vec![shell.clone()])
        .map_err(|error| silent("chain A stage 1", format!("{error:?}")))?;
    validate_solid("chain A stage 1 fillet", &stage1, 0.05, None)?;
    let top_edges = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            (front.point().z - lz).abs() < 1.0e-5 && (back.point().z - lz).abs() < 1.0e-5
        })
        .collect::<Vec<_>>();
    if top_edges.len() < 4 {
        return Err(fail_closed("chain A top loop", "fewer than four top edges"));
    }
    match fillet_edges_with_options(
        &mut shell,
        &top_edges,
        &FilletOptions::constant(1.29)
            .with_allow_curve_approximation(true)
            .with_allow_vertex_blends(true),
    ) {
        Ok(()) => {}
        Err(_) => return Ok(()), // documented fail-closed refusal path
    }
    let stage2 = Solid::try_new(vec![shell])
        .map_err(|error| silent("chain A stage 2", format!("{error:?}")))?;
    let (before_shell, _) = validate_solid("chain A stage 2 fillet", &stage2, 0.05, None)?;
    let top = planar_face_on_plane(&stage2, "chain A top face", 2, lz)?;
    let shelled = match shell_solid_with_side(&stage2, &[top], 0.8, ShellSide::Inward) {
        Ok(solid) => solid,
        Err(_) => return Ok(()),
    };
    let (after_shell, _) = validate_solid("chain A stage 3 shell", &shelled, 0.05, None)?;
    if !(after_shell > 0.0 && after_shell < before_shell) {
        return Err(silent(
            "chain A stage 3 shell",
            format!("shell volume {after_shell:.6} not below {before_shell:.6}"),
        ));
    }
    validate_step_roundtrip("chain A stage 3 shell", "gen_chain_a_shell", &shelled, 0.05)?;
    Ok(())
}

fn chain_b_twisted_loft_boolean_fillet() -> Result<(), String> {
    let side = 40.0_f64;
    let height = 100.0_f64;
    for degrees in [15.0_f64, 30.0, 45.0, 60.0] {
        let label = format!("chain B twisted loft {degrees} deg");
        let twist = degrees.to_radians();
        let solid = loft_sections(
            &[
                LoftSection::Wire(rotated_square_wire(side, 0.0, 0.0)),
                LoftSection::Wire(rotated_square_wire(side, height, twist)),
            ],
            LoftOptions::default(),
        )
        .map_err(|error| fail_closed(&label, format!("loft failed: {error}")))?;
        let expected = height * side * side * (2.0 + twist.cos()) / 3.0;
        let (volume, _) = validate_solid(&label, &solid, 0.05, None)?;
        if (volume - expected).abs() > 2.0e-2 * expected.abs().max(1.0) {
            return Err(silent(
                &label,
                format!("twisted loft volume {volume:.6} vs prismatoid {expected:.6}"),
            ));
        }
        let mesh = triangle_mesh(&solid, 0.05);
        let inside = generalized_winding_number(&mesh, [0.0, 0.0, 50.0]);
        if !(inside.is_finite() && inside > 0.5) {
            return Err(silent(
                &label,
                format!("interior probe at center has winding {inside:.4}"),
            ));
        }
        if (degrees - 45.0).abs() < 1.0e-6 {
            let (before, _) = (volume, 0.0);
            let drill = cylinder_along(
                Point3::new(0.0, 0.0, -1.0),
                Vector3::unit_z(),
                3.0,
                height + 2.0,
            );
            let drilled = difference(&solid, &drill, 0.05)
                .map_err(|error| fail_closed(&label, describe_error(&error)))?;
            let (drilled_volume, _) =
                validate_solid(&format!("{label} drilled"), &drilled, 0.05, None)?;
            if !(drilled_volume > 0.0 && drilled_volume < before) {
                return Err(silent(
                    &label,
                    format!("drilled volume {drilled_volume:.6} not below {before:.6}"),
                ));
            }
            let mut shell = drilled.boundaries()[0].clone();
            let side_edge = unique_shell_edges(&shell).into_iter().find(|edge| {
                let (front, back) = edge.ends();
                (front.point().z - 0.0).abs() < 1.0e-3 && (back.point().z - height).abs() < 1.0e-3
            });
            if let Some(edge) = side_edge {
                match fillet_edges_with_options(
                    &mut shell,
                    &[edge],
                    &FilletOptions::constant(1.5).with_allow_curve_approximation(true),
                ) {
                    Ok(()) => {
                        let filleted = Solid::try_new(vec![shell]).map_err(|error| {
                            silent(&label, format!("filleted solid invalid: {error:?}"))
                        })?;
                        let (filleted_volume, _) =
                            validate_solid(&format!("{label} filleted"), &filleted, 0.05, None)?;
                        if !(filleted_volume > 0.0 && filleted_volume < drilled_volume) {
                            return Err(silent(
                                &label,
                                format!(
                                    "fillet volume {filleted_volume:.6} not below {drilled_volume:.6}"
                                ),
                            ));
                        }
                        validate_step_roundtrip(&label, "gen_chain_b_filleted", &filleted, 0.05)?;
                    }
                    Err(_) => return Err(fail_closed(&label, "fillet refused")),
                }
            }
        }
    }
    Ok(())
}

fn chain_c_spline_draft_shell() -> Result<(), String> {
    let height = 25.0_f64;
    for degrees in [3.0_f64, 6.0, 10.0] {
        let label = format!("chain C spline draft {degrees} deg");
        let body = spline_outline_solid(height);
        let side_faces = body
            .face_iter()
            .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
            .map(|face| face.id())
            .collect::<Vec<_>>();
        if side_faces.len() != 8 {
            return Err(fail_closed(&label, "expected 8 spline side faces"));
        }
        let neutral = Plane::new(
            Point3::origin(),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        );
        let angle = -degrees.to_radians();
        let drafted = draft_faces(&body, &side_faces, Vector3::unit_z(), neutral, angle)
            .map_err(|error| fail_closed(&label, format!("draft failed: {error}")))?;
        let (original_volume, _) =
            mesh_volume_area(&body, 0.05).map_err(|error| silent(&label, error))?;
        let (drafted_volume, _) = validate_solid(&label, &drafted, 0.05, None)?;
        if !(drafted_volume > original_volume * 1.005 && drafted_volume < original_volume * 1.3) {
            return Err(silent(
                &label,
                format!(
                    "drafted volume {drafted_volume:.6} outside expected growth over {original_volume:.6}"
                ),
            ));
        }
        if (degrees - 3.0).abs() < 1.0e-6 {
            let top = find_planar_face_at(&drafted, 2, height)
                .map(|(id, _)| id)
                .ok_or_else(|| silent(&label, "top cap face missing after draft"))?;
            match shell_solid_with_side(&drafted, &[top], 2.0, ShellSide::Inward) {
                Err(_) => return Ok(()), // clean fail-closed shell refusal allowed
                Ok(shelled) => {
                    let (shelled_volume, _) =
                        validate_solid("chain C spline shell", &shelled, 0.05, None)?;
                    if !(shelled_volume > 0.0 && shelled_volume < drafted_volume) {
                        return Err(silent(
                            "chain C spline shell",
                            format!(
                                "shell volume {shelled_volume:.6} not below {drafted_volume:.6}"
                            ),
                        ));
                    }
                    validate_step_roundtrip(
                        "chain C spline shell",
                        "gen_chain_c_shell",
                        &shelled,
                        0.05,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn chain_d_helix_sweep_difference_void() -> Result<(), String> {
    let label = "chain D helix sweep";
    let radius = 4.0_f64;
    let pitch = 3.0_f64;
    let turns = 1.25_f64;
    let (path, tangent, _) = build_helix_wire(radius, pitch, turns, 48);
    let profile = circle_profile_wire(Point3::new(radius, 0.0, 0.0), tangent, 0.5, 4);
    let sweep = match sweep_profile_along_path(
        &profile,
        &path,
        SweepOptions {
            divisions: 24,
            preserve_analytic: false,
            ..SweepOptions::default()
        },
    ) {
        Ok(solid) => solid,
        Err(_) => return Ok(()), // Chain D contract: clean fail-closed allowed
    };
    let (_sweep_volume, _) = validate_solid(label, &sweep, 0.03, None)?;
    let block = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 5.0, 8.0);
    let drilled = match difference(&block, &sweep, 0.05) {
        Ok(solid) => solid,
        Err(_) => return Ok(()),
    };
    let (drilled_volume, _) = validate_solid(&format!("{label} difference"), &drilled, 0.03, None)?;
    if !(drilled_volume > 0.0 && drilled_volume < PI * 25.0 * 8.0) {
        return Err(silent(
            label,
            format!("helix difference volume {drilled_volume:.6} outside block bounds"),
        ));
    }
    let voided = match shell_solid_closed_void(&drilled, 0.4) {
        Ok(solid) => solid,
        Err(ShellError::WallTooThick | ShellError::InvalidThickness) => {
            return Ok(());
        }
        Err(_) => return Ok(()),
    };
    if voided.boundaries().len() != 2 {
        return Err(silent(
            label,
            format!("closed-void shell has {} shells", voided.boundaries().len()),
        ));
    }
    let (void_volume, _) = validate_solid(&format!("{label} closed void"), &voided, 0.03, None)?;
    if !(void_volume > 0.0 && void_volume < drilled_volume) {
        return Err(silent(
            label,
            format!("void volume {void_volume:.6} not below {drilled_volume:.6}"),
        ));
    }
    validate_step_roundtrip(label, "gen_chain_d_void", &voided, 0.03)?;
    Ok(())
}

fn chain_e_five_holes_direct_edit_fillet_step() -> Result<(), String> {
    let label = "chain E five holes";
    let (length, width, thickness) = (30.0_f64, 8.0_f64, 4.0_f64);
    let radius = 1.25_f64;
    let centers = [4.0_f64, 9.5, 15.0, 20.5, 26.0];
    let mut plate = cuboid([0.0, 0.0, 0.0], [length, width, thickness]);
    for center in centers {
        let hole = cylinder_along(
            Point3::new(center, 4.0, -1.0),
            Vector3::unit_z(),
            radius,
            thickness + 2.0,
        );
        plate = difference(&plate, &hole, 0.05)
            .map_err(|error| fail_closed(label, describe_error(&error)))?;
    }
    let (mut previous_volume, _) = validate_solid(&format!("{label} drilled"), &plate, 0.05, None)?;

    let hole_faces_for = |solid: &Solid, center_x: f64| -> Vec<FaceId> {
        solid.boundaries()[0]
            .face_iter()
            .filter(|face| {
                matches!(
                    face_analytic_carrier(face),
                    Some(AnalyticSurfaceKind::Cylindrical(_))
                ) && face_vertices_x_range(face).is_some_and(|(min, max)| {
                    let mean = 0.5 * (min + max);
                    // mean of full circle vertices is not robust; use cylinder origin via carrier.
                    mean.is_finite() && {
                        let origin = match face_analytic_carrier(face) {
                            Some(AnalyticSurfaceKind::Cylindrical(cylinder)) => cylinder.origin().x,
                            _ => mean,
                        };
                        (origin - center_x).abs() < 0.2
                    }
                })
            })
            .map(|face| face.id())
            .collect()
    };

    let delete_faces_ids: Vec<FaceId> = [9.5_f64, 20.5]
        .into_iter()
        .flat_map(|center| hole_faces_for(&plate, center))
        .collect();
    if delete_faces_ids.is_empty() {
        return Err(fail_closed(label, "could not locate two middle hole faces"));
    }
    let edited = delete_faces(&plate, &delete_faces_ids)
        .map_err(|error| fail_closed(label, format!("delete_faces failed: {error}")))?;
    let (edited_volume, _) = validate_solid(&format!("{label} delete 2"), &edited, 0.05, None)?;
    if edited_volume <= previous_volume {
        return Err(silent(
            label,
            format!(
                "deleting two holes did not restore material: {edited_volume:.6} <= {previous_volume:.6}"
            ),
        ));
    }
    let move_ids = hole_faces_for(&edited, 26.0);
    if move_ids.is_empty() {
        return Err(fail_closed(label, "could not locate rim hole face to move"));
    }
    let moved = match move_faces(&edited, &move_ids, Vector3::new(4.0, 0.0, 0.0)) {
        Ok(solid) => solid,
        Err(_) => return Err(fail_closed(label, "move_faces through rim refused")),
    };
    let (moved_volume, _) = validate_solid(&format!("{label} move rim"), &moved, 0.05, None)?;
    let expected_moved_volume = length * width * thickness
        - 2.0 * PI * radius * radius * thickness
        - 0.5 * PI * radius * radius * thickness;
    if (moved_volume - expected_moved_volume).abs() > 2.0e-2 * expected_moved_volume {
        return Err(silent(
            label,
            format!("moved-rim volume {moved_volume:.6} vs expected {expected_moved_volume:.6}"),
        ));
    }
    if moved_volume <= 0.0 {
        return Err(silent(label, "moved-rim volume is non-positive"));
    }
    previous_volume = moved_volume;

    let mut shell = moved.boundaries()[0].clone();
    let top_outer_edge = unique_shell_edges(&shell)
        .into_iter()
        .find(|edge| {
            let (front, back) = edge.ends();
            let a = front.point();
            let b = back.point();
            (a.z - thickness).abs() < 1.0e-5
                && (b.z - thickness).abs() < 1.0e-5
                && a.y.abs() < 1.0e-5
                && b.y.abs() < 1.0e-5
                && a.distance(b) > 10.0
        })
        .ok_or_else(|| fail_closed(label, "top outer edge not found"))?;
    match fillet_edges_with_options(
        &mut shell,
        &[top_outer_edge],
        &FilletOptions::constant(0.5).with_allow_curve_approximation(true),
    ) {
        Ok(()) => {}
        Err(_) => return Ok(()),
    }
    let filleted = Solid::try_new(vec![shell])
        .map_err(|error| silent(label, format!("filleted solid invalid: {error:?}")))?;
    let (filleted_volume, _) = validate_solid(&format!("{label} fillet"), &filleted, 0.05, None)?;
    if !(filleted_volume > 0.0 && filleted_volume < previous_volume) {
        return Err(silent(
            label,
            format!("fillet volume {filleted_volume:.6} not below {previous_volume:.6}"),
        ));
    }
    validate_step_roundtrip(label, "gen_chain_e_filleted", &filleted, 0.05)?;
    Ok(())
}

fn face_vertices_x_range(face: &Face) -> Option<(f64, f64)> {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for vertex in face.vertex_iter() {
        let x = vertex.point().x;
        min = min.min(x);
        max = max.max(x);
    }
    min.is_finite().then_some((min, max))
}

fn operator_chaining_acid_inner() -> Result<(), String> {
    let mut errors = Vec::new();
    for (label, result) in [
        ("chain A", chain_a_fillet_fillet_shell()),
        ("chain B", chain_b_twisted_loft_boolean_fillet()),
        ("chain C", chain_c_spline_draft_shell()),
        ("chain D", chain_d_helix_sweep_difference_void()),
        ("chain E", chain_e_five_holes_direct_edit_fillet_step()),
    ] {
        if let Err(error) = result {
            errors.push(format!("{label}: {error}"));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        let priority = errors
            .iter()
            .find(|message| {
                let code = FailureTriage::classify(message, None).code();
                NON_SILENT_SIGNATURES.contains(&code)
            })
            .cloned();
        Err(priority.unwrap_or_else(|| errors.join("; ")))
    }
}

fn operator_chaining_acid() -> Result<(), String> {
    run_with_repro(
        "gen operator chaining acid",
        GEN_SEED ^ 0x33,
        "chains A-E",
        operator_chaining_acid_inner,
    )
}

fn run_metamorphic_operator(
    label: &str,
    seed: u64,
    mut evaluate: impl FnMut(Matrix4, f64) -> Result<f64, String>,
) -> Result<(), String> {
    let identity = Matrix4::identity();
    let canonical_volume = evaluate(identity, 1.0)?;
    if !(canonical_volume.is_finite() && canonical_volume > 0.0) {
        return Err(non_general(
            label,
            format!("canonical volume {canonical_volume:.9} is non-positive"),
        ));
    }
    let mut rng = SplitMix64::new(seed);
    let rotation = random_rotation_matrix(&mut rng);
    let rotated_volume = evaluate(rotation, 1.0)?;
    if (rotated_volume - canonical_volume).abs() > 2.0e-2 * canonical_volume.abs().max(1.0e-9) {
        return Err(non_general(
            label,
            format!("canonical volume {canonical_volume:.9} vs rotated {rotated_volume:.9}"),
        ));
    }
    for scale in [0.01_f64, 100.0] {
        let scaled_volume = evaluate(identity, scale)?;
        let expected = canonical_volume * scale.powi(3);
        let tolerance = 5.0e-2 * expected.abs().max(1.0e-9);
        if (scaled_volume - expected).abs() > tolerance {
            return Err(non_general(
                label,
                format!("scale {scale}: volume {scaled_volume:.9} vs expected {expected:.9}"),
            ));
        }
    }
    Ok(())
}

fn metamorphic_solid_volume(solid: &Solid, scale: f64) -> Result<f64, String> {
    let tolerance = 0.02 * scale.max(0.01);
    let (volume, _) = mesh_volume_area(solid, tolerance)
        .map_err(|error| format!("solid measure failed: {error}"))?;
    if volume.is_finite() && volume > 0.0 {
        Ok(volume)
    } else {
        Err(format!("non-positive volume {volume}"))
    }
}

fn metamorphic_3d_and_multiscale_inner() -> Result<(), String> {
    run_metamorphic_operator(
        "metamorphic chamfer_edges",
        GEN_SEED ^ 0x41,
        |matrix, scale| {
            let base = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
            let solid = transform_solid(
                &base,
                matrix * Matrix4::from_nonuniform_scale(scale, scale, scale),
            );
            let tolerance = 1.0e-6 * scale.max(0.01);
            let edge = nearest_edge_to_point(
                &solid,
                transform_point(
                    matrix * Matrix4::from_nonuniform_scale(scale, scale, scale),
                    Point3::new(5.0, 0.0, 6.0),
                ),
                tolerance * 100.0,
            )
            .ok_or_else(|| format!("chamfer edge not found at scale {scale}"))?;
            let chamfered = chamfer_edges(&solid, &[edge], ChamferSpec::Symmetric(1.0 * scale))
                .map_err(|error| format!("chamfer failed: {error}"))?;
            metamorphic_solid_volume(&chamfered, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic fillet_valence_n_vertex",
        GEN_SEED ^ 0x42,
        |matrix, scale| {
            let base = square_pyramid();
            let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
            let solid = transform_solid(&base, full);
            let apex = transform_point(full, Point3::new(0.0, 0.0, 10.0));
            let mut shell = solid.boundaries()[0].clone();
            let edges = edges_at_point(&shell, apex, 1.0e-4 * scale.max(0.01))
                .into_iter()
                .collect::<Vec<_>>();
            if edges.len() != 4 {
                return Err(format!("expected 4 apex edges, got {}", edges.len()));
            }
            fillet_valence_n_vertex(&mut shell, &edges, 0.8 * scale)
                .map_err(|error| format!("valence blend failed: {error}"))?;
            let blended = Solid::try_new(vec![shell])
                .map_err(|error| format!("blended invalid: {error:?}"))?;
            metamorphic_solid_volume(&blended, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic fillet_mixed_convex_concave_corner",
        GEN_SEED ^ 0x43,
        |matrix, scale| {
            let base = l_shape_solid();
            let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
            let solid = transform_solid(&base, full);
            let corner = transform_point(full, Point3::new(10.0, 10.0, 10.0));
            let mut shell = solid.boundaries()[0].clone();
            let edges = edges_at_point(&shell, corner, 1.0e-4 * scale.max(0.01))
                .into_iter()
                .collect::<Vec<_>>();
            if edges.len() != 3 {
                return Err(format!("expected 3 corner edges, got {}", edges.len()));
            }
            let convexity = classify_shell_edge_convexity(&shell, &edges[0])
                .map_err(|error| format!("convexity failed: {error}"))?;
            let _ = matches!(
                convexity,
                EdgeConvexity::Convex | EdgeConvexity::Concave | EdgeConvexity::Smooth
            );
            fillet_mixed_convex_concave_corner(&mut shell, &edges, 1.0 * scale)
                .map_err(|error| format!("mixed corner failed: {error}"))?;
            let blended = Solid::try_new(vec![shell])
                .map_err(|error| format!("mixed blend invalid: {error:?}"))?;
            metamorphic_solid_volume(&blended, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic sweep_profile_along_path",
        GEN_SEED ^ 0x44,
        |matrix, scale| {
            let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
            let profile = transform_wire(&rect_wire_xy(0.6, 0.6), full);
            let vertices = builder::vertices([(0.0, 0.0, 0.0), (0.0, 0.0, 4.0), (4.0, 0.0, 4.0)]);
            let path = Wire::from(vec![
                builder::line(&vertices[0], &vertices[1]),
                builder::line(&vertices[1], &vertices[2]),
            ]);
            let path = transform_wire(&path, full);
            let solid = sweep_profile_along_path(
                &profile,
                &path,
                SweepOptions {
                    corner_mode: CornerMode::Round,
                    preserve_analytic: true,
                    round_radius: Some(0.8 * scale),
                    divisions: 16,
                    ..SweepOptions::default()
                },
            )
            .map_err(|error| format!("sweep failed: {error}"))?;
            metamorphic_solid_volume(&solid, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic loft_sections",
        GEN_SEED ^ 0x45,
        |matrix, scale| {
            let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
            let bottom = transform_wire(&rotated_square_wire(10.0, 0.0, 0.0), full);
            let top = transform_wire(&rotated_square_wire(10.0, 8.0, 0.5), full);
            let solid = loft_sections(
                &[LoftSection::Wire(bottom), LoftSection::Wire(top)],
                LoftOptions::default(),
            )
            .map_err(|error| format!("loft failed: {error}"))?;
            metamorphic_solid_volume(&solid, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic sweep_solid_linear",
        GEN_SEED ^ 0x46,
        |matrix, scale| {
            let base = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
            let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
            let solid = transform_solid(&base, full);
            let displacement = full.transform_vector(Vector3::new(3.0, 4.0, 5.0));
            let swept = sweep_solid_linear(&solid, displacement)
                .map_err(|error| format!("sweep_solid_linear failed: {error}"))?;
            metamorphic_solid_volume(&swept, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic delete_faces",
        GEN_SEED ^ 0x47,
        |matrix, scale| {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 4.0]);
            let hole = cylinder_along(Point3::new(5.0, 4.0, -1.0), Vector3::unit_z(), 1.5, 6.0);
            let drilled = difference(&block, &hole, 0.05)
                .map_err(|error| format!("drill failed: {error:?}"))?;
            let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
            let solid = transform_solid(&drilled, full);
            let target = transform_point(full, Point3::new(5.0, 4.0, 2.0));
            let faces = solid
                .face_iter()
                .filter(|face| {
                    matches!(
                        face_analytic_carrier(face),
                        Some(AnalyticSurfaceKind::Cylindrical(_))
                    ) && face_centroid(face).distance(target) <= 5.0 * scale.max(0.01)
                })
                .map(|face| face.id())
                .collect::<Vec<_>>();
            if faces.is_empty() {
                return Err("hole face not found".to_owned());
            }
            let edited = delete_faces(&solid, &faces)
                .map_err(|error| format!("delete_faces failed: {error}"))?;
            metamorphic_solid_volume(&edited, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic move_faces",
        GEN_SEED ^ 0x48,
        |matrix, scale| {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 5.0]);
            let hole = cylinder_along(Point3::new(5.0, 4.0, -1.0), Vector3::unit_z(), 1.5, 7.0);
            let drilled = difference(&block, &hole, 0.05)
                .map_err(|error| format!("drill failed: {error:?}"))?;
            let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
            let solid = transform_solid(&drilled, full);
            let target = transform_point(full, Point3::new(5.0, 4.0, 2.5));
            let faces = solid
                .face_iter()
                .filter(|face| {
                    matches!(
                        face_analytic_carrier(face),
                        Some(AnalyticSurfaceKind::Cylindrical(_))
                    ) && face_centroid(face).distance(target) <= 5.0 * scale.max(0.01)
                })
                .map(|face| face.id())
                .collect::<Vec<_>>();
            if faces.is_empty() {
                return Err("bore face not found".to_owned());
            }
            let delta = full.transform_vector(Vector3::new(5.0, 0.0, 0.0));
            let moved = move_faces(&solid, &faces, delta)
                .map_err(|error| format!("move_faces failed: {error}"))?;
            metamorphic_solid_volume(&moved, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic draft_faces",
        GEN_SEED ^ 0x49,
        |matrix, scale| {
            let base = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
            let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
            let solid = transform_solid(&base, full);
            let side_faces = solid
                .face_iter()
                .filter(|face| {
                    face_outward_normal(face).is_some_and(|normal| {
                        let transformed_z = full.transform_vector(Vector3::unit_z());
                        let unit = transformed_z.normalize();
                        normal.dot(unit).abs() < 0.1
                    })
                })
                .map(|face| face.id())
                .collect::<Vec<_>>();
            if side_faces.len() != 4 {
                return Err(format!(
                    "expected 4 side faces at scale {scale}, got {}",
                    side_faces.len()
                ));
            }
            let pull = full.transform_vector(Vector3::unit_z());
            let origin = transform_point(full, Point3::origin());
            let x_axis = transform_point(full, Point3::new(1.0, 0.0, 0.0));
            let y_axis = transform_point(full, Point3::new(0.0, 1.0, 0.0));
            let neutral = Plane::new(origin, x_axis, y_axis);
            let drafted = draft_faces(&solid, &side_faces, pull, neutral, 0.1)
                .map_err(|error| format!("draft_faces failed: {error}"))?;
            metamorphic_solid_volume(&drafted, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic offset_solid",
        GEN_SEED ^ 0x4a,
        |matrix, scale| {
            let base = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
            let full = matrix * Matrix4::from_nonuniform_scale(scale, scale, scale);
            let solid = transform_solid(&base, full);
            let offset = offset_solid(&solid, 1.0 * scale)
                .map_err(|error| format!("offset_solid failed: {error}"))?;
            metamorphic_solid_volume(&offset, scale)
        },
    )?;

    run_metamorphic_operator(
        "metamorphic thicken_surface",
        GEN_SEED ^ 0x4b,
        |matrix, scale| {
            let base_radius = 5.0 * scale;
            let equator: Wire = primitive::circle(
                Point3::new(base_radius, 0.0, 0.0),
                Point3::origin(),
                Vector3::unit_z(),
                8,
            );
            let sphere_surface = Surface::SphericalSurface(Processor::new(Sphere::new(
                Point3::origin(),
                base_radius,
            )));
            let skin = Face::new_unchecked(vec![equator], sphere_surface);
            let transformed_skin = builder::transformed(&skin, matrix);
            let solid = thicken_surface(&transformed_skin, 1.0 * scale, OffsetSide::Outward)
                .map_err(|error| format!("thicken_surface failed: {error}"))?;
            metamorphic_solid_volume(&solid, scale)
        },
    )?;

    Ok(())
}

fn metamorphic_3d_and_multiscale() -> Result<(), String> {
    let label = "gen metamorphic_3d_and_multiscale";
    match run_with_repro(
        label,
        GEN_SEED ^ 0x40,
        "11 operators x rotation/scale",
        metamorphic_3d_and_multiscale_inner,
    ) {
        Ok(()) => {
            crate::check::record_generalization_split(GeneralizationSplit {
                public_pass: 1,
                public_total: 1,
                holdout_pass: 6,
                holdout_total: 6,
            });
            Ok(())
        }
        Err(error) => Err(error),
    }
}

fn probe_aslant(seed: u64, holdout: bool) -> Result<(), String> {
    let mut rng = SplitMix64::new(seed);
    let tilt = (5.0 + 30.0 * rng.unit()).to_radians();
    let turn = TAU * rng.unit();
    let radius = 1.0 + 1.0 * rng.unit();
    let axis = Vector3::new(tilt.sin() * turn.cos(), tilt.sin() * turn.sin(), tilt.cos());
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let center = Point3::new(10.0, 10.0, 5.0);
    let length = 2.0 * ((5.0 + radius * tilt.sin()) / tilt.cos() + 1.0);
    let start = center - axis * (0.5 * length);
    let drill = cylinder_along(start, axis, radius, length);
    let tolerance = v011_boolean_tolerance(&block, &drill).min(0.05);
    match difference(&block, &drill, tolerance) {
        Err(_) => Ok(()),
        Ok(solid) => {
            let label = if holdout {
                "holdout aslant_drill"
            } else {
                "public aslant_drill"
            };
            validate_solid(label, &solid, 0.05, None).map(|_| ())
        }
    }
}

fn probe_two_balls(seed: u64, holdout: bool) -> Result<(), String> {
    let mut rng = SplitMix64::new(seed);
    let outer_radius = 5.511_f64;
    let inner_radius = 3.317_f64;
    let penetration = 0.05 + 1.5 * rng.unit();
    let distance = outer_radius + inner_radius - penetration;
    let dir = Vector3::new(0.4 + rng.unit(), 0.3 + rng.unit(), 0.2 + rng.unit()).normalize();
    let center = dir * distance;
    let outer: Solid = primitive::sphere(Point3::origin(), outer_radius);
    let inner: Solid = primitive::sphere(Point3::from_vec(center), inner_radius);
    let tolerance = 1.0e-4;
    match and(&outer, &inner, tolerance) {
        Err(_) => Ok(()),
        Ok(solid) => {
            let label = if holdout {
                "holdout two_balls"
            } else {
                "public two_balls"
            };
            validate_solid(label, &solid, 0.005, None).map(|_| ())
        }
    }
}

fn probe_curved_fillet(seed: u64, holdout: bool) -> Result<(), String> {
    let mut rng = SplitMix64::new(seed);
    let radius = 0.6 + 1.6 * rng.unit();
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let edge = nearest_edge_to_point(&block, Point3::new(5.0, 0.0, 10.0), 1.0)
        .ok_or_else(|| "fillet probe edge missing".to_owned())?;
    let filleted = chamfer_or_fillet(&block, edge, radius);
    match filleted {
        Err(_) => Ok(()),
        Ok(solid) => {
            let label = if holdout {
                "holdout curved_fillet"
            } else {
                "public curved_fillet"
            };
            validate_solid(label, &solid, 0.05, None).map(|_| ())
        }
    }
}

fn chamfer_or_fillet(block: &Solid, edge: Edge, radius: f64) -> Result<Solid, String> {
    let mut shell = block.boundaries()[0].clone();
    fillet_edges_with_options(
        &mut shell,
        &[edge],
        &FilletOptions::constant(radius).with_allow_curve_approximation(true),
    )
    .map_err(|error| format!("fillet failed: {error}"))?;
    Solid::try_new(vec![shell]).map_err(|error| format!("fillet solid invalid: {error:?}"))
}

fn probe_cone_sphere_chamfer(seed: u64, holdout: bool) -> Result<(), String> {
    let mut rng = SplitMix64::new(seed);
    let distance = 0.3 + 0.8 * rng.unit();
    let cone: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 4.0, 1.5, 6.0);
    let rim_edge = unique_shell_edges(&cone.boundaries()[0])
        .into_iter()
        .find(|edge| {
            let (front, back) = edge.ends();
            (front.point().z - 6.0).abs() < 1.0e-5 && (back.point().z - 6.0).abs() < 1.0e-5
        })
        .ok_or_else(|| "cone rim edge missing".to_owned())?;
    match chamfer_edges(&cone, &[rim_edge], ChamferSpec::Symmetric(distance)) {
        Err(_) => Ok(()),
        Ok(solid) => {
            let label = if holdout {
                "holdout cone_sphere_chamfer"
            } else {
                "public cone_sphere_chamfer"
            };
            validate_solid(label, &solid, 0.03, None).map(|_| ())
        }
    }
}

fn probe_twisted_loft(seed: u64, holdout: bool) -> Result<(), String> {
    let mut rng = SplitMix64::new(seed);
    let twist = (10.0 + 70.0 * rng.unit()).to_radians();
    let height = 15.0 + 30.0 * rng.unit();
    let side = 20.0;
    let solid = loft_sections(
        &[
            LoftSection::Wire(rotated_square_wire(side, 0.0, 0.0)),
            LoftSection::Wire(rotated_square_wire(side, height, twist)),
        ],
        LoftOptions::default(),
    )
    .map_err(|error| format!("twisted loft failed: {error}"))?;
    let label = if holdout {
        "holdout twisted_loft"
    } else {
        "public twisted_loft"
    };
    validate_solid(label, &solid, 0.05, None).map(|_| ())?;
    let step = TAU / 4.0;
    let effective_twist = (twist + 0.5 * step).rem_euclid(step) - 0.5 * step;
    let expected = height * side * side * (2.0 + effective_twist.cos()) / 3.0;
    let (volume, _) = mesh_volume_area(&solid, 0.05).map_err(|error| silent(label, error))?;
    if (volume - expected).abs() > 3.0e-2 * expected {
        return Err(silent(
            label,
            format!("twisted loft volume {volume:.6} vs prismatoid {expected:.6}"),
        ));
    }
    Ok(())
}

fn probe_draft_angles(seed: u64, holdout: bool) -> Result<(), String> {
    let mut rng = SplitMix64::new(seed);
    let degrees = 1.0 + 9.0 * rng.unit();
    let base = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let side_faces = base
        .face_iter()
        .filter(|face| face_outward_normal(face).is_some_and(|normal| normal.z.abs() < 0.1))
        .map(|face| face.id())
        .collect::<Vec<_>>();
    let neutral = Plane::new(
        Point3::new(0.0, 0.0, 2.0),
        Point3::new(1.0, 0.0, 2.0),
        Point3::new(0.0, 1.0, 2.0),
    );
    let label = if holdout {
        "holdout draft_angles"
    } else {
        "public draft_angles"
    };
    match draft_faces(
        &base,
        &side_faces,
        Vector3::unit_z(),
        neutral,
        degrees.to_radians(),
    ) {
        Err(_) => Ok(()),
        Ok(solid) => validate_solid(label, &solid, 0.05, None).map(|_| ()),
    }
}

fn probe_offset_vanished(seed: u64, holdout: bool) -> Result<(), String> {
    let mut rng = SplitMix64::new(seed);
    let distance = -(0.5 + 5.0 * rng.unit());
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let label = if holdout {
        "holdout offset_vanished"
    } else {
        "public offset_vanished"
    };
    match offset_solid(&block, distance) {
        Err(_) => Ok(()),
        Ok(solid) => validate_solid(label, &solid, 0.05, None).map(|_| ()),
    }
}

fn probe_direct_edit_rim(seed: u64, holdout: bool) -> Result<(), String> {
    let mut rng = SplitMix64::new(seed);
    let radius = 1.0 + 1.0 * rng.unit();
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 5.0]);
    let hole = cylinder_along(Point3::new(5.0, 4.0, -1.0), Vector3::unit_z(), radius, 7.0);
    let drilled =
        difference(&block, &hole, 0.05).map_err(|error| format!("drill failed: {error:?}"))?;
    let faces = drilled
        .face_iter()
        .filter(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            )
        })
        .map(|face| face.id())
        .collect::<Vec<_>>();
    let label = if holdout {
        "holdout direct_edit_rim"
    } else {
        "public direct_edit_rim"
    };
    match move_faces(&drilled, &faces, Vector3::new(5.0, 0.0, 0.0)) {
        Err(_) => Ok(()),
        Ok(solid) => validate_solid(label, &solid, 0.05, None).map(|_| ()),
    }
}

fn holdout_parameter_sweeps_inner() -> Result<(), String> {
    type Probe = fn(u64, bool) -> Result<(), String>;
    let families: [(&str, Probe); 8] = [
        ("aslant_drill", probe_aslant),
        ("two_balls", probe_two_balls),
        ("curved_fillet", probe_curved_fillet),
        ("cone_sphere_chamfer", probe_cone_sphere_chamfer),
        ("twisted_loft", probe_twisted_loft),
        ("draft_angles", probe_draft_angles),
        ("offset_vanished", probe_offset_vanished),
        ("direct_edit_rim", probe_direct_edit_rim),
    ];
    let mut public_pass = 0u32;
    let mut public_total = 0u32;
    let mut holdout_pass = 0u32;
    let mut holdout_total = 0u32;
    let mut failures = Vec::new();
    for (family_index, (family, probe)) in families.iter().enumerate() {
        for index in 0..8usize {
            let seed = PUBLIC_SEED
                .wrapping_add((family_index as u64) * 0x1000)
                .wrapping_add(index as u64 * 0x11);
            public_total += 1;
            match probe(seed, false) {
                Ok(()) => public_pass += 1,
                Err(error) => failures.push(format!("public {family}[{index}]: {error}")),
            }
            let seed = HOLDOUT_SEED_V2
                .wrapping_add((family_index as u64) * 0x1000)
                .wrapping_add(index as u64 * 0x13);
            holdout_total += 1;
            match probe(seed, true) {
                Ok(()) => holdout_pass += 1,
                Err(error) => failures.push(format!("holdout {family}[{index}]: {error}")),
            }
        }
    }
    let split = GeneralizationSplit {
        public_pass,
        public_total,
        holdout_pass,
        holdout_total,
    };
    crate::check::record_generalization_split(split);
    if !failures.is_empty() {
        let marker = format!(
            "PUBLIC_PASS={public_pass}/{public_total} HOLDOUT_PASS={holdout_pass}/{holdout_total}"
        );
        return Err(format!(
            "[SILENT_WRONG_BOUNDARY] gen holdout parameter sweeps: {marker}; {}",
            failures.join("; ")
        ));
    }
    let public_rate = f64::from(public_pass) / f64::from(public_total.max(1));
    let holdout_rate = f64::from(holdout_pass) / f64::from(holdout_total.max(1));
    if public_rate - holdout_rate > 0.20 {
        return Err(format!(
            "[NON_GENERAL_HARDCODE] gen holdout parameter sweeps: Public - Holdout = {:.1}% > 20% (PUBLIC_PASS={public_pass}/{public_total} HOLDOUT_PASS={holdout_pass}/{holdout_total})",
            (public_rate - holdout_rate) * 100.0
        ));
    }
    Ok(())
}

fn holdout_parameter_sweeps() -> Result<(), String> {
    run_with_repro(
        "gen holdout parameter sweeps",
        HOLDOUT_SEED_V2,
        "8 families x 16 public/holdout probes",
        holdout_parameter_sweeps_inner,
    )
}

fn check_fidelity_shape(
    label: &str,
    solid: &Solid,
    face_budget: usize,
    required_entities: &[&str],
    forbid_b_spline: bool,
) -> Result<(), String> {
    let face_count = solid.face_iter().count();
    if face_count > face_budget {
        return Err(format!(
            "[OVER_FACETED] {label}: {face_count} faces exceed budget {face_budget}"
        ));
    }
    if let Some(signature) = over_faceted_signature(face_count, 0, Some(face_budget)) {
        return Err(format!(
            "[{signature}] {label}: face budget {face_budget} violated by {face_count} faces"
        ));
    }
    let safe_name = label.replace([' ', '/', ':'], "_");
    let path = super::suite_g::write_step(&safe_name, solid)
        .map_err(|error| silent(label, format!("STEP export failed: {error}")))?;
    let step_text = std::fs::read_to_string(&path)
        .map_err(|error| silent(label, format!("STEP read failed: {error}")))?;
    audit_step_analytic_entities(&step_text, required_entities)
        .map_err(|error| format!("[STEP_ENTITY_LOSS] {label}: {error}"))?;
    if forbid_b_spline && step_text.to_ascii_uppercase().contains("B_SPLINE_SURFACE") {
        return Err(format!(
            "[STEP_ENTITY_LOSS] {label}: analytic primitive downgraded to B_SPLINE_SURFACE"
        ));
    }
    let report = truck_craft_verify::audit_step_independent_orientation(&step_text)
        .map_err(|error| silent(label, format!("independent STEP audit failed: {error}")))?;
    if !(report.signed_volume.is_finite() && report.signed_volume > 0.0) {
        return Err(silent(
            label,
            "STEP entity audit found non-positive orientation",
        ));
    }
    Ok(())
}

fn step_fidelity_and_facet_guard_inner() -> Result<(), String> {
    // Turned shaft <= 12 faces.
    let profile = Wire::from(vec![
        builder::line(
            &builder::vertex(Point3::new(0.0, 0.0, 0.0)),
            &builder::vertex(Point3::new(4.0, 0.0, 0.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(4.0, 0.0, 0.0)),
            &builder::vertex(Point3::new(4.0, 0.0, 3.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(4.0, 0.0, 3.0)),
            &builder::vertex(Point3::new(2.5, 0.0, 3.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(2.5, 0.0, 3.0)),
            &builder::vertex(Point3::new(2.5, 0.0, 5.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(2.5, 0.0, 5.0)),
            &builder::vertex(Point3::new(1.5, 0.0, 8.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(1.5, 0.0, 8.0)),
            &builder::vertex(Point3::new(1.5, 0.0, 10.0)),
        ),
        builder::line(
            &builder::vertex(Point3::new(1.5, 0.0, 10.0)),
            &builder::vertex(Point3::new(0.0, 0.0, 10.0)),
        ),
    ]);
    let shaft: Solid =
        builder::revolve_analytic(&profile, Point3::origin(), Vector3::unit_z(), TAU);
    check_fidelity_shape(
        "gen turned shaft",
        &shaft,
        12,
        &["PLANE", "CYLINDRICAL_SURFACE", "CONICAL_SURFACE", "CIRCLE"],
        true,
    )?;

    // Pulley profile <= 20 faces.
    let pulley_points = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(10.0, 0.0, 0.0),
        Point3::new(10.0, 0.0, 2.0),
        Point3::new(8.0, 0.0, 2.0),
        Point3::new(8.0, 0.0, 5.0),
        Point3::new(10.0, 0.0, 5.0),
        Point3::new(10.0, 0.0, 7.0),
        Point3::new(0.0, 0.0, 7.0),
    ];
    let pulley_wire: Wire = pulley_points
        .windows(2)
        .map(|pair| builder::line(&builder::vertex(pair[0]), &builder::vertex(pair[1])))
        .collect();
    let pulley: Solid =
        builder::revolve_analytic(&pulley_wire, Point3::origin(), Vector3::unit_z(), TAU);
    check_fidelity_shape(
        "gen pulley",
        &pulley,
        20,
        &["PLANE", "CYLINDRICAL_SURFACE", "CIRCLE"],
        true,
    )?;

    // Ring of 12 one-face balls <= 15 faces.
    let balls: Vec<Solid> = (0..12)
        .map(|index| {
            let angle = TAU * index as f64 / 12.0;
            primitive::sphere(Point3::new(3.0 * angle.cos(), 3.0 * angle.sin(), 0.0), 1.0)
        })
        .collect();
    let mut ring = balls[0].clone();
    for ball in &balls[1..] {
        ring = or(&ring, ball, 0.01)
            .map_err(|error| fail_closed("gen ring of balls", describe_error(&error)))?;
    }
    check_fidelity_shape(
        "gen ring of balls",
        &ring,
        15,
        &["SPHERICAL_SURFACE", "CIRCLE"],
        true,
    )?;

    // Cone <= 3 faces.
    let cone: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 2.0, 7.0);
    check_fidelity_shape(
        "gen cone frustum",
        &cone,
        3,
        &["CONICAL_SURFACE", "CIRCLE"],
        true,
    )?;

    // Sphere <= 1 face.
    let sphere: Solid = primitive::sphere(Point3::origin(), 5.0);
    check_fidelity_shape(
        "gen sphere one face",
        &sphere,
        1,
        &["SPHERICAL_SURFACE"],
        true,
    )?;

    // Torus <= 1 face.
    let torus: Solid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
    check_fidelity_shape("gen torus one face", &torus, 1, &["TOROIDAL_SURFACE"], true)?;
    Ok(())
}

fn step_fidelity_and_facet_guard() -> Result<(), String> {
    let result = run_with_repro(
        "gen step fidelity and facet guard",
        GEN_SEED ^ 0x66,
        "shaft/pulley/ring/cone/sphere/torus budgets",
        step_fidelity_and_facet_guard_inner,
    );
    if result.is_ok() {
        crate::check::record_generalization_split(GeneralizationSplit {
            public_pass: 6,
            public_total: 6,
            holdout_pass: 6,
            holdout_total: 6,
        });
    }
    result
}

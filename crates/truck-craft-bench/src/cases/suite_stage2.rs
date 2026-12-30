//! Suite Stage2: specification-first contracts for the Stage 2 operators.
//!
//! Cases use only the public `truck-craft` API. A missing operator or refused
//! operation is reported as an explicit fail-closed failure; an accepted result
//! that violates the volume, face-count, watertightness, self-intersection, GWN,
//! or STEP round-trip contract is reported with a silent-wrong signature.

use super::super::check::{
    antipodal_is_clean, assert_valid_solid, cuboid, cylinder_z, describe_error,
    record_minimized_repro, require_watertight_and_si, step_roundtrip_clean,
    verify_step_reload_audit,
};
use super::suite_h::planar_face_on_plane;
use super::suite_matrix;
use crate::{BenchCase, Suite};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::result::Result;
use truck_craft_fillet::{
    ChamferSpec, ConsumptionStatus, EdgeConvexity, FilletError, FilletOptions, chamfer_edges,
    classify_consumption, classify_shell_edge_convexity, fillet_edges_with_options,
    fillet_mixed_convex_concave_corner, fillet_valence_n_vertex, fillet_with_edge_consumption,
};
use truck_craft_geometry::prelude::TryIntoAnalyticSurfaceKind;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{
    OffsetError, OffsetSide, OffsetSurface, ShellError, ShellSide, delete_faces, draft_faces,
    move_faces, offset_solid, offset_surface, push_pull_face, shell_solid_closed_void,
    shell_solid_with_side, thicken_surface,
};
use truck_craft_topology::shell::ShellCondition;
use truck_craft_verify::{
    FailureTriage, MeasurementReference, MinimizedRepro, VolumeOperation,
    audit_operation_volume_sign, audit_prismatoid_volume, audit_step_independent_orientation,
    twisted_prismatoid_volume,
};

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
            "primitives_1face_and_revolve_contract",
            "2A.1: 1-face sphere/torus/cone/ellipsoid, revolve_analytic, and sweep_along_arc_analytic contracts",
            primitives_1face_and_revolve_contract
        ),
        case!(
            "periodic_boolean_ring_and_torus",
            "2A.1: ring_of_balls (12 1-face spheres) and torus_1face_boolean_cut across periodic seams",
            periodic_boolean_ring_and_torus
        ),
        case!(
            "primitives_two_balls_common_independent_step",
            "2A.1/2E holdout: two-balls-common probe locked with independent STEP orientation audit",
            primitives_two_balls_common_independent_step
        ),
        case!(
            "shell_closed_void_box_sphere_overflow",
            "2A.2/2F-1a: shell_solid_closed_void closed cavity shells and overflow refusal",
            shell_closed_void_box_sphere_overflow
        ),
        case!(
            "offset_engine_surface_and_vanished_fillet",
            "2A.2/2E: UnifiedOffsetEngine offset_surface vanishing and vanished-fillet offset_solid",
            offset_engine_surface_and_vanished_fillet
        ),
        case!(
            "draft_spline_faces_contract",
            "2F-1a: pull-parallel ruled spline extrusion drafted 3 degrees with SI=0 and pure GWN",
            draft_spline_faces_contract
        ),
        case!(
            "offset_adjacent_open_faces",
            "2A.2: inward shell of a block with two adjacent open faces sharing an edge (UnifiedOffsetEngine)",
            offset_adjacent_open_faces
        ),
        case!(
            "offset_vanished_face_topology",
            "2A.2: shell thickness collapses the inner cavity to a vanished face (UnifiedOffsetEngine)",
            offset_vanished_face_topology
        ),
        case!(
            "offset_curved_shells_and_rims",
            "2A.2: curved cylinder shell and rim thickness contract (UnifiedOffsetEngine)",
            offset_curved_shells_and_rims
        ),
        case!(
            "thicken_curved_sheet_and_outward_offset",
            "2A.2: thicken curved spherical sheet, outward shells, and analytic offset_solid contracts",
            thicken_curved_sheet_and_outward_offset
        ),
        case!(
            "fillet_chamfer_valence_contract",
            "2B: valence-3/4 vertex blends and chamfer C1 contract",
            fillet_chamfer_valence_contract
        ),
        case!(
            "chamfer_box_symmetric_two_distances",
            "2B: symmetric, two-distance and distance-angle chamfer volume/area on a box",
            chamfer_box_symmetric_two_distances
        ),
        case!(
            "chamfer_cone_sphere_rim_distance_angle",
            "2B: distance-angle d=2 theta=45 deg chamfer on a cone-sphere rim with analytic volume/area",
            chamfer_cone_sphere_rim_distance_angle
        ),
        case!(
            "fillet_valence_4_pyramid_apex",
            "2B: 4-edge valence-N vertex blend at a square pyramid apex",
            fillet_valence_4_pyramid_apex
        ),
        case!(
            "fillet_mixed_convex_concave_corner",
            "2B: mixed convex-concave reentrant L-shape corner blend",
            fillet_mixed_convex_concave_corner_case
        ),
        case!(
            "fillet_edge_consumption_contract",
            "2B: edge consumption classification and full-face consumed fillet",
            fillet_edge_consumption_contract
        ),
        case!(
            "fillet_chained_two_stage_contract",
            "2B/2F-2: chained fillet R=1.3 then adjacent top loop R=1.29 via fillet_edges_with_options",
            fillet_chained_two_stage_contract
        ),
        case!(
            "loft_twisted_tower_contract",
            "2C/2F-3: twisted square tower and multi-section twist loft with SI=0 and pure GWN",
            loft_twisted_tower_contract
        ),
        case!(
            "sweep_twisted_scale_contract",
            "2C/2F-3: twisted scaled multi-profile sweep along a line with SI=0 and pure GWN",
            sweep_twisted_scale_contract
        ),
        case!(
            "direct_symmetric_hole_array",
            "2E: symmetric 4x3 through-hole array Boolean difference under 400 MiB peak RSS",
            direct_symmetric_hole_array
        ),
        case!(
            "direct_symmetric_groove_pattern",
            "2E: symmetric parallel groove pattern Boolean difference under 400 MiB peak RSS",
            direct_symmetric_groove_pattern
        ),
        case!(
            "sweep_helix_and_corners",
            "2C: RMF sweep of a circular profile along a helix and rectangle profile at Miter/Round corners",
            sweep_helix_and_corners
        ),
        case!(
            "loft_corner_to_side",
            "2C: multi-section corner-to-side loft and analytic square-to-apex pyramid loft",
            loft_corner_to_side
        ),
        case!(
            "fill_boundary_curved_345",
            "2D: N-sided curved boundary fill for 3, 4 and 5 edges",
            fill_boundary_curved_345
        ),
        case!(
            "sweep_solid_linear_envelopes",
            "2C: linear swept-volume envelopes for a unit box and an oblique drum",
            sweep_solid_linear_envelopes
        ),
        case!(
            "direct_delete_aslant_and_row_holes",
            "2C: delete faces for a slanted through-hole and a row of holes",
            direct_delete_aslant_and_row_holes
        ),
        case!(
            "direct_push_pull_and_move_bore",
            "2C: push-pull a windowed face and move a bore through the rim",
            direct_push_pull_and_move_bore
        ),
        case!(
            "direct_draft_faces_full_and_partial",
            "2C: draft all four side faces and two partial side faces of a box",
            direct_draft_faces_full_and_partial
        ),
        case!(
            "fillet_direct_parallel_bit_exact",
            "2B/2C: Stage 2B and 2C operators are bit-exact between 1-thread and 4-thread rayon pools",
            fillet_direct_parallel_bit_exact
        ),
    ]
}

fn require_shell_result(
    label: &str,
    result: Result<Solid, ShellError>,
    expected_volume: f64,
    volume_tol: f64,
    mesh_tol: f64,
) -> Result<(), String> {
    match result {
        Err(error) => Err(format!("{label}: fail-closed: {error}")),
        Ok(solid) => verify_offset_output(label, &solid, expected_volume, volume_tol, mesh_tol),
    }
}

fn require_offset_result(
    label: &str,
    result: Result<Solid, OffsetError>,
    expected_volume: f64,
    volume_tol: f64,
    mesh_tol: f64,
) -> Result<(), String> {
    match result {
        Err(error) => Err(format!("{label}: fail-closed: {error}")),
        Ok(solid) => verify_offset_output(label, &solid, expected_volume, volume_tol, mesh_tol),
    }
}

fn verify_offset_output(
    label: &str,
    solid: &Solid,
    expected_volume: f64,
    volume_tol: f64,
    mesh_tol: f64,
) -> Result<(), String> {
    assert_valid_solid(label, solid, expected_volume, volume_tol, mesh_tol)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {label}: {error}"))?;
    require_watertight_and_si(label, solid, mesh_tol)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {label}: {error}"))?;
    if !antipodal_is_clean(solid) {
        return Err(format!(
            "[SILENT_WRONG_BOUNDARY] {label}: antipodal GWN field is not clean"
        ));
    }
    let step_name = label.replace([' ', '/', ':'], "_");
    let reloaded = step_roundtrip_clean(&step_name, solid)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {label}: {error}"))?;
    assert_valid_solid(
        &format!("{label} (STEP)"),
        &reloaded,
        expected_volume,
        volume_tol.max(5.0e-3),
        mesh_tol,
    )
    .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {label}: {error}"))?;
    Ok(())
}

fn offset_adjacent_open_faces() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let top = planar_face_on_plane(&block, "stage2 box top", 2, 6.0)?;
    let front = planar_face_on_plane(&block, "stage2 box front", 1, 0.0)?;
    let result = shell_solid_with_side(&block, &[top, front], 1.0, ShellSide::Inward);
    require_shell_result(
        "stage2 offset_adjacent_open_faces",
        result,
        200.0,
        1.0e-3,
        0.02,
    )
}

fn offset_vanished_face_topology() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let top = planar_face_on_plane(&block, "stage2 vanished box top", 2, 6.0)?;
    let result = shell_solid_with_side(&block, &[top], 4.0, ShellSide::Inward);
    require_shell_result(
        "stage2 offset_vanished_face_topology",
        result,
        480.0,
        2.0e-3,
        0.02,
    )
}

fn offset_curved_shells_and_rims() -> Result<(), String> {
    let cylinder = cylinder_z(0.0, 0.0, 0.0, 5.0, 10.0, 16)?;
    let top = planar_face_on_plane(&cylinder, "stage2 cylinder top", 2, 10.0)?;
    let result = shell_solid_with_side(&cylinder, &[top], 1.0, ShellSide::Inward);
    let expected_volume = PI * (25.0 * 10.0 - 16.0 * 9.0);
    require_shell_result(
        "stage2 offset_curved_shells_and_rims",
        result,
        expected_volume,
        2.0e-3,
        0.02,
    )
}

fn thicken_curved_sheet_and_outward_offset() -> Result<(), String> {
    // 1. Thicken a curved spherical hemisphere skin outward.
    let radius = 10.0_f64;
    let thickness = 2.0_f64;
    let sphere_surface =
        Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), radius)));
    let equator: Wire = primitive::circle(
        Point3::new(radius, 0.0, 0.0),
        Point3::origin(),
        Vector3::unit_z(),
        8,
    );
    let skin = Face::new_unchecked(vec![equator], sphere_surface);
    let expected_sphere = 0.5 * 4.0 / 3.0 * PI * ((radius + thickness).powi(3) - radius.powi(3));
    require_offset_result(
        "stage2 thicken_sphere_skin",
        thicken_surface(&skin, thickness, OffsetSide::Outward),
        expected_sphere,
        1.0e-2,
        0.02,
    )?;

    // 2. Outward shell on a box.
    let shell_t = 1.5_f64;
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let box_top = planar_face_on_plane(&block, "stage2 outward box top", 2, 10.0)?;
    let expected_box_shell =
        (20.0 + 2.0 * shell_t) * (20.0 + 2.0 * shell_t) * (10.0 + shell_t) - 20.0 * 20.0 * 10.0;
    require_shell_result(
        "stage2 outward_shell_box",
        shell_solid_with_side(&block, &[box_top], shell_t, ShellSide::Outward),
        expected_box_shell,
        5.0e-3,
        0.02,
    )?;

    // 3. Outward shell on a cylinder.
    let cylinder = cylinder_z(0.0, 0.0, 0.0, 8.0, 20.0, 8)?;
    let cyl_top = planar_face_on_plane(&cylinder, "stage2 outward cylinder top", 2, 20.0)?;
    let expected_cyl_shell =
        PI * ((8.0 + shell_t).powi(2) * (20.0 + shell_t) - 8.0_f64.powi(2) * 20.0);
    require_shell_result(
        "stage2 outward_shell_cylinder",
        shell_solid_with_side(&cylinder, &[cyl_top], shell_t, ShellSide::Outward),
        expected_cyl_shell,
        1.0e-2,
        0.02,
    )?;

    // 4. Analytic offset_solid on a box (+/-1.0) and cylinder (+/-1.0).
    let offset_box = cuboid([0.0, 0.0, 0.0], [10.0, 20.0, 30.0]);
    for distance in [1.0_f64, -1.0] {
        let expected = (10.0 + 2.0 * distance) * (20.0 + 2.0 * distance) * (30.0 + 2.0 * distance);
        let label = format!("stage2 offset_solid_box_{distance:+.0}");
        let solid = match offset_solid(&offset_box, distance) {
            Ok(solid) => solid,
            Err(error) => return Err(format!("{label}: fail-closed: {error}")),
        };
        if !solid
            .face_iter()
            .all(|face| matches!(face.surface(), Surface::Plane(_)))
        {
            return Err(format!(
                "[SILENT_WRONG_BOUNDARY] {label}: offset box lost analytic planes"
            ));
        }
        verify_offset_output(&label, &solid, expected, 5.0e-3, 0.02)?;
    }

    let analytic_cyl: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 4.0, 4.0, 10.0);
    for distance in [1.0_f64, -1.0] {
        let expected = PI * (4.0 + distance).powi(2) * (10.0 + 2.0 * distance);
        let label = format!("stage2 offset_solid_cyl_{distance:+.0}");
        let solid = match offset_solid(&analytic_cyl, distance) {
            Ok(solid) => solid,
            Err(error) => return Err(format!("{label}: fail-closed: {error}")),
        };
        if !solid
            .face_iter()
            .all(|face| face.surface().try_into_analytic_surface_kind().is_some())
        {
            return Err(format!(
                "[SILENT_WRONG_BOUNDARY] {label}: offset cylinder lost analytic carriers"
            ));
        }
        verify_offset_output(&label, &solid, expected, 1.0e-2, 0.02)?;
    }

    Ok(())
}

fn line_profile(points: &[Point3]) -> Wire {
    let vertices: Vec<Vertex> = points.iter().map(|point| Vertex::new(*point)).collect();
    let edges: Vec<Edge> = (0..points.len() - 1)
        .map(|index| builder::line(&vertices[index], &vertices[index + 1]))
        .collect();
    Wire::from(edges)
}

fn conic_profile(curve: Curve) -> Wire {
    let (t0, t1) = curve.range_tuple();
    let front = Vertex::new(curve.evaluate(t0));
    let back = Vertex::new(curve.evaluate(t1));
    Wire::from(vec![Edge::new_unchecked(&front, &back, curve)])
}

fn audit_analytic_primitive(
    label: &str,
    step_name: &str,
    solid: &Solid,
    expected_faces: usize,
    reference: MeasurementReference,
    mesh_tol: f64,
) -> Result<(), String> {
    let actual_faces = solid.face_iter().count();
    if actual_faces != expected_faces {
        return Err(format!(
            "[OVER_FACETED] {label}: expected {expected_faces} faces, got {actual_faces}"
        ));
    }
    if solid.boundaries().len() != 1
        || solid.boundaries()[0].shell_condition() != ShellCondition::Closed
        || !solid.is_geometric_consistent()
    {
        return Err(format!(
            "[SILENT_WRONG_BOUNDARY] {label}: solid is not a single closed geometrically consistent shell"
        ));
    }
    require_watertight_and_si(label, solid, mesh_tol)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {label}: {error}"))?;
    verify_step_reload_audit(label, step_name, solid, &reference, 1.0e-4)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {label}: {error}"))?;
    Ok(())
}

fn primitives_1face_and_revolve_contract() -> Result<(), String> {
    // 1. 1-face sphere.
    let sphere: Solid = primitive::sphere(Point3::origin(), 5.0);
    audit_analytic_primitive(
        "stage2 sphere_1face",
        "stage2_sphere_1face",
        &sphere,
        1,
        MeasurementReference {
            volume: Some(4.0 / 3.0 * PI * 125.0),
            surface_area: Some(4.0 * PI * 25.0),
            centroid: None,
        },
        0.01,
    )?;

    // 2. 1-face torus.
    let torus: Solid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
    audit_analytic_primitive(
        "stage2 torus_1face",
        "stage2_torus_1face",
        &torus,
        1,
        MeasurementReference {
            volume: Some(2.0 * PI * PI * 10.0 * 4.0),
            surface_area: Some(4.0 * PI * PI * 10.0 * 2.0),
            centroid: None,
        },
        0.01,
    )?;

    // 3. Sharp cone (2 faces: conical + base plane).
    let sharp_cone: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 4.0, 0.0, 6.0);
    let sharp_slant = (16.0_f64 + 36.0_f64).sqrt();
    audit_analytic_primitive(
        "stage2 cone_sharp",
        "stage2_cone_sharp",
        &sharp_cone,
        2,
        MeasurementReference {
            volume: Some(PI * 16.0 * 6.0 / 3.0),
            surface_area: Some(PI * 16.0 + PI * 4.0 * sharp_slant),
            centroid: None,
        },
        0.01,
    )?;

    // 4. Frustum cone (3 faces: conical + 2 planar caps).
    let frustum: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 5.0, 2.0, 7.0);
    let frustum_slant = (9.0_f64 + 49.0_f64).sqrt();
    audit_analytic_primitive(
        "stage2 cone_frustum",
        "stage2_cone_frustum",
        &frustum,
        3,
        MeasurementReference {
            volume: Some(PI * 7.0 / 3.0 * (25.0 + 10.0 + 4.0)),
            surface_area: Some(PI * (25.0 + 4.0 + 7.0 * frustum_slant)),
            centroid: None,
        },
        0.01,
    )?;

    // 5. 1-face ellipsoid (exact closed-form volume; surface area requires elliptic integral).
    let ellipsoid: Solid = primitive::ellipsoid(Point3::new(1.0, -2.0, 3.0), 4.0, 3.0, 2.0);
    audit_analytic_primitive(
        "stage2 ellipsoid_1face",
        "stage2_ellipsoid_1face",
        &ellipsoid,
        1,
        MeasurementReference {
            volume: Some(4.0 / 3.0 * PI * 4.0 * 3.0 * 2.0),
            surface_area: None,
            centroid: None,
        },
        0.01,
    )?;

    // 6. revolve_analytic turned shaft (7 faces: 3 cylinders + 1 cone + 3 planes).
    let shaft_profile = line_profile(&[
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(4.0, 0.0, 0.0),
        Point3::new(4.0, 0.0, 3.0),
        Point3::new(2.5, 0.0, 3.0),
        Point3::new(2.5, 0.0, 5.0),
        Point3::new(1.5, 0.0, 8.0),
        Point3::new(1.5, 0.0, 10.0),
        Point3::new(0.0, 0.0, 10.0),
    ]);
    let shaft: Solid = builder::revolve_analytic(
        &shaft_profile,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
    );
    audit_analytic_primitive(
        "stage2 revolve_analytic_shaft",
        "stage2_revolve_analytic_shaft",
        &shaft,
        7,
        MeasurementReference {
            volume: Some(PI * (48.0 + 12.5 + 12.25 + 4.5)),
            surface_area: Some(PI * 68.0 + 4.0 * PI * 10.0_f64.sqrt()),
            centroid: None,
        },
        0.01,
    )?;

    // 7. revolve_analytic hyperboloid from conic helper (3 faces).
    let a = 3.0_f64;
    let b = 4.0_f64;
    let t_end = 0.8_f64;
    let hyperbola = hyperbola_segment(
        Point3::origin(),
        Vector3::unit_x(),
        Vector3::unit_z(),
        a,
        b,
        -t_end,
        t_end,
    );
    let hyperboloid: Solid = builder::revolve_analytic(
        &conic_profile(hyperbola),
        Point3::origin(),
        Vector3::unit_z(),
        2.0 * PI,
    );
    let hyperboloid_volume = 2.0 * PI * a * a * b * (t_end.sinh() + t_end.sinh().powi(3) / 3.0);
    audit_analytic_primitive(
        "stage2 revolve_analytic_hyperboloid",
        "stage2_revolve_analytic_hyperboloid",
        &hyperboloid,
        3,
        MeasurementReference {
            volume: Some(hyperboloid_volume),
            surface_area: None,
            centroid: None,
        },
        0.01,
    )?;

    // 8. sweep_along_arc_analytic 350-degree circle sweep (3 faces: 1 toroidal + 2 planar caps).
    let sweep_angle = 350.0_f64.to_radians();
    let profile_circle: Wire = primitive::circle(
        Point3::new(12.0, 0.0, 0.0),
        Point3::new(10.0, 0.0, 0.0),
        Vector3::unit_y(),
        2,
    );
    let sweep: Solid = builder::sweep_along_arc_analytic(
        &profile_circle,
        Point3::origin(),
        Vector3::unit_z(),
        Rad(sweep_angle),
    );
    let fraction = sweep_angle / (2.0 * PI);
    audit_analytic_primitive(
        "stage2 sweep_along_arc_analytic_350deg",
        "stage2_sweep_along_arc_analytic_350deg",
        &sweep,
        3,
        MeasurementReference {
            volume: Some(2.0 * PI * PI * 10.0 * 4.0 * fraction),
            surface_area: Some(4.0 * PI * PI * 10.0 * 2.0 * fraction + 2.0 * PI * 4.0),
            centroid: None,
        },
        0.01,
    )?;

    Ok(())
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

fn periodic_boolean_ring_and_torus() -> Result<(), String> {
    // 1. ring_of_balls: 12 1-face spheres unioned into one closed shell (12 faces).
    let center_radius = 3.0_f64;
    let ball_radius = 1.0_f64;
    let balls: Vec<Solid> = (0..12)
        .map(|index| {
            let angle = 2.0 * PI * index as f64 / 12.0;
            let center = Point3::new(
                center_radius * angle.cos(),
                center_radius * angle.sin(),
                0.0,
            );
            primitive::sphere(center, ball_radius)
        })
        .collect();
    let mut ring = balls[0].clone();
    for (index, ball) in balls[1..].iter().enumerate() {
        ring = truck_craft_solid::or(&ring, ball, 0.01).map_err(|error| {
            format!(
                "stage2 ring_of_balls step {}: fail-closed: {}",
                index + 1,
                describe_error(&error)
            )
        })?;
    }
    if ring.face_iter().count() != 12 {
        return Err(format!(
            "[OVER_FACETED] stage2 ring_of_balls: expected 12 faces, got {}",
            ring.face_iter().count()
        ));
    }
    let separation = 2.0 * center_radius * (PI / 12.0).sin();
    let lens =
        PI * (4.0 * ball_radius + separation) * (2.0 * ball_radius - separation).powi(2) / 12.0;
    let ring_expected = 12.0 * (4.0 / 3.0) * PI * ball_radius.powi(3) - 12.0 * lens;
    assert_valid_solid("stage2 ring_of_balls", &ring, ring_expected, 1.0e-2, 0.01)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {error}"))?;
    require_watertight_and_si("stage2 ring_of_balls", &ring, 0.01)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {error}"))?;
    if !antipodal_is_clean(&ring) {
        return Err("[SILENT_WRONG_BOUNDARY] stage2 ring_of_balls: GWN field not clean".to_owned());
    }

    // 2. torus_1face_boolean_cut: band cut across tube + contractible patch cut.
    let torus: Solid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
    let box_top = cuboid([-20.0, -20.0, 0.0], [20.0, 20.0, 20.0]);
    let half = truck_craft_solid::and(&torus, &box_top, 0.05).map_err(|error| {
        format!(
            "stage2 torus_band_cut: fail-closed: {}",
            describe_error(&error)
        )
    })?;
    if half.face_iter().count() != 2 {
        return Err(format!(
            "[OVER_FACETED] stage2 torus_band_cut: expected 2 faces, got {}",
            half.face_iter().count()
        ));
    }
    assert_valid_solid("stage2 torus_band_cut", &half, 40.0 * PI * PI, 1.0e-2, 0.01)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {error}"))?;
    require_watertight_and_si("stage2 torus_band_cut", &half, 0.01)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {error}"))?;
    if !antipodal_is_clean(&half) {
        return Err(
            "[SILENT_WRONG_BOUNDARY] stage2 torus_band_cut: GWN field not clean".to_owned(),
        );
    }

    let box_patch = cuboid([11.5, -5.0, -5.0], [13.0, 5.0, 5.0]);
    let cut = truck_craft_solid::difference(&torus, &box_patch, 0.05).map_err(|error| {
        format!(
            "stage2 torus_patch_cut: fail-closed: {}",
            describe_error(&error)
        )
    })?;
    if cut.face_iter().count() != 2 {
        return Err(format!(
            "[OVER_FACETED] stage2 torus_patch_cut: expected 2 faces, got {}",
            cut.face_iter().count()
        ));
    }
    let cut_expected = 2.0 * PI * PI * 10.0 * 4.0 - torus_x_cap_volume(11.5, 10.0, 2.0);
    assert_valid_solid("stage2 torus_patch_cut", &cut, cut_expected, 1.5e-2, 0.01)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {error}"))?;
    require_watertight_and_si("stage2 torus_patch_cut", &cut, 0.01)
        .map_err(|error| format!("[SILENT_WRONG_BOUNDARY] {error}"))?;
    if !antipodal_is_clean(&cut) {
        return Err(
            "[SILENT_WRONG_BOUNDARY] stage2 torus_patch_cut: GWN field not clean".to_owned(),
        );
    }

    Ok(())
}

fn stage2_peak_rss_budget(label: &str, limit_mb: f64) -> Result<(), String> {
    if let Some(peak) = crate::peak_rss_mb()
        && !(peak.is_finite() && peak < limit_mb)
    {
        return Err(format!(
            "[PERF_BLOAT] {label}: peak RSS {peak:.1} MiB exceeds {limit_mb:.0} MiB budget"
        ));
    }
    Ok(())
}

fn require_si_and_pure_gwn(
    label: &str,
    solid: &Solid,
    mesh_tolerance: f64,
) -> Result<(f64, f64), String> {
    if solid.boundaries().is_empty()
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(stage2_silent(label, "solid has no closed boundary shells"));
    }
    if !solid.is_geometric_consistent() {
        return Err(stage2_silent(
            label,
            "solid is not geometrically consistent",
        ));
    }
    require_watertight_and_si(label, solid, mesh_tolerance)
        .map_err(|error| stage2_silent(label, format!("watertight/SI audit failed: {error}")))?;
    if !antipodal_is_clean(solid) {
        return Err(stage2_silent(label, "GWN field is not pure"));
    }
    let (volume, area) =
        mesh_volume_area(solid, mesh_tolerance).map_err(|error| stage2_silent(label, error))?;
    if !(volume.is_finite() && volume > 0.0 && area.is_finite() && area > 0.0) {
        return Err(stage2_silent(
            label,
            format!("non-positive measures volume={volume:.9} area={area:.9}"),
        ));
    }
    Ok((volume, area))
}

fn two_balls_common_expected_measures(probe: Point3) -> (f64, f64) {
    let outer_radius = 5.511_f64;
    let inner_radius = 3.317_f64;
    let distance = (probe.x * probe.x + probe.y * probe.y + probe.z * probe.z).sqrt();
    let t = (distance * distance + outer_radius * outer_radius - inner_radius * inner_radius)
        / (2.0 * distance.max(1.0e-12));
    let h1 = (outer_radius - t).clamp(0.0, 2.0 * outer_radius);
    let h2 = (inner_radius - (distance - t)).clamp(0.0, 2.0 * inner_radius);
    let volume = PI * h1 * h1 * (3.0 * outer_radius - h1) / 3.0
        + PI * h2 * h2 * (3.0 * inner_radius - h2) / 3.0;
    let area = 2.0 * PI * outer_radius * h1 + 2.0 * PI * inner_radius * h2;
    (volume, area)
}

fn primitives_two_balls_common_independent_step() -> Result<(), String> {
    let label = "stage2 primitives_two_balls_common_independent_step";
    let probe = Point3::new(-8.810344, 0.249710436_1, 0.191082142_2);
    let outer: Solid = primitive::sphere(Point3::origin(), 5.511);
    let inner: Solid = primitive::sphere(probe, 3.317);
    let common = truck_craft_solid::and(&outer, &inner, 1.0e-4).map_err(|error| {
        stage2_fail_closed(
            label,
            format!("two-balls Boolean and failed: {}", describe_error(&error)),
        )
    })?;
    let (expected_volume, expected_area) = two_balls_common_expected_measures(probe);
    let step_name = "stage2_two_balls_common_probe";
    let (volume, area) = require_structural_solid(label, step_name, &common, 0.001)?;
    if (volume - expected_volume).abs() > 0.02 * expected_volume
        || (area - expected_area).abs() > 0.02 * expected_area
    {
        return Err(stage2_silent(
            label,
            format!(
                "lens measures volume={volume:.12} area={area:.12} against analytic volume={expected_volume:.12} area={expected_area:.12}"
            ),
        ));
    }
    let step_path = std::path::Path::new("target").join(format!("roundtrip_{step_name}.step"));
    let step_text = std::fs::read_to_string(&step_path).map_err(|error| {
        stage2_fail_closed(
            label,
            format!(
                "could not read exported STEP {}: {error}",
                step_path.display()
            ),
        )
    })?;
    match audit_step_independent_orientation(&step_text) {
        Ok(report) => {
            if report.signed_volume <= 0.0 {
                return Err(stage2_silent(
                    label,
                    format!(
                        "independent STEP orientation audit returned non-positive volume {:.12}",
                        report.signed_volume
                    ),
                ));
            }
            if (report.signed_volume - expected_volume).abs() > 0.02 * expected_volume {
                return Err(stage2_silent(
                    label,
                    format!(
                        "independent STEP volume {:.12} disagrees with analytic {expected_volume:.12}",
                        report.signed_volume
                    ),
                ));
            }
        }
        Err(error) if error.is_unsupported() => {
            return Err(stage2_fail_closed(
                label,
                format!("independent STEP audit could not decode analytic lens: {error}"),
            ));
        }
        Err(error) => {
            return Err(stage2_silent(
                label,
                format!("independent STEP orientation audit rejected export: {error}"),
            ));
        }
    }
    Ok(())
}

fn verify_closed_void_output(
    label: &str,
    step_name: &str,
    solid: &Solid,
    expected_volume: f64,
    volume_tolerance: f64,
    mesh_tolerance: f64,
) -> Result<(), String> {
    if solid.boundaries().len() != 2
        || solid
            .boundaries()
            .iter()
            .any(|shell| shell.shell_condition() != ShellCondition::Closed)
    {
        return Err(stage2_silent(
            label,
            format!(
                "expected two closed shells, got {}",
                solid.boundaries().len()
            ),
        ));
    }
    let (volume, _) = require_si_and_pure_gwn(label, solid, mesh_tolerance)?;
    if (volume - expected_volume).abs() > volume_tolerance * expected_volume.abs().max(1.0) {
        return Err(stage2_silent(
            label,
            format!("closed-void volume {volume:.9} against {expected_volume:.9}"),
        ));
    }
    let reloaded = step_roundtrip_clean(step_name, solid)
        .map_err(|error| stage2_silent(label, format!("STEP round-trip failed: {error}")))?;
    if reloaded.boundaries().len() != 2 {
        return Err(stage2_silent(
            label,
            format!(
                "STEP reload produced {} shells, expected 2",
                reloaded.boundaries().len()
            ),
        ));
    }
    let (reloaded_volume, reloaded_area) =
        require_si_and_pure_gwn(&format!("{label} (STEP)"), &reloaded, mesh_tolerance)?;
    if (reloaded_volume - volume).abs() > 0.02 * volume.abs().max(1.0) || reloaded_area <= 0.0 {
        return Err(stage2_silent(
            label,
            format!("STEP reload measures differ: volume {reloaded_volume:.9} vs {volume:.9}"),
        ));
    }
    Ok(())
}

fn shell_closed_void_box_sphere_overflow() -> Result<(), String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let label = "stage2 shell_closed_void_box";
    let hollow = match shell_solid_closed_void(&block, 1.0) {
        Ok(solid) => solid,
        Err(error) => {
            return Err(stage2_fail_closed(
                label,
                format!("shell_solid_closed_void failed closed: {error}"),
            ));
        }
    };
    verify_closed_void_output(
        label,
        "stage2_shell_closed_void_box",
        &hollow,
        288.0,
        5.0e-3,
        0.02,
    )?;

    let sphere: Solid = primitive::sphere(Point3::origin(), 10.0);
    let sphere_wall = 2.0_f64;
    let label = "stage2 shell_closed_void_sphere";
    let hollow_sphere = match shell_solid_closed_void(&sphere, sphere_wall) {
        Ok(solid) => solid,
        Err(error) => {
            return Err(stage2_fail_closed(
                label,
                format!("shell_solid_closed_void failed closed: {error}"),
            ));
        }
    };
    let expected_sphere = 4.0 / 3.0 * PI * (10.0_f64.powi(3) - (10.0 - sphere_wall).powi(3));
    verify_closed_void_output(
        label,
        "stage2_shell_closed_void_sphere",
        &hollow_sphere,
        expected_sphere,
        1.0e-2,
        0.02,
    )?;

    let box_overflow = match shell_solid_closed_void(&block, 3.5) {
        Err(ShellError::WallTooThick) => Ok(()),
        Err(error) => Err(stage2_fail_closed(
            "stage2 shell_closed_void_box_overflow",
            format!("unexpected error {error}"),
        )),
        Ok(_) => Err(stage2_silent(
            "stage2 shell_closed_void_box_overflow",
            "overflowing wall thickness was accepted",
        )),
    };
    box_overflow?;
    match shell_solid_closed_void(&block, 0.0) {
        Err(ShellError::InvalidThickness) => Ok(()),
        Err(error) => Err(stage2_fail_closed(
            "stage2 shell_closed_void_zero_wall",
            format!("unexpected error {error}"),
        )),
        Ok(_) => Err(stage2_silent(
            "stage2 shell_closed_void_zero_wall",
            "zero wall thickness was accepted",
        )),
    }
}

fn fillet_corner_cube_corner_at_100() -> Result<Solid, String> {
    let solid = cuboid([0.0, 0.0, 0.0], [100.0, 100.0, 100.0]);
    let corner = Point3::new(100.0, 100.0, 100.0);
    let mut shell = solid.boundaries()[0].clone();
    let edges: Vec<Edge> = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            front.point().distance(corner) < 1.0e-9 || back.point().distance(corner) < 1.0e-9
        })
        .collect();
    if edges.len() != 3 {
        return Err(stage2_fail_closed(
            "stage2 offset_engine_filleted_corner",
            format!("expected 3 corner edges, found {}", edges.len()),
        ));
    }
    let options = FilletOptions::constant(5.0);
    fillet_edges_with_options(&mut shell, &edges, &options).map_err(|error| {
        stage2_fail_closed(
            "stage2 offset_engine_filleted_corner",
            format!("corner fillet failed: {error}"),
        )
    })?;
    Solid::try_new(vec![shell]).map_err(|error| {
        stage2_silent(
            "stage2 offset_engine_filleted_corner",
            format!("filleted cube is invalid: {error:?}"),
        )
    })
}

fn offset_engine_surface_and_vanished_fillet() -> Result<(), String> {
    let plane = Surface::Plane(Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    ));
    match offset_surface(&plane, 2.0) {
        Ok(OffsetSurface::Analytic(Surface::Plane(shifted))) => {
            if (shifted.origin().z - 2.0).abs() > 1.0e-9 {
                return Err(stage2_silent(
                    "stage2 offset_surface_plane",
                    format!("offset plane origin z={} expected 2", shifted.origin().z),
                ));
            }
        }
        Ok(other) => {
            return Err(stage2_silent(
                "stage2 offset_surface_plane",
                format!("expected analytic plane offset, got {other:?}"),
            ));
        }
        Err(error) => {
            return Err(stage2_fail_closed(
                "stage2 offset_surface_plane",
                format!("plane offset failed: {error}"),
            ));
        }
    }
    let sphere_surface =
        Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), 2.0)));
    if !matches!(
        offset_surface(&sphere_surface, -3.0),
        Ok(OffsetSurface::Vanished)
    ) {
        return Err(stage2_silent(
            "stage2 offset_surface_sphere_vanished",
            "sphere offset past its center did not vanish",
        ));
    }
    let cylinder_surface =
        Surface::RevolutionSurface(Processor::new(RevolutionSurface::by_revolution(
            Curve::Line(Line(Point3::new(2.0, 0.0, 1.0), Point3::new(2.0, 0.0, 0.0))),
            Point3::origin(),
            Vector3::unit_z(),
        )));
    if !matches!(
        offset_surface(&cylinder_surface, -1.0),
        Ok(OffsetSurface::Analytic(Surface::RevolutionSurface(_)))
    ) || !matches!(
        offset_surface(&cylinder_surface, -2.0),
        Ok(OffsetSurface::Vanished)
    ) {
        return Err(stage2_silent(
            "stage2 offset_surface_cylinder_variants",
            "cylinder offset analytic/vanishing contract failed",
        ));
    }

    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let top = planar_face_on_plane(&block, "stage2 three-open top", 2, 10.0)?;
    let front = planar_face_on_plane(&block, "stage2 three-open front", 1, 0.0)?;
    let left = planar_face_on_plane(&block, "stage2 three-open left", 0, 0.0)?;
    let three_open =
        match shell_solid_with_side(&block, &[top, front, left], 1.0, ShellSide::Inward) {
            Ok(solid) => solid,
            Err(error) => {
                return Err(stage2_fail_closed(
                    "stage2 offset_three_open_faces",
                    format!("three open faces shell failed: {error}"),
                ));
            }
        };
    verify_offset_output(
        "stage2 offset_three_open_faces",
        &three_open,
        20.0 * 20.0 * 10.0 - 19.0 * 19.0 * 9.0,
        1.0e-3,
        0.02,
    )?;

    let filleted = fillet_corner_cube_corner_at_100()?;
    let label = "stage2 offset_vanished_fillet_face";
    let offset = match offset_solid(&filleted, -6.0) {
        Ok(solid) => solid,
        Err(error) => {
            return Err(stage2_fail_closed(
                label,
                format!("vanished-fillet offset failed closed: {error}"),
            ));
        }
    };
    if offset.face_iter().count() != 6
        || !offset
            .face_iter()
            .all(|face| matches!(face.surface(), Surface::Plane(_)))
    {
        return Err(stage2_silent(
            label,
            format!(
                "vanished-fillet offset expected 6 planar faces, got {}",
                offset.face_iter().count()
            ),
        ));
    }
    verify_offset_output(label, &offset, 88.0_f64.powi(3), 5.0e-3, 0.05)
}

const SPLINE_BEZIER: [[[f64; 2]; 4]; 8] = [
    [
        [60.0, 0.0],
        [60.2990388147, 11.5622806966],
        [51.9793578748, 23.0940512294],
        [42.0, 30.0],
    ],
    [
        [42.0, 30.0],
        [29.684987912, 38.5222760477],
        [14.842493956, 40.0],
        [0.0, 40.0],
    ],
    [
        [0.0, 40.0],
        [-14.842493956, 40.0],
        [-29.684987912, 38.5222760477],
        [-42.0, 30.0],
    ],
    [
        [-42.0, 30.0],
        [-51.9793578748, 23.0940512294],
        [-60.2990388147, 11.5622806966],
        [-60.0, 0.0],
    ],
    [
        [-60.0, 0.0],
        [-59.715483974, -11.0007597434],
        [-51.6290549675, -22.0291381645],
        [-42.0, -28.0],
    ],
    [
        [-42.0, -28.0],
        [-29.6827803053, -35.6377606362],
        [-14.8413901526, -35.0],
        [0.0, -35.0],
    ],
    [
        [0.0, -35.0],
        [14.8413901526, -35.0],
        [29.6827803053, -35.6377606362],
        [42.0, -28.0],
    ],
    [
        [42.0, -28.0],
        [51.6290549675, -22.0291381645],
        [59.715483974, -11.0007597434],
        [60.0, 0.0],
    ],
];

pub(crate) fn spline_outline_solid(height: f64) -> Solid {
    let vertices: Vec<Vertex> = SPLINE_BEZIER
        .iter()
        .map(|segment| builder::vertex(Point3::new(segment[0][0], segment[0][1], 0.0)))
        .collect();
    let edges: Vec<Edge> = SPLINE_BEZIER
        .iter()
        .enumerate()
        .map(|(index, segment)| {
            let v0 = &vertices[index];
            let v1 = &vertices[(index + 1) % SPLINE_BEZIER.len()];
            let p1 = Point3::new(segment[1][0], segment[1][1], 0.0);
            let p2 = Point3::new(segment[2][0], segment[2][1], 0.0);
            builder::bezier(v0, v1, vec![p1, p2])
        })
        .collect();
    let wire: Wire = Wire::from(edges);
    profile::solid_from_planar_profile::<Curve, Surface>(vec![wire], Vector3::new(0.0, 0.0, height))
        .expect("spline outline extrusion")
}

fn draft_spline_faces_contract() -> Result<(), String> {
    let label = "stage2 draft_spline_faces";
    let height = 25.0_f64;
    let body = spline_outline_solid(height);
    let side_faces: Vec<_> = body
        .face_iter()
        .filter(|face| !matches!(face.surface(), Surface::Plane(_)))
        .map(|face| face.id())
        .collect();
    if side_faces.len() != 8 {
        return Err(stage2_fail_closed(
            label,
            format!("expected 8 spline side faces, found {}", side_faces.len()),
        ));
    }
    let neutral = Plane::new(
        Point3::origin(),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    );
    let angle = -3.0_f64.to_radians();
    let drafted = draft_faces(&body, &side_faces, Vector3::unit_z(), neutral, angle)
        .map_err(|error| stage2_fail_closed(label, format!("spline draft failed: {error}")))?;
    let (drafted_volume, area) = require_si_and_pure_gwn(label, &drafted, 0.05)?;
    let (original_volume, _) =
        mesh_volume_area(&body, 0.05).map_err(|error| stage2_silent(label, error))?;
    if !(drafted_volume > original_volume * 1.02
        && drafted_volume < original_volume * 1.2
        && area > 0.0)
    {
        return Err(stage2_silent(
            label,
            format!(
                "outward drafted volume {drafted_volume:.6} outside (1.02..1.2) x original {original_volume:.6}"
            ),
        ));
    }
    require_structural_solid(label, "stage2_draft_spline_faces", &drafted, 0.05)?;
    Ok(())
}

fn fillet_chained_two_stage_contract() -> Result<(), String> {
    let label = "stage2 fillet_chained_two_stage";
    let (lx, ly, lz) = (10.0_f64, 10.0_f64, 10.0_f64);
    let solid = cuboid([0.0, 0.0, 0.0], [lx, ly, lz]);
    let mut shell = solid.boundaries()[0].clone();
    let upright_edges: Vec<Edge> = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            let a = front.point();
            let b = back.point();
            (a.x - lx).abs() < 1.0e-9
                && (b.x - lx).abs() < 1.0e-9
                && (a.y - ly).abs() < 1.0e-9
                && (b.y - ly).abs() < 1.0e-9
        })
        .collect();
    if upright_edges.len() != 1 {
        return Err(stage2_fail_closed(
            label,
            format!("expected one upright edge, found {}", upright_edges.len()),
        ));
    }
    let first_options = FilletOptions::constant(1.3).with_allow_curve_approximation(true);
    fillet_edges_with_options(&mut shell, &upright_edges, &first_options).map_err(|error| {
        stage2_fail_closed(label, format!("first fillet stage failed: {error}"))
    })?;
    if shell.shell_condition() != ShellCondition::Closed {
        return Err(stage2_silent(
            label,
            "first fillet stage returned an open shell",
        ));
    }
    let first_solid = Solid::try_new(vec![shell.clone()]).map_err(|error| {
        stage2_silent(label, format!("first fillet solid is not valid: {error:?}"))
    })?;
    let (first_volume, _) =
        mesh_volume_area(&first_solid, 0.05).map_err(|error| stage2_silent(label, error))?;
    stage2_volume_audit(
        label,
        VolumeOperation::ConvexFillet {
            radius: 1.3,
            edge_length: lz,
        },
        lx * ly * lz,
        first_volume,
        first_solid.is_geometric_consistent(),
    )?;
    let top_edges: Vec<Edge> = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            (front.point().z - lz).abs() < 1.0e-5 && (back.point().z - lz).abs() < 1.0e-5
        })
        .collect();
    if top_edges.len() < 4 {
        return Err(stage2_fail_closed(
            label,
            format!(
                "expected at least 4 top-loop edges, found {}",
                top_edges.len()
            ),
        ));
    }
    let second_options = FilletOptions::constant(1.29)
        .with_allow_curve_approximation(true)
        .with_allow_vertex_blends(true);
    match fillet_edges_with_options(&mut shell, &top_edges, &second_options) {
        Ok(()) => {}
        Err(FilletError::UnsupportedGeometry { context, .. }) => {
            return Err(stage2_fail_closed(
                label,
                format!("chained top-loop fillet unsupported at {context}"),
            ));
        }
        Err(error) => {
            return Err(stage2_fail_closed(
                label,
                format!("chained top-loop fillet failed: {error}"),
            ));
        }
    }
    if shell.shell_condition() != ShellCondition::Closed {
        return Err(stage2_silent(
            label,
            "chained fillet returned an open shell",
        ));
    }
    let chained = Solid::try_new(vec![shell]).map_err(|error| {
        stage2_silent(
            label,
            format!("chained fillet is not a valid solid: {error:?}"),
        )
    })?;
    let (volume, _) =
        require_structural_solid(label, "stage2_fillet_chained_two_stage", &chained, 0.05)?;
    stage2_volume_audit(
        label,
        VolumeOperation::ConvexFillet {
            radius: 1.29,
            edge_length: 4.0 * lx,
        },
        first_volume,
        volume,
        chained.is_geometric_consistent(),
    )?;
    if !(volume > 0.0 && volume < lx * ly * lz) {
        return Err(stage2_silent(
            label,
            format!(
                "chained fillet volume {volume:.9} outside (0, {})",
                lx * ly * lz
            ),
        ));
    }
    Ok(())
}

pub(crate) fn rotated_square_wire(side: f64, z: f64, angle_rad: f64) -> Wire {
    let half = side * 0.5;
    let (sin, cos) = angle_rad.sin_cos();
    let base = [(-half, -half), (half, -half), (half, half), (-half, half)];
    let vertices: Vec<_> = base
        .into_iter()
        .map(|(x, y)| builder::vertex((x * cos - y * sin, x * sin + y * cos, z)))
        .collect();
    (0..4)
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % 4]))
        .collect()
}

fn loft_twisted_tower_contract() -> Result<(), String> {
    let side = 40.0_f64;
    let height = 100.0_f64;
    let twist = 45.0_f64.to_radians();
    let label = "stage2 loft_twisted_tower";
    let tower = loft_sections(
        &[
            LoftSection::Wire(rotated_square_wire(side, 0.0, 0.0)),
            LoftSection::Wire(rotated_square_wire(side, height, twist)),
        ],
        LoftOptions::default(),
    )
    .map_err(|error| stage2_fail_closed(label, format!("twisted loft failed: {error}")))?;
    if tower.face_iter().count() != 6 {
        return Err(stage2_silent(
            label,
            format!(
                "expected 6 faces on twisted tower, got {}",
                tower.face_iter().count()
            ),
        ));
    }
    let (volume, _) = require_si_and_pure_gwn(label, &tower, 0.02)?;
    let expected = twisted_prismatoid_volume(height, side, twist);
    stage2_loft_volume_audit(label, volume, expected, 0x4500_0001)?;

    let angles = [0.0_f64, 22.5, 45.0, 90.0];
    let heights = [0.0_f64, 30.0, 60.0, 100.0];
    let sections: Vec<LoftSection> = angles
        .iter()
        .zip(heights.iter())
        .map(|(&degrees, &z)| LoftSection::Wire(rotated_square_wire(side, z, degrees.to_radians())))
        .collect();
    let multi_label = "stage2 loft_multisection_twist";
    let multi = loft_sections(&sections, LoftOptions::default()).map_err(|error| {
        stage2_fail_closed(
            multi_label,
            format!("multi-section twist loft failed: {error}"),
        )
    })?;
    let (multi_volume, _) = require_si_and_pure_gwn(multi_label, &multi, 0.02)?;
    let expected_multi: f64 = angles
        .windows(2)
        .zip(heights.windows(2))
        .map(|(angle_pair, height_pair)| {
            let delta = (angle_pair[1] - angle_pair[0]).to_radians();
            let dz = height_pair[1] - height_pair[0];
            twisted_prismatoid_volume(dz, side, delta)
        })
        .sum();
    stage2_loft_volume_audit(multi_label, multi_volume, expected_multi, 0x4500_0002)?;
    Ok(())
}

fn sweep_twisted_scale_contract() -> Result<(), String> {
    let label = "stage2 sweep_twisted_scale";
    let profile = rect_wire_xy(2.0, 1.0);
    let vertices = builder::vertices([(0.0, 0.0, 0.0), (0.0, 0.0, 8.0)]);
    let path = Wire::from(vec![builder::line(&vertices[0], &vertices[1])]);
    let swept = sweep_profile_along_path(
        &profile,
        &path,
        SweepOptions {
            divisions: 24,
            twist: PI * 0.5,
            scale: 0.75,
            preserve_analytic: false,
            ..SweepOptions::default()
        },
    )
    .map_err(|error| stage2_fail_closed(label, format!("twisted scaled sweep failed: {error}")))?;
    let (volume, _) = require_si_and_pure_gwn(label, &swept, 0.05)?;
    let initial_area = 2.0 * 1.0;
    let upper_bound = initial_area * 8.0;
    if !(volume > 0.0 && volume < upper_bound) {
        return Err(stage2_silent(
            label,
            format!("twisted scaled sweep volume {volume:.6} outside (0, {upper_bound:.6})"),
        ));
    }
    Ok(())
}

fn direct_symmetric_hole_array() -> Result<(), String> {
    let label = "stage2 direct_symmetric_hole_array";
    let (length, width, thickness) = (40.0_f64, 24.0_f64, 4.0_f64);
    let radius = 1.25_f64;
    let x_centers = [8.0_f64, 16.0, 24.0, 32.0];
    let y_centers = [6.0_f64, 12.0, 18.0];
    let mut plate = cuboid([0.0, 0.0, 0.0], [length, width, thickness]);
    let mut count = 0usize;
    for x in x_centers {
        for y in y_centers {
            let hole = cylinder_along(
                Point3::new(x, y, -1.0),
                Vector3::unit_z(),
                radius,
                thickness + 2.0,
            );
            plate = truck_craft_solid::difference(&plate, &hole, 0.05)
                .map_err(|error| stage2_fail_closed(label, describe_error(&error)))?;
            count += 1;
        }
    }
    let hole_count = count as f64;
    let expected_volume =
        length * width * thickness - hole_count * PI * radius * radius * thickness;
    let expected_area = 2.0 * (length * width - hole_count * PI * radius * radius)
        + 2.0 * (length + width) * thickness
        + hole_count * 2.0 * PI * radius * thickness;
    require_analytic_solid(
        label,
        "stage2_direct_symmetric_hole_array",
        &plate,
        expected_volume,
        expected_area,
        5.0e-3,
        0.05,
    )?;
    stage2_peak_rss_budget(label, 400.0)
}

fn direct_symmetric_groove_pattern() -> Result<(), String> {
    let label = "stage2 direct_symmetric_groove_pattern";
    let (length, width, thickness) = (48.0_f64, 24.0_f64, 6.0_f64);
    let groove_width = 4.0_f64;
    let groove_depth = 2.0_f64;
    let mut plate = cuboid([0.0, 0.0, 0.0], [length, width, thickness]);
    for center in [9.0_f64, 19.0, 29.0, 39.0] {
        let cutter = cuboid(
            [center - 0.5 * groove_width, -0.5, thickness - groove_depth],
            [center + 0.5 * groove_width, width + 0.5, thickness + 1.0],
        );
        plate = truck_craft_solid::difference(&plate, &cutter, 0.05)
            .map_err(|error| stage2_fail_closed(label, describe_error(&error)))?;
    }
    let groove_count = 4.0_f64;
    let expected_volume =
        length * width * thickness - groove_count * groove_width * width * groove_depth;
    let expected_area = 2.0 * (length * width + length * thickness + width * thickness)
        + groove_count * 2.0 * groove_depth * (width - groove_width);
    require_analytic_solid(
        label,
        "stage2_direct_symmetric_groove_pattern",
        &plate,
        expected_volume,
        expected_area,
        1.0e-4,
        0.05,
    )?;
    stage2_peak_rss_budget(label, 400.0)
}

fn fillet_chamfer_valence_contract() -> Result<(), String> {
    suite_matrix::fillet_c1_vertex_blend_contract()
}

fn stage2_silent(label: &str, detail: impl std::fmt::Display) -> String {
    format!("[SILENT_WRONG_BOUNDARY] {label}: {detail}")
}

fn stage2_fail_closed(label: &str, detail: impl std::fmt::Display) -> String {
    format!("{label}: fail-closed: {detail}")
}

fn stage2_volume_audit(
    label: &str,
    operation: VolumeOperation,
    before_volume: f64,
    after_volume: f64,
    is_geometric_consistent: bool,
) -> Result<(), String> {
    let audit = audit_operation_volume_sign(
        operation,
        before_volume,
        after_volume,
        is_geometric_consistent,
    );
    if audit.passed {
        Ok(())
    } else {
        if let Some(repro) = audit.minimized_repro(label, 0x5354_4147_4532_0001) {
            record_minimized_repro(repro);
        }
        Err(audit
            .failure_message(label)
            .unwrap_or_else(|| stage2_silent(label, "operation volume sign audit failed")))
    }
}

fn stage2_loft_volume_audit(
    label: &str,
    measured_volume: f64,
    expected_volume: f64,
    seed: u64,
) -> Result<(), String> {
    let audit = audit_prismatoid_volume(measured_volume, expected_volume);
    if audit.passed {
        Ok(())
    } else {
        if let Some(repro) = audit.minimized_repro(label, seed) {
            record_minimized_repro(repro);
        }
        Err(audit.failure_message(label).unwrap_or_else(|| {
            stage2_silent(
                label,
                format!("twisted loft volume {measured_volume:.9} vs {expected_volume:.9}"),
            )
        }))
    }
}

fn stage2_step_name(label: &str) -> String {
    label
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect()
}

fn require_analytic_solid(
    label: &str,
    step_name: &str,
    solid: &Solid,
    expected_volume: f64,
    expected_area: f64,
    tolerance: f64,
    mesh_tolerance: f64,
) -> Result<(), String> {
    if solid.boundaries().is_empty()
        || solid.boundaries()[0].shell_condition() != ShellCondition::Closed
    {
        return Err(stage2_silent(label, "solid is not a single closed shell"));
    }
    require_watertight_and_si(label, solid, mesh_tolerance)
        .map_err(|error| stage2_silent(label, error))?;
    let reference = MeasurementReference {
        volume: Some(expected_volume),
        surface_area: Some(expected_area),
        centroid: None,
    };
    verify_step_reload_audit(label, step_name, solid, &reference, tolerance)
        .map_err(|error| stage2_silent(label, error))
}

pub(crate) fn mesh_volume_area(solid: &Solid, tolerance: f64) -> Result<(f64, f64), String> {
    let polygon = solid.triangulation(tolerance).to_polygon();
    let volume = polygon.volume();
    let positions = polygon.positions();
    let mut area = 0.0_f64;
    for triangle in polygon.faces().triangle_iter() {
        let a = positions[triangle[0].pos];
        let b = positions[triangle[1].pos];
        let c = positions[triangle[2].pos];
        area += 0.5 * (b - a).cross(c - a).magnitude();
    }
    if volume.is_finite() && area.is_finite() {
        Ok((volume, area))
    } else {
        Err("mesh volume or area is not finite".to_owned())
    }
}

fn require_structural_solid(
    label: &str,
    step_name: &str,
    solid: &Solid,
    mesh_tolerance: f64,
) -> Result<(f64, f64), String> {
    if solid.boundaries().is_empty()
        || solid.boundaries()[0].shell_condition() != ShellCondition::Closed
    {
        return Err(stage2_silent(label, "solid is not a single closed shell"));
    }
    require_watertight_and_si(label, solid, mesh_tolerance)
        .map_err(|error| stage2_silent(label, error))?;
    if !antipodal_is_clean(solid) {
        return Err(stage2_silent(label, "in-memory antipodal-gwn is not clean"));
    }
    let (volume, area) =
        mesh_volume_area(solid, mesh_tolerance).map_err(|error| stage2_silent(label, error))?;
    if !(volume > 0.0 && area > 0.0) {
        return Err(stage2_silent(
            label,
            format!("non-positive solid measures volume={volume:.9} area={area:.9}"),
        ));
    }
    let reloaded = step_roundtrip_clean(step_name, solid)
        .map_err(|error| stage2_silent(label, format!("STEP round-trip failed: {error}")))?;
    require_watertight_and_si(&format!("{label} (STEP)"), &reloaded, mesh_tolerance)
        .map_err(|error| stage2_silent(label, error))?;
    if !antipodal_is_clean(&reloaded) {
        return Err(stage2_silent(
            label,
            "STEP reload antipodal-gwn is not clean",
        ));
    }
    let (reloaded_volume, reloaded_area) =
        mesh_volume_area(&reloaded, mesh_tolerance).map_err(|error| stage2_silent(label, error))?;
    let volume_tolerance = (0.02 * volume.abs()).max(1.0e-5);
    let area_tolerance = (0.02 * area.abs()).max(1.0e-5);
    if !(reloaded_volume > 0.0
        && (reloaded_volume - volume).abs() <= volume_tolerance
        && (reloaded_area - area).abs() <= area_tolerance)
    {
        return Err(stage2_silent(
            label,
            format!(
                "STEP reload measures differ: volume {reloaded_volume:.9} vs {volume:.9}, area {reloaded_area:.9} vs {area:.9}"
            ),
        ));
    }
    Ok((volume, area))
}

pub(crate) fn unique_shell_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &Edge| known.id() == edge.id()) {
            edges.push(edge.clone());
        }
        edges
    })
}

fn edge_midpoint(edge: &Edge) -> Point3 {
    let curve = edge.oriented_curve();
    let (t0, t1) = curve.range_tuple();
    curve.evaluate(0.5 * (t0 + t1))
}

pub(crate) fn face_center(face: &Face) -> Point3 {
    let mut sum = Vector3::zero();
    let mut count = 0usize;
    for wire in face.boundaries() {
        for edge in wire.edge_iter() {
            sum += edge_midpoint(edge).to_vec();
            count += 1;
        }
    }
    Point3::from_vec(sum / count.max(1) as f64)
}

pub(crate) fn face_outward_normal(face: &Face) -> Option<Vector3> {
    match face_analytic_carrier(face)? {
        AnalyticSurfaceKind::Plane(plane) => {
            let mut normal = plane.normal().normalize();
            if !face.orientation() {
                normal = -normal;
            }
            Some(normal)
        }
        _ => None,
    }
}

fn exact_polyhedral_volume_area(solid: &Solid) -> Result<(f64, f64), String> {
    let mut volume6 = 0.0_f64;
    let mut area = 0.0_f64;
    for shell in solid.boundaries() {
        for face in shell.face_iter() {
            let Some(normal) = face_outward_normal(face) else {
                return Err("expected planar face for exact polyhedral measurement".to_owned());
            };
            let reference = face_center(face);
            for wire in face.boundaries() {
                let points: Vec<Point3> =
                    wire.edge_iter().map(|edge| edge.front().point()).collect();
                if points.len() < 3 {
                    continue;
                }
                let mut signed_area2 = Vector3::zero();
                let mut wire_volume6 = 0.0_f64;
                let count = points.len();
                for index in 0..count {
                    let a = points[index];
                    let b = points[(index + 1) % count];
                    signed_area2 += (a - reference).cross(b - reference);
                    wire_volume6 += a.to_vec().dot(b.to_vec().cross(reference.to_vec()));
                }
                if !face.orientation() {
                    signed_area2 = -signed_area2;
                    wire_volume6 = -wire_volume6;
                }
                area += 0.5 * signed_area2.dot(normal);
                volume6 += wire_volume6;
            }
        }
    }
    Ok((volume6 / 6.0, area))
}

pub(crate) fn indexed_polyhedron(points: &[Point3], face_indices: &[&[usize]]) -> Solid {
    let vertices = Vertex::from_points(points);
    let mut edge_map: BTreeMap<(usize, usize), Edge> = BTreeMap::new();
    let mut faces = Vec::with_capacity(face_indices.len());
    for indices in face_indices {
        let mut oriented = Vec::with_capacity(indices.len());
        for position in 0..indices.len() {
            let a = indices[position];
            let b = indices[(position + 1) % indices.len()];
            let key = (a.min(b), a.max(b));
            let edge = edge_map
                .entry(key)
                .or_insert_with(|| builder::line::<Curve>(&vertices[key.0], &vertices[key.1]));
            oriented.push(if a < b { edge.clone() } else { edge.inverse() });
        }
        let wire: Wire = oriented.into();
        let area_normal =
            indices
                .iter()
                .enumerate()
                .fold(Vector3::zero(), |sum, (position, &a)| {
                    let b = indices[(position + 1) % indices.len()];
                    sum + points[a].to_vec().cross(points[b].to_vec())
                });
        let mut plane = None;
        for window in indices.windows(3) {
            let candidate = Plane::new(points[window[0]], points[window[1]], points[window[2]]);
            if candidate.normal().magnitude() > 1.0e-9 {
                plane = Some(if candidate.normal().dot(area_normal) < 0.0 {
                    Plane::new(points[window[0]], points[window[2]], points[window[1]])
                } else {
                    candidate
                });
                break;
            }
        }
        let plane = plane.unwrap_or_else(|| Plane::new(points[0], points[1], points[2]));
        faces.push(Face::new(vec![wire], plane.into()));
    }
    Solid::new_unchecked(vec![faces.into()])
}

pub(crate) fn square_pyramid() -> Solid {
    let points = [
        Point3::new(-5.0, -5.0, 0.0),
        Point3::new(5.0, -5.0, 0.0),
        Point3::new(5.0, 5.0, 0.0),
        Point3::new(-5.0, 5.0, 0.0),
        Point3::new(0.0, 0.0, 10.0),
    ];
    indexed_polyhedron(
        &points,
        &[
            &[0, 3, 2, 1],
            &[0, 1, 4],
            &[1, 2, 4],
            &[2, 3, 4],
            &[3, 0, 4],
        ],
    )
}

pub(crate) fn l_shape_solid() -> Solid {
    let outline = [
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 10.0),
        (10.0, 10.0),
        (10.0, 20.0),
        (0.0, 20.0),
    ];
    let points: Vec<Point3> = [0.0_f64, 10.0]
        .into_iter()
        .flat_map(|z| outline.iter().map(move |(x, y)| Point3::new(*x, *y, z)))
        .collect();
    indexed_polyhedron(
        &points,
        &[
            &[5, 4, 3, 2, 1, 0],
            &[6, 7, 8, 9, 10, 11],
            &[0, 1, 7, 6],
            &[1, 2, 8, 7],
            &[2, 3, 9, 8],
            &[3, 4, 10, 9],
            &[4, 5, 11, 10],
            &[5, 0, 6, 11],
        ],
    )
}

fn box_top_front_edge(solid: &Solid, lx: f64, lz: f64) -> Result<Edge, String> {
    let target_a = Point3::new(0.0, 0.0, lz);
    let target_b = Point3::new(lx, 0.0, lz);
    unique_shell_edges(&solid.boundaries()[0])
        .into_iter()
        .find(|edge| {
            let (front, back) = edge.ends();
            let a = front.point();
            let b = back.point();
            (a.distance(target_a) < 1.0e-9 && b.distance(target_b) < 1.0e-9)
                || (a.distance(target_b) < 1.0e-9 && b.distance(target_a) < 1.0e-9)
        })
        .ok_or_else(|| stage2_fail_closed("box edge selection", "top-front edge not found"))
}

fn exact_planar_box_volume(lx: f64, ly: f64, lz: f64, d1: f64, d2: f64) -> f64 {
    lx * ly * lz - 0.5 * d1 * d2 * lx
}

fn exact_planar_box_area(lx: f64, ly: f64, lz: f64, d1: f64, d2: f64) -> f64 {
    let base = 2.0 * (lx * ly + ly * lz + lz * lx);
    base - (d1 + d2) * lx - d1 * d2 + d1.hypot(d2) * lx
}

fn chamfer_box_symmetric_two_distances() -> Result<(), String> {
    let (lx, ly, lz) = (10.0_f64, 8.0_f64, 6.0_f64);
    let theta = 30.0_f64.to_radians();
    let cases = [
        ("symmetric", ChamferSpec::Symmetric(1.5), 1.5, 1.5),
        (
            "two_distances",
            ChamferSpec::TwoDistances { d1: 1.0, d2: 2.0 },
            1.0,
            2.0,
        ),
        (
            "distance_angle",
            ChamferSpec::DistanceAngle {
                distance: 1.5,
                angle_rad: theta,
            },
            1.5,
            1.5 * theta.tan(),
        ),
    ];
    for (name, spec, d1, d2) in cases {
        let solid = cuboid([0.0, 0.0, 0.0], [lx, ly, lz]);
        let edge = box_top_front_edge(&solid, lx, lz)?;
        let label = format!("stage2 chamfer_box_{name}");
        let chamfered = chamfer_edges(&solid, &[edge], spec).map_err(|error| {
            stage2_fail_closed(&label, format!("chamfer_edges failed: {error}"))
        })?;
        require_analytic_solid(
            &label,
            &stage2_step_name(&label),
            &chamfered,
            exact_planar_box_volume(lx, ly, lz, d1, d2),
            exact_planar_box_area(lx, ly, lz, d1, d2),
            1.0e-4,
            0.02,
        )?;
        let (after_volume, _) =
            mesh_volume_area(&chamfered, 0.02).map_err(|error| stage2_silent(&label, error))?;
        stage2_volume_audit(
            &label,
            VolumeOperation::ConvexChamfer {
                distance: d1.max(d2),
                edge_length: lx,
            },
            lx * ly * lz,
            after_volume,
            chamfered.is_geometric_consistent(),
        )?;
    }
    let solid = cuboid([0.0, 0.0, 0.0], [lx, ly, lz]);
    let edge = box_top_front_edge(&solid, lx, lz)?;
    match chamfer_edges(&solid, &[edge], ChamferSpec::Symmetric(50.0)) {
        Err(FilletError::DegenerateEdge) => Ok(()),
        Err(error) => Err(stage2_fail_closed(
            "stage2 chamfer_box_overflow",
            format!("unexpected error: {error}"),
        )),
        Ok(_) => Err(stage2_silent(
            "stage2 chamfer_box_overflow",
            "oversized chamfer was accepted",
        )),
    }
}

fn chamfer_cone_sphere_rim_distance_angle() -> Result<(), String> {
    let radius = 5.0_f64;
    let label = "stage2 chamfer_cone_sphere_rim";
    let cone_profile = line_profile(&[Point3::origin(), Point3::new(3.0, 0.0, 4.0)]);
    let cone_solid: Solid =
        builder::revolve_analytic(&cone_profile, Point3::origin(), Vector3::unit_z(), TAU);
    let cone_shell = cone_solid.boundaries()[0].clone();
    let cone_face = cone_shell
        .face_iter()
        .find(|face| matches!(face.surface(), Surface::RevolutionSurface(_)))
        .cloned()
        .ok_or_else(|| stage2_fail_closed(label, "cone lateral face missing"))?;
    let cap_face = cone_shell
        .face_iter()
        .find(|face| matches!(face.surface(), Surface::Plane(_)))
        .ok_or_else(|| stage2_fail_closed(label, "cone ring cap face missing"))?;
    let ring_wire = cap_face.boundaries()[0].clone();
    let sphere_surface =
        Surface::SphericalSurface(Processor::new(Sphere::new(Point3::origin(), radius)));
    let sphere_face = Face::new_unchecked(vec![ring_wire], sphere_surface);
    let solid =
        Solid::try_new(vec![Shell::from(vec![cone_face, sphere_face])]).map_err(|error| {
            stage2_fail_closed(
                label,
                format!("cone-sphere B-Rep shell is invalid: {error:?}"),
            )
        })?;
    let rim_edges: Vec<Edge> = unique_shell_edges(&solid.boundaries()[0])
        .into_iter()
        .filter(|edge| {
            let midpoint = edge_midpoint(edge);
            let radius_from_origin =
                (midpoint.x * midpoint.x + midpoint.y * midpoint.y + midpoint.z * midpoint.z)
                    .sqrt();
            (radius_from_origin - radius).abs() < 1.0e-3 && midpoint.z > 3.7 && midpoint.z < 4.3
        })
        .collect();
    if rim_edges.is_empty() {
        return Err(stage2_silent(
            label,
            "cone-sphere solid has no rim edge to chamfer",
        ));
    }
    let distance = 2.0_f64;
    let theta = std::f64::consts::FRAC_PI_4;
    let sin_a = 3.0 / 5.0;
    let cos_a = 4.0 / 5.0;
    let s1 = radius - distance;
    let r1 = s1 * sin_a;
    let z1 = s1 * cos_a;
    let (sin_t, cos_t) = theta.sin_cos();
    let gr = sin_a * cos_t - cos_a * sin_t;
    let gz = cos_a * cos_t + sin_a * sin_t;
    let b = 2.0 * (r1 * gr + z1 * gz);
    let c = r1 * r1 + z1 * z1 - radius * radius;
    let u = (-b + (b * b - 4.0 * c).sqrt()) * 0.5;
    let r2 = r1 + u * gr;
    let z2 = z1 + u * gz;
    let v_cone = PI * r1 * r1 * z1 / 3.0;
    let v_chamfer = PI * (z2 - z1) * (r1 * r1 + r1 * r2 + r2 * r2) / 3.0;
    let h = radius - z2;
    let v_cap = PI * h * h * (3.0 * radius - h) / 3.0;
    let expected_volume = v_cone + v_chamfer + v_cap;
    let expected_area = PI * r1 * s1 + PI * (r1 + r2) * u + 2.0 * PI * radius * h;
    let chamfered = chamfer_edges(
        &solid,
        &rim_edges,
        ChamferSpec::DistanceAngle {
            distance,
            angle_rad: theta,
        },
    )
    .map_err(|error| stage2_fail_closed(label, format!("chamfer_edges failed: {error}")))?;
    if let Err(message) = require_analytic_solid(
        label,
        "stage2_chamfer_cone_sphere_rim",
        &chamfered,
        expected_volume,
        expected_area,
        2.0e-3,
        0.02,
    ) {
        let signature = FailureTriage::classify(&message, None).code();
        let recorded = if signature == FailureTriage::Unclassified.code() {
            FailureTriage::SilentWrongBoundary.code()
        } else {
            signature
        };
        record_minimized_repro(MinimizedRepro {
            parameter: format!(
                "{label}: distance={distance:.3} theta={theta:.6} rim_edges={}",
                rim_edges.len()
            ),
            seed: 0x2b_c0_5e,
            signature: recorded.to_owned(),
            steps: 1,
        });
        return Err(message);
    }
    let before_volume = PI * 3.0 * 3.0 * 4.0 / 3.0 + PI * 1.0 * 1.0 * (15.0 - 1.0) / 3.0;
    let (after_volume, _) =
        mesh_volume_area(&chamfered, 0.02).map_err(|error| stage2_silent(label, error))?;
    stage2_volume_audit(
        label,
        VolumeOperation::ConvexChamfer {
            distance,
            edge_length: 2.0 * PI * 3.0,
        },
        before_volume,
        after_volume,
        chamfered.is_geometric_consistent(),
    )
}

fn fillet_valence_4_pyramid_apex() -> Result<(), String> {
    let label = "stage2 fillet_valence_4_pyramid_apex";
    let solid = square_pyramid();
    let apex = Point3::new(0.0, 0.0, 10.0);
    let mut shell = solid.boundaries()[0].clone();
    let apex_edges: Vec<Edge> = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            (front.point().distance(apex) < 1.0e-9) || (back.point().distance(apex) < 1.0e-9)
        })
        .collect();
    if apex_edges.len() != 4 {
        return Err(stage2_fail_closed(
            label,
            format!("expected 4 apex edges, found {}", apex_edges.len()),
        ));
    }
    fillet_valence_n_vertex(&mut shell, &apex_edges, 0.8)
        .map_err(|error| stage2_fail_closed(label, format!("valence-N blend failed: {error}")))?;
    if shell.shell_condition() != ShellCondition::Closed || shell.len() < 13 {
        return Err(stage2_silent(
            label,
            format!(
                "expected closed shell with >=13 faces, got condition={:?} faces={}",
                shell.shell_condition(),
                shell.len()
            ),
        ));
    }
    let blended = Solid::try_new(vec![shell]).map_err(|error| {
        stage2_silent(
            label,
            format!("blended pyramid is not a valid solid: {error:?}"),
        )
    })?;
    let (volume, _) = require_structural_solid(
        label,
        "stage2_fillet_valence_4_pyramid_apex",
        &blended,
        0.05,
    )?;
    let original_volume = 10.0 * 10.0 * 10.0 / 3.0;
    stage2_volume_audit(
        label,
        VolumeOperation::ConvexFillet {
            radius: 0.8,
            edge_length: 4.0 * 125.0_f64.sqrt(),
        },
        original_volume,
        volume,
        blended.is_geometric_consistent(),
    )?;
    if !(volume > 0.0 && volume < original_volume) {
        return Err(stage2_silent(
            label,
            format!("blended volume {volume:.9} outside (0, {original_volume:.9})"),
        ));
    }
    Ok(())
}

fn fillet_mixed_convex_concave_corner_case() -> Result<(), String> {
    let label = "stage2 fillet_mixed_convex_concave_corner";
    let solid = l_shape_solid();
    let corner = Point3::new(10.0, 10.0, 10.0);
    let mut shell = solid.boundaries()[0].clone();
    let corner_edges: Vec<Edge> = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            front.point().distance(corner) < 1.0e-9 || back.point().distance(corner) < 1.0e-9
        })
        .collect();
    if corner_edges.len() != 3 {
        return Err(stage2_fail_closed(
            label,
            format!("expected 3 corner edges, found {}", corner_edges.len()),
        ));
    }
    let mut has_convex = false;
    let mut has_concave = false;
    let mut convex_edge_length = 0.0_f64;
    let mut concave_edge_length = 0.0_f64;
    for edge in &corner_edges {
        let convexity = classify_shell_edge_convexity(&shell, edge).map_err(|error| {
            stage2_fail_closed(
                label,
                format!("classify_shell_edge_convexity failed: {error}"),
            )
        })?;
        let (front, back) = edge.ends();
        let edge_length = front.point().distance(back.point());
        match convexity {
            EdgeConvexity::Convex => {
                has_convex = true;
                convex_edge_length += edge_length;
            }
            EdgeConvexity::Concave => {
                has_concave = true;
                concave_edge_length += edge_length;
            }
            EdgeConvexity::Smooth => {}
        }
    }
    if !(has_convex && has_concave) {
        return Err(stage2_silent(
            label,
            format!(
                "expected mixed convex/concave corner edges, got convex={has_convex} concave={has_concave}"
            ),
        ));
    }
    fillet_mixed_convex_concave_corner(&mut shell, &corner_edges, 1.0).map_err(|error| {
        stage2_fail_closed(label, format!("mixed convex-concave blend failed: {error}"))
    })?;
    if shell.shell_condition() != ShellCondition::Closed {
        return Err(stage2_silent(
            label,
            "mixed corner blend returned an open shell",
        ));
    }
    let blended = Solid::try_new(vec![shell]).map_err(|error| {
        stage2_silent(
            label,
            format!("blended L-shape is not a valid solid: {error:?}"),
        )
    })?;
    let (volume, _) = require_structural_solid(
        label,
        "stage2_fillet_mixed_convex_concave_corner",
        &blended,
        0.05,
    )?;
    stage2_volume_audit(
        label,
        VolumeOperation::MixedFillet {
            radius: 1.0,
            convex_edge_length,
            concave_edge_length,
        },
        3000.0,
        volume,
        blended.is_geometric_consistent(),
    )?;
    if !(volume > 0.0 && volume < 3000.0) {
        return Err(stage2_silent(
            label,
            format!("blended volume {volume:.9} outside (0, 3000)"),
        ));
    }
    Ok(())
}

fn fillet_edge_consumption_contract() -> Result<(), String> {
    if classify_consumption(2.0, 5.0) != ConsumptionStatus::Interior
        || classify_consumption(5.0, 5.0) != ConsumptionStatus::Consumed
        || classify_consumption(5.000_001, 5.0) != ConsumptionStatus::Consumed
        || classify_consumption(6.0, 5.0) != ConsumptionStatus::Overflow
    {
        return Err(stage2_fail_closed(
            "stage2 fillet_edge_consumption",
            "consumption status classification disagrees with the contract",
        ));
    }
    let label = "stage2 fillet_edge_consumption";
    let (lx, ly, lz) = (10.0_f64, 8.0_f64, 6.0_f64);
    let solid = cuboid([0.0, 0.0, 0.0], [lx, ly, lz]);
    let edge = box_top_front_edge(&solid, lx, lz)?;
    let mut shell = solid.boundaries()[0].clone();
    match fillet_with_edge_consumption(&mut shell, &edge, lz, Some(&FilletOptions::constant(lz))) {
        Err(error) => Err(stage2_fail_closed(
            label,
            format!("full-face consumed fillet at radius {lz} failed closed: {error}"),
        )),
        Ok(()) => {
            if shell.shell_condition() != ShellCondition::Closed {
                return Err(stage2_silent(
                    label,
                    "edge consumption returned an open shell",
                ));
            }
            let consumed = Solid::try_new(vec![shell]).map_err(|error| {
                stage2_silent(label, format!("consumed solid is invalid: {error:?}"))
            })?;
            let (volume, _) =
                require_structural_solid(label, "stage2_fillet_edge_consumption", &consumed, 0.05)?;
            stage2_volume_audit(
                label,
                VolumeOperation::ConvexFillet {
                    radius: lz,
                    edge_length: lx,
                },
                lx * ly * lz,
                volume,
                consumed.is_geometric_consistent(),
            )?;
            if !(volume > 0.0 && volume < lx * ly * lz) {
                return Err(stage2_silent(
                    label,
                    format!("consumed volume {volume:.9} outside (0, {})", lx * ly * lz),
                ));
            }
            Ok(())
        }
    }
}

pub(crate) fn rect_wire_xy(width: f64, height: f64) -> Wire {
    let hx = width * 0.5;
    let hy = height * 0.5;
    let vertices = builder::vertices([
        (-hx, -hy, 0.0),
        (hx, -hy, 0.0),
        (hx, hy, 0.0),
        (-hx, hy, 0.0),
    ]);
    Wire::from(vec![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
        builder::line(&vertices[2], &vertices[3]),
        builder::line(&vertices[3], &vertices[0]),
    ])
}

fn regular_ngon_wire(count: usize, radius: f64, z: f64) -> Wire {
    let vertices: Vec<_> = (0..count)
        .map(|index| {
            let angle = TAU * (index as f64 / count as f64);
            builder::vertex((radius * angle.cos(), radius * angle.sin(), z))
        })
        .collect();
    (0..count)
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % count]))
        .collect()
}

pub(crate) fn build_helix_wire(
    radius: f64,
    pitch: f64,
    turns: f64,
    samples: usize,
) -> (Wire, Vector3, f64) {
    let total_angle = TAU * turns;
    let total_height = pitch * turns;
    let points: Vec<Point3> = (0..=samples)
        .map(|index| {
            let ratio = index as f64 / samples as f64;
            let angle = total_angle * ratio;
            Point3::new(
                radius * angle.cos(),
                radius * angle.sin(),
                total_height * ratio,
            )
        })
        .collect();
    let degree = 3usize;
    let mut knots = Vec::with_capacity(points.len() + degree + 1);
    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    let interior = points.len().saturating_sub(degree + 1);
    for index in 1..=interior {
        knots.push(index as f64 / (interior + 1) as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    let bspline =
        BsplineCurve::try_new(KnotVector::from(knots), points).expect("valid helix B-spline");
    const NODE: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_3,
        0.339_981_043_584_856_3,
        0.861_136_311_594_052_6,
    ];
    const WEIGHT: [f64; 4] = [
        0.347_854_845_137_453_8,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_8,
    ];
    let segments = 256usize;
    let mut length = 0.0_f64;
    for segment in 0..segments {
        let a = segment as f64 / segments as f64;
        let b = (segment + 1) as f64 / segments as f64;
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        for (&node, &weight) in NODE.iter().zip(WEIGHT.iter()) {
            let parameter = mid + half * node;
            length += weight * bspline.der(parameter).magnitude();
        }
    }
    length *= 0.5 / segments as f64;
    let curve = Curve::BsplineCurve(bspline);
    let start = builder::vertex(curve.evaluate(0.0));
    let end = builder::vertex(curve.evaluate(1.0));
    let tangent = curve.der(0.0).normalize();
    let wire = Wire::from(vec![Edge::new_unchecked(&start, &end, curve)]);
    (wire, tangent, length)
}

pub(crate) fn circle_profile_wire(
    center: Point3,
    axis: Vector3,
    radius: f64,
    divisions: usize,
) -> Wire {
    let axis = axis.normalize();
    let seed = if axis.x.abs() < 0.8 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial = (seed - axis * seed.dot(axis)).normalize();
    let binormal = axis.cross(radial).normalize();
    let vertices: Vec<_> = (0..divisions)
        .map(|index| {
            let angle = TAU * (index as f64 / divisions as f64);
            builder::vertex(center + (radial * angle.cos() + binormal * angle.sin()) * radius)
        })
        .collect();
    (0..divisions)
        .map(|index| {
            let angle = TAU * ((index as f64 + 0.5) / divisions as f64);
            let midpoint = center + (radial * angle.cos() + binormal * angle.sin()) * radius;
            builder::circle_arc(
                &vertices[index],
                &vertices[(index + 1) % divisions],
                midpoint,
            )
        })
        .collect()
}

fn sweep_helix_and_corners() -> Result<(), String> {
    let r_major = 5.0_f64;
    let pitch = 4.0_f64;
    let turns = 2.0_f64;
    let r_pipe = 0.4_f64;
    let (path, start_tangent, length) = build_helix_wire(r_major, pitch, turns, 128);
    let profile = circle_profile_wire(Point3::new(r_major, 0.0, 0.0), start_tangent, r_pipe, 4);
    let label = "stage2 sweep_helix";
    let solid = sweep_profile_along_path(
        &profile,
        &path,
        SweepOptions {
            divisions: 96,
            preserve_analytic: false,
            ..SweepOptions::default()
        },
    )
    .map_err(|error| stage2_fail_closed(label, format!("helix sweep failed: {error}")))?;
    require_analytic_solid(
        label,
        "stage2_sweep_helix",
        &solid,
        PI * r_pipe * r_pipe * length,
        2.0 * PI * r_pipe * length + 2.0 * PI * r_pipe * r_pipe,
        5.0e-3,
        0.02,
    )?;

    let profile = rect_wire_xy(0.6, 0.6);
    let vertices = builder::vertices([(0.0, 0.0, 0.0), (0.0, 0.0, 4.0), (4.0, 0.0, 4.0)]);
    let corner_path = Wire::from(vec![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
    ]);
    for mode in [CornerMode::Miter, CornerMode::Round] {
        let label = format!("stage2 sweep_corner_{mode:?}");
        let solid = sweep_profile_along_path(
            &profile,
            &corner_path,
            SweepOptions {
                corner_mode: mode,
                preserve_analytic: true,
                round_radius: Some(1.0),
                ..SweepOptions::default()
            },
        )
        .map_err(|error| stage2_fail_closed(&label, format!("corner sweep failed: {error}")))?;
        require_structural_solid(&label, &stage2_step_name(&label), &solid, 0.02)?;
    }
    Ok(())
}

fn loft_corner_to_side() -> Result<(), String> {
    let square = regular_ngon_wire(4, 2.0, 0.0);
    let triangle = regular_ngon_wire(3, 1.5, 3.0);
    let apex = Point3::new(0.0, 0.0, 5.5);
    let label = "stage2 loft_multisection";
    let multi = loft_sections(
        &[
            LoftSection::Wire(square.clone()),
            LoftSection::Wire(triangle),
            LoftSection::Point(apex),
        ],
        LoftOptions::default(),
    )
    .map_err(|error| stage2_fail_closed(label, format!("multi-section loft failed: {error}")))?;
    let (volume, _) = require_structural_solid(label, "stage2_loft_multisection", &multi, 0.02)?;
    if volume <= 0.0 {
        return Err(stage2_silent(
            label,
            "multi-section loft has non-positive volume",
        ));
    }
    for (index, face) in multi.boundaries()[0].face_iter().enumerate() {
        let wires_ok = face.boundaries().iter().all(|wire| wire.len() >= 3);
        if !wires_ok {
            return Err(stage2_silent(
                label,
                format!("loft face {index} has a degenerate boundary wire"),
            ));
        }
    }
    let label = "stage2 loft_square_apex";
    let pyramid = loft_sections(
        &[
            LoftSection::Wire(square),
            LoftSection::Point(Point3::new(0.0, 0.0, 3.0)),
        ],
        LoftOptions::default(),
    )
    .map_err(|error| stage2_fail_closed(label, format!("square-to-apex loft failed: {error}")))?;
    require_analytic_solid(
        label,
        "stage2_loft_square_apex",
        &pyramid,
        8.0,
        8.0 + 4.0 * 22.0_f64.sqrt(),
        1.0e-3,
        0.01,
    )
}

fn sample_wire_points(wire: &Wire, steps: usize) -> Vec<Point3> {
    let mut points = Vec::new();
    for edge in wire.edge_iter() {
        let curve = edge.oriented_curve();
        let (start, end) = curve.range_tuple();
        for step in 0..steps {
            let parameter = start + (end - start) * step as f64 / steps as f64;
            points.push(curve.evaluate(parameter));
        }
    }
    points
}

fn curved_ngon_wire(count: usize, radius: f64, bump: f64) -> Wire {
    let vertices: Vec<_> = (0..count)
        .map(|index| {
            let angle = TAU * (index as f64 / count as f64);
            let z = if index % 2 == 0 { 0.0 } else { bump * 0.4 };
            builder::vertex((radius * angle.cos(), radius * angle.sin(), z))
        })
        .collect();
    (0..count)
        .map(|index| {
            let p0 = vertices[index].point();
            let p2 = vertices[(index + 1) % count].point();
            let mid = Point3::new(
                0.5 * (p0.x + p2.x),
                0.5 * (p0.y + p2.y),
                0.5 * (p0.z + p2.z) + bump * if index % 2 == 0 { 1.0 } else { -0.7 },
            );
            let knots = KnotVector::from(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
            let curve =
                BsplineCurve::try_new(knots, vec![p0, mid, p2]).expect("valid quadratic arc");
            Edge::new_unchecked(
                &vertices[index],
                &vertices[(index + 1) % count],
                Curve::BsplineCurve(curve),
            )
        })
        .collect()
}

fn fill_boundary_curved_345() -> Result<(), String> {
    for count in [3usize, 4, 5] {
        let wire = curved_ngon_wire(count, 2.0, 0.45);
        let label = format!("stage2 fill_boundary_{count}");
        let face = fill_boundary_wire(&wire)
            .map_err(|error| stage2_fail_closed(&label, format!("fill failed: {error}")))?;
        let surface = face.oriented_surface();
        let mut boundary_error = 0.0_f64;
        for point in sample_wire_points(&wire, 12) {
            let error = surface
                .search_nearest_parameter(point, None, 64)
                .or_else(|| surface.search_nearest_parameter(point, Some((0.5, 0.5)), 64))
                .map(|(u, v)| surface.evaluate(u, v).distance(point))
                .unwrap_or_else(|| {
                    let mut best = f64::INFINITY;
                    for step in 0..=64 {
                        let ratio = step as f64 / 64.0;
                        for (u, v) in [(ratio, 0.0), (1.0, ratio), (ratio, 1.0), (0.0, ratio)] {
                            let candidate = surface.evaluate(u, v);
                            if candidate.x.is_finite()
                                && candidate.y.is_finite()
                                && candidate.z.is_finite()
                            {
                                best = best.min(candidate.distance(point));
                            }
                        }
                    }
                    best
                });
            boundary_error = boundary_error.max(error);
        }
        if !(boundary_error.is_finite() && boundary_error < 1.0e-8) {
            return Err(stage2_silent(
                &label,
                format!("boundary C0 error {boundary_error:.3e} exceeds 1e-8"),
            ));
        }
        let mut area = 0.0_f64;
        const SAMPLES: usize = 16;
        let step = 1.0 / SAMPLES as f64;
        for iu in 0..SAMPLES {
            let u = (iu as f64 + 0.5) * step;
            for iv in 0..SAMPLES {
                let v = (iv as f64 + 0.5) * step;
                let du = surface.derivative_u(u, v);
                let dv = surface.derivative_v(u, v);
                area += du.cross(dv).magnitude() * step * step;
            }
        }
        if !(area.is_finite() && area > 1.0e-6) {
            return Err(stage2_silent(
                &label,
                format!("filled face area is not positive: {area:.3e}"),
            ));
        }
    }
    Ok(())
}

fn ellipse_perimeter(a: f64, b: f64) -> f64 {
    let samples = 512usize;
    let mut sum = 0.0_f64;
    for index in 0..samples {
        let theta = TAU * (index as f64 + 0.5) / samples as f64;
        let (sin, cos) = theta.sin_cos();
        sum += (a * a * sin * sin + b * b * cos * cos).sqrt();
    }
    sum * TAU / samples as f64
}

fn sweep_solid_linear_envelopes() -> Result<(), String> {
    let vertex = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let edge: Edge = builder::extrude(&vertex, Vector3::unit_x());
    let face: Face = builder::extrude(&edge, Vector3::unit_y());
    let unit_box: Solid = builder::extrude(&face, Vector3::unit_z());
    let label = "stage2 sweep_solid_linear_box";
    let swept = sweep_solid_linear(&unit_box, Vector3::new(3.0, 4.0, 5.0))
        .map_err(|error| stage2_fail_closed(label, format!("box sweep failed: {error}")))?;
    let (_, expected_area) =
        exact_polyhedral_volume_area(&swept).map_err(|error| stage2_silent(label, error))?;
    require_analytic_solid(
        label,
        "stage2_sweep_solid_linear_box",
        &swept,
        13.0,
        expected_area,
        1.0e-4,
        0.02,
    )?;

    let (radius, height) = (1.0_f64, 2.0_f64);
    let profile = line_profile(&[
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(radius, 0.0, 0.0),
        Point3::new(radius, 0.0, height),
        Point3::new(0.0, 0.0, height),
    ]);
    let drum: Solid = builder::revolve_analytic(&profile, Point3::origin(), Vector3::unit_z(), TAU);
    let displacement = Vector3::new(2.0, 0.0, 1.5);
    let label = "stage2 sweep_solid_linear_drum";
    let swept_drum = sweep_solid_linear(&drum, displacement)
        .map_err(|error| stage2_fail_closed(label, format!("drum sweep failed: {error}")))?;
    let (vx, vz) = (displacement.x.abs(), displacement.z.abs());
    let speed = (vx * vx + vz * vz).sqrt();
    let base_area = 2.0 * PI * radius * radius + 2.0 * PI * radius * height;
    let projection_perimeter = ellipse_perimeter(radius, radius * vz / speed.max(1.0e-12))
        + 2.0 * height * vx / speed.max(1.0e-12);
    let expected_area = base_area + speed * projection_perimeter;
    let expected_volume =
        PI * radius * radius * height + 2.0 * radius * height * vx + PI * radius * radius * vz;
    require_analytic_solid(
        label,
        "stage2_sweep_solid_linear_drum",
        &swept_drum,
        expected_volume,
        expected_area,
        5.0e-3,
        0.02,
    )
}

pub(crate) fn cylinder_along(origin: Point3, axis: Vector3, radius: f64, height: f64) -> Solid {
    let unit = axis.normalize();
    let reference = if unit.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial = reference.cross(unit).normalize();
    let rim: Wire = primitive::circle(origin + radial * radius, origin, unit, 4);
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, unit * height)
}

fn box_with_window_hole(outer: [f64; 6], window: [f64; 4]) -> Solid {
    let [x0, x1, y0, y1, z0, z1] = outer;
    let [wx0, wx1, wz0, wz1] = window;
    let v0 = builder::vertex(Point3::new(x0, y0, z0));
    let v1 = builder::vertex(Point3::new(x0, y0, z1));
    let v2 = builder::vertex(Point3::new(x1, y0, z1));
    let v3 = builder::vertex(Point3::new(x1, y0, z0));
    let outer_wire = Wire::from(vec![
        builder::line(&v0, &v1),
        builder::line(&v1, &v2),
        builder::line(&v2, &v3),
        builder::line(&v3, &v0),
    ]);
    let w0 = builder::vertex(Point3::new(wx0, y0, wz0));
    let w1 = builder::vertex(Point3::new(wx1, y0, wz0));
    let w2 = builder::vertex(Point3::new(wx1, y0, wz1));
    let w3 = builder::vertex(Point3::new(wx0, y0, wz1));
    let inner_wire = Wire::from(vec![
        builder::line(&w0, &w1),
        builder::line(&w1, &w2),
        builder::line(&w2, &w3),
        builder::line(&w3, &w0),
    ]);
    let base =
        builder::try_attach_plane(&[outer_wire, inner_wire]).expect("planar face with window");
    builder::extrude(&base, Vector3::new(0.0, y1 - y0, 0.0))
}

fn direct_delete_aslant_and_row_holes() -> Result<(), String> {
    let label = "stage2 direct_delete_aslant_hole";
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let axis = Vector3::new(0.25, 0.0, 1.0).normalize();
    let hole = cylinder_along(Point3::new(4.2, 4.0, -2.0), axis, 1.0, 12.0);
    let with_hole = truck_craft_solid::difference(&block, &hole, 0.05)
        .map_err(|error| stage2_fail_closed(label, describe_error(&error)))?;
    let hole_faces: Vec<_> = with_hole.boundaries()[0]
        .face_iter()
        .filter(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            )
        })
        .map(|face| face.id())
        .collect();
    if hole_faces.is_empty() {
        return Err(stage2_silent(
            label,
            "boolean cut produced no cylindrical hole faces",
        ));
    }
    let restored = delete_faces(&with_hole, &hole_faces)
        .map_err(|error| stage2_fail_closed(label, format!("delete_faces failed: {error}")))?;
    if restored.boundaries()[0].len() != 6 {
        return Err(stage2_silent(
            label,
            format!(
                "restored block has {} faces, expected 6",
                restored.boundaries()[0].len()
            ),
        ));
    }
    require_analytic_solid(
        label,
        "stage2_direct_delete_aslant_hole",
        &restored,
        480.0,
        2.0 * (10.0 * 8.0 + 10.0 * 6.0 + 8.0 * 6.0),
        1.0e-4,
        0.05,
    )?;

    let label = "stage2 direct_delete_row_holes";
    let mut plate = cuboid([0.0, 0.0, 0.0], [30.0, 8.0, 4.0]);
    let centers = [4.0_f64, 9.5, 15.0, 20.5, 26.0];
    let radius = 1.25_f64;
    for center in centers {
        let cylinder = cylinder_along(
            Point3::new(center, 4.0, -1.0),
            Vector3::unit_z(),
            radius,
            6.0,
        );
        plate = truck_craft_solid::difference(&plate, &cylinder, 0.05)
            .map_err(|error| stage2_fail_closed(label, describe_error(&error)))?;
    }
    let to_delete: Vec<_> = plate.boundaries()[0]
        .face_iter()
        .filter(|face| {
            let Some(AnalyticSurfaceKind::Cylindrical(cylinder)) = face_analytic_carrier(face)
            else {
                return false;
            };
            (cylinder.origin().x - 9.5).abs() < 0.2 || (cylinder.origin().x - 20.5).abs() < 0.2
        })
        .map(|face| face.id())
        .collect();
    if to_delete.is_empty() {
        return Err(stage2_silent(label, "expected faces for two middle holes"));
    }
    let edited = delete_faces(&plate, &to_delete)
        .map_err(|error| stage2_fail_closed(label, format!("delete_faces failed: {error}")))?;
    let mut remaining: Vec<i64> = edited.boundaries()[0]
        .face_iter()
        .filter_map(|face| match face_analytic_carrier(face) {
            Some(AnalyticSurfaceKind::Cylindrical(cylinder)) => {
                Some((cylinder.origin().x * 10.0).round() as i64)
            }
            _ => None,
        })
        .collect();
    remaining.sort_unstable();
    remaining.dedup();
    if remaining.len() != 3 {
        return Err(stage2_silent(
            label,
            format!("expected 3 remaining holes, found {remaining:?}"),
        ));
    }
    let expected_volume = 30.0 * 8.0 * 4.0 - 3.0 * PI * radius * radius * 4.0;
    let expected_area = 2.0 * (30.0 * 8.0 - 3.0 * PI * radius * radius)
        + 2.0 * (30.0 + 8.0) * 4.0
        + 3.0 * 2.0 * PI * radius * 4.0;
    require_analytic_solid(
        label,
        "stage2_direct_delete_row_holes",
        &edited,
        expected_volume,
        expected_area,
        5.0e-3,
        0.05,
    )
}

fn direct_push_pull_and_move_bore() -> Result<(), String> {
    let label = "stage2 direct_push_pull_window";
    let window_block = box_with_window_hole([0.0, 10.0, 0.0, 6.0, 0.0, 8.0], [3.0, 7.0, 2.0, 6.0]);
    let front_face = window_block.boundaries()[0]
        .face_iter()
        .find(|face| face.boundaries().len() == 2 && face_center(face).y > 5.5)
        .ok_or_else(|| stage2_silent(label, "front windowed face not found"))?
        .id();
    let pulled = push_pull_face(&window_block, front_face, 3.0)
        .map_err(|error| stage2_fail_closed(label, format!("push_pull_face failed: {error}")))?;
    require_analytic_solid(
        label,
        "stage2_direct_push_pull_window",
        &pulled,
        10.0 * 9.0 * 8.0 - 4.0 * 9.0 * 4.0,
        2.0 * (10.0 * 9.0 + 10.0 * 8.0 + 9.0 * 8.0) - 2.0 * 4.0 * 4.0 + 2.0 * (4.0 + 4.0) * 9.0,
        1.0e-4,
        0.05,
    )?;

    let label = "stage2 direct_move_bore_through_rim";
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 5.0]);
    let radius = 1.5_f64;
    let cylinder = cylinder_along(Point3::new(5.0, 4.0, -1.0), Vector3::unit_z(), radius, 7.0);
    let with_bore = truck_craft_solid::difference(&block, &cylinder, 0.05)
        .map_err(|error| stage2_fail_closed(label, describe_error(&error)))?;
    let bore_faces: Vec<_> = with_bore.boundaries()[0]
        .face_iter()
        .filter(|face| {
            matches!(
                face_analytic_carrier(face),
                Some(AnalyticSurfaceKind::Cylindrical(_))
            )
        })
        .map(|face| face.id())
        .collect();
    if bore_faces.is_empty() {
        return Err(stage2_silent(
            label,
            "bore cut produced no cylindrical faces",
        ));
    }
    let notched = move_faces(&with_bore, &bore_faces, Vector3::new(5.0, 0.0, 0.0))
        .map_err(|error| stage2_fail_closed(label, format!("move_faces failed: {error}")))?;
    let expected_volume = 10.0 * 8.0 * 5.0 - 0.5 * PI * radius * radius * 5.0;
    let expected_area = 2.0 * (10.0 * 8.0 + 10.0 * 5.0 + 8.0 * 5.0) - PI * radius * radius
        + PI * radius * 5.0
        - 2.0 * radius * 5.0;
    require_analytic_solid(
        label,
        "stage2_direct_move_bore_through_rim",
        &notched,
        expected_volume,
        expected_area,
        5.0e-3,
        0.05,
    )
}

fn direct_draft_faces_full_and_partial() -> Result<(), String> {
    let (width, depth, height) = (10.0_f64, 8.0_f64, 6.0_f64);
    let neutral_z = 2.0_f64;
    let angle = 5.0_f64.to_radians();
    let tan_angle = angle.tan();
    let block = cuboid([0.0, 0.0, 0.0], [width, depth, height]);
    let neutral = Plane::new(
        Point3::new(0.0, 0.0, neutral_z),
        Point3::new(1.0, 0.0, neutral_z),
        Point3::new(0.0, 1.0, neutral_z),
    );
    let side_faces: Vec<_> = block.boundaries()[0]
        .face_iter()
        .filter(|face| face_outward_normal(face).is_some_and(|normal| normal.z.abs() < 0.1))
        .map(|face| face.id())
        .collect();
    if side_faces.len() != 4 {
        return Err(stage2_fail_closed(
            "stage2 draft_faces_four_sides",
            format!("expected 4 side faces, found {}", side_faces.len()),
        ));
    }
    let dx_bottom = neutral_z * tan_angle;
    let dx_top = -(height - neutral_z) * tan_angle;
    let w_bottom = width + 2.0 * dx_bottom;
    let d_bottom = depth + 2.0 * dx_bottom;
    let w_top = width + 2.0 * dx_top;
    let d_top = depth + 2.0 * dx_top;
    let expected_volume = (height / 6.0)
        * (2.0 * w_bottom * d_bottom + w_bottom * d_top + w_top * d_bottom + 2.0 * w_top * d_top);
    let slant = height / angle.cos();
    let expected_area = w_bottom * d_bottom
        + w_top * d_top
        + 0.5 * (w_bottom + w_top) * slant
        + 0.5 * (w_bottom + w_top) * slant
        + 0.5 * (d_bottom + d_top) * slant
        + 0.5 * (d_bottom + d_top) * slant;
    let label = "stage2 direct_draft_four_sides";
    let drafted4 = draft_faces(&block, &side_faces, Vector3::unit_z(), neutral, angle)
        .map_err(|error| stage2_fail_closed(label, format!("draft_faces failed: {error}")))?;
    require_analytic_solid(
        label,
        "stage2_direct_draft_four_sides",
        &drafted4,
        expected_volume,
        expected_area,
        1.0e-4,
        0.05,
    )?;

    let x_faces: Vec<_> = block.boundaries()[0]
        .face_iter()
        .filter(|face| face_outward_normal(face).is_some_and(|normal| normal.x.abs() > 0.9))
        .map(|face| face.id())
        .collect();
    if x_faces.len() != 2 {
        return Err(stage2_fail_closed(
            "stage2 direct_draft_two_sides",
            format!("expected 2 X-facing side faces, found {}", x_faces.len()),
        ));
    }
    let label = "stage2 direct_draft_two_sides";
    let drafted2 = draft_faces(&block, &x_faces, Vector3::unit_z(), neutral, angle)
        .map_err(|error| stage2_fail_closed(label, format!("draft_faces failed: {error}")))?;
    let expected_volume2 = 0.5 * (w_bottom + w_top) * depth * height;
    let expected_area2 = (w_bottom + w_top) * depth
        + 0.5 * (w_bottom + w_top) * height
        + 0.5 * (w_bottom + w_top) * height
        + depth * slant
        + depth * slant;
    require_analytic_solid(
        label,
        "stage2_direct_draft_two_sides",
        &drafted2,
        expected_volume2,
        expected_area2,
        1.0e-4,
        0.05,
    )
}

fn solid_parity_signature(solid: &Solid, tolerance: f64) -> Result<Vec<u64>, String> {
    let (volume, area) = mesh_volume_area(solid, tolerance)?;
    Ok(vec![
        solid.boundaries().len() as u64,
        solid.face_iter().count() as u64,
        volume.to_bits(),
        area.to_bits(),
    ])
}

#[cfg(not(target_arch = "wasm32"))]
fn stage2_pool_run<T: Send>(
    threads: usize,
    label: &str,
    task: impl FnOnce() -> Result<T, String> + Send,
) -> Result<T, String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| stage2_fail_closed(label, format!("pool build failed: {error}")))?;
    pool.install(task)
}

#[cfg(target_arch = "wasm32")]
fn stage2_pool_run<T>(
    _threads: usize,
    _label: &str,
    task: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    task()
}

fn compare_parallel_signatures<F>(label: &str, run: F) -> Result<(), String>
where
    F: Fn() -> Result<Vec<u64>, String> + Sync,
{
    let single = stage2_pool_run(1, label, &run)?;
    let parallel = stage2_pool_run(4, label, &run)?;
    if single != parallel {
        return Err(stage2_silent(
            label,
            format!("1-thread and 4-thread signatures differ: {single:?} vs {parallel:?}"),
        ));
    }
    Ok(())
}

fn parity_chamfer() -> Result<Vec<u64>, String> {
    let (lx, lz) = (12.0_f64, 8.0_f64);
    let solid = cuboid([0.0, 0.0, 0.0], [lx, 10.0, lz]);
    let edge = box_top_front_edge(&solid, lx, lz)?;
    let chamfered = chamfer_edges(
        &solid,
        &[edge],
        ChamferSpec::TwoDistances { d1: 1.25, d2: 2.5 },
    )
    .map_err(|error| stage2_fail_closed("stage2 parity chamfer", error))?;
    solid_parity_signature(&chamfered, 0.05)
}

fn parity_valence() -> Result<Vec<u64>, String> {
    let solid = square_pyramid();
    let apex = Point3::new(0.0, 0.0, 10.0);
    let mut shell = solid.boundaries()[0].clone();
    let edges: Vec<Edge> = unique_shell_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (front, back) = edge.ends();
            front.point().distance(apex) < 1.0e-9 || back.point().distance(apex) < 1.0e-9
        })
        .collect();
    fillet_valence_n_vertex(&mut shell, &edges, 0.8)
        .map_err(|error| stage2_fail_closed("stage2 parity valence", error))?;
    let solid = Solid::try_new(vec![shell])
        .map_err(|error| stage2_fail_closed("stage2 parity valence", format!("{error:?}")))?;
    solid_parity_signature(&solid, 0.05)
}

fn parity_sweep_corner() -> Result<Vec<u64>, String> {
    let profile = rect_wire_xy(0.6, 0.6);
    let vertices = builder::vertices([(0.0, 0.0, 0.0), (0.0, 0.0, 3.0), (3.0, 0.0, 3.0)]);
    let path = Wire::from(vec![
        builder::line(&vertices[0], &vertices[1]),
        builder::line(&vertices[1], &vertices[2]),
    ]);
    let solid = sweep_profile_along_path(
        &profile,
        &path,
        SweepOptions {
            corner_mode: CornerMode::Round,
            preserve_analytic: true,
            round_radius: Some(0.75),
            ..SweepOptions::default()
        },
    )
    .map_err(|error| stage2_fail_closed("stage2 parity sweep", error))?;
    solid_parity_signature(&solid, 0.02)
}

fn parity_loft() -> Result<Vec<u64>, String> {
    let square = regular_ngon_wire(4, 1.5, 0.0);
    let solid = loft_sections(
        &[
            LoftSection::Wire(square),
            LoftSection::Point(Point3::new(0.0, 0.0, 2.5)),
        ],
        LoftOptions::default(),
    )
    .map_err(|error| stage2_fail_closed("stage2 parity loft", error))?;
    solid_parity_signature(&solid, 0.02)
}

fn parity_sweep_linear() -> Result<Vec<u64>, String> {
    let vertex = builder::vertex(Point3::origin());
    let edge: Edge = builder::extrude(&vertex, Vector3::unit_x());
    let face: Face = builder::extrude(&edge, Vector3::unit_y());
    let solid: Solid = builder::extrude(&face, Vector3::unit_z());
    let swept = sweep_solid_linear(&solid, Vector3::new(3.0, 4.0, 5.0))
        .map_err(|error| stage2_fail_closed("stage2 parity sweep_solid", error))?;
    solid_parity_signature(&swept, 0.02)
}

fn parity_draft() -> Result<Vec<u64>, String> {
    let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
    let side_faces: Vec<_> = block.boundaries()[0]
        .face_iter()
        .filter(|face| face_outward_normal(face).is_some_and(|normal| normal.z.abs() < 0.1))
        .map(|face| face.id())
        .collect();
    let neutral = Plane::new(
        Point3::new(0.0, 0.0, 2.0),
        Point3::new(1.0, 0.0, 2.0),
        Point3::new(0.0, 1.0, 2.0),
    );
    let drafted = draft_faces(&block, &side_faces, Vector3::unit_z(), neutral, 0.1)
        .map_err(|error| stage2_fail_closed("stage2 parity draft", error))?;
    solid_parity_signature(&drafted, 0.05)
}

type Stage2ParityTask = fn() -> Result<Vec<u64>, String>;

fn fillet_direct_parallel_bit_exact() -> Result<(), String> {
    let checks: [(&str, Stage2ParityTask); 6] = [
        ("stage2 parity chamfer", parity_chamfer),
        ("stage2 parity valence", parity_valence),
        ("stage2 parity sweep_corner", parity_sweep_corner),
        ("stage2 parity loft", parity_loft),
        ("stage2 parity sweep_linear", parity_sweep_linear),
        ("stage2 parity draft", parity_draft),
    ];
    for (label, task) in checks {
        compare_parallel_signatures(label, task)?;
    }
    Ok(())
}

//! Suite Stage2: specification-first contracts for the Stage 2 operators.
//!
//! Cases use only the public `truck-craft` API. A missing operator or refused
//! operation is reported as an explicit fail-closed failure; an accepted result
//! that violates the volume, face-count, watertightness, self-intersection, GWN,
//! or STEP round-trip contract is reported with a silent-wrong signature.

use super::super::check::{
    antipodal_is_clean, assert_valid_solid, cuboid, cylinder_z, describe_error,
    require_watertight_and_si, step_roundtrip_clean, verify_step_reload_audit,
};
use super::suite_h::planar_face_on_plane;
use super::suite_matrix;
use crate::{BenchCase, Suite};
use std::f64::consts::PI;
use std::result::Result;
use truck_craft_geometry::prelude::TryIntoAnalyticSurfaceKind;
use truck_craft_modeling::*;
use truck_craft_solid::{
    OffsetError, OffsetSide, ShellError, ShellSide, offset_solid, shell_solid_with_side,
    thicken_surface,
};
use truck_craft_topology::shell::ShellCondition;
use truck_craft_verify::MeasurementReference;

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

fn fillet_chamfer_valence_contract() -> Result<(), String> {
    suite_matrix::fillet_c1_vertex_blend_contract()
}

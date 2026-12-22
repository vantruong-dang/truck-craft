//! Independent audits for the Phase D.2B `shell_solid` cases.
//!
//! Splits a shelled solid into its preserved outer faces and its newly
//! created inner offset faces so [`audit_wall_thickness`] can measure the real
//! wall distribution against the requested target thickness.

use std::path::PathBuf;
use std::result::Result;

use truck_craft_geometry::prelude::ParametricSurface;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::FaceId;
use truck_craft_verify::{
    TriangleMesh, WallThicknessReport, antipodal_winding_report, audit_wall_thickness,
    self_intersection_count, shared_edge_watertightness, weld_triangle_mesh,
};

use crate::check::{PhaseKind, audit_solid, audit_vertex_blend, time_phase, triangle_mesh};

/// Complete independent audit of one shelled solid.
pub struct ShellingAudit {
    /// Tessellated volume of the shelled solid.
    pub volume: f64,
    /// Number of faces in the shelled solid.
    pub faces: usize,
    /// Whether the shelled B-Rep is geometrically consistent.
    pub geometrically_consistent: bool,
    /// Antipodal GWN consistency flag.
    pub gwn_consistent: bool,
    /// Antipodal flipped probe count.
    pub gwn_flipped: usize,
    /// Antipodal open-shell probe count.
    pub gwn_open: usize,
    /// Antipodal nested-shell probe count.
    pub gwn_nested: usize,
    /// Shared-edge watertightness flag.
    pub watertight: bool,
    /// Non-adjacent triangle intersections.
    pub self_intersections: usize,
    /// Measured wall thickness distribution.
    pub wall: WallThicknessReport,
    /// Triangles in the extracted outer mesh.
    pub outer_triangles: usize,
    /// Triangles in the extracted inner mesh.
    pub inner_triangles: usize,
    /// Full shared-edge watertightness report.
    pub watertightness: truck_craft_verify::WatertightnessReport,
    /// Antipodal GWN maximum integer defect.
    pub winding_integer_defect: f64,
    /// Antipodal GWN maximum pair-jump defect.
    pub winding_pair_jump_defect: f64,
}

/// Result of exporting, re-importing and re-auditing one shelled solid.
pub struct StepRoundtrip {
    /// Path written under `target/roundtrip_*.step`.
    pub path: PathBuf,
    /// Re-imported tessellated volume.
    pub volume: f64,
    /// Relative volume delta from the in-memory solid.
    pub relative_volume_delta: f64,
    /// Re-imported antipodal GWN consistency.
    pub gwn_consistent: bool,
    /// Re-imported shared-edge watertightness.
    pub watertight: bool,
    /// Re-imported self-intersection count.
    pub self_intersections: usize,
}

/// Selects the highest-Z face (largest vertex count on ties) for use as the
/// open face of a shelling operation.
pub fn top_open_face(solid: &Solid, z_threshold: f64) -> Result<FaceId<Surface>, String> {
    solid
        .face_iter()
        .filter(|face| {
            face.vertex_iter()
                .all(|vertex| vertex.point().z > z_threshold)
        })
        .max_by_key(|face| face.vertex_iter().count())
        .map(|face| face.id())
        .ok_or_else(|| "no face lies entirely above the open-face threshold".to_owned())
}

fn append_sampled_surface(
    surface: &Surface,
    vertices: &mut Vec<[f64; 3]>,
    triangles: &mut Vec<[usize; 3]>,
) -> Result<(), String> {
    const STEPS: usize = 64;
    let (u_range, v_range) = surface.try_range_tuple();
    let ((u0, u1), (v0, v1)) = match (u_range, v_range) {
        (Some(u_range), Some(v_range)) => (u_range, v_range),
        _ => return Err("curved shelling face has an unbounded parameter range".to_owned()),
    };
    let offset = vertices.len();
    for i in 0..=STEPS {
        let u = u0 + (u1 - u0) * i as f64 / STEPS as f64;
        for j in 0..=STEPS {
            let v = v0 + (v1 - v0) * j as f64 / STEPS as f64;
            let point = surface.evaluate(u, v);
            vertices.push([point.x, point.y, point.z]);
        }
    }
    let row = STEPS + 1;
    for i in 0..STEPS {
        for j in 0..STEPS {
            let a = offset + i * row + j;
            let b = offset + i * row + j + 1;
            let c = offset + (i + 1) * row + j + 1;
            let d = offset + (i + 1) * row + j;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Ok(())
}

fn faces_triangle_mesh(faces: &[Face], tolerance: f64) -> Result<TriangleMesh, String> {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for face in faces {
        let sub: Shell = vec![face.clone()].into();
        let meshed = sub.robust_triangulation(tolerance);
        let polygon = meshed
            .face_iter()
            .next()
            .and_then(|face| face.surface())
            .ok_or_else(|| "shelling face tessellated to no polygon".to_owned())?;
        let kernel_triangles = polygon.faces().triangle_iter().count();
        let curved_patch = matches!(
            face.surface(),
            Surface::BsplineSurface(_) | Surface::NurbsSurface(_)
        );
        if curved_patch && kernel_triangles < 32 {
            // The mesher emits only boundary triangles for some B-spline/NURBS
            // faces; sample the carrier directly so wall distances follow the
            // curved surface instead of a flat hull.
            append_sampled_surface(&face.surface(), &mut vertices, &mut triangles)?;
            continue;
        }
        let offset = vertices.len();
        vertices.extend(
            polygon
                .positions()
                .iter()
                .map(|point| [point.x, point.y, point.z]),
        );
        triangles.extend(
            polygon
                .faces()
                .triangle_iter()
                .map(|triangle| triangle.map(|vertex| vertex.pos + offset)),
        );
    }
    if triangles.is_empty() {
        return Err("shelling face selection tessellated to no triangles".to_owned());
    }
    Ok(TriangleMesh {
        vertices,
        triangles,
    })
}

/// Splits a shelled solid into its preserved outer faces and inner offset
/// faces.
///
/// Outer kept faces retain the original face ids. Rim faces lie on the open
/// face's carrier and reuse at least one original boundary edge. Every other
/// face belongs to the inner offset shell.
pub fn split_shelled_meshes(
    source: &Solid,
    shelled: &Solid,
    tolerance: f64,
) -> Result<(TriangleMesh, TriangleMesh), String> {
    let source_shell = source
        .boundaries()
        .first()
        .ok_or_else(|| "shelling source has no boundary shell".to_owned())?;
    let source_face_ids: Vec<_> = source_shell.face_iter().map(|face| face.id()).collect();
    let source_edge_ids: Vec<_> = source_shell.edge_iter().map(|edge| edge.id()).collect();
    let shell = shelled
        .boundaries()
        .first()
        .ok_or_else(|| "shelled solid has no boundary shell".to_owned())?;
    let mut outer_faces = Vec::new();
    let mut inner_faces = Vec::new();
    for face in shell.face_iter() {
        if source_face_ids.contains(&face.id()) {
            outer_faces.push(face.clone());
        } else if !face
            .edge_iter()
            .any(|edge| source_edge_ids.contains(&edge.id()))
        {
            inner_faces.push(face.clone());
        }
    }
    if outer_faces.is_empty() || inner_faces.is_empty() {
        return Err(format!(
            "shelled solid split found {} outer and {} inner faces",
            outer_faces.len(),
            inner_faces.len()
        ));
    }
    Ok((
        faces_triangle_mesh(&outer_faces, tolerance)?,
        faces_triangle_mesh(&inner_faces, tolerance)?,
    ))
}

/// Thresholds and tessellation settings for [`audit_shelled`].
#[derive(Clone, Copy, Debug)]
pub struct ShellingAuditOptions {
    /// Requested wall thickness.
    pub target_thickness: f64,
    /// Minimum allowed measured wall thickness.
    pub min_allowed: f64,
    /// Chord tolerance used by the TCB/GWN/watertightness audit.
    pub mesh_tolerance: f64,
    /// Chord tolerance used to extract the outer and inner wall meshes.
    pub wall_tolerance: f64,
    /// Maximum number of inner triangles sampled for wall thickness.
    pub max_samples: usize,
}

/// Runs the TCB, GWN, watertightness, self-intersection and wall-thickness
/// audit on one shelled body.
pub fn audit_shelled(
    label: &str,
    source: &Solid,
    shelled: &Solid,
    options: &ShellingAuditOptions,
) -> Result<ShellingAudit, String> {
    let solid_audit = audit_solid(label, shelled, options.mesh_tolerance)?;
    let raw_mesh = triangle_mesh(shelled, options.mesh_tolerance);
    let mesh = weld_triangle_mesh(&raw_mesh, options.mesh_tolerance * 0.05);
    let winding = time_phase(PhaseKind::Gwn, || antipodal_winding_report(&mesh, 0.0, 256));
    let watertightness = shared_edge_watertightness(&mesh, options.mesh_tolerance);
    let intersections = self_intersection_count(&mesh, options.mesh_tolerance);
    let (outer_mesh, inner_mesh) = split_shelled_meshes(source, shelled, options.wall_tolerance)?;
    let wall = audit_wall_thickness(
        &outer_mesh,
        &inner_mesh,
        options.target_thickness,
        options.min_allowed,
        options.max_samples,
    );
    Ok(ShellingAudit {
        volume: solid_audit.volume,
        faces: shelled.face_iter().count(),
        geometrically_consistent: solid_audit.geometrically_consistent,
        gwn_consistent: winding.is_consistent(0.05),
        gwn_flipped: winding.flipped_samples,
        gwn_open: winding.open_samples,
        gwn_nested: winding.nested_samples,
        watertight: watertightness.is_watertight(),
        self_intersections: intersections,
        wall,
        outer_triangles: outer_mesh.triangles.len(),
        inner_triangles: inner_mesh.triangles.len(),
        watertightness,
        winding_integer_defect: winding.max_integer_defect,
        winding_pair_jump_defect: winding.max_pair_jump_defect,
    })
}

/// Writes the STEP file used by the external oracles, re-imports it without
/// healing, and audits the reloaded solid.
pub fn step_roundtrip(
    label: &str,
    oracle_name: &str,
    solid: &Solid,
    volume: f64,
    tolerance: f64,
) -> Result<StepRoundtrip, String> {
    let path = crate::cases::suite_g::write_step(oracle_name, solid)?;
    let bodies = crate::step_load::load_step_bodies_clean(&path)?;
    if bodies.is_empty() {
        return Err(format!("{label}: STEP round-trip produced no bodies"));
    }
    let reloaded = if bodies.len() == 1 {
        bodies[0].clone()
    } else {
        let boundaries = bodies
            .iter()
            .flat_map(|body| body.boundaries().iter().cloned())
            .collect();
        Solid::try_new(boundaries)
            .map_err(|error| format!("{label}: STEP bodies could not merge: {error:?}"))?
    };
    let audit = audit_vertex_blend(&format!("{label} (STEP round-trip)"), &reloaded, tolerance)?;
    if !audit.solid.geometrically_consistent {
        return Err(format!(
            "{label}: STEP round-trip is not geometrically consistent"
        ));
    }
    let relative_volume_delta =
        (audit.solid.volume - volume).abs() / volume.abs().max(f64::MIN_POSITIVE);
    if relative_volume_delta > 5.0e-4 {
        return Err(format!(
            "{label}: STEP round-trip volume {:.9} differs from {volume:.9} by {relative_volume_delta:.3e}",
            audit.solid.volume
        ));
    }
    Ok(StepRoundtrip {
        path,
        volume: audit.solid.volume,
        relative_volume_delta,
        gwn_consistent: audit.winding.is_consistent(0.05),
        watertight: audit.watertightness.is_watertight(),
        self_intersections: audit.self_intersections,
    })
}

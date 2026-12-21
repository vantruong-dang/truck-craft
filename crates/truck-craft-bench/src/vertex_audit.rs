//! Deep audit of the Phase D.2A-2 three-edge `VertexJunction` blend.
//!
//! Builds the three corner radii sets `(5, 5, 5)`, `(5, 5, 10)` and
//! `(3, 5, 8)` in one command each and reports volume, TCB, Antipodal GWN,
//! shared-edge watertightness, self-intersection, edge-to-carrier gap,
//! dihedral/G1 tangent gaps across the corner arcs and setback lines, the
//! three Coons-patch tessellation qualities and a STEP round-trip.

use serde::Serialize;
use std::f64::consts::PI;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_verify::{
    TriangleMesh, analytic_g1_edge_gaps, measure_edge_face_deviation, mesh_dihedral_gaps,
    shared_edge_watertightness, triangle_quality, weld_triangle_mesh,
};

pub const ANALYTIC_G1_LIMIT_DEG: f64 = 2.0;
pub const PATCH_ASPECT_LIMIT: f64 = 100.0;

use crate::cases::suite_g::write_step;
use crate::cases::suite_h::filleted_box_corner;
use crate::check::{audit_vertex_blend, triangle_mesh};
use crate::step_load::load_step_bodies;

#[derive(Clone, Debug, Serialize)]
pub struct PatchQualityRecord {
    pub triangles: usize,
    pub degenerate_triangles: usize,
    pub min_area: f64,
    pub min_altitude: f64,
    pub max_aspect_ratio: f64,
    pub mesh_dihedral_max_deg: Option<f64>,
    pub mesh_dihedral_mean_deg: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StepRoundtripRecord {
    pub status: String,
    pub volume: Option<f64>,
    pub relative_volume_delta: Option<f64>,
    pub closed: Option<bool>,
    pub gwn_ok: Option<bool>,
    pub open_boundary_edges: Option<usize>,
    pub non_manifold_edges: Option<usize>,
    pub t_junction_cracks: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CornerAuditRecord {
    pub radii: Vec<f64>,
    pub faces: usize,
    pub plane_faces: usize,
    pub closed: bool,
    pub geometrically_consistent: bool,
    pub volume: f64,
    pub reference_volume: Option<f64>,
    pub relative_volume_delta: Option<f64>,
    pub triangles: usize,
    pub gwn_min: f64,
    pub gwn_max: f64,
    pub gwn_integer_defect: f64,
    pub gwn_flipped: usize,
    pub gwn_open: usize,
    pub gwn_nested: usize,
    pub open_boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub t_junction_cracks: usize,
    pub self_intersections: usize,
    pub max_edge_carrier_gap: f64,
    pub max_vertex_edge_gap: f64,
    pub boundary_arc_edges: usize,
    pub analytic_g1_arc_max_deg: Option<f64>,
    pub setback_edges: usize,
    pub analytic_g1_setback_max_deg: Option<f64>,
    pub internal_spoke_edges: usize,
    pub analytic_g1_spoke_max_deg: Option<f64>,
    pub analytic_g1_max_deg: f64,
    pub g1_limit_deg: f64,
    pub g1_pass: bool,
    pub aspect_limit: f64,
    pub aspect_pass: bool,
    pub thresholds_pass: bool,
    pub patch_tessellation: Vec<PatchQualityRecord>,
    pub step_roundtrip: StepRoundtripRecord,
}

fn polygon_to_triangle_mesh(polygon: &PolygonMesh) -> TriangleMesh {
    TriangleMesh {
        vertices: polygon
            .positions()
            .iter()
            .map(|point| [point.x, point.y, point.z])
            .collect(),
        triangles: polygon
            .faces()
            .triangle_iter()
            .map(|triangle| triangle.map(|vertex| vertex.pos))
            .collect(),
    }
}

fn patch_quality(
    solid: &Solid,
    face_index: usize,
) -> std::result::Result<PatchQualityRecord, String> {
    let face = solid
        .boundaries()
        .first()
        .and_then(|shell| shell.get(face_index))
        .cloned()
        .ok_or_else(|| format!("missing face {face_index}"))?;
    let sub: Shell = vec![face].into();
    let meshed = sub.robust_triangulation(0.01);
    let polygon = meshed
        .face_iter()
        .next()
        .and_then(|face| face.surface())
        .ok_or_else(|| format!("face {face_index} tessellated to no polygon"))?;
    let mesh = weld_triangle_mesh(&polygon_to_triangle_mesh(&polygon), 1.0e-9);
    let quality = triangle_quality(&mesh);
    let mesh_dihedral = mesh_dihedral_gaps(&mesh);
    Ok(PatchQualityRecord {
        triangles: quality.triangles,
        degenerate_triangles: quality.degenerate_triangles,
        min_area: quality.min_area,
        min_altitude: quality.min_altitude,
        max_aspect_ratio: quality.max_aspect_ratio,
        mesh_dihedral_max_deg: mesh_dihedral.map(|report| report.max_gap_radians.to_degrees()),
        mesh_dihedral_mean_deg: mesh_dihedral.map(|report| report.mean_gap_radians.to_degrees()),
    })
}

fn step_roundtrip(solid: &Solid, tag: &str, volume: f64) -> StepRoundtripRecord {
    let failed = |error: String| StepRoundtripRecord {
        status: format!("failed: {error}"),
        volume: None,
        relative_volume_delta: None,
        closed: None,
        gwn_ok: None,
        open_boundary_edges: None,
        non_manifold_edges: None,
        t_junction_cracks: None,
    };
    let path = match write_step(&format!("vertex_audit_{tag}"), solid) {
        Ok(path) => path,
        Err(error) => return failed(error),
    };
    let solids = match load_step_bodies(&path) {
        Ok(solids) if !solids.is_empty() => solids,
        Ok(_) => return failed("re-imported STEP has no bodies".to_owned()),
        Err(error) => return failed(error),
    };
    let merged = if solids.len() == 1 {
        solids[0].clone()
    } else {
        let boundaries = solids
            .iter()
            .flat_map(|body| body.boundaries().iter().cloned())
            .collect();
        match Solid::try_new(boundaries) {
            Ok(solid) => solid,
            Err(error) => return failed(format!("merged reload invalid: {error:?}")),
        }
    };
    let reloaded_volume = merged.triangulation(0.01).to_polygon().volume();
    let mesh = weld_triangle_mesh(&triangle_mesh(&merged, 0.01), 0.01 * 0.05);
    let report = truck_craft_verify::antipodal_winding_report(&mesh, 0.0, 256);
    let water = shared_edge_watertightness(&mesh, 0.01);
    StepRoundtripRecord {
        status: "ok".to_owned(),
        volume: Some(reloaded_volume),
        relative_volume_delta: Some(
            (reloaded_volume - volume).abs() / volume.abs().max(f64::MIN_POSITIVE),
        ),
        closed: Some(merged.boundaries().iter().all(|shell| {
            shell.shell_condition() == truck_craft_topology::shell::ShellCondition::Closed
        })),
        gwn_ok: Some(report.is_consistent(0.05)),
        open_boundary_edges: Some(water.open_boundary_edges),
        non_manifold_edges: Some(water.non_manifold_edges),
        t_junction_cracks: Some(water.t_junction_cracks),
    }
}

fn audit_corner(
    radii: &[f64],
    reference: Option<f64>,
    tag: &str,
) -> std::result::Result<CornerAuditRecord, String> {
    let solid = filleted_box_corner(radii)?;
    let label = format!("vertex blend {:?}", radii);
    let audit = audit_vertex_blend(&label, &solid, 0.01)?;
    let shell = solid
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| format!("{label}: no boundary shell"))?;
    let surfaces: Vec<Surface> = shell.face_iter().map(|face| face.surface()).collect();
    let plane_faces = surfaces
        .iter()
        .filter(|surface| matches!(surface, Surface::Plane(_)))
        .count();
    let face_count = surfaces.len();
    if face_count != 12 || plane_faces != 6 {
        return Err(format!(
            "{label}: expected 6 plane + 6 blend faces, got {face_count} faces with {plane_faces} planes"
        ));
    }
    let is_plane = |index: usize| matches!(surfaces.get(index), Some(Surface::Plane(_)));
    let is_cylinder = |index: usize| (6..9).contains(&index);
    let is_patch = |index: usize| (9..12).contains(&index);
    let gaps = analytic_g1_edge_gaps(std::slice::from_ref(&shell), 12)
        .ok_or_else(|| format!("{label}: analytic G1 sampling failed"))?;
    let mut arc_edges = 0usize;
    let mut arc_max = 0.0_f64;
    let mut setback_edges = 0usize;
    let mut setback_max = 0.0_f64;
    let mut spoke_edges = 0usize;
    let mut spoke_max = 0.0_f64;
    for gap in &gaps {
        let [a, b] = gap.faces;
        if (is_cylinder(a) && is_patch(b)) || (is_patch(a) && is_cylinder(b)) {
            arc_edges += 1;
            arc_max = arc_max.max(gap.gap_radians.to_degrees());
        } else if (is_plane(a) && is_patch(b)) || (is_patch(a) && is_plane(b)) {
            setback_edges += 1;
            setback_max = setback_max.max(gap.gap_radians.to_degrees());
        } else if is_patch(a) && is_patch(b) {
            spoke_edges += 1;
            spoke_max = spoke_max.max(gap.gap_radians.to_degrees());
        }
    }
    let (edge_gap, vertex_gap) = measure_edge_face_deviation(std::slice::from_ref(&shell), 32)
        .unwrap_or((f64::INFINITY, f64::INFINITY));
    let mut patches = Vec::new();
    for index in 9..12 {
        patches.push(patch_quality(&solid, index)?);
    }
    let analytic_g1_max_deg = arc_max.max(setback_max).max(spoke_max);
    let g1_pass = analytic_g1_max_deg <= ANALYTIC_G1_LIMIT_DEG;
    let aspect_pass = patches.iter().all(|patch| {
        patch.degenerate_triangles == 0 && patch.max_aspect_ratio <= PATCH_ASPECT_LIMIT
    });
    let volume = audit.solid.volume;
    Ok(CornerAuditRecord {
        radii: radii.to_vec(),
        faces: face_count,
        plane_faces,
        closed: shell.shell_condition() == truck_craft_topology::shell::ShellCondition::Closed,
        geometrically_consistent: audit.solid.geometrically_consistent,
        volume,
        reference_volume: reference,
        relative_volume_delta: reference
            .map(|reference| (volume - reference).abs() / reference.abs().max(f64::MIN_POSITIVE)),
        triangles: audit.triangles,
        gwn_min: audit.winding.min_winding,
        gwn_max: audit.winding.max_winding,
        gwn_integer_defect: audit.winding.max_integer_defect,
        gwn_flipped: audit.winding.flipped_samples,
        gwn_open: audit.winding.open_samples,
        gwn_nested: audit.winding.nested_samples,
        open_boundary_edges: audit.watertightness.open_boundary_edges,
        non_manifold_edges: audit.watertightness.non_manifold_edges,
        t_junction_cracks: audit.watertightness.t_junction_cracks,
        self_intersections: audit.self_intersections,
        max_edge_carrier_gap: edge_gap,
        max_vertex_edge_gap: vertex_gap,
        boundary_arc_edges: arc_edges,
        analytic_g1_arc_max_deg: (arc_edges > 0).then_some(arc_max),
        setback_edges,
        analytic_g1_setback_max_deg: (setback_edges > 0).then_some(setback_max),
        internal_spoke_edges: spoke_edges,
        analytic_g1_spoke_max_deg: (spoke_edges > 0).then_some(spoke_max),
        analytic_g1_max_deg,
        g1_limit_deg: ANALYTIC_G1_LIMIT_DEG,
        g1_pass,
        aspect_limit: PATCH_ASPECT_LIMIT,
        aspect_pass,
        thresholds_pass: g1_pass && aspect_pass,
        patch_tessellation: patches,
        step_roundtrip: step_roundtrip(&solid, tag, volume),
    })
}

/// Runs the deep audit and returns the serializable per-corner records.
pub fn run() -> std::result::Result<Vec<CornerAuditRecord>, String> {
    let equal_reference =
        100.0_f64.powi(3) - (3.0 * 95.0 * 25.0 * (1.0 - PI / 4.0) + 125.0 * (1.0 - PI / 6.0));
    Ok(vec![
        audit_corner(&[5.0, 5.0, 5.0], Some(equal_reference), "5_5_5")?,
        audit_corner(&[5.0, 5.0, 10.0], Some(996_813.411_473_705_8), "5_5_10")?,
        audit_corner(&[3.0, 5.0, 8.0], None, "3_5_8")?,
    ])
}

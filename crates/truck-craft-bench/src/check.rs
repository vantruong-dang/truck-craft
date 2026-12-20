//! Shared invariant checks and solid constructors for benchmark cases.

use std::result::Result;
use truck_craft_verify::{TriangleMesh, verify_shells_with_geometry};

/// Boolean tolerance used by planar cases.
pub const PLANAR_TOL: f64 = 0.05;

/// Creates an axis-aligned box from two opposite corners.
pub fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

/// Creates a Z-aligned cylinder starting at `z0`.
pub fn cylinder_z(
    cx: f64,
    cy: f64,
    z0: f64,
    radius: f64,
    height: f64,
    division: usize,
) -> Result<Solid, String> {
    let origin = Point3::new(cx, cy, z0);
    let rim: Wire = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        division,
    );
    let base = builder::try_attach_plane(&[rim])
        .map_err(|error| format!("failed to attach planar cap to Z cylinder: {error:?}"))?;
    Ok(builder::extrude(&base, Vector3::unit_z() * height))
}

/// Creates an X-aligned cylinder starting at `x0`.
pub fn cylinder_x(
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

/// Checks topology, orientation, non-emptiness and tessellation volume.
pub fn assert_valid_solid(
    label: &str,
    solid: &Solid,
    expected_volume: f64,
    relative_volume_tolerance: f64,
    mesh_tolerance: f64,
) -> Result<(), String> {
    let volume = verified_volume(label, solid, mesh_tolerance)?;
    let allowed = relative_volume_tolerance * expected_volume.abs().max(1.0);
    if (volume - expected_volume).abs() > allowed {
        return Err(format!(
            "{label}: tessellated volume {volume:.9}, expected {expected_volume:.9} (allowed delta {allowed:.3e})"
        ));
    }
    Ok(())
}

/// Result of the topology, orientation and geometry checks on one solid.
pub struct SolidAudit {
    /// Tessellated mesh volume.
    pub volume: f64,
    /// Whether every edge's curve endpoints match its vertices.
    pub geometrically_consistent: bool,
}

/// Runs the topology, orientation, geometry and non-emptiness checks and
/// reports the tessellated volume plus the geometric consistency flag.
pub fn audit_solid(label: &str, solid: &Solid, mesh_tolerance: f64) -> Result<SolidAudit, String> {
    // Checked last in `verified_volume`, but cheap enough to sample here.
    let geometrically_consistent = solid.is_geometric_consistent();
    if solid.boundaries().is_empty() {
        return Err(format!(
            "{label}: boolean returned a solid with no boundary shells"
        ));
    }
    let mesh = solid.triangulation(mesh_tolerance).to_polygon();
    let triangle_mesh = TriangleMesh {
        vertices: mesh
            .positions()
            .iter()
            .map(|point| [point.x, point.y, point.z])
            .collect(),
        triangles: mesh
            .faces()
            .triangle_iter()
            .map(|triangle| triangle.map(|vertex| vertex.pos))
            .collect(),
    };
    verify_shells_with_geometry(solid.boundaries(), &triangle_mesh, mesh_tolerance)
        .map_err(|error| {
            format!(
                "{label}: TCB geometric verification failed: {error} (max_edge_face_deviation={:.3e}, max_vertex_edge_deviation={:.3e}, self_intersection_count={})",
                error
                    .receipt
                    .max_edge_face_deviation
                    .unwrap_or(f64::INFINITY),
                error
                    .receipt
                    .max_vertex_edge_deviation
                    .unwrap_or(f64::INFINITY),
                error.receipt.self_intersection_count.unwrap_or(usize::MAX)
            )
        })?;
    for (index, shell) in solid.boundaries().iter().enumerate() {
        let condition = shell.shell_condition();
        if condition != ShellCondition::Closed {
            return Err(format!(
                "{label}: shell {index} is {condition:?}, expected Closed"
            ));
        }
    }
    let triangles = mesh.faces().triangle_iter().count();
    if triangles == 0 {
        return Err(format!("{label}: tessellation produced no triangles"));
    }
    let volume = mesh.volume();
    if !volume.is_finite() {
        return Err(format!(
            "{label}: tessellated volume is not finite ({volume})"
        ));
    }
    Ok(SolidAudit {
        volume,
        geometrically_consistent,
    })
}

/// Runs the topology, orientation, geometry and non-emptiness checks and
/// returns the tessellated mesh volume.
pub fn verified_volume(label: &str, solid: &Solid, mesh_tolerance: f64) -> Result<f64, String> {
    if !solid.is_geometric_consistent() {
        return Err(format!("{label}: geometric consistency check failed"));
    }
    Ok(audit_solid(label, solid, mesh_tolerance)?.volume)
}

/// Returns each edge of a shell once, in shell iteration order.
pub fn unique_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known| known.id() == edge.id()) {
            edges.push(edge);
        }
        edges
    })
}

/// Maps a boolean error into a short failure string.
pub fn describe_error(error: &ShapeOpsError) -> String {
    error.to_string()
}

/// Returns a skip result with a stable reason.
pub fn skip(reason: &str) -> Result<(), String> {
    Err(format!("SKIP: {reason}"))
}

/// Marker used by cases that need an external corpus.
pub fn external_corpus_skip(name: &str) -> Result<(), String> {
    skip(&format!(
        "{name} is not fetched; run the corpus fetch script before enabling this case"
    ))
}

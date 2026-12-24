//! Fail-closed geometric audit for Boolean outputs.
//!
//! Topology validation alone cannot reject an inverted shell or two full
//! boundary shells that overlap because a union silently kept both operands.
//! This audit checks the deterministic signed volume, repairs a globally
//! inverted solid, and samples the output's own winding field for winding
//! magnitudes above one (duplicate/overlapping material).

use super::super::integrate::{ShapeOpsCurve, ShapeOpsError, ShapeOpsSurface};
use super::solid_signed_volume;
use std::collections::BTreeMap;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_topology::*;

/// Validates a Boolean output before it can be returned as `Ok`.
pub(super) fn audit_solid<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    operation: &'static str,
    mut solid: Solid<Point3, C, S>,
    tol: f64,
) -> std::result::Result<Solid<Point3, C, S>, ShapeOpsError> {
    if solid.boundaries().is_empty() {
        return Err(ShapeOpsError::EmptyOutputShell { operation });
    }
    for shell in solid.boundaries() {
        shell
            .check_solid_boundary()
            .map_err(|source| ShapeOpsError::InvalidOutputShell { operation, source })?;
    }
    let mut volume = solid_signed_volume(&solid, tol);
    if !volume.is_finite() {
        return Err(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "non-finite signed volume",
        });
    }
    if volume < 0.0 {
        solid.not();
        volume = solid_signed_volume(&solid, tol);
        if !volume.is_finite() || volume <= 0.0 {
            return Err(ShapeOpsError::InvalidOutputGeometry {
                operation,
                reason: "output volume remains non-positive after orientation repair",
            });
        }
    }
    if volume <= 0.0 {
        return Err(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "non-positive signed volume",
        });
    }
    if solid.boundaries().len() > 1 && has_overlapping_shells(&solid, tol) {
        return Err(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "boundary shells overlap without a boolean split",
        });
    }
    Ok(solid)
}

/// Detects duplicate shells by probing the winding field at triangle centroids.
fn has_overlapping_shells<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
    tol: f64,
) -> bool {
    let triangulated = solid.triangulation(tol);
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup = BTreeMap::<[u64; 3], usize>::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    for shell in triangulated.boundaries() {
        for face in shell.face_iter() {
            let Some(mesh) = face.surface() else {
                continue;
            };
            let local: Vec<usize> = mesh
                .positions()
                .iter()
                .map(|point| {
                    let key = [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()];
                    *lookup.entry(key).or_insert_with(|| {
                        vertices.push(*point);
                        vertices.len() - 1
                    })
                })
                .collect();
            let flip = !face.orientation();
            for triangle in mesh.faces().triangle_iter() {
                let [a, b, c] = triangle.map(|vertex| local[vertex.pos]);
                triangles.push(if flip { [a, c, b] } else { [a, b, c] });
            }
        }
    }
    if vertices.is_empty() || triangles.is_empty() {
        return false;
    }
    let winding = WindingMesh::new(&vertices, &triangles);
    let bounds: BoundingBox<Point3> = vertices.iter().copied().collect();
    let delta = (bounds.diameter() * 1.0e-3).max(1.0e-6);
    let stride = triangles.len().div_ceil(64).max(1);
    let mut hits = 0_usize;
    let mut total = 0_usize;
    for triangle in triangles.iter().step_by(stride) {
        let [a, b, c] = triangle.map(|index| vertices[index]);
        let normal = (b - a).cross(c - a);
        let length = normal.magnitude();
        if !length.is_finite() || length <= 0.0 {
            continue;
        }
        let normal = normal / length;
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        for side in [-1.0_f64, 1.0_f64] {
            let value = winding.winding_number(centroid + normal * (delta * side));
            total += 1;
            if !value.is_finite() || value.abs() > 1.05 {
                hits += 1;
            }
        }
    }
    hits > total / 4
}

//! Shared fail-closed post-audit for Boolean and shelling outputs.
//!
//! Signed-volume accumulation uses the deterministic chunked reduction so the
//! result is bit-identical across thread counts. The winding-field audit
//! detects double-covered overlapping shells (`DOUBLE_COVER_OVERLAP`) and
//! inverted interior shells (`INVERTED_SHELL`) on a welded triangle mesh.

use crate::transversal::deterministic::deterministic_sum;
use std::collections::BTreeMap;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_topology::*;

/// Defect reported by the shared Antipodal GWN winding-field audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindingFieldDefect {
    /// Nested or double-covered shells with winding magnitude above one.
    DoubleCoverOverlap,
    /// Flipped interior cavity or locally inverted shell.
    InvertedShell,
}

/// Builds a welded winding mesh from an already-tessellated solid.
pub(crate) fn build_winding_mesh_from_triangulated(
    triangulated: &Solid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
    flipped: bool,
    weld_tol: f64,
    min_area: f64,
    min_edge_limit: f64,
) -> (Vec<Point3>, Vec<[usize; 3]>, WindingMesh, Vec<usize>) {
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup = BTreeMap::<[i64; 3], usize>::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    let mut face_best_tri: Vec<usize> = Vec::new();
    let inv_weld = 1.0 / weld_tol.max(1.0e-12);
    for shell in triangulated.boundaries() {
        for face in shell.face_iter() {
            let Some(mesh) = face.surface() else {
                continue;
            };
            let local: Vec<usize> = mesh
                .positions()
                .iter()
                .map(|point| {
                    let key = [
                        (point.x * inv_weld).round() as i64,
                        (point.y * inv_weld).round() as i64,
                        (point.z * inv_weld).round() as i64,
                    ];
                    *lookup.entry(key).or_insert_with(|| {
                        vertices.push(*point);
                        vertices.len() - 1
                    })
                })
                .collect();
            let flip_tri = !face.orientation() ^ flipped;
            let mut best: Option<(usize, f64)> = None;
            for triangle in mesh.faces().triangle_iter() {
                let [a, b, c] = triangle.map(|vertex| local[vertex.pos]);
                if a == b || b == c || c == a {
                    continue;
                }
                let tri = if flip_tri { [a, c, b] } else { [a, b, c] };
                let idx = triangles.len();
                triangles.push(tri);
                if min_edge_limit > 0.0 || min_area > 0.0 {
                    let pa = vertices[tri[0]];
                    let pb = vertices[tri[1]];
                    let pc = vertices[tri[2]];
                    let len = (pb - pa).cross(pc - pa).magnitude();
                    if len.is_finite() && len > min_area {
                        let min_edge = pa.distance(pb).min(pb.distance(pc)).min(pc.distance(pa));
                        if min_edge >= min_edge_limit
                            && best.is_none_or(|(_, best_len)| len > best_len)
                        {
                            best = Some((idx, len));
                        }
                    }
                }
            }
            if let Some((idx, _)) = best {
                face_best_tri.push(idx);
            }
        }
    }
    let winding = WindingMesh::new(&vertices, &triangles);
    (vertices, triangles, winding, face_best_tri)
}

/// Sums the tessellated shell signed volumes deterministically.
pub(crate) fn signed_volume_from_triangulated(
    triangulated: &Solid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> f64 {
    deterministic_sum(
        triangulated
            .boundaries()
            .iter()
            .map(|shell| shell.to_polygon().volume()),
    )
}

/// Sums the tessellated shell triangle surface areas deterministically.
pub(crate) fn surface_area_from_triangulated(
    triangulated: &Solid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> f64 {
    deterministic_sum(triangulated.boundaries().iter().map(|shell| {
        let poly = shell.to_polygon();
        let positions = poly.positions();
        poly.faces()
            .triangle_iter()
            .map(|tri| {
                let a = positions[tri[0].pos];
                let b = positions[tri[1].pos];
                let c = positions[tri[2].pos];
                0.5 * (b - a).cross(c - a).magnitude()
            })
            .sum::<f64>()
    }))
}

/// Checks the Antipodal GWN field for overlapping or inverted shells.
pub(crate) fn winding_field_defect_from_triangulated(
    triangulated: &Solid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
    flipped: bool,
    out_extent: f64,
) -> Option<WindingFieldDefect> {
    let weld_tol = (out_extent * 1.0e-8).max(1.0e-12);
    let min_area = 1.0e-8 * out_extent * out_extent;
    let min_edge_limit = out_extent * 1.0e-4;
    let (vertices, triangles, winding, face_best_tri) = build_winding_mesh_from_triangulated(
        triangulated,
        flipped,
        weld_tol,
        min_area,
        min_edge_limit,
    );
    if vertices.is_empty() || triangles.is_empty() {
        return None;
    }
    const MAX_PROBES: usize = 64;
    let mut probe_indices: Vec<usize> = if face_best_tri.len() > MAX_PROBES {
        let stride = face_best_tri.len().div_ceil(MAX_PROBES).max(1);
        face_best_tri.into_iter().step_by(stride).collect()
    } else {
        face_best_tri
    };
    if probe_indices.len() < MAX_PROBES {
        let remaining = MAX_PROBES - probe_indices.len();
        let stride = triangles.len().div_ceil(remaining).max(1);
        for idx in (0..triangles.len()).step_by(stride) {
            if !probe_indices.contains(&idx) {
                probe_indices.push(idx);
                if probe_indices.len() >= MAX_PROBES {
                    break;
                }
            }
        }
    }
    let mut outward_ok = 0_usize;
    let mut inward_bad = 0_usize;
    let mut nested_hits = 0_usize;
    let mut flipped_hits = 0_usize;
    let mut nan_hits = 0_usize;
    let mut total_probed = 0_usize;
    for idx in probe_indices {
        let [a, b, c] = triangles[idx].map(|index| vertices[index]);
        let normal = (b - a).cross(c - a);
        let length = normal.magnitude();
        if !length.is_finite() || length <= min_area {
            continue;
        }
        let min_edge = a.distance(b).min(b.distance(c)).min(c.distance(a));
        if min_edge < min_edge_limit {
            continue;
        }
        let normal = normal / length;
        let delta = (min_edge * 0.05).clamp(out_extent * 1.0e-5, out_extent * 5.0e-4);
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        let w_in = winding.winding_number(centroid - normal * delta);
        let w_out = winding.winding_number(centroid + normal * delta);
        total_probed += 1;
        if !w_in.is_finite() || !w_out.is_finite() {
            nan_hits += 1;
            continue;
        }
        let jump = (w_in - w_out).abs();
        // Nested/double-covered region (e.g. steinmetz union returning V1 + V2).
        if (w_in > 1.5 && w_out > 0.5) || (w_in.abs() > 1.5 && jump > 0.5) {
            nested_hits += 1;
        }
        // Flipped interior cavity or locally inverted face (e.g. plate cross bore).
        if (w_in < -0.5 || w_out < -0.5) && jump > 0.5 {
            flipped_hits += 1;
        }
        if nested_hits >= 2 {
            return Some(WindingFieldDefect::DoubleCoverOverlap);
        }
        if flipped_hits >= 2 {
            return Some(WindingFieldDefect::InvertedShell);
        }
        if w_in > 0.5 && w_out < 0.5 {
            outward_ok += 1;
        } else if w_in < 0.5 && w_out > 0.5 {
            inward_bad += 1;
        }
    }
    if total_probed >= 8 && nan_hits > total_probed / 2 {
        return Some(WindingFieldDefect::InvertedShell);
    }
    if nested_hits >= 2 {
        Some(WindingFieldDefect::DoubleCoverOverlap)
    } else if flipped_hits >= 2 || (outward_ok + inward_bad > 0 && inward_bad > outward_ok) {
        Some(WindingFieldDefect::InvertedShell)
    } else {
        None
    }
}

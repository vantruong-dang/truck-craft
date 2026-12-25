//! Fail-closed geometric and invariant audit for Boolean outputs.
//!
//! Topology validation alone cannot reject an inverted shell, nested shells
//! with winding magnitude above one (`steinmetz_union` returning `V1 + V2`),
//! flipped interior cavities (`plate_cross_drilled`), or silent no-op cuts.
//! Every public Boolean entry point (`and`, `or`, `difference`) routes through
//! [`audit_boolean_output`] before returning `Ok`.

use super::super::integrate::{ShapeOpsCurve, ShapeOpsError, ShapeOpsSurface};
use super::solid_signed_volume;
use std::collections::BTreeMap;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_topology::*;

/// Which Boolean operation produced the audited output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BooleanOp {
    /// Set intersection (`A ∩ B`).
    And,
    /// Set union (`A ∪ B`).
    Or,
    /// Set difference (`A \ B`).
    Difference,
}

impl BooleanOp {
    const fn name(self) -> &'static str {
        match self {
            Self::And => "and",
            Self::Or => "or",
            Self::Difference => "difference",
        }
    }
}

fn solid_vertex_bounds<C, S>(solid: &Solid<Point3, C, S>) -> BoundingBox<Point3> {
    solid.vertex_iter().map(|vertex| vertex.point()).collect()
}

fn bounds_disjoint(a: &BoundingBox<Point3>, b: &BoundingBox<Point3>) -> bool {
    if a.is_empty() || b.is_empty() {
        return true;
    }
    (0..3).any(|axis| a.max()[axis] < b.min()[axis] || b.max()[axis] < a.min()[axis])
}

fn build_winding_mesh<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
    tol: f64,
    weld_tol: f64,
) -> (Vec<Point3>, Vec<[usize; 3]>, WindingMesh) {
    let triangulated = solid.triangulation_with_options(TessellationOptions {
        tolerance: tol,
        repair_collapsed_poles: false,
        ..Default::default()
    });
    let (vertices, triangles, winding, _) =
        build_winding_mesh_from_triangulated(&triangulated, false, weld_tol, 0.0, 0.0);
    (vertices, triangles, winding)
}

fn build_winding_mesh_from_triangulated(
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

/// Checks whether the winding field of `solid` is clean (no nested shells
/// with `|w| > 1.5`, no inverted cavities with `w < -0.5`, and globally
/// outward-pointing orientation).
fn has_invalid_winding_field_from_triangulated(
    triangulated: &Solid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
    flipped: bool,
    out_extent: f64,
) -> bool {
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
        return false;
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
        if nested_hits >= 2 || flipped_hits >= 2 {
            return true;
        }
        if w_in > 0.5 && w_out < 0.5 {
            outward_ok += 1;
        } else if w_in < 0.5 && w_out > 0.5 {
            inward_bad += 1;
        }
    }
    if total_probed >= 8 && nan_hits > total_probed / 2 {
        return true;
    }
    nested_hits >= 2
        || flipped_hits >= 2
        || (outward_ok + inward_bad > 0 && inward_bad > outward_ok)
}

/// Probes whether `solid0` and `solid1` share at least one strictly interior point.
pub(super) fn operands_share_interior<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> bool {
    let bounds0 = solid_vertex_bounds(solid0);
    let bounds1 = solid_vertex_bounds(solid1);
    if bounds_disjoint(&bounds0, &bounds1) {
        return false;
    }
    let extent = bounds0.diameter().max(bounds1.diameter()).max(1.0);
    let weld_tol = (extent * 1.0e-8).max(1.0e-12);
    let (verts0, tris0, wind0) = build_winding_mesh(solid0, tol, weld_tol);
    let (verts1, tris1, wind1) = build_winding_mesh(solid1, tol, weld_tol);
    if verts0.is_empty() || verts1.is_empty() || tris0.is_empty() || tris1.is_empty() {
        return false;
    }
    let extent = bounds0.diameter().max(bounds1.diameter()).max(1.0);
    let probe_against = |verts: &[Point3],
                         tris: &[[usize; 3]],
                         own_wind: &WindingMesh,
                         other_wind: &WindingMesh,
                         other_bounds: &BoundingBox<Point3>| {
        let stride = tris.len().div_ceil(128).max(1);
        for triangle in tris.iter().step_by(stride) {
            let [a, b, c] = triangle.map(|index| verts[index]);
            let normal = (b - a).cross(c - a);
            let length = normal.magnitude();
            if !length.is_finite() || length <= 0.0 {
                continue;
            }
            let normal = normal / length;
            let min_edge = a.distance(b).min(b.distance(c)).min(c.distance(a));
            let delta = (min_edge * 0.02).clamp(extent * 1.0e-7, extent * 5.0e-4);
            let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
            for probe in [centroid - normal * delta, centroid + normal * delta] {
                if (0..3).any(|axis| {
                    probe[axis] < other_bounds.min()[axis] || probe[axis] > other_bounds.max()[axis]
                }) {
                    continue;
                }
                if own_wind.winding_number(probe).abs() >= 0.5
                    && other_wind.winding_number(probe).abs() >= 0.5
                {
                    return true;
                }
            }
        }
        false
    };
    probe_against(&verts1, &tris1, &wind1, &wind0, &bounds0)
        || probe_against(&verts0, &tris0, &wind0, &wind1, &bounds1)
}

/// Validates a Boolean output against topology, orientation, winding field, and
/// volume inclusion-exclusion invariants before returning `Ok`.
pub(super) fn audit_boolean_output<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    op: BooleanOp,
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    mut out: Solid<Point3, C, S>,
    tol: f64,
) -> std::result::Result<Solid<Point3, C, S>, ShapeOpsError> {
    let operation = op.name();
    if out.boundaries().is_empty() {
        return Err(ShapeOpsError::EmptyOutputShell { operation });
    }
    for shell in out.boundaries() {
        shell
            .check_solid_boundary()
            .map_err(|source| ShapeOpsError::InvalidOutputShell { operation, source })?;
    }
    let out_bounds = solid_vertex_bounds(&out);
    let out_extent = if out_bounds.is_empty() {
        1.0
    } else {
        out_bounds.diameter().max(1.0e-9)
    };
    let min_dim = if out_bounds.is_empty() {
        0.0
    } else {
        (out_bounds.max().x - out_bounds.min().x)
            .min(out_bounds.max().y - out_bounds.min().y)
            .min(out_bounds.max().z - out_bounds.min().z)
    };
    // Ignore floating-point coordinate noise on flat vertex layouts: a
    // near-zero z spread on a planar cap must not collapse the audit
    // tessellation tolerance to the 1e-6 floor.
    let feature_tol = if min_dim > out_extent * 1.0e-7 && min_dim < out_extent * 0.05 {
        (min_dim * 0.1).max(out_extent * 1.0e-6)
    } else {
        f64::INFINITY
    };
    let audit_tol = (out_extent * 1.0e-3)
        .min(feature_tol)
        .max(out_extent * 1.0e-6);
    let triangulated = out.triangulation_with_options(TessellationOptions {
        tolerance: audit_tol,
        repair_collapsed_poles: false,
        ..Default::default()
    });
    let mut v_out = super::super::deterministic::deterministic_sum(
        triangulated
            .boundaries()
            .iter()
            .map(|shell| shell.to_polygon().volume()),
    );
    if !v_out.is_finite() {
        return Err(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "non-finite signed volume",
        });
    }
    let flipped = if v_out < 0.0 {
        out.not();
        v_out = -v_out;
        true
    } else {
        false
    };
    if v_out <= 0.0 {
        return Err(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "non-positive signed volume",
        });
    }
    if has_invalid_winding_field_from_triangulated(&triangulated, flipped, out_extent) {
        return Err(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "output shell has overlapping or inverted winding field",
        });
    }

    let bounds0 = solid_vertex_bounds(solid0);
    let bounds1 = solid_vertex_bounds(solid1);
    let combined_extent = bounds0.diameter().max(bounds1.diameter()).max(out_extent);
    let op_tol = (combined_extent * 2.0e-3).max(1.0e-6);
    let _ = tol;
    let va_signed = solid_signed_volume(solid0, op_tol);
    let vb_signed = solid_signed_volume(solid1, op_tol);
    let va = va_signed.abs();
    let vb = vb_signed.abs();
    let slack = 2.0e-2 * va.max(vb).max(1.0e-12);
    let overlap_eps = 1.0e-3 * va.min(vb).max(1.0e-12);

    match op {
        BooleanOp::Or => {
            if v_out > va + vb + slack || v_out + slack < va.max(vb) {
                return Err(ShapeOpsError::InvalidOutputGeometry {
                    operation,
                    reason: "union volume violates inclusion-exclusion bounds",
                });
            }
            if v_out >= va + vb - overlap_eps && operands_share_interior(solid0, solid1, op_tol) {
                return Err(ShapeOpsError::InvalidOutputGeometry {
                    operation,
                    reason: "union volume equals sum of overlapping operands",
                });
            }
        }
        BooleanOp::And => {
            if va_signed > 0.0 && vb_signed > 0.0 {
                if v_out > va.min(vb) + slack {
                    return Err(ShapeOpsError::InvalidOutputGeometry {
                        operation,
                        reason: "intersection volume exceeds operand bounds",
                    });
                }
            } else if (va_signed > 0.0) != (vb_signed > 0.0) {
                let (v_pos, v_neg) = if va_signed > 0.0 { (va, vb) } else { (vb, va) };
                if v_out > v_pos + slack {
                    return Err(ShapeOpsError::InvalidOutputGeometry {
                        operation,
                        reason: "intersection volume exceeds positive operand bound",
                    });
                }
                if (v_out - v_pos).abs() <= overlap_eps
                    && v_neg > 1.0e-12
                    && operands_share_interior(solid0, solid1, op_tol)
                {
                    return Err(ShapeOpsError::NoEffectiveIntersection { operation });
                }
            }
        }
        BooleanOp::Difference => {
            if v_out > va + slack {
                return Err(ShapeOpsError::InvalidOutputGeometry {
                    operation,
                    reason: "difference volume exceeds base operand",
                });
            }
            if (v_out - va).abs() <= overlap_eps
                && vb > 1.0e-12
                && operands_share_interior(solid0, solid1, op_tol)
            {
                return Err(ShapeOpsError::NoEffectiveIntersection { operation });
            }
        }
    }
    Ok(out)
}

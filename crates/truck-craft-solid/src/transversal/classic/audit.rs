//! Fail-closed geometric and invariant audit for Boolean outputs.
//!
//! Topology validation alone cannot reject an inverted shell, nested shells
//! with winding magnitude above one (`steinmetz_union` returning `V1 + V2`),
//! flipped interior cavities (`plate_cross_drilled`), or silent no-op cuts.
//! Every public Boolean entry point (`and`, `or`, `difference`) routes through
//! [`audit_boolean_output`] before returning `Ok`.

use super::super::integrate::{ShapeOpsCurve, ShapeOpsError, ShapeOpsSurface};
use super::solid_signed_volume;
use crate::post_audit::{
    build_winding_mesh_from_triangulated, signed_volume_from_triangulated,
    winding_field_defect_from_triangulated,
};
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
    // tessellation tolerance to the 1e-6 floor. All-curved solids only carry
    // loop vertices in their B-Rep, whose bounding box can be arbitrarily thin
    // while the faces themselves are full spheres or tori; shrinking the audit
    // tolerance there explodes the audit mesh by orders of magnitude.
    let has_planar_face = out.face_iter().any(|face| {
        face.with_surface(|surface| {
            matches!(
                surface.try_into_analytic_surface_kind(),
                Some(AnalyticSurfaceKind::Plane(_))
            )
        })
    });
    let feature_tol =
        if has_planar_face && min_dim > out_extent * 1.0e-7 && min_dim < out_extent * 0.05 {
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
    let mut v_out = signed_volume_from_triangulated(&triangulated);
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
    if winding_field_defect_from_triangulated(&triangulated, flipped, out_extent).is_some() {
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

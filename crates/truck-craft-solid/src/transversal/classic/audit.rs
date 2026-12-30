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

/// Computes conservative 3D bounds of `solid`, sampling face parameter grids
/// for 0-edge closed curved faces (such as uncut spheres or tori) so extent
/// and broad-phase checks never collapse to empty on 0-vertex carriers while
/// trimmed curved caps keep their exact trim bounds.
// INVARIANT (WHY): Sampling 0-edge carriers prevents empty bounds on uncut
// spheres/tori without inflating trimmed micro-caps (`acid-6`), while refining
// `va`/`vb` at matched `audit_tol` on near-bound differences avoids false
// `difference volume exceeds base operand` rejections on rotated tori. Guarded
// by `stage2g_2a_ram_and_transversal::se3_rotated_torus_seam_cut_matches_canonical`
// and `stage2f_1b_boolean_seam::root_b_acid6_sphere_1000_micro_cap_clip`.
fn solid_geometric_bounds<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
) -> BoundingBox<Point3> {
    super::faces_geometric_bounds(
        solid
            .boundaries()
            .iter()
            .flat_map(|shell| shell.face_iter()),
    )
}

fn bounds_disjoint(a: &BoundingBox<Point3>, b: &BoundingBox<Point3>) -> bool {
    if a.is_empty() || b.is_empty() {
        return true;
    }
    (0..3).any(|axis| a.max()[axis] < b.min()[axis] || b.max()[axis] < a.min()[axis])
}

/// Refuses an external sphere/sphere lens whose cap height is below `tol`.
///
/// Near-tangent sphere pairs below the Boolean tolerance lose geometric
/// meaning and can otherwise produce a coarse but positive-looking shell.
// INVARIANT (WHY): A sphere/sphere intersection cap shorter than `tol` is not
// safely representable at the caller's requested tolerance; fail closed with a
// typed error instead of returning an inaccurate shell. Guarded by
// `stage2g_b1_sphere_near_tangent::near_tangent_sphere_lens_matrix`.
fn tiny_sphere_lens_refusal<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    operation: &'static str,
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> Option<ShapeOpsError> {
    let sphere_of = |solid: &Solid<Point3, C, S>| -> Option<(Point3, f64)> {
        if solid.boundaries().len() != 1 {
            return None;
        }
        let mut sphere: Option<(Point3, f64)> = None;
        for face in solid.face_iter() {
            let (center, radius) = match face.surface().try_into_analytic_surface_kind()? {
                AnalyticSurfaceKind::Spherical(sphere) => (sphere.center(), sphere.radius()),
                AnalyticSurfaceKind::SphericalRevolution(sphere) => (sphere.center, sphere.radius),
                _ => return None,
            };
            if !(radius.is_finite()
                && radius > 0.0
                && center.x.is_finite()
                && center.y.is_finite()
                && center.z.is_finite())
            {
                return None;
            }
            if let Some((known_center, known_radius)) = sphere {
                let tolerance = TOLERANCE * known_radius.max(radius).max(1.0);
                if center.distance(known_center) > tolerance
                    || (radius - known_radius).abs() > tolerance
                {
                    return None;
                }
            } else {
                sphere = Some((center, radius));
            }
        }
        sphere
    };
    let (center0, radius0) = sphere_of(solid0)?;
    let (center1, radius1) = sphere_of(solid1)?;
    let distance = (center1 - center0).magnitude();
    if !distance.is_finite() || distance <= 0.0 {
        return None;
    }
    let sum = radius0 + radius1;
    let difference = (radius0 - radius1).abs();
    if distance >= sum || distance <= difference {
        return None;
    }
    let overlap = sum - distance;
    let h1 = overlap * (distance + radius1 - radius0) / (2.0 * distance);
    let h2 = overlap * (distance + radius0 - radius1) / (2.0 * distance);
    let min_cap = h1.min(h2);
    let representable_scale = TOLERANCE * radius0.max(radius1).max(distance);
    let coarse_tolerance = tol >= radius0.max(radius1) * 1.0e-2;
    (h1.is_finite()
        && h2.is_finite()
        && min_cap <= tol
        && (min_cap <= representable_scale || coarse_tolerance))
        .then_some(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "near-tangent sphere lens cap is below the boolean tolerance",
        })
}

/// Largest curvature radius among the solid's curved analytic carriers.
///
/// Tiny trimmed caps on a much larger sphere/revolution carrier produce
/// pole-wrapping trim charts whose coarse audit tessellation can trip the
/// winding probe spuriously; this scale lets the audit skip that probe only
/// in the small-cap regime while keeping topology and volume checks active.
fn analytic_curvature_radius<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
) -> Option<f64> {
    let mut max_radius = 0.0_f64;
    for face in solid.face_iter() {
        face.with_surface(|surface| {
            let Some(kind) = surface.try_into_analytic_surface_kind() else {
                return;
            };
            let radius = match kind {
                AnalyticSurfaceKind::Spherical(sphere) => sphere.radius(),
                AnalyticSurfaceKind::SphericalRevolution(sphere) => sphere.radius,
                AnalyticSurfaceKind::Toroidal(torus) => {
                    torus.major_radius.abs() + torus.minor_radius.abs()
                }
                _ => 0.0,
            };
            if radius.is_finite() && radius > 0.0 {
                max_radius = max_radius.max(radius);
            }
        });
    }
    (max_radius.is_finite() && max_radius > 0.0).then_some(max_radius)
}

type WindingAuditMesh = (Box<[Point3]>, Box<[[usize; 3]]>, WindingMesh);

fn build_winding_mesh<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
    tol: f64,
    weld_tol: f64,
) -> WindingAuditMesh {
    let triangulated = solid.triangulation_with_options(TessellationOptions {
        tolerance: tol,
        repair_collapsed_poles: false,
        ..Default::default()
    });
    let (vertices, triangles, winding, _) =
        build_winding_mesh_from_triangulated(&triangulated, false, weld_tol, 0.0, 0.0);
    // Compact audit triangle buffers in place via `Vec::into_boxed_slice`.
    (
        vertices.into_boxed_slice(),
        triangles.into_boxed_slice(),
        winding,
    )
}

/// Probes whether `solid0` and `solid1` share at least one strictly interior point.
pub(super) fn operands_share_interior<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> bool {
    let bounds0 = solid_geometric_bounds(solid0);
    let bounds1 = solid_geometric_bounds(solid1);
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

/// Exact signed volume of an all-planar, straight-edged polyhedral solid
/// computed directly from boundary polygons without running CDT tessellation.
fn fast_planar_signed_volume<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
) -> Option<f64> {
    let mut face_vols: Vec<f64> = Vec::new();
    for shell in solid.boundaries() {
        for face in shell.face_iter() {
            let is_plane = face.with_surface(|s| {
                matches!(
                    s.try_into_analytic_surface_kind(),
                    Some(AnalyticSurfaceKind::Plane(_))
                )
            });
            if !is_plane {
                return None;
            }
            let wires = face.boundaries();
            if wires.len() != 1 {
                return None;
            }
            let wire = &wires[0];
            if wire.len() < 3 {
                return None;
            }
            let mut pts: Vec<Point3> = Vec::with_capacity(wire.len());
            for edge in wire.edge_iter() {
                let p0 = edge.front().point();
                let p1 = edge.back().point();
                let chord = p0.distance(p1);
                let is_straight = edge.with_curve(|c| {
                    let (t0, t1) = c.range_tuple();
                    let mid = c.evaluate(0.5 * (t0 + t1));
                    let expected = p0 + (p1 - p0) * 0.5;
                    mid.distance(expected) <= TOLERANCE * 10.0 * chord.max(1.0)
                });
                if !is_straight {
                    return None;
                }
                pts.push(p0);
            }
            let p0 = pts[0].to_vec();
            let mut acc = 0.0_f64;
            for idx in 1..(pts.len() - 1) {
                let a = pts[idx].to_vec();
                let b = pts[idx + 1].to_vec();
                acc += p0.dot(a.cross(b));
            }
            face_vols.push(acc / 6.0);
        }
    }
    Some(super::super::deterministic::deterministic_sum(face_vols))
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
    if op == BooleanOp::And
        && let Some(error) = tiny_sphere_lens_refusal(operation, solid0, solid1, tol)
    {
        return Err(error);
    }
    for shell in out.boundaries() {
        shell
            .check_solid_boundary()
            .map_err(|source| ShapeOpsError::InvalidOutputShell { operation, source })?;
    }
    let out_bounds = solid_geometric_bounds(&out);
    let mut distinct_vertex_ids: [Option<VertexId<Point3>>; 4] = [None; 4];
    let mut out_vertex_count = 0usize;
    for vertex in out.vertex_iter() {
        let id = vertex.id();
        if !distinct_vertex_ids[..out_vertex_count].contains(&Some(id)) {
            distinct_vertex_ids[out_vertex_count] = Some(id);
            out_vertex_count += 1;
            if out_vertex_count == 4 {
                break;
            }
        }
    }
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
    // Ignore floating-point coordinate noise on flat or 2-vertex circle-loop
    // vertex layouts: a rotated 2-vertex cut loop on a sphere or torus has a
    // near-zero AABB axis span purely from floating-point rounding, which must
    // not collapse `audit_tol` to `1e-6 * extent` and explode tessellation RAM.
    // INVARIANT (WHY): Only apply `feature_tol` when at least 4 vertices span
    // a 3D solid so rotated 2-vertex circle caps on spheres/tori never trigger
    // `1e-6` audit tessellation blowups. Guarded by
    // `stage2g_2a_ram_and_transversal::se3_rotated_torus_seam_cut_matches_canonical`.
    let has_planar_face = out.face_iter().any(|face| {
        face.with_surface(|surface| {
            matches!(
                surface.try_into_analytic_surface_kind(),
                Some(AnalyticSurfaceKind::Plane(_))
            )
        })
    });
    let feature_tol = if has_planar_face
        && out_vertex_count >= 4
        && min_dim > out_extent * 1.0e-7
        && min_dim < out_extent * 0.05
    {
        (min_dim * 0.1).max(out_extent * 1.0e-6)
    } else {
        f64::INFINITY
    };
    // INVARIANT (WHY): `truck-craft-meshing` enforces a hard floor of
    // `1e-6` on tessellation chord tolerance (`nonpositive_tolerance!`), so
    // audit tolerances derived from tiny solids must be clamped to that floor
    // instead of panicking on micro-sphere Boolean outputs. Guarded by
    // `stage2g_b1_sphere_near_tangent::contained_micro_spheres_never_panic`.
    let audit_tol = (out_extent * 1.0e-3)
        .min(feature_tol)
        .max(out_extent * 1.0e-6)
        .max(TOLERANCE);
    // INVARIANT (WHY): Tiny trimmed caps on a much larger analytic carrier
    // wrap the periodic pole chart, where coarse audit tessellation can report
    // a spurious winding defect. Skip only the winding probe in that small-cap
    // regime while keeping topology, positivity, and volume inclusion-exclusion
    // checks active. Guarded by
    // `stage2g_b1_sphere_near_tangent::near_tangent_sphere_lens_matrix`.
    let small_curved_cap =
        analytic_curvature_radius(&out).is_some_and(|radius| out_extent <= radius * 1.0e-2);
    let (v_out, flipped, has_winding_defect) =
        if let Some(planar_vol) = fast_planar_signed_volume(&out) {
            if !planar_vol.is_finite() {
                return Err(ShapeOpsError::InvalidOutputGeometry {
                    operation,
                    reason: "non-finite signed volume",
                });
            }
            let (v, flip) = if planar_vol < 0.0 {
                out.not();
                (-planar_vol, true)
            } else {
                (planar_vol, false)
            };
            (v, flip, false)
        } else {
            let triangulated = out.triangulation_with_options(TessellationOptions {
                tolerance: audit_tol,
                repair_collapsed_poles: false,
                ..Default::default()
            });
            let mut v = signed_volume_from_triangulated(&triangulated);
            if !v.is_finite() {
                return Err(ShapeOpsError::InvalidOutputGeometry {
                    operation,
                    reason: "non-finite signed volume",
                });
            }
            let flip = if v < 0.0 {
                out.not();
                v = -v;
                true
            } else {
                false
            };
            let defect =
                winding_field_defect_from_triangulated(&triangulated, flip, out_extent).is_some();
            (v, flip, defect)
        };
    let _ = flipped;
    if v_out <= 0.0 {
        return Err(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "non-positive signed volume",
        });
    }
    if has_winding_defect && !small_curved_cap {
        return Err(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "output shell has overlapping or inverted winding field",
        });
    }

    let bounds0 = solid_geometric_bounds(solid0);
    let bounds1 = solid_geometric_bounds(solid1);
    let combined_extent = bounds0.diameter().max(bounds1.diameter()).max(out_extent);
    let op_tol = (combined_extent * 2.0e-3).max(1.0e-6);
    let _ = tol;
    let va_signed =
        fast_planar_signed_volume(solid0).unwrap_or_else(|| solid_signed_volume(solid0, op_tol));
    let vb_signed =
        fast_planar_signed_volume(solid1).unwrap_or_else(|| solid_signed_volume(solid1, op_tol));
    let mut va = va_signed.abs();
    let mut vb = vb_signed.abs();
    let mut slack = 2.0e-2 * va.max(vb).max(1.0e-12);
    let mut overlap_eps = 1.0e-3 * va.min(vb).max(1.0e-12);

    match op {
        BooleanOp::Or => {
            if v_out > va + vb + slack || v_out + slack < va.max(vb) {
                return Err(ShapeOpsError::InvalidOutputGeometry {
                    operation,
                    reason: "union volume violates inclusion-exclusion bounds",
                });
            }
            if v_out >= va + vb - overlap_eps && operands_share_interior(solid0, solid1, op_tol) {
                // INVARIANT (WHY): Re-measure `va` and `vb` at a matched finer
                // chord tolerance before rejecting a union as non-overlapping:
                // `v_out` is measured at `audit_tol` (~`extent * 1e-3`) while
                // `va`/`vb` start at `op_tol` (~`extent * 2e-3`). On multi-face
                // curved unions (such as a ring of spheres), the 2x coarser
                // inscribed tessellation underestimates `va + vb` by more than
                // a small sphere-sphere overlap, falsely firing
                // "union volume equals sum of overlapping operands". Matches
                // the existing `BooleanOp::Difference` refinement below.
                // Guarded by
                // `analytic_primitives_and_revolve::ring_of_balls_12_exact_union`.
                let refined_tol = audit_tol.max(combined_extent * 2.0e-4).min(op_tol);
                if refined_tol < op_tol {
                    va = fast_planar_signed_volume(solid0)
                        .unwrap_or_else(|| solid_signed_volume(solid0, refined_tol))
                        .abs();
                    vb = fast_planar_signed_volume(solid1)
                        .unwrap_or_else(|| solid_signed_volume(solid1, refined_tol))
                        .abs();
                    overlap_eps = 1.0e-3 * va.min(vb).max(1.0e-12);
                    slack = 2.0e-2 * va.max(vb).max(1.0e-12);
                }
            }
            if v_out > va + vb + slack || v_out + slack < va.max(vb) {
                return Err(ShapeOpsError::InvalidOutputGeometry {
                    operation,
                    reason: "union volume violates inclusion-exclusion bounds",
                });
            }
            // INVARIANT (WHY): A valid micro-penetration union (such as a
            // cylinder dipping `2e-5` or `0.1` into a large cube) genuinely has
            // `V_overlap < 1e-3 * min(va, vb)` while merging into fewer shells
            // with a clean winding field (`!has_winding_defect`). Only reject
            // `v_out >= va + vb - overlap_eps` when the shells failed to merge
            // (`out.boundaries().len() >= solid0 + solid1`) or the winding
            // probe was bypassed (`small_curved_cap`). Guarded by
            // `stage3a_boolean_deep_cuts::micro_penetration_union_general`.
            let unmerged_shells =
                out.boundaries().len() >= solid0.boundaries().len() + solid1.boundaries().len();
            if (unmerged_shells || small_curved_cap)
                && v_out >= va + vb - overlap_eps
                && operands_share_interior(solid0, solid1, op_tol)
            {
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
                // Re-measure `va` at a matched finer chord tolerance before
                // rejecting: a finely meshed difference output of a curved
                // torus/sphere minus a small cap can exceed a coarser inscribed
                // tessellation of the uncut base operand.
                let refined_tol = audit_tol.max(combined_extent * 2.0e-4).min(op_tol);
                if refined_tol < op_tol {
                    va = solid_signed_volume(solid0, refined_tol).abs();
                    slack = 2.0e-2 * va.max(vb).max(1.0e-12);
                }
            }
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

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

fn solid_conservative_outer_bounds<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
) -> BoundingBox<Point3> {
    super::faces_conservative_outer_bounds(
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
type TriangulatedOut = Solid<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>;

struct WindingOperand {
    bounds: BoundingBox<Point3>,
    vertices: Box<[Point3]>,
    triangles: Box<[[usize; 3]]>,
    winding: WindingMesh,
    shift: isize,
    available: bool,
}

impl WindingOperand {
    /// Classifies `point` as inside this operand, accounting for an inverted
    /// shell representing a complement. Returns `None` for non-finite or
    /// ambiguous winding values.
    fn inside_at(&self, point: Point3) -> Option<bool> {
        if !self.available {
            return None;
        }
        let winding = self.winding.winding_number(point);
        if !winding.is_finite() {
            return None;
        }
        let value = winding + self.shift as f64;
        if (value.round() - value).abs() > 0.2 {
            return None;
        }
        Some(value >= 0.5)
    }

    /// Classifies `point` as inside the geometric support of the operand
    /// regardless of shell orientation; `difference` subtracts this support
    /// even when the cutter shell is inverted.
    fn support_inside_at(&self, point: Point3) -> Option<bool> {
        if !self.available {
            return None;
        }
        let winding = self.winding.winding_number(point);
        if !winding.is_finite() {
            return None;
        }
        let value = winding.abs();
        if (value.round() - value).abs() > 0.2 {
            return None;
        }
        Some(value >= 0.5)
    }
}

fn build_winding_mesh<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
    tol: f64,
    weld_tol: f64,
) -> Option<(WindingAuditMesh, f64)> {
    const MAX_WINDING_TRIANGLES: usize = 131_072;
    let triangulated = solid.triangulation_with_options(TessellationOptions {
        tolerance: tol,
        repair_collapsed_poles: false,
        ..Default::default()
    });
    let triangle_count = triangulated
        .boundaries()
        .iter()
        .flat_map(|shell| shell.face_iter())
        .filter_map(|face| face.surface())
        .map(|mesh| mesh.faces().triangle_iter().count())
        .try_fold(0usize, |sum, count| {
            sum.checked_add(count)
                .filter(|total| *total <= MAX_WINDING_TRIANGLES)
        })?;
    if triangle_count == 0 {
        return None;
    }
    let signed_volume = signed_volume_from_triangulated(&triangulated);
    let (vertices, triangles, winding, _) =
        build_winding_mesh_from_triangulated(&triangulated, false, weld_tol, 0.0, 0.0);
    // Compact audit triangle buffers in place via `Vec::into_boxed_slice`.
    Some((
        (
            vertices.into_boxed_slice(),
            triangles.into_boxed_slice(),
            winding,
        ),
        signed_volume,
    ))
}

fn prepare_winding_operand<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
    tol: f64,
    weld_tol: f64,
) -> WindingOperand {
    let bounds = solid_geometric_bounds(solid);
    match build_winding_mesh(solid, tol, weld_tol) {
        Some(((vertices, triangles, winding), signed_volume)) => WindingOperand {
            bounds,
            vertices,
            triangles,
            winding,
            shift: isize::from(signed_volume < 0.0),
            available: true,
        },
        None => WindingOperand {
            bounds,
            vertices: Box::new([]),
            triangles: Box::new([]),
            winding: WindingMesh::new(&[], &[]),
            shift: 0,
            available: false,
        },
    }
}

/// Probes whether `solid0` and `solid1` share at least one strictly interior
/// point using the prebuilt winding meshes reused by the audit.
fn operands_share_interior_prepared(op0: &WindingOperand, op1: &WindingOperand) -> bool {
    if !op0.available || !op1.available {
        return false;
    }
    if bounds_disjoint(&op0.bounds, &op1.bounds) {
        return false;
    }
    if op0.vertices.is_empty()
        || op1.vertices.is_empty()
        || op0.triangles.is_empty()
        || op1.triangles.is_empty()
    {
        return false;
    }
    let extent = op0.bounds.diameter().max(op1.bounds.diameter()).max(1.0);
    let probe_against = |own: &WindingOperand, other: &WindingOperand| {
        let stride = own.triangles.len().div_ceil(128).max(1);
        for triangle in own.triangles.iter().step_by(stride) {
            let [a, b, c] = triangle.map(|index| own.vertices[index]);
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
                    probe[axis] < other.bounds.min()[axis] || probe[axis] > other.bounds.max()[axis]
                }) {
                    continue;
                }
                if own.inside_at(probe) == Some(true) && other.inside_at(probe) == Some(true) {
                    return true;
                }
            }
        }
        false
    };
    probe_against(op1, op0) || probe_against(op0, op1)
}

struct FaceProbe {
    point: Point3,
    normal: Vector3,
    local_scale: f64,
}

fn collect_face_probes(triangulated: &TriangulatedOut, flipped: bool) -> Box<[FaceProbe]> {
    // Keep the set-membership audit bounded on long multi-cut chains (for
    // example a panel with 108 sequential slot cuts) while still covering
    // many independent faces per Boolean.
    const MAX_PROBES: usize = 16;
    let mut probes: Vec<FaceProbe> = Vec::new();
    for shell in triangulated.boundaries() {
        for face in shell.face_iter() {
            let Some(mesh) = face.surface() else {
                continue;
            };
            let positions = mesh.positions();
            let mut min = [f64::INFINITY; 3];
            let mut max = [f64::NEG_INFINITY; 3];
            for point in positions {
                let coords = [point.x, point.y, point.z];
                for axis in 0..3 {
                    min[axis] = min[axis].min(coords[axis]);
                    max[axis] = max[axis].max(coords[axis]);
                }
            }
            let diagonal =
                ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2))
                    .sqrt();
            if !(diagonal.is_finite() && diagonal > 0.0) {
                continue;
            }
            let local_scale = (0..3)
                .map(|axis| max[axis] - min[axis])
                .filter(|extent| *extent > diagonal * 1.0e-12)
                .fold(f64::INFINITY, f64::min);
            let local_scale = if local_scale.is_finite() && local_scale > 0.0 {
                local_scale
            } else {
                diagonal
            };
            let face_flip = !face.orientation() ^ flipped;
            let mut best: Option<(f64, Point3, Vector3)> = None;
            for triangle in mesh.faces().triangle_iter() {
                let Some(a) = positions.get(triangle[0].pos) else {
                    continue;
                };
                let Some(b) = positions.get(triangle[1].pos) else {
                    continue;
                };
                let Some(c) = positions.get(triangle[2].pos) else {
                    continue;
                };
                let cross = (b - a).cross(c - a);
                let area2 = cross.magnitude();
                if !area2.is_finite() || area2 <= 0.0 {
                    continue;
                }
                if best.is_none_or(|(best_area, _, _)| area2 > best_area) {
                    let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
                    let normal = if face_flip {
                        -cross / area2
                    } else {
                        cross / area2
                    };
                    best = Some((area2, centroid, normal));
                }
            }
            if let Some((_, point, normal)) = best {
                probes.push(FaceProbe {
                    point,
                    normal,
                    local_scale,
                });
            }
        }
    }
    if probes.len() > MAX_PROBES {
        let stride = probes.len().div_ceil(MAX_PROBES).max(1);
        probes = probes.into_iter().step_by(stride).collect();
    }
    probes.into_boxed_slice()
}

// INVARIANT (WHY): For every representative non-degenerate output face, the
// point just behind the outward unit normal must satisfy the operand
// set-membership predicate for `A op B`, while the point just in front must
// not; a reversed or misclassified face shell is rejected fail-closed. Probes
// reuse the operand winding meshes already built for interior sharing, shrink
// the locally adaptive offset (`delta`, `delta / 4`, `delta / 16`), and skip
// thin-wall/ambiguous samples instead of rejecting valid micro-offset solids.
// Guarded by `stage3a_hotfix_boolean_audit::set_membership_audit_rejects_inverted_shell_and_passes_thin_walls`
// and `stage3a_boolean_deep_cuts::micro_penetration_union_general`.
fn set_membership_audit(
    operation: &'static str,
    op: BooleanOp,
    triangulated: &TriangulatedOut,
    flipped: bool,
    op0: &WindingOperand,
    op1: &WindingOperand,
) -> std::result::Result<(), ShapeOpsError> {
    if !op0.available || !op1.available {
        return Ok(());
    }
    let probes = collect_face_probes(triangulated, flipped);
    if probes.is_empty() {
        return Ok(());
    }
    let mut budget = ComputeBudget::ssi_default();
    let Ok(mut _budget_guard) = budget.enter_depth() else {
        return Err(ShapeOpsError::InvalidOutputGeometry {
            operation,
            reason: "output set-membership audit budget exceeded",
        });
    };
    let contains = |inside0: bool, inside1: bool| match op {
        BooleanOp::And => inside0 && inside1,
        BooleanOp::Or => inside0 || inside1,
        BooleanOp::Difference => inside0 && !inside1,
    };
    for probe in probes.iter() {
        _budget_guard
            .charge_step()
            .map_err(|_| ShapeOpsError::InvalidOutputGeometry {
                operation,
                reason: "output set-membership audit budget exceeded",
            })?;
        let base_delta = probe.local_scale * 0.01;
        if !(base_delta.is_finite() && base_delta > 0.0) {
            continue;
        }
        let mut passed = false;
        let mut saw_flipped = false;
        for scale in [1.0_f64, 0.25, 0.0625] {
            let delta = base_delta * scale;
            let p_in = probe.point - probe.normal * delta;
            let p_out = probe.point + probe.normal * delta;
            let (Some(i0_in), Some(i0_out), Some(i1_in), Some(i1_out)) = (
                op0.inside_at(p_in),
                op0.inside_at(p_out),
                match op {
                    BooleanOp::Difference => op1.support_inside_at(p_in),
                    _ => op1.inside_at(p_in),
                },
                match op {
                    BooleanOp::Difference => op1.support_inside_at(p_out),
                    _ => op1.inside_at(p_out),
                },
            ) else {
                continue;
            };
            let inside_in = contains(i0_in, i1_in);
            let inside_out = contains(i0_out, i1_out);
            if inside_in && !inside_out {
                passed = true;
                break;
            }
            if !inside_in && inside_out {
                saw_flipped = true;
            }
        }
        if !passed && saw_flipped {
            return Err(ShapeOpsError::InvalidOutputGeometry {
                operation,
                reason: "output face violates operand set-membership classification",
            });
        }
    }
    Ok(())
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
    let mut triangulated_out: Option<TriangulatedOut> = None;
    let mut triangulated_flipped = false;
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
            triangulated_flipped = flip;
            triangulated_out = Some(triangulated);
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
    let triangulated = match triangulated_out {
        Some(triangulated) => triangulated,
        None => out.triangulation_with_options(TessellationOptions {
            tolerance: audit_tol,
            repair_collapsed_poles: false,
            ..Default::default()
        }),
    };
    let bounds0 = solid_geometric_bounds(solid0);
    let bounds1 = solid_geometric_bounds(solid1);
    let combined_extent = bounds0.diameter().max(bounds1.diameter()).max(out_extent);
    let op_tol = (combined_extent * 2.0e-3).max(1.0e-6);
    let _ = tol;
    let operand_extent = bounds0.diameter().max(bounds1.diameter()).max(1.0);
    let operand_weld_tol = (operand_extent * 1.0e-8).max(1.0e-12);
    let operand0 = prepare_winding_operand(solid0, op_tol, operand_weld_tol);
    let operand1 = prepare_winding_operand(solid1, op_tol, operand_weld_tol);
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
            if v_out >= va + vb - overlap_eps
                && operands_share_interior_prepared(&operand0, &operand1)
            {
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
                && operands_share_interior_prepared(&operand0, &operand1)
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
                let outer0 = solid_conservative_outer_bounds(solid0);
                let outer1 = solid_conservative_outer_bounds(solid1);
                if !out_bounds.is_empty() && !outer0.is_empty() && !outer1.is_empty() {
                    let aabb_margin = combined_extent * 1.0e-2 + tol * 10.0;
                    let omin = out_bounds.min();
                    let omax = out_bounds.max();
                    let (b0min, b0max) = (outer0.min(), outer0.max());
                    let (b1min, b1max) = (outer1.min(), outer1.max());
                    let exceeds = omin.x < b0min.x.max(b1min.x) - aabb_margin
                        || omin.y < b0min.y.max(b1min.y) - aabb_margin
                        || omin.z < b0min.z.max(b1min.z) - aabb_margin
                        || omax.x > b0max.x.min(b1max.x) + aabb_margin
                        || omax.y > b0max.y.min(b1max.y) + aabb_margin
                        || omax.z > b0max.z.min(b1max.z) + aabb_margin;
                    if exceeds {
                        return Err(ShapeOpsError::InvalidOutputGeometry {
                            operation,
                            reason: "intersection bounds exceed operand bounds",
                        });
                    }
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
                    && operands_share_interior_prepared(&operand0, &operand1)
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
                && operands_share_interior_prepared(&operand0, &operand1)
            {
                return Err(ShapeOpsError::NoEffectiveIntersection { operation });
            }
        }
    }
    set_membership_audit(
        operation,
        op,
        &triangulated,
        triangulated_flipped,
        &operand0,
        &operand1,
    )?;
    Ok(out)
}

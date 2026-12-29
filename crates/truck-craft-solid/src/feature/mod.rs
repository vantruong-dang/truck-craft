//! General feature operators built on the canonical kernel spine.
//!
//! The module provides two feature-level operations that terminate on an
//! existing face or on the first solid wall encountered along a drill axis:
//! [`extrude_up_to_face`] and [`drill_hole_to_next_face`]. Both operations are
//! deterministic, compute in a [`CanonicalFrame`] normalized for SE(3) and
//! uniform-scale invariance, and seal their output through the strict
//! kernel-spine post-audit.

use std::f64::consts::TAU;

use truck_craft_core::tolerance::TOLERANCE;
use truck_craft_geometry::prelude::*;
use truck_craft_geometry::spine::ComputeBudget;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::{
    AnalyticSurfaceKind, Face as ModelFace, Shell as ModelShell, Solid as ModelSolid,
    Surface as ModelSurface, builder, face_analytic_carrier, primitive,
};
use truck_craft_topology::FaceId;

use crate::direct_edit::SolidError;
use crate::direct_edit::require_closed_solid;
use crate::post_audit::{
    AuditFailure, AuditPolicy, UnauditedSolid, build_winding_mesh_from_triangulated,
    signed_volume_from_triangulated,
};

type SolidResult<T> = std::result::Result<T, SolidError>;
type ModelFaceId = FaceId<ModelSurface>;

/// Characteristic extent of the normalized canonical working frame.
const LOCAL_EXTENT: f64 = 20.0;
/// Number of angular samples on each radial ring of the drill footprint.
const DRILL_ANGULAR_SAMPLES: usize = 16;
/// Radial fractions sampled across the drill footprint.
const DRILL_RADIAL_FRACTIONS: [f64; 2] = [0.5, 1.0];
/// Relative tolerance for parallel ray-triangle tests.
const RAY_PARALLEL_TOLERANCE: f64 = 1.0e-12;
/// Relative barycentric tolerance for ray-triangle containment.
const RAY_BARYCENTRIC_TOLERANCE: f64 = 1.0e-9;
/// Relative tolerance for analytic carrier equivalence checks.
const CARRIER_DIRECTION_TOLERANCE: f64 = 1.0e-6;

// INVARIANT (WHY): Every feature output must be sealed with the strict
// kernel-spine post-audit so open shells, non-manifold edges, T-junctions,
// inconsistent geometry, inverted shells, or non-positive volume can never
// leak to callers as a silent wrong solid. Guarded by the clean 0/0/0 and
// SI == 0 assertions in `stage2g_c1a_feature_operators`.
fn seal_feature_solid(solid: ModelSolid) -> SolidResult<ModelSolid> {
    UnauditedSolid::new(solid)
        .audit_and_seal(&AuditPolicy::strict())
        .map_err(|failure| {
            SolidError::InvalidOutput(match failure {
                AuditFailure::OpenBoundary(_) => "feature output has open boundary edges",
                AuditFailure::NonManifold(_) => "feature output has non-manifold edges",
                AuditFailure::TJunction(_) => "feature output has T-junction defects",
                AuditFailure::GeometricInconsistent => {
                    "feature output is not geometrically consistent"
                }
                // INVARIANT (WHY): Edge-surface drift from a feature output
                // must map to a typed solid error instead of leaking as a
                // silent wrong solid. Guarded by
                // `stage2g_3_chaining_acid_audit::chaining_memory_stays_bounded`.
                AuditFailure::EdgeSurfaceDeviation { .. } => {
                    "feature output edge deviates from adjacent face carriers"
                }
                AuditFailure::NonPositiveVolume(_) => {
                    "feature output has non-positive signed volume"
                }
            })
        })
}

fn finite_point(point: Point3) -> bool {
    point.x.is_finite() && point.y.is_finite() && point.z.is_finite()
}

fn finite_vector(vector: Vector3) -> bool {
    vector.x.is_finite() && vector.y.is_finite() && vector.z.is_finite()
}

fn normalize_direction(direction: Vector3, label: &'static str) -> SolidResult<Vector3> {
    if !finite_vector(direction) {
        return Err(SolidError::InvalidParameter(label));
    }
    let magnitude = direction.magnitude();
    if !magnitude.is_finite() || magnitude <= TOLERANCE {
        return Err(SolidError::InvalidParameter(label));
    }
    let unit = direction / magnitude;
    if !finite_vector(unit) {
        return Err(SolidError::InvalidParameter(label));
    }
    Ok(unit)
}

fn world_to_canonical_matrix(frame: &CanonicalFrame) -> Matrix4 {
    let inv = frame.inv_scale();
    let axis_x = frame.axis_x();
    let axis_y = frame.axis_y();
    let axis_z = frame.axis_z();
    let origin = frame.origin().to_vec();
    let col0 = Vector3::new(axis_x.x, axis_y.x, axis_z.x) * inv;
    let col1 = Vector3::new(axis_x.y, axis_y.y, axis_z.y) * inv;
    let col2 = Vector3::new(axis_x.z, axis_y.z, axis_z.z) * inv;
    let translation =
        Vector3::new(axis_x.dot(origin), axis_y.dot(origin), axis_z.dot(origin)) * -inv;
    Matrix4::from_cols(
        col0.extend(0.0),
        col1.extend(0.0),
        col2.extend(0.0),
        translation.extend(1.0),
    )
}

fn canonical_to_world_matrix(frame: &CanonicalFrame) -> Matrix4 {
    let scale = frame.scale();
    Matrix4::from_cols(
        (frame.axis_x() * scale).extend(0.0),
        (frame.axis_y() * scale).extend(0.0),
        (frame.axis_z() * scale).extend(0.0),
        frame.origin().to_vec().extend(1.0),
    )
}

fn extend_surface_samples(surface: &ModelSurface, bounds: &mut BoundingBox<Point3>) {
    let (u_range, v_range) = surface.try_range_tuple();
    let u_range = u_range.unwrap_or((0.0, 1.0));
    let v_range = v_range.unwrap_or((0.0, 1.0));
    const SAMPLES: usize = 4;
    for iu in 0..=SAMPLES {
        let u = u_range.0 + (u_range.1 - u_range.0) * (iu as f64 / SAMPLES as f64);
        for iv in 0..=SAMPLES {
            let v = v_range.0 + (v_range.1 - v_range.0) * (iv as f64 / SAMPLES as f64);
            let point = surface.evaluate(u, v);
            if finite_point(point) {
                bounds.push(point);
            }
        }
    }
}

fn visit_face_points(face: &ModelFace, mut visit: impl FnMut(Point3)) {
    let mut has_boundary = false;
    for wire in face.boundaries() {
        for edge in wire.edge_iter() {
            has_boundary = true;
            visit(edge.front().point());
            visit(edge.back().point());
            let curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            const EDGE_SAMPLES: usize = 4;
            for index in 1..EDGE_SAMPLES {
                let t = t0 + (t1 - t0) * (index as f64 / EDGE_SAMPLES as f64);
                let point = curve.evaluate(t);
                if finite_point(point) {
                    visit(point);
                }
            }
        }
    }
    if !has_boundary {
        let mut bounds = BoundingBox::<Point3>::new();
        extend_surface_samples(&face.surface(), &mut bounds);
        if !bounds.is_empty() {
            for point in [
                bounds.min(),
                bounds.max(),
                Point3::new(bounds.min().x, bounds.min().y, bounds.max().z),
                Point3::new(bounds.min().x, bounds.max().y, bounds.min().z),
                Point3::new(bounds.max().x, bounds.min().y, bounds.min().z),
                Point3::new(bounds.max().x, bounds.max().y, bounds.min().z),
                Point3::new(bounds.max().x, bounds.min().y, bounds.max().z),
                Point3::new(bounds.min().x, bounds.max().y, bounds.max().z),
            ] {
                visit(point);
            }
        }
    }
}

fn face_bounds(face: &ModelFace) -> BoundingBox<Point3> {
    let mut bounds = BoundingBox::<Point3>::new();
    visit_face_points(face, |point| bounds.push(point));
    bounds
}

fn shell_bounds(shell: &ModelShell) -> BoundingBox<Point3> {
    let mut bounds = BoundingBox::<Point3>::new();
    for face in shell.face_iter() {
        visit_face_points(face, |point| bounds.push(point));
    }
    bounds
}

fn solid_bounds(solid: &ModelSolid) -> BoundingBox<Point3> {
    let mut bounds = BoundingBox::<Point3>::new();
    for shell in solid.boundaries() {
        for face in shell.face_iter() {
            visit_face_points(face, |point| bounds.push(point));
        }
    }
    bounds
}

fn face_center(face: &ModelFace) -> SolidResult<Point3> {
    let mut sum = Vector3::zero();
    let mut count = 0_usize;
    for vertex in face.vertex_iter() {
        sum += vertex.point().to_vec();
        count += 1;
    }
    if count == 0 {
        return Err(SolidError::InvalidParameter(
            "profile face has no boundary vertices",
        ));
    }
    let point = Point3::from_vec(sum / count as f64);
    if !finite_point(point) {
        return Err(SolidError::InvalidParameter(
            "profile face center is not finite",
        ));
    }
    Ok(point)
}

fn point_in_wire_loops(point: (f64, f64), loops: &[Vec<(f64, f64)>]) -> bool {
    let mut inside = false;
    for loop_points in loops {
        if loop_points.len() < 2 {
            continue;
        }
        for index in 0..loop_points.len() {
            let start = loop_points[index];
            let end = loop_points[(index + 1) % loop_points.len()];
            let crosses = (start.1 > point.1) != (end.1 > point.1);
            if crosses {
                let t = (point.1 - start.1) / (end.1 - start.1);
                let x = start.0 + t * (end.0 - start.0);
                if x > point.0 {
                    inside = !inside;
                }
            }
        }
    }
    inside
}

fn profile_footprint_points(face: &ModelFace) -> SolidResult<Vec<Point3>> {
    let plane = match face_analytic_carrier(face) {
        Some(AnalyticSurfaceKind::Plane(plane)) => plane,
        _ => {
            return Err(SolidError::UnsupportedSurface("profile face is not planar"));
        }
    };
    const EDGE_SAMPLES: usize = 8;
    const GRID: usize = 7;
    let mut samples = Vec::<Point3>::new();
    let mut loops = Vec::<Vec<(f64, f64)>>::new();
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for wire in face.boundaries() {
        let mut loop_points = Vec::<(f64, f64)>::new();
        for edge in wire.edge_iter() {
            let curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            for index in 0..EDGE_SAMPLES {
                let t = t0 + (t1 - t0) * (index as f64 / EDGE_SAMPLES as f64);
                let point = curve.evaluate(t);
                if !finite_point(point) {
                    continue;
                }
                let uv = plane.parameter(point);
                if !uv.x.is_finite() || !uv.y.is_finite() {
                    continue;
                }
                loop_points.push((uv.x, uv.y));
                min_u = min_u.min(uv.x);
                max_u = max_u.max(uv.x);
                min_v = min_v.min(uv.y);
                max_v = max_v.max(uv.y);
                samples.push(point);
            }
        }
        if loop_points.len() >= 3 {
            loops.push(loop_points);
        }
    }
    if samples.is_empty() || !min_u.is_finite() {
        return Err(SolidError::InvalidParameter(
            "profile face has no boundary geometry",
        ));
    }
    let axis_u = plane.axis_u();
    let axis_v = plane.axis_v();
    let origin = plane.origin();
    for iu in 1..GRID {
        let u = min_u + (max_u - min_u) * (iu as f64 / GRID as f64);
        for iv in 1..GRID {
            let v = min_v + (max_v - min_v) * (iv as f64 / GRID as f64);
            if point_in_wire_loops((u, v), &loops) {
                let point = origin + axis_u * u + axis_v * v;
                if finite_point(point) {
                    samples.push(point);
                }
            }
        }
    }
    Ok(samples)
}

fn find_target_face(target_body: &ModelSolid, face_id: ModelFaceId) -> SolidResult<ModelFace> {
    target_body
        .face_iter()
        .find(|face| face.id() == face_id)
        .cloned()
        .ok_or(SolidError::InvalidSelection(
            "target face id is not present on target body",
        ))
}

fn profile_plane_normal(face: &ModelFace) -> SolidResult<Vector3> {
    let plane = match face_analytic_carrier(face) {
        Some(AnalyticSurfaceKind::Plane(plane)) => plane,
        _ => {
            return Err(SolidError::UnsupportedSurface(
                "extrude_up_to_face requires a planar profile face",
            ));
        }
    };
    let mut normal = plane.normal().normalize();
    if !face.orientation() {
        normal = -normal;
    }
    if !finite_vector(normal) {
        return Err(SolidError::InvalidParameter(
            "profile face normal is not finite",
        ));
    }
    Ok(normal)
}

fn surface_contains_point(surface: &ModelSurface, point: Point3, tol: f64) -> bool {
    surface
        .search_nearest_parameter(point, None, 64)
        .and_then(|(u, v)| {
            let projected = surface.evaluate(u, v);
            let distance = projected.distance(point);
            (finite_point(projected) && distance.is_finite()).then_some(distance <= tol)
        })
        .unwrap_or(false)
}

fn carrier_matches(
    candidate: &AnalyticSurfaceKind,
    target: &AnalyticSurfaceKind,
    tol: f64,
) -> bool {
    match (candidate, target) {
        (AnalyticSurfaceKind::Plane(lhs), AnalyticSurfaceKind::Plane(rhs)) => {
            let lhs_normal = lhs.normal().normalize();
            let rhs_normal = rhs.normal().normalize();
            lhs_normal.cross(rhs_normal).magnitude() <= CARRIER_DIRECTION_TOLERANCE
                && (rhs.origin() - lhs.origin()).dot(rhs_normal).abs() <= tol
        }
        (AnalyticSurfaceKind::Cylindrical(lhs), AnalyticSurfaceKind::Cylindrical(rhs)) => {
            let lhs_axis = lhs.axis().normalize();
            let rhs_axis = rhs.axis().normalize();
            let offset = rhs.origin() - lhs.origin();
            let perpendicular = offset - lhs_axis * offset.dot(lhs_axis);
            lhs_axis.dot(rhs_axis).abs() >= 1.0 - CARRIER_DIRECTION_TOLERANCE
                && (lhs.radius() - rhs.radius()).abs() <= tol
                && perpendicular.magnitude() <= tol
        }
        (AnalyticSurfaceKind::Spherical(lhs), AnalyticSurfaceKind::Spherical(rhs)) => {
            (lhs.radius() - rhs.radius()).abs() <= tol && lhs.center().distance(rhs.center()) <= tol
        }
        _ => false,
    }
}

fn face_matches_target_surface(candidate: &ModelFace, target: &ModelFace, tol: f64) -> bool {
    if let (Some(lhs), Some(rhs)) = (
        face_analytic_carrier(candidate),
        face_analytic_carrier(target),
    ) && carrier_matches(&lhs, &rhs, tol)
    {
        return true;
    }
    candidate_face_samples_on_surface(candidate, target, tol)
}

fn candidate_face_samples_on_surface(candidate: &ModelFace, target: &ModelFace, tol: f64) -> bool {
    let target_surface = target.surface();
    let mut checked = 0_usize;
    let mut all_match = true;
    visit_face_points(candidate, |point| {
        if checked < 64 {
            checked += 1;
            if !surface_contains_point(&target_surface, point, tol) {
                all_match = false;
            }
        }
    });
    all_match && checked > 0
}

fn shell_touches_target_face(shell: &ModelShell, target: &ModelFace, tol: f64) -> bool {
    shell
        .face_iter()
        .any(|face| face_matches_target_surface(face, target, tol))
}

fn shell_contains_point(shell: &ModelShell, point: Point3) -> bool {
    let single = ModelSolid::new_unchecked(vec![shell.clone()]);
    let triangulated = single.triangulation((LOCAL_EXTENT * 1.0e-3).clamp(TOLERANCE, 0.05));
    let weld_tol = (LOCAL_EXTENT * 1.0e-8).max(1.0e-12);
    let (_, _, winding, _) =
        build_winding_mesh_from_triangulated(&triangulated, false, weld_tol, 0.0, 0.0);
    let value = winding.winding_number(point);
    value.is_finite() && value > 0.5
}

fn select_profile_side_shell(
    external: &ModelSolid,
    profile_local_min_z: f64,
    tol: f64,
) -> SolidResult<ModelShell> {
    let mut best: Option<(usize, f64)> = None;
    for (index, shell) in external.boundaries().iter().enumerate() {
        let bounds = shell_bounds(shell);
        if bounds.is_empty() {
            continue;
        }
        let min_z = bounds.min().z;
        let replace =
            best.is_none_or(|(_, previous)| min_z.total_cmp(&previous) == std::cmp::Ordering::Less);
        if replace {
            best = Some((index, min_z));
        }
    }
    let Some((index, min_z)) = best else {
        return Err(SolidError::IntersectionFailed(
            "extrusion subtraction produced no shell",
        ));
    };
    if min_z > profile_local_min_z + 10.0 * tol {
        return Err(SolidError::IntersectionFailed(
            "extruded shell is detached from the profile",
        ));
    }
    let shell = external
        .boundaries()
        .get(index)
        .cloned()
        .ok_or(SolidError::IntersectionFailed(
            "extruded shell index is out of range",
        ))?;
    Ok(shell)
}

// INVARIANT (WHY): An extrusion up-to-face must run in a scale-normalized
// canonical frame, stop exactly at the selected target face for the entire
// profile footprint, reject rear-face or missed-target selections fail-closed,
// and fuse the trimmed pad with the target body into one sealed solid;
// otherwise a wrong selection could leak a stray overrun shell or silently
// produce an unattached or over-extruded body. Guarded by
// `stage2g_c1a_feature_operators::extrude_up_to_face_generalized_3axis`.
/// Extrudes a planar profile face along `direction` until it terminates on the
/// target face of `target_body`, and returns the target body fused with the
/// resulting pad.
///
/// The profile face's orientation is normalized so the extruded pad is
/// positively oriented. The selected `target_face_id` must be the face met by
/// the extrusion across the whole profile footprint; selecting a rear face or
/// a face that the extrusion misses returns an error.
///
/// # Errors
///
/// Returns [`SolidError`] if the direction or profile is invalid, the target
/// face is unknown or behind the profile, the extrusion misses or only
/// partially reaches the selected face, the Boolean operations fail, or the
/// sealed output fails the strict post-audit.
pub fn extrude_up_to_face(
    profile_face: &ModelFace,
    direction: Vector3,
    target_body: &ModelSolid,
    target_face_id: ModelFaceId,
) -> SolidResult<ModelSolid> {
    require_closed_solid(target_body)?;
    let direction =
        normalize_direction(direction, "extrusion direction must be finite and non-zero")?;
    let normal = profile_plane_normal(profile_face)?;
    if normal.dot(direction).abs() <= TOLERANCE {
        return Err(SolidError::InvalidParameter(
            "extrusion direction must not lie in the profile plane",
        ));
    }
    let target_face = find_target_face(target_body, target_face_id)?;
    let profile_center = face_center(profile_face)?;
    let profile_bounds = face_bounds(profile_face);
    let target_bounds = solid_bounds(target_body);
    if profile_bounds.is_empty() {
        return Err(SolidError::InvalidParameter(
            "profile face has no finite boundary geometry",
        ));
    }
    if target_bounds.is_empty() {
        return Err(SolidError::InvalidParameter("target body is empty"));
    }
    let mut combined_bounds = profile_bounds;
    combined_bounds.push(target_bounds.min());
    combined_bounds.push(target_bounds.max());
    let diameter = combined_bounds.diameter();
    if !diameter.is_finite() || diameter <= TOLERANCE {
        return Err(SolidError::InvalidParameter(
            "extrusion inputs have degenerate bounds",
        ));
    }
    let frame_scale = (diameter / LOCAL_EXTENT).max(TOLERANCE);
    let frame = CanonicalFrame::from_axis_origin(profile_center, direction, frame_scale).ok_or(
        SolidError::InvalidParameter("invalid canonical extrusion frame"),
    )?;
    let world_to_local = world_to_canonical_matrix(&frame);
    let local_to_world = canonical_to_world_matrix(&frame);

    let profile_local = builder::transformed(profile_face, world_to_local);
    let target_local = builder::transformed(target_body, world_to_local);
    let target_face_local = builder::transformed(&target_face, world_to_local);
    let tol = (LOCAL_EXTENT * 1.0e-5).clamp(TOLERANCE, 0.05);

    let local_profile_bounds = face_bounds(&profile_local);
    let local_target_bounds = solid_bounds(&target_local);
    if local_profile_bounds.is_empty() || local_target_bounds.is_empty() {
        return Err(SolidError::InvalidParameter(
            "canonical extrusion inputs are empty",
        ));
    }
    let profile_min_z = local_profile_bounds.min().z;
    let target_max_z = local_target_bounds.max().z;
    if target_max_z <= profile_min_z + tol {
        return Err(SolidError::InvalidParameter(
            "target body lies behind the extrusion profile",
        ));
    }
    let axial_extent = (local_target_bounds.max().z - local_target_bounds.min().z).max(0.0);
    let margin = (0.1 * LOCAL_EXTENT)
        .max(0.25 * axial_extent)
        .max(10.0 * tol);
    let overrun = target_max_z - profile_min_z + margin;
    if !overrun.is_finite() || overrun <= tol {
        return Err(SolidError::InvalidParameter(
            "invalid extrusion overrun length",
        ));
    }

    let mut oriented_profile = profile_local.clone();
    if normal.dot(direction) > 0.0 {
        oriented_profile.invert();
    }
    let raw_pad: ModelSolid = builder::extrude(&oriented_profile, Vector3::unit_z() * overrun);
    if raw_pad.boundaries().is_empty() {
        return Err(SolidError::IntersectionFailed(
            "failed to extrude planar profile",
        ));
    }
    let raw_tol = (LOCAL_EXTENT * 1.0e-3).clamp(TOLERANCE, 0.05);
    let raw_triangulated = raw_pad.triangulation(raw_tol);
    let raw_volume = signed_volume_from_triangulated(&raw_triangulated);
    let raw_pad = if raw_volume.is_finite() && raw_volume < 0.0 {
        let mut inverted = raw_pad;
        inverted.not();
        inverted
    } else {
        raw_pad
    };
    if !raw_volume.is_finite() || raw_volume.abs() <= TOLERANCE {
        return Err(SolidError::InvalidOutput(
            "raw extruded pad has degenerate volume",
        ));
    }

    let external = crate::difference(&raw_pad, &target_local, tol).map_err(|_| {
        SolidError::IntersectionFailed("extrusion subtraction against target body failed")
    })?;
    if external.boundaries().is_empty() {
        return Err(SolidError::IntersectionFailed(
            "extrusion did not meet the target body",
        ));
    }
    let chosen_shell = select_profile_side_shell(&external, profile_min_z, tol)?;
    let profile_center_local = face_center(&profile_local)?;
    let selection_point = Point3::new(
        profile_center_local.x,
        profile_center_local.y,
        profile_min_z + 4.0 * tol,
    );
    if !shell_contains_point(&chosen_shell, selection_point) {
        return Err(SolidError::IntersectionFailed(
            "extruded shell does not contain the profile region",
        ));
    }
    let chosen_bounds = shell_bounds(&chosen_shell);
    if chosen_bounds.is_empty() {
        return Err(SolidError::IntersectionFailed(
            "trimmed extruded shell has no finite geometry",
        ));
    }
    if chosen_bounds.max().z > target_max_z + 0.5 * margin {
        return Err(SolidError::InvalidParameter(
            "extrusion misses the target body over part of the profile",
        ));
    }
    if !shell_touches_target_face(&chosen_shell, &target_face_local, 10.0 * tol) {
        return Err(SolidError::InvalidParameter(
            "extrusion terminates on a different face than the selected target face",
        ));
    }

    // INVARIANT (WHY): The fused body is built from a pad whose end cap lies
    // strictly inside the target body rather than from a pad already trimmed
    // flush to the target boundary. A flush coincident pad/target contact is a
    // degenerate Boolean union that can retain overlapping seam triangles,
    // whereas an interior stop gives positive overlap and a clean exact union.
    let footprint = profile_footprint_points(&profile_local)?;
    let target_mesh = build_solid_mesh(&target_local);
    if target_mesh.vertices.is_empty() || target_mesh.triangles.is_empty() {
        return Err(SolidError::IntersectionFailed(
            "target body could not be triangulated for extrusion termination",
        ));
    }
    let mut max_entry = f64::NEG_INFINITY;
    let mut min_exit = f64::INFINITY;
    let mut budget = ComputeBudget::ssi_default();
    for point in footprint {
        budget
            .charge_step()
            .map_err(|_| SolidError::IntersectionFailed("extrusion footprint budget exceeded"))?;
        let Some(intervals) = ray_solid_intervals(&target_mesh, point, Vector3::unit_z(), tol)
        else {
            return Err(SolidError::IntersectionFailed(
                "winding audit failed along the extrusion footprint",
            ));
        };
        let Some(&(entry, exit)) = intervals.iter().find(|&&(_, end)| end > tol) else {
            return Err(SolidError::InvalidParameter(
                "extrusion footprint does not intersect target material",
            ));
        };
        if entry < -tol {
            return Err(SolidError::InvalidParameter(
                "profile overlaps target material",
            ));
        }
        max_entry = max_entry.max(entry);
        min_exit = min_exit.min(exit);
    }
    let wall_depth = min_exit - max_entry;
    if !max_entry.is_finite()
        || !min_exit.is_finite()
        || wall_depth <= 8.0 * tol
        || max_entry <= tol
    {
        return Err(SolidError::InvalidParameter(
            "extrusion has no valid interior target stop depth",
        ));
    }
    let stop_depth = max_entry + 0.25 * wall_depth;
    if !stop_depth.is_finite() || stop_depth <= tol {
        return Err(SolidError::InvalidParameter("invalid extrusion stop depth"));
    }
    let mut short_pad: ModelSolid =
        builder::extrude(&oriented_profile, Vector3::unit_z() * stop_depth);
    if short_pad.boundaries().is_empty() {
        return Err(SolidError::IntersectionFailed(
            "failed to extrude terminating pad",
        ));
    }
    let short_tol = (LOCAL_EXTENT * 1.0e-3).clamp(TOLERANCE, 0.05);
    let short_tri = short_pad.triangulation(short_tol);
    let short_volume = signed_volume_from_triangulated(&short_tri);
    if !short_volume.is_finite() || short_volume.abs() <= TOLERANCE {
        return Err(SolidError::InvalidOutput(
            "terminating extruded pad has degenerate volume",
        ));
    }
    if short_volume < 0.0 {
        short_pad.not();
    }
    let joined_local = crate::or(&target_local, &short_pad, tol)
        .map_err(|_| SolidError::IntersectionFailed("extrusion fusion with target body failed"))?;
    if joined_local.boundaries().is_empty() {
        return Err(SolidError::IntersectionFailed(
            "extrusion fusion produced an empty solid",
        ));
    }
    let world_result = builder::transformed(&joined_local, local_to_world);
    seal_feature_solid(world_result)
}

fn ray_triangle_intersection(
    origin: Point3,
    direction: Vector3,
    a: Point3,
    b: Point3,
    c: Point3,
) -> Option<f64> {
    let edge1 = b - a;
    let edge2 = c - a;
    let pvec = direction.cross(edge2);
    let det = edge1.dot(pvec);
    let scale = edge1.magnitude() * edge2.magnitude();
    if !det.is_finite() || scale <= 0.0 || det.abs() <= RAY_PARALLEL_TOLERANCE * scale {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - a;
    let u = tvec.dot(pvec) * inv_det;
    if !u.is_finite() || u < -RAY_BARYCENTRIC_TOLERANCE || u > 1.0 + RAY_BARYCENTRIC_TOLERANCE {
        return None;
    }
    let qvec = tvec.cross(edge1);
    let v = direction.dot(qvec) * inv_det;
    if !v.is_finite() || v < -RAY_BARYCENTRIC_TOLERANCE || u + v > 1.0 + RAY_BARYCENTRIC_TOLERANCE {
        return None;
    }
    let t = edge2.dot(qvec) * inv_det;
    t.is_finite().then_some(t)
}

struct DrillMesh {
    vertices: Vec<Point3>,
    triangles: Vec<[usize; 3]>,
    winding: WindingMesh,
    volume: f64,
}

fn build_solid_mesh(solid: &ModelSolid) -> DrillMesh {
    let mesh_tol = (LOCAL_EXTENT * 5.0e-4).clamp(TOLERANCE, 0.05);
    let triangulated = solid.triangulation(mesh_tol);
    let volume = signed_volume_from_triangulated(&triangulated);
    let weld_tol = (LOCAL_EXTENT * 1.0e-8).max(1.0e-12);
    let (vertices, triangles, winding, _) =
        build_winding_mesh_from_triangulated(&triangulated, false, weld_tol, 0.0, 0.0);
    DrillMesh {
        vertices,
        triangles,
        winding,
        volume,
    }
}

fn ray_solid_intervals(
    mesh: &DrillMesh,
    origin: Point3,
    direction: Vector3,
    tol: f64,
) -> Option<Vec<(f64, f64)>> {
    let mut hits = Vec::<f64>::new();
    for triangle in &mesh.triangles {
        let [a, b, c] = triangle.map(|index| mesh.vertices[index]);
        if let Some(t) = ray_triangle_intersection(origin, direction, a, b, c) {
            hits.push(t);
        }
    }
    if hits.len() < 2 {
        return Some(Vec::new());
    }
    hits.sort_by(f64::total_cmp);
    let mut unique = Vec::<f64>::new();
    for t in hits {
        if unique
            .last()
            .is_none_or(|&previous| (t - previous).abs() > tol)
        {
            unique.push(t);
        }
    }
    let mut intervals = Vec::<(f64, f64)>::new();
    for window in unique.windows(2) {
        let (start, end) = (window[0], window[1]);
        if end - start <= 2.0 * tol {
            continue;
        }
        let midpoint = origin + direction * (0.5 * (start + end));
        let winding = mesh.winding.winding_number(midpoint);
        if !winding.is_finite() {
            return None;
        }
        if winding > 0.5 {
            intervals.push((start, end));
        }
    }
    Some(intervals)
}

fn drill_footprint_xy(radius: f64) -> Vec<(f64, f64)> {
    let mut samples = Vec::with_capacity(1 + DRILL_RADIAL_FRACTIONS.len() * DRILL_ANGULAR_SAMPLES);
    samples.push((0.0, 0.0));
    for &fraction in &DRILL_RADIAL_FRACTIONS {
        for index in 0..DRILL_ANGULAR_SAMPLES {
            let angle = TAU * (index as f64 / DRILL_ANGULAR_SAMPLES as f64);
            samples.push((
                radius * fraction * angle.cos(),
                radius * fraction * angle.sin(),
            ));
        }
    }
    samples
}

fn result_has_tool_cylinder(result: &ModelSolid, radius: f64, tol: f64) -> bool {
    let radial_tol = (10.0 * tol).max(radius * 1.0e-6);
    result.face_iter().any(|face| {
        matches!(
            face_analytic_carrier(face),
            Some(AnalyticSurfaceKind::Cylindrical(cylinder))
                if cylinder.axis().normalize().dot(Vector3::unit_z()).abs()
                    >= 1.0 - CARRIER_DIRECTION_TOLERANCE
                    && (cylinder.radius() - radius).abs() <= radial_tol
                    && {
                        let offset = cylinder.origin().to_vec();
                        let perpendicular =
                            offset - Vector3::unit_z() * offset.dot(Vector3::unit_z());
                        perpendicular.magnitude() <= radial_tol
                    }
        )
    })
}

// INVARIANT (WHY): A drill-to-next-face cut must run in a scale-normalized
// canonical frame, intersect the same first solid wall across the entire
// circular footprint, start in the free approach gap before that wall, stop in
// the free gap before any next wall, actually remove material, and seal strict
// topology/volume invariants; otherwise a hole could silently miss the arm,
// cut through a second bracket arm, graze inside a void, or return a no-op.
// Guarded by
// `stage2g_c1a_feature_operators::drill_hole_to_next_face_generalized_3axis`.
/// Drills a cylindrical hole from `origin` along `direction` with `radius`,
/// stopping after piercing the first solid wall and before any next wall.
///
/// The tool is extended back into the free approach gap before the mouth so an
/// oblique drill opens the full elliptical mouth cleanly, and forward into the
/// free gap after the first wall so a blind first-wall cut (such as one arm of
/// a U-bracket or the near side of an internal void) never touches a second
/// wall.
///
/// # Errors
///
/// Returns [`SolidError`] if the input solid is not closed, the radius or
/// direction is invalid, the footprint misses the solid or straddles
/// incompatible walls, there is no clear approach or exit gap, the tool cannot
/// be built, the cut removes no material, or the sealed output fails the
/// strict post-audit.
pub fn drill_hole_to_next_face(
    solid: &ModelSolid,
    origin: Point3,
    direction: Vector3,
    radius: f64,
) -> SolidResult<ModelSolid> {
    require_closed_solid(solid)?;
    if !finite_point(origin) {
        return Err(SolidError::InvalidParameter("drill origin must be finite"));
    }
    if !radius.is_finite() || radius <= TOLERANCE {
        return Err(SolidError::InvalidParameter(
            "drill radius must be finite and positive",
        ));
    }
    let direction = normalize_direction(direction, "drill direction must be finite and non-zero")?;
    let bounds = solid_bounds(solid);
    if bounds.is_empty() {
        return Err(SolidError::InvalidParameter("drill input solid is empty"));
    }
    let diameter = bounds.diameter();
    if !diameter.is_finite() || diameter <= TOLERANCE {
        return Err(SolidError::InvalidParameter(
            "drill input solid has degenerate bounds",
        ));
    }
    let frame_scale = (diameter / LOCAL_EXTENT).max(TOLERANCE);
    let frame = CanonicalFrame::from_axis_origin(origin, direction, frame_scale).ok_or(
        SolidError::InvalidParameter("invalid canonical drill frame"),
    )?;
    let world_to_local = world_to_canonical_matrix(&frame);
    let local_to_world = canonical_to_world_matrix(&frame);
    let solid_local = builder::transformed(solid, world_to_local);
    let radius_local = radius * frame.inv_scale();
    if !radius_local.is_finite() || radius_local <= TOLERANCE {
        return Err(SolidError::InvalidParameter(
            "normalized drill radius is degenerate",
        ));
    }
    let tol = (LOCAL_EXTENT * 1.0e-5).clamp(TOLERANCE, 0.05);
    let mesh = build_solid_mesh(&solid_local);
    if mesh.vertices.is_empty() || mesh.triangles.is_empty() || !mesh.volume.is_finite() {
        return Err(SolidError::IntersectionFailed(
            "input solid could not be triangulated for drilling",
        ));
    }

    let footprint = drill_footprint_xy(radius_local);
    let mut budget = ComputeBudget::ssi_default();
    let mut first_entry_min = f64::INFINITY;
    let mut first_exit_max = f64::NEG_INFINITY;
    let mut prev_exit_max = f64::NEG_INFINITY;
    let mut next_entry_min = f64::INFINITY;
    for (x, y) in footprint {
        budget
            .charge_step()
            .map_err(|_| SolidError::IntersectionFailed("drill footprint budget exceeded"))?;
        let ray_origin = Point3::new(x, y, 0.0);
        let Some(intervals) = ray_solid_intervals(&mesh, ray_origin, Vector3::unit_z(), tol) else {
            return Err(SolidError::IntersectionFailed(
                "winding audit failed along the drill footprint",
            ));
        };
        let Some(first_index) = intervals.iter().position(|&(_, end)| end > 0.5 * tol) else {
            return Err(SolidError::InvalidParameter(
                "drill footprint does not intersect solid material",
            ));
        };
        let (entry, exit) = intervals[first_index];
        first_entry_min = first_entry_min.min(entry);
        first_exit_max = first_exit_max.max(exit);
        if first_index > 0 {
            let previous_exit = intervals[first_index - 1].1;
            prev_exit_max = prev_exit_max.max(previous_exit);
        }
        if first_index + 1 < intervals.len() {
            let next_entry = intervals[first_index + 1].0;
            next_entry_min = next_entry_min.min(next_entry);
        }
    }
    if !first_entry_min.is_finite()
        || !first_exit_max.is_finite()
        || first_exit_max <= first_entry_min + 2.0 * tol
    {
        return Err(SolidError::InvalidParameter(
            "drill footprint has no finite first wall thickness",
        ));
    }
    if prev_exit_max.is_finite() && first_entry_min <= prev_exit_max + 2.0 * tol {
        return Err(SolidError::InvalidParameter(
            "drill has no clear approach gap before the first wall",
        ));
    }
    if next_entry_min.is_finite() && next_entry_min <= first_exit_max + 2.0 * tol {
        return Err(SolidError::InvalidParameter(
            "drill has no safe gap before the next solid wall",
        ));
    }
    let margin = (0.05 * LOCAL_EXTENT).max(10.0 * tol);
    let start = if prev_exit_max.is_finite() {
        0.5 * (prev_exit_max + first_entry_min)
    } else {
        first_entry_min - margin
    };
    let stop = if next_entry_min.is_finite() {
        0.5 * (first_exit_max + next_entry_min)
    } else {
        first_exit_max + margin
    };
    if !start.is_finite() || !stop.is_finite() || stop <= start + 2.0 * tol {
        return Err(SolidError::InvalidParameter(
            "invalid drill tool axial bounds",
        ));
    }
    let height = stop - start;
    let base = Point3::new(0.0, 0.0, start);
    let tool: ModelSolid =
        primitive::cone(base, Vector3::unit_z(), radius_local, radius_local, height);
    if tool.boundaries().is_empty() {
        return Err(SolidError::IntersectionFailed(
            "failed to construct drill cylinder tool",
        ));
    }
    let cut_local = crate::difference(&solid_local, &tool, tol)
        .map_err(|_| SolidError::IntersectionFailed("drill Boolean difference failed"))?;
    if cut_local.boundaries().is_empty() {
        return Err(SolidError::IntersectionFailed(
            "drill Boolean difference produced an empty solid",
        ));
    }
    let result_mesh = build_solid_mesh(&cut_local);
    if !result_mesh.volume.is_finite()
        || result_mesh.volume >= mesh.volume - 1.0e-9 * mesh.volume.abs().max(1.0)
    {
        return Err(SolidError::InvalidOutput(
            "drill operation did not remove solid material",
        ));
    }
    if !result_has_tool_cylinder(&cut_local, radius_local, tol) {
        return Err(SolidError::InvalidOutput(
            "drill output has no cylindrical wall on the drill axis",
        ));
    }
    let world_result = builder::transformed(&cut_local, local_to_world);
    seal_feature_solid(world_result)
}
